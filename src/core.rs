use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use sqlx::PgPool;
use std::sync::Arc;
use uuid::Uuid;

pub struct Config {
    pub ollama_url: String,       // e.g. http://ollama:11434
    pub embed_model: String,      // e.g. nomic-embed-text
    pub vision_model: String,     // e.g. gemma4:cloud
    pub soffice_path: String,     // e.g. soffice
    pub max_pages: usize,         // cap per-document page rendering
}

pub struct AppState {
    pub db: PgPool,
    pub client: reqwest::Client,
    pub config: Config,
}

pub async fn init_schema(db: &PgPool) -> Result<()> {
    sqlx::query("CREATE EXTENSION IF NOT EXISTS vector").execute(db).await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS kb_domains (
            id UUID PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS kb_records (
            id UUID PRIMARY KEY,
            domain_id UUID NOT NULL REFERENCES kb_domains(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            filename TEXT,
            content TEXT NOT NULL,
            embedding vector(768),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS kb_records_embedding_idx
         ON kb_records USING ivfflat (embedding vector_cosine_ops)",
    )
    .execute(db)
    .await?;

    Ok(())
}

/// Embeds text via Ollama's native embeddings endpoint.
pub async fn embed_text(state: &Arc<AppState>, text: &str) -> Result<pgvector::Vector> {
    let resp = state
        .client
        .post(format!("{}/api/embeddings", state.config.ollama_url))
        .json(&json!({ "model": state.config.embed_model, "prompt": text }))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("embedding request failed ({status}): {body}"));
    }

    let body: Value = resp.json().await?;
    let embedding: Vec<f32> = body
        .get("embedding")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("embedding response had no 'embedding' array: {body}"))?
        .iter()
        .filter_map(|v| v.as_f64().map(|f| f as f32))
        .collect();

    if embedding.is_empty() {
        return Err(anyhow!("embedding response array was empty"));
    }

    Ok(pgvector::Vector::from(embedding))
}

/// Describes a single page image via the vision model. This is the ONLY
/// place in the whole pipeline that needs a vision-capable model - every
/// consumer downstream of this (search, any LibreChat agent) only ever
/// sees the resulting text description, never the image itself.
pub async fn describe_page_image(state: &Arc<AppState>, page_b64_png: &str, page_num: usize) -> Result<String> {
    let prompt = "Describe this document page in detail for someone who cannot see it. \
        Transcribe all visible text verbatim. If there is a diagram, chart, or figure, \
        describe its structure explicitly: what shapes/elements are present, how they \
        are connected or arranged, any labels, and what the diagram appears to represent. \
        If there is a table, describe its structure and content. Be thorough - this \
        description is the only record of this page's visual content that will exist.";

    let resp = state
        .client
        .post(format!("{}/api/generate", state.config.ollama_url))
        .json(&json!({
            "model": state.config.vision_model,
            "prompt": prompt,
            "images": [page_b64_png],
            "stream": false
        }))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("vision request failed for page {page_num} ({status}): {body}"));
    }

    let body: Value = resp.json().await?;
    let description = body
        .get("response")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("vision response had no 'response' field: {body}"))?;

    Ok(format!("--- Page {page_num} ---\n{description}"))
}

/// Renders a document's pages as PNG images using LibreOffice + Poppler,
/// the same technique used for manual visual review of a docx. Returns
/// each page as base64-encoded PNG data.
pub async fn render_document_pages(state: &Arc<AppState>, doc_bytes: &[u8], extension: &str) -> Result<Vec<String>> {
    let work_dir = format!("/tmp/kb-render-{}", Uuid::new_v4());
    tokio::fs::create_dir_all(&work_dir).await?;

    let input_path = format!("{work_dir}/input.{extension}");
    tokio::fs::write(&input_path, doc_bytes).await?;

    // Headless LibreOffice is well known to hang indefinitely, especially
    // on a container's first-ever conversion, or when concurrent/repeated
    // invocations contend over the same default user profile directory.
    // Both problems are fixed by (a) giving every invocation its own
    // isolated profile directory via -env:UserInstallation, and (b) a hard
    // timeout so a hang produces a real, logged error instead of the
    // request just hanging forever with no way to diagnose it.
    const COMMAND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);
    let profile_dir = format!("{work_dir}/profile");

    tracing::info!("render_document_pages: starting soffice conversion (timeout {}s)", COMMAND_TIMEOUT.as_secs());

    // Convert to PDF first (soffice handles docx/pptx/xlsx/odt/etc uniformly this way).
    let convert_result = tokio::time::timeout(
        COMMAND_TIMEOUT,
        tokio::process::Command::new(&state.config.soffice_path)
            .args([
                "--headless",
                &format!("-env:UserInstallation=file://{profile_dir}"),
                "--convert-to",
                "pdf",
                "--outdir",
                &work_dir,
                &input_path,
            ])
            .output(),
    )
    .await;

    let convert_output = match convert_result {
        Ok(Ok(output)) => output,
        Ok(Err(e)) => {
            let _ = tokio::fs::remove_dir_all(&work_dir).await;
            return Err(anyhow!("failed to spawn soffice: {e}"));
        }
        Err(_) => {
            let _ = tokio::fs::remove_dir_all(&work_dir).await;
            return Err(anyhow!(
                "soffice conversion timed out after {}s — this is a known headless LibreOffice failure mode, not necessarily a problem with this specific file",
                COMMAND_TIMEOUT.as_secs()
            ));
        }
    };

    tracing::info!("render_document_pages: soffice conversion finished (success={})", convert_output.status.success());

    if !convert_output.status.success() {
        let _ = tokio::fs::remove_dir_all(&work_dir).await;
        return Err(anyhow!(
            "soffice conversion failed: {}",
            String::from_utf8_lossy(&convert_output.stderr)
        ));
    }

    let pdf_path = format!("{work_dir}/input.pdf");

    tracing::info!("render_document_pages: starting pdftoppm rendering");

    // Render PDF pages to PNG.
    let render_result = tokio::time::timeout(
        COMMAND_TIMEOUT,
        tokio::process::Command::new("pdftoppm")
            .args([
                "-png",
                "-r",
                "100",
                &pdf_path,
                &format!("{work_dir}/page"),
            ])
            .output(),
    )
    .await;

    let render_output = match render_result {
        Ok(Ok(output)) => output,
        Ok(Err(e)) => {
            let _ = tokio::fs::remove_dir_all(&work_dir).await;
            return Err(anyhow!("failed to spawn pdftoppm: {e}"));
        }
        Err(_) => {
            let _ = tokio::fs::remove_dir_all(&work_dir).await;
            return Err(anyhow!("pdftoppm rendering timed out after {}s", COMMAND_TIMEOUT.as_secs()));
        }
    };

    tracing::info!("render_document_pages: pdftoppm finished (success={})", render_output.status.success());

    if !render_output.status.success() {
        let _ = tokio::fs::remove_dir_all(&work_dir).await;
        return Err(anyhow!(
            "pdftoppm rendering failed: {}",
            String::from_utf8_lossy(&render_output.stderr)
        ));
    }

    let mut entries = tokio::fs::read_dir(&work_dir).await?;
    let mut page_files = Vec::new();
    while let Some(entry) = entries.next_entry().await? {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("page") && name.ends_with(".png") {
            page_files.push(entry.path());
        }
    }
    page_files.sort();
    page_files.truncate(state.config.max_pages);

    let mut pages_b64 = Vec::new();
    for path in page_files {
        let bytes = tokio::fs::read(&path).await?;
        pages_b64.push(base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &bytes));
    }

    let _ = tokio::fs::remove_dir_all(&work_dir).await;

    if pages_b64.is_empty() {
        return Err(anyhow!("no pages were rendered from the document"));
    }

    tracing::info!("render_document_pages: rendered {} pages", pages_b64.len());

    Ok(pages_b64)
}

/// Full ingestion pipeline for an office document: render pages, describe
/// each via vision, concatenate into one text blob. Vision runs exactly
/// once per page, ever - this cost is paid at ingestion time only.
///
/// Pages are described CONCURRENTLY, not sequentially - a multi-page
/// document processed one vision call at a time can easily take minutes,
/// which is long enough to exceed most reverse-proxy timeouts (and, on
/// Cloudflare free/pro tiers, a hard ~100s limit no server-side config can
/// override). Concurrency turns "N pages × per-page time" into roughly
/// "the slowest single page's time," which is the fix that actually
/// matters here, not a longer timeout tolerating a slow sequential process.
pub async fn ingest_document_to_text(state: &Arc<AppState>, doc_bytes: &[u8], extension: &str) -> Result<String> {
    let pages = render_document_pages(state, doc_bytes, extension).await?;

    let futures = pages.iter().enumerate().map(|(i, page_b64)| {
        describe_page_image(state, page_b64, i + 1)
    });

    let results = futures::future::join_all(futures).await;

    // Preserve page order even though calls completed concurrently -
    // join_all already returns results in the original input order.
    let mut full_text = String::new();
    for result in results {
        let desc = result?;
        full_text.push_str(&desc);
        full_text.push_str("\n\n");
    }
    Ok(full_text)
}
