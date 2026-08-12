use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use sqlx::PgPool;
use std::sync::Arc;
use uuid::Uuid;

pub struct Config {
    pub ollama_url: String,      // e.g. http://ollama:11434
    pub soffice_path: String,    // e.g. soffice
    pub agent_search_url: String, // e.g. http://agent-search-api:3939
}

pub const DEFAULT_VISION_PROMPT: &str = "Describe this image in detail for someone who cannot see it. \
    Transcribe all visible text verbatim. \
    \
    If there is a diagram showing connected elements (a graph, flowchart, network, \
    state machine, Petri net, or similar) - this is critical, do not summarize it \
    loosely: identify every distinct labeled element first (list each one by its \
    exact label). Then, separately, enumerate every single connection/arrow \
    individually, stating explicitly which element it starts at and which element \
    it ends at, and the direction of the arrow. Do not describe the diagram's \
    overall shape or general impression instead of this - the exact connections are \
    the only thing that matters for a diagram like this, and a vague description is \
    worse than a precise but shorter one. If two elements are connected in both \
    directions, or a connection has any special notation (weight, condition, dashed \
    vs solid line), state that explicitly too. \
    \
    If there is a table, describe its structure and content precisely, row by row. \
    \
    Be thorough - this description is the only record of this image's visual \
    content that will exist, and anyone using it later has no way to check it \
    against the original image.";

/// Everything the user can tune from the Settings page, live, without a
/// restart - except document_workers, which sizes a fixed worker pool
/// spawned once at startup and only takes effect on next restart. Loaded
/// once from the DB at boot (falling back to env vars only if no row
/// exists yet, i.e. first-ever boot), then held behind a lock that every
/// request reads fresh, so a save takes effect on the very next call.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Settings {
    pub vision_model: String,
    pub embed_model: String,
    pub vision_prompt: String,
    pub max_pages: i32,
    pub vision_concurrency: i32,
    pub document_workers: i32,
    /// Ollama's num_ctx override, sent to both /api/generate and
    /// /api/embeddings when set. Leave unset to use each model's own
    /// default context window.
    pub ollama_num_ctx: Option<i32>,
    /// Per-request timeout for calls to Ollama (generate + embeddings), in
    /// seconds. This used to be a fixed 180s baked into the HTTP client at
    /// startup - a genuinely slow vision call (a large/complex page, a
    /// slower model, provider load) could exceed that with no way to
    /// override it short of a code change and redeploy. Now read fresh per
    /// call from live settings.
    pub ollama_timeout_secs: i32,
}

pub async fn init_settings_table(db: &PgPool) -> Result<()> {
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS kb_settings (
            id INT PRIMARY KEY DEFAULT 1,
            vision_model TEXT NOT NULL,
            embed_model TEXT NOT NULL,
            vision_prompt TEXT NOT NULL,
            max_pages INT NOT NULL,
            vision_concurrency INT NOT NULL,
            document_workers INT NOT NULL,
            ollama_num_ctx INT,
            ollama_timeout_secs INT NOT NULL DEFAULT 180,
            CHECK (id = 1)
        )",
    )
    .execute(db)
    .await?;
    // Older deployments may already have this table without the column.
    sqlx::query("ALTER TABLE kb_settings ADD COLUMN IF NOT EXISTS ollama_timeout_secs INT NOT NULL DEFAULT 180")
        .execute(db)
        .await?;
    Ok(())
}

/// Loads settings from the DB, or - only on a genuinely first-ever boot,
/// when no row exists - builds defaults from env vars (or hardcoded
/// fallbacks) and persists them immediately, so the Settings page always
/// has something real to show and edit.
pub async fn load_settings(db: &PgPool) -> Result<Settings> {
    let existing = sqlx::query_as::<_, (String, String, String, i32, i32, i32, Option<i32>, i32)>(
        "SELECT vision_model, embed_model, vision_prompt, max_pages, vision_concurrency, document_workers, ollama_num_ctx, ollama_timeout_secs FROM kb_settings WHERE id = 1",
    )
    .fetch_optional(db)
    .await?;

    if let Some((vision_model, embed_model, vision_prompt, max_pages, vision_concurrency, document_workers, ollama_num_ctx, ollama_timeout_secs)) = existing {
        return Ok(Settings { vision_model, embed_model, vision_prompt, max_pages, vision_concurrency, document_workers, ollama_num_ctx, ollama_timeout_secs });
    }

    let defaults = Settings {
        vision_model: std::env::var("VISION_MODEL").unwrap_or_else(|_| "gemma4:cloud".to_string()),
        embed_model: std::env::var("EMBED_MODEL").unwrap_or_else(|_| "nomic-embed-text".to_string()),
        vision_prompt: DEFAULT_VISION_PROMPT.to_string(),
        max_pages: std::env::var("MAX_PAGES").ok().and_then(|s| s.parse().ok()).unwrap_or(20),
        vision_concurrency: std::env::var("VISION_CONCURRENCY").ok().and_then(|s| s.parse().ok()).unwrap_or(3),
        document_workers: std::env::var("DOCUMENT_WORKERS").ok().and_then(|s| s.parse().ok()).unwrap_or(1),
        ollama_num_ctx: std::env::var("OLLAMA_NUM_CTX").ok().and_then(|s| s.parse().ok()),
        ollama_timeout_secs: std::env::var("OLLAMA_TIMEOUT_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(180),
    };

    save_settings(db, &defaults).await?;
    tracing::info!("no settings row found - bootstrapped defaults from env vars and saved");
    Ok(defaults)
}

pub async fn save_settings(db: &PgPool, settings: &Settings) -> Result<()> {
    sqlx::query(
        "INSERT INTO kb_settings (id, vision_model, embed_model, vision_prompt, max_pages, vision_concurrency, document_workers, ollama_num_ctx, ollama_timeout_secs)
         VALUES (1, $1, $2, $3, $4, $5, $6, $7, $8)
         ON CONFLICT (id) DO UPDATE SET
            vision_model = $1, embed_model = $2, vision_prompt = $3,
            max_pages = $4, vision_concurrency = $5, document_workers = $6, ollama_num_ctx = $7, ollama_timeout_secs = $8",
    )
    .bind(&settings.vision_model)
    .bind(&settings.embed_model)
    .bind(&settings.vision_prompt)
    .bind(settings.max_pages)
    .bind(settings.vision_concurrency)
    .bind(settings.document_workers)
    .bind(settings.ollama_num_ctx)
    .bind(settings.ollama_timeout_secs)
    .execute(db)
    .await?;
    Ok(())
}

/// A unit of background work: either a file needing the full vision
/// pipeline, or rich-text HTML needing embedded-image processing. Sent
/// through AppState's job queue rather than spawned directly per upload -
/// a bulk upload of many files used to fire ALL of them fully concurrently
/// (every file's own LibreOffice conversion plus its own vision-call batch,
/// all at once), which overwhelmed both CPU/memory and Ollama's rate
/// limits. A fixed-size worker pool pulling from this queue processes
/// documents one at a time (or a small configured number at a time)
/// regardless of how many were uploaded together.
pub enum JobWork {
    File {
        job_id: Uuid,
        domain_id: Uuid,
        title: String,
        filename: Option<String>,
        bytes: Vec<u8>,
        ext: String,
    },
    RichText {
        job_id: Uuid,
        domain_id: Uuid,
        title: String,
        html: String,
    },
    /// Describe a document's visual content and hand the text back directly
    /// - no domain, no embedding, nothing persisted. For documents attached
    /// in-conversation that need their diagrams understood right now.
    Describe {
        job_id: Uuid,
        bytes: Vec<u8>,
        ext: String,
    },
    /// Replace an existing document's content, re-processing any new
    /// embedded images through vision. The old chunk records aren't
    /// deleted until the new content is fully ready, so a failure here
    /// never leaves the user with nothing.
    EditRichText {
        job_id: Uuid,
        old_record_ids: Vec<Uuid>,
        domain_id: Uuid,
        title: String,
        html: String,
    },
    /// Performs a web search or URL read via agent-search, handing the
    /// result back directly - ephemeral like Describe, no domain/embedding.
    /// Async for the same reason Describe is: agent-search's /search/deep
    /// and /read endpoints can legitimately take a while, and a
    /// synchronous MCP call risks the same undocumented proxy timeout
    /// that hit several other tools tonight.
    WebSearch {
        job_id: Uuid,
        /// Which agent-search endpoint to call, e.g. "search", "search/deep", "read".
        endpoint: String,
        /// Query params to pass through as-is.
        params: Vec<(String, String)>,
    },
}

pub struct AppState {
    pub db: PgPool,
    pub client: reqwest::Client,
    pub config: Config,
    pub settings: tokio::sync::RwLock<Settings>,
    pub job_tx: tokio::sync::mpsc::UnboundedSender<JobWork>,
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
            base_title TEXT,
            chunk_index INT NOT NULL DEFAULT 1,
            filename TEXT,
            content TEXT NOT NULL,
            embedding vector(768),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    // Older deployments may already have this table without these columns.
    sqlx::query("ALTER TABLE kb_records ADD COLUMN IF NOT EXISTS base_title TEXT")
        .execute(db)
        .await?;
    sqlx::query("ALTER TABLE kb_records ADD COLUMN IF NOT EXISTS chunk_index INT NOT NULL DEFAULT 1")
        .execute(db)
        .await?;
    // Backfill base_title for any existing rows where it's still null.
    sqlx::query("UPDATE kb_records SET base_title = title WHERE base_title IS NULL")
        .execute(db)
        .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS kb_records_embedding_idx
         ON kb_records USING ivfflat (embedding vector_cosine_ops)",
    )
    .execute(db)
    .await?;

    // Preserves the ORIGINAL uploaded file bytes, once per document -
    // separate from kb_records (which only stores vision-described text,
    // chunked). Needed for anything that has to work with the real file
    // itself, not just its extracted content - e.g. replicating an
    // assignment template's exact formatting by editing the real docx
    // rather than approximating its look in a new document.
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS kb_source_files (
            id UUID PRIMARY KEY,
            domain_id UUID NOT NULL REFERENCES kb_domains(id) ON DELETE CASCADE,
            base_title TEXT NOT NULL,
            filename TEXT NOT NULL,
            bytes BYTEA NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS kb_jobs (
            id UUID PRIMARY KEY,
            status TEXT NOT NULL,
            title TEXT NOT NULL,
            domain TEXT NOT NULL,
            record_id UUID,
            content_length INT,
            chunks_created INT,
            error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    // Older deployments may already have this table without the column -
    // add it if missing, harmless if it already exists.
    sqlx::query("ALTER TABLE kb_jobs ADD COLUMN IF NOT EXISTS chunks_created INT")
        .execute(db)
        .await?;

    // Ephemeral jobs for "describe this document and hand back the text" -
    // no domain, no embedding, nothing persisted to kb_records. Used for
    // documents attached directly in a conversation that need their
    // diagrams/images understood right now, not added to the searchable
    // knowledgebase.
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS describe_jobs (
            id UUID PRIMARY KEY,
            status TEXT NOT NULL,
            result_text TEXT,
            error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    // Ephemeral jobs for web search / URL reads via agent-search - same
    // shape as describe_jobs, kept separate for a clearer name given a
    // different source (agent-search, not vision processing).
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS search_jobs (
            id UUID PRIMARY KEY,
            status TEXT NOT NULL,
            result_text TEXT,
            error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )",
    )
    .execute(db)
    .await?;

    init_settings_table(db).await?;

    Ok(())
}

/// Embeds text via Ollama's native embeddings endpoint.
/// Splits content into chunks safe for embedding, since nomic-embed-text
/// (and most embedding models) have a hard context limit that a
/// multi-page vision-described document can easily exceed - a 20-page
/// document with detailed per-page descriptions can produce tens of
/// thousands of characters as one blob, which is what triggered
/// "input length exceeds the context length" in practice.
///
/// Chunks split on "--- Page N ---" boundaries when present (from the
/// vision pipeline), grouping consecutive pages together up to
/// MAX_CHUNK_CHARS rather than embedding one giant blob or splitting
/// mid-page. Content without page markers (plain pasted text) falls back
/// to fixed-size splitting on paragraph boundaries.
pub fn chunk_content(content: &str) -> Vec<String> {
    const MAX_CHUNK_CHARS: usize = 3000;

    let initial_chunks: Vec<String> = if content.contains("--- Page ") {
        let mut chunks = Vec::new();
        let mut current = String::new();

        for page_block in content.split("--- Page ").filter(|s| !s.trim().is_empty()) {
            let page_text = format!("--- Page {page_block}");
            if !current.is_empty() && current.len() + page_text.len() > MAX_CHUNK_CHARS {
                chunks.push(std::mem::take(&mut current));
            }
            current.push_str(&page_text);
            current.push_str("\n\n");
        }
        if !current.is_empty() {
            chunks.push(current);
        }
        if chunks.is_empty() {
            chunks.push(content.to_string());
        }
        chunks
    } else {
        vec![content.to_string()]
    };

    // A page-grouped chunk above can still individually exceed
    // MAX_CHUNK_CHARS on its own - a single page's description, now that
    // the vision prompt asks for exhaustive detail (every connection
    // enumerated, all text transcribed verbatim), can easily be longer
    // than the limit by itself. This previously slipped through
    // unbounded, causing "input length exceeds context length" embedding
    // failures. Sub-split anything still oversized here.
    initial_chunks
        .into_iter()
        .flat_map(|chunk| split_by_size(&chunk, MAX_CHUNK_CHARS))
        .collect()
}

/// Splits text into pieces no larger than max_chars, grouping on paragraph
/// boundaries where possible. If a single paragraph is itself larger than
/// max_chars, it's hard-split by character count as a last resort
/// (respecting UTF-8 character boundaries) rather than left oversized.
fn split_by_size(text: &str, max_chars: usize) -> Vec<String> {
    if text.len() <= max_chars {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();

    for para in text.split("\n\n") {
        if para.len() > max_chars {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            let mut start = 0;
            while start < para.len() {
                let mut end = (start + max_chars).min(para.len());
                while end > start && !para.is_char_boundary(end) {
                    end -= 1;
                }
                chunks.push(para[start..end].to_string());
                start = end;
            }
            continue;
        }

        if !current.is_empty() && current.len() + para.len() > max_chars {
            chunks.push(std::mem::take(&mut current));
        }
        current.push_str(para);
        current.push_str("\n\n");
    }
    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

pub async fn embed_text(state: &Arc<AppState>, text: &str) -> Result<pgvector::Vector> {
    let (embed_model, num_ctx, timeout_secs) = {
        let s = state.settings.read().await;
        (s.embed_model.clone(), s.ollama_num_ctx, s.ollama_timeout_secs)
    };

    let mut body = json!({ "model": embed_model, "prompt": text });
    if let Some(ctx) = num_ctx {
        body["options"] = json!({ "num_ctx": ctx });
    }

    let resp = state
        .client
        .post(format!("{}/api/embeddings", state.config.ollama_url))
        .timeout(std::time::Duration::from_secs(timeout_secs as u64))
        .json(&body)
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
    describe_image_labeled(state, page_b64_png, page_num, "Page").await
}

/// Same as describe_page_image, but with a configurable label so callers
/// outside the document-rendering pipeline (e.g. standalone images embedded
/// in a rich-text paste) don't get mislabeled as "Page N".
pub async fn describe_image_labeled(state: &Arc<AppState>, image_b64: &str, num: usize, label: &str) -> Result<String> {
    let (prompt, vision_model, num_ctx, timeout_secs) = {
        let s = state.settings.read().await;
        (s.vision_prompt.clone(), s.vision_model.clone(), s.ollama_num_ctx, s.ollama_timeout_secs)
    };

    let started = std::time::Instant::now();
    tracing::info!("describe_image_labeled: {label} {num} starting vision call (timeout {timeout_secs}s)");

    const MAX_RETRIES: u32 = 4;
    let mut last_err = None;

    for attempt in 0..=MAX_RETRIES {
        if attempt > 0 {
            let wait = std::time::Duration::from_secs(1 << (attempt - 1));
            tracing::warn!("describe_image_labeled: {label} {num} rate-limited, retrying in {}s (attempt {attempt}/{MAX_RETRIES})", wait.as_secs());
            tokio::time::sleep(wait).await;
        }

        let mut body = json!({
            "model": vision_model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": false
        });
        if let Some(ctx) = num_ctx {
            body["options"] = json!({ "num_ctx": ctx });
        }

        let resp = match state
            .client
            .post(format!("{}/api/generate", state.config.ollama_url))
            .timeout(std::time::Duration::from_secs(timeout_secs as u64))
            .json(&body)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                tracing::error!("describe_image_labeled: {label} {num} request FAILED after {:.1}s: {e}", started.elapsed().as_secs_f32());
                return Err(e.into());
            }
        };

        if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            last_err = Some(anyhow!("rate limited (429)"));
            continue;
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            tracing::error!("describe_image_labeled: {label} {num} FAILED after {:.1}s: {status}: {body}", started.elapsed().as_secs_f32());
            return Err(anyhow!("vision request failed for {label} {num} ({status}): {body}"));
        }

        let body: Value = resp.json().await?;
        let description = body
            .get("response")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("vision response had no 'response' field: {body}"))?;

        tracing::info!("describe_image_labeled: {label} {num} finished in {:.1}s", started.elapsed().as_secs_f32());
        return Ok(format!("--- {label} {num} ---\n{description}"));
    }

    Err(last_err.unwrap_or_else(|| anyhow!("vision request for {label} {num} failed after {MAX_RETRIES} retries")))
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
    let max_pages = state.settings.read().await.max_pages as usize;
    page_files.truncate(max_pages);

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
/// Pages are described with BOUNDED concurrency, not sequentially and not
/// fully unbounded either. A first attempt at this used
/// futures::future::join_all to fire every page's vision call at once,
/// which fixed the sequential-timeout problem but immediately hit
/// Ollama's own concurrent-request rate limit (429 "too many concurrent
/// requests") on any document with more than a handful of pages. This
/// caps concurrency instead, keeping real parallelism (much faster than
/// fully sequential) while staying under whatever the actual limit is.
pub async fn ingest_document_to_text(state: &Arc<AppState>, doc_bytes: &[u8], extension: &str) -> Result<String> {
    use futures::stream::StreamExt;

    let pages = render_document_pages(state, doc_bytes, extension).await?;
    let concurrency = state.settings.read().await.vision_concurrency as usize;

    let results: Vec<Result<String>> = futures::stream::iter(pages.into_iter().enumerate())
        .map(|(i, page_b64)| async move { describe_page_image(state, &page_b64, i + 1).await })
        .buffer_unordered(concurrency)
        .collect()
        .await;

    // NOTE: buffer_unordered does not preserve input order in its output
    // order, but we need pages in document order in the final text. Since
    // describe_page_image already tags each result with "--- Page N ---",
    // sort by that tag rather than relying on completion order.
    let mut described: Vec<String> = results.into_iter().collect::<Result<Vec<_>>>()?;
    described.sort_by_key(|s| {
        s.lines()
            .next()
            .and_then(|line| line.trim_start_matches("--- Page ").split(' ').next())
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0)
    });

    let mut full_text = String::new();
    for desc in described {
        full_text.push_str(&desc);
        full_text.push_str("\n\n");
    }
    Ok(full_text)
}

/// Processes rich-text HTML from the editor: finds every embedded base64
/// image, runs each through the vision model to get a searchable text
/// description (replacing the image in place), then strips remaining HTML
/// down to clean, structure-preserving plain text. This is what makes a
/// pasted image in a manual note just as searchable as an uploaded
/// document's diagrams - same vision pipeline, just a different source.
pub async fn process_rich_html(state: &Arc<AppState>, html: &str) -> Result<String> {
    let img_re = regex::Regex::new(
        r#"<img[^>]*src="data:image/(?:png|jpeg|jpg|gif|webp);base64,([A-Za-z0-9+/=]+)"[^>]*>"#,
    )?;

    let mut result = String::new();
    let mut last_end = 0;
    let mut image_num = 0;

    for cap in img_re.captures_iter(html) {
        let whole_match = cap.get(0).unwrap();
        result.push_str(&html[last_end..whole_match.start()]);

        image_num += 1;
        let b64_data = cap.get(1).unwrap().as_str();
        tracing::info!("process_rich_html: describing embedded image {image_num}");
        match describe_image_labeled(state, b64_data, image_num, "Image").await {
            Ok(desc) => {
                result.push('\n');
                result.push_str(&desc);
                result.push('\n');
            }
            Err(e) => {
                tracing::warn!("process_rich_html: failed to describe embedded image {image_num}: {e}");
                result.push_str(&format!("\n[Image {image_num}: description unavailable - {e}]\n"));
            }
        }

        last_end = whole_match.end();
    }
    result.push_str(&html[last_end..]);

    // Turn common block-level HTML into newlines so paragraph/list
    // structure survives as plain text, then strip whatever tags remain.
    let block_re = regex::Regex::new(r"(?i)</(p|div|li|h[1-6])\s*>|<br\s*/?>")?;
    let with_breaks = block_re.replace_all(&result, "\n");
    let tag_re = regex::Regex::new(r"<[^>]+>")?;
    let plain = tag_re.replace_all(&with_breaks, "");

    // The tag stripping above tends to leave runs of blank lines - collapse them.
    let collapse_re = regex::Regex::new(r"\n{3,}")?;
    let cleaned = collapse_re.replace_all(&plain, "\n\n");

    // Decode basic HTML entities Quill commonly emits.
    let cleaned = cleaned
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");

    Ok(cleaned.trim().to_string())
}
