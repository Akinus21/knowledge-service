mod core;

use anyhow::Result;
use axum::{
    extract::{Multipart, Path, Query, State},
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use core::{AppState, Config};
use rmcp::schemars;
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

fn err_json(status: StatusCode, message: impl Into<String>) -> axum::response::Response {
    (status, Json(json!({ "ok": false, "error": message.into() }))).into_response()
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().init();

    let database_url = std::env::var("DATABASE_URL").expect("DATABASE_URL must be set");
    let db = PgPoolOptions::new().max_connections(10).connect(&database_url).await?;
    core::init_schema(&db).await?;
    tracing::info!("schema initialized");

    let config = Config {
        ollama_url: std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://ollama:11434".to_string()),
        soffice_path: std::env::var("SOFFICE_PATH").unwrap_or_else(|_| "soffice".to_string()),
        agent_search_url: std::env::var("AGENT_SEARCH_URL").unwrap_or_else(|_| "http://agent-search-api:3939".to_string()),
    };

    let settings = core::load_settings(&db).await?;
    tracing::info!("settings loaded: vision_model={}, embed_model={}, max_pages={}, vision_concurrency={}, document_workers={}, num_ctx={:?}",
        settings.vision_model, settings.embed_model, settings.max_pages, settings.vision_concurrency, settings.document_workers, settings.ollama_num_ctx);

    let (job_tx, job_rx) = tokio::sync::mpsc::unbounded_channel::<core::JobWork>();

    let state = Arc::new(AppState {
        db,
        client: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(900)) // generous safety net; actual per-call timeout comes from live Settings and overrides this
            .build()?,
        config,
        settings: tokio::sync::RwLock::new(settings),
        job_tx,
    });

    // Fixed-size worker pool pulling from the shared queue. A bulk upload
    // of many files now only ever has `document_workers` documents actually
    // being processed (LibreOffice + vision) at once, regardless of how
    // many were uploaded together — everything else waits in the queue.
    // Multiple workers share one receiver via a mutex, the standard Tokio
    // pattern for a multi-consumer queue since mpsc receivers aren't
    // natively shareable.
    //
    // NOTE: document_workers is read ONCE here at boot to size this pool.
    // Editing it on the Settings page updates the DB and takes effect on
    // the next restart — the running pool itself isn't dynamically
    // resized, unlike every other setting, which is read fresh per call.
    let job_rx = Arc::new(tokio::sync::Mutex::new(job_rx));
    let worker_count = state.settings.read().await.document_workers.max(1) as usize;
    tracing::info!("starting {worker_count} document worker(s)");
    for worker_id in 0..worker_count {
        let state = state.clone();
        let job_rx = job_rx.clone();
        tokio::spawn(async move {
            loop {
                let work = {
                    let mut rx = job_rx.lock().await;
                    rx.recv().await
                };
                match work {
                    Some(core::JobWork::File { job_id, domain_id, title, filename, bytes, ext }) => {
                        tracing::info!("worker {worker_id}: starting file job {job_id}");
                        let state2 = state.clone();
                        let handle = tokio::spawn(async move {
                            run_ingest_job(state2, job_id, domain_id, title, filename, bytes, ext).await;
                        });
                        if let Err(e) = handle.await {
                            tracing::error!("worker {worker_id}: job {job_id} PANICKED: {e}");
                            let _ = sqlx::query(
                                "UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2",
                            )
                            .bind(format!("internal error (job panicked): {e}"))
                            .bind(job_id)
                            .execute(&state.db)
                            .await;
                        }
                    }
                    Some(core::JobWork::RichText { job_id, domain_id, title, html }) => {
                        tracing::info!("worker {worker_id}: starting rich-text job {job_id}");
                        let state2 = state.clone();
                        let handle = tokio::spawn(async move {
                            run_rich_text_job(state2, job_id, domain_id, title, html).await;
                        });
                        if let Err(e) = handle.await {
                            tracing::error!("worker {worker_id}: job {job_id} PANICKED: {e}");
                            let _ = sqlx::query(
                                "UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2",
                            )
                            .bind(format!("internal error (job panicked): {e}"))
                            .bind(job_id)
                            .execute(&state.db)
                            .await;
                        }
                    }
                    Some(core::JobWork::Describe { job_id, bytes, ext }) => {
                        tracing::info!("worker {worker_id}: starting describe job {job_id}");
                        let state2 = state.clone();
                        let handle = tokio::spawn(async move {
                            run_describe_job(state2, job_id, bytes, ext).await;
                        });
                        if let Err(e) = handle.await {
                            tracing::error!("worker {worker_id}: describe job {job_id} PANICKED: {e}");
                            let _ = sqlx::query(
                                "UPDATE describe_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2",
                            )
                            .bind(format!("internal error (job panicked): {e}"))
                            .bind(job_id)
                            .execute(&state.db)
                            .await;
                        }
                    }
                    Some(core::JobWork::WebSearch { job_id, endpoint, params }) => {
                        tracing::info!("worker {worker_id}: starting search job {job_id} ({endpoint})");
                        let state2 = state.clone();
                        let handle = tokio::spawn(async move {
                            run_web_search_job(state2, job_id, endpoint, params).await;
                        });
                        if let Err(e) = handle.await {
                            tracing::error!("worker {worker_id}: search job {job_id} PANICKED: {e}");
                            let _ = sqlx::query(
                                "UPDATE search_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2",
                            )
                            .bind(format!("internal error (job panicked): {e}"))
                            .bind(job_id)
                            .execute(&state.db)
                            .await;
                        }
                    }
                    Some(core::JobWork::EditRichText { job_id, old_record_ids, domain_id, title, html }) => {
                        tracing::info!("worker {worker_id}: starting edit job {job_id}");
                        let state2 = state.clone();
                        let handle = tokio::spawn(async move {
                            run_edit_job(state2, job_id, old_record_ids, domain_id, title, html).await;
                        });
                        if let Err(e) = handle.await {
                            tracing::error!("worker {worker_id}: edit job {job_id} PANICKED: {e}");
                            let _ = sqlx::query(
                                "UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2",
                            )
                            .bind(format!("internal error (job panicked): {e}"))
                            .bind(job_id)
                            .execute(&state.db)
                            .await;
                        }
                    }
                    None => {
                        tracing::warn!("worker {worker_id}: queue closed, exiting");
                        break;
                    }
                }
            }
        });
    }

    let mcp_service = rmcp::transport::streamable_http_server::StreamableHttpService::new(
        {
            let state = state.clone();
            move || Ok(KnowledgeMcp::new(state.clone()))
        },
        rmcp::transport::streamable_http_server::session::local::LocalSessionManager::default().into(),
        rmcp::transport::streamable_http_server::StreamableHttpServerConfig::default(),
    );

    let app = Router::new()
        .route("/", get(search_page))
        .route("/kb", get(kb_page))
        .route("/manage", get(manage_page))
        .route("/settings", get(settings_page))
        .route("/api/domains", get(list_domains).post(create_domain))
        .route("/api/domains/:id", axum::routing::delete(delete_domain))
        .route("/api/records", get(list_records).post(create_record))
        .route("/api/records/edit", post(start_edit))
        .route("/api/describe", post(start_describe))
        .route("/api/source-file", get(get_source_file))
        .route("/api/jobs/:id", get(get_job))
        .route("/api/records/:id", get(get_record).delete(delete_record))
        .route("/api/search", get(search))
        .route("/api/web-search", get(start_web_search_http))
        .route("/api/web-search/:id", get(get_web_search_status_http))
        .route("/api/settings", get(get_settings).post(update_settings))
        .nest_service("/mcp", mcp_service)
        .layer(axum::extract::DefaultBodyLimit::max(200 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
    tracing::info!("knowledge-service listening on :8080");
    axum::serve(listener, app).await?;
    Ok(())
}

// ---------- Domains ----------

async fn list_domains(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let rows = sqlx::query_as::<_, (Uuid, String, Option<String>)>(
        "SELECT id, name, description FROM kb_domains ORDER BY name",
    )
    .fetch_all(&state.db)
    .await;

    match rows {
        Ok(rows) => {
            let domains: Vec<Value> = rows
                .into_iter()
                .map(|(id, name, description)| json!({ "id": id, "name": name, "description": description }))
                .collect();
            Json(domains).into_response()
        }
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

#[derive(serde::Deserialize)]
struct CreateDomainRequest {
    name: String,
    description: Option<String>,
}

async fn create_domain(State(state): State<Arc<AppState>>, Json(req): Json<CreateDomainRequest>) -> impl IntoResponse {
    let id = Uuid::new_v4();
    let result = sqlx::query("INSERT INTO kb_domains (id, name, description) VALUES ($1, $2, $3)")
        .bind(id)
        .bind(&req.name)
        .bind(&req.description)
        .execute(&state.db)
        .await;

    match result {
        Ok(_) => Json(json!({ "ok": true, "id": id, "name": req.name })).into_response(),
        Err(e) => err_json(StatusCode::BAD_REQUEST, format!("create failed (name may already exist): {e}")),
    }
}

async fn delete_domain(State(state): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<Uuid>) -> impl IntoResponse {
    // kb_records.domain_id has ON DELETE CASCADE, so this also removes every
    // record in the domain — worth the UI making that consequence obvious
    // before calling this, since it's not reversible.
    let result = sqlx::query("DELETE FROM kb_domains WHERE id = $1").bind(id).execute(&state.db).await;
    match result {
        Ok(_) => Json(json!({ "ok": true })).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("delete failed: {e}")),
    }
}

// ---------- Records ----------

async fn list_records(State(state): State<Arc<AppState>>, Query(params): Query<HashMap<String, String>>) -> impl IntoResponse {
    let domain = params.get("domain").cloned();

    let rows = if let Some(domain_name) = domain {
        sqlx::query_as::<_, (Uuid, String, String, i32, Option<String>, chrono::DateTime<chrono::Utc>, String)>(
            "SELECT r.id, r.title, r.base_title, r.chunk_index, r.filename, r.created_at, d.name FROM kb_records r
             JOIN kb_domains d ON d.id = r.domain_id WHERE d.name = $1
             ORDER BY r.base_title, r.chunk_index",
        )
        .bind(domain_name)
        .fetch_all(&state.db)
        .await
    } else {
        sqlx::query_as::<_, (Uuid, String, String, i32, Option<String>, chrono::DateTime<chrono::Utc>, String)>(
            "SELECT r.id, r.title, r.base_title, r.chunk_index, r.filename, r.created_at, d.name FROM kb_records r
             JOIN kb_domains d ON d.id = r.domain_id
             ORDER BY d.name, r.base_title, r.chunk_index",
        )
        .fetch_all(&state.db)
        .await
    };

    match rows {
        Ok(rows) => {
            let records: Vec<Value> = rows
                .into_iter()
                .map(|(id, title, base_title, chunk_index, filename, created_at, domain)| {
                    json!({ "id": id, "title": title, "base_title": base_title, "chunk_index": chunk_index, "filename": filename, "created_at": created_at, "domain": domain })
                })
                .collect();
            Json(records).into_response()
        }
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

/// Kicks off an ephemeral "describe this document" job - no domain, no
/// title needed, nothing persisted. Called by rag-upload after it fetches
/// an in-conversation attached file's bytes from LibreChat.
/// Serves an original uploaded file's raw bytes for download, matched by
/// title (case-insensitive substring) and optionally scoped to a domain.
/// For anything that needs to work with the real file directly - e.g.
/// Document Agent editing an assignment template's actual XML to
/// replicate its exact formatting, rather than approximating it from the
/// vision-described text alone.
async fn get_source_file(State(state): State<Arc<AppState>>, Query(params): Query<HashMap<String, String>>) -> impl IntoResponse {
    let Some(title) = params.get("title") else {
        return err_json(StatusCode::BAD_REQUEST, "a 'title' query parameter is required");
    };
    let domain = params.get("domain");

    let row = if let Some(domain_name) = domain {
        sqlx::query_as::<_, (String, Vec<u8>)>(
            "SELECT sf.filename, sf.bytes FROM kb_source_files sf
             JOIN kb_domains d ON d.id = sf.domain_id
             WHERE d.name = $1 AND sf.base_title ILIKE '%' || $2 || '%'
             ORDER BY sf.created_at DESC LIMIT 1",
        )
        .bind(domain_name)
        .bind(title)
        .fetch_optional(&state.db)
        .await
    } else {
        sqlx::query_as::<_, (String, Vec<u8>)>(
            "SELECT filename, bytes FROM kb_source_files WHERE base_title ILIKE '%' || $1 || '%'
             ORDER BY created_at DESC LIMIT 1",
        )
        .bind(title)
        .fetch_optional(&state.db)
        .await
    };

    match row {
        Ok(Some((filename, bytes))) => {
            let headers = [
                (axum::http::header::CONTENT_TYPE, "application/octet-stream".to_string()),
                (axum::http::header::CONTENT_DISPOSITION, format!("attachment; filename=\"{filename}\"")),
            ];
            (headers, bytes).into_response()
        }
        Ok(None) => err_json(StatusCode::NOT_FOUND, format!("no original file found matching title '{title}'")),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

/// Kicks off replacing an existing document's content. Takes the domain,
/// title, new html content, and the comma-separated ids of the existing
/// chunk records to replace (as returned by list_records). Returns
/// immediately with a job_id, pollable via the existing GET /api/jobs/:id.
async fn start_edit(State(state): State<Arc<AppState>>, mut multipart: Multipart) -> impl IntoResponse {
    let mut domain_name: Option<String> = None;
    let mut title: Option<String> = None;
    let mut html: Option<String> = None;
    let mut record_ids: Option<String> = None;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("multipart error: {e}")),
        };
        match field.name() {
            Some("domain") => domain_name = field.text().await.ok(),
            Some("title") => title = field.text().await.ok(),
            Some("html") => html = field.text().await.ok(),
            Some("record_ids") => record_ids = field.text().await.ok(),
            _ => {}
        }
    }

    let (Some(domain_name), Some(title), Some(html), Some(record_ids_str)) = (domain_name, title, html, record_ids) else {
        return err_json(StatusCode::BAD_REQUEST, "domain, title, html, and record_ids are all required");
    };

    let old_record_ids: Result<Vec<Uuid>, _> = record_ids_str.split(',').map(|s| Uuid::parse_str(s.trim())).collect();
    let Ok(old_record_ids) = old_record_ids else {
        return err_json(StatusCode::BAD_REQUEST, "record_ids must be a comma-separated list of valid UUIDs");
    };
    if old_record_ids.is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "record_ids cannot be empty");
    }

    let domain_id: Option<Uuid> = sqlx::query_scalar("SELECT id FROM kb_domains WHERE name = $1")
        .bind(&domain_name)
        .fetch_optional(&state.db)
        .await
        .unwrap_or(None);
    let Some(domain_id) = domain_id else {
        return err_json(StatusCode::BAD_REQUEST, format!("domain '{domain_name}' does not exist"));
    };

    let job_id = Uuid::new_v4();
    let insert_job = sqlx::query("INSERT INTO kb_jobs (id, status, title, domain) VALUES ($1, 'processing', $2, $3)")
        .bind(job_id)
        .bind(&title)
        .bind(&domain_name)
        .execute(&state.db)
        .await;
    if let Err(e) = insert_job {
        tracing::error!("start_edit: failed to create job row: {e}");
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to create job: {e}"));
    }

    tracing::info!("start_edit: job {job_id} queued for '{title}' ({} old chunks to replace)", old_record_ids.len());

    if let Err(e) = state.job_tx.send(core::JobWork::EditRichText { job_id, old_record_ids, domain_id, title, html }) {
        tracing::error!("start_edit: failed to queue job {job_id}: {e}");
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, "failed to queue job");
    }

    (StatusCode::ACCEPTED, Json(json!({ "ok": true, "job_id": job_id, "status": "processing" }))).into_response()
}

async fn start_describe(State(state): State<Arc<AppState>>, mut multipart: Multipart) -> impl IntoResponse {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut extension: Option<String> = None;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("multipart error: {e}")),
        };
        if field.name() == Some("file") {
            let filename = field.file_name().map(|s| s.to_string());
            extension = filename.as_ref().and_then(|f| f.rsplit_once('.')).map(|(_, ext)| ext.to_lowercase());
            file_bytes = field.bytes().await.ok().map(|b| b.to_vec());
        }
    }

    let (Some(bytes), Some(ext)) = (file_bytes, extension) else {
        return err_json(StatusCode::BAD_REQUEST, "a 'file' field with a real filename/extension is required");
    };

    let job_id = Uuid::new_v4();
    let insert_result = sqlx::query("INSERT INTO describe_jobs (id, status) VALUES ($1, 'processing')")
        .bind(job_id)
        .execute(&state.db)
        .await;

    if let Err(e) = insert_result {
        tracing::error!("start_describe: failed to create job row: {e}");
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to create job: {e}"));
    }

    tracing::info!("start_describe: job {job_id} queued ({} bytes, ext={ext})", bytes.len());

    if let Err(e) = state.job_tx.send(core::JobWork::Describe { job_id, bytes, ext }) {
        tracing::error!("start_describe: failed to queue job {job_id}: {e}");
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, "failed to queue job");
    }

    (StatusCode::ACCEPTED, Json(json!({ "ok": true, "job_id": job_id, "status": "processing" }))).into_response()
}

async fn create_record(State(state): State<Arc<AppState>>, mut multipart: Multipart) -> impl IntoResponse {
    tracing::info!("create_record: request received");

    let mut domain_name: Option<String> = None;
    let mut title: Option<String> = None;
    let mut filename: Option<String> = None;
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut extension: Option<String> = None;
    let mut raw_text: Option<String> = None;
    let mut html: Option<String> = None;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                tracing::warn!("create_record: multipart error: {e}");
                return err_json(StatusCode::BAD_REQUEST, format!("multipart error: {e}"));
            }
        };
        match field.name() {
            Some("domain") => domain_name = field.text().await.ok(),
            Some("title") => title = field.text().await.ok(),
            Some("text") => raw_text = field.text().await.ok(),
            Some("html") => html = field.text().await.ok(),
            Some("file") => {
                filename = field.file_name().map(|s| s.to_string());
                extension = filename
                    .as_ref()
                    .and_then(|f| f.rsplit_once('.'))
                    .map(|(_, ext)| ext.to_lowercase());
                file_bytes = field.bytes().await.ok().map(|b| b.to_vec());
                if let Some(bytes) = &file_bytes {
                    tracing::info!("create_record: received file '{:?}' ({} bytes, ext={:?})", filename, bytes.len(), extension);
                }
            }
            _ => {}
        }
    }

    let (Some(domain_name), Some(title)) = (domain_name, title) else {
        tracing::warn!("create_record: missing domain or title");
        return err_json(StatusCode::BAD_REQUEST, "domain and title are required");
    };

    let domain_id: Option<Uuid> = sqlx::query_scalar("SELECT id FROM kb_domains WHERE name = $1")
        .bind(&domain_name)
        .fetch_optional(&state.db)
        .await
        .unwrap_or(None);

    let Some(domain_id) = domain_id else {
        tracing::warn!("create_record: domain '{domain_name}' does not exist");
        return err_json(StatusCode::BAD_REQUEST, format!("domain '{domain_name}' does not exist — create it first"));
    };

    // Rich text from the "Paste text directly" editor always goes through
    // the async job path, even if it turns out to contain no images -
    // simpler to have one consistent path than to sniff content first, and
    // the overhead of an unnecessary job row for plain formatted text is
    // negligible.
    if let Some(html_content) = html {
        tracing::info!("create_record: received rich-text submission ({} chars of HTML)", html_content.len());

        let job_id = Uuid::new_v4();
        let insert_job = sqlx::query(
            "INSERT INTO kb_jobs (id, status, title, domain) VALUES ($1, 'processing', $2, $3)",
        )
        .bind(job_id)
        .bind(&title)
        .bind(&domain_name)
        .execute(&state.db)
        .await;

        if let Err(e) = insert_job {
            tracing::error!("create_record: failed to create job row: {e}");
            return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to create job: {e}"));
        }

        tracing::info!("create_record: job {job_id} created for rich-text '{title}', queued for processing");

        if let Err(e) = state.job_tx.send(core::JobWork::RichText { job_id, domain_id, title, html: html_content }) {
            tracing::error!("create_record: failed to queue rich-text job {job_id}: {e}");
            return err_json(StatusCode::INTERNAL_SERVER_ERROR, "failed to queue job");
        }

        return (StatusCode::ACCEPTED, Json(json!({ "ok": true, "job_id": job_id, "status": "processing" }))).into_response();
    }

    // Plain text (pasted or .txt/.md) is fast enough to stay synchronous —
    // no vision pipeline involved, no risk of a proxy timeout.
    if let Some(text) = raw_text {
        tracing::info!("create_record: using raw pasted text ({} chars)", text.len());
        return finish_record_sync(&state, domain_id, title, filename, text).await;
    }
    if let (Some(bytes), Some(ext)) = (&file_bytes, &extension) {
        if ext == "txt" || ext == "md" {
            let text = String::from_utf8_lossy(bytes).to_string();
            return finish_record_sync(&state, domain_id, title, filename, text).await;
        }

        // Anything requiring the vision pipeline (LibreOffice conversion +
        // per-page vision calls) can genuinely take minutes for a large
        // document — long enough to exceed proxy timeouts regardless of how
        // generously configured, including Cloudflare's hard, non-
        // configurable ~100s cap on proxied requests. Instead of blocking
        // this HTTP response on that whole pipeline, kick it off as a
        // background job and return immediately; the frontend polls
        // /api/jobs/:id for status. No request is ever held open long
        // enough for any proxy, anywhere, to time it out.
        let job_id = Uuid::new_v4();
        let insert_job = sqlx::query(
            "INSERT INTO kb_jobs (id, status, title, domain) VALUES ($1, 'processing', $2, $3)",
        )
        .bind(job_id)
        .bind(&title)
        .bind(&domain_name)
        .execute(&state.db)
        .await;

        if let Err(e) = insert_job {
            tracing::error!("create_record: failed to create job row: {e}");
            return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to create job: {e}"));
        }

        tracing::info!("create_record: job {job_id} created for '{title}', queued for processing");

        if let Err(e) = state.job_tx.send(core::JobWork::File {
            job_id,
            domain_id,
            title,
            filename: filename.clone(),
            bytes: bytes.clone(),
            ext: ext.clone(),
        }) {
            tracing::error!("create_record: failed to queue file job {job_id}: {e}");
            return err_json(StatusCode::INTERNAL_SERVER_ERROR, "failed to queue job");
        }

        return (StatusCode::ACCEPTED, Json(json!({ "ok": true, "job_id": job_id, "status": "processing" }))).into_response();
    }

    tracing::warn!("create_record: neither text nor file provided");
    err_json(StatusCode::BAD_REQUEST, "either 'text' or 'file' must be provided")
}

/// Shared tail for the synchronous (text) path: embed + insert + respond.
async fn finish_record_sync(
    state: &Arc<AppState>,
    domain_id: Uuid,
    title: String,
    filename: Option<String>,
    content: String,
) -> axum::response::Response {
    let chunks = core::chunk_content(&content);
    tracing::info!("create_record: '{title}' split into {} chunk(s)", chunks.len());

    let mut inserted = 0;
    for (i, chunk) in chunks.iter().enumerate() {
        let chunk_title = if chunks.len() > 1 {
            format!("{title} (part {}/{})", i + 1, chunks.len())
        } else {
            title.clone()
        };

        let embedding = match core::embed_text(state, chunk).await {
            Ok(e) => e,
            Err(e) => {
                tracing::error!("create_record: embedding FAILED for '{chunk_title}': {e}");
                if inserted == 0 {
                    return err_json(StatusCode::BAD_GATEWAY, format!("embedding failed: {e}"));
                }
                continue; // partial success is still useful — keep the chunks that worked
            }
        };

        let id = Uuid::new_v4();
        let result = sqlx::query(
            "INSERT INTO kb_records (id, domain_id, title, base_title, chunk_index, filename, content, embedding) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(id)
        .bind(domain_id)
        .bind(&chunk_title)
        .bind(&title)
        .bind((i + 1) as i32)
        .bind(&filename)
        .bind(chunk)
        .bind(embedding)
        .execute(&state.db)
        .await;

        match result {
            Ok(_) => inserted += 1,
            Err(e) => tracing::error!("create_record: DB insert FAILED for '{chunk_title}': {e}"),
        }
    }

    if inserted == 0 {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, "all chunks failed to insert");
    }

    tracing::info!("create_record: SUCCESS for '{title}' ({inserted}/{} chunks, {} chars total)", chunks.len(), content.len());
    Json(json!({ "ok": true, "title": title, "content_length": content.len(), "chunks": inserted })).into_response()
}

/// Background task: runs the full vision-ingestion pipeline for a file
/// upload, then updates the job row with the result. Never blocks any
/// HTTP request — errors here are recorded on the job row, not returned
/// to any caller directly, since the caller has already gotten its
/// response and moved on to polling.
async fn run_ingest_job(
    state: Arc<AppState>,
    job_id: Uuid,
    domain_id: Uuid,
    title: String,
    filename: Option<String>,
    bytes: Vec<u8>,
    ext: String,
) {
    tracing::info!("run_ingest_job: job {job_id} starting vision ingestion for '{title}' ({ext})");

    let content = match core::ingest_document_to_text(&state, &bytes, &ext).await {
        Ok(text) => {
            tracing::info!("run_ingest_job: job {job_id} vision ingestion succeeded ({} chars)", text.len());
            text
        }
        Err(e) => {
            tracing::error!("run_ingest_job: job {job_id} vision ingestion FAILED: {e}");
            let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                .bind(format!("document ingestion failed: {e}"))
                .bind(job_id)
                .execute(&state.db)
                .await;
            return;
        }
    };

    // Preserve the original file once, separate from the chunked text -
    // needed for anything that has to work with the real file (e.g.
    // replicating a template's exact formatting), not just its content.
    let source_filename = filename.clone().unwrap_or_else(|| title.clone());
    if let Err(e) = sqlx::query(
        "INSERT INTO kb_source_files (id, domain_id, base_title, filename, bytes) VALUES ($1, $2, $3, $4, $5)",
    )
    .bind(Uuid::new_v4())
    .bind(domain_id)
    .bind(&title)
    .bind(&source_filename)
    .bind(&bytes)
    .execute(&state.db)
    .await
    {
        // Not fatal - the text content still made it in. Log and continue.
        tracing::error!("run_ingest_job: job {job_id} failed to store original file bytes: {e}");
    }

    finish_job_with_content(state, job_id, domain_id, title, filename, content).await;
}

/// Background task for a rich-text ("Paste text directly") submission that
/// contains embedded images. Runs each image through the vision model,
/// then shares the same chunk/embed/insert tail as file uploads.
async fn run_rich_text_job(
    state: Arc<AppState>,
    job_id: Uuid,
    domain_id: Uuid,
    title: String,
    html: String,
) {
    tracing::info!("run_rich_text_job: job {job_id} processing rich text for '{title}'");

    let content = match core::process_rich_html(&state, &html).await {
        Ok(text) => {
            tracing::info!("run_rich_text_job: job {job_id} processing succeeded ({} chars)", text.len());
            text
        }
        Err(e) => {
            tracing::error!("run_rich_text_job: job {job_id} FAILED: {e}");
            let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                .bind(format!("rich text processing failed: {e}"))
                .bind(job_id)
                .execute(&state.db)
                .await;
            return;
        }
    };

    finish_job_with_content(state, job_id, domain_id, title, None, content).await;
}

/// Runs the vision pipeline on a document and stores the resulting text
/// directly on the describe_jobs row for retrieval - no domain, no
/// embedding, nothing added to the searchable knowledgebase. For documents
/// attached in-conversation that need understanding right now, not
/// permanent storage.
async fn run_describe_job(state: Arc<AppState>, job_id: Uuid, bytes: Vec<u8>, ext: String) {
    tracing::info!("run_describe_job: job {job_id} starting vision ingestion ({ext})");

    match core::ingest_document_to_text(&state, &bytes, &ext).await {
        Ok(text) => {
            tracing::info!("run_describe_job: job {job_id} succeeded ({} chars)", text.len());
            let _ = sqlx::query("UPDATE describe_jobs SET status = 'done', result_text = $1, updated_at = now() WHERE id = $2")
                .bind(&text)
                .bind(job_id)
                .execute(&state.db)
                .await;
        }
        Err(e) => {
            tracing::error!("run_describe_job: job {job_id} FAILED: {e}");
            let _ = sqlx::query("UPDATE describe_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                .bind(format!("document processing failed: {e}"))
                .bind(job_id)
                .execute(&state.db)
                .await;
        }
    }
}

/// Calls agent-search's REST API (a plain internal HTTP call to the
/// separate agent-search-api container - the multi-process bundling
/// question already got resolved against, this stays a clean network
/// call) and hands the raw JSON back as text for the calling agent to
/// read directly.
async fn run_web_search_job(state: Arc<AppState>, job_id: Uuid, endpoint: String, params: Vec<(String, String)>) {
    tracing::info!("run_web_search_job: job {job_id} calling agent-search /{endpoint}");

    let url = format!("{}/{}", state.config.agent_search_url, endpoint);
    let result = state.client.get(&url).query(&params).send().await;

    match result {
        Ok(resp) if resp.status().is_success() => {
            match resp.text().await {
                Ok(body) => {
                    tracing::info!("run_web_search_job: job {job_id} succeeded ({} chars)", body.len());
                    let _ = sqlx::query("UPDATE search_jobs SET status = 'done', result_text = $1, updated_at = now() WHERE id = $2")
                        .bind(&body)
                        .bind(job_id)
                        .execute(&state.db)
                        .await;
                }
                Err(e) => {
                    let _ = sqlx::query("UPDATE search_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                        .bind(format!("failed reading agent-search response body: {e}"))
                        .bind(job_id)
                        .execute(&state.db)
                        .await;
                }
            }
        }
        Ok(resp) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            tracing::error!("run_web_search_job: job {job_id} agent-search returned {status}: {body}");
            let _ = sqlx::query("UPDATE search_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                .bind(format!("agent-search returned {status}: {body}"))
                .bind(job_id)
                .execute(&state.db)
                .await;
        }
        Err(e) => {
            tracing::error!("run_web_search_job: job {job_id} request failed: {e}");
            let _ = sqlx::query("UPDATE search_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                .bind(format!("request to agent-search failed: {e}"))
                .bind(job_id)
                .execute(&state.db)
                .await;
        }
    }
}

/// Replaces an existing document's content. The new content is fully
/// processed, chunked, and embedded BEFORE any old record is deleted -
/// if processing fails partway, the original document is untouched
/// rather than left half-deleted.
async fn run_edit_job(
    state: Arc<AppState>,
    job_id: Uuid,
    old_record_ids: Vec<Uuid>,
    domain_id: Uuid,
    title: String,
    html: String,
) {
    tracing::info!("run_edit_job: job {job_id} processing edited content for '{title}'");

    let content = match core::process_rich_html(&state, &html).await {
        Ok(text) => text,
        Err(e) => {
            tracing::error!("run_edit_job: job {job_id} FAILED: {e}");
            let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                .bind(format!("edit processing failed: {e}"))
                .bind(job_id)
                .execute(&state.db)
                .await;
            return;
        }
    };

    let chunks = core::chunk_content(&content);
    tracing::info!("run_edit_job: job {job_id} split into {} chunk(s)", chunks.len());

    // Build every new chunk's embedding BEFORE touching the old records.
    let mut prepared: Vec<(String, pgvector::Vector, String)> = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let chunk_title = if chunks.len() > 1 {
            format!("{title} (part {}/{})", i + 1, chunks.len())
        } else {
            title.clone()
        };
        match core::embed_text(&state, chunk).await {
            Ok(embedding) => prepared.push((chunk_title, embedding, chunk.clone())),
            Err(e) => {
                tracing::error!("run_edit_job: job {job_id} embedding FAILED for chunk {}: {e} - aborting, original document left untouched", i + 1);
                let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
                    .bind(format!("embedding failed on chunk {} - original document was not modified: {e}", i + 1))
                    .bind(job_id)
                    .execute(&state.db)
                    .await;
                return;
            }
        }
    }

    if prepared.is_empty() {
        tracing::error!("run_edit_job: job {job_id} produced no chunks - aborting, original document left untouched");
        let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
            .bind("edited content produced no chunks - original document was not modified")
            .bind(job_id)
            .execute(&state.db)
            .await;
        return;
    }

    // Everything succeeded - now, and only now, replace the old records.
    if let Err(e) = sqlx::query("DELETE FROM kb_records WHERE id = ANY($1)")
        .bind(&old_record_ids)
        .execute(&state.db)
        .await
    {
        tracing::error!("run_edit_job: job {job_id} failed to delete old records: {e}");
        let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
            .bind(format!("failed to replace old content: {e}"))
            .bind(job_id)
            .execute(&state.db)
            .await;
        return;
    }

    let mut first_record_id: Option<Uuid> = None;
    let mut inserted = 0;
    for (i, (chunk_title, embedding, chunk)) in prepared.into_iter().enumerate() {
        let record_id = Uuid::new_v4();
        let insert_result = sqlx::query(
            "INSERT INTO kb_records (id, domain_id, title, base_title, chunk_index, filename, content, embedding) VALUES ($1, $2, $3, $4, $5, NULL, $6, $7)",
        )
        .bind(record_id)
        .bind(domain_id)
        .bind(&chunk_title)
        .bind(&title)
        .bind((i + 1) as i32)
        .bind(&chunk)
        .bind(embedding)
        .execute(&state.db)
        .await;

        match insert_result {
            Ok(_) => {
                if first_record_id.is_none() {
                    first_record_id = Some(record_id);
                }
                inserted += 1;
            }
            Err(e) => tracing::error!("run_edit_job: job {job_id} DB insert FAILED for chunk {}: {e}", i + 1),
        }
    }

    if inserted == 0 {
        tracing::error!("run_edit_job: job {job_id} FAILED to insert any new chunks after deleting old ones - document is now gone, needs manual re-creation");
        let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
            .bind("critical: old content deleted but new content failed to insert - please re-add this document")
            .bind(job_id)
            .execute(&state.db)
            .await;
        return;
    }

    tracing::info!("run_edit_job: job {job_id} SUCCESS, {inserted} new chunk(s)");
    let _ = sqlx::query(
        "UPDATE kb_jobs SET status = 'done', record_id = $1, content_length = $2, chunks_created = $3, updated_at = now() WHERE id = $4",
    )
    .bind(first_record_id)
    .bind(content.len() as i32)
    .bind(inserted)
    .bind(job_id)
    .execute(&state.db)
    .await;
}

/// Shared tail for any background job: chunk the final plain-text content,
/// embed and insert each chunk as its own record, then update the job row
/// with the outcome. Used by both file-upload jobs and rich-text jobs.
async fn finish_job_with_content(
    state: Arc<AppState>,
    job_id: Uuid,
    domain_id: Uuid,
    title: String,
    filename: Option<String>,
    content: String,
) {
    let chunks = core::chunk_content(&content);
    tracing::info!("finish_job_with_content: job {job_id} split into {} chunk(s)", chunks.len());

    let mut first_record_id: Option<Uuid> = None;
    let mut inserted = 0;

    for (i, chunk) in chunks.iter().enumerate() {
        let chunk_title = if chunks.len() > 1 {
            format!("{title} (part {}/{})", i + 1, chunks.len())
        } else {
            title.clone()
        };

        let embedding = match core::embed_text(&state, chunk).await {
            Ok(e) => e,
            Err(e) => {
                tracing::error!("finish_job_with_content: job {job_id} embedding FAILED for chunk {}: {e}", i + 1);
                continue; // keep whatever chunks succeed rather than failing the whole job
            }
        };

        let record_id = Uuid::new_v4();
        let insert_result = sqlx::query(
            "INSERT INTO kb_records (id, domain_id, title, base_title, chunk_index, filename, content, embedding) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(record_id)
        .bind(domain_id)
        .bind(&chunk_title)
        .bind(&title)
        .bind((i + 1) as i32)
        .bind(&filename)
        .bind(chunk)
        .bind(embedding)
        .execute(&state.db)
        .await;

        match insert_result {
            Ok(_) => {
                if first_record_id.is_none() {
                    first_record_id = Some(record_id);
                }
                inserted += 1;
            }
            Err(e) => tracing::error!("finish_job_with_content: job {job_id} DB insert FAILED for chunk {}: {e}", i + 1),
        }
    }

    if inserted == 0 {
        tracing::error!("finish_job_with_content: job {job_id} FAILED - no chunks succeeded");
        let _ = sqlx::query("UPDATE kb_jobs SET status = 'failed', error = $1, updated_at = now() WHERE id = $2")
            .bind("all chunks failed (embedding or insert errors on every chunk)")
            .bind(job_id)
            .execute(&state.db)
            .await;
        return;
    }

    tracing::info!("finish_job_with_content: job {job_id} SUCCESS, {inserted}/{} chunks ({} chars total)", chunks.len(), content.len());
    let _ = sqlx::query(
        "UPDATE kb_jobs SET status = 'done', record_id = $1, content_length = $2, chunks_created = $3, updated_at = now() WHERE id = $4",
    )
    .bind(first_record_id)
    .bind(content.len() as i32)
    .bind(inserted)
    .bind(job_id)
    .execute(&state.db)
    .await;
}

async fn get_job(State(state): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<Uuid>) -> impl IntoResponse {
    let row = sqlx::query_as::<_, (String, String, Option<Uuid>, Option<i32>, Option<i32>, Option<String>)>(
        "SELECT status, title, record_id, content_length, chunks_created, error FROM kb_jobs WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await;

    match row {
        Ok(Some((status, title, record_id, content_length, chunks_created, error))) => Json(json!({
            "status": status,
            "title": title,
            "record_id": record_id,
            "content_length": content_length,
            "chunks_created": chunks_created,
            "error": error,
        }))
        .into_response(),
        Ok(None) => err_json(StatusCode::NOT_FOUND, "job not found"),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

async fn get_record(State(state): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<Uuid>) -> impl IntoResponse {
    let row = sqlx::query_as::<_, (String, String, String)>(
        "SELECT r.title, r.content, d.name FROM kb_records r JOIN kb_domains d ON d.id = r.domain_id WHERE r.id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await;

    match row {
        Ok(Some((title, content, domain))) => Json(json!({ "title": title, "content": content, "domain": domain })).into_response(),
        Ok(None) => err_json(StatusCode::NOT_FOUND, "record not found"),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

async fn delete_record(State(state): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<Uuid>) -> impl IntoResponse {
    let result = sqlx::query("DELETE FROM kb_records WHERE id = $1").bind(id).execute(&state.db).await;
    match result {
        Ok(_) => Json(json!({ "ok": true })).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("delete failed: {e}")),
    }
}

// ---------- Settings ----------

async fn get_settings(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let settings = state.settings.read().await.clone();
    Json(settings).into_response()
}

async fn update_settings(State(state): State<Arc<AppState>>, Json(new_settings): Json<core::Settings>) -> impl IntoResponse {
    if new_settings.vision_model.trim().is_empty() || new_settings.embed_model.trim().is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "vision_model and embed_model cannot be empty");
    }
    if new_settings.vision_prompt.trim().is_empty() {
        return err_json(StatusCode::BAD_REQUEST, "vision_prompt cannot be empty");
    }
    if new_settings.max_pages < 1 || new_settings.vision_concurrency < 1 || new_settings.document_workers < 1 || new_settings.ollama_timeout_secs < 1 {
        return err_json(StatusCode::BAD_REQUEST, "max_pages, vision_concurrency, document_workers, and ollama_timeout_secs must be at least 1");
    }

    if let Err(e) = core::save_settings(&state.db, &new_settings).await {
        tracing::error!("update_settings: failed to save: {e}");
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to save settings: {e}"));
    }

    *state.settings.write().await = new_settings;
    tracing::info!("settings updated");

    Json(json!({ "ok": true })).into_response()
}

// ---------- Search ----------

async fn search(State(state): State<Arc<AppState>>, Query(params): Query<HashMap<String, String>>) -> impl IntoResponse {
    let Some(query) = params.get("query").cloned() else {
        return err_json(StatusCode::BAD_REQUEST, "query param required");
    };
    let domain = params.get("domain").cloned();
    let top_k: i64 = params.get("top_k").and_then(|s| s.parse().ok()).unwrap_or(5);

    let embedding = match core::embed_text(&state, &query).await {
        Ok(e) => e,
        Err(e) => return err_json(StatusCode::BAD_GATEWAY, format!("query embedding failed: {e}")),
    };

    let rows = if let Some(domain_name) = domain {
        sqlx::query_as::<_, (String, String, String, f64)>(
            "SELECT r.title, d.name, r.content, (r.embedding <=> $1) as distance
             FROM kb_records r JOIN kb_domains d ON d.id = r.domain_id
             WHERE d.name = $2 ORDER BY r.embedding <=> $1 LIMIT $3",
        )
        .bind(&embedding)
        .bind(domain_name)
        .bind(top_k)
        .fetch_all(&state.db)
        .await
    } else {
        sqlx::query_as::<_, (String, String, String, f64)>(
            "SELECT r.title, d.name, r.content, (r.embedding <=> $1) as distance
             FROM kb_records r JOIN kb_domains d ON d.id = r.domain_id
             ORDER BY r.embedding <=> $1 LIMIT $2",
        )
        .bind(&embedding)
        .bind(top_k)
        .fetch_all(&state.db)
        .await
    };

    match rows {
        Ok(rows) => {
            let results: Vec<Value> = rows
                .into_iter()
                .map(|(title, domain, content, distance)| {
                    let snippet: String = content.chars().take(1000).collect();
                    json!({ "title": title, "domain": domain, "snippet": snippet, "relevance": 1.0 - distance })
                })
                .collect();
            Json(results).into_response()
        }
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("search failed: {e}")),
    }
}

/// Kicks off a web search job for the browser frontend - same underlying
/// job system (search_jobs table, JobWork::WebSearch) the MCP search_web
/// tool uses, just a plain HTTP entry point instead of an MCP call.
async fn start_web_search_http(State(state): State<Arc<AppState>>, Query(params): Query<HashMap<String, String>>) -> impl IntoResponse {
    let Some(query) = params.get("query").cloned() else {
        return err_json(StatusCode::BAD_REQUEST, "query param required");
    };

    let job_id = Uuid::new_v4();
    let insert_result = sqlx::query("INSERT INTO search_jobs (id, status) VALUES ($1, 'processing')")
        .bind(job_id)
        .execute(&state.db)
        .await;
    if let Err(e) = insert_result {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to create job: {e}"));
    }

    let params_vec = vec![("q".to_string(), query), ("count".to_string(), "6".to_string())];
    if let Err(e) = state.job_tx.send(core::JobWork::WebSearch { job_id, endpoint: "search".to_string(), params: params_vec }) {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("failed to queue job: {e}"));
    }

    Json(json!({ "ok": true, "job_id": job_id })).into_response()
}

/// Polls a web search job for the browser frontend - returns parsed
/// results directly once done, so the frontend doesn't need to know
/// agent-search's raw JSON shape itself.
async fn get_web_search_status_http(State(state): State<Arc<AppState>>, Path(id): Path<Uuid>) -> impl IntoResponse {
    let row = sqlx::query_as::<_, (String, Option<String>, Option<String>)>(
        "SELECT status, result_text, error FROM search_jobs WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(&state.db)
    .await;

    match row {
        Ok(Some((status, result_text, error))) => {
            if status == "done" {
                let parsed: Value = result_text
                    .as_deref()
                    .and_then(|s| serde_json::from_str(s).ok())
                    .unwrap_or(json!({}));
                let results = parsed.get("results").cloned().unwrap_or(json!([]));
                Json(json!({ "status": "done", "results": results })).into_response()
            } else if status == "failed" {
                Json(json!({ "status": "failed", "error": error })).into_response()
            } else {
                Json(json!({ "status": status })).into_response()
            }
        }
        Ok(None) => err_json(StatusCode::NOT_FOUND, "no job found with that id"),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

// ---------- MCP tools ----------

#[derive(Clone)]
struct KnowledgeMcp {
    state: Arc<AppState>,
    tool_router: rmcp::handler::server::router::tool::ToolRouter<Self>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct SearchRequest {
    /// The search query.
    query: String,
    /// Optional domain name to restrict the search to. Omit to search all domains.
    domain: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct CreateDomainMcpRequest {
    name: String,
    description: Option<String>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct AddRecordRequest {
    /// Name of an existing domain to save this into. Check list_domains first.
    domain: String,
    /// A short, descriptive title for this finding.
    title: String,
    /// The synthesized text content to persist.
    content: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct UpdateRecordRequest {
    /// The record's id, as returned by search_knowledge (a UUID string).
    record_id: String,
    /// The full corrected content to replace the record's existing content with.
    content: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct DeleteRecordRequest {
    /// The record's id, as returned by search_knowledge (a UUID string).
    record_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct GetDescribeResultRequest {
    /// The job id returned by rag-upload's describe_attached_document tool.
    job_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct SearchWebRequest {
    /// The search query.
    query: String,
    /// Search style: "general" (default), "deep" (query expansion, more
    /// thorough, slower), "extract" (search plus inline page content in
    /// one call), "academic", "news", "code", or "reference".
    #[serde(default)]
    mode: Option<String>,
    /// Number of results to return.
    #[serde(default)]
    count: Option<u32>,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct GetSearchResultRequest {
    /// The job id returned by search_web or read_url.
    job_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct ReadUrlRequest {
    /// The URL to read.
    url: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct GetDocumentByTitleRequest {
    /// Title or filename to match (case-insensitive substring match).
    title: String,
    /// Optional domain name to scope the search to.
    domain: Option<String>,
}

#[rmcp::tool_router]
impl KnowledgeMcp {
    fn new(state: Arc<AppState>) -> Self {
        Self { state, tool_router: Self::tool_router() }
    }

    #[rmcp::tool(description = "Search the shared knowledge base across all agents. Returns relevant text results with record id, source title, domain, and content. The id can be passed to update_record or delete_record to keep the knowledge base current. Optionally scope to a specific domain.")]
    async fn search_knowledge(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<SearchRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let embedding = core::embed_text(&self.state, &req.query)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let rows = if let Some(domain_name) = &req.domain {
            sqlx::query_as::<_, (Uuid, String, String, String, f64)>(
                "SELECT r.id, r.title, d.name, r.content, (r.embedding <=> $1) as distance
                 FROM kb_records r JOIN kb_domains d ON d.id = r.domain_id
                 WHERE d.name = $2 ORDER BY r.embedding <=> $1 LIMIT 5",
            )
            .bind(&embedding)
            .bind(domain_name)
            .fetch_all(&self.state.db)
            .await
        } else {
            sqlx::query_as::<_, (Uuid, String, String, String, f64)>(
                "SELECT r.id, r.title, d.name, r.content, (r.embedding <=> $1) as distance
                 FROM kb_records r JOIN kb_domains d ON d.id = r.domain_id
                 ORDER BY r.embedding <=> $1 LIMIT 5",
            )
            .bind(&embedding)
            .fetch_all(&self.state.db)
            .await
        }
        .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        if rows.is_empty() {
            return Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
                "No results found.".to_string(),
            )]));
        }

        let mut out = String::new();
        for (id, title, domain, content, distance) in rows {
            let relevance = 1.0 - distance;
            out.push_str(&format!("### {title} (id: {id}, domain: {domain}, relevance: {relevance:.2})\n{content}\n\n"));
        }

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(out)]))
    }

    #[rmcp::tool(description = "List all knowledge domains currently available in the shared knowledge base.")]
    async fn list_domains(&self) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let rows = sqlx::query_as::<_, (String, Option<String>)>("SELECT name, description FROM kb_domains ORDER BY name")
            .fetch_all(&self.state.db)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        if rows.is_empty() {
            return Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
                "No domains exist yet.".to_string(),
            )]));
        }

        let out = rows
            .into_iter()
            .map(|(name, desc)| format!("- {name}: {}", desc.unwrap_or_else(|| "(no description)".to_string())))
            .collect::<Vec<_>>()
            .join("\n");

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(out)]))
    }

    #[rmcp::tool(description = "Create a new knowledge domain. Check list_domains first and prefer reusing an existing domain over creating a near-duplicate.")]
    async fn create_domain(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<CreateDomainMcpRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let id = Uuid::new_v4();
        sqlx::query("INSERT INTO kb_domains (id, name, description) VALUES ($1, $2, $3)")
            .bind(id)
            .bind(&req.name)
            .bind(&req.description)
            .execute(&self.state.db)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(format!("create failed (name may already exist): {e}"), None))?;

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
            format!("Created domain '{}'", req.name),
        )]))
    }

    #[rmcp::tool(description = "Persist a synthesized text finding (e.g. research results, evergreen facts) directly into a domain — for text you've already written, not for uploading a document file. The domain must already exist; check list_domains first.")]
    async fn add_record(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<AddRecordRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;

        let domain_id: Option<Uuid> = sqlx::query_scalar("SELECT id FROM kb_domains WHERE name = $1")
            .bind(&req.domain)
            .fetch_optional(&self.state.db)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let Some(domain_id) = domain_id else {
            return Err(rmcp::ErrorData::invalid_params(
                format!("domain '{}' does not exist — call create_domain first, or check list_domains for the correct name", req.domain),
                None,
            ));
        };

        let embedding = core::embed_text(&self.state, &req.content)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let id = Uuid::new_v4();
        sqlx::query(
            "INSERT INTO kb_records (id, domain_id, title, base_title, filename, content, embedding) VALUES ($1, $2, $3, $4, NULL, $5, $6)",
        )
        .bind(id)
        .bind(domain_id)
        .bind(&req.title)
        .bind(&req.title)
        .bind(&req.content)
        .bind(embedding)
        .execute(&self.state.db)
        .await
        .map_err(|e| rmcp::ErrorData::internal_error(format!("insert failed: {e}"), None))?;

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
            format!("Saved '{}' to domain '{}'", req.title, req.domain),
        )]))
    }

    #[rmcp::tool(description = "Update an existing record's content by id (from a search_knowledge result). Use this when a previously-stored fact has changed or is outdated — search first to find the exact record id, then replace its content with the corrected version. Re-embeds automatically.")]
    async fn update_record(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<UpdateRecordRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;

        let record_id = Uuid::parse_str(&req.record_id)
            .map_err(|e| rmcp::ErrorData::invalid_params(format!("'{}' is not a valid record id: {e}", req.record_id), None))?;

        let embedding = core::embed_text(&self.state, &req.content)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let result = sqlx::query("UPDATE kb_records SET content = $1, embedding = $2 WHERE id = $3")
            .bind(&req.content)
            .bind(embedding)
            .bind(record_id)
            .execute(&self.state.db)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(format!("update failed: {e}"), None))?;

        if result.rows_affected() == 0 {
            return Err(rmcp::ErrorData::invalid_params(
                format!("no record found with id {record_id}"),
                None,
            ));
        }

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
            format!("Updated record {record_id}"),
        )]))
    }

    #[rmcp::tool(description = "Delete a record by id (from a search_knowledge result). Use this when a stored fact is confirmed obsolete or superseded and should be removed entirely, rather than left to conflict with current information.")]
    async fn delete_record(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<DeleteRecordRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;

        let record_id = Uuid::parse_str(&req.record_id)
            .map_err(|e| rmcp::ErrorData::invalid_params(format!("'{}' is not a valid record id: {e}", req.record_id), None))?;

        let result = sqlx::query("DELETE FROM kb_records WHERE id = $1")
            .bind(record_id)
            .execute(&self.state.db)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(format!("delete failed: {e}"), None))?;

        if result.rows_affected() == 0 {
            return Err(rmcp::ErrorData::invalid_params(
                format!("no record found with id {record_id}"),
                None,
            ));
        }

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
            format!("Deleted record {record_id}"),
        )]))
    }

    #[rmcp::tool(description = "Poll the status/result of a document-description job started via rag-upload's describe_attached_document tool. Returns status 'processing', 'done' (with the full described text), or 'failed' (with an error). Call this in a loop with a short pause between calls until status is done or failed - do not call once and give up if it says processing.")]
    async fn get_describe_result(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<GetDescribeResultRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let job_id = Uuid::parse_str(&req.job_id)
            .map_err(|e| rmcp::ErrorData::invalid_params(format!("'{}' is not a valid job id: {e}", req.job_id), None))?;

        let row = sqlx::query_as::<_, (String, Option<String>, Option<String>)>(
            "SELECT status, result_text, error FROM describe_jobs WHERE id = $1",
        )
        .bind(job_id)
        .fetch_optional(&self.state.db)
        .await
        .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let Some((status, result_text, error)) = row else {
            return Err(rmcp::ErrorData::invalid_params(format!("no describe job found with id {job_id}"), None));
        };

        let out = match status.as_str() {
            "done" => format!("status: done\n\n{}", result_text.unwrap_or_default()),
            "failed" => format!("status: failed\nerror: {}", error.unwrap_or_default()),
            other => format!("status: {other} - still working, poll again shortly"),
        };

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(out)]))
    }

    #[rmcp::tool(description = "STATUS: processing - this starts a live web search (self-hosted, free, no API key or quota - not Tavily). Required next steps: 1) wait a few seconds, 2) call get_search_result with the returned job_id, 3) if status is 'processing', wait and call again, repeating until status is 'done' or 'failed' - do not stop after one check. mode picks the search style: 'general' (default, broad web), 'deep' (query expansion, more thorough, slower), 'extract' (search plus inline page content in one call), 'academic', 'news', 'code', or 'reference'. This is the tool to use instead of any Tavily-based research tool when that quota is exhausted or unavailable.")]
    async fn search_web(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<SearchWebRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let job_id = Uuid::new_v4();

        let (endpoint, mut params_vec) = match req.mode.as_deref() {
            Some("deep") => ("search/deep".to_string(), vec![]),
            Some("extract") => ("search/extract".to_string(), vec![]),
            Some(other @ ("academic" | "news" | "code" | "reference")) => {
                ("search".to_string(), vec![("mode".to_string(), other.to_string())])
            }
            _ => ("search".to_string(), vec![]),
        };
        params_vec.push(("q".to_string(), req.query.clone()));
        if let Some(count) = req.count {
            params_vec.push(("count".to_string(), count.to_string()));
        }

        let insert_result = sqlx::query("INSERT INTO search_jobs (id, status) VALUES ($1, 'processing')")
            .bind(job_id)
            .execute(&self.state.db)
            .await;
        if let Err(e) = insert_result {
            return Err(rmcp::ErrorData::internal_error(format!("failed to create job: {e}"), None));
        }

        if let Err(e) = self.state.job_tx.send(core::JobWork::WebSearch { job_id, endpoint, params: params_vec }) {
            return Err(rmcp::ErrorData::internal_error(format!("failed to queue search job: {e}"), None));
        }

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(format!(
            "STATUS: processing. job_id: {job_id}. Required next steps: 1) wait a few seconds, 2) call get_search_result with job_id=\"{job_id}\", 3) if status is 'processing', wait and call again, repeating until status is 'done' or 'failed'. Do not present anything to the user before that point."
        ))]))
    }

    #[rmcp::tool(description = "Poll the status/result of a search job started by search_web or read_url. Returns status 'processing', 'done' (with the full JSON result from agent-search), or 'failed' (with an error). Call this in a loop with a short pause between calls until status is done or failed - do not call once and give up if it says processing.")]
    async fn get_search_result(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<GetSearchResultRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let job_id = Uuid::parse_str(&req.job_id)
            .map_err(|e| rmcp::ErrorData::invalid_params(format!("'{}' is not a valid job id: {e}", req.job_id), None))?;

        let row = sqlx::query_as::<_, (String, Option<String>, Option<String>)>(
            "SELECT status, result_text, error FROM search_jobs WHERE id = $1",
        )
        .bind(job_id)
        .fetch_optional(&self.state.db)
        .await
        .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let Some((status, result_text, error)) = row else {
            return Err(rmcp::ErrorData::invalid_params(format!("no search job found with id {job_id}"), None));
        };

        let out = match status.as_str() {
            "done" => format!("status: done\n\n{}", result_text.unwrap_or_default()),
            "failed" => format!("status: failed\nerror: {}", error.unwrap_or_default()),
            other => format!("status: {other} - still working, poll again shortly"),
        };

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(out)]))
    }

    #[rmcp::tool(description = "STATUS: processing - starts reading a specific URL's content (self-hosted, escalating extraction: direct fetch, readability scoring, Wayback Machine fallback, etc). Required next steps: 1) wait a few seconds, 2) call get_search_result with the returned job_id, 3) repeat until status is 'done' or 'failed'.")]
    async fn read_url(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<ReadUrlRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let job_id = Uuid::new_v4();

        let insert_result = sqlx::query("INSERT INTO search_jobs (id, status) VALUES ($1, 'processing')")
            .bind(job_id)
            .execute(&self.state.db)
            .await;
        if let Err(e) = insert_result {
            return Err(rmcp::ErrorData::internal_error(format!("failed to create job: {e}"), None));
        }

        let params_vec = vec![("url".to_string(), req.url.clone())];
        if let Err(e) = self.state.job_tx.send(core::JobWork::WebSearch { job_id, endpoint: "read".to_string(), params: params_vec }) {
            return Err(rmcp::ErrorData::internal_error(format!("failed to queue read job: {e}"), None));
        }

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(format!(
            "STATUS: processing. job_id: {job_id}. Required next steps: 1) wait a few seconds, 2) call get_search_result with job_id=\"{job_id}\", 3) if status is 'processing', wait and call again, repeating until status is 'done' or 'failed'. Do not present anything to the user before that point."
        ))]))
    }

    #[rmcp::tool(description = "Fetch a document's COMPLETE content by title match, across every chunk it was split into — not a similarity-ranked subset like search_knowledge. Use this when you need the full, guaranteed-complete content of one specific known document (e.g. an assignment template by its filename or title), not a topic search. Matches on a case-insensitive substring of the title, optionally scoped to a domain. If multiple different documents match ambiguously, returns their titles so you can narrow the search rather than guessing which one was meant.")]
    async fn get_document_by_title(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<GetDocumentByTitleRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;

        let rows = if let Some(domain_name) = &req.domain {
            sqlx::query_as::<_, (String, i32, String)>(
                "SELECT r.base_title, r.chunk_index, r.content FROM kb_records r
                 JOIN kb_domains d ON d.id = r.domain_id
                 WHERE d.name = $1 AND r.base_title ILIKE '%' || $2 || '%'
                 ORDER BY r.base_title, r.chunk_index",
            )
            .bind(domain_name)
            .bind(&req.title)
            .fetch_all(&self.state.db)
            .await
        } else {
            sqlx::query_as::<_, (String, i32, String)>(
                "SELECT base_title, chunk_index, content FROM kb_records
                 WHERE base_title ILIKE '%' || $1 || '%'
                 ORDER BY base_title, chunk_index",
            )
            .bind(&req.title)
            .fetch_all(&self.state.db)
            .await
        }
        .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        if rows.is_empty() {
            return Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
                format!("No document found matching '{}'.", req.title),
            )]));
        }

        let distinct_titles: std::collections::BTreeSet<&str> = rows.iter().map(|(t, _, _)| t.as_str()).collect();
        if distinct_titles.len() > 1 {
            let list = distinct_titles.into_iter().collect::<Vec<_>>().join("', '");
            return Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(
                format!("Multiple documents match '{}': '{list}'. Call again with a more specific title.", req.title),
            )]));
        }

        let full_title = &rows[0].0;
        let mut out = format!("# {full_title} ({} chunk(s))\n\n", rows.len());
        for (_, _, content) in &rows {
            out.push_str(content);
            out.push_str("\n\n");
        }

        Ok(rmcp::model::CallToolResult::success(vec![rmcp::model::Content::text(out)]))
    }
}

#[rmcp::tool_handler]
impl rmcp::ServerHandler for KnowledgeMcp {
    fn get_info(&self) -> rmcp::model::ServerInfo {
        rmcp::model::ServerInfo {
            capabilities: rmcp::model::ServerCapabilities::builder().enable_tools().build(),
            instructions: Some("Shared knowledge base search, scoped by domain, available to any agent.".to_string()),
            ..Default::default()
        }
    }
}

// ---------- Web UI ----------

const SHARED_CSS: &str = r#"
  body { font-family: system-ui, sans-serif; margin: 0; padding: 0; background: #0d0d0d; color: #e5e5e5; }
  .container { max-width: 900px; margin: 0 auto; padding: 0 1rem 3rem; }
  nav { display: flex; gap: 0.3rem; padding: 1rem 1.5rem; border-bottom: 1px solid #262626; margin-bottom: 2rem; align-items: center; }
  nav .brand { font-weight: 700; margin-right: 1.5rem; color: #eee; }
  nav a { color: #999; text-decoration: none; padding: 0.5rem 0.9rem; border-radius: 6px; font-size: 0.9rem; }
  nav a:hover { color: #ddd; background: #1a1a1a; }
  nav a.active { color: #fff; background: #232323; }
  h1 { font-size: 1.4rem; }
  h2 { font-size: 1.1rem; margin-top: 1.2rem; }
  h3 { font-size: 0.95rem; }
  input, select, textarea { background: #161616; border: 1px solid #333; color: #eee; padding: 0.5rem; border-radius: 4px; font-size: 0.9rem; }
  input[type=text], textarea { width: 100%; box-sizing: border-box; margin-bottom: 0.6rem; }
  button { background: #4a7a4a; color: white; border: none; padding: 0.5rem 1rem; border-radius: 4px; cursor: pointer; }
  button:hover { background: #5a9a5a; }
  button.secondary { background: #444; }
  button.danger { background: #b85450; }
  button.danger:hover { background: #d66; }
  .section { margin-top: 2rem; border-top: 1px solid #262626; padding-top: 1.5rem; }
  .subtext { font-size: 0.82rem; color: #888; margin: 0.2rem 0 0.7rem; }
  .log-line { font-size: 0.85rem; padding: 0.15rem 0; }
  .result { border: 1px solid #333; border-radius: 6px; padding: 0.9rem; margin-bottom: 0.7rem; }
  .result h3 { margin: 0 0 0.3rem; color: #81c784; }
  .result .meta { font-size: 0.75rem; color: #888; margin-bottom: 0.4rem; }
  .domain-group { margin-bottom: 1.6rem; }
  .domain-group h2 { color: #81c784; border-bottom: 1px solid #262626; padding-bottom: 0.4rem; }
  .record-row { display: flex; justify-content: space-between; align-items: center; padding: 0.5rem 0; border-bottom: 1px solid #1a1a1a; font-size: 0.88rem; cursor: pointer; }
  .record-row:hover { color: #fff; }
  .record-content { display: none; font-size: 0.85rem; color: #bbb; white-space: pre-wrap; padding: 0.6rem; background: #141414; border-radius: 4px; margin: 0.3rem 0 0.6rem; max-height: 400px; overflow-y: auto; }
  .record-content.open { display: block; }
  .domain-tag { display: inline-block; background: #2a3a2a; color: #81c784; padding: 0.15rem 0.5rem; border-radius: 3px; font-size: 0.78rem; margin: 0.15rem; }
  #drop { border: 2px dashed #555; border-radius: 8px; padding: 1.4rem 1rem; text-align: center; cursor: pointer; }
  #drop.hover { border-color: #6c8ebf; background: #14202e; }
  .search-hero { text-align: center; padding: 4rem 1rem 2rem; }
  .search-hero.searched { padding: 1.5rem 1rem 1.5rem; }
  .search-hero h1 { font-size: 2rem; margin-bottom: 1.5rem; }
  .search-hero.searched h1 { font-size: 1.3rem; margin-bottom: 1rem; }
  .search-bar { display: flex; gap: 0.5rem; max-width: 600px; margin: 0 auto; }
  .search-bar input[type=text] { margin-bottom: 0; flex: 1; padding: 0.7rem 1rem; border-radius: 24px; }
  .search-bar select { border-radius: 24px; }
  .search-bar button { border-radius: 24px; padding: 0.6rem 1.4rem; }
"#;

const SHARED_JS: &str = r#"
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

async function populateDomainSelect(selectId, includeAllOption) {
  const res = await fetch('/api/domains');
  const domains = await res.json();
  const sel = document.getElementById(selectId);
  const opts = domains.map(d => `<option value="${escapeHtml(d.name)}">${escapeHtml(d.name)}</option>`).join('');
  sel.innerHTML = (includeAllOption ? '<option value="">All domains</option>' : '') + opts;
  return domains;
}
"#;

fn page_shell(active: &str, title: &str, body: &str, script: &str, extra_head: &str) -> String {
    let nav_link = |path: &str, label: &str| {
        let cls = if active == path { "active" } else { "" };
        format!(r#"<a href="{path}" class="{cls}">{label}</a>"#)
    };

    format!(
        r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title} — Knowledge Service</title>
<style>{SHARED_CSS}</style>
{extra_head}
</head>
<body>
<nav>
  <span class="brand">Knowledge Service</span>
  {nav_search}
  {nav_kb}
  {nav_manage}
  {nav_settings}
</nav>
<div class="container">
{body}
</div>
<script>
{SHARED_JS}
{script}
</script>
</body>
</html>"#,
        nav_search = nav_link("/", "Search"),
        nav_kb = nav_link("/kb", "Knowledge Base"),
        nav_manage = nav_link("/manage", "Manage"),
        nav_settings = nav_link("/settings", "Settings"),
    )
}

// ---------- Page 1: Search (Google-esque homepage) ----------

async fn search_page() -> Html<String> {
    let body = r#"
<div class="search-hero" id="hero">
  <h1>Search</h1>
  <div class="search-bar">
    <input type="text" id="searchQuery" placeholder="Search..." onkeydown="if(event.key==='Enter') doSearch()">
    <select id="searchDomain"></select>
    <button onclick="doSearch()">Search</button>
  </div>
</div>
<div id="results"></div>
"#;

    let script = r#"
populateDomainSelect('searchDomain', true);

function resultBlock(title, meta, snippet, url) {
  const heading = url
    ? `<h3><a href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(title)}</a></h3>`
    : `<h3>${escapeHtml(title)}</h3>`;
  return `<div class="result">${heading}<div class="meta">${meta}</div><div>${escapeHtml(snippet)}</div></div>`;
}

async function doSearch() {
  const query = document.getElementById('searchQuery').value.trim();
  const domain = document.getElementById('searchDomain').value;
  if (!query) return;

  document.getElementById('hero').classList.add('searched');

  const results = document.getElementById('results');
  results.innerHTML = `
    <div class="search-columns">
      <div>
        <h2 class="search-col-heading">From your knowledge base</h2>
        <div id="kbResults"><p style="color:#888;">Searching...</p></div>
      </div>
      <div>
        <h2 class="search-col-heading">From the web</h2>
        <div id="webResults"><p style="color:#888;">Searching...</p></div>
      </div>
    </div>
  `;

  // Knowledge base search is synchronous and fast - render it as soon as it's back.
  const kbUrl = `/api/search?query=${encodeURIComponent(query)}` + (domain ? `&domain=${encodeURIComponent(domain)}` : '');
  fetch(kbUrl).then(r => r.json()).then(data => {
    const kbDiv = document.getElementById('kbResults');
    if (!Array.isArray(data)) { kbDiv.innerHTML = `<p class="subtext">Error: ${escapeHtml(JSON.stringify(data))}</p>`; return; }
    kbDiv.innerHTML = data.length ? data.map(r =>
      resultBlock(r.title, `domain: ${escapeHtml(r.domain)} — relevance: ${r.relevance.toFixed(2)}`, r.snippet + (r.snippet.length >= 1000 ? '...' : ''), null)
    ).join('') : '<p style="color:#888;">No results.</p>';
  }).catch(e => {
    document.getElementById('kbResults').innerHTML = `<p class="subtext">Failed: ${escapeHtml(String(e))}</p>`;
  });

  // Web search is async (agent-search can genuinely take a few seconds) -
  // start the job, then poll until it's done, same pattern used elsewhere
  // in this app for slow background work.
  try {
    const startRes = await fetch(`/api/web-search?query=${encodeURIComponent(query)}`);
    const startData = await startRes.json();
    if (!startData.job_id) {
      document.getElementById('webResults').innerHTML = `<p class="subtext">Failed to start web search.</p>`;
      return;
    }
    pollWebSearch(startData.job_id);
  } catch (e) {
    document.getElementById('webResults').innerHTML = `<p class="subtext">Failed: ${escapeHtml(String(e))}</p>`;
  }
}

async function pollWebSearch(jobId) {
  const webDiv = document.getElementById('webResults');
  for (let attempt = 0; attempt < 30; attempt++) {
    await new Promise(r => setTimeout(r, 1500));
    try {
      const res = await fetch(`/api/web-search/${jobId}`);
      const data = await res.json();
      if (data.status === 'done') {
        const results = data.results || [];
        webDiv.innerHTML = results.length ? results.map(r =>
          resultBlock(r.title, escapeHtml(r.url || ''), r.snippet || r.content || '', r.url)
        ).join('') : '<p style="color:#888;">No web results.</p>';
        return;
      }
      if (data.status === 'failed') {
        webDiv.innerHTML = `<p class="subtext">Web search failed: ${escapeHtml(data.error || 'unknown error')}</p>`;
        return;
      }
      // still processing - keep polling
    } catch (e) {
      webDiv.innerHTML = `<p class="subtext">Failed: ${escapeHtml(String(e))}</p>`;
      return;
    }
  }
  webDiv.innerHTML = '<p class="subtext">Web search is taking longer than expected.</p>';
}
"#;

    let extra_head = r#"
<style>
.search-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; margin-top: 1rem; }
.search-col-heading { font-size: 1rem; color: #aaa; font-weight: 600; margin-bottom: 0.75rem; border-bottom: 1px solid #333; padding-bottom: 0.4rem; }
@media (max-width: 800px) { .search-columns { grid-template-columns: 1fr; } }
</style>
"#;

    Html(page_shell("/", "Search", body, script, extra_head))
}

// ---------- Page 2: Knowledge Base (grouped by domain) ----------

async fn kb_page() -> Html<String> {
    let body = r#"
<h1>Knowledge Base</h1>
<select id="filterDomain" onchange="loadGrouped()" style="margin-bottom:1rem;"></select>
<div id="groupedList">Loading...</div>
"#;

    let script = r#"
populateDomainSelect('filterDomain', true).then(loadGrouped);

async function loadGrouped() {
  const domain = document.getElementById('filterDomain').value;
  const url = domain ? `/api/records?domain=${encodeURIComponent(domain)}` : '/api/records';
  const res = await fetch(url);
  const records = await res.json();
  const container = document.getElementById('groupedList');

  if (!Array.isArray(records) || records.length === 0) {
    container.innerHTML = '<p style="color:#888;">No records yet.</p>';
    return;
  }

  // Group by (domain, base_title) so a multi-chunk document shows as one
  // row instead of one row per chunk — chunking is the right architecture
  // for search quality, but not for browsing.
  const domains = {};
  for (const r of records) {
    if (!domains[r.domain]) domains[r.domain] = {};
    const key = r.base_title || r.title;
    if (!domains[r.domain][key]) {
      domains[r.domain][key] = { title: key, ids: [], created_at: r.created_at };
    }
    domains[r.domain][key].ids.push(r.id); // already in chunk_index order from the API
  }

  container.innerHTML = Object.keys(domains).sort().map(domainName => {
    const docs = Object.values(domains[domainName]).sort((a, b) => a.title.localeCompare(b.title));
    return `
    <div class="domain-group">
      <h2>${escapeHtml(domainName)}</h2>
      ${docs.map(doc => {
        const docId = doc.ids.join(',');
        const partsNote = doc.ids.length > 1 ? ` <span style="color:#888;font-size:0.78rem;">(${doc.ids.length} parts)</span>` : '';
        return `
        <div class="record-row" onclick="toggleContent('${docId}')">
          <span>${escapeHtml(doc.title)}${partsNote}</span>
          <span style="color:#888;font-size:0.8rem;">${new Date(doc.created_at).toLocaleDateString()}</span>
        </div>
        <div class="record-content" id="content-${docId}"></div>
      `;
      }).join('')}
    </div>
  `;
  }).join('');
}

const loadedContent = {};
async function toggleContent(docId) {
  const el = document.getElementById(`content-${docId}`);
  const isOpen = el.classList.contains('open');
  if (isOpen) { el.classList.remove('open'); return; }
  el.classList.add('open');
  if (!loadedContent[docId]) {
    el.textContent = 'Loading...';
    try {
      const ids = docId.split(',');
      // Fetch every chunk and concatenate in order — reconstructs the full
      // document from what's stored as separate, independently-searchable
      // chunks under the hood.
      const results = await Promise.all(ids.map(id => fetch(`/api/records/${id}`).then(r => r.json())));
      el.textContent = results.map(r => r.content || `[failed to load: ${JSON.stringify(r)}]`).join('\n\n');
      loadedContent[docId] = true;
    } catch (e) {
      el.textContent = 'Failed to load: ' + e;
    }
  }
}
"#;

    Html(page_shell("/kb", "Knowledge Base", body, script, ""))
}

// ---------- Page 3: Manage ----------

async fn manage_page() -> Html<String> {
    let body = r#"
<h1>Manage</h1>

<div class="section" style="margin-top:0.5rem;border-top:none;padding-top:0;">
  <h2>Domains</h2>
  <div id="domainList"></div>
  <input type="text" id="newDomainName" placeholder="New domain name">
  <input type="text" id="newDomainDesc" placeholder="Description (optional)">
  <button onclick="createDomain()">Create Domain</button>
</div>

<div class="section">
  <h2>Add a record</h2>
  <select id="uploadDomain"></select>

  <h3>Paste text directly</h3>
  <p class="subtext" style="margin-top:0;">Rich text and images supported — pasted or inserted images are run through the same vision pipeline as uploaded documents, so their content becomes searchable too.</p>
  <div id="editModeNotice" style="display:none;background:#2a2a1a;border:1px solid #665;border-radius:4px;padding:0.5rem 0.7rem;margin-bottom:0.6rem;font-size:0.85rem;color:#dd8;">
    Editing an existing document — saving will replace its current content. <a onclick="cancelEdit(); return false;" style="color:#8cf;cursor:pointer;">Cancel edit</a>
  </div>
  <input type="text" id="recordTitle" placeholder="Title">
  <div id="recordEditor" style="background:#161616;border:1px solid #333;border-top:none;min-height:160px;margin-bottom:0.6rem;color:#eee;"></div>
  <button id="addRecordBtn" onclick="createTextRecord()">Add Record</button>
  <button id="saveEditBtn" onclick="saveEdit()" style="display:none;">Save Edit</button>
  <div id="textUploadStatus" style="margin-top:0.5rem;font-size:0.85rem;"></div>

  <h3 style="margin-top:1.5rem;">Upload files (bulk supported)</h3>
  <p class="subtext" style="margin-top:0;">Each file becomes its own record, titled from its filename. Large or image-heavy documents can take a while.</p>
  <div id="drop">Drag files here, or click to choose (multiple allowed)</div>
  <input type="file" id="recordFiles" multiple style="display:none">
  <div id="fileUploadLog" style="margin-top:0.6rem;"></div>
</div>

<div class="section">
  <h2>Records</h2>
  <select id="filterDomain" onchange="loadRecords()"></select>
  <div id="recordList" style="margin-top:1rem;"></div>
</div>
"#;

    let script = r#"
populateDomainSelect('uploadDomain', false);
populateDomainSelect('filterDomain', true).then(loadRecords);
loadDomainList();

async function loadDomainList() {
  const res = await fetch('/api/domains');
  const domains = await res.json();
  document.getElementById('domainList').innerHTML = domains.length ? domains.map(d =>
    `<div class="record-row">
      <span class="domain-tag">${escapeHtml(d.name)}${d.description ? ' — ' + escapeHtml(d.description) : ''}</span>
      <button class="danger" onclick="deleteDomain('${d.id}', '${escapeHtml(d.name).replace(/'/g,"\\'")}')">Delete</button>
    </div>`
  ).join('') : '<p style="color:#888;">No domains yet.</p>';
}

async function createDomain() {
  const name = document.getElementById('newDomainName').value.trim();
  const description = document.getElementById('newDomainDesc').value.trim();
  if (!name) return;
  const res = await fetch('/api/domains', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ name, description: description || null })
  });
  const data = await res.json();
  if (!res.ok || data.ok === false) { alert('Failed: ' + JSON.stringify(data)); return; }
  document.getElementById('newDomainName').value = '';
  document.getElementById('newDomainDesc').value = '';
  loadDomainList();
  populateDomainSelect('uploadDomain', false);
  populateDomainSelect('filterDomain', true);
}

async function deleteDomain(id, name) {
  if (!confirm(`Delete domain "${name}"? This also deletes every record inside it. This cannot be undone.`)) return;
  const res = await fetch(`/api/domains/${id}`, { method: 'DELETE' });
  const data = await res.json();
  if (!res.ok || data.ok === false) { alert('Failed: ' + JSON.stringify(data)); return; }
  loadDomainList();
  populateDomainSelect('uploadDomain', false);
  populateDomainSelect('filterDomain', true).then(loadRecords);
}

const quill = new Quill('#recordEditor', {
  theme: 'snow',
  placeholder: 'Type or paste content here — formatting and images are supported.',
  modules: {
    toolbar: [
      [{ header: [1, 2, 3, false] }],
      ['bold', 'italic', 'underline'],
      [{ list: 'ordered' }, { list: 'bullet' }],
      ['image', 'link'],
      ['clean']
    ]
  }
});

async function createTextRecord() {
  const domain = document.getElementById('uploadDomain').value;
  const title = document.getElementById('recordTitle').value.trim();
  const html = quill.root.innerHTML;
  const isEmpty = quill.getText().trim().length === 0 && !html.includes('<img');
  const status = document.getElementById('textUploadStatus');
  if (!domain || !title) { alert('Domain and title are required.'); return; }
  if (isEmpty) { alert('Enter some content.'); return; }

  const form = new FormData();
  form.append('domain', domain);
  form.append('title', title);
  form.append('html', html);
  status.textContent = 'Uploading...';

  try {
    const res = await fetch('/api/records', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || data.ok === false) { status.textContent = 'Failed: ' + JSON.stringify(data); return; }

    if (data.job_id) {
      // Images (if any) go through the vision pipeline in the background —
      // reuse the same polling logic already built for file uploads.
      const fakeLine = { textContent: '', style: {} };
      status.textContent = 'Processing (this can take a while if images were included)...';
      await pollJob(data.job_id, fakeLine, title);
      status.textContent = fakeLine.textContent.replace('✓', 'Added:').replace('✗', 'Failed:');
    } else {
      status.textContent = `Added (${data.content_length} chars).`;
    }

    document.getElementById('recordTitle').value = '';
    quill.setContents([]);
    loadRecords();
  } catch (e) {
    status.textContent = 'Failed: ' + e;
  }
}

function titleFromFilename(filename) {
  const idx = filename.lastIndexOf('.');
  return idx > 0 ? filename.slice(0, idx) : filename;
}

async function pollJob(jobId, line, filename) {
  const startedAt = Date.now();
  while (true) {
    await new Promise(r => setTimeout(r, 3000));
    const elapsed = Math.floor((Date.now() - startedAt) / 1000);
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      const data = await res.json();
      if (!res.ok) {
        line.textContent = `✗ ${filename}: ${JSON.stringify(data)}`;
        line.style.color = '#e57373';
        return;
      }
      if (data.status === 'processing') {
        line.textContent = `⏳ ${filename}: processing (${elapsed}s)...`;
        continue;
      }
      if (data.status === 'done') {
        const chunkNote = data.chunks_created > 1 ? `, ${data.chunks_created} chunks` : '';
        line.textContent = `✓ ${filename} (${data.content_length} chars extracted${chunkNote}, ${elapsed}s)`;
        line.style.color = '#81c784';
        return;
      }
      // failed
      line.textContent = `✗ ${filename}: ${data.error}`;
      line.style.color = '#e57373';
      return;
    } catch (e) {
      line.textContent = `⏳ ${filename}: still processing (${elapsed}s, poll failed: ${e})...`;
    }
  }
}

async function uploadFilesBulk(files) {
  const domain = document.getElementById('uploadDomain').value;
  const log = document.getElementById('fileUploadLog');
  if (!domain) { alert('Select a domain first.'); return; }
  if (!files || files.length === 0) return;

  const pollPromises = [];

  for (const file of files) {
    const line = document.createElement('div');
    line.className = 'log-line';
    line.textContent = `Uploading ${file.name}...`;
    log.prepend(line);

    const form = new FormData();
    form.append('domain', domain);
    form.append('title', titleFromFilename(file.name));
    form.append('file', file);

    try {
      const res = await fetch('/api/records', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok || data.ok === false) {
        line.textContent = `✗ ${file.name}: ${JSON.stringify(data)}`;
        line.style.color = '#e57373';
        continue;
      }
      if (data.job_id) {
        // Slow (vision) path — background job, poll for completion.
        // Fired without awaiting here so multiple files' jobs run/poll concurrently.
        pollPromises.push(pollJob(data.job_id, line, file.name));
      } else {
        // Fast (txt/md) path — already finished synchronously.
        line.textContent = `✓ ${file.name} (${data.content_length} chars extracted)`;
        line.style.color = '#81c784';
      }
    } catch (e) {
      line.textContent = `✗ ${file.name}: ${e}`;
      line.style.color = '#e57373';
    }
  }

  await Promise.all(pollPromises);
  loadRecords();
}

const drop = document.getElementById('drop');
const fileInputBulk = document.getElementById('recordFiles');
drop.onclick = () => fileInputBulk.click();
drop.ondragover = e => { e.preventDefault(); drop.classList.add('hover'); };
drop.ondragleave = () => drop.classList.remove('hover');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('hover'); uploadFilesBulk(e.dataTransfer.files); };
fileInputBulk.onchange = () => uploadFilesBulk(fileInputBulk.files);

async function loadRecords() {
  const domain = document.getElementById('filterDomain').value;
  const url = domain ? `/api/records?domain=${encodeURIComponent(domain)}` : '/api/records';
  const res = await fetch(url);
  const records = await res.json();

  if (!Array.isArray(records) || records.length === 0) {
    document.getElementById('recordList').innerHTML = '<p style="color:#888;">No records.</p>';
    return;
  }

  // Group by (domain, base_title) so a multi-chunk document shows as one
  // row with one delete/edit action, instead of needing to touch 20
  // chunks individually to change one document.
  const docs = {};
  for (const r of records) {
    const key = `${r.domain}::${r.base_title || r.title}`;
    if (!docs[key]) {
      docs[key] = { title: r.base_title || r.title, domain: r.domain, ids: [] };
    }
    docs[key].ids.push(r.id);
  }

  const docList = Object.values(docs).sort((a, b) => a.title.localeCompare(b.title));

  document.getElementById('recordList').innerHTML = docList.map(doc => {
    const partsNote = doc.ids.length > 1 ? ` <span style="color:#888;font-size:0.78rem;">(${doc.ids.length} parts)</span>` : '';
    const idsAttr = doc.ids.join(',');
    const titleEsc = escapeHtml(doc.title).replace(/'/g,"\\'");
    const domainEsc = escapeHtml(doc.domain).replace(/'/g,"\\'");
    return `<div class="record-row">
      <span>${escapeHtml(doc.title)}${partsNote} <span style="color:#666;">(${escapeHtml(doc.domain)})</span></span>
      <span>
        <button class="secondary" onclick="editDocument('${idsAttr}', '${titleEsc}', '${domainEsc}')">Edit</button>
        <button class="danger" onclick="deleteDocument('${idsAttr}', '${titleEsc}')">Delete</button>
      </span>
    </div>`;
  }).join('');
}

async function deleteDocument(idsStr, title) {
  const ids = idsStr.split(',');
  const label = ids.length > 1 ? `"${title}" and all ${ids.length} of its parts` : `"${title}"`;
  if (!confirm(`Delete ${label}? This cannot be undone.`)) return;
  await Promise.all(ids.map(id => fetch(`/api/records/${id}`, { method: 'DELETE' })));
  loadRecords();
}

let editingRecordIds = null;
let editingOriginalTitle = null;

async function editDocument(idsStr, title, domainName) {
  const ids = idsStr.split(',');
  // Fetch and concatenate every chunk in order, same as the Knowledge Base
  // page's expand view - this is the full current content to edit.
  const results = await Promise.all(ids.map(id => fetch(`/api/records/${id}`).then(r => r.json())));
  const fullContent = results.map(r => r.content || '').join('\n\n');

  editingRecordIds = ids;
  editingOriginalTitle = title;

  document.getElementById('uploadDomain').value = domainName;
  document.getElementById('recordTitle').value = title;
  quill.setText(fullContent);

  document.getElementById('editModeNotice').style.display = 'block';
  document.getElementById('addRecordBtn').style.display = 'none';
  document.getElementById('saveEditBtn').style.display = 'inline-block';

  document.getElementById('recordEditor').scrollIntoView({ behavior: 'smooth' });
}

function cancelEdit() {
  editingRecordIds = null;
  editingOriginalTitle = null;
  document.getElementById('recordTitle').value = '';
  quill.setContents([]);
  document.getElementById('editModeNotice').style.display = 'none';
  document.getElementById('addRecordBtn').style.display = 'inline-block';
  document.getElementById('saveEditBtn').style.display = 'none';
}

async function saveEdit() {
  const domain = document.getElementById('uploadDomain').value;
  const title = document.getElementById('recordTitle').value.trim();
  const html = quill.root.innerHTML;
  const status = document.getElementById('textUploadStatus');
  if (!domain || !title) { alert('Domain and title are required.'); return; }
  if (!editingRecordIds || editingRecordIds.length === 0) { alert('No document is currently being edited.'); return; }

  const form = new FormData();
  form.append('domain', domain);
  form.append('title', title);
  form.append('html', html);
  form.append('record_ids', editingRecordIds.join(','));
  status.textContent = 'Saving edit...';

  try {
    const res = await fetch('/api/records/edit', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || data.ok === false) { status.textContent = 'Failed: ' + JSON.stringify(data); return; }

    const fakeLine = { textContent: '', style: {} };
    status.textContent = 'Processing edit (this can take a while if images were included)...';
    await pollJob(data.job_id, fakeLine, title);
    status.textContent = fakeLine.textContent.replace('✓', 'Saved:').replace('✗', 'Failed:');

    cancelEdit();
    loadRecords();
  } catch (e) {
    status.textContent = 'Failed: ' + e;
  }
}
"#;

    let extra_head = r#"<link href="https://cdn.jsdelivr.net/npm/quill@2.0.2/dist/quill.snow.css" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/quill@2.0.2/dist/quill.js"></script>
<style>
  .ql-toolbar.ql-snow { background: #1a1a1a; border-color: #333 !important; }
  .ql-container.ql-snow { border-color: #333 !important; }
  .ql-snow .ql-stroke { stroke: #aaa; }
  .ql-snow .ql-fill { fill: #aaa; }
  .ql-snow .ql-picker { color: #aaa; }
  .ql-editor { min-height: 160px; }
</style>"#;
    Html(page_shell("/manage", "Manage", body, script, extra_head))
}

// ---------- Page 4: Settings ----------

async fn settings_page() -> Html<String> {
    let body = r#"
<h1>Settings</h1>
<p class="subtext">Changes take effect on the very next upload or search - no restart needed, except where noted.</p>

<div id="loadError" style="color:#e57373;"></div>

<div class="section" style="margin-top:0.5rem;border-top:none;padding-top:0;">
  <h2>Models</h2>
  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Vision model (used to describe images and rendered document pages)</label>
  <input type="text" id="visionModel" placeholder="gemma4:cloud">

  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Embedding model (used for semantic search)</label>
  <input type="text" id="embedModel" placeholder="nomic-embed-text">
</div>

<div class="section">
  <h2>Vision prompt</h2>
  <p class="subtext" style="margin-top:0;">The instruction sent to the vision model for every image, regardless of topic - editing this changes how future ingestions describe diagrams, tables, and text. Existing records are unaffected until re-uploaded.</p>
  <textarea id="visionPrompt" rows="14" style="font-family:ui-monospace,monospace;font-size:0.82rem;"></textarea>
  <button class="secondary" onclick="resetPromptToDefault()" style="margin-top:0.3rem;">Reset to default</button>
</div>

<div class="section">
  <h2>Processing limits</h2>

  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Max pages per document</label>
  <input type="text" id="maxPages" placeholder="20">

  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Vision concurrency (simultaneous vision calls per document)</label>
  <input type="text" id="visionConcurrency" placeholder="3">

  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Document workers (documents processed at once, across all uploads) — <strong>requires a restart to take effect</strong></label>
  <input type="text" id="documentWorkers" placeholder="1">

  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Ollama context length override (num_ctx) — leave blank to use each model's own default</label>
  <input type="text" id="ollamaNumCtx" placeholder="(model default)">

  <label style="display:block;font-size:0.85rem;color:#aaa;margin-bottom:0.2rem;">Ollama request timeout, in seconds (per vision/embedding call) — this is what was previously a fixed 180s with no override</label>
  <input type="text" id="ollamaTimeoutSecs" placeholder="180">
</div>

<button onclick="saveSettings()" style="margin-top:1rem;">Save Settings</button>
<div id="saveStatus" style="margin-top:0.5rem;font-size:0.85rem;"></div>
"#;

    let script = r#"
let DEFAULT_PROMPT = '';

async function loadSettings() {
  try {
    const res = await fetch('/api/settings');
    const s = await res.json();
    if (!res.ok) { document.getElementById('loadError').textContent = 'Failed to load: ' + JSON.stringify(s); return; }
    document.getElementById('visionModel').value = s.vision_model || '';
    document.getElementById('embedModel').value = s.embed_model || '';
    document.getElementById('visionPrompt').value = s.vision_prompt || '';
    document.getElementById('maxPages').value = s.max_pages ?? '';
    document.getElementById('visionConcurrency').value = s.vision_concurrency ?? '';
    document.getElementById('documentWorkers').value = s.document_workers ?? '';
    document.getElementById('ollamaNumCtx').value = (s.ollama_num_ctx === null || s.ollama_num_ctx === undefined) ? '' : s.ollama_num_ctx;
    document.getElementById('ollamaTimeoutSecs').value = s.ollama_timeout_secs ?? '';
    if (!DEFAULT_PROMPT) DEFAULT_PROMPT = s.vision_prompt || '';
  } catch (e) {
    document.getElementById('loadError').textContent = 'Failed to load: ' + e;
  }
}

function resetPromptToDefault() {
  if (DEFAULT_PROMPT) document.getElementById('visionPrompt').value = DEFAULT_PROMPT;
}

async function saveSettings() {
  const status = document.getElementById('saveStatus');

  const numCtxRaw = document.getElementById('ollamaNumCtx').value.trim();
  const payload = {
    vision_model: document.getElementById('visionModel').value.trim(),
    embed_model: document.getElementById('embedModel').value.trim(),
    vision_prompt: document.getElementById('visionPrompt').value,
    max_pages: parseInt(document.getElementById('maxPages').value, 10),
    vision_concurrency: parseInt(document.getElementById('visionConcurrency').value, 10),
    document_workers: parseInt(document.getElementById('documentWorkers').value, 10),
    ollama_num_ctx: numCtxRaw ? parseInt(numCtxRaw, 10) : null,
    ollama_timeout_secs: parseInt(document.getElementById('ollamaTimeoutSecs').value, 10),
  };

  if (!payload.vision_model || !payload.embed_model || !payload.vision_prompt) {
    alert('Vision model, embed model, and vision prompt are required.');
    return;
  }
  if ([payload.max_pages, payload.vision_concurrency, payload.document_workers, payload.ollama_timeout_secs].some(n => !Number.isFinite(n) || n < 1)) {
    alert('Max pages, vision concurrency, document workers, and timeout must be numbers of at least 1.');
    return;
  }

  status.textContent = 'Saving...';
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) { status.textContent = 'Failed: ' + JSON.stringify(data); return; }
    status.textContent = 'Saved. Takes effect immediately, except Document Workers (needs a restart).';
    status.style.color = '#81c784';
  } catch (e) {
    status.textContent = 'Failed: ' + e;
    status.style.color = '#e57373';
  }
}

loadSettings();
"#;

    Html(page_shell("/settings", "Settings", body, script, ""))
}
