mod core;

use anyhow::Result;
use axum::{
    extract::{Multipart, Query, State},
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
        embed_model: std::env::var("EMBED_MODEL").unwrap_or_else(|_| "nomic-embed-text".to_string()),
        vision_model: std::env::var("VISION_MODEL").unwrap_or_else(|_| "gemma4:cloud".to_string()),
        soffice_path: std::env::var("SOFFICE_PATH").unwrap_or_else(|_| "soffice".to_string()),
        max_pages: std::env::var("MAX_PAGES").ok().and_then(|s| s.parse().ok()).unwrap_or(20),
    };

    let state = Arc::new(AppState {
        db,
        client: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(180)) // vision calls can be slow
            .build()?,
        config,
    });

    let mcp_service = rmcp::transport::streamable_http_server::StreamableHttpService::new(
        {
            let state = state.clone();
            move || Ok(KnowledgeMcp::new(state.clone()))
        },
        rmcp::transport::streamable_http_server::session::local::LocalSessionManager::default().into(),
        rmcp::transport::streamable_http_server::StreamableHttpServerConfig::default(),
    );

    let app = Router::new()
        .route("/", get(index))
        .route("/api/domains", get(list_domains).post(create_domain))
        .route("/api/records", get(list_records).post(create_record))
        .route("/api/records/:id", axum::routing::delete(delete_record))
        .route("/api/search", get(search))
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

// ---------- Records ----------

async fn list_records(State(state): State<Arc<AppState>>, Query(params): Query<HashMap<String, String>>) -> impl IntoResponse {
    let domain = params.get("domain").cloned();

    let rows = if let Some(domain_name) = domain {
        sqlx::query_as::<_, (Uuid, String, Option<String>, chrono::DateTime<chrono::Utc>)>(
            "SELECT r.id, r.title, r.filename, r.created_at FROM kb_records r
             JOIN kb_domains d ON d.id = r.domain_id WHERE d.name = $1 ORDER BY r.title",
        )
        .bind(domain_name)
        .fetch_all(&state.db)
        .await
    } else {
        sqlx::query_as::<_, (Uuid, String, Option<String>, chrono::DateTime<chrono::Utc>)>(
            "SELECT id, title, filename, created_at FROM kb_records ORDER BY title",
        )
        .fetch_all(&state.db)
        .await
    };

    match rows {
        Ok(rows) => {
            let records: Vec<Value> = rows
                .into_iter()
                .map(|(id, title, filename, created_at)| {
                    json!({ "id": id, "title": title, "filename": filename, "created_at": created_at })
                })
                .collect();
            Json(records).into_response()
        }
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("query failed: {e}")),
    }
}

async fn create_record(State(state): State<Arc<AppState>>, mut multipart: Multipart) -> impl IntoResponse {
    let mut domain_name: Option<String> = None;
    let mut title: Option<String> = None;
    let mut filename: Option<String> = None;
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut extension: Option<String> = None;
    let mut raw_text: Option<String> = None;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("multipart error: {e}")),
        };
        match field.name() {
            Some("domain") => domain_name = field.text().await.ok(),
            Some("title") => title = field.text().await.ok(),
            Some("text") => raw_text = field.text().await.ok(),
            Some("file") => {
                filename = field.file_name().map(|s| s.to_string());
                extension = filename
                    .as_ref()
                    .and_then(|f| f.rsplit_once('.'))
                    .map(|(_, ext)| ext.to_lowercase());
                file_bytes = field.bytes().await.ok().map(|b| b.to_vec());
            }
            _ => {}
        }
    }

    let (Some(domain_name), Some(title)) = (domain_name, title) else {
        return err_json(StatusCode::BAD_REQUEST, "domain and title are required");
    };

    let domain_id: Option<Uuid> = sqlx::query_scalar("SELECT id FROM kb_domains WHERE name = $1")
        .bind(&domain_name)
        .fetch_optional(&state.db)
        .await
        .unwrap_or(None);

    let Some(domain_id) = domain_id else {
        return err_json(StatusCode::BAD_REQUEST, format!("domain '{domain_name}' does not exist — create it first"));
    };

    // Determine the content text: either raw pasted text, or run the
    // vision-ingestion pipeline for an uploaded office document.
    let content = if let Some(text) = raw_text {
        text
    } else if let (Some(bytes), Some(ext)) = (&file_bytes, &extension) {
        if ext == "txt" || ext == "md" {
            String::from_utf8_lossy(bytes).to_string()
        } else {
            match core::ingest_document_to_text(&state, bytes, ext).await {
                Ok(text) => text,
                Err(e) => return err_json(StatusCode::BAD_GATEWAY, format!("document ingestion failed: {e}")),
            }
        }
    } else {
        return err_json(StatusCode::BAD_REQUEST, "either 'text' or 'file' must be provided");
    };

    let embedding = match core::embed_text(&state, &content).await {
        Ok(e) => e,
        Err(e) => return err_json(StatusCode::BAD_GATEWAY, format!("embedding failed: {e}")),
    };

    let id = Uuid::new_v4();
    let result = sqlx::query(
        "INSERT INTO kb_records (id, domain_id, title, filename, content, embedding) VALUES ($1, $2, $3, $4, $5, $6)",
    )
    .bind(id)
    .bind(domain_id)
    .bind(&title)
    .bind(&filename)
    .bind(&content)
    .bind(embedding)
    .execute(&state.db)
    .await;

    match result {
        Ok(_) => Json(json!({ "ok": true, "id": id, "title": title, "content_length": content.len() })).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("insert failed: {e}")),
    }
}

async fn delete_record(State(state): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<Uuid>) -> impl IntoResponse {
    let result = sqlx::query("DELETE FROM kb_records WHERE id = $1").bind(id).execute(&state.db).await;
    match result {
        Ok(_) => Json(json!({ "ok": true })).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("delete failed: {e}")),
    }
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

#[rmcp::tool_router]
impl KnowledgeMcp {
    fn new(state: Arc<AppState>) -> Self {
        Self { state, tool_router: Self::tool_router() }
    }

    #[rmcp::tool(description = "Search the shared knowledge base across all agents. Returns relevant text results with source title, domain, and a content snippet. Optionally scope to a specific domain.")]
    async fn search_knowledge(
        &self,
        params: rmcp::handler::server::wrapper::Parameters<SearchRequest>,
    ) -> Result<rmcp::model::CallToolResult, rmcp::ErrorData> {
        let req = params.0;
        let embedding = core::embed_text(&self.state, &req.query)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let rows = if let Some(domain_name) = &req.domain {
            sqlx::query_as::<_, (String, String, String, f64)>(
                "SELECT r.title, d.name, r.content, (r.embedding <=> $1) as distance
                 FROM kb_records r JOIN kb_domains d ON d.id = r.domain_id
                 WHERE d.name = $2 ORDER BY r.embedding <=> $1 LIMIT 5",
            )
            .bind(&embedding)
            .bind(domain_name)
            .fetch_all(&self.state.db)
            .await
        } else {
            sqlx::query_as::<_, (String, String, String, f64)>(
                "SELECT r.title, d.name, r.content, (r.embedding <=> $1) as distance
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
        for (title, domain, content, distance) in rows {
            let relevance = 1.0 - distance;
            out.push_str(&format!("### {title} (domain: {domain}, relevance: {relevance:.2})\n{content}\n\n"));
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

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

const INDEX_HTML: &str = r#"<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Knowledge Service</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 3rem auto; padding: 0 1rem; background: #0d0d0d; color: #e5e5e5; }
  h1 { font-size: 1.4rem; }
  input, select, textarea { background: #161616; border: 1px solid #333; color: #eee; padding: 0.5rem; border-radius: 4px; font-size: 0.9rem; }
  input[type=text], textarea { width: 100%; box-sizing: border-box; margin-bottom: 0.6rem; }
  button { background: #4a7a4a; color: white; border: none; padding: 0.5rem 1rem; border-radius: 4px; cursor: pointer; }
  button:hover { background: #5a9a5a; }
  button.secondary { background: #444; }
  .section { margin-top: 2rem; border-top: 1px solid #333; padding-top: 1.5rem; }
  #results, #domainList, #recordList { margin-top: 1rem; }
  .result { border: 1px solid #333; border-radius: 6px; padding: 0.8rem; margin-bottom: 0.6rem; }
  .result h3 { margin: 0 0 0.3rem; font-size: 0.95rem; color: #81c784; }
  .result .meta { font-size: 0.75rem; color: #888; margin-bottom: 0.4rem; }
  .domain-tag { display: inline-block; background: #2a3a2a; color: #81c784; padding: 0.15rem 0.5rem; border-radius: 3px; font-size: 0.78rem; margin: 0.15rem; }
  .record-row { display: flex; justify-content: space-between; padding: 0.4rem 0; border-bottom: 1px solid #1e1e1e; font-size: 0.88rem; }
</style>
</head>
<body>
<h1>Knowledge Service</h1>

<div>
  <input type="text" id="searchQuery" placeholder="Search the knowledge base...">
  <select id="searchDomain"><option value="">All domains</option></select>
  <button onclick="doSearch()">Search</button>
</div>
<div id="results"></div>

<div class="section">
  <h2>Domains</h2>
  <div id="domainList"></div>
  <input type="text" id="newDomainName" placeholder="New domain name">
  <input type="text" id="newDomainDesc" placeholder="Description (optional)">
  <button onclick="createDomain()">Create Domain</button>
</div>

<div class="section">
  <h2>Add a record</h2>
  <select id="uploadDomain"></select>
  <input type="text" id="recordTitle" placeholder="Title">
  <textarea id="recordText" rows="4" placeholder="Paste text directly, or upload a file below instead"></textarea>
  <input type="file" id="recordFile">
  <button onclick="createRecord()">Add Record</button>
  <div id="uploadStatus" style="margin-top:0.5rem;font-size:0.85rem;"></div>
</div>

<div class="section">
  <h2>Records</h2>
  <select id="filterDomain" onchange="loadRecords()"><option value="">All domains</option></select>
  <div id="recordList"></div>
</div>

<script>
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

async function loadDomains() {
  const res = await fetch('/api/domains');
  const domains = await res.json();
  const opts = domains.map(d => `<option value="${escapeHtml(d.name)}">${escapeHtml(d.name)}</option>`).join('');
  document.getElementById('searchDomain').innerHTML = '<option value="">All domains</option>' + opts;
  document.getElementById('uploadDomain').innerHTML = opts || '<option value="">(create a domain first)</option>';
  document.getElementById('filterDomain').innerHTML = '<option value="">All domains</option>' + opts;
  document.getElementById('domainList').innerHTML = domains.map(d =>
    `<span class="domain-tag">${escapeHtml(d.name)}${d.description ? ' — ' + escapeHtml(d.description) : ''}</span>`
  ).join('') || '<span style="color:#888;">No domains yet.</span>';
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
  loadDomains();
}

async function createRecord() {
  const domain = document.getElementById('uploadDomain').value;
  const title = document.getElementById('recordTitle').value.trim();
  const text = document.getElementById('recordText').value;
  const fileInput = document.getElementById('recordFile');
  const status = document.getElementById('uploadStatus');
  if (!domain || !title) { alert('Domain and title are required.'); return; }

  const form = new FormData();
  form.append('domain', domain);
  form.append('title', title);
  if (fileInput.files.length > 0) {
    form.append('file', fileInput.files[0]);
    status.textContent = 'Uploading and processing (this can take a while for documents with images)...';
  } else if (text.trim()) {
    form.append('text', text);
    status.textContent = 'Uploading...';
  } else {
    alert('Provide either text or a file.');
    return;
  }

  try {
    const res = await fetch('/api/records', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || data.ok === false) { status.textContent = 'Failed: ' + JSON.stringify(data); return; }
    status.textContent = `Added (${data.content_length} chars extracted).`;
    document.getElementById('recordTitle').value = '';
    document.getElementById('recordText').value = '';
    fileInput.value = '';
    loadRecords();
  } catch (e) {
    status.textContent = 'Failed: ' + e;
  }
}

async function loadRecords() {
  const domain = document.getElementById('filterDomain').value;
  const url = domain ? `/api/records?domain=${encodeURIComponent(domain)}` : '/api/records';
  const res = await fetch(url);
  const records = await res.json();
  document.getElementById('recordList').innerHTML = records.length ? records.map(r =>
    `<div class="record-row"><span>${escapeHtml(r.title)}</span><button class="secondary" onclick="deleteRecord('${r.id}')">Delete</button></div>`
  ).join('') : '<div style="color:#888;">No records.</div>';
}

async function deleteRecord(id) {
  if (!confirm('Delete this record?')) return;
  await fetch(`/api/records/${id}`, { method: 'DELETE' });
  loadRecords();
}

async function doSearch() {
  const query = document.getElementById('searchQuery').value.trim();
  const domain = document.getElementById('searchDomain').value;
  if (!query) return;
  const url = `/api/search?query=${encodeURIComponent(query)}` + (domain ? `&domain=${encodeURIComponent(domain)}` : '');
  const res = await fetch(url);
  const results = await res.json();
  document.getElementById('results').innerHTML = results.length ? results.map(r =>
    `<div class="result"><h3>${escapeHtml(r.title)}</h3><div class="meta">domain: ${escapeHtml(r.domain)} — relevance: ${r.relevance.toFixed(2)}</div><div>${escapeHtml(r.snippet)}${r.snippet.length >= 1000 ? '...' : ''}</div></div>`
  ).join('') : '<div style="color:#888;">No results.</div>';
}

loadDomains();
loadRecords();
</script>
</body>
</html>"#;
