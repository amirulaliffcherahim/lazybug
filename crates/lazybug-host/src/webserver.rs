use crate::apiproxy::{ClientRequest, ClientResponse, RpcErrorCode, ServerRequest, ServerResponse, mint_rpc_id};
use crate::runtime::HostRuntime;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

const FALLBACK_HTML: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><title>lazybug</title>
<style>body{font-family:system-ui,sans-serif;background:#0b0f14;color:#e6edf3;padding:40px;max-width:720px;margin:0 auto}code{background:#161b22;padding:2px 6px;border-radius:4px}</style>
</head><body>
<h1>lazybug App Harness</h1>
<p>Web UI assets (<code>web/dist</code>) were not found. Build them with:</p>
<pre><code>cd web && pnpm install && pnpm build</code></pre>
<p>Host API is live at <code>/api/health</code> and <code>POST /api/host.describe</code>.</p>
</body></html>"#;

pub fn build_router(runtime: Arc<HostRuntime>) -> Router {
    Router::new()
        .route("/api/health", get(health_handler))
        .route("/api/respond", post(respond_handler))
        .route("/api/events.mux", get(mux_ws_handler))
        .route("/api/events.host", get(host_ws_handler))
        .route("/api/{method}", post(unary_handler))
        .route("/", get(index_handler))
        .route("/{*path}", get(static_handler))
        .with_state(runtime)
}

pub async fn serve(
    runtime: Arc<HostRuntime>,
    host: &str,
    port: u16,
    on_bound: impl FnOnce(SocketAddr),
) -> Result<(), String> {
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .map_err(|e| format!("invalid bind address {host}:{port}: {e}"))?;
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("failed to bind {addr}: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to read local addr: {e}"))?;
    on_bound(local_addr);

    let router = build_router(runtime);
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("webserver error: {e}"))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn health_handler(State(runtime): State<Arc<HostRuntime>>) -> Json<serde_json::Value> {
    Json(json!({
        "ok": true,
        "boot": runtime.boot_payload(),
    }))
}

async fn unary_handler(
    State(runtime): State<Arc<HostRuntime>>,
    Path(method): Path<String>,
    Json(req): Json<ClientRequest>,
) -> Json<ServerResponse> {
    if req.method != method {
        return Json(ServerResponse::err(
            req.rpc_id,
            RpcErrorCode::BadRequest,
            format!("path method '{method}' does not match envelope method '{}'", req.method),
            json!({ "pathMethod": method, "envelopeMethod": req.method }),
        ));
    }
    let rt = Arc::clone(&runtime);
    let resp = tokio::task::spawn_blocking(move || rt.call_unary(req))
        .await
        .unwrap_or_else(|e| {
            ServerResponse::err(
                "internal",
                RpcErrorCode::Internal,
                format!("worker join error: {e}"),
                json!({}),
            )
        });
    Json(resp)
}

async fn respond_handler(
    State(runtime): State<Arc<HostRuntime>>,
    Json(resp): Json<ClientResponse>,
) -> Json<crate::apiproxy::RpcReceipt> {
    Json(runtime.respond(resp))
}

async fn mux_ws_handler(
    State(runtime): State<Arc<HostRuntime>>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.on_upgrade(move |socket| handle_mux_socket(runtime, socket))
}

async fn handle_mux_socket(runtime: Arc<HostRuntime>, socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = runtime.subscribe_mux();

    // 1. Send session/subscribed with current lastSeq for history-race detection.
    let sub = ServerRequest::new(
        mint_rpc_id("mux"),
        "session/subscribed",
        json!({ "lastSeq": runtime.current_seq() }),
    );
    if let Ok(text) = serde_json::to_string(&sub)
        && sender.send(Message::Text(text.into())).await.is_err()
    {
        return;
    }

    // 2. Replay still-pending answerable frames verbatim (refresh/reconnect recovery).
    for pending in runtime.pending_frames() {
        if let Ok(text) = serde_json::to_string(&pending)
            && sender.send(Message::Text(text.into())).await.is_err()
        {
            return;
        }
    }

    let send_task = tokio::spawn(async move {
        while let Ok(frame) = rx.recv().await {
            if let Ok(text) = serde_json::to_string(&frame)
                && sender.send(Message::Text(text.into())).await.is_err()
            {
                break;
            }
        }
    });

    // Drain client pings/close frames until disconnect.
    while let Some(Ok(msg)) = receiver.next().await {
        if matches!(msg, Message::Close(_)) {
            break;
        }
    }
    send_task.abort();
}

async fn host_ws_handler(
    State(runtime): State<Arc<HostRuntime>>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.on_upgrade(move |socket| handle_host_socket(runtime, socket))
}

async fn handle_host_socket(runtime: Arc<HostRuntime>, socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = runtime.subscribe_host();

    let ready = ServerRequest::new(
        mint_rpc_id("host"),
        "host/ready",
        runtime.boot_payload(),
    );
    if let Ok(text) = serde_json::to_string(&ready)
        && sender.send(Message::Text(text.into())).await.is_err()
    {
        return;
    }

    let send_task = tokio::spawn(async move {
        while let Ok(frame) = rx.recv().await {
            if let Ok(text) = serde_json::to_string(&frame)
                && sender.send(Message::Text(text.into())).await.is_err()
            {
                break;
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        if matches!(msg, Message::Close(_)) {
            break;
        }
    }
    send_task.abort();
}

fn resolve_dist_dir(runtime: &HostRuntime) -> Option<PathBuf> {
    if let Some(dir) = &runtime.config().web_dist_dir
        && dir.join("index.html").exists()
    {
        return Some(dir.clone());
    }
    let cwd_dist = runtime.config().cwd.join("web").join("dist");
    if cwd_dist.join("index.html").exists() {
        return Some(cwd_dist);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        for candidate in [
            parent.join("web").join("dist"),
            parent.join("..").join("..").join("web").join("dist"),
        ] {
            if candidate.join("index.html").exists() {
                return Some(candidate);
            }
        }
    }
    None
}

async fn index_handler(State(runtime): State<Arc<HostRuntime>>) -> Html<String> {
    let boot_json = serde_json::to_string(&runtime.boot_payload()).unwrap_or_else(|_| "{}".into());
    let boot_script = format!("<script>window.__LAZYBUG_BOOT__ = {boot_json};</script>");
    if let Some(dist) = resolve_dist_dir(&runtime)
        && let Ok(raw) = std::fs::read_to_string(dist.join("index.html"))
    {
        let injected = if raw.contains("</head>") {
            raw.replacen("</head>", &format!("{boot_script}</head>"), 1)
        } else {
            format!("{boot_script}{raw}")
        };
        return Html(injected);
    }
    Html(FALLBACK_HTML.to_string())
}

async fn static_handler(
    State(runtime): State<Arc<HostRuntime>>,
    Path(path): Path<String>,
) -> Response {
    if path.contains("..") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let Some(dist) = resolve_dist_dir(&runtime) else {
        return index_handler(State(runtime)).await.into_response();
    };
    let candidate = dist.join(&path);
    if candidate.is_file()
        && let Ok(bytes) = std::fs::read(&candidate)
    {
        let mime = content_type_for(&path);
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
        return (StatusCode::OK, headers, bytes).into_response();
    }
    // SPA fallback to index.html for client-side routes.
    index_handler(State(runtime)).await.into_response()
}

fn content_type_for(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "html" => "text/html; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}
