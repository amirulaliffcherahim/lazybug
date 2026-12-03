use crate::apiproxy::{
    ClientRequest, ClientResponse, RpcErrorCode, RpcReceipt, ServerRequest, ServerResponse,
    SessionSummary, mint_rpc_id,
};
use lazybug_agent::{
    AgentConfig, AgentEvent, AgentMode, ApprovalChoice, ApprovalRequest, ExportMeta,
    build_system_prompt, build_system_prompt_for_spec, export_entries_html,
    export_entries_markdown, run_turn_loop_cancellable,
};
use lazybug_durable::SessionStore;
use lazybug_kernel::Kernel;
use lazybug_pybridge::{ProviderPort, PythonBridge};
use lazybug_telemetry::TelemetryRecorder;
use lazybug_tools::TodoStore;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

#[derive(Debug, Clone)]
pub struct HostConfig {
    pub python_exe: String,
    pub python_dir: PathBuf,
    pub sessions_dir: PathBuf,
    pub user_home: PathBuf,
    pub cwd: PathBuf,
    pub repo_name: String,
    pub git_branch: Option<String>,
    pub provider: String,
    pub model: String,
    pub thinking: String,
    pub mode: String,
    pub yolo: bool,
    pub offline: bool,
    pub web_dist_dir: Option<PathBuf>,
}

struct PendingInteraction {
    kind: String, // "approval" | "question"
    session_id: String,
    frame: ServerRequest,
    responder: mpsc::Sender<Value>,
}

struct ActiveTurn {
    cancel: Arc<AtomicBool>,
}

struct RuntimeState {
    provider: String,
    model: String,
    thinking: String,
    yolo: bool,
    kernel: Kernel,
}

/// Core host runtime bridging `lazybug-kernel`, `lazybug-agent`, `lazybug-durable`,
/// and the Python backbone (`lazybug-pybridge`) behind the 4-quadrant RPC protocol.
/// Carrier-agnostic: usable by Axum HTTP/WS (`webserver.rs`) or a future Tauri IPC shell.
pub struct HostRuntime {
    config: HostConfig,
    state: Mutex<RuntimeState>,
    active_turns: Mutex<HashMap<String, ActiveTurn>>,
    pending: Mutex<HashMap<String, PendingInteraction>>,
    mux_tx: broadcast::Sender<ServerRequest>,
    host_tx: broadcast::Sender<ServerRequest>,
    seq: AtomicU64,
}

impl HostRuntime {
    pub fn new(config: HostConfig) -> Result<Arc<Self>, String> {
        fs::create_dir_all(&config.sessions_dir).map_err(|e| e.to_string())?;
        let mut kernel = Kernel::new(Some(&config.user_home), Some(&config.cwd));
        let mode_id = if kernel.modes.get(&config.mode).is_some() {
            config.mode.clone()
        } else {
            "normal".to_string()
        };
        kernel
            .boot(&mode_id)
            .map_err(|e| format!("kernel boot failed: {e}"))?;

        let (mux_tx, _) = broadcast::channel(1024);
        let (host_tx, _) = broadcast::channel(256);

        Ok(Arc::new(Self {
            state: Mutex::new(RuntimeState {
                provider: config.provider.clone(),
                model: config.model.clone(),
                thinking: config.thinking.clone(),
                yolo: config.yolo,
                kernel,
            }),
            config,
            active_turns: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            mux_tx,
            host_tx,
            seq: AtomicU64::new(0),
        }))
    }

    pub fn config(&self) -> &HostConfig {
        &self.config
    }

    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::Relaxed)
    }

    pub fn subscribe_mux(&self) -> broadcast::Receiver<ServerRequest> {
        self.mux_tx.subscribe()
    }

    pub fn subscribe_host(&self) -> broadcast::Receiver<ServerRequest> {
        self.host_tx.subscribe()
    }

    pub fn pending_frames(&self) -> Vec<ServerRequest> {
        let guard = self.pending.lock().expect("pending lock");
        guard.values().map(|p| p.frame.clone()).collect()
    }

    fn emit_mux(&self, method: &str, mut payload: Value) -> String {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("seq".to_string(), json!(seq));
        }
        let rpc_id = mint_rpc_id("mux");
        let frame = ServerRequest::new(rpc_id.clone(), method, payload);
        let _ = self.mux_tx.send(frame);
        rpc_id
    }

    fn emit_host(&self, method: &str, payload: Value) {
        let rpc_id = mint_rpc_id("host");
        let _ = self.host_tx.send(ServerRequest::new(rpc_id, method, payload));
    }

    fn open_bridge(&self) -> Result<PythonBridge, String> {
        PythonBridge::spawn(&self.config.python_exe, &self.config.python_dir)
            .map_err(|e| format!("failed to start Python backbone: {e}"))
    }

    fn session_file_path(&self, session_id: &str) -> Result<PathBuf, String> {
        // Prevent path traversal in session ids.
        if session_id.is_empty()
            || session_id.contains('/')
            || session_id.contains('\\')
            || session_id.contains("..")
        {
            return Err("invalid session id".to_string());
        }
        Ok(self.config.sessions_dir.join(format!("{session_id}.jsonl")))
    }

    fn new_session_id() -> String {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        format!("sess_{now}")
    }

    pub fn boot_payload(&self) -> Value {
        let st = self.state.lock().expect("state lock");
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "cwd": self.config.cwd.display().to_string(),
            "repoName": self.config.repo_name,
            "gitBranch": self.config.git_branch,
            "provider": st.provider,
            "model": st.model,
            "thinking": st.thinking,
            "yolo": st.yolo,
            "activeMode": st.kernel.active_mode_id,
        })
    }

    /// Dispatches a 4-quadrant `ClientRequest` and returns a `ServerResponse`.
    pub fn call_unary(self: &Arc<Self>, req: ClientRequest) -> ServerResponse {
        let rpc_id = req.rpc_id.clone();
        match req.method.as_str() {
            "host.describe" => self.handle_host_describe(&rpc_id),
            "host.listModels" => self.handle_list_models(&rpc_id, &req.payload),
            "host.setMode" => self.handle_set_mode(&rpc_id, &req.payload),
            "host.setModel" => self.handle_set_model(&rpc_id, &req.payload),
            "host.setThinking" => self.handle_set_thinking(&rpc_id, &req.payload),
            "host.setYolo" => self.handle_set_yolo(&rpc_id, &req.payload),
            "host.plugins" => self.handle_plugins(&rpc_id),
            "host.setPlugin" => self.handle_set_plugin(&rpc_id, &req.payload),
            "host.authStatus" => self.handle_auth_status(&rpc_id),
            "host.saveApiKey" => self.handle_save_api_key(&rpc_id, &req.payload),
            "host.dumpConfig" => {
                let st = self.state.lock().expect("state lock");
                ServerResponse::ok(rpc_id, st.kernel.dump_config_json())
            }
            "session.list" => self.handle_session_list(&rpc_id),
            "session.create" => self.handle_session_create(&rpc_id, &req.payload),
            "session.history" => self.handle_session_history(&rpc_id, &req.payload),
            "session.rename" => self.handle_session_rename(&rpc_id, &req.payload),
            "session.fork" => self.handle_session_fork(&rpc_id, &req.payload),
            "session.delete" => self.handle_session_delete(&rpc_id, &req.payload),
            "session.export" => self.handle_session_export(&rpc_id, &req.payload),
            "session.prompt" => self.handle_session_prompt(&rpc_id, &req.payload),
            "session.cancel" => self.handle_session_cancel(&rpc_id, &req.payload),
            unknown => ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                format!("unknown method '{unknown}'"),
                json!({ "method": unknown }),
            ),
        }
    }

    /// Resolves a pending server-initiated `approval/requested` or `question/requested` frame.
    pub fn respond(&self, resp: ClientResponse) -> RpcReceipt {
        let entry = {
            let mut guard = self.pending.lock().expect("pending lock");
            guard.remove(&resp.rpc_id)
        };
        let Some(pending) = entry else {
            return RpcReceipt::not_pending();
        };
        let resolved_method = if pending.kind == "approval" {
            "approval/resolved"
        } else {
            "question/resolved"
        };
        let send_ok = pending.responder.send(resp.result.clone()).is_ok();
        self.emit_mux(
            resolved_method,
            json!({
                "sessionId": pending.session_id,
                "rpcId": resp.rpc_id,
                "result": resp.result,
            }),
        );
        if send_ok {
            RpcReceipt::accepted()
        } else {
            RpcReceipt::not_pending()
        }
    }

    fn handle_host_describe(&self, rpc_id: &str) -> ServerResponse {
        let (provider, model, thinking, yolo, active_mode, modes, plugins, boot_order) = {
            let st = self.state.lock().expect("state lock");
            (
                st.provider.clone(),
                st.model.clone(),
                st.thinking.clone(),
                st.yolo,
                st.kernel.active_mode_id.clone(),
                st.kernel.modes.list(),
                st.kernel.plugins.descriptors(),
                st.kernel.plugins.boot_order().to_vec(),
            )
        };

        let mut auth = json!({});
        let mut models = Vec::new();
        if let Ok(mut bridge) = self.open_bridge() {
            if let Ok(status) = bridge.auth_status() {
                auth = status;
            }
            let list_res = if self.config.offline {
                bridge.list_models(None)
            } else {
                bridge
                    .refresh_models(None)
                    .or_else(|_| bridge.list_models(None))
            };
            if let Ok(list) = list_res {
                models = list
                    .into_iter()
                    .map(|m| {
                        json!({
                            "provider": m.provider,
                            "id": m.id,
                            "name": m.name,
                            "contextWindow": m.context_window,
                            "exhausted": m.exhausted,
                        })
                    })
                    .collect();
            }
        }

        ServerResponse::ok(
            rpc_id,
            json!({
                "version": env!("CARGO_PKG_VERSION"),
                "cwd": self.config.cwd.display().to_string(),
                "repoName": self.config.repo_name,
                "gitBranch": self.config.git_branch,
                "provider": provider,
                "model": model,
                "thinking": thinking,
                "yolo": yolo,
                "activeMode": active_mode,
                "modes": modes,
                "plugins": plugins,
                "bootOrder": boot_order,
                "auth": auth,
                "models": models,
            }),
        )
    }

    fn handle_list_models(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let refresh = payload
            .get("refresh")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let provider = payload.get("provider").and_then(Value::as_str);
        let mut bridge = match self.open_bridge() {
            Ok(b) => b,
            Err(e) => {
                return ServerResponse::err(rpc_id, RpcErrorCode::Internal, e, json!({}));
            }
        };
        let res = if refresh {
            bridge
                .refresh_models(provider)
                .or_else(|_| bridge.list_models(provider))
        } else {
            bridge.list_models(provider)
        };
        match res {
            Ok(list) => {
                let items: Vec<Value> = list
                    .into_iter()
                    .map(|m| {
                        json!({
                            "provider": m.provider,
                            "id": m.id,
                            "name": m.name,
                            "contextWindow": m.context_window,
                            "exhausted": m.exhausted,
                        })
                    })
                    .collect();
                ServerResponse::ok(rpc_id, json!({ "items": items }))
            }
            Err(e) => ServerResponse::err(
                rpc_id,
                RpcErrorCode::Internal,
                format!("list models failed: {e}"),
                json!({}),
            ),
        }
    }

    fn handle_set_mode(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(mode_id) = payload.get("mode").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'mode'",
                json!({}),
            );
        };
        let switched = {
            let mut st = self.state.lock().expect("state lock");
            st.kernel.switch_mode(mode_id)
        };
        match switched {
            Ok(profile) => {
                self.emit_host("host/mode-changed", json!({ "mode": profile }));
                ServerResponse::ok(rpc_id, json!({ "activeMode": profile.id, "mode": profile }))
            }
            Err(e) => ServerResponse::err(
                rpc_id,
                RpcErrorCode::NotFound,
                e.to_string(),
                json!({ "mode": mode_id }),
            ),
        }
    }

    fn handle_set_model(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(provider) = payload.get("provider").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'provider'",
                json!({}),
            );
        };
        let Some(model) = payload.get("model").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'model'",
                json!({}),
            );
        };
        {
            let mut st = self.state.lock().expect("state lock");
            st.provider = provider.to_string();
            st.model = model.to_string();
        }
        self.emit_host(
            "host/model-changed",
            json!({ "provider": provider, "model": model }),
        );
        ServerResponse::ok(rpc_id, json!({ "provider": provider, "model": model }))
    }

    fn handle_set_thinking(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(thinking) = payload.get("thinking").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'thinking'",
                json!({}),
            );
        };
        {
            let mut st = self.state.lock().expect("state lock");
            st.thinking = thinking.to_string();
        }
        ServerResponse::ok(rpc_id, json!({ "thinking": thinking }))
    }

    fn handle_set_yolo(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(yolo) = payload.get("yolo").and_then(Value::as_bool) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'yolo'",
                json!({}),
            );
        };
        {
            let mut st = self.state.lock().expect("state lock");
            st.yolo = yolo;
        }
        ServerResponse::ok(rpc_id, json!({ "yolo": yolo }))
    }

    fn handle_plugins(&self, rpc_id: &str) -> ServerResponse {
        let st = self.state.lock().expect("state lock");
        ServerResponse::ok(
            rpc_id,
            json!({
                "items": st.kernel.plugins.descriptors(),
                "bootOrder": st.kernel.plugins.boot_order(),
            }),
        )
    }

    fn handle_set_plugin(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(id) = payload.get("id").and_then(Value::as_str) else {
            return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, "missing 'id'", json!({}));
        };
        let Some(enabled) = payload.get("enabled").and_then(Value::as_bool) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'enabled'",
                json!({}),
            );
        };
        let res = {
            let mut st = self.state.lock().expect("state lock");
            st.kernel.set_plugin_enabled(id, enabled)
        };
        match res {
            Ok(desc) => {
                self.emit_host("host/plugin-changed", json!({ "plugin": desc }));
                ServerResponse::ok(rpc_id, json!({ "plugin": desc }))
            }
            Err(e) => ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                e.to_string(),
                json!({ "id": id }),
            ),
        }
    }

    fn handle_auth_status(&self, rpc_id: &str) -> ServerResponse {
        match self.open_bridge().and_then(|mut b| {
            b.auth_status().map_err(|e| format!("auth status failed: {e}"))
        }) {
            Ok(status) => ServerResponse::ok(rpc_id, status),
            Err(e) => ServerResponse::err(rpc_id, RpcErrorCode::Internal, e, json!({})),
        }
    }

    fn handle_save_api_key(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(provider) = payload.get("provider").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'provider'",
                json!({}),
            );
        };
        let Some(api_key) = payload.get("apiKey").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'apiKey'",
                json!({}),
            );
        };
        match self.open_bridge().and_then(|mut b| {
            b.save_api_key(provider, api_key)
                .map_err(|e| format!("save api key failed: {e}"))
        }) {
            Ok(path) => ServerResponse::ok(rpc_id, json!({ "saved": true, "path": path })),
            Err(e) => ServerResponse::err(rpc_id, RpcErrorCode::Internal, e, json!({})),
        }
    }

    fn handle_session_list(&self, rpc_id: &str) -> ServerResponse {
        let running_ids: HashMap<String, bool> = {
            let guard = self.active_turns.lock().expect("active_turns lock");
            guard.keys().map(|k| (k.clone(), true)).collect()
        };
        let metas = SessionStore::list_sessions(&self.config.sessions_dir);
        let items: Vec<SessionSummary> = metas
            .into_iter()
            .filter_map(|m| {
                let id = m.path.file_stem()?.to_str()?.to_string();
                let running = running_ids.contains_key(&id);
                Some(SessionSummary {
                    id,
                    name: m.name,
                    preview: m.preview,
                    entry_count: m.entry_count,
                    updated_at: m.modified_secs,
                    running,
                })
            })
            .collect();
        ServerResponse::ok(rpc_id, json!({ "items": items }))
    }

    fn handle_session_create(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let id = Self::new_session_id();
        let path = match self.session_file_path(&id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        let mut store = match SessionStore::open(&path) {
            Ok(s) => s,
            Err(e) => {
                return ServerResponse::err(
                    rpc_id,
                    RpcErrorCode::Internal,
                    format!("create session failed: {e}"),
                    json!({}),
                );
            }
        };
        let name = payload
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if let Some(ref n) = name {
            let _ = store.set_name(n);
        } else {
            let _ = store.set_name("New Session");
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let summary = SessionSummary {
            id,
            name,
            preview: String::new(),
            entry_count: store.entries().len(),
            updated_at: now,
            running: false,
        };
        self.emit_host("host/session-created", json!({ "session": summary }));
        ServerResponse::ok(rpc_id, json!({ "session": summary }))
    }

    fn handle_session_history(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(session_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let path = match self.session_file_path(session_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        if !path.exists() {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::NotFound,
                format!("session '{session_id}' not found"),
                json!({ "sessionId": session_id }),
            );
        }
        let store = match SessionStore::open(&path) {
            Ok(s) => s,
            Err(e) => {
                return ServerResponse::err(
                    rpc_id,
                    RpcErrorCode::Internal,
                    format!("open session failed: {e}"),
                    json!({}),
                );
            }
        };
        let running = self
            .active_turns
            .lock()
            .expect("active_turns lock")
            .contains_key(session_id);
        let entries = store.active_branch();
        ServerResponse::ok(
            rpc_id,
            json!({
                "sessionId": session_id,
                "name": store.name(),
                "entries": entries,
                "lastSeq": self.current_seq(),
                "running": running,
            }),
        )
    }

    fn handle_session_rename(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(session_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let Some(name) = payload.get("name").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'name'",
                json!({}),
            );
        };
        let path = match self.session_file_path(session_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        let mut store = match SessionStore::open(&path) {
            Ok(s) => s,
            Err(e) => {
                return ServerResponse::err(rpc_id, RpcErrorCode::Internal, e.to_string(), json!({}));
            }
        };
        if let Err(e) = store.set_name(name.trim()) {
            return ServerResponse::err(rpc_id, RpcErrorCode::Internal, e.to_string(), json!({}));
        }
        ServerResponse::ok(
            rpc_id,
            json!({ "sessionId": session_id, "name": name.trim() }),
        )
    }

    fn handle_session_fork(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(source_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let source_path = match self.session_file_path(source_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        if !source_path.exists() {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::NotFound,
                format!("session '{source_id}' not found"),
                json!({}),
            );
        }
        let new_id = Self::new_session_id();
        let target_path = match self.session_file_path(&new_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        if let Err(e) = fs::copy(&source_path, &target_path) {
            return ServerResponse::err(rpc_id, RpcErrorCode::Internal, e.to_string(), json!({}));
        }
        let name = payload
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("fork of {source_id}"));
        if let Ok(mut store) = SessionStore::open(&target_path) {
            let _ = store.set_name(&name);
        }
        ServerResponse::ok(rpc_id, json!({ "sessionId": new_id, "name": name }))
    }

    fn handle_session_delete(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(session_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let path = match self.session_file_path(session_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        if path.exists()
            && let Err(e) = fs::remove_file(&path)
        {
            return ServerResponse::err(rpc_id, RpcErrorCode::Internal, e.to_string(), json!({}));
        }
        ServerResponse::ok(rpc_id, json!({ "deleted": true, "sessionId": session_id }))
    }

    fn handle_session_export(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(session_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let format = payload
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or("markdown");
        let path = match self.session_file_path(session_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };
        let store = match SessionStore::open(&path) {
            Ok(s) => s,
            Err(e) => {
                return ServerResponse::err(rpc_id, RpcErrorCode::NotFound, e.to_string(), json!({}));
            }
        };
        let st = self.state.lock().expect("state lock");
        let meta = ExportMeta {
            repo_name: self.config.repo_name.clone(),
            git_branch: self.config.git_branch.clone(),
            cwd: self.config.cwd.display().to_string(),
            provider: st.provider.clone(),
            model: st.model.clone(),
            thinking_level: st.thinking.clone(),
            mode: st.kernel.active_mode_id.clone(),
        };
        let entries = store.active_branch();
        let content = if format == "html" {
            export_entries_html(&meta, &entries)
        } else {
            export_entries_markdown(&meta, &entries)
        };
        ServerResponse::ok(
            rpc_id,
            json!({
                "sessionId": session_id,
                "format": format,
                "content": content,
            }),
        )
    }

    fn handle_session_prompt(self: &Arc<Self>, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(session_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let Some(prompt) = payload.get("prompt").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'prompt'",
                json!({}),
            );
        };
        let prompt_trimmed = prompt.trim().to_string();
        if prompt_trimmed.is_empty() {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "prompt cannot be empty",
                json!({}),
            );
        }

        let path = match self.session_file_path(session_id) {
            Ok(p) => p,
            Err(e) => return ServerResponse::err(rpc_id, RpcErrorCode::BadRequest, e, json!({})),
        };

        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut active = self.active_turns.lock().expect("active_turns lock");
            if active.contains_key(session_id) {
                return ServerResponse::err(
                    rpc_id,
                    RpcErrorCode::Conflict,
                    "session already has a running turn",
                    json!({ "sessionId": session_id }),
                );
            }
            active.insert(
                session_id.to_string(),
                ActiveTurn {
                    cancel: Arc::clone(&cancel),
                },
            );
        }

        let (provider, model, thinking, yolo, active_profile) = {
            let st = self.state.lock().expect("state lock");
            let profile = payload
                .get("mode")
                .and_then(Value::as_str)
                .and_then(|id| st.kernel.modes.get(id).cloned())
                .unwrap_or_else(|| st.kernel.active_mode());
            (
                st.provider.clone(),
                st.model.clone(),
                st.thinking.clone(),
                st.yolo,
                profile,
            )
        };

        let runtime = Arc::clone(self);
        let sid = session_id.to_string();
        let prompt_rpc_id = rpc_id.to_string();

        // Emit user message correlation event immediately so clients promote optimistic echoes.
        self.emit_mux(
            "session/event",
            json!({
                "sessionId": sid,
                "event": {
                    "type": "user_message",
                    "promptRpcId": prompt_rpc_id,
                    "content": prompt_trimmed,
                }
            }),
        );

        std::thread::spawn(move || {
            let run_result = (|| -> Result<(), String> {
                let mut bridge = runtime.open_bridge()?;
                let mut session =
                    SessionStore::open(&path).map_err(|e| format!("open session failed: {e}"))?;
                let telemetry = TelemetryRecorder::default();
                let mut todos = TodoStore::new();

                let shell_name = if cfg!(windows) { "powershell" } else { "bash" };
                let cwd_str = runtime.config.cwd.display().to_string();
                let sys_prompt = if let Some(ref spec) = active_profile.spec {
                    build_system_prompt_for_spec(spec, shell_name, &cwd_str, "", &[], "")
                } else {
                    let builtin = active_profile.builtin_mode.unwrap_or(AgentMode::Normal);
                    build_system_prompt(builtin, shell_name, &cwd_str, "", &[], "")
                };

                let config = AgentConfig {
                    provider,
                    model,
                    system_prompt: Some(sys_prompt),
                    thinking_level: thinking,
                    allowed_tools: active_profile.allowed_tools.clone(),
                    mode_name: Some(active_profile.id.clone()),
                    ..AgentConfig::default()
                };

                let rt_ev = Arc::clone(&runtime);
                let sid_ev = sid.clone();
                let on_event = move |ev: AgentEvent| {
                    let event_val = serde_json::to_value(&ev).unwrap_or_else(|_| json!({}));
                    rt_ev.emit_mux(
                        "session/event",
                        json!({
                            "sessionId": sid_ev,
                            "event": event_val,
                        }),
                    );
                };

                let rt_ap = Arc::clone(&runtime);
                let sid_ap = sid.clone();
                let cancel_ap = Arc::clone(&cancel);
                let mut session_yolo = yolo;
                let on_approval = move |req: ApprovalRequest| -> ApprovalChoice {
                    if session_yolo {
                        return ApprovalChoice::AllowYolo;
                    }
                    if cancel_ap.load(Ordering::Relaxed) {
                        return ApprovalChoice::Deny;
                    }
                    let req_rpc_id = mint_rpc_id("apr");
                    let frame = ServerRequest::new(
                        req_rpc_id.clone(),
                        "approval/requested",
                        json!({
                            "sessionId": sid_ap,
                            "toolName": req.tool_name,
                            "command": req.command,
                            "targetPath": req.target_path,
                            "reason": req.reason,
                        }),
                    );
                    let (tx, rx) = mpsc::channel::<Value>();
                    {
                        let mut guard = rt_ap.pending.lock().expect("pending lock");
                        guard.insert(
                            req_rpc_id.clone(),
                            PendingInteraction {
                                kind: "approval".to_string(),
                                session_id: sid_ap.clone(),
                                frame: frame.clone(),
                                responder: tx,
                            },
                        );
                    }
                    let _ = rt_ap.mux_tx.send(frame);

                    let answer = rx.recv().unwrap_or_else(|_| json!({ "choice": "deny" }));
                    let choice_str = answer
                        .get("choice")
                        .and_then(Value::as_str)
                        .unwrap_or("deny");
                    match choice_str {
                        "allow_once" => ApprovalChoice::AllowOnce,
                        "allow_session" => ApprovalChoice::AllowSession,
                        "allow_yolo" => {
                            session_yolo = true;
                            ApprovalChoice::AllowYolo
                        }
                        _ => ApprovalChoice::Deny,
                    }
                };

                let rt_q = Arc::clone(&runtime);
                let sid_q = sid.clone();
                let cancel_q = Arc::clone(&cancel);
                let on_ask_user = move |question_payload: Value| -> String {
                    if cancel_q.load(Ordering::Relaxed) {
                        return "Cancelled by user.".to_string();
                    }
                    let req_rpc_id = mint_rpc_id("qst");
                    let frame = ServerRequest::new(
                        req_rpc_id.clone(),
                        "question/requested",
                        json!({
                            "sessionId": sid_q,
                            "question": question_payload,
                        }),
                    );
                    let (tx, rx) = mpsc::channel::<Value>();
                    {
                        let mut guard = rt_q.pending.lock().expect("pending lock");
                        guard.insert(
                            req_rpc_id.clone(),
                            PendingInteraction {
                                kind: "question".to_string(),
                                session_id: sid_q.clone(),
                                frame: frame.clone(),
                                responder: tx,
                            },
                        );
                    }
                    let _ = rt_q.mux_tx.send(frame);
                    let answer = rx.recv().unwrap_or_else(|_| json!({ "answer": "" }));
                    answer
                        .get("answer")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| answer.to_string())
                };

                let res = run_turn_loop_cancellable(
                    &mut bridge,
                    &mut session,
                    &telemetry,
                    &mut todos,
                    None,
                    Some(cancel.as_ref()),
                    &config,
                    &prompt_trimmed,
                    on_event,
                    on_approval,
                    on_ask_user,
                );
                if let Err(e) = res {
                    return Err(e.to_string());
                }
                Ok(())
            })();

            if let Err(err) = run_result {
                runtime.emit_host(
                    "host/agent-error",
                    json!({
                        "sessionId": sid,
                        "message": err,
                    }),
                );
                runtime.emit_mux(
                    "session/event",
                    json!({
                        "sessionId": sid,
                        "event": {
                            "type": "turn_error",
                            "message": err,
                        }
                    }),
                );
            }

            runtime
                .active_turns
                .lock()
                .expect("active_turns lock")
                .remove(&sid);
        });

        ServerResponse::ok(
            rpc_id,
            json!({
                "accepted": true,
                "sessionId": session_id,
                "promptRpcId": rpc_id,
            }),
        )
    }

    fn handle_session_cancel(&self, rpc_id: &str, payload: &Value) -> ServerResponse {
        let Some(session_id) = payload.get("sessionId").and_then(Value::as_str) else {
            return ServerResponse::err(
                rpc_id,
                RpcErrorCode::BadRequest,
                "missing 'sessionId'",
                json!({}),
            );
        };
        let cancelled = {
            let guard = self.active_turns.lock().expect("active_turns lock");
            if let Some(turn) = guard.get(session_id) {
                turn.cancel.store(true, Ordering::Relaxed);
                true
            } else {
                false
            }
        };
        // Unblock any pending approval/question for this session.
        let stale: Vec<PendingInteraction> = {
            let mut guard = self.pending.lock().expect("pending lock");
            let ids: Vec<String> = guard
                .iter()
                .filter(|(_, p)| p.session_id == session_id)
                .map(|(k, _)| k.clone())
                .collect();
            ids.into_iter().filter_map(|k| guard.remove(&k)).collect()
        };
        for p in stale {
            let _ = p.responder.send(json!({ "choice": "deny", "answer": "" }));
        }
        ServerResponse::ok(
            rpc_id,
            json!({ "sessionId": session_id, "cancelled": cancelled }),
        )
    }
}
