use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

static RPC_SEQ: AtomicU64 = AtomicU64::new(1);

/// Mint a unique server-side RPC identifier.
pub fn mint_rpc_id(prefix: &str) -> String {
    let n = RPC_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

/// Four-quadrant RPC wire envelope ported from DeepSeek Harness (`dsh-host-apiproxy`):
/// 1. ClientRequest  (client -> server, POST /api/<method>)
/// 2. ServerResponse (server -> client, HTTP 200 body)
/// 3. ServerRequest  (server -> client, WebSocket downlink)
/// 4. ClientResponse (client -> server, POST /api/respond)
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RpcMessage {
    #[serde(rename = "client-request")]
    ClientRequest(ClientRequest),
    #[serde(rename = "server-response")]
    ServerResponse(ServerResponse),
    #[serde(rename = "server-request")]
    ServerRequest(ServerRequest),
    #[serde(rename = "client-response")]
    ClientResponse(ClientResponse),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientRequest {
    #[serde(rename = "type", default = "default_client_request_tag")]
    pub kind: String,
    pub rpc_id: String,
    pub method: String,
    #[serde(default)]
    pub payload: Value,
}

fn default_client_request_tag() -> String {
    "client-request".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerResponse {
    #[serde(rename = "type")]
    pub kind: String,
    pub rpc_id: String,
    pub result: RpcResult,
}

impl ServerResponse {
    pub fn ok(rpc_id: impl Into<String>, value: Value) -> Self {
        Self {
            kind: "server-response".to_string(),
            rpc_id: rpc_id.into(),
            result: RpcResult::Ok { ok: true, value },
        }
    }

    pub fn err(rpc_id: impl Into<String>, code: RpcErrorCode, message: impl Into<String>, details: Value) -> Self {
        Self {
            kind: "server-response".to_string(),
            rpc_id: rpc_id.into(),
            result: RpcResult::Err {
                ok: false,
                error: RpcError {
                    code,
                    message: message.into(),
                    details,
                },
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RpcResult {
    Ok { ok: bool, value: Value },
    Err { ok: bool, error: RpcError },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum RpcErrorCode {
    BadRequest,
    NotFound,
    Conflict,
    Unauthorized,
    Internal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcError {
    pub code: RpcErrorCode,
    pub message: String,
    pub details: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerRequest {
    #[serde(rename = "type")]
    pub kind: String,
    pub rpc_id: String,
    pub method: String,
    pub payload: Value,
}

impl ServerRequest {
    pub fn new(rpc_id: impl Into<String>, method: impl Into<String>, payload: Value) -> Self {
        Self {
            kind: "server-request".to_string(),
            rpc_id: rpc_id.into(),
            method: method.into(),
            payload,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClientResponse {
    #[serde(rename = "type", default = "default_client_response_tag")]
    pub kind: String,
    pub rpc_id: String,
    pub result: Value,
}

fn default_client_response_tag() -> String {
    "client-response".to_string()
}

/// Carrier-layer receipt returned by `POST /api/respond`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum RpcReceipt {
    Accepted { accepted: bool },
    Rejected { accepted: bool, reason: String },
}

impl RpcReceipt {
    pub fn accepted() -> Self {
        Self::Accepted { accepted: true }
    }

    pub fn not_pending() -> Self {
        Self::Rejected {
            accepted: false,
            reason: "not-pending".to_string(),
        }
    }

    pub fn bad_response() -> Self {
        Self::Rejected {
            accepted: false,
            reason: "bad-response".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSummary {
    pub id: String,
    pub name: Option<String>,
    pub preview: String,
    pub entry_count: usize,
    pub updated_at: u64,
    pub running: bool,
}
