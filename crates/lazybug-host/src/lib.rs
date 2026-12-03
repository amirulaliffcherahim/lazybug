pub mod apiproxy;
pub mod runtime;
pub mod webserver;

pub use apiproxy::{
    ClientRequest, ClientResponse, RpcError, RpcErrorCode, RpcMessage, RpcReceipt, RpcResult,
    ServerRequest, ServerResponse, SessionSummary, mint_rpc_id,
};
pub use runtime::{HostConfig, HostRuntime};
pub use webserver::{build_router, serve};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    static TEST_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    fn test_runtime() -> Arc<HostRuntime> {
        let n = TEST_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("host-tests")
            .join(format!("run_{}_{}", std::process::id(), n));
        let cfg = HostConfig {
            python_exe: "python".to_string(),
            python_dir: tmp.join("python"),
            sessions_dir: tmp.join("sessions"),
            user_home: tmp.join("home"),
            cwd: tmp.clone(),
            repo_name: "lazybug".to_string(),
            git_branch: Some("feat/app-harness".to_string()),
            provider: "deepseek".to_string(),
            model: "deepseek-chat".to_string(),
            thinking: "medium".to_string(),
            mode: "normal".to_string(),
            yolo: false,
            offline: true,
            web_dist_dir: None,
        };
        HostRuntime::new(cfg).expect("runtime init")
    }

    use std::sync::Arc;

    #[test]
    fn four_quadrant_session_lifecycle_and_mode_switch() {
        let rt = test_runtime();

        // Create session
        let created = rt.call_unary(ClientRequest {
            kind: "client-request".into(),
            rpc_id: "c_1".into(),
            method: "session.create".into(),
            payload: json!({ "name": "Test Session" }),
        });
        assert_eq!(created.rpc_id, "c_1");
        let RpcResult::Ok { ok, value } = created.result else {
            panic!("expected ok");
        };
        assert!(ok);
        let sid = value["session"]["id"].as_str().unwrap().to_string();

        // List sessions
        let listed = rt.call_unary(ClientRequest {
            kind: "client-request".into(),
            rpc_id: "c_2".into(),
            method: "session.list".into(),
            payload: json!({}),
        });
        let RpcResult::Ok { value, .. } = listed.result else {
            panic!("expected ok");
        };
        assert_eq!(value["items"].as_array().unwrap().len(), 1);
        assert_eq!(value["items"][0]["id"], sid);

        // Switch mode (= profile)
        let switched = rt.call_unary(ClientRequest {
            kind: "client-request".into(),
            rpc_id: "c_3".into(),
            method: "host.setMode".into(),
            payload: json!({ "mode": "plan" }),
        });
        let RpcResult::Ok { value, .. } = switched.result else {
            panic!("expected ok");
        };
        assert_eq!(value["activeMode"], "plan");

        // Unknown method fails loud with bad-request
        let unknown = rt.call_unary(ClientRequest {
            kind: "client-request".into(),
            rpc_id: "c_4".into(),
            method: "nope.invalid".into(),
            payload: json!({}),
        });
        let RpcResult::Err { error, .. } = unknown.result else {
            panic!("expected err");
        };
        assert_eq!(error.code, RpcErrorCode::BadRequest);
    }

    #[test]
    fn respond_returns_not_pending_for_unknown_rpc_id() {
        let rt = test_runtime();
        let receipt = rt.respond(ClientResponse {
            kind: "client-response".into(),
            rpc_id: "apr_nonexistent".into(),
            result: json!({ "choice": "allow_once" }),
        });
        assert_eq!(receipt, RpcReceipt::not_pending());
    }
}
