use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Three-domain event taxonomy ported from DeepSeek Harness:
/// - Session: durable session facts
/// - Agent: live turn/step/stream lifecycle
/// - Capability: policy/tool/extension seam events
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "domain", rename_all = "snake_case")]
pub enum KernelEvent {
    Session {
        session_id: String,
        kind: String,
        payload: Value,
    },
    Agent {
        session_id: String,
        kind: String,
        payload: Value,
    },
    Capability {
        capability: String,
        action: String,
        payload: Value,
    },
    PluginLifecycle {
        plugin_id: String,
        state: String,
    },
    ModeChanged {
        mode_id: String,
    },
}
