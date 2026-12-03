pub mod compact;
pub mod compress;
pub mod export;
pub mod mode;
pub mod overflow;
pub mod verification;
pub mod workflows;

pub use compact::{CutPlan, DEFAULT_KEEP_RECENT_TOKENS, DEFAULT_RESERVE_TOKENS};
pub use compress::{CompressionStats, OutputStore, compress_tool_output};
pub use export::{ExportMeta, export_entries_html, export_entries_markdown, format_tokens};
pub use mode::{
    ALL_MODES, ALL_SHELLS, AgentMode, ModeScope, ModeSpec, ModeWorkflow, append_model_profile,
    build_system_prompt, build_system_prompt_for_spec, parse_mode_markdown,
};
pub use overflow::{estimate_tokens, is_context_overflow, is_context_overflow_text};
pub use verification::{NUDGE_MESSAGE, VerificationGate};
pub use workflows::{ProofOutcome, ProofState, evaluate_proof_reply};

use lazybug_durable::{EntryKind, EntryUsage, SessionStore};
use lazybug_mcp::McpManager;
use lazybug_pybridge::{
    AssistantMessage, BridgeError, ChatMessage, CompletionRequest, ExtensionPort, PolicyPort,
    ProviderPort, ToolCall,
};
use lazybug_telemetry::usage::{UsageEventInput, UsageLogger, default_usage_log_path, fnv1a_hex};
pub use lazybug_telemetry::TelemetryRecorder;
use lazybug_tools::codemode::run_codemode_script;
use lazybug_tools::hooks::HookRegistry;
use lazybug_tools::{
    TodoStore, ToolError, builtin_tool_definitions, core_tool_definitions, execute_builtin_tool,
    execute_builtin_tool_approved_cancellable, execute_todo_tool,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AgentError {
    #[error("provider bridge error: {0}")]
    Bridge(#[from] BridgeError),
    #[error("session error: {0}")]
    Session(#[from] lazybug_durable::SessionError),
    #[error("max turns exceeded ({0})")]
    MaxTurnsExceeded(usize),
    #[error("turn cancelled by user")]
    Cancelled,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStart { turn: usize },
    Status { text: String },
    ThinkingDelta { delta: String },
    TextDelta { delta: String },
    ToolCallStart {
        id: String,
        name: String,
        #[serde(skip_serializing_if = "String::is_empty")]
        args_json: String,
    },
    ToolCallEnd {
        id: String,
        name: String,
        is_error: bool,
        output: String,
        #[serde(default)]
        duration_ms: u64,
    },
    /// Provider retry with a known delay; the UI renders the live countdown.
    Retry {
        attempt: usize,
        max_attempts: usize,
        delay_ms: u64,
    },
    /// The agent compacted the session. `reason` is `manual` | `threshold` | `overflow`, matching
    /// pi's `compaction_start` event; the CLI maps it onto its own `CompactionReason`.
    Compaction {
        reason: String,
        summarized: usize,
        kept: usize,
        before_tokens: u64,
    },
    SteeringInjected { text: String },
    TurnUsage { input_tokens: u64, cache_read_tokens: u64 },
    TurnEnd { stop_reason: String },
}

#[derive(Debug, Clone)]
pub struct ApprovalRequest {
    pub tool_name: String,
    pub command: Option<String>,
    pub target_path: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalChoice {
    AllowOnce,
    AllowSession,
    AllowYolo,
    Deny,
}

/// Persona configuration for `spawn_agent(mode="...")`, decoupled from `lazybug-tui`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentPersona {
    pub id: String,
    pub system_prompt: String,
    pub allowed_tools: Option<Vec<String>>,
    pub model: Option<String>,
    pub thinking: Option<String>,
    pub max_turns: Option<usize>,
    pub verify_edits: Option<bool>,
}

pub struct AgentConfig {
    pub provider: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub thinking_level: String,
    pub max_turns: usize,
    pub max_retries: usize,
    /// First retry delay; each later attempt doubles it (pi's `settings.retry.baseDelayMs`).
    pub base_delay_ms: u64,
    /// Upper bound for a single retry delay (pi's `settings.retry.maxAgentDelayMs`).
    pub max_delay_ms: u64,
    pub allowed_tools: Option<Vec<String>>,
    pub mode_name: Option<String>,
    pub codemode: String,
    pub steering_queue: Option<Arc<Mutex<VecDeque<String>>>>,
    pub output_store: Option<Arc<Mutex<OutputStore>>>,
    /// Model context window in tokens; `0` disables threshold compaction.
    pub context_window: u64,
    /// Headroom kept free below the window before compacting (pi's `reserveTokens`).
    pub reserve_tokens: u64,
    /// Refuse a stop that follows an unverified edit (default on; settings opt-out).
    pub verify_edits: bool,
    /// Hard cap on outbound LLM requests per prompt (including retries, nudges, compactions,
    /// and subagents). `0` = unlimited.
    pub max_prompt_requests: usize,
    /// Hard cap on cumulative uncached input tokens per prompt. `0` = unlimited.
    pub max_prompt_uncached_tokens: u64,
    /// Optional per-request forensic usage logger (shared with subagents).
    pub usage_logger: Option<UsageLogger>,
    /// Override for the forensic usage log `source` field (`"main"`, `"subagent"`, `"goldfish"`, ...).
    pub request_source: Option<String>,
    /// Shared outbound request counter across parent + subagents for `max_prompt_requests`.
    pub prompt_request_counter: Option<Arc<AtomicUsize>>,
    /// Shared uncached input token counter across parent + subagents for `max_prompt_uncached_tokens`.
    pub prompt_uncached_counter: Option<Arc<AtomicU64>>,
    /// Subagent personas available to `spawn_agent(mode="...")`.
    pub subagent_personas: Vec<SubagentPersona>,
    /// Active OS shell (`"powershell"` / `"bash"`), used to keep only the active shell in core.
    pub active_shell: Option<String>,
}

/// Classify a successful reply as an overflow, if it is one.
///
/// `length` is only treated as overflow when the model produced **no** output: without the model's
/// configured output cap we cannot tell a truncated-but-recoverable answer from a genuine one, so
/// only the unambiguous signature (input filled the window, nothing left to generate) counts.
fn reply_overflow(reply: &AssistantMessage, config: &AgentConfig) -> Option<&'static str> {
    if crate::overflow::is_silent_overflow(
        &reply.stop_reason,
        reply.usage.input_tokens.saturating_add(reply.usage.cache_read_tokens),
        reply.usage.output_tokens,
        config.context_window,
    ) {
        return Some("silent");
    }
    if crate::overflow::is_recoverable_length(&reply.stop_reason, reply.usage.output_tokens, 1) {
        return Some("length");
    }
    None
}

/// pi's exact hard-fail text when a turn overflows twice in a row.
const OVERFLOW_RECOVERY_FAILED: &str = "Context overflow recovery failed after one compact-and-retry \
attempt. Try reducing context or switching to a larger-context model.";

/// Retry budget, matching pi's `settings.retry.maxRetries`.
pub const DEFAULT_MAX_RETRIES: usize = 3;
/// First retry delay, matching pi's `settings.retry.baseDelayMs`.
pub const DEFAULT_BASE_DELAY_MS: u64 = 2_000;
/// Per-attempt delay ceiling, matching pi's `settings.retry.maxAgentDelayMs`.
pub const DEFAULT_MAX_DELAY_MS: u64 = 60_000;

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            provider: "deepseek".to_string(),
            model: "deepseek-v4-pro".to_string(),
            system_prompt: None,
            thinking_level: "medium".to_string(),
            max_turns: 40,
            max_retries: DEFAULT_MAX_RETRIES,
            base_delay_ms: DEFAULT_BASE_DELAY_MS,
            max_delay_ms: DEFAULT_MAX_DELAY_MS,
            allowed_tools: None,
            mode_name: None,
            codemode: "off".to_string(),
            steering_queue: None,
            output_store: None,
            context_window: 0,
            reserve_tokens: crate::compact::DEFAULT_RESERVE_TOKENS,
            verify_edits: true,
            max_prompt_requests: 0,
            max_prompt_uncached_tokens: 0,
            usage_logger: None,
            request_source: None,
            prompt_request_counter: None,
            prompt_uncached_counter: None,
            subagent_personas: Vec::new(),
            active_shell: None,
        }
    }
}

const MODE_REMINDER_PREFIX: &str = "<system-reminder>Operational mode changed";

/// Appended (never prepended) so the `exit_code=...` first line the verification gate reads
/// stays first, and compact enough that repeating it costs almost nothing.
pub const REPEAT_CALL_NOTE: &str = "[Note: this exact tool call already ran in the previous step \
with the same output; use the result above and try a different step.]";

/// Returned as a synthetic tool error on repeat #3+ of the same `(tool, normalized_args)` call
/// with identical output, making multi-turn repeat spirals impossible.
pub const REPEAT_CALL_BLOCK_ERROR: &str = "Tool error: loop breaker tripped — this exact tool call \
already repeated with identical output. Do not call it again; use the result above and try a \
different step.";

/// Flags a tool call that repeats the immediately preceding one with an identical result, and
/// escalates to a hard block on repeat #3+.
///
/// Every step re-sends the whole transcript, so a duplicated call is the most expensive kind of
/// wasted turn. The state is per turn loop: a different tool, different arguments or a changed
/// output simply becomes the new baseline, so re-running a test after an edit is never flagged.
#[derive(Default)]
struct RepeatCallGuard {
    last: Option<(String, String, String, usize)>,
}

impl RepeatCallGuard {
    fn normalize_args(args_json: &str) -> String {
        serde_json::from_str::<serde_json::Value>(args_json)
            .map(|value| value.to_string())
            .unwrap_or_else(|_| args_json.trim().to_string())
    }

    /// True on repeat #3+ of the same `(name, normalized_args)` after repeat #2 already produced
    /// identical output and received the soft nudge.
    fn should_hard_block(&self, name: &str, args_json: &str) -> bool {
        let args = Self::normalize_args(args_json);
        self.last
            .as_ref()
            .is_some_and(|(prev_name, prev_args, _, count)| {
                prev_name == name && prev_args == &args && *count >= 2
            })
    }

    fn notice(&mut self, name: &str, args_json: &str, output: &str) -> Option<&'static str> {
        let args = Self::normalize_args(args_json);
        if let Some((prev_name, prev_args, prev_out, count)) = self.last.as_mut()
            && prev_name == name
            && prev_args == &args
            && prev_out == output
        {
            *count += 1;
            return Some(REPEAT_CALL_NOTE);
        }
        self.last = Some((name.to_string(), args, output.to_string(), 1));
        None
    }
}

pub fn mode_transition_reminder(prev: Option<&str>, current: &str) -> Option<String> {
    if prev == Some(current) {
        return None;
    }
    let msg = match current {
        "plan" | "ask" => format!(
            "{MODE_REMINDER_PREFIX} to {}. You are in read-only mode. Only read, grep, find, and ls are permitted. Do not attempt file edits or shell commands.</system-reminder>",
            current.to_uppercase()
        ),
        "rea" => format!(
            "{MODE_REMINDER_PREFIX} to REA (reverse-engineering). Read, search, and shell inspection tools are enabled; file write/edit tools are disabled.</system-reminder>"
        ),
        "cyber" | "normal" if matches!(prev, Some("plan" | "ask" | "rea")) => format!(
            "{MODE_REMINDER_PREFIX} from {} to {}. You are no longer in read-only mode. Full file edit, shell, and verification tools are now permitted.</system-reminder>",
            prev.unwrap_or("plan").to_uppercase(),
            current.to_uppercase()
        ),
        _ => return None,
    };
    Some(msg)
}

fn extract_http_status(msg: &str) -> Option<u16> {
    let lower = msg.to_ascii_lowercase();
    for needle in ["http ", "status ", "status_code="] {
        if let Some(pos) = lower.find(needle) {
            let digits: String = lower[pos + needle.len()..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if digits.len() == 3
                && let Ok(code) = digits.parse::<u16>()
            {
                return Some(code);
            }
        }
    }
    None
}

/// Snapshot one turn's provider usage for the session log.
fn entry_usage(usage: &lazybug_pybridge::Usage) -> EntryUsage {
    EntryUsage {
        input_tokens: usage.input_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: usage.reasoning_tokens,
    }
}

pub fn sanitize_messages_for_provider(provider: &str, messages: &mut Vec<ChatMessage>) {
    // Drop stale mode-change reminders and empty assistant turns from historical replay
    messages.retain(|m| {
        !m.content.starts_with(MODE_REMINDER_PREFIX)
            && (m.role != "assistant"
                || !m.content.trim().is_empty()
                || !m.tool_calls.is_empty())
    });

    let mut normalized: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut i = 0;
    while i < messages.len() {
        let mut msg = messages[i].clone();
        if provider != "agy" {
            for tc in &mut msg.tool_calls {
                tc.thought_signature = None;
            }
        }
        if provider != "deepseek" {
            msg.reasoning_content = None;
        }
        if msg.role == "assistant" && !msg.tool_calls.is_empty() {
            let expected_ids: Vec<(String, String)> = msg
                .tool_calls
                .iter()
                .map(|tc| (tc.id.clone(), tc.name.clone()))
                .collect();
            normalized.push(msg);
            let mut j = i + 1;
            let mut seen_ids: Vec<String> = Vec::new();
            let mut deferred: Vec<ChatMessage> = Vec::new();
            // Scan past non-tool messages (interrupt/steering user turns recorded
            // between a tool call and its results) so tool results stay glued to
            // the assistant message that issued them. Strict providers (Mistral,
            // vibe) 400 with "Unexpected role 'tool'" if a user message separates
            // the assistant tool_calls from their results.
            while j < messages.len() {
                if messages[j].role == "tool" {
                    if let Some(id) = &messages[j].tool_call_id {
                        seen_ids.push(id.clone());
                    }
                    normalized.push(messages[j].clone());
                } else if matches!(messages[j].role.as_str(), "user" | "assistant")
                    && messages[j].tool_calls.is_empty()
                {
                    deferred.push(messages[j].clone());
                } else {
                    break;
                }
                j += 1;
            }
            for (id, name) in expected_ids {
                if !seen_ids.iter().any(|s| s == &id) {
                    normalized.push(ChatMessage {
                        role: "tool".to_string(),
                        content: "[interrupted]".to_string(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: Some(id),
                        name: Some(name),
                    });
                }
            }
            // Re-emit deferred user/assistant messages only once every pending
            // tool result (real or [interrupted] stub) precedes them.
            normalized.extend(deferred);
            i = j;
            continue;
        }
        normalized.push(msg);
        i += 1;
    }
    // Merge consecutive plain user messages so strict providers (vibe/claude/deepseek) never 400
    let mut merged: Vec<ChatMessage> = Vec::with_capacity(normalized.len());
    for msg in normalized {
        if msg.role == "user"
            && msg.tool_calls.is_empty()
            && let Some(prev) = merged.last_mut()
            && prev.role == "user"
            && prev.tool_calls.is_empty()
        {
            if !prev.content.is_empty() && !msg.content.is_empty() {
                prev.content.push_str("\n\n");
            }
            prev.content.push_str(&msg.content);
            continue;
        }
        merged.push(msg);
    }
    *messages = merged;
}

fn is_transient_error(err: &BridgeError) -> bool {
    let text = err.to_string();
    [
        "HTTP 408",
        "HTTP 409",
        "HTTP 429",
        "HTTP 500",
        "HTTP 502",
        "HTTP 503",
        "HTTP 504",
        "HTTP 520",
        "HTTP 522",
        "HTTP 524",
        "ReadTimeout",
        "StreamTimeout",
        "stream stalled",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "Server disconnected",
        "peer closed connection",
        "incomplete chunked read",
        "timed out",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

fn extract_web_queries(args: &Value) -> Vec<String> {
    if let Some(arr) = args.get("queries").and_then(Value::as_array) {
        let qs: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !qs.is_empty() {
            return qs;
        }
    }
    args.get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| vec![s.to_string()])
        .unwrap_or_default()
}

/// Exponential backoff delay for a 1-indexed retry attempt: `min(base * 2^(attempt-1), max)`.
///
/// Saturating so a very large attempt can never overflow or panic.
pub fn retry_delay_ms(base_ms: u64, max_ms: u64, attempt: usize) -> u64 {
    let shift = attempt.saturating_sub(1).min(32) as u32;
    let delay = base_ms.saturating_mul(1u64.checked_shl(shift).unwrap_or(u64::MAX));
    if max_ms == 0 {
        return delay;
    }
    delay.min(max_ms)
}

/// Sleep for `delay_ms`, waking early (returning `true`) when the turn is cancelled.
pub(crate) fn sleep_cancellable(cancel: Option<&AtomicBool>, delay_ms: u64) -> bool {
    let slices = (delay_ms / 50).max(1);
    for _ in 0..slices {
        if is_cancelled(cancel) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    is_cancelled(cancel)
}

fn parse_retry_after_secs(err_text: &str) -> Option<u64> {
    let start = err_text.find("[retry_after=")?;
    let rest = &err_text[start + 13..];
    let end = rest.find("s]")?;
    let secs = rest[..end].trim().parse::<u64>().ok()?;
    Some(secs.clamp(1, 60))
}

const TOOL_RESULT_MAX_BYTES: usize = 24 * 1024;

pub fn cap_tool_output(text: &str) -> String {
    if text.len() <= TOOL_RESULT_MAX_BYTES {
        return text.to_string();
    }
    let mut head_end = 16 * 1024;
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(6 * 1024);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n...[truncated {omitted} bytes]...\n{}",
        &text[..head_end],
        &text[tail_start..]
    )
}

pub(crate) fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::SeqCst))
}

pub fn run_turn_loop<B: ProviderPort + PolicyPort + ExtensionPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    telemetry: &TelemetryRecorder,
    config: &AgentConfig,
    user_prompt: &str,
) -> Result<AssistantMessage, AgentError> {
    run_turn_loop_streaming(bridge, session, telemetry, config, user_prompt, |_| {})
}

pub fn run_turn_loop_streaming<B: ProviderPort + PolicyPort + ExtensionPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    telemetry: &TelemetryRecorder,
    config: &AgentConfig,
    user_prompt: &str,
    on_event: impl FnMut(AgentEvent),
) -> Result<AssistantMessage, AgentError> {
    let mut todos = TodoStore::new();
    run_turn_loop_interactive(
        bridge,
        session,
        telemetry,
        &mut todos,
        config,
        user_prompt,
        on_event,
        |_| ApprovalChoice::AllowOnce,
        |_| "No interactive UI available.".to_string(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_turn_loop_interactive<B: ProviderPort + PolicyPort + ExtensionPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    telemetry: &TelemetryRecorder,
    todos: &mut TodoStore,
    config: &AgentConfig,
    user_prompt: &str,
    on_event: impl FnMut(AgentEvent),
    on_approval: impl FnMut(ApprovalRequest) -> ApprovalChoice,
    on_ask_user: impl FnMut(Value) -> String,
) -> Result<AssistantMessage, AgentError> {
    run_turn_loop_with_mcp(
        bridge,
        session,
        telemetry,
        todos,
        None,
        config,
        user_prompt,
        on_event,
        on_approval,
        on_ask_user,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_turn_loop_with_mcp<B: ProviderPort + PolicyPort + ExtensionPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    telemetry: &TelemetryRecorder,
    todos: &mut TodoStore,
    mcp: Option<&mut McpManager>,
    config: &AgentConfig,
    user_prompt: &str,
    on_event: impl FnMut(AgentEvent),
    on_approval: impl FnMut(ApprovalRequest) -> ApprovalChoice,
    on_ask_user: impl FnMut(Value) -> String,
) -> Result<AssistantMessage, AgentError> {
    run_turn_loop_cancellable(
        bridge,
        session,
        telemetry,
        todos,
        mcp,
        None,
        config,
        user_prompt,
        on_event,
        on_approval,
        on_ask_user,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_turn_loop_cancellable<B: ProviderPort + PolicyPort + ExtensionPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    telemetry: &TelemetryRecorder,
    todos: &mut TodoStore,
    mcp: Option<&mut McpManager>,
    cancel: Option<&AtomicBool>,
    config: &AgentConfig,
    user_prompt: &str,
    mut on_event: impl FnMut(AgentEvent),
    mut on_approval: impl FnMut(ApprovalRequest) -> ApprovalChoice,
    mut on_ask_user: impl FnMut(Value) -> String,
) -> Result<AssistantMessage, AgentError> {
    run_turn_loop_inner(
        bridge,
        session,
        telemetry,
        todos,
        mcp,
        cancel,
        config,
        user_prompt,
        &mut on_event,
        &mut on_approval,
        &mut on_ask_user,
    )
}

/// Rebuild the provider message array from the session's compaction-aware context.
///
/// Uses `context_entries()` (pi's `buildContextEntries`) rather than `active_branch()` so the tail
/// a compaction summary keeps verbatim is restored in place. Called once per prompt and again after
/// every compaction, so a compaction cannot leave the request carrying the pre-compaction history.
fn build_branch_messages(session: &SessionStore) -> Vec<ChatMessage> {
    let mut messages: Vec<ChatMessage> = Vec::new();
    for entry in session.context_entries() {
        match entry.kind {
            EntryKind::Message => {
                messages.push(ChatMessage {
                    role: entry.role,
                    content: entry.content,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
            }
            EntryKind::CompactionSummary | EntryKind::BranchSummary => {
                messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: format!("<session_summary>\n{}\n</session_summary>", entry.content),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
                messages.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: "Understood. I have the prior session summary and am ready to continue."
                        .to_string(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
            }
            EntryKind::ToolCall => {
                let args: Value = serde_json::from_str(&entry.content)
                    .unwrap_or_else(|_| Value::Object(Default::default()));
                let tc = ToolCall {
                    id: entry.tool_call_id.unwrap_or_default(),
                    name: entry.tool_name.unwrap_or_default(),
                    arguments: args,
                    thought_signature: None,
                };
                if let Some(last) = messages.last_mut()
                    && last.role == "assistant"
                    && !last.tool_calls.is_empty()
                {
                    last.tool_calls.push(tc);
                } else {
                    messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![tc],
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            EntryKind::ToolResult => {
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: entry.content,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: entry.tool_call_id,
                    name: entry.tool_name,
                });
            }
            EntryKind::ModelChange | EntryKind::ModeChange | EntryKind::SessionMeta | EntryKind::Label => {}
        }
    }
    messages
}

/// Compact the session from inside the turn loop and rebuild the request messages.
///
/// Returns the plan so the caller can report what happened; `Err` means the request should keep
/// its current (uncompacted) messages.
#[allow(clippy::too_many_arguments)]
fn compact_in_loop<B: ProviderPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    config: &AgentConfig,
    cancel: Option<&AtomicBool>,
    reason: &str,
    before_tokens: u64,
    usage_logger: Option<&UsageLogger>,
    req_counter: &AtomicUsize,
    turn_idx: usize,
    on_event: &mut dyn FnMut(AgentEvent),
) -> Option<Vec<ChatMessage>> {
    // Summarize the compaction-aware context, so a previous compaction's kept tail is included
    // rather than silently dropped.
    let branch = session.context_entries();
    let mut options = crate::compact::SummarizeOptions {
        provider: config.provider.clone(),
        model: config.model.clone(),
        instruction: crate::compact::DEFAULT_INSTRUCTION.to_string(),
        keep_recent_tokens: crate::compact::DEFAULT_KEEP_RECENT_TOKENS,
        max_retries: config.max_retries,
        base_delay_ms: config.base_delay_ms,
        max_delay_ms: config.max_delay_ms,
        cancel,
        on_retry: &mut |attempt, max_attempts, delay_ms| {
            on_event(AgentEvent::Retry {
                attempt,
                max_attempts,
                delay_ms,
            });
        },
    };
    req_counter.fetch_add(1, Ordering::Relaxed);
    let compact_started = std::time::Instant::now();
    let plan = match crate::compact::summarize(bridge, &branch, &mut options) {
        Ok(plan) => {
            if let Some(logger) = usage_logger {
                logger.record_request(UsageEventInput {
                    turn_idx,
                    source: "compact".to_string(),
                    provider: config.provider.clone(),
                    model: config.model.clone(),
                    http_status: 200,
                    stop_reason: "stop".to_string(),
                    wall_ms: compact_started.elapsed().as_millis() as u64,
                    in_uncached: before_tokens,
                    compaction_occurred: true,
                    ..Default::default()
                });
            }
            plan
        }
        Err(err) => {
            if let Some(logger) = usage_logger {
                logger.record_request(UsageEventInput {
                    turn_idx,
                    source: "compact".to_string(),
                    provider: config.provider.clone(),
                    model: config.model.clone(),
                    http_status: 500,
                    stop_reason: "error".to_string(),
                    wall_ms: compact_started.elapsed().as_millis() as u64,
                    compaction_occurred: true,
                    ..Default::default()
                });
            }
            on_event(AgentEvent::Status {
                text: format!("Compaction failed: {err}"),
            });
            return None;
        }
    };
    if let Err(err) = crate::compact::apply_summary(session, &branch, &plan) {
        on_event(AgentEvent::Status {
            text: format!("Compaction could not be persisted: {err}"),
        });
        return None;
    }
    on_event(AgentEvent::Compaction {
        reason: reason.to_string(),
        summarized: plan.summarized,
        kept: plan.kept,
        before_tokens,
    });
    Some(build_branch_messages(session))
}

#[allow(clippy::too_many_arguments)]
fn run_turn_loop_inner<B: ProviderPort + PolicyPort + ExtensionPort>(
    bridge: &mut B,
    session: &mut SessionStore,
    telemetry: &TelemetryRecorder,
    todos: &mut TodoStore,
    mut mcp: Option<&mut McpManager>,
    cancel: Option<&AtomicBool>,
    config: &AgentConfig,
    user_prompt: &str,
    on_event: &mut dyn FnMut(AgentEvent),
    on_approval: &mut dyn FnMut(ApprovalRequest) -> ApprovalChoice,
    on_ask_user: &mut dyn FnMut(Value) -> String,
) -> Result<AssistantMessage, AgentError> {
    // Determine prior active mode from session before appending user turn
    let prev_mode = session
        .active_branch()
        .into_iter()
        .rev()
        .find(|e| e.kind == EntryKind::ModeChange)
        .map(|e| e.content);
    let mode_reminder = config
        .mode_name
        .as_deref()
        .and_then(|cur| mode_transition_reminder(prev_mode.as_deref(), cur));

    session.append("user", user_prompt)?;
    let mut messages = build_branch_messages(session);
    sanitize_messages_for_provider(&config.provider, &mut messages);
    if let Some(reminder) = mode_reminder {
        let insert_idx = messages.len().saturating_sub(1);
        messages.insert(
            insert_idx,
            ChatMessage {
                role: "user".to_string(),
                content: reminder,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            },
        );
    }

    let ext_tools = bridge.list_extension_tools().unwrap_or_default();
    let ext_tool_names: Vec<String> = ext_tools.iter().map(|t| t.name.clone()).collect();
    let codemode_setting = config.codemode.trim().to_lowercase();
    let default_shell = if cfg!(windows) { "powershell" } else { "bash" };
    let active_shell = config
        .active_shell
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_shell);
    let base_builtins = if config.allowed_tools.is_some() {
        builtin_tool_definitions()
    } else {
        core_tool_definitions(active_shell)
    };
    let mut tools: Vec<_> = base_builtins
        .into_iter()
        .filter(|t| {
            if t.name == "codemode" {
                return codemode_setting == "on" || codemode_setting == "only";
            }
            if codemode_setting == "only"
                && !matches!(
                    t.name.as_str(),
                    "todo" | "ask_user_question" | "retrieve_output"
                )
            {
                return false;
            }
            config
                .allowed_tools
                .as_ref()
                .is_none_or(|allow| allow.iter().any(|a| a == &t.name))
        })
        .collect();
    if config.allowed_tools.is_none() || !ext_tools.is_empty() {
        let mut extra_tools = Vec::new();
        for ext in ext_tools {
            if !tools.iter().any(|t| t.name == ext.name)
                && !extra_tools.iter().any(|t: &lazybug_pybridge::ToolDefinition| t.name == ext.name)
            {
                extra_tools.push(ext);
            }
        }
        if config.allowed_tools.is_none()
            && let Some(mgr) = mcp.as_deref()
        {
            for m_tool in mgr.tool_definitions() {
                if !tools.iter().any(|t| t.name == m_tool.name)
                    && !extra_tools.iter().any(|t| t.name == m_tool.name)
                {
                    extra_tools.push(m_tool);
                }
            }
        }
        // Builtins already have fixed source order; sort extension + MCP tools by name so
        // `tools_hash` and the KV-cache prefix never drift across map insertion orders.
        extra_tools.sort_by(|a, b| a.name.cmp(&b.name));
        tools.extend(extra_tools);
    }

    let cwd_for_hooks = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let hooks = HookRegistry::load_default(&cwd_for_hooks, true);
    let mut last_partial_text = String::new();
    let mut repeat_guard = RepeatCallGuard::default();
    let active_logger: Option<UsageLogger> = config.usage_logger.clone().or_else(|| {
        session.path().map(|p| {
            let sid = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("session")
                .to_string();
            UsageLogger::new(sid.clone(), default_usage_log_path(&sid))
        })
    });
    let req_counter = config
        .prompt_request_counter
        .clone()
        .unwrap_or_else(|| Arc::new(AtomicUsize::new(0)));
    let uncached_counter = config
        .prompt_uncached_counter
        .clone()
        .unwrap_or_else(|| Arc::new(AtomicU64::new(0)));
    let system_text_for_hash = config.system_prompt.clone().unwrap_or_default();
    let tools_text_for_hash = serde_json::to_string(&tools).unwrap_or_default();
    let mut pending_anomalies: Vec<String> = Vec::new();
    let mut next_is_verification_nudge = false;
    let mut compaction_just_ran = false;
    let mut cumulative_usage = lazybug_pybridge::Usage::default();
    let mut last_context_tokens: u64 = 0;
    let mut overflow_recovery_attempted = false;
    let mut threshold_compactions = 0usize;
    // Read-only modes cannot mutate, so the gate is off there by construction.
    let mut gate = crate::verification::VerificationGate::new(
        config.verify_edits && !crate::verification::mode_is_read_only(config.mode_name.as_deref()),
    );
    for turn in 0..config.max_turns {
        if is_cancelled(cancel) {
            let note = if last_partial_text.trim().is_empty() {
                "[Interrupted by user]".to_string()
            } else {
                format!("{last_partial_text}\n\n[Interrupted by user]")
            };
            let _ = session.append("assistant", &note);
            return Err(AgentError::Cancelled);
        }
        on_event(AgentEvent::TurnStart { turn });
        let span = telemetry.record_span("agent.turn");
        sanitize_messages_for_provider(&config.provider, &mut messages);

        // pi's threshold rule: compact before the request when the last prompt already sits inside
        // the reserve. Capped per prompt so a still-too-large summary cannot loop forever.
        if threshold_compactions < 2
            && crate::compact::should_compact(
                last_context_tokens,
                config.context_window,
                config.reserve_tokens,
            )
            && let Some(rebuilt) = compact_in_loop(
                bridge,
                session,
                config,
                cancel,
                "threshold",
                last_context_tokens,
                active_logger.as_ref(),
                &req_counter,
                turn + 1,
                on_event,
            )
        {
            messages = rebuilt;
            last_context_tokens = 0;
            threshold_compactions += 1;
            compaction_just_ran = true;
            sanitize_messages_for_provider(&config.provider, &mut messages);
        }

        let mut attempt = 0usize;
        let reply = loop {
            if is_cancelled(cancel) {
                telemetry.finish_span(span);
                let note = if last_partial_text.trim().is_empty() {
                    "[Interrupted by user]".to_string()
                } else {
                    format!("{last_partial_text}\n\n[Interrupted by user]")
                };
                let _ = session.append("assistant", &note);
                return Err(AgentError::Cancelled);
            }
            let used_reqs = req_counter.load(Ordering::Relaxed);
            let used_uncached = uncached_counter.load(Ordering::Relaxed);
            let budget_msg = if config.max_prompt_requests > 0
                && used_reqs >= config.max_prompt_requests
            {
                Some(format!(
                    "Prompt request budget reached ({used_reqs}/{} outbound requests). Stopping cleanly.",
                    config.max_prompt_requests
                ))
            } else if config.max_prompt_uncached_tokens > 0
                && used_uncached >= config.max_prompt_uncached_tokens
            {
                Some(format!(
                    "Prompt uncached token budget reached ({used_uncached}/{} tokens). Stopping cleanly.",
                    config.max_prompt_uncached_tokens
                ))
            } else {
                None
            };
            if let Some(msg) = budget_msg {
                telemetry.finish_span(span);
                on_event(AgentEvent::Status { text: msg.clone() });
                if let Some(logger) = &active_logger {
                    let mut anoms = std::mem::take(&mut pending_anomalies);
                    anoms.push("BUDGET_STOP".to_string());
                    let history_hashes: Vec<String> = messages
                        .iter()
                        .map(|m| fnv1a_hex(serde_json::to_string(m).unwrap_or_default().as_bytes()))
                        .collect();
                    logger.record_request(UsageEventInput {
                        turn_idx: turn + 1,
                        source: config
                            .request_source
                            .clone()
                            .unwrap_or_else(|| "main".to_string()),
                        provider: config.provider.clone(),
                        model: config.model.clone(),
                        http_status: 0,
                        stop_reason: "budget_limit".to_string(),
                        wall_ms: 0,
                        system_text: system_text_for_hash.clone(),
                        tools_text: tools_text_for_hash.clone(),
                        history_entry_hashes: history_hashes,
                        extra_anomalies: anoms,
                        ..Default::default()
                    });
                }
                let _ = session.append_with_usage(
                    "assistant",
                    &msg,
                    entry_usage(&cumulative_usage),
                );
                on_event(AgentEvent::TurnEnd {
                    stop_reason: "budget_limit".to_string(),
                });
                hooks.run_stop();
                return Ok(AssistantMessage {
                    provider: config.provider.clone(),
                    model: config.model.clone(),
                    content: msg,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    stop_reason: "budget_limit".to_string(),
                    usage: cumulative_usage,
                });
            }

            req_counter.fetch_add(1, Ordering::Relaxed);
            let req_started = std::time::Instant::now();
            let req_source = if attempt > 0 {
                "retry".to_string()
            } else if next_is_verification_nudge {
                next_is_verification_nudge = false;
                "verification_nudge".to_string()
            } else {
                config
                    .request_source
                    .clone()
                    .unwrap_or_else(|| "main".to_string())
            };
            let history_hashes: Vec<String> = if active_logger.is_some() {
                messages
                    .iter()
                    .map(|m| fnv1a_hex(serde_json::to_string(m).unwrap_or_default().as_bytes()))
                    .collect()
            } else {
                Vec::new()
            };
            let stream_result = bridge.stream_complete(
                CompletionRequest {
                    provider: config.provider.clone(),
                    model: config.model.clone(),
                    // Keep history strictly append-only on the hot request path so the provider
                    // KV cache prefix stays warm; append-time compression + reserve compaction
                    // bound context without mutating already-sent messages.
                    messages: messages.clone(),
                    system_prompt: config.system_prompt.clone(),
                    tools: tools.clone(),
                    thinking_level: config.thinking_level.clone(),
                },
                &mut |ev| match ev.kind.as_str() {
                    "thinking_delta" => on_event(AgentEvent::ThinkingDelta { delta: ev.delta }),
                    "text_delta" => {
                        last_partial_text.push_str(&ev.delta);
                        on_event(AgentEvent::TextDelta { delta: ev.delta });
                    }
                    _ => {}
                },
            );
            let req_wall_ms = req_started.elapsed().as_millis() as u64;
            match &stream_result {
                Ok(r) => {
                    uncached_counter.fetch_add(r.usage.input_tokens, Ordering::Relaxed);
                    if let Some(logger) = &active_logger {
                        logger.record_request(UsageEventInput {
                            turn_idx: turn + 1,
                            source: req_source,
                            provider: config.provider.clone(),
                            model: config.model.clone(),
                            http_status: 200,
                            stop_reason: r.stop_reason.clone(),
                            wall_ms: req_wall_ms,
                            in_uncached: r.usage.input_tokens,
                            cache_read: r.usage.cache_read_tokens,
                            cache_write: r.usage.cache_write_tokens,
                            out: r.usage.output_tokens,
                            reasoning_tokens: r.usage.reasoning_tokens,
                            cost_usd: r.usage.cost_usd,
                            system_text: system_text_for_hash.clone(),
                            tools_text: tools_text_for_hash.clone(),
                            history_entry_hashes: history_hashes,
                            compaction_occurred: compaction_just_ran,
                            extra_anomalies: std::mem::take(&mut pending_anomalies),
                            ..Default::default()
                        });
                        compaction_just_ran = false;
                    }
                }
                Err(err) => {
                    if let Some(logger) = &active_logger {
                        let status = extract_http_status(&err.to_string()).unwrap_or(500);
                        logger.record_request(UsageEventInput {
                            turn_idx: turn + 1,
                            source: req_source,
                            provider: config.provider.clone(),
                            model: config.model.clone(),
                            http_status: status,
                            stop_reason: "error".to_string(),
                            wall_ms: req_wall_ms,
                            system_text: system_text_for_hash.clone(),
                            tools_text: tools_text_for_hash.clone(),
                            history_entry_hashes: history_hashes,
                            compaction_occurred: compaction_just_ran,
                            extra_anomalies: std::mem::take(&mut pending_anomalies),
                            ..Default::default()
                        });
                        compaction_just_ran = false;
                    }
                }
            }
            match stream_result {
                // A successful reply can still be a context overflow: silent overflow (usage past
                // the window) or a length stop with no output (the input filled the window). This
                // must run *before* the empty-response guard, since that reply has no content.
                Ok(r) if reply_overflow(&r, config).is_some() => {
                    let kind = reply_overflow(&r, config).unwrap_or("overflow");
                    if overflow_recovery_attempted {
                        telemetry.finish_span(span);
                        let message = if kind == "length" {
                            "Truncated response recovery failed after one compact-and-retry attempt. Try reducing context or switching to a larger-context model.".to_string()
                        } else {
                            OVERFLOW_RECOVERY_FAILED.to_string()
                        };
                        let _ = session.append("assistant", &message);
                        return Err(AgentError::Bridge(BridgeError::Remote {
                            kind: "ContextOverflow".to_string(),
                            message,
                        }));
                    }
                    overflow_recovery_attempted = true;
                    last_partial_text.clear();
                    match compact_in_loop(
                        bridge,
                        session,
                        config,
                        cancel,
                        "overflow",
                        last_context_tokens,
                        active_logger.as_ref(),
                        &req_counter,
                        turn + 1,
                        on_event,
                    ) {
                        Some(rebuilt) => {
                            messages = rebuilt;
                            last_context_tokens = 0;
                            compaction_just_ran = true;
                            continue;
                        }
                        None => {
                            telemetry.finish_span(span);
                            return Err(AgentError::Bridge(BridgeError::Remote {
                                kind: "ContextOverflow".to_string(),
                                message: OVERFLOW_RECOVERY_FAILED.to_string(),
                            }));
                        }
                    }
                }
                Ok(r)
                    if r.content.trim().is_empty()
                        && r.tool_calls.is_empty()
                        && attempt < config.max_retries
                        && !is_cancelled(cancel) =>
                {
                    attempt += 1;
                    let delay_ms = retry_delay_ms(config.base_delay_ms, config.max_delay_ms, attempt);
                    on_event(AgentEvent::Retry {
                        attempt,
                        max_attempts: config.max_retries,
                        delay_ms,
                    });
                    // A retried attempt must not replay the partial stream it replaces.
                    last_partial_text.clear();
                    if sleep_cancellable(cancel, delay_ms) {
                        telemetry.finish_span(span);
                        let _ = session.append("assistant", "[Interrupted by user]");
                        return Err(AgentError::Cancelled);
                    }
                }
                Ok(r) if r.content.trim().is_empty() && r.tool_calls.is_empty() => {
                    telemetry.finish_span(span);
                    return Err(AgentError::Bridge(BridgeError::Remote {
                        kind: "EmptyResponse".to_string(),
                        message: "Provider returned an empty response (0 text, 0 tool calls). Resend or switch model.".to_string(),
                    }));
                }
                Ok(r) => break r,
                Err(BridgeError::Cancelled) => {
                    telemetry.finish_span(span);
                    let note = if last_partial_text.trim().is_empty() {
                        "[Interrupted by user]".to_string()
                    } else {
                        format!("{last_partial_text}\n\n[Interrupted by user]")
                    };
                    let _ = session.append("assistant", &note);
                    return Err(AgentError::Cancelled);
                }
                Err(err)
                    if attempt < config.max_retries
                        && is_transient_error(&err)
                        && !is_cancelled(cancel) =>
                {
                    attempt += 1;
                    // A provider `Retry-After` wins over the exponential schedule.
                    let delay_ms = parse_retry_after_secs(&err.to_string())
                        .map(|secs| secs.saturating_mul(1000))
                        .unwrap_or_else(|| {
                            retry_delay_ms(config.base_delay_ms, config.max_delay_ms, attempt)
                        });
                    on_event(AgentEvent::Retry {
                        attempt,
                        max_attempts: config.max_retries,
                        delay_ms,
                    });
                    // The failed attempt is dropped from the projection, as pi durably omits it.
                    last_partial_text.clear();
                    if sleep_cancellable(cancel, delay_ms) {
                        telemetry.finish_span(span);
                        let _ = session.append("assistant", "[Interrupted by user]");
                        return Err(AgentError::Cancelled);
                    }
                }
                // Overflow is never retried as-is: resending the same prompt cannot fit. Compact
                // once and retry the turn; a second overflow on the same prompt hard-fails.
                Err(err)
                    if !overflow_recovery_attempted
                        && crate::overflow::is_context_overflow_text(
                            &err.to_string(),
                            config.context_window,
                        ) =>
                {
                    overflow_recovery_attempted = true;
                    last_partial_text.clear();
                    let recovered = compact_in_loop(
                        bridge,
                        session,
                        config,
                        cancel,
                        "overflow",
                        last_context_tokens,
                        active_logger.as_ref(),
                        &req_counter,
                        turn + 1,
                        on_event,
                    );
                    match recovered {
                        Some(rebuilt) => {
                            messages = rebuilt;
                            last_context_tokens = 0;
                            compaction_just_ran = true;
                            continue;
                        }
                        None => {
                            telemetry.finish_span(span);
                            return Err(AgentError::Bridge(err));
                        }
                    }
                }
                Err(err)
                    if crate::overflow::is_context_overflow_text(
                        &err.to_string(),
                        config.context_window,
                    ) =>
                {
                    telemetry.finish_span(span);
                    let _ = session.append("assistant", OVERFLOW_RECOVERY_FAILED);
                    return Err(AgentError::Bridge(BridgeError::Remote {
                        kind: "ContextOverflow".to_string(),
                        message: format!("{OVERFLOW_RECOVERY_FAILED} ({err})"),
                    }));
                }
                Err(err) => {
                    telemetry.finish_span(span);
                    let note = if last_partial_text.trim().is_empty() {
                        format!("[Turn interrupted: {err}]")
                    } else {
                        format!("{last_partial_text}\n\n[Turn interrupted: {err}]")
                    };
                    let _ = session.append("assistant", &note);
                    return Err(AgentError::Bridge(err));
                }
            }
        };
        telemetry.finish_span(span);

        // Track the prompt size of this turn for the threshold rule and overflow detection.
        if reply.usage.input_tokens > 0 {
            last_context_tokens = reply
                .usage
                .input_tokens
                .saturating_add(reply.usage.cache_read_tokens);
        }

        cumulative_usage.input_tokens = cumulative_usage
            .input_tokens
            .saturating_add(reply.usage.input_tokens);
        cumulative_usage.output_tokens = cumulative_usage
            .output_tokens
            .saturating_add(reply.usage.output_tokens);
        cumulative_usage.cache_read_tokens = cumulative_usage
            .cache_read_tokens
            .saturating_add(reply.usage.cache_read_tokens);
        cumulative_usage.cache_write_tokens = cumulative_usage
            .cache_write_tokens
            .saturating_add(reply.usage.cache_write_tokens);
        cumulative_usage.reasoning_tokens = cumulative_usage
            .reasoning_tokens
            .saturating_add(reply.usage.reasoning_tokens);
        cumulative_usage.cost_usd += reply.usage.cost_usd;
        if reply.usage.input_tokens > 0 {
            on_event(AgentEvent::TurnUsage {
                input_tokens: reply.usage.input_tokens,
                cache_read_tokens: reply.usage.cache_read_tokens,
            });
        }

        if !reply.content.trim().is_empty() {
            last_partial_text = reply.content.clone();
        }

        if reply.tool_calls.is_empty() {
            // VerificationGate: an edit followed by no command is not "done". One nudge per prompt,
            // then the gate gives up so a forgetful model cannot loop forever here.
            if gate.should_nudge() {
                session.append_with_usage("assistant", &reply.content, entry_usage(&reply.usage))?;
                messages.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: reply.content.clone(),
                    reasoning_content: reply.reasoning_content.clone(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
                messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: crate::verification::NUDGE_MESSAGE.to_string(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
                on_event(AgentEvent::Status {
                    text: "Verification gate: edits are unverified, asking for evidence…".to_string(),
                });
                next_is_verification_nudge = true;
                continue;
            }
            let mut final_reply = reply;
            // Cumulative, not this turn: intermediate tool-calling turns are recorded as
            // `tool_call` entries, so the closing assistant message is the one place that can
            // state what the whole prompt actually cost.
            let session_usage = entry_usage(&cumulative_usage);
            final_reply.usage = cumulative_usage;
            session.append_with_usage("assistant", &final_reply.content, session_usage)?;
            on_event(AgentEvent::TurnEnd {
                stop_reason: final_reply.stop_reason.clone(),
            });
            hooks.run_stop();
            return Ok(final_reply);
        }

        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: reply.content.clone(),
            reasoning_content: reply.reasoning_content.clone(),
            tool_calls: reply.tool_calls.clone(),
            tool_call_id: None,
            name: None,
        });

        // Pi pattern: if the model hit max output tokens ("length"/"max_tokens"), its tool
        // arguments may be truncated — fail them safely instead of executing broken edits/scripts.
        if matches!(reply.stop_reason.as_str(), "length" | "max_tokens") {
            for tc in &reply.tool_calls {
                let err_msg = "Tool error: response hit max output tokens (truncated tool arguments); re-issue in smaller chunks.".to_string();
                let _ = session.append_tool_result(&tc.id, &tc.name, &err_msg);
                on_event(AgentEvent::ToolCallEnd {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    is_error: true,
                    output: err_msg.clone(),
                    duration_ms: 0,
                });
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: err_msg,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(tc.id.clone()),
                    name: Some(tc.name.clone()),
                });
            }
            continue;
        }

        // Fast path: execute pure read-only batches in parallel via std::thread::scope
        // (preserves exact tool_call_id ordering, policy checks, and PreToolUse/PostToolUse hooks).
        let is_parallel_readonly_batch = reply.tool_calls.len() >= 2
            && reply.tool_calls.iter().all(|tc| {
                matches!(
                    tc.name.as_str(),
                    "read" | "grep" | "find" | "ls" | "load_skill"
                )
            });

        if is_parallel_readonly_batch {
            let mut prepared: Vec<(&ToolCall, String, Option<String>)> =
                Vec::with_capacity(reply.tool_calls.len());
            for tc in &reply.tool_calls {
                if is_cancelled(cancel) {
                    let note = if last_partial_text.trim().is_empty() {
                        "[Interrupted by user]".to_string()
                    } else {
                        format!("{last_partial_text}\n\n[Interrupted by user]")
                    };
                    let _ = session.append("assistant", &note);
                    return Err(AgentError::Cancelled);
                }
                on_event(AgentEvent::ToolCallStart {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    args_json: tc.arguments.to_string(),
                });
                let args_json_str = tc.arguments.to_string();
                let hook_res = bridge
                    .invoke_hook(
                        "before_tool_call",
                        serde_json::json!({ "tool": tc.name, "arguments": tc.arguments }),
                    )
                    .unwrap_or(Value::Null);
                let mut blocked = if repeat_guard.should_hard_block(&tc.name, &args_json_str) {
                    if !pending_anomalies.iter().any(|a| a == "REPEAT_TOOL_CALL") {
                        pending_anomalies.push("REPEAT_TOOL_CALL".to_string());
                    }
                    Some(REPEAT_CALL_BLOCK_ERROR.to_string())
                } else if hook_res.get("blocked").and_then(Value::as_bool) == Some(true)
                {
                    Some(
                        hook_res
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("Blocked by extension hook.")
                            .to_string(),
                    )
                } else {
                    hooks.run_pre_tool(&tc.name, &args_json_str).err()
                };
                if blocked.is_none() {
                    let target_path = tc.arguments.get("path").and_then(Value::as_str);
                    match bridge.evaluate_tool_call(&tc.name, None, target_path) {
                        Ok(dec) if dec.action == "deny" => {
                            blocked = Some(format!("Policy denied: {}", dec.reason));
                        }
                        Ok(dec) if dec.action == "ask" => {
                            let choice = on_approval(ApprovalRequest {
                                tool_name: tc.name.clone(),
                                command: None,
                                target_path: target_path.map(ToString::to_string),
                                reason: dec.reason,
                            });
                            match choice {
                                ApprovalChoice::Deny => {
                                    blocked = Some("Tool call denied by user.".to_string());
                                }
                                ApprovalChoice::AllowSession => {
                                    let _ = bridge.grant_rule(&tc.name, None, target_path);
                                }
                                ApprovalChoice::AllowYolo => {
                                    let _ = bridge.set_yolo(true);
                                }
                                ApprovalChoice::AllowOnce => {}
                            }
                        }
                        Err(err) => {
                            blocked = Some(format!("Policy error: {err}"));
                        }
                        Ok(_) => {}
                    }
                }
                prepared.push((tc, args_json_str, blocked));
            }

            let results: Vec<(String, bool, u64)> = std::thread::scope(|s| {
                let handles: Vec<_> = prepared
                    .iter()
                    .map(|(tc, _args_str, blocked)| {
                        s.spawn(move || {
                            if let Some(reason) = blocked {
                                return (reason.clone(), true, 0);
                            }
                            let started = Instant::now();
                            let (out, is_error) =
                                match execute_builtin_tool_approved_cancellable(&tc.name, &tc.arguments, cancel) {
                                    Ok(out) => (out, false),
                                    Err(err) => (format!("Tool error: {err}"), true),
                                };
                            (out, is_error, started.elapsed().as_millis() as u64)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            ("Tool error: worker panicked".to_string(), true, 0)
                        })
                    })
                    .collect()
            });

            for ((tc, args_json_str, _), (mut output, is_error, duration_ms)) in
                prepared.into_iter().zip(results)
            {
                if !is_error
                    && let Some(post_note) = hooks.run_post_tool(&tc.name, &args_json_str)
                {
                    if !output.is_empty() {
                        output.push('\n');
                    }
                    output.push_str("[PostToolUse hook]\n");
                    output.push_str(&post_note);
                }
                // Observe before compression: the gate needs the raw `exit_code=N` line.
                gate.observe_tool_result(&tc.name, is_error, &output);
                let mut capped_output = match &config.output_store {
                    Some(arc) => {
                        if let Ok(mut guard) = arc.lock() {
                            compress_tool_output(&tc.name, &output, &mut guard)
                        } else {
                            cap_tool_output(&output)
                        }
                    }
                    None => {
                        let mut local = OutputStore::new();
                        compress_tool_output(&tc.name, &output, &mut local)
                    }
                };
                if output != REPEAT_CALL_BLOCK_ERROR
                    && let Some(note) = repeat_guard.notice(&tc.name, &args_json_str, &output)
                {
                    if !pending_anomalies.iter().any(|a| a == "REPEAT_TOOL_CALL") {
                        pending_anomalies.push("REPEAT_TOOL_CALL".to_string());
                    }
                    capped_output.push('\n');
                    capped_output.push_str(note);
                }
                let _ = session.append_tool_result(&tc.id, &tc.name, &capped_output);
                on_event(AgentEvent::ToolCallEnd {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    is_error,
                    output,
                    duration_ms,
                });
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: capped_output,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(tc.id.clone()),
                    name: Some(tc.name.clone()),
                });
            }
        } else {
        for (call_idx, tc) in reply.tool_calls.iter().enumerate() {
            if is_cancelled(cancel) {
                let note = if last_partial_text.trim().is_empty() {
                    "[Interrupted by user]".to_string()
                } else {
                    format!("{last_partial_text}\n\n[Interrupted by user]")
                };
                let _ = session.append("assistant", &note);
                return Err(AgentError::Cancelled);
            }
            on_event(AgentEvent::ToolCallStart {
                id: tc.id.clone(),
                name: tc.name.clone(),
                args_json: tc.arguments.to_string(),
            });
            let args_json_str = tc.arguments.to_string();
            let hook_res = bridge
                .invoke_hook(
                    "before_tool_call",
                    serde_json::json!({ "tool": tc.name, "arguments": tc.arguments }),
                )
                .unwrap_or(Value::Null);
            let blocked_reason = if repeat_guard.should_hard_block(&tc.name, &args_json_str) {
                if !pending_anomalies.iter().any(|a| a == "REPEAT_TOOL_CALL") {
                    pending_anomalies.push("REPEAT_TOOL_CALL".to_string());
                }
                Some(REPEAT_CALL_BLOCK_ERROR.to_string())
            } else if hook_res.get("blocked").and_then(Value::as_bool) == Some(true) {
                Some(
                    hook_res
                        .get("reason")
                        .and_then(Value::as_str)
                        .unwrap_or("Blocked by extension hook.")
                        .to_string(),
                )
            } else {
                hooks.run_pre_tool(&tc.name, &args_json_str).err()
            };
            let mut codemode_used_read = false;
            let mut codemode_used_exec = false;
            let mut codemode_used_retrieve = false;
            let tool_started = Instant::now();
            let (mut output, is_error) = if let Some(reason) = blocked_reason {
                (reason, true)
            } else if tc.name == "codemode" {
                let script = tc
                    .arguments
                    .get("script")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let timeout_ms = tc
                    .arguments
                    .get("timeout_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(60_000);
                if script.trim().is_empty() {
                    ("Tool error: codemode requires non-empty `script`".to_string(), true)
                } else {
                    on_event(AgentEvent::Status {
                        text: "Running codemode script...".to_string(),
                    });
                    match run_codemode_script(script, timeout_ms, |sub_tool, sub_args| {
                        if let Some(allow) = &config.allowed_tools
                            && !allow.iter().any(|a| a == sub_tool)
                        {
                            return Err(format!(
                                "[sub_tool={sub_tool}] Policy denied: tool '{sub_tool}' is not allowed in active mode ({}).",
                                config.mode_name.as_deref().unwrap_or("restricted")
                            ));
                        }
                        match sub_tool {
                            "read" => codemode_used_read = true,
                            "retrieve_output" => codemode_used_retrieve = true,
                            "bash" | "powershell" | "web_search" | "fetch_content" => {
                                codemode_used_exec = true
                            }
                            s if s.starts_with("mcp__") => codemode_used_exec = true,
                            _ => {}
                        }
                        let sub_args_str = sub_args.to_string();
                        hooks
                            .run_pre_tool(sub_tool, &sub_args_str)
                            .map_err(|e| format!("[sub_tool={sub_tool}] {e}"))?;
                        if sub_tool == "retrieve_output" {
                            let id = sub_args.get("id").and_then(Value::as_str).unwrap_or("");
                            let query = sub_args.get("query").and_then(Value::as_str);
                            let offset = sub_args
                                .get("offset")
                                .and_then(Value::as_u64)
                                .map(|n| n as usize);
                            let limit = sub_args
                                .get("limit")
                                .and_then(Value::as_u64)
                                .map(|n| n as usize);
                            return Ok(match &config.output_store {
                                Some(arc) => arc
                                    .lock()
                                    .map(|mut g| g.retrieve(id, query, offset, limit))
                                    .unwrap_or_else(|_| "Output store lock error.".to_string()),
                                None => format!("Output ref '{id}' unavailable."),
                            });
                        }
                        if sub_tool == "todo" {
                            return execute_todo_tool(todos, &sub_args)
                                .map_err(|e| format!("[sub_tool={sub_tool}] {e}"));
                        }
                        if sub_tool == "web_search" {
                            let queries = extract_web_queries(&sub_args);
                            let num = sub_args
                                .get("numResults")
                                .and_then(Value::as_u64)
                                .unwrap_or(5) as usize;
                            return bridge
                                .web_search(&queries, num)
                                .map_err(|e| format!("[sub_tool=web_search] {e}"));
                        }
                        if sub_tool == "fetch_content" {
                            let url = sub_args.get("url").and_then(Value::as_str).unwrap_or("");
                            let mode = sub_args
                                .get("mode")
                                .and_then(Value::as_str)
                                .unwrap_or("readable");
                            return bridge
                                .fetch_content(url, mode)
                                .map_err(|e| format!("[sub_tool=fetch_content] {e}"));
                        }
                        if sub_tool.starts_with("mcp__")
                            && let Some(m) = mcp.as_deref_mut()
                        {
                            return m
                                .call_namespaced_tool(sub_tool, sub_args)
                                .map_err(|e| format!("[sub_tool={sub_tool}] {e}"));
                        }
                        execute_builtin_tool(bridge, sub_tool, &sub_args)
                            .map_err(|e| format!("[sub_tool={sub_tool}] {e}"))
                    }) {
                        Ok(out) => (out, false),
                        Err(err) => (err, true),
                    }
                }
            } else if tc.name == "spawn_agent" {
                let task = tc
                    .arguments
                    .get("task")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let req_mode = tc
                    .arguments
                    .get("mode")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let persona = req_mode.and_then(|m| {
                    config
                        .subagent_personas
                        .iter()
                        .find(|p| p.id.eq_ignore_ascii_case(m))
                });
                if task.is_empty() {
                    ("Tool error: spawn_agent requires non-empty `task`".to_string(), true)
                } else if let Some(m) = req_mode
                    && persona.is_none()
                {
                    let avail: Vec<&str> = config
                        .subagent_personas
                        .iter()
                        .map(|p| p.id.as_str())
                        .collect();
                    (
                        format!(
                            "Tool error: unknown subagent mode `{m}`. Available: {}",
                            if avail.is_empty() {
                                "(none)".to_string()
                            } else {
                                avail.join(", ")
                            }
                        ),
                        true,
                    )
                } else {
                    on_event(AgentEvent::Status {
                        text: format!("Subagent researching: {}...", task.chars().take(48).collect::<String>()),
                    });
                    let mut child_session = SessionStore::in_memory();
                    let mut child_todos = TodoStore::new();
                    let (child_provider, child_model) = match persona
                        .and_then(|p| p.model.as_deref())
                        .and_then(|spec| spec.split_once('/'))
                    {
                        Some((p, m)) => (p.trim().to_string(), m.trim().to_string()),
                        None => (
                            config.provider.clone(),
                            persona
                                .and_then(|p| p.model.clone())
                                .unwrap_or_else(|| config.model.clone()),
                        ),
                    };
                    let child_cfg = AgentConfig {
                        provider: child_provider,
                        model: child_model,
                        system_prompt: Some(
                            persona
                                .map(|p| p.system_prompt.clone())
                                .unwrap_or_else(|| {
                                    "You are an isolated read-only research subagent. Use read, grep, find, and ls to investigate the task thoroughly, then return a concise, concrete answer with exact file paths and line numbers.".to_string()
                                }),
                        ),
                        thinking_level: persona
                            .and_then(|p| p.thinking.clone())
                            .unwrap_or_else(|| config.thinking_level.clone()),
                        max_turns: persona.and_then(|p| p.max_turns).unwrap_or(12),
                        max_retries: config.max_retries,
                        base_delay_ms: config.base_delay_ms,
                        max_delay_ms: config.max_delay_ms,
                        allowed_tools: persona
                            .and_then(|p| p.allowed_tools.clone())
                            .or_else(|| {
                                Some(vec![
                                    "read".to_string(),
                                    "grep".to_string(),
                                    "find".to_string(),
                                    "ls".to_string(),
                                ])
                            }),
                        mode_name: Some(
                            persona
                                .map(|p| p.id.clone())
                                .unwrap_or_else(|| "ask".to_string()),
                        ),
                        codemode: "off".to_string(),
                        steering_queue: None,
                        output_store: config.output_store.clone(),
                        context_window: config.context_window,
                        reserve_tokens: config.reserve_tokens,
                        verify_edits: persona
                            .and_then(|p| p.verify_edits)
                            .unwrap_or(config.verify_edits),
                        max_prompt_requests: config.max_prompt_requests,
                        max_prompt_uncached_tokens: config.max_prompt_uncached_tokens,
                        usage_logger: active_logger.clone(),
                        request_source: Some("subagent".to_string()),
                        prompt_request_counter: Some(Arc::clone(&req_counter)),
                        prompt_uncached_counter: Some(Arc::clone(&uncached_counter)),
                        subagent_personas: Vec::new(),
                        ..AgentConfig::default()
                    };
                    let mut noop_ev = |_: AgentEvent| {};
                    let mut deny_all = |_: ApprovalRequest| ApprovalChoice::Deny;
                    let mut empty_q = |_: Value| String::new();
                    match run_turn_loop_inner(
                        bridge,
                        &mut child_session,
                        telemetry,
                        &mut child_todos,
                        None,
                        cancel,
                        &child_cfg,
                        task,
                        &mut noop_ev,
                        &mut deny_all,
                        &mut empty_q,
                    ) {
                        Ok(child_reply) => (child_reply.content, false),
                        Err(err) => (format!("Subagent error: {err}"), true),
                    }
                }
            } else if tc.name == "web_search" {
                let queries = extract_web_queries(&tc.arguments);
                let num = tc
                    .arguments
                    .get("numResults")
                    .and_then(Value::as_u64)
                    .unwrap_or(5) as usize;
                match bridge.web_search(&queries, num) {
                    Ok(out) => (out, false),
                    Err(err) => (format!("Tool error: {err}"), true),
                }
            } else if tc.name == "fetch_content" {
                let url = tc.arguments.get("url").and_then(Value::as_str).unwrap_or("");
                let mode = tc
                    .arguments
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("readable");
                match bridge.fetch_content(url, mode) {
                    Ok(out) => (out, false),
                    Err(err) => (format!("Tool error: {err}"), true),
                }
            } else if tc.name == "retrieve_output" {
                let id = tc.arguments.get("id").and_then(Value::as_str).unwrap_or("");
                let query = tc.arguments.get("query").and_then(Value::as_str);
                let offset = tc
                    .arguments
                    .get("offset")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                let limit = tc
                    .arguments
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                let result = match &config.output_store {
                    Some(arc) => {
                        if let Ok(mut guard) = arc.lock() {
                            guard.retrieve(id, query, offset, limit)
                        } else {
                            "Output store lock error.".to_string()
                        }
                    }
                    None => format!(
                        "Output ref '{id}' is not in the current session cache. Re-run the source tool to inspect it."
                    ),
                };
                (result, false)
            } else if tc.name == "todo" {
                match execute_todo_tool(todos, &tc.arguments) {
                    Ok(out) => (out, false),
                    Err(err) => (format!("Tool error: {err}"), true),
                }
            } else if tc.name == "ask_user_question" {
                (on_ask_user(tc.arguments.clone()), false)
            } else if ext_tool_names.iter().any(|n| n == &tc.name) {
                let cmd = tc
                    .arguments
                    .get("command")
                    .and_then(Value::as_str);
                let path = tc
                    .arguments
                    .get("path")
                    .and_then(Value::as_str);
                match bridge.evaluate_tool_call(&tc.name, cmd, path) {
                    Ok(dec) if dec.action == "deny" => (format!("Policy denied: {}", dec.reason), true),
                    Ok(dec) if dec.action == "ask" => {
                        let choice = on_approval(ApprovalRequest {
                            tool_name: tc.name.clone(),
                            command: cmd.map(ToString::to_string),
                            target_path: path.map(ToString::to_string),
                            reason: dec.reason,
                        });
                        match choice {
                            ApprovalChoice::Deny => ("Tool call denied by user.".to_string(), true),
                            ApprovalChoice::AllowSession => {
                                let _ = bridge.grant_rule(&tc.name, cmd, path);
                                match bridge.execute_extension_tool(&tc.name, tc.arguments.clone()) {
                                    Ok(val) => (serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()), false),
                                    Err(err) => (format!("Extension tool error: {err}"), true),
                                }
                            }
                            ApprovalChoice::AllowYolo => {
                                let _ = bridge.set_yolo(true);
                                match bridge.execute_extension_tool(&tc.name, tc.arguments.clone()) {
                                    Ok(val) => (serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()), false),
                                    Err(err) => (format!("Extension tool error: {err}"), true),
                                }
                            }
                            ApprovalChoice::AllowOnce => {
                                match bridge.execute_extension_tool(&tc.name, tc.arguments.clone()) {
                                    Ok(val) => (serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()), false),
                                    Err(err) => (format!("Extension tool error: {err}"), true),
                                }
                            }
                        }
                    }
                    Ok(_) => match bridge.execute_extension_tool(&tc.name, tc.arguments.clone()) {
                        Ok(val) => (serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()), false),
                        Err(err) => (format!("Extension tool error: {err}"), true),
                    },
                    Err(err) => (format!("Policy error: {err}"), true),
                }
            } else if tc.name.starts_with("mcp__") {
                match bridge.evaluate_tool_call(&tc.name, None, None) {
                    Ok(dec) if dec.action == "deny" => (format!("Policy denied: {}", dec.reason), true),
                    Ok(dec) if dec.action == "ask" => {
                        let choice = on_approval(ApprovalRequest {
                            tool_name: tc.name.clone(),
                            command: None,
                            target_path: None,
                            reason: dec.reason,
                        });
                        match choice {
                            ApprovalChoice::Deny => ("Tool call denied by user.".to_string(), true),
                            ApprovalChoice::AllowSession => {
                                let _ = bridge.grant_rule(&tc.name, None, None);
                                match mcp.as_deref_mut() {
                                    Some(mgr) => match mgr.call_namespaced_tool(&tc.name, tc.arguments.clone()) {
                                        Ok(out) => (out, false),
                                        Err(err) => (format!("MCP tool error: {err}"), true),
                                    },
                                    None => ("MCP manager unavailable.".to_string(), true),
                                }
                            }
                            ApprovalChoice::AllowYolo => {
                                let _ = bridge.set_yolo(true);
                                match mcp.as_deref_mut() {
                                    Some(mgr) => match mgr.call_namespaced_tool(&tc.name, tc.arguments.clone()) {
                                        Ok(out) => (out, false),
                                        Err(err) => (format!("MCP tool error: {err}"), true),
                                    },
                                    None => ("MCP manager unavailable.".to_string(), true),
                                }
                            }
                            ApprovalChoice::AllowOnce => match mcp.as_deref_mut() {
                                Some(mgr) => match mgr.call_namespaced_tool(&tc.name, tc.arguments.clone()) {
                                    Ok(out) => (out, false),
                                    Err(err) => (format!("MCP tool error: {err}"), true),
                                },
                                None => ("MCP manager unavailable.".to_string(), true),
                            },
                        }
                    }
                    Ok(_) => match mcp.as_deref_mut() {
                        Some(mgr) => match mgr.call_namespaced_tool(&tc.name, tc.arguments.clone()) {
                            Ok(out) => (out, false),
                            Err(err) => (format!("MCP tool error: {err}"), true),
                        },
                        None => ("MCP manager unavailable.".to_string(), true),
                    },
                    Err(err) => (format!("Policy error: {err}"), true),
                }
            } else {
                match execute_builtin_tool(bridge, &tc.name, &tc.arguments) {
                    Ok(out) => (out, false),
                    Err(ToolError::PolicyAsk(reason)) => {
                        let cmd = tc
                            .arguments
                            .get("command")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let path = tc
                            .arguments
                            .get("path")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let choice = on_approval(ApprovalRequest {
                            tool_name: tc.name.clone(),
                            command: cmd.clone(),
                            target_path: path.clone(),
                            reason,
                        });
                        match choice {
                            ApprovalChoice::AllowOnce => {
                                match execute_builtin_tool_approved_cancellable(&tc.name, &tc.arguments, cancel) {
                                    Ok(out) => (out, false),
                                    Err(err) => (format!("Tool error: {err}"), true),
                                }
                            }
                            ApprovalChoice::AllowSession => {
                                let _ = bridge.grant_rule(
                                    &tc.name,
                                    cmd.as_deref(),
                                    path.as_deref(),
                                );
                                match execute_builtin_tool_approved_cancellable(&tc.name, &tc.arguments, cancel) {
                                    Ok(out) => (out, false),
                                    Err(err) => (format!("Tool error: {err}"), true),
                                }
                            }
                            ApprovalChoice::AllowYolo => {
                                let _ = bridge.set_yolo(true);
                                match execute_builtin_tool_approved_cancellable(&tc.name, &tc.arguments, cancel) {
                                    Ok(out) => (out, false),
                                    Err(err) => (format!("Tool error: {err}"), true),
                                }
                            }
                            ApprovalChoice::Deny => {
                                ("Tool call denied by user.".to_string(), true)
                            }
                        }
                    }
                    Err(err) => (format!("Tool error: {err}"), true),
                }
            };
            let preview: String = output.lines().take(8).collect::<Vec<_>>().join("\n");
            let _ = bridge.invoke_hook(
                "after_tool_call",
                serde_json::json!({
                    "tool": tc.name,
                    "is_error": is_error,
                    "output": preview,
                }),
            );
            // The turn's usage rides on its first tool call: a tool-calling turn has no
            // assistant message entry, so without this its tokens were never recorded.
            let _ = session.append_tool_call_with_usage(
                &tc.id,
                &tc.name,
                serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string()),
                (call_idx == 0).then(|| entry_usage(&reply.usage)),
            );
            if !is_error
                && let Some(post_note) = hooks.run_post_tool(&tc.name, &args_json_str)
            {
                if !output.is_empty() {
                    output.push('\n');
                }
                output.push_str("[PostToolUse hook]\n");
                output.push_str(&post_note);
            }
            let route_tool = if codemode_used_retrieve && !codemode_used_exec && !codemode_used_read {
                "retrieve_output"
            } else if codemode_used_read && !codemode_used_exec {
                "read"
            } else {
                tc.name.as_str()
            };
            gate.observe_tool_result(&tc.name, is_error, &output);
            let mut capped_output = match &config.output_store {
                Some(arc) => {
                    if let Ok(mut guard) = arc.lock() {
                        compress_tool_output(route_tool, &output, &mut guard)
                    } else {
                        cap_tool_output(&output)
                    }
                }
                None => {
                    let mut local = OutputStore::new();
                    compress_tool_output(route_tool, &output, &mut local)
                }
            };
            if output != REPEAT_CALL_BLOCK_ERROR
                && let Some(note) = repeat_guard.notice(&tc.name, &tc.arguments.to_string(), &output)
            {
                if !pending_anomalies.iter().any(|a| a == "REPEAT_TOOL_CALL") {
                    pending_anomalies.push("REPEAT_TOOL_CALL".to_string());
                }
                capped_output.push('\n');
                capped_output.push_str(note);
            }
            let _ = session.append_tool_result(&tc.id, &tc.name, &capped_output);
            on_event(AgentEvent::ToolCallEnd {
                id: tc.id.clone(),
                name: tc.name.clone(),
                is_error,
                output: output.clone(),
                duration_ms: tool_started.elapsed().as_millis() as u64,
            });
            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: capped_output,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: Some(tc.id.clone()),
                name: Some(tc.name.clone()),
            });
        }
        }

        // Drain steering messages ONLY after all tool_call_id results for this turn are recorded
        // (preserves OpenAI/Mistral/AGY message adjacency).
        if let Some(sq) = &config.steering_queue
            && let Ok(mut q) = sq.lock()
        {
            while let Some(steer_text) = q.pop_front() {
                if !steer_text.trim().is_empty() {
                    let _ = session.append("user", &steer_text);
                    messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: steer_text.clone(),
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        name: None,
                    });
                    on_event(AgentEvent::SteeringInjected { text: steer_text });
                }
            }
        }
    }

    // Soft turn limit: ask the model for one tool-less summary pass instead of failing with an error.
    sanitize_messages_for_provider(&config.provider, &mut messages);
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: format!(
            "Turn budget ({}) reached. Summarize what you completed, what remains, and the exact next step — do not call any tools.",
            config.max_turns
        ),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
    });
    if !is_cancelled(cancel) {
        req_counter.fetch_add(1, Ordering::Relaxed);
        let wrap_started = std::time::Instant::now();
        let wrap_res = bridge.stream_complete(
            CompletionRequest {
                provider: config.provider.clone(),
                model: config.model.clone(),
                messages,
                system_prompt: config.system_prompt.clone(),
                tools: Vec::new(),
                thinking_level: config.thinking_level.clone(),
            },
            &mut |ev| match ev.kind.as_str() {
                "thinking_delta" => on_event(AgentEvent::ThinkingDelta { delta: ev.delta }),
                "text_delta" => on_event(AgentEvent::TextDelta { delta: ev.delta }),
                _ => {}
            },
        );
        let wrap_wall_ms = wrap_started.elapsed().as_millis() as u64;
        if let Ok(mut wrap_reply) = wrap_res {
            cumulative_usage.input_tokens = cumulative_usage
                .input_tokens
                .saturating_add(wrap_reply.usage.input_tokens);
            cumulative_usage.output_tokens = cumulative_usage
                .output_tokens
                .saturating_add(wrap_reply.usage.output_tokens);
            cumulative_usage.cache_read_tokens = cumulative_usage
                .cache_read_tokens
                .saturating_add(wrap_reply.usage.cache_read_tokens);
            cumulative_usage.cache_write_tokens = cumulative_usage
                .cache_write_tokens
                .saturating_add(wrap_reply.usage.cache_write_tokens);
            cumulative_usage.reasoning_tokens = cumulative_usage
                .reasoning_tokens
                .saturating_add(wrap_reply.usage.reasoning_tokens);
            cumulative_usage.cost_usd += wrap_reply.usage.cost_usd;
            if let Some(logger) = &active_logger {
                logger.record_request(UsageEventInput {
                    turn_idx: config.max_turns + 1,
                    source: "wrap_reply".to_string(),
                    provider: config.provider.clone(),
                    model: config.model.clone(),
                    http_status: 200,
                    stop_reason: "max_turns".to_string(),
                    wall_ms: wrap_wall_ms,
                    in_uncached: wrap_reply.usage.input_tokens,
                    cache_read: wrap_reply.usage.cache_read_tokens,
                    cache_write: wrap_reply.usage.cache_write_tokens,
                    out: wrap_reply.usage.output_tokens,
                    reasoning_tokens: wrap_reply.usage.reasoning_tokens,
                    cost_usd: wrap_reply.usage.cost_usd,
                    system_text: system_text_for_hash.clone(),
                    tools_text: "[]".to_string(),
                    ..Default::default()
                });
            }
            wrap_reply.stop_reason = "max_turns".to_string();
            wrap_reply.usage = cumulative_usage;
            let _ = session.append_with_usage(
                "assistant",
                &wrap_reply.content,
                entry_usage(&wrap_reply.usage),
            );
            on_event(AgentEvent::TurnEnd {
                stop_reason: wrap_reply.stop_reason.clone(),
            });
            hooks.run_stop();
            return Ok(wrap_reply);
        } else if let Err(err) = wrap_res
            && let Some(logger) = &active_logger
        {
            logger.record_request(UsageEventInput {
                turn_idx: config.max_turns + 1,
                source: "wrap_reply".to_string(),
                provider: config.provider.clone(),
                model: config.model.clone(),
                http_status: extract_http_status(&err.to_string()).unwrap_or(500),
                stop_reason: "error".to_string(),
                wall_ms: wrap_wall_ms,
                system_text: system_text_for_hash.clone(),
                tools_text: "[]".to_string(),
                ..Default::default()
            });
        }
    }

    let note = if last_partial_text.trim().is_empty() {
        format!(
            "Reached turn budget ({}). Send `continue` to pick up from here.",
            config.max_turns
        )
    } else {
        format!(
            "{last_partial_text}\n\nReached turn budget ({}). Send `continue` to pick up from here.",
            config.max_turns
        )
    };
    let _ = session.append("assistant", &note);
    on_event(AgentEvent::TextDelta { delta: note.clone() });
    on_event(AgentEvent::TurnEnd {
        stop_reason: "max_turns".to_string(),
    });
    hooks.run_stop();
    Ok(lazybug_pybridge::AssistantMessage {
        provider: config.provider.clone(),
        model: config.model.clone(),
        content: note,
        reasoning_content: None,
        tool_calls: Vec::new(),
        stop_reason: "max_turns".to_string(),
        usage: lazybug_pybridge::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
            cost_usd: 0.0,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lazybug_pybridge::{BridgeError, ModelSpec, PolicyDecision, ToolCall, Usage};
    use serde_json::json;

    struct MockBridge {
        step: usize,
    }

    impl ProviderPort for MockBridge {
        fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
            Ok(vec!["vibe".into(), "deepseek".into(), "agy".into()])
        }
        fn list_models(&mut self, _provider: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
            Ok(vec![])
        }
        fn complete(&mut self, _request: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
            self.step += 1;
            if self.step == 1 {
                Ok(AssistantMessage {
                    provider: "deepseek".into(),
                    model: "deepseek-v4-pro".into(),
                    content: "".into(),
                    reasoning_content: Some("Need to read".into()),
                    tool_calls: vec![ToolCall {
                        id: "tc_1".into(),
                        name: "read".into(),
                        arguments: json!({"path": "nonexistent.txt"}),
                        thought_signature: None,
                    }],
                    stop_reason: "tool_calls".into(),
                    usage: Usage {
                        input_tokens: 10,
                        output_tokens: 5,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.0,
                    },
                })
            } else {
                Ok(AssistantMessage {
                    provider: "deepseek".into(),
                    model: "deepseek-v4-pro".into(),
                    content: "Handled missing file.".into(),
                    reasoning_content: None,
                    tool_calls: vec![],
                    stop_reason: "stop".into(),
                    usage: Usage {
                        input_tokens: 20,
                        output_tokens: 10,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.0,
                    },
                })
            }
        }
    }

        impl PolicyPort for MockBridge {
            fn evaluate_tool_call(
                &mut self,
                _tool_name: &str,
                _command: Option<&str>,
                _target_path: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for MockBridge {
            fn invoke_hook(&mut self, _event: &str, payload: Value) -> Result<Value, BridgeError> {
                Ok(payload)
            }
        }

    #[test]
    fn executes_tool_call_and_emits_streaming_events() {
        let mut bridge = MockBridge { step: 0 };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig::default();

        let mut events = Vec::new();
        let msg = run_turn_loop_streaming(&mut bridge, &mut session, &telemetry, &cfg, "check file", |ev| {
            events.push(ev);
        })
        .unwrap();
        assert_eq!(msg.content, "Handled missing file.");
        assert_eq!(session.entries().len(), 4);
        assert_eq!(telemetry.spans().len(), 2);
        assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolCallStart { name, .. } if name == "read")));
        assert!(events.iter().any(|e| matches!(e, AgentEvent::TurnEnd { .. })));
    }

    #[test]
    fn allowed_tools_filters_mutating_tools_and_deny_blocks_execution() {
        struct AskWriteBridge {
            step: usize,
            seen_tools: Vec<String>,
        }
        impl ProviderPort for AskWriteBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["deepseek".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.seen_tools = req.tools.iter().map(|t| t.name.clone()).collect();
                self.step += 1;
                if self.step == 1 {
                    Ok(AssistantMessage {
                        provider: "deepseek".into(),
                        model: "deepseek-v4-pro".into(),
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![ToolCall {
                            id: "tc_deny".into(),
                            name: "write".into(),
                            arguments: json!({"path": "should_not_exist.txt", "content": "x"}),
                            thought_signature: None,
                        }],
                        stop_reason: "tool_calls".into(),
                        usage: Usage {
                            input_tokens: 1,
                            output_tokens: 1,
                            cache_read_tokens: 0,
                            cache_write_tokens: 0,
                            reasoning_tokens: 0,
                            cost_usd: 0.0,
                        },
                    })
                } else {
                    Ok(AssistantMessage {
                        provider: "deepseek".into(),
                        model: "deepseek-v4-pro".into(),
                        content: "Denied cleanly.".into(),
                        reasoning_content: None,
                        tool_calls: vec![],
                        stop_reason: "stop".into(),
                        usage: Usage {
                            input_tokens: 1,
                            output_tokens: 1,
                            cache_read_tokens: 0,
                            cache_write_tokens: 0,
                            reasoning_tokens: 0,
                            cost_usd: 0.0,
                        },
                    })
                }
            }
        }
        impl PolicyPort for AskWriteBridge {
            fn evaluate_tool_call(
                &mut self,
                _tool_name: &str,
                _command: Option<&str>,
                _target_path: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "ask".into(),
                    reason: "requires approval".into(),
                })
            }
        }
        impl ExtensionPort for AskWriteBridge {
            fn invoke_hook(&mut self, _event: &str, payload: Value) -> Result<Value, BridgeError> {
                Ok(payload)
            }
        }

        let mut bridge = AskWriteBridge {
            step: 0,
            seen_tools: Vec::new(),
        };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let mut todos = TodoStore::new();
        let cfg = AgentConfig {
            allowed_tools: Some(vec!["read".into(), "grep".into(), "ls".into()]),
            ..Default::default()
        };

        let mut tool_outputs = Vec::new();
        let msg = run_turn_loop_interactive(
            &mut bridge,
            &mut session,
            &telemetry,
            &mut todos,
            &cfg,
            "try write",
            |ev| {
                if let AgentEvent::ToolCallEnd { output, is_error, .. } = ev {
                    tool_outputs.push((output, is_error));
                }
            },
            |_| ApprovalChoice::Deny,
            |_| String::new(),
        )
        .unwrap();

        assert_eq!(msg.content, "Denied cleanly.");
        assert_eq!(bridge.seen_tools, vec!["read", "grep", "ls"]);
        assert_eq!(tool_outputs.len(), 1);
        assert!(tool_outputs[0].1);
        assert_eq!(tool_outputs[0].0, "Tool call denied by user.");
        assert!(!std::path::Path::new("should_not_exist.txt").exists());
    }

    #[test]
    fn extension_hook_blocks_and_extension_tool_executes() {
        struct ExtBridge {
            step: usize,
            after_called: bool,
        }
        impl ProviderPort for ExtBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["deepseek".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, _req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.step += 1;
                if self.step == 1 {
                    Ok(AssistantMessage {
                        provider: "deepseek".into(),
                        model: "deepseek-v4-pro".into(),
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![
                            ToolCall {
                                id: "tc_block".into(),
                                name: "read".into(),
                                arguments: json!({"path": ".env"}),
                                thought_signature: None,
                            },
                            ToolCall {
                                id: "tc_ext".into(),
                                name: "project_stats".into(),
                                arguments: json!({"path": "."}),
                                thought_signature: None,
                            },
                        ],
                        stop_reason: "tool_calls".into(),
                        usage: Usage {
                            input_tokens: 1,
                            output_tokens: 1,
                            cache_read_tokens: 0,
                            cache_write_tokens: 0,
                            reasoning_tokens: 0,
                            cost_usd: 0.0,
                        },
                    })
                } else {
                    Ok(AssistantMessage {
                        provider: "deepseek".into(),
                        model: "deepseek-v4-pro".into(),
                        content: "Handled extensions.".into(),
                        reasoning_content: None,
                        tool_calls: vec![],
                        stop_reason: "stop".into(),
                        usage: Usage {
                            input_tokens: 1,
                            output_tokens: 1,
                            cache_read_tokens: 0,
                            cache_write_tokens: 0,
                            reasoning_tokens: 0,
                            cost_usd: 0.0,
                        },
                    })
                }
            }
        }
        impl PolicyPort for ExtBridge {
            fn evaluate_tool_call(
                &mut self,
                _tool_name: &str,
                _command: Option<&str>,
                _target_path: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for ExtBridge {
            fn invoke_hook(&mut self, event: &str, payload: Value) -> Result<Value, BridgeError> {
                if event == "before_tool_call"
                    && payload.get("tool").and_then(Value::as_str) == Some("read")
                {
                    return Ok(json!({ "blocked": true, "reason": "Blocked .env" }));
                }
                if event == "after_tool_call" {
                    self.after_called = true;
                }
                Ok(payload)
            }
            fn list_extension_tools(&mut self) -> Result<Vec<lazybug_pybridge::ToolDefinition>, BridgeError> {
                Ok(vec![lazybug_pybridge::ToolDefinition {
                    name: "project_stats".into(),
                    description: "stats".into(),
                    parameters: json!({"type": "object"}),
                }])
            }
            fn execute_extension_tool(&mut self, name: &str, _args: Value) -> Result<Value, BridgeError> {
                assert_eq!(name, "project_stats");
                Ok(json!({"total_files": 42}))
            }
        }

        let mut bridge = ExtBridge {
            step: 0,
            after_called: false,
        };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let mut todos = TodoStore::new();
        let cfg = AgentConfig::default();

        let mut results = Vec::new();
        let msg = run_turn_loop_interactive(
            &mut bridge,
            &mut session,
            &telemetry,
            &mut todos,
            &cfg,
            "run",
            |ev| {
                if let AgentEvent::ToolCallEnd { name, is_error, output, .. } = ev {
                    results.push((name, is_error, output));
                }
            },
            |_| ApprovalChoice::AllowOnce,
            |_| String::new(),
        )
        .unwrap();

        assert_eq!(msg.content, "Handled extensions.");
        assert!(bridge.after_called);
        assert_eq!(results[0], ("read".into(), true, "Blocked .env".into()));
        assert_eq!(results[1].0, "project_stats");
        assert!(!results[1].1);
        assert!(results[1].2.contains("42"));
    }

    #[test]
    fn cancellation_persists_partial_and_returns_cancelled() {
        let cancel = AtomicBool::new(true);
        let mut bridge = MockBridge { step: 0 };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let mut todos = TodoStore::new();
        let cfg = AgentConfig::default();

        let err = run_turn_loop_cancellable(
            &mut bridge,
            &mut session,
            &telemetry,
            &mut todos,
            None,
            Some(&cancel),
            &cfg,
            "abort me",
            |_| {},
            |_| ApprovalChoice::Deny,
            |_| String::new(),
        )
        .unwrap_err();
        assert!(matches!(err, AgentError::Cancelled));
        assert!(
            session
                .entries()
                .last()
                .is_some_and(|e| e.content.contains("[Interrupted by user]"))
        );
    }

    #[test]
    fn transient_503_retries_and_succeeds() {
        struct FlakyBridge {
            attempts: usize,
        }
        impl ProviderPort for FlakyBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["vibe".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, _req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.attempts += 1;
                if self.attempts == 1 {
                    return Err(BridgeError::Remote {
                        kind: "RuntimeError".into(),
                        message: "HTTP 503 Service Unavailable".into(),
                    });
                }
                Ok(AssistantMessage {
                    provider: "vibe".into(),
                    model: "mistral-large-4-0".into(),
                    content: "Recovered!".into(),
                    reasoning_content: None,
                    tool_calls: vec![],
                    stop_reason: "stop".into(),
                    usage: Usage {
                        input_tokens: 1,
                        output_tokens: 1,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.0,
                    },
                })
            }
        }
        impl PolicyPort for FlakyBridge {
            fn evaluate_tool_call(
                &mut self,
                _tool_name: &str,
                _command: Option<&str>,
                _target_path: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for FlakyBridge {
            fn invoke_hook(&mut self, _event: &str, payload: Value) -> Result<Value, BridgeError> {
                Ok(payload)
            }
        }

        let mut bridge = FlakyBridge { attempts: 0 };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig::default();
        let mut retries = Vec::new();
        let msg = run_turn_loop_streaming(&mut bridge, &mut session, &telemetry, &cfg, "hi", |ev| {
            if let AgentEvent::Retry { attempt, .. } = ev {
                retries.push(attempt);
            }
        })
        .unwrap();
        assert_eq!(msg.content, "Recovered!");
        assert_eq!(bridge.attempts, 2);
        assert_eq!(retries, vec![1]);
    }

    #[test]
    fn sanitizes_cross_provider_messages_and_prunes_stale_mode_reminders() {
        let mut msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: format!("{MODE_REMINDER_PREFIX} to PLAN.</system-reminder>"),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: Some("foreign thought".into()),
                tool_calls: vec![ToolCall {
                    id: "tc_1".into(),
                    name: "read".into(),
                    arguments: json!({"path": "README.md"}),
                    thought_signature: Some("sig_agy".into()),
                }],
                tool_call_id: None,
                name: None,
            },
        ];
        sanitize_messages_for_provider("vibe", &mut msgs);
        assert_eq!(msgs.len(), 2); // assistant + synthesized [interrupted] tool result; stale reminder pruned
        assert_eq!(msgs[0].reasoning_content, None);
        assert_eq!(msgs[0].tool_calls[0].thought_signature, None);
        assert_eq!(msgs[1].role, "tool");
        assert_eq!(msgs[1].content, "[interrupted]");
        assert_eq!(msgs[1].tool_call_id.as_deref(), Some("tc_1"));
    }

    #[test]
    fn interrupted_tool_results_stay_glued_before_intervening_user_turn() {
        let mk_user = |c: &str| ChatMessage {
            role: "user".into(),
            content: c.into(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        };
        let mk_tool = |id: &str| ChatMessage {
            role: "tool".into(),
            content: "ok".into(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: Some(id.into()),
            name: Some("read".into()),
        };
        let mut msgs = vec![
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: None,
                tool_calls: vec![
                    ToolCall {
                        id: "tc_1".into(),
                        name: "read".into(),
                        arguments: json!({"path": "README.md"}),
                        thought_signature: None,
                    },
                    ToolCall {
                        id: "tc_2".into(),
                        name: "ls".into(),
                        arguments: json!({}),
                        thought_signature: None,
                    },
                ],
                tool_call_id: None,
                name: None,
            },
            mk_user("stop, do this instead"),
            mk_tool("tc_1"),
        ];
        sanitize_messages_for_provider("vibe", &mut msgs);
        // Ordering must be: assistant(tool_calls) -> tool tc_1 -> tool [interrupted] tc_2 -> user
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "assistant");
        assert_eq!(msgs[1].role, "tool");
        assert_eq!(msgs[1].tool_call_id.as_deref(), Some("tc_1"));
        assert_eq!(msgs[1].content, "ok");
        assert_eq!(msgs[2].role, "tool");
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("tc_2"));
        assert_eq!(msgs[2].content, "[interrupted]");
        assert_eq!(msgs[3].role, "user");
        assert_eq!(msgs[3].content, "stop, do this instead");
    }

    #[test]
    fn mode_transition_reminder_is_edge_triggered() {
        assert!(mode_transition_reminder(Some("plan"), "plan").is_none());
        let to_plan = mode_transition_reminder(Some("normal"), "plan").unwrap();
        assert!(to_plan.contains("read-only"));
        let to_cyber = mode_transition_reminder(Some("plan"), "cyber").unwrap();
        assert!(to_cyber.contains("no longer in read-only"));
    }

    #[test]
    fn compaction_and_handover_replay_produces_valid_role_alternation() {
        struct CaptureBridge {
            seen_messages: Vec<ChatMessage>,
        }
        impl ProviderPort for CaptureBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["vibe".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.seen_messages = req.messages;
                Ok(AssistantMessage {
                    provider: "vibe".into(),
                    model: "mistral-large-4-0".into(),
                    content: "Ready!".into(),
                    reasoning_content: None,
                    tool_calls: vec![],
                    stop_reason: "stop".into(),
                    usage: Usage {
                        input_tokens: 10,
                        output_tokens: 2,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.0,
                    },
                })
            }
        }
        impl PolicyPort for CaptureBridge {
            fn evaluate_tool_call(
                &mut self,
                _tool_name: &str,
                _command: Option<&str>,
                _target_path: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for CaptureBridge {
            fn invoke_hook(&mut self, _event: &str, payload: Value) -> Result<Value, BridgeError> {
                Ok(payload)
            }
        }

        let mut session = SessionStore::in_memory();
        session
            .append_compaction("Goal: fix auth. Files: auth.rs.")
            .unwrap();
        let mut bridge = CaptureBridge {
            seen_messages: Vec::new(),
        };
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig {
            provider: "vibe".into(),
            model: "mistral-large-4-0".into(),
            ..Default::default()
        };
        let reply = run_turn_loop(&mut bridge, &mut session, &telemetry, &cfg, "continue now").unwrap();
        assert_eq!(reply.content, "Ready!");
        let roles: Vec<&str> = bridge.seen_messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["user", "assistant", "user"]);
        assert!(bridge.seen_messages[0].content.contains("<session_summary>"));
        assert_eq!(bridge.seen_messages[2].content, "continue now");
    }
}

#[cfg(test)]
mod repeat_call_guard_tests {
    use super::{REPEAT_CALL_NOTE, RepeatCallGuard};

    #[test]
    fn identical_consecutive_calls_get_the_nudge() {
        let mut guard = RepeatCallGuard::default();
        let args = r#"{"path":"src/lib.rs"}"#;
        assert_eq!(guard.notice("read", args, "same body"), None);
        assert_eq!(guard.notice("read", args, "same body"), Some(REPEAT_CALL_NOTE));
    }

    #[test]
    fn argument_order_does_not_hide_a_repeat() {
        let mut guard = RepeatCallGuard::default();
        guard.notice("grep", r#"{"pattern":"a","path":"b"}"#, "hit");
        // Same call, keys written in the other order: still the same call.
        assert_eq!(
            guard.notice("grep", r#"{"path":"b","pattern":"a"}"#, "hit"),
            Some(REPEAT_CALL_NOTE)
        );
    }

    #[test]
    fn a_changed_output_is_never_flagged() {
        let mut guard = RepeatCallGuard::default();
        let args = r#"{"command":"cargo test"}"#;
        guard.notice("powershell", args, "exit_code=1\nfailures: 1");
        assert_eq!(guard.notice("powershell", args, "exit_code=0\nfailures: 0"), None);
    }

    #[test]
    fn an_intervening_step_resets_the_baseline() {
        let mut guard = RepeatCallGuard::default();
        let args = r#"{"path":"src/lib.rs"}"#;
        guard.notice("read", args, "body");
        guard.notice("edit", r#"{"path":"src/lib.rs"}"#, "ok");
        // Re-reading the file after an edit is a legitimate step, even if the text is unchanged.
        assert_eq!(guard.notice("read", args, "body"), None);
    }

    #[test]
    fn the_note_is_a_trailing_line_and_keeps_line_one_intact() {
        assert!(REPEAT_CALL_NOTE.starts_with("[Note:"));
        let output = "exit_code=1\nbuild failed";
        let mut body = String::from(output);
        body.push('\n');
        body.push_str(REPEAT_CALL_NOTE);
        assert_eq!(body.lines().next(), Some("exit_code=1"));
        assert!(body.ends_with(REPEAT_CALL_NOTE));
    }

    #[test]
    fn appending_tool_results_past_six_keeps_earlier_messages_byte_identical() {
        use crate::{AgentConfig, run_turn_loop};
        use lazybug_durable::SessionStore;
        use lazybug_pybridge::{
            AssistantMessage, BridgeError, CompletionRequest, ExtensionPort, ModelSpec,
            PolicyDecision, PolicyPort, ProviderPort, ToolCall, Usage,
        };
        use lazybug_telemetry::TelemetryRecorder;
        use serde_json::{Value, json};

        struct RecordingBridge {
            step: usize,
            seen_messages: Vec<Vec<lazybug_pybridge::ChatMessage>>,
            big_body: String,
        }
        impl ProviderPort for RecordingBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["deepseek".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.seen_messages.push(req.messages);
                self.step += 1;
                let tool_calls = if self.step <= 9 {
                    vec![ToolCall {
                        id: format!("tc_{}", self.step),
                        name: "ext_big".into(),
                        arguments: json!({"n": self.step}),
                        thought_signature: None,
                    }]
                } else {
                    vec![]
                };
                Ok(AssistantMessage {
                    provider: "deepseek".into(),
                    model: "deepseek-v4-pro".into(),
                    content: if tool_calls.is_empty() {
                        "done".into()
                    } else {
                        String::new()
                    },
                    reasoning_content: None,
                    tool_calls,
                    stop_reason: if self.step <= 9 { "tool_calls" } else { "stop" }.into(),
                    usage: Usage {
                        input_tokens: 100,
                        output_tokens: 10,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.0,
                    },
                })
            }
        }
        impl PolicyPort for RecordingBridge {
            fn evaluate_tool_call(
                &mut self,
                _tool: &str,
                _cmd: Option<&str>,
                _path: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for RecordingBridge {
            fn list_extension_tools(
                &mut self,
            ) -> Result<Vec<lazybug_pybridge::ToolDefinition>, BridgeError> {
                Ok(vec![lazybug_pybridge::ToolDefinition {
                    name: "ext_big".into(),
                    description: "returns 3KB".into(),
                    parameters: json!({"type": "object"}),
                }])
            }
            fn execute_extension_tool(
                &mut self,
                _name: &str,
                args: Value,
            ) -> Result<Value, BridgeError> {
                Ok(Value::String(format!("step={} {}", args["n"], self.big_body)))
            }
            fn invoke_hook(&mut self, _event: &str, _payload: Value) -> Result<Value, BridgeError> {
                Ok(json!({}))
            }
        }

        let mut bridge = RecordingBridge {
            step: 0,
            seen_messages: Vec::new(),
            big_body: "A".repeat(3_000),
        };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig {
            verify_edits: false,
            ..AgentConfig::default()
        };
        run_turn_loop(&mut bridge, &mut session, &telemetry, &cfg, "run 9 steps").unwrap();

        assert!(bridge.seen_messages.len() >= 10);
        // On turns 7, 8, 9, 10, every earlier message sent on the prior turn must remain
        // byte-identical so the provider KV cache prefix is never invalidated.
        for pair in bridge.seen_messages.windows(2) {
            let prev = &pair[0];
            let next = &pair[1];
            assert!(next.len() >= prev.len());
            assert_eq!(
                &next[..prev.len()],
                prev.as_slice(),
                "earlier messages mutated between turns (KV cache busted)"
            );
        }
    }

    #[test]
    fn repeat_call_guard_hard_blocks_on_third_identical_call() {
        use super::REPEAT_CALL_BLOCK_ERROR;
        use crate::{AgentConfig, run_turn_loop};
        use lazybug_durable::SessionStore;
        use lazybug_pybridge::{
            AssistantMessage, BridgeError, CompletionRequest, ExtensionPort, ModelSpec,
            PolicyDecision, PolicyPort, ProviderPort, ToolCall, Usage,
        };
        use lazybug_telemetry::TelemetryRecorder;
        use serde_json::{Value, json};

        struct LoopBridge {
            step: usize,
            exec_count: usize,
            last_tool_msg: String,
        }
        impl ProviderPort for LoopBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["deepseek".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                if let Some(m) = req.messages.last()
                    && m.role == "tool"
                {
                    self.last_tool_msg = m.content.clone();
                }
                self.step += 1;
                let tool_calls = if self.step <= 3 {
                    vec![ToolCall {
                        id: format!("tc_{}", self.step),
                        name: "ext_ping".into(),
                        arguments: json!({"k": "same"}),
                        thought_signature: None,
                    }]
                } else {
                    vec![]
                };
                Ok(AssistantMessage {
                    provider: "deepseek".into(),
                    model: "deepseek-v4-pro".into(),
                    content: if tool_calls.is_empty() { "stopped".into() } else { String::new() },
                    reasoning_content: None,
                    tool_calls,
                    stop_reason: if self.step <= 3 { "tool_calls" } else { "stop" }.into(),
                    usage: Usage {
                        input_tokens: 50,
                        output_tokens: 10,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.0,
                    },
                })
            }
        }
        impl PolicyPort for LoopBridge {
            fn evaluate_tool_call(
                &mut self,
                _t: &str,
                _c: Option<&str>,
                _p: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for LoopBridge {
            fn list_extension_tools(
                &mut self,
            ) -> Result<Vec<lazybug_pybridge::ToolDefinition>, BridgeError> {
                Ok(vec![lazybug_pybridge::ToolDefinition {
                    name: "ext_ping".into(),
                    description: "ping".into(),
                    parameters: json!({"type": "object"}),
                }])
            }
            fn execute_extension_tool(
                &mut self,
                _name: &str,
                _args: Value,
            ) -> Result<Value, BridgeError> {
                self.exec_count += 1;
                Ok(Value::String("identical".into()))
            }
            fn invoke_hook(&mut self, _e: &str, _p: Value) -> Result<Value, BridgeError> {
                Ok(json!({}))
            }
        }

        let mut bridge = LoopBridge {
            step: 0,
            exec_count: 0,
            last_tool_msg: String::new(),
        };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig {
            verify_edits: false,
            ..AgentConfig::default()
        };
        run_turn_loop(&mut bridge, &mut session, &telemetry, &cfg, "loop").unwrap();
        assert_eq!(bridge.exec_count, 2, "3rd identical call must be hard-blocked before execution");
        assert_eq!(bridge.last_tool_msg, REPEAT_CALL_BLOCK_ERROR);
    }

    #[test]
    fn hard_prompt_budgets_halt_runaway_loop_and_log_forensic_records() {
        use crate::{AgentConfig, run_turn_loop};
        use lazybug_durable::SessionStore;
        use lazybug_pybridge::{
            AssistantMessage, BridgeError, CompletionRequest, ExtensionPort, ModelSpec,
            PolicyDecision, PolicyPort, ProviderPort, ToolCall, Usage,
        };
        use lazybug_telemetry::TelemetryRecorder;
        use lazybug_telemetry::usage::{UsageLogger, read_usage_log};
        use serde_json::{Value, json};

        struct RetryThenLoopBridge {
            calls: usize,
        }
        impl ProviderPort for RetryThenLoopBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["deepseek".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, _req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.calls += 1;
                if self.calls == 1 {
                    return Err(BridgeError::Remote {
                        kind: "ProviderHTTPStatusError".into(),
                        message: "HTTP 503 service unavailable".into(),
                    });
                }
                Ok(AssistantMessage {
                    provider: "deepseek".into(),
                    model: "deepseek-v4-pro".into(),
                    content: String::new(),
                    reasoning_content: None,
                    tool_calls: vec![ToolCall {
                        id: format!("tc_{}", self.calls),
                        name: "ext_noop".into(),
                        arguments: json!({"n": self.calls}),
                        thought_signature: None,
                    }],
                    stop_reason: "tool_calls".into(),
                    usage: Usage {
                        input_tokens: 500,
                        output_tokens: 10,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                        cost_usd: 0.001,
                    },
                })
            }
        }
        impl PolicyPort for RetryThenLoopBridge {
            fn evaluate_tool_call(
                &mut self,
                _t: &str,
                _c: Option<&str>,
                _p: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for RetryThenLoopBridge {
            fn list_extension_tools(
                &mut self,
            ) -> Result<Vec<lazybug_pybridge::ToolDefinition>, BridgeError> {
                Ok(vec![lazybug_pybridge::ToolDefinition {
                    name: "ext_noop".into(),
                    description: "noop".into(),
                    parameters: json!({"type": "object"}),
                }])
            }
            fn execute_extension_tool(
                &mut self,
                _name: &str,
                args: Value,
            ) -> Result<Value, BridgeError> {
                Ok(Value::String(format!("ok {}", args["n"])))
            }
            fn invoke_hook(&mut self, _e: &str, _p: Value) -> Result<Value, BridgeError> {
                Ok(json!({}))
            }
        }

        let dir = std::env::temp_dir().join(format!("lazybug_budget_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("usage-budget.jsonl");
        let logger = UsageLogger::with_debug_cache("budget", log_path.clone(), false);

        let mut bridge = RetryThenLoopBridge { calls: 0 };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig {
            verify_edits: false,
            base_delay_ms: 1,
            max_delay_ms: 2,
            max_prompt_requests: 2, // 1 failed 503 + 1 retry -> 3rd attempt halted by budget
            usage_logger: Some(logger),
            ..AgentConfig::default()
        };
        let reply = run_turn_loop(&mut bridge, &mut session, &telemetry, &cfg, "go").unwrap();
        assert_eq!(reply.stop_reason, "budget_limit");
        assert_eq!(bridge.calls, 2);

        let recs = read_usage_log(&log_path).unwrap();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].http_status, 503);
        assert_eq!(recs[1].source, "retry");
        assert!(recs[1].anomalies.contains(&"RETRY_BURN".to_string()));
        assert_eq!(recs[2].stop_reason, "budget_limit");
        assert!(recs[2].anomalies.contains(&"BUDGET_STOP".to_string()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrap_reply_accumulates_usage_and_emits_forensic_record() {
        use crate::{AgentConfig, run_turn_loop};
        use lazybug_durable::SessionStore;
        use lazybug_pybridge::{
            AssistantMessage, BridgeError, CompletionRequest, ExtensionPort, ModelSpec,
            PolicyDecision, PolicyPort, ProviderPort, ToolCall, Usage,
        };
        use lazybug_telemetry::TelemetryRecorder;
        use lazybug_telemetry::usage::{UsageLogger, format_usage_report, read_usage_log};
        use serde_json::{Value, json};

        struct MaxTurnsBridge {
            calls: usize,
        }
        impl ProviderPort for MaxTurnsBridge {
            fn list_providers(&mut self) -> Result<Vec<String>, BridgeError> {
                Ok(vec!["agy".into()])
            }
            fn list_models(&mut self, _p: Option<&str>) -> Result<Vec<ModelSpec>, BridgeError> {
                Ok(vec![])
            }
            fn complete(&mut self, req: CompletionRequest) -> Result<AssistantMessage, BridgeError> {
                self.calls += 1;
                if req.tools.is_empty() {
                    return Ok(AssistantMessage {
                        provider: "agy".into(),
                        model: "gemini-4-neon".into(),
                        content: "wrapped up".into(),
                        reasoning_content: None,
                        tool_calls: vec![],
                        stop_reason: "stop".into(),
                        usage: Usage {
                            input_tokens: 120,
                            output_tokens: 80,
                            cache_read_tokens: 500,
                            cache_write_tokens: 0,
                            reasoning_tokens: 50,
                            cost_usd: 0.002,
                        },
                    });
                }
                Ok(AssistantMessage {
                    provider: "agy".into(),
                    model: "gemini-4-neon".into(),
                    content: String::new(),
                    reasoning_content: None,
                    tool_calls: vec![ToolCall {
                        id: "tc_1".into(),
                        name: "ext_step".into(),
                        arguments: json!({}),
                        thought_signature: None,
                    }],
                    stop_reason: "tool_calls".into(),
                    usage: Usage {
                        input_tokens: 300,
                        output_tokens: 100,
                        cache_read_tokens: 0,
                        cache_write_tokens: 0,
                        reasoning_tokens: 60,
                        cost_usd: 0.003,
                    },
                })
            }
        }
        impl PolicyPort for MaxTurnsBridge {
            fn evaluate_tool_call(
                &mut self,
                _t: &str,
                _c: Option<&str>,
                _p: Option<&str>,
            ) -> Result<PolicyDecision, BridgeError> {
                Ok(PolicyDecision {
                    action: "allow".into(),
                    reason: "ok".into(),
                })
            }
        }
        impl ExtensionPort for MaxTurnsBridge {
            fn list_extension_tools(
                &mut self,
            ) -> Result<Vec<lazybug_pybridge::ToolDefinition>, BridgeError> {
                Ok(vec![lazybug_pybridge::ToolDefinition {
                    name: "ext_step".into(),
                    description: "step".into(),
                    parameters: json!({"type": "object"}),
                }])
            }
            fn execute_extension_tool(
                &mut self,
                _name: &str,
                _args: Value,
            ) -> Result<Value, BridgeError> {
                Ok(Value::String("ok".into()))
            }
            fn invoke_hook(&mut self, _e: &str, _p: Value) -> Result<Value, BridgeError> {
                Ok(json!({}))
            }
        }

        let dir = std::env::temp_dir().join(format!("lazybug_wrap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("usage-wrap.jsonl");
        let logger = UsageLogger::with_debug_cache("wrap", log_path.clone(), false);

        let mut bridge = MaxTurnsBridge { calls: 0 };
        let mut session = SessionStore::in_memory();
        let telemetry = TelemetryRecorder::new();
        let cfg = AgentConfig {
            provider: "agy".into(),
            model: "gemini-4-neon".into(),
            max_turns: 1,
            verify_edits: false,
            usage_logger: Some(logger),
            ..AgentConfig::default()
        };
        let reply = run_turn_loop(&mut bridge, &mut session, &telemetry, &cfg, "go").unwrap();
        assert_eq!(reply.stop_reason, "max_turns");
        // Accumulated, not overwritten: 300+120=420 in, 100+80=180 out, 60+50=110 reasoning.
        assert_eq!(reply.usage.input_tokens, 420);
        assert_eq!(reply.usage.output_tokens, 180);
        assert_eq!(reply.usage.reasoning_tokens, 110);

        let recs = read_usage_log(&log_path).unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].source, "main");
        assert_eq!(recs[1].source, "wrap_reply");
        assert_eq!(recs[1].reasoning_tokens, 50);
        let report = format_usage_report(&recs);
        assert!(report.contains("wrap_reply") && report.contains("reasoning=110"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
