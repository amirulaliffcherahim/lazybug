use lazybug_durable::{EntryKind, SessionEntry};

#[derive(Debug, Clone, Default)]
pub struct ExportMeta {
    pub repo_name: String,
    pub git_branch: Option<String>,
    pub cwd: String,
    pub provider: String,
    pub model: String,
    pub thinking_level: String,
    pub mode: String,
}

pub fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn export_entries_markdown(meta: &ExportMeta, entries: &[SessionEntry]) -> String {
    let branch = meta.git_branch.as_deref().unwrap_or("-");
    let mut in_tok = 0u64;
    let mut out_tok = 0u64;
    let mut cache_tok = 0u64;
    for e in entries {
        if let Some(u) = e.usage {
            in_tok += u.input_tokens;
            out_tok += u.output_tokens;
            cache_tok += u.cache_read_tokens;
        }
    }

    let mut out = format!(
        "# lazybug Session Export\n\n\
         - **Repository:** `{}` (branch `{branch}`)\n\
         - **CWD:** `{}`\n\
         - **Provider / Model:** `{}/{}` (thinking: `{}`)\n\
         - **Mode:** `{}`\n\
         - **Tokens:** in={} out={} cache={}\n\n---\n\n",
        meta.repo_name,
        meta.cwd,
        meta.provider,
        meta.model,
        meta.thinking_level,
        meta.mode,
        format_tokens(in_tok),
        format_tokens(out_tok),
        format_tokens(cache_tok),
    );

    for entry in entries {
        match entry.kind {
            EntryKind::Message => match entry.role.as_str() {
                "user" => {
                    out.push_str("## User\n\n");
                    out.push_str(&entry.content);
                    out.push_str("\n\n");
                }
                "assistant" => {
                    out.push_str("## Assistant\n\n");
                    out.push_str(&entry.content);
                    out.push_str("\n\n");
                }
                "system" => {
                    out.push_str(&format!("> **System:** {}\n\n", entry.content));
                }
                _ => {}
            },
            EntryKind::ToolCall => {
                let name = entry.tool_name.as_deref().unwrap_or("tool");
                out.push_str(&format!("### Tool Call: `{name}`\n\n```json\n{}\n```\n\n", entry.content));
            }
            EntryKind::ToolResult => {
                let name = entry.tool_name.as_deref().unwrap_or("tool");
                out.push_str(&format!("### Tool Result: `{name}`\n\n```\n{}\n```\n\n", entry.content));
            }
            EntryKind::CompactionSummary => {
                out.push_str(&format!("> **Compaction Summary:** {}\n\n", entry.content));
            }
            _ => {}
        }
    }
    out
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn export_entries_html(meta: &ExportMeta, entries: &[SessionEntry]) -> String {
    let branch = escape_html(meta.git_branch.as_deref().unwrap_or("-"));
    let mut body = String::new();
    for entry in entries {
        match entry.kind {
            EntryKind::Message => match entry.role.as_str() {
                "user" => {
                    body.push_str(&format!(
                        "<section class=\"msg user\"><div class=\"role\">User</div><pre class=\"prose\">{}</pre></section>\n",
                        escape_html(&entry.content)
                    ));
                }
                "assistant" => {
                    body.push_str(&format!(
                        "<section class=\"msg assistant\"><div class=\"role\">Assistant</div><pre class=\"prose\">{}</pre></section>\n",
                        escape_html(&entry.content)
                    ));
                }
                "system" => {
                    body.push_str(&format!(
                        "<div class=\"sys\">{}</div>\n",
                        escape_html(&entry.content)
                    ));
                }
                _ => {}
            },
            EntryKind::ToolCall | EntryKind::ToolResult => {
                let name = escape_html(entry.tool_name.as_deref().unwrap_or("tool"));
                let kind = if entry.kind == EntryKind::ToolCall { "call" } else { "result" };
                body.push_str(&format!(
                    "<details class=\"card tool\"><summary>{name} ({kind})</summary><pre>{}</pre></details>\n",
                    escape_html(&entry.content)
                ));
            }
            EntryKind::CompactionSummary => {
                body.push_str(&format!(
                    "<div class=\"sys\">[compaction] {}</div>\n",
                    escape_html(&entry.content)
                ));
            }
            _ => {}
        }
    }

    format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"/>\
         <title>lazybug session — {}</title>\
         <style>\
         :root{{color-scheme:dark;}}\
         body{{margin:0;padding:24px;background:#0d1117;color:#e6edf3;font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;}}\
         main{{max-width:960px;margin:0 auto;}}\
         header{{border-bottom:1px solid #30363d;padding-bottom:12px;margin-bottom:20px;color:#8b949e;}}\
         .msg{{margin:14px 0;padding:12px 14px;border-radius:8px;border:1px solid #30363d;}}\
         .msg.user{{background:#161b22;border-color:#1f6feb;}}\
         .msg.assistant{{background:#0d1117;}}\
         .role{{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#58a6ff;margin-bottom:6px;}}\
         .prose{{margin:0;white-space:pre-wrap;word-break:break-word;font-family:inherit;}}\
         .card{{margin:10px 0;padding:8px 12px;border-radius:6px;background:#161b22;border:1px solid #30363d;}}\
         .card pre{{margin:8px 0 0;white-space:pre-wrap;color:#c9d1d9;}}\
         .sys{{margin:8px 0;color:#8b949e;font-style:italic;}}\
         </style></head><body><main>\
         <header><strong>lazybug</strong> · {} ({branch}) · {}/{} · mode {}</header>\
         {body}</main></body></html>\n",
        escape_html(&meta.repo_name),
        escape_html(&meta.repo_name),
        escape_html(&meta.provider),
        escape_html(&meta.model),
        escape_html(&meta.mode),
    )
}
