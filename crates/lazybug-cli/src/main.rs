mod cli;
#[allow(dead_code, unused_imports)]
mod debug_log;
#[allow(dead_code)]
mod features;
#[allow(dead_code)]
mod learn;
mod optimize;
mod rpc;
#[allow(dead_code)]
mod settings;
mod update;

use lazybug_agent::{
    AgentConfig, AgentMode, ExportMeta, append_model_profile, build_system_prompt,
    export_entries_html, export_entries_markdown,
};
use lazybug_durable::SessionStore;
use lazybug_host::{HostConfig, HostRuntime};
use lazybug_kernel::Kernel;
use lazybug_pybridge::{PolicyPort, ProviderPort, PythonBridge};
use lazybug_telemetry::TelemetryRecorder;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::cli::{CliAction, build_initial_prompt, help_text, parse_cli_args};
use crate::features::{detect_project_resources, load_prompt_templates, lookup_project_trust};
use crate::rpc::{run_rpc_mode, run_streaming_prompt};
use crate::settings::{
    arg_value, current_git_branch, current_repo_name, cwd_string, default_mcp_paths,
    default_model_for, format_cwd, lazybug_home, load_layered_settings, open_session_with_opts,
    pinned_tools, project_settings_file, resolve_initial_model_offline, resolve_python_dir,
    resolve_python_exe, save_setting_for_scope, self_repo_path, sessions_dir, settings_file,
};

fn prompt_line(label: &str) -> String {
    print!("{label}");
    let _ = io::stdout().flush();
    let mut buf = String::new();
    let _ = io::stdin().read_line(&mut buf);
    buf.trim().to_string()
}

fn handle_login(bridge: &mut PythonBridge, args: &[String]) {
    let provider = arg_value(args, "--provider").unwrap_or_else(|| {
        let chosen = prompt_line("Provider (vibe / deepseek / agy) [vibe]: ");
        if chosen.is_empty() {
            "vibe".to_string()
        } else {
            chosen
        }
    });

    if provider == "vibe" && arg_value(args, "--api-key").is_none() {
        match bridge.login_vibe_oidc() {
            Ok(path) => {
                println!("Logged in to Mistral (Vibe) via OIDC. Saved to {path}");
                return;
            }
            Err(err) => {
                eprintln!("Mistral OIDC login failed: {err}");
                std::process::exit(1);
            }
        }
    }

    if provider == "agy" && arg_value(args, "--api-key").is_none() {
        match bridge.login_agy_oauth() {
            Ok(path) => {
                println!("Logged in to Antigravity (agy) via Google OAuth. Saved to {path}");
                return;
            }
            Err(err) => {
                eprintln!("Antigravity (agy) OAuth login failed: {err}");
                std::process::exit(1);
            }
        }
    }

    if provider == "deepseek" {
        println!("Get your DeepSeek API key from: https://platform.deepseek.com/api_keys");
    }

    let api_key = arg_value(args, "--api-key")
        .unwrap_or_else(|| prompt_line(&format!("Enter API key for {provider}: ")));

    match bridge.save_api_key(&provider, &api_key) {
        Ok(path) => println!("Saved {provider} API key to {path}"),
        Err(err) => {
            eprintln!("Login failed: {err}");
            std::process::exit(1);
        }
    }
}

fn open_browser(url: &str) {
    if std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some() {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", &format!("Start-Process '{url}'")])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

fn main() {
    if let Ok(exe) = std::env::current_exe() {
        update::cleanup_stale_old_binaries(&exe);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let action = parse_cli_args(&args);

    match action {
        CliAction::Help => {
            println!("{}", help_text());
            return;
        }
        CliAction::Version => {
            println!("lazybug {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        CliAction::Subcommand(ref sub, ref sub_args) if sub == "mode" => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let mut kernel = Kernel::new(Some(&lazybug_home()), Some(&cwd));
            let mode_arg = arg_value(sub_args, "--agent-mode").unwrap_or_else(|| "normal".into());
            let _ = kernel.boot(&mode_arg);
            match sub_args.first().map(String::as_str) {
                Some("dump") => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&kernel.dump_config_json()).unwrap_or_default()
                    );
                }
                _ => {
                    for m in kernel.modes.list() {
                        println!("  {:<12} [{}]  {}", m.id, m.scope, m.description);
                    }
                }
            }
            return;
        }
        CliAction::Subcommand(ref sub, ref _sub_args) if sub == "plugin" => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let mut kernel = Kernel::new(Some(&lazybug_home()), Some(&cwd));
            let _ = kernel.boot("normal");
            for p in kernel.plugins.descriptors() {
                let status = if p.enabled { "enabled" } else { "disabled" };
                println!("  {:<22} [{:<8}]  {}", p.id, status, p.description);
            }
            return;
        }
        CliAction::Subcommand(ref sub, ref sub_args) if sub == "config" => {
            match sub_args.first().map(String::as_str) {
                Some("path") => {
                    println!("home:    {}", lazybug_home().display());
                    println!("user:    {}", settings_file().display());
                    println!("project: {}", project_settings_file().display());
                }
                Some("set") if sub_args.len() >= 3 => {
                    let key = &sub_args[1];
                    let val = &sub_args[2];
                    let scope = if sub_args.iter().any(|a| a == "--project") {
                        1
                    } else {
                        0
                    };
                    let label = save_setting_for_scope(scope, key, val);
                    println!("Saved {key} = {val} ({label})");
                }
                _ => {
                    let (vals, origins) = load_layered_settings();
                    println!("home:    {}", lazybug_home().display());
                    println!("user:    {}", settings_file().display());
                    println!("project: {}", project_settings_file().display());
                    if vals.is_empty() {
                        println!("(no overrides set; using defaults)");
                    } else {
                        for (k, v) in vals {
                            let orig = origins.get(&k).map(String::as_str).unwrap_or("default");
                            println!("  {k} = {v} [{orig}]");
                        }
                    }
                }
            }
            return;
        }
        CliAction::Subcommand(ref sub, ref sub_args)
            if matches!(
                sub.as_str(),
                "usage" | "optimize" | "install" | "remove" | "list" | "update" | "doctor"
            ) =>
        {
            if sub == "optimize" {
                let paths = optimize::OptimizePaths::default_user();
                if sub_args.iter().any(|a| a == "--rollback") {
                    match optimize::run_optimize_rollback(&paths) {
                        Ok(msg) => println!("{msg}"),
                        Err(err) => eprintln!("Optimize rollback failed: {err}"),
                    }
                } else if sub_args.iter().any(|a| a == "--apply") {
                    match optimize::run_optimize_apply(&paths) {
                        Ok(msg) => println!("{msg}"),
                        Err(err) => eprintln!("Optimize apply failed: {err}"),
                    }
                } else {
                    println!("{}", optimize::run_optimize_dry_run(&paths));
                }
                return;
            }
            if sub == "usage" {
                let target = if let Some(arg) = sub_args.first() {
                    let p = PathBuf::from(arg);
                    if p.is_file() {
                        Some(p)
                    } else {
                        Some(lazybug_telemetry::usage::default_usage_log_path(arg))
                    }
                } else {
                    lazybug_telemetry::usage::latest_usage_log_path()
                };
                match target {
                    Some(path) if path.is_file() => {
                        match lazybug_telemetry::usage::read_usage_log(&path) {
                            Ok(recs) => println!(
                                "{}",
                                lazybug_telemetry::usage::format_usage_report(&recs)
                            ),
                            Err(err) => eprintln!("Failed to read {}: {err}", path.display()),
                        }
                    }
                    Some(path) => eprintln!("Usage log not found: {}", path.display()),
                    None => println!("No forensic usage logs found in ~/.lazybug/logs/."),
                }
                return;
            }
            let home = lazybug_home();
            let ext_dir = home.join("extensions");
            match sub.as_str() {
                "list" => {
                    let mut found = Vec::new();
                    for dir in [
                        ext_dir.clone(),
                        home.join("extension"),
                        PathBuf::from(".lazybug").join("extensions"),
                        PathBuf::from(".lazybug").join("extension"),
                    ] {
                        if let Ok(entries) = fs::read_dir(&dir) {
                            for e in entries.flatten() {
                                let p = e.path();
                                if p.extension().and_then(|s| s.to_str()) == Some("py") {
                                    found.push(p.display().to_string());
                                }
                            }
                        }
                    }
                    if found.is_empty() {
                        println!("No extensions installed in {}", ext_dir.display());
                    } else {
                        for f in found {
                            println!("  • {f}");
                        }
                    }
                }
                "install" => {
                    let Some(src) = sub_args.first() else {
                        eprintln!("Usage: lazybug install <path/to/ext.py | git-url>");
                        std::process::exit(1);
                    };
                    let _ = fs::create_dir_all(&ext_dir);
                    let src_path = std::path::Path::new(src);
                    if src_path.is_file() {
                        let name = src_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("extension.py");
                        let dst = ext_dir.join(name);
                        if let Err(err) = fs::copy(src_path, &dst) {
                            eprintln!("Install failed: {err}");
                            std::process::exit(1);
                        }
                        println!("Installed extension to {}", dst.display());
                    } else if src.starts_with("http://")
                        || src.starts_with("https://")
                        || src.starts_with("git@")
                    {
                        let status = std::process::Command::new("git")
                            .args(["clone", "--depth", "1", src])
                            .current_dir(&ext_dir)
                            .status();
                        if !status.is_ok_and(|s| s.success()) {
                            eprintln!("git clone failed for {src}");
                            std::process::exit(1);
                        }
                        println!("Cloned extension repository into {}", ext_dir.display());
                    } else {
                        eprintln!("Source not found: {src}");
                        std::process::exit(1);
                    }
                }
                "remove" => {
                    let Some(name) = sub_args.first() else {
                        eprintln!("Usage: lazybug remove <extension-name>");
                        std::process::exit(1);
                    };
                    let candidates = [ext_dir.join(name), ext_dir.join(format!("{name}.py"))];
                    let mut removed = false;
                    for p in candidates {
                        if (p.is_file() && fs::remove_file(&p).is_ok())
                            || (p.is_dir() && fs::remove_dir_all(&p).is_ok())
                        {
                            println!("Removed {}", p.display());
                            removed = true;
                        }
                    }
                    if !removed {
                        eprintln!("Extension not found: {name}");
                        std::process::exit(1);
                    }
                }
                "doctor" => {
                    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                    println!("lazybug doctor (v{})", env!("CARGO_PKG_VERSION"));
                    println!("  home       : {}", lazybug_home().display());
                    println!("  sessions   : {}", sessions_dir().display());
                    println!("  python_dir : {}", resolve_python_dir().display());
                    println!("  python_exe : {}", resolve_python_exe(&resolve_python_dir()));
                    println!(
                        "  settings   : {} (exists={})",
                        settings_file().display(),
                        settings_file().is_file()
                    );
                    let proj_res = detect_project_resources(&cwd);
                    let trust = lookup_project_trust(&cwd);
                    println!(
                        "  trust      : {:?} ({} protected project resource(s))",
                        trust,
                        proj_res.len()
                    );
                    let mcp_paths = default_mcp_paths();
                    let mcp = lazybug_mcp::McpManager::from_config_files(&mcp_paths);
                    println!(
                        "  mcp        : {} server(s) configured",
                        mcp.status_summary().len()
                    );
                    let tpls = load_prompt_templates(&cwd, trust.unwrap_or(true));
                    println!("  prompts    : {} template(s) loaded", tpls.len());
                    let py_dir = resolve_python_dir();
                    let py_exe = resolve_python_exe(&py_dir);
                    if let Ok(mut bridge) = PythonBridge::spawn(&py_exe, &py_dir)
                        && let Ok(auth) = bridge.auth_status()
                    {
                        println!(
                            "  auth       : {}",
                            serde_json::to_string(&auth).unwrap_or_default()
                        );
                    }
                    return;
                }
                "update" => {
                    update::run_update(sub_args);
                }
                _ => {}
            }
            return;
        }
        CliAction::Subcommand(ref sub, ref sub_args) if sub == "mcp" => {
            if sub_args.first().map(String::as_str) == Some("list") || sub_args.is_empty() {
                let mgr = lazybug_mcp::McpManager::from_config_files(&default_mcp_paths());
                let summary = mgr.status_summary();
                if summary.is_empty() {
                    println!("No MCP servers configured (~/.lazybug/mcp.json or .lazybug/mcp.json).");
                } else {
                    for (name, status) in summary {
                        println!("{name}: {status}");
                    }
                }
            } else {
                eprintln!("Usage: lazybug mcp list");
                std::process::exit(1);
            }
            return;
        }
        CliAction::ExportOffline { input, output } => {
            let session = SessionStore::open(&input).expect("failed to open session file");
            let meta = ExportMeta {
                repo_name: current_repo_name(),
                git_branch: current_git_branch(),
                cwd: format_cwd(),
                provider: "export".into(),
                model: "session".into(),
                thinking_level: "medium".into(),
                mode: "normal".into(),
            };
            let out_path = output.unwrap_or_else(|| format!("{input}.html"));
            let entries = session.active_branch();
            let content = if out_path.ends_with(".md") {
                export_entries_markdown(&meta, &entries)
            } else {
                export_entries_html(&meta, &entries)
            };
            fs::write(&out_path, content).expect("failed to write export");
            println!("Exported {out_path}");
            return;
        }
        _ => {}
    }

    if let CliAction::Run(ref opts) = action {
        if opts.no_extensions {
            // SAFETY: single-threaded startup before any worker threads are spawned.
            unsafe {
                std::env::set_var("LAZYBUG_NO_EXTENSIONS", "1");
            }
        }
        if !opts.extra_extensions.is_empty() {
            let sep = if cfg!(windows) { ";" } else { ":" };
            let joined = opts.extra_extensions.join(sep);
            // SAFETY: single-threaded startup before any worker threads are spawned.
            unsafe {
                std::env::set_var("LAZYBUG_EXTRA_EXTENSIONS", joined);
            }
        }
    }

    let python_dir = resolve_python_dir();
    let python_exe = resolve_python_exe(&python_dir);

    match action {
        CliAction::Subcommand(sub, sub_args) => {
            let mut bridge = PythonBridge::spawn(&python_exe, &python_dir)
                .expect("failed to start lazybug Python bridge");
            match sub.as_str() {
                "login" => handle_login(&mut bridge, &sub_args),
                "auth" => {
                    let status = bridge.auth_status().expect("auth status");
                    println!("{}", serde_json::to_string_pretty(&status).unwrap());
                }
                _ => {}
            }
        }
        CliAction::ListModels(query) => {
            let mut bridge = PythonBridge::spawn(&python_exe, &python_dir)
                .expect("failed to start lazybug Python bridge");
            let models = bridge
                .refresh_models(None)
                .or_else(|_| bridge.list_models(None))
                .expect("list models");
            let q = query.as_deref().unwrap_or("").to_lowercase();
            for m in models {
                if q.is_empty()
                    || m.id.to_lowercase().contains(&q)
                    || m.name.to_lowercase().contains(&q)
                    || m.provider.to_lowercase().contains(&q)
                {
                    println!("{}/{} ({})", m.provider, m.id, m.name);
                }
            }
        }
        CliAction::Run(opts) => {
            if opts.dump_config {
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let mut kernel = Kernel::new(Some(&lazybug_home()), Some(&cwd));
                let mode_id = opts.agent_mode.as_deref().unwrap_or("normal");
                if let Err(e) = kernel.boot(mode_id) {
                    eprintln!("Kernel boot failed: {e}");
                    std::process::exit(1);
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&kernel.dump_config_json()).unwrap_or_default()
                );
                return;
            }

            let json_mode = opts.mode.as_deref() == Some("json");
            let rpc_mode = opts.mode.as_deref() == Some("rpc");
            let initial_prompt = build_initial_prompt(&opts);
            let is_headless = rpc_mode || opts.print_mode || json_mode || initial_prompt.is_some();

            if is_headless {
                let mut session = open_session_with_opts(&opts);
                let telemetry = TelemetryRecorder::new();
                let mut bridge = PythonBridge::spawn(&python_exe, &python_dir)
                    .expect("failed to start lazybug Python bridge");
                let mut provider = opts.provider.clone().unwrap_or_else(|| "vibe".to_string());
                let mut model = opts
                    .model
                    .clone()
                    .unwrap_or_else(|| default_model_for(&mut bridge, &provider));
                if opts.yolo {
                    let _ = bridge.set_yolo(true);
                }
                if rpc_mode {
                    run_rpc_mode(&mut bridge, &mut session, &telemetry, &mut provider, &mut model);
                    return;
                }
                let prompt = initial_prompt.unwrap_or_default();
                let agent_mode = opts
                    .agent_mode
                    .as_deref()
                    .and_then(AgentMode::from_name)
                    .unwrap_or(AgentMode::Normal);
                let allowed_tools = opts
                    .allowed_tools
                    .or_else(pinned_tools)
                    .or_else(|| agent_mode.allowed_tools());
                let mut sys = build_system_prompt(
                    agent_mode,
                    if cfg!(windows) { "powershell" } else { "bash" },
                    &cwd_string(),
                    &self_repo_path(),
                    &[],
                    "",
                );
                if let Some(extra) = &opts.system_prompt_extra
                    && !extra.trim().is_empty()
                {
                    sys.push_str(&format!(
                        "\n\n<cli_instructions>\n{}\n</cli_instructions>",
                        extra.trim()
                    ));
                }
                let model_key = format!("{provider}/{model}");
                if let Some(note) = lazybug_tools::memory::MemoryRagStore::open_default()
                    .read_by_key(&format!("model:{model_key}"))
                {
                    append_model_profile(&mut sys, &model_key, &note);
                }
                let layered = load_layered_settings().0;
                let cfg = AgentConfig {
                    provider,
                    model,
                    system_prompt: Some(sys),
                    thinking_level: opts.thinking.unwrap_or_else(|| "medium".to_string()),
                    max_turns: 40,
                    allowed_tools,
                    mode_name: Some(agent_mode.name().to_string()),
                    codemode: layered
                        .get("codemode")
                        .cloned()
                        .unwrap_or_else(|| "off".to_string()),
                    output_store: Some(Arc::new(Mutex::new(lazybug_agent::OutputStore::new()))),
                    ..AgentConfig::default()
                };
                run_streaming_prompt(&mut bridge, &mut session, &telemetry, &cfg, &prompt, json_mode);
                return;
            }

            // Default: boot the Rust App Harness (Kernel + HostRuntime + Axum Webserver)
            let (layered, _) = load_layered_settings();
            let (provider, model) = resolve_initial_model_offline(
                opts.provider.as_deref(),
                opts.model.as_deref(),
                &layered,
            );
            let thinking = opts
                .thinking
                .clone()
                .or_else(|| layered.get("thinking").cloned())
                .unwrap_or_else(|| "medium".to_string());
            let mode = opts
                .agent_mode
                .clone()
                .or_else(|| layered.get("mode").cloned())
                .unwrap_or_else(|| "normal".to_string());
            let yolo = opts.yolo
                || layered
                    .get("yolo")
                    .is_some_and(|v| v == "true" || v == "1");

            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let sess_dir = opts
                .session_dir
                .as_ref()
                .map(PathBuf::from)
                .unwrap_or_else(sessions_dir);

            let host_cfg = HostConfig {
                python_exe,
                python_dir,
                sessions_dir: sess_dir,
                user_home: lazybug_home(),
                cwd,
                repo_name: current_repo_name(),
                git_branch: current_git_branch(),
                provider,
                model,
                thinking,
                mode,
                yolo,
                offline: opts.offline,
                web_dist_dir: opts.web_dist.map(PathBuf::from),
            };

            let runtime = match HostRuntime::new(host_cfg) {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("Failed to initialize lazybug host: {err}");
                    std::process::exit(1);
                }
            };

            let bind_host = opts.host.unwrap_or_else(|| "127.0.0.1".to_string());
            let bind_port = opts.port.unwrap_or(3080);
            let should_open = !opts.no_open;

            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("failed to build tokio runtime");

            if let Err(err) = rt.block_on(lazybug_host::serve(
                runtime,
                &bind_host,
                bind_port,
                move |addr| {
                    let url = format!("http://{addr}");
                    println!("lazybug App Harness listening at {url}");
                    println!("Shared home: {} (sessions, modes, extensions)", lazybug_home().display());
                    if should_open {
                        open_browser(&url);
                    }
                },
            )) {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
        CliAction::Help | CliAction::Version | CliAction::ExportOffline { .. } => {}
    }
}
