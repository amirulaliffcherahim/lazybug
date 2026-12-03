#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use lazybug_host::{HostConfig, HostRuntime};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::WindowBuilder;
use wry::WebViewBuilder;

fn lazybug_home() -> PathBuf {
    if let Ok(dir) = std::env::var("LAZYBUG_HOME")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".lazybug")
}

fn resolve_python_dir(cwd: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("LAZYBUG_PYTHON_DIR") {
        return PathBuf::from(dir);
    }
    let cwd_py = cwd.join("python");
    if cwd_py.exists() {
        return cwd_py;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("python"))
        .unwrap_or(cwd_py)
}

fn resolve_python_exe(python_dir: &Path) -> String {
    let venv_win = python_dir.join(".venv").join("Scripts").join("python.exe");
    if venv_win.exists() {
        return venv_win.to_string_lossy().to_string();
    }
    let venv_unix = python_dir.join(".venv").join("bin").join("python");
    if venv_unix.exists() {
        return venv_unix.to_string_lossy().to_string();
    }
    "python".to_string()
}

fn resolve_web_dist(cwd: &Path) -> Option<PathBuf> {
    let cwd_dist = cwd.join("web").join("dist");
    if cwd_dist.join("index.html").exists() {
        return Some(cwd_dist);
    }
    let manifest_dist = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("web").join("dist"));
    if let Some(d) = manifest_dist
        && d.join("index.html").exists()
    {
        return Some(d);
    }
    None
}

fn read_settings(path: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return out;
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) else {
        return out;
    };
    for (k, v) in map {
        let val = match v {
            Value::String(s) => s,
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            _ => continue,
        };
        out.insert(k, val);
    }
    out
}

fn current_git_branch() -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let b = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if b.is_empty() { None } else { Some(b) }
}

fn current_repo_name(cwd: &Path) -> String {
    if let Ok(out) = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
        && out.status.success()
    {
        let root = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if let Some(name) = Path::new(&root).file_name().and_then(|s| s.to_str())
            && !name.is_empty()
        {
            return name.to_string();
        }
    }
    cwd.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("lazybug")
        .to_string()
}

fn main() {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let home = lazybug_home();

    // Load shared user + project settings.
    let mut settings = read_settings(&home.join("settings.json"));
    for (k, v) in read_settings(&cwd.join(".lazybug").join("settings.json")) {
        settings.insert(k, v);
    }

    let provider = settings
        .get("provider")
        .cloned()
        .unwrap_or_else(|| "vibe".to_string());
    let model = settings.get("model").cloned().unwrap_or_default();
    let thinking = settings
        .get("thinking")
        .cloned()
        .unwrap_or_else(|| "medium".to_string());
    let mode = settings
        .get("mode")
        .cloned()
        .unwrap_or_else(|| "normal".to_string());
    let yolo = settings
        .get("yolo")
        .is_some_and(|v| v == "true" || v == "1");

    let python_dir = resolve_python_dir(&cwd);
    let python_exe = resolve_python_exe(&python_dir);
    let web_dist_dir = resolve_web_dist(&cwd);

    let host_cfg = HostConfig {
        python_exe,
        python_dir,
        sessions_dir: home.join("sessions"),
        user_home: home,
        cwd: cwd.clone(),
        repo_name: current_repo_name(&cwd),
        git_branch: current_git_branch(),
        provider,
        model,
        thinking,
        mode,
        yolo,
        offline: false,
        web_dist_dir,
    };

    let runtime = HostRuntime::new(host_cfg).expect("failed to initialize lazybug host runtime");

    // Boot private local Host on OS-assigned port (127.0.0.1:0), mirroring dsh Desktop Host.
    let (addr_tx, addr_rx) = mpsc::channel::<Result<SocketAddr, String>>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let tx_bound = addr_tx.clone();
        let res = rt.block_on(lazybug_host::serve(runtime, "127.0.0.1", 0, move |addr| {
            let _ = tx_bound.send(Ok(addr));
        }));
        if let Err(e) = res {
            let _ = addr_tx.send(Err(e));
        }
    });

    let addr = addr_rx
        .recv()
        .expect("host thread exited before binding")
        .expect("host failed to bind");
    let url = format!("http://{addr}");

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("lazybug — App Harness")
        .with_inner_size(LogicalSize::new(1320.0, 860.0))
        .with_min_inner_size(LogicalSize::new(900.0, 600.0))
        .build(&event_loop)
        .expect("failed to create desktop window");

    let _webview = WebViewBuilder::new()
        .with_url(&url)
        .with_background_color((11, 14, 20, 255))
        .with_devtools(cfg!(debug_assertions))
        .build(&window)
        .expect("failed to initialize native webview");

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
    });
}
