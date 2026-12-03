use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("plugin '{0}' not found")]
    PluginNotFound(String),
    #[error("mode '{0}' not found")]
    ModeNotFound(String),
    #[error("plugin '{plugin}' missing dependency '{dep}'")]
    MissingDependency { plugin: String, dep: String },
    #[error("plugin dependency cycle detected involving '{0}'")]
    DependencyCycle(String),
    #[error("plugin '{plugin}' failed to start: {message}")]
    PluginStartFailed { plugin: String, message: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PluginOrigin {
    Builtin,
    Rust,
    PythonExtension { path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PluginState {
    Registered,
    Active,
    Disabled,
    Failed { error: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginDescriptor {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    pub origin: PluginOrigin,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub dependencies: Vec<String>,
    pub enabled: bool,
    pub state: PluginState,
    #[serde(default)]
    pub config: Value,
}

#[derive(Debug, Default)]
pub struct KernelContext {
    pub services: BTreeMap<String, Value>,
    pub active_mode: String,
}

impl KernelContext {
    pub fn provide(&mut self, key: impl Into<String>, meta: Value) {
        self.services.insert(key.into(), meta);
    }

    pub fn revoke(&mut self, key: &str) {
        self.services.remove(key);
    }
}

pub trait Plugin: Send + Sync {
    fn descriptor(&self) -> PluginDescriptor;
    fn on_start(&mut self, _ctx: &mut KernelContext) -> Result<(), String> {
        Ok(())
    }
    fn on_stop(&mut self, _ctx: &mut KernelContext) {}
}

/// Declarative plugin wrapper for built-in services and Python extensions.
pub struct DeclarativePlugin {
    desc: PluginDescriptor,
}

impl DeclarativePlugin {
    pub fn builtin(
        id: impl Into<String>,
        name: impl Into<String>,
        description: impl Into<String>,
        capabilities: &[&str],
        dependencies: &[&str],
    ) -> Self {
        Self {
            desc: PluginDescriptor {
                id: id.into(),
                name: name.into(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                description: description.into(),
                origin: PluginOrigin::Builtin,
                capabilities: capabilities.iter().map(|s| (*s).to_string()).collect(),
                dependencies: dependencies.iter().map(|s| (*s).to_string()).collect(),
                enabled: true,
                state: PluginState::Registered,
                config: json!({}),
            },
        }
    }

    pub fn python_extension(id: impl Into<String>, path: impl Into<String>) -> Self {
        let id_str = id.into();
        let path_str = path.into();
        Self {
            desc: PluginDescriptor {
                id: format!("ext.{id_str}"),
                name: id_str,
                version: "ext".to_string(),
                description: format!("Python extension ({path_str})"),
                origin: PluginOrigin::PythonExtension { path: path_str },
                capabilities: vec!["python.extension".to_string()],
                dependencies: vec!["backbone.python".to_string()],
                enabled: true,
                state: PluginState::Registered,
                config: json!({}),
            },
        }
    }
}

impl Plugin for DeclarativePlugin {
    fn descriptor(&self) -> PluginDescriptor {
        self.desc.clone()
    }

    fn on_start(&mut self, ctx: &mut KernelContext) -> Result<(), String> {
        ctx.provide(
            self.desc.id.clone(),
            json!({
                "capabilities": self.desc.capabilities,
                "origin": self.desc.origin,
            }),
        );
        Ok(())
    }

    fn on_stop(&mut self, ctx: &mut KernelContext) {
        ctx.revoke(&self.desc.id);
    }
}

struct RegisteredPlugin {
    plugin: Box<dyn Plugin>,
    descriptor: PluginDescriptor,
}

#[derive(Default)]
pub struct PluginRegistry {
    entries: BTreeMap<String, RegisteredPlugin>,
    boot_order: Vec<String>,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers the standard lazybug built-in plugins (mirroring dsh-base + host).
    pub fn with_builtin_plugins() -> Self {
        let mut reg = Self::new();
        let builtins = [
            DeclarativePlugin::builtin(
                "backbone.python",
                "Python Backbone",
                "Providers (vibe, deepseek, agy), policy engine, web tools & Python extensions",
                &["llm.providers", "policy.guard", "tools.web", "extensions.python"],
                &[],
            ),
            DeclarativePlugin::builtin(
                "core.session",
                "Session DAG Store",
                "Append-only JSONL session DAG, branching, compaction & export",
                &["sessions.store", "sessions.export"],
                &[],
            ),
            DeclarativePlugin::builtin(
                "core.tools",
                "Tool Runtime",
                "File I/O, shell execution, grep/find, codemode & RAG memory",
                &["tools.fs", "tools.shell", "tools.codemode", "tools.memory"],
                &[],
            ),
            DeclarativePlugin::builtin(
                "core.mcp",
                "MCP Client",
                "Model Context Protocol external tool servers",
                &["tools.mcp"],
                &["core.tools"],
            ),
            DeclarativePlugin::builtin(
                "core.agent",
                "Agent Loop",
                "Turn/step loop, Headroom-lite compression, compaction & verification gate",
                &["agent.loop", "agent.compaction", "agent.verification"],
                &["backbone.python", "core.session", "core.tools"],
            ),
            DeclarativePlugin::builtin(
                "host.apiproxy",
                "API Proxy (4-Quadrant RPC)",
                "Channel-independent bidirectional RPC protocol (ClientRequest/ServerRequest)",
                &["rpc.unary", "rpc.downlink", "rpc.respond"],
                &["core.agent", "core.session"],
            ),
            DeclarativePlugin::builtin(
                "host.webserver",
                "Web Carrier (HTTP + WebSocket)",
                "Local Axum HTTP/WebSocket server & embedded React Web UI",
                &["carrier.http", "carrier.ws", "ui.web"],
                &["host.apiproxy"],
            ),
        ];
        for p in builtins {
            reg.register(Box::new(p));
        }
        reg
    }

    pub fn register(&mut self, plugin: Box<dyn Plugin>) {
        let descriptor = plugin.descriptor();
        self.entries.insert(
            descriptor.id.clone(),
            RegisteredPlugin { plugin, descriptor },
        );
    }

    /// Scans a directory for `*.py` Python extensions and registers them as plugins.
    pub fn discover_python_extensions(&mut self, dir: &Path) {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<_> = read_dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|e| e.to_str()) == Some("py")
                    && !p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .starts_with('_')
            })
            .collect();
        paths.sort();
        for path in paths {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let p = DeclarativePlugin::python_extension(stem, path.display().to_string());
                self.register(Box::new(p));
            }
        }
    }

    pub fn set_enabled(&mut self, id: &str, enabled: bool) -> Result<(), KernelError> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| KernelError::PluginNotFound(id.to_string()))?;
        entry.descriptor.enabled = enabled;
        if !enabled {
            entry.descriptor.state = PluginState::Disabled;
        }
        Ok(())
    }

    pub fn apply_config(&mut self, id: &str, config: Value) -> Result<(), KernelError> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| KernelError::PluginNotFound(id.to_string()))?;
        entry.descriptor.config = config;
        Ok(())
    }

    /// Computes topological boot order for enabled plugins.
    pub fn resolve_order(&self) -> Result<Vec<String>, KernelError> {
        let mut visited = HashSet::new();
        let mut visiting = HashSet::new();
        let mut order = Vec::new();

        fn visit(
            id: &str,
            entries: &BTreeMap<String, RegisteredPlugin>,
            visited: &mut HashSet<String>,
            visiting: &mut HashSet<String>,
            order: &mut Vec<String>,
        ) -> Result<(), KernelError> {
            if visited.contains(id) {
                return Ok(());
            }
            if !visiting.insert(id.to_string()) {
                return Err(KernelError::DependencyCycle(id.to_string()));
            }
            let entry = entries
                .get(id)
                .ok_or_else(|| KernelError::PluginNotFound(id.to_string()))?;
            if entry.descriptor.enabled {
                for dep in &entry.descriptor.dependencies {
                    if !entries.contains_key(dep) {
                        return Err(KernelError::MissingDependency {
                            plugin: id.to_string(),
                            dep: dep.clone(),
                        });
                    }
                    visit(dep, entries, visited, visiting, order)?;
                }
                order.push(id.to_string());
            }
            visiting.remove(id);
            visited.insert(id.to_string());
            Ok(())
        }

        for id in self.entries.keys() {
            visit(id, &self.entries, &mut visited, &mut visiting, &mut order)?;
        }
        Ok(order)
    }

    pub fn boot_all(&mut self, ctx: &mut KernelContext) -> Result<Vec<String>, KernelError> {
        let order = self.resolve_order()?;
        self.boot_order = order.clone();
        for id in &order {
            if let Some(entry) = self.entries.get_mut(id) {
                if !entry.descriptor.enabled {
                    entry.descriptor.state = PluginState::Disabled;
                    continue;
                }
                match entry.plugin.on_start(ctx) {
                    Ok(()) => entry.descriptor.state = PluginState::Active,
                    Err(err) => {
                        entry.descriptor.state = PluginState::Failed { error: err.clone() };
                        return Err(KernelError::PluginStartFailed {
                            plugin: id.clone(),
                            message: err,
                        });
                    }
                }
            }
        }
        for entry in self.entries.values_mut() {
            if !entry.descriptor.enabled {
                entry.descriptor.state = PluginState::Disabled;
            }
        }
        Ok(order)
    }

    pub fn stop_all(&mut self, ctx: &mut KernelContext) {
        let reverse_order: Vec<String> = self.boot_order.iter().rev().cloned().collect();
        for id in reverse_order {
            if let Some(entry) = self.entries.get_mut(&id)
                && entry.descriptor.state == PluginState::Active
            {
                entry.plugin.on_stop(ctx);
                entry.descriptor.state = PluginState::Registered;
            }
        }
    }

    pub fn descriptors(&self) -> Vec<PluginDescriptor> {
        self.entries.values().map(|e| e.descriptor.clone()).collect()
    }

    pub fn boot_order(&self) -> &[String] {
        &self.boot_order
    }
}
