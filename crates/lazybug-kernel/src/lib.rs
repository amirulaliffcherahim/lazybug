pub mod events;
pub mod mode;
pub mod plugin;

pub use events::KernelEvent;
pub use mode::{ModePluginPatch, ModeProfile, ModeRegistry, ModeWorkflowInfo};
pub use plugin::{
    DeclarativePlugin, KernelContext, KernelError, Plugin, PluginDescriptor, PluginOrigin,
    PluginRegistry, PluginState,
};

use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct ResolvedComposition {
    pub active_mode: ModeProfile,
    pub boot_order: Vec<String>,
    pub plugins: Vec<PluginDescriptor>,
    pub services: Vec<String>,
}

/// Core runtime kernel uniting Mode (= Profile) composition and Plugin/Extension lifecycle.
/// Shares modes (`~/.lazybug/modes`), extensions (`~/.lazybug/extensions`), and plugin state
/// (`~/.lazybug/plugins.json`) across all lazybug app and TUI installs on the same device.
pub struct Kernel {
    pub modes: ModeRegistry,
    pub plugins: PluginRegistry,
    pub ctx: KernelContext,
    pub active_mode_id: String,
    user_home: Option<PathBuf>,
}

impl Kernel {
    pub fn new(user_home: Option<&Path>, project_root: Option<&Path>) -> Self {
        let mut modes = ModeRegistry::with_builtins();
        let mut plugins = PluginRegistry::with_builtin_plugins();

        if let Some(home) = user_home {
            modes.load_layer_dir(&home.join("modes"), "user");
            plugins.discover_python_extensions(&home.join("extensions"));
            // Apply shared plugin enable/disable overrides from ~/.lazybug/plugins.json.
            if let Ok(raw) = fs::read_to_string(home.join("plugins.json"))
                && let Ok(map) = serde_json::from_str::<BTreeMap<String, bool>>(&raw)
            {
                for (id, enabled) in map {
                    let _ = plugins.set_enabled(&id, enabled);
                }
            }
        }
        if let Some(root) = project_root {
            let dot = root.join(".lazybug");
            modes.load_layer_dir(&dot.join("modes"), "project");
            plugins.discover_python_extensions(&dot.join("extensions"));
        }

        Self {
            modes,
            plugins,
            ctx: KernelContext::default(),
            active_mode_id: "normal".to_string(),
            user_home: user_home.map(Path::to_path_buf),
        }
    }

    /// Boots the kernel with the chosen mode (= profile), applying mode plugin patches
    /// and starting all enabled plugins in topological dependency order.
    pub fn boot(&mut self, mode_id: &str) -> Result<ResolvedComposition, KernelError> {
        let mode = self
            .modes
            .get(mode_id)
            .ok_or_else(|| KernelError::ModeNotFound(mode_id.to_string()))?
            .clone();

        for patch in &mode.plugin_patches {
            if let Some(enabled) = patch.enabled {
                let _ = self.plugins.set_enabled(&patch.plugin_id, enabled);
            }
            if let Some(cfg) = &patch.config {
                let _ = self.plugins.apply_config(&patch.plugin_id, cfg.clone());
            }
        }

        self.active_mode_id = mode.id.clone();
        self.ctx.active_mode = mode.id.clone();
        self.plugins.boot_all(&mut self.ctx)?;
        Ok(self.dump_config())
    }

    pub fn switch_mode(&mut self, mode_id: &str) -> Result<ModeProfile, KernelError> {
        let mode = self
            .modes
            .get(mode_id)
            .ok_or_else(|| KernelError::ModeNotFound(mode_id.to_string()))?
            .clone();
        self.active_mode_id = mode.id.clone();
        self.ctx.active_mode = mode.id.clone();
        Ok(mode)
    }

    pub fn active_mode(&self) -> ModeProfile {
        self.modes
            .get(&self.active_mode_id)
            .cloned()
            .unwrap_or_else(|| ModeProfile::from_builtin(lazybug_agent::AgentMode::Normal))
    }

    pub fn set_plugin_enabled(
        &mut self,
        plugin_id: &str,
        enabled: bool,
    ) -> Result<PluginDescriptor, KernelError> {
        self.plugins.set_enabled(plugin_id, enabled)?;
        self.plugins.stop_all(&mut self.ctx);
        self.plugins.boot_all(&mut self.ctx)?;
        if let Some(ref home) = self.user_home {
            let _ = fs::create_dir_all(home);
            let state_map: BTreeMap<String, bool> = self
                .plugins
                .descriptors()
                .into_iter()
                .map(|d| (d.id, d.enabled))
                .collect();
            if let Ok(json_str) = serde_json::to_string_pretty(&state_map) {
                let _ = fs::write(home.join("plugins.json"), json_str);
            }
        }
        self.plugins
            .descriptors()
            .into_iter()
            .find(|p| p.id == plugin_id)
            .ok_or_else(|| KernelError::PluginNotFound(plugin_id.to_string()))
    }

    pub fn dump_config(&self) -> ResolvedComposition {
        ResolvedComposition {
            active_mode: self.active_mode(),
            boot_order: self.plugins.boot_order().to_vec(),
            plugins: self.plugins.descriptors(),
            services: self.ctx.services.keys().cloned().collect(),
        }
    }

    pub fn dump_config_json(&self) -> Value {
        json!(self.dump_config())
    }

    pub fn shutdown(&mut self) {
        self.plugins.stop_all(&mut self.ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boots_builtins_in_dependency_order() {
        let mut kernel = Kernel::new(None, None);
        let comp = kernel.boot("normal").expect("boot succeeds");
        assert_eq!(comp.active_mode.id, "normal");
        let idx = |name: &str| {
            comp.boot_order
                .iter()
                .position(|id| id == name)
                .unwrap_or(usize::MAX)
        };
        assert!(idx("backbone.python") < idx("core.agent"));
        assert!(idx("core.session") < idx("core.agent"));
        assert!(idx("core.agent") < idx("host.apiproxy"));
        assert!(idx("host.apiproxy") < idx("host.webserver"));
        assert!(comp.services.contains(&"host.webserver".to_string()));
    }

    #[test]
    fn switches_modes_and_toggles_plugins() {
        let mut kernel = Kernel::new(None, None);
        kernel.boot("plan").expect("boot plan");
        assert_eq!(kernel.active_mode().id, "plan");

        let switched = kernel.switch_mode("cyber").expect("switch cyber");
        assert_eq!(switched.id, "cyber");

        let disabled = kernel
            .set_plugin_enabled("core.mcp", false)
            .expect("disable mcp");
        assert!(!disabled.enabled);
        assert_eq!(disabled.state, PluginState::Disabled);
    }

    #[test]
    fn rejects_unknown_mode() {
        let mut kernel = Kernel::new(None, None);
        let err = kernel.boot("nonexistent-mode").unwrap_err();
        assert!(matches!(err, KernelError::ModeNotFound(_)));
    }
}
