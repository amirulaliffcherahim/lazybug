use lazybug_agent::{ALL_MODES, AgentMode, ModeSpec, parse_mode_markdown};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeWorkflowInfo {
    pub id: String,
    pub label: String,
    pub description: String,
    pub prompt_template: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModePluginPatch {
    pub plugin_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<Value>,
}

/// Mode (= DeepSeek Harness Profile) — defines the active composition layer:
/// system prompt contract, tool allowlist, default model/thinking, workflows,
/// and plugin/extension patches.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeProfile {
    pub id: String,
    pub label: String,
    pub description: String,
    pub scope: String,
    pub surface: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_thinking: Option<String>,
    #[serde(default)]
    pub system_prompt_extra: String,
    #[serde(default)]
    pub workflows: Vec<ModeWorkflowInfo>,
    #[serde(default)]
    pub plugin_patches: Vec<ModePluginPatch>,
    #[serde(skip)]
    pub builtin_mode: Option<AgentMode>,
    #[serde(skip)]
    pub spec: Option<ModeSpec>,
}

impl ModeProfile {
    pub fn from_builtin(mode: AgentMode) -> Self {
        let workflows = mode
            .workflows()
            .iter()
            .map(|w| ModeWorkflowInfo {
                id: w.id.to_string(),
                label: w.label.to_string(),
                description: w.description.to_string(),
                prompt_template: w.prompt_template.to_string(),
            })
            .collect();
        let allowed_tools = mode
            .allowed_tools()
            .map(|list| list.iter().map(|s| (*s).to_string()).collect());
        Self {
            id: mode.name().to_string(),
            label: mode.name().to_string(),
            description: mode.description().to_string(),
            scope: "builtin".to_string(),
            surface: "web".to_string(),
            allowed_tools,
            default_model: None,
            default_thinking: None,
            system_prompt_extra: String::new(),
            workflows,
            plugin_patches: Vec::new(),
            builtin_mode: Some(mode),
            spec: None,
        }
    }

    pub fn from_mode_spec(spec: ModeSpec, scope: &str) -> Self {
        let allowed_tools = spec.resolve_allowed_tools();
        let plugin_patches = spec
            .extensions
            .iter()
            .map(|ext| ModePluginPatch {
                plugin_id: format!("ext.{ext}"),
                enabled: Some(true),
                config: None,
            })
            .collect();
        Self {
            id: spec.id.clone(),
            label: spec.id.clone(),
            description: spec.description.clone(),
            scope: scope.to_string(),
            surface: "web".to_string(),
            allowed_tools,
            default_model: spec.model.clone(),
            default_thinking: spec.thinking.clone(),
            system_prompt_extra: spec.body.clone(),
            workflows: Vec::new(),
            plugin_patches,
            builtin_mode: spec.builtin,
            spec: Some(spec),
        }
    }
}

#[derive(Default)]
pub struct ModeRegistry {
    modes: BTreeMap<String, ModeProfile>,
}

impl ModeRegistry {
    pub fn with_builtins() -> Self {
        let mut reg = Self::default();
        for &m in ALL_MODES {
            let profile = ModeProfile::from_builtin(m);
            reg.modes.insert(profile.id.clone(), profile);
        }
        reg
    }

    /// Loads custom `.md` mode profiles from a directory (user or project layer).
    /// Higher-precedence layers override earlier ones by mode id.
    pub fn load_layer_dir(&mut self, dir: &Path, scope: &str) {
        let Ok(read_dir) = fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<_> = read_dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md"))
            .collect();
        paths.sort();
        for path in paths {
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let fallback_id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom");
            let spec = parse_mode_markdown(fallback_id, &raw);
            let profile = ModeProfile::from_mode_spec(spec, scope);
            self.modes.insert(profile.id.clone(), profile);
        }
    }

    pub fn register(&mut self, profile: ModeProfile) {
        self.modes.insert(profile.id.clone(), profile);
    }

    pub fn get(&self, id: &str) -> Option<&ModeProfile> {
        self.modes.get(id)
    }

    pub fn list(&self) -> Vec<ModeProfile> {
        // Keep built-in modes in canonical order first, then custom modes alphabetically.
        let mut out = Vec::new();
        for &m in ALL_MODES {
            if let Some(p) = self.modes.get(m.name()) {
                out.push(p.clone());
            }
        }
        for (id, p) in &self.modes {
            if !ALL_MODES.iter().any(|m| m.name() == id) {
                out.push(p.clone());
            }
        }
        out
    }
}
