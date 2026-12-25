//! Declarative `capabilities.toml` policy parser and FIDES-Lite dynamic session taint guard.
//!
//! - [`CapabilitiesConfig`] / [`parse_capabilities_toml`]: fail-closed capability matrix
//!   controlling per-package and global sensitive actions.
//! - [`TaintLabel`] / [`TaintTracker`] / [`evaluate_taint_policy`]: FIDES-Lite monotonic
//!   session taint tracking that blocks external exfiltration/share/clipboard/network actions
//!   once untrusted or sensitive data has been observed (unless explicitly allowlisted),
//!   returning structured `TAINT_POLICY_BLOCKED` decisions.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

/// Granular device/app action capability governed by `capabilities.toml` and FIDES-Lite.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionCapability {
    Observe,
    Read,
    Tap,
    TypeText,
    LaunchApp,
    ClipboardRead,
    ClipboardWrite,
    ShareExternal,
    NetworkEgress,
    FilePush,
    FilePull,
    FillSecret,
    ShellExec,
    SystemSettings,
    Custom(String),
}

impl ActionCapability {
    /// Parse a capability name from `capabilities.toml` or tool dispatch.
    pub fn parse(raw: &str) -> Self {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "observe" | "screenshot" => Self::Observe,
            "read" | "read_tree" | "ax" | "find" => Self::Read,
            "tap" | "double_tap" | "long_press" | "swipe" | "scroll" | "drag" | "pinch" => {
                Self::Tap
            }
            "type_text" | "type" | "fill" => Self::TypeText,
            "launch_app" | "launch" | "terminate_app" => Self::LaunchApp,
            "clipboard_read" => Self::ClipboardRead,
            "clipboard_write" | "clipboard" | "copy" => Self::ClipboardWrite,
            "share_external" | "share" | "export" => Self::ShareExternal,
            "network_egress" | "network" | "http" | "upload" => Self::NetworkEgress,
            "file_push" | "push" | "push_file" => Self::FilePush,
            "file_pull" | "pull" | "pull_file" => Self::FilePull,
            "fill_secret" | "secret" => Self::FillSecret,
            "shell_exec" | "shell" => Self::ShellExec,
            "system_settings" | "settings" | "dnd" | "vdisplay" => Self::SystemSettings,
            other => Self::Custom(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Observe => "observe",
            Self::Read => "read",
            Self::Tap => "tap",
            Self::TypeText => "type_text",
            Self::LaunchApp => "launch_app",
            Self::ClipboardRead => "clipboard_read",
            Self::ClipboardWrite => "clipboard_write",
            Self::ShareExternal => "share_external",
            Self::NetworkEgress => "network_egress",
            Self::FilePush => "file_push",
            Self::FilePull => "file_pull",
            Self::FillSecret => "fill_secret",
            Self::ShellExec => "shell_exec",
            Self::SystemSettings => "system_settings",
            Self::Custom(s) => s.as_str(),
        }
    }

    /// Returns `true` for sensitive capabilities that fail closed by default when undeclared.
    pub fn is_sensitive(&self) -> bool {
        matches!(
            self,
            Self::ClipboardRead
                | Self::ClipboardWrite
                | Self::ShareExternal
                | Self::NetworkEgress
                | Self::FilePush
                | Self::FilePull
                | Self::FillSecret
                | Self::ShellExec
                | Self::SystemSettings
                | Self::Custom(_)
        )
    }

    /// Returns `true` for external exfiltration/egress sinks gated by FIDES-Lite taint policy.
    pub fn is_exfiltration_sink(&self) -> bool {
        matches!(
            self,
            Self::ClipboardWrite
                | Self::ShareExternal
                | Self::NetworkEgress
                | Self::FilePull
                | Self::FilePush
                | Self::ShellExec
        )
    }
}

/// Per-package capability declaration inside `capabilities.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PackageCapabilityRule {
    /// Exact Android package name (e.g. `com.android.settings`) or prefix wildcard (`com.corp.*`).
    pub package: String,
    #[serde(default)]
    pub allow: Vec<ActionCapability>,
    #[serde(default)]
    pub deny: Vec<ActionCapability>,
    /// Sensitive egress actions explicitly allowlisted even when the session carries taint.
    #[serde(default)]
    pub allow_tainted_actions: Vec<ActionCapability>,
}

impl PackageCapabilityRule {
    pub fn matches_package(&self, pkg: &str) -> bool {
        let pat = self.package.trim();
        let target = pkg.trim();
        if pat.is_empty() || target.is_empty() {
            return false;
        }
        if pat == "*" {
            return true;
        }
        if let Some(prefix) = pat.strip_suffix('*') {
            target.starts_with(prefix)
        } else {
            target == pat
        }
    }
}

/// Parsed declarative `capabilities.toml` policy (fail-closed for undeclared sensitive actions).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilitiesConfig {
    pub default_deny_sensitive: bool,
    #[serde(default)]
    pub global_allow: Vec<ActionCapability>,
    #[serde(default)]
    pub global_deny: Vec<ActionCapability>,
    #[serde(default)]
    pub packages: Vec<PackageCapabilityRule>,
}

impl Default for CapabilitiesConfig {
    fn default() -> Self {
        Self {
            default_deny_sensitive: true,
            global_allow: Vec::new(),
            global_deny: Vec::new(),
            packages: Vec::new(),
        }
    }
}

/// Structured evaluation outcome from [`CapabilitiesConfig::evaluate_action`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityDecision {
    pub allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_rule: Option<String>,
}

impl CapabilitiesConfig {
    /// Evaluate whether `action` is permitted on `package` under this capability policy.
    ///
    /// Precedence (fail-closed):
    /// 1. Global deny -> DENY (`CAPABILITY_DENIED`).
    /// 2. Matching package deny -> DENY (`CAPABILITY_DENIED`).
    /// 3. Matching package allow -> ALLOW.
    /// 4. Global allow -> ALLOW.
    /// 5. Undeclared sensitive action with `default_deny_sensitive == true` -> DENY (`CAPABILITY_DENIED`).
    /// 6. Non-sensitive undeclared action -> ALLOW.
    pub fn evaluate_action(
        &self,
        package: Option<&str>,
        action: &ActionCapability,
    ) -> CapabilityDecision {
        if self.global_deny.contains(action) {
            return CapabilityDecision {
                allowed: false,
                code: Some("CAPABILITY_DENIED".into()),
                reason: format!(
                    "Action '{}' is explicitly denied by global capabilities policy.",
                    action.as_str()
                ),
                matched_rule: Some("global.deny".into()),
            };
        }

        let pkg = package.map(str::trim).filter(|s| !s.is_empty());
        if let Some(pkg_name) = pkg {
            for rule in &self.packages {
                if rule.matches_package(pkg_name) && rule.deny.contains(action) {
                    return CapabilityDecision {
                        allowed: false,
                        code: Some("CAPABILITY_DENIED".into()),
                        reason: format!(
                            "Action '{}' is explicitly denied for package '{}' by rule '{}'.",
                            action.as_str(),
                            pkg_name,
                            rule.package
                        ),
                        matched_rule: Some(format!("package:{}:deny", rule.package)),
                    };
                }
            }
            for rule in &self.packages {
                if rule.matches_package(pkg_name) && rule.allow.contains(action) {
                    return CapabilityDecision {
                        allowed: true,
                        code: None,
                        reason: format!(
                            "Action '{}' allowed for package '{}' by rule '{}'.",
                            action.as_str(),
                            pkg_name,
                            rule.package
                        ),
                        matched_rule: Some(format!("package:{}:allow", rule.package)),
                    };
                }
            }
        }

        if self.global_allow.contains(action) {
            return CapabilityDecision {
                allowed: true,
                code: None,
                reason: format!(
                    "Action '{}' allowed by global capabilities policy.",
                    action.as_str()
                ),
                matched_rule: Some("global.allow".into()),
            };
        }

        if self.default_deny_sensitive && action.is_sensitive() {
            return CapabilityDecision {
                allowed: false,
                code: Some("CAPABILITY_DENIED".into()),
                reason: format!(
                    "Sensitive action '{}' is not declared in capabilities.toml (fail-closed default deny).",
                    action.as_str()
                ),
                matched_rule: Some("default_deny_sensitive".into()),
            };
        }

        CapabilityDecision {
            allowed: true,
            code: None,
            reason: format!(
                "Non-sensitive action '{}' allowed by default.",
                action.as_str()
            ),
            matched_rule: None,
        }
    }

    /// Returns `true` when `action` is explicitly allowlisted for tainted sessions on `package`.
    pub fn is_tainted_action_allowlisted(
        &self,
        package: Option<&str>,
        action: &ActionCapability,
    ) -> bool {
        let Some(pkg) = package.map(str::trim).filter(|s| !s.is_empty()) else {
            return false;
        };
        self.packages
            .iter()
            .any(|rule| rule.matches_package(pkg) && rule.allow_tainted_actions.contains(action))
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '#' => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_toml_string_literal(raw: &str, line_no: usize) -> CoreResult<String> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        return Err(CoreError::coded(
                            "INVALID_CAPABILITIES_TOML",
                            format!("Line {line_no}: unsupported escape '\\{other}'."),
                        ));
                    }
                    None => {
                        return Err(CoreError::coded(
                            "INVALID_CAPABILITIES_TOML",
                            format!("Line {line_no}: trailing backslash in string."),
                        ));
                    }
                }
            } else {
                out.push(c);
            }
        }
        return Ok(out);
    }
    if let Some(inner) = s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Ok(inner.to_string());
    }
    Err(CoreError::coded(
        "INVALID_CAPABILITIES_TOML",
        format!("Line {line_no}: expected quoted TOML string, got '{s}'."),
    ))
}

fn parse_toml_string_array(raw: &str, line_no: usize) -> CoreResult<Vec<String>> {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('[').and_then(|x| x.strip_suffix(']')) else {
        return Err(CoreError::coded(
            "INVALID_CAPABILITIES_TOML",
            format!("Line {line_no}: expected TOML array `[...]`, got '{trimmed}'."),
        ));
    };
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for ch in inner.chars() {
        if in_double {
            current.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            current.push(ch);
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_double = true;
                current.push(ch);
            }
            '\'' => {
                in_single = true;
                current.push(ch);
            }
            ',' => {
                let tok = current.trim();
                if !tok.is_empty() {
                    items.push(parse_toml_string_literal(tok, line_no)?);
                }
                current.clear();
            }
            _ => current.push(ch),
        }
    }
    if in_double || in_single {
        return Err(CoreError::coded(
            "INVALID_CAPABILITIES_TOML",
            format!("Line {line_no}: unterminated string inside array."),
        ));
    }
    let tail = current.trim();
    if !tail.is_empty() {
        items.push(parse_toml_string_literal(tail, line_no)?);
    }
    Ok(items)
}

fn parse_toml_bool(raw: &str, line_no: usize) -> CoreResult<bool> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(CoreError::coded(
            "INVALID_CAPABILITIES_TOML",
            format!("Line {line_no}: expected boolean true/false, got '{other}'."),
        )),
    }
}

/// Pure-Rust parser for declarative `capabilities.toml` files.
///
/// Supports `[defaults]` / `[global]` tables, `[[package]]` / `[[packages]]` array tables,
/// and `[packages."com.example.app"]` named tables. Fails closed with `INVALID_CAPABILITIES_TOML`
/// on malformed syntax or unknown top-level keys.
pub fn parse_capabilities_toml(input: &str) -> CoreResult<CapabilitiesConfig> {
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Section {
        Root,
        Defaults,
        Global,
        Package(usize),
    }

    let mut cfg = CapabilitiesConfig::default();
    let mut section = Section::Root;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with("[[") && line.ends_with("]]") {
            let header = line[2..line.len() - 2].trim();
            if header == "package" || header == "packages" {
                cfg.packages.push(PackageCapabilityRule::default());
                section = Section::Package(cfg.packages.len() - 1);
                continue;
            }
            return Err(CoreError::coded(
                "INVALID_CAPABILITIES_TOML",
                format!("Line {line_no}: unknown array table `[[{header}]]`."),
            ));
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            if header == "defaults" {
                section = Section::Defaults;
                continue;
            }
            if header == "global" {
                section = Section::Global;
                continue;
            }
            if let Some(rest) = header
                .strip_prefix("packages.")
                .or_else(|| header.strip_prefix("package."))
            {
                let pkg_name = if rest.starts_with('"') || rest.starts_with('\'') {
                    parse_toml_string_literal(rest, line_no)?
                } else {
                    rest.trim().to_string()
                };
                if pkg_name.is_empty() {
                    return Err(CoreError::coded(
                        "INVALID_CAPABILITIES_TOML",
                        format!("Line {line_no}: empty package name in table header."),
                    ));
                }
                cfg.packages.push(PackageCapabilityRule {
                    package: pkg_name,
                    ..Default::default()
                });
                section = Section::Package(cfg.packages.len() - 1);
                continue;
            }
            return Err(CoreError::coded(
                "INVALID_CAPABILITIES_TOML",
                format!("Line {line_no}: unknown table header `[{header}]`."),
            ));
        }

        let Some((key_raw, val_raw)) = line.split_once('=') else {
            return Err(CoreError::coded(
                "INVALID_CAPABILITIES_TOML",
                format!("Line {line_no}: expected `key = value`, got '{line}'."),
            ));
        };
        let key = key_raw.trim();
        let val = val_raw.trim();

        match section {
            Section::Root | Section::Defaults | Section::Global => match key {
                "default_deny_sensitive" => {
                    cfg.default_deny_sensitive = parse_toml_bool(val, line_no)?;
                }
                "allow" | "global_allow" => {
                    cfg.global_allow = parse_toml_string_array(val, line_no)?
                        .into_iter()
                        .map(|s| ActionCapability::parse(&s))
                        .collect();
                }
                "deny" | "global_deny" => {
                    cfg.global_deny = parse_toml_string_array(val, line_no)?
                        .into_iter()
                        .map(|s| ActionCapability::parse(&s))
                        .collect();
                }
                other => {
                    return Err(CoreError::coded(
                        "INVALID_CAPABILITIES_TOML",
                        format!(
                            "Line {line_no}: unknown key '{other}' in global/defaults section."
                        ),
                    ));
                }
            },
            Section::Package(pkg_idx) => {
                let rule = &mut cfg.packages[pkg_idx];
                match key {
                    "package" | "name" => {
                        rule.package = parse_toml_string_literal(val, line_no)?;
                    }
                    "allow" => {
                        rule.allow = parse_toml_string_array(val, line_no)?
                            .into_iter()
                            .map(|s| ActionCapability::parse(&s))
                            .collect();
                    }
                    "deny" => {
                        rule.deny = parse_toml_string_array(val, line_no)?
                            .into_iter()
                            .map(|s| ActionCapability::parse(&s))
                            .collect();
                    }
                    "allow_tainted_actions" => {
                        rule.allow_tainted_actions = parse_toml_string_array(val, line_no)?
                            .into_iter()
                            .map(|s| ActionCapability::parse(&s))
                            .collect();
                    }
                    other => {
                        return Err(CoreError::coded(
                            "INVALID_CAPABILITIES_TOML",
                            format!("Line {line_no}: unknown key '{other}' in package rule."),
                        ));
                    }
                }
            }
        }
    }

    for (i, rule) in cfg.packages.iter().enumerate() {
        if rule.package.trim().is_empty() {
            return Err(CoreError::coded(
                "INVALID_CAPABILITIES_TOML",
                format!("Package rule #{i} is missing a non-empty `package` name."),
            ));
        }
    }

    Ok(cfg)
}

// ---------------------------------------------------------------------------
// FIDES-Lite dynamic session taint guard
// ---------------------------------------------------------------------------

/// FIDES-Lite information-flow taint label accumulated monotonically per session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaintLabel {
    /// Any untrusted screen content (notifications, chat messages, unknown app labels).
    UntrustedScreen,
    /// External web page or WebView content (high prompt-injection surface).
    ExternalWebContent,
    /// Personally identifiable information observed in screen text/AX.
    PiiObserved,
    /// One-time passcode / verification code observed in screen text/notifications.
    OtpObserved,
    /// Password, PIN, or secret entry field observed in foreground UI.
    SecretField,
}

impl TaintLabel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UntrustedScreen => "untrusted_screen",
            Self::ExternalWebContent => "external_web_content",
            Self::PiiObserved => "pii_observed",
            Self::OtpObserved => "otp_observed",
            Self::SecretField => "secret_field",
        }
    }

    pub const fn severity_rank(self) -> u8 {
        match self {
            Self::UntrustedScreen => 1,
            Self::ExternalWebContent => 2,
            Self::PiiObserved => 3,
            Self::OtpObserved => 4,
            Self::SecretField => 5,
        }
    }

    /// Labels whose escalation warrants wiping persistent QuickJS REPL heap state.
    pub const fn requires_repl_wipe(self) -> bool {
        matches!(
            self,
            Self::ExternalWebContent | Self::PiiObserved | Self::OtpObserved | Self::SecretField
        )
    }
}

/// Audit event recorded whenever a new [`TaintLabel`] is accumulated in a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintEvent {
    pub label: TaintLabel,
    pub source: String,
    pub timestamp_ms: u64,
    pub generation: u64,
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Default)]
struct FidesTaintInner {
    session_id: String,
    labels: BTreeSet<TaintLabel>,
    generation: u64,
    sensitive_generation: u64,
    origin_package: Option<String>,
    events: Vec<TaintEvent>,
}

/// FIDES-Lite dynamic session taint tracker with monotonic label accumulation.
///
/// Labels can ONLY accumulate during a session; they are never individually removed and
/// can only be cleared by [`TaintTracker::reset_on_clean_session_restart`].
#[derive(Debug)]
pub struct TaintTracker {
    inner: Mutex<FidesTaintInner>,
}

impl Default for TaintTracker {
    fn default() -> Self {
        Self::new("default")
    }
}

impl TaintTracker {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            inner: Mutex::new(FidesTaintInner {
                session_id: session_id.into(),
                ..Default::default()
            }),
        }
    }

    /// Monotonically add `label` to the active session. Returns `true` if the label was newly added.
    pub fn add_label(
        &self,
        label: TaintLabel,
        source: impl Into<String>,
        package: Option<&str>,
    ) -> bool {
        let mut st = self.inner.lock().unwrap();
        let inserted = st.labels.insert(label);
        if inserted {
            st.generation = st.generation.saturating_add(1);
            if label.requires_repl_wipe() {
                st.sensitive_generation = st.sensitive_generation.saturating_add(1);
            }
            if st.origin_package.is_none() {
                st.origin_package = package
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
            }
            let generation = st.generation;
            st.events.push(TaintEvent {
                label,
                source: source.into(),
                timestamp_ms: now_epoch_ms(),
                generation,
            });
        }
        inserted
    }

    /// Add multiple labels monotonically. Returns the number of newly added labels.
    pub fn add_labels(
        &self,
        labels: impl IntoIterator<Item = TaintLabel>,
        source: &str,
        package: Option<&str>,
    ) -> usize {
        let mut added = 0usize;
        for label in labels {
            if self.add_label(label, source, package) {
                added += 1;
            }
        }
        added
    }

    /// Snapshot all currently accumulated taint labels.
    pub fn labels(&self) -> Vec<TaintLabel> {
        self.inner.lock().unwrap().labels.iter().copied().collect()
    }

    pub fn is_tainted(&self) -> bool {
        !self.inner.lock().unwrap().labels.is_empty()
    }

    pub fn has_label(&self, label: TaintLabel) -> bool {
        self.inner.lock().unwrap().labels.contains(&label)
    }

    pub fn generation(&self) -> u64 {
        self.inner.lock().unwrap().generation
    }

    /// Monotonic counter incremented whenever a high-sensitivity taint label is newly acquired.
    pub fn sensitive_generation(&self) -> u64 {
        self.inner.lock().unwrap().sensitive_generation
    }

    pub fn session_id(&self) -> String {
        self.inner.lock().unwrap().session_id.clone()
    }

    pub fn origin_package(&self) -> Option<String> {
        self.inner.lock().unwrap().origin_package.clone()
    }

    pub fn events(&self) -> Vec<TaintEvent> {
        self.inner.lock().unwrap().events.clone()
    }

    /// Reset accumulated taint labels ONLY on a clean session restart with a new session ID.
    pub fn reset_on_clean_session_restart(&self, new_session_id: impl Into<String>) {
        let mut st = self.inner.lock().unwrap();
        st.session_id = new_session_id.into();
        st.labels.clear();
        st.origin_package = None;
        st.events.clear();
        st.generation = st.generation.saturating_add(1);
    }
}

/// Structured FIDES-Lite policy decision returned by [`evaluate_taint_policy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintPolicyDecision {
    pub allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub reason: String,
    pub action: String,
    #[serde(default)]
    pub active_labels: Vec<TaintLabel>,
}

impl TaintPolicyDecision {
    /// Convert a blocked decision into a `TAINT_POLICY_BLOCKED` [`CoreError`].
    pub fn into_result(self) -> CoreResult<Self> {
        if self.allowed {
            Ok(self)
        } else {
            Err(CoreError::with_details(
                "TAINT_POLICY_BLOCKED",
                self.reason.clone(),
                Some(
                    "Restart the session cleanly or explicitly allowlist this action in capabilities.toml (`allow_tainted_actions`)."
                        .into(),
                ),
                serde_json::json!({
                    "action": self.action,
                    "active_labels": self.active_labels,
                }),
            ))
        }
    }
}

/// Evaluate whether `action` is permitted given the session's accumulated FIDES-Lite taint labels.
///
/// Blocks external exfiltration/share/clipboard/network/file-transfer/shell actions whenever
/// the session is tainted unless explicitly allowlisted in `config` (`allow_tainted_actions`),
/// and blocks typing into a different app when `SecretField` or `OtpObserved` is active.
pub fn evaluate_taint_policy(
    tracker: &TaintTracker,
    action: &ActionCapability,
    target_package: Option<&str>,
    config: Option<&CapabilitiesConfig>,
) -> TaintPolicyDecision {
    let active_labels = tracker.labels();
    if active_labels.is_empty() {
        return TaintPolicyDecision {
            allowed: true,
            code: None,
            reason: "Session is clean (no taint labels accumulated).".into(),
            action: action.as_str().to_string(),
            active_labels,
        };
    }

    if let Some(cfg) = config {
        if cfg.is_tainted_action_allowlisted(target_package, action) {
            return TaintPolicyDecision {
                allowed: true,
                code: None,
                reason: format!(
                    "Action '{}' is explicitly allowlisted for tainted sessions in capabilities.toml.",
                    action.as_str()
                ),
                action: action.as_str().to_string(),
                active_labels,
            };
        }
    }

    if action.is_exfiltration_sink() {
        let label_list: Vec<&str> = active_labels.iter().map(|l| l.as_str()).collect();
        return TaintPolicyDecision {
            allowed: false,
            code: Some("TAINT_POLICY_BLOCKED".into()),
            reason: format!(
                "Blocked exfiltration/egress action '{}' while session carries taint labels [{}].",
                action.as_str(),
                label_list.join(", ")
            ),
            action: action.as_str().to_string(),
            active_labels,
        };
    }

    // Prevent cross-app exfiltration of observed OTPs or secret fields via `type_text`.
    let has_high_secret = active_labels.contains(&TaintLabel::SecretField)
        || active_labels.contains(&TaintLabel::OtpObserved);
    if has_high_secret && *action == ActionCapability::TypeText {
        let origin = tracker.origin_package();
        let cross_app = match (origin.as_deref(), target_package.map(str::trim)) {
            (Some(orig), Some(tgt)) if !tgt.is_empty() => orig != tgt,
            _ => false,
        };
        if cross_app {
            let label_list: Vec<&str> = active_labels.iter().map(|l| l.as_str()).collect();
            return TaintPolicyDecision {
                allowed: false,
                code: Some("TAINT_POLICY_BLOCKED".into()),
                reason: format!(
                    "Blocked cross-app text input while session carries sensitive taint [{}].",
                    label_list.join(", ")
                ),
                action: action.as_str().to_string(),
                active_labels,
            };
        }
    }

    TaintPolicyDecision {
        allowed: true,
        code: None,
        reason: format!(
            "Non-exfiltration action '{}' permitted under current taint labels.",
            action.as_str()
        ),
        action: action.as_str().to_string(),
        active_labels,
    }
}

/// Heuristic classifier deriving FIDES-Lite [`TaintLabel`]s from observed screen text,
/// foreground package, password-field flags, and WebView presence.
pub fn classify_observation_taint(
    text_sample: &str,
    package: Option<&str>,
    has_secret_field: bool,
    has_webview: bool,
) -> Vec<TaintLabel> {
    let mut out = BTreeSet::new();
    let lower = text_sample.to_ascii_lowercase();
    if !text_sample.trim().is_empty() {
        out.insert(TaintLabel::UntrustedScreen);
    }
    if has_secret_field {
        out.insert(TaintLabel::SecretField);
    }
    let pkg_lower = package.unwrap_or("").to_ascii_lowercase();
    if has_webview
        || pkg_lower.contains("chrome")
        || pkg_lower.contains("browser")
        || pkg_lower.contains("webview")
    {
        out.insert(TaintLabel::ExternalWebContent);
    }
    if lower.contains("verification code")
        || lower.contains("one-time")
        || lower.contains("otp")
        || lower.contains("인증번호")
    {
        out.insert(TaintLabel::OtpObserved);
    }
    if !crate::privacy::detect_pii_spans(text_sample, false).is_empty() {
        out.insert(TaintLabel::PiiObserved);
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_capabilities_toml_and_enforces_fail_closed_defaults() {
        let toml_src = r#"
            # Global capability defaults
            [defaults]
            default_deny_sensitive = true

            [global]
            allow = ["observe", "read"]
            deny = ["shell_exec"]

            [[package]]
            package = "com.android.settings"
            allow = ["system_settings", "tap"]

            [packages."com.corp.*"]
            allow = ["file_pull"]
            deny = ["share_external"]
            allow_tainted_actions = ["file_pull"]
        "#;

        let cfg = parse_capabilities_toml(toml_src).unwrap();
        assert!(cfg.default_deny_sensitive);
        assert_eq!(cfg.packages.len(), 2);

        // Global deny overrides everything
        let d_shell =
            cfg.evaluate_action(Some("com.android.settings"), &ActionCapability::ShellExec);
        assert!(!d_shell.allowed);
        assert_eq!(d_shell.code.as_deref(), Some("CAPABILITY_DENIED"));

        // Explicitly allowed package sensitive capability passes
        let d_settings = cfg.evaluate_action(
            Some("com.android.settings"),
            &ActionCapability::SystemSettings,
        );
        assert!(d_settings.allowed);

        // Undeclared sensitive action fails closed by default
        let d_clip = cfg.evaluate_action(
            Some("com.android.settings"),
            &ActionCapability::ClipboardWrite,
        );
        assert!(!d_clip.allowed);
        assert_eq!(d_clip.code.as_deref(), Some("CAPABILITY_DENIED"));

        // Wildcard package rule matches prefix
        let d_corp_pull = cfg.evaluate_action(Some("com.corp.docs"), &ActionCapability::FilePull);
        assert!(d_corp_pull.allowed);
        assert!(
            cfg.is_tainted_action_allowlisted(Some("com.corp.docs"), &ActionCapability::FilePull)
        );
        let d_corp_share =
            cfg.evaluate_action(Some("com.corp.docs"), &ActionCapability::ShareExternal);
        assert!(!d_corp_share.allowed);

        // Malformed TOML fails closed
        assert_eq!(
            parse_capabilities_toml("not_valid_without_equals")
                .unwrap_err()
                .code(),
            "INVALID_CAPABILITIES_TOML"
        );
    }

    #[test]
    fn fides_lite_taint_accumulates_monotonically_blocks_egress_and_resets_only_on_restart() {
        let tracker = TaintTracker::new("sess-1");
        assert!(!tracker.is_tainted());
        assert_eq!(tracker.generation(), 0);

        // Clean session permits egress
        let clean = evaluate_taint_policy(
            &tracker,
            &ActionCapability::ShareExternal,
            Some("com.example.app"),
            None,
        );
        assert!(clean.allowed);

        // Monotonic accumulation
        assert!(tracker.add_label(
            TaintLabel::UntrustedScreen,
            "observe",
            Some("com.example.messages")
        ));
        assert!(!tracker.add_label(
            TaintLabel::UntrustedScreen,
            "observe_again",
            Some("com.example.messages")
        ));
        assert_eq!(tracker.generation(), 1);
        assert_eq!(tracker.sensitive_generation(), 0);

        assert!(tracker.add_label(
            TaintLabel::OtpObserved,
            "notification_read",
            Some("com.example.messages")
        ));
        assert_eq!(tracker.generation(), 2);
        assert_eq!(tracker.sensitive_generation(), 1);

        // Exfiltration actions blocked with TAINT_POLICY_BLOCKED
        for sink in [
            ActionCapability::ShareExternal,
            ActionCapability::ClipboardWrite,
            ActionCapability::NetworkEgress,
            ActionCapability::FilePull,
        ] {
            let dec = evaluate_taint_policy(&tracker, &sink, Some("com.other.app"), None);
            assert!(!dec.allowed);
            assert_eq!(dec.code.as_deref(), Some("TAINT_POLICY_BLOCKED"));
            assert_eq!(
                dec.into_result().unwrap_err().code(),
                "TAINT_POLICY_BLOCKED"
            );
        }

        // Cross-app typing blocked while OTP taint is active
        let cross_type = evaluate_taint_policy(
            &tracker,
            &ActionCapability::TypeText,
            Some("com.other.app"),
            None,
        );
        assert!(!cross_type.allowed);
        assert_eq!(cross_type.code.as_deref(), Some("TAINT_POLICY_BLOCKED"));

        // Explicit allowlist in capabilities.toml overrides block for that specific package+action
        let cfg = parse_capabilities_toml(
            r#"
            [[package]]
            package = "com.trusted.audit"
            allow_tainted_actions = ["file_pull"]
            "#,
        )
        .unwrap();
        let allowlisted = evaluate_taint_policy(
            &tracker,
            &ActionCapability::FilePull,
            Some("com.trusted.audit"),
            Some(&cfg),
        );
        assert!(allowlisted.allowed);

        // Clean session restart is the only way to clear accumulated labels
        tracker.reset_on_clean_session_restart("sess-2");
        assert!(!tracker.is_tainted());
        assert_eq!(tracker.session_id(), "sess-2");
        assert!(
            evaluate_taint_policy(
                &tracker,
                &ActionCapability::ShareExternal,
                Some("com.other.app"),
                None
            )
            .allowed
        );
    }

    #[test]
    fn classify_observation_taint_detects_webview_otp_and_secret_field() {
        let labels = classify_observation_taint(
            "Your verification code is 123456 for example@example.com",
            Some("com.android.chrome"),
            true,
            true,
        );
        assert!(labels.contains(&TaintLabel::UntrustedScreen));
        assert!(labels.contains(&TaintLabel::ExternalWebContent));
        assert!(labels.contains(&TaintLabel::OtpObserved));
        assert!(labels.contains(&TaintLabel::SecretField));
        assert!(labels.contains(&TaintLabel::PiiObserved));
    }
}
