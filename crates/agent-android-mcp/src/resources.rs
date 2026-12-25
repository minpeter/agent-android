//! MCP Apps `ui://agent-android/live-mirror` resource definitions, 5-second
//! [`FrameLeaseManager`], [`PrivacyCurtainGate`], and self-contained HTML renderer.
//!
//! Security & privacy invariants:
//! - Fail-closed Privacy Curtain: when `frame` is absent, `curtain_active` is `true`,
//!   `foreground_package` matches a sensitive financial/auth prefix, or `data_url` is not a
//!   strictly validated `data:image/{jpeg,png};base64,...` payload, zero image pixels are cached
//!   or emitted in rendered HTML.
//! - Zero external network/CDN URLs, strict Content-Security-Policy, and strict HTML escaping
//!   via [`agent_android_core::escape_html`] on every untrusted string.
//! - Read-only mirror: never exposes any `resume` action or button (`OPERATOR_ONLY`).

use std::fmt::Write as _;
use std::sync::Mutex;

use agent_android_core::{
    DEFAULT_BLOCKED_PACKAGE_PREFIXES, blocked_packages_from_env, escape_html,
};
use serde::{Deserialize, Serialize};

/// Canonical MCP Apps resource URI for the live Android screen mirror card.
pub const LIVE_MIRROR_RESOURCE_URI: &str = "ui://agent-android/live-mirror";

/// MCP Apps HTML resource MIME type (`text/html;profile=mcp-app`).
pub const MCP_APP_MIME_TYPE: &str = "text/html;profile=mcp-app";

/// SEP-1865 MCP Apps extension key advertised in `capabilities.experimental`.
pub const SEP_1865_EXTENSION_KEY: &str = "io.modelcontextprotocol/ui";

/// SEP-1865 MCP Apps UI bridge protocol revision.
pub const SEP_1865_PROTOCOL_VERSION: &str = "2026-01-26";

/// Default maximum lifetime (in seconds) for a leased live-mirror frame.
pub const DEFAULT_FRAME_LEASE_SECS: u64 = 5;

/// MCP `resources/list` entry describing a UI or data resource exposed by the server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpResourceDefinition {
    pub uri: String,
    pub name: String,
    pub description: String,
    #[serde(rename = "mimeType", alias = "mime_type")]
    pub mime_type: String,
    /// SEP-1865 MCP Apps metadata (`_meta.ui`).
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

/// MCP `resources/templates/list` entry describing a URI template exposed by the server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceTemplateDefinition {
    #[serde(rename = "uriTemplate", alias = "uri_template")]
    pub uri_template: String,
    pub name: String,
    pub description: String,
    #[serde(rename = "mimeType", alias = "mime_type")]
    pub mime_type: String,
}

/// MCP `resources/read` content item returned to the host client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpResourceContent {
    pub uri: String,
    #[serde(rename = "mimeType", alias = "mime_type")]
    pub mime_type: String,
    pub text: String,
    /// SEP-1865 MCP Apps metadata (`_meta.ui`).
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

/// Build the SEP-1865 `_meta` object describing the live-mirror MCP App contract.
pub fn live_mirror_resource_meta(
    curtain_active: Option<bool>,
    curtain_reason: Option<&str>,
) -> serde_json::Value {
    let mut ui = serde_json::json!({
        "resourceUri": LIVE_MIRROR_RESOURCE_URI,
        "protocol": "sep-1865",
        "protocolVersion": SEP_1865_PROTOCOL_VERSION,
        "availableDisplayModes": ["inline", "fullscreen"],
        "prefersBorder": true,
        "clickToContext": true,
        "privacyCurtain": "fail-closed",
        "operatorOnlyResumeBlocked": true,
        "csp": {
            "defaultSrc": ["'none'"],
            "imgSrc": ["data:"],
            "styleSrc": ["'unsafe-inline'"],
            "connectDomains": [],
            "resourceDomains": [],
        },
    });
    if let Some(active) = curtain_active {
        ui["curtainActive"] = serde_json::Value::Bool(active);
    }
    if let Some(reason) = curtain_reason.map(str::trim).filter(|s| !s.is_empty()) {
        ui["curtainReason"] = serde_json::Value::String(reason.to_string());
    }
    serde_json::json!({ "ui": ui })
}

/// Return the static catalog of MCP resources exposed by `agent-android-mcp`.
pub fn list_mcp_resources() -> Vec<McpResourceDefinition> {
    vec![McpResourceDefinition {
        uri: LIVE_MIRROR_RESOURCE_URI.to_string(),
        name: "Android Live Mirror".to_string(),
        description: "Privacy-curtain-gated read-only Android live mirror MCP App with a 5-second frame lease."
            .to_string(),
        mime_type: MCP_APP_MIME_TYPE.to_string(),
        meta: Some(live_mirror_resource_meta(None, None)),
    }]
}

/// Return the static catalog of MCP resource templates exposed by `agent-android-mcp`.
pub fn list_mcp_resource_templates() -> Vec<McpResourceTemplateDefinition> {
    vec![McpResourceTemplateDefinition {
        uri_template: LIVE_MIRROR_RESOURCE_URI.to_string(),
        name: "Android Live Mirror".to_string(),
        description: "Privacy-curtain-gated read-only Android live mirror MCP App with a 5-second frame lease."
            .to_string(),
        mime_type: MCP_APP_MIME_TYPE.to_string(),
    }]
}

/// Snapshot of a leased live-mirror frame (or active Privacy Curtain state).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeasedFrame {
    pub data_url: Option<String>,
    pub curtain_active: bool,
    pub curtain_reason: Option<String>,
    pub foreground_package: Option<String>,
    pub width: u32,
    pub height: u32,
    pub captured_at_epoch_ms: u64,
    pub expires_at_epoch_ms: u64,
}

/// Fail-closed privacy gate enforced before leasing or rendering live-mirror frames.
#[derive(Debug, Clone)]
pub struct PrivacyCurtainGate {
    blocked_prefixes: Vec<String>,
}

impl Default for PrivacyCurtainGate {
    fn default() -> Self {
        Self {
            blocked_prefixes: DEFAULT_BLOCKED_PACKAGE_PREFIXES
                .iter()
                .map(|prefix| (*prefix).to_ascii_lowercase())
                .chain(
                    blocked_packages_from_env()
                        .into_iter()
                        .map(|p| p.trim().to_ascii_lowercase()),
                )
                .filter(|p| !p.is_empty())
                .collect(),
        }
    }
}

impl PrivacyCurtainGate {
    /// Construct a gate with custom blocked package prefixes (case-insensitive).
    pub fn new(blocked_prefixes: Vec<String>) -> Self {
        Self {
            blocked_prefixes: blocked_prefixes
                .into_iter()
                .map(|p| p.trim().to_ascii_lowercase())
                .filter(|p| !p.is_empty())
                .collect(),
        }
    }

    /// Return `true` if `package` matches a blocked financial/wallet/auth package prefix.
    pub fn is_blocked_package(&self, package: &str) -> bool {
        let normalized = package.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return false;
        }
        self.blocked_prefixes
            .iter()
            .any(|prefix| normalized.starts_with(prefix))
    }

    /// Evaluate whether device state requires engaging the Privacy Curtain.
    pub fn evaluate(
        &self,
        flag_secure: bool,
        keyguard_locked: bool,
        paused: bool,
        estop_active: bool,
        foreground_package: Option<&str>,
    ) -> (bool, Option<String>) {
        if estop_active {
            return (true, Some("estop_active".to_string()));
        }
        if paused {
            return (true, Some("paused_by_human".to_string()));
        }
        if flag_secure {
            return (true, Some("flag_secure".to_string()));
        }
        if keyguard_locked {
            return (true, Some("keyguard_locked".to_string()));
        }
        if let Some(pkg) = foreground_package
            && self.is_blocked_package(pkg)
        {
            return (true, Some("sensitive_app".to_string()));
        }
        (false, None)
    }

    /// Enforce privacy curtain and data-URL validation in-place on `frame`.
    ///
    /// Any active curtain, sensitive foreground package, or invalid/non-image data URL
    /// engages the curtain and scrubs raw pixel data from memory.
    pub fn enforce_on_frame(&self, frame: &mut LeasedFrame) {
        if frame.curtain_active {
            scrub_leased_frame(frame);
            if frame.curtain_reason.is_none() {
                frame.curtain_reason = Some("privacy_curtain".to_string());
            }
            return;
        }

        if let Some(pkg) = frame.foreground_package.as_deref()
            && self.is_blocked_package(pkg)
        {
            frame.curtain_active = true;
            if frame.curtain_reason.is_none() {
                frame.curtain_reason = Some("sensitive_app".to_string());
            }
            scrub_leased_frame(frame);
            return;
        }

        match frame.data_url.as_deref() {
            Some(url) if is_valid_image_data_url(url) => {}
            Some(_) => {
                frame.curtain_active = true;
                if frame.curtain_reason.is_none() {
                    frame.curtain_reason = Some("invalid_frame_url".to_string());
                }
                scrub_leased_frame(frame);
            }
            None => {
                frame.curtain_active = true;
                if frame.curtain_reason.is_none() {
                    frame.curtain_reason = Some("no_frame_pixels".to_string());
                }
            }
        }
    }
}

/// Thread-safe manager holding at most one short-lived (default 5-second) leased frame.
#[derive(Debug)]
pub struct FrameLeaseManager {
    ttl_ms: u64,
    current: Mutex<Option<LeasedFrame>>,
    gate: PrivacyCurtainGate,
}

impl Default for FrameLeaseManager {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameLeaseManager {
    /// Create a manager enforcing [`DEFAULT_FRAME_LEASE_SECS`] (5 seconds).
    pub fn new() -> Self {
        Self::with_ttl_ms(DEFAULT_FRAME_LEASE_SECS.saturating_mul(1_000))
    }

    /// Create a manager with an explicit TTL ceiling in milliseconds.
    pub fn with_ttl_ms(ttl_ms: u64) -> Self {
        Self::with_ttl_and_gate(ttl_ms, PrivacyCurtainGate::default())
    }

    /// Create a manager with a custom TTL ceiling and [`PrivacyCurtainGate`].
    pub fn with_ttl_and_gate(ttl_ms: u64, gate: PrivacyCurtainGate) -> Self {
        Self {
            ttl_ms,
            current: Mutex::new(None),
            gate,
        }
    }

    /// Configured maximum lease duration in milliseconds.
    pub fn ttl_ms(&self) -> u64 {
        self.ttl_ms
    }

    /// Store a newly leased frame, enforcing the Privacy Curtain and 5-second TTL ceiling.
    pub fn lease_frame(&self, mut frame: LeasedFrame, now_ms: u64) {
        self.gate.enforce_on_frame(&mut frame);

        if frame.captured_at_epoch_ms == 0 {
            frame.captured_at_epoch_ms = now_ms;
        }

        let max_expires = now_ms.saturating_add(self.ttl_ms);
        if frame.expires_at_epoch_ms == 0 || frame.expires_at_epoch_ms > max_expires {
            frame.expires_at_epoch_ms = max_expires;
        }

        if frame.expires_at_epoch_ms <= now_ms {
            scrub_leased_frame(&mut frame);
            self.revoke_all();
            return;
        }

        let mut guard = self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(mut previous) = guard.take() {
            scrub_leased_frame(&mut previous);
        }
        *guard = Some(frame);
    }

    /// Return the currently leased frame if still within TTL; otherwise expire and purge its
    /// raw frame bytes immediately.
    pub fn current_frame(&self, now_ms: u64) -> Option<LeasedFrame> {
        let mut guard = self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let expired = guard.as_ref()?.expires_at_epoch_ms <= now_ms;

        if expired {
            if let Some(mut old) = guard.take() {
                scrub_leased_frame(&mut old);
            }
            return None;
        }

        if let Some(frame) = guard.as_mut() {
            self.gate.enforce_on_frame(frame);
            return Some(frame.clone());
        }
        None
    }

    /// Immediately purge any cached frame (e.g., on pause, estop, or sensitive-app detection).
    pub fn revoke_all(&self) {
        let mut guard = self
            .current
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(mut old) = guard.take() {
            scrub_leased_frame(&mut old);
        }
    }
}

/// Validate that `url` is strictly a base64-encoded JPEG or PNG data URL with no control/quote
/// characters or non-base64 payload bytes.
pub fn is_valid_image_data_url(url: &str) -> bool {
    let payload = if let Some(rest) = url.strip_prefix("data:image/jpeg;base64,") {
        rest
    } else if let Some(rest) = url.strip_prefix("data:image/png;base64,") {
        rest
    } else {
        return false;
    };

    !payload.is_empty()
        && payload
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

/// Build the MCP `resources/read` content payload for `ui://agent-android/live-mirror`.
pub fn build_live_mirror_resource_content(
    frame: Option<&LeasedFrame>,
    device_label: &str,
) -> McpResourceContent {
    let gate = PrivacyCurtainGate::default();
    let (curtain_active, curtain_reason) = match frame {
        None => (true, Some("no_active_frame_lease".to_string())),
        Some(f) => {
            let sensitive_pkg = f
                .foreground_package
                .as_deref()
                .is_some_and(|p| gate.is_blocked_package(p));
            let valid_url = f.data_url.as_deref().is_some_and(is_valid_image_data_url);
            if f.curtain_active || sensitive_pkg || !valid_url {
                let reason = f
                    .curtain_reason
                    .clone()
                    .or_else(|| sensitive_pkg.then(|| "sensitive_app".to_string()))
                    .or_else(|| (!valid_url).then(|| "no_frame_pixels".to_string()))
                    .or_else(|| Some("privacy_curtain".to_string()));
                (true, reason)
            } else {
                (false, None)
            }
        }
    };
    McpResourceContent {
        uri: LIVE_MIRROR_RESOURCE_URI.to_string(),
        mime_type: MCP_APP_MIME_TYPE.to_string(),
        text: render_live_mirror_resource_html(frame, device_label),
        meta: Some(live_mirror_resource_meta(
            Some(curtain_active),
            curtain_reason.as_deref(),
        )),
    }
}

/// Element pick payload sent from a SEP-1865 MCP App view to the host/server
/// (`ui/update-model-context`) for click-to-context inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiElementPick {
    #[serde(rename = "ref", default, skip_serializing_if = "Option::is_none")]
    pub element_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial: Option<String>,
}

/// Parse and validate a click-to-context element pick from `ui/update-model-context` params.
pub fn parse_ui_element_pick(params: &serde_json::Value) -> Result<UiElementPick, String> {
    let source = params
        .get("element")
        .or_else(|| params.get("pick"))
        .unwrap_or(params);
    let Some(obj) = source.as_object() else {
        return Err("ui/update-model-context requires an object payload".to_string());
    };

    let element_ref = obj
        .get("ref")
        .or_else(|| obj.get("element_ref"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            if let Some(rest) = raw.strip_prefix('@') {
                format!("@{rest}")
            } else if raw.starts_with('e')
                && raw.len() > 1
                && raw[1..].bytes().all(|b| b.is_ascii_digit())
            {
                format!("@{raw}")
            } else {
                raw.to_string()
            }
        });
    let selector = obj
        .get("selector")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let label = obj
        .get("label")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let serial = obj
        .get("serial")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let x = obj.get("x").and_then(serde_json::Value::as_f64);
    let y = obj.get("y").and_then(serde_json::Value::as_f64);
    if x.is_some() != y.is_some() {
        return Err("Both x and y coordinates must be provided together".to_string());
    }
    if let (Some(xv), Some(yv)) = (x, y)
        && (!xv.is_finite() || !yv.is_finite() || xv < 0.0 || yv < 0.0)
    {
        return Err("Coordinates x and y must be finite non-negative numbers".to_string());
    }

    let bounds = if let Some(arr) = obj.get("bounds").and_then(serde_json::Value::as_array) {
        if arr.len() != 4 {
            return Err("bounds must be a 4-element [x, y, width, height] array".to_string());
        }
        let mut parsed = [0.0; 4];
        for (idx, val) in arr.iter().enumerate() {
            let num = val
                .as_f64()
                .filter(|n| n.is_finite() && *n >= 0.0)
                .ok_or_else(|| "bounds entries must be finite non-negative numbers".to_string())?;
            parsed[idx] = num;
        }
        Some(parsed)
    } else {
        None
    };

    if element_ref.is_none() && selector.is_none() && (x.is_none() || y.is_none()) {
        return Err(
            "ui/update-model-context requires at least one of ref, selector, or (x, y)".to_string(),
        );
    }

    Ok(UiElementPick {
        element_ref,
        selector,
        label,
        x,
        y,
        bounds,
        serial,
    })
}

/// Build the SEP-1865 `ui/initialize` response payload with fail-closed Privacy Curtain status.
pub fn build_ui_initialize_result(
    requested_protocol_version: Option<&str>,
    device_label: &str,
    curtain_active: bool,
    curtain_reason: Option<&str>,
    foreground_package: Option<&str>,
) -> serde_json::Value {
    let protocol_version = requested_protocol_version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(SEP_1865_PROTOCOL_VERSION);
    let clean_label = if device_label.trim().is_empty() {
        "Android device"
    } else {
        device_label.trim()
    };
    serde_json::json!({
        "protocolVersion": protocol_version,
        "protocol": "sep-1865",
        "resourceUri": LIVE_MIRROR_RESOURCE_URI,
        "mimeType": MCP_APP_MIME_TYPE,
        "appInfo": {
            "name": "agent-android-live-mirror",
            "version": env!("CARGO_PKG_VERSION"),
        },
        "hostCapabilities": {
            "updateModelContext": true,
            "displayModes": ["inline", "fullscreen"],
            "clickToContext": true,
            "privacyCurtain": "fail-closed",
            "operatorOnlyResumeBlocked": true,
        },
        "context": {
            "device": clean_label,
            "foregroundPackage": if curtain_active { serde_json::Value::Null } else { foreground_package.map(|s| serde_json::Value::String(s.to_string())).unwrap_or(serde_json::Value::Null) },
            "curtainActive": curtain_active,
            "curtainReason": curtain_reason,
            "frameLeaseSecs": DEFAULT_FRAME_LEASE_SECS,
        },
    })
}

/// Build a SEP-1865 click-to-context `ui/update-model-context` response payload.
///
/// Fail-closed: whenever `curtain_active` is `true`, no picked element metadata, selector,
/// label, or coordinates are emitted into model context.
pub fn build_click_to_context_payload(
    pick: Option<&UiElementPick>,
    curtain_active: bool,
    curtain_reason: Option<&str>,
) -> serde_json::Value {
    if curtain_active {
        let reason = curtain_reason
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("privacy_curtain");
        return serde_json::json!({
            "accepted": false,
            "method": "ui/update-model-context",
            "curtainActive": true,
            "curtainReason": reason,
            "error": "PRIVACY_CURTAIN_ACTIVE",
            "content": [],
            "structuredContent": {
                "curtainActive": true,
                "curtainReason": reason,
            },
        });
    }

    let Some(pick) = pick else {
        return serde_json::json!({
            "accepted": false,
            "method": "ui/update-model-context",
            "curtainActive": false,
            "error": "INVALID_PARAMS",
            "content": [],
        });
    };

    let mut summary_parts = Vec::new();
    if let Some(ref r) = pick.element_ref {
        summary_parts.push(format!("ref={r}"));
    }
    if let Some(ref sel) = pick.selector {
        summary_parts.push(format!("selector={sel}"));
    }
    if let (Some(x), Some(y)) = (pick.x, pick.y) {
        summary_parts.push(format!("coords=({x:.0},{y:.0})"));
    }
    let fenced_label = pick
        .label
        .as_deref()
        .map(|l| format!("<untrusted>{l}</untrusted>"));
    if let Some(ref fl) = fenced_label {
        summary_parts.push(format!("label={fl}"));
    }

    let cli_snippet = if let Some(ref r) = pick.element_ref {
        format!("agent-android tap --ref {r}")
    } else if let Some(ref sel) = pick.selector {
        format!("agent-android tap --selector {sel:?}")
    } else if let (Some(x), Some(y)) = (pick.x, pick.y) {
        format!("agent-android tap {:.0} {:.0}", x, y)
    } else {
        "agent-android observe".to_string()
    };

    let summary = format!("Selected Android UI element: {}", summary_parts.join(" "));
    serde_json::json!({
        "accepted": true,
        "method": "ui/update-model-context",
        "curtainActive": false,
        "content": [
            {
                "type": "text",
                "text": summary,
            }
        ],
        "structuredContent": {
            "ref": pick.element_ref,
            "selector": pick.selector,
            "label": fenced_label,
            "x": pick.x,
            "y": pick.y,
            "bounds": pick.bounds,
            "serial": pick.serial,
            "cliSnippet": cli_snippet,
        },
    })
}

/// Render a self-contained, privacy-curtain-gated dark-mode HTML view for the MCP App resource.
///
/// Security guarantees:
/// - Zero external URLs or CDNs (enforced by static markup and strict CSP meta tag).
/// - Strict HTML entity escaping on `device_label`, `curtain_reason`, and `foreground_package`.
/// - Zero pixels rendered when `frame` is `None`, `curtain_active` is `true`, the foreground
///   package is sensitive, or `data_url` is missing/invalid.
/// - Never includes any `resume` action or clickable resume button.
pub fn render_live_mirror_resource_html(frame: Option<&LeasedFrame>, device_label: &str) -> String {
    let clean_label = if device_label.trim().is_empty() {
        "Android device"
    } else {
        device_label.trim()
    };
    let escaped_label = escape_html(clean_label);
    let gate = PrivacyCurtainGate::default();

    let (show_image, safe_data_url, curtain_reason, foreground_pkg, width, height, lease_meta) =
        match frame {
            None => (
                false,
                None,
                "No active frame lease".to_string(),
                None,
                0,
                0,
                "Lease inactive (0s)".to_string(),
            ),
            Some(f) => {
                let pkg = f
                    .foreground_package
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let sensitive_pkg = pkg.as_deref().is_some_and(|p| gate.is_blocked_package(p));
                let valid_url = f.data_url.as_deref().filter(|u| is_valid_image_data_url(u));
                let lease_window_ms = f.expires_at_epoch_ms.saturating_sub(f.captured_at_epoch_ms);
                let lease_desc = if f.expires_at_epoch_ms > 0 {
                    format!(
                        "Lease {}ms (expires @ {}ms)",
                        lease_window_ms, f.expires_at_epoch_ms
                    )
                } else {
                    format!("Lease TTL {}s", DEFAULT_FRAME_LEASE_SECS)
                };

                if f.curtain_active || sensitive_pkg || valid_url.is_none() {
                    let reason = if sensitive_pkg && f.curtain_reason.is_none() {
                        "sensitive_app".to_string()
                    } else if !f.curtain_active && f.data_url.is_some() && valid_url.is_none() {
                        "invalid_frame_url".to_string()
                    } else {
                        f.curtain_reason
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("privacy_curtain")
                            .to_string()
                    };
                    (false, None, reason, pkg, f.width, f.height, lease_desc)
                } else {
                    (
                        true,
                        valid_url.map(ToOwned::to_owned),
                        String::new(),
                        pkg,
                        f.width,
                        f.height,
                        lease_desc,
                    )
                }
            }
        };

    let escaped_pkg = foreground_pkg
        .as_deref()
        .map(escape_html)
        .unwrap_or_else(|| "unknown".to_string());
    let resolution_text = if width > 0 && height > 0 {
        format!("{width}x{height}")
    } else {
        "—".to_string()
    };
    let escaped_lease_meta = escape_html(&lease_meta);

    let (pill_class, pill_text, viewport_body) = if show_image {
        let safe_src = safe_data_url.as_deref().unwrap_or("");
        let img_html = format!(
            "<img class=\"mirror-frame\" src=\"{}\" alt=\"Live mirror for {escaped_label}\" />",
            escape_html(safe_src)
        );
        ("pill live", "Live", img_html)
    } else {
        let escaped_reason = escape_html(&curtain_reason);
        let curtain_html = format!(
            "<div class=\"curtain\" role=\"status\" aria-label=\"Privacy Curtain Engaged\">\
             <svg class=\"shield\" viewBox=\"0 0 24 24\" width=\"44\" height=\"44\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.8\" aria-hidden=\"true\">\
             <path d=\"M12 2l7 3v6c0 5-3.2 9.4-7 11-3.8-1.6-7-6-7-11V5l7-3z\"/>\
             <path d=\"M9 12l2 2 4-4\"/>\
             </svg>\
             <div class=\"curtain-title\">Privacy Curtain Engaged</div>\
             <div class=\"curtain-reason\">Reason: <code>{escaped_reason}</code></div>\
             <div class=\"curtain-note\">Screen pixels are suppressed to protect sensitive content.</div>\
             </div>"
        );
        ("pill curtain", "Privacy Curtain", curtain_html)
    };

    let curtain_attr = if show_image { "false" } else { "true" };
    let mut html = String::with_capacity(2048);
    let _ = write!(
        html,
        "<!doctype html>\
<html lang=\"en\">\
<head>\
<meta charset=\"utf-8\">\
<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
<meta name=\"referrer\" content=\"no-referrer\">\
<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline';\">\
<title>agent-android live mirror — {escaped_label}</title>\
<style>\
:root{{color-scheme:dark;}}\
*{{box-sizing:border-box;}}\
body{{margin:0;padding:12px;background:#0b0d10;color:#e2e8f0;font:13px/1.45 ui-sans-serif,system-ui,-apple-system,sans-serif;}}\
.card{{max-width:540px;margin:0 auto;background:#12161b;border:1px solid #222a33;border-radius:12px;overflow:hidden;box-shadow:0 8px 24px rgba(0,0,0,0.45);}}\
.header{{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;border-bottom:1px solid #222a33;background:#161b22;}}\
.title-wrap{{display:flex;flex-direction:column;min-width:0;}}\
.title{{font-size:13px;font-weight:600;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}\
.device{{font-size:11px;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}\
.pill{{padding:3px 10px;border-radius:999px;font-size:11px;font-weight:600;white-space:nowrap;}}\
.pill.live{{background:#12351f;color:#7ee2a0;border:1px solid #1f5c35;}}\
.pill.curtain{{background:#3a2a12;color:#ffc46b;border:1px solid #6b4c1b;}}\
.viewport{{display:flex;align-items:center;justify-content:center;padding:12px;min-height:260px;background:#090b0e;}}\
.mirror-frame{{display:block;max-width:100%;max-height:70vh;object-fit:contain;border-radius:8px;border:1px solid #1e293b;background:#000;}}\
.curtain{{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:28px 18px;gap:8px;color:#e2e8f0;}}\
.shield{{color:#ffc46b;margin-bottom:4px;}}\
.curtain-title{{font-size:16px;font-weight:700;color:#fde68a;}}\
.curtain-reason{{font-size:12px;color:#cbd5e1;}}\
.curtain-reason code{{background:#1e293b;color:#f8fafc;padding:2px 6px;border-radius:4px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}}\
.curtain-note{{font-size:12px;color:#94a3b8;max-width:340px;}}\
.meta{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;padding:10px 14px;border-top:1px solid #222a33;background:#12161b;font-size:11px;color:#94a3b8;}}\
.meta-item{{min-width:0;}}\
.meta-k{{display:block;font-size:10px;text-transform:uppercase;letter-spacing:0.04em;color:#64748b;}}\
.meta-v{{display:block;color:#e2e8f0;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}\
.footer{{padding:8px 14px;border-top:1px solid #1c222a;background:#0f1318;font-size:11px;color:#64748b;}}\
</style>\
</head>\
<body>\
<section class=\"card\" data-resource-uri=\"{LIVE_MIRROR_RESOURCE_URI}\" data-mcp-app-protocol=\"sep-1865\" data-curtain-active=\"{curtain_attr}\" data-click-to-context=\"supported\">\\
<header class=\"header\">\
<div class=\"title-wrap\">\
<span class=\"title\">agent-android live mirror</span>\
<span class=\"device\">{escaped_label}</span>\
</div>\
<span class=\"{pill_class}\">{pill_text}</span>\
</header>\
<main class=\"viewport\">{viewport_body}</main>\
<div class=\"meta\">\
<div class=\"meta-item\"><span class=\"meta-k\">Package</span><span class=\"meta-v\">{escaped_pkg}</span></div>\
<div class=\"meta-item\"><span class=\"meta-k\">Viewport</span><span class=\"meta-v\">{resolution_text}</span></div>\
<div class=\"meta-item\"><span class=\"meta-k\">Lease</span><span class=\"meta-v\">{escaped_lease_meta}</span></div>\
</div>\
<footer class=\"footer\">Read-only MCP Apps live mirror ({DEFAULT_FRAME_LEASE_SECS}s frame lease). Local operator terminal required to unlock paused control.</footer>\
</section>\
</body>\
</html>"
    );
    html
}

fn scrub_string(s: &mut String) {
    let mut bytes = std::mem::take(s).into_bytes();
    bytes.fill(0);
}

fn scrub_leased_frame(frame: &mut LeasedFrame) {
    if let Some(ref mut data_url) = frame.data_url {
        scrub_string(data_url);
    }
    frame.data_url = None;
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::*;

    fn sample_png_frame(now_ms: u64) -> LeasedFrame {
        LeasedFrame {
            data_url: Some("data:image/png;base64,iVBORw0KGgo=".to_string()),
            curtain_active: false,
            curtain_reason: None,
            foreground_package: Some("com.example.demo".to_string()),
            width: 1080,
            height: 2400,
            captured_at_epoch_ms: now_ms,
            expires_at_epoch_ms: now_ms + 5_000,
        }
    }

    #[test]
    fn list_mcp_resources_returns_live_mirror_with_mcp_app_mime_type() {
        assert_eq!(LIVE_MIRROR_RESOURCE_URI, "ui://agent-android/live-mirror");
        assert_eq!(MCP_APP_MIME_TYPE, "text/html;profile=mcp-app");
        assert_eq!(DEFAULT_FRAME_LEASE_SECS, 5);

        let resources = list_mcp_resources();
        assert_eq!(resources.len(), 1);
        let res = &resources[0];
        assert_eq!(res.uri, LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(res.mime_type, MCP_APP_MIME_TYPE);
        assert!(!res.name.is_empty());
        assert!(!res.description.is_empty());

        let json_val = serde_json::to_value(res).expect("serialize McpResourceDefinition");
        assert_eq!(json_val["uri"], LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(json_val["mimeType"], MCP_APP_MIME_TYPE);

        let content = build_live_mirror_resource_content(None, "Pixel 8");
        let content_json = serde_json::to_value(&content).expect("serialize McpResourceContent");
        assert_eq!(content_json["uri"], LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(content_json["mimeType"], MCP_APP_MIME_TYPE);
        assert_eq!(
            json_val["_meta"]["ui"]["resourceUri"],
            LIVE_MIRROR_RESOURCE_URI
        );
        assert_eq!(json_val["_meta"]["ui"]["protocol"], "sep-1865");
        assert_eq!(content_json["_meta"]["ui"]["curtainActive"], true);
    }

    #[test]
    fn sep_1865_ui_initialize_and_click_to_context_fail_closed_under_curtain() {
        let init_live = build_ui_initialize_result(
            Some("2026-01-26"),
            "Pixel 9",
            false,
            None,
            Some("com.example.demo"),
        );
        assert_eq!(init_live["protocolVersion"], "2026-01-26");
        assert_eq!(init_live["resourceUri"], LIVE_MIRROR_RESOURCE_URI);
        assert_eq!(init_live["context"]["curtainActive"], false);
        assert_eq!(
            init_live["context"]["foregroundPackage"],
            "com.example.demo"
        );

        let init_curtain = build_ui_initialize_result(
            None,
            "Pixel 9",
            true,
            Some("flag_secure"),
            Some("com.bank.app"),
        );
        assert_eq!(init_curtain["context"]["curtainActive"], true);
        assert_eq!(init_curtain["context"]["curtainReason"], "flag_secure");
        assert!(init_curtain["context"]["foregroundPackage"].is_null());

        let pick = parse_ui_element_pick(&serde_json::json!({
            "ref": "e7",
            "selector": "label=\"Continue\"",
            "label": "Continue",
            "x": 540,
            "y": 1200,
        }))
        .expect("valid pick");
        assert_eq!(pick.element_ref.as_deref(), Some("@e7"));

        let ok_ctx = build_click_to_context_payload(Some(&pick), false, None);
        assert_eq!(ok_ctx["accepted"], true);
        assert_eq!(ok_ctx["structuredContent"]["ref"], "@e7");
        assert_eq!(
            ok_ctx["structuredContent"]["label"],
            "<untrusted>Continue</untrusted>"
        );
        assert_eq!(
            ok_ctx["structuredContent"]["cliSnippet"],
            "agent-android tap --ref @e7"
        );

        let blocked_ctx = build_click_to_context_payload(Some(&pick), true, Some("flag_secure"));
        assert_eq!(blocked_ctx["accepted"], false);
        assert_eq!(blocked_ctx["curtainActive"], true);
        assert_eq!(blocked_ctx["error"], "PRIVACY_CURTAIN_ACTIVE");
        assert_eq!(blocked_ctx["content"].as_array().unwrap().len(), 0);
        assert!(blocked_ctx["structuredContent"].get("ref").is_none());

        assert!(parse_ui_element_pick(&serde_json::json!({"x": 10})).is_err());
        assert!(parse_ui_element_pick(&serde_json::json!({})).is_err());
    }

    #[test]
    fn frame_lease_manager_serves_within_ttl_and_expires_after_5s() {
        let mgr = FrameLeaseManager::new();
        assert_eq!(mgr.ttl_ms(), 5_000);
        assert!(mgr.current_frame(1_000).is_none());

        mgr.lease_frame(sample_png_frame(1_000), 1_000);

        let active_start = mgr.current_frame(1_000).expect("active at t=1000");
        assert_eq!(
            active_start.data_url.as_deref(),
            Some("data:image/png;base64,iVBORw0KGgo=")
        );
        assert_eq!(active_start.expires_at_epoch_ms, 6_000);

        let active_edge = mgr.current_frame(5_999).expect("active at t=5999");
        assert!(active_edge.data_url.is_some());

        // At t=6000 (5s elapsed), frame expires and is purged from memory.
        assert!(mgr.current_frame(6_000).is_none());
        // Subsequent queries (even at an earlier timestamp) confirm the frame was cleared.
        assert!(mgr.current_frame(2_000).is_none());
    }

    #[test]
    fn frame_lease_manager_clamps_long_expiry_and_assigns_default_ttl() {
        let mgr = FrameLeaseManager::new();
        let mut frame = sample_png_frame(1_000);
        frame.expires_at_epoch_ms = 999_999;
        mgr.lease_frame(frame, 1_000);

        let leased = mgr.current_frame(1_000).expect("frame leased");
        assert_eq!(leased.expires_at_epoch_ms, 6_000);
        assert!(mgr.current_frame(6_000).is_none());

        let mut zero_exp = sample_png_frame(10_000);
        zero_exp.captured_at_epoch_ms = 0;
        zero_exp.expires_at_epoch_ms = 0;
        mgr.lease_frame(zero_exp, 10_000);

        let leased_zero = mgr.current_frame(14_999).expect("active within 5s");
        assert_eq!(leased_zero.captured_at_epoch_ms, 10_000);
        assert_eq!(leased_zero.expires_at_epoch_ms, 15_000);
        assert!(mgr.current_frame(15_000).is_none());
    }

    #[test]
    fn frame_lease_manager_revoke_all_purges_immediately() {
        let mgr = FrameLeaseManager::new();
        mgr.lease_frame(sample_png_frame(1_000), 1_000);
        assert!(mgr.current_frame(1_500).is_some());

        mgr.revoke_all();
        assert!(mgr.current_frame(1_500).is_none());
    }

    #[test]
    fn frame_lease_manager_strips_pixels_on_curtain_or_sensitive_package() {
        let mgr = FrameLeaseManager::new();

        let mut curtained = sample_png_frame(1_000);
        curtained.curtain_active = true;
        curtained.curtain_reason = Some("flag_secure".to_string());
        mgr.lease_frame(curtained, 1_000);
        let stored = mgr.current_frame(1_200).expect("curtain frame stored");
        assert!(stored.curtain_active);
        assert!(stored.data_url.is_none());

        // Default FrameLeaseManager has no hardcoded app blocklist.
        let mut user_app = sample_png_frame(1_500);
        user_app.curtain_active = false;
        user_app.foreground_package = Some("viva.republica.toss".to_string());
        mgr.lease_frame(user_app, 1_500);
        let stored_default = mgr.current_frame(1_600).expect("default frame stored");
        assert!(!stored_default.curtain_active);
        assert!(stored_default.data_url.is_some());

        // When user explicitly opts in via PrivacyCurtainGate::new, pixels are stripped.
        let opt_in_mgr = FrameLeaseManager::with_ttl_and_gate(
            5_000,
            PrivacyCurtainGate::new(vec!["viva.republica.toss".to_string()]),
        );
        let mut banking = sample_png_frame(2_000);
        banking.curtain_active = false;
        banking.foreground_package = Some("viva.republica.toss".to_string());
        opt_in_mgr.lease_frame(banking, 2_000);
        let stored_bank = opt_in_mgr
            .current_frame(2_100)
            .expect("opt-in sensitive curtain stored");
        assert!(stored_bank.curtain_active);
        assert_eq!(stored_bank.curtain_reason.as_deref(), Some("sensitive_app"));
        assert!(stored_bank.data_url.is_none());
    }

    #[test]
    fn frame_lease_manager_concurrent_access_is_safe() {
        let mgr = Arc::new(FrameLeaseManager::new());
        let mut handles = Vec::new();
        for tid in 0..8u64 {
            let mgr_clone = Arc::clone(&mgr);
            handles.push(thread::spawn(move || {
                for step in 0..25u64 {
                    let now = 1_000 + tid * 10 + step;
                    mgr_clone.lease_frame(sample_png_frame(now), now);
                    let _ = mgr_clone.current_frame(now + 100);
                    if step % 5 == 0 {
                        mgr_clone.revoke_all();
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("thread joined");
        }
        mgr.revoke_all();
        assert!(mgr.current_frame(2_000).is_none());
    }

    #[test]
    fn render_html_suppresses_pixels_when_curtain_active_or_none() {
        let html_none = render_live_mirror_resource_html(None, "Pixel 8");
        assert!(html_none.contains("Privacy Curtain Engaged"));
        assert!(!html_none.contains("<img"));
        assert!(!html_none.contains("data:image/"));
        assert!(!html_none.to_ascii_lowercase().contains("resume"));

        // Even if a caller passes a LeasedFrame with curtain_active == true AND pixels set,
        // the renderer MUST suppress all pixels.
        let mut frame = sample_png_frame(1_000);
        frame.curtain_active = true;
        frame.curtain_reason = Some("flag_secure".to_string());
        frame.data_url = Some("data:image/png;base64,SECRETPIXELS1234".to_string());

        let html_curtain = render_live_mirror_resource_html(Some(&frame), "Pixel 8");
        assert!(html_curtain.contains("Privacy Curtain Engaged"));
        assert!(html_curtain.contains("flag_secure"));
        assert!(!html_curtain.contains("SECRETPIXELS1234"));
        assert!(!html_curtain.contains("<img"));
        assert!(!html_curtain.contains("data:image/"));
        assert!(!html_curtain.to_ascii_lowercase().contains("resume"));
    }

    #[test]
    fn render_html_rejects_non_image_data_urls_and_sensitive_packages() {
        let bad_urls = [
            "https://evil.example/leak.png",
            "http://127.0.0.1:8080/x.jpg",
            "javascript:alert(1)",
            "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
            "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            "data:image/jpeg;base64,",
            "data:image/png;base64,abc\" onerror=\"alert(1)",
        ];

        for bad in bad_urls {
            let mut frame = sample_png_frame(1_000);
            frame.data_url = Some(bad.to_string());
            let html = render_live_mirror_resource_html(Some(&frame), "Pixel 8");
            assert!(
                !html.contains("<img"),
                "must not embed <img> for rejected url: {bad}"
            );
            assert!(
                !html.contains(bad),
                "must not echo rejected url into HTML: {bad}"
            );
            assert!(html.contains("Privacy Curtain Engaged"));
        }

        let mut sensitive = sample_png_frame(1_000);
        sensitive.foreground_package = Some("com.kakaobank.channel".to_string());
        let opt_in_gate = PrivacyCurtainGate::new(vec!["com.kakaobank.".to_string()]);
        opt_in_gate.enforce_on_frame(&mut sensitive);
        let html_sensitive = render_live_mirror_resource_html(Some(&sensitive), "Pixel 8");
        assert!(!html_sensitive.contains("<img"));
        assert!(!html_sensitive.contains("data:image/"));
        assert!(html_sensitive.contains("Privacy Curtain Engaged"));
    }

    #[test]
    fn render_html_embeds_valid_jpeg_and_png_without_external_urls_or_resume() {
        for data_url in [
            "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
        ] {
            let mut frame = sample_png_frame(1_000);
            frame.data_url = Some(data_url.to_string());
            let html = render_live_mirror_resource_html(Some(&frame), "Pixel 9");
            assert!(html.contains("<img"));
            assert!(html.contains(data_url));
            assert!(html.contains("1080x2400"));
            assert!(html.contains("com.example.demo"));
            assert!(html.contains("6000ms"));
            assert!(!html.contains("http://"));
            assert!(!html.contains("https://"));
            assert!(!html.contains("<script"));
            assert!(!html.to_ascii_lowercase().contains("resume"));
        }
    }

    #[test]
    fn render_html_escapes_xss_in_device_label_curtain_reason_and_package() {
        let mut frame = sample_png_frame(1_000);
        frame.curtain_active = true;
        frame.curtain_reason = Some("<script>alert('reason')</script>".to_string());
        frame.foreground_package = Some("com.evil\" onclick=\"alert(1)".to_string());

        let html = render_live_mirror_resource_html(
            Some(&frame),
            "<script>alert('device')</script>\" onfocus=\"alert(2)",
        );

        assert!(!html.contains("<script>"));
        assert!(!html.contains("</script>"));
        assert!(!html.contains("onclick=\"alert"));
        assert!(!html.contains("onfocus=\"alert"));
        assert!(html.contains("&lt;script&gt;alert(&#39;device&#39;)&lt;/script&gt;"));
        assert!(html.contains("&lt;script&gt;alert(&#39;reason&#39;)&lt;/script&gt;"));
        assert!(html.contains("com.evil&quot; onclick=&quot;alert(1)"));
    }

    #[test]
    fn privacy_curtain_gate_evaluate_fails_closed_on_all_triggers() {
        let gate = PrivacyCurtainGate::default();
        assert_eq!(
            gate.evaluate(false, false, false, false, Some("com.example.app")),
            (false, None)
        );
        assert_eq!(
            gate.evaluate(false, false, false, true, Some("com.example.app")),
            (true, Some("estop_active".to_string()))
        );
        assert_eq!(
            gate.evaluate(false, false, true, false, Some("com.example.app")),
            (true, Some("paused_by_human".to_string()))
        );
        assert_eq!(
            gate.evaluate(true, false, false, false, Some("com.example.app")),
            (true, Some("flag_secure".to_string()))
        );
        assert_eq!(
            gate.evaluate(false, true, false, false, Some("com.example.app")),
            (true, Some("keyguard_locked".to_string()))
        );
        // Default gate has no hardcoded app blocklist.
        assert_eq!(
            gate.evaluate(false, false, false, false, Some("com.shinhan.sbanking")),
            (false, None)
        );
        // Opt-in gate blocks configured prefixes.
        let opt_in_gate = PrivacyCurtainGate::new(vec!["com.shinhan.".to_string()]);
        assert_eq!(
            opt_in_gate.evaluate(false, false, false, false, Some("com.shinhan.sbanking")),
            (true, Some("sensitive_app".to_string()))
        );
    }
}
