//! Compile-time MCP tool catalog & parameter schemas for all 41 `android_*` tools
//! (plus the 5-tool `compact` profile).
//!
//! `resume`, `estop_clear`, and `quarantine_clear` are intentionally omitted
//! (strictly local terminal `OPERATOR_ONLY`).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::schema_compat::{
    Decoder, SchemaDiagnostic, SchemaProfile, canonicalize_json, compile_schema_for_profile,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolDefinition {
    pub name: String,
    /// Human-readable display title (MCP 2025-06-18 `title`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
    /// MCP `annotations` (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`)
    /// so hosts can auto-approve the strictly read-only tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<McpToolAnnotations>,
    /// MCP 2025-11-25 `execution` block (`taskSupport`); omitted (= `forbidden`) for tools
    /// that cannot run as a long-lived task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<McpToolExecution>,
    /// SEP-1865 MCP Apps metadata (`_meta.ui.resourceUri`) linking visual tools to `ui://agent-android/live-mirror`.
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

/// Optional SEP-1865 `_meta.ui` attachment for visual tools (`observe`, `canvas`).
pub fn tool_ui_meta(suffix: &str) -> Option<Value> {
    match suffix {
        "observe" | "canvas" => Some(serde_json::json!({
            "ui": {
                "resourceUri": crate::resources::LIVE_MIRROR_RESOURCE_URI,
            }
        })),
        _ => None,
    }
}

/// MCP 2025-11-25 `Tool.execution` (task-augmented execution negotiation).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct McpToolExecution {
    /// `"optional"`: callers MAY send `params.task` on `tools/call` to run it as a task.
    #[serde(rename = "taskSupport")]
    pub task_support: String,
}

/// Which subset of the catalog `tools/list` exposes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ToolProfile {
    /// All 41 `android_*` tools (never `resume`, `estop_clear`, or `quarantine_clear`).
    #[default]
    Full,
    /// 5 multiplexed high-leverage tools (`describe`, `observe`, `act`, `eval`, `control`) for small tool budgets.
    Compact,
    /// 2-tool Code Mode surface (`observe` + `script`) for code-first agents.
    Code,
    /// 1-tool Sticky QuickJS REPL surface (`repl`) with persistent JS state, `appGuide()`, and FIDES-Lite taint checks.
    Repl,
}

/// Tool suffixes (without prefix) exposed by [`ToolProfile::Compact`].
pub const COMPACT_TOOL_SUFFIXES: &[&str] = &["describe", "observe", "act", "eval", "control"];

/// Tool suffixes (without prefix) exposed by [`ToolProfile::Code`].
pub const CODE_TOOL_SUFFIXES: &[&str] = &["observe", "script"];

/// Tool suffixes (without prefix) exposed by [`ToolProfile::Repl`].
pub const REPL_TOOL_SUFFIXES: &[&str] = &["repl"];

impl ToolProfile {
    /// Parse `"full"` / `"compact"` / `"code"` / `"repl"` (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Some(Self::Full),
            "compact" => Some(Self::Compact),
            "code" => Some(Self::Code),
            "repl" => Some(Self::Repl),
            _ => None,
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Compact => "compact",
            Self::Code => "code",
            Self::Repl => "repl",
        }
    }

    /// `true` when the tool `suffix` (without `android_` / `phone_` prefix) is in this profile.
    pub fn includes(&self, suffix: &str) -> bool {
        match self {
            Self::Full => true,
            Self::Compact => COMPACT_TOOL_SUFFIXES.contains(&suffix),
            Self::Code => CODE_TOOL_SUFFIXES.contains(&suffix),
            Self::Repl => REPL_TOOL_SUFFIXES.contains(&suffix),
        }
    }
}

/// MCP tool behaviour hints (advisory; the server still enforces policy itself).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolAnnotations {
    #[serde(rename = "readOnlyHint")]
    pub read_only_hint: bool,
    #[serde(rename = "destructiveHint")]
    pub destructive_hint: bool,
    #[serde(rename = "idempotentHint")]
    pub idempotent_hint: bool,
    #[serde(rename = "openWorldHint")]
    pub open_world_hint: bool,
}

impl McpToolAnnotations {
    const fn read_only(open_world: bool) -> Self {
        Self {
            read_only_hint: true,
            destructive_hint: false,
            idempotent_hint: true,
            open_world_hint: open_world,
        }
    }

    const fn mutating(destructive: bool, idempotent: bool, open_world: bool) -> Self {
        Self {
            read_only_hint: false,
            destructive_hint: destructive,
            idempotent_hint: idempotent,
            open_world_hint: open_world,
        }
    }
}

/// `(title, annotations)` for a tool `suffix` (without the `android_` / `phone_` prefix).
///
/// `readOnlyHint = true` is only claimed for tools that can never mutate the device or the
/// shared control state for ANY argument combination (e.g. `control_lock`, `record`, `logcat`,
/// `wait_ready(auto_acquire)` and `pause` are deliberately NOT marked read-only).
pub fn tool_metadata(suffix: &str) -> (&'static str, McpToolAnnotations) {
    use McpToolAnnotations as A;
    match suffix {
        "describe" => ("Describe device state", A::read_only(true)),
        "control" => ("Device control & sync", A::mutating(false, false, true)),
        "devices" => ("List Android devices", A::read_only(false)),
        "capabilities" => ("Bridge capabilities", A::read_only(false)),
        "status" => ("Device status", A::read_only(true)),
        "control_lock" => ("Device control lock", A::mutating(false, false, false)),
        "apps" => ("List installed apps", A::read_only(true)),
        "icons" => ("Read launcher icons", A::read_only(true)),
        "ax" => ("Read accessibility tree", A::read_only(true)),
        "push" => ("Push file to device", A::mutating(true, true, true)),
        "pull" => ("Pull file from device", A::read_only(true)),
        "observe" => ("Observe screen", A::read_only(true)),
        "act" => ("Perform device action", A::mutating(true, false, true)),
        "batch" => ("Run action batch", A::mutating(true, false, true)),
        "pause" => ("Pause AI control", A::mutating(false, true, false)),
        "wait" => ("Wait for condition", A::read_only(true)),
        "wait_auth" => ("Wait for human authentication", A::read_only(true)),
        "wait_ready" => ("Wait until device ready", A::mutating(false, true, false)),
        "doctor" => ("Run diagnostics", A::read_only(true)),
        "read" => ("Read screen text", A::read_only(true)),
        "find" => ("Find elements", A::read_only(true)),
        "logcat" => ("Android logcat buffer", A::mutating(false, false, true)),
        "record" => ("Record screen", A::mutating(false, false, true)),
        "script" => ("Run QuickJS script", A::mutating(true, false, true)),
        "repl" => ("Persistent QuickJS REPL", A::mutating(true, false, true)),
        "dnd" => ("Do Not Disturb", A::mutating(false, true, false)),
        "connect" => (
            "Wireless debugging endpoints",
            A::mutating(false, true, true),
        ),
        "diagnose" => ("Collect diagnostic bundle", A::read_only(true)),
        "fill_secret" => (
            "Inject stored secret by alias",
            A::mutating(true, false, true),
        ),
        "qa" => ("Run read-only QA matrix", A::read_only(true)),
        "eval" => ("Evaluate TaskEval postconditions", A::read_only(true)),
        "audio_listen" => ("Listen and transcribe device audio", A::read_only(true)),
        "manage_workflows" => (
            "Manage active workflow tool groups",
            A::mutating(false, true, false),
        ),
        "visual_assert" => ("Opt-in redacted VLM visual assertion", A::read_only(true)),
        "visual_query" => (
            "Opt-in redacted VLM visual query / ground",
            A::mutating(false, false, true),
        ),
        "vision_dag" => (
            "Run declarative Vision DAG",
            A::mutating(false, false, true),
        ),
        "otg" => ("USB AOAv2 OTG HID input", A::mutating(true, false, true)),
        "vdisplay" => (
            "Manage headless VirtualDisplay",
            A::mutating(false, false, false),
        ),
        "cameras" => ("List device cameras", A::read_only(true)),
        "flow" => (
            "Run declarative Maestro flow",
            A::mutating(true, false, true),
        ),
        "bench" => ("Run offline benchmark suite", A::read_only(false)),
        "estop" => (
            "Emergency stop trigger and status",
            A::mutating(false, true, false),
        ),
        "steering" => ("Inspect human steering queue", A::read_only(false)),
        "canvas" => (
            "Multi-device canvas orchestrator",
            A::mutating(true, false, true),
        ),
        _ => ("Android tool", A::mutating(true, false, true)),
    }
}

// Empty parameter contract for genuine no-argument tools (e.g. `android_capabilities`; §1.1, C01).
// Intentionally uses a non-doc comment so `schemars` emits `{"type":"object","additionalProperties":false}`
// without a redundant root `description` field.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct NoArgsParams {}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EmptySessionParams {
    /// Target Android device serial (optional when only one device is attached).
    pub serial: Option<String>,
    /// Private per-worker key for cooperative control_lock coordination.
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DevicesParams {
    /// Include discovered Wireless Debugging mDNS services.
    pub include_mdns: Option<bool>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DoctorParams {
    /// Run live device-side readiness checks (ADB, geometry, AX/helper DEX).
    pub device_checks: Option<bool>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ControlLockParams {
    /// Operation: status, acquire, renew (extend TTL, keeps the control_epoch), preempt (take over an expired/stale lock with a fresh control_epoch), release, or wait. Acquire/renew/preempt return `control_epoch`; pass it as `control_epoch` on `act` / `fill_secret` to fence stale writers (EPOCH_MISMATCH).
    pub operation: Option<String>,
    pub owner: Option<String>,
    /// Required for `acquire`, `preempt`, and `wait(auto_acquire=true)` (1-512 chars): describe the task so competing sessions know why the device is locked.
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    pub auto_acquire: Option<bool>,
    pub end_keep_awake: Option<bool>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AppsParams {
    pub serial: Option<String>,
    pub query: Option<String>,
    pub include_system: Option<bool>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RegionParam {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ObserveParams {
    pub serial: Option<String>,
    /// Element extraction mode: auto, ax, vision, hybrid, vision+ocr, ocr, or none.
    pub elements_mode: Option<String>,
    /// OCR language code (e.g. eng, kor+eng).
    pub ocr_lang: Option<String>,
    pub som: Option<bool>,
    pub grid: Option<bool>,
    pub grid_step: Option<u32>,
    pub region: Option<RegionParam>,
    pub max_dim: Option<u32>,
    pub wait_stable: Option<bool>,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    pub include_diff: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub point_coords: Option<bool>,
    /// Optional PNG path strictly confined inside private runtime dir.
    pub output_path: Option<String>,
    /// Enable local PII redaction and coordinated visual screenshot masking.
    pub privacy_redact: Option<bool>,
    /// Use reversible session-scoped pseudonyms (`<EMAIL#xxxxx>`) instead of `[REDACTED:*]`.
    pub privacy_pseudonymize: Option<bool>,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    pub display_id: Option<u32>,
    /// Render a redacted structural wireframe sketch instead of full raw pixels when supported.
    pub wireframe: Option<bool>,
    /// Attach an opt-in low-res JPEG thumbnail to the execution journal (never on sensitive/secure screens).
    pub include_thumbnail: Option<bool>,
    /// Optional scrcpy video codec (`h264`, `h265`/`hevc`, `av1`).
    pub video_codec: Option<String>,
    /// Optional host video decoder preference (`auto`, `pure_rust_h264`, `ffmpeg_vaapi`, `ffmpeg_video_toolbox`, `ffmpeg_nvdec`, `ffmpeg_software`).
    pub decoder_preference: Option<String>,
    /// Optional scrcpy camera facing (`front`, `back`, `external`) to mirror camera instead of display.
    pub camera_facing: Option<String>,
    /// Optional scrcpy camera ID (`0`, `1`, ...).
    pub camera_id: Option<String>,
    /// Compact JSON payload (default true): strip default boolean flags and repeated package/source strings on `elements` to save 30-50% tokens. Set `false` for full raw element metadata.
    pub compact: Option<bool>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReadParams {
    /// Target device serial (required when multiple Android devices are attached).
    pub serial: Option<String>,
    pub app_only: Option<bool>,
    pub interactive_only: Option<bool>,
    pub include_empty: Option<bool>,
    pub raw: Option<bool>,
    /// Compact output (default: true): omit empty structural containers and default/boilerplate AX fields, adding `center: [x, y]` for quick tapping. Set `false` for full raw AX node metadata.
    pub compact: Option<bool>,
    pub max_elements: Option<usize>,
    /// Output format: `"json"` (default) or `"tree"` (compact Aside-style indented AX DSL with structural auto-diff).
    pub format: Option<String>,
    /// Tree filter (substring, `/regex/`, or `role:<name>`); implies `format="tree"`.
    pub query: Option<String>,
    /// Optional `@eN` subtree scope; implies `format="tree"`.
    pub scope: Option<String>,
    /// Collapse tree subtrees deeper than `max_depth` (`[+M children]`); implies `format="tree"`.
    pub max_depth: Option<usize>,
    /// Budget cap in rendered tree lines (80/20 head-tail truncation); implies `format="tree"`.
    pub max_lines: Option<usize>,
    /// Structural diff mode when `format="tree"`: `"auto"` (default), `"full"`, or `"diff_only"`.
    pub diff_mode: Option<String>,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    pub display_id: Option<u32>,
    pub session_key: Option<String>,
}

/// Compact 5-tool profile multiplexed read-only descriptor parameters (`android_describe`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CompactDescribeParams {
    /// Read-only operation: status|devices|capabilities|apps|icons|read|read_tree|read_fast|ax|find|logcat|doctor|diagnose|qa|eval_task|audio_listen|visual_assert|cameras|bench|steering|canvas.
    pub op: String,
    /// Optional target device serial.
    pub serial: Option<String>,
    /// Operation-specific parameters object (e.g. `{query:"Wi-Fi"}`, `{format:"tree"}`, `{since_seq:42}`).
    pub params: Option<Map<String, Value>>,
    pub session_key: Option<String>,
}

/// Compact 5-tool profile multiplexed action parameters (`android_act`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CompactActParams {
    /// Action: tap|double_tap|long_press|fill|type_text|swipe|drag|pinch|scroll|set_slider|press_key|press_button|home|back|rotate|display_power|launch_app|terminate_app|batch|fill_secret|push|pull|dnd|otg|vdisplay|visual_query|vision_dag|canvas.
    pub action: String,
    pub serial: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    /// pixels|points|normalized|vlm1000.
    pub coord_space: Option<String>,
    /// Observe element ref (`@e5`).
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    /// AX selector DSL or label.
    pub selector: Option<String>,
    /// Expected label check.
    pub label: Option<String>,
    /// Text for type_text/fill.
    pub text: Option<String>,
    /// Swipe/scroll/rotate direction.
    pub direction: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    pub key: Option<String>,
    pub button: Option<String>,
    pub package: Option<String>,
    pub uri: Option<String>,
    pub display_id: Option<u32>,
    pub observe_after: Option<bool>,
    pub observe_delay: Option<f64>,
    pub som: Option<bool>,
    pub confirm_risky: Option<bool>,
    pub control_epoch: Option<u64>,
    /// Extra action-specific parameters (e.g. `steps` for `batch`, `secret_name` for `fill_secret`, `local_path`/`remote_path` for `push`/`pull`).
    pub params: Option<Map<String, Value>>,
    pub session_key: Option<String>,
}

/// Compact 5-tool profile multiplexed control/sync parameters (`android_control`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CompactControlParams {
    /// Control operation: lock|pause|wait|wait_auth|wait_ready|connect|record|estop|flow|vdisplay|dnd|otg|manage_workflows.
    pub op: String,
    /// Optional target device serial.
    pub serial: Option<String>,
    /// Operation-specific parameters object (e.g. `{operation:"acquire"}`, `{text:"Done",timeout:10}`).
    pub params: Option<Map<String, Value>>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FindParams {
    /// Cross-platform selector DSL (e.g. 'label~="Wi-Fi" role=toggle checked=true'). Optional when template_path or color_rgb is provided.
    pub selector: Option<String>,
    /// Optional PNG template path (strictly confined inside private runtime dir) for pure-Rust NCC template matching.
    pub template_path: Option<String>,
    /// Optional list of PNG template paths (strictly confined inside private runtime dir) for batch template matching.
    pub template_paths: Option<Vec<String>>,
    /// Optional RGB color specification ('R,G,B', 'rgb(R,G,B)', or '#RRGGBB') for pure-Rust color-region matching.
    pub color_rgb: Option<String>,
    /// Per-channel RGB tolerance (0..=255, default 16) for color_rgb matching.
    pub tolerance: Option<u8>,
    /// Minimum NCC similarity score (default 0.85) for template_path matching.
    pub min_score: Option<f64>,
    /// Visual matching method: "template" (NCC, default with template_path), "feature" (pure-Rust ORB keypoint matcher, robust to scale/rotation), or "color" (default with color_rgb).
    pub method: Option<String>,
    /// Enable multi-instance visual matching (`match_features_multi_png` / multi-match template NMS).
    pub multi: Option<bool>,
    /// Ignore chroma-key green (`#00FF00`) background pixels during template matching.
    pub green_mask: Option<bool>,
    /// Reference screen width in pixels for automatic template scaling.
    pub scale_ref_width: Option<u32>,
    /// Estimate and return 2D homography matrix during ORB feature matching.
    pub homography: Option<bool>,
    /// Match ordering: "score", "horizontal", "vertical", or "area".
    pub order_by: Option<String>,
    /// Zero-based index of the ordered match to highlight as primary target.
    pub result_index: Option<usize>,
    /// Maximum number of visual matches to return.
    pub max_matches: Option<usize>,
    pub serial: Option<String>,
    pub include_empty: Option<bool>,
    pub limit: Option<usize>,
    pub unique: Option<bool>,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    pub display_id: Option<u32>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AxParams {
    /// Target device serial (required when multiple Android devices are attached).
    pub serial: Option<String>,
    pub interactive_only: Option<bool>,
    /// Compact output (default: true): omit empty structural containers and default/boilerplate AX fields, adding `center: [x, y]`. Set `false` for full raw AX metadata.
    pub compact: Option<bool>,
    pub max_elements: Option<usize>,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    pub display_id: Option<u32>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PushParams {
    /// Local source file path strictly confined inside `<runtime_dir>/uploads/`.
    pub local_path: String,
    pub remote_path: String,
    pub serial: Option<String>,
    pub confirm_risky: Option<bool>,
    /// Optional single-use human approval token issued by the local operator approval broker.
    pub approval_token: Option<String>,
    /// Optional cryptographic HMAC-bound single-use `ApprovalReceipt` required under `AGENT_ANDROID_APPROVAL_MODE=broker_required`.
    pub approval_receipt: Option<Value>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PullParams {
    pub remote_path: String,
    pub local_path: String,
    pub overwrite: Option<bool>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ActParams {
    /// tap|double_tap|long_press|fill|swipe|drag|pinch|scroll|set_slider|multi_touch|stroke|strokes|svg_path|uhid_key|uhid_mouse|type_text|press_key|press_button|home|back|rotate|vdisplay|display_power|launch_app|terminate_app|push_file
    pub action: String,
    pub serial: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    /// pixels|points|normalized|vlm1000
    pub coord_space: Option<String>,
    /// Observe ref (@e5).
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    /// AX selector DSL or label.
    pub selector: Option<String>,
    /// Expected label check.
    pub label: Option<String>,
    /// Text for type_text/fill.
    pub text: Option<String>,
    /// Swipe/scroll/rotate dir.
    pub direction: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    /// Key name/keycode.
    pub key: Option<String>,
    /// Hardware button.
    pub button: Option<String>,
    pub count: Option<u32>,
    /// Android package.
    pub package: Option<String>,
    pub component: Option<String>,
    pub uri: Option<String>,
    pub kill_existing: Option<bool>,
    pub clear_task: Option<bool>,
    pub dismiss_ime: Option<bool>,
    /// auto|adb|clipboard|uhid
    pub type_method: Option<String>,
    pub clear: Option<bool>,
    pub submit: Option<bool>,
    pub verify: Option<bool>,
    /// Scroll target selector.
    pub until: Option<String>,
    pub max_steps: Option<usize>,
    pub observation_id: Option<String>,
    pub confirm_risky: Option<bool>,
    pub call_guard: Option<bool>,
    pub banner_guard: Option<bool>,
    /// Capture and return a fresh post-action observation when `true`.
    pub observe_after: Option<bool>,
    pub observe_delay: Option<f64>,
    pub observe_output_path: Option<String>,
    pub som: Option<bool>,
    pub scale: Option<f64>,
    pub steps: Option<usize>,
    pub display_id: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub dpi: Option<u32>,
    /// display_power state.
    pub power_on: Option<bool>,
    pub request_id: Option<String>,
    pub control_epoch: Option<u64>,
    pub value: Option<f64>,
    pub percent: Option<f64>,
    pub dx: Option<i32>,
    pub dy: Option<i32>,
    pub wheel: Option<i32>,
    pub pan: Option<i32>,
    pub buttons: Option<u8>,
    /// Multi-touch plan object.
    pub touch_plan: Option<Value>,
    /// Waypoints for stroke: [[x, y], ...] or [{"x": x, "y": y}, ...].
    pub points: Option<Vec<Value>>,
    pub strokes: Option<Vec<Value>>,
    pub svg_path: Option<String>,
    pub gap_ms: Option<u64>,
    pub local_path: Option<String>,
    pub remote_path: Option<String>,
    pub approval_token: Option<String>,
    pub approval_receipt: Option<Value>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct BatchStepSchema {
    pub action: String,
    pub serial: Option<String>,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub selector: Option<Value>,
    pub label: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    pub coord_space: Option<String>,
    pub text: Option<String>,
    pub direction: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    pub seconds: Option<f64>,
    pub count: Option<u32>,
    pub package: Option<String>,
    pub component: Option<String>,
    pub uri: Option<String>,
    pub kill_existing: Option<bool>,
    pub clear_task: Option<bool>,
    pub dismiss_ime: Option<bool>,
    pub type_method: Option<String>,
    pub key: Option<String>,
    pub button: Option<String>,
    pub clear: Option<bool>,
    pub submit: Option<bool>,
    pub verify: Option<bool>,
    pub until: Option<Value>,
    pub max_steps: Option<usize>,
    pub observation_id: Option<String>,
    pub confirm_risky: Option<bool>,
    pub call_guard: Option<bool>,
    pub banner_guard: Option<bool>,
    pub observe_after: Option<bool>,
    pub observe_delay: Option<f64>,
    pub observe_output_path: Option<String>,
    pub som: Option<bool>,
    pub scale: Option<f64>,
    pub steps: Option<usize>,
    pub display_id: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub dpi: Option<u32>,
    pub request_id: Option<String>,
    pub local_path: Option<String>,
    pub remote_path: Option<String>,
    pub session_key: Option<String>,
    pub power_on: Option<bool>,
    pub control_epoch: Option<u64>,
    pub value: Option<f64>,
    pub percent: Option<f64>,
    pub touch_plan: Option<Value>,
    pub points: Option<Vec<Value>>,
    pub strokes: Option<Vec<Value>>,
    pub svg_path: Option<String>,
    pub gap_ms: Option<u64>,
    pub dx: Option<i32>,
    pub dy: Option<i32>,
    pub wheel: Option<i32>,
    pub pan: Option<i32>,
    pub buttons: Option<u8>,
    pub approval_token: Option<String>,
    pub approval_receipt: Option<Value>,
    pub output_path: Option<String>,
    pub elements_mode: Option<String>,
    pub ocr_lang: Option<String>,
    pub max_dim: Option<u32>,
    pub region: Option<RegionParam>,
    pub grid: Option<bool>,
    pub grid_step: Option<u32>,
    pub wait_stable: Option<bool>,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    pub include_diff: Option<bool>,
    pub include_image: Option<bool>,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    pub point_coords: Option<bool>,
    pub include_base64: Option<bool>,
    pub prefer_png: Option<bool>,
    pub privacy_redact: Option<bool>,
    pub privacy_pseudonymize: Option<bool>,
    pub wireframe: Option<bool>,
    pub include_thumbnail: Option<bool>,
    pub video_codec: Option<String>,
    pub decoder_preference: Option<String>,
    pub camera_facing: Option<String>,
    pub camera_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct BatchParams {
    pub steps: Vec<BatchStepSchema>,
    pub args: Option<Map<String, Value>>,
    pub stop_on_error: Option<bool>,
    pub observe_after: Option<bool>,
    pub som: Option<bool>,
    pub serial: Option<String>,
    /// Optional fencing epoch from control_lock.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PauseParams {
    pub reason: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitParams {
    pub serial: Option<String>,
    pub text: Option<String>,
    pub gone_text: Option<String>,
    pub selector: Option<String>,
    pub screen_changed: Option<bool>,
    pub since_observation_id: Option<String>,
    /// Optional composable postcondition AST (`all`/`any`/`not`/`text`/`gone_text`/`selector`/`foreground`/`logcat_regex`/`screen_changed`).
    pub condition: Option<serde_json::Value>,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    pub display_id: Option<u32>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitAuthParams {
    pub serial: Option<String>,
    pub until_unlocked: Option<bool>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub settle: Option<f64>,
    /// Also require this text to be visible before reporting the handoff complete.
    pub expect_text: Option<String>,
    /// Also require this selector DSL query to match before reporting the handoff complete.
    pub expect_selector: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct WaitReadyParams {
    pub serial: Option<String>,
    pub wait_lock: Option<bool>,
    pub wait_unlocked: Option<bool>,
    pub wait_unpaused: Option<bool>,
    pub avoid_sensitive_apps: Option<bool>,
    pub gone_package: Option<String>,
    pub gone_packages: Option<Vec<String>>,
    pub auto_acquire: Option<bool>,
    pub owner: Option<String>,
    /// Required for `acquire`, `preempt`, and `wait(auto_acquire=true)` (1-512 chars): describe the task so competing sessions know why the device is locked.
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct LogcatParams {
    /// Action: start, read, stop, or status.
    pub action: String,
    pub serial: Option<String>,
    pub pid: Option<u32>,
    pub tags: Option<Vec<String>>,
    pub level: Option<String>,
    pub grep: Option<String>,
    pub after: Option<u64>,
    pub max: Option<usize>,
    /// Return the NEWEST `max` matching lines instead of the oldest after the cursor.
    pub tail: Option<bool>,
    pub output_path: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RecordParams {
    /// Action: start, stop, or status.
    pub action: String,
    pub serial: Option<String>,
    pub output_path: Option<String>,
    pub max_seconds: Option<f64>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ScriptParams {
    /// Inline QuickJS automation script (`android.*` / `phone.*` global SDK). Evaluate a top-level expression or IIFE `(() => { ... })()` to return a value (do not use bare top-level `return`).
    pub code: Option<String>,
    /// Named built-in or user saved script to run.
    pub name: Option<String>,
    /// Target device serial forwarded as the default for all `android.*` calls inside the script.
    pub serial: Option<String>,
    /// List available scripts only.
    pub list_only: Option<bool>,
    /// Show source of a named script.
    pub show: Option<String>,
    pub args: Option<Map<String, Value>>,
    pub timeout_s: Option<f64>,
    pub memory_mb: Option<usize>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReplParams {
    /// JavaScript expression or statements to evaluate in the persistent QuickJS REPL session (`android.*`, `phone.*`, `appGuide(pkg)`). Variables persist across turns until wiped or idle TTL expires.
    pub code: Option<String>,
    /// Explicitly wipe and reset the persistent QuickJS REPL heap before evaluating `code` (or return reset status if `code` is omitted).
    pub reset: Option<bool>,
    /// Target device serial forwarded as the default for all `android.*` calls during this turn.
    pub serial: Option<String>,
    /// Optional structured arguments bound to global `args` for this turn.
    pub args: Option<Map<String, Value>>,
    /// Per-turn wall-clock timeout in seconds (clamped to 0.05..=300).
    pub timeout_s: Option<f64>,
    /// Optional heap cap in MiB when creating a new REPL session (default 16 MiB).
    pub memory_mb: Option<usize>,
    /// Optional session key isolating persistent REPL state and control locks.
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DndParams {
    /// Action: status, on, off, priority, alarms, or none.
    pub action: String,
    pub serial: Option<String>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ConnectParams {
    /// Action: list, connect, connect-mdns, disconnect, remove, pair, enable-tcpip, or switch-usb.
    pub action: Option<String>,
    pub target: Option<String>,
    pub pairing_code: Option<String>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DiagnoseParams {
    pub device_checks: Option<bool>,
    /// Optional `.json` path strictly confined inside the private runtime dir.
    pub output_path: Option<String>,
    /// Optional `.html` report path strictly confined inside the private runtime dir.
    pub html_output_path: Option<String>,
    /// Optional interactive step-replay timeline `.html` path strictly confined inside the private runtime dir.
    pub timeline_output_path: Option<String>,
    /// Optional OTLP/JSON trace `.json` path strictly confined inside the private runtime dir.
    pub otel_output_path: Option<String>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FillSecretParams {
    /// Secret alias resolved host-side (the raw value is NEVER returned, logged or journaled).
    pub alias: String,
    /// Optional explicit secret provider: in_memory, env, keychain, or cli_vault.
    pub provider: Option<String>,
    /// Foreground package allowlist (exact name, or prefix when ending with `.`).
    pub allowed_packages: Option<Vec<String>>,
    /// Permit any foreground package that is not auth / keyguard / SystemUI or user-configured via `AGENT_ANDROID_BLOCKED_PACKAGES`.
    pub allow_any_non_sensitive: Option<bool>,
    /// Target element ref (e.g. `@e3`) from the latest observation.
    #[serde(rename = "ref")]
    pub target_ref: Option<String>,
    /// Target element selector DSL query.
    pub selector: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    /// Clear the field before typing.
    pub clear: Option<bool>,
    /// Press Enter/submit after typing.
    pub submit: Option<bool>,
    /// Pin to a specific observation (STALE_OBSERVATION when the screen changed).
    pub observation_id: Option<String>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct QaParams {
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EvalParams {
    /// TaskEval JSON spec (`{"task_id":"t1","assertions":[{"name":"fg","condition":{"op":"foreground_package","package":"com.android.chrome"}},{"name":"text","condition":{"op":"text_contains","text":"Example Domain"}}]}` — also accepts shorthand `{"foreground":"..."}` / `{"text":"..."}`). `task_id` defaults to `"inline"` if omitted.
    pub spec: Value,
    pub serial: Option<String>,
    pub display_id: Option<u32>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AudioListenParams {
    /// Capture duration in milliseconds (default: 2000, clamped to 100..=30000).
    pub duration_ms: Option<u64>,
    /// Optionally transcribe recorded audio using local Whisper.
    pub transcribe: Option<bool>,
    /// Audio capture source: `"mic"`, `"playback"`, or `"auto"`.
    pub source: Option<String>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ManageWorkflowsParams {
    /// Action: list, enable, disable, or reset.
    pub action: String,
    /// Target workflow group: core, input, vision, safety, diagnostics, or flow_eval.
    pub group: Option<String>,
    /// Optional list of workflow groups to enable or disable together.
    pub groups: Option<Vec<String>>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct VisualAssertParams {
    /// Natural-language visual assertion prompt evaluated against a PII-redacted screenshot.
    pub prompt: String,
    /// Must be explicitly `true` (and VLM env configured) or fails closed with VLM_NOT_CONFIGURED.
    pub allow_vlm: Option<bool>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct VisionDagParams {
    /// Serialized VisionDag JSON string (alternative to `dag`).
    pub dag_json: Option<String>,
    /// Inline VisionDag JSON object (alternative to `dag_json`).
    pub dag: Option<Value>,
    /// Optional entry node ID (defaults to `"entry"` or first node).
    pub entry_node: Option<String>,
    /// Maximum DAG traversal steps (default 16).
    pub max_steps: Option<usize>,
    /// Enable multi-frame reactive action/interrupt loop (requires `--allow-control`).
    pub execute: Option<bool>,
    /// Confirm risky actions when `execute: true`.
    pub confirm_risky: Option<bool>,
    /// Optional `control_epoch` from `control_lock` when `execute: true`.
    pub control_epoch: Option<u64>,
    /// Optional cryptographic HMAC-bound single-use `ApprovalReceipt` when `execute: true`.
    pub approval_receipt: Option<Value>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct OtgParams {
    /// Action: probe (read-only USB AOAv2 discovery), start_accessory, key, mouse, abs_touch, or tap.
    pub action: Option<String>,
    /// Text or key chord for `action="key"`, or `"x,y"` for `abs_touch`/`tap`.
    pub text: Option<String>,
    /// Relative mouse X delta (`-127..=127`) for `action="mouse"`.
    pub dx: Option<i32>,
    /// Relative mouse Y delta (`-127..=127`) for `action="mouse"`.
    pub dy: Option<i32>,
    /// HID mouse button bitmask for `action="mouse"`.
    pub buttons: Option<u8>,
    /// Absolute X coordinate (`0..=32767`) for `action="abs_touch"|"tap"`.
    pub x: Option<u16>,
    /// Absolute Y coordinate (`0..=32767`) for `action="abs_touch"|"tap"`.
    pub y: Option<u16>,
    pub serial: Option<String>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct VdisplayParams {
    /// Action: create, capture, handoff, park, unpark, destroy, or list.
    pub action: String,
    pub display_id: Option<u32>,
    /// Optional Android package to auto-launch onto a newly created virtual display (`action="create"`).
    pub package: Option<String>,
    /// VirtualDisplay width in pixels (default 1080).
    pub width: Option<u32>,
    /// VirtualDisplay height in pixels (default 1920).
    pub height: Option<u32>,
    /// VirtualDisplay density DPI (default 320).
    pub dpi: Option<u32>,
    pub serial: Option<String>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct VisualQueryParams {
    /// Natural-language visual query or grounding goal evaluated against a PII-redacted screenshot.
    pub prompt: String,
    /// Must be explicitly `true` (and VLM env configured) or fails closed with VLM_NOT_CONFIGURED.
    pub allow_vlm: Option<bool>,
    /// When `true`, runs `aiAct` visual action grounding (`call_vlm_visual_ground`) instead of free-form Q&A.
    pub ground: Option<bool>,
    /// When `true`, executes the grounded action via `act()` (requires `--allow-control`).
    pub execute: Option<bool>,
    /// Confirm risky actions when `execute: true`.
    pub confirm_risky: Option<bool>,
    /// Optional `control_epoch` from `control_lock` when `execute: true`.
    pub control_epoch: Option<u64>,
    /// Optional cryptographic HMAC-bound single-use `ApprovalReceipt` when `execute: true`.
    pub approval_receipt: Option<Value>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FlowParams {
    /// Inline Maestro-compatible YAML or JSON flow string (alternative to `yaml` / `spec`).
    pub flow: Option<String>,
    /// Alias for `flow`: inline Maestro-compatible YAML flow string.
    pub yaml: Option<String>,
    /// Inline Maestro-compatible JSON flow object (alternative to `flow`).
    pub spec: Option<Value>,
    /// Optional template substitution variables (`{{KEY}}`).
    pub vars: Option<Map<String, Value>>,
    pub serial: Option<String>,
    pub confirm_risky: Option<bool>,
    /// Optional `control_epoch` from `control_lock`; stale epochs fail closed with EPOCH_MISMATCH.
    pub control_epoch: Option<u64>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct BenchParams {
    /// Benchmark suite: eval, corpus, safety, latency, or all.
    pub suite: Option<String>,
    /// Optional corpus category filter (`contacts`, `clock`, `calendar`, `notes`, `files`, `settings`, `messaging`, `finance_ledger`, `recipes`, `media`, `tasks`, `cross_app`).
    pub category: Option<String>,
    /// Sample iterations for `suite="latency"` (1..=500, default 10).
    pub iterations: Option<usize>,
    /// Optional absolute p95 latency budget in milliseconds for `suite="latency"`.
    pub max_p95_ms: Option<f64>,
    /// Optional baseline p95 latency in milliseconds for `suite="latency"` regression gating.
    pub baseline_p95_ms: Option<f64>,
    /// Maximum allowed relative p95 regression percentage for `suite="latency"` (default 20.0).
    pub max_regression_pct: Option<f64>,
    /// Optional `.xml` JUnit output path strictly confined inside the private runtime dir.
    pub junit_output_path: Option<String>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct EstopParams {
    /// Action: trigger (emergency stop + pause + lock release) or status. (`clear` is OPERATOR_ONLY and refused.)
    pub action: Option<String>,
    /// Optional human-readable reason for triggering E-STOP.
    pub reason: Option<String>,
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SteeringParams {
    /// Action: peek (read-only inspection of human steering guidance). (`push` is OPERATOR_ONLY and refused.)
    pub action: Option<String>,
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CanvasParams {
    /// Operation: `observe` (default), `act`, or `status`.
    pub op: Option<String>,
    /// Optional target devices (`[alias=][platform:]device_id`); omit to auto-discover all connected devices.
    pub devices: Option<Vec<String>>,
    /// Auto-tiling layout mode (`auto`, `horizontal`, `vertical`, `grid`).
    pub layout: Option<String>,
    /// Explicit column count when `layout="grid"`.
    pub columns: Option<u32>,
    /// Maximum pixel edge per tile (default: 720).
    pub tile_max_dim: Option<u32>,
    /// Per-device timeout in milliseconds for failure isolation (default: 10000).
    pub per_device_timeout_ms: Option<u64>,
    /// Maximum concurrent device tasks (default: 4).
    pub max_concurrency: Option<usize>,
    /// Optional output PNG filename confined inside `<runtime_dir>/canvas/`.
    pub output_path: Option<String>,
    /// Include inline composite image block (default: `true` for observe).
    pub include_image: Option<bool>,
    /// Element extraction mode per tile (`auto`, `ax`, `ocr`, `none`).
    pub elements_mode: Option<String>,
    /// Overlay Set-of-Mark badges on per-tile observations.
    pub som: Option<bool>,
    /// Overlay coordinate grid on per-tile observations.
    pub grid: Option<bool>,
    /// Targeted multi-device actions when `op="act"` (each accepts `action`, `target`, namespaced `ref` like `android:e1`, `x`, `y`, `text`, `key`, `direction`, `request_id`).
    #[serde(default)]
    pub actions: Vec<Map<String, Value>>,
    /// Capture a fresh multi-device canvas observation after `op="act"`.
    pub observe_after: Option<bool>,
    /// Include `lucy-vd/canvas-event/v1` spatial canvas events in the response.
    pub include_lucy_vd_events: Option<bool>,
    /// Optional single-device serial shorthand when `devices` is omitted.
    pub serial: Option<String>,
    pub session_key: Option<String>,
}

/// Typed schema for one targeted action inside `android_canvas(op="act")`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CanvasActionSchema {
    /// Action verb (tap, type_text, swipe, home, back, launch_app, ...).
    pub action: String,
    /// Target device alias or serial.
    pub target: Option<String>,
    /// Namespaced ref (e.g. android:e1).
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub selector: Option<Value>,
    pub label: Option<String>,
    pub text: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    pub direction: Option<String>,
    pub key: Option<String>,
    pub button: Option<String>,
    pub package: Option<String>,
    pub bundle_id: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    pub clear: Option<bool>,
    pub submit: Option<bool>,
    pub confirm_risky: Option<bool>,
    pub request_id: Option<String>,
    pub observation_id: Option<String>,
    pub session_key: Option<String>,
    pub control_epoch: Option<u64>,
}

const RUST_NUMERIC_FORMATS: &[&str] = &[
    "uint", "uint8", "uint16", "uint32", "uint64", "int", "int8", "int16", "int32", "int64",
    "double", "float",
];

fn clean_schemars_node(
    node: &Value,
    defs: &BTreeMap<String, Value>,
    is_optional_prop: bool,
    depth: usize,
) -> Value {
    if depth > 24 || matches!(node, Value::Bool(_)) {
        return serde_json::json!({ "type": "object" });
    }
    let Some(map) = node.as_object() else {
        return node.clone();
    };

    // Inline local schemars definitions (`#/definitions/...` or `#/$defs/...`).
    if let Some(Value::String(ref_str)) = map.get("$ref")
        && let Some(key) = ref_str
            .strip_prefix("#/definitions/")
            .or_else(|| ref_str.strip_prefix("#/$defs/"))
        && let Some(target) = defs.get(key)
    {
        let mut inlined = clean_schemars_node(target, defs, false, depth + 1);
        if let Value::Object(ref mut obj) = inlined
            && let Some(desc) = map.get("description")
        {
            obj.insert("description".into(), desc.clone());
        }
        return inlined;
    }

    // Schemars emits `anyOf: [T, {"type": "null"}]` for `Option<Struct>`.
    // In Rust, `Option<T>` on a non-required property means optional non-nullable `T`.
    if is_optional_prop && let Some(Value::Array(variants)) = map.get("anyOf") {
        let non_null: Vec<&Value> = variants
            .iter()
            .filter(|v| {
                v.as_object()
                    .and_then(|o| o.get("type"))
                    .and_then(Value::as_str)
                    != Some("null")
            })
            .collect();
        if non_null.len() == 1 && variants.len() == 2 {
            let mut inner = clean_schemars_node(non_null[0], defs, false, depth + 1);
            if let Value::Object(ref mut obj) = inner
                && let Some(desc) = map.get("description")
            {
                obj.entry("description").or_insert_with(|| desc.clone());
            }
            return inner;
        }
    }

    let req_set: std::collections::BTreeSet<String> = map
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let mut out = Map::new();
    for (k, v) in map {
        match k.as_str() {
            "$schema" | "title" | "definitions" | "$defs" => continue,
            "format" => {
                if let Some(fmt) = v.as_str()
                    && RUST_NUMERIC_FORMATS.contains(&fmt)
                {
                    continue;
                }
                out.insert(k.clone(), v.clone());
            }
            "additionalProperties" => {
                // Eliminate bare boolean `additionalProperties: true` emitted by `Map<String, Value>`.
                if v == &Value::Bool(true) {
                    continue;
                }
                out.insert(k.clone(), v.clone());
            }
            "type" => {
                if is_optional_prop && let Value::Array(types) = v {
                    let non_null: Vec<&str> = types
                        .iter()
                        .filter_map(Value::as_str)
                        .filter(|t| *t != "null")
                        .collect();
                    if non_null.len() == 1 && types.len() == 2 {
                        out.insert("type".into(), Value::String(non_null[0].to_owned()));
                        continue;
                    }
                }
                out.insert(k.clone(), v.clone());
            }
            "properties" => {
                if let Value::Object(props) = v {
                    let mut cleaned_props = Map::new();
                    for (pk, pv) in props {
                        let is_opt = !req_set.contains(pk);
                        let mut cp = clean_schemars_node(pv, defs, is_opt, depth + 1);
                        // Untyped `serde_json::Value` emits `{}` or `{"description": "..."}` with
                        // no `type`; every such parameter in agent-android is a JSON object.
                        if let Value::Object(ref mut pobj) = cp
                            && !pobj.contains_key("type")
                            && !pobj.contains_key("anyOf")
                            && !pobj.contains_key("oneOf")
                        {
                            pobj.insert("type".into(), Value::String("object".into()));
                        }
                        cleaned_props.insert(pk.clone(), cp);
                    }
                    out.insert("properties".into(), Value::Object(cleaned_props));
                }
            }
            "items" => {
                let mut cleaned_item = match v {
                    Value::Bool(_) => serde_json::json!({ "type": "object" }),
                    other => clean_schemars_node(other, defs, false, depth + 1),
                };
                if let Value::Object(ref mut iobj) = cleaned_item
                    && !iobj.contains_key("type")
                    && !iobj.contains_key("anyOf")
                    && !iobj.contains_key("oneOf")
                {
                    iobj.insert("type".into(), Value::String("object".into()));
                }
                out.insert("items".into(), cleaned_item);
            }
            "required" => {
                if let Value::Array(arr) = v
                    && !arr.is_empty()
                {
                    let mut sorted: Vec<String> = arr
                        .iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect();
                    sorted.sort();
                    sorted.dedup();
                    out.insert(
                        "required".into(),
                        Value::Array(sorted.into_iter().map(Value::String).collect()),
                    );
                }
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }

    // Close every object that declares `properties` (and empty root objects like `NoArgsParams`).
    if out.get("type").and_then(Value::as_str) == Some("object") {
        let has_props = out
            .get("properties")
            .and_then(Value::as_object)
            .is_some_and(|p| !p.is_empty());
        if has_props {
            out.entry("additionalProperties")
                .or_insert(Value::Bool(false));
        } else if depth == 0 {
            out.remove("properties");
            out.remove("required");
            out.insert("additionalProperties".into(), Value::Bool(false));
        }
    }

    Value::Object(out)
}

fn attach_enum(schema: &mut Value, prop: &str, values: &[&str]) {
    if let Some(prop_obj) = schema
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .and_then(|p| p.get_mut(prop))
        .and_then(Value::as_object_mut)
    {
        prop_obj.insert(
            "enum".into(),
            Value::Array(
                values
                    .iter()
                    .map(|s| Value::String((*s).to_owned()))
                    .collect(),
            ),
        );
    }
}

fn stroke_points_source_schema(description: Option<&str>) -> Value {
    let mut obj = Map::new();
    obj.insert("type".into(), Value::String("array".into()));
    if let Some(desc) = description {
        obj.insert("description".into(), Value::String(desc.to_owned()));
    }
    obj.insert(
        "items".into(),
        serde_json::json!({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "x": { "type": "number" },
                        "y": { "type": "number" }
                    },
                    "required": ["x", "y"],
                    "additionalProperties": false
                },
                {
                    "type": "array",
                    "items": { "type": "number" },
                    "minItems": 2,
                    "maxItems": 2
                }
            ]
        }),
    );
    Value::Object(obj)
}

fn string_or_object_schema() -> Value {
    serde_json::json!({
        "anyOf": [
            { "type": "string" },
            { "type": "object" }
        ]
    })
}

fn set_prop_schema(schema: &mut Value, prop: &str, replacement: Value) {
    if let Some(props) = schema.get_mut("properties").and_then(Value::as_object_mut)
        && props.contains_key(prop)
    {
        props.insert(prop.to_owned(), replacement);
    }
}

/// Build the Layer-1 canonical semantic source schema for tool `suffix` (lazily cached via `OnceLock`).
fn semantic_source_schema<T: JsonSchema>(suffix: &'static str) -> Value {
    static SOURCE_SCHEMA_CACHE: OnceLock<RwLock<HashMap<&'static str, Value>>> = OnceLock::new();
    let cache = SOURCE_SCHEMA_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(guard) = cache.read()
        && let Some(hit) = guard.get(suffix)
    {
        return hit.clone();
    }

    let raw = serde_json::to_value(schema_for!(T))
        .unwrap_or_else(|_| serde_json::json!({ "type": "object", "additionalProperties": false }));
    let mut defs = BTreeMap::new();
    if let Some(map) = raw.as_object() {
        for container in ["$defs", "definitions"] {
            if let Some(Value::Object(entries)) = map.get(container) {
                for (k, v) in entries {
                    defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    let mut schema = clean_schemars_node(&raw, &defs, false, 0);

    // Attach honest closed-set enums and typed sub-schemas.
    match suffix {
        "control_lock" => {
            attach_enum(
                &mut schema,
                "operation",
                &["status", "acquire", "renew", "preempt", "release", "wait"],
            );
        }
        "observe" => {
            attach_enum(
                &mut schema,
                "elements_mode",
                &[
                    "auto",
                    "ax",
                    "vision",
                    "hybrid",
                    "vision+ocr",
                    "ocr",
                    "none",
                ],
            );
            attach_enum(&mut schema, "camera_facing", &["front", "back", "external"]);
            attach_enum(&mut schema, "video_codec", &["h264", "h265", "hevc", "av1"]);
            attach_enum(
                &mut schema,
                "decoder_preference",
                &[
                    "auto",
                    "pure_rust_h264",
                    "ffmpeg_vaapi",
                    "ffmpeg_video_toolbox",
                    "ffmpeg_nvdec",
                    "ffmpeg_software",
                ],
            );
        }
        "find" => {
            attach_enum(&mut schema, "method", &["template", "feature", "color"]);
            attach_enum(
                &mut schema,
                "order_by",
                &["score", "horizontal", "vertical", "area"],
            );
        }
        "act" => {
            attach_enum(
                &mut schema,
                "coord_space",
                &["pixels", "points", "normalized", "vlm1000"],
            );
            attach_enum(
                &mut schema,
                "type_method",
                &["auto", "adb", "clipboard", "uhid"],
            );
            set_prop_schema(
                &mut schema,
                "points",
                stroke_points_source_schema(Some(
                    "Waypoints for stroke: [[x, y], ...] or [{\"x\": x, \"y\": y}, ...].",
                )),
            );
        }
        "batch" => {
            if let Some(step_schema) = schema
                .get_mut("properties")
                .and_then(Value::as_object_mut)
                .and_then(|p| p.get_mut("steps"))
                .and_then(Value::as_object_mut)
                .and_then(|s| s.get_mut("items"))
            {
                set_prop_schema(step_schema, "points", stroke_points_source_schema(None));
                set_prop_schema(step_schema, "selector", string_or_object_schema());
                set_prop_schema(step_schema, "until", string_or_object_schema());
            }
        }
        "_canvas_action" => {
            set_prop_schema(&mut schema, "selector", string_or_object_schema());
        }
        "logcat" => {
            attach_enum(&mut schema, "action", &["start", "read", "stop", "status"]);
        }
        "record" => {
            attach_enum(&mut schema, "action", &["start", "stop", "status"]);
        }
        "dnd" => {
            attach_enum(
                &mut schema,
                "action",
                &["status", "on", "off", "priority", "alarms", "none"],
            );
        }
        "connect" => {
            attach_enum(
                &mut schema,
                "action",
                &[
                    "list",
                    "connect",
                    "connect-mdns",
                    "disconnect",
                    "remove",
                    "pair",
                    "enable-tcpip",
                    "switch-usb",
                ],
            );
        }
        "fill_secret" => {
            attach_enum(
                &mut schema,
                "provider",
                &["in_memory", "env", "keychain", "cli_vault"],
            );
        }
        "audio_listen" => {
            attach_enum(&mut schema, "source", &["mic", "playback", "auto"]);
        }
        "manage_workflows" => {
            attach_enum(
                &mut schema,
                "action",
                &["list", "enable", "disable", "reset"],
            );
            attach_enum(
                &mut schema,
                "group",
                &[
                    "core",
                    "input",
                    "vision",
                    "safety",
                    "diagnostics",
                    "flow_eval",
                ],
            );
        }
        "otg" => {
            attach_enum(
                &mut schema,
                "action",
                &[
                    "probe",
                    "start_accessory",
                    "key",
                    "mouse",
                    "abs_touch",
                    "tap",
                ],
            );
        }
        "vdisplay" => {
            attach_enum(
                &mut schema,
                "action",
                &[
                    "create", "capture", "handoff", "park", "unpark", "destroy", "list",
                ],
            );
        }
        "bench" => {
            attach_enum(
                &mut schema,
                "suite",
                &["eval", "corpus", "safety", "latency", "all"],
            );
            attach_enum(
                &mut schema,
                "category",
                &[
                    "contacts",
                    "clock",
                    "calendar",
                    "notes",
                    "files",
                    "settings",
                    "messaging",
                    "finance_ledger",
                    "recipes",
                    "media",
                    "tasks",
                    "cross_app",
                ],
            );
        }
        "estop" => {
            attach_enum(&mut schema, "action", &["status"]);
        }
        "steering" => {
            attach_enum(&mut schema, "action", &["peek"]);
        }
        "read" => {
            attach_enum(&mut schema, "format", &["json", "tree"]);
            attach_enum(&mut schema, "diff_mode", &["auto", "full", "diff_only"]);
        }
        "describe" => {
            attach_enum(
                &mut schema,
                "op",
                &[
                    "status",
                    "devices",
                    "capabilities",
                    "apps",
                    "icons",
                    "read",
                    "read_tree",
                    "read_fast",
                    "ax",
                    "find",
                    "logcat",
                    "doctor",
                    "diagnose",
                    "qa",
                    "eval_task",
                    "audio_listen",
                    "visual_assert",
                    "cameras",
                    "bench",
                    "steering",
                    "canvas",
                ],
            );
        }
        "compact_act" => {
            attach_enum(
                &mut schema,
                "coord_space",
                &["pixels", "points", "normalized", "vlm1000"],
            );
        }
        "control" => {
            attach_enum(
                &mut schema,
                "op",
                &[
                    "lock",
                    "pause",
                    "wait",
                    "wait_auth",
                    "wait_ready",
                    "connect",
                    "record",
                    "estop",
                    "flow",
                    "vdisplay",
                    "dnd",
                    "otg",
                    "manage_workflows",
                ],
            );
        }
        "canvas" => {
            attach_enum(&mut schema, "op", &["observe", "act", "status"]);
            attach_enum(
                &mut schema,
                "layout",
                &["auto", "horizontal", "vertical", "grid"],
            );
            attach_enum(&mut schema, "elements_mode", &["auto", "ax", "ocr", "none"]);
            // Replace untyped `Map<String, Value>` array items with typed closed `CanvasActionSchema`.
            let item_schema = semantic_source_schema::<CanvasActionSchema>("_canvas_action");
            if let Some(actions_prop) = schema
                .get_mut("properties")
                .and_then(Value::as_object_mut)
                .and_then(|p| p.get_mut("actions"))
                .and_then(Value::as_object_mut)
            {
                actions_prop.insert("items".into(), item_schema);
            }
        }
        _ => {}
    }

    let canonical = canonicalize_json(&schema);
    if let Ok(mut guard) = cache.write() {
        guard.insert(suffix, canonical.clone());
    }
    canonical
}

/// Compiled MCP tool catalog together with Layer-1 semantic source schemas, Layer-3 decoders,
/// and any tools withheld fail-closed under strict profiles.
#[derive(Debug, Clone)]
pub struct CompiledToolCatalog {
    pub tools: Vec<McpToolDefinition>,
    pub source_schemas: BTreeMap<String, Value>,
    pub decoders: BTreeMap<String, Decoder>,
    pub blocked_tools: BTreeMap<String, Vec<SchemaDiagnostic>>,
}

type CatalogCacheKey = (String, bool, SchemaProfile, ToolProfile);

/// Lazily build and cache the compiled MCP tool catalog for `(prefix, control_enabled, profile, tool_profile)`.
pub fn cached_compiled_tool_catalog(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
    tool_profile: ToolProfile,
) -> Arc<CompiledToolCatalog> {
    static CATALOG_CACHE: OnceLock<RwLock<HashMap<CatalogCacheKey, Arc<CompiledToolCatalog>>>> =
        OnceLock::new();
    let cache = CATALOG_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = (prefix.to_owned(), control_enabled, profile, tool_profile);
    if let Ok(guard) = cache.read()
        && let Some(hit) = guard.get(&key)
    {
        return Arc::clone(hit);
    }
    let built = Arc::new(match tool_profile {
        ToolProfile::Full => build_compiled_tool_catalog_uncached(prefix, control_enabled, profile),
        ToolProfile::Compact => {
            build_compiled_compact_tool_catalog_uncached(prefix, control_enabled, profile)
        }
        ToolProfile::Code => {
            build_compiled_code_tool_catalog_uncached(prefix, control_enabled, profile)
        }
        ToolProfile::Repl => {
            build_compiled_repl_tool_catalog_uncached(prefix, control_enabled, profile)
        }
    });
    if let Ok(mut guard) = cache.write() {
        return Arc::clone(guard.entry(key).or_insert_with(|| Arc::clone(&built)));
    }
    built
}

/// Compile one tool entry into `catalog`, failing closed (withholding the tool and recording
/// diagnostics in `blocked_tools`) whenever the target profile rejects the schema.
#[allow(clippy::too_many_arguments)]
pub fn push_compiled_tool(
    catalog: &mut CompiledToolCatalog,
    name: String,
    title: Option<String>,
    description: String,
    source_schema: Value,
    annotations: Option<McpToolAnnotations>,
    execution: Option<McpToolExecution>,
    profile: SchemaProfile,
) -> bool {
    let compiled = compile_schema_for_profile(&source_schema, profile);
    let Some(wire_schema) = compiled.wire_schema else {
        let codes: Vec<&str> = compiled
            .diagnostics
            .iter()
            .map(|d| d.code.as_str())
            .collect();
        tracing::warn!(
            tool = %name,
            profile = profile.as_str(),
            diagnostics = ?codes,
            "Withholding MCP tool whose schema failed closed under strict profile"
        );
        catalog.blocked_tools.insert(name, compiled.diagnostics);
        return false;
    };
    catalog.source_schemas.insert(name.clone(), source_schema);
    catalog.decoders.insert(name.clone(), compiled.decoder);
    catalog.tools.push(McpToolDefinition {
        name,
        title,
        description,
        input_schema: wire_schema,
        annotations,
        execution,
        meta: None,
    });
    true
}

/// Build all 41 MCP tool definitions with `prefix` (`"android_"` default or `"phone_"`),
/// returning compiled wire definitions alongside their Layer-1 source schemas and decoders.
pub fn build_compiled_tool_catalog(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    (*cached_compiled_tool_catalog(prefix, control_enabled, profile, ToolProfile::Full)).clone()
}

fn build_compiled_tool_catalog_uncached(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    let ctrl_note = if control_enabled {
        "Control is enabled for this session."
    } else {
        "Read-only session: mutating calls fail closed with CONTROL_DISABLED."
    };

    let mut catalog = CompiledToolCatalog {
        tools: Vec::with_capacity(41),
        source_schemas: BTreeMap::new(),
        decoders: BTreeMap::new(),
        blocked_tools: BTreeMap::new(),
    };

    let mut push_tool = |suffix: &str, desc: String, source_schema: Value| {
        let name = format!("{prefix}{suffix}");
        let (title, annotations) = tool_metadata(suffix);
        if push_compiled_tool(
            &mut catalog,
            name,
            Some(title.to_string()),
            desc,
            source_schema,
            Some(annotations),
            tool_supports_task(suffix).then(|| McpToolExecution {
                task_support: "optional".to_string(),
            }),
            profile,
        ) && let Some(tool) = catalog.tools.last_mut()
        {
            tool.meta = tool_ui_meta(suffix);
        }
    };

    push_tool(
        "devices",
        "List connected USB and Wireless ADB Android device serials. Use only when you need raw serial strings or mDNS wireless endpoints. Do not use to capture multi-device tiled screenshots (use android_canvas directly, which auto-discovers connected devices) or check foreground app/screen state (use android_status). Returns device serials, connection state, and optional mDNS services. Read-only.".into(),
        semantic_source_schema::<DevicesParams>("devices"),
    );
    push_tool(
        "capabilities",
        "Inspect active Rust Android bridge capabilities and policy flags. Use when verifying whether control, helper DEX, scrcpy, OCR/Vision, or safety gates are available in this session. Do not use for live device state or attached serials; use android_status or android_devices instead. Returns bridge feature flags and read-only status. Takes no arguments; read-only.".into(),
        semantic_source_schema::<NoArgsParams>("capabilities"),
    );
    push_tool(
        "status",
        "Inspect Android device status, display geometry, foreground package, lock/auth/call/banner state, and FLAG_SECURE. Use before interacting or after an unknown outcome to check screen readiness without taking a screenshot. Do not use to capture UI elements or pixels; use android_observe or android_read instead. Returns device state JSON. Read-only.".into(),
        semantic_source_schema::<EmptySessionParams>("status"),
    );
    push_tool(
        "control_lock",
        format!(
            "Inspect, acquire, renew, preempt, release, or FIFO-wait for exclusive device control lock. Use when coordinating multi-agent access or recovering from CONTROL_LOCKED. Do not use to pause for a human (use android_pause) or wait for UI/unlock readiness (use android_wait_ready). Returns lock holder, TTL, and fencing control_epoch. {ctrl_note}"
        ),
        semantic_source_schema::<ControlLockParams>("control_lock"),
    );
    push_tool(
        "apps",
        "List installed Android packages with optional name/query filter. Use when finding a package name before calling android_act(action=\"launch_app\"). Do not use to inspect icons on the current home screen (use android_icons) or launch an app (use android_act). Returns matching package IDs and labels. Read-only.".into(),
        semantic_source_schema::<AppsParams>("apps"),
    );
    push_tool(
        "icons",
        "Read launcher and app icon layout from the foreground Accessibility tree. Use when inspecting home-screen or app-drawer shortcuts and bounds. Do not use to list all installed packages (use android_apps) or capture a full screen with @eN refs (use android_observe). Returns icon labels and bounding boxes. Read-only.".into(),
        semantic_source_schema::<EmptySessionParams>("icons"),
    );
    push_tool(
        "ax",
        "Dump raw or compacted Android Accessibility hierarchy nodes (`compact=false` for full raw node tree) without taking a screenshot. Use when you need raw AX tree structure/XML-style hierarchy without pixels. Do not use for simplified screen text reading (use android_read), screenshots/@eN tap refs (use android_observe), or filtered selector search (use android_find). Returns AX node array with bounds and centers. Read-only; passwords redacted.".into(),
        semantic_source_schema::<AxParams>("ax"),
    );
    push_tool(
        "push",
        format!(
            "Push a local file onto the Android device under /data/local/tmp/ or /sdcard/Download/. Use when uploading test fixtures, media, or APKs to the phone. Do not use to download files from the phone; use android_pull instead. Returns transfer status and remote path. local_path must stay inside <runtime_dir>/uploads/. {ctrl_note}"
        ),
        semantic_source_schema::<PushParams>("push"),
    );
    push_tool(
        "pull",
        "Pull a remote file from the Android device to an owner-only 0600 local file. Use when retrieving screenshots, logs, exports, or artifacts stored on the phone. Do not use to upload files to the device; use android_push instead. Returns local file path and byte count. Read-only; local_path is confined to the runtime directory.".into(),
        semantic_source_schema::<PullParams>("pull"),
    );
    push_tool(
        "observe",
        "Capture the Android screen image and extract interactive @e1..@eN element refs via Helper DEX AX, Vision, or OCR fallback. Use before tapping or typing so you can pass pinned @eN refs to android_act. Do not use for zero-screenshot state checks (use android_status), AX-only reads (use android_read), or multi-device tiled capture (use android_canvas). Returns observation_id, refs_generation, elements, and optional inline image. Read-only; refuses raw pixels on FLAG_SECURE.".into(),
        semantic_source_schema::<ObserveParams>("observe"),
    );
    push_tool(
        "act",
        format!(
            "Perform one Android UI or device action (tap, double_tap, long_press, fill, type_text, swipe, drag, pinch, scroll, set_slider, press_key, press_button, home, back, rotate, display_power, launch_app, terminate_app, stroke, multi_touch). Use for single interactive steps with pinned @eN refs or selectors. Do not use for typing stored secrets (use android_fill_secret), multi-step sequences (use android_batch or android_script), or raw USB HID (use android_otg). Returns action outcome and optional post-action observation. Never auto-retry outcome=unknown. {ctrl_note}"
        ),
        semantic_source_schema::<ActParams>("act"),
    );
    push_tool(
        "batch",
        format!(
            "Execute an ordered list of Android actions, sleeps, and observes in one tool call with {{{{arg}}}} template expansion. Use for deterministic multi-step sequences without branching logic. Do not use for single actions (use android_act), conditional logic/loops (use android_script), or Maestro YAML flows (use android_flow). Returns per-step outcomes and optional final observation. Halts immediately on outcome=unknown. {ctrl_note}"
        ),
        semantic_source_schema::<BatchParams>("batch"),
    );
    push_tool(
        "pause",
        "Release active injected touches/keys so the human operator can interact with the phone directly. Use when handing temporary physical control to the user without triggering a hard stop. Do not use for waiting on authentication completion (use android_wait_auth) or inspecting E-STOP state (use android_estop). Returns release confirmation. Does not latch a persistent manual stop.".into(),
        semantic_source_schema::<PauseParams>("pause"),
    );
    push_tool(
        "wait",
        "Poll until a UI postcondition matches (text, gone_text, selector, screen_changed, or composable condition AST) or timeout expires. Use after an action when waiting for navigation, loading spinners, or dialogs to settle. Do not use for human login/biometric handoff (use android_wait_auth) or lock/device readiness (use android_wait_ready). Returns matched state and elapsed time. Read-only; supports optional MCP task execution.".into(),
        semantic_source_schema::<WaitParams>("wait"),
    );
    push_tool(
        "wait_auth",
        "Hand off Keyguard, BiometricPrompt, OTP, or FLAG_SECURE authentication screens to the human owner and wait until unlocked or expected UI appears. Use whenever an auth/login/biometric wall blocks automation. Do not use for generic UI loading waits (use android_wait) or control-lock waits (use android_wait_ready). Returns handoff completion status. Read-only; never guess credentials.".into(),
        semantic_source_schema::<WaitAuthParams>("wait_auth"),
    );
    push_tool(
        "wait_ready",
        "Zero-screenshot readiness wait until control_lock is free, screen is unlocked, unpaused, and outside sensitive/auth screens. Use before starting an automation workflow or when waiting for another worker's lock with optional auto_acquire. Do not use to wait for specific app text/selectors (use android_wait) or manual login handoff (use android_wait_auth). Returns readiness snapshot and optional acquired lock. auto_acquire requires control enabled.".into(),
        semantic_source_schema::<WaitReadyParams>("wait_ready"),
    );
    push_tool(
        "doctor",
        "Run host prerequisite checks and optional live Android device readiness diagnostics (ADB, geometry, Helper DEX, UIAUTOMATION_CONFLICT). Use when troubleshooting environment or connection failures. Do not use to export a full redacted diagnostic bundle/timeline (use android_diagnose) or run QA checks (use android_qa). Returns structured check results. Read-only.".into(),
        semantic_source_schema::<DoctorParams>("doctor"),
    );
    push_tool(
        "read",
        "Read normalized, human-readable screen text and interactive element summaries (Helper DEX with uiautomator fallback) without capturing pixels. Use for low-token visible copy inspection. Do not use for raw Accessibility hierarchy tree dumps (use android_ax), screenshots/@eN refs (use android_observe), or targeted selector/visual lookup (use android_find). Returns compacted elements with centers. Read-only; password fields redacted.".into(),
        semantic_source_schema::<ReadParams>("read"),
    );
    push_tool(
        "find",
        "Find UI targets by Accessibility selector DSL or locate visual targets via pure-Rust NCC template, ORB feature, or RGB color matching. Use when locating specific elements or matching an icon/color template without invoking a VLM. Do not use for natural-language visual reasoning (use android_visual_assert or android_visual_query) or full screen snapshots (use android_observe). Returns ordered matches with bounds and scores. Read-only; template paths confined to runtime dir.".into(),
        semantic_source_schema::<FindParams>("find"),
    );
    push_tool(
        "logcat",
        "Start, cursor-read, inspect status, or stop the resident Android logcat ring buffer. Use when debugging app crashes, ANRs, or backend events emitted to Android logs. Do not use for full host/device diagnostic bundles; use android_diagnose instead. Returns log lines with cursor sequence or buffer status. Output text is untrusted data; output_path is confined to runtime dir.".into(),
        semantic_source_schema::<LogcatParams>("logcat"),
    );
    push_tool(
        "record",
        format!(
            "Start, stop, or inspect Android screen recording to an owner-only 0600 MP4 file. Use when capturing video evidence of a UI repro or test run. Do not use for single-frame screenshots; use android_observe instead. Returns recording state and confined MP4 path. start/stop mutate device state. {ctrl_note}"
        ),
        semantic_source_schema::<RecordParams>("record"),
    );
    push_tool(
        "script",
        format!(
            "Run an embedded QuickJS automation script using the synchronous android.* / phone.* SDK in one call, or list/show saved scripts. Use for loops, branching, or multi-step workflows that would otherwise take many round-trips. Do not use for a single UI action (use android_act) or Maestro YAML flows (use android_flow). Returns script evaluation value and logs. Rejects async/Promise scripts (SCRIPT_ASYNC_UNSUPPORTED). {ctrl_note}"
        ),
        semantic_source_schema::<ScriptParams>("script"),
    );
    push_tool(
        "dnd",
        format!(
            "Inspect or change Android Do Not Disturb mode (status, on, off, priority, alarms, none). Use when silencing notifications during automated runs or checking current zen mode. Do not use for generic device settings navigation; use android_act instead. Returns current/updated zen_mode. Reports DND_UNSUPPORTED honestly on Android 8-9; mutations require control. {ctrl_note}"
        ),
        semantic_source_schema::<DndParams>("dnd"),
    );
    push_tool(
        "connect",
        format!(
            "Manage ADB wireless and USB endpoints (list, connect, connect-mdns, disconnect, remove, pair, enable-tcpip, switch-usb). Use when pairing or connecting over Wireless Debugging or switching transports. Do not use just to list currently attached ADB serials; use android_devices instead. Returns endpoint state. Non-list actions require control. {ctrl_note}"
        ),
        semantic_source_schema::<ConnectParams>("connect"),
    );
    push_tool(
        "diagnose",
        "Collect a secret-redacted 0600 diagnostic JSON bundle (with optional HTML report, replay timeline, or OTLP trace export) inside the private runtime directory. Use when gathering shareable incident diagnostics after failures. Do not use for quick prerequisite checks (use android_doctor) or live log streaming (use android_logcat). Returns bundle summary and confined export paths. Read-only.".into(),
        semantic_source_schema::<DiagnoseParams>("diagnose"),
    );
    push_tool(
        "fill_secret",
        format!(
            "Inject a host-stored secret by alias into a target input field without ever exposing the raw value to the model or logs. Use for passwords, API keys, or credentials stored in the local secret provider. Do not use for ordinary non-sensitive text input; use android_act(action=\"type_text\"|\"fill\") instead. Returns injection outcome without echoing the secret. Refuses auth/keyguard/FLAG_SECURE and blocked packages; requires allowed_packages or allow_any_non_sensitive and an active control lease. {ctrl_note}"
        ),
        semantic_source_schema::<FillSecretParams>("fill_secret"),
    );
    push_tool(
        "qa",
        "Run the zero-mutation read-only QA verification matrix against the connected Android device. Use when smoke-testing bridge health, AX, screenshot, and read-only contracts end-to-end. Do not use for custom TaskEval assertions (use android_eval) or offline benchmarks (use android_bench). Returns per-check QA pass/fail report. Read-only; supports optional MCP task execution.".into(),
        semantic_source_schema::<QaParams>("qa"),
    );
    push_tool(
        "eval",
        "Evaluate a deterministic TaskEval JSON postcondition spec (foreground package, text, selectors) against live device state. Use when grading task completion with structured assertions. Do not use for polling until a condition becomes true (use android_wait) or running multi-step flows (use android_flow). Returns pass/fail assertion results. Read-only.".into(),
        semantic_source_schema::<EvalParams>("eval"),
    );
    push_tool(
        "audio_listen",
        "Capture device audio (mic, playback, or auto), apply an RMS silence gate, and optionally transcribe speech locally via Whisper. Use when verifying spoken TTS output, media playback, or voice prompts on the device. Do not use for visual inspection; use android_observe instead. Returns audio metrics and optional transcript. Read-only; reports AUDIO_UNSUPPORTED honestly on API < 30.".into(),
        semantic_source_schema::<AudioListenParams>("audio_listen"),
    );
    push_tool(
        "manage_workflows",
        "List, enable, disable, or reset dynamic MCP workflow tool groups (core, input, vision, safety, diagnostics, flow_eval). Use when scoping or restoring the active MCP tool catalog for a session. Do not use to check device capabilities; use android_capabilities instead. Returns active group list and revision. Emits notifications/tools/list_changed when modified; manage_workflows itself always stays enabled.".into(),
        semantic_source_schema::<ManageWorkflowsParams>("manage_workflows"),
    );
    push_tool(
        "visual_assert",
        "Evaluate a yes/no natural-language visual assertion against a PII-redacted screenshot using an opt-in VLM. Use only when deterministic AX/selector/template checks cannot verify visual appearance. Do not use for open-ended Q&A or click grounding (use android_visual_query) or deterministic template matching (use android_find). Returns boolean verdict and rationale. Read-only; requires allow_vlm=true and VLM config; refuses FLAG_SECURE/sensitive apps.".into(),
        semantic_source_schema::<VisualAssertParams>("visual_assert"),
    );
    push_tool(
        "visual_query",
        format!(
            "Run an opt-in PII-redacted VLM visual question, visual click grounding (ground=true), or grounded action execution (execute=true). Use when AX elements are missing (e.g., canvas/WebView/game UI) and VLM reasoning is needed. Do not use for pass/fail visual assertions (use android_visual_assert) or deterministic AX actions (use android_act). Returns answer, grounded target, and optional execution result. Requires allow_vlm=true; refuses FLAG_SECURE/sensitive apps; execute=true requires control. {ctrl_note}"
        ),
        semantic_source_schema::<VisualQueryParams>("visual_query"),
    );
    push_tool(
        "vision_dag",
        format!(
            "Parse and execute a declarative multi-engine Vision DAG over a privacy-redacted screenshot and UI elements. Use for structured multi-stage visual routing pipelines with optional reactive execution (execute=true). Do not use for single template matches (use android_find) or single VLM queries (use android_visual_query). Returns node traversal trace and optional actions. Refuses FLAG_SECURE/sensitive apps; execute=true requires control. {ctrl_note}"
        ),
        semantic_source_schema::<VisionDagParams>("vision_dag"),
    );
    push_tool(
        "otg",
        format!(
            "Probe USB AOAv2 OTG hardware (probe) or inject low-level USB HID keyboard/mouse/absolute touch input. Use only when ADB input is unavailable and a physical AOAv2 OTG link is attached. Do not use for normal ADB UI automation; use android_act instead. Returns probe info or HID dispatch status. probe is read-only; HID actions require control. {ctrl_note}"
        ),
        semantic_source_schema::<OtgParams>("otg"),
    );
    push_tool(
        "vdisplay",
        format!(
            "Manage a headless non-secure Android VirtualDisplay (list, capture, create, handoff, park, unpark, destroy). Use when isolating background app automation onto a virtual display without disturbing the physical screen. Do not use to observe the main physical display; use android_observe instead. Returns display_id and metadata. list/capture are read-only; lifecycle mutations require control. {ctrl_note}"
        ),
        semantic_source_schema::<VdisplayParams>("vdisplay"),
    );
    push_tool(
        "cameras",
        "List device cameras via scrcpy camera enumeration (id, facing, supported sizes, and fps_ranges). Use before calling android_observe with camera_facing or camera_id. Do not use to capture a screen or camera frame; use android_observe instead. Returns camera descriptor array. Read-only.".into(),
        semantic_source_schema::<EmptySessionParams>("cameras"),
    );
    push_tool(
        "flow",
        format!(
            "Parse and execute a declarative Maestro-compatible YAML or JSON flow against live device state with optional {{{{KEY}}}} variable substitution. Use when running reusable end-to-end Maestro flow files. Do not use for single actions (use android_act), QuickJS scripts (use android_script), or simple JSON step batches (use android_batch). Returns flow execution report. Supports optional MCP task execution. {ctrl_note}"
        ),
        semantic_source_schema::<FlowParams>("flow"),
    );
    push_tool(
        "bench",
        "Run deterministic offline benchmark suites (eval, corpus, safety, latency, or all) with optional category filter and JUnit XML export. Use when validating agent-android regressions or measuring latency p95 gates. Do not use for live device health checks (use android_qa) or single TaskEval checks (use android_eval). Returns benchmark summary metrics. Read-only; supports optional MCP task execution.".into(),
        semantic_source_schema::<BenchParams>("bench"),
    );
    push_tool(
        "estop",
        "Inspect Emergency Stop (E-STOP) latch status (action=\"status\"). Use to check whether a human operator has halted AI mutations. Do not use to trigger or clear a manual stop (OPERATOR_ONLY; use local CLI `agent-android stop` / `agent-android resume`) or for temporary handoff (use android_pause). Returns active flag, reason, and timestamp. Read-only.".into(),
        semantic_source_schema::<EstopParams>("estop"),
    );
    push_tool(
        "steering",
        "Inspect queued human-in-the-loop steering instructions (action=\"peek\"). Use to read guidance left by the human operator during a run. Do not use to push steering messages (OPERATOR_ONLY) or wait for auth handoff (use android_wait_auth). Returns pending steering notes fenced as untrusted text. Read-only.".into(),
        semantic_source_schema::<SteeringParams>("steering"),
    );
    push_tool(
        "canvas",
        format!(
            "Capture a tiled multi-device contact-sheet screenshot (op=\"observe\"), run concurrent multi-device actions (op=\"act\"), or inspect fleet status (op=\"status\") via agent-canvas/v1. Auto-discovers connected devices when `devices` is omitted (call directly without android_devices first). Do not use for single-device observation or actions; use android_observe and android_act instead. Returns composite PNG with namespaced refs (android:<serial>:e1) and per-device timeout isolation. op=\"act\" requires control. {ctrl_note}"
        ),
        semantic_source_schema::<CanvasParams>("canvas"),
    );

    catalog
}

/// Build the compact 5-tool multiplexed MCP catalog (`describe`, `observe`, `act`, `eval`, `control`)
/// with `prefix` (`"android_"` default or `"phone_"`), achieving parity with `agent-iphone --profile compact`.
pub fn build_compiled_compact_tool_catalog(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    (*cached_compiled_tool_catalog(prefix, control_enabled, profile, ToolProfile::Compact)).clone()
}

fn build_compiled_compact_tool_catalog_uncached(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    let ctrl_note = if control_enabled {
        "Control is enabled for this session."
    } else {
        "Read-only session: mutating calls fail closed with CONTROL_DISABLED."
    };

    let mut catalog = CompiledToolCatalog {
        tools: Vec::with_capacity(5),
        source_schemas: BTreeMap::new(),
        decoders: BTreeMap::new(),
        blocked_tools: BTreeMap::new(),
    };

    let mut push_tool = |suffix: &str, desc: String, source_schema: Value| {
        let name = format!("{prefix}{suffix}");
        let (title, annotations) = tool_metadata(suffix);
        if push_compiled_tool(
            &mut catalog,
            name,
            Some(title.to_string()),
            desc,
            source_schema,
            Some(annotations),
            (suffix == "control").then(|| McpToolExecution {
                task_support: "optional".to_string(),
            }),
            profile,
        ) && let Some(tool) = catalog.tools.last_mut()
        {
            tool.meta = tool_ui_meta(suffix);
        }
    };

    push_tool(
        "describe",
        "Inspect read-only Android state multiplexed by `op`: status, devices, capabilities, apps, icons, read, read_tree, read_fast, ax, find, logcat, doctor, diagnose, qa, eval_task, audio_listen, visual_assert, cameras, bench, steering, or canvas. Use for any read-only query that does not need a screenshot. Do not use for screenshots/@eN refs (use android_observe) or mutations (use android_act). Read-only.".into(),
        semantic_source_schema::<CompactDescribeParams>("describe"),
    );
    push_tool(
        "observe",
        "Capture the Android screen and extract clickable @e1..@eN elements (compact=true by default) via Helper DEX AX, Vision, or OCR fallback. Use before acting to obtain fresh @eN refs and inline SoM image. Do not use for zero-screenshot state/tree/log queries (use android_describe) or mutations (use android_act). Read-only; refuses raw pixels on FLAG_SECURE.".into(),
        semantic_source_schema::<ObserveParams>("observe"),
    );
    push_tool(
        "act",
        format!(
            "Perform Android UI, app, file, DND, OTG, VirtualDisplay, secret-fill (`action=\"fill_secret\"`), or batched (`action=\"batch\"`) actions. Use for taps, typing, swipes, scrolls, launches, and multi-step batches with pinned @eN refs or selectors. Do not use for read-only inspection (use android_describe/android_observe), QuickJS scripts (use android_eval), or locks/waits/recording (use android_control). Never auto-retry outcome=unknown. {ctrl_note}"
        ),
        semantic_source_schema::<CompactActParams>("compact_act"),
    );
    push_tool(
        "eval",
        format!(
            "Run an embedded QuickJS Code Mode automation script (`code`) or saved script (`name`/`list_only`/`show`) using the synchronous android.*/phone.* SDK in one call. Use for loops, branching, or multi-step automation in a single turn. Rejects async/Promise scripts (SCRIPT_ASYNC_UNSUPPORTED). {ctrl_note}"
        ),
        semantic_source_schema::<ScriptParams>("script"),
    );
    push_tool(
        "control",
        format!(
            "Coordinate device lifecycle and synchronization multiplexed by `op`: lock, pause, wait, wait_auth, wait_ready, connect, record, estop (status only), flow, vdisplay, dnd, otg, or manage_workflows. Operator-only halts remain local CLI only. {ctrl_note}"
        ),
        semantic_source_schema::<CompactControlParams>("control"),
    );

    catalog
}

/// Build the 5 compact multiplexed MCP tool definitions with `prefix`.
pub fn build_compact_tool_definitions_for_profile(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> Vec<McpToolDefinition> {
    build_compiled_compact_tool_catalog(prefix, control_enabled, profile).tools
}

/// Build the 2-tool Code Mode MCP catalog (`observe` + `script`) with `prefix`.
pub fn build_compiled_code_tool_catalog(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    (*cached_compiled_tool_catalog(prefix, control_enabled, profile, ToolProfile::Code)).clone()
}

fn build_compiled_code_tool_catalog_uncached(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    let ctrl_note = if control_enabled {
        "Control is enabled for this session."
    } else {
        "Read-only session: mutating calls fail closed with CONTROL_DISABLED."
    };

    let mut catalog = CompiledToolCatalog {
        tools: Vec::with_capacity(2),
        source_schemas: BTreeMap::new(),
        decoders: BTreeMap::new(),
        blocked_tools: BTreeMap::new(),
    };

    let mut push_tool = |suffix: &str, desc: String, source_schema: Value| {
        let name = format!("{prefix}{suffix}");
        let (title, annotations) = tool_metadata(suffix);
        if push_compiled_tool(
            &mut catalog,
            name,
            Some(title.to_string()),
            desc,
            source_schema,
            Some(annotations),
            None,
            profile,
        ) && let Some(tool) = catalog.tools.last_mut()
        {
            tool.meta = tool_ui_meta(suffix);
        }
    };

    push_tool(
        "observe",
        "Capture the Android screen and extract clickable @e1..@eN elements (compact=true by default) via Helper DEX AX, Vision, or OCR fallback. Use to inspect visual state or obtain fresh @eN refs and inline SoM image. Read-only; refuses raw pixels on FLAG_SECURE.".into(),
        semantic_source_schema::<ObserveParams>("observe"),
    );
    push_tool(
        "script",
        format!(
            "Run an embedded QuickJS Code Mode automation script using the synchronous android.* / phone.* SDK and appGuide(pkg) in one call, or list/show saved scripts. Rejects async/Promise scripts (SCRIPT_ASYNC_UNSUPPORTED). {ctrl_note}"
        ),
        semantic_source_schema::<ScriptParams>("script"),
    );

    catalog
}

/// Build the 2 Code Mode MCP tool definitions (`observe` + `script`) with `prefix`.
pub fn build_code_tool_definitions_for_profile(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> Vec<McpToolDefinition> {
    build_compiled_code_tool_catalog(prefix, control_enabled, profile).tools
}

/// Build the 1-tool Sticky QuickJS REPL MCP catalog (`repl`) with `prefix`.
pub fn build_compiled_repl_tool_catalog(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    (*cached_compiled_tool_catalog(prefix, control_enabled, profile, ToolProfile::Repl)).clone()
}

fn build_compiled_repl_tool_catalog_uncached(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> CompiledToolCatalog {
    let ctrl_note = if control_enabled {
        "Control is enabled for this session (monotonically clamped to client policy)."
    } else {
        "Read-only session: read/observe/appGuide/JS succeed while mutating SDK calls fail closed with CONTROL_DISABLED."
    };

    let mut catalog = CompiledToolCatalog {
        tools: Vec::with_capacity(1),
        source_schemas: BTreeMap::new(),
        decoders: BTreeMap::new(),
        blocked_tools: BTreeMap::new(),
    };

    let suffix = "repl";
    let name = format!("{prefix}{suffix}");
    let (title, annotations) = tool_metadata(suffix);
    if push_compiled_tool(
        &mut catalog,
        name,
        Some(title.to_string()),
        format!(
            "Evaluate synchronous JavaScript in a persistent per-session QuickJS REPL (16 MiB heap cap, 10-min idle TTL) exposing android.* / phone.* and appGuide(pkg). Variables persist across turns; set reset=true to wipe heap explicitly. Enforces FIDES-Lite taint policy (TAINT_POLICY_BLOCKED), wipes automatically on taint/pause/estop/epoch changes, and rejects async/Promise scripts (SCRIPT_ASYNC_UNSUPPORTED). {ctrl_note}"
        ),
        semantic_source_schema::<ReplParams>("repl"),
        Some(annotations),
        None,
        profile,
    ) && let Some(tool) = catalog.tools.last_mut()
    {
        tool.meta = tool_ui_meta(suffix);
    }

    catalog
}

/// Build the 1-tool Sticky REPL MCP tool definition (`repl`) with `prefix`.
pub fn build_repl_tool_definitions_for_profile(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> Vec<McpToolDefinition> {
    build_compiled_repl_tool_catalog(prefix, control_enabled, profile).tools
}

/// Build all 41 MCP tool definitions with `prefix` (`"android_"` default or `"phone_"`).
pub fn build_tool_definitions_for_profile(
    prefix: &str,
    control_enabled: bool,
    profile: SchemaProfile,
) -> Vec<McpToolDefinition> {
    build_compiled_tool_catalog(prefix, control_enabled, profile).tools
}

/// Keep only the tools in `tool_profile` (`prefix` is the active `android_` / `phone_` prefix).
pub fn filter_tools_for_profile(
    all: Vec<McpToolDefinition>,
    prefix: &str,
    tool_profile: ToolProfile,
) -> Vec<McpToolDefinition> {
    all.into_iter()
        .filter(|tool| {
            let suffix = tool.name.strip_prefix(prefix).unwrap_or(&tool.name);
            tool_profile.includes(suffix)
        })
        .collect()
}

pub fn filter_tools(
    all: Vec<McpToolDefinition>,
    allowlist: Option<&[String]>,
) -> Vec<McpToolDefinition> {
    let Some(list) = allowlist else {
        return all;
    };
    if list.is_empty() {
        return all;
    }
    all.into_iter()
        .filter(|tool| {
            list.iter().any(|allowed| {
                let a = allowed.trim();
                tool.name.eq_ignore_ascii_case(a)
                    || tool
                        .name
                        .strip_prefix("android_")
                        .or_else(|| tool.name.strip_prefix("phone_"))
                        .is_some_and(|s| s.eq_ignore_ascii_case(a))
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// MCP 2025-11-25 Tasks (`tasks/list|get|result|cancel` + task-augmented `tools/call`)
// ---------------------------------------------------------------------------------------------

/// Tool suffixes that advertise `execution.taskSupport = "optional"` (long-running tools).
pub const TASK_TOOL_SUFFIXES: &[&str] = &["wait", "flow", "bench", "qa"];
pub const TASK_DEFAULT_TTL_MS: u64 = 10 * 60 * 1000;
pub const TASK_MIN_TTL_MS: u64 = 1_000;
pub const TASK_MAX_TTL_MS: u64 = 60 * 60 * 1000;
pub const TASK_POLL_INTERVAL_MS: u64 = 1_000;
pub const MAX_TASKS: usize = 128;
pub const TASK_LIST_PAGE_SIZE: usize = 50;
/// `_meta` key linking a message to its task (`tasks/result`, status notifications).
pub const RELATED_TASK_META_KEY: &str = "io.modelcontextprotocol/related-task";
/// `_meta` key for agent-android progress metadata attached to a task object.
pub const TASK_PROGRESS_META_KEY: &str = "agent-android/progress";

/// Whether the tool `suffix` (without `android_` / `phone_`) may run as an MCP task.
pub fn tool_supports_task(suffix: &str) -> bool {
    TASK_TOOL_SUFFIXES.contains(&suffix)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Working,
    InputRequired,
    Completed,
    Failed,
    Cancelled,
}

impl TaskStatus {
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Working => "working",
            Self::InputRequired => "input_required",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TaskError {
    NotFound,
    LimitReached,
    AlreadyTerminal(TaskStatus),
    /// The task ended without a result (cancelled / expired / internal error).
    NoResult(String),
}

impl TaskError {
    pub fn message(&self) -> String {
        match self {
            Self::NotFound => {
                "Task not found (unknown, expired, or owned by another session)".into()
            }
            Self::LimitReached => "Task registry is full; retry after a task finishes".into(),
            Self::AlreadyTerminal(s) => {
                format!(
                    "Cannot cancel task already in terminal status '{}'",
                    s.as_str()
                )
            }
            Self::NoResult(m) => m.clone(),
        }
    }
}

/// Immutable point-in-time view of a task (MCP `Task` object).
#[derive(Debug, Clone, PartialEq)]
pub struct TaskSnapshot {
    pub task_id: String,
    pub status: TaskStatus,
    pub status_message: Option<String>,
    pub created_at: String,
    pub last_updated_at: String,
    pub ttl_ms: u64,
    pub poll_interval_ms: u64,
    pub tool: String,
    pub progress: Option<(f64, Option<f64>, Option<String>)>,
}

impl TaskSnapshot {
    /// Serialize as the MCP 2025-11-25 `Task` object (with progress under `_meta`).
    pub fn to_json(&self) -> Value {
        let mut obj = serde_json::json!({
            "taskId": self.task_id,
            "status": self.status.as_str(),
            "createdAt": self.created_at,
            "lastUpdatedAt": self.last_updated_at,
            "ttl": self.ttl_ms,
            "pollInterval": self.poll_interval_ms,
        });
        if let Some(msg) = &self.status_message {
            obj["statusMessage"] = Value::String(msg.clone());
        }
        let mut meta = serde_json::json!({ "agent-android/tool": self.tool });
        if let Some((progress, total, message)) = &self.progress {
            let mut p = serde_json::json!({ "progress": progress });
            if let Some(t) = total {
                p["total"] = serde_json::json!(t);
            }
            if let Some(m) = message {
                p["message"] = Value::String(m.clone());
            }
            meta[TASK_PROGRESS_META_KEY] = p;
        }
        obj["_meta"] = meta;
        obj
    }
}

/// Terminal outcome of a task as returned by `tasks/result`.
#[derive(Debug, Clone, PartialEq)]
pub enum TaskOutcome {
    /// The underlying request's `result` (a `CallToolResult` for tools).
    Result(Value),
    /// The underlying request failed with a JSON-RPC error object.
    Error(Value),
}

#[derive(Debug)]
struct TaskEntry {
    id: String,
    owner: String,
    tool: String,
    status: TaskStatus,
    status_message: Option<String>,
    created: Instant,
    created_wall: SystemTime,
    updated_wall: SystemTime,
    ttl: Duration,
    progress: Option<(f64, Option<f64>, Option<String>)>,
    outcome: Option<TaskOutcome>,
    abort: Option<tokio::task::AbortHandle>,
}

impl TaskEntry {
    fn snapshot(&self) -> TaskSnapshot {
        TaskSnapshot {
            task_id: self.id.clone(),
            status: self.status,
            status_message: self.status_message.clone(),
            created_at: iso8601_utc(self.created_wall),
            last_updated_at: iso8601_utc(self.updated_wall),
            ttl_ms: self.ttl.as_millis() as u64,
            poll_interval_ms: TASK_POLL_INTERVAL_MS,
            tool: self.tool.clone(),
            progress: self.progress.clone(),
        }
    }

    fn touch(&mut self) {
        self.updated_wall = SystemTime::now();
    }
}

#[derive(Debug, Default)]
struct TaskRegistryState {
    next_seq: u64,
    tasks: BTreeMap<u64, TaskEntry>,
}

/// Bounded in-memory MCP task registry: monotonic task ids, TTL eviction, owner (session)
/// isolation, state machine (`working` / `input_required` / terminal), progress metadata and
/// abortable background execution.
#[derive(Debug)]
pub struct TaskRegistry {
    max_tasks: usize,
    state: Mutex<TaskRegistryState>,
    changed: tokio::sync::Notify,
}

impl Default for TaskRegistry {
    fn default() -> Self {
        Self::new(MAX_TASKS)
    }
}

impl TaskRegistry {
    pub fn new(max_tasks: usize) -> Self {
        Self {
            max_tasks: max_tasks.max(1),
            state: Mutex::new(TaskRegistryState::default()),
            changed: tokio::sync::Notify::new(),
        }
    }

    pub fn clamp_ttl_ms(requested: Option<u64>) -> u64 {
        requested
            .unwrap_or(TASK_DEFAULT_TTL_MS)
            .clamp(TASK_MIN_TTL_MS, TASK_MAX_TTL_MS)
    }

    fn sweep(st: &mut TaskRegistryState, now: Instant) -> (usize, Vec<tokio::task::AbortHandle>) {
        let expired: Vec<u64> = st
            .tasks
            .iter()
            .filter(|(_, t)| now.duration_since(t.created) >= t.ttl)
            .map(|(k, _)| *k)
            .collect();
        let mut aborts = Vec::new();
        for k in &expired {
            if let Some(mut t) = st.tasks.remove(k) {
                if let Some(a) = t.abort.take() {
                    aborts.push(a);
                }
            }
        }
        (expired.len(), aborts)
    }

    /// Evict tasks whose TTL (from creation) elapsed, aborting any still-running work.
    pub fn sweep_at(&self, now: Instant) -> usize {
        let (n, aborts) = {
            let mut st = self.state.lock().unwrap();
            Self::sweep(&mut st, now)
        };
        for a in &aborts {
            a.abort();
        }
        if n > 0 {
            self.changed.notify_waiters();
        }
        n
    }

    /// Drop every task of a closed session, aborting any still-running work.
    pub fn remove_owner(&self, owner: &str) -> usize {
        let aborts: Vec<Option<tokio::task::AbortHandle>> = {
            let mut st = self.state.lock().unwrap();
            let keys: Vec<u64> = st
                .tasks
                .iter()
                .filter(|(_, t)| t.owner == owner)
                .map(|(k, _)| *k)
                .collect();
            keys.iter()
                .filter_map(|k| st.tasks.remove(k))
                .map(|mut t| t.abort.take())
                .collect()
        };
        for a in aborts.iter().flatten() {
            a.abort();
        }
        self.changed.notify_waiters();
        aborts.len()
    }

    pub fn len(&self) -> usize {
        self.state.lock().unwrap().tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Create a `working` task for `owner`; evicts expired tasks first and the oldest terminal
    /// task when full. Fails with [`TaskError::LimitReached`] if every slot is still running.
    pub fn create(
        &self,
        owner: &str,
        tool: &str,
        ttl_ms: Option<u64>,
    ) -> Result<TaskSnapshot, TaskError> {
        let mut aborts = Vec::new();
        let res = {
            let mut st = self.state.lock().unwrap();
            aborts.extend(Self::sweep(&mut st, Instant::now()).1);
            while st.tasks.len() >= self.max_tasks {
                let oldest_terminal = st
                    .tasks
                    .iter()
                    .find(|(_, t)| t.status.is_terminal())
                    .map(|(k, _)| *k);
                match oldest_terminal {
                    Some(k) => {
                        st.tasks.remove(&k);
                    }
                    None => break,
                }
            }
            if st.tasks.len() >= self.max_tasks {
                Err(TaskError::LimitReached)
            } else {
                st.next_seq += 1;
                let seq = st.next_seq;
                let now_wall = SystemTime::now();
                let entry = TaskEntry {
                    id: format!("task-{seq:08}-{}", uuid::Uuid::new_v4().simple()),
                    owner: owner.to_string(),
                    tool: tool.to_string(),
                    status: TaskStatus::Working,
                    status_message: Some(format!("{tool} is running")),
                    created: Instant::now(),
                    created_wall: now_wall,
                    updated_wall: now_wall,
                    ttl: Duration::from_millis(Self::clamp_ttl_ms(ttl_ms)),
                    progress: Some((0.0, Some(1.0), Some(format!("{tool} started")))),
                    outcome: None,
                    abort: None,
                };
                let snap = entry.snapshot();
                st.tasks.insert(seq, entry);
                Ok(snap)
            }
        };
        for a in &aborts {
            a.abort();
        }
        res
    }

    fn find_mut<'a>(
        st: &'a mut TaskRegistryState,
        owner: Option<&str>,
        id: &str,
    ) -> Option<&'a mut TaskEntry> {
        st.tasks
            .values_mut()
            .find(|t| t.id == id && owner.is_none_or(|o| t.owner == o))
    }

    pub fn attach_abort(&self, id: &str, handle: tokio::task::AbortHandle) {
        let mut st = self.state.lock().unwrap();
        match Self::find_mut(&mut st, None, id) {
            Some(t) if !t.status.is_terminal() => t.abort = Some(handle),
            _ => handle.abort(),
        }
    }

    pub fn get(&self, owner: &str, id: &str) -> Result<TaskSnapshot, TaskError> {
        let mut st = self.state.lock().unwrap();
        let _ = Self::sweep(&mut st, Instant::now());
        Self::find_mut(&mut st, Some(owner), id)
            .map(|t| t.snapshot())
            .ok_or(TaskError::NotFound)
    }

    /// Paginated listing (oldest first). `cursor` is the opaque value of a previous page.
    pub fn list(
        &self,
        owner: &str,
        cursor: Option<&str>,
        page_size: usize,
    ) -> Result<(Vec<TaskSnapshot>, Option<String>), TaskError> {
        let after: u64 = match cursor {
            None => 0,
            Some(c) => c
                .strip_prefix("t:")
                .and_then(|n| n.parse().ok())
                .ok_or(TaskError::NotFound)?,
        };
        let page = page_size.clamp(1, TASK_LIST_PAGE_SIZE);
        let mut st = self.state.lock().unwrap();
        let _ = Self::sweep(&mut st, Instant::now());
        let mut matching = st
            .tasks
            .range((std::ops::Bound::Excluded(after), std::ops::Bound::Unbounded))
            .filter(|(_, t)| t.owner == owner);
        let mut out = Vec::new();
        let mut last_seq = 0;
        for (seq, t) in matching.by_ref().take(page) {
            last_seq = *seq;
            out.push(t.snapshot());
        }
        let next = matching.next().map(|_| format!("t:{last_seq}"));
        Ok((out, next))
    }

    /// Cancel a non-terminal task (aborting its work). Terminal tasks cannot be cancelled.
    pub fn cancel(&self, owner: &str, id: &str) -> Result<TaskSnapshot, TaskError> {
        let (snap, abort) = {
            let mut st = self.state.lock().unwrap();
            let t = Self::find_mut(&mut st, Some(owner), id).ok_or(TaskError::NotFound)?;
            if t.status.is_terminal() {
                return Err(TaskError::AlreadyTerminal(t.status));
            }
            t.status = TaskStatus::Cancelled;
            t.status_message = Some("Cancelled by client request".into());
            t.outcome = None;
            t.touch();
            (t.snapshot(), t.abort.take())
        };
        if let Some(a) = abort {
            a.abort();
        }
        self.changed.notify_waiters();
        Ok(snap)
    }

    /// Record the underlying result. `isError: true` tool results move the task to `failed`.
    /// No-op (returns `None`) if the task already reached a terminal status (e.g. cancelled).
    pub fn complete(&self, id: &str, result: Value) -> Option<TaskSnapshot> {
        let is_err = result.get("isError").and_then(Value::as_bool) == Some(true);
        let snap = {
            let mut st = self.state.lock().unwrap();
            let t = Self::find_mut(&mut st, None, id)?;
            if t.status.is_terminal() {
                return None;
            }
            t.status = if is_err {
                TaskStatus::Failed
            } else {
                TaskStatus::Completed
            };
            t.status_message = Some(if is_err {
                "Tool returned an error result".into()
            } else {
                "Completed".into()
            });
            t.progress = Some((
                1.0,
                Some(1.0),
                Some(t.status_message.clone().unwrap_or_default()),
            ));
            t.outcome = Some(TaskOutcome::Result(result));
            t.abort = None;
            t.touch();
            t.snapshot()
        };
        self.changed.notify_waiters();
        Some(snap)
    }

    pub fn fail(&self, id: &str, error: Value) -> Option<TaskSnapshot> {
        let snap = {
            let mut st = self.state.lock().unwrap();
            let t = Self::find_mut(&mut st, None, id)?;
            if t.status.is_terminal() {
                return None;
            }
            t.status = TaskStatus::Failed;
            t.status_message = error
                .get("message")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .or_else(|| Some("Task failed".into()));
            t.outcome = Some(TaskOutcome::Error(error));
            t.abort = None;
            t.touch();
            t.snapshot()
        };
        self.changed.notify_waiters();
        Some(snap)
    }

    pub fn set_progress(
        &self,
        id: &str,
        progress: f64,
        total: Option<f64>,
        message: Option<String>,
    ) -> Option<TaskSnapshot> {
        let mut st = self.state.lock().unwrap();
        let t = Self::find_mut(&mut st, None, id)?;
        if t.status.is_terminal() {
            return None;
        }
        t.progress = Some((progress, total, message));
        t.touch();
        Some(t.snapshot())
    }

    /// Move `working -> input_required` (waiting on an elicitation answer).
    pub fn set_input_required(&self, id: &str, message: &str) -> Option<TaskSnapshot> {
        self.transition_live(id, TaskStatus::InputRequired, message)
    }

    /// Move `input_required -> working` once the human answered.
    pub fn resume_working(&self, id: &str, message: &str) -> Option<TaskSnapshot> {
        self.transition_live(id, TaskStatus::Working, message)
    }

    fn transition_live(&self, id: &str, to: TaskStatus, message: &str) -> Option<TaskSnapshot> {
        let snap = {
            let mut st = self.state.lock().unwrap();
            let t = Self::find_mut(&mut st, None, id)?;
            if t.status.is_terminal() {
                return None;
            }
            t.status = to;
            t.status_message = Some(message.to_string());
            t.touch();
            t.snapshot()
        };
        self.changed.notify_waiters();
        Some(snap)
    }

    /// Block until the task is terminal (`tasks/result`) and return its outcome.
    pub async fn wait_result(&self, owner: &str, id: &str) -> Result<TaskOutcome, TaskError> {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut st = self.state.lock().unwrap();
                let _ = Self::sweep(&mut st, Instant::now());
                let t = Self::find_mut(&mut st, Some(owner), id).ok_or(TaskError::NotFound)?;
                match (t.status, t.outcome.clone()) {
                    (TaskStatus::Cancelled, _) => {
                        return Err(TaskError::NoResult("Task was cancelled".into()));
                    }
                    (s, Some(o)) if s.is_terminal() => return Ok(o),
                    (s, None) if s.is_terminal() => {
                        return Err(TaskError::NoResult("Task ended without a result".into()));
                    }
                    _ => {}
                }
            }
            notified.await;
        }
    }
}

/// RFC 3339 UTC timestamp (`2025-11-25T12:00:00Z`) without a date/time dependency.
pub fn iso8601_utc(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

// ---------------------------------------------------------------------------------------------
// MCP 2025-11-25 Elicitation (`elicitation/create`, form + url modes)
// ---------------------------------------------------------------------------------------------

/// Client-declared elicitation support (`initialize.params.capabilities.elicitation`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClientElicitationCaps {
    pub form: bool,
    pub url: bool,
}

impl ClientElicitationCaps {
    /// Parse client capabilities. `"elicitation": {}` means form mode only (spec back-compat).
    pub fn from_client_capabilities(caps: &Value) -> Self {
        let Some(e) = caps.get("elicitation").and_then(Value::as_object) else {
            return Self::default();
        };
        let form = e.contains_key("form") || e.is_empty();
        let url = e.contains_key("url");
        Self { form, url }
    }

    pub const fn any(self) -> bool {
        self.form || self.url
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationError {
    /// Client did not declare the needed elicitation mode.
    Unsupported(&'static str),
    /// Form mode MUST NOT collect secrets (PIN / OTP / password ...): hand off via URL / wait_auth.
    SensitiveField(String),
    InvalidSchema(String),
    InvalidUrl(String),
    InvalidResponse(String),
}

impl ElicitationError {
    pub fn message(&self) -> String {
        match self {
            Self::Unsupported(m) => format!("Client does not support elicitation mode '{m}'"),
            Self::SensitiveField(f) => format!(
                "Refusing to request sensitive field '{f}' via form elicitation; use android_wait_auth / URL mode"
            ),
            Self::InvalidSchema(m) => format!("Invalid elicitation schema: {m}"),
            Self::InvalidUrl(m) => format!("Invalid elicitation URL: {m}"),
            Self::InvalidResponse(m) => format!("Invalid elicitation response: {m}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationFieldKind {
    String {
        min_length: Option<u64>,
        max_length: Option<u64>,
    },
    Number {
        minimum: Option<f64>,
        maximum: Option<f64>,
    },
    Integer {
        minimum: Option<i64>,
        maximum: Option<i64>,
    },
    Boolean {
        default: Option<bool>,
    },
    Enum {
        values: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ElicitationField {
    pub name: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub required: bool,
    pub kind: ElicitationFieldKind,
}

/// Flat primitive-only `requestedSchema` (the only shape MCP form elicitation permits).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ElicitationSchema {
    pub fields: Vec<ElicitationField>,
}

fn is_sensitive_field_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let segments: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    const EXACT: &[&str] = &["pin", "otp", "cvv", "cvc", "ssn", "2fa", "mfa", "totp"];
    const SUBSTR: &[&str] = &[
        "password",
        "passwd",
        "passcode",
        "secret",
        "token",
        "credential",
        "apikey",
        "seed",
        "mnemonic",
        "privatekey",
    ];
    segments.iter().any(|s| EXACT.contains(s))
        || SUBSTR
            .iter()
            .any(|w| lower.replace(['_', '-'], "").contains(w))
}

/// Return `true` when `action` names a local-terminal-only `OPERATOR_ONLY` control that
/// must never be delegated through MCP elicitation.
pub fn is_operator_only_action(action: &str) -> bool {
    let lower = action.trim().to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("android_")
        .or_else(|| lower.strip_prefix("phone_"))
        .unwrap_or(&lower);
    matches!(
        stripped,
        "resume"
            | "estop_clear"
            | "estop_clear_local"
            | "quarantine_clear"
            | "quarantine_clear_local"
    )
}

impl ElicitationSchema {
    /// The canonical risky-action confirmation form: required boolean `confirm` + optional note.
    pub fn confirmation() -> Self {
        Self {
            fields: vec![
                ElicitationField {
                    name: "confirm".into(),
                    title: Some("Confirm".into()),
                    description: Some("Allow this action to proceed?".into()),
                    required: true,
                    kind: ElicitationFieldKind::Boolean {
                        default: Some(false),
                    },
                },
                ElicitationField {
                    name: "note".into(),
                    title: Some("Note".into()),
                    description: Some("Optional comment for the audit log".into()),
                    required: false,
                    kind: ElicitationFieldKind::String {
                        min_length: None,
                        max_length: Some(280),
                    },
                },
            ],
        }
    }

    /// Non-sensitive `ask_human` elicitation form (either enum choices or free-text answer).
    pub fn ask_human(prompt_label: Option<&str>, choices: Option<Vec<String>>) -> Self {
        let desc = prompt_label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Provide human guidance for the Android automation step")
            .to_string();
        let primary = match choices {
            Some(values) if !values.is_empty() => ElicitationField {
                name: "choice".into(),
                title: Some("Selection".into()),
                description: Some(desc),
                required: true,
                kind: ElicitationFieldKind::Enum { values },
            },
            _ => ElicitationField {
                name: "answer".into(),
                title: Some("Answer".into()),
                description: Some(desc),
                required: true,
                kind: ElicitationFieldKind::String {
                    min_length: Some(1),
                    max_length: Some(500),
                },
            },
        };
        Self {
            fields: vec![
                primary,
                ElicitationField {
                    name: "note".into(),
                    title: Some("Additional Note".into()),
                    description: Some("Optional non-sensitive context".into()),
                    required: false,
                    kind: ElicitationFieldKind::String {
                        min_length: None,
                        max_length: Some(280),
                    },
                },
            ],
        }
    }

    /// High-risk action approval confirmation form (`confirm` default `false` + optional `reason`).
    pub fn high_risk_approval(action_summary: &str) -> Self {
        let summary = if action_summary.trim().is_empty() {
            "Approve this high-risk Android action?"
        } else {
            action_summary.trim()
        };
        Self {
            fields: vec![
                ElicitationField {
                    name: "confirm".into(),
                    title: Some("Approve High-Risk Action".into()),
                    description: Some(summary.to_string()),
                    required: true,
                    kind: ElicitationFieldKind::Boolean {
                        default: Some(false),
                    },
                },
                ElicitationField {
                    name: "reason".into(),
                    title: Some("Reason".into()),
                    description: Some("Optional audit reason for approval or rejection".into()),
                    required: false,
                    kind: ElicitationFieldKind::String {
                        min_length: None,
                        max_length: Some(280),
                    },
                },
            ],
        }
    }

    pub fn validate(&self) -> Result<(), ElicitationError> {
        if self.fields.is_empty() || self.fields.len() > 16 {
            return Err(ElicitationError::InvalidSchema(
                "form must have 1..=16 fields".into(),
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for f in &self.fields {
            if f.name.is_empty() || !seen.insert(f.name.as_str()) {
                return Err(ElicitationError::InvalidSchema(format!(
                    "empty or duplicate field '{}'",
                    f.name
                )));
            }
            if is_sensitive_field_name(&f.name) {
                return Err(ElicitationError::SensitiveField(f.name.clone()));
            }
            if let ElicitationFieldKind::Enum { values } = &f.kind {
                if values.is_empty() {
                    return Err(ElicitationError::InvalidSchema(format!(
                        "enum field '{}' has no values",
                        f.name
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        let mut props = Map::new();
        let mut required = Vec::new();
        for f in &self.fields {
            let mut p = Map::new();
            match &f.kind {
                ElicitationFieldKind::String {
                    min_length,
                    max_length,
                } => {
                    p.insert("type".into(), "string".into());
                    if let Some(v) = min_length {
                        p.insert("minLength".into(), (*v).into());
                    }
                    if let Some(v) = max_length {
                        p.insert("maxLength".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Number { minimum, maximum } => {
                    p.insert("type".into(), "number".into());
                    if let Some(v) = minimum {
                        p.insert("minimum".into(), (*v).into());
                    }
                    if let Some(v) = maximum {
                        p.insert("maximum".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Integer { minimum, maximum } => {
                    p.insert("type".into(), "integer".into());
                    if let Some(v) = minimum {
                        p.insert("minimum".into(), (*v).into());
                    }
                    if let Some(v) = maximum {
                        p.insert("maximum".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Boolean { default } => {
                    p.insert("type".into(), "boolean".into());
                    if let Some(v) = default {
                        p.insert("default".into(), (*v).into());
                    }
                }
                ElicitationFieldKind::Enum { values } => {
                    p.insert("type".into(), "string".into());
                    p.insert("enum".into(), Value::from(values.clone()));
                }
            }
            if let Some(t) = &f.title {
                p.insert("title".into(), t.clone().into());
            }
            if let Some(d) = &f.description {
                p.insert("description".into(), d.clone().into());
            }
            if f.required {
                required.push(Value::String(f.name.clone()));
            }
            props.insert(f.name.clone(), Value::Object(p));
        }
        let mut schema = serde_json::json!({ "type": "object", "properties": props });
        if !required.is_empty() {
            schema["required"] = Value::Array(required);
        }
        schema
    }
}

/// Build an `elicitation/create` form-mode JSON-RPC request.
pub fn build_form_elicitation_request(
    id: Value,
    message: &str,
    schema: &ElicitationSchema,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    if !caps.form {
        return Err(ElicitationError::Unsupported("form"));
    }
    schema.validate()?;
    Ok(serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "elicitation/create",
        "params": {
            "mode": "form",
            "message": message,
            "requestedSchema": schema.to_json(),
        }
    }))
}

/// Build an `elicitation/create` URL-mode request (auth / sensitive-interaction handoff).
/// Only `https://` URLs and loopback `http://` URLs without userinfo are accepted.
pub fn build_url_elicitation_request(
    id: Value,
    message: &str,
    url: &str,
    elicitation_id: &str,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    if !caps.url {
        return Err(ElicitationError::Unsupported("url"));
    }
    let rest = url
        .strip_prefix("https://")
        .map(|r| (true, r))
        .or_else(|| url.strip_prefix("http://").map(|r| (false, r)))
        .ok_or_else(|| {
            ElicitationError::InvalidUrl("scheme must be https or loopback http".into())
        })?;
    let authority = rest.1.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || url.chars().any(char::is_control) {
        return Err(ElicitationError::InvalidUrl(
            "empty host, userinfo, or control characters".into(),
        ));
    }
    let host = authority
        .strip_prefix('[')
        .and_then(|r| r.split(']').next())
        .unwrap_or_else(|| authority.rsplit_once(':').map_or(authority, |(h, _)| h));
    let loopback = matches!(host, "127.0.0.1" | "localhost" | "::1");
    if !rest.0 && !loopback {
        return Err(ElicitationError::InvalidUrl(
            "plain http is only allowed for loopback hosts".into(),
        ));
    }
    if elicitation_id.is_empty() {
        return Err(ElicitationError::InvalidSchema(
            "elicitationId is empty".into(),
        ));
    }
    Ok(serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "elicitation/create",
        "params": {
            "mode": "url",
            "message": message,
            "url": url,
            "elicitationId": elicitation_id,
        }
    }))
}

/// Build `notifications/elicitation/complete` for a URL-mode elicitation.
pub fn build_elicitation_complete_notification(elicitation_id: &str) -> Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "method": "notifications/elicitation/complete",
        "params": { "elicitationId": elicitation_id }
    })
}

/// Build a form-mode `elicitation/create` request for `ask_human`.
pub fn build_ask_human_elicitation_request(
    id: Value,
    question: &str,
    choices: Option<Vec<String>>,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    let schema = ElicitationSchema::ask_human(Some(question), choices);
    build_form_elicitation_request(id, question, &schema, caps)
}

/// Build a URL-mode `elicitation/create` request for out-of-band authentication handoff.
pub fn build_auth_handoff_elicitation_request(
    id: Value,
    message: &str,
    handoff_url: &str,
    elicitation_id: &str,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    build_url_elicitation_request(id, message, handoff_url, elicitation_id, caps)
}

/// Build a form-mode `elicitation/create` request for high-risk action approval.
/// Refuses `OPERATOR_ONLY` controls (`resume`, `estop_clear`, `quarantine_clear`).
pub fn build_high_risk_approval_elicitation_request(
    id: Value,
    action_name: &str,
    summary: &str,
    caps: ClientElicitationCaps,
) -> Result<Value, ElicitationError> {
    if is_operator_only_action(action_name) {
        return Err(ElicitationError::InvalidSchema(
            "OPERATOR_ONLY actions cannot be approved via MCP elicitation".into(),
        ));
    }
    let schema = ElicitationSchema::high_risk_approval(summary);
    build_form_elicitation_request(id, summary, &schema, caps)
}

/// Build a structured graceful-fallback payload when the connected MCP client does not
/// advertise elicitation support (or declines the needed mode).
pub fn build_elicitation_fallback(
    kind: &str,
    message: &str,
    url: Option<&str>,
    schema: Option<&ElicitationSchema>,
    reason: &str,
) -> Value {
    let recommended_tool = match kind {
        "auth_handoff" => "android_wait_auth",
        "high_risk_approval" => "android_pause",
        _ => "android_pause",
    };
    let mut payload = serde_json::json!({
        "ok": false,
        "elicitation_supported": false,
        "fallback": true,
        "kind": kind,
        "reason": reason,
        "message": message,
        "recommended_tool": recommended_tool,
    });
    if let Some(u) = url.map(str::trim).filter(|s| !s.is_empty()) {
        payload["handoff_url"] = Value::String(u.to_string());
    }
    if let Some(s) = schema {
        payload["requestedSchema"] = s.to_json();
    }
    payload
}

#[derive(Debug, Clone, PartialEq)]
pub enum ElicitationOutcome {
    Accepted(Map<String, Value>),
    Declined,
    Cancelled,
}

impl ElicitationOutcome {
    /// `true` only for an accepted form whose boolean `confirm` field is `true`.
    pub fn is_confirmed(&self) -> bool {
        matches!(self, Self::Accepted(c) if c.get("confirm").and_then(Value::as_bool) == Some(true))
    }

    /// Return the primary string value (`choice` or `answer`) from an accepted `ask_human` form.
    pub fn selected_value(&self) -> Option<String> {
        match self {
            Self::Accepted(c) => c
                .get("choice")
                .or_else(|| c.get("answer"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            _ => None,
        }
    }
}

/// Parse and validate a client's `ElicitResult` (`action` + `content`) against `schema`.
/// Pass `None` for URL-mode responses (no content expected).
pub fn parse_elicitation_result(
    schema: Option<&ElicitationSchema>,
    result: &Value,
) -> Result<ElicitationOutcome, ElicitationError> {
    let action = result
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| ElicitationError::InvalidResponse("missing action".into()))?;
    match action {
        "decline" => return Ok(ElicitationOutcome::Declined),
        "cancel" => return Ok(ElicitationOutcome::Cancelled),
        "accept" => {}
        other => {
            return Err(ElicitationError::InvalidResponse(format!(
                "unknown action '{other}'"
            )));
        }
    }
    let Some(schema) = schema else {
        return Ok(ElicitationOutcome::Accepted(Map::new()));
    };
    let content = result
        .get("content")
        .and_then(Value::as_object)
        .ok_or_else(|| ElicitationError::InvalidResponse("accept without content object".into()))?;
    for key in content.keys() {
        if !schema.fields.iter().any(|f| &f.name == key) {
            return Err(ElicitationError::InvalidResponse(format!(
                "unexpected field '{key}'"
            )));
        }
    }
    for f in &schema.fields {
        let Some(v) = content.get(&f.name) else {
            if f.required {
                return Err(ElicitationError::InvalidResponse(format!(
                    "missing required field '{}'",
                    f.name
                )));
            }
            continue;
        };
        let bad =
            |why: &str| ElicitationError::InvalidResponse(format!("field '{}' {why}", f.name));
        match &f.kind {
            ElicitationFieldKind::String {
                min_length,
                max_length,
            } => {
                let s = v.as_str().ok_or_else(|| bad("must be a string"))?;
                let n = s.chars().count() as u64;
                if min_length.is_some_and(|m| n < m) || max_length.is_some_and(|m| n > m) {
                    return Err(bad("violates length bounds"));
                }
            }
            ElicitationFieldKind::Number { minimum, maximum } => {
                let n = v.as_f64().ok_or_else(|| bad("must be a number"))?;
                if minimum.is_some_and(|m| n < m) || maximum.is_some_and(|m| n > m) {
                    return Err(bad("out of range"));
                }
            }
            ElicitationFieldKind::Integer { minimum, maximum } => {
                let n = v.as_i64().ok_or_else(|| bad("must be an integer"))?;
                if minimum.is_some_and(|m| n < m) || maximum.is_some_and(|m| n > m) {
                    return Err(bad("out of range"));
                }
            }
            ElicitationFieldKind::Boolean { .. } => {
                v.as_bool().ok_or_else(|| bad("must be a boolean"))?;
            }
            ElicitationFieldKind::Enum { values } => {
                let s = v.as_str().ok_or_else(|| bad("must be a string"))?;
                if !values.iter().any(|x| x == s) {
                    return Err(bad("is not an allowed value"));
                }
            }
        }
    }
    Ok(ElicitationOutcome::Accepted(content.clone()))
}

#[cfg(test)]
mod task_elicitation_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn iso8601_known_epochs() {
        assert_eq!(iso8601_utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        assert_eq!(
            iso8601_utc(UNIX_EPOCH + Duration::from_secs(1_764_072_000)),
            "2025-11-25T12:00:00Z"
        );
        assert_eq!(
            iso8601_utc(UNIX_EPOCH + Duration::from_secs(951_782_400)),
            "2000-02-29T00:00:00Z"
        );
    }

    #[test]
    fn task_support_is_limited_to_long_running_tools() {
        let defs = build_tool_definitions_for_profile("android_", true, SchemaProfile::default());
        for d in &defs {
            let suffix = d.name.strip_prefix("android_").unwrap();
            assert_eq!(
                d.execution.is_some(),
                ["wait", "flow", "bench", "qa"].contains(&suffix),
                "{suffix}"
            );
            assert!(!suffix.contains("resume") && !suffix.contains("clear"));
        }
        let wait = defs.iter().find(|d| d.name == "android_wait").unwrap();
        assert_eq!(
            serde_json::to_value(wait).unwrap()["execution"]["taskSupport"],
            "optional"
        );
    }

    #[tokio::test]
    async fn registry_lifecycle_ttl_cancel_and_isolation() {
        let reg = TaskRegistry::new(2);
        let a = reg.create("s1", "android_wait", Some(60_000)).unwrap();
        let b = reg.create("s1", "android_flow", None).unwrap();
        assert!(a.task_id < b.task_id, "monotonic ids");
        assert_eq!(a.status, TaskStatus::Working);
        // Full with two running tasks: refuse.
        assert_eq!(reg.create("s1", "x", None), Err(TaskError::LimitReached));
        // Other session cannot see/cancel.
        assert_eq!(reg.get("s2", &a.task_id), Err(TaskError::NotFound));
        assert_eq!(reg.cancel("s2", &a.task_id), Err(TaskError::NotFound));
        let (listed, next) = reg.list("s1", None, 1).unwrap();
        assert_eq!(listed.len(), 1);
        let (rest, none) = reg.list("s1", next.as_deref(), 1).unwrap();
        assert_eq!((rest.len(), none), (1, None));
        assert!(reg.list("s1", Some("bogus"), 1).is_err());

        reg.set_input_required(&a.task_id, "need human").unwrap();
        assert_eq!(
            reg.get("s1", &a.task_id).unwrap().status,
            TaskStatus::InputRequired
        );
        reg.resume_working(&a.task_id, "ok").unwrap();

        let c = reg.cancel("s1", &a.task_id).unwrap();
        assert_eq!(c.status, TaskStatus::Cancelled);
        assert_eq!(
            reg.cancel("s1", &a.task_id),
            Err(TaskError::AlreadyTerminal(TaskStatus::Cancelled))
        );
        assert!(
            reg.complete(&a.task_id, json!({})).is_none(),
            "no resurrection"
        );
        assert!(matches!(
            reg.wait_result("s1", &a.task_id).await,
            Err(TaskError::NoResult(_))
        ));

        // Terminal task evicted to make room.
        assert!(reg.complete(&b.task_id, json!({"isError": true})).is_some());
        assert_eq!(
            reg.get("s1", &b.task_id).unwrap().status,
            TaskStatus::Failed
        );
        reg.create("s1", "android_qa", None).unwrap();
        assert_eq!(reg.len(), 2);

        // TTL eviction.
        let evicted = reg.sweep_at(Instant::now() + Duration::from_secs(3_601));
        assert_eq!(evicted, 2);
        assert!(reg.is_empty());
    }

    #[tokio::test]
    async fn wait_result_unblocks_on_complete() {
        let reg = std::sync::Arc::new(TaskRegistry::default());
        let t = reg.create("s", "android_wait", None).unwrap();
        let r2 = reg.clone();
        let id = t.task_id.clone();
        let waiter = tokio::spawn(async move { r2.wait_result("s", &id).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        reg.complete(&t.task_id, json!({"content": [], "isError": false}));
        let out = waiter.await.unwrap().unwrap();
        assert!(matches!(out, TaskOutcome::Result(_)));
        assert_eq!(TaskRegistry::clamp_ttl_ms(Some(1)), TASK_MIN_TTL_MS);
        assert_eq!(TaskRegistry::clamp_ttl_ms(Some(u64::MAX)), TASK_MAX_TTL_MS);
    }

    #[test]
    fn elicitation_form_build_and_validate() {
        let caps = ClientElicitationCaps::from_client_capabilities(&json!({"elicitation": {}}));
        assert!(caps.form && !caps.url);
        let schema = ElicitationSchema::confirmation();
        let req = build_form_elicitation_request(json!("e1"), "Tap Send?", &schema, caps).unwrap();
        assert_eq!(req["method"], "elicitation/create");
        assert_eq!(req["params"]["requestedSchema"]["required"][0], "confirm");
        assert_eq!(
            build_form_elicitation_request(
                json!(1),
                "x",
                &schema,
                ClientElicitationCaps::default()
            ),
            Err(ElicitationError::Unsupported("form"))
        );

        let ok = parse_elicitation_result(
            Some(&schema),
            &json!({"action":"accept","content":{"confirm":true,"note":"ok"}}),
        )
        .unwrap();
        assert!(ok.is_confirmed());
        assert!(
            !parse_elicitation_result(Some(&schema), &json!({"action":"decline"}))
                .unwrap()
                .is_confirmed()
        );
        for bad in [
            json!({"action":"accept"}),
            json!({"action":"accept","content":{}}),
            json!({"action":"accept","content":{"confirm":"yes"}}),
            json!({"action":"accept","content":{"confirm":true,"extra":1}}),
            json!({"action":"accept","content":{"confirm":true,"note":"x".repeat(300)}}),
            json!({"action":"maybe"}),
        ] {
            assert!(
                parse_elicitation_result(Some(&schema), &bad).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn elicitation_refuses_secret_fields_and_unsafe_urls() {
        let caps = ClientElicitationCaps {
            form: true,
            url: true,
        };
        for name in [
            "pin",
            "otp_code",
            "Password",
            "api_token",
            "user-pin",
            "cvv",
        ] {
            let s = ElicitationSchema {
                fields: vec![ElicitationField {
                    name: name.into(),
                    title: None,
                    description: None,
                    required: true,
                    kind: ElicitationFieldKind::String {
                        min_length: None,
                        max_length: None,
                    },
                }],
            };
            assert!(
                matches!(s.validate(), Err(ElicitationError::SensitiveField(_))),
                "{name}"
            );
        }
        let ok = ElicitationSchema {
            fields: vec![ElicitationField {
                name: "shipping_note".into(),
                title: None,
                description: None,
                required: false,
                kind: ElicitationFieldKind::Enum {
                    values: vec!["a".into()],
                },
            }],
        };
        assert!(ok.validate().is_ok());

        let req = build_url_elicitation_request(
            json!(2),
            "Sign in",
            "https://example.com/auth?x=1",
            "el-1",
            caps,
        )
        .unwrap();
        assert_eq!(req["params"]["mode"], "url");
        for bad in [
            "http://example.com/a",
            "javascript:alert(1)",
            "https://user:pw@example.com/",
            "https://",
            "file:///etc/passwd",
        ] {
            assert!(
                build_url_elicitation_request(json!(3), "m", bad, "e", caps).is_err(),
                "{bad}"
            );
        }
        assert!(
            build_url_elicitation_request(json!(3), "m", "http://127.0.0.1:8080/ok", "e", caps)
                .is_ok()
        );
        assert_eq!(
            build_url_elicitation_request(
                json!(3),
                "m",
                "https://a.b",
                "e",
                ClientElicitationCaps {
                    form: true,
                    url: false
                }
            ),
            Err(ElicitationError::Unsupported("url"))
        );
    }

    #[test]
    fn sep_1865_tool_meta_and_wave3_elicitation_helpers() {
        let defs = build_tool_definitions_for_profile("android_", true, SchemaProfile::default());
        let observe = defs.iter().find(|t| t.name == "android_observe").unwrap();
        let canvas = defs.iter().find(|t| t.name == "android_canvas").unwrap();
        let status = defs.iter().find(|t| t.name == "android_status").unwrap();
        assert_eq!(
            serde_json::to_value(observe).unwrap()["_meta"]["ui"]["resourceUri"],
            crate::resources::LIVE_MIRROR_RESOURCE_URI
        );
        assert_eq!(
            serde_json::to_value(canvas).unwrap()["_meta"]["ui"]["resourceUri"],
            crate::resources::LIVE_MIRROR_RESOURCE_URI
        );
        assert!(serde_json::to_value(status).unwrap().get("_meta").is_none());

        let compact =
            build_compact_tool_definitions_for_profile("android_", true, SchemaProfile::default());
        let compact_obs = compact
            .iter()
            .find(|t| t.name == "android_observe")
            .unwrap();
        assert_eq!(
            serde_json::to_value(compact_obs).unwrap()["_meta"]["ui"]["resourceUri"],
            crate::resources::LIVE_MIRROR_RESOURCE_URI
        );

        let caps = ClientElicitationCaps {
            form: true,
            url: true,
        };
        let ask_req = build_ask_human_elicitation_request(
            json!("ask-1"),
            "Which account should I pick?",
            Some(vec!["Personal".into(), "Work".into()]),
            caps,
        )
        .expect("ask_human request");
        assert_eq!(ask_req["params"]["mode"], "form");
        let ask_schema = ElicitationSchema::ask_human(
            Some("Which account?"),
            Some(vec!["Personal".into(), "Work".into()]),
        );
        let parsed_ask = parse_elicitation_result(
            Some(&ask_schema),
            &json!({"action": "accept", "content": {"choice": "Work"}}),
        )
        .expect("parsed ask");
        assert_eq!(parsed_ask.selected_value().as_deref(), Some("Work"));

        let auth_req = build_auth_handoff_elicitation_request(
            json!("auth-1"),
            "Complete sign-in on device",
            "https://accounts.example.com/verify",
            "el-auth-1",
            caps,
        )
        .expect("auth handoff request");
        assert_eq!(auth_req["params"]["mode"], "url");

        let approval_req = build_high_risk_approval_elicitation_request(
            json!("appr-1"),
            "factory_reset",
            "Confirm irreversible action?",
            caps,
        )
        .expect("high-risk approval request");
        assert_eq!(approval_req["params"]["mode"], "form");
        assert!(
            build_high_risk_approval_elicitation_request(
                json!("appr-2"),
                "android_resume",
                "Try resuming",
                caps,
            )
            .is_err()
        );
        assert!(is_operator_only_action("estop_clear"));

        let fb = build_elicitation_fallback(
            "auth_handoff",
            "Complete authentication on device",
            Some("https://accounts.example.com/verify"),
            None,
            "client lacks url elicitation",
        );
        assert_eq!(fb["fallback"], true);
        assert_eq!(fb["recommended_tool"], "android_wait_auth");
    }

    #[test]
    fn cached_compiled_tool_catalog_reuses_arc_via_oncelock() {
        let a = cached_compiled_tool_catalog(
            "android_",
            false,
            SchemaProfile::Gemini,
            ToolProfile::Full,
        );
        let b = cached_compiled_tool_catalog(
            "android_",
            false,
            SchemaProfile::Gemini,
            ToolProfile::Full,
        );
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(a.tools.len(), 41);

        let compact = cached_compiled_tool_catalog(
            "android_",
            false,
            SchemaProfile::Gemini,
            ToolProfile::Compact,
        );
        assert_eq!(compact.tools.len(), 5);
        assert!(!Arc::ptr_eq(&a, &compact));
    }
}
