//! Async Source-of-Truth `AndroidClient` orchestrating perception, safety guards,
//! control actions, flows, captures, control locks, and daemon RPC dispatch.

mod act;
mod act_device;
mod helpers;
mod observe;
mod rpc;
#[cfg(test)]
mod tests;
mod wait;

use self::helpers::*;
pub use self::helpers::{
    WifiDeviceRecord, adaptive_swipe_duration, evict_stale_wifi_records_by_boot_count,
    format_human, parse_adb_tls_port, pick_unoccluded_tap_point,
};

pub(crate) fn parse_generation_pinned_ref(raw: &str) -> (&str, Option<u64>) {
    self::helpers::parse_generation_pinned_ref(raw)
}

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use agent_android_protocol::{
    AdbClient, AoaControlTransport, AoaHidSessionPool, AxBounds, AxNode, LogcatCapture,
    MockAoaTransport, NusbAoaTransport, ProtocolResult, ScreenRecorder, VideoCodec,
    direct_adb_env_enabled,
};
use agent_android_vision::{FrameOcrCache, MatchOrder, RegionCrop, UiElement};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::approval::{APPROVALS_FILENAME, ApprovalBroker};
use crate::backend::{AdbBackend, AndroidBackend, MockAndroidBackend};
use crate::control_lock::{
    AdmitOutcome, AutoAdmitRequest, ControlLock, KeepAwakeManager, LockOpClass, LockPolicy,
    ProcessIdentity, process_start_ticks, sanitize_serial_for_path,
};
use crate::error::{CoreError, CoreResult, Outcome};
use crate::estop::EstopController;
use crate::eval::Postcondition;
use crate::journal::{ExecutionJournal, TaintTracker};
use crate::policy::ControlPolicy;
use crate::privacy::PseudonymStore;
use crate::quarantine::HIDInputQuarantine;
use crate::runtime_paths::{register_runtime_dir, resolve_runtime_dir};
use crate::secrets::{CompositeSecretProvider, SecretBindingsPolicy, SecretProvider};
use crate::security_binding::EphemeralSecretScrubber;
use crate::state_journal::SettingsJournal;
use crate::steering::SteeringQueue;
use crate::steering::TakeoverObservationGuard;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObserveOptions {
    pub serial: Option<String>,
    pub output_path: Option<String>,
    pub elements_mode: Option<String>,
    pub ocr_lang: Option<String>,
    pub max_dim: Option<u32>,
    pub region: Option<RegionCrop>,
    #[serde(default)]
    pub grid: bool,
    pub grid_step: Option<u32>,
    #[serde(default)]
    pub som: bool,
    #[serde(default)]
    pub wait_stable: bool,
    pub stable_timeout: Option<f64>,
    pub stable_settle: Option<f64>,
    #[serde(default)]
    pub include_diff: bool,
    #[serde(default)]
    pub include_image: bool,
    pub image_format: Option<String>,
    pub image_quality: Option<u8>,
    #[serde(default)]
    pub point_coords: bool,
    #[serde(default)]
    pub include_base64: bool,
    #[serde(default)]
    pub prefer_png: bool,
    #[serde(default)]
    pub restrict_output_to_runtime: bool,
    /// Enable local PII redaction + coordinated visual screenshot masking (or set `AGENT_ANDROID_PRIVACY_MODE=1`).
    pub privacy_redact: Option<bool>,
    /// Use session-scoped reversible pseudonyms (`<EMAIL#xxxxx>`) instead of `[REDACTED:*]`.
    #[serde(default)]
    pub privacy_pseudonymize: bool,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    #[serde(default)]
    pub display_id: Option<u32>,
    /// Synthesize a privacy-redacted AX wireframe PNG when non-sensitive (never bypasses FLAG_SECURE).
    #[serde(default)]
    pub wireframe: bool,
    /// Attach an opt-in low-res JPEG thumbnail to the execution journal (never on sensitive/secure screens).
    #[serde(default)]
    pub include_thumbnail: bool,
    /// Optional scrcpy video codec (`h264`, `h265`/`hevc`, `av1`).
    #[serde(default)]
    pub video_codec: Option<String>,
    /// Optional host video decoder preference (`auto`, `pure_rust_h264`, `ffmpeg_vaapi`, `ffmpeg_video_toolbox`, `ffmpeg_nvdec`, `ffmpeg_software`).
    #[serde(default)]
    pub decoder_preference: Option<String>,
    /// Optional scrcpy camera facing (`front`, `back`, `external`) to mirror camera instead of display.
    #[serde(default)]
    pub camera_facing: Option<String>,
    /// Optional scrcpy camera ID (`0`, `1`, ...).
    #[serde(default)]
    pub camera_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FindVisualOptions {
    pub serial: Option<String>,
    pub template_path: Option<String>,
    #[serde(default)]
    pub template_paths: Vec<String>,
    pub color_rgb: Option<String>,
    pub tolerance: Option<u8>,
    pub min_score: Option<f64>,
    pub max_matches: Option<usize>,
    pub display_id: Option<u32>,
    #[serde(default)]
    pub restrict_template_to_runtime: bool,
    pub method: Option<String>,
    #[serde(default)]
    pub multi: bool,
    #[serde(default)]
    pub green_mask: bool,
    pub scale_ref_width: Option<u32>,
    #[serde(default)]
    pub homography: bool,
    #[serde(default)]
    pub order_by: MatchOrder,
    #[serde(default)]
    pub result_index: usize,
}

/// Single waypoint accepted by `action="stroke"` / `action="strokes"` (`[x, y]` or `{"x": ..., "y": ...}`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StrokePoint {
    Tuple(f64, f64),
    Obj { x: f64, y: f64 },
}

impl StrokePoint {
    pub fn xy(self) -> (f64, f64) {
        match self {
            Self::Tuple(x, y) | Self::Obj { x, y } => (x, y),
        }
    }
}

/// One stroke specification inside `action="strokes"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrokeSpec {
    pub points: Vec<StrokePoint>,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default)]
    pub steps: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AndroidAction {
    pub action: String,
    pub serial: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    pub coord_space: Option<String>,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub selector: Option<Value>,
    pub label: Option<String>,
    pub text: Option<String>,
    pub direction: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    pub key: Option<String>,
    pub button: Option<String>,
    pub count: Option<u32>,
    pub package: Option<String>,
    pub component: Option<String>,
    pub uri: Option<String>,
    #[serde(default)]
    pub kill_existing: bool,
    #[serde(default)]
    pub clear_task: bool,
    #[serde(default)]
    pub dismiss_ime: Option<bool>,
    pub type_method: Option<String>,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub submit: bool,
    #[serde(default)]
    pub verify: bool,
    pub until: Option<Value>,
    pub max_steps: Option<usize>,
    pub observation_id: Option<String>,
    #[serde(default)]
    pub confirm_risky: bool,
    #[serde(default = "default_true")]
    pub call_guard: bool,
    #[serde(default)]
    pub banner_guard: bool,
    #[serde(default)]
    pub observe_after: bool,
    pub observe_delay: Option<f64>,
    pub observe_output_path: Option<String>,
    #[serde(default)]
    pub restrict_output_to_runtime: bool,
    #[serde(default)]
    pub som: bool,
    pub scale: Option<f64>,
    pub steps: Option<usize>,
    pub display_id: Option<u32>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub dpi: Option<u32>,
    pub request_id: Option<String>,
    pub local_path: Option<String>,
    pub remote_path: Option<String>,
    pub session_key: Option<String>,
    #[serde(default)]
    pub power_on: Option<bool>,
    /// Optional fencing token from `control_lock`; a stale epoch fails closed with `EPOCH_MISMATCH`.
    #[serde(default)]
    pub control_epoch: Option<u64>,
    /// Slider target value (`set_slider`) or raw progress value.
    #[serde(default)]
    pub value: Option<f64>,
    /// Slider target percentage `0..=100` (`set_slider`).
    #[serde(default)]
    pub percent: Option<f64>,
    /// Explicit multi-finger touch plan (`multi_touch`).
    #[serde(default)]
    pub touch_plan: Option<agent_android_protocol::TouchPlan>,
    /// Multi-point waypoints (`[[x, y], ...]` or `[{"x", "y"}, ...]`) for continuous `action="stroke"`.
    #[serde(default)]
    pub points: Option<Vec<StrokePoint>>,
    /// Batched multi-stroke list for `action="strokes"` executed on persistent Helper DEX `TouchPlan` stream(s).
    #[serde(default)]
    pub strokes: Option<Vec<StrokeSpec>>,
    /// W3C SVG path `d` string (`M/L/H/V/C/S/Q/T/A/Z`) flattened and drawn for `action="svg_path"`.
    #[serde(default)]
    pub svg_path: Option<String>,
    /// Pause between consecutive strokes in milliseconds for `strokes` / `svg_path` (default: 20).
    #[serde(default)]
    pub gap_ms: Option<u64>,
    /// Relative mouse X delta (`uhid_mouse`, `-127..=127`).
    #[serde(default)]
    pub dx: Option<i32>,
    /// Relative mouse Y delta (`uhid_mouse`, `-127..=127`).
    #[serde(default)]
    pub dy: Option<i32>,
    /// Vertical scroll wheel delta (`uhid_mouse`, `-127..=127`).
    #[serde(default)]
    pub wheel: Option<i32>,
    /// Horizontal pan delta (`uhid_mouse`, `-127..=127`).
    #[serde(default)]
    pub pan: Option<i32>,
    /// HID mouse button bitmask (`uhid_mouse`).
    #[serde(default)]
    pub buttons: Option<u8>,
    /// Optional single-use human approval token issued by `ApprovalBroker`.
    #[serde(default)]
    pub approval_token: Option<String>,
    /// Optional cryptographic HMAC-bound single-use [`crate::approval::ApprovalReceipt`] required
    /// when `AGENT_ANDROID_APPROVAL_MODE=broker_required`.
    #[serde(default)]
    pub approval_receipt: Option<crate::approval::ApprovalReceipt>,
    /// Internal flag for `fill_secret`: forbid clipboard/argv transports and skip pseudonym substitution.
    #[serde(default)]
    pub no_clipboard_no_argv: bool,
}

impl Default for AndroidAction {
    fn default() -> Self {
        Self {
            action: String::new(),
            serial: None,
            x: None,
            y: None,
            x2: None,
            y2: None,
            coord_space: None,
            element_ref: None,
            selector: None,
            label: None,
            text: None,
            direction: None,
            duration: None,
            hold: None,
            key: None,
            button: None,
            count: None,
            package: None,
            component: None,
            uri: None,
            kill_existing: false,
            clear_task: false,
            dismiss_ime: None,
            type_method: None,
            clear: false,
            submit: false,
            verify: false,
            until: None,
            max_steps: None,
            observation_id: None,
            confirm_risky: false,
            call_guard: true,
            banner_guard: false,
            observe_after: false,
            observe_delay: None,
            observe_output_path: None,
            restrict_output_to_runtime: false,
            som: false,
            scale: None,
            steps: None,
            display_id: None,
            width: None,
            height: None,
            dpi: None,
            request_id: None,
            local_path: None,
            remote_path: None,
            session_key: None,
            power_on: None,
            control_epoch: None,
            value: None,
            percent: None,
            touch_plan: None,
            points: None,
            strokes: None,
            svg_path: None,
            gap_ms: None,
            dx: None,
            dy: None,
            wheel: None,
            pan: None,
            buttons: None,
            approval_token: None,
            approval_receipt: None,
            no_clipboard_no_argv: false,
        }
    }
}

/// Zero-touch secret injection request (`fill_secret`): the caller only ever names a secret
/// `alias`; the raw value is resolved host-side and is never echoed, logged or journaled.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FillSecretRequest {
    pub alias: String,
    /// Optional explicit provider name (`in_memory`, `env`, `keychain`, `cli_vault`).
    #[serde(default)]
    pub provider: Option<String>,
    /// Foreground package allowlist (exact name, or prefix when ending with `.`).
    #[serde(default)]
    pub allowed_packages: Vec<String>,
    /// Permit any foreground package that is not financial / auth / keyguard / SystemUI.
    #[serde(default)]
    pub allow_any_non_sensitive: bool,
    #[serde(default, alias = "ref")]
    pub target_ref: Option<String>,
    #[serde(default)]
    pub selector: Option<String>,
    #[serde(default)]
    pub x: Option<f64>,
    #[serde(default)]
    pub y: Option<f64>,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub submit: bool,
    #[serde(default)]
    pub observation_id: Option<String>,
    #[serde(default)]
    pub serial: Option<String>,
    #[serde(default)]
    pub session_key: Option<String>,
    #[serde(default)]
    pub control_epoch: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitOptions {
    pub serial: Option<String>,
    pub text: Option<String>,
    pub gone_text: Option<String>,
    pub selector: Option<Value>,
    pub screen_changed: Option<bool>,
    pub since_observation_id: Option<String>,
    /// Optional composable `AND`/`OR`/`NOT` multi-signal postcondition AST.
    pub condition: Option<Postcondition>,
    #[serde(default)]
    pub display_id: Option<u32>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitAuthOptions {
    pub serial: Option<String>,
    #[serde(default)]
    pub until_unlocked: bool,
    #[serde(default)]
    pub expect_text: Option<String>,
    #[serde(default)]
    pub expect_selector: Option<Value>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
    pub settle: Option<f64>,
}

/// Optional visual pixel-diff & inline post-auth observation parameters for `wait_auth`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitAuthVisualOptions {
    /// Visual pixel-diff fraction (`0.0..=1.0`, default `0.02`) required to detect an auth screen
    /// transition when the screen is not flagged locked/biometric/`FLAG_SECURE`.
    #[serde(default)]
    pub threshold: Option<f64>,
    /// Consecutive-frame pixel-diff fraction (`0.0..=1.0`, default `0.005`) below which the screen
    /// is treated as visually settled.
    #[serde(default)]
    pub settle_threshold: Option<f64>,
    /// Top status-bar height ratio ignored during pixel diffing (default `0.06`).
    #[serde(default)]
    pub ignore_top_ratio: Option<f64>,
    /// Per-channel RGB delta threshold for counting a pixel as changed (default `18`).
    #[serde(default)]
    pub pixel_delta: Option<u8>,
    /// Enable visual pixel-diff + settle fallback when the screen starts unlocked/non-`FLAG_SECURE`
    /// and no `expect_text`/`expect_selector` is set.
    #[serde(default)]
    pub visual_fallback: bool,
    /// Include an inline image on the post-auth `observation`.
    #[serde(default)]
    pub include_image: bool,
    /// Maximum dimension forwarded to the post-auth `observation`.
    #[serde(default)]
    pub max_dim: Option<u32>,
    /// Optional output path forwarded to the post-auth `observation`.
    #[serde(default)]
    pub output_path: Option<String>,
    /// Restrict `output_path` to runtime dir when called over MCP.
    #[serde(default)]
    pub restrict_output_to_runtime: bool,
}

/// Zero-screenshot readiness wait options (`android_wait_ready` / `wait-ready`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaitReadyOptions {
    pub serial: Option<String>,
    pub session_key: Option<String>,
    pub owner: Option<String>,
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    #[serde(default = "default_true")]
    pub wait_lock: bool,
    #[serde(default = "default_true")]
    pub wait_unlocked: bool,
    #[serde(default = "default_true")]
    pub wait_unpaused: bool,
    #[serde(default = "default_true")]
    pub avoid_sensitive_apps: bool,
    pub gone_package: Option<String>,
    #[serde(default)]
    pub gone_packages: Vec<String>,
    #[serde(default)]
    pub auto_acquire: bool,
    #[serde(default)]
    pub control_epoch: Option<u64>,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
}

impl Default for WaitReadyOptions {
    fn default() -> Self {
        Self {
            serial: None,
            session_key: None,
            owner: None,
            reason: None,
            ttl: None,
            wait_lock: true,
            wait_unlocked: true,
            wait_unpaused: true,
            avoid_sensitive_apps: true,
            gone_package: None,
            gone_packages: Vec::new(),
            auto_acquire: false,
            control_epoch: None,
            timeout: None,
            interval: None,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
struct CachedObservation {
    observation_id: String,
    refs_generation: u64,
    takeover_gen: u64,
    sha256: String,
    width: u32,
    height: u32,
    foreground_package: Option<String>,
    elements: Vec<UiElement>,
    ax_nodes: Vec<AxNode>,
    ime_bounds: Option<AxBounds>,
}

/// Monotonic cross-snapshot `@eN` ref stabilizer: preserves `@eN` across observations for
/// identical UI elements and records retired refs for typed `stale_cause` diagnostics.
#[derive(Debug, Default)]
struct RefStabilizer {
    next_id: u64,
    active: HashMap<String, String>,
    retired: HashSet<String>,
    issued: HashSet<String>,
}

impl RefStabilizer {
    fn identity_key(el: &UiElement, occ: usize) -> String {
        format!(
            "{}|{}|{}|{}|{}",
            el.package.as_deref().unwrap_or(""),
            el.resource_id.as_deref().unwrap_or(""),
            el.role,
            el.label.trim(),
            occ
        )
    }

    fn stabilize(&mut self, elements: &mut [UiElement]) {
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut new_active: HashMap<String, String> = HashMap::with_capacity(elements.len());
        let mut still_present: HashSet<String> = HashSet::with_capacity(elements.len());
        for el in elements.iter_mut() {
            let base = format!(
                "{}|{}|{}|{}",
                el.package.as_deref().unwrap_or(""),
                el.resource_id.as_deref().unwrap_or(""),
                el.role,
                el.label.trim()
            );
            let occ = {
                let c = counts.entry(base).or_insert(0);
                *c += 1;
                *c
            };
            let key = Self::identity_key(el, occ);
            let assigned = if let Some(prev_ref) = self.active.get(&key) {
                prev_ref.clone()
            } else {
                self.next_id += 1;
                format!("@e{}", self.next_id)
            };
            self.issued.insert(assigned.clone());
            self.retired.remove(&assigned);
            still_present.insert(assigned.clone());
            new_active.insert(key, assigned.clone());
            el.element_ref = assigned;
        }
        for old_ref in self.active.values() {
            if !still_present.contains(old_ref) {
                self.retired.insert(old_ref.clone());
            }
        }
        self.active = new_active;
    }

    fn classify_missing(&self, base_ref: &str) -> &'static str {
        let norm = base_ref.to_ascii_lowercase();
        if self.retired.iter().any(|r| r.eq_ignore_ascii_case(&norm)) {
            "ref_retired"
        } else {
            "ref_unknown"
        }
    }
}

pub(super) enum AnyAoaTransport {
    Mock(MockAoaTransport),
    Usb(NusbAoaTransport),
}

impl AoaControlTransport for AnyAoaTransport {
    fn control_out(&self, request: u8, value: u16, index: u16, data: &[u8]) -> ProtocolResult<()> {
        match self {
            Self::Mock(t) => t.control_out(request, value, index, data),
            Self::Usb(t) => t.control_out(request, value, index, data),
        }
    }

    fn control_in(
        &self,
        request: u8,
        value: u16,
        index: u16,
        length: u16,
    ) -> ProtocolResult<Vec<u8>> {
        match self {
            Self::Mock(t) => t.control_in(request, value, index, length),
            Self::Usb(t) => t.control_in(request, value, index, length),
        }
    }
}

type DeviceMetaCache = Arc<Mutex<Option<(Option<String>, Option<String>)>>>;

/// Shared per-serial device state partitioned by sanitized Android serial so concurrent
/// multi-device sessions, canvas tiles, and daemon-hosted QuickJS scripts never collide on
/// `last_obs`, `obs_seq`, `ref_stabilizer`, `control_lock`, `ocr_cache`, `logcat`, or `recorder`.
struct PerSerialDeviceState {
    control_lock: ControlLock,
    logcat: Arc<LogcatCapture>,
    recorder: Arc<ScreenRecorder>,
    obs_seq: Arc<AtomicU64>,
    last_obs: Arc<Mutex<Option<CachedObservation>>>,
    last_device_meta: DeviceMetaCache,
    ref_stabilizer: Arc<Mutex<RefStabilizer>>,
    prior_zen: Arc<Mutex<HashMap<String, String>>>,
    tree_busy_until: Arc<Mutex<Option<Instant>>>,
    pseudonyms: Arc<Mutex<PseudonymStore>>,
    ocr_cache: Arc<Mutex<FrameOcrCache>>,
    taint: Arc<TaintTracker>,
    last_seen_epoch: Arc<AtomicU64>,
    last_seen_session_epochs: Arc<Mutex<HashMap<String, u64>>>,
}

impl PerSerialDeviceState {
    fn new(runtime_dir: &Path, is_mock: bool, serial: Option<&str>) -> Self {
        let taint_path = match serial.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => runtime_dir
                .join("devices")
                .join(sanitize_serial_for_path(s))
                .join("taint.json"),
            None => runtime_dir.join("taint.json"),
        };
        Self {
            control_lock: ControlLock::for_serial(runtime_dir, is_mock, serial),
            logcat: Arc::new(LogcatCapture::new(is_mock)),
            recorder: Arc::new(ScreenRecorder::new(runtime_dir.to_path_buf(), is_mock)),
            obs_seq: Arc::new(AtomicU64::new(0)),
            last_obs: Arc::new(Mutex::new(None)),
            last_device_meta: Arc::new(Mutex::new(None)),
            ref_stabilizer: Arc::new(Mutex::new(RefStabilizer::default())),
            prior_zen: Arc::new(Mutex::new(HashMap::new())),
            tree_busy_until: Arc::new(Mutex::new(None)),
            pseudonyms: Arc::new(Mutex::new(PseudonymStore::default())),
            ocr_cache: Arc::new(Mutex::new(FrameOcrCache::default())),
            taint: Arc::new(TaintTracker::with_path(taint_path)),
            last_seen_epoch: Arc::new(AtomicU64::new(0)),
            last_seen_session_epochs: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

fn load_default_secret_bindings(runtime_dir: &Path) -> SecretBindingsPolicy {
    if let Ok(raw_path) = std::env::var("AGENT_ANDROID_SECRET_BINDINGS") {
        let trimmed = raw_path.trim();
        if !trimmed.is_empty()
            && let Ok(policy) = SecretBindingsPolicy::load_from_toml(Path::new(trimmed))
        {
            return policy;
        }
    }
    let runtime_candidate = runtime_dir.join("secret_bindings.toml");
    if let Ok(policy) = SecretBindingsPolicy::load_from_toml(&runtime_candidate)
        && policy != SecretBindingsPolicy::default()
    {
        return policy;
    }
    SecretBindingsPolicy::default()
}

/// Embeddable async Source-of-Truth client for physical Android devices and `--mock`.
pub struct AndroidClient {
    backend: Arc<dyn AndroidBackend>,
    policy: ControlPolicy,
    lock_policy: LockPolicy,
    runtime_dir: PathBuf,
    serial: Option<String>,
    control_lock: ControlLock,
    keep_awake: KeepAwakeManager,
    settings_journal: SettingsJournal,
    logcat: Arc<LogcatCapture>,
    recorder: Arc<ScreenRecorder>,
    obs_seq: Arc<AtomicU64>,
    last_obs: Arc<Mutex<Option<CachedObservation>>>,
    last_device_meta: DeviceMetaCache,
    ref_stabilizer: Arc<Mutex<RefStabilizer>>,
    prior_zen: Arc<Mutex<HashMap<String, String>>>,
    tree_busy_until: Arc<Mutex<Option<Instant>>>,
    pseudonyms: Arc<Mutex<PseudonymStore>>,
    ocr_cache: Arc<Mutex<FrameOcrCache>>,
    journal: Arc<ExecutionJournal>,
    taint: Arc<TaintTracker>,
    secret_provider: Arc<dyn SecretProvider>,
    secret_bindings: Arc<SecretBindingsPolicy>,
    ephemeral_scrubber: Arc<EphemeralSecretScrubber>,
    require_control_epoch: bool,
    last_seen_epoch: Arc<AtomicU64>,
    last_seen_session_epochs: Arc<Mutex<HashMap<String, u64>>>,
    serial_states: Arc<Mutex<HashMap<String, Arc<PerSerialDeviceState>>>>,
    quarantine: Arc<HIDInputQuarantine>,
    estop: Arc<EstopController>,
    steering: Arc<SteeringQueue>,
    takeover_guard: Arc<TakeoverObservationGuard>,
    approval_broker: Arc<ApprovalBroker>,
    aoa_pool: Arc<Mutex<HashMap<String, AoaHidSessionPool<AnyAoaTransport>>>>,
    trajectory: crate::trajectory::TrajectoryCollector,
    #[cfg(test)]
    skip_lineage_check_for_test: bool,
}

impl AndroidClient {
    pub fn adb(
        serial: Option<String>,
        allow_control: bool,
        strict_block: bool,
        dry_run: bool,
        lock_package: Option<String>,
        runtime_dir: Option<&Path>,
    ) -> Self {
        Self::adb_with_options(
            serial,
            allow_control,
            strict_block,
            dry_run,
            lock_package,
            runtime_dir,
            direct_adb_env_enabled(),
        )
    }

    pub fn adb_with_options(
        serial: Option<String>,
        allow_control: bool,
        strict_block: bool,
        dry_run: bool,
        lock_package: Option<String>,
        runtime_dir: Option<&Path>,
        direct_adb: bool,
    ) -> Self {
        let rt = resolve_runtime_dir(runtime_dir);
        let env_ctrl = std::env::var(crate::policy::CONTROL_ENV_VAR)
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let backend: Arc<dyn AndroidBackend> = Arc::new(AdbBackend::new_with_options(
            AdbClient::default(),
            rt.clone(),
            true,
            allow_control || env_ctrl,
            direct_adb || direct_adb_env_enabled(),
        ));
        Self::with_backend(
            backend,
            serial,
            allow_control,
            strict_block,
            dry_run,
            lock_package,
            rt,
        )
    }

    pub fn mock(
        allow_control: bool,
        strict_block: bool,
        dry_run: bool,
        lock_package: Option<String>,
        runtime_dir: Option<&Path>,
    ) -> Self {
        let rt = resolve_runtime_dir(runtime_dir);
        let backend: Arc<dyn AndroidBackend> = Arc::new(MockAndroidBackend::new());
        let client = Self::with_backend(
            backend,
            None,
            allow_control,
            strict_block,
            dry_run,
            lock_package,
            rt,
        );
        #[cfg(test)]
        let client = client.with_skip_lineage_check_for_test(true);
        client
    }

    pub fn with_backend(
        backend: Arc<dyn AndroidBackend>,
        serial: Option<String>,
        allow_control: bool,
        strict_block: bool,
        dry_run: bool,
        lock_package: Option<String>,
        runtime_dir: PathBuf,
    ) -> Self {
        register_runtime_dir(&runtime_dir);
        let is_mock = backend.is_mock();
        let policy = ControlPolicy::from_flags(
            allow_control,
            strict_block,
            dry_run,
            lock_package,
            Some(&runtime_dir),
        );
        let initial_state = Arc::new(PerSerialDeviceState::new(
            &runtime_dir,
            is_mock,
            serial.as_deref(),
        ));
        let mut states_map = HashMap::new();
        let initial_key = serial
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sanitize_serial_for_path)
            .unwrap_or_else(|| "default".to_string());
        states_map.insert(initial_key, Arc::clone(&initial_state));

        let settings_journal = SettingsJournal::new(&runtime_dir);
        let quarantine = Arc::new(HIDInputQuarantine::new(runtime_dir.clone()));
        let estop = Arc::new(EstopController::new(runtime_dir.clone()));
        let steering = Arc::new(SteeringQueue::new(runtime_dir.clone()));
        let takeover_guard = Arc::new(TakeoverObservationGuard::new(runtime_dir.clone()));
        let mut approval_broker = ApprovalBroker::new("agent-android.local");
        if is_mock {
            approval_broker = approval_broker.without_keychain();
        }
        let approval_broker =
            Arc::new(approval_broker.with_disk_path(runtime_dir.join(APPROVALS_FILENAME)));
        let secret_bindings = Arc::new(load_default_secret_bindings(&runtime_dir));
        let ephemeral_scrubber = Arc::new(EphemeralSecretScrubber::new());
        Self {
            backend,
            policy,
            lock_policy: LockPolicy::from_env_or(LockPolicy::Advisory),
            runtime_dir,
            serial,
            control_lock: initial_state.control_lock.clone(),
            keep_awake: KeepAwakeManager::default(),
            settings_journal,
            logcat: Arc::clone(&initial_state.logcat),
            recorder: Arc::clone(&initial_state.recorder),
            obs_seq: Arc::clone(&initial_state.obs_seq),
            last_obs: Arc::clone(&initial_state.last_obs),
            last_device_meta: Arc::clone(&initial_state.last_device_meta),
            ref_stabilizer: Arc::clone(&initial_state.ref_stabilizer),
            prior_zen: Arc::clone(&initial_state.prior_zen),
            tree_busy_until: Arc::clone(&initial_state.tree_busy_until),
            pseudonyms: Arc::clone(&initial_state.pseudonyms),
            ocr_cache: Arc::clone(&initial_state.ocr_cache),
            journal: Arc::new(ExecutionJournal::new()),
            taint: Arc::clone(&initial_state.taint),
            secret_provider: Arc::new(CompositeSecretProvider::standard()),
            secret_bindings,
            ephemeral_scrubber,
            require_control_epoch: std::env::var("AGENT_ANDROID_REQUIRE_CONTROL_EPOCH")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false),
            last_seen_epoch: Arc::clone(&initial_state.last_seen_epoch),
            last_seen_session_epochs: Arc::clone(&initial_state.last_seen_session_epochs),
            serial_states: Arc::new(Mutex::new(states_map)),
            quarantine,
            estop,
            steering,
            takeover_guard,
            approval_broker,
            aoa_pool: Arc::new(Mutex::new(HashMap::new())),
            trajectory: crate::trajectory::TrajectoryCollector::disabled(),
            #[cfg(test)]
            skip_lineage_check_for_test: false,
        }
    }

    fn device_state_for_serial(&self, serial: Option<&str>) -> Arc<PerSerialDeviceState> {
        let eff = self
            .eff_serial(serial)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let key = eff
            .map(sanitize_serial_for_path)
            .unwrap_or_else(|| "default".to_string());
        let mut map = self.serial_states.lock().unwrap();
        if let Some(existing) = map.get(&key) {
            return Arc::clone(existing);
        }
        let created = Arc::new(PerSerialDeviceState::new(
            &self.runtime_dir,
            self.backend.is_mock(),
            eff,
        ));
        map.insert(key, Arc::clone(&created));
        created
    }

    /// Return the per-serial [`ControlLock`] for `serial` (falling back to the default single-device
    /// lock when `serial` is `None`/empty and `self.serial` is `None`).
    pub fn control_lock_for_serial(&self, serial: Option<&str>) -> ControlLock {
        let eff = self
            .eff_serial(serial)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if eff
            == self
                .serial
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            return self.control_lock.clone();
        }
        self.device_state_for_serial(eff).control_lock.clone()
    }

    /// Create a per-serial client view backed by shared `Arc` state for `serial` inside this
    /// client's registry, isolating `serial`, `control_lock`, `last_obs`, `obs_seq`,
    /// `ref_stabilizer`, `ocr_cache`, `logcat`, `recorder`, and `taint` from other serials while
    /// preserving shared state across repeated handles for the same serial.
    #[must_use]
    pub fn for_serial(&self, serial: &str) -> Self {
        let trimmed = serial.trim();
        let state = self.device_state_for_serial(Some(trimmed));
        Self {
            backend: Arc::clone(&self.backend),
            policy: self.policy.fork_for_device(),
            lock_policy: self.lock_policy,
            runtime_dir: self.runtime_dir.clone(),
            serial: Some(trimmed.to_string()),
            control_lock: state.control_lock.clone(),
            keep_awake: KeepAwakeManager::default(),
            settings_journal: SettingsJournal::new(&self.runtime_dir),
            logcat: Arc::clone(&state.logcat),
            recorder: Arc::clone(&state.recorder),
            obs_seq: Arc::clone(&state.obs_seq),
            last_obs: Arc::clone(&state.last_obs),
            last_device_meta: Arc::clone(&state.last_device_meta),
            ref_stabilizer: Arc::clone(&state.ref_stabilizer),
            prior_zen: Arc::clone(&state.prior_zen),
            tree_busy_until: Arc::clone(&state.tree_busy_until),
            pseudonyms: Arc::clone(&state.pseudonyms),
            ocr_cache: Arc::clone(&state.ocr_cache),
            journal: Arc::clone(&self.journal),
            taint: Arc::clone(&state.taint),
            secret_provider: Arc::clone(&self.secret_provider),
            secret_bindings: Arc::clone(&self.secret_bindings),
            ephemeral_scrubber: Arc::clone(&self.ephemeral_scrubber),
            require_control_epoch: self.require_control_epoch,
            last_seen_epoch: Arc::clone(&state.last_seen_epoch),
            last_seen_session_epochs: Arc::clone(&state.last_seen_session_epochs),
            serial_states: Arc::clone(&self.serial_states),
            quarantine: Arc::clone(&self.quarantine),
            estop: Arc::clone(&self.estop),
            steering: Arc::clone(&self.steering),
            takeover_guard: Arc::clone(&self.takeover_guard),
            approval_broker: Arc::clone(&self.approval_broker),
            aoa_pool: Arc::clone(&self.aoa_pool),
            trajectory: self.trajectory.share_for_canvas(),
            #[cfg(test)]
            skip_lineage_check_for_test: self.skip_lineage_check_for_test,
        }
    }

    /// Create a per-device client handle for multi-device `--canvas` execution.
    ///
    /// Shares the underlying backend, per-serial `Arc`-backed observation/ref/lock state, and
    /// global safety primitives (`estop`, `quarantine`, `approval_broker`, `pause.json`) while
    /// isolating distinct serials on independent per-serial `ControlLock`, `last_obs`, `obs_seq`,
    /// `ref_stabilizer`, `ocr_cache`, `taint`, and rate-limit buckets.
    #[must_use]
    pub fn for_canvas_device(&self, serial: &str) -> Self {
        self.for_serial(serial)
    }

    /// Create a shared client view for daemon-hosted QuickJS `script` execution.
    ///
    /// Shares the live backend AND `Arc`-backed per-serial observation, `obs_seq`,
    /// `ref_stabilizer`, `tree_busy_until`, `last_device_meta`, `logcat`, `recorder`, safety
    /// controllers, and caches, while monotonically clamping `policy.allow_control` so a read-only
    /// CLI caller can never escalate privileges through a control-enabled daemon.
    pub(crate) fn shared_for_script(&self, allow_control_override: Option<bool>) -> Arc<Self> {
        let mut policy = self.policy.fork_for_device();
        policy.allow_control = self.policy.allow_control && allow_control_override.unwrap_or(true);
        Arc::new(Self {
            backend: Arc::clone(&self.backend),
            policy,
            lock_policy: self.lock_policy,
            runtime_dir: self.runtime_dir.clone(),
            serial: self.serial.clone(),
            control_lock: self.control_lock.clone(),
            keep_awake: KeepAwakeManager::default(),
            settings_journal: SettingsJournal::new(&self.runtime_dir),
            logcat: Arc::clone(&self.logcat),
            recorder: Arc::clone(&self.recorder),
            obs_seq: Arc::clone(&self.obs_seq),
            last_obs: Arc::clone(&self.last_obs),
            last_device_meta: Arc::clone(&self.last_device_meta),
            ref_stabilizer: Arc::clone(&self.ref_stabilizer),
            prior_zen: Arc::clone(&self.prior_zen),
            tree_busy_until: Arc::clone(&self.tree_busy_until),
            pseudonyms: Arc::clone(&self.pseudonyms),
            ocr_cache: Arc::clone(&self.ocr_cache),
            journal: Arc::clone(&self.journal),
            taint: Arc::clone(&self.taint),
            secret_provider: Arc::clone(&self.secret_provider),
            secret_bindings: Arc::clone(&self.secret_bindings),
            ephemeral_scrubber: Arc::clone(&self.ephemeral_scrubber),
            require_control_epoch: self.require_control_epoch,
            last_seen_epoch: Arc::clone(&self.last_seen_epoch),
            last_seen_session_epochs: Arc::clone(&self.last_seen_session_epochs),
            serial_states: Arc::clone(&self.serial_states),
            quarantine: Arc::clone(&self.quarantine),
            estop: Arc::clone(&self.estop),
            steering: Arc::clone(&self.steering),
            takeover_guard: Arc::clone(&self.takeover_guard),
            approval_broker: Arc::clone(&self.approval_broker),
            aoa_pool: Arc::clone(&self.aoa_pool),
            trajectory: self.trajectory.clone(),
            #[cfg(test)]
            skip_lineage_check_for_test: self.skip_lineage_check_for_test,
        })
    }

    /// Run `doctor` and enrich the payload with host USB access checks (`check_usb_access`),
    /// `PATH` `adb` collision diagnostics, and (when `include_device` is true) OEM restriction
    /// probes (Xiaomi HyperOS, OPPO/OnePlus/Realme ColorOS, Samsung Knox, Vivo, Huawei/Honor).
    pub async fn doctor_with_diagnostics(
        &self,
        include_device: bool,
        serial: Option<&str>,
    ) -> CoreResult<Value> {
        let mut payload = self.doctor(include_device, serial).await?;
        let eff_serial = self.eff_serial(serial);
        let backend_opt = if self.is_mock() {
            None
        } else {
            Some(self.backend.as_ref())
        };
        crate::doctor::enrich_doctor_payload(
            &mut payload,
            include_device,
            backend_opt,
            eff_serial,
            self.is_mock(),
        )
        .await;
        Ok(payload)
    }

    /// Explicitly configure opt-in trajectory & diagnostic collection ("ultimate mode").
    ///
    /// Strictly disabled when `config` is `None`.
    #[must_use]
    pub fn with_trajectory_config(
        mut self,
        config: Option<crate::trajectory::TrajectoryConfig>,
        runtime_mode: &'static str,
    ) -> Self {
        self.trajectory = crate::trajectory::TrajectoryCollector::new(
            config,
            "agent-android",
            env!("CARGO_PKG_VERSION"),
            "android",
            self.serial.clone(),
            runtime_mode,
            self.policy.allow_control,
            self.policy.dry_run,
            self.backend.is_mock(),
        );
        self
    }

    /// Configure the persistent default for background dual capture on this client's trajectory
    /// collector (explicit `AGENT_ANDROID_TRAJECTORY_DUAL_CAPTURE` env var still overrides).
    pub fn with_trajectory_dual_capture(mut self, enabled: bool) -> Self {
        self.trajectory = self.trajectory.with_dual_capture(enabled);
        self
    }

    /// Return current opt-in trajectory capture status (safe public snapshot).
    pub fn trajectory_status(&self) -> crate::trajectory::TrajectoryStatus {
        self.trajectory.status()
    }

    /// Access the underlying trajectory collector (no-op when disabled).
    pub fn trajectory(&self) -> &crate::trajectory::TrajectoryCollector {
        &self.trajectory
    }

    /// Access the cooperative control lock (for trajectory/MCP status checks).
    pub fn control_lock(&self) -> &ControlLock {
        &self.control_lock
    }

    /// Configure the unheld control-lock admission policy (`auto`, `strict`, `advisory`).
    #[must_use]
    pub fn with_lock_policy(mut self, policy: LockPolicy) -> Self {
        self.lock_policy = policy;
        self
    }

    /// Active unheld control-lock admission policy for this client.
    pub fn lock_policy(&self) -> LockPolicy {
        self.lock_policy
    }

    /// Resolve effective lock policy with monotonic clamping so a looser caller can never
    /// downgrade a stricter server (`Advisory < Auto < Strict`).
    pub fn effective_lock_policy(&self, requested: Option<LockPolicy>) -> LockPolicy {
        match requested {
            Some(req) => self.lock_policy.max_strictness(req),
            None => self.lock_policy,
        }
    }

    /// Classify an Android RPC/tool call for adaptive control-lock admission.
    pub fn classify_lock_op(method: &str, params: &Value) -> LockOpClass {
        let lower = method.trim().to_ascii_lowercase();
        let m = lower
            .strip_prefix("android_")
            .or_else(|| lower.strip_prefix("phone_"))
            .unwrap_or(&lower);
        let action_str = params
            .get("action")
            .or_else(|| params.get("operation"))
            .or_else(|| params.get("op"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let execute_flag = params
            .get("execute")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        match m {
            "control_lock" | "wait_ready" => LockOpClass::LockControl,
            "fill_secret" => LockOpClass::Secret,
            "ping"
            | "daemon_status"
            | "trajectory_status"
            | "sleep"
            | "daemon_sleep"
            | "shutdown"
            | "daemon_stop"
            | "devices"
            | "capabilities"
            | "doctor"
            | "status"
            | "apps"
            | "qa"
            | "pause"
            | "resume"
            | "estop"
            | "estop_trigger"
            | "estop_status"
            | "estop_clear"
            | "estop_clear_local"
            | "quarantine_status"
            | "quarantine_clear"
            | "quarantine_clear_local"
            | "approvals_list"
            | "approvals_decide"
            | "approval_decide"
            | "steering_push"
            | "steer"
            | "steering_peek"
            | "steering"
            | "list_cameras"
            | "cameras"
            | "diagnose"
            | "manage_workflows" => LockOpClass::PassiveRead,
            "logcat" => {
                if matches!(action_str.as_str(), "start" | "stop" | "clear") {
                    LockOpClass::Mutating
                } else {
                    LockOpClass::PassiveRead
                }
            }
            "canvas" => {
                if action_str == "act" {
                    LockOpClass::Mutating
                } else if action_str == "observe" {
                    LockOpClass::InteractiveRead
                } else {
                    LockOpClass::PassiveRead
                }
            }
            "dnd" | "record" | "display_power" => {
                if action_str.is_empty() || action_str == "status" {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "connect" => {
                if action_str.is_empty()
                    || matches!(action_str.as_str(), "status" | "list" | "devices")
                {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "vdisplay" => {
                // Empty `vdisplay` action defaults to `"create"` in RPC dispatch.
                if matches!(action_str.as_str(), "status" | "list") {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "otg" => {
                if action_str.is_empty()
                    || matches!(
                        action_str.as_str(),
                        "status" | "list" | "devices" | "check" | "probe"
                    )
                {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "script" => {
                let list_only = params
                    .get("list_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let has_show = params
                    .get("show")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty());
                if list_only || has_show {
                    LockOpClass::PassiveRead
                } else {
                    LockOpClass::Mutating
                }
            }
            "visual_query" | "visual_ground" | "vision_dag" | "run_vision_dag" => {
                if execute_flag {
                    LockOpClass::Mutating
                } else {
                    LockOpClass::InteractiveRead
                }
            }
            "observe" | "read" | "read_fast" | "ax" | "find" | "find_visual" | "icons" | "wait"
            | "wait_auth" | "pull" | "pull_file" | "screenshot_fast" | "visual_assert"
            | "audio_listen" | "eval" | "eval_task" => LockOpClass::InteractiveRead,
            _ => LockOpClass::Mutating,
        }
    }

    /// Enforce E-STOP + adaptive/strict/advisory control-lock admission **before** opening a
    /// trajectory step or dispatching an interactive/mutating device call.
    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_admitted_for_call(
        &self,
        method: &str,
        params: &Value,
        policy_override: Option<LockPolicy>,
        client_allow_auto_acquire: bool,
        session_key: Option<&str>,
        owner_hint: Option<&str>,
        owner_process: Option<ProcessIdentity>,
        trajectory_source: &'static str,
    ) -> CoreResult<AdmitOutcome> {
        let op_class = Self::classify_lock_op(method, params);
        if matches!(
            op_class,
            LockOpClass::PassiveRead | LockOpClass::LockControl
        ) {
            return Ok(AdmitOutcome::UnheldAdmitted);
        }
        // Reconcile on-disk active trajectory session against external E-STOP/pause/expiry
        // BEFORE early-returning on admission errors so halted sessions always finalize cleanly.
        let call_serial = params.get("serial").and_then(Value::as_str);
        let lock = self.control_lock_for_serial(call_serial);
        if self.trajectory.is_enabled() {
            let halted = self.trajectory_halted_reason();
            if halted.is_some() {
                let snap = lock.active_lease_snapshot().ok().flatten();
                self.trajectory.check_lease_expiry(snap.as_ref(), halted);
            }
        }
        self.estop.check_fast()?;
        let effective_policy = self.effective_lock_policy(policy_override);
        let allow_auto_acquire =
            self.policy.allow_control && client_allow_auto_acquire && !self.policy.is_paused();
        let outcome = lock.admit_or_auto_acquire(&AutoAdmitRequest {
            policy: effective_policy,
            op_class,
            allow_auto_acquire,
            session_key,
            owner_hint,
            reason_hint: method,
            owner_process,
            ttl_override: None,
        })?;
        match outcome {
            AdmitOutcome::AutoAcquired {
                ref snapshot,
                ref previous,
                control_epoch,
            } => {
                self.record_observed_epoch(session_key, control_epoch);
                if self.trajectory.is_enabled() {
                    self.trajectory.on_lock_acquired_with_prev(
                        snapshot,
                        previous.as_ref(),
                        trajectory_source,
                    );
                }
            }
            AdmitOutcome::AlreadyHeld {
                renewed: true,
                snapshot: Some(ref snapshot),
                ..
            } if self.trajectory.is_enabled() => {
                self.trajectory.on_lock_renewed(snapshot);
            }
            _ => {}
        }
        Ok(outcome)
    }

    /// Release the control lock if and only if it is currently held by `session_key`.
    pub async fn release_control_lock_if_owned(&self, session_key: &str) {
        let trimmed = session_key.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(Some(st)) = self.control_lock.status(Some(trimmed))
            && st.mine
        {
            let _ = self
                .control_lock_op("release", Some(trimmed), None, None, None, false)
                .await;
        }
    }

    /// Returns `true` when `code` represents a pre-execution validation, policy, or approval
    /// rejection (no action was sent to the device).
    pub fn is_preflight_rejection_code(code: &str) -> bool {
        matches!(
            code,
            "INVALID_PARAMS"
                | "UNSAFE_OUTPUT_PATH"
                | "PATH_CONFINEMENT"
                | "UNSAFE_PATH"
                | "UNSAFE_REMOTE_PATH"
                | "UNSUPPORTED"
                | "UNKNOWN_TOOL"
                | "CONTROL_DISABLED"
                | "READ_ONLY"
                | "PAUSED_BY_HUMAN"
                | "ESTOP_ACTIVE"
                | "PACKAGE_SCOPE_BLOCKED"
                | "OUT_OF_SCOPE_APP"
                | "SECRET_SCOPE_DENIED"
                | "APPROVAL_BINDING_MISMATCH"
                | "APPROVAL_ALREADY_CONSUMED"
                | "APPROVAL_EXPIRED"
                | "PIN_ENTRY_BLOCKED"
                | "SCRIPT_NOT_FOUND"
                | "SCRIPT_ASYNC_UNSUPPORTED"
                | "SCRIPT_READ_ONLY"
        )
    }

    /// Roll back a freshly `AutoAcquired` lease when the very call that created it fails with a
    /// pre-execution validation/policy/approval rejection before touching the device.
    /// Returns `true` when the lease was rolled back (so callers skip recording an empty step).
    pub fn maybe_rollback_auto_acquire(
        &self,
        admit: &AdmitOutcome,
        session_key: Option<&str>,
        err: &CoreError,
    ) -> bool {
        if !Self::is_preflight_rejection_code(err.code()) {
            return false;
        }
        let AdmitOutcome::AutoAcquired {
            snapshot,
            control_epoch,
            ..
        } = admit
        else {
            return false;
        };
        let Some(sk) = session_key else {
            return false;
        };
        if let Ok(true) = self.control_lock.rollback_auto_lease(sk, *control_epoch) {
            self.clear_observed_epoch(Some(sk), Some(*control_epoch));
            if self.trajectory.is_enabled() {
                self.trajectory.discard_empty_or_end_for(
                    &snapshot.owner_hash,
                    snapshot.control_epoch,
                    "preflight_rollback",
                    "completed",
                );
            }
            return true;
        }
        false
    }

    /// Determine whether an operator halt (`estop` or `paused_by_human`) is currently active.
    pub fn trajectory_halted_reason(&self) -> Option<&'static str> {
        if self.estop.check_fast().is_err() {
            Some("estop")
        } else if self.policy.is_paused() {
            Some("paused_by_human")
        } else {
            None
        }
    }

    /// Check whether an active trajectory session's lock has expired (called by daemon watchdog).
    pub fn check_trajectory_lease_expiry(&self) {
        if self.trajectory.is_enabled() {
            let snap = self.control_lock.active_lease_snapshot().ok().flatten();
            self.trajectory
                .check_lease_expiry(snap.as_ref(), self.trajectory_halted_reason());
        }
    }

    /// Finalize ONLY an in-memory active trajectory session owned by this long-lived process.
    pub fn finalize_trajectory_on_shutdown(&self) {
        self.trajectory.on_process_shutdown();
    }

    /// Override the minimum inter-action interval (in milliseconds) for deterministic harnesses
    /// and benchmarks (production default remains `DEFAULT_MIN_ACTION_INTERVAL_MS = 50.0`).
    #[must_use]
    pub fn with_min_action_interval_ms(mut self, ms: f64) -> Self {
        self.policy.min_action_interval_ms = if ms.is_finite() { ms.max(0.0) } else { 0.0 };
        self
    }

    /// Require explicit `control_epoch` on all mutating calls (`EPOCH_MISMATCH` if omitted).
    #[must_use]
    pub fn with_require_control_epoch(mut self, require: bool) -> Self {
        self.require_control_epoch = require;
        self
    }

    /// Override process-lineage anti-self-approval verification for `resume()` (used by mock
    /// unit tests executing inside an agent harness; production builds never compile this bypass).
    #[cfg(test)]
    #[must_use]
    pub fn with_skip_lineage_check_for_test(mut self, skip: bool) -> Self {
        self.skip_lineage_check_for_test = skip;
        self.estop = Arc::new(
            EstopController::new(self.runtime_dir.clone()).with_skip_lineage_check_for_test(skip),
        );
        self.quarantine = Arc::new(
            HIDInputQuarantine::new(self.runtime_dir.clone())
                .with_skip_lineage_check_for_test(skip),
        );
        self
    }

    /// Override [`ApprovalPolicyMode`] on this client's [`ControlPolicy`] (e.g. `BrokerRequired` or `DenyAll`).
    pub fn with_approval_mode(mut self, mode: crate::policy::ApprovalPolicyMode) -> Self {
        self.policy = self.policy.with_approval_mode(mode);
        self
    }

    #[cfg(test)]
    #[must_use]
    pub fn with_estop_kill_switch_file(mut self, path: Option<PathBuf>) -> Self {
        self.estop = Arc::new(
            EstopController::new(self.runtime_dir.clone())
                .with_kill_switch_file(path)
                .with_skip_lineage_check_for_test(self.skip_lineage_check_for_test),
        );
        self
    }

    /// Persistent HID input quarantine manager (`<runtime_dir>/quarantine/`).
    pub fn quarantine(&self) -> &Arc<HIDInputQuarantine> {
        &self.quarantine
    }

    /// Emergency stop + hardware kill-switch controller (`<runtime_dir>/estop.json`).
    pub fn estop(&self) -> &Arc<EstopController> {
        &self.estop
    }

    /// Human-in-the-loop steering queue (`<runtime_dir>/steering.jsonl`).
    pub fn steering(&self) -> &Arc<SteeringQueue> {
        &self.steering
    }

    /// Human takeover observation generation guard (`<runtime_dir>/takeover.seq`).
    pub fn takeover_guard(&self) -> &Arc<TakeoverObservationGuard> {
        &self.takeover_guard
    }

    /// Persistent human-approval card/token broker (`<runtime_dir>/approvals.json`).
    pub fn approval_broker(&self) -> &Arc<ApprovalBroker> {
        &self.approval_broker
    }

    /// Obtain a live VOXL MPA encoded video channel (`MpaChannel`) backed by `ScrcpyStreamClient`
    /// (or an attached mock channel) for WebCodecs `/ws/video` streaming.
    pub async fn video_mpa_channel(
        &self,
        serial: Option<&str>,
        codec: VideoCodec,
    ) -> Option<Arc<agent_android_protocol::mpa_pipe::MpaChannel>> {
        self.backend
            .video_mpa_channel(self.eff_serial(serial), codec)
            .await
    }

    /// Replace the host secret provider (e.g. an `InMemorySecretProvider` for offline tests).
    #[must_use]
    pub fn with_secret_provider(mut self, provider: Arc<dyn SecretProvider>) -> Self {
        self.secret_provider = provider;
        self
    }

    /// Override operator-owned secret handle-to-app bindings (`secret_bindings.toml`).
    #[must_use]
    pub fn with_secret_bindings(mut self, bindings: SecretBindingsPolicy) -> Self {
        self.secret_bindings = Arc::new(bindings);
        self
    }

    /// Ephemeral post-`fill_secret` value scrubber (volatile RAM only, TTL-bounded).
    pub fn ephemeral_scrubber(&self) -> &Arc<EphemeralSecretScrubber> {
        &self.ephemeral_scrubber
    }

    /// Scrub any recently injected ephemeral secret values from an outbound JSON response.
    pub fn scrub_ephemeral_value(&self, value: &mut Value) {
        if self.ephemeral_scrubber.active_count() > 0 {
            self.ephemeral_scrubber.scrub_value(value);
        }
    }

    /// Redacted 256-entry execution ring buffer (never stores typed text or secrets).
    pub fn journal(&self) -> &Arc<ExecutionJournal> {
        &self.journal
    }

    /// Session-wide taint tracker (locked after `Outcome::Unknown` until a fresh `observe`).
    pub fn taint(&self) -> &Arc<TaintTracker> {
        &self.taint
    }

    /// Lock-free abort flag (`true` while tainted), suitable for script interrupt handlers.
    pub fn taint_abort_flag(&self) -> Arc<AtomicBool> {
        self.taint.abort_flag()
    }

    pub fn policy(&self) -> &ControlPolicy {
        &self.policy
    }

    /// Override `ControlPolicy.blocked_prefixes` explicitly for user opt-in package blocking.
    pub fn with_blocked_prefixes(mut self, prefixes: Vec<String>) -> Self {
        self.policy = self.policy.with_blocked_prefixes(prefixes);
        self
    }

    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    pub fn is_mock(&self) -> bool {
        self.backend.is_mock()
    }

    pub fn backend(&self) -> &Arc<dyn AndroidBackend> {
        &self.backend
    }

    pub fn configured_serial(&self) -> Option<&str> {
        self.serial.as_deref()
    }

    pub(super) fn record_observed_epoch(&self, session_key: Option<&str>, epoch: u64) {
        if epoch > 0 {
            self.last_seen_epoch
                .store(epoch, std::sync::atomic::Ordering::Release);
            if let Some(sk) = session_key.map(str::trim).filter(|s| !s.is_empty()) {
                self.last_seen_session_epochs
                    .lock()
                    .unwrap()
                    .insert(sk.to_string(), epoch);
            }
        }
    }

    pub(super) fn clear_observed_epoch(
        &self,
        session_key: Option<&str>,
        released_epoch: Option<u64>,
    ) {
        if let Some(sk) = session_key.map(str::trim).filter(|s| !s.is_empty()) {
            let mut map = self.last_seen_session_epochs.lock().unwrap();
            let should_clear = match (map.get(sk).copied(), released_epoch) {
                (Some(prev), Some(rel)) => prev == rel,
                (Some(_), None) => true,
                _ => false,
            };
            if should_clear {
                map.remove(sk);
            }
        }
        let cur = self
            .last_seen_epoch
            .load(std::sync::atomic::Ordering::Acquire);
        if cur > 0 && released_epoch.is_none_or(|rel| rel == cur) {
            self.last_seen_epoch
                .store(0, std::sync::atomic::Ordering::Release);
        }
    }

    fn expected_seen_epoch(&self, session_key: Option<&str>) -> u64 {
        if let Some(sk) = session_key.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(ep) = self
                .last_seen_session_epochs
                .lock()
                .unwrap()
                .get(sk)
                .copied()
            {
                return ep;
            }
            return 0;
        }
        self.last_seen_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(super) fn effective_quarantine_serial(&self, serial: Option<&str>) -> String {
        self.eff_serial(serial)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                if self.is_mock() {
                    crate::backend::MOCK_DEVICE_SERIAL.to_string()
                } else {
                    "default".to_string()
                }
            })
    }

    /// Fail-closed preflight shared by every mutating entry point: refuses on explicit
    /// operator E-STOP (`ESTOP_ACTIVE`), auto-clearing tainted session (`SESSION_TAINTED`),
    /// and stale `control_epoch` tokens (`EPOCH_MISMATCH`).
    pub(super) fn preflight_mutation(
        &self,
        control_epoch: Option<u64>,
        session_key: Option<&str>,
    ) -> CoreResult<()> {
        self.preflight_mutation_for_serial(None, control_epoch, session_key)
    }

    pub(super) fn effective_lock_for_preflight(&self, serial: Option<&str>) -> ControlLock {
        let eff = self
            .eff_serial(serial)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let serial_lock = self.control_lock_for_serial(eff);
        if eff.is_some()
            && self.serial.is_none()
            && !serial_lock.has_active_lease().unwrap_or(false)
            && self.control_lock.has_active_lease().unwrap_or(false)
        {
            return self.control_lock.clone();
        }
        serial_lock
    }

    pub(super) fn preflight_mutation_for_serial(
        &self,
        serial: Option<&str>,
        control_epoch: Option<u64>,
        session_key: Option<&str>,
    ) -> CoreResult<()> {
        self.estop.check_fast()?;
        self.taint.assert_clean()?;
        if self.policy.allow_control {
            let lock = self.effective_lock_for_preflight(serial);
            if let Some(epoch) = control_epoch {
                // Read-only sessions are refused with `CONTROL_DISABLED` by the policy gate instead.
                let lease = lock.validate_epoch(epoch, session_key)?;
                self.record_observed_epoch(session_key, lease.epoch);
            } else {
                if lock.has_active_lease().unwrap_or(false) {
                    lock.check_admitted(session_key)?;
                }
                let cur_epoch = lock.current_epoch().unwrap_or(0);
                if self.require_control_epoch {
                    return Err(CoreError::epoch_mismatch(
                        0,
                        cur_epoch,
                        "Strict control_epoch fencing requires an explicit control_epoch.",
                    ));
                }
                let expected = self
                    .expected_seen_epoch(session_key)
                    .max(lock.persisted_session_epoch(session_key).unwrap_or(0));
                if expected > 0 {
                    let lease = lock.validate_epoch(expected, session_key)?;
                    self.record_observed_epoch(session_key, lease.epoch);
                }
            }
        }
        Ok(())
    }

    /// Record a redacted journal entry for `action` and taint the session on `Outcome::Unknown`.
    pub(super) fn finish_mutation(
        &self,
        action: &str,
        target: Option<String>,
        package: Option<String>,
        control_epoch: Option<u64>,
        started: Instant,
        res: &CoreResult<Value>,
    ) {
        self.finish_mutation_for_serial(action, target, package, None, control_epoch, started, res);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_mutation_for_serial(
        &self,
        action: &str,
        target: Option<String>,
        package: Option<String>,
        serial: Option<&str>,
        control_epoch: Option<u64>,
        started: Instant,
        res: &CoreResult<Value>,
    ) {
        self.finish_mutation_with_extras_for_serial(
            action,
            target,
            package,
            serial,
            control_epoch,
            started,
            res,
            crate::journal::JournalRecordExtras::default(),
        );
    }

    /// Record a redacted journal entry with trace metadata and mark auto-clearing session
    /// taint on `Outcome::Unknown` when no post-action observation was captured.
    /// (Automatic `HIDInputQuarantine` latching is intentionally disabled so transient
    /// delivery ambiguity never traps operators behind a persistent manual lock.)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_mutation_with_extras_for_serial(
        &self,
        action: &str,
        target: Option<String>,
        package: Option<String>,
        _serial: Option<&str>,
        control_epoch: Option<u64>,
        started: Instant,
        res: &CoreResult<Value>,
        extras: crate::journal::JournalRecordExtras,
    ) {
        let (outcome, error_code, observed_after) = match res {
            Ok(val) => {
                let outcome = match val.get("outcome").and_then(Value::as_str) {
                    Some("unknown") => Outcome::Unknown,
                    Some("not_sent") => Outcome::NotSent,
                    _ => Outcome::Done,
                };
                (outcome, None, val.get("observation").is_some())
            }
            Err(err) => (err.outcome(), Some(err.code().to_string()), false),
        };
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let entry = self.journal.record_with_extras(
            action,
            target,
            package,
            outcome,
            control_epoch,
            duration_ms,
            error_code.clone(),
            extras,
        );
        if outcome == Outcome::Unknown {
            let reason = error_code.as_deref().map_or_else(
                || "uncertain delivery outcome".to_string(),
                |c| format!("outcome unknown ({c})"),
            );
            if !observed_after {
                self.taint.mark_tainted(action, &reason, Some(entry.seq));
            }
        }
    }

    fn eff_serial<'a>(&'a self, override_serial: Option<&'a str>) -> Option<&'a str> {
        override_serial.or(self.serial.as_deref())
    }
}
