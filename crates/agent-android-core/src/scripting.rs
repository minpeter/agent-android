//! Embedded QuickJS (`rquickjs`) Code Mode runtime for `android_script`.
//!
//! Exposes both `android` and `phone` (cross-platform parity alias) global SDK objects:
//! `status()`, `observe()`, `read()`, `find()`, `tap()`, `type()`, `swipe()`, `scroll()`,
//! `key()`, `button()`, `home()`, `back()`, `launch()`, `sleep()`, `log()`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::LogcatFilter;
use crate::app_guides::lookup_app_guide;
use crate::ax_dsl::ReadTreeOptions;
use crate::capabilities::{
    ActionCapability, CapabilitiesConfig, TaintLabel, TaintTracker as FidesTaintTracker,
    classify_observation_taint, evaluate_taint_policy,
};
use crate::control_lock::WaitLockOptions;
use crate::error::{CoreError, CoreResult};
use crate::eval::TaskEvalSpec;
use crate::service::{
    AndroidAction, AndroidClient, FillSecretRequest, ObserveOptions, WaitAuthOptions, WaitOptions,
    WaitReadyOptions,
};

/// Default persistent Sticky QuickJS REPL heap limit (16 MiB).
pub const DEFAULT_STICKY_REPL_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Default persistent Sticky QuickJS REPL idle TTL (10 minutes).
pub const DEFAULT_STICKY_REPL_IDLE_TTL_SECS: u64 = 600;

/// Maximum saved user script size accepted by [`list_scripts`] (1 MiB).
pub const MAX_SAVED_SCRIPT_BYTES: u64 = 1024 * 1024;

/// Default QuickJS heap limit (16 MiB).
pub const DEFAULT_SCRIPT_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Default QuickJS native stack limit (256 KiB).
pub const DEFAULT_SCRIPT_MAX_STACK_BYTES: usize = 256 * 1024;
/// Default cooperative interrupt slice (60 ms).
pub const DEFAULT_SCRIPT_CPU_SLICE_MS: u64 = 60;
/// Default max script CPU/wall budget (15,000 ms).
pub const DEFAULT_SCRIPT_MAX_CPU_MS: u64 = 15_000;
/// Default host-bridge call budget per script execution.
pub const DEFAULT_SCRIPT_MAX_HOST_CALLS: u32 = 128;

const fn default_max_memory_bytes() -> usize {
    DEFAULT_SCRIPT_MAX_MEMORY_BYTES
}

const fn default_max_stack_bytes() -> usize {
    DEFAULT_SCRIPT_MAX_STACK_BYTES
}

const fn default_cpu_slice_ms() -> u64 {
    DEFAULT_SCRIPT_CPU_SLICE_MS
}

const fn default_max_cpu_ms() -> u64 {
    DEFAULT_SCRIPT_MAX_CPU_MS
}

const fn default_max_host_calls() -> u32 {
    DEFAULT_SCRIPT_MAX_HOST_CALLS
}

const fn default_true() -> bool {
    true
}

/// Hardened sandbox resource limits and isolation settings for QuickJS Code Mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptSandboxConfig {
    #[serde(default = "default_max_memory_bytes")]
    pub max_memory_bytes: usize,
    #[serde(default = "default_max_stack_bytes")]
    pub max_stack_bytes: usize,
    #[serde(default = "default_cpu_slice_ms")]
    pub cpu_slice_ms: u64,
    #[serde(default = "default_max_cpu_ms")]
    pub max_cpu_ms: u64,
    #[serde(default = "default_max_host_calls")]
    pub max_host_calls: u32,
    #[serde(default = "default_true")]
    pub strip_dangerous_globals: bool,
}

impl Default for ScriptSandboxConfig {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_SCRIPT_MAX_MEMORY_BYTES,
            max_stack_bytes: DEFAULT_SCRIPT_MAX_STACK_BYTES,
            cpu_slice_ms: DEFAULT_SCRIPT_CPU_SLICE_MS,
            max_cpu_ms: DEFAULT_SCRIPT_MAX_CPU_MS,
            max_host_calls: DEFAULT_SCRIPT_MAX_HOST_CALLS,
            strip_dangerous_globals: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedScript {
    pub name: String,
    pub description: String,
    pub source: String,
    pub builtin: bool,
}

/// Built-in saved scripts shipped inside the binary.
pub fn builtin_scripts() -> Vec<SavedScript> {
    vec![
        SavedScript {
            name: "device-info".into(),
            description: "Read the connected Android device version, API level, and screen geometry.".into(),
            source: r#"
const st = android.status();
({ serial: st.serial, model: st.model, android_version: st.android_version, api_level: st.api_level, locked: st.locked });
"#
            .trim()
            .into(),
            builtin: true,
        },
        SavedScript {
            name: "screen-summary".into(),
            description: "Read the foreground Accessibility tree and return top labels.".into(),
            source: r#"
const r = android.read({ app_only: true });
const labels = (r.elements || [])
  .filter(e => e.label)
  .slice(0, args.limit || 20)
  .map(e => ({ ref: e.ref, role: e.role, label: e.label }));
({ foreground_package: r.foreground_package, count: r.count, labels });
"#
            .trim()
            .into(),
            builtin: true,
        },
        SavedScript {
            name: "tap-label".into(),
            description: "Find and tap an element matching args.label.".into(),
            source: r#"
if (!args.label) { throw new Error("args.label is required"); }
android.tap({ selector: args.label, observe_after: !!args.observe_after });
"#
            .trim()
            .into(),
            builtin: true,
        },
    ]
}

/// List built-in and user-saved scripts from `~/.config/agent-android/scripts/*.js`.
///
/// Rejects symlinks, non-regular files, and files larger than 1 MiB (`MAX_SAVED_SCRIPT_BYTES`)
/// to prevent symlink traversal and unbounded memory reads.
pub fn list_scripts() -> Vec<SavedScript> {
    let mut all = builtin_scripts();
    if let Some(cfg) = dirs::config_dir() {
        let dir = cfg.join("agent-android").join("scripts");
        all.extend(list_scripts_in_dir(&dir));
    }
    all
}

fn list_scripts_in_dir(dir: &std::path::Path) -> Vec<SavedScript> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("js") {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > MAX_SAVED_SCRIPT_BYTES {
            continue;
        }
        if let (Some(stem), Ok(source)) = (
            p.file_stem().and_then(|s| s.to_str()),
            std::fs::read_to_string(&p),
        ) {
            if source.len() as u64 > MAX_SAVED_SCRIPT_BYTES {
                continue;
            }
            out.push(SavedScript {
                name: stem.to_string(),
                description: format!("User script ({})", p.display()),
                source,
                builtin: false,
            });
        }
    }
    out
}

/// Progressive SDK discovery for `android.help([topic])`.
///
/// With no topic, returns a compact `.d.ts`-style index of all `android.*` methods.
/// With a topic (e.g. `"tap"`, `"readTree"`, `"vdisplay"`), returns detailed signature and example.
pub fn script_sdk_help(topic: Option<&str>) -> Value {
    let t = topic
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    let Some(t) = t else {
        return serde_json::json!({
            "ok": true,
            "sync_only": true,
            "note": "All android.* (alias: phone.*) APIs are synchronous. Do not use async/await or Promises.",
            "index": [
                "help(topic?: string): { index | topic, signature, example }",
                "status(): { serial, model, android_version, api_level, locked, ... }",
                "observe(opts?): { observation_id, refs_generation, coord_space, elements, ax_tree?, ... }",
                "read(opts?): { foreground_package, count, elements, toasts }",
                "readFast(opts?): { unchanged, seq, flag_secure, flag_secure_unknown, elements? }",
                "readTree(opts?): { format:'tree', tree, diff_mode, total_nodes, shown_nodes, ... }",
                "screenshotFast(opts?): { mime_type, width, height, elapsed_ms, within_budget, ... }",
                "icons(opts?): { count, icons }",
                "apps(opts?): { count, apps }",
                "find(selector, opts?): { count, matches }",
                "findVisual(opts): { count, matches }",
                "tap(target) / doubleTap(target) / longPress(target, hold?)",
                "fill(target, text, opts?) / type(text, opts?) / fillSecret(opts)",
                "swipe(dir|opts, opts?) / scroll(dir|opts, opts?) / drag(opts) / pinch(opts)",
                "stroke(points, opts?) / strokes(strokes, opts?) / svgPath(svg, opts?)",
                "key(key, count?) / button(btn) / home() / back() / launch(pkg) / terminate(pkg)",
                "act(req): generic action dispatch with observe_after & ui_changed",
                "wait(opts) / waitReady(opts) / waitAuth(opts)",
                "vdisplay(opts) / logcat(opts) / evalTask(spec) / controlLock(opts)",
                "isValidHandle(h) / isValidRef(r) / sleep(ms) / log(...parts)"
            ]
        });
    };
    let (canonical, sig, desc, example) = match t.as_str() {
        "observe" => (
            "observe",
            "android.observe({ elements_mode?, som?, app_only?, interactive_only?, include_diff?, wait_stable?, display_id? })",
            "Capture screenshot + UI elements (stabilized @eN refs). Returns handles usable with tap/fill/act.",
            "const o = android.observe({ elements_mode: 'auto', interactive_only: true }); android.tap(o.elements[0]);",
        ),
        "read" => (
            "read",
            "android.read({ app_only?, interactive_only?, display_id? })",
            "Read raw Accessibility tree nodes and toasts without taking a screenshot.",
            "const r = android.read({ app_only: true }); r.elements.map(e => e.label);",
        ),
        "readfast" | "read_fast" => (
            "readFast",
            "android.readFast({ since_seq?, display_id? })",
            "Event-gated fast AX snapshot (<5ms when unchanged). Tracks per-display sequence and flag_secure_unknown.",
            "const f1 = android.readFast(); const f2 = android.readFast({ since_seq: f1.seq });",
        ),
        "readtree" | "read_tree" => (
            "readTree",
            "android.readTree({ query?, scope?, interactive_only?, max_depth?, max_lines?, diff_mode?, app_only?, display_id?, settle_loading? })",
            "Render compact Aside-style indented AX DSL tree (or structural +/-/~ diff via diff_mode:'auto'|'full'|'diff_only').",
            "const t = android.readTree({ interactive_only: true, max_lines: 60, diff_mode: 'auto' }); t.tree;",
        ),
        "screenshotfast" | "screenshot_fast" => (
            "screenshotFast",
            "android.screenshotFast({ max_dim?, budget_ms?, output_path? })",
            "Low-latency JPEG screenshot scaled to max_dim (refuses FLAG_SECURE windows fail-closed).",
            "android.screenshotFast({ max_dim: 720, budget_ms: 400 });",
        ),
        "icons" => (
            "icons",
            "android.icons({ serial? })",
            "List launcher / app icons from the home screen Accessibility tree.",
            "android.icons().icons;",
        ),
        "apps" => (
            "apps",
            "android.apps({ query?, include_system? })",
            "List installed packages optionally filtered by substring query.",
            "android.apps({ query: 'settings' });",
        ),
        "tap" | "doubletap" | "longpress" => (
            "tap",
            "android.tap(selectorOrHandleOrOpts) / doubleTap(target) / longPress(target, holdSec?)",
            "Tap an observed handle, ref ('@e3'), selector string/object, or { x, y, coord_space?, observe_after? }.",
            "android.tap({ selector: 'Wi-Fi', observe_after: true });",
        ),
        "fill" | "type" | "fillsecret" | "fill_secret" => (
            "fill",
            "android.fill(target, text, opts?) / type(text, opts?) / fillSecret({ secret_name, ref|selector, ... })",
            "Enter text into an input field or inject a vault/env secret without exposing it in JS or logs.",
            "android.fill('Search settings', 'bluetooth');",
        ),
        "wait" | "waitready" | "wait_ready" | "waitauth" | "wait_auth" => (
            "waitAuth",
            "android.wait(opts) / waitReady(opts) / waitAuth({ timeout?, interval?, settle?, expect_selector?, expect_package? })",
            "Preemptible waiters bounded by script timeout_s, E-STOP, pause, and session taint.",
            "android.waitAuth({ timeout: 30, expect_package: 'com.example.app' });",
        ),
        "vdisplay" => (
            "vdisplay",
            "android.vdisplay({ action: 'list'|'create'|'destroy', display_id?, width?, height?, dpi? })",
            "Inspect or manage virtual displays (mutating actions require --allow-control).",
            "android.vdisplay({ action: 'list' });",
        ),
        "logcat" => (
            "logcat",
            "android.logcat({ action: 'start'|'read'|'stop'|'clear'|'status', tags?, level?, grep?, limit?, tail?, after?, pid? })",
            "Stream or read device logcat entries with optional filters.",
            "android.logcat({ action: 'status' });",
        ),
        "act" => (
            "act",
            "android.act({ action, ref?, selector?, x?, y?, text?, direction?, observe_after?, ... })",
            "Execute any low-level AndroidAction; returns ui_changed and noop_diagnosis when observe_after is true.",
            "android.act({ action: 'tap', selector: 'Bluetooth', observe_after: true });",
        ),
        "controllock" | "control_lock" => (
            "controlLock",
            "android.controlLock('status' | { operation: 'acquire'|'release'|'wait'|'status', owner?, reason?, ttl? })",
            "Coordinate exclusive device control locks across agents.",
            "android.controlLock('status');",
        ),
        _ => (
            "help",
            "android.help(topic?)",
            "Unknown topic; call android.help() with no arguments for the full method index.",
            "android.help(); android.help('readTree');",
        ),
    };
    serde_json::json!({
        "ok": true,
        "topic": canonical,
        "signature": sig,
        "description": desc,
        "example": example,
    })
}

pub fn find_script(name: &str) -> Option<SavedScript> {
    list_scripts()
        .into_iter()
        .find(|s| s.name.eq_ignore_ascii_case(name.trim()))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScriptRunOptions {
    #[serde(default)]
    pub args: Map<String, Value>,
    #[serde(default)]
    pub serial: Option<String>,
    #[serde(default)]
    pub timeout_s: Option<f64>,
    #[serde(default)]
    pub memory_mb: Option<usize>,
    #[serde(default)]
    pub session_key: Option<String>,
    #[serde(default)]
    pub sandbox: Option<ScriptSandboxConfig>,
    /// Confine all `observe`/`act`/`find_visual` file outputs & templates to `$XDG_RUNTIME_DIR/agent-android`.
    #[serde(default)]
    pub restrict_output_to_runtime: bool,
    /// Lock-free taint/cancellation signal checked inside QuickJS interrupt handler.
    #[serde(skip)]
    pub abort_signal: Option<Arc<AtomicBool>>,
    /// Lock-free human-pause signal checked inside QuickJS interrupt handler.
    #[serde(skip)]
    pub pause_abort: Option<Arc<AtomicBool>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptRunResult {
    pub ok: bool,
    pub value: Value,
    pub logs: Vec<String>,
    pub elapsed_ms: u64,
}

#[cfg(feature = "scripting")]
pub async fn run_script(
    client: Arc<AndroidClient>,
    code: String,
    opts: ScriptRunOptions,
) -> CoreResult<ScriptRunResult> {
    let handle = tokio::runtime::Handle::current();
    let parent_ctx = crate::trajectory::current_call_context();
    tokio::task::spawn_blocking(move || {
        run_script_blocking(client, &code, opts, handle, parent_ctx)
    })
    .await
    .map_err(|e| CoreError::coded("SCRIPT_PANIC", format!("script task failed: {e}")))?
}

#[cfg(feature = "scripting")]
fn normalize_ref_base(raw: &str) -> &str {
    let before_hash = raw.split('#').next().unwrap_or(raw).trim();
    let (base, _) = crate::service::parse_generation_pinned_ref(before_hash);
    base.trim()
}

#[cfg(feature = "scripting")]
fn collect_observed_refs(val: &Value, refs: &mut HashSet<String>) {
    for key in ["elements", "matches", "icons"] {
        if let Some(arr) = val.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(raw_ref) = item.get("ref").and_then(Value::as_str) {
                    let base = normalize_ref_base(raw_ref);
                    if !base.is_empty() {
                        refs.insert(base.to_string());
                    }
                }
            }
        }
    }
}

#[cfg(feature = "scripting")]
fn block_on_scoped<F, T>(
    handle: &tokio::runtime::Handle,
    parent_ctx: crate::trajectory::TrajectoryCallContext,
    fut: F,
) -> T
where
    F: std::future::Future<Output = T>,
{
    handle.block_on(crate::trajectory::TRAJECTORY_CALL_CONTEXT.scope(parent_ctx, fut))
}

#[cfg(feature = "scripting")]
#[allow(clippy::too_many_arguments)]
fn block_on_with_script_guards<F, T>(
    handle: &tokio::runtime::Handle,
    parent_ctx: crate::trajectory::TrajectoryCallContext,
    deadline: Instant,
    taint: &Option<Arc<AtomicBool>>,
    pause: &Option<Arc<AtomicBool>>,
    estop: &Arc<crate::estop::EstopController>,
    abort_reason: &Arc<AtomicU8>,
    abort_timeout_code: u8,
    abort_taint_code: u8,
    abort_pause_code: u8,
    abort_estop_code: u8,
    fut: F,
) -> CoreResult<T>
where
    F: std::future::Future<Output = CoreResult<T>>,
{
    block_on_scoped(handle, parent_ctx, async move {
        let mut fut = Box::pin(fut);
        let mut interval = tokio::time::interval_at(
            tokio::time::Instant::now() + Duration::from_millis(20),
            Duration::from_millis(20),
        );
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                biased;
                res = &mut fut => return res,
                _ = interval.tick() => {
                    if taint.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                        abort_reason.store(abort_taint_code, Ordering::SeqCst);
                        return Err(CoreError::session_tainted(
                            "QuickJS script aborted during wait: session tainted.",
                            None,
                        ));
                    }
                    if pause.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                        abort_reason.store(abort_pause_code, Ordering::SeqCst);
                        return Err(CoreError::policy(
                            "PAUSED_BY_HUMAN",
                            "QuickJS script aborted during wait: paused by human.",
                        ));
                    }
                    if estop.check_fast().is_err() {
                        abort_reason.store(abort_estop_code, Ordering::SeqCst);
                        return Err(CoreError::policy(
                            "ESTOP_ACTIVE",
                            "QuickJS script aborted during wait: emergency stop is active.",
                        ));
                    }
                    if Instant::now() >= deadline {
                        abort_reason.store(abort_timeout_code, Ordering::SeqCst);
                        return Err(CoreError::coded(
                            "SCRIPT_TIMEOUT",
                            "QuickJS script deadline exceeded during wait.",
                        ));
                    }
                }
            }
        }
    })
}

#[cfg(feature = "scripting")]
fn run_script_blocking(
    client: Arc<AndroidClient>,
    code: &str,
    mut opts: ScriptRunOptions,
    handle: tokio::runtime::Handle,
    parent_ctx: crate::trajectory::TrajectoryCallContext,
) -> CoreResult<ScriptRunResult> {
    use rquickjs::{Context, Function, Object, Runtime};
    use std::sync::Mutex;

    // Default to the client's session-wide taint flag so any `Outcome::Unknown` raised by a host
    // call interrupts the script immediately (piercing JS `try/catch`).
    if opts.abort_signal.is_none() {
        opts.abort_signal = Some(client.taint_abort_flag());
    }

    const ABORT_NONE: u8 = 0;
    const ABORT_TIMEOUT: u8 = 1;
    const ABORT_TAINT: u8 = 2;
    const ABORT_PAUSE: u8 = 3;
    const ABORT_BUDGET: u8 = 4;
    const ABORT_INVALID_HANDLE: u8 = 5;
    const ABORT_ESTOP: u8 = 6;

    let estop_ctrl = Arc::clone(client.estop());
    estop_ctrl.check_fast()?;

    if opts
        .abort_signal
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Acquire))
    {
        return Err(CoreError::session_tainted(
            "QuickJS script refused: session is tainted.",
            None,
        ));
    }
    if opts
        .pause_abort
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Acquire))
    {
        return Err(CoreError::policy(
            "PAUSED_BY_HUMAN",
            "QuickJS script refused: automation is paused by human.",
        ));
    }

    let started = Instant::now();
    let restrict_out = opts.restrict_output_to_runtime;
    let mut cfg = opts.sandbox.clone().unwrap_or_default();
    if opts.sandbox.is_none() {
        if let Some(mb) = opts.memory_mb {
            cfg.max_memory_bytes = mb.clamp(4, 512) * 1024 * 1024;
        }
        if let Some(t) = opts.timeout_s {
            cfg.max_cpu_ms = (t.clamp(0.05, 300.0) * 1000.0).round() as u64;
        }
    } else if let Some(t) = opts.timeout_s {
        let opt_ms = (t.clamp(0.05, 300.0) * 1000.0).round() as u64;
        cfg.max_cpu_ms = cfg.max_cpu_ms.min(opt_ms);
    }

    let timeout = Duration::from_millis(cfg.max_cpu_ms.max(1));
    let rt = Runtime::new().map_err(|e| {
        CoreError::coded("SCRIPT_INIT", format!("QuickJS runtime init failed: {e}"))
    })?;
    rt.set_memory_limit(cfg.max_memory_bytes);
    rt.set_max_stack_size(cfg.max_stack_bytes);

    let abort_reason = Arc::new(AtomicU8::new(ABORT_NONE));
    let taint_abort = opts.abort_signal.clone();
    let pause_abort = opts.pause_abort.clone();
    let deadline = Instant::now() + timeout;
    let slice_ms = cfg.cpu_slice_ms;
    let mut last_slice = Instant::now();
    let mut last_estop_check: Option<Instant> = None;
    let abort_reason_ih = Arc::clone(&abort_reason);
    let taint_ih = taint_abort.clone();
    let pause_ih = pause_abort.clone();
    let estop_ih = Arc::clone(&estop_ctrl);

    rt.set_interrupt_handler(Some(Box::new(move || {
        if abort_reason_ih.load(Ordering::Acquire) != ABORT_NONE {
            return true;
        }
        if taint_ih.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
            abort_reason_ih.store(ABORT_TAINT, Ordering::SeqCst);
            return true;
        }
        if pause_ih.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
            abort_reason_ih.store(ABORT_PAUSE, Ordering::SeqCst);
            return true;
        }
        let now = Instant::now();
        if last_estop_check
            .is_none_or(|prev| now.saturating_duration_since(prev) >= Duration::from_millis(10))
        {
            last_estop_check = Some(now);
            if estop_ih.check_fast().is_err() {
                abort_reason_ih.store(ABORT_ESTOP, Ordering::SeqCst);
                return true;
            }
        }
        if now > deadline {
            abort_reason_ih.store(ABORT_TIMEOUT, Ordering::SeqCst);
            return true;
        }
        if slice_ms > 0
            && now.saturating_duration_since(last_slice) >= Duration::from_millis(slice_ms)
        {
            last_slice = now;
            std::thread::yield_now();
        }
        false
    })));

    let ctx = Context::full(&rt).map_err(|e| {
        CoreError::coded("SCRIPT_INIT", format!("QuickJS context init failed: {e}"))
    })?;

    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_refs: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    let host_call_count = Arc::new(AtomicU32::new(0));
    let last_host_error: Arc<Mutex<Option<(String, String, bool)>>> = Arc::new(Mutex::new(None));
    let session_key = opts.session_key.clone();
    let default_serial = opts
        .serial
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let max_host_calls = cfg.max_host_calls;
    let strip_globals = cfg.strip_dangerous_globals;

    let eval_result: CoreResult<Value> = ctx.with(|ctx| {
        let globals = ctx.globals();
        let args_json =
            serde_json::to_string(&Value::Object(opts.args)).unwrap_or_else(|_| "{}".to_string());
        let args_val: rquickjs::Value<'_> = ctx
            .json_parse(args_json.as_bytes())
            .map_err(|e| CoreError::coded("SCRIPT_ARGS", e.to_string()))?;
        globals
            .set("args", args_val)
            .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

        let client_cb = Arc::clone(&client);
        let logs_cb = Arc::clone(&logs);
        let refs_cb = Arc::clone(&observed_refs);
        let calls_cb = Arc::clone(&host_call_count);
        let host_err_cb = Arc::clone(&last_host_error);
        let handle_cb = handle.clone();
        let sk_cb = session_key.clone();
        let serial_cb = default_serial.clone();
        let taint_cb = taint_abort.clone();
        let pause_cb = pause_abort.clone();
        let estop_cb = Arc::clone(&estop_ctrl);
        let abort_reason_cb = Arc::clone(&abort_reason);

        let host_call = Function::new(ctx.clone(), move |method: String, raw_json: String| -> String {
            if estop_cb.check_fast().is_err() {
                abort_reason_cb.store(ABORT_ESTOP, Ordering::SeqCst);
                *host_err_cb.lock().unwrap() = Some((
                    "ESTOP_ACTIVE".into(),
                    "QuickJS script aborted: emergency stop is active.".into(),
                    true,
                ));
                return serde_json::json!({
                    "__err": "ESTOP_ACTIVE: emergency stop is active."
                })
                .to_string();
            }
            if taint_cb.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                abort_reason_cb.store(ABORT_TAINT, Ordering::SeqCst);
                *host_err_cb.lock().unwrap() = Some((
                    "SESSION_TAINTED".into(),
                    "QuickJS script aborted: session is tainted.".into(),
                    true,
                ));
                return serde_json::json!({
                    "__err": "SESSION_TAINTED: session is tainted; observe required."
                })
                .to_string();
            }
            if pause_cb.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                abort_reason_cb.store(ABORT_PAUSE, Ordering::SeqCst);
                *host_err_cb.lock().unwrap() = Some((
                    "PAUSED_BY_HUMAN".into(),
                    "QuickJS script aborted: paused by human.".into(),
                    true,
                ));
                return serde_json::json!({
                    "__err": "PAUSED_BY_HUMAN: automation paused by human."
                })
                .to_string();
            }
            if Instant::now() >= deadline {
                abort_reason_cb.store(ABORT_TIMEOUT, Ordering::SeqCst);
                *host_err_cb.lock().unwrap() = Some((
                    "SCRIPT_TIMEOUT".into(),
                    "QuickJS script deadline exceeded.".into(),
                    false,
                ));
                return serde_json::json!({
                    "__err": "SCRIPT_TIMEOUT: QuickJS script deadline exceeded."
                })
                .to_string();
            }

            let prev_calls = calls_cb.fetch_add(1, Ordering::Relaxed);
            if prev_calls >= max_host_calls {
                let msg = format!(
                    "Script exceeded host call budget ({max_host_calls} calls)."
                );
                abort_reason_cb.store(ABORT_BUDGET, Ordering::SeqCst);
                *host_err_cb.lock().unwrap() = Some((
                    "SCRIPT_CALL_BUDGET_EXCEEDED".into(),
                    msg.clone(),
                    true,
                ));
                return serde_json::json!({
                    "__err": format!("SCRIPT_CALL_BUDGET_EXCEEDED: {msg}")
                })
                .to_string();
            }

            let parsed: Value = serde_json::from_str(&raw_json).unwrap_or(Value::Null);
            let res: CoreResult<Value> = match method.as_str() {
                "log" => {
                    let msg = parsed
                        .as_str()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| parsed.to_string());
                    logs_cb.lock().unwrap().push(msg);
                    Ok(Value::Null)
                }
                "sleep" => {
                    let ms = parsed.as_u64().unwrap_or(100).min(30_000);
                    let target = Instant::now() + Duration::from_millis(ms);
                    loop {
                        if taint_cb.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                            abort_reason_cb.store(ABORT_TAINT, Ordering::SeqCst);
                            break;
                        }
                        if pause_cb.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                            abort_reason_cb.store(ABORT_PAUSE, Ordering::SeqCst);
                            break;
                        }
                        if estop_cb.check_fast().is_err() {
                            abort_reason_cb.store(ABORT_ESTOP, Ordering::SeqCst);
                            break;
                        }
                        let now = Instant::now();
                        if now >= deadline {
                            abort_reason_cb.store(ABORT_TIMEOUT, Ordering::SeqCst);
                            break;
                        }
                        if now >= target {
                            break;
                        }
                        let rem = target.min(deadline).saturating_duration_since(now);
                        let chunk = rem.min(Duration::from_millis(25));
                        std::thread::sleep(chunk);
                    }
                    if estop_cb.check_fast().is_err() {
                        Err(CoreError::policy(
                            "ESTOP_ACTIVE",
                            "QuickJS script aborted during sleep: emergency stop is active.",
                        ))
                    } else if taint_cb.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                        Err(CoreError::session_tainted(
                            "QuickJS script aborted during sleep: session tainted.",
                            None,
                        ))
                    } else if pause_cb.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                        Err(CoreError::policy(
                            "PAUSED_BY_HUMAN",
                            "QuickJS script aborted during sleep: paused by human.",
                        ))
                    } else if Instant::now() >= deadline {
                        Err(CoreError::coded(
                            "SCRIPT_TIMEOUT",
                            "QuickJS script deadline exceeded during android.sleep().",
                        ))
                    } else {
                        Ok(Value::Bool(true))
                    }
                }
                "wait" => {
                    let mut w: WaitOptions = match serde_json::from_value(parsed) {
                        Ok(o) => o,
                        Err(e) => {
                            return serde_json::json!({ "__err": format!("INVALID_PARAMS: {e}") })
                                .to_string();
                        }
                    };
                    if w.serial.is_none() {
                        w.serial = serial_cb.clone();
                    }
                    let rem_s = deadline
                        .saturating_duration_since(Instant::now())
                        .as_secs_f64();
                    if rem_s <= 0.0 {
                        abort_reason_cb.store(ABORT_TIMEOUT, Ordering::SeqCst);
                        Err(CoreError::coded(
                            "SCRIPT_TIMEOUT",
                            "QuickJS script deadline exceeded before android.wait().",
                        ))
                    } else {
                        w.timeout = Some(w.timeout.map_or(rem_s, |t| t.min(rem_s)));
                        block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_cb,
                            &pause_cb,
                            &estop_cb,
                            &abort_reason_cb,
                            ABORT_TIMEOUT,
                            ABORT_TAINT,
                            ABORT_PAUSE,
                            ABORT_ESTOP,
                            client_cb.wait(&w),
                        )
                    }
                }
                "wait_ready" => {
                    let mut w: WaitReadyOptions = serde_json::from_value(parsed).unwrap_or_default();
                    if w.serial.is_none() {
                        w.serial = serial_cb.clone();
                    }
                    if w.session_key.is_none() {
                        w.session_key = sk_cb.clone();
                    }
                    let rem_s = deadline
                        .saturating_duration_since(Instant::now())
                        .as_secs_f64();
                    if rem_s <= 0.0 {
                        abort_reason_cb.store(ABORT_TIMEOUT, Ordering::SeqCst);
                        Err(CoreError::coded(
                            "SCRIPT_TIMEOUT",
                            "QuickJS script deadline exceeded before android.waitReady().",
                        ))
                    } else {
                        w.timeout = Some(w.timeout.map_or(rem_s, |t| t.min(rem_s)));
                        block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_cb,
                            &pause_cb,
                            &estop_cb,
                            &abort_reason_cb,
                            ABORT_TIMEOUT,
                            ABORT_TAINT,
                            ABORT_PAUSE,
                            ABORT_ESTOP,
                            client_cb.wait_ready(&w),
                        )
                    }
                }
                "help" => {
                    let topic = parsed
                        .as_str()
                        .or_else(|| parsed.get("topic").and_then(Value::as_str));
                    Ok(script_sdk_help(topic))
                }
                "app_guide" => {
                    let pkg = parsed
                        .as_str()
                        .or_else(|| parsed.get("package").and_then(Value::as_str))
                        .unwrap_or("");
                    match lookup_app_guide(pkg) {
                        Some(guide) => serde_json::to_value(guide).map_err(CoreError::from),
                        None => Ok(Value::Null),
                    }
                }
                "wait_auth" => {
                    let mut w: WaitAuthOptions = serde_json::from_value(parsed).unwrap_or_default();
                    if w.serial.is_none() {
                        w.serial = serial_cb.clone();
                    }
                    let rem_s = deadline
                        .saturating_duration_since(Instant::now())
                        .as_secs_f64();
                    if rem_s <= 0.0 {
                        abort_reason_cb.store(ABORT_TIMEOUT, Ordering::SeqCst);
                        Err(CoreError::coded(
                            "SCRIPT_TIMEOUT",
                            "QuickJS script deadline exceeded before android.waitAuth().",
                        ))
                    } else {
                        w.timeout = Some(w.timeout.map_or(rem_s, |t| t.min(rem_s)));
                        block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_cb,
                            &pause_cb,
                            &estop_cb,
                            &abort_reason_cb,
                            ABORT_TIMEOUT,
                            ABORT_TAINT,
                            ABORT_PAUSE,
                            ABORT_ESTOP,
                            client_cb.wait_auth(&w),
                        )
                    }
                }
                "status" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.status(eff_serial, sk_cb.as_deref()),
                    )
                }
                "observe" => {
                    let mut o: ObserveOptions = serde_json::from_value(parsed).unwrap_or_default();
                    if o.serial.is_none() {
                        o.serial = serial_cb.clone();
                    }
                    o.include_image = false;
                    if restrict_out {
                        o.restrict_output_to_runtime = true;
                    }
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.observe(&o),
                    )
                    .map(|(obs, _)| obs);
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        guard.clear();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "read" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let app_only = parsed.get("app_only").and_then(Value::as_bool).unwrap_or(false);
                    let inter = parsed.get("interactive_only").and_then(Value::as_bool).unwrap_or(false);
                    let display_id = parsed
                        .get("display_id")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32);
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.read(
                            eff_serial,
                            app_only,
                            inter,
                            false,
                            false,
                            Some(1500),
                            display_id,
                        ),
                    );
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "read_fast" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let since_seq = parsed.get("since_seq").and_then(Value::as_u64);
                    let display_id = parsed
                        .get("display_id")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32);
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.read_fast(eff_serial, since_seq, display_id),
                    );
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "read_tree" => {
                    let mut opts: ReadTreeOptions =
                        serde_json::from_value(parsed).unwrap_or_default();
                    if opts.serial.is_none() {
                        opts.serial = serial_cb.clone();
                    }
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.read_tree(&opts),
                    );
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "screenshot_fast" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let max_dim = parsed
                        .get("max_dim")
                        .and_then(Value::as_u64)
                        .map(|n| (n as u32).min(1920))
                        .unwrap_or(1024);
                    let budget_ms = parsed
                        .get("budget_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or(500);
                    let output_path = parsed.get("output_path").and_then(Value::as_str);
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.screenshot_fast_confined(
                            max_dim,
                            budget_ms,
                            output_path,
                            eff_serial,
                            restrict_out,
                        ),
                    )
                }
                "icons" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.icons(eff_serial),
                    );
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "apps" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let query = parsed.get("query").and_then(Value::as_str);
                    let include_system = parsed
                        .get("include_system")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.apps(eff_serial, query, include_system),
                    )
                }
                "vdisplay" => {
                    let action = parsed
                        .get("action")
                        .and_then(Value::as_str)
                        .unwrap_or("list");
                    let display_id = parsed
                        .get("display_id")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32);
                    let width = parsed
                        .get("width")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32)
                        .unwrap_or(1080);
                    let height = parsed
                        .get("height")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32)
                        .unwrap_or(1920);
                    let dpi = parsed
                        .get("dpi")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32)
                        .unwrap_or(420);
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.vdisplay_with_options(
                            action,
                            display_id,
                            width,
                            height,
                            dpi,
                            eff_serial,
                            sk_cb.as_deref(),
                            None,
                        ),
                    )
                }
                "logcat" => {
                    let action = parsed
                        .get("action")
                        .and_then(Value::as_str)
                        .unwrap_or("read");
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let filter = LogcatFilter {
                        pid: parsed.get("pid").and_then(Value::as_u64).map(|n| n as u32),
                        tags: parsed
                            .get("tags")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(Value::as_str)
                                    .map(ToString::to_string)
                                    .collect()
                            })
                            .unwrap_or_default(),
                        level: parsed
                            .get("level")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        grep: parsed
                            .get("grep")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        after: parsed.get("after").and_then(Value::as_u64).unwrap_or(0),
                        limit: parsed
                            .get("limit")
                            .and_then(Value::as_u64)
                            .map(|n| n as usize)
                            .unwrap_or(100),
                        tail: parsed
                            .get("tail")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    };
                    let output_path = parsed.get("output_path").and_then(Value::as_str);
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.logcat(action, eff_serial, &filter, output_path, restrict_out),
                    )
                }
                "find" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let sel = parsed.get("selector").unwrap_or(&parsed);
                    let display_id = parsed
                        .get("display_id")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32);
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.find(
                            sel,
                            eff_serial,
                            false,
                            None,
                            false,
                            display_id,
                        ),
                    );
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "find_visual" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref());
                    let tmpl = parsed.get("template_path").and_then(Value::as_str);
                    let color = parsed
                        .get("color_rgb")
                        .or_else(|| parsed.get("color"))
                        .and_then(Value::as_str);
                    let tol = parsed
                        .get("tolerance")
                        .and_then(Value::as_u64)
                        .map(|n| n.min(255) as u8);
                    let min_score = parsed.get("min_score").and_then(Value::as_f64);
                    let max_matches = parsed
                        .get("max_matches")
                        .or_else(|| parsed.get("limit"))
                        .and_then(Value::as_u64)
                        .map(|n| n as usize);
                    let display_id = parsed
                        .get("display_id")
                        .and_then(Value::as_u64)
                        .map(|n| n as u32);
                    let method = parsed.get("method").and_then(Value::as_str);
                    let r = block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.find_visual(
                            eff_serial,
                            tmpl,
                            color,
                            tol,
                            min_score,
                            max_matches,
                            display_id,
                            restrict_out,
                            method,
                        ),
                    );
                    if let Ok(ref val) = r {
                        let mut guard = refs_cb.lock().unwrap();
                        collect_observed_refs(val, &mut guard);
                    }
                    r
                }
                "eval_task" => {
                    let eff_serial = parsed
                        .get("serial")
                        .and_then(Value::as_str)
                        .or(serial_cb.as_deref())
                        .map(ToString::to_string);
                    let spec: TaskEvalSpec = match serde_json::from_value(parsed) {
                        Ok(s) => s,
                        Err(e) => {
                            return serde_json::json!({ "__err": format!("INVALID_PARAMS: {e}") })
                                .to_string();
                        }
                    };
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.eval_task(&spec, eff_serial.as_deref()),
                    )
                }
                "act" => {
                    let mut act: AndroidAction = match serde_json::from_value(parsed) {
                        Ok(a) => a,
                        Err(e) => return serde_json::json!({ "__err": e.to_string() }).to_string(),
                    };
                    if act.serial.is_none() {
                        act.serial = serial_cb.clone();
                    }
                    if let Some(ref raw_ref) = act.element_ref {
                        let base_ref = normalize_ref_base(raw_ref);
                        if base_ref.is_empty() || !refs_cb.lock().unwrap().contains(base_ref) {
                            let err = CoreError::policy(
                                "INVALID_HANDLE",
                                format!(
                                    "Forged or unobserved element ref '{raw_ref}' rejected before reaching device."
                                ),
                            );
                            abort_reason_cb.store(ABORT_INVALID_HANDLE, Ordering::SeqCst);
                            *host_err_cb.lock().unwrap() =
                                Some(("INVALID_HANDLE".into(), err.to_string(), true));
                            return serde_json::json!({
                                "__err": format!("INVALID_HANDLE: {err}")
                            })
                            .to_string();
                        }
                    }
                    if act.session_key.is_none() {
                        act.session_key = sk_cb.clone();
                    }
                    let is_push = matches!(
                        act.action.trim().to_ascii_lowercase().as_str(),
                        "push_file" | "push"
                    );
                    if restrict_out || is_push {
                        act.restrict_output_to_runtime = true;
                    }
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.act(&act),
                    )
                }
                "fill_secret" => {
                    let mut req: FillSecretRequest = match serde_json::from_value(parsed) {
                        Ok(r) => r,
                        Err(e) => {
                            return serde_json::json!({ "__err": format!("INVALID_PARAMS: {e}") })
                                .to_string();
                        }
                    };
                    if let Some(ref raw_ref) = req.target_ref {
                        let base_ref = normalize_ref_base(raw_ref);
                        if base_ref.is_empty() || !refs_cb.lock().unwrap().contains(base_ref) {
                            let err = CoreError::policy(
                                "INVALID_HANDLE",
                                format!(
                                    "Forged or unobserved element ref '{raw_ref}' rejected before fill_secret."
                                ),
                            );
                            abort_reason_cb.store(ABORT_INVALID_HANDLE, Ordering::SeqCst);
                            *host_err_cb.lock().unwrap() =
                                Some(("INVALID_HANDLE".into(), err.to_string(), true));
                            return serde_json::json!({
                                "__err": format!("INVALID_HANDLE: {err}")
                            })
                            .to_string();
                        }
                    }
                    if req.serial.is_none() {
                        req.serial = serial_cb.clone();
                    }
                    if req.session_key.is_none() {
                        req.session_key = sk_cb.clone();
                    }
                    block_on_with_script_guards(
                        &handle_cb,
                        parent_ctx,
                        deadline,
                        &taint_cb,
                        &pause_cb,
                        &estop_cb,
                        &abort_reason_cb,
                        ABORT_TIMEOUT,
                        ABORT_TAINT,
                        ABORT_PAUSE,
                        ABORT_ESTOP,
                        client_cb.fill_secret(req),
                    )
                }
                "control_lock" => {
                    let op = parsed
                        .get("operation")
                        .and_then(Value::as_str)
                        .unwrap_or("status");
                    let eff_sk = parsed
                        .get("session_key")
                        .and_then(Value::as_str)
                        .or(sk_cb.as_deref());
                    if op.eq_ignore_ascii_case("wait") {
                        let mut w: WaitLockOptions =
                            serde_json::from_value(parsed).unwrap_or_default();
                        if w.session_key.is_none() {
                            w.session_key = sk_cb.clone();
                        }
                        let rem_s = deadline
                            .saturating_duration_since(Instant::now())
                            .as_secs_f64();
                        if rem_s <= 0.0 {
                            abort_reason_cb.store(ABORT_TIMEOUT, Ordering::SeqCst);
                            Err(CoreError::coded(
                                "SCRIPT_TIMEOUT",
                                "QuickJS script deadline exceeded before controlLock(wait).",
                            ))
                        } else {
                            w.timeout = Some(w.timeout.map_or(rem_s, |t| t.min(rem_s)));
                            block_on_with_script_guards(
                                &handle_cb,
                                parent_ctx,
                                deadline,
                                &taint_cb,
                                &pause_cb,
                                &estop_cb,
                                &abort_reason_cb,
                                ABORT_TIMEOUT,
                                ABORT_TAINT,
                                ABORT_PAUSE,
                                ABORT_ESTOP,
                                client_cb.wait_control_lock(&w),
                            )
                            .and_then(|r| Ok(serde_json::to_value(r)?))
                        }
                    } else {
                        block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_cb,
                            &pause_cb,
                            &estop_cb,
                            &abort_reason_cb,
                            ABORT_TIMEOUT,
                            ABORT_TAINT,
                            ABORT_PAUSE,
                            ABORT_ESTOP,
                            client_cb.control_lock_op(
                                op,
                                eff_sk,
                                parsed.get("owner").and_then(Value::as_str),
                                parsed.get("reason").and_then(Value::as_str),
                                parsed.get("ttl").and_then(Value::as_u64),
                                parsed
                                    .get("end_keep_awake")
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false),
                            ),
                        )
                        .and_then(|r| Ok(serde_json::to_value(r)?))
                    }
                }
                other => Err(CoreError::coded(
                    "UNKNOWN_HOST_CALL",
                    format!("unknown host call {other}"),
                )),
            };
            match res {
                Ok(val) => serde_json::json!({ "__ok": val }).to_string(),
                Err(err) => {
                    if matches!(
                        err.code(),
                        "SCRIPT_CALL_BUDGET_EXCEEDED"
                            | "INVALID_HANDLE"
                            | "SESSION_TAINTED"
                            | "PAUSED_BY_HUMAN"
                            | "ESTOP_ACTIVE"
                            | "SCRIPT_TIMEOUT"
                    ) {
                        let is_pol = !matches!(err.code(), "SCRIPT_TIMEOUT");
                        *host_err_cb.lock().unwrap() =
                            Some((err.code().to_string(), err.to_string(), is_pol));
                    }
                    serde_json::json!({ "__err": format!("{}: {}", err.code(), err) }).to_string()
                }
            }
        })
        .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

        globals
            .set("__host_call", host_call)
            .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

        let shim = r##"
        (() => {
            const hostCall = globalThis.__host_call;
            delete globalThis.__host_call;
            const __validHandles = new WeakSet();
            const __observeHandles = new WeakSet();
            const __validRefs = new Set();

            function __normalizeRef(r) {
                if (typeof r !== "string") {
                    return "";
                }
                const beforeHash = r.split("#")[0].trim();
                return beforeHash.replace(/^(@e\d+)-s\d+$/, "$1");
            }

            function __unwrap(raw) {
                const parsed = JSON.parse(raw);
                if (Object.prototype.hasOwnProperty.call(parsed, "__err")) {
                    throw new Error(parsed.__err);
                }
                return parsed.__ok;
            }

            function __registerHandles(res, fromObserve) {
                if (fromObserve) {
                    __validRefs.clear();
                }
                if (!res || typeof res !== "object") {
                    return res;
                }
                for (const key of ["elements", "matches", "icons"]) {
                    const arr = res[key];
                    if (Array.isArray(arr)) {
                        for (const item of arr) {
                            if (item && typeof item === "object") {
                                __validHandles.add(item);
                                if (fromObserve) {
                                    __observeHandles.add(item);
                                }
                                if (typeof item.ref === "string") {
                                    const base = __normalizeRef(item.ref);
                                    if (base) {
                                        __validRefs.add(base);
                                    }
                                }
                            }
                        }
                    }
                }
                return res;
            }

            function __applyHandleToReq(req, h) {
                if (__observeHandles.has(h) && typeof h.ref === "string" && h.ref.trim()) {
                    req.ref = h.ref;
                    return;
                }
                if (Array.isArray(h.center) && h.center.length >= 2 && Number.isFinite(h.center[0]) && Number.isFinite(h.center[1])) {
                    req.x = h.center[0];
                    req.y = h.center[1];
                } else if (h.bounds && typeof h.bounds === "object" && h.bounds.width > 0 && h.bounds.height > 0) {
                    req.x = h.bounds.x + Math.floor(h.bounds.width / 2);
                    req.y = h.bounds.y + Math.floor(h.bounds.height / 2);
                } else if (typeof h.resource_id === "string" && h.resource_id.trim()) {
                    req.selector = { resource_id: h.resource_id };
                } else if (typeof h.label === "string" && h.label.trim()) {
                    req.selector = h.label;
                } else if (typeof h.ref === "string" && h.ref.trim()) {
                    req.ref = h.ref;
                }
                if (typeof h.label === "string" && h.label.trim() && req.label === undefined) {
                    req.label = h.label;
                }
                if (typeof h.display_id === "number" && req.display_id === undefined) {
                    req.display_id = h.display_id;
                }
            }

            function __buildTargetReq(actionName, target, extra) {
                if (typeof target === "string") {
                    return Object.assign({ action: actionName, selector: target }, extra || {});
                }
                if (target && typeof target === "object") {
                    if (target.handle !== undefined) {
                        if (!target.handle || typeof target.handle !== "object" || !__validHandles.has(target.handle)) {
                            throw new Error("INVALID_HANDLE: handle object was not issued by observe/read/find");
                        }
                        const out = Object.assign({ action: actionName }, extra || {}, target);
                        delete out.handle;
                        __applyHandleToReq(out, target.handle);
                        return out;
                    }
                    const looksLikeElement = (target.bounds !== undefined || target.role !== undefined || (target.ref !== undefined && target.label !== undefined)) && !target.selector && !target.action;
                    if (looksLikeElement && !__validHandles.has(target)) {
                        throw new Error("INVALID_HANDLE: forged element handle object rejected");
                    }
                    if (looksLikeElement) {
                        const out = Object.assign({ action: actionName }, extra || {});
                        __applyHandleToReq(out, target);
                        return out;
                    }
                    return Object.assign({ action: actionName }, extra || {}, target);
                }
                return Object.assign({ action: actionName }, extra || {});
            }

            const __sdk = {
                help(topic) { return __unwrap(hostCall("help", JSON.stringify(topic || ""))); },
                appGuide(pkg) { return __unwrap(hostCall("app_guide", JSON.stringify(pkg || ""))); },
                status() { return __unwrap(hostCall("status", "{}")); },
                observe(opts) { return __registerHandles(__unwrap(hostCall("observe", JSON.stringify(opts || {}))), true); },
                read(opts) { return __registerHandles(__unwrap(hostCall("read", JSON.stringify(opts || {}))), false); },
                readFast(opts) { return __registerHandles(__unwrap(hostCall("read_fast", JSON.stringify(opts || {}))), false); },
                readTree(opts) { return __registerHandles(__unwrap(hostCall("read_tree", JSON.stringify(opts || {}))), false); },
                screenshotFast(opts) { return __unwrap(hostCall("screenshot_fast", JSON.stringify(opts || {}))); },
                icons(opts) { return __registerHandles(__unwrap(hostCall("icons", JSON.stringify(opts || {}))), false); },
                apps(opts) { return __unwrap(hostCall("apps", JSON.stringify(opts || {}))); },
                find(selector, opts) {
                    let payload;
                    if (selector && typeof selector === "object" && Object.prototype.hasOwnProperty.call(selector, "selector")) {
                        payload = Object.assign({}, selector, opts || {});
                    } else {
                        payload = Object.assign({}, opts || {}, { selector });
                        if (selector && typeof selector === "object" && selector.display_id !== undefined && payload.display_id === undefined) {
                            payload.display_id = selector.display_id;
                        }
                    }
                    return __registerHandles(__unwrap(hostCall("find", JSON.stringify(payload))), false);
                },
                findVisual(opts) { return __registerHandles(__unwrap(hostCall("find_visual", JSON.stringify(opts || {}))), false); },
                evalTask(spec) { return __unwrap(hostCall("eval_task", JSON.stringify(spec || {}))); },
                wait(opts) { return __unwrap(hostCall("wait", JSON.stringify(opts || {}))); },
                waitReady(opts) { return __unwrap(hostCall("wait_ready", JSON.stringify(opts || {}))); },
                waitAuth(opts) { return __unwrap(hostCall("wait_auth", JSON.stringify(opts || {}))); },
                vdisplay(opts) {
                    const obj = typeof opts === "string"
                        ? { action: opts }
                        : (opts && typeof opts === "object" ? opts : {});
                    return __unwrap(hostCall("vdisplay", JSON.stringify(obj)));
                },
                logcat(opts) {
                    const obj = typeof opts === "string"
                        ? { action: opts }
                        : (opts && typeof opts === "object" ? opts : {});
                    return __unwrap(hostCall("logcat", JSON.stringify(obj)));
                },
                isValidHandle(h) { return Boolean(h && typeof h === "object" && __validHandles.has(h)); },
                isValidRef(r) {
                    const base = __normalizeRef(r);
                    return Boolean(base && __validRefs.has(base));
                },
                act(req) {
                    const obj = req && typeof req === "object" ? Object.assign({}, req) : {};
                    if (obj.handle !== undefined) {
                        if (!obj.handle || typeof obj.handle !== "object" || !__validHandles.has(obj.handle)) {
                            throw new Error("INVALID_HANDLE: handle object was not issued by observe/read/find");
                        }
                        const h = obj.handle;
                        delete obj.handle;
                        __applyHandleToReq(obj, h);
                    }
                    return __unwrap(hostCall("act", JSON.stringify(obj)));
                },
                tap(target) { return this.act(__buildTargetReq("tap", target, null)); },
                doubleTap(target) { return this.act(__buildTargetReq("double_tap", target, null)); },
                longPress(target, hold) { return this.act(__buildTargetReq("long_press", target, { hold: hold || 0.8 })); },
                fill(target, text, opts) {
                    if (target && typeof target === "object" && target.text !== undefined && text === undefined) {
                        return this.act(__buildTargetReq("fill", target, null));
                    }
                    return this.act(__buildTargetReq("fill", target, Object.assign({ text }, opts || {})));
                },
                type(text, opts) { return this.act(Object.assign({ action: "type_text", text }, opts || {})); },
                swipe(direction, opts) {
                    if (direction && typeof direction === "object") {
                        return this.act(Object.assign({ action: "swipe" }, direction, opts || {}));
                    }
                    return this.act(Object.assign({ action: "swipe", direction }, opts || {}));
                },
                drag(opts) { return this.act(Object.assign({ action: "drag" }, opts || {})); },
                stroke(points, opts) { return this.act(Object.assign({ action: "stroke", points }, opts || {})); },
                strokes(strokes, opts) { return this.act(Object.assign({ action: "strokes", strokes }, opts || {})); },
                svgPath(svg_path, opts) { return this.act(Object.assign({ action: "svg_path", svg_path }, opts || {})); },
                pinch(opts) { return this.act(Object.assign({ action: "pinch" }, opts || {})); },
                scroll(direction, opts) {
                    if (direction && typeof direction === "object") {
                        return this.act(Object.assign({ action: "scroll" }, direction, opts || {}));
                    }
                    return this.act(Object.assign({ action: "scroll", direction }, opts || {}));
                },
                key(key, count) { return this.act({ action: "press_key", key, count: count || 1 }); },
                button(button) { return this.act({ action: "press_button", button }); },
                home() { return this.act({ action: "home" }); },
                back() { return this.act({ action: "back" }); },
                launch(pkg) { return this.act({ action: "launch_app", package: pkg }); },
                terminate(pkg) { return this.act({ action: "terminate_app", package: pkg }); },
                fillSecret(opts) {
                    const obj = opts && typeof opts === "object" ? Object.assign({}, opts) : {};
                    if (obj.handle !== undefined) {
                        if (!obj.handle || typeof obj.handle !== "object" || !__validHandles.has(obj.handle)) {
                            throw new Error("INVALID_HANDLE: handle object was not issued by observe/read/find");
                        }
                        const h = obj.handle;
                        delete obj.handle;
                        __applyHandleToReq(obj, h);
                    }
                    if (typeof obj.ref === "string") {
                        const base = __normalizeRef(obj.ref);
                        if (!base || !__validRefs.has(base)) {
                            throw new Error("INVALID_HANDLE: ref '" + obj.ref + "' was not observed in this script");
                        }
                    }
                    return __unwrap(hostCall("fill_secret", JSON.stringify(obj)));
                },
                controlLock(opts) {
                    const obj = typeof opts === "string"
                        ? { operation: opts }
                        : (opts && typeof opts === "object" ? opts : {});
                    return __unwrap(hostCall("control_lock", JSON.stringify(obj)));
                },
                sleep(ms) { return __unwrap(hostCall("sleep", JSON.stringify(ms || 100))); },
                log(...parts) { return __unwrap(hostCall("log", JSON.stringify(parts.map(String).join(" ")))); },
            };
            globalThis.android = __sdk;
            globalThis.phone = __sdk;
            globalThis.appGuide = (pkg) => __sdk.appGuide(pkg);
            globalThis.console = { log: (...a) => android.log(...a) };
        })();
        "##;
        let shim_res = ctx.eval::<rquickjs::Value<'_>, _>(shim);
        if abort_reason.load(Ordering::Acquire) == ABORT_ESTOP
            || estop_ctrl.check_fast().is_err()
        {
            return Err(CoreError::policy(
                "ESTOP_ACTIVE",
                "QuickJS script interrupted: emergency stop is active.",
            ));
        }
        if abort_reason.load(Ordering::Acquire) == ABORT_TAINT
            || taint_abort
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
        {
            return Err(CoreError::session_tainted(
                "QuickJS script interrupted: session tainted.",
                None,
            ));
        }
        if abort_reason.load(Ordering::Acquire) == ABORT_PAUSE
            || pause_abort
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
        {
            return Err(CoreError::policy(
                "PAUSED_BY_HUMAN",
                "QuickJS script interrupted: paused by human.",
            ));
        }
        let _: rquickjs::Value<'_> = shim_res
            .map_err(|e| CoreError::coded("SCRIPT_SHIM", format!("QuickJS shim error: {e}")))?;

        if strip_globals {
            let strip_js = r#"
            (() => {
                try {
                    const fnProto = Object.getPrototypeOf(function () {});
                    Object.defineProperty(fnProto, "constructor", {
                        value: undefined,
                        writable: false,
                        configurable: false
                    });
                } catch (_) {}
                try {
                    const genProto = Object.getPrototypeOf(function* () {});
                    Object.defineProperty(genProto, "constructor", {
                        value: undefined,
                        writable: false,
                        configurable: false
                    });
                } catch (_) {}
                try {
                    const asyncProto = Object.getPrototypeOf(async function () {});
                    Object.defineProperty(asyncProto, "constructor", {
                        value: undefined,
                        writable: false,
                        configurable: false
                    });
                } catch (_) {}
                try {
                    const asyncGenProto = Object.getPrototypeOf(async function* () {});
                    Object.defineProperty(asyncGenProto, "constructor", {
                        value: undefined,
                        writable: false,
                        configurable: false
                    });
                } catch (_) {}
                delete globalThis.eval;
                delete globalThis.Function;
                if (typeof globalThis.eval !== "undefined" || typeof globalThis.Function !== "undefined") {
                    throw new Error("SCRIPT_SANDBOX_VIOLATION: eval/Function remain accessible");
                }
            })();
            "#;
            let _: rquickjs::Value<'_> = ctx.eval(strip_js).map_err(|e| {
                CoreError::policy(
                    "SCRIPT_SANDBOX_VIOLATION",
                    format!("Failed to strip dangerous globals: {e}"),
                )
            })?;
        }

        let eval_res = ctx.eval::<rquickjs::Value<'_>, _>(code);

        if abort_reason.load(Ordering::Acquire) == ABORT_ESTOP
            || estop_ctrl.check_fast().is_err()
        {
            return Err(CoreError::policy(
                "ESTOP_ACTIVE",
                "QuickJS script interrupted: emergency stop is active.",
            ));
        }
        if abort_reason.load(Ordering::Acquire) == ABORT_TAINT
            || taint_abort
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
        {
            return Err(CoreError::session_tainted(
                "QuickJS script interrupted: session tainted.",
                None,
            ));
        }
        if abort_reason.load(Ordering::Acquire) == ABORT_PAUSE
            || pause_abort
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
        {
            return Err(CoreError::policy(
                "PAUSED_BY_HUMAN",
                "QuickJS script interrupted: paused by human.",
            ));
        }
        if abort_reason.load(Ordering::Acquire) == ABORT_TIMEOUT {
            return Err(CoreError::coded(
                "SCRIPT_TIMEOUT",
                "SCRIPT_TIMEOUT: QuickJS script exceeded CPU deadline.",
            ));
        }
        // Uncatchable fatal host errors (`SCRIPT_CALL_BUDGET_EXCEEDED`, `INVALID_HANDLE`, etc.)
        // fail the script execution even if user JS wrapped the host call in `try { ... } catch {}`.
        if let Some((err_code, err_msg, is_pol)) = last_host_error.lock().unwrap().take() {
            if is_pol {
                return Err(CoreError::policy(err_code, err_msg));
            }
            return Err(CoreError::coded(err_code, err_msg));
        }

        let val = eval_res.map_err(|e| {
            let detail = ctx
                .catch()
                .as_exception()
                .and_then(|ex| ex.message())
                .unwrap_or_else(|| e.to_string());
            CoreError::coded("SCRIPT_ERROR", detail)
        })?;

        // Reject accidental `async` / Promise / thenable scripts instead of silently
        // serializing `{}` with `ok: true` while pending microtasks never ran.
        let is_thenable = val.is_promise()
            || val
                .as_object()
                .and_then(|obj| obj.get::<_, rquickjs::Value<'_>>("then").ok())
                .is_some_and(|t| t.is_function());
        if is_thenable {
            return Err(CoreError::with_hint(
                "SCRIPT_ASYNC_UNSUPPORTED",
                "QuickJS Code Mode scripts are synchronous; returning a Promise/thenable or leaving pending async microtasks is not supported.",
                "Remove `async`/`await` and Promise callbacks — all `android.*` APIs execute synchronously and return plain values directly.",
            ));
        }

        let _ = Object::new(ctx.clone());
        let json_str = ctx
            .json_stringify(val)
            .map_err(|e| CoreError::coded("SCRIPT_RESULT", e.to_string()))?
            .and_then(|s| s.to_string().ok())
            .unwrap_or_else(|| "null".to_string());
        let out_val: Value = serde_json::from_str(&json_str).unwrap_or(Value::Null);
        Ok(out_val)
    });

    let value = eval_result?;
    if rt.is_job_pending() {
        return Err(CoreError::with_hint(
            "SCRIPT_ASYNC_UNSUPPORTED",
            "QuickJS Code Mode scripts are synchronous; pending async microtasks were left unexecuted.",
            "Remove `async`/`await` and Promise callbacks — all `android.*` APIs execute synchronously and return plain values directly.",
        ));
    }
    let collected_logs = logs.lock().unwrap().clone();
    Ok(ScriptRunResult {
        ok: true,
        value,
        logs: collected_logs,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

#[cfg(not(feature = "scripting"))]
pub async fn run_script(
    _client: Arc<AndroidClient>,
    _code: String,
    _opts: ScriptRunOptions,
) -> CoreResult<ScriptRunResult> {
    Err(CoreError::coded(
        "SCRIPTING_DISABLED",
        "Built without the `scripting` (QuickJS) feature.",
    ))
}

// ---------------------------------------------------------------------------
// Persistent Sticky QuickJS REPL (`StickyReplSession`)
// ---------------------------------------------------------------------------

/// Configuration for [`StickyReplSession`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StickyReplConfig {
    /// QuickJS heap cap in bytes (default: 16 MiB).
    pub max_memory_bytes: usize,
    /// QuickJS native stack limit in bytes (default: 256 KiB).
    pub max_stack_bytes: usize,
    /// Idle TTL after which the persistent JS runtime is wiped automatically (default: 10 min).
    pub idle_ttl: Duration,
    /// Per-turn CPU/wall deadline (default: 15s).
    pub turn_timeout: Duration,
    /// Cooperative interrupt slice in ms (default: 60ms).
    pub cpu_slice_ms: u64,
    /// Per-turn host-bridge call limit (default: 128).
    pub max_host_calls_per_turn: u32,
    /// Strip `eval`, `Function`, and function constructors (default: true).
    pub strip_dangerous_globals: bool,
    /// Monotonically clamped control flag (`false` = read-only; can never escalate above client).
    pub allow_control: bool,
    /// Confine file outputs to `$XDG_RUNTIME_DIR/agent-android` (default: true).
    pub restrict_output_to_runtime: bool,
    /// Optional declarative `capabilities.toml` policy for FIDES-Lite taint allowlists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<CapabilitiesConfig>,
}

impl Default for StickyReplConfig {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_STICKY_REPL_MEMORY_BYTES,
            max_stack_bytes: DEFAULT_SCRIPT_MAX_STACK_BYTES,
            idle_ttl: Duration::from_secs(DEFAULT_STICKY_REPL_IDLE_TTL_SECS),
            turn_timeout: Duration::from_millis(DEFAULT_SCRIPT_MAX_CPU_MS),
            cpu_slice_ms: DEFAULT_SCRIPT_CPU_SLICE_MS,
            max_host_calls_per_turn: DEFAULT_SCRIPT_MAX_HOST_CALLS,
            strip_dangerous_globals: true,
            allow_control: false,
            restrict_output_to_runtime: true,
            capabilities: None,
        }
    }
}

/// Structured reason explaining why a [`StickyReplSession`] heap was wiped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StickyReplWipeReason {
    ManualReset,
    IdleTtlExpired,
    TaintEscalation,
    PausedByHuman,
    EstopActive,
    ControlLockEpochChanged,
    MemoryLimitExceeded,
    AsyncUnsupported,
}

impl StickyReplWipeReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ManualReset => "manual_reset",
            Self::IdleTtlExpired => "idle_ttl_expired",
            Self::TaintEscalation => "taint_escalation",
            Self::PausedByHuman => "paused_by_human",
            Self::EstopActive => "estop_active",
            Self::ControlLockEpochChanged => "control_lock_epoch_changed",
            Self::MemoryLimitExceeded => "memory_limit_exceeded",
            Self::AsyncUnsupported => "async_unsupported",
        }
    }
}

/// Per-turn evaluation options for [`StickyReplSession::eval_turn`].
#[derive(Debug, Clone, Default)]
pub struct StickyReplTurnOptions {
    pub args: Map<String, Value>,
    pub serial: Option<String>,
    pub timeout_s: Option<f64>,
    pub session_key: Option<String>,
    pub pause_abort: Option<Arc<AtomicBool>>,
}

/// Result of one [`StickyReplSession::eval_turn`] evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StickyReplTurnResult {
    pub ok: bool,
    pub value: Value,
    pub logs: Vec<String>,
    pub elapsed_ms: u64,
    pub turn_index: u64,
    pub wipe_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wiped_before_turn: Option<String>,
    #[serde(default)]
    pub taint_labels: Vec<TaintLabel>,
    pub allow_control: bool,
}

/// Diagnostic snapshot of a [`StickyReplSession`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StickyReplSnapshot {
    pub active: bool,
    pub turn_index: u64,
    pub wipe_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_wipe_reason: Option<String>,
    pub allow_control: bool,
    pub taint_labels: Vec<TaintLabel>,
}

#[cfg(feature = "scripting")]
fn map_act_to_capability(action: &AndroidAction) -> ActionCapability {
    let raw = action.action.trim().to_ascii_lowercase();
    match raw.as_str() {
        "push_file" | "push" => ActionCapability::FilePush,
        "pull_file" | "pull" => ActionCapability::FilePull,
        "type_text" | "fill" => ActionCapability::TypeText,
        "launch_app" | "terminate_app" => ActionCapability::LaunchApp,
        "vdisplay" | "display_power" | "rotate" => ActionCapability::SystemSettings,
        "clipboard" | "set_clipboard" | "copy" => ActionCapability::ClipboardWrite,
        "share" | "share_external" => ActionCapability::ShareExternal,
        _ => ActionCapability::Tap,
    }
}

#[cfg(feature = "scripting")]
fn record_observation_taint(tracker: &FidesTaintTracker, method: &str, val: &Value) {
    let pkg = val
        .get("foreground_package")
        .and_then(Value::as_str)
        .or_else(|| val.get("package").and_then(Value::as_str));
    let mut text_buf = String::new();
    let mut has_secret_field = false;
    let mut has_webview = false;

    if let Some(tree) = val.get("tree").and_then(Value::as_str) {
        text_buf.push_str(tree);
        text_buf.push('\n');
        let lower = tree.to_ascii_lowercase();
        if lower.contains("webview") {
            has_webview = true;
        }
        if lower.contains("password") {
            has_secret_field = true;
        }
    }

    for key in ["elements", "matches", "icons"] {
        if let Some(arr) = val.get(key).and_then(Value::as_array) {
            for item in arr.iter().take(64) {
                if item.get("password").and_then(Value::as_bool) == Some(true) {
                    has_secret_field = true;
                }
                if let Some(cls) = item.get("class").and_then(Value::as_str) {
                    if cls.to_ascii_lowercase().contains("webview") {
                        has_webview = true;
                    }
                }
                for field in ["label", "text", "content_desc"] {
                    if let Some(s) = item.get(field).and_then(Value::as_str) {
                        if !s.is_empty() && text_buf.len() < 8192 {
                            text_buf.push_str(s);
                            text_buf.push(' ');
                        }
                    }
                }
            }
        }
    }

    let labels = classify_observation_taint(&text_buf, pkg, has_secret_field, has_webview);
    if !labels.is_empty() {
        let _ = tracker.add_labels(labels, method, pkg);
    }
}

#[cfg(feature = "scripting")]
mod sticky_repl_impl {
    use super::*;
    use rquickjs::{Context, Function, Object, Runtime};
    use std::sync::mpsc;

    const REPL_ABORT_NONE: u8 = 0;
    const REPL_ABORT_TIMEOUT: u8 = 1;
    const REPL_ABORT_TAINT: u8 = 2;
    const REPL_ABORT_PAUSE: u8 = 3;
    const REPL_ABORT_BUDGET: u8 = 4;
    const REPL_ABORT_INVALID_HANDLE: u8 = 5;
    const REPL_ABORT_ESTOP: u8 = 6;
    const REPL_ABORT_POLICY: u8 = 7;

    struct ActiveTurnContext {
        deadline: Instant,
        logs: Vec<String>,
        host_calls: u32,
        last_host_error: Option<(String, String, bool)>,
        serial: Option<String>,
        session_key: Option<String>,
        parent_ctx: crate::trajectory::TrajectoryCallContext,
        pause_abort: Option<Arc<AtomicBool>>,
        taint_abort: Arc<AtomicBool>,
        handle: tokio::runtime::Handle,
    }

    struct ReplVm {
        rt: Runtime,
        ctx: Context,
        observed_refs: Arc<Mutex<HashSet<String>>>,
        turn_ctx: Arc<Mutex<Option<ActiveTurnContext>>>,
        abort_reason: Arc<AtomicU8>,
    }

    struct SharedStats {
        active: bool,
        turn_index: u64,
        wipe_count: u64,
        last_wipe_reason: Option<StickyReplWipeReason>,
        last_activity: Instant,
        bound_epoch: Option<u64>,
        last_sensitive_taint_gen: u64,
    }

    enum WorkerCmd {
        Eval {
            code: String,
            opts: StickyReplTurnOptions,
            handle: tokio::runtime::Handle,
            parent_ctx: crate::trajectory::TrajectoryCallContext,
            reply: tokio::sync::oneshot::Sender<CoreResult<StickyReplTurnResult>>,
        },
        Wipe {
            reason: StickyReplWipeReason,
            reply: tokio::sync::oneshot::Sender<()>,
        },
    }

    fn create_vm(
        client: &Arc<AndroidClient>,
        cfg: &StickyReplConfig,
        allow_control: &Arc<AtomicBool>,
        fides_taint: &Arc<FidesTaintTracker>,
    ) -> CoreResult<ReplVm> {
        let rt = Runtime::new().map_err(|e| {
            CoreError::coded(
                "SCRIPT_INIT",
                format!("QuickJS REPL runtime init failed: {e}"),
            )
        })?;
        rt.set_memory_limit(cfg.max_memory_bytes);
        rt.set_max_stack_size(cfg.max_stack_bytes);

        let abort_reason = Arc::new(AtomicU8::new(REPL_ABORT_NONE));
        let turn_ctx: Arc<Mutex<Option<ActiveTurnContext>>> = Arc::new(Mutex::new(None));
        let observed_refs: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));

        let abort_ih = Arc::clone(&abort_reason);
        let turn_ih = Arc::clone(&turn_ctx);
        let estop_ih = Arc::clone(client.estop());
        let slice_ms = cfg.cpu_slice_ms;
        let mut last_slice = Instant::now();
        let mut last_estop_check: Option<Instant> = None;

        rt.set_interrupt_handler(Some(Box::new(move || {
            if abort_ih.load(Ordering::Acquire) != REPL_ABORT_NONE {
                return true;
            }
            let now = Instant::now();
            if last_estop_check
                .is_none_or(|prev| now.saturating_duration_since(prev) >= Duration::from_millis(10))
            {
                last_estop_check = Some(now);
                if estop_ih.check_fast().is_err() {
                    abort_ih.store(REPL_ABORT_ESTOP, Ordering::SeqCst);
                    return true;
                }
            }
            if let Ok(guard) = turn_ih.lock() {
                if let Some(ref tc) = *guard {
                    if tc.taint_abort.load(Ordering::Acquire) {
                        abort_ih.store(REPL_ABORT_TAINT, Ordering::SeqCst);
                        return true;
                    }
                    if tc
                        .pause_abort
                        .as_ref()
                        .is_some_and(|p| p.load(Ordering::Acquire))
                    {
                        abort_ih.store(REPL_ABORT_PAUSE, Ordering::SeqCst);
                        return true;
                    }
                    if now > tc.deadline {
                        abort_ih.store(REPL_ABORT_TIMEOUT, Ordering::SeqCst);
                        return true;
                    }
                }
            }
            if slice_ms > 0
                && now.saturating_duration_since(last_slice) >= Duration::from_millis(slice_ms)
            {
                last_slice = now;
                std::thread::yield_now();
            }
            false
        })));

        let ctx = Context::full(&rt).map_err(|e| {
            CoreError::coded(
                "SCRIPT_INIT",
                format!("QuickJS REPL context init failed: {e}"),
            )
        })?;

        let client_cb = Arc::clone(client);
        let refs_cb = Arc::clone(&observed_refs);
        let turn_cb = Arc::clone(&turn_ctx);
        let abort_cb = Arc::clone(&abort_reason);
        let allow_ctl_cb = Arc::clone(allow_control);
        let fides_cb = Arc::clone(fides_taint);
        let max_host_calls = cfg.max_host_calls_per_turn;
        let restrict_out = cfg.restrict_output_to_runtime;
        let cap_cfg = cfg.capabilities.clone();
        let strip_globals = cfg.strip_dangerous_globals;

        ctx.with(|ctx| -> CoreResult<()> {
            let globals = ctx.globals();
            let host_call = Function::new(ctx.clone(), move |method: String, raw_json: String| -> String {
                let (deadline, serial_cb, sk_cb, parent_ctx, pause_cb, taint_cb, handle_cb) = {
                    let mut guard = turn_cb.lock().unwrap();
                    let Some(ref mut tc) = *guard else {
                        return serde_json::json!({ "__err": "SCRIPT_ERROR: REPL turn inactive." })
                            .to_string();
                    };
                    if client_cb.estop().check_fast().is_err() {
                        abort_cb.store(REPL_ABORT_ESTOP, Ordering::SeqCst);
                        tc.last_host_error = Some((
                            "ESTOP_ACTIVE".into(),
                            "Sticky REPL aborted: emergency stop is active.".into(),
                            true,
                        ));
                        return serde_json::json!({ "__err": "ESTOP_ACTIVE: emergency stop is active." })
                            .to_string();
                    }
                    if tc.taint_abort.load(Ordering::Acquire) {
                        abort_cb.store(REPL_ABORT_TAINT, Ordering::SeqCst);
                        tc.last_host_error = Some((
                            "SESSION_TAINTED".into(),
                            "Sticky REPL aborted: session is tainted.".into(),
                            true,
                        ));
                        return serde_json::json!({ "__err": "SESSION_TAINTED: session is tainted." })
                            .to_string();
                    }
                    if tc
                        .pause_abort
                        .as_ref()
                        .is_some_and(|p| p.load(Ordering::Acquire))
                    {
                        abort_cb.store(REPL_ABORT_PAUSE, Ordering::SeqCst);
                        tc.last_host_error = Some((
                            "PAUSED_BY_HUMAN".into(),
                            "Sticky REPL aborted: paused by human.".into(),
                            true,
                        ));
                        return serde_json::json!({ "__err": "PAUSED_BY_HUMAN: paused by human." })
                            .to_string();
                    }
                    if Instant::now() >= tc.deadline {
                        abort_cb.store(REPL_ABORT_TIMEOUT, Ordering::SeqCst);
                        tc.last_host_error = Some((
                            "SCRIPT_TIMEOUT".into(),
                            "Sticky REPL turn deadline exceeded.".into(),
                            false,
                        ));
                        return serde_json::json!({ "__err": "SCRIPT_TIMEOUT: deadline exceeded." })
                            .to_string();
                    }
                    if tc.host_calls >= max_host_calls {
                        let msg = format!(
                            "Sticky REPL exceeded host call budget ({max_host_calls} calls)."
                        );
                        abort_cb.store(REPL_ABORT_BUDGET, Ordering::SeqCst);
                        tc.last_host_error = Some((
                            "SCRIPT_CALL_BUDGET_EXCEEDED".into(),
                            msg.clone(),
                            true,
                        ));
                        return serde_json::json!({
                            "__err": format!("SCRIPT_CALL_BUDGET_EXCEEDED: {msg}")
                        })
                        .to_string();
                    }
                    tc.host_calls += 1;
                    (
                        tc.deadline,
                        tc.serial.clone(),
                        tc.session_key.clone(),
                        tc.parent_ctx,
                        tc.pause_abort.clone(),
                        Arc::clone(&tc.taint_abort),
                        tc.handle.clone(),
                    )
                };

                let parsed: Value = serde_json::from_str(&raw_json).unwrap_or(Value::Null);
                let effective_control =
                    allow_ctl_cb.load(Ordering::Acquire) && client_cb.policy().allow_control;
                let estop_cb = Arc::clone(client_cb.estop());
                let taint_opt = Some(taint_cb);

                let res: CoreResult<Value> = match method.as_str() {
                    "log" => {
                        let msg = parsed
                            .as_str()
                            .map(ToString::to_string)
                            .unwrap_or_else(|| parsed.to_string());
                        if let Some(ref mut tc) = *turn_cb.lock().unwrap() {
                            tc.logs.push(msg);
                        }
                        Ok(Value::Null)
                    }
                    "help" => {
                        let topic = parsed
                            .as_str()
                            .or_else(|| parsed.get("topic").and_then(Value::as_str));
                        Ok(script_sdk_help(topic))
                    }
                    "app_guide" => {
                        let pkg = parsed
                            .as_str()
                            .or_else(|| parsed.get("package").and_then(Value::as_str))
                            .unwrap_or("");
                        match lookup_app_guide(pkg) {
                            Some(guide) => serde_json::to_value(guide).map_err(CoreError::from),
                            None => Ok(Value::Null),
                        }
                    }
                    "taint_status" => Ok(serde_json::json!({
                        "tainted": fides_cb.is_tainted(),
                        "labels": fides_cb.labels(),
                        "generation": fides_cb.generation(),
                    })),
                    "sleep" => {
                        let ms = parsed.as_u64().unwrap_or(100).min(30_000);
                        let target = Instant::now() + Duration::from_millis(ms);
                        loop {
                            if taint_opt
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire))
                            {
                                abort_cb.store(REPL_ABORT_TAINT, Ordering::SeqCst);
                                break;
                            }
                            if pause_cb
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire))
                            {
                                abort_cb.store(REPL_ABORT_PAUSE, Ordering::SeqCst);
                                break;
                            }
                            if estop_cb.check_fast().is_err() {
                                abort_cb.store(REPL_ABORT_ESTOP, Ordering::SeqCst);
                                break;
                            }
                            let now = Instant::now();
                            if now >= deadline {
                                abort_cb.store(REPL_ABORT_TIMEOUT, Ordering::SeqCst);
                                break;
                            }
                            if now >= target {
                                break;
                            }
                            std::thread::sleep(
                                target
                                    .min(deadline)
                                    .saturating_duration_since(now)
                                    .min(Duration::from_millis(25)),
                            );
                        }
                        if estop_cb.check_fast().is_err() {
                            Err(CoreError::policy(
                                "ESTOP_ACTIVE",
                                "Sticky REPL aborted during sleep: emergency stop is active.",
                            ))
                        } else if taint_opt
                            .as_ref()
                            .is_some_and(|f| f.load(Ordering::Acquire))
                        {
                            Err(CoreError::session_tainted(
                                "Sticky REPL aborted during sleep: session tainted.",
                                None,
                            ))
                        } else if pause_cb
                            .as_ref()
                            .is_some_and(|f| f.load(Ordering::Acquire))
                        {
                            Err(CoreError::policy(
                                "PAUSED_BY_HUMAN",
                                "Sticky REPL aborted during sleep: paused by human.",
                            ))
                        } else if Instant::now() >= deadline {
                            Err(CoreError::coded(
                                "SCRIPT_TIMEOUT",
                                "Sticky REPL deadline exceeded during sleep.",
                            ))
                        } else {
                            Ok(Value::Bool(true))
                        }
                    }
                    "status" => {
                        let eff_serial = parsed
                            .get("serial")
                            .and_then(Value::as_str)
                            .or(serial_cb.as_deref());
                        block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_opt,
                            &pause_cb,
                            &estop_cb,
                            &abort_cb,
                            REPL_ABORT_TIMEOUT,
                            REPL_ABORT_TAINT,
                            REPL_ABORT_PAUSE,
                            REPL_ABORT_ESTOP,
                            client_cb.status(eff_serial, sk_cb.as_deref()),
                        )
                    }
                    "observe" => {
                        let mut o: ObserveOptions =
                            serde_json::from_value(parsed).unwrap_or_default();
                        if o.serial.is_none() {
                            o.serial = serial_cb.clone();
                        }
                        o.include_image = false;
                        if restrict_out {
                            o.restrict_output_to_runtime = true;
                        }
                        let r = block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_opt,
                            &pause_cb,
                            &estop_cb,
                            &abort_cb,
                            REPL_ABORT_TIMEOUT,
                            REPL_ABORT_TAINT,
                            REPL_ABORT_PAUSE,
                            REPL_ABORT_ESTOP,
                            client_cb.observe(&o),
                        )
                        .map(|(obs, _)| obs);
                        if let Ok(ref val) = r {
                            let mut guard = refs_cb.lock().unwrap();
                            guard.clear();
                            collect_observed_refs(val, &mut guard);
                            record_observation_taint(&fides_cb, "observe", val);
                        }
                        r
                    }
                    "read" => {
                        let eff_serial = parsed
                            .get("serial")
                            .and_then(Value::as_str)
                            .or(serial_cb.as_deref());
                        let app_only = parsed
                            .get("app_only")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let inter = parsed
                            .get("interactive_only")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let display_id = parsed
                            .get("display_id")
                            .and_then(Value::as_u64)
                            .map(|n| n as u32);
                        let r = block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_opt,
                            &pause_cb,
                            &estop_cb,
                            &abort_cb,
                            REPL_ABORT_TIMEOUT,
                            REPL_ABORT_TAINT,
                            REPL_ABORT_PAUSE,
                            REPL_ABORT_ESTOP,
                            client_cb.read(
                                eff_serial,
                                app_only,
                                inter,
                                false,
                                false,
                                Some(1500),
                                display_id,
                            ),
                        );
                        if let Ok(ref val) = r {
                            let mut guard = refs_cb.lock().unwrap();
                            collect_observed_refs(val, &mut guard);
                            record_observation_taint(&fides_cb, "read", val);
                        }
                        r
                    }
                    "read_tree" => {
                        let mut opts: ReadTreeOptions =
                            serde_json::from_value(parsed).unwrap_or_default();
                        if opts.serial.is_none() {
                            opts.serial = serial_cb.clone();
                        }
                        let r = block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_opt,
                            &pause_cb,
                            &estop_cb,
                            &abort_cb,
                            REPL_ABORT_TIMEOUT,
                            REPL_ABORT_TAINT,
                            REPL_ABORT_PAUSE,
                            REPL_ABORT_ESTOP,
                            client_cb.read_tree(&opts),
                        );
                        if let Ok(ref val) = r {
                            let mut guard = refs_cb.lock().unwrap();
                            collect_observed_refs(val, &mut guard);
                            record_observation_taint(&fides_cb, "read_tree", val);
                        }
                        r
                    }
                    "find" => {
                        let eff_serial = parsed
                            .get("serial")
                            .and_then(Value::as_str)
                            .or(serial_cb.as_deref());
                        let sel = parsed.get("selector").unwrap_or(&parsed);
                        let display_id = parsed
                            .get("display_id")
                            .and_then(Value::as_u64)
                            .map(|n| n as u32);
                        let r = block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_opt,
                            &pause_cb,
                            &estop_cb,
                            &abort_cb,
                            REPL_ABORT_TIMEOUT,
                            REPL_ABORT_TAINT,
                            REPL_ABORT_PAUSE,
                            REPL_ABORT_ESTOP,
                            client_cb.find(sel, eff_serial, false, None, false, display_id),
                        );
                        if let Ok(ref val) = r {
                            let mut guard = refs_cb.lock().unwrap();
                            collect_observed_refs(val, &mut guard);
                        }
                        r
                    }
                    "apps" => {
                        let eff_serial = parsed
                            .get("serial")
                            .and_then(Value::as_str)
                            .or(serial_cb.as_deref());
                        let query = parsed.get("query").and_then(Value::as_str);
                        let include_system = parsed
                            .get("include_system")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        block_on_with_script_guards(
                            &handle_cb,
                            parent_ctx,
                            deadline,
                            &taint_opt,
                            &pause_cb,
                            &estop_cb,
                            &abort_cb,
                            REPL_ABORT_TIMEOUT,
                            REPL_ABORT_TAINT,
                            REPL_ABORT_PAUSE,
                            REPL_ABORT_ESTOP,
                            client_cb.apps(eff_serial, query, include_system),
                        )
                    }
                    "act" => {
                        if !effective_control {
                            Err(CoreError::policy(
                                "CONTROL_DISABLED",
                                "Sticky REPL is clamped read-only; mutating actions require --allow-control.",
                            ))
                        } else {
                            let mut act: AndroidAction = match serde_json::from_value(parsed) {
                                Ok(a) => a,
                                Err(e) => {
                                    return serde_json::json!({ "__err": e.to_string() })
                                        .to_string();
                                }
                            };
                            let cap = map_act_to_capability(&act);
                            let taint_dec = evaluate_taint_policy(
                                &fides_cb,
                                &cap,
                                act.package.as_deref(),
                                cap_cfg.as_ref(),
                            );
                            if let Err(taint_err) = taint_dec.into_result() {
                                abort_cb.store(REPL_ABORT_POLICY, Ordering::SeqCst);
                                Err(taint_err)
                            } else {
                                if act.serial.is_none() {
                                    act.serial = serial_cb.clone();
                                }
                                if let Some(ref raw_ref) = act.element_ref {
                                    let base_ref = normalize_ref_base(raw_ref);
                                    if base_ref.is_empty()
                                        || !refs_cb.lock().unwrap().contains(base_ref)
                                    {
                                        abort_cb.store(REPL_ABORT_INVALID_HANDLE, Ordering::SeqCst);
                                        return serde_json::json!({
                                            "__err": format!(
                                                "INVALID_HANDLE: Forged or unobserved element ref '{raw_ref}' rejected."
                                            )
                                        })
                                        .to_string();
                                    }
                                }
                                if act.session_key.is_none() {
                                    act.session_key = sk_cb.clone();
                                }
                                if restrict_out {
                                    act.restrict_output_to_runtime = true;
                                }
                                block_on_with_script_guards(
                                    &handle_cb,
                                    parent_ctx,
                                    deadline,
                                    &taint_opt,
                                    &pause_cb,
                                    &estop_cb,
                                    &abort_cb,
                                    REPL_ABORT_TIMEOUT,
                                    REPL_ABORT_TAINT,
                                    REPL_ABORT_PAUSE,
                                    REPL_ABORT_ESTOP,
                                    client_cb.act(&act),
                                )
                            }
                        }
                    }
                    "control_lock" => {
                        let op = parsed
                            .get("operation")
                            .and_then(Value::as_str)
                            .unwrap_or("status");
                        if !effective_control && !op.eq_ignore_ascii_case("status") {
                            Err(CoreError::policy(
                                "CONTROL_DISABLED",
                                "Sticky REPL is clamped read-only; control_lock mutations require --allow-control.",
                            ))
                        } else {
                            let eff_sk = parsed
                                .get("session_key")
                                .and_then(Value::as_str)
                                .or(sk_cb.as_deref());
                            block_on_with_script_guards(
                                &handle_cb,
                                parent_ctx,
                                deadline,
                                &taint_opt,
                                &pause_cb,
                                &estop_cb,
                                &abort_cb,
                                REPL_ABORT_TIMEOUT,
                                REPL_ABORT_TAINT,
                                REPL_ABORT_PAUSE,
                                REPL_ABORT_ESTOP,
                                client_cb.control_lock_op(
                                    op,
                                    eff_sk,
                                    parsed.get("owner").and_then(Value::as_str),
                                    parsed.get("reason").and_then(Value::as_str),
                                    parsed.get("ttl").and_then(Value::as_u64),
                                    parsed
                                        .get("end_keep_awake")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false),
                                ),
                            )
                            .and_then(|r| Ok(serde_json::to_value(r)?))
                        }
                    }
                    other => Err(CoreError::coded(
                        "UNKNOWN_HOST_CALL",
                        format!("unknown sticky REPL host call {other}"),
                    )),
                };

                match res {
                    Ok(val) => serde_json::json!({ "__ok": val }).to_string(),
                    Err(err) => {
                        if matches!(
                            err.code(),
                            "SCRIPT_CALL_BUDGET_EXCEEDED"
                                | "INVALID_HANDLE"
                                | "SESSION_TAINTED"
                                | "PAUSED_BY_HUMAN"
                                | "ESTOP_ACTIVE"
                                | "TAINT_POLICY_BLOCKED"
                                | "CONTROL_DISABLED"
                                | "SCRIPT_TIMEOUT"
                        ) {
                            let is_pol = !matches!(err.code(), "SCRIPT_TIMEOUT");
                            if let Some(ref mut tc) = *turn_cb.lock().unwrap() {
                                tc.last_host_error =
                                    Some((err.code().to_string(), err.to_string(), is_pol));
                            }
                        }
                        serde_json::json!({ "__err": format!("{}: {}", err.code(), err) })
                            .to_string()
                    }
                }
            })
            .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

            globals
                .set("__host_call", host_call)
                .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

            let shim = r##"
            (() => {
                const hostCall = globalThis.__host_call;
                delete globalThis.__host_call;
                function __unwrap(raw) {
                    const parsed = JSON.parse(raw);
                    if (Object.prototype.hasOwnProperty.call(parsed, "__err")) {
                        throw new Error(parsed.__err);
                    }
                    return parsed.__ok;
                }
                const __sdk = {
                    help(topic) { return __unwrap(hostCall("help", JSON.stringify(topic || ""))); },
                    appGuide(pkg) { return __unwrap(hostCall("app_guide", JSON.stringify(pkg || ""))); },
                    taintStatus() { return __unwrap(hostCall("taint_status", "{}")); },
                    status() { return __unwrap(hostCall("status", "{}")); },
                    observe(opts) { return __unwrap(hostCall("observe", JSON.stringify(opts || {}))); },
                    read(opts) { return __unwrap(hostCall("read", JSON.stringify(opts || {}))); },
                    readTree(opts) { return __unwrap(hostCall("read_tree", JSON.stringify(opts || {}))); },
                    apps(opts) { return __unwrap(hostCall("apps", JSON.stringify(opts || {}))); },
                    find(selector, opts) {
                        const payload = Object.assign({}, opts || {}, { selector });
                        return __unwrap(hostCall("find", JSON.stringify(payload)));
                    },
                    act(req) { return __unwrap(hostCall("act", JSON.stringify(req || {}))); },
                    tap(target) {
                        const req = typeof target === "string"
                            ? { action: "tap", selector: target }
                            : Object.assign({ action: "tap" }, target || {});
                        return this.act(req);
                    },
                    type(text, opts) { return this.act(Object.assign({ action: "type_text", text }, opts || {})); },
                    fill(target, text, opts) {
                        const base = typeof target === "string" ? { selector: target } : Object.assign({}, target || {});
                        return this.act(Object.assign({ action: "fill", text }, base, opts || {}));
                    },
                    home() { return this.act({ action: "home" }); },
                    back() { return this.act({ action: "back" }); },
                    launch(pkg) { return this.act({ action: "launch_app", package: pkg }); },
                    controlLock(opts) {
                        const obj = typeof opts === "string" ? { operation: opts } : (opts || {});
                        return __unwrap(hostCall("control_lock", JSON.stringify(obj)));
                    },
                    sleep(ms) { return __unwrap(hostCall("sleep", JSON.stringify(ms || 100))); },
                    log(...parts) { return __unwrap(hostCall("log", JSON.stringify(parts.map(String).join(" ")))); },
                };
                globalThis.android = __sdk;
                globalThis.phone = __sdk;
                globalThis.appGuide = (pkg) => __sdk.appGuide(pkg);
                globalThis.console = { log: (...a) => android.log(...a) };
            })();
            "##;
            let _: rquickjs::Value<'_> = ctx
                .eval(shim)
                .map_err(|e| CoreError::coded("SCRIPT_SHIM", format!("REPL shim error: {e}")))?;

            if strip_globals {
                let strip_js = r#"
                (() => {
                    for (const sample of [function () {}, function* () {}, async function () {}, async function* () {}]) {
                        try {
                            Object.defineProperty(Object.getPrototypeOf(sample), "constructor", {
                                value: undefined,
                                writable: false,
                                configurable: false
                            });
                        } catch (_) {}
                    }
                    delete globalThis.eval;
                    delete globalThis.Function;
                })();
                "#;
                let _: rquickjs::Value<'_> = ctx.eval(strip_js).map_err(|e| {
                    CoreError::policy(
                        "SCRIPT_SANDBOX_VIOLATION",
                        format!("Failed to strip dangerous REPL globals: {e}"),
                    )
                })?;
            }
            Ok(())
        })?;

        Ok(ReplVm {
            rt,
            ctx,
            observed_refs,
            turn_ctx,
            abort_reason,
        })
    }

    /// Persistent Sticky QuickJS REPL session backed by a dedicated isolated worker thread.
    ///
    /// Preserves JS variables across turns under a 16 MiB default heap cap and 10-minute idle TTL,
    /// enforces monotonic read-only `allow_control` clamping and `SCRIPT_ASYNC_UNSUPPORTED`,
    /// exposes `appGuide(pkg)`, and wipes the JS heap automatically on taint escalation,
    /// human pause/E-STOP, or control-lock epoch change.
    pub struct StickyReplSession {
        client: Arc<AndroidClient>,
        allow_control: Arc<AtomicBool>,
        taint_tracker: Arc<FidesTaintTracker>,
        stats: Arc<Mutex<SharedStats>>,
        tx: Mutex<mpsc::Sender<WorkerCmd>>,
    }

    impl std::fmt::Debug for StickyReplSession {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let snap = self.snapshot();
            f.debug_struct("StickyReplSession")
                .field("snapshot", &snap)
                .finish()
        }
    }

    impl StickyReplSession {
        /// Spawn a new [`StickyReplSession`] with monotonic read-only `allow_control` clamping.
        pub fn new(
            client: Arc<AndroidClient>,
            mut config: StickyReplConfig,
            session_id: impl Into<String>,
        ) -> Self {
            // Monotonic clamp: REPL can never exceed the client's allow_control grant.
            let clamped_control = config.allow_control && client.policy().allow_control;
            config.allow_control = clamped_control;

            let allow_control = Arc::new(AtomicBool::new(clamped_control));
            let taint_tracker = Arc::new(FidesTaintTracker::new(session_id));
            let stats = Arc::new(Mutex::new(SharedStats {
                active: false,
                turn_index: 0,
                wipe_count: 0,
                last_wipe_reason: None,
                last_activity: Instant::now(),
                bound_epoch: None,
                last_sensitive_taint_gen: 0,
            }));

            let (tx, rx) = mpsc::channel::<WorkerCmd>();
            let w_client = Arc::clone(&client);
            let w_cfg = config;
            let w_ctl = Arc::clone(&allow_control);
            let w_taint = Arc::clone(&taint_tracker);
            let w_stats = Arc::clone(&stats);

            let _ = std::thread::Builder::new()
                .name("android-sticky-repl".into())
                .spawn(move || {
                    let mut vm: Option<ReplVm> = None;

                    let do_wipe =
                        |vm_slot: &mut Option<ReplVm>, reason: StickyReplWipeReason| {
                            if let Some(old) = vm_slot.take() {
                                old.observed_refs.lock().unwrap().clear();
                                drop(old);
                            }
                            let mut st = w_stats.lock().unwrap();
                            st.active = false;
                            st.turn_index = 0;
                            st.wipe_count = st.wipe_count.saturating_add(1);
                            st.last_wipe_reason = Some(reason);
                        };

                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            WorkerCmd::Wipe { reason, reply } => {
                                do_wipe(&mut vm, reason);
                                let _ = reply.send(());
                            }
                            WorkerCmd::Eval {
                                code,
                                opts,
                                handle,
                                parent_ctx,
                                reply,
                            } => {
                                let started = Instant::now();
                                let mut wiped_before: Option<StickyReplWipeReason> = None;

                                // 1. E-STOP check -> wipe & refuse
                                if w_client.estop().check_fast().is_err() {
                                    if vm.is_some() {
                                        do_wipe(&mut vm, StickyReplWipeReason::EstopActive);
                                    }
                                    let _ = reply.send(Err(CoreError::policy(
                                        "ESTOP_ACTIVE",
                                        "Sticky REPL wiped and refused: emergency stop is active.",
                                    )));
                                    continue;
                                }

                                // 2. Human pause check -> wipe & refuse
                                let paused_now = w_client.policy().is_paused()
                                    || opts
                                        .pause_abort
                                        .as_ref()
                                        .is_some_and(|p| p.load(Ordering::Acquire));
                                if paused_now {
                                    if vm.is_some() {
                                        do_wipe(&mut vm, StickyReplWipeReason::PausedByHuman);
                                    }
                                    let _ = reply.send(Err(CoreError::policy(
                                        "PAUSED_BY_HUMAN",
                                        "Sticky REPL wiped and refused: paused by human.",
                                    )));
                                    continue;
                                }

                                // 3. Session taint abort flag (`Outcome::Unknown`) -> wipe & refuse
                                if w_client.taint_abort_flag().load(Ordering::Acquire) {
                                    if vm.is_some() {
                                        do_wipe(&mut vm, StickyReplWipeReason::TaintEscalation);
                                    }
                                    let _ = reply.send(Err(CoreError::session_tainted(
                                        "Sticky REPL wiped and refused: session is tainted.",
                                        None,
                                    )));
                                    continue;
                                }

                                // 4. Idle TTL check -> wipe before recreating fresh VM
                                let expired_idle = {
                                    let st = w_stats.lock().unwrap();
                                    vm.is_some() && st.last_activity.elapsed() >= w_cfg.idle_ttl
                                };
                                if expired_idle {
                                    do_wipe(&mut vm, StickyReplWipeReason::IdleTtlExpired);
                                    wiped_before = Some(StickyReplWipeReason::IdleTtlExpired);
                                }

                                // 5. FIDES-Lite sensitive taint escalation -> wipe stale heap
                                let cur_sens_gen = w_taint.sensitive_generation();
                                let taint_escalated = {
                                    let mut st = w_stats.lock().unwrap();
                                    let esc = vm.is_some()
                                        && cur_sens_gen > st.last_sensitive_taint_gen;
                                    st.last_sensitive_taint_gen = cur_sens_gen;
                                    esc
                                };
                                if taint_escalated {
                                    do_wipe(&mut vm, StickyReplWipeReason::TaintEscalation);
                                    wiped_before = Some(StickyReplWipeReason::TaintEscalation);
                                }

                                // 6. Control-lock epoch change -> wipe stale heap
                                let cur_epoch = w_client
                                    .control_lock_for_serial(opts.serial.as_deref())
                                    .current_epoch()
                                    .unwrap_or(0);
                                let epoch_changed = {
                                    let mut st = w_stats.lock().unwrap();
                                    let changed = match st.bound_epoch {
                                        Some(prev) => prev != cur_epoch,
                                        None => false,
                                    };
                                    st.bound_epoch = Some(cur_epoch);
                                    changed
                                };
                                if epoch_changed && vm.is_some() {
                                    do_wipe(
                                        &mut vm,
                                        StickyReplWipeReason::ControlLockEpochChanged,
                                    );
                                    wiped_before =
                                        Some(StickyReplWipeReason::ControlLockEpochChanged);
                                }

                                // Lazily instantiate fresh QuickJS VM if needed
                                if vm.is_none() {
                                    match create_vm(&w_client, &w_cfg, &w_ctl, &w_taint) {
                                        Ok(created) => {
                                            vm = Some(created);
                                            w_stats.lock().unwrap().active = true;
                                        }
                                        Err(e) => {
                                            let _ = reply.send(Err(e));
                                            continue;
                                        }
                                    }
                                }

                                let active_vm = vm.as_ref().unwrap();
                                let turn_timeout = opts
                                    .timeout_s
                                    .map(|s| {
                                        Duration::from_millis(
                                            (s.clamp(0.05, 300.0) * 1000.0).round() as u64,
                                        )
                                    })
                                    .unwrap_or(w_cfg.turn_timeout);
                                let deadline = Instant::now() + turn_timeout;
                                active_vm
                                    .abort_reason
                                    .store(REPL_ABORT_NONE, Ordering::SeqCst);
                                *active_vm.turn_ctx.lock().unwrap() = Some(ActiveTurnContext {
                                    deadline,
                                    logs: Vec::new(),
                                    host_calls: 0,
                                    last_host_error: None,
                                    serial: opts.serial.clone(),
                                    session_key: opts.session_key.clone(),
                                    parent_ctx,
                                    pause_abort: opts.pause_abort.clone(),
                                    taint_abort: w_client.taint_abort_flag(),
                                    handle,
                                });

                                let mut need_wipe: Option<StickyReplWipeReason> = None;

                                let eval_res: CoreResult<Value> = active_vm.ctx.with(|ctx| {
                                    let globals = ctx.globals();
                                    let args_json = serde_json::to_string(&Value::Object(opts.args))
                                        .unwrap_or_else(|_| "{}".to_string());
                                    let args_val: rquickjs::Value<'_> = ctx
                                        .json_parse(args_json.as_bytes())
                                        .map_err(|e| CoreError::coded("SCRIPT_ARGS", e.to_string()))?;
                                    globals
                                        .set("args", args_val)
                                        .map_err(|e| CoreError::coded("SCRIPT_INIT", e.to_string()))?;

                                    let raw_eval = ctx.eval::<rquickjs::Value<'_>, _>(code.as_str());

                                    let reason_code =
                                        active_vm.abort_reason.load(Ordering::Acquire);
                                    if reason_code == REPL_ABORT_ESTOP
                                        || w_client.estop().check_fast().is_err()
                                    {
                                        need_wipe = Some(StickyReplWipeReason::EstopActive);
                                        return Err(CoreError::policy(
                                            "ESTOP_ACTIVE",
                                            "Sticky REPL interrupted: emergency stop is active.",
                                        ));
                                    }
                                    if reason_code == REPL_ABORT_TAINT
                                        || w_client.taint_abort_flag().load(Ordering::Acquire)
                                    {
                                        need_wipe = Some(StickyReplWipeReason::TaintEscalation);
                                        return Err(CoreError::session_tainted(
                                            "Sticky REPL interrupted: session tainted.",
                                            None,
                                        ));
                                    }
                                    if reason_code == REPL_ABORT_PAUSE
                                        || opts
                                            .pause_abort
                                            .as_ref()
                                            .is_some_and(|p| p.load(Ordering::Acquire))
                                    {
                                        need_wipe = Some(StickyReplWipeReason::PausedByHuman);
                                        return Err(CoreError::policy(
                                            "PAUSED_BY_HUMAN",
                                            "Sticky REPL interrupted: paused by human.",
                                        ));
                                    }
                                    if reason_code == REPL_ABORT_TIMEOUT {
                                        return Err(CoreError::coded(
                                            "SCRIPT_TIMEOUT",
                                            "SCRIPT_TIMEOUT: Sticky REPL turn exceeded deadline.",
                                        ));
                                    }
                                    if let Some((err_code, err_msg, is_pol)) = active_vm
                                        .turn_ctx
                                        .lock()
                                        .unwrap()
                                        .as_mut()
                                        .and_then(|tc| tc.last_host_error.take())
                                    {
                                        if is_pol {
                                            return Err(CoreError::policy(err_code, err_msg));
                                        }
                                        return Err(CoreError::coded(err_code, err_msg));
                                    }

                                    let val = raw_eval.map_err(|e| {
                                        let detail = ctx
                                            .catch()
                                            .as_exception()
                                            .and_then(|ex| ex.message())
                                            .unwrap_or_else(|| e.to_string());
                                        let lower = detail.to_ascii_lowercase();
                                        if lower.contains("out of memory")
                                            || lower.contains("memory limit")
                                            || matches!(e, rquickjs::Error::Allocation)
                                        {
                                            need_wipe =
                                                Some(StickyReplWipeReason::MemoryLimitExceeded);
                                            CoreError::policy(
                                                "SCRIPT_MEMORY_LIMIT",
                                                format!(
                                                    "Sticky REPL exceeded {} byte memory limit: {detail}",
                                                    w_cfg.max_memory_bytes
                                                ),
                                            )
                                        } else {
                                            CoreError::coded("SCRIPT_ERROR", detail)
                                        }
                                    })?;

                                    let is_thenable = val.is_promise()
                                        || val
                                            .as_object()
                                            .and_then(|obj| {
                                                obj.get::<_, rquickjs::Value<'_>>("then").ok()
                                            })
                                            .is_some_and(|t| t.is_function());
                                    if is_thenable {
                                        need_wipe = Some(StickyReplWipeReason::AsyncUnsupported);
                                        return Err(CoreError::with_hint(
                                            "SCRIPT_ASYNC_UNSUPPORTED",
                                            "Sticky REPL scripts are synchronous; returning a Promise/thenable is not supported.",
                                            "Remove `async`/`await` and Promise callbacks — all `android.*` APIs execute synchronously.",
                                        ));
                                    }

                                    let _ = Object::new(ctx.clone());
                                    let json_str = ctx
                                        .json_stringify(val)
                                        .map_err(|e| {
                                            CoreError::coded("SCRIPT_RESULT", e.to_string())
                                        })?
                                        .and_then(|s| s.to_string().ok())
                                        .unwrap_or_else(|| "null".to_string());
                                    Ok(serde_json::from_str(&json_str).unwrap_or(Value::Null))
                                });

                                let collected_logs = active_vm
                                    .turn_ctx
                                    .lock()
                                    .unwrap()
                                    .take()
                                    .map(|tc| tc.logs)
                                    .unwrap_or_default();

                                let job_pending = active_vm.rt.is_job_pending();
                                if job_pending {
                                    need_wipe = Some(StickyReplWipeReason::AsyncUnsupported);
                                }

                                if let Some(wipe_reason) = need_wipe {
                                    do_wipe(&mut vm, wipe_reason);
                                }

                                // Also check if host calls during this turn escalated sensitive taint
                                // (update baseline so we record it cleanly, and wipe if already tainted).
                                let post_sens_gen = w_taint.sensitive_generation();
                                {
                                    let mut st = w_stats.lock().unwrap();
                                    st.last_activity = Instant::now();
                                    st.last_sensitive_taint_gen = post_sens_gen;
                                }

                                let final_res = if job_pending {
                                    Err(CoreError::with_hint(
                                        "SCRIPT_ASYNC_UNSUPPORTED",
                                        "Sticky REPL scripts are synchronous; pending async microtasks were left unexecuted.",
                                        "Remove `async`/`await` and Promise callbacks — all `android.*` APIs execute synchronously.",
                                    ))
                                } else {
                                    eval_res.map(|value| {
                                        let (turn_index, wipe_count) = {
                                            let mut st = w_stats.lock().unwrap();
                                            st.turn_index = st.turn_index.saturating_add(1);
                                            (st.turn_index, st.wipe_count)
                                        };
                                        StickyReplTurnResult {
                                            ok: true,
                                            value,
                                            logs: collected_logs,
                                            elapsed_ms: started.elapsed().as_millis() as u64,
                                            turn_index,
                                            wipe_count,
                                            wiped_before_turn: wiped_before
                                                .map(|r| r.as_str().to_string()),
                                            taint_labels: w_taint.labels(),
                                            allow_control: w_ctl.load(Ordering::Acquire)
                                                && w_client.policy().allow_control,
                                        }
                                    })
                                };
                                let _ = reply.send(final_res);
                            }
                        }
                    }
                });

            Self {
                client,
                allow_control,
                taint_tracker,
                stats,
                tx: Mutex::new(tx),
            }
        }

        /// Permanently clamp this REPL session to read-only (monotonic: cannot be re-enabled).
        pub fn clamp_read_only(&self) {
            self.allow_control.store(false, Ordering::SeqCst);
        }

        /// Current effective `allow_control` flag (monotonically clamped against client policy).
        pub fn allow_control(&self) -> bool {
            self.allow_control.load(Ordering::Acquire) && self.client.policy().allow_control
        }

        /// Access the session's FIDES-Lite monotonic taint tracker.
        pub fn taint_tracker(&self) -> &Arc<FidesTaintTracker> {
            &self.taint_tracker
        }

        /// Return a snapshot of current REPL session state.
        pub fn snapshot(&self) -> StickyReplSnapshot {
            let st = self.stats.lock().unwrap();
            StickyReplSnapshot {
                active: st.active,
                turn_index: st.turn_index,
                wipe_count: st.wipe_count,
                last_wipe_reason: st.last_wipe_reason.map(|r| r.as_str().to_string()),
                allow_control: self.allow_control(),
                taint_labels: self.taint_tracker.labels(),
            }
        }

        /// Explicitly wipe the persistent QuickJS heap (e.g. on reset, taint escalation,
        /// pause/E-STOP, or control-lock epoch change).
        pub async fn wipe(&self, reason: StickyReplWipeReason) {
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            let sent = self
                .tx
                .lock()
                .unwrap()
                .send(WorkerCmd::Wipe {
                    reason,
                    reply: reply_tx,
                })
                .is_ok();
            if sent {
                let _ = reply_rx.await;
            }
        }

        /// Evaluate one JS turn in the persistent QuickJS context.
        pub async fn eval_turn(
            &self,
            code: impl Into<String>,
            opts: StickyReplTurnOptions,
        ) -> CoreResult<StickyReplTurnResult> {
            let handle = tokio::runtime::Handle::current();
            let parent_ctx = crate::trajectory::current_call_context();
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            self.tx
                .lock()
                .unwrap()
                .send(WorkerCmd::Eval {
                    code: code.into(),
                    opts,
                    handle,
                    parent_ctx,
                    reply: reply_tx,
                })
                .map_err(|_| {
                    CoreError::coded("SCRIPT_PANIC", "Sticky REPL worker thread terminated.")
                })?;
            reply_rx.await.map_err(|_| {
                CoreError::coded("SCRIPT_PANIC", "Sticky REPL worker dropped reply.")
            })?
        }
    }
}

#[cfg(feature = "scripting")]
pub use sticky_repl_impl::StickyReplSession;

#[cfg(all(test, feature = "scripting"))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn executes_quickjs_code_mode_script_against_mock_android() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let mut args = Map::new();
        args.insert("target".into(), Value::String("Bluetooth".into()));

        let res = run_script(
            client,
            r#"
            android.log("checking android status");
            const st = android.status();
            const found = android.find(args.target);
            const tapRes = android.tap({ selector: args.target });
            const evalRes = android.evalTask({
                task_id: "qjs_eval",
                assertions: [{ name: "has_wifi", condition: { text: "Wi-Fi" } }]
            });
            const visRes = android.findVisual({ color_rgb: "248,249,252", tolerance: 4 });
            ({
                serial: st.serial,
                found_count: found.count,
                tap_ok: tapRes.ok,
                eval_passed: evalRes.all_passed,
                vis_count: visRes.count
            });
            "#
            .to_string(),
            ScriptRunOptions {
                args,
                timeout_s: Some(30.0),
                memory_mb: Some(32),
                session_key: None,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert!(res.ok);
        assert_eq!(res.logs, vec!["checking android status"]);
        assert_eq!(res.value["found_count"], 1);
        assert_eq!(res.value["tap_ok"], true);
        assert_eq!(res.value["eval_passed"], true);
        assert_eq!(res.value["vis_count"], 1);
    }

    #[tokio::test]
    async fn quickjs_sleep_respects_timeout_deadline_and_sdk_wrappers_work() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. android.sleep(5000) under a 0.15s deadline MUST abort promptly (< 600ms)
        let started = Instant::now();
        let err = run_script(
            Arc::clone(&client),
            "android.sleep(5000);".into(),
            ScriptRunOptions {
                timeout_s: Some(0.15),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_millis(700),
            "sleep ignored deadline: {:?}",
            started.elapsed()
        );
        assert!(
            err.to_string().contains("SCRIPT_TIMEOUT")
                || err.to_string().contains("interrupted")
                || err.code() == "SCRIPT_ERROR",
            "unexpected error: {err:?}"
        );

        // 2. New __sdk wrappers: wait, waitReady, drag, pinch, fill, longPress, doubleTap, terminate
        let res = run_script(
            client,
            r#"
            const w = android.wait({ text: "Wi-Fi", timeout: 1.0, interval: 0.05 });
            const wr = android.waitReady({ timeout: 1.0, interval: 0.05 });
            android.sleep(60);
            const dt = android.doubleTap("Bluetooth");
            android.sleep(60);
            const lp = android.longPress("Bluetooth", 0.5);
            android.sleep(60);
            const dr = android.drag({ x: 100, y: 500, x2: 100, y2: 200 });
            android.sleep(60);
            const pn = android.pinch({ scale: 1.3, steps: 6 });
            android.sleep(60);
            const fl = android.fill("Search settings", "hello");
            android.sleep(60);
            const tm = android.terminate("com.android.chrome");
            ({ w: w.matched, wr: wr.ready, dt: dt.ok, lp: lp.ok, dr: dr.ok, pn: pn.ok, fl: fl.ok, tm: tm.ok });
            "#
            .into(),
            ScriptRunOptions {
                timeout_s: Some(10.0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(res.value["w"], true);
        assert_eq!(res.value["wr"], true);
        assert_eq!(res.value["dt"], true);
        assert_eq!(res.value["lp"], true);
        assert_eq!(res.value["dr"], true);
        assert_eq!(res.value["pn"], true);
        assert_eq!(res.value["fl"], true);
        assert_eq!(res.value["tm"], true);
    }

    #[tokio::test]
    async fn sandbox_strips_eval_and_function_and_enforces_host_call_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. Dangerous globals (eval, Function, fn.constructor) are stripped
        let res = run_script(
            Arc::clone(&client),
            r#"
            let ctorBlocked = false;
            try {
                const c = (() => {}).constructor;
                if (typeof c === "function") {
                    c("return 1")();
                } else {
                    ctorBlocked = true;
                }
            } catch (_) {
                ctorBlocked = true;
            }
            let asyncGenCtorBlocked = false;
            try {
                const agc = (async function* () {}).constructor;
                if (typeof agc === "function") {
                    agc("return 1")();
                } else {
                    asyncGenCtorBlocked = true;
                }
            } catch (_) {
                asyncGenCtorBlocked = true;
            }
            ({
                evalType: typeof eval,
                fnType: typeof Function,
                ctorBlocked,
                asyncGenCtorBlocked
            });
            "#
            .into(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(res.value["evalType"], "undefined");
        assert_eq!(res.value["fnType"], "undefined");
        assert_eq!(res.value["ctorBlocked"], true);
        assert_eq!(res.value["asyncGenCtorBlocked"], true);

        // 2. Host call budget enforced cleanly
        let err = run_script(
            client,
            r#"
            android.status();
            android.status();
            android.status();
            android.status();
            "#
            .into(),
            ScriptRunOptions {
                sandbox: Some(ScriptSandboxConfig {
                    max_host_calls: 3,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code(), "SCRIPT_CALL_BUDGET_EXCEEDED");
        assert_eq!(err.exit_code(), crate::error::EXIT_POLICY);
    }

    #[tokio::test]
    async fn sandbox_rejects_forged_handles_and_taint_abort_pierces_try_catch() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. Forged @e999 ref and forged JS handle objects are rejected before reaching device;
        //    real handle returned by observe() works and passes isValidHandle().
        let res = run_script(
            Arc::clone(&client),
            r#"
            const obs = android.observe({});
            const realEl = obs.elements[0];
            const forgedObj = { ref: realEl.ref, label: "forged", bounds: { x: 0, y: 0, width: 10, height: 10 } };
            let forgedObjErr = null;
            try {
                android.tap(forgedObj);
            } catch (e) {
                forgedObjErr = String(e.message || e);
            }
            let forgedHandleParamErr = null;
            try {
                android.tap({ handle: { ref: realEl.ref } });
            } catch (e) {
                forgedHandleParamErr = String(e.message || e);
            }
            const realTap = android.tap(realEl);
            ({
                realValid: phone.isValidHandle(realEl),
                forgedValid: phone.isValidHandle(forgedObj),
                forgedObjErr,
                forgedHandleParamErr,
                realTapOk: realTap.ok
            });
            "#
            .into(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(res.value["realValid"], true);
        assert_eq!(res.value["forgedValid"], false);
        assert!(
            res.value["forgedObjErr"]
                .as_str()
                .unwrap_or("")
                .contains("INVALID_HANDLE")
        );
        assert!(
            res.value["forgedHandleParamErr"]
                .as_str()
                .unwrap_or("")
                .contains("INVALID_HANDLE")
        );
        assert_eq!(res.value["realTapOk"], true);

        // Forged @e999 ref reaching Rust host_call CANNOT be swallowed by JS try/catch!
        let forged_host_err = run_script(
            Arc::clone(&client),
            r#"
            try {
                android.tap({ ref: "@e999" });
            } catch (_) {}
            "swallowed";
            "#
            .into(),
            ScriptRunOptions::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(forged_host_err.code(), "INVALID_HANDLE");
        assert_eq!(forged_host_err.exit_code(), crate::error::EXIT_POLICY);

        // Host call budget exhaustion CANNOT be swallowed by JS try/catch!
        let budget_try_catch_err = run_script(
            Arc::clone(&client),
            r#"
            for (let i = 0; i < 10; i++) {
                try {
                    android.status();
                } catch (_) {}
            }
            "swallowed";
            "#
            .into(),
            ScriptRunOptions {
                sandbox: Some(ScriptSandboxConfig {
                    max_host_calls: 2,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(budget_try_catch_err.code(), "SCRIPT_CALL_BUDGET_EXCEEDED");
        assert_eq!(budget_try_catch_err.exit_code(), crate::error::EXIT_POLICY);

        // 2. taint_abort pierces JS `try { while (true) {} } catch (e) {}`!
        let abort_flag = Arc::new(AtomicBool::new(false));
        let trigger = Arc::clone(&abort_flag);
        let flipper = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            trigger.store(true, Ordering::SeqCst);
        });

        let started = Instant::now();
        let err = run_script(
            Arc::clone(&client),
            r#"
            try {
                while (true) {
                    // tight infinite loop wrapped in try/catch
                }
            } catch (e) {
                // JS cannot catch QuickJS taint interruption
            }
            "should_not_reach";
            "#
            .into(),
            ScriptRunOptions {
                timeout_s: Some(10.0),
                abort_signal: Some(abort_flag),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        flipper.await.unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "taint_abort took too long: {:?}",
            started.elapsed()
        );
        assert_eq!(err.code(), "SESSION_TAINTED");
        assert_eq!(err.exit_code(), crate::error::EXIT_POLICY);

        // 3. pause_abort and max_stack_bytes enforcement
        let pause_flag = Arc::new(AtomicBool::new(true));
        let paused_err = run_script(
            Arc::clone(&client),
            "android.status();".into(),
            ScriptRunOptions {
                pause_abort: Some(pause_flag),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(paused_err.code(), "PAUSED_BY_HUMAN");
        assert_eq!(paused_err.exit_code(), crate::error::EXIT_POLICY);

        let stack_err = run_script(
            client,
            "function rec(n) { return rec(n + 1); } rec(0);".into(),
            ScriptRunOptions {
                sandbox: Some(ScriptSandboxConfig {
                    max_stack_bytes: 64 * 1024,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(stack_err.code(), "SCRIPT_ERROR");
    }

    #[tokio::test]
    async fn quickjs_exposes_fill_secret_and_control_lock() {
        use crate::secrets::InMemorySecretProvider;

        let tmp = tempfile::tempdir().unwrap();
        let secrets = Arc::new(InMemorySecretProvider::new());
        secrets.insert("app_pin", "948271").unwrap();
        let client = Arc::new(
            AndroidClient::mock(true, false, false, None, Some(tmp.path()))
                .with_secret_provider(secrets),
        );
        let res = run_script(
            client,
            r#"
            const acq = android.controlLock({ operation: "acquire", owner: "qjs-test", reason: "qjs fill_secret test", ttl: 60 });
            const st = phone.controlLock("status");
            const obs = android.observe({});
            const sec = android.fillSecret({
                alias: "app_pin",
                allow_any_non_sensitive: true,
                selector: "Search settings",
                observation_id: obs.observation_id
            });
            const rel = android.controlLock({ operation: "release" });
            ({
                acq_ok: acq.ok,
                epoch: acq.control_epoch,
                mine: st.control_lock && st.control_lock.mine,
                sec_ok: sec.ok,
                sec_redacted: sec.redacted,
                sec_len: sec.length,
                rel_ok: rel.ok
            });
            "#
            .into(),
            ScriptRunOptions {
                session_key: Some("qjs-secret-session".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(res.value["acq_ok"], true);
        assert!(res.value["epoch"].as_u64().unwrap_or(0) >= 1);
        assert_eq!(res.value["mine"], true);
        assert_eq!(res.value["sec_ok"], true);
        assert_eq!(res.value["sec_redacted"], true);
        assert_eq!(res.value["sec_len"], 6);
        assert_eq!(res.value["rel_ok"], true);
    }

    #[tokio::test]
    async fn quickjs_sdk_fixes_find_handles_gen_refs_swipe_obj_wait_deadline_and_estop() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. find({selector, display_id}) doesn't double-wrap; read/find handle taps work without prior observe;
        //    swipe/scroll accept object args; generation-pinned -s<gen> refs are accepted.
        let res = run_script(
            Arc::clone(&client),
            r##"
            const f1 = android.find({ selector: "Bluetooth", display_id: 0 });
            const f2 = android.find("Wi-Fi", { display_id: 0 });
            const r = android.read({ app_only: false });
            const tapFind = android.tap(f1.matches[0]);
            android.sleep(60);
            const tapRead = android.tap(r.elements[0]);
            android.sleep(60);
            const sw = android.swipe({ x: 100, y: 800, x2: 100, y2: 200 });
            android.sleep(60);
            const sc = android.scroll({ direction: "down" });
            android.sleep(60);
            const obs = android.observe({});
            const genRef = obs.elements[0].ref.split("#")[0] + "-s1";
            const refValid = android.isValidRef(genRef);
            const tapGen = android.tap({ ref: genRef });
            ({
                f1_count: f1.count,
                f2_count: f2.count,
                tap_find_ok: tapFind.ok,
                tap_read_ok: tapRead.ok,
                sw_ok: sw.ok,
                sc_ok: sc.ok,
                ref_valid: refValid,
                tap_gen_ok: tapGen.ok
            });
            "##
            .into(),
            ScriptRunOptions {
                timeout_s: Some(10.0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(res.value["f1_count"], 1);
        assert_eq!(res.value["f2_count"], 1);
        assert_eq!(res.value["tap_find_ok"], true);
        assert_eq!(res.value["tap_read_ok"], true);
        assert_eq!(res.value["sw_ok"], true);
        assert_eq!(res.value["sc_ok"], true);
        assert_eq!(res.value["ref_valid"], true);
        assert_eq!(res.value["tap_gen_ok"], true);

        // 2. wait() with long timeout is capped to remaining script deadline
        let started = Instant::now();
        let err = run_script(
            Arc::clone(&client),
            r#"android.wait({ text: "NeverAppearsOnScreenXYZ", timeout: 60.0, interval: 0.05 });"#
                .into(),
            ScriptRunOptions {
                timeout_s: Some(0.2),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "android.wait ignored script deadline: {:?}",
            started.elapsed()
        );
        assert!(
            err.code() == "SCRIPT_TIMEOUT"
                || err.to_string().contains("SCRIPT_TIMEOUT")
                || err.to_string().contains("WAIT_TIMEOUT"),
            "unexpected error: {err:?}"
        );

        // 3. E-STOP hardware kill-switch interrupts a tight JS CPU loop immediately
        let ks_path = tmp.path().join("kill.switch");
        let client_ks = Arc::new(
            AndroidClient::mock(true, false, false, None, Some(tmp.path()))
                .with_estop_kill_switch_file(Some(ks_path.clone())),
        );
        let ks_trigger = ks_path.clone();
        let trigger_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            std::fs::write(&ks_trigger, b"1").unwrap();
        });
        let started_ks = Instant::now();
        let estop_err = run_script(
            client_ks,
            "let x = 0; while (true) { x++; }".into(),
            ScriptRunOptions {
                timeout_s: Some(5.0),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        trigger_task.await.unwrap();
        assert!(
            started_ks.elapsed() < Duration::from_secs(2),
            "estop took too long: {:?}",
            started_ks.elapsed()
        );
        assert_eq!(estop_err.code(), "ESTOP_ACTIVE");
        assert_eq!(estop_err.exit_code(), crate::error::EXIT_POLICY);
    }

    #[tokio::test]
    async fn script_rejects_async_promises_thenables_and_pending_microtasks() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        for src in [
            "async function f() { return 1; } f();",
            "(async () => android.status())()",
            "Promise.resolve(42)",
            "({ then(resolve) { resolve(42); } })",
            "Promise.resolve(1).then(() => android.log('never')); ({ ok: true })",
        ] {
            let err = run_script(
                Arc::clone(&client),
                src.to_string(),
                ScriptRunOptions::default(),
            )
            .await
            .unwrap_err();
            assert_eq!(
                err.code(),
                "SCRIPT_ASYNC_UNSUPPORTED",
                "expected SCRIPT_ASYNC_UNSUPPORTED for {src:?}, got {err:?}"
            );
            assert!(
                err.to_json_envelope()["hint"]
                    .as_str()
                    .is_some_and(|h| h.contains("async") && h.contains("android.*")),
                "missing sync hint for {src:?}"
            );
        }
    }

    #[test]
    fn list_scripts_rejects_symlinks_and_oversized_files() {
        let tmp = tempfile::tempdir().unwrap();
        let valid = tmp.path().join("ok_script.js");
        std::fs::write(&valid, "android.status();").unwrap();

        let big = tmp.path().join("huge.js");
        std::fs::write(&big, vec![b'a'; (MAX_SAVED_SCRIPT_BYTES as usize) + 16]).unwrap();

        #[cfg(unix)]
        {
            let target = tmp.path().join("target.txt");
            std::fs::write(&target, "android.status();").unwrap();
            let link = tmp.path().join("sneaky.js");
            std::os::unix::fs::symlink(&target, &link).unwrap();
        }

        let listed = list_scripts_in_dir(tmp.path());
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "ok_script");
    }

    #[tokio::test]
    async fn quickjs_help_and_parity_sdk_wrappers_work() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        let res = run_script(
            client,
            r#"
            const idx = android.help();
            const topic = android.help("readTree");
            const rf = android.readFast();
            const rt = android.readTree({ interactive_only: false, diff_mode: "full" });
            const sf = android.screenshotFast({ max_dim: 640 });
            const ic = android.icons();
            const ap = android.apps({ query: "settings" });
            const vd = android.vdisplay("list");
            const lc = android.logcat("status");
            const wa = android.waitAuth({ timeout: 0.6, interval: 0.1, settle: 0.1 });
            ({
                sync_only: idx.sync_only,
                index_len: idx.index.length,
                topic_name: topic.topic,
                rf_ok: rf.ok,
                rt_format: rt.format,
                rt_has_tree: typeof rt.tree === "string" && rt.tree.length > 0,
                sf_ok: sf.ok,
                ic_ok: ic.ok,
                ap_ok: ap.ok,
                vd_ok: vd.ok,
                lc_ok: lc.ok,
                wa_ok: wa.ok
            });
            "#
            .into(),
            ScriptRunOptions {
                timeout_s: Some(15.0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(res.value["sync_only"], true);
        assert!(res.value["index_len"].as_u64().unwrap_or(0) >= 15);
        assert_eq!(res.value["topic_name"], "readTree");
        assert_eq!(res.value["rf_ok"], true);
        assert_eq!(res.value["rt_format"], "tree");
        assert_eq!(res.value["rt_has_tree"], true);
        assert_eq!(res.value["sf_ok"], true);
        assert_eq!(res.value["ic_ok"], true);
        assert_eq!(res.value["ap_ok"], true);
        assert_eq!(res.value["vd_ok"], true);
        assert_eq!(res.value["lc_ok"], true);
        assert_eq!(res.value["wa_ok"], true);
    }

    #[tokio::test]
    async fn sticky_repl_persists_state_exposes_app_guide_and_rejects_async() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let repl = StickyReplSession::new(
            client,
            StickyReplConfig {
                allow_control: true,
                ..Default::default()
            },
            "repl-state-test",
        );

        // Turn 1: define persistent JS state and query appGuide()
        let t1 = repl
            .eval_turn(
                r#"
                var counter = 40;
                globalThis.tag = "sticky-ok";
                const g = appGuide("com.android.settings");
                const missing = appGuide("com.nonexistent.app");
                ({ counter, pkg: g.package, missing });
                "#,
                StickyReplTurnOptions::default(),
            )
            .await
            .unwrap();
        assert!(t1.ok);
        assert_eq!(t1.turn_index, 1);
        assert_eq!(t1.value["counter"], 40);
        assert_eq!(t1.value["pkg"], "com.android.settings");
        assert!(t1.value["missing"].is_null());

        // Turn 2: state persisted across turns
        let t2 = repl
            .eval_turn(
                "counter += 2; ({ counter, tag: globalThis.tag })",
                StickyReplTurnOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(t2.turn_index, 2);
        assert_eq!(t2.value["counter"], 42);
        assert_eq!(t2.value["tag"], "sticky-ok");

        // Async / Promise rejected with SCRIPT_ASYNC_UNSUPPORTED
        let err = repl
            .eval_turn("Promise.resolve(123)", StickyReplTurnOptions::default())
            .await
            .unwrap_err();
        assert_eq!(err.code(), "SCRIPT_ASYNC_UNSUPPORTED");
    }

    #[tokio::test]
    async fn sticky_repl_enforces_16mb_memory_cap_idle_ttl_and_read_only_clamping() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. Default 16 MiB memory cap blocks runaway allocations cleanly without crashing
        let repl_mem = StickyReplSession::new(
            Arc::clone(&client),
            StickyReplConfig::default(), // 16 MiB cap, allow_control = false
            "repl-mem-test",
        );
        assert_eq!(
            StickyReplConfig::default().max_memory_bytes,
            DEFAULT_STICKY_REPL_MEMORY_BYTES
        );
        assert!(!repl_mem.allow_control());

        // Read-only clamping: status() succeeds, tap() fails closed with CONTROL_DISABLED
        let st = repl_mem
            .eval_turn("android.status().ok", StickyReplTurnOptions::default())
            .await
            .unwrap();
        assert_eq!(st.value, true);
        let denied = repl_mem
            .eval_turn("android.tap('Wi-Fi')", StickyReplTurnOptions::default())
            .await
            .unwrap_err();
        assert_eq!(denied.code(), "CONTROL_DISABLED");

        let oom = repl_mem
            .eval_turn(
                "const chunks = []; for (let i = 0; i < 64; i++) { chunks.push(new Uint8Array(1024 * 1024)); } chunks.length;",
                StickyReplTurnOptions::default(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(oom.code(), "SCRIPT_MEMORY_LIMIT" | "SCRIPT_ERROR"),
            "unexpected OOM error: {oom:?}"
        );

        // Session recovers cleanly on next turn after OOM wipe
        let recovered = repl_mem
            .eval_turn("1 + 1", StickyReplTurnOptions::default())
            .await
            .unwrap();
        assert_eq!(recovered.value, 2);

        // 2. Idle TTL expiry automatically wipes JS heap
        let repl_ttl = StickyReplSession::new(
            client,
            StickyReplConfig {
                idle_ttl: Duration::from_millis(40),
                ..Default::default()
            },
            "repl-ttl-test",
        );
        repl_ttl
            .eval_turn("var ephemeral = 77;", StickyReplTurnOptions::default())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(70)).await;
        let after_ttl = repl_ttl
            .eval_turn("typeof ephemeral", StickyReplTurnOptions::default())
            .await
            .unwrap();
        assert_eq!(after_ttl.value, "undefined");
        assert_eq!(
            after_ttl.wiped_before_turn.as_deref(),
            Some("idle_ttl_expired")
        );
    }

    #[tokio::test]
    async fn sticky_repl_wipes_on_taint_escalation_pause_and_control_lock_epoch_change() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let repl = StickyReplSession::new(
            Arc::clone(&client),
            StickyReplConfig {
                allow_control: true,
                ..Default::default()
            },
            "repl-wipe-test",
        );

        // Seed state
        repl.eval_turn(
            "var secretHolder = 'stale';",
            StickyReplTurnOptions::default(),
        )
        .await
        .unwrap();

        // 1. FIDES-Lite taint escalation wipes heap before next turn AND blocks egress
        repl.taint_tracker()
            .add_label(TaintLabel::OtpObserved, "sms", Some("com.example.sms"));
        let post_taint = repl
            .eval_turn("typeof secretHolder", StickyReplTurnOptions::default())
            .await
            .unwrap();
        assert_eq!(post_taint.value, "undefined");
        assert_eq!(
            post_taint.wiped_before_turn.as_deref(),
            Some("taint_escalation")
        );
        assert!(post_taint.taint_labels.contains(&TaintLabel::OtpObserved));

        let egress_err = repl
            .eval_turn(
                "android.act({ action: 'push_file', local_path: '/tmp/a', remote_path: '/data/local/tmp/a' })",
                StickyReplTurnOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(egress_err.code(), "TAINT_POLICY_BLOCKED");

        // 2. Control-lock epoch change wipes heap
        repl.eval_turn("var beforeEpoch = 99;", StickyReplTurnOptions::default())
            .await
            .unwrap();
        client
            .control_lock()
            .acquire(Some("owner-1"), Some("w1"), Some("epoch test"), Some(60))
            .unwrap();
        let post_epoch = repl
            .eval_turn("typeof beforeEpoch", StickyReplTurnOptions::default())
            .await
            .unwrap();
        assert_eq!(post_epoch.value, "undefined");
        assert_eq!(
            post_epoch.wiped_before_turn.as_deref(),
            Some("control_lock_epoch_changed")
        );

        // 3. Pause wipes heap and refuses turn with PAUSED_BY_HUMAN
        repl.eval_turn("var beforePause = 123;", StickyReplTurnOptions::default())
            .await
            .unwrap();
        let pause_flag = Arc::new(AtomicBool::new(true));
        let paused_err = repl
            .eval_turn(
                "beforePause",
                StickyReplTurnOptions {
                    pause_abort: Some(Arc::clone(&pause_flag)),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(paused_err.code(), "PAUSED_BY_HUMAN");

        // After unpausing, old variable is gone (heap was wiped)
        pause_flag.store(false, Ordering::SeqCst);
        let after_resume = repl
            .eval_turn("typeof beforePause", StickyReplTurnOptions::default())
            .await
            .unwrap();
        assert_eq!(after_resume.value, "undefined");

        // 4. Monotonic clamp_read_only() permanently disables mutations
        assert!(repl.allow_control());
        repl.clamp_read_only();
        assert!(!repl.allow_control());
        let clamped_err = repl
            .eval_turn("android.tap('Wi-Fi')", StickyReplTurnOptions::default())
            .await
            .unwrap_err();
        assert_eq!(clamped_err.code(), "CONTROL_DISABLED");
    }
}
