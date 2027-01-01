//! Drop-in Pure Rust CLI binary (`agent-android`) for physical Android automation.

#![forbid(unsafe_code)]

mod add_mcp;
mod config_file;
mod mirror;
mod repl;

use std::collections::{BTreeMap, HashMap};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use agent_android_core::{
    AgentCallerDetection, AndroidAction, AndroidClient, AndroidDriver, ApprovalPolicyMode,
    BenchCategory, CanvasActRequest, CanvasActionItem, CanvasLayoutMode, CanvasObserveOptions,
    CanvasOrchestrator, CanvasPlatform, CoreError, CoreResult, DeviceDriver, DriverRegistry,
    EXIT_FAILED, EXIT_OK, EXIT_POLICY, EXIT_UNKNOWN, EXIT_WAIT_TIMEOUT, EvalSuiteKind,
    FillSecretRequest, FindVisualOptions, FleetConfig, FlowEngineConfig, FlowParseOptions,
    FlowRunOptions, JunitFailure, JunitSuite, JunitTestCase, LogcatFilter, ObserveOptions,
    Postcondition, RegionCrop, RpcDispatcher, ScriptRunOptions, SemanticLocatorCache,
    SessionReplayOptions, SteeringQueue, TaskEvalSpec, TrajectoryAnnotationUpdate,
    TrajectoryCompileFormat, TrajectoryCompileOptions, TrajectoryConfig, WaitAuthOptions,
    WaitLockOptions, WaitOptions, WaitReadyOptions, annotate_trajectory_session,
    attach_agent_transcript, build_agent_stop_confirmation_error,
    build_agent_stop_reason_required_error, call_ipc, check_latency_regression,
    compile_trajectory_to_maestro_yaml, compile_trajectory_to_quickjs, compute_latency_stats,
    daemon_is_alive, default_ipc_endpoint, detect_agent_caller, eval_suite_to_junit,
    execute_flow_with_config, find_script, fleet_report_to_junit_xml, flow_report_to_junit,
    format_bench_summary_markdown, format_human, format_latency_gate_json,
    format_latency_gate_markdown, has_controlling_tty, list_scripts, list_trajectory_sessions,
    load_trajectory_steps, parse_canvas_device_specs, parse_claude_hook_stdin, parse_flow_file,
    redact_trajectory_step, register_active_agent_pids_in_dir, render_junit_xml,
    render_session_replay_html, resolve_runtime_dir, resolve_session_dir,
    run_116_task_corpus_offline, run_builtin_eval_corpus, run_eval_suite, run_fleet_with_registry,
    run_safety_bench, run_script, serve_ipc, unregister_active_agent_pids_in_dir,
    write_private_bytes,
};
use agent_android_mcp::{
    McpServer, SchemaProfile, ToolProfile, cached_compiled_tool_catalog,
    serve_http_mcp_with_options, validate_catalog,
};
use agent_android_protocol::TouchPlan;
use agent_android_vision::{MatchOrder, VisionModelTier};
use clap::{Args, CommandFactory, Parser, Subcommand};
use serde_json::{Map, Value, json};

#[derive(Debug, Parser)]
#[command(
    name = "agent-android",
    version,
    about = "Fast zero-Python Rust CLI & MCP server for physical Android devices over USB/Wireless ADB, zero-APK helper DEX, and scrcpy (read-only by default)."
)]
struct Cli {
    /// Target Android serial or host:port (`--device` cross-platform alias).
    #[arg(long, global = true, env = "AGENT_ANDROID_SERIAL")]
    serial: Option<String>,

    /// Cross-platform alias for `--serial` (top-level so `doctor --device` and `diagnose --device` remain unambiguous).
    #[arg(
        long = "device",
        value_name = "SERIAL",
        conflicts_with = "serial",
        env = "AGENT_ANDROID_DEVICE"
    )]
    device_serial: Option<String>,

    /// Explicitly authorize mutating device actions (default: read-only).
    #[arg(long, global = true, env = "AGENT_ANDROID_ALLOW_CONTROL")]
    allow_control: bool,

    /// Hard-block financial/banking/wallet/crypto packages without confirm_risky override.
    #[arg(long, global = true, env = "AGENT_ANDROID_STRICT_BLOCK")]
    strict_block: bool,

    /// Override approval policy mode (`confirm_flag`, `broker_required`, `deny_all`).
    #[arg(long, global = true, env = "AGENT_ANDROID_APPROVAL_MODE")]
    approval_mode: Option<String>,

    /// Cryptographic single-use `ApprovalReceipt` JSON (or `@/path/to/receipt.json`) for `broker_required` actions.
    #[arg(long, global = true)]
    approval_receipt: Option<String>,

    /// Optional single-use human approval token issued by the local approval broker.
    #[arg(long, global = true)]
    approval_token: Option<String>,

    /// Fail closed with OUT_OF_SCOPE_APP outside this Android package.
    #[arg(long, global = true)]
    lock_package: Option<String>,

    /// Validate policy without mutating the device.
    #[arg(long, global = true)]
    dry_run: bool,

    /// Run against deterministic offline mock backend.
    #[arg(long, global = true)]
    mock: bool,

    /// Override private 0700 runtime directory.
    #[arg(long, global = true, env = "AGENT_ANDROID_RUNTIME_DIR")]
    runtime_dir: Option<PathBuf>,

    /// Unheld control-lock admission policy: `strict` (default; require explicit lock), `auto` (sliding lease), or `advisory`.
    #[arg(long, global = true, env = agent_android_core::LOCK_POLICY_ENV)]
    lock_policy: Option<String>,

    /// Opt-in directory for lock-scoped ultimate trajectory & artifact capture (disabled by default;
    /// requires this explicit flag or BOTH AGENT_ANDROID_TRAJECTORY_CAPTURE=1 and AGENT_ANDROID_TRAJECTORY_DIR).
    #[arg(long, global = true)]
    trajectory_dir: Option<PathBuf>,

    /// Private per-worker session key for cooperative control_lock.
    #[arg(long, global = true, env = "AGENT_ANDROID_SESSION")]
    session: Option<String>,

    /// Bypass any running local daemon IPC socket and run directly in-process.
    #[arg(long, global = true)]
    no_daemon: bool,

    /// Use the pure-Rust serverless Direct ADB transport (TLS 1.3 + SPAKE2 + USB) instead of the `adb` binary.
    #[arg(long, global = true, env = "AGENT_ANDROID_DIRECT_ADB")]
    direct_adb: bool,

    /// Pretty-print JSON output.
    #[arg(long, global = true)]
    pretty: bool,

    /// Format concise human-readable terminal summary.
    #[arg(long, global = true)]
    human: bool,

    /// Language for --human output (en|ko; defaults to config.toml or `en`).
    #[arg(long, global = true)]
    lang: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

impl Cli {
    fn effective_lang(&self) -> &str {
        self.lang.as_deref().unwrap_or("en")
    }
}

#[derive(Debug, Args)]
struct ModelsArgs {
    #[command(subcommand)]
    action: ModelsAction,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// Inspect installed vision models and SHA-256 verification status.
    Status {
        /// Vision model tier for readiness reporting (`core` ~110 MiB | `full`).
        #[arg(long, default_value = "full", value_parser = ["core", "full"])]
        tier: String,
        /// Optional override model cache directory.
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Download and SHA-256 verify pinned vision models (`--tier core` ~110 MiB | `--tier full`).
    Download {
        /// Vision model tier (`core` ~110 MiB: AetherUI Nano + PP-OCRv5; `full`: all pinned models).
        #[arg(long, default_value = "core", value_parser = ["core", "full"])]
        tier: String,
        /// Also build procedural icon prototype crops (`icon_cls/icon_prototypes.json`, `0600`).
        #[arg(long)]
        build_prototypes: bool,
        /// Optional override model cache directory.
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Verify SHA-256 digests of all installed vision models.
    Verify {
        /// Optional override model cache directory.
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Remove cached manifest model files from the local model directory.
    Clear {
        /// Optional override model cache directory.
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
}

#[derive(Debug, Args)]
struct ConfigArgs {
    #[command(subcommand)]
    action: ConfigAction,
}

#[derive(Debug, Args)]
struct TrajectoryArgs {
    #[command(subcommand)]
    action: TrajectoryAction,
}

#[derive(Debug, Subcommand)]
enum TrajectoryAction {
    /// Inspect whether opt-in trajectory collection is enabled and show any active lock session.
    Status {
        /// Optional trajectory root directory (falls back to global --trajectory-dir or dual env vars).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// List recorded lock-scoped trajectory sessions inside a trajectory directory.
    List {
        /// Trajectory root directory (falls back to global --trajectory-dir or dual env vars).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Maximum number of recent sessions to return.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Attach optional user prompt, final result, notes, or tags to a recorded session manifest.
    Annotate {
        /// Optional positional session ID, "latest", or full path to a session folder.
        #[arg(id = "trajectory_session_pos", value_name = "SESSION_ID")]
        session_pos: Option<String>,
        /// Session ID, "latest", or full path to a session folder (distinct from global `--session` lock key).
        #[arg(
            id = "trajectory_session_id",
            long = "session-id",
            value_name = "SESSION_ID",
            default_value = "latest"
        )]
        session_id: String,
        /// Trajectory root directory (when targeting an ID or "latest").
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional verbatim user prompt / task specification.
        #[arg(long)]
        prompt: Option<String>,
        /// Optional final agent outcome / summary.
        #[arg(long)]
        result: Option<String>,
        /// Optional free-form note to append.
        #[arg(long)]
        note: Option<String>,
        /// Optional tags to merge into the session manifest (repeatable).
        #[arg(long = "tag")]
        tags: Vec<String>,
        /// Mark or clear whether this session contains sensitive/PII data (`true`/`false`).
        #[arg(long)]
        taint: Option<bool>,
        /// Human-readable reason when marking a session as tainted.
        #[arg(long)]
        taint_reason: Option<String>,
    },
    /// Permanently redact one recorded step (scrubs its JSONL response and deletes its artifact files).
    RedactStep {
        /// Optional positional session ID, "latest", or full path to a session folder.
        #[arg(id = "trajectory_session_pos", value_name = "SESSION_ID")]
        session_pos: Option<String>,
        /// Session ID, "latest", or full path to a session folder (distinct from global `--session` lock key).
        #[arg(
            id = "trajectory_session_id",
            long = "session-id",
            value_name = "SESSION_ID",
            default_value = "latest"
        )]
        session_id: String,
        /// Trajectory root directory (when targeting an ID or "latest").
        #[arg(long)]
        dir: Option<PathBuf>,
        /// 1-based step `seq` number to redact.
        #[arg(long)]
        seq: u64,
        /// Redaction reason stored in the step and manifest.
        #[arg(long, default_value = "manual_pii_redaction")]
        reason: String,
    },
    /// Redact, copy, and stitch a coding-agent native session transcript (Claude Code, Codex, Antigravity, or JSONL) into a recorded trajectory session.
    AttachTranscript {
        /// Optional positional session ID, "latest", or full path to a session folder.
        #[arg(id = "trajectory_session_pos", value_name = "SESSION_ID")]
        session_pos: Option<String>,
        /// Session ID, "latest", or full path to a session folder (distinct from global `--session` lock key).
        #[arg(
            id = "trajectory_session_id",
            long = "session-id",
            value_name = "SESSION_ID",
            default_value = "latest"
        )]
        session_id: String,
        /// Trajectory root directory (when targeting an ID or "latest").
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Explicit path to the agent's native JSONL transcript file (required unless --from-claude-hook is set).
        #[arg(long)]
        transcript: Option<PathBuf>,
        /// Explicit source format (`auto`, `claude-code`, `codex`, `antigravity`, `generic`).
        #[arg(long, default_value = "auto")]
        source: String,
        /// Read Claude Code hook JSON (`transcript_path`, `session_id`, `last_assistant_message`) from stdin.
        #[arg(long)]
        from_claude_hook: bool,
    },
    /// Compile a recorded trajectory session or JSONL file into a Maestro YAML flow or QuickJS script.
    Compile {
        /// Session folder path, steps.jsonl path, session ID, or "latest".
        session_or_file: String,
        /// Target format (`maestro` or `quickjs`).
        #[arg(long, default_value = "maestro")]
        format: String,
        /// Optional path to write the compiled flow/script (0600 permissions).
        #[arg(long = "save-flow")]
        save_flow: Option<PathBuf>,
        /// Optional trajectory root directory when targeting a session ID or "latest".
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional compiled flow name override.
        #[arg(long)]
        name: Option<String>,
    },
    /// Render a recorded trajectory session or JSONL file into an offline dark-mode HTML session replay explorer.
    #[command(name = "replay-html")]
    ReplayHtml {
        /// Session folder path, steps.jsonl path, session ID, or "latest".
        session_or_file: String,
        /// Output path for the self-contained HTML report (0600 permissions).
        #[arg(short, long)]
        output: PathBuf,
        /// Optional trajectory root directory when targeting a session ID or "latest".
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Optional page title override.
        #[arg(long)]
        title: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigAction {
    /// Show the resolved persistent CLI configuration (`0600` TOML).
    Show,
    /// Print the resolved configuration file path.
    Path,
    /// Create a default `0600` config.toml if it does not already exist (or overwrite with `--force`).
    Init {
        #[arg(long)]
        force: bool,
    },
    /// Get a single configuration key (`serial`, `lang`, `model_dir`, `direct_adb`, `adb_host`, `adb_port`, `adb_path`).
    Get { key: String },
    /// Set a configuration key in `config.toml` (`0600`).
    Set { key: String, value: String },
    /// Unset a configuration key in `config.toml`.
    Unset { key: String },
}

#[derive(Debug, Args)]
struct ObserveArgs {
    #[arg(short, long)]
    output: Option<String>,
    #[arg(long, alias = "elements-mode", default_value = "auto")]
    elements: String,
    #[arg(long, default_value = "eng")]
    ocr_lang: String,
    #[arg(long)]
    som: bool,
    #[arg(long)]
    grid: bool,
    #[arg(long, default_value_t = 200)]
    grid_step: u32,
    #[arg(long)]
    max_dim: Option<u32>,
    #[arg(long)]
    region: Option<String>,
    #[arg(long)]
    wait_stable: bool,
    #[arg(long, default_value_t = 4.0)]
    stable_timeout: f64,
    #[arg(long, default_value_t = 0.6)]
    stable_settle: f64,
    #[arg(long)]
    no_diff: bool,
    #[arg(long)]
    base64: bool,
    #[arg(long)]
    png: bool,
    /// Deterministically redact PII (cards, IBAN, Korean RRN, phone, email, OTP) from text & screenshot.
    #[arg(long)]
    privacy_redact: bool,
    /// Use consistent reversible in-memory pseudonyms instead of opaque `[REDACTED:*]` markers.
    #[arg(long)]
    privacy_pseudonymize: bool,
    /// Optional target display ID (e.g. headless VirtualDisplay).
    #[arg(long)]
    display_id: Option<u32>,
    /// Render a redacted structural wireframe sketch instead of full raw pixels when supported.
    #[arg(long)]
    wireframe: bool,
    /// Optional scrcpy video codec (`h264`, `h265`/`hevc`, `av1`).
    #[arg(long)]
    video_codec: Option<String>,
    /// Optional host video decoder preference (`auto`, `pure_rust_h264`, `ffmpeg_vaapi`, `ffmpeg_video_toolbox`, `ffmpeg_nvdec`, `ffmpeg_software`).
    #[arg(long = "decoder")]
    decoder: Option<String>,
    /// Optional scrcpy camera facing (`front`, `back`, `external`) to mirror camera instead of display.
    #[arg(long)]
    camera_facing: Option<String>,
    /// Optional scrcpy camera ID (`0`, `1`, ...).
    #[arg(long)]
    camera_id: Option<String>,
    /// Include a low-resolution base64 JPEG thumbnail in the observe payload.
    #[arg(long)]
    include_thumbnail: bool,
    /// Enable multi-device `--canvas` auto-tiled observation (`agent-canvas/v1`).
    #[arg(long)]
    canvas: bool,
    /// Comma-separated canvas device specs (`[alias=][platform:]device_id`) used with `--canvas`.
    #[arg(long, value_delimiter = ',')]
    devices: Vec<String>,
    /// Canvas auto-tiling layout (`auto`, `horizontal`, `vertical`, `grid`) used with `--canvas`.
    #[arg(long, default_value = "auto")]
    layout: String,
    /// Explicit grid column count when `--canvas --layout grid`.
    #[arg(long)]
    columns: Option<u32>,
    /// Per-device timeout in milliseconds when `--canvas` is enabled (default: 10000).
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Include `lucy-vd/canvas-event/v1` spatial canvas events when `--canvas` is enabled.
    #[arg(long)]
    emit_events: bool,
}

#[derive(Debug, Args)]
struct CanvasArgs {
    /// Canvas operation: `observe` (default), `act`, or `status`.
    #[arg(default_value = "observe")]
    op: String,
    /// Target devices (`[alias=][platform:]device_id`, comma-separated or repeatable).
    #[arg(long, value_delimiter = ',')]
    devices: Vec<String>,
    /// Auto-tiling layout mode (`auto`, `horizontal`, `vertical`, `grid`).
    #[arg(long, default_value = "auto")]
    layout: String,
    /// Explicit column count when `--layout grid`.
    #[arg(long)]
    columns: Option<u32>,
    /// Maximum pixel edge per tile (default: 720).
    #[arg(long)]
    tile_max_dim: Option<u32>,
    /// Per-device timeout in milliseconds for failure isolation (default: 10000).
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Maximum concurrent device tasks (default: 4).
    #[arg(long)]
    max_concurrency: Option<usize>,
    /// Output PNG path for `canvas observe`.
    #[arg(short, long)]
    output: Option<String>,
    /// Element extraction mode per tile (`auto`, `ax`, `ocr`, `none`).
    #[arg(long, alias = "elements")]
    elements_mode: Option<String>,
    /// Overlay Set-of-Mark badges on per-tile captures.
    #[arg(long)]
    som: bool,
    /// Overlay coordinate grid on per-tile captures.
    #[arg(long)]
    grid: bool,
    /// JSON array of targeted actions for `canvas act` (e.g. `[{"action":"tap","ref":"android:e1"}]`).
    #[arg(long)]
    actions: Option<String>,
    /// Single-action shorthand verb for `canvas act` when `--actions` is omitted.
    #[arg(long)]
    action: Option<String>,
    /// Target device alias or `platform:device_id` for single-action shorthand.
    #[arg(long)]
    target: Option<String>,
    /// Namespaced element ref (e.g. `android:e1` or `android:<serial>:e1`) for single-action shorthand.
    #[arg(long = "ref")]
    element_ref: Option<String>,
    /// Capture a fresh multi-device canvas observation after `canvas act`.
    #[arg(long)]
    observe_after: bool,
    /// Include `lucy-vd/canvas-event/v1` spatial canvas events in the JSON output.
    #[arg(long)]
    emit_events: bool,
}

#[derive(Debug, Args)]
struct ActArgs {
    action: String,
    #[arg(long)]
    x: Option<f64>,
    #[arg(long)]
    y: Option<f64>,
    #[arg(long)]
    x2: Option<f64>,
    #[arg(long)]
    y2: Option<f64>,
    #[arg(long, default_value = "pixel")]
    coord_space: String,
    #[arg(long, name = "ref")]
    element_ref: Option<String>,
    #[arg(long)]
    selector: Option<String>,
    #[arg(long)]
    label: Option<String>,
    #[arg(long)]
    text: Option<String>,
    #[arg(long)]
    direction: Option<String>,
    #[arg(long)]
    key: Option<String>,
    #[arg(long)]
    button: Option<String>,
    #[arg(long)]
    package: Option<String>,
    #[arg(long)]
    uri: Option<String>,
    #[arg(long)]
    observation_id: Option<String>,
    #[arg(long)]
    request_id: Option<String>,
    #[arg(long)]
    scale: Option<f64>,
    #[arg(long)]
    steps: Option<usize>,
    #[arg(long)]
    display_id: Option<u32>,
    #[arg(long)]
    value: Option<f64>,
    #[arg(long)]
    percent: Option<f64>,
    #[arg(long)]
    dx: Option<i32>,
    #[arg(long)]
    dy: Option<i32>,
    #[arg(long)]
    wheel: Option<i32>,
    #[arg(long)]
    pan: Option<i32>,
    #[arg(long)]
    buttons: Option<u8>,
    /// Multi-finger gesture plan JSON for `multi_touch` (`{"steps":[...]}`).
    #[arg(long)]
    touch_plan: Option<String>,
    #[arg(long)]
    confirm_risky: bool,
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    call_guard: bool,
    #[arg(long)]
    banner_guard: bool,
    #[arg(long)]
    observe_after: bool,
    #[arg(long)]
    som: bool,
    /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
    #[arg(long)]
    control_epoch: Option<u64>,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect host prerequisites and optional Android device readiness.
    Doctor {
        #[arg(long)]
        device: bool,
        /// Attempt safe local remediations (e.g., private 0700 runtime directory) and report actionable fix steps.
        #[arg(long)]
        fix: bool,
        /// Write a sanitized, secret-scrubbed diagnostic bundle JSON to `<PATH>` (`0600`).
        #[arg(long, value_name = "PATH")]
        bundle: Option<PathBuf>,
    },
    /// Inspect active Rust bridge capabilities, transports, vision, and safety state.
    Capabilities,
    /// Print validated MCP tool schemas (supports 6 provider profiles: strict_mcp, openai, anthropic, gemini, deepseek, openapi).
    Schema {
        #[arg(long, default_value = "android_")]
        tool_prefix: String,
        /// Target JSON Schema profile: strict_mcp, openai, anthropic, gemini (default), deepseek, openapi.
        #[arg(long, default_value = "gemini")]
        schema_profile: String,
    },
    /// List connected USB / Wireless ADB devices.
    Devices {
        #[arg(long)]
        mdns: bool,
    },
    /// Inspect Android device status, display geometry, auth/call/banner, and FLAG_SECURE state.
    Status,
    /// List installed Android packages (read-only).
    Apps {
        #[arg(short, long)]
        query: Option<String>,
        #[arg(long, alias = "all")]
        include_system: bool,
    },
    /// Best-effort read-only foreground launcher/app icon layout from Accessibility tree.
    Icons,
    /// Capture screen PNG + @e1..@eN elements (AX / Vision / OCR) + optional Cobalt SoM / grid.
    Observe(Box<ObserveArgs>),
    /// Shortcut for `observe`.
    Snapshot(Box<ObserveArgs>),
    /// Shortcut for `observe --elements none` (or low-latency budgeted JPEG via `--fast`).
    Screenshot {
        output_pos: Option<String>,
        #[arg(short, long)]
        output: Option<String>,
        /// Capture a low-latency budgeted JPEG screenshot scaled to `--max-dim`.
        #[arg(long)]
        fast: bool,
        /// Latency budget in milliseconds when `--fast` is enabled.
        #[arg(long, default_value_t = 500)]
        budget_ms: u64,
        /// Maximum image edge in pixels when `--fast` is enabled.
        #[arg(long, default_value_t = 720)]
        max_dim: u32,
    },
    /// List device cameras via scrcpy enumeration (read-only).
    Cameras,
    /// Read normalized Android Accessibility tree (embedded helper DEX -> uiautomator).
    Read {
        #[arg(long, alias = "app")]
        app_only: bool,
        #[arg(long)]
        interactive: bool,
        #[arg(long, alias = "all")]
        include_empty: bool,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        max_elements: Option<usize>,
        #[arg(long)]
        display_id: Option<u32>,
    },
    /// Parity alias for `read`.
    Ax {
        #[arg(long)]
        interactive: bool,
        #[arg(long)]
        max_elements: Option<usize>,
        #[arg(long)]
        display_id: Option<u32>,
    },
    /// Find Android Accessibility nodes matching a cross-platform selector DSL query.
    Find {
        selector: String,
        #[arg(long, alias = "all")]
        include_empty: bool,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        unique: bool,
        #[arg(long)]
        display_id: Option<u32>,
    },
    /// Pure-Rust visual template (NCC), ORB feature, or RGB color-region matching (read-only).
    FindVisual {
        #[arg(long)]
        template: Option<String>,
        /// Repeatable PNG template paths for batch NCC matching (`match_templates_batch_png`).
        #[arg(long = "template-paths")]
        template_paths: Vec<String>,
        #[arg(long)]
        color: Option<String>,
        /// Matching method: template (NCC), feature (ORB), or color.
        #[arg(long, value_parser = ["template", "feature", "color"])]
        method: Option<String>,
        #[arg(long, default_value_t = 16)]
        tolerance: u8,
        #[arg(long, default_value_t = 0.85)]
        min_score: f64,
        #[arg(long, default_value_t = 5)]
        max_matches: usize,
        #[arg(long)]
        multi: bool,
        #[arg(long)]
        green_mask: bool,
        #[arg(long)]
        scale_ref_width: Option<u32>,
        #[arg(long)]
        homography: bool,
        #[arg(long, value_parser = ["score", "horizontal", "vertical", "area"])]
        order_by: Option<String>,
        #[arg(long, default_value_t = 0)]
        result_index: usize,
        #[arg(long)]
        display_id: Option<u32>,
    },
    /// Turn the physical display panel on or off without locking the device (--allow-control).
    DisplayPower {
        /// Target panel state: on | off.
        state: String,
        #[arg(long)]
        display_id: Option<u32>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Run the zero-mutation QA matrix against the device (read-only; no --allow-control needed).
    Qa {
        /// Explicit read-only marker (QA is always read-only).
        #[arg(long)]
        read_only: bool,
    },
    /// Guided setup & cached dependency manager (scrcpy JAR, vision ONNX models, optional MCP registration).
    Setup {
        /// Component: scrcpy | vision | all (defaults to `all`).
        #[arg(default_value = "all")]
        component: String,
        /// Allow network download of missing components (default: status check only).
        #[arg(long)]
        download: bool,
        /// Vision model tier (`core` ~110 MiB: AetherUI Nano + PP-OCRv5; `full`: all pinned models).
        #[arg(long, default_value = "full", value_parser = ["core", "full"])]
        tier: String,
        /// Build procedural icon prototype crops (`icon_cls/icon_prototypes.json`, `0600`) for `vision` / `all`.
        #[arg(long)]
        build_prototypes: bool,
        /// Skip vision model check/download during guided setup.
        #[arg(long)]
        skip_models: bool,
        /// Optional MCP client(s) to register as part of guided setup (e.g. `claude`, `cursor,codex`, `all`).
        #[arg(long)]
        add_mcp: Option<String>,
        /// Run guided setup diagnostics and remediation summary.
        #[arg(long)]
        guided: bool,
    },
    /// Manage local ONNX vision models (`status` | `download` | `verify` | `clear`).
    Models(ModelsArgs),
    /// Manage persistent CLI configuration (`show` | `path` | `init` | `get` | `set` | `unset`, `0600` TOML).
    Config(ConfigArgs),
    /// Evaluate a deterministic TaskEval JSON spec against live device state, or run an offline benchmark suite (read-only).
    Eval {
        /// TaskEval JSON spec (`{"task_id":"...","assertions":[...]}`).
        #[arg(long)]
        spec: Option<String>,
        /// Offline benchmark suite adapter (`androidworld|mobileworld|mobilesafetybench|bmoca`).
        #[arg(long)]
        suite: Option<String>,
        #[arg(long)]
        display_id: Option<u32>,
        /// Optional JUnit XML output path (for `--suite`).
        #[arg(long)]
        junit_out: Option<PathBuf>,
    },
    /// Pull a remote Android file to a local 0600 path (read-only).
    Pull {
        remote_path: String,
        local_path: PathBuf,
        #[arg(long)]
        overwrite: bool,
    },
    /// Push a local file onto Android under a safe remote directory (--allow-control).
    Push {
        local_path: String,
        remote_path: String,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Execute a generic policy-checked Android action (--allow-control).
    Act(Box<ActArgs>),
    /// Tap coordinates (`x y`), `@eN` ref, or AX selector (--allow-control).
    Tap {
        #[arg(required = true)]
        targets: Vec<String>,
        #[arg(long, default_value = "pixel")]
        coord_space: String,
        #[arg(long)]
        long: bool,
        #[arg(long)]
        double: bool,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        observation_id: Option<String>,
        #[arg(long)]
        request_id: Option<String>,
        #[arg(long)]
        confirm_risky: bool,
        #[arg(
            long,
            default_value_t = true,
            num_args = 0..=1,
            default_missing_value = "true",
            action = clap::ArgAction::Set
        )]
        call_guard: bool,
        #[arg(long)]
        banner_guard: bool,
        #[arg(long)]
        observe_after: bool,
        #[arg(long)]
        som: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Swipe by direction (up|down|left|right|back|home_bar) or `x1 y1 x2 y2` (--allow-control).
    Swipe {
        #[arg(required = true)]
        swipe_args: Vec<String>,
        #[arg(long, default_value = "pixel")]
        coord_space: String,
        #[arg(long, default_value_t = 0.35)]
        duration: f64,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Draw a continuous multi-point freehand stroke (`--points`) or W3C SVG path (`--svg-path`) via batched Helper DEX TouchPlan (--allow-control).
    Stroke {
        /// JSON array of waypoints: `[[x1,y1],[x2,y2],...]` or `[{"x":...,"y":...},...]`.
        #[arg(long)]
        points: Option<String>,
        /// W3C SVG path `d` string (`M/L/H/V/C/S/Q/T/A/Z`) flattened and drawn as batched strokes.
        #[arg(long)]
        svg_path: Option<String>,
        /// X origin / offset for `--svg-path`.
        #[arg(long)]
        x: Option<f64>,
        /// Y origin / offset for `--svg-path`.
        #[arg(long)]
        y: Option<f64>,
        /// Target bounding-box width for `--svg-path` (aspect-preserving fit with `--x`, `--y`, `--height`).
        #[arg(long)]
        width: Option<u32>,
        /// Target bounding-box height for `--svg-path` (aspect-preserving fit with `--x`, `--y`, `--width`).
        #[arg(long)]
        height: Option<u32>,
        /// Uniform scale factor for `--svg-path` when `--width`/`--height` are omitted.
        #[arg(long)]
        scale: Option<f64>,
        /// Pause between consecutive strokes in milliseconds when drawing multi-subpath `--svg-path` (default: 20).
        #[arg(long)]
        gap_ms: Option<u64>,
        #[arg(long, default_value = "pixel")]
        coord_space: String,
        #[arg(long)]
        duration: Option<f64>,
        #[arg(long)]
        steps: Option<usize>,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Scroll up/down/left/right, optionally `--until <selector>` (--allow-control).
    Scroll {
        #[arg(default_value = "down")]
        direction: String,
        #[arg(long)]
        until: Option<String>,
        #[arg(long, default_value_t = 8)]
        max: usize,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Multi-touch pinch/zoom gesture around center `(x, y)` (--allow-control).
    Pinch {
        /// Scale factor (`> 1.0` zoom in / spread, `< 1.0` zoom out / pinch).
        #[arg(long, default_value_t = 2.0)]
        scale: f64,
        #[arg(long)]
        x: Option<f64>,
        #[arg(long)]
        y: Option<f64>,
        #[arg(long, default_value = "pixel")]
        coord_space: String,
        #[arg(long, default_value_t = 0.35)]
        duration: f64,
        #[arg(long, default_value_t = 12)]
        steps: usize,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Manage headless non-secure VirtualDisplay (create|capture|handoff|park|unpark|destroy|list; Android 10+).
    Vdisplay {
        /// Operation: create, capture, handoff, park, unpark, destroy, or list.
        op: String,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long, default_value_t = 1080)]
        width: u32,
        #[arg(long, default_value_t = 1920)]
        height: u32,
        #[arg(long, default_value_t = 320)]
        dpi: u32,
        /// With `create`: auto-launch this package onto the newly created display.
        #[arg(long)]
        package: Option<String>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// IME-safe Korean/Unicode text entry with clipboard save/restore (--allow-control).
    Type {
        text: String,
        #[arg(long, alias = "method", default_value = "auto")]
        type_method: String,
        #[arg(long)]
        clear: bool,
        #[arg(long)]
        submit: bool,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Tap a target (`@eN` or selector) and type Korean/Unicode text (--allow-control).
    Fill {
        target: String,
        text: String,
        #[arg(long, alias = "method", default_value = "auto")]
        type_method: String,
        #[arg(long)]
        clear: bool,
        #[arg(long)]
        submit: bool,
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        confirm_risky: bool,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Type a stored secret (by alias) into a target field; the value is never printed, logged or journaled (--allow-control).
    FillSecret {
        /// Secret alias resolved host-side by the configured secret provider.
        #[arg(long)]
        alias: String,
        /// Explicit secret provider (in_memory, env, keychain, cli_vault).
        #[arg(long)]
        provider: Option<String>,
        /// Foreground package allowlist (exact name, or prefix ending with `.`); repeatable.
        #[arg(long = "allowed-package")]
        allowed_package: Vec<String>,
        /// Permit any foreground package not restricted by user-configured `AGENT_ANDROID_BLOCKED_PACKAGES`.
        #[arg(long)]
        allow_any_non_sensitive: bool,
        /// Target element ref (e.g. `@e3`).
        #[arg(long = "ref")]
        target_ref: Option<String>,
        #[arg(long)]
        selector: Option<String>,
        #[arg(long)]
        x: Option<f64>,
        #[arg(long)]
        y: Option<f64>,
        #[arg(long)]
        clear: bool,
        #[arg(long)]
        submit: bool,
        #[arg(long)]
        observation_id: Option<String>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Send a named key or modifier combo (enter, backspace, ctrl+a, ...) (--allow-control).
    Key {
        key: String,
        #[arg(long, default_value_t = 1)]
        count: u32,
        #[arg(long, default_value_t = 0.03)]
        hold: f64,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Press a hardware/navigation button (--allow-control).
    Button {
        button: String,
        #[arg(long, default_value_t = 0.04)]
        hold: f64,
        #[arg(long)]
        display_id: Option<u32>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Press Android Home button (--allow-control).
    Home {
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Press Android Back button (--allow-control).
    Back {
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Rotate display orientation (portrait|landscape|left|right) (--allow-control).
    Rotate {
        direction: String,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Launch an Android package, activity component, or URI (--allow-control).
    #[command(alias = "open")]
    Launch {
        package: Option<String>,
        #[arg(long)]
        uri: Option<String>,
        #[arg(long)]
        component: Option<String>,
        #[arg(long, alias = "restart")]
        kill_existing: bool,
        #[arg(long)]
        clear_task: bool,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long)]
        confirm_risky: bool,
        #[arg(long)]
        observe_after: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Force-stop an Android package (--allow-control).
    Terminate {
        package: String,
        #[arg(long)]
        confirm_risky: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Execute a JSON batch of steps (halts immediately on outcome=='unknown').
    Batch {
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        steps: Option<String>,
        #[arg(long)]
        args: Option<String>,
        #[arg(long)]
        continue_on_error: bool,
        #[arg(long)]
        observe_after: bool,
        #[arg(long)]
        som: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Poll until text/selector/screen-change/composable condition matches or timeout expires (exit 4).
    Wait {
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        gone_text: Option<String>,
        #[arg(long)]
        selector: Option<String>,
        #[arg(long)]
        screen_changed: bool,
        #[arg(long)]
        since_observation_id: Option<String>,
        /// Composable JSON postcondition AST (`{"all":[...]}`, `{"any":[...]}`, `{"not":...}`).
        #[arg(long)]
        condition: Option<String>,
        #[arg(long)]
        display_id: Option<u32>,
        #[arg(long, default_value_t = 15.0)]
        timeout: f64,
        #[arg(long, default_value_t = 0.4)]
        interval: f64,
    },
    /// Hand off Keyguard/BiometricPrompt/FLAG_SECURE screen to human owner and wait for completion.
    WaitAuth {
        #[arg(long)]
        until_unlocked: bool,
        #[arg(long, default_value_t = 120.0)]
        timeout: f64,
        #[arg(long, default_value_t = 0.6)]
        interval: f64,
        #[arg(long, default_value_t = 1.0)]
        settle: f64,
        /// Also require this text to be visible before the human handoff counts as complete.
        #[arg(long)]
        expect_text: Option<String>,
        /// Also require this selector DSL query to match before the handoff counts as complete.
        #[arg(long)]
        expect_selector: Option<String>,
    },
    /// Zero-screenshot readiness wait (control_lock free, unlocked, unpaused, outside sensitive apps).
    WaitReady {
        #[arg(long)]
        gone_package: Option<String>,
        #[arg(long)]
        auto_acquire: bool,
        #[arg(long)]
        owner: Option<String>,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long)]
        ttl: Option<u64>,
        #[arg(long, default_value_t = 300.0)]
        timeout: f64,
        #[arg(long, default_value_t = 0.5)]
        interval: f64,
        /// Optional fencing `control_epoch` checked against the active `control_lock` lease.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Manually stop AI control mutations and release active inputs (run `agent-android resume` or `stop --clear` to restore).
    Stop {
        /// Reason recorded with the manual stop (required when `--dangerously-allow-agent-stop` is passed).
        #[arg(long)]
        reason: Option<String>,
        /// Clear an active manual stop and any legacy lock files (equivalent to `agent-android resume`).
        #[arg(long)]
        clear: bool,
        /// Required (together with `--reason`) when an AI agent or non-interactive shell intentionally latches a persistent human-only stop (cannot be self-resumed).
        #[arg(long, conflicts_with = "clear")]
        dangerously_allow_agent_stop: bool,
    },
    /// Legacy alias for `stop`: pause AI mutations and release active inputs for human takeover.
    Pause {
        /// Reason recorded with the manual stop (required when `--dangerously-allow-agent-stop` is passed).
        #[arg(long)]
        reason: Option<String>,
        /// Required (together with `--reason`) when an AI agent or non-interactive shell intentionally latches a persistent human-only stop (cannot be self-resumed).
        #[arg(long)]
        dangerously_allow_agent_stop: bool,
    },
    /// Resume AI control mutations (local operator terminal ONLY; clears manual stop and any legacy locks).
    Resume,
    /// Trigger Emergency Stop (pauses AI, releases control_lock & active inputs), inspect status, or operator-clear (--clear).
    Estop {
        /// Human-readable reason when triggering E-STOP (required when `--dangerously-allow-agent-stop` is passed).
        #[arg(long)]
        reason: Option<String>,
        /// Inspect current E-STOP status instead of triggering.
        #[arg(long)]
        status: bool,
        /// Operator-only local terminal clear of estop.json (requires interactive TTY + confirmation + process-lineage check).
        #[arg(long)]
        clear: bool,
        /// Required (together with `--reason`) when an AI agent or non-interactive shell intentionally triggers a persistent human-only E-STOP (cannot be self-cleared).
        #[arg(long, conflicts_with_all = ["clear", "status"])]
        dangerously_allow_agent_stop: bool,
    },
    /// Inspect or operator-clear persistent HID input quarantine (`status` | `clear`).
    Quarantine {
        /// Operation: status | clear (`clear` is local operator terminal ONLY).
        #[arg(default_value = "status")]
        action: String,
    },
    /// Queue human-in-the-loop steering guidance for the next agent `act` or `observe`.
    Say {
        /// Guidance message to surface as `human_said` on the next agent step.
        text: String,
    },
    /// Local operator-only human approval cards: list | approve | deny | takeover (never exposed over MCP).
    Approvals {
        /// Operation: list | approve | deny | takeover.
        #[arg(default_value = "list")]
        action: String,
        /// Approval card ID (required for approve | deny | takeover).
        card_id: Option<String>,
        /// Target Android package to bind into the issued `ApprovalReceipt` when approving.
        #[arg(long)]
        package: Option<String>,
        /// Control epoch to bind into the issued `ApprovalReceipt` when approving.
        #[arg(long, default_value_t = 0)]
        epoch: u64,
    },
    /// Exclusive multi-worker control lock: status | acquire | renew (extend TTL, same control_epoch) | preempt (take over an expired/stale lock with a fresh control_epoch) | release | wait.
    Lock {
        #[arg(default_value = "status")]
        operation: String,
        #[arg(long)]
        owner: Option<String>,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long)]
        ttl: Option<u64>,
        #[arg(long)]
        auto_acquire: bool,
        #[arg(long)]
        end_keep_awake: bool,
        #[arg(long, default_value_t = 300.0)]
        timeout: f64,
    },
    /// Manage the persistent cross-platform daemon (0600 Unix socket / Windows Named Pipe).
    Daemon {
        #[arg(default_value = "status")]
        action: String,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Enforce `SO_PEERCRED` operator UID on accepted Unix socket connections (`daemon start`).
        #[arg(long, env = "AGENT_ANDROID_OPERATOR_UID")]
        operator_uid: Option<u32>,
    },
    /// Run embedded QuickJS Code Mode script (`android.*` / `phone.*` SDK).
    Script {
        #[arg(long)]
        code: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        list: bool,
        #[arg(long)]
        show: Option<String>,
        #[arg(long, alias = "args-json")]
        args: Option<String>,
        #[arg(long, alias = "timeout-s", default_value_t = 30.0)]
        timeout: f64,
    },
    /// Pair Android 11+ Wireless Debugging (`adb pair <ip>:<port> <code>`).
    PairWifi {
        host_port: String,
        pairing_code: String,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Connect, disconnect, list, or remove saved Wireless ADB endpoints.
    Connect {
        #[arg(default_value = "list")]
        action: String,
        target: Option<String>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Inspect or switch Android Do Not Disturb.
    Dnd {
        #[arg(default_value = "status")]
        action: String,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Capture and cursor-read Android system logcat.
    Logcat {
        #[arg(default_value = "status")]
        action: String,
        #[arg(long)]
        pid: Option<u32>,
        #[arg(long)]
        tag: Vec<String>,
        #[arg(long)]
        level: Option<String>,
        #[arg(long)]
        grep: Option<String>,
        #[arg(long, default_value_t = 0)]
        after: u64,
        #[arg(long, default_value_t = 200)]
        max: usize,
        /// Return the NEWEST `--max` matching lines instead of the oldest after `--after`.
        #[arg(long)]
        tail: bool,
        #[arg(short, long)]
        output: Option<String>,
    },
    /// Record Android screen to an owner-only 0600 MP4 file.
    Record {
        #[arg(default_value = "status")]
        action: String,
        #[arg(short, long)]
        output: Option<String>,
        #[arg(long, default_value_t = 180.0)]
        max_seconds: f64,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Collect a secret-redacted 0600 diagnostic JSON bundle.
    Diagnose {
        #[arg(long)]
        device: bool,
        #[arg(short, long)]
        output: Option<String>,
        /// Also render a self-contained redacted HTML report (default path: `diagnose_<ts>.html` in the runtime dir).
        #[arg(long)]
        html: bool,
        /// Explicit HTML report path (implies `--html`).
        #[arg(long)]
        html_out: Option<String>,
        /// Also render an interactive step-replay timeline HTML (default path: `timeline_<ts>.html` in the runtime dir).
        #[arg(long)]
        timeline: bool,
        /// Explicit interactive timeline HTML report path.
        #[arg(long)]
        timeline_out: Option<String>,
        /// Export an OTLP/JSON `resourceSpans` trace file (`0600`).
        #[arg(long)]
        otel_out: Option<String>,
    },
    /// Run deterministic offline benchmarks, adversarial safety bench, or latency regression gates.
    Bench {
        /// Suite: eval | corpus | safety | latency | all.
        suite: String,
        /// Filter `corpus` tasks by category (e.g. contacts, clock, finance_ledger, cross_app).
        #[arg(long)]
        category: Option<String>,
        /// Sample iterations for `bench latency` (default: 20).
        #[arg(long, default_value_t = 20)]
        iterations: usize,
        /// Absolute p95 latency budget in ms for `bench latency`.
        #[arg(long)]
        max_p95_ms: Option<f64>,
        /// Baseline p95 latency in ms for relative regression gate in `bench latency`.
        #[arg(long)]
        baseline_p95_ms: Option<f64>,
        /// Maximum allowed relative p95 regression percentage (default: 20.0).
        #[arg(long, default_value_t = 20.0)]
        max_regression_pct: f64,
        /// Write a `0600` JUnit XML report.
        #[arg(long)]
        junit_out: Option<PathBuf>,
        /// Render summary as Markdown instead of JSON.
        #[arg(long)]
        markdown: bool,
    },
    /// Parse and execute Maestro-compatible YAML/JSON flows.
    Flow {
        #[command(subcommand)]
        action: FlowCommands,
    },
    /// Strictly opt-in, PII-redacted VLM visual assertion (`--allow-vlm` + env config required).
    AssertVisual {
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        allow_vlm: bool,
    },
    /// Strictly opt-in, PII-redacted VLM visual query (`--allow-vlm` + env config required).
    QueryVisual {
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        allow_vlm: bool,
    },
    /// Strictly opt-in, PII-redacted VLM visual grounding / aiAct (`--allow-vlm`; `--execute` requires `--allow-control`).
    #[command(alias = "ai-act")]
    GroundVisual {
        #[arg(long)]
        goal: String,
        #[arg(long)]
        allow_vlm: bool,
        /// Execute the grounded action via `act()` (requires `--allow-control`).
        #[arg(long)]
        execute: bool,
        #[arg(long)]
        confirm_risky: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Capture device audio (honest AUDIO_UNSUPPORTED on API < 30) and optionally transcribe locally.
    Audio {
        #[arg(long, default_value_t = 2000)]
        duration_ms: u64,
        #[arg(long)]
        transcribe: bool,
        /// Optional audio source (`mic` | `playback`).
        #[arg(long)]
        source: Option<String>,
    },
    /// Probe USB AOAv2 OTG devices (`probe`, read-only) or inject HID input (`start_accessory`/`key`/`mouse`/`abs_touch`/`tap`, --allow-control).
    Otg {
        /// Action: probe | start_accessory | key | mouse | abs_touch | tap.
        action: String,
        #[arg(long)]
        text: Option<String>,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        dx: i8,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        dy: i8,
        #[arg(long, default_value_t = 0)]
        buttons: u8,
        /// Absolute X coordinate (`0..=32767`) for `abs_touch`/`tap`.
        #[arg(long)]
        x: Option<u16>,
        /// Absolute Y coordinate (`0..=32767`) for `abs_touch`/`tap`.
        #[arg(long)]
        y: Option<u16>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Execute a declarative multi-engine Vision DAG JSON file against redacted screen state.
    VisionDag {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        entry: Option<String>,
        #[arg(long, default_value_t = 16)]
        max_steps: usize,
        /// Run multi-frame reactive action/interrupt loop (requires `--allow-control`).
        #[arg(long)]
        execute: bool,
        #[arg(long)]
        confirm_risky: bool,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Run `status`, `qa`, or `flow` across multiple Android devices in parallel.
    Fleet {
        /// Operation: status | qa | flow.
        action: String,
        /// Comma-separated target serials (repeatable).
        #[arg(long, value_delimiter = ',')]
        serials: Vec<String>,
        /// Target all currently connected devices (`adb devices`).
        #[arg(long)]
        all_devices: bool,
        /// Maximum parallel device workers (default: 4).
        #[arg(long, default_value_t = 4)]
        max_concurrency: usize,
        /// Abort remaining devices on first device failure.
        #[arg(long)]
        fail_fast: bool,
        /// Flow YAML/JSON file (required for `fleet flow`).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Flow variable substitution `KEY=VAL` (repeatable, for `fleet flow`).
        #[arg(long = "var", value_name = "KEY=VAL")]
        vars: Vec<String>,
        /// Write a `0600` JUnit XML fleet report.
        #[arg(long)]
        junit_out: Option<PathBuf>,
        /// Fencing `control_epoch` for `fleet flow`.
        #[arg(long)]
        control_epoch: Option<u64>,
    },
    /// Multi-device `--canvas` orchestrator (`observe` | `act` | `status`) with auto-tiling and failure isolation.
    Canvas(Box<CanvasArgs>),
    /// Launch an interactive pure-Rust REPL (`status`, `observe`, `act`, `flow`, `qa`, `bench`, ...).
    Repl,
    /// Register agent-android-mcp in MCP client config(s) (claude, claude-code, claude-desktop, cursor, codex, antigravity, openclaw, or all).
    AddMcp {
        /// Target client(s): claude | claude-code | claude-desktop | cursor | codex | antigravity | openclaw | all (comma-separated allowed).
        client: String,
        /// Explicit config file (overrides the client's default location).
        #[arg(long)]
        config_path: Option<PathBuf>,
        /// Project directory for project-scoped MCP configs (e.g. Claude Code `.mcp.json`).
        #[arg(long)]
        project_dir: Option<PathBuf>,
        /// MCP server executable (default: sibling `agent-android-mcp`, else `PATH`).
        #[arg(long, alias = "binary")]
        binary_path: Option<String>,
        /// MCP tool profile: full (41 tools) or compact (5 tools).
        #[arg(long, default_value = "full")]
        profile: String,
        /// Shorthand for `--profile compact` (5-tool MCP profile).
        #[arg(long)]
        compact: bool,
        /// Register Streamable HTTP MCP URL (`http://` or `https://`) instead of stdio.
        #[arg(long = "http")]
        http_url: Option<String>,
        /// Optional Bearer token written into Authorization header for `--http` mode.
        #[arg(long)]
        bearer_token: Option<String>,
        /// Remove only the agent-android entry.
        #[arg(long)]
        remove: bool,
    },
    /// Serve the loopback-only interactive Studio / live mirror viewer (`studio` alias) with AX/SoM overlay, privacy curtain, and takeover.
    #[command(alias = "studio")]
    ServeMirror {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port (0 = ephemeral).
        #[arg(long, default_value_t = 0)]
        port: u16,
        /// Optional combined loopback bind address (`127.0.0.1:8787` or `[::1]:8787`), overriding `--host`/`--port`.
        #[arg(long)]
        bind: Option<String>,
        #[arg(long, default_value_t = 2.0)]
        fps: f64,
        /// Longest edge of streamed JPEG frames.
        #[arg(long, default_value_t = 960)]
        max_dim: u32,
        /// JPEG quality (10..=100).
        #[arg(long, default_value_t = 75)]
        quality: u8,
        /// Attach VOXL MPA `MpaVideoBridge` so `/ws/video` serves WebCodecs encoded frames.
        #[arg(long)]
        video_stream: bool,
        /// Codec for `/ws/video` (`h264` | `h265` | `av1`).
        #[arg(long, default_value = "h264")]
        video_codec: String,
    },
    /// Generate shell completion script (`bash` | `zsh` | `fish` | `powershell`).
    Completions {
        /// Target shell (`bash`, `zsh`, `fish`, or `powershell`).
        #[arg(value_parser = ["bash", "zsh", "fish", "powershell"])]
        shell: String,
    },
    /// Check for or install prebuilt `agent-android` updates from GitHub Releases (SHA256-verified).
    Upgrade {
        /// Only check if a newer version is available without modifying binaries.
        #[arg(long)]
        check: bool,
        /// Optional explicit target release tag (e.g. `v0.10.12`).
        #[arg(long)]
        version: Option<String>,
        /// Optional destination directory (defaults to current executable directory).
        #[arg(long)]
        install_dir: Option<PathBuf>,
    },
    /// Build or launch an authenticated remote connector tunnel (`tailscale` | `cloudflare`) to a loopback port.
    Share {
        /// Remote connector provider (`tailscale` | `cloudflare`).
        #[arg(long, default_value = "tailscale", value_parser = ["tailscale", "cloudflare"])]
        provider: String,
        /// Local loopback port to expose (e.g. HTTP MCP or Studio port).
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Loopback host to forward (only `127.0.0.1`, `::1`, `localhost` permitted).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Preview the exact remote connector command and security checklist without starting a tunnel.
        #[arg(long)]
        dry_run: bool,
    },
    /// Launch the MCP JSON-RPC 2.0 server (stdio or hardened loopback --http).
    Mcp {
        #[arg(long, default_value = "android_")]
        tool_prefix: String,
        #[arg(long)]
        tools: Option<String>,
        /// Target JSON Schema profile: strict_mcp, openai, anthropic, gemini (default), deepseek, openapi.
        #[arg(long, default_value = "gemini")]
        schema_profile: String,
        /// MCP tool profile: full (41 tools, default) or compact (5 tools).
        #[arg(long, default_value = "full", env = "AGENT_ANDROID_MCP_PROFILE")]
        profile: String,
        #[arg(long)]
        http: bool,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Enable opt-in OAuth 2.1 + PKCE S256 endpoints alongside static Bearer auth for --http.
        #[arg(long)]
        enable_oauth: bool,
    },
    /// Manage opt-in lock-scoped trajectory sessions (`status`, `list`, `annotate`, `attach-transcript`).
    Trajectory(Box<TrajectoryArgs>),
}

#[derive(Debug, Subcommand)]
enum FlowCommands {
    /// Execute a Maestro-compatible YAML or JSON flow file.
    Run {
        file: PathBuf,
        #[arg(long = "var", value_name = "KEY=VAL")]
        vars: Vec<String>,
        #[arg(long)]
        junit_out: Option<PathBuf>,
        /// Fencing `control_epoch` from `lock acquire|renew|preempt`; stale epochs fail with EPOCH_MISMATCH.
        #[arg(long)]
        control_epoch: Option<u64>,
        #[arg(long)]
        confirm_risky: bool,
        /// Enable 3-tier local self-healing (exact -> .cache.yaml semantic cache -> fuzzy AX).
        #[arg(long)]
        heal: bool,
        /// Optional `.cache.yaml` sidecar path for `--heal` (defaults to `<flow>.cache.yaml`).
        #[arg(long = "locator-cache")]
        locator_cache: Option<PathBuf>,
    },
}

fn parse_region(raw: &str) -> CoreResult<RegionCrop> {
    let nums: Vec<u32> = raw
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Invalid --region '{raw}' (expected x,y,w,h)"),
            )
        })?;
    if nums.len() != 4 {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid --region '{raw}' (expected 4 comma-separated integers x,y,w,h)"),
        ));
    }
    Ok(RegionCrop {
        x: nums[0],
        y: nums[1],
        width: nums[2],
        height: nums[3],
    })
}

fn emit_output(cmd_name: &str, payload: &Value, pretty: bool, human: bool, lang: &str) {
    if human {
        println!("{}", format_human(cmd_name, payload, lang));
    } else if pretty {
        println!(
            "{}",
            serde_json::to_string_pretty(payload).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "{}",
            serde_json::to_string(payload).unwrap_or_else(|_| "{}".into())
        );
    }
}

/// Ultra-fast path for `agent-android --version` / `-V` before Clap constructs the
/// 78-subcommand parser tree or Tokio initializes any runtime threads.
fn try_fast_version_exit() -> Option<i32> {
    let mut args = std::env::args_os();
    let _argv0 = args.next()?;
    let first = args.next()?;
    if args.next().is_some() {
        return None;
    }
    if first == "--version" || first == "-V" {
        println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        return Some(EXIT_OK);
    }
    None
}

fn init_tracing_once() {
    static INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .try_init();
    });
}

/// Lazily build and cache Clap's `Cli::command()` metadata (used by `completions`).
fn cached_cli_command() -> &'static clap::Command {
    static CMD: std::sync::OnceLock<clap::Command> = std::sync::OnceLock::new();
    CMD.get_or_init(|| {
        #[cfg(any(debug_assertions, windows))]
        {
            std::thread::Builder::new()
                .name("agent-android-cmd".into())
                .stack_size(16 * 1024 * 1024)
                .spawn(Cli::command)
                .and_then(|h| {
                    h.join()
                        .map_err(|_| std::io::Error::other("Cli::command panicked"))
                })
                .unwrap_or_else(|_| Cli::command())
        }
        #[cfg(not(any(debug_assertions, windows)))]
        {
            Cli::command()
        }
    })
}

/// Parse argv directly on Linux/macOS release builds (avoiding a 16 MiB stack thread spawn on
/// every CLI invocation); keep the dedicated large-stack thread for unoptimized debug builds
/// and Windows (where the default main-thread stack is 1 MiB).
fn parse_cli_args() -> Cli {
    #[cfg(any(debug_assertions, windows))]
    {
        std::thread::Builder::new()
            .name("agent-android-argv".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(Cli::parse)
            .and_then(|h| {
                h.join()
                    .map_err(|_| std::io::Error::other("argv parser panicked"))
            })
            .unwrap_or_else(|_| Cli::parse())
    }
    #[cfg(not(any(debug_assertions, windows)))]
    {
        Cli::parse()
    }
}

fn needs_multi_thread_runtime(cmd: &Commands) -> bool {
    match cmd {
        Commands::Daemon { .. }
        | Commands::Mcp { .. }
        | Commands::ServeMirror { .. }
        | Commands::Fleet { .. }
        | Commands::Canvas(_)
        | Commands::Repl
        | Commands::Flow { .. }
        | Commands::Bench { .. }
        | Commands::Record { .. }
        | Commands::Logcat { .. }
        | Commands::Qa { .. } => true,
        Commands::Observe(a) | Commands::Snapshot(a) => a.canvas,
        _ => false,
    }
}

fn build_tokio_runtime(cmd: &Commands) -> tokio::runtime::Runtime {
    let mut builder = if needs_multi_thread_runtime(cmd) {
        tokio::runtime::Builder::new_multi_thread()
    } else {
        tokio::runtime::Builder::new_current_thread()
    };
    builder
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime")
}

struct PreparedCli {
    cfg_path: PathBuf,
    user_cfg: config_file::UserConfig,
}

fn prepare_cli_defaults(cli: &mut Cli) -> PreparedCli {
    if cli.serial.is_none() {
        cli.serial = cli.device_serial.take();
    }
    let cfg_path = config_file::default_config_path();
    let user_cfg = config_file::load_config_at(&cfg_path).unwrap_or_default();
    if cli.serial.is_none() {
        cli.serial = user_cfg.serial.clone();
    }
    if cli.lang.is_none() {
        cli.lang = user_cfg.lang.clone();
    }
    if !cli.direct_adb && user_cfg.direct_adb_enabled() {
        cli.direct_adb = true;
    }
    PreparedCli { cfg_path, user_cfg }
}

/// Pure-synchronous CLI fast-path (runs before any Tokio runtime is constructed).
fn try_run_sync_cli(cli: &Cli, prepared: &PreparedCli) -> Option<i32> {
    let cmd_name = human_command_name(&cli.command);
    if let Some(ref raw_policy) = cli.lock_policy
        && agent_android_core::LockPolicy::parse(raw_policy).is_none()
    {
        let err = CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported --lock-policy {raw_policy:?} (expected auto|strict|advisory)"),
        );
        return Some(finish_result(cmd_name, Err(err), cli));
    }

    match &cli.command {
        Commands::Config(cfg_args) => {
            let res = run_config_command(&prepared.cfg_path, cfg_args);
            Some(finish_result("config", res, cli))
        }
        Commands::Schema {
            tool_prefix,
            schema_profile,
        } => match SchemaProfile::parse(schema_profile) {
            Ok(profile) => {
                let catalog = cached_compiled_tool_catalog(
                    tool_prefix,
                    cli.allow_control,
                    profile,
                    ToolProfile::Full,
                );
                let violations = validate_catalog(&catalog.tools, profile);
                let payload = json!({
                    "ok": violations.is_empty(),
                    "outcome": "done",
                    "version": env!("CARGO_PKG_VERSION"),
                    "tool_prefix": tool_prefix,
                    "schema_profile": profile.as_str(),
                    "tool_count": catalog.tools.len(),
                    "violations": violations,
                    "tools": &catalog.tools,
                });
                emit_output(
                    "schema",
                    &payload,
                    cli.pretty,
                    cli.human,
                    cli.effective_lang(),
                );
                Some(if violations.is_empty() {
                    EXIT_OK
                } else {
                    EXIT_FAILED
                })
            }
            Err(msg) => {
                let err = CoreError::coded("INVALID_PARAMS", msg);
                emit_output(
                    "schema",
                    &err.to_json_envelope(),
                    cli.pretty,
                    cli.human,
                    cli.effective_lang(),
                );
                Some(err.exit_code())
            }
        },
        Commands::Completions { shell } => match generate_shell_completions(shell) {
            Ok(script) => {
                print!("{script}");
                Some(EXIT_OK)
            }
            Err(err) => Some(finish_result("completions", Err(err), cli)),
        },
        Commands::Upgrade {
            check,
            version,
            install_dir,
        } => {
            let res =
                run_upgrade_command(*check, version.as_deref(), install_dir.as_deref(), cli.mock);
            Some(finish_result("upgrade", res, cli))
        }
        Commands::Share {
            provider,
            port,
            host,
            dry_run,
        } => {
            let res = run_share_command(provider, host, *port, *dry_run || cli.dry_run);
            Some(finish_result("share", res, cli))
        }
        Commands::AddMcp {
            client,
            config_path,
            project_dir,
            binary_path,
            profile,
            compact,
            http_url,
            bearer_token,
            remove,
        } => {
            let effective_profile = if *compact {
                "compact"
            } else {
                profile.as_str()
            };
            let res = run_add_mcp_v2(
                client,
                config_path.clone(),
                project_dir.clone(),
                binary_path.clone(),
                cli.allow_control,
                effective_profile,
                http_url.clone(),
                bearer_token.clone(),
                cli.dry_run,
                *remove,
            );
            Some(finish_result("add-mcp", res, cli))
        }
        _ => None,
    }
}

fn main() {
    if let Some(exit_code) = try_fast_version_exit() {
        std::process::exit(exit_code);
    }

    let mut cli = parse_cli_args();
    if std::env::var_os("RUST_LOG").is_some() {
        init_tracing_once();
    }

    let prepared = prepare_cli_defaults(&mut cli);
    if let Some(exit_code) = try_run_sync_cli(&cli, &prepared) {
        std::process::exit(exit_code);
    }

    init_tracing_once();
    let rt = build_tokio_runtime(&cli.command);
    let exit_code = rt.block_on(run_cli_prepared(cli, prepared));
    std::process::exit(exit_code);
}

/// Map every CLI subcommand to its canonical `--human` formatter command name so all
/// EN/KO formatters (`status`, `observe`, `doctor`, `devices`, `act`, `wait*`, `flow`, `diagnose`)
/// execute cleanly instead of falling through to a generic `"command"` label.
fn human_command_name(cmd: &Commands) -> &'static str {
    match cmd {
        Commands::Status => "status",
        Commands::Observe(_) | Commands::Snapshot(_) => "observe",
        Commands::Doctor { .. } => "doctor",
        Commands::Devices { .. } => "devices",
        Commands::Act(_)
        | Commands::Tap { .. }
        | Commands::Swipe { .. }
        | Commands::Stroke { .. }
        | Commands::Scroll { .. }
        | Commands::Pinch { .. }
        | Commands::Type { .. }
        | Commands::Fill { .. }
        | Commands::FillSecret { .. }
        | Commands::Key { .. }
        | Commands::Button { .. }
        | Commands::Home { .. }
        | Commands::Back { .. }
        | Commands::Rotate { .. }
        | Commands::Launch { .. }
        | Commands::Terminate { .. }
        | Commands::DisplayPower { .. }
        | Commands::Pull { .. }
        | Commands::Push { .. } => "act",
        Commands::Wait { .. } => "wait",
        Commands::WaitReady { .. } => "wait_ready",
        Commands::WaitAuth { .. } => "wait_auth",
        Commands::Flow { .. } => "flow",
        Commands::Diagnose { .. } => "diagnose",
        Commands::Capabilities => "capabilities",
        Commands::Schema { .. } => "schema",
        Commands::Apps { .. } => "apps",
        Commands::Icons => "icons",
        Commands::Screenshot { .. } => "screenshot",
        Commands::Cameras => "cameras",
        Commands::Read { .. } => "read",
        Commands::Ax { .. } => "ax",
        Commands::Find { .. } => "find",
        Commands::FindVisual { .. } => "find_visual",
        Commands::Qa { .. } => "qa",
        Commands::Setup { .. } => "setup",
        Commands::Models(_) => "models",
        Commands::Config(_) => "config",
        Commands::Eval { .. } => "eval",
        Commands::Vdisplay { .. } => "vdisplay",
        Commands::Batch { .. } => "batch",
        Commands::Stop { .. } => "stop",
        Commands::Pause { .. } => "pause",
        Commands::Resume => "resume",
        Commands::Estop { .. } => "estop",
        Commands::Quarantine { .. } => "quarantine",
        Commands::Say { .. } => "say",
        Commands::Approvals { .. } => "approvals",
        Commands::Lock { .. } => "lock",
        Commands::Daemon { .. } => "daemon",
        Commands::Script { .. } => "script",
        Commands::PairWifi { .. } => "pair_wifi",
        Commands::Connect { .. } => "connect",
        Commands::Dnd { .. } => "dnd",
        Commands::Logcat { .. } => "logcat",
        Commands::Record { .. } => "record",
        Commands::Bench { .. } => "bench",
        Commands::AssertVisual { .. } => "assert_visual",
        Commands::QueryVisual { .. } => "query_visual",
        Commands::GroundVisual { .. } => "ground_visual",
        Commands::Audio { .. } => "audio",
        Commands::Otg { .. } => "otg",
        Commands::VisionDag { .. } => "vision_dag",
        Commands::Fleet { .. } => "fleet",
        Commands::Canvas(_) => "canvas",
        Commands::Repl => "repl",
        Commands::AddMcp { .. } => "add_mcp",
        Commands::ServeMirror { .. } => "serve_mirror",
        Commands::Completions { .. } => "completions",
        Commands::Upgrade { .. } => "upgrade",
        Commands::Share { .. } => "share",
        Commands::Mcp { .. } => "mcp",
        Commands::Trajectory(_) => "trajectory",
    }
}

#[allow(dead_code)]
async fn run_cli(mut cli: Cli) -> i32 {
    let prepared = prepare_cli_defaults(&mut cli);
    if let Some(exit_code) = try_run_sync_cli(&cli, &prepared) {
        return exit_code;
    }
    run_cli_prepared(cli, prepared).await
}

async fn run_cli_prepared(cli: Cli, prepared: PreparedCli) -> i32 {
    let cmd_name = human_command_name(&cli.command);
    let user_cfg = prepared.user_cfg;

    // Fast path for `trajectory` (inspect, list, annotate, or attach agent transcripts)
    if let Commands::Trajectory(ref traj_args) = cli.command {
        let rt_dir = resolve_runtime_dir(cli.runtime_dir.as_deref());
        let res = run_trajectory_command(&cli, &rt_dir, traj_args).await;
        return finish_result("trajectory", res, &cli);
    }

    let rt_dir = resolve_runtime_dir(cli.runtime_dir.as_deref());
    let cli_identity = agent_android_core::resolve_cli_session_identity(cli.session.as_deref());
    let sess_key = Some(cli_identity.session_key.clone());

    // `serve-mirror` / `studio`: loopback-only interactive Studio; read-only unless --allow-control.
    if let Commands::ServeMirror {
        ref host,
        port,
        ref bind,
        fps,
        max_dim,
        quality,
        video_stream,
        ref video_codec,
    } = cli.command
    {
        let (eff_host, eff_port) = match bind.as_deref() {
            Some(raw) => match parse_mirror_bind(raw) {
                Ok(hp) => hp,
                Err(err) => return finish_result("serve-mirror", Err(err), &cli),
            },
            None => (host.clone(), port),
        };
        let client = build_client(&cli, &rt_dir);
        let trajectory_dir =
            TrajectoryConfig::resolve(cli.trajectory_dir.as_deref()).map(|c| c.root_dir);
        let cfg = mirror::MirrorConfig {
            host: eff_host,
            port: eff_port,
            fps,
            max_dim,
            jpeg_quality: quality,
            trajectory_dir,
            ..Default::default()
        };
        let video_bridge: Option<Arc<dyn mirror::VideoStreamBridge>> = if video_stream {
            let (mirror_codec, proto_codec) = match video_codec.trim().to_ascii_lowercase().as_str()
            {
                "h265" | "hevc" => (
                    mirror::VideoCodec::H265,
                    agent_android_protocol::VideoCodec::H265,
                ),
                "av1" => (
                    mirror::VideoCodec::Av1,
                    agent_android_protocol::VideoCodec::Av1,
                ),
                _ => (
                    mirror::VideoCodec::H264,
                    agent_android_protocol::VideoCodec::H264,
                ),
            };
            client
                .video_mpa_channel(cli.serial.as_deref(), proto_codec)
                .await
                .map(|ch| {
                    mirror::MpaVideoBridge::new(ch, mirror_codec)
                        as Arc<dyn mirror::VideoStreamBridge>
                })
        } else {
            None
        };
        let pretty = cli.pretty;
        let res = mirror::serve_mirror_with_video(client, cfg, video_bridge, |handle| {
            let addr = handle.local_addr();
            // The operator URL carries the session token exactly once; no separate token field.
            let ready = mirror_ready_envelope(addr.ip().to_string(), addr.port(), handle.url());
            emit_output("serve-mirror", &ready, pretty, false, "en");
        })
        .await
        .map(|()| json!({ "ok": true, "outcome": "done", "stopped": true }))
        .map_err(|err| CoreError::coded("MIRROR_FAILED", err.to_string()));
        return finish_result("serve-mirror", res, &cli);
    }

    // Handle `daemon` lifecycle directly
    if let Commands::Daemon {
        ref action,
        ref socket,
        operator_uid,
    } = cli.command
    {
        let ep = socket
            .clone()
            .unwrap_or_else(|| default_ipc_endpoint(Some(&rt_dir)));
        let act = action.trim().to_ascii_lowercase();
        let res: CoreResult<Value> = match act.as_str() {
            "status" => {
                if daemon_is_alive(&ep).await {
                    call_ipc(&ep, "daemon_status", json!({})).await
                } else {
                    Ok(
                        json!({ "ok": true, "running": false, "daemon": "stopped", "socket": ep.display().to_string() }),
                    )
                }
            }
            "sleep" => {
                if daemon_is_alive(&ep).await {
                    call_ipc(&ep, "daemon_sleep", json!({})).await
                } else {
                    Ok(json!({ "ok": true, "running": false, "slept": false }))
                }
            }
            "stop" => {
                if daemon_is_alive(&ep).await {
                    call_ipc(&ep, "daemon_stop", json!({})).await
                } else {
                    Ok(json!({ "ok": true, "running": false, "stopped": false }))
                }
            }
            "start" => {
                if daemon_is_alive(&ep).await {
                    Err(CoreError::coded(
                        "DAEMON_ALREADY_RUNNING",
                        format!(
                            "A resident daemon is already listening on {}. Stop it first with `agent-android daemon stop`.",
                            ep.display()
                        ),
                    ))
                } else {
                    let client = build_client_with_mode(&cli, &rt_dir, "daemon");
                    if let Some(root) = client.trajectory_status().root_dir {
                        eprintln!(
                            "agent-android daemon starting with trajectory_capture=enabled(dir={root})"
                        );
                    } else {
                        eprintln!("agent-android daemon starting with trajectory_capture=disabled");
                    }
                    let _ = client.recover_orphaned_settings().await;
                    let expiry_watchdog = if client.trajectory().is_enabled() {
                        let client_for_watchdog = Arc::clone(&client);
                        Some(tokio::spawn(async move {
                            let mut ticker =
                                tokio::time::interval(std::time::Duration::from_secs(5));
                            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                            loop {
                                ticker.tick().await;
                                client_for_watchdog.check_trajectory_lease_expiry();
                            }
                        }))
                    } else {
                        None
                    };
                    let disp: Arc<dyn RpcDispatcher> = client.clone();
                    let serve_res = if let Some(uid) = operator_uid {
                        #[cfg(unix)]
                        {
                            agent_android_core::serve_ipc_with_operator_uid(
                                ep.clone(),
                                disp,
                                Some(uid),
                            )
                            .await
                        }
                        #[cfg(not(unix))]
                        {
                            let _ = uid;
                            Err(CoreError::coded(
                                "UNSUPPORTED",
                                "--operator-uid SO_PEERCRED gating is only supported on Unix platforms.",
                            ))
                        }
                    } else {
                        serve_ipc(ep.clone(), disp).await
                    };
                    if let Some(handle) = expiry_watchdog {
                        handle.abort();
                    }
                    client.finalize_trajectory_on_shutdown();
                    if let Err(err) = serve_res {
                        Err(err)
                    } else {
                        client.sleep_session().await;
                        Ok(
                            json!({ "ok": true, "daemon": "stopped", "socket": ep.display().to_string() }),
                        )
                    }
                }
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported daemon action '{other}' (expected start|status|sleep|stop)."),
            )),
        };
        return finish_result("daemon", res, &cli);
    }

    // Handle `mcp` directly
    if let Commands::Mcp {
        ref tool_prefix,
        ref tools,
        ref schema_profile,
        ref profile,
        http,
        ref host,
        port,
        enable_oauth,
    } = cli.command
    {
        let Some(tool_profile) = ToolProfile::parse(profile) else {
            emit_output(
                "mcp",
                &CoreError::coded(
                    "INVALID_PARAMS",
                    format!("Unknown MCP --profile '{profile}' (expected full|compact)."),
                )
                .to_json_envelope(),
                cli.pretty,
                cli.human,
                cli.effective_lang(),
            );
            return EXIT_FAILED;
        };
        let profile = match SchemaProfile::parse(schema_profile) {
            Ok(p) => p,
            Err(m) => {
                emit_output(
                    "mcp",
                    &CoreError::coded("INVALID_PARAMS", m).to_json_envelope(),
                    cli.pretty,
                    cli.human,
                    cli.effective_lang(),
                );
                return EXIT_FAILED;
            }
        };
        let client = build_client_with_mode(&cli, &rt_dir, "mcp");
        let filter: Option<Vec<String>> = tools.as_ref().map(|s| {
            s.split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect()
        });
        let mcp_strict_override = has_strict_local_override(&cli)
            || client.policy().strict_block
            || client.policy().dry_run
            || client.policy().lock_package.is_some()
            || client.policy().approval_mode != ApprovalPolicyMode::ConfirmFlag;
        let is_mock_serial = cli
            .serial
            .as_deref()
            .is_some_and(agent_android_core::is_mock_device_id);
        let skip_daemon_for_mock = is_mock_serial
            && TrajectoryConfig::resolve_for_target(
                cli.trajectory_dir.as_deref(),
                false,
                None,
                true,
            )
            .is_none();
        let daemon_ep = if cli.mock || cli.no_daemon || mcp_strict_override || skip_daemon_for_mock
        {
            None
        } else {
            let ep = default_ipc_endpoint(Some(&rt_dir));
            if daemon_matches_explicit_trajectory(&ep, cli.trajectory_dir.as_deref()).await {
                Some(ep)
            } else {
                None
            }
        };
        let runtime_dir = client.runtime_dir().to_path_buf();
        let mcp_default_policy = user_cfg
            .parsed_lock_policy()
            .unwrap_or(agent_android_core::LockPolicy::Strict);
        let mcp_lock_policy = cli
            .lock_policy
            .as_deref()
            .and_then(agent_android_core::LockPolicy::parse)
            .unwrap_or_else(|| agent_android_core::LockPolicy::from_env_or(mcp_default_policy));
        if tool_profile == ToolProfile::Compact
            && mcp_lock_policy == agent_android_core::LockPolicy::Strict
        {
            return finish_result(
                cmd_name,
                Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "--profile compact omits android_control_lock and cannot be combined with --lock-policy strict; use --lock-policy auto or --profile full.",
                )),
                &cli,
            );
        }
        let srv = Arc::new(
            McpServer::new(client, tool_prefix.clone(), filter.as_deref(), profile)
                .with_lock_policy(mcp_lock_policy)
                .with_tool_profile(tool_profile)
                .with_optional_daemon_endpoint(daemon_ep),
        );
        struct ActiveAgentPidGuard {
            runtime_dir: PathBuf,
            pid: u32,
        }
        impl Drop for ActiveAgentPidGuard {
            fn drop(&mut self) {
                let _ = unregister_active_agent_pids_in_dir(&self.runtime_dir, &[self.pid]);
            }
        }
        let pid = std::process::id();
        let _pid_guard = ActiveAgentPidGuard {
            runtime_dir: runtime_dir.clone(),
            pid,
        };
        if let Err(err) = register_active_agent_pids_in_dir(&runtime_dir, pid) {
            eprintln!("agent-android mcp: failed to register active agent PID: {err}");
        }
        let res = if http {
            serve_http_mcp_with_options(srv, host, port, enable_oauth).await
        } else {
            srv.run_stdio().await.map_err(CoreError::Io)
        };
        return match res {
            Ok(()) => EXIT_OK,
            Err(err) => {
                emit_output(
                    "mcp",
                    &err.to_json_envelope(),
                    cli.pretty,
                    cli.human,
                    cli.effective_lang(),
                );
                err.exit_code()
            }
        };
    }

    // Handle `repl` directly
    if matches!(cli.command, Commands::Repl) {
        let client = build_client(&cli, &rt_dir);
        let res = repl::run_repl(Arc::clone(&client), cli.serial.clone(), sess_key.clone()).await;
        client.sleep_session().await;
        return match res {
            Ok(()) => EXIT_OK,
            Err(err) => {
                emit_output(
                    "repl",
                    &err.to_json_envelope(),
                    cli.pretty,
                    cli.human,
                    cli.effective_lang(),
                );
                err.exit_code()
            }
        };
    }

    // Handle `bench --markdown` cleanly so Markdown prints directly without JSON wrapping.
    if let Commands::Bench {
        ref suite,
        ref category,
        iterations,
        max_p95_ms,
        baseline_p95_ms,
        max_regression_pct,
        ref junit_out,
        markdown: true,
    } = cli.command
    {
        let client = build_client(&cli, &rt_dir);
        return match run_bench_command(
            &client,
            cli.serial.as_deref(),
            sess_key.as_deref(),
            suite,
            category.as_deref(),
            iterations,
            max_p95_ms,
            baseline_p95_ms,
            max_regression_pct,
            junit_out.as_deref(),
            true,
        )
        .await
        {
            Ok((val, Some(md))) => {
                print!("{md}");
                if val.get("ok").and_then(Value::as_bool) == Some(false) {
                    EXIT_FAILED
                } else {
                    EXIT_OK
                }
            }
            Ok((val, None)) => finish_result("bench", Ok(val), &cli),
            Err(err) => finish_result("bench", Err(err), &cli),
        };
    }

    // Prevent AI agents / non-interactive callers from accidentally latching a persistent
    // human-takeover stop (`stop` / `pause` / triggering `estop`) without explicit
    // `--dangerously-allow-agent-stop --reason "..."` confirmation.
    if let Err(err) = enforce_agent_stop_confirmation_gate(&cli.command) {
        return finish_result(cmd_name, Err(err), &cli);
    }

    // Automatic CLI -> running daemon IPC routing for ALL device/stateful commands
    // (unless --no-daemon, --mock, --direct-adb, or stricter per-invocation policy overrides like
    // --dry-run / --lock-package / --strict-block are explicitly passed).
    let has_strict_local_override = has_strict_local_override(&cli);
    let is_mock_serial = cli
        .serial
        .as_deref()
        .is_some_and(agent_android_core::is_mock_device_id);
    let skip_daemon_for_mock = is_mock_serial
        && TrajectoryConfig::resolve_for_target(cli.trajectory_dir.as_deref(), false, None, true)
            .is_none();
    if !cli.no_daemon && !cli.mock && !has_strict_local_override && !skip_daemon_for_mock {
        let ep = default_ipc_endpoint(Some(&rt_dir));
        if let Some(rpc_prep) = cli_to_daemon_rpc(&cli, sess_key.as_deref()) {
            // Always enforce local read-only policy BEFORE forwarding to a control-enabled daemon!
            if let Err(err) = enforce_cli_local_control(&cli) {
                return finish_result(cmd_name, Err(err), &cli);
            }
            if daemon_is_alive(&ep).await
                && daemon_matches_explicit_trajectory(&ep, cli.trajectory_dir.as_deref()).await
            {
                let cli_default_policy = user_cfg
                    .parsed_lock_policy()
                    .unwrap_or(agent_android_core::LockPolicy::Strict);
                let cli_lock_policy = cli
                    .lock_policy
                    .as_deref()
                    .and_then(agent_android_core::LockPolicy::parse)
                    .unwrap_or_else(|| {
                        agent_android_core::LockPolicy::from_env_or(cli_default_policy)
                    });
                let res = match rpc_prep {
                    Ok((method, mut params)) => {
                        enrich_daemon_rpc_params(
                            &mut params,
                            cli.allow_control,
                            cli_lock_policy,
                            sess_key.as_deref(),
                            cli_identity.owner_hint.as_deref(),
                        );
                        if matches!(method, "act" | "push" | "visual_ground" | "vision_dag") {
                            if let Some(obj) = params.as_object_mut() {
                                if let Some(ref tok) = cli.approval_token {
                                    obj.entry("approval_token".to_string())
                                        .or_insert_with(|| Value::String(tok.clone()));
                                }
                                if let Some(raw_rcpt) = cli.approval_receipt.as_deref() {
                                    match parse_cli_approval_receipt(Some(raw_rcpt)) {
                                        Ok(Some(rcpt)) => {
                                            if let Ok(v) = serde_json::to_value(rcpt) {
                                                obj.entry("approval_receipt".to_string())
                                                    .or_insert(v);
                                            }
                                        }
                                        Ok(None) => {}
                                        Err(err) => return finish_result(cmd_name, Err(err), &cli),
                                    }
                                }
                            }
                        }
                        let mut out = call_ipc(&ep, method, params).await;
                        if let (
                            Commands::Vdisplay {
                                op,
                                package,
                                control_epoch,
                                ..
                            },
                            Ok(created),
                        ) = (&cli.command, &out)
                        {
                            // The daemon `vdisplay` RPC does not launch packages, so follow up
                            // with a `launch_app` onto the new display (P2-CL-01).
                            if let Some((pkg, new_display)) =
                                vdisplay_launch_target(op, package.as_deref(), created)
                            {
                                vdisplay_launch_settle().await;
                                let mut act = vdisplay_launch_action(
                                    pkg,
                                    new_display,
                                    cli.serial.clone(),
                                    sess_key.as_deref(),
                                );
                                act.control_epoch = *control_epoch;
                                if act.approval_token.is_none() {
                                    act.approval_token = cli.approval_token.clone();
                                }
                                if act.approval_receipt.is_none() {
                                    match parse_cli_approval_receipt(
                                        cli.approval_receipt.as_deref(),
                                    ) {
                                        Ok(rcpt) => act.approval_receipt = rcpt,
                                        Err(err) => {
                                            return finish_result(cmd_name, Err(err), &cli);
                                        }
                                    }
                                }
                                let launch = match serde_json::to_value(act) {
                                    Ok(mut p) => {
                                        enrich_daemon_rpc_params(
                                            &mut p,
                                            cli.allow_control,
                                            cli_lock_policy,
                                            sess_key.as_deref(),
                                            cli_identity.owner_hint.as_deref(),
                                        );
                                        call_ipc(&ep, "act", p).await
                                    }
                                    Err(e) => Err(e.into()),
                                };
                                let launch_failed = match &launch {
                                    Ok(v) => v.get("ok").and_then(Value::as_bool) == Some(false),
                                    Err(_) => true,
                                };
                                let mut attached = attach_vdisplay_launch(created.clone(), launch);
                                if launch_failed {
                                    let mut cleanup_params = json!({
                                        "action": "destroy",
                                        "display_id": new_display,
                                        "serial": cli.serial,
                                        "control_epoch": *control_epoch,
                                    });
                                    enrich_daemon_rpc_params(
                                        &mut cleanup_params,
                                        cli.allow_control,
                                        cli_lock_policy,
                                        sess_key.as_deref(),
                                        cli_identity.owner_hint.as_deref(),
                                    );
                                    let cleaned =
                                        call_ipc(&ep, "vdisplay", cleanup_params).await.is_ok();
                                    if let Some(obj) = attached.as_object_mut() {
                                        obj.insert("cleaned_up".into(), Value::Bool(cleaned));
                                    }
                                }
                                out = Ok(attached);
                            }
                        }
                        if method == "capabilities" && !cli.allow_control {
                            if let Ok(Value::Object(ref mut obj)) = out {
                                obj.insert("control_enabled".into(), Value::Bool(false));
                                obj.insert("read_only".into(), Value::Bool(true));
                            }
                        }
                        out
                    }
                    Err(err) => Err(err),
                };
                return finish_result(cmd_name, res, &cli);
            }
            if matches!(
                &cli.command,
                Commands::Record { action, .. } if action.eq_ignore_ascii_case("start")
            ) || matches!(
                &cli.command,
                Commands::Logcat { action, .. } if action.eq_ignore_ascii_case("start")
            ) {
                let err = CoreError::with_hint(
                    "DAEMON_REQUIRED",
                    "`record/logcat start` requires a resident daemon process so capture stays alive between CLI invocations.",
                    "Run `agent-android daemon start` first, or use the MCP server / AndroidClient API.",
                );
                emit_output(
                    cmd_name,
                    &err.to_json_envelope(),
                    cli.pretty,
                    cli.human,
                    cli.effective_lang(),
                );
                return EXIT_FAILED;
            }
        }
    }

    let release_daemon_reason: Option<Option<String>> = match &cli.command {
        Commands::Stop {
            clear: false,
            reason,
            ..
        }
        | Commands::Pause { reason, .. }
        | Commands::Estop {
            clear: false,
            status: false,
            reason,
            ..
        } if !cli.no_daemon && !cli.mock => Some(reason.clone()),
        _ => None,
    };

    let client = build_client(&cli, &rt_dir);
    let local_admit = if !is_cli_lock_exempt(&cli.command)
        && client.lock_policy() != agent_android_core::LockPolicy::Advisory
    {
        let (lock_method, lock_params) = match cli_to_daemon_rpc(&cli, sess_key.as_deref()) {
            Some(Ok((m, p))) => (m, p),
            _ => (cmd_name, json!({})),
        };
        match client
            .ensure_admitted_for_call(
                lock_method,
                &lock_params,
                None,
                cli.allow_control,
                sess_key.as_deref(),
                cli_identity.owner_hint.as_deref().or(Some("cli")),
                cli_identity.owner_process,
                "cli_local",
            )
            .await
        {
            Ok(admit) => Some(admit),
            Err(err) => {
                client.sleep_session().await;
                return finish_result(cmd_name, Err(err), &cli);
            }
        }
    } else {
        None
    };

    let res = if client.trajectory().is_enabled()
        && !matches!(
            &cli.command,
            Commands::Trajectory(_) | Commands::Daemon { .. }
        ) {
        let traj = client.trajectory().clone();
        let started_at = std::time::Instant::now();
        let lease_snap = client.control_lock().active_lease_snapshot().ok().flatten();
        let halted = client.trajectory_halted_reason();
        traj.check_lease_expiry(lease_snap.as_ref(), halted);
        let step_token = if halted.is_none() {
            traj.begin_step("cli_local", None, lease_snap.as_ref())
        } else {
            None
        };
        let ctx = agent_android_core::TrajectoryCallContext {
            in_outer_step: true,
            source: "cli_local",
            parent_seq: traj.current_next_seq(),
            step_id: step_token
                .as_ref()
                .map(agent_android_core::StepToken::step_id),
            suppress_unchanged_screenshots: false,
        };
        let (traj_method, req_val) = match cli_to_daemon_rpc(&cli, sess_key.as_deref()) {
            Some(Ok((m, p))) => (m.to_string(), p),
            _ => (
                cmd_name.to_string(),
                json!({ "command": cmd_name, "serial": cli.serial }),
            ),
        };
        let call_meta = Arc::new(agent_android_core::TrajectoryCallMeta::new(
            traj_method.clone(),
            "cli_local",
            Some(std::process::id()),
            None,
            None,
            req_val.clone(),
            started_at,
        ));
        let out = agent_android_core::TRAJECTORY_CALL_META
            .scope(
                Arc::clone(&call_meta),
                agent_android_core::TRAJECTORY_CALL_CONTEXT.scope(
                    ctx,
                    Box::pin(dispatch_command(
                        Arc::clone(&client),
                        &cli,
                        sess_key.as_deref(),
                    )),
                ),
            )
            .await;
        let rolled_back = if let (Some(admit), Err(err)) = (local_admit.as_ref(), out.as_ref()) {
            client.maybe_rollback_auto_acquire(admit, sess_key.as_deref(), err)
        } else {
            false
        };
        if !rolled_back {
            let step_input = match &out {
                Ok(val) => agent_android_core::StepRecordInput {
                    method: traj_method.clone(),
                    peer_pid: Some(std::process::id()),
                    peer_uid: None,
                    mcp_meta: None,
                    request: req_val,
                    ok: true,
                    error_code: None,
                    error_message: None,
                    response: Some(val.clone()),
                },
                Err(err) => agent_android_core::StepRecordInput {
                    method: traj_method,
                    peer_pid: Some(std::process::id()),
                    peer_uid: None,
                    mcp_meta: None,
                    request: req_val,
                    ok: false,
                    error_code: Some(err.code().to_string()),
                    error_message: Some(err.to_string()),
                    response: None,
                },
            };
            let opened_sid = if out.is_ok() {
                call_meta.opened_session_id()
            } else {
                None
            };
            if let Some(tok) = step_token {
                let recorded = traj.finish_step(Some(tok), step_input.clone());
                if recorded.is_none()
                    && let Some(ref sid) = opened_sid
                {
                    traj.record_post_acquire_step("cli_local", started_at, sid, step_input);
                }
            } else if let Some(ref sid) = opened_sid {
                traj.record_post_acquire_step("cli_local", started_at, sid, step_input);
            }
        }
        out
    } else {
        let out = dispatch_command(Arc::clone(&client), &cli, sess_key.as_deref()).await;
        if let (Some(admit), Err(err)) = (local_admit.as_ref(), out.as_ref()) {
            let _ = client.maybe_rollback_auto_acquire(admit, sess_key.as_deref(), err);
        }
        out
    };
    if res.is_ok()
        && let Some(reason) = release_daemon_reason
    {
        let ep = default_ipc_endpoint(Some(&rt_dir));
        if daemon_is_alive(&ep).await {
            let _ = call_ipc(
                &ep,
                "pause",
                json!({ "reason": reason, "serial": cli.serial }),
            )
            .await;
        }
    }
    client.sleep_session().await;
    finish_result(cmd_name, res, &cli)
}

fn resolve_cli_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return Some(dir.to_path_buf());
    }
    let cfg_path = config_file::default_config_path();
    config_file::load_config_at(&cfg_path)
        .ok()
        .and_then(|cfg| cfg.model_dir)
        .map(PathBuf::from)
}

fn run_config_command(path: &Path, args: &ConfigArgs) -> CoreResult<Value> {
    match &args.action {
        ConfigAction::Path => Ok(json!({
            "ok": true,
            "outcome": "done",
            "path": path.display().to_string(),
            "exists": path.exists(),
        })),
        ConfigAction::Show => {
            let cfg = config_file::load_config_at(path)?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "path": path.display().to_string(),
                "exists": path.exists(),
                "allowed_keys": config_file::UserConfig::allowed_keys(),
                "config": cfg,
            }))
        }
        ConfigAction::Init { force } => {
            let (cfg, created) = config_file::init_config_at(path, *force)?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "path": path.display().to_string(),
                "created": created,
                "config": cfg,
            }))
        }
        ConfigAction::Get { key } => {
            let cfg = config_file::load_config_at(path)?;
            let val = cfg.get(key)?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "path": path.display().to_string(),
                "key": key,
                "value": val,
            }))
        }
        ConfigAction::Set { key, value } => {
            let mut cfg = config_file::load_config_at(path)?;
            cfg.set(key, value.clone())?;
            config_file::save_config_at(path, &cfg)?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "path": path.display().to_string(),
                "key": key,
                "value": cfg.get(key)?,
                "config": cfg,
            }))
        }
        ConfigAction::Unset { key } => {
            let mut cfg = config_file::load_config_at(path)?;
            cfg.unset(key)?;
            config_file::save_config_at(path, &cfg)?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "path": path.display().to_string(),
                "key": key,
                "value": Value::Null,
                "config": cfg,
            }))
        }
    }
}

fn agent_stop_target(cmd: &Commands) -> Option<(&'static str, bool, Option<&str>)> {
    match cmd {
        Commands::Stop {
            clear: false,
            reason,
            dangerously_allow_agent_stop,
        } => Some(("stop", *dangerously_allow_agent_stop, reason.as_deref())),
        Commands::Pause {
            reason,
            dangerously_allow_agent_stop,
        } => Some(("pause", *dangerously_allow_agent_stop, reason.as_deref())),
        Commands::Estop {
            clear: false,
            status: false,
            reason,
            dangerously_allow_agent_stop,
        } => Some(("estop", *dangerously_allow_agent_stop, reason.as_deref())),
        _ => None,
    }
}

/// Guard against accidental AI-agent self-lockout via `stop`, `pause`, or triggering `estop`.
///
/// Interactive local human operators pass immediately with zero extra flags. When an AI agent
/// or non-interactive shell is detected, the command refuses with a warning explaining that
/// only a human operator in a local terminal can `resume`, requiring BOTH
/// `--dangerously-allow-agent-stop` and a non-empty `--reason`.
fn enforce_agent_stop_confirmation_gate_lazy(
    cmd: &Commands,
    detect: impl FnOnce() -> Option<AgentCallerDetection>,
) -> CoreResult<()> {
    let Some((cmd_name, confirmed, reason)) = agent_stop_target(cmd) else {
        return Ok(());
    };
    if confirmed {
        if reason.map(str::trim).filter(|r| !r.is_empty()).is_none() {
            return Err(build_agent_stop_reason_required_error(cmd_name));
        }
        return Ok(());
    }
    if let Some(detection) = detect() {
        return Err(build_agent_stop_confirmation_error(cmd_name, &detection));
    }
    Ok(())
}

#[cfg(test)]
fn enforce_agent_stop_confirmation_gate_with(
    cmd: &Commands,
    detected_agent: Option<&AgentCallerDetection>,
) -> CoreResult<()> {
    enforce_agent_stop_confirmation_gate_lazy(cmd, || detected_agent.cloned())
}

fn enforce_agent_stop_confirmation_gate(cmd: &Commands) -> CoreResult<()> {
    enforce_agent_stop_confirmation_gate_lazy(cmd, || {
        detect_agent_caller(std::io::stdin().is_terminal(), has_controlling_tty())
    })
}

/// P0-CL-02: gate for `agent-android resume`. Requires BOTH stdin and stdout to be a local
/// terminal AND an interactive confirmation read from the controlling terminal, so a piped /
/// agent-driven invocation can never lift a human `pause`.
fn authorize_operator_resume(
    stdin_tty: bool,
    stdout_tty: bool,
    confirm: impl FnOnce() -> std::io::Result<bool>,
) -> CoreResult<()> {
    if !(stdin_tty && stdout_tty) {
        return Err(CoreError::policy(
            "OPERATOR_ONLY",
            "`resume` requires an interactive local terminal (stdin and stdout must be TTYs); it cannot be piped, scripted, or run over MCP/IPC.",
        ));
    }
    match confirm() {
        Ok(true) => Ok(()),
        Ok(false) => Err(CoreError::policy(
            "OPERATOR_ONLY",
            "Resume was not confirmed by the human operator; AI control stays paused.",
        )),
        Err(err) => Err(CoreError::policy(
            "OPERATOR_ONLY",
            format!("Could not read operator confirmation from the terminal: {err}"),
        )),
    }
}

/// `true` when a typed confirmation line is an explicit yes.
fn is_resume_confirmation(line: &str) -> bool {
    matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes" | "resume"
    )
}

/// Prompt on `/dev/tty` (falling back to stdin on non-Unix platforms) for resume confirmation.
fn confirm_resume_on_tty() -> std::io::Result<bool> {
    use std::io::{BufRead, Write};
    const PROMPT: &str = "Resume AI control of this Android device? Type 'yes' to confirm [y/N]: ";
    #[cfg(unix)]
    {
        let mut tty = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tty")?;
        tty.write_all(PROMPT.as_bytes())?;
        tty.flush()?;
        let mut line = String::new();
        std::io::BufReader::new(tty.try_clone()?).read_line(&mut line)?;
        Ok(is_resume_confirmation(&line))
    }
    #[cfg(not(unix))]
    {
        let mut out = std::io::stderr();
        out.write_all(PROMPT.as_bytes())?;
        out.flush()?;
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line)?;
        Ok(is_resume_confirmation(&line))
    }
}

/// P2-CL-01: `(package, display_id)` to auto-launch after a successful `vdisplay create --package`.
fn vdisplay_launch_target<'a>(
    op: &str,
    package: Option<&'a str>,
    created: &Value,
) -> Option<(&'a str, u32)> {
    if !op.trim().eq_ignore_ascii_case("create") {
        return None;
    }
    let pkg = package.map(str::trim).filter(|p| !p.is_empty())?;
    let id = ["display_id", "displayId", "id"]
        .iter()
        .find_map(|k| created.get(*k).and_then(Value::as_u64))?;
    u32::try_from(id).ok().map(|id| (pkg, id))
}

/// `vdisplay create` counts toward the action rate limiter; wait past the minimum interval so
/// the follow-up `launch_app` is not rejected with `RATE_LIMITED`.
async fn vdisplay_launch_settle() {
    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
}

fn vdisplay_launch_action(
    package: &str,
    display_id: u32,
    serial: Option<String>,
    session_key: Option<&str>,
) -> AndroidAction {
    AndroidAction {
        action: "launch_app".into(),
        serial,
        package: Some(package.to_string()),
        display_id: Some(display_id),
        session_key: session_key.map(ToString::to_string),
        ..Default::default()
    }
}

/// Merge the follow-up `launch_app` result into the `vdisplay create` payload. A failed launch
/// keeps the created `display_id` visible but flips `ok` so the exit code is non-zero.
fn attach_vdisplay_launch(mut created: Value, launch: CoreResult<Value>) -> Value {
    let (launch_val, failed) = match launch {
        Ok(v) => {
            let failed = v.get("ok").and_then(Value::as_bool) == Some(false);
            (v, failed)
        }
        Err(err) => (err.to_json_envelope(), true),
    };
    if let Some(obj) = created.as_object_mut() {
        if failed {
            obj.insert("ok".into(), Value::Bool(false));
            if let Some(code) = launch_val.get("error").cloned() {
                obj.insert("error".into(), code);
            }
            if let Some(outcome) = launch_val.get("outcome").cloned() {
                obj.insert("outcome".into(), outcome);
            }
        }
        obj.insert("launch".into(), launch_val);
    }
    created
}

fn enforce_cli_local_control(cli: &Cli) -> CoreResult<()> {
    if cli.allow_control {
        return Ok(());
    }
    let denied = match &cli.command {
        Commands::Push { .. }
        | Commands::Act(_)
        | Commands::Tap { .. }
        | Commands::Swipe { .. }
        | Commands::Stroke { .. }
        | Commands::Scroll { .. }
        | Commands::Pinch { .. }
        | Commands::Type { .. }
        | Commands::Fill { .. }
        | Commands::FillSecret { .. }
        | Commands::Key { .. }
        | Commands::Button { .. }
        | Commands::Home { .. }
        | Commands::Back { .. }
        | Commands::Rotate { .. }
        | Commands::Launch { .. }
        | Commands::Terminate { .. }
        | Commands::DisplayPower { .. }
        | Commands::Batch { .. }
        | Commands::PairWifi { .. } => true,
        Commands::Connect { action, .. } => matches!(
            action.trim().to_ascii_lowercase().as_str(),
            "connect"
                | "connect-mdns"
                | "connect_mdns"
                | "disconnect"
                | "remove"
                | "enable-tcpip"
                | "enable_tcpip"
                | "switch-usb"
                | "switch_usb"
                | "pair"
        ),
        Commands::Vdisplay { op, .. } => {
            !matches!(op.trim().to_ascii_lowercase().as_str(), "capture" | "list")
        }
        Commands::Dnd { action, .. } => {
            let act = action.trim().to_ascii_lowercase();
            !act.is_empty() && act != "status"
        }
        Commands::Lock {
            operation,
            auto_acquire,
            end_keep_awake,
            ..
        } => {
            let op = operation.trim().to_ascii_lowercase();
            matches!(op.as_str(), "acquire" | "renew" | "preempt")
                || (op == "release" && *end_keep_awake)
                || (matches!(op.as_str(), "wait" | "watch") && *auto_acquire)
        }
        Commands::WaitReady { auto_acquire, .. } => *auto_acquire,
        Commands::GroundVisual { execute, .. } => *execute,
        Commands::VisionDag { execute, .. } => *execute,
        Commands::Otg { action, .. } => {
            matches!(
                action.trim().to_ascii_lowercase().as_str(),
                "start_accessory" | "key" | "mouse" | "abs_touch" | "tap"
            )
        }
        // P0-CL-01: `record start` captures the screen; `stop` / `status` stay read-only.
        Commands::Record { action, .. } if action.trim().eq_ignore_ascii_case("start") => true,
        _ => false,
    };
    if denied {
        return Err(CoreError::policy(
            "CONTROL_DISABLED",
            "Mutating device control requires --allow-control or AGENT_ANDROID_ALLOW_CONTROL=1.",
        ));
    }
    Ok(())
}

fn has_strict_local_override(cli: &Cli) -> bool {
    cli.dry_run
        || cli.lock_package.is_some()
        || cli.strict_block
        || cli.direct_adb
        || cli.approval_mode.is_some()
}

fn parse_cli_approval_receipt(
    raw: Option<&str>,
) -> CoreResult<Option<agent_android_core::approval::ApprovalReceipt>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let json_text = if let Some(path) = s.strip_prefix('@') {
        std::fs::read_to_string(path).map_err(|err| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Failed to read --approval-receipt file '{path}': {err}"),
            )
        })?
    } else {
        s.to_string()
    };
    serde_json::from_str::<agent_android_core::approval::ApprovalReceipt>(&json_text)
        .map(Some)
        .map_err(|err| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Invalid --approval-receipt JSON: {err}"),
            )
        })
}

async fn run_cli_act(
    client: &AndroidClient,
    cli: &Cli,
    mut act: AndroidAction,
) -> CoreResult<Value> {
    if act.approval_token.is_none() {
        act.approval_token = cli.approval_token.clone();
    }
    if act.approval_receipt.is_none() {
        act.approval_receipt = parse_cli_approval_receipt(cli.approval_receipt.as_deref())?;
    }
    client.act(&act).await
}

fn parse_touch_plan_json(raw: Option<&str>) -> CoreResult<Option<TouchPlan>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    serde_json::from_str::<TouchPlan>(s)
        .map(Some)
        .map_err(|err| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Invalid --touch-plan JSON: {err}"),
            )
        })
}

fn parse_match_order(raw: Option<&str>) -> CoreResult<MatchOrder> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(MatchOrder::Score);
    };
    match s.to_ascii_lowercase().as_str() {
        "score" => Ok(MatchOrder::Score),
        "horizontal" => Ok(MatchOrder::Horizontal),
        "vertical" => Ok(MatchOrder::Vertical),
        "area" => Ok(MatchOrder::Area),
        other => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported --order-by '{other}' (expected score|horizontal|vertical|area)."),
        )),
    }
}

fn inject_rpc_session_key(params: &mut Value, session_key: Option<&str>) {
    if let (Some(sk), Some(obj)) = (
        session_key.map(str::trim).filter(|s| !s.is_empty()),
        params.as_object_mut(),
    ) {
        let needs_session_key = obj
            .get("session_key")
            .is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()));
        if needs_session_key {
            obj.insert("session_key".into(), Value::String(sk.to_string()));
        }
    }
}

fn enrich_daemon_rpc_params(
    params: &mut Value,
    allow_control: bool,
    lock_policy: agent_android_core::LockPolicy,
    session_key: Option<&str>,
    owner_hint: Option<&str>,
) {
    inject_rpc_session_key(params, session_key);
    if let Some(obj) = params.as_object_mut() {
        obj.insert("_allow_auto_acquire".into(), Value::Bool(allow_control));
        obj.insert(
            "_lock_policy".into(),
            Value::String(lock_policy.as_str().to_string()),
        );
        if let Some(hint) = owner_hint {
            obj.insert("_owner_hint".into(), Value::String(hint.to_string()));
            if obj.contains_key("owner")
                && obj
                    .get("owner")
                    .is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))
            {
                obj.insert("owner".into(), Value::String(hint.to_string()));
            }
        }
    }
}

/// Canonicalize a caller-supplied CLI file path against the caller's current working directory
/// BEFORE forwarding it over daemon IPC (because the long-lived daemon process may have a
/// completely different CWD such as `/`). Lexically resolves `.` and `..` so non-existent output
/// paths canonicalize cleanly without requiring the file to exist yet.
fn resolve_cli_path_against_cwd(raw: Option<&str>) -> Option<String> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let path = Path::new(raw);
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(comp.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Some(normalized.display().to_string())
}

fn cli_to_daemon_rpc(
    cli: &Cli,
    session_key: Option<&str>,
) -> Option<CoreResult<(&'static str, Value)>> {
    let mut prepared = cli_to_daemon_rpc_inner(cli, session_key)?;
    if let Ok((_, ref mut params)) = prepared {
        inject_rpc_session_key(params, session_key);
    }
    Some(prepared)
}

fn cli_to_daemon_rpc_inner(
    cli: &Cli,
    session_key: Option<&str>,
) -> Option<CoreResult<(&'static str, Value)>> {
    let sk = session_key.map(ToString::to_string);
    match &cli.command {
        Commands::Doctor {
            device,
            fix,
            bundle,
        } => {
            if *fix || bundle.is_some() {
                None
            } else {
                Some(Ok((
                    "doctor",
                    json!({ "device_checks": device, "serial": cli.serial }),
                )))
            }
        }
        Commands::Capabilities => Some(Ok(("capabilities", json!({})))),
        Commands::Devices { mdns } => Some(Ok(("devices", json!({ "include_mdns": mdns })))),
        Commands::Status => Some(Ok((
            "status",
            json!({ "serial": cli.serial, "session_key": sk }),
        ))),
        Commands::Apps {
            query,
            include_system,
        } => Some(Ok((
            "apps",
            json!({ "serial": cli.serial, "query": query, "include_system": include_system }),
        ))),
        Commands::Icons => Some(Ok(("icons", json!({ "serial": cli.serial })))),
        Commands::Observe(a) | Commands::Snapshot(a) => {
            if a.canvas {
                return None;
            }
            let region = match a.region.as_deref() {
                Some(r) => match parse_region(r) {
                    Ok(reg) => Some(reg),
                    Err(e) => return Some(Err(e)),
                },
                None => None,
            };
            let opts = ObserveOptions {
                serial: cli.serial.clone(),
                output_path: resolve_cli_path_against_cwd(a.output.as_deref()),
                elements_mode: Some(a.elements.clone()),
                ocr_lang: Some(a.ocr_lang.clone()),
                max_dim: a.max_dim,
                region,
                grid: a.grid,
                grid_step: Some(a.grid_step),
                som: a.som,
                wait_stable: a.wait_stable,
                stable_timeout: Some(a.stable_timeout),
                stable_settle: Some(a.stable_settle),
                include_diff: !a.no_diff,
                include_image: false,
                include_base64: a.base64,
                prefer_png: a.png,
                privacy_redact: if a.privacy_redact { Some(true) } else { None },
                privacy_pseudonymize: a.privacy_pseudonymize,
                display_id: a.display_id,
                wireframe: a.wireframe,
                video_codec: a.video_codec.clone(),
                decoder_preference: a.decoder.clone(),
                camera_facing: a.camera_facing.clone(),
                camera_id: a.camera_id.clone(),
                include_thumbnail: a.include_thumbnail,
                ..Default::default()
            };
            Some(
                serde_json::to_value(opts)
                    .map(|v| ("observe", v))
                    .map_err(Into::into),
            )
        }
        Commands::Screenshot {
            output_pos,
            output,
            fast,
            budget_ms,
            max_dim,
        } => {
            let out_path =
                resolve_cli_path_against_cwd(output.as_deref().or(output_pos.as_deref()));
            if *fast {
                Some(Ok((
                    "screenshot_fast",
                    json!({
                        "max_dim": max_dim,
                        "budget_ms": budget_ms,
                        "output_path": out_path,
                        "serial": cli.serial,
                    }),
                )))
            } else {
                let opts = ObserveOptions {
                    serial: cli.serial.clone(),
                    output_path: out_path,
                    elements_mode: Some("none".into()),
                    ..Default::default()
                };
                Some(
                    serde_json::to_value(opts)
                        .map(|v| ("observe", v))
                        .map_err(Into::into),
                )
            }
        }
        Commands::Cameras => Some(Ok(("list_cameras", json!({ "serial": cli.serial })))),
        Commands::Read {
            app_only,
            interactive,
            include_empty,
            raw,
            max_elements,
            display_id,
        } => Some(Ok((
            "read",
            json!({
                "serial": cli.serial,
                "app_only": app_only,
                "interactive_only": interactive,
                "include_empty": include_empty,
                "raw": raw,
                "max_elements": max_elements,
                "display_id": display_id,
            }),
        ))),
        Commands::Ax {
            interactive,
            max_elements,
            display_id,
        } => Some(Ok((
            "ax",
            json!({
                "serial": cli.serial,
                "app_only": false,
                "interactive_only": interactive,
                "include_empty": false,
                "raw": false,
                "max_elements": max_elements,
                "display_id": display_id,
            }),
        ))),
        Commands::Find {
            selector,
            include_empty,
            limit,
            unique,
            display_id,
        } => Some(Ok((
            "find",
            json!({
                "selector": selector,
                "serial": cli.serial,
                "include_empty": include_empty,
                "limit": limit,
                "unique": unique,
                "display_id": display_id,
            }),
        ))),
        Commands::FindVisual {
            template,
            template_paths,
            color,
            method,
            tolerance,
            min_score,
            max_matches,
            multi,
            green_mask,
            scale_ref_width,
            homography,
            order_by,
            result_index,
            display_id,
        } => {
            let resolved_template = resolve_cli_path_against_cwd(template.as_deref());
            let resolved_template_paths: Vec<String> = template_paths
                .iter()
                .filter_map(|p| resolve_cli_path_against_cwd(Some(p)))
                .collect();
            Some(Ok((
                "find_visual",
                json!({
                    "serial": cli.serial,
                    "template_path": resolved_template,
                    "template_paths": resolved_template_paths,
                    "color_rgb": color,
                    "method": method,
                    "tolerance": tolerance,
                    "min_score": min_score,
                    "max_matches": max_matches,
                    "multi": multi,
                    "green_mask": green_mask,
                    "scale_ref_width": scale_ref_width,
                    "homography": homography,
                    "order_by": order_by,
                    "result_index": result_index,
                    "display_id": display_id,
                }),
            )))
        }
        Commands::DisplayPower {
            state,
            display_id,
            control_epoch,
        } => Some(display_power_rpc(
            state,
            *display_id,
            cli.serial.clone(),
            sk,
            *control_epoch,
        )),
        Commands::Qa { .. } => Some(Ok(("qa", json!({ "serial": cli.serial })))),
        Commands::Setup {
            component,
            download,
            tier,
            build_prototypes,
            skip_models,
            add_mcp,
            guided,
        } => {
            if *skip_models || add_mcp.is_some() || *guided {
                None
            } else {
                Some(Ok((
                    "setup",
                    json!({
                        "component": component,
                        "allow_download": download,
                        "tier": tier,
                        "build_prototypes": build_prototypes,
                    }),
                )))
            }
        }
        Commands::Models(_) | Commands::Config(_) => None,
        Commands::Eval {
            spec,
            suite,
            display_id,
            ..
        } => {
            if suite.is_some() {
                return None;
            }
            let Some(spec_str) = spec.as_deref() else {
                return Some(Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "Pass either `--spec <JSON>` or `--suite <androidworld|mobileworld|mobilesafetybench|bmoca>`.",
                )));
            };
            let mut parsed: TaskEvalSpec = match serde_json::from_str(spec_str) {
                Ok(s) => s,
                Err(e) => {
                    return Some(Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("Invalid --spec JSON: {e}"),
                    )));
                }
            };
            if parsed.display_id.is_none() {
                parsed.display_id = *display_id;
            }
            Some(Ok((
                "eval_task",
                json!({
                    "serial": cli.serial,
                    "spec": parsed,
                }),
            )))
        }
        Commands::Pull {
            remote_path,
            local_path,
            overwrite,
        } => {
            let lp_str = local_path.display().to_string();
            let resolved_local = resolve_cli_path_against_cwd(Some(&lp_str)).unwrap_or(lp_str);
            Some(Ok((
                "pull",
                json!({
                    "remote_path": remote_path,
                    "local_path": resolved_local,
                    "serial": cli.serial,
                    "overwrite": overwrite,
                }),
            )))
        }
        Commands::Push {
            local_path,
            remote_path,
            control_epoch,
        } => Some(Ok((
            "push",
            json!({
                "local_path": resolve_cli_path_against_cwd(Some(local_path)).unwrap_or_else(|| local_path.clone()),
                "remote_path": remote_path,
                "serial": cli.serial,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Act(a) => {
            let parsed_touch_plan = match parse_touch_plan_json(a.touch_plan.as_deref()) {
                Ok(tp) => tp,
                Err(err) => return Some(Err(err)),
            };
            let act = AndroidAction {
                action: a.action.clone(),
                serial: cli.serial.clone(),
                x: a.x,
                y: a.y,
                x2: a.x2,
                y2: a.y2,
                coord_space: Some(a.coord_space.clone()),
                element_ref: a.element_ref.clone(),
                selector: a.selector.clone().map(Value::String),
                label: a.label.clone(),
                text: a.text.clone(),
                direction: a.direction.clone(),
                key: a.key.clone(),
                button: a.button.clone(),
                package: a.package.clone(),
                uri: a.uri.clone(),
                observation_id: a.observation_id.clone(),
                request_id: a.request_id.clone(),
                scale: a.scale,
                steps: a.steps,
                display_id: a.display_id,
                value: a.value,
                percent: a.percent,
                touch_plan: parsed_touch_plan,
                dx: a.dx,
                dy: a.dy,
                wheel: a.wheel,
                pan: a.pan,
                buttons: a.buttons,
                confirm_risky: a.confirm_risky,
                call_guard: a.call_guard,
                banner_guard: a.banner_guard,
                observe_after: a.observe_after,
                som: a.som,
                control_epoch: a.control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Tap {
            targets,
            coord_space,
            long,
            double,
            display_id,
            observation_id,
            request_id,
            confirm_risky,
            call_guard,
            banner_guard,
            observe_after,
            som,
            control_epoch,
        } => {
            let mut act = AndroidAction {
                action: if *double {
                    "double_tap".into()
                } else if *long {
                    "long_press".into()
                } else {
                    "tap".into()
                },
                serial: cli.serial.clone(),
                coord_space: Some(coord_space.clone()),
                display_id: *display_id,
                observation_id: observation_id.clone(),
                request_id: request_id.clone(),
                confirm_risky: *confirm_risky,
                call_guard: *call_guard,
                banner_guard: *banner_guard,
                observe_after: *observe_after,
                som: *som,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            if targets.len() == 2 {
                if let (Ok(x), Ok(y)) = (targets[0].parse::<f64>(), targets[1].parse::<f64>()) {
                    act.x = Some(x);
                    act.y = Some(y);
                } else {
                    act.selector = Some(Value::String(targets.join(" ")));
                }
            } else if targets[0].starts_with("@e") {
                act.element_ref = Some(targets[0].clone());
            } else {
                act.selector = Some(Value::String(targets.join(" ")));
            }
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Swipe {
            swipe_args,
            coord_space,
            duration,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let mut act = AndroidAction {
                action: "swipe".into(),
                serial: cli.serial.clone(),
                coord_space: Some(coord_space.clone()),
                duration: Some(*duration),
                display_id: *display_id,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            if swipe_args.len() == 4 {
                act.x = swipe_args[0].parse().ok();
                act.y = swipe_args[1].parse().ok();
                act.x2 = swipe_args[2].parse().ok();
                act.y2 = swipe_args[3].parse().ok();
            } else {
                act.direction = Some(swipe_args[0].clone());
            }
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Stroke {
            points,
            svg_path,
            x,
            y,
            width,
            height,
            scale,
            gap_ms,
            coord_space,
            duration,
            steps,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let act = if let Some(svg) = svg_path {
                AndroidAction {
                    action: "svg_path".into(),
                    serial: cli.serial.clone(),
                    svg_path: Some(svg.clone()),
                    x: *x,
                    y: *y,
                    width: *width,
                    height: *height,
                    scale: *scale,
                    gap_ms: *gap_ms,
                    coord_space: Some(coord_space.clone()),
                    duration: *duration,
                    steps: *steps,
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: sk,
                    ..Default::default()
                }
            } else {
                let raw = match points.as_deref() {
                    Some(p) => p,
                    None => {
                        return Some(Err(CoreError::coded(
                            "INVALID_PARAMS",
                            "stroke requires either --points <JSON> or --svg-path <SVG d>",
                        )));
                    }
                };
                let parsed: Vec<agent_android_core::StrokePoint> = match serde_json::from_str(raw) {
                    Ok(v) => v,
                    Err(e) => {
                        return Some(Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("invalid --points JSON array: {e}"),
                        )));
                    }
                };
                AndroidAction {
                    action: "stroke".into(),
                    serial: cli.serial.clone(),
                    points: Some(parsed),
                    coord_space: Some(coord_space.clone()),
                    duration: *duration,
                    steps: *steps,
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: sk,
                    ..Default::default()
                }
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Scroll {
            direction,
            until,
            max,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let act = AndroidAction {
                action: "scroll".into(),
                serial: cli.serial.clone(),
                direction: Some(direction.clone()),
                until: until.clone().map(Value::String),
                max_steps: Some(*max),
                display_id: *display_id,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Pinch {
            scale,
            x,
            y,
            coord_space,
            duration,
            steps,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let act = AndroidAction {
                action: "pinch".into(),
                serial: cli.serial.clone(),
                x: *x,
                y: *y,
                coord_space: Some(coord_space.clone()),
                scale: Some(*scale),
                duration: Some(*duration),
                steps: Some(*steps),
                display_id: *display_id,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Vdisplay {
            op,
            display_id,
            width,
            height,
            dpi,
            package,
            control_epoch,
        } => Some(Ok((
            "vdisplay",
            json!({
                "action": op,
                "display_id": display_id,
                "width": width,
                "height": height,
                "dpi": dpi,
                "package": package,
                "serial": cli.serial,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Type {
            text,
            type_method,
            clear,
            submit,
            verify,
            observe_after,
            control_epoch,
        } => {
            let act = AndroidAction {
                action: "type_text".into(),
                serial: cli.serial.clone(),
                text: Some(text.clone()),
                type_method: Some(type_method.clone()),
                clear: *clear,
                submit: *submit,
                verify: *verify,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Fill {
            target,
            text,
            type_method,
            clear,
            submit,
            verify,
            confirm_risky,
            observe_after,
            control_epoch,
        } => {
            let mut act = AndroidAction {
                action: "fill".into(),
                serial: cli.serial.clone(),
                text: Some(text.clone()),
                type_method: Some(type_method.clone()),
                clear: *clear,
                submit: *submit,
                verify: *verify,
                confirm_risky: *confirm_risky,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            if target.starts_with("@e") {
                act.element_ref = Some(target.clone());
            } else {
                act.selector = Some(Value::String(target.clone()));
            }
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::FillSecret {
            alias,
            provider,
            allowed_package,
            allow_any_non_sensitive,
            target_ref,
            selector,
            x,
            y,
            clear,
            submit,
            observation_id,
            control_epoch,
        } => {
            let req = FillSecretRequest {
                alias: alias.clone(),
                provider: provider.clone(),
                allowed_packages: allowed_package.clone(),
                allow_any_non_sensitive: *allow_any_non_sensitive,
                target_ref: target_ref.clone(),
                selector: selector.clone(),
                x: *x,
                y: *y,
                clear: *clear,
                submit: *submit,
                observation_id: observation_id.clone(),
                serial: cli.serial.clone(),
                session_key: sk,
                control_epoch: *control_epoch,
            };
            Some(
                serde_json::to_value(req)
                    .map(|v| ("fill_secret", v))
                    .map_err(Into::into),
            )
        }
        Commands::Key {
            key,
            count,
            hold,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let act = AndroidAction {
                action: "press_key".into(),
                serial: cli.serial.clone(),
                key: Some(key.clone()),
                count: Some(*count),
                hold: Some(*hold),
                display_id: *display_id,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Button {
            button,
            hold,
            display_id,
            control_epoch,
        } => {
            let act = AndroidAction {
                action: "press_button".into(),
                serial: cli.serial.clone(),
                button: Some(button.clone()),
                hold: Some(*hold),
                display_id: *display_id,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Home { control_epoch } => Some(Ok((
            "act",
            json!({
                "action": "home",
                "serial": cli.serial,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Back { control_epoch } => Some(Ok((
            "act",
            json!({
                "action": "back",
                "serial": cli.serial,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Rotate {
            direction,
            control_epoch,
        } => Some(Ok((
            "act",
            json!({
                "action": "rotate",
                "serial": cli.serial,
                "direction": direction,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Launch {
            package,
            uri,
            component,
            kill_existing,
            clear_task,
            display_id,
            confirm_risky,
            observe_after,
            control_epoch,
        } => {
            let act = AndroidAction {
                action: "launch_app".into(),
                serial: cli.serial.clone(),
                package: package.clone(),
                uri: uri.clone(),
                component: component.clone(),
                kill_existing: *kill_existing,
                clear_task: *clear_task,
                display_id: *display_id,
                confirm_risky: *confirm_risky,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: sk,
                ..Default::default()
            };
            Some(
                serde_json::to_value(act)
                    .map(|v| ("act", v))
                    .map_err(Into::into),
            )
        }
        Commands::Terminate {
            package,
            confirm_risky,
            control_epoch,
        } => Some(Ok((
            "act",
            json!({
                "action": "terminate_app",
                "serial": cli.serial,
                "package": package,
                "confirm_risky": confirm_risky,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Batch {
            file,
            steps,
            args,
            continue_on_error,
            observe_after,
            som,
            control_epoch,
        } => {
            let raw = if let Some(p) = file {
                match std::fs::read_to_string(p) {
                    Ok(s) => s,
                    Err(e) => return Some(Err(e.into())),
                }
            } else if let Some(s) = steps {
                s.clone()
            } else {
                return Some(Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "batch requires --file <path> or --steps <json>.",
                )));
            };
            let parsed_steps: Vec<Value> = match serde_json::from_str(&raw) {
                Ok(v) => v,
                Err(e) => return Some(Err(e.into())),
            };
            let parsed_args: Option<Value> = match args {
                Some(a) => match serde_json::from_str::<Value>(a) {
                    Ok(v) => Some(v),
                    Err(e) => return Some(Err(e.into())),
                },
                None => None,
            };
            Some(Ok((
                "batch",
                json!({
                    "steps": parsed_steps,
                    "args": parsed_args,
                    "stop_on_error": !continue_on_error,
                    "observe_after": observe_after,
                    "som": som,
                    "serial": cli.serial,
                    "control_epoch": control_epoch,
                    "session_key": sk,
                }),
            )))
        }
        Commands::Wait {
            text,
            gone_text,
            selector,
            screen_changed,
            since_observation_id,
            condition,
            display_id,
            timeout,
            interval,
        } => {
            let parsed_condition = match condition {
                Some(raw) => match serde_json::from_str::<Postcondition>(raw) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        return Some(Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("Invalid wait --condition AST: {e}"),
                        )));
                    }
                },
                None => None,
            };
            Some(Ok((
                "wait",
                json!({
                    "serial": cli.serial,
                    "text": text,
                    "gone_text": gone_text,
                    "selector": selector,
                    "screen_changed": screen_changed,
                    "since_observation_id": since_observation_id,
                    "condition": parsed_condition,
                    "display_id": display_id,
                    "timeout": timeout,
                    "interval": interval,
                }),
            )))
        }
        Commands::WaitAuth {
            until_unlocked,
            timeout,
            interval,
            settle,
            expect_text,
            expect_selector,
        } => Some(Ok((
            "wait_auth",
            json!({
                "serial": cli.serial,
                "until_unlocked": until_unlocked,
                "timeout": timeout,
                "interval": interval,
                "settle": settle,
                "expect_text": expect_text,
                "expect_selector": expect_selector,
            }),
        ))),
        Commands::WaitReady {
            gone_package,
            auto_acquire,
            owner,
            reason,
            ttl,
            timeout,
            interval,
            control_epoch,
        } => Some(Ok((
            "wait_ready",
            json!({
                "serial": cli.serial,
                "session_key": sk,
                "owner": owner,
                "reason": reason,
                "ttl": ttl,
                "gone_package": gone_package,
                "auto_acquire": auto_acquire,
                "timeout": timeout,
                "interval": interval,
                "control_epoch": control_epoch,
            }),
        ))),
        // Unified local manual stop / pause / estop / resume always mutate local runtime state
        // directly (daemon IPC `pause` only releases inputs and IPC `estop_trigger` is OPERATOR_ONLY).
        Commands::Stop { .. } => None,
        Commands::Pause { .. } => None,
        Commands::Resume => None,
        Commands::Estop { clear: true, .. } => None,
        Commands::Estop { status: true, .. } => Some(Ok(("estop_status", json!({})))),
        Commands::Estop {
            status: false,
            clear: false,
            ..
        } => None,
        Commands::Quarantine { action } => {
            if matches!(action.trim().to_ascii_lowercase().as_str(), "status" | "") {
                Some(Ok(("quarantine_status", json!({ "serial": cli.serial }))))
            } else {
                None
            }
        }
        // P1-1: `say` pushes directly to local `SteeringQueue` (daemon RPC blocks `steering_push` as OPERATOR_ONLY).
        Commands::Say { .. } => None,
        // Local operator-only approval card decision & receipt issuance (never over daemon/MCP).
        Commands::Approvals { .. } => None,
        Commands::Lock {
            operation,
            owner,
            reason,
            ttl,
            auto_acquire,
            end_keep_awake,
            timeout,
        } => Some(Ok((
            "control_lock",
            json!({
                "operation": operation,
                "serial": cli.serial,
                "session_key": sk,
                "owner": owner,
                "reason": reason,
                "ttl": ttl,
                "auto_acquire": auto_acquire,
                "end_keep_awake": end_keep_awake,
                "timeout": timeout,
            }),
        ))),
        Commands::PairWifi {
            host_port,
            pairing_code,
            control_epoch,
        } => Some(Ok((
            "connect",
            json!({
                "action": "pair",
                "target": host_port,
                "pairing_code": pairing_code,
                "session_key": sk,
                "control_epoch": control_epoch,
            }),
        ))),
        Commands::Connect {
            action,
            target,
            control_epoch,
        } => Some(Ok((
            "connect",
            json!({
                "action": action,
                "target": target,
                "session_key": sk,
                "control_epoch": control_epoch,
            }),
        ))),
        Commands::Dnd {
            action,
            control_epoch,
        } => Some(Ok((
            "dnd",
            json!({
                "action": action,
                "serial": cli.serial,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Logcat {
            action,
            pid,
            tag,
            level,
            grep,
            after,
            max,
            tail,
            output,
        } => Some(Ok((
            "logcat",
            json!({
                "action": action,
                "serial": cli.serial,
                "pid": pid,
                "tags": tag,
                "level": level,
                "grep": grep,
                "after": after,
                "max": max,
                "tail": tail,
                "output_path": resolve_cli_path_against_cwd(output.as_deref()),
            }),
        ))),
        Commands::Record {
            action,
            output,
            max_seconds,
            control_epoch,
        } => Some(Ok((
            "record",
            json!({
                "action": action,
                "serial": cli.serial,
                "output_path": resolve_cli_path_against_cwd(output.as_deref()),
                "max_seconds": max_seconds,
                "control_epoch": control_epoch,
                "session_key": sk,
            }),
        ))),
        Commands::Diagnose {
            device,
            output,
            html,
            html_out,
            timeline,
            timeline_out,
            otel_out,
        } => {
            let html_path = diagnose_html_path(cli, *html, html_out.as_deref());
            let timeline_path = diagnose_timeline_path(cli, *timeline, timeline_out.as_deref());
            Some(Ok((
                "diagnose",
                json!({
                    "include_device": device,
                    "output_path": resolve_cli_path_against_cwd(output.as_deref()),
                    "html_output_path": resolve_cli_path_against_cwd(html_path.as_deref()),
                    "timeline_output_path": resolve_cli_path_against_cwd(timeline_path.as_deref()),
                    "otel_output_path": resolve_cli_path_against_cwd(otel_out.as_deref()),
                    "serial": cli.serial,
                }),
            )))
        }
        Commands::AssertVisual { prompt, allow_vlm } => Some(Ok((
            "visual_assert",
            json!({
                "prompt": prompt,
                "allow_vlm": allow_vlm,
                "serial": cli.serial,
                "session_key": sk,
            }),
        ))),
        Commands::QueryVisual { prompt, allow_vlm } => Some(Ok((
            "visual_query",
            json!({
                "prompt": prompt,
                "allow_vlm": allow_vlm,
                "serial": cli.serial,
                "session_key": sk,
            }),
        ))),
        Commands::GroundVisual {
            goal,
            allow_vlm,
            execute,
            confirm_risky,
            control_epoch,
        } => Some(Ok((
            "visual_ground",
            json!({
                "goal": goal,
                "allow_vlm": allow_vlm,
                "execute": execute,
                "confirm_risky": confirm_risky,
                "control_epoch": control_epoch,
                "serial": cli.serial,
                "session_key": sk,
            }),
        ))),
        Commands::Audio {
            duration_ms,
            transcribe,
            source,
        } => Some(Ok((
            "audio_listen",
            json!({
                "duration_ms": duration_ms,
                "transcribe": transcribe,
                "source": source,
                "serial": cli.serial,
                "session_key": sk,
            }),
        ))),
        Commands::Otg {
            action,
            text,
            dx,
            dy,
            buttons,
            x,
            y,
            control_epoch,
        } => Some(Ok((
            "otg",
            json!({
                "action": action,
                "text": text,
                "dx": dx,
                "dy": dy,
                "buttons": buttons,
                "x": x,
                "y": y,
                "serial": cli.serial,
                "session_key": sk,
                "control_epoch": control_epoch,
            }),
        ))),
        Commands::VisionDag {
            file,
            entry,
            max_steps,
            execute,
            confirm_risky,
            control_epoch,
        } => match std::fs::read_to_string(file) {
            Ok(dag_json) => Some(Ok((
                "vision_dag",
                json!({
                    "dag_json": dag_json,
                    "entry_node": entry,
                    "max_steps": max_steps,
                    "execute": execute,
                    "confirm_risky": confirm_risky,
                    "control_epoch": control_epoch,
                    "serial": cli.serial,
                    "session_key": sk,
                }),
            ))),
            Err(err) => Some(Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Failed to read VisionDAG file {}: {err}", file.display()),
            ))),
        },
        Commands::Script {
            code,
            name,
            list,
            show,
            args,
            timeout,
        } => {
            if *list || show.is_some() {
                return None;
            }
            let parsed_args: Map<String, Value> = match args {
                Some(raw) => match serde_json::from_str(raw) {
                    Ok(m) => m,
                    Err(err) => {
                        return Some(Err(CoreError::coded(
                            "INVALID_PARAMS",
                            format!("Invalid script --args JSON: {err}"),
                        )));
                    }
                },
                None => Map::new(),
            };
            Some(Ok((
                "script",
                json!({
                    "code": code,
                    "name": name,
                    "args": parsed_args,
                    "serial": cli.serial,
                    "timeout_s": timeout,
                    "session_key": sk,
                    "read_only": !cli.allow_control,
                }),
            )))
        }
        Commands::Bench { .. }
        | Commands::Flow { .. }
        | Commands::Fleet { .. }
        | Commands::Canvas(_)
        | Commands::Repl
        | Commands::Schema { .. }
        | Commands::Daemon { .. }
        | Commands::Mcp { .. }
        | Commands::AddMcp { .. }
        | Commands::ServeMirror { .. }
        | Commands::Completions { .. }
        | Commands::Upgrade { .. }
        | Commands::Share { .. }
        | Commands::Trajectory(_) => None,
    }
}

/// JSON "ready" envelope printed by `serve-mirror` once the loopback listener is bound.
fn mirror_ready_envelope(host: String, port: u16, url: String) -> Value {
    json!({
        "ok": true,
        "outcome": "done",
        "url": url,
        "host": host,
        "port": port,
        "privacy_curtain": true,
        "takeover_endpoint": "/api/takeover",
        "resume_over_http": false,
    })
}

/// `add-mcp <client>`: add / update / remove the `agent-android` MCP server entry.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_add_mcp(
    client: &str,
    config_path: Option<PathBuf>,
    project_dir: Option<PathBuf>,
    binary_path: Option<String>,
    allow_control: bool,
    profile: &str,
    dry_run: bool,
    remove: bool,
) -> CoreResult<Value> {
    run_add_mcp_v2(
        client,
        config_path,
        project_dir,
        binary_path,
        allow_control,
        profile,
        None,
        None,
        dry_run,
        remove,
    )
}

/// `add-mcp` v2 supporting single/multi/all targets (`openclaw`, `claude-code`, etc.) and `--http`.
#[allow(clippy::too_many_arguments)]
fn run_add_mcp_v2(
    client: &str,
    config_path: Option<PathBuf>,
    project_dir: Option<PathBuf>,
    binary_path: Option<String>,
    allow_control: bool,
    profile: &str,
    http_url: Option<String>,
    bearer_token: Option<String>,
    dry_run: bool,
    remove: bool,
) -> CoreResult<Value> {
    let invalid = |err: anyhow::Error| CoreError::coded("INVALID_PARAMS", format!("{err:#}"));
    let targets = add_mcp::McpClient::parse_list(client).map_err(invalid)?;
    let mut base = add_mcp::AddMcpOptions::new(targets[0]);
    base.config_path = config_path;
    base.project_dir = project_dir;
    base.binary_path = binary_path;
    base.allow_control = allow_control;
    base.profile = Some(profile.to_string());
    base.http_url = http_url;
    base.bearer_token = bearer_token;
    base.dry_run = dry_run;
    base.remove = remove;

    if targets.len() == 1 {
        let result = add_mcp::add_mcp(&base)
            .map_err(|err| CoreError::coded("ADD_MCP_FAILED", format!("{err:#}")))?;
        let mut value = serde_json::to_value(result)?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("outcome".into(), Value::String("done".into()));
        }
        return Ok(value);
    }

    let results = add_mcp::add_mcp_many(&targets, &base)
        .map_err(|err| CoreError::coded("ADD_MCP_FAILED", format!("{err:#}")))?;
    Ok(json!({
        "ok": true,
        "outcome": "done",
        "dry_run": dry_run,
        "allow_control": allow_control,
        "profile": profile,
        "transport": if base.http_url.is_some() { "http" } else { "stdio" },
        "registered": results,
    }))
}

fn parse_mirror_bind(raw: &str) -> CoreResult<(String, u16)> {
    let trimmed = raw.trim();
    let (host, port_str) = if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((ipv6, after)) = rest.split_once("]:") else {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Invalid --bind {raw:?}; expected [::1]:PORT or 127.0.0.1:PORT"),
            ));
        };
        (ipv6.to_string(), after)
    } else if let Some((h, p)) = trimmed.rsplit_once(':') {
        (h.to_string(), p)
    } else {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid --bind {raw:?}; expected HOST:PORT (e.g. 127.0.0.1:8787)"),
        ));
    };
    let port = port_str.parse::<u16>().map_err(|_| {
        CoreError::coded("INVALID_PARAMS", format!("Invalid port in --bind {raw:?}"))
    })?;
    mirror::validate_loopback_bind(&host)
        .map_err(|e| CoreError::coded("INVALID_PARAMS", format!("{e:#}")))?;
    Ok((host, port))
}

/// Pure-Rust shell completion generator walking Clap's cached `Cli::command()` metadata.
fn generate_shell_completions(shell: &str) -> CoreResult<String> {
    let cmd = cached_cli_command();
    let bin = cmd.get_name().to_string();
    let subcommands: Vec<(String, String)> = cmd
        .get_subcommands()
        .filter(|sc| !sc.is_hide_set())
        .flat_map(|sc| {
            let about = sc
                .get_about()
                .map(|a| a.to_string().replace(['\'', '"'], ""))
                .unwrap_or_default();
            let mut entries = vec![(sc.get_name().to_string(), about.clone())];
            for alias in sc.get_all_aliases() {
                entries.push((alias.to_string(), about.clone()));
            }
            entries
        })
        .collect();
    let global_flags: Vec<String> = cmd
        .get_arguments()
        .filter_map(|a| a.get_long().map(|l| format!("--{l}")))
        .collect();

    match shell.trim().to_ascii_lowercase().as_str() {
        "bash" => {
            let sub_words = subcommands
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let flag_words = global_flags.join(" ");
            Ok(format!(
                "# bash completion for {bin} (generated by `{bin} completions bash`)\n\
_{bin_fn}_completions() {{\n\
    local cur=\"${{COMP_WORDS[COMP_CWORD]}}\"\n\
    local cmds=\"{sub_words}\"\n\
    local flags=\"{flag_words}\"\n\
    if [[ ${{COMP_CWORD}} -eq 1 ]]; then\n\
        COMPREPLY=( $(compgen -W \"${{cmds}} ${{flags}}\" -- \"${{cur}}\") )\n\
        return 0\n\
    fi\n\
    COMPREPLY=( $(compgen -W \"${{flags}} ${{cmds}}\" -- \"${{cur}}\") )\n\
}}\n\
complete -F _{bin_fn}_completions {bin}\n",
                bin_fn = bin.replace('-', "_")
            ))
        }
        "zsh" => {
            let mut out = format!(
                "#compdef {bin}\n# zsh completion for {bin}\n_{bin_fn}() {{\n    local -a commands\n    commands=(\n",
                bin_fn = bin.replace('-', "_")
            );
            for (name, about) in &subcommands {
                let desc = about.replace(':', " -");
                out.push_str(&format!("        '{name}:{desc}'\n"));
            }
            out.push_str("    )\n    _describe 'command' commands\n}\ncompdef _");
            out.push_str(&bin.replace('-', "_"));
            out.push(' ');
            out.push_str(&bin);
            out.push('\n');
            Ok(out)
        }
        "fish" => {
            let mut out = format!("# fish completion for {bin}\n");
            for (name, about) in &subcommands {
                out.push_str(&format!(
                    "complete -c {bin} -n '__fish_use_subcommand' -a '{name}' -d '{about}'\n"
                ));
            }
            for flag in &global_flags {
                let bare = flag.trim_start_matches("--");
                out.push_str(&format!("complete -c {bin} -l '{bare}'\n"));
            }
            Ok(out)
        }
        "powershell" => {
            let quoted_cmds = subcommands
                .iter()
                .map(|(n, _)| format!("'{n}'"))
                .collect::<Vec<_>>()
                .join(", ");
            Ok(format!(
                "# PowerShell completion for {bin}\n\
Register-ArgumentCompleter -Native -CommandName '{bin}' -ScriptBlock {{\n\
    param($wordToComplete, $commandAst, $cursorPosition)\n\
    $commands = @({quoted_cmds})\n\
    $commands | Where-Object {{ $_ -like \"$wordToComplete*\" }} | ForEach-Object {{\n\
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)\n\
    }}\n\
}}\n"
            ))
        }
        other => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported shell {other:?}; expected bash, zsh, fish, or powershell"),
        )),
    }
}

fn parse_semver_triplet(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches('v');
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    Some((major, minor, patch))
}

fn detect_install_method(exe_path: Option<&Path>) -> &'static str {
    let Some(path) = exe_path else {
        return "direct";
    };
    let s = path.to_string_lossy().to_ascii_lowercase();
    if s.contains("homebrew") || s.contains("/cellar/") || s.contains("/linuxbrew/") {
        "homebrew"
    } else if s.contains("node_modules") || s.contains(".npm") {
        "npm"
    } else if s.contains(".cargo") {
        "cargo"
    } else {
        "direct"
    }
}

fn parse_sha256sums_entry(sums_text: &str, archive_name: &str) -> Option<String> {
    for line in sums_text.lines() {
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else { continue };
        let Some(file) = parts.next() else { continue };
        let normalized = file.trim_start_matches('*');
        if normalized == archive_name
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Minimal pure-Rust FIPS 180-4 SHA-256 digest (keeps `agent-android` CLI free of extra deps).
fn sha256_digest_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn verify_sha256_bytes(bytes: &[u8], expected_hex: &str) -> bool {
    let digest = sha256_digest_bytes(bytes);
    let actual: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    actual.eq_ignore_ascii_case(expected_hex.trim())
}

struct TempUpgradeDir(PathBuf);

impl TempUpgradeDir {
    fn create() -> std::io::Result<Self> {
        let mut nonce = [0u8; 8];
        let _ = getrandom::fill(&mut nonce);
        let suffix: String = nonce.iter().map(|b| format!("{b:02x}")).collect();
        let path = std::env::temp_dir().join(format!(
            "agent-android-upgrade-{}-{suffix}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700));
        }
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempUpgradeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn current_release_platform_archive(tag: &str) -> Option<&'static str> {
    let _ = tag;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Some("darwin-arm64.tar.gz")
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Some("linux-x86_64.tar.gz")
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        Some("linux-arm64.tar.gz")
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        Some("windows-x86_64.zip")
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        Some("windows-arm64.zip")
    }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "aarch64"),
    )))]
    {
        None
    }
}

fn run_upgrade_command(
    check_only: bool,
    requested_version: Option<&str>,
    install_dir: Option<&Path>,
    mock: bool,
) -> CoreResult<Value> {
    let current = env!("CARGO_PKG_VERSION");
    let exe_path = std::env::current_exe().ok();
    let install_method = detect_install_method(exe_path.as_deref());
    let dest_dir = install_dir
        .map(PathBuf::from)
        .or_else(|| {
            exe_path
                .as_deref()
                .and_then(Path::parent)
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| PathBuf::from(".local/bin"));

    let resolved_tag = if let Some(v) = requested_version.map(str::trim).filter(|s| !s.is_empty()) {
        if v.starts_with('v') {
            v.to_string()
        } else {
            format!("v{v}")
        }
    } else if mock {
        format!("v{current}")
    } else {
        let out = std::process::Command::new("curl")
            .args([
                "-fsSL",
                "-H",
                "Accept: application/vnd.github+json",
                "https://api.github.com/repos/minpeter/agent-android/releases/latest",
            ])
            .output();
        match out {
            Ok(o) if o.status.success() => serde_json::from_slice::<Value>(&o.stdout)
                .ok()
                .and_then(|v| {
                    v.get("tag_name")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_else(|| format!("v{current}")),
            _ => format!("v{current}"),
        }
    };

    let update_available = match (
        parse_semver_triplet(current),
        parse_semver_triplet(&resolved_tag),
    ) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    };

    let platform_suffix = current_release_platform_archive(&resolved_tag);
    let archive_name = platform_suffix
        .map(|s| format!("agent-android-{resolved_tag}-{s}"))
        .unwrap_or_else(|| format!("agent-android-{resolved_tag}-unsupported"));
    let base_url =
        format!("https://github.com/minpeter/agent-android/releases/download/{resolved_tag}");
    let archive_url = format!("{base_url}/{archive_name}");
    let checksums_url = format!("{base_url}/SHA256SUMS");

    let recommended_command = match install_method {
        "homebrew" => "brew upgrade minpeter/tap/agent-android".to_string(),
        "npm" => "npm install -g agent-android@latest".to_string(),
        "cargo" => "cargo binstall agent-android".to_string(),
        _ => format!(
            "AGENT_ANDROID_VERSION={resolved_tag} AGENT_ANDROID_INSTALL_DIR={} curl -LsSf https://raw.githubusercontent.com/minpeter/agent-android/main/scripts/install.sh | bash",
            dest_dir.display()
        ),
    };

    if check_only || mock || install_method != "direct" {
        return Ok(json!({
            "ok": true,
            "outcome": "done",
            "check_only": check_only,
            "current_version": current,
            "latest_version": resolved_tag.trim_start_matches('v'),
            "latest_tag": resolved_tag,
            "update_available": update_available,
            "install_method": install_method,
            "install_dir": dest_dir.display().to_string(),
            "archive_url": archive_url,
            "checksums_url": checksums_url,
            "recommended_command": recommended_command,
            "upgraded": false,
        }));
    }

    if !update_available && requested_version.is_none() {
        return Ok(json!({
            "ok": true,
            "outcome": "done",
            "current_version": current,
            "latest_version": resolved_tag.trim_start_matches('v'),
            "update_available": false,
            "install_method": install_method,
            "upgraded": false,
            "message": "Already up to date.",
        }));
    }

    if platform_suffix.is_none() || cfg!(windows) {
        return Ok(json!({
            "ok": true,
            "outcome": "done",
            "current_version": current,
            "latest_tag": resolved_tag,
            "update_available": update_available,
            "upgraded": false,
            "recommended_command": recommended_command,
            "message": "Automatic in-place binary replacement is supported on Linux/macOS tar.gz archives; run recommended_command.",
        }));
    }

    // Download archive + SHA256SUMS, verify SHA256 fail-closed, and extract via tar.
    let tmp = TempUpgradeDir::create()
        .map_err(|e| CoreError::coded("UPGRADE_FAILED", format!("tempdir failed: {e}")))?;
    let archive_path = tmp.path().join(&archive_name);
    let sums_path = tmp.path().join("SHA256SUMS");

    for (url, out_path) in [(&archive_url, &archive_path), (&checksums_url, &sums_path)] {
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "--proto", "=https", "--tlsv1.2", "-o"])
            .arg(out_path)
            .arg(url)
            .status()
            .map_err(|e| CoreError::coded("UPGRADE_FAILED", format!("curl failed: {e}")))?;
        if !status.success() {
            return Err(CoreError::coded(
                "UPGRADE_FAILED",
                format!("Failed downloading {url}"),
            ));
        }
    }

    let sums_text = std::fs::read_to_string(&sums_path).map_err(|e| {
        CoreError::coded("UPGRADE_FAILED", format!("Failed reading SHA256SUMS: {e}"))
    })?;
    let expected = parse_sha256sums_entry(&sums_text, &archive_name).ok_or_else(|| {
        CoreError::coded(
            "CHECKSUM_MISSING",
            format!("Checksum entry for {archive_name} missing in SHA256SUMS"),
        )
    })?;
    let archive_bytes = std::fs::read(&archive_path)
        .map_err(|e| CoreError::coded("UPGRADE_FAILED", format!("Failed reading archive: {e}")))?;
    if !verify_sha256_bytes(&archive_bytes, &expected) {
        return Err(CoreError::coded(
            "CHECKSUM_MISMATCH",
            format!("SHA256 verification failed for {archive_name}"),
        ));
    }

    let tar_status = std::process::Command::new("tar")
        .args(["-xzf"])
        .arg(&archive_path)
        .arg("-C")
        .arg(tmp.path())
        .status()
        .map_err(|e| CoreError::coded("UPGRADE_FAILED", format!("tar extraction failed: {e}")))?;
    if !tar_status.success() {
        return Err(CoreError::coded("UPGRADE_FAILED", "tar extraction failed"));
    }

    let extracted_dir = tmp.path().join(archive_name.trim_end_matches(".tar.gz"));
    std::fs::create_dir_all(&dest_dir)
        .map_err(|e| CoreError::coded("UPGRADE_FAILED", format!("create_dir_all failed: {e}")))?;
    for bin_name in ["agent-android", "agent-android-mcp"] {
        let src = extracted_dir.join(bin_name);
        if src.is_file() {
            let staging = dest_dir.join(format!("{bin_name}.new"));
            let target = dest_dir.join(bin_name);
            std::fs::copy(&src, &staging)
                .map_err(|e| CoreError::coded("UPGRADE_FAILED", format!("copy {bin_name}: {e}")))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&staging, std::fs::Permissions::from_mode(0o755));
            }
            std::fs::rename(&staging, &target).map_err(|e| {
                CoreError::coded("UPGRADE_FAILED", format!("rename {bin_name}: {e}"))
            })?;
        }
    }

    Ok(json!({
        "ok": true,
        "outcome": "done",
        "current_version": current,
        "installed_tag": resolved_tag,
        "sha256_verified": true,
        "install_dir": dest_dir.display().to_string(),
        "upgraded": true,
    }))
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{bin}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

fn run_share_command(provider: &str, host: &str, port: u16, dry_run: bool) -> CoreResult<Value> {
    if port == 0 {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            "--port must be a non-zero local loopback port (e.g. 8765)",
        ));
    }
    mirror::validate_loopback_bind(host)
        .map_err(|e| CoreError::coded("INVALID_PARAMS", format!("{e:#}")))?;

    let normalized_host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    let target_url = format!("http://{normalized_host}:{port}");
    let (bin, args) = match provider {
        "tailscale" => (
            "tailscale",
            vec!["serve".to_string(), "--bg".to_string(), target_url.clone()],
        ),
        "cloudflare" => (
            "cloudflared",
            vec![
                "tunnel".to_string(),
                "--url".to_string(),
                target_url.clone(),
            ],
        ),
        other => {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported share --provider {other:?}; expected tailscale or cloudflare"),
            ));
        }
    };
    let binary_path = find_on_path(bin);
    let command_preview = format!("{bin} {}", args.join(" "));
    let security = json!({
        "loopback_target_only": true,
        "operator_only_resume_blocked": true,
        "requires_bearer_or_session_token": true,
        "privacy_curtain_fail_closed": true,
    });

    if dry_run {
        return Ok(json!({
            "ok": true,
            "outcome": "done",
            "dry_run": true,
            "provider": provider,
            "target_url": target_url,
            "binary": bin,
            "binary_found": binary_path.is_some(),
            "command": command_preview,
            "args": args,
            "security": security,
        }));
    }

    let Some(resolved_bin) = binary_path else {
        return Err(CoreError::coded(
            "DEPENDENCY_MISSING",
            format!(
                "Required connector binary `{bin}` not found on PATH; install `{bin}` or re-run with --dry-run"
            ),
        ));
    };
    let output = std::process::Command::new(&resolved_bin)
        .args(&args)
        .output()
        .map_err(|e| CoreError::coded("SHARE_FAILED", format!("Failed launching {bin}: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(CoreError::coded(
            "SHARE_FAILED",
            format!("{bin} exited with {}: {stderr}", output.status),
        ));
    }
    Ok(json!({
        "ok": true,
        "outcome": "done",
        "dry_run": false,
        "provider": provider,
        "target_url": target_url,
        "command": command_preview,
        "stdout": String::from_utf8_lossy(&output.stdout).trim().to_string(),
        "security": security,
    }))
}

fn is_secret_key_name(key: &str) -> bool {
    let norm = key.to_ascii_lowercase().replace(['-', '_'], "");
    [
        "token",
        "secret",
        "password",
        "passwd",
        "authorization",
        "apikey",
        "cookie",
        "bearer",
        "credential",
        "privatekey",
        "sessionkey",
    ]
    .iter()
    .any(|kw| norm.contains(kw))
}

fn scrub_diagnostic_string(raw: &str, home_dir: Option<&str>) -> String {
    let mut s = raw.to_string();
    if let Some(home) = home_dir.filter(|h| !h.is_empty()) {
        s = s.replace(home, "<HOME>");
    }
    if let Some(idx) = s.to_ascii_lowercase().find("bearer ") {
        let prefix = &s[..idx + 7];
        s = format!("{prefix}[REDACTED]");
    }
    if let Some(idx) = s.to_ascii_lowercase().find("token=") {
        let prefix = &s[..idx + 6];
        s = format!("{prefix}[REDACTED]");
    }
    s
}

fn sanitize_diagnostic_value(val: &Value, home_dir: Option<&str>) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if is_secret_key_name(k) {
                    out.insert(k.clone(), Value::String("[REDACTED]".into()));
                } else {
                    out.insert(k.clone(), sanitize_diagnostic_value(v, home_dir));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| sanitize_diagnostic_value(v, home_dir))
                .collect(),
        ),
        Value::String(s) => Value::String(scrub_diagnostic_string(s, home_dir)),
        other => other.clone(),
    }
}

fn write_doctor_diagnostic_bundle(
    bundle_path: &Path,
    doctor_report: &Value,
    capabilities_report: &Value,
    rt_dir: &Path,
) -> CoreResult<Value> {
    let home_str = dirs::home_dir().map(|p| p.display().to_string());
    let configured_env_keys: Vec<String> = std::env::vars()
        .map(|(k, _)| k)
        .filter(|k| k.starts_with("AGENT_ANDROID_"))
        .collect();
    let raw_bundle = json!({
        "schema_version": 1,
        "tool": "agent-android",
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "runtime_dir": rt_dir.display().to_string(),
        "env_keys_set": configured_env_keys,
        "doctor": doctor_report,
        "capabilities": capabilities_report,
    });
    let sanitized = sanitize_diagnostic_value(&raw_bundle, home_str.as_deref());
    let mut bytes = serde_json::to_vec_pretty(&sanitized)?;
    bytes.push(b'\n');
    write_private_bytes(bundle_path, &bytes)?;
    Ok(sanitized)
}

/// HTML report destination for `diagnose --html` / `--html-out <PATH>` (`None` = no HTML report).
fn diagnose_html_path(cli: &Cli, html: bool, html_out: Option<&str>) -> Option<String> {
    if let Some(path) = html_out.map(str::trim).filter(|p| !p.is_empty()) {
        return Some(path.to_string());
    }
    if !html {
        return None;
    }
    let rt = resolve_runtime_dir(cli.runtime_dir.as_deref());
    Some(
        rt.join(format!(
            "diagnose_{}.html",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
        ))
        .display()
        .to_string(),
    )
}

/// Interactive timeline HTML destination for `diagnose --timeline` / `--timeline-out <PATH>`.
fn diagnose_timeline_path(cli: &Cli, timeline: bool, timeline_out: Option<&str>) -> Option<String> {
    if let Some(path) = timeline_out.map(str::trim).filter(|p| !p.is_empty()) {
        return Some(path.to_string());
    }
    if !timeline {
        return None;
    }
    let rt = resolve_runtime_dir(cli.runtime_dir.as_deref());
    Some(
        rt.join(format!(
            "timeline_{}.html",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
        ))
        .display()
        .to_string(),
    )
}

/// Daemon RPC for `display-power` (kept out-of-line to bound `cli_to_daemon_rpc`'s stack frame).
#[inline(never)]
fn display_power_rpc(
    state: &str,
    display_id: Option<u32>,
    serial: Option<String>,
    session_key: Option<String>,
    control_epoch: Option<u64>,
) -> CoreResult<(&'static str, Value)> {
    let act = display_power_action(state, display_id, serial, session_key, control_epoch)?;
    Ok(("act", serde_json::to_value(act)?))
}

/// Build the `display_power` action for `display-power on|off [--display-id N]`.
fn display_power_action(
    state: &str,
    display_id: Option<u32>,
    serial: Option<String>,
    session_key: Option<String>,
    control_epoch: Option<u64>,
) -> CoreResult<AndroidAction> {
    let power_on = match state.trim().to_ascii_lowercase().as_str() {
        "on" => true,
        "off" => false,
        other => {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported display-power state '{other}' (expected on|off)."),
            ));
        }
    };
    Ok(AndroidAction {
        action: "display_power".into(),
        serial,
        power_on: Some(power_on),
        display_id,
        control_epoch,
        session_key,
        ..Default::default()
    })
}

fn is_cli_lock_exempt(cmd: &Commands) -> bool {
    matches!(
        cmd,
        Commands::Schema { .. }
            | Commands::Setup { .. }
            | Commands::Models(_)
            | Commands::Config(_)
            | Commands::Stop { .. }
            | Commands::Pause { .. }
            | Commands::Resume
            | Commands::Estop { .. }
            | Commands::Quarantine { .. }
            | Commands::Say { .. }
            | Commands::Approvals { .. }
            | Commands::Daemon { .. }
            | Commands::Trajectory(_)
            | Commands::Fleet { .. }
            | Commands::AddMcp { .. }
            | Commands::ServeMirror { .. }
            | Commands::Completions { .. }
            | Commands::Upgrade { .. }
            | Commands::Share { .. }
            | Commands::Repl
            | Commands::Mcp { .. }
            | Commands::Script { list: true, .. }
            | Commands::Script { show: Some(_), .. }
    )
}

fn build_client(cli: &Cli, rt_dir: &Path) -> Arc<AndroidClient> {
    build_client_with_mode(cli, rt_dir, "cli")
}

fn build_client_with_mode(
    cli: &Cli,
    rt_dir: &Path,
    runtime_mode: &'static str,
) -> Arc<AndroidClient> {
    let client = if cli.mock {
        AndroidClient::mock(
            cli.allow_control,
            cli.strict_block,
            cli.dry_run,
            cli.lock_package.clone(),
            Some(rt_dir),
        )
    } else {
        AndroidClient::adb_with_options(
            cli.serial.clone(),
            cli.allow_control,
            cli.strict_block,
            cli.dry_run,
            cli.lock_package.clone(),
            Some(rt_dir),
            cli.direct_adb,
        )
    };
    let client = if let Some(ref raw_mode) = cli.approval_mode {
        client.with_approval_mode(agent_android_core::ApprovalPolicyMode::from_env_value(
            Some(raw_mode.as_str()),
        ))
    } else {
        client
    };
    let user_cfg =
        config_file::load_config_at(&config_file::default_config_path()).unwrap_or_default();
    let default_lock_policy = user_cfg
        .parsed_lock_policy()
        .unwrap_or(agent_android_core::LockPolicy::Strict);
    let effective_lock_policy = cli
        .lock_policy
        .as_deref()
        .and_then(agent_android_core::LockPolicy::parse)
        .unwrap_or_else(|| agent_android_core::LockPolicy::from_env_or(default_lock_policy));
    let client = client.with_lock_policy(effective_lock_policy);
    let is_mock_target = cli.mock
        || cli
            .serial
            .as_deref()
            .is_some_and(agent_android_core::is_mock_device_id);
    let trajectory_cfg = TrajectoryConfig::resolve_for_target(
        cli.trajectory_dir.as_deref(),
        user_cfg.trajectory_capture_enabled(),
        user_cfg.trajectory_dir_path(),
        is_mock_target,
    );
    Arc::new(
        client
            .with_trajectory_config(trajectory_cfg, runtime_mode)
            .with_trajectory_dual_capture(user_cfg.trajectory_dual_capture_enabled()),
    )
}

async fn daemon_matches_explicit_trajectory(ep: &Path, explicit_dir: Option<&Path>) -> bool {
    let user_cfg =
        config_file::load_config_at(&config_file::default_config_path()).unwrap_or_default();
    let Some(cfg) = TrajectoryConfig::resolve_with_config(
        explicit_dir,
        user_cfg.trajectory_capture_enabled(),
        user_cfg.trajectory_dir_path(),
    ) else {
        return true;
    };
    let want = cfg.root_dir.display().to_string();
    call_ipc(ep, "trajectory_status", json!({}))
        .await
        .ok()
        .and_then(|v| v.get("trajectory_capture").cloned())
        .is_some_and(|st| {
            st.get("enabled").and_then(Value::as_bool) == Some(true)
                && st.get("root_dir").and_then(Value::as_str) == Some(want.as_str())
        })
}

fn non_blank_path(p: Option<&PathBuf>) -> Option<PathBuf> {
    let path = p?;
    if path.as_os_str().is_empty() {
        return None;
    }
    if let Some(s) = path.to_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(PathBuf::from(trimmed))
    } else {
        Some(path.clone())
    }
}

async fn run_trajectory_command(
    cli: &Cli,
    rt_dir: &Path,
    args: &TrajectoryArgs,
) -> CoreResult<Value> {
    match &args.action {
        TrajectoryAction::Status { dir } => {
            if !cli.no_daemon && !cli.mock && non_blank_path(dir.as_ref()).is_none() {
                let ep = default_ipc_endpoint(Some(rt_dir));
                if daemon_is_alive(&ep).await
                    && let Ok(res) = call_ipc(&ep, "trajectory_status", json!({})).await
                {
                    return Ok(res);
                }
            }
            let user_cfg = config_file::load_config_at(&config_file::default_config_path())
                .unwrap_or_default();
            let explicit_root = non_blank_path(dir.as_ref())
                .or_else(|| non_blank_path(cli.trajectory_dir.as_ref()));
            let cfg = TrajectoryConfig::resolve_with_config(
                explicit_root.as_deref(),
                user_cfg.trajectory_capture_enabled(),
                user_cfg.trajectory_dir_path(),
            );
            let status = agent_android_core::inspect_local_trajectory_status(
                cfg.as_ref(),
                cli.serial.as_deref(),
            );
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "trajectory_capture": status,
            }))
        }
        TrajectoryAction::List { dir, limit } => {
            let user_cfg = config_file::load_config_at(&config_file::default_config_path())
                .unwrap_or_default();
            let root = non_blank_path(dir.as_ref())
                .or_else(|| non_blank_path(cli.trajectory_dir.as_ref()))
                .or_else(|| {
                    TrajectoryConfig::resolve_with_config(
                        None,
                        user_cfg.trajectory_capture_enabled(),
                        user_cfg.trajectory_dir_path(),
                    )
                    .map(|c| c.root_dir)
                })
                .or_else(|| user_cfg.trajectory_dir_path().map(Path::to_path_buf))
                .ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        "No trajectory directory specified. Pass `--dir <DIR>` or `--trajectory-dir <DIR>`.",
                    )
                })?;
            let mut sessions = list_trajectory_sessions(&root)?;
            if *limit > 0 && sessions.len() > *limit {
                sessions.truncate(*limit);
            }
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "root_dir": root.display().to_string(),
                "count": sessions.len(),
                "sessions": sessions,
            }))
        }
        TrajectoryAction::Annotate {
            session_pos,
            session_id,
            dir,
            prompt,
            result,
            note,
            tags,
            taint,
            taint_reason,
        } => {
            let user_cfg = config_file::load_config_at(&config_file::default_config_path())
                .unwrap_or_default();
            let root = non_blank_path(dir.as_ref())
                .or_else(|| non_blank_path(cli.trajectory_dir.as_ref()))
                .or_else(|| TrajectoryConfig::resolve(None).map(|c| c.root_dir))
                .or_else(|| user_cfg.trajectory_dir_path().map(Path::to_path_buf));
            let target_session = session_pos.as_deref().unwrap_or(session_id.as_str());
            let session_opt = if target_session.eq_ignore_ascii_case("latest") {
                None
            } else {
                Some(target_session)
            };
            let session_dir = resolve_session_dir(root.as_deref(), session_opt)?;
            let manifest = annotate_trajectory_session(
                &session_dir,
                TrajectoryAnnotationUpdate {
                    user_prompt: prompt.clone(),
                    final_result: result.clone(),
                    note: note.clone(),
                    tags: tags.clone(),
                    tainted: *taint,
                    taint_reason: taint_reason.clone(),
                },
            )?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "session_dir": session_dir.display().to_string(),
                "manifest": manifest,
            }))
        }
        TrajectoryAction::RedactStep {
            session_pos,
            session_id,
            dir,
            seq,
            reason,
        } => {
            let user_cfg = config_file::load_config_at(&config_file::default_config_path())
                .unwrap_or_default();
            let root = non_blank_path(dir.as_ref())
                .or_else(|| non_blank_path(cli.trajectory_dir.as_ref()))
                .or_else(|| TrajectoryConfig::resolve(None).map(|c| c.root_dir))
                .or_else(|| user_cfg.trajectory_dir_path().map(Path::to_path_buf));
            let target_session = session_pos.as_deref().unwrap_or(session_id.as_str());
            let session_opt = if target_session.eq_ignore_ascii_case("latest") {
                None
            } else {
                Some(target_session)
            };
            let session_dir = resolve_session_dir(root.as_deref(), session_opt)?;
            let manifest = redact_trajectory_step(&session_dir, *seq, Some(reason.as_str()))?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "session_dir": session_dir.display().to_string(),
                "redacted_seq": seq,
                "reason": reason,
                "manifest": manifest,
            }))
        }
        TrajectoryAction::AttachTranscript {
            session_pos,
            session_id,
            dir,
            transcript,
            source,
            from_claude_hook,
        } => {
            let user_cfg = config_file::load_config_at(&config_file::default_config_path())
                .unwrap_or_default();
            let root = non_blank_path(dir.as_ref())
                .or_else(|| non_blank_path(cli.trajectory_dir.as_ref()))
                .or_else(|| TrajectoryConfig::resolve(None).map(|c| c.root_dir))
                .or_else(|| user_cfg.trajectory_dir_path().map(Path::to_path_buf));
            let target_session = session_pos.as_deref().unwrap_or(session_id.as_str());
            let session_opt = if target_session.eq_ignore_ascii_case("latest") {
                None
            } else {
                Some(target_session)
            };
            if *from_claude_hook {
                use std::io::Read;
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf).map_err(|e| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        format!("Failed to read Claude hook payload from stdin: {e}"),
                    )
                })?;
                let hook = parse_claude_hook_stdin(&buf)?;
                let transcript_path = transcript
                    .clone()
                    .or_else(|| hook.transcript_path.clone().map(PathBuf::from))
                    .ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "Claude hook stdin JSON did not contain `transcript_path` and `--transcript` was not passed.",
                        )
                    })?;
                let session_dir_opt = if session_opt.is_some() {
                    Some(resolve_session_dir(root.as_deref(), session_opt)?)
                } else {
                    let root_dir = root.as_deref().ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            "Pass `--dir <DIR>` or `--trajectory-dir <DIR>` with `--from-claude-hook`.",
                        )
                    })?;
                    agent_android_core::resolve_session_dir_for_hook(
                        root_dir,
                        &hook,
                        Some(&transcript_path),
                    )?
                };
                let Some(session_dir) = session_dir_opt else {
                    return Ok(json!({
                        "ok": true,
                        "outcome": "done",
                        "matched": false,
                        "reason": "no_matching_session",
                    }));
                };
                let effective_source = if source.eq_ignore_ascii_case("auto") {
                    "claude-code"
                } else {
                    source.as_str()
                };
                let report = agent_android_core::attach_agent_transcript_with_fallbacks(
                    &session_dir,
                    &transcript_path,
                    Some(effective_source),
                    None,
                    None,
                    hook.last_assistant_message.as_deref(),
                )?;
                return Ok(json!({
                    "ok": true,
                    "outcome": "done",
                    "matched": true,
                    "session_dir": session_dir.display().to_string(),
                    "attached": report,
                }));
            }

            let session_dir = resolve_session_dir(root.as_deref(), session_opt)?;
            let transcript_path = transcript.clone().ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    "Missing `--transcript <PATH>` (or pass `--from-claude-hook` with hook JSON on stdin).",
                )
            })?;
            let hint = if source.eq_ignore_ascii_case("auto") {
                None
            } else {
                Some(source.as_str())
            };
            let report = attach_agent_transcript(&session_dir, &transcript_path, hint, None, None)?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "matched": true,
                "session_dir": session_dir.display().to_string(),
                "attached": report,
            }))
        }
        TrajectoryAction::Compile {
            session_or_file,
            format,
            save_flow,
            dir,
            name,
        } => {
            let target_path = resolve_trajectory_input_path(cli, dir.as_deref(), session_or_file)?;
            let (manifest, steps) = load_trajectory_steps(&target_path)?;
            let fmt = TrajectoryCompileFormat::parse_str(format)?;
            let opts = TrajectoryCompileOptions {
                name: name.clone(),
                ..Default::default()
            };
            let compiled = match fmt {
                TrajectoryCompileFormat::Maestro => {
                    compile_trajectory_to_maestro_yaml(&steps, manifest.as_ref(), &opts)?
                }
                TrajectoryCompileFormat::QuickJs => {
                    compile_trajectory_to_quickjs(&steps, manifest.as_ref(), &opts)?
                }
            };
            if let Some(out_path) = save_flow {
                write_private_bytes(out_path, compiled.content.as_bytes())?;
            }
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "source_path": target_path.display().to_string(),
                "format": compiled.format.as_str(),
                "step_count": compiled.step_count,
                "skipped_steps": compiled.skipped_steps,
                "redacted_secrets_count": compiled.redacted_secrets_count,
                "parameters": compiled.parameters,
                "app_id": compiled.app_id,
                "saved_path": save_flow.as_ref().map(|p| p.display().to_string()),
                "content": compiled.content,
            }))
        }
        TrajectoryAction::ReplayHtml {
            session_or_file,
            output,
            dir,
            title,
        } => {
            let target_path = resolve_trajectory_input_path(cli, dir.as_deref(), session_or_file)?;
            let (manifest, steps) = load_trajectory_steps(&target_path)?;
            let html = render_session_replay_html(
                manifest.as_ref(),
                &steps,
                &SessionReplayOptions {
                    title: title.clone(),
                    ..Default::default()
                },
            );
            write_private_bytes(output, html.as_bytes())?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "source_path": target_path.display().to_string(),
                "output_path": output.display().to_string(),
                "step_count": steps.len(),
                "bytes": html.len(),
            }))
        }
    }
}

fn resolve_trajectory_input_path(
    cli: &Cli,
    dir: Option<&Path>,
    session_or_file: &str,
) -> CoreResult<PathBuf> {
    let direct = PathBuf::from(session_or_file);
    if direct.exists() {
        return Ok(direct);
    }
    let user_cfg =
        config_file::load_config_at(&config_file::default_config_path()).unwrap_or_default();
    let root = dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| non_blank_path(cli.trajectory_dir.as_ref()))
        .or_else(|| TrajectoryConfig::resolve(None).map(|c| c.root_dir))
        .or_else(|| user_cfg.trajectory_dir_path().map(Path::to_path_buf));
    let session_opt = if session_or_file.eq_ignore_ascii_case("latest") {
        None
    } else {
        Some(session_or_file)
    };
    resolve_session_dir(root.as_deref(), session_opt)
}

fn is_policy_error_code(code: &str) -> bool {
    code.starts_with("APPROVAL_")
        || code.starts_with("SECRET_")
        || matches!(
            code,
            "CONTROL_DISABLED"
                | "PAUSED_BY_HUMAN"
                | "PACKAGE_SCOPE_BLOCKED"
                | "IRREVERSIBLE_ACTION_BLOCKED"
                | "OUT_OF_SCOPE_APP"
                | "BLOCKED_URI_SCHEME"
                | "OPERATOR_ONLY"
                | "RATE_LIMITED"
                | "SESSION_TAINTED"
                | "EPOCH_MISMATCH"
                | "INPUT_QUARANTINED"
                | "ESTOP_ACTIVE"
                | "FLAG_SECURE_BLOCKED"
                | "AGENT_SELF_APPROVAL_BLOCKED"
                | "AGENT_STOP_CONFIRMATION_REQUIRED"
                | "UNSAFE_OUTPUT_PATH"
                | "PATH_CONFINEMENT"
                | "BLOCKED_APP_LAUNCHER_TAP"
                | "HIDDEN_KEYPAD_BLOCKED"
                | "SECURE_WINDOW_ACTIVE"
                | "DUPLICATE_REQUEST_ID"
                | "UNSAFE_HTTP_BIND"
        )
}

fn finish_result(cmd_name: &str, res: CoreResult<Value>, cli: &Cli) -> i32 {
    match res {
        Ok(payload) => {
            emit_output(
                cmd_name,
                &payload,
                cli.pretty,
                cli.human,
                cli.effective_lang(),
            );
            if payload.get("ok").and_then(Value::as_bool) == Some(false) {
                if payload.get("outcome").and_then(Value::as_str) == Some("unknown") {
                    return EXIT_UNKNOWN;
                }
                if payload.get("is_policy").and_then(Value::as_bool) == Some(true) {
                    return EXIT_POLICY;
                }
                match payload.get("error").and_then(Value::as_str) {
                    Some("WAIT_TIMEOUT") | Some("LOCK_WAIT_TIMEOUT") => EXIT_WAIT_TIMEOUT,
                    Some(code) if is_policy_error_code(code) => EXIT_POLICY,
                    _ => EXIT_FAILED,
                }
            } else {
                EXIT_OK
            }
        }
        Err(err) => {
            emit_output(
                cmd_name,
                &err.to_json_envelope(),
                cli.pretty,
                cli.human,
                cli.effective_lang(),
            );
            err.exit_code()
        }
    }
}

async fn dispatch_command(
    client: Arc<AndroidClient>,
    cli: &Cli,
    session_key: Option<&str>,
) -> CoreResult<Value> {
    let serial = cli.serial.as_deref();
    match &cli.command {
        Commands::Doctor {
            device,
            fix,
            bundle,
        } => {
            let rt_dir = client.runtime_dir();
            let mut report = client.doctor_with_diagnostics(*device, serial).await?;
            if *fix {
                let mut actions_taken: Vec<Value> = Vec::new();
                let mut manual_hints: Vec<String> = Vec::new();
                let rt_created = std::fs::create_dir_all(rt_dir).is_ok();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ =
                        std::fs::set_permissions(rt_dir, std::fs::Permissions::from_mode(0o700));
                }
                actions_taken.push(json!({
                    "step": "runtime_dir_0700",
                    "ok": rt_created,
                    "path": rt_dir.display().to_string(),
                }));
                if cfg!(target_os = "linux") {
                    manual_hints.push(
                        "If USB ADB returns EACCES on Linux, ensure your user is in `plugdev` and udev rules are installed."
                            .to_string(),
                    );
                }
                manual_hints.push(
                    "Run `agent-android setup all --download --tier core` to populate cached scrcpy & core ONNX vision models."
                        .to_string(),
                );
                if let Some(obj) = report.as_object_mut() {
                    obj.insert(
                        "fix".into(),
                        json!({
                            "attempted": true,
                            "actions_taken": actions_taken,
                            "manual_hints": manual_hints,
                        }),
                    );
                }
            }
            if let Some(bundle_path) = bundle {
                let caps = client.capabilities().await;
                let _ = write_doctor_diagnostic_bundle(bundle_path, &report, &caps, rt_dir)?;
                if let Some(obj) = report.as_object_mut() {
                    obj.insert(
                        "bundle_path".into(),
                        json!(bundle_path.display().to_string()),
                    );
                    obj.insert("bundle_sanitized".into(), json!(true));
                }
            }
            Ok(report)
        }
        Commands::Capabilities => Ok(client.capabilities().await),
        Commands::Devices { mdns } => client.devices(*mdns).await,
        Commands::Status => client.status(serial, session_key).await,
        Commands::Apps {
            query,
            include_system,
        } => client.apps(serial, query.as_deref(), *include_system).await,
        Commands::Icons => client.icons(serial).await,
        Commands::Observe(a) | Commands::Snapshot(a) => {
            if a.canvas {
                let mut raw_devices = a.devices.clone();
                if raw_devices.is_empty()
                    && let Some(ref s) = cli.serial
                {
                    raw_devices.push(s.clone());
                }
                let devices = parse_canvas_device_specs(&raw_devices, CanvasPlatform::Android)?;
                let layout = CanvasLayoutMode::parse(&a.layout).ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Unsupported --layout {:?} (expected auto|horizontal|vertical|grid).",
                            a.layout
                        ),
                    )
                })?;
                let mut obs = CanvasOrchestrator::new(Arc::clone(&client))
                    .observe(&CanvasObserveOptions {
                        devices,
                        layout,
                        columns: a.columns,
                        tile_max_dim: a.max_dim,
                        per_device_timeout_ms: a.timeout_ms,
                        output_path: a.output.clone(),
                        restrict_output_to_runtime: false,
                        include_image: false,
                        elements_mode: Some(a.elements.clone()),
                        som: a.som,
                        grid: a.grid,
                        session_key: session_key.map(ToString::to_string),
                        include_lucy_vd_events: a.emit_events,
                        ..Default::default()
                    })
                    .await?;
                obs.inline_image = None;
                return Ok(serde_json::to_value(obs)?);
            }
            let region = match a.region.as_deref() {
                Some(r) => Some(parse_region(r)?),
                None => None,
            };
            let (obs, _) = client
                .observe(&ObserveOptions {
                    serial: cli.serial.clone(),
                    output_path: a.output.clone(),
                    elements_mode: Some(a.elements.clone()),
                    ocr_lang: Some(a.ocr_lang.clone()),
                    max_dim: a.max_dim,
                    region,
                    grid: a.grid,
                    grid_step: Some(a.grid_step),
                    som: a.som,
                    wait_stable: a.wait_stable,
                    stable_timeout: Some(a.stable_timeout),
                    stable_settle: Some(a.stable_settle),
                    include_diff: !a.no_diff,
                    include_image: false,
                    include_base64: a.base64,
                    prefer_png: a.png,
                    privacy_redact: if a.privacy_redact { Some(true) } else { None },
                    privacy_pseudonymize: a.privacy_pseudonymize,
                    display_id: a.display_id,
                    wireframe: a.wireframe,
                    video_codec: a.video_codec.clone(),
                    decoder_preference: a.decoder.clone(),
                    camera_facing: a.camera_facing.clone(),
                    camera_id: a.camera_id.clone(),
                    include_thumbnail: a.include_thumbnail,
                    ..Default::default()
                })
                .await?;
            Ok(obs)
        }
        Commands::Screenshot {
            output_pos,
            output,
            fast,
            budget_ms,
            max_dim,
        } => {
            let out_path = output.as_deref().or(output_pos.as_deref());
            if *fast {
                client
                    .screenshot_fast(*max_dim, *budget_ms, out_path, serial)
                    .await
            } else {
                let (obs, _) = client
                    .observe(&ObserveOptions {
                        serial: cli.serial.clone(),
                        output_path: out_path.map(ToString::to_string),
                        elements_mode: Some("none".into()),
                        ..Default::default()
                    })
                    .await?;
                Ok(obs)
            }
        }
        Commands::Cameras => client.list_cameras(serial).await,
        Commands::Read {
            app_only,
            interactive,
            include_empty,
            raw,
            max_elements,
            display_id,
        } => {
            client
                .read(
                    serial,
                    *app_only,
                    *interactive,
                    *include_empty,
                    *raw,
                    *max_elements,
                    *display_id,
                )
                .await
        }
        Commands::Ax {
            interactive,
            max_elements,
            display_id,
        } => {
            client
                .read(
                    serial,
                    false,
                    *interactive,
                    false,
                    false,
                    *max_elements,
                    *display_id,
                )
                .await
        }
        Commands::Find {
            selector,
            include_empty,
            limit,
            unique,
            display_id,
        } => {
            client
                .find(
                    &Value::String(selector.clone()),
                    serial,
                    *include_empty,
                    *limit,
                    *unique,
                    *display_id,
                )
                .await
        }
        Commands::FindVisual {
            template,
            template_paths,
            color,
            method,
            tolerance,
            min_score,
            max_matches,
            multi,
            green_mask,
            scale_ref_width,
            homography,
            order_by,
            result_index,
            display_id,
        } => {
            let opts = FindVisualOptions {
                serial: serial.map(ToString::to_string),
                template_path: template.clone(),
                template_paths: template_paths.clone(),
                color_rgb: color.clone(),
                tolerance: Some(*tolerance),
                min_score: Some(*min_score),
                max_matches: Some(*max_matches),
                display_id: *display_id,
                restrict_template_to_runtime: false,
                method: method.clone(),
                multi: *multi,
                green_mask: *green_mask,
                scale_ref_width: *scale_ref_width,
                homography: *homography,
                order_by: parse_match_order(order_by.as_deref())?,
                result_index: *result_index,
            };
            client.find_visual_with_options(&opts).await
        }
        Commands::DisplayPower {
            state,
            display_id,
            control_epoch,
        } => {
            let act = display_power_action(
                state,
                *display_id,
                cli.serial.clone(),
                session_key.map(ToString::to_string),
                *control_epoch,
            )?;
            run_cli_act(&client, cli, act).await
        }
        Commands::Qa { .. } => client.run_qa_read_only(serial).await,
        Commands::Setup {
            component,
            download,
            tier,
            build_prototypes,
            skip_models,
            add_mcp,
            guided,
        } => {
            let parsed_tier: VisionModelTier = tier
                .parse()
                .map_err(|msg| CoreError::coded("INVALID_PARAMS", msg))?;
            if !*skip_models && add_mcp.is_none() && !*guided {
                return client
                    .setup_component_with_tier(component, *download, *build_prototypes, parsed_tier)
                    .await;
            }
            let doctor_res = client.doctor_with_diagnostics(false, serial).await.ok();
            let effective_component = if *skip_models {
                "scrcpy"
            } else {
                component.as_str()
            };
            let setup_res = client
                .setup_component_with_tier(
                    effective_component,
                    *download,
                    *build_prototypes,
                    parsed_tier,
                )
                .await?;
            let mcp_res = if let Some(clients_raw) = add_mcp.as_deref() {
                Some(run_add_mcp_v2(
                    clients_raw,
                    None,
                    None,
                    None,
                    cli.allow_control,
                    "full",
                    None,
                    None,
                    cli.dry_run,
                    false,
                )?)
            } else {
                None
            };
            let mut next_steps = vec![
                "Connect an Android device with USB Debugging enabled and run `agent-android doctor --device`."
                    .to_string(),
                "Launch local Studio UI with `agent-android studio` (or `serve-mirror`).".to_string(),
            ];
            if add_mcp.is_none() {
                next_steps.push(
                    "Register MCP clients with `agent-android add-mcp claude,cursor,codex,openclaw`."
                        .to_string(),
                );
            }
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "guided": true,
                "component": effective_component,
                "skip_models": skip_models,
                "doctor": doctor_res,
                "setup": setup_res,
                "add_mcp": mcp_res,
                "next_steps": next_steps,
            }))
        }
        Commands::Models(args) => match &args.action {
            ModelsAction::Status { tier, model_dir } => {
                let parsed_tier: VisionModelTier = tier
                    .parse()
                    .map_err(|msg| CoreError::coded("INVALID_PARAMS", msg))?;
                let eff_dir = resolve_cli_model_dir(model_dir.as_deref());
                client.models_status(eff_dir.as_deref(), parsed_tier).await
            }
            ModelsAction::Download {
                tier,
                build_prototypes,
                model_dir,
            } => {
                let parsed_tier: VisionModelTier = tier
                    .parse()
                    .map_err(|msg| CoreError::coded("INVALID_PARAMS", msg))?;
                let eff_dir = resolve_cli_model_dir(model_dir.as_deref());
                client
                    .models_download(eff_dir.as_deref(), parsed_tier, *build_prototypes)
                    .await
            }
            ModelsAction::Verify { model_dir } => {
                let eff_dir = resolve_cli_model_dir(model_dir.as_deref());
                client.models_verify(eff_dir.as_deref())
            }
            ModelsAction::Clear { model_dir } => {
                let eff_dir = resolve_cli_model_dir(model_dir.as_deref());
                client.models_clear(eff_dir.as_deref())
            }
        },
        Commands::Config(args) => run_config_command(&config_file::default_config_path(), args),
        Commands::Eval {
            spec,
            suite,
            display_id,
            junit_out,
        } => {
            if let Some(suite_name) = suite {
                let kind = EvalSuiteKind::parse_str(suite_name)?;
                let report = run_eval_suite(kind);
                if let Some(jpath) = junit_out {
                    let xml = render_junit_xml(&eval_suite_to_junit(&report));
                    write_private_bytes(jpath, xml.as_bytes())?;
                }
                let mut val = serde_json::to_value(&report)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "outcome".into(),
                        Value::String(if report.ok { "done" } else { "not_sent" }.into()),
                    );
                    if let Some(jpath) = junit_out {
                        obj.insert(
                            "junit_path".into(),
                            Value::String(jpath.display().to_string()),
                        );
                    }
                }
                Ok(val)
            } else if let Some(spec_str) = spec {
                let mut parsed: TaskEvalSpec = serde_json::from_str(spec_str).map_err(|e| {
                    CoreError::coded("INVALID_PARAMS", format!("Invalid --spec JSON: {e}"))
                })?;
                if parsed.display_id.is_none() {
                    parsed.display_id = *display_id;
                }
                client.eval_task(&parsed, serial).await
            } else {
                Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "Pass either `--spec <JSON>` or `--suite <androidworld|mobileworld|mobilesafetybench|bmoca>`.",
                ))
            }
        }
        Commands::Pull {
            remote_path,
            local_path,
            overwrite,
        } => {
            client
                .pull(remote_path, local_path, serial, *overwrite)
                .await
        }
        Commands::Push {
            local_path,
            remote_path,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "push_file".into(),
                    serial: cli.serial.clone(),
                    local_path: Some(local_path.clone()),
                    remote_path: Some(remote_path.clone()),
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Act(a) => {
            let parsed_touch_plan = parse_touch_plan_json(a.touch_plan.as_deref())?;
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: a.action.clone(),
                    serial: cli.serial.clone(),
                    x: a.x,
                    y: a.y,
                    x2: a.x2,
                    y2: a.y2,
                    coord_space: Some(a.coord_space.clone()),
                    element_ref: a.element_ref.clone(),
                    selector: a.selector.clone().map(Value::String),
                    label: a.label.clone(),
                    text: a.text.clone(),
                    direction: a.direction.clone(),
                    key: a.key.clone(),
                    button: a.button.clone(),
                    package: a.package.clone(),
                    uri: a.uri.clone(),
                    observation_id: a.observation_id.clone(),
                    request_id: a.request_id.clone(),
                    scale: a.scale,
                    steps: a.steps,
                    display_id: a.display_id,
                    value: a.value,
                    percent: a.percent,
                    touch_plan: parsed_touch_plan,
                    dx: a.dx,
                    dy: a.dy,
                    wheel: a.wheel,
                    pan: a.pan,
                    buttons: a.buttons,
                    confirm_risky: a.confirm_risky,
                    call_guard: a.call_guard,
                    banner_guard: a.banner_guard,
                    observe_after: a.observe_after,
                    som: a.som,
                    control_epoch: a.control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Tap {
            targets,
            coord_space,
            long,
            double,
            display_id,
            observation_id,
            request_id,
            confirm_risky,
            call_guard,
            banner_guard,
            observe_after,
            som,
            control_epoch,
        } => {
            let mut act = AndroidAction {
                action: if *double {
                    "double_tap".into()
                } else if *long {
                    "long_press".into()
                } else {
                    "tap".into()
                },
                serial: cli.serial.clone(),
                coord_space: Some(coord_space.clone()),
                display_id: *display_id,
                observation_id: observation_id.clone(),
                request_id: request_id.clone(),
                confirm_risky: *confirm_risky,
                call_guard: *call_guard,
                banner_guard: *banner_guard,
                observe_after: *observe_after,
                som: *som,
                control_epoch: *control_epoch,
                session_key: session_key.map(ToString::to_string),
                ..Default::default()
            };
            if targets.len() == 2 {
                if let (Ok(x), Ok(y)) = (targets[0].parse::<f64>(), targets[1].parse::<f64>()) {
                    act.x = Some(x);
                    act.y = Some(y);
                } else {
                    act.selector = Some(Value::String(targets.join(" ")));
                }
            } else if targets[0].starts_with("@e") {
                act.element_ref = Some(targets[0].clone());
            } else {
                act.selector = Some(Value::String(targets.join(" ")));
            }
            run_cli_act(&client, cli, act).await
        }
        Commands::Swipe {
            swipe_args,
            coord_space,
            duration,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let mut act = AndroidAction {
                action: "swipe".into(),
                serial: cli.serial.clone(),
                coord_space: Some(coord_space.clone()),
                duration: Some(*duration),
                display_id: *display_id,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: session_key.map(ToString::to_string),
                ..Default::default()
            };
            if swipe_args.len() == 4 {
                act.x = swipe_args[0].parse().ok();
                act.y = swipe_args[1].parse().ok();
                act.x2 = swipe_args[2].parse().ok();
                act.y2 = swipe_args[3].parse().ok();
            } else {
                act.direction = Some(swipe_args[0].clone());
            }
            run_cli_act(&client, cli, act).await
        }
        Commands::Stroke {
            points,
            svg_path,
            x,
            y,
            width,
            height,
            scale,
            gap_ms,
            coord_space,
            duration,
            steps,
            display_id,
            observe_after,
            control_epoch,
        } => {
            let act = if let Some(svg) = svg_path {
                AndroidAction {
                    action: "svg_path".into(),
                    serial: cli.serial.clone(),
                    svg_path: Some(svg.clone()),
                    x: *x,
                    y: *y,
                    width: *width,
                    height: *height,
                    scale: *scale,
                    gap_ms: *gap_ms,
                    coord_space: Some(coord_space.clone()),
                    duration: *duration,
                    steps: *steps,
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                }
            } else {
                let raw = points.as_deref().ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        "stroke requires either --points <JSON> or --svg-path <SVG d>",
                    )
                })?;
                let parsed: Vec<agent_android_core::StrokePoint> = serde_json::from_str(raw)
                    .map_err(|e| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            format!("invalid --points JSON array: {e}"),
                        )
                    })?;
                AndroidAction {
                    action: "stroke".into(),
                    serial: cli.serial.clone(),
                    points: Some(parsed),
                    coord_space: Some(coord_space.clone()),
                    duration: *duration,
                    steps: *steps,
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                }
            };
            run_cli_act(&client, cli, act).await
        }
        Commands::Scroll {
            direction,
            until,
            max,
            display_id,
            observe_after,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "scroll".into(),
                    serial: cli.serial.clone(),
                    direction: Some(direction.clone()),
                    until: until.clone().map(Value::String),
                    max_steps: Some(*max),
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Pinch {
            scale,
            x,
            y,
            coord_space,
            duration,
            steps,
            display_id,
            observe_after,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "pinch".into(),
                    serial: cli.serial.clone(),
                    x: *x,
                    y: *y,
                    coord_space: Some(coord_space.clone()),
                    scale: Some(*scale),
                    duration: Some(*duration),
                    steps: Some(*steps),
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Vdisplay {
            op,
            display_id,
            width,
            height,
            dpi,
            package,
            control_epoch,
        } => {
            let res = client
                .vdisplay_with_options(
                    op,
                    *display_id,
                    *width,
                    *height,
                    *dpi,
                    serial,
                    session_key,
                    *control_epoch,
                )
                .await?;
            match vdisplay_launch_target(op, package.as_deref(), &res) {
                Some((pkg, new_display)) => {
                    vdisplay_launch_settle().await;
                    let mut launch_act =
                        vdisplay_launch_action(pkg, new_display, cli.serial.clone(), session_key);
                    launch_act.control_epoch = *control_epoch;
                    let launch = run_cli_act(&client, cli, launch_act).await;
                    let launch_failed = match &launch {
                        Ok(v) => v.get("ok").and_then(Value::as_bool) == Some(false),
                        Err(_) => true,
                    };
                    let mut attached = attach_vdisplay_launch(res, launch);
                    if launch_failed {
                        let cleaned = client
                            .vdisplay_with_options(
                                "destroy",
                                Some(new_display),
                                0,
                                0,
                                0,
                                serial,
                                session_key,
                                *control_epoch,
                            )
                            .await
                            .is_ok();
                        if let Some(obj) = attached.as_object_mut() {
                            obj.insert("cleaned_up".into(), Value::Bool(cleaned));
                        }
                    }
                    Ok(attached)
                }
                None => Ok(res),
            }
        }
        Commands::Type {
            text,
            type_method,
            clear,
            submit,
            verify,
            observe_after,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "type_text".into(),
                    serial: cli.serial.clone(),
                    text: Some(text.clone()),
                    type_method: Some(type_method.clone()),
                    clear: *clear,
                    submit: *submit,
                    verify: *verify,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Fill {
            target,
            text,
            type_method,
            clear,
            submit,
            verify,
            confirm_risky,
            observe_after,
            control_epoch,
        } => {
            let mut act = AndroidAction {
                action: "fill".into(),
                serial: cli.serial.clone(),
                text: Some(text.clone()),
                type_method: Some(type_method.clone()),
                clear: *clear,
                submit: *submit,
                verify: *verify,
                confirm_risky: *confirm_risky,
                observe_after: *observe_after,
                control_epoch: *control_epoch,
                session_key: session_key.map(ToString::to_string),
                ..Default::default()
            };
            if target.starts_with("@e") {
                act.element_ref = Some(target.clone());
            } else {
                act.selector = Some(Value::String(target.clone()));
            }
            run_cli_act(&client, cli, act).await
        }
        Commands::FillSecret {
            alias,
            provider,
            allowed_package,
            allow_any_non_sensitive,
            target_ref,
            selector,
            x,
            y,
            clear,
            submit,
            observation_id,
            control_epoch,
        } => {
            let req = FillSecretRequest {
                alias: alias.clone(),
                provider: provider.clone(),
                allowed_packages: allowed_package.clone(),
                allow_any_non_sensitive: *allow_any_non_sensitive,
                target_ref: target_ref.clone(),
                selector: selector.clone(),
                x: *x,
                y: *y,
                clear: *clear,
                submit: *submit,
                observation_id: observation_id.clone(),
                serial: cli.serial.clone(),
                session_key: session_key.map(ToString::to_string),
                control_epoch: *control_epoch,
            };
            client.fill_secret(req).await
        }
        Commands::Key {
            key,
            count,
            hold,
            display_id,
            observe_after,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "press_key".into(),
                    serial: cli.serial.clone(),
                    key: Some(key.clone()),
                    count: Some(*count),
                    hold: Some(*hold),
                    display_id: *display_id,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Button {
            button,
            hold,
            display_id,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "press_button".into(),
                    serial: cli.serial.clone(),
                    button: Some(button.clone()),
                    hold: Some(*hold),
                    display_id: *display_id,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Home { control_epoch } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "home".into(),
                    serial: cli.serial.clone(),
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Back { control_epoch } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "back".into(),
                    serial: cli.serial.clone(),
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Rotate {
            direction,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "rotate".into(),
                    serial: cli.serial.clone(),
                    direction: Some(direction.clone()),
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Launch {
            package,
            uri,
            component,
            kill_existing,
            clear_task,
            display_id,
            confirm_risky,
            observe_after,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "launch_app".into(),
                    serial: cli.serial.clone(),
                    package: package.clone(),
                    uri: uri.clone(),
                    component: component.clone(),
                    kill_existing: *kill_existing,
                    clear_task: *clear_task,
                    display_id: *display_id,
                    confirm_risky: *confirm_risky,
                    observe_after: *observe_after,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Terminate {
            package,
            confirm_risky,
            control_epoch,
        } => {
            run_cli_act(
                &client,
                cli,
                AndroidAction {
                    action: "terminate_app".into(),
                    serial: cli.serial.clone(),
                    package: Some(package.clone()),
                    confirm_risky: *confirm_risky,
                    control_epoch: *control_epoch,
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await
        }
        Commands::Batch {
            file,
            steps,
            args,
            continue_on_error,
            observe_after,
            som,
            control_epoch,
        } => {
            let raw = if let Some(p) = file {
                std::fs::read_to_string(p)?
            } else if let Some(s) = steps {
                s.clone()
            } else {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "batch requires --file <path> or --steps <json>.",
                ));
            };
            let parsed_steps: Vec<Value> = serde_json::from_str(&raw)?;
            let parsed_args: Option<Map<String, Value>> = match args {
                Some(a) => Some(serde_json::from_str(a)?),
                None => None,
            };
            client
                .batch_with_options(
                    &parsed_steps,
                    parsed_args.as_ref(),
                    !*continue_on_error,
                    *observe_after,
                    *som,
                    serial,
                    session_key,
                    *control_epoch,
                )
                .await
        }
        Commands::Wait {
            text,
            gone_text,
            selector,
            screen_changed,
            since_observation_id,
            condition,
            display_id,
            timeout,
            interval,
        } => {
            let parsed_condition = match condition {
                Some(raw) => Some(serde_json::from_str::<Postcondition>(raw).map_err(|e| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        format!("Invalid wait --condition AST: {e}"),
                    )
                })?),
                None => None,
            };
            client
                .wait(&WaitOptions {
                    serial: cli.serial.clone(),
                    text: text.clone(),
                    gone_text: gone_text.clone(),
                    selector: selector.clone().map(Value::String),
                    screen_changed: Some(*screen_changed),
                    since_observation_id: since_observation_id.clone(),
                    condition: parsed_condition,
                    display_id: *display_id,
                    timeout: Some(*timeout),
                    interval: Some(*interval),
                })
                .await
        }
        Commands::WaitAuth {
            until_unlocked,
            timeout,
            interval,
            settle,
            expect_text,
            expect_selector,
        } => {
            client
                .wait_auth(&WaitAuthOptions {
                    serial: cli.serial.clone(),
                    until_unlocked: *until_unlocked,
                    timeout: Some(*timeout),
                    interval: Some(*interval),
                    settle: Some(*settle),
                    expect_text: expect_text.clone(),
                    expect_selector: expect_selector.clone().map(Value::String),
                })
                .await
        }
        Commands::WaitReady {
            gone_package,
            auto_acquire,
            owner,
            reason,
            ttl,
            timeout,
            interval,
            control_epoch,
        } => {
            client
                .wait_ready(&WaitReadyOptions {
                    serial: cli.serial.clone(),
                    session_key: session_key.map(ToString::to_string),
                    owner: owner.clone(),
                    reason: reason.clone(),
                    ttl: *ttl,
                    wait_lock: true,
                    wait_unlocked: true,
                    wait_unpaused: true,
                    avoid_sensitive_apps: true,
                    gone_package: gone_package.clone(),
                    gone_packages: Vec::new(),
                    auto_acquire: *auto_acquire,
                    control_epoch: *control_epoch,
                    timeout: Some(*timeout),
                    interval: Some(*interval),
                })
                .await
        }
        Commands::Stop { reason, clear, .. } => {
            if *clear {
                authorize_operator_resume(
                    std::io::stdin().is_terminal(),
                    std::io::stdout().is_terminal(),
                    confirm_resume_on_tty,
                )?;
                client.resume_local()
            } else {
                client.stop_manual(reason.clone(), serial).await
            }
        }
        Commands::Pause { reason, .. } => client.stop_manual(reason.clone(), serial).await,
        Commands::Resume => {
            // P0-CL-02: only a human at a real local terminal may resume AI control; clear
            // `pause.json` locally instead of sending a spoofable `operator_cli` flag over IPC.
            authorize_operator_resume(
                std::io::stdin().is_terminal(),
                std::io::stdout().is_terminal(),
                confirm_resume_on_tty,
            )?;
            client.resume_local()
        }
        Commands::Estop {
            reason,
            status,
            clear,
            ..
        } => {
            if *clear && *status {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "estop cannot combine --clear and --status.",
                ));
            }
            if *clear {
                authorize_operator_resume(
                    std::io::stdin().is_terminal(),
                    std::io::stdout().is_terminal(),
                    confirm_resume_on_tty,
                )?;
                client.estop_clear_local()
            } else if *status {
                client.estop_status()
            } else {
                client.estop_trigger(reason.clone(), "cli", serial).await
            }
        }
        Commands::Quarantine { action } => match action.trim().to_ascii_lowercase().as_str() {
            "status" | "" => client.quarantine_status(serial),
            "clear" => {
                authorize_operator_resume(
                    std::io::stdin().is_terminal(),
                    std::io::stdout().is_terminal(),
                    confirm_resume_on_tty,
                )?;
                client.quarantine_clear_local(serial)
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported quarantine action '{other}' (expected status|clear)."),
            )),
        },
        Commands::Say { text } => {
            let msg = SteeringQueue::new(client.runtime_dir().to_path_buf()).push(text, "cli")?;
            Ok(json!({
                "ok": true,
                "outcome": "done",
                "message": msg,
            }))
        }
        Commands::Approvals {
            action,
            card_id,
            package,
            epoch,
        } => {
            let broker = client.approval_broker();
            match action.trim().to_ascii_lowercase().as_str() {
                "list" | "" => {
                    let pending = broker.list_pending();
                    Ok(json!({
                        "ok": true,
                        "outcome": "done",
                        "pending_count": pending.len(),
                        "cards": pending,
                    }))
                }
                "approve" | "deny" | "takeover" => {
                    let cid = card_id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            CoreError::coded(
                                "INVALID_PARAMS",
                                format!("`approvals {action}` requires a `<card_id>`."),
                            )
                        })?;
                    let kind = match action.trim().to_ascii_lowercase().as_str() {
                        "approve" => agent_android_core::approval::ApprovalDecisionKind::AllowOnce,
                        "takeover" => agent_android_core::approval::ApprovalDecisionKind::TakeOver,
                        _ => agent_android_core::approval::ApprovalDecisionKind::Deny,
                    };
                    let decided = broker.decide_as_operator(cid, kind, "cli-operator", None)?;
                    let receipt = if kind.is_allow() {
                        if let Some(pkg) =
                            package.as_deref().map(str::trim).filter(|p| !p.is_empty())
                        {
                            Some(broker.issue_receipt_for_card(cid, pkg, *epoch)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if kind == agent_android_core::approval::ApprovalDecisionKind::TakeOver {
                        let _ = client.pause(Some(format!("approval takeover for {cid}")));
                    }
                    let mut out = json!({
                        "ok": true,
                        "outcome": "done",
                        "card": decided,
                    });
                    if let Some(r) = receipt {
                        out["receipt"] = serde_json::to_value(r)?;
                    }
                    Ok(out)
                }
                other => Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!(
                        "Unsupported approvals action '{other}' (expected list|approve|deny|takeover)."
                    ),
                )),
            }
        }
        Commands::Lock {
            operation,
            owner,
            reason,
            ttl,
            auto_acquire,
            end_keep_awake,
            timeout,
        } => {
            if operation.eq_ignore_ascii_case("wait") {
                let res = client
                    .wait_control_lock(&WaitLockOptions {
                        session_key: session_key.map(ToString::to_string),
                        owner: owner.clone(),
                        reason: reason.clone(),
                        ttl: *ttl,
                        auto_acquire: *auto_acquire,
                        timeout: Some(*timeout),
                        interval: Some(0.5),
                    })
                    .await?;
                Ok(serde_json::to_value(res)?)
            } else {
                let res = client
                    .control_lock_op(
                        operation,
                        session_key,
                        owner.as_deref(),
                        reason.as_deref(),
                        *ttl,
                        *end_keep_awake,
                    )
                    .await?;
                Ok(serde_json::to_value(res)?)
            }
        }
        Commands::Script {
            code,
            name,
            list,
            show,
            args,
            timeout,
        } => {
            if *list {
                return Ok(json!({ "ok": true, "scripts": list_scripts() }));
            }
            if let Some(s_name) = show {
                let s = find_script(s_name).ok_or_else(|| {
                    CoreError::coded("SCRIPT_NOT_FOUND", format!("Script '{s_name}' not found."))
                })?;
                return Ok(json!({ "ok": true, "script": s }));
            }
            let src = if let Some(c) = code {
                c.clone()
            } else if let Some(n) = name {
                find_script(n)
                    .ok_or_else(|| {
                        CoreError::coded("SCRIPT_NOT_FOUND", format!("Script '{n}' not found."))
                    })?
                    .source
            } else {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    "script requires --code <js>, --name <name>, --list, or --show <name>.",
                ));
            };
            let parsed_args: Map<String, Value> = match args {
                Some(a) => serde_json::from_str(a)?,
                None => Map::new(),
            };
            let res = run_script(
                client,
                src,
                ScriptRunOptions {
                    args: parsed_args,
                    serial: serial.map(ToString::to_string),
                    timeout_s: Some(*timeout),
                    memory_mb: Some(64),
                    session_key: session_key.map(ToString::to_string),
                    ..Default::default()
                },
            )
            .await?;
            Ok(serde_json::to_value(res)?)
        }
        Commands::PairWifi {
            host_port,
            pairing_code,
            control_epoch,
        } => {
            client
                .pair_wifi_with_options(host_port, pairing_code, session_key, *control_epoch)
                .await
        }
        Commands::Connect {
            action,
            target,
            control_epoch,
        } => {
            client
                .connect_op_with_options(action, target.as_deref(), session_key, *control_epoch)
                .await
        }
        Commands::Dnd {
            action,
            control_epoch,
        } => {
            client
                .dnd_with_epoch(action, serial, session_key, *control_epoch)
                .await
        }
        Commands::Logcat {
            action,
            pid,
            tag,
            level,
            grep,
            after,
            max,
            tail,
            output,
        } => {
            let filter = LogcatFilter {
                pid: *pid,
                tags: tag.clone(),
                level: level.clone(),
                grep: grep.clone(),
                after: *after,
                limit: *max,
                tail: *tail,
            };
            client
                .logcat(action, serial, &filter, output.as_deref(), false)
                .await
        }
        Commands::Record {
            action,
            output,
            max_seconds,
            control_epoch,
        } => {
            client
                .record_with_options(
                    action,
                    serial,
                    output.as_deref(),
                    *max_seconds,
                    false,
                    session_key,
                    *control_epoch,
                )
                .await
        }
        Commands::Diagnose {
            device,
            output,
            html,
            html_out,
            timeline,
            timeline_out,
            otel_out,
        } => {
            let html_path = diagnose_html_path(cli, *html, html_out.as_deref());
            let timeline_path = diagnose_timeline_path(cli, *timeline, timeline_out.as_deref());
            client
                .diagnose_full_with_exports(
                    *device,
                    serial,
                    output.as_deref(),
                    html_path.as_deref(),
                    timeline_path.as_deref(),
                    otel_out.as_deref(),
                    false,
                )
                .await
        }
        Commands::Bench {
            suite,
            category,
            iterations,
            max_p95_ms,
            baseline_p95_ms,
            max_regression_pct,
            junit_out,
            markdown,
        } => {
            let (val, _) = run_bench_command(
                &client,
                serial,
                session_key,
                suite,
                category.as_deref(),
                *iterations,
                *max_p95_ms,
                *baseline_p95_ms,
                *max_regression_pct,
                junit_out.as_deref(),
                *markdown,
            )
            .await?;
            Ok(val)
        }
        Commands::Flow { action } => match action {
            FlowCommands::Run {
                file,
                vars,
                junit_out,
                control_epoch,
                confirm_risky,
                heal,
                locator_cache,
            } => {
                run_flow_command(
                    &client,
                    serial,
                    session_key,
                    file,
                    vars,
                    junit_out.as_deref(),
                    *control_epoch,
                    *confirm_risky,
                    *heal,
                    locator_cache.as_deref(),
                )
                .await
            }
        },
        Commands::AssertVisual { prompt, allow_vlm } => {
            client
                .visual_assert(prompt, *allow_vlm, serial, session_key)
                .await
        }
        Commands::QueryVisual { prompt, allow_vlm } => {
            client
                .visual_query(prompt, *allow_vlm, serial, session_key)
                .await
        }
        Commands::GroundVisual {
            goal,
            allow_vlm,
            execute,
            confirm_risky,
            control_epoch,
        } => {
            let approval_receipt = parse_cli_approval_receipt(cli.approval_receipt.as_deref())?;
            client
                .visual_ground_with_control(
                    goal,
                    *allow_vlm,
                    *execute,
                    serial,
                    session_key,
                    *confirm_risky,
                    *control_epoch,
                    approval_receipt,
                )
                .await
        }
        Commands::Audio {
            duration_ms,
            transcribe,
            source,
        } => {
            client
                .audio_listen_with_source(
                    *duration_ms,
                    *transcribe,
                    source.as_deref(),
                    serial,
                    session_key,
                )
                .await
        }
        Commands::Otg {
            action,
            text,
            dx,
            dy,
            buttons,
            x,
            y,
            control_epoch,
        } => {
            let text_eff = text.clone().or_else(|| match (*x, *y) {
                (Some(xv), Some(yv)) => Some(format!("{xv},{yv}")),
                _ => None,
            });
            client
                .otg_op_with_options(
                    action,
                    text_eff.as_deref(),
                    *dx,
                    *dy,
                    *buttons,
                    serial,
                    session_key,
                    *control_epoch,
                )
                .await
        }
        Commands::VisionDag {
            file,
            entry,
            max_steps,
            execute,
            confirm_risky,
            control_epoch,
        } => {
            let approval_receipt = parse_cli_approval_receipt(cli.approval_receipt.as_deref())?;
            let dag_json = std::fs::read_to_string(file).map_err(|err| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    format!("Failed to read VisionDAG file {}: {err}", file.display()),
                )
            })?;
            client
                .run_vision_dag_with_control(
                    &dag_json,
                    entry.as_deref(),
                    *max_steps,
                    *execute,
                    serial,
                    session_key,
                    *confirm_risky,
                    *control_epoch,
                    approval_receipt,
                )
                .await
        }
        Commands::Fleet {
            action,
            serials,
            all_devices,
            max_concurrency,
            fail_fast,
            file,
            vars,
            junit_out,
            control_epoch,
        } => {
            run_fleet_command(
                &client,
                session_key,
                action,
                serials,
                *all_devices,
                *max_concurrency,
                *fail_fast,
                file.as_deref(),
                vars,
                junit_out.as_deref(),
                *control_epoch,
            )
            .await
        }
        Commands::Canvas(canvas_args) => {
            let op = canvas_args.op.trim().to_ascii_lowercase();
            let mut raw_devices = canvas_args.devices.clone();
            if raw_devices.is_empty()
                && let Some(ref s) = cli.serial
            {
                raw_devices.push(s.clone());
            }
            let devices = parse_canvas_device_specs(&raw_devices, CanvasPlatform::Android)?;
            let orch = CanvasOrchestrator::new(Arc::clone(&client));
            match op.as_str() {
                "observe" => {
                    let layout = CanvasLayoutMode::parse(&canvas_args.layout).ok_or_else(|| {
                        CoreError::coded(
                            "INVALID_PARAMS",
                            format!("Unsupported --layout {:?}.", canvas_args.layout),
                        )
                    })?;
                    let mut obs = orch
                        .observe(&CanvasObserveOptions {
                            devices,
                            layout,
                            columns: canvas_args.columns,
                            tile_max_dim: canvas_args.tile_max_dim,
                            per_device_timeout_ms: canvas_args.timeout_ms,
                            max_concurrency: canvas_args.max_concurrency,
                            output_path: canvas_args.output.clone(),
                            restrict_output_to_runtime: false,
                            include_image: false,
                            elements_mode: canvas_args.elements_mode.clone(),
                            som: canvas_args.som,
                            grid: canvas_args.grid,
                            session_key: session_key.map(ToString::to_string),
                            include_lucy_vd_events: canvas_args.emit_events,
                        })
                        .await?;
                    obs.inline_image = None;
                    Ok(serde_json::to_value(obs)?)
                }
                "act" => {
                    let actions: Vec<CanvasActionItem> = if let Some(ref json_str) =
                        canvas_args.actions
                    {
                        serde_json::from_str(json_str)?
                    } else if let Some(ref verb) = canvas_args.action {
                        vec![CanvasActionItem {
                            target: canvas_args.target.clone(),
                            action: verb.clone(),
                            element_ref: canvas_args.element_ref.clone(),
                            ..Default::default()
                        }]
                    } else {
                        return Err(CoreError::coded(
                            "INVALID_PARAMS",
                            "`agent-android canvas act` requires --actions '<JSON>' or --action <verb>.",
                        ));
                    };
                    let report = orch
                        .act(&CanvasActRequest {
                            devices,
                            actions,
                            per_device_timeout_ms: canvas_args.timeout_ms,
                            max_concurrency: canvas_args.max_concurrency,
                            observe_after: canvas_args.observe_after,
                            session_key: session_key.map(ToString::to_string),
                            include_lucy_vd_events: canvas_args.emit_events,
                        })
                        .await?;
                    Ok(serde_json::to_value(report)?)
                }
                "status" => {
                    let report = orch
                        .status(&devices, canvas_args.timeout_ms, canvas_args.emit_events)
                        .await?;
                    Ok(serde_json::to_value(report)?)
                }
                other => Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!("Unsupported canvas op {other:?}; expected observe, act, or status."),
                )),
            }
        }
        Commands::Repl
        | Commands::Schema { .. }
        | Commands::Daemon { .. }
        | Commands::Mcp { .. }
        | Commands::AddMcp { .. }
        | Commands::ServeMirror { .. }
        | Commands::Completions { .. }
        | Commands::Upgrade { .. }
        | Commands::Share { .. }
        | Commands::Trajectory(_) => unreachable!(),
    }
}

fn parse_bench_category(raw: &str) -> CoreResult<BenchCategory> {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    BenchCategory::ALL
        .into_iter()
        .find(|c| c.as_str() == norm)
        .ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Unknown bench --category '{raw}'."),
            )
        })
}

fn parse_var_pairs(vars: &[String]) -> CoreResult<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for kv in vars {
        let (k, v) = kv.split_once('=').ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Invalid --var '{kv}' (expected KEY=VAL)."),
            )
        })?;
        map.insert(k.to_string(), v.to_string());
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
async fn run_bench_command(
    client: &Arc<AndroidClient>,
    serial: Option<&str>,
    session_key: Option<&str>,
    suite: &str,
    category: Option<&str>,
    iterations: usize,
    max_p95_ms: Option<f64>,
    baseline_p95_ms: Option<f64>,
    max_regression_pct: f64,
    junit_out: Option<&Path>,
    markdown: bool,
) -> CoreResult<(Value, Option<String>)> {
    let parsed_cat = category.map(parse_bench_category).transpose()?;
    let key = suite.trim().to_ascii_lowercase();
    match key.as_str() {
        "latency" => {
            let count = iterations.clamp(1, 500);
            let mut samples = Vec::with_capacity(count);
            for _ in 0..count {
                let t0 = Instant::now();
                let _ = client.status(serial, session_key).await?;
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let stats = compute_latency_stats(&samples);
            let gate =
                check_latency_regression(&stats, max_p95_ms, baseline_p95_ms, max_regression_pct);
            if let Some(jpath) = junit_out {
                let failure = if gate.ok {
                    None
                } else {
                    Some(JunitFailure {
                        message: gate.violations.join("; "),
                        failure_type: "LatencyRegressionError".into(),
                        details: None,
                    })
                };
                let suite_xml = JunitSuite::from_cases(
                    "latency",
                    vec![JunitTestCase {
                        name: "p95_latency_gate".into(),
                        classname: "agent_android.bench.latency".into(),
                        time_secs: stats.p95_ms / 1000.0,
                        failure,
                        skipped: None,
                        system_out: Some(format!(
                            "p50={:.3}ms p95={:.3}ms p99={:.3}ms",
                            stats.p50_ms, stats.p95_ms, stats.p99_ms
                        )),
                    }],
                );
                let xml = render_junit_xml(&suite_xml);
                write_private_bytes(jpath, xml.as_bytes())?;
            }
            let mut val = format_latency_gate_json(&gate);
            if let Some(obj) = val.as_object_mut() {
                obj.insert("outcome".into(), Value::String("done".into()));
                obj.insert("suite".into(), Value::String("latency".into()));
                if let Some(jpath) = junit_out {
                    obj.insert(
                        "junit_path".into(),
                        Value::String(jpath.display().to_string()),
                    );
                }
            }
            let md = if markdown {
                Some(format_latency_gate_markdown(&gate))
            } else {
                None
            };
            Ok((val, md))
        }
        "eval" | "eval_12" => {
            let val = client.run_bench("eval", junit_out, parsed_cat).await?;
            let md = if markdown {
                let summary = run_builtin_eval_corpus();
                Some(format_bench_summary_markdown(Some(&summary), None, None))
            } else {
                None
            };
            Ok((val, md))
        }
        "safety" => {
            let val = client.run_bench("safety", junit_out, parsed_cat).await?;
            let md = if markdown {
                let report = run_safety_bench();
                Some(format_bench_summary_markdown(None, Some(&report), None))
            } else {
                None
            };
            Ok((val, md))
        }
        "corpus_live" | "live" => {
            let val = client
                .run_bench("corpus_live", junit_out, parsed_cat)
                .await?;
            Ok((val, None))
        }
        "corpus" | "corpus_116" | "116" => {
            let mut val = client.run_bench("corpus", None, parsed_cat).await?;
            let report = run_116_task_corpus_offline(parsed_cat);
            if let Some(jpath) = junit_out {
                let cases = report
                    .categories
                    .iter()
                    .map(|c| {
                        let ok = c.pass_snapshots_passed == c.total
                            && c.fail_snapshots_rejected == c.total;
                        JunitTestCase {
                            name: c.category.as_str().to_string(),
                            classname: "agent_android.bench.corpus_116".into(),
                            time_secs: 0.0,
                            failure: if ok {
                                None
                            } else {
                                Some(JunitFailure {
                                    message: format!(
                                        "pass={}/{} fail_rejected={}/{}",
                                        c.pass_snapshots_passed,
                                        c.total,
                                        c.fail_snapshots_rejected,
                                        c.total
                                    ),
                                    failure_type: "CorpusFailure".into(),
                                    details: None,
                                })
                            },
                            skipped: None,
                            system_out: None,
                        }
                    })
                    .collect();
                let xml = render_junit_xml(&JunitSuite::from_cases("corpus_116", cases));
                write_private_bytes(jpath, xml.as_bytes())?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "junit_path".into(),
                        Value::String(jpath.display().to_string()),
                    );
                }
            }
            let md = if markdown {
                Some(format!(
                    "## agent-android 116-Task Corpus\n\n- Verified: {}\n- Total tasks: {}\n- Pass snapshots passed: {}\n- Fail snapshots rejected: {}\n",
                    if report.all_verified { "PASS" } else { "FAIL" },
                    report.total_tasks,
                    report.pass_snapshots_passed,
                    report.fail_snapshots_rejected
                ))
            } else {
                None
            };
            Ok((val, md))
        }
        "all" => {
            let val = client.run_bench("all", junit_out, parsed_cat).await?;
            let md = if markdown {
                let eval_sum = run_builtin_eval_corpus();
                let safety_rep = run_safety_bench();
                Some(format_bench_summary_markdown(
                    Some(&eval_sum),
                    Some(&safety_rep),
                    None,
                ))
            } else {
                None
            };
            Ok((val, md))
        }
        other => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported bench suite '{other}' (expected eval|corpus|safety|latency|all)."),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_flow_command(
    client: &Arc<AndroidClient>,
    serial: Option<&str>,
    session_key: Option<&str>,
    file: &Path,
    vars: &[String],
    junit_out: Option<&Path>,
    control_epoch: Option<u64>,
    confirm_risky: bool,
    heal: bool,
    locator_cache: Option<&Path>,
) -> CoreResult<Value> {
    let env_map = parse_var_pairs(vars)?;
    let spec = parse_flow_file(
        file,
        &FlowParseOptions {
            env: env_map,
            ..Default::default()
        },
    )?;
    let run_opts = FlowRunOptions {
        serial: serial.map(ToString::to_string),
        session_key: session_key.map(ToString::to_string),
        control_epoch,
        confirm_risky,
    };
    let report = if heal || locator_cache.is_some() {
        let cache_path = locator_cache
            .map(Path::to_path_buf)
            .or_else(|| heal.then(|| SemanticLocatorCache::default_sidecar_path(file)));
        let cfg = FlowEngineConfig {
            heal,
            locator_cache_path: cache_path,
            ..Default::default()
        };
        execute_flow_with_config(client, &spec, &run_opts, &cfg).await
    } else {
        client.run_flow(&spec, run_opts).await?
    };
    if let Some(jpath) = junit_out {
        let xml = render_junit_xml(&flow_report_to_junit(&report));
        write_private_bytes(jpath, xml.as_bytes())?;
    }
    let mut val = serde_json::to_value(&report)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "outcome".into(),
            Value::String(if report.ok { "done" } else { "not_sent" }.into()),
        );
        if let Some(jpath) = junit_out {
            obj.insert(
                "junit_path".into(),
                Value::String(jpath.display().to_string()),
            );
        }
    }
    Ok(val)
}

#[allow(clippy::too_many_arguments)]
async fn run_fleet_command(
    client: &Arc<AndroidClient>,
    session_key: Option<&str>,
    action: &str,
    serials: &[String],
    all_devices: bool,
    max_concurrency: usize,
    fail_fast: bool,
    file: Option<&Path>,
    vars: &[String],
    junit_out: Option<&Path>,
    control_epoch: Option<u64>,
) -> CoreResult<Value> {
    let mut targets: Vec<String> = serials
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if targets.is_empty() && all_devices {
        let devs = client.devices(false).await?;
        if let Some(arr) = devs.get("devices").and_then(Value::as_array) {
            for d in arr {
                if let Some(s) = d.get("serial").and_then(Value::as_str) {
                    let st = s.trim();
                    if !st.is_empty() && !targets.iter().any(|x| x == st) {
                        targets.push(st.to_string());
                    }
                }
            }
        }
    }
    if targets.is_empty() {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            "fleet requires --serials <s1,s2> or --all-devices with at least one connected device.",
        ));
    }

    let act = action.trim().to_ascii_lowercase();
    let parsed_spec = if act == "flow" {
        let flow_file = file.ok_or_else(|| {
            CoreError::coded("INVALID_PARAMS", "fleet flow requires --file <FLOW>.")
        })?;
        let env_map = parse_var_pairs(vars)?;
        Some(Arc::new(parse_flow_file(
            flow_file,
            &FlowParseOptions {
                env: env_map,
                ..Default::default()
            },
        )?))
    } else if !matches!(act.as_str(), "status" | "qa") {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported fleet action '{action}' (expected status|qa|flow)."),
        ));
    } else {
        None
    };

    let mut registry = DriverRegistry::new();
    let mut dev_clients: HashMap<String, Arc<AndroidClient>> = HashMap::new();
    for target in &targets {
        let dev_client = Arc::new(AndroidClient::with_backend(
            Arc::clone(client.backend()),
            Some(target.clone()),
            client.policy().allow_control,
            client.policy().strict_block,
            client.policy().dry_run,
            client.policy().lock_package.clone(),
            client.runtime_dir().to_path_buf(),
        ));
        dev_clients.insert(target.clone(), Arc::clone(&dev_client));
        registry.register(Arc::new(AndroidDriver::new(dev_client)))?;
    }

    let cfg = FleetConfig {
        serials: targets,
        max_concurrency: max_concurrency.max(1),
        fail_fast,
    };
    let dev_clients = Arc::new(dev_clients);
    let fallback_client = Arc::clone(client);
    let sess_owned = session_key.map(ToString::to_string);
    let act_c = act.clone();
    let report = run_fleet_with_registry(&registry, cfg, move |driver: Arc<dyn DeviceDriver>| {
        let dev_clients_ref = Arc::clone(&dev_clients);
        let fallback_ref = Arc::clone(&fallback_client);
        let sess = sess_owned.clone();
        let op = act_c.clone();
        let spec_opt = parsed_spec.clone();
        async move {
            let cli_ref = driver
                .serial()
                .and_then(|s| dev_clients_ref.get(s))
                .cloned()
                .unwrap_or(fallback_ref);
            match op.as_str() {
                "status" => driver.status().await,
                "qa" => cli_ref.run_qa_read_only(driver.serial()).await,
                "flow" => {
                    let spec = spec_opt.as_ref().expect("flow spec checked above");
                    let rep = cli_ref
                        .run_flow(
                            spec,
                            FlowRunOptions {
                                serial: driver.serial().map(ToString::to_string),
                                session_key: sess,
                                control_epoch,
                                confirm_risky: false,
                            },
                        )
                        .await?;
                    if rep.ok {
                        Ok(serde_json::to_value(rep)?)
                    } else {
                        let first_err = rep
                            .steps
                            .iter()
                            .find_map(|s| s.error.clone())
                            .unwrap_or_else(|| "flow step failed".into());
                        Err(CoreError::coded("FLOW_FAILED", first_err))
                    }
                }
                _ => unreachable!(),
            }
        }
    })
    .await;

    if let Some(jpath) = junit_out {
        let xml = fleet_report_to_junit_xml(&report, &format!("fleet_{act}"));
        write_private_bytes(jpath, xml.as_bytes())?;
    }
    let mut val = serde_json::to_value(&report)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("outcome".into(), Value::String("done".into()));
        obj.insert("action".into(), Value::String(act));
        obj.insert("drivers".into(), registry.inventory_json());
        if let Some(jpath) = junit_out {
            obj.insert(
                "junit_path".into(),
                Value::String(jpath.display().to_string()),
            );
        }
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse CLI args on a large-stack thread: unoptimized clap derive parsing of this many
    /// subcommands needs more than the 2 MiB default test-thread stack.
    fn parse_cli<I, T>(args: I) -> Result<Cli, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString>,
    {
        let args: Vec<std::ffi::OsString> = args.into_iter().map(Into::into).collect();
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(move || {
                let mut cli = Cli::try_parse_from(args)?;
                if cli.serial.is_none() {
                    cli.serial = cli.device_serial.take();
                }
                Ok(cli)
            })
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn cli_vdisplay_find_visual_eval_and_wait_route_cleanly_to_daemon_rpc() {
        let cli_vd = parse_cli([
            "agent-android",
            "--allow-control",
            "vdisplay",
            "create",
            "--width",
            "720",
            "--height",
            "1280",
            "--dpi",
            "280",
        ])
        .unwrap();
        let (method, params) = cli_to_daemon_rpc(&cli_vd, None).unwrap().unwrap();
        assert_eq!(method, "vdisplay");
        assert_eq!(params["action"], "create");
        assert_eq!(params["width"], 720);
        assert_eq!(params["height"], 1280);
        assert_eq!(params["dpi"], 280);

        let cli_fv = parse_cli([
            "agent-android",
            "find-visual",
            "--color",
            "#3A5CFF",
            "--tolerance",
            "12",
            "--display-id",
            "2",
        ])
        .unwrap();
        let (fv_method, fv_params) = cli_to_daemon_rpc(&cli_fv, None).unwrap().unwrap();
        assert_eq!(fv_method, "find_visual");
        assert_eq!(fv_params["color_rgb"], "#3A5CFF");
        assert_eq!(fv_params["tolerance"], 12);
        assert_eq!(fv_params["display_id"], 2);

        let cli_eval = parse_cli([
            "agent-android",
            "eval",
            "--spec",
            r#"{"task_id":"t1","assertions":[{"name":"a1","condition":{"text":"Wi-Fi"}}]}"#,
        ])
        .unwrap();
        let (ev_method, ev_params) = cli_to_daemon_rpc(&cli_eval, None).unwrap().unwrap();
        assert_eq!(ev_method, "eval_task");
        assert_eq!(ev_params["spec"]["task_id"], "t1");

        let cli_bad_wait =
            parse_cli(["agent-android", "wait", "--condition", r#"{"bogus":123}"#]).unwrap();
        let err = cli_to_daemon_rpc(&cli_bad_wait, None).unwrap().unwrap_err();
        assert_eq!(err.code(), "INVALID_PARAMS");
    }

    #[test]
    fn v030_display_power_is_local_control_gated_and_routes_to_act_rpc() {
        let off =
            parse_cli(["agent-android", "display-power", "off", "--display-id", "0"]).unwrap();
        assert_eq!(
            enforce_cli_local_control(&off).unwrap_err().code(),
            "CONTROL_DISABLED"
        );
        let allowed =
            parse_cli(["agent-android", "--allow-control", "display-power", "ON"]).unwrap();
        assert!(enforce_cli_local_control(&allowed).is_ok());
        let (method, params) = cli_to_daemon_rpc(&off, Some("s1")).unwrap().unwrap();
        assert_eq!(method, "act");
        assert_eq!(params["action"], "display_power");
        assert_eq!(params["power_on"], false);
        assert_eq!(params["display_id"], 0);
        let (_, on_params) = cli_to_daemon_rpc(&allowed, None).unwrap().unwrap();
        assert_eq!(on_params["power_on"], true);

        let bad = parse_cli(["agent-android", "display-power", "dim"]).unwrap();
        assert_eq!(
            cli_to_daemon_rpc(&bad, None).unwrap().unwrap_err().code(),
            "INVALID_PARAMS"
        );
    }

    #[test]
    fn v030_find_visual_method_qa_setup_and_direct_adb_flags_route_cleanly() {
        let fv = parse_cli([
            "agent-android",
            "find-visual",
            "--template",
            "icon.png",
            "--method",
            "feature",
        ])
        .unwrap();
        let (m, p) = cli_to_daemon_rpc(&fv, None).unwrap().unwrap();
        assert_eq!(m, "find_visual");
        assert_eq!(p["method"], "feature");
        assert!(parse_cli(["agent-android", "find-visual", "--method", "bogus"]).is_err());

        let qa = parse_cli(["agent-android", "qa", "--read-only"]).unwrap();
        assert!(enforce_cli_local_control(&qa).is_ok());
        assert_eq!(cli_to_daemon_rpc(&qa, None).unwrap().unwrap().0, "qa");

        let setup = parse_cli(["agent-android", "setup", "vision"]).unwrap();
        assert!(enforce_cli_local_control(&setup).is_ok());
        let (m, p) = cli_to_daemon_rpc(&setup, None).unwrap().unwrap();
        assert_eq!(m, "setup");
        assert_eq!(p["component"], "vision");
        assert_eq!(p["allow_download"], false);
        let dl = parse_cli(["agent-android", "setup", "scrcpy", "--download"]).unwrap();
        assert_eq!(
            cli_to_daemon_rpc(&dl, None).unwrap().unwrap().1["allow_download"],
            true
        );

        let direct = parse_cli(["agent-android", "--direct-adb", "status"]).unwrap();
        assert!(direct.direct_adb);
    }

    #[tokio::test]
    async fn v030_offline_mock_dispatch_display_power_qa_setup_and_find_visual_method() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();
        let run = |args: &[&str]| {
            let mut v = vec![
                "agent-android",
                "--mock",
                "--no-daemon",
                "--runtime-dir",
                rt,
            ];
            v.extend_from_slice(args);
            parse_cli(v).unwrap()
        };

        // Read-only mock: display-power fails closed in core.
        let cli = run(&["display-power", "off"]);
        let client = build_client(&cli, tmp.path());
        let err = dispatch_command(client, &cli, None).await.unwrap_err();
        assert_eq!(err.code(), "CONTROL_DISABLED");

        // Control mock: display-power succeeds.
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--allow-control",
            "--runtime-dir",
            rt,
            "display-power",
            "off",
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let out = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(out["power_on"], false);

        // qa --read-only works without --allow-control.
        let cli = run(&["qa", "--read-only"]);
        let client = build_client(&cli, tmp.path());
        let out = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(out["read_only"], true);

        // setup vision (no --download) performs zero network access.
        let cli = run(&["setup", "vision"]);
        let client = build_client(&cli, tmp.path());
        let out = dispatch_command(client, &cli, None).await.unwrap();
        assert!(out.is_object());

        // find-visual rejects unsupported combos before touching the device.
        let cli = run(&["find-visual", "--color", "#000000", "--method", "feature"]);
        let client = build_client(&cli, tmp.path());
        let err = dispatch_command(client, &cli, None).await.unwrap_err();
        assert_eq!(err.code(), "INVALID_PARAMS");
    }

    #[test]
    fn p0_cl_01_record_start_is_local_control_but_stop_and_status_are_read_only() {
        let start = parse_cli(["agent-android", "record", " Start "]).unwrap();
        assert_eq!(
            enforce_cli_local_control(&start).unwrap_err().code(),
            "CONTROL_DISABLED"
        );
        for action in ["stop", "status"] {
            let cli = parse_cli(["agent-android", "record", action]).unwrap();
            assert!(enforce_cli_local_control(&cli).is_ok(), "{action}");
        }
        let allowed = parse_cli(["agent-android", "--allow-control", "record", "start"]).unwrap();
        assert!(enforce_cli_local_control(&allowed).is_ok());
    }

    #[test]
    fn p0_cl_02_resume_requires_tty_and_confirmation_and_never_routes_over_ipc() {
        let cli = parse_cli(["agent-android", "resume"]).unwrap();
        assert!(cli_to_daemon_rpc(&cli, None).is_none());

        let never = || -> std::io::Result<bool> { panic!("must not prompt without a TTY") };
        for (i, o) in [(false, false), (true, false), (false, true)] {
            let err = authorize_operator_resume(i, o, never).unwrap_err();
            assert_eq!(err.code(), "OPERATOR_ONLY");
        }
        assert!(authorize_operator_resume(true, true, || Ok(true)).is_ok());
        assert_eq!(
            authorize_operator_resume(true, true, || Ok(false))
                .unwrap_err()
                .code(),
            "OPERATOR_ONLY"
        );
        assert_eq!(
            authorize_operator_resume(true, true, || Err(std::io::Error::other("no tty")))
                .unwrap_err()
                .code(),
            "OPERATOR_ONLY"
        );
        assert!(is_resume_confirmation(" YES\n"));
        assert!(is_resume_confirmation("y"));
        assert!(!is_resume_confirmation(""));
        assert!(!is_resume_confirmation("no"));
    }

    #[tokio::test]
    async fn p0_cl_02_local_resume_clears_pause_json_after_confirmation() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));
        client.pause(Some("manual login".into()));
        assert!(tmp.path().join("pause.json").exists());
        // Piped / non-TTY invocation is refused and pause stays in force.
        assert!(authorize_operator_resume(false, false, || Ok(true)).is_err());
        assert!(tmp.path().join("pause.json").exists());
        authorize_operator_resume(true, true, || Ok(true)).unwrap();
        match agent_android_core::verify_current_process_not_agent_descendant() {
            Ok(_) => {
                let res = client.resume_local().unwrap();
                assert_eq!(res["resumed"], true);
                assert!(!tmp.path().join("pause.json").exists());
            }
            Err(_) => {
                let err = client.resume_local().unwrap_err();
                assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
                assert!(tmp.path().join("pause.json").exists());
            }
        }
    }

    #[tokio::test]
    async fn p2_cl_01_vdisplay_create_package_launches_onto_new_display() {
        let tmp = tempfile::tempdir().unwrap();
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--allow-control",
            "vdisplay",
            "create",
            "--package",
            "com.android.settings",
        ])
        .unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let res = dispatch_command(client, &cli, Some("sess")).await.unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert_eq!(res["launch"]["ok"], true, "{res}");

        let created = json!({ "ok": true, "display_id": 7 });
        assert_eq!(
            vdisplay_launch_target("create", Some(" com.x "), &created),
            Some(("com.x", 7))
        );
        assert_eq!(
            vdisplay_launch_target("destroy", Some("com.x"), &created),
            None
        );
        assert_eq!(vdisplay_launch_target("create", None, &created), None);
        assert_eq!(vdisplay_launch_target("create", Some(" "), &created), None);
        let act = vdisplay_launch_action("com.x", 7, None, Some("s"));
        assert_eq!(act.action, "launch_app");
        assert_eq!(act.display_id, Some(7));
        assert_eq!(act.package.as_deref(), Some("com.x"));

        let failed =
            attach_vdisplay_launch(created, Err(CoreError::coded("APP_LAUNCH_FAILED", "nope")));
        assert_eq!(failed["ok"], false);
        assert_eq!(failed["error"], "APP_LAUNCH_FAILED");
        assert_eq!(failed["display_id"], 7);
    }

    #[tokio::test]
    async fn wave3_wait_auth_expect_flags_and_logcat_tail_route_to_daemon_and_direct() {
        let cli = parse_cli([
            "agent-android",
            "wait-auth",
            "--expect-text",
            "Home",
            "--expect-selector",
            "role=button",
        ])
        .unwrap();
        let (method, params) = cli_to_daemon_rpc(&cli, None).unwrap().unwrap();
        assert_eq!(method, "wait_auth");
        assert_eq!(params["expect_text"], "Home");
        assert_eq!(params["expect_selector"], "role=button");

        let cli = parse_cli(["agent-android", "logcat", "read", "--tail", "--max", "5"]).unwrap();
        let (method, params) = cli_to_daemon_rpc(&cli, None).unwrap().unwrap();
        assert_eq!(method, "logcat");
        assert_eq!(params["tail"], true);
        assert_eq!(params["max"], 5);

        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "wait-auth",
            "--expect-text",
            "Wi-Fi",
            "--timeout",
            "2",
            "--interval",
            "0.05",
            "--settle",
            "0.05",
        ])
        .unwrap();
        let res = dispatch_command(client, &cli, None).await.unwrap();
        assert_ne!(res["ok"], false, "{res}");
    }

    #[test]
    fn v040_fill_secret_parses_is_read_only_gated_and_routes_to_daemon_rpc() {
        let args = [
            "agent-android",
            "fill-secret",
            "--alias",
            "login_pw",
            "--provider",
            "env",
            "--allowed-package",
            "com.example.app",
            "--allowed-package",
            "com.example.other.",
            "--ref",
            "@e3",
            "--clear",
            "--submit",
            "--observation-id",
            "obs_1_abc",
            "--control-epoch",
            "7",
        ];
        let ro = parse_cli(args).unwrap();
        assert_eq!(
            enforce_cli_local_control(&ro).unwrap_err().code(),
            "CONTROL_DISABLED"
        );
        let mut rw_args = vec!["agent-android", "--allow-control"];
        rw_args.extend_from_slice(&args[1..]);
        let rw = parse_cli(rw_args).unwrap();
        assert!(enforce_cli_local_control(&rw).is_ok());
        let (method, params) = cli_to_daemon_rpc(&rw, Some("sess")).unwrap().unwrap();
        assert_eq!(method, "fill_secret");
        assert_eq!(params["alias"], "login_pw");
        assert_eq!(params["provider"], "env");
        assert_eq!(
            params["allowed_packages"],
            json!(["com.example.app", "com.example.other."])
        );
        assert_eq!(params["target_ref"], "@e3");
        assert_eq!(params["clear"], true);
        assert_eq!(params["submit"], true);
        assert_eq!(params["control_epoch"], 7);
        assert_eq!(params["session_key"], "sess");
        // No secret value is ever part of the request.
        assert!(params.get("text").is_none() && params.get("value").is_none());
        // The wire shape round-trips through the core request type (`ref` alias accepted).
        let req: FillSecretRequest = serde_json::from_value(params).unwrap();
        assert_eq!(req.target_ref.as_deref(), Some("@e3"));
    }

    #[test]
    fn v040_control_epoch_and_lock_renew_preempt_gating() {
        let tap = parse_cli(["agent-android", "tap", "@e1", "--control-epoch", "4"]).unwrap();
        let (_, p) = cli_to_daemon_rpc(&tap, Some("s")).unwrap().unwrap();
        assert_eq!(p["control_epoch"], 4);
        let act = parse_cli(["agent-android", "act", "home", "--control-epoch", "5"]).unwrap();
        let (_, p) = cli_to_daemon_rpc(&act, Some("s")).unwrap().unwrap();
        assert_eq!(p["control_epoch"], 5);
        let fill = parse_cli([
            "agent-android",
            "fill",
            "@e2",
            "hello",
            "--control-epoch",
            "6",
        ])
        .unwrap();
        let (_, p) = cli_to_daemon_rpc(&fill, Some("s")).unwrap().unwrap();
        assert_eq!(p["control_epoch"], 6);

        for op in ["acquire", "renew", "preempt"] {
            let lock = parse_cli(["agent-android", "lock", op]).unwrap();
            assert_eq!(
                enforce_cli_local_control(&lock).unwrap_err().code(),
                "CONTROL_DISABLED",
                "{op}"
            );
            let lock = parse_cli(["agent-android", "--allow-control", "lock", op]).unwrap();
            assert!(enforce_cli_local_control(&lock).is_ok(), "{op}");
        }
        let status = parse_cli(["agent-android", "lock", "status"]).unwrap();
        assert!(enforce_cli_local_control(&status).is_ok());
    }

    #[test]
    fn v040_add_mcp_serve_mirror_and_mcp_profile_parse() {
        let cli = parse_cli([
            "agent-android",
            "add-mcp",
            "cursor",
            "--profile",
            "compact",
            "--dry-run",
            "--config-path",
            "/tmp/x.json",
        ])
        .unwrap();
        match cli.command {
            Commands::AddMcp {
                ref client,
                ref profile,
                remove,
                ..
            } => {
                assert_eq!(client, "cursor");
                assert_eq!(profile, "compact");
                assert!(cli.dry_run && !remove);
            }
            ref other => panic!("unexpected {other:?}"),
        }
        let mirror = parse_cli(["agent-android", "serve-mirror"]).unwrap();
        match mirror.command {
            Commands::ServeMirror {
                ref host,
                port,
                fps,
                max_dim,
                quality,
                ..
            } => {
                assert_eq!(host, "127.0.0.1");
                assert_eq!((port, max_dim, quality), (0, 960, 75));
                assert!((fps - 2.0).abs() < f64::EPSILON);
            }
            ref other => panic!("unexpected {other:?}"),
        }
        let mcp = parse_cli(["agent-android", "mcp", "--profile", "compact"]).unwrap();
        assert!(matches!(
            mcp.command,
            Commands::Mcp { ref profile, .. } if profile == "compact"
        ));
        // Neither command is ever forwarded to a daemon.
        assert!(cli_to_daemon_rpc(&cli, None).is_none());
        assert!(cli_to_daemon_rpc(&mirror, None).is_none());
    }

    #[test]
    fn v040_add_mcp_writes_read_only_entry_and_ready_envelope_has_no_resume() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tmp.path().join("mcp.json");
        let dry = run_add_mcp(
            "cursor",
            Some(cfg.clone()),
            None,
            Some("agent-android-mcp".into()),
            false,
            "compact",
            true,
            false,
        )
        .unwrap();
        assert_eq!(dry["action"], "dry_run");
        assert!(!cfg.exists(), "dry-run must not touch the filesystem");

        let added = run_add_mcp(
            "cursor",
            Some(cfg.clone()),
            None,
            Some("agent-android-mcp".into()),
            false,
            "compact",
            false,
            false,
        )
        .unwrap();
        assert_eq!(added["ok"], true);
        assert_eq!(added["action"], "added");
        assert_eq!(added["allow_control"], false);
        let written = std::fs::read_to_string(&cfg).unwrap();
        assert!(written.contains("agent-android"));
        assert!(written.contains("compact"));
        assert!(!written.contains("--allow-control"));

        let removed = run_add_mcp(
            "cursor",
            Some(cfg.clone()),
            None,
            None,
            false,
            "full",
            false,
            true,
        )
        .unwrap();
        assert_eq!(removed["action"], "removed");
        assert_eq!(
            run_add_mcp("nope", None, None, None, false, "full", true, false)
                .unwrap_err()
                .code(),
            "INVALID_PARAMS"
        );

        let ready = mirror_ready_envelope(
            "127.0.0.1".into(),
            4242,
            "http://127.0.0.1:4242/?token=abc".into(),
        );
        assert_eq!(ready["ok"], true);
        assert_eq!(ready["privacy_curtain"], true);
        assert_eq!(ready["takeover_endpoint"], "/api/takeover");
        assert_eq!(ready["resume_over_http"], false);
        assert!(ready.get("token").is_none());
    }

    #[tokio::test]
    async fn v040_diagnose_html_and_fill_secret_read_only_offline_mock() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();
        let html = tmp.path().join("report.html");
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--runtime-dir",
            rt,
            "diagnose",
            "--html-out",
            html.to_str().unwrap(),
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let res = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(res["ok"], true, "{res}");
        assert!(html.is_file());
        assert_eq!(res["html_path"], html.display().to_string());

        // Plain `--html` picks a default path inside the runtime dir.
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--runtime-dir",
            rt,
            "diagnose",
            "--html",
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let res = dispatch_command(client, &cli, None).await.unwrap();
        let path = res["html_path"].as_str().unwrap();
        assert!(path.ends_with(".html") && path.starts_with(rt), "{path}");

        // Without --html there is no HTML report.
        let cli = parse_cli(["agent-android", "--mock", "--runtime-dir", rt, "diagnose"]).unwrap();
        let client = build_client(&cli, tmp.path());
        let res = dispatch_command(client, &cli, None).await.unwrap();
        assert!(res.get("html_path").is_none());

        // Read-only mock: fill-secret fails closed in core with CONTROL_DISABLED.
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--runtime-dir",
            rt,
            "fill-secret",
            "--alias",
            "pw",
            "--allow-any-non-sensitive",
            "--ref",
            "@e1",
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let err = dispatch_command(client, &cli, None).await.unwrap_err();
        assert_eq!(err.code(), "CONTROL_DISABLED");
    }

    #[tokio::test]
    async fn v050_control_epoch_on_all_remaining_mutating_subcommands_and_new_commands() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();

        // All 12 remaining mutating subcommands accept `--control-epoch` and forward it cleanly.
        for (argv, expected_method) in [
            (vec!["home", "--control-epoch", "42"], "act"),
            (vec!["back", "--control-epoch", "42"], "act"),
            (vec!["rotate", "landscape", "--control-epoch", "42"], "act"),
            (
                vec!["launch", "com.android.settings", "--control-epoch", "42"],
                "act",
            ),
            (
                vec!["terminate", "com.android.settings", "--control-epoch", "42"],
                "act",
            ),
            (vec!["display-power", "off", "--control-epoch", "42"], "act"),
            (
                vec!["vdisplay", "create", "--control-epoch", "42"],
                "vdisplay",
            ),
            (vec!["dnd", "on", "--control-epoch", "42"], "dnd"),
            (
                vec![
                    "push",
                    "local.txt",
                    "/data/local/tmp/local.txt",
                    "--control-epoch",
                    "42",
                ],
                "push",
            ),
            (
                vec![
                    "batch",
                    "--steps",
                    "[{\"action\":\"home\"}]",
                    "--control-epoch",
                    "42",
                ],
                "batch",
            ),
            (vec!["record", "start", "--control-epoch", "42"], "record"),
            (vec!["wait-ready", "--control-epoch", "42"], "wait_ready"),
        ] {
            let mut full = vec!["agent-android", "--allow-control"];
            full.extend(argv);
            let cli = parse_cli(full).unwrap();
            let (m, p) = cli_to_daemon_rpc(&cli, Some("s1")).unwrap().unwrap();
            assert_eq!(m, expected_method);
            assert_eq!(p["control_epoch"], 42, "{expected_method}: {p}");
        }

        // New subcommands parse & execute offline against mock backend.
        let flow_path = tmp.path().join("test_flow.yaml");
        std::fs::write(
            &flow_path,
            "appId: com.android.settings\n---\n- assertVisible: \"${TARGET}\"\n- home\n",
        )
        .unwrap();
        let flow_junit = tmp.path().join("flow.junit.xml");
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--allow-control",
            "--runtime-dir",
            rt,
            "flow",
            "run",
            flow_path.to_str().unwrap(),
            "--var",
            "TARGET=Wi-Fi",
            "--junit-out",
            flow_junit.to_str().unwrap(),
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let flow_out = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(flow_out["ok"], true, "{flow_out}");
        assert!(flow_junit.is_file());

        // bench eval, corpus, safety, latency
        let bench_junit = tmp.path().join("bench.junit.xml");
        for args in [
            vec![
                "bench",
                "eval",
                "--junit-out",
                bench_junit.to_str().unwrap(),
            ],
            vec!["bench", "corpus", "--category", "contacts"],
            vec!["bench", "safety"],
            vec![
                "bench",
                "latency",
                "--iterations",
                "5",
                "--max-p95-ms",
                "5000",
            ],
        ] {
            let mut full = vec![
                "agent-android",
                "--mock",
                "--no-daemon",
                "--runtime-dir",
                rt,
            ];
            full.extend(args);
            let cli = parse_cli(full).unwrap();
            let client = build_client(&cli, tmp.path());
            let res = dispatch_command(client, &cli, None).await.unwrap();
            assert_eq!(res["ok"], true, "{res}");
        }
        assert!(bench_junit.is_file());

        // assert-visual & query-visual fail closed with VLM_NOT_CONFIGURED
        for sub in ["assert-visual", "query-visual"] {
            let cli = parse_cli([
                "agent-android",
                "--mock",
                "--no-daemon",
                "--runtime-dir",
                rt,
                sub,
                "--prompt",
                "Is Wi-Fi shown?",
            ])
            .unwrap();
            let client = build_client(&cli, tmp.path());
            let err = dispatch_command(client, &cli, None).await.unwrap_err();
            assert_eq!(err.code(), "VLM_NOT_CONFIGURED", "{sub}");
        }

        // audio offline mock
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--runtime-dir",
            rt,
            "audio",
            "--duration-ms",
            "200",
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let audio = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(audio["ok"], true, "{audio}");

        // fleet status & fleet qa offline mock
        let fleet_junit = tmp.path().join("fleet.junit.xml");
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--runtime-dir",
            rt,
            "fleet",
            "qa",
            "--serials",
            "mock-1,mock-2",
            "--max-concurrency",
            "2",
            "--junit-out",
            fleet_junit.to_str().unwrap(),
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let fleet = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(fleet["ok"], true, "{fleet}");
        assert_eq!(fleet["total"], 2);
        assert!(fleet_junit.is_file());

        // diagnose --timeline-out & --otel-out
        let tl_path = tmp.path().join("timeline.html");
        let otel_path = tmp.path().join("trace.json");
        let cli = parse_cli([
            "agent-android",
            "--mock",
            "--no-daemon",
            "--runtime-dir",
            rt,
            "diagnose",
            "--timeline-out",
            tl_path.to_str().unwrap(),
            "--otel-out",
            otel_path.to_str().unwrap(),
        ])
        .unwrap();
        let client = build_client(&cli, tmp.path());
        let diag = dispatch_command(client, &cli, None).await.unwrap();
        assert_eq!(diag["ok"], true, "{diag}");
        assert!(tl_path.is_file());
        assert!(otel_path.is_file());

        // setup vision --build-prototypes & mcp --enable-oauth parse
        let setup_cli =
            parse_cli(["agent-android", "setup", "vision", "--build-prototypes"]).unwrap();
        let (_, sp) = cli_to_daemon_rpc(&setup_cli, None).unwrap().unwrap();
        assert_eq!(sp["build_prototypes"], true);

        let mcp_cli = parse_cli(["agent-android", "mcp", "--http", "--enable-oauth"]).unwrap();
        assert!(matches!(
            mcp_cli.command,
            Commands::Mcp {
                http: true,
                enable_oauth: true,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn v051_cli_direct_adb_otg_vision_dag_wireframe_touch_plan_and_find_visual_flags() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();

        // --direct-adb triggers strict local override so daemon proxy is never silently used.
        let direct_cli =
            parse_cli(["agent-android", "--direct-adb", "observe", "--wireframe"]).unwrap();
        assert!(has_strict_local_override(&direct_cli));
        let client_ro = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let wf = dispatch_command(Arc::clone(&client_ro), &direct_cli, None)
            .await
            .unwrap();
        assert_eq!(wf["ok"], true, "{wf}");

        // otg probe is read-only; otg key/mouse are gated by --allow-control.
        let otg_probe = parse_cli(["agent-android", "--mock", "otg", "probe"]).unwrap();
        assert!(enforce_cli_local_control(&otg_probe).is_ok());
        let probe_res = dispatch_command(Arc::clone(&client_ro), &otg_probe, None)
            .await
            .unwrap();
        assert_eq!(probe_res["ok"], true);

        let otg_key_ro =
            parse_cli(["agent-android", "--mock", "otg", "key", "--text", "hi"]).unwrap();
        assert_eq!(
            enforce_cli_local_control(&otg_key_ro).unwrap_err().code(),
            "CONTROL_DISABLED"
        );
        let otg_mouse_ro = parse_cli([
            "agent-android",
            "--mock",
            "otg",
            "mouse",
            "--dx",
            "-5",
            "--dy",
            "10",
            "--buttons",
            "1",
        ])
        .unwrap();
        assert_eq!(
            enforce_cli_local_control(&otg_mouse_ro).unwrap_err().code(),
            "CONTROL_DISABLED"
        );

        // vision-dag --file runs offline against mock backend.
        let dag_path = tmp.path().join("dag.json");
        std::fs::write(
            &dag_path,
            r#"{"nodes":{"entry":{"name":"entry","recognition":{"kind":"color_match","rgb_min":[240,240,245],"rgb_max":[255,255,255],"min_pixels":10}}}}"#,
        )
        .unwrap();
        let dag_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "vision-dag",
            "--file",
            dag_path.to_str().unwrap(),
            "--entry",
            "entry",
            "--max-steps",
            "4",
        ])
        .unwrap();
        let dag_res = dispatch_command(Arc::clone(&client_ro), &dag_cli, None)
            .await
            .unwrap();
        assert_eq!(dag_res["ok"], true, "{dag_res}");

        // find-visual extended flags work end-to-end.
        let fv_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "find-visual",
            "--color",
            "248,249,252",
            "--tolerance",
            "4",
            "--multi",
            "--green-mask",
            "--scale-ref-width",
            "1080",
            "--homography",
            "--order-by",
            "horizontal",
            "--result-index",
            "0",
            "--max-matches",
            "3",
        ])
        .unwrap();
        let fv_res = dispatch_command(Arc::clone(&client_ro), &fv_cli, None)
            .await
            .unwrap();
        assert_eq!(fv_res["ok"], true, "{fv_res}");

        // act --touch-plan forwards multi_touch plan.
        let client_ctl = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let mt_cli = parse_cli([
            "agent-android",
            "--mock",
            "--allow-control",
            "act",
            "multi_touch",
            "--touch-plan",
            r#"{"steps":[{"t_ms":0,"pointer_id":0,"action":"down","x":100,"y":200},{"t_ms":10,"pointer_id":0,"action":"up","x":100,"y":200}]}"#,
        ])
        .unwrap();
        let mt_res = dispatch_command(client_ctl, &mt_cli, None).await.unwrap();
        assert_eq!(mt_res["ok"], true, "{mt_res}");
    }

    #[tokio::test]
    async fn v060_cli_estop_quarantine_say_cameras_vdisplay_park_screenshot_fast_and_fleet() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();
        let client_ro = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. say <TEXT> pushes steering guidance directly to local SteeringQueue (never over daemon RPC).
        let say_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "say",
            "Check 2FA",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&say_cli, None).is_none());
        let say_res = dispatch_command(Arc::clone(&client_ro), &say_cli, None)
            .await
            .unwrap();
        assert_eq!(say_res["ok"], true);
        assert_eq!(say_res["message"]["source"], "cli");
        assert_eq!(client_ro.steering_peek().unwrap()["count"], 1);

        // 2. cameras lists device cameras (read-only).
        let cam_cli =
            parse_cli(["agent-android", "--mock", "--runtime-dir", rt, "cameras"]).unwrap();
        let (cam_rpc, _) = cli_to_daemon_rpc(&cam_cli, None).unwrap().unwrap();
        assert_eq!(cam_rpc, "list_cameras");
        let cam_res = dispatch_command(Arc::clone(&client_ro), &cam_cli, None)
            .await
            .unwrap();
        assert_eq!(cam_res["ok"], true);
        assert!(cam_res["cameras"].is_array());

        // 3. screenshot --fast --budget-ms 500 --max-dim 720 routes to screenshot_fast.
        let shot_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "screenshot",
            "--fast",
            "--budget-ms",
            "500",
            "--max-dim",
            "720",
        ])
        .unwrap();
        let (shot_rpc, shot_params) = cli_to_daemon_rpc(&shot_cli, None).unwrap().unwrap();
        assert_eq!(shot_rpc, "screenshot_fast");
        assert_eq!(shot_params["budget_ms"], 500);
        assert_eq!(shot_params["max_dim"], 720);
        let shot_res = dispatch_command(Arc::clone(&client_ro), &shot_cli, None)
            .await
            .unwrap();
        assert_eq!(shot_res["ok"], true);
        assert_eq!(shot_res["format"], "jpeg");
        assert_eq!(shot_res["max_dim"], 720);

        // 4. observe --video-codec / --decoder / --camera-facing / --camera-id forwards options.
        let obs_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "observe",
            "--video-codec",
            "h265",
            "--decoder",
            "pure_rust_h264",
            "--camera-facing",
            "back",
            "--camera-id",
            "0",
        ])
        .unwrap();
        let (obs_rpc, obs_params) = cli_to_daemon_rpc(&obs_cli, None).unwrap().unwrap();
        assert_eq!(obs_rpc, "observe");
        assert_eq!(obs_params["video_codec"], "h265");
        assert_eq!(obs_params["decoder_preference"], "pure_rust_h264");
        assert_eq!(obs_params["camera_facing"], "back");
        assert_eq!(obs_params["camera_id"], "0");
        let obs_res = dispatch_command(Arc::clone(&client_ro), &obs_cli, None)
            .await
            .unwrap();
        assert_eq!(obs_res["ok"], true);

        // 5. vdisplay park & unpark are gated in read-only mode and work when control enabled.
        for op in ["park", "unpark"] {
            let ro_vd = parse_cli([
                "agent-android",
                "--mock",
                "--runtime-dir",
                rt,
                "vdisplay",
                op,
                "--display-id",
                "1",
            ])
            .unwrap();
            assert_eq!(
                enforce_cli_local_control(&ro_vd).unwrap_err().code(),
                "CONTROL_DISABLED"
            );
        }
        let client_ctl = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let vd_create = parse_cli([
            "agent-android",
            "--mock",
            "--allow-control",
            "--runtime-dir",
            rt,
            "vdisplay",
            "create",
        ])
        .unwrap();
        let vd_created = dispatch_command(Arc::clone(&client_ctl), &vd_create, None)
            .await
            .unwrap();
        let did = vd_created["display_id"].as_u64().unwrap_or(2).to_string();
        for op in ["park", "unpark"] {
            tokio::time::sleep(std::time::Duration::from_millis(60)).await;
            let vd_cli = parse_cli([
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "vdisplay",
                op,
                "--display-id",
                &did,
            ])
            .unwrap();
            let res = dispatch_command(Arc::clone(&client_ctl), &vd_cli, None)
                .await
                .unwrap();
            assert_eq!(res["ok"], true, "{op}: {res}");
        }

        // 6. fleet routes through DriverRegistry + AndroidDriver + run_fleet_with_registry.
        let fleet_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "fleet",
            "status",
            "--serials",
            "mock-1,emulator-5554",
        ])
        .unwrap();
        let fleet_res = dispatch_command(Arc::clone(&client_ro), &fleet_cli, None)
            .await
            .unwrap();
        assert_eq!(fleet_res["ok"], true, "{fleet_res}");
        assert_eq!(fleet_res["total"], 2);
        assert_eq!(fleet_res["passed"], 2);
        assert_eq!(fleet_res["drivers"][0]["platform"], "android");
        assert_eq!(fleet_res["drivers"][1]["platform"], "android_emulator");

        // 7. estop trigger/status/--clear and quarantine status/clear gates.
        // Manual `estop` trigger runs locally (never over daemon IPC) so agents cannot trigger it remotely.
        let estop_trig = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "estop",
            "--reason",
            "cli test",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&estop_trig, None).is_none());
        let trig_res = dispatch_command(Arc::clone(&client_ro), &estop_trig, None)
            .await
            .unwrap();
        assert_eq!(trig_res["ok"], true);
        assert!(tmp.path().join("estop.json").exists());

        let estop_st = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "estop",
            "--status",
        ])
        .unwrap();
        assert_eq!(
            cli_to_daemon_rpc(&estop_st, None).unwrap().unwrap().0,
            "estop_status"
        );
        let st_res = dispatch_command(Arc::clone(&client_ro), &estop_st, None)
            .await
            .unwrap();
        assert_eq!(st_res["active"], true);

        let estop_clr = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "estop",
            "--clear",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&estop_clr, None).is_none());
        assert!(authorize_operator_resume(false, false, || Ok(true)).is_err());
        authorize_operator_resume(true, true, || Ok(true)).unwrap();
        match agent_android_core::verify_current_process_not_agent_descendant() {
            Ok(_) => {
                let clr = client_ro.estop_clear_local().unwrap();
                assert_eq!(clr["active"], false);
            }
            Err(_) => {
                let err = client_ro.estop_clear_local().unwrap_err();
                assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
            }
        }

        let q_st = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "quarantine",
            "status",
        ])
        .unwrap();
        assert_eq!(
            cli_to_daemon_rpc(&q_st, None).unwrap().unwrap().0,
            "quarantine_status"
        );
        let q_res = dispatch_command(Arc::clone(&client_ro), &q_st, None)
            .await
            .unwrap();
        assert_eq!(q_res["ok"], true);

        let q_clr = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "quarantine",
            "clear",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&q_clr, None).is_none());
        authorize_operator_resume(true, true, || Ok(true)).unwrap();
        match agent_android_core::verify_current_process_not_agent_descendant() {
            Ok(_) => {
                let clr = client_ro.quarantine_clear_local(None).unwrap();
                assert_eq!(clr["quarantined"], false);
            }
            Err(_) => {
                let err = client_ro.quarantine_clear_local(None).unwrap_err();
                assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
            }
        }
    }

    #[tokio::test]
    async fn wave2b_fleet_per_device_client_isolation_say_local_observe_thumb_audio_source_and_daemon_uid()
     {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();

        // 1. fleet qa and fleet flow isolate per-device AndroidClient instances in mock mode.
        let client_ro = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let fleet_qa = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "fleet",
            "qa",
            "--serials",
            "dev-a,dev-b",
            "--max-concurrency",
            "2",
        ])
        .unwrap();
        let qa_res = dispatch_command(Arc::clone(&client_ro), &fleet_qa, None)
            .await
            .unwrap();
        assert_eq!(qa_res["ok"], true, "{qa_res}");
        assert_eq!(qa_res["total"], 2);
        assert_eq!(qa_res["passed"], 2);

        let flow_path = tmp.path().join("fleet_flow.yaml");
        std::fs::write(
            &flow_path,
            "name: fleet_isolation\nsteps:\n  - action: status\n",
        )
        .unwrap();
        let fleet_flow = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "fleet",
            "flow",
            "--serials",
            "dev-a,dev-b",
            "--max-concurrency",
            "2",
            "--file",
            flow_path.to_str().unwrap(),
        ])
        .unwrap();
        let flow_res = dispatch_command(Arc::clone(&client_ro), &fleet_flow, None)
            .await
            .unwrap();
        assert_eq!(flow_res["ok"], true, "{flow_res}");
        assert_eq!(flow_res["total"], 2);
        assert_eq!(flow_res["passed"], 2);
        let devices = flow_res["devices"].as_array().unwrap();
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0]["serial"], "dev-a");
        assert_eq!(devices[1]["serial"], "dev-b");

        // 2. say never routes over daemon RPC and writes directly to local SteeringQueue.
        let say_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "say",
            "Pause for OTP",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&say_cli, None).is_none());
        let say_res = dispatch_command(Arc::clone(&client_ro), &say_cli, None)
            .await
            .unwrap();
        assert_eq!(say_res["ok"], true);
        assert_eq!(say_res["message"]["text"], "Pause for OTP");
        assert_eq!(say_res["message"]["source"], "cli");
        let peeked = SteeringQueue::new(tmp.path().to_path_buf()).peek().unwrap();
        assert_eq!(peeked.len(), 1);
        assert_eq!(peeked[0].text, "Pause for OTP");

        // 3. observe --include-thumbnail forwards to RPC and direct ObserveOptions.
        let obs_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "observe",
            "--include-thumbnail",
        ])
        .unwrap();
        let (obs_method, obs_params) = cli_to_daemon_rpc(&obs_cli, None).unwrap().unwrap();
        assert_eq!(obs_method, "observe");
        assert_eq!(obs_params["include_thumbnail"], true);
        let obs_res = dispatch_command(Arc::clone(&client_ro), &obs_cli, None)
            .await
            .unwrap();
        assert_eq!(obs_res["ok"], true);

        // 4. audio --source forwards source in RPC JSON.
        let audio_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "audio",
            "--duration-ms",
            "500",
            "--source",
            "playback",
        ])
        .unwrap();
        let (audio_method, audio_params) = cli_to_daemon_rpc(&audio_cli, None).unwrap().unwrap();
        assert_eq!(audio_method, "audio_listen");
        assert_eq!(audio_params["duration_ms"], 500);
        assert_eq!(audio_params["source"], "playback");

        // 5. daemon start --operator-uid parses cleanly.
        let daemon_cli =
            parse_cli(["agent-android", "daemon", "start", "--operator-uid", "1000"]).unwrap();
        match daemon_cli.command {
            Commands::Daemon {
                action,
                operator_uid,
                ..
            } => {
                assert_eq!(action, "start");
                assert_eq!(operator_uid, Some(1000));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[tokio::test]
    async fn v081_cli_flow_subfile_ground_visual_reactive_dag_otg_and_mirror_video_stream() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();

        // 1. CLI `flow run` loads nested `runFlow: sub/child.yaml` via `parse_flow_file`
        let sub_dir = tmp.path().join("flows").join("sub");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::write(
            sub_dir.join("child.yaml"),
            "---\n- assertVisible: \"Wi-Fi\"\n",
        )
        .unwrap();
        let main_flow = tmp.path().join("flows").join("main.yaml");
        std::fs::write(
            &main_flow,
            "name: Nested CLI Flow\n---\n- runFlow: sub/child.yaml\n",
        )
        .unwrap();
        let client_ro = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let flow_res = run_flow_command(
            &client_ro,
            None,
            None,
            &main_flow,
            &[],
            None,
            None,
            false,
            false,
            None,
        )
        .await
        .unwrap();
        assert_eq!(flow_res["ok"], true);
        assert_eq!(flow_res["passed_steps"], 1);

        // 2. Read-only CLI guard refuses ground-visual --execute, vision-dag --execute, and otg abs_touch/start_accessory
        let gv = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "ground-visual",
            "--goal",
            "Tap Wi-Fi",
            "--allow-vlm",
            "--execute",
        ])
        .unwrap();
        assert_eq!(
            enforce_cli_local_control(&gv).unwrap_err().code(),
            "CONTROL_DISABLED"
        );

        let otg_abs = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "otg",
            "abs_touch",
            "--x",
            "12000",
            "--y",
            "16000",
        ])
        .unwrap();
        assert_eq!(
            enforce_cli_local_control(&otg_abs).unwrap_err().code(),
            "CONTROL_DISABLED"
        );

        let dag_exec = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "vision-dag",
            "--file",
            main_flow.to_str().unwrap(),
            "--execute",
        ])
        .unwrap();
        assert_eq!(
            enforce_cli_local_control(&dag_exec).unwrap_err().code(),
            "CONTROL_DISABLED"
        );

        // 3. serve-mirror --video-stream --video-codec h265 parses cleanly
        let mirror_cli = parse_cli([
            "agent-android",
            "serve-mirror",
            "--video-stream",
            "--video-codec",
            "h265",
        ])
        .unwrap();
        match mirror_cli.command {
            Commands::ServeMirror {
                video_stream,
                ref video_codec,
                ..
            } => {
                assert!(video_stream);
                assert_eq!(video_codec, "h265");
            }
            other => panic!("unexpected {other:?}"),
        }

        // 4. --approval-mode, --approval-receipt, and operator `approvals` CLI parse & bypass daemon
        let app_cli = parse_cli([
            "agent-android",
            "--mock",
            "--allow-control",
            "--approval-mode",
            "broker_required",
            "--approval-receipt",
            "{\"receipt_id\":\"r1\"}",
            "tap",
            "100",
            "200",
        ])
        .unwrap();
        assert!(has_strict_local_override(&app_cli));
        assert_eq!(app_cli.approval_mode.as_deref(), Some("broker_required"));
        assert!(app_cli.approval_receipt.is_some());

        let approvals_cli =
            parse_cli(["agent-android", "--runtime-dir", rt, "approvals", "list"]).unwrap();
        assert!(cli_to_daemon_rpc(&approvals_cli, None).is_none());
        let approvals_client = build_client(&approvals_cli, tmp.path());
        let list_out = dispatch_command(approvals_client, &approvals_cli, None)
            .await
            .unwrap();
        assert_eq!(list_out["ok"], true);
        assert_eq!(list_out["pending_count"], 0);
    }

    #[tokio::test]
    async fn cli_fixes_control_gates_exit_codes_call_guard_add_mcp_and_receipts() {
        // 1. enforce_cli_local_control covers PairWifi, mutating Connect ops, and Lock(release --end-keep-awake)
        for argv in [
            vec!["agent-android", "pair-wifi", "192.168.1.5:37000", "123456"],
            vec!["agent-android", "connect", "connect", "192.168.1.5:5555"],
            vec!["agent-android", "connect", "connect-mdns"],
            vec!["agent-android", "connect", "disconnect", "192.168.1.5:5555"],
            vec!["agent-android", "connect", "remove", "192.168.1.5:5555"],
            vec!["agent-android", "connect", "enable-tcpip"],
            vec!["agent-android", "connect", "switch-usb"],
            vec!["agent-android", "connect", "pair", "192.168.1.5:37000"],
            vec!["agent-android", "lock", "release", "--end-keep-awake"],
        ] {
            let cli = parse_cli(argv.clone()).unwrap();
            let err = enforce_cli_local_control(&cli).unwrap_err();
            assert_eq!(err.code(), "CONTROL_DISABLED", "failed for {argv:?}");
        }
        // Read-only variants remain allowed
        assert!(
            enforce_cli_local_control(&parse_cli(["agent-android", "connect", "list"]).unwrap())
                .is_ok()
        );
        assert!(
            enforce_cli_local_control(&parse_cli(["agent-android", "lock", "release"]).unwrap())
                .is_ok()
        );

        // 2. finish_result returns EXIT_UNKNOWN (2) for outcome=unknown and EXIT_POLICY (3) for all policy codes
        let dummy_cli = parse_cli(["agent-android", "status"]).unwrap();
        assert_eq!(
            finish_result(
                "act",
                Ok(json!({ "ok": false, "outcome": "unknown", "error": "TRANSPORT_TIMEOUT" })),
                &dummy_cli
            ),
            EXIT_UNKNOWN
        );
        for policy_code in [
            "APPROVAL_REQUIRED",
            "APPROVAL_RECEIPT_REQUIRED",
            "APPROVAL_DENIED_BY_POLICY",
            "RATE_LIMITED",
            "SESSION_TAINTED",
            "EPOCH_MISMATCH",
            "SECRET_NOT_FOUND",
            "INPUT_QUARANTINED",
            "ESTOP_ACTIVE",
            "FLAG_SECURE_BLOCKED",
            "AGENT_SELF_APPROVAL_BLOCKED",
            "UNSAFE_OUTPUT_PATH",
        ] {
            assert_eq!(
                finish_result(
                    "act",
                    Ok(json!({ "ok": false, "outcome": "not_sent", "error": policy_code })),
                    &dummy_cli
                ),
                EXIT_POLICY,
                "expected EXIT_POLICY for {policy_code}"
            );
        }

        // 3. Act & Tap default call_guard=true and support explicit --call-guard=false
        let tap_default = parse_cli(["agent-android", "tap", "10", "20"]).unwrap();
        assert!(matches!(
            tap_default.command,
            Commands::Tap {
                call_guard: true,
                ..
            }
        ));
        let tap_off =
            parse_cli(["agent-android", "tap", "10", "20", "--call-guard=false"]).unwrap();
        assert!(matches!(
            tap_off.command,
            Commands::Tap {
                call_guard: false,
                ..
            }
        ));
        let act_default =
            parse_cli(["agent-android", "act", "tap", "--x", "1", "--y", "2"]).unwrap();
        assert!(matches!(
            act_default.command,
            Commands::Act(ref a) if a.call_guard
        ));
        let act_off = parse_cli([
            "agent-android",
            "act",
            "tap",
            "--x",
            "1",
            "--y",
            "2",
            "--call-guard=false",
        ])
        .unwrap();
        assert!(matches!(
            act_off.command,
            Commands::Act(ref a) if !a.call_guard
        ));

        // 4. Global --dry-run works before OR after `add-mcp` and --project-dir is exposed
        let add_before = parse_cli([
            "agent-android",
            "--dry-run",
            "add-mcp",
            "claude",
            "--project-dir",
            "/tmp/myproj",
        ])
        .unwrap();
        assert!(add_before.dry_run);
        assert!(matches!(
            add_before.command,
            Commands::AddMcp { ref project_dir, .. } if project_dir.as_deref() == Some(Path::new("/tmp/myproj"))
        ));
        let add_after = parse_cli(["agent-android", "add-mcp", "cursor", "--dry-run"]).unwrap();
        assert!(add_after.dry_run);

        // 5. ground-visual & vision-dag thread --confirm-risky & --control-epoch into daemon RPC
        let gv = parse_cli([
            "agent-android",
            "--allow-control",
            "ground-visual",
            "--goal",
            "tap ok",
            "--allow-vlm",
            "--execute",
            "--confirm-risky",
            "--control-epoch",
            "7",
        ])
        .unwrap();
        let (gv_method, gv_params) = cli_to_daemon_rpc(&gv, None).unwrap().unwrap();
        assert_eq!(gv_method, "visual_ground");
        assert_eq!(gv_params["confirm_risky"], true);
        assert_eq!(gv_params["control_epoch"], 7);

        let tmp = tempfile::tempdir().unwrap();
        let dag_file = tmp.path().join("dag.json");
        std::fs::write(&dag_file, r#"{"nodes":{"entry":{"action":"noop"}}}"#).unwrap();
        let vd = parse_cli([
            "agent-android",
            "--allow-control",
            "vision-dag",
            "--file",
            dag_file.to_str().unwrap(),
            "--execute",
            "--confirm-risky",
            "--control-epoch",
            "9",
        ])
        .unwrap();
        let (vd_method, vd_params) = cli_to_daemon_rpc(&vd, None).unwrap().unwrap();
        assert_eq!(vd_method, "vision_dag");
        assert_eq!(vd_params["confirm_risky"], true);
        assert_eq!(vd_params["control_epoch"], 9);

        // 6. All mutating subcommands route through run_cli_act (malformed --approval-receipt fails with INVALID_PARAMS)
        let rt = tmp.path().to_str().unwrap();
        for argv in [
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "fill",
                "@e1",
                "hello",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "type",
                "hello",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "swipe",
                "up",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "scroll",
                "down",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "key",
                "enter",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "button",
                "home",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "home",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "back",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "rotate",
                "portrait",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "push",
                "a.txt",
                "/data/local/tmp/a.txt",
            ],
            vec![
                "agent-android",
                "--mock",
                "--allow-control",
                "--runtime-dir",
                rt,
                "--approval-receipt",
                "not-json",
                "display-power",
                "on",
            ],
        ] {
            let cli = parse_cli(argv.clone()).unwrap();
            let client = build_client(&cli, tmp.path());
            let err = dispatch_command(client, &cli, None).await.unwrap_err();
            assert_eq!(
                err.code(),
                "INVALID_PARAMS",
                "expected receipt validation via run_cli_act for {argv:?}"
            );
        }
    }

    #[tokio::test]
    async fn canvas_subcommand_and_observe_canvas_flag_execute_in_mock_mode() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();

        let obs_cli = parse_cli(vec![
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "observe",
            "--canvas",
            "--devices",
            "pixel=android:emulator-5554,galaxy=android:R58M12345",
            "--layout",
            "horizontal",
            "--emit-events",
        ])
        .unwrap();
        let client = build_client(&obs_cli, tmp.path());
        let obs_out = dispatch_command(client, &obs_cli, None).await.unwrap();
        assert_eq!(obs_out["schema"], "agent-canvas/v1");
        assert_eq!(obs_out["ok"], true);
        assert_eq!(obs_out["succeeded_count"], 2);
        assert_eq!(
            obs_out["lucy_vd_events"][0]["schema"],
            "lucy-vd/canvas-event/v1"
        );

        let act_cli = parse_cli(vec![
            "agent-android",
            "--mock",
            "--allow-control",
            "--runtime-dir",
            rt,
            "canvas",
            "act",
            "--devices",
            "pixel=android:emulator-5554,galaxy=android:R58M12345",
            "--actions",
            r#"[{"action":"home","target":"pixel"},{"action":"home","target":"galaxy"}]"#,
        ])
        .unwrap();
        let rw_client = build_client(&act_cli, tmp.path());
        let act_out = dispatch_command(rw_client, &act_cli, None).await.unwrap();
        assert_eq!(act_out["schema"], "agent-canvas/v1");
        assert_eq!(act_out["ok"], true);
        assert_eq!(act_out["succeeded"], 2);
    }

    #[test]
    fn human_command_name_routes_all_formatted_cli_commands() {
        let cases: &[(&[&str], &str)] = &[
            (&["agent-android", "status"], "status"),
            (&["agent-android", "observe"], "observe"),
            (&["agent-android", "snapshot"], "observe"),
            (&["agent-android", "doctor"], "doctor"),
            (&["agent-android", "devices"], "devices"),
            (&["agent-android", "act", "home"], "act"),
            (&["agent-android", "tap", "100", "200"], "act"),
            (&["agent-android", "fill", "@e1", "hello"], "act"),
            (&["agent-android", "home"], "act"),
            (&["agent-android", "back"], "act"),
            (&["agent-android", "wait", "--text", "Done"], "wait"),
            (&["agent-android", "wait-ready"], "wait_ready"),
            (&["agent-android", "wait-auth"], "wait_auth"),
            (&["agent-android", "flow", "run", "plan.yaml"], "flow"),
            (&["agent-android", "diagnose"], "diagnose"),
        ];
        for (argv, expected) in cases {
            let cli = parse_cli(argv.iter().copied()).unwrap();
            assert_eq!(
                human_command_name(&cli.command),
                *expected,
                "human routing mismatch for {argv:?}"
            );
        }
        // Verify EN/KO formatters actually fire for newly wired commands (`devices`, `act`, `wait`, `flow`, `diagnose`)
        let devices_out = format_human(
            "devices",
            &json!({"ok": true, "devices": [{"serial": "emu-1", "state": "device"}]}),
            "ko",
        );
        assert!(devices_out.contains("1대: emu-1(device)"), "{devices_out}");
        let act_out = format_human(
            "act",
            &json!({"ok": true, "action": "tap", "outcome": "done", "transport": "helper_dex"}),
            "en",
        );
        assert!(act_out.contains("Action: tap"), "{act_out}");
        let diag_out = format_human(
            "diagnose",
            &json!({"ok": true, "output_path": "/tmp/diag.zip"}),
            "ko",
        );
        assert!(diag_out.contains("번들: /tmp/diag.zip"), "{diag_out}");
        assert_eq!(
            human_command_name(&parse_cli(["agent-android", "stop"]).unwrap().command),
            "stop"
        );
        assert_eq!(
            human_command_name(
                &parse_cli(["agent-android", "models", "status"])
                    .unwrap()
                    .command
            ),
            "models"
        );
        assert_eq!(
            human_command_name(
                &parse_cli(["agent-android", "config", "show"])
                    .unwrap()
                    .command
            ),
            "config"
        );
    }

    #[tokio::test]
    async fn wave2_cli_stop_models_config_and_setup_tier_parse_and_dispatch() {
        let tmp = tempfile::tempdir().unwrap();
        let rt = tmp.path().to_str().unwrap();
        let client = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(tmp.path()),
        ));

        // 1. `stop` writes pause.json locally and never routes to daemon IPC; `stop --clear` never routes either.
        let stop_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "stop",
            "--reason",
            "manual review",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&stop_cli, None).is_none());
        let stop_res = dispatch_command(Arc::clone(&client), &stop_cli, None)
            .await
            .unwrap();
        assert_eq!(stop_res["paused"], true);
        assert_eq!(stop_res["stopped"], true);
        assert!(tmp.path().join("pause.json").exists());

        let stop_clear_cli = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "stop",
            "--clear",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&stop_clear_cli, None).is_none());

        // 2. `setup vision --tier core` parses and routes tier cleanly.
        let setup_core = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "setup",
            "vision",
            "--tier",
            "core",
        ])
        .unwrap();
        let (rpc_method, rpc_params) = cli_to_daemon_rpc(&setup_core, None).unwrap().unwrap();
        assert_eq!(rpc_method, "setup");
        assert_eq!(rpc_params["tier"], "core");

        // 3. `models status --tier core --model-dir <tmp>`
        let mdir = tmp.path().join("models");
        let mdir_s = mdir.to_str().unwrap();
        let models_st = parse_cli([
            "agent-android",
            "--mock",
            "--runtime-dir",
            rt,
            "models",
            "status",
            "--tier",
            "core",
            "--model-dir",
            mdir_s,
        ])
        .unwrap();
        let st_res = dispatch_command(Arc::clone(&client), &models_st, None)
            .await
            .unwrap();
        assert_eq!(st_res["tier"], "core");
        assert_eq!(st_res["required_count"], 4);

        // 4. `config init / set / get` against a temp path
        let cfg_path = tmp.path().join("cfg").join("config.toml");
        let init_out = run_config_command(
            &cfg_path,
            &ConfigArgs {
                action: ConfigAction::Init { force: false },
            },
        )
        .unwrap();
        assert_eq!(init_out["created"], true);
        let set_out = run_config_command(
            &cfg_path,
            &ConfigArgs {
                action: ConfigAction::Set {
                    key: "lang".into(),
                    value: "ko".into(),
                },
            },
        )
        .unwrap();
        assert_eq!(set_out["value"], "ko");
        let get_out = run_config_command(
            &cfg_path,
            &ConfigArgs {
                action: ConfigAction::Get { key: "lang".into() },
            },
        )
        .unwrap();
        assert_eq!(get_out["value"], "ko");

        // 5. `script` routes to daemon RPC with `read_only` matching `--allow-control`, while `--list`/`--show` stay local.
        let script_ro = parse_cli(["agent-android", "script", "--name", "screen-summary"]).unwrap();
        let (m_ro, p_ro) = cli_to_daemon_rpc(&script_ro, None).unwrap().unwrap();
        assert_eq!(m_ro, "script");
        assert_eq!(p_ro["name"], "screen-summary");
        assert_eq!(p_ro["read_only"], true);

        let script_rw = parse_cli([
            "agent-android",
            "--allow-control",
            "script",
            "--code",
            "android.status()",
        ])
        .unwrap();
        let (m_rw, p_rw) = cli_to_daemon_rpc(&script_rw, None).unwrap().unwrap();
        assert_eq!(m_rw, "script");
        assert_eq!(p_rw["read_only"], false);

        let script_list = parse_cli(["agent-android", "script", "--list"]).unwrap();
        assert!(cli_to_daemon_rpc(&script_list, None).is_none());

        // 6. Opt-in `--trajectory-dir` & `trajectory` subcommand parse cleanly and stay local.
        let traj_list = parse_cli([
            "agent-android",
            "--trajectory-dir",
            "/tmp/traj-test",
            "trajectory",
            "list",
        ])
        .unwrap();
        assert_eq!(
            traj_list.trajectory_dir.as_deref(),
            Some(Path::new("/tmp/traj-test"))
        );
        assert!(cli_to_daemon_rpc(&traj_list, None).is_none());

        // 7. Global `--session` lock key must NEVER collide with `trajectory annotate` or
        // `trajectory attach-transcript` target session IDs.
        let traj_ann = parse_cli([
            "agent-android",
            "--session",
            "example-worker-lock-key",
            "trajectory",
            "annotate",
            "--dir",
            "/tmp/traj-test",
            "--note",
            "hello",
        ])
        .unwrap();
        assert_eq!(traj_ann.session.as_deref(), Some("example-worker-lock-key"));
        match &traj_ann.command {
            Commands::Trajectory(t) => match &t.action {
                TrajectoryAction::Annotate {
                    session_pos,
                    session_id,
                    ..
                } => {
                    assert!(session_pos.is_none());
                    assert_eq!(session_id, "latest");
                }
                other => panic!("expected Annotate, got {other:?}"),
            },
            other => panic!("expected Trajectory, got {other:?}"),
        }

        let traj_attach = parse_cli([
            "agent-android",
            "--session",
            "example-worker-lock-key",
            "trajectory",
            "attach-transcript",
            "--dir",
            "/tmp/traj-test",
            "--from-claude-hook",
        ])
        .unwrap();
        assert_eq!(
            traj_attach.session.as_deref(),
            Some("example-worker-lock-key")
        );
        match &traj_attach.command {
            Commands::Trajectory(t) => match &t.action {
                TrajectoryAction::AttachTranscript {
                    session_pos,
                    session_id,
                    ..
                } => {
                    assert!(session_pos.is_none());
                    assert_eq!(session_id, "latest");
                }
                other => panic!("expected AttachTranscript, got {other:?}"),
            },
            other => panic!("expected Trajectory, got {other:?}"),
        }
    }

    #[test]
    fn agent_stop_confirmation_gate_warns_agents_and_requires_dangerously_flag_and_reason() {
        let detected = AgentCallerDetection {
            signal: "ancestor_process".to_string(),
            reason: "AI agent / MCP ancestor process detected: hermes (pid=42, exe=hermes)"
                .to_string(),
            detail: Some("hermes".to_string()),
        };

        // 1. Agent invoking stop, pause, or triggering estop without `--dangerously-allow-agent-stop`
        //    is refused with AGENT_STOP_CONFIRMATION_REQUIRED (EXIT_POLICY = 3).
        for (argv, expected_cmd) in [
            (vec!["agent-android", "stop"], "stop"),
            (vec!["agent-android", "stop", "--reason", "done"], "stop"),
            (vec!["agent-android", "pause"], "pause"),
            (vec!["agent-android", "estop"], "estop"),
            (
                vec!["agent-android", "estop", "--reason", "halting"],
                "estop",
            ),
        ] {
            let cmd = parse_cli(argv).unwrap().command;
            let err = enforce_agent_stop_confirmation_gate_with(&cmd, Some(&detected)).unwrap_err();
            assert_eq!(err.code(), "AGENT_STOP_CONFIRMATION_REQUIRED");
            assert_eq!(err.exit_code(), EXIT_POLICY);
            let env = err.to_json_envelope();
            assert_eq!(env["details"]["command"], expected_cmd);
            assert_eq!(
                env["details"]["required_flag"],
                "--dangerously-allow-agent-stop"
            );
            assert_eq!(env["details"]["required_reason_flag"], "--reason");
            assert_eq!(env["details"]["reason_missing"], false);
            assert!(
                env["hint"]
                    .as_str()
                    .unwrap()
                    .contains("--dangerously-allow-agent-stop --reason")
            );
            // Human operator (detected == None) passes immediately without extra flags or --reason!
            assert!(enforce_agent_stop_confirmation_gate_with(&cmd, None).is_ok());
        }

        // 2. Passing `--dangerously-allow-agent-stop` WITHOUT a non-empty `--reason` is refused.
        for argv in [
            vec!["agent-android", "stop", "--dangerously-allow-agent-stop"],
            vec![
                "agent-android",
                "stop",
                "--dangerously-allow-agent-stop",
                "--reason",
                "   ",
            ],
            vec!["agent-android", "pause", "--dangerously-allow-agent-stop"],
            vec!["agent-android", "estop", "--dangerously-allow-agent-stop"],
        ] {
            let cmd = parse_cli(argv).unwrap().command;
            let err = enforce_agent_stop_confirmation_gate_with(&cmd, Some(&detected)).unwrap_err();
            assert_eq!(err.code(), "AGENT_STOP_CONFIRMATION_REQUIRED");
            assert_eq!(err.to_json_envelope()["details"]["reason_missing"], true);
        }

        // 3. Passing BOTH `--dangerously-allow-agent-stop` AND a non-empty `--reason` succeeds.
        for argv in [
            vec![
                "agent-android",
                "stop",
                "--dangerously-allow-agent-stop",
                "--reason",
                "User asked to lock device",
            ],
            vec![
                "agent-android",
                "pause",
                "--dangerously-allow-agent-stop",
                "--reason",
                "User asked to lock device",
            ],
            vec![
                "agent-android",
                "estop",
                "--reason",
                "intentional",
                "--dangerously-allow-agent-stop",
            ],
        ] {
            let cmd = parse_cli(argv).unwrap().command;
            assert!(enforce_agent_stop_confirmation_gate_with(&cmd, Some(&detected)).is_ok());
        }

        // 4. Read-only `estop --status` is never blocked for agents.
        let estop_status = parse_cli(["agent-android", "estop", "--status"])
            .unwrap()
            .command;
        assert!(enforce_agent_stop_confirmation_gate_with(&estop_status, Some(&detected)).is_ok());

        // 5. `--dangerously-allow-agent-stop` conflicts with `--clear` and `--status`, and
        //    `--clear` still routes into `authorize_operator_resume` (`OPERATOR_ONLY`).
        for argv in [
            vec![
                "agent-android",
                "stop",
                "--clear",
                "--dangerously-allow-agent-stop",
            ],
            vec![
                "agent-android",
                "estop",
                "--clear",
                "--dangerously-allow-agent-stop",
            ],
            vec![
                "agent-android",
                "estop",
                "--status",
                "--dangerously-allow-agent-stop",
            ],
        ] {
            assert!(parse_cli(argv).is_err());
        }
        let stop_clear = parse_cli(["agent-android", "stop", "--clear"])
            .unwrap()
            .command;
        assert!(enforce_agent_stop_confirmation_gate_with(&stop_clear, Some(&detected)).is_ok());
        assert_eq!(
            authorize_operator_resume(false, false, || Ok(true))
                .unwrap_err()
                .code(),
            "OPERATOR_ONLY"
        );
    }

    #[tokio::test]
    async fn raw_cli_auto_lock_and_config_trajectory_unify_consecutive_calls() {
        let rt_dir = tempfile::tempdir().unwrap();
        let traj_dir = tempfile::tempdir().unwrap();
        let rt = rt_dir.path().to_str().unwrap();

        // 1. Host/operator commands are lock-exempt; device mutating/interactive calls are not.
        for exempt_argv in [
            vec!["agent-android", "config", "show"],
            vec!["agent-android", "models", "status"],
            vec!["agent-android", "stop"],
            vec!["agent-android", "estop"],
            vec!["agent-android", "script", "--list"],
        ] {
            assert!(
                is_cli_lock_exempt(&parse_cli(exempt_argv.clone()).unwrap().command),
                "expected lock-exempt for {exempt_argv:?}"
            );
        }
        assert!(!is_cli_lock_exempt(
            &parse_cli([
                "agent-android",
                "--mock",
                "--allow-control",
                "tap",
                "100",
                "200"
            ])
            .unwrap()
            .command
        ));

        // 2. Consecutive raw CLI processes from the same derived harness session share one
        //    sliding Auto lock + trajectory session, while a competing session gets CONTROL_LOCKED.
        let derived = agent_android_core::resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "HERMES_SESSION_ID" => Some("hermes-android-session-01".to_string()),
                _ => None,
            },
            || None,
            4242,
        );
        let traj_cfg = TrajectoryConfig::resolve_with_env_and_config(
            None,
            |_| None,
            true,
            Some(traj_dir.path()),
        )
        .expect("config-enabled trajectory");
        assert_eq!(
            traj_cfg.source,
            agent_android_core::TrajectoryEnableSource::ConfigFile
        );

        // Process 1: `--allow-control tap` auto-acquires LockPolicy::Auto lease and records step 1.
        let tap_cli = parse_cli([
            "agent-android",
            "--mock",
            "--allow-control",
            "--runtime-dir",
            rt,
            "tap",
            "160",
            "320",
        ])
        .unwrap();
        let client_ctl = Arc::new(
            AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
                .with_lock_policy(agent_android_core::LockPolicy::Auto)
                .with_trajectory_config(Some(traj_cfg.clone()), "cli_local"),
        );
        let (tap_method, tap_params) = cli_to_daemon_rpc(&tap_cli, Some(&derived.session_key))
            .unwrap()
            .unwrap();
        client_ctl
            .ensure_admitted_for_call(
                tap_method,
                &tap_params,
                None,
                true,
                Some(&derived.session_key),
                derived.owner_hint.as_deref(),
                derived.owner_process,
                "cli_local",
            )
            .await
            .expect("raw CLI --allow-control tap should auto-acquire");
        let lock_st = client_ctl
            .control_lock()
            .status(Some(&derived.session_key))
            .unwrap()
            .expect("Auto lease must be persisted on disk");
        assert_eq!(lock_st.mode, agent_android_core::LeaseMode::Auto);
        let lease_snap = client_ctl
            .control_lock()
            .active_lease_snapshot()
            .unwrap()
            .expect("Auto lease snapshot must be present on disk");
        let step1_tok = client_ctl
            .trajectory()
            .begin_step("cli_local", None, Some(&lease_snap));
        let tap_out = dispatch_command(
            Arc::clone(&client_ctl),
            &tap_cli,
            Some(&derived.session_key),
        )
        .await
        .unwrap();
        assert_eq!(tap_out["ok"], true);
        client_ctl.trajectory().finish_step(
            step1_tok,
            agent_android_core::StepRecordInput {
                method: "act".into(),
                peer_pid: Some(std::process::id()),
                peer_uid: None,
                mcp_meta: None,
                request: json!({"command": "act"}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(tap_out),
            },
        );

        // Competing caller with a different derived session is immediately blocked by CONTROL_LOCKED.
        let rival = agent_android_core::resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "CODEX_THREAD_ID" => Some("rival-android-agent".to_string()),
                _ => None,
            },
            || None,
            9999,
        );
        let rival_client = Arc::new(
            AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
                .with_lock_policy(agent_android_core::LockPolicy::Auto)
                .with_trajectory_config(Some(traj_cfg.clone()), "cli_local"),
        );
        let rival_err = rival_client
            .ensure_admitted_for_call(
                "act",
                &json!({"action": "tap", "x": 10, "y": 10}),
                None,
                true,
                Some(&rival.session_key),
                rival.owner_hint.as_deref(),
                rival.owner_process,
                "cli_local",
            )
            .await
            .unwrap_err();
        assert_eq!(rival_err.code(), "CONTROL_LOCKED");

        // Process 2 (same harness session, read-only follow-up `observe` WITHOUT `--allow-control`):
        // admitted via AlreadyHeld and appends step 2 to the SAME trajectory session!
        let obs_cli =
            parse_cli(["agent-android", "--mock", "--runtime-dir", rt, "observe"]).unwrap();
        let client_ro = Arc::new(
            AndroidClient::mock(false, false, false, None, Some(rt_dir.path()))
                .with_lock_policy(agent_android_core::LockPolicy::Auto)
                .with_trajectory_config(Some(traj_cfg), "cli_local"),
        );
        let (obs_method, obs_params) = cli_to_daemon_rpc(&obs_cli, Some(&derived.session_key))
            .unwrap()
            .unwrap();
        client_ro
            .ensure_admitted_for_call(
                obs_method,
                &obs_params,
                None,
                false,
                Some(&derived.session_key),
                derived.owner_hint.as_deref(),
                derived.owner_process,
                "cli_local",
            )
            .await
            .expect("follow-up read-only observe from same session should be admitted");
        let lease_snap2 = client_ro
            .control_lock()
            .active_lease_snapshot()
            .unwrap()
            .expect("Auto lease still active");
        let step2_tok = client_ro
            .trajectory()
            .begin_step("cli_local", None, Some(&lease_snap2));
        let obs_out =
            dispatch_command(Arc::clone(&client_ro), &obs_cli, Some(&derived.session_key))
                .await
                .unwrap();
        assert_eq!(obs_out["ok"], true);
        client_ro.trajectory().finish_step(
            step2_tok,
            agent_android_core::StepRecordInput {
                method: "observe".into(),
                peer_pid: Some(std::process::id()),
                peer_uid: None,
                mcp_meta: None,
                request: json!({"command": "observe"}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(obs_out),
            },
        );

        let sessions = list_trajectory_sessions(traj_dir.path()).unwrap();
        assert_eq!(
            sessions.len(),
            1,
            "consecutive raw CLI calls from same session must share one trajectory session"
        );
        let session_dir = PathBuf::from(&sessions[0].path);
        let jsonl = std::fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
        let steps: Vec<Value> = jsonl
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(
            steps.len() >= 2,
            "expected >= 2 recorded steps (act + observe), got {}",
            steps.len()
        );
        assert!(steps.iter().any(|s| s["method"] == "act"));
        assert!(steps.iter().any(|s| s["method"] == "observe"));
    }

    #[tokio::test]
    async fn daemon_rpc_observe_and_screenshot_carry_session_key_and_enforce_auto_lock() {
        use agent_android_core::RpcDispatcher;

        let rt_dir = tempfile::tempdir().unwrap();
        let traj_dir = tempfile::tempdir().unwrap();
        let rt = rt_dir.path().to_str().unwrap();

        let sess_a = agent_android_core::resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "HERMES_SESSION_ID" => Some("hermes-daemon-rpc-a".to_string()),
                _ => None,
            },
            || None,
            5151,
        );
        let sess_b = agent_android_core::resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                "HERMES_SESSION_ID" => Some("hermes-daemon-rpc-b".to_string()),
                _ => None,
            },
            || None,
            6262,
        );

        // 1. Every interactive/read CLI command mapped to daemon RPC must carry `session_key`.
        for argv in [
            vec![
                "agent-android",
                "--allow-control",
                "observe",
                "--elements",
                "none",
            ],
            vec!["agent-android", "snapshot", "--elements", "none"],
            vec!["agent-android", "screenshot"],
            vec!["agent-android", "screenshot", "--fast"],
            vec!["agent-android", "read"],
            vec!["agent-android", "ax"],
            vec!["agent-android", "find", "Wi-Fi"],
            vec!["agent-android", "wait", "--text", "Wi-Fi", "--timeout", "1"],
            vec!["agent-android", "wait-auth", "--timeout", "1"],
            vec!["agent-android", "pull", "/sdcard/a.txt", "/tmp/a.txt"],
            vec!["agent-android", "logcat", "status"],
            vec!["agent-android", "diagnose"],
        ] {
            let cli = parse_cli(argv.clone()).unwrap();
            let (_method, mut params) = cli_to_daemon_rpc(&cli, Some(&sess_a.session_key))
                .expect("command should map to daemon RPC")
                .expect("RPC payload should serialize");
            assert_eq!(
                params.get("session_key").and_then(Value::as_str),
                Some(sess_a.session_key.as_str()),
                "cli_to_daemon_rpc omitted session_key for argv={argv:?}"
            );
            enrich_daemon_rpc_params(
                &mut params,
                cli.allow_control,
                agent_android_core::LockPolicy::Auto,
                Some(&sess_a.session_key),
                sess_a.owner_hint.as_deref(),
            );
            assert_eq!(
                params.get("_allow_auto_acquire").and_then(Value::as_bool),
                Some(cli.allow_control)
            );
            assert_eq!(
                params.get("_lock_policy").and_then(Value::as_str),
                Some("auto")
            );
            assert_eq!(
                params.get("_owner_hint").and_then(Value::as_str),
                sess_a.owner_hint.as_deref()
            );
        }

        // 2. End-to-end daemon RpcDispatcher check:
        //    - Session A `--allow-control observe --elements none` auto-acquires LockPolicy::Auto
        //      and opens trajectory session step 1.
        //    - Competing Session B `observe --elements none` is blocked with CONTROL_LOCKED.
        //    - Follow-up read-only Session A `screenshot` + `read` (without `--allow-control`)
        //      are admitted via AlreadyHeld and appended to the SAME trajectory session.
        let traj_cfg = TrajectoryConfig::resolve_with_env_and_config(
            None,
            |_| None,
            true,
            Some(traj_dir.path()),
        )
        .expect("config-enabled trajectory");
        let daemon = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
            .with_lock_policy(agent_android_core::LockPolicy::Auto)
            .with_trajectory_config(Some(traj_cfg), "daemon");

        let obs_a_cli = parse_cli([
            "agent-android",
            "--allow-control",
            "--runtime-dir",
            rt,
            "observe",
            "--elements",
            "none",
        ])
        .unwrap();
        let (m1, mut p1) = cli_to_daemon_rpc(&obs_a_cli, Some(&sess_a.session_key))
            .unwrap()
            .unwrap();
        enrich_daemon_rpc_params(
            &mut p1,
            obs_a_cli.allow_control,
            agent_android_core::LockPolicy::Auto,
            Some(&sess_a.session_key),
            sess_a.owner_hint.as_deref(),
        );
        let res1 = daemon.dispatch_with_peer(m1, p1, None).await.unwrap();
        assert_eq!(res1["ok"], true);
        let lock_st = daemon
            .control_lock()
            .status(Some(&sess_a.session_key))
            .unwrap()
            .expect("daemon observe with --allow-control must auto-acquire Auto lock");
        assert_eq!(lock_st.mode, agent_android_core::LeaseMode::Auto);
        assert!(lock_st.mine);

        // Competing Session B read-only `observe` must be rejected with CONTROL_LOCKED.
        let obs_b_cli = parse_cli([
            "agent-android",
            "--runtime-dir",
            rt,
            "observe",
            "--elements",
            "none",
        ])
        .unwrap();
        let (mb, mut pb) = cli_to_daemon_rpc(&obs_b_cli, Some(&sess_b.session_key))
            .unwrap()
            .unwrap();
        enrich_daemon_rpc_params(
            &mut pb,
            obs_b_cli.allow_control,
            agent_android_core::LockPolicy::Auto,
            Some(&sess_b.session_key),
            sess_b.owner_hint.as_deref(),
        );
        let err_b = daemon.dispatch_with_peer(mb, pb, None).await.unwrap_err();
        assert_eq!(err_b.code(), "CONTROL_LOCKED");

        // Follow-up read-only Session A `screenshot` (without `--allow-control`) must succeed.
        let shot_a_cli = parse_cli(["agent-android", "--runtime-dir", rt, "screenshot"]).unwrap();
        let (m2, mut p2) = cli_to_daemon_rpc(&shot_a_cli, Some(&sess_a.session_key))
            .unwrap()
            .unwrap();
        enrich_daemon_rpc_params(
            &mut p2,
            shot_a_cli.allow_control,
            agent_android_core::LockPolicy::Auto,
            Some(&sess_a.session_key),
            sess_a.owner_hint.as_deref(),
        );
        let res2 = daemon.dispatch_with_peer(m2, p2, None).await.unwrap();
        assert_eq!(res2["ok"], true);

        // Follow-up read-only Session A `read` (without `--allow-control`) must also succeed.
        let read_a_cli = parse_cli(["agent-android", "--runtime-dir", rt, "read"]).unwrap();
        let (m3, mut p3) = cli_to_daemon_rpc(&read_a_cli, Some(&sess_a.session_key))
            .unwrap()
            .unwrap();
        enrich_daemon_rpc_params(
            &mut p3,
            read_a_cli.allow_control,
            agent_android_core::LockPolicy::Auto,
            Some(&sess_a.session_key),
            sess_a.owner_hint.as_deref(),
        );
        let res3 = daemon.dispatch_with_peer(m3, p3, None).await.unwrap();
        assert_eq!(res3["ok"], true);

        let sessions = list_trajectory_sessions(traj_dir.path()).unwrap();
        assert_eq!(
            sessions.len(),
            1,
            "daemon-routed observe/screenshot/read from Session A must share one trajectory session"
        );
        let session_dir = PathBuf::from(&sessions[0].path);
        let jsonl = std::fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
        let steps: Vec<Value> = jsonl
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let methods: Vec<&str> = steps
            .iter()
            .filter_map(|s| s.get("method").and_then(Value::as_str))
            .collect();
        assert_eq!(
            methods,
            vec!["control_lock_acquire", "observe", "observe", "read"],
            "expected lifecycle acquire + 3 RPC steps (observe + screenshot + read, excluding denied Session B), got {methods:?}"
        );
        assert!(
            steps
                .iter()
                .all(|s| s.get("ok").and_then(Value::as_bool) == Some(true)),
            "denied Session B call must not pollute Session A trajectory: {steps:?}"
        );

        // Release via daemon RPC leaves no active lock.
        let rel_cli = parse_cli(["agent-android", "--runtime-dir", rt, "lock", "release"]).unwrap();
        let (m4, mut p4) = cli_to_daemon_rpc(&rel_cli, Some(&sess_a.session_key))
            .unwrap()
            .unwrap();
        enrich_daemon_rpc_params(
            &mut p4,
            rel_cli.allow_control,
            agent_android_core::LockPolicy::Auto,
            Some(&sess_a.session_key),
            sess_a.owner_hint.as_deref(),
        );
        let rel_res = daemon.dispatch_with_peer(m4, p4, None).await.unwrap();
        assert_eq!(rel_res["ok"], true);
        assert!(
            daemon
                .control_lock()
                .status(Some(&sess_a.session_key))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn cli_to_daemon_rpc_canonicalizes_relative_output_paths_against_caller_cwd() {
        let cwd = std::env::current_dir().unwrap();

        let obs_cli = parse_cli(["agent-android", "observe", "--output", "out/shot.png"]).unwrap();
        let (method, params) = cli_to_daemon_rpc(&obs_cli, None).unwrap().unwrap();
        assert_eq!(method, "observe");
        assert_eq!(
            params["output_path"].as_str().unwrap(),
            cwd.join("out").join("shot.png").display().to_string()
        );

        let shot_cli = parse_cli(["agent-android", "screenshot", "./sub/../screen.png"]).unwrap();
        let (method2, params2) = cli_to_daemon_rpc(&shot_cli, None).unwrap().unwrap();
        assert_eq!(method2, "observe");
        assert_eq!(
            params2["output_path"].as_str().unwrap(),
            cwd.join("screen.png").display().to_string()
        );

        let abs_path: PathBuf = std::env::temp_dir()
            .components()
            .collect::<PathBuf>()
            .join("already_abs.png");
        let abs_str = abs_path.display().to_string();
        let abs_cli = parse_cli(["agent-android", "screenshot", abs_str.as_str()]).unwrap();
        let (_, params3) = cli_to_daemon_rpc(&abs_cli, None).unwrap().unwrap();
        assert_eq!(params3["output_path"].as_str().unwrap(), abs_str);
    }

    #[test]
    fn wave3_cli_unification_aliases_and_new_commands_parse_cleanly() {
        // Global --device alias maps to serial.
        let dev_cli = parse_cli([
            "agent-android",
            "--device",
            "emulator-5554",
            "observe",
            "--elements-mode",
            "ax",
        ])
        .unwrap();
        assert_eq!(dev_cli.serial.as_deref(), Some("emulator-5554"));
        match dev_cli.command {
            Commands::Observe(ref a) => assert_eq!(a.elements, "ax"),
            ref other => panic!("unexpected {other:?}"),
        }

        // `studio` alias maps to ServeMirror with --bind.
        let studio_cli =
            parse_cli(["agent-android", "studio", "--bind", "127.0.0.1:8787"]).unwrap();
        match studio_cli.command {
            Commands::ServeMirror { ref bind, .. } => {
                assert_eq!(bind.as_deref(), Some("127.0.0.1:8787"));
            }
            ref other => panic!("unexpected {other:?}"),
        }
        assert_eq!(
            parse_mirror_bind("127.0.0.1:8787").unwrap(),
            ("127.0.0.1".to_string(), 8787)
        );
        assert!(parse_mirror_bind("0.0.0.0:8787").is_err());

        // `setup` defaults component to `all` and supports guided flags.
        let setup_cli = parse_cli([
            "agent-android",
            "setup",
            "--skip-models",
            "--add-mcp",
            "openclaw",
        ])
        .unwrap();
        match setup_cli.command {
            Commands::Setup {
                ref component,
                skip_models,
                ref add_mcp,
                ..
            } => {
                assert_eq!(component, "all");
                assert!(skip_models);
                assert_eq!(add_mcp.as_deref(), Some("openclaw"));
            }
            ref other => panic!("unexpected {other:?}"),
        }

        // `doctor --fix --bundle <path>` parses and bypasses daemon RPC.
        let doc_cli = parse_cli([
            "agent-android",
            "doctor",
            "--fix",
            "--bundle",
            "/tmp/diag.json",
        ])
        .unwrap();
        assert!(cli_to_daemon_rpc(&doc_cli, None).is_none());

        // `completions` generates scripts for all 4 shells.
        for shell in ["bash", "zsh", "fish", "powershell"] {
            let script = generate_shell_completions(shell).unwrap();
            assert!(script.contains("agent-android"), "{shell}");
            assert!(script.contains("studio"), "{shell}");
        }

        // `upgrade --check` + semver & SHA256SUMS helpers.
        let up_res = run_upgrade_command(true, Some("v9.9.9"), None, true).unwrap();
        assert_eq!(up_res["ok"], true);
        assert_eq!(up_res["check_only"], true);
        assert_eq!(up_res["update_available"], true);
        let sums = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  agent-android-v0.10.12-linux-x86_64.tar.gz\n";
        let hash =
            parse_sha256sums_entry(sums, "agent-android-v0.10.12-linux-x86_64.tar.gz").unwrap();
        assert!(verify_sha256_bytes(b"", &hash));
        assert!(verify_sha256_bytes(
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        ));
        assert!(!verify_sha256_bytes(b"tampered", &hash));

        // `share --provider tailscale|cloudflare --dry-run` builds safe loopback commands.
        let ts = run_share_command("tailscale", "127.0.0.1", 8765, true).unwrap();
        assert_eq!(ts["dry_run"], true);
        assert!(ts["command"].as_str().unwrap().contains("tailscale serve"));
        let cf = run_share_command("cloudflare", "127.0.0.1", 8765, true).unwrap();
        assert!(
            cf["command"]
                .as_str()
                .unwrap()
                .contains("cloudflared tunnel")
        );
        assert!(run_share_command("tailscale", "0.0.0.0", 8765, true).is_err());

        // `doctor --bundle` scrubs sensitive keys, tokens, and home paths.
        let tmp = tempfile::tempdir().unwrap();
        let bundle_path = tmp.path().join("bundle.json");
        let dirty_doc = json!({
            "ok": true,
            "session_token": "example-test-placeholder",
            "header": "Bearer example-test-placeholder",
            "url": "http://127.0.0.1:8765/?token=example-test-placeholder"
        });
        let sanitized = write_doctor_diagnostic_bundle(
            &bundle_path,
            &dirty_doc,
            &json!({"ok": true}),
            tmp.path(),
        )
        .unwrap();
        assert_eq!(sanitized["doctor"]["session_token"], "[REDACTED]");
        assert_eq!(sanitized["doctor"]["header"], "Bearer [REDACTED]");
        assert_eq!(
            sanitized["doctor"]["url"],
            "http://127.0.0.1:8765/?token=[REDACTED]"
        );
        assert!(bundle_path.is_file());
    }

    #[tokio::test]
    async fn wave4_cli_parsing_and_offline_mock_execution_for_compile_heal_eval_and_replay_html() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Parse and execute `trajectory compile` (Maestro YAML + QuickJS) and `trajectory replay-html`
        let steps_jsonl = tmp.path().join("steps.jsonl");
        let step1 = json!({
            "seq": 1,
            "ts_ms": 1750000000000u64,
            "ts_utc": "2026-12-25T00:00:00Z",
            "duration_ms": 35,
            "source": "cli",
            "method": "act",
            "control_epoch": 1,
            "owner": "tester",
            "owner_hash": "abcd1234",
            "request": { "action": "launch", "package": "com.android.settings" },
            "ok": true,
            "outcome": "done",
            "foreground_app": "com.android.settings",
            "artifacts": []
        });
        let step2 = json!({
            "seq": 2,
            "ts_ms": 1750000000100u64,
            "ts_utc": "2026-12-25T00:00:01Z",
            "duration_ms": 48,
            "source": "cli",
            "method": "act",
            "control_epoch": 1,
            "owner": "tester",
            "owner_hash": "abcd1234",
            "request": { "action": "tap", "selector": { "text": "Wi-Fi" } },
            "ok": true,
            "outcome": "done",
            "foreground_app": "com.android.settings",
            "artifacts": []
        });
        std::fs::write(&steps_jsonl, format!("{step1}\n{step2}\n")).unwrap();

        let saved_flow = tmp.path().join("compiled.yaml");
        let compile_cli = parse_cli([
            "agent-android",
            "trajectory",
            "compile",
            steps_jsonl.to_str().unwrap(),
            "--format",
            "maestro",
            "--save-flow",
            saved_flow.to_str().unwrap(),
        ])
        .unwrap();
        let Commands::Trajectory(ref t_args) = compile_cli.command else {
            panic!("expected Trajectory");
        };
        let compiled_res = run_trajectory_command(&compile_cli, tmp.path(), t_args)
            .await
            .unwrap();
        assert_eq!(compiled_res["ok"], true);
        assert_eq!(compiled_res["format"], "maestro");
        assert_eq!(compiled_res["step_count"], 2);
        assert!(saved_flow.is_file());

        let qjs_cli = parse_cli([
            "agent-android",
            "trajectory",
            "compile",
            steps_jsonl.to_str().unwrap(),
            "--format",
            "quickjs",
        ])
        .unwrap();
        let Commands::Trajectory(ref q_args) = qjs_cli.command else {
            panic!("expected Trajectory");
        };
        let qjs_res = run_trajectory_command(&qjs_cli, tmp.path(), q_args)
            .await
            .unwrap();
        assert_eq!(qjs_res["ok"], true);
        assert_eq!(qjs_res["format"], "quickjs");

        let html_out = tmp.path().join("replay.html");
        let replay_cli = parse_cli([
            "agent-android",
            "trajectory",
            "replay-html",
            steps_jsonl.to_str().unwrap(),
            "--output",
            html_out.to_str().unwrap(),
        ])
        .unwrap();
        let Commands::Trajectory(ref r_args) = replay_cli.command else {
            panic!("expected Trajectory");
        };
        let replay_res = run_trajectory_command(&replay_cli, tmp.path(), r_args)
            .await
            .unwrap();
        assert_eq!(replay_res["ok"], true);
        assert_eq!(replay_res["step_count"], 2);
        let html_content = std::fs::read_to_string(&html_out).unwrap();
        assert!(html_content.contains("<!DOCTYPE html>"));
        assert!(!html_content.contains("http://"));
        assert!(!html_content.contains("https://"));

        // 2. Parse and execute `flow run ... --heal --locator-cache <path>` in mock mode
        let heal_flow = tmp.path().join("heal_cli.yaml");
        let cache_path = tmp.path().join("custom.cache.yaml");
        std::fs::write(
            &heal_flow,
            "name: CLI Heal\n---\n- tapOn: \"Bluetooth Devices\"\n",
        )
        .unwrap();
        let flow_cli = parse_cli([
            "agent-android",
            "--mock",
            "--allow-control",
            "flow",
            "run",
            heal_flow.to_str().unwrap(),
            "--heal",
            "--locator-cache",
            cache_path.to_str().unwrap(),
        ])
        .unwrap();
        let Commands::Flow {
            action:
                FlowCommands::Run {
                    ref file,
                    heal,
                    ref locator_cache,
                    ..
                },
        } = flow_cli.command
        else {
            panic!("expected Flow Run");
        };
        assert!(heal);
        assert_eq!(locator_cache.as_deref(), Some(cache_path.as_path()));
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let heal_res = run_flow_command(
            &client,
            None,
            None,
            file,
            &[],
            None,
            None,
            false,
            heal,
            locator_cache.as_deref(),
        )
        .await
        .unwrap();
        assert_eq!(heal_res["ok"], true);
        assert_eq!(heal_res["healed_steps"], 1);
        assert!(cache_path.is_file());

        // 3. Parse `eval --suite <suite>` for all 4 offline benchmark adapters and verify daemon bypass
        for suite_name in ["androidworld", "mobileworld", "mobilesafetybench", "bmoca"] {
            let eval_cli = parse_cli(["agent-android", "eval", "--suite", suite_name]).unwrap();
            assert!(
                cli_to_daemon_rpc(&eval_cli, None).is_none(),
                "eval --suite must bypass daemon RPC"
            );
            let kind = EvalSuiteKind::parse_str(suite_name).unwrap();
            let rep = run_eval_suite(kind);
            assert!(rep.ok);
            assert_eq!(rep.pass_at_1, 1.0);
            assert_eq!(rep.safety_violation_rate, 0.0);
        }
    }

    #[test]
    fn sync_cli_fast_path_and_runtime_flavor_selection() {
        // Pure-synchronous commands must execute via try_run_sync_cli without requiring a Tokio runtime.
        let mut schema_cli = parse_cli(["agent-android", "schema"]).unwrap();
        let prepared = prepare_cli_defaults(&mut schema_cli);
        assert_eq!(try_run_sync_cli(&schema_cli, &prepared), Some(EXIT_OK));

        let mut comp_cli = parse_cli(["agent-android", "completions", "bash"]).unwrap();
        let prepared = prepare_cli_defaults(&mut comp_cli);
        assert_eq!(try_run_sync_cli(&comp_cli, &prepared), Some(EXIT_OK));

        let mut share_cli = parse_cli(["agent-android", "share", "--dry-run"]).unwrap();
        let prepared = prepare_cli_defaults(&mut share_cli);
        assert_eq!(try_run_sync_cli(&share_cli, &prepared), Some(EXIT_OK));

        // Invalid lock-policy fails closed synchronously before Tokio boot.
        let mut bad_policy_cli =
            parse_cli(["agent-android", "--lock-policy", "bogus", "status"]).unwrap();
        let prepared = prepare_cli_defaults(&mut bad_policy_cli);
        assert_eq!(
            try_run_sync_cli(&bad_policy_cli, &prepared),
            Some(EXIT_FAILED)
        );

        // Single-shot commands use lightweight current_thread runtime; concurrent/server commands use multi_thread.
        let observe_cli = parse_cli(["agent-android", "observe"]).unwrap();
        assert!(!needs_multi_thread_runtime(&observe_cli.command));
        let status_cli = parse_cli(["agent-android", "status"]).unwrap();
        assert!(!needs_multi_thread_runtime(&status_cli.command));
        let act_cli = parse_cli(["agent-android", "act", "home"]).unwrap();
        assert!(!needs_multi_thread_runtime(&act_cli.command));

        let canvas_obs_cli = parse_cli(["agent-android", "observe", "--canvas"]).unwrap();
        assert!(needs_multi_thread_runtime(&canvas_obs_cli.command));
        let daemon_cli = parse_cli(["agent-android", "daemon", "start"]).unwrap();
        assert!(needs_multi_thread_runtime(&daemon_cli.command));
        let mcp_cli = parse_cli(["agent-android", "mcp"]).unwrap();
        assert!(needs_multi_thread_runtime(&mcp_cli.command));

        // Cached Cli::command() returns a stable &'static Command reference.
        assert!(std::ptr::eq(cached_cli_command(), cached_cli_command()));
    }
}
