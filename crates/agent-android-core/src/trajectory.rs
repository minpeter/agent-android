//! Strictly opt-in, fail-closed agent trajectory & diagnostic collection ("ultimate mode").
//!
//! # Safety & Privacy Contract
//! - **Disabled by default**: Zero filesystem writes, zero directory creation, and near-zero
//!   runtime overhead unless explicitly enabled via CLI `--trajectory-dir <DIR>` OR **both**
//!   `AGENT_ANDROID_TRAJECTORY_CAPTURE=1` (strict `"1"` or `"true"`) **and**
//!   `AGENT_ANDROID_TRAJECTORY_DIR=<DIR>`.
//! - **Lock-scoped**: Recording begins only when an agent acquires `control_lock` and ends cleanly
//!   when the lock is released, preempted, halted (`estop`/`paused_by_human`), expired, or the
//!   session-owning process shuts down.
//! - **Fail-open on disk I/O**: Trajectory write failures are logged via `tracing::warn!` and
//!   never fail, interrupt, or taint device actions.
//! - **Redacted & private**: All request/response JSON is scrubbed of secrets/credentials/typed
//!   text/raw `session_key` using deterministic zero-ONNX redaction, giant base64 blobs and data
//!   URIs are stripped before regex scanning (full post-redaction images live in `artifacts/`),
//!   `FLAG_SECURE` is never bypassed, and all directories/files use `0700`/`0600` permissions
//!   with symlink & path-traversal refusal.
//! - **Zero-overhead agent thought/prompt preservation**: Never adds required reasoning fields to
//!   MCP tool schemas. Instead passively captures MCP `_meta` (0 LLM tokens) and supports explicit
//!   opt-in host transcript attachment (`attach_agent_transcript`) for Claude Code, Codex CLI,
//!   Antigravity, or generic JSONL logs.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::privacy::{RedactionMode, redact_secret_tokens_only_fast, redact_text};

pub const TRAJECTORY_SCHEMA_VERSION: &str = "agent-trajectory/v1";
pub const STITCHED_SCHEMA_VERSION: &str = "agent-trajectory-stitched/v1";
pub const TRAJECTORY_CAPTURE_ENV: &str = "AGENT_ANDROID_TRAJECTORY_CAPTURE";
pub const TRAJECTORY_DIR_ENV: &str = "AGENT_ANDROID_TRAJECTORY_DIR";
pub const TRAJECTORY_TRACE_ID_ENV: &str = "AGENT_ANDROID_TRAJECTORY_TRACE_ID";
pub const TRAJECTORY_DUAL_CAPTURE_ENV: &str = "AGENT_ANDROID_TRAJECTORY_DUAL_CAPTURE";
pub const TRAJECTORY_MAX_TOTAL_BYTES_ENV: &str = "AGENT_ANDROID_TRAJECTORY_MAX_TOTAL_BYTES";
pub const TRAJECTORY_MAX_SESSIONS_ENV: &str = "AGENT_ANDROID_TRAJECTORY_MAX_SESSIONS";
pub const DEFAULT_TRAJECTORY_MAX_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_TRAJECTORY_MAX_SESSIONS: usize = 50;

/// Resolve cross-session trajectory retention caps `(max_total_bytes, max_sessions)` from env
/// (`AGENT_ANDROID_TRAJECTORY_MAX_TOTAL_BYTES`, `AGENT_ANDROID_TRAJECTORY_MAX_SESSIONS`),
/// falling back to 2 GiB / 50 sessions.
pub fn trajectory_retention_limits() -> (u64, usize) {
    let max_bytes = std::env::var(TRAJECTORY_MAX_TOTAL_BYTES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_TRAJECTORY_MAX_TOTAL_BYTES);
    let max_sessions = std::env::var(TRAJECTORY_MAX_SESSIONS_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_TRAJECTORY_MAX_SESSIONS);
    (max_bytes, max_sessions)
}

/// Summary of cross-session trajectory garbage collection.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TrajectoryGcReport {
    pub removed_sessions: Vec<String>,
    pub freed_bytes: u64,
    pub remaining_sessions: usize,
    pub remaining_bytes: u64,
}

/// Strictly opt-in (`"1"` or `"true"`, default `false`) background dual-capture toggle.
/// When enabled alongside trajectory capture, AX-only `observe()` frames also run AetherUI
/// ONNX in a detached non-blocking task and write a `0600` sidecar JSON in `artifacts/`.
pub fn trajectory_dual_capture_enabled() -> bool {
    std::env::var(TRAJECTORY_DUAL_CAPTURE_ENV)
        .ok()
        .is_some_and(|v| is_strict_true(&v))
}
pub const MCP_META_PARAM_KEY: &str = "_mcp_meta";
const ACTIVE_SESSIONS_DIR: &str = ".active_sessions";
const MAX_COPIED_MEDIA_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SESSION_ARTIFACT_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SESSION_ARTIFACT_COUNT: u64 = 2000;
const MAX_TRANSCRIPT_BYTES: u64 = 128 * 1024 * 1024;
const MAX_INLINE_BASE64_LEN: usize = 4096;
const TRANSCRIPT_WINDOW_SLACK_MS: u64 = 60_000;

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrajectoryCallContext {
    pub in_outer_step: bool,
    pub source: &'static str,
    pub parent_seq: Option<u64>,
    pub step_id: Option<u64>,
    pub suppress_unchanged_screenshots: bool,
}

impl Default for TrajectoryCallContext {
    fn default() -> Self {
        Self {
            in_outer_step: false,
            source: "direct",
            parent_seq: None,
            step_id: None,
            suppress_unchanged_screenshots: false,
        }
    }
}

/// Optional metadata for the enclosing RPC/MCP/CLI step so lifecycle transitions (such as
/// `control_lock` acquire/release) can preserve peer identity, `_meta`, opened session ownership,
/// and request timing.
#[derive(Debug)]
pub struct TrajectoryCallMeta {
    pub method: String,
    pub source: &'static str,
    pub peer_pid: Option<u32>,
    pub peer_uid: Option<u32>,
    pub mcp_meta: Option<Value>,
    pub request: Value,
    pub started_at: Instant,
    opened_session_id: Mutex<Option<String>>,
}

impl TrajectoryCallMeta {
    pub fn new(
        method: String,
        source: &'static str,
        peer_pid: Option<u32>,
        peer_uid: Option<u32>,
        mcp_meta: Option<Value>,
        request: Value,
        started_at: Instant,
    ) -> Self {
        Self {
            method,
            source,
            peer_pid,
            peer_uid,
            mcp_meta,
            request,
            started_at,
            opened_session_id: Mutex::new(None),
        }
    }

    pub fn set_opened_session_id(&self, session_id: String) {
        *self
            .opened_session_id
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(session_id);
    }

    pub fn opened_session_id(&self) -> Option<String> {
        self.opened_session_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

tokio::task_local! {
    pub static TRAJECTORY_CALL_CONTEXT: TrajectoryCallContext;
    pub static TRAJECTORY_CALL_META: Arc<TrajectoryCallMeta>;
}

pub fn current_call_context() -> TrajectoryCallContext {
    TRAJECTORY_CALL_CONTEXT
        .try_with(|ctx| *ctx)
        .unwrap_or_default()
}

pub fn current_call_meta() -> Option<Arc<TrajectoryCallMeta>> {
    TRAJECTORY_CALL_META.try_with(Arc::clone).ok()
}

/// How trajectory capture was explicitly enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryEnableSource {
    CliFlag,
    EnvVars,
    ConfigFile,
}

/// Resolved opt-in configuration for trajectory collection.
/// Returns `true` when `device_id` refers to a synthetic mock device (e.g. `mock`,
/// `MOCK-ANDROID-0001`). Used to prevent implicit `config.toml` trajectory capture from
/// polluting the user's real trajectory store during mock/CI smoke runs.
pub fn is_mock_device_id(device_id: &str) -> bool {
    let trimmed = device_id.trim();
    trimmed.eq_ignore_ascii_case("mock") || trimmed.to_ascii_uppercase().starts_with("MOCK-")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrajectoryConfig {
    pub root_dir: PathBuf,
    pub source: TrajectoryEnableSource,
}

impl TrajectoryConfig {
    /// Resolve trajectory capture config strictly fail-closed:
    /// 1. Explicit CLI `--trajectory-dir <PATH>` (non-empty) enables capture (preserving non-UTF-8).
    /// 2. Otherwise BOTH `AGENT_ANDROID_TRAJECTORY_CAPTURE` (`"1"` or `"true"`) AND
    ///    non-empty `AGENT_ANDROID_TRAJECTORY_DIR` MUST be set.
    /// 3. In every other case returns `None` (strictly disabled).
    pub fn resolve(cli_dir: Option<&Path>) -> Option<Self> {
        Self::resolve_with_config(cli_dir, false, None)
    }

    /// Resolve trajectory capture config with optional persistent `config.toml` defaults,
    /// suppressing implicit `config.toml` capture (and `config_dir` env fallback) when targeting
    /// a mock device (`is_mock == true`). Explicit `--trajectory-dir` or explicit
    /// `AGENT_ANDROID_TRAJECTORY_CAPTURE=1` + `AGENT_ANDROID_TRAJECTORY_DIR=<DIR>` still enable
    /// capture on mock targets for tests and deliberate recordings.
    pub fn resolve_for_target(
        cli_dir: Option<&Path>,
        config_capture: bool,
        config_dir: Option<&Path>,
        is_mock: bool,
    ) -> Option<Self> {
        if is_mock {
            Self::resolve_with_config(cli_dir, false, None)
        } else {
            Self::resolve_with_config(cli_dir, config_capture, config_dir)
        }
    }

    /// Resolve trajectory capture config with optional persistent `config.toml` defaults:
    /// 1. Explicit CLI `--trajectory-dir <PATH>` always wins (`CliFlag`).
    /// 2. Explicit `AGENT_ANDROID_TRAJECTORY_CAPTURE` env var (when present) wins over `config.toml`:
    ///    - If non-true (e.g. `"0"` or `"false"`), capture is strictly disabled even if `config.toml` enabled it.
    ///    - If `"1"` or `"true"`, requires non-empty `AGENT_ANDROID_TRAJECTORY_DIR` (or `config_dir` fallback).
    /// 3. When env var is unset, persistent `config.toml` (`config_capture == true` AND non-empty `config_dir`) enables capture (`ConfigFile`).
    /// 4. Otherwise returns `None` (strictly disabled).
    pub fn resolve_with_config(
        cli_dir: Option<&Path>,
        config_capture: bool,
        config_dir: Option<&Path>,
    ) -> Option<Self> {
        if let Some(dir) = cli_dir {
            return normalize_cli_path(dir).map(|root_dir| Self {
                root_dir,
                source: TrajectoryEnableSource::CliFlag,
            });
        }
        if let Ok(flag_raw) = std::env::var(TRAJECTORY_CAPTURE_ENV) {
            if !is_strict_true(&flag_raw) {
                return None;
            }
            if let Some(dir_os) = std::env::var_os(TRAJECTORY_DIR_ENV) {
                let dir_path = normalize_cli_path(Path::new(&dir_os))?;
                return Some(Self {
                    root_dir: dir_path,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            if let Some(dir) = config_dir {
                let dir_path = normalize_cli_path(dir)?;
                return Some(Self {
                    root_dir: dir_path,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            return None;
        }
        if config_capture {
            let dir = config_dir?;
            let dir_path = normalize_cli_path(dir)?;
            return Some(Self {
                root_dir: dir_path,
                source: TrajectoryEnableSource::ConfigFile,
            });
        }
        None
    }

    pub fn from_env() -> Option<Self> {
        Self::resolve(None)
    }

    pub fn explicit_dir(dir: PathBuf) -> Option<Self> {
        normalize_cli_path(&dir).map(|root_dir| Self {
            root_dir,
            source: TrajectoryEnableSource::CliFlag,
        })
    }

    pub fn resolve_with_env<F>(cli_dir: Option<&Path>, env_get: F) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        Self::resolve_with_env_and_config(cli_dir, env_get, false, None)
    }

    pub fn resolve_with_env_and_config_for_target<F>(
        cli_dir: Option<&Path>,
        env_get: F,
        config_capture: bool,
        config_dir: Option<&Path>,
        is_mock: bool,
    ) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        if is_mock {
            Self::resolve_with_env_and_config(cli_dir, env_get, false, None)
        } else {
            Self::resolve_with_env_and_config(cli_dir, env_get, config_capture, config_dir)
        }
    }

    pub fn resolve_with_env_and_config<F>(
        cli_dir: Option<&Path>,
        env_get: F,
        config_capture: bool,
        config_dir: Option<&Path>,
    ) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(dir) = cli_dir {
            return normalize_cli_path(dir).map(|root_dir| Self {
                root_dir,
                source: TrajectoryEnableSource::CliFlag,
            });
        }

        if let Some(flag_raw) = env_get(TRAJECTORY_CAPTURE_ENV) {
            if !is_strict_true(&flag_raw) {
                return None;
            }
            if let Some(dir_raw) = env_get(TRAJECTORY_DIR_ENV) {
                let root_dir = normalize_cli_path(Path::new(&dir_raw))?;
                return Some(Self {
                    root_dir,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            if let Some(dir) = config_dir {
                let root_dir = normalize_cli_path(dir)?;
                return Some(Self {
                    root_dir,
                    source: TrajectoryEnableSource::EnvVars,
                });
            }
            return None;
        }
        if config_capture {
            let dir = config_dir?;
            let root_dir = normalize_cli_path(dir)?;
            return Some(Self {
                root_dir,
                source: TrajectoryEnableSource::ConfigFile,
            });
        }
        None
    }
}

fn normalize_cli_path(dir: &Path) -> Option<PathBuf> {
    if dir.as_os_str().is_empty() {
        return None;
    }
    let trimmed_path = if let Some(s) = dir.to_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        PathBuf::from(trimmed)
    } else {
        // Preserve non-UTF-8 Unix paths verbatim.
        dir.to_path_buf()
    };
    Some(absolutize_lexical(&trimmed_path))
}

fn absolutize_lexical(path: &Path) -> PathBuf {
    let base = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for comp in base.components() {
        match comp {
            Component::CurDir => {}
            other => normalized.push(other.as_os_str()),
        }
    }
    if normalized.as_os_str().is_empty() {
        base
    } else {
        normalized
    }
}

pub fn is_strict_true(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true")
}

/// Snapshot of the currently active control lock (contains only public/hashed identity).
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryLockSnapshot {
    pub owner: String,
    pub owner_hash: String,
    pub reason: String,
    pub control_epoch: u64,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryLockInfo {
    pub owner: String,
    pub owner_hash: String,
    pub reason: String,
    pub control_epoch: u64,
    pub acquired_at_ms: u64,
    pub acquired_at_utc: String,
    pub expires_at_ms: u64,
    pub renew_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at_utc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_reason: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrajectoryDeviceMetadata {
    pub device_kind: Option<String>,
    pub form_factor: Option<String>,
    pub device_model: Option<String>,
    pub os_version: Option<String>,
    pub locale: Option<String>,
}

fn infer_default_device_kind(platform: &str, mock: bool, device_id: Option<&str>) -> String {
    if mock || platform.eq_ignore_ascii_case("mock") {
        return "mock".to_string();
    }
    if device_id.is_some_and(|id| {
        id.starts_with("emulator-") || id.starts_with("127.0.0.1:") || id.starts_with("localhost:")
    }) {
        "emulator".to_string()
    } else {
        "real_device".to_string()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryEnvironment {
    pub runtime_mode: String,
    pub allow_control: bool,
    pub dry_run: bool,
    pub mock: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub form_factor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locale: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub correlation_hints: BTreeMap<String, String>,
    /// Static MCP `_meta` keys hoisted once per session (per-step `mcp_meta` carries deltas only).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub session_mcp_meta: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectorySummary {
    pub step_count: u64,
    pub error_count: u64,
    /// Total artifact files committed across all steps in `trajectory.jsonl`.
    pub artifact_count: u64,
    /// Total screenshot image artifacts committed (`screenshot`, `screenshot_clean`, and `canvas`),
    /// matching the image files stored under `artifacts/` and included in `artifact_count`.
    pub screenshot_count: u64,
    /// Total accessibility/element snapshot artifacts committed (`ax_tree` and `elements`).
    pub ax_snapshot_count: u64,
    pub total_duration_ms: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub deduplicated_screenshot_count: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub deduplicated_ax_count: u64,
    #[serde(default, skip_serializing_if = "is_false")]
    pub budget_exceeded: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryAnnotations {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_result: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub tainted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taint_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redacted_steps: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachedTranscriptRecord {
    pub agent: String,
    pub source_filename: String,
    pub stored_path: String,
    pub stitched_path: String,
    pub attached_at_utc: String,
    pub turn_count: usize,
    pub thinking_count: usize,
    pub tool_call_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryManifest {
    pub schema_version: String,
    pub session_id: String,
    pub tool: String,
    pub tool_version: String,
    pub platform: String,
    pub host_os: String,
    pub host_arch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    pub mode: String,
    pub status: String,
    pub lock: TrajectoryLockInfo,
    pub environment: TrajectoryEnvironment,
    pub summary: TrajectorySummary,
    #[serde(default)]
    pub annotations: TrajectoryAnnotations,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attached_transcripts: Vec<AttachedTranscriptRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryArtifactRef {
    pub kind: String,
    pub path: String,
    pub mime_type: String,
    pub sha256: String,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryStep {
    pub seq: u64,
    pub ts_ms: u64,
    pub ts_utc: String,
    pub duration_ms: u64,
    pub source: String,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_seq: Option<u64>,
    pub control_epoch: u64,
    pub owner: String,
    pub owner_hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_uid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_meta: Option<Value>,
    pub request: Value,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_observation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_observation_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub foreground_app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flag_secure: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_target: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_feedback: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_changed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_dhash_distance: Option<u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub timing_ms: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<TrajectoryArtifactRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryStatus {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<TrajectoryEnableSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_dir: Option<String>,
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_session_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_count: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActivePointer {
    session_id: String,
    session_dir: String,
    device_id: Option<String>,
    owner_hash: String,
    control_epoch: u64,
    expires_at_ms: u64,
}

pub struct StepToken {
    started_at: Instant,
    parent_seq: Option<u64>,
    step_id: u64,
    session_id: String,
    source: String,
    collector: Option<Arc<Mutex<CollectorState>>>,
    finished: bool,
}

impl std::fmt::Debug for StepToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepToken")
            .field("step_id", &self.step_id)
            .field("session_id", &self.session_id)
            .field("source", &self.source)
            .field("parent_seq", &self.parent_seq)
            .finish()
    }
}

impl StepToken {
    pub fn step_id(&self) -> u64 {
        self.step_id
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }
}

impl Drop for StepToken {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if let Some(ref inner) = self.collector {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = guard.active.as_mut()
                && active.manifest.session_id == self.session_id
            {
                if let Some(uncommitted) = active.pending_artifacts.remove(&self.step_id) {
                    cleanup_uncommitted_artifacts(
                        &active.session_dir,
                        uncommitted,
                        &mut active.total_artifact_bytes,
                    );
                }
                active.pending_telemetry.remove(&self.step_id);
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct PendingStepTelemetry {
    timing_ms: BTreeMap<String, u64>,
    resolved_target: Option<Value>,
    action_feedback: Option<Value>,
    pre_observation_id: Option<String>,
    foreground_app: Option<String>,
    screenshot_dhash: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct StepRecordInput {
    pub method: String,
    pub peer_pid: Option<u32>,
    pub peer_uid: Option<u32>,
    pub mcp_meta: Option<Value>,
    pub request: Value,
    pub ok: bool,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub response: Option<Value>,
}

struct ActiveSession {
    session_dir: PathBuf,
    manifest: TrajectoryManifest,
    next_seq: u64,
    next_artifact_seq: u64,
    has_recorded_non_lifecycle_step: bool,
    pending_artifacts: HashMap<u64, Vec<TrajectoryArtifactRef>>,
    pending_telemetry: HashMap<u64, PendingStepTelemetry>,
    total_artifact_bytes: u64,
    last_screenshot_sha256: Option<String>,
    last_screenshot_path: Option<String>,
    last_screenshot_dhash: Option<u64>,
    last_clean_screenshot_sha256: Option<String>,
    last_clean_screenshot_path: Option<String>,
    last_ax_sha256: Option<String>,
    last_foreground_app: Option<String>,
    last_observation_id: Option<String>,
    consumed_observation_id: Option<String>,
    pending_dedup_screenshot: u64,
    pending_dedup_ax: u64,
}

struct CollectorState {
    config: TrajectoryConfig,
    tool: &'static str,
    tool_version: &'static str,
    platform: &'static str,
    device_id: Option<String>,
    device_meta: TrajectoryDeviceMetadata,
    runtime_mode: &'static str,
    allow_control: bool,
    dry_run: bool,
    mock: bool,
    dual_capture_default: bool,
    next_step_id: u64,
    active: Option<ActiveSession>,
}

/// Thread-safe, cheaply cloneable trajectory collector.
///
/// When disabled (`inner == None`), all operations are immediate no-ops with zero disk I/O.
#[derive(Clone)]
pub struct TrajectoryCollector {
    inner: Option<Arc<Mutex<CollectorState>>>,
}

impl std::fmt::Debug for TrajectoryCollector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrajectoryCollector")
            .field("enabled", &self.inner.is_some())
            .finish()
    }
}

impl TrajectoryCollector {
    pub fn disabled() -> Self {
        Self { inner: None }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: Option<TrajectoryConfig>,
        tool: &'static str,
        tool_version: &'static str,
        platform: &'static str,
        device_id: Option<String>,
        runtime_mode: &'static str,
        allow_control: bool,
        dry_run: bool,
        mock: bool,
    ) -> Self {
        let Some(cfg) = config else {
            return Self::disabled();
        };
        Self {
            inner: Some(Arc::new(Mutex::new(CollectorState {
                config: cfg,
                tool,
                tool_version,
                platform,
                device_id: sanitize_opt_str(device_id),
                device_meta: TrajectoryDeviceMetadata::default(),
                runtime_mode,
                allow_control,
                dry_run,
                mock,
                dual_capture_default: false,
                next_step_id: 1,
                active: None,
            }))),
        }
    }

    /// Set the persistent config default for background dual capture (explicit env var
    /// `AGENT_ANDROID_TRAJECTORY_DUAL_CAPTURE` still takes precedence).
    pub fn with_dual_capture(self, enabled: bool) -> Self {
        if let Some(ref inner) = self.inner {
            inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .dual_capture_default = enabled;
        }
        self
    }

    /// Whether background dual capture is active for this collector: explicit env var
    /// `AGENT_ANDROID_TRAJECTORY_DUAL_CAPTURE` wins (including `"0"`/`"false"` to disable),
    /// otherwise falls back to `dual_capture_default` from persistent config.
    pub fn dual_capture_enabled(&self) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        if let Ok(raw) = std::env::var(TRAJECTORY_DUAL_CAPTURE_ENV) {
            return is_strict_true(&raw);
        }
        inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dual_capture_default
    }

    /// Derive a per-device collector sharing the same opt-in config (never inheriting parent `device_id`).
    pub fn for_device(&self, device_id: Option<String>) -> Self {
        let Some(inner) = &self.inner else {
            return Self::disabled();
        };
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::new(
            Some(guard.config.clone()),
            guard.tool,
            guard.tool_version,
            guard.platform,
            device_id,
            guard.runtime_mode,
            guard.allow_control,
            guard.dry_run,
            guard.mock,
        )
        .with_dual_capture(guard.dual_capture_default)
    }

    /// Share the parent collector state directly (used for canvas sub-views sharing one `ControlLock`).
    pub fn share_for_canvas(&self) -> Self {
        self.clone()
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    pub fn is_config_file_only(&self) -> bool {
        self.inner.as_ref().is_some_and(|inner| {
            inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .config
                .source
                == TrajectoryEnableSource::ConfigFile
        })
    }

    pub fn is_active(&self) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active
            .is_some()
    }

    pub fn root_dir(&self) -> Option<PathBuf> {
        let inner = self.inner.as_ref()?;
        Some(
            inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .config
                .root_dir
                .clone(),
        )
    }

    pub fn set_device_id(&self, device_id: Option<String>) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(clean) = sanitize_opt_str(device_id) else {
            return;
        };
        let old_dev = guard.device_id.clone();
        if old_dev.as_deref() == Some(clean.as_str()) {
            return;
        }
        let should_update = old_dev.is_none();
        if should_update {
            guard.device_id = Some(clean.clone());
        }
        let root_dir = guard.config.root_dir.clone();
        let new_dev = guard.device_id.clone();
        if let Some(active) = guard.active.as_mut() {
            let mut changed = false;
            if active.manifest.device_id.is_none() {
                let Ok(_file_lock) = acquire_session_file_lock(&active.session_dir) else {
                    return;
                };
                refresh_manifest_from_disk_locked(active);
                if active.manifest.device_id.is_none() {
                    active.manifest.device_id = Some(clean);
                    changed = true;
                }
                if changed {
                    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                }
            }
            if should_update && old_dev != new_dev {
                let _ = write_active_pointer(&root_dir, &new_dev, active);
                let _ = remove_active_pointer(&root_dir, &old_dev);
            }
        }
    }

    pub fn status(&self) -> TrajectoryStatus {
        let Some(inner) = &self.inner else {
            return TrajectoryStatus {
                enabled: false,
                source: None,
                root_dir: None,
                active: false,
                active_session_id: None,
                active_session_dir: None,
                step_count: None,
                artifact_count: None,
            };
        };
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        TrajectoryStatus {
            enabled: true,
            source: Some(guard.config.source),
            root_dir: Some(guard.config.root_dir.display().to_string()),
            active: guard.active.is_some(),
            active_session_id: guard.active.as_ref().map(|a| a.manifest.session_id.clone()),
            active_session_dir: guard
                .active
                .as_ref()
                .map(|a| a.session_dir.display().to_string()),
            step_count: guard.active.as_ref().map(|a| a.manifest.summary.step_count),
            artifact_count: guard
                .active
                .as_ref()
                .map(|a| a.manifest.summary.artifact_count),
        }
    }

    /// Start a new lock-scoped trajectory session (or renew if the same owner already holds the
    /// active session). Fail-open on any I/O error.
    pub fn on_lock_acquired(&self, lease: &TrajectoryLockSnapshot, source: &str) {
        self.on_lock_acquired_with_prev(lease, None, source);
    }

    /// Synchronize the active trajectory session's `expires_at_ms` and `renew_count` when a
    /// sliding `LeaseMode::Auto` lease is extended in place without bumping `control_epoch`.
    pub fn on_lock_renewed(&self, lease: &TrajectoryLockSnapshot) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            try_reattach_from_pointer(&mut guard, Some(lease));
        }
        let root_dir = guard.config.root_dir.clone();
        let device_id = guard.device_id.clone();
        if let Some(active) = guard.active.as_mut()
            && active.manifest.lock.owner_hash == lease.owner_hash
            && active.manifest.lock.control_epoch == lease.control_epoch
            && lease.expires_at_ms > active.manifest.lock.expires_at_ms
        {
            let Ok(_file_lock) = acquire_session_file_lock(&active.session_dir) else {
                return;
            };
            refresh_manifest_from_disk_locked(active);
            active.manifest.lock.expires_at_ms =
                active.manifest.lock.expires_at_ms.max(lease.expires_at_ms);
            active.manifest.lock.renew_count = active.manifest.lock.renew_count.saturating_add(1);
            let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
            let _ = write_active_pointer(&root_dir, &device_id, active);
        }
    }

    /// Stage a per-phase latency measurement (milliseconds) onto the active step.
    pub fn stage_step_timing(&self, phase: &str, ms: u64) {
        let Some(inner) = &self.inner else {
            return;
        };
        let Some(step_id) = current_call_context().step_id else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .timing_ms
                .insert(phase.to_string(), ms);
        }
    }

    /// Stage resolved action target metadata (`ref`, `label`, `role`, `x`, `y`, `bounds`, etc.).
    pub fn stage_resolved_target(&self, target: Value) {
        let Some(inner) = &self.inner else {
            return;
        };
        let Some(step_id) = current_call_context().step_id else {
            return;
        };
        let redacted = redact_trajectory_value(&target);
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .resolved_target = Some(redacted);
        }
    }

    /// Stage the observation ID that was current immediately before an action executed.
    /// Returns `false` and skips staging if `obs_id` was already consumed by a prior mutation
    /// without an intervening fresh observation.
    pub fn stage_pre_observation_id(&self, obs_id: impl Into<String>) -> bool {
        let Some(inner) = &self.inner else {
            return false;
        };
        let Some(step_id) = current_call_context().step_id else {
            return false;
        };
        let id = obs_id.into();
        if id.trim().is_empty() {
            return false;
        }
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            if active.consumed_observation_id.as_deref() == Some(id.as_str()) {
                return false;
            }
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .pre_observation_id = Some(id);
            return true;
        }
        false
    }

    /// Stage the live foreground package/app name onto the active step and session state.
    pub fn stage_foreground_app(&self, app: impl Into<String>) {
        let Some(inner) = &self.inner else {
            return;
        };
        let Some(step_id) = current_call_context().step_id else {
            return;
        };
        let app_str = app.into();
        if app_str.trim().is_empty() {
            return;
        }
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active.last_foreground_app = Some(app_str.clone());
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .foreground_app = Some(app_str);
        }
    }

    /// Start a new lock-scoped trajectory session or renew an active same-owner session, supporting
    /// both same-epoch renewals and epoch-bumping renewals (`prev_lease.control_epoch + 1`).
    pub fn on_lock_acquired_with_prev(
        &self,
        lease: &TrajectoryLockSnapshot,
        prev_lease: Option<&TrajectoryLockSnapshot>,
        source: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let call_meta = current_call_meta();
        let in_outer_rpc = call_meta.is_some();
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let now_ms = now_epoch_ms();

        let renewal_prev_epoch = prev_lease
            .filter(|prev| {
                prev.owner_hash == lease.owner_hash
                    && lease.control_epoch <= prev.control_epoch.saturating_add(1)
            })
            .map(|prev| prev.control_epoch);

        if guard.active.is_none() {
            try_reattach_from_pointer(&mut guard, Some(lease));
            if guard.active.is_none()
                && let Some(prev_ep) = renewal_prev_epoch
            {
                try_reattach_from_pointer_exact(&mut guard, &lease.owner_hash, prev_ep);
            }
        }

        let root_dir = guard.config.root_dir.clone();
        let device_id = guard.device_id.clone();

        if let Some(active) = guard.active.as_mut() {
            let same_owner = active.manifest.lock.owner_hash == lease.owner_hash;
            let same_or_renewed_epoch = active.manifest.lock.control_epoch == lease.control_epoch
                || renewal_prev_epoch == Some(active.manifest.lock.control_epoch);
            let not_expired = now_ms <= active.manifest.lock.expires_at_ms.saturating_add(1_000);
            if same_owner && same_or_renewed_epoch && not_expired {
                {
                    let Ok(_file_lock) = acquire_session_file_lock(&active.session_dir) else {
                        tracing::warn!(
                            session_dir = %active.session_dir.display(),
                            "failed to acquire trajectory session lock during renewal"
                        );
                        return;
                    };
                    refresh_manifest_from_disk_locked(active);
                    active.manifest.lock.control_epoch = lease.control_epoch;
                    active.manifest.lock.expires_at_ms = lease.expires_at_ms;
                    active.manifest.lock.renew_count =
                        active.manifest.lock.renew_count.saturating_add(1);
                    if !lease.reason.trim().is_empty() {
                        active.manifest.lock.reason = redact_trajectory_text(&lease.reason);
                    }
                    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
                    let _ = write_active_pointer(&root_dir, &device_id, active);
                    if !in_outer_rpc {
                        append_lifecycle_event_locked(
                            active,
                            source,
                            "control_lock_renew",
                            json!({
                                "owner": redact_trajectory_text(&lease.owner),
                                "control_epoch": lease.control_epoch,
                                "expires_at_ms": lease.expires_at_ms,
                            }),
                            None,
                        );
                    }
                }
                if let Some(ref cm) = call_meta {
                    cm.set_opened_session_id(active.manifest.session_id.clone());
                }
                return;
            }
            finalize_active_session(&mut guard, "preempted", "completed", None);
        }

        match open_new_session(&mut guard, lease, source, !in_outer_rpc) {
            Ok(()) => {
                if let Some(ref cm) = call_meta
                    && let Some(ref active) = guard.active
                {
                    cm.set_opened_session_id(active.manifest.session_id.clone());
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "trajectory collector failed to open session directory (continuing fail-open)"
                );
            }
        }
    }

    /// Finalize the active trajectory session unconditionally (e.g. E-STOP or operator force).
    pub fn on_lock_ended(&self, end_reason: &str, status: &str) {
        let Some(inner) = &self.inner else {
            return;
        };
        let call_meta = current_call_meta();
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_some() {
            finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
            if guard.device_id.is_some() {
                return;
            }
        }
        if guard.device_id.is_none() {
            for ptr in scan_all_active_pointers(&guard.config.root_dir) {
                reattach_from_validated_pointer(&mut guard, &ptr);
                if guard.active.is_some() {
                    finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
                }
                guard.device_id = None;
            }
        } else {
            try_reattach_from_pointer(&mut guard, None);
            if guard.active.is_some() {
                finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
            }
        }
    }

    /// Race-safe lock finalization for release/force-release: only finalizes if the active session
    /// matches `expected_owner_hash` and `control_epoch <= expected_epoch`, preventing a FIFO lock
    /// handoff from killing an incoming waiter's newly opened session.
    pub fn on_lock_ended_for(
        &self,
        expected_owner_hash: &str,
        expected_epoch: u64,
        end_reason: &str,
        status: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let call_meta = current_call_meta();
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none() {
            try_reattach_from_pointer_matching(&mut guard, expected_owner_hash, expected_epoch);
        }
        let matches = guard.active.as_ref().is_some_and(|a| {
            a.manifest.lock.owner_hash == expected_owner_hash
                && a.manifest.lock.control_epoch <= expected_epoch
        });
        if matches {
            finalize_active_session(&mut guard, end_reason, status, call_meta.as_deref());
        }
    }

    /// Discard an empty (0-step) trajectory session opened by a rolled-back auto-acquire, or
    /// finalize it if steps were already recorded. Only touches an in-memory active session
    /// matching `(expected_owner_hash, expected_epoch)` so other sessions/devices are untouched.
    pub fn discard_empty_or_end_for(
        &self,
        expected_owner_hash: &str,
        expected_epoch: u64,
        end_reason: &str,
        status: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let matches = guard.active.as_ref().is_some_and(|a| {
            a.manifest.lock.owner_hash == expected_owner_hash
                && a.manifest.lock.control_epoch == expected_epoch
        });
        if !matches {
            return;
        }
        let is_empty = guard.active.as_ref().is_some_and(|a| {
            a.manifest.summary.step_count == 0 || !a.has_recorded_non_lifecycle_step
        });
        if is_empty {
            if let Some(active) = guard.active.take() {
                let _ = remove_active_pointer(&guard.config.root_dir, &guard.device_id);
                let _ = fs::remove_dir_all(&active.session_dir);
            }
        } else {
            finalize_active_session(&mut guard, end_reason, status, None);
        }
    }

    /// Finalize ONLY an in-memory active session owned by this long-lived process on shutdown.
    /// Never reattaches from `.active_sessions` on disk so short-lived or external processes
    /// cannot hijack another process's active session.
    pub fn on_process_shutdown(&self) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_some() {
            finalize_active_session(&mut guard, "shutdown", "interrupted", None);
        }
    }

    /// Check whether an active trajectory session's lock has expired, been released externally,
    /// been preempted, or been halted (`estop` / `paused_by_human`).
    pub fn check_lease_expiry(
        &self,
        current_lease: Option<&TrajectoryLockSnapshot>,
        halted_reason: Option<&str>,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        sync_state_locked(&mut guard, current_lease, halted_reason, true);
    }

    pub fn sync_with_lease(
        &self,
        current_lease: Option<&TrajectoryLockSnapshot>,
        halted_reason: Option<&str>,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        sync_state_locked(&mut guard, current_lease, halted_reason, false);
    }

    pub fn current_next_seq(&self) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active.as_ref().map(|a| a.next_seq)
    }

    pub fn begin_step(
        &self,
        source: &str,
        parent_seq: Option<u64>,
        current_lease: Option<&TrajectoryLockSnapshot>,
    ) -> Option<StepToken> {
        let inner = self.inner.as_ref()?;
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active.is_none()
            && let Some(lease) = current_lease
        {
            try_reattach_from_pointer(&mut guard, Some(lease));
        }
        let session_id = guard.active.as_ref()?.manifest.session_id.clone();
        let step_id = guard.next_step_id;
        guard.next_step_id = guard.next_step_id.saturating_add(1);
        Some(StepToken {
            started_at: Instant::now(),
            parent_seq,
            step_id,
            session_id,
            source: source.to_string(),
            collector: Some(Arc::clone(inner)),
            finished: false,
        })
    }

    pub fn active_session_dir(&self) -> Option<PathBuf> {
        let inner = self.inner.as_ref()?;
        let guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active.as_ref().map(|a| a.session_dir.clone())
    }

    pub fn update_device_environment(&self, meta: TrajectoryDeviceMetadata) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = sanitize_opt_str(meta.device_kind) {
            guard.device_meta.device_kind = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.form_factor) {
            guard.device_meta.form_factor = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.device_model) {
            guard.device_meta.device_model = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.os_version) {
            guard.device_meta.os_version = Some(v);
        }
        if let Some(v) = sanitize_opt_str(meta.locale) {
            guard.device_meta.locale = Some(v);
        }
        let dm = guard.device_meta.clone();
        if let Some(active) = guard.active.as_mut() {
            let Ok(_file_lock) = acquire_session_file_lock(&active.session_dir) else {
                return;
            };
            refresh_manifest_from_disk_locked(active);
            let mut changed = false;
            let env = &mut active.manifest.environment;
            if dm.device_kind.is_some() && env.device_kind != dm.device_kind {
                env.device_kind = dm.device_kind;
                changed = true;
            }
            if dm.form_factor.is_some() && env.form_factor != dm.form_factor {
                env.form_factor = dm.form_factor;
                changed = true;
            }
            if dm.device_model.is_some() && env.device_model != dm.device_model {
                env.device_model = dm.device_model;
                changed = true;
            }
            if dm.os_version.is_some() && env.os_version != dm.os_version {
                env.os_version = dm.os_version;
                changed = true;
            }
            if dm.locale.is_some() && env.locale != dm.locale {
                env.locale = dm.locale;
                changed = true;
            }
            if changed {
                let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
            }
        }
    }

    pub fn stage_action_feedback(&self, feedback: Value) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        let Some(inner) = &self.inner else {
            return;
        };
        let redacted = redact_trajectory_value(&feedback);
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.active.as_mut() {
            active
                .pending_telemetry
                .entry(step_id)
                .or_default()
                .action_feedback = Some(redacted);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_artifact(
        &self,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
    ) -> Option<String> {
        let ctx = current_call_context();
        let step_id = ctx.step_id?;
        self.stage_artifact_for_step(
            step_id,
            ctx.suppress_unchanged_screenshots,
            kind,
            label,
            ext,
            mime_type,
            bytes,
            width,
            height,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_artifact_for_step(
        &self,
        step_id: u64,
        suppress_unchanged_screenshots: bool,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
    ) -> Option<String> {
        self.stage_artifact_for_step_with_dedup_key(
            step_id,
            suppress_unchanged_screenshots,
            kind,
            label,
            ext,
            mime_type,
            bytes,
            width,
            height,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_artifact_for_step_with_dedup_key(
        &self,
        step_id: u64,
        suppress_unchanged_screenshots: bool,
        kind: &str,
        label: &str,
        ext: &str,
        mime_type: &str,
        bytes: &[u8],
        width: Option<u32>,
        height: Option<u32>,
        dedup_sha256: Option<&str>,
    ) -> Option<String> {
        if bytes.is_empty() {
            return None;
        }
        let inner = self.inner.as_ref()?;

        // Compute SHA-256 and image dimensions OUTSIDE `Mutex<CollectorState>`.
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let sha256 = hex_lower(&hasher.finalize());
        let ax_dedup_hash = dedup_sha256.unwrap_or(sha256.as_str());
        let (eff_w, eff_h) = match (width, height) {
            (Some(w), Some(h)) => (Some(w), Some(h)),
            _ => match image_dimensions_from_bytes(bytes) {
                Some((w, h)) => (Some(w), Some(h)),
                None => (width, height),
            },
        };
        let is_screenshot = matches!(kind, "screenshot" | "canvas");
        let is_clean_screenshot = kind == "screenshot_clean";
        let is_ax = matches!(kind, "ax_tree" | "elements");
        let screenshot_dhash = if is_screenshot {
            compute_dhash64(bytes)
        } else {
            None
        };

        let reservation = {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let active = guard.active.as_mut()?;
            if is_screenshot
                && suppress_unchanged_screenshots
                && active.last_screenshot_sha256.as_deref() == Some(sha256.as_str())
            {
                active.pending_dedup_screenshot = active.pending_dedup_screenshot.saturating_add(1);
                return active.last_screenshot_path.clone();
            }
            if is_clean_screenshot
                && suppress_unchanged_screenshots
                && active.last_clean_screenshot_sha256.as_deref() == Some(sha256.as_str())
            {
                active.pending_dedup_screenshot = active.pending_dedup_screenshot.saturating_add(1);
                return active.last_clean_screenshot_path.clone();
            }
            if is_ax
                && suppress_unchanged_screenshots
                && active.last_ax_sha256.as_deref() == Some(ax_dedup_hash)
            {
                active.pending_dedup_ax = active.pending_dedup_ax.saturating_add(1);
                return None;
            }
            let bytes_len = bytes.len() as u64;
            if active.total_artifact_bytes.saturating_add(bytes_len) > MAX_SESSION_ARTIFACT_BYTES
                || active.next_artifact_seq > MAX_SESSION_ARTIFACT_COUNT
                || active.manifest.summary.artifact_count >= MAX_SESSION_ARTIFACT_COUNT
            {
                if !active.manifest.summary.budget_exceeded {
                    active.manifest.summary.budget_exceeded = true;
                    tracing::warn!(
                        session_id = %active.manifest.session_id,
                        "trajectory session artifact budget reached; suppressing further heavy artifacts"
                    );
                }
                return None;
            }
            let art_seq = active.next_artifact_seq;
            active.next_artifact_seq = active.next_artifact_seq.saturating_add(1);
            let safe_label = sanitize_filename_token(label, 24);
            let safe_ext = sanitize_filename_token(ext, 8);
            let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..4];
            let rel_path = format!("artifacts/art-{art_seq:04}-{rand_tag}-{safe_label}.{safe_ext}");
            let session_dir = active.session_dir.clone();
            let session_id = active.manifest.session_id.clone();
            (session_id, session_dir, rel_path, bytes_len)
        };

        let (session_id, session_dir, rel_path, bytes_len) = reservation;
        let artifacts_dir = session_dir.join("artifacts");
        let full_path = session_dir.join(&rel_path);
        if let Err(err) =
            ensure_private_dir(&artifacts_dir).and_then(|()| write_private_bytes(&full_path, bytes))
        {
            tracing::warn!(error = %err, kind, "failed to write trajectory artifact");
            return None;
        }

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(active) = guard.active.as_mut() else {
            let _ = fs::remove_file(&full_path);
            return None;
        };
        if active.manifest.session_id != session_id {
            let _ = fs::remove_file(&full_path);
            return None;
        }
        active.total_artifact_bytes = active.total_artifact_bytes.saturating_add(bytes_len);
        if is_screenshot {
            active.last_screenshot_sha256 = Some(sha256.clone());
            active.last_screenshot_path = Some(rel_path.clone());
            if let Some(dhash) = screenshot_dhash {
                active
                    .pending_telemetry
                    .entry(step_id)
                    .or_default()
                    .screenshot_dhash = Some(dhash);
            }
        }
        if is_clean_screenshot {
            active.last_clean_screenshot_sha256 = Some(sha256.clone());
            active.last_clean_screenshot_path = Some(rel_path.clone());
        }
        if is_ax {
            active.last_ax_sha256 = Some(ax_dedup_hash.to_string());
        }
        active
            .pending_artifacts
            .entry(step_id)
            .or_default()
            .push(TrajectoryArtifactRef {
                kind: kind.to_string(),
                path: rel_path.clone(),
                mime_type: mime_type.to_string(),
                sha256,
                bytes: bytes_len,
                width: eff_w,
                height: eff_h,
            });
        Some(rel_path)
    }

    pub fn write_sidecar_json_to_session_dir(
        session_dir: &Path,
        label: &str,
        value: &Value,
    ) -> Option<String> {
        let artifacts_dir = session_dir.join("artifacts");
        if ensure_private_dir(&artifacts_dir).is_err() {
            return None;
        }
        let redacted = redact_trajectory_value(value);
        let bytes = serde_json::to_vec_pretty(&redacted).ok()?;
        let safe_label = sanitize_filename_token(label, 48);
        let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..6];
        let rel_path = format!("artifacts/sidecar-{safe_label}-{rand_tag}.json");
        let full_path = session_dir.join(&rel_path);
        match write_private_bytes(&full_path, &bytes) {
            Ok(()) => Some(rel_path),
            Err(err) => {
                tracing::warn!(error = %err, label, "failed to write trajectory sidecar JSON");
                None
            }
        }
    }

    pub fn stage_json_artifact(&self, kind: &str, label: &str, value: &Value) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        self.stage_json_artifact_inner(
            step_id,
            ctx.suppress_unchanged_screenshots,
            kind,
            label,
            value,
        );
    }

    pub fn stage_json_artifact_for_step(
        &self,
        step_id: u64,
        kind: &str,
        label: &str,
        value: &Value,
    ) {
        self.stage_json_artifact_inner(step_id, false, kind, label, value);
    }

    fn stage_json_artifact_inner(
        &self,
        step_id: u64,
        suppress_unchanged: bool,
        kind: &str,
        label: &str,
        value: &Value,
    ) {
        if self.inner.is_none() || !self.is_active() {
            return;
        }
        // Redact and serialize OUTSIDE `Mutex<CollectorState>`.
        let redacted = redact_trajectory_value(value);
        let Ok(bytes) = serde_json::to_vec_pretty(&redacted) else {
            return;
        };
        // Strip volatile per-poll metadata (e.g. `observation_id`) when computing the AX dedup
        // digest so unchanged `wait()` polls deduplicate even when each observe gets a fresh ID,
        // while still preserving the full payload and exact file SHA-256 on disk.
        let dedup_sha256 = if matches!(kind, "ax_tree" | "elements") {
            compute_ax_dedup_sha256(redacted)
        } else {
            None
        };
        self.stage_artifact_for_step_with_dedup_key(
            step_id,
            suppress_unchanged,
            kind,
            label,
            "json",
            "application/json",
            &bytes,
            None,
            None,
            dedup_sha256.as_deref(),
        );
    }

    /// Stream-copy a file artifact (e.g. MP4 screen recording) without loading it into RAM and
    /// outside `Mutex<CollectorState>`.
    pub fn stage_file_copy_artifact(
        &self,
        kind: &str,
        label: &str,
        src_path: &Path,
        ext: &str,
        mime_type: &str,
    ) {
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        self.stage_file_copy_artifact_for_step(step_id, kind, label, src_path, ext, mime_type);
    }

    /// Async wrapper running streaming file copy + SHA-256 on `spawn_blocking`.
    pub async fn stage_file_copy_artifact_async(
        &self,
        kind: &'static str,
        label: &'static str,
        src_path: PathBuf,
        ext: &'static str,
        mime_type: &'static str,
    ) {
        if self.inner.is_none() || !self.is_active() {
            return;
        }
        let ctx = current_call_context();
        let Some(step_id) = ctx.step_id else {
            return;
        };
        let collector = self.clone();
        let _ = tokio::task::spawn_blocking(move || {
            collector
                .stage_file_copy_artifact_for_step(step_id, kind, label, &src_path, ext, mime_type);
        })
        .await;
    }

    fn stage_file_copy_artifact_for_step(
        &self,
        step_id: u64,
        kind: &str,
        label: &str,
        src_path: &Path,
        ext: &str,
        mime_type: &str,
    ) {
        let Some(inner) = &self.inner else {
            return;
        };
        let Ok(meta) = fs::symlink_metadata(src_path) else {
            return;
        };
        if !meta.file_type().is_file() || meta.len() == 0 || meta.len() > MAX_COPIED_MEDIA_BYTES {
            return;
        }
        let file_len = meta.len();

        let reservation = {
            let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(active) = guard.active.as_mut() else {
                return;
            };
            if active.total_artifact_bytes.saturating_add(file_len) > MAX_SESSION_ARTIFACT_BYTES
                || active.next_artifact_seq > MAX_SESSION_ARTIFACT_COUNT
                || active.manifest.summary.artifact_count >= MAX_SESSION_ARTIFACT_COUNT
            {
                active.manifest.summary.budget_exceeded = true;
                return;
            }
            let art_seq = active.next_artifact_seq;
            active.next_artifact_seq = active.next_artifact_seq.saturating_add(1);
            let safe_label = sanitize_filename_token(label, 24);
            let safe_ext = sanitize_filename_token(ext, 8);
            let rand_tag = &uuid::Uuid::new_v4().simple().to_string()[..4];
            let rel_path = format!("artifacts/art-{art_seq:04}-{rand_tag}-{safe_label}.{safe_ext}");
            (
                active.manifest.session_id.clone(),
                active.session_dir.clone(),
                rel_path,
            )
        };

        let (session_id, session_dir, rel_path) = reservation;
        let artifacts_dir = session_dir.join("artifacts");
        let full_path = session_dir.join(&rel_path);
        let copy_res = ensure_private_dir(&artifacts_dir).and_then(|()| {
            stream_copy_private_and_hash(src_path, &full_path, MAX_COPIED_MEDIA_BYTES)
        });
        let Ok((sha256, copied_bytes)) = copy_res else {
            let _ = fs::remove_file(&full_path);
            return;
        };

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(active) = guard.active.as_mut() else {
            let _ = fs::remove_file(&full_path);
            return;
        };
        if active.manifest.session_id != session_id {
            let _ = fs::remove_file(&full_path);
            return;
        }
        active.total_artifact_bytes = active.total_artifact_bytes.saturating_add(copied_bytes);
        active
            .pending_artifacts
            .entry(step_id)
            .or_default()
            .push(TrajectoryArtifactRef {
                kind: kind.to_string(),
                path: rel_path,
                mime_type: mime_type.to_string(),
                sha256,
                bytes: copied_bytes,
                width: None,
                height: None,
            });
    }

    pub fn finish_step(&self, mut token: Option<StepToken>, input: StepRecordInput) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        let mut tok = token.take()?;
        tok.finished = true;
        let duration_ms = u64::try_from(tok.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

        // Prepare redacted fields OUTSIDE `Mutex<CollectorState>`.
        let sanitized_req = sanitize_request_for_trajectory(&input.method, &input.request);
        let redacted_request = redact_trajectory_value(&sanitized_req);
        let redacted_response = input.response.as_ref().map(|resp| {
            let sanitized_resp = sanitize_response_for_trajectory(&input.method, resp);
            redact_trajectory_value(&sanitized_resp)
        });
        let redacted_meta = input.mcp_meta.as_ref().map(redact_trajectory_value);
        let redacted_error_msg = input.error_message.as_deref().map(redact_trajectory_text);

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let active = guard.active.as_mut()?;

        // Never cross-post a StepToken from Session A into Session B after preemption!
        if active.manifest.session_id != tok.session_id {
            return None;
        }

        let artifacts = active
            .pending_artifacts
            .remove(&tok.step_id)
            .unwrap_or_default();
        let telemetry = active
            .pending_telemetry
            .remove(&tok.step_id)
            .unwrap_or_default();

        commit_step_locked(
            active,
            tok.source.clone(),
            tok.parent_seq,
            duration_ms,
            input,
            redacted_request,
            redacted_response,
            redacted_meta,
            redacted_error_msg,
            artifacts,
            telemetry,
        )
    }

    /// Record a step when `begin_step` ran before a lock was acquired (e.g. `control_lock(acquire)`,
    /// `control_lock(preempt)` into a new session, or `wait_ready(auto_acquire)`).
    /// Requires `expected_session_id` (stamped on `TrajectoryCallMeta` by `on_lock_acquired*`)
    /// so concurrent/FIFO-handover calls can never pollute another agent's newly opened session.
    pub fn record_post_acquire_step(
        &self,
        source: &str,
        started_at: Instant,
        expected_session_id: &str,
        input: StepRecordInput,
    ) -> Option<u64> {
        let inner = self.inner.as_ref()?;
        if !self.is_active() {
            return None;
        }
        let duration_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let sanitized_req = sanitize_request_for_trajectory(&input.method, &input.request);
        let redacted_request = redact_trajectory_value(&sanitized_req);
        let redacted_response = input.response.as_ref().map(|resp| {
            let sanitized_resp = sanitize_response_for_trajectory(&input.method, resp);
            redact_trajectory_value(&sanitized_resp)
        });
        let redacted_meta = input.mcp_meta.as_ref().map(redact_trajectory_value);
        let redacted_error_msg = input.error_message.as_deref().map(redact_trajectory_text);

        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        let active = guard.active.as_mut()?;
        if active.manifest.session_id != expected_session_id {
            return None;
        }
        commit_step_locked(
            active,
            source.to_string(),
            None,
            duration_ms,
            input,
            redacted_request,
            redacted_response,
            redacted_meta,
            redacted_error_msg,
            Vec::new(),
            PendingStepTelemetry::default(),
        )
    }
}

/// 64-bit horizontal perceptual difference hash (dHash) over a 9x8 grayscale downsample.
pub(crate) fn compute_dhash64(image_bytes: &[u8]) -> Option<u64> {
    let img = image::load_from_memory(image_bytes).ok()?;
    let gray = img
        .resize_exact(9, 8, image::imageops::FilterType::Triangle)
        .to_luma8();
    let mut hash = 0u64;
    let mut bit = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            let left = gray.get_pixel(x, y)[0];
            let right = gray.get_pixel(x + 1, y)[0];
            if left > right {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    Some(hash)
}

/// Strip heavy duplicate `elements` arrays from step response JSON when an `ax_tree`/`elements`
/// artifact file has already been staged for the same step, replacing them with `elements_artifact`.
fn strip_duplicate_elements_from_response(
    response: &mut Option<Value>,
    artifacts: &[TrajectoryArtifactRef],
) {
    let Some(ax_art) = artifacts
        .iter()
        .rev()
        .find(|a| a.kind == "ax_tree" || a.kind == "elements")
    else {
        return;
    };
    let Some(Value::Object(map)) = response.as_mut() else {
        return;
    };
    if map.remove("elements").is_some() {
        map.entry("elements_artifact".to_string())
            .or_insert_with(|| Value::String(ax_art.path.clone()));
    }
    if let Some(Value::Object(obs_map)) = map.get_mut("observation")
        && obs_map.remove("elements").is_some()
    {
        obs_map
            .entry("elements_artifact".to_string())
            .or_insert_with(|| Value::String(ax_art.path.clone()));
    }
}

/// Hoist static MCP `_meta` entries into `manifest.environment.session_mcp_meta` and emit only
/// first-seen, changed, or inherently per-call keys (`progressToken`, `request_id`, `traceparent`)
/// on the step itself to avoid repeating identical static metadata on every JSONL line.
fn hoist_and_delta_mcp_meta(
    session_meta: &mut BTreeMap<String, Value>,
    step_meta: Option<Value>,
) -> Option<Value> {
    let meta_val = step_meta?;
    let Value::Object(obj) = meta_val else {
        return Some(meta_val);
    };
    let mut delta = Map::new();
    for (k, v) in obj {
        let is_per_call = matches!(
            k.as_str(),
            "progressToken" | "request_id" | "traceparent" | "tracestate"
        );
        if is_per_call {
            delta.insert(k, v);
            continue;
        }
        match session_meta.get(&k) {
            Some(prev) if prev == &v => {}
            _ => {
                session_meta.insert(k.clone(), v.clone());
                delta.insert(k, v);
            }
        }
    }
    if delta.is_empty() {
        None
    } else {
        Some(Value::Object(delta))
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_step_locked(
    active: &mut ActiveSession,
    source: String,
    parent_seq: Option<u64>,
    duration_ms: u64,
    input: StepRecordInput,
    redacted_request: Value,
    mut redacted_response: Option<Value>,
    redacted_meta: Option<Value>,
    redacted_error_msg: Option<String>,
    artifacts: Vec<TrajectoryArtifactRef>,
    telemetry: PendingStepTelemetry,
) -> Option<u64> {
    let _file_lock = match acquire_session_file_lock(&active.session_dir) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                error = %err,
                session_dir = %active.session_dir.display(),
                "failed to acquire trajectory session file lock; refusing unlocked append"
            );
            cleanup_uncommitted_artifacts(
                &active.session_dir,
                artifacts,
                &mut active.total_artifact_bytes,
            );
            return None;
        }
    };
    // Refresh manifest first so hoisted `session_mcp_meta` and counters stay synchronized across processes.
    refresh_manifest_from_disk_locked(active);

    let existing_steps = count_jsonl_lines(&active.session_dir.join("trajectory.jsonl"));
    if existing_steps >= active.next_seq {
        active.next_seq = existing_steps.saturating_add(1);
    }
    let seq = active.next_seq;
    active.next_seq = active.next_seq.saturating_add(1);

    let now_ms = now_epoch_ms();
    let request_id = input
        .request
        .get("request_id")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let outcome = input
        .response
        .as_ref()
        .and_then(|v| v.get("outcome"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let observation_id = input
        .response
        .as_ref()
        .and_then(|v| {
            v.get("post_observation_id")
                .or_else(|| v.get("observation_id"))
                .or_else(|| v.get("observation").and_then(|o| o.get("observation_id")))
        })
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let norm_method = normalize_tool_method(&input.method);
    let is_action = is_action_trajectory_method(&norm_method);
    let pre_observation_id = match telemetry.pre_observation_id {
        Some(id) if active.consumed_observation_id.as_deref() != Some(id.as_str()) => Some(id),
        Some(_) => None,
        None if is_action => active.last_observation_id.clone(),
        None => None,
    };
    let post_observation_id = if is_action {
        let feedback_post = telemetry
            .action_feedback
            .as_ref()
            .and_then(|fb| fb.get("post_observation_id"))
            .and_then(Value::as_str)
            .map(ToString::to_string);
        observation_id
            .as_ref()
            .filter(|id| pre_observation_id.as_deref() != Some(id.as_str()))
            .cloned()
            .or_else(|| {
                feedback_post.filter(|id| pre_observation_id.as_deref() != Some(id.as_str()))
            })
    } else {
        None
    };
    if is_action {
        if let Some(ref post_id) = post_observation_id {
            active.last_observation_id = Some(post_id.clone());
            active.consumed_observation_id = None;
        } else {
            let consumed = pre_observation_id
                .clone()
                .or_else(|| active.last_observation_id.take());
            active.last_observation_id = None;
            if let Some(c) = consumed {
                active.consumed_observation_id = Some(c);
            }
        }
    } else if let Some(ref obs_id) = observation_id {
        active.last_observation_id = Some(obs_id.clone());
        active.consumed_observation_id = None;
    }
    let response_fg = input
        .response
        .as_ref()
        .and_then(|v| {
            v.get("foreground_package")
                .or_else(|| v.get("foreground_app"))
                .or_else(|| v.get("package"))
                .or_else(|| {
                    v.get("observation").and_then(|o| {
                        o.get("foreground_package")
                            .or_else(|| o.get("foreground_app"))
                    })
                })
        })
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string);
    let foreground_app = response_fg.or(telemetry.foreground_app).or_else(|| {
        if is_action_trajectory_method(&norm_method)
            || matches!(
                norm_method.as_str(),
                "observe" | "read" | "read_fast" | "read_tree" | "snapshot"
            )
        {
            active.last_foreground_app.clone()
        } else {
            None
        }
    });
    if let Some(ref fg) = foreground_app {
        active.last_foreground_app = Some(fg.clone());
    }
    let flag_secure = input.response.as_ref().and_then(|v| {
        let fs = v.get("flag_secure").and_then(Value::as_bool);
        let cb = v.get("capture_blocked").and_then(Value::as_bool);
        match (fs, cb) {
            (Some(a), Some(b)) => Some(a || b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    });

    let (screen_changed, screen_dhash_distance) = match telemetry.screenshot_dhash {
        Some(new_hash) => {
            let res = match active.last_screenshot_dhash {
                Some(prev_hash) => {
                    let dist = (prev_hash ^ new_hash).count_ones();
                    (Some(dist >= 4), Some(dist))
                }
                None => (None, None),
            };
            active.last_screenshot_dhash = Some(new_hash);
            res
        }
        None => (None, None),
    };

    strip_duplicate_elements_from_response(&mut redacted_response, &artifacts);
    let step_mcp_meta = hoist_and_delta_mcp_meta(
        &mut active.manifest.environment.session_mcp_meta,
        redacted_meta,
    );

    let screenshot_added = artifacts
        .iter()
        .filter(|a| {
            matches!(
                a.kind.as_str(),
                "screenshot" | "screenshot_clean" | "canvas"
            )
        })
        .count() as u64;
    let ax_added = artifacts
        .iter()
        .filter(|a| a.kind == "ax_tree" || a.kind == "elements")
        .count() as u64;

    let action_feedback = telemetry.action_feedback.map(|mut fb| {
        if let Some(obj) = fb.as_object_mut() {
            match pre_observation_id {
                Some(ref pre_id) => {
                    if obj.get("pre_observation_id").is_none_or(Value::is_null) {
                        obj.insert("pre_observation_id".into(), Value::String(pre_id.clone()));
                    }
                }
                None => {
                    obj.remove("pre_observation_id");
                }
            }
            if obj.get("post_observation_id").is_none_or(Value::is_null)
                && let Some(ref post_id) = post_observation_id
            {
                obj.insert("post_observation_id".into(), Value::String(post_id.clone()));
            }
            if obj.get("screen_changed").is_none_or(Value::is_null)
                && let Some(changed) = screen_changed
            {
                obj.insert("screen_changed".into(), Value::Bool(changed));
            }
            if obj.get("screen_dhash_distance").is_none_or(Value::is_null)
                && let Some(dist) = screen_dhash_distance
            {
                obj.insert("screen_dhash_distance".into(), Value::from(dist));
            }
        }
        fb
    });

    let step = TrajectoryStep {
        seq,
        ts_ms: now_ms,
        ts_utc: format_utc_ms(now_ms),
        duration_ms,
        source,
        method: input.method,
        parent_seq,
        control_epoch: active.manifest.lock.control_epoch,
        owner: active.manifest.lock.owner.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        peer_pid: input.peer_pid,
        peer_uid: input.peer_uid,
        request_id,
        mcp_meta: step_mcp_meta,
        request: redacted_request,
        ok: input.ok,
        outcome,
        error_code: input.error_code,
        error_message: redacted_error_msg,
        observation_id,
        pre_observation_id,
        post_observation_id,
        foreground_app,
        flag_secure,
        resolved_target: telemetry.resolved_target,
        action_feedback,
        screen_changed,
        screen_dhash_distance,
        timing_ms: telemetry.timing_ms,
        response: redacted_response,
        artifacts,
    };

    if let Err(err) = append_step_jsonl(&active.session_dir, &step) {
        tracing::warn!(error = %err, seq, "failed to append trajectory step");
        cleanup_uncommitted_artifacts(
            &active.session_dir,
            step.artifacts,
            &mut active.total_artifact_bytes,
        );
        return None;
    }

    active.has_recorded_non_lifecycle_step = true;

    let dedup_ss = std::mem::take(&mut active.pending_dedup_screenshot);
    let dedup_ax = std::mem::take(&mut active.pending_dedup_ax);

    active.manifest.summary.step_count = active
        .manifest
        .summary
        .step_count
        .saturating_add(1)
        .max(seq);
    if !step.ok {
        active.manifest.summary.error_count = active.manifest.summary.error_count.saturating_add(1);
    }
    active.manifest.summary.artifact_count = active
        .manifest
        .summary
        .artifact_count
        .saturating_add(step.artifacts.len() as u64);
    active.manifest.summary.screenshot_count = active
        .manifest
        .summary
        .screenshot_count
        .saturating_add(screenshot_added);
    active.manifest.summary.ax_snapshot_count = active
        .manifest
        .summary
        .ax_snapshot_count
        .saturating_add(ax_added);
    active.manifest.summary.deduplicated_screenshot_count = active
        .manifest
        .summary
        .deduplicated_screenshot_count
        .saturating_add(dedup_ss);
    active.manifest.summary.deduplicated_ax_count = active
        .manifest
        .summary
        .deduplicated_ax_count
        .saturating_add(dedup_ax);
    active.manifest.summary.total_duration_ms = active
        .manifest
        .summary
        .total_duration_ms
        .saturating_add(duration_ms);

    if let Err(err) = write_manifest_atomic(&active.session_dir, &active.manifest) {
        tracing::warn!(error = %err, "failed to update trajectory manifest");
    }
    Some(seq)
}

fn sync_state_locked(
    guard: &mut CollectorState,
    current_lease: Option<&TrajectoryLockSnapshot>,
    halted_reason: Option<&str>,
    cleanup_stale_pointer: bool,
) {
    if let Some(reason) = halted_reason {
        if guard.active.is_some() {
            finalize_active_session(guard, reason, "halted", None);
            if guard.device_id.is_some() {
                return;
            }
        }
        if guard.device_id.is_none() {
            for ptr in scan_all_active_pointers(&guard.config.root_dir) {
                reattach_from_validated_pointer(guard, &ptr);
                if guard.active.is_some() {
                    finalize_active_session(guard, reason, "halted", None);
                }
                guard.device_id = None;
            }
        } else {
            try_reattach_from_pointer(guard, current_lease);
            if guard.active.is_none() {
                try_reattach_from_pointer(guard, None);
            }
            if guard.active.is_some() {
                finalize_active_session(guard, reason, "halted", None);
            }
        }
        return;
    }

    if guard.active.is_none() {
        if let Some(lease) = current_lease {
            try_reattach_from_pointer(guard, Some(lease));
        } else if cleanup_stale_pointer {
            let now_ms = now_epoch_ms();
            if guard.device_id.is_none() {
                for ptr in scan_all_active_pointers(&guard.config.root_dir) {
                    if now_ms > ptr.expires_at_ms.saturating_add(500) {
                        reattach_from_validated_pointer(guard, &ptr);
                        if guard.active.is_some() {
                            finalize_active_session(guard, "lease_expired", "expired", None);
                        }
                        guard.device_id = None;
                    }
                }
            } else if let Some(ptr) = read_active_pointer(&guard.config.root_dir, &guard.device_id)
                && now_ms > ptr.expires_at_ms.saturating_add(500)
            {
                try_reattach_from_pointer_matching(guard, &ptr.owner_hash, ptr.control_epoch);
                finalize_active_session(guard, "lease_expired", "expired", None);
            }
        }
        return;
    }

    let now_ms = now_epoch_ms();
    // Defense-in-depth: keep active session `expires_at_ms` synchronized forward whenever the live
    // control lease for the same owner+epoch has slid forward (`LeaseMode::Auto`).
    let root_dir = guard.config.root_dir.clone();
    let device_id = guard.device_id.clone();
    if let (Some(active), Some(cur)) = (guard.active.as_mut(), current_lease)
        && cur.owner_hash == active.manifest.lock.owner_hash
        && cur.control_epoch == active.manifest.lock.control_epoch
        && cur.expires_at_ms > active.manifest.lock.expires_at_ms
        && let Ok(_file_lock) = acquire_session_file_lock(&active.session_dir)
    {
        refresh_manifest_from_disk_locked(active);
        active.manifest.lock.expires_at_ms =
            active.manifest.lock.expires_at_ms.max(cur.expires_at_ms);
        let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
        let _ = write_active_pointer(&root_dir, &device_id, active);
    }

    let end_info = match (&guard.active, current_lease) {
        (Some(active), None) => {
            if now_ms > active.manifest.lock.expires_at_ms {
                Some(("lease_expired", "expired"))
            } else {
                Some(("released_externally", "completed"))
            }
        }
        (Some(active), Some(cur)) => {
            if cur.owner_hash != active.manifest.lock.owner_hash
                || cur.control_epoch != active.manifest.lock.control_epoch
            {
                Some(("preempted", "completed"))
            } else {
                None
            }
        }
        (None, _) => None,
    };
    if let Some((reason, status)) = end_info {
        finalize_active_session(guard, reason, status, None);
    }
}

/// Inspect `.active_sessions` on disk to report local status uniformly with daemon `trajectory_status`.
pub fn inspect_local_trajectory_status(
    config: Option<&TrajectoryConfig>,
    device_id: Option<&str>,
) -> TrajectoryStatus {
    let Some(cfg) = config else {
        return TrajectoryStatus {
            enabled: false,
            source: None,
            root_dir: None,
            active: false,
            active_session_id: None,
            active_session_dir: None,
            step_count: None,
            artifact_count: None,
        };
    };
    let dev_opt = device_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let try_pointer = |ptr: &ActivePointer| -> Option<TrajectoryStatus> {
        let session_dir = validated_pointer_session_dir(&cfg.root_dir, &ptr.session_id)?;
        let raw = fs::read_to_string(session_dir.join("manifest.json")).ok()?;
        let manifest: TrajectoryManifest = serde_json::from_str(&raw).ok()?;
        if manifest.status != "active" {
            return None;
        }
        Some(TrajectoryStatus {
            enabled: true,
            source: Some(cfg.source),
            root_dir: Some(cfg.root_dir.display().to_string()),
            active: true,
            active_session_id: Some(manifest.session_id),
            active_session_dir: Some(session_dir.display().to_string()),
            step_count: Some(manifest.summary.step_count),
            artifact_count: Some(manifest.summary.artifact_count),
        })
    };
    if let Some(ptr) = read_active_pointer(&cfg.root_dir, &dev_opt)
        && let Some(status) = try_pointer(&ptr)
    {
        return status;
    }
    if dev_opt.is_none()
        && let Ok(entries) = fs::read_dir(cfg.root_dir.join(".active_sessions"))
    {
        let mut candidates: Vec<(SystemTime, ActivePointer)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&p)
                && let Ok(ptr) = serde_json::from_str::<ActivePointer>(&raw)
            {
                let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                candidates.push((mtime, ptr));
            }
        }
        candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (_, ptr) in candidates {
            if let Some(status) = try_pointer(&ptr) {
                return status;
            }
        }
    }
    TrajectoryStatus {
        enabled: true,
        source: Some(cfg.source),
        root_dir: Some(cfg.root_dir.display().to_string()),
        active: false,
        active_session_id: None,
        active_session_dir: None,
        step_count: None,
        artifact_count: None,
    }
}

/// Extract & strip internal `_mcp_meta` from RPC params before forwarding to command handlers.
pub fn take_mcp_meta(params: &mut Value) -> Option<Value> {
    params
        .as_object_mut()
        .and_then(|obj| obj.remove(MCP_META_PARAM_KEY))
        .filter(|v| !v.is_null())
}

/// Sanitize typed text and raw secrets on action requests BEFORE recording in `trajectory.jsonl`
/// or storing external agent transcripts.
pub fn sanitize_request_for_trajectory(method: &str, request: &Value) -> Value {
    let base = normalize_tool_method(method);
    let mut cloned = request.clone();
    if matches!(
        base.as_str(),
        "act"
            | "type"
            | "type_text"
            | "fill"
            | "clipboard"
            | "batch"
            | "canvas"
            | "flow"
            | "run_flow"
    ) {
        sanitize_action_object(&mut cloned);
    } else if base == "otg" {
        if let Some(obj) = cloned.as_object_mut() {
            for key in ["text", "text_or_key"] {
                if let Some(s) = obj.get(key).and_then(Value::as_str) {
                    let len = s.chars().count();
                    obj.insert(key.into(), Value::String("<redacted:text>".into()));
                    obj.insert(format!("{key}_len"), Value::Number(len.into()));
                }
            }
        }
    } else if base == "fill_secret" {
        sanitize_fill_secret_object(&mut cloned);
    } else if base == "script" {
        sanitize_script_request_object(&mut cloned);
    }
    cloned
}

/// Sanitize sensitive response payloads (such as QuickJS `script` `logs` that may capture
/// `console.log(...)` outputs of typed text, credentials, or PII) BEFORE recording in
/// `trajectory.jsonl`.
pub fn sanitize_response_for_trajectory(method: &str, response: &Value) -> Value {
    let base = normalize_tool_method(method);
    if base != "script" {
        return response.clone();
    }
    let mut cloned = response.clone();
    if let Some(obj) = cloned.as_object_mut() {
        if let Some(logs) = obj.get_mut("logs").and_then(Value::as_array_mut) {
            let count = logs.len();
            for item in logs.iter_mut() {
                if item.is_string() {
                    *item = Value::String("<redacted:script_log>".into());
                } else {
                    *item = redact_trajectory_value(item);
                }
            }
            obj.insert("logs_redacted_count".into(), Value::Number(count.into()));
        }
        if let Some(result) = obj.get_mut("result") {
            sanitize_action_object(result);
        }
    }
    cloned
}

fn sanitize_script_request_object(val: &mut Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for code_key in ["code", "script"] {
        if let Some(s) = obj.get(code_key).and_then(Value::as_str) {
            let len = s.chars().count();
            let mut hasher = Sha256::new();
            hasher.update(s.as_bytes());
            let hash_prefix: String = hasher
                .finalize()
                .iter()
                .take(6)
                .map(|b| format!("{b:02x}"))
                .collect();
            obj.insert(
                code_key.into(),
                Value::String("<redacted:script_code>".into()),
            );
            obj.insert(format!("{code_key}_len"), Value::Number(len.into()));
            obj.insert(
                format!("{code_key}_sha256_prefix"),
                Value::String(hash_prefix),
            );
        }
    }
    if let Some(args) = obj.get_mut("args") {
        sanitize_script_args_value(args);
    }
}

fn sanitize_script_args_value(val: &mut Value) {
    sanitize_action_object(val);
    match val {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                let lower = k.to_ascii_lowercase();
                if lower.contains("secret")
                    || lower.contains("pass")
                    || lower.contains("token")
                    || lower.contains("auth")
                    || lower.contains("cred")
                    || lower.contains("pin")
                    || lower.contains("otp")
                    || lower.contains("key")
                    || matches!(
                        lower.as_str(),
                        "text" | "value" | "input" | "body" | "query"
                    )
                {
                    if let Some(s) = v.as_str() {
                        if !s.starts_with("<redacted:") {
                            *v = Value::String("<redacted:script_arg>".into());
                        }
                        continue;
                    }
                }
                sanitize_script_args_value(v);
            }
        }
        Value::Array(items) => {
            for item in items {
                sanitize_script_args_value(item);
            }
        }
        Value::String(s) => {
            *s = redact_trajectory_text(s);
        }
        _ => {}
    }
}

fn sanitize_tool_call_arguments(name: &str, raw: &Value) -> Value {
    if let Some(s) = raw.as_str()
        && let Ok(parsed) = serde_json::from_str::<Value>(s)
        && (parsed.is_object() || parsed.is_array())
    {
        return redact_trajectory_value(&sanitize_request_for_trajectory(name, &parsed));
    }
    redact_trajectory_value(&sanitize_request_for_trajectory(name, raw))
}

fn sanitize_fill_secret_object(val: &mut Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    for key in ["value", "secret", "text", "clipboard"] {
        if obj.contains_key(key) {
            obj.insert(key.into(), Value::String("<redacted:secret>".into()));
        }
    }
}

fn sanitize_action_object(val: &mut Value) {
    if let Value::Array(items) = val {
        for item in items {
            sanitize_action_object(item);
        }
        return;
    }
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    let is_fill_secret = ["action", "op", "kind"].iter().any(|k| {
        obj.get(*k)
            .and_then(Value::as_str)
            .is_some_and(|a| a.eq_ignore_ascii_case("fill_secret"))
    });
    if is_fill_secret {
        for key in ["value", "secret", "text", "clipboard"] {
            if obj.contains_key(key) {
                obj.insert(key.into(), Value::String("<redacted:secret>".into()));
            }
        }
    } else {
        if let Some(s) = obj.get("text").and_then(Value::as_str) {
            let len = s.chars().count();
            obj.insert("text".into(), Value::String("<redacted:text>".into()));
            obj.insert("text_len".into(), Value::Number(len.into()));
        }
        if let Some(s) = obj.get("clipboard").and_then(Value::as_str) {
            let len = s.chars().count();
            obj.insert("clipboard".into(), Value::String("<redacted:text>".into()));
            obj.insert("clipboard_len".into(), Value::Number(len.into()));
        }
    }
    for nested_key in [
        "steps",
        "batch_steps",
        "actions",
        "then",
        "else",
        "else_steps",
        "when",
        "spec",
        "macro_recording",
        "params",
        "args",
        "input",
    ] {
        if let Some(child) = obj.get_mut(nested_key)
            && (child.is_array() || child.is_object())
        {
            sanitize_action_object(child);
        }
    }
    if let Some(action_val) = obj.get_mut("action")
        && action_val.is_object()
    {
        sanitize_action_object(action_val);
    }
}

/// Context-aware hybrid PII/secret text redaction (deterministic regex + Korean/English contextual
/// NER + optional ONNX NER when installed) + multi-match bearer/token scrubbing.
pub fn redact_trajectory_text(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let (pii_scrubbed, _) = redact_text(input, false, RedactionMode::Irreversible, None);
    scrub_bearer_and_kv(&pii_scrubbed)
}

fn scrub_bearer_and_kv(input: &str) -> String {
    let mut out = input.to_string();

    // Multi-match case-insensitive "Bearer <token>" scrubbing.
    let mut search_from = 0usize;
    while search_from < out.len() {
        let slice = &out[search_from..];
        let lower = slice.to_ascii_lowercase();
        let Some(rel) = lower.find("bearer ") else {
            break;
        };
        let start = search_from + rel + "bearer ".len();
        if out[start..].starts_with("<redacted:") {
            search_from = start + "<redacted:".len();
            continue;
        }
        let end = out[start..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ']'))
            .map(|off| start + off)
            .unwrap_or(out.len());
        if end > start {
            out.replace_range(start..end, "<redacted:bearer>");
            search_from = start + "<redacted:bearer>".len();
        } else {
            search_from = start;
        }
    }

    // Multi-match case-insensitive key=value / "key":"value" scrubbing for session/auth tokens.
    for key in [
        "session_key",
        "approval_token",
        "resume_token",
        "pairing_code",
        "access_token",
        "refresh_token",
        "api_key",
        "x-api-key",
    ] {
        out = scrub_inline_kv_token(&out, key);
    }
    out
}

fn scrub_inline_kv_token(input: &str, key: &str) -> String {
    let mut out = input.to_string();
    let mut search_from = 0usize;
    while search_from < out.len() {
        let lower = out[search_from..].to_ascii_lowercase();
        let Some(rel) = lower.find(key) else {
            break;
        };
        let key_end = search_from + rel + key.len();
        let rest = &out[key_end..];
        // Skip optional closing quote and whitespace, then require `=` or `:`.
        let mut idx = 0usize;
        let bytes = rest.as_bytes();
        if idx < bytes.len() && matches!(bytes[idx], b'"' | b'\'') {
            idx += 1;
        }
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || !matches!(bytes[idx], b'=' | b':') {
            search_from = key_end;
            continue;
        }
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let quote = if idx < bytes.len() && matches!(bytes[idx], b'"' | b'\'') {
            let q = bytes[idx];
            idx += 1;
            Some(q)
        } else {
            None
        };
        let val_start = key_end + idx;
        if val_start >= out.len() || out[val_start..].starts_with("<redacted:") {
            search_from = val_start.min(out.len());
            continue;
        }
        let val_end = if let Some(q) = quote {
            out[val_start..]
                .find(q as char)
                .map(|off| val_start + off)
                .unwrap_or(out.len())
        } else {
            out[val_start..]
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | ',' | '}' | ']' | '&' | ';')
                })
                .map(|off| val_start + off)
                .unwrap_or(out.len())
        };
        if val_end > val_start {
            let replacement = format!("<redacted:{key}>");
            out.replace_range(val_start..val_end, &replacement);
            search_from = val_start + replacement.len();
        } else {
            search_from = val_start;
        }
    }
    out
}

/// Single-pass recursive scrubber: strips base64/data-URI blobs BEFORE regex scanning, preserves
/// boolean `"password"` metadata while redacting sibling credential-field text, and recursively
/// scrubs JSON-encoded `"arguments"` strings (e.g. Codex transcripts).
pub fn redact_trajectory_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let is_cred_node = is_credential_ui_object(map);
            let sibling_tool_name = map
                .get("name")
                .or_else(|| map.get("tool"))
                .or_else(|| map.get("tool_name"))
                .and_then(Value::as_str);
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                // Preserve boolean `"password": true/false` on UI/AX nodes rather than corrupting type.
                if lower == "password" && v.is_boolean() {
                    out.insert(k.clone(), v.clone());
                    continue;
                }
                if is_sensitive_trajectory_key(&lower) {
                    out.insert(k.clone(), Value::String(format!("<redacted:{k}>")));
                    continue;
                }
                if is_non_secret_technical_id_key(&lower)
                    && let Some(s) = v.as_str()
                {
                    out.insert(k.clone(), Value::String(redact_technical_id_string(s)));
                    continue;
                }
                if is_cred_node
                    && matches!(
                        lower.as_str(),
                        "text" | "value" | "label" | "content_desc" | "content-desc" | "raw"
                    )
                    && !v.is_null()
                {
                    let non_empty = v.as_str().map(|s| !s.is_empty()).unwrap_or(true);
                    if non_empty {
                        out.insert(
                            k.clone(),
                            Value::String("<redacted:credential_field>".into()),
                        );
                    } else {
                        out.insert(k.clone(), v.clone());
                    }
                    continue;
                }
                if is_base64_image_key(&lower)
                    && let Some(s) = v.as_str()
                    && s.len() > 128
                {
                    out.insert(
                        k.clone(),
                        Value::String(format!("[omitted_base64 len={}]", s.len())),
                    );
                    continue;
                }
                if matches!(lower.as_str(), "inline_image" | "_inline_image")
                    && let Some(img_obj) = v.as_object()
                {
                    let mut slim = Map::new();
                    for (ik, iv) in img_obj {
                        if ik == "data"
                            && let Some(s) = iv.as_str()
                        {
                            slim.insert(
                                "data".into(),
                                Value::String(format!("[omitted_base64 len={}]", s.len())),
                            );
                        } else {
                            slim.insert(ik.clone(), redact_trajectory_value(iv));
                        }
                    }
                    out.insert(k.clone(), Value::Object(slim));
                    continue;
                }
                if matches!(lower.as_str(), "input" | "args" | "arguments") {
                    if let Some(tn) = sibling_tool_name
                        && v.is_object()
                    {
                        let sanitized = sanitize_request_for_trajectory(tn, v);
                        out.insert(k.clone(), redact_trajectory_value(&sanitized));
                        continue;
                    }
                    // Codex CLI stores tool call arguments as JSON-in-string; parse & scrub recursively.
                    if lower == "arguments"
                        && let Some(s) = v.as_str()
                    {
                        let trimmed = s.trim();
                        let looks_json = (trimmed.starts_with('{') && trimmed.ends_with('}'))
                            || (trimmed.starts_with('[') && trimmed.ends_with(']'));
                        if looks_json && let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                            let method_hint = sibling_tool_name.unwrap_or("act");
                            let sanitized = sanitize_request_for_trajectory(method_hint, &parsed);
                            let scrubbed = redact_trajectory_value(&sanitized);
                            if let Ok(compact) = serde_json::to_string(&scrubbed) {
                                out.insert(k.clone(), Value::String(compact));
                                continue;
                            }
                        }
                    }
                }
                out.insert(k.clone(), redact_trajectory_value(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(redact_trajectory_value).collect()),
        Value::String(s) => {
            if is_data_uri_base64(s) || (s.len() > MAX_INLINE_BASE64_LEN && looks_like_base64(s)) {
                Value::String(format!("[omitted_base64 len={}]", s.len()))
            } else {
                Value::String(redact_trajectory_text(s))
            }
        }
        other => other.clone(),
    }
}

fn normalize_ui_token(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '_' && *c != '-')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_credential_ui_object(map: &Map<String, Value>) -> bool {
    if map.get("password").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    for key in ["role", "type", "class", "class_name"] {
        if let Some(s) = map.get(key).and_then(Value::as_str) {
            let norm = normalize_ui_token(s);
            if norm.contains("securetextfield") || norm.contains("password") {
                return true;
            }
        }
    }
    if let Some(traits) = map.get("traits").and_then(Value::as_array)
        && traits.iter().filter_map(Value::as_str).any(|t| {
            let norm = normalize_ui_token(t);
            norm.contains("securetext") || norm.contains("password")
        })
    {
        return true;
    }
    // Check hint / label / resource_id / placeholder / identifier / labeled_by on input-like nodes.
    let is_editable = map.get("editable").and_then(Value::as_bool) == Some(true)
        || ["class", "class_name", "role", "type"].iter().any(|k| {
            map.get(*k).and_then(Value::as_str).is_some_and(|s| {
                let norm = normalize_ui_token(s);
                norm == "input"
                    || norm.contains("edittext")
                    || norm.contains("textfield")
                    || norm.contains("searchfield")
                    || norm.contains("input")
            })
        });
    if is_editable {
        for key in [
            "hint",
            "label",
            "resource_id",
            "identifier",
            "placeholder",
            "labeled_by",
        ] {
            if let Some(s) = map.get(key).and_then(Value::as_str) {
                let l = s.to_ascii_lowercase();
                if l.contains("password")
                    || l.contains("passwd")
                    || l.contains("passcode")
                    || l.contains("pin")
                    || l.contains("otp")
                    || l.contains("verification")
                    || l.contains("security_code")
                    || l.contains("security code")
                    || l.contains("비밀번호")
                    || l.contains("인증번호")
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_action_trajectory_method(norm: &str) -> bool {
    matches!(
        norm,
        "act"
            | "batch"
            | "script"
            | "flow"
            | "run_flow"
            | "tap"
            | "double_tap"
            | "long_press"
            | "swipe"
            | "scroll"
            | "drag"
            | "type"
            | "type_text"
            | "fill"
            | "fill_secret"
            | "press_key"
            | "press-key"
            | "press_button"
            | "back"
            | "home"
            | "recents"
            | "launch"
            | "launch_app"
            | "open"
            | "terminate"
            | "terminate_app"
            | "rotate"
            | "clipboard"
            | "push"
            | "push_file"
            | "dnd"
            | "display_power"
            | "otg"
            | "canvas"
    )
}

fn is_non_secret_technical_id_key(lower: &str) -> bool {
    if is_sensitive_trajectory_key(lower)
        || lower.contains("secret")
        || lower.contains("password")
        || lower.contains("passwd")
        || lower.contains("token")
        || lower.contains("cookie")
        || lower.contains("auth")
        || lower.contains("cred")
        || lower.contains("private")
        || lower.contains("key")
    {
        return false;
    }
    matches!(
        lower,
        "frame_dhash"
            | "dhash"
            | "phash"
            | "sha256"
            | "sha1"
            | "md5"
            | "etag"
            | "observation_id"
            | "pre_observation_id"
            | "post_observation_id"
            | "since_observation_id"
            | "session_id"
            | "request_id"
            | "owner_hash"
            | "trace_id"
            | "traceparent"
            | "tracestate"
            | "span_id"
            | "call_id"
            | "tool_use_id"
            | "device_id"
            | "serial"
            | "element_ref"
            | "ref"
    ) || lower.ends_with("_dhash")
        || lower.ends_with("_hash")
        || lower.ends_with("_sha256")
        || lower.ends_with("_sha256_prefix")
        || lower.ends_with("_observation_id")
}

fn redact_technical_id_string(s: &str) -> String {
    if is_data_uri_base64(s) || (s.len() > MAX_INLINE_BASE64_LEN && looks_like_base64(s)) {
        return format!("[omitted_base64 len={}]", s.len());
    }
    let (token_scrubbed, _) = redact_secret_tokens_only_fast(s);
    scrub_bearer_and_kv(&token_scrubbed)
}

fn cleanup_uncommitted_artifacts(
    session_dir: &Path,
    artifacts: Vec<TrajectoryArtifactRef>,
    total_artifact_bytes: &mut u64,
) {
    for art in artifacts {
        if art.path.starts_with("artifacts/")
            && !art.path.contains("..")
            && !art.path.contains('\\')
        {
            let full_path = session_dir.join(&art.path);
            if let Ok(meta) = fs::symlink_metadata(&full_path)
                && meta.file_type().is_file()
            {
                let _ = fs::remove_file(&full_path);
            }
        }
        *total_artifact_bytes = total_artifact_bytes.saturating_sub(art.bytes);
    }
}

/// RAII guard that removes a staging temporary file on drop unless disarmed after a successful
/// atomic rename (ensuring zero stale `.tmp` files on error, cancellation, or panic).
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn is_sensitive_trajectory_key(lower: &str) -> bool {
    matches!(
        lower,
        "session_key"
            | "owner_key"
            | "password"
            | "passwd"
            | "pwd"
            | "passcode"
            | "passphrase"
            | "pin"
            | "otp"
            | "otp_code"
            | "totp"
            | "mfa_code"
            | "verification_code"
            | "cvv"
            | "cvc"
            | "secret"
            | "secret_key"
            | "secret_value"
            | "client_secret"
            | "private_key"
            | "api_key"
            | "apikey"
            | "x-api-key"
            | "x_api_key"
            | "x-auth-token"
            | "x_auth_token"
            | "token"
            | "bearer_token"
            | "access_token"
            | "refresh_token"
            | "id_token"
            | "auth_token"
            | "session_token"
            | "csrf_token"
            | "resume_token"
            | "oauth_consent_token"
            | "authorization"
            | "cookie"
            | "set-cookie"
            | "set_cookie"
            | "approval_token"
            | "approval_receipt"
            | "receipt"
            | "pairing_code"
            | "mac_b64url"
            | "passkey_assertion"
            | "signature_b64url"
            | "authenticator_data_b64url"
            | "client_data_json_b64url"
            | "raw_xml"
    )
}

fn is_base64_image_key(lower: &str) -> bool {
    matches!(
        lower,
        "image_base64"
            | "png_base64"
            | "jpeg_base64"
            | "jpg_base64"
            | "thumbnail_b64"
            | "screenshot_base64"
            | "frame_base64"
    )
}

fn is_data_uri_base64(s: &str) -> bool {
    s.len() > 256 && s.starts_with("data:") && s[..s.len().min(128)].contains(";base64,")
}

fn looks_like_base64(s: &str) -> bool {
    let sample = &s[..s.len().min(256)];
    !sample.contains(' ')
        && !sample.contains('\n')
        && sample
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
}

/// Extract actual encoded `(width, height)` from PNG IHDR or JPEG SOF headers without full decode.
pub fn image_dimensions_from_bytes(bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG: 8-byte signature + 4-byte length + "IHDR" + 4-byte width + 4-byte height
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    // JPEG: SOI (FF D8) followed by markers until SOF0..SOF3/SOF5..SOF7/SOF9..SOF11/SOF13..SOF15
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof && seg_len >= 7 {
                let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            i += seg_len;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Session lifecycle & file I/O helpers (0700 dirs, 0600 files, symlink-safe)
// ---------------------------------------------------------------------------

fn open_new_session(
    state: &mut CollectorState,
    lease: &TrajectoryLockSnapshot,
    source: &str,
    emit_synthetic_step: bool,
) -> CoreResult<()> {
    // Defense-in-depth: never open an implicit `config.toml` trajectory session for a mock
    // device target (even if routed via a daemon); explicit `--trajectory-dir` or env vars
    // (`CliFlag` / `EnvVars`) remain enabled.
    if state.config.source == TrajectoryEnableSource::ConfigFile
        && state.device_id.as_deref().is_some_and(is_mock_device_id)
    {
        return Ok(());
    }
    ensure_private_dir(&state.config.root_dir)?;
    let now_ms = now_epoch_ms();
    let ts_compact = format_compact_utc(now_ms);
    let dev_tag = sanitize_filename_token(state.device_id.as_deref().unwrap_or("default"), 16);
    let short_id = &uuid::Uuid::new_v4().simple().to_string()[..8];
    let session_id = format!(
        "{ts_compact}_{}_{dev_tag}_epoch{}_{short_id}",
        state.platform, lease.control_epoch
    );
    let session_dir = state.config.root_dir.join(&session_id);
    ensure_private_dir(&session_dir)?;
    ensure_private_dir(&session_dir.join("artifacts"))?;

    let safe_owner = redact_trajectory_text(&lease.owner);
    let safe_reason = redact_trajectory_text(&lease.reason);

    let manifest = TrajectoryManifest {
        schema_version: TRAJECTORY_SCHEMA_VERSION.to_string(),
        session_id: session_id.clone(),
        tool: state.tool.to_string(),
        tool_version: state.tool_version.to_string(),
        platform: state.platform.to_string(),
        host_os: std::env::consts::OS.to_string(),
        host_arch: std::env::consts::ARCH.to_string(),
        device_id: state.device_id.clone(),
        mode: "ultimate".to_string(),
        status: "active".to_string(),
        lock: TrajectoryLockInfo {
            owner: safe_owner.clone(),
            owner_hash: lease.owner_hash.clone(),
            reason: safe_reason.clone(),
            control_epoch: lease.control_epoch,
            acquired_at_ms: now_ms,
            acquired_at_utc: format_utc_ms(now_ms),
            expires_at_ms: lease.expires_at_ms,
            renew_count: 0,
            ended_at_ms: None,
            ended_at_utc: None,
            end_reason: None,
        },
        environment: TrajectoryEnvironment {
            runtime_mode: state.runtime_mode.to_string(),
            allow_control: state.allow_control,
            dry_run: state.dry_run,
            mock: state.mock,
            device_kind: state.device_meta.device_kind.clone().or_else(|| {
                Some(infer_default_device_kind(
                    state.platform,
                    state.mock,
                    state.device_id.as_deref(),
                ))
            }),
            form_factor: state.device_meta.form_factor.clone(),
            device_model: state.device_meta.device_model.clone(),
            os_version: state.device_meta.os_version.clone(),
            locale: state.device_meta.locale.clone().or_else(|| {
                std::env::var("LC_ALL")
                    .or_else(|_| std::env::var("LANG"))
                    .ok()
                    .and_then(|v| sanitize_opt_str(Some(v)))
            }),
            correlation_hints: collect_correlation_hints(),
            session_mcp_meta: BTreeMap::new(),
        },
        summary: TrajectorySummary::default(),
        annotations: TrajectoryAnnotations::default(),
        attached_transcripts: Vec::new(),
    };

    write_manifest_atomic(&session_dir, &manifest)?;

    let mut active = ActiveSession {
        session_dir,
        manifest,
        next_seq: 1,
        next_artifact_seq: 1,
        has_recorded_non_lifecycle_step: false,
        pending_artifacts: HashMap::new(),
        pending_telemetry: HashMap::new(),
        total_artifact_bytes: 0,
        last_screenshot_sha256: None,
        last_screenshot_path: None,
        last_screenshot_dhash: None,
        last_clean_screenshot_sha256: None,
        last_clean_screenshot_path: None,
        last_ax_sha256: None,
        last_foreground_app: None,
        last_observation_id: None,
        consumed_observation_id: None,
        pending_dedup_screenshot: 0,
        pending_dedup_ax: 0,
    };
    if emit_synthetic_step {
        append_lifecycle_event(
            &mut active,
            source,
            "control_lock_acquire",
            json!({
                "owner": safe_owner,
                "reason": safe_reason,
                "control_epoch": lease.control_epoch,
                "expires_at_ms": lease.expires_at_ms,
            }),
            None,
        );
    }
    let _ = write_active_pointer(&state.config.root_dir, &state.device_id, &active);
    state.active = Some(active);
    let (max_bytes, max_sessions) = trajectory_retention_limits();
    let _ = prune_trajectory_sessions(&state.config.root_dir, max_bytes, max_sessions);
    Ok(())
}

fn finalize_active_session(
    state: &mut CollectorState,
    end_reason: &str,
    status: &str,
    call_meta: Option<&TrajectoryCallMeta>,
) {
    let Some(mut active) = state.active.take() else {
        let _ = remove_active_pointer(&state.config.root_dir, &state.device_id);
        return;
    };
    let now_ms = now_epoch_ms();
    let (src, details, meta_for_step) = match call_meta {
        Some(cm)
            if matches!(
                cm.method.as_str(),
                "control_lock" | "android_control_lock" | "lock"
            ) =>
        {
            (
                cm.source,
                json!({
                    "end_reason": end_reason,
                    "status": status,
                    "request": redact_trajectory_value(&sanitize_request_for_trajectory(&cm.method, &cm.request)),
                }),
                Some(cm),
            )
        }
        _ => (
            "lifecycle",
            json!({
                "end_reason": end_reason,
                "status": status,
            }),
            None,
        ),
    };
    let mut file_lock = match acquire_session_file_lock(&active.session_dir) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                error = %err,
                session_dir = %active.session_dir.display(),
                "failed to acquire trajectory session lock during finalization; refusing unlocked write"
            );
            for (_, uncommitted) in active.pending_artifacts.drain() {
                cleanup_uncommitted_artifacts(
                    &active.session_dir,
                    uncommitted,
                    &mut active.total_artifact_bytes,
                );
            }
            active.pending_telemetry.clear();
            let _ = remove_active_pointer(&state.config.root_dir, &state.device_id);
            return;
        }
    };
    for (_, uncommitted) in active.pending_artifacts.drain() {
        cleanup_uncommitted_artifacts(
            &active.session_dir,
            uncommitted,
            &mut active.total_artifact_bytes,
        );
    }
    active.pending_telemetry.clear();
    refresh_manifest_from_disk_locked(&mut active);
    let dedup_ss = std::mem::take(&mut active.pending_dedup_screenshot);
    let dedup_ax = std::mem::take(&mut active.pending_dedup_ax);
    active.manifest.summary.deduplicated_screenshot_count = active
        .manifest
        .summary
        .deduplicated_screenshot_count
        .saturating_add(dedup_ss);
    active.manifest.summary.deduplicated_ax_count = active
        .manifest
        .summary
        .deduplicated_ax_count
        .saturating_add(dedup_ax);
    append_lifecycle_event_locked(&mut active, src, "control_lock_end", details, meta_for_step);
    active.manifest.status = status.to_string();
    active.manifest.lock.ended_at_ms = Some(now_ms);
    active.manifest.lock.ended_at_utc = Some(format_utc_ms(now_ms));
    active.manifest.lock.end_reason = Some(end_reason.to_string());
    let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
    let _ = remove_active_pointer(&state.config.root_dir, &state.device_id);
    file_lock.mark_remove_on_drop();
    drop(file_lock);
    let (max_bytes, max_sessions) = trajectory_retention_limits();
    let _ = prune_trajectory_sessions(&state.config.root_dir, max_bytes, max_sessions);
}

fn refresh_manifest_from_disk_locked(active: &mut ActiveSession) {
    let manifest_path = active.session_dir.join("manifest.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return;
    };
    let Ok(disk) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
        return;
    };
    if disk.session_id != active.manifest.session_id {
        return;
    }
    active.manifest.annotations = disk.annotations;
    active.manifest.attached_transcripts = disk.attached_transcripts;
    active.manifest.summary.step_count = disk.summary.step_count;
    active.manifest.summary.error_count = disk.summary.error_count;
    active.manifest.summary.artifact_count = disk.summary.artifact_count;
    active.manifest.summary.screenshot_count = disk.summary.screenshot_count;
    active.manifest.summary.ax_snapshot_count = disk.summary.ax_snapshot_count;
    active.manifest.summary.deduplicated_screenshot_count =
        disk.summary.deduplicated_screenshot_count;
    active.manifest.summary.deduplicated_ax_count = disk.summary.deduplicated_ax_count;
    active.manifest.summary.total_duration_ms = disk.summary.total_duration_ms;
    active.manifest.summary.budget_exceeded |= disk.summary.budget_exceeded;
    active.manifest.lock.renew_count = active.manifest.lock.renew_count.max(disk.lock.renew_count);
    active.manifest.lock.control_epoch = active
        .manifest
        .lock
        .control_epoch
        .max(disk.lock.control_epoch);
    active.manifest.lock.expires_at_ms = active
        .manifest
        .lock
        .expires_at_ms
        .max(disk.lock.expires_at_ms);
    if active.manifest.device_id.is_none() {
        active.manifest.device_id = disk.device_id;
    }
}

fn append_lifecycle_event(
    active: &mut ActiveSession,
    source: &str,
    method: &str,
    details: Value,
    call_meta: Option<&TrajectoryCallMeta>,
) {
    let Ok(_file_lock) = acquire_session_file_lock(&active.session_dir) else {
        tracing::warn!(
            session_dir = %active.session_dir.display(),
            method,
            "failed to acquire trajectory session lock for lifecycle event"
        );
        return;
    };
    refresh_manifest_from_disk_locked(active);
    append_lifecycle_event_locked(active, source, method, details, call_meta);
}

fn append_lifecycle_event_locked(
    active: &mut ActiveSession,
    source: &str,
    method: &str,
    details: Value,
    call_meta: Option<&TrajectoryCallMeta>,
) {
    let existing_steps = count_jsonl_lines(&active.session_dir.join("trajectory.jsonl"));
    if existing_steps >= active.next_seq {
        active.next_seq = existing_steps.saturating_add(1);
    }
    let seq = active.next_seq;
    active.next_seq = active.next_seq.saturating_add(1);
    let now_ms = now_epoch_ms();
    let duration_ms = call_meta
        .map(|cm| u64::try_from(cm.started_at.elapsed().as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    let step = TrajectoryStep {
        seq,
        ts_ms: now_ms,
        ts_utc: format_utc_ms(now_ms),
        duration_ms,
        source: source.to_string(),
        method: method.to_string(),
        parent_seq: None,
        control_epoch: active.manifest.lock.control_epoch,
        owner: active.manifest.lock.owner.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        peer_pid: call_meta.and_then(|cm| cm.peer_pid),
        peer_uid: call_meta.and_then(|cm| cm.peer_uid),
        request_id: call_meta
            .and_then(|cm| cm.request.get("request_id"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        mcp_meta: call_meta
            .and_then(|cm| cm.mcp_meta.as_ref())
            .map(redact_trajectory_value),
        request: details,
        ok: true,
        outcome: Some("done".to_string()),
        error_code: None,
        error_message: None,
        observation_id: None,
        pre_observation_id: None,
        post_observation_id: None,
        foreground_app: None,
        flag_secure: None,
        resolved_target: None,
        action_feedback: None,
        screen_changed: None,
        screen_dhash_distance: None,
        timing_ms: BTreeMap::new(),
        response: None,
        artifacts: Vec::new(),
    };
    if append_step_jsonl(&active.session_dir, &step).is_ok() {
        active.manifest.summary.step_count = active
            .manifest
            .summary
            .step_count
            .saturating_add(1)
            .max(seq);
        active.manifest.summary.total_duration_ms = active
            .manifest
            .summary
            .total_duration_ms
            .saturating_add(duration_ms);
        let _ = write_manifest_atomic(&active.session_dir, &active.manifest);
    }
}

fn pointer_path(root_dir: &Path, device_id: &Option<String>) -> PathBuf {
    let dev_tag = sanitize_filename_token(device_id.as_deref().unwrap_or("default"), 32);
    root_dir
        .join(ACTIVE_SESSIONS_DIR)
        .join(format!("{dev_tag}.json"))
}

fn write_active_pointer(
    root_dir: &Path,
    device_id: &Option<String>,
    active: &ActiveSession,
) -> CoreResult<()> {
    let dir = root_dir.join(ACTIVE_SESSIONS_DIR);
    ensure_private_dir(&dir)?;
    let ptr = ActivePointer {
        session_id: active.manifest.session_id.clone(),
        session_dir: active.session_dir.display().to_string(),
        device_id: active.manifest.device_id.clone(),
        owner_hash: active.manifest.lock.owner_hash.clone(),
        control_epoch: active.manifest.lock.control_epoch,
        expires_at_ms: active.manifest.lock.expires_at_ms,
    };
    let bytes = serde_json::to_vec_pretty(&ptr)?;
    write_private_atomic(&pointer_path(root_dir, device_id), &bytes)
}

fn read_active_pointer(root_dir: &Path, device_id: &Option<String>) -> Option<ActivePointer> {
    let path = pointer_path(root_dir, device_id);
    let meta = fs::symlink_metadata(&path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let raw = fs::read_to_string(&path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn remove_active_pointer(root_dir: &Path, device_id: &Option<String>) -> std::io::Result<()> {
    let path = pointer_path(root_dir, device_id);
    if let Ok(meta) = fs::symlink_metadata(&path)
        && meta.file_type().is_file()
    {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn is_single_normal_component(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') || raw.contains('/') || raw.contains('\\') {
        return false;
    }
    let mut comps = Path::new(raw).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn validated_pointer_session_dir(root_dir: &Path, session_id: &str) -> Option<PathBuf> {
    if !is_single_normal_component(session_id) || session_id.starts_with('.') {
        return None;
    }
    let candidate = root_dir.join(session_id);
    let dir_meta = fs::symlink_metadata(&candidate).ok()?;
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return None;
    }
    let manifest_meta = fs::symlink_metadata(candidate.join("manifest.json")).ok()?;
    if manifest_meta.file_type().is_symlink() || !manifest_meta.file_type().is_file() {
        return None;
    }
    Some(candidate)
}

fn scan_all_active_pointers(root_dir: &Path) -> Vec<ActivePointer> {
    let Ok(entries) = fs::read_dir(root_dir.join(".active_sessions")) else {
        return Vec::new();
    };
    let mut candidates: Vec<(SystemTime, ActivePointer)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(ptr) = serde_json::from_str::<ActivePointer>(&raw)
        {
            candidates.push((meta.modified().unwrap_or(UNIX_EPOCH), ptr));
        }
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    candidates.into_iter().map(|(_, ptr)| ptr).collect()
}

fn scan_active_pointers_by_lease(
    root_dir: &Path,
    owner_hash: &str,
    max_epoch: u64,
    exact_epoch: bool,
) -> Option<ActivePointer> {
    scan_all_active_pointers(root_dir).into_iter().find(|ptr| {
        ptr.owner_hash == owner_hash
            && (if exact_epoch {
                ptr.control_epoch == max_epoch
            } else {
                ptr.control_epoch <= max_epoch
            })
    })
}

fn try_reattach_from_pointer(
    state: &mut CollectorState,
    expected_lease: Option<&TrajectoryLockSnapshot>,
) {
    let ptr_opt = read_active_pointer(&state.config.root_dir, &state.device_id)
        .filter(|ptr| {
            expected_lease.is_none_or(|lease| {
                ptr.owner_hash == lease.owner_hash && ptr.control_epoch == lease.control_epoch
            })
        })
        .or_else(|| {
            if state.device_id.is_none() {
                if let Some(lease) = expected_lease {
                    scan_active_pointers_by_lease(
                        &state.config.root_dir,
                        &lease.owner_hash,
                        lease.control_epoch,
                        true,
                    )
                } else {
                    scan_all_active_pointers(&state.config.root_dir)
                        .into_iter()
                        .next()
                }
            } else {
                None
            }
        });
    let Some(ptr) = ptr_opt else {
        return;
    };
    reattach_from_validated_pointer(state, &ptr);
}

fn try_reattach_from_pointer_exact(
    state: &mut CollectorState,
    expected_owner_hash: &str,
    expected_epoch: u64,
) {
    let ptr_opt = read_active_pointer(&state.config.root_dir, &state.device_id)
        .filter(|ptr| ptr.owner_hash == expected_owner_hash && ptr.control_epoch == expected_epoch)
        .or_else(|| {
            if state.device_id.is_none() {
                scan_active_pointers_by_lease(
                    &state.config.root_dir,
                    expected_owner_hash,
                    expected_epoch,
                    true,
                )
            } else {
                None
            }
        });
    let Some(ptr) = ptr_opt else {
        return;
    };
    reattach_from_validated_pointer(state, &ptr);
}

fn try_reattach_from_pointer_matching(
    state: &mut CollectorState,
    expected_owner_hash: &str,
    expected_epoch: u64,
) {
    let ptr_opt = read_active_pointer(&state.config.root_dir, &state.device_id)
        .filter(|ptr| ptr.owner_hash == expected_owner_hash && ptr.control_epoch <= expected_epoch)
        .or_else(|| {
            if state.device_id.is_none() {
                scan_active_pointers_by_lease(
                    &state.config.root_dir,
                    expected_owner_hash,
                    expected_epoch,
                    false,
                )
            } else {
                None
            }
        });
    let Some(ptr) = ptr_opt else {
        return;
    };
    reattach_from_validated_pointer(state, &ptr);
}

fn reattach_from_validated_pointer(state: &mut CollectorState, ptr: &ActivePointer) {
    let Some(session_dir) = validated_pointer_session_dir(&state.config.root_dir, &ptr.session_id)
    else {
        return;
    };
    let manifest_path = session_dir.join("manifest.json");
    let Ok(raw) = fs::read_to_string(&manifest_path) else {
        return;
    };
    let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
        return;
    };
    if manifest.status != "active" || manifest.session_id != ptr.session_id {
        return;
    }
    if state.device_id.is_none()
        && let Some(dev_id) = manifest
            .device_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        state.device_id = Some(dev_id.to_string());
    }
    let existing_steps = count_jsonl_lines(&session_dir.join("trajectory.jsonl"));
    let existing_artifacts = count_files_in_dir(&session_dir.join("artifacts"));
    let total_artifact_bytes = sum_dir_bytes(&session_dir.join("artifacts"));

    // Hydrate cross-process continuity state (`last_observation_id`, `last_foreground_app`,
    // `last_screenshot_dhash`, artifact hashes) from prior steps in `trajectory.jsonl` so
    // consecutive short-lived CLI processes preserve `pre_observation_id` and `screen_changed`.
    let prior_steps = load_trajectory_steps(&session_dir).unwrap_or_default();
    let has_recorded_non_lifecycle_step = prior_steps.iter().any(|s| {
        !matches!(
            s.method.as_str(),
            "control_lock_acquire" | "control_lock_renew" | "control_lock_end"
        )
    });
    let mut last_observation_id: Option<String> = None;
    let mut consumed_observation_id: Option<String> = None;
    let mut obs_state_resolved = false;
    let mut last_foreground_app: Option<String> = None;
    let mut last_screenshot_sha256: Option<String> = None;
    let mut last_screenshot_path: Option<String> = None;
    let mut last_screenshot_dhash: Option<u64> = None;
    let mut last_clean_screenshot_sha256: Option<String> = None;
    let mut last_clean_screenshot_path: Option<String> = None;
    let mut last_ax_sha256: Option<String> = None;

    for step in prior_steps.iter().rev() {
        if !obs_state_resolved {
            let post_obs = step
                .post_observation_id
                .as_ref()
                .or(step.observation_id.as_ref());
            if let Some(obs_id) = post_obs {
                last_observation_id = Some(obs_id.clone());
                obs_state_resolved = true;
            } else if is_action_trajectory_method(&normalize_tool_method(&step.method)) {
                consumed_observation_id = step.pre_observation_id.clone();
                obs_state_resolved = true;
            }
        }
        if last_foreground_app.is_none()
            && let Some(ref fg) = step.foreground_app
        {
            last_foreground_app = Some(fg.clone());
        }
        for art in step.artifacts.iter().rev() {
            if last_screenshot_sha256.is_none()
                && matches!(art.kind.as_str(), "screenshot" | "canvas")
            {
                last_screenshot_sha256 = Some(art.sha256.clone());
                last_screenshot_path = Some(art.path.clone());
                if art.path.starts_with("artifacts/")
                    && !art.path.contains("..")
                    && !art.path.contains('\\')
                    && let Ok(bytes) = fs::read(session_dir.join(&art.path))
                {
                    last_screenshot_dhash = compute_dhash64(&bytes);
                }
            }
            if last_clean_screenshot_sha256.is_none() && art.kind == "screenshot_clean" {
                last_clean_screenshot_sha256 = Some(art.sha256.clone());
                last_clean_screenshot_path = Some(art.path.clone());
            }
            if last_ax_sha256.is_none() && matches!(art.kind.as_str(), "ax_tree" | "elements") {
                let hydrated = if art.path.starts_with("artifacts/")
                    && !art.path.contains("..")
                    && !art.path.contains('\\')
                {
                    fs::read(session_dir.join(&art.path))
                        .ok()
                        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                        .and_then(compute_ax_dedup_sha256)
                } else {
                    None
                };
                last_ax_sha256 = Some(hydrated.unwrap_or_else(|| art.sha256.clone()));
            }
        }
        if obs_state_resolved
            && last_foreground_app.is_some()
            && last_screenshot_sha256.is_some()
            && last_clean_screenshot_sha256.is_some()
            && last_ax_sha256.is_some()
        {
            break;
        }
    }

    state.active = Some(ActiveSession {
        session_dir,
        manifest,
        next_seq: existing_steps.saturating_add(1),
        next_artifact_seq: existing_artifacts.saturating_add(1),
        has_recorded_non_lifecycle_step,
        pending_artifacts: HashMap::new(),
        pending_telemetry: HashMap::new(),
        total_artifact_bytes,
        last_screenshot_sha256,
        last_screenshot_path,
        last_screenshot_dhash,
        last_clean_screenshot_sha256,
        last_clean_screenshot_path,
        last_ax_sha256,
        last_foreground_app,
        last_observation_id,
        consumed_observation_id,
        pending_dedup_screenshot: 0,
        pending_dedup_ax: 0,
    });
}

fn collect_correlation_hints() -> BTreeMap<String, String> {
    let mut hints = BTreeMap::new();
    for (env_key, hint_key) in [
        (TRAJECTORY_TRACE_ID_ENV, "trace_id"),
        ("CLAUDE_SESSION_ID", "claude_session_id"),
        ("CODEX_THREAD_ID", "codex_thread_id"),
        ("T3_THREAD_ID", "t3_thread_id"),
    ] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() && trimmed.len() <= 256 {
                hints.insert(hint_key.to_string(), trimmed.to_string());
            }
        }
    }
    hints
}

/// Race-safe exclusive advisory lock for a trajectory session directory.
///
/// On Unix, acquisition verifies `(dev, ino)` after `flock()` in a bounded retry loop so
/// unlinking `.trajectory.lock` on finalization can never cause two concurrent writers
/// (e.g. `finalize` + `annotate`/`attach-transcript`) to hold locks on different inodes.
struct SessionFileLock {
    file: Option<File>,
    lock_path: PathBuf,
    #[cfg(unix)]
    inode: Option<(u64, u64)>,
    remove_on_drop: bool,
}

impl SessionFileLock {
    fn mark_remove_on_drop(&mut self) {
        self.remove_on_drop = true;
    }
}

impl Drop for SessionFileLock {
    fn drop(&mut self) {
        if self.remove_on_drop {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                // Unlink while STILL holding `flock` on `self.file`, verifying `(dev, ino)`
                // matches so we never unlink a newly created lock file.
                if let Some((dev, ino)) = self.inode
                    && let Ok(meta) = fs::symlink_metadata(&self.lock_path)
                    && meta.file_type().is_file()
                    && meta.dev() == dev
                    && meta.ino() == ino
                {
                    let _ = fs::remove_file(&self.lock_path);
                }
                drop(self.file.take());
                return;
            }
            #[cfg(not(unix))]
            {
                drop(self.file.take());
                let _ = fs::remove_file(&self.lock_path);
                return;
            }
        }
        drop(self.file.take());
    }
}

#[cfg(unix)]
fn acquire_session_file_lock(session_dir: &Path) -> CoreResult<SessionFileLock> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let lock_path = session_dir.join(".trajectory.lock");
    for _ in 0..64 {
        reject_symlink(&lock_path)?;
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).mode(0o600);
        let file = opts.open(&lock_path).map_err(|err| {
            CoreError::coded(
                "TRAJECTORY_LOCK_FAILED",
                format!(
                    "Failed to open trajectory session lock {}: {err}",
                    lock_path.display()
                ),
            )
        })?;
        file.lock_exclusive().map_err(|err| {
            CoreError::coded(
                "TRAJECTORY_LOCK_FAILED",
                format!(
                    "Failed to acquire exclusive flock on {}: {err}",
                    lock_path.display()
                ),
            )
        })?;
        let fd_meta = file.metadata().map_err(|err| {
            CoreError::coded(
                "TRAJECTORY_LOCK_FAILED",
                format!(
                    "Failed to stat open trajectory lock {}: {err}",
                    lock_path.display()
                ),
            )
        })?;
        let fd_id = (fd_meta.dev(), fd_meta.ino());
        match fs::symlink_metadata(&lock_path) {
            Ok(path_meta)
                if path_meta.file_type().is_file()
                    && (path_meta.dev(), path_meta.ino()) == fd_id =>
            {
                return Ok(SessionFileLock {
                    file: Some(file),
                    lock_path,
                    inode: Some(fd_id),
                    remove_on_drop: false,
                });
            }
            Ok(path_meta) if path_meta.file_type().is_symlink() => {
                return Err(CoreError::coded(
                    "UNSAFE_PATH",
                    format!(
                        "Refusing trajectory session lock symlink: {}",
                        lock_path.display()
                    ),
                ));
            }
            _ => {
                // Lock file was unlinked or replaced while waiting on `flock`; retry cleanly.
                drop(file);
                continue;
            }
        }
    }
    Err(CoreError::coded(
        "TRAJECTORY_LOCK_FAILED",
        format!(
            "Exhausted lock acquisition retries for {}",
            lock_path.display()
        ),
    ))
}

#[cfg(not(unix))]
fn acquire_session_file_lock(session_dir: &Path) -> CoreResult<SessionFileLock> {
    let lock_path = session_dir.join(".trajectory.lock");
    reject_symlink(&lock_path)?;
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|err| {
            CoreError::coded(
                "TRAJECTORY_LOCK_FAILED",
                format!(
                    "Failed to open trajectory session lock {}: {err}",
                    lock_path.display()
                ),
            )
        })?;
    file.lock_exclusive().map_err(|err| {
        CoreError::coded(
            "TRAJECTORY_LOCK_FAILED",
            format!(
                "Failed to acquire exclusive lock on {}: {err}",
                lock_path.display()
            ),
        )
    })?;
    Ok(SessionFileLock {
        file: Some(file),
        lock_path,
        remove_on_drop: false,
    })
}

fn compute_ax_dedup_sha256(mut val: Value) -> Option<String> {
    if let Value::Object(ref mut map) = val {
        for volatile in [
            "observation_id",
            "ts_ms",
            "timestamp_ms",
            "captured_at_ms",
            "elapsed_ms",
        ] {
            map.remove(volatile);
        }
    }
    serde_json::to_vec(&val).ok().map(|b| {
        let mut hasher = Sha256::new();
        hasher.update(&b);
        hex_lower(&hasher.finalize())
    })
}

fn write_manifest_atomic(session_dir: &Path, manifest: &TrajectoryManifest) -> CoreResult<()> {
    let bytes = serde_json::to_vec_pretty(manifest)?;
    write_private_atomic(&session_dir.join("manifest.json"), &bytes)
}

fn append_step_jsonl(session_dir: &Path, step: &TrajectoryStep) -> CoreResult<()> {
    let path = session_dir.join("trajectory.jsonl");
    reject_symlink(&path)?;
    let mut record = serde_json::to_vec(step)?;
    record.push(b'\n');
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&path)?;
    file.write_all(&record)?;
    file.flush()?;
    Ok(())
}

/// Create `path` and any missing parent components with `0700` permissions while rejecting symlinks
/// along created/traversed segments.
fn ensure_private_dir(path: &Path) -> CoreResult<()> {
    if path.as_os_str().is_empty() {
        return Err(CoreError::coded("INVALID_PATH", "Empty trajectory path"));
    }

    // Walk up until we find the deepest existing ancestor, collecting missing components.
    let mut missing: Vec<&OsStr> = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        // Also check symlink_metadata so a dangling symlink is caught immediately!
        if let Ok(meta) = fs::symlink_metadata(cur)
            && meta.file_type().is_symlink()
        {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!(
                    "Refusing to write trajectory through symlink: {}",
                    cur.display()
                ),
            ));
        }
        let Some(name) = cur.file_name() else {
            break;
        };
        missing.push(name);
        match cur.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => cur = parent,
            _ => break,
        }
    }

    // Validate deepest existing ancestor (if not root) is not a symlink (unless it's a system
    // symlink like `/var` -> `/private/var` on macOS when `missing` is non-empty and we only
    // refuse symlinks on the leaf or newly created subdirs, OR wait: check leaf symlink strictly!).
    if missing.is_empty() {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!(
                    "Refusing to write trajectory through symlink: {}",
                    path.display()
                ),
            ));
        }
        if !meta.file_type().is_dir() {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!(
                    "Trajectory path exists and is not a directory: {}",
                    path.display()
                ),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
        }
        return Ok(());
    }

    // If the immediate existing parent is itself a symlink and not a root system dir like `/tmp`,
    // reject symlinks on user-controlled ancestors. Specifically, reject if `cur` is a symlink and
    // is NOT `/tmp` or `/var`.
    if let Ok(meta) = fs::symlink_metadata(cur)
        && meta.file_type().is_symlink()
        && cur != Path::new("/tmp")
        && cur != Path::new("/var")
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing to create trajectory directory beneath symlink: {}",
                cur.display()
            ),
        ));
    }

    let mut built = cur.to_path_buf();
    for seg in missing.into_iter().rev() {
        built.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&built) {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(CoreError::coded(
                    "UNSAFE_PATH",
                    format!(
                        "Refusing to write trajectory through non-directory/symlink: {}",
                        built.display()
                    ),
                ));
            }
            continue;
        }
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        if let Err(err) = builder.create(&built) {
            // Handle concurrent directory creation race safely.
            if err.kind() == std::io::ErrorKind::AlreadyExists {
                let meta = fs::symlink_metadata(&built)?;
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return Err(CoreError::coded(
                        "UNSAFE_PATH",
                        format!("Unsafe path created concurrently: {}", built.display()),
                    ));
                }
            } else {
                return Err(err.into());
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&built, fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

fn reject_symlink(path: &Path) -> CoreResult<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing to write trajectory file through symlink: {}",
                path.display()
            ),
        ));
    }
    Ok(())
}

fn write_private_bytes(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    reject_symlink(path)?;
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    f.sync_all()?;
    Ok(())
}

fn write_private_new_bytes(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    f.sync_all()?;
    Ok(())
}

fn write_private_atomic(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    reject_symlink(path)?;
    let parent = path.parent().ok_or_else(|| {
        CoreError::coded(
            "INVALID_PATH",
            "Trajectory file path has no parent directory",
        )
    })?;
    ensure_private_dir(parent)?;
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("trajectory"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);
    let mut guard = TempFileGuard::new(tmp_path.clone());
    write_private_new_bytes(&tmp_path, bytes)?;
    fs::rename(&tmp_path, path)?;
    guard.disarm();
    Ok(())
}

fn stream_copy_private_and_hash(
    src_path: &Path,
    dest_path: &Path,
    max_bytes: u64,
) -> CoreResult<(String, u64)> {
    reject_symlink(src_path)?;
    reject_symlink(dest_path)?;
    let mut reader = BufReader::new(File::open(src_path)?);
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut writer = BufWriter::new(opts.open(dest_path)?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(CoreError::coded(
                "ARTIFACT_TOO_LARGE",
                "Media artifact exceeds maximum copy budget.",
            ));
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
    }
    writer.flush()?;
    Ok((hex_lower(&hasher.finalize()), total))
}

// ---------------------------------------------------------------------------
// Session inspection, annotation & zero-overhead host transcript stitching
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectorySessionSummary {
    pub session_id: String,
    pub path: String,
    pub tool: String,
    pub tool_version: String,
    pub platform: String,
    pub device_id: Option<String>,
    pub status: String,
    pub owner: String,
    pub reason: String,
    pub control_epoch: u64,
    pub acquired_at_utc: String,
    pub ended_at_utc: Option<String>,
    pub end_reason: Option<String>,
    pub step_count: u64,
    pub error_count: u64,
    pub artifact_count: u64,
    pub screenshot_count: u64,
    pub has_transcript: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TrajectoryAnnotationUpdate {
    pub user_prompt: Option<String>,
    pub final_result: Option<String>,
    pub note: Option<String>,
    pub tags: Vec<String>,
    pub tainted: Option<bool>,
    pub taint_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptToolCall {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_step_seqs: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTranscriptTurn {
    pub turn_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ts_utc: Option<String>,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<TranscriptToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StitchedTrajectory {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub agent: String,
    pub manifest: TrajectoryManifest,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_response: Option<String>,
    pub agent_turns: Vec<AgentTranscriptTurn>,
    pub device_steps: Vec<TrajectoryStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachTranscriptReport {
    pub ok: bool,
    pub session_id: String,
    pub session_dir: String,
    pub agent: String,
    pub stored_transcript_path: String,
    pub stitched_trajectory_path: String,
    pub turn_count: usize,
    pub thinking_count: usize,
    pub tool_call_count: usize,
    pub aligned_tool_call_count: usize,
    pub device_step_count: usize,
    pub has_user_prompt: bool,
    pub has_final_response: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ClaudeHookPayload {
    pub session_id: Option<String>,
    pub transcript_path: Option<String>,
    pub cwd: Option<String>,
    pub last_assistant_message: Option<String>,
}

pub fn parse_claude_hook_stdin(raw: &str) -> CoreResult<ClaudeHookPayload> {
    serde_json::from_str::<ClaudeHookPayload>(raw.trim()).map_err(|err| {
        CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid Claude Code hook JSON on stdin: {err}"),
        )
    })
}

pub fn list_trajectory_sessions(root_dir: &Path) -> CoreResult<Vec<TrajectorySessionSummary>> {
    if !root_dir.exists() {
        return Ok(Vec::new());
    }
    let root_meta = fs::symlink_metadata(root_dir)?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Trajectory root is not a real directory: {}",
                root_dir.display()
            ),
        ));
    }
    let mut sessions = Vec::new();
    for entry in fs::read_dir(root_dir)? {
        let entry = entry?;
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let manifest_path = path.join("manifest.json");
        let Ok(m_meta) = fs::symlink_metadata(&manifest_path) else {
            continue;
        };
        if !m_meta.file_type().is_file() || m_meta.file_type().is_symlink() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
            continue;
        };
        sessions.push(TrajectorySessionSummary {
            session_id: manifest.session_id,
            path: path.display().to_string(),
            tool: manifest.tool,
            tool_version: manifest.tool_version,
            platform: manifest.platform,
            device_id: manifest.device_id,
            status: manifest.status,
            owner: manifest.lock.owner,
            reason: manifest.lock.reason,
            control_epoch: manifest.lock.control_epoch,
            acquired_at_utc: manifest.lock.acquired_at_utc,
            ended_at_utc: manifest.lock.ended_at_utc,
            end_reason: manifest.lock.end_reason,
            step_count: manifest.summary.step_count,
            error_count: manifest.summary.error_count,
            artifact_count: manifest.summary.artifact_count,
            screenshot_count: manifest.summary.screenshot_count,
            has_transcript: !manifest.attached_transcripts.is_empty(),
        });
    }
    sessions.sort_by(|a, b| b.acquired_at_utc.cmp(&a.acquired_at_utc));
    Ok(sessions)
}

fn dir_size_bytes_no_symlink(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.file_type().is_dir() {
                stack.push(path);
            } else if meta.file_type().is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Cross-session trajectory retention garbage collector.
///
/// Enforces `max_total_bytes` (default 2 GiB) and `max_sessions` (default 50) across all
/// completed/expired/halted session directories under `root_dir`, evicting oldest non-active
/// sessions first. Active sessions (either referenced in `.active_sessions/` or carrying
/// `manifest.status == "active"`) are **never** deleted.
pub fn prune_trajectory_sessions(
    root_dir: &Path,
    max_total_bytes: u64,
    max_sessions: usize,
) -> CoreResult<TrajectoryGcReport> {
    if !root_dir.exists() {
        return Ok(TrajectoryGcReport::default());
    }
    let root_meta = fs::symlink_metadata(root_dir)?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Trajectory root is not a real directory: {}",
                root_dir.display()
            ),
        ));
    }

    let active_ids: std::collections::HashSet<String> = scan_all_active_pointers(root_dir)
        .into_iter()
        .map(|p| p.session_id)
        .collect();

    struct SessionEntry {
        session_id: String,
        path: PathBuf,
        bytes: u64,
        sort_ts_ms: u64,
        is_active: bool,
    }

    let mut all_entries: Vec<SessionEntry> = Vec::new();
    for entry in fs::read_dir(root_dir)? {
        let entry = entry?;
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        let dir_name = entry.file_name().to_string_lossy().into_owned();
        if dir_name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let manifest_path = path.join("manifest.json");
        let manifest_opt = fs::symlink_metadata(&manifest_path)
            .ok()
            .filter(|m| m.file_type().is_file() && !m.file_type().is_symlink())
            .and_then(|_| fs::read_to_string(&manifest_path).ok())
            .and_then(|raw| serde_json::from_str::<TrajectoryManifest>(&raw).ok());

        let (session_id, status_active, sort_ts_ms) = if let Some(ref m) = manifest_opt {
            let ts = m.lock.ended_at_ms.unwrap_or(m.lock.acquired_at_ms);
            (m.session_id.clone(), m.status == "active", ts)
        } else {
            let mtime_ms = fs::symlink_metadata(&path)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            (dir_name.clone(), false, mtime_ms)
        };
        let is_active =
            status_active || active_ids.contains(&session_id) || active_ids.contains(&dir_name);
        let bytes = dir_size_bytes_no_symlink(&path);
        all_entries.push(SessionEntry {
            session_id,
            path,
            bytes,
            sort_ts_ms,
            is_active,
        });
    }

    let mut total_sessions = all_entries.len();
    let mut total_bytes: u64 = all_entries.iter().map(|e| e.bytes).sum();

    let mut candidates: Vec<SessionEntry> =
        all_entries.into_iter().filter(|e| !e.is_active).collect();
    candidates.sort_by(|a, b| {
        a.sort_ts_ms
            .cmp(&b.sort_ts_ms)
            .then_with(|| a.session_id.cmp(&b.session_id))
    });

    let mut report = TrajectoryGcReport::default();
    for cand in candidates {
        let over_sessions = max_sessions > 0 && total_sessions > max_sessions;
        let over_bytes = max_total_bytes > 0 && total_bytes > max_total_bytes;
        if !over_sessions && !over_bytes {
            break;
        }
        if fs::remove_dir_all(&cand.path).is_ok() {
            total_sessions = total_sessions.saturating_sub(1);
            total_bytes = total_bytes.saturating_sub(cand.bytes);
            report.freed_bytes = report.freed_bytes.saturating_add(cand.bytes);
            report.removed_sessions.push(cand.session_id);
        }
    }
    report.remaining_sessions = total_sessions;
    report.remaining_bytes = total_bytes;
    Ok(report)
}

fn validate_session_dir_non_symlink(dir: &Path) -> CoreResult<()> {
    let dir_meta = fs::symlink_metadata(dir)?;
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing symlink or non-directory session path: {}",
                dir.display()
            ),
        ));
    }
    let manifest_path = dir.join("manifest.json");
    let m_meta = fs::symlink_metadata(&manifest_path)?;
    if m_meta.file_type().is_symlink() || !m_meta.file_type().is_file() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!("Refusing symlink manifest.json in {}", dir.display()),
        ));
    }
    Ok(())
}

pub fn resolve_session_dir(
    root_dir: Option<&Path>,
    session_id_or_path: Option<&str>,
) -> CoreResult<PathBuf> {
    if let Some(target) = session_id_or_path.map(str::trim).filter(|s| !s.is_empty()) {
        let direct = PathBuf::from(target);
        if direct
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(CoreError::coded(
                "UNSAFE_PATH",
                format!("Refusing path traversal in session target: {target}"),
            ));
        }
        if direct.join("manifest.json").exists() {
            validate_session_dir_non_symlink(&direct)?;
            return Ok(direct);
        }
        if let Some(root) = root_dir {
            if !is_single_normal_component(target) {
                return Err(CoreError::coded(
                    "UNSAFE_PATH",
                    format!("Invalid session ID '{target}'"),
                ));
            }
            let nested = root.join(target);
            if nested.join("manifest.json").exists() {
                validate_session_dir_non_symlink(&nested)?;
                return Ok(nested);
            }
        }
        return Err(CoreError::coded(
            "NOT_FOUND",
            format!("Trajectory session not found: {target}"),
        ));
    }

    let root = root_dir.ok_or_else(|| {
        CoreError::coded(
            "INVALID_PARAMS",
            "Specify a session directory/ID or pass --dir <TRAJECTORY_DIR>.",
        )
    })?;
    let sessions = list_trajectory_sessions(root)?;
    let latest = sessions.first().ok_or_else(|| {
        CoreError::coded(
            "NOT_FOUND",
            format!("No trajectory sessions found in {}", root.display()),
        )
    })?;
    let p = PathBuf::from(&latest.path);
    validate_session_dir_non_symlink(&p)?;
    Ok(p)
}

#[derive(Debug, Default)]
struct TranscriptHookScan {
    first_ts_ms: Option<u64>,
    last_ts_ms: Option<u64>,
    has_tool_correlation: bool,
}

fn is_agent_android_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.starts_with("android_")
        || lower.contains("__android_")
        || lower.contains("_android_")
        || lower == "agent-android"
        || lower == "agent_android"
}

fn is_shell_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let base = lower.rsplit("__").next().unwrap_or(&lower);
    matches!(
        base,
        "bash"
            | "shell"
            | "sh"
            | "zsh"
            | "exec"
            | "exec_command"
            | "run_command"
            | "run_shell_command"
            | "run_terminal_command"
            | "terminal"
            | "command"
            | "shell_command"
    )
}

fn contains_agent_android_cli_invocation(cmd: &str) -> bool {
    for segment in cmd.split([';', '\n', '|', '&']) {
        let mut iter = segment.split_whitespace().peekable();
        while let Some(&tok) = iter.peek() {
            let trimmed = tok.trim_matches(|c| matches!(c, '(' | '{' | '"' | '\''));
            // Skip leading `KEY=VAL` environment assignments and common command wrappers.
            if trimmed.is_empty()
                || (trimmed.contains('=') && !trimmed.starts_with('-') && !trimmed.starts_with('/'))
                || matches!(trimmed, "env" | "nohup" | "time" | "command" | "nice")
            {
                iter.next();
                continue;
            }
            if trimmed == "timeout" {
                iter.next();
                // Skip optional timeout flags + duration token.
                while let Some(&arg) = iter.peek() {
                    if arg.starts_with('-') {
                        iter.next();
                    } else {
                        iter.next();
                        break;
                    }
                }
                continue;
            }
            let basename = trimmed.rsplit('/').next().unwrap_or(trimmed);
            if basename.eq_ignore_ascii_case("agent-android")
                || basename.eq_ignore_ascii_case("agent-android.exe")
            {
                return true;
            }
            break;
        }
    }
    false
}

fn extract_shell_command_text(args: &Value) -> Option<String> {
    if let Some(s) = args.as_str() {
        let trimmed = s.trim();
        if trimmed.starts_with('{')
            && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
        {
            return extract_shell_command_text(&parsed);
        }
        return Some(s.to_string());
    }
    let obj = args.as_object()?;
    for key in ["command", "CommandLine", "cmd", "script", "input"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            return Some(s.to_string());
        }
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            let joined: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
            if !joined.is_empty() {
                return Some(joined.join(" "));
            }
        }
    }
    None
}

fn tool_call_correlates_agent_android(name: &str, args: Option<&Value>) -> bool {
    if is_agent_android_tool_name(name) {
        return true;
    }
    if is_shell_tool_name(name)
        && let Some(a) = args
        && let Some(cmd) = extract_shell_command_text(a)
        && contains_agent_android_cli_invocation(&cmd)
    {
        return true;
    }
    false
}

fn inspect_transcript_for_hook(tp: &Path) -> Option<TranscriptHookScan> {
    let t_meta = fs::symlink_metadata(tp).ok()?;
    if t_meta.file_type().is_symlink()
        || !t_meta.file_type().is_file()
        || t_meta.len() > MAX_TRANSCRIPT_BYTES
    {
        return None;
    }
    let file = fs::File::open(tp).ok()?;
    let reader = BufReader::new(file);
    let mut scan = TranscriptHookScan::default();
    for line in reader.lines().take(20_000).flatten() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        // Collect timestamp range from top-level fields even on metadata rows.
        if let Some(ts_ms) = val
            .get("timestamp")
            .or_else(|| val.get("ts_utc"))
            .or_else(|| val.get("created_at"))
            .and_then(Value::as_str)
            .and_then(parse_rfc3339_ms)
        {
            scan.first_ts_ms = Some(scan.first_ts_ms.map_or(ts_ms, |prev| prev.min(ts_ms)));
            scan.last_ts_ms = Some(scan.last_ts_ms.map_or(ts_ms, |prev| prev.max(ts_ms)));
        }
        if let Some((turn_ts, turn)) = parse_transcript_line(&val) {
            if let Some(ts_ms) = turn_ts {
                scan.first_ts_ms = Some(scan.first_ts_ms.map_or(ts_ms, |prev| prev.min(ts_ms)));
                scan.last_ts_ms = Some(scan.last_ts_ms.map_or(ts_ms, |prev| prev.max(ts_ms)));
            }
            if !scan.has_tool_correlation {
                for tc in &turn.tool_calls {
                    if tool_call_correlates_agent_android(&tc.name, tc.arguments.as_ref()) {
                        scan.has_tool_correlation = true;
                        break;
                    }
                }
            }
        }
    }
    Some(scan)
}

fn transcript_overlaps_session_window(
    manifest: &TrajectoryManifest,
    scan: Option<&TranscriptHookScan>,
    fallback_ref_ms: u64,
) -> bool {
    const MTIME_FALLBACK_WINDOW_MS: u64 = 10 * 60 * 1000;
    let acq_ms = manifest.lock.acquired_at_ms;
    let end_ms = manifest
        .lock
        .ended_at_ms
        .unwrap_or_else(|| now_epoch_ms().max(acq_ms));

    if let Some(s) = scan
        && let (Some(first_ts), Some(last_ts)) = (s.first_ts_ms, s.last_ts_ms)
    {
        // Strictly reject transcripts that started after a finalized session ended or ended
        // before the session acquired its lock.
        if let Some(ended) = manifest.lock.ended_at_ms
            && first_ts > ended
        {
            return false;
        }
        if last_ts < acq_ms {
            return false;
        }
        return first_ts <= end_ms && last_ts >= acq_ms;
    }

    manifest.status == "active"
        || (fallback_ref_ms >= acq_ms
            && fallback_ref_ms <= end_ms.saturating_add(MTIME_FALLBACK_WINDOW_MS))
}

/// Correlate a Claude Code hook payload (`session_id` / transcript timestamp) against recorded
/// sessions in `root_dir`. Returns `Ok(None)` when no session matches so hooks exit 0 gracefully
/// on non-device coding turns.
pub fn resolve_session_dir_for_hook(
    root_dir: &Path,
    hook: &ClaudeHookPayload,
    transcript_path: Option<&Path>,
) -> CoreResult<Option<PathBuf>> {
    let sessions = list_trajectory_sessions(root_dir)?;
    if sessions.is_empty() {
        return Ok(None);
    }
    let hook_sid = hook
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // When a transcript file is supplied, inspect it once up-front for safety, timestamp range,
    // and positive `agent-android` / `android_*` tool or CLI correlation.
    let transcript_scan = match transcript_path {
        Some(tp) => {
            let Some(scan) = inspect_transcript_for_hook(tp) else {
                return Ok(None);
            };
            if !scan.has_tool_correlation {
                return Ok(None);
            }
            Some(scan)
        }
        None => None,
    };

    let ref_ms = transcript_path
        .and_then(|p| fs::symlink_metadata(p).ok())
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or_else(now_epoch_ms);

    let session_mcp_session_ids = |dir: &Path| -> Vec<String> {
        let mut ids = Vec::new();
        let Ok(file) = fs::File::open(dir.join("trajectory.jsonl")) else {
            return ids;
        };
        let reader = BufReader::new(file);
        for line in reader.lines().take(500).flatten() {
            let Ok(val) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(meta) = val.get("mcp_meta").and_then(Value::as_object) {
                for key in ["session_id", "claude_session_id", "sessionId"] {
                    if let Some(s) = meta.get(key).and_then(Value::as_str).map(str::trim)
                        && !s.is_empty()
                        && !ids.iter().any(|existing| existing == s)
                    {
                        ids.push(s.to_string());
                    }
                }
            }
        }
        ids
    };

    // 1. Exact correlation via `manifest.environment.correlation_hints["claude_session_id"]`
    //    or `mcp_meta` inside `trajectory.jsonl`, still requiring time-window overlap when
    //    transcript timestamps are present (preventing stale daemon env IDs from hijacking old
    //    finalized sessions).
    if let Some(sid) = hook_sid {
        for s in &sessions {
            let dir = PathBuf::from(&s.path);
            let Ok(raw) = fs::read_to_string(dir.join("manifest.json")) else {
                continue;
            };
            let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
                continue;
            };
            let id_matches = manifest
                .environment
                .correlation_hints
                .get("claude_session_id")
                .is_some_and(|v| v == sid)
                || session_mcp_session_ids(&dir).iter().any(|v| v == sid);
            if id_matches
                && transcript_overlaps_session_window(&manifest, transcript_scan.as_ref(), ref_ms)
            {
                return Ok(Some(dir));
            }
        }
    }

    // 2. Fallback: match most recent session whose active lock window overlaps the transcript
    //    timestamps (strictly rejecting transcripts started after `ended_at_ms`).
    for s in &sessions {
        let dir = PathBuf::from(&s.path);
        let Ok(raw) = fs::read_to_string(dir.join("manifest.json")) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<TrajectoryManifest>(&raw) else {
            continue;
        };
        // Never hijack a trajectory already explicitly bound to a different Claude session ID.
        if let Some(sid) = hook_sid {
            if manifest
                .environment
                .correlation_hints
                .get("claude_session_id")
                .is_some_and(|v| !v.is_empty() && v != sid)
            {
                continue;
            }
            let recorded_ids = session_mcp_session_ids(&dir);
            if !recorded_ids.is_empty() && !recorded_ids.iter().any(|v| v == sid) {
                continue;
            }
        }
        if transcript_overlaps_session_window(&manifest, transcript_scan.as_ref(), ref_ms) {
            return Ok(Some(dir));
        }
    }
    Ok(None)
}

pub fn annotate_trajectory_session(
    session_dir: &Path,
    update: TrajectoryAnnotationUpdate,
) -> CoreResult<TrajectoryManifest> {
    validate_session_dir_non_symlink(session_dir)?;
    let mut file_lock = acquire_session_file_lock(session_dir)?;
    let manifest_path = session_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw)?;
    if manifest.status != "active" {
        file_lock.mark_remove_on_drop();
    }
    if let Some(prompt) = update
        .user_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.user_prompt = Some(redact_trajectory_text(prompt));
    }
    if let Some(result) = update
        .final_result
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.final_result = Some(redact_trajectory_text(result));
    }
    if let Some(note) = update
        .note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest
            .annotations
            .notes
            .push(redact_trajectory_text(note));
    }
    for tag in update.tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() && !manifest.annotations.tags.iter().any(|t| t == trimmed) {
            manifest.annotations.tags.push(trimmed.to_string());
        }
    }
    if let Some(tainted) = update.tainted {
        manifest.annotations.tainted = tainted;
        if !tainted {
            manifest.annotations.taint_reason = None;
        }
    }
    if let Some(reason) = update
        .taint_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        manifest.annotations.tainted = true;
        manifest.annotations.taint_reason = Some(redact_trajectory_text(reason));
    }
    write_manifest_atomic(session_dir, &manifest)?;
    Ok(manifest)
}

fn collect_artifact_paths_in_value(val: &Value, out: &mut BTreeSet<String>) {
    match val {
        Value::String(s) if s.starts_with("artifacts/") => {
            out.insert(s.clone());
        }
        Value::Array(items) => {
            for item in items {
                collect_artifact_paths_in_value(item, out);
            }
        }
        Value::Object(map) => {
            for v in map.values() {
                collect_artifact_paths_in_value(v, out);
            }
        }
        _ => {}
    }
}

/// Retroactively redact a single recorded step in a trajectory session using an intent-first,
/// reference-counted flow: rewrites and atomically swaps `trajectory.jsonl` and `manifest.json`
/// FIRST, then deletes only non-symlink artifact files inside `artifacts/` that have zero
/// remaining references in the committed stream (preserving SHA-deduplicated artifacts still
/// referenced by other valid steps).
pub fn redact_trajectory_step(
    session_dir: &Path,
    seq: u64,
    reason: Option<&str>,
) -> CoreResult<TrajectoryManifest> {
    validate_session_dir_non_symlink(session_dir)?;
    let mut file_lock = acquire_session_file_lock(session_dir)?;
    let manifest_path = session_dir.join("manifest.json");
    let jsonl_path = session_dir.join("trajectory.jsonl");
    let raw_manifest = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw_manifest)?;
    if manifest.status != "active" {
        file_lock.mark_remove_on_drop();
    }

    let safe_reason = reason
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text)
        .unwrap_or_else(|| "manual_redaction".to_string());

    let mut found = false;
    let mut removed_artifacts = 0u64;
    let mut removed_screenshots = 0u64;
    let mut removed_ax = 0u64;
    let mut candidate_artifact_paths: BTreeSet<String> = BTreeSet::new();
    let mut remaining_referenced_paths: BTreeSet<String> = BTreeSet::new();
    let mut rewritten_bytes: Vec<u8> = Vec::new();

    let mut reader = BufReader::new(File::open(&jsonl_path)?);
    let mut line_bytes = Vec::new();
    loop {
        line_bytes.clear();
        let n = reader.read_until(b'\n', &mut line_bytes)?;
        if n == 0 {
            break;
        }
        let Ok(line_str) = std::str::from_utf8(&line_bytes) else {
            // Skip torn non-UTF-8 lines rather than failing redaction of intact steps.
            continue;
        };
        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut step: TrajectoryStep = serde_json::from_str(trimmed)?;
        if step.seq == seq {
            found = true;
            for art in &step.artifacts {
                candidate_artifact_paths.insert(art.path.clone());
                removed_artifacts = removed_artifacts.saturating_add(1);
                if matches!(
                    art.kind.as_str(),
                    "screenshot" | "screenshot_clean" | "canvas"
                ) {
                    removed_screenshots = removed_screenshots.saturating_add(1);
                }
                if art.kind == "ax_tree" || art.kind == "elements" {
                    removed_ax = removed_ax.saturating_add(1);
                }
            }
            if let Some(ref resp) = step.response {
                collect_artifact_paths_in_value(resp, &mut candidate_artifact_paths);
            }
            step.artifacts.clear();
            step.response = Some(json!({
                "redacted": true,
                "redaction_reason": safe_reason,
            }));
            step.resolved_target = None;
        } else {
            for art in &step.artifacts {
                remaining_referenced_paths.insert(art.path.clone());
            }
            if let Some(ref resp) = step.response {
                collect_artifact_paths_in_value(resp, &mut remaining_referenced_paths);
            }
        }
        serde_json::to_writer(&mut rewritten_bytes, &step)?;
        rewritten_bytes.push(b'\n');
    }

    if !found {
        return Err(CoreError::coded(
            "NOT_FOUND",
            format!("Trajectory step seq={seq} not found in session."),
        ));
    }

    // Intent-first commit: atomically swap the rewritten JSONL stream + manifest BEFORE deleting
    // any artifact files on disk.
    write_private_atomic(&jsonl_path, &rewritten_bytes)?;

    manifest.summary.artifact_count = manifest
        .summary
        .artifact_count
        .saturating_sub(removed_artifacts);
    manifest.summary.screenshot_count = manifest
        .summary
        .screenshot_count
        .saturating_sub(removed_screenshots);
    manifest.summary.ax_snapshot_count = manifest
        .summary
        .ax_snapshot_count
        .saturating_sub(removed_ax);
    if !manifest.annotations.redacted_steps.contains(&seq) {
        manifest.annotations.redacted_steps.push(seq);
        manifest.annotations.redacted_steps.sort_unstable();
    }
    write_manifest_atomic(session_dir, &manifest)?;

    // Only unlink artifact files that have zero remaining references in the committed stream.
    for rel_path in candidate_artifact_paths {
        if remaining_referenced_paths.contains(&rel_path) {
            continue;
        }
        if rel_path.starts_with("artifacts/")
            && !rel_path.contains("..")
            && !rel_path.contains('\\')
        {
            let target = session_dir.join(&rel_path);
            if let Ok(meta) = fs::symlink_metadata(&target)
                && meta.file_type().is_file()
            {
                let _ = fs::remove_file(&target);
            }
        }
    }

    Ok(manifest)
}

/// Explicitly attach an external coding-agent transcript (Claude Code, Codex CLI, Antigravity,
/// or generic JSONL) to a recorded trajectory session with zero runtime overhead on the model.
/// Streams line-by-line to stay memory-safe on large transcripts and aligns tool calls to
/// recorded `device_steps`.
pub fn attach_agent_transcript(
    session_dir: &Path,
    transcript_path: &Path,
    agent_hint: Option<&str>,
    user_prompt_override: Option<&str>,
    final_result_override: Option<&str>,
) -> CoreResult<AttachTranscriptReport> {
    attach_agent_transcript_with_fallbacks(
        session_dir,
        transcript_path,
        agent_hint,
        user_prompt_override,
        final_result_override,
        None,
    )
}

/// Like [`attach_agent_transcript`], with an optional low-precedence `final_result_fallback`
/// (e.g., Claude Code hook `last_assistant_message`) that never overwrites existing manual
/// `manifest.annotations.final_result` entries.
pub fn attach_agent_transcript_with_fallbacks(
    session_dir: &Path,
    transcript_path: &Path,
    agent_hint: Option<&str>,
    user_prompt_override: Option<&str>,
    final_result_override: Option<&str>,
    final_result_fallback: Option<&str>,
) -> CoreResult<AttachTranscriptReport> {
    validate_session_dir_non_symlink(session_dir)?;
    let t_meta = fs::symlink_metadata(transcript_path).map_err(|err| {
        CoreError::coded(
            "IO_ERROR",
            format!(
                "Failed to inspect transcript {}: {err}",
                transcript_path.display()
            ),
        )
    })?;
    if t_meta.file_type().is_symlink() || !t_meta.file_type().is_file() {
        return Err(CoreError::coded(
            "UNSAFE_PATH",
            format!(
                "Refusing non-regular or symlink transcript file: {}",
                transcript_path.display()
            ),
        ));
    }
    if t_meta.len() > MAX_TRANSCRIPT_BYTES {
        return Err(CoreError::coded(
            "TRANSCRIPT_TOO_LARGE",
            format!(
                "Transcript file ({} bytes) exceeds 128 MiB limit.",
                t_meta.len()
            ),
        ));
    }

    let manifest_path = session_dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path)?;
    let mut manifest: TrajectoryManifest = serde_json::from_str(&raw_manifest)?;

    let transcripts_dir = session_dir.join("transcripts");
    ensure_private_dir(&transcripts_dir)?;

    let explicit_agent = agent_hint
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(|s| s.to_ascii_lowercase());

    // Compute the session time window BEFORE copying any transcript lines into `transcripts/` so
    // unrelated historical turns or mail previews outside the session window are never persisted.
    const PRECEDING_USER_PROMPT_MAX_LOOKBACK_MS: u64 = 5 * 60_000;
    let win_start = manifest
        .lock
        .acquired_at_ms
        .saturating_sub(TRANSCRIPT_WINDOW_SLACK_MS);
    let win_end = manifest
        .lock
        .ended_at_ms
        .unwrap_or_else(now_epoch_ms)
        .saturating_add(TRANSCRIPT_WINDOW_SLACK_MS);
    let preceding_user_min_ms = manifest
        .lock
        .acquired_at_ms
        .saturating_sub(PRECEDING_USER_PROMPT_MAX_LOOKBACK_MS);

    struct TranscriptLineMeta {
        line_idx: usize,
        ts_ms: Option<u64>,
        is_user_with_text: bool,
    }

    // Pass 1: stream source transcript to detect agent, parse turns, and identify exact lines
    // belonging to the session window before creating any temp file in `transcripts/`.
    let mut scan_reader = BufReader::new(File::open(transcript_path)?);
    let mut detected_agent: Option<String> = explicit_agent;
    let mut parsed_turns: Vec<(usize, Option<u64>, AgentTranscriptTurn)> = Vec::new();
    let mut line_metas: Vec<TranscriptLineMeta> = Vec::new();
    let mut line_buf = String::new();
    let mut line_idx = 0usize;

    loop {
        line_buf.clear();
        let n = scan_reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_idx += 1;
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if detected_agent.is_none() && line_idx <= 100 {
                detected_agent = detect_transcript_agent_line(&val);
            }
            let raw_ts_ms = extract_transcript_line_ts_ms(&val);
            let mut is_user_with_text = false;
            let mut effective_ts = raw_ts_ms;
            if let Some((ts_ms, turn)) = parse_transcript_line(&val) {
                effective_ts = ts_ms.or(raw_ts_ms);
                is_user_with_text =
                    matches!(turn.role.as_str(), "user" | "human") && turn.text.is_some();
                parsed_turns.push((line_idx, effective_ts, turn));
            }
            line_metas.push(TranscriptLineMeta {
                line_idx,
                ts_ms: effective_ts,
                is_user_with_text,
            });
        } else {
            line_metas.push(TranscriptLineMeta {
                line_idx,
                ts_ms: None,
                is_user_with_text: false,
            });
        }
    }
    drop(scan_reader);

    let any_timestamped = line_metas.iter().any(|m| m.ts_ms.is_some());
    let in_window_indices: Vec<usize> = line_metas
        .iter()
        .filter(|m| m.ts_ms.is_some_and(|t| t >= win_start && t <= win_end))
        .map(|m| m.line_idx)
        .collect();
    let has_in_window = !in_window_indices.is_empty();

    let mut kept_lines: HashSet<usize> = HashSet::new();
    if any_timestamped {
        if has_in_window {
            let first_in = *in_window_indices.first().unwrap();
            let last_in = *in_window_indices.last().unwrap();
            let has_user_in_window = line_metas.iter().any(|m| {
                m.ts_ms.is_some_and(|t| t >= win_start && t <= win_end) && m.is_user_with_text
            });
            if !has_user_in_window
                && let Some(prev_user) = line_metas.iter().rev().find(|m| {
                    m.is_user_with_text
                        && m.ts_ms
                            .is_some_and(|t| t < win_start && t >= preceding_user_min_ms)
                })
            {
                kept_lines.insert(prev_user.line_idx);
            }
            for m in &line_metas {
                if m.ts_ms.is_some_and(|t| t >= win_start && t <= win_end)
                    || (m.ts_ms.is_none() && m.line_idx >= first_in && m.line_idx <= last_in)
                {
                    kept_lines.insert(m.line_idx);
                }
            }
        }
        // When `any_timestamped && !has_in_window`, `kept_lines` stays empty so out-of-window
        // historical turns are never copied into `transcripts/` or `stitched_trajectory.json`.
    } else {
        for m in &line_metas {
            kept_lines.insert(m.line_idx);
        }
    }

    // Pass 2: stream ONLY the session-window lines into a private temp file, sanitizing/redacting
    // every kept line before atomically renaming into `transcripts/`.
    let mut reader = BufReader::new(File::open(transcript_path)?);
    let tmp_name = format!(".transcript.{}.tmp", uuid::Uuid::new_v4().simple());
    let tmp_path = transcripts_dir.join(tmp_name);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
    let mut tmp_opts = OpenOptions::new();
    tmp_opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        tmp_opts.mode(0o600);
    }
    let tmp_file = tmp_opts.open(&tmp_path)?;
    let mut writer = BufWriter::new(tmp_file);

    line_idx = 0;
    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_idx += 1;
        if !kept_lines.contains(&line_idx) {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let safe_val = redact_trajectory_value(&val);
            if let Ok(mut serialized) = serde_json::to_vec(&safe_val) {
                serialized.push(b'\n');
                writer.write_all(&serialized)?;
                continue;
            }
        }
        let mut redacted_line = redact_trajectory_text(trimmed).into_bytes();
        redacted_line.push(b'\n');
        writer.write_all(&redacted_line)?;
    }
    writer.flush()?;
    let tmp_file = writer
        .into_inner()
        .map_err(|e| CoreError::coded("IO_ERROR", e.to_string()))?;
    tmp_file.sync_all()?;
    drop(tmp_file);

    let detected_agent = detected_agent.unwrap_or_else(|| "generic".to_string());
    let ts_compact = format_compact_utc(now_epoch_ms());
    let short_id = &uuid::Uuid::new_v4().simple().to_string()[..6];
    let safe_agent = sanitize_filename_token(&detected_agent, 20);
    let stored_rel = format!("transcripts/{safe_agent}_{ts_compact}_{short_id}.jsonl");
    let stored_full = session_dir.join(&stored_rel);
    fs::rename(&tmp_path, &stored_full)?;
    tmp_guard.disarm();

    let device_steps = load_trajectory_steps(session_dir)?;

    let mut windowed_turns: Vec<(Option<u64>, AgentTranscriptTurn)> = parsed_turns
        .into_iter()
        .filter(|(idx, _, _)| kept_lines.contains(idx))
        .map(|(_, ts, turn)| (ts, turn))
        .collect();

    // Align transcript tool calls to recorded `device_steps` by method name + timestamp proximity.
    let aligned_tool_call_count = align_tool_calls_with_steps(&mut windowed_turns, &device_steps);

    let mut extracted_prompt: Option<String> = None;
    let mut extracted_final: Option<String> = None;
    let mut turns: Vec<AgentTranscriptTurn> = Vec::with_capacity(windowed_turns.len());
    for (idx, (_, mut turn)) in windowed_turns.into_iter().enumerate() {
        turn.turn_index = idx + 1;
        if matches!(turn.role.as_str(), "user" | "human")
            && extracted_prompt.is_none()
            && turn.text.is_some()
        {
            extracted_prompt = turn.text.clone();
        }
        if matches!(turn.role.as_str(), "assistant" | "model") && turn.text.is_some() {
            extracted_final = turn.text.clone();
        }
        turns.push(turn);
    }

    // Re-read manifest.json under the session file lock so concurrent finalization or
    // annotation updates cannot be clobbered during streaming transcript processing.
    let mut file_lock = acquire_session_file_lock(session_dir)?;
    if let Ok(fresh_raw) = fs::read_to_string(&manifest_path)
        && let Ok(fresh_manifest) = serde_json::from_str::<TrajectoryManifest>(&fresh_raw)
    {
        manifest = fresh_manifest;
    }
    if manifest.status != "active" {
        file_lock.mark_remove_on_drop();
    }

    // Preserve explicit overrides first, then existing manual annotations, then hook fallback,
    // then auto-extracted transcript text.
    let user_prompt = user_prompt_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text)
        .or_else(|| manifest.annotations.user_prompt.clone())
        .or(extracted_prompt);
    let final_response = final_result_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text)
        .or_else(|| manifest.annotations.final_result.clone())
        .or_else(|| {
            final_result_fallback
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(redact_trajectory_text)
        })
        .or(extracted_final);

    if user_prompt.is_some() {
        manifest.annotations.user_prompt = user_prompt.clone();
    }
    if final_response.is_some() {
        manifest.annotations.final_result = final_response.clone();
    }

    let thinking_count = turns.iter().filter(|t| t.thinking.is_some()).count();
    let tool_call_count: usize = turns.iter().map(|t| t.tool_calls.len()).sum();
    let attached_at_utc = format_utc_ms(now_epoch_ms());
    let stitched_rel = "stitched_trajectory.json".to_string();

    manifest
        .attached_transcripts
        .push(AttachedTranscriptRecord {
            agent: detected_agent.clone(),
            source_filename: transcript_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("transcript.jsonl")
                .to_string(),
            stored_path: stored_rel.clone(),
            stitched_path: stitched_rel.clone(),
            attached_at_utc: attached_at_utc.clone(),
            turn_count: turns.len(),
            thinking_count,
            tool_call_count,
        });
    write_manifest_atomic(session_dir, &manifest)?;

    let stitched = StitchedTrajectory {
        schema_version: STITCHED_SCHEMA_VERSION.to_string(),
        generated_at_utc: attached_at_utc,
        agent: detected_agent.clone(),
        manifest: manifest.clone(),
        user_prompt: user_prompt.clone(),
        final_response: final_response.clone(),
        agent_turns: turns.clone(),
        device_steps: device_steps.clone(),
    };
    let stitched_full = session_dir.join(&stitched_rel);
    write_private_atomic(&stitched_full, &serde_json::to_vec_pretty(&stitched)?)?;

    Ok(AttachTranscriptReport {
        ok: true,
        session_id: manifest.session_id,
        session_dir: session_dir.display().to_string(),
        agent: detected_agent,
        stored_transcript_path: stored_full.display().to_string(),
        stitched_trajectory_path: stitched_full.display().to_string(),
        turn_count: turns.len(),
        thinking_count,
        tool_call_count,
        aligned_tool_call_count,
        device_step_count: device_steps.len(),
        has_user_prompt: user_prompt.is_some(),
        has_final_response: final_response.is_some(),
    })
}

fn extract_transcript_line_ts_ms(val: &Value) -> Option<u64> {
    if let Some(ts_ms) = val.get("ts_ms").and_then(Value::as_u64) {
        return Some(ts_ms);
    }
    val.get("timestamp")
        .or_else(|| val.get("ts_utc"))
        .or_else(|| val.get("created_at"))
        .and_then(Value::as_str)
        .and_then(parse_rfc3339_ms)
}

fn load_trajectory_steps(session_dir: &Path) -> CoreResult<Vec<TrajectoryStep>> {
    let path = session_dir.join("trajectory.jsonl");
    let Ok(meta) = fs::symlink_metadata(&path) else {
        return Ok(Vec::new());
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Ok(Vec::new());
    }
    let mut reader = BufReader::new(File::open(&path)?);
    let mut steps = Vec::new();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = match reader.read_until(b'\n', &mut buf) {
            Ok(n) => n,
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        let Ok(line_str) = std::str::from_utf8(&buf) else {
            // Tolerate mid-file torn non-UTF-8 lines without truncating subsequent steps.
            continue;
        };
        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(step) = serde_json::from_str::<TrajectoryStep>(trimmed) {
            steps.push(step);
        }
    }
    Ok(steps)
}

fn normalize_tool_method(name: &str) -> String {
    let lower = name.trim().to_ascii_lowercase();
    let without_ns = lower
        .strip_prefix("default_api:")
        .or_else(|| lower.strip_prefix("functions."))
        .or_else(|| lower.strip_prefix("functions:"))
        .unwrap_or(&lower);
    let stripped = without_ns
        .rsplit("__")
        .next()
        .unwrap_or(without_ns)
        .trim_start_matches("mcp_");
    let stripped = stripped
        .rsplit_once("_android_")
        .map(|(_, r)| r)
        .or_else(|| stripped.rsplit_once("_phone_").map(|(_, r)| r))
        .unwrap_or(stripped);
    let without_tool = stripped
        .strip_prefix("android_")
        .or_else(|| stripped.strip_prefix("phone_"))
        .unwrap_or(stripped);
    without_tool
        .split(':')
        .next()
        .unwrap_or(without_tool)
        .to_string()
}

fn align_tool_calls_with_steps(
    turns: &mut [(Option<u64>, AgentTranscriptTurn)],
    steps: &[TrajectoryStep],
) -> usize {
    if steps.is_empty() {
        return 0;
    }
    let mut used_steps = vec![false; steps.len()];
    let mut aligned = 0usize;

    for (turn_ts, turn) in turns.iter_mut() {
        for tc in &mut turn.tool_calls {
            let norm = normalize_tool_method(&tc.name);
            let mut best_idx: Option<usize> = None;
            let mut best_dist = u64::MAX;

            for (i, step) in steps.iter().enumerate() {
                if used_steps[i] {
                    continue;
                }
                let step_norm = normalize_tool_method(&step.method);
                let method_matches = step_norm == norm
                    || (norm == "control_lock" && step_norm.starts_with("control_lock"));
                if !method_matches {
                    continue;
                }
                if let Some(t_ms) = *turn_ts {
                    let dist = step.ts_ms.abs_diff(t_ms);
                    if dist <= TRANSCRIPT_WINDOW_SLACK_MS && dist < best_dist {
                        best_dist = dist;
                        best_idx = Some(i);
                    }
                } else {
                    best_idx = Some(i);
                    break;
                }
            }
            if let Some(i) = best_idx {
                used_steps[i] = true;
                tc.matched_step_seqs.push(steps[i].seq);
                aligned += 1;
            }
        }
    }
    aligned
}

fn parse_rfc3339_ms(raw: &str) -> Option<u64> {
    DateTime::parse_from_rfc3339(raw)
        .ok()
        .and_then(|dt| u64::try_from(dt.timestamp_millis()).ok())
}

fn is_injected_boilerplate_prompt(text: &str) -> bool {
    let t = text.trim_start();
    t.starts_with("# AGENTS.md")
        || t.starts_with("<environment_context>")
        || t.starts_with("<INSTRUCTIONS>")
        || t.starts_with("<permissions instructions>")
        || t.starts_with("<collaboration_mode>")
        || t.starts_with("<local-command-caveat>")
        || t.starts_with("<command-name>")
}

fn detect_transcript_agent_line(val: &Value) -> Option<String> {
    if matches!(
        val.get("type").and_then(Value::as_str),
        Some("response_item" | "session_meta" | "event_msg")
    ) {
        return Some("codex".to_string());
    }
    if val.get("message").is_some()
        && matches!(
            val.get("type").and_then(Value::as_str),
            Some("user" | "assistant" | "system")
        )
    {
        return Some("claude-code".to_string());
    }
    if val.get("thought").is_some()
        || val.get("truncated_fields").is_some()
        || val
            .get("parts")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .any(|p| p.get("thought").is_some() || p.get("functionCall").is_some())
            })
    {
        return Some("antigravity".to_string());
    }
    None
}

fn parse_transcript_line(val: &Value) -> Option<(Option<u64>, AgentTranscriptTurn)> {
    // Skip Claude Code meta / subagent sidechain rows.
    if val.get("isMeta").and_then(Value::as_bool) == Some(true)
        || val.get("isSidechain").and_then(Value::as_bool) == Some(true)
    {
        return None;
    }

    let ts_utc = val
        .get("timestamp")
        .or_else(|| val.get("ts_utc"))
        .or_else(|| val.get("created_at"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let ts_ms = ts_utc.as_deref().and_then(parse_rfc3339_ms);

    // 1. Claude Code JSONL (`{ type, message: { role, content } }`)
    if let Some(msg) = val.get("message").and_then(Value::as_object) {
        let role = msg
            .get("role")
            .or_else(|| val.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        let (thinking, mut text, tool_calls) = extract_content_blocks(msg.get("content"));
        if role == "user" && text.as_deref().is_some_and(is_injected_boilerplate_prompt) {
            text = None;
        }
        if thinking.is_some() || text.is_some() || !tool_calls.is_empty() {
            return Some((
                ts_ms,
                AgentTranscriptTurn {
                    turn_index: 0,
                    ts_utc,
                    role,
                    thinking,
                    text,
                    tool_calls,
                },
            ));
        }
        return None;
    }

    // 2. Codex CLI `response_item`
    if val.get("type").and_then(Value::as_str) == Some("response_item")
        && let Some(payload) = val.get("payload").and_then(Value::as_object)
    {
        let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
        match ptype {
            "message" => {
                let role = payload
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("assistant")
                    .to_ascii_lowercase();
                let (thinking, mut text, tool_calls) =
                    extract_content_blocks(payload.get("content"));
                if role == "user" && text.as_deref().is_some_and(is_injected_boilerplate_prompt) {
                    text = None;
                }
                if thinking.is_some() || text.is_some() || !tool_calls.is_empty() {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role,
                            thinking,
                            text,
                            tool_calls,
                        },
                    ));
                }
            }
            "reasoning" => {
                let mut parts = Vec::new();
                for field in ["summary", "content"] {
                    if let Some(arr) = payload.get(field).and_then(Value::as_array) {
                        for item in arr {
                            if let Some(t) = item
                                .get("text")
                                .and_then(Value::as_str)
                                .or_else(|| item.as_str())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                parts.push(redact_trajectory_text(t));
                            }
                        }
                    }
                }
                if !parts.is_empty() {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: Some(parts.join("\n")),
                            text: None,
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            "function_call" | "custom_tool_call" | "mcp_tool_call" => {
                let name = payload
                    .get("name")
                    .or_else(|| payload.get("tool_name"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let call_id = payload
                    .get("call_id")
                    .or_else(|| payload.get("id"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let args = payload
                    .get("arguments")
                    .or_else(|| payload.get("input"))
                    .map(|a| sanitize_tool_call_arguments(&name, a));
                return Some((
                    ts_ms,
                    AgentTranscriptTurn {
                        turn_index: 0,
                        ts_utc,
                        role: "assistant".to_string(),
                        thinking: None,
                        text: None,
                        tool_calls: vec![TranscriptToolCall {
                            name,
                            id: call_id,
                            arguments: args,
                            matched_step_seqs: Vec::new(),
                        }],
                    },
                ));
            }
            _ => {}
        }
        return None;
    }

    // 3. Codex CLI `event_msg` (`user_message`, `agent_reasoning`, `agent_message`)
    if val.get("type").and_then(Value::as_str) == Some("event_msg")
        && let Some(payload) = val.get("payload").and_then(Value::as_object)
    {
        let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
        match ptype {
            "user_message" => {
                if let Some(msg) = payload
                    .get("message")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !is_injected_boilerplate_prompt(s))
                {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "user".to_string(),
                            thinking: None,
                            text: Some(redact_trajectory_text(msg)),
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            "agent_reasoning" => {
                if let Some(msg) = payload
                    .get("text")
                    .or_else(|| payload.get("reasoning"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: Some(redact_trajectory_text(msg)),
                            text: None,
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            "agent_message" => {
                if let Some(msg) = payload
                    .get("message")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return Some((
                        ts_ms,
                        AgentTranscriptTurn {
                            turn_index: 0,
                            ts_utc,
                            role: "assistant".to_string(),
                            thinking: None,
                            text: Some(redact_trajectory_text(msg)),
                            tool_calls: Vec::new(),
                        },
                    ));
                }
            }
            _ => {}
        }
        return None;
    }

    // 4. Antigravity / Gemini / OpenAI / Generic JSONL
    let role = val
        .get("role")
        .or_else(|| val.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_ascii_lowercase();
    let thinking = val
        .get("thinking")
        .or_else(|| val.get("thought"))
        .or_else(|| val.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text);
    let (block_thinking, block_text, mut tool_calls) =
        extract_content_blocks(val.get("content").or_else(|| val.get("parts")));
    let direct_text = val
        .get("text")
        .or_else(|| val.get("prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(redact_trajectory_text);
    if let Some(arr) = val.get("tool_calls").and_then(Value::as_array) {
        for tc in arr {
            // Support both flat `{ name, arguments }` and OpenAI nested `{ function: { name, arguments } }`.
            let func = tc.get("function").and_then(Value::as_object);
            let name_opt = tc
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| func.and_then(|f| f.get("name")).and_then(Value::as_str));
            if let Some(name) = name_opt {
                let raw_args = tc
                    .get("arguments")
                    .or_else(|| tc.get("input"))
                    .or_else(|| func.and_then(|f| f.get("arguments")));
                let parsed_args = raw_args.map(|a| sanitize_tool_call_arguments(name, a));
                tool_calls.push(TranscriptToolCall {
                    name: name.to_string(),
                    id: tc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    arguments: parsed_args,
                    matched_step_seqs: Vec::new(),
                });
            }
        }
    }
    if let Some(name) = val
        .get("tool_name")
        .or_else(|| val.get("tool"))
        .and_then(Value::as_str)
    {
        tool_calls.push(TranscriptToolCall {
            name: name.to_string(),
            id: val
                .get("call_id")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            arguments: val
                .get("arguments")
                .or_else(|| val.get("input"))
                .map(|a| sanitize_tool_call_arguments(name, a)),
            matched_step_seqs: Vec::new(),
        });
    }
    let final_thinking = thinking.or(block_thinking);
    let mut final_text = direct_text.or(block_text);
    if matches!(role.as_str(), "user" | "human")
        && final_text
            .as_deref()
            .is_some_and(is_injected_boilerplate_prompt)
    {
        final_text = None;
    }
    if final_thinking.is_some() || final_text.is_some() || !tool_calls.is_empty() {
        return Some((
            ts_ms,
            AgentTranscriptTurn {
                turn_index: 0,
                ts_utc,
                role,
                thinking: final_thinking,
                text: final_text,
                tool_calls,
            },
        ));
    }
    None
}

fn extract_content_blocks(
    content: Option<&Value>,
) -> (Option<String>, Option<String>, Vec<TranscriptToolCall>) {
    let Some(content) = content else {
        return (None, None, Vec::new());
    };
    if let Some(s) = content.as_str() {
        let trimmed = s.trim();
        let text = (!trimmed.is_empty()).then(|| redact_trajectory_text(trimmed));
        return (None, text, Vec::new());
    }
    let Some(arr) = content.as_array() else {
        return (None, None, Vec::new());
    };
    let mut thoughts = Vec::new();
    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();

    for item in arr {
        // 1. Gemini / Antigravity thought parts: `{ "thought": true, "text": "..." }` (no `type` field!)
        if item.get("thought").and_then(Value::as_bool) == Some(true) {
            if let Some(t) = item
                .get("text")
                .or_else(|| item.get("thinking"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                thoughts.push(redact_trajectory_text(t));
            }
            continue;
        }
        // 2. Gemini / Antigravity functionCall parts: `{ "functionCall": { "name": "...", "args": {...} } }`
        if let Some(fc) = item.get("functionCall").and_then(Value::as_object) {
            if let Some(name) = fc.get("name").and_then(Value::as_str) {
                tool_calls.push(TranscriptToolCall {
                    name: name.to_string(),
                    id: fc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    arguments: fc
                        .get("args")
                        .or_else(|| fc.get("arguments"))
                        .map(|a| sanitize_tool_call_arguments(name, a)),
                    matched_step_seqs: Vec::new(),
                });
            }
            continue;
        }

        let btype = item.get("type").and_then(Value::as_str).unwrap_or("");
        match btype {
            "thinking" | "thought" | "reasoning" => {
                if let Some(t) = item
                    .get("thinking")
                    .or_else(|| item.get("text"))
                    .or_else(|| item.get("thought"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    thoughts.push(redact_trajectory_text(t));
                }
            }
            "text" | "input_text" | "output_text" => {
                if let Some(t) = item
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    texts.push(redact_trajectory_text(t));
                }
            }
            "tool_use" | "tool_call" | "function_call" => {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    tool_calls.push(TranscriptToolCall {
                        name: name.to_string(),
                        id: item
                            .get("id")
                            .or_else(|| item.get("call_id"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        arguments: item
                            .get("input")
                            .or_else(|| item.get("arguments"))
                            .map(|a| sanitize_tool_call_arguments(name, a)),
                        matched_step_seqs: Vec::new(),
                    });
                }
            }
            // Skip Claude Code `tool_result` blocks so raw tool outputs do not pollute user_prompt.
            "tool_result" | "image" | "document" => {}
            _ => {
                if let Some(t) = item
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    texts.push(redact_trajectory_text(t));
                }
            }
        }
    }

    let thinking = (!thoughts.is_empty()).then(|| thoughts.join("\n"));
    let text = (!texts.is_empty()).then(|| texts.join("\n"));
    (thinking, text, tool_calls)
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn format_utc_ms(ms: u64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms as i64)
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        .unwrap_or_else(|| "1970-01-01T00:00:00.000Z".to_string())
}

fn format_compact_utc(ms: u64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms as i64)
        .map(|dt| dt.format("%Y%m%dT%H%M%SZ").to_string())
        .unwrap_or_else(|| "19700101T000000Z".to_string())
}

fn sanitize_filename_token(raw: &str, max_len: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(max_len)
        .collect();
    if cleaned.trim_matches('_').is_empty() {
        "item".to_string()
    } else {
        cleaned
    }
}

fn sanitize_opt_str(opt: Option<String>) -> Option<String> {
    opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Scan `trajectory.jsonl` using raw byte lines so mid-file torn non-UTF-8 bytes never truncate
/// sequence recovery. Returns `max(highest_parsed_seq, valid_non_empty_line_count)`.
fn count_jsonl_lines(path: &Path) -> u64 {
    #[derive(Deserialize)]
    struct SeqOnly {
        seq: u64,
    }

    let Ok(file) = File::open(path) else {
        return 0;
    };
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let mut max_seq = 0u64;
    let mut valid_count = 0u64;
    loop {
        buf.clear();
        let n = match reader.read_until(b'\n', &mut buf) {
            Ok(n) => n,
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        let Ok(line_str) = std::str::from_utf8(&buf) else {
            continue;
        };
        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            continue;
        }
        valid_count = valid_count.saturating_add(1);
        if let Ok(parsed) = serde_json::from_str::<SeqOnly>(trimmed) {
            max_seq = max_seq.max(parsed.seq);
        }
    }
    max_seq.max(valid_count)
}

fn count_files_in_dir(path: &Path) -> u64 {
    fs::read_dir(path)
        .map(|rd| rd.filter_map(Result::ok).count() as u64)
        .unwrap_or(0)
}

fn sum_dir_bytes(path: &Path) -> u64 {
    fs::read_dir(path)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::TempDir;

    #[test]
    fn fail_closed_opt_in_matrix_never_enables_accidentally() {
        let empty: HashMap<&str, &str> = HashMap::new();
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| empty.get(k).map(|v| (*v).into()))
                .is_none()
        );

        let only_flag = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "1")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| only_flag.get(k).map(|v| (*v).into()))
                .is_none()
        );

        let only_dir = HashMap::from([(TRAJECTORY_DIR_ENV, "/tmp/traj")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| only_dir.get(k).map(|v| (*v).into()))
                .is_none()
        );

        for bad in ["", "0", "false", "yes", "on", "2"] {
            let env = HashMap::from([
                (TRAJECTORY_CAPTURE_ENV, bad),
                (TRAJECTORY_DIR_ENV, "/tmp/traj"),
            ]);
            assert!(
                TrajectoryConfig::resolve_with_env(None, |k| env.get(k).map(|v| (*v).into()))
                    .is_none(),
                "flag value {bad:?} must stay disabled"
            );
        }

        let blank_dir = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "1"), (TRAJECTORY_DIR_ENV, "   ")]);
        assert!(
            TrajectoryConfig::resolve_with_env(None, |k| blank_dir.get(k).map(|v| (*v).into()))
                .is_none()
        );

        let expected_root = std::env::temp_dir().join("traj-ok");
        let expected_root_str = expected_root.to_string_lossy().into_owned();
        for good in ["1", "true", "TRUE", " True "] {
            let env = HashMap::from([
                (TRAJECTORY_CAPTURE_ENV, good),
                (TRAJECTORY_DIR_ENV, expected_root_str.as_str()),
            ]);
            let cfg = TrajectoryConfig::resolve_with_env(None, |k| env.get(k).map(|v| (*v).into()))
                .expect("expected enabled");
            assert_eq!(cfg.source, TrajectoryEnableSource::EnvVars);
            assert_eq!(cfg.root_dir, expected_root);
        }

        let cli_cfg =
            TrajectoryConfig::resolve_with_env(Some(Path::new("/tmp/cli-traj")), |_| None)
                .expect("CLI flag should enable");
        assert_eq!(cli_cfg.source, TrajectoryEnableSource::CliFlag);

        // Persistent config.toml enables capture when env var is unset, and explicit env=0 overrides it.
        let cfg_dir = std::env::temp_dir().join("cfg-traj-android");
        let from_cfg =
            TrajectoryConfig::resolve_with_env_and_config(None, |_| None, true, Some(&cfg_dir))
                .expect("config.toml should enable when env unset");
        assert_eq!(from_cfg.source, TrajectoryEnableSource::ConfigFile);
        assert_eq!(from_cfg.root_dir, cfg_dir);

        let env_disabled = HashMap::from([(TRAJECTORY_CAPTURE_ENV, "0")]);
        assert!(
            TrajectoryConfig::resolve_with_env_and_config(
                None,
                |k| env_disabled.get(k).map(|v| (*v).into()),
                true,
                Some(&cfg_dir),
            )
            .is_none(),
            "explicit env TRAJECTORY_CAPTURE=0 must disable config.toml capture"
        );
    }

    #[test]
    fn disabled_collector_writes_nothing() {
        let collector = TrajectoryCollector::disabled();
        assert!(!collector.is_enabled());
        let lease = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "abcdef0123456789".into(),
            reason: "testing".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        assert!(collector.begin_step("ipc", None, Some(&lease)).is_none());
        collector.on_lock_ended("released", "completed");
        assert!(!collector.status().enabled);
        assert!(!collector.status().active);
    }

    #[test]
    fn lock_lifecycle_records_steps_artifacts_and_redacts_sensitive_fields() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("trajectories");
        let cfg = TrajectoryConfig::explicit_dir(root.clone()).unwrap();
        let collector = TrajectoryCollector::new(
            Some(cfg),
            "agent-android",
            "0.10.3",
            "android",
            Some("emulator-5554".into()),
            "daemon",
            true,
            false,
            true,
        );

        assert!(!root.exists());
        assert!(collector.begin_step("ipc", None, None).is_none());

        let lease = TrajectoryLockSnapshot {
            owner: "codex".into(),
            owner_hash: "1122334455667788".into(),
            reason: "Verify Wi-Fi toggle".into(),
            control_epoch: 4,
            expires_at_ms: now_epoch_ms() + 300_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let st = collector.status();
        assert!(st.active);
        let session_dir = PathBuf::from(st.active_session_dir.unwrap());
        assert!(session_dir.join("manifest.json").is_file());

        let tok = collector.begin_step("ipc", None, Some(&lease)).unwrap();
        let step_id = tok.step_id();
        collector.stage_artifact_for_step(
            step_id,
            false,
            "screenshot",
            "observe",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nfake-png-bytes",
            Some(1080),
            Some(2400),
        );
        collector.stage_json_artifact_for_step(
            step_id,
            "ax_tree",
            "observe_ax",
            &json!({
                "nodes": [
                    {"class": "android.widget.Button", "text": "OK", "password": false},
                    {"class": "android.widget.EditText", "text": "abcd1239", "password": true}
                ],
                "session_key": "example-test-placeholder"
            }),
        );
        collector.finish_step(
            Some(tok),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: Some(4242),
                peer_uid: Some(1000),
                mcp_meta: Some(json!({ "traceparent": "00-123-456-01" })),
                request: json!({
                    "session_key": "example-test-placeholder",
                    "approval_token": "abcd1239",
                    "include_image": true
                }),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({
                    "ok": true,
                    "observation_id": "obs_1_deadbeef",
                    "foreground_package": "com.android.settings",
                    "flag_secure": false,
                    "capture_blocked": true,
                    "_inline_image": {
                        "mime_type": "image/png",
                        "data": "B".repeat(500)
                    },
                    "data_url": format!("data:image/png;base64,{}", "C".repeat(300))
                })),
            },
        );
        collector.on_lock_ended_for("1122334455667788", 4, "released", "completed");

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.status, "completed");
        assert_eq!(manifest.summary.screenshot_count, 1);
        assert_eq!(manifest.summary.ax_snapshot_count, 1);

        let jsonl = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
        assert!(!jsonl.contains("example-test-placeholder"));
        assert!(!jsonl.contains("abcd1239"));
        assert!(jsonl.contains("[omitted_base64 len=500]"));
        assert!(jsonl.contains("[omitted_base64 len=322]"));
        assert!(jsonl.contains("\"flag_secure\":true"));
        assert!(jsonl.contains("traceparent"));

        // Verify password boolean preserved while sibling text redacted in AX artifact.
        let ax_file = fs::read_dir(session_dir.join("artifacts"))
            .unwrap()
            .filter_map(Result::ok)
            .find(|e| e.file_name().to_string_lossy().ends_with(".json"))
            .unwrap();
        let ax_json: Value =
            serde_json::from_str(&fs::read_to_string(ax_file.path()).unwrap()).unwrap();
        assert_eq!(ax_json["nodes"][1]["password"], json!(true));
        assert_eq!(
            ax_json["nodes"][1]["text"],
            json!("<redacted:credential_field>")
        );
        assert_eq!(ax_json["nodes"][0]["password"], json!(false));
        assert_eq!(ax_json["nodes"][0]["text"], json!("OK"));
    }

    #[test]
    fn concurrent_steps_cannot_steal_artifacts_and_fifo_handoff_is_safe() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            Some("emu-1".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease_a = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "aaaa1111".into(),
            reason: "task-a".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease_a, "ipc");

        // Start step A and step B concurrently.
        let tok_a = collector.begin_step("ipc", None, Some(&lease_a)).unwrap();
        let tok_b = collector.begin_step("ipc", None, Some(&lease_a)).unwrap();
        collector.stage_artifact_for_step(
            tok_a.step_id(),
            false,
            "screenshot",
            "from_a",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nfrom-a",
            None,
            None,
        );
        collector.stage_json_artifact_for_step(
            tok_b.step_id(),
            "ax_tree",
            "from_b",
            &json!({"b": 1}),
        );

        // B finishes BEFORE A: B must only receive B's artifact, never A's!
        collector.finish_step(
            Some(tok_b),
            StepRecordInput {
                method: "read".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );
        collector.finish_step(
            Some(tok_a),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );

        let session_a_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        let steps_a = load_trajectory_steps(&session_a_dir).unwrap();
        let read_step = steps_a.iter().find(|s| s.method == "read").unwrap();
        let obs_step = steps_a.iter().find(|s| s.method == "observe").unwrap();
        assert_eq!(read_step.artifacts.len(), 1);
        assert!(read_step.artifacts[0].path.contains("from_b"));
        assert_eq!(obs_step.artifacts.len(), 1);
        assert!(obs_step.artifacts[0].path.contains("from_a"));

        // FIFO handoff: Agent B acquires epoch 2 BEFORE Agent A's late `on_lock_ended_for(A, 1)` runs.
        let lease_b = TrajectoryLockSnapshot {
            owner: "agent-b".into(),
            owner_hash: "bbbb2222".into(),
            reason: "task-b".into(),
            control_epoch: 2,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease_b, "ipc");
        collector.on_lock_ended_for("aaaa1111", 1, "released", "completed");
        assert!(
            collector.status().active,
            "late Agent A release must not kill Agent B session"
        );
    }

    #[test]
    fn typed_text_and_multi_bearer_and_codex_arguments_are_redacted() {
        let req = sanitize_request_for_trajectory(
            "act",
            &json!({"action": "type_text", "text": "example-test-placeholder"}),
        );
        assert_eq!(req["text"], json!("<redacted:text>"));
        assert_eq!(req["text_len"], json!(24));

        let multi = redact_trajectory_text(
            "Authorization: Bearer tokOne123 and BEARER tokTwo456 session_key=abcd1239",
        );
        assert!(!multi.contains("tokOne123"));
        assert!(!multi.contains("tokTwo456"));
        assert!(!multi.contains("abcd1239"));

        let codex_val = redact_trajectory_value(&json!({
            "type": "function_call",
            "arguments": "{\"session_key\":\"abcd1239\",\"text\":\"hello-typed\"}"
        }));
        let args_str = codex_val["arguments"].as_str().unwrap();
        assert!(!args_str.contains("abcd1239"));
        assert!(!args_str.contains("hello-typed"));
    }

    #[test]
    fn attach_codex_and_gemini_transcripts_align_steps_and_skip_boilerplate() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            Some("emulator-5554".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "codex".into(),
            owner_hash: "0011223344556677".into(),
            reason: "Inspect settings".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        let tok = collector.begin_step("ipc", None, Some(&lease));
        collector.finish_step(
            tok,
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"include_image": true}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );
        collector.on_lock_ended_for("0011223344556677", 1, "released", "completed");

        let transcript_file = tmp.path().join("codex-rollout.jsonl");
        let now_iso = format_utc_ms(now_epoch_ms());
        let codex_jsonl = format!(
            concat!(
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"# AGENTS.md boilerplate\"}}]}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"Check Android battery level\"}}]}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"reasoning\",\"summary\":[{{\"text\":\"I should call android_observe first.\"}}]}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"function_call\",\"name\":\"android_observe\",\"call_id\":\"fc_1\",\"arguments\":\"{{\\\"include_image\\\":true,\\\"session_key\\\":\\\"abcd1239\\\"}}\"}}}}\n",
                "{{\"type\":\"response_item\",\"timestamp\":\"{ts}\",\"payload\":{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"Battery is at 87%.\"}}]}}}}\n"
            ),
            ts = now_iso
        );
        fs::write(&transcript_file, codex_jsonl).unwrap();

        let report = attach_agent_transcript(&session_dir, &transcript_file, None, None, None)
            .expect("attach transcript");
        assert_eq!(report.agent, "codex");
        assert_eq!(report.aligned_tool_call_count, 1);

        let stitched: StitchedTrajectory = serde_json::from_str(
            &fs::read_to_string(session_dir.join("stitched_trajectory.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            stitched.user_prompt.as_deref(),
            Some("Check Android battery level")
        );
        assert_eq!(
            stitched.final_response.as_deref(),
            Some("Battery is at 87%.")
        );
        let tc = stitched
            .agent_turns
            .iter()
            .flat_map(|t| t.tool_calls.iter())
            .next()
            .unwrap();
        assert_eq!(tc.matched_step_seqs, vec![2]);

        // Verify stored transcript scrubbed JSON-in-string session_key!
        let stored_raw = fs::read_to_string(&report.stored_transcript_path).unwrap();
        assert!(!stored_raw.contains("abcd1239"));

        // Verify Gemini `thought: true` part classifies as thinking (not visible text).
        let (thought, text, calls) = extract_content_blocks(Some(&json!([
            {"thought": true, "text": "private chain of thought"},
            {"functionCall": {"name": "android_observe", "args": {"include_image": true}}},
            {"text": "Done checking."}
        ])));
        assert_eq!(thought.as_deref(), Some("private chain of thought"));
        assert_eq!(text.as_deref(), Some("Done checking."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "android_observe");
    }

    #[test]
    fn path_traversal_and_process_shutdown_isolation() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj");
        assert!(resolve_session_dir(Some(&root), Some("../escape")).is_err());

        // Process A owns an active session on disk; Process B calls `on_process_shutdown()` without
        // holding an active in-memory session -> must NOT hijack Process A's session!
        let proc_a = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            None,
            "daemon",
            true,
            false,
            true,
        );
        let proc_b = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            None,
            "cli",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent-a".into(),
            owner_hash: "deadbeef".into(),
            reason: "long task".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        proc_a.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(proc_a.status().active_session_dir.unwrap());

        proc_b.on_process_shutdown();
        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(
            manifest.status, "active",
            "unrelated process shutdown must not interrupt active session on disk"
        );
    }

    #[test]
    fn prune_trajectory_sessions_enforces_byte_and_count_caps_without_touching_active_sessions() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-gc");

        let mk_session = |id: &str, status: &str, ts_ms: u64, payload_bytes: usize| {
            let dir = root.join(id);
            fs::create_dir_all(dir.join("artifacts")).unwrap();
            let manifest = json!({
                "schema_version": TRAJECTORY_SCHEMA_VERSION,
                "session_id": id,
                "tool": "agent-android",
                "tool_version": "0.10.3",
                "platform": "android",
                "host_os": "linux",
                "host_arch": "x86_64",
                "mode": "ultimate",
                "status": status,
                "lock": {
                    "owner": "qa",
                    "owner_hash": "abcd",
                    "reason": "gc test",
                    "control_epoch": 1,
                    "acquired_at_ms": ts_ms,
                    "acquired_at_utc": format_utc_ms(ts_ms),
                    "expires_at_ms": ts_ms + 60_000,
                    "renew_count": 0,
                    "ended_at_ms": if status == "active" { Value::Null } else { json!(ts_ms + 1000) }
                },
                "environment": {
                    "runtime_mode": "daemon",
                    "allow_control": true,
                    "dry_run": false,
                    "mock": true
                },
                "summary": {
                    "step_count": 1,
                    "error_count": 0,
                    "artifact_count": 1,
                    "screenshot_count": 1,
                    "ax_snapshot_count": 0,
                    "total_duration_ms": 10
                }
            });
            fs::write(
                dir.join("manifest.json"),
                serde_json::to_vec_pretty(&manifest).unwrap(),
            )
            .unwrap();
            fs::write(dir.join("artifacts/blob.bin"), vec![b'x'; payload_bytes]).unwrap();
        };

        mk_session("sess-oldest", "completed", 1_000, 4096);
        mk_session("sess-middle", "completed", 2_000, 4096);
        mk_session("sess-newest", "completed", 3_000, 4096);
        mk_session("sess-active", "active", 500, 4096);

        let report = prune_trajectory_sessions(&root, 12_000, 2).unwrap();
        assert_eq!(
            report.removed_sessions,
            vec!["sess-oldest".to_string(), "sess-middle".to_string()]
        );
        assert!(report.freed_bytes >= 8192);
        assert_eq!(report.remaining_sessions, 2);
        assert!(!root.join("sess-oldest").exists());
        assert!(!root.join("sess-middle").exists());
        assert!(root.join("sess-newest").exists());
        assert!(
            root.join("sess-active").exists(),
            "active session must never be evicted even if oldest"
        );
    }

    #[test]
    fn sanitize_script_request_and_response_redacts_code_args_and_logs() {
        let req = json!({
            "code": "android.type('example-test-placeholder'); console.log('abcd1239');",
            "args": {
                "text": "example-test-placeholder",
                "user_note": "Call 010-1234-5678",
                "count": 3
            }
        });
        let san_req = sanitize_request_for_trajectory("android_script", &req);
        assert_eq!(san_req["code"], "<redacted:script_code>");
        assert!(san_req["code_len"].as_u64().unwrap() > 10);
        assert_eq!(san_req["args"]["text"], "<redacted:text>");
        assert!(
            !san_req["args"]["user_note"]
                .as_str()
                .unwrap()
                .contains("010-1234-5678")
        );
        assert_eq!(san_req["args"]["count"], 3);

        let resp = json!({
            "ok": true,
            "logs": [
                "typed example-test-placeholder into field",
                "Bearer tok_live_abcd1239"
            ],
            "result": {
                "text": "example-test-placeholder",
                "status": "done"
            }
        });
        let san_resp = sanitize_response_for_trajectory("script", &resp);
        assert_eq!(san_resp["logs_redacted_count"], 2);
        assert_eq!(san_resp["logs"][0], "<redacted:script_log>");
        assert_eq!(san_resp["logs"][1], "<redacted:script_log>");
        assert_eq!(san_resp["result"]["text"], "<redacted:text>");
        assert_eq!(san_resp["result"]["status"], "done");
    }

    #[test]
    fn frame_dhash_and_technical_ids_never_over_redacted_as_card_or_iban() {
        let payload = json!({
            "observation_id": "4532015112830366",
            "pre_observation_id": "0000000000000000",
            "owner_hash": "de89370400440532013000",
            "ax_sync": {
                "frame_dhash": "0000000000000000",
                "alt_dhash": "4532015112830366",
                "sha256": "de89370400440532013000",
            },
            "smuggled_dhash": "Bearer tok_live_abcd1239",
            "user_text": "Card 4532-0151-1283-0366 email alice@example.com asset icon@2x.png"
        });
        let redacted = redact_trajectory_value(&payload);
        assert_eq!(redacted["observation_id"], json!("4532015112830366"));
        assert_eq!(redacted["pre_observation_id"], json!("0000000000000000"));
        assert_eq!(redacted["owner_hash"], json!("de89370400440532013000"));
        assert_eq!(
            redacted["ax_sync"]["frame_dhash"],
            json!("0000000000000000")
        );
        assert_eq!(redacted["ax_sync"]["alt_dhash"], json!("4532015112830366"));
        assert_eq!(
            redacted["ax_sync"]["sha256"],
            json!("de89370400440532013000")
        );
        assert!(
            !redacted["smuggled_dhash"]
                .as_str()
                .unwrap()
                .contains("tok_live_abcd1239"),
            "secret tokens must still be scrubbed even on technical ID keys"
        );
        let user_text = redacted["user_text"].as_str().unwrap();
        assert!(user_text.contains("[REDACTED:CARD]"));
        assert!(user_text.contains("[REDACTED:EMAIL]"));
        assert!(user_text.contains("icon@2x.png"));
    }

    #[test]
    fn dropped_and_finalized_pending_artifacts_leave_zero_orphans() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-orphans");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            Some("emu-orphan".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent".into(),
            owner_hash: "orphan11".into(),
            reason: "test".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

        // 1. Dropped StepToken cleans up staged artifact file immediately.
        {
            let tok = collector.begin_step("ipc", None, Some(&lease)).unwrap();
            collector.stage_json_artifact_for_step(
                tok.step_id(),
                "ax_tree",
                "read_ax",
                &json!({"elements": [1, 2, 3]}),
            );
            assert_eq!(count_files_in_dir(&session_dir.join("artifacts")), 1);
            // Drop `tok` without `finish_step`.
        }
        assert_eq!(
            count_files_in_dir(&session_dir.join("artifacts")),
            0,
            "dropped StepToken must unlink uncommitted artifact files"
        );

        // 2. Finalizing a session with an in-flight staged artifact cleans it up too.
        let tok2 = collector.begin_step("ipc", None, Some(&lease)).unwrap();
        collector.stage_json_artifact_for_step(
            tok2.step_id(),
            "ax_tree",
            "read_ax",
            &json!({"elements": [4, 5]}),
        );
        assert_eq!(count_files_in_dir(&session_dir.join("artifacts")), 1);
        collector.on_lock_ended_for("orphan11", 1, "released", "completed");
        drop(tok2);
        assert_eq!(
            count_files_in_dir(&session_dir.join("artifacts")),
            0,
            "finalize_active_session must unlink uncommitted pending artifacts"
        );
        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.summary.artifact_count, 0);
        assert_eq!(manifest.summary.ax_snapshot_count, 0);
    }

    #[test]
    fn screenshot_clean_counted_consistently_in_summary_and_redaction() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-ss-count");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            Some("emu-ss".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent".into(),
            owner_hash: "ss112233".into(),
            reason: "obs".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

        let tok = collector.begin_step("ipc", None, Some(&lease)).unwrap();
        collector.stage_artifact_for_step(
            tok.step_id(),
            false,
            "screenshot",
            "observe",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nsom-frame",
            Some(100),
            Some(200),
        );
        collector.stage_artifact_for_step(
            tok.step_id(),
            false,
            "screenshot_clean",
            "observe_clean",
            "png",
            "image/png",
            b"\x89PNG\r\n\x1a\nclean-frame",
            Some(100),
            Some(200),
        );
        collector.stage_json_artifact_for_step(
            tok.step_id(),
            "ax_tree",
            "observe_ax",
            &json!({"ax_sync": {"frame_dhash": "0000000000000000"}}),
        );
        let seq = collector
            .finish_step(
                Some(tok),
                StepRecordInput {
                    method: "observe".into(),
                    peer_pid: None,
                    peer_uid: None,
                    mcp_meta: None,
                    request: json!({"som": true}),
                    ok: true,
                    error_code: None,
                    error_message: None,
                    response: Some(json!({"ok": true, "observation_id": "obs-1"})),
                },
            )
            .unwrap();
        collector.on_lock_ended_for("ss112233", 1, "released", "completed");

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.summary.artifact_count, 3);
        assert_eq!(manifest.summary.screenshot_count, 2);
        assert_eq!(manifest.summary.ax_snapshot_count, 1);
        assert_eq!(count_files_in_dir(&session_dir.join("artifacts")), 3);

        let after_redact = redact_trajectory_step(&session_dir, seq, Some("cleanup")).unwrap();
        assert_eq!(after_redact.summary.artifact_count, 0);
        assert_eq!(after_redact.summary.screenshot_count, 0);
        assert_eq!(after_redact.summary.ax_snapshot_count, 0);
        assert_eq!(count_files_in_dir(&session_dir.join("artifacts")), 0);
    }

    #[test]
    fn temp_file_guard_and_attach_error_leave_zero_tmp_files() {
        let tmp = TempDir::new().unwrap();
        let doomed = tmp.path().join(".transcript.test.tmp");
        fs::write(&doomed, b"partial").unwrap();
        {
            let _guard = TempFileGuard::new(doomed.clone());
        }
        assert!(
            !doomed.exists(),
            "TempFileGuard must unlink temp file on drop when not disarmed"
        );

        let kept = tmp.path().join("final.jsonl");
        fs::write(&kept, b"ok").unwrap();
        {
            let mut guard = TempFileGuard::new(kept.clone());
            guard.disarm();
        }
        assert!(kept.exists(), "disarmed TempFileGuard must preserve file");

        let root = tmp.path().join("traj-tmp");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root),
            "agent-android",
            "0.10.3",
            "android",
            None,
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent".into(),
            owner_hash: "tmp1122".into(),
            reason: "test".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        collector.on_lock_ended_for("tmp1122", 1, "released", "completed");

        let missing = tmp.path().join("does-not-exist.jsonl");
        assert!(attach_agent_transcript(&session_dir, &missing, None, None, None).is_err());
        if let Ok(entries) = fs::read_dir(session_dir.join("transcripts")) {
            let tmp_files: Vec<_> = entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
                .collect();
            assert!(
                tmp_files.is_empty(),
                "no stale .tmp files may remain in transcripts/"
            );
        }
    }

    #[test]
    fn hook_correlation_requires_time_overlap_and_tool_invocation() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-hook");
        let dir = root.join("20260401T000000Z_deadbeef_emu");
        fs::create_dir_all(&dir).unwrap();

        let acq_ms = 1_775_000_000_000u64;
        let end_ms = acq_ms + 30_000;
        let mut hints = BTreeMap::new();
        hints.insert("claude_session_id".to_string(), "stale-sid-1".to_string());
        let manifest = TrajectoryManifest {
            schema_version: TRAJECTORY_SCHEMA_VERSION.to_string(),
            session_id: "20260401T000000Z_deadbeef_emu".to_string(),
            tool: "agent-android".to_string(),
            tool_version: "0.10.3".to_string(),
            platform: "android".to_string(),
            host_os: "linux".to_string(),
            host_arch: "x86_64".to_string(),
            device_id: Some("emu-1".to_string()),
            mode: "ultimate".to_string(),
            status: "completed".to_string(),
            lock: TrajectoryLockInfo {
                owner: "agent".to_string(),
                owner_hash: "deadbeef".to_string(),
                reason: "test".to_string(),
                control_epoch: 1,
                acquired_at_ms: acq_ms,
                acquired_at_utc: format_utc_ms(acq_ms),
                expires_at_ms: end_ms,
                renew_count: 0,
                ended_at_ms: Some(end_ms),
                ended_at_utc: Some(format_utc_ms(end_ms)),
                end_reason: Some("released".to_string()),
            },
            environment: TrajectoryEnvironment {
                runtime_mode: "daemon".to_string(),
                allow_control: true,
                dry_run: false,
                mock: false,
                correlation_hints: hints,
                ..Default::default()
            },
            summary: TrajectorySummary {
                step_count: 2,
                ..Default::default()
            },
            annotations: TrajectoryAnnotations::default(),
            attached_transcripts: Vec::new(),
        };
        write_manifest_atomic(&dir, &manifest).unwrap();

        // 1. Transcript started strictly AFTER `ended_at_ms` must be rejected even if SID matches.
        let after_ts = format_utc_ms(end_ms + 5_000);
        let after_tp = tmp.path().join("after.jsonl");
        fs::write(
            &after_tp,
            format!(
                "{{\"type\":\"assistant\",\"timestamp\":\"{after_ts}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"mcp__agent-android__android_observe\",\"input\":{{}}}}]}}}}\n"
            ),
        )
        .unwrap();
        let hook_stale = ClaudeHookPayload {
            session_id: Some("stale-sid-1".into()),
            ..Default::default()
        };
        assert_eq!(
            resolve_session_dir_for_hook(&root, &hook_stale, Some(&after_tp)).unwrap(),
            None,
            "transcript started strictly after ended_at_ms must not attach"
        );

        // 2. Overlapping coding-only transcript mentioning repo paths (`cargo test -p agent-android`)
        //    must be rejected (no positive tool or CLI invocation).
        let during_ts = format_utc_ms(acq_ms + 10_000);
        let coding_tp = tmp.path().join("coding.jsonl");
        fs::write(
            &coding_tp,
            format!(
                "{{\"type\":\"assistant\",\"timestamp\":\"{during_ts}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"Bash\",\"input\":{{\"command\":\"cd /repo/agent-android && cargo test -p agent-android-core\"}}}}]}}}}\n"
            ),
        )
        .unwrap();
        let hook_no_sid = ClaudeHookPayload::default();
        assert_eq!(
            resolve_session_dir_for_hook(&root, &hook_no_sid, Some(&coding_tp)).unwrap(),
            None,
            "coding-only transcript without agent-android CLI/MCP invocation must not attach"
        );

        // 3. Overlapping transcript with real `android_observe` tool call matches.
        let tool_tp = tmp.path().join("tool.jsonl");
        fs::write(
            &tool_tp,
            format!(
                "{{\"type\":\"assistant\",\"timestamp\":\"{during_ts}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"t3\",\"name\":\"mcp__agent-android__android_observe\",\"input\":{{}}}}]}}}}\n"
            ),
        )
        .unwrap();
        assert_eq!(
            resolve_session_dir_for_hook(&root, &hook_no_sid, Some(&tool_tp)).unwrap(),
            Some(dir.clone())
        );

        // 4. Overlapping transcript invoking `agent-android` CLI via Bash also matches.
        let cli_tp = tmp.path().join("cli.jsonl");
        fs::write(
            &cli_tp,
            format!(
                "{{\"type\":\"assistant\",\"timestamp\":\"{during_ts}\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"id\":\"t4\",\"name\":\"Bash\",\"input\":{{\"command\":\"AGENT_ANDROID_SERIAL=emu-1 agent-android observe --som\"}}}}]}}}}\n"
            ),
        )
        .unwrap();
        assert_eq!(
            resolve_session_dir_for_hook(&root, &hook_no_sid, Some(&cli_tp)).unwrap(),
            Some(dir)
        );
    }

    #[test]
    fn lockfile_removed_on_finalize_and_concurrent_annotate_is_race_safe() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-lock");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root),
            "agent-android",
            "0.10.3",
            "android",
            Some("emu-lock".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent".into(),
            owner_hash: "lock1234".into(),
            reason: "lock cleanup".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "ipc");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        collector.on_lock_ended_for("lock1234", 1, "released", "completed");

        assert!(
            !session_dir.join(".trajectory.lock").exists(),
            "finalized session must not leave stale .trajectory.lock"
        );

        // Run 8 concurrent annotations against the finalized session while every drop unlinks
        // `.trajectory.lock`: inode-verified flock+retry must serialize cleanly with zero lost tags.
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let dir = session_dir.clone();
                std::thread::spawn(move || {
                    annotate_trajectory_session(
                        &dir,
                        TrajectoryAnnotationUpdate {
                            tags: vec![format!("tag-{i}")],
                            ..Default::default()
                        },
                    )
                    .unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        for i in 0..8 {
            assert!(
                manifest.annotations.tags.contains(&format!("tag-{i}")),
                "lost concurrent annotation tag-{i}: {:?}",
                manifest.annotations.tags
            );
        }
        assert!(
            !session_dir.join(".trajectory.lock").exists(),
            "post-finalize annotate must not leave stale .trajectory.lock"
        );
    }

    #[test]
    fn mock_device_target_suppresses_implicit_config_capture_but_honors_explicit_override() {
        assert!(is_mock_device_id("mock"));
        assert!(is_mock_device_id("MOCK-ANDROID-0001"));
        assert!(is_mock_device_id("  mock-test-1  "));
        assert!(!is_mock_device_id("R3CW308Y00A"));
        assert!(!is_mock_device_id("emulator-5554"));

        let tmp = tempfile::tempdir().unwrap();
        let default_dir_buf = tmp.path().join("default-user-traj");
        let explicit_dir_buf = tmp.path().join("explicit-mock-traj");
        let default_dir = default_dir_buf.as_path();
        let explicit_dir = explicit_dir_buf.as_path();

        // Implicit config.toml capture is suppressed on mock targets.
        assert_eq!(
            TrajectoryConfig::resolve_with_env_and_config_for_target(
                None,
                |_| None,
                true,
                Some(default_dir),
                true,
            ),
            None
        );
        // Env CAPTURE=1 without explicit TRAJECTORY_DIR must not fall back to user config_dir on mock.
        assert_eq!(
            TrajectoryConfig::resolve_with_env_and_config_for_target(
                None,
                |k| (k == TRAJECTORY_CAPTURE_ENV).then(|| "1".to_string()),
                true,
                Some(default_dir),
                true,
            ),
            None
        );
        // Explicit CLI --trajectory-dir still enables capture on mock.
        let cli_cfg = TrajectoryConfig::resolve_with_env_and_config_for_target(
            Some(explicit_dir),
            |_| None,
            true,
            Some(default_dir),
            true,
        )
        .unwrap();
        assert_eq!(cli_cfg.source, TrajectoryEnableSource::CliFlag);
        assert_eq!(cli_cfg.root_dir, explicit_dir);
        // Explicit env CAPTURE=1 + DIR=<path> still enables capture on mock.
        let env_cfg = TrajectoryConfig::resolve_with_env_and_config_for_target(
            None,
            |k| match k {
                TRAJECTORY_CAPTURE_ENV => Some("1".to_string()),
                TRAJECTORY_DIR_ENV => Some(explicit_dir.display().to_string()),
                _ => None,
            },
            true,
            Some(default_dir),
            true,
        )
        .unwrap();
        assert_eq!(env_cfg.source, TrajectoryEnableSource::EnvVars);
        assert_eq!(env_cfg.root_dir, explicit_dir);
        // Non-mock targets continue honoring config.toml normally.
        let real_cfg = TrajectoryConfig::resolve_with_env_and_config_for_target(
            None,
            |_| None,
            true,
            Some(default_dir),
            false,
        )
        .unwrap();
        assert_eq!(real_cfg.source, TrajectoryEnableSource::ConfigFile);
        assert_eq!(real_cfg.root_dir, default_dir);
    }

    #[test]
    fn reattach_hydrates_observation_and_dhash_across_cli_processes() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-reattach");

        let make_png = |flip: bool| -> Vec<u8> {
            let mut img = image::RgbImage::new(16, 16);
            for y in 0..16 {
                for x in 0..16 {
                    let v = if flip {
                        if x < 8 { 240 } else { 15 }
                    } else if x < 8 {
                        15
                    } else {
                        240
                    };
                    img.put_pixel(x, y, image::Rgb([v, v, v]));
                }
            }
            let mut buf = Vec::new();
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
                .unwrap();
            buf
        };

        let lease = TrajectoryLockSnapshot {
            owner: "cli-agent".into(),
            owner_hash: "cli9988".into(),
            reason: "cli workflow".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };

        // Process 1: acquire + observe
        let proc1 = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.10.3",
            "android",
            Some("emu-cli".into()),
            "cli_local",
            true,
            false,
            true,
        );
        proc1.on_lock_acquired(&lease, "cli_local");
        let session_dir = PathBuf::from(proc1.status().active_session_dir.unwrap());
        let tok1 = proc1.begin_step("cli_local", None, Some(&lease)).unwrap();
        proc1.stage_artifact_for_step(
            tok1.step_id(),
            false,
            "screenshot",
            "observe",
            "png",
            "image/png",
            &make_png(false),
            Some(16),
            Some(16),
        );
        proc1.finish_step(
            Some(tok1),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"som": true}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({
                    "ok": true,
                    "observation_id": "obs-proc1",
                    "foreground_package": "com.example.shop"
                })),
            },
        );
        drop(proc1);

        // Process 2: separate TrajectoryCollector instance reattaches from active pointer and runs `tap`
        let proc2 = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root),
            "agent-android",
            "0.10.3",
            "android",
            Some("emu-cli".into()),
            "cli_local",
            true,
            false,
            true,
        );
        let tok2 = proc2.begin_step("cli_local", None, Some(&lease)).unwrap();
        proc2.stage_artifact_for_step(
            tok2.step_id(),
            false,
            "screenshot",
            "observe",
            "png",
            "image/png",
            &make_png(true),
            Some(16),
            Some(16),
        );
        proc2.finish_step(
            Some(tok2),
            StepRecordInput {
                method: "tap".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"action": "tap", "x": 10, "y": 10}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true, "observation_id": "obs-proc2"})),
            },
        );
        proc2.on_lock_ended_for("cli9988", 1, "released", "completed");

        let steps = load_trajectory_steps(&session_dir).unwrap();
        let tap_step = steps.iter().find(|s| s.method == "tap").unwrap();
        assert_eq!(tap_step.pre_observation_id.as_deref(), Some("obs-proc1"));
        assert_eq!(tap_step.foreground_app.as_deref(), Some("com.example.shop"));
        assert_eq!(tap_step.screen_changed, Some(true));
        assert!(
            tap_step.screen_dhash_distance.unwrap_or(0) >= 4,
            "expected non-zero dhash distance across CLI reattach: {:?}",
            tap_step.screen_dhash_distance
        );
    }

    #[test]
    fn lm01_trajectory_redaction_wires_korean_hybrid_ner() {
        let input = "수취인: 홍길동, 배송지: 서울시 강남구 역삼동 123-45 래미안 101동 1203호, \
                     연락처 010-0000-0101으로, 이메일 alias.u01@example.test로, \
                     우리은행 1002-123-456789 | 버튼: 이름 변경 | 우리 앱 동기화 202601021530";
        let redacted = redact_trajectory_text(input);
        assert!(
            !redacted.contains("홍길동"),
            "person name leaked: {redacted}"
        );
        assert!(
            !redacted.contains("역삼동") && !redacted.contains("1203호"),
            "full Korean address / 1203호 tail leaked: {redacted}"
        );
        assert!(
            !redacted.contains("010-0000-0101") && redacted.contains("[REDACTED:PHONE]으로"),
            "Korean particle phone redaction failed: {redacted}"
        );
        assert!(
            !redacted.contains("alias.u01@example.test") && redacted.contains("[REDACTED:EMAIL]로"),
            "Korean particle email redaction failed: {redacted}"
        );
        assert!(
            !redacted.contains("1002-123-456789") && redacted.contains("[REDACTED:ACCT]"),
            "bank account leaked: {redacted}"
        );
        assert!(
            redacted.contains("이름 변경"),
            "UI button label '이름 변경' must NOT be masked: {redacted}"
        );
        assert!(
            redacted.contains("우리 앱 동기화 202601021530"),
            "timestamp must NOT be masked as bank account: {redacted}"
        );

        let val = redact_trajectory_value(&json!({
            "recipient": "수취인: 홍길동",
            "button": "이름 변경"
        }));
        assert!(!val["recipient"].as_str().unwrap().contains("홍길동"));
        assert_eq!(val["button"].as_str().unwrap(), "이름 변경");
    }

    #[test]
    fn lm02_attach_transcript_filters_by_session_window_before_writing_artifact() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-lm02");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root),
            "agent-android",
            "0.11.3",
            "android",
            Some("emu-lm02".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent".into(),
            owner_hash: "lm02hash".into(),
            reason: "window test".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "daemon");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());
        let tok = collector.begin_step("daemon", None, Some(&lease)).unwrap();
        collector.finish_step(
            Some(tok),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true, "observation_id": "obs-lm02"})),
            },
        );
        collector.on_lock_ended_for("lm02hash", 1, "released", "completed");

        let manifest: TrajectoryManifest =
            serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
                .unwrap();
        let mid_ms = manifest.lock.acquired_at_ms;
        let old_iso = format_utc_ms(mid_ms.saturating_sub(2 * 3_600_000));
        let in_win_iso = format_utc_ms(mid_ms);
        let future_iso = format_utc_ms(mid_ms + 2 * 3_600_000);

        let src_path = tmp.path().join("agent_session.jsonl");
        let lines = [
            json!({
                "timestamp": old_iso,
                "type": "user",
                "message": { "role": "user", "content": "Historical mail preview: old inbox item 010-0000-0101" }
            }),
            json!({
                "timestamp": in_win_iso,
                "type": "user",
                "message": { "role": "user", "content": "In-window task: contact 010-0000-0101으로" }
            }),
            json!({
                "timestamp": in_win_iso,
                "type": "assistant",
                "message": { "role": "assistant", "content": "In-window assistant reply" }
            }),
            json!({
                "timestamp": future_iso,
                "type": "user",
                "message": { "role": "user", "content": "Post-session mail preview: unrelated later turn" }
            }),
        ];
        let body = lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&src_path, &body).unwrap();

        let report =
            attach_agent_transcript(&session_dir, &src_path, Some("claude_code"), None, None)
                .unwrap();
        assert!(report.ok);
        let copied_content = fs::read_to_string(&report.stored_transcript_path).unwrap();
        assert!(
            !copied_content.contains("Historical mail preview"),
            "out-of-window historical mail preview must NEVER be copied to transcripts/: {copied_content}"
        );
        assert!(
            !copied_content.contains("Post-session mail preview"),
            "post-session turn must NEVER be copied to transcripts/: {copied_content}"
        );
        assert!(
            copied_content.contains("In-window task")
                && copied_content.contains("In-window assistant reply"),
            "in-window turns must be kept: {copied_content}"
        );
        assert!(
            !copied_content.contains("010-0000-0101")
                && copied_content.contains("[REDACTED:PHONE]으로"),
            "in-window PII must be redacted before writing transcript artifact: {copied_content}"
        );

        // Also test a timestamped transcript with ZERO in-window entries -> 0 lines copied!
        let old_only_path = tmp.path().join("old_only.jsonl");
        fs::write(
            &old_only_path,
            format!(
                "{}\n",
                json!({
                    "timestamp": old_iso,
                    "type": "user",
                    "message": { "role": "user", "content": "Ancient unrelated mail preview" }
                })
            ),
        )
        .unwrap();
        let report2 = attach_agent_transcript(
            &session_dir,
            &old_only_path,
            Some("claude_code"),
            None,
            None,
        )
        .unwrap();
        let copied2_content = fs::read_to_string(&report2.stored_transcript_path).unwrap();
        assert!(
            copied2_content.trim().is_empty(),
            "all-out-of-window timestamped transcript must copy zero lines, got: {copied2_content}"
        );
    }

    #[test]
    fn lm03_fail_closed_lock_torn_utf8_seq_recovery_and_concurrent_appends() {
        let tmp = TempDir::new().unwrap();
        let session_dir = tmp.path().join("session-lm03");
        fs::create_dir_all(&session_dir).unwrap();

        // 1. Fail-closed lock: symlink at `.trajectory.lock` must return Err (`UNSAFE_PATH`).
        #[cfg(unix)]
        {
            let outside = tmp.path().join("outside-target");
            fs::write(&outside, b"keep").unwrap();
            std::os::unix::fs::symlink(&outside, session_dir.join(".trajectory.lock")).unwrap();
            let err = acquire_session_file_lock(&session_dir)
                .err()
                .expect("symlink lock path must fail closed");
            assert_eq!(err.code(), "UNSAFE_PATH");
            fs::remove_file(session_dir.join(".trajectory.lock")).unwrap();
        }

        // 2. Torn non-UTF-8 bytes mid-file must NOT collapse `count_jsonl_lines` to 1/2!
        let make_step_json = |seq: u64| {
            serde_json::to_string(&TrajectoryStep {
                seq,
                ts_ms: 1_750_000_000_000 + seq,
                ts_utc: "2026-12-25T00:00:00Z".into(),
                duration_ms: 5,
                source: "cli".into(),
                method: "observe".into(),
                parent_seq: None,
                control_epoch: 1,
                owner: "tester".into(),
                owner_hash: "lm03hash".into(),
                peer_pid: None,
                peer_uid: None,
                request_id: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                outcome: Some("done".into()),
                error_code: None,
                error_message: None,
                observation_id: Some(format!("obs-{seq}")),
                pre_observation_id: None,
                post_observation_id: None,
                foreground_app: None,
                flag_secure: None,
                resolved_target: None,
                action_feedback: None,
                screen_changed: None,
                screen_dhash_distance: None,
                timing_ms: BTreeMap::new(),
                response: None,
                artifacts: Vec::new(),
            })
            .unwrap()
        };

        let jsonl_path = session_dir.join("trajectory.jsonl");
        let mut raw = Vec::new();
        raw.extend_from_slice(make_step_json(1).as_bytes());
        raw.push(b'\n');
        raw.extend_from_slice(b"\xff\xfe{\"seq\":2,\"torn\":");
        raw.push(b'\n');
        raw.extend_from_slice(make_step_json(5).as_bytes());
        raw.push(b'\n');
        fs::write(&jsonl_path, &raw).unwrap();

        assert_eq!(
            count_jsonl_lines(&jsonl_path),
            5,
            "raw-byte seq scan must recover max_seq=5 across torn UTF-8 bytes"
        );
        let recovered = load_trajectory_steps(&session_dir).unwrap();
        let seqs: Vec<u64> = recovered.iter().map(|s| s.seq).collect();
        assert_eq!(seqs, vec![1, 5]);

        // 3. Concurrent writers sharing the same session directory produce zero JSON interleaving
        //    and strictly unique monotonic seq values via single-buffer write_all + flock.
        let conc_root = tmp.path().join("traj-concurrent");
        let lease = TrajectoryLockSnapshot {
            owner: "conc-agent".into(),
            owner_hash: "conc1234".into(),
            reason: "concurrent test".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        let init = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(conc_root.clone()),
            "agent-android",
            "0.11.3",
            "android",
            Some("emu-conc".into()),
            "cli_local",
            true,
            false,
            true,
        );
        init.on_lock_acquired(&lease, "cli_local");
        let conc_session_dir = PathBuf::from(init.status().active_session_dir.unwrap());
        drop(init);

        std::thread::scope(|s| {
            for worker in 0..4u64 {
                let root_c = conc_root.clone();
                let lease_c = lease.clone();
                s.spawn(move || {
                    for iter in 0..5u64 {
                        let col = TrajectoryCollector::new(
                            TrajectoryConfig::explicit_dir(root_c.clone()),
                            "agent-android",
                            "0.11.3",
                            "android",
                            Some("emu-conc".into()),
                            "cli_local",
                            true,
                            false,
                            true,
                        );
                        let tok = col.begin_step("cli_local", None, Some(&lease_c)).unwrap();
                        col.finish_step(
                            Some(tok),
                            StepRecordInput {
                                method: "observe".into(),
                                peer_pid: None,
                                peer_uid: None,
                                mcp_meta: None,
                                request: json!({"worker": worker, "iter": iter}),
                                ok: true,
                                error_code: None,
                                error_message: None,
                                response: Some(json!({"ok": true})),
                            },
                        );
                    }
                });
            }
        });

        let raw_lines = fs::read_to_string(conc_session_dir.join("trajectory.jsonl")).unwrap();
        let mut seen_seqs = Vec::new();
        for line in raw_lines.lines() {
            let step: TrajectoryStep = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("interleaved/corrupt JSONL line: {e}: {line}"));
            seen_seqs.push(step.seq);
        }
        // 1 lock_acquired lifecycle step + 20 concurrent observe steps = 21 unique monotonic seqs.
        assert_eq!(seen_seqs.len(), 21);
        seen_seqs.sort_unstable();
        assert_eq!(seen_seqs, (1..=21).collect::<Vec<u64>>());
    }

    #[test]
    fn lm04_redact_step_is_intent_first_and_ref_counts_shared_artifacts() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-lm04");
        let collector = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root),
            "agent-android",
            "0.11.3",
            "android",
            Some("emu-lm04".into()),
            "daemon",
            true,
            false,
            true,
        );
        let lease = TrajectoryLockSnapshot {
            owner: "agent".into(),
            owner_hash: "lm04hash".into(),
            reason: "refcount test".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };
        collector.on_lock_acquired(&lease, "daemon");
        let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

        // Identical PNG bytes across step 1 and step 2 trigger SHA-256 artifact deduplication.
        let shared_png = b"\x89PNG\r\n\x1a\nSHARED_DEDUP_FIXTURE_BYTES";
        let unique_ax = br#"{"nodes":[{"text":"step1-only"}]}"#;

        let tok1 = collector.begin_step("daemon", None, Some(&lease)).unwrap();
        collector.stage_artifact_for_step(
            tok1.step_id(),
            true,
            "screenshot",
            "observe",
            "png",
            "image/png",
            shared_png,
            Some(16),
            Some(16),
        );
        collector.stage_artifact_for_step(
            tok1.step_id(),
            false,
            "ax_tree",
            "observe_ax",
            "json",
            "application/json",
            unique_ax,
            None,
            None,
        );
        collector.finish_step(
            Some(tok1),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"step": 1}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true, "observation_id": "obs-1"})),
            },
        );

        let tok2 = collector.begin_step("daemon", None, Some(&lease)).unwrap();
        let dedup_shot_path = collector
            .stage_artifact_for_step(
                tok2.step_id(),
                true,
                "screenshot",
                "observe",
                "png",
                "image/png",
                shared_png,
                Some(16),
                Some(16),
            )
            .expect("SHA-deduped screenshot returns existing artifact path");
        collector.finish_step(
            Some(tok2),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"step": 2}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({
                    "ok": true,
                    "observation_id": "obs-2",
                    "screenshot_artifact": dedup_shot_path
                })),
            },
        );
        collector.on_lock_ended_for("lm04hash", 1, "released", "completed");

        let steps_before = load_trajectory_steps(&session_dir).unwrap();
        let obs_steps: Vec<&TrajectoryStep> = steps_before
            .iter()
            .filter(|s| s.method == "observe")
            .collect();
        assert_eq!(obs_steps.len(), 2);
        let obs1_seq = obs_steps[0].seq;
        let obs2_seq = obs_steps[1].seq;
        let shared_path = obs_steps[0]
            .artifacts
            .iter()
            .find(|a| a.kind == "screenshot")
            .unwrap()
            .path
            .clone();
        let shared_path_step2 = obs_steps[1]
            .response
            .as_ref()
            .and_then(|r| r["screenshot_artifact"].as_str())
            .unwrap()
            .to_string();
        assert_eq!(
            shared_path, shared_path_step2,
            "identical screenshots must be SHA-deduped to the same artifact path"
        );
        let unique_ax_path = obs_steps[0]
            .artifacts
            .iter()
            .find(|a| a.kind == "ax_tree")
            .unwrap()
            .path
            .clone();
        assert!(session_dir.join(&shared_path).exists());
        assert!(session_dir.join(&unique_ax_path).exists());

        // Non-existent seq returns NOT_FOUND without deleting any artifacts.
        let err = redact_trajectory_step(&session_dir, 999, Some("missing")).unwrap_err();
        assert_eq!(err.code(), "NOT_FOUND");
        assert!(session_dir.join(&shared_path).exists());
        assert!(session_dir.join(&unique_ax_path).exists());

        // Redacting obs step 1 deletes unique_ax_path (0 remaining refs), but MUST preserve
        // shared_path because obs step 2 still references it!
        let m1 = redact_trajectory_step(&session_dir, obs1_seq, Some("redact_step_1")).unwrap();
        assert!(m1.annotations.redacted_steps.contains(&obs1_seq));
        assert!(
            !session_dir.join(&unique_ax_path).exists(),
            "unreferenced step-1-only artifact must be deleted"
        );
        assert!(
            session_dir.join(&shared_path).exists(),
            "SHA-deduped artifact still referenced by step 2 must NOT be deleted"
        );

        // Redacting obs step 2 drops remaining references to 0 -> now shared_path IS deleted!
        let m2 = redact_trajectory_step(&session_dir, obs2_seq, Some("redact_step_2")).unwrap();
        assert!(m2.annotations.redacted_steps.contains(&obs2_seq));
        assert!(
            !session_dir.join(&shared_path).exists(),
            "shared artifact must be deleted once zero steps reference it"
        );
    }

    #[tokio::test]
    async fn lm13_reattach_does_not_reuse_consumed_pre_observation_id() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("traj-lm13-reattach");
        let lease = TrajectoryLockSnapshot {
            owner: "cli-agent".into(),
            owner_hash: "lm13hash".into(),
            reason: "lm13 reattach".into(),
            control_epoch: 1,
            expires_at_ms: now_epoch_ms() + 60_000,
        };

        // Process 1: observe -> tap (observe_after=false, consumes obs-1).
        let proc1 = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root.clone()),
            "agent-android",
            "0.11.3",
            "android",
            Some("emu-lm13".into()),
            "cli_local",
            true,
            false,
            true,
        );
        proc1.on_lock_acquired(&lease, "cli_local");
        let session_dir = PathBuf::from(proc1.status().active_session_dir.unwrap());

        let tok_obs = proc1.begin_step("cli_local", None, Some(&lease)).unwrap();
        proc1.finish_step(
            Some(tok_obs),
            StepRecordInput {
                method: "observe".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true, "observation_id": "obs-1"})),
            },
        );
        let tok_act1 = proc1.begin_step("cli_local", None, Some(&lease)).unwrap();
        let staged_first = TRAJECTORY_CALL_CONTEXT
            .scope(
                TrajectoryCallContext {
                    step_id: Some(tok_act1.step_id()),
                    ..Default::default()
                },
                async { proc1.stage_pre_observation_id("obs-1") },
            )
            .await;
        assert!(staged_first);
        proc1.finish_step(
            Some(tok_act1),
            StepRecordInput {
                method: "act".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"action": "tap", "x": 10, "y": 10}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );
        // Same process: attempting to reuse consumed obs-1 on a second mutation returns false.
        let tok_act_same = proc1.begin_step("cli_local", None, Some(&lease)).unwrap();
        let staged_reuse = TRAJECTORY_CALL_CONTEXT
            .scope(
                TrajectoryCallContext {
                    step_id: Some(tok_act_same.step_id()),
                    ..Default::default()
                },
                async { proc1.stage_pre_observation_id("obs-1") },
            )
            .await;
        assert!(
            !staged_reuse,
            "already-consumed observation_id must be rejected on consecutive mutation"
        );
        drop(tok_act_same);
        drop(proc1);

        // Process 2: reattaches and executes another mutation without intervening observe.
        let proc2 = TrajectoryCollector::new(
            TrajectoryConfig::explicit_dir(root),
            "agent-android",
            "0.11.3",
            "android",
            Some("emu-lm13".into()),
            "cli_local",
            true,
            false,
            true,
        );
        let tok_act2 = proc2.begin_step("cli_local", None, Some(&lease)).unwrap();
        proc2.finish_step(
            Some(tok_act2),
            StepRecordInput {
                method: "act".into(),
                peer_pid: None,
                peer_uid: None,
                mcp_meta: None,
                request: json!({"action": "tap", "x": 20, "y": 20}),
                ok: true,
                error_code: None,
                error_message: None,
                response: Some(json!({"ok": true})),
            },
        );
        proc2.on_lock_ended_for("lm13hash", 1, "released", "completed");

        let steps = load_trajectory_steps(&session_dir).unwrap();
        let acts: Vec<&TrajectoryStep> = steps.iter().filter(|s| s.method == "act").collect();
        assert_eq!(acts.len(), 2);
        assert_eq!(acts[0].pre_observation_id.as_deref(), Some("obs-1"));
        assert_eq!(acts[0].post_observation_id, None);
        assert_eq!(
            acts[1].pre_observation_id, None,
            "reattached second mutation must NOT reuse stale obs-1"
        );
    }
}
