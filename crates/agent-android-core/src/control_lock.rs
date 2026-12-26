//! Cooperative multi-session control lock with cross-platform `fs2` locking,
//! event-driven FIFO `wait` handoff, and reversible `KeepAwakeManager`.

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fs2::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::error::{CoreError, CoreResult};
use crate::runtime_paths::{ensure_private_dir, read_private_bytes, write_private_bytes};

pub const SESSION_ENV: &str = "AGENT_ANDROID_SESSION";
pub const LOCK_POLICY_ENV: &str = "AGENT_ANDROID_LOCK_POLICY";
pub const AUTO_LOCK_TTL_ENV: &str = "AGENT_ANDROID_AUTO_LOCK_TTL";
pub const DEFAULT_TTL: u64 = 300;
pub const MAX_TTL: u64 = 3600;
pub const DEFAULT_AUTO_READ_TTL: u64 = 25;
pub const DEFAULT_AUTO_CONTROL_TTL: u64 = 60;
pub const MIN_AUTO_LOCK_TTL: u64 = 5;
pub const MAX_AUTO_LOCK_TTL: u64 = 300;
pub const MAX_AUTO_LEASE_LIFETIME: u64 = 1800;
pub const DEFAULT_WAIT_TIMEOUT: f64 = 300.0;
pub const MAX_WAIT_TIMEOUT: f64 = 3600.0;
pub const DEFAULT_WAIT_INTERVAL: f64 = 0.5;

/// How a control-lock lease was acquired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseMode {
    /// Acquired explicitly via `control_lock(acquire)` / `wait(auto_acquire=true)`.
    #[default]
    Explicit,
    /// Implicitly acquired by `LockPolicy::Auto` on first session-keyed device access.
    /// Uses a short sliding idle TTL capped by `MAX_AUTO_LEASE_LIFETIME` and upgrades
    /// seamlessly in-place on explicit `control_lock(acquire)`.
    Auto,
}

/// Shared vs exclusive lease split: multiple concurrent `Read` leases are allowed simultaneously,
/// while an exclusive `Control` lease is required for device mutations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseKind {
    /// Shared read-only observation lease (multiple concurrent readers allowed).
    Read,
    /// Exclusive mutation lease (single writer; required for device control actions).
    #[default]
    Control,
}

/// Policy governing cooperative human auto-yield when physical touch/key input or
/// foreground app changes are detected while an AI session holds a control lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanAutoYieldPolicy {
    pub enabled: bool,
    pub yield_cooldown_secs: u64,
    pub yield_on_touch: bool,
    pub yield_on_key: bool,
    pub yield_on_foreground_switch: bool,
}

impl Default for HumanAutoYieldPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            yield_cooldown_secs: 15,
            yield_on_touch: true,
            yield_on_key: true,
            yield_on_foreground_switch: true,
        }
    }
}

/// Classification of physical human interaction observed on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HumanInputEventKind {
    Touch,
    Key,
    ForegroundAppSwitch,
    Display0Modal,
}

/// Observed physical human interaction delivered to [`ControlLock::record_human_input_event`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanInputEvent {
    pub kind: HumanInputEventKind,
    #[serde(default)]
    pub timestamp_epoch_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Persisted cooldown marker written when an AI lease yields gracefully to human input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanYieldState {
    pub code: String,
    pub yielded_at: f64,
    pub cooldown_until: f64,
    pub trigger: HumanInputEventKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_owner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Result returned by [`ControlLock::record_human_input_event`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanAutoYieldOutcome {
    pub yielded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_owner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_epoch: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_epoch: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_until: Option<f64>,
    pub reason: String,
}

/// Structured diagnostic for multi-actor foreground or display-modal conflicts
/// (`HUMAN_APP_CONFLICT`, `DISPLAY0_MODAL_ESCAPED`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockConflictDiagnostic {
    pub code: String,
    pub message: String,
    pub hint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_display_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_display_id: Option<u32>,
}

impl LockConflictDiagnostic {
    /// Convert this structured diagnostic into a policy [`CoreError`].
    pub fn into_core_error(self) -> CoreError {
        let details = serde_json::to_value(&self).unwrap_or(serde_json::Value::Null);
        CoreError::with_details(self.code, self.message, Some(self.hint), details)
    }
}

/// Diagnose when a human or background intent switched the foreground app away from the
/// package an active AI session expected (`HUMAN_APP_CONFLICT`).
pub fn diagnose_human_app_conflict(
    expected_package: &str,
    actual_foreground_package: &str,
) -> Option<LockConflictDiagnostic> {
    let exp = expected_package.trim();
    let act = actual_foreground_package.trim();
    if exp.is_empty() || act.is_empty() || exp == act {
        return None;
    }
    Some(LockConflictDiagnostic {
        code: "HUMAN_APP_CONFLICT".into(),
        message: format!(
            "Foreground app switched from expected '{exp}' to '{act}' (possible human interaction)."
        ),
        hint: "Yield control gracefully or re-observe before continuing; do not fight human foreground navigation."
            .into(),
        expected_package: Some(exp.to_string()),
        actual_package: Some(act.to_string()),
        expected_display_id: None,
        actual_display_id: None,
    })
}

/// Diagnose when an automation targeting a VirtualDisplay (`target_display_id > 0`) caused a
/// system/permission/auth modal to escape onto physical display 0 (`DISPLAY0_MODAL_ESCAPED`).
pub fn diagnose_display0_modal_escaped(
    target_display_id: u32,
    modal_display_id: u32,
    modal_window: &str,
) -> Option<LockConflictDiagnostic> {
    if target_display_id == 0 || modal_display_id != 0 {
        return None;
    }
    let win = modal_window.trim();
    let label = if win.is_empty() { "unknown modal" } else { win };
    Some(LockConflictDiagnostic {
        code: "DISPLAY0_MODAL_ESCAPED".into(),
        message: format!(
            "Modal '{label}' escaped onto physical display 0 while automation targeted VirtualDisplay {target_display_id}."
        ),
        hint: "Hand off to the human operator or inspect display 0 before resuming VirtualDisplay actions."
            .into(),
        expected_package: None,
        actual_package: if win.is_empty() {
            None
        } else {
            Some(win.to_string())
        },
        expected_display_id: Some(target_display_id),
        actual_display_id: Some(0),
    })
}

/// Admission policy when a session calls a device operation while no lock is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockPolicy {
    /// Implicitly acquire a short sliding `LeaseMode::Auto` lease when free and
    /// `session_key` is present (and `allow_control` is enabled). Blocks competing
    /// sessions immediately with `CONTROL_LOCKED`. Default for MCP servers and daemon.
    Auto,
    /// Require an active owned lease (`CONTROL_LOCK_NOT_HELD`) before interactive
    /// reads or mutations.
    Strict,
    /// Legacy cooperative mode: only block when another session holds an active lease.
    #[default]
    Advisory,
}

impl LockPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "adaptive" | "sliding" => Some(Self::Auto),
            "strict" | "required" | "mandatory" => Some(Self::Strict),
            "advisory" | "cooperative" | "legacy" | "off" => Some(Self::Advisory),
            _ => None,
        }
    }

    pub fn from_env() -> Option<Self> {
        std::env::var(LOCK_POLICY_ENV)
            .ok()
            .and_then(|v| Self::parse(&v))
    }

    pub fn from_env_or(default: Self) -> Self {
        Self::from_env().unwrap_or(default)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Strict => "strict",
            Self::Advisory => "advisory",
        }
    }

    const fn strictness_rank(self) -> u8 {
        match self {
            Self::Advisory => 0,
            Self::Auto => 1,
            Self::Strict => 2,
        }
    }

    /// Combine two policies monotonically so a looser caller can never downgrade a stricter server
    /// (`Advisory < Auto < Strict`).
    pub fn max_strictness(self, other: Self) -> Self {
        if other.strictness_rank() > self.strictness_rank() {
            other
        } else {
            self
        }
    }
}

fn auto_epoch_uses() -> &'static Mutex<HashMap<PathBuf, (u64, usize)>> {
    static USES: OnceLock<Mutex<HashMap<PathBuf, (u64, usize)>>> = OnceLock::new();
    USES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn canonical_dir_key(dir: &Path) -> PathBuf {
    std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
}

/// Operation class used to determine admission and sliding auto-lease TTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockOpClass {
    /// Passive metadata/health queries (`status`, `devices`, `capabilities`, `doctor`, `apps`, `qa --read-only`).
    PassiveRead,
    /// Screen/AX/ref-updating reads (`observe`, `read`, `ax`, `find`, `icons`, `wait`, `screenshot_fast`).
    InteractiveRead,
    /// Device mutations (`act`, `batch`, `script`, `push`, `record`, `dnd`, `otg`, `vdisplay`).
    Mutating,
    /// Secret injection (`fill_secret`): requires an existing owned lease and NEVER cold-auto-acquires.
    Secret,
    /// Explicit lock management (`control_lock`, `wait_ready`).
    LockControl,
}

/// Process identity used for dead-process lease reclamation (Linux `/proc/<pid>/stat` start ticks
/// guard against PID reuse; pure Rust `#![forbid(unsafe_code)]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_ticks: Option<u64>,
}

/// Read kernel start-time ticks (field 22 of `/proc/<pid>/stat`) on Linux so PID reuse cannot
/// fool liveness checks. Returns `None` on non-Linux or unreadable `/proc`.
pub fn process_start_ticks(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let close_paren = raw.rfind(')')?;
        let rest = raw.get(close_paren + 1..)?.trim();
        rest.split_whitespace().nth(19)?.parse::<u64>().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// Capture the current process's PID and (on Linux) boot-relative start ticks.
pub fn current_process_identity() -> ProcessIdentity {
    let pid = std::process::id();
    ProcessIdentity {
        pid,
        start_ticks: process_start_ticks(pid),
    }
}

/// Stable caller identity resolved for raw CLI invocations so consecutive commands from the
/// same terminal or AI agent harness share one sliding `LeaseMode::Auto` lock & trajectory
/// session while remaining mutually excluded from competing callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliSessionIdentity {
    pub session_key: String,
    pub owner_hint: Option<String>,
    pub owner_process: Option<ProcessIdentity>,
    pub explicit: bool,
}

const HARNESS_SESSION_ENV_VARS: &[(&str, &str)] = &[
    ("HERMES_SESSION_ID", "hermes"),
    ("HERMES_UI_SESSION_ID", "hermes"),
    ("CLAUDE_SESSION_ID", "claude"),
    ("CODEX_THREAD_ID", "codex"),
    ("T3CODE_THREAD_ID", "t3"),
    ("T3_THREAD_ID", "t3"),
    ("AGENT_SESSION_ID", "agent"),
    ("TERM_SESSION_ID", "term"),
];

fn sanitize_identity_token(raw: &str) -> String {
    let trimmed = raw.trim();
    let cleaned: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    if cleaned.len() <= 64 && !cleaned.is_empty() {
        cleaned
    } else {
        let mut h = Sha256::new();
        h.update(trimmed.as_bytes());
        h.finalize()
            .iter()
            .take(12)
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

#[cfg(target_os = "linux")]
fn sanitize_comm_name(comm: &str) -> String {
    let cleaned: String = comm
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(24)
        .collect();
    if cleaned.is_empty() {
        "proc".to_string()
    } else {
        cleaned
    }
}

#[cfg(any(target_os = "linux", test))]
fn is_ephemeral_cli_wrapper(comm: &str, cmdline: &[String]) -> bool {
    let base = comm.trim().trim_start_matches('-').to_ascii_lowercase();
    if matches!(
        base.as_str(),
        "env"
            | "timeout"
            | "stdbuf"
            | "nohup"
            | "nice"
            | "ionice"
            | "setsid"
            | "xargs"
            | "script"
            | "sudo"
            | "doas"
    ) {
        return true;
    }
    if matches!(
        base.as_str(),
        "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh" | "fish"
    ) {
        return cmdline.iter().skip(1).any(|arg| {
            arg == "-c"
                || (arg.starts_with('-')
                    && !arg.starts_with("--")
                    && arg.len() <= 8
                    && arg.ends_with('c'))
        });
    }
    false
}

#[cfg(target_os = "linux")]
fn read_proc_stat_entry(pid: u32) -> Option<(String, u32, Option<u64>)> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let open_paren = raw.find('(')?;
    let close_paren = raw.rfind(')')?;
    if close_paren <= open_paren {
        return None;
    }
    let comm = raw[open_paren + 1..close_paren].to_string();
    let rest = raw.get(close_paren + 1..)?.trim();
    let mut fields = rest.split_whitespace();
    let _state = fields.next()?;
    let ppid = fields.next()?.parse::<u32>().ok()?;
    let start_ticks = fields.nth(17).and_then(|s| s.parse::<u64>().ok());
    Some((comm, ppid, start_ticks))
}

#[cfg(target_os = "linux")]
fn read_proc_cmdline(pid: u32) -> Vec<String> {
    let Ok(bytes) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
        return Vec::new();
    };
    bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

/// Walk upward from `start_pid`'s parent on Linux (`/proc`, zero `unsafe`) to locate the nearest
/// stable non-wrapper anchor process (e.g., an interactive shell or long-lived AI agent harness
/// above ephemeral `bash -c` command wrappers). Returns `None` on non-Linux or if only PID 1 /
/// `systemd` / `init` sits above `start_pid`.
pub fn resolve_anchor_process_for_pid(start_pid: u32) -> Option<(ProcessIdentity, String)> {
    #[cfg(target_os = "linux")]
    {
        let (_, mut pid, _) = read_proc_stat_entry(start_pid)?;
        for _ in 0..16 {
            if pid <= 1 {
                return None;
            }
            let (comm, ppid, start_ticks) = read_proc_stat_entry(pid)?;
            let comm_lower = comm.trim().trim_start_matches('-').to_ascii_lowercase();
            if matches!(comm_lower.as_str(), "systemd" | "init") {
                return None;
            }
            let cmdline = read_proc_cmdline(pid);
            if !is_ephemeral_cli_wrapper(&comm, &cmdline) {
                return Some((
                    ProcessIdentity { pid, start_ticks },
                    sanitize_comm_name(&comm),
                ));
            }
            if ppid == pid || ppid <= 1 {
                return None;
            }
            pid = ppid;
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = start_pid;
        None
    }
}

/// Kernel-verify a `cli-proc-<pid>-<ticks>` session key against the daemon's real IPC `peer_pid`
/// so short-lived CLI calls over IPC can safely bind liveness to their long-lived ancestor
/// without ever trusting client-supplied PIDs.
pub fn verify_cli_proc_owner_for_peer(peer_pid: u32, session_key: &str) -> Option<ProcessIdentity> {
    let rest = session_key.strip_prefix("cli-proc-")?;
    let (pid_str, ticks_str) = rest.split_once('-')?;
    let claimed_pid = pid_str.parse::<u32>().ok()?;
    let claimed_ticks = ticks_str.parse::<u64>().ok()?;
    let (anchor, _) = resolve_anchor_process_for_pid(peer_pid)?;
    if anchor.pid == claimed_pid && anchor.start_ticks.unwrap_or(0) == claimed_ticks {
        Some(anchor)
    } else {
        None
    }
}

/// Resolve a stable CLI caller identity for `LockPolicy::Auto`:
/// 1. Explicit `--session` or `AGENT_ANDROID_SESSION` (`explicit = true`, `owner_process = None`).
/// 2. Well-known AI agent / terminal session env vars (`HERMES_SESSION_ID`, `CLAUDE_SESSION_ID`,
///    `CODEX_THREAD_ID`, `T3CODE_THREAD_ID`, `T3_THREAD_ID`, `AGENT_SESSION_ID`,
///    `TERM_SESSION_ID`, `TMUX_PANE`).
/// 3. Nearest stable ancestor process (`cli-proc-<pid>-<start_ticks>`, `owner_process = Some`).
/// 4. Fallback `cli-pid-<current_pid>`.
pub fn resolve_cli_session_identity(explicit: Option<&str>) -> CliSessionIdentity {
    resolve_cli_session_identity_with_inputs(
        explicit,
        |k| std::env::var(k).ok(),
        || resolve_anchor_process_for_pid(std::process::id()),
        std::process::id(),
    )
}

pub fn resolve_cli_session_identity_with_inputs<E, A>(
    explicit: Option<&str>,
    env_get: E,
    anchor_probe: A,
    current_pid: u32,
) -> CliSessionIdentity
where
    E: Fn(&str) -> Option<String>,
    A: FnOnce() -> Option<(ProcessIdentity, String)>,
{
    if let Some(sk) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return CliSessionIdentity {
            session_key: sk.to_string(),
            owner_hint: None,
            owner_process: None,
            explicit: true,
        };
    }
    if let Some(sk) = env_get(SESSION_ENV)
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return CliSessionIdentity {
            session_key: sk.to_string(),
            owner_hint: None,
            owner_process: None,
            explicit: true,
        };
    }
    for (var, tag) in HARNESS_SESSION_ENV_VARS {
        if let Some(raw) = env_get(var)
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let token = sanitize_identity_token(raw);
            return CliSessionIdentity {
                session_key: format!("cli-{tag}-{token}"),
                owner_hint: Some(format!("cli:{tag}")),
                owner_process: None,
                explicit: false,
            };
        }
    }
    if let Some(pane) = env_get("TMUX_PANE")
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let server_pid = env_get("TMUX")
            .as_deref()
            .and_then(|v| v.split(',').nth(1))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sanitize_identity_token);
        let pane_tok = sanitize_identity_token(pane);
        let session_key = match server_pid {
            Some(spid) => format!("cli-tmux-{spid}-{pane_tok}"),
            None => format!("cli-tmux-{pane_tok}"),
        };
        return CliSessionIdentity {
            session_key,
            owner_hint: Some("cli:tmux".to_string()),
            owner_process: None,
            explicit: false,
        };
    }
    if let Some((anchor, comm)) = anchor_probe() {
        let ticks = anchor.start_ticks.unwrap_or(0);
        return CliSessionIdentity {
            session_key: format!("cli-proc-{}-{ticks}", anchor.pid),
            owner_hint: Some(format!("cli:{comm}-{}", anchor.pid)),
            owner_process: Some(anchor),
            explicit: false,
        };
    }
    CliSessionIdentity {
        session_key: format!("cli-pid-{current_pid}"),
        owner_hint: Some(format!("cli:pid-{current_pid}")),
        owner_process: None,
        explicit: false,
    }
}

/// Pure-Rust zero-`unsafe` check for whether a process-bound lease owner is provably dead.
///
/// Returns `true` ONLY when the process is provably gone, zombie (`Z`/`X`), or its PID was
/// reused (`starttime != expected_start_ticks`). Fails safe (`false`) on permission errors or
/// non-Linux platforms so live leases are never prematurely reclaimed.
pub fn is_process_dead(pid: u32, expected_start_ticks: Option<u64>) -> bool {
    if pid == 0 {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
            Ok(raw) => {
                let Some(close_paren) = raw.rfind(')') else {
                    return false;
                };
                let Some(rest) = raw.get(close_paren + 1..).map(str::trim) else {
                    return false;
                };
                let mut fields = rest.split_whitespace();
                let state = fields.next().unwrap_or("");
                if matches!(state, "Z" | "X" | "x") {
                    return true;
                }
                if let Some(expected) = expected_start_ticks {
                    if let Some(actual) = fields.nth(18).and_then(|s| s.parse::<u64>().ok()) {
                        return actual != expected;
                    }
                }
                false
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pid, expected_start_ticks);
        false
    }
}

fn resolved_auto_ttls() -> (u64, u64) {
    let control_ttl = std::env::var(AUTO_LOCK_TTL_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|v| v.clamp(MIN_AUTO_LOCK_TTL, MAX_AUTO_LOCK_TTL))
        .unwrap_or(DEFAULT_AUTO_CONTROL_TTL);
    let read_ttl = DEFAULT_AUTO_READ_TTL.min(control_ttl);
    (read_ttl, control_ttl)
}

/// Request parameters for atomic `ControlLock::admit_or_auto_acquire`.
#[derive(Debug, Clone)]
pub struct AutoAdmitRequest<'a> {
    pub policy: LockPolicy,
    pub op_class: LockOpClass,
    pub allow_auto_acquire: bool,
    pub session_key: Option<&'a str>,
    pub owner_hint: Option<&'a str>,
    pub reason_hint: &'a str,
    pub owner_process: Option<ProcessIdentity>,
    pub ttl_override: Option<u64>,
}

/// Result of `ControlLock::admit_or_auto_acquire`.
#[derive(Debug, Clone)]
pub enum AdmitOutcome {
    /// Caller already owned an active lease (slid forward if `mode == LeaseMode::Auto`).
    AlreadyHeld {
        mode: LeaseMode,
        renewed: bool,
        control_epoch: u64,
        snapshot: Option<crate::trajectory::TrajectoryLockSnapshot>,
    },
    /// Lock was free and `LockPolicy::Auto` atomically acquired a new short sliding lease.
    AutoAcquired {
        snapshot: crate::trajectory::TrajectoryLockSnapshot,
        previous: Option<crate::trajectory::TrajectoryLockSnapshot>,
        control_epoch: u64,
    },
    /// Lock was free and caller was admitted without acquiring a lease (advisory/read-only/anonymous).
    UnheldAdmitted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredLease {
    owner_key: String,
    owner: String,
    reason: String,
    expires_at: f64,
    #[serde(default)]
    epoch: u64,
    #[serde(default)]
    mode: LeaseMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    owner_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    owner_pid_start_ticks: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_expires_at: Option<f64>,
}

/// Public control-lock status (omits private `owner_key`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublicLease {
    pub owner: String,
    pub reason: String,
    pub expires_at: f64,
    pub mine: bool,
    #[serde(default)]
    pub epoch: u64,
    #[serde(default)]
    pub mode: LeaseMode,
    #[serde(default)]
    pub kind: LeaseKind,
}

/// Public view of one shared read lease (`LeaseKind::Read`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublicReadLease {
    pub owner: String,
    pub reason: String,
    pub expires_at: f64,
    pub mine: bool,
    pub kind: LeaseKind,
}

/// Response returned for shared read-lease operations (`acquire_read_lease` / `release_read_lease`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadLeaseResponse {
    pub ok: bool,
    pub kind: LeaseKind,
    pub active_read_leases: Vec<PublicReadLease>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlLockResponse {
    pub ok: bool,
    pub control_lock: Option<PublicLease>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_awake_active: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_epoch: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitLockOptions {
    pub session_key: Option<String>,
    pub owner: Option<String>,
    pub reason: Option<String>,
    pub ttl: Option<u64>,
    #[serde(default)]
    pub auto_acquire: bool,
    pub timeout: Option<f64>,
    pub interval: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlLockWaitResponse {
    pub ok: bool,
    pub waited_s: f64,
    pub timed_out: bool,
    pub acquired: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub already_mine: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_lock: Option<PublicLease>,
    pub control_lock: Option<PublicLease>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_epoch: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_awake_active: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

struct LockWaiter {
    notify: Notify,
    active: AtomicBool,
}

impl LockWaiter {
    fn new() -> Self {
        Self {
            notify: Notify::new(),
            active: AtomicBool::new(true),
        }
    }

    fn wake(&self) {
        if self.active.load(Ordering::Acquire) {
            self.notify.notify_one();
        }
    }
}

struct LockCoordinator {
    waiters: Mutex<HashMap<PathBuf, VecDeque<Arc<LockWaiter>>>>,
}

impl LockCoordinator {
    fn global() -> &'static Self {
        static INST: OnceLock<LockCoordinator> = OnceLock::new();
        INST.get_or_init(|| Self {
            waiters: Mutex::new(HashMap::new()),
        })
    }

    fn norm(dir: &Path) -> PathBuf {
        std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
    }

    fn register(&self, dir: &Path, waiter: Arc<LockWaiter>) {
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        map.entry(key).or_default().push_back(waiter);
    }

    fn unregister(&self, dir: &Path, waiter: &Arc<LockWaiter>) {
        waiter.active.store(false, Ordering::Release);
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        if let Some(q) = map.get_mut(&key) {
            q.retain(|w| !Arc::ptr_eq(w, waiter) && w.active.load(Ordering::Acquire));
            if q.is_empty() {
                map.remove(&key);
            }
        }
    }

    fn is_head(&self, dir: &Path, waiter: &Arc<LockWaiter>) -> bool {
        let key = Self::norm(dir);
        let mut map = self.waiters.lock().unwrap();
        let Some(q) = map.get_mut(&key) else {
            return true;
        };
        while let Some(front) = q.front() {
            if !front.active.load(Ordering::Acquire) {
                q.pop_front();
            } else {
                break;
            }
        }
        match q.front() {
            Some(front) => Arc::ptr_eq(front, waiter),
            None => {
                map.remove(&key);
                true
            }
        }
    }

    fn notify_next(&self, dir: &Path) {
        let key = Self::norm(dir);
        let target = {
            let mut map = self.waiters.lock().unwrap();
            let Some(q) = map.get_mut(&key) else {
                return;
            };
            while let Some(front) = q.front() {
                if !front.active.load(Ordering::Acquire) {
                    q.pop_front();
                } else {
                    break;
                }
            }
            let target = q.front().cloned();
            if target.is_none() {
                map.remove(&key);
            }
            target
        };
        if let Some(w) = target {
            w.wake();
        }
    }
}

struct WaiterGuard {
    dir: PathBuf,
    waiter: Arc<LockWaiter>,
    acquired: bool,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        LockCoordinator::global().unregister(&self.dir, &self.waiter);
        if !self.acquired {
            LockCoordinator::global().notify_next(&self.dir);
        }
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn now_epoch_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn hash_session_key(session_key: &str) -> String {
    let mut h = Sha256::new();
    h.update(session_key.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn resolve_session_key(explicit: Option<&str>) -> Option<String> {
    if let Some(s) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(s.to_string());
    }
    std::env::var(SESSION_ENV)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Sanitize an Android device serial (USB serial, `emulator-5554`, or TCP `host:port`) into a
/// collision-resistant single path component safe for `<runtime_dir>/devices/<serial>/`.
pub fn sanitize_serial_for_path(serial: &str) -> String {
    let trimmed = serial.trim();
    if trimmed.is_empty() {
        return "default".to_string();
    }
    let mut cleaned = String::with_capacity(trimmed.len().min(48));
    let mut modified = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
            if cleaned.len() < 48 {
                cleaned.push(ch);
            } else {
                modified = true;
            }
        } else {
            modified = true;
            if cleaned.len() < 48 {
                cleaned.push('_');
            }
        }
    }
    if cleaned.is_empty() || cleaned.chars().all(|c| c == '_' || c == '.') {
        cleaned = "device".to_string();
        modified = true;
    }
    if modified {
        let mut h = Sha256::new();
        h.update(trimmed.as_bytes());
        let suffix: String = h
            .finalize()
            .iter()
            .take(6)
            .map(|b| format!("{b:02x}"))
            .collect();
        format!("{cleaned}-{suffix}")
    } else {
        cleaned
    }
}

/// Cooperative exclusive Android control lock with `fs2` gate + monotonic `control_epoch` + FIFO `wait`.
#[derive(Debug, Clone)]
pub struct ControlLock {
    directory: PathBuf,
    state_path: PathBuf,
    read_leases_path: PathBuf,
    human_yield_path: PathBuf,
    gate_path: PathBuf,
    epoch_path: PathBuf,
    session_epochs_path: PathBuf,
}

impl ControlLock {
    pub fn new(runtime_dir: &Path, mock: bool) -> Self {
        let dir = runtime_dir.join(if mock {
            "mock-control"
        } else {
            "device-control"
        });
        Self::in_dir(dir)
    }

    /// Partition control locks by device serial under `<runtime_dir>/devices/<sanitized_serial>/`
    /// so concurrent multi-device fleets/canvases never serialize unrelated devices on a single
    /// global `lease.json`. Falls back to [`ControlLock::new`] when `serial` is `None`/empty to
    /// preserve single-device backward compatibility.
    pub fn for_serial(runtime_dir: &Path, mock: bool, serial: Option<&str>) -> Self {
        let Some(raw) = serial.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::new(runtime_dir, mock);
        };
        let sanitized = sanitize_serial_for_path(raw);
        let dir = runtime_dir.join("devices").join(sanitized).join(if mock {
            "mock-control"
        } else {
            "device-control"
        });
        Self::in_dir(dir)
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn in_dir(directory: PathBuf) -> Self {
        let state_path = directory.join("lease.json");
        let read_leases_path = directory.join("read_leases.json");
        let human_yield_path = directory.join("human_yield.json");
        let gate_path = directory.join("gate");
        let epoch_path = directory.join("control_epoch.seq");
        let session_epochs_path = directory.join("session_epochs.json");
        Self {
            directory,
            state_path,
            read_leases_path,
            human_yield_path,
            gate_path,
            epoch_path,
            session_epochs_path,
        }
    }

    fn open_gate(&self) -> CoreResult<File> {
        ensure_private_dir(&self.directory)?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&self.gate_path)?;
        Ok(file)
    }

    fn read_lease(&self) -> CoreResult<Option<StoredLease>> {
        match read_private_bytes(&self.state_path)? {
            Some(bytes) => Ok(serde_json::from_slice(&bytes).ok()),
            None => Ok(None),
        }
    }

    fn write_lease(&self, lease: &StoredLease) -> CoreResult<()> {
        let bytes = serde_json::to_vec(lease)?;
        write_private_bytes(&self.state_path, &bytes)
    }

    fn read_session_epochs(&self) -> CoreResult<HashMap<String, u64>> {
        match read_private_bytes(&self.session_epochs_path)? {
            Some(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_default()),
            None => Ok(HashMap::new()),
        }
    }

    fn write_session_epochs(&self, map: &HashMap<String, u64>) -> CoreResult<()> {
        let bytes = serde_json::to_vec(map)?;
        write_private_bytes(&self.session_epochs_path, &bytes)
    }

    fn record_persisted_session_epoch(&self, owner_hash: &str, epoch: u64) -> CoreResult<()> {
        if epoch == 0 {
            return Ok(());
        }
        let mut map = self.read_session_epochs()?;
        map.insert(owner_hash.to_string(), epoch);
        if map.len() > 256 {
            let mut entries: Vec<(String, u64)> = map.into_iter().collect();
            entries.sort_by_key(|(_, ep)| std::cmp::Reverse(*ep));
            entries.truncate(128);
            map = entries.into_iter().collect();
        }
        self.write_session_epochs(&map)
    }

    fn clear_persisted_session_epoch(&self, owner_hash: &str) -> CoreResult<()> {
        let mut map = self.read_session_epochs()?;
        if map.remove(owner_hash).is_some() {
            self.write_session_epochs(&map)?;
        }
        Ok(())
    }

    /// Return the last control epoch issued to `session_key` (persisted across fresh CLI
    /// processes so a preempted or E-STOP'd session cannot bypass fencing by omitting
    /// `--control-epoch`). Returns `0` when the session has no prior un-released epoch.
    pub fn persisted_session_epoch(&self, session_key: Option<&str>) -> CoreResult<u64> {
        let Some(raw) = session_key.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(0);
        };
        let hash = hash_session_key(raw);
        let map = self.read_session_epochs()?;
        Ok(map.get(&hash).copied().unwrap_or(0))
    }

    fn read_epoch_seq(&self) -> CoreResult<u64> {
        match read_private_bytes(&self.epoch_path)? {
            Some(bytes) => {
                let text = String::from_utf8(bytes).map_err(|_| {
                    CoreError::coded(
                        "CORRUPT_CONTROL_EPOCH",
                        "Invalid UTF-8 in control_epoch.seq",
                    )
                })?;
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    return Ok(0);
                }
                trimmed.parse::<u64>().map_err(|_| {
                    CoreError::coded(
                        "CORRUPT_CONTROL_EPOCH",
                        "Invalid integer in control_epoch.seq",
                    )
                })
            }
            None => Ok(0),
        }
    }

    fn write_epoch_seq(&self, epoch: u64) -> CoreResult<()> {
        write_private_bytes(&self.epoch_path, epoch.to_string().as_bytes())
    }

    fn next_monotonic_epoch(&self, floor: u64) -> CoreResult<u64> {
        let cur = self.read_epoch_seq()?.max(floor);
        let next = cur.saturating_add(1).max(1);
        self.write_epoch_seq(next)?;
        Ok(next)
    }

    fn normalize_caller_hash(session_key: Option<&str>) -> Option<String> {
        session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(hash_session_key)
    }

    fn is_lease_owner_dead(lease: &StoredLease) -> bool {
        lease
            .owner_pid
            .is_some_and(|pid| is_process_dead(pid, lease.owner_pid_start_ticks))
    }

    fn is_lease_expired(lease: &StoredLease) -> bool {
        lease.expires_at <= now_epoch_f64() || Self::is_lease_owner_dead(lease)
    }

    fn stored_to_trajectory_snapshot(
        lease: &StoredLease,
    ) -> crate::trajectory::TrajectoryLockSnapshot {
        let owner_hash: String = lease.owner_key.chars().take(16).collect();
        let expires_at_ms = if lease.expires_at.is_finite() && lease.expires_at > 0.0 {
            (lease.expires_at * 1000.0).round() as u64
        } else {
            0
        };
        crate::trajectory::TrajectoryLockSnapshot {
            owner: lease.owner.clone(),
            owner_hash,
            reason: lease.reason.clone(),
            control_epoch: lease.epoch,
            expires_at_ms,
        }
    }

    /// Return the current persisted monotonic control epoch (`0` before first acquisition).
    pub fn current_epoch(&self) -> CoreResult<u64> {
        let seq = self.read_epoch_seq()?;
        let active_epoch = self
            .read_lease()?
            .filter(|l| !Self::is_lease_expired(l))
            .map(|l| l.epoch)
            .unwrap_or(0);
        Ok(seq.max(active_epoch))
    }

    /// Return `true` when an unexpired live control lease is currently held.
    pub fn has_active_lease(&self) -> CoreResult<bool> {
        Ok(self
            .read_lease()?
            .is_some_and(|l| !Self::is_lease_expired(&l)))
    }

    /// Return the current control epoch when a lease is active or after an E-STOP/preemption bump.
    pub fn current_epoch_if_active_or_bumped(&self) -> CoreResult<u64> {
        self.current_epoch()
    }

    fn to_public(lease: Option<&StoredLease>, caller_key: Option<&str>) -> Option<PublicLease> {
        let l = lease?;
        Some(PublicLease {
            owner: l.owner.clone(),
            reason: l.reason.clone(),
            expires_at: l.expires_at,
            mine: caller_key.is_some_and(|k| k == l.owner_key),
            epoch: l.epoch,
            mode: l.mode,
            kind: LeaseKind::Control,
        })
    }

    fn deny(lease: &StoredLease, caller_key: Option<&str>) -> CoreError {
        let remaining_s = ((lease.expires_at - now_epoch_f64()).max(0.0) * 10.0).round() / 10.0;
        let mode_note = if lease.mode == LeaseMode::Auto {
            " (auto sliding lease)"
        } else {
            ""
        };
        let hint = format!(
            "Wait for {} to finish (~{:.0}s remaining{mode_note}) by calling `android_control_lock(operation=\"wait\", auto_acquire=true, reason=\"...\")` or `agent-android --allow-control lock wait --auto-acquire --reason \"...\"` (event-driven FIFO queue; never busy-poll).",
            lease.owner,
            remaining_s.ceil()
        );
        CoreError::with_details(
            "CONTROL_LOCKED",
            format!(
                "Control is held by {} (~{:.0}s remaining{mode_note}): {}",
                lease.owner,
                remaining_s.ceil(),
                lease.reason
            ),
            Some(hint),
            serde_json::json!({
                "control_lock": Self::to_public(Some(lease), caller_key),
                "remaining_s": remaining_s,
                "mode": lease.mode,
            }),
        )
    }

    fn deny_not_held(method: &str) -> CoreError {
        CoreError::with_details(
            "CONTROL_LOCK_NOT_HELD",
            format!("Active control lock required before executing '{method}' (lock_policy=strict)."),
            Some(
                "Acquire the lock first with a descriptive reason so competing sessions know what task is using the device: `android_control_lock(operation=\"acquire\", reason=\"...\")` (or `agent-android --allow-control lock acquire --reason \"...\"`), then release when finished."
                    .into(),
            ),
            serde_json::json!({ "method": method }),
        )
    }

    pub fn status(&self, session_key: Option<&str>) -> CoreResult<Option<PublicLease>> {
        let caller_hash = Self::normalize_caller_hash(session_key);
        let mut lease = self.read_lease()?;
        let mut cleared = false;
        if lease.as_ref().is_some_and(Self::is_lease_expired) {
            if let Ok(gate) = self.open_gate() {
                if gate.try_lock_exclusive().is_ok() {
                    // Re-read under exclusive gate to prevent TOCTOU deletion of a freshly acquired lease.
                    match self.read_lease() {
                        Ok(Some(fresh)) if !Self::is_lease_expired(&fresh) => {
                            lease = Some(fresh);
                        }
                        Ok(Some(_)) => {
                            let _ = std::fs::remove_file(&self.state_path);
                            lease = None;
                            cleared = true;
                        }
                        Ok(None) => {
                            lease = None;
                        }
                        Err(e) => {
                            let _ = FileExt::unlock(&gate);
                            return Err(e);
                        }
                    }
                    let _ = FileExt::unlock(&gate);
                }
            }
        }
        if cleared {
            LockCoordinator::global().notify_next(&self.directory);
        }
        Ok(Self::to_public(lease.as_ref(), caller_hash.as_deref()))
    }

    /// Return a redacted snapshot of the currently active (unexpired) control lock for trajectory
    /// session binding (never exposes raw `session_key`; uses 16-char SHA-256 prefix of `owner_key`).
    pub fn active_lease_snapshot(
        &self,
    ) -> CoreResult<Option<crate::trajectory::TrajectoryLockSnapshot>> {
        let Some(lease) = self.read_lease()? else {
            return Ok(None);
        };
        if Self::is_lease_expired(&lease) {
            return Ok(None);
        }
        Ok(Some(Self::stored_to_trajectory_snapshot(&lease)))
    }

    pub(crate) fn validate_acquire_params(
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<(String, String, String, u64)> {
        let raw_key = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "SESSION_REQUIRED",
                    format!(
                        "Provide session_key or set {SESSION_ENV} to a private per-session key."
                    ),
                )
            })?;
        if raw_key.len() > 512 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Session key must contain 1-512 characters.",
            ));
        }
        let caller_hash = hash_session_key(raw_key);
        let reason_str = reason
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 512)
            .ok_or_else(|| {
                CoreError::with_hint(
                    "INVALID_PARAMS",
                    "Provide a non-empty lock reason (1-512 characters) describing the task so competing sessions know why the device is locked.",
                    "Pass `--reason \"...\"` (CLI) or `reason=\"...\"` (MCP), e.g. `agent-android --allow-control lock acquire --reason \"...\"`.",
                )
            })?;
        let ttl_val = ttl.unwrap_or(DEFAULT_TTL);
        if !(1..=MAX_TTL).contains(&ttl_val) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Lock TTL must be 1-{MAX_TTL} seconds."),
            ));
        }
        let owner_str = owner
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("session-{}", &caller_hash[..10]));
        if owner_str.len() > 128 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Owner label must be at most 128 characters.",
            ));
        }
        Ok((caller_hash, owner_str, reason_str.to_string(), ttl_val))
    }

    pub fn change(
        &self,
        operation: &str,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<ControlLockResponse> {
        self.change_with_process(operation, session_key, owner, reason, ttl, None)
    }

    /// Like [`Self::change`], optionally binding an acquired lease to a long-lived owner process
    /// (e.g. an MCP server) so crashed/killed processes are reclaimed immediately without waiting
    /// for full TTL expiry.
    pub fn change_with_process(
        &self,
        operation: &str,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockResponse> {
        let op = operation.trim().to_ascii_lowercase();
        if op == "status" || op.is_empty() {
            let lock_status = self.status(session_key)?;
            let epoch = lock_status
                .as_ref()
                .map(|l| l.epoch)
                .or_else(|| self.current_epoch().ok());
            return Ok(ControlLockResponse {
                ok: true,
                control_lock: lock_status,
                keep_awake_active: None,
                control_epoch: epoch,
            });
        }
        if op != "acquire" && op != "release" {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Expected acquire, release, wait or status.",
            ));
        }

        let (caller_hash, acquire_meta) = if op == "acquire" {
            let (hash, owner_str, reason_str, ttl_val) =
                Self::validate_acquire_params(session_key, owner, reason, ttl)?;
            (hash, Some((owner_str, reason_str, ttl_val)))
        } else {
            let raw_key = session_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    CoreError::coded(
                        "SESSION_REQUIRED",
                        format!(
                            "Provide session_key or set {SESSION_ENV} to a private per-session key."
                        ),
                    )
                })?;
            (hash_session_key(raw_key), None)
        };

        let gate = self.open_gate()?;
        gate.try_lock_exclusive().map_err(|_| {
            CoreError::coded(
                "CONTROL_BUSY",
                "A device operation is in progress. Retry when it finishes.",
            )
        })?;

        let mut released = false;
        let result = (|| {
            let mut lease = self.read_lease()?;
            if lease.as_ref().is_some_and(Self::is_lease_expired) {
                let _ = std::fs::remove_file(&self.state_path);
                lease = None;
                released = true;
            }
            if let Some(ref existing) = lease {
                if existing.owner_key != caller_hash {
                    return Err(Self::deny(existing, Some(&caller_hash)));
                }
            }
            if op == "release" {
                if lease.is_none() {
                    // Idempotent no-op when no active lease exists (never bumps epoch or disrupts others).
                    let cur_epoch = self.current_epoch().ok();
                    return Ok(ControlLockResponse {
                        ok: true,
                        control_lock: None,
                        keep_awake_active: None,
                        control_epoch: cur_epoch,
                    });
                }
                let _ = std::fs::remove_file(&self.state_path);
                let _ = self.clear_persisted_session_epoch(&caller_hash);
                self.clear_epoch_uses();
                released = true;
                let cur_epoch = self.current_epoch().ok();
                return Ok(ControlLockResponse {
                    ok: true,
                    control_lock: None,
                    keep_awake_active: None,
                    control_epoch: cur_epoch,
                });
            }
            let (owner_str, reason_str, ttl_val) = acquire_meta.unwrap();
            let epoch = match lease {
                Some(ref existing) if existing.owner_key == caller_hash && existing.epoch >= 1 => {
                    existing.epoch
                }
                _ => self.next_monotonic_epoch(0)?,
            };
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now_epoch_f64() + ttl_val as f64,
                epoch,
                mode: LeaseMode::Explicit,
                owner_pid: owner_process.map(|p| p.pid),
                owner_pid_start_ticks: owner_process.and_then(|p| p.start_ticks),
                max_expires_at: None,
            };
            self.write_lease(&new_lease)?;
            self.record_persisted_session_epoch(&caller_hash, epoch)?;
            Ok(ControlLockResponse {
                ok: true,
                control_lock: Self::to_public(Some(&new_lease), Some(&caller_hash)),
                keep_awake_active: Some(true),
                control_epoch: Some(epoch),
            })
        })();

        let _ = FileExt::unlock(&gate);
        if released && (op == "release" || result.is_err()) {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    pub async fn wait(&self, opts: &WaitLockOptions) -> CoreResult<ControlLockWaitResponse> {
        self.wait_with_process(opts, None).await
    }

    /// Like [`Self::wait`], binding any auto-acquired lease to `owner_process` for dead-PID reclamation.
    pub async fn wait_with_process(
        &self,
        opts: &WaitLockOptions,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockWaitResponse> {
        let timeout_s = opts.timeout.unwrap_or(DEFAULT_WAIT_TIMEOUT);
        if !timeout_s.is_finite() || timeout_s <= 0.0 || timeout_s > MAX_WAIT_TIMEOUT {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("timeout must be in (0, {MAX_WAIT_TIMEOUT}], got {timeout_s}"),
            ));
        }
        let interval_s = opts.interval.unwrap_or(DEFAULT_WAIT_INTERVAL);
        if !interval_s.is_finite() || !(0.05..=60.0).contains(&interval_s) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("interval must be in [0.05, 60.0], got {interval_s}"),
            ));
        }
        if opts.auto_acquire {
            Self::validate_acquire_params(
                opts.session_key.as_deref(),
                opts.owner.as_deref(),
                opts.reason.as_deref(),
                opts.ttl,
            )?;
        }
        ensure_private_dir(&self.directory)?;

        let waiter = Arc::new(LockWaiter::new());
        LockCoordinator::global().register(&self.directory, Arc::clone(&waiter));
        let mut guard = WaiterGuard {
            dir: self.directory.clone(),
            waiter: Arc::clone(&waiter),
            acquired: false,
        };

        let start = Instant::now();
        let mut saw_other_lock = false;
        let mut was_expired = false;
        let mut owner_exited = false;
        let mut previous_lock: Option<PublicLease> = None;
        let mut previous_expires_at: Option<f64> = None;

        loop {
            if let Ok(Some(raw_lease)) = self.read_lease() {
                if Self::is_lease_owner_dead(&raw_lease) {
                    saw_other_lock = true;
                    owner_exited = true;
                    let caller_hash = Self::normalize_caller_hash(opts.session_key.as_deref());
                    previous_lock = Self::to_public(Some(&raw_lease), caller_hash.as_deref());
                } else if raw_lease.expires_at <= now_epoch_f64() {
                    saw_other_lock = true;
                    was_expired = true;
                }
            }
            let lease = self.status(opts.session_key.as_deref())?;
            let elapsed = start.elapsed().as_secs_f64();

            if let Some(ref existing) = lease {
                if existing.mine {
                    if opts.auto_acquire {
                        let res = self.change_with_process(
                            "acquire",
                            opts.session_key.as_deref(),
                            opts.owner.as_deref(),
                            opts.reason.as_deref(),
                            opts.ttl,
                            owner_process,
                        )?;
                        guard.acquired = true;
                        return Ok(ControlLockWaitResponse {
                            ok: true,
                            waited_s: round3(elapsed),
                            timed_out: false,
                            acquired: true,
                            already_mine: Some(true),
                            release_reason: Some("renewed".into()),
                            previous_lock,
                            control_lock: res.control_lock,
                            control_epoch: res.control_epoch,
                            keep_awake_active: res.keep_awake_active,
                            error: None,
                            message: None,
                        });
                    }
                    return Ok(ControlLockWaitResponse {
                        ok: true,
                        waited_s: round3(elapsed),
                        timed_out: false,
                        acquired: false,
                        already_mine: Some(true),
                        release_reason: Some("already_mine".into()),
                        previous_lock,
                        control_lock: Some(existing.clone()),
                        control_epoch: Some(existing.epoch),
                        keep_awake_active: None,
                        error: None,
                        message: None,
                    });
                }
                saw_other_lock = true;
                owner_exited = false;
                was_expired = false;
                previous_lock = Some(existing.clone());
                previous_expires_at = Some(existing.expires_at);
            } else if LockCoordinator::global().is_head(&self.directory, &waiter) {
                let expired_now =
                    was_expired || previous_expires_at.is_some_and(|exp| now_epoch_f64() >= exp);
                let release_reason = if !saw_other_lock {
                    "already_free"
                } else if owner_exited {
                    "owner_exited"
                } else if expired_now {
                    "expired"
                } else {
                    "released"
                };
                if opts.auto_acquire {
                    match self.change_with_process(
                        "acquire",
                        opts.session_key.as_deref(),
                        opts.owner.as_deref(),
                        opts.reason.as_deref(),
                        opts.ttl,
                        owner_process,
                    ) {
                        Ok(res) => {
                            guard.acquired = true;
                            return Ok(ControlLockWaitResponse {
                                ok: true,
                                waited_s: round3(elapsed),
                                timed_out: false,
                                acquired: true,
                                already_mine: Some(false),
                                release_reason: Some(release_reason.into()),
                                previous_lock,
                                control_lock: res.control_lock,
                                control_epoch: res.control_epoch,
                                keep_awake_active: res.keep_awake_active,
                                error: None,
                                message: None,
                            });
                        }
                        Err(err) if matches!(err.code(), "CONTROL_LOCKED" | "CONTROL_BUSY") => {
                            saw_other_lock = true;
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    return Ok(ControlLockWaitResponse {
                        ok: true,
                        waited_s: round3(elapsed),
                        timed_out: false,
                        acquired: false,
                        already_mine: Some(false),
                        release_reason: Some(release_reason.into()),
                        previous_lock,
                        control_lock: None,
                        control_epoch: self.current_epoch().ok(),
                        keep_awake_active: None,
                        error: None,
                        message: None,
                    });
                }
            } else {
                LockCoordinator::global().notify_next(&self.directory);
            }

            let remaining = timeout_s - start.elapsed().as_secs_f64();
            if remaining <= 0.0 {
                return Ok(ControlLockWaitResponse {
                    ok: false,
                    waited_s: round3(start.elapsed().as_secs_f64()),
                    timed_out: true,
                    acquired: false,
                    already_mine: None,
                    release_reason: None,
                    previous_lock,
                    control_lock: self.status(opts.session_key.as_deref())?,
                    control_epoch: self.current_epoch().ok(),
                    keep_awake_active: None,
                    error: Some("LOCK_WAIT_TIMEOUT".into()),
                    message: Some(format!(
                        "Timed out after {timeout_s:.1}s waiting for control lock."
                    )),
                });
            }
            let wait_s = if let Some(ref cur) = lease {
                let lease_remaining = (cur.expires_at - now_epoch_f64()).max(0.0);
                if lease_remaining <= 0.0 {
                    0.05_f64.min(interval_s).min(remaining)
                } else {
                    remaining.min(lease_remaining + 0.02).min(interval_s)
                }
            } else {
                0.05_f64.min(interval_s).min(remaining)
            };
            let _ = tokio::time::timeout(
                Duration::from_secs_f64(wait_s.max(0.005)),
                waiter.notify.notified(),
            )
            .await;
        }
    }

    /// Atomically admit a device call under the configured [`LockPolicy`]:
    /// - Rejects when another live session holds the lock (`CONTROL_LOCKED`).
    /// - Reclaims expired or dead-PID leases immediately under the exclusive file gate.
    /// - For [`LockOpClass::Secret`] (`fill_secret`), requires an existing owned lease and NEVER
    ///   cold-auto-acquires (`CONTROL_LOCK_NOT_HELD`).
    /// - Under [`LockPolicy::Auto`] (when `allow_auto_acquire` and `session_key` are present),
    ///   atomically acquires a short sliding `LeaseMode::Auto` lease when free or slides/promotes
    ///   the caller's existing `Auto` lease (preserving `control_epoch`).
    /// - Under [`LockPolicy::Strict`], rejects unheld interactive/mutating calls with
    ///   `CONTROL_LOCK_NOT_HELD`.
    pub fn admit_or_auto_acquire(&self, req: &AutoAdmitRequest<'_>) -> CoreResult<AdmitOutcome> {
        if matches!(
            req.op_class,
            LockOpClass::PassiveRead | LockOpClass::LockControl
        ) {
            return Ok(AdmitOutcome::UnheldAdmitted);
        }

        let caller_hash = Self::normalize_caller_hash(req.session_key);
        if req.op_class == LockOpClass::Secret {
            let active = self.assert_owner(req.session_key)?;
            return Ok(AdmitOutcome::AlreadyHeld {
                mode: active.mode,
                renewed: false,
                control_epoch: active.epoch,
                snapshot: None,
            });
        }

        let can_mutate_lease =
            req.policy == LockPolicy::Auto && req.allow_auto_acquire && caller_hash.is_some();
        if !can_mutate_lease {
            let lease = self.read_lease()?;
            if let Some(ref existing) = lease {
                if !Self::is_lease_expired(existing) {
                    if caller_hash.as_deref() != Some(existing.owner_key.as_str()) {
                        return Err(Self::deny(existing, caller_hash.as_deref()));
                    }
                    self.record_epoch_use(existing.epoch, false);
                    return Ok(AdmitOutcome::AlreadyHeld {
                        mode: existing.mode,
                        renewed: false,
                        control_epoch: existing.epoch,
                        snapshot: None,
                    });
                }
                // Re-check under status()'s locked reclamation so a freshly acquired lease
                // that replaced the expired one is never bypassed (TOCTOU fix).
                if let Some(fresh) = self.status(req.session_key)? {
                    if !fresh.mine {
                        let remaining_s =
                            ((fresh.expires_at - now_epoch_f64()).max(0.0) * 10.0).round() / 10.0;
                        return Err(CoreError::with_details(
                            "CONTROL_LOCKED",
                            format!("Control is held by {}: {}", fresh.owner, fresh.reason),
                            Some(format!(
                                "Wait for {} to finish (~{:.0}s remaining) via `android_control_lock(operation=\"wait\", auto_acquire=true, reason=\"...\")` or `agent-android --allow-control lock wait --auto-acquire --reason \"...\"`.",
                                fresh.owner,
                                remaining_s.ceil()
                            )),
                            serde_json::json!({
                                "control_lock": fresh,
                                "remaining_s": remaining_s,
                                "mode": fresh.mode,
                            }),
                        ));
                    }
                    self.record_epoch_use(fresh.epoch, false);
                    return Ok(AdmitOutcome::AlreadyHeld {
                        mode: fresh.mode,
                        renewed: false,
                        control_epoch: fresh.epoch,
                        snapshot: None,
                    });
                }
            }
            if req.policy == LockPolicy::Strict {
                return Err(Self::deny_not_held(req.reason_hint));
            }
            return Ok(AdmitOutcome::UnheldAdmitted);
        }

        let caller_hash = caller_hash.expect("checked is_some above");
        let (read_ttl, control_ttl) = resolved_auto_ttls();
        let desired_ttl = match req.ttl_override {
            Some(v) => v.clamp(MIN_AUTO_LOCK_TTL, MAX_AUTO_LOCK_TTL),
            None => match req.op_class {
                LockOpClass::InteractiveRead => read_ttl,
                _ => control_ttl,
            },
        };

        let gate = self.open_gate()?;
        gate.lock_exclusive()?;

        let mut reclaimed_stale = false;
        let result = (|| {
            let mut lease = self.read_lease()?;
            let mut previous_snap: Option<crate::trajectory::TrajectoryLockSnapshot> = None;
            let prev_epoch = lease.as_ref().map(|l| l.epoch).unwrap_or(0);
            if lease.as_ref().is_some_and(Self::is_lease_expired) {
                previous_snap = lease.as_ref().map(Self::stored_to_trajectory_snapshot);
                let _ = std::fs::remove_file(&self.state_path);
                lease = None;
                reclaimed_stale = true;
            }

            if let Some(existing) = lease {
                if existing.owner_key != caller_hash {
                    return Err(Self::deny(&existing, Some(&caller_hash)));
                }
                self.record_epoch_use(existing.epoch, false);
                if existing.mode == LeaseMode::Auto {
                    let now = now_epoch_f64();
                    let cap = existing
                        .max_expires_at
                        .unwrap_or(now + MAX_AUTO_LEASE_LIFETIME as f64);
                    let target_exp = (now + desired_ttl as f64).min(cap);
                    if target_exp > existing.expires_at + 0.5
                        || (req.owner_process.is_some() && existing.owner_pid.is_none())
                    {
                        let new_exp = existing.expires_at.max(target_exp);
                        let updated = StoredLease {
                            expires_at: new_exp,
                            owner_pid: req.owner_process.map(|p| p.pid).or(existing.owner_pid),
                            owner_pid_start_ticks: req
                                .owner_process
                                .and_then(|p| p.start_ticks)
                                .or(existing.owner_pid_start_ticks),
                            max_expires_at: Some(cap),
                            ..existing
                        };
                        self.write_lease(&updated)?;
                        let snapshot = Self::stored_to_trajectory_snapshot(&updated);
                        return Ok(AdmitOutcome::AlreadyHeld {
                            mode: LeaseMode::Auto,
                            renewed: true,
                            control_epoch: updated.epoch,
                            snapshot: Some(snapshot),
                        });
                    }
                }
                return Ok(AdmitOutcome::AlreadyHeld {
                    mode: existing.mode,
                    renewed: false,
                    control_epoch: existing.epoch,
                    snapshot: None,
                });
            }

            // Preserve E-STOP and preemption epoch fencing under LockPolicy::Auto: if this
            // session previously held an epoch that was invalidated by an E-STOP or preempted
            // by another session (`0 < prev_session_epoch < current_ep`), never silently mint
            // a new Auto lease — require explicit `control_lock(acquire)` after verifying state.
            let prev_session_epoch = self
                .read_session_epochs()?
                .get(&caller_hash)
                .copied()
                .unwrap_or(0);
            let current_ep = self.read_epoch_seq()?.max(prev_epoch);
            if prev_session_epoch > 0 && prev_session_epoch < current_ep {
                return Err(CoreError::epoch_mismatch(
                    prev_session_epoch,
                    current_ep,
                    format!(
                        "Session control epoch {prev_session_epoch} was superseded (current_epoch={current_ep}) by E-STOP or preemption; explicitly re-acquire the control lock after inspecting device state."
                    ),
                ));
            }

            let now = now_epoch_f64();
            let epoch = self.next_monotonic_epoch(prev_epoch)?;
            let owner_str = req
                .owner_hint
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.chars().take(128).collect::<String>())
                .unwrap_or_else(|| match req.owner_process {
                    Some(p) => format!("mcp-pid-{}", p.pid),
                    None => format!("session-{}", &caller_hash[..10]),
                });
            let reason_str: String = format!("auto:{}", req.reason_hint.trim())
                .chars()
                .take(512)
                .collect();
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now + desired_ttl as f64,
                epoch,
                mode: LeaseMode::Auto,
                owner_pid: req.owner_process.map(|p| p.pid),
                owner_pid_start_ticks: req.owner_process.and_then(|p| p.start_ticks),
                max_expires_at: Some(now + MAX_AUTO_LEASE_LIFETIME as f64),
            };
            self.write_lease(&new_lease)?;
            self.record_persisted_session_epoch(&caller_hash, epoch)?;
            self.record_epoch_use(epoch, true);
            let snapshot = Self::stored_to_trajectory_snapshot(&new_lease);
            Ok(AdmitOutcome::AutoAcquired {
                snapshot,
                previous: previous_snap,
                control_epoch: epoch,
            })
        })();

        let _ = FileExt::unlock(&gate);
        if reclaimed_stale && result.is_err() {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    fn record_epoch_use(&self, epoch: u64, reset: bool) {
        let key = canonical_dir_key(&self.directory);
        let mut uses = auto_epoch_uses().lock().unwrap_or_else(|e| e.into_inner());
        if reset {
            uses.insert(key, (epoch, 1));
        } else {
            let entry = uses.entry(key).or_insert((epoch, 0));
            if entry.0 == epoch {
                entry.1 = entry.1.saturating_add(1);
            } else {
                *entry = (epoch, 1);
            }
        }
    }

    fn clear_epoch_uses(&self) {
        let key = canonical_dir_key(&self.directory);
        auto_epoch_uses()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }

    /// Atomically roll back a freshly auto-acquired lease **only** if it is still held by
    /// `session_key`, has `mode == LeaseMode::Auto`, matches `expected_epoch`, and no second
    /// concurrent or follow-up call has entered `expected_epoch`.
    ///
    /// Used to avoid leaving an orphaned auto-lease behind when the very first call that
    /// triggered auto-acquire fails pre-execution validation/policy/approval checks.
    pub fn rollback_auto_lease(&self, session_key: &str, expected_epoch: u64) -> CoreResult<bool> {
        let Some(caller_hash) = Self::normalize_caller_hash(Some(session_key)) else {
            return Ok(false);
        };
        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let mut released = false;
        let result = (|| -> CoreResult<bool> {
            let key = canonical_dir_key(&self.directory);
            let solo_use = {
                let uses = auto_epoch_uses().lock().unwrap_or_else(|e| e.into_inner());
                uses.get(&key).copied() == Some((expected_epoch, 1))
            };
            if !solo_use {
                return Ok(false);
            }
            let Some(existing) = self.read_lease()? else {
                return Ok(false);
            };
            if existing.owner_key == caller_hash
                && existing.mode == LeaseMode::Auto
                && existing.epoch == expected_epoch
            {
                let _ = std::fs::remove_file(&self.state_path);
                let _ = self.clear_persisted_session_epoch(&caller_hash);
                let _ = self.next_monotonic_epoch(existing.epoch);
                self.clear_epoch_uses();
                released = true;
                return Ok(true);
            }
            Ok(false)
        })();
        let _ = FileExt::unlock(&gate);
        if released {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    pub fn check_admitted(&self, session_key: Option<&str>) -> CoreResult<()> {
        let caller_hash = Self::normalize_caller_hash(session_key);
        let lease = self.read_lease()?;
        if let Some(ref existing) = lease {
            if !Self::is_lease_expired(existing)
                && caller_hash.as_deref() != Some(existing.owner_key.as_str())
            {
                return Err(Self::deny(existing, caller_hash.as_deref()));
            }
        }
        Ok(())
    }

    /// Convenience wrapper over `change("acquire", ...)`.
    pub fn acquire(
        &self,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<ControlLockResponse> {
        self.change("acquire", session_key, owner, reason, ttl)
    }

    /// Convenience wrapper over `change("release", ...)`.
    pub fn release(&self, session_key: Option<&str>) -> CoreResult<ControlLockResponse> {
        self.change("release", session_key, None, None, None)
    }

    /// Assert that `session_key` owns an active unexpired control lease.
    pub fn assert_owner(&self, session_key: Option<&str>) -> CoreResult<PublicLease> {
        let raw_key = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "SESSION_REQUIRED",
                    format!(
                        "Provide session_key or set {SESSION_ENV} to a private per-session key."
                    ),
                )
            })?;
        let caller_hash = hash_session_key(raw_key);
        let lease = self.status(Some(raw_key))?;
        match lease {
            Some(pub_lease) if pub_lease.mine => Ok(pub_lease),
            Some(other) => Err(CoreError::with_details(
                "CONTROL_LOCKED",
                format!("Control is held by {}: {}", other.owner, other.reason),
                None,
                serde_json::json!({
                    "control_lock": other,
                    "caller_hash_prefix": &caller_hash[..8],
                }),
            )),
            None => Err(CoreError::coded(
                "CONTROL_LOCK_NOT_HELD",
                "No active control lock lease is currently held.",
            )),
        }
    }

    /// Renew an active lease held by `session_key` while preserving its `control_epoch`.
    pub fn renew(
        &self,
        session_key: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<ControlLockResponse> {
        let raw_key = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "SESSION_REQUIRED",
                    format!(
                        "Provide session_key or set {SESSION_ENV} to a private per-session key."
                    ),
                )
            })?;
        if raw_key.len() > 512 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "Session key must contain 1-512 characters.",
            ));
        }
        let caller_hash = hash_session_key(raw_key);
        let ttl_val = ttl.unwrap_or(DEFAULT_TTL);
        if !(1..=MAX_TTL).contains(&ttl_val) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Lock TTL must be 1-{MAX_TTL} seconds."),
            ));
        }

        let gate = self.open_gate()?;
        gate.try_lock_exclusive().map_err(|_| {
            CoreError::coded(
                "CONTROL_BUSY",
                "A device operation is in progress. Retry when it finishes.",
            )
        })?;

        let mut reclaimed_expired = false;
        let result = (|| {
            let mut lease = self.read_lease()?;
            if lease.as_ref().is_some_and(Self::is_lease_expired) {
                let _ = std::fs::remove_file(&self.state_path);
                lease = None;
                reclaimed_expired = true;
            }
            let Some(existing) = lease else {
                return Err(CoreError::coded(
                    "CONTROL_LOCK_NOT_HELD",
                    "No active control lock lease to renew.",
                ));
            };
            if existing.owner_key != caller_hash {
                return Err(Self::deny(&existing, Some(&caller_hash)));
            }
            let preserved_epoch = if existing.epoch >= 1 {
                existing.epoch
            } else {
                self.next_monotonic_epoch(0)?
            };
            // Explicit `renew` promotes an `Auto` sliding lease to `Explicit` (clearing the
            // 30-minute auto-lease ceiling) while preserving `control_epoch`.
            let updated = StoredLease {
                owner_key: existing.owner_key,
                owner: existing.owner,
                reason: existing.reason,
                expires_at: now_epoch_f64() + ttl_val as f64,
                epoch: preserved_epoch,
                mode: LeaseMode::Explicit,
                owner_pid: existing.owner_pid,
                owner_pid_start_ticks: existing.owner_pid_start_ticks,
                max_expires_at: None,
            };
            self.write_lease(&updated)?;
            self.record_persisted_session_epoch(&caller_hash, preserved_epoch)?;
            Ok(ControlLockResponse {
                ok: true,
                control_lock: Self::to_public(Some(&updated), Some(&caller_hash)),
                keep_awake_active: Some(true),
                control_epoch: Some(preserved_epoch),
            })
        })();

        let _ = FileExt::unlock(&gate);
        if reclaimed_expired {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    /// Forcefully preempt any existing lease and issue a strictly newer monotonic `control_epoch`.
    pub fn preempt(
        &self,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<ControlLockResponse> {
        self.preempt_with_process(session_key, owner, reason, ttl, None)
    }

    pub fn preempt_with_process(
        &self,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockResponse> {
        let (caller_hash, owner_str, reason_str, ttl_val) =
            Self::validate_acquire_params(session_key, owner, reason, ttl)?;
        let gate = self.open_gate()?;
        gate.try_lock_exclusive().map_err(|_| {
            CoreError::coded(
                "CONTROL_BUSY",
                "A device operation is in progress. Retry when it finishes.",
            )
        })?;

        let result = (|| {
            let prev_epoch = self.read_lease()?.map(|l| l.epoch).unwrap_or(0);
            let epoch = self.next_monotonic_epoch(prev_epoch)?;
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now_epoch_f64() + ttl_val as f64,
                epoch,
                mode: LeaseMode::Explicit,
                owner_pid: owner_process.map(|p| p.pid),
                owner_pid_start_ticks: owner_process.and_then(|p| p.start_ticks),
                max_expires_at: None,
            };
            self.write_lease(&new_lease)?;
            self.record_persisted_session_epoch(&caller_hash, epoch)?;
            Ok(ControlLockResponse {
                ok: true,
                control_lock: Self::to_public(Some(&new_lease), Some(&caller_hash)),
                keep_awake_active: Some(true),
                control_epoch: Some(epoch),
            })
        })();

        let _ = FileExt::unlock(&gate);
        if result.is_ok() {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    /// Preempt an existing lease only if it has already expired (or is free/owned by caller),
    /// refusing with `CONTROL_LOCKED` if another session still holds an active unexpired lease.
    pub fn preempt_if_expired(
        &self,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
    ) -> CoreResult<ControlLockResponse> {
        let (caller_hash, owner_str, reason_str, ttl_val) =
            Self::validate_acquire_params(session_key, owner, reason, ttl)?;
        let gate = self.open_gate()?;
        gate.try_lock_exclusive().map_err(|_| {
            CoreError::coded(
                "CONTROL_BUSY",
                "A device operation is in progress. Retry when it finishes.",
            )
        })?;

        let mut cleared_expired = false;
        let result = (|| {
            let mut lease = self.read_lease()?;
            let prev_epoch = lease.as_ref().map(|l| l.epoch).unwrap_or(0);
            if let Some(ref existing) = lease {
                if !Self::is_lease_expired(existing) {
                    if existing.owner_key != caller_hash {
                        return Err(Self::deny(existing, Some(&caller_hash)));
                    }
                } else {
                    let _ = std::fs::remove_file(&self.state_path);
                    lease = None;
                    cleared_expired = true;
                }
            }
            let epoch = match lease {
                Some(ref existing) if existing.owner_key == caller_hash && existing.epoch >= 1 => {
                    existing.epoch
                }
                _ => self.next_monotonic_epoch(prev_epoch)?,
            };
            let new_lease = StoredLease {
                owner_key: caller_hash.clone(),
                owner: owner_str,
                reason: reason_str,
                expires_at: now_epoch_f64() + ttl_val as f64,
                epoch,
                mode: LeaseMode::Explicit,
                owner_pid: None,
                owner_pid_start_ticks: None,
                max_expires_at: None,
            };
            self.write_lease(&new_lease)?;
            self.record_persisted_session_epoch(&caller_hash, epoch)?;
            Ok(ControlLockResponse {
                ok: true,
                control_lock: Self::to_public(Some(&new_lease), Some(&caller_hash)),
                keep_awake_active: Some(true),
                control_epoch: Some(epoch),
            })
        })();

        let _ = FileExt::unlock(&gate);
        if cleared_expired && result.is_ok() {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    /// Forcefully release any active control lease on E-STOP and bump the monotonic `control_epoch`
    /// so any previous epoch holder fails closed with `EPOCH_MISMATCH`.
    pub fn force_release_on_estop(&self) -> CoreResult<u64> {
        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let result = (|| {
            let prev_epoch = self.read_lease()?.map(|l| l.epoch).unwrap_or(0);
            let next_epoch = self.next_monotonic_epoch(prev_epoch)?;
            match std::fs::remove_file(&self.state_path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            Ok(next_epoch)
        })();
        let _ = FileExt::unlock(&gate);
        if result.is_ok() {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }

    /// Validate that an active, unexpired lease exists matching `expected_epoch` (and `session_key` if provided).
    /// Fails closed with `EPOCH_MISMATCH` (`EXIT_POLICY`) including `current_epoch` in `details`.
    pub fn validate_epoch(
        &self,
        expected_epoch: u64,
        session_key: Option<&str>,
    ) -> CoreResult<PublicLease> {
        let caller_hash = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(hash_session_key);
        let mut lease = self.read_lease()?;
        let mut reclaimed_expired = false;
        if lease.as_ref().is_some_and(Self::is_lease_expired) {
            if let Ok(gate) = self.open_gate() {
                if gate.try_lock_exclusive().is_ok() {
                    match self.read_lease() {
                        Ok(Some(fresh)) if !Self::is_lease_expired(&fresh) => {
                            lease = Some(fresh);
                        }
                        _ => {
                            let _ = std::fs::remove_file(&self.state_path);
                            lease = None;
                            reclaimed_expired = true;
                        }
                    }
                    let _ = FileExt::unlock(&gate);
                }
            }
        }
        if reclaimed_expired {
            LockCoordinator::global().notify_next(&self.directory);
        }
        let current_epoch = self.current_epoch().unwrap_or(0);
        let Some(active) = lease else {
            return Err(CoreError::epoch_mismatch(
                expected_epoch,
                current_epoch,
                format!(
                    "Control epoch mismatch: expected {expected_epoch}, but no active control lease (current_epoch={current_epoch})."
                ),
            ));
        };
        if expected_epoch == 0 || active.epoch != expected_epoch {
            return Err(CoreError::epoch_mismatch(
                expected_epoch,
                active.epoch,
                format!(
                    "Control epoch mismatch: expected {expected_epoch}, current lease epoch is {}.",
                    active.epoch
                ),
            ));
        }
        if let Some(raw_key) = session_key {
            let trimmed = raw_key.trim();
            if trimmed.is_empty() || hash_session_key(trimmed) != active.owner_key {
                return Err(CoreError::epoch_mismatch(
                    expected_epoch,
                    active.epoch,
                    format!(
                        "Control epoch {expected_epoch} is held by another session (owner={}, current_epoch={}).",
                        active.owner, active.epoch
                    ),
                ));
            }
        }
        Ok(Self::to_public(Some(&active), caller_hash.as_deref()).unwrap())
    }

    fn read_shared_leases(&self) -> CoreResult<HashMap<String, StoredLease>> {
        match read_private_bytes(&self.read_leases_path)? {
            Some(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_default()),
            None => Ok(HashMap::new()),
        }
    }

    fn write_shared_leases(&self, map: &HashMap<String, StoredLease>) -> CoreResult<()> {
        if map.is_empty() {
            match std::fs::remove_file(&self.read_leases_path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(e.into()),
            }
        } else {
            let bytes = serde_json::to_vec(map)?;
            write_private_bytes(&self.read_leases_path, &bytes)
        }
    }

    fn to_public_read_leases(
        map: &HashMap<String, StoredLease>,
        caller_hash: Option<&str>,
    ) -> Vec<PublicReadLease> {
        let mut out: Vec<PublicReadLease> = map
            .values()
            .filter(|l| !Self::is_lease_expired(l))
            .map(|l| PublicReadLease {
                owner: l.owner.clone(),
                reason: l.reason.clone(),
                expires_at: l.expires_at,
                mine: caller_hash.is_some_and(|h| h == l.owner_key),
                kind: LeaseKind::Read,
            })
            .collect();
        out.sort_by(|a, b| a.owner.cmp(&b.owner));
        out
    }

    /// Acquire a shared [`LeaseKind::Read`] lease. Multiple concurrent sessions may hold
    /// read leases simultaneously as long as no other session holds an exclusive `Control` lease.
    pub fn acquire_read_lease(
        &self,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ReadLeaseResponse> {
        let (caller_hash, owner_str, reason_str, ttl_val) =
            Self::validate_acquire_params(session_key, owner, reason, ttl)?;

        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let result = (|| {
            if let Some(existing_ctl) = self.read_lease()? {
                if !Self::is_lease_expired(&existing_ctl) && existing_ctl.owner_key != caller_hash {
                    return Err(Self::deny(&existing_ctl, Some(&caller_hash)));
                }
            }
            let mut map = self.read_shared_leases()?;
            map.retain(|_, l| !Self::is_lease_expired(l));
            map.insert(
                caller_hash.clone(),
                StoredLease {
                    owner_key: caller_hash.clone(),
                    owner: owner_str,
                    reason: reason_str,
                    expires_at: now_epoch_f64() + ttl_val as f64,
                    epoch: 0,
                    mode: LeaseMode::Explicit,
                    owner_pid: owner_process.map(|p| p.pid),
                    owner_pid_start_ticks: owner_process.and_then(|p| p.start_ticks),
                    max_expires_at: None,
                },
            );
            self.write_shared_leases(&map)?;
            Ok(ReadLeaseResponse {
                ok: true,
                kind: LeaseKind::Read,
                active_read_leases: Self::to_public_read_leases(&map, Some(&caller_hash)),
            })
        })();
        let _ = FileExt::unlock(&gate);
        result
    }

    /// Release the caller's shared [`LeaseKind::Read`] lease without disturbing peer readers.
    pub fn release_read_lease(&self, session_key: Option<&str>) -> CoreResult<ReadLeaseResponse> {
        let raw_key = session_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CoreError::coded(
                    "SESSION_REQUIRED",
                    format!(
                        "Provide session_key or set {SESSION_ENV} to a private per-session key."
                    ),
                )
            })?;
        let caller_hash = hash_session_key(raw_key);

        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let result = (|| {
            let mut map = self.read_shared_leases()?;
            map.retain(|_, l| !Self::is_lease_expired(l));
            map.remove(&caller_hash);
            self.write_shared_leases(&map)?;
            Ok(ReadLeaseResponse {
                ok: true,
                kind: LeaseKind::Read,
                active_read_leases: Self::to_public_read_leases(&map, Some(&caller_hash)),
            })
        })();
        let _ = FileExt::unlock(&gate);
        result
    }

    /// List currently active unexpired shared [`LeaseKind::Read`] leases.
    pub fn active_read_leases(
        &self,
        session_key: Option<&str>,
    ) -> CoreResult<Vec<PublicReadLease>> {
        let caller_hash = Self::normalize_caller_hash(session_key);
        let map = self.read_shared_leases()?;
        Ok(Self::to_public_read_leases(&map, caller_hash.as_deref()))
    }

    /// Unified lease acquisition helper respecting the [`LeaseKind::Read`] vs [`LeaseKind::Control`]
    /// split: mutations require an exclusive [`LeaseKind::Control`] lease, whereas concurrent
    /// observers may acquire shared [`LeaseKind::Read`] leases.
    pub fn acquire_with_kind(
        &self,
        kind: LeaseKind,
        session_key: Option<&str>,
        owner: Option<&str>,
        reason: Option<&str>,
        ttl: Option<u64>,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<ControlLockResponse> {
        match kind {
            LeaseKind::Control => {
                self.change_with_process("acquire", session_key, owner, reason, ttl, owner_process)
            }
            LeaseKind::Read => {
                let read_resp =
                    self.acquire_read_lease(session_key, owner, reason, ttl, owner_process)?;
                let mine = read_resp.active_read_leases.into_iter().find(|r| r.mine);
                Ok(ControlLockResponse {
                    ok: true,
                    control_lock: mine.map(|r| PublicLease {
                        owner: r.owner,
                        reason: r.reason,
                        expires_at: r.expires_at,
                        mine: true,
                        epoch: 0,
                        mode: LeaseMode::Explicit,
                        kind: LeaseKind::Read,
                    }),
                    keep_awake_active: None,
                    control_epoch: self.current_epoch().ok(),
                })
            }
        }
    }

    /// Inspect any active human auto-yield cooldown window (`None` when expired or absent).
    pub fn human_yield_active(&self) -> CoreResult<Option<HumanYieldState>> {
        let Some(bytes) = read_private_bytes(&self.human_yield_path)? else {
            return Ok(None);
        };
        let Ok(state) = serde_json::from_slice::<HumanYieldState>(&bytes) else {
            return Ok(None);
        };
        if state.cooldown_until <= now_epoch_f64() {
            return Ok(None);
        }
        Ok(Some(state))
    }

    /// Record a physical human input event and cooperatively yield any active AI control lease
    /// with structured `HUMAN_AUTO_YIELD` status + bumped fencing `control_epoch`.
    pub fn record_human_input_event(
        &self,
        policy: &HumanAutoYieldPolicy,
        event: &HumanInputEvent,
    ) -> CoreResult<HumanAutoYieldOutcome> {
        if !policy.enabled {
            return Ok(HumanAutoYieldOutcome {
                yielded: false,
                code: None,
                previous_owner: None,
                previous_epoch: None,
                new_epoch: self.current_epoch().ok(),
                cooldown_until: None,
                reason: "Human auto-yield is disabled by policy.".into(),
            });
        }
        let trigger_enabled = match event.kind {
            HumanInputEventKind::Touch => policy.yield_on_touch,
            HumanInputEventKind::Key => policy.yield_on_key,
            HumanInputEventKind::ForegroundAppSwitch => policy.yield_on_foreground_switch,
            HumanInputEventKind::Display0Modal => true,
        };
        if !trigger_enabled {
            return Ok(HumanAutoYieldOutcome {
                yielded: false,
                code: None,
                previous_owner: None,
                previous_epoch: None,
                new_epoch: self.current_epoch().ok(),
                cooldown_until: None,
                reason: format!("Human auto-yield ignores {:?} under policy.", event.kind),
            });
        }

        let now = event.timestamp_epoch_s.unwrap_or_else(now_epoch_f64);
        let cooldown_until = now + policy.yield_cooldown_secs as f64;

        let gate = self.open_gate()?;
        gate.lock_exclusive()?;
        let mut yielded = false;
        let result = (|| -> CoreResult<HumanAutoYieldOutcome> {
            let active = self.read_lease()?.filter(|l| !Self::is_lease_expired(l));
            let Some(prev) = active else {
                return Ok(HumanAutoYieldOutcome {
                    yielded: false,
                    code: None,
                    previous_owner: None,
                    previous_epoch: None,
                    new_epoch: self.current_epoch().ok(),
                    cooldown_until: None,
                    reason: "No active AI control lease to yield.".into(),
                });
            };
            let new_epoch = self.next_monotonic_epoch(prev.epoch)?;
            match std::fs::remove_file(&self.state_path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            self.clear_epoch_uses();
            let state = HumanYieldState {
                code: "HUMAN_AUTO_YIELD".into(),
                yielded_at: now,
                cooldown_until,
                trigger: event.kind,
                previous_owner: Some(prev.owner.clone()),
                detail: event.detail.clone(),
            };
            write_private_bytes(&self.human_yield_path, &serde_json::to_vec(&state)?)?;
            yielded = true;
            Ok(HumanAutoYieldOutcome {
                yielded: true,
                code: Some("HUMAN_AUTO_YIELD".into()),
                previous_owner: Some(prev.owner),
                previous_epoch: Some(prev.epoch),
                new_epoch: Some(new_epoch),
                cooldown_until: Some(cooldown_until),
                reason: format!(
                    "Gracefully yielded active AI control lease due to human {:?} event.",
                    event.kind
                ),
            })
        })();
        let _ = FileExt::unlock(&gate);
        if yielded {
            LockCoordinator::global().notify_next(&self.directory);
        }
        result
    }
}

type SettingSnapshots = Arc<Mutex<HashMap<String, (Option<String>, Option<String>)>>>;

/// Snapshot & restore manager for Android `stay_on_while_plugged_in` & `screen_off_timeout`.
#[derive(Debug, Default, Clone)]
pub struct KeepAwakeManager {
    snapshots: SettingSnapshots,
}

impl KeepAwakeManager {
    pub fn is_active(&self) -> bool {
        !self.snapshots.lock().unwrap().is_empty()
    }

    pub fn record_snapshot(
        &self,
        serial: &str,
        orig_stay_on: Option<String>,
        orig_timeout: Option<String>,
    ) {
        let mut map = self.snapshots.lock().unwrap();
        map.entry(serial.to_string())
            .or_insert((orig_stay_on, orig_timeout));
    }

    pub fn take_all(&self) -> Vec<(String, Option<String>, Option<String>)> {
        let mut map = self.snapshots.lock().unwrap();
        map.drain().map(|(s, (a, b))| (s, a, b)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fifo_wait_and_exclusive_control_lock_work() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl"));
        let r1 = lock
            .change("acquire", Some("sess-a"), Some("A"), Some("qa"), Some(60))
            .unwrap();
        assert!(r1.ok);
        assert_eq!(
            lock.check_admitted(Some("sess-b")).unwrap_err().code(),
            "CONTROL_LOCKED"
        );
        let lock_b = lock.clone();
        let waiter = tokio::spawn(async move {
            lock_b
                .wait(&WaitLockOptions {
                    session_key: Some("sess-b".into()),
                    owner: Some("B".into()),
                    reason: Some("next".into()),
                    ttl: Some(60),
                    auto_acquire: true,
                    timeout: Some(5.0),
                    interval: Some(2.0),
                })
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(40)).await;
        lock.change("release", Some("sess-a"), None, None, None)
            .unwrap();
        let res = waiter.await.unwrap();
        assert!(res.ok && res.acquired);
        assert!(res.waited_s < 1.0, "event-driven wakeup should be instant");
        assert!(res.control_epoch.unwrap_or(0) >= 2);
    }

    #[test]
    fn control_epoch_monotonic_renew_preempt_and_validate_epoch() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl"));
        assert_eq!(lock.current_epoch().unwrap(), 0);

        // First acquire -> epoch 1
        let a1 = lock
            .acquire(Some("sess-a"), Some("A"), Some("run"), Some(60))
            .unwrap();
        assert_eq!(a1.control_epoch, Some(1));
        assert_eq!(a1.control_lock.as_ref().unwrap().epoch, 1);
        assert_eq!(lock.current_epoch().unwrap(), 1);

        // Same-owner renew preserves epoch 1
        let r1 = lock.renew(Some("sess-a"), Some(120)).unwrap();
        assert_eq!(r1.control_epoch, Some(1));
        assert_eq!(r1.control_lock.as_ref().unwrap().epoch, 1);
        let a1_again = lock
            .acquire(Some("sess-a"), Some("A"), Some("run"), Some(90))
            .unwrap();
        assert_eq!(a1_again.control_epoch, Some(1));

        // validate_epoch passes for matching epoch & owner, fails for wrong epoch or wrong owner
        let valid = lock.validate_epoch(1, Some("sess-a")).unwrap();
        assert!(valid.mine && valid.epoch == 1);

        let mismatch_epoch = lock.validate_epoch(99, Some("sess-a")).unwrap_err();
        assert_eq!(mismatch_epoch.code(), "EPOCH_MISMATCH");
        assert_eq!(mismatch_epoch.exit_code(), crate::error::EXIT_POLICY);
        assert_eq!(
            mismatch_epoch.to_json_envelope()["details"]["current_epoch"],
            1
        );

        let mismatch_owner = lock.validate_epoch(1, Some("sess-b")).unwrap_err();
        assert_eq!(mismatch_owner.code(), "EPOCH_MISMATCH");

        // Release keeps persisted control_epoch.seq; re-acquire bumps to epoch 2
        let rel = lock.release(Some("sess-a")).unwrap();
        assert_eq!(rel.control_epoch, Some(1));
        assert_eq!(
            lock.validate_epoch(1, Some("sess-a")).unwrap_err().code(),
            "EPOCH_MISMATCH"
        );

        let a2 = lock
            .acquire(Some("sess-b"), Some("B"), Some("takeover"), Some(60))
            .unwrap();
        assert_eq!(a2.control_epoch, Some(2));
        assert_eq!(lock.current_epoch().unwrap(), 2);

        // Preempt bumps to epoch 3 and invalidates epoch 2
        let p3 = lock
            .preempt(Some("sess-c"), Some("C"), Some("urgent"), Some(60))
            .unwrap();
        assert_eq!(p3.control_epoch, Some(3));
        let stale = lock.validate_epoch(2, Some("sess-b")).unwrap_err();
        assert_eq!(stale.code(), "EPOCH_MISMATCH");
        assert_eq!(stale.to_json_envelope()["details"]["current_epoch"], 3);
    }

    #[test]
    fn legacy_lease_without_epoch_deserializes_safely() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("ctl");
        std::fs::create_dir_all(&dir).unwrap();
        let legacy = serde_json::json!({
            "owner_key": hash_session_key("sess-legacy"),
            "owner": "legacy",
            "reason": "old",
            "expires_at": now_epoch_f64() + 120.0
        });
        std::fs::write(dir.join("lease.json"), serde_json::to_vec(&legacy).unwrap()).unwrap();
        let lock = ControlLock::in_dir(dir);
        let st = lock.status(Some("sess-legacy")).unwrap().unwrap();
        assert!(st.mine);
        assert_eq!(st.epoch, 0);
        // Renewing legacy lease promotes it to epoch >= 1
        let renewed = lock.renew(Some("sess-legacy"), Some(60)).unwrap();
        assert!(renewed.control_epoch.unwrap_or(0) >= 1);
    }

    #[test]
    fn has_active_lease_and_preempt_if_expired_enforce_active_ownership() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("ctl");
        let lock = ControlLock::in_dir(dir.clone());

        assert!(!lock.has_active_lease().unwrap());
        assert_eq!(lock.current_epoch_if_active_or_bumped().unwrap(), 0);

        let acq = lock
            .acquire(Some("sess-a"), Some("A"), Some("work"), Some(60))
            .unwrap();
        assert_eq!(acq.control_epoch, Some(1));
        assert!(lock.has_active_lease().unwrap());
        assert_eq!(lock.current_epoch_if_active_or_bumped().unwrap(), 1);

        // Active lease owned by another session cannot be preempted via preempt_if_expired
        let denied = lock
            .preempt_if_expired(Some("sess-b"), Some("B"), Some("steal"), Some(60))
            .unwrap_err();
        assert_eq!(denied.code(), "CONTROL_LOCKED");

        // Backdate lease expiration so it is expired
        let expired_lease = StoredLease {
            owner_key: hash_session_key("sess-a"),
            owner: "A".into(),
            reason: "work".into(),
            expires_at: now_epoch_f64() - 10.0,
            epoch: 1,
            mode: LeaseMode::Explicit,
            owner_pid: None,
            owner_pid_start_ticks: None,
            max_expires_at: None,
        };
        std::fs::write(
            dir.join("lease.json"),
            serde_json::to_vec(&expired_lease).unwrap(),
        )
        .unwrap();
        assert!(!lock.has_active_lease().unwrap());

        let taken = lock
            .preempt_if_expired(Some("sess-b"), Some("B"), Some("takeover"), Some(60))
            .unwrap();
        assert_eq!(taken.control_epoch, Some(2));
        assert!(lock.has_active_lease().unwrap());
        assert_eq!(lock.current_epoch_if_active_or_bumped().unwrap(), 2);

        // E-STOP bumps epoch even with no active lease
        let bumped = lock.force_release_on_estop().unwrap();
        assert_eq!(bumped, 3);
        assert!(!lock.has_active_lease().unwrap());
        assert_eq!(lock.current_epoch_if_active_or_bumped().unwrap(), 3);
    }

    #[test]
    fn auto_lease_read_promotes_blocks_competitor_and_upgrades_to_explicit() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-auto"));

        let out1 = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-a"),
                owner_hint: Some("agent-a"),
                reason_hint: "observe",
                owner_process: Some(current_process_identity()),
                ttl_override: None,
            })
            .unwrap();
        let epoch1 = match out1 {
            AdmitOutcome::AutoAcquired {
                snapshot,
                previous,
                control_epoch,
            } => {
                assert!(previous.is_none());
                assert_eq!(snapshot.owner, "agent-a");
                assert_eq!(snapshot.reason, "auto:observe");
                control_epoch
            }
            other => panic!("expected AutoAcquired, got {other:?}"),
        };
        let st_a = lock.status(Some("sess-a")).unwrap().unwrap();
        assert!(st_a.mine && st_a.mode == LeaseMode::Auto);

        // Competitor B is immediately denied with CONTROL_LOCKED.
        let err_b = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-b"),
                owner_hint: Some("agent-b"),
                reason_hint: "observe",
                owner_process: Some(current_process_identity()),
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(err_b.code(), "CONTROL_LOCKED");
        assert!(err_b.to_string().contains("auto sliding lease"));

        // Same owner mutating call promotes sliding TTL preserving epoch.
        let out2 = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-a"),
                owner_hint: Some("agent-a"),
                reason_hint: "act",
                owner_process: Some(current_process_identity()),
                ttl_override: None,
            })
            .unwrap();
        assert!(matches!(
            out2,
            AdmitOutcome::AlreadyHeld {
                mode: LeaseMode::Auto,
                renewed: true,
                control_epoch,
                snapshot: Some(_),
            } if control_epoch == epoch1
        ));

        // Explicit acquire upgrades Auto -> Explicit seamlessly preserving epoch.
        let exp = lock
            .change_with_process(
                "acquire",
                Some("sess-a"),
                Some("agent-a-explicit"),
                Some("long flow"),
                Some(300),
                Some(current_process_identity()),
            )
            .unwrap();
        assert_eq!(exp.control_lock.as_ref().unwrap().mode, LeaseMode::Explicit);
        assert_eq!(exp.control_epoch, Some(epoch1));
    }

    #[test]
    fn secret_op_requires_existing_owned_lease_and_strict_rejects_unheld() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-sec"));

        // Secret op NEVER cold-auto-acquires even in Auto mode.
        let sec_err = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Secret,
                allow_auto_acquire: true,
                session_key: Some("sess-a"),
                owner_hint: None,
                reason_hint: "fill_secret",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(sec_err.code(), "CONTROL_LOCK_NOT_HELD");

        // Strict rejects unheld InteractiveRead with CONTROL_LOCK_NOT_HELD.
        let strict_err = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Strict,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-a"),
                owner_hint: None,
                reason_hint: "observe",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap_err();
        assert_eq!(strict_err.code(), "CONTROL_LOCK_NOT_HELD");

        // Read-only (allow_auto_acquire = false) under Auto never mutates lease.json.
        let ro = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: false,
                session_key: Some("sess-a"),
                owner_hint: None,
                reason_hint: "observe",
                owner_process: None,
                ttl_override: None,
            })
            .unwrap();
        assert!(matches!(ro, AdmitOutcome::UnheldAdmitted));
        assert!(lock.status(Some("sess-a")).unwrap().is_none());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn dead_owner_pid_is_reclaimed_immediately_with_owner_exited() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-dead"));

        let cur = current_process_identity();
        let stale_proc = ProcessIdentity {
            pid: cur.pid,
            start_ticks: Some(cur.start_ticks.unwrap_or(1).wrapping_add(77_777)),
        };
        assert!(is_process_dead(stale_proc.pid, stale_proc.start_ticks));

        lock.change_with_process(
            "acquire",
            Some("sess-dead"),
            Some("crashed-mcp"),
            Some("abandoned"),
            Some(600),
            Some(stale_proc),
        )
        .unwrap();

        let waited = lock
            .wait_with_process(
                &WaitLockOptions {
                    session_key: Some("sess-live".into()),
                    owner: Some("live-mcp".into()),
                    reason: Some("takeover".into()),
                    ttl: Some(60),
                    auto_acquire: true,
                    timeout: Some(2.0),
                    interval: Some(0.1),
                },
                Some(cur),
            )
            .await
            .unwrap();
        assert!(waited.ok && waited.acquired);
        assert_eq!(waited.release_reason.as_deref(), Some("owner_exited"));
        assert_eq!(waited.previous_lock.unwrap().owner, "crashed-mcp");
        assert_eq!(waited.control_lock.unwrap().owner, "live-mcp");
    }

    #[test]
    fn review_regression_estop_and_preemption_fence_auto_reacquire_and_renew_upgrades() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-review-android"));

        // #7: Policy composition is monotonic (Advisory < Auto < Strict).
        assert_eq!(
            LockPolicy::Auto.max_strictness(LockPolicy::Advisory),
            LockPolicy::Auto
        );
        assert_eq!(
            LockPolicy::Auto.max_strictness(LockPolicy::Strict),
            LockPolicy::Strict
        );
        assert_eq!(
            LockPolicy::Strict.max_strictness(LockPolicy::Auto),
            LockPolicy::Strict
        );

        // #8: Releasing when no lease exists is a no-op (no epoch bump).
        let ep0 = lock.current_epoch().unwrap();
        let rel = lock.release(Some("sess-ro")).unwrap();
        assert!(rel.ok && rel.control_lock.is_none());
        assert_eq!(lock.current_epoch().unwrap(), ep0);

        // #2: E-STOP invalidation fences prior session from silently auto-reacquiring!
        let adm = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "act",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap();
        let ep_a = match adm {
            AdmitOutcome::AutoAcquired { control_epoch, .. } => control_epoch,
            other => panic!("expected AutoAcquired, got {other:?}"),
        };
        // #15: renew upgrades Auto -> Explicit while preserving epoch.
        let renewed = lock.renew(Some("sess-A"), Some(120)).unwrap();
        let renewed_pub = renewed.control_lock.unwrap();
        assert_eq!(renewed_pub.mode, LeaseMode::Explicit);
        assert_eq!(renewed_pub.epoch, ep_a);

        // E-STOP clears lease.json and bumps monotonic epoch.
        let bumped = lock.force_release_on_estop().unwrap();
        assert!(bumped > ep_a);

        // Session A attempts a follow-up call under Auto -> MUST fail with EPOCH_MISMATCH!
        let err = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-A"),
                owner_hint: Some("agent-A"),
                reason_hint: "act",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap_err();
        assert_eq!(err.code(), "EPOCH_MISMATCH");

        // Fresh session B (never superseded) can still auto-acquire cleanly.
        let b_adm = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-B"),
                owner_hint: Some("agent-B"),
                reason_hint: "observe",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap();
        let ep_b = match b_adm {
            AdmitOutcome::AutoAcquired { control_epoch, .. } => control_epoch,
            other => panic!("expected AutoAcquired for B, got {other:?}"),
        };

        // #6: Second call entering ep_b blocks rollback_auto_lease.
        let b_second = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::InteractiveRead,
                allow_auto_acquire: true,
                session_key: Some("sess-B"),
                owner_hint: Some("agent-B"),
                reason_hint: "read",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap();
        assert!(matches!(b_second, AdmitOutcome::AlreadyHeld { .. }));
        assert!(!lock.rollback_auto_lease("sess-B", ep_b).unwrap());

        // #2 (preemption case): Session C preempts B, then cleanly releases -> B is still fenced!
        lock.preempt(Some("sess-C"), Some("agent-C"), Some("preempt"), Some(60))
            .unwrap();
        lock.release(Some("sess-C")).unwrap();
        let b_post_preempt = lock
            .admit_or_auto_acquire(&AutoAdmitRequest {
                policy: LockPolicy::Auto,
                op_class: LockOpClass::Mutating,
                allow_auto_acquire: true,
                session_key: Some("sess-B"),
                owner_hint: Some("agent-B"),
                reason_hint: "act",
                owner_process: None,
                ttl_override: Some(30),
            })
            .unwrap_err();
        assert_eq!(b_post_preempt.code(), "EPOCH_MISMATCH");
    }

    #[test]
    fn cli_session_identity_precedence_wrapper_skip_and_peer_verification() {
        let anchor = ProcessIdentity {
            pid: 4242,
            start_ticks: Some(987654),
        };

        let id = resolve_cli_session_identity_with_inputs(
            Some("my-explicit"),
            |_| Some("ignored".into()),
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(id.session_key, "my-explicit");
        assert!(id.explicit);
        assert!(id.owner_process.is_none());

        let id = resolve_cli_session_identity_with_inputs(
            None,
            |k| match k {
                SESSION_ENV => Some("env-session-1".into()),
                "HERMES_SESSION_ID" => Some("hermes-abc".into()),
                _ => None,
            },
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(id.session_key, "env-session-1");
        assert!(id.explicit);

        let hermes = resolve_cli_session_identity_with_inputs(
            None,
            |k| (k == "HERMES_SESSION_ID").then(|| "sess_42".into()),
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(hermes.session_key, "cli-hermes-sess_42");
        assert_eq!(hermes.owner_hint.as_deref(), Some("cli:hermes"));
        assert!(hermes.owner_process.is_none());

        let proc_id = resolve_cli_session_identity_with_inputs(
            None,
            |_| None,
            || Some((anchor, "hermes".into())),
            9999,
        );
        assert_eq!(proc_id.session_key, "cli-proc-4242-987654");
        assert_eq!(proc_id.owner_hint.as_deref(), Some("cli:hermes-4242"));
        assert_eq!(proc_id.owner_process, Some(anchor));

        assert!(is_ephemeral_cli_wrapper(
            "bash",
            &[
                "/usr/bin/bash".into(),
                "-c".into(),
                "agent-android tap".into()
            ]
        ));
        assert!(!is_ephemeral_cli_wrapper("bash", &["-bash".into()]));
        assert!(!is_ephemeral_cli_wrapper(
            "hermes",
            &["python3".into(), "-I".into(), "-c".into(), "run()".into()]
        ));

        assert!(verify_cli_proc_owner_for_peer(std::process::id(), "cli-proc-999999-1").is_none());
        #[cfg(target_os = "linux")]
        if let Some((self_anchor, _)) = resolve_anchor_process_for_pid(std::process::id()) {
            let valid_key = format!(
                "cli-proc-{}-{}",
                self_anchor.pid,
                self_anchor.start_ticks.unwrap_or(0)
            );
            assert_eq!(
                verify_cli_proc_owner_for_peer(std::process::id(), &valid_key),
                Some(self_anchor)
            );
        }
    }

    #[tokio::test]
    async fn acquire_preempt_and_wait_auto_acquire_require_non_empty_reason() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl"));

        for bad_reason in [None, Some(""), Some("   \t\n  ")] {
            let err = lock
                .change(
                    "acquire",
                    Some("sess-a"),
                    Some("agent-a"),
                    bad_reason,
                    Some(60),
                )
                .unwrap_err();
            assert_eq!(err.code(), "INVALID_PARAMS");

            let err = lock
                .preempt(Some("sess-a"), Some("agent-a"), bad_reason, Some(60))
                .unwrap_err();
            assert_eq!(err.code(), "INVALID_PARAMS");

            let err = lock
                .wait(&WaitLockOptions {
                    session_key: Some("sess-a".into()),
                    owner: Some("agent-a".into()),
                    reason: bad_reason.map(ToString::to_string),
                    ttl: Some(60),
                    auto_acquire: true,
                    timeout: Some(1.0),
                    interval: Some(0.05),
                })
                .await
                .unwrap_err();
            assert_eq!(err.code(), "INVALID_PARAMS");
        }

        // Valid descriptive reason succeeds and is surfaced to competing callers in CONTROL_LOCKED.
        let acq = lock
            .change(
                "acquire",
                Some("sess-a"),
                Some("agent-a"),
                Some("coupon SMS check"),
                Some(60),
            )
            .unwrap();
        assert!(acq.ok);
        assert_eq!(
            acq.control_lock.as_ref().unwrap().reason,
            "coupon SMS check"
        );
        let err_b = lock.check_admitted(Some("sess-b")).unwrap_err();
        assert_eq!(err_b.code(), "CONTROL_LOCKED");
        assert!(err_b.to_string().contains("coupon SMS check"));
    }

    #[test]
    fn per_serial_control_locks_isolate_distinct_devices_and_serialize_same_device() {
        let tmp = tempfile::tempdir().unwrap();
        let lock_default = ControlLock::for_serial(tmp.path(), false, None);
        assert_eq!(lock_default.directory(), tmp.path().join("device-control"));

        let lock_a = ControlLock::for_serial(tmp.path(), false, Some("emulator-5554"));
        let lock_b = ControlLock::for_serial(tmp.path(), false, Some("192.168.1.42:5555"));
        let lock_c = ControlLock::for_serial(tmp.path(), false, Some("192.168.1.42_5555"));
        assert_ne!(lock_a.directory(), lock_b.directory());
        assert_ne!(lock_b.directory(), lock_c.directory());
        assert!(lock_a.directory().starts_with(tmp.path().join("devices")));

        // Agent A acquires device A; Agent B simultaneously acquires device B without blocking.
        let acq_a = lock_a
            .change(
                "acquire",
                Some("sess-a"),
                Some("worker-a"),
                Some("device A flow"),
                Some(60),
            )
            .unwrap();
        assert!(acq_a.ok);
        let acq_b = lock_b
            .change(
                "acquire",
                Some("sess-b"),
                Some("worker-b"),
                Some("device B flow"),
                Some(60),
            )
            .unwrap();
        assert!(acq_b.ok);

        // Agent B is still excluded from device A (same-serial mutual exclusion intact).
        let err = lock_a.check_admitted(Some("sess-b")).unwrap_err();
        assert_eq!(err.code(), "CONTROL_LOCKED");
        assert!(lock_b.check_admitted(Some("sess-b")).is_ok());

        // Traversal-like serials are safely flattened under `<runtime_dir>/devices/`.
        let sketchy = ControlLock::for_serial(tmp.path(), false, Some("../../etc/passwd"));
        assert!(sketchy.directory().starts_with(tmp.path().join("devices")));
        assert!(
            !sketchy
                .directory()
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        );
    }

    #[test]
    fn lease_kind_allows_concurrent_reads_and_exclusive_control() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-split"));

        // Multiple concurrent Read leases succeed simultaneously
        let r1 = lock
            .acquire_with_kind(
                LeaseKind::Read,
                Some("reader-1"),
                Some("R1"),
                Some("observe home"),
                Some(60),
                None,
            )
            .unwrap();
        assert_eq!(r1.control_lock.as_ref().unwrap().kind, LeaseKind::Read);

        let r2 = lock
            .acquire_read_lease(
                Some("reader-2"),
                Some("R2"),
                Some("read ax"),
                Some(60),
                None,
            )
            .unwrap();
        assert_eq!(r2.active_read_leases.len(), 2);

        // Release one reader keeps the other reader active
        let rel1 = lock.release_read_lease(Some("reader-1")).unwrap();
        assert_eq!(rel1.active_read_leases.len(), 1);
        assert_eq!(rel1.active_read_leases[0].owner, "R2");

        // Exclusive Control lease blocks competing Read and Control leases
        let ctl = lock
            .acquire_with_kind(
                LeaseKind::Control,
                Some("writer-1"),
                Some("W1"),
                Some("tap flow"),
                Some(60),
                None,
            )
            .unwrap();
        assert_eq!(ctl.control_lock.as_ref().unwrap().kind, LeaseKind::Control);
        assert_eq!(
            lock.acquire_read_lease(Some("reader-3"), Some("R3"), Some("peek"), Some(60), None)
                .unwrap_err()
                .code(),
            "CONTROL_LOCKED"
        );
    }

    #[test]
    fn cooperative_human_auto_yield_and_conflict_diagnostics() {
        let tmp = tempfile::tempdir().unwrap();
        let lock = ControlLock::in_dir(tmp.path().join("ctl-yield"));

        let acq = lock
            .acquire(Some("ai-1"), Some("AI"), Some("settings flow"), Some(120))
            .unwrap();
        let ep1 = acq.control_epoch.unwrap();

        let outcome = lock
            .record_human_input_event(
                &HumanAutoYieldPolicy::default(),
                &HumanInputEvent {
                    kind: HumanInputEventKind::Touch,
                    timestamp_epoch_s: None,
                    foreground_package: Some("com.whatsapp".into()),
                    expected_package: Some("com.android.settings".into()),
                    display_id: Some(0),
                    detail: Some("physical touch on display 0".into()),
                },
            )
            .unwrap();
        assert!(outcome.yielded);
        assert_eq!(outcome.code.as_deref(), Some("HUMAN_AUTO_YIELD"));
        assert_eq!(outcome.previous_owner.as_deref(), Some("AI"));
        assert_eq!(outcome.previous_epoch, Some(ep1));
        assert!(outcome.new_epoch.unwrap() > ep1);
        assert!(!lock.has_active_lease().unwrap());
        assert!(lock.human_yield_active().unwrap().is_some());

        // Prior AI epoch is cleanly fenced with EPOCH_MISMATCH
        assert_eq!(
            lock.validate_epoch(ep1, Some("ai-1")).unwrap_err().code(),
            "EPOCH_MISMATCH"
        );

        // Structured conflict diagnostics
        assert!(
            diagnose_human_app_conflict("com.android.settings", "com.android.settings").is_none()
        );
        let app_conflict =
            diagnose_human_app_conflict("com.android.settings", "com.whatsapp").unwrap();
        assert_eq!(app_conflict.code, "HUMAN_APP_CONFLICT");
        assert_eq!(
            app_conflict.clone().into_core_error().code(),
            "HUMAN_APP_CONFLICT"
        );

        assert!(diagnose_display0_modal_escaped(0, 0, "PermissionDialog").is_none());
        assert!(diagnose_display0_modal_escaped(2, 2, "PermissionDialog").is_none());
        let modal =
            diagnose_display0_modal_escaped(2, 0, "com.android.permissioncontroller").unwrap();
        assert_eq!(modal.code, "DISPLAY0_MODAL_ESCAPED");
        assert_eq!(modal.into_core_error().code(), "DISPLAY0_MODAL_ESCAPED");
    }
}
