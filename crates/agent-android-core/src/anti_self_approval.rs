//! Anti-self-approval process-lineage & environment verification (see `SECURITY.md`).
//!
//! Ensures operator-only privileged actions (such as `agent-android resume`) fail closed
//! with `AGENT_SELF_APPROVAL_BLOCKED` (`EXIT_POLICY`) whenever invoked by an AI agent
//! child process (detected via agent environment markers or OS process ancestry:
//! Linux `/proc/<pid>`, macOS `ps`, Windows CIM `Win32_Process`).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{CoreError, CoreResult};
use crate::runtime_paths::{ensure_private_dir, write_private_bytes};

/// Explicit Claude-Code-style opt-in flag required when an AI agent or non-interactive caller
/// intentionally latches a persistent human-only stop (`stop` / `pause` / `estop`).
pub const DANGEROUSLY_ALLOW_AGENT_STOP_FLAG: &str = "--dangerously-allow-agent-stop";

/// Policy error code returned when an agent or non-interactive caller attempts to latch a
/// persistent manual stop without [`DANGEROUSLY_ALLOW_AGENT_STOP_FLAG`].
pub const AGENT_STOP_CONFIRMATION_REQUIRED_CODE: &str = "AGENT_STOP_CONFIRMATION_REQUIRED";

/// Environment variable names indicating the current process runs inside an AI agent / MCP host.
pub const AGENT_ENV_MARKERS: &[&str] = &[
    "AGENT_ANDROID_AGENT_PROCESS",
    "AGENT_ANDROID_AGENT_PID",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CODEX_CI",
    "CODEX_SANDBOX",
    "CODEX_THREAD_ID",
    "CURSOR_AGENT",
    "ANTIGRAVITY_AGENT",
    "ANTIGRAVITY_CONVERSATION_ID",
    "T3CODE_THREAD_ID",
    "T3_ACP_MCP_ENDPOINT",
    "HERMES_AGENT",
    "HERMES_SESSION_ID",
    "HERMES_SESSION_PLATFORM",
    "OPENCLAW_AGENT",
    "OPENCODE",
    "MCP_SERVER",
];

/// Filename inside `<runtime_dir>` persisting live MCP/agent host PIDs & POSIX session IDs (`0600`).
pub const ACTIVE_AGENT_PIDS_FILENAME: &str = "active_agent_pids.json";

/// Executable / process-name markers indicating an AI agent or MCP server ancestor.
pub const AGENT_ANCESTOR_PATTERNS: &[&str] = &[
    "agent-android-mcp",
    "claude",
    "codex",
    "cursor-agent",
    "antigravity",
    "agy",
    "t3-code",
    "openclaw",
    "opencode",
    "windsurf",
    "cline",
    "aider",
    "gemini",
    "copilot",
    "hermes",
    "hermes_cli",
];

/// Structured detection result identifying why the current invocation looks like an AI agent
/// or non-interactive shell rather than a local human operator terminal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCallerDetection {
    /// Signal category: `"env_marker"` | `"ancestor_process"` | `"non_interactive_tty"`.
    pub signal: String,
    /// Human-readable summary of why an agent/non-interactive caller was detected.
    pub reason: String,
    /// Optional matched marker name, ancestor command, or TTY detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Structured result of an anti-self-approval process lineage check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageVerdict {
    pub allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_ancestor: Option<String>,
    #[serde(default)]
    pub checked_pids: Vec<u32>,
}

fn env_value_is_active(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Inspect an environment map for any active AI-agent / MCP-server marker variables.
///
/// Returns the first matched marker variable name (`AGENT_ANDROID_AGENT_PROCESS`,
/// `AGENT_ANDROID_AGENT_PID`, `CLAUDECODE`, `CODEX_CI`, `CURSOR_AGENT`,
/// `ANTIGRAVITY_AGENT`, or `MCP_SERVER`).
pub fn check_env_for_agent_markers(env: &HashMap<String, String>) -> Option<String> {
    for &marker in AGENT_ENV_MARKERS {
        if let Some(val) = env.get(marker) {
            if env_value_is_active(val) {
                return Some(marker.to_string());
            }
        }
    }
    None
}

/// Read only the known agent marker variables from the current OS environment using `var_os`,
/// so non-UTF-8 environment variables can never cause a panic.
fn read_os_agent_env_map() -> HashMap<String, String> {
    let mut env = HashMap::new();
    for &marker in AGENT_ENV_MARKERS {
        if let Some(val) = std::env::var_os(marker) {
            env.insert(marker.to_string(), val.to_string_lossy().into_owned());
        }
    }
    env
}

fn check_os_env_for_agent_markers() -> Option<String> {
    for &marker in AGENT_ENV_MARKERS {
        if let Some(val) = std::env::var_os(marker) {
            if env_value_is_active(&val.to_string_lossy()) {
                return Some(marker.to_string());
            }
        }
    }
    None
}

fn clean_cmdline_token(token: &str) -> &str {
    token
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '(' | ')'))
}

fn token_basename_stem(token: &str) -> Option<String> {
    let cleaned = clean_cmdline_token(token);
    if cleaned.is_empty() || cleaned.starts_with('-') {
        return None;
    }
    let basename = cleaned
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(cleaned)
        .to_ascii_lowercase();
    let stem = basename.strip_suffix(".exe").unwrap_or(&basename);
    (!stem.is_empty()).then(|| stem.to_string())
}

fn stem_matches_agent_pattern(stem: &str, allow_space_suffix: bool) -> Option<&'static str> {
    for &pattern in AGENT_ANCESTOR_PATTERNS {
        if stem == pattern
            || stem.starts_with(&format!("{pattern}-"))
            || stem.starts_with(&format!("{pattern}."))
            || stem.starts_with(&format!("{pattern}@"))
            || (allow_space_suffix && stem.starts_with(&format!("{pattern} ")))
        {
            return Some(pattern);
        }
    }
    None
}

/// Match the leading whitespace-delimited word of a rewritten `process.title` token (e.g.
/// `"claude worker /srv/x"`) when that word has no path separator, avoiding false positives on
/// space-containing directory paths like `"/opt/claude tools/bin/bash"`.
fn first_word_agent_stem(cleaned: &str) -> Option<(&'static str, String)> {
    if !cleaned.contains(char::is_whitespace) {
        return None;
    }
    let first_word = cleaned.split_whitespace().next()?;
    if first_word.is_empty() || first_word.starts_with('-') || first_word.contains(['/', '\\']) {
        return None;
    }
    let lower = first_word.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    let pat = stem_matches_agent_pattern(stem, false)?;
    Some((pat, stem.to_string()))
}

fn token_matches_agent_pattern_with(token: &str, allow_proctitle: bool) -> Option<&'static str> {
    if let Some(stem) = token_basename_stem(token) {
        if let Some(pat) = stem_matches_agent_pattern(&stem, allow_proctitle) {
            return Some(pat);
        }
    }
    if allow_proctitle {
        first_word_agent_stem(clean_cmdline_token(token)).map(|(pat, _)| pat)
    } else {
        None
    }
}

fn token_matches_agent_pattern(token: &str) -> Option<&'static str> {
    token_matches_agent_pattern_with(token, false)
}

fn token_display_exe(token: &str) -> Option<String> {
    if let Some((_, stem)) = first_word_agent_stem(clean_cmdline_token(token)) {
        return Some(stem);
    }
    token_basename_stem(token).and_then(|s| s.split_whitespace().next().map(ToString::to_string))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherKind {
    Wrapper,
    Interpreter,
}

fn classify_launcher(stem: &str) -> Option<LauncherKind> {
    if matches!(
        stem,
        "env"
            | "timeout"
            | "nice"
            | "nohup"
            | "stdbuf"
            | "caffeinate"
            | "setsid"
            | "exec"
            | "sudo"
            | "doas"
    ) {
        return Some(LauncherKind::Wrapper);
    }
    if stem == "python"
        || stem == "py"
        || stem.starts_with("python2")
        || stem.starts_with("python3")
        || stem.starts_with("pypy")
        || matches!(
            stem,
            "node"
                | "nodejs"
                | "bun"
                | "deno"
                | "npx"
                | "pnpx"
                | "bunx"
                | "tsx"
                | "ts-node"
                | "uv"
                | "uvx"
                | "pipx"
                | "ruby"
                | "perl"
        )
    {
        return Some(LauncherKind::Interpreter);
    }
    None
}

fn wrapper_flag_takes_value(launcher: &str, flag: &str) -> bool {
    match launcher {
        "env" => matches!(
            flag,
            "-u" | "--unset" | "-C" | "--chdir" | "-S" | "--split-string" | "-P"
        ),
        "timeout" => matches!(flag, "-k" | "--kill-after" | "-s" | "--signal"),
        "nice" => matches!(flag, "-n" | "--adjustment"),
        "stdbuf" => matches!(
            flag,
            "-i" | "--input" | "-o" | "--output" | "-e" | "--error"
        ),
        "sudo" => matches!(
            flag,
            "-u" | "--user"
                | "-g"
                | "--group"
                | "-C"
                | "-D"
                | "-h"
                | "-p"
                | "-r"
                | "-t"
                | "-T"
                | "-U"
        ),
        "doas" => matches!(flag, "-u" | "-C"),
        "caffeinate" => matches!(flag, "-t" | "-w"),
        _ => false,
    }
}

fn interpreter_flag_takes_value(launcher: &str, flag: &str) -> bool {
    match launcher {
        s if s.starts_with("python") || s.starts_with("pypy") || s == "py" => {
            matches!(flag, "-W" | "-X" | "--check-hash-based-pycs")
        }
        "node" | "nodejs" | "tsx" | "ts-node" => matches!(
            flag,
            "-r" | "--require" | "--import" | "--loader" | "--conditions" | "-C"
        ),
        "npx" | "pnpx" | "bunx" => matches!(flag, "-p" | "--package"),
        "uv" | "uvx" => matches!(
            flag,
            "--from" | "--with" | "--python" | "-p" | "--directory" | "--project"
        ),
        "pipx" => matches!(flag, "--spec" | "--python"),
        "deno" => matches!(flag, "--config" | "-c" | "--import-map" | "--env-file"),
        "ruby" | "perl" => matches!(flag, "-I" | "-r"),
        _ => false,
    }
}

fn is_inline_code_flag(launcher: &str, flag: &str) -> bool {
    if matches!(flag, "-e" | "--eval") {
        return true;
    }
    if flag == "-c" && launcher != "deno" {
        return true;
    }
    flag == "-p" && matches!(launcher, "node" | "nodejs" | "ruby" | "perl")
}

fn is_windows_abs_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    (bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/'))
        || s.starts_with("\\\\")
}

fn has_windows_exe_suffix(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.ends_with(".exe")
        || lower.ends_with(".cmd")
        || lower.ends_with(".bat")
        || lower.ends_with(".com")
}

fn split_cmdline_tokens(cmdline: &str) -> Vec<String> {
    if cmdline.contains('\0') {
        return cmdline
            .split('\0')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(ToString::to_string)
            .collect();
    }
    let mut raw_tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for ch in cmdline.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch.is_whitespace() {
            if !current.is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        raw_tokens.push(current);
    }

    // Rejoin unquoted space-containing executable paths for `argv[0]` on Windows
    // (`C:\Program Files\Claude\claude.exe`) and macOS `.app` bundles
    // (`/Applications/Google Antigravity.app/Contents/MacOS/antigravity`).
    if raw_tokens.len() > 1 {
        let first = &raw_tokens[0];
        if is_windows_abs_path(first) && !has_windows_exe_suffix(first) {
            if let Some(end) = raw_tokens
                .iter()
                .enumerate()
                .skip(1)
                .take_while(|(_, t)| !t.starts_with('-') && !is_windows_abs_path(t))
                .find_map(|(idx, t)| has_windows_exe_suffix(t).then_some(idx))
            {
                let joined = raw_tokens[..=end].join(" ");
                let mut out = Vec::with_capacity(raw_tokens.len() - end);
                out.push(joined);
                out.extend(raw_tokens.into_iter().skip(end + 1));
                return out;
            }
        } else if first.starts_with('/') && !first.contains(".app/Contents/") {
            if let Some(end) = raw_tokens
                .iter()
                .enumerate()
                .skip(1)
                .take_while(|(_, t)| !t.starts_with('-') && !t.starts_with('/'))
                .find_map(|(idx, t)| t.contains(".app/Contents/").then_some(idx))
            {
                let joined = raw_tokens[..=end].join(" ");
                let mut out = Vec::with_capacity(raw_tokens.len() - end);
                out.push(joined);
                out.extend(raw_tokens.into_iter().skip(end + 1));
                return out;
            }
        }
    }
    raw_tokens
}

/// Match an ancestor process command line strictly at executable (`argv[0]`) or
/// launcher/interpreter target positions (`env`, `timeout`, `sudo`, `python -m`,
/// `node <script>`, `npx <pkg>`, `uv run ...`), avoiding false positives from
/// arbitrary arguments, paths, session names, or hostnames.
///
/// Parity note: keep matcher & Linux `/proc` selector in sync with sibling repo
/// `agent-iphone/crates/agent-iphone-core/src/anti_self_approval.rs`.
fn cmdline_matches_agent_pattern(cmdline: &str) -> Option<&'static str> {
    let tokens = split_cmdline_tokens(cmdline);
    let mut i = 0;
    while i < tokens.len() {
        if let Some(pat) = token_matches_agent_pattern_with(&tokens[i], i == 0) {
            return Some(pat);
        }
        let Some(stem) = token_basename_stem(&tokens[i]) else {
            break;
        };
        match classify_launcher(&stem) {
            None => break,
            Some(LauncherKind::Wrapper) => {
                i += 1;
                let mut skipped_timeout_duration = stem != "timeout";
                while i < tokens.len() {
                    let tok = clean_cmdline_token(&tokens[i]);
                    if tok == "--" {
                        i += 1;
                        break;
                    }
                    if tok.starts_with('-') {
                        let takes_val = !tok.contains('=') && wrapper_flag_takes_value(&stem, tok);
                        i += if takes_val { 2 } else { 1 };
                        continue;
                    }
                    if stem == "env" && tok.contains('=') {
                        i += 1;
                        continue;
                    }
                    if !skipped_timeout_duration {
                        skipped_timeout_duration = true;
                        i += 1;
                        continue;
                    }
                    break;
                }
            }
            Some(LauncherKind::Interpreter) => {
                i += 1;
                let mut consumed_subcommand = false;
                let mut target_idx: Option<usize> = None;
                while i < tokens.len() {
                    let tok = clean_cmdline_token(&tokens[i]);
                    if tok == "-m" {
                        return tokens
                            .get(i + 1)
                            .and_then(|t| token_matches_agent_pattern(t));
                    }
                    if is_inline_code_flag(&stem, tok) {
                        return None;
                    }
                    if tok == "--" {
                        target_idx = (i + 1 < tokens.len()).then_some(i + 1);
                        break;
                    }
                    if tok.starts_with('-') {
                        let takes_val =
                            !tok.contains('=') && interpreter_flag_takes_value(&stem, tok);
                        i += if takes_val { 2 } else { 1 };
                        continue;
                    }
                    if !consumed_subcommand {
                        if stem == "uv" && tok == "tool" {
                            consumed_subcommand = true;
                            i += 1;
                            if tokens
                                .get(i)
                                .is_some_and(|t| clean_cmdline_token(t) == "run")
                            {
                                i += 1;
                            }
                            continue;
                        }
                        if matches!(
                            (stem.as_str(), tok),
                            ("uv" | "pipx" | "deno", "run") | ("bun", "run" | "x")
                        ) {
                            consumed_subcommand = true;
                            i += 1;
                            continue;
                        }
                    }
                    target_idx = Some(i);
                    break;
                }
                let Some(idx) = target_idx else {
                    break;
                };
                if let Some(pat) = token_matches_agent_pattern(&tokens[idx]) {
                    return Some(pat);
                }
                if token_basename_stem(&tokens[idx])
                    .as_deref()
                    .and_then(classify_launcher)
                    .is_some()
                {
                    i = idx;
                    continue;
                }
                break;
            }
        }
    }
    None
}

/// Inspect an ordered `(pid, cmdline)` ancestor list for known AI agent or MCP server processes.
///
/// Returns `Some((pid, matched_description))` for the nearest matching ancestor, reporting
/// only the matched pattern, PID, and executable basename (never full ancestor argv).
pub fn check_ancestor_cmdlines(ancestors: &[(u32, String)]) -> Option<(u32, String)> {
    for (pid, cmdline) in ancestors {
        if let Some(pat) = cmdline_matches_agent_pattern(cmdline) {
            let exe = split_cmdline_tokens(cmdline)
                .first()
                .and_then(|t| token_display_exe(t))
                .unwrap_or_else(|| pat.to_string());
            return Some((*pid, format!("{pat} (pid={pid}, exe={exe})")));
        }
    }
    None
}

/// Evaluate anti-self-approval lineage rules against explicit `env` and `ancestors` inputs.
///
/// Always fails closed with `AGENT_SELF_APPROVAL_BLOCKED` (`EXIT_POLICY`) when any agent
/// environment marker or ancestor process is detected.
pub fn evaluate_lineage_from_inputs(
    env: &HashMap<String, String>,
    ancestors: &[(u32, String)],
) -> CoreResult<LineageVerdict> {
    let checked_pids: Vec<u32> = ancestors.iter().map(|(pid, _)| *pid).collect();

    if let Some(marker) = check_env_for_agent_markers(env) {
        let reason = format!(
            "Refused operator-only action: agent environment marker '{marker}' is active in current process."
        );
        return Err(CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            reason,
            json!({
                "matched_env": marker,
                "checked_pids": checked_pids,
            }),
        ));
    }

    if let Some((pid, matched)) = check_ancestor_cmdlines(ancestors) {
        let reason = format!(
            "Refused operator-only action: detected AI agent / MCP ancestor process {matched}."
        );
        return Err(CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            reason,
            json!({
                "matched_pid": pid,
                "matched_ancestor": matched,
                "checked_pids": checked_pids,
            }),
        ));
    }

    Ok(LineageVerdict {
        allowed: true,
        reason: None,
        matched_env: None,
        matched_ancestor: None,
        checked_pids,
    })
}

#[cfg(target_os = "linux")]
fn parse_proc_stat_comm_and_ppid(stat: &str) -> Option<(String, u32)> {
    let lparen = stat.find('(')?;
    let rparen = stat.rfind(')')?;
    if rparen <= lparen {
        return None;
    }
    let comm = stat[lparen + 1..rparen].to_string();
    let rest = stat.get(rparen + 1..)?.trim_start();
    // Fields after `(comm)`: <state> <ppid> ...
    let mut parts = rest.split_whitespace();
    let _state = parts.next()?;
    let ppid_str = parts.next()?;
    let ppid = ppid_str.parse::<u32>().ok()?;
    Some((comm, ppid))
}

/// Combine Linux `/proc/<pid>/exe` and NUL-delimited `/proc/<pid>/cmdline` without
/// shifting `argv[0]` out of position (e.g., native Linux Claude Code whose resolved exe
/// is `.../versions/2.1.x` while `argv[0]` is `.../bin/claude`, or `timeout 30 claude`).
#[cfg(any(target_os = "linux", test))]
fn select_linux_ancestor_cmdline(exe: Option<&str>, raw_cmdline: &str) -> String {
    let cleaned_exe = exe
        .map(str::trim)
        .map(|e| e.strip_suffix(" (deleted)").unwrap_or(e).trim())
        .filter(|e| !e.is_empty());

    if let Some(exe_path) = cleaned_exe {
        if token_matches_agent_pattern(exe_path).is_some() {
            return format!("{exe_path}\0");
        }
        if raw_cmdline.trim_matches('\0').trim().is_empty() {
            return format!("{exe_path}\0");
        }
        if token_basename_stem(exe_path)
            .as_deref()
            .and_then(classify_launcher)
            .is_some()
        {
            let tokens = split_cmdline_tokens(raw_cmdline);
            let argv0_recognized = tokens.first().is_some_and(|first| {
                token_matches_agent_pattern_with(first, true).is_some()
                    || token_basename_stem(first)
                        .as_deref()
                        .and_then(classify_launcher)
                        .is_some()
            });
            if !argv0_recognized {
                let mut replaced = Vec::with_capacity(tokens.len().max(1));
                replaced.push(exe_path.to_string());
                replaced.extend(tokens.into_iter().skip(1));
                let mut joined = replaced.join("\0");
                joined.push('\0');
                return joined;
            }
        }
    }

    raw_cmdline.to_string()
}

#[cfg(target_os = "linux")]
fn collect_linux_ancestors() -> CoreResult<Vec<(u32, String)>> {
    const MAX_ANCESTOR_DEPTH: usize = 64;
    let mut ancestors = Vec::new();
    let mut visited = HashSet::new();

    let self_pid = std::process::id();
    let self_stat = std::fs::read_to_string(format!("/proc/{self_pid}/stat")).map_err(|e| {
        CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            format!(
                "Fail-closed: unable to read /proc/{self_pid}/stat for anti-self-approval: {e}"
            ),
            json!({ "pid": self_pid }),
        )
    })?;
    let (_, mut cursor) = parse_proc_stat_comm_and_ppid(&self_stat).ok_or_else(|| {
        CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            format!("Fail-closed: unable to parse parent PID from /proc/{self_pid}/stat."),
            json!({ "pid": self_pid }),
        )
    })?;

    for _ in 0..MAX_ANCESTOR_DEPTH {
        if cursor == 0 || !visited.insert(cursor) {
            break;
        }
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{cursor}/stat")) else {
            break;
        };
        let Some((comm, ppid)) = parse_proc_stat_comm_and_ppid(&stat) else {
            break;
        };
        let raw_cmdline = std::fs::read(format!("/proc/{cursor}/cmdline"))
            .ok()
            .map(|raw| String::from_utf8_lossy(&raw).into_owned())
            .filter(|s| !s.trim_matches('\0').trim().is_empty())
            .unwrap_or_else(|| comm.clone());

        let exe_path = std::fs::read_link(format!("/proc/{cursor}/exe"))
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());

        let selected = select_linux_ancestor_cmdline(exe_path.as_deref(), &raw_cmdline);

        ancestors.push((cursor, selected));
        if cursor == 1 || ppid == cursor {
            break;
        }
        cursor = ppid;
    }

    ensure_non_empty_ancestors(self_pid, ancestors, "linux")
}

/// Parse a single `ps -o ppid=,command= -p <pid>` output line into `(ppid, command)`.
pub fn parse_ps_ppid_command(raw: &str) -> Option<(u32, String)> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let idx = trimmed.find(char::is_whitespace)?;
        let ppid = trimmed[..idx].parse::<u32>().ok()?;
        let cmd = trimmed[idx..].trim_start().to_string();
        if cmd.is_empty() {
            return None;
        }
        return Some((ppid, cmd));
    }
    None
}

/// Parse a Windows CIM `Win32_Process` output line (`"<ppid>|<command>"`, tab, or whitespace)
/// into `(ppid, command)`.
pub fn parse_windows_cim_line(raw: &str) -> Option<(u32, String)> {
    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let (ppid_str, cmd_raw) = if let Some((p, c)) = trimmed.split_once('|') {
            (p.trim(), c.trim())
        } else if let Some((p, c)) = trimmed.split_once('\t') {
            (p.trim(), c.trim())
        } else {
            let idx = trimmed.find(char::is_whitespace)?;
            (trimmed[..idx].trim(), trimmed[idx..].trim_start())
        };
        let ppid = ppid_str.parse::<u32>().ok()?;
        if cmd_raw.is_empty() {
            return None;
        }
        return Some((ppid, cmd_raw.to_string()));
    }
    None
}

fn ensure_non_empty_ancestors(
    self_pid: u32,
    ancestors: Vec<(u32, String)>,
    platform: &str,
) -> CoreResult<Vec<(u32, String)>> {
    if self_pid > 1 && ancestors.is_empty() {
        return Err(CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            format!("Fail-closed: {platform} ancestor lineage collection yielded empty ancestors."),
            json!({ "pid": self_pid, "platform": platform }),
        ));
    }
    Ok(ancestors)
}

/// Parse a full `ps -axo pid=,ppid=,command=` table into `pid -> (ppid, command)`.
pub fn parse_ps_table(raw: &str) -> HashMap<u32, (u32, String)> {
    let mut table = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(pid_end) = trimmed.find(char::is_whitespace) else {
            continue;
        };
        let Ok(pid) = trimmed[..pid_end].parse::<u32>() else {
            continue;
        };
        let rest = trimmed[pid_end..].trim_start();
        if let Some((ppid, cmd)) = parse_ps_ppid_command(rest) {
            table.insert(pid, (ppid, cmd));
        }
    }
    table
}

/// Parse a full Windows CIM `Win32_Process` snapshot (`"<pid>|<ppid>|<command>"` per line)
/// into `pid -> (ppid, command)`.
pub fn parse_windows_cim_table(raw: &str) -> HashMap<u32, (u32, String)> {
    let mut table = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let Some((pid_str, rest)) = trimmed.split_once('|') else {
            continue;
        };
        let Ok(pid) = pid_str.trim().parse::<u32>() else {
            continue;
        };
        if let Some((ppid, cmd)) = parse_windows_cim_line(rest) {
            table.insert(pid, (ppid, cmd));
        }
    }
    table
}

/// Walk parent links in an in-memory `pid -> (ppid, command)` process table starting from
/// `start_pid`'s parent up to 64 hops (cycle-safe).
pub fn walk_ancestor_table(
    start_pid: u32,
    table: &HashMap<u32, (u32, String)>,
    root_pid: u32,
) -> Vec<(u32, String)> {
    const MAX_ANCESTOR_DEPTH: usize = 64;
    let mut ancestors = Vec::new();
    let mut visited = HashSet::new();
    visited.insert(start_pid);
    let Some(&(mut cursor, _)) = table.get(&start_pid) else {
        return ancestors;
    };
    for _ in 0..MAX_ANCESTOR_DEPTH {
        if cursor == 0 || !visited.insert(cursor) {
            break;
        }
        let Some((ppid, cmdline)) = table.get(&cursor) else {
            break;
        };
        ancestors.push((cursor, cmdline.clone()));
        if cursor == root_pid || *ppid == cursor {
            break;
        }
        cursor = *ppid;
    }
    ancestors
}

#[cfg(target_os = "macos")]
fn collect_macos_ancestors() -> CoreResult<Vec<(u32, String)>> {
    let self_pid = std::process::id();
    let output = std::process::Command::new("/bin/ps")
        .args(["-axo", "pid=,ppid=,command="])
        .output()
        .map_err(|_| {
            CoreError::policy_with_details(
                "AGENT_SELF_APPROVAL_BLOCKED",
                "Fail-closed: macOS `ps` ancestor lineage probe failed for current process.",
                json!({ "pid": self_pid, "platform": "macos" }),
            )
        })?;
    if !output.status.success() {
        return Err(CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            "Fail-closed: macOS `ps` ancestor lineage probe failed for current process.",
            json!({ "pid": self_pid, "platform": "macos" }),
        ));
    }
    let table = parse_ps_table(&String::from_utf8_lossy(&output.stdout));
    let ancestors = walk_ancestor_table(self_pid, &table, 1);
    ensure_non_empty_ancestors(self_pid, ancestors, "macos")
}

#[cfg(target_os = "windows")]
fn collect_windows_ancestors() -> CoreResult<Vec<(u32, String)>> {
    let self_pid = std::process::id();
    let script = "Get-CimInstance Win32_Process | ForEach-Object { $c = if ($_.CommandLine) { $_.CommandLine } elseif ($_.ExecutablePath) { $_.ExecutablePath } else { $_.Name }; Write-Output \"$($_.ProcessId)|$($_.ParentProcessId)|$c\" }";
    let output = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
        .map_err(|_| {
            CoreError::policy_with_details(
                "AGENT_SELF_APPROVAL_BLOCKED",
                "Fail-closed: Windows CIM ancestor lineage probe failed for current process.",
                json!({ "pid": self_pid, "platform": "windows" }),
            )
        })?;
    if !output.status.success() {
        return Err(CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            "Fail-closed: Windows CIM ancestor lineage probe failed for current process.",
            json!({ "pid": self_pid, "platform": "windows" }),
        ));
    }
    let table = parse_windows_cim_table(&String::from_utf8_lossy(&output.stdout));
    let ancestors = walk_ancestor_table(self_pid, &table, 4);
    ensure_non_empty_ancestors(self_pid, ancestors, "windows")
}

fn collect_ancestors() -> CoreResult<Vec<(u32, String)>> {
    #[cfg(target_os = "linux")]
    {
        collect_linux_ancestors()
    }
    #[cfg(target_os = "macos")]
    {
        collect_macos_ancestors()
    }
    #[cfg(target_os = "windows")]
    {
        collect_windows_ancestors()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Err(CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            "Fail-closed: ancestor lineage collection is unsupported on this OS.",
            json!({ "pid": std::process::id(), "platform": std::env::consts::OS }),
        ))
    }
}

/// Verify that the current process is NOT running inside or descended from an AI agent / MCP host.
///
/// Fails closed with `CoreError::policy("AGENT_SELF_APPROVAL_BLOCKED", ...)` (`EXIT_POLICY`)
/// if any agent environment marker (`AGENT_ENV_MARKERS`) is set, if `/proc` lineage collection
/// fails unexpectedly on Linux, or if any OS process ancestor matches `AGENT_ANCESTOR_PATTERNS`.
pub fn verify_current_process_not_agent_descendant() -> CoreResult<LineageVerdict> {
    let env = read_os_agent_env_map();
    let ancestors = collect_ancestors()?;
    evaluate_lineage_from_inputs(&env, &ancestors)
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ActiveAgentPidStore {
    #[serde(default)]
    entries: Vec<ActiveAgentPidEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActiveAgentPidEntry {
    pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    session_id: Option<u32>,
    registered_at_ms: u64,
}

fn is_pid_alive(pid: u32, registered_at_ms: u64, now_ms: u64) -> bool {
    if pid <= 1 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let _ = (registered_at_ms, now_ms);
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        now_ms.saturating_sub(registered_at_ms) < 24 * 60 * 60 * 1000
    }
}

/// Read the parent PID (`ppid`) of `pid` using `/proc/<pid>/stat` on Linux.
pub fn read_parent_pid(pid: u32) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        parse_proc_stat_comm_and_ppid(&raw).map(|(_, ppid)| ppid)
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        if pid == std::process::id() {
            let ppid = std::os::unix::process::parent_id();
            return (ppid > 0).then_some(ppid);
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        None
    }
}

/// Read `comm` process name from Linux `/proc/<pid>/stat` (inside `(comm)`).
pub fn read_process_comm(pid: u32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        parse_proc_stat_comm_and_ppid(&raw).map(|(comm, _)| comm)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// Read POSIX session ID (`sid`, field 6 of `/proc/<pid>/stat`, i.e. 4th field after `(comm)`) on Linux.
pub fn read_process_session_id(pid: u32) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let close = raw.rfind(')')?;
        let rest = raw.get(close + 1..)?.trim_start();
        rest.split_whitespace()
            .nth(3)?
            .parse::<u32>()
            .ok()
            .filter(|&s| s > 1)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

fn is_shell_wrapper_comm(comm: &str) -> bool {
    matches!(
        comm.trim().to_ascii_lowercase().as_str(),
        "bash" | "zsh" | "fish" | "sh" | "dash" | "ksh" | "tcsh" | "csh" | "nu"
    )
}

fn is_root_session_boundary_comm(comm: &str) -> bool {
    matches!(
        comm.trim().to_ascii_lowercase().as_str(),
        "tmux: server"
            | "tmux"
            | "screen"
            | "systemd"
            | "init"
            | "launchd"
            | "sshd"
            | "login"
            | "terminal"
            | "iterm2"
            | "warp"
            | "tabby"
            | "gnome-terminal-server"
            | "wezterm-gui"
            | "kitty"
            | "alacritty"
            | "xterm"
            | "konsole"
            | "foot"
            | "ghostty"
    )
}

/// Register `mcp_pid` (walking upward past any intermediate shell wrappers to also register
/// the owning AI coding agent host PID and POSIX session ID) into
/// `<runtime_dir>/active_agent_pids.json` with `0600` permissions, pruning dead PIDs.
pub fn register_active_agent_pids_in_dir(runtime_dir: &Path, mcp_pid: u32) -> CoreResult<Vec<u32>> {
    ensure_private_dir(runtime_dir)?;
    let path = runtime_dir.join(ACTIVE_AGENT_PIDS_FILENAME);
    let now_ms = now_epoch_ms();
    let mut store: ActiveAgentPidStore = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();

    store
        .entries
        .retain(|e| is_pid_alive(e.pid, e.registered_at_ms, now_ms));

    let mcp_sid = read_process_session_id(mcp_pid);
    let mut to_add: Vec<(u32, Option<u32>)> = Vec::new();
    if mcp_pid > 1 {
        to_add.push((mcp_pid, mcp_sid));
    }
    let mut cursor = mcp_pid;
    for _ in 0..16 {
        let Some(ppid) = read_parent_pid(cursor).filter(|&p| p > 1 && p != cursor) else {
            break;
        };
        let comm = read_process_comm(ppid).unwrap_or_default();
        if is_root_session_boundary_comm(&comm) {
            break;
        }
        if is_shell_wrapper_comm(&comm) {
            cursor = ppid;
            continue;
        }
        to_add.push((ppid, read_process_session_id(ppid)));
        break;
    }
    if let Some(env_pid) = std::env::var("AGENT_ANDROID_AGENT_PID")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&p| p > 1)
    {
        to_add.push((env_pid, read_process_session_id(env_pid)));
    }

    for (pid, sid) in to_add {
        if let Some(existing) = store.entries.iter_mut().find(|e| e.pid == pid) {
            existing.registered_at_ms = now_ms;
            if sid.is_some() {
                existing.session_id = sid;
            }
        } else {
            store.entries.push(ActiveAgentPidEntry {
                pid,
                session_id: sid,
                registered_at_ms: now_ms,
            });
        }
    }

    let bytes = serde_json::to_vec_pretty(&store)?;
    write_private_bytes(&path, &bytes)?;
    Ok(store.entries.into_iter().map(|e| e.pid).collect())
}

/// Unregister `pids` from `<runtime_dir>/active_agent_pids.json` (preserving `0600` permissions).
pub fn unregister_active_agent_pids_in_dir(
    runtime_dir: &Path,
    pids: &[u32],
) -> CoreResult<Vec<u32>> {
    ensure_private_dir(runtime_dir)?;
    let path = runtime_dir.join(ACTIVE_AGENT_PIDS_FILENAME);
    let now_ms = now_epoch_ms();
    let mut store: ActiveAgentPidStore = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    store
        .entries
        .retain(|e| !pids.contains(&e.pid) && is_pid_alive(e.pid, e.registered_at_ms, now_ms));
    let bytes = serde_json::to_vec_pretty(&store)?;
    write_private_bytes(&path, &bytes)?;
    Ok(store.entries.into_iter().map(|e| e.pid).collect())
}

fn load_active_agent_entries_in_dir(runtime_dir: &Path) -> CoreResult<Vec<ActiveAgentPidEntry>> {
    let path = runtime_dir.join(ACTIVE_AGENT_PIDS_FILENAME);
    match std::fs::symlink_metadata(&path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(CoreError::policy_with_details(
                "AGENT_SELF_APPROVAL_BLOCKED",
                format!("Fail-closed: unable to inspect {ACTIVE_AGENT_PIDS_FILENAME}: {err}"),
                json!({ "source": ACTIVE_AGENT_PIDS_FILENAME }),
            ));
        }
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(CoreError::policy_with_details(
                "AGENT_SELF_APPROVAL_BLOCKED",
                format!("Fail-closed: refusing symlink {ACTIVE_AGENT_PIDS_FILENAME}."),
                json!({ "source": ACTIVE_AGENT_PIDS_FILENAME }),
            ));
        }
        Ok(_) => {}
    }
    let bytes = std::fs::read(&path).map_err(|err| {
        CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            format!("Fail-closed: unable to read {ACTIVE_AGENT_PIDS_FILENAME}: {err}"),
            json!({ "source": ACTIVE_AGENT_PIDS_FILENAME }),
        )
    })?;
    let store: ActiveAgentPidStore = serde_json::from_slice(&bytes).map_err(|err| {
        CoreError::policy_with_details(
            "AGENT_SELF_APPROVAL_BLOCKED",
            format!("Fail-closed: corrupted {ACTIVE_AGENT_PIDS_FILENAME}: {err}"),
            json!({ "source": ACTIVE_AGENT_PIDS_FILENAME }),
        )
    })?;
    let now_ms = now_epoch_ms();
    Ok(store
        .entries
        .into_iter()
        .filter(|e| is_pid_alive(e.pid, e.registered_at_ms, now_ms))
        .collect())
}

/// Load currently live registered agent PIDs from `<runtime_dir>/active_agent_pids.json`.
pub fn load_active_agent_pids_in_dir(runtime_dir: &Path) -> Vec<u32> {
    load_active_agent_entries_in_dir(runtime_dir)
        .unwrap_or_default()
        .into_iter()
        .map(|e| e.pid)
        .collect()
}

/// Verify that `caller_pid` (or its ancestors / explicit `agent_pid` / Unix session ID) is not
/// registered in `<runtime_dir>/active_agent_pids.json`.
pub fn verify_pid_not_in_active_agent_pids(
    caller_pid: u32,
    ancestor_pids: &[u32],
    explicit_agent_pid: Option<u32>,
    runtime_dir: Option<&Path>,
) -> CoreResult<()> {
    if let Some(apid) = explicit_agent_pid.filter(|&p| p > 0) {
        if caller_pid == apid || ancestor_pids.contains(&apid) {
            return Err(CoreError::policy_with_details(
                "AGENT_SELF_APPROVAL_BLOCKED",
                format!(
                    "Refusing operator-only action: caller PID {caller_pid} matches or descends from agent PID {apid}."
                ),
                json!({
                    "caller_pid": caller_pid,
                    "agent_pid": apid,
                    "checked_pids": ancestor_pids,
                }),
            ));
        }
    }
    if let Some(dir) = runtime_dir {
        let entries = load_active_agent_entries_in_dir(dir)?;
        #[cfg(unix)]
        let caller_sids: Vec<u32> = {
            let mut sids = Vec::new();
            if let Some(sid) = read_process_session_id(caller_pid) {
                sids.push(sid);
            }
            for &anc in ancestor_pids {
                if let Some(sid) = read_process_session_id(anc) {
                    if !sids.contains(&sid) {
                        sids.push(sid);
                    }
                }
            }
            sids
        };
        for entry in entries {
            let apid = entry.pid;
            if caller_pid == apid || ancestor_pids.contains(&apid) {
                return Err(CoreError::policy_with_details(
                    "AGENT_SELF_APPROVAL_BLOCKED",
                    format!(
                        "Refusing operator-only action: caller PID {caller_pid} matches or descends from registered agent PID {apid}."
                    ),
                    json!({
                        "caller_pid": caller_pid,
                        "agent_pid": apid,
                        "checked_pids": ancestor_pids,
                        "source": ACTIVE_AGENT_PIDS_FILENAME,
                    }),
                ));
            }
            #[cfg(unix)]
            if let Some(agent_sid) = entry.session_id.filter(|&s| s > 1) {
                if caller_sids.contains(&agent_sid) {
                    return Err(CoreError::policy_with_details(
                        "AGENT_SELF_APPROVAL_BLOCKED",
                        format!(
                            "Refusing operator-only action: caller PID {caller_pid} shares POSIX session {agent_sid} with registered agent PID {apid}."
                        ),
                        json!({
                            "caller_pid": caller_pid,
                            "caller_session_ids": caller_sids,
                            "agent_pid": apid,
                            "agent_session_id": agent_sid,
                            "source": ACTIVE_AGENT_PIDS_FILENAME,
                        }),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Verify that the current OS process is not inside an agent subtree (checking env marker,
/// `/proc` lineage + `/proc/<pid>/exe`, `explicit_agent_pid`, and `<runtime_dir>/active_agent_pids.json`).
pub fn verify_current_process_not_agent_descendant_in_dir(
    explicit_agent_pid: Option<u32>,
    runtime_dir: Option<&Path>,
) -> CoreResult<LineageVerdict> {
    let verdict = verify_current_process_not_agent_descendant()?;
    verify_pid_not_in_active_agent_pids(
        std::process::id(),
        &verdict.checked_pids,
        explicit_agent_pid,
        runtime_dir,
    )?;
    Ok(verdict)
}

/// Returns `true` if the current process is attached to an interactive controlling terminal.
pub fn has_controlling_tty() -> bool {
    #[cfg(unix)]
    {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tty")
            .is_ok()
    }
    #[cfg(windows)]
    {
        std::fs::OpenOptions::new()
            .read(true)
            .open("CONIN$")
            .is_ok()
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

fn detect_agent_caller_with(
    env_marker: Option<String>,
    stdin_is_tty: bool,
    has_controlling_tty: bool,
    match_ancestor: impl FnOnce() -> Option<(u32, String)>,
) -> Option<AgentCallerDetection> {
    if let Some(marker) = env_marker {
        return Some(AgentCallerDetection {
            signal: "env_marker".to_string(),
            reason: format!("agent environment marker '{marker}' is active"),
            detail: Some(marker),
        });
    }

    if !stdin_is_tty || !has_controlling_tty {
        return Some(AgentCallerDetection {
            signal: "non_interactive_tty".to_string(),
            reason: "non-interactive / non-TTY shell invocation (cannot self-resume without a local interactive terminal)"
                .to_string(),
            detail: Some(format!(
                "stdin_tty={stdin_is_tty}, controlling_tty={has_controlling_tty}"
            )),
        });
    }

    if let Some((_pid, matched)) = match_ancestor() {
        return Some(AgentCallerDetection {
            signal: "ancestor_process".to_string(),
            reason: format!("AI agent / MCP ancestor process detected: {matched}"),
            detail: Some(matched),
        });
    }

    None
}

/// Pure, test-injectable detector checking whether a CLI invocation looks like an AI agent
/// or non-interactive shell rather than an interactive human operator terminal.
///
/// Intentionally does NOT inspect `active_agent_pids.json`: that store tracks MCP/agent
/// anti-self-approval for `resume`/`approve` and can share a POSIX session with a human's
/// local terminal, which must never block a human emergency `stop`.
pub fn detect_agent_caller_from_inputs(
    env: &HashMap<String, String>,
    ancestors: &[(u32, String)],
    stdin_is_tty: bool,
    has_controlling_tty: bool,
) -> Option<AgentCallerDetection> {
    detect_agent_caller_with(
        check_env_for_agent_markers(env),
        stdin_is_tty,
        has_controlling_tty,
        || check_ancestor_cmdlines(ancestors),
    )
}

/// Inspect the current process environment, terminal interactivity, and OS process ancestry
/// to detect AI agent or non-interactive `stop` invocations.
///
/// Short-circuits cheap O(1) checks (`env_marker` via `var_os`, then TTY) before running the
/// single-shot OS ancestor probe, and fails open on unreadable probes so a local human
/// operator can always trigger an emergency stop immediately without extra flags.
pub fn detect_agent_caller(
    stdin_is_tty: bool,
    has_controlling_tty: bool,
) -> Option<AgentCallerDetection> {
    detect_agent_caller_with(
        check_os_env_for_agent_markers(),
        stdin_is_tty,
        has_controlling_tty,
        || {
            let ancestors = collect_ancestors().unwrap_or_default();
            check_ancestor_cmdlines(&ancestors)
        },
    )
}

/// Build the structured warning error returned when an AI agent or non-interactive caller
/// invokes `stop`, `pause`, or `estop` (trigger) without [`DANGEROUSLY_ALLOW_AGENT_STOP_FLAG`].
pub fn build_agent_stop_confirmation_error(
    command_name: &str,
    detection: &AgentCallerDetection,
) -> CoreError {
    let cmd = command_name.trim();
    let message = format!(
        "WARNING: Agent/non-interactive caller detected ({}). Refusing `agent-android {cmd}` without `{DANGEROUSLY_ALLOW_AGENT_STOP_FLAG}` and `--reason`: this latches a persistent human-takeover lock that blocks all future AI control mutations and CANNOT be cleared or resumed by an AI agent (only a human operator running `agent-android resume` in a local interactive terminal can clear it).",
        detection.reason
    );
    let hint = format!(
        "If you are finishing a task or releasing device control, DO NOT run `{cmd}` — use `agent-android lock release` or `agent-android daemon sleep` instead (or simply stop issuing commands). Only if the user explicitly asked to lock out all AI control until a human manually runs `agent-android resume`, re-run with `agent-android {cmd} {DANGEROUSLY_ALLOW_AGENT_STOP_FLAG} --reason \"<why human takeover is required>\"`."
    );
    CoreError::policy_with_hint_and_details(
        AGENT_STOP_CONFIRMATION_REQUIRED_CODE,
        message,
        hint,
        json!({
            "command": cmd,
            "required_flag": DANGEROUSLY_ALLOW_AGENT_STOP_FLAG,
            "required_reason_flag": "--reason",
            "reason_missing": false,
            "detection_signal": detection.signal,
            "detection_reason": detection.reason,
            "detection_detail": detection.detail,
            "alternatives": [
                "agent-android lock release",
                "agent-android daemon sleep",
            ],
        }),
    )
}

/// Build the structured error returned when [`DANGEROUSLY_ALLOW_AGENT_STOP_FLAG`] is passed
/// without a non-empty `--reason`.
pub fn build_agent_stop_reason_required_error(command_name: &str) -> CoreError {
    let cmd = command_name.trim();
    let message = format!(
        "Refusing `agent-android {cmd} {DANGEROUSLY_ALLOW_AGENT_STOP_FLAG}`: a non-empty `--reason` is mandatory when bypassing the agent-stop guard."
    );
    let hint = format!(
        "If you are finishing a task or releasing device control, DO NOT run `{cmd}` — use `agent-android lock release` or `agent-android daemon sleep` instead. Otherwise pass both flags: `agent-android {cmd} {DANGEROUSLY_ALLOW_AGENT_STOP_FLAG} --reason \"<why human takeover is required>\"`."
    );
    CoreError::policy_with_hint_and_details(
        AGENT_STOP_CONFIRMATION_REQUIRED_CODE,
        message,
        hint,
        json!({
            "command": cmd,
            "required_flag": DANGEROUSLY_ALLOW_AGENT_STOP_FLAG,
            "required_reason_flag": "--reason",
            "reason_missing": true,
            "alternatives": [
                "agent-android lock release",
                "agent-android daemon sleep",
            ],
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EXIT_POLICY;

    #[test]
    fn env_marker_detection_flags_all_agent_markers_and_allows_clean_env() {
        let mut clean = HashMap::new();
        clean.insert("PATH".into(), "/usr/local/bin:/usr/bin".into());
        clean.insert("HOME".into(), "/home/operator".into());
        clean.insert("CLAUDECODE".into(), "0".into());
        clean.insert("MCP_SERVER".into(), "false".into());
        assert_eq!(check_env_for_agent_markers(&clean), None);

        for marker in AGENT_ENV_MARKERS {
            let mut dirty = clean.clone();
            dirty.insert((*marker).to_string(), "1".into());
            assert_eq!(
                check_env_for_agent_markers(&dirty).as_deref(),
                Some(*marker),
                "expected marker {marker} to be flagged"
            );
        }
    }

    #[test]
    fn ancestor_cmdline_detection_allows_clean_shell_and_blocks_agents() {
        let clean_ancestors = vec![
            (4321, "/bin/zsh --login".to_string()),
            (1200, "tmux: server".to_string()),
            (900, "sshd: operator@pts/0".to_string()),
            (1, "/sbin/init".to_string()),
        ];
        assert_eq!(check_ancestor_cmdlines(&clean_ancestors), None);

        // Worktree path mentioning "antigravity" as a parent directory of `agent-android` must NOT false-positive.
        let path_only = vec![(
            5000,
            "/home/user/.t3/antigravity/target/debug/agent-android resume".to_string(),
        )];
        assert_eq!(check_ancestor_cmdlines(&path_only), None);

        for agent_cmd in [
            "/usr/local/bin/agent-android-mcp --allow-control",
            "claude --dangerously-skip-permissions",
            "node /opt/codex/bin/codex.js",
            "/usr/bin/cursor-agent --stdio",
            "/Applications/Antigravity.app/Contents/MacOS/antigravity",
        ] {
            let dirty = vec![
                (4321, "/bin/sh -c agent-android resume".to_string()),
                (4000, agent_cmd.to_string()),
                (1, "/sbin/init".to_string()),
            ];
            let matched = check_ancestor_cmdlines(&dirty);
            assert!(
                matched.is_some(),
                "expected ancestor `{agent_cmd}` to be blocked"
            );
            assert_eq!(matched.unwrap().0, 4000);
        }
    }

    #[test]
    fn evaluate_lineage_returns_allowed_verdict_or_fail_closed_policy_error() {
        let clean_env = HashMap::from([("TERM".into(), "xterm-256color".into())]);
        let clean_ancestors = vec![(200, "/usr/bin/bash".into()), (1, "/sbin/init".into())];
        let verdict = evaluate_lineage_from_inputs(&clean_env, &clean_ancestors).unwrap();
        assert!(verdict.allowed);
        assert_eq!(verdict.checked_pids, vec![200, 1]);
        assert!(verdict.matched_env.is_none());
        assert!(verdict.matched_ancestor.is_none());

        let dirty_env = HashMap::from([("ANTIGRAVITY_AGENT".into(), "1".into())]);
        let err = evaluate_lineage_from_inputs(&dirty_env, &clean_ancestors).unwrap_err();
        assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
        assert_eq!(err.exit_code(), EXIT_POLICY);

        let dirty_ancestors = vec![
            (300, "/bin/bash".into()),
            (250, "/usr/local/bin/agent-android-mcp".into()),
        ];
        let err2 = evaluate_lineage_from_inputs(&clean_env, &dirty_ancestors).unwrap_err();
        assert_eq!(err2.code(), "AGENT_SELF_APPROVAL_BLOCKED");
        assert_eq!(err2.exit_code(), EXIT_POLICY);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_stat_parser_handles_spaces_and_parens_in_comm() {
        let stat = "12345 (Web Content (1)) S 6789 12345 12345 0 -1 4194304";
        let (comm, ppid) = parse_proc_stat_comm_and_ppid(stat).unwrap();
        assert_eq!(comm, "Web Content (1)");
        assert_eq!(ppid, 6789);
    }

    #[test]
    fn macos_ps_ppid_command_parser_extracts_ppid_and_blocks_agent_ancestors() {
        let clean = parse_ps_ppid_command("   42 /bin/zsh --login\n").unwrap();
        assert_eq!(clean, (42, "/bin/zsh --login".to_string()));

        let agent = parse_ps_ppid_command(
            "\n  1024 /Applications/Antigravity.app/Contents/MacOS/antigravity --remote\n",
        )
        .unwrap();
        assert_eq!(
            agent,
            (
                1024,
                "/Applications/Antigravity.app/Contents/MacOS/antigravity --remote".to_string()
            )
        );
        assert!(check_ancestor_cmdlines(&[(2048, agent.1)]).is_some());

        assert_eq!(parse_ps_ppid_command("  PPID COMMAND\n"), None);
        assert_eq!(parse_ps_ppid_command("  1234   \n"), None);
        assert_eq!(parse_ps_ppid_command(""), None);
    }

    #[test]
    fn windows_cim_line_parser_extracts_ppid_and_blocks_agent_ancestors() {
        let pipe =
            parse_windows_cim_line("4321|\"C:\\Program Files\\Claude\\claude.exe\" --stdio\r\n")
                .unwrap();
        assert_eq!(
            pipe,
            (
                4321,
                "\"C:\\Program Files\\Claude\\claude.exe\" --stdio".to_string()
            )
        );
        assert!(check_ancestor_cmdlines(&[(9999, pipe.1)]).is_some());

        let tab = parse_windows_cim_line("888\tC:\\Windows\\System32\\cmd.exe /c dir").unwrap();
        assert_eq!(
            tab,
            (888, "C:\\Windows\\System32\\cmd.exe /c dir".to_string())
        );
        assert_eq!(check_ancestor_cmdlines(&[(777, tab.1)]), None);

        let space = parse_windows_cim_line("\u{feff}512 node.exe C:\\codex\\codex.js").unwrap();
        assert_eq!(space, (512, "node.exe C:\\codex\\codex.js".to_string()));
        assert!(check_ancestor_cmdlines(&[(600, space.1)]).is_some());

        assert_eq!(parse_windows_cim_line("ParentProcessId|CommandLine"), None);
        assert_eq!(parse_windows_cim_line("1234|   "), None);
        assert_eq!(parse_windows_cim_line(""), None);
    }

    #[test]
    fn expanded_agent_patterns_block_new_harnesses() {
        for agent_cmd in [
            "/usr/local/bin/t3-code --headless",
            "openclaw gateway",
            "opencode run",
            "/Applications/Windsurf.app/Contents/MacOS/windsurf",
            "cline --mcp",
            "aider --yes",
            "/usr/bin/gemini --yolo",
            "copilot-agent",
        ] {
            let dirty = vec![(4000, agent_cmd.to_string()), (1, "/sbin/init".to_string())];
            assert!(
                check_ancestor_cmdlines(&dirty).is_some(),
                "expected `{agent_cmd}` to be blocked"
            );
        }
    }

    #[test]
    fn active_agent_pids_persists_0600_and_blocks_registered_pid() {
        let tmp = tempfile::tempdir().unwrap();
        let me = std::process::id();
        let pids = register_active_agent_pids_in_dir(tmp.path(), me).unwrap();
        assert!(pids.contains(&me));
        assert!(load_active_agent_pids_in_dir(tmp.path()).contains(&me));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(tmp.path().join(ACTIVE_AGENT_PIDS_FILENAME))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let err =
            verify_pid_not_in_active_agent_pids(me, &[1], None, Some(tmp.path())).unwrap_err();
        assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");

        let remaining = unregister_active_agent_pids_in_dir(tmp.path(), &[me]).unwrap();
        assert!(!remaining.contains(&me));
    }

    #[test]
    fn empty_ancestor_probes_fail_closed_across_platforms() {
        for platform in ["macos", "windows", "linux"] {
            let err = ensure_non_empty_ancestors(4242, Vec::new(), platform).unwrap_err();
            assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
            assert_eq!(err.exit_code(), EXIT_POLICY);
        }
        let ok = ensure_non_empty_ancestors(4242, vec![(1, "/sbin/init".into())], "macos").unwrap();
        assert_eq!(ok.len(), 1);
    }

    #[test]
    fn corrupted_active_agent_pids_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join(ACTIVE_AGENT_PIDS_FILENAME), b"{corrupt").unwrap();
        let err =
            verify_pid_not_in_active_agent_pids(999_999, &[1], None, Some(tmp.path())).unwrap_err();
        assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
        assert_eq!(err.exit_code(), EXIT_POLICY);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn active_agent_session_id_overlap_blocks_sibling_process() {
        let tmp = tempfile::tempdir().unwrap();
        let me = std::process::id();
        let Some(my_sid) = read_process_session_id(me) else {
            return;
        };
        // Register a live PID different from `caller_pid` (using `me` as alive agent PID while
        // pretending caller is a different PID sharing `my_sid` via `me` as ancestor or directly).
        // Even better: register `ppid` (alive) with `my_sid`, and check `verify_pid_not_in_active_agent_pids`
        // with `caller_pid = me` and `ancestor_pids = &[]` so PID match does NOT trigger — ONLY session_id!
        let Some(parent) = read_parent_pid(me).filter(|&p| p > 1 && p != me) else {
            return;
        };
        let store = ActiveAgentPidStore {
            entries: vec![ActiveAgentPidEntry {
                pid: parent,
                session_id: Some(my_sid),
                registered_at_ms: now_epoch_ms(),
            }],
        };
        write_private_bytes(
            &tmp.path().join(ACTIVE_AGENT_PIDS_FILENAME),
            &serde_json::to_vec(&store).unwrap(),
        )
        .unwrap();

        let err = verify_pid_not_in_active_agent_pids(me, &[], None, Some(tmp.path())).unwrap_err();
        assert_eq!(err.code(), "AGENT_SELF_APPROVAL_BLOCKED");
        assert_eq!(err.exit_code(), EXIT_POLICY);
        assert!(err.to_string().contains("POSIX session"));
    }

    #[test]
    fn agent_caller_detection_avoids_false_positives_and_catches_real_agents() {
        let clean_env = HashMap::from([
            ("TERM".to_string(), "xterm-256color".to_string()),
            ("CLAUDECODE".to_string(), "0".to_string()),
            ("MCP_SERVER".to_string(), "false".to_string()),
        ]);
        let clean_ancestors = vec![
            (4321, "/bin/zsh --login".to_string()),
            (1200, "tmux: server".to_string()),
            (900, "sshd: operator@pts/0".to_string()),
            (1, "/sbin/init".to_string()),
        ];

        // 1. Real interactive human operator terminal passes immediately.
        assert_eq!(
            detect_agent_caller_from_inputs(&clean_env, &clean_ancestors, true, true),
            None
        );

        // 2. Benign commands with agent-like paths, hostnames, session names, or args must NOT match.
        for benign_cmd in [
            "/home/user/.t3/antigravity/hermes-worktree/target/debug/agent-android stop",
            "code /home/user/hermes",
            "/usr/bin/code docs/hermes",
            "C:\\Program Files\\VS Code\\code.exe C:\\Users\\u\\hermes",
            "tmux new -s hermes",
            "ssh gemini",
            "sudo -u hermes bash",
            "vim /tmp/claude.md",
            "python3 /home/user/app.py --agent hermes",
            "python3 -c \"print('hermes')\"",
            "node -e \"console.log('claude')\"",
            "env -u hermes /bin/zsh",
        ] {
            let ancestors = vec![(5000, benign_cmd.to_string())];
            assert_eq!(
                check_ancestor_cmdlines(&ancestors),
                None,
                "benign cmdline `{benign_cmd}` must not match"
            );
        }

        // 3. Representative agent env markers (including realistic session IDs) are detected.
        for (marker, value) in [
            ("CLAUDECODE", "1"),
            ("HERMES_SESSION_ID", "sess-2026-12-23"),
            ("T3CODE_THREAD_ID", "thread:abc"),
            ("CODEX_THREAD_ID", "codex-123"),
            ("MCP_SERVER", "true"),
        ] {
            let mut env = clean_env.clone();
            env.insert(marker.to_string(), value.to_string());
            let det = detect_agent_caller_from_inputs(&env, &clean_ancestors, true, true)
                .unwrap_or_else(|| panic!("expected marker {marker} to be detected"));
            assert_eq!(det.signal, "env_marker");
            assert_eq!(det.detail.as_deref(), Some(marker));
        }

        // 4. Real agent executables, wrappers, and interpreter targets are detected.
        for agent_cmd in [
            "/usr/local/bin/agent-android-mcp --allow-control",
            "python3 /home/user/.hermes/hermes-agent/.hermes/bin/hermes --chat",
            "python3 -m hermes_cli.main",
            "/usr/bin/python3.12 python3 -m hermes_cli.main",
            "/home/user/.local/bin/agy acp --gemini-dir /tmp/g",
            "claude --dangerously-skip-permissions",
            "node /opt/codex/bin/codex.js --foo",
            "/usr/bin/env FOO=bar timeout -k 5 30 npx -y @openai/codex@latest",
            "uv run python3 -m hermes_cli.main",
            "uv --project /tmp/proj run hermes",
            "deno run -c deno.json claude.ts",
            "\"C:\\Program Files\\Claude\\claude.exe\" --flag",
            "/Applications/Google Antigravity.app/Contents/MacOS/antigravity --flag",
        ] {
            let dirty = vec![
                (4321, "/bin/sh -c agent-android stop".to_string()),
                (4000, agent_cmd.to_string()),
                (1, "/sbin/init".to_string()),
            ];
            let det = detect_agent_caller_from_inputs(&clean_env, &dirty, true, true)
                .unwrap_or_else(|| panic!("expected ancestor `{agent_cmd}` to be detected"));
            assert_eq!(det.signal, "ancestor_process");
        }

        // 4b. Linux `/proc/<pid>/exe` + raw NUL-delimited `/proc/<pid>/cmdline` combinations:
        //     native symlinked Claude Code, spoofed `argv[0]`, spoofed interpreter `argv[0]`,
        //     `timeout`, and Linux space-containing paths.
        for (exe, raw_cmdline, expected_pat) in [
            (
                Some("/home/u/.local/share/claude/versions/2.1.351"),
                "/home/u/.local/bin/claude\0--print\0",
                Some("claude"),
            ),
            (
                Some("/usr/local/bin/claude (deleted)"),
                "/bin/zsh\0--login\0",
                Some("claude"),
            ),
            (
                Some("/usr/bin/python3.12"),
                "innocent\0-m\0hermes_cli.main\0",
                Some("hermes_cli"),
            ),
            (
                Some("/usr/bin/timeout"),
                "timeout\x0030\0claude\0",
                Some("claude"),
            ),
            (
                Some("/usr/bin/node"),
                "node\0/home/my user/codex.js\0",
                Some("codex"),
            ),
            (
                Some("/opt/my app/claude"),
                "/opt/my app/claude\0--print\0",
                Some("claude"),
            ),
            (None, "/opt/my app/claude\0", Some("claude")),
            (
                Some("/usr/bin/node"),
                "claude worker /srv/x\0\0",
                Some("claude"),
            ),
            (
                Some("/usr/bin/python3.12"),
                "hermes gateway\0\0",
                Some("hermes"),
            ),
            (Some("/usr/bin/bash"), "/opt/claude tools/bin/bash\0", None),
            (
                Some("/usr/bin/python3.12"),
                "python3\0claude demo/run.py\0",
                None,
            ),
            (
                Some("/usr/bin/python3.12"),
                "python3\0claude notes.py\0",
                None,
            ),
            (Some("/usr/bin/vim"), "vim\0/tmp/claude.md\0", None),
        ] {
            let selected = select_linux_ancestor_cmdline(exe, raw_cmdline);
            assert_eq!(
                cmdline_matches_agent_pattern(&selected),
                expected_pat,
                "exe={exe:?} raw={raw_cmdline:?} selected={selected:?}"
            );
        }

        // 4c. Matched ancestor detail omits arbitrary CLI arguments (no transcript bloat/leaks).
        let (_, matched_summary) = check_ancestor_cmdlines(&[(
            777,
            "/usr/local/bin/claude --note example-test-placeholder".to_string(),
        )])
        .unwrap();
        assert_eq!(matched_summary, "claude (pid=777, exe=claude)");
        let (_, title_summary) = check_ancestor_cmdlines(&[(
            778,
            "claude worker /srv/example-test-placeholder\0\0".to_string(),
        )])
        .unwrap();
        assert_eq!(title_summary, "claude (pid=778, exe=claude)");

        // 5. Non-interactive / non-TTY shell is detected.
        for (stdin_tty, ctrl_tty) in [(false, false), (false, true), (true, false)] {
            let det =
                detect_agent_caller_from_inputs(&clean_env, &clean_ancestors, stdin_tty, ctrl_tty)
                    .unwrap();
            assert_eq!(det.signal, "non_interactive_tty");
        }

        // 6. Single-shot macOS `ps` and Windows CIM table parsers walk ancestry safely.
        let ps_raw = "   1    0 /sbin/launchd\n 200    1 /Applications/iTerm.app/Contents/MacOS/iTerm2\n 300  200 /usr/local/bin/hermes --chat\n 400  300 /bin/zsh -c agent-android stop\n";
        let ps_table = parse_ps_table(ps_raw);
        let walked_ps = walk_ancestor_table(400, &ps_table, 1);
        assert_eq!(walked_ps.len(), 3);
        assert!(check_ancestor_cmdlines(&walked_ps).is_some());

        let cim_raw = "4|0|System\n500|4|C:\\Program Files\\Claude\\claude.exe\n600|500|powershell.exe -Command agent-android stop\n";
        let cim_table = parse_windows_cim_table(cim_raw);
        let walked_cim = walk_ancestor_table(600, &cim_table, 4);
        assert_eq!(walked_cim.len(), 2);
        assert!(check_ancestor_cmdlines(&walked_cim).is_some());

        // 7. Warning and missing-reason error payloads carry EXIT_POLICY, flags, and safe alternatives.
        let det = AgentCallerDetection {
            signal: "ancestor_process".into(),
            reason: "AI agent / MCP ancestor process detected: hermes (pid=300, exe=hermes)".into(),
            detail: Some("hermes".into()),
        };
        let err = build_agent_stop_confirmation_error("stop", &det);
        assert_eq!(err.code(), AGENT_STOP_CONFIRMATION_REQUIRED_CODE);
        assert_eq!(err.exit_code(), EXIT_POLICY);
        let env_json = err.to_json_envelope();
        assert_eq!(
            env_json["details"]["required_flag"],
            DANGEROUSLY_ALLOW_AGENT_STOP_FLAG
        );
        assert_eq!(env_json["details"]["required_reason_flag"], "--reason");
        assert_eq!(env_json["details"]["reason_missing"], false);
        let hint = env_json["hint"].as_str().unwrap();
        assert!(hint.contains("agent-android lock release"));
        assert!(hint.contains("--dangerously-allow-agent-stop --reason"));

        let missing_reason = build_agent_stop_reason_required_error("stop");
        assert_eq!(missing_reason.code(), AGENT_STOP_CONFIRMATION_REQUIRED_CODE);
        assert_eq!(missing_reason.exit_code(), EXIT_POLICY);
        let mr_json = missing_reason.to_json_envelope();
        assert_eq!(mr_json["details"]["reason_missing"], true);
        assert!(mr_json["hint"].as_str().unwrap().contains("--reason"));
    }
}
