//! Private `0700`/`0600` runtime directory resolution and MCP path confinement.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use crate::error::{CoreError, CoreResult};

pub const RUNTIME_DIR_ENV: &str = "AGENT_ANDROID_RUNTIME_DIR";
pub const RUNTIME_ARTIFACT_MAX_FILES_ENV: &str = "AGENT_ANDROID_RUNTIME_MAX_FILES";
pub const RUNTIME_ARTIFACT_MAX_BYTES_ENV: &str = "AGENT_ANDROID_RUNTIME_MAX_BYTES";
pub const DEFAULT_RUNTIME_ARTIFACT_MAX_FILES: usize = 100;
pub const DEFAULT_RUNTIME_ARTIFACT_MAX_BYTES: u64 = 100 * 1024 * 1024;
pub const MANAGED_ARTIFACT_SUBDIRS: &[&str] = &["observations", "audio", "pulled", "exports"];

/// Summary of ring-buffer eviction on a managed ephemeral runtime artifact directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub removed_files: usize,
    pub removed_bytes: u64,
    pub remaining_files: usize,
    pub remaining_bytes: u64,
}

fn registered_runtime_dirs() -> &'static Mutex<HashSet<PathBuf>> {
    static DIRS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    DIRS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Register an active `agent-android` runtime directory so `write_private_bytes` can
/// distinguish managed private subtrees (enforcing `0700` + ring-buffer eviction) from
/// external user directories (`/tmp`, `~/Desktop`, etc.) whose permissions must never be mutated.
pub fn register_runtime_dir(dir: &Path) {
    if dir.as_os_str().is_empty() {
        return;
    }
    let mut guard = registered_runtime_dirs()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.insert(dir.to_path_buf());
    if let Ok(canon) = std::fs::canonicalize(dir) {
        guard.insert(canon);
    }
}

fn path_starts_with_root(candidate: &Path, root: &Path) -> bool {
    if candidate.starts_with(root) {
        return true;
    }
    if let (Ok(c_cand), Ok(c_root)) = (
        std::fs::canonicalize(candidate),
        std::fs::canonicalize(root),
    ) {
        return c_cand.starts_with(&c_root);
    }
    false
}

fn matching_runtime_dir(parent: &Path, explicit_runtime: Option<&Path>) -> Option<PathBuf> {
    if let Some(rt) = explicit_runtime {
        if path_starts_with_root(parent, rt) {
            return Some(rt.to_path_buf());
        }
    }
    let default_rt = resolve_runtime_dir(None);
    if path_starts_with_root(parent, &default_rt) {
        return Some(default_rt);
    }
    let guard = registered_runtime_dirs()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for rt in guard.iter() {
        if path_starts_with_root(parent, rt) {
            return Some(rt.clone());
        }
    }
    None
}

fn is_managed_artifact_dir(parent: &Path, matched_runtime: &Path) -> bool {
    let Some(name) = parent.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if !MANAGED_ARTIFACT_SUBDIRS.contains(&name) {
        return false;
    }
    if parent == matched_runtime.join(name) {
        return true;
    }
    if let (Ok(c_parent), Ok(c_expected)) = (
        std::fs::canonicalize(parent),
        std::fs::canonicalize(matched_runtime.join(name)),
    ) {
        return c_parent == c_expected;
    }
    false
}

/// Resolve the configured `(max_files, max_bytes)` ring-buffer caps for ephemeral runtime artifacts.
pub fn runtime_artifact_limits() -> (usize, u64) {
    let max_files = std::env::var(RUNTIME_ARTIFACT_MAX_FILES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_RUNTIME_ARTIFACT_MAX_FILES);
    let max_bytes = std::env::var(RUNTIME_ARTIFACT_MAX_BYTES_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n >= 1024)
        .unwrap_or(DEFAULT_RUNTIME_ARTIFACT_MAX_BYTES);
    (max_files, max_bytes)
}

/// Evict oldest regular non-hidden files in `dir` until at most `max_files` files and
/// `max_bytes` total bytes remain, never deleting `preserve_path`.
pub fn evict_runtime_artifact_dir(
    dir: &Path,
    max_files: usize,
    max_bytes: u64,
    preserve_path: Option<&Path>,
) -> CoreResult<EvictionReport> {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(EvictionReport::default());
        }
        Err(err) => return Err(err.into()),
    };

    let preserve_name = preserve_path
        .and_then(|p| p.file_name())
        .map(|s| s.to_os_string());
    let mut files: Vec<(SystemTime, String, PathBuf, u64, bool)> = Vec::new();
    let mut total_bytes = 0u64;

    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy().to_string();
        if name_str.starts_with('.') {
            continue;
        }
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let size = meta.len();
        let is_preserved = preserve_name.as_ref().is_some_and(|p| p == &name);
        total_bytes = total_bytes.saturating_add(size);
        files.push((mtime, name_str, path, size, is_preserved));
    }

    let mut remaining_files = files.len();
    let mut remaining_bytes = total_bytes;
    let mut removed_files = 0usize;
    let mut removed_bytes = 0u64;

    if remaining_files <= max_files && remaining_bytes <= max_bytes {
        return Ok(EvictionReport {
            removed_files,
            removed_bytes,
            remaining_files,
            remaining_bytes,
        });
    }

    // Oldest first; deterministic tie-breaker by filename.
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for (_, _, path, size, is_preserved) in files {
        if remaining_files <= max_files && remaining_bytes <= max_bytes {
            break;
        }
        if is_preserved {
            continue;
        }
        match std::fs::remove_file(&path) {
            Ok(()) => {
                removed_files += 1;
                removed_bytes = removed_bytes.saturating_add(size);
                remaining_files = remaining_files.saturating_sub(1);
                remaining_bytes = remaining_bytes.saturating_sub(size);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                remaining_files = remaining_files.saturating_sub(1);
                remaining_bytes = remaining_bytes.saturating_sub(size);
            }
            Err(_) => {}
        }
    }

    Ok(EvictionReport {
        removed_files,
        removed_bytes,
        remaining_files,
        remaining_bytes,
    })
}

/// Resolve the private `0700` runtime directory (`AGENT_ANDROID_RUNTIME_DIR`,
/// `$XDG_RUNTIME_DIR/agent-android`, or `~/.cache/agent-android`).
pub fn resolve_runtime_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(custom) = std::env::var(RUNTIME_DIR_ENV) {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom.trim());
        }
    }
    #[cfg(unix)]
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() && Path::new(trimmed).is_dir() {
            return PathBuf::from(trimmed).join("agent-android");
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-android")
}

/// Ensure `dir` exists as a non-symlink `0700` directory.
pub fn ensure_private_dir(dir: &Path) -> CoreResult<PathBuf> {
    if let Ok(meta) = std::fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            return Err(CoreError::coded(
                "UNSAFE_RUNTIME_DIR",
                format!("Refusing symlink runtime directory: {}", dir.display()),
            ));
        }
    }
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(dir.to_path_buf())
}

/// Atomically write bytes to a `0600` file (rejecting symlinks, fsyncing before rename).
///
/// Only enforces `0700` on `path.parent()` when `parent` is inside an `agent-android` runtime
/// directory; for external paths (`/tmp`, `~/Desktop`, etc.) only `create_dir_all(parent)` is
/// called so parent directory permissions are preserved and `/tmp` writes never fail with `EPERM`.
pub fn write_private_bytes(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    write_private_bytes_with_runtime(path, bytes, None)
}

/// Atomically write bytes to a `0600` file with an explicit runtime directory boundary.
pub fn write_private_bytes_with_runtime(
    path: &Path,
    bytes: &[u8],
    runtime_dir: Option<&Path>,
) -> CoreResult<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let matched_rt = if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if let Some(rt) = matching_runtime_dir(parent, runtime_dir) {
            ensure_private_dir(parent)?;
            Some(rt)
        } else {
            std::fs::create_dir_all(parent)?;
            None
        }
    } else {
        None
    };
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(CoreError::coded(
                "UNSAFE_OUTPUT_PATH",
                format!("Refusing to overwrite symlink: {}", path.display()),
            ));
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("private");
    let tmp = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));
    let write_res: CoreResult<()> = (|| {
        let mut f = {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            opts.open(&tmp)?
        };
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp, path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    #[cfg(unix)]
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if let Ok(dir_file) = std::fs::File::open(parent) {
            let _ = dir_file.sync_all();
        }
    }
    if let (Some(parent), Some(rt)) = (path.parent(), matched_rt.as_deref())
        && is_managed_artifact_dir(parent, rt)
    {
        let (max_files, max_bytes) = runtime_artifact_limits();
        let _ = evict_runtime_artifact_dir(parent, max_files, max_bytes, Some(path));
    }
    Ok(())
}

/// Read bytes from a private file, refusing symlinks.
pub fn read_private_bytes(path: &Path) -> CoreResult<Option<Vec<u8>>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(CoreError::coded(
                    "UNSAFE_OUTPUT_PATH",
                    format!("Refusing to read symlink: {}", path.display()),
                ));
            }
            Ok(Some(std::fs::read(path)?))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

/// Reserved control-plane state filenames inside the private runtime directory that MCP tools
/// (`pull`, `diagnose`, `observe`, `push`, etc.) must NEVER read or overwrite.
const CONTROL_PLANE_DENYLIST_NAMES: &[&str] = &[
    "pause.json",
    "estop.json",
    "quarantine.json",
    "approvals.json",
    "approvals.json.lock",
    ".approvals.gate",
    "active_agent_pids.json",
    "control_lock.json",
    "lease.json",
    "control_epoch.seq",
    "session_epochs.json",
    "mcp_http.token",
    "mcp_oauth_consent.token",
    "audit.jsonl",
    "audit.jsonl.1",
    "taint.json",
    "state_journal.json",
    "request_ids.json",
    "steering.jsonl",
    "steering.lock",
    "takeover.seq",
    "takeover.lock",
    "daemon.sock",
    "wifi_devices.json",
    "secret_bindings.toml",
];

fn is_control_plane_path(canonical_path: &Path, canon_base: &Path) -> bool {
    let Some(name) = canonical_path.file_name().and_then(|s| s.to_str()) else {
        return true;
    };
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty()
        || CONTROL_PLANE_DENYLIST_NAMES.contains(&lower.as_str())
        || lower.starts_with('.')
        || lower.ends_with(".tmp")
        || lower.contains(".tmp.")
        || lower.ends_with(".lock")
        || lower.ends_with(".gate")
        || lower.ends_with(".sock")
        || lower.ends_with(".token")
        || lower.ends_with(".seq")
        || lower.ends_with(".quarantine.json")
    {
        return true;
    }
    if let Ok(rel) = canonical_path.strip_prefix(canon_base) {
        for comp in rel.components() {
            if let Component::Normal(seg) = comp {
                let seg_l = seg.to_string_lossy().to_ascii_lowercase();
                if matches!(
                    seg_l.as_str(),
                    "quarantine" | "control_lock" | "device-control" | "mock-control"
                ) {
                    return true;
                }
            }
        }
    }
    false
}

/// Confine an MCP-supplied output path strictly inside `allowed_dir` with required suffix,
/// rejecting `..` traversal, absolute escapes, symlinks, and control-plane state filenames.
pub fn validate_mcp_output_path(
    raw: &str,
    allowed_dir: &Path,
    required_suffix: &str,
) -> CoreResult<PathBuf> {
    let cleaned = raw.trim();
    if cleaned.is_empty() || cleaned.contains('\0') {
        return Err(CoreError::policy(
            "UNSAFE_OUTPUT_PATH",
            "Output path cannot be empty.",
        ));
    }
    let base = ensure_private_dir(allowed_dir)?;
    let canon_base = std::fs::canonicalize(&base).unwrap_or(base);
    let candidate_rel = Path::new(cleaned);
    for comp in candidate_rel.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(CoreError::policy(
                "UNSAFE_OUTPUT_PATH",
                format!("Path traversal '..' is not permitted in MCP output_path: {raw:?}"),
            ));
        }
    }
    let joined = if candidate_rel.is_absolute() {
        candidate_rel.to_path_buf()
    } else {
        canon_base.join(candidate_rel)
    };
    let name = joined.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.is_empty() {
        return Err(CoreError::policy(
            "UNSAFE_OUTPUT_PATH",
            format!("Invalid MCP output filename: {raw:?}"),
        ));
    }
    if !name
        .to_ascii_lowercase()
        .ends_with(&required_suffix.to_ascii_lowercase())
    {
        return Err(CoreError::policy(
            "UNSAFE_OUTPUT_PATH",
            format!("MCP output path must end with '{required_suffix}': {raw:?}"),
        ));
    }
    let parent = joined.parent().ok_or_else(|| {
        CoreError::policy(
            "UNSAFE_OUTPUT_PATH",
            format!("Invalid output path: {raw:?}"),
        )
    })?;
    let canonical_joined = if parent.exists() {
        let canon_parent = std::fs::canonicalize(parent)?;
        if !canon_parent.starts_with(&canon_base) {
            return Err(CoreError::policy(
                "UNSAFE_OUTPUT_PATH",
                format!(
                    "MCP output path escapes private runtime dir {}: {raw:?}",
                    canon_base.display()
                ),
            ));
        }
        canon_parent.join(name)
    } else {
        // Walk up to the deepest existing ancestor, canonicalize it, and rejoin remaining segments.
        let mut existing = parent;
        let mut tail_parts: Vec<std::ffi::OsString> = Vec::new();
        while !existing.exists() {
            if let Some(part) = existing.file_name() {
                tail_parts.push(part.to_os_string());
            }
            let Some(next) = existing.parent() else {
                break;
            };
            existing = next;
        }
        let canon_ancestor = std::fs::canonicalize(existing).map_err(|_| {
            CoreError::policy(
                "UNSAFE_OUTPUT_PATH",
                format!(
                    "MCP output path escapes private runtime dir {}: {raw:?}",
                    canon_base.display()
                ),
            )
        })?;
        if !canon_ancestor.starts_with(&canon_base) {
            return Err(CoreError::policy(
                "UNSAFE_OUTPUT_PATH",
                format!(
                    "MCP output path escapes private runtime dir {}: {raw:?}",
                    canon_base.display()
                ),
            ));
        }
        let mut rebuilt = canon_ancestor;
        for part in tail_parts.into_iter().rev() {
            rebuilt.push(part);
        }
        rebuilt.push(name);
        rebuilt
    };
    if canonical_joined == canon_base {
        return Err(CoreError::policy(
            "UNSAFE_OUTPUT_PATH",
            format!("MCP output path cannot target runtime directory root: {raw:?}"),
        ));
    }
    if is_control_plane_path(&canonical_joined, &canon_base) {
        return Err(CoreError::policy(
            "UNSAFE_OUTPUT_PATH",
            format!("Refusing MCP access to reserved control-plane path: {raw:?}"),
        ));
    }
    if let Ok(meta) = std::fs::symlink_metadata(&canonical_joined) {
        if meta.file_type().is_symlink() {
            return Err(CoreError::policy(
                "UNSAFE_OUTPUT_PATH",
                format!("Refusing symlink output path: {raw:?}"),
            ));
        }
    }
    Ok(canonical_joined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EXIT_POLICY;

    #[test]
    fn mcp_output_path_confines_to_runtime_dir_and_blocks_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        let ok = validate_mcp_output_path("shot.png", tmp.path(), ".png").unwrap();
        assert!(ok.ends_with("shot.png"));
        assert!(validate_mcp_output_path("../escape.png", tmp.path(), ".png").is_err());
        assert!(validate_mcp_output_path("/etc/passwd.png", tmp.path(), ".png").is_err());
        assert!(validate_mcp_output_path("shot.jpg", tmp.path(), ".png").is_err());
    }

    #[test]
    fn mcp_output_path_denylists_all_control_plane_files_case_insensitively() {
        let tmp = tempfile::tempdir().unwrap();
        let forbidden = [
            "pause.json",
            "PAUSE.JSON",
            "estop.json",
            "quarantine.json",
            "approvals.json",
            "approvals.json.lock",
            ".approvals.gate",
            "active_agent_pids.json",
            "control_lock.json",
            "lease.json",
            "control_epoch.seq",
            "session_epochs.json",
            "mcp_http.token",
            "mcp_oauth_consent.token",
            "audit.jsonl",
            "audit.jsonl.1",
            "taint.json",
            "state_journal.json",
            "request_ids.json",
            "steering.jsonl",
            "steering.lock",
            "takeover.seq",
            "takeover.lock",
            "daemon.sock",
            "secret_bindings.toml",
            "devices/dev1/device-control/lease.json",
            "foo.tmp",
            "foo.TMP",
            ".hidden.json",
            "quarantine/abc123.quarantine.json",
            "sub/Pause.Json",
            "sub/anything.quarantine.json",
        ];
        for name in forbidden {
            let err = validate_mcp_output_path(name, tmp.path(), "").unwrap_err();
            assert_eq!(err.code(), "UNSAFE_OUTPUT_PATH", "expected deny for {name}");
            assert_eq!(
                err.exit_code(),
                EXIT_POLICY,
                "expected EXIT_POLICY for {name}"
            );
        }

        // Regular non-control-plane outputs remain allowed.
        let pulled = validate_mcp_output_path("pulled/report.json", tmp.path(), "").unwrap();
        assert!(pulled.ends_with("report.json"));
        let diag = validate_mcp_output_path("exports/diag_123.json", tmp.path(), ".json").unwrap();
        assert!(diag.ends_with("diag_123.json"));
    }

    #[test]
    fn write_private_bytes_preserves_external_parent_dir_permissions() {
        let tmp = tempfile::tempdir().unwrap();
        let ext_dir = tmp.path().join("external_shared");
        std::fs::create_dir_all(&ext_dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&ext_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let target = ext_dir.join("shot.png");
        write_private_bytes(&target, b"fake-png-bytes").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"fake-png-bytes");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let parent_mode = std::fs::metadata(&ext_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                parent_mode, 0o755,
                "external parent directory permissions must not be mutated to 0700"
            );
            let file_mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600, "written file must still be 0600");
        }

        // Writing directly under /tmp must succeed without EPERM on parent directory.
        #[cfg(unix)]
        if Path::new("/tmp").is_dir() {
            let tmp_file = PathBuf::from(format!(
                "/tmp/agent-android-ext-test-{}-{}.png",
                std::process::id(),
                uuid::Uuid::new_v4().simple()
            ));
            let res = write_private_bytes(&tmp_file, b"tmp-ok");
            let _ = std::fs::remove_file(&tmp_file);
            res.expect("writing directly to /tmp must not fail with EPERM");
        }
    }

    #[test]
    fn write_private_bytes_inside_runtime_dir_enforces_0700_and_evicts_ring_buffer() {
        let tmp = tempfile::tempdir().unwrap();
        let rt_dir = tmp.path().join("rt");
        let obs_dir = rt_dir.join("observations");
        std::fs::create_dir_all(&obs_dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&obs_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let target = obs_dir.join("obs_001.png");
        write_private_bytes_with_runtime(&target, b"png-data", Some(&rt_dir)).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&obs_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "runtime subdir must be tightened to 0700");
            let file_mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
        }

        // Direct ring-buffer eviction test: file-count and byte caps preserve newest/specified file.
        for i in 1..=6u32 {
            let p = obs_dir.join(format!("obs_{i:03}.png"));
            std::fs::write(&p, vec![b'x'; 200]).unwrap();
        }
        let newest = obs_dir.join("obs_006.png");
        let rep = evict_runtime_artifact_dir(&obs_dir, 3, 10_000, Some(&newest)).unwrap();
        assert_eq!(rep.removed_files, 3);
        assert_eq!(rep.remaining_files, 3);
        assert!(newest.is_file(), "newest preserved file must survive");

        // Now enforce tight byte cap (250 bytes -> only 1 of 200-byte files fits).
        let rep2 = evict_runtime_artifact_dir(&obs_dir, 10, 250, Some(&newest)).unwrap();
        assert_eq!(rep2.removed_files, 2);
        assert_eq!(rep2.remaining_files, 1);
        assert!(rep2.remaining_bytes <= 250);
        assert!(newest.is_file());
    }
}
