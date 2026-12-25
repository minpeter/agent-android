//! Pure-ADB WebView / Chromium DevTools Unix socket discovery with UID-based foreground
//! filtering (work-profile safe) and strict per-socket probe deadlines.
//!
//! Solves two real-world Android WebView CDP flakes:
//! 1. **Subprocess blindness**: apps hosting WebViews in secondary processes
//!    (`android:process=":webview"` or named worker processes) share the package's
//!    `appId = uid % 100_000` even when `pidof <pkg>` misses their PID.
//! 2. **Cached-app freezer hangs**: probing every `@webview_devtools_remote_*` socket
//!    unfiltered stalls for the full timeout on background apps frozen by Android's
//!    cgroup freezer. Filtering by foreground `appId` (via `pm list packages -U` +
//!    `/proc/<pid>/status` & `/proc/<pid>/cmdline`) and enforcing a tight per-socket
//!    deadline prevents a single frozen subprocess from starving a live WebView.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::adb::AdbClient;
use crate::error::{ProtocolError, ProtocolResult};

/// Android per-user UID stride (`UserHandle.PER_USER_RANGE`).
pub const ANDROID_PER_USER_RANGE: u32 = 100_000;

/// Default tight per-socket deadline when probing `/json/list` over `localabstract:` so a
/// single frozen cached subprocess never starves a live foreground WebView.
pub const DEFAULT_CDP_SOCKET_PROBE_TIMEOUT: Duration = Duration::from_millis(600);

/// Maximum HTTP response size accepted from a DevTools `/json/list` endpoint.
pub const MAX_CDP_HTTP_RESPONSE_BYTES: usize = 512 * 1024;

/// Classification of an Android DevTools abstract Unix socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DevToolsSocketKind {
    WebView,
    Chrome,
    Chromium,
    Other,
}

/// Discovered Android WebView / Chromium DevTools abstract Unix domain socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevToolsUnixSocket {
    /// Abstract Unix domain socket name without the leading `@`.
    pub socket_name: String,
    pub kind: DevToolsSocketKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
}

/// Process identity resolved from `/proc/<pid>/status` and `/proc/<pid>/cmdline`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub uid: Option<u32>,
    pub cmdline: Option<String>,
}

/// Result of probing a single DevTools abstract socket for `/json/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpSocketProbeResult {
    pub socket: DevToolsUnixSocket,
    pub raw_http_response: String,
}

/// Compute the work-profile-safe Android `appId` (`uid % 100_000`) from a full Linux UID.
pub fn app_id_from_uid(uid: u32) -> u32 {
    uid % ANDROID_PER_USER_RANGE
}

/// Discover Android WebView / Chromium DevTools abstract sockets from `/proc/net/unix` output.
pub fn parse_devtools_unix_sockets(proc_net_unix: &str) -> Vec<DevToolsUnixSocket> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for line in proc_net_unix.lines() {
        let Some(raw_token) = line.split_whitespace().last() else {
            continue;
        };
        let name = raw_token.trim_start_matches('@');
        if name.is_empty() || !name.contains("devtools_remote") {
            continue;
        }
        // Only allow clean abstract socket identifier characters.
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            continue;
        }
        if !seen.insert(name.to_string()) {
            continue;
        }
        let (kind, pid) = if let Some(rest) = name.strip_prefix("webview_devtools_remote_") {
            (DevToolsSocketKind::WebView, rest.parse::<u32>().ok())
        } else if name.starts_with("chrome_devtools_remote") {
            let pid = name
                .strip_prefix("chrome_devtools_remote_")
                .and_then(|s| s.parse::<u32>().ok());
            (DevToolsSocketKind::Chrome, pid)
        } else if name.starts_with("chromium_devtools_remote") {
            let pid = name
                .strip_prefix("chromium_devtools_remote_")
                .and_then(|s| s.parse::<u32>().ok());
            (DevToolsSocketKind::Chromium, pid)
        } else {
            (DevToolsSocketKind::Other, None)
        };
        out.push(DevToolsUnixSocket {
            socket_name: name.to_string(),
            kind,
            pid,
        });
    }
    out
}

/// Parse `pm list packages -U` output into a map of `package -> appId` (`uid % 100_000`).
///
/// Accepts both single-UID (`package:com.example.app uid:10234`) and multi-user comma-separated
/// (`package:com.example.app uid:10234,1010234`) formats across Android 9–17.
pub fn parse_pm_list_packages_uid(pm_out: &str) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    for line in pm_out.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("package:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let Some(pkg) = parts.next() else {
            continue;
        };
        if pkg.is_empty() {
            continue;
        }
        let uid = parts.find_map(|tok| {
            let raw = tok.strip_prefix("uid:")?;
            raw.split(',')
                .find_map(|item| item.trim().parse::<u32>().ok())
        });
        if let Some(uid) = uid {
            map.insert(pkg.to_string(), app_id_from_uid(uid));
        }
    }
    map
}

/// Look up the work-profile-safe `appId` for `package` from `pm list packages -U` output.
pub fn lookup_package_app_id(pm_out: &str, package: &str) -> Option<u32> {
    let target = package.trim();
    if target.is_empty() {
        return None;
    }
    parse_pm_list_packages_uid(pm_out).get(target).copied()
}

/// Parse the real/effective Linux UID from `/proc/<pid>/status` (`Uid:\t10234\t10234\t...`).
pub fn parse_proc_status_uid(status_out: &str) -> Option<u32> {
    for line in status_out.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Uid:") {
            return rest
                .split_whitespace()
                .next()
                .and_then(|tok| tok.parse::<u32>().ok());
        }
    }
    None
}

/// Parse the primary process name from `/proc/<pid>/cmdline` (NUL- or space-delimited).
pub fn parse_proc_cmdline(cmdline_out: &str) -> String {
    let first = cmdline_out
        .split('\0')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim();
    first.to_string()
}

/// Build a single read-only ADB shell snippet that inspects `/proc/<pid>/status` and
/// `/proc/<pid>/cmdline` for all candidate PIDs in one round-trip.
pub fn build_proc_identity_probe_script(pids: &[u32]) -> String {
    let mut unique = BTreeSet::new();
    for &pid in pids {
        if pid > 0 {
            unique.insert(pid);
        }
    }
    let mut parts = Vec::with_capacity(unique.len());
    for pid in unique {
        parts.push(format!(
            "echo \"===PID {pid}===\"; \
             grep -m1 '^Uid:' /proc/{pid}/status 2>/dev/null; \
             printf 'Cmdline:'; tr '\\0' ' ' </proc/{pid}/cmdline 2>/dev/null; echo"
        ));
    }
    parts.join("; ")
}

/// Parse output produced by [`build_proc_identity_probe_script`] into per-PID identities.
pub fn parse_proc_pid_identities(batch_out: &str) -> BTreeMap<u32, ProcessIdentity> {
    let mut map = BTreeMap::new();
    let mut cur_pid: Option<u32> = None;
    for line in batch_out.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("===PID ") {
            if let Some(num) = rest.strip_suffix("===") {
                if let Ok(pid) = num.trim().parse::<u32>() {
                    cur_pid = Some(pid);
                    map.entry(pid).or_insert_with(|| ProcessIdentity {
                        pid,
                        uid: None,
                        cmdline: None,
                    });
                    continue;
                }
            }
        }
        let Some(pid) = cur_pid else {
            continue;
        };
        if let Some(uid) = parse_proc_status_uid(trimmed) {
            if let Some(entry) = map.get_mut(&pid) {
                entry.uid = Some(uid);
            }
        } else if let Some(rest) = trimmed.strip_prefix("Cmdline:") {
            let cmd = parse_proc_cmdline(rest);
            if !cmd.is_empty() {
                if let Some(entry) = map.get_mut(&pid) {
                    entry.cmdline = Some(cmd);
                }
            }
        }
    }
    map
}

fn is_chromium_browser_package(package: &str) -> bool {
    let pkg = package.trim().to_ascii_lowercase();
    pkg == "com.android.chrome"
        || pkg.starts_with("com.chrome.")
        || pkg.starts_with("org.chromium.")
        || pkg == "com.brave.browser"
        || pkg.starts_with("com.brave.browser_")
        || pkg == "com.microsoft.emmx"
        || pkg == "com.sec.android.app.sbrowser"
        || pkg == "com.opera.browser"
        || pkg == "com.vivaldi.browser"
        || pkg == "com.kiwibrowser.browser"
}

fn cmdline_matches_package(cmdline: &str, package: &str) -> bool {
    let c = cmdline.trim();
    let p = package.trim();
    if c.is_empty() || p.is_empty() {
        return false;
    }
    c == p || c.starts_with(&format!("{p}:"))
}

/// Filter discovered DevTools sockets to only those belonging to `foreground_package`.
///
/// - When `package_app_id` and `/proc/<pid>/status` UID are available, matches by
///   `app_id_from_uid(proc_uid) == package_app_id`, catching main and secondary/named
///   subprocesses (`:webview`, custom `android:process`) while excluding frozen background apps
///   and remaining work-profile safe (`uid % 100_000`).
/// - Falls back to `/proc/<pid>/cmdline` prefix matching when `Uid:` is unavailable.
/// - Gracefully falls back to all `WebView` sockets (plus browser sockets when the foreground
///   package is a Chromium browser) only when `/proc` inspection yielded zero readable PID
///   identities (e.g. strict `hidepid` environments).
pub fn filter_devtools_sockets_for_package(
    sockets: &[DevToolsUnixSocket],
    foreground_package: &str,
    package_app_id: Option<u32>,
    proc_identities: &BTreeMap<u32, ProcessIdentity>,
) -> Vec<DevToolsUnixSocket> {
    let fg = foreground_package.trim();
    let fg_is_browser = is_chromium_browser_package(fg);
    let target_app_id = package_app_id.map(app_id_from_uid);

    let any_proc_readable = proc_identities
        .values()
        .any(|id| id.uid.is_some() || id.cmdline.is_some());

    let mut matched = Vec::new();
    let mut fallback = Vec::new();

    for sock in sockets {
        if let Some(pid) = sock.pid {
            if let Some(ident) = proc_identities.get(&pid) {
                let uid_match = match (target_app_id, ident.uid) {
                    (Some(expected), Some(actual)) => Some(app_id_from_uid(actual) == expected),
                    _ => None,
                };
                match uid_match {
                    Some(true) => {
                        matched.push(sock.clone());
                        continue;
                    }
                    Some(false) => continue,
                    None => {
                        if let Some(ref cmd) = ident.cmdline {
                            if cmdline_matches_package(cmd, fg) {
                                matched.push(sock.clone());
                            }
                            continue;
                        }
                    }
                }
            }
            if !any_proc_readable && sock.kind == DevToolsSocketKind::WebView {
                fallback.push(sock.clone());
            }
        } else if fg_is_browser
            && matches!(
                sock.kind,
                DevToolsSocketKind::Chrome | DevToolsSocketKind::Chromium
            )
        {
            matched.push(sock.clone());
        }
    }

    if !matched.is_empty() {
        matched
    } else if !any_proc_readable {
        fallback
    } else {
        Vec::new()
    }
}

/// Issue a minimal HTTP/1.1 GET request over an open DevTools stream and read the response
/// under a strict `per_socket_deadline` and [`MAX_CDP_HTTP_RESPONSE_BYTES`] cap.
pub async fn read_cdp_http_response_with_deadline<S>(
    stream: &mut S,
    request_path: &str,
    per_socket_deadline: Duration,
) -> ProtocolResult<String>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let path = if request_path.starts_with('/') {
        request_path
    } else {
        "/json/list"
    };
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");

    let fut = async {
        stream.write_all(req.as_bytes()).await?;
        stream.flush().await?;
        let mut buf = Vec::with_capacity(4096);
        let mut chunk = [0u8; 4096];
        loop {
            let n = stream.read(&mut chunk).await?;
            if n == 0 {
                break;
            }
            let remaining = MAX_CDP_HTTP_RESPONSE_BYTES.saturating_sub(buf.len());
            if remaining == 0 {
                break;
            }
            let take = n.min(remaining);
            buf.extend_from_slice(&chunk[..take]);
            if buf.len() >= MAX_CDP_HTTP_RESPONSE_BYTES {
                break;
            }
        }
        Ok::<String, std::io::Error>(String::from_utf8_lossy(&buf).into_owned())
    };

    tokio::time::timeout(per_socket_deadline, fut)
        .await
        .map_err(|_| {
            ProtocolError::coded(
                "CDP_SOCKET_TIMEOUT",
                format!(
                    "DevTools socket timed out after {}ms (app may be frozen).",
                    per_socket_deadline.as_millis()
                ),
            )
        })?
        .map_err(|e| {
            ProtocolError::coded(
                "CDP_SOCKET_IO_ERROR",
                format!("DevTools socket read/write failed: {e}"),
            )
        })
}

/// Probe a single Android `localabstract:<socket_name>` DevTools socket for `/json/list`
/// enforcing a strict per-socket deadline across both connect and HTTP read.
pub async fn probe_devtools_socket_json(
    adb: &AdbClient,
    serial: &str,
    socket_name: &str,
    per_socket_deadline: Duration,
) -> ProtocolResult<String> {
    let deadline = tokio::time::Instant::now() + per_socket_deadline;
    let service = format!("localabstract:{socket_name}");
    let mut stream = adb
        .open_service_stream(serial, &service, per_socket_deadline)
        .await?;
    let remaining = deadline
        .saturating_duration_since(tokio::time::Instant::now())
        .max(Duration::from_millis(50));
    read_cdp_http_response_with_deadline(&mut stream, "/json/list", remaining).await
}

/// Discover foreground-scoped WebView / Chromium DevTools sockets over pure ADB using
/// `/proc/net/unix`, `pm list packages -U`, and batched `/proc/<pid>/{status,cmdline}`.
pub async fn discover_foreground_webview_sockets(
    adb: &AdbClient,
    serial: &str,
    foreground_package: &str,
    timeout: Duration,
) -> ProtocolResult<Vec<DevToolsUnixSocket>> {
    let proc_net = adb
        .shell(serial, &["cat /proc/net/unix 2>/dev/null"], timeout)
        .await?;
    let all_sockets = parse_devtools_unix_sockets(&proc_net);
    if all_sockets.is_empty() {
        return Ok(Vec::new());
    }

    let pids: Vec<u32> = all_sockets.iter().filter_map(|s| s.pid).collect();
    if pids.is_empty() {
        return Ok(filter_devtools_sockets_for_package(
            &all_sockets,
            foreground_package,
            None,
            &BTreeMap::new(),
        ));
    }

    let pm_out = adb
        .shell(serial, &["pm list packages -U 2>/dev/null"], timeout)
        .await
        .unwrap_or_default();
    let app_id = lookup_package_app_id(&pm_out, foreground_package);

    let probe_script = build_proc_identity_probe_script(&pids);
    let proc_out = adb
        .shell(serial, &[&probe_script], timeout)
        .await
        .unwrap_or_default();
    let identities = parse_proc_pid_identities(&proc_out);

    Ok(filter_devtools_sockets_for_package(
        &all_sockets,
        foreground_package,
        app_id,
        &identities,
    ))
}

/// Probe candidate DevTools sockets sequentially with a strict per-socket deadline,
/// skipping any frozen or unresponsive socket without aborting the remaining candidates.
pub async fn probe_devtools_sockets_with_deadline(
    adb: &AdbClient,
    serial: &str,
    sockets: &[DevToolsUnixSocket],
    per_socket_deadline: Duration,
) -> Vec<CdpSocketProbeResult> {
    let mut results = Vec::new();
    for sock in sockets {
        if let Ok(raw) =
            probe_devtools_socket_json(adb, serial, &sock.socket_name, per_socket_deadline).await
        {
            if !raw.trim().is_empty() {
                results.push(CdpSocketProbeResult {
                    socket: sock.clone(),
                    raw_http_response: raw,
                });
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::{TcpListener, TcpStream};

    #[test]
    fn parses_pm_uids_proc_identities_and_filters_subprocesses_work_profile_safely() {
        let proc_net = "\
Num       RefCount Protocol Flags    Type St Inode Path
00000000: 00000002 00000000 00010000 0001 01 12345 @webview_devtools_remote_1001
00000000: 00000002 00000000 00010000 0001 01 12346 @webview_devtools_remote_1002
00000000: 00000002 00000000 00010000 0001 01 12347 @webview_devtools_remote_2009
00000000: 00000002 00000000 00010000 0001 01 12348 @chrome_devtools_remote
";
        let sockets = parse_devtools_unix_sockets(proc_net);
        assert_eq!(sockets.len(), 4);

        let pm = "\
package:com.example.shop uid:10234
package:com.frozen.bg uid:10999
package:com.work.dual uid:10300,1010300
";
        assert_eq!(lookup_package_app_id(pm, "com.example.shop"), Some(10234));
        assert_eq!(lookup_package_app_id(pm, "com.work.dual"), Some(10300));
        assert_eq!(app_id_from_uid(1_010_234), 10234);

        // PID 1001 is main process, PID 1002 is `:webview` subprocess in work profile (uid 1010234 -> appId 10234),
        // PID 2009 is a frozen background app (uid 10999).
        let proc_batch = "\
===PID 1001===
Uid:\t10234\t10234\t10234\t10234
Cmdline:com.example.shop
===PID 1002===
Uid:\t1010234\t1010234\t1010234\t1010234
Cmdline:com.example.shop:webview
===PID 2009===
Uid:\t10999\t10999\t10999\t10999
Cmdline:com.frozen.bg
";
        let idents = parse_proc_pid_identities(proc_batch);
        assert_eq!(idents.len(), 3);
        assert_eq!(idents[&1002].uid, Some(1_010_234));
        assert_eq!(
            idents[&1002].cmdline.as_deref(),
            Some("com.example.shop:webview")
        );

        let filtered =
            filter_devtools_sockets_for_package(&sockets, "com.example.shop", Some(10234), &idents);
        let names: Vec<&str> = filtered.iter().map(|s| s.socket_name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "webview_devtools_remote_1001",
                "webview_devtools_remote_1002"
            ]
        );

        // Chrome foreground selects unnamed `chrome_devtools_remote`.
        let chrome_filtered = filter_devtools_sockets_for_package(
            &sockets,
            "com.android.chrome",
            Some(10555),
            &idents,
        );
        assert_eq!(chrome_filtered.len(), 1);
        assert_eq!(chrome_filtered[0].socket_name, "chrome_devtools_remote");
    }

    #[test]
    fn falls_back_to_cmdline_or_all_webviews_when_proc_uid_unavailable() {
        let sockets = parse_devtools_unix_sockets(
            "0: 0 0 0 0 0 1 @webview_devtools_remote_42\n0: 0 0 0 0 0 2 @webview_devtools_remote_99\n",
        );

        // Cmdline-only fallback (no pm appId or no Uid line)
        let mut cmd_only = BTreeMap::new();
        cmd_only.insert(
            42,
            ProcessIdentity {
                pid: 42,
                uid: None,
                cmdline: Some("com.example.app:webworker".into()),
            },
        );
        cmd_only.insert(
            99,
            ProcessIdentity {
                pid: 99,
                uid: None,
                cmdline: Some("com.other.app".into()),
            },
        );
        let by_cmd =
            filter_devtools_sockets_for_package(&sockets, "com.example.app", None, &cmd_only);
        assert_eq!(by_cmd.len(), 1);
        assert_eq!(by_cmd[0].pid, Some(42));

        // Completely unreadable /proc (hidepid) -> graceful fallback to WebView sockets
        let empty = BTreeMap::new();
        let fallback =
            filter_devtools_sockets_for_package(&sockets, "com.example.app", Some(10234), &empty);
        assert_eq!(fallback.len(), 2);
    }

    #[tokio::test]
    async fn per_socket_deadline_aborts_frozen_socket_and_succeeds_on_live_socket() {
        // 1. Frozen socket: accepts connection, never replies.
        let frozen_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let frozen_addr = frozen_listener.local_addr().unwrap();
        let frozen_task = tokio::spawn(async move {
            let (_sock, _) = frozen_listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let mut frozen_client = TcpStream::connect(frozen_addr).await.unwrap();
        let t0 = tokio::time::Instant::now();
        let err = read_cdp_http_response_with_deadline(
            &mut frozen_client,
            "/json/list",
            Duration::from_millis(80),
        )
        .await
        .unwrap_err();
        assert_eq!(err.code(), "CDP_SOCKET_TIMEOUT");
        assert!(t0.elapsed() < Duration::from_millis(500));
        frozen_task.abort();

        // 2. Live socket: responds with HTTP/1.1 JSON array immediately.
        let live_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live_addr = live_listener.local_addr().unwrap();
        let live_task = tokio::spawn(async move {
            let (mut sock, _) = live_listener.accept().await.unwrap();
            let mut req_buf = [0u8; 256];
            let _ = sock.read(&mut req_buf).await;
            let body =
                r#"[{"id":"page1","type":"page","title":"Shop","url":"https://shop.example"}]"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            sock.shutdown().await.unwrap();
        });

        let mut live_client = TcpStream::connect(live_addr).await.unwrap();
        let raw = read_cdp_http_response_with_deadline(
            &mut live_client,
            "/json/list",
            Duration::from_millis(500),
        )
        .await
        .unwrap();
        assert!(raw.contains("HTTP/1.1 200 OK"));
        assert!(raw.contains("\"title\":\"Shop\""));
        live_task.await.unwrap();
    }
}
