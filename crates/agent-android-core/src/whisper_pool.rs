//! Resident local `whisper-server` HTTP worker pool for zero-reload audio transcription
//! (`W2-02`), ported cleanly from sibling `agent-iphone` commit `66cda43` with graceful
//! fallback to one-shot `whisper-cli` (`agent_android_protocol::transcribe_wav_file`).
//!
//! Security:
//! - Strictly loopback-only (`127.0.0.1`, `localhost`, `[::1]`) so captured device audio can
//!   never be exfiltrated to a remote host via environment variables.
//! - Zero shell invocation (`Command::arg` argv-only), zero extra crate dependencies.
//! - Always tags returned [`WhisperTranscript`] with `untrusted: true`.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use agent_android_protocol::{
    WhisperConfig, WhisperTranscript, find_in_path, find_whisper_bin, transcribe_wav_file,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;

use crate::error::{CoreError, CoreResult};

/// Env override pointing to an already-running loopback `whisper-server` (e.g. `http://127.0.0.1:8080`).
pub const WHISPER_SERVER_URL_ENV: &str = "AGENT_ANDROID_WHISPER_SERVER_URL";
/// Env override pointing to the `whisper-server` executable.
pub const WHISPER_SERVER_BIN_ENV: &str = "AGENT_ANDROID_WHISPER_SERVER_BIN";
/// Env flag (`1`/`true`/`yes`) disabling resident `whisper-server` mode (forces CLI fallback).
pub const WHISPER_NO_SERVER_ENV: &str = "AGENT_ANDROID_WHISPER_NO_SERVER";

/// Default timeout waiting for a freshly spawned resident `whisper-server` to listen.
pub const DEFAULT_WHISPER_SERVER_STARTUP_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpEndpoint {
    pub host: String,
    pub port: u16,
    pub path: String,
}

/// Parse an `http://host[:port][/path]` URL into a [`ParsedHttpEndpoint`] ending with `/inference`.
pub fn parse_whisper_http_endpoint(raw_url: &str) -> CoreResult<ParsedHttpEndpoint> {
    let trimmed = raw_url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("HTTP://"))
        .ok_or_else(|| {
            CoreError::coded(
                "WHISPER_SERVER_INVALID_URL",
                format!("Unsupported whisper-server URL {raw_url:?}; expected http://..."),
            )
        })?;
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.contains('@') {
        return Err(CoreError::coded(
            "WHISPER_SERVER_INVALID_URL",
            format!("whisper-server URL must not contain userinfo: {raw_url:?}"),
        ));
    }
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed.find(']').ok_or_else(|| {
            CoreError::coded(
                "WHISPER_SERVER_INVALID_URL",
                format!("Malformed IPv6 host in {raw_url:?}"),
            )
        })?;
        let h = &bracketed[..end];
        let after = &bracketed[end + 1..];
        let p = if let Some(port_str) = after.strip_prefix(':') {
            port_str.parse::<u16>().map_err(|_| {
                CoreError::coded(
                    "WHISPER_SERVER_INVALID_URL",
                    format!("Invalid port in {raw_url:?}"),
                )
            })?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let p = port_str.parse::<u16>().map_err(|_| {
            CoreError::coded(
                "WHISPER_SERVER_INVALID_URL",
                format!("Invalid port in {raw_url:?}"),
            )
        })?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        return Err(CoreError::coded(
            "WHISPER_SERVER_INVALID_URL",
            format!("Empty host in whisper-server URL {raw_url:?}"),
        ));
    }
    let path = if raw_path.is_empty() || raw_path == "/" {
        "/inference".to_string()
    } else if raw_path.ends_with("/inference") {
        raw_path.to_string()
    } else {
        format!("{}/inference", raw_path.trim_end_matches('/'))
    };
    Ok(ParsedHttpEndpoint { host, port, path })
}

/// Return `true` only when `raw_url` targets loopback (`127.0.0.1`, `localhost`, or `[::1]`).
pub fn is_loopback_whisper_url(raw_url: &str) -> bool {
    let Ok(ep) = parse_whisper_http_endpoint(raw_url) else {
        return false;
    };
    matches!(
        ep.host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

/// Returns `true` when `AGENT_ANDROID_WHISPER_NO_SERVER` disables resident server mode.
pub fn resident_whisper_server_disabled() -> bool {
    std::env::var(WHISPER_NO_SERVER_ENV)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Read an explicit loopback `whisper-server` URL from `AGENT_ANDROID_WHISPER_SERVER_URL` or
/// `WHISPER_SERVER_URL`. Non-loopback URLs are silently ignored to prevent audio exfiltration.
pub fn discover_whisper_server_url() -> Option<String> {
    for var in [WHISPER_SERVER_URL_ENV, "WHISPER_SERVER_URL"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && is_loopback_whisper_url(trimmed) {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Discover a local `whisper-server` executable via `AGENT_ANDROID_WHISPER_SERVER_BIN`,
/// `WHISPER_SERVER_BIN`, sibling of `whisper_bin`, or `PATH`.
pub fn discover_whisper_server_bin(whisper_bin: Option<&Path>) -> Option<PathBuf> {
    for var in [WHISPER_SERVER_BIN_ENV, "WHISPER_SERVER_BIN"] {
        if let Some(env_bin) = std::env::var_os(var) {
            let p = PathBuf::from(env_bin);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let candidates: [&str; 3] = if cfg!(windows) {
        [
            "whisper-server.exe",
            "whisper-cpp-server.exe",
            "whisper-server",
        ]
    } else {
        ["whisper-server", "whisper-cpp-server", "whisper-server.exe"]
    };
    if let Some(cli) = whisper_bin
        && let Some(parent) = cli.parent()
    {
        for cand in candidates {
            let sibling = parent.join(cand);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    for cand in candidates {
        if let Some(path) = find_in_path(cand) {
            return Some(path);
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ResidentServerKey {
    server_bin: PathBuf,
    model_path: Option<PathBuf>,
}

struct ResidentWhisperWorker {
    child: tokio::process::Child,
    addr: SocketAddr,
}

fn resident_whisper_pool() -> &'static Mutex<HashMap<ResidentServerKey, ResidentWhisperWorker>> {
    static POOL: OnceLock<Mutex<HashMap<ResidentServerKey, ResidentWhisperWorker>>> =
        OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Shut down all process-resident `whisper-server` child workers managed by the pool.
pub async fn shutdown_resident_whisper_servers() {
    let mut pool = resident_whisper_pool().lock().await;
    for (_, mut worker) in pool.drain() {
        let _ = worker.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_millis(500), worker.child.wait()).await;
    }
}

async fn ensure_resident_server_addr(
    server_bin: &Path,
    model_path: Option<&Path>,
    startup_timeout: Duration,
) -> CoreResult<SocketAddr> {
    let key = ResidentServerKey {
        server_bin: server_bin.to_path_buf(),
        model_path: model_path.map(Path::to_path_buf),
    };
    let mut pool = resident_whisper_pool().lock().await;
    if let Some(existing) = pool.get_mut(&key) {
        match existing.child.try_wait() {
            Ok(None) => return Ok(existing.addr),
            _ => {
                pool.remove(&key);
            }
        }
    }

    // Reserve an ephemeral loopback port, then immediately drop the listener for whisper-server.
    let listener = TcpListener::bind("127.0.0.1:0").await.map_err(|e| {
        CoreError::coded(
            "WHISPER_SERVER_SPAWN_FAILED",
            format!("Failed to bind ephemeral loopback port for whisper-server: {e}"),
        )
    })?;
    let addr = listener.local_addr().map_err(|e| {
        CoreError::coded(
            "WHISPER_SERVER_SPAWN_FAILED",
            format!("Failed to inspect ephemeral loopback port: {e}"),
        )
    })?;
    drop(listener);

    let mut cmd = tokio::process::Command::new(server_bin);
    cmd.arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(addr.port().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    if let Some(model) = model_path {
        cmd.arg("-m").arg(model);
    }
    let mut child = cmd.spawn().map_err(|e| {
        CoreError::coded(
            "WHISPER_SERVER_SPAWN_FAILED",
            format!(
                "Failed to spawn whisper-server {}: {e}",
                server_bin.display()
            ),
        )
    })?;

    let deadline = Instant::now() + startup_timeout;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(CoreError::coded(
                "WHISPER_SERVER_SPAWN_FAILED",
                format!("whisper-server exited prematurely during startup ({status})"),
            ));
        }
        if TcpStream::connect(addr).await.is_ok() {
            break;
        }
        if Instant::now() >= deadline {
            let _ = child.start_kill();
            return Err(CoreError::coded(
                "WHISPER_SERVER_TIMEOUT",
                format!(
                    "whisper-server did not start listening on {addr} within {startup_timeout:?}"
                ),
            ));
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    pool.insert(key, ResidentWhisperWorker { child, addr });
    Ok(addr)
}

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let line_end = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        let size_str = std::str::from_utf8(&raw[pos..pos + line_end])
            .ok()?
            .split(';')
            .next()?
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16).ok()?;
        pos += line_end + 2;
        if chunk_len == 0 {
            return Some(out);
        }
        if pos + chunk_len + 2 > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
    Some(out)
}

fn extract_whisper_server_text(body: &[u8]) -> String {
    if let Ok(json) = serde_json::from_slice::<serde_json::Value>(body)
        && let Some(text) = json.get("text").and_then(|v| v.as_str())
    {
        return text.trim().to_string();
    }
    String::from_utf8_lossy(body).trim().to_string()
}

/// Submit in-memory WAV bytes directly to a loopback `whisper-server` HTTP `/inference`
/// endpoint via async `tokio::net::TcpStream` (`multipart/form-data`, zero temp files).
pub async fn post_whisper_inference(
    base_url: &str,
    wav_bytes: &[u8],
    language: Option<&str>,
    timeout: Duration,
) -> CoreResult<String> {
    if !is_loopback_whisper_url(base_url) {
        return Err(CoreError::coded(
            "WHISPER_SERVER_NON_LOOPBACK",
            format!("Refusing non-loopback whisper-server URL: {base_url:?}"),
        ));
    }
    let endpoint = parse_whisper_http_endpoint(base_url)?;
    let boundary = format!(
        "----agent-android-whisper-{}",
        uuid::Uuid::new_v4().simple()
    );

    let mut body = Vec::with_capacity(wav_bytes.len() + 512);
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n",
    );
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"temperature\"\r\n\r\n0.0\r\n");
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"language\"\r\n\r\n{lang}\r\n")
                .as_bytes(),
        );
    }
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let host_header = if endpoint.host.contains(':') {
        format!("[{}]:{}", endpoint.host, endpoint.port)
    } else {
        format!("{}:{}", endpoint.host, endpoint.port)
    };
    let req_head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: multipart/form-data; boundary={}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.path,
        host_header,
        boundary,
        body.len()
    );

    let io_future = async {
        let mut stream = TcpStream::connect((endpoint.host.as_str(), endpoint.port))
            .await
            .map_err(|e| {
                CoreError::coded(
                    "WHISPER_SERVER_FAILED",
                    format!("Failed to connect to whisper-server at {host_header}: {e}"),
                )
            })?;
        stream.write_all(req_head.as_bytes()).await?;
        stream.write_all(&body).await?;
        stream.flush().await?;

        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await?;
        let header_end = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| {
                CoreError::coded(
                    "WHISPER_SERVER_FAILED",
                    "Malformed HTTP response from whisper-server (missing header terminator)",
                )
            })?;
        let head_str = String::from_utf8_lossy(&resp[..header_end]);
        let status_line = head_str.lines().next().unwrap_or("");
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let raw_body = &resp[header_end + 4..];
        let is_chunked = head_str.lines().any(|line| {
            let lower = line.to_ascii_lowercase();
            lower.starts_with("transfer-encoding:") && lower.contains("chunked")
        });
        let decoded_body = if is_chunked {
            decode_chunked_body(raw_body).unwrap_or_else(|| raw_body.to_vec())
        } else {
            raw_body.to_vec()
        };
        if !(200..300).contains(&status_code) {
            let snippet = String::from_utf8_lossy(&decoded_body);
            return Err(CoreError::coded(
                "WHISPER_SERVER_FAILED",
                format!(
                    "whisper-server returned HTTP {status_code}: {}",
                    snippet.trim()
                ),
            ));
        }
        Ok(extract_whisper_server_text(&decoded_body))
    };

    tokio::time::timeout(timeout, io_future)
        .await
        .map_err(|_| {
            CoreError::coded(
                "WHISPER_SERVER_TIMEOUT",
                format!("whisper-server HTTP /inference timed out after {timeout:?}"),
            )
        })?
}

/// Transcribe PCM16 WAV audio preferring the resident loopback `whisper-server` HTTP pool
/// (zero GGUF weight reloads) and falling back cleanly to one-shot `whisper-cli`
/// (`transcribe_wav_file`) on `spawn_blocking`.
pub async fn transcribe_wav_with_pool(
    wav_bytes: &[u8],
    wav_path: &Path,
    rms_db: f64,
    config: &WhisperConfig,
    explicit_server_url: Option<&str>,
) -> CoreResult<WhisperTranscript> {
    if !rms_db.is_finite() || rms_db < config.silence_gate_db {
        return Ok(WhisperTranscript {
            ok: true,
            speech_detected: false,
            rms_db,
            text: String::new(),
            untrusted: true,
            duration_ms: 0,
            engine: "silence_gate".to_string(),
        });
    }

    let timeout = Duration::from_secs(config.timeout_secs.max(1));
    let started = Instant::now();
    let use_server = !resident_whisper_server_disabled();

    if use_server {
        // 1. Explicit loopback URL (parameter or env override)
        let url_opt = explicit_server_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(discover_whisper_server_url);

        if let Some(url) = url_opt {
            if let Ok(text) =
                post_whisper_inference(&url, wav_bytes, config.language.as_deref(), timeout).await
            {
                return Ok(WhisperTranscript {
                    ok: true,
                    speech_detected: true,
                    rms_db,
                    text,
                    untrusted: true,
                    duration_ms: started.elapsed().as_millis() as u64,
                    engine: "whisper_server".to_string(),
                });
            }
        } else {
            // 2. Auto-managed process-resident whisper-server child worker
            let cli_bin = config.binary_path.clone().or_else(find_whisper_bin);
            if let Some(server_bin) = discover_whisper_server_bin(cli_bin.as_deref())
                && let Ok(addr) = ensure_resident_server_addr(
                    &server_bin,
                    config.model_path.as_deref(),
                    DEFAULT_WHISPER_SERVER_STARTUP_TIMEOUT,
                )
                .await
            {
                let base_url = format!("http://{addr}");
                if let Ok(text) = post_whisper_inference(
                    &base_url,
                    wav_bytes,
                    config.language.as_deref(),
                    timeout,
                )
                .await
                {
                    return Ok(WhisperTranscript {
                        ok: true,
                        speech_detected: true,
                        rms_db,
                        text,
                        untrusted: true,
                        duration_ms: started.elapsed().as_millis() as u64,
                        engine: "whisper_server_pool".to_string(),
                    });
                }
            }
        }
    }

    // 3. Graceful fallback to one-shot argv-only whisper-cli offloaded to spawn_blocking
    let path_owned = wav_path.to_path_buf();
    let cfg_owned = config.clone();
    tokio::task::spawn_blocking(move || transcribe_wav_file(&path_owned, rms_db, &cfg_owned))
        .await
        .map_err(|e| {
            CoreError::coded(
                "WHISPER_WORKER_FAILED",
                format!("Whisper CLI fallback worker failed: {e}"),
            )
        })?
        .map_err(CoreError::Protocol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_http_endpoint_enforces_loopback_and_parses_paths() {
        assert!(is_loopback_whisper_url("http://127.0.0.1:8080"));
        assert!(is_loopback_whisper_url("http://localhost:8178/api"));
        assert!(is_loopback_whisper_url("http://[::1]:8080/inference"));
        assert!(!is_loopback_whisper_url("http://192.168.1.10:8080"));
        assert!(!is_loopback_whisper_url(
            "https://api.example.com/inference"
        ));
        assert!(!is_loopback_whisper_url("http://user:pass@127.0.0.1:8080"));

        let ep = parse_whisper_http_endpoint("http://127.0.0.1:8080").unwrap();
        assert_eq!(ep.host, "127.0.0.1");
        assert_eq!(ep.port, 8080);
        assert_eq!(ep.path, "/inference");

        let ep2 = parse_whisper_http_endpoint("http://localhost:9000/v1/").unwrap();
        assert_eq!(ep2.path, "/v1/inference");
    }

    #[tokio::test]
    async fn post_whisper_inference_handles_json_chunked_and_refuses_remote() {
        // Remote host must be refused fail-closed without network I/O.
        let remote_err = post_whisper_inference(
            "http://example.com:8080",
            b"RIFF....WAVE",
            Some("ko"),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert_eq!(remote_err.code(), "WHISPER_SERVER_NON_LOOPBACK");

        // Mock loopback whisper-server returning chunked JSON `{"text": "안녕하세요"}`.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let n = sock.read(&mut req_buf).await.unwrap();
            let req_str = String::from_utf8_lossy(&req_buf[..n]);
            assert!(req_str.starts_with("POST /inference HTTP/1.1"));
            assert!(req_str.contains("name=\"file\"; filename=\"audio.wav\""));
            assert!(req_str.contains("name=\"language\"\r\n\r\nko"));
            let json_body = r#"{"text":"  안녕하세요 테스트  "}"#;
            let chunk = format!("{:x}\r\n{}\r\n0\r\n\r\n", json_body.len(), json_body);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{chunk}"
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let url = format!("http://{addr}");
        let cfg = WhisperConfig {
            language: Some("ko".into()),
            ..Default::default()
        };
        let tr = transcribe_wav_with_pool(
            b"RIFF0000WAVEfmt ",
            Path::new("/nonexistent.wav"),
            -18.5,
            &cfg,
            Some(&url),
        )
        .await
        .unwrap();
        srv.await.unwrap();
        assert!(tr.ok);
        assert!(tr.speech_detected);
        assert!(tr.untrusted);
        assert_eq!(tr.engine, "whisper_server");
        assert_eq!(tr.text, "안녕하세요 테스트");

        // Below silence gate skips server completely.
        let silent = transcribe_wav_with_pool(
            b"RIFF0000WAVEfmt ",
            Path::new("/nonexistent.wav"),
            -80.0,
            &cfg,
            Some(&url),
        )
        .await
        .unwrap();
        assert!(!silent.speech_detected);
        assert_eq!(silent.engine, "silence_gate");
    }
}
