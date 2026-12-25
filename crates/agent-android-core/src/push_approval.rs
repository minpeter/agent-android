//! Out-of-band push approval notifier for `agent-android`.
//!
//! Dispatches human-readable approval cards to an operator's mobile device or
//! webhook endpoint when [`crate::approval::ApprovalBroker`] creates a new
//! pending [`crate::approval::ApprovalCard`], without pulling in any C-FFI
//! crates or blocking agent execution on network flakiness.
//!
//! Supported transports (configured via `AGENT_ANDROID_PUSH_*` env vars):
//! - `ntfy`: Self-hosted or `ntfy.sh` topic POST with optional Bearer token &
//!   `Click` action button pointing to the operator's approval web UI.
//! - `bark`: iOS/APNs Bark relay (`POST <url>` JSON with `device_key`, `title`,
//!   `body`, `group`, `level: "timeSensitive"`, and optional `url`).
//! - `pushcut`: Pushcut webhook (`POST <url>` JSON with `title`, `text`,
//!   optional `defaultAction` URL, and `API-Key` header).
//! - `webhook_hmac` (or `webhook`): Generic JSON webhook authenticated with
//!   `X-Agent-Android-Signature: sha256=<hex>` (pure-Rust RFC 2104 HMAC-SHA256
//!   over the exact raw JSON body bytes).
//!
//! Security & privacy invariants:
//! - Pure Rust (`#![forbid(unsafe_code)]`), built over `rustls` +
//!   `rustls-rustcrypto` + `webpki-roots` with zero new external crates.
//! - Refuses plain `http://` for non-loopback remote hosts
//!   (`PUSH_APPROVAL_TLS_REQUIRED`).
//! - Secrets (`token`, `device_key`, `approve_mirror_token`) are stored in
//!   [`ZeroizingSecret`] and redacted from `Debug`.
//! - Every outbound title & body is scrubbed via deterministic PII/secret
//!   redaction before leaving the host.
//! - Approval URLs never embed reusable bearer tokens; they carry only a
//!   short-lived single-use card grant in the URL fragment (`#grant=<urlenc>`).

use std::fmt;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::approval::ApprovalCard;
use crate::error::{CoreError, CoreResult};
use crate::privacy::redact_text_fast;
use crate::secrets::{SecretProvider, ZeroizingSecret};
use crate::trajectory::redact_trajectory_text;

pub const PUSH_PROVIDER_ENV: &str = "AGENT_ANDROID_PUSH_PROVIDER";
pub const PUSH_URL_ENV: &str = "AGENT_ANDROID_PUSH_URL";
pub const PUSH_TOKEN_ENV: &str = "AGENT_ANDROID_PUSH_TOKEN";
pub const PUSH_DEVICE_KEY_ENV: &str = "AGENT_ANDROID_PUSH_DEVICE_KEY";
pub const APPROVE_PUBLIC_URL_ENV: &str = "AGENT_ANDROID_APPROVE_PUBLIC_URL";
pub const APPROVE_MIRROR_TOKEN_ENV: &str = "AGENT_ANDROID_APPROVE_MIRROR_TOKEN";

/// Default HTTP connect + read/write timeout for push approval delivery.
pub const DEFAULT_PUSH_TIMEOUT_SECS: u64 = 5;

/// Maximum response body size read from a push relay (64 KiB).
const MAX_PUSH_RESPONSE_BYTES: usize = 64 * 1024;

/// Maximum character length of a push notification body.
const MAX_PUSH_BODY_CHARS: usize = 240;

/// Supported out-of-band push approval providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PushProviderKind {
    /// Self-hosted or public `ntfy` server (`POST https://ntfy.sh/<topic>`).
    Ntfy,
    /// Bark APNs relay (`POST https://api.day.app/push` or self-hosted).
    Bark,
    /// Pushcut webhook (`POST https://api.pushcut.io/<key>/notifications/<name>`).
    Pushcut,
    /// Generic JSON webhook signed with `X-Agent-Android-Signature: sha256=<hex>`.
    WebhookHmacSha256,
}

impl PushProviderKind {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ntfy" => Some(Self::Ntfy),
            "bark" => Some(Self::Bark),
            "pushcut" => Some(Self::Pushcut),
            "webhook" | "webhook_hmac" | "webhook_hmac_sha256" | "hmac" => {
                Some(Self::WebhookHmacSha256)
            }
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ntfy => "ntfy",
            Self::Bark => "bark",
            Self::Pushcut => "pushcut",
            Self::WebhookHmacSha256 => "webhook_hmac_sha256",
        }
    }
}

/// Outbound HTTP POST request built by [`PushApprovalNotifier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushHttpRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Minimal HTTP response returned by a [`PushHttpTransport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushHttpResponse {
    pub status: u16,
    pub body: String,
}

/// Pluggable HTTP transport for push approval delivery (mockable in offline unit tests).
pub trait PushHttpTransport: Send + Sync + fmt::Debug {
    fn post(&self, req: &PushHttpRequest, timeout: Duration) -> CoreResult<PushHttpResponse>;
}

/// Pure-Rust HTTP/1.1 + `rustls` (`rustls-rustcrypto` + `webpki-roots`) transport.
///
/// Refuses plain `http://` for non-loopback hosts (`PUSH_APPROVAL_TLS_REQUIRED`) and rejects
/// CRLF header injection.
#[derive(Debug, Default)]
pub struct RustlsPushHttpTransport;

#[derive(Debug, Clone)]
struct ParsedPushEndpoint {
    use_tls: bool,
    host: String,
    port: u16,
    host_header: String,
    request_path: String,
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1"
}

fn parse_push_endpoint(raw_url: &str) -> CoreResult<ParsedPushEndpoint> {
    let trimmed = raw_url.trim();
    let (use_tls, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(CoreError::policy(
            "PUSH_APPROVAL_INVALID_URL",
            "Push approval URL must start with https:// (or http:// for loopback only).",
        ));
    };
    if rest.is_empty()
        || rest
            .bytes()
            .any(|b| b == b'\r' || b == b'\n' || b == b'\0' || b.is_ascii_whitespace())
    {
        return Err(CoreError::policy(
            "PUSH_APPROVAL_INVALID_URL",
            "Push approval URL contains invalid characters.",
        ));
    }
    let (authority, request_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(CoreError::policy(
            "PUSH_APPROVAL_INVALID_URL",
            "Push approval URL authority is empty or contains disallowed userinfo.",
        ));
    }
    let default_port = if use_tls { 443u16 } else { 80u16 };
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let Some(end_bracket) = after_bracket.find(']') else {
            return Err(CoreError::policy(
                "PUSH_APPROVAL_INVALID_URL",
                "Malformed IPv6 host in push approval URL.",
            ));
        };
        let host_inner = &after_bracket[..end_bracket];
        let port_part = &after_bracket[end_bracket + 1..];
        let port = if port_part.is_empty() {
            default_port
        } else if let Some(p_str) = port_part.strip_prefix(':') {
            p_str.parse::<u16>().map_err(|_| {
                CoreError::policy(
                    "PUSH_APPROVAL_INVALID_URL",
                    "Invalid port in push approval URL.",
                )
            })?
        } else {
            return Err(CoreError::policy(
                "PUSH_APPROVAL_INVALID_URL",
                "Malformed port in push approval URL.",
            ));
        };
        (host_inner.to_string(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str.parse::<u16>().map_err(|_| {
            CoreError::policy(
                "PUSH_APPROVAL_INVALID_URL",
                "Invalid port in push approval URL.",
            )
        })?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() {
        return Err(CoreError::policy(
            "PUSH_APPROVAL_INVALID_URL",
            "Push approval URL host is empty.",
        ));
    }
    if !use_tls && !is_loopback_host(&host) {
        return Err(CoreError::policy(
            "PUSH_APPROVAL_TLS_REQUIRED",
            format!(
                "Refusing plaintext http:// push approval URL for non-loopback host '{host}'; use https://."
            ),
        ));
    }
    Ok(ParsedPushEndpoint {
        use_tls,
        host,
        port,
        host_header: authority.to_string(),
        request_path: request_path.to_string(),
    })
}

fn build_push_tls_config() -> CoreResult<Arc<ClientConfig>> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let provider = Arc::new(rustls_rustcrypto::provider());
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| CoreError::coded("PUSH_APPROVAL_TLS_FAILED", format!("TLS init failed: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

fn decode_http_chunked(raw: &[u8]) -> CoreResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err(CoreError::coded(
                "PUSH_APPROVAL_HTTP_ERROR",
                "Malformed chunked HTTP response from push relay.",
            ));
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel])
            .map_err(|_| CoreError::coded("PUSH_APPROVAL_HTTP_ERROR", "Non-UTF8 chunk header."))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| CoreError::coded("PUSH_APPROVAL_HTTP_ERROR", "Invalid chunk size."))?;
        pos += rel + 2;
        if chunk_len == 0 {
            return Ok(out);
        }
        if pos + chunk_len + 2 > raw.len() {
            return Err(CoreError::coded(
                "PUSH_APPROVAL_HTTP_ERROR",
                "Truncated chunked HTTP response from push relay.",
            ));
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
    Ok(out)
}

fn send_sync_http_post<S: Read + Write>(
    stream: &mut S,
    endpoint: &ParsedPushEndpoint,
    req: &PushHttpRequest,
) -> CoreResult<PushHttpResponse> {
    let mut head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: agent-android-push/0.4\r\nContent-Length: {}\r\nConnection: close\r\n",
        endpoint.request_path,
        endpoint.host_header,
        req.body.len()
    );
    for (k, v) in &req.headers {
        if k.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0' | b':'))
            || v.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0'))
        {
            return Err(CoreError::policy(
                "PUSH_APPROVAL_INVALID_HEADER",
                format!("Push approval header '{k}' contains disallowed control characters."),
            ));
        }
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");

    stream.write_all(head.as_bytes()).map_err(|e| {
        CoreError::coded(
            "PUSH_APPROVAL_NETWORK_ERROR",
            format!("Push write failed: {e}"),
        )
    })?;
    stream.write_all(&req.body).map_err(|e| {
        CoreError::coded(
            "PUSH_APPROVAL_NETWORK_ERROR",
            format!("Push body write failed: {e}"),
        )
    })?;
    stream.flush().map_err(|e| {
        CoreError::coded(
            "PUSH_APPROVAL_NETWORK_ERROR",
            format!("Push flush failed: {e}"),
        )
    })?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let remaining = MAX_PUSH_RESPONSE_BYTES.saturating_sub(raw.len());
                if remaining == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n.min(remaining)]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && !raw.is_empty() => break,
            Err(e) => {
                return Err(CoreError::coded(
                    "PUSH_APPROVAL_NETWORK_ERROR",
                    format!("Push read failed: {e}"),
                ));
            }
        }
    }

    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err(CoreError::coded(
            "PUSH_APPROVAL_HTTP_ERROR",
            "Malformed HTTP response from push relay.",
        ));
    };
    let head_str = String::from_utf8_lossy(&raw[..hdr_end]);
    let raw_body = &raw[hdr_end + 4..];
    let status = head_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let is_chunked = head_str.lines().any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let body_bytes = if is_chunked {
        decode_http_chunked(raw_body)?
    } else {
        raw_body.to_vec()
    };
    Ok(PushHttpResponse {
        status,
        body: String::from_utf8_lossy(&body_bytes).into_owned(),
    })
}

impl PushHttpTransport for RustlsPushHttpTransport {
    fn post(&self, req: &PushHttpRequest, timeout: Duration) -> CoreResult<PushHttpResponse> {
        let endpoint = parse_push_endpoint(&req.url)?;
        let addr_str = if endpoint.host.contains(':') {
            format!("[{}]:{}", endpoint.host, endpoint.port)
        } else {
            format!("{}:{}", endpoint.host, endpoint.port)
        };
        let addrs: Vec<_> = addr_str
            .to_socket_addrs()
            .map_err(|e| {
                CoreError::coded(
                    "PUSH_APPROVAL_NETWORK_ERROR",
                    format!("Failed to resolve push host '{}': {e}", endpoint.host),
                )
            })?
            .collect();
        let addr = *addrs.first().ok_or_else(|| {
            CoreError::coded(
                "PUSH_APPROVAL_NETWORK_ERROR",
                format!(
                    "No socket address resolved for push host '{}'.",
                    endpoint.host
                ),
            )
        })?;
        let tcp = TcpStream::connect_timeout(&addr, timeout).map_err(|e| {
            CoreError::coded(
                "PUSH_APPROVAL_NETWORK_ERROR",
                format!("Push TCP connect failed: {e}"),
            )
        })?;
        let _ = tcp.set_read_timeout(Some(timeout));
        let _ = tcp.set_write_timeout(Some(timeout));

        if endpoint.use_tls {
            let tls_cfg = build_push_tls_config()?;
            let server_name = ServerName::try_from(endpoint.host.clone()).map_err(|_| {
                CoreError::policy(
                    "PUSH_APPROVAL_INVALID_URL",
                    format!("Invalid TLS server name '{}'.", endpoint.host),
                )
            })?;
            let conn = ClientConnection::new(tls_cfg, server_name).map_err(|e| {
                CoreError::coded(
                    "PUSH_APPROVAL_TLS_FAILED",
                    format!("TLS connect failed: {e}"),
                )
            })?;
            let mut tls_stream = StreamOwned::new(conn, tcp);
            send_sync_http_post(&mut tls_stream, &endpoint, req)
        } else {
            let mut plain = tcp;
            send_sync_http_post(&mut plain, &endpoint, req)
        }
    }
}

/// Configuration for out-of-band push approval notifications.
///
/// Secrets (`token`, `device_key`, `approve_mirror_token`) are wrapped in
/// [`ZeroizingSecret`] and redacted from `Debug` output.
pub struct PushApprovalConfig {
    pub provider: PushProviderKind,
    /// Provider endpoint URL (e.g. `https://ntfy.sh/<topic>`, `https://api.day.app/push`,
    /// Pushcut webhook URL, or custom HTTPS webhook URL).
    pub url: String,
    /// Optional provider credential:
    /// - `ntfy`: Bearer token (`Authorization: Bearer <token>`)
    /// - `pushcut`: `API-Key` header (optional if embedded in URL)
    /// - `webhook_hmac_sha256`: HMAC-SHA256 shared secret (REQUIRED for webhook signing)
    pub token: Option<ZeroizingSecret>,
    /// Bark device key (required when `provider == PushProviderKind::Bark`).
    pub device_key: Option<ZeroizingSecret>,
    /// Optional base URL of the operator's approval UI (e.g. Tailscale Serve / Cloudflare
    /// Tunnel URL `https://host.tailnet.ts.net`), used to build one-tap approve links.
    pub approve_public_url: Option<String>,
    /// Optional reusable mirror bearer token (retained in memory for reference only;
    /// NEVER embedded into push notification links).
    pub approve_mirror_token: Option<ZeroizingSecret>,
    /// HTTP timeout per push attempt.
    pub timeout: Duration,
}

impl Clone for PushApprovalConfig {
    fn clone(&self) -> Self {
        Self {
            provider: self.provider,
            url: self.url.clone(),
            token: self
                .token
                .as_ref()
                .map(|s| ZeroizingSecret::new(s.expose())),
            device_key: self
                .device_key
                .as_ref()
                .map(|s| ZeroizingSecret::new(s.expose())),
            approve_public_url: self.approve_public_url.clone(),
            approve_mirror_token: self
                .approve_mirror_token
                .as_ref()
                .map(|s| ZeroizingSecret::new(s.expose())),
            timeout: self.timeout,
        }
    }
}

impl fmt::Debug for PushApprovalConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PushApprovalConfig")
            .field("provider", &self.provider)
            .field("url", &self.url)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field(
                "device_key",
                &self.device_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("approve_public_url", &self.approve_public_url)
            .field(
                "approve_mirror_token",
                &self.approve_mirror_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("timeout", &self.timeout)
            .finish()
    }
}

fn known_secret_scheme(raw: &str) -> Option<(&str, &str)> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once("://")?;
    let low = scheme.to_ascii_lowercase();
    match low.as_str() {
        "env" | "keychain" | "op" | "bw" | "pass" | "vault" | "memory" | "in_memory" | "fd" => {
            Some((scheme, rest))
        }
        _ => None,
    }
}

fn resolve_optional_secret_handle(
    raw: Option<String>,
    provider: Option<&dyn SecretProvider>,
    env_name: &str,
) -> CoreResult<Option<ZeroizingSecret>> {
    let Some(val) = raw.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let Some((scheme, rest)) = known_secret_scheme(&val) else {
        return Ok(Some(ZeroizingSecret::new(val)));
    };
    let scheme_low = scheme.to_ascii_lowercase();
    if rest.trim().is_empty() {
        return Err(CoreError::policy(
            "INVALID_SECRET_HANDLE",
            format!("{env_name} contains a malformed '{scheme_low}://' secret handle."),
        ));
    }
    let Some(secret_provider) = provider else {
        return Err(CoreError::policy(
            "SECRET_PROVIDER_REQUIRED",
            format!(
                "{env_name} uses a '{scheme_low}://' secret handle; construct PushApprovalConfig via from_env_with_secrets()."
            ),
        ));
    };
    let resolved = if scheme_low == "fd" {
        secret_provider.resolve(&val)?
    } else {
        let target_provider = match scheme_low.as_str() {
            "memory" | "in_memory" => "in_memory",
            "keychain" => "os_keychain",
            other => other,
        };
        secret_provider
            .resolve_via(rest.trim(), target_provider)
            .or_else(|_| secret_provider.resolve_via(rest.trim(), &scheme_low))
            .or_else(|_| secret_provider.resolve(rest.trim()))?
    };
    if resolved.expose().trim().is_empty() {
        return Err(CoreError::policy(
            "SECRET_NOT_FOUND",
            format!("Resolved secret for {env_name} was empty."),
        ));
    }
    Ok(Some(resolved))
}

impl PushApprovalConfig {
    /// Load push approval configuration from `AGENT_ANDROID_PUSH_*` environment variables.
    /// Returns `Ok(None)` when `AGENT_ANDROID_PUSH_PROVIDER` is unset or empty.
    pub fn from_env() -> CoreResult<Option<Self>> {
        Self::from_env_internal(None)
    }

    /// Load push approval configuration from `AGENT_ANDROID_PUSH_*` environment variables,
    /// resolving any secret URI handles (`env://`, `keychain://`, `op://`, `bw://`, `pass://`,
    /// `vault://`, `memory://`, `fd://`) via `secret_provider`.
    pub fn from_env_with_secrets(secret_provider: &dyn SecretProvider) -> CoreResult<Option<Self>> {
        Self::from_env_internal(Some(secret_provider))
    }

    fn from_env_internal(secret_provider: Option<&dyn SecretProvider>) -> CoreResult<Option<Self>> {
        let raw_provider = match std::env::var(PUSH_PROVIDER_ENV) {
            Ok(v) if !v.trim().is_empty() => v,
            _ => return Ok(None),
        };
        let provider = PushProviderKind::from_str_opt(&raw_provider).ok_or_else(|| {
            CoreError::policy(
                "PUSH_APPROVAL_INVALID_CONFIG",
                format!(
                    "Unsupported {PUSH_PROVIDER_ENV}={raw_provider:?}. Expected one of: ntfy, bark, pushcut, webhook_hmac."
                ),
            )
        })?;
        let url = std::env::var(PUSH_URL_ENV)
            .unwrap_or_default()
            .trim()
            .to_string();
        if url.is_empty() {
            return Err(CoreError::policy(
                "PUSH_APPROVAL_INVALID_CONFIG",
                format!("{PUSH_URL_ENV} must be set when {PUSH_PROVIDER_ENV} is configured."),
            ));
        }
        // Validate scheme + TLS requirement immediately on load.
        let _ = parse_push_endpoint(&url)?;

        let token = resolve_optional_secret_handle(
            std::env::var(PUSH_TOKEN_ENV).ok(),
            secret_provider,
            PUSH_TOKEN_ENV,
        )?;
        let device_key = resolve_optional_secret_handle(
            std::env::var(PUSH_DEVICE_KEY_ENV).ok(),
            secret_provider,
            PUSH_DEVICE_KEY_ENV,
        )?;
        let approve_public_url = std::env::var(APPROVE_PUBLIC_URL_ENV)
            .ok()
            .map(|v| v.trim().trim_end_matches('/').to_string())
            .filter(|v| !v.is_empty());
        let approve_mirror_token = resolve_optional_secret_handle(
            std::env::var(APPROVE_MIRROR_TOKEN_ENV).ok(),
            secret_provider,
            APPROVE_MIRROR_TOKEN_ENV,
        )?;

        if provider == PushProviderKind::Bark && device_key.is_none() {
            return Err(CoreError::policy(
                "PUSH_APPROVAL_INVALID_CONFIG",
                format!("{PUSH_DEVICE_KEY_ENV} is required when {PUSH_PROVIDER_ENV}=bark."),
            ));
        }
        if provider == PushProviderKind::WebhookHmacSha256 && token.is_none() {
            return Err(CoreError::policy(
                "PUSH_APPROVAL_INVALID_CONFIG",
                format!(
                    "{PUSH_TOKEN_ENV} (HMAC-SHA256 signing secret) is required when {PUSH_PROVIDER_ENV}=webhook_hmac."
                ),
            ));
        }

        Ok(Some(Self {
            provider,
            url,
            token,
            device_key,
            approve_public_url,
            approve_mirror_token,
            timeout: Duration::from_secs(DEFAULT_PUSH_TIMEOUT_SECS),
        }))
    }

    /// Build the one-tap approval URL for `card_id` if `approve_public_url` is configured.
    ///
    /// Security invariant: NEVER embeds a reusable mirror token into the URL. When a
    /// short-lived single-use `card_grant` is supplied, it is attached strictly in the URL
    /// fragment (`#grant=<urlenc>`) so it is never sent in HTTP `Referer` headers or server
    /// access logs.
    pub fn build_approve_url(&self, card_id: &str, card_grant: Option<&str>) -> Option<String> {
        let base = self.approve_public_url.as_deref()?.trim_end_matches('/');
        if base.is_empty() {
            return None;
        }
        let mut url = format!("{base}/approve/{}", url_encode_component(card_id));
        if let Some(grant) = card_grant.map(str::trim).filter(|g| !g.is_empty()) {
            url.push_str("#grant=");
            url.push_str(&url_encode_component(grant));
        }
        Some(url)
    }
}

fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Scrub PII/secrets/OTP tokens from outbound push text, collapse whitespace, and bound length.
pub fn sanitize_push_text(raw: &str, max_chars: usize) -> String {
    let (step1, _) = redact_text_fast(raw, false);
    let step2 = redact_trajectory_text(&step1);
    let collapsed: String = step2.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (idx, ch) in collapsed.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

/// Pure-Rust RFC 2104 HMAC-SHA256 helper (zero external crypto crates).
fn hmac_sha256_raw(secret: &[u8], body: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if secret.len() > 64 {
        block[..32].copy_from_slice(&Sha256::digest(secret));
    } else {
        block[..secret.len()].copy_from_slice(secret);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= block[i];
        opad[i] ^= block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(body);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let out: [u8; 32] = outer.finalize().into();

    for b in block
        .iter_mut()
        .chain(ipad.iter_mut())
        .chain(opad.iter_mut())
    {
        *b = 0;
    }
    std::hint::black_box(&block);
    out
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Compute lowercase hex HMAC-SHA256 of `body` with `secret` (`X-Agent-Android-Signature: sha256=<hex>`).
pub fn compute_webhook_hmac_sha256(secret: &[u8], body: &[u8]) -> String {
    let mac = hmac_sha256_raw(secret, body);
    hex_encode_lower(&mac)
}

/// Verify an `X-Agent-Android-Signature` header (`sha256=<hex>` or bare `<hex>`) in constant time.
pub fn verify_webhook_hmac_sha256(secret: &[u8], body: &[u8], signature_header: &str) -> bool {
    let hex_sig = signature_header
        .trim()
        .strip_prefix("sha256=")
        .unwrap_or(signature_header.trim())
        .to_ascii_lowercase();
    if hex_sig.len() != 64 {
        return false;
    }
    let expected = compute_webhook_hmac_sha256(secret, body);
    constant_time_eq_bytes(expected.as_bytes(), hex_sig.as_bytes())
}

/// Out-of-band push approval dispatcher.
#[derive(Debug, Clone)]
pub struct PushApprovalNotifier {
    config: PushApprovalConfig,
    transport: Arc<dyn PushHttpTransport>,
}

impl PushApprovalNotifier {
    pub fn new(config: PushApprovalConfig) -> Self {
        Self {
            config,
            transport: Arc::new(RustlsPushHttpTransport),
        }
    }

    pub fn with_transport(
        config: PushApprovalConfig,
        transport: Arc<dyn PushHttpTransport>,
    ) -> Self {
        Self { config, transport }
    }

    pub fn from_env() -> CoreResult<Option<Self>> {
        Ok(PushApprovalConfig::from_env()?.map(Self::new))
    }

    pub fn from_env_with_secrets(secret_provider: &dyn SecretProvider) -> CoreResult<Option<Self>> {
        Ok(PushApprovalConfig::from_env_with_secrets(secret_provider)?.map(Self::new))
    }

    pub fn config(&self) -> &PushApprovalConfig {
        &self.config
    }

    /// Build the exact outbound HTTP request for `card` without sending it.
    pub fn build_request(&self, card: &ApprovalCard) -> CoreResult<PushHttpRequest> {
        self.build_request_with_grant(card, None)
    }

    /// Build the exact outbound HTTP request for `card`, attaching an optional
    /// single-use short-lived `card_grant` in the approval link fragment (`#grant=`).
    pub fn build_request_with_grant(
        &self,
        card: &ApprovalCard,
        card_grant: Option<&str>,
    ) -> CoreResult<PushHttpRequest> {
        let ttl_secs = card
            .expires_at_ms
            .saturating_sub(card.created_at_ms)
            .div_ceil(1000);
        let safe_tool = sanitize_push_text(&card.binding.tool, 48);
        let safe_summary = sanitize_push_text(&card.summary, MAX_PUSH_BODY_CHARS);
        let title = sanitize_push_text(&format!("Approve {safe_tool} ({ttl_secs}s)"), 80);
        let digest_prefix: String = card.binding_digest.chars().take(12).collect();
        let body_text = if safe_summary.is_empty() {
            format!("Action: {safe_tool} | digest:{digest_prefix} | expires in {ttl_secs}s")
        } else {
            format!("{safe_summary} [digest:{digest_prefix}]")
        };
        let approve_url = self.config.build_approve_url(&card.card_id, card_grant);

        match self.config.provider {
            PushProviderKind::Ntfy => {
                let mut headers = vec![
                    (
                        "Content-Type".to_string(),
                        "text/plain; charset=utf-8".to_string(),
                    ),
                    ("Title".to_string(), title),
                    ("Priority".to_string(), "high".to_string()),
                    ("Tags".to_string(), "android,lock".to_string()),
                ];
                if let Some(ref tok) = self.config.token {
                    headers.push((
                        "Authorization".to_string(),
                        format!("Bearer {}", tok.expose()),
                    ));
                }
                if let Some(ref url) = approve_url {
                    headers.push(("Click".to_string(), url.clone()));
                    headers.push(("Actions".to_string(), format!("view, Open Approval, {url}")));
                }
                Ok(PushHttpRequest {
                    url: self.config.url.clone(),
                    headers,
                    body: body_text.into_bytes(),
                })
            }
            PushProviderKind::Bark => {
                let device_key = self.config.device_key.as_ref().ok_or_else(|| {
                    CoreError::policy(
                        "PUSH_APPROVAL_INVALID_CONFIG",
                        "Bark provider requires device_key.",
                    )
                })?;
                let mut payload = json!({
                    "device_key": device_key.expose(),
                    "title": title,
                    "body": body_text,
                    "group": "agent-android",
                    "level": "timeSensitive",
                });
                if let Some(ref url) = approve_url {
                    payload["url"] = Value::String(url.clone());
                }
                let body = serde_json::to_vec(&payload)?;
                let mut headers =
                    vec![("Content-Type".to_string(), "application/json".to_string())];
                if let Some(ref tok) = self.config.token {
                    headers.push((
                        "Authorization".to_string(),
                        format!("Bearer {}", tok.expose()),
                    ));
                }
                Ok(PushHttpRequest {
                    url: self.config.url.clone(),
                    headers,
                    body,
                })
            }
            PushProviderKind::Pushcut => {
                let mut payload = json!({
                    "title": title,
                    "text": body_text,
                });
                if let Some(ref url) = approve_url {
                    payload["defaultAction"] = json!({
                        "name": "Review & Approve",
                        "url": url,
                    });
                }
                let body = serde_json::to_vec(&payload)?;
                let mut headers =
                    vec![("Content-Type".to_string(), "application/json".to_string())];
                if let Some(ref tok) = self.config.token {
                    headers.push(("API-Key".to_string(), tok.expose().to_string()));
                }
                Ok(PushHttpRequest {
                    url: self.config.url.clone(),
                    headers,
                    body,
                })
            }
            PushProviderKind::WebhookHmacSha256 => {
                let secret = self.config.token.as_ref().ok_or_else(|| {
                    CoreError::policy(
                        "PUSH_APPROVAL_INVALID_CONFIG",
                        "WebhookHmacSha256 provider requires an HMAC signing token.",
                    )
                })?;
                let mut payload = json!({
                    "event": "approval.requested",
                    "platform": "android",
                    "card_id": card.card_id,
                    "tool": safe_tool,
                    "summary": safe_summary,
                    "binding_digest": card.binding_digest,
                    "created_at_ms": card.created_at_ms,
                    "expires_at_ms": card.expires_at_ms,
                    "requires_passkey": card.requires_passkey,
                });
                if let Some(ref url) = approve_url {
                    payload["approve_url"] = Value::String(url.clone());
                }
                let body = serde_json::to_vec(&payload)?;
                let sig = compute_webhook_hmac_sha256(secret.expose_bytes(), &body);
                let headers = vec![
                    ("Content-Type".to_string(), "application/json".to_string()),
                    (
                        "X-Agent-Android-Event".to_string(),
                        "approval.requested".to_string(),
                    ),
                    ("X-Agent-Android-Delivery".to_string(), card.card_id.clone()),
                    (
                        "X-Agent-Android-Signature".to_string(),
                        format!("sha256={sig}"),
                    ),
                ];
                Ok(PushHttpRequest {
                    url: self.config.url.clone(),
                    headers,
                    body,
                })
            }
        }
    }

    /// Synchronously send the push approval card and check for 2xx HTTP status.
    pub fn notify_card(&self, card: &ApprovalCard) -> CoreResult<PushHttpResponse> {
        self.notify_card_with_grant(card, None)
    }

    /// Synchronously send the push approval card with an optional short-lived single-use grant.
    pub fn notify_card_with_grant(
        &self,
        card: &ApprovalCard,
        card_grant: Option<&str>,
    ) -> CoreResult<PushHttpResponse> {
        let req = self.build_request_with_grant(card, card_grant)?;
        let resp = self.transport.post(&req, self.config.timeout)?;
        if !(200..300).contains(&resp.status) {
            return Err(CoreError::coded(
                "PUSH_APPROVAL_HTTP_ERROR",
                format!(
                    "Push provider '{}' returned HTTP {} for card {}.",
                    self.config.provider.as_str(),
                    resp.status,
                    card.card_id
                ),
            ));
        }
        Ok(resp)
    }

    /// Best-effort asynchronous dispatch on a detached OS thread so approval card creation
    /// never blocks the daemon/MCP loop on network latency.
    pub fn notify_card_best_effort(&self, card: ApprovalCard) {
        self.notify_card_with_grant_best_effort(card, None);
    }

    /// Best-effort asynchronous dispatch with an optional short-lived single-use card grant.
    pub fn notify_card_with_grant_best_effort(
        &self,
        card: ApprovalCard,
        card_grant: Option<String>,
    ) {
        let notifier = self.clone();
        let _ = std::thread::Builder::new()
            .name("android-push-approval".into())
            .spawn(move || {
                if let Err(err) = notifier.notify_card_with_grant(&card, card_grant.as_deref()) {
                    tracing::warn!(
                        card_id = %card.card_id,
                        provider = %notifier.config.provider.as_str(),
                        error = %err,
                        "Best-effort push approval notification failed"
                    );
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::{ApprovalBinding, ApprovalCardStatus};
    use crate::secrets::InMemorySecretProvider;
    use std::sync::Mutex;

    #[derive(Debug, Default)]
    struct MockPushTransport {
        requests: Mutex<Vec<PushHttpRequest>>,
        status: u16,
    }

    impl MockPushTransport {
        fn ok() -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                status: 200,
            })
        }

        fn with_status(status: u16) -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                status,
            })
        }
    }

    impl PushHttpTransport for MockPushTransport {
        fn post(&self, req: &PushHttpRequest, _timeout: Duration) -> CoreResult<PushHttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            Ok(PushHttpResponse {
                status: self.status,
                body: "{\"ok\":true}".into(),
            })
        }
    }

    fn sample_card(summary: &str) -> ApprovalCard {
        let binding = ApprovalBinding::new(
            "sess-1",
            "emulator-5554",
            "lease-1",
            "tap",
            &json!({"ref": "@e7", "label": "Confirm"}),
        );
        let digest = binding.compute_digest();
        ApprovalCard {
            card_id: "card-abc-123".into(),
            binding,
            binding_digest: digest,
            summary: summary.into(),
            created_at_ms: 1_700_000_000_000,
            expires_at_ms: 1_700_000_060_000,
            status: ApprovalCardStatus::Pending,
            decision: None,
            decided_by: None,
            decided_at_ms: None,
            approval_token: None,
            requires_passkey: false,
            passkey_challenge_id: None,
        }
    }

    #[test]
    fn ntfy_request_formats_headers_and_single_use_grant_fragment() {
        let cfg = PushApprovalConfig {
            provider: PushProviderKind::Ntfy,
            url: "https://ntfy.example.test/android-ops".into(),
            token: Some(ZeroizingSecret::new("demo-ntfy-value")),
            device_key: None,
            approve_public_url: Some("https://ops.example.test/".into()),
            approve_mirror_token: Some(ZeroizingSecret::new("reusable-mirror-should-not-leak")),
            timeout: Duration::from_secs(3),
        };
        let transport = MockPushTransport::ok();
        let notifier = PushApprovalNotifier::with_transport(cfg, transport.clone());
        let card = sample_card("Tap confirm checkout button");
        let resp = notifier
            .notify_card_with_grant(&card, Some("cgr_demo_single_use_grant"))
            .unwrap();
        assert_eq!(resp.status, 200);

        let sent = transport.requests.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let req = &sent[0];
        assert_eq!(req.url, "https://ntfy.example.test/android-ops");
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "Authorization" && v == "Bearer demo-ntfy-value")
        );
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "Tags" && v == "android,lock")
        );
        let click = req
            .headers
            .iter()
            .find(|(k, _)| k == "Click")
            .map(|(_, v)| v.as_str())
            .expect("Click header");
        assert_eq!(
            click,
            "https://ops.example.test/approve/card-abc-123#grant=cgr_demo_single_use_grant"
        );
        assert!(!click.contains("reusable-mirror-should-not-leak"));
    }

    #[test]
    fn webhook_hmac_sha256_signs_and_verifies_exact_body() {
        let cfg = PushApprovalConfig {
            provider: PushProviderKind::WebhookHmacSha256,
            url: "https://hooks.example.test/approvals".into(),
            token: Some(ZeroizingSecret::new("demo-webhook-signing-value")),
            device_key: None,
            approve_public_url: None,
            approve_mirror_token: None,
            timeout: Duration::from_secs(3),
        };
        let notifier = PushApprovalNotifier::with_transport(cfg, MockPushTransport::ok());
        let card = sample_card("Delete draft message");
        let req = notifier.build_request(&card).unwrap();
        let sig = req
            .headers
            .iter()
            .find(|(k, _)| k == "X-Agent-Android-Signature")
            .map(|(_, v)| v.clone())
            .expect("signature header");
        assert!(sig.starts_with("sha256="));
        assert!(verify_webhook_hmac_sha256(
            b"demo-webhook-signing-value",
            &req.body,
            &sig
        ));
        assert!(!verify_webhook_hmac_sha256(
            b"wrong-signing-value",
            &req.body,
            &sig
        ));
        let mut tampered = req.body.clone();
        tampered.push(b' ');
        assert!(!verify_webhook_hmac_sha256(
            b"demo-webhook-signing-value",
            &tampered,
            &sig
        ));
    }

    #[test]
    fn bark_and_pushcut_requests_populate_provider_payloads() {
        let card = sample_card("Confirm transfer");

        let bark_cfg = PushApprovalConfig {
            provider: PushProviderKind::Bark,
            url: "https://api.day.app/push".into(),
            token: None,
            device_key: Some(ZeroizingSecret::new("demo-bark-device")),
            approve_public_url: Some("https://ops.example.test".into()),
            approve_mirror_token: None,
            timeout: Duration::from_secs(3),
        };
        let bark_req = PushApprovalNotifier::new(bark_cfg)
            .build_request(&card)
            .unwrap();
        let bark_json: Value = serde_json::from_slice(&bark_req.body).unwrap();
        assert_eq!(bark_json["device_key"], "demo-bark-device");
        assert_eq!(bark_json["group"], "agent-android");
        assert_eq!(bark_json["level"], "timeSensitive");
        assert_eq!(
            bark_json["url"],
            "https://ops.example.test/approve/card-abc-123"
        );

        let pc_cfg = PushApprovalConfig {
            provider: PushProviderKind::Pushcut,
            url: "https://api.pushcut.io/demo/notifications/approve".into(),
            token: Some(ZeroizingSecret::new("demo-pushcut-key")),
            device_key: None,
            approve_public_url: Some("https://ops.example.test".into()),
            approve_mirror_token: None,
            timeout: Duration::from_secs(3),
        };
        let pc_req = PushApprovalNotifier::new(pc_cfg)
            .build_request(&card)
            .unwrap();
        assert!(
            pc_req
                .headers
                .iter()
                .any(|(k, v)| k == "API-Key" && v == "demo-pushcut-key")
        );
        let pc_json: Value = serde_json::from_slice(&pc_req.body).unwrap();
        assert_eq!(
            pc_json["defaultAction"]["url"],
            "https://ops.example.test/approve/card-abc-123"
        );
    }

    #[test]
    fn sanitize_push_text_redacts_pii_and_debug_redacts_config_secrets() {
        let scrubbed = sanitize_push_text(
            "Verify email alice@example.com and phone 010-1234-5678 before tap",
            120,
        );
        assert!(!scrubbed.contains("alice@example.com"));
        assert!(!scrubbed.contains("010-1234-5678"));

        let cfg = PushApprovalConfig {
            provider: PushProviderKind::WebhookHmacSha256,
            url: "https://hooks.example.test/ops".into(),
            token: Some(ZeroizingSecret::new("demo-private-value-001")),
            device_key: Some(ZeroizingSecret::new("demo-device-value-002")),
            approve_public_url: None,
            approve_mirror_token: Some(ZeroizingSecret::new("demo-mirror-value-003")),
            timeout: Duration::from_secs(3),
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("demo-private-value-001"));
        assert!(!dbg.contains("demo-device-value-002"));
        assert!(!dbg.contains("demo-mirror-value-003"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn tls_required_for_non_loopback_http_and_non_2xx_returns_error() {
        let err = parse_push_endpoint("http://hooks.example.test/approvals").unwrap_err();
        assert_eq!(err.code(), "PUSH_APPROVAL_TLS_REQUIRED");

        // Loopback plain HTTP is permitted for local relay / unit tests.
        let ok = parse_push_endpoint("http://127.0.0.1:8080/ntfy").unwrap();
        assert!(!ok.use_tls);
        assert_eq!(ok.port, 8080);

        let cfg = PushApprovalConfig {
            provider: PushProviderKind::Ntfy,
            url: "https://ntfy.example.test/ops".into(),
            token: None,
            device_key: None,
            approve_public_url: None,
            approve_mirror_token: None,
            timeout: Duration::from_secs(2),
        };
        let notifier =
            PushApprovalNotifier::with_transport(cfg, MockPushTransport::with_status(503));
        let err = notifier
            .notify_card(&sample_card("Approve tap"))
            .unwrap_err();
        assert_eq!(err.code(), "PUSH_APPROVAL_HTTP_ERROR");
    }

    #[test]
    fn secret_handle_resolution_supports_in_memory_provider_and_rejects_malformed() {
        let mem = InMemorySecretProvider::new();
        mem.insert("push_demo_alias", "resolved-demo-value")
            .unwrap();
        let resolved = resolve_optional_secret_handle(
            Some("memory://push_demo_alias".into()),
            Some(&mem),
            PUSH_TOKEN_ENV,
        )
        .unwrap()
        .expect("resolved secret");
        assert_eq!(resolved.expose(), "resolved-demo-value");

        let malformed =
            resolve_optional_secret_handle(Some("keychain://".into()), Some(&mem), PUSH_TOKEN_ENV)
                .unwrap_err();
        assert_eq!(malformed.code(), "INVALID_SECRET_HANDLE");
    }
}
