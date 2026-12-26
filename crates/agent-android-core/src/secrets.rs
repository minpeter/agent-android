//! Zero-Touch `SecretProvider` for non-auth, non-financial scoped alias injection.
//!
//! Resolves secret aliases on the host side into [`ZeroizingSecret`] (never serialized,
//! redacted in `Debug`, zeroized with `black_box` + `compiler_fence` on `Drop`), while
//! strictly enforcing [`SecretAccessScope`] against OS auth/keyguard/biometric/SystemUI
//! surfaces and any user-configured `blocked_prefixes` (`BLOCKED_SENSITIVE_APP`, see
//! `SECURITY.md`).

use std::collections::{HashMap, HashSet};
use std::fmt;
#[cfg(unix)]
use std::io::Read;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{Ordering, compiler_fence};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{CoreError, CoreResult};
use crate::policy::DEFAULT_BLOCKED_PACKAGE_PREFIXES;

/// Environment variable pointing to operator-owned `secret_bindings.toml`.
pub const SECRET_BINDINGS_CONFIG_ENV: &str = "AGENT_ANDROID_SECRET_BINDINGS";

/// Maximum secret byte size accepted from an `fd://<N>` handle (64 KiB).
#[cfg(unix)]
const MAX_FD_SECRET_BYTES: usize = 64 * 1024;

/// System OS lockscreen/keyguard/biometric surfaces that are ALWAYS blocked for secret injection,
/// even if a caller passes an empty `blocked_prefixes` slice (see `SECURITY.md`).
/// Arbitrary user/financial apps are NOT hardcoded here; app-level blocks are user opt-in via `blocked_prefixes`.
const ALWAYS_BLOCKED_AUTH_PACKAGES: &[&str] = &[
    "com.android.systemui",
    "com.android.keyguard",
    "com.android.biometrics",
    "com.samsung.android.biometrics",
    "com.android.settings.biometrics",
];

const ALLOWLISTED_VAULT_CLIS: &[&str] = &["op", "bw", "pass", "vault"];

/// Scrub all bytes in `buf` (including spare allocated capacity when possible without reallocating)
/// using safe Rust (`#![forbid(unsafe_code)]`) with `std::hint::black_box` and a `SeqCst` compiler
/// fence to inhibit dead-store elimination.
fn scrub_byte_buffer(buf: &mut Vec<u8>) {
    let cap = buf.capacity();
    for b in buf.iter_mut() {
        *b = 0;
        std::hint::black_box(&*b);
    }
    if cap > buf.len() {
        buf.resize(cap, 0);
        for b in buf.iter_mut() {
            *b = 0;
            std::hint::black_box(&*b);
        }
    }
    compiler_fence(Ordering::SeqCst);
    std::hint::black_box(buf.as_slice());
}

/// Heap-allocated UTF-8 secret buffer zeroized on `Drop` using `black_box` + `compiler_fence`
/// without any `unsafe` code. Intentionally does NOT implement `Serialize`, and redacts both
/// `Debug` and `Display` output.
pub struct ZeroizingSecret {
    bytes: Vec<u8>,
}

impl ZeroizingSecret {
    /// Wrap a resolved secret string for safe, zeroizing lifetime management.
    pub fn new(secret: impl Into<String>) -> Self {
        Self {
            bytes: secret.into().into_bytes(),
        }
    }

    /// Wrap a UTF-8 byte buffer, scrubbing the input buffer on error so invalid bytes do not linger.
    pub fn from_utf8_bytes(mut bytes: Vec<u8>) -> CoreResult<Self> {
        if std::str::from_utf8(&bytes).is_err() {
            scrub_byte_buffer(&mut bytes);
            bytes.clear();
            return Err(CoreError::policy(
                "SECRET_DENIED",
                "Resolved secret bytes are not valid UTF-8.",
            ));
        }
        Ok(Self { bytes })
    }

    /// Explicitly expose the secret bytes as `&str` at the moment of device injection.
    pub fn expose(&self) -> &str {
        // Invariant: `self.bytes` is always constructed from valid UTF-8 or cleared to empty.
        std::str::from_utf8(&self.bytes).unwrap_or("")
    }

    /// Explicitly expose the raw UTF-8 secret bytes.
    pub fn expose_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Secret byte length.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Unicode scalar (`char`) count of the secret (safe to record in audit metadata).
    pub fn char_len(&self) -> usize {
        self.expose().chars().count()
    }

    /// Whether the secret is empty.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Immediately overwrite the underlying byte buffer with zeros and clear its length.
    pub fn zeroize_now(&mut self) {
        scrub_byte_buffer(&mut self.bytes);
        self.bytes.clear();
    }
}

impl fmt::Debug for ZeroizingSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ZeroizingSecret([REDACTED])")
    }
}

impl fmt::Display for ZeroizingSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl PartialEq for ZeroizingSecret {
    fn eq(&self, other: &Self) -> bool {
        let a = self.bytes.as_slice();
        let b = other.bytes.as_slice();
        if a.len() != b.len() {
            return false;
        }
        let mut diff = 0u8;
        for (&x, &y) in a.iter().zip(b.iter()) {
            diff |= x ^ y;
        }
        std::hint::black_box(diff) == 0
    }
}

impl Eq for ZeroizingSecret {}

impl Drop for ZeroizingSecret {
    fn drop(&mut self) {
        self.zeroize_now();
    }
}

/// Structured, safe-to-log audit metadata for secret resolution/injection events.
///
/// Intentionally stores ONLY non-sensitive metadata (`alias`, `provider`, `char_len`, `byte_len`,
/// optional `package`) and NEVER carries raw secret bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretAuditMetadata {
    pub alias: String,
    pub provider: String,
    pub char_len: usize,
    pub byte_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package: Option<String>,
    pub redacted: bool,
}

impl SecretAuditMetadata {
    /// Construct safe audit metadata from a resolved [`ZeroizingSecret`] without retaining any
    /// secret bytes.
    pub fn from_secret(
        alias: impl Into<String>,
        provider: impl Into<String>,
        secret: &ZeroizingSecret,
        package: Option<String>,
    ) -> Self {
        Self {
            alias: alias.into(),
            provider: provider.into(),
            char_len: secret.char_len(),
            byte_len: secret.len(),
            package: package
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty()),
            redacted: true,
        }
    }

    /// Render as a redacted JSON object suitable for `audit.jsonl` or structured responses.
    pub fn to_audit_json(&self) -> Value {
        json!({
            "alias": self.alias,
            "provider": self.provider,
            "char_len": self.char_len,
            "byte_len": self.byte_len,
            "package": self.package,
            "redacted": self.redacted,
        })
    }
}

/// Reference to a secret by alias (and optional provider name) without carrying raw secret data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretHandle {
    pub alias: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

/// Package allowlist / non-sensitive scope constraining where a secret alias may be injected.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretAccessScope {
    #[serde(default)]
    pub allowed_packages: Vec<String>,
    #[serde(default)]
    pub allow_any_non_sensitive: bool,
}

impl SecretAccessScope {
    fn match_blocked_package(fg_lower: &str, blocked_prefixes: &[String]) -> Option<String> {
        blocked_prefixes
            .iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .find(|p| !p.is_empty() && fg_lower.starts_with(p.as_str()))
            .or_else(|| {
                DEFAULT_BLOCKED_PACKAGE_PREFIXES
                    .iter()
                    .find(|p| fg_lower.starts_with(*p))
                    .map(|p| (*p).to_string())
            })
            .or_else(|| {
                ALWAYS_BLOCKED_AUTH_PACKAGES
                    .iter()
                    .find(|p| fg_lower.starts_with(*p))
                    .map(|p| (*p).to_string())
            })
    }

    /// Returns `true` when `fg_package` matches an explicit entry in [`Self::allowed_packages`].
    pub fn is_explicitly_allowlisted(&self, fg_package: &str) -> bool {
        let fg = fg_package.trim().to_ascii_lowercase();
        if fg.is_empty() {
            return false;
        }
        self.allowed_packages.iter().any(|allowed| {
            let pat = allowed.trim().to_ascii_lowercase();
            if pat.is_empty() {
                return false;
            }
            if pat.ends_with('.') {
                fg.starts_with(&pat)
            } else {
                fg == pat
            }
        })
    }

    /// Validate that `fg_package` is permitted for secret injection.
    ///
    /// Always refuses OS auth, keyguard, biometric, and SystemUI packages as well as any
    /// user-configured `blocked_prefixes` (plus [`DEFAULT_BLOCKED_PACKAGE_PREFIXES`]) with
    /// `BLOCKED_SENSITIVE_APP` (see `SECURITY.md`), and enforces `allowed_packages` /
    /// `allow_any_non_sensitive` with `SECRET_SCOPE_DENIED`.
    pub fn validate_package(
        &self,
        fg_package: &str,
        blocked_prefixes: &[String],
    ) -> CoreResult<()> {
        let fg = fg_package.trim().to_ascii_lowercase();
        if fg.is_empty() {
            return Err(CoreError::policy_with_details(
                "SECRET_SCOPE_DENIED",
                "Cannot inject secret when foreground package is unknown.",
                json!({ "foreground_package": fg_package }),
            ));
        }

        if let Some(matched) = Self::match_blocked_package(&fg, blocked_prefixes) {
            return Err(CoreError::policy_with_details(
                "BLOCKED_SENSITIVE_APP",
                format!(
                    "Secret injection is strictly forbidden inside sensitive/auth package '{fg_package}' (matched '{matched}')."
                ),
                json!({
                    "foreground_package": fg_package,
                    "matched_prefix": matched,
                }),
            ));
        }

        if !self.allowed_packages.is_empty() {
            if !self.is_explicitly_allowlisted(&fg) {
                return Err(CoreError::policy_with_details(
                    "SECRET_SCOPE_DENIED",
                    format!(
                        "Foreground package '{fg_package}' is outside SecretAccessScope.allowed_packages."
                    ),
                    json!({
                        "foreground_package": fg_package,
                        "allowed_packages": self.allowed_packages,
                    }),
                ));
            }
            return Ok(());
        }

        if !self.allow_any_non_sensitive {
            return Err(CoreError::policy_with_details(
                "SECRET_SCOPE_DENIED",
                format!(
                    "SecretAccessScope denies '{fg_package}': specify allowed_packages or set allow_any_non_sensitive=true."
                ),
                json!({ "foreground_package": fg_package }),
            ));
        }

        Ok(())
    }

    /// Validate foreground package, co-visible (split-screen/overlay) packages, and `FLAG_SECURE`
    /// screen protection before allowing secret injection.
    ///
    /// - Sensitive/financial/auth packages (foreground OR visible) are ALWAYS refused with
    ///   `BLOCKED_SENSITIVE_APP`, even if present in `allowed_packages`.
    /// - `FLAG_SECURE` windows are refused fail-closed with `SECURE_WINDOW_ACTIVE` unless
    ///   `allow_flag_secure_for_allowlisted` is explicitly `true` AND `fg_package` is explicitly
    ///   listed in `allowed_packages` (never via `allow_any_non_sensitive` alone).
    pub fn validate_screen(
        &self,
        fg_package: &str,
        visible_packages: &[String],
        flag_secure: bool,
        blocked_prefixes: &[String],
        allow_flag_secure_for_allowlisted: bool,
    ) -> CoreResult<()> {
        self.validate_package(fg_package, blocked_prefixes)?;
        for vis in visible_packages {
            let v = vis.trim().to_ascii_lowercase();
            if v.is_empty() {
                continue;
            }
            if let Some(matched) = Self::match_blocked_package(&v, blocked_prefixes) {
                return Err(CoreError::policy_with_details(
                    "BLOCKED_SENSITIVE_APP",
                    format!(
                        "Secret injection is strictly forbidden while sensitive/auth package '{vis}' is visible (matched '{matched}')."
                    ),
                    json!({
                        "foreground_package": fg_package,
                        "visible_package": vis,
                        "matched_prefix": matched,
                    }),
                ));
            }
        }
        if flag_secure
            && !(allow_flag_secure_for_allowlisted && self.is_explicitly_allowlisted(fg_package))
        {
            return Err(CoreError::policy_with_details(
                "SECURE_WINDOW_ACTIVE",
                format!(
                    "Refusing secret injection into FLAG_SECURE window for '{fg_package}'; hand authentication screens to the human owner."
                ),
                json!({
                    "foreground_package": fg_package,
                    "flag_secure": true,
                }),
            ));
        }
        Ok(())
    }

    /// Strict fail-closed screen check refusing all `FLAG_SECURE` windows and sensitive packages.
    pub fn validate_injection_screen(
        &self,
        fg_package: &str,
        flag_secure: bool,
        blocked_prefixes: &[String],
    ) -> CoreResult<()> {
        self.validate_screen(fg_package, &[], flag_secure, blocked_prefixes, false)
    }

    /// Verify that the targeted UI element is a secure/password/OTP field (preventing secret
    /// injection into ordinary chat/search/note text boxes unless explicitly overridden by
    /// operator approval).
    pub fn validate_target_field(
        &self,
        field: &TargetFieldMetadata,
        allow_non_secure_override: bool,
    ) -> CoreResult<()> {
        if allow_non_secure_override || field.is_secure_input() {
            return Ok(());
        }
        Err(CoreError::policy_with_details(
            "INSECURE_SECRET_TARGET",
            "Refusing fill_secret into a non-secure/non-password field; target a password/OTP input or supply explicit operator approval.",
            json!({
                "password": field.password,
                "editable": field.editable,
                "class_name": field.class_name,
                "resource_id": field.resource_id,
            }),
        ))
    }
}

/// AX/UI metadata describing the field targeted by `fill_secret`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetFieldMetadata {
    pub password: bool,
    pub editable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_desc: Option<String>,
}

impl TargetFieldMetadata {
    /// Returns `true` when the target field is explicitly marked as a password/PIN/OTP/secure field.
    pub fn is_secure_input(&self) -> bool {
        if self.password {
            return true;
        }
        let class_l = self
            .class_name
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        if class_l.contains("securetext") || class_l.contains("password") {
            return true;
        }
        if !self.editable {
            return false;
        }
        for field in [&self.resource_id, &self.hint, &self.content_desc] {
            let text = field.as_deref().unwrap_or("").to_ascii_lowercase();
            if text.contains("password")
                || text.contains("passwd")
                || text.contains("passcode")
                || text.contains("otp")
                || text.contains("onetimecode")
                || text.contains("one_time_code")
                || text.contains("2fa")
                || text.contains("totp")
                || text.contains("pin_input")
                || text.contains("비밀번호")
                || text.contains("인증번호")
            {
                return true;
            }
        }
        false
    }
}

/// Operator-owned binding constraining which packages a specific secret alias may be injected into.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretBindingRule {
    pub alias: String,
    #[serde(default)]
    pub allowed_packages: Vec<String>,
    #[serde(default = "default_true_bool")]
    pub require_secure_field: bool,
}

const fn default_true_bool() -> bool {
    true
}

/// Operator-owned secret handle-to-app policy (`<config_dir>/secret_bindings.toml`).
///
/// Prevents a prompt-injected agent from self-supplying arbitrary `allowed_packages` (e.g.
/// Messages or Notes) to exfiltrate a bound secret alias.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SecretBindingsPolicy {
    rules: HashMap<String, SecretBindingRule>,
}

impl SecretBindingsPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_rule(&mut self, rule: SecretBindingRule) {
        self.rules
            .insert(rule.alias.trim().to_ascii_lowercase(), rule);
    }

    pub fn rule_for(&self, alias: &str) -> Option<&SecretBindingRule> {
        self.rules.get(&alias.trim().to_ascii_lowercase())
    }

    /// Parse a minimal operator-owned TOML policy file:
    /// ```toml
    /// [bindings.demo_login]
    /// allowed_packages = ["com.example.shop"]
    /// require_secure_field = true
    /// ```
    pub fn from_toml_str(raw: &str) -> CoreResult<Self> {
        let mut policy = Self::default();
        let mut cur_alias: Option<String> = None;
        let mut cur_pkgs: Vec<String> = Vec::new();
        let mut cur_req_secure = true;

        let flush = |pol: &mut Self,
                     alias: &mut Option<String>,
                     pkgs: &mut Vec<String>,
                     req_sec: &mut bool| {
            if let Some(a) = alias.take() {
                pol.insert_rule(SecretBindingRule {
                    alias: a,
                    allowed_packages: std::mem::take(pkgs),
                    require_secure_field: *req_sec,
                });
                *req_sec = true;
            }
        };

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                flush(
                    &mut policy,
                    &mut cur_alias,
                    &mut cur_pkgs,
                    &mut cur_req_secure,
                );
                let header = trimmed[1..trimmed.len() - 1].trim();
                let alias_part = header
                    .strip_prefix("bindings.")
                    .unwrap_or(header)
                    .trim()
                    .trim_matches('"')
                    .trim_matches('\'');
                if !alias_part.is_empty() {
                    cur_alias = Some(alias_part.to_string());
                }
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            if cur_alias.is_none() {
                continue;
            }
            match key {
                "allowed_packages" => {
                    if let Ok(parsed) = serde_json::from_str::<Vec<String>>(val) {
                        cur_pkgs = parsed;
                    } else if val.starts_with('[') && val.ends_with(']') {
                        cur_pkgs = val[1..val.len() - 1]
                            .split(',')
                            .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                    }
                }
                "require_secure_field" => {
                    let low = val.trim_matches('"').to_ascii_lowercase();
                    cur_req_secure = !matches!(low.as_str(), "false" | "0" | "no");
                }
                _ => {}
            }
        }
        flush(
            &mut policy,
            &mut cur_alias,
            &mut cur_pkgs,
            &mut cur_req_secure,
        );
        Ok(policy)
    }

    pub fn load_from_toml(path: &Path) -> CoreResult<Self> {
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && meta.file_type().is_symlink()
        {
            return Err(CoreError::policy(
                "SECRET_DENIED",
                format!("Refusing symlink secret_bindings.toml: {}", path.display()),
            ));
        }
        match std::fs::read_to_string(path) {
            Ok(raw) => Self::from_toml_str(&raw),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(err.into()),
        }
    }

    /// Compute the effective [`SecretAccessScope`] by intersecting any operator-bound rule with
    /// the caller's requested scope. If an operator rule binds `alias`, the caller can NEVER
    /// widen `allowed_packages` or bypass it with `allow_any_non_sensitive = true`.
    pub fn resolve_effective_scope(
        &self,
        alias: &str,
        caller: &SecretAccessScope,
    ) -> (SecretAccessScope, bool) {
        let Some(rule) = self.rule_for(alias) else {
            let env_strict = std::env::var("AGENT_ANDROID_REQUIRE_SECURE_SECRET_FIELD")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            return (caller.clone(), env_strict);
        };
        let effective_packages = if caller.allowed_packages.is_empty() {
            rule.allowed_packages.clone()
        } else {
            // Keep only caller packages that are explicitly permitted by the operator rule.
            let op_scope = SecretAccessScope {
                allowed_packages: rule.allowed_packages.clone(),
                allow_any_non_sensitive: false,
            };
            caller
                .allowed_packages
                .iter()
                .filter(|pkg| op_scope.is_explicitly_allowlisted(pkg))
                .cloned()
                .collect()
        };
        (
            SecretAccessScope {
                allowed_packages: effective_packages,
                allow_any_non_sensitive: false,
            },
            rule.require_secure_field,
        )
    }
}

/// Parse an ephemeral read-once file-descriptor secret handle (`fd://<N>`).
///
/// Returns `Ok(None)` when `alias` does not use the `fd://` scheme, `Ok(Some(fd))` for valid
/// non-stdio descriptors (`fd >= 3`), and `Err(SECRET_DENIED)` for malformed or stdio FDs.
pub fn parse_fd_secret_handle(alias: &str) -> CoreResult<Option<u32>> {
    let trimmed = alias.trim();
    let Some(rest) = trimmed.strip_prefix("fd://") else {
        return Ok(None);
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CoreError::policy(
            "SECRET_DENIED",
            format!("Invalid fd:// secret handle '{trimmed}'."),
        ));
    }
    let fd: u32 = rest.parse().map_err(|_| {
        CoreError::policy(
            "SECRET_DENIED",
            format!("Out-of-range fd:// secret handle '{trimmed}'."),
        )
    })?;
    if fd <= 2 {
        return Err(CoreError::policy(
            "SECRET_DENIED",
            format!("Refusing stdio file descriptor fd://{fd} as secret handle."),
        ));
    }
    Ok(Some(fd))
}

/// Read-once `fd://<N>` ephemeral secret provider (zero `/proc/<pid>/environ` exposure,
/// pure Rust `#![forbid(unsafe_code)]`).
#[derive(Debug, Default)]
pub struct FdSecretProvider {
    consumed_fds: Mutex<HashSet<u32>>,
}

impl FdSecretProvider {
    pub fn new() -> Self {
        Self::default()
    }

    fn read_fd_bytes(&self, fd: u32) -> CoreResult<Vec<u8>> {
        #[cfg(target_os = "linux")]
        let fd_path = format!("/proc/self/fd/{fd}");
        #[cfg(all(unix, not(target_os = "linux")))]
        let fd_path = format!("/dev/fd/{fd}");
        #[cfg(not(unix))]
        {
            let _ = fd;
            Err(CoreError::policy(
                "SECRET_DENIED",
                "fd:// secret handles are only supported on Unix hosts.",
            ))
        }
        #[cfg(unix)]
        {
            let file = std::fs::File::open(&fd_path).map_err(|err| {
                CoreError::policy(
                    "SECRET_NOT_FOUND",
                    format!("Failed to open fd://{fd} ({fd_path}): {err}"),
                )
            })?;
            let mut buf = Vec::new();
            let mut limited = file.take((MAX_FD_SECRET_BYTES as u64) + 1);
            limited.read_to_end(&mut buf).map_err(|err| {
                scrub_byte_buffer(&mut buf);
                CoreError::policy(
                    "SECRET_NOT_FOUND",
                    format!("Failed to read fd://{fd}: {err}"),
                )
            })?;
            if buf.len() > MAX_FD_SECRET_BYTES {
                scrub_byte_buffer(&mut buf);
                return Err(CoreError::policy(
                    "SECRET_DENIED",
                    format!("fd://{fd} payload exceeded {MAX_FD_SECRET_BYTES} byte limit."),
                ));
            }
            Ok(buf)
        }
    }
}

impl SecretProvider for FdSecretProvider {
    fn name(&self) -> &'static str {
        "fd"
    }

    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret> {
        let Some(fd) = parse_fd_secret_handle(alias)? else {
            return Err(CoreError::policy(
                "SECRET_NOT_FOUND",
                "Alias is not an fd:// secret handle.",
            ));
        };
        {
            let mut guard = self.consumed_fds.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.insert(fd) {
                return Err(CoreError::policy(
                    "SECRET_FD_ALREADY_CONSUMED",
                    format!(
                        "Ephemeral secret handle fd://{fd} has already been consumed (read-once)."
                    ),
                ));
            }
        }
        let bytes = self.read_fd_bytes(fd)?;
        consume_secret_stdout(
            bytes,
            "fd:// secret handle returned non-UTF-8 bytes.",
            format!("fd://{fd} secret handle was empty."),
        )
    }
}

/// Strictly validate a secret alias against `[A-Za-z0-9_.-]{1,64}` without leading `-` or `..`.
pub fn validate_secret_alias(alias: &str) -> CoreResult<&str> {
    let trimmed = alias.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err(CoreError::policy(
            "SECRET_DENIED",
            "Secret alias must be 1-64 characters.",
        ));
    }
    if trimmed.starts_with('-') || trimmed.contains("..") {
        return Err(CoreError::policy(
            "SECRET_DENIED",
            "Secret alias cannot start with '-' or contain '..'.",
        ));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        return Err(CoreError::policy(
            "SECRET_DENIED",
            "Secret alias may only contain [A-Za-z0-9_.-].",
        ));
    }
    Ok(trimmed)
}

/// Host-side secret resolution backend (zero-touch: LLM sees aliases, never raw values).
pub trait SecretProvider: Send + Sync {
    fn name(&self) -> &'static str;
    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret>;

    /// Resolve `alias` through the explicitly named `provider`.
    ///
    /// Leaf providers only answer to their own [`SecretProvider::name`]; composite providers
    /// route to the matching child provider.
    fn resolve_via(&self, alias: &str, provider: &str) -> CoreResult<ZeroizingSecret> {
        let wanted = provider.trim();
        if wanted.eq_ignore_ascii_case(self.name()) {
            self.resolve(alias)
        } else {
            Err(CoreError::policy(
                "SECRET_DENIED",
                format!("Secret provider '{wanted}' is not configured."),
            ))
        }
    }
}

/// In-memory secret store intended for unit tests and ephemeral host bindings.
#[derive(Debug, Default)]
pub struct InMemorySecretProvider {
    entries: Mutex<HashMap<String, String>>,
}

impl InMemorySecretProvider {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, alias: impl Into<String>, value: impl Into<String>) -> CoreResult<()> {
        let valid = validate_secret_alias(&alias.into())?.to_string();
        self.entries.lock().unwrap().insert(valid, value.into());
        Ok(())
    }

    pub fn remove(&self, alias: &str) {
        self.entries.lock().unwrap().remove(alias.trim());
    }
}

impl Drop for InMemorySecretProvider {
    fn drop(&mut self) {
        let mut map = self.entries.lock().unwrap();
        for (_, val) in map.drain() {
            drop(ZeroizingSecret::new(val));
        }
    }
}

impl SecretProvider for InMemorySecretProvider {
    fn name(&self) -> &'static str {
        "in_memory"
    }

    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret> {
        let clean = validate_secret_alias(alias)?;
        let guard = self.entries.lock().unwrap();
        let val = guard.get(clean).ok_or_else(|| {
            CoreError::policy(
                "SECRET_NOT_FOUND",
                format!("Secret alias '{clean}' not found in in_memory provider."),
            )
        })?;
        if val.is_empty() {
            return Err(CoreError::policy(
                "SECRET_NOT_FOUND",
                format!("Secret alias '{clean}' is empty."),
            ));
        }
        Ok(ZeroizingSecret::new(val.clone()))
    }
}

/// Environment variable secret provider (`{prefix}{alias}`, default `AGENT_ANDROID_SECRET_`).
#[derive(Debug, Clone)]
pub struct EnvSecretProvider {
    pub prefix: String,
}

impl Default for EnvSecretProvider {
    fn default() -> Self {
        Self {
            prefix: "AGENT_ANDROID_SECRET_".into(),
        }
    }
}

impl EnvSecretProvider {
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }
}

impl SecretProvider for EnvSecretProvider {
    fn name(&self) -> &'static str {
        "env"
    }

    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret> {
        let clean = validate_secret_alias(alias)?;
        if self.prefix.trim().is_empty()
            || !self
                .prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(CoreError::policy(
                "SECRET_DENIED",
                "EnvSecretProvider prefix must be non-empty ASCII [A-Za-z0-9_].",
            ));
        }
        let exact_key = format!("{}{}", self.prefix, clean);
        let norm_suffix: String = clean
            .chars()
            .map(|c| match c {
                '.' | '-' => '_',
                other => other.to_ascii_uppercase(),
            })
            .collect();
        let norm_key = format!("{}{}", self.prefix, norm_suffix);

        let val = std::env::var(&exact_key)
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var(&norm_key).ok().filter(|v| !v.is_empty()))
            .ok_or_else(|| {
                CoreError::policy(
                    "SECRET_NOT_FOUND",
                    format!("Secret alias '{clean}' not found in environment."),
                )
            })?;
        Ok(ZeroizingSecret::new(val))
    }
}

/// OS keychain secret provider (`security` on macOS, `secret-tool` on Linux; argv-only).
#[derive(Debug, Clone)]
pub struct OsKeychainSecretProvider {
    pub service: String,
}

impl Default for OsKeychainSecretProvider {
    fn default() -> Self {
        Self {
            service: "agent-android".into(),
        }
    }
}

impl OsKeychainSecretProvider {
    pub fn new(service: impl Into<String>) -> Self {
        Self {
            service: service.into(),
        }
    }
}

fn validate_non_flag_token(value: &str, label: &str) -> CoreResult<()> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.contains('\0')
        || trimmed.contains('\n')
        || trimmed.contains('\r')
    {
        return Err(CoreError::policy(
            "SECRET_DENIED",
            format!("Invalid {label} for secret provider."),
        ));
    }
    Ok(())
}

fn consume_secret_stdout(
    mut stdout: Vec<u8>,
    non_utf8_msg: &str,
    empty_msg: String,
) -> CoreResult<ZeroizingSecret> {
    while let Some(&last) = stdout.last() {
        if last == b'\r' || last == b'\n' {
            let idx = stdout.len() - 1;
            stdout[idx] = 0;
            std::hint::black_box(&stdout[idx]);
            stdout.pop();
        } else {
            break;
        }
    }
    if stdout.is_empty() {
        scrub_byte_buffer(&mut stdout);
        stdout.clear();
        return Err(CoreError::policy("SECRET_NOT_FOUND", empty_msg));
    }
    if std::str::from_utf8(&stdout).is_err() {
        scrub_byte_buffer(&mut stdout);
        stdout.clear();
        return Err(CoreError::policy("SECRET_DENIED", non_utf8_msg));
    }
    ZeroizingSecret::from_utf8_bytes(stdout)
}

impl SecretProvider for OsKeychainSecretProvider {
    fn name(&self) -> &'static str {
        "keychain"
    }

    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret> {
        let clean = validate_secret_alias(alias)?;
        validate_non_flag_token(&self.service, "keychain service")?;

        #[cfg(target_os = "macos")]
        let output = Command::new("security")
            .args([
                "find-generic-password",
                "-s",
                self.service.trim(),
                "-a",
                clean,
                "-w",
            ])
            .output();

        #[cfg(target_os = "linux")]
        let output = Command::new("secret-tool")
            .args(["lookup", "service", self.service.trim(), "account", clean])
            .output();

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = clean;
            Err(CoreError::policy(
                "SECRET_DENIED",
                "OS keychain secret provider is unsupported on this OS.",
            ))
        }

        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let mut out = output.map_err(|err| {
                CoreError::policy(
                    "SECRET_NOT_FOUND",
                    format!("Keychain lookup failed to spawn: {err}"),
                )
            })?;
            if !out.status.success() {
                scrub_byte_buffer(&mut out.stdout);
                return Err(CoreError::policy(
                    "SECRET_NOT_FOUND",
                    format!("Secret alias '{clean}' not found in OS keychain."),
                ));
            }
            consume_secret_stdout(
                out.stdout,
                "OS keychain returned non-UTF-8 secret.",
                format!("Secret alias '{clean}' in OS keychain is empty."),
            )
        }
    }
}

/// Allowlisted CLI vault provider (e.g., 1Password `op read op://...`, `bw`, `pass`, `vault`),
/// using strictly validated argv-only `Command::new` invocations without shell interpolation.
#[derive(Debug, Clone)]
pub struct CliVaultSecretProvider {
    pub command: String,
    pub ref_prefix: String,
}

impl Default for CliVaultSecretProvider {
    fn default() -> Self {
        Self {
            command: "op".into(),
            ref_prefix: "op://agent-android/".into(),
        }
    }
}

impl CliVaultSecretProvider {
    pub fn new(command: impl Into<String>, ref_prefix: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            ref_prefix: ref_prefix.into(),
        }
    }

    fn validated_command_basename(&self) -> CoreResult<&str> {
        let cmd = self.command.trim();
        if cmd.is_empty()
            || cmd.starts_with('-')
            || cmd.contains('\0')
            || cmd.chars().any(char::is_whitespace)
        {
            return Err(CoreError::policy(
                "SECRET_DENIED",
                "CliVaultSecretProvider command is invalid.",
            ));
        }
        let base = Path::new(cmd)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(cmd);
        if !ALLOWLISTED_VAULT_CLIS.contains(&base) {
            return Err(CoreError::policy(
                "SECRET_DENIED",
                format!(
                    "Vault CLI '{base}' is not in allowlist ({}).",
                    ALLOWLISTED_VAULT_CLIS.join(", ")
                ),
            ));
        }
        Ok(base)
    }

    fn build_args(&self, base: &str, alias: &str) -> CoreResult<Vec<String>> {
        let prefix = self.ref_prefix.trim();
        if prefix.contains('\0')
            || prefix.contains('\n')
            || prefix.contains('\r')
            || prefix.chars().any(char::is_whitespace)
            || prefix.starts_with('-')
        {
            return Err(CoreError::policy(
                "SECRET_DENIED",
                "CliVaultSecretProvider ref_prefix contains invalid characters.",
            ));
        }
        let full_ref = format!("{prefix}{alias}");
        if full_ref.starts_with('-') || full_ref.contains("..") {
            return Err(CoreError::policy(
                "SECRET_DENIED",
                "Resolved vault reference cannot start with '-' or contain '..'.",
            ));
        }
        let args = match base {
            "op" => {
                if !full_ref.starts_with("op://") {
                    return Err(CoreError::policy(
                        "SECRET_DENIED",
                        "1Password `op` reference must start with 'op://'.",
                    ));
                }
                vec!["read".to_string(), full_ref]
            }
            "bw" => vec!["get".to_string(), "password".to_string(), full_ref],
            "pass" => vec![full_ref],
            "vault" => vec![
                "kv".to_string(),
                "get".to_string(),
                "-field=value".to_string(),
                full_ref,
            ],
            _ => {
                return Err(CoreError::policy(
                    "SECRET_DENIED",
                    "Unsupported vault CLI binary.",
                ));
            }
        };
        Ok(args)
    }
}

impl SecretProvider for CliVaultSecretProvider {
    fn name(&self) -> &'static str {
        "cli_vault"
    }

    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret> {
        let clean = validate_secret_alias(alias)?;
        let base = self.validated_command_basename()?;
        let args = self.build_args(base, clean)?;

        let mut out = Command::new(self.command.trim())
            .args(&args)
            .output()
            .map_err(|err| {
                CoreError::policy(
                    "SECRET_NOT_FOUND",
                    format!("Vault CLI '{base}' failed to spawn: {err}"),
                )
            })?;
        if !out.status.success() {
            scrub_byte_buffer(&mut out.stdout);
            return Err(CoreError::policy(
                "SECRET_NOT_FOUND",
                format!("Secret alias '{clean}' not found in vault CLI '{base}'."),
            ));
        }
        consume_secret_stdout(
            out.stdout,
            "Vault CLI returned non-UTF-8 secret.",
            format!("Secret alias '{clean}' from vault CLI '{base}' is empty."),
        )
    }
}

/// Composite secret resolver routing either to an explicitly requested provider
/// or across registered providers in priority order (`in_memory -> env -> keychain -> cli_vault`).
#[derive(Default)]
pub struct CompositeSecretProvider {
    providers: Vec<Box<dyn SecretProvider>>,
}

impl fmt::Debug for CompositeSecretProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&'static str> = self.providers.iter().map(|p| p.name()).collect();
        f.debug_struct("CompositeSecretProvider")
            .field("providers", &names)
            .finish()
    }
}

impl CompositeSecretProvider {
    pub fn new(providers: Vec<Box<dyn SecretProvider>>) -> Self {
        Self { providers }
    }

    /// Construct a default priority stack (`fd -> env -> keychain -> cli_vault`).
    pub fn standard() -> Self {
        Self {
            providers: vec![
                Box::new(FdSecretProvider::new()),
                Box::new(EnvSecretProvider::default()),
                Box::new(OsKeychainSecretProvider::default()),
                Box::new(CliVaultSecretProvider::default()),
            ],
        }
    }

    pub fn push(&mut self, provider: Box<dyn SecretProvider>) {
        self.providers.push(provider);
    }

    /// Resolve a [`SecretHandle`], respecting explicit `handle.provider` if specified.
    pub fn resolve_handle(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        let clean = if handle.alias.trim().starts_with("fd://") {
            let _ = parse_fd_secret_handle(&handle.alias)?;
            handle.alias.trim()
        } else {
            validate_secret_alias(&handle.alias)?
        };
        if let Some(ref requested) = handle.provider {
            let wanted = requested.trim();
            if wanted.is_empty() {
                return Err(CoreError::policy(
                    "SECRET_DENIED",
                    "Explicit secret provider name cannot be empty.",
                ));
            }
            let provider = self
                .providers
                .iter()
                .find(|p| p.name().eq_ignore_ascii_case(wanted))
                .ok_or_else(|| {
                    CoreError::policy(
                        "SECRET_DENIED",
                        format!("Secret provider '{wanted}' is not configured."),
                    )
                })?;
            return provider.resolve(clean);
        }
        self.resolve(clean)
    }
}

impl SecretProvider for CompositeSecretProvider {
    fn name(&self) -> &'static str {
        "composite"
    }

    fn resolve_via(&self, alias: &str, provider: &str) -> CoreResult<ZeroizingSecret> {
        self.resolve_handle(&SecretHandle {
            alias: alias.to_string(),
            provider: Some(provider.to_string()),
        })
    }

    fn resolve(&self, alias: &str) -> CoreResult<ZeroizingSecret> {
        let clean = if alias.trim().starts_with("fd://") {
            let _ = parse_fd_secret_handle(alias)?;
            alias.trim()
        } else {
            validate_secret_alias(alias)?
        };
        for provider in &self.providers {
            match provider.resolve(clean) {
                Ok(secret) => return Ok(secret),
                Err(err) if err.code() == "SECRET_NOT_FOUND" => continue,
                Err(err) => return Err(err),
            }
        }
        Err(CoreError::policy(
            "SECRET_NOT_FOUND",
            format!("Secret alias '{clean}' was not found in any configured provider."),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EXIT_POLICY;
    use crate::policy::DEFAULT_BLOCKED_PACKAGE_PREFIXES;

    #[test]
    fn zeroizing_secret_redacts_debug_and_eq_works() {
        let sec = ZeroizingSecret::new("super-secret-value-123");
        let dbg = format!("{sec:?}");
        assert_eq!(dbg, "ZeroizingSecret([REDACTED])");
        assert!(!dbg.contains("super-secret"));
        assert_eq!(sec.expose(), "super-secret-value-123");
        assert_eq!(sec.len(), "super-secret-value-123".len());
        assert_eq!(sec, ZeroizingSecret::new("super-secret-value-123"));
        assert_ne!(sec, ZeroizingSecret::new("other"));
    }

    #[test]
    fn secret_access_scope_always_refuses_financial_and_auth_packages() {
        let opt_in_blocked = vec![
            "viva.republica.toss".to_string(),
            "com.kakaobank.".to_string(),
            "com.samsung.android.samsungpass".to_string(),
        ];

        // Default policy has no hardcoded third-party/financial app blocklist.
        assert!(DEFAULT_BLOCKED_PACKAGE_PREFIXES.is_empty());

        // Even with allow_any_non_sensitive = true and even if explicitly listed in allowed_packages,
        // OS lockscreen/keyguard/biometrics AND explicitly user-blocked packages MUST fail closed
        // with BLOCKED_SENSITIVE_APP!
        let permissive_scope = SecretAccessScope {
            allowed_packages: vec![
                "viva.republica.toss".into(),
                "com.android.systemui".into(),
                "com.example.shop".into(),
            ],
            allow_any_non_sensitive: true,
        };

        // Default (empty) blocked list allows user-allowlisted apps, while OS lockscreen stays blocked.
        permissive_scope
            .validate_package("viva.republica.toss", &[])
            .unwrap();
        for os_auth in [
            "com.android.systemui",
            "com.android.keyguard",
            "com.samsung.android.biometrics.app.setting",
        ] {
            let err = permissive_scope.validate_package(os_auth, &[]).unwrap_err();
            assert_eq!(err.code(), "BLOCKED_SENSITIVE_APP", "package={os_auth}");
            assert_eq!(err.exit_code(), EXIT_POLICY);
        }

        // User opt-in blocked prefixes refuse even when listed in allowed_packages.
        for sensitive in [
            "viva.republica.toss",
            "com.kakaobank.channel",
            "com.samsung.android.samsungpass",
            "com.android.systemui",
            "com.android.keyguard",
            "com.samsung.android.biometrics.app.setting",
        ] {
            let err = permissive_scope
                .validate_package(sensitive, &opt_in_blocked)
                .unwrap_err();
            assert_eq!(err.code(), "BLOCKED_SENSITIVE_APP", "package={sensitive}");
            assert_eq!(err.exit_code(), EXIT_POLICY);
        }

        // Non-sensitive allowed package succeeds
        permissive_scope
            .validate_package("com.example.shop", &opt_in_blocked)
            .unwrap();

        // Out-of-scope non-sensitive package fails with SECRET_SCOPE_DENIED
        let strict_scope = SecretAccessScope {
            allowed_packages: vec!["com.example.shop".into()],
            allow_any_non_sensitive: false,
        };
        let denied = strict_scope
            .validate_package("com.other.notes", &opt_in_blocked)
            .unwrap_err();
        assert_eq!(denied.code(), "SECRET_SCOPE_DENIED");
        assert_eq!(denied.exit_code(), EXIT_POLICY);
    }

    #[test]
    fn composite_provider_and_alias_validation_block_injection() {
        let mem = InMemorySecretProvider::new();
        mem.insert("demo.api_key", "tok_test_value").unwrap();

        // Reject flag / path / whitespace injection in aliases
        for bad in ["", "-rf", "--help", "../etc", "a b", "foo;id"] {
            assert_eq!(
                validate_secret_alias(bad).unwrap_err().code(),
                "SECRET_DENIED"
            );
            assert_eq!(mem.resolve(bad).unwrap_err().code(), "SECRET_DENIED");
        }

        // Reject non-allowlisted vault CLI
        let bad_cli = CliVaultSecretProvider::new("sh", "op://v/");
        assert_eq!(
            bad_cli.resolve("demo.api_key").unwrap_err().code(),
            "SECRET_DENIED"
        );

        let composite = CompositeSecretProvider::new(vec![
            Box::new(mem),
            Box::new(EnvSecretProvider::default()),
        ]);
        let resolved = composite
            .resolve_handle(&SecretHandle {
                alias: "demo.api_key".into(),
                provider: Some("in_memory".into()),
            })
            .unwrap();
        assert_eq!(resolved.expose(), "tok_test_value");

        let missing = composite
            .resolve_handle(&SecretHandle {
                alias: "missing.key".into(),
                provider: None,
            })
            .unwrap_err();
        assert_eq!(missing.code(), "SECRET_NOT_FOUND");
        assert_eq!(missing.exit_code(), EXIT_POLICY);
    }

    #[test]
    fn zeroizing_secret_redacts_display_wipes_buffer_and_handles_drop() {
        let mut buf = b"top-secret-buffer-42".to_vec();
        buf.reserve(32);
        scrub_byte_buffer(&mut buf);
        assert!(buf.iter().all(|&b| b == 0), "every byte must be zeroized");
        assert!(!buf.is_empty());

        let mut sec = ZeroizingSecret::new("hunter2-한국어-secret");
        assert_eq!(format!("{sec:?}"), "ZeroizingSecret([REDACTED])");
        assert_eq!(format!("{sec}"), "[REDACTED]");
        assert!(!format!("{sec}").contains("hunter2"));
        assert_eq!(sec.char_len(), "hunter2-한국어-secret".chars().count());
        assert_eq!(sec.len(), "hunter2-한국어-secret".len());

        sec.zeroize_now();
        assert!(sec.is_empty());
        assert_eq!(sec.expose(), "");
        assert!(sec.expose_bytes().is_empty());

        // Invalid UTF-8 bytes are refused cleanly
        let err = ZeroizingSecret::from_utf8_bytes(vec![0xff, 0xfe, 0x01]).unwrap_err();
        assert_eq!(err.code(), "SECRET_DENIED");
        assert_eq!(err.exit_code(), EXIT_POLICY);
    }

    #[test]
    fn secret_audit_metadata_never_contains_raw_secret_value() {
        let raw = "sk-live-super-sensitive-99887766";
        let sec = ZeroizingSecret::new(raw);
        let meta = SecretAuditMetadata::from_secret(
            "demo.api_key",
            "in_memory",
            &sec,
            Some("com.example.shop".into()),
        );
        assert_eq!(meta.alias, "demo.api_key");
        assert_eq!(meta.provider, "in_memory");
        assert_eq!(meta.char_len, raw.chars().count());
        assert_eq!(meta.byte_len, raw.len());
        assert_eq!(meta.package.as_deref(), Some("com.example.shop"));
        assert!(meta.redacted);

        let serialized = serde_json::to_string(&meta).unwrap();
        let audit_json = meta.to_audit_json().to_string();
        let dbg = format!("{meta:?}");
        for repr in [&serialized, &audit_json, &dbg] {
            assert!(!repr.contains(raw), "secret leaked into metadata: {repr}");
            assert!(
                !repr.contains("99887766"),
                "secret substring leaked into metadata: {repr}"
            );
        }
    }

    #[test]
    fn secret_scope_blocks_default_sensitive_packages_and_flag_secure_screens() {
        // Default empty blocked_prefixes allows user apps when scope allows them;
        // explicit opt-in blocked_prefixes still refuses them fail-closed!
        let open_scope = SecretAccessScope {
            allowed_packages: vec![],
            allow_any_non_sensitive: true,
        };
        let opt_in_blocked: Vec<String> = vec![
            "viva.republica.toss".into(),
            "com.kakaobank.".into(),
            "com.kakaopay.".into(),
            "com.paypal.".into(),
            "com.coinbase.".into(),
            "com.1password.".into(),
        ];
        for pkg in [
            "viva.republica.toss",
            "com.kakaobank.channel",
            "com.paypal.android.p2pmobile",
            "com.coinbase.android",
            "com.1password.android",
        ] {
            open_scope.validate_package(pkg, &[]).unwrap();
            let err = open_scope
                .validate_package(pkg, &opt_in_blocked)
                .unwrap_err();
            assert_eq!(err.code(), "BLOCKED_SENSITIVE_APP", "package={pkg}");
            assert_eq!(err.exit_code(), EXIT_POLICY);
        }

        // Split-screen visible user-blocked app refuses injection into safe foreground app
        let allowlisted = SecretAccessScope {
            allowed_packages: vec!["com.example.notes".into()],
            allow_any_non_sensitive: false,
        };
        let split_err = allowlisted
            .validate_screen(
                "com.example.notes",
                &["com.kakaopay.app".into()],
                false,
                &opt_in_blocked,
                false,
            )
            .unwrap_err();
        assert_eq!(split_err.code(), "BLOCKED_SENSITIVE_APP");

        // FLAG_SECURE refuses fail-closed by default even on allowlisted non-sensitive app
        let secure_err = allowlisted
            .validate_injection_screen("com.example.notes", true, &[])
            .unwrap_err();
        assert_eq!(secure_err.code(), "SECURE_WINDOW_ACTIVE");
        assert_eq!(secure_err.exit_code(), EXIT_POLICY);

        // FLAG_SECURE with allow_any_non_sensitive alone still refuses even if opt-in flag is true
        let wildcard_secure_err = open_scope
            .validate_screen("com.example.notes", &[], true, &[], true)
            .unwrap_err();
        assert_eq!(wildcard_secure_err.code(), "SECURE_WINDOW_ACTIVE");

        // Explicit allowlist + explicit opt-in allows non-sensitive package on FLAG_SECURE
        allowlisted
            .validate_screen("com.example.notes", &[], true, &[], true)
            .unwrap();

        // User-blocked package STILL refused even if both allowlisted AND allow_flag_secure=true!
        let bank_allowlisted = SecretAccessScope {
            allowed_packages: vec!["viva.republica.toss".into()],
            allow_any_non_sensitive: false,
        };
        let bank_err = bank_allowlisted
            .validate_screen("viva.republica.toss", &[], true, &opt_in_blocked, true)
            .unwrap_err();
        assert_eq!(bank_err.code(), "BLOCKED_SENSITIVE_APP");
    }

    #[test]
    fn consume_secret_stdout_trims_newlines_in_place_and_rejects_invalid_or_empty() {
        let sec = consume_secret_stdout(
            b"vault-secret-value\r\n".to_vec(),
            "non-utf8",
            "empty".into(),
        )
        .unwrap();
        assert_eq!(sec.expose(), "vault-secret-value");

        let empty_err =
            consume_secret_stdout(b"\r\n\n".to_vec(), "non-utf8", "empty".into()).unwrap_err();
        assert_eq!(empty_err.code(), "SECRET_NOT_FOUND");
        assert_eq!(empty_err.exit_code(), EXIT_POLICY);

        let utf8_err =
            consume_secret_stdout(vec![0xff, 0xfe, b'\n'], "non-utf8", "empty".into()).unwrap_err();
        assert_eq!(utf8_err.code(), "SECRET_DENIED");
        assert_eq!(utf8_err.exit_code(), EXIT_POLICY);
    }

    #[test]
    fn operator_secret_bindings_prevent_agent_scope_widening_and_enforce_secure_field() {
        let toml = r#"
[bindings.shop_login]
allowed_packages = ["com.example.shop"]
require_secure_field = true
"#;
        let policy = SecretBindingsPolicy::from_toml_str(toml).unwrap();

        // Prompt-injected agent tries to widen scope to com.example.notes and allow_any_non_sensitive=true.
        let agent_scope = SecretAccessScope {
            allowed_packages: vec!["com.example.notes".into(), "com.example.shop".into()],
            allow_any_non_sensitive: true,
        };
        let (effective, require_secure) =
            policy.resolve_effective_scope("shop_login", &agent_scope);
        assert!(require_secure);
        assert!(!effective.allow_any_non_sensitive);
        assert_eq!(
            effective.allowed_packages,
            vec!["com.example.shop".to_string()]
        );
        effective.validate_package("com.example.shop", &[]).unwrap();
        let err = effective
            .validate_package("com.example.notes", &[])
            .unwrap_err();
        assert_eq!(err.code(), "SECRET_SCOPE_DENIED");

        // Plain non-secure text box fails closed with INSECURE_SECRET_TARGET.
        let plain_field = TargetFieldMetadata {
            password: false,
            editable: true,
            class_name: Some("android.widget.EditText".into()),
            resource_id: Some("com.example.notes:id/body".into()),
            hint: Some("Write a note".into()),
            content_desc: None,
        };
        let field_err = effective
            .validate_target_field(&plain_field, false)
            .unwrap_err();
        assert_eq!(field_err.code(), "INSECURE_SECRET_TARGET");
        assert_eq!(field_err.exit_code(), EXIT_POLICY);

        // Password or OTP field passes.
        let pw_field = TargetFieldMetadata {
            password: true,
            editable: true,
            ..Default::default()
        };
        effective.validate_target_field(&pw_field, false).unwrap();

        let otp_field = TargetFieldMetadata {
            password: false,
            editable: true,
            hint: Some("Enter 6-digit OTP code".into()),
            ..Default::default()
        };
        effective.validate_target_field(&otp_field, false).unwrap();
    }

    #[test]
    fn fd_secret_provider_validates_handles_and_enforces_read_once() {
        // Reject stdio and malformed fd:// handles.
        for bad in ["fd://", "fd://0", "fd://1", "fd://2", "fd://-3", "fd://abc"] {
            let err = parse_fd_secret_handle(bad).unwrap_err();
            assert_eq!(err.code(), "SECRET_DENIED", "handle={bad}");
        }
        assert_eq!(parse_fd_secret_handle("plain_alias").unwrap(), None);
        assert_eq!(parse_fd_secret_handle("fd://7").unwrap(), Some(7));

        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;

            // Open a readable handle at offset 0 for /proc/self/fd/<fd>
            let tmp_dir = tempfile::tempdir().unwrap();
            let p = tmp_dir.path().join("ephemeral.txt");
            std::fs::write(&p, b"example-test-placeholder\n").unwrap();
            let file = std::fs::File::open(&p).unwrap();
            let fd = file.as_raw_fd() as u32;
            let handle = format!("fd://{fd}");

            let provider = FdSecretProvider::new();
            let resolved = provider.resolve(&handle).unwrap();
            assert_eq!(resolved.expose(), "example-test-placeholder");

            // Second read of the same fd:// handle MUST fail closed (read-once).
            let replay = provider.resolve(&handle).unwrap_err();
            assert_eq!(replay.code(), "SECRET_FD_ALREADY_CONSUMED");
            assert_eq!(replay.exit_code(), EXIT_POLICY);
        }
    }
}
