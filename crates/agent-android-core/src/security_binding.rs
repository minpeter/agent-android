//! Screen-bound anti-TOCTOU approval bindings and post-`fill_secret` ephemeral value scrubber.
//!
//! - [`ScreenApprovalBinding`] binds a single-use approval token to the exact foreground
//!   `package`, `screen_hash` (and optional perceptual 64-bit `screen_dhash` with bounded
//!   Hamming distance), target ref/bounding box, [`ActionClass`], and TTL so overlay or
//!   notification tapjacking during the approval window fails closed with
//!   `APPROVAL_CONTEXT_DRIFT`.
//! - [`EphemeralSecretScrubber`] retains recently injected secret values strictly in volatile
//!   daemon memory (wrapped in [`ZeroizingSecret`] with bounded TTL and capacity, never
//!   serialized or written to disk) to scrub echo leaks from follow-up `observe`/AX/OCR/logcat
//!   payloads and identify screenshot regions requiring masking.

use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::secrets::ZeroizingSecret;

/// Default maximum 64-bit perceptual dHash Hamming distance tolerated between approval and
/// pre-dispatch verification (`<= 6` bits out of 64 tolerates clock ticks/cursor blink while
/// catching overlays, dialogs, and navigation transitions).
pub const DEFAULT_MAX_DHASH_DISTANCE: u32 = 6;

/// Default pixel tolerance for target bounding-box verification.
pub const DEFAULT_BBOX_TOLERANCE_PX: i32 = 12;

/// Default TTL for screen-bound approval tokens (60 seconds).
pub const DEFAULT_SCREEN_APPROVAL_TTL_SECS: u64 = 60;

/// Default volatile retention TTL for [`EphemeralSecretScrubber`] entries (300 seconds).
pub const DEFAULT_EPHEMERAL_SCRUB_TTL_SECS: u64 = 300;

/// Maximum number of active entries held in [`EphemeralSecretScrubber`].
pub const MAX_EPHEMERAL_SCRUB_ENTRIES: usize = 32;

/// Minimum sliding-window length (in Unicode scalar values) scrubbed for secrets `>= 6` chars.
const SCRUB_WINDOW_CHARS: usize = 6;

/// Redaction marker replacing matched ephemeral secret fragments.
pub const EPHEMERAL_SECRET_REDACTED_MARKER: &str = "[REDACTED:EPHEMERAL_SECRET]";

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Lowercase hex SHA-256 digest of a UTF-8 string.
pub fn sha256_hex_str(input: &str) -> String {
    hex_encode(&Sha256::digest(input.as_bytes()))
}

/// Compute a 64-bit horizontal perceptual difference hash (dHash) over a 9x8 grayscale downsample.
pub fn compute_screen_dhash(image_bytes: &[u8]) -> Option<u64> {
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

/// Bitwise Hamming distance between two 64-bit perceptual dHashes (`0..=64`).
pub const fn dhash_hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Canonical security action class bound into approvals.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionClass {
    Read,
    Navigate,
    Type,
    SecretFill,
    Send,
    PayTransfer,
    DeleteDestructive,
    InstallUninstall,
    ExternalUrlPivot,
    ClipboardWrite,
    WebViewEval,
    Other(String),
}

impl ActionClass {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Read => "read",
            Self::Navigate => "navigate",
            Self::Type => "type",
            Self::SecretFill => "secret_fill",
            Self::Send => "send",
            Self::PayTransfer => "pay_transfer",
            Self::DeleteDestructive => "delete_destructive",
            Self::InstallUninstall => "install_uninstall",
            Self::ExternalUrlPivot => "external_url_pivot",
            Self::ClipboardWrite => "clipboard_write",
            Self::WebViewEval => "webview_eval",
            Self::Other(s) => s.as_str(),
        }
    }

    /// Classify an Android action + optional target label/URI into a canonical [`ActionClass`].
    pub fn classify(action: &str, label: Option<&str>, uri: Option<&str>) -> Self {
        let act = action.trim().to_ascii_lowercase();
        let lbl = label.unwrap_or("").trim().to_ascii_lowercase();
        if act == "fill_secret" {
            return Self::SecretFill;
        }
        if act == "clipboard" {
            return Self::ClipboardWrite;
        }
        if act.starts_with("webview") {
            return Self::WebViewEval;
        }
        if uri.is_some_and(|u| !u.trim().is_empty()) || act == "open_url" {
            return Self::ExternalUrlPivot;
        }
        if matches!(act.as_str(), "install" | "uninstall" | "install_app")
            || lbl.contains("uninstall")
            || lbl.contains("install")
            || lbl.contains("제거")
            || lbl.contains("설치")
        {
            return Self::InstallUninstall;
        }
        if lbl.contains("pay")
            || lbl.contains("transfer")
            || lbl.contains("checkout")
            || lbl.contains("purchase")
            || lbl.contains("결제")
            || lbl.contains("송금")
            || lbl.contains("이체")
        {
            return Self::PayTransfer;
        }
        if lbl.contains("delete")
            || lbl.contains("factory reset")
            || lbl.contains("erase")
            || lbl.contains("remove")
            || lbl.contains("삭제")
            || lbl.contains("초기화")
        {
            return Self::DeleteDestructive;
        }
        if lbl.contains("send")
            || lbl.contains("post")
            || lbl.contains("submit")
            || lbl.contains("전송")
            || lbl.contains("보내기")
        {
            return Self::Send;
        }
        match act.as_str() {
            "observe" | "read" | "read_fast" | "ax" | "find" | "status" => Self::Read,
            "type" | "fill" | "key" | "press_key" | "uhid_key" => Self::Type,
            "tap" | "double_tap" | "long_press" | "swipe" | "scroll" | "drag" | "launch"
            | "back" | "home" | "press_button" | "pinch" | "set_slider" | "multi_touch"
            | "uhid_mouse" => Self::Navigate,
            other => Self::Other(other.to_string()),
        }
    }
}

/// Target reference & screen-space bounding box (`[left, top, right, bottom]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetGeometry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[i32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_label_hash: Option<String>,
}

/// Live or approval-time screen context snapshot used for pre-dispatch anti-TOCTOU checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenContextSnapshot {
    pub package: String,
    pub screen_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_dhash: Option<u64>,
    #[serde(default)]
    pub target: TargetGeometry,
    pub action_class: ActionClass,
    pub captured_at_ms: u64,
}

impl ScreenContextSnapshot {
    pub fn new(
        package: impl Into<String>,
        screen_hash: impl Into<String>,
        screen_dhash: Option<u64>,
        target: TargetGeometry,
        action_class: ActionClass,
    ) -> Self {
        Self {
            package: package.into(),
            screen_hash: screen_hash.into(),
            screen_dhash,
            target,
            action_class,
            captured_at_ms: now_epoch_ms(),
        }
    }
}

/// Screen-bound approval token binding `(package, screen_hash/dhash, target ref/bbox, action_class, TTL)`.
///
/// Verified immediately pre-dispatch so an incoming notification banner, spoofed popup,
/// app switch, or layout shift during the approval TTL fails closed with `APPROVAL_CONTEXT_DRIFT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenApprovalBinding {
    pub token_id: String,
    pub package: String,
    pub screen_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_dhash: Option<u64>,
    #[serde(default = "default_max_dhash_distance")]
    pub max_dhash_distance: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_bbox: Option<[i32; 4]>,
    #[serde(default = "default_bbox_tolerance_px")]
    pub bbox_tolerance_px: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_label_hash: Option<String>,
    pub action_class: ActionClass,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub binding_digest: String,
}

const fn default_max_dhash_distance() -> u32 {
    DEFAULT_MAX_DHASH_DISTANCE
}

const fn default_bbox_tolerance_px() -> i32 {
    DEFAULT_BBOX_TOLERANCE_PX
}

impl ScreenApprovalBinding {
    /// Mint a new screen-bound approval binding from a captured [`ScreenContextSnapshot`].
    pub fn bind(
        token_id: impl Into<String>,
        snapshot: &ScreenContextSnapshot,
        ttl_secs: u64,
    ) -> Self {
        Self::bind_at(token_id, snapshot, ttl_secs, now_epoch_ms())
    }

    pub fn bind_at(
        token_id: impl Into<String>,
        snapshot: &ScreenContextSnapshot,
        ttl_secs: u64,
        now_ms: u64,
    ) -> Self {
        let ttl = ttl_secs.max(1);
        let mut binding = Self {
            token_id: token_id.into(),
            package: snapshot.package.trim().to_string(),
            screen_hash: snapshot.screen_hash.trim().to_string(),
            screen_dhash: snapshot.screen_dhash,
            max_dhash_distance: DEFAULT_MAX_DHASH_DISTANCE,
            target_ref: snapshot.target.target_ref.clone(),
            target_bbox: snapshot.target.bbox,
            bbox_tolerance_px: DEFAULT_BBOX_TOLERANCE_PX,
            target_label_hash: snapshot.target.target_label_hash.clone(),
            action_class: snapshot.action_class.clone(),
            issued_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl.saturating_mul(1000)),
            binding_digest: String::new(),
        };
        binding.binding_digest = binding.compute_digest();
        binding
    }

    /// Recompute the SHA-256 digest covering all bound screen/target/TTL fields.
    pub fn compute_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"agent-android.screen-approval.v1\0");
        let dhash_str = self
            .screen_dhash
            .map(|d| format!("{d:016x}"))
            .unwrap_or_default();
        let bbox_str = self
            .target_bbox
            .map(|b| format!("{},{},{},{}", b[0], b[1], b[2], b[3]))
            .unwrap_or_default();
        let fields = [
            self.token_id.as_str(),
            self.package.as_str(),
            self.screen_hash.as_str(),
            dhash_str.as_str(),
            self.target_ref.as_deref().unwrap_or(""),
            bbox_str.as_str(),
            self.target_label_hash.as_deref().unwrap_or(""),
            self.action_class.as_str(),
        ];
        for f in fields {
            hasher.update((f.len() as u64).to_be_bytes());
            hasher.update(f.as_bytes());
        }
        hasher.update(self.issued_at_ms.to_be_bytes());
        hasher.update(self.expires_at_ms.to_be_bytes());
        hex_encode(&hasher.finalize())
    }

    /// Verify live screen context immediately pre-dispatch against this approval binding.
    ///
    /// Fails closed with:
    /// - `APPROVAL_BINDING_MISMATCH` if the stored `binding_digest` was tampered with,
    /// - `APPROVAL_EXPIRED` if `now_ms >= expires_at_ms`,
    /// - `APPROVAL_CONTEXT_DRIFT` if foreground package, action class, screen hash/dHash,
    ///   target ref, target label hash, or target bbox drifted beyond bounds.
    pub fn verify_pre_dispatch(&self, live: &ScreenContextSnapshot, now_ms: u64) -> CoreResult<()> {
        if self.binding_digest != self.compute_digest() {
            return Err(CoreError::policy(
                "APPROVAL_BINDING_MISMATCH",
                "ScreenApprovalBinding digest verification failed.",
            ));
        }
        if now_ms >= self.expires_at_ms {
            return Err(CoreError::policy_with_details(
                "APPROVAL_EXPIRED",
                "Screen-bound approval token has expired.",
                json!({
                    "token_id": self.token_id,
                    "expires_at_ms": self.expires_at_ms,
                    "now_ms": now_ms,
                }),
            ));
        }
        if !self.package.eq_ignore_ascii_case(live.package.trim()) {
            return Err(CoreError::policy_with_details(
                "APPROVAL_CONTEXT_DRIFT",
                format!(
                    "Foreground package drifted from '{}' to '{}' before dispatch.",
                    self.package, live.package
                ),
                json!({
                    "drift_kind": "package",
                    "expected_package": self.package,
                    "live_package": live.package,
                }),
            ));
        }
        if self.action_class != live.action_class {
            return Err(CoreError::policy_with_details(
                "APPROVAL_CONTEXT_DRIFT",
                format!(
                    "Action class drifted from '{}' to '{}' before dispatch.",
                    self.action_class.as_str(),
                    live.action_class.as_str()
                ),
                json!({
                    "drift_kind": "action_class",
                    "expected_action_class": self.action_class.as_str(),
                    "live_action_class": live.action_class.as_str(),
                }),
            ));
        }
        let exact_hash_ok = !self.screen_hash.is_empty()
            && self
                .screen_hash
                .eq_ignore_ascii_case(live.screen_hash.trim());
        let dhash_ok = match (self.screen_dhash, live.screen_dhash) {
            (Some(a), Some(b)) => dhash_hamming_distance(a, b) <= self.max_dhash_distance,
            _ => false,
        };
        if !exact_hash_ok && !dhash_ok {
            let distance = self
                .screen_dhash
                .zip(live.screen_dhash)
                .map(|(a, b)| dhash_hamming_distance(a, b));
            return Err(CoreError::policy_with_details(
                "APPROVAL_CONTEXT_DRIFT",
                "Screen visual state changed between approval and dispatch (possible overlay/tapjacking).",
                json!({
                    "drift_kind": "screen_hash",
                    "expected_screen_hash": self.screen_hash,
                    "live_screen_hash": live.screen_hash,
                    "dhash_distance": distance,
                    "max_dhash_distance": self.max_dhash_distance,
                }),
            ));
        }
        if let Some(ref exp_ref) = self.target_ref {
            match live.target.target_ref.as_deref() {
                Some(live_ref) if exp_ref.eq_ignore_ascii_case(live_ref.trim()) => {}
                other => {
                    return Err(CoreError::policy_with_details(
                        "APPROVAL_CONTEXT_DRIFT",
                        format!(
                            "Target ref drifted from '{exp_ref}' to {other:?} before dispatch."
                        ),
                        json!({
                            "drift_kind": "target_ref",
                            "expected_ref": exp_ref,
                            "live_ref": other,
                        }),
                    ));
                }
            }
        }
        if let Some(ref exp_lh) = self.target_label_hash {
            match live.target.target_label_hash.as_deref() {
                Some(live_lh) if exp_lh.eq_ignore_ascii_case(live_lh.trim()) => {}
                other => {
                    return Err(CoreError::policy_with_details(
                        "APPROVAL_CONTEXT_DRIFT",
                        "Target element label hash changed before dispatch.",
                        json!({
                            "drift_kind": "target_label_hash",
                            "expected_label_hash": exp_lh,
                            "live_label_hash": other,
                        }),
                    ));
                }
            }
        }
        if let Some(exp_box) = self.target_bbox {
            let Some(live_box) = live.target.bbox else {
                return Err(CoreError::policy_with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    "Target bounding box missing on live screen before dispatch.",
                    json!({
                        "drift_kind": "target_bbox",
                        "expected_bbox": exp_box,
                        "live_bbox": Value::Null,
                    }),
                ));
            };
            let tol = self.bbox_tolerance_px.max(0);
            let shifted = (0..4).any(|i| (exp_box[i] - live_box[i]).abs() > tol);
            if shifted {
                return Err(CoreError::policy_with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    format!(
                        "Target bounding box shifted from {exp_box:?} to {live_box:?} beyond {tol}px tolerance."
                    ),
                    json!({
                        "drift_kind": "target_bbox",
                        "expected_bbox": exp_box,
                        "live_bbox": live_box,
                        "tolerance_px": tol,
                    }),
                ));
            }
        }
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Post-`fill_secret` volatile in-memory EphemeralSecretScrubber
// -----------------------------------------------------------------------------

struct ScrubEntry {
    exact: ZeroizingSecret,
    windows: Vec<ZeroizingSecret>,
    expires_at: Instant,
}

impl ScrubEntry {
    fn new(secret: &ZeroizingSecret, ttl: Duration, now: Instant) -> Option<Self> {
        let raw = secret.expose();
        let chars: Vec<char> = raw.chars().collect();
        if chars.len() < 4 {
            return None;
        }
        let mut windows = Vec::new();
        if chars.len() >= SCRUB_WINDOW_CHARS {
            // Bounded sliding windows catch Android last-character password reveal and
            // truncated OCR/log fragments while bounding CPU cost.
            let max_windows = 32usize;
            for slice in chars.windows(SCRUB_WINDOW_CHARS).take(max_windows) {
                let w: String = slice.iter().collect();
                if w != raw {
                    windows.push(ZeroizingSecret::new(w));
                }
            }
        }
        Some(Self {
            exact: ZeroizingSecret::new(raw.to_string()),
            windows,
            expires_at: now + ttl,
        })
    }
}

/// Daemon-memory-only bounded scrubber for recently injected secrets.
///
/// Intentionally does NOT implement `Serialize` and never persists entries to disk.
/// All buffers are wrapped in [`ZeroizingSecret`] and zeroized immediately upon TTL expiry,
/// explicit [`Self::clear_all`], or `Drop`.
#[derive(Default)]
pub struct EphemeralSecretScrubber {
    entries: Mutex<Vec<ScrubEntry>>,
}

impl std::fmt::Debug for EphemeralSecretScrubber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.entries.lock().map(|g| g.len()).unwrap_or_default();
        f.debug_struct("EphemeralSecretScrubber")
            .field("active_entries", &count)
            .finish()
    }
}

impl EphemeralSecretScrubber {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a resolved secret for transient echo scrubbing (default TTL 300s).
    pub fn register(&self, secret: &ZeroizingSecret, ttl: Option<Duration>) {
        let effective_ttl = ttl.unwrap_or(Duration::from_secs(DEFAULT_EPHEMERAL_SCRUB_TTL_SECS));
        let now = Instant::now();
        let Some(entry) = ScrubEntry::new(secret, effective_ttl, now) else {
            return;
        };
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        if guard.len() >= MAX_EPHEMERAL_SCRUB_ENTRIES {
            guard.remove(0);
        }
        guard.push(entry);
    }

    /// Number of currently live (unexpired) scrubber entries.
    pub fn active_count(&self) -> usize {
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        guard.len()
    }

    /// Immediately zeroize and drop all registered ephemeral entries.
    pub fn clear_all(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    /// Returns `true` when `text` contains any active registered secret or sliding window.
    pub fn contains_secret_fragment(&self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        for entry in guard.iter() {
            let exact = entry.exact.expose();
            if !exact.is_empty() && text.contains(exact) {
                return true;
            }
            for w in &entry.windows {
                let ws = w.expose();
                if !ws.is_empty() && text.contains(ws) {
                    return true;
                }
            }
        }
        false
    }

    /// Scrub all matching exact secrets and 6-char sliding windows from `text`.
    pub fn scrub_text(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        if guard.is_empty() {
            return text.to_string();
        }
        let mut out = text.to_string();
        for entry in guard.iter() {
            let exact = entry.exact.expose();
            if !exact.is_empty() && out.contains(exact) {
                out = out.replace(exact, EPHEMERAL_SECRET_REDACTED_MARKER);
            }
            for w in &entry.windows {
                let ws = w.expose();
                if !ws.is_empty() && out.contains(ws) {
                    out = out.replace(ws, EPHEMERAL_SECRET_REDACTED_MARKER);
                }
            }
        }
        out
    }

    /// Recursively scrub string values inside an arbitrary JSON payload in-place.
    pub fn scrub_value(&self, val: &mut Value) {
        if self.active_count() == 0 {
            return;
        }
        match val {
            Value::String(s) => {
                let scrubbed = self.scrub_text(s);
                if scrubbed != *s {
                    *s = scrubbed;
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    self.scrub_value(item);
                }
            }
            Value::Object(map) => {
                for (_, v) in map.iter_mut() {
                    self.scrub_value(v);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EXIT_POLICY;

    fn sample_snapshot() -> ScreenContextSnapshot {
        ScreenContextSnapshot {
            package: "com.example.shop".into(),
            screen_hash: "aaaa1111bbbb2222".into(),
            screen_dhash: Some(0x00FF_00FF_00FF_00FF),
            target: TargetGeometry {
                target_ref: Some("@e7".into()),
                bbox: Some([100, 400, 500, 480]),
                target_label_hash: Some(sha256_hex_str("Submit Order")),
            },
            action_class: ActionClass::Send,
            captured_at_ms: 1_000,
        }
    }

    #[test]
    fn screen_approval_binding_verifies_exact_and_bounded_dhash_and_blocks_drift() {
        let snap = sample_snapshot();
        let binding = ScreenApprovalBinding::bind_at("tok-1", &snap, 60, 10_000);

        // Exact live context within TTL passes.
        binding.verify_pre_dispatch(&snap, 20_000).unwrap();

        // Slight visual change (3 bits dHash Hamming distance <= 6) + 5px bbox jitter passes.
        let mut minor = snap.clone();
        minor.screen_hash = "different_exact_sha".into();
        minor.screen_dhash = Some(0x00FF_00FF_00FF_00F8); // 3 bits flipped
        minor.target.bbox = Some([104, 402, 504, 482]);
        binding.verify_pre_dispatch(&minor, 25_000).unwrap();

        // Expired token fails closed.
        let exp = binding.verify_pre_dispatch(&snap, 70_000).unwrap_err();
        assert_eq!(exp.code(), "APPROVAL_EXPIRED");
        assert_eq!(exp.exit_code(), EXIT_POLICY);

        // Package drift (app switch / overlay) fails closed with APPROVAL_CONTEXT_DRIFT.
        let mut pkg_drift = snap.clone();
        pkg_drift.package = "com.evil.overlay".into();
        let err = binding.verify_pre_dispatch(&pkg_drift, 20_000).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");

        // Visual overlay / tapjacking drift (dHash distance > 6) fails closed.
        let mut vis_drift = snap.clone();
        vis_drift.screen_hash = "overlay_sha".into();
        vis_drift.screen_dhash = Some(0xFFFF_00FF_00FF_00FF); // 8 bits flipped
        let err = binding.verify_pre_dispatch(&vis_drift, 20_000).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");

        // Bounding-box shift (notification pushed layout down 40px) fails closed.
        let mut box_drift = snap.clone();
        box_drift.target.bbox = Some([100, 440, 500, 520]);
        let err = binding.verify_pre_dispatch(&box_drift, 20_000).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");

        // Action-class escalation fails closed.
        let mut cls_drift = snap.clone();
        cls_drift.action_class = ActionClass::PayTransfer;
        let err = binding.verify_pre_dispatch(&cls_drift, 20_000).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");

        // Tampered binding digest fails closed.
        let mut tampered = binding.clone();
        tampered.package = "com.evil.overlay".into();
        let err = tampered
            .verify_pre_dispatch(&pkg_drift, 20_000)
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_BINDING_MISMATCH");
    }

    #[test]
    fn ephemeral_secret_scrubber_scrubs_exact_and_sliding_windows_and_expires() {
        let scrubber = EphemeralSecretScrubber::new();
        let val = ZeroizingSecret::new("example-test-placeholder");
        scrubber.register(&val, Some(Duration::from_secs(60)));
        assert_eq!(scrubber.active_count(), 1);

        // Exact match scrubbed.
        let s1 = scrubber.scrub_text("Typed example-test-placeholder into field");
        assert!(!s1.contains("example-test-placeholder"));
        assert!(s1.contains(EPHEMERAL_SECRET_REDACTED_MARKER));

        // Partial 6-char sliding-window echo (e.g. last-char reveal or truncated OCR) scrubbed.
        assert!(scrubber.contains_secret_fragment("••••••holder"));
        let s2 = scrubber.scrub_text("OCR saw ••••••holder on screen");
        assert!(!s2.contains("holder"));
        assert!(s2.contains(EPHEMERAL_SECRET_REDACTED_MARKER));

        // JSON payload scrubbing works recursively.
        let mut payload = json!({
            "elements": [{ "label": "example-test-placeholder" }],
            "logs": ["echoed placeh fragment"]
        });
        scrubber.scrub_value(&mut payload);
        let serialized = payload.to_string();
        assert!(!serialized.contains("example-test-placeholder"));
        assert!(!serialized.contains("placeh"));

        // Clear immediately drops all entries.
        scrubber.clear_all();
        assert_eq!(scrubber.active_count(), 0);
        assert_eq!(
            scrubber.scrub_text("example-test-placeholder"),
            "example-test-placeholder"
        );
    }
}
