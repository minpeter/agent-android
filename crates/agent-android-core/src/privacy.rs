//! Clean-room deterministic PII redaction & session-scoped pseudonymization engine.
//!
//! Covers 7 PII categories before any text or screenshot leaves the host for an LLM:
//! - `Credentials` (structural password / credential field hints)
//! - `Card` (12-19 digit Luhn mod-10 validated card numbers, negative-cue filtered)
//! - `Iban` (ISO 7064 mod-97-10 validated IBANs)
//! - `KoreanRrn` (Korean 주민등록번호 `YYMMDD-[1-8]XXXXXX`)
//! - `Phone` (Korean `010-XXXX-XXXX`, `02-...`, E.164 international)
//! - `Email` (standard email addresses)
//! - `AuthCode` (context-keyword gated 4-8 digit OTP / 인증번호)
//!
//! Coordinates directly with `agent_android_vision::mask_png_regions` by returning the
//! `BBox` of every UI element whose text changed during redaction.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

use agent_android_protocol::AxNode;
use agent_android_vision::{BBox, UiElement};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::error::{CoreError, CoreResult};

pub const PRIVACY_MODE_ENV: &str = "AGENT_ANDROID_PRIVACY_MODE";
const MAX_PSEUDONYM_ENTRIES: usize = 50_000;

#[inline]
fn is_zero_width_or_ignorable(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{00AD}' | '\u{2060}' | '\u{FEFF}'
    )
}

/// Apply Unicode NFKC normalization and strip zero-width / soft-hyphen obfuscation characters
/// (`\u{200B}-\u{200D}`, `\u{00AD}`, `\u{2060}`, `\u{FEFF}`) before PII or safety-keyword matching.
pub fn normalize_for_matching(input: &str) -> String {
    input
        .nfkc()
        .filter(|&c| !is_zero_width_or_ignorable(c))
        .collect()
}

/// Build an NFKC + zero-width-stripped string together with a per-byte mapping back to
/// `(orig_byte_start, orig_byte_end)` in `input` so regex matches on normalized text map
/// safely onto exact UTF-8 byte spans in the original string.
fn normalize_with_orig_map(input: &str) -> (String, Vec<(usize, usize)>) {
    let mut norm = String::with_capacity(input.len());
    let mut map: Vec<(usize, usize)> = Vec::with_capacity(input.len());
    for (orig_start, ch) in input.char_indices() {
        let orig_end = orig_start + ch.len_utf8();
        if is_zero_width_or_ignorable(ch) {
            continue;
        }
        for nch in std::iter::once(ch).nfkc() {
            if is_zero_width_or_ignorable(nch) {
                continue;
            }
            let mut buf = [0u8; 4];
            let encoded = nch.encode_utf8(&mut buf);
            norm.push_str(encoded);
            for _ in 0..encoded.len() {
                map.push((orig_start, orig_end));
            }
        }
    }
    (norm, map)
}

fn map_norm_span(map: &[(usize, usize)], start: usize, end: usize) -> Option<(usize, usize)> {
    if start >= end || end > map.len() {
        return None;
    }
    let orig_start = map[start].0;
    let orig_end = map[end - 1].1;
    (orig_start < orig_end).then_some((orig_start, orig_end))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PiiCategory {
    Credentials,
    Card,
    Iban,
    KoreanRrn,
    Phone,
    Email,
    AuthCode,
    SecretToken,
    PersonName,
    Address,
    BankAccount,
    GovernmentId,
}

impl PiiCategory {
    pub fn token(self) -> &'static str {
        match self {
            Self::Credentials => "CREDENTIAL",
            Self::Card => "CARD",
            Self::Iban => "IBAN",
            Self::KoreanRrn => "KR_RRN",
            Self::Phone => "PHONE",
            Self::Email => "EMAIL",
            Self::AuthCode => "OTP",
            Self::SecretToken => "SECRET",
            Self::PersonName => "PER",
            Self::Address => "ADDR",
            Self::BankAccount => "ACCT",
            Self::GovernmentId => "ID",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedactionMode {
    #[default]
    Irreversible,
    Pseudonymized,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PiiSpan {
    pub start: usize,
    pub end: usize,
    pub category: PiiCategory,
    /// Higher priority wins on overlap (`3 = Structural`, `2 = Deterministic`).
    pub priority: u8,
}

/// Returns `true` if `AGENT_ANDROID_PRIVACY_MODE=1|true|yes` is enabled in the environment.
pub fn privacy_mode_env_enabled() -> bool {
    std::env::var(PRIVACY_MODE_ENV)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Validate a credit/debit card digit string with Luhn mod-10.
pub fn luhn_valid(digits: &str) -> bool {
    let bytes: Vec<u32> = digits.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(12..=19).contains(&bytes.len()) {
        return false;
    }
    // Reject degenerate all-same-digit sequences (e.g. `0000000000000000` blank-frame dHashes).
    if bytes.iter().all(|&d| d == bytes[0]) {
        return false;
    }
    let mut sum = 0u32;
    let mut double = false;
    for &d in bytes.iter().rev() {
        let mut v = d;
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum.rem_euclid(10) == 0
}

/// Validate an IBAN via ISO 7064 mod-97-10 (`remainder == 1`).
pub fn iban_valid(candidate: &str) -> bool {
    let cleaned: String = candidate
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if !(15..=34).contains(&cleaned.len()) {
        return false;
    }
    let bytes = cleaned.as_bytes();
    if !bytes[0].is_ascii_alphabetic()
        || !bytes[1].is_ascii_alphabetic()
        || !bytes[2].is_ascii_digit()
        || !bytes[3].is_ascii_digit()
    {
        return false;
    }
    let rearranged = format!("{}{}", &cleaned[4..], &cleaned[..4]);
    let mut rem = 0u32;
    for ch in rearranged.chars() {
        if let Some(d) = ch.to_digit(10) {
            rem = (rem * 10 + d) % 97;
        } else if ch.is_ascii_uppercase() {
            let val = (ch as u32) - ('A' as u32) + 10;
            rem = (rem * 100 + val) % 97;
        } else {
            return false;
        }
    }
    rem == 1
}

/// Validate a Korean Resident Registration Number (`YYMMDD-[1-8]XXXXXX`) calendar date fields.
///
/// Validates month (`01..=12`) and exact calendar day for the century implied by the gender digit
/// (including leap-year Feb 29, rejecting impossible dates such as Feb 31 or Apr 31), WITHOUT
/// rejecting post-2020 random-suffix RRNs via the retired legacy mod-11 checksum.
pub fn korean_rrn_valid(candidate: &str) -> bool {
    let digits: Vec<u32> = candidate.chars().filter_map(|c| c.to_digit(10)).collect();
    if digits.len() != 13 {
        return false;
    }
    let yy = digits[0] * 10 + digits[1];
    let month = digits[2] * 10 + digits[3];
    let day = digits[4] * 10 + digits[5];
    let gender = digits[6];
    let century = match gender {
        1 | 2 | 5 | 6 => 1900,
        3 | 4 | 7 | 8 => 2000,
        _ => return false,
    };
    let year = century + yy;
    let is_leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    (1..=max_day).contains(&day)
}

fn email_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?-u:\b)[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,24}(?-u:\b)").unwrap()
    })
}

fn rrn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?-u:\b)\d{6}-[1-8]\d{6}(?-u:\b)").unwrap())
}

fn iban_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)(?-u:\b)[A-Z]{2}\d{2}[A-Z0-9]{11,30}(?-u:\b)").unwrap())
}

fn secret_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?x)
            (?-u:\b)sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}(?-u:\b)
            | (?-u:\b)gh[pousr]_[A-Za-z0-9_]{20,}(?-u:\b)
            | (?-u:\b)github_pat_[A-Za-z0-9_]{20,}(?-u:\b)
            | (?-u:\b)(?:AKIA|ASIA)[0-9A-Z]{16}(?-u:\b)
            | (?-u:\b)xox[baprs]-[A-Za-z0-9\-]{10,}(?-u:\b)
            | (?i)(?-u:\b)Bearer\s+[A-Za-z0-9._\-~+/]{12,}=*
            | (?-u:\b)eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}(?-u:\b)
            ",
        )
        .unwrap()
    })
}

fn secret_kv_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?i)(?-u:\b)(?:api[_\-]?key|access[_\-]?token|auth[_\-]?token|secret[_\-]?key|token|secret)\s*[:=]\s*["']?([A-Za-z0-9._\-+/]{12,})["']?"#,
        )
        .unwrap()
    })
}

fn card_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?-u:\b)(?:\d[ \-]?){12,18}\d(?-u:\b)").unwrap())
}

fn phone_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?x)
            (?:(?:\+\d{1,3}[\s\-]?)|(?-u:\b))(?:01[016789]|02|0[3-6]\d)[\s\-]?\d{3,4}[\s\-]?\d{4}(?-u:\b)
            | (?:\+1[\s\-.]?)?(?:\([2-9]\d{2}\)[\s\-.]?|(?-u:\b)[2-9]\d{2}[\s\-.])[2-9]\d{2}[\s\-.]\d{4}(?-u:\b)
            | \+[1-9]\d{0,2}[\s\-.]?(?:\(\d{1,4}\)[\s\-.]?)?\d{1,4}[\s\-.]\d{3,4}(?:[\s\-.]\d{2,4})?(?-u:\b)
            ",
        )
        .unwrap()
    })
}

fn has_clean_leading_ascii_boundary(s: &str, start: usize) -> bool {
    s[..start]
        .chars()
        .next_back()
        .is_none_or(|c| !c.is_ascii_alphanumeric())
}

fn otp_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:인증번호|보안코드|otp|verification code|passcode|pin)\s*[:：\-]?\s*\[?(\d{4,8})\]?")
            .unwrap()
    })
}

fn floor_char_boundary_compat(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary_compat(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn is_hidpi_scale_label(label: &str) -> bool {
    let Some(num) = label.strip_suffix('x') else {
        return false;
    };
    if num.is_empty() {
        return false;
    }
    let mut seen_dot = false;
    let mut seen_digit = false;
    for b in num.bytes() {
        if b.is_ascii_digit() {
            seen_digit = true;
        } else if b == b'.' && !seen_dot && seen_digit {
            seen_dot = true;
        } else {
            return false;
        }
    }
    seen_digit && !num.ends_with('.')
}

/// Returns `true` when an `@`-delimited token is an asset/HiDPI filename (e.g. `icon@2x.png`,
/// `avatar@3x.webp`, `logo@1.5x.svg`, `vector@2x.ai`) rather than an email address.
fn looks_like_asset_filename_not_email(matched: &str) -> bool {
    let Some((_, domain)) = matched.rsplit_once('@') else {
        return false;
    };
    let Some((host, ext)) = domain.rsplit_once('.') else {
        return false;
    };
    let host_lower = host.to_ascii_lowercase();
    let scale_prefix = host_lower
        .split(['-', '_', '~'])
        .next()
        .unwrap_or(host_lower.as_str());
    if !is_hidpi_scale_label(scale_prefix) {
        return false;
    }
    let ext_lower = ext.to_ascii_lowercase();
    matches!(
        ext_lower.as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "webp"
            | "gif"
            | "svg"
            | "avif"
            | "heic"
            | "heif"
            | "bmp"
            | "ico"
            | "tiff"
            | "tif"
            | "pdf"
            | "json"
            | "xml"
            | "mp4"
            | "mov"
            | "wav"
            | "mp3"
            | "ogg"
            | "flac"
            | "m4a"
            | "apk"
            | "dex"
            | "ipa"
            | "aab"
            | "wasm"
            | "css"
            | "html"
            | "htm"
            | "txt"
            | "log"
            | "yml"
            | "yaml"
            | "toml"
            | "psd"
            | "sketch"
            | "fig"
            | "eps"
            | "ttf"
            | "otf"
            | "woff"
            | "woff2"
            | "plist"
            | "dylib"
            | "so"
            | "ai"
    )
}

fn looks_like_formatted_card_pan(raw_match: &str) -> bool {
    // Standard grouped PAN layouts (`4-4-4-4`, `4-6-5`, `4-4-4-3`, `4-4-4-4-3`) are unmistakably
    // payment cards rather than opaque order/tracking IDs.
    let parts: Vec<&str> = raw_match
        .split([' ', '-'])
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() < 3 {
        return false;
    }
    let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
    matches!(
        lens.as_slice(),
        [4, 4, 4, 4] | [4, 6, 5] | [4, 4, 4, 3] | [4, 4, 4, 4, 3] | [4, 4, 4, 4, 2]
    )
}

fn has_negative_card_cue_near(norm: &str, match_start: usize, match_end: usize) -> bool {
    let matched = &norm[match_start..match_end];
    // Never suppress clearly formatted card PAN groups (e.g. `4532-0151-1283-0366`).
    if looks_like_formatted_card_pan(matched) {
        return false;
    }
    let pos_win_start = floor_char_boundary_compat(norm, match_start.saturating_sub(48));
    let pos_win_end = ceil_char_boundary_compat(norm, (match_end + 48).min(norm.len()));
    let pos_lower = norm[pos_win_start..pos_win_end].to_ascii_lowercase();
    let pos = [
        "card",
        "visa",
        "master",
        "amex",
        "debit",
        "credit",
        "카드번호",
        "신용카드",
        "체크카드",
    ];
    if pos.iter().any(|k| pos_lower.contains(k)) {
        return false;
    }
    // Only suppress an unformatted digit run when a negative cue directly labels THAT number
    // immediately before it (within 24 bytes, without crossing sentence/clause punctuation).
    let pre_start = floor_char_boundary_compat(norm, match_start.saturating_sub(24));
    let prefix = &norm[pre_start..match_start];
    let clause = prefix
        .rsplit(['.', '!', '?', ',', ';', '\n', '\r'])
        .next()
        .unwrap_or(prefix)
        .to_ascii_lowercase();
    let trimmed =
        clause.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, ':' | '：' | '#' | '-'));
    let neg = [
        "order",
        "order no",
        "order id",
        "order number",
        "tracking",
        "tracking no",
        "tracking number",
        "invoice",
        "waybill",
        "shipment",
        "serial",
        "imei",
        "주문번호",
        "운송장",
        "송장번호",
        "배송번호",
        "접수번호",
    ];
    neg.iter().any(|k| trimmed.ends_with(k))
}

pub fn is_credential_context(hint_or_id: &str) -> bool {
    let lower = normalize_for_matching(hint_or_id).to_ascii_lowercase();
    [
        "password",
        "passwd",
        "passcode",
        "비밀번호",
        "암호",
        "보안카드",
        "cvv",
        "cvc",
        "pin_code",
        "pin code",
        "secret_key",
        "api_key",
    ]
    .iter()
    .any(|k| lower.contains(k))
}

/// Detect all deterministic PII spans in `text` (after NFKC + zero-width stripping) and merge
/// overlapping spans by priority & length, returning exact UTF-8 byte spans into `text`.
/// Fast deterministic regex+structural PII/secret span detector (ZERO ONNX NER inference).
/// Safe to call on hot logging/trajectory paths without stalling Tokio workers.
pub fn detect_pii_spans_fast(text: &str, structural_credential: bool) -> Vec<PiiSpan> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    if structural_credential {
        return vec![PiiSpan {
            start: 0,
            end: text.len(),
            category: PiiCategory::Credentials,
            priority: 3,
        }];
    }

    let (norm, orig_map) = normalize_with_orig_map(text);
    if norm.trim().is_empty() {
        return Vec::new();
    }

    let mut spans: Vec<PiiSpan> = Vec::new();

    for m in secret_token_re().find_iter(&norm) {
        if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
            spans.push(PiiSpan {
                start,
                end,
                category: PiiCategory::SecretToken,
                priority: 3,
            });
        }
    }
    for cap in secret_kv_re().captures_iter(&norm) {
        if let Some(m) = cap.get(1) {
            if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
                spans.push(PiiSpan {
                    start,
                    end,
                    category: PiiCategory::SecretToken,
                    priority: 3,
                });
            }
        }
    }
    for m in email_re().find_iter(&norm) {
        if looks_like_asset_filename_not_email(m.as_str()) {
            continue;
        }
        if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
            spans.push(PiiSpan {
                start,
                end,
                category: PiiCategory::Email,
                priority: 2,
            });
        }
    }
    for m in rrn_re().find_iter(&norm) {
        if korean_rrn_valid(m.as_str()) {
            if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
                spans.push(PiiSpan {
                    start,
                    end,
                    category: PiiCategory::KoreanRrn,
                    priority: 2,
                });
            }
        }
    }
    for m in iban_re().find_iter(&norm) {
        if iban_valid(m.as_str()) {
            if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
                spans.push(PiiSpan {
                    start,
                    end,
                    category: PiiCategory::Iban,
                    priority: 2,
                });
            }
        }
    }
    for m in card_re().find_iter(&norm) {
        if has_negative_card_cue_near(&norm, m.start(), m.end()) {
            continue;
        }
        let digits: String = m.as_str().chars().filter(|c| c.is_ascii_digit()).collect();
        if luhn_valid(&digits) {
            if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
                spans.push(PiiSpan {
                    start,
                    end,
                    category: PiiCategory::Card,
                    priority: 2,
                });
            }
        }
    }
    for m in phone_re().find_iter(&norm) {
        if !has_clean_leading_ascii_boundary(&norm, m.start()) {
            continue;
        }
        if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
            spans.push(PiiSpan {
                start,
                end,
                category: PiiCategory::Phone,
                priority: 2,
            });
        }
    }
    for cap in otp_re().captures_iter(&norm) {
        if let Some(m) = cap.get(1) {
            if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
                spans.push(PiiSpan {
                    start,
                    end,
                    category: PiiCategory::AuthCode,
                    priority: 2,
                });
            }
        }
    }

    // Pure-Rust contextual Korean/English NER (zero ONNX overhead).
    spans.extend(crate::ner::detect_contextual_ner_spans(&norm, &orig_map));

    merge_overlaps(spans)
}

pub fn detect_pii_spans(text: &str, structural_credential: bool) -> Vec<PiiSpan> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    if structural_credential {
        return vec![PiiSpan {
            start: 0,
            end: text.len(),
            category: PiiCategory::Credentials,
            priority: 3,
        }];
    }
    let mut spans = detect_pii_spans_fast(text, false);
    spans.extend(crate::ner::detect_neural_ner_spans(text, None));
    merge_overlaps(spans)
}

fn merge_overlaps(mut spans: Vec<PiiSpan>) -> Vec<PiiSpan> {
    if spans.len() <= 1 {
        return spans;
    }
    // Highest priority first, then longest span, then earliest start.
    spans.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| (b.end - b.start).cmp(&(a.end - a.start)))
            .then_with(|| a.start.cmp(&b.start))
    });
    let mut kept: Vec<PiiSpan> = Vec::with_capacity(spans.len());
    for s in spans {
        let overlaps = kept.iter().any(|k| s.start < k.end && k.start < s.end);
        if !overlaps {
            kept.push(s);
        }
    }
    kept.sort_by_key(|s| s.start);
    kept
}

/// Bounded in-memory LRU session-scoped pseudonym store (never persisted to disk).
#[derive(Debug)]
pub struct PseudonymStore {
    forward: HashMap<(PiiCategory, String), String>,
    reverse: HashMap<String, String>,
    order: VecDeque<(PiiCategory, String, String)>,
    max_entries: usize,
    salt: [u8; 32],
}

impl Default for PseudonymStore {
    fn default() -> Self {
        Self::with_capacity(MAX_PSEUDONYM_ENTRIES)
    }
}

fn fresh_session_salt() -> [u8; 32] {
    let mut salt = [0u8; 32];
    salt[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    salt[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    salt
}

impl PseudonymStore {
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            forward: HashMap::new(),
            reverse: HashMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(1),
            salt: fresh_session_salt(),
        }
    }

    pub fn placeholder_for(&mut self, category: PiiCategory, original: &str) -> String {
        let key = (category, original.to_string());
        if let Some(existing) = self.forward.get(&key).cloned() {
            // Promote hit to MRU tail so active session tokens are not evicted by LRU.
            if let Some(pos) = self
                .order
                .iter()
                .position(|(c, o, _)| *c == category && o == original)
            {
                if let Some(item) = self.order.remove(pos) {
                    self.order.push_back(item);
                }
            }
            return existing;
        }
        let mut attempt: u32 = 0;
        let placeholder = loop {
            let mut h = Sha256::new();
            h.update(self.salt);
            h.update(category.token().as_bytes());
            h.update(b":");
            h.update(original.as_bytes());
            if attempt > 0 {
                h.update(b":");
                h.update(attempt.to_be_bytes());
            }
            let digest = h.finalize();
            let num = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
            let tag = encode_base36_5(num);
            let candidate = format!("<{}#{}>", category.token(), tag);
            if !self.reverse.contains_key(&candidate) {
                break candidate;
            }
            attempt = attempt.wrapping_add(1);
        };

        while self.order.len() >= self.max_entries {
            if let Some((old_cat, old_orig, old_ph)) = self.order.pop_front() {
                self.forward.remove(&(old_cat, old_orig));
                self.reverse.remove(&old_ph);
            }
        }
        self.forward.insert(key, placeholder.clone());
        self.reverse
            .insert(placeholder.clone(), original.to_string());
        self.order
            .push_back((category, original.to_string(), placeholder.clone()));
        placeholder
    }

    pub fn resolve(&self, placeholder: &str) -> Option<&str> {
        self.reverse.get(placeholder).map(String::as_str)
    }

    /// Strict placeholder reversal for write/type actions: refuses `[REDACTED:*]` or unknown
    /// `<TOKEN#xxxxx>` placeholders so redacted tokens are never literally typed into apps.
    pub fn substitute_strict(&self, input: &str) -> CoreResult<String> {
        static REDACTED_RE: OnceLock<Regex> = OnceLock::new();
        let red_re = REDACTED_RE.get_or_init(|| Regex::new(r"\[REDACTED:[A-Z_]+\]").unwrap());
        if red_re.is_match(input) {
            return Err(CoreError::policy(
                "REDACTED_TOKEN_REFUSED",
                "Refusing to write irreversible [REDACTED:*] placeholder into device input.",
            ));
        }
        static PH_RE: OnceLock<Regex> = OnceLock::new();
        let ph_re = PH_RE.get_or_init(|| Regex::new(r"<[A-Z_]+#[0-9a-z]{5}>").unwrap());
        let mut out = String::with_capacity(input.len());
        let mut last = 0usize;
        for m in ph_re.find_iter(input) {
            out.push_str(&input[last..m.start()]);
            let token = m.as_str();
            let resolved = self.resolve(token).ok_or_else(|| {
                CoreError::policy(
                    "UNRESOLVED_PSEUDONYM",
                    format!("Unknown or expired pseudonym placeholder '{token}'."),
                )
            })?;
            out.push_str(resolved);
            last = m.end();
        }
        out.push_str(&input[last..]);
        Ok(out)
    }
}

fn encode_base36_5(mut n: u32) -> String {
    const ALPHABET: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = [b'0'; 5];
    for slot in buf.iter_mut().rev() {
        *slot = ALPHABET[(n % 36) as usize];
        n /= 36;
    }
    String::from_utf8_lossy(&buf).to_string()
}

/// Fast deterministic regex+structural PII/secret redactor (zero ONNX NER overhead).
pub fn redact_text_fast(text: &str, structural_credential: bool) -> (String, bool) {
    let spans = detect_pii_spans_fast(text, structural_credential);
    if spans.is_empty() {
        return (text.to_string(), false);
    }
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for s in spans {
        out.push_str(&text[last..s.start]);
        out.push_str(&format!("[REDACTED:{}]", s.category.token()));
        last = s.end;
    }
    out.push_str(&text[last..]);
    let changed = out != text;
    (out, changed)
}

/// Fast deterministic secret-token-only redactor for non-secret technical hash/identifier fields
/// (e.g. `frame_dhash`, `sha256`, `observation_id`) where PAN/IBAN/phone/email detectors would
/// cause false positives, while still catching leaked bearer tokens, API keys, and JWTs.
pub fn redact_secret_tokens_only_fast(text: &str) -> (String, bool) {
    if text.trim().is_empty() {
        return (text.to_string(), false);
    }
    let (norm, orig_map) = normalize_with_orig_map(text);
    if norm.trim().is_empty() {
        return (text.to_string(), false);
    }
    let mut spans: Vec<PiiSpan> = Vec::new();
    for m in secret_token_re().find_iter(&norm) {
        if let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end()) {
            spans.push(PiiSpan {
                start,
                end,
                category: PiiCategory::SecretToken,
                priority: 3,
            });
        }
    }
    for cap in secret_kv_re().captures_iter(&norm) {
        if let Some(m) = cap.get(1)
            && let Some((start, end)) = map_norm_span(&orig_map, m.start(), m.end())
        {
            spans.push(PiiSpan {
                start,
                end,
                category: PiiCategory::SecretToken,
                priority: 3,
            });
        }
    }
    let spans = merge_overlaps(spans);
    if spans.is_empty() {
        return (text.to_string(), false);
    }
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for s in spans {
        out.push_str(&text[last..s.start]);
        out.push_str(&format!("[REDACTED:{}]", s.category.token()));
        last = s.end;
    }
    out.push_str(&text[last..]);
    let changed = out != text;
    (out, changed)
}

/// Fast deterministic toast redaction (zero ONNX NER overhead).
pub fn redact_toasts_fast(toasts: &mut [String]) -> usize {
    let mut changed = 0usize;
    for t in toasts.iter_mut() {
        let (red, ch) = redact_text_fast(t, false);
        if ch {
            *t = red;
            changed += 1;
        }
    }
    changed
}

/// Fast deterministic `UiElement` redaction + bounding box collection (zero ONNX NER overhead).
pub fn redact_elements_and_collect_bounds_fast(elements: &mut [UiElement]) -> Vec<BBox> {
    let mut flagged = Vec::new();
    let sibling_cred: Vec<bool> = elements
        .iter()
        .enumerate()
        .map(|(i, el)| {
            if el.role != "input" {
                return false;
            }
            if el.resource_id.as_deref().is_some_and(is_credential_context) {
                return true;
            }
            if i > 0 && is_credential_context(&elements[i - 1].label) {
                let prev_b = elements[i - 1].bounds;
                let dy = (el.bounds.y - prev_b.y).abs();
                if dy <= 220 {
                    return true;
                }
            }
            false
        })
        .collect();

    for (i, el) in elements.iter_mut().enumerate() {
        let structural = sibling_cred[i];
        let (redacted, changed) = redact_text_fast(&el.label, structural);
        if changed {
            el.label = redacted;
        }
        if changed || structural {
            flagged.push(el.bounds);
        }
    }
    flagged
}

/// Fast deterministic `AxNode` redaction + bounding box collection (zero ONNX NER overhead).
pub fn redact_ax_nodes_fast(nodes: &mut [AxNode]) -> Vec<BBox> {
    let mut flagged = Vec::new();
    let structural_flags: Vec<bool> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            if n.password {
                return true;
            }
            if n.role == "input" {
                if is_credential_context(&n.resource_id)
                    || is_credential_context(&n.hint)
                    || is_credential_context(&n.content_desc)
                    || (!n.labeled_by.is_empty() && is_credential_context(&n.labeled_by))
                {
                    return true;
                }
                if i > 0 && is_credential_context(&nodes[i - 1].label) {
                    let dy = (n.bounds.y - nodes[i - 1].bounds.y).abs();
                    if dy <= 220 {
                        return true;
                    }
                }
            }
            false
        })
        .collect();

    for (i, n) in nodes.iter_mut().enumerate() {
        let structural = structural_flags[i];
        let mut any_changed = false;
        for field in [&mut n.text, &mut n.label, &mut n.content_desc] {
            let (red, ch) = redact_text_fast(field, structural);
            if ch {
                *field = red;
                any_changed = true;
            }
        }
        for field in [&mut n.hint, &mut n.state_desc, &mut n.error] {
            if !field.is_empty() {
                let (red, ch) = redact_text_fast(field, false);
                if ch {
                    *field = red;
                    any_changed = true;
                }
            }
        }
        if any_changed || n.password || structural {
            let b = n.bounds;
            if b.width > 0 && b.height > 0 {
                flagged.push(BBox::new(b.x, b.y, b.width, b.height));
            }
        }
    }
    flagged
}

/// Redact PII in `text`, returning `(redacted_text, changed)`.
pub fn redact_text(
    text: &str,
    structural_credential: bool,
    mode: RedactionMode,
    mut store: Option<&mut PseudonymStore>,
) -> (String, bool) {
    let spans = detect_pii_spans(text, structural_credential);
    if spans.is_empty() {
        return (text.to_string(), false);
    }
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for s in spans {
        out.push_str(&text[last..s.start]);
        let orig = &text[s.start..s.end];
        let replacement = match (mode, store.as_deref_mut()) {
            (RedactionMode::Pseudonymized, Some(st)) => st.placeholder_for(s.category, orig),
            _ => format!("[REDACTED:{}]", s.category.token()),
        };
        out.push_str(&replacement);
        last = s.end;
    }
    out.push_str(&text[last..]);
    let changed = out != text;
    (out, changed)
}

/// Redact all `UiElement` labels in-place and return the `BBox` list of every modified or
/// structurally sensitive element for coordinated visual screenshot masking (`mask_png_regions`).
pub fn redact_elements_and_collect_bounds(
    elements: &mut [UiElement],
    mode: RedactionMode,
    mut store: Option<&mut PseudonymStore>,
) -> Vec<BBox> {
    let mut flagged = Vec::new();
    // Pre-identify input elements adjacent to a credential-cue sibling label (above or left).
    let sibling_cred: Vec<bool> = elements
        .iter()
        .enumerate()
        .map(|(i, el)| {
            if el.role != "input" {
                return false;
            }
            if el.resource_id.as_deref().is_some_and(is_credential_context) {
                return true;
            }
            if i > 0 && is_credential_context(&elements[i - 1].label) {
                let prev_b = elements[i - 1].bounds;
                let dy = (el.bounds.y - prev_b.y).abs();
                if dy <= 220 {
                    return true;
                }
            }
            false
        })
        .collect();

    for (i, el) in elements.iter_mut().enumerate() {
        let structural = sibling_cred[i];
        let (redacted, changed) = redact_text(&el.label, structural, mode, store.as_deref_mut());
        if changed {
            el.label = redacted;
        }
        // Always mask structurally sensitive / credential boxes even when `changed == false`
        // (e.g., `password=true` fields whose text was already emptied by `AgentHelper`).
        if changed || structural {
            flagged.push(el.bounds);
        }
    }
    flagged
}

/// Redact all sensitive text fields on `AxNode`s in-place (for `read`, `ax`, `find`, `scroll --until`,
/// and `observe`) and return bounding boxes of all redacted, `password=true`, or structural-credential
/// nodes so visual screenshot masking always covers them even when text is empty.
pub fn redact_ax_nodes(
    nodes: &mut [AxNode],
    mode: RedactionMode,
    mut store: Option<&mut PseudonymStore>,
) -> Vec<BBox> {
    let mut flagged = Vec::new();
    let structural_flags: Vec<bool> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            if n.password {
                return true;
            }
            if n.role == "input" {
                if is_credential_context(&n.resource_id)
                    || is_credential_context(&n.hint)
                    || is_credential_context(&n.content_desc)
                    || (!n.labeled_by.is_empty() && is_credential_context(&n.labeled_by))
                {
                    return true;
                }
                if i > 0 && is_credential_context(&nodes[i - 1].label) {
                    let dy = (n.bounds.y - nodes[i - 1].bounds.y).abs();
                    if dy <= 220 {
                        return true;
                    }
                }
            }
            false
        })
        .collect();

    for (i, n) in nodes.iter_mut().enumerate() {
        let structural = structural_flags[i];
        let mut any_changed = false;
        for field in [&mut n.text, &mut n.label, &mut n.content_desc] {
            let (red, ch) = redact_text(field, structural, mode, store.as_deref_mut());
            if ch {
                *field = red;
                any_changed = true;
            }
        }
        // Hints/state/errors are redacted for PII (never treated as structural password value themselves)
        for field in [&mut n.hint, &mut n.state_desc, &mut n.error] {
            if !field.is_empty() {
                let (red, ch) = redact_text(field, false, mode, store.as_deref_mut());
                if ch {
                    *field = red;
                    any_changed = true;
                }
            }
        }
        if any_changed || n.password || structural {
            let b = n.bounds;
            if b.width > 0 && b.height > 0 {
                flagged.push(BBox::new(b.x, b.y, b.width, b.height));
            }
        }
    }
    flagged
}

/// Redact toast strings in-place; returns `true` if any toast changed.
pub fn redact_toasts(
    toasts: &mut [String],
    mode: RedactionMode,
    mut store: Option<&mut PseudonymStore>,
) -> bool {
    let mut changed_any = false;
    for t in toasts.iter_mut() {
        let (red, ch) = redact_text(t, false, mode, store.as_deref_mut());
        if ch {
            *t = red;
            changed_any = true;
        }
    }
    changed_any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_luhn_card_iban_korean_rrn_phone_email_and_otp() {
        assert!(luhn_valid("4532015112830366"));
        assert!(!luhn_valid("4532015112830367"));
        assert!(iban_valid("DE89370400440532013000"));
        assert!(!iban_valid("DE89370400440532013001"));
        assert!(korean_rrn_valid("900101-1234567"));

        let sample = "이메일 test@example.com 전화 010-1234-5678 카드 4532-0151-1283-0366 주민 900101-1234567 인증번호: 482910";
        let (red, changed) = redact_text(sample, false, RedactionMode::Irreversible, None);
        assert!(changed);
        assert!(red.contains("[REDACTED:EMAIL]"));
        assert!(red.contains("[REDACTED:PHONE]"));
        assert!(red.contains("[REDACTED:CARD]"));
        assert!(red.contains("[REDACTED:KR_RRN]"));
        assert!(red.contains("[REDACTED:OTP]"));
        assert!(!red.contains("test@example.com"));
        assert!(!red.contains("482910"));

        // Negative card cue suppresses false positive on order/tracking numbers
        let order = "주문번호 4532015112830366 배송 조회";
        let (ord_red, ord_changed) = redact_text(order, false, RedactionMode::Irreversible, None);
        assert!(!ord_changed);
        assert_eq!(ord_red, order);
    }

    #[test]
    fn pseudonym_store_roundtrips_and_refuses_redacted_on_write() {
        let mut store = PseudonymStore::default();
        let (masked, changed) = redact_text(
            "Contact alice@example.com",
            false,
            RedactionMode::Pseudonymized,
            Some(&mut store),
        );
        assert!(changed);
        assert!(masked.contains("<EMAIL#"));
        assert_eq!(
            store.substitute_strict(&masked).unwrap(),
            "Contact alice@example.com"
        );
        assert_eq!(
            store
                .substitute_strict("send [REDACTED:CARD]")
                .unwrap_err()
                .code(),
            "REDACTED_TOKEN_REFUSED"
        );
        assert_eq!(
            store
                .substitute_strict("send <EMAIL#zzzzz>")
                .unwrap_err()
                .code(),
            "UNRESOLVED_PSEUDONYM"
        );
    }

    #[test]
    fn nfkc_zero_width_secret_tokens_lowercase_iban_lru_and_empty_password_bounds() {
        // 1. NFKC fullwidth & zero-width-obfuscated email + card + secret tokens
        let synth_jwt = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "abc123def456",
        ]
        .join(".");
        let obf = format!(
            "mail t\u{200B}est\u{FEFF}@example.com key s\u{200C}k-proj-1234567890abcdefGHIJ gh\u{200D}p_1234567890abcdefghij1234 AWS AKIAIOSFODNN7EXAMPLE slack xoxb-1234567890-abcdef Bearer {synth_jwt} api_key=superSecretValue12345 iban de89370400440532013000"
        );
        let (red, changed) = redact_text(&obf, false, RedactionMode::Irreversible, None);
        assert!(changed);
        assert!(!red.contains("example.com"));
        assert!(!red.contains("1234567890abcdefGHIJ"));
        assert!(!red.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!red.contains("xoxb-1234567890"));
        assert!(!red.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!red.contains("superSecretValue12345"));
        assert!(!red.contains("de89370400440532013000"));
        assert!(red.contains("[REDACTED:SECRET]"));
        assert!(red.contains("[REDACTED:EMAIL]"));
        assert!(red.contains("[REDACTED:IBAN]"));

        // 2. Empty password AxNode still produces a flagged BBox even when changed == false
        let mut nodes = vec![AxNode {
            role: "input".into(),
            password: true,
            text: String::new(),
            label: String::new(),
            bounds: agent_android_protocol::AxBounds::new(10, 20, 300, 60),
            ..Default::default()
        }];
        let flagged = redact_ax_nodes(&mut nodes, RedactionMode::Irreversible, None);
        assert_eq!(flagged.len(), 1);
        assert_eq!(flagged[0], BBox::new(10, 20, 300, 60));

        // 3. LRU eviction keeps recently-accessed pseudonym over older untouched one
        let mut lru = PseudonymStore::with_capacity(2);
        let p1 = lru.placeholder_for(PiiCategory::Email, "a@example.com");
        let p2 = lru.placeholder_for(PiiCategory::Email, "b@example.com");
        // Touch p1 -> p2 is now LRU
        let p1_again = lru.placeholder_for(PiiCategory::Email, "a@example.com");
        assert_eq!(p1, p1_again);
        let _p3 = lru.placeholder_for(PiiCategory::Email, "c@example.com");
        assert!(lru.resolve(&p1).is_some());
        assert!(lru.resolve(&p2).is_none());
    }

    #[test]
    fn pseudonym_store_uses_per_session_salt_and_handles_collisions() {
        let mut s1 = PseudonymStore::default();
        let mut s2 = PseudonymStore::default();
        let ph1 = s1.placeholder_for(PiiCategory::AuthCode, "123456");
        let ph2 = s2.placeholder_for(PiiCategory::AuthCode, "123456");
        assert_ne!(
            ph1, ph2,
            "independent sessions must not share deterministic unsalted placeholders"
        );
        // Same store stays stable for the same value.
        assert_eq!(s1.placeholder_for(PiiCategory::AuthCode, "123456"), ph1);

        // Simulate a direct tag collision in reverse table and verify collision probing avoids overwrite.
        let mut s3 = PseudonymStore::default();
        let target_ph = s3.placeholder_for(PiiCategory::Email, "first@example.com");
        // Reset forward map entry while keeping `target_ph` occupied by a different original.
        s3.forward.clear();
        s3.order.clear();
        s3.reverse
            .insert(target_ph.clone(), "occupant@example.com".into());
        let probed = s3.placeholder_for(PiiCategory::Email, "first@example.com");
        assert_ne!(probed, target_ph);
        assert_eq!(s3.resolve(&target_ph), Some("occupant@example.com"));
        assert_eq!(s3.resolve(&probed), Some("first@example.com"));
    }

    #[test]
    fn tightened_card_cue_redacts_real_pans_and_expands_phone_formats() {
        // Formatted PAN near "Order" must still be redacted (not suppressed by distant cue).
        let (red1, ch1) = redact_text(
            "Order confirmed! Paid with 4532-0151-1283-0366",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(ch1);
        assert!(red1.contains("[REDACTED:CARD]"));
        assert!(!red1.contains("4532-0151-1283-0366"));

        // Unformatted PAN in a separate clause after "주문번호" must still be redacted.
        let (red2, ch2) = redact_text(
            "주문번호 998123, 결제수단 4532015112830366",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(ch2);
        assert!(red2.contains("[REDACTED:CARD]"));

        // Non-Korean US & international phone numbers are redacted.
        for sample in [
            "Call +1-415-555-2671 now",
            "Reach us at (415) 555-2671",
            "UK office +44 20 7946 0958",
            "JP desk +81 3-1234-5678",
            "KR mobile +82-10-1234-5678",
        ] {
            let (red, ch) = redact_text(sample, false, RedactionMode::Irreversible, None);
            assert!(ch, "expected phone redaction for: {sample}");
            assert!(red.contains("[REDACTED:PHONE]"), "got: {red}");
        }
    }

    #[test]
    fn luhn_rejects_all_same_digit_sequences_and_preserves_real_pans() {
        assert!(!luhn_valid("0000000000000000"));
        assert!(!luhn_valid("000000000000"));
        assert!(!luhn_valid("999999999999999"));
        assert!(!luhn_valid("222222222222222222"));
        assert!(luhn_valid("4532015112830366"));

        let (out, changed) = redact_text_fast("dhash=0000000000000000", false);
        assert!(!changed);
        assert_eq!(out, "dhash=0000000000000000");
    }

    #[test]
    fn email_redactor_skips_hidpi_asset_filenames_but_redacts_real_emails() {
        for asset in [
            "assets/icon@2x.png",
            "avatar@3x.webp",
            "banner@1.5x.jpg",
            "sprite@2x.svg",
            "vector@3x.ai",
            "preview@2x.avif",
            "photo@2x.heic",
        ] {
            let (out, changed) = redact_text_fast(asset, false);
            assert!(
                !changed && out == asset,
                "asset filename should not be redacted as email: {asset} -> {out}"
            );
        }

        for email in [
            "alice@example.com",
            "alice@company.so",
            "founder@company.ai",
            "support@2x.com",
            "dev.user+tag@sub.example.io",
        ] {
            let (out, changed) = redact_text_fast(email, false);
            assert!(
                changed && out == "[REDACTED:EMAIL]",
                "real email must be redacted: {email} -> {out}"
            );
        }
    }

    #[test]
    fn lm01_korean_particles_rrn_calendar_validation_and_fast_contextual_ner() {
        // 1. Trailing Korean particles (`으로`, `로`, `입니다`, `에서`) must not break ASCII
        //    word-boundary detection on phone, email, or RRN.
        let (phone_red, phone_ch) = redact_text(
            "연락처 010-0000-0101으로 문자 보내주세요",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(phone_ch);
        assert_eq!(phone_red, "연락처 [REDACTED:PHONE]으로 문자 보내주세요");

        let (phone_from_red, phone_from_ch) = redact_text_fast("010-0000-0101에서 수신됨", false);
        assert!(phone_from_ch);
        assert_eq!(phone_from_red, "[REDACTED:PHONE]에서 수신됨");

        let (email_red, email_ch) = redact_text(
            "이메일 alias.u01@example.test로 회신 부탁드립니다",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(email_ch);
        assert_eq!(email_red, "이메일 [REDACTED:EMAIL]로 회신 부탁드립니다");

        let (rrn_red, rrn_ch) = redact_text(
            "주민번호 900101-1234567입니다",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(rrn_ch);
        assert_eq!(rrn_red, "주민번호 [REDACTED:KR_RRN]입니다");

        // 2. RRN validation enforces calendar date (month 01..12 & valid day including leap year)
        //    WITHOUT rejecting post-2020 random-suffix RRNs via legacy checksum.
        assert!(korean_rrn_valid("000229-3123456")); // 2000 is leap year
        assert!(korean_rrn_valid("201015-3918274")); // post-2020 random suffix (fails old mod-11)
        assert!(!korean_rrn_valid("900231-1234567")); // Feb 31 impossible
        assert!(!korean_rrn_valid("900431-1234567")); // Apr 31 impossible
        assert!(!korean_rrn_valid("990229-1234567")); // 1999 not leap year
        assert!(!korean_rrn_valid("901301-1234567")); // month 13 invalid
        assert!(!korean_rrn_valid("900010-1234567")); // month 00 invalid
        assert!(!korean_rrn_valid("900101-9234567")); // gender 9 invalid

        let (post2020_red, post2020_ch) = redact_text(
            "신규 번호 201015-3918274로 등록",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(post2020_ch);
        assert_eq!(post2020_red, "신규 번호 [REDACTED:KR_RRN]로 등록");

        let (feb31_out, feb31_ch) = redact_text(
            "잘못된 코드 900231-1234567입니다",
            false,
            RedactionMode::Irreversible,
            None,
        );
        assert!(!feb31_ch);
        assert_eq!(feb31_out, "잘못된 코드 900231-1234567입니다");

        // 3. `redact_text_fast` also wires pure-Rust contextual Korean NER.
        let (fast_ner, fast_ch) = redact_text_fast("수취인: 홍길동", false);
        assert!(fast_ch);
        assert!(fast_ner.contains("[REDACTED:PER]"), "got: {fast_ner}");
        assert!(!fast_ner.contains("홍길동"));
    }
}
