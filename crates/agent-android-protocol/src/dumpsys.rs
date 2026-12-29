//! Battle-tested Android 9–16 `dumpsys` parsers for foreground apps, `FLAG_SECURE`,
//! Keyguard/BiometricPrompt, multi-SIM/VoIP calls, heads-up banners, display geometry,
//! and external `UiAutomation` conflict detection.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use regex::Regex;

use crate::types::{
    ActivityRecordPid, AppExitInfoEntry, AuthState, BannerState, BatteryState, CallState,
    DevicePowerThermalTelemetry, DisplayState, DropboxCrashEntry, FlagSecureState, ForegroundState,
    NotificationEntry, StructuredNotification, SurfaceFlingerDisplay, ThermalSensorReading,
    ThermalSeverity, ThermalState, UiAutomationOwner,
};

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !item.is_empty() && !vec.contains(&item) {
        vec.push(item);
    }
}

/// Leading ASCII indentation depth (`' '` = 1, `'\t'` = 4).
///
/// Ignores non-ASCII whitespace such as CJK full-width spaces (`\u{3000}`) so verbatim body lines
/// cannot mimic indented `dumpsys` structural headers, and gives tabs enough weight to nest under
/// 2-space section headers.
fn line_indent(line: &str) -> usize {
    let mut indent = 0usize;
    for b in line.bytes() {
        match b {
            b' ' => indent += 1,
            b'\t' => indent += 4,
            _ => break,
        }
    }
    indent
}

fn extract_package_from_component(comp: &str) -> Option<String> {
    let trimmed = comp.trim();
    if trimmed.is_empty() {
        return None;
    }
    let pkg = trimmed.split('/').next().unwrap_or("").trim();
    if pkg.contains('.')
        && pkg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_')
    {
        Some(pkg.to_string())
    } else {
        None
    }
}

fn iter_window_blocks(windows_out: &str) -> Vec<(String, Vec<&str>)> {
    static WIN_HEADER_RE: OnceLock<Regex> = OnceLock::new();
    let re = WIN_HEADER_RE.get_or_init(|| {
        Regex::new(r"Window\s+#\d+\s+Window\{[0-9a-fA-F]+\s+u\d+\s+([^}]+)\}").unwrap()
    });
    let mut blocks = Vec::new();
    let mut cur_title: Option<String> = None;
    let mut cur_lines: Vec<&str> = Vec::new();

    for line in windows_out.lines() {
        if let Some(caps) = re.captures(line) {
            if let Some(t) = cur_title.take() {
                blocks.push((t, std::mem::take(&mut cur_lines)));
            }
            cur_title = Some(caps[1].trim().to_string());
            cur_lines.push(line);
        } else if cur_title.is_some() {
            cur_lines.push(line);
        }
    }
    if let Some(t) = cur_title {
        blocks.push((t, cur_lines));
    }
    blocks
}

fn contains_token_kv(text: &str, needle: &str) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = text[start..].find(needle) {
        let idx = start + rel;
        let boundary_before = idx == 0
            || matches!(
                bytes[idx - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'(' | b',' | b';' | b'['
            );
        if boundary_before {
            return true;
        }
        start = idx + needle.len();
    }
    false
}

fn is_window_block_visible(block: &str) -> bool {
    if block.contains("mViewVisibility=0x8") || block.contains("mViewVisibility=0x4") {
        return false;
    }
    if block.contains("isOnScreen=false")
        || block.contains("isVisible=false")
        || block.contains("isVisibleNow()=false")
        || block.contains("isReadyForDisplay()=false")
        || block.contains("isReadyForDisplay=false")
    {
        return false;
    }
    if block.contains("mHasSurface=false") && !block.contains("mHasSurface=true") {
        return false;
    }
    if (block.contains("mSurfaceShown=false") && !block.contains("mSurfaceShown=true"))
        || (block.contains("mShown=false") && !block.contains("mShown=true"))
        || (contains_token_kv(block, "shown=false") && !contains_token_kv(block, "shown=true"))
    {
        return false;
    }
    if block.contains("mHidden=true") && !block.contains("mHidden=false") {
        return false;
    }
    if block.contains("mDrawState=NO_SURFACE") && !block.contains("mDrawState=HAS_DRAWN") {
        return false;
    }
    if block.contains("mRemoving=true")
        || block.contains("mDestroying=true")
        || block.contains("mRemoved=true")
        || block.contains("mPolicyVisibility=false")
        || block.contains("mAppOpVisibility=false")
    {
        return false;
    }
    if block.contains("mVisibleRequested=false")
        && !block.contains("isVisible=true")
        && !block.contains("isOnScreen=true")
    {
        return false;
    }
    block.contains("isOnScreen=true")
        || block.contains("isVisible=true")
        || block.contains("mHasSurface=true")
        || block.contains("mDrawState=HAS_DRAWN")
        || block.contains("mViewVisibility=0x0")
        || (!block.contains("mHasSurface=") && !block.contains("isOnScreen="))
}

/// Android `WindowManager.LayoutParams.FLAG_SECURE` bit (`0x00002000`).
const WM_LAYOUT_FLAG_SECURE: u32 = 0x0000_2000;
/// SurfaceFlinger `layer_state_t::eLayerHidden` bit (`0x01`).
const SF_LAYER_FLAG_HIDDEN: u32 = 0x01;
/// SurfaceFlinger `layer_state_t::eLayerSecure` bit (`0x80`).
const SF_LAYER_FLAG_SECURE: u32 = 0x80;

/// Parse a `0x`-prefixed, `#`-prefixed, or Samsung One UI bare-hex `u32` flag word.
fn parse_hex_flag_token(raw: &str) -> Option<u32> {
    let token = raw
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '}' | ')' | ',' | ';' | ']' | '|'))
        .next()
        .unwrap_or("")
        .trim();
    let hex = token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))
        .or_else(|| token.strip_prefix('#'))
        .unwrap_or(token);
    if hex.is_empty() || hex.len() > 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

/// Returns `true` when a `Window #N` block sets `FLAG_SECURE` via `mSecure=true`,
/// named `FLAG_SECURE`, or hex/bare-hex `fl=` / `flags=` bit `0x00002000` (Samsung One UI).
fn window_block_has_flag_secure(block: &str) -> bool {
    if block.contains("mSecure=true") || block.contains("FLAG_SECURE") {
        return true;
    }
    let bytes = block.as_bytes();
    for key in ["fl=", "flags="] {
        let mut start = 0usize;
        while let Some(rel) = block[start..].find(key) {
            let idx = start + rel;
            let boundary_before = idx == 0
                || matches!(
                    bytes[idx - 1],
                    b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'(' | b',' | b';' | b'['
                );
            let value_start = idx + key.len();
            if boundary_before {
                if let Some(mask) = parse_hex_flag_token(&block[value_start..]) {
                    if (mask & WM_LAYOUT_FLAG_SECURE) != 0 {
                        return true;
                    }
                }
            }
            start = value_start;
        }
    }
    false
}

fn has_flag_word(text: &str, word: &str) -> bool {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|tok| tok == word)
}

/// Evaluate a SurfaceFlinger `layerFlags=` or `flags=` right-hand side.
/// Returns `(is_secure, is_hidden)` honoring both symbolic names (`OPAQUE | SECURE`)
/// and hex / bare-hex `layer_state_t` bitmasks (`0x80` = `eLayerSecure`, `0x01` = `eLayerHidden`).
fn parse_sf_flags_value(rhs: &str) -> (bool, bool) {
    let trimmed = rhs.trim();
    let mut is_secure = has_flag_word(trimmed, "SECURE");
    let mut is_hidden = has_flag_word(trimmed, "HIDDEN");
    if let Some(mask) = parse_hex_flag_token(trimmed) {
        if (mask & SF_LAYER_FLAG_SECURE) != 0 {
            is_secure = true;
        }
        if (mask & SF_LAYER_FLAG_HIDDEN) != 0 {
            is_hidden = true;
        }
    }
    (is_secure, is_hidden)
}

/// Parse a display section header line (`Display: mDisplayId=0`, `Display #2:`,
/// `DisplayContent displayId=2`, or standalone `mDisplayId=0`) into its logical display id.
fn parse_display_section_header(line: &str) -> Option<u32> {
    static HEADER_RE: OnceLock<Regex> = OnceLock::new();
    let re = HEADER_RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:Display\s*:\s*mDisplayId=(\d+)|Display\s+#(\d+)\b|DisplayContent\b[^\n]*?\bdisplayId=(\d+)|mDisplayId=(\d+)\b)",
        )
        .unwrap()
    });
    let caps = re.captures(line)?;
    caps.get(1)
        .or_else(|| caps.get(2))
        .or_else(|| caps.get(3))
        .or_else(|| caps.get(4))
        .and_then(|m| m.as_str().parse::<u32>().ok())
}

/// Split a `dumpsys` output into per-display sections keyed by `Some(display_id)`, keeping lines
/// before the first display header under `None`.
fn split_by_display_sections(dump: &str) -> (BTreeMap<Option<u32>, String>, bool) {
    let mut sections: BTreeMap<Option<u32>, String> = BTreeMap::new();
    let mut cur_display: Option<u32> = None;
    let mut saw_header = false;

    for line in dump.lines() {
        if let Some(did) = parse_display_section_header(line) {
            cur_display = Some(did);
            saw_header = true;
        }
        let entry = sections.entry(cur_display).or_default();
        entry.push_str(line);
        entry.push('\n');
    }
    (sections, saw_header)
}

/// Extract `(focused_window, focused_package, fallback_activity, visible_pkgs, has_win)` from a
/// single display-scoped slice of `dumpsys window`.
fn parse_window_focus_slice(
    windows_slice: &str,
) -> (
    Option<String>,
    Option<String>,
    Option<String>,
    Vec<String>,
    bool,
) {
    static CURRENT_FOCUS_RE: OnceLock<Regex> = OnceLock::new();
    static FOCUSED_APP_RE: OnceLock<Regex> = OnceLock::new();

    let current_focus_re = CURRENT_FOCUS_RE.get_or_init(|| {
        Regex::new(r"mCurrentFocus=Window\{[0-9a-fA-F]+\s+u\d+\s+([^}\n]+)\}").unwrap()
    });
    let focused_app_re = FOCUSED_APP_RE.get_or_init(|| {
        Regex::new(r"mFocusedApp=(?:AppWindowToken|ActivityRecord)\{[^\n]*?\su\d+\s+([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)").unwrap()
    });

    let mut focused_window: Option<String> = None;
    let mut focused_package: Option<String> = None;
    let mut focused_activity: Option<String> = None;
    let mut visible_packages: Vec<String> = Vec::new();
    let mut has_win = false;

    for caps in current_focus_re.captures_iter(windows_slice) {
        let title = caps[1].trim();
        if title.eq_ignore_ascii_case("null") {
            continue;
        }
        has_win = true;
        focused_window = Some(title.to_string());
        if let Some(pkg) = extract_package_from_component(title) {
            focused_package = Some(pkg.clone());
            push_unique(&mut visible_packages, pkg);
        }
    }

    for caps in focused_app_re.captures_iter(windows_slice) {
        let comp = caps[1].trim();
        has_win = true;
        if let Some(pkg) = extract_package_from_component(comp) {
            if focused_package.is_none() {
                focused_package = Some(pkg.clone());
            }
            if focused_activity.is_none() {
                focused_activity = Some(comp.to_string());
            }
            push_unique(&mut visible_packages, pkg);
        }
    }

    (
        focused_window,
        focused_package,
        focused_activity,
        visible_packages,
        has_win,
    )
}

/// Parse foreground package, activity, and visible multi-window packages from `dumpsys`.
///
/// On Android 15+ multi-display dumps (`Display: mDisplayId=...`), automatically scopes focus to
/// display `0` when display sections are present so virtual/secondary displays appearing before or
/// after display `0` never clobber display `0`'s focused window/package.
pub fn parse_foreground_state(activities_out: &str, windows_out: &str) -> ForegroundState {
    parse_foreground_state_for_display(activities_out, windows_out, None)
}

/// [`parse_foreground_state`] scoped to an explicit logical `target_display` (`None` prefers
/// display `0` when multi-display sections are present, falling back to non-0 only if display `0`
/// has no focus).
pub fn parse_foreground_state_for_display(
    activities_out: &str,
    windows_out: &str,
    target_display: Option<u32>,
) -> ForegroundState {
    static RESUMED_RE: OnceLock<Regex> = OnceLock::new();

    let resumed_re = RESUMED_RE.get_or_init(|| {
        Regex::new(
            r"(?:topResumedActivity|mResumedActivity|ResumedActivity)\s*[:=]\s*ActivityRecord\{[^\n]*?\su\d+\s+([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)",
        )
        .unwrap()
    });

    let mut primary_activity: Option<String> = None;
    let mut primary_package: Option<String> = None;
    let mut visible_packages: Vec<String> = Vec::new();

    let (act_sections, act_has_headers) = split_by_display_sections(activities_out);
    let selected_act_slices: Vec<&str> = if act_has_headers {
        match target_display {
            Some(did) => act_sections
                .get(&Some(did))
                .map(String::as_str)
                .into_iter()
                .collect(),
            None => {
                // Prefer display 0 first (plus unscoped preamble if display 0 has no resumed act),
                // then other displays only as fallback.
                let mut order = Vec::new();
                if let Some(s0) = act_sections.get(&Some(0)) {
                    order.push(s0.as_str());
                }
                if let Some(sp) = act_sections.get(&None) {
                    order.push(sp.as_str());
                }
                for (k, v) in &act_sections {
                    if *k != Some(0) && k.is_some() {
                        order.push(v.as_str());
                    }
                }
                order
            }
        }
    } else if target_display.is_none() || target_display == Some(0) {
        vec![activities_out]
    } else {
        Vec::new()
    };

    for slice in selected_act_slices {
        let mut slice_found = false;
        for caps in resumed_re.captures_iter(slice) {
            let comp = caps[1].trim().to_string();
            if let Some(pkg) = extract_package_from_component(&comp) {
                slice_found = true;
                if primary_activity.is_none() {
                    primary_activity = Some(comp);
                    primary_package = Some(pkg.clone());
                }
                push_unique(&mut visible_packages, pkg);
            }
        }
        // When unscoped on a multi-display activity dump, stop after the first display section
        // (display 0) that yielded a resumed activity so secondary displays don't pollute it.
        if act_has_headers && target_display.is_none() && slice_found {
            break;
        }
    }

    // Compute has_act BEFORE merging windows_out so source attribution is exact.
    let has_act = primary_package.is_some() || !visible_packages.is_empty();

    let (win_sections, win_has_headers) = split_by_display_sections(windows_out);
    let win_candidates: Vec<&str> = if win_has_headers {
        match target_display {
            Some(did) => win_sections
                .get(&Some(did))
                .map(String::as_str)
                .into_iter()
                .collect(),
            None => {
                let mut order = Vec::new();
                if let Some(s0) = win_sections.get(&Some(0)) {
                    order.push(s0.as_str());
                }
                if let Some(sp) = win_sections.get(&None) {
                    order.push(sp.as_str());
                }
                for (k, v) in &win_sections {
                    if *k != Some(0) && k.is_some() {
                        order.push(v.as_str());
                    }
                }
                order
            }
        }
    } else if target_display.is_none() || target_display == Some(0) {
        vec![windows_out]
    } else {
        Vec::new()
    };

    let mut focused_window: Option<String> = None;
    let mut focused_package: Option<String> = None;
    let mut has_win = false;

    for slice in win_candidates {
        let (fw, fp, fa, vpkgs, slice_has_win) = parse_window_focus_slice(slice);
        if slice_has_win {
            has_win = true;
            focused_window = fw;
            focused_package = fp;
            if primary_activity.is_none() {
                primary_activity = fa;
            }
            for pkg in vpkgs {
                push_unique(&mut visible_packages, pkg);
            }
            break;
        }
    }

    if primary_package.is_none() {
        primary_package = focused_package.clone();
    }

    let source = match (has_act, has_win) {
        (true, true) => "activities+windows",
        (true, false) => "activities",
        (false, true) => "windows",
        (false, false) => "none",
    }
    .to_string();

    ForegroundState {
        primary_package,
        primary_activity,
        visible_packages,
        focused_window,
        focused_package,
        source,
    }
}

/// Extract `ActivityRecord` -> hosting `ProcessRecord` PID mappings from `Hist #` entries in
/// `dumpsys activity activities` (Android 10–16).
pub fn parse_activity_record_pids(activities_out: &str) -> Vec<ActivityRecordPid> {
    static HIST_RE: OnceLock<Regex> = OnceLock::new();
    static PROC_RE: OnceLock<Regex> = OnceLock::new();

    let hist_re = HIST_RE.get_or_init(|| {
        Regex::new(
            r"\bHist\s+#\d+\s*:\s*ActivityRecord\{([0-9a-fA-F]+)\s+u(\d+)\s+([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)",
        )
        .unwrap()
    });
    let proc_re = PROC_RE.get_or_init(|| {
        Regex::new(r"ProcessRecord\{[0-9a-fA-F]+\s+(\d+):([^/\s}]+)(?:/[^}]*)?\}").unwrap()
    });

    let mut out: Vec<ActivityRecordPid> = Vec::new();
    let mut pending: Option<(String, u32, String, usize)> = None;

    for line in activities_out.lines() {
        let trimmed = line.trim();
        let indent = line_indent(line);

        if let Some(caps) = hist_re.captures(line) {
            let record_id = caps[1].to_string();
            let user_id = caps[2].parse::<u32>().ok().unwrap_or(0);
            let activity = caps[3].trim().to_string();
            // Handle rare single-line Hist + ProcessRecord.
            if let Some(pcaps) = proc_re.captures(line) {
                if let Ok(pid) = pcaps[1].parse::<u32>() {
                    if !out.iter().any(|e| e.record_id == record_id) {
                        out.push(ActivityRecordPid {
                            activity,
                            record_id,
                            pid,
                            process: pcaps[2].to_string(),
                            user_id: Some(user_id),
                        });
                    }
                    pending = None;
                    continue;
                }
            }
            pending = Some((record_id, user_id, activity, indent));
            continue;
        }

        if let Some((ref record_id, user_id, ref activity, hist_indent)) = pending {
            if !trimmed.is_empty() && indent <= hist_indent && !trimmed.starts_with("app=") {
                pending = None;
                continue;
            }
            if let Some(pcaps) = proc_re.captures(line) {
                if let Ok(pid) = pcaps[1].parse::<u32>() {
                    if !out.iter().any(|e| e.record_id == *record_id) {
                        out.push(ActivityRecordPid {
                            activity: activity.clone(),
                            record_id: record_id.clone(),
                            pid,
                            process: pcaps[2].to_string(),
                            user_id: Some(user_id),
                        });
                    }
                    pending = None;
                }
            }
        }
    }

    out
}

/// Resolve the hosting PID of the top resumed `ActivityRecord` by joining
/// `topResumedActivity`/`mResumedActivity`/`ResumedActivity` with `Hist #` `ProcessRecord` lines.
pub fn resolve_resumed_activity_pid(activities_out: &str) -> Option<ActivityRecordPid> {
    static RESUMED_ID_RE: OnceLock<Regex> = OnceLock::new();
    let resumed_re = RESUMED_ID_RE.get_or_init(|| {
        Regex::new(
            r"(?:topResumedActivity|mResumedActivity|ResumedActivity)\s*[:=]\s*ActivityRecord\{([0-9a-fA-F]+)\s+u\d+\s+([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)",
        )
        .unwrap()
    });

    let pids = parse_activity_record_pids(activities_out);
    if pids.is_empty() {
        return None;
    }

    for caps in resumed_re.captures_iter(activities_out) {
        let rec_id = &caps[1];
        let comp = caps[2].trim();
        if let Some(found) = pids
            .iter()
            .find(|p| p.record_id.eq_ignore_ascii_case(rec_id))
        {
            return Some(found.clone());
        }
        if let Some(found) = pids.iter().find(|p| p.activity == comp) {
            return Some(found.clone());
        }
    }

    None
}

/// Detect `FLAG_SECURE` windows from `dumpsys window windows` and optional `SurfaceFlinger`.
///
/// Honors visible `Window #N` blocks carrying `mSecure=true`, named `FLAG_SECURE`, or
/// hex / Samsung One UI bare-hex `fl=`/`flags=` bit `0x2000`, while excluding hidden /
/// non-drawn windows and non-flag layer names containing the substring `"SECURE"`.
pub fn parse_flag_secure(windows_out: &str, surfaceflinger_out: &str) -> FlagSecureState {
    let mut secure_windows = Vec::new();
    for (title, lines) in iter_window_blocks(windows_out) {
        let block = lines.join("\n");
        if !is_window_block_visible(&block) {
            continue;
        }
        if window_block_has_flag_secure(&block) {
            push_unique(&mut secure_windows, title);
        }
    }

    let mut secure_layers = Vec::new();
    let mut current_layer: Option<String> = None;
    let mut current_layer_hidden = false;
    let mut current_layer_secure = false;

    let flush_layer = |layer: &mut Option<String>,
                       hidden: &mut bool,
                       secure: &mut bool,
                       out: &mut Vec<String>| {
        if *secure && !*hidden {
            if let Some(name) = layer.take() {
                push_unique(out, name);
            }
        }
        *layer = None;
        *hidden = false;
        *secure = false;
    };

    for line in surfaceflinger_out.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("+ Layer") || trimmed.starts_with("Layer ") {
            flush_layer(
                &mut current_layer,
                &mut current_layer_hidden,
                &mut current_layer_secure,
                &mut secure_layers,
            );
            if let Some(open) = trimmed.find('(') {
                if let Some(close) = trimmed.rfind(')') {
                    if close > open + 1 {
                        current_layer = Some(trimmed[open + 1..close].trim().to_string());
                    }
                }
            }
            continue;
        }

        if let Some(rhs) = trimmed
            .strip_prefix("layerFlags=")
            .or_else(|| trimmed.strip_prefix("flags="))
        {
            let (is_sec, is_hid) = parse_sf_flags_value(rhs);
            if is_hid {
                current_layer_hidden = true;
            }
            if is_sec {
                if current_layer.is_some() {
                    current_layer_secure = true;
                } else if !is_hid {
                    push_unique(&mut secure_layers, trimmed.to_string());
                }
            }
        } else if trimmed.starts_with("isHidden=true") || trimmed.starts_with("hidden=true") {
            current_layer_hidden = true;
        } else if trimmed.starts_with("isSecure=true") || trimmed.starts_with("secure=true") {
            if current_layer.is_some() {
                current_layer_secure = true;
            }
        } else if trimmed.contains('|') {
            let mut cols = trimmed.split('|');
            let first_col = cols.next().unwrap_or("").trim();
            if !first_col.is_empty() {
                let mut row_secure = false;
                let mut row_hidden = false;
                for col in cols {
                    if has_flag_word(col, "SECURE") {
                        row_secure = true;
                    }
                    if has_flag_word(col, "HIDDEN") {
                        row_hidden = true;
                    }
                }
                if row_secure && !row_hidden {
                    push_unique(&mut secure_layers, first_col.to_string());
                }
            }
        }
    }
    flush_layer(
        &mut current_layer,
        &mut current_layer_hidden,
        &mut current_layer_secure,
        &mut secure_layers,
    );

    let sf_secure = !secure_layers.is_empty();
    let flag_secure = !secure_windows.is_empty() || sf_secure;
    FlagSecureState {
        flag_secure,
        capture_blocked: flag_secure,
        secure_windows,
        surfaceflinger_secure: sf_secure,
        secure_layers,
    }
}

const BIOMETRIC_MARKERS: &[&str] = &[
    "biometricprompt",
    "authcontainerview",
    "confirmdevicecredential",
    "com.samsung.android.biometrics",
    "samsungpass",
    "com.samsung.android.authfw",
    "keyguardbouncer",
];

/// Whether `dumpsys trust` reports the current user as locked.
///
/// Profiles have their own line and lock state: a locked Samsung Secure Folder prints
/// `deviceLocked=1` while the phone itself is unlocked. Anchors `(current)` to the
/// `TrustManagerService.dumpUser` header shape so profile names like `"Work (current)"` or
/// `Events:` log lines cannot spoof it. Wrapped continuation lines must be indented deeper
/// than the user header. When no `(current)` user block explicitly reports `deviceLocked=` /
/// `isDeviceLocked=`, falls back to any locked line (fail-safe).
fn is_current_user_locked(trust_out: &str) -> bool {
    static CURRENT_USER_RE: OnceLock<Regex> = OnceLock::new();
    let current_user_re = CURRENT_USER_RE.get_or_init(|| {
        Regex::new(r#"^\s*User\s+".*"\s+\(id=\d+,\s*flags=[^)]*\)\s+\(current\)(?::|\s*$)"#)
            .unwrap()
    });
    let has_lock_field =
        |line: &str| line.contains("deviceLocked=") || line.contains("isDeviceLocked=");
    let is_locked = |line: &str| {
        ["isDeviceLocked=true", "deviceLocked=true", "deviceLocked=1"]
            .iter()
            .any(|marker| line.contains(marker))
    };

    let lines: Vec<&str> = trust_out.lines().collect();
    let mut matched_current_with_field = false;
    let mut current_locked = false;

    for (i, line) in lines.iter().enumerate() {
        if !current_user_re.is_match(line) {
            continue;
        }
        let header_indent = line_indent(line);
        let mut block_has_field = false;
        let mut block_locked = false;
        for (offset, candidate) in lines[i..].iter().enumerate() {
            if offset > 0 {
                let trimmed = candidate.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.starts_with("User ")
                    || trimmed.starts_with("Events:")
                    || trimmed.starts_with("Enabled agents:")
                {
                    break;
                }
                if line_indent(candidate) <= header_indent {
                    break;
                }
            }
            if has_lock_field(candidate) {
                block_has_field = true;
                if is_locked(candidate) {
                    block_locked = true;
                }
            }
        }
        if block_has_field {
            matched_current_with_field = true;
            if block_locked {
                current_locked = true;
            }
        }
    }

    if matched_current_with_field {
        current_locked
    } else {
        lines.iter().copied().any(is_locked)
    }
}

/// Detect lockscreen / Keyguard and AOSP or Samsung One UI BiometricPrompt overlays.
pub fn parse_auth_state(
    policy_out: &str,
    trust_out: &str,
    windows_out: &str,
    biometric_out: &str,
    activities_out: &str,
) -> AuthState {
    let mut lock_reasons = Vec::new();
    let mut biometric_reasons = Vec::new();

    for (needle, reason) in [
        ("isStatusBarKeyguard=true", "policy:isStatusBarKeyguard"),
        ("mShowingLockscreen=true", "policy:mShowingLockscreen"),
        ("mDreamingLockscreen=true", "policy:mDreamingLockscreen"),
        ("isKeyguardLocked=true", "policy:isKeyguardLocked"),
    ] {
        if policy_out.contains(needle) {
            push_unique(&mut lock_reasons, reason.into());
        }
    }

    // Samsung One UI 8.5 / Android 16 prints `KeyguardServiceDelegate` / `KeyguardStateMonitor`
    // with `mIsShowing=true` or `showing=true` instead of `mShowingLockscreen=true`.
    if has_keyguard_showing_block(policy_out) {
        push_unique(&mut lock_reasons, "policy:KeyguardStateMonitor".into());
    }
    if has_keyguard_showing_block(windows_out) {
        push_unique(&mut lock_reasons, "windows:KeyguardStateMonitor".into());
    }

    if is_current_user_locked(trust_out) {
        push_unique(&mut lock_reasons, "trust:deviceLocked".into());
    }

    if activities_out.contains("mKeyguardShowing=true")
        || activities_out.contains("mShowingLockscreen=true")
    {
        push_unique(&mut lock_reasons, "activities:KeyguardController".into());
    }

    let fg = parse_foreground_state(activities_out, windows_out);
    for candidate in fg
        .primary_activity
        .iter()
        .chain(fg.primary_package.iter())
        .chain(fg.visible_packages.iter())
    {
        let lowered = candidate.to_ascii_lowercase();
        if BIOMETRIC_MARKERS.iter().any(|m| lowered.contains(m)) {
            push_unique(&mut biometric_reasons, format!("activity:{candidate}"));
        }
    }

    if windows_out.contains("mShowingLockscreen=true") {
        push_unique(&mut lock_reasons, "windows:mShowingLockscreen".into());
    }
    if windows_out.contains("isStatusBarKeyguard=true") {
        push_unique(&mut lock_reasons, "windows:isStatusBarKeyguard".into());
    }
    for (title, lines) in iter_window_blocks(windows_out) {
        let block = lines.join("\n");
        if !is_window_block_visible(&block) {
            continue;
        }
        let lowered = title.to_ascii_lowercase();
        if BIOMETRIC_MARKERS.iter().any(|m| lowered.contains(m)) {
            push_unique(&mut biometric_reasons, format!("window:{title}"));
        }
    }

    if biometric_out.contains("isAuthenticating=true")
        || biometric_out
            .to_ascii_lowercase()
            .contains("state=authenticating")
    {
        push_unique(&mut biometric_reasons, "biometric:authenticating".into());
    }

    let locked = !lock_reasons.is_empty();
    let biometric_prompt = !biometric_reasons.is_empty();
    AuthState {
        locked,
        biometric_prompt,
        auth_required: locked || biometric_prompt,
        lock_reasons,
        biometric_reasons,
        credential_type: None,
    }
}

/// Detect active or ringing cellular / VoIP calls across multi-SIM telephony & telecom.
pub fn parse_call_state(telephony_out: &str, telecom_out: &str) -> CallState {
    static PHONE_ID_RE: OnceLock<Regex> = OnceLock::new();
    static CALL_STATE_RE: OnceLock<Regex> = OnceLock::new();
    static TELECOM_STATE_RE: OnceLock<Regex> = OnceLock::new();

    let phone_re = PHONE_ID_RE.get_or_init(|| Regex::new(r"Phone Id\s*=\s*(\d+)").unwrap());
    let state_re = CALL_STATE_RE.get_or_init(|| Regex::new(r"\bmCallState\s*=\s*(\d+)").unwrap());
    let tc_re = TELECOM_STATE_RE.get_or_init(|| {
        Regex::new(
            r"\b(RINGING|ACTIVE|DIALING|CONNECTING|ON_HOLD|ANSWERED|SIMULATED_RINGING|AUDIO_PROCESSING|PULLING)\b",
        )
        .unwrap()
    });

    let mut phone_states = BTreeMap::new();
    let mut cur_phone = "0".to_string();
    let mut ringing = false;
    let mut offhook = false;

    for line in telephony_out.lines() {
        if let Some(c) = phone_re.captures(line) {
            cur_phone = c[1].to_string();
        }
        if let Some(c) = state_re.captures(line) {
            let val: i32 = c[1].parse().unwrap_or(0);
            phone_states.insert(cur_phone.clone(), val);
            if val == 1 {
                ringing = true;
            } else if val == 2 {
                offhook = true;
            }
        }
    }

    let mut telecom_calls = Vec::new();
    let mut is_voip = false;
    // Indent of the `mCalls:` header while inside that section. Live calls are nested below it;
    // siblings such as `mCallAudioManager:` hold the history of calls that already ended.
    let mut calls_indent: Option<usize> = None;
    let mut record_telecom_call = |fragment: &str| {
        if let Some(c) = tc_re.captures(fragment) {
            let st = c[1].to_string();
            if st == "RINGING" || st == "SIMULATED_RINGING" {
                ringing = true;
            } else {
                offhook = true;
            }
            let low = fragment.to_ascii_lowercase();
            if low.contains("voip=true") || low.contains("self_managed") || low.contains("self_mng")
            {
                is_voip = true;
            }
            push_unique(&mut telecom_calls, format!("{st}: {fragment}"));
        }
    };

    for line in telecom_out.lines() {
        let trimmed = line.trim();
        let indent = line_indent(line);
        if let Some(rest) = trimmed.strip_prefix("mCalls:") {
            calls_indent = Some(indent);
            let inline = rest.trim();
            if !inline.is_empty() {
                record_telecom_call(inline);
            }
            continue;
        }
        if let Some(header_indent) = calls_indent {
            if trimmed.is_empty() || indent <= header_indent {
                calls_indent = None;
                continue;
            }
            record_telecom_call(trimmed);
        }
    }

    let in_call = ringing || offhook;
    let state = if ringing {
        "ringing"
    } else if offhook {
        "offhook"
    } else {
        "idle"
    }
    .to_string();

    CallState {
        in_call,
        state,
        ringing,
        offhook,
        phone_states,
        telecom_calls,
        is_voip,
    }
}

/// Detect floating heads-up notifications & notification shade from `dumpsys`.
pub fn parse_banner_state(notification_out: &str, windows_out: &str) -> BannerState {
    let mut reasons = Vec::new();
    let mut banner_windows = Vec::new();

    let has_pinned_heads_up = notification_out.contains("hasPinnedHeadsUp=true")
        || notification_out.contains("mHasPinnedNotification=true");
    if has_pinned_heads_up {
        push_unique(&mut reasons, "notification:hasPinnedHeadsUp".into());
    }

    let mut shade_expanded = false;
    for (title, lines) in iter_window_blocks(windows_out) {
        let block = lines.join("\n");
        if !is_window_block_visible(&block) {
            continue;
        }
        let lowered = title.to_ascii_lowercase();
        if lowered.contains("headsup") || lowered.contains("briefpopup") {
            push_unique(&mut banner_windows, title.clone());
            push_unique(&mut reasons, format!("window:{title}"));
        } else if lowered.contains("notificationshade")
            && (block.contains("mViewVisibility=0x0") && block.contains("isFocused=true"))
        {
            shade_expanded = true;
            push_unique(&mut banner_windows, title.clone());
            push_unique(&mut reasons, format!("shade:{title}"));
        }
    }

    let has_banner = has_pinned_heads_up || !banner_windows.is_empty();
    BannerState {
        has_banner,
        has_pinned_heads_up,
        shade_expanded,
        banner_windows,
        reasons,
    }
}

fn viewport_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"DisplayViewport\{([^{}]*)\}").unwrap())
}

fn viewport_field<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    body.split(',').find_map(|part| {
        let (k, v) = part.split_once('=')?;
        (k.trim() == key).then(|| v.trim().trim_matches('\''))
    })
}

/// Pick `orientation=N` from the active primary (or `target_display`) `DisplayViewport{...}`,
/// skipping `isActive=false`, `valid=false` and negative-`physicalWidth` placeholders.
/// Returns the rotation and `display_out` with every viewport block removed.
fn active_viewport_rotation(
    display_out: &str,
    target_display: Option<u32>,
) -> (Option<u32>, String) {
    let re = viewport_re();
    let wanted = target_display.unwrap_or(0);
    let mut by_id: Option<u32> = None;
    let mut internal: Option<u32> = None;
    let mut any: Option<u32> = None;
    for caps in re.captures_iter(display_out) {
        let body = &caps[1];
        let field = |k: &str| viewport_field(body, k);
        if field("isActive") == Some("false") || field("valid") == Some("false") {
            continue;
        }
        let negative = [
            "physicalWidth",
            "physicalHeight",
            "deviceWidth",
            "deviceHeight",
        ]
        .iter()
        .any(|k| field(k).is_some_and(|v| v.starts_with('-')));
        if negative {
            continue;
        }
        let Some(orientation) = field("orientation")
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|o| *o <= 3)
        else {
            continue;
        };
        let display_id = field("displayId").and_then(|v| v.parse::<u32>().ok());
        if by_id.is_none() && display_id == Some(wanted) {
            by_id = Some(orientation);
        }
        if internal.is_none() && field("type") == Some("INTERNAL") {
            internal = Some(orientation);
        }
        if any.is_none() {
            any = Some(orientation);
        }
    }
    let rotation = if target_display.is_some() {
        by_id
    } else {
        by_id.or(internal).or(any)
    };
    (rotation, re.replace_all(display_out, "").into_owned())
}

/// Vivo / iQOO (OriginOS) prints `Viewport INTERNAL ... orientation=N` instead of
/// `DisplayViewport{...}`.
fn vivo_viewport_rotation(display_out: &str) -> Option<u32> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"Viewport\s+INTERNAL\b[^\n]*?\borientation\s*[=:]\s*([0-3])\b").unwrap()
    });
    re.captures(display_out)
        .and_then(|c| c[1].parse::<u32>().ok())
}

/// Parse physical/override resolution, density, and rotation from `wm` & `dumpsys display`.
pub fn parse_display_state(wm_size: &str, wm_density: &str, display_out: &str) -> DisplayState {
    parse_display_state_for(wm_size, wm_density, display_out, None)
}

/// [`parse_display_state`] scoped to a logical display id (`None` = primary display 0 /
/// active internal viewport).
pub fn parse_display_state_for(
    wm_size: &str,
    wm_density: &str,
    display_out: &str,
    target_display: Option<u32>,
) -> DisplayState {
    static PHYS_SIZE_RE: OnceLock<Regex> = OnceLock::new();
    static OVR_SIZE_RE: OnceLock<Regex> = OnceLock::new();
    static PHYS_DEN_RE: OnceLock<Regex> = OnceLock::new();
    static OVR_DEN_RE: OnceLock<Regex> = OnceLock::new();
    static SURF_ROT_RE: OnceLock<Regex> = OnceLock::new();
    static ROT_NAMED_RE: OnceLock<Regex> = OnceLock::new();

    let phys_size_re =
        PHYS_SIZE_RE.get_or_init(|| Regex::new(r"Physical size:\s*(\d+)x(\d+)").unwrap());
    let ovr_size_re =
        OVR_SIZE_RE.get_or_init(|| Regex::new(r"Override size:\s*(\d+)x(\d+)").unwrap());
    let phys_den_re = PHYS_DEN_RE.get_or_init(|| Regex::new(r"Physical density:\s*(\d+)").unwrap());
    let ovr_den_re = OVR_DEN_RE.get_or_init(|| Regex::new(r"Override density:\s*(\d+)").unwrap());
    let surf_rot_re = SURF_ROT_RE.get_or_init(|| {
        Regex::new(r"(?:SurfaceOrientation|mCurrentOrientation|orientation)\s*[:=]\s*([0-3])\b")
            .unwrap()
    });
    let rot_named_re =
        ROT_NAMED_RE.get_or_init(|| Regex::new(r"(?:ROTATION_|Rotation)(0|90|180|270)\b").unwrap());

    let physical = phys_size_re.captures(wm_size).map(|c| {
        (
            c[1].parse::<u32>().unwrap_or(0),
            c[2].parse::<u32>().unwrap_or(0),
        )
    });
    let ovr = ovr_size_re.captures(wm_size).map(|c| {
        (
            c[1].parse::<u32>().unwrap_or(0),
            c[2].parse::<u32>().unwrap_or(0),
        )
    });
    let physical_density = phys_den_re
        .captures(wm_density)
        .and_then(|c| c[1].parse::<u32>().ok());
    let override_density = ovr_den_re
        .captures(wm_density)
        .and_then(|c| c[1].parse::<u32>().ok());

    // Viewports are authoritative but only the active primary/target one counts; strip all
    // viewport blocks before the generic fallbacks so inactive (folded/off) panels never leak.
    let (viewport_rotation, display_rest) = active_viewport_rotation(display_out, target_display);
    let rotation = if let Some(r) = viewport_rotation {
        r
    } else if let Some(r) = vivo_viewport_rotation(&display_rest) {
        r
    } else if let Some(c) = rot_named_re.captures(&display_rest) {
        match &c[1] {
            "90" => 1,
            "180" => 2,
            "270" => 3,
            _ => 0,
        }
    } else if let Some(c) = surf_rot_re.captures(&display_rest) {
        c[1].parse::<u32>().unwrap_or(0)
    } else {
        0
    };
    let rotation_degrees = match rotation {
        1 => 90,
        2 => 180,
        3 => 270,
        _ => 0,
    };

    let base = ovr.or(physical);
    let (width, height) = match base {
        Some((bw, bh)) if rotation == 1 || rotation == 3 => (Some(bh), Some(bw)),
        Some((bw, bh)) => (Some(bw), Some(bh)),
        None => (None, None),
    };
    let orientation = match (width, height) {
        (Some(w), Some(h)) if w > h => "landscape",
        (Some(_), Some(_)) => "portrait",
        _ if rotation == 1 || rotation == 3 => "landscape",
        _ => "portrait",
    }
    .to_string();

    DisplayState {
        physical_width: physical.map(|p| p.0),
        physical_height: physical.map(|p| p.1),
        override_width: ovr.map(|p| p.0),
        override_height: ovr.map(|p| p.1),
        width,
        height,
        physical_density,
        override_density,
        density: override_density.or(physical_density),
        rotation,
        rotation_degrees,
        orientation,
    }
}

/// Detect whether another Android `UiAutomation` client is already registered on the device.
pub fn parse_active_uiautomation(
    processes_out: &str,
    accessibility_out: &str,
) -> UiAutomationOwner {
    static ACTIVE_INSTR_RE: OnceLock<Regex> = OnceLock::new();
    static COMP_RE: OnceLock<Regex> = OnceLock::new();

    let active_re = ACTIVE_INSTR_RE.get_or_init(|| {
        Regex::new(r"ActiveInstrumentation\{[^}]*\{([A-Za-z0-9_.]+)/([A-Za-z0-9_.$]+)\}").unwrap()
    });
    let comp_re = COMP_RE.get_or_init(|| {
        Regex::new(r"mClass=ComponentInfo\{([A-Za-z0-9_.]+)/([A-Za-z0-9_.$]+)\}").unwrap()
    });

    let mut pkg = None;
    let mut comp = None;
    if let Some(caps) = active_re
        .captures(processes_out)
        .or_else(|| comp_re.captures(processes_out))
    {
        pkg = Some(caps[1].to_string());
        comp = Some(format!("{}/{}", &caps[1], &caps[2]));
    }
    let has_conn = processes_out.contains("mUiAutomationConnection=")
        && !processes_out.contains("mUiAutomationConnection=null");
    if comp.is_some() && has_conn {
        return UiAutomationOwner {
            active: true,
            package: pkg,
            component: comp,
            source: "activity_processes".into(),
        };
    }

    if accessibility_out.contains("Ui Automation[") {
        let source = if comp.is_some() {
            "accessibility+processes"
        } else {
            "accessibility"
        }
        .to_string();
        return UiAutomationOwner {
            active: true,
            package: pkg,
            component: comp,
            source,
        };
    }

    UiAutomationOwner {
        active: false,
        package: pkg,
        component: comp,
        source: "none".into(),
    }
}

/// Detect `KeyguardStateMonitor` / `KeyguardServiceDelegate` `mIsShowing=true` or `showing=true`
/// in `dumpsys window policy` or `dumpsys window windows` (Samsung One UI 8.5 / Android 16).
fn has_keyguard_showing_block(dump: &str) -> bool {
    let mut in_keyguard_block = false;
    let mut block_indent: usize = 0;

    for line in dump.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = line_indent(line);
        if trimmed.starts_with("KeyguardStateMonitor")
            || trimmed.starts_with("KeyguardServiceDelegate")
        {
            in_keyguard_block = true;
            block_indent = indent;
            if trimmed.contains("mIsShowing=true") || trimmed.contains("showing=true") {
                return true;
            }
            continue;
        }
        if in_keyguard_block {
            if indent <= block_indent {
                in_keyguard_block = false;
                continue;
            }
            if trimmed.contains("mIsShowing=true") || trimmed.contains("showing=true") {
                return true;
            }
        }
    }
    false
}

/// Detect whether the soft keyboard (IME) is currently visible from `dumpsys input_method`.
///
/// Matches both AOSP `mInputShown=true` and OEM `isInputShown=true` variants so swipe/scroll
/// actions can dismiss Samsung Honeyboard / Gboard before gesturing instead of swipe-typing.
pub fn parse_ime_shown(input_method_out: &str) -> bool {
    input_method_out.contains("mInputShown=true") || input_method_out.contains("isInputShown=true")
}

#[derive(Default)]
struct SfDisplayBuilder {
    display: SurfaceFlingerDisplay,
    state_seen: bool,
}

fn upsert_sf_display<'a>(
    builders: &'a mut Vec<SfDisplayBuilder>,
    sf_id: &str,
) -> &'a mut SfDisplayBuilder {
    let pos = match builders.iter().position(|b| b.display.sf_id == sf_id) {
        Some(pos) => pos,
        None => {
            builders.push(SfDisplayBuilder {
                display: SurfaceFlingerDisplay {
                    sf_id: sf_id.to_string(),
                    ..SurfaceFlingerDisplay::default()
                },
                state_seen: false,
            });
            builders.len() - 1
        }
    };
    &mut builders[pos]
}

/// Parse SurfaceFlinger physical display ids (`dumpsys SurfaceFlinger --display-id`) and join
/// them with logical ids / names / power state from `cmd display get-displays` and
/// `dumpsys display` (`uniqueId="local:<sf_id>"`). 64-bit ids are kept as strings.
pub fn parse_surfaceflinger_display_ids(
    sf_display_id_out: &str,
    cmd_display_out: &str,
    dumpsys_display_out: &str,
) -> Vec<SurfaceFlingerDisplay> {
    static SF_RE: OnceLock<Regex> = OnceLock::new();
    static SF_NAME_RE: OnceLock<Regex> = OnceLock::new();
    static UNIQUE_RE: OnceLock<Regex> = OnceLock::new();
    static INFO_NAME_RE: OnceLock<Regex> = OnceLock::new();
    static INFO_ID_RE: OnceLock<Regex> = OnceLock::new();
    static MDISPLAY_RE: OnceLock<Regex> = OnceLock::new();
    static STATE_RE: OnceLock<Regex> = OnceLock::new();

    let sf_re = SF_RE.get_or_init(|| {
        Regex::new(r"^\s*Display\s+(\d+)\s*(?:\(HWC display (\d+)\))?\s*:?(.*)$").unwrap()
    });
    let sf_name_re = SF_NAME_RE.get_or_init(|| Regex::new(r#"displayName="([^"]*)""#).unwrap());
    let unique_re =
        UNIQUE_RE.get_or_init(|| Regex::new(r#"uniqueId[=:\s]+["']?local:(\d+)"#).unwrap());
    let info_name_re = INFO_NAME_RE
        .get_or_init(|| Regex::new(r#"(?:DisplayDeviceInfo|DisplayInfo)\{"([^"]*)""#).unwrap());
    let info_id_re = INFO_ID_RE.get_or_init(|| Regex::new(r"\bdisplayId[ =](\d+)").unwrap());
    let mdisplay_re = MDISPLAY_RE.get_or_init(|| Regex::new(r"\bmDisplayId=(\d+)").unwrap());
    let state_re = STATE_RE.get_or_init(|| {
        Regex::new(r"\bstate[ =](ON|OFF|DOZE_SUSPEND|DOZE|ON_SUSPEND|VR|UNKNOWN)\b").unwrap()
    });

    let mut builders: Vec<SfDisplayBuilder> = Vec::new();

    for line in sf_display_id_out.lines() {
        let Some(caps) = sf_re.captures(line) else {
            continue;
        };
        let rest = caps.get(3).map_or("", |m| m.as_str());
        let hwc = caps.get(2).and_then(|m| m.as_str().parse::<u32>().ok());
        if hwc.is_none() && !rest.contains("displayName=") && !rest.contains("port=") {
            continue;
        }
        let entry = upsert_sf_display(&mut builders, &caps[1]);
        if let Some(name) = sf_name_re.captures(rest) {
            if entry.display.name.is_empty() {
                entry.display.name = name[1].to_string();
            }
        }
        if hwc == Some(0) {
            entry.display.is_internal = true;
        }
    }

    for text in [cmd_display_out, dumpsys_display_out] {
        let mut ctx_logical: Option<u32> = None;
        for line in text.lines() {
            if !line.trim().is_empty() && !line.starts_with([' ', '\t']) {
                ctx_logical = None;
            }
            if let Some(c) = mdisplay_re.captures(line) {
                ctx_logical = c[1].parse::<u32>().ok();
            }
            let Some(uc) = unique_re.captures(line) else {
                continue;
            };
            let is_device_info = line.contains("DisplayDeviceInfo{");
            let logical = if is_device_info {
                None
            } else {
                info_id_re
                    .captures(line)
                    .and_then(|c| c[1].parse::<u32>().ok())
                    .or(ctx_logical)
            };
            let internal = line.contains("type INTERNAL")
                || line.contains("type=INTERNAL")
                || line.contains("FLAG_DEFAULT_DISPLAY");
            let state = state_re.captures(line).map(|c| c[1].to_string());
            let name = info_name_re.captures(line).map(|c| c[1].to_string());

            let entry = upsert_sf_display(&mut builders, &uc[1]);
            if entry.display.logical_id.is_none() {
                entry.display.logical_id = logical;
            }
            if let Some(name) = name {
                if entry.display.name.is_empty() {
                    entry.display.name = name;
                }
            }
            entry.display.is_internal |= internal;
            if let Some(state) = state {
                entry.state_seen = true;
                entry.display.active |= state == "ON";
            }
        }
    }

    let mut displays: Vec<SurfaceFlingerDisplay> = builders
        .into_iter()
        .map(|b| {
            let mut d = b.display;
            if !b.state_seen {
                d.active = d.logical_id.is_some();
            }
            d
        })
        .collect();
    displays.sort_by_key(|d| (d.logical_id.is_none(), d.logical_id.unwrap_or(u32::MAX)));
    displays
}

/// Map a logical display id to its SurfaceFlinger physical id. `None` auto-selects the active
/// internal panel (on foldables the one whose state is `ON`).
pub fn resolve_sf_display_id(
    displays: &[SurfaceFlingerDisplay],
    logical: Option<u32>,
) -> Option<String> {
    if let Some(id) = logical {
        if let Some(d) = displays.iter().find(|d| d.logical_id == Some(id)) {
            return Some(d.sf_id.clone());
        }
        if id != 0 {
            return None;
        }
    }
    displays
        .iter()
        .find(|d| d.is_internal && d.active)
        .or_else(|| {
            displays
                .iter()
                .find(|d| d.active && d.logical_id == Some(0))
        })
        .or_else(|| displays.iter().find(|d| d.logical_id == Some(0)))
        .or_else(|| displays.iter().find(|d| d.is_internal))
        .or_else(|| displays.first())
        .map(|d| d.sf_id.clone())
}

fn is_notification_record_header(line: &str) -> bool {
    let Some(rest) = line.trim_start().strip_prefix("NotificationRecord(0x") else {
        return false;
    };
    let Some((hex, tail)) = rest.split_once(':') else {
        return false;
    };
    !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
        && tail.trim_start().starts_with("pkg=")
}

fn is_public_notification_boundary(line: &str, header_indent: usize, extras_indent: usize) -> bool {
    let indent = line_indent(line);
    indent > header_indent
        && indent <= extras_indent
        && line.trim_start().starts_with("publicNotification=")
}

fn is_top_level_notification_section(line: &str) -> bool {
    let trimmed = line.trim_start();
    [
        "Snoozed notifications:",
        "Lights List:",
        "Ranking Config:",
        "AggregatedStats{",
        "mArchive=",
        "Notification Listeners:",
        "Zen Mode:",
        "Notification Policy:",
        "Notification History:",
    ]
    .iter()
    .any(|prefix| trimmed.starts_with(prefix))
}

fn is_known_notification_field(trimmed: &str) -> bool {
    trimmed == "extras={"
        || [
            "vis=",
            "vibrate=",
            "sound=",
            "defaults=",
            "flags=",
            "color=",
            "category=",
            "groupKey=",
            "sortKey=",
            "actions=",
            "mActions=",
            "contentIntent=",
            "deleteIntent=",
            "fullScreenIntent=",
            "contentView=",
            "bigContentView=",
            "headsUpContentView=",
            "icon=",
            "number=",
            "ledARGB=",
            "audioStreamType=",
            "audioAttributes=",
            "when=",
            "postTime=",
            "mCreationTimeMs=",
            "mRankingTimeMs=",
            "channel=",
            "mChannel=",
            "effectiveNotificationChannel=",
            "isGroupSummary=",
            "key=",
            "uid=",
            "opPkg=",
        ]
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
}

fn is_closing_brace_at(line: &str, expected_indent: usize) -> bool {
    line_indent(line) == expected_indent
        && line.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\r')) == "}"
}

/// Locate `(open_idx, close_idx, extras_indent)` for the primary `extras={ ... }` section inside
/// a `NotificationRecord` block (stopping before any sibling `publicNotification=` section so
/// `notification=`'s `extras` never swallows `publicNotification=`'s `extras`). Picks the last
/// closing `}` at `extras_indent` before that boundary so an inner `}` in a code/JSON body never
/// prematurely closes `extras={`. When `extras={` is unclosed (truncated dump), `close_idx == limit`.
fn find_extras_range(block: &[&str]) -> Option<(usize, usize, usize)> {
    let header_indent = block.first().copied().map_or(0, line_indent);
    let open_idx = block
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, line)| line_indent(line) > header_indent && line.trim() == "extras={")
        .map(|(i, _)| i)?;
    let extras_indent = line_indent(block[open_idx]);
    let limit = block
        .iter()
        .enumerate()
        .skip(open_idx + 1)
        .find(|(_, line)| is_public_notification_boundary(line, header_indent, extras_indent))
        .map(|(i, _)| i)
        .unwrap_or(block.len());
    let close_idx = block[..limit]
        .iter()
        .enumerate()
        .skip(open_idx + 1)
        .rev()
        .find(|(_, line)| is_closing_brace_at(line, extras_indent))
        .map(|(i, _)| i)
        .unwrap_or(limit);
    Some((open_idx, close_idx, extras_indent))
}

/// Exclusive end of the `NotificationRecord(...)` block whose header is `lines[start]`.
///
/// Text fields (`tickerText=` and `extras={ ... }`) are printed verbatim, so their continuation
/// lines can have any indentation. Inside `extras={ ... }`, the last closing brace at the opening
/// indentation before `publicNotification=`, the next `NotificationRecord(`, or a top-level
/// section ends the section.
fn notification_block_end(lines: &[&str], start: usize) -> usize {
    let header_indent = line_indent(lines[start]);
    let mut end = start + 1;
    let mut ticker_indent: Option<usize> = None;
    while end < lines.len() {
        let line = lines[end];
        let indent = line_indent(line);
        if is_notification_record_header(line) {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() && indent <= header_indent {
            if is_top_level_notification_section(line) || ticker_indent.is_none() {
                break;
            }
            end += 1;
            continue;
        }
        if let Some(t_indent) = ticker_indent {
            if indent == t_indent && is_known_notification_field(trimmed) {
                ticker_indent = None;
            } else {
                end += 1;
                continue;
            }
        }
        if trimmed.starts_with("tickerText=") && trimmed != "tickerText=null" {
            ticker_indent = Some(indent);
            end += 1;
            continue;
        }
        if trimmed == "extras={" && indent > header_indent {
            let extras_indent = indent;
            let mut limit = end + 1;
            while limit < lines.len() {
                let candidate = lines[limit];
                let c_indent = line_indent(candidate);
                if is_notification_record_header(candidate) {
                    break;
                }
                if is_public_notification_boundary(candidate, header_indent, extras_indent) {
                    break;
                }
                let ct = candidate.trim();
                if !ct.is_empty()
                    && c_indent <= header_indent
                    && is_top_level_notification_section(candidate)
                {
                    break;
                }
                limit += 1;
            }
            let close = (end + 1..limit)
                .rev()
                .find(|&idx| is_closing_brace_at(lines[idx], extras_indent));
            if let Some(close_idx) = close {
                end = close_idx + 1;
                continue;
            }
            return limit;
        }
        end += 1;
    }
    end
}

fn is_valid_extra_type_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'[' | b']' | b'.'))
}

fn is_valid_extra_rhs(rhs: &str) -> bool {
    let trimmed = rhs.trim();
    if trimmed == "null" {
        return true;
    }
    if let Some(pos) = trimmed.find(" (")
        && is_valid_extra_type_name(&trimmed[..pos])
    {
        return true;
    }
    if let Some(pos) = trimmed.find(" [")
        && is_valid_extra_type_name(&trimmed[..pos])
    {
        return true;
    }
    if let Some(pos) = trimmed.find('[')
        && pos > 0
        && is_valid_extra_type_name(&trimmed[..pos])
    {
        return true;
    }
    false
}

fn split_extra_header(trimmed_start: &str) -> Option<(&str, &str)> {
    let (k, rhs) = trimmed_start.split_once('=')?;
    let k = k.trim_end();
    if k.is_empty() {
        return None;
    }
    is_valid_extra_rhs(rhs).then_some((k, rhs))
}

/// Extract the non-body metadata lines of a `NotificationRecord` block (excluding all
/// `extras={ ... }` contents — both primary and `publicNotification=` — and `tickerText=`
/// body/continuation lines) so notification text can never forge `postTime=`, `mCreationTimeMs=`,
/// `ONGOING_EVENT`, `category=`, `flags=`, or channel metadata.
fn notification_meta_lines<'a>(block: &'a [&'a str]) -> Vec<&'a str> {
    let header_indent = block.first().copied().map_or(0, line_indent);
    let mut out = Vec::with_capacity(block.len());
    let mut ticker_indent: Option<usize> = None;
    let mut i = 0;

    while i < block.len() {
        let line = block[i];
        if i == 0 {
            out.push(line);
            i += 1;
            continue;
        }
        let trimmed = line.trim();
        let indent = line_indent(line);
        if let Some(t_indent) = ticker_indent {
            if indent == t_indent && is_known_notification_field(trimmed) {
                ticker_indent = None;
            } else {
                i += 1;
                continue;
            }
        }
        if trimmed == "extras={" && indent > header_indent {
            let extras_indent = indent;
            let limit = block
                .iter()
                .enumerate()
                .skip(i + 1)
                .find(|(_, cand)| {
                    is_public_notification_boundary(cand, header_indent, extras_indent)
                })
                .map(|(idx, _)| idx)
                .unwrap_or(block.len());
            let close = (i + 1..limit)
                .rev()
                .find(|&idx| is_closing_brace_at(block[idx], extras_indent));
            i = close.map_or(limit, |c| c + 1);
            continue;
        }
        if trimmed.starts_with("tickerText=") {
            if trimmed != "tickerText=null" {
                ticker_indent = Some(indent);
            }
            i += 1;
            continue;
        }
        out.push(line);
        i += 1;
    }
    out
}

fn notification_extra(block: &[&str], key: &str) -> String {
    let (slice, expected_indent) =
        if let Some((open_idx, close_idx, extras_indent)) = find_extras_range(block) {
            let slice = &block[open_idx + 1..close_idx];
            let entry_indent = slice.iter().find_map(|line| {
                let indent = line_indent(line);
                if indent > extras_indent && split_extra_header(line.trim_start()).is_some() {
                    Some(indent)
                } else {
                    None
                }
            });
            (slice, entry_indent)
        } else {
            let slice = block.get(1..).unwrap_or(&[]);
            let entry_indent = slice
                .iter()
                .find_map(|line| split_extra_header(line.trim_start()).map(|_| line_indent(line)));
            (slice, entry_indent)
        };

    let Some(entry_indent) = expected_indent else {
        return String::new();
    };

    let header_key_at = |idx: usize| -> Option<&str> {
        let line = slice.get(idx)?;
        if line_indent(line) != entry_indent {
            return None;
        }
        split_extra_header(line.trim_start()).map(|(k, _)| k)
    };

    // Pre-index the last occurrence of every candidate header key at `entry_indent` in O(N) so
    // duplicate-key boundary validation stays O(1) even on large adversarial dumps.
    let mut last_header_idx: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::new();
    for idx in 0..slice.len() {
        if let Some(k) = header_key_at(idx) {
            last_header_idx.insert(k, idx);
        }
    }

    let mut seen_keys = std::collections::HashSet::new();
    let mut i = 0;
    while i < slice.len() {
        let line = slice[i];
        if line_indent(line) != entry_indent {
            i += 1;
            continue;
        }
        let Some((cur_key, first)) = split_extra_header(line.trim_start()) else {
            i += 1;
            continue;
        };
        seen_keys.insert(cur_key);

        let is_boundary = |next_idx: usize, multiline: bool| -> bool {
            if next_idx >= slice.len() {
                return true;
            }
            let Some(next_key) = header_key_at(next_idx) else {
                return false;
            };
            // Android Bundle keys are unique, so a previously seen key cannot begin a new
            // entry. Inside a multi-line value, a spoofed line whose key also appears later
            // at entry_indent cannot prematurely terminate the enclosing value either.
            if seen_keys.contains(next_key) {
                return false;
            }
            if multiline
                && last_header_idx
                    .get(next_key)
                    .is_some_and(|&last_pos| last_pos > next_idx)
            {
                return false;
            }
            true
        };

        let mut next_i = i + 1;
        let mut parsed_value: Option<String> = None;

        if first.trim() == "null" {
            parsed_value = Some(String::new());
        } else if let Some(open) = first.find(" (") {
            let type_name = first[..open].trim_start();
            if type_name.ends_with("[]") {
                // Array extras (e.g. `android.textLines=CharSequence[] (2)`) are followed by
                // deeper `[n] ...` lines without a closing `)`; advance to the next top-level
                // extra header at `entry_indent` so the following extra is never consumed.
                next_i = ((i + 1)..slice.len())
                    .find(|&idx| header_key_at(idx).is_some())
                    .unwrap_or(slice.len());
            } else if is_valid_extra_type_name(type_name)
                && let Some(last) = (i..slice.len())
                    .find(|&j| slice[j].trim_end().ends_with(')') && is_boundary(j + 1, j > i))
            {
                next_i = last + 1;
                if cur_key == key {
                    let mut value = first[open + 2..].to_string();
                    for cont in &slice[i + 1..=last] {
                        value.push('\n');
                        value.push_str(cont);
                    }
                    if let Some(stripped) = value.trim_end().strip_suffix(')') {
                        parsed_value = Some(stripped.to_string());
                    }
                }
            }
        }

        if cur_key == key {
            return parsed_value.unwrap_or_else(|| first.trim().to_string());
        }
        i = next_i;
    }

    String::new()
}

/// Parse posted notifications from `dumpsys notification --noredact`.
///
/// Each `NotificationRecord(...)` block yields package, key, `android.title`/`android.text`
/// extras (falling back to `android.bigText`), post time, ongoing flag and category. Records
/// repeated across dump sections are de-duplicated by key.
pub fn parse_notifications(dumpsys_notification_noredact: &str) -> Vec<NotificationEntry> {
    static PKG_RE: OnceLock<Regex> = OnceLock::new();
    static KEY_RE: OnceLock<Regex> = OnceLock::new();
    static FLAGS_RE: OnceLock<Regex> = OnceLock::new();
    static CATEGORY_RE: OnceLock<Regex> = OnceLock::new();
    static TIME_RE: OnceLock<Regex> = OnceLock::new();

    let pkg_re = PKG_RE.get_or_init(|| Regex::new(r"\bpkg=([A-Za-z0-9_.]+)").unwrap());
    let key_re = KEY_RE.get_or_init(|| Regex::new(r"\bkey=(\S+)").unwrap());
    let flags_re = FLAGS_RE.get_or_init(|| Regex::new(r"\bflags=0x([0-9a-fA-F]+)").unwrap());
    let category_re = CATEGORY_RE.get_or_init(|| Regex::new(r"\bcategory=([A-Za-z_]+)").unwrap());
    let time_re = TIME_RE.get_or_init(|| {
        Regex::new(r"\b(postTime|when|mCreationTimeMs|mRankingTimeMs)=(\d{10,})").unwrap()
    });

    let lines: Vec<&str> = dumpsys_notification_noredact.lines().collect();
    let mut entries: Vec<NotificationEntry> = Vec::new();
    let mut idx = 0;
    while idx < lines.len() {
        let header = lines[idx];
        if !is_notification_record_header(header) {
            idx += 1;
            continue;
        }
        let end = notification_block_end(&lines, idx);
        let block = &lines[idx..end];
        idx = end;

        let meta_lines = notification_meta_lines(block);
        let package = pkg_re
            .captures(header)
            .map(|c| c[1].to_string())
            .unwrap_or_default();
        let key = meta_lines[1..]
            .iter()
            .find_map(|l| l.trim().strip_prefix("key="))
            .map(|k| k.trim().to_string())
            .or_else(|| {
                key_re
                    .captures(header)
                    .map(|c| c[1].trim_end_matches(':').to_string())
            })
            .unwrap_or_default();
        let title = notification_extra(block, "android.title");
        let mut text = notification_extra(block, "android.text");
        if text.is_empty() {
            text = notification_extra(block, "android.bigText");
        }
        let meta_joined = meta_lines.join("\n");
        let posted_at_ms = ["postTime", "when", "mCreationTimeMs", "mRankingTimeMs"]
            .iter()
            .find_map(|wanted| {
                time_re
                    .captures_iter(&meta_joined)
                    .find(|c| &c[1] == *wanted)
                    .and_then(|c| c[2].parse::<i64>().ok())
                    .filter(|v| *v > 0)
            });
        let flags = flags_re
            .captures(&meta_joined)
            .and_then(|c| u64::from_str_radix(&c[1], 16).ok())
            .unwrap_or(0);
        let ongoing = (flags & 0x2) != 0 || meta_joined.contains("ONGOING_EVENT");
        let category = category_re
            .captures(&meta_joined)
            .map(|c| c[1].to_string())
            .filter(|c| c != "null")
            .unwrap_or_default();

        let duplicate = entries.iter().any(|e| {
            if key.is_empty() {
                e.package == package && e.title == title && e.text == text
            } else {
                e.key == key
            }
        });
        if duplicate {
            continue;
        }
        entries.push(NotificationEntry {
            package,
            key,
            title,
            text,
            posted_at_ms,
            ongoing,
            category,
        });
    }
    entries
}

/// Parse `dumpsys power` wakefulness: `Some(true)` for `mWakefulness=Awake`, `Some(false)` for
/// `Asleep`/`Dozing`/`Dreaming`, `None` when absent.
pub fn parse_wakefulness_awake(power_out: &str) -> Option<bool> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"\b(?:mWakefulness(?:Raw)?|getWakefulnessLocked\(\))\s*=\s*([A-Za-z]+)")
            .unwrap()
    });
    re.captures(power_out)
        .map(|c| c[1].eq_ignore_ascii_case("awake"))
}

/// Parse the lockscreen credential kind from `dumpsys lock_settings`
/// (`CredentialType: PIN|PASSWORD|PATTERN|NONE`, legacy numeric types, or `quality=`).
/// Returns `PIN`, `PASSWORD`, `PATTERN`, or `NONE`.
pub fn parse_credential_type(lock_settings_out: &str) -> Option<String> {
    static TYPE_RE: OnceLock<Regex> = OnceLock::new();
    static QUALITY_RE: OnceLock<Regex> = OnceLock::new();
    let type_re = TYPE_RE.get_or_init(|| {
        Regex::new(r"(?i)\bCredential\s*Type\s*[:=]\s*(-?\d+|[A-Za-z_]+)").unwrap()
    });
    let quality_re =
        QUALITY_RE.get_or_init(|| Regex::new(r"(?i)\bquality\s*[:=]\s*(\d+)").unwrap());

    if let Some(c) = type_re.captures(lock_settings_out) {
        let raw = c[1].to_ascii_uppercase();
        let mapped = match raw.as_str() {
            "PIN" | "3" => Some("PIN"),
            "PASSWORD" | "PASSWORD_OR_PIN" | "2" | "4" => Some("PASSWORD"),
            "PATTERN" | "1" => Some("PATTERN"),
            "NONE" | "-1" => Some("NONE"),
            _ => None,
        };
        if let Some(kind) = mapped {
            return Some(kind.to_string());
        }
    }
    let quality = quality_re
        .captures(lock_settings_out)
        .and_then(|c| c[1].parse::<u64>().ok())?;
    let kind = match quality {
        0 => "NONE",
        0x10000 => "PATTERN",
        0x20000 | 0x30000 => "PIN",
        0x40000 | 0x50000 | 0x60000 => "PASSWORD",
        _ => return None,
    };
    Some(kind.to_string())
}

/// Parse rich structured notifications from `dumpsys notification --noredact`, including
/// `channel_id`, `sub_text`, `snoozed`, `importance`, `uid`, and action button labels.
pub fn parse_structured_notifications(
    dumpsys_notification_noredact: &str,
) -> Vec<StructuredNotification> {
    static PKG_RE: OnceLock<Regex> = OnceLock::new();
    static KEY_RE: OnceLock<Regex> = OnceLock::new();
    static FLAGS_RE: OnceLock<Regex> = OnceLock::new();
    static CATEGORY_RE: OnceLock<Regex> = OnceLock::new();
    static TIME_RE: OnceLock<Regex> = OnceLock::new();
    static CHANNEL_RE: OnceLock<Regex> = OnceLock::new();
    static CHANNEL_OBJ_RE: OnceLock<Regex> = OnceLock::new();
    static IMPORTANCE_RE: OnceLock<Regex> = OnceLock::new();
    static UID_RE: OnceLock<Regex> = OnceLock::new();
    static ACTION_TITLE_RE: OnceLock<Regex> = OnceLock::new();

    let pkg_re = PKG_RE.get_or_init(|| Regex::new(r"\bpkg=([A-Za-z0-9_.]+)").unwrap());
    let key_re = KEY_RE.get_or_init(|| Regex::new(r"\bkey=(\S+)").unwrap());
    let flags_re = FLAGS_RE.get_or_init(|| Regex::new(r"\bflags=0x([0-9a-fA-F]+)").unwrap());
    let category_re = CATEGORY_RE.get_or_init(|| Regex::new(r"\bcategory=([A-Za-z_]+)").unwrap());
    let time_re = TIME_RE.get_or_init(|| {
        Regex::new(r"\b(postTime|when|mCreationTimeMs|mRankingTimeMs)=(\d{10,})").unwrap()
    });
    let channel_re =
        CHANNEL_RE.get_or_init(|| Regex::new(r"\b(?:channel|channelId)=([^\s,)]+)").unwrap());
    let channel_obj_re = CHANNEL_OBJ_RE
        .get_or_init(|| Regex::new(r"NotificationChannel\{[^\n]*?\bmId='([^']+)'").unwrap());
    let importance_re = IMPORTANCE_RE.get_or_init(|| Regex::new(r"\bimportance=(-?\d+)").unwrap());
    let uid_re = UID_RE.get_or_init(|| Regex::new(r"\buid=(\d+)").unwrap());
    let action_title_re = ACTION_TITLE_RE.get_or_init(|| {
        Regex::new(r#"(?:Action\([^\n]*?\btitle=|title=)(?:"([^"]+)"|'([^']+)'|([^,\)\}\n]+))"#)
            .unwrap()
    });

    let lines: Vec<&str> = dumpsys_notification_noredact.lines().collect();
    let mut entries: Vec<StructuredNotification> = Vec::new();
    let mut in_snoozed_section = false;
    let mut snoozed_indent: usize = 0;
    let mut idx = 0;

    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();
        let indent = line_indent(line);

        if trimmed
            .to_ascii_lowercase()
            .starts_with("snoozed notifications")
        {
            in_snoozed_section = true;
            snoozed_indent = indent;
            idx += 1;
            continue;
        }
        if in_snoozed_section && !trimmed.is_empty() && indent <= snoozed_indent {
            in_snoozed_section = false;
        }

        if !is_notification_record_header(line) {
            idx += 1;
            continue;
        }

        let header = line;
        let end = notification_block_end(&lines, idx);
        let block = &lines[idx..end];
        idx = end;

        let meta_lines = notification_meta_lines(block);
        let package = pkg_re
            .captures(header)
            .map(|c| c[1].to_string())
            .unwrap_or_default();
        let key = meta_lines[1..]
            .iter()
            .find_map(|l| l.trim().strip_prefix("key="))
            .map(|k| k.trim().to_string())
            .or_else(|| {
                key_re
                    .captures(header)
                    .map(|c| c[1].trim_end_matches(':').to_string())
            })
            .unwrap_or_default();
        let title = notification_extra(block, "android.title");
        let mut text = notification_extra(block, "android.text");
        if text.is_empty() {
            text = notification_extra(block, "android.bigText");
        }
        let sub_text = notification_extra(block, "android.subText");
        let meta_joined = meta_lines.join("\n");
        let channel_id = channel_re
            .captures(&meta_joined)
            .map(|c| c[1].to_string())
            .or_else(|| {
                channel_obj_re
                    .captures(&meta_joined)
                    .map(|c| c[1].to_string())
            })
            .filter(|c| c != "null")
            .unwrap_or_default();
        let posted_at_ms = ["postTime", "when", "mCreationTimeMs", "mRankingTimeMs"]
            .iter()
            .find_map(|wanted| {
                time_re
                    .captures_iter(&meta_joined)
                    .find(|c| &c[1] == *wanted)
                    .and_then(|c| c[2].parse::<i64>().ok())
                    .filter(|v| *v > 0)
            });
        let flags = flags_re
            .captures(&meta_joined)
            .and_then(|c| u64::from_str_radix(&c[1], 16).ok())
            .unwrap_or(0);
        let ongoing = (flags & 0x2) != 0 || meta_joined.contains("ONGOING_EVENT");
        let category = category_re
            .captures(&meta_joined)
            .map(|c| c[1].to_string())
            .filter(|c| c != "null")
            .unwrap_or_default();
        let importance = importance_re
            .captures(&meta_joined)
            .and_then(|c| c[1].parse::<i32>().ok());
        let uid = uid_re
            .captures(&meta_joined)
            .and_then(|c| c[1].parse::<u32>().ok());

        let mut actions: Vec<String> = Vec::new();
        let mut in_actions = false;
        let mut actions_indent = 0usize;
        for b_line in meta_lines.iter().skip(1) {
            let bt = b_line.trim();
            let bi = line_indent(b_line);
            if bt.starts_with("actions=") || bt.starts_with("mActions=") {
                in_actions = true;
                actions_indent = bi;
            } else if in_actions && !bt.is_empty() && bi <= actions_indent && !bt.starts_with(']') {
                in_actions = false;
            }
            if in_actions || bt.contains("Action(") || bt.starts_with("action[") {
                for caps in action_title_re.captures_iter(bt) {
                    let raw = caps
                        .get(1)
                        .or_else(|| caps.get(2))
                        .or_else(|| caps.get(3))
                        .map(|m| m.as_str().trim())
                        .unwrap_or("");
                    if !raw.is_empty() && raw != "null" {
                        push_unique(&mut actions, raw.to_string());
                    }
                }
            }
        }

        if let Some(existing) = entries.iter_mut().find(|e| {
            if key.is_empty() {
                e.package == package && e.title == title && e.text == text
            } else {
                e.key == key
            }
        }) {
            if in_snoozed_section {
                existing.snoozed = true;
            }
            if existing.channel_id.is_empty() && !channel_id.is_empty() {
                existing.channel_id = channel_id;
            }
            continue;
        }

        entries.push(StructuredNotification {
            package,
            key,
            channel_id,
            title,
            text,
            sub_text,
            posted_at_ms,
            ongoing,
            snoozed: in_snoozed_section,
            category,
            importance,
            uid,
            actions,
        });
    }

    entries
}

fn map_battery_status(raw: &str) -> String {
    match raw.trim().to_ascii_uppercase().as_str() {
        "1" | "UNKNOWN" => "unknown".into(),
        "2" | "CHARGING" => "charging".into(),
        "3" | "DISCHARGING" => "discharging".into(),
        "4" | "NOT_CHARGING" => "not_charging".into(),
        "5" | "FULL" => "full".into(),
        other => other.to_ascii_lowercase(),
    }
}

fn map_battery_health(raw: &str) -> String {
    match raw.trim().to_ascii_uppercase().as_str() {
        "1" | "UNKNOWN" => "unknown".into(),
        "2" | "GOOD" => "good".into(),
        "3" | "OVERHEAT" => "overheat".into(),
        "4" | "DEAD" => "dead".into(),
        "5" | "OVER_VOLTAGE" => "over_voltage".into(),
        "6" | "UNSPECIFIED_FAILURE" => "unspecified_failure".into(),
        "7" | "COLD" => "cold".into(),
        other => other.to_ascii_lowercase(),
    }
}

/// Parse battery telemetry from `dumpsys battery`.
pub fn parse_battery_state(dumpsys_battery: &str) -> BatteryState {
    let mut state = BatteryState::default();
    let mut raw_level: Option<u32> = None;

    for line in dumpsys_battery.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        if val.is_empty() {
            continue;
        }
        match key.as_str() {
            "ac powered" => state.ac_powered = val.eq_ignore_ascii_case("true"),
            "usb powered" => state.usb_powered = val.eq_ignore_ascii_case("true"),
            "wireless powered" => state.wireless_powered = val.eq_ignore_ascii_case("true"),
            "present" => state.present = val.eq_ignore_ascii_case("true"),
            "level" => raw_level = val.parse::<u32>().ok(),
            "scale" => state.scale = val.parse::<u32>().ok(),
            "voltage" => state.voltage_mv = val.parse::<u32>().ok(),
            "status" => state.status = Some(map_battery_status(val)),
            "health" => state.health = Some(map_battery_health(val)),
            "temperature" => {
                if let Ok(tenths) = val.parse::<i64>() {
                    state.temperature_c = Some((tenths as f64) / 10.0);
                } else if let Ok(c) = val.parse::<f64>() {
                    if c.is_finite() {
                        state.temperature_c = Some(c);
                    }
                }
            }
            _ => {}
        }
    }

    state.level = match (raw_level, state.scale) {
        (Some(lvl), Some(scale)) if scale > 0 && scale != 100 => {
            Some(((u64::from(lvl) * 100) / u64::from(scale)).min(100) as u32)
        }
        (Some(lvl), _) => Some(lvl),
        (None, _) => None,
    };

    state
}

fn map_thermal_sensor_type(raw: &str) -> String {
    match raw.trim().to_ascii_uppercase().as_str() {
        "0" | "CPU" => "cpu".into(),
        "1" | "GPU" => "gpu".into(),
        "2" | "BATTERY" => "battery".into(),
        "3" | "SKIN" => "skin".into(),
        "4" | "USB_PORT" => "usb_port".into(),
        "5" | "POWER_AMPLIFIER" => "power_amplifier".into(),
        "6" | "BCL_VOLTAGE" => "bcl_voltage".into(),
        "7" | "BCL_CURRENT" => "bcl_current".into(),
        "8" | "BCL_PERCENTAGE" => "bcl_percentage".into(),
        "9" | "NPU" => "npu".into(),
        "10" | "TPU" => "tpu".into(),
        "11" | "DISPLAY" => "display".into(),
        "12" | "MODEM" => "modem".into(),
        "13" | "SOC" => "soc".into(),
        "14" | "WIFI" => "wifi".into(),
        "15" | "CAMERA" => "camera".into(),
        "16" | "FLASHLIGHT" => "flashlight".into(),
        "17" | "SPEAKER" => "speaker".into(),
        "18" | "AMBIENT" => "ambient".into(),
        "19" | "POGO" => "pogo".into(),
        other => other.to_ascii_lowercase(),
    }
}

fn parse_thermal_severity_token(raw: &str) -> (ThermalSeverity, Option<i32>) {
    let trimmed = raw.trim();
    if let Ok(code) = trimmed.parse::<i32>() {
        return (ThermalSeverity::from_status_code(code), Some(code));
    }
    match trimmed.to_ascii_uppercase().as_str() {
        "NONE" | "THERMAL_STATUS_NONE" => (ThermalSeverity::None, Some(0)),
        "LIGHT" | "THERMAL_STATUS_LIGHT" => (ThermalSeverity::Light, Some(1)),
        "MODERATE" | "THERMAL_STATUS_MODERATE" => (ThermalSeverity::Moderate, Some(2)),
        "SEVERE" | "THERMAL_STATUS_SEVERE" => (ThermalSeverity::Severe, Some(3)),
        "CRITICAL" | "THERMAL_STATUS_CRITICAL" => (ThermalSeverity::Critical, Some(4)),
        "EMERGENCY" | "THERMAL_STATUS_EMERGENCY" => (ThermalSeverity::Emergency, Some(5)),
        "SHUTDOWN" | "THERMAL_STATUS_SHUTDOWN" => (ThermalSeverity::Shutdown, Some(6)),
        _ => (ThermalSeverity::Unknown, None),
    }
}

/// Parse device thermal status and sensor readings from `dumpsys thermalservice`.
pub fn parse_thermal_state(dumpsys_thermalservice: &str) -> ThermalState {
    static STATUS_RE: OnceLock<Regex> = OnceLock::new();
    static TEMP_RE: OnceLock<Regex> = OnceLock::new();

    let status_re = STATUS_RE.get_or_init(|| {
        Regex::new(
            r"(?i)^\s*(?:Current\s+thermal\s+status|Thermal\s+Status)\s*:\s*([A-Za-z0-9_-]+)",
        )
        .unwrap()
    });
    let temp_re = TEMP_RE.get_or_init(|| {
        Regex::new(
            r"Temperature\{mValue=([^,}\s]+),\s*mType=([^,}\s]+),\s*mName=([^,}]+),\s*mStatus=([^,}\s]+)\}",
        )
        .unwrap()
    });

    let mut state = ThermalState::default();
    for line in dumpsys_thermalservice.lines() {
        if let Some(caps) = status_re.captures(line) {
            let (sev, code) = parse_thermal_severity_token(&caps[1]);
            state.severity = sev;
            state.status_code = code;
            continue;
        }
        if let Some(caps) = temp_re.captures(line) {
            let Ok(val) = caps[1].trim().parse::<f64>() else {
                continue;
            };
            // Filter NaN and HAL sentinel placeholders (e.g. -999.0).
            if !val.is_finite() || !(-50.0..=180.0).contains(&val) {
                continue;
            }
            let sensor_type = map_thermal_sensor_type(&caps[2]);
            let name = caps[3].trim().to_string();
            let (status, _) = parse_thermal_severity_token(&caps[4]);
            let reading = ThermalSensorReading {
                name: name.clone(),
                sensor_type: sensor_type.clone(),
                temperature_c: val,
                status,
            };
            // Later HAL readings replace earlier cached entries for the same sensor.
            if let Some(existing) = state
                .sensors
                .iter_mut()
                .find(|s| s.name == name && s.sensor_type == sensor_type)
            {
                *existing = reading;
            } else {
                state.sensors.push(reading);
            }
        }
    }

    let mut max_temp: Option<f64> = None;
    let mut skin_temp: Option<f64> = None;
    let mut worst_sensor_sev = ThermalSeverity::Unknown;

    for sensor in &state.sensors {
        max_temp = Some(match max_temp {
            Some(cur) if cur >= sensor.temperature_c => cur,
            _ => sensor.temperature_c,
        });
        if sensor.sensor_type == "skin" || sensor.name.to_ascii_lowercase().contains("skin") {
            skin_temp = Some(match skin_temp {
                Some(cur) if cur >= sensor.temperature_c => cur,
                _ => sensor.temperature_c,
            });
        }
        if sensor.status.severity_rank() > worst_sensor_sev.severity_rank()
            || (worst_sensor_sev == ThermalSeverity::Unknown
                && sensor.status == ThermalSeverity::None)
        {
            worst_sensor_sev = sensor.status;
        }
    }

    state.max_temperature_c = max_temp;
    state.skin_temperature_c = skin_temp;
    if state.severity == ThermalSeverity::Unknown && worst_sensor_sev != ThermalSeverity::Unknown {
        state.severity = worst_sensor_sev;
    }

    state
}

/// Combine `dumpsys battery` and `dumpsys thermalservice` into a single power/thermal snapshot.
pub fn parse_power_thermal_telemetry(
    dumpsys_battery: &str,
    dumpsys_thermalservice: &str,
) -> DevicePowerThermalTelemetry {
    DevicePowerThermalTelemetry {
        battery: parse_battery_state(dumpsys_battery),
        thermal: parse_thermal_state(dumpsys_thermalservice),
    }
}

fn parse_size_kb(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let upper = trimmed.to_ascii_uppercase();
    if let Some(num) = upper.strip_suffix("GB") {
        return num
            .trim()
            .parse::<f64>()
            .ok()
            .map(|v| (v * 1024.0 * 1024.0).round() as u64);
    }
    if let Some(num) = upper.strip_suffix("MB") {
        return num
            .trim()
            .parse::<f64>()
            .ok()
            .map(|v| (v * 1024.0).round() as u64);
    }
    if let Some(num) = upper.strip_suffix("KB") {
        return num.trim().parse::<f64>().ok().map(|v| v.round() as u64);
    }
    if let Some(num) = upper.strip_suffix('B') {
        return num.trim().parse::<u64>().ok().map(|v| v / 1024);
    }
    trimmed.parse::<u64>().ok()
}

/// Parse Android 11+ `ApplicationExitInfo` records from `dumpsys activity exit-info`.
pub fn parse_app_exit_info(exit_info_out: &str) -> Vec<AppExitInfoEntry> {
    static PKG_HEADER_RE: OnceLock<Regex> = OnceLock::new();
    static INLINE_ENTRY_RE: OnceLock<Regex> = OnceLock::new();

    let pkg_re =
        PKG_HEADER_RE.get_or_init(|| Regex::new(r"^\s*PackageName:\s*([A-Za-z0-9_.]+)").unwrap());
    let inline_re =
        INLINE_ENTRY_RE.get_or_init(|| Regex::new(r"ApplicationExitInfo\(([^)\n]+)\)").unwrap());

    let mut entries: Vec<AppExitInfoEntry> = Vec::new();
    let mut cur_package = String::new();
    let mut current: Option<AppExitInfoEntry> = None;

    let flush = |cur: &mut Option<AppExitInfoEntry>, out: &mut Vec<AppExitInfoEntry>| {
        if let Some(mut item) = cur.take() {
            if item.package.is_empty() && !item.process.is_empty() {
                item.package = item
                    .process
                    .split(':')
                    .next()
                    .unwrap_or(&item.process)
                    .to_string();
            }
            if !item.process.is_empty() || item.pid.is_some() || !item.reason.is_empty() {
                out.push(item);
            }
        }
    };

    for line in exit_info_out.lines() {
        let trimmed = line.trim();
        if let Some(caps) = pkg_re.captures(line) {
            flush(&mut current, &mut entries);
            cur_package = caps[1].to_string();
            continue;
        }
        if trimmed.starts_with("ApplicationExitInfo #") {
            flush(&mut current, &mut entries);
            current = Some(AppExitInfoEntry {
                package: cur_package.clone(),
                ..AppExitInfoEntry::default()
            });
            continue;
        }
        if let Some(caps) = inline_re.captures(trimmed) {
            flush(&mut current, &mut entries);
            let mut item = AppExitInfoEntry {
                package: cur_package.clone(),
                ..AppExitInfoEntry::default()
            };
            let body = &caps[1];
            for token in body.split_whitespace() {
                let Some((k, v)) = token.split_once('=') else {
                    continue;
                };
                match k {
                    "timestamp" => item.timestamp = v.to_string(),
                    "pid" => item.pid = v.parse::<u32>().ok(),
                    "realUid" | "uid" => item.uid = v.parse::<u32>().ok(),
                    "process" => item.process = v.to_string(),
                    "reason" => item.reason = v.to_string(),
                    "subreason" => item.subreason = v.to_string(),
                    "status" => item.status = v.parse::<i32>().ok(),
                    "importance" => item.importance = v.to_string(),
                    "pss" => item.pss_kb = parse_size_kb(v),
                    "rss" => item.rss_kb = parse_size_kb(v),
                    "description" => item.description = v.to_string(),
                    _ => {}
                }
            }
            current = Some(item);
            flush(&mut current, &mut entries);
            continue;
        }

        if let Some(ref mut item) = current {
            if let Some((k, v)) = trimmed.split_once('=') {
                let val = v.trim();
                match k.trim() {
                    "timestamp" => item.timestamp = val.to_string(),
                    "pid" => item.pid = val.parse::<u32>().ok(),
                    "realUid" | "packageUid" => {
                        if item.uid.is_none() || k.trim() == "realUid" {
                            item.uid = val.parse::<u32>().ok();
                        }
                    }
                    "process" => item.process = val.to_string(),
                    "reason" => item.reason = val.to_string(),
                    "subreason" => item.subreason = val.to_string(),
                    "status" => item.status = val.parse::<i32>().ok(),
                    "importance" => item.importance = val.to_string(),
                    "pss" => item.pss_kb = parse_size_kb(val),
                    "rss" => item.rss_kb = parse_size_kb(val),
                    "description" => item.description = val.to_string(),
                    _ => {}
                }
            }
        }
    }

    flush(&mut current, &mut entries);
    entries
}

fn classify_dropbox_kind(tag: &str) -> String {
    let lower = tag.to_ascii_lowercase();
    if lower.contains("anr") {
        "anr".into()
    } else if lower.contains("native_crash") || lower.contains("tombstone") {
        "native_crash".into()
    } else if lower.contains("crash") {
        "crash".into()
    } else {
        lower
    }
}

/// Parse crash & ANR entries from `dumpsys dropbox --print data_app_crash data_app_anr data_app_native_crash`.
pub fn parse_dropbox_crashes(dropbox_out: &str) -> Vec<DropboxCrashEntry> {
    static HEADER_RE: OnceLock<Regex> = OnceLock::new();
    let header_re = HEADER_RE.get_or_init(|| {
        Regex::new(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+(\S+)\s+\(").unwrap()
    });

    let mut entries: Vec<DropboxCrashEntry> = Vec::new();
    let mut current: Option<DropboxCrashEntry> = None;
    let mut in_body = false;

    let flush = |cur: &mut Option<DropboxCrashEntry>, out: &mut Vec<DropboxCrashEntry>| {
        if let Some(mut item) = cur.take() {
            if item.package.is_empty() && !item.process.is_empty() {
                item.package = item
                    .process
                    .split(':')
                    .next()
                    .unwrap_or(&item.process)
                    .to_string();
            }
            out.push(item);
        }
    };

    for line in dropbox_out.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("========") {
            flush(&mut current, &mut entries);
            in_body = false;
            continue;
        }
        if let Some(caps) = header_re.captures(trimmed) {
            flush(&mut current, &mut entries);
            let tag = caps[2].to_string();
            current = Some(DropboxCrashEntry {
                timestamp: caps[1].to_string(),
                kind: classify_dropbox_kind(&tag),
                tag,
                ..DropboxCrashEntry::default()
            });
            in_body = false;
            continue;
        }

        let Some(ref mut item) = current else {
            continue;
        };

        if !in_body {
            if trimmed.is_empty() {
                in_body = true;
                continue;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                let val = v.trim();
                match k.trim() {
                    "Process" => item.process = val.to_string(),
                    "PID" => item.pid = val.parse::<u32>().ok(),
                    "Package" => {
                        if let Some(pkg) = val.split_whitespace().next() {
                            item.package = pkg.to_string();
                        }
                    }
                    "Subject" => item.subject = val.to_string(),
                    _ => {}
                }
                continue;
            }
            in_body = true;
        }

        if in_body && !trimmed.is_empty() && item.summary_lines.len() < 8 {
            item.summary_lines.push(trimmed.to_string());
        }
    }

    flush(&mut current, &mut entries);
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn android15_displays_merge_and_has_act_attribution() {
        let act = "  topResumedActivity=ActivityRecord{1 u0 com.android.settings/.Settings t1}\n";
        let win = "  mCurrentFocus=Window{def u0 com.google.android.settings.intelligence/com.google.android.settings.intelligence.SearchActivity}\n";
        let fg = parse_foreground_state(act, win);
        assert_eq!(fg.primary_package.as_deref(), Some("com.android.settings"));
        assert_eq!(
            fg.focused_package.as_deref(),
            Some("com.google.android.settings.intelligence")
        );
        assert_eq!(fg.source, "activities+windows");
    }

    #[test]
    fn surfaceflinger_layer_flags_secure_extracts_layer_name() {
        let sf = "+ Layer (com.toss.bank/AuthActivity#0)\n  layerFlags=OPAQUE | SECURE\n";
        let st = parse_flag_secure("", sf);
        assert!(st.flag_secure);
        assert!(st.surfaceflinger_secure);
        assert_eq!(st.secure_layers, vec!["com.toss.bank/AuthActivity#0"]);
    }

    #[test]
    fn detects_external_uiautomation_conflict_owner() {
        let proc_out = "ActiveInstrumentation{6ee {com.example.helper/com.example.helper.Inst} 1 procs}\nmUiAutomationConnection=Proxy@123\n";
        let owner = parse_active_uiautomation(proc_out, "");
        assert!(owner.active);
        assert_eq!(owner.package.as_deref(), Some("com.example.helper"));
    }

    #[test]
    fn detects_samsung_one_ui_85_keyguard_state_monitor_lock_and_unlock() {
        let locked_policy = "\
KeyguardServiceDelegate
  deviceHasKeyguard=true
  KeyguardStateMonitor
    mIsShowing=true
    mSimSecure=false
    mTrusted=false
";
        let st_locked = parse_auth_state(locked_policy, "deviceLocked=1", "", "", "");
        assert!(st_locked.locked);
        assert!(
            st_locked
                .lock_reasons
                .iter()
                .any(|r| r == "policy:KeyguardStateMonitor")
        );

        let unlocked_policy = "\
KeyguardServiceDelegate
  deviceHasKeyguard=true
  KeyguardStateMonitor
    mIsShowing=false
    mSimSecure=false
    mTrusted=true
";
        let st_unlocked = parse_auth_state(unlocked_policy, "deviceLocked=0", "", "", "");
        assert!(!st_unlocked.locked);
    }

    #[test]
    fn parses_soft_keyboard_visibility_from_dumpsys_input_method() {
        assert!(parse_ime_shown(
            "  mInputShown=true mIsInputViewShown=true\n"
        ));
        assert!(parse_ime_shown("  isInputShown=true\n"));
        assert!(!parse_ime_shown(
            "  mInputShown=false mShowRequested=false\n"
        ));
        assert!(!parse_ime_shown(""));
    }

    const WM_SIZE: &str = "Physical size: 1080x2400\n";
    const WM_DENSITY: &str = "Physical density: 420\n";

    #[test]
    fn display_rotation_accepts_android15_camel_case() {
        let st = parse_display_state(WM_SIZE, WM_DENSITY, "  mRotation=Rotation90\n");
        assert_eq!(st.rotation, 1);
        assert_eq!(st.rotation_degrees, 90);
        assert_eq!((st.width, st.height), (Some(2400), Some(1080)));
        assert_eq!(st.orientation, "landscape");
        let st = parse_display_state(WM_SIZE, WM_DENSITY, "  rotation=ROTATION_270\n");
        assert_eq!(st.rotation, 3);
    }

    #[test]
    fn display_rotation_accepts_vivo_viewport_internal() {
        let out =
            "  Viewport INTERNAL: displayId=0, uniqueId=local:0, orientation=2, deviceWidth=1080\n";
        let st = parse_display_state(WM_SIZE, WM_DENSITY, out);
        assert_eq!(st.rotation, 2);
        assert_eq!(st.orientation, "portrait");
    }

    #[test]
    fn display_rotation_scoped_to_active_primary_viewport() {
        let out = "\
  mViewports=[DisplayViewport{type=INTERNAL, valid=true, isActive=false, displayId=0, uniqueId='local:111', physicalPort=1, orientation=1, logicalFrame=Rect(0, 0 - 2208, 1840), physicalFrame=Rect(0, 0 - 2208, 1840), deviceWidth=2208, deviceHeight=1840}, DisplayViewport{type=INTERNAL, valid=true, isActive=true, displayId=0, uniqueId='local:222', physicalPort=0, orientation=0, logicalFrame=Rect(0, 0 - 1080, 2400), physicalFrame=Rect(0, 0 - 1080, 2400), deviceWidth=1080, deviceHeight=2400}, DisplayViewport{type=VIRTUAL, valid=true, isActive=true, displayId=7, uniqueId='virtual:x', orientation=3, physicalWidth=-1, deviceWidth=720, deviceHeight=1280}]
  mCurrentOrientation=1
";
        let st = parse_display_state(WM_SIZE, WM_DENSITY, out);
        assert_eq!(
            st.rotation, 0,
            "inactive folded panel must not leak rotation"
        );
        assert_eq!(st.orientation, "portrait");
        // Negative physicalWidth viewport is skipped even when targeted explicitly.
        let st7 = parse_display_state_for(WM_SIZE, WM_DENSITY, out, Some(7));
        assert_eq!(
            st7.rotation, 1,
            "falls back to non-viewport mCurrentOrientation"
        );
    }

    #[test]
    fn display_rotation_all_viewports_inactive_falls_back_outside_blocks() {
        let out = "DisplayViewport{valid=true, isActive=false, displayId=0, orientation=3}\n";
        let st = parse_display_state(WM_SIZE, WM_DENSITY, out);
        assert_eq!(st.rotation, 0);
    }

    const SF_IDS: &str = "\
Display 4619827259835644672 (HWC display 0): port=0 pnpId=QCM displayName=\"Inner Panel\"
Display 4619827551948147201 (HWC display 1): port=1 pnpId=QCM displayName=\"Cover Panel\"
";

    #[test]
    fn surfaceflinger_ids_join_logical_displays_and_pick_active_foldable_panel() {
        let dumpsys_display = "\
Display Devices: size=2
  DisplayDeviceInfo{\"Built-in Screen\": uniqueId=\"local:4619827259835644672\", 2208 x 1840, modeId 1, type INTERNAL, address {port=0}, state OFF, FLAG_ALLOWED_TO_BE_DEFAULT_DISPLAY, FLAG_SECURE}
  DisplayDeviceInfo{\"Built-in Screen\": uniqueId=\"local:4619827551948147201\", 1080 x 2400, modeId 2, type INTERNAL, address {port=1}, state ON, FLAG_DEFAULT_DISPLAY, FLAG_SECURE}
Logical Displays: size=1
  Display 0:
    mDisplayId=0
    mPrimaryDisplayDevice=Built-in Screen
    mBaseDisplayInfo=DisplayInfo{\"Built-in Screen\", displayId 0, displayGroupId 0, FLAG_SECURE, real 1080 x 2400, modes [{id=2, width=1080}], rotation 0, state ON, committedState ON, type INTERNAL, uniqueId \"local:4619827551948147201\", address {port=1}}
";
        let displays = parse_surfaceflinger_display_ids(SF_IDS, "", dumpsys_display);
        assert_eq!(displays.len(), 2);
        assert_eq!(displays[0].sf_id, "4619827551948147201");
        assert_eq!(displays[0].logical_id, Some(0));
        assert_eq!(displays[0].name, "Cover Panel");
        assert!(displays[0].is_internal && displays[0].active);
        assert_eq!(displays[1].sf_id, "4619827259835644672");
        assert_eq!(displays[1].logical_id, None);
        assert!(displays[1].is_internal);
        assert!(!displays[1].active);

        assert_eq!(
            resolve_sf_display_id(&displays, None).as_deref(),
            Some("4619827551948147201")
        );
        assert_eq!(
            resolve_sf_display_id(&displays, Some(0)).as_deref(),
            Some("4619827551948147201")
        );
        assert_eq!(resolve_sf_display_id(&displays, Some(5)), None);
    }

    #[test]
    fn surfaceflinger_ids_from_cmd_display_and_mdisplayid_lines() {
        let cmd = "\
Displays:
Display id 0: DisplayInfo{\"Built-in Screen\", displayId 0, displayGroupId 0, real 1080 x 2400, state ON, type INTERNAL, uniqueId \"local:4619827259835644672\"}
Display id 2: DisplayInfo{\"HDMI Screen\", displayId 2, displayGroupId 1, real 1920 x 1080, state ON, type EXTERNAL, uniqueId \"local:4619827551948147201\"}
";
        let displays = parse_surfaceflinger_display_ids(SF_IDS, cmd, "");
        assert_eq!(displays[0].logical_id, Some(0));
        assert_eq!(displays[1].logical_id, Some(2));
        assert!(!displays[1].is_internal);
        assert_eq!(
            resolve_sf_display_id(&displays, Some(2)).as_deref(),
            Some("4619827551948147201")
        );

        let legacy = "  mDisplayId=3 mLayerStack=3 uniqueId=\"local:99887766554433\"\n";
        let displays = parse_surfaceflinger_display_ids("", "", legacy);
        assert_eq!(displays.len(), 1);
        assert_eq!(displays[0].logical_id, Some(3));
        assert!(displays[0].active, "no state info -> active when mapped");
        assert_eq!(
            resolve_sf_display_id(&displays, None).as_deref(),
            Some("99887766554433")
        );
        assert!(parse_surfaceflinger_display_ids("", "", "").is_empty());
        assert_eq!(resolve_sf_display_id(&[], None), None);
    }

    #[test]
    fn parses_notification_records_and_dedupes_by_key() {
        let out = "\
Current Notification Manager state:
  Notification List:
    NotificationRecord(0x0a1b2c3d: pkg=com.kakao.talk user=UserHandle{0} id=2 tag=null importance=4 key=0|com.kakao.talk|2|null|10123: Notification(channel=msg pri=1 flags=0x10 color=0x00000000 category=msg vis=PRIVATE))
      uid=10123 userId=0
      opPkg=com.kakao.talk
      key=0|com.kakao.talk|2|null|10123
      notification=
        when=1765180000123
        extras={
          android.title=String (Alice (work))
          android.text=SpannableString (see you at 7)
          android.subText=null
        }
      mCreationTimeMs=1765180000000
    NotificationRecord(0x0e0f0a0b: pkg=com.spotify.music user=UserHandle{0} id=7 tag=null importance=2 key=0|com.spotify.music|7|null|10200: Notification(channel=playback pri=0 flags=0x62 category=transport vis=PUBLIC))
      key=0|com.spotify.music|7|null|10200
      extras={
        android.title=String (Song)
        android.text=null
        android.bigText=String (Artist - Album)
      }
  Snoozed notifications:
    NotificationRecord(0x0a1b2c3d: pkg=com.kakao.talk user=UserHandle{0} id=2 tag=null importance=4 key=0|com.kakao.talk|2|null|10123: Notification(channel=msg))
";
        let list = parse_notifications(out);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].package, "com.kakao.talk");
        assert_eq!(list[0].key, "0|com.kakao.talk|2|null|10123");
        assert_eq!(list[0].title, "Alice (work)");
        assert_eq!(list[0].text, "see you at 7");
        assert_eq!(list[0].posted_at_ms, Some(1_765_180_000_123));
        assert!(!list[0].ongoing);
        assert_eq!(list[0].category, "msg");
        assert_eq!(list[1].package, "com.spotify.music");
        assert_eq!(list[1].text, "Artist - Album");
        assert!(list[1].ongoing);
        assert_eq!(list[1].category, "transport");
        assert_eq!(list[1].posted_at_ms, None);
        assert!(parse_notifications("").is_empty());
    }

    #[test]
    fn parses_multiline_notification_text() {
        let out = "\
  Notification List:
    NotificationRecord(0x0a1b2c3d: pkg=com.example.chat user=UserHandle{0} id=2 tag=null importance=4 key=0|com.example.chat|2|null|10123: Notification(channel=msg flags=0x10 vis=PRIVATE))
      uid=10123 userId=0
      key=0|com.example.chat|2|null|10123
      notification=
        extras={
          android.title=String (Alice)
          android.text=SpannableString (first line (draft)
second line

  see https://example.com/?a=b (link)
last line)
          android.subText=String (Work)
          android.textLines=CharSequence[] (2)
            [0] one
two
            [1] three
        }
      mCreationTimeMs=1765180000000
    NotificationRecord(0x0e0f0a0b: pkg=com.example.mail user=UserHandle{0} id=7 tag=null importance=3 key=0|com.example.mail|7|null|10200: Notification(channel=mail flags=0x0))
      key=0|com.example.mail|7|null|10200
      extras={
        android.title=String (Report)
        android.text=null
        android.bigText=String (line one
line two)
      }
      mCreationTimeMs=1765180000001
";
        let text =
            "first line (draft)\nsecond line\n\n  see https://example.com/?a=b (link)\nlast line";
        let list = parse_notifications(out);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].title, "Alice");
        assert_eq!(list[0].text, text);
        assert_eq!(list[0].posted_at_ms, Some(1_765_180_000_000));
        assert_eq!(list[1].title, "Report");
        assert_eq!(list[1].text, "line one\nline two");
        assert_eq!(list[1].posted_at_ms, Some(1_765_180_000_001));

        let items = parse_structured_notifications(out);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].text, text);
        assert_eq!(items[0].sub_text, "Work");
        assert_eq!(items[0].posted_at_ms, Some(1_765_180_000_000));
        assert_eq!(items[1].text, "line one\nline two");

        // A dump cut off inside a value still yields the record and the next one is unaffected.
        let cut = "\
    NotificationRecord(0x1: pkg=com.example.a key=0|com.example.a|1|null|1:
      extras={
        android.text=String (cut
    NotificationRecord(0x2: pkg=com.example.b key=0|com.example.b|2|null|2:
      extras={
        android.text=String (whole)
      }
";
        let list = parse_notifications(cut);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].text, "String (cut");
        assert_eq!(list[1].text, "whole");
    }

    #[test]
    fn parses_wakefulness() {
        assert_eq!(
            parse_wakefulness_awake("  mWakefulness=Awake\n  mWakefulnessChanging=false\n"),
            Some(true)
        );
        assert_eq!(
            parse_wakefulness_awake("mWakefulness=Asleep\n"),
            Some(false)
        );
        assert_eq!(
            parse_wakefulness_awake("mWakefulnessRaw=Dozing\n"),
            Some(false)
        );
        assert_eq!(
            parse_wakefulness_awake("getWakefulnessLocked()=Dreaming\n"),
            Some(false)
        );
        assert_eq!(parse_wakefulness_awake("mWakefulnessChanging=true\n"), None);
    }

    #[test]
    fn parses_credential_type_names_numbers_and_quality() {
        let modern = "User State:\n  User 0\n    Quality: 131072\n    CredentialType: PIN\n";
        assert_eq!(parse_credential_type(modern).as_deref(), Some("PIN"));
        assert_eq!(
            parse_credential_type("CredentialType: Password\n").as_deref(),
            Some("PASSWORD")
        );
        assert_eq!(
            parse_credential_type("CredentialType: 1\n").as_deref(),
            Some("PATTERN")
        );
        assert_eq!(
            parse_credential_type("CredentialType: -1\n").as_deref(),
            Some("NONE")
        );
        assert_eq!(
            parse_credential_type("  quality=262144\n").as_deref(),
            Some("PASSWORD")
        );
        assert_eq!(
            parse_credential_type("Quality: 65536\n").as_deref(),
            Some("PATTERN")
        );
        assert_eq!(parse_credential_type("nothing here\n"), None);
        let auth = parse_auth_state("", "", "", "", "");
        assert_eq!(auth.credential_type, None);
    }

    #[test]
    fn flag_secure_samsung_one_ui_bare_hex_hidden_windows_and_sf_accuracy() {
        // 1. Samsung One UI bare-hex `fl=81812100` (bit 0x2000 set) on a visible window -> true.
        let one_ui_visible_secure = "\
  Window #1 Window{1a2b3c4 u0 com.bank.app/com.bank.app.PinActivity}:
    mOwnerUid=10234 mShowToOwnerOnly=true package=com.bank.app
    mAttrs={(0,0)(fillxfill) ty=BASE_APPLICATION fmt=TRANSLUCENT fl=81812100 pfl=12020000}
    mHasSurface=true isReadyForDisplay()=true mWindowRemovalAllowed=false
    mSurfaceShown=true mDrawState=HAS_DRAWN
";
        assert!(parse_flag_secure(one_ui_visible_secure, "").flag_secure);

        // 2. Samsung One UI bare-hex `fl=81810100` (bit 0x2000 clear), even with `pfl=2000`
        //    and `samsungFlags=0x2000` -> false (must NOT false-positive on private/OEM flags).
        let one_ui_visible_non_secure = "\
  Window #1 Window{1a2b3c4 u0 com.normal.app/com.normal.app.MainActivity}:
    mAttrs={(0,0)(fillxfill) ty=BASE_APPLICATION fl=81810100 pfl=2000 privateFlags=0x2000 samsungFlags=2000 semFlags=0x2000}
    mHasSurface=true isReadyForDisplay()=true mSurfaceShown=true mDrawState=HAS_DRAWN
";
        assert!(!parse_flag_secure(one_ui_visible_non_secure, "").flag_secure);

        // 3. Hidden / non-drawn Samsung One UI windows with FLAG_SECURE must NOT false-positive.
        for hidden_marker in [
            "mDrawState=NO_SURFACE",
            "mSurfaceShown=false",
            "mHidden=true",
            "shown=false",
            "isReadyForDisplay()=false",
            "mRemoving=true",
            "mVisibleRequested=false",
        ] {
            let win = format!(
                "\
  Window #2 Window{{deadbeef u0 com.samsung.android.biometrics/BiometricPrompt}}:
    mAttrs={{(0,0)(fillxfill) fl=81812100 FLAG_SECURE}}
    mSecure=true
    {hidden_marker}
"
            );
            assert!(
                !parse_flag_secure(&win, "").flag_secure,
                "hidden window with `{hidden_marker}` must not trigger flag_secure"
            );
        }

        // 4. Genuine visible FLAG_SECURE window alongside a hidden secure window -> true.
        let mixed = format!(
            "\
  Window #0 Window{{aaaa u0 com.samsung.hidden/Hidden}}:
    mAttrs={{fl=81812100}}
    mSurfaceShown=false mDrawState=NO_SURFACE
{one_ui_visible_secure}"
        );
        assert!(parse_flag_secure(&mixed, "").flag_secure);

        // 5. SurfaceFlinger: layer name containing "SECURE" with non-secure flags -> false.
        let sf_name_only = "\
+ Layer (com.example.SECURE_notes/com.example.MainActivity#0)
  z= 0, pos=(0, 0), size=(1080, 2400), flags=0x00000002 (OPAQUE)
";
        assert!(!parse_flag_secure("", sf_name_only).flag_secure);

        // 6. SurfaceFlinger: hidden secure layer (`HIDDEN | SECURE` or `flags=0x00000081`) -> false.
        let sf_hidden_symbolic = "\
+ Layer (com.bank.app/com.bank.PinActivity#0)
  layerFlags=0x00000081 (HIDDEN | SECURE)
";
        assert!(!parse_flag_secure("", sf_hidden_symbolic).flag_secure);
        let sf_hidden_hex = "\
+ Layer (com.bank.app/com.bank.PinActivity#0)
  flags=81
";
        assert!(!parse_flag_secure("", sf_hidden_hex).flag_secure);

        // 7. SurfaceFlinger: visible secure layer (bare-hex `flags=82` or `OPAQUE | SECURE`) -> true.
        let sf_visible_bare_hex = "\
+ Layer (com.bank.app/com.bank.PinActivity#0)
  flags=82
";
        assert!(parse_flag_secure("", sf_visible_bare_hex).flag_secure);
        let sf_visible_symbolic = "\
+ Layer (com.bank.app/com.bank.PinActivity#0)
  flags=0x00000082 (OPAQUE | SECURE)
";
        assert!(parse_flag_secure("", sf_visible_symbolic).flag_secure);
    }

    #[test]
    fn android15_per_display_focus_scoping_protects_display_zero() {
        // Secondary display appears AFTER display 0 (would previously clobber display 0 focus).
        let windows = "\
WINDOW MANAGER DISPLAY CONTENTS (dumpsys window displays)
  Display: mDisplayId=0
    mCurrentFocus=Window{111 u0 com.primary.app/com.primary.app.HomeActivity}
    mFocusedApp=ActivityRecord{a1 u0 com.primary.app/.HomeActivity t10}
  Display: mDisplayId=2
    mCurrentFocus=Window{222 u0 com.virtual.app/com.virtual.app.WorkerActivity}
    mFocusedApp=ActivityRecord{b2 u0 com.virtual.app/.WorkerActivity t11}
";
        let activities = "\
  Display #2 (activities from top to bottom):
    topResumedActivity=ActivityRecord{b2 u0 com.virtual.app/.WorkerActivity t11}
  Display #0 (activities from top to bottom):
    topResumedActivity=ActivityRecord{a1 u0 com.primary.app/.HomeActivity t10}
";
        let fg0 = parse_foreground_state(activities, windows);
        assert_eq!(fg0.primary_package.as_deref(), Some("com.primary.app"));
        assert_eq!(fg0.focused_package.as_deref(), Some("com.primary.app"));
        assert_eq!(
            fg0.focused_window.as_deref(),
            Some("com.primary.app/com.primary.app.HomeActivity")
        );

        // Explicit display 2 scoping returns the virtual display's foreground state.
        let fg2 = parse_foreground_state_for_display(activities, windows, Some(2));
        assert_eq!(fg2.primary_package.as_deref(), Some("com.virtual.app"));
        assert_eq!(fg2.focused_package.as_deref(), Some("com.virtual.app"));
        assert_eq!(
            fg2.focused_window.as_deref(),
            Some("com.virtual.app/com.virtual.app.WorkerActivity")
        );

        // Unknown display returns empty cleanly.
        let fg9 = parse_foreground_state_for_display(activities, windows, Some(9));
        assert_eq!(fg9.primary_package, None);
        assert_eq!(fg9.focused_window, None);
        assert_eq!(fg9.source, "none");
    }

    #[test]
    fn extracts_hist_activity_record_pids_and_resolves_resumed_pid() {
        let act = "\
  topResumedActivity=ActivityRecord{deadbeef u0 com.example.shop/.CheckoutActivity t42}
  * Hist  #0: ActivityRecord{deadbeef u0 com.example.shop/.CheckoutActivity t42}
      packageName=com.example.shop processName=com.example.shop:checkout
      app=ProcessRecord{1234567 24819:com.example.shop:checkout/u0a312}
  * Hist  #1: ActivityRecord{cafe0001 u0 com.android.launcher/.Launcher t1}
      packageName=com.android.launcher processName=com.android.launcher
      app=ProcessRecord{7654321 3102:com.android.launcher/u0a88}
";
        let all = parse_activity_record_pids(act);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].record_id, "deadbeef");
        assert_eq!(all[0].pid, 24819);
        assert_eq!(all[0].process, "com.example.shop:checkout");
        assert_eq!(all[1].pid, 3102);

        let resumed = resolve_resumed_activity_pid(act).expect("resumed pid");
        assert_eq!(resumed.pid, 24819);
        assert_eq!(resumed.activity, "com.example.shop/.CheckoutActivity");
        assert_eq!(resumed.user_id, Some(0));
    }

    #[test]
    fn parses_battery_and_thermal_telemetry() {
        let bat = "\
Current Battery Service state:
  AC powered: false
  USB powered: true
  Wireless powered: false
  status: 2
  health: 2
  present: true
  level: 78
  scale: 100
  voltage: 4120
  temperature: 342
";
        let therm = "\
IsStatusOverride: false
Thermal Status: 2
Cached temperatures:
  Temperature{mValue=34.0, mType=3, mName=VIRTUAL-SKIN, mStatus=1}
  Temperature{mValue=-999.0, mType=0, mName=invalid-sensor, mStatus=0}
HAL Ready: true
Current temperatures from HAL:
  Temperature{mValue=37.5, mType=3, mName=VIRTUAL-SKIN, mStatus=2}
  Temperature{mValue=44.2, mType=0, mName=cpu0-usr, mStatus=1}
";
        let tel = parse_power_thermal_telemetry(bat, therm);
        assert_eq!(tel.battery.level, Some(78));
        assert_eq!(tel.battery.scale, Some(100));
        assert_eq!(tel.battery.temperature_c, Some(34.2));
        assert_eq!(tel.battery.voltage_mv, Some(4120));
        assert_eq!(tel.battery.status.as_deref(), Some("charging"));
        assert_eq!(tel.battery.health.as_deref(), Some("good"));
        assert!(tel.battery.usb_powered);
        assert!(!tel.battery.ac_powered);
        assert!(tel.battery.present);

        assert_eq!(tel.thermal.severity, ThermalSeverity::Moderate);
        assert_eq!(tel.thermal.status_code, Some(2));
        assert!(!tel.thermal.severity.is_throttling());
        assert_eq!(tel.thermal.sensors.len(), 2);
        assert_eq!(tel.thermal.skin_temperature_c, Some(37.5));
        assert_eq!(tel.thermal.max_temperature_c, Some(44.2));
    }

    #[test]
    fn parses_app_exit_info_and_dropbox_crashes() {
        let exit_out = "\
PackageName: com.example.app
  Historical Process Exit for userId=0
    ApplicationExitInfo #0:
      timestamp=2026-12-25 14:22:10.123
      pid=14235
      realUid=10234
      process=com.example.app
      reason=4 (APP CRASH(EXCEPTION))
      subreason=0 (UNKNOWN)
      status=0
      importance=100
      pss=128MB
      rss=256MB
      description=Process com.example.app (pid 14235) has died
";
        let exits = parse_app_exit_info(exit_out);
        assert_eq!(exits.len(), 1);
        assert_eq!(exits[0].package, "com.example.app");
        assert_eq!(exits[0].pid, Some(14235));
        assert_eq!(exits[0].uid, Some(10234));
        assert_eq!(exits[0].reason, "4 (APP CRASH(EXCEPTION))");
        assert_eq!(exits[0].pss_kb, Some(131_072));
        assert_eq!(exits[0].rss_kb, Some(262_144));
        assert!(exits[0].description.contains("has died"));

        let dropbox = "\
========================================
2026-12-25 14:22:11 data_app_crash (text, 1842 bytes)
Process: com.example.app
PID: 14235
Package: com.example.app v102 (1.0.2)

java.lang.NullPointerException: missing view
\tat com.example.app.MainActivity.onCreate(MainActivity.java:42)
========================================
2026-12-25 14:25:00 data_app_anr (text, 4096 bytes)
Process: com.example.app:bg
PID: 15001
Package: com.example.app v102 (1.0.2)
Subject: Input dispatching timed out

DALVIK THREADS (24):
";
        let crashes = parse_dropbox_crashes(dropbox);
        assert_eq!(crashes.len(), 2);
        assert_eq!(crashes[0].kind, "crash");
        assert_eq!(crashes[0].package, "com.example.app");
        assert_eq!(crashes[0].pid, Some(14235));
        assert!(
            crashes[0]
                .summary_lines
                .first()
                .is_some_and(|l| l.contains("NullPointerException"))
        );
        assert_eq!(crashes[1].kind, "anr");
        assert_eq!(crashes[1].process, "com.example.app:bg");
        assert_eq!(crashes[1].subject, "Input dispatching timed out");
    }

    #[test]
    fn parses_structured_notifications_with_channel_snoozed_and_actions() {
        let out = "\
Current Notification Manager state:
  Notification List:
    NotificationRecord(0x0a1b2c3d: pkg=com.kakao.talk user=UserHandle{0} id=2 tag=null importance=4 key=0|com.kakao.talk|2|null|10123: Notification(channel=direct_msg pri=1 flags=0x10 category=msg))
      uid=10123 userId=0
      key=0|com.kakao.talk|2|null|10123
      notification=
        when=1765180000123
        actions=[
          Action(icon=0x1, title=\"Reply\", actionIntent=PendingIntent{...})
          Action(icon=0x2, title=\"Mark as read\", actionIntent=PendingIntent{...})
        ]
        extras={
          android.title=String (Alice)
          android.text=SpannableString (On my way)
          android.subText=String (Work)
        }
  Snoozed notifications:
    NotificationRecord(0x0a1b2c3d: pkg=com.kakao.talk user=UserHandle{0} id=2 tag=null importance=4 key=0|com.kakao.talk|2|null|10123: Notification(channel=direct_msg))
    NotificationRecord(0x99887766: pkg=com.slack user=UserHandle{0} id=9 tag=null importance=3 key=0|com.slack|9|null|10400: Notification(channel=mentions flags=0x0))
      uid=10400
      key=0|com.slack|9|null|10400
      extras={
        android.title=String (#eng)
        android.text=String (Build green)
      }
";
        let items = parse_structured_notifications(out);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].package, "com.kakao.talk");
        assert_eq!(items[0].channel_id, "direct_msg");
        assert_eq!(items[0].sub_text, "Work");
        assert_eq!(items[0].importance, Some(4));
        assert_eq!(items[0].uid, Some(10123));
        assert!(items[0].snoozed);
        assert_eq!(items[0].actions, vec!["Reply", "Mark as read"]);
        assert_eq!(items[1].package, "com.slack");
        assert_eq!(items[1].channel_id, "mentions");
        assert!(items[1].snoozed);
    }

    #[test]
    fn call_state_ignores_ended_calls_after_an_empty_calls_section() {
        let telephony = "Phone Id=0\n  mCallState=0\nPhone Id=1\n  mCallState=0\n";
        // Galaxy A35 / Android 16: `mCalls:` is empty and its sibling holds the call history.
        let telecom = "CallsManager: \n  mCalls: \n  mCallAudioManager:\n    All calls:\n      TC@1\n    Enter RINGING\n    state=ACTIVE\n";
        let state = parse_call_state(telephony, telecom);
        assert!(!state.in_call);
        assert!(!state.ringing);
        assert!(!state.offhook);
        assert_eq!(state.state, "idle");
        assert!(state.telecom_calls.is_empty());
    }

    #[test]
    fn call_state_still_reports_a_live_call_nested_under_calls() {
        let telecom = "CallsManager: \n  mCalls: \n    [Call id=TC@2, state=RINGING, self_managed]\n  mCallAudioManager:\n    state=ACTIVE\n";
        let state = parse_call_state("", telecom);
        assert!(state.in_call);
        assert!(state.ringing);
        assert!(
            !state.offhook,
            "the sibling section must not add a second state"
        );
        assert_eq!(state.telecom_calls.len(), 1);
    }

    #[test]
    fn auth_state_ignores_a_locked_profile_when_the_current_user_is_unlocked() {
        // Galaxy S26 / Android 17 with Dual Messenger (95) and a locked Secure Folder (150).
        let trust = " User \"Owner\" (id=0, flags=0x4c13) (current): trustState=UNTRUSTED, trustManaged=0, deviceLocked=0, isActiveUnlockRunning=0, strongAuthRequired=0x0\n User \"Dual\" (id=95, flags=0x20001010) (profile with unified challenge): deviceLocked=0\n User \"Folder\" (id=150, flags=0x61010) (profile with separate challenge): deviceLocked=1\n";
        let unlocked = parse_auth_state("", trust, "", "", "");
        assert!(!unlocked.locked);
        assert!(!unlocked.auth_required);
        assert!(unlocked.lock_reasons.is_empty());

        let locked = parse_auth_state(
            "",
            &trust.replace(
                "trustManaged=0, deviceLocked=0",
                "trustManaged=0, deviceLocked=1",
            ),
            "",
            "",
            "",
        );
        assert!(locked.locked);
        assert_eq!(locked.lock_reasons, vec!["trust:deviceLocked"]);
    }

    #[test]
    fn call_state_handles_tabs_extended_states_disconnected_and_voip_false() {
        // Tab-indented live call nested under 2-space `mCalls:` header, cellular `voip=false`.
        let tab_telecom = "CallsManager:\n  mCalls:\n\t[Call id=TC@1, state=ON_HOLD, voip=false]\n  mCallAudioManager:\n    state=RINGING\n";
        let state = parse_call_state("", tab_telecom);
        assert!(state.in_call);
        assert!(state.offhook);
        assert!(!state.ringing);
        assert!(!state.is_voip, "voip=false must not set is_voip");
        assert_eq!(state.state, "offhook");
        assert_eq!(state.telecom_calls.len(), 1);

        // ANSWERED + self_mng -> offhook & VoIP.
        let answered = "  mCalls:\n    [Call id=TC@2, state=ANSWERED, self_mng]\n";
        let state = parse_call_state("", answered);
        assert!(state.in_call);
        assert!(state.offhook);
        assert!(!state.ringing);
        assert!(state.is_voip);

        // SIMULATED_RINGING + voip=true -> ringing & VoIP.
        let sim_ring = "  mCalls:\n    [Call id=TC@3, state=SIMULATED_RINGING, voip=true]\n";
        let state = parse_call_state("", sim_ring);
        assert!(state.in_call);
        assert!(state.ringing);
        assert!(!state.offhook);
        assert!(state.is_voip);
        assert_eq!(state.state, "ringing");

        // DISCONNECTED call inside `mCalls:` must not report an active call.
        let disc = "  mCalls:\n    [Call id=TC@4, state=DISCONNECTED, voip=true]\n";
        let state = parse_call_state("", disc);
        assert!(!state.in_call);
        assert!(!state.ringing);
        assert!(!state.offhook);
        assert!(!state.is_voip);
        assert_eq!(state.state, "idle");
        assert!(state.telecom_calls.is_empty());
    }

    #[test]
    fn auth_state_trust_fallback_wrapped_secondary_user_and_adversarial_names() {
        // 1. Multi-line `dumpsys trust` with NO `(current)` marker: locked & unlocked fallback.
        let no_current_locked = "\
Trust manager state:
 User \"Owner\" (id=0, flags=0x4c13): trustState=UNTRUSTED, deviceLocked=0
 User \"Folder\" (id=150, flags=0x61010): deviceLocked=1
";
        assert!(parse_auth_state("", no_current_locked, "", "", "").locked);
        let no_current_unlocked = "\
Trust manager state:
 User \"Owner\" (id=0, flags=0x4c13): trustState=UNTRUSTED, deviceLocked=0
 User \"Folder\" (id=150, flags=0x61010): deviceLocked=0
";
        assert!(!parse_auth_state("", no_current_unlocked, "", "", "").locked);

        // 2. Wrapped `deviceLocked=1` on a continuation line right after `(current)`.
        let wrapped_locked = "\
Trust manager state:
 User \"Owner\" (id=0, flags=0x13) (current)
   trustState=UNTRUSTED
   deviceLocked=1
 User \"Folder\" (id=150, flags=0x61010): deviceLocked=0
";
        assert!(parse_auth_state("", wrapped_locked, "", "", "").locked);

        let wrapped_unlocked = "\
Trust manager state:
 User \"Owner\" (id=0, flags=0x13) (current)
   trustState=TRUSTED
   deviceLocked=0
 User \"Folder\" (id=150, flags=0x61010): deviceLocked=1
";
        assert!(!parse_auth_state("", wrapped_unlocked, "", "", "").locked);

        // 3. Secondary active user `id=10 (current)` unlocked while `id=0` is locked (and vice versa).
        let secondary_unlocked = "\
 User \"Owner\" (id=0, flags=0x4c13): deviceLocked=1
 User \"Guest\" (id=10, flags=0x10) (current): deviceLocked=0
";
        assert!(!parse_auth_state("", secondary_unlocked, "", "", "").locked);
        let secondary_locked = "\
 User \"Owner\" (id=0, flags=0x4c13): deviceLocked=0
 User \"Guest\" (id=10, flags=0x10) (current): deviceLocked=1
";
        assert!(parse_auth_state("", secondary_locked, "", "", "").locked);

        // 4. Adversarial profile name `"Work (current)"` and `Events:` line containing `(current)`.
        let adversarial_unlocked = "\
Trust manager state:
 User \"Owner\" (id=0, flags=0x4c13) (current): trustState=TRUSTED, deviceLocked=0
   Events:
     01-01 00:00:00 message=\"(current) deviceLocked=1\"
 User \"Work (current)\" (id=150, flags=0x61010) (profile with separate challenge): deviceLocked=1
";
        assert!(!parse_auth_state("", adversarial_unlocked, "", "", "").locked);

        // Without any real `(current)` user header, adversarial lines must fall back fail-safe.
        let adversarial_no_real_current = "\
Trust manager state:
 Events:
   01-01 00:00:00 message=\"(current) deviceLocked=0\"
 User \"Work (current)\" (id=150, flags=0x61010) (profile with separate challenge): deviceLocked=1
";
        assert!(parse_auth_state("", adversarial_no_real_current, "", "", "").locked);
    }

    #[test]
    fn multiline_notifications_hardening_custom_keys_code_spoofing_ticker_cjk_and_unclosed() {
        // 1. Single-line `android.text=String (hello)` followed by key containing spaces.
        let custom_key = "\
  Notification List:
    NotificationRecord(0x1: pkg=com.example.a key=0|a|1|null|1: Notification(channel=c flags=0x0))
      extras={
        android.text=String (hello)
        my custom key=String (other)
      }
";
        let list = parse_notifications(custom_key);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].text, "hello");

        // 2. Code/JSON multi-line body containing `run()\n}` at indent < entry_indent AND at extras_indent.
        let code_body = "\
  Notification List:
    NotificationRecord(0x2: pkg=com.example.dev key=0|dev|2|null|2: Notification(channel=dev flags=0x0))
      extras={
        android.title=String (Snippet)
        android.text=String (if (ok) {
  run()
}
and inner brace at extras indent:
      }
still here)
      }
      mCreationTimeMs=1765180000222
";
        let list = parse_notifications(code_body);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Snippet");
        assert_eq!(
            list[0].text,
            "if (ok) {\n  run()\n}\nand inner brace at extras indent:\n      }\nstill here"
        );
        assert_eq!(list[0].posted_at_ms, Some(1_765_180_000_222));

        // 3. Spoofed `android.subText` and metadata inside multi-line `android.text`.
        let spoof = "\
  Notification List:
    NotificationRecord(0x3: pkg=com.example.msg key=0|msg|3|null|3: Notification(channel=chat flags=0x10 category=msg))
      uid=10030
      key=0|msg|3|null|3
      extras={
        android.title=String (Alice)
        android.text=String (hello
android.subText=String (fake)
        android.subText=String (indented fake)
postTime=9999999999999 ONGOING_EVENT category=call
bye)
        android.subText=String (RealSub)
      }
      mCreationTimeMs=1765180000333
";
        let plain = parse_notifications(spoof);
        assert_eq!(plain.len(), 1);
        assert_eq!(plain[0].posted_at_ms, Some(1_765_180_000_333));
        assert!(!plain[0].ongoing);
        assert_eq!(plain[0].category, "msg");

        let structured = parse_structured_notifications(spoof);
        assert_eq!(structured.len(), 1);
        assert_eq!(structured[0].sub_text, "RealSub");
        assert_eq!(structured[0].posted_at_ms, Some(1_765_180_000_333));
        assert!(!structured[0].ongoing);
        assert_eq!(structured[0].category, "msg");
        assert_eq!(structured[0].channel_id, "chat");

        // 4. Multi-line `tickerText=` before `extras={`.
        let ticker = "\
  Notification List:
    NotificationRecord(0x4: pkg=com.example.news key=0|news|4|null|4: Notification(channel=breaking flags=0x0))
      uid=10040
      key=0|news|4|null|4
      notification=
        tickerText=Breaking
column zero continuation
  postTime=9999999999999 ONGOING_EVENT
        vis=PUBLIC
        extras={
          android.title=String (Headline)
          android.text=String (Details)
        }
      mCreationTimeMs=1765180000444
";
        let list = parse_notifications(ticker);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Headline");
        assert_eq!(list[0].text, "Details");
        assert_eq!(list[0].posted_at_ms, Some(1_765_180_000_444));
        assert!(!list[0].ongoing);

        // 5. CJK full-width spaces `\u{3000}\u{3000}}` (6 UTF-8 bytes) and CRLF `\r\n`.
        let cjk_crlf = concat!(
            "  Notification List:\r\n",
            "    NotificationRecord(0x5: pkg=com.example.cjk key=0|cjk|5|null|5: Notification(channel=c flags=0x0))\r\n",
            "      extras={\r\n",
            "        android.title=String (CJK)\r\n",
            "        android.text=String (line1\r\n",
            "\u{3000}\u{3000}}\r\n",
            "line2)\r\n",
            "      }\r\n",
            "      mCreationTimeMs=1765180000555\r\n",
        );
        let list = parse_notifications(cjk_crlf);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "CJK");
        assert_eq!(list[0].text, "line1\n\u{3000}\u{3000}}\nline2");
        assert_eq!(list[0].posted_at_ms, Some(1_765_180_000_555));

        // 6. Unclosed `extras={` on last record followed by `Snoozed notifications:` does not swallow snoozed.
        let unclosed_snoozed = "\
  Notification List:
    NotificationRecord(0x6: pkg=com.example.cut key=0|cut|6|null|6: Notification(channel=a flags=0x0))
      extras={
        android.text=String (truncated body
still unclosed
  Snoozed notifications:
    NotificationRecord(0x7: pkg=com.example.snoozed key=0|snoozed|7|null|7: Notification(channel=b flags=0x0))
      extras={
        android.title=String (Later)
        android.text=String (Snoozed text)
      }
";
        let items = parse_structured_notifications(unclosed_snoozed);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].package, "com.example.cut");
        assert!(!items[0].snoozed);
        assert_eq!(items[1].package, "com.example.snoozed");
        assert_eq!(items[1].title, "Later");
        assert_eq!(items[1].text, "Snoozed text");
        assert!(items[1].snoozed);

        // 7. `publicNotification=` with its own `extras={...}` at the same indent must not be
        // swallowed by the primary `notification=`'s `extras={...}`.
        let with_public = "\
  Notification List:
    NotificationRecord(0x8: pkg=com.example.priv key=0|priv|8|null|8: Notification(channel=dm flags=0x0))
      uid=10080
      key=0|priv|8|null|8
      notification=
        extras={
          android.title=String (Private Title)
          android.text=String (line1
line2)
          android.showWhen=Boolean (true)
        }
      publicNotification=
        extras={
          android.title=String (Public Title)
          android.text=String (New message)
        }
      mCreationTimeMs=1765180000888
";
        let list = parse_notifications(with_public);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Private Title");
        assert_eq!(list[0].text, "line1\nline2");
        assert_eq!(list[0].posted_at_ms, Some(1_765_180_000_888));

        // 8. Array extra (`CharSequence[] (2)`) followed by `android.subText` and `android.text`
        // must not consume the following extra.
        let with_array = "\
  Notification List:
    NotificationRecord(0x9: pkg=com.example.mail key=0|mail|9|null|9: Notification(channel=inbox flags=0x0))
      extras={
        android.title=String (Inbox)
        android.textLines=CharSequence[] (2)
          [0] Message one
          [1] Message two
        android.subText=String (me@example.com)
        android.text=String (2 new messages)
      }
";
        let structured = parse_structured_notifications(with_array);
        assert_eq!(structured.len(), 1);
        assert_eq!(structured[0].title, "Inbox");
        assert_eq!(structured[0].sub_text, "me@example.com");
        assert_eq!(structured[0].text, "2 new messages");

        // 9. Inline `mCalls:` live call and unindented trust `deviceLocked=1` after unlocked current user.
        let inline_calls = "  mCalls: [Call state=ACTIVE, voip=true]\n";
        let cs = parse_call_state("", inline_calls);
        assert!(cs.in_call);
        assert!(cs.is_voip);
        assert_eq!(cs.state, "offhook");

        let unindented_trust = "\
  User \"Owner\" (id=0, flags=0x13) (current): deviceLocked=0
deviceLocked=1
";
        assert!(!parse_auth_state("", unindented_trust, "", "", "").locked);
    }
}
