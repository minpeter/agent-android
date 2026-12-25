//! Fast (`<1ms`) pure-Rust visual & geometric UI detectors:
//!
//! 1. [`snap_point_to_element`] & [`spatial_kernel_consensus`]: DVB-Fovea nearest-interactive
//!    target refinement with bounded snap radius and spatial consensus.
//! 2. [`detect_soft_keyboard`]: bottom-band keyboard geometry/density + AX/IME fusion.
//! 3. [`detect_spinner_motion`]: 2-frame localized high-churn small-region spinner & shimmer
//!    loading detector.
//! 4. [`detect_widget_states`]: pure-Rust checkbox, radio, switch, slider (`0..=100%`),
//!    disabled/greyed-out button (WCAG contrast), and unread notification badge enrichment.

use std::collections::VecDeque;
use std::time::Instant;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::ocr::{BBox, UiElement};
use crate::som::classify_switch_state_rgb;

/// Default maximum snap distance (in pixels) for [`snap_point_to_element`].
pub const DEFAULT_MAX_SNAP_RADIUS_PX: f64 = 24.0;
/// Default spatial kernel consensus radius (pixels, DVB-Fovea `R = 20px`).
pub const DEFAULT_SPATIAL_CONSENSUS_RADIUS_PX: f64 = 20.0;

// ---------------------------------------------------------------------------
// 1. Point Snap & Spatial Kernel Consensus (<1ms)
// ---------------------------------------------------------------------------

/// Result of refining a raw `(x, y)` click coordinate against known UI elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointSnapResult {
    pub original_point: (i32, i32),
    pub snapped_point: (i32, i32),
    pub snapped: bool,
    pub inside_bounds: bool,
    pub distance_px: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub element_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// Returns `true` when `el` is an interactive control suitable for tap snapping or
/// `InteractiveOnly` SoM marking.
pub fn is_interactive_element(el: &UiElement) -> bool {
    if el.clickable {
        return true;
    }
    let role = el.role.trim().to_ascii_lowercase();
    matches!(
        role.as_str(),
        "button"
            | "imagebutton"
            | "icon"
            | "switch"
            | "toggle"
            | "checkbox"
            | "radio"
            | "radiobutton"
            | "slider"
            | "seekbar"
            | "textfield"
            | "edittext"
            | "tab"
            | "link"
            | "menuitem"
            | "fab"
            | "chip"
            | "keyboard_key"
    )
}

fn distance_to_bbox(px: i32, py: i32, b: BBox) -> f64 {
    let dx = if px < b.x {
        b.x - px
    } else if px > b.x2() {
        px - b.x2()
    } else {
        0
    };
    let dy = if py < b.y {
        b.y - py
    } else if py > b.y2() {
        py - b.y2()
    } else {
        0
    };
    ((f64::from(dx) * f64::from(dx)) + (f64::from(dy) * f64::from(dy))).sqrt()
}

/// Refine a raw `(x, y)` tap coordinate to the nearest interactive element within
/// `max_snap_radius_px` (`<1ms` pure Rust).
///
/// - If `(x, y)` falls inside one or more interactive boxes, selects the smallest-area
///   containing interactive element and snaps to its center (preventing edge misses).
/// - Otherwise selects the closest interactive element whose edge distance is
///   `<= max_snap_radius_px` (breaking ties by smaller area).
/// - If no interactive element qualifies, returns the original point unchanged (`snapped: false`).
pub fn snap_point_to_element(
    x: i32,
    y: i32,
    elements: &[UiElement],
    max_snap_radius_px: f64,
) -> PointSnapResult {
    let radius = max_snap_radius_px.max(0.0);
    let mut best_inside: Option<(&UiElement, i64)> = None;
    let mut best_near: Option<(&UiElement, f64, i64)> = None;

    for el in elements {
        if !el.enabled || el.bounds.width <= 0 || el.bounds.height <= 0 {
            continue;
        }
        if !is_interactive_element(el) {
            continue;
        }
        let b = el.bounds;
        let area = b.area();
        let dist = distance_to_bbox(x, y, b);
        if dist == 0.0 {
            if best_inside.is_none_or(|(_, a)| area < a) {
                best_inside = Some((el, area));
            }
        } else if dist <= radius {
            let better = match best_near {
                None => true,
                Some((_, bd, ba)) => dist < bd - 0.5 || ((dist - bd).abs() <= 0.5 && area < ba),
            };
            if better {
                best_near = Some((el, dist, area));
            }
        }
    }

    if let Some((el, _)) = best_inside {
        let center = el.bounds.center();
        let move_dist =
            (((f64::from(center.0 - x)).powi(2)) + ((f64::from(center.1 - y)).powi(2))).sqrt();
        return PointSnapResult {
            original_point: (x, y),
            snapped_point: center,
            snapped: true,
            inside_bounds: true,
            distance_px: (move_dist * 100.0).round() / 100.0,
            element_ref: Some(el.element_ref.clone()),
            label: Some(el.label.clone()),
            role: Some(el.role.clone()),
        };
    }

    if let Some((el, dist, _)) = best_near {
        let center = el.bounds.center();
        return PointSnapResult {
            original_point: (x, y),
            snapped_point: center,
            snapped: true,
            inside_bounds: false,
            distance_px: (dist * 100.0).round() / 100.0,
            element_ref: Some(el.element_ref.clone()),
            label: Some(el.label.clone()),
            role: Some(el.role.clone()),
        };
    }

    PointSnapResult {
        original_point: (x, y),
        snapped_point: (x, y),
        snapped: false,
        inside_bounds: false,
        distance_px: 0.0,
        element_ref: None,
        label: None,
        role: None,
    }
}

/// DVB-Fovea `<1ms` Spatial Kernel Consensus over candidate coordinate proposals.
///
/// Finds the highest-density cluster mode within `radius_px` (using Epanechnikov kernel
/// weights) and returns `(consensus_x, consensus_y, agreement_confidence)` where confidence
/// is in `[0.0, 1.0]`.
pub fn spatial_kernel_consensus(
    proposals: &[(f64, f64)],
    radius_px: f64,
) -> Option<(f64, f64, f64)> {
    if proposals.is_empty() {
        return None;
    }
    let r = radius_px.max(1.0);
    let r2 = r * r;
    let n = proposals.len() as f64;
    let mut best_weight = -1.0f64;
    let mut best_center = proposals[0];

    for &(px, py) in proposals {
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let mut w_sum = 0.0f64;
        let mut wx = 0.0f64;
        let mut wy = 0.0f64;
        for &(qx, qy) in proposals {
            if !qx.is_finite() || !qy.is_finite() {
                continue;
            }
            let d2 = (px - qx).powi(2) + (py - qy).powi(2);
            if d2 <= r2 {
                let w = 1.0 - (d2 / r2);
                w_sum += w;
                wx += w * qx;
                wy += w * qy;
            }
        }
        if w_sum > best_weight {
            best_weight = w_sum;
            if w_sum > 0.0 {
                best_center = (wx / w_sum, wy / w_sum);
            }
        }
    }

    if best_weight <= 0.0 {
        return None;
    }
    let confidence = (best_weight / n).clamp(0.0, 1.0);
    Some((
        (best_center.0 * 100.0).round() / 100.0,
        (best_center.1 * 100.0).round() / 100.0,
        (confidence * 1000.0).round() / 1000.0,
    ))
}

// ---------------------------------------------------------------------------
// 2. Soft-Keyboard-Up Detector (Bottom-Band Geometry/Density + AX/IME Fusion)
// ---------------------------------------------------------------------------

/// Structured soft-keyboard visibility & safe viewport detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftKeyboardDetection {
    pub visible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<BBox>,
    /// Safe bottom Y coordinate above the soft keyboard (equals `screen_h` when hidden).
    pub safe_bottom_y: i32,
    pub confidence: f64,
    /// Detection source: `"ime_bounds"`, `"ax_keyboard_keys"`, `"visual_bottom_band"`, `"fused"`, or `"none"`.
    pub source: String,
    pub key_count: usize,
}

fn is_keyboard_key_candidate(el: &UiElement, screen_w: i32, screen_h: i32) -> bool {
    let b = el.bounds;
    if b.width <= 0 || b.height <= 0 || b.y < (screen_h * 52) / 100 {
        return false;
    }
    if el.role.eq_ignore_ascii_case("keyboard_key") {
        return true;
    }
    if let Some(ref pkg) = el.package {
        let p = pkg.to_ascii_lowercase();
        if p.contains("inputmethod")
            || p.contains("gboard")
            || p.contains("honeyboard")
            || p.contains("keyboard")
            || p.contains("swiftkey")
        {
            return true;
        }
    }
    // Single-character or compact key label in bottom band (QWERTY / Hangul / numpad / action keys).
    let max_key_w = (screen_w / 3).max(40);
    let max_key_h = (screen_h / 9).max(30);
    if b.width > max_key_w || b.height > max_key_h {
        return false;
    }
    let trimmed = el.label.trim();
    if trimmed.is_empty() {
        return false;
    }
    let char_count = trimmed.chars().count();
    if char_count == 1 {
        let ch = trimmed.chars().next().unwrap();
        return ch.is_alphanumeric() || matches!(ch, '@' | '.' | ',' | '?' | '!' | '-' | '_');
    }
    let low = trimmed.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "space"
            | "enter"
            | "return"
            | "done"
            | "search"
            | "shift"
            | "delete"
            | "backspace"
            | "123"
            | "?123"
            | "abc"
            | "한/영"
            | "이동"
            | "검색"
            | "완료"
            | "다음"
    )
}

fn detect_keyboard_from_elements(
    elements: &[UiElement],
    screen_w: i32,
    screen_h: i32,
) -> Option<(BBox, usize, f64)> {
    let keys: Vec<BBox> = elements
        .iter()
        .filter(|el| is_keyboard_key_candidate(el, screen_w, screen_h))
        .map(|el| el.bounds)
        .collect();
    if keys.len() < 9 {
        return None;
    }
    // Count distinct horizontal rows (cluster center Y within ~18px tolerance).
    let mut row_ys: Vec<i32> = Vec::new();
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let row_tol = (screen_h / 55).clamp(12, 36);
    for b in &keys {
        let cy = b.center().1;
        if !row_ys.iter().any(|&ry| (ry - cy).abs() <= row_tol) {
            row_ys.push(cy);
        }
        min_x = min_x.min(b.x);
        min_y = min_y.min(b.y);
        max_x = max_x.max(b.x2());
        max_y = max_y.max(b.y2());
    }
    let width_span = max_x - min_x;
    if row_ys.len() < 3 || width_span < (screen_w * 55) / 100 {
        return None;
    }
    let bounds = BBox::new(
        0,
        min_y.clamp(0, screen_h),
        screen_w,
        (screen_h - min_y).max(1),
    );
    let conf = (0.72 + ((keys.len().min(30) as f64) / 30.0) * 0.23).min(0.95);
    Some((bounds, keys.len(), (conf * 1000.0).round() / 1000.0))
}

fn detect_keyboard_visual_band(rgb: &RgbImage) -> Option<(BBox, f64)> {
    let (w, h) = (rgb.width() as i32, rgb.height() as i32);
    if w < 120 || h < 200 {
        return None;
    }
    // Scan bottom 42% in 12-pixel horizontal strips (subsampled x step = 4 for <0.3ms).
    let start_y = (h * 58) / 100;
    let strip_h = (h / 45).clamp(8, 24);
    let x_step = (w / 140).clamp(2, 8);

    let mut high_edge_strips: Vec<i32> = Vec::new();
    let mut y = start_y;
    while y + strip_h <= h {
        let mid_y = (y + strip_h / 2) as u32;
        let mut transitions = 0u32;
        let mut samples = 0u32;
        let mut chroma_sum = 0u64;
        let mut prev_luma: Option<i32> = None;

        let mut x = (w / 20).max(2);
        let x_end = w - (w / 20).max(2);
        while x < x_end {
            let p = rgb.get_pixel(x as u32, mid_y);
            let luma =
                (299 * i32::from(p[0]) + 587 * i32::from(p[1]) + 114 * i32::from(p[2])) / 1000;
            let chroma = i32::from(p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]));
            chroma_sum += chroma as u64;
            if let Some(pl) = prev_luma
                && (luma - pl).abs() >= 16
            {
                transitions += 1;
            }
            prev_luma = Some(luma);
            samples += 1;
            x += x_step;
        }
        if samples > 16 {
            let mean_chroma = chroma_sum as f64 / f64::from(samples);
            // Keyboard key rows are low-chroma with periodic key-gap luminance transitions (~12..45 edges).
            if mean_chroma < 28.0 && (10..=60).contains(&transitions) {
                high_edge_strips.push(y);
            }
        }
        y += strip_h;
    }

    // Require at least 4 qualifying periodic low-chroma key strips spanning >= 18% screen height.
    if high_edge_strips.len() < 4 {
        return None;
    }
    let top_y = high_edge_strips[0];
    let bot_y = *high_edge_strips.last().unwrap() + strip_h;
    if bot_y - top_y < (h * 18) / 100 {
        return None;
    }
    let bounds = BBox::new(0, top_y, w, (h - top_y).max(1));
    let conf = (0.58 + (high_edge_strips.len().min(12) as f64 / 12.0) * 0.22).min(0.80);
    Some((bounds, (conf * 1000.0).round() / 1000.0))
}

/// Detect whether the Android soft keyboard is currently open by fusing authoritative
/// `ime_bounds` (from `WindowManager`/AX), bottom-band key-grid elements, and optional
/// visual bottom-band periodicity.
pub fn detect_soft_keyboard(
    rgb: Option<&RgbImage>,
    elements: &[UiElement],
    ime_bounds: Option<[i32; 4]>,
    screen_w: u32,
    screen_h: u32,
) -> SoftKeyboardDetection {
    let sw = screen_w as i32;
    let sh = screen_h as i32;

    let ime_box = ime_bounds.and_then(|[l, t, r, b]| {
        let w = r - l;
        let h = b - t;
        if w > 0 && h > 40 && t < sh {
            Some(BBox::new(l.max(0), t.max(0), w, h))
        } else {
            None
        }
    });

    let elem_hit = detect_keyboard_from_elements(elements, sw, sh);
    let vis_hit = rgb.and_then(detect_keyboard_visual_band);

    if let Some(ime) = ime_box {
        let (source, key_count, conf) = match elem_hit {
            Some((_, kc, _)) => ("fused".to_string(), kc, 0.99),
            None => (
                if vis_hit.is_some() {
                    "fused".to_string()
                } else {
                    "ime_bounds".to_string()
                },
                0,
                0.96,
            ),
        };
        return SoftKeyboardDetection {
            visible: true,
            bounds: Some(ime),
            safe_bottom_y: ime.y.clamp(0, sh),
            confidence: conf,
            source,
            key_count,
        };
    }

    if let Some((kb, kc, conf)) = elem_hit {
        let (final_conf, src) = if vis_hit.is_some() {
            ((conf + 0.04).min(0.98), "fused")
        } else {
            (conf, "ax_keyboard_keys")
        };
        return SoftKeyboardDetection {
            visible: true,
            bounds: Some(kb),
            safe_bottom_y: kb.y.clamp(0, sh),
            confidence: final_conf,
            source: src.to_string(),
            key_count: kc,
        };
    }

    if let Some((vb, conf)) = vis_hit {
        return SoftKeyboardDetection {
            visible: true,
            bounds: Some(vb),
            safe_bottom_y: vb.y.clamp(0, sh),
            confidence: conf,
            source: "visual_bottom_band".to_string(),
            key_count: 0,
        };
    }

    SoftKeyboardDetection {
        visible: false,
        bounds: None,
        safe_bottom_y: sh,
        confidence: 0.0,
        source: "none".to_string(),
        key_count: 0,
    }
}

// ---------------------------------------------------------------------------
// 3. 2-Frame Localized Spinner / Shimmer Loading Detector (<1ms)
// ---------------------------------------------------------------------------

/// One localized animated loading region detected between two consecutive frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinnerMotionRegion {
    pub bounds: BBox,
    /// Mean normalized pixel churn inside the region (`0.0..=1.0`).
    pub churn_ratio: f64,
    /// Fraction of total screen area covered by this region.
    pub area_ratio: f64,
    /// `"spinner"` (compact circular/square indicator) or `"shimmer"` (wide loading skeleton bar).
    pub kind: String,
}

/// Output of [`detect_spinner_motion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinnerMotionReport {
    pub loading_detected: bool,
    pub regions: Vec<SpinnerMotionRegion>,
    pub global_diff_ratio: f64,
    pub elapsed_us: u64,
}

/// Detect localized animated spinners or shimmer skeletons between two consecutive RGB frames
/// in `<1ms` via subsampled 16x16 block temporal diff + connected-component clustering.
///
/// Full-screen scrolls/transitions (`global_diff_ratio > 0.35`) are intentionally ignored so
/// navigation animations are never misclassified as loading spinners.
pub fn detect_spinner_motion(prev: &RgbImage, curr: &RgbImage) -> SpinnerMotionReport {
    let t0 = Instant::now();
    let (w, h) = prev.dimensions();
    if w == 0 || h == 0 || curr.dimensions() != (w, h) {
        return SpinnerMotionReport {
            loading_detected: false,
            regions: Vec::new(),
            global_diff_ratio: 0.0,
            elapsed_us: t0.elapsed().as_micros() as u64,
        };
    }

    let block = 16u32;
    let cols = w.div_ceil(block) as usize;
    let rows = h.div_ceil(block) as usize;
    let total_blocks = (cols * rows).max(1);
    let mut active = vec![false; total_blocks];
    let mut block_churn = vec![0.0f64; total_blocks];
    let mut active_blocks = 0usize;

    let sample_step = if w.max(h) >= 900 { 4u32 } else { 2u32 };

    for br in 0..rows {
        let y0 = (br as u32) * block;
        let y1 = (y0 + block).min(h);
        for bc in 0..cols {
            let x0 = (bc as u32) * block;
            let x1 = (x0 + block).min(w);
            let mut changed = 0u32;
            let mut count = 0u32;
            let mut y = y0;
            while y < y1 {
                let mut x = x0;
                while x < x1 {
                    let a = prev.get_pixel(x, y);
                    let b = curr.get_pixel(x, y);
                    let d = (i32::from(a[0]) - i32::from(b[0])).abs()
                        + (i32::from(a[1]) - i32::from(b[1])).abs()
                        + (i32::from(a[2]) - i32::from(b[2])).abs();
                    if d >= 36 {
                        changed += 1;
                    }
                    count += 1;
                    x += sample_step;
                }
                y += sample_step;
            }
            if count > 0 {
                let ratio = f64::from(changed) / f64::from(count);
                let idx = br * cols + bc;
                block_churn[idx] = ratio;
                if ratio >= 0.12 {
                    active[idx] = true;
                    active_blocks += 1;
                }
            }
        }
    }

    let global_diff_ratio = active_blocks as f64 / total_blocks as f64;
    // Full-screen transition / scroll: not a localized spinner.
    if active_blocks == 0 || global_diff_ratio > 0.35 {
        return SpinnerMotionReport {
            loading_detected: false,
            regions: Vec::new(),
            global_diff_ratio: (global_diff_ratio * 10_000.0).round() / 10_000.0,
            elapsed_us: t0.elapsed().as_micros() as u64,
        };
    }

    let mut visited = vec![false; total_blocks];
    let mut regions = Vec::new();
    let screen_area = f64::from(w) * f64::from(h);

    for idx in 0..total_blocks {
        if !active[idx] || visited[idx] {
            continue;
        }
        let mut queue = VecDeque::new();
        queue.push_back(idx);
        visited[idx] = true;

        let mut min_c = usize::MAX;
        let mut max_c = 0usize;
        let mut min_r = usize::MAX;
        let mut max_r = 0usize;
        let mut churn_sum = 0.0f64;
        let mut comp_cnt = 0usize;

        while let Some(cur) = queue.pop_front() {
            let r = cur / cols;
            let c = cur % cols;
            min_c = min_c.min(c);
            max_c = max_c.max(c);
            min_r = min_r.min(r);
            max_r = max_r.max(r);
            churn_sum += block_churn[cur];
            comp_cnt += 1;

            for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let nr = r as i32 + dr;
                let nc = c as i32 + dc;
                if nr >= 0 && nr < rows as i32 && nc >= 0 && nc < cols as i32 {
                    let nidx = (nr as usize) * cols + (nc as usize);
                    if active[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                }
            }
        }

        let x0 = (min_c as u32 * block) as i32;
        let y0 = (min_r as u32 * block) as i32;
        let x1 = (((max_c + 1) as u32 * block).min(w)) as i32;
        let y1 = (((max_r + 1) as u32 * block).min(h)) as i32;
        let bw = (x1 - x0).max(1);
        let bh = (y1 - y0).max(1);
        let area_ratio = (f64::from(bw) * f64::from(bh)) / screen_area;
        let aspect = f64::from(bw) / f64::from(bh);
        let mean_churn = churn_sum / (comp_cnt.max(1) as f64);

        let kind = if (0.0002..=0.06).contains(&area_ratio) && (0.45..=2.2).contains(&aspect) {
            Some("spinner")
        } else if area_ratio <= 0.18 && aspect > 2.2 {
            Some("shimmer")
        } else {
            None
        };

        if let Some(k) = kind {
            regions.push(SpinnerMotionRegion {
                bounds: BBox::new(x0, y0, bw, bh),
                churn_ratio: (mean_churn * 1000.0).round() / 1000.0,
                area_ratio: (area_ratio * 10_000.0).round() / 10_000.0,
                kind: k.to_string(),
            });
        }
    }

    SpinnerMotionReport {
        loading_detected: !regions.is_empty(),
        regions,
        global_diff_ratio: (global_diff_ratio * 10_000.0).round() / 10_000.0,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-Widget Visual State Detector (Checkbox, Radio, Switch, Slider,
//    Disabled Button, Unread Notification Badge)
// ---------------------------------------------------------------------------

/// Visual widget classification for [`WidgetStateEnrichment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidgetKind {
    Checkbox,
    Radio,
    Switch,
    Slider,
    Button,
    Icon,
    Tab,
    Other,
}

/// Visual widget state enrichment emitted by [`detect_widget_states`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WidgetStateEnrichment {
    pub element_ref: String,
    pub kind: WidgetKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slider_percent: Option<u8>,
    pub disabled_visual: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wcag_contrast: Option<f64>,
    pub has_unread_badge: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub badge_bounds: Option<BBox>,
}

fn srgb_to_linear(c: u8) -> f64 {
    let s = f64::from(c) / 255.0;
    if s <= 0.03928 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(rgb: [u8; 3]) -> f64 {
    0.2126 * srgb_to_linear(rgb[0])
        + 0.7152 * srgb_to_linear(rgb[1])
        + 0.0722 * srgb_to_linear(rgb[2])
}

fn classify_widget_kind(el: &UiElement) -> WidgetKind {
    let role = el.role.trim().to_ascii_lowercase();
    if role.contains("checkbox") || role == "check" {
        WidgetKind::Checkbox
    } else if role.contains("radio") {
        WidgetKind::Radio
    } else if role.contains("switch") || role.contains("toggle") {
        WidgetKind::Switch
    } else if role.contains("slider") || role.contains("seekbar") {
        WidgetKind::Slider
    } else if role.contains("tab") {
        WidgetKind::Tab
    } else if role.contains("icon") || role.contains("image") {
        WidgetKind::Icon
    } else if role.contains("button") || el.clickable {
        WidgetKind::Button
    } else {
        WidgetKind::Other
    }
}

/// Inspect a square checkbox box: checked checkboxes either have a solid chromatic fill
/// or a distinct interior stroke differing from the outer border backdrop.
fn classify_checkbox_rgb(rgb: &RgbImage, b: BBox) -> Option<bool> {
    let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
    if b.width < 12 || b.height < 12 {
        return None;
    }
    let x0 = (b.x + b.width / 4).clamp(0, iw - 1);
    let x1 = (b.x + (b.width * 3) / 4).clamp(x0 + 1, iw);
    let y0 = (b.y + b.height / 4).clamp(0, ih - 1);
    let y1 = (b.y + (b.height * 3) / 4).clamp(y0 + 1, ih);

    // Sample corner backdrop luminance just inside the outer edge of the bounding box.
    let bx = b.x.clamp(0, iw - 1) as u32;
    let by = b.y.clamp(0, ih - 1) as u32;
    let bg = rgb.get_pixel(bx, by);
    let bg_luma = (299 * i32::from(bg[0]) + 587 * i32::from(bg[1]) + 114 * i32::from(bg[2])) / 1000;

    let mut total = 0u32;
    let mut accent = 0u32;
    let mut diff_from_bg = 0u32;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = rgb.get_pixel(x as u32, y as u32);
            let chroma = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            let luma =
                (299 * i32::from(p[0]) + 587 * i32::from(p[1]) + 114 * i32::from(p[2])) / 1000;
            total += 1;
            if chroma >= 38 {
                accent += 1;
            }
            if (luma - bg_luma).abs() >= 35 {
                diff_from_bg += 1;
            }
        }
    }
    if total < 9 {
        return None;
    }
    let accent_ratio = f64::from(accent) / f64::from(total);
    let diff_ratio = f64::from(diff_from_bg) / f64::from(total);
    if accent_ratio >= 0.25 || diff_ratio >= 0.22 {
        Some(true)
    } else if accent_ratio <= 0.05 && diff_ratio <= 0.08 {
        Some(false)
    } else {
        None
    }
}

/// Inspect a circular radio button: selected radios have a distinct inner core disc
/// differing sharply in luminance or chroma from the surrounding white/neutral mid-ring.
fn classify_radio_rgb(rgb: &RgbImage, b: BBox) -> Option<bool> {
    let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
    if b.width < 12 || b.height < 12 {
        return None;
    }
    let cx = f64::from(b.x) + f64::from(b.width) * 0.5;
    let cy = f64::from(b.y) + f64::from(b.height) * 0.5;
    let radius = f64::from(b.width.min(b.height)) * 0.5;
    let inner_r2 = (radius * 0.36).powi(2);
    let mid_r0_2 = (radius * 0.45).powi(2);
    let mid_r1_2 = (radius * 0.72).powi(2);

    let x0 = b.x.clamp(0, iw - 1);
    let x1 = b.x2().clamp(x0 + 1, iw);
    let y0 = b.y.clamp(0, ih - 1);
    let y1 = b.y2().clamp(y0 + 1, ih);

    let mut inner_luma = 0.0f64;
    let mut inner_chroma = 0.0f64;
    let mut inner_n = 0u32;
    let mut ring_luma = 0.0f64;
    let mut ring_chroma = 0.0f64;
    let mut ring_n = 0u32;

    for y in y0..y1 {
        for x in x0..x1 {
            let d2 = (f64::from(x) - cx).powi(2) + (f64::from(y) - cy).powi(2);
            let p = rgb.get_pixel(x as u32, y as u32);
            let luma = 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
            let chroma = f64::from(p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]));
            if d2 <= inner_r2 {
                inner_luma += luma;
                inner_chroma += chroma;
                inner_n += 1;
            } else if d2 >= mid_r0_2 && d2 <= mid_r1_2 {
                ring_luma += luma;
                ring_chroma += chroma;
                ring_n += 1;
            }
        }
    }
    if inner_n < 4 || ring_n < 8 {
        return None;
    }
    let il = inner_luma / f64::from(inner_n);
    let ic = inner_chroma / f64::from(inner_n);
    let rl = ring_luma / f64::from(ring_n);
    let rc = ring_chroma / f64::from(ring_n);

    if (ic - rc).abs() >= 25.0 || (il - rl).abs() >= 38.0 {
        Some(true)
    } else if (ic - rc).abs() < 10.0 && (il - rl).abs() < 14.0 {
        Some(false)
    } else {
        None
    }
}

/// Estimate slider/seekbar percentage (`0..=100`) along the horizontal midline by finding
/// the rightmost active chromatic track transition (or brightest thumb peak).
fn estimate_slider_percent_rgb(rgb: &RgbImage, b: BBox) -> Option<u8> {
    let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
    if b.width < 40 || b.height < 8 {
        return None;
    }
    let x0 = (b.x + (b.width * 4) / 100).clamp(0, iw - 1);
    let x1 = (b.x + (b.width * 96) / 100).clamp(x0 + 1, iw);
    let span = (x1 - x0).max(1);
    let cy = b.center().1.clamp(0, ih - 1);

    let mut last_active_x: Option<i32> = None;
    let mut active_count = 0i32;
    let y_lo = (cy - 2).max(0);
    let y_hi = (cy + 2).min(ih - 1);

    for x in x0..x1 {
        let mut max_chroma = 0u8;
        for y in y_lo..=y_hi {
            let p = rgb.get_pixel(x as u32, y as u32);
            let ch = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if ch > max_chroma {
                max_chroma = ch;
            }
        }
        if max_chroma >= 36 {
            active_count += 1;
            last_active_x = Some(x);
        }
    }

    if active_count >= 4
        && let Some(ax) = last_active_x
    {
        let pct = (((ax - x0) as f64 / (span as f64)) * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8;
        return Some(pct);
    }
    None
}

/// Measure interior WCAG relative-luminance contrast ratio & maximum chroma to identify
/// visually disabled / greyed-out controls (`contrast < 2.4` and `max_chroma < 18`).
fn analyze_wcag_contrast_rgb(rgb: &RgbImage, b: BBox) -> Option<(f64, u8)> {
    let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
    if b.width < 16 || b.height < 12 {
        return None;
    }
    let x0 = (b.x + (b.width * 10) / 100).clamp(0, iw - 1);
    let x1 = (b.x + (b.width * 90) / 100).clamp(x0 + 1, iw);
    let y0 = (b.y + (b.height * 15) / 100).clamp(0, ih - 1);
    let y1 = (b.y + (b.height * 85) / 100).clamp(y0 + 1, ih);

    let step_x = ((x1 - x0) / 24).max(1);
    let step_y = ((y1 - y0) / 12).max(1);

    let mut lumas: Vec<f64> = Vec::with_capacity(256);
    let mut max_chroma = 0u8;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let p = rgb.get_pixel(x as u32, y as u32);
            let ch = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if ch > max_chroma {
                max_chroma = ch;
            }
            lumas.push(relative_luminance([p[0], p[1], p[2]]));
            x += step_x;
        }
        y += step_y;
    }
    if lumas.len() < 10 {
        return None;
    }
    lumas.sort_by(|a, b| a.total_cmp(b));
    let p10 = lumas[lumas.len() / 10];
    let p90 = lumas[(lumas.len() * 9) / 10];
    let contrast = (p90 + 0.05) / (p10 + 0.05);
    Some(((contrast * 100.0).round() / 100.0, max_chroma))
}

/// Detect a compact high-chroma red/coral unread notification dot or count badge in the
/// top-right quadrant of an icon, tab, or button without moving the parent tap center.
fn detect_unread_badge_rgb(rgb: &RgbImage, b: BBox) -> Option<BBox> {
    let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
    if b.width < 20 || b.height < 20 {
        return None;
    }
    let qx0 = (b.x + (b.width * 52) / 100).clamp(0, iw - 1);
    let qx1 = b.x2().clamp(qx0 + 1, iw);
    let qy0 = b.y.clamp(0, ih - 1);
    let qy1 = (b.y + (b.height * 48) / 100).clamp(qy0 + 1, ih);
    let q_area = i64::from(qx1 - qx0) * i64::from(qy1 - qy0);
    if q_area < 25 {
        return None;
    }

    let mut red_cnt = 0i64;
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;

    for y in qy0..qy1 {
        for x in qx0..qx1 {
            let p = rgb.get_pixel(x as u32, y as u32);
            let r = i32::from(p[0]);
            let g = i32::from(p[1]);
            let bl = i32::from(p[2]);
            if r >= 180 && (r - g) >= 65 && (r - bl) >= 55 {
                red_cnt += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }

    let ratio = red_cnt as f64 / q_area as f64;
    // Ignore full red buttons (ratio > 0.55) and noise (< 6 px).
    if red_cnt >= 6 && (0.02..=0.50).contains(&ratio) {
        Some(BBox::new(
            min_x,
            min_y,
            (max_x - min_x + 1).max(1),
            (max_y - min_y + 1).max(1),
        ))
    } else {
        None
    }
}

/// Run fast `<1ms` pure-Rust visual state enrichment across `elements` using `rgb`:
/// - Checkboxes, radio buttons, and toggle switches -> `checked`
/// - Sliders / seekbars -> `slider_percent` (`0..=100`)
/// - Visually greyed-out buttons -> `disabled_visual` (updating `el.enabled = false` for
///   vision-only elements while preserving authoritative AX `enabled`)
/// - Unread notification dots/pills -> `has_unread_badge` + `badge_bounds`
pub fn detect_widget_states(
    rgb: &RgbImage,
    elements: &mut [UiElement],
) -> Vec<WidgetStateEnrichment> {
    let mut out = Vec::new();
    for el in elements.iter_mut() {
        let b = el.bounds;
        if b.width < 12 || b.height < 8 {
            continue;
        }
        let kind = classify_widget_kind(el);
        let is_vision_only = matches!(el.source.as_str(), "onnx" | "vision" | "heuristic" | "ocr");

        let mut checked = None;
        let mut slider_percent = None;
        let mut disabled_visual = false;
        let mut wcag_contrast = None;
        let mut badge_bounds = None;

        match kind {
            WidgetKind::Switch => {
                checked = classify_switch_state_rgb(rgb, b, true);
                if is_vision_only && let Some(c) = checked {
                    el.checked = c;
                }
            }
            WidgetKind::Checkbox => {
                checked = classify_checkbox_rgb(rgb, b);
                if is_vision_only && let Some(c) = checked {
                    el.checked = c;
                }
            }
            WidgetKind::Radio => {
                checked = classify_radio_rgb(rgb, b);
                if is_vision_only && let Some(c) = checked {
                    el.checked = c;
                }
            }
            WidgetKind::Slider => {
                slider_percent = estimate_slider_percent_rgb(rgb, b);
            }
            WidgetKind::Button => {
                if let Some((contrast, max_chroma)) = analyze_wcag_contrast_rgb(rgb, b) {
                    wcag_contrast = Some(contrast);
                    if contrast < 2.4 && max_chroma < 18 {
                        disabled_visual = true;
                        if is_vision_only {
                            el.enabled = false;
                        }
                    }
                }
                badge_bounds = detect_unread_badge_rgb(rgb, b);
            }
            WidgetKind::Icon | WidgetKind::Tab => {
                badge_bounds = detect_unread_badge_rgb(rgb, b);
            }
            WidgetKind::Other => {}
        }

        let has_unread_badge = badge_bounds.is_some();
        if checked.is_some() || slider_percent.is_some() || disabled_visual || has_unread_badge {
            out.push(WidgetStateEnrichment {
                element_ref: el.element_ref.clone(),
                kind,
                checked,
                slider_percent,
                disabled_visual,
                wcag_contrast,
                has_unread_badge,
                badge_bounds,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn ui_el(n: usize, role: &str, x: i32, y: i32, w: i32, h: i32, clickable: bool) -> UiElement {
        UiElement {
            element_ref: format!("@e{n}"),
            label: format!("el_{n}"),
            role: role.into(),
            source: "onnx".into(),
            bounds: BBox::new(x, y, w, h),
            center: (x + w / 2, y + h / 2),
            clickable,
            enabled: true,
            ..Default::default()
        }
    }

    #[test]
    fn snap_point_and_spatial_kernel_consensus_work_sub_ms() {
        let elems = vec![
            ui_el(1, "container", 0, 0, 500, 500, false), // non-interactive ignored
            ui_el(2, "button", 100, 100, 200, 80, true),
            ui_el(3, "icon", 120, 120, 40, 40, true), // nested smaller button
        ];
        // Point inside nested @e3 snaps to smallest containing interactive box (@e3).
        let r1 = snap_point_to_element(135, 135, &elems, 24.0);
        assert!(r1.snapped);
        assert!(r1.inside_bounds);
        assert_eq!(r1.element_ref.as_deref(), Some("@e3"));
        assert_eq!(r1.snapped_point, (140, 140));

        // Point 10px outside @e2 snaps to @e2 within radius=24px.
        let r2 = snap_point_to_element(310, 140, &elems, 24.0);
        assert!(r2.snapped);
        assert!(!r2.inside_bounds);
        assert_eq!(r2.element_ref.as_deref(), Some("@e2"));
        assert_eq!(r2.distance_px, 10.0);

        // Point far outside radius does not snap.
        let r3 = snap_point_to_element(450, 450, &elems, 24.0);
        assert!(!r3.snapped);
        assert_eq!(r3.snapped_point, (450, 450));

        // DVB-Fovea spatial kernel consensus picks tight cluster over outlier.
        let (cx, cy, conf) = spatial_kernel_consensus(
            &[
                (100.0, 200.0),
                (104.0, 202.0),
                (102.0, 198.0),
                (500.0, 500.0),
            ],
            20.0,
        )
        .unwrap();
        assert!((cx - 102.0).abs() < 3.0);
        assert!((cy - 200.0).abs() < 3.0);
        assert!(conf > 0.6);
    }

    #[test]
    fn detect_soft_keyboard_fuses_ime_ax_keys_and_visual_band() {
        // 1. Authoritative IME bounds.
        let det_ime = detect_soft_keyboard(None, &[], Some([0, 1500, 1080, 2400]), 1080, 2400);
        assert!(det_ime.visible);
        assert_eq!(det_ime.safe_bottom_y, 1500);
        assert_eq!(det_ime.source, "ime_bounds");

        // 2. AX keyboard key grid without ime_bounds.
        let mut keys = Vec::new();
        let rows = [
            ("q", "w", "e", "r", "t"),
            ("a", "s", "d", "f", "g"),
            ("z", "x", "c", "v", "b"),
        ];
        let mut idx = 1;
        for (r, row) in rows.iter().enumerate() {
            let y = 1600 + (r as i32) * 140;
            for (c, ch) in [row.0, row.1, row.2, row.3, row.4].iter().enumerate() {
                let mut el = ui_el(idx, "button", 40 + (c as i32) * 200, y, 160, 110, true);
                el.label = (*ch).into();
                keys.push(el);
                idx += 1;
            }
        }
        let det_keys = detect_soft_keyboard(None, &keys, None, 1080, 2400);
        assert!(det_keys.visible);
        assert_eq!(det_keys.source, "ax_keyboard_keys");
        assert_eq!(det_keys.key_count, 15);
        assert_eq!(det_keys.safe_bottom_y, 1600);

        // 3. Visual periodic key-row band fallback.
        let mut img = RgbImage::from_pixel(360, 640, Rgb([250, 250, 250]));
        for row in 0..4u32 {
            let ry0 = 400 + row * 52;
            for y in ry0..(ry0 + 44) {
                for x in 10..350 {
                    let is_key = ((x - 10) % 34) < 28;
                    let c = if is_key {
                        Rgb([245, 245, 248])
                    } else {
                        Rgb([205, 207, 212])
                    };
                    img.put_pixel(x, y, c);
                }
            }
        }
        let det_vis = detect_soft_keyboard(Some(&img), &[], None, 360, 640);
        assert!(det_vis.visible);
        assert_eq!(det_vis.source, "visual_bottom_band");
        assert!(det_vis.safe_bottom_y < 460);

        // 4. Clean screen -> not visible.
        let blank = RgbImage::from_pixel(360, 640, Rgb([250, 250, 250]));
        let det_none = detect_soft_keyboard(Some(&blank), &[], None, 360, 640);
        assert!(!det_none.visible);
        assert_eq!(det_none.safe_bottom_y, 640);
    }

    #[test]
    fn detect_spinner_motion_identifies_spinner_shimmer_and_ignores_scroll() {
        let prev = RgbImage::from_pixel(320, 640, Rgb([245, 245, 245]));
        let mut curr = prev.clone();
        // Draw localized rotating spinner arc inside (144..176, 304..336).
        for y in 306..334u32 {
            for x in 146..174u32 {
                curr.put_pixel(x, y, Rgb([50, 90, 250]));
            }
        }
        let rep = detect_spinner_motion(&prev, &curr);
        assert!(rep.loading_detected);
        assert_eq!(rep.regions.len(), 1);
        assert_eq!(rep.regions[0].kind, "spinner");

        // Full-screen change (>35%) is NOT a spinner.
        let scrolled = RgbImage::from_pixel(320, 640, Rgb([30, 30, 35]));
        let scroll_rep = detect_spinner_motion(&prev, &scrolled);
        assert!(!scroll_rep.loading_detected);
        assert!(scroll_rep.global_diff_ratio > 0.9);
    }

    #[test]
    fn detect_widget_states_enriches_checkbox_radio_slider_disabled_and_badge() {
        let mut img = RgbImage::from_pixel(400, 400, Rgb([250, 250, 250]));

        // 1. Checked blue checkbox at (20..52, 20..52)
        for y in 24..48u32 {
            for x in 24..48u32 {
                img.put_pixel(x, y, Rgb([30, 110, 245]));
            }
        }
        // 2. Unchecked hollow checkbox at (80..112, 20..52) (stays white inside)

        // 3. Selected radio at (20..52, 80..112): dark blue inner dot (r<=6), white ring
        for y in 80..112u32 {
            for x in 20..52u32 {
                let d2 = (x as i32 - 36).pow(2) + (y as i32 - 96).pow(2);
                if d2 <= 25 {
                    img.put_pixel(x, y, Rgb([30, 110, 245]));
                }
            }
        }

        // 4. Slider at (20..220, 140..172) filled to ~50% (active blue up to x=120)
        for y in 154..159u32 {
            for x in 24..120u32 {
                img.put_pixel(x, y, Rgb([30, 120, 245]));
            }
            for x in 120..216u32 {
                img.put_pixel(x, y, Rgb([200, 200, 200]));
            }
        }

        // 5. Disabled greyed-out button at (20..180, 200..250): very low contrast gray-on-gray
        for y in 200..250u32 {
            for x in 20..180u32 {
                let col = if (218..232).contains(&y) && (50..140).contains(&x) {
                    Rgb([195, 195, 195])
                } else {
                    Rgb([220, 220, 220])
                };
                img.put_pixel(x, y, col);
            }
        }

        // 6. Icon with red unread badge in top-right quadrant at (260..320, 20..80)
        for y in 24..36u32 {
            for x in 302..314u32 {
                img.put_pixel(x, y, Rgb([235, 45, 45]));
            }
        }

        let mut elems = vec![
            ui_el(1, "checkbox", 20, 20, 32, 32, true),
            ui_el(2, "checkbox", 80, 20, 32, 32, true),
            ui_el(3, "radio", 20, 80, 32, 32, true),
            ui_el(4, "slider", 20, 140, 200, 32, true),
            ui_el(5, "button", 20, 200, 160, 50, true),
            ui_el(6, "icon", 260, 20, 60, 60, true),
        ];

        let states = detect_widget_states(&img, &mut elems);
        let by_ref = |r: &str| states.iter().find(|s| s.element_ref == r).unwrap();

        assert_eq!(by_ref("@e1").checked, Some(true));
        assert!(elems[0].checked);
        assert_eq!(by_ref("@e2").checked, Some(false));
        assert!(!elems[1].checked);
        assert_eq!(by_ref("@e3").checked, Some(true));
        assert!(elems[2].checked);
        let pct = by_ref("@e4").slider_percent.unwrap();
        assert!((44..=56).contains(&pct), "expected ~50%, got {pct}");
        assert!(by_ref("@e5").disabled_visual);
        assert!(!elems[4].enabled);
        assert!(by_ref("@e6").has_unread_badge);
        assert!(by_ref("@e6").badge_bounds.is_some());
        // Unread badge must NOT shift parent tap center!
        assert_eq!(elems[5].center, (290, 50));
    }
}
