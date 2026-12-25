//! Pure-Rust `#3A5CFF` Electric Cobalt Set-of-Mark (`0001..00NN`) renderer,
//! translucent pixel coordinate grid overlay, region crop, and MCP inline JPEG/PNG encoder.

use std::io::Cursor;
use std::sync::OnceLock;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat, RgbImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::ocr::{BBox, UiElement};

/// Editorial Electric Cobalt Set-of-Mark palette (`#3A5CFF`).
pub const SOM_COBALT: Rgba<u8> = Rgba([58, 92, 255, 255]);
pub const SOM_COBALT_LINE: Rgba<u8> = Rgba([58, 92, 255, 238]);
/// Emerald green badge palette for ON switches (`#108A48`).
pub const SOM_SWITCH_ON: Rgba<u8> = Rgba([16, 138, 72, 255]);
/// Slate badge palette for OFF switches (`#475569`).
pub const SOM_SWITCH_OFF: Rgba<u8> = Rgba([71, 85, 105, 255]);
pub const SOM_WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);

pub const DEFAULT_INLINE_IMAGE_FORMAT: &str = "jpeg";
pub const DEFAULT_INLINE_IMAGE_MAX_DIM: u32 = 1024;
/// Hard ceiling for MCP inline images (`<= 1920px` long edge, preventing bloated token payloads).
pub const MAX_INLINE_IMAGE_MAX_DIM: u32 = 1920;
pub const DEFAULT_INLINE_IMAGE_QUALITY: u8 = 82;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionCrop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineImageBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub data: String,
    #[serde(rename = "mimeType")]
    pub mime_type: String,
}

fn alpha_blend(img: &mut RgbaImage, x: i32, y: i32, color: Rgba<u8>) {
    if x < 0 || y < 0 {
        return;
    }
    let (ux, uy) = (x as u32, y as u32);
    if ux >= img.width() || uy >= img.height() {
        return;
    }
    let a = f32::from(color[3]) / 255.0;
    if a <= 0.0 {
        return;
    }
    let dst = img.get_pixel_mut(ux, uy);
    if a >= 0.999 {
        *dst = Rgba([color[0], color[1], color[2], 255]);
        return;
    }
    let inv = 1.0 - a;
    dst[0] = (f32::from(color[0]) * a + f32::from(dst[0]) * inv).round() as u8;
    dst[1] = (f32::from(color[1]) * a + f32::from(dst[1]) * inv).round() as u8;
    dst[2] = (f32::from(color[2]) * a + f32::from(dst[2]) * inv).round() as u8;
    dst[3] = 255;
}

fn fill_rect(img: &mut RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgba<u8>) {
    let min_x = x0.max(0);
    let min_y = y0.max(0);
    let max_x = x1.min(img.width() as i32 - 1);
    let max_y = y1.min(img.height() as i32 - 1);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            alpha_blend(img, x, y, color);
        }
    }
}

fn stroke_rect(
    img: &mut RgbaImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    width: i32,
    color: Rgba<u8>,
) {
    let w = width.max(1);
    fill_rect(img, x0, y0, x1, y0 + w - 1, color);
    fill_rect(img, x0, y1 - w + 1, x1, y1, color);
    fill_rect(img, x0, y0, x0 + w - 1, y1, color);
    fill_rect(img, x1 - w + 1, y0, x1, y1, color);
}

fn load_ttc_face_covering(bytes: Vec<u8>, sample: Option<char>) -> Option<FontVec> {
    if let Ok(font) = FontVec::try_from_vec(bytes.clone()) {
        if sample.is_none_or(|c| font.glyph_id(c).0 != 0) {
            return Some(font);
        }
    }
    for index in 0..8u32 {
        if let Ok(font) = FontVec::try_from_vec_and_index(bytes.clone(), index) {
            if sample.is_none_or(|c| font.glyph_id(c).0 != 0) {
                return Some(font);
            }
        }
    }
    None
}

fn load_system_font(paths: &[&str], sample: Option<char>) -> Option<FontVec> {
    for path in paths {
        if let Ok(bytes) = std::fs::read(path) {
            if let Some(font) = load_ttc_face_covering(bytes, sample) {
                return Some(font);
            }
        }
    }
    None
}

/// Process-wide cached `(mono, cjk)` SoM outline fonts loaded once via [`OnceLock`]
/// (zero per-frame disk I/O).
pub fn load_som_fonts() -> &'static (Option<FontVec>, Option<FontVec>) {
    static SOM_FONTS: OnceLock<(Option<FontVec>, Option<FontVec>)> = OnceLock::new();
    SOM_FONTS.get_or_init(|| {
        let mono = load_system_font(
            &[
                "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Medium.ttf",
                "/usr/share/fonts/TTF/JetBrainsMono-Medium.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/System/Library/Fonts/SFNSMono.ttf",
                "/System/Library/Fonts/Monaco.ttf",
                "C:/Windows/Fonts/consola.ttf",
            ],
            Some('0'),
        );
        let cjk = load_system_font(
            &[
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
                "C:/Windows/Fonts/malgun.ttf",
            ],
            Some('가'),
        );
        (mono, cjk)
    })
}

pub(crate) fn pick_font_for_char<'a>(
    ch: char,
    mono: Option<&'a FontVec>,
    cjk: Option<&'a FontVec>,
) -> Option<&'a FontVec> {
    let (primary, secondary) = if ch.is_ascii() {
        (mono, cjk)
    } else {
        (cjk, mono)
    };
    if let Some(f) = primary {
        if f.glyph_id(ch).0 != 0 {
            return Some(f);
        }
    }
    if let Some(f) = secondary {
        if f.glyph_id(ch).0 != 0 {
            return Some(f);
        }
    }
    None
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        _ => [0x00; 7],
    }
}

fn draw_text_with_fonts(
    img: &mut RgbaImage,
    fonts: &(Option<FontVec>, Option<FontVec>),
    text: &str,
    x: i32,
    y: i32,
    px: f32,
    color: Rgba<u8>,
) {
    let (mono, cjk) = (fonts.0.as_ref(), fonts.1.as_ref());
    if mono.is_some() || cjk.is_some() {
        let scale = PxScale::from(px);
        let fallback_step = (px / 7.0).round().max(1.0) as i32;
        let mut cursor_x = x as f32;
        for ch in text.chars() {
            if let Some(f) = pick_font_for_char(ch, mono, cjk) {
                let scaled = f.as_scaled(scale);
                let ascent = scaled.ascent();
                let gid = f.glyph_id(ch);
                let glyph = gid
                    .with_scale_and_position(scale, ab_glyph::point(cursor_x, y as f32 + ascent));
                if let Some(outlined) = f.outline_glyph(glyph) {
                    let bb = outlined.px_bounds();
                    outlined.draw(|gx, gy, cov| {
                        let alpha = (cov * f32::from(color[3])).round().clamp(0.0, 255.0) as u8;
                        if alpha > 0 {
                            alpha_blend(
                                img,
                                bb.min.x as i32 + gx as i32,
                                bb.min.y as i32 + gy as i32,
                                Rgba([color[0], color[1], color[2], alpha]),
                            );
                        }
                    });
                }
                cursor_x += scaled.h_advance(gid);
            } else {
                let rows = glyph_5x7(ch);
                let cx = cursor_x.round() as i32;
                for (ry, bits) in rows.iter().enumerate() {
                    for rx in 0..5 {
                        if (bits >> (4 - rx)) & 1 == 1 {
                            fill_rect(
                                img,
                                cx + rx * fallback_step,
                                y + ry as i32 * fallback_step,
                                cx + (rx + 1) * fallback_step - 1,
                                y + (ry as i32 + 1) * fallback_step - 1,
                                color,
                            );
                        }
                    }
                }
                cursor_x += (6 * fallback_step) as f32;
            }
        }
        return;
    }

    let step = (px / 7.0).round().max(1.0) as i32;
    let mut cx = x;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    fill_rect(
                        img,
                        cx + rx * step,
                        y + ry as i32 * step,
                        cx + (rx + 1) * step - 1,
                        y + (ry as i32 + 1) * step - 1,
                        color,
                    );
                }
            }
        }
        cx += 6 * step;
    }
}

/// Classify a Material/Android toggle switch pill inside `bounds` as ON (`Some(true)`),
/// OFF (`Some(false)`), or indeterminate (`None`) from RGB pixels alone:
/// 1. Accent chroma ratio inside the inner pill core (green/blue/teal/orange ON track >= 18%,
///    achromatic gray OFF track <= 6%).
/// 2. Bright thumb horizontal balance (right side brighter when ON, left side brighter when OFF).
pub fn classify_switch_state_rgb(
    rgb: &RgbImage,
    bounds: BBox,
    explicit_switch_role: bool,
) -> Option<bool> {
    let (img_w, img_h) = (rgb.width() as i32, rgb.height() as i32);
    if bounds.width < 24 || bounds.height < 14 || img_w <= 0 || img_h <= 0 {
        return None;
    }
    let x0 = (bounds.x + (bounds.width * 8) / 100).clamp(0, img_w - 1);
    let x1 = (bounds.x + (bounds.width * 92) / 100).clamp(x0 + 1, img_w);
    let y0 = (bounds.y + (bounds.height * 16) / 100).clamp(0, img_h - 1);
    let y1 = (bounds.y + (bounds.height * 84) / 100).clamp(y0 + 1, img_h);
    let inner_w = x1 - x0;
    let inner_h = y1 - y0;
    if inner_w < 12 || inner_h < 6 {
        return None;
    }

    let left_end = x0 + (inner_w * 42) / 100;
    let right_start = x0 + (inner_w * 58) / 100;
    let step = if inner_w > 120 { 2 } else { 1 };

    let mut total = 0u32;
    let mut accent = 0u32;
    let mut left_cnt = 0u32;
    let mut right_cnt = 0u32;
    let mut left_bright = 0u32;
    let mut right_bright = 0u32;
    let mut left_luma_sum = 0.0f64;
    let mut right_luma_sum = 0.0f64;

    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let p = rgb.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0], p[1], p[2]);
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let chroma = max_c - min_c;
            let luma = 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b);

            total += 1;
            if chroma >= 40 && max_c >= 85 {
                accent += 1;
            }
            let is_white_thumb = luma >= 180.0 && chroma <= 36;
            if x < left_end {
                left_cnt += 1;
                left_luma_sum += luma;
                if is_white_thumb {
                    left_bright += 1;
                }
            } else if x >= right_start {
                right_cnt += 1;
                right_luma_sum += luma;
                if is_white_thumb {
                    right_bright += 1;
                }
            }
            x += step;
        }
        y += step;
    }

    if total < 20 || left_cnt == 0 || right_cnt == 0 {
        return None;
    }
    let accent_ratio = f64::from(accent) / f64::from(total);
    let left_bright_ratio = f64::from(left_bright) / f64::from(left_cnt);
    let right_bright_ratio = f64::from(right_bright) / f64::from(right_cnt);
    let left_luma = left_luma_sum / f64::from(left_cnt);
    let right_luma = right_luma_sum / f64::from(right_cnt);

    // Chromatic ON track (emerald/blue/teal/orange).
    if accent_ratio >= 0.18
        && !(left_bright_ratio > right_bright_ratio + 0.25 && accent_ratio < 0.30)
    {
        if explicit_switch_role || (right_bright_ratio >= 0.12 && right_luma > left_luma + 14.0) {
            return Some(true);
        }
    }

    // Achromatic OFF track (gray track with bright thumb on the left).
    if accent_ratio <= 0.06
        && (left_bright_ratio > right_bright_ratio + 0.08
            || (left_bright_ratio >= 0.10 && left_luma > right_luma + 10.0)
            || left_luma > right_luma + 14.0)
    {
        return Some(false);
    }

    // High-contrast monochrome ON switch (explicit switch role, bright thumb on the right).
    if explicit_switch_role
        && accent_ratio <= 0.06
        && right_bright_ratio > left_bright_ratio + 0.12
        && right_luma > left_luma + 14.0
    {
        return Some(true);
    }

    None
}

fn is_switch_role(role: &str) -> bool {
    role.eq_ignore_ascii_case("switch") || role.eq_ignore_ascii_case("toggle")
}

/// Strip a trailing visual switch-state suffix (`[ON]`, `[OFF]`, `(ON)`, `(OFF)`) from a label
/// so selectors like `label="Wi-Fi"` match `"Wi-Fi [ON]"` or `"Wi-Fi (OFF)"`.
pub fn strip_switch_state_suffix(label: &str) -> &str {
    let trimmed = label.trim();
    for suffix in [
        "[ON]", "[OFF]", "(ON)", "(OFF)", "[on]", "[off]", "(on)", "(off)",
    ] {
        if let Some(prefix) = trimmed.strip_suffix(suffix) {
            return prefix.trim_end();
        }
    }
    // Case-insensitive fallback for mixed casing like `[On]` / `(Off)` (UTF-8 safe: compare ASCII bytes first)
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 4 {
        let tail4 = &bytes[bytes.len() - 4..];
        if tail4.eq_ignore_ascii_case(b"[on]") || tail4.eq_ignore_ascii_case(b"(on)") {
            return trimmed[..trimmed.len() - 4].trim_end();
        }
    }
    if bytes.len() >= 5 {
        let tail5 = &bytes[bytes.len() - 5..];
        if tail5.eq_ignore_ascii_case(b"[off]") || tail5.eq_ignore_ascii_case(b"(off)") {
            return trimmed[..trimmed.len() - 5].trim_end();
        }
    }
    trimmed
}

fn is_generic_switch_placeholder(label: &str) -> bool {
    let s = strip_switch_state_suffix(label).trim().to_ascii_lowercase();
    s.is_empty()
        || s == "switch"
        || s == "toggle"
        || s == "icon"
        || s.starts_with("switch_")
        || s.starts_with("icon_")
        || s.starts_with("toggle_")
}

/// Inspect vision-detected switch candidates in `elements` against `rgb` pixels, updating
/// `checked`, pairing unlabeled/generic switch pills with their same-row left text label
/// (producing `"<label> [ON]"` / `"<label> [OFF]"` while keeping the switch pill's exact tap
/// bounds & center), and appending `[ON]`/`[OFF]` so both JSON observations and SoM badges
/// expose switch state even when the Android Accessibility tree is absent.
pub fn annotate_switch_states(rgb: &RgbImage, elements: &mut [UiElement]) {
    let img_w = rgb.width() as i32;

    // Collect candidate same-row text labels before mutating elements.
    let text_candidates: Vec<(usize, BBox, String)> = elements
        .iter()
        .enumerate()
        .filter(|(_, el)| {
            !is_switch_role(&el.role)
                && !is_generic_switch_placeholder(&el.label)
                && el.bounds.width > 0
                && el.bounds.height > 0
        })
        .map(|(i, el)| {
            (
                i,
                el.bounds,
                strip_switch_state_suffix(&el.label).to_string(),
            )
        })
        .collect();

    for (idx, el) in elements.iter_mut().enumerate() {
        let explicit = is_switch_role(&el.role);
        let is_vision = matches!(el.source.as_str(), "onnx" | "vision" | "heuristic");
        if !is_vision && !explicit {
            continue;
        }
        // Preserve authoritative AX checked state for non-vision elements unless explicitly vision.
        if !is_vision {
            continue;
        }
        let b = el.bounds;
        if b.width < 24 || b.height < 14 {
            continue;
        }
        let aspect = f64::from(b.width) / f64::from(b.height.max(1));
        let pill_shaped = (1.35..=2.55).contains(&aspect)
            && (36..=220).contains(&b.width)
            && (20..=120).contains(&b.height)
            && b.x > img_w / 2;
        if !explicit && !pill_shaped {
            continue;
        }
        if let Some(is_on) = classify_switch_state_rgb(rgb, b, explicit) {
            el.checked = is_on;
            el.role = "switch".into();
            let suffix = if is_on { "[ON]" } else { "[OFF]" };

            // Pair generic/unlabeled switch pills with the closest same-row text label on the left,
            // preserving the switch pill's own exact `bounds` and `center` for tapping.
            if is_generic_switch_placeholder(&el.label) {
                let sw_cy = b.center().1;
                let max_dy = b.height.max(40);
                let paired = text_candidates
                    .iter()
                    .filter(|(ti, tb, _)| {
                        *ti != idx
                            && tb.x < b.x
                            && tb.x2() <= b.x + 24
                            && (tb.center().1 - sw_cy).abs() <= max_dy.max(tb.height)
                    })
                    .min_by_key(|(_, tb, _)| {
                        let dy = (tb.center().1 - sw_cy).abs();
                        let dx = (b.x - tb.x2()).max(0);
                        (dy, dx)
                    })
                    .map(|(_, _, lbl)| lbl.clone());
                if let Some(row_label) = paired {
                    el.label = format!("{row_label} {suffix}");
                    continue;
                }
            }

            if !el.label.contains("[ON]") && !el.label.contains("[OFF]") {
                if el.label.trim().is_empty() {
                    el.label = format!("switch {suffix}");
                } else {
                    el.label = format!("{} {suffix}", el.label.trim());
                }
            }
        }
    }
}

fn switch_badge_state(el: &UiElement) -> Option<bool> {
    if is_switch_role(&el.role) {
        return Some(el.checked);
    }
    let trimmed = el.label.trim();
    if trimmed.ends_with("[ON]") || trimmed.ends_with("(ON)") {
        return Some(true);
    }
    if trimmed.ends_with("[OFF]") || trimmed.ends_with("(OFF)") {
        return Some(false);
    }
    None
}

fn rects_overlap(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> bool {
    a.0 <= b.2 && a.2 >= b.0 && a.1 <= b.3 && a.3 >= b.1
}

fn rect_overlap_area(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> i64 {
    let ix0 = a.0.max(b.0);
    let iy0 = a.1.max(b.1);
    let ix1 = a.2.min(b.2);
    let iy1 = a.3.min(b.3);
    if ix1 >= ix0 && iy1 >= iy0 {
        i64::from(ix1 - ix0 + 1) * i64::from(iy1 - iy0 + 1)
    } else {
        0
    }
}

/// Default sibling-box occlusion fraction threshold (`20%`, matching `agent-iphone-vision` parity).
pub const SOM_COVERS_OTHER_THRESHOLD: f64 = 0.20;

/// Adaptive SoM v2 badge numbering style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomBadgeStyle {
    /// Legacy 4-digit zero-padded tags (`0001..00NN`) — default for backward compatibility.
    #[default]
    ZeroPadded4,
    /// Adaptive SoM v2 compact `1..N` numeric tags (cuts badge area by 55–75%).
    Compact,
}

/// Adaptive SoM v2 element filtering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomFilterMode {
    /// Render badges for all on-screen elements (default for backward compatibility).
    #[default]
    All,
    /// Render badges only for interactive controls/icons, omitting static text/containers
    /// (preserves original `@eN` numbering without renumbering).
    InteractiveOnly,
}

/// Placement & occlusion metadata for a single rendered Set-of-Mark badge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SomBadgePlacement {
    pub element_ref: String,
    pub index: usize,
    pub tag: String,
    pub badge_rect: BBox,
    /// `true` when the final placed badge overlaps at least one sibling element's bounding box
    /// by `>= SOM_COVERS_OTHER_THRESHOLD` (20% of the badge area).
    pub covers_other: bool,
    /// Refs of sibling elements occluded by this badge (`>= 20%` badge area overlap).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub occluded_refs: Vec<String>,
    /// Maximum overlap fraction of this badge against any sibling element box (`0.0..=1.0`).
    pub overlap_ratio: f64,
}

/// Check whether candidate badge rect `cand` occludes any sibling box in `boxes` (excluding
/// `own_idx`) by at least `threshold` fraction of the badge area.
///
/// Returns `(covers_other, occluded_indices, max_overlap_ratio)`.
pub fn badge_covers_other(
    cand: (i32, i32, i32, i32),
    own_idx: usize,
    boxes: &[BBox],
    threshold: f64,
) -> (bool, Vec<usize>, f64) {
    let cand_area =
        (i64::from((cand.2 - cand.0 + 1).max(1)) * i64::from((cand.3 - cand.1 + 1).max(1))) as f64;
    let mut occluded = Vec::new();
    let mut max_ratio = 0.0f64;
    for (idx, b) in boxes.iter().enumerate() {
        if idx == own_idx || b.width <= 0 || b.height <= 0 {
            continue;
        }
        let inter = rect_overlap_area(cand, (b.x, b.y, b.x2(), b.y2())) as f64;
        if inter > 0.0 {
            let ratio = (inter / cand_area).min(1.0);
            if ratio > max_ratio {
                max_ratio = ratio;
            }
            if ratio >= threshold {
                occluded.push(idx);
            }
        }
    }
    (!occluded.is_empty(), occluded, max_ratio)
}

/// Paint order for SoM boxes: indices sorted by `bounds.area()` descending (stable for ties) so
/// large containers are drawn first and small controls stay visible on top.
pub fn som_paint_order(boxes: &[BBox]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(boxes[i].area()));
    order
}

/// Badge anchor candidates in preference order: above top-left, inside top-left, inside
/// top-right, inside bottom-left, inside bottom-right.
pub fn badge_candidates(b: &BBox, badge_w: i32, badge_h: i32) -> [(i32, i32); 5] {
    [
        (b.x, (b.y - badge_h).max(0)),
        (b.x, b.y),
        ((b.x2() - badge_w).max(0), b.y),
        (b.x, (b.y2() - badge_h).max(0)),
        ((b.x2() - badge_w).max(0), (b.y2() - badge_h).max(0)),
    ]
}

/// Options for [`draw_som_markup_with_options`].
///
/// * `logical_size` — `(width, height)` of the coordinate space the element bounds are expressed
///   in (e.g. logical/dp-scaled AX bounds). When set, bounds and stroke width are rescaled to the
///   screenshot's physical pixel size. `None` means bounds are already physical pixels.
/// * `base_stroke` — box stroke width in *logical* pixels (default `2`); scaled by the average
///   logical-to-physical factor (never below `1`).
/// * `cull_offscreen` — drop elements whose (scaled) box lies entirely outside the viewport
///   (default `true`).
/// * `badge_style` — [`SomBadgeStyle::ZeroPadded4`] (`0001`, default) or
///   [`SomBadgeStyle::Compact`] (`1..N`).
/// * `filter_mode` — [`SomFilterMode::All`] (default) or [`SomFilterMode::InteractiveOnly`].
/// * `avoid_box_occlusion` — avoid placing badges over sibling boxes (`covers_other >= 20%`,
///   default `true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SomOptions {
    pub logical_size: Option<(u32, u32)>,
    pub base_stroke: i32,
    pub cull_offscreen: bool,
    pub badge_style: SomBadgeStyle,
    pub filter_mode: SomFilterMode,
    pub avoid_box_occlusion: bool,
}

impl Default for SomOptions {
    fn default() -> Self {
        Self {
            logical_size: None,
            base_stroke: 2,
            cull_offscreen: true,
            badge_style: SomBadgeStyle::ZeroPadded4,
            filter_mode: SomFilterMode::All,
            avoid_box_occlusion: true,
        }
    }
}

impl SomOptions {
    /// Adaptive SoM v2 preset: compact `1..N` badges, `InteractiveOnly` filtering, and
    /// `covers_other` sibling-box occlusion avoidance.
    pub fn adaptive_v2() -> Self {
        Self {
            badge_style: SomBadgeStyle::Compact,
            filter_mode: SomFilterMode::InteractiveOnly,
            avoid_box_occlusion: true,
            ..Self::default()
        }
    }
}

/// Rescale a logical-space bbox to physical pixels with per-axis factors `sx`/`sy`.
///
/// Edges are rounded independently (so adjacent boxes stay adjacent) and the result keeps a
/// minimum extent of `1px` when the source was non-empty.
pub fn scale_bbox(b: BBox, sx: f64, sy: f64) -> BBox {
    let x0 = (f64::from(b.x) * sx).round() as i32;
    let y0 = (f64::from(b.y) * sy).round() as i32;
    let x1 = (f64::from(b.x2()) * sx).round() as i32;
    let y1 = (f64::from(b.y2()) * sy).round() as i32;
    let mut w = x1 - x0;
    let mut h = y1 - y0;
    if b.width > 0 {
        w = w.max(1);
    }
    if b.height > 0 {
        h = h.max(1);
    }
    BBox::new(x0, y0, w, h)
}

/// `true` when `b` lies entirely outside a `width x height` viewport.
pub fn is_offscreen(b: &BBox, width: u32, height: u32) -> bool {
    b.x2() <= 0 || b.y2() <= 0 || b.x >= width as i32 || b.y >= height as i32
}

/// Overlay `#3A5CFF` Electric Cobalt Set-of-Mark badges (`0001..00NN`) aligned 1:1 with `@e1..@eN`.
///
/// Off-screen boxes are culled (badge numbers are *not* renumbered) and boxes are painted in
/// descending area order so small boxes are never hidden under large containers. See
/// [`draw_som_markup_with_options`] for logical-to-physical rescaling.
pub fn draw_som_markup(png_bytes: &[u8], elements: &[UiElement]) -> VisionResult<Vec<u8>> {
    draw_som_markup_with_options(png_bytes, elements, SomOptions::default())
}

/// Paint Set-of-Mark boxes and badges directly onto an in-memory [`RgbaImage`] (zero PNG decode/encode).
///
/// Switches/toggles render emerald (`#108A48`) `ON` or slate (`#475569`) `OFF` badges with
/// left/right gutter preference so the toggle thumb remains unobstructed.
pub fn draw_som_markup_on_image(img: &mut RgbaImage, elements: &[UiElement], options: SomOptions) {
    let _ = draw_som_markup_on_image_with_report(img, elements, options);
}

/// Paint Set-of-Mark boxes and badges onto `img` and return per-badge [`SomBadgePlacement`]
/// metadata including `covers_other` occlusion status and occluded sibling refs.
pub fn draw_som_markup_on_image_with_report(
    img: &mut RgbaImage,
    elements: &[UiElement],
    options: SomOptions,
) -> Vec<SomBadgePlacement> {
    let (iw, ih) = (img.width(), img.height());
    let fonts = load_som_fonts();
    let badge_font_px = ((iw as f32 / 1080.0) * 18.0).clamp(13.0, 24.0);
    let legacy_badge_w = (badge_font_px * 3.1).round() as i32;
    let badge_h = (badge_font_px * 1.45).round() as i32;

    let (sx, sy) = match options.logical_size {
        Some((lw, lh)) if lw > 0 && lh > 0 => {
            (f64::from(iw) / f64::from(lw), f64::from(ih) / f64::from(lh))
        }
        _ => (1.0, 1.0),
    };
    let stroke = ((f64::from(options.base_stroke.max(1)) * (sx + sy) / 2.0).round() as i32).max(1);

    // (element_ref, badge number, physical bounds, optional switch state); filtered & culled,
    // preserving original `@eN` numbering, then painted largest-first.
    let raw_items: Vec<(String, usize, BBox, Option<bool>)> = elements
        .iter()
        .enumerate()
        .filter(|(_, el)| match options.filter_mode {
            SomFilterMode::All => true,
            SomFilterMode::InteractiveOnly => crate::widgets::is_interactive_element(el),
        })
        .map(|(idx, el)| {
            let num = el
                .element_ref
                .strip_prefix("@e")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(idx + 1);
            let b = if (sx - 1.0).abs() < f64::EPSILON && (sy - 1.0).abs() < f64::EPSILON {
                el.bounds
            } else {
                scale_bbox(el.bounds, sx, sy)
            };
            let eref = if el.element_ref.is_empty() {
                format!("@e{num}")
            } else {
                el.element_ref.clone()
            };
            (eref, num, b, switch_badge_state(el))
        })
        .filter(|(_, _, b, _)| !options.cull_offscreen || !is_offscreen(b, iw, ih))
        .collect();
    let order = som_paint_order(&raw_items.iter().map(|(_, _, b, _)| *b).collect::<Vec<_>>());
    let items: Vec<(String, usize, BBox, Option<bool>)> =
        order.into_iter().map(|i| raw_items[i].clone()).collect();
    let all_boxes: Vec<BBox> = items.iter().map(|(_, _, b, _)| *b).collect();

    let mut placed: Vec<(i32, i32, i32, i32)> = Vec::with_capacity(items.len());
    let mut report: Vec<SomBadgePlacement> = Vec::with_capacity(items.len());

    for (own_idx, (eref, num, b, sw_state)) in items.iter().enumerate() {
        let num_str = match options.badge_style {
            SomBadgeStyle::ZeroPadded4 => format!("{num:04}"),
            SomBadgeStyle::Compact => format!("{num}"),
        };
        let (tag, cur_w, badge_bg, stroke_color) = match sw_state {
            Some(true) => {
                let tag = format!("{num_str} ON");
                let w = (badge_font_px * (tag.len() as f32 * 0.68 + 0.6)).round() as i32;
                let min_w = if options.badge_style == SomBadgeStyle::Compact {
                    (badge_font_px * 1.4).round() as i32
                } else {
                    legacy_badge_w
                };
                (tag, w.max(min_w), SOM_SWITCH_ON, SOM_SWITCH_ON)
            }
            Some(false) => {
                let tag = format!("{num_str} OFF");
                let w = (badge_font_px * (tag.len() as f32 * 0.68 + 0.6)).round() as i32;
                let min_w = if options.badge_style == SomBadgeStyle::Compact {
                    (badge_font_px * 1.4).round() as i32
                } else {
                    legacy_badge_w
                };
                (tag, w.max(min_w), SOM_SWITCH_OFF, SOM_SWITCH_OFF)
            }
            None => {
                let w = match options.badge_style {
                    SomBadgeStyle::ZeroPadded4 => legacy_badge_w,
                    SomBadgeStyle::Compact => {
                        (badge_font_px * (num_str.len() as f32 * 0.66 + 0.55)).round() as i32
                    }
                };
                (num_str, w.max(16), SOM_COBALT, SOM_COBALT_LINE)
            }
        };
        stroke_rect(img, b.x, b.y, b.x2(), b.y2(), stroke, stroke_color);

        let mut cand_anchors: Vec<(i32, i32)> = Vec::with_capacity(7);
        if sw_state.is_some() {
            let cy_mid = ((b.y + b.y2()) - badge_h) / 2;
            // Prefer left gutter -> right gutter so toggle pill stays visually unobstructed.
            if b.x >= cur_w + 4 {
                cand_anchors.push((b.x - cur_w - 3, cy_mid));
            }
            if b.x2() + cur_w + 4 < iw as i32 {
                cand_anchors.push((b.x2() + 3, cy_mid));
            }
        }
        cand_anchors.extend_from_slice(&badge_candidates(b, cur_w, badge_h));

        let mut chosen: Option<(i32, i32, i32, i32)> = None;
        for cand in &cand_anchors {
            let cand_rect = clamp_label_rect(cand.0, cand.1, cur_w, badge_h, iw, ih);
            if placed.iter().any(|p| rects_overlap(*p, cand_rect)) {
                continue;
            }
            if options.avoid_box_occlusion
                && badge_covers_other(cand_rect, own_idx, &all_boxes, SOM_COVERS_OTHER_THRESHOLD).0
            {
                continue;
            }
            chosen = Some(cand_rect);
            break;
        }

        // Fallback: first non-badge-overlapping slot (even if touching a sibling box), or
        // minimum total overlap area on dense grids.
        let rect = chosen.unwrap_or_else(|| {
            let mut best_rect =
                clamp_label_rect(cand_anchors[0].0, cand_anchors[0].1, cur_w, badge_h, iw, ih);
            let mut best_score = i64::MAX;
            for cand in &cand_anchors {
                let cand_rect = clamp_label_rect(cand.0, cand.1, cur_w, badge_h, iw, ih);
                let badge_ov: i64 = placed
                    .iter()
                    .map(|p| rect_overlap_area(*p, cand_rect))
                    .sum();
                let box_ov: i64 = if options.avoid_box_occlusion {
                    all_boxes
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != own_idx)
                        .map(|(_, ob)| rect_overlap_area((ob.x, ob.y, ob.x2(), ob.y2()), cand_rect))
                        .sum()
                } else {
                    0
                };
                // Prioritize avoiding badge-on-badge collisions first, then sibling box occlusion.
                let score = badge_ov.saturating_mul(16).saturating_add(box_ov);
                if score < best_score {
                    best_score = score;
                    best_rect = cand_rect;
                }
            }
            best_rect
        });

        let (covers_other, occluded_indices, overlap_ratio) =
            badge_covers_other(rect, own_idx, &all_boxes, SOM_COVERS_OTHER_THRESHOLD);
        let occluded_refs: Vec<String> = occluded_indices
            .into_iter()
            .map(|i| items[i].0.clone())
            .collect();

        placed.push(rect);
        fill_rect(img, rect.0, rect.1, rect.2, rect.3, badge_bg);
        draw_text_with_fonts(
            img,
            fonts,
            &tag,
            rect.0 + 4,
            rect.1 + 2,
            badge_font_px,
            SOM_WHITE,
        );

        report.push(SomBadgePlacement {
            element_ref: eref.clone(),
            index: *num,
            tag,
            badge_rect: BBox::new(rect.0, rect.1, rect.2 - rect.0 + 1, rect.3 - rect.1 + 1),
            covers_other,
            occluded_refs,
            overlap_ratio: (overlap_ratio * 10_000.0).round() / 10_000.0,
        });
    }

    report
}

/// Set-of-Mark renderer with viewport culling, logical-to-physical rescaling and
/// descending-area paint order. Badge candidates, in preference order: above top-left, inside
/// top-left, inside top-right, inside bottom-left, inside bottom-right (with left/right gutter
/// preference for `[ON/OFF]` switches).
pub fn draw_som_markup_with_options(
    png_bytes: &[u8],
    elements: &[UiElement],
    options: SomOptions,
) -> VisionResult<Vec<u8>> {
    let mut img = image::load_from_memory(png_bytes)?.to_rgba8();
    draw_som_markup_on_image(&mut img, elements, options);
    let mut out = Vec::new();
    DynamicImage::ImageRgba8(img).write_to(&mut Cursor::new(&mut out), ImageFormat::Png)?;
    Ok(out)
}

/// Clamp a label rectangle of `label_w x label_h` anchored at `(x, y)` fully inside a
/// `width x height` image, returning inclusive `(x0, y0, x1, y1)` pixel corners.
pub fn clamp_label_rect(
    x: i32,
    y: i32,
    label_w: i32,
    label_h: i32,
    width: u32,
    height: u32,
) -> (i32, i32, i32, i32) {
    let x0 = x.clamp(0, (width as i32 - label_w).max(0));
    let y0 = y.clamp(0, (height as i32 - label_h).max(0));
    (x0, y0, x0 + label_w - 1, y0 + label_h - 1)
}

/// Paint a translucent pixel coordinate grid (`grid_step` px spacing, minimum `40`) directly
/// onto an in-memory [`RgbaImage`] (zero PNG decode/encode).
pub fn draw_coordinate_grid_on_image(img: &mut RgbaImage, grid_step: u32) {
    let step = grid_step.max(40);
    let fonts = load_som_fonts();
    let line_color = Rgba([0, 212, 255, 110]);
    let accent_color = Rgba([255, 170, 40, 60]);
    let label_bg = Rgba([0, 0, 0, 150]);
    let (w, h) = (img.width(), img.height());
    let font_px = 14.0f32;
    let char_w = 9; // advance + padding per label character (monospace)
    let label_h = 20;

    // Midpoint accent lines first so major lines/labels draw on top. Since `step >= 40`,
    // `half + k * step` never coincides with a major line.
    let half = (step / 2).max(1);
    let mut x = half;
    while x < w {
        fill_rect(img, x as i32, 0, x as i32, h as i32 - 1, accent_color);
        x += step;
    }
    let mut y = half;
    while y < h {
        fill_rect(img, 0, y as i32, w as i32 - 1, y as i32, accent_color);
        y += step;
    }

    let mut x = step;
    while x < w {
        fill_rect(img, x as i32, 0, x as i32, h as i32 - 1, line_color);
        let text = format!("x={x}");
        let label_w = text.len() as i32 * char_w + 6;
        let (x0, y0, x1, y1) = clamp_label_rect(x as i32 + 2, 4, label_w, label_h, w, h);
        fill_rect(img, x0, y0, x1, y1, label_bg);
        draw_text_with_fonts(img, fonts, &text, x0 + 3, y0 + 2, font_px, SOM_WHITE);
        x += step;
    }
    let mut y = step;
    while y < h {
        fill_rect(img, 0, y as i32, w as i32 - 1, y as i32, line_color);
        let text = format!("y={y}");
        let label_w = text.len() as i32 * char_w + 6;
        let (x0, y0, x1, y1) = clamp_label_rect(4, y as i32 + 2, label_w, label_h, w, h);
        fill_rect(img, x0, y0, x1, y1, label_bg);
        draw_text_with_fonts(img, fonts, &text, x0 + 3, y0 + 2, font_px, SOM_WHITE);
        y += step;
    }
}

/// Overlay a translucent pixel coordinate grid (`grid_step` px spacing, minimum `40`).
///
/// Major lines are cyan and labeled `x=<px>` / `y=<px>`; labels are clamped to stay inside the
/// image. Thinner, warmer amber accent lines mark the midpoint between adjacent major lines.
pub fn draw_coordinate_grid(png_bytes: &[u8], grid_step: u32) -> VisionResult<Vec<u8>> {
    let mut img = image::load_from_memory(png_bytes)?.to_rgba8();
    draw_coordinate_grid_on_image(&mut img, grid_step);
    let mut out = Vec::new();
    DynamicImage::ImageRgba8(img).write_to(&mut Cursor::new(&mut out), ImageFormat::Png)?;
    Ok(out)
}

/// Crop `region` and optionally scale longest edge to `max_dim` on an already-decoded [`DynamicImage`].
pub fn transform_dynamic_image(
    mut img: DynamicImage,
    region: Option<RegionCrop>,
    max_dim: Option<u32>,
) -> VisionResult<DynamicImage> {
    if let Some(r) = region {
        let (w, h) = img.dimensions();
        if r.x >= w || r.y >= h || r.width == 0 || r.height == 0 {
            return Err(VisionError::InvalidArgs(format!(
                "Crop region {r:?} out of image bounds {w}x{h}."
            )));
        }
        let cw = r.width.min(w - r.x);
        let ch = r.height.min(h - r.y);
        img = img.crop_imm(r.x, r.y, cw, ch);
    }
    if let Some(limit) = max_dim {
        let (w, h) = img.dimensions();
        let longest = w.max(h);
        if limit > 0 && longest > limit {
            let scale = f64::from(limit) / f64::from(longest);
            let nw = (f64::from(w) * scale).round().max(1.0) as u32;
            let nh = (f64::from(h) * scale).round().max(1.0) as u32;
            img = img.resize_exact(nw, nh, FilterType::Triangle);
        }
    }
    Ok(img)
}

/// Crop `region` and optionally scale longest edge to `max_dim`, returning PNG bytes.
pub fn transform_png(
    png_bytes: &[u8],
    region: Option<RegionCrop>,
    max_dim: Option<u32>,
) -> VisionResult<(Vec<u8>, u32, u32)> {
    let img = transform_dynamic_image(image::load_from_memory(png_bytes)?, region, max_dim)?;
    let (fw, fh) = img.dimensions();
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)?;
    Ok((out, fw, fh))
}

/// Encode PNG bytes into a compact MCP inline image block (default JPEG `max_dim=1024, q=82`).
///
/// Thin wrapper over [`encode_inline_image_sized`] that discards the encoded dimensions.
pub fn encode_inline_image(
    png_bytes: &[u8],
    format: Option<&str>,
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<InlineImageBlock> {
    encode_inline_image_sized(png_bytes, format, max_dim, quality).map(|(block, _, _)| block)
}

/// Decode `png_bytes` **once**, downscale so the longest edge is `<= max_dim`, and encode directly
/// to JPEG (or PNG when `format == "png"`) with no intermediate PNG round-trip.
///
/// Returns `(block, width, height)` where `width`/`height` are the dimensions of the encoded image.
pub fn encode_inline_image_sized(
    png_bytes: &[u8],
    format: Option<&str>,
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<(InlineImageBlock, u32, u32)> {
    let img = image::load_from_memory(png_bytes)?;
    encode_dynamic_inline_image(img, format, max_dim, quality)
}

/// Same as [`encode_inline_image_sized`] returning raw encoded bytes + MIME type so callers that
/// also persist the image or report `size_bytes` avoid a wasted Base64 decode round-trip.
pub fn encode_inline_image_bytes(
    png_bytes: &[u8],
    format: Option<&str>,
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<(Vec<u8>, String, u32, u32)> {
    let img = image::load_from_memory(png_bytes)?;
    encode_dynamic_inline_image_bytes(img, format, max_dim, quality)
}

/// Downscale and encode a tightly packed RGB24 buffer directly to JPEG/PNG bytes (zero PNG decode).
pub fn encode_rgb24_inline_image_bytes(
    rgb: &[u8],
    width: u32,
    height: u32,
    format: Option<&str>,
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<(Vec<u8>, String, u32, u32)> {
    let rgb_img = image::RgbImage::from_raw(width, height, rgb.to_vec()).ok_or_else(|| {
        crate::error::VisionError::InvalidArgs(format!(
            "Invalid RGB24 buffer length {} for {width}x{height}",
            rgb.len()
        ))
    })?;
    encode_dynamic_inline_image_bytes(DynamicImage::ImageRgb8(rgb_img), format, max_dim, quality)
}

/// Same as [`encode_dynamic_inline_image`] returning raw encoded bytes + MIME type.
pub fn encode_dynamic_inline_image_bytes(
    mut img: DynamicImage,
    format: Option<&str>,
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<(Vec<u8>, String, u32, u32)> {
    let fmt = format
        .unwrap_or(DEFAULT_INLINE_IMAGE_FORMAT)
        .trim()
        .to_ascii_lowercase();
    let limit = max_dim
        .unwrap_or(DEFAULT_INLINE_IMAGE_MAX_DIM)
        .min(MAX_INLINE_IMAGE_MAX_DIM);
    let q = quality
        .unwrap_or(DEFAULT_INLINE_IMAGE_QUALITY)
        .clamp(10, 100);

    let (w, h) = img.dimensions();
    let longest = w.max(h);
    if limit > 0 && longest > limit {
        let scale = f64::from(limit) / f64::from(longest);
        let nw = (f64::from(w) * scale).round().max(1.0) as u32;
        let nh = (f64::from(h) * scale).round().max(1.0) as u32;
        img = img.resize_exact(nw, nh, FilterType::Triangle);
    }
    let (fw, fh) = img.dimensions();

    if fmt == "png" {
        let mut out = Vec::new();
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)?;
        return Ok((out, "image/png".into(), fw, fh));
    }

    let rgb = DynamicImage::ImageRgb8(img.to_rgb8());
    let mut jpg = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut jpg, q);
    enc.encode_image(&rgb)?;
    Ok((jpg, "image/jpeg".into(), fw, fh))
}

/// Same as [`encode_inline_image_sized`] for an already-decoded image (zero decode cost).
pub fn encode_dynamic_inline_image(
    img: DynamicImage,
    format: Option<&str>,
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<(InlineImageBlock, u32, u32)> {
    let (bytes, mime_type, fw, fh) =
        encode_dynamic_inline_image_bytes(img, format, max_dim, quality)?;
    Ok((
        InlineImageBlock {
            block_type: "image".into(),
            data: B64.encode(&bytes),
            mime_type,
        },
        fw,
        fh,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_som_badges_grid_and_encodes_inline_jpeg() {
        let img = RgbaImage::from_pixel(400, 800, Rgba([245, 245, 245, 255]));
        let mut raw_png = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut raw_png), ImageFormat::Png)
            .unwrap();

        let elems = vec![UiElement {
            element_ref: "@e1".into(),
            label: "Settings".into(),
            role: "button".into(),
            source: "helper_dex".into(),
            bounds: BBox::new(40, 100, 200, 60),
            center: (140, 130),
            resource_id: None,
            package: None,
            clickable: true,
            enabled: true,
            confidence: None,
            focused: false,
            selected: false,
            checked: false,
        }];
        let som_png = draw_som_markup(&raw_png, &elems).unwrap();
        assert_eq!(&som_png[..8], b"\x89PNG\r\n\x1a\n");
        let grid_png = draw_coordinate_grid(&som_png, 200).unwrap();
        assert_eq!(&grid_png[..8], b"\x89PNG\r\n\x1a\n");

        let block = encode_inline_image(&grid_png, Some("jpeg"), Some(512), Some(80)).unwrap();
        assert_eq!(block.mime_type, "image/jpeg");
        assert!(!block.data.is_empty());
    }

    fn blank_png(w: u32, h: u32) -> Vec<u8> {
        let img = RgbaImage::from_pixel(w, h, Rgba([245, 245, 245, 255]));
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    fn elem(n: usize, x: i32, y: i32, w: i32, h: i32) -> UiElement {
        UiElement {
            element_ref: format!("@e{n}"),
            label: format!("e{n}"),
            role: "button".into(),
            source: "ax".into(),
            bounds: BBox::new(x, y, w, h),
            center: (x + w / 2, y + h / 2),
            clickable: true,
            enabled: true,
            ..UiElement::default()
        }
    }

    fn decode(png: &[u8]) -> RgbaImage {
        image::load_from_memory(png).unwrap().to_rgba8()
    }

    #[test]
    fn som_culls_offscreen_boxes_but_keeps_visible_ones() {
        let raw = blank_png(200, 400);
        let baseline = decode(&draw_som_markup(&raw, &[]).unwrap());
        let off = [
            elem(1, 500, 10, 50, 50),
            elem(2, -80, 10, 50, 50),
            elem(3, 10, 900, 50, 50),
            elem(4, 10, -90, 50, 50),
        ];
        let culled = decode(&draw_som_markup(&raw, &off).unwrap());
        assert_eq!(culled, baseline, "off-screen boxes must draw nothing");

        // Same boxes with culling disabled are clipped but may still paint partial edges only
        // when intersecting; fully outside boxes still paint nothing (fill_rect clips).
        let vis = [elem(5, 20, 100, 100, 60)];
        let drawn = decode(&draw_som_markup(&raw, &vis).unwrap());
        assert_ne!(drawn, baseline);
        // Partially visible box is kept.
        let partial = [elem(6, 150, 350, 120, 120)];
        assert_ne!(decode(&draw_som_markup(&raw, &partial).unwrap()), baseline);

        assert!(is_offscreen(&BBox::new(200, 0, 10, 10), 200, 400));
        assert!(is_offscreen(&BBox::new(-10, 0, 10, 10), 200, 400));
        assert!(!is_offscreen(&BBox::new(-9, 0, 10, 10), 200, 400));
        assert!(!is_offscreen(&BBox::new(199, 399, 10, 10), 200, 400));
    }

    #[test]
    fn som_rescales_logical_bounds_and_stroke_to_physical_pixels() {
        let raw = blank_png(200, 400);
        // Logical space is half-size: box (10,50)-(30,90) => physical (20,100)-(60,180), stroke 4.
        let el = [elem(1, 10, 50, 20, 40)];
        let opts = SomOptions {
            logical_size: Some((100, 200)),
            ..SomOptions::default()
        };
        let img = decode(&draw_som_markup_with_options(&raw, &el, opts).unwrap());
        let bg = Rgba([245, 245, 245, 255]);
        // Right edge stroke (4px wide => x 57..=60) at mid height is painted...
        for x in 57..=60 {
            assert_ne!(*img.get_pixel(x, 140), bg, "stroke x={x}");
        }
        // ...but just inside and outside is not.
        assert_eq!(*img.get_pixel(55, 140), bg);
        assert_eq!(*img.get_pixel(63, 140), bg);
        // Without rescaling the box sits at (10..30) and stroke is 2px.
        let unscaled = decode(&draw_som_markup(&raw, &el).unwrap());
        assert_eq!(*unscaled.get_pixel(58, 140), bg);
        assert_ne!(*unscaled.get_pixel(29, 70), bg);

        let b = scale_bbox(BBox::new(10, 50, 20, 40), 2.0, 2.0);
        assert_eq!(b, BBox::new(20, 100, 40, 80));
        // Tiny box keeps >= 1px extent.
        assert_eq!(scale_bbox(BBox::new(3, 3, 1, 1), 0.2, 0.2).width, 1);
    }

    #[test]
    fn som_logical_culling_uses_physical_viewport() {
        let raw = blank_png(200, 400);
        let baseline = decode(&draw_som_markup(&raw, &[]).unwrap());
        let opts = SomOptions {
            logical_size: Some((100, 200)),
            ..SomOptions::default()
        };
        // Logical x=120 => physical 240 > 200 => culled.
        let el = [elem(1, 120, 10, 20, 20)];
        let out = decode(&draw_som_markup_with_options(&raw, &el, opts).unwrap());
        assert_eq!(out, baseline);
    }

    #[test]
    fn som_paint_order_is_descending_area_and_stable() {
        let boxes = [
            BBox::new(0, 0, 10, 10),   // 100
            BBox::new(0, 0, 100, 100), // 10000
            BBox::new(0, 0, 10, 10),   // 100 (tie, later)
            BBox::new(0, 0, 50, 50),   // 2500
        ];
        assert_eq!(som_paint_order(&boxes), vec![1, 3, 0, 2]);
        assert!(som_paint_order(&[]).is_empty());
    }

    #[test]
    fn badge_candidates_include_bottom_right_fifth_slot() {
        let b = BBox::new(100, 200, 300, 120);
        let c = badge_candidates(&b, 50, 30);
        assert_eq!(c.len(), 5);
        assert_eq!(c[0], (100, 170));
        assert_eq!(c[1], (100, 200));
        assert_eq!(c[2], (350, 200));
        assert_eq!(c[3], (100, 290));
        assert_eq!(c[4], (350, 290));
        // Clamped at the origin for boxes near the top-left corner.
        let c0 = badge_candidates(&BBox::new(0, 0, 20, 10), 50, 30);
        assert_eq!(c0[0], (0, 0));
        assert_eq!(c0[4], (0, 0));
    }

    #[test]
    fn grid_label_rect_is_clamped_inside_image() {
        // Near the right edge the label shifts left to stay inside.
        assert_eq!(
            clamp_label_rect(190, 4, 40, 20, 200, 400),
            (160, 4, 199, 23)
        );
        // Near the bottom edge it shifts up.
        assert_eq!(
            clamp_label_rect(4, 395, 40, 20, 200, 400),
            (4, 380, 43, 399)
        );
        // Negative anchors clamp to 0; oversized labels pin to 0.
        assert_eq!(clamp_label_rect(-5, -5, 40, 20, 200, 400), (0, 0, 39, 19));
        assert_eq!(clamp_label_rect(10, 10, 300, 20, 200, 400).0, 0);
    }

    #[test]
    fn grid_draws_major_and_midpoint_accent_lines() {
        let raw = blank_png(300, 300);
        let bg = Rgba([245, 245, 245, 255]);
        let out = decode(&draw_coordinate_grid(&raw, 100).unwrap());
        // Major line at x=100 (cyan-tinted: red channel drops a lot).
        let major = *out.get_pixel(100, 225);
        assert!(major[0] < 200 && major[2] > 200, "major {major:?}");
        // Midpoint accent line at x=50 is warm (red/green high, blue lower than bg) and fainter.
        let accent = *out.get_pixel(50, 225);
        assert_ne!(accent, bg);
        assert!(
            accent[2] < bg[2] && accent[0] >= accent[2],
            "accent {accent:?}"
        );
        assert!(major[0] < accent[0]);
        // Midpoint at x=250 exists too (50 + 200) while x=150 and x=250 are accents not majors.
        assert_ne!(*out.get_pixel(150, 225), bg);
        // Off-line pixel unchanged.
        assert_eq!(*out.get_pixel(75, 225), bg);
        // Labels are clamped: nothing panics on a grid whose labels would overflow the edge.
        let narrow = blank_png(130, 90);
        let g = decode(&draw_coordinate_grid(&narrow, 40).unwrap());
        assert_eq!((g.width(), g.height()), (130, 90));
    }

    #[test]
    fn grid_labels_use_axis_prefixes_in_fallback_glyphs() {
        // The built-in 5x7 fallback font must render `=`, `X` and `Y` (not blank glyphs).
        assert_ne!(glyph_5x7('='), [0u8; 7]);
        assert_ne!(glyph_5x7('x'), [0u8; 7]);
        assert_ne!(glyph_5x7('y'), [0u8; 7]);
    }

    #[test]
    fn inline_image_sized_returns_dimensions_and_encodes_jpeg_directly() {
        let raw = blank_png(400, 800);
        let (block, w, h) = encode_inline_image_sized(&raw, None, Some(200), Some(70)).unwrap();
        assert_eq!((w, h), (100, 200));
        assert_eq!(block.mime_type, "image/jpeg");
        let bytes = B64.decode(&block.data).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!(decoded.dimensions(), (100, 200));

        // No downscale when already within the limit; PNG passthrough keeps format + size.
        let (png_block, pw, ph) =
            encode_inline_image_sized(&raw, Some("PNG"), Some(1024), None).unwrap();
        assert_eq!((pw, ph), (400, 800));
        assert_eq!(png_block.mime_type, "image/png");
        let png_bytes = B64.decode(&png_block.data).unwrap();
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

        // Wrapper agrees with the sized helper.
        let wrapped = encode_inline_image(&raw, None, Some(200), Some(70)).unwrap();
        assert_eq!(wrapped, block);
        assert!(encode_inline_image_sized(b"junk", None, None, None).is_err());
    }

    #[test]
    fn dynamic_inline_image_drops_alpha_for_jpeg() {
        let img = DynamicImage::ImageRgba8(RgbaImage::from_pixel(64, 32, Rgba([10, 20, 30, 0])));
        let (block, w, h) =
            encode_dynamic_inline_image(img, Some("jpg"), Some(0), Some(90)).unwrap();
        assert_eq!((w, h), (64, 32));
        assert_eq!(block.mime_type, "image/jpeg");
    }

    #[test]
    fn som_clamps_partially_offscreen_left_top_badges_and_checks_clamped_overlap() {
        // Element extends far past the left/top edges (b.x < -badge_w), yet remains partially on-screen.
        let raw = blank_png(240, 240);
        let e1 = elem(1, -100, -100, 160, 160);
        let out_single = decode(&draw_som_markup(&raw, std::slice::from_ref(&e1)).unwrap());
        // Badge is clamped into (0..badge_w, 0..badge_h): must draw SOM_COBALT background pixels!
        let mut cobalt_top_left = 0usize;
        for y in 0..19u32 {
            for x in 0..40u32 {
                if *out_single.get_pixel(x, y) == SOM_COBALT {
                    cobalt_top_left += 1;
                }
            }
        }
        assert!(
            cobalt_top_left > 100,
            "expected clamped cobalt badge background at top-left, got only {cobalt_top_left} pixels"
        );

        // Second partially off-screen element whose first candidates also clamp to (0, 0) must
        // detect the overlap on clamped coords and pick a non-overlapping candidate (e.g. inside bottom-left/right).
        let e2 = elem(2, -90, -90, 155, 160);
        let out_two = decode(&draw_som_markup(&raw, &[e1, e2]).unwrap());
        let mut cobalt_lower = 0usize;
        for y in 40..80u32 {
            for x in 0..80u32 {
                if *out_two.get_pixel(x, y) == SOM_COBALT {
                    cobalt_lower += 1;
                }
            }
        }
        assert!(
            cobalt_lower > 100,
            "expected second badge at a non-overlapping clamped slot, got {cobalt_lower} cobalt pixels"
        );
    }

    #[test]
    fn encode_rgb24_inline_image_bytes_scales_and_validates() {
        let mut rgb = vec![0u8; 800 * 1600 * 3];
        for px in rgb.as_chunks_mut::<3>().0 {
            px[0] = 40;
            px[1] = 120;
            px[2] = 220;
        }
        let (jpg, mime, fw, fh) =
            encode_rgb24_inline_image_bytes(&rgb, 800, 1600, Some("jpeg"), Some(720), Some(75))
                .unwrap();
        assert_eq!(mime, "image/jpeg");
        assert_eq!((fw, fh), (360, 720));
        assert!(jpg.starts_with(&[0xFF, 0xD8]), "expected JPEG SOI header");

        let (png_bytes, pmime, pw, ph) =
            encode_rgb24_inline_image_bytes(&rgb, 800, 1600, Some("png"), Some(400), None).unwrap();
        assert_eq!(pmime, "image/png");
        assert_eq!((pw, ph), (200, 400));
        assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G']));

        assert!(encode_rgb24_inline_image_bytes(&[0u8; 12], 10, 10, None, None, None).is_err());
    }

    #[test]
    fn som_fonts_are_cached_in_oncelock() {
        let a = load_som_fonts();
        let b = load_som_fonts();
        assert!(
            std::ptr::eq(a, b),
            "load_som_fonts must return the same OnceLock ref"
        );
    }

    #[test]
    fn classify_switch_state_and_emerald_slate_gutter_badges() {
        // Draw a 300x200 frame with two switches on the right half:
        // - Top switch (200..260, 40..72): green ON track + bright white thumb on right
        // - Bottom switch (200..260, 120..152): gray OFF track + bright white thumb on left
        let mut rgb = RgbImage::from_pixel(300, 200, image::Rgb([245, 245, 245]));
        // ON switch
        for y in 40..72 {
            for x in 200..260 {
                let col = if x >= 234 {
                    image::Rgb([255, 255, 255])
                } else {
                    image::Rgb([40, 195, 95])
                };
                rgb.put_pixel(x, y, col);
            }
        }
        // OFF switch
        for y in 120..152 {
            for x in 200..260 {
                let col = if x < 226 {
                    image::Rgb([255, 255, 255])
                } else {
                    image::Rgb([130, 130, 130])
                };
                rgb.put_pixel(x, y, col);
            }
        }

        let b_on = BBox::new(200, 40, 60, 32);
        let b_off = BBox::new(200, 120, 60, 32);
        assert_eq!(classify_switch_state_rgb(&rgb, b_on, true), Some(true));
        assert_eq!(classify_switch_state_rgb(&rgb, b_off, true), Some(false));

        let mut elems = vec![
            UiElement {
                element_ref: "@e1".into(),
                label: "switch_1".into(),
                role: "switch".into(),
                source: "onnx".into(),
                bounds: b_on,
                center: b_on.center(),
                clickable: true,
                enabled: true,
                ..UiElement::default()
            },
            UiElement {
                element_ref: "@e2".into(),
                label: "icon_2".into(),
                role: "icon".into(),
                source: "onnx".into(),
                bounds: b_off,
                center: b_off.center(),
                clickable: true,
                enabled: true,
                ..UiElement::default()
            },
        ];
        annotate_switch_states(&rgb, &mut elems);
        assert!(elems[0].checked);
        assert!(elems[0].label.ends_with("[ON]"));
        assert!(!elems[1].checked);
        assert_eq!(elems[1].role, "switch");
        assert!(elems[1].label.ends_with("[OFF]"));

        // Verify emerald (#108A48) and slate (#475569) badges are painted in the left gutter!
        let mut rgba = DynamicImage::ImageRgb8(rgb).to_rgba8();
        draw_som_markup_on_image(&mut rgba, &elems, SomOptions::default());
        let mut emerald_gutter = 0usize;
        let mut slate_gutter = 0usize;
        for y in 35..80u32 {
            for x in 100..200u32 {
                if *rgba.get_pixel(x, y) == SOM_SWITCH_ON {
                    emerald_gutter += 1;
                }
            }
        }
        for y in 115..160u32 {
            for x in 100..200u32 {
                if *rgba.get_pixel(x, y) == SOM_SWITCH_OFF {
                    slate_gutter += 1;
                }
            }
        }
        assert!(
            emerald_gutter > 100,
            "expected emerald ON gutter badge, got {emerald_gutter}"
        );
        assert!(
            slate_gutter > 100,
            "expected slate OFF gutter badge, got {slate_gutter}"
        );
    }

    #[test]
    fn in_memory_som_grid_transform_matches_byte_wrappers() {
        let raw = blank_png(300, 300);
        let els = [elem(1, 60, 80, 120, 60)];
        let via_bytes = draw_coordinate_grid(&draw_som_markup(&raw, &els).unwrap(), 100).unwrap();
        let (via_bytes_t, bw, bh) = transform_png(&via_bytes, None, Some(150)).unwrap();

        let mut img = image::load_from_memory(&raw).unwrap().to_rgba8();
        draw_som_markup_on_image(&mut img, &els, SomOptions::default());
        draw_coordinate_grid_on_image(&mut img, 100);
        let dyn_img =
            transform_dynamic_image(DynamicImage::ImageRgba8(img), None, Some(150)).unwrap();
        assert_eq!(dyn_img.dimensions(), (bw, bh));
        assert_eq!(dyn_img.to_rgba8(), decode(&via_bytes_t));
    }

    #[test]
    fn annotate_switch_states_pairs_same_row_left_label_and_strips_suffixes() {
        assert_eq!(strip_switch_state_suffix("Wi-Fi [ON]"), "Wi-Fi");
        assert_eq!(strip_switch_state_suffix("Bluetooth (OFF)"), "Bluetooth");
        assert_eq!(
            strip_switch_state_suffix("Airplane mode [off]"),
            "Airplane mode"
        );
        assert_eq!(strip_switch_state_suffix("Plain Label"), "Plain Label");
        assert_eq!(strip_switch_state_suffix("와이파이"), "와이파이");
        assert_eq!(strip_switch_state_suffix("와이파이 [On]"), "와이파이");
        assert_eq!(strip_switch_state_suffix("알림 (Off)"), "알림");

        let mut rgb = RgbImage::from_pixel(320, 120, image::Rgb([245, 245, 245]));
        for y in 40..72u32 {
            for x in 220..280u32 {
                let col = if x >= 254 {
                    image::Rgb([252, 252, 252])
                } else {
                    image::Rgb([30, 175, 95])
                };
                rgb.put_pixel(x, y, col);
            }
        }
        let sw_bounds = BBox::new(220, 40, 60, 32);
        let mut elems = vec![
            UiElement {
                element_ref: "@e1".into(),
                label: "Wi-Fi".into(),
                role: "text".into(),
                source: "ocr".into(),
                bounds: BBox::new(20, 42, 90, 28),
                center: (65, 56),
                ..Default::default()
            },
            UiElement {
                element_ref: "@e2".into(),
                label: "switch_1".into(),
                role: "switch".into(),
                source: "onnx".into(),
                bounds: sw_bounds,
                center: sw_bounds.center(),
                clickable: true,
                enabled: true,
                ..Default::default()
            },
        ];
        annotate_switch_states(&rgb, &mut elems);
        assert!(elems[1].checked);
        assert_eq!(elems[1].label, "Wi-Fi [ON]");
        assert_eq!(elems[1].bounds, sw_bounds);
        assert_eq!(elems[1].center, sw_bounds.center());
    }

    #[test]
    fn adaptive_som_v2_compact_tags_interactive_filter_and_covers_other() {
        let mut rgba = RgbaImage::from_pixel(400, 400, Rgba([245, 245, 245, 255]));
        let static_text = UiElement {
            element_ref: "@e1".into(),
            label: "Heading".into(),
            role: "text".into(),
            source: "ax".into(),
            bounds: BBox::new(20, 20, 200, 30),
            center: (120, 35),
            clickable: false,
            enabled: true,
            ..Default::default()
        };
        let btn_top = elem(2, 60, 80, 120, 40);
        let btn_below = elem(3, 60, 122, 120, 40); // directly below btn_top; above-top-left collides with btn_top!

        let report = draw_som_markup_on_image_with_report(
            &mut rgba,
            &[static_text, btn_top, btn_below],
            SomOptions::adaptive_v2(),
        );
        // InteractiveOnly skips static @e1 while preserving @e2 and @e3 numbering!
        assert_eq!(report.len(), 2);
        let p2 = report.iter().find(|p| p.element_ref == "@e2").unwrap();
        let p3 = report.iter().find(|p| p.element_ref == "@e3").unwrap();
        assert_eq!(p2.tag, "2");
        assert_eq!(p3.tag, "3");
        // Compact single-digit badge is narrower than legacy 4-digit badge.
        assert!(p2.badge_rect.width < 32);
        // `covers_other` steers @e3's badge away from @e2's box!
        assert!(
            !p3.covers_other,
            "expected @e3 to avoid occluding @e2: {p3:?}"
        );

        // Tightly nested box surrounded by a large sibling triggers covers_other metadata.
        let mut rgba_dense = RgbaImage::from_pixel(200, 200, Rgba([245, 245, 245, 255]));
        let outer = elem(1, 0, 0, 200, 200);
        let inner = elem(2, 80, 80, 40, 40);
        let dense_report = draw_som_markup_on_image_with_report(
            &mut rgba_dense,
            &[outer, inner],
            SomOptions::adaptive_v2(),
        );
        let p_inner = dense_report
            .iter()
            .find(|p| p.element_ref == "@e2")
            .unwrap();
        assert!(p_inner.covers_other);
        assert!(p_inner.occluded_refs.contains(&"@e1".to_string()));
        assert!(p_inner.overlap_ratio >= SOM_COVERS_OTHER_THRESHOLD);
    }
}
