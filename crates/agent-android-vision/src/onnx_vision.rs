//! Optional Apache-2.0 `minpeter/aether` (`AetherUI-v6.0.1`) dual-slot UI detector and MIT
//! `OmniParser-v2.0` `icon_detect_v3` ONNX runtime support (SHA-256 verified), plus
//! always-compiled pure-Rust YOLOv8/v9 & D-FINE letterboxing, tensor decoding, concentric
//! Micro/Macro dedup, and class-agnostic IoU NMS.

use std::borrow::Cow;
#[cfg(feature = "onnx")]
use std::collections::HashMap;
use std::path::{Path, PathBuf};
#[cfg(any(feature = "onnx", test))]
use std::sync::LazyLock;
#[cfg(feature = "onnx")]
use std::sync::Mutex;
use std::sync::OnceLock;

use image::RgbImage;
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{VisionError, VisionResult};
use crate::ocr::{BBox, UiElement};

pub const MODEL_DIR_ENV: &str = "AGENT_ANDROID_MODEL_DIR";
pub const DEFAULT_ONNX_MODEL_FILENAME: &str = "icon_detect_v3.onnx";
/// Alternate HuggingFace upstream filename for legacy OmniParser users who cached the raw asset.
pub const LEGACY_OMNIPARSER_ALT_FILENAME: &str = "icon_detect_v3.model.onnx";
/// Primary fast 1-class `AetherUI` detector slot (`aether-v6-fast.onnx`, Apache-2.0, 20.2 MiB, stride-32 dyn640).
pub const AETHER_UI_DETECT_FILENAME: &str = "aether_ui_detect.onnx";
/// Secondary 10-role semantic `AetherUI` detector slot (`aether-v6-omega-s.onnx`, Apache-2.0, 38.4 MiB, stride-32 dyn768).
pub const AETHER_UI_OMEGA_FILENAME: &str = "aether_ui_omega_detect.onnx";

/// Commit-pinned `minpeter/aether` HuggingFace revision (Apache-2.0, AetherUI v6.0.1 release).
pub const PINNED_AETHER_COMMIT: &str = "6d785bd75c00d24bce3f78d5762a50cfc4402b57";
pub const PINNED_AETHER_NANO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-nano.onnx";
pub const PINNED_AETHER_NANO_SHA256: &str =
    "572a31466a8cb8ea4199c6bebc9a03c2b1af6939af9621a60be4ff71ccfb264e";
pub const PINNED_AETHER_FAST_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-fast.onnx";
pub const PINNED_AETHER_FAST_SHA256: &str =
    "9e97006d19d5ca2a931c754ba24adda4b148e546c83dfff556fabbeed23479fb";
pub const PINNED_AETHER_M_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-m.onnx";
pub const PINNED_AETHER_M_SHA256: &str =
    "772ca887776435265c64584fa42eb8de517309af731945d595852a2f5725b977";
pub const PINNED_AETHER_S_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-s.onnx";
pub const PINNED_AETHER_S_SHA256: &str =
    "1556a55b443a71c021fb9ffbf967b599cc9bdbcb6dd5e4ae93b2559cc0d8b65e";
pub const PINNED_AETHER_PRO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-pro-v2.onnx";
pub const PINNED_AETHER_PRO_SHA256: &str =
    "89d115cf7fa3ba7adb2ea6742ed879608deb4b4f12e66ce4ba17c7851fb6595a";
pub const PINNED_AETHER_OMEGA_S_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-omega-s.onnx";
pub const PINNED_AETHER_OMEGA_S_SHA256: &str =
    "3e8f4c053cbd2120400ebf6464afe25fb92ba1a5bae743791ff0fd41eac39295";
pub const PINNED_AETHER_OMEGA_PRO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-omega-pro-v1.onnx";
pub const PINNED_AETHER_OMEGA_PRO_SHA256: &str =
    "62da87b1488416cb1f63127b05cf2ca2739ebb6ed58912a867308e9f874b2967";

/// Environment override for AetherUI minimum detection confidence (`0.05..=0.95`).
pub const AETHER_UI_CONF_ENV: &str = "AGENT_ANDROID_AETHER_CONF";
/// Environment override for dynamic AetherUI v6 longest-side canvas cap (`160..=1536`).
pub const AETHER_MAX_SIDE_ENV: &str = "AGENT_ANDROID_AETHER_MAX_SIDE";
/// Stride alignment for AetherUI v6 dynamic aspect-ratio canvases.
pub const AETHER_DYNAMIC_STRIDE: u32 = 32;
/// Minimum spatial side for AetherUI v6 dynamic canvases.
pub const AETHER_DYNAMIC_MIN_SIDE: u32 = 160;
/// Default confidence threshold for 1-class `AetherUI` v6 models (`aether-v6-fast`).
pub const DEFAULT_AETHER_UI_CONF: f32 = 0.45;
/// Default confidence threshold for 10-role `AetherUI-Omega` v6 models (`aether-v6-omega-s`).
pub const DEFAULT_AETHER_UI_OMEGA_CONF: f32 = 0.45;
/// Default IoU dedup threshold for `AetherUI` detections.
pub const DEFAULT_AETHER_DEDUP_IOU: f64 = 0.50;
/// Default concentric nested containment dedup threshold for `AetherUI` Micro/Macro pools.
pub const DEFAULT_AETHER_DEDUP_NESTED: f64 = 0.82;

/// 10 semantic UI roles trained in `AetherUI-Omega` (`aether-v6-omega-s.onnx`).
pub const UI_SEMANTIC_ROLES_10: [&str; 10] = [
    "button",
    "icon_button",
    "nav_back_close",
    "search_field",
    "switch",
    "tab",
    "list_row",
    "keyboard_key",
    "media_map_control",
    "chip_or_link",
];

/// Pinned `minpeter/aether` Apache-2.0 UI detector variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AetherModelVariant {
    NanoV1,
    FastV5,
    MV5,
    SV1,
    ProV2,
    OmegaSV2,
    OmegaProV1,
}

impl AetherModelVariant {
    pub const fn hf_filename(self) -> &'static str {
        match self {
            Self::NanoV1 => "aether-v6-nano.onnx",
            Self::FastV5 => "aether-v6-fast.onnx",
            Self::MV5 => "aether-v6-m.onnx",
            Self::SV1 => "aether-v6-s.onnx",
            Self::ProV2 => "aether-pro-v2.onnx",
            Self::OmegaSV2 => "aether-v6-omega-s.onnx",
            Self::OmegaProV1 => "aether-omega-pro-v1.onnx",
        }
    }

    pub const fn max_side(self) -> u32 {
        match self {
            Self::NanoV1 | Self::FastV5 => 640,
            Self::MV5 | Self::SV1 | Self::OmegaSV2 => 768,
            Self::ProV2 | Self::OmegaProV1 => 960,
        }
    }

    pub const fn is_dynamic(self) -> bool {
        matches!(
            self,
            Self::NanoV1 | Self::FastV5 | Self::MV5 | Self::SV1 | Self::OmegaSV2
        )
    }

    pub const fn slot_filename(self) -> &'static str {
        match self {
            Self::NanoV1 | Self::FastV5 | Self::MV5 | Self::SV1 | Self::ProV2 => {
                AETHER_UI_DETECT_FILENAME
            }
            Self::OmegaSV2 | Self::OmegaProV1 => AETHER_UI_OMEGA_FILENAME,
        }
    }

    pub const fn pinned_url(self) -> &'static str {
        match self {
            Self::NanoV1 => PINNED_AETHER_NANO_URL,
            Self::FastV5 => PINNED_AETHER_FAST_URL,
            Self::MV5 => PINNED_AETHER_M_URL,
            Self::SV1 => PINNED_AETHER_S_URL,
            Self::ProV2 => PINNED_AETHER_PRO_URL,
            Self::OmegaSV2 => PINNED_AETHER_OMEGA_S_URL,
            Self::OmegaProV1 => PINNED_AETHER_OMEGA_PRO_URL,
        }
    }

    pub const fn pinned_sha256(self) -> &'static str {
        match self {
            Self::NanoV1 => PINNED_AETHER_NANO_SHA256,
            Self::FastV5 => PINNED_AETHER_FAST_SHA256,
            Self::MV5 => PINNED_AETHER_M_SHA256,
            Self::SV1 => PINNED_AETHER_S_SHA256,
            Self::ProV2 => PINNED_AETHER_PRO_SHA256,
            Self::OmegaSV2 => PINNED_AETHER_OMEGA_S_SHA256,
            Self::OmegaProV1 => PINNED_AETHER_OMEGA_PRO_SHA256,
        }
    }

    pub const fn is_omega(self) -> bool {
        matches!(self, Self::OmegaSV2 | Self::OmegaProV1)
    }

    pub fn identify_by_sha256(hex: &str) -> Option<Self> {
        let h = hex.trim();
        [
            Self::NanoV1,
            Self::FastV5,
            Self::MV5,
            Self::SV1,
            Self::ProV2,
            Self::OmegaSV2,
            Self::OmegaProV1,
        ]
        .into_iter()
        .find(|v| v.pinned_sha256().eq_ignore_ascii_case(h))
    }
}

pub const DEFAULT_YOLO_INPUT_SIZE: u32 = 640;
pub const DEFAULT_YOLO_CONF_THRESHOLD: f32 = 0.25;
pub const DEFAULT_YOLO_IOU_THRESHOLD: f32 = 0.45;

const LETTERBOX_PAD_VALUE: f32 = 114.0 / 255.0;

/// Default lower confidence floor for pre-fusion raw detector telemetry (`vision_raw`)
/// used for offline self-augmentation and false-negative mining (never alters live agent output).
pub const DEFAULT_VISION_RAW_TAIL_CONF: f32 = 0.15;
/// Maximum number of pre-fusion `aether_boxes` retained in `vision_raw`.
pub const DEFAULT_VISION_RAW_MAX_BOXES: usize = 150;

/// Single pre-fusion UI detector prediction retained in trajectory `vision_raw`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawAetherBox {
    pub bounds: BBox,
    /// Top predicted probability in `[0.0, 1.0]`.
    pub confidence: f32,
    pub role: String,
    /// Probability for `role` in `[0.0, 1.0]`.
    pub role_confidence: f32,
    /// Top-2 `(role, prob)` pairs for multi-class (e.g. 10-role Omega) detectors.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub role_probs: Vec<(String, f32)>,
}

/// Single pre-fusion OCR line prediction retained in trajectory `vision_raw` (PII-scrubbed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawOcrBox {
    pub bounds: BBox,
    pub label: String,
    /// OCR confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Pre-fusion Vision/OCR output and detector metadata recorded in trajectory artifacts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionRawSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_sha256_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conf_threshold: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_tail_conf: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_canvas: Option<[u32; 2]>,
    pub ocr_backend: String,
    #[serde(default)]
    pub aether_boxes: Vec<RawAetherBox>,
    #[serde(default)]
    pub ocr_boxes: Vec<RawOcrBox>,
}

/// Classify coarse UI appearance (`"dark" | "light" | "unknown"`) from mean luma (`0..=255`).
pub fn appearance_from_luma(luma_mean: f32) -> &'static str {
    if luma_mean < DARK_MODE_LUMA_THRESHOLD {
        "dark"
    } else if luma_mean >= 145.0 {
        "light"
    } else {
        "unknown"
    }
}

/// Decode D-FINE / AetherUI raw low-confidence tail predictions (`prob >= raw_tail_conf`)
/// sorted descending by confidence and capped at `max_boxes`, preserving top-2 `role_probs`
/// for multi-class detectors.
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_raw_tail_xy(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_w: f32,
    input_h: f32,
    pad_x: f32,
    pad_y: f32,
    scale_x: f32,
    scale_y: f32,
    orig_w: u32,
    orig_h: u32,
    raw_tail_conf: f32,
    max_boxes: usize,
) -> Vec<RawAetherBox> {
    if num_queries == 0
        || num_classes == 0
        || !scale_x.is_finite()
        || !scale_y.is_finite()
        || scale_x <= 0.0
        || scale_y <= 0.0
        || max_boxes == 0
        || logits.len() < num_queries * num_classes
        || pred_boxes.len() < num_queries * 4
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for q in 0..num_queries {
        let row = &logits[q * num_classes..(q + 1) * num_classes];
        let mut best_cls = 0usize;
        let mut best_prob = 0.0f32;
        let mut second_cls: Option<usize> = None;
        let mut second_prob = -1.0f32;
        for (ci, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let p = sigmoid(v.clamp(-20.0, 20.0));
            if p > best_prob {
                if ci > 0 || best_prob > 0.0 {
                    second_cls = Some(best_cls);
                    second_prob = best_prob;
                }
                best_prob = p;
                best_cls = ci;
            } else if p > second_prob {
                second_cls = Some(ci);
                second_prob = p;
            }
        }
        if best_prob < raw_tail_conf {
            continue;
        }
        let b = &pred_boxes[q * 4..(q + 1) * 4];
        if !b.iter().all(|v| v.is_finite()) {
            continue;
        }
        let cx = b[0] * input_w;
        let cy = b[1] * input_h;
        let bw = b[2] * input_w;
        let bh = b[3] * input_h;
        let x1 = ((cx - bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y1 = ((cy - bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let x2 = ((cx + bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y2 = ((cy + bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let px_w = (x2 - x1).round() as i32;
        let px_h = (y2 - y1).round() as i32;
        if px_w < 8 || px_h < 8 {
            continue;
        }
        let role = semantic_role_for_class(best_cls, num_classes).to_string();
        let conf_r = (best_prob * 10_000.0).round() / 10_000.0;
        let mut role_probs = Vec::new();
        if num_classes > 1 {
            role_probs.push((role.clone(), conf_r));
            if let Some(sc) = second_cls
                && second_prob > 0.0
            {
                role_probs.push((
                    semantic_role_for_class(sc, num_classes).to_string(),
                    (second_prob * 10_000.0).round() / 10_000.0,
                ));
            }
        }
        out.push(RawAetherBox {
            bounds: BBox::new(x1.round() as i32, y1.round() as i32, px_w, px_h),
            confidence: conf_r,
            role,
            role_confidence: conf_r,
            role_probs,
        });
    }
    out.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if out.len() > max_boxes {
        out.truncate(max_boxes);
    }
    out
}

#[cfg(feature = "onnx")]
#[derive(Clone, Debug)]
struct DetectorMeta {
    model_name: String,
    sha_prefix: Option<String>,
    max_side_hint: u32,
}

#[cfg(feature = "onnx")]
fn resolve_dynamic_max_side_hint(
    variant: Option<AetherModelVariant>,
    path: &Path,
    file_len: u64,
    is_omega_slot: bool,
) -> u32 {
    if let Ok(raw) = std::env::var(AETHER_MAX_SIDE_ENV)
        && let Ok(v) = raw.trim().parse::<u32>()
        && (160..=1536).contains(&v)
    {
        return v;
    }
    if let Some(v) = variant {
        return v.max_side();
    }
    if is_omega_slot {
        return 768;
    }
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.contains("nano") || lower.contains("fast") || lower.contains("640") {
        return 640;
    }
    if !lower.contains("int8")
        && !lower.contains("uint8")
        && file_len > 0
        && file_len < 25 * 1024 * 1024
    {
        return 640;
    }
    768
}

#[cfg(feature = "onnx")]
fn cached_detector_identity(path: &Path, is_omega_slot: bool) -> DetectorMeta {
    type DetectorIdentityCache = HashMap<PathBuf, (u64, DetectorMeta)>;
    static CACHE: OnceLock<Mutex<DetectorIdentityCache>> = OnceLock::new();
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some((cached_len, meta)) = guard.get(path)
        && *cached_len == file_len
    {
        let mut out = meta.clone();
        if let Ok(raw) = std::env::var(AETHER_MAX_SIDE_ENV)
            && let Ok(v) = raw.trim().parse::<u32>()
            && (160..=1536).contains(&v)
        {
            out.max_side_hint = v;
        }
        return out;
    }
    let sha_opt = std::fs::read(path).ok().map(|bytes| {
        let mut h = Sha256::new();
        h.update(&bytes);
        hex_lower(h.finalize().as_slice())
    });
    let sha_prefix = sha_opt.as_deref().map(|s| s.chars().take(12).collect());
    let variant = sha_opt
        .as_deref()
        .and_then(AetherModelVariant::identify_by_sha256);
    let model_name = variant
        .map(|v| v.hf_filename().trim_end_matches(".onnx").to_string())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("onnx-detector")
                .to_string()
        });
    let max_side_hint = resolve_dynamic_max_side_hint(variant, path, file_len, is_omega_slot);
    let meta = DetectorMeta {
        model_name,
        sha_prefix,
        max_side_hint,
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(path.to_path_buf(), (file_len, meta.clone()));
    }
    meta
}

/// Mean Rec.601 luma (`0..=255`) below which a screenshot is treated as dark mode.
pub const DARK_MODE_LUMA_THRESHOLD: f32 = 85.0;
/// Gamma applied to dark-mode screenshots (`out = 255 * (in / 255) ^ gamma`, `< 1` brightens).
pub const DARK_MODE_GAMMA: f32 = 0.60;

/// Mean Rec.601 luma (`0.299 R + 0.587 G + 0.114 B`) over all pixels, `0.0..=255.0`.
/// An empty image reports `255.0` so it is never treated as dark.
pub fn compute_mean_luma(img: &RgbImage) -> f32 {
    let n = u64::from(img.width()) * u64::from(img.height());
    if n == 0 {
        return 255.0;
    }
    let sum: u64 = img
        .pixels()
        .map(|p| 299 * u64::from(p.0[0]) + 587 * u64::from(p.0[1]) + 114 * u64::from(p.0[2]))
        .sum();
    (sum as f64 / (1000.0 * n as f64)) as f32
}

/// Smooth dark-mode gamma ramp matching `aether_ui.detector.compute_dark_mode_gamma(..., mode="ramp")`:
/// `luma <= 70.0 -> 0.60`, `luma >= 100.0 -> 1.00`, linearly interpolated in `(70.0, 100.0)`.
pub fn compute_dark_mode_gamma(luma: f32) -> f32 {
    const LOW: f32 = 70.0;
    const HIGH: f32 = 100.0;
    if luma <= LOW {
        DARK_MODE_GAMMA
    } else if luma >= HIGH {
        1.0
    } else {
        let t = (luma - LOW) / (HIGH - LOW);
        DARK_MODE_GAMMA + (1.0 - DARK_MODE_GAMMA) * t
    }
}

#[cfg(any(feature = "onnx", test))]
static UNIT_F32_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = (i as f32) / 255.0;
    }
    lut
});

#[cfg(feature = "onnx")]
static DARK_GAMMA_UNIT_F32_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = ((i as f32) / 255.0).powf(DARK_MODE_GAMMA);
    }
    lut
});

#[cfg(feature = "onnx")]
fn dark_mode_gamma_f32_lut_for_image(img: &RgbImage) -> Option<[f32; 256]> {
    let gamma = compute_dark_mode_gamma(compute_mean_luma(img));
    if gamma >= 0.999 {
        return None;
    }
    if (gamma - DARK_MODE_GAMMA).abs() < 1e-4 {
        return Some(*DARK_GAMMA_UNIT_F32_LUT);
    }
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = (f32::from(i as u8) / 255.0).powf(gamma);
    }
    Some(lut)
}

#[cfg(any(feature = "onnx", test))]
#[allow(clippy::too_many_arguments)]
fn pack_letterbox_nchw_f32_with_lut(
    resized_rgb: &[u8],
    new_w: usize,
    new_h: usize,
    input_w: usize,
    input_h: usize,
    pad_x: usize,
    pad_y: usize,
    lut: &[f32; 256],
    dst: &mut Vec<f32>,
) {
    let hw = input_h * input_w;
    let total = 3 * hw;
    dst.resize(total, 0.0);
    if new_w != input_w || new_h != input_h {
        dst[..total].fill(LETTERBOX_PAD_VALUE);
    }
    let (r_plane, rest) = dst[..total].split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    let src_stride = new_w * 3;
    for y in 0..new_h {
        let src_row = &resized_rgb[y * src_stride..(y + 1) * src_stride];
        let dst_off = (y + pad_y) * input_w + pad_x;
        let r_dst = &mut r_plane[dst_off..dst_off + new_w];
        let g_dst = &mut g_plane[dst_off..dst_off + new_w];
        let b_dst = &mut b_plane[dst_off..dst_off + new_w];
        for (x, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
            r_dst[x] = lut[usize::from(px[0])];
            g_dst[x] = lut[usize::from(px[1])];
            b_dst[x] = lut[usize::from(px[2])];
        }
    }
}

#[cfg(feature = "onnx")]
struct OnnxPreprocScratch {
    rgb_buf: Vec<u8>,
    resize_tmp_buf: Vec<u8>,
    resize_acc_buf: Vec<u32>,
    tensor_buf: Vec<f32>,
}

#[cfg(feature = "onnx")]
impl OnnxPreprocScratch {
    fn new() -> Self {
        Self {
            rgb_buf: Vec::new(),
            resize_tmp_buf: Vec::new(),
            resize_acc_buf: Vec::new(),
            tensor_buf: Vec::new(),
        }
    }
}

#[cfg(feature = "onnx")]
fn preproc_scratch_pool() -> &'static Mutex<Vec<OnnxPreprocScratch>> {
    static POOL: OnceLock<Mutex<Vec<OnnxPreprocScratch>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

#[cfg(feature = "onnx")]
struct ScratchGuard(Option<OnnxPreprocScratch>);

#[cfg(feature = "onnx")]
impl ScratchGuard {
    fn checkout() -> Self {
        let item = preproc_scratch_pool()
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .unwrap_or_else(OnnxPreprocScratch::new);
        Self(Some(item))
    }
}

#[cfg(feature = "onnx")]
impl std::ops::Deref for ScratchGuard {
    type Target = OnnxPreprocScratch;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("scratch checked out")
    }
}

#[cfg(feature = "onnx")]
impl std::ops::DerefMut for ScratchGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("scratch checked out")
    }
}

#[cfg(feature = "onnx")]
impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(mut item) = self.0.take() {
            if item.rgb_buf.capacity() > 8 * 1024 * 1024 {
                item.rgb_buf.clear();
                item.rgb_buf.shrink_to(2 * 1024 * 1024);
            }
            if item.resize_tmp_buf.capacity() > 8 * 1024 * 1024 {
                item.resize_tmp_buf.clear();
                item.resize_tmp_buf.shrink_to(2 * 1024 * 1024);
            }
            if item.resize_acc_buf.capacity() > 64 * 1024 {
                item.resize_acc_buf.clear();
                item.resize_acc_buf.shrink_to(16 * 1024);
            }
            if item.tensor_buf.capacity() > 8 * 1024 * 1024 {
                item.tensor_buf.clear();
                item.tensor_buf.shrink_to(2 * 1024 * 1024);
            }
            if let Ok(mut pool) = preproc_scratch_pool().lock()
                && pool.len() < 4
            {
                pool.push(item);
            }
        }
    }
}

#[cfg(feature = "onnx")]
const BILINEAR_WEIGHT_SHIFT: u32 = 14;
#[cfg(feature = "onnx")]
const BILINEAR_WEIGHT_SCALE: i32 = 1 << BILINEAR_WEIGHT_SHIFT;
#[cfg(feature = "onnx")]
const BILINEAR_WEIGHT_HALF: u32 = 1 << (BILINEAR_WEIGHT_SHIFT - 1);

#[cfg(feature = "onnx")]
struct BilinearAxisKernel {
    /// Per-destination-pixel `(first_src_index, weight_offset, weight_len)`.
    spans: Vec<(usize, usize, usize)>,
    /// Flat normalized fixed-point weights (each span sums to `BILINEAR_WEIGHT_SCALE`).
    weights: Vec<u32>,
}

#[cfg(feature = "onnx")]
fn build_bilinear_axis_kernel(src_len: usize, dst_len: usize) -> BilinearAxisKernel {
    let mut spans = Vec::with_capacity(dst_len);
    let mut weights = Vec::new();
    let scale = src_len as f64 / dst_len as f64;
    // Adaptive triangle support on downscale for anti-aliasing; standard bilinear (radius 1) on upscale.
    let filter_scale = scale.max(1.0);
    let inv_filter_scale = 1.0 / filter_scale;
    let mut raw_weights = Vec::new();

    for d in 0..dst_len {
        let center = (d as f64 + 0.5) * scale - 0.5;
        let left = (center - filter_scale).floor().max(0.0) as usize;
        let right = ((center + filter_scale).ceil().max(0.0) as usize).min(src_len - 1);

        raw_weights.clear();
        let mut sum = 0.0f64;
        for s in left..=right {
            let dist = (s as f64 - center).abs() * inv_filter_scale;
            let w = (1.0 - dist).max(0.0);
            raw_weights.push(w);
            sum += w;
        }

        // Trim leading/trailing zero weights so inner convolution loops do zero wasted taps.
        let mut start_off = 0usize;
        let mut end_off = raw_weights.len();
        while start_off < end_off && raw_weights[start_off] == 0.0 {
            start_off += 1;
        }
        while end_off > start_off && raw_weights[end_off - 1] == 0.0 {
            end_off -= 1;
        }

        let w_offset = weights.len();
        if start_off == end_off || sum <= 0.0 {
            let clamped = (center.round().clamp(0.0, (src_len - 1) as f64)) as usize;
            weights.push(BILINEAR_WEIGHT_SCALE as u32);
            spans.push((clamped, w_offset, 1));
            continue;
        }

        let norm = (BILINEAR_WEIGHT_SCALE as f64) / sum;
        let mut int_sum: i32 = 0;
        let mut max_idx = 0usize;
        let mut max_val: i32 = -1;
        for (idx, &w) in raw_weights[start_off..end_off].iter().enumerate() {
            let q = (w * norm).round().max(0.0) as i32;
            if q > max_val {
                max_val = q;
                max_idx = idx;
            }
            int_sum += q;
            weights.push(q as u32);
        }
        // Adjust peak tap by any ±1 rounding residual so flat colors stay bit-exact.
        let diff = BILINEAR_WEIGHT_SCALE - int_sum;
        if diff != 0 {
            let slot = &mut weights[w_offset + max_idx];
            *slot = ((*slot as i32) + diff).max(0) as u32;
        }
        spans.push((left + start_off, w_offset, end_off - start_off));
    }

    BilinearAxisKernel { spans, weights }
}

/// Pure-Rust separable adaptive-bilinear (triangle) RGB (`U8x3`) resizer.
///
/// Replaces `fast_image_resize` (~3.34 MiB `.text` + 512 KiB `RECIP_ALPHA16`) with a
/// `#![forbid(unsafe_code)]`, allocation-reusing vertical-first fixed-point convolution
/// specialized exclusively for 3-channel RGB ONNX preprocessing.
#[cfg(feature = "onnx")]
fn resize_rgb_bilinear_into(
    src: &RgbImage,
    dst_w: u32,
    dst_h: u32,
    tmp_buf: &mut Vec<u8>,
    acc_buf: &mut Vec<u32>,
    dst_buf: &mut Vec<u8>,
) -> VisionResult<()> {
    let (src_w, src_h) = src.dimensions();
    let dst_len = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| VisionError::Backend("resize target dimensions overflow".into()))?;
    if dst_len == 0 || src_w == 0 || src_h == 0 {
        dst_buf.clear();
        return Ok(());
    }
    let src_raw = src.as_raw();
    if src_w == dst_w && src_h == dst_h {
        dst_buf.clear();
        dst_buf.extend_from_slice(src_raw);
        return Ok(());
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let src_stride = sw * 3;
    let dst_stride = dw * 3;

    // Pass 1 (Vertical): `sw x sh` -> `sw x dh` (contiguous row-wise MAC auto-vectorizes cleanly).
    let vert_out: &[u8] = if sh == dh {
        src_raw
    } else {
        let v_kernel = build_bilinear_axis_kernel(sh, dh);
        let vert_target: &mut Vec<u8> = if sw == dw { dst_buf } else { tmp_buf };
        let vert_len = dh
            .checked_mul(src_stride)
            .ok_or_else(|| VisionError::Backend("resize vertical buffer overflow".into()))?;
        vert_target.resize(vert_len, 0);
        acc_buf.resize(src_stride, 0);

        for (dy, &(start_y, w_off, w_len)) in v_kernel.spans.iter().enumerate() {
            acc_buf.fill(BILINEAR_WEIGHT_HALF);
            for (k, &w) in v_kernel.weights[w_off..w_off + w_len].iter().enumerate() {
                if w == 0 {
                    continue;
                }
                let sy = start_y + k;
                let srow = &src_raw[sy * src_stride..(sy + 1) * src_stride];
                for (acc, &px) in acc_buf.iter_mut().zip(srow.iter()) {
                    *acc += u32::from(px) * w;
                }
            }
            let drow = &mut vert_target[dy * src_stride..(dy + 1) * src_stride];
            for (out, &acc) in drow.iter_mut().zip(acc_buf.iter()) {
                *out = (acc >> BILINEAR_WEIGHT_SHIFT) as u8;
            }
        }
        if sw == dw {
            return Ok(());
        }
        &tmp_buf[..vert_len]
    };

    // Pass 2 (Horizontal): `sw x dh` -> `dw x dh`.
    let h_kernel = build_bilinear_axis_kernel(sw, dw);
    dst_buf.resize(dst_len, 0);
    for dy in 0..dh {
        let srow = &vert_out[dy * src_stride..(dy + 1) * src_stride];
        let drow = &mut dst_buf[dy * dst_stride..(dy + 1) * dst_stride];
        for (dx, &(start_x, w_off, w_len)) in h_kernel.spans.iter().enumerate() {
            let mut r = BILINEAR_WEIGHT_HALF;
            let mut g = BILINEAR_WEIGHT_HALF;
            let mut b = BILINEAR_WEIGHT_HALF;
            let src_chunk = &srow[start_x * 3..(start_x + w_len) * 3];
            for (px, &w) in src_chunk
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&h_kernel.weights[w_off..w_off + w_len])
            {
                r += u32::from(px[0]) * w;
                g += u32::from(px[1]) * w;
                b += u32::from(px[2]) * w;
            }
            let base = dx * 3;
            drow[base] = (r >> BILINEAR_WEIGHT_SHIFT) as u8;
            drow[base + 1] = (g >> BILINEAR_WEIGHT_SHIFT) as u8;
            drow[base + 2] = (b >> BILINEAR_WEIGHT_SHIFT) as u8;
        }
    }
    Ok(())
}

/// Lazily built 256-entry lookup table for [`DARK_MODE_GAMMA`].
pub fn dark_mode_gamma_lut() -> &'static [u8; 256] {
    static LUT: OnceLock<[u8; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0u8; 256];
        for (i, out) in lut.iter_mut().enumerate() {
            let v = (i as f32 / 255.0).powf(DARK_MODE_GAMMA) * 255.0;
            *out = v.round().clamp(0.0, 255.0) as u8;
        }
        lut
    })
}

/// Brighten dark-mode screenshots with a gamma lift so icon detectors trained on light UIs keep
/// recall. Returns the input untouched (`Cow::Borrowed`) when
/// `compute_mean_luma(img) >= DARK_MODE_LUMA_THRESHOLD`, otherwise a gamma-lifted copy.
pub fn apply_dark_mode_gamma_lift(img: &RgbImage) -> Cow<'_, RgbImage> {
    if compute_mean_luma(img) >= DARK_MODE_LUMA_THRESHOLD {
        return Cow::Borrowed(img);
    }
    let lut = dark_mode_gamma_lut();
    let mut out = img.clone();
    for px in out.pixels_mut() {
        for c in &mut px.0 {
            *c = lut[usize::from(*c)];
        }
    }
    Cow::Owned(out)
}

/// Returns `true` when this binary was compiled with `--features onnx`.
pub const fn onnx_compiled() -> bool {
    cfg!(feature = "onnx")
}

/// Resolve the local ONNX model cache directory:
/// `explicit` -> `AGENT_ANDROID_MODEL_DIR` -> `$XDG_CACHE_HOME/agent-android/models`
/// -> `dirs::cache_dir()/agent-android/models` -> `~/.cache/agent-android/models`
/// -> `std::env::temp_dir()/agent-android/models`.
pub fn resolve_model_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(raw) = std::env::var(MODEL_DIR_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("agent-android").join("models");
        }
    }
    dirs::cache_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-android")
        .join("models")
}

/// Select which cached `Aether` detector slot label to run based on whether semantic 10-role
/// classification is preferred (e.g. AX tree absent/sparse `< 3` elements or `AxQuality::Unusable`).
///
/// - When `prefer_semantic_roles` is `true` and `has_omega` is `true`: `Some("aether-ui-omega")`
/// - Otherwise when `has_primary` is `true`: `Some("aether-ui")`
/// - Fallback when only `has_omega` is `true`: `Some("aether-ui-omega")`
pub const fn select_aether_detector_slot(
    has_primary: bool,
    has_omega: bool,
    prefer_semantic_roles: bool,
) -> Option<&'static str> {
    if prefer_semantic_roles && has_omega {
        Some("aether-ui-omega")
    } else if has_primary {
        Some("aether-ui")
    } else if has_omega {
        Some("aether-ui-omega")
    } else {
        None
    }
}

/// Return `true` when both `aether_ui_detect.onnx` and `aether_ui_omega_detect.onnx` are cached
/// inside `model_dir` (or the default model dir), enabling AX-aware dual-slot auto-routing.
pub fn aether_auto_routing_ready(model_dir: Option<&Path>) -> bool {
    let dir = resolve_model_dir(model_dir);
    dir.join(AETHER_UI_DETECT_FILENAME).is_file() && dir.join(AETHER_UI_OMEGA_FILENAME).is_file()
}

/// Resolve the active icon/UI detector file path inside `model_dir` with AX-aware slot routing:
/// 1. When `prefer_semantic_roles` is `true`, prefers `aether_ui_omega_detect.onnx` over `aether_ui_detect.onnx`.
/// 2. Otherwise prefers `aether_ui_detect.onnx` over `aether_ui_omega_detect.onnx`.
/// 3. Falls back to legacy OmniParser `icon_detect_v3.onnx`, then raw upstream `icon_detect_v3.model.onnx`.
///
/// Returns `(path, is_aether_slot, is_omega_slot)`.
pub fn resolve_icon_detector_file(
    model_dir: Option<&Path>,
    prefer_semantic_roles: bool,
) -> Option<(PathBuf, bool, bool)> {
    let dir = resolve_model_dir(model_dir);
    let primary = dir.join(AETHER_UI_DETECT_FILENAME);
    let omega = dir.join(AETHER_UI_OMEGA_FILENAME);
    if let Some(slot) =
        select_aether_detector_slot(primary.is_file(), omega.is_file(), prefer_semantic_roles)
    {
        return if slot == "aether-ui-omega" {
            Some((omega, true, true))
        } else {
            Some((primary, true, false))
        };
    }
    let legacy = dir.join(DEFAULT_ONNX_MODEL_FILENAME);
    if legacy.is_file() {
        return Some((legacy, false, false));
    }
    let legacy_alt = dir.join(LEGACY_OMNIPARSER_ALT_FILENAME);
    if legacy_alt.is_file() {
        return Some((legacy_alt, false, false));
    }
    None
}

/// Resolve the highest-priority cached icon/UI detector file path (default non-semantic routing).
pub fn active_icon_detector_file(model_dir: Option<&Path>) -> Option<PathBuf> {
    resolve_icon_detector_file(model_dir, false).map(|(p, _, _)| p)
}

/// Returns `true` when any supported UI/icon ONNX detector (`aether_ui_detect.onnx`,
/// `aether_ui_omega_detect.onnx`, `icon_detect_v3.onnx`, or `icon_detect_v3.model.onnx`)
/// is present on disk inside `model_dir` (or the default model dir).
pub fn onnx_model_available(model_dir: Option<&Path>) -> bool {
    active_icon_detector_file(model_dir).is_some()
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Verify an ONNX model file against an expected lowercase SHA-256 hex digest.
pub fn verify_model_sha256(path: &Path, expected_hex: &str) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let mut h = Sha256::new();
    h.update(&bytes);
    let actual = hex_lower(h.finalize().as_slice());
    actual.eq_ignore_ascii_case(expected_hex.trim())
}

/// Geometry metadata produced by [`letterbox_rgb_to_nchw_f32`] and consumed by
/// [`decode_yolo_detections`] to invert letterboxing back into original pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    pub orig_width: u32,
    pub orig_height: u32,
    pub target_width: u32,
    pub target_height: u32,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// Raw decoded YOLO object/icon detection in original image pixel coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct YoloDetection {
    pub bounds: BBox,
    pub class_id: usize,
    pub confidence: f32,
}

/// Resize an RGB image with aspect-ratio-preserving letterboxing (`114/255` grey padding)
/// into a contiguous NCHW `[1, 3, target_h, target_w]` `f32` buffer normalized to `[0.0, 1.0]`.
pub fn letterbox_rgb_to_nchw_f32(
    img: &RgbImage,
    target_w: u32,
    target_h: u32,
) -> VisionResult<(Vec<f32>, LetterboxInfo)> {
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 || target_w == 0 || target_h == 0 {
        return Err(VisionError::InvalidArgs(format!(
            "Letterbox dimensions must be non-zero (src={orig_w}x{orig_h}, dst={target_w}x{target_h})."
        )));
    }

    let scale = (target_w as f32 / orig_w as f32).min(target_h as f32 / orig_h as f32);
    let resized_w = ((orig_w as f32 * scale).round() as u32).clamp(1, target_w);
    let resized_h = ((orig_h as f32 * scale).round() as u32).clamp(1, target_h);
    let pad_left = (target_w - resized_w) / 2;
    let pad_top = (target_h - resized_h) / 2;

    let resized = if resized_w == orig_w && resized_h == orig_h {
        img.clone()
    } else {
        image::imageops::resize(img, resized_w, resized_h, FilterType::Triangle)
    };

    let tw = target_w as usize;
    let th = target_h as usize;
    let plane = tw * th;
    let mut nchw = vec![LETTERBOX_PAD_VALUE; 3 * plane];

    for y in 0..resized_h {
        let dy = (pad_top + y) as usize;
        let row_offset = dy * tw;
        for x in 0..resized_w {
            let dx = (pad_left + x) as usize;
            let px = resized.get_pixel(x, y);
            let idx = row_offset + dx;
            nchw[idx] = f32::from(px[0]) / 255.0;
            nchw[plane + idx] = f32::from(px[1]) / 255.0;
            nchw[2 * plane + idx] = f32::from(px[2]) / 255.0;
        }
    }

    let info = LetterboxInfo {
        orig_width: orig_w,
        orig_height: orig_h,
        target_width: target_w,
        target_height: target_h,
        scale,
        pad_x: pad_left as f32,
        pad_y: pad_top as f32,
    };
    Ok((nchw, info))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Decode a raw YOLOv8 / YOLOv9-E (`icon_detect_v3`) output tensor into un-letterboxed,
/// confidence-filtered, class-agnostic IoU-NMS [`YoloDetection`]s.
///
/// Supported layouts:
/// - `[1, 4 + C, N]` (channels-first, standard Ultralytics YOLOv8/v9 export, e.g. `[1, 5, 8400]`)
/// - `[1, N, 4 + C]` (channels-last, e.g. `[1, 8400, 5]`)
/// - `[1, 1, N, 4 + C]`, `[1, 1, 4 + C, N]`, `[1, 4 + C, 1, N]`, `[1, N, 1, 4 + C]` (4D with singleton dim)
/// - `[1, 4 + C, H, W]` or `[1, H, W, 4 + C]` (4D spatial feature grid)
/// - `[4 + C, N]` or `[N, 4 + C]` (2D squeezed batch)
///
/// Automatically handles both post-sigmoid probability scores (`[0.0, 1.0]`) and raw logits
/// (applying logistic sigmoid when any finite class score lies outside `[0.0, 1.0]`), and both
/// target-pixel (`0..=target_dim`) and normalized (`0..=1`) `cx, cy, w, h` box coordinates.
pub fn decode_yolo_detections(
    output: &[f32],
    shape: &[usize],
    letterbox: LetterboxInfo,
    conf_threshold: f32,
    iou_threshold: f32,
) -> VisionResult<Vec<YoloDetection>> {
    if !letterbox.scale.is_finite() || letterbox.scale <= 0.0 {
        return Err(VisionError::InvalidArgs(
            "Letterbox scale must be finite and positive.".into(),
        ));
    }
    if !conf_threshold.is_finite() || !iou_threshold.is_finite() {
        return Err(VisionError::InvalidArgs(
            "Confidence and IoU thresholds must be finite.".into(),
        ));
    }

    let (d1, d2) = match shape {
        [0, ..] => return Ok(Vec::new()),
        [batch, a, b] if *batch >= 1 => (*a, *b),
        [batch, 1, a, b] | [batch, a, 1, b] | [batch, a, b, 1] if *batch >= 1 => (*a, *b),
        [batch, c, h, w] if *batch >= 1 => {
            if *c == 0 || *h == 0 || *w == 0 {
                return Ok(Vec::new());
            }
            let hw = h.checked_mul(*w).ok_or_else(|| {
                VisionError::InvalidArgs(format!("YOLO output shape overflow: {shape:?}"))
            })?;
            let ch = c.checked_mul(*h).ok_or_else(|| {
                VisionError::InvalidArgs(format!("YOLO output shape overflow: {shape:?}"))
            })?;
            if *c >= 5 && hw >= *c {
                // Standard 4D NCHW spatial layout `[1, 4+C, H, W]` -> `[4+C, H*W]`.
                (*c, hw)
            } else if *w >= 5 {
                // 4D NHWC spatial layout `[1, H, W, 4+C]` -> `[H*W, 4+C]`.
                (ch, *w)
            } else if *c >= 5 {
                (*c, hw)
            } else {
                return Err(VisionError::InvalidArgs(format!(
                    "Unsupported 4D YOLO output tensor shape {shape:?} (expected at least 5 channels)."
                )));
            }
        }
        [a, b] => (*a, *b),
        _ => {
            return Err(VisionError::InvalidArgs(format!(
                "Unsupported YOLO output tensor shape {shape:?} (expected 2D/3D/4D [1, 4+C, N] or [1, N, 4+C])."
            )));
        }
    };

    if d1 == 0 || d2 == 0 {
        return Ok(Vec::new());
    }
    let needed = d1.checked_mul(d2).ok_or_else(|| {
        VisionError::InvalidArgs(format!("YOLO output shape overflow: {shape:?}"))
    })?;
    if output.len() < needed {
        return Err(VisionError::InvalidArgs(format!(
            "YOLO output buffer too short: got {}, expected at least {needed} for shape {shape:?}.",
            output.len()
        )));
    }

    let (channels_first, channels, num_preds) = if d1 < 5 && d2 >= 5 {
        (false, d2, d1)
    } else if d2 < 5 && d1 >= 5 {
        (true, d1, d2)
    } else if d1 >= 5 && d2 >= 5 {
        if d1 <= d2 {
            (true, d1, d2)
        } else {
            (false, d2, d1)
        }
    } else {
        return Err(VisionError::InvalidArgs(format!(
            "YOLO output must have at least 5 channels (cx, cy, w, h, score), got shape {shape:?}."
        )));
    };

    let num_classes = channels - 4;
    let val = |c: usize, i: usize| -> f32 {
        if channels_first {
            output[c * num_preds + i]
        } else {
            output[i * channels + c]
        }
    };

    // Detect whether class scores are raw logits (outside [0, 1]) and whether boxes are normalized [0, 1].
    let mut scores_are_logits = false;
    let mut max_box_coord = 0.0f32;
    for i in 0..num_preds {
        for c in 0..4 {
            let v = val(c, i);
            if v.is_finite() && v > max_box_coord {
                max_box_coord = v;
            }
        }
        if !scores_are_logits {
            for c in 0..num_classes {
                let s = val(4 + c, i);
                if s.is_finite() && !(0.0..=1.0).contains(&s) {
                    scores_are_logits = true;
                    break;
                }
            }
        }
    }
    let boxes_normalized = max_box_coord > 0.0
        && max_box_coord <= 1.001
        && letterbox.target_width > 2
        && letterbox.target_height > 2;

    let mut candidates: Vec<YoloDetection> = Vec::new();
    let max_x = letterbox.orig_width as f32;
    let max_y = letterbox.orig_height as f32;

    for i in 0..num_preds {
        let mut best_class = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let raw = val(4 + c, i);
            if !raw.is_finite() {
                continue;
            }
            let score = if scores_are_logits { sigmoid(raw) } else { raw };
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }
        if !best_score.is_finite() || best_score < conf_threshold {
            continue;
        }

        let mut cx = val(0, i);
        let mut cy = val(1, i);
        let mut w = val(2, i);
        let mut h = val(3, i);
        if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() {
            continue;
        }
        if w <= 0.0 || h <= 0.0 {
            continue;
        }
        if boxes_normalized {
            cx *= letterbox.target_width as f32;
            cy *= letterbox.target_height as f32;
            w *= letterbox.target_width as f32;
            h *= letterbox.target_height as f32;
        }

        let x1 = ((cx - w * 0.5 - letterbox.pad_x) / letterbox.scale).clamp(0.0, max_x);
        let y1 = ((cy - h * 0.5 - letterbox.pad_y) / letterbox.scale).clamp(0.0, max_y);
        let x2 = ((cx + w * 0.5 - letterbox.pad_x) / letterbox.scale).clamp(0.0, max_x);
        let y2 = ((cy + h * 0.5 - letterbox.pad_y) / letterbox.scale).clamp(0.0, max_y);

        let bx1 = x1.round() as i32;
        let by1 = y1.round() as i32;
        let bx2 = x2.round() as i32;
        let by2 = y2.round() as i32;
        let bw = (bx2 - bx1).max(0);
        let bh = (by2 - by1).max(0);
        if bw == 0 || bh == 0 {
            continue;
        }

        candidates.push(YoloDetection {
            bounds: BBox::new(bx1, by1, bw, bh),
            class_id: best_class,
            confidence: best_score,
        });
    }

    // Class-agnostic greedy IoU NMS ordered by descending confidence.
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let iou_limit = f64::from(iou_threshold.clamp(0.0, 1.0));
    let mut kept: Vec<YoloDetection> = Vec::new();
    for cand in candidates {
        if kept.iter().any(|k| k.bounds.iou(&cand.bounds) > iou_limit) {
            continue;
        }
        kept.push(cand);
    }

    Ok(kept)
}

/// Map a D-FINE / `AetherUI-Omega` class index to its semantic role string.
/// Single-class models (`num_classes != 10`) map to `"button"`.
pub fn semantic_role_for_class(class_idx: usize, num_classes: usize) -> &'static str {
    if num_classes == UI_SEMANTIC_ROLES_10.len() {
        UI_SEMANTIC_ROLES_10
            .get(class_idx)
            .copied()
            .unwrap_or("button")
    } else {
        "button"
    }
}

/// Resolve minimum confidence threshold for `AetherUI` models, honoring `AGENT_ANDROID_AETHER_CONF`.
pub fn resolve_aether_ui_min_conf(num_classes: usize, is_aether_ui: bool) -> f32 {
    if let Ok(raw) = std::env::var(AETHER_UI_CONF_ENV) {
        if let Ok(v) = raw.trim().parse::<f32>() {
            if v.is_finite() && (0.05..=0.95).contains(&v) {
                return v;
            }
        }
    }
    if !is_aether_ui {
        return DEFAULT_YOLO_CONF_THRESHOLD;
    }
    if num_classes == UI_SEMANTIC_ROLES_10.len() {
        DEFAULT_AETHER_UI_OMEGA_CONF
    } else {
        DEFAULT_AETHER_UI_CONF
    }
}

/// Deduplicate overlapping or concentric duplicate UI detections (for example when Dual
/// Micro+Macro query pools in `AetherUI-v3.1` fire twice on the same button/icon/switch).
///
/// Confidence values are unit-scale (`0.0..=1.0`). Keeps highest-confidence boxes first and
/// suppresses a lower-confidence candidate when:
/// - `IoU(cand, kept) >= iou_threshold` (promoting a specific Omega role onto a generic `"button"`
///   when within `0.08` confidence), or
/// - `intersection / min(area_cand, area_kept) >= nested_threshold` AND `max_area / min_area <= 2.4`
///   and the two boxes do not carry distinct specific semantic roles (suppresses inner-glyph vs
///   outer-circle duplicates while preserving genuine child icons nested inside cards/toolbars).
pub fn dedup_ui_boxes_with_roles(
    mut boxes: Vec<(BBox, f64, &'static str)>,
    iou_threshold: f64,
    nested_threshold: f64,
) -> Vec<(BBox, f64, &'static str)> {
    if boxes.len() <= 1 {
        return boxes;
    }
    boxes.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.0.area().cmp(&a.0.area()))
            .then_with(|| a.0.y.cmp(&b.0.y))
            .then_with(|| a.0.x.cmp(&b.0.x))
    });

    let mut kept: Vec<(BBox, f64, &'static str)> = Vec::with_capacity(boxes.len());
    for cand in boxes {
        let (cb, c_conf, c_role) = cand;
        let c_area = (cb.area() as f64).max(1.0);
        let cx2 = cb.x2();
        let cy2 = cb.y2();
        let mut is_dup = false;
        for (kb, k_conf, k_role) in &mut kept {
            let ix1 = cb.x.max(kb.x);
            let iy1 = cb.y.max(kb.y);
            let ix2 = cx2.min(kb.x2());
            let iy2 = cy2.min(kb.y2());
            if ix2 <= ix1 || iy2 <= iy1 {
                continue;
            }
            let inter = f64::from(ix2 - ix1) * f64::from(iy2 - iy1);
            let k_area = (kb.area() as f64).max(1.0);
            let union = (c_area + k_area - inter).max(1.0);
            let iou = inter / union;
            if iou >= iou_threshold {
                if *k_role == "button" && c_role != "button" && c_conf + 0.08 >= *k_conf {
                    *k_role = c_role;
                }
                is_dup = true;
                break;
            }
            let min_area = c_area.min(k_area);
            let max_area = c_area.max(k_area);
            let distinct_specific_roles =
                *k_role != "button" && c_role != "button" && *k_role != c_role;
            if !distinct_specific_roles
                && inter / min_area >= nested_threshold
                && (max_area / min_area) <= 2.4
            {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            kept.push(cand);
        }
    }
    kept
}

/// Decode NMS-free D-FINE / `AetherUI` outputs (`logits [Q, C]` + `pred_boxes [Q, 4]` normalized
/// `(cx, cy, w, h)`) supporting non-square `(input_w, input_h)`, exact `(scale_x, scale_y)`
/// letterbox inversion, Omega specific-role preference, toolbar-peer rescue, and concentric
/// Micro/Macro dedup. Returned confidence is unit-scale (`0.0..=1.0`, rounded to 3 decimals).
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_outputs_with_roles_xy(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_w: f32,
    input_h: f32,
    pad_x: f32,
    pad_y: f32,
    scale_x: f32,
    scale_y: f32,
    orig_w: u32,
    orig_h: u32,
    min_conf: f32,
) -> Vec<(BBox, f64, &'static str)> {
    if num_queries == 0
        || num_classes == 0
        || !scale_x.is_finite()
        || !scale_y.is_finite()
        || scale_x <= 0.0
        || scale_y <= 0.0
        || logits.len() < num_queries * num_classes
        || pred_boxes.len() < num_queries * 4
    {
        return Vec::new();
    }
    let rescue_floor = (min_conf - 0.22).max(0.32);
    let mut out: Vec<(BBox, f64, &'static str)> = Vec::new();
    let mut rescue_candidates: Vec<(BBox, f64, &'static str)> = Vec::new();

    for q in 0..num_queries {
        let mut max_logit = f32::NEG_INFINITY;
        let mut best_cls = 0usize;
        let row = &logits[q * num_classes..(q + 1) * num_classes];
        for (ci, &v) in row.iter().enumerate() {
            if v.is_finite() && v > max_logit {
                max_logit = v;
                best_cls = ci;
            }
        }
        if !max_logit.is_finite() {
            continue;
        }
        let mut prob = sigmoid(max_logit.clamp(-20.0, 20.0));
        // For 10-role Omega, prefer a specific semantic role (`ci > 0`) over generic `"button"` (`0`)
        // when it passes `min_conf` and sits within 0.08 probability of class 0.
        if num_classes >= 2 && best_cls == 0 && prob >= min_conf {
            let mut best_spec_prob = 0.0f32;
            let mut best_spec_cls = 0usize;
            for (ci, &v) in row.iter().enumerate().skip(1) {
                if !v.is_finite() {
                    continue;
                }
                let p = sigmoid(v.clamp(-20.0, 20.0));
                if p >= min_conf && p + 0.08 >= prob && p > best_spec_prob {
                    best_spec_prob = p;
                    best_spec_cls = ci;
                }
            }
            if best_spec_cls > 0 {
                best_cls = best_spec_cls;
                prob = best_spec_prob;
            }
        }
        if prob < rescue_floor {
            continue;
        }
        let b = &pred_boxes[q * 4..(q + 1) * 4];
        if !b.iter().all(|v| v.is_finite()) {
            continue;
        }
        let cx = b[0] * input_w;
        let cy = b[1] * input_h;
        let bw = b[2] * input_w;
        let bh = b[3] * input_h;
        let x1 = ((cx - bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y1 = ((cy - bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let x2 = ((cx + bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y2 = ((cy + bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let px_w = (x2 - x1).round() as i32;
        let px_h = (y2 - y1).round() as i32;
        if px_w < 10 || px_h < 10 {
            continue;
        }
        let conf = (f64::from(prob) * 1000.0).round() / 1000.0;
        let item = (
            BBox::new(x1.round() as i32, y1.round() as i32, px_w, px_h),
            conf,
            semantic_role_for_class(best_cls, num_classes),
        );
        if prob >= min_conf {
            out.push(item);
        } else if (16..=80).contains(&px_w) && (16..=80).contains(&px_h) {
            rescue_candidates.push(item);
        }
    }

    if !rescue_candidates.is_empty() {
        let mut pool_centers: Vec<(i32, i32, i32, i32)> = out
            .iter()
            .filter(|(b, _, _)| (16..=88).contains(&b.width) && (16..=88).contains(&b.height))
            .map(|(b, _, _)| {
                let (cx, cy) = b.center();
                (cx, cy, b.width, b.height)
            })
            .collect();
        for (b, _, _) in &rescue_candidates {
            let (cx, cy) = b.center();
            pool_centers.push((cx, cy, b.width, b.height));
        }
        for cand in rescue_candidates {
            let (cx, cy) = cand.0.center();
            let cw = cand.0.width;
            let ch = cand.0.height;
            let mut h_peers = 0usize;
            let mut v_peers = 0usize;
            for &(px, py, pw, ph) in &pool_centers {
                if (px - cx).abs() <= 4 && (py - cy).abs() <= 4 {
                    continue;
                }
                let size_compat =
                    (pw - cw).abs() <= cw.max(pw) / 2 && (ph - ch).abs() <= ch.max(ph) / 2;
                if !size_compat {
                    continue;
                }
                if (py - cy).abs() <= 18 && (px - cx).abs() >= 14 {
                    h_peers += 1;
                }
                if (px - cx).abs() <= 18 && (py - cy).abs() >= 14 {
                    v_peers += 1;
                }
            }
            if h_peers >= 2 || v_peers >= 2 {
                out.push(cand);
            }
        }
    }

    dedup_ui_boxes_with_roles(out, DEFAULT_AETHER_DEDUP_IOU, DEFAULT_AETHER_DEDUP_NESTED)
}

/// Returns `true` for Hangul syllables/jamo characters.
fn is_hangul_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}'
    )
}

/// Returns `true` when an OCR string looks like icon-row symbol soup (e.g. `"o Q 0 → A i :"`,
/// `"0□→A"`, `"$..."` hallucinated across a toolbar of pure icons) rather than real text.
///
/// Conservative by design: protects all Hangul/CJK text, any 3+ letter word, any 3+ digit
/// number, pure numeric keypads (`"1 2 3"`), `"#000000"`, `"100%"`, `"OK"`, `"X:"`, and `"2 >"`.
pub fn is_symbol_soup_ocr_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut cur_alpha = 0usize;
    let mut max_alpha = 0usize;
    let mut cur_digit = 0usize;
    let mut max_digit = 0usize;
    for ch in trimmed.chars() {
        if is_hangul_char(ch)
            || ('\u{4E00}'..='\u{9FFF}').contains(&ch)
            || ('\u{3040}'..='\u{30FF}').contains(&ch)
        {
            return false;
        }
        if ch.is_alphabetic() {
            cur_alpha += 1;
            max_alpha = max_alpha.max(cur_alpha);
            cur_digit = 0;
        } else if ch.is_ascii_digit() {
            cur_digit += 1;
            max_digit = max_digit.max(cur_digit);
            cur_alpha = 0;
        } else {
            cur_alpha = 0;
            cur_digit = 0;
        }
    }
    if max_alpha >= 3 || max_digit >= 3 {
        return false;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() < 3 {
        let non_ascii_symbols = trimmed
            .chars()
            .filter(|c| !c.is_ascii() && !c.is_alphanumeric() && !c.is_whitespace())
            .count();
        let punct_count = trimmed.chars().filter(|c| c.is_ascii_punctuation()).count();
        let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        if non_ascii_symbols >= 2 && alnum_chars <= 3 {
            return true;
        }
        if tokens.len() == 1 && punct_count >= 3 && alnum_chars <= 1 {
            return true;
        }
        return false;
    }
    // Preserve numeric keypads / sequences like "1 2 3" or "4 5 6".
    if tokens.iter().all(|t| t.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let short_alnum_tokens = tokens
        .iter()
        .filter(|t| t.chars().filter(|c| c.is_alphanumeric()).count() <= 1)
        .count();
    short_alnum_tokens * 10 >= tokens.len() * 7
}

/// Filter wide symbol-soup OCR hallucinations that span across `>= 2` smaller UI icon
/// detections (or isolated low-confidence symbol soup), keeping real text, numbers, and CJK intact.
pub fn filter_symbol_soup_ocr_elements(
    texts: Vec<UiElement>,
    icons: &[UiElement],
) -> Vec<UiElement> {
    texts
        .into_iter()
        .filter(|t| {
            if !is_symbol_soup_ocr_label(&t.label) {
                return true;
            }
            if t.confidence.is_some_and(|c| c < 0.75) {
                return false;
            }
            let covered_icons = icons
                .iter()
                .filter(|ic| {
                    ic.bounds.area() > 0
                        && ic.bounds.area() < t.bounds.area()
                        && ic.center.0 >= t.bounds.x
                        && ic.center.0 <= t.bounds.x2()
                        && ic.center.1 >= t.bounds.y
                        && ic.center.1 <= t.bounds.y2()
                })
                .count();
            covered_icons < 2
        })
        .collect()
}

/// Square-input convenience wrapper over [`decode_dfine_outputs_with_roles_xy`].
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_outputs_with_roles(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_size: f32,
    pad_x: f32,
    pad_y: f32,
    scale: f32,
    orig_w: u32,
    orig_h: u32,
    min_conf: f32,
) -> Vec<(BBox, f64, &'static str)> {
    decode_dfine_outputs_with_roles_xy(
        logits,
        num_queries,
        num_classes,
        pred_boxes,
        input_size,
        input_size,
        pad_x,
        pad_y,
        scale,
        scale,
        orig_w,
        orig_h,
        min_conf,
    )
}

/// Compute stride-aligned minimal-pad `(canvas_h, canvas_w)` preserving aspect ratio,
/// matching `aether_ui.detector.compute_dynamic_canvas` identically:
/// - `scale = max_side / max(orig_w, orig_h)`
/// - `canvas_w = clamp(ceil_multiple(round(orig_w * scale), stride), min_side, max_side)`
/// - `canvas_h = clamp(ceil_multiple(round(orig_h * scale), stride), min_side, max_side)`
pub fn compute_dynamic_canvas(
    orig_w: u32,
    orig_h: u32,
    max_side: u32,
    stride: u32,
    min_side: u32,
) -> (u32, u32) {
    let ow = orig_w.max(1) as f32;
    let oh = orig_h.max(1) as f32;
    let stride = stride.max(1);
    let max_side = max_side.max(stride);
    let min_side = min_side.min(max_side);
    let scale = (max_side as f32) / ow.max(oh);
    let nw = (ow * scale).round().max(1.0) as u32;
    let nh = (oh * scale).round().max(1.0) as u32;
    let cw = nw
        .div_ceil(stride)
        .saturating_mul(stride)
        .clamp(min_side, max_side);
    let ch = nh
        .div_ceil(stride)
        .saturating_mul(stride)
        .clamp(min_side, max_side);
    (ch, cw)
}

/// Resolve static `(height, width)` from an ONNX NCHW input shape (`[N, C, H, W]`),
/// falling back to `default_size` per axis when dynamic (`<= 0`) or out of range.
pub fn resolve_onnx_input_hw(dims: &[i64], default_size: u32) -> (u32, u32) {
    let h = dims
        .get(2)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32)
        .unwrap_or(default_size);
    let w = dims
        .get(3)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32)
        .unwrap_or(h);
    (h, w)
}

/// Resolve `(height, width)` for an ONNX NCHW input tensor:
/// - Static spatial dimensions (`H > 0 && W > 0`) are returned verbatim (`v3.1 / v4 / v5 / Pro`).
/// - Dynamic spatial dimensions (`H <= 0 || W <= 0`, e.g. `AetherUI v6`) compute a stride-32
///   minimal-pad canvas via [`compute_dynamic_canvas`] for `(orig_w, orig_h)` up to `dynamic_max_side`.
pub fn resolve_onnx_input_hw_for_image(
    dims: &[i64],
    orig_w: u32,
    orig_h: u32,
    dynamic_max_side: u32,
) -> (u32, u32) {
    let static_h = dims.get(2).copied().filter(|&d| d > 0 && d <= 2048);
    let static_w = dims.get(3).copied().filter(|&d| d > 0 && d <= 2048);
    if let (Some(h), Some(w)) = (static_h, static_w) {
        return (h as u32, w as u32);
    }
    compute_dynamic_canvas(
        orig_w,
        orig_h,
        dynamic_max_side,
        AETHER_DYNAMIC_STRIDE,
        AETHER_DYNAMIC_MIN_SIDE,
    )
}

/// Reclassify isolated false-positive `keyboard_key` detections when no real soft keyboard cluster
/// exists in the lower half of the frame (`>= 4` key-sized detections in the lower keyboard band).
pub fn sanitize_aether_detections_for_frame(
    detections: &[(BBox, f64, &'static str)],
    img_w: u32,
    img_h: u32,
) -> Vec<(BBox, f64, &'static str)> {
    let w = img_w.max(1) as f64;
    let h = img_h.max(1) as f64;
    let is_tall = img_h >= img_w;
    let min_kb_y = (h * if is_tall { 0.45 } else { 0.40 }) as i32;
    let max_regular_kb_w = (w * 0.36) as i32;
    let max_regular_kb_h = (h * 0.10) as i32;
    let max_spacebar_kb_w = (w * 0.55) as i32;
    let max_spacebar_kb_h = (h * 0.11) as i32;
    let min_list_row_w = (w * 0.50) as i32;
    let max_list_row_h = (h * 0.12) as i32;
    let max_icon_dim = ((w.min(h) * 0.16) as i32).max(48);

    let kb_cluster_count = detections
        .iter()
        .filter(|(b, conf, role)| {
            *conf >= 0.10
                && *role == "keyboard_key"
                && b.center().1 >= min_kb_y
                && b.width <= max_regular_kb_w
                && b.height <= max_regular_kb_h
        })
        .count();

    detections
        .iter()
        .map(|&(bounds, conf, role)| {
            if role == "keyboard_key"
                && !(kb_cluster_count >= 4
                    && bounds.center().1 >= min_kb_y
                    && bounds.width <= max_spacebar_kb_w
                    && bounds.height <= max_spacebar_kb_h)
            {
                let new_role = if bounds.width >= min_list_row_w && bounds.height <= max_list_row_h
                {
                    "list_row"
                } else if bounds.width <= max_icon_dim
                    && bounds.height <= max_icon_dim
                    && (bounds.width.max(bounds.height) as f64
                        / bounds.width.min(bounds.height).max(1) as f64)
                        <= 1.65
                {
                    "icon_button"
                } else {
                    "button"
                };
                (bounds, conf, new_role)
            } else {
                (bounds, conf, role)
            }
        })
        .collect()
}

/// Convert decoded `AetherUI` role-tagged boxes into normalized [`UiElement`] entries (`source: "onnx"`).
pub fn aether_detections_to_ui_elements(
    detections: &[(BBox, f64, &'static str)],
    semantic_roles: bool,
) -> Vec<UiElement> {
    detections
        .iter()
        .enumerate()
        .map(|(idx, &(bounds, conf, role))| {
            let final_role = if semantic_roles { role } else { "icon" };
            let label = if semantic_roles && role != "button" && role != "icon" {
                format!("{role}_{}", idx + 1)
            } else {
                format!("icon_{}", idx + 1)
            };
            let norm_conf = (conf.clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
            UiElement {
                element_ref: format!("@e{}", idx + 1),
                label,
                role: final_role.into(),
                source: "onnx".into(),
                center: bounds.center(),
                bounds,
                resource_id: None,
                package: None,
                clickable: true,
                enabled: true,
                confidence: Some(norm_conf),
                focused: false,
                selected: false,
                checked: false,
            }
        })
        .collect()
}

/// Convert decoded [`YoloDetection`] boxes into normalized [`UiElement`] entries (`source: "onnx"`).
pub fn detections_to_ui_elements(detections: &[YoloDetection]) -> Vec<UiElement> {
    detections
        .iter()
        .enumerate()
        .map(|(idx, det)| {
            let label = if det.class_id == 0 {
                format!("icon_{}", idx + 1)
            } else {
                format!("icon_c{}_{}", det.class_id, idx + 1)
            };
            let conf = (f64::from(det.confidence) * 1000.0).round() / 1000.0;
            UiElement {
                element_ref: format!("@e{}", idx + 1),
                label,
                role: "icon".into(),
                source: "onnx".into(),
                center: det.bounds.center(),
                bounds: det.bounds,
                resource_id: None,
                package: None,
                clickable: true,
                enabled: true,
                confidence: Some(conf),
                focused: false,
                selected: false,
                checked: false,
            }
        })
        .collect()
}

/// Parse version tuples from filenames like `libonnxruntime.so.1.23.2` so newer SONAMEs sort first.
fn parse_dylib_version_key(filename: &str) -> Vec<u32> {
    let tail = filename
        .split(".so.")
        .nth(1)
        .or_else(|| {
            filename
                .strip_prefix("libonnxruntime.")
                .and_then(|s| s.strip_suffix(".dylib"))
        })
        .unwrap_or("");
    tail.split('.')
        .filter_map(|p| p.parse::<u32>().ok())
        .collect()
}

/// Discover candidate ONNX Runtime shared library paths inside `search_dirs` when `ORT_DYLIB_PATH`
/// is unset (handles Linux distros that install versioned `libonnxruntime.so.1.x.y` without an
/// unversioned `.so` symlink).
pub fn discover_ort_dylib_candidates_in_dirs(search_dirs: &[PathBuf]) -> Vec<String> {
    let default_name = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let mut out: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut push_unique = |s: String| {
        if seen.insert(s.clone()) {
            out.push(s);
        }
    };

    // Collect concrete filesystem matches from standard library dirs (newest version first).
    let mut found: Vec<(Vec<u32>, PathBuf)> = Vec::new();
    for dir in search_dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let is_match = if cfg!(target_os = "linux") {
                name == "libonnxruntime.so" || name.starts_with("libonnxruntime.so.")
            } else if cfg!(target_os = "macos") {
                name == "libonnxruntime.dylib"
                    || (name.starts_with("libonnxruntime.") && name.ends_with(".dylib"))
            } else {
                name.eq_ignore_ascii_case("onnxruntime.dll")
            };
            if is_match {
                found.push((parse_dylib_version_key(name), path));
            }
        }
    }
    // Prefer higher semantic version, then longer/more specific version tuple, then unversioned.
    found.sort_by(|(va, pa), (vb, pb)| vb.cmp(va).then_with(|| pa.cmp(pb)));
    for (_, path) in found {
        push_unique(path.to_string_lossy().into_owned());
    }
    push_unique(default_name);
    out
}

#[cfg(feature = "onnx")]
fn default_ort_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".local").join("lib"));
    }
    if let Some(cache) = dirs::cache_dir() {
        dirs.push(cache.join("agent-android").join("lib"));
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/local/lib"));
        dirs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
        dirs.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
        dirs.push(PathBuf::from("/usr/lib64"));
        dirs.push(PathBuf::from("/usr/lib"));
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/lib"));
        dirs.push(PathBuf::from("/usr/local/lib"));
    }
    dirs
}

#[cfg(feature = "onnx")]
pub(crate) fn shared_ort_env() -> VisionResult<&'static ort::environment::Environment> {
    use std::sync::OnceLock;
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    let res = ENV.get_or_init(|| {
        let candidates: Vec<String> = match std::env::var("ORT_DYLIB_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            Some(explicit) => vec![explicit],
            None => discover_ort_dylib_candidates_in_dirs(&default_ort_search_dirs()),
        };

        let mut last_err = String::from("no ONNX Runtime shared library candidates found");
        for dylib_path in &candidates {
            // Always load via `init_from` so a missing/incompatible dylib returns `Err` instead of
            // panicking inside `ort::init()`.
            let builder = match ort::init_from(dylib_path) {
                Ok(b) => b,
                Err(e) => {
                    last_err = format!("failed to load ONNX Runtime dylib '{dylib_path}': {e}");
                    continue;
                }
            };
            match builder.with_name("agent-android-vision").build() {
                Ok(env) => return Ok(env),
                Err(e) => {
                    last_err = format!(
                        "failed to initialize ONNX Runtime environment from '{dylib_path}': {e}"
                    );
                }
            }
        }
        Err(last_err)
    });
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(VisionError::Backend(msg.clone())),
    }
}

/// Run ONNX UI/icon detection on an already-decoded [`RgbImage`] with AX-aware dual-slot routing
/// (`aether_ui_detect.onnx` / `aether_ui_omega_detect.onnx` -> legacy `icon_detect_v3.onnx` /
/// `icon_detect_v3.model.onnx` fallback).
pub fn detect_onnx_icons_from_rgb_routed(
    rgb: &RgbImage,
    model_dir: Option<&Path>,
    prefer_semantic_roles: bool,
    conf_override: Option<f32>,
    iou_threshold: f32,
) -> VisionResult<Vec<UiElement>> {
    detect_onnx_icons_from_rgb_routed_with_raw(
        rgb,
        model_dir,
        prefer_semantic_roles,
        conf_override,
        iou_threshold,
        false,
    )
    .map(|(els, _)| els)
}

/// Same as [`detect_onnx_icons_from_rgb_routed`], optionally returning the pre-fusion
/// [`VisionRawSnapshot`] (`aether_boxes` down to `DEFAULT_VISION_RAW_TAIL_CONF` + model metadata).
pub fn detect_onnx_icons_from_rgb_routed_with_raw(
    rgb: &RgbImage,
    model_dir: Option<&Path>,
    prefer_semantic_roles: bool,
    conf_override: Option<f32>,
    iou_threshold: f32,
    capture_raw: bool,
) -> VisionResult<(Vec<UiElement>, Option<VisionRawSnapshot>)> {
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (
            rgb,
            model_dir,
            prefer_semantic_roles,
            conf_override,
            iou_threshold,
            capture_raw,
        );
        Err(VisionError::OcrUnavailable(
            "ONNX vision requires compiling with --features onnx".into(),
        ))
    }

    #[cfg(feature = "onnx")]
    {
        let Some((model_path, is_aether_slot, is_omega_slot)) =
            resolve_icon_detector_file(model_dir, prefer_semantic_roles)
        else {
            let dir = resolve_model_dir(model_dir);
            return Err(VisionError::OcrUnavailable(format!(
                "ONNX UI/icon model not found in {} (expected {}, {}, or {})",
                dir.display(),
                AETHER_UI_DETECT_FILENAME,
                AETHER_UI_OMEGA_FILENAME,
                DEFAULT_ONNX_MODEL_FILENAME
            )));
        };

        let meta = cached_detector_identity(&model_path, is_omega_slot);
        let meta_opt = capture_raw.then(|| (meta.model_name.clone(), meta.sha_prefix.clone()));
        let base_session = crate::ort_runtime::cached_ort_session(&model_path)?;
        let (orig_w, orig_h) = rgb.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Err(VisionError::InvalidArgs(
                "Detector input image has zero size.".into(),
            ));
        }

        let default_size = if is_aether_slot {
            meta.max_side_hint
        } else {
            DEFAULT_YOLO_INPUT_SIZE
        };
        let (target_h, target_w) = {
            let guard = base_session.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .inputs()
                .first()
                .and_then(|outlet| match outlet.dtype() {
                    ort::value::ValueType::Tensor { shape, .. } if shape.len() == 4 => {
                        let dims: Vec<i64> = shape.iter().copied().collect();
                        if is_aether_slot {
                            Some(resolve_onnx_input_hw_for_image(
                                &dims,
                                orig_w,
                                orig_h,
                                meta.max_side_hint,
                            ))
                        } else {
                            Some(resolve_onnx_input_hw(&dims, default_size))
                        }
                    }
                    _ => None,
                })
                .unwrap_or_else(|| {
                    if is_aether_slot {
                        compute_dynamic_canvas(
                            orig_w,
                            orig_h,
                            meta.max_side_hint,
                            AETHER_DYNAMIC_STRIDE,
                            AETHER_DYNAMIC_MIN_SIDE,
                        )
                    } else {
                        (default_size, default_size)
                    }
                })
        };

        let session = if is_aether_slot {
            crate::ort_runtime::cached_ort_session_for_hw(
                &model_path,
                &base_session,
                target_h,
                target_w,
            )?
        } else {
            base_session
        };
        let mut session = session.lock().unwrap_or_else(|e| e.into_inner());

        let scale = (target_w as f32 / orig_w as f32).min(target_h as f32 / orig_h as f32);
        let resized_w = ((orig_w as f32 * scale).round() as u32).clamp(1, target_w);
        let resized_h = ((orig_h as f32 * scale).round() as u32).clamp(1, target_h);
        let pad_left = (target_w - resized_w) / 2;
        let pad_top = (target_h - resized_h) / 2;
        let letterbox = LetterboxInfo {
            orig_width: orig_w,
            orig_height: orig_h,
            target_width: target_w,
            target_height: target_h,
            scale,
            pad_x: pad_left as f32,
            pad_y: pad_top as f32,
        };

        // Smooth dark-mode gamma ramp + SIMD bilinear resize + [f32; 256] LUT packing
        // into a pooled scratch buffer wrapped as a zero-copy ORT TensorRef.
        let gamma_lut_opt = dark_mode_gamma_f32_lut_for_image(rgb);
        let lut = gamma_lut_opt.as_ref().unwrap_or(&UNIT_F32_LUT);
        let mut scratch = ScratchGuard::checkout();
        let scratch = &mut *scratch;
        resize_rgb_bilinear_into(
            rgb,
            resized_w,
            resized_h,
            &mut scratch.resize_tmp_buf,
            &mut scratch.resize_acc_buf,
            &mut scratch.rgb_buf,
        )?;
        pack_letterbox_nchw_f32_with_lut(
            &scratch.rgb_buf,
            resized_w as usize,
            resized_h as usize,
            target_w as usize,
            target_h as usize,
            pad_left as usize,
            pad_top as usize,
            lut,
            &mut scratch.tensor_buf,
        );
        let total = 3 * (target_h as usize) * (target_w as usize);
        let input_tensor = ort::value::TensorRef::from_array_view((
            [1usize, 3, target_h as usize, target_w as usize],
            &scratch.tensor_buf[..total],
        ))
        .map_err(|e| VisionError::Backend(format!("ONNX input tensor creation failed: {e}")))?;

        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| VisionError::Backend(format!("ONNX inference failed: {e}")))?;
        if outputs.len() == 0 {
            return Err(VisionError::Backend(
                "ONNX model produced zero output tensors.".into(),
            ));
        }

        // Dual-output D-FINE / AetherUI graph (`logits [1, Q, C]` + `pred_boxes [1, Q, 4]`).
        let has_dfine_outputs = outputs.len() >= 2
            && (outputs.get("logits").is_some()
                || outputs.get("pred_logits").is_some()
                || is_aether_slot);
        if has_dfine_outputs {
            let logits_val = outputs
                .get("logits")
                .or_else(|| outputs.get("pred_logits"))
                .unwrap_or(&outputs[0]);
            let boxes_val = outputs
                .get("pred_boxes")
                .or_else(|| outputs.get("boxes"))
                .unwrap_or(&outputs[1]);
            let (l_shape, l_data) = logits_val.try_extract_tensor::<f32>().map_err(|e| {
                VisionError::Backend(format!("failed to extract AetherUI logits tensor: {e}"))
            })?;
            let (b_shape, b_data) = boxes_val.try_extract_tensor::<f32>().map_err(|e| {
                VisionError::Backend(format!("failed to extract AetherUI pred_boxes tensor: {e}"))
            })?;
            if l_shape.len() == 3 && b_shape.len() == 3 && b_shape[2] == 4 {
                let num_queries = l_shape[1].max(0) as usize;
                let num_classes = l_shape[2].max(0) as usize;
                let min_conf = conf_override
                    .unwrap_or_else(|| resolve_aether_ui_min_conf(num_classes, is_aether_slot));
                let resized_w = ((letterbox.orig_width as f32 * letterbox.scale).round() as u32)
                    .clamp(1, target_w);
                let resized_h = ((letterbox.orig_height as f32 * letterbox.scale).round() as u32)
                    .clamp(1, target_h);
                let scale_x = resized_w as f32 / letterbox.orig_width.max(1) as f32;
                let scale_y = resized_h as f32 / letterbox.orig_height.max(1) as f32;
                let dets = decode_dfine_outputs_with_roles_xy(
                    l_data,
                    num_queries,
                    num_classes,
                    b_data,
                    target_w as f32,
                    target_h as f32,
                    letterbox.pad_x,
                    letterbox.pad_y,
                    scale_x,
                    scale_y,
                    letterbox.orig_width,
                    letterbox.orig_height,
                    min_conf,
                );
                let raw_snap = meta_opt.map(|(model_name, sha_prefix)| {
                    let raw_tail_conf = DEFAULT_VISION_RAW_TAIL_CONF.min(min_conf);
                    let aether_boxes = decode_dfine_raw_tail_xy(
                        l_data,
                        num_queries,
                        num_classes,
                        b_data,
                        target_w as f32,
                        target_h as f32,
                        letterbox.pad_x,
                        letterbox.pad_y,
                        scale_x,
                        scale_y,
                        letterbox.orig_width,
                        letterbox.orig_height,
                        raw_tail_conf,
                        DEFAULT_VISION_RAW_MAX_BOXES,
                    );
                    VisionRawSnapshot {
                        detector_model: Some(model_name),
                        detector_sha256_prefix: sha_prefix,
                        conf_threshold: Some(min_conf),
                        raw_tail_conf: Some(raw_tail_conf),
                        input_canvas: Some([target_w, target_h]),
                        ocr_backend: "none".to_string(),
                        aether_boxes,
                        ocr_boxes: Vec::new(),
                    }
                });
                let use_semantic = is_omega_slot || num_classes == UI_SEMANTIC_ROLES_10.len();
                let sanitized = if use_semantic {
                    sanitize_aether_detections_for_frame(
                        &dets,
                        letterbox.orig_width,
                        letterbox.orig_height,
                    )
                } else {
                    dets
                };
                return Ok((
                    aether_detections_to_ui_elements(&sanitized, use_semantic),
                    raw_snap,
                ));
            }
        }

        // Single-output YOLO graph (supports 2D/3D/4D layouts).
        let (out_shape, out_data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| {
            VisionError::Backend(format!("failed to extract f32 output tensor: {e}"))
        })?;
        let mut dims = Vec::with_capacity(out_shape.len());
        for &d in out_shape.iter() {
            if d < 0 {
                return Err(VisionError::Backend(format!(
                    "ONNX output tensor contains negative dimension: {d}"
                )));
            }
            dims.push(d as usize);
        }

        let conf = conf_override.unwrap_or(DEFAULT_YOLO_CONF_THRESHOLD);
        let detections = decode_yolo_detections(out_data, &dims, letterbox, conf, iou_threshold)?;
        let raw_snap = meta_opt.map(|(model_name, sha_prefix)| VisionRawSnapshot {
            detector_model: Some(model_name),
            detector_sha256_prefix: sha_prefix,
            conf_threshold: Some(conf),
            raw_tail_conf: Some(conf),
            input_canvas: Some([target_w, target_h]),
            ocr_backend: "none".to_string(),
            aether_boxes: detections
                .iter()
                .take(DEFAULT_VISION_RAW_MAX_BOXES)
                .map(|d| RawAetherBox {
                    bounds: d.bounds,
                    confidence: (d.confidence * 10_000.0).round() / 10_000.0,
                    role: "button".to_string(),
                    role_confidence: (d.confidence * 10_000.0).round() / 10_000.0,
                    role_probs: Vec::new(),
                })
                .collect(),
            ocr_boxes: Vec::new(),
        });
        Ok((detections_to_ui_elements(&detections), raw_snap))
    }
}

/// Standalone pre-fusion AetherUI detector pass (zero OCR) for opt-in async dual capture.
pub fn detect_aether_ui_raw_only_rgb(
    rgb: &RgbImage,
    model_dir: Option<&Path>,
    prefer_semantic_roles: bool,
) -> VisionResult<Option<VisionRawSnapshot>> {
    detect_onnx_icons_from_rgb_routed_with_raw(
        rgb,
        model_dir,
        prefer_semantic_roles,
        None,
        DEFAULT_YOLO_IOU_THRESHOLD,
        true,
    )
    .map(|(_, raw)| raw)
}

/// Run ONNX icon/UI detection with AX-aware dual-slot routing on PNG bytes.
pub fn detect_onnx_icons_routed(
    png_bytes: &[u8],
    model_dir: Option<&Path>,
    prefer_semantic_roles: bool,
) -> VisionResult<Vec<UiElement>> {
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (png_bytes, model_dir, prefer_semantic_roles);
        Err(VisionError::OcrUnavailable(
            "ONNX vision requires compiling with --features onnx".into(),
        ))
    }

    #[cfg(feature = "onnx")]
    {
        if resolve_icon_detector_file(model_dir, prefer_semantic_roles).is_none() {
            let dir = resolve_model_dir(model_dir);
            return Err(VisionError::OcrUnavailable(format!(
                "ONNX UI/icon model not found in {}",
                dir.display()
            )));
        }
        let rgb = image::load_from_memory(png_bytes)?.to_rgb8();
        detect_onnx_icons_from_rgb_routed(
            &rgb,
            model_dir,
            prefer_semantic_roles,
            None,
            DEFAULT_YOLO_IOU_THRESHOLD,
        )
    }
}

/// Run ONNX icon detection with explicit confidence and NMS IoU thresholds.
///
/// - When compiled with `--features onnx`, loads the active UI/icon model (`aether_ui_detect.onnx`,
///   `aether_ui_omega_detect.onnx`, or legacy `icon_detect_v3.onnx` / `icon_detect_v3.model.onnx`)
///   from `model_dir` (or `AGENT_ANDROID_MODEL_DIR` / default cache), preprocesses `png_bytes` via
///   [`letterbox_rgb_to_nchw_f32`], executes `ort::session::Session::run`, and decodes detections.
/// - When compiled without `--features onnx`, returns an honest
///   [`VisionError::OcrUnavailable`] error rather than pretending inference ran.
pub fn detect_onnx_icons_with_config(
    png_bytes: &[u8],
    model_dir: Option<&Path>,
    conf_threshold: f32,
    iou_threshold: f32,
) -> VisionResult<Vec<UiElement>> {
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (png_bytes, model_dir, conf_threshold, iou_threshold);
        Err(VisionError::OcrUnavailable(
            "ONNX vision requires compiling with --features onnx".into(),
        ))
    }

    #[cfg(feature = "onnx")]
    {
        if resolve_icon_detector_file(model_dir, false).is_none() {
            let dir = resolve_model_dir(model_dir);
            return Err(VisionError::OcrUnavailable(format!(
                "ONNX icon model not found in {}",
                dir.display()
            )));
        }
        let rgb = image::load_from_memory(png_bytes)?.to_rgb8();
        detect_onnx_icons_from_rgb_routed(
            &rgb,
            model_dir,
            false,
            Some(conf_threshold),
            iou_threshold,
        )
    }
}

/// Run optional ONNX icon detection using default confidence (`0.25`) and IoU (`0.45`) thresholds.
pub fn detect_onnx_icons(
    png_bytes: &[u8],
    model_dir: Option<&Path>,
) -> VisionResult<Vec<UiElement>> {
    detect_onnx_icons_with_config(
        png_bytes,
        model_dir,
        DEFAULT_YOLO_CONF_THRESHOLD,
        DEFAULT_YOLO_IOU_THRESHOLD,
    )
}

/// A pinned, permissively licensed (MIT / Apache-2.0) ONNX model or auxiliary asset that the
/// vision stack can use. Entries are metadata only: nothing in this crate downloads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct VisionModelSpec {
    /// Stable identifier (`icon_detect_v3`, `ppocr_det`, ...).
    pub id: &'static str,
    /// Filename expected inside the model directory (see [`resolve_model_dir`]).
    pub filename: &'static str,
    /// Immutable (commit-pinned) download URL; the downloaded file must be stored as `filename`.
    pub url: &'static str,
    /// Lowercase hex SHA-256 of the file.
    pub sha256: &'static str,
    /// SPDX license identifier of the weights.
    pub license: &'static str,
    /// Approximate download size in MiB.
    pub size_hint_mb: u32,
}

/// Pinned model manifest (all weights are strictly permissive: MIT, Apache-2.0 or BSD-3-Clause).
///
/// - `aether_ui_nano`: `minpeter/aether` `aether-v6-fast.onnx` (Apache-2.0, 20.2 MiB, 1-class dynamic stride-32 UI detector).
/// - `aether_ui_omega`: `minpeter/aether` `aether-v6-omega-s.onnx` (Apache-2.0, 38.4 MiB, 10-role dynamic stride-32 semantic UI detector).
/// - `icon_detect_v3`: legacy OmniParser-v2.0 `icon_detect_v3` (YOLOv9-E, MIT) exported to ONNX.
/// - `ppocr_det` / `ppocr_rec` / `ppocr_dict`: PP-OCRv5 DBNet detector, Korean+English CRNN/SVTR
///   recognizer and its character dictionary (Apache-2.0, via `monkt/paddleocr-onnx`).
/// - `ner_pii`: multilingual PII token-classification model (XLM-RoBERTa, int8, MIT).
/// - `icon_cls_visual`: DINOv2-small ViT-S/14 image encoder (FP32, 224x224 ImageNet-normalized ->
///   `last_hidden_state` `[1, 257, 384]`, CLS token = first 384 floats) used by the lazy 2nd-tier
///   icon classifier, stored as `icon_cls/visual.onnx`. Upstream `facebook/dinov2-small` is
///   Apache-2.0 (`onnx-community/dinov2-small` is the Transformers.js ONNX export of the same
///   weights). This replaces MobileCLIP2, whose Apple ML Research licence is not permissive.
/// - `icon_cls_prototypes`: locally generated `icon_cls/icon_prototypes.json` label-embedding bank
///   (no download source).
pub const VISION_MODEL_MANIFEST: &[VisionModelSpec] = &[
    VisionModelSpec {
        id: "aether_ui_nano",
        filename: AETHER_UI_DETECT_FILENAME,
        url: PINNED_AETHER_FAST_URL,
        sha256: PINNED_AETHER_FAST_SHA256,
        license: "Apache-2.0",
        size_hint_mb: 21,
    },
    VisionModelSpec {
        id: "aether_ui_omega",
        filename: AETHER_UI_OMEGA_FILENAME,
        url: PINNED_AETHER_OMEGA_S_URL,
        sha256: PINNED_AETHER_OMEGA_S_SHA256,
        license: "Apache-2.0",
        size_hint_mb: 39,
    },
    VisionModelSpec {
        id: "icon_detect_v3",
        filename: "icon_detect_v3.onnx",
        url: "https://huggingface.co/truelife2/OmniParser-v2.0-icon_detect_v3-omni/resolve/c273812667fcbc2ea7c36631ab91418a5ae87019/icon_detect_v3.model.onnx",
        sha256: "bae87b7b7f7a78e300ac02549d0c098dc8b07b81817ac08cf832884bc5a374f2",
        license: "MIT",
        size_hint_mb: 222,
    },
    VisionModelSpec {
        id: "ppocr_det",
        filename: "ppocr_det.onnx",
        url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/detection/v5/det.onnx",
        sha256: "61824840edf6e74581898930b8091b1b2318f4b2705a2e8a40ad3de7ac480133",
        license: "Apache-2.0",
        size_hint_mb: 84,
    },
    VisionModelSpec {
        id: "ppocr_rec",
        filename: "ppocr_rec.onnx",
        url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/rec.onnx",
        sha256: "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa",
        license: "Apache-2.0",
        size_hint_mb: 13,
    },
    VisionModelSpec {
        id: "ppocr_dict",
        filename: "ppocr_dict.txt",
        url: "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/dict.txt",
        sha256: "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7",
        license: "Apache-2.0",
        size_hint_mb: 1,
    },
    VisionModelSpec {
        id: "ner_pii",
        filename: "ner_pii.onnx",
        url: "https://huggingface.co/onnx-community/multilang-pii-ner-ONNX/resolve/730c579658f8258600cc8a069b2fad1615289201/onnx/model_int8.onnx",
        sha256: "1d02f3829ad90d95dea5e64d35f5528f96d7b223c1e056a96075c6229a484356",
        license: "MIT",
        size_hint_mb: 266,
    },
    VisionModelSpec {
        id: "ner_pii_tokenizer",
        filename: "tokenizer.json",
        url: "https://huggingface.co/onnx-community/multilang-pii-ner-ONNX/resolve/730c579658f8258600cc8a069b2fad1615289201/tokenizer.json",
        sha256: "8373f9cd3d27591e1924426bcc1c8799bc5a9affc4fc857982c5d66668dd1f41",
        license: "MIT",
        size_hint_mb: 17,
    },
    VisionModelSpec {
        id: "icon_cls_visual",
        filename: "icon_cls/visual.onnx",
        url: "https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx",
        sha256: "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
        license: "Apache-2.0",
        size_hint_mb: 85,
    },
    VisionModelSpec {
        id: "icon_cls_prototypes",
        filename: "icon_cls/icon_prototypes.json",
        url: "",
        sha256: "",
        license: "MIT",
        size_hint_mb: 1,
    },
];

/// SPDX identifiers accepted for [`VISION_MODEL_MANIFEST`] entries. Research-only, non-commercial
/// and copyleft weights (Apple ML Research, CC-BY-NC, GPL, AGPL, ...) must never be added.
pub const PERMISSIVE_LICENSE_ALLOWLIST: [&str; 3] = ["MIT", "Apache-2.0", "BSD-3-Clause"];

/// Download tier for `setup vision --download --tier <core|full>` and `models download`.
///
/// - [`VisionModelTier::Core`]: Lightweight core perception pack (~119 MiB):
///   `aether_ui_nano` (`aether-v6-fast.onnx`, 20.2 MiB) + PP-OCRv5 `ppocr_det` / `ppocr_rec` / `ppocr_dict` (98 MiB).
/// - [`VisionModelTier::Full`]: Complete vision pack: Core + `aether_ui_omega` (`aether-v6-omega-s.onnx`, 38.4 MiB) +
///   `icon_cls_visual` DINOv2-small (85 MB) + `ner_pii` / `ner_pii_tokenizer` (283 MB)
///   (legacy `icon_detect_v3` is omitted from fresh downloads when AetherUI is used, unless
///   already cached locally).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionModelTier {
    Core,
    #[default]
    Full,
}

impl VisionModelTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Full => "full",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "core" | "minimal" | "lite" => Some(Self::Core),
            "full" | "all" => Some(Self::Full),
            _ => None,
        }
    }
}

impl std::str::FromStr for VisionModelTier {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
            .ok_or_else(|| format!("Unsupported vision model tier '{s}' (expected core|full)."))
    }
}

impl VisionModelTier {
    /// Return `true` when `spec` belongs to this download tier.
    pub fn includes(self, spec: &VisionModelSpec) -> bool {
        if spec.url.is_empty() || spec.sha256.is_empty() {
            return false;
        }
        match self {
            Self::Core => matches!(
                spec.id,
                "aether_ui_nano" | "ppocr_det" | "ppocr_rec" | "ppocr_dict"
            ),
            Self::Full => matches!(
                spec.id,
                "aether_ui_nano"
                    | "aether_ui_omega"
                    | "ppocr_det"
                    | "ppocr_rec"
                    | "ppocr_dict"
                    | "ner_pii"
                    | "ner_pii_tokenizer"
                    | "icon_cls_visual"
            ),
        }
    }

    /// Approximate total download size in MiB for this tier.
    pub fn total_size_hint_mb(self) -> u32 {
        VISION_MODEL_MANIFEST
            .iter()
            .filter(|m| self.includes(m))
            .map(|m| m.size_hint_mb)
            .sum()
    }
}

/// Return manifest entries belonging to `tier`.
pub fn vision_models_for_tier(tier: VisionModelTier) -> Vec<&'static VisionModelSpec> {
    VISION_MODEL_MANIFEST
        .iter()
        .filter(|m| tier.includes(m))
        .collect()
}

/// Look up a manifest entry by [`VisionModelSpec::id`].
pub fn vision_model_spec(id: &str) -> Option<&'static VisionModelSpec> {
    VISION_MODEL_MANIFEST.iter().find(|m| m.id == id)
}

/// On-disk presence of one manifest entry (see [`check_installed_models`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct InstalledModelStatus {
    pub id: &'static str,
    pub filename: &'static str,
    pub path: PathBuf,
    pub installed: bool,
    pub size_bytes: Option<u64>,
}

/// Report which manifest models exist inside `model_dir` (or the default model dir).
/// Presence only: no hashing and no network access.
pub fn check_installed_models(model_dir: Option<&Path>) -> Vec<InstalledModelStatus> {
    let dir = resolve_model_dir(model_dir);
    VISION_MODEL_MANIFEST
        .iter()
        .map(|spec| {
            let path = dir.join(spec.filename);
            let meta = std::fs::metadata(&path).ok().filter(|m| m.is_file());
            InstalledModelStatus {
                id: spec.id,
                filename: spec.filename,
                path,
                installed: meta.is_some(),
                size_bytes: meta.map(|m| m.len()),
            }
        })
        .collect()
}

/// Verify an installed manifest model against its pinned SHA-256 (reads the whole file).
pub fn verify_installed_model(spec: &VisionModelSpec, model_dir: Option<&Path>) -> bool {
    verify_model_sha256(
        &resolve_model_dir(model_dir).join(spec.filename),
        spec.sha256,
    )
}

fn all_installed(ids: &[&str], model_dir: Option<&Path>) -> bool {
    let status = check_installed_models(model_dir);
    ids.iter()
        .all(|id| status.iter().any(|s| s.id == *id && s.installed))
}

/// `true` when the PP-OCR detector, recognizer and dictionary are all present on disk.
pub fn onnx_ocr_models_ready(model_dir: Option<&Path>) -> bool {
    all_installed(&["ppocr_det", "ppocr_rec", "ppocr_dict"], model_dir)
}

/// `true` when any UI/icon detector (`aether_ui_detect.onnx`, `aether_ui_omega_detect.onnx`,
/// `icon_detect_v3.onnx`, or `icon_detect_v3.model.onnx`) is present on disk.
pub fn onnx_icon_models_ready(model_dir: Option<&Path>) -> bool {
    active_icon_detector_file(model_dir).is_some()
}

#[cfg(test)]
mod manifest_tests {
    use super::*;

    #[test]
    fn manifest_entries_are_pinned_permissive_and_unique() {
        let ids: Vec<_> = VISION_MODEL_MANIFEST.iter().map(|m| m.id).collect();
        for want in [
            "aether_ui_nano",
            "aether_ui_omega",
            "icon_detect_v3",
            "ppocr_det",
            "ppocr_rec",
            "ner_pii",
            "ner_pii_tokenizer",
            "icon_cls_visual",
            "icon_cls_prototypes",
        ] {
            assert!(ids.contains(&want), "missing {want}");
        }
        let mut seen_files = std::collections::HashSet::new();
        let mut seen_ids = std::collections::HashSet::new();
        for m in VISION_MODEL_MANIFEST {
            assert!(seen_files.insert(m.filename), "duplicate filename");
            assert!(seen_ids.insert(m.id), "duplicate id");
            assert!(
                PERMISSIVE_LICENSE_ALLOWLIST.contains(&m.license),
                "{} has non-permissive license {:?}",
                m.id,
                m.license
            );
            if m.url.is_empty() {
                // Locally generated asset: no download source and nothing to verify.
                assert!(m.sha256.is_empty(), "{} local asset has sha256", m.id);
                assert_eq!(m.id, "icon_cls_prototypes");
                continue;
            }
            assert_eq!(m.sha256.len(), 64);
            assert!(
                m.sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "{} sha256 must be lowercase hex",
                m.id
            );
            assert!(m.url.starts_with("https://huggingface.co/"));
            let pinned = m.url.split("/resolve/").nth(1).unwrap_or("");
            let commit = pinned.split('/').next().unwrap_or("");
            assert_eq!(commit.len(), 40, "{} URL must pin a commit", m.id);
            assert!(commit.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(m.size_hint_mb >= 1);
        }
        assert_eq!(
            vision_model_spec("icon_detect_v3").unwrap().filename,
            DEFAULT_ONNX_MODEL_FILENAME
        );
        assert!(vision_model_spec("nope").is_none());
    }

    #[test]
    fn every_manifest_license_is_strictly_permissive() {
        assert_eq!(
            PERMISSIVE_LICENSE_ALLOWLIST,
            ["MIT", "Apache-2.0", "BSD-3-Clause"]
        );
        for m in VISION_MODEL_MANIFEST {
            assert!(
                PERMISSIVE_LICENSE_ALLOWLIST.contains(&m.license),
                "{} license {:?} is not in the permissive allowlist",
                m.id,
                m.license
            );
            let lower = format!("{} {}", m.license, m.url).to_ascii_lowercase();
            for banned in ["apple", "amlr", "mobileclip", "gpl", "-nc", "research"] {
                assert!(!lower.contains(banned), "{}: banned marker {banned}", m.id);
            }
        }
    }

    #[test]
    fn icon_encoder_is_apache_dinov2_small() {
        let spec = vision_model_spec("icon_cls_visual").unwrap();
        assert_eq!(spec.license, "Apache-2.0");
        assert!(spec.url.contains("onnx-community/dinov2-small"));
        assert_eq!(spec.filename, "icon_cls/visual.onnx");
    }

    #[test]
    fn check_installed_models_reports_presence_without_network() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            check_installed_models(Some(dir.path()))
                .iter()
                .all(|s| !s.installed && s.size_bytes.is_none())
        );
        assert!(!onnx_ocr_models_ready(Some(dir.path())));
        assert!(!onnx_icon_models_ready(Some(dir.path())));

        for name in ["ppocr_det.onnx", "ppocr_rec.onnx", "ppocr_dict.txt"] {
            std::fs::write(dir.path().join(name), b"stub").unwrap();
        }
        // A directory with a manifest filename must not count as installed.
        std::fs::create_dir(dir.path().join("icon_detect_v3.onnx")).unwrap();
        let status = check_installed_models(Some(dir.path()));
        let det = status.iter().find(|s| s.id == "ppocr_det").unwrap();
        assert!(det.installed);
        assert_eq!(det.size_bytes, Some(4));
        assert!(onnx_ocr_models_ready(Some(dir.path())));
        assert!(!onnx_icon_models_ready(Some(dir.path())));

        let spec = vision_model_spec("ppocr_det").unwrap();
        assert!(!verify_installed_model(spec, Some(dir.path())));
    }

    #[test]
    fn discover_ort_dylib_candidates_prefers_newest_versioned_so() {
        let dir = tempfile::tempdir().unwrap();
        #[cfg(target_os = "linux")]
        {
            std::fs::write(dir.path().join("libonnxruntime.so.1.18.0"), b"").unwrap();
            std::fs::write(dir.path().join("libonnxruntime.so.1.23.2"), b"").unwrap();
            std::fs::write(dir.path().join("libonnxruntime.so.1.23"), b"").unwrap();
            let cands = discover_ort_dylib_candidates_in_dirs(&[dir.path().to_path_buf()]);
            assert!(
                cands[0].ends_with("libonnxruntime.so.1.23.2"),
                "expected newest version first, got {cands:?}"
            );
            assert!(
                cands.iter().any(|c| c == "libonnxruntime.so"),
                "expected default fallback in {cands:?}"
            );
        }
        #[cfg(not(target_os = "linux"))]
        {
            let cands = discover_ort_dylib_candidates_in_dirs(&[dir.path().to_path_buf()]);
            assert!(!cands.is_empty());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn letterbox_preserves_aspect_ratio_pads_with_114_and_produces_nchw() {
        // 1080x2160 portrait image -> into 640x640: scale = 640/2160, resized = 320x640, pad_x = 160, pad_y = 0
        let mut img = RgbImage::from_pixel(100, 200, Rgb([255, 128, 0]));
        img.put_pixel(0, 0, Rgb([255, 0, 0]));
        let (buf, info) = letterbox_rgb_to_nchw_f32(&img, 640, 640).unwrap();

        assert_eq!(buf.len(), 3 * 640 * 640);
        assert_eq!(info.orig_width, 100);
        assert_eq!(info.orig_height, 200);
        assert!((info.scale - 3.2).abs() < 1e-5);
        assert_eq!(info.pad_x, 160.0);
        assert_eq!(info.pad_y, 0.0);

        // Left letterbox border (x=10, y=10) must be 114/255 across all 3 channels.
        let plane = 640 * 640;
        let pad_idx = 10 * 640 + 10;
        assert!((buf[pad_idx] - LETTERBOX_PAD_VALUE).abs() < 1e-6);
        assert!((buf[plane + pad_idx] - LETTERBOX_PAD_VALUE).abs() < 1e-6);
        assert!((buf[2 * plane + pad_idx] - LETTERBOX_PAD_VALUE).abs() < 1e-6);

        // Center of the resized image (x=320, y=320) must be R=1.0, G≈0.502, B=0.0.
        let mid_idx = 320 * 640 + 320;
        assert!((buf[mid_idx] - 1.0).abs() < 0.01);
        assert!((buf[plane + mid_idx] - (128.0 / 255.0)).abs() < 0.01);
        assert!(buf[2 * plane + mid_idx].abs() < 0.01);
    }

    #[test]
    fn decode_channels_first_1_5_n_recovers_exact_boxes_and_applies_nms() {
        // Original image 1000x2000 letterboxed to 640x640 -> scale = 0.32, pad_x = 160, pad_y = 0.
        let lb = LetterboxInfo {
            orig_width: 1000,
            orig_height: 2000,
            target_width: 640,
            target_height: 640,
            scale: 0.32,
            pad_x: 160.0,
            pad_y: 0.0,
        };
        // Ground-truth box A in orig coords: x=100..300, y=400..600 (cx=200, cy=500, w=200, h=200)
        // In letterboxed 640x640 space: cx = 200*0.32 + 160 = 224, cy = 500*0.32 = 160, w = 64, h = 64
        // Duplicate box A2 slightly shifted (high IoU > 0.45) with lower score -> must be suppressed by NMS!
        // Ground-truth box B in orig coords: x=600..800, y=1000..1200 -> cx=384, cy=352, w=64, h=64
        // Low-confidence box C (score 0.10 < 0.25) -> must be filtered out!
        // Shape [1, 5, 4] (channels-first)
        let data = vec![
            // cx
            224.0, 226.0, 384.0, 300.0, // cy
            160.0, 162.0, 352.0, 300.0, // w
            64.0, 64.0, 64.0, 50.0, // h
            64.0, 64.0, 64.0, 50.0, // score (class 0)
            0.92, 0.78, 0.85, 0.10,
        ];

        let dets = decode_yolo_detections(&data, &[1, 5, 4], lb, 0.25, 0.45).unwrap();
        assert_eq!(dets.len(), 2);

        // Ordered by descending confidence: A (0.92), then B (0.85)
        assert_eq!(dets[0].bounds, BBox::new(100, 400, 200, 200));
        assert_eq!(dets[0].class_id, 0);
        assert!((dets[0].confidence - 0.92).abs() < 1e-6);

        assert_eq!(dets[1].bounds, BBox::new(600, 1000, 200, 200));
        assert!((dets[1].confidence - 0.85).abs() < 1e-6);

        let elems = detections_to_ui_elements(&dets);
        assert_eq!(elems.len(), 2);
        assert_eq!(elems[0].element_ref, "@e1");
        assert_eq!(elems[0].source, "onnx");
        assert_eq!(elems[0].role, "icon");
        assert_eq!(elems[0].center, (200, 500));
        assert_eq!(elems[1].element_ref, "@e2");
        assert_eq!(elems[1].center, (700, 1100));
    }

    #[test]
    fn decode_channels_last_1_n_4_plus_c_handles_multiclass_and_raw_logits() {
        let lb = LetterboxInfo {
            orig_width: 640,
            orig_height: 640,
            target_width: 640,
            target_height: 640,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        // Shape [1, 3, 6] => N=3 predictions, 4 box coords + 2 classes (channels-last), raw logits!
        // Pred 0: box (100, 100, 80, 60), logits [-2.0, 3.0] => class 1, sigmoid(3.0) ≈ 0.9526
        // Pred 1: overlapping box (104, 102, 80, 60), logits [2.0, -1.0] => class 0, sigmoid(2.0) ≈ 0.8808 -> suppressed by class-agnostic NMS!
        // Pred 2: distant box (450, 450, 100, 100), logits [1.5, -0.5] => class 0, sigmoid(1.5) ≈ 0.8176
        let data = vec![
            100.0, 100.0, 80.0, 60.0, -2.0, 3.0, // pred 0
            104.0, 102.0, 80.0, 60.0, 2.0, -1.0, // pred 1
            450.0, 450.0, 100.0, 100.0, 1.5, -0.5, // pred 2
        ];

        let dets = decode_yolo_detections(&data, &[1, 3, 6], lb, 0.5, 0.45).unwrap();
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].bounds, BBox::new(60, 70, 80, 60));
        assert_eq!(dets[0].class_id, 1);
        assert!((dets[0].confidence - sigmoid(3.0)).abs() < 1e-5);

        assert_eq!(dets[1].bounds, BBox::new(400, 400, 100, 100));
        assert_eq!(dets[1].class_id, 0);
        assert!((dets[1].confidence - sigmoid(1.5)).abs() < 1e-5);
    }

    #[test]
    fn decode_handles_large_n_channels_last_and_normalized_coords() {
        let lb = LetterboxInfo {
            orig_width: 800,
            orig_height: 800,
            target_width: 640,
            target_height: 640,
            scale: 0.8,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        // Shape [1, 8, 5] => N=8 > C=5 => channels-last, normalized coords [0, 1]
        let mut data = vec![0.0f32; 8 * 5];
        // Pred 5: cx=0.5, cy=0.5, w=0.25, h=0.25, score=0.9 -> target (320, 320, 160, 160) -> orig (400, 400, 200, 200) -> [300, 300, 200, 200]
        let base = 5 * 5;
        data[base] = 0.5;
        data[base + 1] = 0.5;
        data[base + 2] = 0.25;
        data[base + 3] = 0.25;
        data[base + 4] = 0.9;

        let dets = decode_yolo_detections(&data, &[1, 8, 5], lb, 0.25, 0.45).unwrap();
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].bounds, BBox::new(300, 300, 200, 200));
    }

    #[test]
    fn detect_onnx_icons_reports_honest_unavailable_error() {
        let dir = tempfile::tempdir().unwrap();
        let err = detect_onnx_icons(&[], Some(dir.path())).unwrap_err();
        match err {
            VisionError::OcrUnavailable(msg) => {
                if onnx_compiled() {
                    assert!(msg.contains("not found"), "unexpected msg: {msg}");
                } else {
                    assert!(msg.contains("--features onnx"), "unexpected msg: {msg}");
                }
            }
            other => panic!("expected VisionError::OcrUnavailable, got {other:?}"),
        }
    }

    #[test]
    fn verify_model_sha256_validates_exact_digest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, b"synthetic-onnx-payload").unwrap();
        let mut h = Sha256::new();
        h.update(b"synthetic-onnx-payload");
        let hex = hex_lower(h.finalize().as_slice());
        assert!(verify_model_sha256(&path, &hex));
        assert!(!verify_model_sha256(&path, "0000"));
    }

    #[test]
    fn mean_luma_and_dark_mode_lift() {
        let black = RgbImage::from_pixel(8, 8, Rgb([0, 0, 0]));
        let white = RgbImage::from_pixel(8, 8, Rgb([255, 255, 255]));
        assert!(compute_mean_luma(&black) < 0.01);
        assert!((compute_mean_luma(&white) - 255.0).abs() < 0.01);
        assert_eq!(compute_mean_luma(&RgbImage::new(0, 0)), 255.0);
        let green = RgbImage::from_pixel(2, 2, Rgb([0, 255, 0]));
        assert!((compute_mean_luma(&green) - 149.685).abs() < 0.01);

        // Light images are borrowed untouched.
        assert!(matches!(
            apply_dark_mode_gamma_lift(&white),
            Cow::Borrowed(_)
        ));
        let at_threshold = RgbImage::from_pixel(4, 4, Rgb([86, 86, 86]));
        assert!(matches!(
            apply_dark_mode_gamma_lift(&at_threshold),
            Cow::Borrowed(_)
        ));

        // Dark images are brightened with gamma 0.6; black and white endpoints are fixed.
        let dark = RgbImage::from_pixel(4, 4, Rgb([40, 40, 40]));
        assert!(compute_mean_luma(&dark) < DARK_MODE_LUMA_THRESHOLD);
        let lifted = apply_dark_mode_gamma_lift(&dark);
        assert!(matches!(lifted, Cow::Owned(_)));
        let expected = ((40.0f32 / 255.0).powf(0.6) * 255.0).round() as u8;
        assert_eq!(lifted.get_pixel(0, 0).0, [expected; 3]);
        assert!(expected > 40 + 30);
        assert!(compute_mean_luma(&lifted) > compute_mean_luma(&dark));
        let lut = dark_mode_gamma_lut();
        assert_eq!((lut[0], lut[255]), (0, 255));
        assert!(lut.windows(2).all(|w| w[0] <= w[1]), "monotonic");
        assert!(std::ptr::eq(lut, dark_mode_gamma_lut()), "cached");
    }

    #[test]
    fn decode_yolo_handles_4d_singleton_and_spatial_tensors() {
        let lb = LetterboxInfo {
            orig_width: 640,
            orig_height: 640,
            target_width: 640,
            target_height: 640,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        // 4D singleton `[1, 1, N=2, C=5]` (channels-last)
        let data_cl = vec![
            120.0, 140.0, 40.0, 40.0, 0.91, // pred 0
            300.0, 320.0, 60.0, 50.0, 0.82, // pred 1
        ];
        let dets = decode_yolo_detections(&data_cl, &[1, 1, 2, 5], lb, 0.25, 0.45).unwrap();
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].bounds, BBox::new(100, 120, 40, 40));
        assert_eq!(dets[1].bounds, BBox::new(270, 295, 60, 50));

        // 4D spatial NCHW `[1, C=5, H=2, W=3]` => 6 predictions
        let mut data_nchw = vec![0.0f32; 5 * 6];
        // Pred index 4 (y=1, x=1): cx=200, cy=250, w=80, h=60, conf=0.88
        data_nchw[4] = 200.0;
        data_nchw[6 + 4] = 250.0;
        data_nchw[12 + 4] = 80.0;
        data_nchw[18 + 4] = 60.0;
        data_nchw[24 + 4] = 0.88;
        let dets_nchw = decode_yolo_detections(&data_nchw, &[1, 5, 2, 3], lb, 0.25, 0.45).unwrap();
        assert_eq!(dets_nchw.len(), 1);
        assert_eq!(dets_nchw[0].bounds, BBox::new(160, 220, 80, 60));

        // 4D spatial NHWC `[1, H=2, W=2, C=5]` => 4 predictions
        let mut data_nhwc = vec![0.0f32; 4 * 5];
        let base = 2 * 5;
        data_nhwc[base] = 400.0;
        data_nhwc[base + 1] = 300.0;
        data_nhwc[base + 2] = 100.0;
        data_nhwc[base + 3] = 80.0;
        data_nhwc[base + 4] = 0.95;
        let dets_nhwc = decode_yolo_detections(&data_nhwc, &[1, 2, 2, 5], lb, 0.25, 0.45).unwrap();
        assert_eq!(dets_nhwc.len(), 1);
        assert_eq!(dets_nhwc[0].bounds, BBox::new(350, 260, 100, 80));

        // Zero batch returns empty without error
        assert!(
            decode_yolo_detections(&[], &[0, 5, 10], lb, 0.25, 0.45)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn aether_dual_slot_routing_and_legacy_fallback() {
        assert_eq!(
            select_aether_detector_slot(true, true, false),
            Some("aether-ui")
        );
        assert_eq!(
            select_aether_detector_slot(true, true, true),
            Some("aether-ui-omega")
        );
        assert_eq!(
            select_aether_detector_slot(false, true, false),
            Some("aether-ui-omega")
        );
        assert_eq!(
            select_aether_detector_slot(true, false, true),
            Some("aether-ui")
        );
        assert_eq!(select_aether_detector_slot(false, false, true), None);

        let dir = tempfile::tempdir().unwrap();
        assert!(!aether_auto_routing_ready(Some(dir.path())));
        assert!(!onnx_icon_models_ready(Some(dir.path())));

        // Legacy alt OmniParser filename works as fallback
        std::fs::write(dir.path().join(LEGACY_OMNIPARSER_ALT_FILENAME), b"legacy").unwrap();
        assert!(onnx_icon_models_ready(Some(dir.path())));
        let (p, is_aether, is_omega) = resolve_icon_detector_file(Some(dir.path()), true).unwrap();
        assert!(p.ends_with(LEGACY_OMNIPARSER_ALT_FILENAME));
        assert!(!is_aether && !is_omega);

        // Installing AetherUI primary + omega overrides legacy and enables AX-aware dual-slot routing
        std::fs::write(dir.path().join(AETHER_UI_DETECT_FILENAME), b"nano").unwrap();
        std::fs::write(dir.path().join(AETHER_UI_OMEGA_FILENAME), b"omega").unwrap();
        assert!(aether_auto_routing_ready(Some(dir.path())));

        let (p_fast, is_a1, is_o1) = resolve_icon_detector_file(Some(dir.path()), false).unwrap();
        assert!(p_fast.ends_with(AETHER_UI_DETECT_FILENAME));
        assert!(is_a1 && !is_o1);

        let (p_sem, is_a2, is_o2) = resolve_icon_detector_file(Some(dir.path()), true).unwrap();
        assert!(p_sem.ends_with(AETHER_UI_OMEGA_FILENAME));
        assert!(is_a2 && is_o2);
    }

    #[test]
    fn aether_dfine_decode_concentric_dedup_and_omega_role_promotion() {
        // 10-role Omega: query 0 = generic button (logit 1.4 -> ~0.802) + switch (logit 1.15 -> ~0.759, within 0.08 -> promoted to switch!)
        // query 1 = concentric slightly larger button on same icon -> suppressed by dedup
        // query 2 = distinct small icon_button inside a large list_row -> both preserved!
        let mut logits = vec![-10.0f32; 4 * 10];
        // q0: button=1.4, switch(idx 4)=1.15
        logits[0] = 1.4;
        logits[4] = 1.15;
        // q1: concentric button duplicate over q0
        logits[10] = 0.9;
        // q2: large list_row (idx 6)
        logits[20 + 6] = 2.0;
        // q3: small icon_button (idx 1) nested inside q2
        logits[30 + 1] = 1.8;

        let pred_boxes: Vec<f32> = vec![
            0.5, 0.2, 0.10, 0.06, // q0: 64x38.4 at (288,109) in 640x640
            0.5, 0.2, 0.12, 0.07, // q1: concentric duplicate (area ratio ~1.4 <= 2.4)
            0.5, 0.6, 0.80, 0.15, // q2: large list_row
            0.8, 0.6, 0.08, 0.08, // q3: distinct nested icon_button inside q2
        ];

        let dets = decode_dfine_outputs_with_roles(
            &logits,
            4,
            10,
            &pred_boxes,
            640.0,
            0.0,
            0.0,
            1.0,
            640,
            640,
            0.48,
        );
        assert_eq!(
            dets.len(),
            3,
            "concentric duplicate suppressed, nested child kept: {dets:?}"
        );
        assert!(
            dets.iter().any(|(_, _, r)| *r == "switch"),
            "Omega role promoted: {dets:?}"
        );
        assert!(dets.iter().any(|(_, _, r)| *r == "list_row"));
        assert!(dets.iter().any(|(_, _, r)| *r == "icon_button"));

        let elems = aether_detections_to_ui_elements(&dets, true);
        assert_eq!(elems.len(), 3);
        assert!(elems.iter().all(|e| e.source == "onnx"));
        assert!(
            elems
                .iter()
                .all(|e| e.confidence.is_some_and(|c| (0.0..=1.0).contains(&c)))
        );
        assert!(elems.iter().any(|e| e.role == "switch"));
    }

    #[test]
    fn vision_model_tier_core_vs_full_manifests() {
        assert_eq!(VisionModelTier::parse("core"), Some(VisionModelTier::Core));
        assert_eq!(VisionModelTier::parse("full"), Some(VisionModelTier::Full));
        assert_eq!(VisionModelTier::parse("unknown"), None);

        let core = vision_models_for_tier(VisionModelTier::Core);
        let core_ids: Vec<&str> = core.iter().map(|m| m.id).collect();
        assert_eq!(
            core_ids,
            vec!["aether_ui_nano", "ppocr_det", "ppocr_rec", "ppocr_dict"]
        );
        assert_eq!(VisionModelTier::Core.total_size_hint_mb(), 119);

        let full = vision_models_for_tier(VisionModelTier::Full);
        let full_ids: Vec<&str> = full.iter().map(|m| m.id).collect();
        assert!(full_ids.contains(&"aether_ui_nano"));
        assert!(full_ids.contains(&"aether_ui_omega"));
        assert!(full_ids.contains(&"icon_cls_visual"));
        assert!(full_ids.contains(&"ner_pii"));
        assert!(!full_ids.contains(&"icon_detect_v3"));
        assert!(!full_ids.contains(&"icon_cls_prototypes"));
        assert!(VisionModelTier::Full.total_size_hint_mb() > 119);
    }

    #[test]
    fn reclassifies_isolated_false_positive_keyboard_keys_and_preserves_keyboard_cluster() {
        let isolated = vec![
            (BBox::new(32, 240, 260, 72), 0.82, "keyboard_key"),
            (BBox::new(40, 1580, 980, 110), 0.78, "keyboard_key"),
            (BBox::new(960, 240, 68, 68), 0.80, "keyboard_key"),
        ];
        let fixed = sanitize_aether_detections_for_frame(&isolated, 1080, 2400);
        assert_eq!(fixed[0].2, "button");
        assert_eq!(fixed[1].2, "list_row");
        assert_eq!(fixed[2].2, "icon_button");

        let real_kb = vec![
            (BBox::new(20, 1680, 88, 110), 0.90, "keyboard_key"),
            (BBox::new(120, 1680, 88, 110), 0.90, "keyboard_key"),
            (BBox::new(220, 1680, 88, 110), 0.90, "keyboard_key"),
            (BBox::new(320, 1680, 88, 110), 0.90, "keyboard_key"),
            (BBox::new(260, 2120, 520, 110), 0.88, "keyboard_key"),
        ];
        let kept = sanitize_aether_detections_for_frame(&real_kb, 1080, 2400);
        assert!(kept.iter().all(|(_, _, r)| *r == "keyboard_key"));
    }

    #[test]
    fn decode_dfine_raw_tail_xy_and_appearance_from_luma() {
        let mut logits = vec![-5.0f32; 3 * 10];
        logits[0] = 2.4;
        logits[1] = 0.9;
        logits[10 + 4] = -1.1; // sigmoid ~0.25 >= 0.15
        logits[10 + 2] = -2.2;
        for c in 0..10 {
            logits[20 + c] = -4.5; // sigmoid ~0.011 < 0.15
        }
        let boxes = vec![
            0.5f32, 0.5, 0.2, 0.1, // q0
            0.3, 0.3, 0.15, 0.1, // q1
            0.8, 0.8, 0.1, 0.1, // q2
        ];
        let raw = decode_dfine_raw_tail_xy(
            &logits,
            3,
            10,
            &boxes,
            640.0,
            640.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1080,
            2400,
            DEFAULT_VISION_RAW_TAIL_CONF,
            10,
        );
        assert_eq!(raw.len(), 2, "expected 2 boxes above tail conf: {raw:?}");
        assert!(raw[0].confidence > raw[1].confidence);
        assert_eq!(raw[0].role.as_str(), "button");
        assert_eq!(raw[0].role_probs.len(), 2);
        assert!(raw[1].confidence >= DEFAULT_VISION_RAW_TAIL_CONF);

        assert_eq!(appearance_from_luma(24.0), "dark");
        assert_eq!(appearance_from_luma(215.0), "light");
    }

    #[test]
    fn aether_v601_pins_dynamic_canvas_gamma_ramp_and_lut_packer() {
        assert_eq!(
            PINNED_AETHER_COMMIT,
            "6d785bd75c00d24bce3f78d5762a50cfc4402b57"
        );
        for v in [
            AetherModelVariant::NanoV1,
            AetherModelVariant::FastV5,
            AetherModelVariant::MV5,
            AetherModelVariant::SV1,
            AetherModelVariant::ProV2,
            AetherModelVariant::OmegaSV2,
            AetherModelVariant::OmegaProV1,
        ] {
            assert!(v.pinned_url().contains(PINNED_AETHER_COMMIT));
            assert_eq!(v.pinned_sha256().len(), 64);
            assert_eq!(
                AetherModelVariant::identify_by_sha256(v.pinned_sha256()),
                Some(v)
            );
        }

        // Stride-32 dynamic canvas matches aether_ui.detector.compute_dynamic_canvas
        assert_eq!(compute_dynamic_canvas(1080, 2400, 640, 32, 160), (640, 288));
        assert_eq!(compute_dynamic_canvas(1179, 2556, 768, 32, 160), (768, 384));
        assert_eq!(compute_dynamic_canvas(1920, 1080, 768, 32, 160), (448, 768));
        // Static dims pass through; dynamic dims compute stride-32 canvas
        assert_eq!(
            resolve_onnx_input_hw_for_image(&[1, 3, 960, 960], 1080, 2400, 640),
            (960, 960)
        );
        assert_eq!(
            resolve_onnx_input_hw_for_image(&[1, 3, -1, -1], 1080, 2400, 640),
            (640, 288)
        );

        // Smooth dark-mode gamma ramp
        assert!((compute_dark_mode_gamma(50.0) - 0.60).abs() < 1e-6);
        assert!((compute_dark_mode_gamma(70.0) - 0.60).abs() < 1e-6);
        assert!((compute_dark_mode_gamma(85.0) - 0.80).abs() < 1e-6);
        assert!((compute_dark_mode_gamma(100.0) - 1.00).abs() < 1e-6);

        // LUT letterbox packer matches scalar normalization
        let rgb = vec![0u8, 128, 255, 64, 32, 16];
        let mut dst = Vec::new();
        pack_letterbox_nchw_f32_with_lut(&rgb, 2, 1, 4, 2, 1, 0, &UNIT_F32_LUT, &mut dst);
        assert_eq!(dst.len(), 3 * 8);
        assert!((dst[0] - LETTERBOX_PAD_VALUE).abs() < 1e-6);
        assert!((dst[1] - 0.0).abs() < 1e-6);
        assert!((dst[8 + 1] - 128.0 / 255.0).abs() < 1e-6);
        assert!((dst[16 + 1] - 1.0).abs() < 1e-6);
        assert!((dst[2] - 64.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn symbol_soup_ocr_filter_catches_icon_hallucinations_and_preserves_real_text() {
        assert!(is_symbol_soup_ocr_label("o Q 0 → A i :"));
        assert!(is_symbol_soup_ocr_label("0□→A"));
        assert!(is_symbol_soup_ocr_label("$..."));

        // Protected real labels
        assert!(!is_symbol_soup_ocr_label("Settings"));
        assert!(!is_symbol_soup_ocr_label("Wi-Fi"));
        assert!(!is_symbol_soup_ocr_label("설정"));
        assert!(!is_symbol_soup_ocr_label("1 2 3"));
        assert!(!is_symbol_soup_ocr_label("100%"));
        assert!(!is_symbol_soup_ocr_label("OK"));
        assert!(!is_symbol_soup_ocr_label("#000000"));
        assert!(!is_symbol_soup_ocr_label("2 >"));

        let soup = UiElement {
            element_ref: "@e1".into(),
            label: "o Q 0 → A i :".into(),
            role: "text".into(),
            source: "ocr".into(),
            bounds: BBox::new(20, 100, 400, 40),
            center: (220, 120),
            confidence: Some(0.92),
            ..Default::default()
        };
        let keep = UiElement {
            element_ref: "@e2".into(),
            label: "Search".into(),
            role: "text".into(),
            source: "ocr".into(),
            bounds: BBox::new(20, 200, 200, 40),
            center: (120, 220),
            confidence: Some(0.95),
            ..Default::default()
        };
        let icons = vec![
            UiElement {
                element_ref: "@i1".into(),
                role: "icon".into(),
                bounds: BBox::new(40, 105, 32, 32),
                center: (56, 121),
                ..Default::default()
            },
            UiElement {
                element_ref: "@i2".into(),
                role: "icon".into(),
                bounds: BBox::new(140, 105, 32, 32),
                center: (156, 121),
                ..Default::default()
            },
        ];
        let filtered = filter_symbol_soup_ocr_elements(vec![soup, keep], &icons);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].label, "Search");
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn pure_rust_bilinear_rgb_resizer_handles_flat_gradient_upscale_downscale_and_edges() {
        let mut tmp = Vec::new();
        let mut acc = Vec::new();
        let mut dst = Vec::new();

        // 1. Flat color stays bit-exact across downscale & upscale.
        let flat = RgbImage::from_pixel(37, 53, image::Rgb([17, 128, 255]));
        for (dw, dh) in [(37, 53), (12, 19), (64, 96), (37, 20), (16, 53), (1, 1)] {
            resize_rgb_bilinear_into(&flat, dw, dh, &mut tmp, &mut acc, &mut dst).unwrap();
            assert_eq!(dst.len(), (dw * dh * 3) as usize);
            for px in dst.as_chunks::<3>().0 {
                assert_eq!(px, &[17, 128, 255], "flat color mismatch for {dw}x{dh}");
            }
        }

        // 2. Smooth horizontal/vertical gradient preserves monotonicity and midpoint accuracy.
        let mut grad = RgbImage::new(64, 48);
        for y in 0..48u32 {
            for x in 0..64u32 {
                let r = ((x * 255) / 63) as u8;
                let g = ((y * 255) / 47) as u8;
                let b = 128u8;
                grad.put_pixel(x, y, image::Rgb([r, g, b]));
            }
        }
        resize_rgb_bilinear_into(&grad, 16, 12, &mut tmp, &mut acc, &mut dst).unwrap();
        assert_eq!(dst.len(), 16 * 12 * 3);
        for y in 0..12usize {
            let mut prev_r = 0u8;
            for x in 0..16usize {
                let off = (y * 16 + x) * 3;
                assert!(dst[off] >= prev_r, "non-monotonic R at ({x},{y})");
                prev_r = dst[off];
                assert_eq!(dst[off + 2], 128, "flat B channel drifted");
            }
        }

        // 3. 1x1 and zero dimensions do not panic.
        let single = RgbImage::from_pixel(1, 1, image::Rgb([42, 99, 200]));
        resize_rgb_bilinear_into(&single, 4, 3, &mut tmp, &mut acc, &mut dst).unwrap();
        assert_eq!(dst.len(), 4 * 3 * 3);
        assert!(dst.as_chunks::<3>().0.iter().all(|p| p == &[42, 99, 200]));

        resize_rgb_bilinear_into(&single, 0, 3, &mut tmp, &mut acc, &mut dst).unwrap();
        assert!(dst.is_empty());
    }
}
