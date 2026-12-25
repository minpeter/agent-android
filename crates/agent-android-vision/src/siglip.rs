//! SigLIP 2 INT8 (Apache-2.0) zero-shot icon semantics spec, canonical bilingual EN/KO
//! mobile icon prompt bank, pure-Rust cosine-similarity matcher/registry hook, and offline
//! deterministic fallback classifier when ONNX weights are not installed.
//!
//! License policy: **strictly Apache-2.0 SigLIP 2 only** (`onnx-community/siglip2-base-patch16-224-ONNX`).
//! Non-commercial / research-restricted models such as Apple `apple-amlr` (`MobileCLIP2`, `FastVLM`)
//! are explicitly rejected by [`is_permissive_siglip_license`].

use std::path::{Path, PathBuf};

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::icon_cls::{
    ICON_CLS_MAX_ICONS, ICON_CLS_PAD_RATIO, IconPrototypeSet, is_generic_icon_label,
    prepare_icon_cls_crop,
};
use crate::icon_heur::{ICON_HEUR_MIN_MARGIN, ICON_HEUR_MIN_SCORE, classify_glyph};
use crate::ocr::{BBox, UiElement};
use crate::onnx_vision::resolve_model_dir;

/// Pinned Apache-2.0 Hugging Face repository for SigLIP 2 Base Patch16-224 ONNX.
pub const SIGLIP2_MODEL_ID: &str = "onnx-community/siglip2-base-patch16-224-ONNX";
/// Model-dir relative path of the INT8-quantized SigLIP 2 vision encoder (`~90.2 MiB`).
pub const SIGLIP2_VISION_INT8_FILENAME: &str = "icon_cls/siglip2_vision_int8.onnx";
/// Model-dir relative path of the precomputed hybrid text/visual 768-dim prototype bank.
pub const SIGLIP2_PROTOTYPES_FILENAME: &str = "icon_cls/siglip2_icon_prototypes.json";
/// SPDX license identifier for SigLIP 2 (strictly permissive Apache-2.0).
pub const SIGLIP2_LICENSE: &str = "Apache-2.0";
/// Encoder tag recorded in `siglip2_icon_prototypes.json`.
pub const SIGLIP2_ENCODER_ID: &str = "siglip2-base-patch16-224-int8";
/// Square input resolution expected by `siglip2-base-patch16-224`.
pub const SIGLIP2_INPUT_SIZE: u32 = 224;
/// Output L2-normalized embedding dimension of `siglip2-base-patch16-224`.
pub const SIGLIP2_EMBED_DIM: usize = 768;
/// Approximate on-disk size of `vision_model_int8.onnx` in MiB.
pub const SIGLIP2_APPROX_SIZE_MIB: f32 = 90.2;
/// SigLIP 2 channel mean (`[-1, 1]` normalization).
pub const SIGLIP2_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
/// SigLIP 2 channel std (`[-1, 1]` normalization).
pub const SIGLIP2_STD: [f32; 3] = [0.5, 0.5, 0.5];
/// Default cosine similarity floor for SigLIP 2 prototype matches.
pub const SIGLIP2_DEFAULT_MIN_SIM: f32 = 0.22;
/// Default cosine margin over the runner-up *different* class.
pub const SIGLIP2_DEFAULT_MIN_MARGIN: f32 = 0.02;
/// Negative-class prototype prefix (`__reject_photo`, `__reject_avatar`, `__reject_plain_text`).
pub const SIGLIP2_REJECT_PREFIX: &str = "__reject";

/// Specification metadata for the Apache-2.0 SigLIP 2 INT8 vision encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiglipModelSpec {
    pub model_id: String,
    pub encoder_id: String,
    pub vision_onnx_relpath: String,
    pub prototypes_relpath: String,
    pub license: String,
    pub input_size: u32,
    pub embed_dim: usize,
    pub approx_size_mib: f32,
    pub normalization: String,
}

/// Return the canonical Apache-2.0 SigLIP 2 INT8 model specification.
pub fn siglip2_int8_model_spec() -> SiglipModelSpec {
    SiglipModelSpec {
        model_id: SIGLIP2_MODEL_ID.to_string(),
        encoder_id: SIGLIP2_ENCODER_ID.to_string(),
        vision_onnx_relpath: SIGLIP2_VISION_INT8_FILENAME.to_string(),
        prototypes_relpath: SIGLIP2_PROTOTYPES_FILENAME.to_string(),
        license: SIGLIP2_LICENSE.to_string(),
        input_size: SIGLIP2_INPUT_SIZE,
        embed_dim: SIGLIP2_EMBED_DIM,
        approx_size_mib: SIGLIP2_APPROX_SIZE_MIB,
        normalization: "[-1, 1] (mean=0.5, std=0.5)".to_string(),
    }
}

/// Verify that a model license is permissive and commercially usable (strictly rejecting
/// `apple-amlr`, non-commercial, and copyleft licenses).
pub fn is_permissive_siglip_license(license: &str) -> bool {
    let low = license.trim().to_ascii_lowercase();
    if low.is_empty()
        || low.contains("apple-amlr")
        || low.contains("amlr")
        || low.contains("non-commercial")
        || low.contains("nc-")
        || low.contains("gpl")
    {
        return false;
    }
    matches!(
        low.as_str(),
        "apache-2.0" | "mit" | "bsd-3-clause" | "bsd-2-clause" | "isc" | "cc0-1.0"
    )
}

/// Bilingual English/Korean prompt bank entry used for offline SigLIP 2 prototype synthesis
/// and semantic icon normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IconPromptEntry {
    pub label: &'static str,
    pub en_prompts: &'static [&'static str],
    pub ko_prompts: &'static [&'static str],
    pub is_reject: bool,
}

/// Canonical bilingual (EN + KO) mobile UI icon prompt bank + negative rejection prompts.
pub const CANONICAL_MOBILE_ICON_PROMPTS: &[IconPromptEntry] = &[
    IconPromptEntry {
        label: "back",
        en_prompts: &["mobile back arrow icon", "navigate back left arrow"],
        ko_prompts: &["뒤로가기 화살표 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "forward",
        en_prompts: &["forward right arrow icon", "next arrow button"],
        ko_prompts: &["앞으로 가기 화살표 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "close",
        en_prompts: &["close X cross button icon", "dismiss dialog X icon"],
        ko_prompts: &["닫기 X 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "search",
        en_prompts: &["magnifying glass search icon", "find search button"],
        ko_prompts: &["돋보기 검색 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "settings",
        en_prompts: &["gear cog settings icon", "preferences wheel icon"],
        ko_prompts: &["톱니바퀴 설정 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "home",
        en_prompts: &["house home tab icon", "home navigation icon"],
        ko_prompts: &["홈 집 모양 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "hamburger",
        en_prompts: &["three horizontal lines menu drawer icon", "hamburger menu"],
        ko_prompts: &["삼선 메뉴 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "more_vert",
        en_prompts: &["three vertical dots overflow menu icon", "kebab menu icon"],
        ko_prompts: &["세로 점 세개 더보기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "more_horiz",
        en_prompts: &["three horizontal dots more options icon", "ellipsis menu"],
        ko_prompts: &["가로 점 세개 더보기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "share",
        en_prompts: &["share network nodes icon", "share arrow export icon"],
        ko_prompts: &["공유하기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "send",
        en_prompts: &["paper airplane send message icon", "submit send arrow"],
        ko_prompts: &["종이비행기 전송 보내기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "trash",
        en_prompts: &["trash can delete bin icon", "remove garbage icon"],
        ko_prompts: &["휴지통 삭제 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "edit",
        en_prompts: &["pencil edit compose icon", "write note icon"],
        ko_prompts: &["연필 편집 수정 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "plus",
        en_prompts: &["plus add create icon", "floating action plus button"],
        ko_prompts: &["플러스 추가 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "minus",
        en_prompts: &["minus subtract remove icon"],
        ko_prompts: &["마이너스 빼기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "check",
        en_prompts: &["checkmark confirm done icon", "tick icon"],
        ko_prompts: &["체크 확인 완료 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "refresh",
        en_prompts: &["circular arrow reload refresh icon", "sync icon"],
        ko_prompts: &["새로고침 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "star",
        en_prompts: &["star favorite rating icon"],
        ko_prompts: &["별 즐겨찾기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "heart",
        en_prompts: &["heart like love icon", "wishlist heart button"],
        ko_prompts: &["하트 좋아요 찜 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "bookmark",
        en_prompts: &["bookmark ribbon save icon"],
        ko_prompts: &["북마크 저장 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "bell",
        en_prompts: &["notification bell alert icon"],
        ko_prompts: &["종 알림 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "camera",
        en_prompts: &["camera photo shutter icon"],
        ko_prompts: &["카메라 사진 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "mic",
        en_prompts: &["microphone voice input icon"],
        ko_prompts: &["마이크 음성 입력 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "cart",
        en_prompts: &["shopping cart basket icon", "checkout bag icon"],
        ko_prompts: &["장바구니 쇼핑 카트 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "lock",
        en_prompts: &["padlock security private icon"],
        ko_prompts: &["자물쇠 잠금 보안 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "filter",
        en_prompts: &["funnel filter sliders sort icon"],
        ko_prompts: &["필터 정렬 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "play",
        en_prompts: &["right triangle play media icon"],
        ko_prompts: &["재생 플레이 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "pause",
        en_prompts: &["two vertical bars pause media icon"],
        ko_prompts: &["일시정지 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "phone",
        en_prompts: &["telephone handset call icon"],
        ko_prompts: &["전화 통화 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "message",
        en_prompts: &["chat speech bubble message icon"],
        ko_prompts: &["채팅 말풍선 메시지 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "profile",
        en_prompts: &["user silhouette person account icon"],
        ko_prompts: &["사용자 프로필 계정 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "location",
        en_prompts: &["map pin location marker icon"],
        ko_prompts: &["지도 위치 핀 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "download",
        en_prompts: &["downward arrow tray download icon"],
        ko_prompts: &["다운로드 저장 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "copy",
        en_prompts: &["overlapping rectangles copy clipboard icon"],
        ko_prompts: &["복사 클립보드 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "qr_code",
        en_prompts: &["QR code barcode scanner icon"],
        ko_prompts: &["QR코드 스캔 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "eye",
        en_prompts: &["eye visibility show icon"],
        ko_prompts: &["눈 표시 보기 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "calendar",
        en_prompts: &["calendar date schedule icon"],
        ko_prompts: &["달력 일정 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "clock",
        en_prompts: &["clock time history recent icon"],
        ko_prompts: &["시계 최근 기록 아이콘"],
        is_reject: false,
    },
    IconPromptEntry {
        label: "__reject_photo",
        en_prompts: &["natural photograph thumbnail image", "product photo card"],
        ko_prompts: &["일반 사진 썸네일"],
        is_reject: true,
    },
    IconPromptEntry {
        label: "__reject_avatar",
        en_prompts: &["circular user portrait avatar face photo"],
        ko_prompts: &["사용자 인물 프로필 사진"],
        is_reject: true,
    },
    IconPromptEntry {
        label: "__reject_plain_text",
        en_prompts: &["plain paragraph text label without icon"],
        ko_prompts: &["아이콘 없는 일반 텍스트"],
        is_reject: true,
    },
];

/// Runtime availability status of the SigLIP 2 INT8 icon classifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiglipRuntimeStatus {
    pub model_id: String,
    pub license: String,
    pub vision_onnx_ready: bool,
    pub prototypes_ready: bool,
    pub active_backend: String,
    pub vision_onnx_path: String,
    pub prototypes_path: String,
}

fn siglip2_paths(model_dir: Option<&Path>) -> (PathBuf, PathBuf) {
    let dir = resolve_model_dir(model_dir);
    (
        dir.join(SIGLIP2_VISION_INT8_FILENAME),
        dir.join(SIGLIP2_PROTOTYPES_FILENAME),
    )
}

/// Returns `true` when both `siglip2_vision_int8.onnx` and `siglip2_icon_prototypes.json`
/// exist in the model directory (and ONNX runtime support is compiled in).
pub fn siglip2_models_ready(model_dir: Option<&Path>) -> bool {
    let (onnx, protos) = siglip2_paths(model_dir);
    cfg!(feature = "onnx") && onnx.is_file() && protos.is_file()
}

/// Inspect SigLIP 2 INT8 installation status without loading model weights.
pub fn siglip2_status(model_dir: Option<&Path>) -> SiglipRuntimeStatus {
    let (onnx, protos) = siglip2_paths(model_dir);
    let vision_onnx_ready = onnx.is_file();
    let prototypes_ready = protos.is_file();
    let active_backend = if cfg!(feature = "onnx") && vision_onnx_ready && prototypes_ready {
        "siglip2_int8_onnx".to_string()
    } else {
        "offline_procedural_fallback".to_string()
    };
    SiglipRuntimeStatus {
        model_id: SIGLIP2_MODEL_ID.to_string(),
        license: SIGLIP2_LICENSE.to_string(),
        vision_onnx_ready,
        prototypes_ready,
        active_backend,
        vision_onnx_path: onnx.display().to_string(),
        prototypes_path: protos.display().to_string(),
    }
}

/// Convert an `RgbImage` crop into a contiguous `NCHW` `[1, 3, H, W]` f32 tensor normalized
/// to `[-1.0, 1.0]` as expected by SigLIP 2 (`(px / 255.0 - 0.5) / 0.5`).
pub fn siglip2_crop_to_nchw(crop: &RgbImage) -> Vec<f32> {
    let (w, h) = crop.dimensions();
    let plane = (w as usize) * (h as usize);
    let mut out = vec![0.0f32; 3 * plane];
    for y in 0..h {
        let row_off = (y as usize) * (w as usize);
        for x in 0..w {
            let px = crop.get_pixel(x, y);
            let idx = row_off + (x as usize);
            out[idx] = (f32::from(px[0]) / 255.0 - SIGLIP2_MEAN[0]) / SIGLIP2_STD[0];
            out[plane + idx] = (f32::from(px[1]) / 255.0 - SIGLIP2_MEAN[1]) / SIGLIP2_STD[1];
            out[2 * plane + idx] = (f32::from(px[2]) / 255.0 - SIGLIP2_MEAN[2]) / SIGLIP2_STD[2];
        }
    }
    out
}

/// Pure-Rust cosine similarity between two equal-length finite non-zero vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= f64::EPSILON {
        return None;
    }
    Some((dot / denom).clamp(-1.0, 1.0) as f32)
}

/// Result of matching an icon crop via SigLIP 2 or the offline deterministic fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiglipMatch {
    pub label: String,
    pub score: f32,
    pub margin: f32,
    pub backend: String,
}

/// Registry/adapter trait for pluggable SigLIP 2 vision embedding backends (ONNX Runtime
/// session in production, deterministic mock embedder in offline tests).
pub trait SiglipVisionEmbedder: Send + Sync {
    fn encoder_id(&self) -> &str;
    fn embed_crop(&self, crop: &RgbImage) -> VisionResult<Vec<f32>>;
}

/// Pure-Rust cosine-similarity matcher against an L2-normalized SigLIP 2 prototype bank.
#[derive(Debug, Clone)]
pub struct SiglipIconMatcher {
    prototypes: IconPrototypeSet,
    min_sim: f32,
    min_margin: f32,
}

impl SiglipIconMatcher {
    pub fn from_prototype_set(prototypes: IconPrototypeSet) -> VisionResult<Self> {
        if prototypes.is_empty() {
            return Err(VisionError::InvalidArgs(
                "SigLIP 2 prototype set must not be empty.".into(),
            ));
        }
        if let Some(ref enc) = prototypes.encoder {
            let low = enc.to_ascii_lowercase();
            if low.contains("mobileclip") || low.contains("fastvlm") || low.contains("amlr") {
                return Err(VisionError::InvalidArgs(format!(
                    "Refusing non-Apache-2.0 prototype encoder '{enc}'; only Apache-2.0 SigLIP 2 is allowed."
                )));
            }
        }
        Ok(Self {
            prototypes,
            min_sim: SIGLIP2_DEFAULT_MIN_SIM,
            min_margin: SIGLIP2_DEFAULT_MIN_MARGIN,
        })
    }

    pub fn with_thresholds(mut self, min_sim: f32, min_margin: f32) -> Self {
        self.min_sim = min_sim;
        self.min_margin = min_margin;
        self
    }

    pub fn prototypes(&self) -> &IconPrototypeSet {
        &self.prototypes
    }

    /// Match a single embedding vector against the prototype bank.
    ///
    /// Rejects negative-class winners (`__reject*`), enforces `min_sim`, and requires the
    /// winning class to lead the best *different* class by at least `min_margin`.
    pub fn match_embedding(&self, embedding: &[f32]) -> Option<SiglipMatch> {
        let mut best: Option<(&str, f32)> = None;
        let mut second: f32 = f32::NEG_INFINITY;

        for proto in &self.prototypes.prototypes {
            let sim = cosine_similarity(embedding, &proto.embedding)?;
            match best {
                None => best = Some((proto.label.as_str(), sim)),
                Some((best_lbl, best_sim)) => {
                    if sim > best_sim {
                        if proto.label != best_lbl {
                            second = second.max(best_sim);
                        }
                        best = Some((proto.label.as_str(), sim));
                    } else if proto.label != best_lbl && sim > second {
                        second = sim;
                    }
                }
            }
        }

        let (label, score) = best?;
        if label.starts_with(SIGLIP2_REJECT_PREFIX) {
            return None;
        }
        let margin = if second.is_finite() {
            score - second
        } else {
            score
        };
        if score < self.min_sim || margin < self.min_margin {
            return None;
        }

        Some(SiglipMatch {
            label: label.to_string(),
            score,
            margin,
            backend: self
                .prototypes
                .encoder
                .clone()
                .unwrap_or_else(|| SIGLIP2_ENCODER_ID.to_string()),
        })
    }

    /// Crop `bbox` with SigLIP 2 context padding, embed it through `embedder`, and return
    /// the best matching icon label if above similarity and margin thresholds.
    pub fn match_crop_with(
        &self,
        img: &RgbImage,
        bbox: BBox,
        embedder: &dyn SiglipVisionEmbedder,
    ) -> VisionResult<Option<SiglipMatch>> {
        let crop = prepare_icon_cls_crop(img, bbox, ICON_CLS_PAD_RATIO, SIGLIP2_INPUT_SIZE);
        let emb = embedder.embed_crop(&crop)?;
        Ok(self.match_embedding(&emb))
    }
}

/// Offline deterministic fallback icon classifier used when SigLIP 2 ONNX weights are not
/// downloaded. Combines our clean-room procedural 31-glyph NCC matcher with deterministic
/// visual cues so generic icons still receive meaningful semantic labels with zero network
/// or ONNX dependency.
pub fn classify_icon_offline_fallback(img: &RgbImage, bbox: BBox) -> Option<SiglipMatch> {
    let (iw, ih) = img.dimensions();
    if iw == 0 || ih == 0 || bbox.width <= 0 || bbox.height <= 0 {
        return None;
    }
    let x0 = bbox.x.clamp(0, iw as i32) as u32;
    let y0 = bbox.y.clamp(0, ih as i32) as u32;
    let x1 = (bbox.x.saturating_add(bbox.width)).clamp(0, iw as i32) as u32;
    let y1 = (bbox.y.saturating_add(bbox.height)).clamp(0, ih as i32) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let crop = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
    if let Some((label, score)) = classify_glyph(&crop, ICON_HEUR_MIN_SCORE, ICON_HEUR_MIN_MARGIN) {
        return Some(SiglipMatch {
            label: label.trim_end_matches('?').to_string(),
            score,
            margin: ICON_HEUR_MIN_MARGIN,
            backend: "offline_procedural_fallback".to_string(),
        });
    }
    None
}

#[cfg(feature = "onnx")]
struct OnnxSiglip2Embedder {
    model_path: PathBuf,
}

#[cfg(feature = "onnx")]
impl SiglipVisionEmbedder for OnnxSiglip2Embedder {
    fn encoder_id(&self) -> &str {
        SIGLIP2_ENCODER_ID
    }

    fn embed_crop(&self, crop: &RgbImage) -> VisionResult<Vec<f32>> {
        let nchw = siglip2_crop_to_nchw(crop);
        let shape = [
            1usize,
            3,
            SIGLIP2_INPUT_SIZE as usize,
            SIGLIP2_INPUT_SIZE as usize,
        ];
        let session_arc = crate::ort_runtime::cached_ort_session(&self.model_path)?;
        let mut session = session_arc
            .lock()
            .map_err(|_| VisionError::Backend("SigLIP 2 ORT session mutex poisoned".into()))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "pixel_values".to_string());
        let tensor = ort::value::Tensor::from_array((shape, nchw))
            .map_err(|e| VisionError::Backend(format!("SigLIP 2 input tensor error: {e}")))?;
        let outputs = session
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| VisionError::Backend(format!("SigLIP 2 inference failed: {e}")))?;
        let first = outputs
            .iter()
            .next()
            .ok_or_else(|| VisionError::Backend("SigLIP 2 produced zero outputs".into()))?
            .1;
        let (_out_shape, data) = first
            .try_extract_tensor::<f32>()
            .map_err(|e| VisionError::Backend(format!("SigLIP 2 output extract failed: {e}")))?;
        if data.len() < SIGLIP2_EMBED_DIM {
            return Err(VisionError::Backend(format!(
                "SigLIP 2 output length {} < expected {}",
                data.len(),
                SIGLIP2_EMBED_DIM
            )));
        }
        Ok(data[..SIGLIP2_EMBED_DIM].to_vec())
    }
}

fn is_candidate_for_siglip(el: &UiElement) -> bool {
    if el.bounds.width < 12 || el.bounds.height < 12 {
        return false;
    }
    let lbl = el.label.trim();
    if lbl.is_empty() {
        let role_l = el.role.to_ascii_lowercase();
        return role_l.contains("icon") || role_l.contains("image") || role_l.contains("button");
    }
    is_generic_icon_label(lbl)
}

/// Classify remaining generic/unlabeled icons in `elements` using:
/// 1. `custom_embedder` + loaded `siglip2_icon_prototypes.json` (if provided),
/// 2. Local Apache-2.0 SigLIP 2 INT8 ONNX (`icon_cls/siglip2_vision_int8.onnx` +
///    `icon_cls/siglip2_icon_prototypes.json`) when installed and `--features onnx` is active,
/// 3. Offline deterministic fallback ([`classify_icon_offline_fallback`]) when weights are
///    not downloaded (labeling uncertain guesses with trailing `?`).
///
/// Returns the number of elements updated.
pub fn classify_icons_siglip2(
    img: &RgbImage,
    elements: &mut [UiElement],
    model_dir: Option<&Path>,
    custom_embedder: Option<&dyn SiglipVisionEmbedder>,
) -> usize {
    let (onnx_path, proto_path) = siglip2_paths(model_dir);
    let matcher_opt = if proto_path.is_file() {
        IconPrototypeSet::load(&proto_path)
            .ok()
            .and_then(|set| SiglipIconMatcher::from_prototype_set(set).ok())
    } else {
        None
    };

    #[cfg(feature = "onnx")]
    let onnx_embedder_opt =
        if custom_embedder.is_none() && matcher_opt.is_some() && onnx_path.is_file() {
            Some(OnnxSiglip2Embedder {
                model_path: onnx_path,
            })
        } else {
            None
        };
    #[cfg(not(feature = "onnx"))]
    let _ = &onnx_path;

    let mut updated = 0usize;
    let mut inspected = 0usize;

    for el in elements.iter_mut() {
        if inspected >= ICON_CLS_MAX_ICONS {
            break;
        }
        if !is_candidate_for_siglip(el) {
            continue;
        }
        inspected += 1;

        if let Some(ref matcher) = matcher_opt {
            let embedder_ref: Option<&dyn SiglipVisionEmbedder> = if let Some(c) = custom_embedder {
                Some(c)
            } else {
                #[cfg(feature = "onnx")]
                {
                    onnx_embedder_opt
                        .as_ref()
                        .map(|e| e as &dyn SiglipVisionEmbedder)
                }
                #[cfg(not(feature = "onnx"))]
                {
                    None
                }
            };
            if let Some(emb) = embedder_ref
                && let Ok(Some(hit)) = matcher.match_crop_with(img, el.bounds, emb)
            {
                el.label = hit.label;
                el.confidence = Some(f64::from((hit.score * 1000.0).round() / 1000.0));
                updated += 1;
                continue;
            }
        }

        // Offline deterministic fallback when SigLIP 2 ONNX weights are not installed.
        if let Some(hit) = classify_icon_offline_fallback(img, el.bounds) {
            el.label = format!("{}?", hit.label.trim_end_matches('?'));
            el.confidence = Some(f64::from((hit.score * 1000.0).round() / 1000.0));
            updated += 1;
        }
    }

    updated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::icon_cls::IconPrototype;
    use crate::icon_heur::render_procedural_glyph;
    use std::collections::HashSet;

    struct FixedEmbedder(Vec<f32>);
    impl SiglipVisionEmbedder for FixedEmbedder {
        fn encoder_id(&self) -> &str {
            SIGLIP2_ENCODER_ID
        }
        fn embed_crop(&self, _crop: &RgbImage) -> VisionResult<Vec<f32>> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn spec_and_license_gate_enforce_apache2_and_reject_apple_amlr() {
        let spec = siglip2_int8_model_spec();
        assert_eq!(spec.license, "Apache-2.0");
        assert_eq!(spec.embed_dim, 768);
        assert_eq!(spec.input_size, 224);
        assert!(is_permissive_siglip_license(&spec.license));
        assert!(is_permissive_siglip_license("MIT"));
        assert!(!is_permissive_siglip_license("apple-amlr"));
        assert!(!is_permissive_siglip_license("Apple-AMLR"));
        assert!(!is_permissive_siglip_license("CC-BY-NC-4.0"));
        assert!(!is_permissive_siglip_license("AGPL-3.0-only"));

        let mut seen = HashSet::new();
        let mut reject_count = 0;
        for entry in CANONICAL_MOBILE_ICON_PROMPTS {
            assert!(seen.insert(entry.label), "duplicate prompt {}", entry.label);
            assert!(!entry.en_prompts.is_empty());
            assert!(!entry.ko_prompts.is_empty());
            if entry.is_reject {
                assert!(entry.label.starts_with(SIGLIP2_REJECT_PREFIX));
                reject_count += 1;
            }
        }
        assert!(seen.len() >= 35);
        assert!(reject_count >= 3);
    }

    #[test]
    fn nchw_normalization_maps_zero_and_255_to_minus1_plus1() {
        let mut img = RgbImage::from_pixel(2, 2, image::Rgb([0, 128, 255]));
        img.put_pixel(1, 1, image::Rgb([255, 0, 128]));
        let t = siglip2_crop_to_nchw(&img);
        assert_eq!(t.len(), 3 * 4);
        assert!((t[0] - (-1.0)).abs() < 1e-4); // R=0 -> -1
        assert!((t[3] - 1.0).abs() < 1e-4); // R=255 -> +1
        assert!((t[4] - (128.0 / 255.0 - 0.5) / 0.5).abs() < 1e-4);
        assert!((t[8] - 1.0).abs() < 1e-4); // B=255 -> +1
    }

    #[test]
    fn cosine_matcher_selects_best_enforces_margin_and_suppresses_rejects() {
        let protos = IconPrototypeSet {
            encoder: Some(SIGLIP2_ENCODER_ID.into()),
            prototypes: vec![
                IconPrototype {
                    label: "search".into(),
                    embedding: vec![1.0, 0.0, 0.0, 0.0],
                },
                IconPrototype {
                    label: "settings".into(),
                    embedding: vec![0.0, 1.0, 0.0, 0.0],
                },
                IconPrototype {
                    label: "__reject_photo".into(),
                    embedding: vec![0.0, 0.0, 1.0, 0.0],
                },
            ],
        };
        let matcher = SiglipIconMatcher::from_prototype_set(protos).unwrap();

        let hit = matcher.match_embedding(&[0.95, 0.1, 0.0, 0.0]).unwrap();
        assert_eq!(hit.label, "search");
        assert!(hit.score > 0.9);
        assert!(hit.margin > 0.5);

        // Near-tie fails margin check.
        assert!(matcher.match_embedding(&[0.71, 0.70, 0.0, 0.0]).is_none());

        // Negative reject class suppresses match.
        assert!(matcher.match_embedding(&[0.05, 0.05, 0.99, 0.0]).is_none());

        // Rejects non-Apache-2.0 encoder tags.
        let bad = IconPrototypeSet {
            encoder: Some("mobileclip2-s2-apple-amlr".into()),
            prototypes: vec![IconPrototype {
                label: "home".into(),
                embedding: vec![1.0, 0.0],
            }],
        };
        assert!(SiglipIconMatcher::from_prototype_set(bad).is_err());
    }

    #[test]
    fn offline_fallback_classifies_procedural_glyph_when_model_absent() {
        let glyph = render_procedural_glyph("search", 48, 2.5, [20, 20, 20], [255, 255, 255])
            .expect("procedural search glyph");
        let mut canvas = RgbImage::from_pixel(120, 120, image::Rgb([255, 255, 255]));
        for y in 0..glyph.height() {
            for x in 0..glyph.width() {
                canvas.put_pixel(36 + x, 36 + y, *glyph.get_pixel(x, y));
            }
        }
        let tmp = tempfile::tempdir().unwrap();
        let status = siglip2_status(Some(tmp.path()));
        assert_eq!(status.active_backend, "offline_procedural_fallback");
        assert_eq!(status.license, "Apache-2.0");

        let mut elems = vec![UiElement {
            element_ref: "@e1".into(),
            label: "icon_1".into(),
            role: "icon".into(),
            source: "onnx".into(),
            bounds: BBox::new(32, 32, 56, 56),
            center: (60, 60),
            clickable: true,
            enabled: true,
            ..Default::default()
        }];
        let n = classify_icons_siglip2(&canvas, &mut elems, Some(tmp.path()), None);
        assert_eq!(n, 1);
        assert_eq!(elems[0].label, "search?");

        // With a prototype file + custom embedder, SigLIP 2 matcher takes priority over fallback.
        let proto_path = tmp.path().join(SIGLIP2_PROTOTYPES_FILENAME);
        std::fs::create_dir_all(proto_path.parent().unwrap()).unwrap();
        std::fs::write(
            &proto_path,
            serde_json::json!({
                "encoder": SIGLIP2_ENCODER_ID,
                "prototypes": [
                    { "label": "settings", "embedding": [1.0, 0.0, 0.0, 0.0] },
                    { "label": "home", "embedding": [0.0, 1.0, 0.0, 0.0] }
                ]
            })
            .to_string(),
        )
        .unwrap();
        elems[0].label = "icon_1".into();
        let emb = FixedEmbedder(vec![0.99, 0.01, 0.0, 0.0]);
        let n2 = classify_icons_siglip2(&canvas, &mut elems, Some(tmp.path()), Some(&emb));
        assert_eq!(n2, 1);
        assert_eq!(elems[0].label, "settings");
    }
}
