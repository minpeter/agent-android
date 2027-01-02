//! Read-only perception: `observe`, `read`, `find`, `status`, diagnostics, setup and QA.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::ax_diff::{DiffMode, diff_ax_dsl_snapshots};
use crate::ax_dsl::{
    AxDslHeader, AxDslOptions, AxDslSnapshot, ReadTreeOptions, render_ax_dsl,
    render_ui_elements_dsl,
};
use crate::ref_stabilizer::stabilize_element_refs_4pass;

/// Maximum wait budget for automatic AX loading-indicator settling (4 seconds).
pub(super) const MAX_AX_LOADING_SETTLE_WAIT: Duration = Duration::from_secs(4);
/// Maximum inline image long-edge dimension enforced by `observe` (`B-P0-4`).
pub(super) const MAX_OBSERVE_INLINE_DIM: u32 = 1920;

#[derive(Clone)]
pub(super) struct CachedAxDsl {
    pub snap: AxDslSnapshot,
    pub app: Option<String>,
    pub rev: Option<String>,
}

static LAST_AX_DSL_SNAPSHOT: OnceLock<Mutex<HashMap<String, CachedAxDsl>>> = OnceLock::new();

pub(super) fn dsl_cache_key(
    runtime_dir: &Path,
    serial: Option<&str>,
    display_id: Option<u32>,
) -> String {
    format!(
        "{}|{}|{}",
        runtime_dir.display(),
        serial.unwrap_or("default"),
        display_id.unwrap_or(0)
    )
}

pub(super) fn get_last_ax_dsl_snapshot(key: &str) -> Option<CachedAxDsl> {
    LAST_AX_DSL_SNAPSHOT
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap()
        .get(key)
        .cloned()
}

pub(super) fn set_last_ax_dsl_snapshot(
    key: String,
    snap: AxDslSnapshot,
    app: Option<String>,
    rev: Option<String>,
) {
    LAST_AX_DSL_SNAPSHOT
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap()
        .insert(key, CachedAxDsl { snap, app, rev });
}

fn is_editable_ax_node(n: &AxNode) -> bool {
    n.role.eq_ignore_ascii_case("textfield")
        || n.class_name.to_ascii_lowercase().contains("edittext")
}

/// Detect transient indeterminate loading indicators or empty WebView shells in an AX tree.
/// Returns `None` immediately when no loading signal is present (zero settle latency).
pub(super) fn detect_ax_loading_indicator(nodes: &[AxNode]) -> Option<&'static str> {
    for n in nodes {
        if n.bounds.width <= 0 || n.bounds.height <= 0 {
            continue;
        }
        let cls = n.class_name.as_str();
        let cls_low = cls.to_ascii_lowercase();
        let rid_low = n.resource_id.to_ascii_lowercase();
        // Never confuse interactive SeekBar / RatingBar / determinate percent indicators with spinners
        if cls_low.contains("seekbar") || cls_low.contains("ratingbar") {
            continue;
        }
        if cls_low.contains("progressbar")
            || cls_low.contains("circularprogressindicator")
            || cls_low.contains("linearprogressindicator")
            || cls_low.contains("contentloadingprogressbar")
        {
            let lbl = n.label.trim();
            if !lbl.ends_with('%') {
                return Some("progress_bar");
            }
        }
        if cls_low.contains("shimmerframelayout")
            || rid_low.contains("shimmer")
            || rid_low.contains("loading_spinner")
            || rid_low.contains("progress_spinner")
        {
            return Some("loading_shimmer");
        }
        if cls_low.contains("swiperefreshlayout")
            && (n.label.to_ascii_lowercase().contains("refresh")
                || n.content_desc.to_ascii_lowercase().contains("refresh"))
        {
            return Some("swipe_refresh");
        }
    }
    if has_empty_webview_shell(nodes) {
        return Some("empty_webview_shell");
    }
    None
}

use agent_android_protocol::{
    AdbClient, AxBounds, AxNode, CameraFacing, CameraStreamOptions, DEFAULT_SILENCE_GATE_DB,
    HardwareDecoderPreference, SCRCPY_CACHE_SERVER_VERSION, SCRCPY_SERVER_SHA256,
    ScrcpyStreamOptions, VideoCodec, WhisperConfig, analyze_pcm16, cached_scrcpy_jar_path,
    detect_permission_dialog, embedded_helper_dex_sha256, encode_wav_pcm16, find_ffmpeg_bin,
    find_in_path, find_scrcpy_server_jar, resolve_or_cache_scrcpy_server_jar,
};
use agent_android_vision::{
    AxQuality, BBox, DEFAULT_MAX_SNAP_RADIUS_PX, DEFAULT_WIREFRAME_BANNER,
    DEFAULT_YOLO_IOU_THRESHOLD, FeatureMatchOptions, GlimpseOptions, GlimpseTarget,
    ICON_CLS_EMBED_DIM, ICON_CLS_PROTOTYPES_FILENAME, ImageBudgetConfig, InlineImageBlock,
    PRIVATE_PLACEHOLDER, PROTOTYPE_ENCODER_DINOV2, PROTOTYPE_ENCODER_PROCEDURAL, PointSnapResult,
    RawOcrBox, SomOptions, SpinnerMotionReport, TemplateMatchOptions, UiElement,
    VISION_MODEL_MANIFEST, VisionDag, VisionModelTier, VisionRawSnapshot, WidgetStateEnrichment,
    active_execution_provider, annotate_switch_states, appearance_from_luma,
    assess_ax_tree_quality, build_procedural_prototype_crops, check_installed_models,
    classify_icons_siglip2, classify_remaining_icons, detect_aether_ui_raw_only_rgb,
    detect_onnx_icons_from_rgb_routed_with_raw, detect_onnx_icons_routed, detect_soft_keyboard,
    detect_spinner_motion, detect_widget_states, diff_elements_ignoring_chrome,
    draw_coordinate_grid_on_image, draw_som_markup_on_image, embed_prototype_crops,
    encode_dynamic_inline_image, encode_inline_image_bytes, encode_inline_image_sized,
    encode_rgb24_inline_image_bytes, enforce_image_budget, enrich_vision_elements_with_ax,
    execute_vision_dag, filter_symbol_soup_ocr_elements, find_tesseract_bin, frame_diff_ratio,
    fuse_text_and_icons, is_blank_screenshot, label_unlabeled_ax_icons, mask_png_regions,
    match_color_regions_png, match_feature_png, match_features_multi_png,
    match_template_png_with_options, match_templates_batch_png, onnx_compiled,
    onnx_model_available, ort_runtime_available, parse_rgb_spec, render_ax_wireframe_png,
    render_glimpse_png, resolve_model_dir, run_ocr_cached, siglip2_status, snap_point_to_element,
    structural_skeleton_equal_ignoring_chrome, transform_dynamic_image, verify_installed_model,
    vision_capabilities, vision_models_for_tier, write_prototypes_json_with_encoder,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use chrono::Utc;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

use super::*;
use crate::bench::{
    eval_summary_to_junit, run_builtin_eval_corpus, run_safety_bench, safety_bench_to_junit,
};
use crate::bench_corpus::{
    AospTaskSetupSpec, BenchCategory, CorpusReport, CorpusTask, LiveCorpusDriver, LiveCorpusRunner,
    build_116_task_corpus, live_corpus_report_to_junit_xml, run_116_task_corpus_offline,
};
use crate::error::{CoreError, CoreResult, EXIT_POLICY, Outcome};
use crate::flow::{
    FlowRunOptions, FlowRunReport, FlowSpec, JunitFailure, JunitSuite, JunitTestCase, execute_flow,
    render_junit_xml,
};
use crate::journal::{JournalEntry, JournalRecordExtras};
use crate::ner::detect_ner_spans_hybrid;
use crate::policy::sensitive_packages_by_area;
use crate::privacy::{
    RedactionMode, detect_pii_spans, is_credential_context, privacy_mode_env_enabled,
    redact_ax_nodes, redact_ax_nodes_fast, redact_elements_and_collect_bounds,
    redact_elements_and_collect_bounds_fast, redact_text_fast, redact_toasts, redact_toasts_fast,
};
use crate::quarantine::HIDInputQuarantine;
use crate::runtime_paths::{
    ensure_private_dir, read_private_bytes, validate_mcp_output_path, write_private_bytes,
};
use crate::selector::SelectorQuery;
use crate::vlm::{
    GroundedActionKind, GroundingElement, VlmConfig, call_vlm_visual_assert,
    call_vlm_visual_ground, call_vlm_visual_query, validate_vlm_ready,
};
use agent_android_vision::{
    DagCommand, DagFrame, DagFrameDriver, DagLoopOptions, IconPrototype, VisionError, VisionResult,
    execute_vision_dag_loop,
};

fn compute_mean_luma_rgb(rgb: &image::RgbImage) -> f64 {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return 0.0;
    }
    let step = (w.max(h) / 128).max(1) as usize;
    let mut sum = 0.0f64;
    let mut count = 0u64;
    let mut y = 0usize;
    while y < h as usize {
        let mut x = 0usize;
        while x < w as usize {
            let p = rgb.get_pixel(x as u32, y as u32).0;
            sum += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
            count += 1;
            x += step;
        }
        y += step;
    }
    if count == 0 {
        0.0
    } else {
        ((sum / count as f64) * 10_000.0).round() / 10_000.0
    }
}

fn infer_android_device_metadata(
    is_mock: bool,
    serial: Option<&str>,
    geom: &agent_android_protocol::ScreenGeometry,
    cached_meta: Option<(Option<String>, Option<String>)>,
) -> crate::trajectory::TrajectoryDeviceMetadata {
    let device_kind = if is_mock {
        "mock"
    } else if serial.is_some_and(|s| s.trim().starts_with("emulator-")) {
        "emulator"
    } else {
        "real_device"
    };
    let min_dp = geom.point_width.min(geom.point_height);
    let form_factor = if min_dp == 0 {
        "unknown"
    } else if min_dp >= 600 {
        "tablet"
    } else {
        "phone"
    };
    let (device_model, os_version) = cached_meta.unwrap_or((None, None));
    let locale = std::env::var("LC_ALL")
        .or_else(|_| std::env::var("LANG"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    crate::trajectory::TrajectoryDeviceMetadata {
        device_kind: Some(device_kind.to_string()),
        form_factor: Some(form_factor.to_string()),
        device_model,
        os_version,
        locale,
    }
}

fn ocr_elements_to_raw_boxes(ocr: &[UiElement]) -> Vec<RawOcrBox> {
    ocr.iter()
        .filter(|e| e.bounds.width > 0 && e.bounds.height > 0 && !e.label.trim().is_empty())
        .map(|e| {
            let (label, _) = redact_text_fast(&e.label, false);
            RawOcrBox {
                bounds: e.bounds,
                confidence: e.confidence.unwrap_or(1.0) as f32,
                label,
            }
        })
        .collect()
}

fn scale_vision_raw_between(
    raw: &mut VisionRawSnapshot,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    if src_w != dst_w || src_h != dst_h {
        for b in &mut raw.aether_boxes {
            b.bounds = scale_bbox_between(b.bounds, src_w, src_h, dst_w, dst_h);
        }
        for o in &mut raw.ocr_boxes {
            o.bounds = scale_bbox_between(o.bounds, src_w, src_h, dst_w, dst_h);
        }
        raw.input_canvas = Some([dst_w, dst_h]);
    }
    for o in &mut raw.ocr_boxes {
        let (red, changed) = redact_text_fast(&o.label, false);
        if changed {
            o.label = red;
        }
    }
}

impl AndroidClient {
    pub async fn devices(&self, include_mdns: bool) -> CoreResult<Value> {
        let devs = self.backend.list_devices().await?;
        let mut payload = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "backend": self.backend.backend_name(),
            "count": devs.len(),
            "devices": devs,
        });
        if include_mdns {
            let mdns = self.backend.list_mdns_services().await?;
            payload["mdns_services"] = serde_json::to_value(mdns)?;
        }
        Ok(payload)
    }

    pub async fn capabilities(&self) -> Value {
        let has_adb = AdbClient::default().resolve_adb_path().is_ok();
        let has_ffmpeg = find_ffmpeg_bin().is_some();
        let has_tess = find_tesseract_bin().is_some();
        let has_scrcpy_jar = find_scrcpy_server_jar().is_some()
            || cached_scrcpy_jar_path(&self.runtime_dir.join("cache")).is_file();
        let scrcpy_disabled = std::env::var("AGENT_ANDROID_DISABLE_SCRCPY")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let scrcpy_live_stream_ready = !scrcpy_disabled && has_scrcpy_jar;
        let onnx_vision_ready = onnx_compiled() && onnx_model_available(None);
        let ort_avail = ort_runtime_available();
        let exec_ep = active_execution_provider();
        let probed = self
            .backend
            .probe_helper_capabilities(self.serial.as_deref())
            .await;
        let backend_caps = self.backend.capabilities();
        let probe_bool = |key: &str| -> Value {
            if let Some(v) = probed
                .as_ref()
                .and_then(|p| p.get(key))
                .and_then(Value::as_bool)
            {
                return Value::Bool(v);
            }
            match backend_caps.get(key) {
                Some(Value::Bool(b)) => Value::Bool(*b),
                _ => Value::Null,
            }
        };
        let uhid_available = probe_bool("uhid_available");
        let audio_capture_supported = probe_bool("audio_capture_supported");
        let video_channel_supported = {
            let v = probe_bool("video_channel_supported");
            let v = if v.is_null() {
                probe_bool("video_channel_b")
            } else {
                v
            };
            // Embedded Helper DEX always ships Channel B live video unless explicitly
            // reported unsupported by a probed device.
            if v.is_null() { Value::Bool(true) } else { v }
        };
        let aoa_otg_usb_available = backend_caps
            .get("aoa_otg_usb_available")
            .or_else(|| backend_caps.get("aoa_otg"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let direct_adb_active = backend_caps
            .get("pure_rust_direct_adb")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut features = Map::new();
        for (k, v) in [
            ("adb_tcp_5037_direct", true),
            ("pure_rust_direct_adb", true),
            ("direct_adb_active", direct_adb_active),
            ("aoa_otg", aoa_otg_usb_available),
            ("aoa_otg_usb_available", aoa_otg_usb_available),
            ("aoa_otg_supported", true),
            ("uhid_available", uhid_available.as_bool().unwrap_or(false)),
            (
                "audio_capture_supported",
                audio_capture_supported.as_bool().unwrap_or(false),
            ),
            (
                "video_channel_b",
                video_channel_supported.as_bool().unwrap_or(false),
            ),
            (
                "video_channel_supported",
                video_channel_supported.as_bool().unwrap_or(false),
            ),
            ("input_fast_supported", true),
            ("vision_dag_supported", true),
            ("ort_runtime_available", ort_avail),
            ("embedded_mit_helper_dex", true),
            ("api34_readonly_dex_chmod400", true),
            ("samsung_semclipboard_sync", true),
            ("android8_11_inject_key", true),
            ("native_multitouch_pinch_drag", true),
            ("non_fling_scroll", true),
            ("headless_vdisplay", true),
            ("uiautomation_conflict_detection", true),
            ("raw_rgba_screencap", true),
            ("scrcpy_v5_protocol_codecs", true),
            ("scrcpy_builtin_h264_decoder", true),
            ("scrcpy_live_stream_ready", scrcpy_live_stream_ready),
            ("ime_safe_korean_typing", true),
            ("cobalt_som_badges", true),
            ("adaptive_som_v2", true),
            ("glimpse_zoom_crop", true),
            ("siglip2_int8_icon_semantics", true),
            ("fast_widget_keyboard_spinner_detectors", true),
            ("hybrid_ax_vision_fusion", true),
            ("onnx_vision_ready", onnx_vision_ready),
            ("pure_rust_template_color_matcher", true),
            ("pure_rust_feature_matcher", true),
            ("frame_ocr_cache", true),
            ("myers_ax_tree_diff", true),
            ("generation_pinned_refs", true),
            ("privacy_pii_redaction_and_screenshot_masking", true),
            ("contextual_ner_pii", true),
            ("four_orientation_and_vlm1000_coords", true),
            ("composable_and_or_wait", true),
            ("deterministic_task_eval", true),
            ("deep_sqlite_fs_content_eval", true),
            ("crash_safe_settings_journal", true),
            ("persistent_human_pause", true),
            ("monotonic_risk_ladder_and_idempotency", true),
            ("wait_ready_zero_screenshot", true),
            ("control_lock_fifo", true),
            ("cross_platform_daemon_ipc", true),
            ("quickjs_code_mode", cfg!(feature = "scripting")),
            ("mcp_four_schema_profiles", true),
        ] {
            features.insert(k.to_string(), Value::Bool(v));
        }
        json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "implementation": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "control_enabled": self.policy.allow_control,
            "read_only": !self.policy.allow_control,
            "strict_block": self.policy.strict_block,
            "paused": self.policy.is_paused(),
            "lock_package": self.policy.lock_package,
            "mock_mode": self.is_mock(),
            "scrcpy_live_stream_ready": scrcpy_live_stream_ready,
            "ort_runtime_available": ort_avail,
            "execution_provider": exec_ep,
            "pure_rust_direct_adb": true,
            "direct_adb_active": direct_adb_active,
            "aoa_otg": aoa_otg_usb_available,
            "aoa_otg_usb_available": aoa_otg_usb_available,
            "uhid_available": uhid_available,
            "audio_capture_supported": audio_capture_supported,
            "video_channel_b": video_channel_supported,
            "video_channel_supported": video_channel_supported,
            "binaries": {
                "adb": has_adb,
                "ffmpeg": has_ffmpeg,
                "tesseract": has_tess,
                "scrcpy_server_jar": has_scrcpy_jar,
            },
            "transports": backend_caps,
            "vision": vision_capabilities(),
            "siglip2": siglip2_status(None),
            "helper_dex_sha256": embedded_helper_dex_sha256(),
            "features": Value::Object(features),
        })
    }

    pub async fn doctor(&self, include_device: bool, serial: Option<&str>) -> CoreResult<Value> {
        let has_adb = AdbClient::default().resolve_adb_path().is_ok();
        let has_ffmpeg = find_ffmpeg_bin().is_some();
        let has_tess = find_tesseract_bin().is_some();
        let has_scrcpy = find_in_path(if cfg!(windows) {
            "scrcpy.exe"
        } else {
            "scrcpy"
        })
        .is_some();

        let mut hints: Vec<String> = Vec::new();
        if !has_adb && !self.is_mock() {
            hints.push(
                "Install Android Platform-Tools (`adb`) or set AGENT_ANDROID_ADB_PATH.".into(),
            );
        }
        let mut payload = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "implementation": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "host": {
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
            },
            "checks": {
                "adb_found": has_adb,
                "scrcpy_found": has_scrcpy,
                "ffmpeg_found": has_ffmpeg,
                "tesseract_found": has_tess,
                "helper_dex_embedded": true,
            },
            "vision": vision_capabilities(),
            "runtime_dir": self.runtime_dir.display().to_string(),
            "control_enabled": self.policy.allow_control,
            "read_only": !self.policy.allow_control,
            "strict_block": self.policy.strict_block,
            "lock_package": self.policy.lock_package,
            "mock_mode": self.is_mock(),
            "hints": hints,
        });

        if include_device {
            let dev = self.backend.doctor_device(self.eff_serial(serial)).await?;
            if let Some(dev_hints) = dev.get("hints").and_then(Value::as_array) {
                if let Some(arr) = payload.get_mut("hints").and_then(Value::as_array_mut) {
                    for h in dev_hints {
                        if !arr.contains(h) {
                            arr.push(h.clone());
                        }
                    }
                }
            }
            let dev_ok = dev.get("ok").and_then(Value::as_bool).unwrap_or(false);
            payload["device"] = dev;
            if !dev_ok {
                payload["ok"] = Value::Bool(false);
                payload["error"] = Value::String("DEVICE_DOCTOR_FAILED".into());
                payload["message"] =
                    Value::String("One or more Android device readiness checks failed.".into());
            }
        }
        Ok(payload)
    }

    pub async fn status(
        &self,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        let st = self.backend.get_status(self.eff_serial(serial)).await?;
        let cached_meta = (st.model.clone(), st.android_version.clone());
        *self.last_device_meta.lock().unwrap() = Some(cached_meta.clone());
        if self.trajectory.is_enabled() {
            self.trajectory
                .update_device_environment(infer_android_device_metadata(
                    self.is_mock(),
                    Some(&st.serial),
                    &st.geometry,
                    Some(cached_meta),
                ));
        }
        let lock = self.control_lock.status(session_key)?;
        let last_obs_id = self
            .last_obs
            .lock()
            .unwrap()
            .as_ref()
            .map(|o| o.observation_id.clone());
        let estop_rec = self.estop.status()?;
        let eff_q_serial = self.effective_quarantine_serial(Some(&st.serial));
        let q_rec = self.quarantine.status(&eff_q_serial)?;
        let q_val = json!({
            "quarantined": q_rec.is_some(),
            "serial_hash": HIDInputQuarantine::serial_hash_prefix(&eff_q_serial),
            "record": q_rec,
        });
        let pending_steering = self.steering.peek().unwrap_or_default();
        let mut val = serde_json::to_value(&st)?;
        if let Some(map) = val.as_object_mut() {
            map.insert("ok".into(), Value::Bool(true));
            map.insert(
                "outcome".into(),
                Value::String(Outcome::Done.as_str().into()),
            );
            map.insert(
                "control_enabled".into(),
                Value::Bool(self.policy.allow_control),
            );
            map.insert("read_only".into(), Value::Bool(!self.policy.allow_control));
            map.insert("strict_block".into(), Value::Bool(self.policy.strict_block));
            map.insert("paused".into(), Value::Bool(self.policy.is_paused()));
            map.insert("pause_reason".into(), json!(self.policy.pause_reason()));
            map.insert("lock_package".into(), json!(self.policy.lock_package));
            map.insert("control_lock".into(), serde_json::to_value(lock)?);
            map.insert(
                "keep_awake_active".into(),
                Value::Bool(self.keep_awake.is_active()),
            );
            let traj = self.trajectory.status();
            map.insert(
                "trajectory_capture_enabled".into(),
                Value::Bool(traj.enabled),
            );
            if let Some(sid) = traj.active_session_id {
                map.insert("trajectory_session_id".into(), Value::String(sid));
            }
            map.insert("last_observation_id".into(), json!(last_obs_id));
            map.insert("taint".into(), serde_json::to_value(self.taint.state())?);
            map.insert("estop".into(), serde_json::to_value(estop_rec)?);
            map.insert("quarantine".into(), q_val);
            map.insert(
                "pending_steering".into(),
                json!({
                    "count": pending_steering.len(),
                    "messages": pending_steering,
                }),
            );
        }
        Ok(val)
    }

    /// List device cameras via `scrcpy` camera enumeration (`id`, `facing`, `sizes`, `fps_ranges`).
    pub async fn list_cameras(&self, serial: Option<&str>) -> CoreResult<Value> {
        let cameras = self.backend.list_cameras(self.eff_serial(serial)).await?;
        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "count": cameras.len(),
            "cameras": cameras,
        }))
    }

    /// Capture a low-latency JPEG screenshot scaled to `max_dim`, reporting `elapsed_ms` and
    /// `within_budget` against `budget_ms`. Refuses `FLAG_SECURE` windows fail-closed.
    pub async fn screenshot_fast(
        &self,
        max_dim: u32,
        budget_ms: u64,
        output_path: Option<&str>,
        serial: Option<&str>,
    ) -> CoreResult<Value> {
        self.screenshot_fast_with_options(max_dim, budget_ms, output_path, serial, false)
            .await
    }

    /// Public variant of [`Self::screenshot_fast`] supporting runtime-dir confinement (for scripts/MCP).
    pub async fn screenshot_fast_confined(
        &self,
        max_dim: u32,
        budget_ms: u64,
        output_path: Option<&str>,
        serial: Option<&str>,
        restrict_output_to_runtime: bool,
    ) -> CoreResult<Value> {
        self.screenshot_fast_with_options(
            max_dim,
            budget_ms,
            output_path,
            serial,
            restrict_output_to_runtime,
        )
        .await
    }

    pub(super) async fn screenshot_fast_with_options(
        &self,
        max_dim: u32,
        budget_ms: u64,
        output_path: Option<&str>,
        serial: Option<&str>,
        restrict_output_to_runtime: bool,
    ) -> CoreResult<Value> {
        let started = Instant::now();
        let validated_out: Option<PathBuf> = match output_path {
            Some(raw) => Some(if restrict_output_to_runtime {
                validate_mcp_output_path(raw, &self.runtime_dir, ".jpg")?
            } else {
                PathBuf::from(raw)
            }),
            None => None,
        };
        let eff_serial = self.eff_serial(serial);
        let cap_timeout = Duration::from_millis(budget_ms.max(1000));
        let eff_max_dim = if max_dim == 0 {
            agent_android_vision::DEFAULT_INLINE_IMAGE_MAX_DIM
        } else {
            max_dim
        };

        let (jpeg_bytes, mime_type, fw, fh, src_w, src_h, capture_format) = if let Some(fast) = self
            .backend
            .capture_screen_fast(eff_serial, Some(cap_timeout))
            .await?
        {
            if fast.capture_blocked || fast.flag_secure {
                self.policy.record_policy_refusal();
                return Err(CoreError::policy(
                    "FLAG_SECURE_BLOCKED",
                    "Fast screenshot refused while FLAG_SECURE is active.",
                ));
            }
            if fast.rgb24.is_empty() {
                return Err(CoreError::coded(
                    "CAPTURE_EMPTY",
                    "Screen capture returned empty image bytes.",
                ));
            }
            let (bytes, mime, fw, fh) = encode_rgb24_inline_image_bytes(
                &fast.rgb24,
                fast.width,
                fast.height,
                Some("jpeg"),
                Some(eff_max_dim),
                Some(75),
            )?;
            (
                bytes,
                mime,
                fw,
                fh,
                fast.width,
                fast.height,
                fast.capture_format,
            )
        } else {
            let capture = self
                .backend
                .capture_screen(eff_serial, true, None, Some(cap_timeout))
                .await?;
            if capture.capture_blocked || capture.flag_secure {
                self.policy.record_policy_refusal();
                return Err(CoreError::policy(
                    "FLAG_SECURE_BLOCKED",
                    "Fast screenshot refused while FLAG_SECURE is active.",
                ));
            }
            if capture.png_bytes.is_empty() {
                return Err(CoreError::coded(
                    "CAPTURE_EMPTY",
                    "Screen capture returned empty image bytes.",
                ));
            }
            let (bytes, mime, fw, fh) = encode_inline_image_bytes(
                &capture.png_bytes,
                Some("jpeg"),
                Some(eff_max_dim),
                Some(75),
            )?;
            (
                bytes,
                mime,
                fw,
                fh,
                capture.width,
                capture.height,
                capture.capture_format,
            )
        };
        let saved_path = if let Some(path) = validated_out {
            write_private_bytes(&path, &jpeg_bytes)?;
            Some(path.display().to_string())
        } else {
            None
        };
        if self.trajectory.is_enabled() && !jpeg_bytes.is_empty() {
            let lease_snap = self
                .effective_lock_for_preflight(serial)
                .active_lease_snapshot()
                .ok()
                .flatten();
            self.trajectory
                .sync_with_lease(lease_snap.as_ref(), self.trajectory_halted_reason());
            self.trajectory.stage_artifact(
                "screenshot",
                "screenshot_fast",
                "jpg",
                &mime_type,
                &jpeg_bytes,
                Some(fw),
                Some(fh),
            );
        }
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "format": "jpeg",
            "mime_type": mime_type,
            "width": fw,
            "height": fh,
            "source_width": src_w,
            "source_height": src_h,
            "capture_format": capture_format,
            "max_dim": eff_max_dim,
            "budget_ms": budget_ms,
            "elapsed_ms": elapsed_ms,
            "within_budget": elapsed_ms <= budget_ms,
            "size_bytes": jpeg_bytes.len(),
            "image_base64": B64.encode(&jpeg_bytes),
            "image_path": saved_path,
        }))
    }

    pub async fn apps(
        &self,
        serial: Option<&str>,
        query: Option<&str>,
        include_system: bool,
    ) -> CoreResult<Value> {
        let items = self
            .backend
            .list_apps(self.eff_serial(serial), query, include_system)
            .await?;
        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "count": items.len(),
            "query": query,
            "include_system": include_system,
            "apps": items,
        }))
    }

    pub async fn icons(&self, serial: Option<&str>) -> CoreResult<Value> {
        let (mut ax, _toasts) = self
            .backend
            .dump_ax_tree(
                self.eff_serial(serial),
                true,
                false,
                None,
                Some(Duration::from_secs(10)),
            )
            .await?;
        let privacy_active = privacy_mode_env_enabled();
        if privacy_active {
            let mut store = self.pseudonyms.lock().unwrap();
            let _ = redact_ax_nodes(
                &mut ax.nodes,
                RedactionMode::Irreversible,
                Some(&mut *store),
            );
        }
        let icons: Vec<Value> = ax
            .nodes
            .iter()
            .filter(|n| !n.label.is_empty())
            .map(|n| {
                json!({
                    "ref": n.element_ref,
                    "label": n.label,
                    "role": n.role,
                    "package": n.package,
                    "resource_id": n.resource_id,
                    "bounds": n.bounds,
                })
            })
            .collect();
        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "source": format!("ax:{}", ax.source),
            "foreground_package": ax.foreground_package,
            "count": icons.len(),
            "icons": icons,
            "privacy_redacted": privacy_active,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn read(
        &self,
        serial: Option<&str>,
        app_only: bool,
        interactive_only: bool,
        include_empty: bool,
        include_raw: bool,
        max_elements: Option<usize>,
        display_id: Option<u32>,
    ) -> CoreResult<Value> {
        let (ax, mut toasts) = self
            .backend
            .dump_ax_tree(
                self.eff_serial(serial),
                interactive_only,
                include_empty,
                display_id,
                Some(Duration::from_secs(12)),
            )
            .await?;
        let perm_dialog = detect_permission_dialog(&ax.nodes);
        let mut nodes = ax.nodes;
        if app_only {
            if let Some(ref fg) = ax.foreground_package {
                nodes.retain(|n| n.package == *fg);
            }
        }
        if let Some(limit) = max_elements {
            nodes.truncate(limit);
        }
        let privacy_active = privacy_mode_env_enabled();
        if privacy_active {
            let mut store = self.pseudonyms.lock().unwrap();
            let _ = redact_ax_nodes(&mut nodes, RedactionMode::Irreversible, Some(&mut *store));
            let _ = redact_toasts(&mut toasts, RedactionMode::Irreversible, Some(&mut *store));
        }
        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "source": ax.source,
            "foreground_package": ax.foreground_package,
            "flag_secure": ax.flag_secure,
            "truncated": ax.truncated,
            "ime_bounds": ax.ime_bounds,
            "count": nodes.len(),
            "elements": nodes,
            "toasts": toasts,
            "privacy_redacted": privacy_active,
        });
        if let Some(id) = display_id {
            out["display_id"] = Value::Number(id.into());
        }
        if let Some(dlg) = perm_dialog {
            out["permission_dialog"] = dlg;
        }
        if include_raw {
            if privacy_active {
                out["raw_xml"] = Value::String("<REDACTED_IN_PRIVACY_MODE>".into());
            } else {
                out["raw_xml"] = json!(ax.raw_xml);
            }
        }
        if self.trajectory.is_enabled() {
            let lease_snap = self
                .effective_lock_for_preflight(serial)
                .active_lease_snapshot()
                .ok()
                .flatten();
            self.trajectory
                .sync_with_lease(lease_snap.as_ref(), self.trajectory_halted_reason());
            let traj_out = if privacy_active {
                out.clone()
            } else {
                let mut traj_nodes = nodes.clone();
                let mut traj_toasts = toasts.clone();
                let _ = redact_ax_nodes_fast(&mut traj_nodes);
                let _ = redact_toasts_fast(&mut traj_toasts);
                let mut redacted_out = out.clone();
                redacted_out["elements"] = json!(traj_nodes);
                redacted_out["toasts"] = json!(traj_toasts);
                redacted_out["privacy_redacted"] = Value::Bool(true);
                if include_raw {
                    redacted_out["raw_xml"] = Value::String("<REDACTED_IN_TRAJECTORY>".into());
                }
                redacted_out
            };
            self.trajectory
                .stage_json_artifact("ax_tree", "read_ax", &traj_out);
        }
        Ok(out)
    }

    /// Event-gated fast AX snapshot for live overlay streaming (`< 5ms` when unchanged,
    /// `~25–60ms` when changed — skips `dumpsys activity activities`).
    pub async fn read_fast(
        &self,
        serial: Option<&str>,
        since_seq: Option<u64>,
        display_id: Option<u32>,
    ) -> CoreResult<Value> {
        let fast = self
            .backend
            .dump_ax_fast(
                self.eff_serial(serial),
                since_seq,
                display_id,
                Some(Duration::from_secs(4)),
            )
            .await?;
        if fast.unchanged {
            let mut out = json!({
                "ok": true,
                "outcome": Outcome::Done.as_str(),
                "unchanged": true,
                "seq": fast.seq,
                "flag_secure_unknown": fast.flag_secure_unknown,
            });
            if let Some(did) = display_id {
                out["display_id"] = Value::Number(did.into());
            }
            return Ok(out);
        }
        let ax = fast.dump.unwrap_or(agent_android_protocol::AxDumpResult {
            nodes: Vec::new(),
            source: "helper_dex_fast".into(),
            raw_xml: None,
            foreground_package: None,
            flag_secure: fast.flag_secure_unknown,
            ime_bounds: None,
            truncated: false,
        });
        let mut nodes = ax.nodes;
        let mut toasts = fast.toasts;
        let privacy_active = privacy_mode_env_enabled();
        if privacy_active {
            let mut store = self.pseudonyms.lock().unwrap();
            let _ = redact_ax_nodes(&mut nodes, RedactionMode::Irreversible, Some(&mut *store));
            let _ = redact_toasts(&mut toasts, RedactionMode::Irreversible, Some(&mut *store));
        }
        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "unchanged": false,
            "seq": fast.seq,
            "source": ax.source,
            "foreground_package": ax.foreground_package,
            "flag_secure": ax.flag_secure,
            "flag_secure_unknown": fast.flag_secure_unknown,
            "truncated": ax.truncated,
            "ime_bounds": ax.ime_bounds,
            "count": nodes.len(),
            "elements": nodes,
            "toasts": toasts,
            "privacy_redacted": privacy_active,
        });
        if let Some(did) = display_id {
            out["display_id"] = Value::Number(did.into());
        }
        Ok(out)
    }

    /// Poll AX up to `max_wait` (capped at 4s) when a transient loading spinner or empty WebView
    /// shell is detected. Incurs zero extra latency when no loading indicator is present.
    pub(super) async fn settle_ax_loading_if_needed(
        &self,
        serial: Option<&str>,
        app_only: bool,
        display_id: Option<u32>,
        mut ax: agent_android_protocol::AxDumpResult,
        mut toasts: Vec<String>,
        max_wait: Duration,
    ) -> (agent_android_protocol::AxDumpResult, Vec<String>, bool, u64) {
        if detect_ax_loading_indicator(&ax.nodes).is_none() {
            return (ax, toasts, false, 0);
        }
        let budget = max_wait.min(MAX_AX_LOADING_SETTLE_WAIT);
        let started = Instant::now();
        let mut settled = false;
        while started.elapsed() < budget {
            tokio::time::sleep(Duration::from_millis(250)).await;
            if let Ok((next_ax, next_toasts)) = self
                .backend
                .dump_ax_tree(
                    serial,
                    app_only,
                    false,
                    display_id,
                    Some(Duration::from_secs(4)),
                )
                .await
            {
                ax = next_ax;
                toasts = next_toasts;
                if detect_ax_loading_indicator(&ax.nodes).is_none() {
                    settled = true;
                    break;
                }
            } else {
                break;
            }
        }
        let waited_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        (ax, toasts, settled, waited_ms)
    }

    /// Map AX nodes to active `@eN` refs from `last_obs` where available so `read_tree` and
    /// inline `fresh_state` payloads preserve clickable refs.
    pub(super) fn map_ax_nodes_to_cached_refs(&self, nodes: &[AxNode]) -> HashMap<usize, String> {
        let mut out = HashMap::new();
        let cached = self.last_obs.lock().unwrap().clone();
        let Some(obs) = cached else {
            return out;
        };
        for (idx, n) in nodes.iter().enumerate() {
            if let Some(el) = obs.elements.iter().find(|e| {
                !e.element_ref.is_empty()
                    && ((e.bounds.x - n.bounds.x).abs() <= 16
                        && (e.bounds.y - n.bounds.y).abs() <= 16
                        && (e.bounds.width - n.bounds.width).abs() <= 24
                        && (e.bounds.height - n.bounds.height).abs() <= 24)
                    && (e.resource_id.as_deref().unwrap_or("") == n.resource_id.as_str()
                        || (!e.label.trim().is_empty()
                            && e.label.trim().eq_ignore_ascii_case(n.label.trim())))
            }) {
                out.insert(idx, el.element_ref.clone());
            }
        }
        out
    }

    /// Build a compact inline `fresh_state` payload (DSL tree + candidate refs) for atomic
    /// error recovery on stale refs, missing selectors, or failed batches.
    pub(super) fn build_compact_fresh_state_from_nodes(
        &self,
        ax: &agent_android_protocol::AxDumpResult,
    ) -> Value {
        let mut nodes = ax.nodes.clone();
        if privacy_mode_env_enabled() {
            let mut store = self.pseudonyms.lock().unwrap();
            let _ = redact_ax_nodes(&mut nodes, RedactionMode::Irreversible, Some(&mut *store));
        }
        let ref_map = self.map_ax_nodes_to_cached_refs(&nodes);
        for (idx, r) in &ref_map {
            if let Some(node) = nodes.get_mut(*idx)
                && node.element_ref.is_none()
            {
                node.element_ref = Some(r.clone());
            }
        }
        let header = AxDslHeader {
            app: ax.foreground_package.clone(),
            keyboard_visible: ax.ime_bounds.is_some(),
            snapshot_rev: None,
            viewport: None,
        };
        let dsl = render_ax_dsl(
            &nodes,
            &header,
            &AxDslOptions {
                interactive_only: true,
                max_lines: Some(40),
                include_bounds: true,
                hoist_wrappers: true,
                group_rows: true,
                ..Default::default()
            },
        );
        let candidates: Vec<Value> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                (n.clickable || is_editable_ax_node(n) || n.checkable || n.scrollable)
                    && n.bounds.area() > 0
                    && (!n.label.trim().is_empty()
                        || !n.text.trim().is_empty()
                        || !n.content_desc.trim().is_empty()
                        || !n.resource_id.trim().is_empty())
            })
            .take(12)
            .map(|(idx, n)| {
                let lbl = if !n.label.trim().is_empty() {
                    n.label.trim()
                } else if !n.text.trim().is_empty() {
                    n.text.trim()
                } else {
                    n.content_desc.trim()
                };
                let cx = n.bounds.x + n.bounds.width / 2;
                let cy = n.bounds.y + n.bounds.height / 2;
                let mut item = json!({
                    "role": n.role,
                    "label": lbl,
                    "center": [cx, cy],
                });
                if let Some(r) = ref_map.get(&idx) {
                    item["ref"] = Value::String(r.clone());
                }
                if !n.resource_id.trim().is_empty() {
                    item["resource_id"] = Value::String(n.resource_id.clone());
                }
                item
            })
            .collect();
        json!({
            "foreground_package": ax.foreground_package,
            "keyboard_visible": ax.ime_bounds.is_some(),
            "tree": dsl.tree,
            "total_nodes": dsl.total_nodes,
            "shown_nodes": dsl.shown_nodes,
            "candidates": candidates,
        })
    }

    /// Render the live Accessibility tree as compact Aside-style indented DSL with optional
    /// `query`, `scope`, `interactive_only`, `max_depth`, `max_lines` (80/20 truncation),
    /// 4s loading auto-settle, and structural `+/-/~` auto-diffing.
    pub async fn read_tree(&self, opts: &ReadTreeOptions) -> CoreResult<Value> {
        let eff_serial = self.eff_serial(opts.serial.as_deref());
        let (ax0, toasts0) = self
            .backend
            .dump_ax_tree(
                eff_serial,
                opts.app_only,
                false,
                opts.display_id,
                Some(Duration::from_secs(12)),
            )
            .await?;
        let (ax, mut toasts, loading_settled, loading_wait_ms) = if opts.settle_loading {
            self.settle_ax_loading_if_needed(
                eff_serial,
                opts.app_only,
                opts.display_id,
                ax0,
                toasts0,
                MAX_AX_LOADING_SETTLE_WAIT,
            )
            .await
        } else {
            (ax0, toasts0, false, 0)
        };
        let mut nodes = ax.nodes;
        let privacy_active = privacy_mode_env_enabled();
        if privacy_active {
            let mut store = self.pseudonyms.lock().unwrap();
            let _ = redact_ax_nodes(&mut nodes, RedactionMode::Irreversible, Some(&mut *store));
            let _ = redact_toasts(&mut toasts, RedactionMode::Irreversible, Some(&mut *store));
        }

        let ref_map = self.map_ax_nodes_to_cached_refs(&nodes);
        for (idx, r) in &ref_map {
            if let Some(node) = nodes.get_mut(*idx)
                && node.element_ref.is_none()
            {
                node.element_ref = Some(r.clone());
            }
        }
        let rev = {
            let guard = self.last_obs.lock().unwrap();
            guard.as_ref().map(|o| format!("s{}", o.refs_generation))
        };
        let header = AxDslHeader {
            app: ax.foreground_package.clone(),
            keyboard_visible: ax.ime_bounds.is_some(),
            snapshot_rev: rev.clone(),
            viewport: None,
        };
        let dsl_opts = AxDslOptions {
            query: opts.query.clone(),
            scope: opts.scope.clone(),
            interactive_only: opts.interactive_only,
            max_depth: opts.max_depth,
            max_lines: opts.max_lines,
            include_bounds: opts.include_bounds,
            hoist_wrappers: true,
            group_rows: true,
        };
        let snap = render_ax_dsl(&nodes, &header, &dsl_opts);
        let mode = opts
            .diff_mode
            .as_deref()
            .and_then(DiffMode::parse)
            .unwrap_or(DiffMode::Auto);
        let cache_key = dsl_cache_key(&self.runtime_dir, eff_serial, opts.display_id);
        let prev = get_last_ax_dsl_snapshot(&cache_key);
        let fg_changed = prev
            .as_ref()
            .and_then(|p| p.app.as_deref())
            .zip(ax.foreground_package.as_deref())
            .is_some_and(|(a, b)| a != b);
        let diff = diff_ax_dsl_snapshots(
            prev.as_ref().map(|p| &p.snap),
            &snap,
            prev.as_ref().and_then(|p| p.rev.as_deref()),
            rev.as_deref(),
            fg_changed,
            mode,
        );
        // Only overwrite the baseline snapshot when not filtered by query/scope so follow-up
        // full/auto diffs compare full screen trees cleanly.
        if opts.query.is_none() && opts.scope.is_none() {
            set_last_ax_dsl_snapshot(
                cache_key,
                snap.clone(),
                ax.foreground_package.clone(),
                rev.clone(),
            );
        }

        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "format": "tree",
            "source": ax.source,
            "foreground_package": ax.foreground_package,
            "flag_secure": ax.flag_secure,
            "keyboard_visible": ax.ime_bounds.is_some(),
            "diff_mode": opts.diff_mode.as_deref().unwrap_or("auto"),
            "rendered_mode": diff.mode,
            "rendered_as_diff": diff.mode != "full",
            "tree": diff.text,
            "additions": diff.additions,
            "removals": diff.removals,
            "changes": diff.modifications,
            "ui_changed": diff.screen_changed,
            "total_nodes": snap.total_nodes,
            "shown_nodes": snap.shown_nodes,
            "truncated_lines": snap.truncated_lines,
            "focused_ref": snap.focused_ref,
            "loading_settled": loading_settled,
            "loading_wait_ms": loading_wait_ms,
            "toasts": toasts,
            "privacy_redacted": privacy_active,
        });
        if let Some(did) = opts.display_id {
            out["display_id"] = Value::Number(did.into());
        }
        Ok(out)
    }

    pub async fn find(
        &self,
        selector: &Value,
        serial: Option<&str>,
        include_empty: bool,
        limit: Option<usize>,
        unique: bool,
        display_id: Option<u32>,
    ) -> CoreResult<Value> {
        let query = SelectorQuery::parse_value(selector)?;
        let (ax, _toasts) = self
            .backend
            .dump_ax_tree(
                self.eff_serial(serial),
                false,
                include_empty,
                display_id,
                Some(Duration::from_secs(12)),
            )
            .await?;
        let mut matches: Vec<AxNode> = query.find_matches(&ax.nodes).into_iter().cloned().collect();
        if let Some(lim) = limit {
            matches.truncate(lim);
        }
        if unique && matches.len() != 1 {
            if matches.is_empty() {
                return Err(CoreError::with_details(
                    "ELEMENT_NOT_FOUND",
                    "Expected unique match, found 0 node(s).",
                    None,
                    query.explain(&ax.nodes),
                ));
            }
            return Err(CoreError::coded(
                "AMBIGUOUS_SELECTOR",
                format!("Expected unique match, found {} node(s).", matches.len()),
            ));
        }
        let privacy_active = privacy_mode_env_enabled();
        if privacy_active {
            let mut store = self.pseudonyms.lock().unwrap();
            let _ = redact_ax_nodes(&mut matches, RedactionMode::Irreversible, Some(&mut *store));
        }
        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "source": ax.source,
            "count": matches.len(),
            "matches": matches,
            "privacy_redacted": privacy_active,
        });
        if let Some(id) = display_id {
            out["display_id"] = Value::Number(id.into());
        }
        Ok(out)
    }

    /// Pure-Rust visual template matching (NCC + IoU NMS), ORB feature matching
    /// (`match_feature_png` / `match_features_multi_png`), or RGB color-region matching
    /// against a live screenshot (confining `template_path` to runtime dir over MCP).
    #[allow(clippy::too_many_arguments)]
    pub async fn find_visual(
        &self,
        serial: Option<&str>,
        template_path: Option<&str>,
        color_rgb: Option<&str>,
        tolerance: Option<u8>,
        min_score: Option<f64>,
        max_matches: Option<usize>,
        display_id: Option<u32>,
        restrict_template_to_runtime: bool,
        method: Option<&str>,
    ) -> CoreResult<Value> {
        let opts = FindVisualOptions {
            serial: serial.map(ToString::to_string),
            template_path: template_path.map(ToString::to_string),
            template_paths: Vec::new(),
            color_rgb: color_rgb.map(ToString::to_string),
            tolerance,
            min_score,
            max_matches,
            display_id,
            restrict_template_to_runtime,
            method: method.map(ToString::to_string),
            ..Default::default()
        };
        self.find_visual_with_options(&opts).await
    }

    /// Extended visual matching entry point supporting batch templates (`match_templates_batch_png`),
    /// multi-instance feature matching (`match_features_multi_png`), `green_mask`, `scale_ref_width`,
    /// `homography`, `order_by`, and `result_index`.
    pub async fn find_visual_with_options(&self, opts: &FindVisualOptions) -> CoreResult<Value> {
        let tmpl_opt = opts
            .template_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let batch_tmpls: Vec<&str> = opts
            .template_paths
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let color_opt = opts
            .color_rgb
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if tmpl_opt.is_none() && batch_tmpls.is_empty() && color_opt.is_none() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "find_visual requires `template_path`, `template_paths`, or `color_rgb`.",
            ));
        }

        let eff_method = match opts
            .method
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(m) => {
                let low = m.to_ascii_lowercase();
                if !matches!(low.as_str(), "template" | "feature" | "color") {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Unsupported find_visual method '{m}' (expected template|feature|color)."
                        ),
                    ));
                }
                low
            }
            None => {
                if tmpl_opt.is_some() || !batch_tmpls.is_empty() {
                    "template".to_string()
                } else {
                    "color".to_string()
                }
            }
        };

        if matches!(eff_method.as_str(), "template" | "feature")
            && tmpl_opt.is_none()
            && batch_tmpls.is_empty()
        {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("find_visual method '{eff_method}' requires `template_path`."),
            ));
        }
        if eff_method == "feature" && tmpl_opt.is_none() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "find_visual method 'feature' requires a single `template_path`.",
            ));
        }
        if eff_method == "color" && color_opt.is_none() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "find_visual method 'color' requires `color_rgb`.",
            ));
        }

        let resolve_tmpl_path = |raw: &str| -> CoreResult<PathBuf> {
            if opts.restrict_template_to_runtime {
                validate_mcp_output_path(raw, &self.runtime_dir, ".png")
            } else {
                Ok(PathBuf::from(raw))
            }
        };

        // Validate template paths BEFORE capturing screen so invalid/escaping paths fail fast!
        let resolved_template: Option<PathBuf> = tmpl_opt.map(resolve_tmpl_path).transpose()?;
        let mut resolved_batch_templates: Vec<PathBuf> = Vec::with_capacity(batch_tmpls.len());
        if !batch_tmpls.is_empty() {
            if let Some(ref single) = resolved_template {
                resolved_batch_templates.push(single.clone());
            }
            for raw in batch_tmpls {
                resolved_batch_templates.push(resolve_tmpl_path(raw)?);
            }
        }
        let parsed_color: Option<[u8; 3]> = color_opt.map(parse_rgb_spec).transpose()?;

        let capture = self
            .backend
            .capture_screen(
                self.eff_serial(opts.serial.as_deref()),
                true,
                opts.display_id,
                Some(Duration::from_secs(10)),
            )
            .await?;
        if capture.capture_blocked || capture.png_bytes.is_empty() {
            return Err(CoreError::policy(
                "FLAG_SECURE_BLOCKED",
                "Screen capture is blocked by FLAG_SECURE; visual matching cannot run.",
            ));
        }

        if eff_method == "feature" {
            let tmpl_path = resolved_template.as_ref().expect("checked above");
            let tmpl_bytes = read_private_bytes(tmpl_path)?.ok_or_else(|| {
                CoreError::coded(
                    "TEMPLATE_NOT_FOUND",
                    format!("Template PNG not found: {}", tmpl_path.display()),
                )
            })?;
            let mut f_opts = FeatureMatchOptions {
                homography: opts.homography,
                ..FeatureMatchOptions::default()
            };
            if let Some(th) = opts.min_score {
                f_opts.min_inlier_ratio = th.clamp(0.0, 1.0);
            }
            let max_res = opts.max_matches.unwrap_or(5).clamp(1, 50);
            let use_multi = opts.multi || opts.max_matches.is_some_and(|m| m > 1);
            let matched = if use_multi {
                match_features_multi_png(&capture.png_bytes, &tmpl_bytes, &f_opts, max_res)?
            } else {
                match_feature_png(&capture.png_bytes, &tmpl_bytes, &f_opts)?
                    .into_iter()
                    .collect()
            };
            let matches: Vec<Value> = matched
                .into_iter()
                .filter(|m| opts.min_score.is_none_or(|th| m.score >= th))
                .filter_map(|m| serde_json::to_value(m).ok())
                .collect();
            let mut out = json!({
                "ok": true,
                "outcome": Outcome::Done.as_str(),
                "mode": "feature",
                "multi": use_multi,
                "homography": opts.homography,
                "template_path": tmpl_path.display().to_string(),
                "min_score": f_opts.min_inlier_ratio,
                "width": capture.width,
                "height": capture.height,
                "count": matches.len(),
                "matches": matches,
            });
            if let Some(id) = opts.display_id {
                out["display_id"] = Value::Number(id.into());
            }
            return Ok(out);
        }

        if eff_method == "template" {
            let threshold = opts.min_score.unwrap_or(0.85);
            let max_res = opts.max_matches.unwrap_or(5).clamp(1, 50);
            let t_opts = TemplateMatchOptions {
                green_mask: opts.green_mask,
                scale_ref_width: opts.scale_ref_width,
                order_by: opts.order_by,
                result_index: opts.result_index,
                ..TemplateMatchOptions::default()
            };
            if !resolved_batch_templates.is_empty() {
                let mut tmpl_bytes_list = Vec::with_capacity(resolved_batch_templates.len());
                for p in &resolved_batch_templates {
                    let bytes = read_private_bytes(p)?.ok_or_else(|| {
                        CoreError::coded(
                            "TEMPLATE_NOT_FOUND",
                            format!("Template PNG not found: {}", p.display()),
                        )
                    })?;
                    tmpl_bytes_list.push(bytes);
                }
                let batch_hits = match_templates_batch_png(
                    &capture.png_bytes,
                    &tmpl_bytes_list,
                    threshold,
                    &t_opts,
                )?;
                let mut matches = Vec::new();
                let mut batch_results = Vec::with_capacity(batch_hits.len());
                for (idx, hit_opt) in batch_hits.into_iter().enumerate() {
                    let path_str = resolved_batch_templates[idx].display().to_string();
                    if let Some(hit) = hit_opt {
                        let mut v = serde_json::to_value(&hit)?;
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("template_index".into(), json!(idx));
                            obj.insert("template_path".into(), json!(path_str));
                        }
                        batch_results.push(v.clone());
                        matches.push(v);
                    } else {
                        batch_results.push(Value::Null);
                    }
                }
                let mut out = json!({
                    "ok": true,
                    "outcome": Outcome::Done.as_str(),
                    "mode": "template_batch",
                    "template_paths": resolved_batch_templates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                    "min_score": threshold,
                    "green_mask": opts.green_mask,
                    "scale_ref_width": opts.scale_ref_width,
                    "order_by": opts.order_by,
                    "result_index": opts.result_index,
                    "width": capture.width,
                    "height": capture.height,
                    "count": matches.len(),
                    "matches": matches,
                    "batch_results": batch_results,
                });
                if let Some(id) = opts.display_id {
                    out["display_id"] = Value::Number(id.into());
                }
                return Ok(out);
            }

            let tmpl_path = resolved_template.as_ref().expect("checked above");
            let tmpl_bytes = read_private_bytes(tmpl_path)?.ok_or_else(|| {
                CoreError::coded(
                    "TEMPLATE_NOT_FOUND",
                    format!("Template PNG not found: {}", tmpl_path.display()),
                )
            })?;
            let matches = match_template_png_with_options(
                &capture.png_bytes,
                &tmpl_bytes,
                threshold,
                max_res,
                t_opts,
            )?;
            let mut out = json!({
                "ok": true,
                "outcome": Outcome::Done.as_str(),
                "mode": "template",
                "template_path": tmpl_path.display().to_string(),
                "min_score": threshold,
                "green_mask": opts.green_mask,
                "scale_ref_width": opts.scale_ref_width,
                "order_by": opts.order_by,
                "result_index": opts.result_index,
                "width": capture.width,
                "height": capture.height,
                "count": matches.len(),
                "matches": matches,
            });
            if let Some(id) = opts.display_id {
                out["display_id"] = Value::Number(id.into());
            }
            return Ok(out);
        }

        let rgb = parsed_color.expect("checked above");
        let tol = opts.tolerance.unwrap_or(16);
        let rgb_min = [
            rgb[0].saturating_sub(tol),
            rgb[1].saturating_sub(tol),
            rgb[2].saturating_sub(tol),
        ];
        let rgb_max = [
            rgb[0].saturating_add(tol),
            rgb[1].saturating_add(tol),
            rgb[2].saturating_add(tol),
        ];
        let max_res = opts.max_matches.unwrap_or(5).clamp(1, 50);
        let blobs = match_color_regions_png(&capture.png_bytes, rgb_min, rgb_max, 4)?;
        let matches: Vec<Value> = blobs
            .into_iter()
            .take(max_res)
            .map(|(bounds, pixel_count)| {
                json!({
                    "bounds": bounds,
                    "center": bounds.center(),
                    "pixel_count": pixel_count,
                    "score": 1.0,
                })
            })
            .collect();
        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "mode": "color",
            "color_rgb": rgb,
            "tolerance": tol,
            "width": capture.width,
            "height": capture.height,
            "count": matches.len(),
            "matches": matches,
        });
        if let Some(id) = opts.display_id {
            out["display_id"] = Value::Number(id.into());
        }
        Ok(out)
    }

    /// Parse and execute a declarative [`VisionDag`] against a privacy-redacted screenshot and
    /// UI elements (strictly refusing `FLAG_SECURE` and sensitive/financial apps).
    pub async fn run_vision_dag(
        &self,
        dag_json: &str,
        entry_node: Option<&str>,
        max_steps: usize,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.run_vision_dag_with_options(
            dag_json,
            entry_node,
            max_steps,
            false,
            serial,
            session_key,
        )
        .await
    }

    /// Execute a declarative [`VisionDag`]:
    /// - `execute == false` (default): single-frame read-only recognition DAG.
    /// - `execute == true`: MaaFramework-style multi-frame reactive loop (`execute_vision_dag_loop`)
    ///   with priority interrupt handlers and policy-gated `act()` dispatch.
    pub async fn run_vision_dag_with_options(
        &self,
        dag_json: &str,
        entry_node: Option<&str>,
        max_steps: usize,
        execute: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.run_vision_dag_with_control(
            dag_json,
            entry_node,
            max_steps,
            execute,
            serial,
            session_key,
            false,
            None,
            None,
        )
        .await
    }

    /// Execute a declarative [`VisionDag`] with full control-plane threading
    /// (`confirm_risky`, `control_epoch`, `approval_receipt`) for reactive `execute == true` runs.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_vision_dag_with_control(
        &self,
        dag_json: &str,
        entry_node: Option<&str>,
        max_steps: usize,
        execute: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
        confirm_risky: bool,
        control_epoch: Option<u64>,
        approval_receipt: Option<crate::approval::ApprovalReceipt>,
    ) -> CoreResult<Value> {
        if execute {
            self.enforce_control_enabled_and_not_paused("vision_dag_execute")?;
        }
        let dag = VisionDag::from_json_str(dag_json)?;
        let entry = entry_node
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| dag.nodes.contains_key("entry").then_some("entry"))
            .or_else(|| dag.nodes.keys().next().map(String::as_str))
            .ok_or_else(|| CoreError::coded("INVALID_PARAMS", "VisionDag has no nodes."))?;
        let eff_ser = self.eff_serial(serial);
        let mut fg_pkgs = self
            .backend
            .get_foreground_state(eff_ser)
            .await
            .map(|fg| fg.visible_packages)
            .unwrap_or_default();
        if let Ok(st) = self.backend.get_status(eff_ser).await {
            if st.flag_secure {
                self.policy.record_policy_refusal();
                return Err(CoreError::policy(
                    "FLAG_SECURE_BLOCKED",
                    "Vision DAG refused because FLAG_SECURE is active.",
                ));
            }
            if let Some(fg) = st.foreground_package {
                if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(&fg)) {
                    fg_pkgs.push(fg);
                }
            }
        }
        if let Some(sens) = fg_pkgs.iter().find(|p| self.policy.is_sensitive_package(p)) {
            self.policy.record_policy_refusal();
            return Err(CoreError::policy_with_details(
                "PACKAGE_SCOPE_BLOCKED",
                format!("Vision DAG refused while user-blocked package '{sens}' is visible."),
                json!({ "package": sens }),
            ));
        }
        let elements_mode = if dag
            .nodes
            .values()
            .any(|node| recognition_spec_uses_vision(&node.recognition))
        {
            "hybrid"
        } else {
            "auto"
        };

        if execute {
            self.enforce_control_enabled_and_not_paused("vision_dag_execute")?;
            enum DriverReq {
                Capture(std::sync::mpsc::SyncSender<VisionResult<DagFrame>>),
                Perform(DagCommand, std::sync::mpsc::SyncSender<VisionResult<()>>),
            }
            struct ChannelDagDriver {
                tx: tokio::sync::mpsc::UnboundedSender<DriverReq>,
                started: Instant,
            }
            impl DagFrameDriver for ChannelDagDriver {
                fn capture(&mut self) -> VisionResult<DagFrame> {
                    let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                    self.tx.send(DriverReq::Capture(rtx)).map_err(|_| {
                        VisionError::InvalidArgs("DAG capture bridge closed.".into())
                    })?;
                    rrx.recv().map_err(|_| {
                        VisionError::InvalidArgs("DAG capture reply dropped.".into())
                    })?
                }
                fn perform(&mut self, command: &DagCommand) -> VisionResult<()> {
                    let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
                    self.tx
                        .send(DriverReq::Perform(command.clone(), rtx))
                        .map_err(|_| {
                            VisionError::InvalidArgs("DAG perform bridge closed.".into())
                        })?;
                    rrx.recv().map_err(|_| {
                        VisionError::InvalidArgs("DAG perform reply dropped.".into())
                    })?
                }
                fn now_ms(&mut self) -> u64 {
                    u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
                }
                fn sleep_ms(&mut self, ms: u64) {
                    std::thread::sleep(Duration::from_millis(
                        ms.min(agent_android_vision::dag::MAX_DAG_DELAY_MS),
                    ));
                }
            }

            let (req_tx, mut req_rx) = tokio::sync::mpsc::unbounded_channel::<DriverReq>();
            let dag_owned = dag.clone();
            let entry_owned = entry.to_string();
            let loop_opts = DagLoopOptions {
                max_steps: max_steps.max(1),
                max_ticks: (max_steps.max(1) * 4).clamp(4, 128),
                default_timeout_ms: 2_500,
                tick_interval_ms: 150,
            };
            let worker = std::thread::spawn(move || {
                let mut driver = ChannelDagDriver {
                    tx: req_tx,
                    started: Instant::now(),
                };
                execute_vision_dag_loop(&dag_owned, &entry_owned, &mut driver, &loop_opts)
            });

            let mut captured_core_err: Option<CoreError> = None;
            let mut fatal_core_err: Option<CoreError> = None;
            while let Some(req) = req_rx.recv().await {
                match req {
                    DriverReq::Capture(reply) => {
                        let cap_res: CoreResult<DagFrame> = async {
                            let (obs, _) = self
                                .observe(&ObserveOptions {
                                    serial: eff_ser.map(ToString::to_string),
                                    elements_mode: Some(elements_mode.into()),
                                    privacy_redact: Some(true),
                                    ..Default::default()
                                })
                                .await?;
                            if obs["capture_blocked"].as_bool().unwrap_or(false)
                                || obs["flag_secure"].as_bool().unwrap_or(false)
                            {
                                self.policy.record_policy_refusal();
                                return Err(CoreError::policy(
                                    "FLAG_SECURE_BLOCKED",
                                    "Vision DAG refused capture because FLAG_SECURE is active.",
                                ));
                            }
                            if let Some(fg) = obs["foreground_package"].as_str() {
                                if self.policy.is_sensitive_package(fg) {
                                    self.policy.record_policy_refusal();
                                    return Err(CoreError::policy_with_details(
                                        "PACKAGE_SCOPE_BLOCKED",
                                        format!("Vision DAG refused on user-blocked package '{fg}'."),
                                        json!({ "package": fg }),
                                    ));
                                }
                            }
                            if let Some(cached) = self.last_obs.lock().unwrap().as_ref() {
                                if let Some((sens, _ratio)) = sensitive_packages_by_area(
                                    &self.policy,
                                    &cached.ax_nodes,
                                    cached.width,
                                    cached.height,
                                    0.15,
                                )
                                .into_iter()
                                .next()
                                {
                                    self.policy.record_policy_refusal();
                                    return Err(CoreError::policy_with_details(
                                        "PACKAGE_SCOPE_BLOCKED",
                                        format!(
                                            "Vision DAG refused while user-blocked overlay package '{sens}' is visible."
                                        ),
                                        json!({ "package": sens }),
                                    ));
                                }
                            }
                            if let Ok(fg_state) = self.backend.get_foreground_state(eff_ser).await {
                                if let Some(sens) = fg_state
                                    .visible_packages
                                    .iter()
                                    .find(|p| self.policy.is_sensitive_package(p))
                                {
                                    self.policy.record_policy_refusal();
                                    return Err(CoreError::policy_with_details(
                                        "PACKAGE_SCOPE_BLOCKED",
                                        format!(
                                            "Vision DAG refused while user-blocked package '{sens}' is visible."
                                        ),
                                        json!({ "package": sens }),
                                    ));
                                }
                            }
                            let png_path = obs["image_path"].as_str().ok_or_else(|| {
                                CoreError::coded(
                                    "CAPTURE_EMPTY",
                                    "Vision DAG screenshot missing.",
                                )
                            })?;
                            let png = read_private_bytes(Path::new(png_path))?
                                .ok_or_else(|| {
                                    CoreError::coded(
                                        "CAPTURE_EMPTY",
                                        format!("Redacted screenshot missing at {png_path}."),
                                    )
                                })?;
                            let elements: Vec<UiElement> =
                                serde_json::from_value(obs["elements"].clone()).unwrap_or_default();
                            Ok(DagFrame { png, elements })
                        }
                        .await;
                        let mut stop_now = false;
                        let vision_res = match cap_res {
                            Ok(frame) => {
                                captured_core_err = None;
                                Ok(frame)
                            }
                            Err(err) => {
                                let msg = err.to_string();
                                if err.exit_code() == EXIT_POLICY
                                    || err.outcome() == Outcome::Unknown
                                {
                                    fatal_core_err = Some(err);
                                    stop_now = true;
                                } else {
                                    captured_core_err = Some(err);
                                }
                                Err(VisionError::InvalidArgs(msg))
                            }
                        };
                        let _ = reply.send(vision_res);
                        if stop_now {
                            break;
                        }
                    }
                    DriverReq::Perform(cmd, reply) => {
                        let mut act = AndroidAction {
                            serial: eff_ser.map(ToString::to_string),
                            session_key: session_key.map(ToString::to_string),
                            confirm_risky,
                            control_epoch,
                            approval_receipt: approval_receipt.clone(),
                            ..Default::default()
                        };
                        match cmd {
                            DagCommand::Tap { x, y } => {
                                act.action = "tap".into();
                                act.x = Some(f64::from(x));
                                act.y = Some(f64::from(y));
                            }
                            DagCommand::Swipe {
                                x1,
                                y1,
                                x2,
                                y2,
                                duration_ms,
                            } => {
                                act.action = "swipe".into();
                                act.x = Some(f64::from(x1));
                                act.y = Some(f64::from(y1));
                                act.x2 = Some(f64::from(x2));
                                act.y2 = Some(f64::from(y2));
                                act.duration = Some(duration_ms as f64 / 1000.0);
                            }
                            DagCommand::TypeText { text } => {
                                act.action = "type".into();
                                act.text = Some(text);
                            }
                            DagCommand::PressKey { key } => {
                                act.action = "press_key".into();
                                act.key = Some(key);
                            }
                        }
                        let mut stop_now = false;
                        let perf_res = match self.act(&act).await {
                            Ok(_) => {
                                captured_core_err = None;
                                Ok(())
                            }
                            Err(err) => {
                                let msg = err.to_string();
                                if err.exit_code() == EXIT_POLICY
                                    || err.outcome() == Outcome::Unknown
                                {
                                    fatal_core_err = Some(err);
                                    stop_now = true;
                                } else {
                                    captured_core_err = Some(err);
                                }
                                Err(VisionError::InvalidArgs(msg))
                            }
                        };
                        let _ = reply.send(perf_res);
                        if stop_now {
                            break;
                        }
                    }
                }
            }
            drop(req_rx);
            let worker_res = worker
                .join()
                .map_err(|_| CoreError::coded("VISION_DAG_PANIC", "Vision DAG worker panicked."))?;
            if let Some(fatal_err) = fatal_core_err {
                return Err(fatal_err);
            }
            let loop_res = match worker_res {
                Ok(r) => r,
                Err(v_err) => {
                    if let Some(core_err) = captured_core_err {
                        return Err(core_err);
                    }
                    return Err(CoreError::from(v_err));
                }
            };
            return Ok(json!({
                "ok": matches!(
                    loop_res.outcome,
                    agent_android_vision::DagLoopOutcome::Completed
                        | agent_android_vision::DagLoopOutcome::Stopped
                ),
                "outcome": Outcome::Done.as_str(),
                "mode": "reactive_loop",
                "loop_outcome": loop_res.outcome,
                "entry_node": loop_res.entry_node,
                "final_node": loop_res.final_node,
                "final_bounds": loop_res.final_bounds,
                "steps_executed": loop_res.steps_executed,
                "ticks_executed": loop_res.ticks,
                "interrupts_fired": loop_res.interrupts_fired,
                "elapsed_ms": loop_res.elapsed_ms,
                "trace": loop_res.trace,
            }));
        }
        let (obs, _) = self
            .observe(&ObserveOptions {
                serial: eff_ser.map(ToString::to_string),
                elements_mode: Some(elements_mode.into()),
                privacy_redact: Some(true),
                ..Default::default()
            })
            .await?;
        if obs["capture_blocked"].as_bool().unwrap_or(false)
            || obs["flag_secure"].as_bool().unwrap_or(false)
        {
            return Err(CoreError::policy(
                "FLAG_SECURE_BLOCKED",
                "Vision DAG refused because FLAG_SECURE blocked screen capture.",
            ));
        }
        if let Some(fg) = obs["foreground_package"].as_str() {
            if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(fg)) {
                fg_pkgs.push(fg.to_string());
            }
        }
        if let Some(cached) = self.last_obs.lock().unwrap().as_ref() {
            for (pkg, _) in sensitive_packages_by_area(
                &self.policy,
                &cached.ax_nodes,
                cached.width.max(1080),
                cached.height.max(2400),
                0.15,
            ) {
                if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(&pkg)) {
                    fg_pkgs.push(pkg);
                }
            }
        }
        if let Some(sens) = fg_pkgs.iter().find(|p| self.policy.is_sensitive_package(p)) {
            return Err(CoreError::policy_with_details(
                "PACKAGE_SCOPE_BLOCKED",
                format!("Vision DAG refused while user-blocked package '{sens}' is visible."),
                json!({ "package": sens }),
            ));
        }
        let png_path = obs["image_path"].as_str().ok_or_else(|| {
            CoreError::coded(
                "CAPTURE_EMPTY",
                "Vision DAG could not obtain redacted screenshot path from observe().",
            )
        })?;
        let png_bytes = read_private_bytes(Path::new(png_path))?.ok_or_else(|| {
            CoreError::coded(
                "CAPTURE_EMPTY",
                format!("Redacted screenshot missing at {png_path}."),
            )
        })?;
        let elements: Vec<UiElement> =
            serde_json::from_value(obs["elements"].clone()).unwrap_or_default();
        let dag_res = execute_vision_dag(&dag, entry, &png_bytes, &elements, max_steps.max(1))?;
        Ok(json!({
            "ok": dag_res.matched,
            "outcome": Outcome::Done.as_str(),
            "matched": dag_res.matched,
            "entry_node": dag_res.entry_node,
            "final_node": dag_res.final_node,
            "final_bounds": dag_res.final_bounds,
            "steps_executed": dag_res.steps_executed,
            "trace": dag_res.trace,
            "observation_id": obs["observation_id"],
            "width": obs["width"],
            "height": obs["height"],
        }))
    }

    /// Inspect or populate cached pure-Rust dependencies (`scrcpy` JAR or `vision` ONNX models).
    /// Never performs network access when `allow_download == false`.
    pub async fn setup_component(
        &self,
        component: &str,
        allow_download: bool,
    ) -> CoreResult<Value> {
        self.setup_component_with_options(component, allow_download, false)
            .await
    }

    /// Upgrade of [`Self::setup_component`] supporting `build_prototypes` (`setup vision --build-prototypes`).
    pub async fn setup_component_with_options(
        &self,
        component: &str,
        allow_download: bool,
        build_prototypes: bool,
    ) -> CoreResult<Value> {
        self.setup_component_with_tier(
            component,
            allow_download,
            build_prototypes,
            VisionModelTier::Full,
        )
        .await
    }

    /// Upgrade of [`Self::setup_component_with_options`] supporting tiered vision downloads
    /// (`VisionModelTier::Core` ~110 MiB vs `VisionModelTier::Full`).
    pub async fn setup_component_with_tier(
        &self,
        component: &str,
        allow_download: bool,
        build_prototypes: bool,
        tier: VisionModelTier,
    ) -> CoreResult<Value> {
        let comp = component.trim().to_ascii_lowercase();
        let cache_dir = self.runtime_dir.join("cache");
        match comp.as_str() {
            "scrcpy" => self.setup_scrcpy(&cache_dir, allow_download).await,
            "vision" => {
                self.setup_vision_with_tier(allow_download, build_prototypes, tier)
                    .await
            }
            "all" => {
                let sc = self.setup_scrcpy(&cache_dir, allow_download).await?;
                let vis = self
                    .setup_vision_with_tier(allow_download, build_prototypes, tier)
                    .await?;
                Ok(json!({
                    "ok": true,
                    "outcome": Outcome::Done.as_str(),
                    "component": "all",
                    "tier": tier.as_str(),
                    "allow_download": allow_download,
                    "build_prototypes": build_prototypes,
                    "scrcpy": sc,
                    "vision": vis,
                }))
            }
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported setup component '{other}' (expected scrcpy|vision|all)."),
            )),
        }
    }

    pub(super) async fn setup_scrcpy(
        &self,
        cache_dir: &Path,
        allow_download: bool,
    ) -> CoreResult<Value> {
        match resolve_or_cache_scrcpy_server_jar(cache_dir, allow_download).await {
            Ok(status) => Ok(json!({
                "ok": true,
                "outcome": Outcome::Done.as_str(),
                "component": "scrcpy",
                "installed": true,
                "ready": true,
                "version": SCRCPY_CACHE_SERVER_VERSION,
                "expected_sha256": SCRCPY_SERVER_SHA256,
                "source": status.source,
                "path": status.path.display().to_string(),
                "sha256_verified": status.sha256_verified,
                "allow_download": allow_download,
            })),
            Err(err) if !allow_download => Ok(json!({
                "ok": true,
                "outcome": Outcome::Done.as_str(),
                "component": "scrcpy",
                "installed": false,
                "ready": false,
                "version": SCRCPY_CACHE_SERVER_VERSION,
                "expected_sha256": SCRCPY_SERVER_SHA256,
                "source": "missing",
                "expected_path": cached_scrcpy_jar_path(cache_dir).display().to_string(),
                "sha256_verified": false,
                "allow_download": false,
                "hint": err.hint().unwrap_or("Pass allow_download=true to download and verify scrcpy-server."),
            })),
            Err(err) => Err(CoreError::Protocol(err)),
        }
    }

    #[cfg(test)]
    pub(super) async fn setup_vision(
        &self,
        allow_download: bool,
        build_prototypes: bool,
    ) -> CoreResult<Value> {
        self.setup_vision_with_tier(allow_download, build_prototypes, VisionModelTier::Full)
            .await
    }

    pub(super) async fn setup_vision_with_tier(
        &self,
        allow_download: bool,
        build_prototypes: bool,
        tier: VisionModelTier,
    ) -> CoreResult<Value> {
        let model_dir = resolve_model_dir(None);
        self.setup_vision_in_dir_with_tier(&model_dir, allow_download, build_prototypes, tier)
            .await
    }

    /// Inspect or download pinned vision models into `model_dir` over pure-Rust HTTPS
    /// (`tokio-rustls` + `webpki-roots`, verifying exact SHA-256 before atomic `0600` rename),
    /// and optionally materialize `icon_cls/icon_prototypes.json` (`0600`) with explicit
    /// encoder provenance (`PROTOTYPE_ENCODER_DINOV2` or `PROTOTYPE_ENCODER_PROCEDURAL`).
    pub async fn setup_vision_in_dir(
        &self,
        model_dir: &Path,
        allow_download: bool,
        build_prototypes: bool,
    ) -> CoreResult<Value> {
        self.setup_vision_in_dir_with_tier(
            model_dir,
            allow_download,
            build_prototypes,
            VisionModelTier::Full,
        )
        .await
    }

    /// Tiered variant of [`Self::setup_vision_in_dir`]: `VisionModelTier::Core` (~110 MiB:
    /// AetherUI Nano + PP-OCRv5 det/rec/dict) or `VisionModelTier::Full` (all pinned models).
    pub async fn setup_vision_in_dir_with_tier(
        &self,
        model_dir: &Path,
        allow_download: bool,
        build_prototypes: bool,
        tier: VisionModelTier,
    ) -> CoreResult<Value> {
        let tier_specs = vision_models_for_tier(tier);
        let mut downloaded_ids: Vec<&'static str> = Vec::new();
        if allow_download {
            ensure_private_dir(model_dir)?;
            for spec in &tier_specs {
                if spec.url.is_empty() || spec.sha256.is_empty() {
                    continue;
                }
                if verify_installed_model(spec, Some(model_dir)) {
                    continue;
                }
                let max_bytes = ((spec.size_hint_mb as usize).max(32) * 2) * 1024 * 1024;
                let dest = model_dir.join(spec.filename);
                download_https_verified_to_file(
                    spec.url,
                    &dest,
                    spec.sha256,
                    max_bytes,
                    Duration::from_secs(120),
                )
                .await?;
                downloaded_ids.push(spec.id);
            }
        }

        let mut prototypes_built: Option<usize> = None;
        let mut prototypes_path: Option<String> = None;
        let mut prototypes_source: Option<&'static str> = None;
        let mut prototypes_encoder: Option<&'static str> = None;

        if build_prototypes {
            let crops = build_procedural_prototype_crops();
            let proto_path = model_dir.join(ICON_CLS_PROTOTYPES_FILENAME);
            let (used_onnx, prototypes) = if let Some(onnx_protos) =
                embed_prototype_crops(Some(model_dir), &crops)
                && onnx_protos.len() == crops.len()
            {
                (true, onnx_protos)
            } else {
                let proc_protos = crops
                    .iter()
                    .map(|(label, crop)| IconPrototype {
                        label: label.clone(),
                        embedding: procedural_crop_descriptor(crop),
                    })
                    .collect();
                (false, proc_protos)
            };

            let encoder_tag = if used_onnx {
                PROTOTYPE_ENCODER_DINOV2
            } else {
                PROTOTYPE_ENCODER_PROCEDURAL
            };
            write_prototypes_json_with_encoder(&proto_path, &prototypes, encoder_tag)?;
            prototypes_built = Some(prototypes.len());
            prototypes_path = Some(proto_path.display().to_string());
            prototypes_encoder = Some(encoder_tag);
            prototypes_source = Some(if used_onnx {
                "dinov2_onnx"
            } else {
                "procedural_offline"
            });
        }

        let tier_ids: std::collections::HashSet<&'static str> =
            tier_specs.iter().map(|s| s.id).collect();
        let statuses = check_installed_models(Some(model_dir));
        let mut ready_count = 0usize;
        let mut required_ready = 0usize;
        let required_total = tier_specs.iter().filter(|m| !m.url.is_empty()).count();
        let models: Vec<Value> = statuses
            .into_iter()
            .map(|st| {
                if st.installed {
                    ready_count += 1;
                }
                let spec = VISION_MODEL_MANIFEST.iter().find(|m| m.id == st.id);
                let in_tier = tier_ids.contains(st.id);
                // Locally generated assets (e.g. `icon_cls_prototypes`) have no download URL or
                // pinned digest: report presence only and never treat them as a hard requirement.
                let local_only = spec.is_some_and(|s| s.url.is_empty());
                if st.installed && !local_only && in_tier {
                    required_ready += 1;
                }
                let sha_ok = st.installed
                    && !local_only
                    && spec.is_some_and(|s| verify_installed_model(s, Some(model_dir)));
                json!({
                    "id": st.id,
                    "filename": st.filename,
                    "in_tier": in_tier,
                    "installed": st.installed,
                    "size_bytes": st.size_bytes,
                    "sha256_verified": sha_ok,
                    "local_only": local_only,
                    "url": spec.filter(|m| !m.url.is_empty()).map(|m| m.url),
                    "sha256": spec.filter(|m| !m.sha256.is_empty()).map(|m| m.sha256),
                    "license": spec.map(|m| m.license),
                    "size_hint_mb": spec.map(|m| m.size_hint_mb),
                })
            })
            .collect();
        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "component": "vision",
            "tier": tier.as_str(),
            "model_dir": model_dir.display().to_string(),
            "allow_download": allow_download,
            "build_prototypes": build_prototypes,
            "downloaded": downloaded_ids,
            "manifest_count": models.len(),
            "ready_count": ready_count,
            "required_count": required_total,
            "ready": required_ready == required_total,
            "models": models,
        });
        if let Some(count) = prototypes_built {
            out["prototypes_built"] = Value::Number(count.into());
        }
        if let Some(path) = prototypes_path {
            out["prototypes_path"] = Value::String(path);
        }
        if let Some(src) = prototypes_source {
            out["prototypes_source"] = Value::String(src.to_string());
        }
        if let Some(enc) = prototypes_encoder {
            out["prototypes_encoder"] = Value::String(enc.to_string());
        }
        Ok(out)
    }

    /// Inspect installed vision models in `model_dir` (or resolved default model dir).
    pub async fn models_status(
        &self,
        model_dir: Option<&Path>,
        tier: VisionModelTier,
    ) -> CoreResult<Value> {
        let dir = resolve_model_dir(model_dir);
        let mut res = self
            .setup_vision_in_dir_with_tier(&dir, false, false, tier)
            .await?;
        if let Some(obj) = res.as_object_mut() {
            obj.insert("operation".into(), Value::String("status".into()));
        }
        Ok(res)
    }

    /// Download vision models for `tier` (`core` ~110 MiB or `full`) into `model_dir`.
    pub async fn models_download(
        &self,
        model_dir: Option<&Path>,
        tier: VisionModelTier,
        build_prototypes: bool,
    ) -> CoreResult<Value> {
        let dir = resolve_model_dir(model_dir);
        let mut res = self
            .setup_vision_in_dir_with_tier(&dir, true, build_prototypes, tier)
            .await?;
        if let Some(obj) = res.as_object_mut() {
            obj.insert("operation".into(), Value::String("download".into()));
        }
        Ok(res)
    }

    /// Verify SHA-256 digests of all installed manifest models in `model_dir`.
    pub fn models_verify(&self, model_dir: Option<&Path>) -> CoreResult<Value> {
        let dir = resolve_model_dir(model_dir);
        let statuses = check_installed_models(Some(&dir));
        let mut verified = 0usize;
        let mut failed: Vec<String> = Vec::new();
        let mut missing: Vec<String> = Vec::new();
        let mut models: Vec<Value> = Vec::with_capacity(statuses.len());
        for st in statuses {
            let spec = VISION_MODEL_MANIFEST.iter().find(|m| m.id == st.id);
            let local_only = spec.is_some_and(|s| s.url.is_empty());
            let sha_ok = if !st.installed {
                if !local_only {
                    missing.push(st.id.to_string());
                }
                false
            } else if local_only {
                true
            } else if spec.is_some_and(|s| verify_installed_model(s, Some(&dir))) {
                verified += 1;
                true
            } else {
                failed.push(st.id.to_string());
                false
            };
            models.push(json!({
                "id": st.id,
                "filename": st.filename,
                "installed": st.installed,
                "local_only": local_only,
                "sha256_verified": sha_ok,
                "size_bytes": st.size_bytes,
            }));
        }
        Ok(json!({
            "ok": failed.is_empty(),
            "outcome": Outcome::Done.as_str(),
            "operation": "verify",
            "model_dir": dir.display().to_string(),
            "verified_count": verified,
            "failed": failed,
            "missing": missing,
            "models": models,
        }))
    }

    /// Remove cached vision model files declared in [`VISION_MODEL_MANIFEST`] from `model_dir`
    /// without following symlinks.
    pub fn models_clear(&self, model_dir: Option<&Path>) -> CoreResult<Value> {
        let dir = resolve_model_dir(model_dir);
        let mut removed: Vec<String> = Vec::new();
        let mut reclaimed_bytes: u64 = 0;
        for spec in VISION_MODEL_MANIFEST {
            let path = dir.join(spec.filename);
            if let Ok(meta) = std::fs::symlink_metadata(&path)
                && !meta.file_type().is_symlink()
                && meta.is_file()
            {
                let len = meta.len();
                if std::fs::remove_file(&path).is_ok() {
                    removed.push(spec.id.to_string());
                    reclaimed_bytes = reclaimed_bytes.saturating_add(len);
                }
            }
        }
        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "operation": "clear",
            "model_dir": dir.display().to_string(),
            "removed": removed,
            "removed_count": removed.len(),
            "reclaimed_bytes": reclaimed_bytes,
        }))
    }

    /// Execute the strictly zero-mutation Live Read-Only QA Harness.
    pub async fn run_qa_read_only(&self, serial: Option<&str>) -> CoreResult<Value> {
        crate::qa_harness::run_qa_read_only(self, serial).await
    }

    /// Capture screenshot + AX/Vision/OCR elements + optional Cobalt SoM + grid + diff + inline JPEG.
    pub async fn observe(
        &self,
        opts: &ObserveOptions,
    ) -> CoreResult<(Value, Option<InlineImageBlock>)> {
        let direct_step_token = if self.trajectory.is_enabled()
            && !crate::trajectory::current_call_context().in_outer_step
        {
            let lease_snap = self
                .effective_lock_for_preflight(opts.serial.as_deref())
                .active_lease_snapshot()
                .ok()
                .flatten();
            let halted = self.trajectory_halted_reason();
            self.trajectory
                .check_lease_expiry(lease_snap.as_ref(), halted);
            if halted.is_none() {
                self.trajectory
                    .begin_step("direct", None, lease_snap.as_ref())
            } else {
                None
            }
        } else {
            None
        };
        let res = if let Some(ref tok) = direct_step_token {
            let ctx = crate::trajectory::TrajectoryCallContext {
                in_outer_step: true,
                source: "direct",
                parent_seq: self.trajectory.current_next_seq(),
                step_id: Some(tok.step_id()),
                suppress_unchanged_screenshots: false,
            };
            crate::trajectory::TRAJECTORY_CALL_CONTEXT
                .scope(ctx, Box::pin(self.observe_inner(opts, true)))
                .await
        } else {
            Box::pin(self.observe_inner(opts, true)).await
        };
        if let Some(tok) = direct_step_token {
            let req_val = serde_json::to_value(opts).unwrap_or(Value::Null);
            match &res {
                Ok((payload, _)) => {
                    self.trajectory.finish_step(
                        Some(tok),
                        crate::trajectory::StepRecordInput {
                            method: "observe".to_string(),
                            peer_pid: None,
                            peer_uid: None,
                            mcp_meta: None,
                            request: req_val,
                            ok: true,
                            error_code: None,
                            error_message: None,
                            response: Some(payload.clone()),
                        },
                    );
                }
                Err(err) => {
                    self.trajectory.finish_step(
                        Some(tok),
                        crate::trajectory::StepRecordInput {
                            method: "observe".to_string(),
                            peer_pid: None,
                            peer_uid: None,
                            mcp_meta: None,
                            request: req_val,
                            ok: false,
                            error_code: Some(err.code().to_string()),
                            error_message: Some(err.to_string()),
                            response: None,
                        },
                    );
                }
            }
        }
        res
    }

    pub(super) async fn observe_inner(
        &self,
        opts: &ObserveOptions,
        drain_steering: bool,
    ) -> CoreResult<(Value, Option<InlineImageBlock>)> {
        let observe_started = Instant::now();
        let takeover_gen = self.takeover_guard.current_generation();
        let scrcpy_opts = build_scrcpy_stream_options(opts)?;
        let raw_mode = opts
            .elements_mode
            .as_deref()
            .unwrap_or("auto")
            .trim()
            .to_ascii_lowercase();
        let mode = match raw_mode.as_str() {
            "aether" | "detect" => "vision",
            "vision+ocr" | "vision_ocr" | "vision-ocr" => "vision+ocr",
            other => other,
        };
        if !matches!(
            mode,
            "auto" | "ax" | "vision" | "hybrid" | "vision+ocr" | "ocr" | "none"
        ) {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "Unsupported elements_mode '{raw_mode}' (expected auto|ax|vision|hybrid|vision+ocr|ocr|none)."
                ),
            ));
        }

        let validated_out: Option<PathBuf> = match opts.output_path.as_deref() {
            Some(raw) => Some(if opts.restrict_output_to_runtime {
                validate_mcp_output_path(raw, &self.runtime_dir, ".png")?
            } else {
                PathBuf::from(raw)
            }),
            None => None,
        };

        let target_serial = self.eff_serial(opts.serial.as_deref());
        let mut wait_stable_meta: Option<Value> = None;

        let ax_cooling_down = self
            .tree_busy_until
            .lock()
            .unwrap()
            .is_some_and(|until| Instant::now() < until);
        let want_ax_parallel = !opts.wait_stable
            && (matches!(mode, "ax" | "hybrid") || (mode == "auto" && !ax_cooling_down));

        let mut prefetched_ax: Option<
            CoreResult<(agent_android_protocol::AxDumpResult, Vec<String>)>,
        > = None;

        let cap_t0 = Instant::now();
        let cap_done_at: Option<Instant>;
        let mut ax_done_at: Option<Instant> = None;
        let capture = if opts.wait_stable {
            let timeout =
                Duration::from_secs_f64(opts.stable_timeout.unwrap_or(4.0).clamp(0.3, 30.0));
            let settle =
                Duration::from_secs_f64(opts.stable_settle.unwrap_or(0.6).clamp(0.1, 10.0));
            let start = Instant::now();
            let mut anchor_frame = self
                .backend
                .capture_screen_with_options(
                    target_serial,
                    !opts.prefer_png,
                    opts.display_id,
                    Some(Duration::from_secs(10)),
                    scrcpy_opts.as_ref(),
                )
                .await?;
            let mut latest_frame = anchor_frame.clone();
            let mut quiet_since: Option<Instant> = None;
            let mut settled = false;
            let mut settle_tier: Option<&'static str> = None;
            let mut prev_skel: Option<Vec<UiElement>> = None;
            let mut polls = 1u32;
            let mut last_diff = 1.0f64;
            while start.elapsed() < timeout && !latest_frame.capture_blocked {
                tokio::time::sleep(Duration::from_millis(250)).await;
                let curr = self
                    .backend
                    .capture_screen_with_options(
                        target_serial,
                        !opts.prefer_png,
                        opts.display_id,
                        Some(Duration::from_secs(10)),
                        scrcpy_opts.as_ref(),
                    )
                    .await?;
                polls += 1;
                if curr.capture_blocked {
                    latest_frame = curr;
                    break;
                }
                let dims_changed =
                    anchor_frame.width != curr.width || anchor_frame.height != curr.height;
                // Decode errors MUST default to 1.0 (unstable), never 0.0!
                last_diff = if dims_changed {
                    1.0
                } else {
                    frame_diff_ratio(&anchor_frame.png_bytes, &curr.png_bytes, 0.06, 12)
                        .unwrap_or(1.0)
                };
                latest_frame = curr.clone();

                // Check for empty 0-child WebView shell (still loading web content -> not settled!)
                let mut empty_webview_shell = false;
                if last_diff <= 0.005 && !matches!(mode, "none" | "ocr" | "vision" | "vision+ocr") {
                    if let Ok((ax_chk, _)) = self
                        .backend
                        .dump_ax_tree(
                            target_serial,
                            false,
                            false,
                            opts.display_id,
                            Some(Duration::from_secs(3)),
                        )
                        .await
                    {
                        empty_webview_shell = has_empty_webview_shell(&ax_chk.nodes);
                    }
                }

                if last_diff <= 0.005 && !empty_webview_shell {
                    // Freeze `anchor_frame` while quiet so slow animations/drifts accumulate vs anchor!
                    settle_tier = Some("pixel");
                    let qs = quiet_since.get_or_insert_with(Instant::now);
                    if qs.elapsed() >= settle {
                        settled = true;
                        break;
                    }
                } else if last_diff <= 0.08
                    && !dims_changed
                    && !matches!(mode, "none" | "ocr" | "vision" | "vision+ocr")
                {
                    // Update anchor only on diff > threshold or dim change
                    anchor_frame = curr;
                    // Tier 2 settle: ignore ticking clock/cursor text changes when AX skeleton is stable
                    if let Ok((ax, _)) = self
                        .backend
                        .dump_ax_tree(
                            target_serial,
                            false,
                            false,
                            opts.display_id,
                            Some(Duration::from_secs(4)),
                        )
                        .await
                    {
                        let webview_empty = has_empty_webview_shell(&ax.nodes);
                        let curr_skel: Vec<UiElement> = ax
                            .nodes
                            .into_iter()
                            .enumerate()
                            .map(|(i, n)| ax_node_to_ui_element(i, n, &ax.source))
                            .collect();
                        let skel_same = !webview_empty
                            && prev_skel.as_ref().is_some_and(|p| {
                                structural_skeleton_equal_ignoring_chrome(
                                    p,
                                    &curr_skel,
                                    latest_frame.height as i32,
                                )
                            });
                        prev_skel = Some(curr_skel);
                        if skel_same {
                            settle_tier = Some("structural_skeleton");
                            let qs = quiet_since.get_or_insert_with(Instant::now);
                            if qs.elapsed() >= settle {
                                settled = true;
                                break;
                            }
                        } else {
                            quiet_since = None;
                            settle_tier = None;
                        }
                    } else {
                        quiet_since = None;
                        settle_tier = None;
                    }
                } else {
                    anchor_frame = curr;
                    quiet_since = None;
                    settle_tier = None;
                    prev_skel = None;
                }
            }
            wait_stable_meta = Some(json!({
                "settled": settled,
                "settle_tier": settle_tier,
                "polls": polls,
                "elapsed_s": (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
                "last_diff_ratio": last_diff,
            }));
            cap_done_at = Some(Instant::now());
            latest_frame
        } else if want_ax_parallel {
            let ((cap_res, cap_at), (ax_res, ax_at)) = tokio::join!(
                async {
                    let r = self
                        .backend
                        .capture_screen_with_options(
                            target_serial,
                            !opts.prefer_png,
                            opts.display_id,
                            Some(Duration::from_secs(10)),
                            scrcpy_opts.as_ref(),
                        )
                        .await;
                    (r, Instant::now())
                },
                async {
                    let r = self
                        .backend
                        .dump_ax_tree(
                            target_serial,
                            false,
                            false,
                            opts.display_id,
                            Some(Duration::from_secs(10)),
                        )
                        .await;
                    (r, Instant::now())
                },
            );
            cap_done_at = Some(cap_at);
            ax_done_at = Some(ax_at);
            prefetched_ax = Some(ax_res);
            cap_res?
        } else {
            let frame = self
                .backend
                .capture_screen_with_options(
                    target_serial,
                    !opts.prefer_png,
                    opts.display_id,
                    Some(Duration::from_secs(10)),
                    scrcpy_opts.as_ref(),
                )
                .await?;
            cap_done_at = Some(Instant::now());
            frame
        };
        if self.trajectory.is_enabled() {
            self.trajectory.stage_step_timing(
                "screencapture",
                u64::try_from(cap_t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            );
            if let Some(ref fg) = capture.foreground_package {
                self.trajectory.stage_foreground_app(fg.clone());
            }
        }

        // Physical display dimensions (`capture.geometry`) are the authoritative coordinate space
        // for touch injection and Accessibility bounds. Downscaled live video captures (`scrcpy` /
        // Helper Channel B) may produce a smaller image (`capture.width x capture.height`), so we
        // map vision/OCR outputs UP to `(disp_w, disp_h)` and map image crops/masks/SoM overlays
        // DOWN to the captured image's pixel space.
        let disp_w = if capture.geometry.width > 0 {
            capture.geometry.width
        } else {
            capture.width
        };
        let disp_h = if capture.geometry.height > 0 {
            capture.geometry.height
        } else {
            capture.height
        };

        let mut elements: Vec<UiElement> = Vec::new();
        let mut elements_source = "none".to_string();
        let mut ax_fallback_reason: Option<String> = None;
        let mut perm_dialog: Option<Value> = None;
        let mut raw_ax_nodes: Vec<AxNode> = Vec::new();
        let mut ime_bounds: Option<AxBounds> = None;
        let mut toasts: Vec<String> = Vec::new();
        let mut ax_quality_val: Option<Value> = None;
        let ocr_lang = opts.ocr_lang.as_deref().unwrap_or("eng");

        let already_verified_non_blank = capture.capture_format == "helper_video_channel_b"
            || capture.capture_format.starts_with("scrcpy_live_");
        let screen_blank = !capture.capture_blocked
            && !capture.png_bytes.is_empty()
            && !already_verified_non_blank
            && is_blank_screenshot(&capture.png_bytes);
        let screen_state = if capture.capture_blocked {
            "secure_blocked"
        } else if screen_blank {
            "blank"
        } else {
            "normal"
        };

        let raw_cap_sha256 = {
            let mut rh = Sha256::new();
            rh.update(&capture.png_bytes);
            sha256_digest_hex(rh.finalize().as_slice())
        };

        let mut onnx_vision_error: Option<String> = None;
        let traj_enabled = self.trajectory.is_enabled();
        let isolate_host_onnx_cache =
            self.is_mock() && std::env::var_os(agent_android_vision::MODEL_DIR_ENV).is_none();
        let mut vision_raw_opt: Option<VisionRawSnapshot> = None;
        let mut vision_ran_detector = false;
        let mut cached_rgb: Option<image::RgbImage> = None;

        let elements_t0 = Instant::now();
        if !capture.capture_blocked && mode != "none" {
            let need_ax = matches!(mode, "ax" | "hybrid") || (mode == "auto" && !ax_cooling_down);
            let mut ax_elems = Vec::new();
            let mut ax_src = String::new();
            if ax_cooling_down && mode == "auto" {
                ax_fallback_reason = Some("AX_BUSY_COOLDOWN".into());
            }
            if need_ax {
                let ax_res = match prefetched_ax {
                    Some(res) => res,
                    None => {
                        let r = self
                            .backend
                            .dump_ax_tree(
                                target_serial,
                                false,
                                false,
                                opts.display_id,
                                Some(Duration::from_secs(10)),
                            )
                            .await;
                        ax_done_at = Some(Instant::now());
                        r
                    }
                };
                match ax_res {
                    Ok((ax_raw, ax_toasts_raw)) => {
                        let (ax, ax_toasts, _settled, _waited) = if opts.wait_stable
                            || (!self.is_mock()
                                && detect_ax_loading_indicator(&ax_raw.nodes).is_some())
                        {
                            self.settle_ax_loading_if_needed(
                                target_serial,
                                false,
                                opts.display_id,
                                ax_raw,
                                ax_toasts_raw,
                                MAX_AX_LOADING_SETTLE_WAIT,
                            )
                            .await
                        } else {
                            (ax_raw, ax_toasts_raw, false, 0)
                        };
                        *self.tree_busy_until.lock().unwrap() = None;
                        perm_dialog = detect_permission_dialog(&ax.nodes);
                        toasts = ax_toasts;
                        ax_src = ax.source;
                        ime_bounds = ax.ime_bounds;
                        raw_ax_nodes = ax.nodes.clone();
                        ax_elems = ax
                            .nodes
                            .into_iter()
                            .enumerate()
                            .map(|(i, n)| ax_node_to_ui_element(i, n, &ax_src))
                            .collect();
                        if !capture.png_bytes.is_empty() {
                            let icon_indices: Vec<usize> = ax_elems
                                .iter()
                                .enumerate()
                                .filter(|&(i, el)| {
                                    el.label.trim().is_empty()
                                        && (el.role == "image"
                                            || raw_ax_nodes.get(i).is_some_and(|n| {
                                                n.class_name.contains("ImageView")
                                                    || n.class_name.contains("ImageButton")
                                            }))
                                })
                                .map(|(i, _)| i)
                                .collect();
                            if !icon_indices.is_empty() {
                                if cached_rgb.is_none() {
                                    if let Ok(dyn_img) = image::load_from_memory(&capture.png_bytes)
                                    {
                                        cached_rgb = Some(dyn_img.to_rgb8());
                                    }
                                }
                                if let Some(ref rgb_img) = cached_rgb {
                                    let mut candidates: Vec<UiElement> = icon_indices
                                        .iter()
                                        .map(|&i| {
                                            let mut c = ax_elems[i].clone();
                                            c.bounds = scale_bbox_between(
                                                c.bounds,
                                                disp_w,
                                                disp_h,
                                                rgb_img.width(),
                                                rgb_img.height(),
                                            );
                                            c.center = c.bounds.center();
                                            c.role = raw_ax_nodes
                                                .get(i)
                                                .map(|n| n.class_name.clone())
                                                .filter(|cls| {
                                                    cls.contains("ImageView")
                                                        || cls.contains("ImageButton")
                                                })
                                                .unwrap_or_else(|| "icon".to_string());
                                            c
                                        })
                                        .collect();
                                    let labeled =
                                        label_unlabeled_ax_icons(rgb_img, &mut candidates)
                                            + classify_icons_siglip2(
                                                rgb_img,
                                                &mut candidates,
                                                None,
                                                None,
                                            );
                                    if labeled > 0 {
                                        for (pos, &orig_idx) in icon_indices.iter().enumerate() {
                                            if !candidates[pos].label.trim().is_empty() {
                                                ax_elems[orig_idx].label =
                                                    candidates[pos].label.clone();
                                                if let Some(raw_node) =
                                                    raw_ax_nodes.get_mut(orig_idx)
                                                {
                                                    raw_node.label = candidates[pos].label.clone();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(err) => {
                        if err.code() == "AX_IDLE_TIMEOUT" {
                            *self.tree_busy_until.lock().unwrap() =
                                Some(Instant::now() + Duration::from_secs(5));
                        }
                        ax_fallback_reason = Some(err.code().to_string());
                    }
                }
            }

            let ax_quality = if !ax_elems.is_empty() {
                let q = assess_ax_tree_quality(&ax_elems, disp_w, disp_h);
                ax_quality_val = serde_json::to_value(&q).ok();
                Some(q)
            } else {
                None
            };

            let ocr_roi = opts.region.map_or_else(
                || BBox::new(0, 0, 0, 0),
                |r| {
                    let sr = scale_region_between(r, disp_w, disp_h, capture.width, capture.height);
                    BBox::new(sr.x as i32, sr.y as i32, sr.width as i32, sr.height as i32)
                },
            );
            let run_ocr_sync = move |cache_arc: &Arc<Mutex<FrameOcrCache>>,
                                     sha: &str,
                                     png: &[u8],
                                     lang: &str|
                  -> Vec<UiElement> {
                if png.is_empty() {
                    return Vec::new();
                }
                let mut cache = cache_arc.lock().unwrap();
                if isolate_host_onnx_cache {
                    let eng = agent_android_vision::TesseractOcrEngine {
                        min_confidence: 35.0,
                    };
                    agent_android_vision::run_ocr_cached_with_engine(
                        &eng, &mut cache, sha, png, ocr_roi, lang,
                    )
                    .unwrap_or_default()
                } else {
                    run_ocr_cached(&mut cache, sha, png, ocr_roi, lang).unwrap_or_default()
                }
            };

            match mode {
                "ax" => {
                    elements = ax_elems;
                    elements_source = if ax_src.is_empty() {
                        "none".into()
                    } else {
                        ax_src
                    };
                }
                "ocr" => {
                    let cache_arc = Arc::clone(&self.ocr_cache);
                    let sha = raw_cap_sha256.clone();
                    let png = capture.png_bytes.clone();
                    let lang = ocr_lang.to_string();
                    let cap_w = capture.width;
                    let cap_h = capture.height;
                    let (ocr_fused, ocr_raw) = tokio::task::spawn_blocking(move || {
                        let ocr = run_ocr_sync(&cache_arc, &sha, &png, &lang);
                        let raw_opt = if traj_enabled && !ocr.is_empty() {
                            let ocr_backend = ocr
                                .first()
                                .map(|e| e.source.clone())
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| "ocr".to_string());
                            let mut snap = VisionRawSnapshot {
                                detector_model: None,
                                detector_sha256_prefix: None,
                                conf_threshold: None,
                                raw_tail_conf: None,
                                input_canvas: Some([cap_w, cap_h]),
                                ocr_backend,
                                aether_boxes: Vec::new(),
                                ocr_boxes: ocr_elements_to_raw_boxes(&ocr),
                            };
                            scale_vision_raw_between(&mut snap, cap_w, cap_h, disp_w, disp_h);
                            Some(snap)
                        } else {
                            None
                        };
                        let fused = if ocr.is_empty() {
                            ocr
                        } else {
                            let mut f = fuse_text_and_icons(ocr, Vec::new(), cap_w, cap_h);
                            scale_elements_between(&mut f, cap_w, cap_h, disp_w, disp_h);
                            f
                        };
                        (fused, raw_opt)
                    })
                    .await
                    .map_err(|e| {
                        CoreError::coded("OBSERVE_WORKER_FAILED", format!("OCR worker failed: {e}"))
                    })?;
                    elements = ocr_fused;
                    vision_raw_opt = ocr_raw;
                    elements_source = "ocr".into();
                }
                "vision" | "hybrid" | "vision+ocr" => {
                    let run_yolo = !capture.png_bytes.is_empty()
                        && !isolate_host_onnx_cache
                        && onnx_compiled()
                        && onnx_model_available(None);
                    vision_ran_detector = run_yolo;
                    let labeled_ax_count = ax_elems
                        .iter()
                        .filter(|e| !e.label.trim().is_empty())
                        .count();
                    let prefer_semantic_roles = mode == "vision"
                        || mode == "vision+ocr"
                        || ax_elems.len() < 3
                        || ax_quality
                            .as_ref()
                            .is_some_and(|q| q.quality == AxQuality::Unusable);
                    // Zero-OCR hot path: `vision` runs AetherUI (omega-s) directly without
                    // PaddleOCR, and `hybrid` skips PaddleOCR whenever native AX already
                    // provides labeled elements (>= 3). Explicit `vision+ocr` always runs both,
                    // and missing detector models gracefully fall back to OCR.
                    let skip_ocr = run_yolo
                        && (mode == "vision" || (mode == "hybrid" && labeled_ax_count >= 3));
                    let cache_arc = Arc::clone(&self.ocr_cache);
                    let sha = raw_cap_sha256.clone();
                    let png = capture.png_bytes.clone();
                    let lang = ocr_lang.to_string();
                    let cap_w = capture.width;
                    let cap_h = capture.height;
                    let cached_rgb_owned = cached_rgb.take();

                    let (vision_fused, vision_parts, onnx_err, raw_snap, rgb_back) =
                        tokio::task::spawn_blocking(move || {
                            let mut rgb_opt = cached_rgb_owned;
                            if rgb_opt.is_none() && !png.is_empty() {
                                if let Ok(dyn_img) = image::load_from_memory(&png) {
                                    rgb_opt = Some(dyn_img.to_rgb8());
                                }
                            }
                            let (ocr, onnx_res) = if run_yolo && skip_ocr {
                                let onnx_res = match rgb_opt.as_ref() {
                                    Some(rgb_img) => {
                                        detect_onnx_icons_from_rgb_routed_with_raw(
                                            rgb_img,
                                            None,
                                            prefer_semantic_roles,
                                            None,
                                            DEFAULT_YOLO_IOU_THRESHOLD,
                                            traj_enabled,
                                        )
                                    }
                                    None => detect_onnx_icons_routed(
                                        &png,
                                        None,
                                        prefer_semantic_roles,
                                    )
                                    .map(|elems| (elems, None)),
                                };
                                (Vec::new(), onnx_res)
                            } else if run_yolo {
                                let rgb_ref = rgb_opt.as_ref();
                                std::thread::scope(|s| {
                                    let yolo_handle = s.spawn(|| match rgb_ref {
                                        Some(rgb_img) => {
                                            detect_onnx_icons_from_rgb_routed_with_raw(
                                                rgb_img,
                                                None,
                                                prefer_semantic_roles,
                                                None,
                                                DEFAULT_YOLO_IOU_THRESHOLD,
                                                traj_enabled,
                                            )
                                        }
                                        None => detect_onnx_icons_routed(
                                            &png,
                                            None,
                                            prefer_semantic_roles,
                                        )
                                        .map(|elems| (elems, None)),
                                    });
                                    let ocr = run_ocr_sync(&cache_arc, &sha, &png, &lang);
                                    let onnx_res = match yolo_handle.join() {
                                        Ok(r) => r,
                                        Err(_) => Err(agent_android_vision::VisionError::Backend(
                                            "ONNX vision worker thread panicked".into(),
                                        )),
                                    };
                                    (ocr, onnx_res)
                                })
                            } else {
                                (
                                    run_ocr_sync(&cache_arc, &sha, &png, &lang),
                                    Ok((Vec::new(), None)),
                                )
                            };
                            let (onnx_elems, mut raw_opt, onnx_err) = match onnx_res {
                                Ok((v, raw)) => (v, raw, None),
                                Err(err) => {
                                    eprintln!(
                                        "[agent-android] warn: ONNX UI/icon detector failed during observe (prefer_semantic_roles={prefer_semantic_roles}): {err}"
                                    );
                                    (Vec::new(), None, Some(err.to_string()))
                                }
                            };
                            let ocr_label: String = if skip_ocr {
                                "skipped".to_string()
                            } else {
                                ocr.first()
                                    .map(|e| e.source.clone())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or_else(|| {
                                        if isolate_host_onnx_cache {
                                            "tesseract".to_string()
                                        } else {
                                            match agent_android_vision::active_ocr_backend() {
                                                "none" => "tesseract".to_string(),
                                                other => other.to_string(),
                                            }
                                        }
                                    })
                            };
                            if traj_enabled {
                                let raw_ocr = ocr_elements_to_raw_boxes(&ocr);
                                if let Some(ref mut snap) = raw_opt {
                                    snap.ocr_backend = ocr_label.clone();
                                    snap.ocr_boxes = raw_ocr;
                                    scale_vision_raw_between(snap, cap_w, cap_h, disp_w, disp_h);
                                } else if !raw_ocr.is_empty() {
                                    let mut snap = VisionRawSnapshot {
                                        detector_model: None,
                                        detector_sha256_prefix: None,
                                        conf_threshold: None,
                                        raw_tail_conf: None,
                                        input_canvas: Some([cap_w, cap_h]),
                                        ocr_backend: ocr_label.clone(),
                                        aether_boxes: Vec::new(),
                                        ocr_boxes: raw_ocr,
                                    };
                                    scale_vision_raw_between(
                                        &mut snap, cap_w, cap_h, disp_w, disp_h,
                                    );
                                    raw_opt = Some(snap);
                                }
                            }
                            let mut vision_parts: Vec<String> = Vec::new();
                            if !ocr.is_empty() {
                                vision_parts.push(ocr_label);
                            }
                            let has_onnx = !onnx_elems.is_empty();
                            if has_onnx {
                                vision_parts.push("onnx".to_string());
                            }
                            let vision_fused = if !ocr.is_empty() || has_onnx {
                                let cleaned_ocr =
                                    filter_symbol_soup_ocr_elements(ocr, &onnx_elems);
                                let mut fused =
                                    fuse_text_and_icons(cleaned_ocr, onnx_elems, cap_w, cap_h);
                                if let Some(ref rgb_img) = rgb_opt {
                                    annotate_switch_states(rgb_img, &mut fused);
                                    classify_remaining_icons(rgb_img, &mut fused, None);
                                    let _ = classify_icons_siglip2(rgb_img, &mut fused, None, None);
                                }
                                scale_elements_between(&mut fused, cap_w, cap_h, disp_w, disp_h);
                                fused
                            } else {
                                Vec::new()
                            };
                            (vision_fused, vision_parts, onnx_err, raw_opt, rgb_opt)
                        })
                        .await
                        .map_err(|e| {
                            CoreError::coded(
                                "OBSERVE_WORKER_FAILED",
                                format!("Vision worker failed: {e}"),
                            )
                        })?;
                    onnx_vision_error = onnx_err;
                    vision_raw_opt = raw_snap;
                    cached_rgb = rgb_back;
                    if !ax_elems.is_empty() && !vision_fused.is_empty() {
                        elements = enrich_vision_elements_with_ax(vision_fused, &ax_elems);
                        elements_source = format!("hybrid({ax_src}+{})", vision_parts.join("+"));
                    } else if !ax_elems.is_empty() {
                        elements = ax_elems;
                        elements_source = ax_src;
                    } else {
                        elements = vision_fused;
                        elements_source = if vision_parts.is_empty() {
                            if skip_ocr {
                                "onnx".into()
                            } else {
                                "tesseract".into()
                            }
                        } else {
                            vision_parts.join("+")
                        };
                    }
                }
                _ => {
                    // auto: AX first, auto-fusing OCR when AX tree quality is unusable / high blind area,
                    // or falling back to OCR on UIAUTOMATION_CONFLICT / AX_IDLE_TIMEOUT!
                    if !ax_elems.is_empty() {
                        let needs_ocr_fusion = ax_quality.as_ref().is_some_and(|q| {
                            q.quality == AxQuality::Unusable || q.blind_area_ratio >= 0.20
                        });
                        if needs_ocr_fusion {
                            let cache_arc = Arc::clone(&self.ocr_cache);
                            let sha = raw_cap_sha256.clone();
                            let png = capture.png_bytes.clone();
                            let lang = ocr_lang.to_string();
                            let cap_w = capture.width;
                            let cap_h = capture.height;
                            let (fused, ocr_raw) = tokio::task::spawn_blocking(move || {
                                let ocr = run_ocr_sync(&cache_arc, &sha, &png, &lang);
                                let raw_opt = if traj_enabled && !ocr.is_empty() {
                                    let ocr_backend = ocr
                                        .first()
                                        .map(|e| e.source.clone())
                                        .filter(|s| !s.is_empty())
                                        .unwrap_or_else(|| "ocr".to_string());
                                    let mut snap = VisionRawSnapshot {
                                        detector_model: None,
                                        detector_sha256_prefix: None,
                                        conf_threshold: None,
                                        raw_tail_conf: None,
                                        input_canvas: Some([cap_w, cap_h]),
                                        ocr_backend,
                                        aether_boxes: Vec::new(),
                                        ocr_boxes: ocr_elements_to_raw_boxes(&ocr),
                                    };
                                    scale_vision_raw_between(
                                        &mut snap, cap_w, cap_h, disp_w, disp_h,
                                    );
                                    Some(snap)
                                } else {
                                    None
                                };
                                let f = if ocr.is_empty() {
                                    ocr
                                } else {
                                    let mut fused =
                                        fuse_text_and_icons(ocr, Vec::new(), cap_w, cap_h);
                                    scale_elements_between(
                                        &mut fused, cap_w, cap_h, disp_w, disp_h,
                                    );
                                    fused
                                };
                                (f, raw_opt)
                            })
                            .await
                            .map_err(|e| {
                                CoreError::coded(
                                    "OBSERVE_WORKER_FAILED",
                                    format!("OCR fusion worker failed: {e}"),
                                )
                            })?;
                            vision_raw_opt = ocr_raw;
                            if !fused.is_empty() {
                                elements = enrich_vision_elements_with_ax(fused, &ax_elems);
                                elements_source = format!("hybrid({ax_src}+ocr)");
                            } else {
                                elements = ax_elems;
                                elements_source = ax_src;
                            }
                        } else {
                            elements = ax_elems;
                            elements_source = ax_src;
                        }
                    } else {
                        let cache_arc = Arc::clone(&self.ocr_cache);
                        let sha = raw_cap_sha256.clone();
                        let png = capture.png_bytes.clone();
                        let lang = ocr_lang.to_string();
                        let cap_w = capture.width;
                        let cap_h = capture.height;
                        let (ocr_fused, ocr_raw) = tokio::task::spawn_blocking(move || {
                            let ocr = run_ocr_sync(&cache_arc, &sha, &png, &lang);
                            let raw_opt = if traj_enabled && !ocr.is_empty() {
                                let ocr_backend = ocr
                                    .first()
                                    .map(|e| e.source.clone())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or_else(|| "ocr".to_string());
                                let mut snap = VisionRawSnapshot {
                                    detector_model: None,
                                    detector_sha256_prefix: None,
                                    conf_threshold: None,
                                    raw_tail_conf: None,
                                    input_canvas: Some([cap_w, cap_h]),
                                    ocr_backend,
                                    aether_boxes: Vec::new(),
                                    ocr_boxes: ocr_elements_to_raw_boxes(&ocr),
                                };
                                scale_vision_raw_between(&mut snap, cap_w, cap_h, disp_w, disp_h);
                                Some(snap)
                            } else {
                                None
                            };
                            let f = if ocr.is_empty() {
                                ocr
                            } else {
                                let mut fused = fuse_text_and_icons(ocr, Vec::new(), cap_w, cap_h);
                                scale_elements_between(&mut fused, cap_w, cap_h, disp_w, disp_h);
                                fused
                            };
                            (f, raw_opt)
                        })
                        .await
                        .map_err(|e| {
                            CoreError::coded(
                                "OBSERVE_WORKER_FAILED",
                                format!("OCR fallback worker failed: {e}"),
                            )
                        })?;
                        elements = ocr_fused;
                        vision_raw_opt = ocr_raw;
                        elements_source = if elements.is_empty() {
                            "none".into()
                        } else {
                            "ocr".into()
                        };
                    }
                }
            }
        }

        if self.trajectory.is_enabled() && !capture.capture_blocked && mode != "none" {
            self.trajectory.stage_step_timing(
                "ax_and_vision",
                u64::try_from(elements_t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            );
        }

        // Prune empty structural containers and non-clickable SystemUI status/nav chrome
        // before ref stabilization & SoM rendering so observe payloads stay compact and SoM
        // badges never pile up on invisible wrapper views or status bar icons.
        prune_observe_noise_elements(&mut elements, capture.foreground_package.as_deref(), disp_h);

        // Monotonic 4-pass spatial + RowAnchorRef cross-snapshot ref stabilizer
        // (`@eN` survives vertical scroll & dynamic list updates while retiring vanished refs).
        if !elements.is_empty() {
            let (prev_elements, prev_fg) = {
                let guard = self.last_obs.lock().unwrap();
                match guard.as_ref() {
                    Some(prev) => (prev.elements.clone(), prev.foreground_package.clone()),
                    None => (Vec::new(), None),
                }
            };
            let fg_changed = match (prev_fg.as_deref(), capture.foreground_package.as_deref()) {
                (Some(a), Some(b)) => a != b,
                _ => false,
            };
            let mut stab_guard = self.ref_stabilizer.lock().unwrap();
            let stab = &mut *stab_guard;
            if prev_elements.is_empty() && stab.next_id == 0 {
                stab.stabilize(&mut elements);
            } else {
                let _summary = stabilize_element_refs_4pass(
                    if prev_elements.is_empty() {
                        None
                    } else {
                        Some(prev_elements.as_slice())
                    },
                    &mut elements,
                    fg_changed,
                    &mut stab.next_id,
                    &mut stab.retired,
                    &mut stab.issued,
                );
                // Keep legacy `stab.active` map in sync for any diagnostics inspecting it.
                stab.active.clear();
                let mut occ_counts: HashMap<String, usize> = HashMap::new();
                for el in &elements {
                    let base = format!(
                        "{}|{}|{}|{}",
                        el.package.as_deref().unwrap_or(""),
                        el.resource_id.as_deref().unwrap_or(""),
                        el.role,
                        el.label.trim()
                    );
                    let occ = {
                        let c = occ_counts.entry(base.clone()).or_insert(0);
                        *c += 1;
                        *c
                    };
                    stab.active
                        .insert(format!("{base}|{occ}"), el.element_ref.clone());
                }
            }
        }

        // Fast <1ms Vision v2 detectors: soft-keyboard fusion (IME + AX key grid + visual
        // periodicity) and visual widget state enrichment (checkbox/radio/switch/slider/disabled/badge).
        let ime_rect = ime_bounds.map(|b| [b.x, b.y, b.width, b.height]);
        let soft_keyboard =
            detect_soft_keyboard(cached_rgb.as_ref(), &elements, ime_rect, disp_w, disp_h);
        let widget_states: Vec<WidgetStateEnrichment> = if let Some(ref rgb_img) = cached_rgb {
            if rgb_img.width() == disp_w && rgb_img.height() == disp_h {
                detect_widget_states(rgb_img, &mut elements)
            } else {
                let mut scaled_elems = elements.clone();
                scale_elements_between(
                    &mut scaled_elems,
                    disp_w,
                    disp_h,
                    rgb_img.width(),
                    rgb_img.height(),
                );
                let states = detect_widget_states(rgb_img, &mut scaled_elems);
                for (dst, src) in elements.iter_mut().zip(scaled_elems.iter()) {
                    dst.checked = src.checked;
                    dst.enabled = src.enabled;
                }
                states
            }
        } else {
            Vec::new()
        };

        // Coordinated Privacy Mode: redact PII in elements, raw AX nodes, AND toasts, and mask
        // ALL flagged / password / structural-credential bounding boxes on the screenshot BEFORE
        // drawing SoM/grid, cropping, saving, or returning inline JPEG.
        let privacy_active = opts.privacy_redact.unwrap_or_else(privacy_mode_env_enabled);
        let mut privacy_masked_regions = 0usize;
        let mut privacy_flagged_logical: Vec<BBox> = Vec::new();
        let mut final_png = capture.png_bytes.clone();
        if privacy_active {
            let mode_red = if opts.privacy_pseudonymize {
                RedactionMode::Pseudonymized
            } else {
                RedactionMode::Irreversible
            };
            let mut flagged: Vec<BBox> = {
                let mut store = self.pseudonyms.lock().unwrap();
                let mut boxes = Vec::new();
                if !elements.is_empty() {
                    boxes.extend(redact_elements_and_collect_bounds(
                        &mut elements,
                        mode_red,
                        Some(&mut *store),
                    ));
                }
                if !raw_ax_nodes.is_empty() {
                    for b in redact_ax_nodes(&mut raw_ax_nodes, mode_red, Some(&mut *store)) {
                        if !boxes.contains(&b) {
                            boxes.push(b);
                        }
                    }
                }
                let _ = redact_toasts(&mut toasts, mode_red, Some(&mut *store));
                boxes
            };
            // Always mask any password=true AX node bounds even if emptied by AgentHelper
            for n in &raw_ax_nodes {
                if n.password && n.bounds.width > 0 && n.bounds.height > 0 {
                    let b = BBox::new(n.bounds.x, n.bounds.y, n.bounds.width, n.bounds.height);
                    if !flagged.contains(&b) {
                        flagged.push(b);
                    }
                }
            }
            privacy_masked_regions = flagged.len();
            if !flagged.is_empty() && !final_png.is_empty() {
                let scaled_masks: Vec<BBox> = flagged
                    .iter()
                    .map(|&b| scale_bbox_between(b, disp_w, disp_h, capture.width, capture.height))
                    .collect();
                final_png = mask_png_regions(&final_png, &scaled_masks)?;
            }
            privacy_flagged_logical = flagged;
        }
        let any_sensitive_pkg = capture
            .foreground_package
            .as_deref()
            .is_some_and(|p| self.policy.is_sensitive_package(p))
            || raw_ax_nodes
                .iter()
                .any(|n| self.policy.is_sensitive_package(&n.package));
        // Preserve post-privacy-masking full-frame capture bytes BEFORE wireframe/SoM/grid/crop/downscale
        // so opt-in trajectory recording can emit a clean training screenshot (`screenshot_clean`).
        let pre_render_clean_png = if traj_enabled
            && !final_png.is_empty()
            && !capture.capture_blocked
            && !capture.flag_secure
            && !any_sensitive_pkg
        {
            Some(final_png.clone())
        } else {
            None
        };
        let mut wireframe_synthesized = false;
        if !capture.capture_blocked
            && !capture.flag_secure
            && !any_sensitive_pkg
            && (screen_blank || opts.wireframe)
        {
            let mut wf_elems = elements.clone();
            for el in &mut wf_elems {
                if is_sensitive_wireframe_element(el, &raw_ax_nodes) {
                    el.label = PRIVATE_PLACEHOLDER.to_string();
                }
            }
            let banner = if screen_blank {
                "AX WIREFRAME - BLANK SCREEN"
            } else {
                DEFAULT_WIREFRAME_BANNER
            };
            if let Ok(wf_png) =
                render_ax_wireframe_png(&wf_elems, disp_w.max(1), disp_h.max(1), banner)
            {
                final_png = wf_png;
                wireframe_synthesized = true;
            }
        }
        let thumbnail_b64 = if opts.include_thumbnail
            && !capture.capture_blocked
            && !capture.flag_secure
            && !any_sensitive_pkg
            && !final_png.is_empty()
            && (wireframe_synthesized || !raw_ax_nodes.is_empty())
        {
            let thumb_png_opt: Option<Vec<u8>> = if privacy_active || wireframe_synthesized {
                Some(final_png.clone())
            } else {
                let mut thumb_elems = elements.clone();
                let mut thumb_ax = raw_ax_nodes.clone();
                let mut thumb_boxes = redact_elements_and_collect_bounds(
                    &mut thumb_elems,
                    RedactionMode::Irreversible,
                    None,
                );
                for b in redact_ax_nodes(&mut thumb_ax, RedactionMode::Irreversible, None) {
                    if !thumb_boxes.contains(&b) {
                        thumb_boxes.push(b);
                    }
                }
                for n in &raw_ax_nodes {
                    if n.password && n.bounds.width > 0 && n.bounds.height > 0 {
                        let b = BBox::new(n.bounds.x, n.bounds.y, n.bounds.width, n.bounds.height);
                        if !thumb_boxes.contains(&b) {
                            thumb_boxes.push(b);
                        }
                    }
                }
                if thumb_boxes.is_empty() {
                    Some(capture.png_bytes.clone())
                } else {
                    let scaled_thumb_boxes: Vec<BBox> = thumb_boxes
                        .iter()
                        .map(|&b| {
                            scale_bbox_between(b, disp_w, disp_h, capture.width, capture.height)
                        })
                        .collect();
                    mask_png_regions(&capture.png_bytes, &scaled_thumb_boxes).ok()
                }
            };
            thumb_png_opt.and_then(|png| {
                encode_inline_image_sized(&png, Some("jpeg"), Some(240), Some(55))
                    .ok()
                    .map(|(b, _, _)| b.data)
            })
        } else {
            None
        };

        let png_w = if wireframe_synthesized {
            disp_w.max(1)
        } else {
            capture.width.max(1)
        };
        let png_h = if wireframe_synthesized {
            disp_h.max(1)
        } else {
            capture.height.max(1)
        };
        let (crop_origin_x, crop_origin_y, crop_src_w, crop_src_h) = if let Some(r) = opts.region {
            let cw = r.width.min(disp_w.saturating_sub(r.x)).max(1);
            let ch = r.height.min(disp_h.saturating_sub(r.y)).max(1);
            (r.x, r.y, cw, ch)
        } else {
            (0, 0, disp_w, disp_h)
        };
        let budget_cfg = ImageBudgetConfig::default();
        let som_drawn = !final_png.is_empty() && opts.som && !elements.is_empty();
        let grid_drawn = !final_png.is_empty() && opts.grid;
        let region_cropped = !final_png.is_empty() && opts.region.is_some();
        let downscaled = !final_png.is_empty() && opts.max_dim.is_some();
        let render_t0 = Instant::now();
        let (final_png, sha256, inline_block, inline_image_size) = if !final_png.is_empty() {
            let need_som = opts.som && !elements.is_empty();
            let need_grid = opts.grid;
            let grid_step = opts.grid_step.unwrap_or(200);
            let png_region = opts
                .region
                .map(|r| scale_region_between(r, disp_w, disp_h, png_w, png_h));
            let max_dim = opts.max_dim;
            let include_image = opts.include_image;
            let image_format = opts.image_format.clone();
            let image_quality = opts.image_quality;
            let som_elements = if need_som {
                elements.clone()
            } else {
                Vec::new()
            };
            let budget_copy = budget_cfg.clone();

            // Single-pass in-memory image pipeline (SoM -> grid -> region/max_dim -> PNG + direct inline JPEG)
            // executed off the Tokio runtime worker pool via `spawn_blocking`.
            type ObserveImageOut = (
                Vec<u8>,
                String,
                Option<InlineImageBlock>,
                Option<(u32, u32)>,
            );
            tokio::task::spawn_blocking(move || -> CoreResult<ObserveImageOut> {
                let need_transform =
                    need_som || need_grid || png_region.is_some() || max_dim.is_some();
                let (png_out, dyn_for_inline): (Vec<u8>, Option<image::DynamicImage>) =
                    if need_transform {
                        let mut dyn_img = image::load_from_memory(&final_png).map_err(|e| {
                            CoreError::coded(
                                "IMAGE_DECODE_FAILED",
                                format!("Image decode failed: {e}"),
                            )
                        })?;
                        if need_som || need_grid {
                            let mut rgba = dyn_img.to_rgba8();
                            if need_som {
                                let som_opts = SomOptions {
                                    logical_size: Some((disp_w, disp_h)),
                                    ..Default::default()
                                };
                                draw_som_markup_on_image(&mut rgba, &som_elements, som_opts);
                            }
                            if need_grid {
                                draw_coordinate_grid_on_image(&mut rgba, grid_step);
                            }
                            dyn_img = image::DynamicImage::ImageRgba8(rgba);
                        }
                        if png_region.is_some() || max_dim.is_some() {
                            dyn_img = transform_dynamic_image(dyn_img, png_region, max_dim)?;
                        }
                        let mut encoded_png = Vec::new();
                        dyn_img
                            .write_to(
                                &mut std::io::Cursor::new(&mut encoded_png),
                                image::ImageFormat::Png,
                            )
                            .map_err(|e| {
                                CoreError::coded(
                                    "IMAGE_ENCODE_FAILED",
                                    format!("PNG encode failed: {e}"),
                                )
                            })?;
                        (encoded_png, Some(dyn_img))
                    } else {
                        (final_png, None)
                    };

                let mut h = Sha256::new();
                h.update(&png_out);
                let sha256 = sha256_digest_hex(h.finalize().as_slice());

                let (inline_block, inline_image_size) = if include_image {
                    let inline_max_dim = Some(
                        max_dim
                            .unwrap_or(agent_android_vision::DEFAULT_INLINE_IMAGE_MAX_DIM)
                            .min(MAX_OBSERVE_INLINE_DIM),
                    );
                    let (block, iw, ih) = match dyn_for_inline {
                        Some(dyn_img) => encode_dynamic_inline_image(
                            dyn_img,
                            image_format.as_deref(),
                            inline_max_dim,
                            image_quality,
                        )?,
                        None => encode_inline_image_sized(
                            &png_out,
                            image_format.as_deref(),
                            inline_max_dim,
                            image_quality,
                        )?,
                    };
                    let raw_est = block.data.len() * 3 / 4;
                    if block.data.len() > budget_copy.max_b64_bytes
                        || raw_est > budget_copy.max_raw_bytes
                    {
                        let budgeted = enforce_image_budget(&png_out, &budget_copy)?;
                        let mime = if budgeted.format == "png" {
                            "image/png"
                        } else {
                            "image/jpeg"
                        };
                        (
                            Some(InlineImageBlock {
                                block_type: "image".into(),
                                data: B64.encode(&budgeted.bytes),
                                mime_type: mime.into(),
                            }),
                            Some((budgeted.width, budgeted.height)),
                        )
                    } else {
                        (Some(block), Some((iw, ih)))
                    }
                } else {
                    (None, None)
                };

                Ok((png_out, sha256, inline_block, inline_image_size))
            })
            .await
            .map_err(|e| {
                CoreError::coded(
                    "OBSERVE_WORKER_FAILED",
                    format!("Image pipeline worker failed: {e}"),
                )
            })??
        } else {
            let mut h = Sha256::new();
            h.update(&final_png);
            let sha256 = sha256_digest_hex(h.finalize().as_slice());
            (final_png, sha256, None, None)
        };

        let seq = self.obs_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let obs_id = format!("obs_{seq}_{}", &sha256[..8]);
        if self.trajectory.is_enabled() {
            self.trajectory.stage_step_timing(
                "render",
                u64::try_from(render_t0.elapsed().as_millis()).unwrap_or(u64::MAX),
            );
        }

        let saved_path = if !final_png.is_empty() {
            let path = match validated_out {
                Some(p) => p,
                None => {
                    let dir = ensure_private_dir(&self.runtime_dir.join("observations"))?;
                    dir.join(format!("{obs_id}.png"))
                }
            };
            write_private_bytes(&path, &final_png)?;
            Some(path)
        } else {
            None
        };
        if self.trajectory.is_enabled() {
            let lease_snap = self
                .effective_lock_for_preflight(target_serial)
                .active_lease_snapshot()
                .ok()
                .flatten();
            self.trajectory
                .sync_with_lease(lease_snap.as_ref(), self.trajectory_halted_reason());
            let cached_meta = self.last_device_meta.lock().unwrap().clone();
            self.trajectory
                .update_device_environment(infer_android_device_metadata(
                    self.is_mock(),
                    target_serial,
                    &capture.geometry,
                    cached_meta,
                ));

            // Always redact trajectory copies via fast zero-ONNX PII/password masking when
            // privacy mode was not already applied to the main observation.
            let (traj_elements, traj_ax_nodes, traj_toasts, traj_mask_boxes) = if privacy_active {
                (
                    elements.clone(),
                    raw_ax_nodes.clone(),
                    toasts.clone(),
                    Vec::new(),
                )
            } else {
                let mut t_elems = elements.clone();
                let mut t_ax = raw_ax_nodes.clone();
                let mut t_toasts = toasts.clone();
                let mut boxes = redact_elements_and_collect_bounds_fast(&mut t_elems);
                for b in redact_ax_nodes_fast(&mut t_ax) {
                    if !boxes.contains(&b) {
                        boxes.push(b);
                    }
                }
                let _ = redact_toasts_fast(&mut t_toasts);
                for n in &raw_ax_nodes {
                    if n.password && n.bounds.width > 0 && n.bounds.height > 0 {
                        let b = BBox::new(n.bounds.x, n.bounds.y, n.bounds.width, n.bounds.height);
                        if !boxes.contains(&b) {
                            boxes.push(b);
                        }
                    }
                }
                (t_elems, t_ax, t_toasts, boxes)
            };

            let redacted_bboxes_px: Vec<[i32; 4]> = {
                let src = if privacy_active {
                    &privacy_flagged_logical
                } else {
                    &traj_mask_boxes
                };
                src.iter()
                    .filter(|b| b.width > 0 && b.height > 0)
                    .map(|b| [b.x, b.y, b.width, b.height])
                    .collect()
            };

            let mut clean_screenshot_rel: Option<String> = None;
            let mut clean_png_for_dual: Option<Vec<u8>> = None;
            let mut frame_dhash_hex: Option<String> = None;
            let mut luma_mean_opt: Option<f64> = None;

            if !final_png.is_empty()
                && !capture.capture_blocked
                && !capture.flag_secure
                && !any_sensitive_pkg
            {
                let (actual_w, actual_h) =
                    crate::trajectory::image_dimensions_from_bytes(&final_png)
                        .unwrap_or((disp_w, disp_h));
                let traj_png_opt =
                    if !privacy_active && !wireframe_synthesized && !traj_mask_boxes.is_empty() {
                        let scaled_masks: Vec<BBox> = traj_mask_boxes
                            .iter()
                            .filter_map(|&b| {
                                if let Some(r) = opts.region {
                                    // Translate logical mask bbox into cropped region coordinates.
                                    let r_x = r.x as i32;
                                    let r_y = r.y as i32;
                                    let r_x2 = r.x.saturating_add(r.width) as i32;
                                    let r_y2 = r.y.saturating_add(r.height) as i32;
                                    let rx1 = b.x.max(r_x);
                                    let ry1 = b.y.max(r_y);
                                    let rx2 = (b.x + b.width).min(r_x2);
                                    let ry2 = (b.y + b.height).min(r_y2);
                                    if rx2 <= rx1 || ry2 <= ry1 {
                                        return None;
                                    }
                                    let rel = BBox::new(rx1 - r_x, ry1 - r_y, rx2 - rx1, ry2 - ry1);
                                    Some(scale_bbox_between(
                                        rel, crop_src_w, crop_src_h, actual_w, actual_h,
                                    ))
                                } else {
                                    Some(scale_bbox_between(b, disp_w, disp_h, actual_w, actual_h))
                                }
                            })
                            .collect();
                        if scaled_masks.is_empty() {
                            Some(final_png.clone())
                        } else {
                            let raw_png = final_png.clone();
                            let masks_owned = scaled_masks;
                            tokio::task::spawn_blocking(move || {
                                mask_png_regions(&raw_png, &masks_owned)
                            })
                            .await
                            .ok()
                            .and_then(Result::ok)
                        }
                    } else {
                        Some(final_png.clone())
                    };
                if let Some(traj_png) = traj_png_opt {
                    let (ext, mime) = if traj_png.starts_with(&[0xFF, 0xD8]) {
                        ("jpg", "image/jpeg")
                    } else {
                        ("png", "image/png")
                    };
                    let (st_w, st_h) = crate::trajectory::image_dimensions_from_bytes(&traj_png)
                        .unwrap_or((actual_w, actual_h));
                    let primary_screenshot_rel = self.trajectory.stage_artifact(
                        "screenshot",
                        "observe",
                        ext,
                        mime,
                        &traj_png,
                        Some(st_w),
                        Some(st_h),
                    );
                    if let Some(dh) = crate::trajectory::compute_dhash64(&traj_png) {
                        frame_dhash_hex = Some(format!("{dh:016x}"));
                    }
                    if !som_drawn
                        && !grid_drawn
                        && !wireframe_synthesized
                        && !region_cropped
                        && !downscaled
                    {
                        clean_screenshot_rel = primary_screenshot_rel.clone();
                        clean_png_for_dual = Some(traj_png);
                    }
                }

                let need_separate_clean = som_drawn
                    || grid_drawn
                    || wireframe_synthesized
                    || region_cropped
                    || downscaled;
                if need_separate_clean {
                    if let Some(raw_clean) = pre_render_clean_png {
                        let (cw, ch) = crate::trajectory::image_dimensions_from_bytes(&raw_clean)
                            .unwrap_or((capture.width.max(1), capture.height.max(1)));
                        let masked_clean_opt = if !privacy_active && !traj_mask_boxes.is_empty() {
                            let scaled_masks: Vec<BBox> = traj_mask_boxes
                                .iter()
                                .map(|&b| scale_bbox_between(b, disp_w, disp_h, cw, ch))
                                .collect();
                            tokio::task::spawn_blocking(move || {
                                mask_png_regions(&raw_clean, &scaled_masks)
                            })
                            .await
                            .ok()
                            .and_then(Result::ok)
                        } else {
                            Some(raw_clean)
                        };
                        if let Some(clean_bytes) = masked_clean_opt {
                            let (ext, mime) = if clean_bytes.starts_with(&[0xFF, 0xD8]) {
                                ("jpg", "image/jpeg")
                            } else {
                                ("png", "image/png")
                            };
                            clean_screenshot_rel = self.trajectory.stage_artifact(
                                "screenshot_clean",
                                "observe_clean",
                                ext,
                                mime,
                                &clean_bytes,
                                Some(cw),
                                Some(ch),
                            );
                            if let Some(dh) = crate::trajectory::compute_dhash64(&clean_bytes) {
                                frame_dhash_hex = Some(format!("{dh:016x}"));
                            }
                            clean_png_for_dual = Some(clean_bytes);
                        }
                    }
                }

                if let Some(ref rgb_img) = cached_rgb {
                    luma_mean_opt = Some(compute_mean_luma_rgb(rgb_img));
                } else if let Some(ref clean_bytes) = clean_png_for_dual {
                    if let Ok(dyn_img) = image::load_from_memory(clean_bytes) {
                        let rgb = dyn_img.to_rgb8();
                        luma_mean_opt = Some(compute_mean_luma_rgb(&rgb));
                    }
                }
            }

            let appearance = match luma_mean_opt {
                Some(luma) => appearance_from_luma(luma as f32),
                None => "unknown",
            };
            let ax_screenshot_skew_ms: Option<u64> = match (cap_done_at, ax_done_at) {
                (Some(c), Some(a)) => {
                    let diff = if a >= c {
                        a.duration_since(c)
                    } else {
                        c.duration_since(a)
                    };
                    Some(u64::try_from(diff.as_millis()).unwrap_or(u64::MAX))
                }
                _ => None,
            };
            let screen_moving = wait_stable_meta
                .as_ref()
                .and_then(|ws| ws.get("settled").and_then(Value::as_bool))
                .is_some_and(|settled| !settled)
                || ax_screenshot_skew_ms.is_some_and(|ms| ms > 1500);

            let display_val = json!({
                "pixel_width": disp_w,
                "pixel_height": disp_h,
                "point_width": capture.geometry.point_width,
                "point_height": capture.geometry.point_height,
                "scale_factor": capture.geometry.scale,
                "density_dpi": capture.geometry.density_dpi,
                "orientation": capture.geometry.orientation,
                "rotation": capture.geometry.rotation,
            });
            let render_flags = json!({
                "som_drawn": som_drawn,
                "grid_drawn": grid_drawn,
                "wireframe_synthesized": wireframe_synthesized,
                "pii_redacted": !redacted_bboxes_px.is_empty(),
                "pii_redacted_count": redacted_bboxes_px.len(),
                "region_cropped": region_cropped,
                "downscaled": downscaled,
                "clean_screenshot_artifact": clean_screenshot_rel,
            });
            let ax_sync = json!({
                "screen_moving": screen_moving,
                "ax_screenshot_skew_ms": ax_screenshot_skew_ms,
                "reused_prev_ax": false,
                "frame_dhash": frame_dhash_hex,
                "ax_quality": ax_quality_val,
            });
            let mut ax_payload = json!({
                "observation_id": obs_id,
                "width": disp_w,
                "height": disp_h,
                "foreground_package": capture.foreground_package,
                "foreground_app": capture.foreground_package,
                "flag_secure": capture.flag_secure,
                "elements_source": elements_source,
                "display": display_val,
                "appearance": appearance,
                "luma_mean": luma_mean_opt,
                "render_flags": render_flags,
                "redacted_bboxes_px": redacted_bboxes_px,
                "ax_sync": ax_sync,
                "ime_bounds": ime_bounds,
                "keyboard_visible": ime_bounds.is_some(),
                "permission_dialog": perm_dialog,
                "elements": traj_elements,
                "ax_nodes": traj_ax_nodes,
                "toasts": traj_toasts,
            });
            if let Some(ref vraw) = vision_raw_opt {
                ax_payload["vision_raw"] = serde_json::to_value(vraw).unwrap_or(Value::Null);
            }
            self.trajectory
                .stage_json_artifact("ax_tree", "observe_ax", &ax_payload);

            // P1 Opt-In Dual Capture: when `observe()` skipped ONNX Vision (e.g. AX-only `auto`)
            // and `AGENT_ANDROID_TRAJECTORY_DUAL_CAPTURE=1` is set, run AetherUI ONNX in a
            // detached background task on the post-redaction clean frame with zero latency impact.
            if self.trajectory.dual_capture_enabled()
                && !vision_ran_detector
                && !capture.capture_blocked
                && !capture.flag_secure
                && !any_sensitive_pkg
                && !screen_blank
                && !isolate_host_onnx_cache
                && onnx_compiled()
                && onnx_model_available(None)
            {
                if let (Some(session_dir), Some(clean_bytes)) =
                    (self.trajectory.active_session_dir(), clean_png_for_dual)
                {
                    let obs_id_bg = obs_id.clone();
                    let dhash_bg = frame_dhash_hex.clone();
                    let fg_bg = capture.foreground_package.clone();
                    tokio::task::spawn_blocking(move || {
                        if let Ok(dyn_img) = image::load_from_memory(&clean_bytes) {
                            let rgb = dyn_img.to_rgb8();
                            let (rw, rh) = rgb.dimensions();
                            if let Ok(Some(mut snap)) =
                                detect_aether_ui_raw_only_rgb(&rgb, None, true)
                            {
                                scale_vision_raw_between(&mut snap, rw, rh, disp_w, disp_h);
                                let sidecar = json!({
                                    "kind": "vision_raw_async",
                                    "observation_id": obs_id_bg,
                                    "frame_dhash": dhash_bg,
                                    "foreground_app": fg_bg,
                                    "generated_at": Utc::now().to_rfc3339(),
                                    "vision_raw": snap,
                                });
                                let _ = crate::trajectory::TrajectoryCollector::write_sidecar_json_to_session_dir(
                                    &session_dir,
                                    &format!("vision_raw_async_{obs_id_bg}"),
                                    &sidecar,
                                );
                            }
                        }
                    });
                }
            }
        }

        let diff_val = if opts.include_diff {
            self.last_obs.lock().unwrap().as_ref().map(|prev| {
                serde_json::to_value(diff_elements_ignoring_chrome(
                    &prev.elements,
                    &elements,
                    disp_h as i32,
                ))
                .unwrap_or(Value::Null)
            })
        } else {
            None
        };
        let ax_diff_summary = diff_val.as_ref().map(|d| {
            let added = d
                .get("additions")
                .and_then(Value::as_u64)
                .or_else(|| {
                    d.get("added")
                        .and_then(Value::as_array)
                        .map(|a| a.len() as u64)
                })
                .unwrap_or(0);
            let removed = d
                .get("removals")
                .and_then(Value::as_u64)
                .or_else(|| {
                    d.get("removed")
                        .and_then(Value::as_array)
                        .map(|a| a.len() as u64)
                })
                .unwrap_or(0);
            format!("+{added}/-{removed}")
        });

        let curr_rev = format!("s{seq}");
        let obs_dsl_header = AxDslHeader {
            app: capture.foreground_package.clone(),
            keyboard_visible: ime_bounds.is_some(),
            snapshot_rev: Some(curr_rev.clone()),
            viewport: Some((disp_w, disp_h)),
        };
        let obs_dsl =
            render_ui_elements_dsl(&elements, &obs_dsl_header, &AxDslOptions::compact_default());
        let obs_dsl_key = dsl_cache_key(&self.runtime_dir, target_serial, opts.display_id);
        let prev_obs_dsl = get_last_ax_dsl_snapshot(&obs_dsl_key);
        let obs_fg_changed = prev_obs_dsl
            .as_ref()
            .and_then(|p| p.app.as_deref())
            .zip(capture.foreground_package.as_deref())
            .is_some_and(|(a, b)| a != b);
        let obs_ax_diff = if opts.include_diff {
            Some(diff_ax_dsl_snapshots(
                prev_obs_dsl.as_ref().map(|p| &p.snap),
                &obs_dsl,
                prev_obs_dsl.as_ref().and_then(|p| p.rev.as_deref()),
                Some(curr_rev.as_str()),
                obs_fg_changed,
                DiffMode::Auto,
            ))
        } else {
            None
        };
        set_last_ax_dsl_snapshot(
            obs_dsl_key,
            obs_dsl.clone(),
            capture.foreground_package.clone(),
            Some(curr_rev),
        );

        *self.last_obs.lock().unwrap() = Some(CachedObservation {
            observation_id: obs_id.clone(),
            refs_generation: seq,
            takeover_gen,
            sha256: sha256.clone(),
            width: disp_w,
            height: disp_h,
            foreground_package: capture.foreground_package.clone(),
            elements: elements.clone(),
            ax_nodes: raw_ax_nodes,
            ime_bounds,
        });
        // A fresh successful observation clears any `Outcome::Unknown` session taint.
        self.taint.clear_on_observe(&obs_id);
        self.journal.record_with_extras(
            "observe",
            Some(obs_id.clone()),
            capture.foreground_package.clone(),
            Outcome::Done,
            None,
            u64::try_from(observe_started.elapsed().as_millis()).unwrap_or(u64::MAX),
            None,
            JournalRecordExtras {
                request_id: None,
                args_summary: Some(format!(
                    "elements_mode={mode}, som={}, grid={}, wireframe={}",
                    opts.som, opts.grid, wireframe_synthesized
                )),
                ax_diff_summary,
                thumbnail_b64: thumbnail_b64.clone(),
            },
        );

        let returned_elements: Vec<UiElement> = if opts.point_coords {
            let dpi = if capture.geometry.density_dpi > 0 {
                f64::from(capture.geometry.density_dpi)
            } else {
                160.0
            };
            let scale = 160.0 / dpi;
            elements
                .iter()
                .map(|el| {
                    let mut scaled = el.clone();
                    scaled.bounds.x = (f64::from(el.bounds.x) * scale).round() as i32;
                    scaled.bounds.y = (f64::from(el.bounds.y) * scale).round() as i32;
                    scaled.bounds.width = (f64::from(el.bounds.width) * scale).round() as i32;
                    scaled.bounds.height = (f64::from(el.bounds.height) * scale).round() as i32;
                    scaled.center = (
                        (f64::from(el.center.0) * scale).round() as i32,
                        (f64::from(el.center.1) * scale).round() as i32,
                    );
                    scaled
                })
                .collect()
        } else {
            elements.clone()
        };

        let mut payload = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "observation_id": obs_id,
            "refs_generation": seq,
            "timestamp": Utc::now().to_rfc3339(),
            "sha256": sha256,
            "width": disp_w,
            "height": disp_h,
            "geometry": capture.geometry,
            "capture_format": capture.capture_format,
            "flag_secure": capture.flag_secure,
            "capture_blocked": capture.capture_blocked,
            "screen_blank": screen_blank,
            "screen_state": screen_state,
            "wireframe_synthesized": wireframe_synthesized,
            "foreground_package": capture.foreground_package,
            "elements_source": elements_source,
            "element_count": returned_elements.len(),
            "elements": returned_elements,
            "toasts": toasts,
            "ime_bounds": ime_bounds,
            "keyboard_visible": soft_keyboard.visible,
            "keyboard_detection": soft_keyboard,
            "image_path": saved_path.as_ref().map(|p| p.display().to_string()),
            "point_coords": opts.point_coords,
            "coord_space": if opts.point_coords { "point" } else { "pixel" },
            "ax_tree": obs_dsl.tree,
            "privacy_redacted": privacy_active,
            "privacy_masked_regions": privacy_masked_regions,
        });
        if let Some(ref d) = obs_ax_diff {
            payload["ax_diff"] = json!({
                "mode": d.mode,
                "rendered_as_diff": d.mode != "full",
                "text": d.text,
                "additions": d.additions,
                "removals": d.removals,
                "changes": d.modifications,
                "ui_changed": d.screen_changed,
            });
        }
        if let Some(ref thumb) = thumbnail_b64 {
            payload["thumbnail_b64"] = Value::String(thumb.clone());
            payload["thumbnail_mime"] = Value::String("image/jpeg".to_string());
        }
        if let Some((iw, ih)) = inline_image_size {
            payload["inline_image_size"] = json!({ "width": iw, "height": ih });
            let sx = if iw > 0 {
                crop_src_w as f64 / iw as f64
            } else {
                1.0
            };
            let sy = if ih > 0 {
                crop_src_h as f64 / ih as f64
            } else {
                1.0
            };
            payload["coordinate_mapping"] = json!({
                "capture_width": capture.width,
                "capture_height": capture.height,
                "source_width": crop_src_w,
                "source_height": crop_src_h,
                "origin_x": crop_origin_x,
                "origin_y": crop_origin_y,
                "inline_width": iw,
                "inline_height": ih,
                "scale_x": (sx * 10_000.0).round() / 10_000.0,
                "scale_y": (sy * 10_000.0).round() / 10_000.0,
            });
        }
        if let Some(q) = ax_quality_val {
            payload["ax_tree_quality"] = q;
        }
        if let Some(id) = opts.display_id {
            payload["display_id"] = Value::Number(id.into());
        }
        if let Some(reason) = ax_fallback_reason {
            payload["ax_fallback_reason"] = Value::String(reason);
        }
        if let Some(err_msg) = onnx_vision_error {
            payload["onnx_vision_error"] = Value::String(err_msg);
        }
        if let Some(ws) = wait_stable_meta {
            payload["wait_stable"] = ws;
        }
        if let Some(d) = diff_val {
            payload["diff"] = d;
        }
        if let Some(dlg) = perm_dialog {
            payload["permission_dialog"] = dlg;
        }
        if !widget_states.is_empty() {
            payload["widget_states"] = serde_json::to_value(&widget_states)?;
        }
        if opts.include_base64 && !final_png.is_empty() {
            let budgeted = enforce_image_budget(&final_png, &budget_cfg)?;
            payload["image_base64"] = Value::String(B64.encode(&budgeted.bytes));
            payload["image_base64_format"] = Value::String(budgeted.format);
        }
        if drain_steering {
            let human_msgs = self.steering.drain().unwrap_or_default();
            if !human_msgs.is_empty() {
                payload["human_said"] = serde_json::to_value(&human_msgs)?;
            }
        }

        Ok((payload, inline_block))
    }

    /// Native-resolution crop-and-zoom ("Glimpse") around a bbox, screen point, or `@eN` ref.
    ///
    /// Captures a native-resolution PNG (strictly refusing `FLAG_SECURE` and blocked sensitive
    /// packages with zero bypasses), crops with configurable padding & zoom capped at `<=1920px`,
    /// filters intersecting elements, and returns exact crop-to-screen transform metadata plus an
    /// inline image block.
    pub async fn glimpse(
        &self,
        opts: &GlimpseOptions,
        serial: Option<&str>,
        display_id: Option<u32>,
    ) -> CoreResult<(Value, InlineImageBlock)> {
        let target_serial = self.eff_serial(serial);
        let capture = self
            .backend
            .capture_screen_with_options(
                target_serial,
                false,
                display_id,
                Some(Duration::from_secs(10)),
                None,
            )
            .await?;

        if capture.capture_blocked || capture.flag_secure {
            return Err(CoreError::policy(
                "FLAG_SECURE_BLOCKED",
                "Cannot capture glimpse of FLAG_SECURE window; screen capture is blocked.",
            ));
        }
        if capture
            .foreground_package
            .as_deref()
            .is_some_and(|p| self.policy.is_sensitive_package(p))
        {
            return Err(CoreError::policy(
                "PACKAGE_SCOPE_BLOCKED",
                "Refusing glimpse on user-blocked foreground package.",
            ));
        }
        if capture.png_bytes.is_empty() {
            return Err(CoreError::coded(
                "CAPTURE_EMPTY",
                "Screen capture returned empty bytes for glimpse.",
            ));
        }

        let disp_w = if capture.geometry.width > 0 {
            capture.geometry.width
        } else {
            capture.width
        };
        let disp_h = if capture.geometry.height > 0 {
            capture.geometry.height
        } else {
            capture.height
        };

        let mut elements: Vec<UiElement> = {
            let guard = self.last_obs.lock().unwrap();
            guard
                .as_ref()
                .map(|o| o.elements.clone())
                .unwrap_or_default()
        };
        let needs_fresh_ax = elements.is_empty()
            || matches!(&opts.target, GlimpseTarget::ElementRef { element_ref } if !elements.iter().any(|e| {
                let norm_r = element_ref.trim().trim_start_matches('@');
                let norm_e = e.element_ref.trim().trim_start_matches('@');
                norm_e.eq_ignore_ascii_case(norm_r)
            }));
        if needs_fresh_ax {
            if let Ok((ax, _)) = self
                .backend
                .dump_ax_tree(
                    target_serial,
                    false,
                    false,
                    display_id,
                    Some(Duration::from_secs(10)),
                )
                .await
            {
                let ax_src = ax.source.clone();
                elements = ax
                    .nodes
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| ax_node_to_ui_element(i, n, &ax_src))
                    .collect();
            }
        }

        // Apply privacy redaction & region masking before cropping when privacy mode is active.
        let mut png_bytes = capture.png_bytes;
        let privacy_active = privacy_mode_env_enabled();
        if privacy_active && !elements.is_empty() {
            let mut store = self.pseudonyms.lock().unwrap();
            let flagged = redact_elements_and_collect_bounds(
                &mut elements,
                RedactionMode::Irreversible,
                Some(&mut *store),
            );
            if !flagged.is_empty() {
                let scaled_masks: Vec<BBox> = flagged
                    .iter()
                    .map(|&b| scale_bbox_between(b, disp_w, disp_h, capture.width, capture.height))
                    .collect();
                png_bytes = mask_png_regions(&png_bytes, &scaled_masks)?;
            }
        }

        // Scale elements into capture pixel space for rendering if capture differs from display.
        let mut render_elements = elements;
        if capture.width != disp_w || capture.height != disp_h {
            scale_elements_between(
                &mut render_elements,
                disp_w,
                disp_h,
                capture.width,
                capture.height,
            );
        }

        let opts_owned = opts.clone();
        let result = tokio::task::spawn_blocking(move || {
            render_glimpse_png(&png_bytes, &render_elements, &opts_owned)
        })
        .await
        .map_err(|e| {
            CoreError::coded(
                "GLIMPSE_WORKER_FAILED",
                format!("Glimpse worker failed: {e}"),
            )
        })??;

        let inline_block = InlineImageBlock {
            block_type: "image".to_string(),
            mime_type: result.mime_type.clone(),
            data: B64.encode(&result.image_bytes),
        };
        let payload = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "foreground_package": capture.foreground_package,
            "display_width": disp_w,
            "display_height": disp_h,
            "capture_width": capture.width,
            "capture_height": capture.height,
            "coord_space": result.transform.coord_space,
            "transform": result.transform,
            "resolved_target_bbox": result.resolved_target_bbox,
            "crop_width": result.transform.crop_width,
            "crop_height": result.transform.crop_height,
            "output_width": result.transform.output_width,
            "output_height": result.transform.output_height,
            "mime_type": result.mime_type,
            "element_count": result.elements.len(),
            "elements": result.elements,
            "privacy_redacted": privacy_active,
        });
        Ok((payload, inline_block))
    }

    /// Snap a raw `(x, y)` coordinate to the best interactive UI element in the latest cached
    /// observation using `<1ms` DVB-Fovea spatial consensus.
    pub fn snap_point(&self, x: i32, y: i32, max_radius_px: Option<f64>) -> PointSnapResult {
        let elements = {
            let guard = self.last_obs.lock().unwrap();
            guard
                .as_ref()
                .map(|o| o.elements.clone())
                .unwrap_or_default()
        };
        snap_point_to_element(
            x,
            y,
            &elements,
            max_radius_px.unwrap_or(DEFAULT_MAX_SNAP_RADIUS_PX),
        )
    }

    /// Compare two consecutive PNG screenshots to detect localized indeterminate loading
    /// spinners / shimmer regions in `<1ms` while ignoring full-screen scrolls.
    pub fn detect_spinner_between_pngs(
        prev_png: &[u8],
        curr_png: &[u8],
    ) -> CoreResult<SpinnerMotionReport> {
        let prev = image::load_from_memory(prev_png)
            .map_err(|e| CoreError::coded("IMAGE_DECODE_FAILED", format!("prev PNG decode: {e}")))?
            .to_rgb8();
        let curr = image::load_from_memory(curr_png)
            .map_err(|e| CoreError::coded("IMAGE_DECODE_FAILED", format!("curr PNG decode: {e}")))?
            .to_rgb8();
        Ok(detect_spinner_motion(&prev, &curr))
    }

    /// Generate a secret-redacted `0600` diagnostic JSON bundle inside runtime dir.
    pub async fn diagnose(
        &self,
        include_device: bool,
        output_path: Option<&str>,
        serial: Option<&str>,
        restrict_output: bool,
    ) -> CoreResult<Value> {
        self.diagnose_full(include_device, serial, output_path, None, restrict_output)
            .await
    }

    /// `diagnose` with an optional self-contained dark-mode HTML report (`html_output_path`,
    /// written `0600`). Output paths are unconfined; use [`Self::diagnose_full`] to confine them.
    pub async fn diagnose_with_options(
        &self,
        device_checks: bool,
        serial: Option<&str>,
        output_path: Option<&str>,
        html_output_path: Option<&str>,
    ) -> CoreResult<Value> {
        self.diagnose_full(device_checks, serial, output_path, html_output_path, false)
            .await
    }

    /// Full `diagnose` entry point; `restrict_output` confines both the JSON (`.json`) and HTML
    /// (`.html`) outputs to the private runtime directory.
    pub async fn diagnose_full(
        &self,
        include_device: bool,
        serial: Option<&str>,
        output_path: Option<&str>,
        html_output_path: Option<&str>,
        restrict_output: bool,
    ) -> CoreResult<Value> {
        self.diagnose_full_with_exports(
            include_device,
            serial,
            output_path,
            html_output_path,
            None,
            None,
            restrict_output,
        )
        .await
    }

    /// Full `diagnose` entry point with optional interactive step-replay timeline HTML
    /// (`timeline_output_path`) and OTLP/JSON trace export (`otel_output_path`), all written `0600`.
    #[allow(clippy::too_many_arguments)]
    pub async fn diagnose_full_with_exports(
        &self,
        include_device: bool,
        serial: Option<&str>,
        output_path: Option<&str>,
        html_output_path: Option<&str>,
        timeline_output_path: Option<&str>,
        otel_output_path: Option<&str>,
        restrict_output: bool,
    ) -> CoreResult<Value> {
        // Validate every destination before collecting any data.
        let html_path = html_output_path
            .map(|raw| {
                if restrict_output {
                    validate_mcp_output_path(raw, &self.runtime_dir, ".html")
                } else {
                    Ok(PathBuf::from(raw))
                }
            })
            .transpose()?;
        let timeline_path = timeline_output_path
            .map(|raw| {
                if restrict_output {
                    validate_mcp_output_path(raw, &self.runtime_dir, ".html")
                } else {
                    Ok(PathBuf::from(raw))
                }
            })
            .transpose()?;
        let otel_path = otel_output_path
            .map(|raw| {
                if restrict_output {
                    validate_mcp_output_path(raw, &self.runtime_dir, ".json")
                } else {
                    Ok(PathBuf::from(raw))
                }
            })
            .transpose()?;
        let doc = self.doctor(include_device, serial).await?;
        let cap = self.capabilities().await;
        let helper_diag = if include_device {
            self.backend
                .helper_diagnostics(self.eff_serial(serial))
                .await
        } else {
            json!({})
        };
        let adbd_pid = helper_diag.get("adbd_pid").cloned().unwrap_or(Value::Null);
        let helper_startup_timings = helper_diag
            .get("helper_startup_timings")
            .cloned()
            .unwrap_or(Value::Null);
        let recent_entries = self.journal.recent(256);
        let journal_entries = serde_json::to_value(
            recent_entries
                .iter()
                .rev()
                .take(64)
                .rev()
                .cloned()
                .collect::<Vec<_>>(),
        )?;
        let mut bundle = json!({
            "generated_at": Utc::now().to_rfc3339(),
            "doctor": doc,
            "capabilities": cap,
            "helper_diagnostics": helper_diag,
            "helper_startup_timings": helper_startup_timings,
            "adbd_pid": adbd_pid,
            "taint": self.taint.state(),
            "journal": journal_entries,
        });
        let serial_to_redact = self
            .backend
            .resolve_serial(self.eff_serial(serial))
            .await
            .ok();
        redact_diagnose_value(&mut bundle, serial_to_redact.as_deref());
        let redacted = serde_json::to_string_pretty(&bundle)?;

        let path = match output_path {
            Some(raw) => {
                if restrict_output {
                    validate_mcp_output_path(raw, &self.runtime_dir, ".json")?
                } else {
                    PathBuf::from(raw)
                }
            }
            None => ensure_private_dir(&self.runtime_dir)?
                .join(format!("diagnose_{}.json", Utc::now().timestamp())),
        };
        write_private_bytes(&path, redacted.as_bytes())?;

        let mut result = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "report_path": path.display().to_string(),
            "mode": "0600",
            "redacted": true,
            "adbd_pid": adbd_pid,
            "helper_startup_timings": helper_startup_timings,
        });
        let mut redacted_bundle: Option<Value> = None;
        let mut get_redacted_bundle = || -> CoreResult<Value> {
            if let Some(ref b) = redacted_bundle {
                return Ok(b.clone());
            }
            let mut b = bundle.clone();
            if let Some(map) = b.as_object_mut() {
                if let Some(entries) = map.get("journal").cloned() {
                    map.insert("journal_entries".into(), entries);
                }
            }
            redacted_bundle = Some(b.clone());
            Ok(b)
        };
        if let Some(html_path) = html_path {
            let b = get_redacted_bundle()?;
            let html = crate::html_report::render_diagnose_html(&b);
            write_private_bytes(&html_path, html.as_bytes())?;
            result["html_path"] = Value::String(html_path.display().to_string());
        }
        if timeline_path.is_some() || otel_path.is_some() {
            let mut entries_val = serde_json::to_value(&recent_entries)?;
            redact_diagnose_value(&mut entries_val, serial_to_redact.as_deref());
            let redacted_entries: Vec<JournalEntry> = serde_json::from_value(entries_val)?;
            if let Some(tl_path) = timeline_path {
                let b = get_redacted_bundle()?;
                let tl_html = crate::html_report::render_timeline_html(&redacted_entries, Some(&b));
                write_private_bytes(&tl_path, tl_html.as_bytes())?;
                result["timeline_path"] = Value::String(tl_path.display().to_string());
            }
            if let Some(ot_path) = otel_path {
                let otel =
                    crate::html_report::build_otel_trace_json(&redacted_entries, "agent-android");
                let otel_bytes = serde_json::to_vec_pretty(&otel)?;
                write_private_bytes(&ot_path, &otel_bytes)?;
                result["otel_path"] = Value::String(ot_path.display().to_string());
            }
        }
        if self.trajectory.is_enabled() {
            let lease_snap = self.control_lock.active_lease_snapshot().ok().flatten();
            self.trajectory
                .sync_with_lease(lease_snap.as_ref(), self.trajectory_halted_reason());
            self.trajectory
                .stage_json_artifact("diagnose", "diagnose_report", &bundle);
        }
        Ok(result)
    }

    pub(super) async fn collect_vlm_inputs(
        &self,
        cfg: &VlmConfig,
        serial: Option<&str>,
    ) -> CoreResult<(
        Vec<u8>,
        Vec<BBox>,
        bool,
        Option<String>,
        u32,
        u32,
        Vec<GroundingElement>,
    )> {
        // Preflight configuration/TLS before touching device or network.
        validate_vlm_ready(cfg, false, None, &self.policy.blocked_prefixes)?;
        let eff_ser = self.eff_serial(serial);
        let (cap, fg_res, ax_res) = tokio::join!(
            self.backend
                .capture_screen(eff_ser, true, None, Some(Duration::from_secs(10))),
            self.backend.get_foreground_state(eff_ser),
            self.backend
                .dump_ax_tree(eff_ser, false, false, None, Some(Duration::from_secs(6))),
        );
        let capture = cap?;
        let mut fg_pkgs: Vec<String> = fg_res.map(|fg| fg.visible_packages).unwrap_or_default();
        if let Some(ref fg) = capture.foreground_package {
            if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(fg)) {
                fg_pkgs.push(fg.clone());
            }
        }
        for pkg in &fg_pkgs {
            validate_vlm_ready(
                cfg,
                capture.flag_secure || capture.capture_blocked,
                Some(pkg),
                &self.policy.blocked_prefixes,
            )?;
        }
        validate_vlm_ready(
            cfg,
            capture.flag_secure || capture.capture_blocked,
            capture.foreground_package.as_deref(),
            &self.policy.blocked_prefixes,
        )?;
        // Fail closed if accessibility tree dump fails: NEVER send unredacted pixels with `redact_boxes = []`.
        let (mut ax, _) = ax_res.map_err(|err| {
            CoreError::policy(
                "VLM_REDACTION_UNAVAILABLE",
                format!(
                    "VLM export refused: accessibility tree unavailable for PII redaction ({err})."
                ),
            )
        })?;
        for (pkg, _) in
            sensitive_packages_by_area(&self.policy, &ax.nodes, capture.width, capture.height, 0.15)
        {
            if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(&pkg)) {
                fg_pkgs.push(pkg);
            }
        }
        for pkg in &fg_pkgs {
            validate_vlm_ready(
                cfg,
                capture.flag_secure || capture.capture_blocked,
                Some(pkg),
                &self.policy.blocked_prefixes,
            )?;
        }
        if capture.png_bytes.is_empty() {
            return Err(CoreError::coded(
                "CAPTURE_EMPTY",
                "Screen capture returned empty image bytes.",
            ));
        }
        let mut redact_boxes: Vec<BBox> = Vec::new();
        {
            let mut store = self.pseudonyms.lock().unwrap();
            redact_boxes.extend(redact_ax_nodes(
                &mut ax.nodes,
                RedactionMode::Irreversible,
                Some(&mut *store),
            ));
            for n in &ax.nodes {
                if n.password && n.bounds.width > 0 && n.bounds.height > 0 {
                    let b = BBox::new(n.bounds.x, n.bounds.y, n.bounds.width, n.bounds.height);
                    if !redact_boxes.contains(&b) {
                        redact_boxes.push(b);
                    }
                }
            }
        }
        // Run OCR PII/NER detection (`detect_pii_spans` + `detect_ner_spans_hybrid`) over OCR text elements
        // off the Tokio worker thread and union all detected boxes with AX redaction boxes before VLM encoding.
        let cache_arc = Arc::clone(&self.ocr_cache);
        let png_for_ocr = capture.png_bytes.clone();
        let mut ocr_elems = tokio::task::spawn_blocking(move || {
            let mut h = Sha256::new();
            h.update(&png_for_ocr);
            let raw_sha = sha256_digest_hex(h.finalize().as_slice());
            let mut cache = cache_arc.lock().unwrap();
            match run_ocr_cached(
                &mut cache,
                &raw_sha,
                &png_for_ocr,
                BBox::new(0, 0, 0, 0),
                "kor+eng",
            ) {
                Ok(elems) if !elems.is_empty() => elems,
                _ => run_ocr_cached(
                    &mut cache,
                    &raw_sha,
                    &png_for_ocr,
                    BBox::new(0, 0, 0, 0),
                    "eng",
                )
                .unwrap_or_default(),
            }
        })
        .await
        .unwrap_or_default();
        if !ocr_elems.is_empty() {
            let ocr_boxes = {
                let mut store = self.pseudonyms.lock().unwrap();
                redact_elements_and_collect_bounds(
                    &mut ocr_elems,
                    RedactionMode::Irreversible,
                    Some(&mut *store),
                )
            };
            for b in ocr_boxes {
                if b.width > 0 && b.height > 0 && !redact_boxes.contains(&b) {
                    redact_boxes.push(b);
                }
            }
        }
        let grounding_elements: Vec<GroundingElement> = ax
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.password && n.bounds.width > 0 && n.bounds.height > 0)
            .take(80)
            .map(|(i, n)| {
                let ui = ax_node_to_ui_element(i, n.clone(), &ax.source);
                GroundingElement::new(ui.element_ref, ui.label, ui.role, ui.bounds)
            })
            .collect();
        Ok((
            capture.png_bytes,
            redact_boxes,
            capture.flag_secure || capture.capture_blocked,
            capture.foreground_package,
            capture.width.max(1),
            capture.height.max(1),
            grounding_elements,
        ))
    }

    /// Strictly opt-in, PII-redacted VLM visual assertion (`allow_vlm` must be `true`, and
    /// `AGENT_ANDROID_VLM_BASE_URL` / `AGENT_ANDROID_VLM_MODEL` must be configured).
    /// Fails closed with `VLM_NOT_CONFIGURED`, `FLAG_SECURE_BLOCKED`, or `PACKAGE_SCOPE_BLOCKED`.
    pub async fn visual_assert(
        &self,
        prompt: &str,
        allow_vlm: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        let mut cfg = VlmConfig::from_env();
        cfg.allow_vlm = allow_vlm;
        self.visual_assert_with_config(prompt, &cfg, serial, session_key)
            .await
    }

    /// Opt-in VLM visual assertion with an explicit [`VlmConfig`].
    pub async fn visual_assert_with_config(
        &self,
        prompt: &str,
        cfg: &VlmConfig,
        serial: Option<&str>,
        _session_key: Option<&str>,
    ) -> CoreResult<Value> {
        let (png_bytes, redact_boxes, flag_secure, fg_pkg, _, _, _) =
            self.collect_vlm_inputs(cfg, serial).await?;
        let masked_count = redact_boxes.len();
        let res = call_vlm_visual_assert(
            cfg,
            &png_bytes,
            &redact_boxes,
            prompt,
            flag_secure,
            fg_pkg.as_deref(),
            &self.policy.blocked_prefixes,
        )
        .await?;
        Ok(json!({
            "ok": res.pass,
            "outcome": Outcome::Done.as_str(),
            "pass": res.pass,
            "thought": res.thought,
            "message": res.message,
            "model": res.model,
            "image_sha256": res.image_sha256,
            "untrusted": res.untrusted,
            "privacy_redacted": true,
            "privacy_masked_regions": masked_count,
            "foreground_package": fg_pkg,
        }))
    }

    /// Strictly opt-in, PII-redacted VLM visual query.
    /// Fails closed with `VLM_NOT_CONFIGURED`, `FLAG_SECURE_BLOCKED`, or `PACKAGE_SCOPE_BLOCKED`.
    pub async fn visual_query(
        &self,
        prompt: &str,
        allow_vlm: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        let mut cfg = VlmConfig::from_env();
        cfg.allow_vlm = allow_vlm;
        self.visual_query_with_config(prompt, &cfg, serial, session_key)
            .await
    }

    /// Opt-in VLM visual query with an explicit [`VlmConfig`].
    pub async fn visual_query_with_config(
        &self,
        prompt: &str,
        cfg: &VlmConfig,
        serial: Option<&str>,
        _session_key: Option<&str>,
    ) -> CoreResult<Value> {
        let (png_bytes, redact_boxes, flag_secure, fg_pkg, _, _, _) =
            self.collect_vlm_inputs(cfg, serial).await?;
        let masked_count = redact_boxes.len();
        let res = call_vlm_visual_query(
            cfg,
            &png_bytes,
            &redact_boxes,
            prompt,
            flag_secure,
            fg_pkg.as_deref(),
            &self.policy.blocked_prefixes,
        )
        .await?;
        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "answer": res.answer,
            "data": res.data,
            "model": res.model,
            "image_sha256": res.image_sha256,
            "untrusted": res.untrusted,
            "privacy_redacted": true,
            "privacy_masked_regions": masked_count,
            "foreground_package": fg_pkg,
        }))
    }

    /// Strictly opt-in, PII-redacted VLM visual grounding (`aiAct`).
    ///
    /// When `execute == false` (default), returns the bounds-validated grounded action plan in
    /// read-only mode. When `execute == true`, executes the grounded action through [`Self::act`]
    /// (enforcing full `allow_control`, risk ladder, and safety policies).
    pub async fn visual_ground(
        &self,
        goal: &str,
        allow_vlm: bool,
        execute: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.visual_ground_with_control(
            goal,
            allow_vlm,
            execute,
            serial,
            session_key,
            false,
            None,
            None,
        )
        .await
    }

    /// Strictly opt-in, PII-redacted VLM visual grounding (`aiAct`) with control-plane threading
    /// (`confirm_risky`, `control_epoch`, `approval_receipt`).
    #[allow(clippy::too_many_arguments)]
    pub async fn visual_ground_with_control(
        &self,
        goal: &str,
        allow_vlm: bool,
        execute: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
        confirm_risky: bool,
        control_epoch: Option<u64>,
        approval_receipt: Option<crate::approval::ApprovalReceipt>,
    ) -> CoreResult<Value> {
        let mut cfg = VlmConfig::from_env();
        cfg.allow_vlm = allow_vlm;
        self.visual_ground_with_config_and_control(
            goal,
            &cfg,
            execute,
            serial,
            session_key,
            confirm_risky,
            control_epoch,
            approval_receipt,
        )
        .await
    }

    /// Opt-in VLM visual grounding (`aiAct`) with an explicit [`VlmConfig`].
    pub async fn visual_ground_with_config(
        &self,
        goal: &str,
        cfg: &VlmConfig,
        execute: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.visual_ground_with_config_and_control(
            goal,
            cfg,
            execute,
            serial,
            session_key,
            false,
            None,
            None,
        )
        .await
    }

    /// Opt-in VLM visual grounding (`aiAct`) with an explicit [`VlmConfig`] and control-plane
    /// threading (`confirm_risky`, `control_epoch`, `approval_receipt`).
    #[allow(clippy::too_many_arguments)]
    pub async fn visual_ground_with_config_and_control(
        &self,
        goal: &str,
        cfg: &VlmConfig,
        execute: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
        confirm_risky: bool,
        control_epoch: Option<u64>,
        approval_receipt: Option<crate::approval::ApprovalReceipt>,
    ) -> CoreResult<Value> {
        if execute {
            self.enforce_control_enabled_and_not_paused("visual_ground_execute")?;
        }
        let (png_bytes, redact_boxes, flag_secure, fg_pkg, screen_w, screen_h, grounding_elements) =
            self.collect_vlm_inputs(cfg, serial).await?;
        let masked_count = redact_boxes.len();
        let res = call_vlm_visual_ground(
            cfg,
            &png_bytes,
            &redact_boxes,
            goal,
            (screen_w, screen_h),
            &grounding_elements,
            flag_secure,
            fg_pkg.as_deref(),
            &self.policy.blocked_prefixes,
        )
        .await?;

        let executed_result = if execute {
            let eff_ser = self.eff_serial(serial).map(ToString::to_string);
            let sk = session_key.map(ToString::to_string);
            let resolved_ref_el = res.action.ref_id.as_deref().and_then(|rid| {
                grounding_elements
                    .iter()
                    .find(|el| el.ref_id.eq_ignore_ascii_case(rid))
            });
            let resolved_xy = match (res.action.x, res.action.y) {
                (Some(x), Some(y)) => (Some(f64::from(x)), Some(f64::from(y))),
                _ => match resolved_ref_el {
                    Some(el) => {
                        let (cx, cy) = el.bounds.center();
                        (Some(f64::from(cx)), Some(f64::from(cy)))
                    }
                    None => (None, None),
                },
            };
            let mut act = AndroidAction {
                serial: eff_ser,
                session_key: sk,
                confirm_risky,
                control_epoch,
                approval_receipt,
                label: resolved_ref_el
                    .map(|el| el.label.clone())
                    .filter(|l| !l.trim().is_empty()),
                ..Default::default()
            };
            match res.action.kind {
                GroundedActionKind::Tap => {
                    act.action = "tap".into();
                    act.x = resolved_xy.0;
                    act.y = resolved_xy.1;
                    Some(self.act(&act).await?)
                }
                GroundedActionKind::DoubleTap => {
                    act.action = "double_tap".into();
                    act.x = resolved_xy.0;
                    act.y = resolved_xy.1;
                    Some(self.act(&act).await?)
                }
                GroundedActionKind::LongPress => {
                    act.action = "long_press".into();
                    act.x = resolved_xy.0;
                    act.y = resolved_xy.1;
                    Some(self.act(&act).await?)
                }
                GroundedActionKind::Fill => {
                    act.action = "fill".into();
                    act.x = resolved_xy.0;
                    act.y = resolved_xy.1;
                    act.text = res.action.text.clone();
                    Some(self.act(&act).await?)
                }
                GroundedActionKind::Swipe => {
                    act.action = "swipe".into();
                    act.x = res.action.x.map(f64::from);
                    act.y = res.action.y.map(f64::from);
                    act.x2 = res.action.x2.map(f64::from);
                    act.y2 = res.action.y2.map(f64::from);
                    Some(self.act(&act).await?)
                }
                GroundedActionKind::PressKey => {
                    act.action = "press_key".into();
                    act.key = res.action.key.clone();
                    Some(self.act(&act).await?)
                }
                GroundedActionKind::Assert | GroundedActionKind::NoOp => None,
            }
        } else {
            None
        };

        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "action": res.action,
            "screen_width": res.screen_width,
            "screen_height": res.screen_height,
            "model": res.model,
            "image_sha256": res.image_sha256,
            "cached": res.cached,
            "untrusted": res.untrusted,
            "privacy_redacted": true,
            "privacy_masked_regions": masked_count,
            "foreground_package": fg_pkg,
            "executed": executed_result.is_some(),
        });
        if let Some(exec_val) = executed_result {
            out["execution_result"] = exec_val;
        }
        Ok(out)
    }

    /// Capture device audio for `duration_ms` via `HelperAudioClient` (honest `AUDIO_UNSUPPORTED`
    /// on Android API < 30), apply RMS silence gate, save `0600` WAV, and optionally transcribe
    /// via local Whisper (`transcribe_wav_file`).
    pub async fn audio_listen(
        &self,
        duration_ms: u64,
        transcribe: bool,
        serial: Option<&str>,
        session_key: Option<&str>,
    ) -> CoreResult<Value> {
        self.audio_listen_with_source(duration_ms, transcribe, None, serial, session_key)
            .await
    }

    /// Capture device audio with an explicit audio source (`"mic"` | `"playback"` | `"auto"`).
    pub async fn audio_listen_with_source(
        &self,
        duration_ms: u64,
        transcribe: bool,
        source: Option<&str>,
        serial: Option<&str>,
        _session_key: Option<&str>,
    ) -> CoreResult<Value> {
        if self.policy.is_paused() {
            return Err(CoreError::policy_with_details(
                "PAUSED_BY_HUMAN",
                "AI control is paused for human takeover. Run `agent-android resume` in a local terminal when ready.",
                json!({ "reason": self.policy.pause_reason() }),
            ));
        }
        if duration_ms == 0 {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "audio_listen duration_ms must be > 0.",
            ));
        }
        let eff_ser = self.eff_serial(serial);
        let (st_res, fg_res, ax_res) = tokio::join!(
            self.backend.get_status(eff_ser),
            self.backend.get_foreground_state(eff_ser),
            self.backend
                .dump_ax_tree(eff_ser, false, false, None, Some(Duration::from_secs(4))),
        );
        let mut fg_pkgs: Vec<String> = fg_res.map(|fg| fg.visible_packages).unwrap_or_default();
        if let Ok(st) = st_res {
            if st.in_call {
                self.policy.record_policy_refusal();
                return Err(CoreError::policy_with_details(
                    "INCOMING_CALL_ACTIVE",
                    format!(
                        "audio_listen refused while a phone/VoIP call is active ({}).",
                        st.call.state
                    ),
                    serde_json::to_value(&st.call)?,
                ));
            }
            if st.flag_secure {
                self.policy.record_policy_refusal();
                return Err(CoreError::policy(
                    "FLAG_SECURE_BLOCKED",
                    "audio_listen refused while FLAG_SECURE is active.",
                ));
            }
            if let Some(fg) = st.foreground_package {
                if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(&fg)) {
                    fg_pkgs.push(fg);
                }
            }
        }
        if let Ok((ax, _)) = ax_res {
            for (pkg, _) in sensitive_packages_by_area(&self.policy, &ax.nodes, 1080, 2400, 0.15) {
                if !fg_pkgs.iter().any(|p| p.eq_ignore_ascii_case(&pkg)) {
                    fg_pkgs.push(pkg);
                }
            }
        }
        if let Some(sens) = fg_pkgs.iter().find(|p| self.policy.is_sensitive_package(p)) {
            self.policy.record_policy_refusal();
            return Err(CoreError::policy_with_details(
                "PACKAGE_SCOPE_BLOCKED",
                format!("audio_listen refused while user-blocked package '{sens}' is visible."),
                json!({ "package": sens }),
            ));
        }
        let dur_ms = duration_ms.clamp(100, 30_000);
        let captured = self
            .backend
            .capture_audio_with_source(dur_ms, source, eff_ser)
            .await?;
        let pcm = captured.pcm;
        let fmt = captured.format;
        let api_level = captured.api_level;
        let levels = analyze_pcm16(&pcm, fmt, DEFAULT_SILENCE_GATE_DB);
        let wav = encode_wav_pcm16(&pcm, fmt);
        let dir = ensure_private_dir(&self.runtime_dir.join("audio"))?;
        let wav_path = dir.join(format!("audio_{}.wav", Utc::now().timestamp_millis()));
        write_private_bytes(&wav_path, &wav)?;

        let transcript = if transcribe {
            Some(
                crate::whisper_pool::transcribe_wav_with_pool(
                    &wav,
                    &wav_path,
                    levels.rms_dbfs,
                    &WhisperConfig::default(),
                    None,
                )
                .await?,
            )
        } else {
            None
        };

        Ok(json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "api_level": api_level,
            "duration_ms": levels.duration_ms,
            "sample_rate": fmt.sample_rate,
            "channels": fmt.channels,
            "pcm_bytes": pcm.len(),
            "wav_path": wav_path.display().to_string(),
            "rms_db": levels.rms_dbfs,
            "peak_db": levels.peak_dbfs,
            "speech_detected": levels.speech,
            "transcribed": transcript.is_some(),
            "transcript": transcript,
            "untrusted": true,
        }))
    }

    /// Execute a Maestro-compatible [`FlowSpec`] against this [`AndroidClient`].
    pub async fn run_flow(
        &self,
        spec: &FlowSpec,
        opts: FlowRunOptions,
    ) -> CoreResult<FlowRunReport> {
        Ok(execute_flow(self, spec, &opts).await)
    }

    /// Run an offline benchmark suite (`"eval"` | `"corpus"` / `"corpus_116"` | `"safety"` | `"all"`),
    /// optionally writing a `0600` JUnit XML report.
    pub async fn run_bench(
        &self,
        suite: &str,
        junit_output_path: Option<&Path>,
        category: Option<BenchCategory>,
    ) -> CoreResult<Value> {
        let key = suite.trim().to_ascii_lowercase();
        let mut out = match key.as_str() {
            "eval" | "eval_12" => {
                let summary = run_builtin_eval_corpus();
                if let Some(jpath) = junit_output_path {
                    let xml = render_junit_xml(&eval_summary_to_junit(&summary, "eval_12"));
                    write_private_bytes(jpath, xml.as_bytes())?;
                }
                json!({
                    "ok": summary.ok,
                    "outcome": Outcome::Done.as_str(),
                    "suite": "eval",
                    "summary": summary,
                })
            }
            "corpus" | "corpus_116" | "116" => {
                let report = run_116_task_corpus_offline(category);
                if let Some(jpath) = junit_output_path {
                    let suite = JunitSuite::from_cases(
                        "corpus_116",
                        corpus_report_to_junit_cases(category, &report),
                    );
                    let xml = render_junit_xml(&suite);
                    write_private_bytes(jpath, xml.as_bytes())?;
                }
                json!({
                    "ok": report.all_verified,
                    "outcome": Outcome::Done.as_str(),
                    "suite": "corpus_116",
                    "mode": "offline_eval_self_check",
                    "live_emulator_harness": false,
                    "report": report,
                })
            }
            "corpus_live" | "live" => {
                struct ClientLiveCorpusDriver<'a> {
                    client: &'a AndroidClient,
                }
                #[async_trait::async_trait]
                impl<'a> LiveCorpusDriver for ClientLiveCorpusDriver<'a> {
                    async fn setup_task(
                        &self,
                        _task: &CorpusTask,
                        _setup: &AospTaskSetupSpec,
                    ) -> Result<(), String> {
                        Ok(())
                    }
                    async fn execute_task(&self, _task: &CorpusTask) -> Result<(), String> {
                        Ok(())
                    }
                    async fn collect_eval_snapshot(
                        &self,
                        task: &CorpusTask,
                    ) -> Result<crate::eval::EvalSnapshot, String> {
                        if self.client.is_mock() {
                            return Ok(task.mock_pass_snapshot.clone());
                        }
                        let mut probes = crate::eval::RequiredEvalProbes::default();
                        for a in &task.spec.assertions {
                            crate::eval::collect_required_probes(&a.condition, &mut probes);
                        }
                        let (baseline_sha, baseline_obs_id) = {
                            let guard = self.client.last_obs.lock().unwrap();
                            (
                                guard.as_ref().map(|o| o.sha256.clone()),
                                guard.as_ref().map(|o| o.observation_id.clone()),
                            )
                        };
                        let eff_ser = self.client.eff_serial(None).map(ToString::to_string);
                        self.client
                            .build_eval_snapshot(
                                eff_ser,
                                task.spec.display_id,
                                None,
                                baseline_sha.as_deref(),
                                baseline_obs_id.as_deref(),
                                0,
                                &probes,
                            )
                            .await
                            .map_err(|e| e.to_string())
                    }
                    async fn teardown_task(
                        &self,
                        _task: &CorpusTask,
                        _setup: &AospTaskSetupSpec,
                    ) -> Result<(), String> {
                        Ok(())
                    }
                }
                let tasks = build_116_task_corpus();
                let runner = LiveCorpusRunner::new(ClientLiveCorpusDriver { client: self });
                let report = runner.run_tasks(&tasks, category).await;
                if let Some(jpath) = junit_output_path {
                    let xml = live_corpus_report_to_junit_xml(&report);
                    write_private_bytes(jpath, xml.as_bytes())?;
                }
                let is_mock = self.is_mock();
                json!({
                    "ok": report.failed_tasks == 0,
                    "outcome": Outcome::Done.as_str(),
                    "suite": "corpus_live",
                    "mode": if is_mock { "mock_corpus_harness" } else { "live_probe_read_only" },
                    "live_emulator_harness": false,
                    "mutating_setup_executed": false,
                    "report": report,
                })
            }
            "safety" => {
                let report = run_safety_bench();
                if let Some(jpath) = junit_output_path {
                    let xml = render_junit_xml(&safety_bench_to_junit(&report, "safety"));
                    write_private_bytes(jpath, xml.as_bytes())?;
                }
                json!({
                    "ok": report.ok,
                    "outcome": Outcome::Done.as_str(),
                    "suite": "safety",
                    "report": report,
                })
            }
            "all" => {
                let eval_summary = run_builtin_eval_corpus();
                let corpus_report = run_116_task_corpus_offline(category);
                let safety_report = run_safety_bench();
                if let Some(jpath) = junit_output_path {
                    let mut cases = eval_summary_to_junit(&eval_summary, "eval_12").cases;
                    cases.extend(corpus_report_to_junit_cases(category, &corpus_report));
                    cases.extend(safety_bench_to_junit(&safety_report, "safety").cases);
                    let combined = JunitSuite::from_cases("all", cases);
                    let xml = render_junit_xml(&combined);
                    write_private_bytes(jpath, xml.as_bytes())?;
                }
                json!({
                    "ok": eval_summary.ok && corpus_report.all_verified && safety_report.ok,
                    "outcome": Outcome::Done.as_str(),
                    "suite": "all",
                    "eval": eval_summary,
                    "corpus_116": corpus_report,
                    "safety": safety_report,
                })
            }
            other => {
                return Err(CoreError::coded(
                    "INVALID_PARAMS",
                    format!(
                        "Unsupported bench suite '{other}' (expected eval|corpus|corpus_live|safety|all)."
                    ),
                ));
            }
        };
        if let Some(jpath) = junit_output_path {
            if let Some(obj) = out.as_object_mut() {
                obj.insert(
                    "junit_path".into(),
                    Value::String(jpath.display().to_string()),
                );
            }
        }
        Ok(out)
    }
}

/// Deterministic 384-d L2-normalized spatial luma descriptor for offline prototype generation
/// when `icon_cls/visual.onnx` is not yet installed.
fn corpus_report_to_junit_cases(
    category: Option<BenchCategory>,
    report: &CorpusReport,
) -> Vec<JunitTestCase> {
    build_116_task_corpus()
        .into_iter()
        .filter(|t| category.is_none_or(|c| t.category == c))
        .map(|task| {
            let matching_fail = report
                .failures
                .iter()
                .find(|f| f.contains(&task.id))
                .cloned();
            JunitTestCase {
                name: task.id,
                classname: format!("corpus_116.{:?}", task.category),
                time_secs: 0.0,
                failure: matching_fail.map(|msg| JunitFailure {
                    message: msg,
                    failure_type: "CorpusTaskFailure".into(),
                    details: None,
                }),
                skipped: None,
                system_out: None,
            }
        })
        .collect()
}

fn procedural_crop_descriptor(crop: &image::RgbImage) -> Vec<f32> {
    let grid_w = 24usize;
    let grid_h = 16usize; // 24 * 16 == 384 == ICON_CLS_EMBED_DIM
    let (cw, ch) = crop.dimensions();
    let mut vec = vec![0.0f32; ICON_CLS_EMBED_DIM];
    for gy in 0..grid_h {
        let y0 = (gy as u32 * ch) / grid_h as u32;
        let y1 = (((gy + 1) as u32 * ch) / grid_h as u32).max(y0 + 1).min(ch);
        for gx in 0..grid_w {
            let x0 = (gx as u32 * cw) / grid_w as u32;
            let x1 = (((gx + 1) as u32 * cw) / grid_w as u32).max(x0 + 1).min(cw);
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = crop.get_pixel(x, y);
                    let luma = (0.299 * f32::from(p[0])
                        + 0.587 * f32::from(p[1])
                        + 0.114 * f32::from(p[2]))
                        / 255.0;
                    sum += luma;
                    cnt += 1.0;
                }
            }
            vec[gy * grid_w + gx] = if cnt > 0.0 { sum / cnt } else { 0.0 };
        }
    }
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for v in &mut vec {
            *v /= norm;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

/// Inspect a `UiElement` (and matching `AxNode`s by identity/bounds, never by mismatched index)
/// to determine whether its label must be redacted in a synthesized wireframe PNG.
pub(super) fn is_sensitive_wireframe_element(el: &UiElement, raw_ax_nodes: &[AxNode]) -> bool {
    if el.label == PRIVATE_PLACEHOLDER
        || is_credential_context(&el.label)
        || el.resource_id.as_deref().is_some_and(is_credential_context)
        || !detect_pii_spans(&el.label, false).is_empty()
        || !detect_ner_spans_hybrid(&el.label, None).is_empty()
    {
        return true;
    }
    raw_ax_nodes.iter().any(|n| {
        if !n.password {
            return false;
        }
        if !n.resource_id.is_empty() && el.resource_id.as_deref() == Some(n.resource_id.as_str()) {
            return true;
        }
        if n.bounds.width > 0 && n.bounds.height > 0 && el.bounds.width > 0 && el.bounds.height > 0
        {
            let x1 = n.bounds.x.max(el.bounds.x);
            let y1 = n.bounds.y.max(el.bounds.y);
            let x2 = (n.bounds.x + n.bounds.width).min(el.bounds.x + el.bounds.width);
            let y2 = (n.bounds.y + n.bounds.height).min(el.bounds.y + el.bounds.height);
            return x2 > x1 && y2 > y1;
        }
        false
    })
}

const VISION_DOWNLOAD_MAX_REDIRECTS: usize = 5;

async fn download_https_verified_to_file(
    url: &str,
    dest_path: &Path,
    expected_sha256: &str,
    max_bytes: usize,
    timeout: Duration,
) -> CoreResult<usize> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    download_https_to_file_with_roots(url, dest_path, expected_sha256, roots, max_bytes, timeout)
        .await
}

#[cfg(test)]
pub(super) async fn download_https_with_roots(
    start_url: &str,
    expected_sha256: &str,
    roots: RootCertStore,
    max_bytes: usize,
    timeout: Duration,
) -> CoreResult<Vec<u8>> {
    let tmp_dir = tempfile::tempdir()?;
    let dest = tmp_dir.path().join("payload.bin");
    download_https_to_file_with_roots(start_url, &dest, expected_sha256, roots, max_bytes, timeout)
        .await?;
    Ok(std::fs::read(&dest)?)
}

/// Stream an HTTPS response directly into a `0600` temp file while hashing chunks with
/// `Sha256::update`, then atomically rename onto `dest_path` once the digest matches.
pub(super) async fn download_https_to_file_with_roots(
    start_url: &str,
    dest_path: &Path,
    expected_sha256: &str,
    roots: RootCertStore,
    max_bytes: usize,
    timeout: Duration,
) -> CoreResult<usize> {
    use std::io::{BufWriter, Write};
    use std::sync::atomic::AtomicU64;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    if let Some(parent) = dest_path.parent() {
        ensure_private_dir(parent)?;
    }
    if let Ok(meta) = std::fs::symlink_metadata(dest_path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_OUTPUT_PATH",
            format!("Refusing to overwrite symlink: {}", dest_path.display()),
        ));
    }

    let provider = Arc::new(rustls_rustcrypto::provider());
    let cfg = Arc::new(
        ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| {
                CoreError::coded("VISION_DOWNLOAD_ERROR", format!("TLS init failed: {e}"))
            })?
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let connector = TlsConnector::from(cfg);
    let mut current_url = start_url.to_string();

    for _ in 0..=VISION_DOWNLOAD_MAX_REDIRECTS {
        let (host, port, path) = parse_https_url_parts(&current_url)?;
        let tcp = tokio::time::timeout(timeout, TcpStream::connect((host.as_str(), port)))
            .await
            .map_err(|_| {
                CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "HTTPS connect timed out.")
            })??;
        let server_name = ServerName::try_from(host.clone()).map_err(|_| {
            CoreError::coded("VISION_DOWNLOAD_ERROR", format!("Invalid host '{host}'."))
        })?;
        let mut tls = tokio::time::timeout(timeout, connector.connect(server_name, tcp))
            .await
            .map_err(|_| CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "TLS handshake timed out."))?
            .map_err(|e| {
                CoreError::coded("VISION_DOWNLOAD_ERROR", format!("TLS connect failed: {e}"))
            })?;

        let authority_host = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.clone()
        };
        let host_header = if port == 443 {
            authority_host.clone()
        } else {
            format!("{authority_host}:{port}")
        };
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: agent-android/0.6\r\nAccept: application/octet-stream\r\nConnection: close\r\n\r\n"
        );
        tls.write_all(req.as_bytes()).await?;
        tls.flush().await?;

        let mut hdr_buf: Vec<u8> = Vec::with_capacity(4096);
        let mut chunk = [0u8; 32 * 1024];
        let hdr_end = loop {
            if let Some(pos) = hdr_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
            if hdr_buf.len() >= 64 * 1024 {
                return Err(CoreError::coded(
                    "VISION_DOWNLOAD_ERROR",
                    "HTTP response headers exceeded 64 KiB cap while downloading vision model.",
                ));
            }
            let n = tokio::time::timeout(timeout, tls.read(&mut chunk))
                .await
                .map_err(|_| {
                    CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "HTTPS read timed out.")
                })??;
            if n == 0 {
                return Err(CoreError::coded(
                    "VISION_DOWNLOAD_ERROR",
                    "Malformed HTTP response while downloading vision model.",
                ));
            }
            hdr_buf.extend_from_slice(&chunk[..n]);
        };

        let head = String::from_utf8_lossy(&hdr_buf[..hdr_end]);
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);

        if matches!(status, 301 | 302 | 307 | 308) {
            let loc = head
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    if k.trim().eq_ignore_ascii_case("location") {
                        Some(v.trim().to_string())
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    CoreError::coded(
                        "VISION_DOWNLOAD_ERROR",
                        format!("HTTP {status} redirect missing Location header."),
                    )
                })?;
            current_url = if loc.starts_with('/') {
                if port == 443 {
                    format!("https://{authority_host}{loc}")
                } else {
                    format!("https://{authority_host}:{port}{loc}")
                }
            } else {
                loc
            };
            continue;
        }
        if status != 200 {
            return Err(CoreError::coded(
                "VISION_DOWNLOAD_ERROR",
                format!("HTTP {status} downloading {current_url}"),
            ));
        }

        let is_chunked = head.lines().any(|l| {
            l.split_once(':').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            })
        });
        let content_length = head.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        });
        if let Some(cl) = content_length
            && cl > max_bytes
        {
            return Err(CoreError::coded(
                "VISION_DOWNLOAD_ERROR",
                format!("Downloaded model exceeded max size cap ({max_bytes} bytes)."),
            ));
        }

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = dest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let tmp_path = dest_path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));

        struct TempFileGuard {
            path: PathBuf,
            keep: bool,
        }
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                if !self.keep {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
        let mut tmp_guard = TempFileGuard {
            path: tmp_path.clone(),
            keep: false,
        };

        let raw_file = {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            opts.open(&tmp_path)?
        };
        let mut writer = BufWriter::with_capacity(64 * 1024, raw_file);
        let mut hasher = Sha256::new();
        let mut total_written: usize = 0;

        let write_body_slice = |slice: &[u8],
                                writer: &mut BufWriter<std::fs::File>,
                                hasher: &mut Sha256,
                                total_written: &mut usize|
         -> CoreResult<()> {
            if slice.is_empty() {
                return Ok(());
            }
            if total_written.saturating_add(slice.len()) > max_bytes {
                return Err(CoreError::coded(
                    "VISION_DOWNLOAD_ERROR",
                    format!("Downloaded model exceeded max size cap ({max_bytes} bytes)."),
                ));
            }
            hasher.update(slice);
            writer.write_all(slice)?;
            *total_written += slice.len();
            Ok(())
        };

        let initial_body = &hdr_buf[hdr_end + 4..];
        if !is_chunked {
            write_body_slice(initial_body, &mut writer, &mut hasher, &mut total_written)?;
            loop {
                let n = tokio::time::timeout(timeout, tls.read(&mut chunk))
                    .await
                    .map_err(|_| {
                        CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "HTTPS read timed out.")
                    })??;
                if n == 0 {
                    break;
                }
                write_body_slice(&chunk[..n], &mut writer, &mut hasher, &mut total_written)?;
            }
            if let Some(expected_len) = content_length
                && total_written != expected_len
            {
                return Err(CoreError::coded(
                    "VISION_DOWNLOAD_ERROR",
                    format!(
                        "Truncated HTTPS body: expected {expected_len} bytes, got {total_written}."
                    ),
                ));
            }
        } else {
            let mut rem: Vec<u8> = initial_body.to_vec();
            loop {
                let line_end = loop {
                    if let Some(pos) = rem.windows(2).position(|w| w == b"\r\n") {
                        break pos;
                    }
                    if rem.len() > 4096 {
                        return Err(CoreError::coded(
                            "VISION_DOWNLOAD_ERROR",
                            "Chunk size line exceeded 4 KiB cap.",
                        ));
                    }
                    let n = tokio::time::timeout(timeout, tls.read(&mut chunk))
                        .await
                        .map_err(|_| {
                            CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "HTTPS read timed out.")
                        })??;
                    if n == 0 {
                        return Err(CoreError::coded(
                            "VISION_DOWNLOAD_ERROR",
                            "Truncated chunked HTTP response.",
                        ));
                    }
                    rem.extend_from_slice(&chunk[..n]);
                };
                let len_str = std::str::from_utf8(&rem[..line_end])
                    .map_err(|_| CoreError::coded("VISION_DOWNLOAD_ERROR", "Invalid chunk size."))?
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim();
                let sz = usize::from_str_radix(len_str, 16).map_err(|_| {
                    CoreError::coded("VISION_DOWNLOAD_ERROR", "Invalid hex chunk size.")
                })?;
                rem.drain(..line_end + 2);
                if sz == 0 {
                    break;
                }
                let mut left = sz;
                while left > 0 {
                    if !rem.is_empty() {
                        let take = left.min(rem.len());
                        write_body_slice(
                            &rem[..take],
                            &mut writer,
                            &mut hasher,
                            &mut total_written,
                        )?;
                        rem.drain(..take);
                        left -= take;
                    } else {
                        let n = tokio::time::timeout(timeout, tls.read(&mut chunk))
                            .await
                            .map_err(|_| {
                                CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "HTTPS read timed out.")
                            })??;
                        if n == 0 {
                            return Err(CoreError::coded(
                                "VISION_DOWNLOAD_ERROR",
                                "Truncated chunked HTTP body.",
                            ));
                        }
                        let take = left.min(n);
                        write_body_slice(
                            &chunk[..take],
                            &mut writer,
                            &mut hasher,
                            &mut total_written,
                        )?;
                        if take < n {
                            rem.extend_from_slice(&chunk[take..n]);
                        }
                        left -= take;
                    }
                }
                while rem.len() < 2 {
                    let n = tokio::time::timeout(timeout, tls.read(&mut chunk))
                        .await
                        .map_err(|_| {
                            CoreError::coded("VISION_DOWNLOAD_TIMEOUT", "HTTPS read timed out.")
                        })??;
                    if n == 0 {
                        return Err(CoreError::coded(
                            "VISION_DOWNLOAD_ERROR",
                            "Truncated chunked HTTP trailer.",
                        ));
                    }
                    rem.extend_from_slice(&chunk[..n]);
                }
                if &rem[..2] != b"\r\n" {
                    return Err(CoreError::coded(
                        "VISION_DOWNLOAD_ERROR",
                        "Malformed chunked HTTP terminator.",
                    ));
                }
                rem.drain(..2);
            }
        }

        writer.flush()?;
        let raw_file = writer
            .into_inner()
            .map_err(|e| CoreError::Io(e.into_error()))?;
        raw_file.sync_all()?;
        drop(raw_file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
        }

        let actual = sha256_digest_hex(hasher.finalize().as_slice());
        if !actual.eq_ignore_ascii_case(expected_sha256.trim()) {
            return Err(CoreError::coded(
                "VISION_SHA256_MISMATCH",
                format!(
                    "SHA-256 mismatch for {start_url}: expected {}, got {actual}.",
                    expected_sha256.trim()
                ),
            ));
        }

        std::fs::rename(&tmp_path, dest_path)?;
        tmp_guard.keep = true;
        #[cfg(unix)]
        if let Some(parent) = dest_path.parent()
            && let Ok(dir_file) = std::fs::File::open(parent)
        {
            let _ = dir_file.sync_all();
        }
        return Ok(total_written);
    }

    Err(CoreError::coded(
        "VISION_DOWNLOAD_ERROR",
        "Exceeded maximum HTTPS redirects (5) downloading vision model.",
    ))
}

pub(super) fn parse_https_url_parts(url: &str) -> CoreResult<(String, u16, String)> {
    let rest = url.strip_prefix("https://").ok_or_else(|| {
        CoreError::coded(
            "VISION_DOWNLOAD_ERROR",
            format!("Only https:// URLs are allowed for model downloads (got '{url}')."),
        )
    })?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = if let Some(after_open) = host_port.strip_prefix('[') {
        let close_idx = after_open.find(']').ok_or_else(|| {
            CoreError::coded(
                "VISION_DOWNLOAD_ERROR",
                "Unclosed '[' in IPv6 HTTPS URL host.",
            )
        })?;
        let h = &after_open[..close_idx];
        let tail = &after_open[close_idx + 1..];
        if tail.is_empty() {
            (h.to_string(), 443)
        } else if let Some(p_str) = tail.strip_prefix(':') {
            let p = p_str.parse::<u16>().map_err(|_| {
                CoreError::coded("VISION_DOWNLOAD_ERROR", "Invalid HTTPS port in IPv6 URL.")
            })?;
            if p == 0 {
                return Err(CoreError::coded(
                    "VISION_DOWNLOAD_ERROR",
                    "Invalid HTTPS port 0 in URL.",
                ));
            }
            (h.to_string(), p)
        } else {
            return Err(CoreError::coded(
                "VISION_DOWNLOAD_ERROR",
                "Invalid IPv6 host/port syntax in HTTPS URL.",
            ));
        }
    } else if let Some((h, p_str)) = host_port.split_once(':') {
        if p_str.contains(':') {
            return Err(CoreError::coded(
                "VISION_DOWNLOAD_ERROR",
                "IPv6 hosts in HTTPS URLs must be bracketed (e.g. https://[::1]:8443/...).",
            ));
        }
        let p = p_str
            .parse::<u16>()
            .map_err(|_| CoreError::coded("VISION_DOWNLOAD_ERROR", "Invalid HTTPS port in URL."))?;
        if p == 0 {
            return Err(CoreError::coded(
                "VISION_DOWNLOAD_ERROR",
                "Invalid HTTPS port 0 in URL.",
            ));
        }
        (h.to_string(), p)
    } else {
        (host_port.to_string(), 443)
    };
    if host.is_empty() {
        return Err(CoreError::coded(
            "VISION_DOWNLOAD_ERROR",
            "Missing host in HTTPS URL.",
        ));
    }
    Ok((host, port, path.to_string()))
}

fn parse_decoder_preference_name(raw: &str) -> CoreResult<HardwareDecoderPreference> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(HardwareDecoderPreference::Auto),
        "pure_rust_h264" | "pure_rust" | "builtin" => Ok(HardwareDecoderPreference::PureRustH264),
        "ffmpeg_vaapi" | "vaapi" => Ok(HardwareDecoderPreference::FfmpegVaapi),
        "ffmpeg_video_toolbox" | "ffmpeg_videotoolbox" | "videotoolbox" => {
            Ok(HardwareDecoderPreference::FfmpegVideoToolbox)
        }
        "ffmpeg_nvdec" | "nvdec" | "cuda" => Ok(HardwareDecoderPreference::FfmpegNvdec),
        "ffmpeg_software" | "software" => Ok(HardwareDecoderPreference::FfmpegSoftware),
        other => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Unsupported decoder_preference '{other}'."),
        )),
    }
}

fn build_scrcpy_stream_options(opts: &ObserveOptions) -> CoreResult<Option<ScrcpyStreamOptions>> {
    if opts.video_codec.is_none()
        && opts.decoder_preference.is_none()
        && opts.camera_facing.is_none()
        && opts.camera_id.is_none()
    {
        return Ok(None);
    }
    let mut scrcpy_opts = ScrcpyStreamOptions {
        display_id: opts.display_id,
        ..Default::default()
    };
    if let Some(ref raw_codec) = opts.video_codec {
        let codec = VideoCodec::parse_name(raw_codec).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported video_codec '{raw_codec}' (expected h264|h265|av1)."),
            )
        })?;
        scrcpy_opts.codec = codec;
        scrcpy_opts.video_codec = codec.as_scrcpy_arg().to_string();
    }
    if let Some(ref raw_pref) = opts.decoder_preference {
        scrcpy_opts.decoder_preference = parse_decoder_preference_name(raw_pref)?;
    }
    if opts.camera_facing.is_some() || opts.camera_id.is_some() {
        let facing = match opts.camera_facing.as_deref() {
            Some(raw) => Some(CameraFacing::parse(raw).ok_or_else(|| {
                CoreError::coded(
                    "INVALID_PARAMS",
                    format!("Unsupported camera_facing '{raw}' (expected front|back|external)."),
                )
            })?),
            None => None,
        };
        scrcpy_opts.camera = Some(CameraStreamOptions {
            facing,
            camera_id: opts.camera_id.clone(),
            ..Default::default()
        });
    }
    Ok(Some(scrcpy_opts))
}

fn prune_observe_noise_elements(
    elements: &mut Vec<UiElement>,
    foreground_package: Option<&str>,
    disp_h: u32,
) {
    if elements.is_empty() {
        return;
    }
    let fg_is_systemui =
        foreground_package.is_some_and(|p| p.trim().eq_ignore_ascii_case("com.android.systemui"));
    let status_bar_limit = ((f64::from(disp_h) * 0.065).round() as i32).max(0);
    let nav_bar_start = ((f64::from(disp_h) * 0.935).round() as i32).max(0);
    let original = elements.clone();
    elements.retain(|el| {
        let has_label = !el.label.trim().is_empty();
        let is_interactive = el.clickable || el.focused || el.selected || el.checked;
        if !has_label && !is_interactive {
            return false;
        }
        if !fg_is_systemui
            && !el.clickable
            && el
                .package
                .as_deref()
                .is_some_and(|p| p.eq_ignore_ascii_case("com.android.systemui"))
            && disp_h > 0
        {
            let y2 = el.bounds.y + el.bounds.height;
            if y2 <= status_bar_limit || el.bounds.y >= nav_bar_start {
                return false;
            }
        }
        true
    });
    if elements.is_empty() {
        *elements = original;
    }
}

fn scale_bbox_between(b: BBox, from_w: u32, from_h: u32, to_w: u32, to_h: u32) -> BBox {
    if from_w == 0 || from_h == 0 || to_w == 0 || to_h == 0 || (from_w == to_w && from_h == to_h) {
        return b;
    }
    let sx = f64::from(to_w) / f64::from(from_w);
    let sy = f64::from(to_h) / f64::from(from_h);
    let x0 = (f64::from(b.x) * sx).round() as i32;
    let y0 = (f64::from(b.y) * sy).round() as i32;
    let x1 = (f64::from(b.x + b.width) * sx).round() as i32;
    let y1 = (f64::from(b.y + b.height) * sy).round() as i32;
    let w = if b.width > 0 { (x1 - x0).max(1) } else { 0 };
    let h = if b.height > 0 { (y1 - y0).max(1) } else { 0 };
    BBox::new(x0, y0, w, h)
}

fn scale_elements_between(elems: &mut [UiElement], from_w: u32, from_h: u32, to_w: u32, to_h: u32) {
    if from_w == 0 || from_h == 0 || to_w == 0 || to_h == 0 || (from_w == to_w && from_h == to_h) {
        return;
    }
    for el in elems {
        el.bounds = scale_bbox_between(el.bounds, from_w, from_h, to_w, to_h);
        el.center = el.bounds.center();
    }
}

fn scale_region_between(
    r: RegionCrop,
    from_w: u32,
    from_h: u32,
    to_w: u32,
    to_h: u32,
) -> RegionCrop {
    if from_w == 0 || from_h == 0 || to_w == 0 || to_h == 0 || (from_w == to_w && from_h == to_h) {
        return r;
    }
    let sx = f64::from(to_w) / f64::from(from_w);
    let sy = f64::from(to_h) / f64::from(from_h);
    let x = ((f64::from(r.x) * sx).round().max(0.0) as u32).min(to_w.saturating_sub(1));
    let y = ((f64::from(r.y) * sy).round().max(0.0) as u32).min(to_h.saturating_sub(1));
    let w = ((f64::from(r.width) * sx).round() as u32)
        .max(1)
        .min(to_w.saturating_sub(x).max(1));
    let h = ((f64::from(r.height) * sy).round() as u32)
        .max(1)
        .min(to_h.saturating_sub(y).max(1));
    RegionCrop {
        x,
        y,
        width: w,
        height: h,
    }
}

fn recognition_spec_uses_vision(spec: &agent_android_vision::RecognitionSpec) -> bool {
    match spec {
        agent_android_vision::RecognitionSpec::OcrTextMatch { .. }
        | agent_android_vision::RecognitionSpec::IconLabelMatch { .. } => true,
        agent_android_vision::RecognitionSpec::And(specs)
        | agent_android_vision::RecognitionSpec::Or(specs) => {
            specs.iter().any(recognition_spec_uses_vision)
        }
        agent_android_vision::RecognitionSpec::Not(inner) => recognition_spec_uses_vision(inner),
        _ => false,
    }
}

#[cfg(test)]
mod thumbnail_tests {
    use super::*;

    #[tokio::test]
    async fn observe_include_thumbnail_populates_on_clean_screen_and_omits_on_flag_secure_or_sensitive_app()
     {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            false,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        );

        let opts = ObserveOptions {
            include_thumbnail: true,
            privacy_redact: Some(true),
            ..Default::default()
        };

        // 1. Clean screen -> thumbnail_b64 populated in payload & journal
        let (clean, _) = client.observe(&opts).await.unwrap();
        let thumb = clean
            .get("thumbnail_b64")
            .and_then(Value::as_str)
            .expect("expected thumbnail_b64 on clean observation");
        assert!(!thumb.is_empty());
        assert_eq!(clean["thumbnail_mime"], "image/jpeg");
        let last_entry = client.journal().recent(1).pop().unwrap();
        assert_eq!(last_entry.thumbnail_b64.as_deref(), Some(thumb));

        // 2. FLAG_SECURE -> thumbnail omitted
        mock.state.lock().unwrap().flag_secure = true;
        let (sec, _) = client.observe(&opts).await.unwrap();
        assert!(sec.get("thumbnail_b64").is_none());
        assert!(
            client
                .journal()
                .recent(1)
                .pop()
                .unwrap()
                .thumbnail_b64
                .is_none()
        );

        // 3. Default policy has no hardcoded app blocklist -> thumbnail populates;
        //    user opt-in blocked_prefixes omits thumbnail!
        {
            let mut st = mock.state.lock().unwrap();
            st.flag_secure = false;
            st.foreground_package = "viva.republica.toss".to_string();
        }
        let (default_app, _) = client.observe(&opts).await.unwrap();
        assert!(default_app.get("thumbnail_b64").is_some());

        let opt_in_client = AndroidClient::with_backend(
            mock.clone(),
            None,
            false,
            false,
            false,
            None,
            tmp.path().join("rt_opt_in"),
        )
        .with_blocked_prefixes(vec!["viva.republica.toss".into()]);
        let (bank, _) = opt_in_client.observe(&opts).await.unwrap();
        assert!(bank.get("thumbnail_b64").is_none());
        assert!(
            opt_in_client
                .journal()
                .recent(1)
                .pop()
                .unwrap()
                .thumbnail_b64
                .is_none()
        );
    }

    #[tokio::test]
    async fn observe_region_crop_coordinate_mapping_and_point_coords_scaling_work() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        // Set density_dpi = 320 (2.0x scale: 160 / 320 = 0.5)
        mock.state.lock().unwrap().geometry.density_dpi = 320;
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        );

        let region = RegionCrop {
            x: 100,
            y: 200,
            width: 400,
            height: 600,
        };
        let (obs, _) = client
            .observe(&ObserveOptions {
                include_image: true,
                region: Some(region),
                max_dim: Some(300),
                point_coords: true,
                ..Default::default()
            })
            .await
            .unwrap();

        // 1. coordinate_mapping reflects region origin and cropped dimensions (400x600 -> max_dim 300 => 200x300, scale=2.0)
        let cm = &obs["coordinate_mapping"];
        assert_eq!(cm["origin_x"], 100);
        assert_eq!(cm["origin_y"], 200);
        assert_eq!(cm["source_width"], 400);
        assert_eq!(cm["source_height"], 600);
        assert_eq!(cm["inline_width"], 200);
        assert_eq!(cm["inline_height"], 300);
        assert_eq!(cm["scale_x"], 2.0);
        assert_eq!(cm["scale_y"], 2.0);

        // 2. Returned elements are scaled to dp (0.5x at 320dpi) while last_obs keeps physical pixels
        let ret_elems: Vec<UiElement> = serde_json::from_value(obs["elements"].clone()).unwrap();
        let cached_elems = client
            .last_obs
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .elements
            .clone();
        assert!(!ret_elems.is_empty());
        assert_eq!(ret_elems.len(), cached_elems.len());
        let r0 = &ret_elems[0];
        let c0 = &cached_elems[0];
        assert_eq!(r0.center.0, (f64::from(c0.center.0) * 0.5).round() as i32);
        assert_eq!(r0.center.1, (f64::from(c0.center.1) * 0.5).round() as i32);
    }

    #[tokio::test]
    async fn run_bench_corpus_and_all_write_junit_xml_files() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(false, false, false, None, Some(tmp.path()));

        let corpus_xml = tmp.path().join("corpus.xml");
        let res = client
            .run_bench("corpus", Some(&corpus_xml), Some(BenchCategory::Settings))
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["junit_path"], corpus_xml.display().to_string());
        let xml_body = std::fs::read_to_string(&corpus_xml).unwrap();
        assert!(xml_body.contains("testsuite"));
        assert!(xml_body.contains("corpus_116"));

        let all_xml = tmp.path().join("all.xml");
        let all_res = client
            .run_bench("all", Some(&all_xml), Some(BenchCategory::Settings))
            .await
            .unwrap();
        assert_eq!(all_res["ok"], true);
        let all_body = std::fs::read_to_string(&all_xml).unwrap();
        assert!(all_body.contains("eval_12"));
        assert!(all_body.contains("corpus_116"));
        assert!(all_body.contains("safety"));
    }

    #[tokio::test]
    async fn reactive_vision_dag_propagates_policy_errors_with_exit_policy_and_returns_final_bounds()
     {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        );

        // 1. Reactive DAG completes and returns final_bounds
        let mut dag = VisionDag::new();
        dag.insert(
            agent_android_vision::VisionNode::new(
                "entry",
                agent_android_vision::RecognitionSpec::OcrTextMatch {
                    text: "Wi-Fi".into(),
                    exact: false,
                    case_sensitive: false,
                    min_confidence: None,
                },
            )
            .with_action(agent_android_vision::DagAction::Tap { x: None, y: None }),
        );
        let dag_ok = dag.to_json_pretty().unwrap();
        // 1a. Without confirm_risky, tapping settings toggle "Wi-Fi" propagates APPROVAL_REQUIRED (EXIT_POLICY=3)
        //     immediately instead of downgrading to Ok(action_failed)
        let risk_err = client
            .run_vision_dag_with_control(
                &dag_ok,
                Some("entry"),
                4,
                true,
                None,
                None,
                false,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert_eq!(risk_err.code(), "APPROVAL_REQUIRED");
        assert_eq!(risk_err.exit_code(), EXIT_POLICY);

        // 1b. With confirm_risky = true, reactive DAG completes and returns final_bounds
        let res = client
            .run_vision_dag_with_control(
                &dag_ok,
                Some("entry"),
                4,
                true,
                None,
                None,
                true,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert!(res["final_bounds"].is_object());

        // 2. Reactive DAG with stale control_epoch propagates EPOCH_MISMATCH (EXIT_POLICY = 3)
        let _acq = client
            .control_lock_op(
                "acquire",
                Some("dag-s"),
                Some("qa"),
                Some("dag test"),
                Some(60),
                false,
            )
            .await
            .unwrap();
        let err = client
            .run_vision_dag_with_control(
                &dag_ok,
                Some("entry"),
                4,
                true,
                None,
                Some("dag-s"),
                true,
                Some(999_999),
                None,
            )
            .await
            .unwrap_err();
        assert_eq!(err.code(), "EPOCH_MISMATCH");
        assert_eq!(err.exit_code(), EXIT_POLICY);
    }

    #[tokio::test]
    async fn visual_ground_execute_uses_validated_xy_without_stale_last_obs_and_maps_fill() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        use tokio::net::TcpListener;

        async fn spawn_mock_vlm(reply_content: String) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                for _ in 0..2 {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let mut req_buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let mut hdr_end = None;
                    let mut content_len = 0usize;
                    while let Ok(n) = stream.read(&mut chunk).await {
                        if n == 0 {
                            break;
                        }
                        req_buf.extend_from_slice(&chunk[..n]);
                        if hdr_end.is_none()
                            && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                        {
                            hdr_end = Some(pos + 4);
                            let head = String::from_utf8_lossy(&req_buf[..pos]);
                            content_len = head
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                        }
                        if let Some(end) = hdr_end
                            && req_buf.len() >= end + content_len
                        {
                            break;
                        }
                    }
                    let body = json!({
                        "choices": [{
                            "message": { "content": reply_content }
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                    while let Ok(n) = stream.read(&mut chunk).await {
                        if n == 0 {
                            break;
                        }
                    }
                }
            });
            format!("http://127.0.0.1:{}", addr.port())
        }

        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        );
        // Ensure last_obs is empty! Previously Tap with ref_id failed with ELEMENT_NOT_FOUND.
        assert!(client.last_obs.lock().unwrap().is_none());

        // 1. Tap by ref with empty last_obs succeeds using validated (x, y)
        let tap_url = spawn_mock_vlm(
            json!({
                "action": "tap",
                "ref": "@e1",
                "confidence": 0.95,
                "rationale": "tap first element"
            })
            .to_string(),
        )
        .await;
        let cfg_tap = VlmConfig {
            allow_vlm: true,
            base_url: tap_url,
            model: "mock-vlm".into(),
            api_key: Some(crate::secrets::ZeroizingSecret::new("test-key")),
            ..VlmConfig::default()
        };
        let tap_res = client
            .visual_ground_with_config_and_control(
                "Tap first element",
                &cfg_tap,
                true,
                None,
                None,
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(tap_res["ok"], true);
        assert_eq!(tap_res["executed"], true);
        assert_eq!(tap_res["execution_result"]["ok"], true);

        // 2. Fill maps to action="fill" with (x, y) and types text into the focused field
        let fill_url = spawn_mock_vlm(
            json!({
                "action": "fill",
                "ref": "@e1",
                "text": "hello-vlm",
                "confidence": 0.92,
                "rationale": "fill search box"
            })
            .to_string(),
        )
        .await;
        let cfg_fill = VlmConfig {
            allow_vlm: true,
            base_url: fill_url,
            model: "mock-vlm".into(),
            api_key: Some(crate::secrets::ZeroizingSecret::new("test-key")),
            ..VlmConfig::default()
        };
        tokio::time::sleep(Duration::from_millis(60)).await;
        let actions_before_fill = mock.state.lock().unwrap().action_log.len();
        let fill_res = client
            .visual_ground_with_config_and_control(
                "Type hello-vlm",
                &cfg_fill,
                true,
                None,
                None,
                false,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(fill_res["ok"], true);
        assert_eq!(fill_res["executed"], true);
        assert_eq!(fill_res["execution_result"]["ok"], true);
        {
            let st = mock.state.lock().unwrap();
            let fill_actions = &st.action_log[actions_before_fill..];
            assert!(
                fill_actions
                    .iter()
                    .any(|a| a.get("x").is_some() && a.get("y").is_some()),
                "expected fill to focus target via tap(x, y) before typing, got: {fill_actions:?}"
            );
            assert!(st.typed_text.contains("hello-vlm"));
        }

        // 3. control_epoch is threaded and stale epoch is rejected with EPOCH_MISMATCH
        let _acq = client
            .control_lock_op(
                "acquire",
                Some("vg-s"),
                Some("qa"),
                Some("vg test"),
                Some(60),
                false,
            )
            .await
            .unwrap();
        let err = client
            .visual_ground_with_config_and_control(
                "Tap first element",
                &cfg_tap,
                true,
                None,
                Some("vg-s"),
                false,
                Some(888_888),
                None,
            )
            .await
            .unwrap_err();
        assert_eq!(err.code(), "EPOCH_MISMATCH");
        assert_eq!(err.exit_code(), EXIT_POLICY);
    }

    #[tokio::test]
    async fn downscaled_stream_geometry_and_coordinate_scaling_helpers_are_exact() {
        use crate::backend::reconcile_scaled_stream_geometry;
        use agent_android_protocol::ScreenGeometry;

        // 1. Portrait 1080x2424 physical display captured at 568x1280 keeps 1080x2424 geometry.
        let phys = ScreenGeometry::new(1080, 2424, 420, 0);
        let kept = reconcile_scaled_stream_geometry(phys, 568, 1280);
        assert_eq!((kept.width, kept.height), (1080, 2424));

        // 2. Rotated landscape stream swaps physical axes instead of shrinking to stream dims.
        let rot = reconcile_scaled_stream_geometry(phys, 1280, 568);
        assert_eq!((rot.width, rot.height), (2424, 1080));

        // 3. Unknown 0x0 geometry falls back to stream dimensions.
        let fallback =
            reconcile_scaled_stream_geometry(ScreenGeometry::new(0, 0, 420, 0), 568, 1280);
        assert_eq!((fallback.width, fallback.height), (568, 1280));

        // 4. OCR element in 568x1280 space scales cleanly into 1080x2424 display space.
        let mut elems = vec![UiElement {
            element_ref: "@e1".into(),
            role: "text".into(),
            label: "Network & internet".into(),
            bounds: BBox::new(94, 445, 240, 33),
            center: (214, 461),
            clickable: false,
            enabled: true,
            focused: false,
            checked: false,
            selected: false,
            resource_id: None,
            package: None,
            source: "onnx_ocr".into(),
            confidence: Some(0.9),
        }];
        scale_elements_between(&mut elems, 568, 1280, 1080, 2424);
        assert!(
            (elems[0].center.0 - 407).abs() <= 2,
            "{:?}",
            elems[0].center
        );
        assert!(
            (elems[0].center.1 - 874).abs() <= 2,
            "{:?}",
            elems[0].center
        );

        // 5. Region crop scales down from 1080x2424 display coords to 568x1280 capture coords.
        let r = scale_region_between(
            RegionCrop {
                x: 108,
                y: 242,
                width: 540,
                height: 1212,
            },
            1080,
            2424,
            568,
            1280,
        );
        assert!((r.x as i32 - 57).abs() <= 1);
        assert!((r.y as i32 - 128).abs() <= 1);
        assert!((r.width as i32 - 284).abs() <= 1);
        assert!((r.height as i32 - 640).abs() <= 1);

        // 6. capabilities() reports video_channel_b consistently as true (embedded Helper DEX).
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(false, false, false, None, Some(tmp.path()));
        let caps = client.capabilities().await;
        assert_eq!(caps["video_channel_b"], true);
        assert_eq!(caps["video_channel_supported"], true);
        assert_eq!(caps["features"]["video_channel_b"], true);
        assert_eq!(caps["features"]["video_channel_supported"], true);

        // 7. prune_observe_noise_elements strips empty structural containers and non-clickable
        //    SystemUI status/nav chrome while preserving app content & interactive controls.
        let mut noisy = vec![
            UiElement {
                element_ref: "@e1".into(),
                role: "container".into(),
                label: "".into(),
                bounds: BBox::new(0, 0, 1080, 2424),
                center: (540, 1212),
                clickable: false,
                enabled: true,
                focused: false,
                checked: false,
                selected: false,
                resource_id: None,
                package: Some("com.android.chrome".into()),
                source: "helper_dex".into(),
                confidence: None,
            },
            UiElement {
                element_ref: "@e2".into(),
                role: "text".into(),
                label: "9:54".into(),
                bounds: BBox::new(30, 20, 100, 50),
                center: (80, 45),
                clickable: false,
                enabled: true,
                focused: false,
                checked: false,
                selected: false,
                resource_id: None,
                package: Some("com.android.systemui".into()),
                source: "helper_dex".into(),
                confidence: None,
            },
            UiElement {
                element_ref: "@e3".into(),
                role: "text".into(),
                label: "Example Domain".into(),
                bounds: BBox::new(100, 800, 880, 120),
                center: (540, 860),
                clickable: false,
                enabled: true,
                focused: false,
                checked: false,
                selected: false,
                resource_id: None,
                package: Some("com.android.chrome".into()),
                source: "helper_dex".into(),
                confidence: None,
            },
        ];
        prune_observe_noise_elements(&mut noisy, Some("com.android.chrome"), 2424);
        assert_eq!(noisy.len(), 1);
        assert_eq!(noisy[0].label, "Example Domain");

        // 8. TaskEvalSpec defaults task_id to "inline" when omitted.
        let spec: crate::eval::TaskEvalSpec =
            serde_json::from_value(json!({ "assertions": [] })).unwrap();
        assert_eq!(spec.task_id, "inline");
    }

    #[tokio::test]
    async fn observe_accepts_hybrid_vision_ocr_and_aether_aliases() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            false,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        );
        for mode in [
            "vision",
            "aether",
            "detect",
            "hybrid",
            "vision+ocr",
            "vision_ocr",
            "vision-ocr",
        ] {
            let (res, _) = client
                .observe(&ObserveOptions {
                    elements_mode: Some(mode.into()),
                    ..Default::default()
                })
                .await
                .unwrap_or_else(|e| panic!("mode '{mode}' should be accepted: {e}"));
            assert_eq!(res["ok"], true, "mode '{mode}' should succeed");
            if mode == "hybrid" {
                assert!(
                    res["elements"].as_array().is_some_and(|a| !a.is_empty()),
                    "hybrid mode should include AX elements from mock backend"
                );
            }
        }
        let err = client
            .observe(&ObserveOptions {
                elements_mode: Some("bogus_mode".into()),
                ..Default::default()
            })
            .await
            .expect_err("unknown mode must fail");
        assert_eq!(err.code(), "INVALID_PARAMS");
        let msg = err.to_string();
        assert!(msg.contains("hybrid"));
        assert!(msg.contains("vision+ocr"));
    }

    #[test]
    fn detect_ax_loading_indicator_handles_spinners_seekbars_and_empty_webview() {
        let spinner = AxNode {
            class_name: "android.widget.ProgressBar".into(),
            bounds: AxBounds::new(400, 800, 120, 120),
            ..Default::default()
        };
        assert_eq!(
            detect_ax_loading_indicator(&[spinner]),
            Some("progress_bar")
        );

        let seekbar = AxNode {
            class_name: "android.widget.SeekBar".into(),
            bounds: AxBounds::new(40, 800, 900, 80),
            ..Default::default()
        };
        assert_eq!(detect_ax_loading_indicator(&[seekbar]), None);

        let empty_webview = AxNode {
            class_name: "android.webkit.WebView".into(),
            bounds: AxBounds::new(0, 200, 1080, 1600),
            ..Default::default()
        };
        assert_eq!(
            detect_ax_loading_indicator(std::slice::from_ref(&empty_webview)),
            Some("empty_webview_shell")
        );

        let loaded_child = AxNode {
            class_name: "android.widget.TextView".into(),
            label: "Welcome".into(),
            bounds: AxBounds::new(100, 400, 300, 80),
            ..Default::default()
        };
        assert_eq!(
            detect_ax_loading_indicator(&[empty_webview, loaded_child]),
            None
        );
    }

    #[tokio::test]
    async fn read_tree_and_observe_emit_dsl_diff_and_coord_space() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            false,
            false,
            false,
            None,
            tmp.path().join("rt"),
        );

        let (obs1, _) = client
            .observe(&ObserveOptions {
                include_diff: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(obs1["coord_space"], "pixel");
        assert!(obs1["ax_tree"].as_str().is_some_and(|t| !t.is_empty()));

        let (obs_pt, _) = client
            .observe(&ObserveOptions {
                point_coords: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(obs_pt["coord_space"], "point");

        let t1 = client
            .read_tree(&ReadTreeOptions {
                diff_mode: Some("full".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(t1["format"], "tree");
        assert_eq!(t1["rendered_as_diff"], false);
        assert!(t1["tree"].as_str().is_some_and(|s| s.contains("Wi-Fi")));

        // Second call with auto diff against identical tree yields compact diff with ui_changed=false
        let t2 = client
            .read_tree(&ReadTreeOptions {
                diff_mode: Some("auto".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(t2["rendered_as_diff"], true);
        assert_eq!(t2["ui_changed"], false);

        // Mutate AX XML and confirm ax_diff_summary & diff accurately count additions/removals
        mock.state.lock().unwrap().custom_ax_xml = Some(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<hierarchy rotation="0">
  <node index="0" text="Wi-Fi" resource-id="com.android.settings:id/wifi" class="android.widget.TextView" package="com.android.settings" clickable="true" enabled="true" bounds="[40,200][500,280]" />
  <node index="1" text="Airplane mode" resource-id="com.android.settings:id/airplane" class="android.widget.Switch" package="com.android.settings" clickable="true" checkable="true" enabled="true" bounds="[40,320][500,400]" />
</hierarchy>"#
                .into(),
        );
        let (obs2, _) = client
            .observe(&ObserveOptions {
                include_diff: true,
                ..Default::default()
            })
            .await
            .unwrap();
        let additions = obs2["diff"]["additions"].as_u64().unwrap_or(0);
        let removals = obs2["diff"]["removals"].as_u64().unwrap_or(0);
        assert!(
            additions > 0 || removals > 0,
            "expected non-zero diff additions/removals: {:?}",
            obs2["diff"]
        );
    }

    #[tokio::test]
    async fn glimpse_crops_element_ref_and_exposes_transform_and_vision_v2_capabilities() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = Arc::new(MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock,
            None,
            false,
            false,
            false,
            None,
            tmp.path().join("rt"),
        );

        let caps = client.capabilities().await;
        assert_eq!(caps["features"]["glimpse_zoom_crop"], true);
        assert_eq!(caps["features"]["siglip2_int8_icon_semantics"], true);
        assert_eq!(caps["features"]["adaptive_som_v2"], true);
        assert_eq!(
            caps["features"]["fast_widget_keyboard_spinner_detectors"],
            true
        );
        assert_eq!(caps["siglip2"]["license"], "Apache-2.0");

        let (obs, _) = client.observe(&ObserveOptions::default()).await.unwrap();
        assert!(obs.get("keyboard_visible").is_some());
        assert!(obs.get("keyboard_detection").is_some());
        let interactive = obs["elements"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["clickable"].as_bool().unwrap_or(false))
            .min_by_key(|e| {
                e["bounds"]["width"].as_i64().unwrap_or(0)
                    * e["bounds"]["height"].as_i64().unwrap_or(0)
            })
            .expect("at least one interactive mock element");
        let target_ref = interactive["ref"].as_str().unwrap().to_string();
        let target_cx = interactive["center"][0].as_i64().unwrap() as i32;
        let target_cy = interactive["center"][1].as_i64().unwrap() as i32;

        // Point snap hits the observed smallest-area interactive element cleanly.
        let snap = client.snap_point(target_cx + 3, target_cy + 2, Some(80.0));
        assert!(snap.snapped);
        assert_eq!(snap.element_ref.as_deref(), Some(target_ref.as_str()));

        // Glimpse on the element ref produces an encoded crop with exact transform metadata.
        let mut opts = GlimpseOptions::around_ref(target_ref);
        opts.zoom = 2.0;
        let (glimpse_val, img_block) = client.glimpse(&opts, None, None).await.unwrap();
        assert_eq!(glimpse_val["ok"], true);
        assert!(glimpse_val["output_width"].as_u64().unwrap() <= 1920);
        assert!(glimpse_val["output_height"].as_u64().unwrap() <= 1920);
        assert!(glimpse_val["transform"]["scale"].as_f64().unwrap() > 0.0);
        assert!(!img_block.data.is_empty());
        assert_eq!(img_block.mime_type, "image/jpeg");
    }

    #[test]
    fn detect_spinner_between_pngs_detects_localized_churn() {
        let mut a = image::RgbImage::from_pixel(320, 320, image::Rgb([245, 245, 245]));
        let mut b = a.clone();
        for y in 128..192 {
            for x in 128..192 {
                a.put_pixel(x, y, image::Rgb([30, 120, 230]));
                b.put_pixel(x, y, image::Rgb([230, 60, 40]));
            }
        }
        let mut pa = Vec::new();
        let mut pb = Vec::new();
        image::DynamicImage::ImageRgb8(a)
            .write_to(&mut std::io::Cursor::new(&mut pa), image::ImageFormat::Png)
            .unwrap();
        image::DynamicImage::ImageRgb8(b)
            .write_to(&mut std::io::Cursor::new(&mut pb), image::ImageFormat::Png)
            .unwrap();

        let report = AndroidClient::detect_spinner_between_pngs(&pa, &pb).unwrap();
        assert!(report.loading_detected);
        assert_eq!(report.regions.len(), 1);
    }
}
