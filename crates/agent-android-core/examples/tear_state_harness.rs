//! Deterministic JSON-lines state-machine harness for `anomalyco/tear` MBT/PBT tests.
//!
//! Exercises the real `agent-android-core` production types inside isolated `TempDir` sandboxes:
//! - `ControlLock` (acquire / renew / preempt / release / monotonic `control_epoch` & `EPOCH_MISMATCH`)
//! - `TaintTracker` (Unknown -> taint + lock-free `abort_flag` -> clear_on_observe + corrupt disk)
//! - `HIDInputQuarantine` (cross-process persistence, per-serial isolation, corrupt file fail-closed)
//! - `ControlPolicy` 3-state `request_id` machine (`InFlight` -> `Done` | `NotSent` | `UnknownRecorded`)
//! - `AndroidClient` + `CanvasOrchestrator` (concurrent observe/act, `CanvasRef`, layout projection)

#![forbid(unsafe_code)]

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use agent_android_core::{
    AndroidAction, AndroidClient, CanvasActRequest, CanvasActionItem, CanvasLayoutMode,
    CanvasObserveOptions, CanvasOrchestrator, CanvasPlatform, CanvasRect, CanvasRef, ControlLock,
    ControlPolicy, HIDInputQuarantine, Outcome, TaintTracker, compute_canvas_layout,
    parse_canvas_device_specs, project_bounds_to_canvas,
};
use serde_json::{Value, json};
use tempfile::TempDir;

struct HarnessState {
    _tmp: TempDir,
    runtime_dir: PathBuf,
    bug: Option<String>,
    lock: ControlLock,
    taint: TaintTracker,
    quarantine: HIDInputQuarantine,
    policy: ControlPolicy,
    client: Arc<AndroidClient>,
    canvas: CanvasOrchestrator,
}

impl HarnessState {
    fn new(bug: Option<String>) -> Self {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let runtime_dir = tmp.path().to_path_buf();
        let lock = ControlLock::new(&runtime_dir, true);
        let taint = TaintTracker::with_path(runtime_dir.join("taint.json"));
        let quarantine = HIDInputQuarantine::new(runtime_dir.clone());
        let policy = ControlPolicy::from_flags(true, false, false, None, Some(&runtime_dir));
        let client_rt = runtime_dir.join("client");
        let client = Arc::new(
            AndroidClient::mock(true, false, false, None, Some(&client_rt))
                .with_min_action_interval_ms(0.0),
        );
        let canvas = CanvasOrchestrator::new(Arc::clone(&client));
        Self {
            _tmp: tmp,
            runtime_dir,
            bug,
            lock,
            taint,
            quarantine,
            policy,
            client,
            canvas,
        }
    }

    fn has_bug(&self, name: &str) -> bool {
        self.bug.as_deref() == Some(name)
    }

    async fn handle(&mut self, req: Value) -> Value {
        let op = req.get("op").and_then(Value::as_str).unwrap_or("");
        match op {
            "reset" => {
                let bug = req
                    .get("bug")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                *self = Self::new(bug);
                json!({ "ok": true })
            }
            "lock_acquire" => {
                let session = req.get("session").and_then(Value::as_str);
                let owner = req.get("owner").and_then(Value::as_str);
                let reason = req.get("reason").and_then(Value::as_str);
                let ttl = req.get("ttl").and_then(Value::as_u64);
                if self.has_bug("lock-double-acquire") {
                    let _ = self.lock.force_release_on_estop();
                }
                match self.lock.acquire(session, owner, reason, ttl) {
                    Ok(resp) => json!({
                        "ok": resp.ok,
                        "control_lock": resp.control_lock,
                        "epoch": resp.control_epoch.unwrap_or_else(|| self.lock.current_epoch().unwrap_or(0)),
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "epoch": self.lock.current_epoch().unwrap_or(0),
                    }),
                }
            }
            "lock_renew" => {
                let session = req.get("session").and_then(Value::as_str);
                let ttl = req.get("ttl").and_then(Value::as_u64);
                match self.lock.renew(session, ttl) {
                    Ok(resp) => json!({
                        "ok": resp.ok,
                        "control_lock": resp.control_lock,
                        "epoch": resp.control_epoch.unwrap_or_else(|| self.lock.current_epoch().unwrap_or(0)),
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "epoch": self.lock.current_epoch().unwrap_or(0),
                    }),
                }
            }
            "lock_preempt" => {
                let session = req.get("session").and_then(Value::as_str);
                let owner = req.get("owner").and_then(Value::as_str);
                let reason = req.get("reason").and_then(Value::as_str);
                let ttl = req.get("ttl").and_then(Value::as_u64);
                match self.lock.preempt(session, owner, reason, ttl) {
                    Ok(resp) => json!({
                        "ok": resp.ok,
                        "control_lock": resp.control_lock,
                        "epoch": resp.control_epoch.unwrap_or_else(|| self.lock.current_epoch().unwrap_or(0)),
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "epoch": self.lock.current_epoch().unwrap_or(0),
                    }),
                }
            }
            "lock_release" => {
                let session = req.get("session").and_then(Value::as_str);
                match self.lock.release(session) {
                    Ok(resp) => json!({
                        "ok": resp.ok,
                        "control_lock": resp.control_lock,
                        "epoch": resp.control_epoch.unwrap_or_else(|| self.lock.current_epoch().unwrap_or(0)),
                    }),
                    Err(e) => json!({
                        "ok": false,
                        "error": e.code(),
                        "epoch": self.lock.current_epoch().unwrap_or(0),
                    }),
                }
            }
            "lock_validate_epoch" => {
                let expected = req.get("epoch").and_then(Value::as_u64).unwrap_or(0);
                let session = req.get("session").and_then(Value::as_str);
                match self.lock.validate_epoch(expected, session) {
                    Ok(lease) => {
                        json!({ "ok": true, "lease": lease, "current_epoch": self.lock.current_epoch().unwrap_or(0) })
                    }
                    Err(e) => {
                        json!({ "ok": false, "error": e.code(), "current_epoch": self.lock.current_epoch().unwrap_or(0) })
                    }
                }
            }
            "lock_status" => {
                let session = req.get("session").and_then(Value::as_str);
                json!({
                    "ok": true,
                    "control_lock": self.lock.status(session).ok().flatten(),
                    "epoch": self.lock.current_epoch().unwrap_or(0),
                })
            }
            "taint_mark" => {
                let action = req.get("action").and_then(Value::as_str).unwrap_or("tap");
                let reason = req
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("adb timeout");
                let st = self.taint.mark_tainted(action, reason, Some(1));
                json!({
                    "ok": true,
                    "state": st,
                    "abort_flag": self.taint.abort_flag().load(Ordering::Acquire),
                })
            }
            "taint_clear_observe" => {
                let obs_id = req.get("obs_id").and_then(Value::as_str).unwrap_or("obs-1");
                if self.has_bug("taint-sticky-abort") {
                    let _ = self.taint.clear_on_observe(obs_id);
                    self.taint.abort_flag().store(true, Ordering::Release);
                } else {
                    let _ = self.taint.clear_on_observe(obs_id);
                }
                json!({
                    "ok": true,
                    "state": self.taint.state(),
                    "abort_flag": self.taint.abort_flag().load(Ordering::Acquire),
                })
            }
            "taint_assert_clean" => match self.taint.assert_clean() {
                Ok(()) => {
                    json!({ "ok": true, "tainted": false, "abort_flag": self.taint.abort_flag().load(Ordering::Acquire) })
                }
                Err(e) => {
                    json!({ "ok": false, "tainted": true, "error": e.code(), "abort_flag": self.taint.abort_flag().load(Ordering::Acquire) })
                }
            },
            "taint_corrupt_disk" => {
                let path = self.runtime_dir.join("taint.json");
                let _ = std::fs::write(&path, b"{broken json");
                let reloaded = TaintTracker::with_path(path);
                let tainted = reloaded.state().tainted;
                let abort_flag = reloaded.abort_flag().load(Ordering::Acquire);
                let assert_clean_err = reloaded.assert_clean().err().map(|e| e.code().to_string());
                self.taint = reloaded;
                json!({
                    "ok": true,
                    "tainted": tainted,
                    "abort_flag": abort_flag,
                    "assert_clean_err": assert_clean_err,
                })
            }
            "quarantine_trip" => {
                let serial = req.get("serial").and_then(Value::as_str).unwrap_or("EMU-1");
                let reason = req.get("reason").and_then(Value::as_str).unwrap_or("drift");
                match self.quarantine.trip(serial, "uhid_mouse", reason, Some(1)) {
                    Ok(rec) => json!({ "ok": true, "record": rec }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "quarantine_check" => {
                let serial = req.get("serial").and_then(Value::as_str).unwrap_or("EMU-1");
                let fresh = HIDInputQuarantine::new(self.runtime_dir.clone());
                match fresh.assert_not_quarantined(serial) {
                    Ok(()) => json!({ "ok": true, "quarantined": false }),
                    Err(e) => json!({ "ok": false, "quarantined": true, "error": e.code() }),
                }
            }
            "quarantine_corrupt" => {
                let serial = req.get("serial").and_then(Value::as_str).unwrap_or("EMU-1");
                let path = self.quarantine.record_path(serial);
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&path, b"{not valid json");
                let fresh = HIDInputQuarantine::new(self.runtime_dir.clone());
                match fresh.assert_not_quarantined(serial) {
                    Ok(()) => json!({ "ok": true, "quarantined": false }),
                    Err(e) => json!({ "ok": false, "quarantined": true, "error": e.code() }),
                }
            }
            "reqid_reserve" => {
                let id = req.get("request_id").and_then(Value::as_str);
                let digest = req
                    .get("args_sha256")
                    .and_then(Value::as_str)
                    .unwrap_or("abc");
                if self.has_bug("reqid-allow-replay") {
                    return json!({ "ok": true, "reserved": true });
                }
                match self.policy.reserve_request_id(id, digest) {
                    Ok(reserved) => json!({ "ok": true, "reserved": reserved }),
                    Err(e) => json!({ "ok": false, "error": e.code(), "message": e.to_string() }),
                }
            }
            "reqid_finalize" => {
                let id = req.get("request_id").and_then(Value::as_str);
                let outcome = match req.get("outcome").and_then(Value::as_str).unwrap_or("done") {
                    "not_sent" => Outcome::NotSent,
                    "unknown" => Outcome::Unknown,
                    _ => Outcome::Done,
                };
                self.policy.finalize_request_id(id, outcome);
                json!({ "ok": true })
            }
            "client_act" => {
                let action = req.get("action").and_then(Value::as_str).unwrap_or("home");
                let req_id = req
                    .get("request_id")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                match self
                    .client
                    .act(&AndroidAction {
                        action: action.to_string(),
                        request_id: req_id,
                        ..Default::default()
                    })
                    .await
                {
                    Ok(v) => v,
                    Err(e) => e.to_json_envelope(),
                }
            }
            "canvas_observe" => {
                let raw_devs: Vec<String> = req
                    .get("devices")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        vec![
                            "pixel=android:emulator-5554".into(),
                            "galaxy=android:R58M12345".into(),
                        ]
                    });
                let devices = match parse_canvas_device_specs(&raw_devs, CanvasPlatform::Android) {
                    Ok(d) => d,
                    Err(e) => return json!({ "ok": false, "error": e.code() }),
                };
                match self
                    .canvas
                    .observe(&CanvasObserveOptions {
                        devices,
                        tile_max_dim: Some(128),
                        include_image: false,
                        include_lucy_vd_events: true,
                        elements_mode: Some("ax".into()),
                        ..Default::default()
                    })
                    .await
                {
                    Ok(obs) => serde_json::to_value(obs).unwrap_or_else(|_| json!({ "ok": false })),
                    Err(e) => e.to_json_envelope(),
                }
            }
            "canvas_act" => {
                let raw_devs: Vec<String> = req
                    .get("devices")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        vec![
                            "pixel=android:emulator-5554".into(),
                            "galaxy=android:R58M12345".into(),
                        ]
                    });
                let devices = match parse_canvas_device_specs(&raw_devs, CanvasPlatform::Android) {
                    Ok(d) => d,
                    Err(e) => return json!({ "ok": false, "error": e.code() }),
                };
                let actions: Vec<CanvasActionItem> = req
                    .get("actions")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                match self
                    .canvas
                    .act(&CanvasActRequest {
                        devices,
                        actions,
                        ..Default::default()
                    })
                    .await
                {
                    Ok(rep) => serde_json::to_value(rep).unwrap_or_else(|_| json!({ "ok": false })),
                    Err(e) => e.to_json_envelope(),
                }
            }
            "canvas_parse_ref" => {
                let raw = req.get("raw").and_then(Value::as_str).unwrap_or("");
                match CanvasRef::parse(raw) {
                    Ok(parsed) => json!({
                        "ok": true,
                        "element_index": parsed.element_index,
                        "device_ref": parsed.device_ref(),
                        "target": parsed.target,
                    }),
                    Err(e) => json!({ "ok": false, "error": e.code() }),
                }
            }
            "canvas_project_bounds" => {
                let tile_sizes: Vec<(u32, u32)> = req
                    .get("tile_sizes")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| {
                                let pair = p.as_array()?;
                                Some((
                                    pair.first()?.as_u64()? as u32,
                                    pair.get(1)?.as_u64()? as u32,
                                ))
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![(1080, 2400)]);
                let mode = req
                    .get("mode")
                    .and_then(Value::as_str)
                    .and_then(CanvasLayoutMode::parse)
                    .unwrap_or(CanvasLayoutMode::Auto);
                let max_dim = req.get("max_dim").and_then(Value::as_u64).unwrap_or(720) as u32;
                let (layout, rects) =
                    compute_canvas_layout(&tile_sizes, mode, None, max_dim, 16, 36);
                let b = CanvasRect {
                    x: req.get("x").and_then(Value::as_i64).unwrap_or(0) as i32,
                    y: req.get("y").and_then(Value::as_i64).unwrap_or(0) as i32,
                    width: req.get("w").and_then(Value::as_i64).unwrap_or(10) as i32,
                    height: req.get("h").and_then(Value::as_i64).unwrap_or(10) as i32,
                };
                let (dw, dh) = tile_sizes.first().copied().unwrap_or((1080, 2400));
                let projected = rects
                    .first()
                    .map(|r| project_bounds_to_canvas(b, dw, dh, r));
                json!({
                    "ok": true,
                    "layout": layout,
                    "rects": rects,
                    "projected": projected,
                })
            }
            "snapshot" => json!({
                "ok": true,
                "epoch": self.lock.current_epoch().unwrap_or(0),
                "lock": self.lock.status(None).ok().flatten(),
                "tainted": self.taint.state().tainted,
                "abort_flag": self.taint.abort_flag().load(Ordering::Acquire),
            }),
            other => json!({ "ok": false, "error": "UNKNOWN_OP", "op": other }),
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut state = HarnessState::new(None);
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => state.handle(req).await,
            Err(e) => json!({ "ok": false, "error": "BAD_JSON", "message": e.to_string() }),
        };
        let encoded = serde_json::to_string(&resp).unwrap_or_else(|_| r#"{"ok":false}"#.into());
        if writeln!(stdout, "{encoded}").is_err() || stdout.flush().is_err() {
            break;
        }
    }
}
