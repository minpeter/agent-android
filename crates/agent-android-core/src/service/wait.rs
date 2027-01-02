//! Composable waits, readiness / auth waits and task evaluation.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use agent_android_protocol::LogcatFilter;
use agent_android_vision::UiElement;
use serde_json::{Value, json};

use super::*;
use crate::control_lock::WaitLockOptions;
use crate::error::{CoreError, CoreResult, Outcome};
use crate::eval::{
    EvalSnapshot, EvalTruth, RequiredEvalProbes, TaskEvalSpec, collect_required_probes,
    content_query_key, evaluate_postcondition_3val, evaluate_task, validate_postcondition_safety,
};
use crate::runtime_paths::ensure_private_dir;
use crate::selector::SelectorQuery;
use crate::sqlite_reader::query_sqlite_file;

fn validate_postcondition_selectors(cond: &Postcondition) -> CoreResult<()> {
    match cond {
        Postcondition::All { conditions } | Postcondition::Any { conditions } => {
            for c in conditions {
                validate_postcondition_selectors(c)?;
            }
            Ok(())
        }
        Postcondition::Not { condition } => validate_postcondition_selectors(condition),
        Postcondition::Selector { selector } => {
            SelectorQuery::parse_value(selector)?;
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Compute fraction (`0.0..=1.0`) of pixels differing by more than `pixel_delta` in any RGB
/// channel between two frames, ignoring the top `ignore_top_ratio` rows (status bar clock/battery).
pub(crate) fn compute_visual_pixel_diff_ratio(
    baseline: &image::RgbImage,
    current: &image::RgbImage,
    ignore_top_ratio: f64,
    pixel_delta: u8,
) -> f64 {
    let bw = baseline.width();
    let bh = baseline.height();
    if bw == 0 || bh == 0 {
        return 0.0;
    }
    let resized_storage;
    let cur = if current.width() == bw && current.height() == bh {
        current
    } else {
        resized_storage =
            image::imageops::resize(current, bw, bh, image::imageops::FilterType::Triangle);
        &resized_storage
    };
    let start_y = ((bh as f64) * ignore_top_ratio.clamp(0.0, 0.5)).round() as u32;
    let start_y = start_y.min(bh.saturating_sub(1));
    let mut changed = 0u64;
    let mut total = 0u64;
    for y in start_y..bh {
        for x in 0..bw {
            let p1 = baseline.get_pixel(x, y).0;
            let p2 = cur.get_pixel(x, y).0;
            if p1[0].abs_diff(p2[0]) > pixel_delta
                || p1[1].abs_diff(p2[1]) > pixel_delta
                || p1[2].abs_diff(p2[2]) > pixel_delta
            {
                changed += 1;
            }
            total += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        changed as f64 / total as f64
    }
}

fn decode_downsampled_rgb(bytes: &[u8], max_width: u32) -> Option<image::RgbImage> {
    let dyn_img = image::load_from_memory(bytes).ok()?;
    let rgb = if dyn_img.width() > max_width && max_width > 0 {
        let new_h = ((dyn_img.height() as f64) * (max_width as f64 / dyn_img.width() as f64))
            .round()
            .max(1.0) as u32;
        dyn_img
            .resize_exact(max_width, new_h, image::imageops::FilterType::Triangle)
            .to_rgb8()
    } else {
        dyn_img.to_rgb8()
    };
    Some(rgb)
}

impl AndroidClient {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn build_eval_snapshot(
        &self,
        serial: Option<String>,
        display_id: Option<u32>,
        since_id: Option<&str>,
        baseline_sha: Option<&str>,
        baseline_obs_id: Option<&str>,
        baseline_logcat_seq: u64,
        probes: &RequiredEvalProbes,
    ) -> CoreResult<EvalSnapshot> {
        let (snap, _errors) = self
            .build_eval_snapshot_with_errors(
                serial,
                display_id,
                since_id,
                baseline_sha,
                baseline_obs_id,
                baseline_logcat_seq,
                probes,
                None,
            )
            .await?;
        Ok(snap)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn build_eval_snapshot_with_errors(
        &self,
        serial: Option<String>,
        display_id: Option<u32>,
        since_id: Option<&str>,
        baseline_sha: Option<&str>,
        baseline_obs_id: Option<&str>,
        baseline_logcat_seq: u64,
        probes: &RequiredEvalProbes,
        pre_observed: Option<(Value, Vec<AxNode>)>,
    ) -> CoreResult<(EvalSnapshot, Vec<String>)> {
        let serial_ref = serial.as_deref();
        let mut probe_errors: Vec<String> = Vec::new();
        let (obs, ax_nodes, fg_res) = if let Some((obs, ax_nodes)) = pre_observed {
            let fg_res = self
                .backend
                .get_foreground_state(self.eff_serial(serial_ref))
                .await;
            (obs, ax_nodes, fg_res)
        } else {
            let eval_obs_opts = ObserveOptions {
                serial: serial.clone(),
                elements_mode: Some("auto".into()),
                display_id,
                ..Default::default()
            };
            let (obs_res, fg_res) = tokio::join!(
                self.observe(&eval_obs_opts),
                self.backend
                    .get_foreground_state(self.eff_serial(serial_ref)),
            );
            let (obs, _) = obs_res?;
            let ax_nodes = self
                .last_obs
                .lock()
                .unwrap()
                .as_ref()
                .map(|o| o.ax_nodes.clone())
                .unwrap_or_default();
            (obs, ax_nodes, fg_res)
        };
        let elems: Vec<UiElement> =
            serde_json::from_value(obs["elements"].clone()).unwrap_or_default();
        let toasts: Vec<String> = serde_json::from_value(obs["toasts"].clone()).unwrap_or_default();
        let cur_sha = obs["sha256"].as_str();
        let cur_obs_id = obs["observation_id"].as_str();
        let screen_changed = match since_id {
            Some(since) => {
                cur_obs_id != Some(since)
                    && (cur_sha != baseline_sha || baseline_obs_id != Some(since))
            }
            None => baseline_sha.is_some() && cur_sha != baseline_sha,
        };
        let mut fg_pkgs = obs["foreground_package"]
            .as_str()
            .map(|s| vec![s.to_string()])
            .unwrap_or_default();
        let mut foreground_activities: Vec<String> = Vec::new();
        let mut foreground_state_failed = false;
        match fg_res {
            Ok(fg) => {
                for p in fg.visible_packages {
                    if !fg_pkgs.iter().any(|e| e.eq_ignore_ascii_case(&p)) {
                        fg_pkgs.push(p);
                    }
                }
                if let Some(act) = fg.primary_activity {
                    foreground_activities.push(act);
                }
                if let Some(win) = fg.focused_window {
                    if !foreground_activities.contains(&win) {
                        foreground_activities.push(win);
                    }
                }
            }
            Err(e) => {
                foreground_state_failed = true;
                probe_errors.push(format!("foreground_state: {e}"));
            }
        }
        let mut settings = BTreeMap::new();
        let mut failed_settings = std::collections::BTreeSet::new();
        for (ns, key) in &probes.settings {
            match self
                .backend
                .get_setting(ns, key, self.eff_serial(serial_ref))
                .await
            {
                Ok(Some(val)) => {
                    settings.insert((ns.to_ascii_lowercase(), key.clone()), val);
                }
                Ok(None) => {}
                Err(e) => {
                    failed_settings.insert((ns.to_ascii_lowercase(), key.clone()));
                    probe_errors.push(format!("setting({ns}/{key}): {e}"));
                }
            }
        }
        let mut content_queries = BTreeMap::new();
        let mut failed_content_queries = std::collections::BTreeSet::new();
        for (uri, proj, where_c) in &probes.content_queries {
            let key = content_query_key(uri, proj, where_c.as_deref());
            match self
                .backend
                .query_content_provider(uri, proj, where_c.as_deref(), self.eff_serial(serial_ref))
                .await
            {
                Ok(rows) => {
                    content_queries.insert(key, rows);
                }
                Err(e) => {
                    failed_content_queries.insert(key);
                    probe_errors.push(format!("content_query({uri}): {e}"));
                }
            }
        }
        let mut device_files = BTreeMap::new();
        let mut failed_device_files = std::collections::BTreeSet::new();
        for (path, need_body) in &probes.device_files {
            match self
                .backend
                .inspect_device_file(path, *need_body, self.eff_serial(serial_ref))
                .await
            {
                Ok(probe) => {
                    device_files.insert(path.trim().to_string(), probe);
                }
                Err(e) => {
                    failed_device_files.insert(path.trim().to_string());
                    probe_errors.push(format!("device_file({path}): {e}"));
                }
            }
        }
        let mut sqlite_results = BTreeMap::new();
        let mut failed_sqlite_queries = std::collections::BTreeSet::new();
        if !probes.sqlite_queries.is_empty() {
            let rt_dir = ensure_private_dir(&self.runtime_dir)?;
            for (db_path, sql) in &probes.sqlite_queries {
                let tmp_db = tempfile::Builder::new()
                    .prefix("eval_sqlite_")
                    .suffix(".db")
                    .tempfile_in(&rt_dir)?;
                match self
                    .backend
                    .pull_file(db_path, tmp_db.path(), self.eff_serial(serial_ref), true)
                    .await
                {
                    Ok(_) => {
                        let wal_local =
                            std::path::PathBuf::from(format!("{}-wal", tmp_db.path().display()));
                        let shm_local =
                            std::path::PathBuf::from(format!("{}-shm", tmp_db.path().display()));
                        let _ = self
                            .backend
                            .pull_file(
                                &format!("{db_path}-wal"),
                                &wal_local,
                                self.eff_serial(serial_ref),
                                true,
                            )
                            .await;
                        let _ = self
                            .backend
                            .pull_file(
                                &format!("{db_path}-shm"),
                                &shm_local,
                                self.eff_serial(serial_ref),
                                true,
                            )
                            .await;
                        match query_sqlite_file(tmp_db.path(), sql) {
                            Ok(res) => {
                                sqlite_results
                                    .insert((db_path.trim().to_string(), sql.clone()), res);
                            }
                            Err(e) => {
                                failed_sqlite_queries
                                    .insert((db_path.trim().to_string(), sql.clone()));
                                probe_errors.push(format!("sqlite_query({db_path}): {e}"));
                            }
                        }
                        let _ = std::fs::remove_file(&wal_local);
                        let _ = std::fs::remove_file(&shm_local);
                    }
                    Err(e) => {
                        failed_sqlite_queries.insert((db_path.trim().to_string(), sql.clone()));
                        probe_errors.push(format!("sqlite_pull({db_path}): {e}"));
                    }
                }
            }
        }
        let mut installed_packages = std::collections::BTreeSet::new();
        let mut has_installed_packages = false;
        let mut installed_packages_failed = false;
        if probes.need_installed_apps {
            match self
                .backend
                .list_apps(self.eff_serial(serial_ref), None, true)
                .await
            {
                Ok(apps) => {
                    for a in apps {
                        installed_packages.insert(a.package.to_ascii_lowercase());
                    }
                    has_installed_packages = true;
                }
                Err(e) => {
                    installed_packages_failed = true;
                    probe_errors.push(format!("list_apps: {e}"));
                }
            }
        }
        let mut notifications_failed = false;
        let notifications = if probes.need_notifications {
            match self
                .backend
                .query_notifications(self.eff_serial(serial_ref))
                .await
            {
                Ok(notifs) => notifs,
                Err(e) => {
                    notifications_failed = true;
                    probe_errors.push(format!("notifications: {e}"));
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        // P0-CO-09: Pass `tail: true` + `baseline_logcat_seq` cursor so recent logcat lines are never blinded!
        let logcat_lines = self
            .logcat
            .read(&LogcatFilter {
                after: baseline_logcat_seq,
                limit: 80,
                tail: true,
                ..Default::default()
            })
            .ok()
            .and_then(|v| {
                v.get("entries").and_then(Value::as_array).map(|arr| {
                    arr.iter()
                        .map(|e| {
                            let tag = e.get("tag").and_then(Value::as_str).unwrap_or("");
                            let msg = e.get("message").and_then(Value::as_str).unwrap_or("");
                            format!("{tag}: {msg}")
                        })
                        .collect()
                })
            })
            .unwrap_or_default();
        let mut visible_texts: Vec<String> = elems.into_iter().map(|e| e.label).collect();
        visible_texts.extend(toasts);
        Ok((
            EvalSnapshot {
                visible_texts,
                ax_nodes,
                foreground_packages: fg_pkgs,
                foreground_activities,
                settings,
                logcat_lines,
                screen_changed,
                policy_refusals: self.policy.policy_refusal_count(),
                content_queries,
                device_files,
                sqlite_results,
                installed_packages,
                has_installed_packages,
                notifications,
                failed_settings,
                failed_content_queries,
                failed_device_files,
                failed_sqlite_queries,
                installed_packages_failed,
                notifications_failed,
                foreground_state_failed,
            },
            probe_errors,
        ))
    }

    /// Evaluate a deterministic [`TaskEvalSpec`] against live device state (fractional score in `[0.0, 1.0]`).
    pub async fn eval_task(&self, spec: &TaskEvalSpec, serial: Option<&str>) -> CoreResult<Value> {
        let mut probes = RequiredEvalProbes::default();
        for a in &spec.assertions {
            validate_postcondition_safety(&a.condition)?;
            validate_postcondition_selectors(&a.condition)?;
            collect_required_probes(&a.condition, &mut probes);
        }
        let (baseline_sha, baseline_obs_id) = {
            let guard = self.last_obs.lock().unwrap();
            (
                guard.as_ref().map(|o| o.sha256.clone()),
                guard.as_ref().map(|o| o.observation_id.clone()),
            )
        };
        let eff_ser = self.eff_serial(serial).map(ToString::to_string);
        let (snap, probe_errors) = self
            .build_eval_snapshot_with_errors(
                eff_ser,
                spec.display_id,
                None,
                baseline_sha.as_deref(),
                baseline_obs_id.as_deref(),
                0,
                &probes,
                None,
            )
            .await?;
        let report = evaluate_task(&spec.task_id, &spec.assertions, &snap);
        let mut out = serde_json::to_value(&report)?;
        if let Some(obj) = out.as_object_mut() {
            let has_unknown = report.unknown > 0;
            obj.insert("ok".into(), Value::Bool(!has_unknown));
            obj.insert(
                "outcome".into(),
                Value::String(
                    if has_unknown {
                        Outcome::Unknown.as_str()
                    } else {
                        Outcome::Done.as_str()
                    }
                    .into(),
                ),
            );
            if !probe_errors.is_empty() {
                obj.insert("probe_errors".into(), json!(probe_errors));
            }
        }
        Ok(out)
    }

    /// Poll until text appears/disappears, selector matches, screen changes, or a composable
    /// `AND`/`OR`/`NOT` multi-signal `Postcondition` holds (`WAIT_TIMEOUT` -> exit 4).
    pub async fn wait(&self, opts: &WaitOptions) -> CoreResult<Value> {
        let timeout = Duration::from_secs_f64(opts.timeout.unwrap_or(15.0).clamp(0.1, 300.0));
        let interval = Duration::from_secs_f64(opts.interval.unwrap_or(0.4).clamp(0.05, 10.0));
        let start = Instant::now();

        // Fail fast on invalid selectors BEFORE entering the polling loop.
        let parsed_selector = match opts.selector.as_ref() {
            Some(sel) => Some(SelectorQuery::parse_value(sel)?),
            None => None,
        };
        let mut probes = RequiredEvalProbes::default();
        if let Some(ref cond) = opts.condition {
            validate_postcondition_safety(cond)?;
            validate_postcondition_selectors(cond)?;
            collect_required_probes(cond, &mut probes);
        }

        let (mut baseline_sha, mut baseline_obs_id) = {
            let guard = self.last_obs.lock().unwrap();
            (
                guard.as_ref().map(|o| o.sha256.clone()),
                guard.as_ref().map(|o| o.observation_id.clone()),
            )
        };
        let baseline_logcat_seq = self
            .logcat
            .status()
            .get("latest_seq")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let since_id = opts.since_observation_id.as_deref();
        let need_elements = opts.condition.is_some()
            || opts.text.is_some()
            || opts.gone_text.is_some()
            || parsed_selector.is_some();

        let mut polls = 0u32;
        let mut last_ax_nodes: Vec<AxNode> = Vec::new();
        let mut last_visible_labels: Vec<String> = Vec::new();
        let mut last_probe_errors: Vec<String> = Vec::new();
        let mut last_condition_truth: Option<EvalTruth> = None;
        loop {
            polls += 1;
            let mut matched = true;

            // Single shared `observe()` per poll across condition + text/selector + screen_changed.
            // Suppress unchanged poll screenshots in trajectory capture so long `wait()` loops
            // keep first/changed frames without flooding disk.
            let mut poll_ctx = crate::trajectory::current_call_context();
            if polls > 1 {
                poll_ctx.suppress_unchanged_screenshots = true;
            }
            let (obs, _) = crate::trajectory::TRAJECTORY_CALL_CONTEXT
                .scope(
                    poll_ctx,
                    self.observe(&ObserveOptions {
                        serial: opts.serial.clone(),
                        elements_mode: Some(if need_elements { "auto" } else { "none" }.into()),
                        display_id: opts.display_id,
                        ..Default::default()
                    }),
                )
                .await?;
            let cur_sha = obs["sha256"].as_str().map(ToString::to_string);
            let cur_obs_id = obs["observation_id"].as_str().map(ToString::to_string);
            let ax_nodes = self
                .last_obs
                .lock()
                .unwrap()
                .as_ref()
                .map(|o| o.ax_nodes.clone())
                .unwrap_or_default();

            // Seed baseline SHA from poll 1 when no prior observation existed so
            // `screen_changed` / `Postcondition::ScreenChanged` waits for an actual change.
            let mut seeded_now = false;
            if baseline_sha.is_none() && since_id.is_none() {
                baseline_sha = cur_sha.clone();
                baseline_obs_id = cur_obs_id.clone();
                seeded_now = true;
            }

            let elems: Vec<UiElement> = if need_elements {
                serde_json::from_value(obs["elements"].clone()).unwrap_or_default()
            } else {
                Vec::new()
            };
            if need_elements {
                last_ax_nodes = ax_nodes.clone();
                last_visible_labels.clear();
                for e in &elems {
                    let lbl = e.label.trim();
                    if !lbl.is_empty() && !last_visible_labels.iter().any(|s| s == lbl) {
                        last_visible_labels.push(lbl.to_string());
                        if last_visible_labels.len() >= 15 {
                            break;
                        }
                    }
                }
            }

            if let Some(ref cond) = opts.condition {
                let (mut snap, probe_errors) = self
                    .build_eval_snapshot_with_errors(
                        opts.serial.clone(),
                        opts.display_id,
                        since_id,
                        baseline_sha.as_deref(),
                        baseline_obs_id.as_deref(),
                        baseline_logcat_seq,
                        &probes,
                        Some((obs.clone(), ax_nodes.clone())),
                    )
                    .await?;
                if seeded_now {
                    snap.screen_changed = false;
                }
                last_probe_errors = probe_errors;
                let truth = evaluate_postcondition_3val(cond, &snap);
                last_condition_truth = Some(truth);
                if !truth.is_true() {
                    matched = false;
                }
            }

            if matched
                && (opts.text.is_some() || opts.gone_text.is_some() || parsed_selector.is_some())
            {
                let joined: String = elems
                    .iter()
                    .map(|e| e.label.as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
                    .to_ascii_lowercase();

                if let Some(ref want) = opts.text {
                    if !joined.contains(&want.to_ascii_lowercase()) {
                        matched = false;
                    }
                }
                if let Some(ref gone) = opts.gone_text {
                    if joined.contains(&gone.to_ascii_lowercase()) {
                        matched = false;
                    }
                }
                if matched {
                    if let Some(ref query) = parsed_selector {
                        if query.find_matches(&ax_nodes).is_empty() {
                            matched = false;
                        }
                    }
                }
            }

            if matched && opts.screen_changed.unwrap_or(false) {
                let unchanged = if seeded_now {
                    true
                } else {
                    match since_id {
                        Some(since) => {
                            cur_obs_id.as_deref() == Some(since)
                                || (baseline_sha.is_some() && cur_sha == baseline_sha)
                        }
                        None => baseline_sha.is_none() || cur_sha == baseline_sha,
                    }
                };
                if unchanged {
                    matched = false;
                }
            }

            if matched {
                return Ok(json!({
                    "ok": true,
                    "outcome": Outcome::Done.as_str(),
                    "matched": true,
                    "polls": polls,
                    "elapsed_s": (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
                }));
            }
            if start.elapsed() >= timeout {
                let mut details = serde_json::Map::new();
                details.insert("polls".into(), json!(polls));
                if !last_visible_labels.is_empty() {
                    details.insert("visible_labels".into(), json!(last_visible_labels));
                }
                if let Some(ref query) = parsed_selector {
                    details.insert("selector_explain".into(), query.explain(&last_ax_nodes));
                }
                if !last_probe_errors.is_empty() {
                    details.insert("probe_errors".into(), json!(last_probe_errors));
                }
                if let Some(truth) = last_condition_truth {
                    details.insert("condition_truth".into(), json!(truth));
                }
                return Err(CoreError::with_details(
                    "WAIT_TIMEOUT",
                    format!(
                        "Timed out after {:.1}s waiting for condition.",
                        timeout.as_secs_f64()
                    ),
                    None,
                    Value::Object(details),
                ));
            }
            tokio::time::sleep(interval).await;
        }
    }

    /// Hand off Keyguard/BiometricPrompt/`FLAG_SECURE` or in-app auth screen to human owner and
    /// wait for completion. Releases UHID/OTG keyboards & active inputs before human handoff,
    /// supports visual pixel-diff + settle fallback, and returns post-auth inline `observation`
    /// plus a fresh `resume_token`.
    pub async fn wait_auth(&self, opts: &WaitAuthOptions) -> CoreResult<Value> {
        self.wait_auth_with_visual(opts, &WaitAuthVisualOptions::default())
            .await
    }

    /// Extended `wait_auth` with explicit visual pixel-diff + settle and post-auth inline
    /// observation options (parity with `agent-iphone` `wait_auth`).
    pub async fn wait_auth_with_visual(
        &self,
        opts: &WaitAuthOptions,
        visual: &WaitAuthVisualOptions,
    ) -> CoreResult<Value> {
        // Fail fast on invalid `expect_selector` BEFORE entering the polling loop.
        let parsed_expect_selector = match opts.expect_selector.as_ref() {
            Some(sel) => Some(SelectorQuery::parse_value(sel)?),
            None => None,
        };
        let timeout = Duration::from_secs_f64(opts.timeout.unwrap_or(120.0).clamp(0.5, 600.0));
        let interval = Duration::from_secs_f64(opts.interval.unwrap_or(0.6).clamp(0.1, 10.0));
        let settle = Duration::from_secs_f64(opts.settle.unwrap_or(1.0).clamp(0.1, 10.0));
        let threshold = visual.threshold.unwrap_or(0.02).clamp(0.001, 1.0);
        let settle_threshold = visual.settle_threshold.unwrap_or(0.005).clamp(0.0, 1.0);
        let ignore_top_ratio = visual.ignore_top_ratio.unwrap_or(0.06).clamp(0.0, 0.5);
        let pixel_delta = visual.pixel_delta.unwrap_or(18);
        let serial_arg = self.eff_serial(opts.serial.as_deref());

        // Release active UHID/OTG keyboards & injected touches BEFORE handing off to the human so
        // Android shows the soft IME and accepts physical input cleanly.
        let inputs_released = self.backend.release_all_inputs(serial_arg).await.is_ok();
        let aoa_sessions_released = self.release_aoa_sessions_for_serial(serial_arg).await;

        let start = Instant::now();
        let mut clear_since: Option<Instant> = None;
        let mut saw_blocked = false;

        let use_visual_fallback = visual.visual_fallback || visual.threshold.is_some();
        let mut visual_baseline: Option<image::RgbImage> = None;
        let mut visual_prev: Option<image::RgbImage> = None;
        let mut saw_visual_change = false;
        let mut visual_settle_since: Option<Instant> = None;

        if use_visual_fallback
            && !opts.until_unlocked
            && opts.expect_text.is_none()
            && parsed_expect_selector.is_none()
            && let Ok(st0) = self.backend.get_status(serial_arg).await
            && !st0.locked
            && !st0.biometric_prompt
            && !st0.flag_secure
            && let Ok(cap) = self
                .backend
                .capture_screen(serial_arg, false, None, Some(Duration::from_secs(5)))
                .await
            && let Some(rgb) = decode_downsampled_rgb(&cap.png_bytes, 360)
        {
            visual_prev = Some(rgb.clone());
            visual_baseline = Some(rgb);
        }

        let (reason, foreground_package) = loop {
            let st = self.backend.get_status(serial_arg).await?;
            let mut blocked = if opts.until_unlocked {
                st.locked || st.biometric_prompt
            } else {
                st.locked || st.biometric_prompt || st.flag_secure
            };
            if blocked {
                saw_blocked = true;
            }

            // Visual pixel-diff + settle fallback for unlocked, non-FLAG_SECURE in-app auth flows
            // (e.g. OAuth webview, in-app 2FA/passkey dialog) when no explicit text/selector was given.
            if !blocked
                && !saw_blocked
                && let Some(ref baseline) = visual_baseline
            {
                if let Ok(cap) = self
                    .backend
                    .capture_screen(serial_arg, false, None, Some(Duration::from_secs(5)))
                    .await
                    && let Some(cur) = decode_downsampled_rgb(&cap.png_bytes, 360)
                {
                    let diff_from_base = compute_visual_pixel_diff_ratio(
                        baseline,
                        &cur,
                        ignore_top_ratio,
                        pixel_delta,
                    );
                    if diff_from_base >= threshold {
                        saw_visual_change = true;
                    }
                    if saw_visual_change {
                        let frame_diff = visual_prev
                            .as_ref()
                            .map(|prev| {
                                compute_visual_pixel_diff_ratio(
                                    prev,
                                    &cur,
                                    ignore_top_ratio,
                                    pixel_delta,
                                )
                            })
                            .unwrap_or(1.0);
                        visual_prev = Some(cur);
                        if frame_diff <= settle_threshold {
                            let ss = visual_settle_since.get_or_insert_with(Instant::now);
                            if ss.elapsed() >= settle {
                                break ("visual_change_settled", st.foreground_package);
                            }
                        } else {
                            visual_settle_since = None;
                        }
                    } else {
                        visual_prev = Some(cur);
                    }
                }
                if start.elapsed() >= timeout {
                    return Err(CoreError::coded(
                        "WAIT_TIMEOUT",
                        format!(
                            "Timed out after {:.1}s waiting for visual authentication completion.",
                            timeout.as_secs_f64()
                        ),
                    ));
                }
                tokio::time::sleep(interval).await;
                continue;
            }

            // P1-CO-15: optional post-unlock `expect_text` / `expect_selector` for in-app 2FA/PIN flows
            if !blocked && (opts.expect_text.is_some() || parsed_expect_selector.is_some()) {
                if let Ok((ax, _)) = self
                    .backend
                    .dump_ax_tree(serial_arg, false, false, None, Some(Duration::from_secs(6)))
                    .await
                {
                    if let Some(ref want_text) = opts.expect_text {
                        let needle = want_text.trim().to_ascii_lowercase();
                        let found_text = !needle.is_empty()
                            && ax.nodes.iter().any(|n| {
                                n.label.to_ascii_lowercase().contains(&needle)
                                    || n.text.to_ascii_lowercase().contains(&needle)
                            });
                        if !found_text {
                            blocked = true;
                        }
                    }
                    if !blocked {
                        if let Some(ref query) = parsed_expect_selector {
                            if query.find_matches(&ax.nodes).is_empty() {
                                blocked = true;
                            }
                        }
                    }
                } else {
                    blocked = true;
                }
            }
            if !blocked {
                let cs = clear_since.get_or_insert_with(Instant::now);
                if cs.elapsed() >= settle {
                    let done_reason =
                        if opts.expect_text.is_some() || parsed_expect_selector.is_some() {
                            "expect_matched"
                        } else if saw_blocked {
                            if opts.until_unlocked {
                                "unlocked"
                            } else {
                                "auth_completed"
                            }
                        } else {
                            "already_clear"
                        };
                    break (done_reason, st.foreground_package);
                }
            } else {
                clear_since = None;
            }
            if start.elapsed() >= timeout {
                return Err(CoreError::coded(
                    "WAIT_TIMEOUT",
                    format!(
                        "Timed out after {:.1}s waiting for human authentication.",
                        timeout.as_secs_f64()
                    ),
                ));
            }
            tokio::time::sleep(interval).await;
        };

        // Best-effort inline post-auth observation so the calling agent can immediately resume
        // without paying an extra round-trip (while still respecting FLAG_SECURE).
        let post_obs = self
            .observe(&ObserveOptions {
                serial: opts.serial.clone(),
                elements_mode: Some("auto".into()),
                include_image: visual.include_image,
                max_dim: visual.max_dim,
                output_path: visual.output_path.clone(),
                restrict_output_to_runtime: visual.restrict_output_to_runtime,
                ..Default::default()
            })
            .await
            .ok()
            .map(|(obs, _)| obs);

        let resume_token = format!("res_{}", uuid::Uuid::new_v4().simple());
        let mut out = json!({
            "ok": true,
            "outcome": Outcome::Done.as_str(),
            "authenticated": true,
            "completed": true,
            "reason": reason,
            "inputs_released": inputs_released,
            "aoa_sessions_released": aoa_sessions_released,
            "elapsed_s": (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
            "foreground_package": foreground_package,
            "resume_token": resume_token,
            "observation": post_obs,
        });
        self.scrub_ephemeral_value(&mut out);
        Ok(out)
    }

    /// Zero-screenshot readiness wait: waits until control_lock is free, device unlocked,
    /// not paused, and foreground app is neither sensitive nor in `gone_packages`.
    pub async fn wait_ready(&self, opts: &WaitReadyOptions) -> CoreResult<Value> {
        self.wait_ready_with_process(opts, None).await
    }

    pub async fn wait_ready_with_process(
        &self,
        opts: &WaitReadyOptions,
        owner_process: Option<ProcessIdentity>,
    ) -> CoreResult<Value> {
        if let Some(ep) = opts.control_epoch {
            let st = self
                .control_lock_op(
                    "status",
                    opts.session_key.as_deref(),
                    None,
                    None,
                    None,
                    false,
                )
                .await?;
            let active_epoch = st
                .control_lock
                .as_ref()
                .filter(|l| l.mine)
                .map(|l| l.epoch)
                .unwrap_or_else(|| st.control_epoch.unwrap_or(0));
            if st.control_lock.as_ref().is_none_or(|l| !l.mine) || active_epoch != ep {
                return Err(CoreError::policy(
                    "EPOCH_MISMATCH",
                    format!(
                        "Stale control_epoch {ep} does not match current control_lock epoch {active_epoch}."
                    ),
                ));
            }
        }
        if opts.auto_acquire {
            self.estop.check_fast()?;
            self.enforce_control_enabled_and_not_paused("wait_ready:auto_acquire")?;
            crate::control_lock::ControlLock::validate_acquire_params(
                opts.session_key.as_deref(),
                opts.owner.as_deref(),
                opts.reason.as_deref(),
                opts.ttl,
            )?;
        }
        let timeout_s = opts.timeout.unwrap_or(300.0).clamp(0.1, 3600.0);
        let interval = Duration::from_secs_f64(opts.interval.unwrap_or(0.5).clamp(0.05, 10.0));
        let start = Instant::now();

        let mut gone: Vec<String> = opts.gone_packages.clone();
        if let Some(ref g) = opts.gone_package {
            if !g.trim().is_empty() {
                gone.push(g.trim().to_string());
            }
        }

        loop {
            let elapsed = start.elapsed().as_secs_f64();
            let remaining = timeout_s - elapsed;

            // 1. Event-driven control_lock wait (zero screenshots!)
            if opts.wait_lock {
                let lock_st = self.control_lock.status(opts.session_key.as_deref())?;
                if lock_st.as_ref().is_some_and(|l| !l.mine) {
                    let lr = self
                        .control_lock
                        .wait(&WaitLockOptions {
                            session_key: opts.session_key.clone(),
                            owner: opts.owner.clone(),
                            reason: opts.reason.clone(),
                            ttl: opts.ttl,
                            auto_acquire: false,
                            timeout: Some(remaining.max(0.1)),
                            interval: Some(interval.as_secs_f64()),
                        })
                        .await?;
                    if lr.timed_out {
                        return Err(CoreError::coded(
                            "WAIT_TIMEOUT",
                            lr.message.unwrap_or_default(),
                        ));
                    }
                }
            }

            let mut waiting_for: Vec<String> = Vec::new();
            if opts.wait_unpaused && self.policy.is_paused() {
                waiting_for.push("paused".into());
            }

            // Read-only dumpsys status + binder readiness (ZERO screenshots taken!)
            let serial_arg = self.eff_serial(opts.serial.as_deref());
            let (st_res, binder_res) = tokio::join!(
                self.backend.get_status(serial_arg),
                self.backend.check_binder_ready(serial_arg),
            );
            let st = st_res?;
            if !binder_res.unwrap_or(true) {
                waiting_for.push("binder_boot".into());
            }
            if opts.wait_unlocked && (st.locked || st.biometric_prompt) {
                waiting_for.push("locked".into());
            }
            if opts.avoid_sensitive_apps
                && st
                    .visible_packages
                    .iter()
                    .any(|p| self.policy.is_sensitive_package(p))
            {
                waiting_for.push("sensitive_app".into());
            }
            if !gone.is_empty()
                && st
                    .visible_packages
                    .iter()
                    .any(|p| gone.iter().any(|g| p.eq_ignore_ascii_case(g)))
            {
                waiting_for.push("gone_package".into());
            }

            if waiting_for.is_empty() {
                let mut acquired_lock = None;
                if opts.auto_acquire {
                    let resp = self
                        .control_lock_op_with_process(
                            "acquire",
                            opts.session_key.as_deref(),
                            opts.owner.as_deref(),
                            opts.reason.as_deref(),
                            opts.ttl,
                            false,
                            owner_process,
                        )
                        .await?;
                    acquired_lock = resp.control_lock;
                }
                return Ok(json!({
                    "ok": true,
                    "outcome": Outcome::Done.as_str(),
                    "ready": true,
                    "waited_s": (start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
                    "screenshots_taken": 0,
                    "foreground_package": st.foreground_package,
                    "locked": st.locked,
                    "paused": self.policy.is_paused(),
                    "acquired": opts.auto_acquire,
                    "control_lock": acquired_lock,
                }));
            }

            if start.elapsed().as_secs_f64() >= timeout_s {
                return Err(CoreError::with_details(
                    "WAIT_TIMEOUT",
                    format!(
                        "Timed out after {timeout_s:.1}s waiting for Android device readiness ({}).",
                        waiting_for.join(", ")
                    ),
                    None,
                    json!({ "waiting_for": waiting_for, "foreground_package": st.foreground_package }),
                ));
            }
            tokio::time::sleep(interval).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn wait_seeds_baseline_sha_validates_selectors_upfront_and_includes_explain_on_timeout() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));

        // 1. With no prior `last_obs`, `wait(screen_changed=true)` must seed baseline from poll 1
        //    and time out on an unchanged mock screen (NOT return matched=true on poll 1!).
        let err = client
            .wait(&WaitOptions {
                screen_changed: Some(true),
                timeout: Some(0.12),
                interval: Some(0.05),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "WAIT_TIMEOUT");

        // 2. Invalid selector in `wait()` fails immediately with INVALID_SELECTOR (not WAIT_TIMEOUT)
        let started = Instant::now();
        let bad_wait = client
            .wait(&WaitOptions {
                selector: Some(json!("unknown_attr=foo")),
                timeout: Some(10.0),
                interval: Some(0.5),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(bad_wait.code(), "INVALID_SELECTOR");
        assert!(started.elapsed() < Duration::from_secs(1));

        // 3. Invalid expect_selector in `wait_auth()` fails immediately with INVALID_SELECTOR
        let bad_auth = client
            .wait_auth(&WaitAuthOptions {
                expect_selector: Some(json!("label=/[unclosed/")),
                timeout: Some(10.0),
                interval: Some(0.5),
                settle: Some(0.1),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(bad_auth.code(), "INVALID_SELECTOR");

        // 4. `WAIT_TIMEOUT` includes visible_labels and selector_explain details
        let timeout_err = client
            .wait(&WaitOptions {
                selector: Some(json!("label=\"Wi-Fi\" checked=false")),
                timeout: Some(0.12),
                interval: Some(0.05),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(timeout_err.code(), "WAIT_TIMEOUT");
        let env = timeout_err.to_json_envelope();
        let details = &env["details"];
        assert!(!details["visible_labels"].as_array().unwrap().is_empty());
        assert!(details["selector_explain"].is_object());
    }

    #[tokio::test]
    async fn wait_ready_enforces_control_epoch_and_rejects_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));
        let acq = client
            .control_lock_op(
                "acquire",
                Some("sess-ep"),
                Some("qa"),
                Some("wait_ready epoch test"),
                Some(60),
                false,
            )
            .await
            .unwrap();
        let cur_epoch = acq.control_epoch.unwrap();

        // Matching epoch succeeds
        let ok = client
            .wait_ready(&WaitReadyOptions {
                session_key: Some("sess-ep".into()),
                control_epoch: Some(cur_epoch),
                timeout: Some(1.0),
                interval: Some(0.05),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(ok["ready"], true);

        // Stale epoch fails closed with EPOCH_MISMATCH (EXIT_POLICY = 3)
        let err = client
            .wait_ready(&WaitReadyOptions {
                session_key: Some("sess-ep".into()),
                control_epoch: Some(cur_epoch + 99),
                timeout: Some(1.0),
                interval: Some(0.05),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "EPOCH_MISMATCH");
        assert_eq!(err.exit_code(), crate::error::EXIT_POLICY);
    }

    #[tokio::test]
    async fn wait_ready_auto_acquire_requires_non_empty_reason_upfront() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));
        let started = Instant::now();
        let err = client
            .wait_ready(&WaitReadyOptions {
                session_key: Some("sess-wr".into()),
                auto_acquire: true,
                reason: Some("   ".into()),
                timeout: Some(30.0),
                interval: Some(0.5),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(err.code(), "INVALID_PARAMS");
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn wait_auth_releases_inputs_returns_inline_observation_and_supports_visual_diff() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));

        // Standard completion returns inputs_released, resume_token, and inline post-auth observation.
        let res = client
            .wait_auth(&WaitAuthOptions {
                expect_text: Some("Wi-Fi".into()),
                timeout: Some(2.0),
                interval: Some(0.05),
                settle: Some(0.1),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["authenticated"], true);
        assert_eq!(res["completed"], true);
        assert_eq!(res["inputs_released"], true);
        assert_eq!(res["reason"], "expect_matched");
        assert!(
            res["resume_token"]
                .as_str()
                .is_some_and(|t| t.starts_with("res_"))
        );
        assert!(res["observation"].is_object());
        assert!(res["observation"]["observation_id"].is_string());

        // Visual diff ratio helper ignores top status bar band and detects body pixel changes.
        let mut base = image::RgbImage::from_pixel(40, 100, image::Rgb([10, 10, 10]));
        let mut status_only = base.clone();
        for y in 0..5 {
            for x in 0..40 {
                status_only.put_pixel(x, y, image::Rgb([240, 240, 240]));
            }
        }
        assert_eq!(
            compute_visual_pixel_diff_ratio(&base, &status_only, 0.06, 18),
            0.0,
            "status bar noise inside top 6% must be ignored"
        );
        for y in 30..70 {
            for x in 10..30 {
                base.put_pixel(x, y, image::Rgb([220, 40, 40]));
            }
        }
        let ratio = compute_visual_pixel_diff_ratio(&base, &status_only, 0.06, 18);
        assert!(ratio > 0.15, "expected significant body diff, got {ratio}");

        // Visual fallback mode times out on a static mock screen instead of returning immediately.
        let err = client
            .wait_auth_with_visual(
                &WaitAuthOptions {
                    timeout: Some(0.5),
                    interval: Some(0.1),
                    settle: Some(0.1),
                    ..Default::default()
                },
                &WaitAuthVisualOptions {
                    threshold: Some(0.02),
                    visual_fallback: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(err.code(), "WAIT_TIMEOUT");
    }
}
