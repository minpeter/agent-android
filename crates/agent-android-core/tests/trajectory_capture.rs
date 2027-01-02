//! End-to-end integration tests for strictly opt-in, lock-scoped ultimate trajectory collection.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use agent_android_core::{
    AndroidClient, LockPolicy, MCP_META_PARAM_KEY, RpcDispatcher, TrajectoryAnnotationUpdate,
    TrajectoryConfig, annotate_trajectory_session, attach_agent_transcript,
    list_trajectory_sessions, redact_trajectory_step,
};
use serde_json::{Value, json};

#[tokio::test]
async fn default_disabled_client_writes_zero_trajectory_files() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()));

    assert!(!client.trajectory().is_enabled());
    assert!(!client.trajectory_status().enabled);

    let acq = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-session-key-android-1",
                "owner": "test-agent",
                "reason": "disabled smoke test",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    assert_eq!(acq["ok"], json!(true));

    let obs = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-session-key-android-1"
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs["ok"], json!(true));

    let rel = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-session-key-android-1"
            }),
        )
        .await
        .unwrap();
    assert_eq!(rel["ok"], json!(true));

    assert_eq!(fs::read_dir(traj_root.path()).unwrap().count(), 0);
    assert!(!rt_dir.path().join("trajectories").exists());
}

#[tokio::test]
async fn enabled_lock_scoped_ultimate_capture_records_artifacts_meta_and_stitched_transcript() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    assert!(client.trajectory().is_enabled());

    // 1. Pre-lock calls MUST NOT create any trajectory session folder.
    let pre_obs = client
        .dispatch("observe", json!({ "include_image": true }))
        .await
        .unwrap();
    assert_eq!(pre_obs["ok"], json!(true));
    assert!(
        list_trajectory_sessions(traj_root.path())
            .unwrap()
            .is_empty(),
        "no session folder may be created before control_lock acquire"
    );

    // 2. Acquire control_lock -> starts a new per-lock trajectory session.
    let acq = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-session-placeholder-android",
                "owner": "codex-cli",
                "reason": "e2e-trajectory-test",
                "ttl": 120
            }),
        )
        .await
        .unwrap();
    assert_eq!(acq["ok"], json!(true));

    let status = client.trajectory_status();
    assert!(status.enabled);
    assert!(status.active);
    let session_dir = PathBuf::from(
        status
            .active_session_dir
            .as_deref()
            .expect("active_session_dir must be populated"),
    );
    assert!(session_dir.exists());

    // 3. Observe with passive MCP `_meta` (stripped before tool execution, preserved in trajectory).
    let obs = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-session-placeholder-android",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-99",
                    "trace_id": "trace-android-001"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs["ok"], json!(true));

    // 4. Perform mutating actions under lock (including typed text, which must be redacted!).
    let act = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 160,
                "y": 320,
                "session_key": "example-session-placeholder-android"
            }),
        )
        .await
        .unwrap();
    assert_eq!(act["ok"], json!(true));

    // Wait past the default 50ms min_action_interval_ms rate limiter.
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;

    let type_act = client
        .dispatch(
            "act",
            json!({
                "action": "type_text",
                "text": "example-typed-input-value",
                "session_key": "example-session-placeholder-android"
            }),
        )
        .await
        .unwrap();
    assert_eq!(type_act["ok"], json!(true));

    // 4b. Run diagnose under lock -> must stage full redacted bundle, not tiny summary.
    let diag = client
        .dispatch("diagnose", json!({ "device": false }))
        .await
        .unwrap();
    assert_eq!(diag["ok"], json!(true));

    // 5. Release lock -> finalizes session cleanly with status=completed.
    let rel = client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-session-placeholder-android"
            }),
        )
        .await
        .unwrap();
    assert_eq!(rel["ok"], json!(true));
    assert!(!client.trajectory_status().active);

    // 6. Verify manifest.json contents.
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["schema_version"], json!("agent-trajectory/v1"));
    assert_eq!(manifest["tool"], json!("agent-android"));
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(manifest["lock"]["end_reason"], json!("released"));
    assert_eq!(manifest["lock"]["owner"], json!("codex-cli"));
    assert!(manifest["summary"]["step_count"].as_u64().unwrap_or(0) >= 5);
    assert!(
        manifest["summary"]["screenshot_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert!(
        manifest["summary"]["ax_snapshot_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );

    // 7. Verify trajectory.jsonl redaction (session_key AND typed text), passive `_mcp_meta` capture, and artifact links.
    let jsonl_raw = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
    assert!(
        !jsonl_raw.contains("example-session-placeholder-android"),
        "raw session_key must be scrubbed from trajectory.jsonl"
    );
    assert!(
        !jsonl_raw.contains("example-typed-input-value"),
        "typed text must never leak into trajectory.jsonl"
    );
    let steps: Vec<Value> = jsonl_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let observe_step = steps
        .iter()
        .find(|s| s["method"] == "observe")
        .expect("observe step recorded");
    assert_eq!(
        observe_step["mcp_meta"]["trace_id"],
        json!("trace-android-001")
    );
    let artifacts = observe_step["artifacts"]
        .as_array()
        .expect("observe step has artifacts");
    assert!(!artifacts.is_empty());
    for art in artifacts {
        let rel_path = art["path"].as_str().unwrap();
        let full = session_dir.join(rel_path);
        assert!(full.exists(), "artifact must exist on disk: {rel_path}");
        assert!(fs::metadata(&full).unwrap().len() > 0);
    }

    // Verify diagnose artifact holds the full bundle (`doctor`, `capabilities`, `taint`), not tiny summary.
    let diag_step = steps
        .iter()
        .find(|s| s["method"] == "diagnose")
        .expect("diagnose step recorded");
    let diag_art_rel = diag_step["artifacts"][0]["path"].as_str().unwrap();
    let diag_art: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join(diag_art_rel)).unwrap()).unwrap();
    assert!(diag_art.get("doctor").is_some());
    assert!(diag_art.get("capabilities").is_some());
    assert!(diag_art.get("taint").is_some());

    // 8. Verify native agent transcript stitching auto-extracts prompt & final result BEFORE manual annotation.
    let transcript_src = traj_root.path().join("claude_sample.jsonl");
    fs::write(
        &transcript_src,
        concat!(
            r#"{"type":"user","isMeta":true,"message":{"role":"user","content":"<local-command-caveat>ignore</local-command-caveat>"}}"#,
            "\n",
            r#"{"type":"user","message":{"role":"user","content":"Open Settings and tap Network"}}"#,
            "\n",
            r#"{"type":"assistant","message":{"role":"assistant","model":"claude-sonnet-4-6","content":[{"type":"thinking","thinking":"Observe the screen first to locate Network."},{"type":"tool_use","id":"tu_1","name":"android_observe","input":{"include_image":true}}]}}"#,
            "\n",
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Network settings tapped and verified."}]}}"#,
            "\n"
        ),
    )
    .unwrap();

    let attached =
        attach_agent_transcript(&session_dir, &transcript_src, None, None, None).unwrap();
    assert_eq!(attached.agent, "claude-code");
    assert!(attached.thinking_count >= 1);
    assert!(attached.tool_call_count >= 1);
    assert_eq!(attached.aligned_tool_call_count, 1);

    let stitched_path = session_dir.join("stitched_trajectory.json");
    assert!(stitched_path.exists());
    let stitched: Value =
        serde_json::from_str(&fs::read_to_string(&stitched_path).unwrap()).unwrap();
    assert_eq!(
        stitched["user_prompt"],
        json!("Open Settings and tap Network")
    );
    assert_eq!(
        stitched["final_response"],
        json!("Network settings tapped and verified.")
    );
    assert!(!stitched["device_steps"].as_array().unwrap().is_empty());
    assert!(!stitched["agent_turns"].as_array().unwrap().is_empty());

    // 9. Manual annotation updates manifest cleanly and is preserved across re-attach.
    let annotated = annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            user_prompt: Some("Custom manual prompt".into()),
            final_result: Some("Custom manual result".into()),
            note: Some("Verified in mock".into()),
            tags: vec!["android".into(), "e2e".into()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        annotated.annotations.user_prompt.as_deref(),
        Some("Custom manual prompt")
    );
    let _reattached =
        attach_agent_transcript(&session_dir, &transcript_src, None, None, None).unwrap();
    let stitched2: Value =
        serde_json::from_str(&fs::read_to_string(&stitched_path).unwrap()).unwrap();
    assert_eq!(stitched2["user_prompt"], json!("Custom manual prompt"));
    assert_eq!(stitched2["final_response"], json!("Custom manual result"));
}

#[tokio::test]
async fn round2_mcp_namespaced_and_raw_transcripts_canvas_and_nested_batch_redact_typed_text() {
    use agent_android_core::sanitize_request_for_trajectory;

    // 1. MCP-namespaced & nested action sanitization.
    let mcp_act = sanitize_request_for_trajectory(
        "mcp__agent-android__android_act",
        &json!({
            "action": "type_text",
            "text": "example-mcp-typed-val",
            "clipboard": "example-mcp-clip-val"
        }),
    );
    assert_eq!(mcp_act["text"], json!("<redacted:text>"));
    assert_eq!(mcp_act["clipboard"], json!("<redacted:text>"));
    assert_eq!(mcp_act["text_len"], json!(21));

    let canvas_req = sanitize_request_for_trajectory(
        "android_canvas",
        &json!({
            "op": "act",
            "actions": [
                { "action": "type_text", "text": "example-canvas-typed-val" }
            ]
        }),
    );
    assert_eq!(canvas_req["actions"][0]["text"], json!("<redacted:text>"));

    let nested_batch = sanitize_request_for_trajectory(
        "default_api:android_batch",
        &json!({
            "steps": [
                {
                    "action": "if",
                    "when": {
                        "then": [{ "action": "type_text", "text": "example-then-typed-val" }],
                        "else": { "action": "type_text", "text": "example-else-typed-val" }
                    }
                },
                { "action": "fill_secret", "value": "example-inline-fill-val" }
            ]
        }),
    );
    assert_eq!(
        nested_batch["steps"][0]["when"]["then"][0]["text"],
        json!("<redacted:text>")
    );
    assert_eq!(
        nested_batch["steps"][0]["when"]["else"]["text"],
        json!("<redacted:text>")
    );
    assert_eq!(
        nested_batch["steps"][1]["value"],
        json!("<redacted:secret>")
    );

    // 2. Raw stored transcripts/*.jsonl AND stitched_trajectory.json across Claude, Antigravity, and Codex.
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-key-r2-android-1",
                "owner": "agent-r2",
                "reason": "r2-transcript-test",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-key-r2-android-1" }),
        )
        .await
        .unwrap();

    // Claude Code tool_use with MCP-namespaced name + object `input`
    let claude_src = traj_root.path().join("claude_r2.jsonl");
    fs::write(
        &claude_src,
        concat!(
            r#"{"type":"assistant","timestamp":"2026-04-01T00:00:02Z","message":{"role":"assistant","content":[{"type":"tool_use","id":"tu_1","name":"mcp__agent-android__android_act","input":{"action":"type_text","text":"example-claude-typed-val"}},{"type":"tool_use","id":"tu_2","name":"mcp__agent-android__android_canvas","input":{"op":"act","actions":[{"action":"type_text","text":"example-claude-canvas-val"}]}}]}}"#,
            "\n"
        ),
    )
    .unwrap();
    let claude_rep =
        attach_agent_transcript(&session_dir, &claude_src, Some("claude-code"), None, None)
            .unwrap();
    let claude_stored = fs::read_to_string(&claude_rep.stored_transcript_path).unwrap();
    let claude_stitched = fs::read_to_string(&claude_rep.stitched_trajectory_path).unwrap();
    assert!(!claude_stored.contains("example-claude-typed-val"));
    assert!(!claude_stored.contains("example-claude-canvas-val"));
    assert!(!claude_stitched.contains("example-claude-typed-val"));
    assert!(!claude_stitched.contains("example-claude-canvas-val"));

    // Antigravity functionCall with object `args`
    let agy_src = traj_root.path().join("agy_r2.jsonl");
    fs::write(
        &agy_src,
        concat!(
            r#"{"role":"model","parts":[{"functionCall":{"name":"default_api:android_act","args":{"action":"type_text","text":"example-agy-typed-val"}}}]}"#,
            "\n"
        ),
    )
    .unwrap();
    let agy_rep =
        attach_agent_transcript(&session_dir, &agy_src, Some("antigravity"), None, None).unwrap();
    let agy_stored = fs::read_to_string(&agy_rep.stored_transcript_path).unwrap();
    let agy_stitched = fs::read_to_string(&agy_rep.stitched_trajectory_path).unwrap();
    assert!(!agy_stored.contains("example-agy-typed-val"));
    assert!(!agy_stitched.contains("example-agy-typed-val"));

    // Codex function_call with JSON-encoded `arguments` string for batch / fill_secret / otg
    let codex_src = traj_root.path().join("codex_r2.jsonl");
    fs::write(
        &codex_src,
        concat!(
            r#"{"type":"response_item","payload":{"type":"function_call","name":"mcp__agent-android__android_batch","call_id":"c1","arguments":"{\"steps\":[{\"action\":\"type_text\",\"text\":\"example-codex-batch-val\"}]}"}}"#,
            "\n",
            r#"{"type":"response_item","payload":{"type":"function_call","name":"mcp__agent-android__android_fill_secret","call_id":"c2","arguments":"{\"value\":\"example-codex-fill-val\"}"}}"#,
            "\n",
            r#"{"type":"response_item","payload":{"type":"function_call","name":"mcp__agent-android__android_otg","call_id":"c3","arguments":"{\"text_or_key\":\"example-codex-otg-val\"}"}}"#,
            "\n"
        ),
    )
    .unwrap();
    let codex_rep =
        attach_agent_transcript(&session_dir, &codex_src, Some("codex"), None, None).unwrap();
    let codex_stored = fs::read_to_string(&codex_rep.stored_transcript_path).unwrap();
    let codex_stitched = fs::read_to_string(&codex_rep.stitched_trajectory_path).unwrap();
    assert!(!codex_stored.contains("example-codex-batch-val"));
    assert!(!codex_stored.contains("example-codex-fill-val"));
    assert!(!codex_stored.contains("example-codex-otg-val"));
    assert!(!codex_stitched.contains("example-codex-batch-val"));
    assert!(!codex_stitched.contains("example-codex-fill-val"));
    assert!(!codex_stitched.contains("example-codex-otg-val"));
}

#[tokio::test]
async fn round2_same_owner_lock_renewal_keeps_single_session_and_increments_renew_count() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-renew-android-key",
                "owner": "renew-agent",
                "reason": "initial-lock",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    let session_id_1 = client.trajectory_status().active_session_id.unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "renew",
                "session_key": "example-renew-android-key",
                "ttl": 120
            }),
        )
        .await
        .unwrap();
    let session_id_2 = client.trajectory_status().active_session_id.unwrap();
    assert_eq!(session_id_1, session_id_2);

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-renew-android-key"
            }),
        )
        .await
        .unwrap();

    let sessions = list_trajectory_sessions(traj_root.path()).unwrap();
    assert_eq!(sessions.len(), 1);
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(manifest["lock"]["end_reason"], json!("released"));
    assert_eq!(manifest["lock"]["renew_count"], json!(1));
}

#[tokio::test]
async fn round2_post_acquire_step_never_pollutes_other_session() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-pollute-key",
                "owner": "owner-b",
                "reason": "active-session-b",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());

    // Mismatched session ID MUST be rejected by `record_post_acquire_step`.
    let injected = client.trajectory().record_post_acquire_step(
        "ipc",
        std::time::Instant::now(),
        "stale-session-id-from-agent-a",
        agent_android_core::StepRecordInput {
            method: "control_lock".into(),
            peer_pid: None,
            peer_uid: None,
            mcp_meta: None,
            request: json!({ "operation": "release" }),
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(json!({ "ok": true })),
        },
    );
    assert!(injected.is_none());

    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-pollute-key" }),
        )
        .await
        .unwrap();

    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        !steps
            .iter()
            .any(|s| s["method"] == "control_lock" && s["request"]["operation"] == "release")
    );
}

#[tokio::test]
async fn round2_external_estop_finalizes_on_disk_active_session_before_next_step() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();

    let session_dir = {
        let client1 = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
            .with_trajectory_config(
                TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
                "cli",
            );
        client1
            .dispatch(
                "control_lock",
                json!({
                    "operation": "acquire",
                    "session_key": "example-estop-android-key",
                    "owner": "cli-agent",
                    "reason": "r2-estop-test",
                    "ttl": 120
                }),
            )
            .await
            .unwrap();
        PathBuf::from(client1.trajectory_status().active_session_dir.unwrap())
    };

    // External operator triggers real `estop_trigger` (which also force-releases `control_lock.json`)
    // WITHOUT trajectory enabled.
    let operator = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()));
    operator
        .estop_trigger(Some("operator halt test".into()), "cli", None)
        .await
        .unwrap();
    assert!(
        operator
            .control_lock()
            .active_lease_snapshot()
            .unwrap()
            .is_none(),
        "estop_trigger must force-release control_lock.json"
    );

    // Fresh process with `guard.active == None` dispatches a command.
    let client2 = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "cli",
        );
    let _ = client2
        .dispatch("observe", json!({ "include_image": false }))
        .await;

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("halted"));
    assert_eq!(manifest["lock"]["end_reason"], json!("estop"));
    assert!(!client2.trajectory_status().active);
    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(!steps.iter().any(|s| s["method"] == "observe"));
}

#[tokio::test]
async fn round2_wait_polling_deduplicates_ax_artifacts_and_enforces_live_artifact_cap() {
    use agent_android_core::{
        StepRecordInput, TRAJECTORY_CALL_CONTEXT, TrajectoryCallContext, TrajectoryCollector,
        TrajectoryLockSnapshot,
    };

    let traj_root = tempfile::tempdir().unwrap();
    let collector = TrajectoryCollector::new(
        TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
        "agent-android",
        "0.0.0-test",
        "android",
        Some("mock-dev".into()),
        "daemon",
        true,
        false,
        true,
    );
    let lease = TrajectoryLockSnapshot {
        owner: "wait-agent".into(),
        owner_hash: "hash-wait".into(),
        reason: "dedup-test".into(),
        control_epoch: 1,
        expires_at_ms: u64::MAX / 2,
    };
    collector.on_lock_acquired(&lease, "ipc");
    let session_dir = PathBuf::from(collector.status().active_session_dir.unwrap());

    let tok1 = collector.begin_step("ipc", None, Some(&lease)).unwrap();
    let ctx1 = TrajectoryCallContext {
        in_outer_step: true,
        source: "ipc",
        parent_seq: None,
        step_id: Some(tok1.step_id()),
        suppress_unchanged_screenshots: true,
    };
    TRAJECTORY_CALL_CONTEXT
        .scope(ctx1, async {
            // Simulate real `observe()` polls where `observation_id` increments every poll
            // while the actual AX payload is unchanged.
            let ax1 = json!({
                "observation_id": "obs_1_deadbeef",
                "elements": [{ "id": "btn_1", "text": "Continue" }]
            });
            let ax2 = json!({
                "observation_id": "obs_2_cafebabe",
                "elements": [{ "id": "btn_1", "text": "Continue" }]
            });
            let ax3 = json!({
                "observation_id": "obs_3_12345678",
                "elements": [{ "id": "btn_1", "text": "Continue" }]
            });
            collector.stage_json_artifact("ax_tree", "observe_ax", &ax1);
            collector.stage_json_artifact("ax_tree", "observe_ax", &ax2);
            collector.stage_json_artifact("ax_tree", "observe_ax", &ax3);
        })
        .await;
    collector.finish_step(
        Some(tok1),
        StepRecordInput {
            method: "wait".into(),
            peer_pid: None,
            peer_uid: None,
            mcp_meta: None,
            request: json!({ "text": "Continue" }),
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(json!({ "ok": true })),
        },
    );

    let manifest1: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest1["summary"]["artifact_count"], json!(1));
    assert_eq!(manifest1["summary"]["deduplicated_ax_count"], json!(2));

    let tok2 = collector.begin_step("ipc", None, Some(&lease)).unwrap();
    for i in 0..2005u32 {
        let payload = format!("item-{i}");
        collector.stage_artifact_for_step(
            tok2.step_id(),
            false,
            "ax_tree",
            "poll",
            "txt",
            "text/plain",
            payload.as_bytes(),
            None,
            None,
        );
    }
    collector.finish_step(
        Some(tok2),
        StepRecordInput {
            method: "batch".into(),
            peer_pid: None,
            peer_uid: None,
            mcp_meta: None,
            request: json!({}),
            ok: true,
            error_code: None,
            error_message: None,
            response: Some(json!({ "ok": true })),
        },
    );

    let manifest2: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest2["summary"]["artifact_count"], json!(2000));
    assert_eq!(manifest2["summary"]["budget_exceeded"], json!(true));
}

#[tokio::test]
async fn round2_credential_ui_nodes_raw_xml_and_hook_fallback_precedence() {
    use agent_android_core::{attach_agent_transcript_with_fallbacks, redact_trajectory_value};

    // 1. UiElement / AxNode credential fields (`role: "input"`, `secure_text_field`, `text_field`,
    //    `traits: ["secure_text"]`, `class_name`, `labeled_by`, `label`) and `raw_xml` must be redacted.
    let scrubbed = redact_trajectory_value(&json!({
        "raw_xml": "<hierarchy><node password=\"true\" text=\"example-raw-xml-val\"/></hierarchy>",
        "elements": [
            {
                "role": "input",
                "resource_id": "com.example:id/otp_input",
                "label": "example-otp-field-val"
            },
            {
                "class_name": "android.widget.EditText",
                "labeled_by": "Verification Code",
                "text": "example-verify-field-val"
            },
            {
                "role": "secure_text_field",
                "traits": ["secure_text"],
                "value": "example-secure-val"
            },
            {
                "role": "text_field",
                "class": null,
                "label": "Verification Code",
                "value": "example-label-verify-val"
            }
        ]
    }));
    assert_eq!(scrubbed["raw_xml"], json!("<redacted:raw_xml>"));
    assert_eq!(
        scrubbed["elements"][0]["label"],
        json!("<redacted:credential_field>")
    );
    assert_eq!(
        scrubbed["elements"][1]["text"],
        json!("<redacted:credential_field>")
    );
    assert_eq!(
        scrubbed["elements"][2]["value"],
        json!("<redacted:credential_field>")
    );
    assert_eq!(
        scrubbed["elements"][3]["value"],
        json!("<redacted:credential_field>")
    );

    // 1b. Direct `then`/`else`/`else_steps`, `run_flow` + `spec`, `kind: "fill_secret"`, and
    //     stringified JSON `arguments` in content-block / generic transcript extractors must sanitize.
    let batch_sanitized = agent_android_core::sanitize_request_for_trajectory(
        "android_batch",
        &json!({
            "steps": [
                {
                    "action": "when",
                    "label": "Sign In",
                    "then": [{ "action": "type", "text": "example-then-typed" }],
                    "else_steps": [{ "kind": "fill_secret", "value": "example-else-val" }]
                }
            ]
        }),
    );
    let batch_str = serde_json::to_string(&batch_sanitized).unwrap();
    assert!(!batch_str.contains("example-then-typed"));
    assert!(!batch_str.contains("example-else-val"));
    let flow_sanitized = agent_android_core::sanitize_request_for_trajectory(
        "run_flow",
        &json!({
            "spec": { "steps": [{ "action": "type", "text": "example-flow-typed" }] }
        }),
    );
    assert!(
        !serde_json::to_string(&flow_sanitized)
            .unwrap()
            .contains("example-flow-typed")
    );

    // 2. Hook `last_assistant_message` fallback must NEVER overwrite manual `final_result` annotation,
    //    but MUST apply when no manual annotation exists.
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "session_key": "example-hook-fallback-key",
                "owner": "hook-agent",
                "reason": "r2-hook-fallback",
                "ttl": 60
            }),
        )
        .await
        .unwrap();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": "example-hook-fallback-key" }),
        )
        .await
        .unwrap();

    let src = traj_root.path().join("hook_transcript.jsonl");
    fs::write(
        &src,
        concat!(
            "{\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Check settings\"}}\n",
            "{\"role\":\"assistant\",\"content\":[{\"type\":\"function_call\",\"name\":\"android_act\",\"arguments\":\"{\\\"action\\\":\\\"type\\\",\\\"text\\\":\\\"example-string-block-arg\\\"}\"}]}\n",
            "{\"role\":\"assistant\",\"tool_name\":\"android_act\",\"arguments\":\"{\\\"action\\\":\\\"type\\\",\\\"text\\\":\\\"example-string-generic-arg\\\"}\"}\n"
        ),
    )
    .unwrap();

    // First attach with no manual annotation -> uses hook fallback.
    let rep1 = attach_agent_transcript_with_fallbacks(
        &session_dir,
        &src,
        Some("claude-code"),
        None,
        None,
        Some("Hook fallback summary"),
    )
    .unwrap();
    let stitched1_raw = fs::read_to_string(&rep1.stitched_trajectory_path).unwrap();
    assert!(!stitched1_raw.contains("example-string-block-arg"));
    assert!(!stitched1_raw.contains("example-string-generic-arg"));
    let stitched1: Value = serde_json::from_str(&stitched1_raw).unwrap();
    assert_eq!(stitched1["final_response"], json!("Hook fallback summary"));

    // Manually annotate final_result, then run hook again with different `last_assistant_message` -> manual wins!
    annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            user_prompt: None,
            final_result: Some("Curated manual final result".into()),
            note: None,
            tags: Vec::new(),
            ..Default::default()
        },
    )
    .unwrap();
    let rep2 = attach_agent_transcript_with_fallbacks(
        &session_dir,
        &src,
        Some("claude-code"),
        None,
        None,
        Some("Different hook message that must not clobber"),
    )
    .unwrap();
    let stitched2: Value =
        serde_json::from_str(&fs::read_to_string(&rep2.stitched_trajectory_path).unwrap()).unwrap();
    assert_eq!(
        stitched2["final_response"],
        json!("Curated manual final result")
    );
}

#[tokio::test]
async fn concurrent_multi_collector_writes_preserve_manifest_counters_and_annotations() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let cfg = TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()).unwrap();

    // Process 1 opens lock-scoped trajectory session.
    let c0 = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(Some(cfg.clone()), "cli");
    c0.dispatch(
        "control_lock",
        json!({
            "operation": "acquire",
            "session_key": "example-concurrent-key",
            "owner": "worker-conc",
            "reason": "concurrency regression test",
            "ttl": 60
        }),
    )
    .await
    .unwrap();

    let sessions = list_trajectory_sessions(traj_root.path()).unwrap();
    assert_eq!(sessions.len(), 1);
    let session_dir = traj_root.path().join(&sessions[0].session_id);

    // Spawn 6 independent reattached clients (simulating 6 parallel `--no-daemon` processes)
    // plus an out-of-band `annotate_trajectory_session` call concurrently.
    let mut handles = Vec::new();
    for _ in 0..6 {
        let rt_path = rt_dir.path().to_path_buf();
        let cfg_clone = cfg.clone();
        handles.push(tokio::spawn(async move {
            let c = AndroidClient::mock(true, false, false, None, Some(&rt_path))
                .with_trajectory_config(Some(cfg_clone), "cli");
            let res = c
                .dispatch(
                    "observe",
                    json!({
                        "include_image": true,
                        "session_key": "example-concurrent-key"
                    }),
                )
                .await
                .unwrap();
            assert_eq!(res["ok"], json!(true));
        }));
    }
    let ann_dir = session_dir.clone();
    let ann_handle = tokio::task::spawn_blocking(move || {
        annotate_trajectory_session(
            &ann_dir,
            TrajectoryAnnotationUpdate {
                user_prompt: Some("Concurrent user task".into()),
                final_result: None,
                note: Some("Concurrent note".into()),
                tags: vec!["concurrent".into()],
                ..Default::default()
            },
        )
        .unwrap();
    });

    for h in handles {
        h.await.unwrap();
    }
    ann_handle.await.unwrap();

    // Reattached release process finalizes the session.
    let c_end = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_trajectory_config(Some(cfg), "cli");
    c_end
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-concurrent-key",
                "owner": "worker-conc"
            }),
        )
        .await
        .unwrap();

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    let steps_raw = fs::read_to_string(session_dir.join("trajectory.jsonl")).unwrap();
    let steps: Vec<Value> = steps_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let art_files = fs::read_dir(session_dir.join("artifacts"))
        .unwrap()
        .filter_map(Result::ok)
        .count();

    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(steps.len(), 8); // acquire + 6 observe + release
    assert_eq!(manifest["summary"]["step_count"], json!(8));
    assert_eq!(art_files, 12); // 6 screenshots + 6 ax_trees
    assert_eq!(manifest["summary"]["artifact_count"], json!(12));
    assert_eq!(manifest["summary"]["screenshot_count"], json!(6));
    assert_eq!(manifest["summary"]["ax_snapshot_count"], json!(6));
    assert_eq!(
        manifest["annotations"]["user_prompt"],
        json!("Concurrent user task")
    );
    assert_eq!(manifest["annotations"]["tags"], json!(["concurrent"]));
}

#[tokio::test]
async fn v2_diagnostics_auto_lease_renewal_dedup_timing_meta_hoisting_and_step_redaction() {
    let rt_dir = tempfile::tempdir().unwrap();
    let traj_root = tempfile::tempdir().unwrap();
    let client = AndroidClient::mock(true, false, false, None, Some(rt_dir.path()))
        .with_lock_policy(LockPolicy::Auto)
        .with_trajectory_config(
            TrajectoryConfig::explicit_dir(traj_root.path().to_path_buf()),
            "daemon",
        );

    // 1. First observe under LockPolicy::Auto atomically auto-acquires a short read Auto lease (25s)
    //    and records initial static MCP metadata + per-call progressToken.
    let obs1 = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-v2-diag-android",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-1",
                    "client_host": "workstation-b",
                    "trace_id": "trace-static-android-1"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs1["ok"], json!(true));
    let obs1_id = obs1["observation_id"].as_str().unwrap().to_string();
    let session_dir = PathBuf::from(client.trajectory_status().active_session_dir.unwrap());
    let initial_manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    let initial_expires_at_ms = initial_manifest["lock"]["expires_at_ms"].as_u64().unwrap();

    // 2. Second observe with identical static MCP metadata and new progressToken -> delta-only mcp_meta.
    let obs2 = client
        .dispatch(
            "observe",
            json!({
                "include_image": true,
                "session_key": "example-v2-diag-android",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-2",
                    "client_host": "workstation-b",
                    "trace_id": "trace-static-android-1"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(obs2["ok"], json!(true));

    // 3. Mutating tap promotes/slides the Auto lease from 25s -> 60s (`renewed == true`), syncing
    //    `expires_at_ms` & `renew_count` on the trajectory collector while recording telemetry.
    let tap = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 160,
                "y": 320,
                "observe_after": true,
                "observe_delay": 0.0,
                "session_key": "example-v2-diag-android",
                MCP_META_PARAM_KEY: {
                    "progressToken": "tok-3",
                    "client_host": "workstation-b",
                    "trace_id": "trace-static-android-1"
                }
            }),
        )
        .await
        .unwrap();
    assert_eq!(tap["ok"], json!(true));

    // 4. Release lock cleanly.
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "example-v2-diag-android"
            }),
        )
        .await
        .unwrap();

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["status"], json!("completed"));
    assert_eq!(
        manifest["lock"]["end_reason"],
        json!("released"),
        "sliding Auto renewal must prevent spurious lease_expired"
    );
    assert!(
        manifest["lock"]["renew_count"].as_u64().unwrap_or(0) >= 1,
        "Auto lease renewal must increment renew_count: {manifest}"
    );
    assert!(
        manifest["lock"]["expires_at_ms"].as_u64().unwrap() > initial_expires_at_ms,
        "Auto lease renewal must advance expires_at_ms on manifest: before={initial_expires_at_ms}, after={manifest}"
    );
    assert_eq!(
        manifest["environment"]["session_mcp_meta"]["client_host"],
        json!("workstation-b")
    );
    assert_eq!(
        manifest["environment"]["session_mcp_meta"]["trace_id"],
        json!("trace-static-android-1")
    );

    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let obs_steps: Vec<&Value> = steps.iter().filter(|s| s["method"] == "observe").collect();
    assert_eq!(obs_steps.len(), 2);
    assert_eq!(
        obs_steps[0]["mcp_meta"]["client_host"],
        json!("workstation-b")
    );
    assert_eq!(obs_steps[0]["mcp_meta"]["progressToken"], json!("tok-1"));
    assert!(obs_steps[1]["mcp_meta"].get("client_host").is_none());
    assert!(obs_steps[1]["mcp_meta"].get("trace_id").is_none());
    assert_eq!(obs_steps[1]["mcp_meta"]["progressToken"], json!("tok-2"));

    assert!(
        obs_steps[0]["response"].get("elements").is_none(),
        "duplicate inline elements should be stripped when ax_tree artifact is staged"
    );
    assert!(
        obs_steps[0]["response"]["elements_artifact"]
            .as_str()
            .is_some_and(|p| p.starts_with("artifacts/")),
        "elements_artifact pointer must be recorded: {}",
        obs_steps[0]["response"]
    );
    assert!(obs_steps[0]["timing_ms"].is_object());
    assert!(obs_steps[1]["screen_changed"].is_boolean());

    let tap_step = steps
        .iter()
        .find(|s| s["method"] == "act")
        .expect("act step recorded");
    assert!(
        tap_step["pre_observation_id"].as_str().is_some(),
        "tap step must record pre_observation_id (obs1 was {obs1_id}): {tap_step}"
    );
    assert_eq!(tap_step["resolved_target"]["kind"], json!("coordinates"));
    assert_eq!(tap_step["resolved_target"]["x"], json!(160));
    assert_eq!(tap_step["resolved_target"]["y"], json!(320));
    assert!(tap_step["timing_ms"].get("input").is_some());
    assert!(tap_step["screen_dhash_distance"].is_u64());
    assert!(tap_step["screen_changed"].is_boolean());

    // 6. Test taint annotation & retroactive step redaction.
    let tainted = annotate_trajectory_session(
        &session_dir,
        TrajectoryAnnotationUpdate {
            tainted: Some(true),
            taint_reason: Some("contains test notice".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tainted.annotations.tainted);
    assert_eq!(
        tainted.annotations.taint_reason.as_deref(),
        Some("contains test notice")
    );

    let obs1_seq = obs_steps[0]["seq"].as_u64().unwrap();
    let obs1_art_paths: Vec<String> = obs_steps[0]["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|a| a["path"].as_str().map(String::from))
        .collect();
    assert!(!obs1_art_paths.is_empty());

    let after_redact =
        redact_trajectory_step(&session_dir, obs1_seq, Some("pii_screen_visible")).unwrap();
    assert!(after_redact.annotations.redacted_steps.contains(&obs1_seq));
    for rel in &obs1_art_paths {
        assert!(
            !session_dir.join(rel).exists(),
            "redacted artifact must be deleted from disk: {rel}"
        );
    }
    let redacted_steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let rstep = redacted_steps
        .iter()
        .find(|s| s["seq"] == json!(obs1_seq))
        .unwrap();
    assert_eq!(rstep["response"]["redacted"], json!(true));
    assert_eq!(
        rstep["response"]["redaction_reason"],
        json!("pii_screen_visible")
    );
    assert!(
        rstep["artifacts"].as_array().is_none_or(Vec::is_empty),
        "redacted step must have no artifacts: {rstep}"
    );
}

#[tokio::test]
async fn audit_end_to_end_observe_dhash_clean_screenshot_script_rollback_and_lock_cleanup() {
    let tmp = tempfile::tempdir().unwrap();
    let rt_dir = tmp.path().join("rt");
    let traj_dir = tmp.path().join("traj");

    // 1. Live observe(som=true) + read-only script(read()) under explicit lock:
    //    - frame_dhash preserved (never [REDACTED:CARD])
    //    - screenshot_count matches both observe.png + observe_clean.png
    //    - script read_ax.json is linked in trajectory.jsonl & counted in manifest.summary
    //    - zero orphan files in artifacts/
    //    - .trajectory.lock removed on release
    let client = AndroidClient::mock(true, false, false, None, Some(&rt_dir))
        .with_trajectory_config(TrajectoryConfig::explicit_dir(traj_dir.clone()), "daemon");

    let sk = "audit-e2e-session";
    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "acquire",
                "owner": "audit-agent",
                "reason": "e2e audit check",
                "session_key": sk,
                "ttl": 60
            }),
        )
        .await
        .expect("acquire");

    client
        .dispatch(
            "observe",
            json!({ "som": true, "include_image": false, "session_key": sk }),
        )
        .await
        .expect("observe som=true");

    client
        .dispatch(
            "script",
            json!({
                "code": "const ax = android.read(); ({ count: ax.count });",
                "read_only": true,
                "session_key": sk
            }),
        )
        .await
        .expect("read-only script reading ax");

    client
        .dispatch(
            "control_lock",
            json!({ "operation": "release", "session_key": sk }),
        )
        .await
        .expect("release");

    let sessions = list_trajectory_sessions(&traj_dir).unwrap();
    assert_eq!(sessions.len(), 1);
    let session_dir = PathBuf::from(&sessions[0].path);

    // .trajectory.lock must be removed after finalize.
    assert!(
        !session_dir.join(".trajectory.lock").exists(),
        "stale .trajectory.lock remained after finalized session"
    );

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join("manifest.json")).unwrap())
            .unwrap();
    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    // Collect every artifact referenced in trajectory.jsonl and compare against files on disk.
    let mut referenced_paths = std::collections::BTreeSet::new();
    let mut jsonl_screenshots = 0u64;
    let mut jsonl_ax = 0u64;
    for step in &steps {
        if let Some(arts) = step["artifacts"].as_array() {
            for a in arts {
                let p = a["path"].as_str().unwrap().to_string();
                let kind = a["kind"].as_str().unwrap();
                if matches!(kind, "screenshot" | "screenshot_clean" | "canvas") {
                    jsonl_screenshots += 1;
                }
                if matches!(kind, "ax_tree" | "elements") {
                    jsonl_ax += 1;
                }
                referenced_paths.insert(p);
            }
        }
    }
    let disk_paths: std::collections::BTreeSet<String> =
        fs::read_dir(session_dir.join("artifacts"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
            .map(|e| format!("artifacts/{}", e.file_name().to_string_lossy()))
            .collect();
    assert_eq!(
        disk_paths, referenced_paths,
        "every artifact file on disk must be referenced in trajectory.jsonl (zero orphans)"
    );
    assert_eq!(
        manifest["summary"]["artifact_count"].as_u64(),
        Some(disk_paths.len() as u64)
    );
    assert_eq!(
        manifest["summary"]["screenshot_count"].as_u64(),
        Some(jsonl_screenshots)
    );
    assert!(
        jsonl_screenshots >= 1,
        "observe must stage screenshot artifact(s)"
    );
    assert_eq!(
        manifest["summary"]["ax_snapshot_count"].as_u64(),
        Some(jsonl_ax)
    );
    assert!(
        jsonl_ax >= 2,
        "expected both observe_ax and script read_ax artifacts, got {jsonl_ax}"
    );

    // Verify observe_ax.json has uncorrupted 16-hex frame_dhash (never [REDACTED:CARD]).
    let observe_ax_rel = disk_paths
        .iter()
        .find(|p| p.contains("observe_ax"))
        .expect("observe_ax artifact present");
    let observe_ax: Value =
        serde_json::from_str(&fs::read_to_string(session_dir.join(observe_ax_rel)).unwrap())
            .unwrap();
    let dhash = observe_ax["ax_sync"]["frame_dhash"]
        .as_str()
        .expect("frame_dhash string present");
    assert_eq!(dhash.len(), 16, "frame_dhash must be 16 hex chars: {dhash}");
    assert!(
        dhash.chars().all(|c| c.is_ascii_hexdigit()),
        "frame_dhash must never be overwritten with redaction token: {dhash}"
    );

    // 2. Auto-lock rollback regression (#101): a script that auto-acquires a lease, calls
    //    `android.read()` (staging `read_ax.json`), and then fails with a preflight-classified
    //    error (`SCRIPT_ASYNC_UNSUPPORTED`) must roll back cleanly with ZERO orphan sessions or
    //    orphan `read_ax.json` files.
    let rt_dir2 = tmp.path().join("rt-rollback");
    let traj_dir2 = tmp.path().join("traj-rollback");
    let auto_client = AndroidClient::mock(true, false, false, None, Some(&rt_dir2))
        .with_lock_policy(LockPolicy::Auto)
        .with_trajectory_config(TrajectoryConfig::explicit_dir(traj_dir2.clone()), "daemon");

    let err = auto_client
        .dispatch(
            "script",
            json!({
                "code": "android.read(); Promise.resolve(1);",
                "read_only": true,
                "session_key": "rollback-session"
            }),
        )
        .await
        .expect_err("async promise script must fail with SCRIPT_ASYNC_UNSUPPORTED");
    assert_eq!(err.code(), "SCRIPT_ASYNC_UNSUPPORTED");
    let rollback_sessions = list_trajectory_sessions(&traj_dir2).unwrap_or_default();
    assert!(
        rollback_sessions.is_empty(),
        "rolled-back auto-acquired session with zero committed steps must be discarded cleanly, found: {rollback_sessions:?}"
    );
    if traj_dir2.exists() {
        let mut stack = vec![traj_dir2.clone()];
        let mut orphan_files = Vec::new();
        let mut orphan_dirs = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    if path != traj_dir2.join(".active_sessions") {
                        orphan_dirs.push(path.clone());
                    }
                    stack.push(path);
                } else {
                    orphan_files.push(path);
                }
            }
        }
        assert!(
            orphan_files.is_empty() && orphan_dirs.is_empty(),
            "rolled-back session must leave zero orphan files/session dirs under traj_dir2: files={orphan_files:?}, dirs={orphan_dirs:?}"
        );
    }
}

#[tokio::test]
async fn lm13_consecutive_mutations_do_not_reuse_stale_pre_obs_and_surface_post_obs_id() {
    let tmp = tempfile::tempdir().unwrap();
    let rt_dir = tmp.path().join("rt-lm13");
    let traj_dir = tmp.path().join("traj-lm13");

    let client = AndroidClient::mock(true, false, false, None, Some(&rt_dir))
        .with_lock_policy(LockPolicy::Auto)
        .with_trajectory_config(TrajectoryConfig::explicit_dir(traj_dir.clone()), "daemon");

    // 1. Fresh observation -> obs1
    let obs1 = client
        .dispatch(
            "observe",
            json!({
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();
    let obs1_id = obs1["observation_id"].as_str().unwrap().to_string();

    let session_dir = PathBuf::from(
        client
            .trajectory_status()
            .active_session_dir
            .expect("active session dir"),
    );

    // 2. First mutation without observe_after consumes obs1 as pre_observation_id.
    let act1 = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 120,
                "y": 240,
                "observe_after": false,
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();
    assert_eq!(act1["ok"], json!(true));
    assert!(
        act1.get("post_observation_id").is_none(),
        "observe_after=false must not surface post_observation_id: {act1}"
    );

    // 3. Second consecutive mutation without intervening observe MUST NOT reuse stale obs1!
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let act2 = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 140,
                "y": 260,
                "observe_after": false,
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();
    assert_eq!(act2["ok"], json!(true));
    assert!(act2.get("post_observation_id").is_none());

    // 4. Third mutation WITH observe_after=true surfaces top-level post_observation_id (obs2).
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let act3 = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 160,
                "y": 280,
                "observe_after": true,
                "observe_delay": 0.0,
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();
    assert_eq!(act3["ok"], json!(true));
    let obs2_id = act3["post_observation_id"]
        .as_str()
        .expect("act(observe_after=true) must surface top-level post_observation_id")
        .to_string();
    assert_eq!(
        act3["observation"]["observation_id"].as_str(),
        Some(obs2_id.as_str())
    );
    assert_ne!(obs2_id, obs1_id);

    // 5. Fourth mutation (observe_after=false) consumes the fresh obs2 as its pre_observation_id.
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let act4 = client
        .dispatch(
            "act",
            json!({
                "action": "tap",
                "x": 180,
                "y": 300,
                "observe_after": false,
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();
    assert_eq!(act4["ok"], json!(true));

    // 6. Batch WITH observe_after=true also surfaces top-level post_observation_id.
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let batch_res = client
        .dispatch(
            "batch",
            json!({
                "steps": [
                    { "action": "tap", "x": 200, "y": 320 }
                ],
                "observe_after": true,
                "observe_delay": 0.0,
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();
    assert_eq!(batch_res["ok"], json!(true));
    let batch_post_obs_id = batch_res["post_observation_id"]
        .as_str()
        .expect("batch(observe_after=true) must surface top-level post_observation_id")
        .to_string();
    assert_eq!(
        batch_res["observation"]["observation_id"].as_str(),
        Some(batch_post_obs_id.as_str())
    );

    client
        .dispatch(
            "control_lock",
            json!({
                "operation": "release",
                "session_key": "lm13-session"
            }),
        )
        .await
        .unwrap();

    let steps: Vec<Value> = fs::read_to_string(session_dir.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let act_steps: Vec<&Value> = steps.iter().filter(|s| s["method"] == "act").collect();
    assert_eq!(act_steps.len(), 4);

    assert_eq!(
        act_steps[0]["pre_observation_id"].as_str(),
        Some(obs1_id.as_str()),
        "act #1 must record pre_observation_id=obs1"
    );
    assert!(act_steps[0].get("post_observation_id").is_none());

    assert!(
        act_steps[1].get("pre_observation_id").is_none(),
        "act #2 must NOT reuse stale pre_observation_id=obs1: {}",
        act_steps[1]
    );
    assert!(act_steps[1].get("post_observation_id").is_none());

    assert!(
        act_steps[2].get("pre_observation_id").is_none(),
        "act #3 had no intervening fresh obs before running: {}",
        act_steps[2]
    );
    assert_eq!(
        act_steps[2]["post_observation_id"].as_str(),
        Some(obs2_id.as_str()),
        "act #3 must record top-level post_observation_id=obs2: {}",
        act_steps[2]
    );

    assert_eq!(
        act_steps[3]["pre_observation_id"].as_str(),
        Some(obs2_id.as_str()),
        "act #4 must consume fresh obs2 from act #3: {}",
        act_steps[3]
    );
    assert!(act_steps[3].get("post_observation_id").is_none());

    let batch_step = steps
        .iter()
        .find(|s| s["method"] == "batch")
        .expect("batch step recorded");
    assert_eq!(
        batch_step["post_observation_id"].as_str(),
        Some(batch_post_obs_id.as_str())
    );
}
