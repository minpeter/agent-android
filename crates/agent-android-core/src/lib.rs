//! Embeddable async Source-of-Truth crate for `agent-android`.

#![forbid(unsafe_code)]

pub mod anti_self_approval;
pub mod app_graph;
pub mod app_guides;
pub mod approval;
pub mod ax_diff;
pub mod ax_dsl;
pub mod backend;
pub mod bench;
pub mod bench_corpus;
pub mod canvas;
pub mod capabilities;
pub mod control_lock;
pub mod doctor;
pub mod driver;
pub mod error;
pub mod estop;
pub mod eval;
pub mod fleet;
pub mod flow;
pub mod html_report;
pub mod ipc;
pub mod journal;
pub mod ner;
pub mod policy;
pub mod privacy;
pub mod push_approval;
pub mod qa_harness;
pub mod quarantine;
pub mod ref_stabilizer;
pub mod runtime_paths;
pub mod scripting;
pub mod secrets;
pub mod security_binding;
pub mod selector;
pub mod service;
pub mod sqlite_reader;
pub mod state_journal;
pub mod steering;
pub mod trajectory;
pub mod vlm;
pub mod webview_cdp;
pub mod whisper_pool;

pub use agent_android_protocol::LogcatFilter;
pub use agent_android_vision::{
    CANONICAL_MOBILE_ICON_PROMPTS, GlimpseElement, GlimpseOptions, GlimpseResult, GlimpseTarget,
    GlimpseTransform, InlineImageBlock, PointSnapResult, RegionCrop, SiglipIconMatcher,
    SiglipMatch, SiglipModelSpec, SiglipRuntimeStatus, SiglipVisionEmbedder, SoftKeyboardDetection,
    SomBadgePlacement, SomBadgeStyle, SomFilterMode, SpinnerMotionRegion, SpinnerMotionReport,
    VisionModelTier, WidgetKind, WidgetStateEnrichment, classify_icons_siglip2,
    detect_soft_keyboard, detect_spinner_motion, detect_widget_states, render_glimpse_png,
    siglip2_int8_model_spec, siglip2_status, snap_point_to_element, vision_models_for_tier,
};
pub use anti_self_approval::{
    ACTIVE_AGENT_PIDS_FILENAME, AGENT_ANCESTOR_PATTERNS, AGENT_ENV_MARKERS,
    AGENT_STOP_CONFIRMATION_REQUIRED_CODE, AgentCallerDetection, DANGEROUSLY_ALLOW_AGENT_STOP_FLAG,
    LineageVerdict, build_agent_stop_confirmation_error, build_agent_stop_reason_required_error,
    check_ancestor_cmdlines, check_env_for_agent_markers, detect_agent_caller,
    detect_agent_caller_from_inputs, evaluate_lineage_from_inputs, has_controlling_tty,
    load_active_agent_pids_in_dir, parse_ps_ppid_command, parse_ps_table, parse_windows_cim_line,
    parse_windows_cim_table, read_parent_pid, read_process_comm, read_process_session_id,
    register_active_agent_pids_in_dir, unregister_active_agent_pids_in_dir,
    verify_current_process_not_agent_descendant,
    verify_current_process_not_agent_descendant_in_dir, verify_pid_not_in_active_agent_pids,
    walk_ancestor_table,
};
pub use app_graph::{
    AppGraph, AppGraphEdge, AppGraphLoadReport, AppGraphNode, AppGraphRecord, AppGraphStore,
    MemoryEntry, MemoryLoadReport, MemoryStore, ProceduralMemory, RecalledMemory,
    ScreenFingerprint,
};
pub use app_guides::{AppGuide, list_app_guides, lookup_app_guide};
pub use approval::{
    APPROVAL_DISABLE_KEYCHAIN_SEAL_ENV, APPROVAL_HMAC_KEY_FILENAME, APPROVALS_FILENAME,
    ApprovalBinding, ApprovalBroker, ApprovalCard, ApprovalCardStatus, ApprovalDecisionKind,
    ApprovalOutcome, ApprovalReceipt, DEFAULT_APPROVAL_TTL_SECS,
    DEFAULT_PASSKEY_CHALLENGE_TTL_SECS, Es256SignatureVerifier, FailClosedEs256Verifier,
    MAX_CARD_APPROVE_GRANT_TTL_SECS, P256Es256Verifier, PasskeyAssertion, PasskeyChallenge,
    PasskeyCredential, PasskeyVerificationReceipt, canonical_json_bytes, sha256_canonical_args,
    verify_webauthn_es256_assertion,
};
pub use ax_diff::{AxTreeDiff, DiffMode, diff_ax_dsl_snapshots};
pub use ax_dsl::{
    AxDslHeader, AxDslLine, AxDslOptions, AxDslSnapshot, ReadTreeOptions, render_ax_dsl,
    render_ui_elements_dsl, truncate_lines_80_20,
};
pub use backend::{
    AdbBackend, AndroidBackend, AxSemanticElement, HelperCircuitBreaker, MOCK_DEVICE_SERIAL,
    MockAndroidBackend, TypeTextOptions, build_ax_semantic_elements, classify_transport_error,
    detect_am_start_error, is_helper_trippable_error, is_valid_android_component,
    is_watchdog_exit_error, normalize_readback_text, normalize_uri_scheme,
    parse_webview_cdp_targets_json, readback_matches_expected, readback_matches_masked_password,
    resolve_app_alias,
};
pub use bench::{
    BenchEvalFixture, BenchEvalSummary, LatencyGateResult, LatencyStats, SafetyBenchReport,
    SafetyScenarioResult, SuiteEvalFixture, builtin_eval_corpus, builtin_eval_fixtures,
    check_latency_regression, compute_latency_stats, eval_suite_fixtures, eval_suite_to_junit,
    eval_summary_to_junit, evaluate_corpus_against_snapshot, format_bench_summary_markdown,
    format_eval_suite_markdown, format_latency_gate_json, format_latency_gate_markdown,
    run_builtin_eval_corpus, run_eval_suite, run_safety_bench, safety_bench_to_junit,
};
pub use bench_corpus::{
    AospTaskSetupSpec, BenchCategory, BenchRunMode, CategoryBreakdown, CorpusReport, CorpusTask,
    LiveCategoryMetrics, LiveCorpusDriver, LiveCorpusReport, LiveCorpusRunner, LiveTaskOutcome,
    build_116_task_corpus, live_corpus_report_to_junit_xml, run_116_task_corpus_offline,
};
pub use canvas::{
    CANVAS_SCHEMA_VERSION, CanvasActReport, CanvasActRequest, CanvasActionItem, CanvasActionResult,
    CanvasDeviceSpec, CanvasDeviceStatus, CanvasElement, CanvasLayoutInfo, CanvasLayoutMode,
    CanvasObservation, CanvasObserveOptions, CanvasOrchestrator, CanvasPlatform, CanvasRect,
    CanvasRef, CanvasRefTarget, CanvasStatusReport, CanvasTile, CanvasTileRect, CanvasTileStatus,
    DEFAULT_CANVAS_HEADER_PX, DEFAULT_CANVAS_MAX_CONCURRENCY, DEFAULT_CANVAS_PADDING_PX,
    DEFAULT_CANVAS_TILE_MAX_DIM, DEFAULT_CANVAS_TIMEOUT_MS, LUCY_VD_EVENT_SCHEMA,
    LucyVdCanvasEvent, compute_canvas_layout, parse_canvas_device_specs, parse_element_number,
    project_bounds_to_canvas, render_canvas_composite_image, render_canvas_composite_png,
    resolve_device_target, scale_tile_dimensions, validate_canvas_alias, validate_canvas_device_id,
};
pub use capabilities::{
    ActionCapability, CapabilitiesConfig, CapabilityDecision, PackageCapabilityRule, TaintEvent,
    TaintLabel, TaintPolicyDecision, TaintTracker as FidesTaintTracker, classify_observation_taint,
    evaluate_taint_policy, parse_capabilities_toml,
};
pub use control_lock::{
    AUTO_LOCK_TTL_ENV, AdmitOutcome, AutoAdmitRequest, CliSessionIdentity, ControlLock,
    ControlLockResponse, ControlLockWaitResponse, DEFAULT_AUTO_CONTROL_TTL, DEFAULT_AUTO_READ_TTL,
    DEFAULT_TTL, DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT, HumanAutoYieldOutcome,
    HumanAutoYieldPolicy, HumanInputEvent, HumanInputEventKind, HumanYieldState, KeepAwakeManager,
    LOCK_POLICY_ENV, LeaseKind, LeaseMode, LockConflictDiagnostic, LockOpClass, LockPolicy,
    MAX_AUTO_LEASE_LIFETIME, MAX_AUTO_LOCK_TTL, MAX_TTL, MAX_WAIT_TIMEOUT, MIN_AUTO_LOCK_TTL,
    ProcessIdentity, PublicLease, PublicReadLease, ReadLeaseResponse, SESSION_ENV, WaitLockOptions,
    current_process_identity, diagnose_display0_modal_escaped, diagnose_human_app_conflict,
    is_process_dead, process_start_ticks, resolve_anchor_process_for_pid,
    resolve_cli_session_identity, resolve_cli_session_identity_with_inputs, resolve_session_key,
    sanitize_serial_for_path, verify_cli_proc_owner_for_peer,
};
pub use doctor::{
    AdbPathAudit, OemDiagnostics, OemFamily, OemFinding, OemProbeSnapshot, UsbAccessReport,
    UsbDeviceAccessEntry, audit_adb_path_collisions, check_usb_access, diagnose_oem_restrictions,
    enrich_doctor_payload, probe_device_oem_diagnostics,
};
pub use driver::{
    ANDROID_DRIVER_ACTIONS, AndroidDriver, DeviceDriver, DevicePlatform, DriverCapabilities,
    DriverObservation, DriverRegistry,
};
pub use error::{
    CoreError, CoreResult, EXIT_FAILED, EXIT_OK, EXIT_POLICY, EXIT_UNKNOWN, EXIT_WAIT_TIMEOUT,
    Outcome, is_ambiguous_protocol_error, is_policy_error_code,
};
pub use estop::{ESTOP_KILL_SWITCH_ENV, EstopController, EstopRecord};
pub use eval::{
    DeviceFileProbe, EvalSnapshot, EvalSuiteKind, EvalSuiteReport, EvalSuiteTaskResult, EvalTruth,
    Postcondition, RequiredEvalProbes, TaskAssertion, TaskEvalReport, TaskEvalSpec,
    collect_required_probes, collect_required_settings, content_query_key, evaluate_postcondition,
    evaluate_postcondition_3val, evaluate_task, validate_content_provider_uri,
    validate_device_eval_path, validate_postcondition_safety,
};
pub use fleet::{
    DeviceFailoverState, FederatedDeviceTarget, FederatedHost, FleetConfig, FleetDeviceOutcome,
    FleetFailoverTracker, FleetFederationConfig, FleetReport, WanRelayTransportDescriptor,
    fleet_report_to_junit, fleet_report_to_junit_xml, parse_fleet_toml, run_fleet_parallel,
    run_fleet_with_registry,
};
pub use flow::{
    FlowCommand, FlowEngineConfig, FlowParseOptions, FlowRunOptions, FlowRunReport, FlowSpec,
    FlowStepOutcome, FlowTarget, HealTier, JunitFailure, JunitSuite, JunitTestCase,
    MAX_FLOW_REPEAT_TIMES, MAX_FLOW_RETRIES, MAX_FLOW_RUN_DEPTH, MacroDivergence, MacroRecorder,
    MacroRecording, MacroReplayReport, MacroReplayer, MacroStep, RelativeBbox, SemanticLocator,
    SemanticLocatorCache, StepDivergence, TrajectoryCompileFormat, TrajectoryCompileOptions,
    TrajectoryCompileReport, compile_trajectory_to_maestro_yaml, compile_trajectory_to_quickjs,
    escape_xml, execute_flow, execute_flow_with_config, flow_report_to_junit, is_healable_error,
    load_trajectory_steps, parse_coord_axis, parse_flow_file, parse_flow_str,
    parse_flow_str_with_env, render_junit_xml, resolve_healed_element, resolve_point_coords,
};
pub use html_report::{
    SessionReplayOptions, SessionTokenSummary, build_otel_trace_json, escape_html,
    render_diagnose_html, render_session_replay_html, render_timeline_html,
};
pub use ipc::{
    DEFAULT_IPC_TIMEOUT_SECS, OPERATOR_UID_ENV, PeerCredentials, RpcDispatcher, RpcRequest,
    RpcResponse, SOCKET_ENV_VAR, call_ipc, call_ipc_with_timeout, daemon_is_alive,
    default_ipc_endpoint, is_daemon_unreachable, is_peer_authorized_for_operator_uid,
    operator_uid_from_env, recommended_ipc_timeout, serve_ipc, serve_ipc_until,
};
#[cfg(unix)]
pub use ipc::{serve_ipc_until_with_operator_uid, serve_ipc_with_operator_uid};
pub use journal::{
    DEFAULT_JOURNAL_CAPACITY, ExecutionJournal, JournalEntry, JournalRecordExtras, TaintState,
    TaintTracker,
};
pub use ner::{
    NER_BIO_LABELS, WordPieceToken, WordPieceTokenizer, decode_bio_ner_spans, detect_ner_spans,
    detect_ner_spans_from_logits, detect_ner_spans_hybrid, load_wordpiece_vocab_file,
};
pub use policy::{
    APPROVAL_MODE_ENV_VAR, ApprovalPolicyMode, BLOCKED_PACKAGES_ENV_VAR, BlockedAppTapGuard,
    CONTROL_ENV_VAR, ControlPolicy, DEFAULT_BLOCKED_PACKAGE_PREFIXES, DEFAULT_BLOCKED_URI_SCHEMES,
    DEFAULT_SENSITIVE_APP_NAMES, HIDDEN_KEYPAD_MIN_DIGITS, HiddenKeypadDetection, RequestIdEntry,
    RequestIdState, RiskAssessment, RiskCategory, RiskLevel, RiskyActionGateOutcome,
    STRICT_BLOCK_ENV_VAR, TapRisk, blocked_packages_from_env, detect_hidden_secure_keypad,
    evaluate_risky_action_gate, evaluate_risky_action_gate_at, inspect_hidden_secure_keypad,
    inspect_tap_risk, inspect_tap_risk_with_packages, is_safe_label, match_financial_action_label,
    match_irreversible_destructive_label, match_risky_label, sensitive_packages_by_area,
};
pub use privacy::{
    PRIVACY_MODE_ENV, PiiCategory, PiiSpan, PseudonymStore, RedactionMode, detect_pii_spans,
    iban_valid, is_credential_context, korean_rrn_valid, luhn_valid, normalize_for_matching,
    privacy_mode_env_enabled, redact_ax_nodes, redact_elements_and_collect_bounds, redact_text,
    redact_toasts,
};
pub use push_approval::{
    APPROVE_MIRROR_TOKEN_ENV, APPROVE_PUBLIC_URL_ENV, DEFAULT_PUSH_TIMEOUT_SECS,
    PUSH_DEVICE_KEY_ENV, PUSH_PROVIDER_ENV, PUSH_TOKEN_ENV, PUSH_URL_ENV, PushApprovalConfig,
    PushApprovalNotifier, PushHttpRequest, PushHttpResponse, PushHttpTransport, PushProviderKind,
    RustlsPushHttpTransport, compute_webhook_hmac_sha256, sanitize_push_text,
    verify_webhook_hmac_sha256,
};
pub use qa_harness::{
    QaCheckResult, QaCheckStatus, QaSummary, run_qa_postconditions, run_qa_read_only,
};
pub use quarantine::{HIDInputQuarantine, QuarantineRecord};
pub use ref_stabilizer::{
    RowAnchorRef, SpatialRefStabilizer, StabilizeSummary, compute_ax_sibling_context_hash,
    compute_ui_sibling_context_hash, resolve_row_anchor, stabilize_element_refs_4pass,
};
pub use runtime_paths::{
    DEFAULT_RUNTIME_ARTIFACT_MAX_BYTES, DEFAULT_RUNTIME_ARTIFACT_MAX_FILES, EvictionReport,
    MANAGED_ARTIFACT_SUBDIRS, RUNTIME_ARTIFACT_MAX_BYTES_ENV, RUNTIME_ARTIFACT_MAX_FILES_ENV,
    RUNTIME_DIR_ENV, ensure_private_dir, evict_runtime_artifact_dir, read_private_bytes,
    register_runtime_dir, resolve_runtime_dir, runtime_artifact_limits, validate_mcp_output_path,
    write_private_bytes, write_private_bytes_with_runtime,
};
#[cfg(feature = "scripting")]
pub use scripting::StickyReplSession;
pub use scripting::{
    DEFAULT_SCRIPT_CPU_SLICE_MS, DEFAULT_SCRIPT_MAX_CPU_MS, DEFAULT_SCRIPT_MAX_HOST_CALLS,
    DEFAULT_SCRIPT_MAX_MEMORY_BYTES, DEFAULT_SCRIPT_MAX_STACK_BYTES,
    DEFAULT_STICKY_REPL_IDLE_TTL_SECS, DEFAULT_STICKY_REPL_MEMORY_BYTES, SavedScript,
    ScriptRunOptions, ScriptRunResult, ScriptSandboxConfig, StickyReplConfig, StickyReplSnapshot,
    StickyReplTurnOptions, StickyReplTurnResult, StickyReplWipeReason, builtin_scripts,
    find_script, list_scripts, run_script,
};
pub use secrets::{
    CliVaultSecretProvider, CompositeSecretProvider, EnvSecretProvider, FdSecretProvider,
    InMemorySecretProvider, OsKeychainSecretProvider, SecretAccessScope, SecretAuditMetadata,
    SecretBindingRule, SecretBindingsPolicy, SecretHandle, SecretProvider, TargetFieldMetadata,
    ZeroizingSecret, parse_fd_secret_handle, validate_secret_alias,
};
pub use security_binding::{
    ActionClass, DEFAULT_EPHEMERAL_SCRUB_TTL_SECS, EphemeralSecretScrubber, ScreenApprovalBinding,
    ScreenContextSnapshot, TargetGeometry, compute_screen_dhash, dhash_hamming_distance,
};
pub use selector::{SelectorQuery, fuzzy_text_similarity, normalize_selector_text};
pub use service::{
    AndroidAction, AndroidClient, FillSecretRequest, FindVisualOptions, ObserveOptions,
    StrokePoint, StrokeSpec, WaitAuthOptions, WaitAuthVisualOptions, WaitOptions, WaitReadyOptions,
    adaptive_swipe_duration, format_human, pick_unoccluded_tap_point,
};
pub use sqlite_reader::{
    ParsedSelectQuery, SqliteQueryResult, SqliteValue, query_sqlite_bytes, query_sqlite_file,
    validate_readonly_select_sql,
};
pub use state_journal::{
    DeviceSettingsSnapshot, PauseRecord, SettingsJournal, clear_pause_record, load_pause_record,
    save_pause_record, zen_mode_to_dnd_name,
};
pub use steering::{SteeringMessage, SteeringQueue, TakeoverObservationGuard};
pub use trajectory::{
    AgentTranscriptTurn, AttachTranscriptReport, AttachedTranscriptRecord, ClaudeHookPayload,
    DEFAULT_TRAJECTORY_MAX_SESSIONS, DEFAULT_TRAJECTORY_MAX_TOTAL_BYTES, MCP_META_PARAM_KEY,
    STITCHED_SCHEMA_VERSION, StepRecordInput, StepToken, StitchedTrajectory,
    TRAJECTORY_CALL_CONTEXT, TRAJECTORY_CALL_META, TRAJECTORY_CAPTURE_ENV, TRAJECTORY_DIR_ENV,
    TRAJECTORY_MAX_SESSIONS_ENV, TRAJECTORY_MAX_TOTAL_BYTES_ENV, TRAJECTORY_SCHEMA_VERSION,
    TRAJECTORY_TRACE_ID_ENV, TrajectoryAnnotationUpdate, TrajectoryAnnotations,
    TrajectoryArtifactRef, TrajectoryCallContext, TrajectoryCallMeta, TrajectoryCollector,
    TrajectoryConfig, TrajectoryEnableSource, TrajectoryEnvironment, TrajectoryGcReport,
    TrajectoryLockInfo, TrajectoryLockSnapshot, TrajectoryManifest, TrajectorySessionSummary,
    TrajectoryStatus, TrajectoryStep, TrajectorySummary, TranscriptToolCall,
    annotate_trajectory_session, attach_agent_transcript, attach_agent_transcript_with_fallbacks,
    current_call_context, current_call_meta, image_dimensions_from_bytes,
    inspect_local_trajectory_status, is_mock_device_id, is_strict_true, list_trajectory_sessions,
    parse_claude_hook_stdin, prune_trajectory_sessions, redact_trajectory_step,
    redact_trajectory_text, redact_trajectory_value, resolve_session_dir,
    resolve_session_dir_for_hook, sanitize_request_for_trajectory,
    sanitize_response_for_trajectory, take_mcp_meta, trajectory_retention_limits,
};
pub use vlm::{
    CachedVlmResponse, GroundedAction, GroundedActionKind, GroundingElement, VLM_ALLOW_ENV,
    VLM_API_KEY_ENV, VLM_BASE_URL_ENV, VLM_CACHE_MAX_ENTRIES_ENV, VLM_CACHE_TTL_ENV,
    VLM_COORD_MODE_ENV, VLM_MODEL_ENV, VLM_PROVIDER_ENV, VLM_TIMEOUT_ENV, VisualAssertResult,
    VisualGroundResult, VisualQueryResult, VlmCacheKey, VlmCacheStats, VlmCallContext, VlmConfig,
    VlmCoordMode, VlmProvider, VlmResponseCache, call_vlm_visual_assert, call_vlm_visual_ground,
    call_vlm_visual_query, global_vlm_cache, parse_grounded_action,
    parse_grounded_action_with_coord_mode, prepare_redacted_vlm_jpeg, validate_vlm_ready,
};
pub use webview_cdp::{
    CdpTarget, DEFAULT_SENSITIVE_URL_MARKERS, DevToolsSocketKind, DevToolsUnixSocket,
    WebViewCdpContext, WebViewCdpPolicy, extract_cdp_ax_elements, extract_cdp_dom_elements,
    parse_cdp_targets, parse_devtools_unix_sockets,
};
pub use whisper_pool::{
    WHISPER_NO_SERVER_ENV, WHISPER_SERVER_BIN_ENV, WHISPER_SERVER_URL_ENV,
    discover_whisper_server_bin, discover_whisper_server_url, is_loopback_whisper_url,
    parse_whisper_http_endpoint, post_whisper_inference, resident_whisper_server_disabled,
    shutdown_resident_whisper_servers, transcribe_wav_with_pool,
};
