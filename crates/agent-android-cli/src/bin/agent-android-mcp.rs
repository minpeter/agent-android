//! Dedicated `agent-android-mcp` stdio & hardened loopback HTTP `/mcp` server binary.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;

use agent_android_core::{
    AndroidClient, ApprovalPolicyMode, LOCK_POLICY_ENV, LockPolicy, TrajectoryConfig,
    default_ipc_endpoint, register_active_agent_pids_in_dir, unregister_active_agent_pids_in_dir,
};
use agent_android_mcp::{
    McpServer, SchemaProfile, ToolProfile, cached_compiled_tool_catalog, filter_tools,
    serve_http_mcp_with_options, validate_catalog,
};

#[allow(dead_code)]
#[path = "../config_file.rs"]
mod config_file;
use anyhow::Result;
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "agent-android-mcp",
    version,
    about = "Zero-Python Rust MCP stdio & loopback HTTP server for physical Android automation."
)]
struct McpCli {
    /// Explicitly authorize mutating device control (default: read-only).
    #[arg(long, env = "AGENT_ANDROID_ALLOW_CONTROL")]
    allow_control: bool,

    /// Hard-block financial/banking/wallet/crypto packages without confirm_risky override.
    #[arg(long, env = "AGENT_ANDROID_STRICT_BLOCK")]
    strict_block: bool,

    /// Fail closed with OUT_OF_SCOPE_APP outside this Android package.
    #[arg(long)]
    lock_package: Option<String>,

    /// Validate actions without mutating the device.
    #[arg(long)]
    dry_run: bool,

    /// Run against deterministic in-memory mock backend.
    #[arg(long)]
    mock: bool,

    /// Bypass resident daemon IPC socket and open direct ADB sessions.
    #[arg(long)]
    no_daemon: bool,

    /// Use the pure-Rust serverless Direct ADB transport (TLS 1.3 + SPAKE2 + USB) instead of the `adb` binary.
    #[arg(long, env = "AGENT_ANDROID_DIRECT_ADB")]
    direct_adb: bool,

    /// Target Android serial or host:port.
    #[arg(long, env = "AGENT_ANDROID_SERIAL")]
    serial: Option<String>,

    /// Override private 0700 runtime directory.
    #[arg(long, env = "AGENT_ANDROID_RUNTIME_DIR")]
    runtime_dir: Option<PathBuf>,

    /// Unheld control-lock admission policy: `strict` (default, require explicit lock), `auto` (sliding lease), or `advisory`.
    #[arg(long, env = LOCK_POLICY_ENV)]
    lock_policy: Option<String>,

    /// Opt-in directory for lock-scoped ultimate trajectory & artifact capture (disabled by default;
    /// requires this explicit flag or BOTH AGENT_ANDROID_TRAJECTORY_CAPTURE=1 and AGENT_ANDROID_TRAJECTORY_DIR).
    #[arg(long)]
    trajectory_dir: Option<PathBuf>,

    /// MCP tool name prefix (default: android_; pass phone_ for single-device parity).
    #[arg(long, default_value = "android_")]
    tool_prefix: String,

    /// Optional comma-separated subset of MCP tools to expose.
    #[arg(long, env = "AGENT_ANDROID_MCP_TOOLS")]
    tools: Option<String>,

    /// JSON Schema profile for tools/list: strict_mcp, openai, anthropic, gemini (default), deepseek, openapi.
    #[arg(long, default_value = "gemini", env = "AGENT_ANDROID_SCHEMA_PROFILE")]
    schema_profile: String,

    /// Tool profile for tools/list: full (all 41 tools, default) or compact (5 tools: observe, act, wait, script, status).
    #[arg(long, default_value = "full", env = "AGENT_ANDROID_MCP_PROFILE")]
    profile: String,

    /// Print the validated MCP tools/list catalog as JSON and exit (zero device I/O).
    #[arg(long)]
    print_tools: bool,

    /// Serve hardened loopback-only HTTP /mcp instead of stdio (requires Bearer token).
    #[arg(long)]
    http: bool,

    /// Loopback bind address for --http (default: 127.0.0.1).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port for --http (default: 8765).
    #[arg(long, default_value_t = 8765)]
    port: u16,

    /// Enable opt-in OAuth 2.1 + PKCE S256 endpoints alongside static Bearer auth for --http.
    #[arg(long)]
    enable_oauth: bool,
}

fn try_fast_version_exit() -> bool {
    let mut args = std::env::args_os();
    let Some(_argv0) = args.next() else {
        return false;
    };
    let Some(first) = args.next() else {
        return false;
    };
    if args.next().is_some() {
        return false;
    }
    if first == "--version" || first == "-V" {
        println!("agent-android-mcp {}", env!("CARGO_PKG_VERSION"));
        return true;
    }
    false
}

fn main() -> Result<()> {
    if try_fast_version_exit() {
        return Ok(());
    }

    let args = McpCli::parse();
    let profile = SchemaProfile::parse(&args.schema_profile).map_err(anyhow::Error::msg)?;
    let tool_profile = ToolProfile::parse(&args.profile).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown --profile '{}' (expected full|compact)",
            args.profile
        )
    })?;

    let user_cfg =
        config_file::load_config_at(&config_file::default_config_path()).unwrap_or_default();
    let default_lock_policy = user_cfg.parsed_lock_policy().unwrap_or(LockPolicy::Strict);
    let lock_policy = match args.lock_policy.as_deref() {
        Some(raw) => LockPolicy::parse(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown --lock-policy {:?} (expected auto|strict|advisory)",
                raw
            )
        })?,
        None => LockPolicy::from_env_or(default_lock_policy),
    };
    if tool_profile == ToolProfile::Compact && lock_policy == LockPolicy::Strict {
        anyhow::bail!(
            "--profile compact omits android_control_lock and cannot be combined with --lock-policy strict; use --lock-policy auto or --profile full"
        );
    }

    let filter: Option<Vec<String>> = args.tools.as_ref().map(|s| {
        s.split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect()
    });

    // Pure-synchronous fast-path for `--print-tools` (zero Tokio runtime, zero device/client init).
    if args.print_tools {
        let base = cached_compiled_tool_catalog(
            &args.tool_prefix,
            args.allow_control,
            profile,
            tool_profile,
        );
        let tools = match filter.as_deref() {
            Some(list) if !list.is_empty() => filter_tools(base.tools.clone(), Some(list)),
            _ => base.tools.clone(),
        };
        let violations = validate_catalog(&tools, profile);
        let payload = serde_json::json!({
            "ok": violations.is_empty(),
            "schema_profile": profile.as_str(),
            "tool_profile": tool_profile.as_str(),
            "tool_count": tools.len(),
            "violations": violations,
            "tools": tools,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        if !violations.is_empty() {
            anyhow::bail!(
                "schema validation failed with {} violation(s)",
                violations.len()
            );
        }
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(run_mcp_server(
        args,
        user_cfg,
        profile,
        tool_profile,
        lock_policy,
        filter,
    ))
}

async fn run_mcp_server(
    args: McpCli,
    user_cfg: config_file::UserConfig,
    profile: SchemaProfile,
    tool_profile: ToolProfile,
    lock_policy: LockPolicy,
    filter: Option<Vec<String>>,
) -> Result<()> {
    let is_mock_target = args.mock
        || args
            .serial
            .as_deref()
            .is_some_and(agent_android_core::is_mock_device_id);
    let trajectory_cfg = TrajectoryConfig::resolve_for_target(
        args.trajectory_dir.as_deref(),
        user_cfg.trajectory_capture_enabled(),
        user_cfg.trajectory_dir_path(),
        is_mock_target,
    );
    let client = Arc::new(
        (if args.mock {
            AndroidClient::mock(
                args.allow_control,
                args.strict_block,
                args.dry_run,
                args.lock_package,
                args.runtime_dir.as_deref(),
            )
        } else {
            AndroidClient::adb_with_options(
                args.serial,
                args.allow_control,
                args.strict_block,
                args.dry_run,
                args.lock_package,
                args.runtime_dir.as_deref(),
                args.direct_adb,
            )
        })
        .with_lock_policy(lock_policy)
        .with_trajectory_config(trajectory_cfg.clone(), "mcp")
        .with_trajectory_dual_capture(user_cfg.trajectory_dual_capture_enabled()),
    );

    let has_strict_local_override = args.strict_block
        || args.dry_run
        || args.direct_adb
        || client.policy().strict_block
        || client.policy().dry_run
        || client.policy().lock_package.is_some()
        || client.policy().approval_mode != ApprovalPolicyMode::ConfirmFlag;
    let skip_daemon_for_mock = is_mock_target && trajectory_cfg.is_none();
    let daemon_ep = if args.mock
        || args.no_daemon
        || has_strict_local_override
        || skip_daemon_for_mock
    {
        None
    } else {
        let ep = default_ipc_endpoint(args.runtime_dir.as_deref());
        // If trajectory capture is opted in (via `--trajectory-dir` OR dual env vars) and the
        // running daemon does not have matching trajectory capture enabled, stay in-process so
        // capture is never silently dropped.
        if let Some(wanted_traj) = trajectory_cfg {
            let want_norm = wanted_traj.root_dir.display().to_string();
            let daemon_matches = if agent_android_core::ipc::daemon_is_alive(&ep).await {
                agent_android_core::ipc::call_ipc(&ep, "trajectory_status", serde_json::json!({}))
                    .await
                    .ok()
                    .and_then(|v| v.get("trajectory_capture").cloned())
                    .is_some_and(|st| {
                        st.get("enabled").and_then(serde_json::Value::as_bool) == Some(true)
                            && st.get("root_dir").and_then(serde_json::Value::as_str)
                                == Some(want_norm.as_str())
                    })
            } else {
                false
            };
            if daemon_matches { Some(ep) } else { None }
        } else {
            Some(ep)
        }
    };
    let runtime_dir = client.runtime_dir().to_path_buf();
    let server = Arc::new(
        McpServer::new(client, args.tool_prefix, filter.as_deref(), profile)
            .with_lock_policy(lock_policy)
            .with_tool_profile(tool_profile)
            .with_optional_daemon_endpoint(daemon_ep),
    );

    struct ActiveAgentPidGuard {
        runtime_dir: PathBuf,
        pid: u32,
    }

    impl Drop for ActiveAgentPidGuard {
        fn drop(&mut self) {
            let _ = unregister_active_agent_pids_in_dir(&self.runtime_dir, &[self.pid]);
        }
    }

    let pid = std::process::id();
    let _pid_guard = ActiveAgentPidGuard {
        runtime_dir: runtime_dir.clone(),
        pid,
    };
    if let Err(err) = register_active_agent_pids_in_dir(&runtime_dir, pid) {
        eprintln!("agent-android-mcp: failed to register active agent PID: {err}");
    }

    if args.http {
        serve_http_mcp_with_options(server, &args.host, args.port, args.enable_oauth).await?;
    } else {
        server.run_stdio().await?;
    }
    Ok(())
}
