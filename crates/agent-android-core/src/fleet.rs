//! Bounded-concurrency multi-device parallel fleet orchestrator (`status` / `qa` / `flow`)
//! with aggregate JSON & JUnit XML reporting.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use agent_android_protocol::{
    AndroidUserId, HotplugBackoffPolicy, HotplugEvent, HotplugSupervisor, RemoteHostEndpoint,
    TailnetPeerConfig, TransportKind,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::driver::{DeviceDriver, DriverRegistry};
use crate::error::{CoreError, CoreResult};
use crate::flow::{JunitFailure, JunitSuite, JunitTestCase, render_junit_xml};

/// Configuration for running an operation across a fleet of Android devices in parallel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetConfig {
    pub serials: Vec<String>,
    pub max_concurrency: usize,
    pub fail_fast: bool,
}

impl Default for FleetConfig {
    fn default() -> Self {
        Self {
            serials: Vec::new(),
            max_concurrency: 4,
            fail_fast: false,
        }
    }
}

/// Per-device execution outcome inside a [`FleetReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetDeviceOutcome {
    pub serial: String,
    pub ok: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregate multi-device execution summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetReport {
    pub ok: bool,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub duration_ms: u64,
    pub devices: Vec<FleetDeviceOutcome>,
}

async fn run_fleet_items<T, F, Fut>(
    items: Vec<(String, CoreResult<T>)>,
    max_concurrency: usize,
    fail_fast: bool,
    f: F,
) -> FleetReport
where
    T: Send + 'static,
    F: Fn(T) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = CoreResult<Value>> + Send + 'static,
{
    let fleet_started = Instant::now();
    if items.is_empty() {
        return FleetReport {
            ok: true,
            total: 0,
            passed: 0,
            failed: 0,
            duration_ms: 0,
            devices: Vec::new(),
        };
    }

    let total = items.len();
    let serials: Vec<String> = items.iter().map(|(s, _)| s.clone()).collect();
    let concurrency = max_concurrency.max(1);
    let sem = Arc::new(Semaphore::new(concurrency));
    let aborted = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(f);

    let mut join_set: JoinSet<(usize, FleetDeviceOutcome)> = JoinSet::new();

    for (idx, (serial_owned, item_res)) in items.into_iter().enumerate() {
        let sem = Arc::clone(&sem);
        let aborted = Arc::clone(&aborted);
        let runner = Arc::clone(&runner);

        join_set.spawn(async move {
            if aborted.load(Ordering::Acquire) {
                return (
                    idx,
                    FleetDeviceOutcome {
                        serial: serial_owned,
                        ok: false,
                        duration_ms: 0,
                        result: None,
                        error: Some("Aborted due to fail_fast on peer device.".into()),
                    },
                );
            }

            let Ok(_permit) = sem.acquire_owned().await else {
                return (
                    idx,
                    FleetDeviceOutcome {
                        serial: serial_owned,
                        ok: false,
                        duration_ms: 0,
                        result: None,
                        error: Some("Fleet semaphore closed unexpectedly.".into()),
                    },
                );
            };

            if aborted.load(Ordering::Acquire) {
                return (
                    idx,
                    FleetDeviceOutcome {
                        serial: serial_owned,
                        ok: false,
                        duration_ms: 0,
                        result: None,
                        error: Some("Aborted due to fail_fast on peer device.".into()),
                    },
                );
            }

            let dev_started = Instant::now();
            let res = match item_res {
                Ok(item) => runner(item).await,
                Err(err) => Err(err),
            };
            let duration_ms = dev_started.elapsed().as_millis() as u64;
            let outcome = match res {
                Ok(val) => FleetDeviceOutcome {
                    serial: serial_owned,
                    ok: true,
                    duration_ms,
                    result: Some(val),
                    error: None,
                },
                Err(err) => FleetDeviceOutcome {
                    serial: serial_owned,
                    ok: false,
                    duration_ms,
                    result: None,
                    error: Some(format!("{}: {err}", err.code())),
                },
            };
            (idx, outcome)
        });
    }

    let mut slots: Vec<Option<FleetDeviceOutcome>> = vec![None; total];
    while let Some(joined) = join_set.join_next().await {
        if let Ok((idx, outcome)) = joined {
            let failed = !outcome.ok;
            slots[idx] = Some(outcome);
            if failed && fail_fast {
                aborted.store(true, Ordering::SeqCst);
                join_set.abort_all();
            }
        }
    }

    let devices: Vec<FleetDeviceOutcome> = slots
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.unwrap_or_else(|| FleetDeviceOutcome {
                serial: serials[idx].clone(),
                ok: false,
                duration_ms: 0,
                result: None,
                error: Some("Aborted due to fail_fast on peer device.".into()),
            })
        })
        .collect();

    let passed = devices.iter().filter(|d| d.ok).count();
    let failed = total.saturating_sub(passed);
    FleetReport {
        ok: failed == 0,
        total,
        passed,
        failed,
        duration_ms: fleet_started.elapsed().as_millis() as u64,
        devices,
    }
}

/// Execute `f(serial)` concurrently across `cfg.serials` with concurrency bounded by
/// `cfg.max_concurrency` (`tokio::sync::Semaphore` + `tokio::task::JoinSet`).
///
/// Preserves the input `cfg.serials` ordering in `FleetReport.devices`. When `cfg.fail_fast`
/// is `true`, the first device failure triggers cancellation/skipping of remaining devices.
pub async fn run_fleet_parallel<F, Fut>(cfg: FleetConfig, f: F) -> FleetReport
where
    F: Fn(String) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = CoreResult<Value>> + Send + 'static,
{
    let items: Vec<(String, CoreResult<String>)> = cfg
        .serials
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|s| (s.clone(), Ok(s)))
        .collect();
    run_fleet_items(items, cfg.max_concurrency, cfg.fail_fast, f).await
}

/// Execute `f(driver)` concurrently across drivers resolved from `registry`.
///
/// When `cfg.serials` is non-empty, each serial is resolved via [`DriverRegistry::resolve`]
/// (unresolved serials fail closed with `DEVICE_NOT_FOUND` / `MULTIPLE_DEVICES` inside their
/// `FleetDeviceOutcome`). When `cfg.serials` is empty, dispatches across every driver currently
/// registered in `registry.list()`.
pub async fn run_fleet_with_registry<F, Fut>(
    registry: &DriverRegistry,
    cfg: FleetConfig,
    f: F,
) -> FleetReport
where
    F: Fn(Arc<dyn DeviceDriver>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = CoreResult<Value>> + Send + 'static,
{
    let serials: Vec<String> = cfg
        .serials
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let items: Vec<(String, CoreResult<Arc<dyn DeviceDriver>>)> = if serials.is_empty() {
        registry
            .list()
            .iter()
            .map(|drv| {
                let label = drv
                    .serial()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| drv.platform().as_str().to_string());
                (label, Ok(Arc::clone(drv)))
            })
            .collect()
    } else {
        serials
            .into_iter()
            .map(|s| {
                let res = registry.resolve(Some(&s));
                (s, res)
            })
            .collect()
    };
    run_fleet_items(items, cfg.max_concurrency, cfg.fail_fast, f).await
}

/// Convert a [`FleetReport`] into a [`JunitSuite`] (one test case per device serial).
pub fn fleet_report_to_junit(report: &FleetReport, suite_name: &str) -> JunitSuite {
    let cases = report
        .devices
        .iter()
        .map(|d| JunitTestCase {
            name: d.serial.clone(),
            classname: suite_name.to_string(),
            time_secs: d.duration_ms as f64 / 1000.0,
            failure: d.error.as_ref().map(|err| JunitFailure {
                message: err.clone(),
                failure_type: "FleetDeviceError".into(),
                details: None,
            }),
            skipped: None,
            system_out: d.result.as_ref().map(|v| v.to_string()),
        })
        .collect();
    JunitSuite::from_cases(suite_name, cases)
}

/// Render a [`FleetReport`] directly as a JUnit XML document string.
pub fn fleet_report_to_junit_xml(report: &FleetReport, suite_name: &str) -> String {
    let suite = fleet_report_to_junit(report, suite_name);
    render_junit_xml(&suite)
}

// ---------------------------------------------------------------------------
// Cross-host `fleet.toml` federation, `--user <id>` binding, USB<->Wi-Fi
// failover tracking, and `wan_relay` E2EE transport descriptors
// ---------------------------------------------------------------------------

/// E2EE WAN relay / Tailnet peer transport descriptor attached to a [`FederatedHost`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WanRelayTransportDescriptor {
    pub relay_url: String,
    pub peer_public_key_b64: String,
    #[serde(default = "default_true_flag")]
    pub allow_tailnet_plaintext: bool,
}

const fn default_true_flag() -> bool {
    true
}

impl WanRelayTransportDescriptor {
    /// Validate relay URL TLS policy and pinned X25519 peer public key.
    pub fn validate(&self, host_name: &str, host_endpoint: &str) -> CoreResult<RemoteHostEndpoint> {
        let peer_cfg = TailnetPeerConfig {
            peer_name: host_name.to_string(),
            endpoint: host_endpoint.to_string(),
            peer_public_key_b64: self.peer_public_key_b64.clone(),
            allow_tailnet_plaintext: self.allow_tailnet_plaintext,
            relay_url: Some(self.relay_url.clone()),
        };
        let (ep, _) = peer_cfg.validate()?;
        Ok(ep)
    }
}

/// Federated host entry declared in `fleet.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FederatedHost {
    pub name: String,
    pub endpoint: String,
    #[serde(default = "default_host_concurrency")]
    pub max_concurrency: usize,
    #[serde(default)]
    pub allow_tailnet_plaintext: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wan_relay: Option<WanRelayTransportDescriptor>,
    #[serde(default)]
    pub tags: Vec<String>,
}

const fn default_host_concurrency() -> usize {
    4
}

impl FederatedHost {
    /// Validate host endpoint (enforcing TLS for non-loopback/non-tailnet WAN URLs)
    /// and any configured `wan_relay` E2EE descriptor.
    pub fn validate(&self) -> CoreResult<RemoteHostEndpoint> {
        if self.name.trim().is_empty() {
            return Err(CoreError::coded(
                "INVALID_FLEET_TOML",
                "Federated host `name` must not be empty.",
            ));
        }
        if let Some(ref relay) = self.wan_relay {
            relay.validate(&self.name, &self.endpoint)
        } else {
            Ok(RemoteHostEndpoint::parse_and_validate(
                &self.endpoint,
                self.allow_tailnet_plaintext,
            )?)
        }
    }
}

/// Per-device target entry declared in `fleet.toml` with optional Work Profile `--user <id>`
/// isolation and USB <-> Wi-Fi failover endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FederatedDeviceTarget {
    pub id: String,
    pub host: String,
    pub serial: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wifi_fallback: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<u32>,
    #[serde(default)]
    pub tags: Vec<String>,
}

impl FederatedDeviceTarget {
    /// Validate and return the bound Android Work Profile / Private Space [`AndroidUserId`].
    pub fn android_user_id(&self) -> CoreResult<Option<AndroidUserId>> {
        match self.user_id {
            Some(uid) => Ok(Some(AndroidUserId::new(uid)?)),
            None => Ok(None),
        }
    }

    /// Return `["--user", "<id>"]` CLI arguments when a Work Profile / Private Space is bound.
    pub fn user_cli_args(&self) -> CoreResult<Vec<String>> {
        Ok(match self.android_user_id()? {
            Some(uid) => uid.to_cli_args().to_vec(),
            None => Vec::new(),
        })
    }

    /// Seed a [`HotplugSupervisor`] with this target's primary USB/Wi-Fi serial and optional
    /// Wi-Fi fallback endpoint.
    pub fn build_hotplug_supervisor(&self) -> HotplugSupervisor {
        let mut sup = HotplugSupervisor::new(HotplugBackoffPolicy::default());
        if self.serial.contains(':') {
            sup.handle_event(HotplugEvent::WifiAvailable {
                endpoint: self.serial.clone(),
                physical_serial: None,
            });
        } else {
            sup.handle_event(HotplugEvent::UsbAttached {
                serial: self.serial.clone(),
                physical_serial: Some(self.serial.clone()),
            });
        }
        if let Some(ref wifi) = self.wifi_fallback {
            if !wifi.trim().is_empty() {
                sup.handle_event(HotplugEvent::WifiAvailable {
                    endpoint: wifi.trim().to_string(),
                    physical_serial: Some(self.serial.clone()),
                });
            }
        }
        sup
    }
}

/// Snapshot of a federated target's live USB <-> Wi-Fi failover state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceFailoverState {
    pub target_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_serial: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_transport: Option<TransportKind>,
    pub failover_count: u32,
    pub next_retry_backoff_ms: u64,
    pub last_reason: String,
}

/// Thread-safe tracker managing USB <-> Wi-Fi failover state across federated targets.
#[derive(Debug, Default)]
pub struct FleetFailoverTracker {
    entries: Mutex<HashMap<String, (HotplugSupervisor, u32, String)>>,
}

impl FleetFailoverTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_config(cfg: &FleetFederationConfig) -> Self {
        let tracker = Self::new();
        for target in &cfg.targets {
            tracker.register_target(target);
        }
        tracker
    }

    pub fn register_target(&self, target: &FederatedDeviceTarget) {
        let sup = target.build_hotplug_supervisor();
        let mut map = self.entries.lock().unwrap();
        map.insert(target.id.clone(), (sup, 0, "initialized".into()));
    }

    pub fn apply_event(
        &self,
        target_id: &str,
        event: HotplugEvent,
    ) -> CoreResult<DeviceFailoverState> {
        let mut map = self.entries.lock().unwrap();
        let Some((sup, failovers, last_reason)) = map.get_mut(target_id) else {
            return Err(CoreError::coded(
                "FLEET_TARGET_NOT_FOUND",
                format!("Unknown federated target '{target_id}'."),
            ));
        };
        let decision = sup.handle_event(event);
        if decision.switched {
            *failovers = failovers.saturating_add(1);
        }
        *last_reason = decision.reason.clone();
        Ok(DeviceFailoverState {
            target_id: target_id.to_string(),
            active_serial: decision.active_serial,
            active_transport: decision.active_kind,
            failover_count: *failovers,
            next_retry_backoff_ms: decision.next_retry_backoff_ms,
            last_reason: decision.reason,
        })
    }

    pub fn state(&self, target_id: &str) -> Option<DeviceFailoverState> {
        let map = self.entries.lock().unwrap();
        let (sup, failovers, last_reason) = map.get(target_id)?;
        let active = sup.active_endpoint();
        Some(DeviceFailoverState {
            target_id: target_id.to_string(),
            active_serial: active.map(|e| e.serial.clone()),
            active_transport: active.map(|e| e.kind),
            failover_count: *failovers,
            next_retry_backoff_ms: sup.current_backoff_ms(),
            last_reason: last_reason.clone(),
        })
    }
}

/// Complete cross-host federated fleet configuration parsed from `fleet.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetFederationConfig {
    pub max_concurrency: usize,
    pub fail_fast: bool,
    #[serde(default)]
    pub hosts: Vec<FederatedHost>,
    #[serde(default)]
    pub targets: Vec<FederatedDeviceTarget>,
}

impl Default for FleetFederationConfig {
    fn default() -> Self {
        Self {
            max_concurrency: 4,
            fail_fast: false,
            hosts: Vec::new(),
            targets: Vec::new(),
        }
    }
}

impl FleetFederationConfig {
    /// Fail-closed validation of host uniqueness, WAN TLS/E2EE endpoints, target host references,
    /// and `--user <id>` bounds.
    pub fn validate(&self) -> CoreResult<()> {
        let mut host_names = HashSet::new();
        for host in &self.hosts {
            host.validate()?;
            if !host_names.insert(host.name.clone()) {
                return Err(CoreError::coded(
                    "INVALID_FLEET_TOML",
                    format!("Duplicate federated host name '{}'.", host.name),
                ));
            }
        }
        let mut target_ids = HashSet::new();
        for target in &self.targets {
            if target.id.trim().is_empty() || target.serial.trim().is_empty() {
                return Err(CoreError::coded(
                    "INVALID_FLEET_TOML",
                    "Every federated target requires non-empty `id` and `serial`.",
                ));
            }
            if !target_ids.insert(target.id.clone()) {
                return Err(CoreError::coded(
                    "INVALID_FLEET_TOML",
                    format!("Duplicate federated target id '{}'.", target.id),
                ));
            }
            if target.host != "local" && !host_names.contains(&target.host) {
                return Err(CoreError::coded(
                    "INVALID_FLEET_TOML",
                    format!(
                        "Target '{}' references undeclared host '{}'.",
                        target.id, target.host
                    ),
                ));
            }
            let _ = target.android_user_id()?;
        }
        Ok(())
    }

    /// Project this federated configuration into a flat [`FleetConfig`] optionally filtered to one host.
    pub fn to_fleet_config(&self, host_filter: Option<&str>) -> FleetConfig {
        let serials = self
            .targets
            .iter()
            .filter(|t| host_filter.is_none_or(|h| t.host == h))
            .map(|t| t.serial.clone())
            .collect();
        FleetConfig {
            serials,
            max_concurrency: self.max_concurrency.max(1),
            fail_fast: self.fail_fast,
        }
    }
}

fn strip_fleet_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '#' => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_fleet_string(raw: &str, line_no: usize) -> CoreResult<String> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        return Ok(inner.replace("\\\"", "\"").replace("\\\\", "\\"));
    }
    if let Some(inner) = s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Ok(inner.to_string());
    }
    Err(CoreError::coded(
        "INVALID_FLEET_TOML",
        format!("Line {line_no}: expected quoted string, got '{s}'."),
    ))
}

fn parse_fleet_string_array(raw: &str, line_no: usize) -> CoreResult<Vec<String>> {
    let s = raw.trim();
    let Some(inner) = s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) else {
        return Err(CoreError::coded(
            "INVALID_FLEET_TOML",
            format!("Line {line_no}: expected array `[...]`, got '{s}'."),
        ));
    };
    let mut out = Vec::new();
    for part in inner.split(',') {
        let tok = part.trim();
        if !tok.is_empty() {
            out.push(parse_fleet_string(tok, line_no)?);
        }
    }
    Ok(out)
}

fn parse_fleet_bool(raw: &str, line_no: usize) -> CoreResult<bool> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(CoreError::coded(
            "INVALID_FLEET_TOML",
            format!("Line {line_no}: expected bool, got '{other}'."),
        )),
    }
}

/// Parse and validate a cross-host `fleet.toml` federation manifest.
///
/// Supports `[fleet]`, `[[hosts]]` (with `relay_url`, `peer_public_key_b64`, `allow_tailnet_plaintext`),
/// and `[[targets]]` / `[[devices]]` (with `wifi_fallback` and Work Profile `user_id`).
pub fn parse_fleet_toml(input: &str) -> CoreResult<FleetFederationConfig> {
    enum Section {
        Root,
        Host(usize),
        Target(usize),
    }

    let mut cfg = FleetFederationConfig::default();
    let mut section = Section::Root;
    // Pending partial wan_relay fields per host index
    let mut host_relays: HashMap<usize, (Option<String>, Option<String>, bool)> = HashMap::new();

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_fleet_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[[") && line.ends_with("]]") {
            let header = line[2..line.len() - 2].trim();
            match header {
                "hosts" | "host" => {
                    cfg.hosts.push(FederatedHost {
                        name: String::new(),
                        endpoint: String::new(),
                        max_concurrency: 4,
                        allow_tailnet_plaintext: true,
                        wan_relay: None,
                        tags: Vec::new(),
                    });
                    section = Section::Host(cfg.hosts.len() - 1);
                }
                "targets" | "target" | "devices" | "device" => {
                    cfg.targets.push(FederatedDeviceTarget {
                        id: String::new(),
                        host: "local".into(),
                        serial: String::new(),
                        wifi_fallback: None,
                        user_id: None,
                        tags: Vec::new(),
                    });
                    section = Section::Target(cfg.targets.len() - 1);
                }
                other => {
                    return Err(CoreError::coded(
                        "INVALID_FLEET_TOML",
                        format!("Line {line_no}: unknown array table `[[{other}]]`."),
                    ));
                }
            }
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            if header == "fleet" {
                section = Section::Root;
                continue;
            }
            return Err(CoreError::coded(
                "INVALID_FLEET_TOML",
                format!("Line {line_no}: unknown table `[{header}]`."),
            ));
        }

        let Some((k, v)) = line.split_once('=') else {
            return Err(CoreError::coded(
                "INVALID_FLEET_TOML",
                format!("Line {line_no}: expected `key = value`, got '{line}'."),
            ));
        };
        let key = k.trim();
        let val = v.trim();

        match section {
            Section::Root => match key {
                "max_concurrency" => {
                    cfg.max_concurrency = val.parse::<usize>().map_err(|_| {
                        CoreError::coded(
                            "INVALID_FLEET_TOML",
                            format!("Line {line_no}: invalid max_concurrency '{val}'."),
                        )
                    })?;
                }
                "fail_fast" => cfg.fail_fast = parse_fleet_bool(val, line_no)?,
                other => {
                    return Err(CoreError::coded(
                        "INVALID_FLEET_TOML",
                        format!("Line {line_no}: unknown key '{other}' in [fleet]."),
                    ));
                }
            },
            Section::Host(hidx) => {
                let host = &mut cfg.hosts[hidx];
                match key {
                    "name" => host.name = parse_fleet_string(val, line_no)?,
                    "endpoint" => host.endpoint = parse_fleet_string(val, line_no)?,
                    "max_concurrency" => {
                        host.max_concurrency = val.parse::<usize>().map_err(|_| {
                            CoreError::coded(
                                "INVALID_FLEET_TOML",
                                format!("Line {line_no}: invalid host max_concurrency '{val}'."),
                            )
                        })?;
                    }
                    "allow_tailnet_plaintext" => {
                        let b = parse_fleet_bool(val, line_no)?;
                        host.allow_tailnet_plaintext = b;
                        let entry = host_relays.entry(hidx).or_insert((None, None, b));
                        entry.2 = b;
                    }
                    "relay_url" => {
                        let url = parse_fleet_string(val, line_no)?;
                        let entry = host_relays.entry(hidx).or_insert((
                            None,
                            None,
                            host.allow_tailnet_plaintext,
                        ));
                        entry.0 = Some(url);
                    }
                    "peer_public_key_b64" => {
                        let pk = parse_fleet_string(val, line_no)?;
                        let entry = host_relays.entry(hidx).or_insert((
                            None,
                            None,
                            host.allow_tailnet_plaintext,
                        ));
                        entry.1 = Some(pk);
                    }
                    "tags" => host.tags = parse_fleet_string_array(val, line_no)?,
                    other => {
                        return Err(CoreError::coded(
                            "INVALID_FLEET_TOML",
                            format!("Line {line_no}: unknown key '{other}' in [[hosts]]."),
                        ));
                    }
                }
            }
            Section::Target(tidx) => {
                let tgt = &mut cfg.targets[tidx];
                match key {
                    "id" => tgt.id = parse_fleet_string(val, line_no)?,
                    "host" => tgt.host = parse_fleet_string(val, line_no)?,
                    "serial" => tgt.serial = parse_fleet_string(val, line_no)?,
                    "wifi_fallback" => tgt.wifi_fallback = Some(parse_fleet_string(val, line_no)?),
                    "user_id" | "user" => {
                        tgt.user_id = Some(val.parse::<u32>().map_err(|_| {
                            CoreError::coded(
                                "INVALID_FLEET_TOML",
                                format!("Line {line_no}: invalid user_id '{val}'."),
                            )
                        })?);
                    }
                    "tags" => tgt.tags = parse_fleet_string_array(val, line_no)?,
                    other => {
                        return Err(CoreError::coded(
                            "INVALID_FLEET_TOML",
                            format!("Line {line_no}: unknown key '{other}' in [[targets]]."),
                        ));
                    }
                }
            }
        }
    }

    for (hidx, (relay_url, peer_pk, allow_ts)) in host_relays {
        if relay_url.is_some() || peer_pk.is_some() {
            let Some(url) = relay_url else {
                return Err(CoreError::coded(
                    "INVALID_FLEET_TOML",
                    format!(
                        "Host '{}' specified `peer_public_key_b64` without `relay_url`.",
                        cfg.hosts[hidx].name
                    ),
                ));
            };
            let Some(pk) = peer_pk else {
                return Err(CoreError::coded(
                    "INVALID_FLEET_TOML",
                    format!(
                        "Host '{}' specified `relay_url` without `peer_public_key_b64`.",
                        cfg.hosts[hidx].name
                    ),
                ));
            };
            cfg.hosts[hidx].wan_relay = Some(WanRelayTransportDescriptor {
                relay_url: url,
                peer_public_key_b64: pk,
                allow_tailnet_plaintext: allow_ts,
            });
        }
    }

    cfg.validate()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::CoreError;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[tokio::test]
    async fn run_fleet_parallel_bounds_concurrency_and_preserves_order() {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));

        let active_c = Arc::clone(&active);
        let peak_c = Arc::clone(&peak);

        let cfg = FleetConfig {
            serials: vec![
                "emu-1".into(),
                "emu-2".into(),
                "emu-3".into(),
                "emu-4".into(),
                "emu-5".into(),
            ],
            max_concurrency: 2,
            fail_fast: false,
        };

        let report = run_fleet_parallel(cfg, move |serial| {
            let active = Arc::clone(&active_c);
            let peak = Arc::clone(&peak_c);
            async move {
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(15)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                if serial == "emu-3" {
                    Err(CoreError::coded("DEVICE_OFFLINE", "emu-3 offline"))
                } else {
                    Ok(json!({ "serial": serial, "status": "ready" }))
                }
            }
        })
        .await;

        assert!(!report.ok);
        assert_eq!(report.total, 5);
        assert_eq!(report.passed, 4);
        assert_eq!(report.failed, 1);
        assert!(
            peak.load(Ordering::SeqCst) <= 2,
            "peak concurrency {} exceeded max_concurrency=2",
            peak.load(Ordering::SeqCst)
        );
        let order: Vec<&str> = report.devices.iter().map(|d| d.serial.as_str()).collect();
        assert_eq!(order, vec!["emu-1", "emu-2", "emu-3", "emu-4", "emu-5"]);
        assert!(!report.devices[2].ok);
        assert!(
            report.devices[2]
                .error
                .as_deref()
                .unwrap()
                .contains("DEVICE_OFFLINE")
        );

        let xml = fleet_report_to_junit_xml(&report, "fleet-smoke");
        assert!(xml.contains("tests=\"5\" failures=\"1\""));
        assert!(xml.contains("emu-3"));
    }

    #[tokio::test]
    async fn run_fleet_parallel_fail_fast_aborts_remaining_devices() {
        let cfg = FleetConfig {
            serials: vec!["dev-fail".into(), "dev-slow-1".into(), "dev-slow-2".into()],
            max_concurrency: 1,
            fail_fast: true,
        };

        let report = run_fleet_parallel(cfg, |serial| async move {
            if serial == "dev-fail" {
                return Err(CoreError::coded("CONTROL_DISABLED", "read-only"));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
            Ok(json!({ "serial": serial }))
        })
        .await;

        assert!(!report.ok);
        assert_eq!(report.total, 3);
        assert_eq!(report.passed, 0);
        assert_eq!(report.failed, 3);
    }

    #[tokio::test]
    async fn run_fleet_with_registry_dispatches_android_drivers_and_handles_missing_serial() {
        use crate::backend::MockAndroidBackend;
        use crate::driver::AndroidDriver;
        use crate::service::AndroidClient;

        let tmp1 = tempfile::tempdir().unwrap();
        let tmp2 = tempfile::tempdir().unwrap();
        let c1 = Arc::new(AndroidClient::with_backend(
            Arc::new(MockAndroidBackend::new()),
            Some("R58M-DEV-1".into()),
            false,
            false,
            false,
            None,
            tmp1.path().to_path_buf(),
        ));
        let c2 = Arc::new(AndroidClient::with_backend(
            Arc::new(MockAndroidBackend::new()),
            Some("emulator-5554".into()),
            false,
            false,
            false,
            None,
            tmp2.path().to_path_buf(),
        ));

        let mut registry = DriverRegistry::new();
        registry.register(Arc::new(AndroidDriver::new(c1))).unwrap();
        registry.register(Arc::new(AndroidDriver::new(c2))).unwrap();

        // 1. Empty serials auto-dispatches across all registered drivers.
        let report_all = run_fleet_with_registry(
            &registry,
            FleetConfig {
                serials: Vec::new(),
                max_concurrency: 2,
                fail_fast: false,
            },
            |driver| async move { driver.status().await },
        )
        .await;
        assert!(report_all.ok, "unexpected fleet failure: {report_all:?}");
        assert_eq!(report_all.total, 2);
        assert_eq!(report_all.passed, 2);

        // 2. Explicit serials include missing serial -> fails closed with DEVICE_NOT_FOUND.
        let report_subset = run_fleet_with_registry(
            &registry,
            FleetConfig {
                serials: vec!["emulator-5554".into(), "missing-serial".into()],
                max_concurrency: 2,
                fail_fast: false,
            },
            |driver| async move {
                let obs = driver.observe(&json!({"elements_mode": "ax"})).await?;
                Ok(obs.payload)
            },
        )
        .await;
        assert!(!report_subset.ok);
        assert_eq!(report_subset.total, 2);
        assert_eq!(report_subset.passed, 1);
        assert_eq!(report_subset.failed, 1);
        assert!(report_subset.devices[0].ok);
        assert!(
            report_subset.devices[1]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("DEVICE_NOT_FOUND"))
        );
    }

    #[test]
    fn fleet_toml_federation_work_profile_wan_relay_and_failover_tracking() {
        let peer_kp = agent_android_protocol::RelayKeypair::generate().unwrap();
        let peer_b64 = peer_kp.public_base64();
        let manifest = format!(
            r#"
            [fleet]
            max_concurrency = 6
            fail_fast = true

            [[hosts]]
            name = "seoul-rig"
            endpoint = "http://seoul-rig.tailnet.ts.net:8787"
            relay_url = "wss://relay.example.com/v1"
            peer_public_key_b64 = "{peer_b64}"
            allow_tailnet_plaintext = true
            tags = ["lab", "arm64"]

            [[targets]]
            id = "pixel9-work"
            host = "seoul-rig"
            serial = "PIXEL9USB01"
            wifi_fallback = "192.168.10.22:5555"
            user_id = 10
            tags = ["work-profile"]
            "#
        );

        let cfg = parse_fleet_toml(&manifest).unwrap();
        assert_eq!(cfg.max_concurrency, 6);
        assert!(cfg.fail_fast);
        assert_eq!(cfg.hosts.len(), 1);
        assert!(cfg.hosts[0].wan_relay.is_some());
        assert_eq!(cfg.targets.len(), 1);
        assert_eq!(
            cfg.targets[0].android_user_id().unwrap(),
            Some(AndroidUserId(10))
        );
        assert_eq!(
            cfg.targets[0].user_cli_args().unwrap(),
            vec!["--user", "10"]
        );

        let flat = cfg.to_fleet_config(Some("seoul-rig"));
        assert_eq!(flat.serials, vec!["PIXEL9USB01"]);

        // USB <-> Wi-Fi failover tracking via HotplugSupervisor
        let tracker = FleetFailoverTracker::from_config(&cfg);
        let init_state = tracker.state("pixel9-work").unwrap();
        assert_eq!(init_state.active_serial.as_deref(), Some("PIXEL9USB01"));
        assert_eq!(init_state.active_transport, Some(TransportKind::Usb));

        let after_detach = tracker
            .apply_event(
                "pixel9-work",
                HotplugEvent::UsbDetached {
                    serial: "PIXEL9USB01".into(),
                },
            )
            .unwrap();
        assert_eq!(
            after_detach.active_serial.as_deref(),
            Some("192.168.10.22:5555")
        );
        assert_eq!(after_detach.active_transport, Some(TransportKind::Wifi));
        assert_eq!(after_detach.failover_count, 1);

        // Reattach USB switches back automatically
        let after_reattach = tracker
            .apply_event(
                "pixel9-work",
                HotplugEvent::UsbAttached {
                    serial: "PIXEL9USB01".into(),
                    physical_serial: Some("PIXEL9USB01".into()),
                },
            )
            .unwrap();
        assert_eq!(after_reattach.active_serial.as_deref(), Some("PIXEL9USB01"));
        assert_eq!(after_reattach.active_transport, Some(TransportKind::Usb));
        assert_eq!(after_reattach.failover_count, 2);

        // Insecure WAN host endpoint fails closed
        let insecure = r#"
            [[hosts]]
            name = "wan-bad"
            endpoint = "http://public.example.com:8787"
        "#;
        assert_eq!(
            parse_fleet_toml(insecure).unwrap_err().code(),
            "WAN_RELAY_TLS_REQUIRED"
        );

        // Dangling target host reference fails closed
        let dangling = r#"
            [[targets]]
            id = "orphan"
            host = "missing-host"
            serial = "EMU-1"
        "#;
        assert_eq!(
            parse_fleet_toml(dangling).unwrap_err().code(),
            "INVALID_FLEET_TOML"
        );
    }
}
