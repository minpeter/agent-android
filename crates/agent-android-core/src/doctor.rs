//! Host USB access diagnostics (`check_usb_access`), ADB `$PATH` collision audit, and
//! OEM-specific Android input/accessibility restriction checks for `agent-android doctor`.
//!
//! Pure Rust (`#![forbid(unsafe_code)]`), read-only, and completely offline-testable.

#[cfg(target_os = "linux")]
use std::path::Path;
use std::path::PathBuf;

use agent_android_protocol::{discover_usb_adb_devices, discover_usb_aoa_devices};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::backend::AndroidBackend;

/// Single USB device entry discovered during host USB readiness probing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbDeviceAccessEntry {
    pub bus: String,
    pub address: u8,
    pub vendor_id: u16,
    pub product_id: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial: Option<String>,
    pub kind: String,
    /// `"ok"`, `"denied_udev"`, `"unknown"`.
    pub usb_access: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub devnode: Option<String>,
}

/// Host USB / `udev` / WSL2 readiness report produced by [`check_usb_access`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbAccessReport {
    pub ok: bool,
    pub os: String,
    pub is_wsl2: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udev_rules_found: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_plugdev_group: Option<bool>,
    pub adb_usb_devices: usize,
    pub aoa_usb_devices: usize,
    pub denied_devices: usize,
    pub devices: Vec<UsbDeviceAccessEntry>,
    pub hints: Vec<String>,
}

/// Audit of `adb` binaries present on `$PATH` to detect conflicting SDK / distro installations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdbPathAudit {
    pub count: usize,
    pub collision: bool,
    pub paths: Vec<String>,
    pub hints: Vec<String>,
}

/// Recognized OEM ROM families with known ADB input / Accessibility / USB restrictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OemFamily {
    #[serde(rename = "xiaomi_hyperos")]
    XiaomiHyperOs,
    #[serde(rename = "oppo_coloros")]
    OppoColorOs,
    SamsungKnox,
    #[serde(rename = "vivo_originos")]
    VivoOriginOs,
    HuaweiHonor,
    Generic,
}

impl OemFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XiaomiHyperOs => "xiaomi_hyperos",
            Self::OppoColorOs => "oppo_coloros",
            Self::SamsungKnox => "samsung_knox",
            Self::VivoOriginOs => "vivo_originos",
            Self::HuaweiHonor => "huawei_honor",
            Self::Generic => "generic",
        }
    }

    pub fn detect(manufacturer: Option<&str>, brand: Option<&str>, model: Option<&str>) -> Self {
        let joined = format!(
            "{} {} {}",
            manufacturer.unwrap_or(""),
            brand.unwrap_or(""),
            model.unwrap_or("")
        )
        .to_ascii_lowercase();
        if joined.contains("xiaomi") || joined.contains("redmi") || joined.contains("poco") {
            Self::XiaomiHyperOs
        } else if joined.contains("oppo")
            || joined.contains("oneplus")
            || joined.contains("realme")
            || joined.contains("oplus")
        {
            Self::OppoColorOs
        } else if joined.contains("samsung") {
            Self::SamsungKnox
        } else if joined.contains("vivo") || joined.contains("iqoo") {
            Self::VivoOriginOs
        } else if joined.contains("huawei") || joined.contains("honor") {
            Self::HuaweiHonor
        } else {
            Self::Generic
        }
    }
}

/// Read-only device property/setting snapshot consumed by [`diagnose_oem_restrictions`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OemProbeSnapshot {
    pub manufacturer: Option<String>,
    pub brand: Option<String>,
    pub model: Option<String>,
    pub android_version: Option<String>,
    pub api_level: Option<u32>,
    /// `getprop persist.security.adbinput` (Xiaomi/HyperOS & ColorOS).
    pub persist_security_adbinput: Option<String>,
    /// `getprop persist.security.adbinstall` (Xiaomi/HyperOS).
    pub persist_security_adbinstall: Option<String>,
    /// `getprop persist.sys.permission.enable` (ColorOS / OPlus).
    pub persist_sys_permission_enable: Option<String>,
    /// `settings get secure rampart_blocked_adb_cmd` (Samsung Knox Auto Blocker).
    pub samsung_rampart_blocked_adb_cmd: Option<String>,
    /// `getprop persist.vivo.adb.input` or simulated click setting (Vivo / iQOO).
    pub vivo_adb_input: Option<String>,
    /// Whether `uiautomator` / Helper AX dump succeeded during doctor.
    pub ax_ok: Option<bool>,
}

/// Actionable OEM restriction finding with concrete Settings remediation breadcrumb.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OemFinding {
    pub code: String,
    pub severity: String,
    pub oem: OemFamily,
    pub summary: String,
    pub remediation: String,
}

/// Aggregated OEM readiness matrix result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OemDiagnostics {
    pub oem: OemFamily,
    pub blocking_issues: usize,
    pub warnings: usize,
    pub findings: Vec<OemFinding>,
    pub hints: Vec<String>,
}

/// Analyze an [`OemProbeSnapshot`] for Xiaomi HyperOS, ColorOS, Samsung Knox Auto Blocker,
/// Vivo/iQOO, and Huawei/Honor input/AX/USB blocks.
pub fn diagnose_oem_restrictions(snap: &OemProbeSnapshot) -> OemDiagnostics {
    let oem = OemFamily::detect(
        snap.manufacturer.as_deref(),
        snap.brand.as_deref(),
        snap.model.as_deref(),
    );
    let mut findings: Vec<OemFinding> = Vec::new();

    match oem {
        OemFamily::XiaomiHyperOs => {
            let adbinput = snap
                .persist_security_adbinput
                .as_deref()
                .map(str::trim)
                .unwrap_or("");
            if adbinput != "1" {
                findings.push(OemFinding {
                    code: "OEM_XIAOMI_ADBINPUT_DISABLED".into(),
                    severity: "warning".into(),
                    oem,
                    summary: "Xiaomi HyperOS/MIUI blocks ADB touch/key injection (`persist.security.adbinput != 1`).".into(),
                    remediation: "Enable Settings -> Additional settings -> Developer options -> 'USB debugging (Security settings)' (requires signed-in Mi Account + active SIM on HyperOS), or use `--input uhid` / AOA OTG fallback.".into(),
                });
            }
            let adbinstall = snap
                .persist_security_adbinstall
                .as_deref()
                .map(str::trim)
                .unwrap_or("");
            if !adbinstall.is_empty() && adbinstall != "1" {
                findings.push(OemFinding {
                    code: "OEM_XIAOMI_ADBINSTALL_DISABLED".into(),
                    severity: "info".into(),
                    oem,
                    summary: "Xiaomi HyperOS 'Install via USB' is disabled (`persist.security.adbinstall != 1`).".into(),
                    remediation: "If app installation via ADB is needed, enable Settings -> Additional settings -> Developer options -> 'Install via USB'.".into(),
                });
            }
        }
        OemFamily::OppoColorOs => {
            let perm_en = snap
                .persist_sys_permission_enable
                .as_deref()
                .map(str::trim)
                .unwrap_or("");
            let adbinput = snap
                .persist_security_adbinput
                .as_deref()
                .map(str::trim)
                .unwrap_or("");
            if perm_en != "0" && adbinput != "1" {
                findings.push(OemFinding {
                    code: "OEM_COLOROS_PERMISSION_MONITORING".into(),
                    severity: "warning".into(),
                    oem,
                    summary: "Oppo/OnePlus/Realme ColorOS permission monitoring may block ADB `INJECT_EVENTS` and Accessibility tree dumps.".into(),
                    remediation: "Enable Settings -> System settings -> Developer options -> 'Disable permission monitoring' (scroll to bottom of Developer options) and reconnect USB.".into(),
                });
            }
        }
        OemFamily::SamsungKnox => {
            let rampart = snap
                .samsung_rampart_blocked_adb_cmd
                .as_deref()
                .map(str::trim)
                .unwrap_or("");
            if rampart == "1" || rampart.eq_ignore_ascii_case("true") {
                findings.push(OemFinding {
                    code: "OEM_SAMSUNG_KNOX_AUTO_BLOCKER".into(),
                    severity: "error".into(),
                    oem,
                    summary: "Samsung Knox Auto Blocker is blocking ADB USB commands (`rampart_blocked_adb_cmd=1`).".into(),
                    remediation: "Open Settings -> Security and privacy -> Auto Blocker -> disable 'Block commands by USB cable' (or turn off Auto Blocker) and reconnect USB.".into(),
                });
            } else if snap.ax_ok == Some(false) {
                findings.push(OemFinding {
                    code: "OEM_SAMSUNG_ONEUI_AX_CHECK".into(),
                    severity: "warning".into(),
                    oem,
                    summary: "Samsung One UI Accessibility dump failed; Knox Auto Blocker or Samsung Pass overlay may be active.".into(),
                    remediation: "Verify Settings -> Security and privacy -> Auto Blocker is disabled and no Samsung Pass / Knox secure folder screen is foreground.".into(),
                });
            }
        }
        OemFamily::VivoOriginOs => {
            let vivo_in = snap.vivo_adb_input.as_deref().map(str::trim).unwrap_or("");
            if vivo_in != "1" {
                findings.push(OemFinding {
                    code: "OEM_VIVO_SIMULATED_INPUT_DISABLED".into(),
                    severity: "warning".into(),
                    oem,
                    summary: "Vivo/iQOO FuntouchOS/OriginOS restricts simulated touch/key injection over ADB by default.".into(),
                    remediation: "Enable Settings -> System management -> Developer options -> 'USB debugging (Security settings)' / 'Allow simulated clicks' (and disable 'Verify apps over USB' if prompted), or use `--input uhid`.".into(),
                });
            }
        }
        OemFamily::HuaweiHonor => {
            findings.push(OemFinding {
                code: "OEM_HUAWEI_CHARGE_ONLY_ADB".into(),
                severity: "info".into(),
                oem,
                summary: "Huawei/Honor EMUI/MagicOS can drop ADB input or disconnect when USB mode resets to Charge Only.".into(),
                remediation: "Enable Settings -> System & updates -> Developer options -> 'Allow ADB debugging in charging only mode' and 'Monitoring ADB install'.".into(),
            });
        }
        OemFamily::Generic => {}
    }

    let blocking_issues = findings.iter().filter(|f| f.severity == "error").count();
    let warnings = findings.iter().filter(|f| f.severity == "warning").count();
    let hints: Vec<String> = findings
        .iter()
        .map(|f| format!("[{}] {} — {}", f.code, f.summary, f.remediation))
        .collect();

    OemDiagnostics {
        oem,
        blocking_issues,
        warnings,
        findings,
        hints,
    }
}

/// Detect conflicting `adb` executables across `$PATH`.
pub fn audit_adb_path_collisions() -> AdbPathAudit {
    let raw_path = std::env::var_os("PATH").unwrap_or_default();
    let bin_name = if cfg!(windows) { "adb.exe" } else { "adb" };
    audit_adb_paths_in_dirs(std::env::split_paths(&raw_path), bin_name)
}

fn audit_adb_paths_in_dirs<I>(dirs: I, bin_name: &str) -> AdbPathAudit
where
    I: IntoIterator<Item = PathBuf>,
{
    let mut found: Vec<String> = Vec::new();
    let mut seen_canon: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for dir in dirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            let canon = std::fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
            if seen_canon.insert(canon.clone()) {
                found.push(canon.display().to_string());
            }
        }
    }
    let collision = found.len() > 1;
    let mut hints = Vec::new();
    if collision {
        hints.push(format!(
            "Multiple distinct `{bin_name}` binaries found on PATH ({}): mismatched adb versions cause daemon restart loops. Pin one via AGENT_ANDROID_ADB_PATH.",
            found.join(", ")
        ));
    }
    AdbPathAudit {
        count: found.len(),
        collision,
        paths: found,
        hints,
    }
}

fn detect_wsl2() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/version")
            .map(|v| {
                let low = v.to_ascii_lowercase();
                low.contains("microsoft") && low.contains("wsl")
            })
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
fn check_linux_udev_rules() -> bool {
    let candidates = [
        "/etc/udev/rules.d/51-android.rules",
        "/usr/lib/udev/rules.d/51-android.rules",
        "/lib/udev/rules.d/51-android.rules",
        "/etc/udev/rules.d/90-agent-android.rules",
        "/usr/lib/udev/rules.d/90-agent-android.rules",
    ];
    if candidates.iter().any(|p| Path::new(p).is_file()) {
        return true;
    }
    for dir in ["/etc/udev/rules.d", "/usr/lib/udev/rules.d"] {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for entry in rd.flatten() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if name.contains("android") && name.ends_with(".rules") {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn check_linux_plugdev_group() -> Option<bool> {
    let groups_raw = std::fs::read_to_string("/etc/group").ok()?;
    let plugdev_gid = groups_raw.lines().find_map(|line| {
        let mut parts = line.split(':');
        let name = parts.next()?;
        let _pw = parts.next()?;
        let gid = parts.next()?.parse::<u32>().ok()?;
        (name == "plugdev").then_some(gid)
    })?;
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Groups:") {
            let member = rest
                .split_whitespace()
                .filter_map(|t| t.parse::<u32>().ok())
                .any(|g| g == plugdev_gid);
            return Some(member);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn probe_linux_devnode_access(bus_id: &str, address: u8) -> (Option<String>, String) {
    let bus_num = bus_id.trim_start_matches("usb").parse::<u32>().ok();
    let Some(bus) = bus_num else {
        return (None, "unknown".into());
    };
    let path = PathBuf::from(format!("/dev/bus/usb/{bus:03}/{address:03}"));
    let path_str = path.display().to_string();
    if !path.exists() {
        return (Some(path_str), "unknown".into());
    }
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
    {
        Ok(_) => (Some(path_str), "ok".into()),
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
            (Some(path_str), "denied_udev".into())
        }
        Err(_) => (Some(path_str), "unknown".into()),
    }
}

/// Probe host USB access permissions for attached Android ADB/AOA devices (`udev` / `plugdev` /
/// WSL2 `usbipd-win`) in pure Rust without claiming interfaces or disturbing active sessions.
pub async fn check_usb_access() -> UsbAccessReport {
    let is_wsl2 = detect_wsl2();
    let mut hints: Vec<String> = Vec::new();
    let mut devices: Vec<UsbDeviceAccessEntry> = Vec::new();
    let mut denied_devices = 0usize;

    let adb_usb = discover_usb_adb_devices().await.unwrap_or_default();
    let aoa_usb = discover_usb_aoa_devices().unwrap_or_default();

    for d in &adb_usb {
        #[cfg(target_os = "linux")]
        let (devnode, usb_access) = probe_linux_devnode_access(&d.bus_id, d.device_address);
        #[cfg(not(target_os = "linux"))]
        let (devnode, usb_access) = (None, "ok".to_string());

        if usb_access == "denied_udev" {
            denied_devices += 1;
        }
        devices.push(UsbDeviceAccessEntry {
            bus: d.bus_id.clone(),
            address: d.device_address,
            vendor_id: d.vendor_id,
            product_id: d.product_id,
            serial: d.serial_number.clone(),
            kind: "adb".into(),
            usb_access,
            devnode,
        });
    }

    for d in &aoa_usb {
        let already = devices
            .iter()
            .any(|e| e.bus == d.bus_id && e.address == d.device_address);
        if already {
            continue;
        }
        #[cfg(target_os = "linux")]
        let (devnode, usb_access) = probe_linux_devnode_access(&d.bus_id, d.device_address);
        #[cfg(not(target_os = "linux"))]
        let (devnode, usb_access) = (None, "ok".to_string());

        if usb_access == "denied_udev" {
            denied_devices += 1;
        }
        devices.push(UsbDeviceAccessEntry {
            bus: d.bus_id.clone(),
            address: d.device_address,
            vendor_id: d.vendor_id,
            product_id: d.product_id,
            serial: d.serial_number.clone(),
            kind: if d.in_accessory_mode {
                "aoa"
            } else {
                "android_usb"
            }
            .into(),
            usb_access,
            devnode,
        });
    }

    #[cfg(target_os = "linux")]
    let (udev_rules_found, in_plugdev_group) = {
        let has_udev = check_linux_udev_rules();
        let plugdev = check_linux_plugdev_group();
        if denied_devices > 0 {
            hints.push(
                "Linux USB permission denied on /dev/bus/usb: install Android udev rules (e.g. `51-android.rules` or `android-udev-rules`), add your user to `plugdev`, and run `sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=usb`.".into(),
            );
        } else if !has_udev {
            hints.push(
                "No Android udev rules file (`51-android.rules`) detected under /etc/udev/rules.d or /usr/lib/udev/rules.d; direct USB ADB (`--direct-adb`) and AOA OTG may hit EACCES for non-root users.".into(),
            );
        }
        if plugdev == Some(false) && denied_devices > 0 {
            hints.push(
                "Current user is not a member of the `plugdev` group (`sudo usermod -aG plugdev $USER`, then re-login).".into(),
            );
        }
        (Some(has_udev), plugdev)
    };

    #[cfg(not(target_os = "linux"))]
    let (udev_rules_found, in_plugdev_group) = (None, None);

    if is_wsl2 && adb_usb.is_empty() && aoa_usb.is_empty() {
        hints.push(
            "Running inside WSL2 with no attached USB Android devices; attach a device from Windows via `usbipd attach --wsl --busid <BUSID>` or connect over Wireless ADB (`agent-android connect`).".into(),
        );
    }

    UsbAccessReport {
        ok: denied_devices == 0,
        os: std::env::consts::OS.to_string(),
        is_wsl2,
        udev_rules_found,
        in_plugdev_group,
        adb_usb_devices: adb_usb.len(),
        aoa_usb_devices: aoa_usb.len(),
        denied_devices,
        devices,
        hints,
    }
}

/// Probe read-only device settings and existing doctor checks to build [`OemDiagnostics`].
pub async fn probe_device_oem_diagnostics(
    backend: Option<&dyn AndroidBackend>,
    serial: Option<&str>,
    device_payload: Option<&Value>,
) -> OemDiagnostics {
    let checks = device_payload.and_then(|d| d.get("checks"));
    let mut snap = OemProbeSnapshot {
        manufacturer: checks
            .and_then(|c| c.get("manufacturer"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        brand: checks
            .and_then(|c| c.get("brand"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        model: checks
            .and_then(|c| c.get("model"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        android_version: checks
            .and_then(|c| c.get("android_version"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        api_level: checks
            .and_then(|c| c.get("api_level"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok()),
        persist_security_adbinput: checks
            .and_then(|c| c.get("persist_security_adbinput"))
            .and_then(Value::as_str)
            .map(ToString::to_string),
        ax_ok: checks
            .and_then(|c| c.get("uiautomator_ax_ok"))
            .and_then(Value::as_bool),
        ..Default::default()
    };

    if let Some(b) = backend {
        let oem = OemFamily::detect(
            snap.manufacturer.as_deref(),
            snap.brand.as_deref(),
            snap.model.as_deref(),
        );
        if oem == OemFamily::SamsungKnox {
            snap.samsung_rampart_blocked_adb_cmd = b
                .get_setting("secure", "rampart_blocked_adb_cmd", serial)
                .await
                .ok()
                .flatten();
        }
    }

    diagnose_oem_restrictions(&snap)
}

/// Enrich a `doctor` JSON payload with host `usb_access` (`check_usb_access`), `adb_path_audit`,
/// and (when device checks ran) `oem_diagnostics`, merging deduplicated hints.
pub async fn enrich_doctor_payload(
    payload: &mut Value,
    include_device: bool,
    backend: Option<&dyn AndroidBackend>,
    serial: Option<&str>,
    is_mock: bool,
) {
    let usb = if is_mock {
        UsbAccessReport {
            ok: true,
            os: std::env::consts::OS.to_string(),
            is_wsl2: false,
            udev_rules_found: None,
            in_plugdev_group: None,
            adb_usb_devices: 0,
            aoa_usb_devices: 0,
            denied_devices: 0,
            devices: Vec::new(),
            hints: Vec::new(),
        }
    } else {
        check_usb_access().await
    };
    let adb_audit = if is_mock {
        AdbPathAudit::default()
    } else {
        audit_adb_path_collisions()
    };

    let mut extra_hints: Vec<String> = Vec::new();
    extra_hints.extend(usb.hints.iter().cloned());
    extra_hints.extend(adb_audit.hints.iter().cloned());

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("usb_access".into(), json!(usb));
        obj.insert("adb_path_audit".into(), json!(adb_audit));
        if let Some(checks) = obj.get_mut("checks").and_then(Value::as_object_mut) {
            checks.insert("usb_access_ok".into(), Value::Bool(usb.ok));
            checks.insert(
                "adb_path_collision".into(),
                Value::Bool(adb_audit.collision),
            );
        }
    }

    if include_device {
        let dev_snapshot = payload.get("device").cloned();
        let oem_diag = probe_device_oem_diagnostics(backend, serial, dev_snapshot.as_ref()).await;
        extra_hints.extend(oem_diag.hints.iter().cloned());
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("oem_diagnostics".into(), json!(oem_diag));
            if oem_diag.blocking_issues > 0 {
                obj.insert("ok".into(), Value::Bool(false));
            }
        }
    }

    if !extra_hints.is_empty()
        && let Some(arr) = payload.get_mut("hints").and_then(Value::as_array_mut)
    {
        for h in extra_hints {
            let hv = Value::String(h);
            if !arr.contains(&hv) {
                arr.push(hv);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnose_oem_restrictions_covers_xiaomi_coloros_samsung_vivo_and_huawei() {
        // 1. Xiaomi HyperOS with adbinput != 1
        let xiaomi = diagnose_oem_restrictions(&OemProbeSnapshot {
            manufacturer: Some("Xiaomi".into()),
            model: Some("Poco F5".into()),
            persist_security_adbinput: Some("0".into()),
            persist_security_adbinstall: Some("0".into()),
            ..Default::default()
        });
        assert_eq!(xiaomi.oem, OemFamily::XiaomiHyperOs);
        assert!(
            xiaomi
                .findings
                .iter()
                .any(|f| f.code == "OEM_XIAOMI_ADBINPUT_DISABLED")
        );
        assert!(
            xiaomi
                .findings
                .iter()
                .any(|f| f.code == "OEM_XIAOMI_ADBINSTALL_DISABLED")
        );

        // 2. ColorOS / OnePlus
        let coloros = diagnose_oem_restrictions(&OemProbeSnapshot {
            manufacturer: Some("OnePlus".into()),
            persist_sys_permission_enable: Some("1".into()),
            ..Default::default()
        });
        assert_eq!(coloros.oem, OemFamily::OppoColorOs);
        assert_eq!(coloros.warnings, 1);
        assert!(coloros.hints[0].contains("Disable permission monitoring"));

        // 3. Samsung Knox Auto Blocker active -> blocking error
        let samsung = diagnose_oem_restrictions(&OemProbeSnapshot {
            manufacturer: Some("samsung".into()),
            model: Some("SM-S928N".into()),
            samsung_rampart_blocked_adb_cmd: Some("1".into()),
            ..Default::default()
        });
        assert_eq!(samsung.oem, OemFamily::SamsungKnox);
        assert_eq!(samsung.blocking_issues, 1);
        assert!(samsung.hints[0].contains("Auto Blocker"));

        // 4. Vivo / iQOO
        let vivo = diagnose_oem_restrictions(&OemProbeSnapshot {
            manufacturer: Some("vivo".into()),
            model: Some("iQOO 12".into()),
            ..Default::default()
        });
        assert_eq!(vivo.oem, OemFamily::VivoOriginOs);
        assert_eq!(vivo.warnings, 1);
        assert!(vivo.hints[0].contains("Allow simulated clicks"));

        // 5. Generic Google Pixel -> zero OEM warnings
        let pixel = diagnose_oem_restrictions(&OemProbeSnapshot {
            manufacturer: Some("Google".into()),
            model: Some("Pixel 9 Pro".into()),
            ..Default::default()
        });
        assert_eq!(pixel.oem, OemFamily::Generic);
        assert!(pixel.findings.is_empty());
    }

    #[test]
    fn audit_adb_paths_detects_multiple_distinct_binaries() {
        let tmp = tempfile::tempdir().unwrap();
        let d1 = tmp.path().join("bin1");
        let d2 = tmp.path().join("bin2");
        std::fs::create_dir_all(&d1).unwrap();
        std::fs::create_dir_all(&d2).unwrap();
        std::fs::write(d1.join("adb"), b"bin1").unwrap();
        std::fs::write(d2.join("adb"), b"bin2").unwrap();

        let single = audit_adb_paths_in_dirs(vec![d1.clone()], "adb");
        assert_eq!(single.count, 1);
        assert!(!single.collision);

        let multi = audit_adb_paths_in_dirs(vec![d1, d2], "adb");
        assert_eq!(multi.count, 2);
        assert!(multi.collision);
        assert!(!multi.hints.is_empty());
    }

    #[tokio::test]
    async fn enrich_doctor_payload_wires_usb_access_and_oem_diagnostics() {
        let mut payload = json!({
            "ok": true,
            "checks": { "adb_found": true },
            "hints": [],
            "device": {
                "ok": true,
                "checks": {
                    "manufacturer": "Xiaomi",
                    "model": "23049PCD8G",
                    "persist_security_adbinput": "0",
                    "uiautomator_ax_ok": true
                }
            }
        });
        enrich_doctor_payload(&mut payload, true, None, None, true).await;
        assert!(payload.get("usb_access").is_some());
        assert!(payload.get("adb_path_audit").is_some());
        assert_eq!(payload["oem_diagnostics"]["oem"], "xiaomi_hyperos");
        assert!(payload["hints"].as_array().unwrap().iter().any(|h| {
            h.as_str()
                .unwrap_or("")
                .contains("OEM_XIAOMI_ADBINPUT_DISABLED")
        }));
    }
}
