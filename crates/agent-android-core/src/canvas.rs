//! Multi-device `--canvas` observation, auto-tiling composite renderer, namespaced ref routing,
//! failure-isolated concurrent batch actions, and `lucy-vd/canvas-event/v1` spatial events.
//!
//! Wire-compatible with `agent-iphone`'s `agent-canvas/v1` contract without coupling the two
//! codebases into a forced monolithic crate.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use agent_android_vision::InlineImageBlock;
use base64::Engine as _;
use chrono::Utc;
use image::imageops::FilterType;
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::driver::{DeviceDriver, DevicePlatform, DriverRegistry};
use crate::error::{CoreError, CoreResult, Outcome};
use crate::runtime_paths::{ensure_private_dir, validate_mcp_output_path, write_private_bytes};
use crate::service::{AndroidAction, AndroidClient, ObserveOptions};

/// Canonical wire schema shared identically by `agent-android` and `agent-iphone`.
pub const CANVAS_SCHEMA_VERSION: &str = "agent-canvas/v1";
/// Lightweight spatial canvas JSON/WebSocket event schema for `lucy-vd` integration.
pub const LUCY_VD_EVENT_SCHEMA: &str = "lucy-vd/canvas-event/v1";

pub const DEFAULT_CANVAS_TILE_MAX_DIM: u32 = 720;
pub const DEFAULT_CANVAS_PADDING_PX: u32 = 16;
pub const DEFAULT_CANVAS_HEADER_PX: u32 = 36;
pub const DEFAULT_CANVAS_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_CANVAS_MAX_CONCURRENCY: usize = 4;

const PLACEHOLDER_TILE_WIDTH: u32 = 360;
const PLACEHOLDER_TILE_HEIGHT: u32 = 640;

/// Canonical platform family on the multi-device canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasPlatform {
    Ios,
    IosSimulator,
    Android,
    AndroidEmulator,
}

impl CanvasPlatform {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ios => "ios",
            Self::IosSimulator => "ios_simulator",
            Self::Android => "android",
            Self::AndroidEmulator => "android_emulator",
        }
    }

    pub const fn default_alias_prefix(self) -> &'static str {
        match self {
            Self::Ios => "iphone",
            Self::IosSimulator => "sim",
            Self::Android | Self::AndroidEmulator => "android",
        }
    }

    pub const fn is_ios(self) -> bool {
        matches!(self, Self::Ios | Self::IosSimulator)
    }

    pub const fn is_android(self) -> bool {
        matches!(self, Self::Android | Self::AndroidEmulator)
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match norm.as_str() {
            "ios" | "iphone" | "ipad" | "physical_ios" => Some(Self::Ios),
            "ios_simulator" | "simulator" | "sim" | "ios_sim" => Some(Self::IosSimulator),
            "android" | "adb" | "android_adb" => Some(Self::Android),
            "android_emulator" | "emulator" | "avd" => Some(Self::AndroidEmulator),
            _ => None,
        }
    }

    pub fn from_device_platform(p: DevicePlatform) -> Self {
        match p {
            DevicePlatform::Android => Self::Android,
            DevicePlatform::AndroidEmulator => Self::AndroidEmulator,
            DevicePlatform::Ios => Self::Ios,
            DevicePlatform::IosSimulator => Self::IosSimulator,
        }
    }

    fn matches_family(self, other: Self) -> bool {
        (self.is_ios() && other.is_ios()) || (self.is_android() && other.is_android())
    }
}

/// Validate a canvas device identifier (`[A-Za-z0-9._:-]{3,64}`, rejecting path traversal).
pub fn validate_canvas_device_id(raw: &str) -> CoreResult<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 3 || trimmed.len() > 64 {
        return Err(CoreError::coded(
            "INVALID_DEVICE_ID",
            format!("Invalid canvas device_id {raw:?}: expected 3..=64 chars [A-Za-z0-9._:-]."),
        ));
    }
    if trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.starts_with('.')
    {
        return Err(CoreError::coded(
            "INVALID_DEVICE_ID",
            format!("Invalid canvas device_id {raw:?}: path traversal characters are forbidden."),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-'))
    {
        return Err(CoreError::coded(
            "INVALID_DEVICE_ID",
            format!("Invalid canvas device_id {raw:?}: disallowed characters."),
        ));
    }
    Ok(trimmed.to_string())
}

/// Validate a short canvas device alias (`[A-Za-z0-9_-]{1,32}`).
pub fn validate_canvas_alias(raw: &str) -> CoreResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 32 {
        return Err(CoreError::coded(
            "INVALID_CANVAS_ALIAS",
            format!("Invalid canvas alias {raw:?}: expected 1..=32 chars [A-Za-z0-9_-]."),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return Err(CoreError::coded(
            "INVALID_CANVAS_ALIAS",
            format!("Invalid canvas alias {raw:?}: only [A-Za-z0-9_-] are permitted."),
        ));
    }
    Ok(trimmed.to_string())
}

/// Target device specification inside a multi-device canvas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasDeviceSpec {
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
}

impl CanvasDeviceSpec {
    pub fn new(
        alias: impl Into<String>,
        platform: CanvasPlatform,
        device_id: impl Into<String>,
    ) -> CoreResult<Self> {
        let alias_str = validate_canvas_alias(&alias.into())?;
        let device_str = validate_canvas_device_id(&device_id.into())?;
        Ok(Self {
            alias: alias_str,
            platform,
            device_id: device_str,
        })
    }

    pub fn canonical_ref(&self, ref_num: u32) -> String {
        format!("{}:{}:e{ref_num}", self.platform.as_str(), self.device_id)
    }

    pub fn alias_ref(&self, ref_num: u32) -> String {
        format!("{}:e{ref_num}", self.alias)
    }
}

/// Parse comma-separated or repeated device specs: `[<alias>=][<platform>:]<device_id>`.
pub fn parse_canvas_device_specs(
    raw_specs: &[String],
    default_platform: CanvasPlatform,
) -> CoreResult<Vec<CanvasDeviceSpec>> {
    let mut flat: Vec<String> = Vec::new();
    for item in raw_specs {
        for part in item.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                flat.push(trimmed.to_string());
            }
        }
    }
    if flat.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(flat.len());
    let mut used_aliases: HashSet<String> = HashSet::new();
    let mut seen_devices: HashSet<(String, String)> = HashSet::new();
    let mut prefix_counts: HashMap<&'static str, usize> = HashMap::new();

    for token in flat {
        let (explicit_alias, remainder) = match token.split_once('=') {
            Some((lhs, rhs)) => (Some(validate_canvas_alias(lhs)?), rhs.trim()),
            None => (None, token.as_str()),
        };

        let (mut platform, device_id_raw) = match remainder.split_once(':') {
            Some((maybe_plat, rest)) if CanvasPlatform::parse(maybe_plat).is_some() => {
                (CanvasPlatform::parse(maybe_plat).unwrap(), rest.trim())
            }
            _ => (default_platform, remainder),
        };

        let device_id = validate_canvas_device_id(device_id_raw)?;
        if platform == CanvasPlatform::Android
            && device_id.to_ascii_lowercase().starts_with("emulator-")
        {
            platform = CanvasPlatform::AndroidEmulator;
        }

        let dedup_key = (
            platform.as_str().to_string(),
            device_id.to_ascii_lowercase(),
        );
        if !seen_devices.insert(dedup_key) {
            return Err(CoreError::coded(
                "DUPLICATE_CANVAS_DEVICE",
                format!(
                    "Duplicate device '{}:{}' in canvas target list.",
                    platform.as_str(),
                    device_id
                ),
            ));
        }

        let alias = match explicit_alias {
            Some(a) => {
                if !used_aliases.insert(a.to_ascii_lowercase()) {
                    return Err(CoreError::coded(
                        "DUPLICATE_CANVAS_ALIAS",
                        format!("Duplicate canvas alias '{a}'."),
                    ));
                }
                a
            }
            None => {
                let base = platform.default_alias_prefix();
                let count = prefix_counts.entry(base).or_insert(0);
                loop {
                    *count += 1;
                    let candidate = if *count == 1 {
                        base.to_string()
                    } else {
                        format!("{base}-{}", *count)
                    };
                    if used_aliases.insert(candidate.to_ascii_lowercase()) {
                        break candidate;
                    }
                }
            }
        };

        out.push(CanvasDeviceSpec {
            alias,
            platform,
            device_id,
        });
    }

    Ok(out)
}

/// Target selector component of a parsed [`CanvasRef`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CanvasRefTarget {
    Canonical {
        platform: CanvasPlatform,
        device_id: String,
    },
    Alias {
        alias: String,
    },
}

/// Parsed namespaced element reference (`android:<serial>:e2`, `android:192.168.1.10:5555:e2`, or `galaxy:e2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasRef {
    pub target: CanvasRefTarget,
    pub element_index: u32,
}

impl CanvasRef {
    pub fn parse(raw: &str) -> CoreResult<Self> {
        let trimmed = raw.trim();
        let Some((prefix, elem_raw)) = trimmed.rsplit_once(':') else {
            return Err(CoreError::coded(
                "INVALID_CANVAS_REF",
                format!(
                    "Invalid canvas ref {raw:?}: expected `<alias>:eN` or `<platform>:<device_id>:eN`."
                ),
            ));
        };

        let element_index = parse_element_number(elem_raw).ok_or_else(|| {
            CoreError::coded(
                "INVALID_CANVAS_REF",
                format!(
                    "Invalid element token {elem_raw:?} in canvas ref {raw:?}: expected `e1`..`e999999` (optional leading `@`)."
                ),
            )
        })?;

        let prefix_trimmed = prefix.trim();
        if prefix_trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_CANVAS_REF",
                format!("Invalid canvas ref {raw:?}: missing device target before ':'."),
            ));
        }

        if let Some((plat_str, dev_raw)) = prefix_trimmed.split_once(':')
            && let Some(platform) = CanvasPlatform::parse(plat_str)
        {
            let device_id = validate_canvas_device_id(dev_raw).map_err(|_| {
                CoreError::coded(
                    "INVALID_CANVAS_REF",
                    format!("Invalid device_id {dev_raw:?} in canvas ref {raw:?}."),
                )
            })?;
            return Ok(Self {
                target: CanvasRefTarget::Canonical {
                    platform,
                    device_id,
                },
                element_index,
            });
        }

        let alias = validate_canvas_alias(prefix_trimmed).map_err(|_| {
            CoreError::coded(
                "INVALID_CANVAS_REF",
                format!("Invalid device alias {prefix_trimmed:?} in canvas ref {raw:?}."),
            )
        })?;
        Ok(Self {
            target: CanvasRefTarget::Alias { alias },
            element_index,
        })
    }

    pub fn device_ref(&self) -> String {
        format!("@e{}", self.element_index)
    }

    pub fn ref_token(&self) -> String {
        format!("e{}", self.element_index)
    }

    pub fn resolve_device<'a>(
        &self,
        devices: &'a [CanvasDeviceSpec],
    ) -> CoreResult<&'a CanvasDeviceSpec> {
        match &self.target {
            CanvasRefTarget::Canonical {
                platform,
                device_id,
            } => {
                let exact: Vec<&CanvasDeviceSpec> = devices
                    .iter()
                    .filter(|d| {
                        d.platform == *platform && d.device_id.eq_ignore_ascii_case(device_id)
                    })
                    .collect();
                if exact.len() == 1 {
                    return Ok(exact[0]);
                }
                let family: Vec<&CanvasDeviceSpec> = devices
                    .iter()
                    .filter(|d| {
                        d.platform.matches_family(*platform)
                            && d.device_id.eq_ignore_ascii_case(device_id)
                    })
                    .collect();
                match family.len() {
                    1 => Ok(family[0]),
                    0 => Err(CoreError::coded(
                        "UNKNOWN_CANVAS_DEVICE",
                        format!(
                            "Canvas device '{}:{}' not found in active canvas.",
                            platform.as_str(),
                            device_id
                        ),
                    )),
                    _ => Err(CoreError::coded(
                        "AMBIGUOUS_CANVAS_REF",
                        format!(
                            "Canvas device '{}:{}' matched multiple active devices.",
                            platform.as_str(),
                            device_id
                        ),
                    )),
                }
            }
            CanvasRefTarget::Alias { alias } => resolve_device_target(alias, devices),
        }
    }
}

/// Parse `e12` or `@e12` (`1..=999_999`).
pub fn parse_element_number(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix('@').unwrap_or(trimmed);
    let digits = stripped
        .strip_prefix('e')
        .or_else(|| stripped.strip_prefix('E'))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num: u32 = digits.parse().ok()?;
    if (1..=999_999).contains(&num) {
        Some(num)
    } else {
        None
    }
}

/// Resolve a target string (`alias`, `platform:device_id`, or `device_id`) against `devices`.
pub fn resolve_device_target<'a>(
    target: &str,
    devices: &'a [CanvasDeviceSpec],
) -> CoreResult<&'a CanvasDeviceSpec> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded(
            "INVALID_CANVAS_TARGET",
            "Canvas target cannot be empty.",
        ));
    }

    let by_alias: Vec<&CanvasDeviceSpec> = devices
        .iter()
        .filter(|d| d.alias.eq_ignore_ascii_case(trimmed))
        .collect();
    if by_alias.len() == 1 {
        return Ok(by_alias[0]);
    }
    if by_alias.len() > 1 {
        return Err(CoreError::coded(
            "AMBIGUOUS_CANVAS_REF",
            format!("Canvas target {trimmed:?} matched multiple aliases."),
        ));
    }

    if let Some((plat_str, dev_id)) = trimmed.split_once(':')
        && let Some(platform) = CanvasPlatform::parse(plat_str)
    {
        let by_canon: Vec<&CanvasDeviceSpec> = devices
            .iter()
            .filter(|d| {
                d.platform.matches_family(platform) && d.device_id.eq_ignore_ascii_case(dev_id)
            })
            .collect();
        if by_canon.len() == 1 {
            return Ok(by_canon[0]);
        }
        if by_canon.len() > 1 {
            return Err(CoreError::coded(
                "AMBIGUOUS_CANVAS_REF",
                format!("Canvas target {trimmed:?} matched multiple devices."),
            ));
        }
    }

    let by_id: Vec<&CanvasDeviceSpec> = devices
        .iter()
        .filter(|d| d.device_id.eq_ignore_ascii_case(trimmed))
        .collect();
    match by_id.len() {
        1 => Ok(by_id[0]),
        0 => Err(CoreError::coded(
            "UNKNOWN_CANVAS_DEVICE",
            format!("Canvas target {trimmed:?} does not match any device in active canvas."),
        )),
        _ => Err(CoreError::coded(
            "AMBIGUOUS_CANVAS_REF",
            format!("Canvas target {trimmed:?} matched multiple device IDs."),
        )),
    }
}

/// Auto-tiling layout modes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasLayoutMode {
    #[default]
    Auto,
    Horizontal,
    Vertical,
    Grid,
}

impl CanvasLayoutMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
            Self::Grid => "grid",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "horizontal" | "row" | "strip" => Some(Self::Horizontal),
            "vertical" | "col" | "column" | "stack" => Some(Self::Vertical),
            "grid" => Some(Self::Grid),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasLayoutInfo {
    pub mode: CanvasLayoutMode,
    pub columns: u32,
    pub rows: u32,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub padding: u32,
    pub header_height: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasTileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub content_x: u32,
    pub content_y: u32,
    pub content_width: u32,
    pub content_height: u32,
    pub scale_x: f64,
    pub scale_y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanvasRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl CanvasRect {
    pub fn center(&self) -> (i32, i32) {
        (self.x + self.width / 2, self.y + self.height / 2)
    }
}

pub fn scale_tile_dimensions(src_w: u32, src_h: u32, max_dim: u32) -> (u32, u32) {
    let w = src_w.max(1);
    let h = src_h.max(1);
    let cap = max_dim.max(64);
    let longest = w.max(h);
    if longest <= cap {
        return (w, h);
    }
    let ratio = cap as f64 / longest as f64;
    let nw = ((w as f64 * ratio).round() as u32).max(1);
    let nh = ((h as f64 * ratio).round() as u32).max(1);
    (nw, nh)
}

pub fn compute_canvas_layout(
    tile_native_sizes: &[(u32, u32)],
    mode: CanvasLayoutMode,
    columns_override: Option<u32>,
    tile_max_dim: u32,
    padding: u32,
    header_height: u32,
) -> (CanvasLayoutInfo, Vec<CanvasTileRect>) {
    let n = tile_native_sizes.len();
    if n == 0 {
        return (
            CanvasLayoutInfo {
                mode,
                columns: 0,
                rows: 0,
                canvas_width: padding * 2,
                canvas_height: padding * 2,
                padding,
                header_height,
            },
            Vec::new(),
        );
    }

    let n_u32 = n as u32;
    let columns = match mode {
        CanvasLayoutMode::Horizontal => n_u32,
        CanvasLayoutMode::Vertical => 1,
        CanvasLayoutMode::Auto => {
            if n_u32 <= 3 {
                n_u32
            } else {
                (n as f64).sqrt().ceil() as u32
            }
        }
        CanvasLayoutMode::Grid => columns_override
            .unwrap_or_else(|| (n as f64).sqrt().ceil() as u32)
            .clamp(1, n_u32),
    };
    let rows = n_u32.div_ceil(columns);

    let scaled: Vec<(u32, u32)> = tile_native_sizes
        .iter()
        .map(|&(w, h)| scale_tile_dimensions(w, h, tile_max_dim))
        .collect();

    let mut col_widths = vec![0u32; columns as usize];
    let mut row_heights = vec![0u32; rows as usize];
    for (idx, &(sw, sh)) in scaled.iter().enumerate() {
        let c = idx % (columns as usize);
        let r = idx / (columns as usize);
        col_widths[c] = col_widths[c].max(sw);
        row_heights[r] = row_heights[r].max(sh + header_height);
    }

    let mut col_x = vec![0u32; columns as usize];
    let mut cur_x = padding;
    for c in 0..(columns as usize) {
        col_x[c] = cur_x;
        cur_x = cur_x.saturating_add(col_widths[c]).saturating_add(padding);
    }
    let canvas_width = cur_x;

    let mut row_y = vec![0u32; rows as usize];
    let mut cur_y = padding;
    for r in 0..(rows as usize) {
        row_y[r] = cur_y;
        cur_y = cur_y.saturating_add(row_heights[r]).saturating_add(padding);
    }
    let canvas_height = cur_y;

    let mut rects = Vec::with_capacity(n);
    for (idx, (&(nw, nh), &(sw, sh))) in tile_native_sizes.iter().zip(scaled.iter()).enumerate() {
        let c = idx % (columns as usize);
        let r = idx / (columns as usize);
        let x = col_x[c];
        let y = row_y[r];
        let content_x = x;
        let content_y = y.saturating_add(header_height);
        let denom_w = nw.max(1) as f64;
        let denom_h = nh.max(1) as f64;
        let scale_x = ((sw as f64 / denom_w) * 10_000.0).round() / 10_000.0;
        let scale_y = ((sh as f64 / denom_h) * 10_000.0).round() / 10_000.0;

        rects.push(CanvasTileRect {
            x,
            y,
            width: sw,
            height: sh + header_height,
            content_x,
            content_y,
            content_width: sw,
            content_height: sh,
            scale_x,
            scale_y,
        });
    }

    (
        CanvasLayoutInfo {
            mode,
            columns,
            rows,
            canvas_width,
            canvas_height,
            padding,
            header_height,
        },
        rects,
    )
}

pub fn project_bounds_to_canvas(
    device_bounds: CanvasRect,
    device_width: u32,
    device_height: u32,
    tile: &CanvasTileRect,
) -> CanvasRect {
    let dw = device_width.max(1) as f64;
    let dh = device_height.max(1) as f64;
    let sx = tile.content_width as f64 / dw;
    let sy = tile.content_height as f64 / dh;

    let min_x = tile.content_x as i32;
    let min_y = tile.content_y as i32;
    let max_x = (tile.content_x + tile.content_width) as i32;
    let max_y = (tile.content_y + tile.content_height) as i32;

    let x0 = (min_x + (device_bounds.x as f64 * sx).round() as i32).clamp(min_x, max_x);
    let y0 = (min_y + (device_bounds.y as f64 * sy).round() as i32).clamp(min_y, max_y);
    let x1 = (min_x + ((device_bounds.x + device_bounds.width) as f64 * sx).round() as i32)
        .clamp(x0, max_x);
    let y1 = (min_y + ((device_bounds.y + device_bounds.height) as f64 * sy).round() as i32)
        .clamp(y0, max_y);

    CanvasRect {
        x: x0,
        y: y0,
        width: (x1 - x0).max(0),
        height: (y1 - y0).max(0),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasTileStatus {
    Ok,
    Timeout,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasTile {
    pub index: usize,
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub status: CanvasTileStatus,
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    pub duration_ms: u64,
    pub device_width: u32,
    pub device_height: u32,
    pub element_count: usize,
    pub tile_rect: CanvasTileRect,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasElement {
    pub canvas_ref: String,
    pub alias_ref: String,
    pub device_ref: String,
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub role: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    pub source: String,
    pub device_bounds: CanvasRect,
    pub canvas_bounds: CanvasRect,
    pub clickable: bool,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasObserveOptions {
    #[serde(default)]
    pub devices: Vec<CanvasDeviceSpec>,
    #[serde(default)]
    pub layout: CanvasLayoutMode,
    pub columns: Option<u32>,
    pub tile_max_dim: Option<u32>,
    pub per_device_timeout_ms: Option<u64>,
    pub max_concurrency: Option<usize>,
    pub output_path: Option<String>,
    #[serde(default)]
    pub restrict_output_to_runtime: bool,
    #[serde(default = "default_true")]
    pub include_image: bool,
    pub elements_mode: Option<String>,
    #[serde(default)]
    pub som: bool,
    #[serde(default)]
    pub grid: bool,
    pub session_key: Option<String>,
    #[serde(default)]
    pub include_lucy_vd_events: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for CanvasObserveOptions {
    fn default() -> Self {
        Self {
            devices: Vec::new(),
            layout: CanvasLayoutMode::Auto,
            columns: None,
            tile_max_dim: Some(DEFAULT_CANVAS_TILE_MAX_DIM),
            per_device_timeout_ms: Some(DEFAULT_CANVAS_TIMEOUT_MS),
            max_concurrency: Some(DEFAULT_CANVAS_MAX_CONCURRENCY),
            output_path: None,
            restrict_output_to_runtime: false,
            include_image: true,
            elements_mode: None,
            som: false,
            grid: false,
            session_key: None,
            include_lucy_vd_events: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasObservation {
    pub schema: String,
    pub ok: bool,
    pub all_ok: bool,
    pub partial_failure: bool,
    pub outcome: String,
    pub canvas_id: String,
    pub timestamp: String,
    pub duration_ms: u64,
    pub succeeded_count: usize,
    pub failed_count: usize,
    pub layout: CanvasLayoutInfo,
    pub tiles: Vec<CanvasTile>,
    pub element_count: usize,
    pub elements: Vec<CanvasElement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_image: Option<InlineImageBlock>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lucy_vd_events: Vec<LucyVdCanvasEvent>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CanvasActionItem {
    pub target: Option<String>,
    pub action: String,
    #[serde(rename = "ref")]
    pub element_ref: Option<String>,
    pub selector: Option<Value>,
    pub label: Option<String>,
    pub text: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    pub direction: Option<String>,
    pub key: Option<String>,
    pub button: Option<String>,
    pub package: Option<String>,
    pub bundle_id: Option<String>,
    pub duration: Option<f64>,
    pub hold: Option<f64>,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub submit: bool,
    #[serde(default)]
    pub confirm_risky: bool,
    pub request_id: Option<String>,
    pub observation_id: Option<String>,
    pub session_key: Option<String>,
    pub control_epoch: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CanvasActRequest {
    #[serde(default)]
    pub devices: Vec<CanvasDeviceSpec>,
    #[serde(default)]
    pub actions: Vec<CanvasActionItem>,
    pub per_device_timeout_ms: Option<u64>,
    pub max_concurrency: Option<usize>,
    #[serde(default)]
    pub observe_after: bool,
    pub session_key: Option<String>,
    #[serde(default)]
    pub include_lucy_vd_events: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasActionResult {
    pub index: usize,
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canvas_ref: Option<String>,
    pub ok: bool,
    pub outcome: String,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasActReport {
    pub schema: String,
    pub ok: bool,
    pub partial_ok: bool,
    pub outcome: String,
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub duration_ms: u64,
    pub results: Vec<CanvasActionResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observe_after: Option<CanvasObservation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lucy_vd_events: Vec<LucyVdCanvasEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasDeviceStatus {
    pub alias: String,
    pub platform: CanvasPlatform,
    pub device_id: String,
    pub ok: bool,
    pub status: CanvasTileStatus,
    pub control_enabled: bool,
    pub estopped: bool,
    pub tainted: bool,
    pub quarantined: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock_owner: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasStatusReport {
    pub schema: String,
    pub ok: bool,
    pub outcome: String,
    pub device_count: usize,
    pub devices: Vec<CanvasDeviceStatus>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lucy_vd_events: Vec<LucyVdCanvasEvent>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LucyVdCanvasEvent {
    pub schema: String,
    pub event_id: String,
    pub seq: u64,
    pub timestamp: String,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canvas_id: Option<String>,
    pub payload: Value,
}

impl CanvasObservation {
    pub fn to_lucy_vd_snapshot_event(&self, seq: u64) -> LucyVdCanvasEvent {
        LucyVdCanvasEvent {
            schema: LUCY_VD_EVENT_SCHEMA.to_string(),
            event_id: format!("evt-{}", Uuid::new_v4().simple()),
            seq,
            timestamp: self.timestamp.clone(),
            event_type: "canvas.snapshot".to_string(),
            canvas_id: Some(self.canvas_id.clone()),
            payload: json!({
                "ok": self.ok,
                "partial_failure": self.partial_failure,
                "layout": self.layout,
                "tiles": self.tiles,
                "element_count": self.element_count,
                "screenshot_path": self.screenshot_path,
                "screenshot_sha256": self.screenshot_sha256,
            }),
        }
    }
}

impl CanvasActReport {
    pub fn to_lucy_vd_action_events(&self, start_seq: u64) -> Vec<LucyVdCanvasEvent> {
        let ts = Utc::now().to_rfc3339();
        self.results
            .iter()
            .enumerate()
            .map(|(i, res)| LucyVdCanvasEvent {
                schema: LUCY_VD_EVENT_SCHEMA.to_string(),
                event_id: format!("evt-{}", Uuid::new_v4().simple()),
                seq: start_seq + i as u64,
                timestamp: ts.clone(),
                event_type: "tile.action".to_string(),
                canvas_id: self.observe_after.as_ref().map(|o| o.canvas_id.clone()),
                payload: json!({
                    "index": res.index,
                    "alias": res.alias,
                    "platform": res.platform,
                    "device_id": res.device_id,
                    "action": res.action,
                    "canvas_ref": res.canvas_ref,
                    "ok": res.ok,
                    "outcome": res.outcome,
                    "duration_ms": res.duration_ms,
                    "error_code": res.error_code,
                }),
            })
            .collect()
    }
}

impl CanvasStatusReport {
    pub fn to_lucy_vd_status_events(&self, start_seq: u64) -> Vec<LucyVdCanvasEvent> {
        let ts = Utc::now().to_rfc3339();
        self.devices
            .iter()
            .enumerate()
            .map(|(i, dev)| LucyVdCanvasEvent {
                schema: LUCY_VD_EVENT_SCHEMA.to_string(),
                event_id: format!("evt-{}", Uuid::new_v4().simple()),
                seq: start_seq + i as u64,
                timestamp: ts.clone(),
                event_type: "tile.status".to_string(),
                canvas_id: None,
                payload: json!({
                    "alias": dev.alias,
                    "platform": dev.platform,
                    "device_id": dev.device_id,
                    "status": dev.status,
                    "control_enabled": dev.control_enabled,
                    "estopped": dev.estopped,
                    "tainted": dev.tainted,
                    "quarantined": dev.quarantined,
                    "lock_owner": dev.lock_owner,
                }),
            })
            .collect()
    }
}

fn fill_rect(img: &mut RgbaImage, x: u32, y: u32, w: u32, h: u32, color: Rgba<u8>) {
    let max_x = x.saturating_add(w).min(img.width());
    let max_y = y.saturating_add(h).min(img.height());
    for py in y..max_y {
        for px in x..max_x {
            img.put_pixel(px, py, color);
        }
    }
}

fn stroke_rect(
    img: &mut RgbaImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    color: Rgba<u8>,
) {
    if w == 0 || h == 0 || thickness == 0 {
        return;
    }
    fill_rect(img, x, y, w, thickness, color);
    fill_rect(
        img,
        x,
        y.saturating_add(h).saturating_sub(thickness),
        w,
        thickness,
        color,
    );
    fill_rect(img, x, y, thickness, h, color);
    fill_rect(
        img,
        x.saturating_add(w).saturating_sub(thickness),
        y,
        thickness,
        h,
        color,
    );
}

fn accent_color(platform: CanvasPlatform, status: CanvasTileStatus) -> Rgba<u8> {
    match status {
        CanvasTileStatus::Timeout => Rgba([245, 158, 11, 255]),
        CanvasTileStatus::Error => Rgba([239, 68, 68, 255]),
        CanvasTileStatus::Ok => {
            if platform.is_ios() {
                Rgba([58, 92, 255, 255])
            } else {
                Rgba([16, 185, 129, 255])
            }
        }
    }
}

/// Render the multi-device canvas composite directly into an in-memory [`RgbaImage`].
pub fn render_canvas_composite_image(
    layout: &CanvasLayoutInfo,
    tiles: &[CanvasTile],
    tile_images: &[Option<RgbaImage>],
) -> RgbaImage {
    let cw = layout.canvas_width.max(1);
    let ch = layout.canvas_height.max(1);
    let mut canvas = RgbaImage::from_pixel(cw, ch, Rgba([17, 19, 24, 255]));

    for (idx, tile) in tiles.iter().enumerate() {
        let r = &tile.tile_rect;
        let accent = accent_color(tile.platform, tile.status);
        fill_rect(
            &mut canvas,
            r.x,
            r.y,
            r.width,
            layout.header_height,
            Rgba([28, 33, 44, 255]),
        );
        fill_rect(
            &mut canvas,
            r.x + 8,
            r.y + 10,
            10,
            layout.header_height.saturating_sub(20).max(8),
            accent,
        );

        if let Some(Some(src_img)) = tile_images.get(idx) {
            let resized =
                if src_img.width() == r.content_width && src_img.height() == r.content_height {
                    src_img.clone()
                } else {
                    image::imageops::resize(
                        src_img,
                        r.content_width.max(1),
                        r.content_height.max(1),
                        FilterType::Triangle,
                    )
                };
            image::imageops::overlay(
                &mut canvas,
                &resized,
                i64::from(r.content_x),
                i64::from(r.content_y),
            );
        } else {
            let bg = match tile.status {
                CanvasTileStatus::Timeout => Rgba([44, 34, 18, 255]),
                CanvasTileStatus::Error => Rgba([48, 22, 26, 255]),
                CanvasTileStatus::Ok => Rgba([30, 34, 42, 255]),
            };
            fill_rect(
                &mut canvas,
                r.content_x,
                r.content_y,
                r.content_width,
                r.content_height,
                bg,
            );
            let bar_w = (r.content_width / 2).max(20);
            let bar_x = r.content_x + (r.content_width.saturating_sub(bar_w)) / 2;
            let bar_y = r.content_y + r.content_height / 2;
            fill_rect(
                &mut canvas,
                bar_x,
                bar_y.saturating_sub(3),
                bar_w,
                6,
                accent,
            );
        }

        stroke_rect(&mut canvas, r.x, r.y, r.width, r.height, 2, accent);
    }

    canvas
}

pub fn render_canvas_composite_png(
    layout: &CanvasLayoutInfo,
    tiles: &[CanvasTile],
    tile_images: &[Option<RgbaImage>],
) -> CoreResult<Vec<u8>> {
    let canvas = render_canvas_composite_image(layout, tiles, tile_images);
    let mut png_bytes = Vec::new();
    let mut cursor = Cursor::new(&mut png_bytes);
    image::DynamicImage::ImageRgba8(canvas)
        .write_to(&mut cursor, ImageFormat::Png)
        .map_err(|e| CoreError::coded("CANVAS_ENCODE_FAILED", format!("PNG encode failed: {e}")))?;
    Ok(png_bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn encode_inline_jpeg_or_png_from_rgba(
    canvas: RgbaImage,
    fallback_png: &[u8],
) -> Option<InlineImageBlock> {
    let mut jpg = Vec::new();
    let mut cursor = Cursor::new(&mut jpg);
    if image::DynamicImage::ImageRgba8(canvas)
        .to_rgb8()
        .write_to(&mut cursor, ImageFormat::Jpeg)
        .is_ok()
        && !jpg.is_empty()
    {
        return Some(InlineImageBlock {
            block_type: "image".to_string(),
            data: base64::engine::general_purpose::STANDARD.encode(&jpg),
            mime_type: "image/jpeg".to_string(),
        });
    }
    Some(InlineImageBlock {
        block_type: "image".to_string(),
        data: base64::engine::general_purpose::STANDARD.encode(fallback_png),
        mime_type: "image/png".to_string(),
    })
}

fn resolve_canvas_output_path(
    runtime_dir: &Path,
    canvas_id: &str,
    requested: Option<&str>,
    restrict_to_runtime: bool,
) -> CoreResult<PathBuf> {
    let canvas_dir = ensure_private_dir(&runtime_dir.join("canvas"))?;
    let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(canvas_dir.join(format!("{canvas_id}.png")));
    };
    if restrict_to_runtime {
        validate_mcp_output_path(raw, &canvas_dir, ".png")
    } else {
        Ok(PathBuf::from(raw))
    }
}

fn load_rgba_from_payload_and_image(
    payload: &Value,
    inline: Option<&InlineImageBlock>,
) -> Option<RgbaImage> {
    if let Some(path) = payload
        .get("image_path")
        .or_else(|| payload.get("screenshot_path"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        && let Ok(img) = image::open(path)
    {
        return Some(img.to_rgba8());
    }
    if let Some(block) = inline
        && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(&block.data)
        && let Ok(img) = image::load_from_memory(&raw)
    {
        return Some(img.to_rgba8());
    }
    None
}

fn extract_bounds_from_element_json(v: &Value) -> CanvasRect {
    let b = v.get("bounds");
    let x = b
        .and_then(|o| o.get("x"))
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;
    let y = b
        .and_then(|o| o.get("y"))
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;
    let width = b
        .and_then(|o| o.get("width"))
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;
    let height = b
        .and_then(|o| o.get("height"))
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;
    CanvasRect {
        x,
        y,
        width,
        height,
    }
}

/// Multi-device `--canvas` orchestrator layered cleanly atop [`AndroidClient`] and optional
/// heterogeneous [`DriverRegistry`].
pub struct CanvasOrchestrator {
    client: Arc<AndroidClient>,
    registry: Option<Arc<DriverRegistry>>,
    device_clients: Mutex<HashMap<String, Arc<AndroidClient>>>,
}

impl CanvasOrchestrator {
    pub fn new(client: Arc<AndroidClient>) -> Self {
        Self {
            client,
            registry: None,
            device_clients: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_registry(mut self, registry: Arc<DriverRegistry>) -> Self {
        self.registry = Some(registry);
        self
    }

    pub fn client(&self) -> &Arc<AndroidClient> {
        &self.client
    }

    fn client_for_device(&self, spec: &CanvasDeviceSpec) -> Arc<AndroidClient> {
        let key = format!(
            "{}:{}",
            spec.platform.as_str(),
            spec.device_id.to_ascii_lowercase()
        );
        let mut cache = self.device_clients.lock().unwrap();
        if let Some(existing) = cache.get(&key) {
            return Arc::clone(existing);
        }
        let isolated = Arc::new(self.client.for_canvas_device(&spec.device_id));
        cache.insert(key, Arc::clone(&isolated));
        isolated
    }

    fn find_driver(&self, spec: &CanvasDeviceSpec) -> Option<Arc<dyn DeviceDriver>> {
        let reg = self.registry.as_ref()?;
        reg.resolve(Some(&spec.device_id)).ok()
    }

    pub fn resolve_devices(
        &self,
        requested: &[CanvasDeviceSpec],
    ) -> CoreResult<Vec<CanvasDeviceSpec>> {
        if !requested.is_empty() {
            return Ok(requested.to_vec());
        }
        if let Some(ref reg) = self.registry
            && !reg.is_empty()
        {
            let specs: Vec<String> = reg
                .list()
                .iter()
                .filter_map(|d| {
                    let s = d.serial()?;
                    Some(format!("{}:{s}", d.platform().as_str()))
                })
                .collect();
            if !specs.is_empty() {
                return parse_canvas_device_specs(&specs, CanvasPlatform::Android);
            }
        }
        let default_serial = self
            .client
            .configured_serial()
            .unwrap_or(crate::backend::MOCK_DEVICE_SERIAL);
        let plat = CanvasPlatform::from_device_platform(DevicePlatform::from_android_serial(Some(
            default_serial,
        )));
        Ok(vec![CanvasDeviceSpec {
            alias: plat.default_alias_prefix().to_string(),
            platform: plat,
            device_id: default_serial.to_string(),
        }])
    }

    /// Observe all target devices concurrently with per-device timeout and strict failure isolation.
    pub async fn observe(&self, opts: &CanvasObserveOptions) -> CoreResult<CanvasObservation> {
        let started = Instant::now();
        let devices = self.resolve_devices(&opts.devices)?;
        let timeout_ms = opts
            .per_device_timeout_ms
            .unwrap_or(DEFAULT_CANVAS_TIMEOUT_MS)
            .max(10);
        let max_conc = opts
            .max_concurrency
            .unwrap_or(DEFAULT_CANVAS_MAX_CONCURRENCY)
            .max(1);
        let tile_max_dim = opts
            .tile_max_dim
            .unwrap_or(DEFAULT_CANVAS_TILE_MAX_DIM)
            .max(64);
        let sem = Arc::new(Semaphore::new(max_conc));

        enum TileFetch {
            Ok {
                payload: Value,
                image: Option<RgbaImage>,
                duration_ms: u64,
            },
            Timeout {
                duration_ms: u64,
            },
            Err {
                code: String,
                message: String,
                outcome: &'static str,
                duration_ms: u64,
            },
        }

        let mut join_set: JoinSet<(usize, TileFetch)> = JoinSet::new();
        for (idx, spec) in devices.iter().enumerate() {
            let client = self.client_for_device(spec);
            let driver = self.find_driver(spec);
            let sem = Arc::clone(&sem);
            let spec_owned = spec.clone();
            let elements_mode = opts.elements_mode.clone();
            let som = opts.som;
            let grid = opts.grid;
            join_set.spawn(async move {
                let Ok(_permit) = sem.acquire_owned().await else {
                    return (
                        idx,
                        TileFetch::Err {
                            code: "CANVAS_SEMAPHORE_CLOSED".into(),
                            message: "Canvas semaphore closed.".into(),
                            outcome: Outcome::NotSent.as_str(),
                            duration_ms: 0,
                        },
                    );
                };
                let dev_started = Instant::now();
                let obs_opts = ObserveOptions {
                    serial: Some(spec_owned.device_id.clone()),
                    elements_mode,
                    max_dim: Some(tile_max_dim),
                    som,
                    grid,
                    include_image: true,
                    ..Default::default()
                };

                let fut = async {
                    if let Some(drv) = driver {
                        let params = serde_json::to_value(&obs_opts)?;
                        let res = drv.observe(&params).await?;
                        Ok::<(Value, Option<InlineImageBlock>), CoreError>((res.payload, res.image))
                    } else {
                        client.observe(&obs_opts).await
                    }
                };

                match tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await {
                    Ok(Ok((payload, inline))) => {
                        let image = load_rgba_from_payload_and_image(&payload, inline.as_ref());
                        (
                            idx,
                            TileFetch::Ok {
                                payload,
                                image,
                                duration_ms: dev_started.elapsed().as_millis() as u64,
                            },
                        )
                    }
                    Ok(Err(e)) => (
                        idx,
                        TileFetch::Err {
                            code: e.code().to_string(),
                            message: e.to_string(),
                            outcome: e.outcome().as_str(),
                            duration_ms: dev_started.elapsed().as_millis() as u64,
                        },
                    ),
                    Err(_) => (
                        idx,
                        TileFetch::Timeout {
                            duration_ms: dev_started.elapsed().as_millis() as u64,
                        },
                    ),
                }
            });
        }

        let mut fetched: Vec<Option<TileFetch>> = (0..devices.len()).map(|_| None).collect();
        while let Some(res) = join_set.join_next().await {
            if let Ok((idx, item)) = res {
                fetched[idx] = Some(item);
            }
        }

        let mut native_sizes = Vec::with_capacity(devices.len());
        for item in &fetched {
            match item {
                Some(TileFetch::Ok { payload, image, .. }) => {
                    let w = image
                        .as_ref()
                        .map(RgbaImage::width)
                        .or_else(|| {
                            payload
                                .get("width")
                                .and_then(Value::as_u64)
                                .map(|v| v as u32)
                        })
                        .unwrap_or(PLACEHOLDER_TILE_WIDTH)
                        .max(1);
                    let h = image
                        .as_ref()
                        .map(RgbaImage::height)
                        .or_else(|| {
                            payload
                                .get("height")
                                .and_then(Value::as_u64)
                                .map(|v| v as u32)
                        })
                        .unwrap_or(PLACEHOLDER_TILE_HEIGHT)
                        .max(1);
                    native_sizes.push((w, h));
                }
                _ => native_sizes.push((PLACEHOLDER_TILE_WIDTH, PLACEHOLDER_TILE_HEIGHT)),
            }
        }

        let (layout, tile_rects) = compute_canvas_layout(
            &native_sizes,
            opts.layout,
            opts.columns,
            tile_max_dim,
            DEFAULT_CANVAS_PADDING_PX,
            DEFAULT_CANVAS_HEADER_PX,
        );

        let mut tiles = Vec::with_capacity(devices.len());
        let mut tile_images: Vec<Option<RgbaImage>> = Vec::with_capacity(devices.len());
        let mut elements = Vec::new();
        let mut succeeded_count = 0usize;
        let mut failed_count = 0usize;

        for (idx, (spec, rect)) in devices.iter().zip(tile_rects).enumerate() {
            match fetched[idx].take() {
                Some(TileFetch::Ok {
                    payload,
                    image,
                    duration_ms,
                }) => {
                    succeeded_count += 1;
                    let dev_w = payload
                        .get("width")
                        .and_then(Value::as_u64)
                        .map(|v| v as u32)
                        .or_else(|| image.as_ref().map(RgbaImage::width))
                        .unwrap_or(PLACEHOLDER_TILE_WIDTH)
                        .max(1);
                    let dev_h = payload
                        .get("height")
                        .and_then(Value::as_u64)
                        .map(|v| v as u32)
                        .or_else(|| image.as_ref().map(RgbaImage::height))
                        .unwrap_or(PLACEHOLDER_TILE_HEIGHT)
                        .max(1);

                    let raw_els = payload
                        .get("elements")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let el_count = raw_els.len();

                    for (el_idx, el) in raw_els.iter().enumerate() {
                        let raw_ref = el.get("ref").and_then(Value::as_str).unwrap_or("");
                        let ref_num = parse_element_number(raw_ref).unwrap_or((el_idx + 1) as u32);
                        let dev_bounds = extract_bounds_from_element_json(el);
                        let canvas_bounds =
                            project_bounds_to_canvas(dev_bounds, dev_w, dev_h, &rect);
                        elements.push(CanvasElement {
                            canvas_ref: spec.canonical_ref(ref_num),
                            alias_ref: spec.alias_ref(ref_num),
                            device_ref: format!("@e{ref_num}"),
                            alias: spec.alias.clone(),
                            platform: spec.platform,
                            device_id: spec.device_id.clone(),
                            role: el
                                .get("role")
                                .and_then(Value::as_str)
                                .unwrap_or("element")
                                .to_string(),
                            label: el
                                .get("label")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            value: el
                                .get("value")
                                .and_then(Value::as_str)
                                .map(ToString::to_string),
                            identifier: el
                                .get("resource_id")
                                .or_else(|| el.get("identifier"))
                                .and_then(Value::as_str)
                                .map(ToString::to_string),
                            source: el
                                .get("source")
                                .and_then(Value::as_str)
                                .unwrap_or("ax")
                                .to_string(),
                            device_bounds: dev_bounds,
                            canvas_bounds,
                            clickable: el.get("clickable").and_then(Value::as_bool).unwrap_or(true),
                            enabled: el.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                        });
                    }

                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Ok,
                        outcome: Outcome::Done.as_str().to_string(),
                        observation_id: payload
                            .get("observation_id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        duration_ms,
                        device_width: dev_w,
                        device_height: dev_h,
                        element_count: el_count,
                        tile_rect: rect,
                        screenshot_path: payload
                            .get("image_path")
                            .or_else(|| payload.get("screenshot_path"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        screenshot_sha256: payload
                            .get("sha256")
                            .or_else(|| payload.get("screenshot_sha256"))
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        error_code: None,
                        error_message: None,
                    });
                    tile_images.push(image);
                }
                Some(TileFetch::Timeout { duration_ms }) => {
                    failed_count += 1;
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Timeout,
                        outcome: Outcome::Unknown.as_str().to_string(),
                        observation_id: None,
                        duration_ms,
                        device_width: PLACEHOLDER_TILE_WIDTH,
                        device_height: PLACEHOLDER_TILE_HEIGHT,
                        element_count: 0,
                        tile_rect: rect,
                        screenshot_path: None,
                        screenshot_sha256: None,
                        error_code: Some("CANVAS_DEVICE_TIMEOUT".to_string()),
                        error_message: Some(format!(
                            "Device '{}' timed out after {}ms during canvas observe.",
                            spec.alias, timeout_ms
                        )),
                    });
                    tile_images.push(None);
                }
                Some(TileFetch::Err {
                    code,
                    message,
                    outcome,
                    duration_ms,
                }) => {
                    failed_count += 1;
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Error,
                        outcome: outcome.to_string(),
                        observation_id: None,
                        duration_ms,
                        device_width: PLACEHOLDER_TILE_WIDTH,
                        device_height: PLACEHOLDER_TILE_HEIGHT,
                        element_count: 0,
                        tile_rect: rect,
                        screenshot_path: None,
                        screenshot_sha256: None,
                        error_code: Some(code),
                        error_message: Some(message),
                    });
                    tile_images.push(None);
                }
                None => {
                    failed_count += 1;
                    tiles.push(CanvasTile {
                        index: idx,
                        alias: spec.alias.clone(),
                        platform: spec.platform,
                        device_id: spec.device_id.clone(),
                        status: CanvasTileStatus::Error,
                        outcome: Outcome::Unknown.as_str().to_string(),
                        observation_id: None,
                        duration_ms: 0,
                        device_width: PLACEHOLDER_TILE_WIDTH,
                        device_height: PLACEHOLDER_TILE_HEIGHT,
                        element_count: 0,
                        tile_rect: rect,
                        screenshot_path: None,
                        screenshot_sha256: None,
                        error_code: Some("CANVAS_TASK_ABORTED".to_string()),
                        error_message: Some("Canvas observe worker aborted.".to_string()),
                    });
                    tile_images.push(None);
                }
            }
        }

        let canvas_id = format!("canvas-{}", Uuid::new_v4().simple());
        let include_image = opts.include_image;
        let layout_for_render = layout.clone();
        let tiles_for_render = tiles.clone();
        let (png_bytes, screenshot_sha256, inline_image) = tokio::task::spawn_blocking(
            move || -> CoreResult<(Vec<u8>, String, Option<InlineImageBlock>)> {
                let canvas_rgba = render_canvas_composite_image(
                    &layout_for_render,
                    &tiles_for_render,
                    &tile_images,
                );
                let mut png_bytes = Vec::new();
                let mut cursor = Cursor::new(&mut png_bytes);
                image::DynamicImage::ImageRgba8(canvas_rgba.clone())
                    .write_to(&mut cursor, ImageFormat::Png)
                    .map_err(|e| {
                        CoreError::coded("CANVAS_ENCODE_FAILED", format!("PNG encode failed: {e}"))
                    })?;
                let screenshot_sha256 = sha256_hex(&png_bytes);
                let inline_image = if include_image {
                    encode_inline_jpeg_or_png_from_rgba(canvas_rgba, &png_bytes)
                } else {
                    None
                };
                Ok((png_bytes, screenshot_sha256, inline_image))
            },
        )
        .await
        .map_err(|e| {
            CoreError::coded(
                "CANVAS_ENCODE_FAILED",
                format!("Canvas render worker failed: {e}"),
            )
        })??;
        let out_path = resolve_canvas_output_path(
            self.client.runtime_dir(),
            &canvas_id,
            opts.output_path.as_deref(),
            opts.restrict_output_to_runtime,
        )?;
        write_private_bytes(&out_path, &png_bytes)?;

        let all_ok = failed_count == 0;
        let ok = succeeded_count > 0 || devices.is_empty();
        let partial_failure = succeeded_count > 0 && failed_count > 0;
        let outcome = if all_ok {
            Outcome::Done.as_str()
        } else if tiles.iter().any(|t| t.outcome == Outcome::Unknown.as_str()) {
            Outcome::Unknown.as_str()
        } else {
            Outcome::NotSent.as_str()
        };

        let mut obs = CanvasObservation {
            schema: CANVAS_SCHEMA_VERSION.to_string(),
            ok,
            all_ok,
            partial_failure,
            outcome: outcome.to_string(),
            canvas_id,
            timestamp: Utc::now().to_rfc3339(),
            duration_ms: started.elapsed().as_millis() as u64,
            succeeded_count,
            failed_count,
            layout,
            tiles,
            element_count: elements.len(),
            elements,
            screenshot_path: Some(out_path.display().to_string()),
            screenshot_sha256: Some(screenshot_sha256),
            inline_image,
            lucy_vd_events: Vec::new(),
        };
        if opts.include_lucy_vd_events {
            obs.lucy_vd_events.push(obs.to_lucy_vd_snapshot_event(1));
        }
        Ok(obs)
    }

    /// Execute targeted actions across multiple devices concurrently with per-device ordering and
    /// strict failure isolation.
    pub async fn act(&self, req: &CanvasActRequest) -> CoreResult<CanvasActReport> {
        let started = Instant::now();
        let devices = self.resolve_devices(&req.devices)?;
        if req.actions.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                "canvas act requires at least one action in `actions`.",
            ));
        }

        let timeout_ms = req
            .per_device_timeout_ms
            .unwrap_or(DEFAULT_CANVAS_TIMEOUT_MS)
            .max(10);
        let max_conc = req
            .max_concurrency
            .unwrap_or(DEFAULT_CANVAS_MAX_CONCURRENCY)
            .max(1);

        struct ResolvedAction {
            index: usize,
            spec: CanvasDeviceSpec,
            canvas_ref_raw: Option<String>,
            android_action: AndroidAction,
        }

        let mut results: Vec<Option<CanvasActionResult>> =
            (0..req.actions.len()).map(|_| None).collect();
        let mut per_device_queues: BTreeMap<String, Vec<ResolvedAction>> = BTreeMap::new();

        for (idx, item) in req.actions.iter().enumerate() {
            let resolution: CoreResult<(CanvasDeviceSpec, Option<String>, Option<String>)> =
                (|| {
                    let parsed_ref = match item.element_ref.as_deref() {
                        Some(raw) if raw.contains(':') => {
                            Some((raw.to_string(), CanvasRef::parse(raw)?))
                        }
                        _ => None,
                    };

                    let spec_from_ref = match &parsed_ref {
                        Some((_, cref)) => Some(cref.resolve_device(&devices)?.clone()),
                        None => None,
                    };
                    let spec_from_target = match item.target.as_deref() {
                        Some(t) if !t.trim().is_empty() => {
                            Some(resolve_device_target(t, &devices)?.clone())
                        }
                        _ => None,
                    };

                    let spec = match (spec_from_target, spec_from_ref) {
                        (Some(t), Some(r)) => {
                            if !t.device_id.eq_ignore_ascii_case(&r.device_id)
                                || !t.alias.eq_ignore_ascii_case(&r.alias)
                            {
                                return Err(CoreError::coded(
                                    "CANVAS_TARGET_MISMATCH",
                                    format!(
                                        "Action target '{}' disagrees with namespaced ref device '{}'.",
                                        t.alias, r.alias
                                    ),
                                ));
                            }
                            t
                        }
                        (Some(t), None) => t,
                        (None, Some(r)) => r,
                        (None, None) => {
                            if devices.len() == 1 {
                                devices[0].clone()
                            } else {
                                return Err(CoreError::coded(
                                    "MISSING_CANVAS_TARGET",
                                    "Canvas action must specify `target` or a namespaced `ref` (e.g. `android:e1`) when multiple devices are active.",
                                ));
                            }
                        }
                    };

                    let local_ref = match parsed_ref {
                        Some((_, cref)) => Some(cref.device_ref()),
                        None => item.element_ref.clone(),
                    };
                    let raw_canvas_ref = item
                        .element_ref
                        .as_deref()
                        .filter(|r| r.contains(':'))
                        .map(ToString::to_string);
                    Ok((spec, local_ref, raw_canvas_ref))
                })();

            match resolution {
                Ok((spec, local_ref, raw_canvas_ref)) => {
                    let android_action = AndroidAction {
                        action: item.action.clone(),
                        serial: Some(spec.device_id.clone()),
                        element_ref: local_ref,
                        selector: item.selector.clone(),
                        label: item.label.clone(),
                        text: item.text.clone(),
                        x: item.x,
                        y: item.y,
                        x2: item.x2,
                        y2: item.y2,
                        direction: item.direction.clone(),
                        key: item.key.clone(),
                        button: item.button.clone(),
                        package: item.package.clone().or_else(|| item.bundle_id.clone()),
                        duration: item.duration,
                        hold: item.hold,
                        clear: item.clear,
                        submit: item.submit,
                        confirm_risky: item.confirm_risky,
                        request_id: item.request_id.clone(),
                        observation_id: item.observation_id.clone(),
                        session_key: item.session_key.clone().or_else(|| req.session_key.clone()),
                        control_epoch: item.control_epoch,
                        ..Default::default()
                    };
                    let queue_key = format!(
                        "{}:{}",
                        spec.platform.as_str(),
                        spec.device_id.to_ascii_lowercase()
                    );
                    per_device_queues
                        .entry(queue_key)
                        .or_default()
                        .push(ResolvedAction {
                            index: idx,
                            spec,
                            canvas_ref_raw: raw_canvas_ref,
                            android_action,
                        });
                }
                Err(err) => {
                    results[idx] = Some(CanvasActionResult {
                        index: idx,
                        alias: item.target.clone().unwrap_or_else(|| "unresolved".into()),
                        platform: CanvasPlatform::Android,
                        device_id: "unresolved".into(),
                        action: item.action.clone(),
                        canvas_ref: item.element_ref.clone(),
                        ok: false,
                        outcome: Outcome::NotSent.as_str().to_string(),
                        duration_ms: 0,
                        result: None,
                        error_code: Some(err.code().to_string()),
                        error_message: Some(err.to_string()),
                    });
                }
            }
        }

        let sem = Arc::new(Semaphore::new(max_conc));
        let mut join_set: JoinSet<Vec<CanvasActionResult>> = JoinSet::new();

        for (_key, queue) in per_device_queues {
            let client = queue
                .first()
                .map(|first| self.client_for_device(&first.spec))
                .unwrap_or_else(|| Arc::clone(&self.client));
            let driver = queue
                .first()
                .and_then(|first| self.find_driver(&first.spec));
            let sem = Arc::clone(&sem);
            join_set.spawn(async move {
                let mut dev_out = Vec::with_capacity(queue.len());
                let Ok(_permit) = sem.acquire_owned().await else {
                    for item in queue {
                        dev_out.push(CanvasActionResult {
                            index: item.index,
                            alias: item.spec.alias,
                            platform: item.spec.platform,
                            device_id: item.spec.device_id,
                            action: item.android_action.action,
                            canvas_ref: item.canvas_ref_raw,
                            ok: false,
                            outcome: Outcome::NotSent.as_str().to_string(),
                            duration_ms: 0,
                            result: None,
                            error_code: Some("CANVAS_SEMAPHORE_CLOSED".into()),
                            error_message: Some("Canvas semaphore closed.".into()),
                        });
                    }
                    return dev_out;
                };

                for item in queue {
                    let act_started = Instant::now();
                    let action_name = item.android_action.action.clone();
                    let fut = async {
                        if let Some(ref drv) = driver {
                            let params = serde_json::to_value(&item.android_action)?;
                            drv.act(&params).await
                        } else {
                            client.act(&item.android_action).await
                        }
                    };

                    match tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await {
                        Ok(Ok(val)) => {
                            let ok_val = val.get("ok").and_then(Value::as_bool).unwrap_or(true);
                            let outcome_str = val
                                .get("outcome")
                                .and_then(Value::as_str)
                                .unwrap_or(if ok_val {
                                    Outcome::Done.as_str()
                                } else {
                                    Outcome::NotSent.as_str()
                                })
                                .to_string();
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias,
                                platform: item.spec.platform,
                                device_id: item.spec.device_id,
                                action: action_name,
                                canvas_ref: item.canvas_ref_raw,
                                ok: ok_val,
                                outcome: outcome_str,
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: Some(val),
                                error_code: None,
                                error_message: None,
                            });
                        }
                        Ok(Err(e)) => {
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias,
                                platform: item.spec.platform,
                                device_id: item.spec.device_id,
                                action: action_name,
                                canvas_ref: item.canvas_ref_raw,
                                ok: false,
                                outcome: e.outcome().as_str().to_string(),
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: None,
                                error_code: Some(e.code().to_string()),
                                error_message: Some(e.to_string()),
                            });
                        }
                        Err(_) => {
                            let msg = format!(
                                "Device '{}' timed out after {}ms during canvas act.",
                                item.spec.alias, timeout_ms
                            );
                            dev_out.push(CanvasActionResult {
                                index: item.index,
                                alias: item.spec.alias,
                                platform: item.spec.platform,
                                device_id: item.spec.device_id,
                                action: action_name,
                                canvas_ref: item.canvas_ref_raw,
                                ok: false,
                                outcome: Outcome::Unknown.as_str().to_string(),
                                duration_ms: act_started.elapsed().as_millis() as u64,
                                result: None,
                                error_code: Some("CANVAS_DEVICE_TIMEOUT".to_string()),
                                error_message: Some(msg),
                            });
                        }
                    }
                }
                dev_out
            });
        }

        while let Some(joined) = join_set.join_next().await {
            if let Ok(dev_results) = joined {
                for r in dev_results {
                    let r_idx = r.index;
                    results[r_idx] = Some(r);
                }
            }
        }

        let ordered: Vec<CanvasActionResult> = results
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.unwrap_or_else(|| CanvasActionResult {
                    index: i,
                    alias: "unknown".into(),
                    platform: CanvasPlatform::Android,
                    device_id: "unknown".into(),
                    action: req.actions[i].action.clone(),
                    canvas_ref: req.actions[i].element_ref.clone(),
                    ok: false,
                    outcome: Outcome::Unknown.as_str().to_string(),
                    duration_ms: 0,
                    result: None,
                    error_code: Some("CANVAS_TASK_ABORTED".into()),
                    error_message: Some("Canvas act worker aborted.".into()),
                })
            })
            .collect();

        let total = ordered.len();
        let succeeded = ordered.iter().filter(|r| r.ok).count();
        let failed = total.saturating_sub(succeeded);
        let any_unknown = ordered
            .iter()
            .any(|r| r.outcome == Outcome::Unknown.as_str());
        let outcome = if any_unknown {
            Outcome::Unknown.as_str()
        } else if failed == 0 {
            Outcome::Done.as_str()
        } else {
            Outcome::NotSent.as_str()
        };

        let observe_after = if req.observe_after {
            let obs_opts = CanvasObserveOptions {
                devices: devices.clone(),
                per_device_timeout_ms: req.per_device_timeout_ms,
                max_concurrency: req.max_concurrency,
                session_key: req.session_key.clone(),
                include_image: false,
                ..Default::default()
            };
            self.observe(&obs_opts).await.ok()
        } else {
            None
        };

        let mut report = CanvasActReport {
            schema: CANVAS_SCHEMA_VERSION.to_string(),
            ok: failed == 0,
            partial_ok: succeeded > 0 && failed > 0,
            outcome: outcome.to_string(),
            total,
            succeeded,
            failed,
            duration_ms: started.elapsed().as_millis() as u64,
            results: ordered,
            observe_after,
            lucy_vd_events: Vec::new(),
        };
        if req.include_lucy_vd_events {
            report.lucy_vd_events = report.to_lucy_vd_action_events(1);
        }
        Ok(report)
    }

    pub async fn status(
        &self,
        requested: &[CanvasDeviceSpec],
        per_device_timeout_ms: Option<u64>,
        include_lucy_vd_events: bool,
    ) -> CoreResult<CanvasStatusReport> {
        let devices = self.resolve_devices(requested)?;
        let timeout_ms = per_device_timeout_ms
            .unwrap_or(DEFAULT_CANVAS_TIMEOUT_MS)
            .max(10);

        let mut join_set: JoinSet<(usize, CanvasDeviceStatus)> = JoinSet::new();
        for (idx, spec) in devices.iter().enumerate() {
            let client = self.client_for_device(spec);
            let driver = self.find_driver(spec);
            let spec_owned = spec.clone();
            join_set.spawn(async move {
                let estopped = client.estop().status().map(|r| r.active).unwrap_or(false);
                let tainted = client.taint().state().tainted;
                let quarantined = client
                    .quarantine()
                    .status(&spec_owned.device_id)
                    .ok()
                    .flatten()
                    .is_some();
                let control_enabled = client.policy().allow_control;
                let lock_owner = client
                    .control_lock_op("status", None, None, None, None, false)
                    .await
                    .ok()
                    .and_then(|r| r.control_lock.map(|l| l.owner));

                let fut = async {
                    if let Some(drv) = driver {
                        drv.status().await
                    } else {
                        client.status(Some(&spec_owned.device_id), None).await
                    }
                };

                match tokio::time::timeout(Duration::from_millis(timeout_ms), fut).await {
                    Ok(Ok(val)) => (
                        idx,
                        CanvasDeviceStatus {
                            alias: spec_owned.alias,
                            platform: spec_owned.platform,
                            device_id: spec_owned.device_id,
                            ok: true,
                            status: CanvasTileStatus::Ok,
                            control_enabled,
                            estopped,
                            tainted,
                            quarantined,
                            lock_owner,
                            details: Some(val),
                            error_code: None,
                            error_message: None,
                        },
                    ),
                    Ok(Err(e)) => (
                        idx,
                        CanvasDeviceStatus {
                            alias: spec_owned.alias,
                            platform: spec_owned.platform,
                            device_id: spec_owned.device_id,
                            ok: false,
                            status: CanvasTileStatus::Error,
                            control_enabled,
                            estopped,
                            tainted,
                            quarantined,
                            lock_owner,
                            details: None,
                            error_code: Some(e.code().to_string()),
                            error_message: Some(e.to_string()),
                        },
                    ),
                    Err(_) => {
                        let msg = format!(
                            "Device '{}' timed out after {}ms during canvas status.",
                            spec_owned.alias, timeout_ms
                        );
                        (
                            idx,
                            CanvasDeviceStatus {
                                alias: spec_owned.alias,
                                platform: spec_owned.platform,
                                device_id: spec_owned.device_id,
                                ok: false,
                                status: CanvasTileStatus::Timeout,
                                control_enabled,
                                estopped,
                                tainted,
                                quarantined,
                                lock_owner,
                                details: None,
                                error_code: Some("CANVAS_DEVICE_TIMEOUT".to_string()),
                                error_message: Some(msg),
                            },
                        )
                    }
                }
            });
        }

        let mut slots: Vec<Option<CanvasDeviceStatus>> = (0..devices.len()).map(|_| None).collect();
        while let Some(res) = join_set.join_next().await {
            if let Ok((idx, st)) = res {
                slots[idx] = Some(st);
            }
        }
        let ordered: Vec<CanvasDeviceStatus> = slots.into_iter().flatten().collect();
        let all_ok = ordered.iter().all(|d| d.ok);
        let mut report = CanvasStatusReport {
            schema: CANVAS_SCHEMA_VERSION.to_string(),
            ok: all_ok,
            outcome: if all_ok {
                Outcome::Done.as_str()
            } else {
                Outcome::NotSent.as_str()
            }
            .to_string(),
            device_count: ordered.len(),
            devices: ordered,
            lucy_vd_events: Vec::new(),
        };
        if include_lucy_vd_events {
            report.lucy_vd_events = report.to_lucy_vd_status_events(1);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{AndroidDriver, DriverCapabilities, DriverObservation};
    use async_trait::async_trait;

    struct SlowDriver {
        serial: String,
        delay: Duration,
    }

    #[async_trait]
    impl DeviceDriver for SlowDriver {
        fn platform(&self) -> DevicePlatform {
            DevicePlatform::AndroidEmulator
        }
        fn serial(&self) -> Option<&str> {
            Some(&self.serial)
        }
        fn capabilities(&self) -> DriverCapabilities {
            DriverCapabilities {
                platform: DevicePlatform::AndroidEmulator,
                observe: true,
                act: true,
                accessibility_tree: true,
                screenshot: true,
                video_stream: false,
                usb_hid_otg: false,
                control_opt_in_required: true,
                actions: vec!["tap".into(), "home".into()],
            }
        }
        async fn status(&self) -> CoreResult<Value> {
            tokio::time::sleep(self.delay).await;
            Ok(json!({ "ok": true }))
        }
        async fn observe(&self, _params: &Value) -> CoreResult<DriverObservation> {
            tokio::time::sleep(self.delay).await;
            Ok(DriverObservation {
                payload: json!({ "ok": true }),
                image: None,
            })
        }
        async fn act(&self, _params: &Value) -> CoreResult<Value> {
            tokio::time::sleep(self.delay).await;
            Ok(json!({ "ok": true, "outcome": "done" }))
        }
    }

    #[test]
    fn parses_android_wireless_and_cross_platform_refs() {
        let specs = parse_canvas_device_specs(
            &[
                "pixel=android:emulator-5554".into(),
                "galaxy=android:192.168.1.20:5555".into(),
                "iphone=ios:00008140-AAAA".into(),
            ],
            CanvasPlatform::Android,
        )
        .unwrap();
        assert_eq!(specs[0].platform, CanvasPlatform::AndroidEmulator);
        assert_eq!(specs[1].device_id, "192.168.1.20:5555");
        assert_eq!(specs[2].platform, CanvasPlatform::Ios);

        let r1 = CanvasRef::parse("pixel:e3").unwrap();
        assert_eq!(r1.device_ref(), "@e3");
        assert_eq!(
            r1.resolve_device(&specs).unwrap().device_id,
            "emulator-5554"
        );

        let r2 = CanvasRef::parse("android:192.168.1.20:5555:e2").unwrap();
        assert_eq!(r2.resolve_device(&specs).unwrap().alias, "galaxy");

        let r3 = CanvasRef::parse("ios:00008140-aaaa:@e1").unwrap();
        assert_eq!(r3.resolve_device(&specs).unwrap().alias, "iphone");
    }

    #[tokio::test]
    async fn canvas_observe_and_act_isolate_timeouts_and_enforce_read_only() {
        let tmp = tempfile::tempdir().unwrap();
        let rw_dir = tmp.path().join("rw");
        let rw_client = Arc::new(AndroidClient::mock(true, false, false, None, Some(&rw_dir)));
        let fast_drv = Arc::new(AndroidDriver::new(Arc::clone(&rw_client)));
        let slow_drv = Arc::new(SlowDriver {
            serial: "emulator-5556".into(),
            delay: Duration::from_secs(15),
        });

        let mut reg = DriverRegistry::new();
        reg.register(fast_drv).unwrap();
        reg.register(slow_drv).unwrap();

        let orch = CanvasOrchestrator::new(Arc::clone(&rw_client)).with_registry(Arc::new(reg));
        let devices = parse_canvas_device_specs(
            &[
                format!("fast=android:{}", crate::backend::MOCK_DEVICE_SERIAL),
                "slow=android:emulator-5556".into(),
            ],
            CanvasPlatform::Android,
        )
        .unwrap();

        let t0 = Instant::now();
        let obs = orch
            .observe(&CanvasObserveOptions {
                devices: devices.clone(),
                per_device_timeout_ms: Some(4000),
                include_image: false,
                elements_mode: Some("ax".into()),
                include_lucy_vd_events: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "canvas observe must not block on 15s hung device (elapsed={:?})",
            t0.elapsed()
        );
        assert_eq!(obs.schema, CANVAS_SCHEMA_VERSION);
        assert!(obs.ok);
        assert!(obs.partial_failure);
        assert_eq!(obs.succeeded_count, 1);
        assert_eq!(obs.failed_count, 1);
        assert_eq!(obs.tiles[0].status, CanvasTileStatus::Ok);
        assert_eq!(obs.tiles[1].status, CanvasTileStatus::Timeout);
        assert!(obs.element_count > 0);
        assert!(obs.elements[0].alias_ref.starts_with("fast:e"));
        assert!(Path::new(obs.screenshot_path.as_deref().unwrap()).is_file());
        assert_eq!(obs.lucy_vd_events[0].schema, LUCY_VD_EVENT_SCHEMA);

        // Concurrent act: fast succeeds, slow times out -> outcome = "unknown"
        let first_ref = obs.elements[0].alias_ref.clone();
        let act = orch
            .act(&CanvasActRequest {
                devices,
                actions: vec![
                    CanvasActionItem {
                        action: "tap".into(),
                        element_ref: Some(first_ref),
                        ..Default::default()
                    },
                    CanvasActionItem {
                        target: Some("slow".into()),
                        action: "home".into(),
                        ..Default::default()
                    },
                ],
                per_device_timeout_ms: Some(1500),
                include_lucy_vd_events: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!act.ok);
        assert!(act.partial_ok);
        assert_eq!(act.outcome, "unknown");
        assert_eq!(act.succeeded, 1);
        assert_eq!(act.failed, 1);
        assert!(act.results[0].ok);
        assert_eq!(
            act.results[1].error_code.as_deref(),
            Some("CANVAS_DEVICE_TIMEOUT")
        );

        // Read-only client refuses canvas act with CONTROL_DISABLED
        let ro_dir = tmp.path().join("ro");
        let ro_client = Arc::new(AndroidClient::mock(
            false,
            false,
            false,
            None,
            Some(&ro_dir),
        ));
        let ro_orch = CanvasOrchestrator::new(ro_client);
        let ro_act = ro_orch
            .act(&CanvasActRequest {
                devices: parse_canvas_device_specs(
                    &[format!("android:{}", crate::backend::MOCK_DEVICE_SERIAL)],
                    CanvasPlatform::Android,
                )
                .unwrap(),
                actions: vec![CanvasActionItem {
                    target: Some("android".into()),
                    action: "home".into(),
                    ..Default::default()
                }],
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(!ro_act.ok);
        assert_eq!(ro_act.outcome, "not_sent");
        assert_eq!(
            ro_act.results[0].error_code.as_deref(),
            Some("CONTROL_DISABLED")
        );
    }

    #[tokio::test]
    async fn canvas_concurrent_act_isolates_per_device_rate_limiters() {
        let tmp = tempfile::tempdir().unwrap();
        let client = Arc::new(AndroidClient::mock(
            true,
            false,
            false,
            None,
            Some(tmp.path()),
        ));
        let orch = CanvasOrchestrator::new(client);
        let devices = parse_canvas_device_specs(
            &[
                "pixel=android:emulator-5554".into(),
                "galaxy=android:R58M12345".into(),
            ],
            CanvasPlatform::Android,
        )
        .unwrap();

        let rep = orch
            .act(&CanvasActRequest {
                devices,
                actions: vec![
                    CanvasActionItem {
                        target: Some("pixel".into()),
                        action: "home".into(),
                        ..Default::default()
                    },
                    CanvasActionItem {
                        target: Some("galaxy".into()),
                        action: "home".into(),
                        ..Default::default()
                    },
                ],
                include_lucy_vd_events: true,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(
            rep.ok,
            "concurrent distinct-device act must not collide on RATE_LIMITED: {rep:?}"
        );
        assert_eq!(rep.outcome, "done");
        assert_eq!(rep.succeeded, 2);
        assert_eq!(rep.failed, 0);
        assert_eq!(rep.lucy_vd_events.len(), 2);
    }
}
