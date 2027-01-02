//! Pure-Rust Maestro-compatible YAML/JSON flow parser & executor, macro record/replay
//! with selector-drift detection (`MacroDivergence`), and zero-dependency JUnit XML renderer.
//!
//! Maestro engine surface:
//! - `runFlow` (inline `commands` or a sub-flow `file` confined to a root directory, scoped `env`,
//!   conditional `when`, recursion guard [`MAX_FLOW_RUN_DEPTH`]),
//! - `repeat` (`times` and/or `while`, hard-capped by [`MAX_FLOW_REPEAT_TIMES`] /
//!   [`MAX_FLOW_WHILE_ITERATIONS`]),
//! - `retry` (`maxRetries` + `commands`, never retrying policy refusals or `outcome=unknown`),
//! - `evalScript` (sandboxed QuickJS with shared `output`, no filesystem/network, memory + time caps),
//! - `${VAR}` / `{{VAR}}` / `${output.x}` / `${js expression}` interpolation.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use agent_android_protocol::{AxBounds, AxNode};
use agent_android_vision::UiElement;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{CoreError, CoreResult, Outcome};
use crate::runtime_paths::write_private_bytes;
use crate::selector::{SelectorQuery, fuzzy_text_similarity};
use crate::service::{AndroidAction, AndroidClient, ObserveOptions};
use crate::trajectory::{TrajectoryManifest, TrajectoryStep};

/// Maximum permitted `repeat.times` loop bound in Maestro flows (`INVALID_PARAMS` above this).
pub const MAX_FLOW_REPEAT_TIMES: u32 = 1_000;
/// Maximum nested `runFlow` depth (inline or file-based). Deeper nesting fails with
/// `FLOW_RECURSION_LIMIT` at parse time.
pub const MAX_FLOW_RUN_DEPTH: usize = 8;
/// Maximum nesting of container commands (`repeat` / `retry` / `runFlow`) in one flow document.
pub const MAX_FLOW_NESTING: usize = 32;
/// Strict safety cap for `repeat.while` iterations (`FLOW_LOOP_LIMIT` when exceeded).
pub const MAX_FLOW_WHILE_ITERATIONS: u32 = 100;
/// Maximum `retry.maxRetries`.
pub const MAX_FLOW_RETRIES: u32 = 10;
/// Default `retry.maxRetries` when omitted (Maestro default).
pub const DEFAULT_FLOW_RETRIES: u32 = 1;
/// Global per-run leaf-step budget preventing `repeat × repeat` explosions.
pub const MAX_FLOW_TOTAL_STEPS: usize = 10_000;
/// Maximum size of a `runFlow: file` sub-flow document.
pub const MAX_SUBFLOW_FILE_BYTES: u64 = 256 * 1024;
/// Default wall-clock budget for one `evalScript` / `${expr}` evaluation.
pub const DEFAULT_FLOW_SCRIPT_TIMEOUT_MS: u64 = 1_000;
/// Default QuickJS heap cap for flow scripts (8 MiB).
pub const DEFAULT_FLOW_SCRIPT_MEMORY_BYTES: usize = 8 * 1024 * 1024;
/// Maximum serialized size of the shared `output` object.
pub const MAX_FLOW_OUTPUT_BYTES: usize = 64 * 1024;

const fn default_flow_retries() -> u32 {
    DEFAULT_FLOW_RETRIES
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Maestro `when` / `while` condition. Every specified clause must hold.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowCondition {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible: Option<FlowTarget>,
    #[serde(default, alias = "notVisible", skip_serializing_if = "Option::is_none")]
    pub not_visible: Option<FlowTarget>,
    /// Truthy literal or JS expression (`${output.count < 3}`).
    #[serde(default, rename = "true", skip_serializing_if = "Option::is_none")]
    pub true_expr: Option<String>,
    /// `android` matches; any other platform makes the condition false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
}

impl FlowCondition {
    pub fn is_empty(&self) -> bool {
        self.visible.is_none()
            && self.not_visible.is_none()
            && self.true_expr.is_none()
            && self.platform.is_none()
    }

    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref t) = self.visible {
            parts.push(format!("visible({})", t.describe()));
        }
        if let Some(ref t) = self.not_visible {
            parts.push(format!("notVisible({})", t.describe()));
        }
        if let Some(ref e) = self.true_expr {
            parts.push(format!("true({e})"));
        }
        if let Some(ref p) = self.platform {
            parts.push(format!("platform({p})"));
        }
        parts.join(" && ")
    }
}

/// A target selector or screen point used by Maestro flow commands (`tapOn`, `assertVisible`, etc.).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowTarget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default, alias = "displayId", skip_serializing_if = "Option::is_none")]
    pub display_id: Option<u32>,
}

impl FlowTarget {
    pub fn from_text(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            ..Default::default()
        }
    }

    pub fn to_selector_value(&self) -> Option<Value> {
        let mut obj = Map::new();
        if let Some(ref t) = self.text {
            obj.insert("text".into(), Value::String(t.clone()));
        }
        if let Some(ref id) = self.id {
            obj.insert("resource_id".into(), Value::String(id.clone()));
        }
        if let Some(idx) = self.index {
            obj.insert("index".into(), json!(idx));
        }
        if obj.is_empty() {
            None
        } else {
            Some(Value::Object(obj))
        }
    }

    pub fn describe(&self) -> String {
        if let Some(ref id) = self.id {
            if let Some(ref t) = self.text {
                return format!("id={id:?}, text={t:?}");
            }
            return format!("id={id:?}");
        }
        if let Some(ref t) = self.text {
            return format!("text={t:?}");
        }
        if let Some(ref p) = self.point {
            return format!("point={p:?}");
        }
        "empty-target".to_string()
    }
}

/// Supported Maestro-compatible declarative flow commands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "camelCase")]
pub enum FlowCommand {
    LaunchApp {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_id: Option<String>,
        #[serde(default)]
        clear_state: bool,
        #[serde(default)]
        stop_app: bool,
    },
    StopApp {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        app_id: Option<String>,
    },
    TapOn(FlowTarget),
    DoubleTapOn(FlowTarget),
    LongPressOn {
        target: FlowTarget,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    InputText {
        text: String,
    },
    Scroll {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<String>,
    },
    Swipe {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    Back,
    Home,
    PressKey {
        key: String,
    },
    AssertVisible(FlowTarget),
    AssertNotVisible(FlowTarget),
    WaitUntilVisible {
        target: FlowTarget,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
    },
    WaitForAnimationToEnd {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
    },
    /// `repeat`: `times` iterations, or loop `while` the condition holds (`times` then acts as the
    /// iteration cap; otherwise [`MAX_FLOW_WHILE_ITERATIONS`]).
    Repeat {
        #[serde(default)]
        times: u32,
        #[serde(
            default,
            rename = "while",
            alias = "while_cond",
            skip_serializing_if = "Option::is_none"
        )]
        while_cond: Option<FlowCondition>,
        commands: Vec<FlowCommand>,
    },
    Sleep {
        ms: u64,
    },
    /// `runFlow`: nested inline commands or a confined sub-flow file with scoped `env`.
    RunFlow {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        env: BTreeMap<String, String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        when: Option<FlowCondition>,
        #[serde(default)]
        commands: Vec<FlowCommand>,
    },
    /// `retry`: re-run `commands` up to `max_retries` extra times on recoverable failures.
    Retry {
        #[serde(default = "default_flow_retries", alias = "maxRetries")]
        max_retries: u32,
        commands: Vec<FlowCommand>,
    },
    /// `evalScript`: sandboxed QuickJS snippet sharing the `output` object across steps.
    EvalScript {
        script: String,
    },
    /// `clearState`: stop and reset app task state (policy-checked, never destructive `pm clear`).
    ClearState {
        #[serde(default, alias = "appId", skip_serializing_if = "Option::is_none")]
        app_id: Option<String>,
    },
    /// `scrollUntilVisible`: scroll in `direction` until `target` becomes visible or cap/timeout hits.
    ScrollUntilVisible {
        #[serde(alias = "element")]
        target: FlowTarget,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        direction: Option<String>,
        #[serde(default, alias = "timeout", skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
        #[serde(default, alias = "maxScrolls", skip_serializing_if = "Option::is_none")]
        max_scrolls: Option<u32>,
    },
    /// `extendedWaitUntil`: wait until `visible` appears and/or `not_visible` disappears.
    ExtendedWaitUntil {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        visible: Option<FlowTarget>,
        #[serde(default, alias = "notVisible", skip_serializing_if = "Option::is_none")]
        not_visible: Option<FlowTarget>,
        #[serde(default, alias = "timeout", skip_serializing_if = "Option::is_none")]
        timeout_ms: Option<u64>,
        #[serde(default)]
        optional: bool,
    },
}

/// Parsed Maestro-compatible flow specification.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FlowSpec {
    #[serde(default, alias = "appId", skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, alias = "displayId", skip_serializing_if = "Option::is_none")]
    pub display_id: Option<u32>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub commands: Vec<FlowCommand>,
}

// ---------------------------------------------------------------------------
// Zero-dependency Maestro YAML subset parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct YamlLine {
    line_no: usize,
    indent: usize,
    text: String,
}

fn strip_yaml_comment(raw: &str) -> String {
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_space = true;
    let mut chars = raw.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '\'' if !in_double => {
                if in_single && chars.peek().is_some_and(|(_, next)| *next == '\'') {
                    chars.next();
                    continue;
                }
                in_single = !in_single;
                prev_space = false;
            }
            '"' if !in_single => {
                in_double = !in_double;
                prev_space = false;
            }
            '\\' if in_double => {
                chars.next();
                prev_space = false;
            }
            '#' if !in_single && !in_double && prev_space => {
                return raw[..idx].trim_end().to_string();
            }
            c => {
                prev_space = c.is_whitespace();
            }
        }
    }
    raw.trim_end().to_string()
}

fn preprocess_yaml_lines(input: &str) -> Vec<YamlLine> {
    let cleaned = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut out = Vec::new();
    for (i, raw_line) in cleaned.lines().enumerate() {
        let no_comment = strip_yaml_comment(raw_line);
        let trimmed = no_comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = no_comment.chars().take_while(|c| *c == ' ').count();
        if no_comment.starts_with('\t') {
            // Preserve predictable indentation error during parse
            out.push(YamlLine {
                line_no: i + 1,
                indent: 0,
                text: no_comment,
            });
        } else {
            out.push(YamlLine {
                line_no: i + 1,
                indent,
                text: trimmed.to_string(),
            });
        }
    }
    out
}

fn split_yaml_key_value(s: &str) -> Option<(&str, &str)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '\\' if in_double => {
                chars.next();
            }
            '{' if !in_single && !in_double => brace_depth += 1,
            '}' if !in_single && !in_double => brace_depth = brace_depth.saturating_sub(1),
            '[' if !in_single && !in_double => bracket_depth += 1,
            ']' if !in_single && !in_double => bracket_depth = bracket_depth.saturating_sub(1),
            ':' if !in_single && !in_double && brace_depth == 0 && bracket_depth == 0 => {
                let after = &s[idx + 1..];
                if after.is_empty() || after.starts_with(' ') || after.starts_with('\t') {
                    let key = s[..idx].trim();
                    let val = after.trim();
                    return Some((key, val));
                }
            }
            _ => {}
        }
    }
    None
}

fn unquote_scalar(raw: &str) -> CoreResult<Option<String>> {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        return Ok(Some(out));
    }
    if let Some(inner) = t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return Ok(Some(inner.replace("''", "'")));
    }
    Ok(None)
}

fn split_flow_items(inner: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut chars = inner.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '\\' if in_double => {
                chars.next();
            }
            '{' if !in_single && !in_double => brace_depth += 1,
            '}' if !in_single && !in_double => brace_depth = brace_depth.saturating_sub(1),
            '[' if !in_single && !in_double => bracket_depth += 1,
            ']' if !in_single && !in_double => bracket_depth = bracket_depth.saturating_sub(1),
            ',' if !in_single && !in_double && brace_depth == 0 && bracket_depth == 0 => {
                let seg = inner[start..idx].trim();
                if !seg.is_empty() {
                    items.push(seg.to_string());
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        items.push(tail.to_string());
    }
    items
}

fn parse_yaml_scalar_or_flow(raw: &str, line_no: usize) -> CoreResult<Value> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(Value::Null);
    }
    if let Some(s) = unquote_scalar(t)? {
        return Ok(Value::String(s));
    }
    if let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        let mut map = Map::new();
        for entry in split_flow_items(inner) {
            let Some((k, v)) = split_yaml_key_value(&entry) else {
                return Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    format!("Line {line_no}: expected `key: value` inside inline map `{entry}`."),
                ));
            };
            let key = unquote_scalar(k)?.unwrap_or_else(|| k.to_string());
            let val = parse_yaml_scalar_or_flow(v, line_no)?;
            map.insert(key, val);
        }
        return Ok(Value::Object(map));
    }
    if let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let mut arr = Vec::new();
        for item in split_flow_items(inner) {
            arr.push(parse_yaml_scalar_or_flow(&item, line_no)?);
        }
        return Ok(Value::Array(arr));
    }
    match t {
        "true" | "True" | "TRUE" => Ok(Value::Bool(true)),
        "false" | "False" | "FALSE" => Ok(Value::Bool(false)),
        "null" | "Null" | "NULL" | "~" => Ok(Value::Null),
        _ => {
            if let Ok(n) = t.parse::<i64>() {
                return Ok(Value::Number(n.into()));
            }
            if t.contains('.') {
                if let Ok(f) = t.parse::<f64>() {
                    if let Some(num) = serde_json::Number::from_f64(f) {
                        return Ok(Value::Number(num));
                    }
                }
            }
            Ok(Value::String(t.to_string()))
        }
    }
}

fn parse_yaml_block(lines: &[YamlLine], pos: &mut usize, min_indent: usize) -> CoreResult<Value> {
    if *pos >= lines.len() {
        return Ok(Value::Null);
    }
    if lines[*pos].text.starts_with('\t') {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!(
                "Line {}: tabs are not allowed for YAML indentation.",
                lines[*pos].line_no
            ),
        ));
    }
    let first_indent = lines[*pos].indent;
    if first_indent < min_indent {
        return Ok(Value::Null);
    }
    let is_seq = lines[*pos].text == "-" || lines[*pos].text.starts_with("- ");
    if is_seq {
        parse_yaml_sequence(lines, pos, first_indent)
    } else {
        parse_yaml_mapping(lines, pos, first_indent)
    }
}

fn parse_yaml_sequence(
    lines: &[YamlLine],
    pos: &mut usize,
    seq_indent: usize,
) -> CoreResult<Value> {
    let mut items = Vec::new();
    while *pos < lines.len() {
        let line = &lines[*pos];
        if line.indent < seq_indent {
            break;
        }
        if line.indent > seq_indent {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!(
                    "Line {}: unexpected indentation {} (expected {}).",
                    line.line_no, line.indent, seq_indent
                ),
            ));
        }
        let rest = if line.text == "-" {
            ""
        } else if let Some(after) = line.text.strip_prefix("- ") {
            after.trim()
        } else {
            break;
        };
        let line_no = line.line_no;
        *pos += 1;

        if rest.is_empty() {
            let child = if *pos < lines.len() && lines[*pos].indent > seq_indent {
                parse_yaml_block(lines, pos, seq_indent + 1)?
            } else {
                Value::Null
            };
            items.push(child);
            continue;
        }

        if let Some((k, v)) = split_yaml_key_value(rest) {
            let key = unquote_scalar(k)?.unwrap_or_else(|| k.to_string());
            let mut map = Map::new();
            let first_val = if v.is_empty() {
                if *pos < lines.len() && lines[*pos].indent > seq_indent {
                    parse_yaml_block(lines, pos, seq_indent + 1)?
                } else {
                    Value::Null
                }
            } else {
                parse_yaml_scalar_or_flow(v, line_no)?
            };
            map.insert(key, first_val);

            // Support multi-key object directly inside a sequence item:
            // - tapOn: "Login"
            //   optional: true
            let sibling_indent = seq_indent + 2;
            while *pos < lines.len()
                && lines[*pos].indent == sibling_indent
                && !lines[*pos].text.starts_with("- ")
                && lines[*pos].text != "-"
            {
                let sl = &lines[*pos];
                let Some((sk, sv)) = split_yaml_key_value(&sl.text) else {
                    break;
                };
                let skey = unquote_scalar(sk)?.unwrap_or_else(|| sk.to_string());
                let slno = sl.line_no;
                *pos += 1;
                let sval = if sv.is_empty() {
                    if *pos < lines.len() && lines[*pos].indent > sibling_indent {
                        parse_yaml_block(lines, pos, sibling_indent + 1)?
                    } else {
                        Value::Null
                    }
                } else {
                    parse_yaml_scalar_or_flow(sv, slno)?
                };
                map.insert(skey, sval);
            }
            items.push(Value::Object(map));
        } else {
            items.push(parse_yaml_scalar_or_flow(rest, line_no)?);
        }
    }
    Ok(Value::Array(items))
}

fn parse_yaml_mapping(lines: &[YamlLine], pos: &mut usize, map_indent: usize) -> CoreResult<Value> {
    let mut map = Map::new();
    while *pos < lines.len() {
        let line = &lines[*pos];
        if line.indent < map_indent {
            break;
        }
        if line.indent > map_indent {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!(
                    "Line {}: unexpected indentation {} in mapping (expected {}).",
                    line.line_no, line.indent, map_indent
                ),
            ));
        }
        if line.text == "-" || line.text.starts_with("- ") {
            break;
        }
        let Some((k, v)) = split_yaml_key_value(&line.text) else {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!(
                    "Line {}: expected `key: value`, got `{}`.",
                    line.line_no, line.text
                ),
            ));
        };
        let key = unquote_scalar(k)?.unwrap_or_else(|| k.to_string());
        let line_no = line.line_no;
        *pos += 1;
        let val = if v.is_empty() {
            if *pos < lines.len() && lines[*pos].indent > map_indent {
                parse_yaml_block(lines, pos, map_indent + 1)?
            } else {
                Value::Null
            }
        } else {
            parse_yaml_scalar_or_flow(v, line_no)?
        };
        map.insert(key, val);
    }
    Ok(Value::Object(map))
}

/// One `${...}` or `{{...}}` template occurrence inside a string.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TemplateSpan {
    start: usize,
    end: usize,
    inner: String,
    /// `true` for `${...}` (may hold a JS expression), `false` for `{{...}}` (variables only).
    dollar: bool,
}

/// Find the byte index of the `}` closing a `${` whose body starts at `body_start`
/// (brace-depth aware so `${output.x = {a: 1}}` is one template).
fn find_dollar_close(s: &str, body_start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (off, ch) in s[body_start..].char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' | '`' => quote = Some(ch),
            '{' => depth += 1,
            '}' if depth == 0 => return Some(body_start + off),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

fn scan_templates(s: &str) -> Vec<TemplateSpan> {
    let mut spans = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'$' && bytes[i + 1] == b'{' {
            if let Some(close) = find_dollar_close(s, i + 2) {
                spans.push(TemplateSpan {
                    start: i,
                    end: close + 1,
                    inner: s[i + 2..close].to_string(),
                    dollar: true,
                });
                i = close + 1;
                continue;
            }
            break;
        }
        if bytes[i] == b'{' && bytes[i + 1] == b'{' {
            if let Some(rel) = s[i + 2..].find("}}") {
                let close = i + 2 + rel;
                spans.push(TemplateSpan {
                    start: i,
                    end: close + 2,
                    inner: s[i + 2..close].to_string(),
                    dollar: false,
                });
                i = close + 2;
                continue;
            }
            break;
        }
        i += 1;
    }
    spans
}

fn is_js_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

/// Resolve `NAME` / `NAME:-default` against `env` only (never the host process environment).
fn resolve_env_template(inner: &str, env: &BTreeMap<String, String>) -> Option<String> {
    let (var_name, default_val) = match inner.split_once(":-") {
        Some((v, d)) if is_js_identifier(v.trim()) => (v.trim(), Some(d)),
        _ => (inner.trim(), None),
    };
    if !is_js_identifier(var_name) {
        return None;
    }
    env.get(var_name)
        .cloned()
        .or_else(|| default_val.map(ToString::to_string))
}

/// Parse-time substitution of `${VAR}`, `${VAR:-default}`, and `{{VAR}}` from `env`.
/// Unresolved templates (including `${output.x}` and JS expressions) are preserved verbatim
/// for runtime interpolation.
fn substitute_env_in_str(s: &str, env: &BTreeMap<String, String>) -> String {
    let spans = scan_templates(s);
    if spans.is_empty() {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut last = 0usize;
    for span in spans {
        out.push_str(&s[last..span.start]);
        match resolve_env_template(&span.inner, env) {
            Some(val) => out.push_str(&val),
            None => out.push_str(&s[span.start..span.end]),
        }
        last = span.end;
    }
    out.push_str(&s[last..]);
    out
}

fn substitute_env_in_value(val: &mut Value, env: &BTreeMap<String, String>) {
    match val {
        Value::String(s) => {
            *s = substitute_env_in_str(s, env);
        }
        Value::Array(arr) => {
            for item in arr {
                substitute_env_in_value(item, env);
            }
        }
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                substitute_env_in_value(v, env);
            }
        }
        _ => {}
    }
}

fn value_as_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn parse_target_value(val: &Value) -> CoreResult<FlowTarget> {
    match val {
        Value::String(s) => Ok(FlowTarget::from_text(s)),
        Value::Number(n) => Ok(FlowTarget::from_text(n.to_string())),
        Value::Object(obj) => {
            let text = obj.get("text").and_then(value_as_string);
            let id = obj
                .get("id")
                .or_else(|| obj.get("resource_id"))
                .and_then(value_as_string);
            let point = obj.get("point").and_then(value_as_string);
            let index = obj.get("index").and_then(Value::as_u64).map(|n| n as usize);
            let optional = obj
                .get("optional")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let timeout_ms = obj
                .get("timeout")
                .or_else(|| obj.get("timeout_ms"))
                .and_then(Value::as_u64);
            let display_id = obj
                .get("displayId")
                .or_else(|| obj.get("display_id"))
                .and_then(Value::as_u64)
                .map(|n| n as u32);
            if text.is_none() && id.is_none() && point.is_none() {
                return Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    "Target object must specify at least one of `text`, `id`, or `point`.",
                ));
            }
            Ok(FlowTarget {
                text,
                id,
                point,
                index,
                optional,
                timeout_ms,
                display_id,
            })
        }
        other => Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Invalid target specification: {other}"),
        )),
    }
}

/// Substitute env templates in every map value except the listed keys (used to defer nested
/// `commands` / `env` so `runFlow` scoping applies).
fn substitute_env_except(val: &mut Value, env: &BTreeMap<String, String>, skip_keys: &[&str]) {
    match val {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                if !skip_keys.contains(&k.as_str()) {
                    substitute_env_in_value(v, env);
                }
            }
        }
        other => substitute_env_in_value(other, env),
    }
}

/// Maximum `evalScript` source length.
const MAX_FLOW_SCRIPT_SOURCE_BYTES: usize = 16 * 1024;

/// Options for parsing flows that may reference `runFlow: file` sub-flows.
#[derive(Debug, Clone, Default)]
pub struct FlowParseOptions {
    /// Caller-supplied env (`-e KEY=VAL`). Never populated from the host process environment.
    pub env: BTreeMap<String, String>,
    /// Confinement root for `runFlow: file` sub-flows. When `None`, file sub-flows are refused
    /// with `FLOW_FILE_UNAVAILABLE`.
    pub root_dir: Option<PathBuf>,
    /// Directory relative sub-flow paths resolve against (defaults to `root_dir`).
    pub base_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct ParseCtx {
    default_app_id: Option<String>,
    env: BTreeMap<String, String>,
    root_dir: Option<PathBuf>,
    base_dir: Option<PathBuf>,
    run_depth: usize,
    nesting: usize,
    file_stack: Vec<PathBuf>,
}

impl ParseCtx {
    fn root(opts: &FlowParseOptions) -> CoreResult<Self> {
        let root_dir = match opts.root_dir.as_deref() {
            Some(r) => Some(r.canonicalize().map_err(|e| {
                CoreError::coded(
                    "FLOW_FILE_UNAVAILABLE",
                    format!("Flow root directory is not accessible: {e}"),
                )
            })?),
            None => None,
        };
        let base_dir = match (opts.base_dir.as_deref(), root_dir.as_ref()) {
            (Some(b), Some(root)) => {
                let canon = b.canonicalize().map_err(|e| {
                    CoreError::coded(
                        "FLOW_FILE_UNAVAILABLE",
                        format!("Flow base directory is not accessible: {e}"),
                    )
                })?;
                if !canon.starts_with(root) {
                    return Err(CoreError::policy(
                        "FLOW_PATH_ESCAPE",
                        "Flow base directory escapes the flow root.",
                    ));
                }
                Some(canon)
            }
            (_, root) => root.cloned(),
        };
        Ok(Self {
            default_app_id: None,
            env: opts.env.clone(),
            root_dir,
            base_dir,
            run_depth: 0,
            nesting: 0,
            file_stack: Vec::new(),
        })
    }

    fn nested(&self) -> CoreResult<Self> {
        if self.nesting + 1 > MAX_FLOW_NESTING {
            return Err(CoreError::coded(
                "FLOW_RECURSION_LIMIT",
                format!("Flow nesting exceeds MAX_FLOW_NESTING ({MAX_FLOW_NESTING})."),
            ));
        }
        let mut child = self.clone();
        child.nesting += 1;
        Ok(child)
    }

    fn run_flow_child(&self, scoped_env: &BTreeMap<String, String>) -> CoreResult<Self> {
        if self.run_depth + 1 > MAX_FLOW_RUN_DEPTH {
            return Err(CoreError::coded(
                "FLOW_RECURSION_LIMIT",
                format!("`runFlow` nesting exceeds MAX_FLOW_RUN_DEPTH ({MAX_FLOW_RUN_DEPTH})."),
            ));
        }
        let mut child = self.nested()?;
        child.run_depth += 1;
        for (k, v) in scoped_env {
            child.env.insert(k.clone(), v.clone());
        }
        Ok(child)
    }
}

fn parse_u32_value(v: &Value, field: &str) -> CoreResult<u32> {
    let n = match v {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
    .ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("`{field}` must be a non-negative integer."),
        )
    })?;
    u32::try_from(n).map_err(|_| {
        CoreError::coded(
            "INVALID_PARAMS",
            format!("`{field}` ({n}) is out of range."),
        )
    })
}

fn parse_condition_value(val: &Value) -> CoreResult<FlowCondition> {
    let obj = val.as_object().ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            "Condition must be a mapping of `visible` / `notVisible` / `true` / `platform`.",
        )
    })?;
    let mut cond = FlowCondition::default();
    for (k, v) in obj {
        match k.as_str() {
            "visible" => cond.visible = Some(parse_target_value(v)?),
            "notVisible" | "not_visible" => cond.not_visible = Some(parse_target_value(v)?),
            "true" => {
                cond.true_expr = Some(value_as_string(v).ok_or_else(|| {
                    CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        "Condition `true` must be a string/boolean expression.",
                    )
                })?)
            }
            "platform" => cond.platform = value_as_string(v),
            other => {
                return Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    format!("Unsupported condition key `{other}`."),
                ));
            }
        }
    }
    if cond.is_empty() {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "Condition must specify at least one clause.",
        ));
    }
    Ok(cond)
}

fn parse_command_list(
    val: Option<&Value>,
    ctx: &ParseCtx,
    field: &str,
) -> CoreResult<Vec<FlowCommand>> {
    let arr = val.and_then(Value::as_array).ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("`{field}` must be a list of commands."),
        )
    })?;
    arr.iter().map(|c| parse_command_value(c, ctx)).collect()
}

fn check_repeat_times(times: u32) -> CoreResult<()> {
    if times > MAX_FLOW_REPEAT_TIMES {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!(
                "`repeat.times` ({times}) exceeds MAX_FLOW_REPEAT_TIMES ({MAX_FLOW_REPEAT_TIMES})."
            ),
        ));
    }
    Ok(())
}

fn check_max_retries(n: u32) -> CoreResult<()> {
    if n > MAX_FLOW_RETRIES {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("`retry.maxRetries` ({n}) exceeds MAX_FLOW_RETRIES ({MAX_FLOW_RETRIES})."),
        ));
    }
    Ok(())
}

fn check_script_source(script: &str) -> CoreResult<()> {
    if script.trim().is_empty() {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "`evalScript` requires a non-empty script.",
        ));
    }
    if script.len() > MAX_FLOW_SCRIPT_SOURCE_BYTES {
        return Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("`evalScript` source exceeds {MAX_FLOW_SCRIPT_SOURCE_BYTES} bytes."),
        ));
    }
    Ok(())
}

fn parse_repeat_value(arg: &Value, ctx: &ParseCtx) -> CoreResult<FlowCommand> {
    let mut arg = arg.clone();
    substitute_env_except(&mut arg, &ctx.env, &["commands"]);
    let obj = arg.as_object().ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            "`repeat` requires `{ times | while, commands }`.",
        )
    })?;
    let while_cond = obj.get("while").map(parse_condition_value).transpose()?;
    let times = match obj.get("times") {
        Some(v) => {
            let t = parse_u32_value(v, "repeat.times").map_err(|e| {
                if e.code() == "INVALID_PARAMS" {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        "`repeat.times` exceeds MAX_FLOW_REPEAT_TIMES.",
                    )
                } else {
                    CoreError::coded("FLOW_PARSE_ERROR", "`repeat.times` must be an integer.")
                }
            })?;
            check_repeat_times(t)?;
            t
        }
        None if while_cond.is_some() => 0,
        None => {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                "`repeat` requires `times` and/or `while`.",
            ));
        }
    };
    let nested_ctx = ctx.nested()?;
    let commands = parse_command_list(obj.get("commands"), &nested_ctx, "repeat.commands")?;
    Ok(FlowCommand::Repeat {
        times,
        while_cond,
        commands,
    })
}

fn parse_retry_value(arg: &Value, ctx: &ParseCtx) -> CoreResult<FlowCommand> {
    let mut arg = arg.clone();
    substitute_env_except(&mut arg, &ctx.env, &["commands"]);
    let obj = arg.as_object().ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            "`retry` requires `{ maxRetries, commands }`.",
        )
    })?;
    let max_retries = match obj.get("maxRetries").or_else(|| obj.get("max_retries")) {
        Some(v) => parse_u32_value(v, "retry.maxRetries")?,
        None => DEFAULT_FLOW_RETRIES,
    };
    check_max_retries(max_retries)?;
    let nested_ctx = ctx.nested()?;
    let commands = parse_command_list(obj.get("commands"), &nested_ctx, "retry.commands")?;
    Ok(FlowCommand::Retry {
        max_retries,
        commands,
    })
}

/// Resolve a `runFlow: file` path strictly inside the flow root (no absolute paths, no
/// symlink/`..` escape, `.yaml`/`.yml`/`.json` only, bounded size).
fn resolve_subflow_path(raw: &str, ctx: &ParseCtx) -> CoreResult<PathBuf> {
    let root = ctx.root_dir.as_ref().ok_or_else(|| {
        CoreError::coded(
            "FLOW_FILE_UNAVAILABLE",
            "`runFlow: file` requires a flow root directory (parse with `parse_flow_file` or `flow_root`).",
        )
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(CoreError::coded(
            "FLOW_PATH_INVALID",
            "`runFlow.file` must be a non-empty relative path.",
        ));
    }
    let p = Path::new(trimmed);
    if p.is_absolute()
        || p.components()
            .any(|c| matches!(c, Component::RootDir | Component::Prefix(_)))
    {
        return Err(CoreError::policy(
            "FLOW_PATH_ESCAPE",
            format!("`runFlow.file` must be relative to the flow root: {trimmed:?}"),
        ));
    }
    let ext_ok = p
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "yaml" | "yml" | "json"));
    if !ext_ok {
        return Err(CoreError::coded(
            "FLOW_PATH_INVALID",
            format!("`runFlow.file` must be a .yaml/.yml/.json flow: {trimmed:?}"),
        ));
    }
    let base = ctx.base_dir.as_ref().unwrap_or(root);
    let canon = base.join(p).canonicalize().map_err(|_| {
        CoreError::coded(
            "FLOW_FILE_NOT_FOUND",
            format!("Sub-flow {trimmed:?} not found under the flow root."),
        )
    })?;
    if !canon.starts_with(root) {
        return Err(CoreError::policy(
            "FLOW_PATH_ESCAPE",
            format!("Sub-flow {trimmed:?} escapes the flow root."),
        ));
    }
    let meta = std::fs::metadata(&canon).map_err(|_| {
        CoreError::coded(
            "FLOW_FILE_NOT_FOUND",
            format!("Sub-flow {trimmed:?} is not readable."),
        )
    })?;
    if !meta.is_file() {
        return Err(CoreError::coded(
            "FLOW_PATH_INVALID",
            format!("Sub-flow {trimmed:?} is not a regular file."),
        ));
    }
    if meta.len() > MAX_SUBFLOW_FILE_BYTES {
        return Err(CoreError::coded(
            "FLOW_FILE_TOO_LARGE",
            format!("Sub-flow {trimmed:?} exceeds {MAX_SUBFLOW_FILE_BYTES} bytes."),
        ));
    }
    Ok(canon)
}

/// Load and parse a confined sub-flow file. Env precedence: parent < sub-flow header < call `env`.
fn load_subflow(
    raw_path: &str,
    call_env: &BTreeMap<String, String>,
    ctx: &ParseCtx,
) -> CoreResult<(Vec<FlowCommand>, BTreeMap<String, String>)> {
    let canon = resolve_subflow_path(raw_path, ctx)?;
    if ctx.file_stack.contains(&canon) {
        return Err(CoreError::coded(
            "FLOW_RECURSION_LIMIT",
            format!("Recursive `runFlow` cycle detected at {raw_path:?}."),
        ));
    }
    let text = std::fs::read_to_string(&canon).map_err(|_| {
        CoreError::coded(
            "FLOW_FILE_NOT_FOUND",
            format!("Sub-flow {raw_path:?} is not valid UTF-8 text."),
        )
    })?;
    let mut child = ctx.run_flow_child(&BTreeMap::new())?;
    child.file_stack.push(canon.clone());
    child.base_dir = canon.parent().map(Path::to_path_buf).or(child.base_dir);
    let spec = parse_document(&text, &child, call_env)?;
    let mut scoped = BTreeMap::new();
    for (k, v) in &spec.env {
        if ctx.env.get(k) != Some(v) {
            scoped.insert(k.clone(), v.clone());
        }
    }
    Ok((spec.commands, scoped))
}

fn parse_run_flow_value(arg: &Value, ctx: &ParseCtx) -> CoreResult<FlowCommand> {
    let obj: Map<String, Value> = match arg {
        Value::String(s) => {
            let mut m = Map::new();
            m.insert("file".into(), Value::String(s.clone()));
            m
        }
        Value::Object(m) => m.clone(),
        other => {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Invalid `runFlow` argument: {other}"),
            ));
        }
    };
    let mut call_env = BTreeMap::new();
    if let Some(env_obj) = obj.get("env").and_then(Value::as_object) {
        for (k, v) in env_obj {
            if let Some(s) = value_as_string(v) {
                call_env.insert(k.clone(), substitute_env_in_str(&s, &ctx.env));
            }
        }
    }
    let mut header = Value::Object(obj.clone());
    substitute_env_except(&mut header, &ctx.env, &["commands", "env"]);
    let file = header.get("file").and_then(value_as_string);
    let label = header.get("label").and_then(value_as_string);
    let when = header.get("when").map(parse_condition_value).transpose()?;
    let has_inline = obj.contains_key("commands");
    match (file, has_inline) {
        (Some(_), true) => Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "`runFlow` accepts either `file` or `commands`, not both.",
        )),
        (None, false) => Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "`runFlow` requires `file` or inline `commands`.",
        )),
        (Some(path), false) => {
            let (commands, sub_env) = load_subflow(&path, &call_env, ctx)?;
            let mut env = sub_env;
            env.extend(call_env);
            Ok(FlowCommand::RunFlow {
                file: Some(path),
                label,
                env,
                when,
                commands,
            })
        }
        (None, true) => {
            let child = ctx.run_flow_child(&call_env)?;
            let commands = parse_command_list(obj.get("commands"), &child, "runFlow.commands")?;
            Ok(FlowCommand::RunFlow {
                file: None,
                label,
                env: call_env,
                when,
                commands,
            })
        }
    }
}

/// Validate, env-substitute, and resolve `runFlow: file` for serde-tagged (`{"command": ...}`)
/// commands so they obey exactly the same limits as Maestro-style mappings.
fn finalize_tagged_command(cmd: FlowCommand, ctx: &ParseCtx) -> CoreResult<FlowCommand> {
    let finalize_all = |cmds: Vec<FlowCommand>, c: &ParseCtx| -> CoreResult<Vec<FlowCommand>> {
        cmds.into_iter()
            .map(|n| finalize_tagged_command(n, c))
            .collect()
    };
    match cmd {
        FlowCommand::Repeat {
            times,
            while_cond,
            commands,
        } => {
            check_repeat_times(times)?;
            let nested = ctx.nested()?;
            Ok(FlowCommand::Repeat {
                times,
                while_cond: while_cond.map(|c| subst_serde(c, &ctx.env)).transpose()?,
                commands: finalize_all(commands, &nested)?,
            })
        }
        FlowCommand::Retry {
            max_retries,
            commands,
        } => {
            check_max_retries(max_retries)?;
            let nested = ctx.nested()?;
            Ok(FlowCommand::Retry {
                max_retries,
                commands: finalize_all(commands, &nested)?,
            })
        }
        FlowCommand::RunFlow {
            file,
            label,
            env,
            when,
            commands,
        } => {
            let call_env: BTreeMap<String, String> = env
                .into_iter()
                .map(|(k, v)| {
                    let s = substitute_env_in_str(&v, &ctx.env);
                    (k, s)
                })
                .collect();
            let when = when.map(|c| subst_serde(c, &ctx.env)).transpose()?;
            match (file, commands.is_empty()) {
                (Some(_), false) => Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    "`runFlow` accepts either `file` or `commands`, not both.",
                )),
                (Some(path), true) => {
                    let path = substitute_env_in_str(&path, &ctx.env);
                    let (commands, sub_env) = load_subflow(&path, &call_env, ctx)?;
                    let mut env = sub_env;
                    env.extend(call_env);
                    Ok(FlowCommand::RunFlow {
                        file: Some(path),
                        label,
                        env,
                        when,
                        commands,
                    })
                }
                (None, _) => {
                    let child = ctx.run_flow_child(&call_env)?;
                    Ok(FlowCommand::RunFlow {
                        file: None,
                        label,
                        env: call_env,
                        when,
                        commands: finalize_all(commands, &child)?,
                    })
                }
            }
        }
        FlowCommand::EvalScript { script } => {
            let script = substitute_env_in_str(&script, &ctx.env);
            check_script_source(&script)?;
            Ok(FlowCommand::EvalScript { script })
        }
        leaf => subst_serde(leaf, &ctx.env),
    }
}

/// Env-substitute any serde value via a JSON round trip.
fn subst_serde<T: Serialize + serde::de::DeserializeOwned>(
    item: T,
    env: &BTreeMap<String, String>,
) -> CoreResult<T> {
    let mut v = serde_json::to_value(&item)
        .map_err(|e| CoreError::coded("FLOW_PARSE_ERROR", format!("Invalid flow command: {e}")))?;
    substitute_env_in_value(&mut v, env);
    serde_json::from_value(v)
        .map_err(|e| CoreError::coded("FLOW_PARSE_ERROR", format!("Invalid flow command: {e}")))
}

const KNOWN_MAESTRO_COMMANDS: &[&str] = &[
    "runFlow",
    "repeat",
    "retry",
    "evalScript",
    "launchApp",
    "stopApp",
    "clearState",
    "scrollUntilVisible",
    "extendedWaitUntil",
    "tapOn",
    "doubleTapOn",
    "longPressOn",
    "inputText",
    "scroll",
    "swipe",
    "back",
    "home",
    "pressKey",
    "assertVisible",
    "assertNotVisible",
    "waitUntilVisible",
    "waitForAnimationToEnd",
    "sleep",
];

fn locate_maestro_command_and_arg(obj: &Map<String, Value>) -> Option<(String, Value)> {
    if obj.is_empty() {
        return None;
    }
    let cmd_key = obj
        .iter()
        .find(|(k, v)| {
            KNOWN_MAESTRO_COMMANDS.contains(&k.as_str())
                && !((k.as_str() == "clearState" || k.as_str() == "stopApp") && v.is_boolean())
        })
        .map(|(k, _)| k.clone())
        .or_else(|| obj.keys().next().cloned())?;

    let raw_arg = obj.get(&cmd_key).cloned().unwrap_or(Value::Null);
    if obj.len() == 1 {
        return Some((cmd_key, raw_arg));
    }

    let mut merged: Map<String, Value> = match raw_arg {
        Value::Object(m) => m,
        Value::Null => Map::new(),
        Value::String(s) => {
            let mut m = Map::new();
            let primary_field = match cmd_key.as_str() {
                "runFlow" => "file",
                "launchApp" | "stopApp" | "clearState" => "appId",
                "scroll" | "swipe" => "direction",
                "pressKey" => "key",
                "evalScript" => "script",
                _ => "text",
            };
            m.insert(primary_field.to_string(), Value::String(s));
            m
        }
        Value::Number(n) => {
            let mut m = Map::new();
            let primary_field = match cmd_key.as_str() {
                "sleep" => "ms",
                _ => "text",
            };
            m.insert(primary_field.to_string(), Value::Number(n));
            m
        }
        other => {
            let mut m = Map::new();
            m.insert("value".to_string(), other);
            m
        }
    };
    for (k, v) in obj {
        if k != &cmd_key {
            merged.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    Some((cmd_key, Value::Object(merged)))
}

fn parse_command_value(val: &Value, ctx: &ParseCtx) -> CoreResult<FlowCommand> {
    let default_app_id = ctx.default_app_id.as_deref();
    match val {
        Value::String(s) => match s.trim() {
            "launchApp" => Ok(FlowCommand::LaunchApp {
                app_id: default_app_id.map(ToString::to_string),
                clear_state: false,
                stop_app: false,
            }),
            "stopApp" => Ok(FlowCommand::StopApp {
                app_id: default_app_id.map(ToString::to_string),
            }),
            "clearState" => Ok(FlowCommand::ClearState {
                app_id: default_app_id.map(ToString::to_string),
            }),
            "scroll" => Ok(FlowCommand::Scroll { direction: None }),
            "back" => Ok(FlowCommand::Back),
            "home" => Ok(FlowCommand::Home),
            "waitForAnimationToEnd" => Ok(FlowCommand::WaitForAnimationToEnd { timeout_ms: None }),
            other => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Unknown bare flow command `{other}`."),
            )),
        },
        Value::Object(obj) => {
            if obj.contains_key("command") {
                let cmd = serde_json::from_value::<FlowCommand>(val.clone()).map_err(|e| {
                    CoreError::coded("FLOW_PARSE_ERROR", format!("Invalid flow command: {e}"))
                })?;
                return finalize_tagged_command(cmd, ctx);
            }
            let Some((cmd_name, raw_arg)) = locate_maestro_command_and_arg(obj) else {
                return Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    "Empty command mapping in flow.",
                ));
            };
            match cmd_name.as_str() {
                "runFlow" => return parse_run_flow_value(&raw_arg, ctx),
                "repeat" => return parse_repeat_value(&raw_arg, ctx),
                "retry" => return parse_retry_value(&raw_arg, ctx),
                _ => {}
            }
            let mut arg_owned = raw_arg;
            substitute_env_in_value(&mut arg_owned, &ctx.env);
            let arg = &arg_owned;
            match cmd_name.as_str() {
                "evalScript" => {
                    let script = match arg {
                        Value::Object(m) => m.get("script").and_then(value_as_string),
                        other => value_as_string(other),
                    }
                    .ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_PARSE_ERROR",
                            "`evalScript` requires a script string.",
                        )
                    })?;
                    check_script_source(&script)?;
                    Ok(FlowCommand::EvalScript { script })
                }
                "launchApp" => match arg {
                    Value::Null => Ok(FlowCommand::LaunchApp {
                        app_id: default_app_id.map(ToString::to_string),
                        clear_state: false,
                        stop_app: false,
                    }),
                    Value::String(pkg) => Ok(FlowCommand::LaunchApp {
                        app_id: Some(pkg.clone()),
                        clear_state: false,
                        stop_app: false,
                    }),
                    Value::Object(m) => Ok(FlowCommand::LaunchApp {
                        app_id: m
                            .get("appId")
                            .or_else(|| m.get("app_id"))
                            .and_then(value_as_string)
                            .or_else(|| default_app_id.map(ToString::to_string)),
                        clear_state: m
                            .get("clearState")
                            .or_else(|| m.get("clear_state"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                        stop_app: m
                            .get("stopApp")
                            .or_else(|| m.get("stop_app"))
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    }),
                    other => Err(CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        format!("Invalid `launchApp` argument: {other}"),
                    )),
                },
                "stopApp" => match arg {
                    Value::Null => Ok(FlowCommand::StopApp {
                        app_id: default_app_id.map(ToString::to_string),
                    }),
                    Value::String(pkg) => Ok(FlowCommand::StopApp {
                        app_id: Some(pkg.clone()),
                    }),
                    Value::Object(m) => Ok(FlowCommand::StopApp {
                        app_id: m
                            .get("appId")
                            .or_else(|| m.get("app_id"))
                            .and_then(value_as_string)
                            .or_else(|| default_app_id.map(ToString::to_string)),
                    }),
                    other => Err(CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        format!("Invalid `stopApp` argument: {other}"),
                    )),
                },
                "clearState" => match arg {
                    Value::Null => Ok(FlowCommand::ClearState {
                        app_id: default_app_id.map(ToString::to_string),
                    }),
                    Value::String(pkg) => Ok(FlowCommand::ClearState {
                        app_id: Some(pkg.clone()),
                    }),
                    Value::Object(m) => Ok(FlowCommand::ClearState {
                        app_id: m
                            .get("appId")
                            .or_else(|| m.get("app_id"))
                            .and_then(value_as_string)
                            .or_else(|| default_app_id.map(ToString::to_string)),
                    }),
                    other => Err(CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        format!("Invalid `clearState` argument: {other}"),
                    )),
                },
                "scrollUntilVisible" => match arg {
                    Value::Object(m) => {
                        let target_val =
                            m.get("element").or_else(|| m.get("target")).unwrap_or(arg);
                        let mut target = parse_target_value(target_val)?;
                        if let Some(opt) = m.get("optional").and_then(Value::as_bool) {
                            target.optional = target.optional || opt;
                        }
                        let direction = m.get("direction").and_then(value_as_string);
                        let timeout_ms = m
                            .get("timeout")
                            .or_else(|| m.get("timeout_ms"))
                            .and_then(Value::as_u64);
                        let max_scrolls = m
                            .get("maxScrolls")
                            .or_else(|| m.get("max_scrolls"))
                            .map(|v| parse_u32_value(v, "scrollUntilVisible.maxScrolls"))
                            .transpose()?;
                        Ok(FlowCommand::ScrollUntilVisible {
                            target,
                            direction,
                            timeout_ms,
                            max_scrolls,
                        })
                    }
                    other => Ok(FlowCommand::ScrollUntilVisible {
                        target: parse_target_value(other)?,
                        direction: None,
                        timeout_ms: None,
                        max_scrolls: None,
                    }),
                },
                "extendedWaitUntil" => {
                    let obj = arg.as_object().ok_or_else(|| {
                        CoreError::coded(
                            "FLOW_PARSE_ERROR",
                            "`extendedWaitUntil` requires `{ visible | notVisible, timeout? }`.",
                        )
                    })?;
                    let visible = obj.get("visible").map(parse_target_value).transpose()?;
                    let not_visible = obj
                        .get("notVisible")
                        .or_else(|| obj.get("not_visible"))
                        .map(parse_target_value)
                        .transpose()?;
                    if visible.is_none() && not_visible.is_none() {
                        return Err(CoreError::coded(
                            "FLOW_PARSE_ERROR",
                            "`extendedWaitUntil` requires at least one of `visible` or `notVisible`.",
                        ));
                    }
                    let timeout_ms = obj
                        .get("timeout")
                        .or_else(|| obj.get("timeout_ms"))
                        .and_then(Value::as_u64);
                    let optional = obj
                        .get("optional")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    Ok(FlowCommand::ExtendedWaitUntil {
                        visible,
                        not_visible,
                        timeout_ms,
                        optional,
                    })
                }
                "tapOn" => Ok(FlowCommand::TapOn(parse_target_value(arg)?)),
                "doubleTapOn" => Ok(FlowCommand::DoubleTapOn(parse_target_value(arg)?)),
                "longPressOn" => {
                    let duration_ms = arg
                        .as_object()
                        .and_then(|m| m.get("durationMs").or_else(|| m.get("duration_ms")))
                        .and_then(Value::as_u64);
                    Ok(FlowCommand::LongPressOn {
                        target: parse_target_value(arg)?,
                        duration_ms,
                    })
                }
                "inputText" => {
                    let text = match arg {
                        Value::Object(m) => {
                            m.get("text").and_then(value_as_string).ok_or_else(|| {
                                CoreError::coded(
                                    "FLOW_PARSE_ERROR",
                                    "`inputText` object requires `text`.",
                                )
                            })?
                        }
                        other => value_as_string(other).ok_or_else(|| {
                            CoreError::coded(
                                "FLOW_PARSE_ERROR",
                                "`inputText` requires a string value.",
                            )
                        })?,
                    };
                    Ok(FlowCommand::InputText { text })
                }
                "scroll" => {
                    let direction = match arg {
                        Value::Null => None,
                        Value::String(d) => Some(d.clone()),
                        Value::Object(m) => m.get("direction").and_then(value_as_string),
                        _ => None,
                    };
                    Ok(FlowCommand::Scroll { direction })
                }
                "swipe" => match arg {
                    Value::String(d) => Ok(FlowCommand::Swipe {
                        direction: Some(d.clone()),
                        start: None,
                        end: None,
                        duration_ms: None,
                    }),
                    Value::Object(m) => Ok(FlowCommand::Swipe {
                        direction: m.get("direction").and_then(value_as_string),
                        start: m.get("start").and_then(value_as_string),
                        end: m.get("end").and_then(value_as_string),
                        duration_ms: m
                            .get("duration")
                            .or_else(|| m.get("duration_ms"))
                            .and_then(Value::as_u64),
                    }),
                    other => Err(CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        format!("Invalid `swipe` argument: {other}"),
                    )),
                },
                "back" => Ok(FlowCommand::Back),
                "home" => Ok(FlowCommand::Home),
                "pressKey" => {
                    let key = match arg {
                        Value::Object(m) => {
                            m.get("key").and_then(value_as_string).ok_or_else(|| {
                                CoreError::coded("FLOW_PARSE_ERROR", "`pressKey` requires `key`.")
                            })?
                        }
                        other => value_as_string(other).ok_or_else(|| {
                            CoreError::coded("FLOW_PARSE_ERROR", "`pressKey` requires key string.")
                        })?,
                    };
                    Ok(FlowCommand::PressKey { key })
                }
                "assertVisible" => Ok(FlowCommand::AssertVisible(parse_target_value(arg)?)),
                "assertNotVisible" => Ok(FlowCommand::AssertNotVisible(parse_target_value(arg)?)),
                "waitUntilVisible" => {
                    let target = parse_target_value(arg)?;
                    let timeout_ms = target.timeout_ms;
                    Ok(FlowCommand::WaitUntilVisible { target, timeout_ms })
                }
                "waitForAnimationToEnd" => {
                    let timeout_ms = arg
                        .as_object()
                        .and_then(|m| m.get("timeout").or_else(|| m.get("timeout_ms")))
                        .and_then(Value::as_u64);
                    Ok(FlowCommand::WaitForAnimationToEnd { timeout_ms })
                }
                "sleep" => {
                    let ms = match arg {
                        Value::Number(n) => n.as_u64().ok_or_else(|| {
                            CoreError::coded(
                                "FLOW_PARSE_ERROR",
                                "`sleep` duration must be a non-negative integer ms.",
                            )
                        })?,
                        Value::Object(m) => m
                            .get("ms")
                            .or_else(|| m.get("duration"))
                            .and_then(Value::as_u64)
                            .ok_or_else(|| {
                                CoreError::coded(
                                    "FLOW_PARSE_ERROR",
                                    "`sleep` object requires `ms` or `duration`.",
                                )
                            })?,
                        other => {
                            return Err(CoreError::coded(
                                "FLOW_PARSE_ERROR",
                                format!("Invalid `sleep` argument: {other}"),
                            ));
                        }
                    };
                    Ok(FlowCommand::Sleep { ms })
                }
                other => Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    format!("Unsupported Maestro flow command `{other}`."),
                )),
            }
        }
        other => Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Invalid command entry in flow: {other}"),
        )),
    }
}

/// Split a raw document into `(header, commands)` values (JSON object/array or Maestro YAML).
fn split_flow_document(input: &str) -> CoreResult<(Value, Vec<Value>)> {
    let trimmed = input.strip_prefix('\u{feff}').unwrap_or(input).trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded("FLOW_PARSE_ERROR", "Flow input is empty."));
    }

    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        let raw: Value = serde_json::from_str(trimmed)
            .map_err(|e| CoreError::coded("FLOW_PARSE_ERROR", format!("Invalid JSON flow: {e}")))?;
        return match raw {
            Value::Array(arr) => Ok((Value::Object(Map::new()), arr)),
            Value::Object(mut obj) => match obj.remove("commands") {
                Some(Value::Array(arr)) => Ok((Value::Object(obj), arr)),
                _ => Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    "JSON flow object must include `commands` array.",
                )),
            },
            _ => Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                "JSON flow must be an object or array.",
            )),
        };
    }

    let lines = preprocess_yaml_lines(trimmed);
    if lines.is_empty() {
        return Err(CoreError::coded(
            "FLOW_PARSE_ERROR",
            "Flow contains only comments/whitespace.",
        ));
    }

    let sep_idx = lines.iter().position(|l| l.indent == 0 && l.text == "---");

    let (header_lines, body_lines) = match sep_idx {
        Some(idx) => (&lines[..idx], &lines[idx + 1..]),
        None => {
            let first_seq = lines
                .iter()
                .position(|l| l.indent == 0 && (l.text == "-" || l.text.starts_with("- ")));
            match first_seq {
                Some(idx) => (&lines[..idx], &lines[idx..]),
                None => (&lines[..], &lines[lines.len()..]),
            }
        }
    };

    let mut header_val = if header_lines.is_empty() {
        Value::Object(Map::new())
    } else {
        let mut pos = 0usize;
        parse_yaml_block(header_lines, &mut pos, 0)?
    };

    let body_val = if body_lines.is_empty() {
        header_val
            .as_object_mut()
            .and_then(|m| m.remove("commands"))
            .unwrap_or_else(|| Value::Array(Vec::new()))
    } else {
        let mut pos = 0usize;
        parse_yaml_block(body_lines, &mut pos, 0)?
    };

    let cmd_vals = match body_val {
        Value::Array(arr) => arr,
        Value::Object(mut obj) => match obj.remove("commands") {
            Some(Value::Array(arr)) => arr,
            _ => {
                return Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    "Flow body must be a YAML sequence (`- command`) or `{ commands: [...] }`.",
                ));
            }
        },
        other => {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Unexpected flow body value: {other}"),
            ));
        }
    };
    if !header_val.is_object() {
        header_val = Value::Object(Map::new());
    }
    Ok((header_val, cmd_vals))
}

/// Parse one flow document within `ctx`. Env precedence: `ctx.env` < header `env` < `overrides`.
fn parse_document(
    input: &str,
    ctx: &ParseCtx,
    overrides: &BTreeMap<String, String>,
) -> CoreResult<FlowSpec> {
    let (mut header_val, cmd_vals) = split_flow_document(input)?;

    let mut env = ctx.env.clone();
    if let Some(env_obj) = header_val.get("env").and_then(Value::as_object) {
        for (k, v) in env_obj {
            if let Some(s) = value_as_string(v) {
                let resolved = substitute_env_in_str(&s, &env);
                env.insert(k.clone(), resolved);
            }
        }
    }
    for (k, v) in overrides {
        env.insert(k.clone(), v.clone());
    }
    substitute_env_except(&mut header_val, &env, &["env"]);

    let app_id = header_val
        .get("appId")
        .or_else(|| header_val.get("app_id"))
        .and_then(value_as_string);
    let name = header_val.get("name").and_then(value_as_string);
    let display_id = header_val
        .get("displayId")
        .or_else(|| header_val.get("display_id"))
        .and_then(Value::as_u64)
        .map(|n| n as u32);

    let mut doc_ctx = ctx.clone();
    doc_ctx.env = env.clone();
    if app_id.is_some() {
        doc_ctx.default_app_id = app_id.clone();
    }
    let commands = cmd_vals
        .iter()
        .map(|item| parse_command_value(item, &doc_ctx))
        .collect::<CoreResult<Vec<_>>>()?;

    Ok(FlowSpec {
        app_id,
        name,
        display_id,
        env,
        commands,
    })
}

/// Parse a Maestro-compatible YAML or JSON flow string with additional caller env overrides.
///
/// `runFlow: file` sub-flows are refused (`FLOW_FILE_UNAVAILABLE`) because a bare string has no
/// confinement root; use [`parse_flow_str_with_options`] or [`parse_flow_file`] for those.
pub fn parse_flow_str_with_env(
    input: &str,
    extra_env: &BTreeMap<String, String>,
) -> CoreResult<FlowSpec> {
    parse_flow_str_with_options(
        input,
        &FlowParseOptions {
            env: extra_env.clone(),
            ..Default::default()
        },
    )
}

/// Parse a flow string with env + optional `runFlow: file` confinement root.
pub fn parse_flow_str_with_options(input: &str, opts: &FlowParseOptions) -> CoreResult<FlowSpec> {
    let ctx = ParseCtx::root(opts)?;
    parse_document(input, &ctx, &BTreeMap::new())
}

/// Parse a flow file. Sub-flows resolve relative to the file and are confined to
/// `opts.root_dir` (defaults to the file's parent directory).
pub fn parse_flow_file(path: &Path, opts: &FlowParseOptions) -> CoreResult<FlowSpec> {
    let canon = path
        .canonicalize()
        .map_err(|_| CoreError::coded("FLOW_FILE_NOT_FOUND", "Flow file not found."))?;
    let parent = canon.parent().map(Path::to_path_buf);
    let mut eff = opts.clone();
    if eff.root_dir.is_none() {
        eff.root_dir = parent.clone();
    }
    eff.base_dir = parent;
    let mut ctx = ParseCtx::root(&eff)?;
    if let Some(root) = ctx.root_dir.as_ref() {
        if !canon.starts_with(root) {
            return Err(CoreError::policy(
                "FLOW_PATH_ESCAPE",
                "Flow file lies outside the flow root.",
            ));
        }
    }
    let meta = std::fs::metadata(&canon)
        .map_err(|_| CoreError::coded("FLOW_FILE_NOT_FOUND", "Flow file is not readable."))?;
    if !meta.is_file() || meta.len() > MAX_SUBFLOW_FILE_BYTES {
        return Err(CoreError::coded(
            "FLOW_FILE_TOO_LARGE",
            format!("Flow file must be a regular file of at most {MAX_SUBFLOW_FILE_BYTES} bytes."),
        ));
    }
    let text = std::fs::read_to_string(&canon)
        .map_err(|_| CoreError::coded("FLOW_PARSE_ERROR", "Flow file is not valid UTF-8."))?;
    ctx.file_stack.push(canon);
    parse_document(&text, &ctx, &BTreeMap::new())
}

/// Parse a Maestro-compatible YAML or JSON flow string (`parse_flow_str`).
pub fn parse_flow_str(input: &str) -> CoreResult<FlowSpec> {
    parse_flow_str_with_env(input, &BTreeMap::new())
}

// ---------------------------------------------------------------------------
// Flow executor (runs against `AndroidClient`, including `AndroidClient::mock`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlowRunOptions {
    #[serde(default)]
    pub serial: Option<String>,
    #[serde(default)]
    pub session_key: Option<String>,
    #[serde(default)]
    pub control_epoch: Option<u64>,
    #[serde(default)]
    pub confirm_risky: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlowStepOutcome {
    pub index: usize,
    pub name: String,
    pub ok: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// `runFlow` nesting depth (0 = top level).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub depth: usize,
    /// `retry` attempt number this step ran in (0 = first attempt / no retry).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub attempt: u32,
    /// Failed step whose enclosing `retry` later succeeded (does not fail the run).
    #[serde(default, skip_serializing_if = "is_false")]
    pub superseded: bool,
    /// `runFlow` skipped because its `when` condition was false.
    #[serde(default, skip_serializing_if = "is_false")]
    pub skipped: bool,
    /// Self-healing resolution tier when `--heal` ran on this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heal_tier: Option<HealTier>,
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlowRunReport {
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    pub total_steps: usize,
    pub passed_steps: usize,
    pub failed_steps: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub skipped_steps: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub superseded_steps: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub healed_steps: usize,
    pub duration_ms: u64,
    pub steps: Vec<FlowStepOutcome>,
    /// Structured diagnostics emitted whenever `--heal` fell back past Tier 1 or failed to heal.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub divergences: Vec<StepDivergence>,
    /// Path to persisted `.cache.yaml` sidecar when `--heal` updated locators.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator_cache_path: Option<String>,
    /// Final shared `output` object produced by `evalScript` / `${output.x = ...}`.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub output: Map<String, Value>,
}

/// Resolution tier used during 3-tier local self-healing (`flow run --heal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealTier {
    Tier1Exact,
    Tier2SemanticCache,
    Tier3FuzzyAx,
}

/// Structured divergence diagnostic emitted whenever `flow run --heal` encounters a Tier 1 miss.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepDivergence {
    pub step_index: usize,
    pub step_name: String,
    pub original_target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_tier: Option<HealTier>,
    pub healed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_element_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_resource_id: Option<String>,
    pub confidence: f64,
    pub reason: String,
}

/// Normalized bounding box relative to screen dimensions (`[0.0, 1.0]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelativeBbox {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl RelativeBbox {
    pub fn from_element(el: &UiElement, screen_dims: (u32, u32)) -> Option<Self> {
        let (w, h) = screen_dims;
        if w == 0 || h == 0 {
            return None;
        }
        let wf = f64::from(w);
        let hf = f64::from(h);
        Some(Self {
            x: (f64::from(el.bounds.x) / wf).clamp(0.0, 1.0),
            y: (f64::from(el.bounds.y) / hf).clamp(0.0, 1.0),
            width: (f64::from(el.bounds.width) / wf).clamp(0.0, 1.0),
            height: (f64::from(el.bounds.height) / hf).clamp(0.0, 1.0),
        })
    }

    pub fn center(&self) -> (f64, f64) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn center_distance(&self, other: &Self) -> f64 {
        let (ax, ay) = self.center();
        let (bx, by) = other.center();
        ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
    }

    pub fn iou(&self, other: &Self) -> f64 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.width).min(other.x + other.width);
        let y2 = (self.y + self.height).min(other.y + other.height);
        let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
        let area_a = (self.width * self.height).max(0.0);
        let area_b = (other.width * other.height).max(0.0);
        let union = area_a + area_b - inter;
        if union <= 1e-9 { 0.0 } else { inter / union }
    }
}

/// Verified semantic locator cached per flow step in a `.cache.yaml` sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticLocator {
    pub step_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_desc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_bbox: Option<RelativeBbox>,
    #[serde(default)]
    pub verified_at_ms: u64,
    #[serde(default)]
    pub hit_count: u64,
}

impl SemanticLocator {
    pub fn from_ui_element(
        step_key: impl Into<String>,
        el: &UiElement,
        screen_dims: (u32, u32),
    ) -> Self {
        let label = el.label.trim();
        let text_opt = (!label.is_empty()).then(|| label.to_string());
        Self {
            step_key: step_key.into(),
            resource_id: el.resource_id.clone().filter(|s| !s.trim().is_empty()),
            content_desc: text_opt.clone(),
            text: text_opt,
            role: (!el.role.trim().is_empty()).then(|| el.role.clone()),
            package: el.package.clone().filter(|s| !s.trim().is_empty()),
            relative_bbox: RelativeBbox::from_element(el, screen_dims),
            verified_at_ms: now_epoch_ms(),
            hit_count: 1,
        }
    }
}

/// `.cache.yaml` sidecar storing verified semantic locators per flow step for Tier 2 self-healing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticLocatorCache {
    #[serde(default = "default_locator_cache_version")]
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_name: Option<String>,
    #[serde(default)]
    pub entries: BTreeMap<String, SemanticLocator>,
}

const fn default_locator_cache_version() -> u32 {
    1
}

impl Default for SemanticLocatorCache {
    fn default() -> Self {
        Self {
            version: default_locator_cache_version(),
            flow_name: None,
            entries: BTreeMap::new(),
        }
    }
}

impl SemanticLocatorCache {
    /// Compute default sidecar path (`foo.yaml` -> `foo.cache.yaml`).
    pub fn default_sidecar_path(flow_path: &Path) -> PathBuf {
        let stem = flow_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("flow");
        flow_path.with_file_name(format!("{stem}.cache.yaml"))
    }

    pub fn get(&self, step_key: &str) -> Option<&SemanticLocator> {
        self.entries.get(step_key)
    }

    pub fn upsert(&mut self, mut locator: SemanticLocator) {
        if locator.verified_at_ms == 0 {
            locator.verified_at_ms = now_epoch_ms();
        }
        if let Some(existing) = self.entries.get(&locator.step_key) {
            locator.hit_count = existing.hit_count.saturating_add(locator.hit_count.max(1));
        } else if locator.hit_count == 0 {
            locator.hit_count = 1;
        }
        self.entries.insert(locator.step_key.clone(), locator);
    }

    pub fn invalidate(&mut self, step_key: &str) -> bool {
        self.entries.remove(step_key).is_some()
    }

    pub fn invalidate_package(&mut self, package: &str) -> usize {
        let needle = package.trim().to_ascii_lowercase();
        let before = self.entries.len();
        self.entries.retain(|_, v| {
            v.package
                .as_deref()
                .is_none_or(|p| !p.eq_ignore_ascii_case(&needle))
        });
        before.saturating_sub(self.entries.len())
    }

    /// Serialize this cache into a human-readable deterministic `.cache.yaml` document.
    pub fn to_yaml_string(&self) -> String {
        let mut out = String::from("# agent-android SemanticLocatorCache (.cache.yaml)\n");
        let _ = writeln!(out, "version: {}", self.version);
        if let Some(ref name) = self.flow_name {
            let _ = writeln!(out, "flow_name: {}", yaml_quote(name));
        }
        if self.entries.is_empty() {
            out.push_str("entries: {}\n");
            return out;
        }
        out.push_str("entries:\n");
        for (k, loc) in &self.entries {
            let _ = writeln!(out, "  {}:", yaml_quote(k));
            let _ = writeln!(out, "    step_key: {}", yaml_quote(&loc.step_key));
            if let Some(ref rid) = loc.resource_id {
                let _ = writeln!(out, "    resource_id: {}", yaml_quote(rid));
            }
            if let Some(ref cd) = loc.content_desc {
                let _ = writeln!(out, "    content_desc: {}", yaml_quote(cd));
            }
            if let Some(ref txt) = loc.text {
                let _ = writeln!(out, "    text: {}", yaml_quote(txt));
            }
            if let Some(ref role) = loc.role {
                let _ = writeln!(out, "    role: {}", yaml_quote(role));
            }
            if let Some(ref pkg) = loc.package {
                let _ = writeln!(out, "    package: {}", yaml_quote(pkg));
            }
            if let Some(ref bb) = loc.relative_bbox {
                out.push_str("    relative_bbox:\n");
                let _ = writeln!(out, "      x: {:.6}", bb.x);
                let _ = writeln!(out, "      y: {:.6}", bb.y);
                let _ = writeln!(out, "      width: {:.6}", bb.width);
                let _ = writeln!(out, "      height: {:.6}", bb.height);
            }
            let _ = writeln!(out, "    verified_at_ms: {}", loc.verified_at_ms);
            let _ = writeln!(out, "    hit_count: {}", loc.hit_count);
        }
        out
    }

    /// Parse a `.cache.yaml` (or JSON) document using the built-in zero-dep YAML subset parser.
    pub fn from_yaml_str(raw: &str) -> CoreResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        if trimmed.starts_with('{') {
            return serde_json::from_str(trimmed).map_err(|e| {
                CoreError::coded(
                    "LOCATOR_CACHE_PARSE_ERROR",
                    format!("Invalid JSON cache: {e}"),
                )
            });
        }
        let lines = preprocess_yaml_lines(raw);
        if lines.is_empty() {
            return Ok(Self::default());
        }
        let mut pos = 0usize;
        let val = parse_yaml_block(&lines, &mut pos, 0)?;
        serde_json::from_value(val).map_err(|e| {
            CoreError::coded(
                "LOCATOR_CACHE_PARSE_ERROR",
                format!("Invalid .cache.yaml schema: {e}"),
            )
        })
    }

    pub fn load_yaml(path: &Path) -> CoreResult<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_yaml_str(&raw)
    }

    pub fn load_or_empty(path: &Path) -> CoreResult<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        Self::load_yaml(path)
    }

    /// Persist this cache atomically with `0600` permissions.
    pub fn save_yaml(&self, path: &Path) -> CoreResult<()> {
        let yaml = self.to_yaml_string();
        write_private_bytes(path, yaml.as_bytes())
    }
}

fn yaml_quote(raw: &str) -> String {
    serde_json::to_string(raw).unwrap_or_else(|_| format!("\"{}\"", raw.replace('"', "\\\"")))
}

/// Engine limits for flow execution (QuickJS budgets, global step budget, loop caps).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowEngineConfig {
    #[serde(default = "default_script_timeout_ms")]
    pub script_timeout_ms: u64,
    #[serde(default = "default_script_memory_bytes")]
    pub script_max_memory_bytes: usize,
    #[serde(default = "default_max_total_steps")]
    pub max_total_steps: usize,
    #[serde(default = "default_max_while_iterations")]
    pub max_while_iterations: u32,
    #[serde(default = "default_retry_backoff_ms")]
    pub retry_backoff_ms: u64,
    /// Seed for the shared `output` object.
    #[serde(default)]
    pub initial_output: Map<String, Value>,
    /// Enable 3-tier local self-healing (`Tier1Exact` -> `Tier2SemanticCache` -> `Tier3FuzzyAx`).
    #[serde(default)]
    pub heal: bool,
    /// Optional `.cache.yaml` sidecar path loaded before execution and persisted on update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator_cache_path: Option<PathBuf>,
    /// Optional in-memory seed for the semantic locator cache (overrides disk load when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_locator_cache: Option<SemanticLocatorCache>,
}

const fn default_script_timeout_ms() -> u64 {
    DEFAULT_FLOW_SCRIPT_TIMEOUT_MS
}
const fn default_script_memory_bytes() -> usize {
    DEFAULT_FLOW_SCRIPT_MEMORY_BYTES
}
const fn default_max_total_steps() -> usize {
    MAX_FLOW_TOTAL_STEPS
}
const fn default_max_while_iterations() -> u32 {
    MAX_FLOW_WHILE_ITERATIONS
}
const fn default_retry_backoff_ms() -> u64 {
    100
}

impl Default for FlowEngineConfig {
    fn default() -> Self {
        Self {
            script_timeout_ms: DEFAULT_FLOW_SCRIPT_TIMEOUT_MS,
            script_max_memory_bytes: DEFAULT_FLOW_SCRIPT_MEMORY_BYTES,
            max_total_steps: MAX_FLOW_TOTAL_STEPS,
            max_while_iterations: MAX_FLOW_WHILE_ITERATIONS,
            retry_backoff_ms: 100,
            initial_output: Map::new(),
            heal: false,
            locator_cache_path: None,
            initial_locator_cache: None,
        }
    }
}

impl FlowEngineConfig {
    /// Clamp caller-supplied limits to hard safety ceilings.
    pub fn clamped(&self) -> Self {
        Self {
            script_timeout_ms: self.script_timeout_ms.clamp(10, 10_000),
            script_max_memory_bytes: self
                .script_max_memory_bytes
                .clamp(1024 * 1024, 64 * 1024 * 1024),
            max_total_steps: self.max_total_steps.clamp(1, MAX_FLOW_TOTAL_STEPS),
            max_while_iterations: self
                .max_while_iterations
                .clamp(1, MAX_FLOW_WHILE_ITERATIONS),
            retry_backoff_ms: self.retry_backoff_ms.min(2_000),
            initial_output: self.initial_output.clone(),
            heal: self.heal,
            locator_cache_path: self.locator_cache_path.clone(),
            initial_locator_cache: self.initial_locator_cache.clone(),
        }
    }
}

/// Parse a single X or Y coordinate token (`"50%"` -> percentage of `screen_dim`,
/// `"500"` -> raw pixel coordinate).
pub fn parse_coord_axis(raw: &str, screen_dim: u32) -> CoreResult<f64> {
    let trimmed = raw.trim();
    if let Some(pct_str) = trimmed.strip_suffix('%') {
        let pct: f64 = pct_str.trim().parse().map_err(|_| {
            CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Invalid percentage coordinate `{raw}`."),
            )
        })?;
        if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Percentage coordinate `{raw}` must be between 0% and 100%."),
            ));
        }
        if screen_dim == 0 {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                "Cannot resolve percentage coordinate against zero screen dimension.",
            ));
        }
        Ok((pct / 100.0) * f64::from(screen_dim))
    } else {
        let px: f64 = trimmed.parse().map_err(|_| {
            CoreError::coded("FLOW_PARSE_ERROR", format!("Invalid coordinate `{raw}`."))
        })?;
        if !px.is_finite() {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Coordinate `{raw}` must be finite."),
            ));
        }
        Ok(px)
    }
}

/// Resolve a `"x,y"` point string (supporting independent pixel and `%` axes, e.g. `"50%, 500"`)
/// into `(x_px, y_px)` against `(screen_width, screen_height)`.
pub fn resolve_point_coords(
    point: &str,
    screen_width: u32,
    screen_height: u32,
) -> CoreResult<(f64, f64)> {
    let (xs, ys) = point.split_once(',').ok_or_else(|| {
        CoreError::coded(
            "FLOW_PARSE_ERROR",
            format!("Invalid point `{point}` (expected `x,y`)."),
        )
    })?;
    let x = parse_coord_axis(xs, screen_width)?;
    let y = parse_coord_axis(ys, screen_height)?;
    Ok((x, y))
}

fn point_has_mixed_units(point: &str) -> bool {
    let Some((xs, ys)) = point.split_once(',') else {
        return false;
    };
    xs.trim().ends_with('%') != ys.trim().ends_with('%')
}

fn target_to_action_fields_with_dims(
    target: &FlowTarget,
    act: &mut AndroidAction,
    screen_dims: Option<(u32, u32)>,
) -> CoreResult<()> {
    if let Some(sel) = target.to_selector_value() {
        act.selector = Some(sel);
        return Ok(());
    }
    if let Some(ref pt) = target.point {
        let (xs, ys) = pt.split_once(',').ok_or_else(|| {
            CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Invalid point `{pt}` (expected `x,y`)."),
            )
        })?;
        let x_is_pct = xs.trim().ends_with('%');
        let y_is_pct = ys.trim().ends_with('%');
        if let Some((w, h)) = screen_dims {
            let (x, y) = resolve_point_coords(pt, w, h)?;
            act.x = Some(x);
            act.y = Some(y);
            act.coord_space = None;
        } else if x_is_pct && y_is_pct {
            let x = parse_coord_axis(xs, 1000)?;
            let y = parse_coord_axis(ys, 1000)?;
            act.x = Some(x);
            act.y = Some(y);
            act.coord_space = Some("vlm1000".into());
        } else if !x_is_pct && !y_is_pct {
            act.x = Some(parse_coord_axis(xs, 1)?);
            act.y = Some(parse_coord_axis(ys, 1)?);
            act.coord_space = None;
        } else {
            return Err(CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!(
                    "Mixed percentage/pixel point `{pt}` requires screen dimensions to resolve."
                ),
            ));
        }
        return Ok(());
    }
    Err(CoreError::coded(
        "FLOW_PARSE_ERROR",
        "Flow target has neither selector nor coordinates.",
    ))
}

#[allow(dead_code)]
fn target_to_action_fields(target: &FlowTarget, act: &mut AndroidAction) -> CoreResult<()> {
    target_to_action_fields_with_dims(target, act, None)
}

fn ui_element_to_ax_node(el: &UiElement) -> AxNode {
    AxNode {
        element_ref: Some(el.element_ref.clone()),
        package: el.package.clone().unwrap_or_default(),
        role: el.role.clone(),
        text: el.label.clone(),
        label: el.label.clone(),
        resource_id: el.resource_id.clone().unwrap_or_default(),
        bounds: AxBounds::new(el.bounds.x, el.bounds.y, el.bounds.width, el.bounds.height),
        clickable: el.clickable,
        enabled: el.enabled,
        focused: el.focused,
        selected: el.selected,
        checked: el.checked,
        ..Default::default()
    }
}

fn target_to_selector_query(target: &FlowTarget) -> CoreResult<Option<SelectorQuery>> {
    let mut obj = Map::new();
    if let Some(ref t) = target.text {
        obj.insert("text".into(), Value::String(t.clone()));
    }
    if let Some(ref id) = target.id {
        obj.insert("resource_id".into(), Value::String(id.clone()));
    }
    if obj.is_empty() {
        Ok(None)
    } else {
        SelectorQuery::parse_value(&Value::Object(obj)).map(Some)
    }
}

fn element_matches_query_and_point(
    el: &UiElement,
    query: Option<&SelectorQuery>,
    has_point: bool,
    resolved_point: Option<(f64, f64)>,
) -> bool {
    if let Some(q) = query {
        let ax = ui_element_to_ax_node(el);
        if !q.matches_node(&ax, None) {
            return false;
        }
    }
    if has_point {
        let Some((px, py)) = resolved_point else {
            return false;
        };
        if el.bounds.width <= 0 || el.bounds.height <= 0 {
            return false;
        }
        let x1 = f64::from(el.bounds.x);
        let y1 = f64::from(el.bounds.y);
        let x2 = f64::from(el.bounds.x + el.bounds.width);
        let y2 = f64::from(el.bounds.y + el.bounds.height);
        if px < x1 || px > x2 || py < y1 || py > y2 {
            return false;
        }
    }
    true
}

fn element_matches_target_with_point(
    el: &UiElement,
    target: &FlowTarget,
    resolved_point: Option<(f64, f64)>,
) -> bool {
    let Ok(query) = target_to_selector_query(target) else {
        return false;
    };
    element_matches_query_and_point(el, query.as_ref(), target.point.is_some(), resolved_point)
}

fn select_matching_element<'a>(
    elements: &'a [UiElement],
    target: &FlowTarget,
    screen_dims: (u32, u32),
) -> CoreResult<Option<&'a UiElement>> {
    let query = target_to_selector_query(target)?;
    let resolved_point = if let Some(ref pt) = target.point {
        Some(resolve_point_coords(pt, screen_dims.0, screen_dims.1)?)
    } else {
        None
    };
    let idx = target.index.unwrap_or(0);
    Ok(elements
        .iter()
        .filter(|el| {
            element_matches_query_and_point(
                el,
                query.as_ref(),
                target.point.is_some(),
                resolved_point,
            )
        })
        .nth(idx))
}

#[allow(dead_code)]
fn element_matches_target(el: &UiElement, target: &FlowTarget) -> bool {
    let resolved_point = target
        .point
        .as_deref()
        .and_then(|pt| resolve_point_coords(pt, 1000, 1000).ok());
    element_matches_target_with_point(el, target, resolved_point)
}

fn named_action(action: &str) -> AndroidAction {
    AndroidAction {
        action: action.to_string(),
        ..Default::default()
    }
}

fn is_optional_swallowable_error(e: &CoreError) -> bool {
    if e.outcome() == crate::error::Outcome::Unknown || e.exit_code() == crate::error::EXIT_POLICY {
        return false;
    }
    if matches!(
        e.code(),
        "ESTOP_ACTIVE"
            | "PAUSED_BY_HUMAN"
            | "INPUT_QUARANTINED"
            | "SESSION_TAINTED"
            | "CONTROL_DISABLED"
            | "SECRET_SCOPE_DENIED"
            | "IRREVERSIBLE_ACTION_BLOCKED"
            | "EPOCH_MISMATCH"
            | "APPROVAL_REQUIRED"
            | "PACKAGE_SCOPE_BLOCKED"
    ) {
        return false;
    }
    matches!(
        e.code(),
        "ELEMENT_NOT_FOUND"
            | "SELECTOR_NOT_FOUND"
            | "TARGET_NOT_FOUND"
            | "SCROLL_TARGET_NOT_FOUND"
            | "WAIT_TIMEOUT"
            | "ASSERT_VISIBLE_FAILED"
            | "ASSERT_NOT_VISIBLE_FAILED"
    )
}

fn apply_optional(res: CoreResult<()>, optional: bool) -> CoreResult<()> {
    match res {
        Ok(()) => Ok(()),
        Err(e) if optional && is_optional_swallowable_error(&e) => Ok(()),
        Err(e) => Err(e),
    }
}

async fn prepare_target_action(
    client: &AndroidClient,
    target: &FlowTarget,
    act: &mut AndroidAction,
    opts: &FlowRunOptions,
    default_display_id: Option<u32>,
) -> CoreResult<()> {
    act.serial = opts.serial.clone();
    act.session_key = opts.session_key.clone();
    act.control_epoch = opts.control_epoch;
    act.confirm_risky = opts.confirm_risky;
    act.display_id = target.display_id.or(default_display_id);
    if target.to_selector_value().is_none()
        && target.point.as_deref().is_some_and(point_has_mixed_units)
    {
        let obs_opts = ObserveOptions {
            serial: opts.serial.clone(),
            display_id: act.display_id,
            elements_mode: Some("none".into()),
            ..Default::default()
        };
        let (obs, _) = client.observe(&obs_opts).await?;
        let w = obs.get("width").and_then(Value::as_u64).unwrap_or(1080) as u32;
        let h = obs.get("height").and_then(Value::as_u64).unwrap_or(2400) as u32;
        target_to_action_fields_with_dims(target, act, Some((w, h)))
    } else {
        target_to_action_fields_with_dims(target, act, None)
    }
}

async fn assert_target_visibility(
    client: &AndroidClient,
    target: &FlowTarget,
    opts: &FlowRunOptions,
    default_display_id: Option<u32>,
    expect_visible: bool,
) -> CoreResult<()> {
    let obs_opts = ObserveOptions {
        serial: opts.serial.clone(),
        display_id: target.display_id.or(default_display_id),
        ..Default::default()
    };
    let timeout = Duration::from_millis(target.timeout_ms.unwrap_or(0));
    let deadline = Instant::now() + timeout;
    let mut backoff = Duration::from_millis(50);

    loop {
        let (obs, _) = client.observe(&obs_opts).await?;
        let elements: Vec<UiElement> = obs
            .get("elements")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let w = obs.get("width").and_then(Value::as_u64).unwrap_or(1080) as u32;
        let h = obs.get("height").and_then(Value::as_u64).unwrap_or(2400) as u32;
        let found = select_matching_element(&elements, target, (w, h))?.is_some();

        if found == expect_visible {
            return Ok(());
        }

        let now = Instant::now();
        if now >= deadline {
            return if expect_visible {
                Err(CoreError::coded(
                    "ASSERT_VISIBLE_FAILED",
                    format!("Expected visible target ({}) not found.", target.describe()),
                ))
            } else {
                Err(CoreError::coded(
                    "ASSERT_NOT_VISIBLE_FAILED",
                    format!("Target ({}) was unexpectedly visible.", target.describe()),
                ))
            };
        }

        let sleep_dur = backoff.min(deadline.saturating_duration_since(now));
        tokio::time::sleep(sleep_dur).await;
        backoff = (backoff * 2).min(Duration::from_millis(250));
    }
}

/// Codes that must never be retried (`retry`) because they are policy refusals, structural engine
/// limits, or require a human / fresh observation first.
fn is_retryable_error(e: &CoreError) -> bool {
    if e.outcome() == crate::error::Outcome::Unknown || e.exit_code() == crate::error::EXIT_POLICY {
        return false;
    }
    !matches!(
        e.code(),
        "ESTOP_ACTIVE"
            | "PAUSED_BY_HUMAN"
            | "INPUT_QUARANTINED"
            | "SESSION_TAINTED"
            | "CONTROL_DISABLED"
            | "SECRET_SCOPE_DENIED"
            | "IRREVERSIBLE_ACTION_BLOCKED"
            | "EPOCH_MISMATCH"
            | "APPROVAL_REQUIRED"
            | "PACKAGE_SCOPE_BLOCKED"
            | "FLAG_SECURE_BLOCKED"
            | "FLOW_STEP_BUDGET"
            | "FLOW_LOOP_LIMIT"
            | "FLOW_RECURSION_LIMIT"
            | "FLOW_PARSE_ERROR"
            | "INVALID_PARAMS"
            | "SCRIPTING_DISABLED"
    )
}

/// Execution scope: inherited defaults + scoped `runFlow` env.
#[derive(Debug, Clone)]
struct ExecScope<'a> {
    default_app_id: Option<&'a str>,
    default_display_id: Option<u32>,
    env: BTreeMap<String, String>,
    depth: usize,
    attempt: u32,
}

/// Result of resolving one `${...}` / `{{...}}` template.
enum TemplateValue {
    Resolved(Value),
    Verbatim,
}

fn render_template_value(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// JavaScript-style truthiness for `when.true` / `while.true`.
fn js_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0 && !f.is_nan()),
        Value::String(s) => literal_truthy(s),
        Value::Array(_) | Value::Object(_) => true,
    }
}

fn literal_truthy(s: &str) -> bool {
    !matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "false" | "0" | "null" | "undefined" | "no" | "off" | "nan"
    )
}

/// Pure-Rust dotted lookup for `output.a.b` (no QuickJS needed for plain reads).
fn lookup_output_path(output: &Map<String, Value>, inner: &str) -> Option<Option<Value>> {
    let trimmed = inner.trim();
    let rest = trimmed.strip_prefix("output")?;
    if rest.is_empty() {
        return Some(Some(Value::Object(output.clone())));
    }
    let rest = rest.strip_prefix('.')?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.iter().any(|p| !is_js_identifier(p)) {
        return None;
    }
    let mut cur = output.get(parts[0]);
    for p in &parts[1..] {
        cur = cur.and_then(|v| v.get(p));
    }
    Some(cur.cloned())
}

fn value_has_templates(v: &Value) -> bool {
    match v {
        Value::String(s) => s.contains("${") || s.contains("{{"),
        Value::Array(a) => a.iter().any(value_has_templates),
        Value::Object(m) => m.values().any(value_has_templates),
        _ => false,
    }
}

/// Strip a single enclosing `${ ... }` so `evalScript: ${output.x = 1}` runs `output.x = 1`.
fn unwrap_script_template(script: &str) -> &str {
    let t = script.trim();
    if t.starts_with("${") {
        if let Some(close) = find_dollar_close(t, 2) {
            if close + 1 == t.len() {
                return &t[2..close];
            }
        }
    }
    t
}

/// Hard limits for one sandboxed flow-script evaluation.
#[derive(Debug, Clone, Copy)]
struct FlowScriptLimits {
    timeout_ms: u64,
    max_memory_bytes: usize,
}

#[cfg(feature = "scripting")]
const FLOW_SCRIPT_STRIP_JS: &str = r#"
(() => {
    for (const f of [function () {}, function* () {}, async function () {}, async function* () {}]) {
        try {
            Object.defineProperty(Object.getPrototypeOf(f), "constructor", {
                value: undefined, writable: false, configurable: false
            });
        } catch (_) {}
    }
    delete globalThis.eval;
    delete globalThis.Function;
    if (typeof globalThis.eval !== "undefined" || typeof globalThis.Function !== "undefined") {
        throw new Error("SCRIPT_SANDBOX_VIOLATION: eval/Function remain accessible");
    }
})();
"#;

/// Evaluate `code` in a fresh, isolated QuickJS runtime with no host bindings (no filesystem,
/// network, device, or process access), a heap cap, and a wall-clock interrupt. Returns the
/// expression result and the (possibly mutated) shared `output` object.
#[cfg(feature = "scripting")]
fn eval_flow_js_blocking(
    code: &str,
    output: &Map<String, Value>,
    env: &BTreeMap<String, String>,
    limits: FlowScriptLimits,
) -> CoreResult<(Value, Map<String, Value>)> {
    use rquickjs::{Context, Runtime};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let rt = Runtime::new().map_err(|e| {
        CoreError::coded(
            "FLOW_SCRIPT_ERROR",
            format!("QuickJS runtime init failed: {e}"),
        )
    })?;
    rt.set_memory_limit(limits.max_memory_bytes);
    rt.set_max_stack_size(256 * 1024);
    let deadline = Instant::now() + Duration::from_millis(limits.timeout_ms.max(1));
    let timed_out = Arc::new(AtomicBool::new(false));
    let timed_out_ih = Arc::clone(&timed_out);
    rt.set_interrupt_handler(Some(Box::new(move || {
        if Instant::now() > deadline {
            timed_out_ih.store(true, Ordering::SeqCst);
            return true;
        }
        false
    })));
    let ctx = Context::full(&rt).map_err(|e| {
        CoreError::coded(
            "FLOW_SCRIPT_ERROR",
            format!("QuickJS context init failed: {e}"),
        )
    })?;

    ctx.with(|ctx: rquickjs::Ctx<'_>| flow_js_body(ctx, code, output, env, limits, &timed_out))
}

#[cfg(feature = "scripting")]
fn flow_js_body<'js>(
    ctx: rquickjs::Ctx<'js>,
    code: &str,
    output: &Map<String, Value>,
    env: &BTreeMap<String, String>,
    limits: FlowScriptLimits,
    timed_out: &std::sync::atomic::AtomicBool,
) -> CoreResult<(Value, Map<String, Value>)> {
    use std::sync::atomic::Ordering;
    {
        let js_err = |e: rquickjs::Error, ctx: &rquickjs::Ctx<'js>| -> CoreError {
            if timed_out.load(Ordering::SeqCst) {
                return CoreError::coded(
                    "FLOW_SCRIPT_TIMEOUT",
                    format!("Flow script exceeded {} ms.", limits.timeout_ms),
                );
            }
            let detail = ctx
                .catch()
                .as_exception()
                .and_then(|ex| ex.message())
                .unwrap_or_else(|| e.to_string());
            CoreError::coded("FLOW_SCRIPT_ERROR", detail)
        };
        let globals = ctx.globals();
        let _: rquickjs::Value<'_> = ctx
            .eval(FLOW_SCRIPT_STRIP_JS)
            .map_err(|e| js_err(e, &ctx))?;
        let out_json = serde_json::to_string(output).unwrap_or_else(|_| "{}".into());
        let out_val = ctx
            .json_parse(out_json.as_bytes())
            .map_err(|e| js_err(e, &ctx))?;
        globals
            .set("output", out_val)
            .map_err(|e| js_err(e, &ctx))?;
        let env_json = serde_json::to_string(env).unwrap_or_else(|_| "{}".into());
        let env_val = ctx
            .json_parse(env_json.as_bytes())
            .map_err(|e| js_err(e, &ctx))?;
        globals.set("env", env_val).map_err(|e| js_err(e, &ctx))?;
        let maestro_val = ctx
            .json_parse(br#"{"platform":"android"}"#.as_slice())
            .map_err(|e| js_err(e, &ctx))?;
        globals
            .set("maestro", maestro_val)
            .map_err(|e| js_err(e, &ctx))?;
        for (k, v) in env {
            if !is_js_identifier(k) {
                continue;
            }
            let existing: rquickjs::Value<'_> =
                globals.get(k.as_str()).map_err(|e| js_err(e, &ctx))?;
            if existing.is_undefined() {
                globals
                    .set(k.as_str(), v.as_str())
                    .map_err(|e| js_err(e, &ctx))?;
            }
        }

        let res: rquickjs::Value<'_> = ctx.eval(code).map_err(|e| js_err(e, &ctx))?;
        if timed_out.load(Ordering::SeqCst) {
            return Err(CoreError::coded(
                "FLOW_SCRIPT_TIMEOUT",
                format!("Flow script exceeded {} ms.", limits.timeout_ms),
            ));
        }
        let stringify = |v: rquickjs::Value<'js>| -> CoreResult<Value> {
            let s = ctx
                .json_stringify(v)
                .map_err(|e| js_err(e, &ctx))?
                .and_then(|s| s.to_string().ok());
            Ok(match s {
                Some(raw) => serde_json::from_str(&raw).unwrap_or(Value::Null),
                None => Value::Null,
            })
        };
        let result = stringify(res)?;
        let out_after: rquickjs::Value<'_> = globals.get("output").map_err(|e| js_err(e, &ctx))?;
        let out_after = match stringify(out_after)? {
            Value::Object(m) => m,
            _ => {
                return Err(CoreError::coded(
                    "FLOW_SCRIPT_ERROR",
                    "Flow script must keep `output` a plain object.",
                ));
            }
        };
        let size = serde_json::to_string(&out_after)
            .map(|s| s.len())
            .unwrap_or(0);
        if size > MAX_FLOW_OUTPUT_BYTES {
            return Err(CoreError::coded(
                "FLOW_OUTPUT_TOO_LARGE",
                format!("Flow `output` exceeds {MAX_FLOW_OUTPUT_BYTES} bytes."),
            ));
        }
        Ok((result, out_after))
    }
}

#[cfg(not(feature = "scripting"))]
fn eval_flow_js_blocking(
    _code: &str,
    _output: &Map<String, Value>,
    _env: &BTreeMap<String, String>,
    _limits: FlowScriptLimits,
) -> CoreResult<(Value, Map<String, Value>)> {
    Err(CoreError::coded(
        "SCRIPTING_DISABLED",
        "evalScript / JS templates require the `scripting` feature.",
    ))
}

type FlowFuture<'s> =
    std::pin::Pin<Box<dyn std::future::Future<Output = CoreResult<()>> + Send + 's>>;

/// Stateful Maestro engine: shared `output`, global step budget, and step journal.
struct FlowEngine<'a> {
    client: &'a AndroidClient,
    opts: &'a FlowRunOptions,
    cfg: FlowEngineConfig,
    steps: Vec<FlowStepOutcome>,
    output: Map<String, Value>,
    leaf_count: usize,
    locator_cache: SemanticLocatorCache,
    divergences: Vec<StepDivergence>,
    last_heal_tier: Option<HealTier>,
}

/// Errors eligible for local 3-tier self-healing (`--heal`).
///
/// Strictly refuses `Outcome::Unknown`, policy refusals, halts, taint, and transport errors.
pub fn is_healable_error(e: &CoreError) -> bool {
    if e.outcome() == Outcome::Unknown || e.exit_code() == crate::error::EXIT_POLICY {
        return false;
    }
    matches!(
        e.code(),
        "ELEMENT_NOT_FOUND"
            | "SELECTOR_NOT_FOUND"
            | "TARGET_NOT_FOUND"
            | "ASSERT_VISIBLE_FAILED"
            | "WAIT_TIMEOUT"
    )
}

fn step_locator_key(step_index: usize, command: &str, target: &FlowTarget) -> String {
    format!("{step_index}:{command}:{}", target.describe())
}

fn resource_id_tail(rid: &str) -> &str {
    rid.rsplit('/').next().unwrap_or(rid).trim()
}

fn token_overlap_similarity(a: &str, b: &str) -> f64 {
    let tok = |s: &str| -> Vec<String> {
        s.to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 2)
            .map(ToString::to_string)
            .collect()
    };
    let ta = tok(a);
    let tb = tok(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let matches = ta.iter().filter(|t| tb.contains(t)).count();
    if matches == 0 {
        return 0.0;
    }
    let min_len = ta.len().min(tb.len()) as f64;
    let max_len = ta.len().max(tb.len()) as f64;
    // Blend containment (helps "Wi-Fi Settings" -> "Wi-Fi") with Jaccard-like precision.
    let containment = matches as f64 / min_len;
    let precision = matches as f64 / max_len;
    0.55 * containment + 0.45 * precision
}

/// Pure deterministic Tier 2 (`SemanticLocatorCache`) -> Tier 3 (fuzzy AX text/role/bbox)
/// resolver used by `flow run --heal`.
pub fn resolve_healed_element(
    elements: &[UiElement],
    screen_dims: (u32, u32),
    target: &FlowTarget,
    cached: Option<&SemanticLocator>,
    prefer_clickable: bool,
) -> Option<(UiElement, HealTier, f64, String)> {
    if elements.is_empty() {
        return None;
    }

    // Tier 2: SemanticLocatorCache lookup (resource_id, content_desc/text, role, relative_bbox)
    if let Some(loc) = cached {
        let mut best_t2: Option<(&UiElement, f64, String)> = None;
        for el in elements {
            let mut score = 0.0_f64;
            let mut why = String::new();

            if let (Some(c_rid), Some(e_rid)) =
                (loc.resource_id.as_deref(), el.resource_id.as_deref())
                && !c_rid.trim().is_empty()
            {
                if e_rid.eq_ignore_ascii_case(c_rid) {
                    score = score.max(0.98);
                    why = format!("cached resource_id exact match '{e_rid}'");
                } else if !resource_id_tail(c_rid).is_empty()
                    && resource_id_tail(e_rid).eq_ignore_ascii_case(resource_id_tail(c_rid))
                {
                    score = score.max(0.92);
                    why = format!("cached resource_id tail match '{e_rid}'");
                }
            }

            let role_matches = loc
                .role
                .as_deref()
                .is_some_and(|r| !r.is_empty() && el.role.eq_ignore_ascii_case(r));

            for cached_text in [loc.text.as_deref(), loc.content_desc.as_deref()]
                .into_iter()
                .flatten()
            {
                if cached_text.trim().is_empty() || el.label.trim().is_empty() {
                    continue;
                }
                if el.label.trim().eq_ignore_ascii_case(cached_text.trim()) {
                    let s = if role_matches { 0.93 } else { 0.85 };
                    if s > score {
                        score = s;
                        why = format!(
                            "cached text match '{}' (role_match={role_matches})",
                            el.label
                        );
                    }
                } else {
                    let sim = fuzzy_text_similarity(cached_text, &el.label);
                    if sim >= 0.70 {
                        let s =
                            (0.68 + 0.22 * sim + if role_matches { 0.05 } else { 0.0 }).min(0.91);
                        if s > score {
                            score = s;
                            why = format!(
                                "cached fuzzy text match '{}' (sim={sim:.2}, role_match={role_matches})",
                                el.label
                            );
                        }
                    }
                }
            }

            if let (Some(c_bb), Some(e_bb)) = (
                loc.relative_bbox,
                RelativeBbox::from_element(el, screen_dims),
            ) {
                let iou = c_bb.iou(&e_bb);
                let dist = c_bb.center_distance(&e_bb);
                if (iou >= 0.35 || dist <= 0.10) && (role_matches || loc.role.is_none()) {
                    let prox = (1.0 - (dist / 0.25).min(1.0)).max(0.0);
                    let s = (0.70 + 0.15 * iou + 0.10 * prox).min(0.89);
                    if s > score {
                        score = s;
                        why = format!(
                            "cached relative_bbox match (iou={iou:.2}, dist={dist:.3}, role_match={role_matches})"
                        );
                    }
                }
            }

            if score >= 0.70 && best_t2.as_ref().is_none_or(|b| score > b.1) {
                best_t2 = Some((el, score, why));
            }
        }
        if let Some((el, score, why)) = best_t2 {
            return Some((
                el.clone(),
                HealTier::Tier2SemanticCache,
                (score * 1000.0).round() / 1000.0,
                why,
            ));
        }
    }

    // Tier 3: Fuzzy AX text / resource_id token / role / bbox proximity match
    let target_point_rel = target.point.as_deref().and_then(|pt| {
        let (px, py) = resolve_point_coords(pt, screen_dims.0.max(1), screen_dims.1.max(1)).ok()?;
        Some((
            (px / f64::from(screen_dims.0.max(1))).clamp(0.0, 1.0),
            (py / f64::from(screen_dims.1.max(1))).clamp(0.0, 1.0),
        ))
    });
    let cached_center_rel = cached.and_then(|c| c.relative_bbox.map(|b| b.center()));
    let anchor_rel = target_point_rel.or(cached_center_rel);

    let id_hint = target
        .id
        .as_deref()
        .map(|raw| resource_id_tail(raw).replace(['_', '-'], " "));

    let mut best_t3: Option<(&UiElement, f64, String)> = None;
    for el in elements {
        let mut text_score = 0.0_f64;
        if let Some(ref t) = target.text
            && !t.trim().is_empty()
            && !el.label.trim().is_empty()
        {
            text_score = text_score
                .max(fuzzy_text_similarity(t, &el.label))
                .max(token_overlap_similarity(t, &el.label));
        }
        if let Some(ref hint) = id_hint
            && !hint.trim().is_empty()
        {
            if let Some(ref e_rid) = el.resource_id {
                let tail = resource_id_tail(e_rid).replace(['_', '-'], " ");
                text_score = text_score.max(fuzzy_text_similarity(hint, &tail));
            }
            if !el.label.trim().is_empty() {
                text_score = text_score.max(fuzzy_text_similarity(hint, &el.label) * 0.90);
            }
        }

        let mut prox_bonus = 0.0_f64;
        if let (Some((ax, ay)), Some(bb)) =
            (anchor_rel, RelativeBbox::from_element(el, screen_dims))
        {
            let (bx, by) = bb.center();
            let dist = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
            if dist <= 0.25 {
                prox_bonus = (1.0 - dist / 0.25) * 0.18;
            }
        }

        let role_bonus = if prefer_clickable && el.clickable {
            0.08
        } else if !prefer_clickable {
            0.04
        } else {
            0.0
        };

        // Require non-trivial textual or positional signal so unrelated elements never match.
        if text_score < 0.45 && prox_bonus < 0.12 {
            continue;
        }
        let total = (text_score * 0.85 + prox_bonus + role_bonus).min(0.95);
        if total >= 0.55 && best_t3.as_ref().is_none_or(|b| total > b.1) {
            best_t3 = Some((
                el,
                total,
                format!(
                    "fuzzy AX match '{}' (text_sim={text_score:.2}, prox={prox_bonus:.2}, clickable={})",
                    el.label, el.clickable
                ),
            ));
        }
    }

    best_t3.map(|(el, score, why)| {
        (
            el.clone(),
            HealTier::Tier3FuzzyAx,
            (score * 1000.0).round() / 1000.0,
            why,
        )
    })
}

impl<'a> FlowEngine<'a> {
    fn new(client: &'a AndroidClient, opts: &'a FlowRunOptions, cfg: &FlowEngineConfig) -> Self {
        let cfg = cfg.clamped();
        let output = cfg.initial_output.clone();
        let locator_cache = if let Some(ref seed) = cfg.initial_locator_cache {
            seed.clone()
        } else if cfg.heal {
            cfg.locator_cache_path
                .as_deref()
                .and_then(|p| SemanticLocatorCache::load_or_empty(p).ok())
                .unwrap_or_default()
        } else {
            SemanticLocatorCache::default()
        };
        Self {
            client,
            opts,
            cfg,
            steps: Vec::new(),
            output,
            leaf_count: 0,
            locator_cache,
            divergences: Vec::new(),
            last_heal_tier: None,
        }
    }

    fn limits(&self) -> FlowScriptLimits {
        FlowScriptLimits {
            timeout_ms: self.cfg.script_timeout_ms,
            max_memory_bytes: self.cfg.script_max_memory_bytes,
        }
    }

    fn push_step(
        &mut self,
        scope: &ExecScope<'_>,
        name: String,
        started: Instant,
        res: &CoreResult<()>,
    ) {
        let index = self.steps.len() + 1;
        let heal_tier = self.last_heal_tier.take();
        self.steps.push(FlowStepOutcome {
            index,
            name,
            ok: res.is_ok(),
            duration_ms: started.elapsed().as_millis() as u64,
            error: res.as_ref().err().map(|e| format!("{}: {e}", e.code())),
            depth: scope.depth,
            attempt: scope.attempt,
            superseded: false,
            skipped: false,
            heal_tier,
        });
    }

    async fn exec_target_action_with_heal(
        &mut self,
        action_name: &str,
        step_label: &str,
        target: &FlowTarget,
        hold_secs: Option<f64>,
        default_display_id: Option<u32>,
    ) -> CoreResult<()> {
        let mut act = named_action(action_name);
        act.hold = hold_secs;
        let prep =
            prepare_target_action(self.client, target, &mut act, self.opts, default_display_id)
                .await;
        let tier1_res = match prep {
            Ok(()) => self.client.act(&act).await,
            Err(e) => Err(e),
        };
        match tier1_res {
            Ok(_) => {
                if self.cfg.heal {
                    self.last_heal_tier = Some(HealTier::Tier1Exact);
                }
                Ok(())
            }
            Err(e) if !self.cfg.heal || !is_healable_error(&e) => Err(e),
            Err(orig_err) => {
                let step_index = self.steps.len() + 1;
                let step_key = step_locator_key(step_index, action_name, target);
                let obs_opts = ObserveOptions {
                    serial: self.opts.serial.clone(),
                    display_id: target.display_id.or(default_display_id),
                    ..Default::default()
                };
                let (obs, _) = match self.client.observe(&obs_opts).await {
                    Ok(v) => v,
                    Err(_) => {
                        self.divergences.push(StepDivergence {
                            step_index,
                            step_name: step_label.to_string(),
                            original_target: target.describe(),
                            resolved_tier: None,
                            healed: false,
                            matched_element_ref: None,
                            matched_label: None,
                            matched_resource_id: None,
                            confidence: 0.0,
                            reason: format!(
                                "Tier 1 failed ({}: {orig_err}); observe during heal failed.",
                                orig_err.code()
                            ),
                        });
                        return Err(orig_err);
                    }
                };
                let elements: Vec<UiElement> = obs
                    .get("elements")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();
                let dims = (
                    obs.get("width").and_then(Value::as_u64).unwrap_or(1080) as u32,
                    obs.get("height").and_then(Value::as_u64).unwrap_or(2400) as u32,
                );
                let cached = self.locator_cache.get(&step_key).cloned();
                let Some((matched, tier, confidence, reason)) =
                    resolve_healed_element(&elements, dims, target, cached.as_ref(), true)
                else {
                    self.divergences.push(StepDivergence {
                        step_index,
                        step_name: step_label.to_string(),
                        original_target: target.describe(),
                        resolved_tier: None,
                        healed: false,
                        matched_element_ref: None,
                        matched_label: None,
                        matched_resource_id: None,
                        confidence: 0.0,
                        reason: format!(
                            "Tier 1 failed ({}) and neither Tier 2 cache nor Tier 3 fuzzy AX matched any of {} elements.",
                            orig_err.code(),
                            elements.len()
                        ),
                    });
                    return Err(orig_err);
                };

                let mut healed_act = named_action(action_name);
                healed_act.serial = self.opts.serial.clone();
                healed_act.session_key = self.opts.session_key.clone();
                healed_act.control_epoch = self.opts.control_epoch;
                healed_act.confirm_risky = self.opts.confirm_risky;
                healed_act.display_id = target.display_id.or(default_display_id);
                healed_act.hold = hold_secs;
                healed_act.x = Some(f64::from(matched.center.0));
                healed_act.y = Some(f64::from(matched.center.1));

                match self.client.act(&healed_act).await {
                    Ok(_) => {
                        self.locator_cache
                            .upsert(SemanticLocator::from_ui_element(step_key, &matched, dims));
                        self.last_heal_tier = Some(tier);
                        self.divergences.push(StepDivergence {
                            step_index,
                            step_name: step_label.to_string(),
                            original_target: target.describe(),
                            resolved_tier: Some(tier),
                            healed: true,
                            matched_element_ref: Some(matched.element_ref.clone()),
                            matched_label: (!matched.label.is_empty())
                                .then(|| matched.label.clone()),
                            matched_resource_id: matched.resource_id.clone(),
                            confidence,
                            reason,
                        });
                        Ok(())
                    }
                    Err(dispatch_err) => {
                        self.divergences.push(StepDivergence {
                            step_index,
                            step_name: step_label.to_string(),
                            original_target: target.describe(),
                            resolved_tier: Some(tier),
                            healed: false,
                            matched_element_ref: Some(matched.element_ref.clone()),
                            matched_label: (!matched.label.is_empty())
                                .then(|| matched.label.clone()),
                            matched_resource_id: matched.resource_id.clone(),
                            confidence,
                            reason: format!(
                                "{reason}; healed dispatch failed ({}: {dispatch_err})",
                                dispatch_err.code()
                            ),
                        });
                        Err(dispatch_err)
                    }
                }
            }
        }
    }

    async fn assert_visible_with_heal(
        &mut self,
        step_label: &str,
        target: &FlowTarget,
        default_display_id: Option<u32>,
    ) -> CoreResult<()> {
        match assert_target_visibility(self.client, target, self.opts, default_display_id, true)
            .await
        {
            Ok(()) => {
                if self.cfg.heal {
                    self.last_heal_tier = Some(HealTier::Tier1Exact);
                }
                Ok(())
            }
            Err(e) if !self.cfg.heal || !is_healable_error(&e) => Err(e),
            Err(orig_err) => {
                let step_index = self.steps.len() + 1;
                let step_key = step_locator_key(step_index, "assertVisible", target);
                let obs_opts = ObserveOptions {
                    serial: self.opts.serial.clone(),
                    display_id: target.display_id.or(default_display_id),
                    ..Default::default()
                };
                let (obs, _) = self.client.observe(&obs_opts).await?;
                let elements: Vec<UiElement> = obs
                    .get("elements")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();
                let dims = (
                    obs.get("width").and_then(Value::as_u64).unwrap_or(1080) as u32,
                    obs.get("height").and_then(Value::as_u64).unwrap_or(2400) as u32,
                );
                let cached = self.locator_cache.get(&step_key).cloned();
                if let Some((matched, tier, confidence, reason)) =
                    resolve_healed_element(&elements, dims, target, cached.as_ref(), false)
                {
                    self.locator_cache
                        .upsert(SemanticLocator::from_ui_element(step_key, &matched, dims));
                    self.last_heal_tier = Some(tier);
                    self.divergences.push(StepDivergence {
                        step_index,
                        step_name: step_label.to_string(),
                        original_target: target.describe(),
                        resolved_tier: Some(tier),
                        healed: true,
                        matched_element_ref: Some(matched.element_ref.clone()),
                        matched_label: (!matched.label.is_empty()).then(|| matched.label.clone()),
                        matched_resource_id: matched.resource_id.clone(),
                        confidence,
                        reason,
                    });
                    Ok(())
                } else {
                    self.divergences.push(StepDivergence {
                        step_index,
                        step_name: step_label.to_string(),
                        original_target: target.describe(),
                        resolved_tier: None,
                        healed: false,
                        matched_element_ref: None,
                        matched_label: None,
                        matched_resource_id: None,
                        confidence: 0.0,
                        reason: format!(
                            "Tier 1 assertVisible failed ({}) and local healing found no match.",
                            orig_err.code()
                        ),
                    });
                    Err(orig_err)
                }
            }
        }
    }

    fn fail_step(
        &mut self,
        scope: &ExecScope<'_>,
        name: String,
        started: Instant,
        e: CoreError,
    ) -> CoreError {
        let res: CoreResult<()> = Err(e);
        self.push_step(scope, name, started, &res);
        match res {
            Err(err) => err,
            Ok(()) => unreachable!(),
        }
    }

    async fn eval_js(&mut self, code: String, env: &BTreeMap<String, String>) -> CoreResult<Value> {
        let output = self.output.clone();
        let env = env.clone();
        let limits = self.limits();
        let (val, out) = tokio::task::spawn_blocking(move || {
            eval_flow_js_blocking(&code, &output, &env, limits)
        })
        .await
        .map_err(|e| CoreError::coded("FLOW_SCRIPT_ERROR", format!("script task failed: {e}")))??;
        self.output = out;
        Ok(val)
    }

    async fn resolve_template(
        &mut self,
        span: &TemplateSpan,
        env: &BTreeMap<String, String>,
    ) -> CoreResult<TemplateValue> {
        if let Some(v) = resolve_env_template(&span.inner, env) {
            return Ok(TemplateValue::Resolved(Value::String(v)));
        }
        if let Some(found) = lookup_output_path(&self.output, &span.inner) {
            return Ok(TemplateValue::Resolved(found.unwrap_or(Value::Null)));
        }
        let inner = span.inner.trim();
        // Plain unknown identifiers stay verbatim (never resolved from the host environment).
        if !span.dollar || inner.is_empty() || is_js_identifier(inner) {
            return Ok(TemplateValue::Verbatim);
        }
        Ok(TemplateValue::Resolved(
            self.eval_js(inner.to_string(), env).await?,
        ))
    }

    async fn interpolate_str(
        &mut self,
        s: &str,
        env: &BTreeMap<String, String>,
    ) -> CoreResult<String> {
        let spans = scan_templates(s);
        if spans.is_empty() {
            return Ok(s.to_string());
        }
        let mut out = String::with_capacity(s.len());
        let mut last = 0usize;
        for span in spans {
            out.push_str(&s[last..span.start]);
            match self.resolve_template(&span, env).await? {
                TemplateValue::Resolved(v) => out.push_str(&render_template_value(&v)),
                TemplateValue::Verbatim => out.push_str(&s[span.start..span.end]),
            }
            last = span.end;
        }
        out.push_str(&s[last..]);
        Ok(out)
    }

    fn interpolate_value<'s>(
        &'s mut self,
        v: &'s mut Value,
        env: &'s BTreeMap<String, String>,
    ) -> FlowFuture<'s> {
        Box::pin(async move {
            match v {
                Value::String(s) if s.contains("${") || s.contains("{{") => {
                    *s = self.interpolate_str(s, env).await?;
                }
                Value::Array(arr) => {
                    for item in arr.iter_mut() {
                        self.interpolate_value(item, env).await?;
                    }
                }
                Value::Object(map) => {
                    for (_, item) in map.iter_mut() {
                        self.interpolate_value(item, env).await?;
                    }
                }
                _ => {}
            }
            Ok(())
        })
    }

    /// Runtime-interpolate any remaining `${...}` / `{{...}}` in a leaf command.
    async fn interpolate_command(
        &mut self,
        cmd: &FlowCommand,
        env: &BTreeMap<String, String>,
    ) -> CoreResult<Option<FlowCommand>> {
        let mut v = serde_json::to_value(cmd)
            .map_err(|e| CoreError::coded("FLOW_PARSE_ERROR", e.to_string()))?;
        if !value_has_templates(&v) {
            return Ok(None);
        }
        self.interpolate_value(&mut v, env).await?;
        serde_json::from_value(v).map(Some).map_err(|e| {
            CoreError::coded(
                "FLOW_PARSE_ERROR",
                format!("Interpolated command invalid: {e}"),
            )
        })
    }

    async fn target_visible(
        &mut self,
        target: &FlowTarget,
        scope: &ExecScope<'_>,
    ) -> CoreResult<bool> {
        let mut t = target.clone();
        let mut tv = serde_json::to_value(&t).unwrap_or(Value::Null);
        if value_has_templates(&tv) {
            self.interpolate_value(&mut tv, &scope.env).await?;
            t = serde_json::from_value(tv)
                .map_err(|e| CoreError::coded("FLOW_PARSE_ERROR", e.to_string()))?;
        }
        match assert_target_visibility(self.client, &t, self.opts, scope.default_display_id, true)
            .await
        {
            Ok(()) => Ok(true),
            Err(e) if e.code() == "ASSERT_VISIBLE_FAILED" => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Evaluate a `when` / `while` condition (all clauses must hold).
    async fn eval_condition(
        &mut self,
        cond: &FlowCondition,
        scope: &ExecScope<'_>,
    ) -> CoreResult<bool> {
        if let Some(ref p) = cond.platform {
            if !p.trim().eq_ignore_ascii_case("android") {
                return Ok(false);
            }
        }
        if let Some(ref expr) = cond.true_expr {
            let t = expr.trim();
            let spans = scan_templates(t);
            let truthy = if spans.len() == 1 && spans[0].start == 0 && spans[0].end == t.len() {
                match self.resolve_template(&spans[0], &scope.env).await? {
                    TemplateValue::Resolved(v) => js_truthy(&v),
                    TemplateValue::Verbatim => false,
                }
            } else {
                literal_truthy(&self.interpolate_str(t, &scope.env).await?)
            };
            if !truthy {
                return Ok(false);
            }
        }
        if let Some(ref target) = cond.visible {
            if !self.target_visible(target, scope).await? {
                return Ok(false);
            }
        }
        if let Some(ref target) = cond.not_visible {
            if self.target_visible(target, scope).await? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn run_commands<'s>(
        &'s mut self,
        commands: &'s [FlowCommand],
        scope: &'s ExecScope<'s>,
    ) -> FlowFuture<'s> {
        Box::pin(async move {
            for cmd in commands {
                self.run_command(cmd, scope).await?;
            }
            Ok(())
        })
    }

    fn run_command<'s>(
        &'s mut self,
        cmd: &'s FlowCommand,
        scope: &'s ExecScope<'s>,
    ) -> FlowFuture<'s> {
        Box::pin(async move {
            let started = Instant::now();
            match cmd {
                FlowCommand::Repeat {
                    times,
                    while_cond,
                    commands,
                } => {
                    let label = match while_cond {
                        Some(c) => format!("repeat(while {})", c.describe()),
                        None => format!("repeat({times})"),
                    };
                    if *times > MAX_FLOW_REPEAT_TIMES {
                        let e = CoreError::coded(
                            "INVALID_PARAMS",
                            format!(
                                "`repeat.times` ({times}) exceeds MAX_FLOW_REPEAT_TIMES ({MAX_FLOW_REPEAT_TIMES})."
                            ),
                        );
                        return Err(self.fail_step(scope, label, started, e));
                    }
                    let Some(cond) = while_cond else {
                        for _ in 0..*times {
                            self.run_commands(commands, scope).await?;
                        }
                        return Ok(());
                    };
                    let (cap, explicit_cap) = if *times > 0 {
                        (*times, true)
                    } else {
                        (self.cfg.max_while_iterations, false)
                    };
                    let mut iter = 0u32;
                    loop {
                        let holds = match self.eval_condition(cond, scope).await {
                            Ok(b) => b,
                            Err(e) => return Err(self.fail_step(scope, label, started, e)),
                        };
                        if !holds {
                            return Ok(());
                        }
                        if iter >= cap {
                            if explicit_cap {
                                return Ok(());
                            }
                            let e = CoreError::coded(
                                "FLOW_LOOP_LIMIT",
                                format!(
                                    "`repeat.while` still true after {cap} iterations (safety cap)."
                                ),
                            );
                            return Err(self.fail_step(scope, label, started, e));
                        }
                        self.run_commands(commands, scope).await?;
                        iter += 1;
                    }
                }
                FlowCommand::Retry {
                    max_retries,
                    commands,
                } => {
                    let max = (*max_retries).min(MAX_FLOW_RETRIES);
                    let mut attempt = 0u32;
                    loop {
                        let mark = self.steps.len();
                        let child = ExecScope {
                            attempt,
                            ..scope.clone()
                        };
                        match self.run_commands(commands, &child).await {
                            Ok(()) => return Ok(()),
                            Err(e) if attempt < max && is_retryable_error(&e) => {
                                for s in &mut self.steps[mark..] {
                                    if !s.ok {
                                        s.superseded = true;
                                    }
                                }
                                attempt += 1;
                                if self.cfg.retry_backoff_ms > 0 {
                                    tokio::time::sleep(Duration::from_millis(
                                        self.cfg.retry_backoff_ms,
                                    ))
                                    .await;
                                }
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }
                FlowCommand::RunFlow {
                    file,
                    label,
                    env,
                    when,
                    commands,
                } => {
                    let name = format!(
                        "runFlow({})",
                        label.as_deref().or(file.as_deref()).unwrap_or("inline")
                    );
                    if scope.depth + 1 > MAX_FLOW_RUN_DEPTH {
                        let e = CoreError::coded(
                            "FLOW_RECURSION_LIMIT",
                            format!(
                                "`runFlow` nesting exceeds MAX_FLOW_RUN_DEPTH ({MAX_FLOW_RUN_DEPTH})."
                            ),
                        );
                        return Err(self.fail_step(scope, name, started, e));
                    }
                    let mut child = ExecScope {
                        depth: scope.depth + 1,
                        ..scope.clone()
                    };
                    for (k, v) in env {
                        child.env.insert(k.clone(), v.clone());
                    }
                    if let Some(cond) = when {
                        match self.eval_condition(cond, &child).await {
                            Ok(true) => {}
                            Ok(false) => {
                                let ok: CoreResult<()> = Ok(());
                                self.push_step(
                                    scope,
                                    format!("{name} skipped: when {}", cond.describe()),
                                    started,
                                    &ok,
                                );
                                if let Some(last) = self.steps.last_mut() {
                                    last.skipped = true;
                                }
                                return Ok(());
                            }
                            Err(e) => {
                                return Err(self.fail_step(
                                    scope,
                                    format!("{name} when {}", cond.describe()),
                                    started,
                                    e,
                                ));
                            }
                        }
                    }
                    self.run_commands(commands, &child).await
                }
                leaf => {
                    self.leaf_count += 1;
                    if self.leaf_count > self.cfg.max_total_steps {
                        let e = CoreError::coded(
                            "FLOW_STEP_BUDGET",
                            format!(
                                "Flow exceeded the {}-step execution budget.",
                                self.cfg.max_total_steps
                            ),
                        );
                        return Err(self.fail_step(scope, "budget".into(), started, e));
                    }
                    let (name, res) = if let FlowCommand::EvalScript { script } = leaf {
                        let code = unwrap_script_template(script).to_string();
                        (
                            "evalScript".to_string(),
                            self.eval_js(code, &scope.env).await.map(|_| ()),
                        )
                    } else {
                        match self.interpolate_command(leaf, &scope.env).await {
                            Ok(Some(resolved)) => self.exec_leaf(&resolved, scope).await,
                            Ok(None) => self.exec_leaf(leaf, scope).await,
                            Err(e) => (leaf_label(leaf), Err(e)),
                        }
                    };
                    self.push_step(scope, name, started, &res);
                    res
                }
            }
        })
    }

    async fn exec_leaf(
        &mut self,
        cmd: &FlowCommand,
        scope: &ExecScope<'_>,
    ) -> (String, CoreResult<()>) {
        let client = self.client;
        let opts = self.opts;
        let default_app_id = scope.default_app_id;
        let default_display_id = scope.default_display_id;
        match cmd {
            FlowCommand::Repeat { .. }
            | FlowCommand::Retry { .. }
            | FlowCommand::RunFlow { .. }
            | FlowCommand::EvalScript { .. } => (
                leaf_label(cmd),
                Err(CoreError::coded(
                    "FLOW_PARSE_ERROR",
                    "container command dispatched as leaf",
                )),
            ),
            FlowCommand::LaunchApp {
                app_id,
                clear_state,
                stop_app,
            } => {
                let pkg = app_id.as_deref().or(default_app_id).map(str::to_string);
                let mut act = named_action("launch");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.package = pkg.clone();
                act.kill_existing = *stop_app || *clear_state;
                act.clear_task = *clear_state;
                (
                    format!("launchApp({})", pkg.as_deref().unwrap_or("")),
                    client.act(&act).await.map(|_| ()),
                )
            }
            FlowCommand::StopApp { app_id } => {
                let pkg = app_id.as_deref().or(default_app_id).map(str::to_string);
                let mut act = named_action("terminate_app");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.package = pkg.clone();
                (
                    format!("stopApp({})", pkg.as_deref().unwrap_or("")),
                    client.act(&act).await.map(|_| ()),
                )
            }
            FlowCommand::TapOn(target) => {
                let label = format!("tapOn({})", target.describe());
                let r = self
                    .exec_target_action_with_heal("tap", &label, target, None, default_display_id)
                    .await;
                let final_r = apply_optional(r, target.optional);
                (label, final_r)
            }
            FlowCommand::DoubleTapOn(target) => {
                let label = format!("doubleTapOn({})", target.describe());
                let r = self
                    .exec_target_action_with_heal(
                        "double_tap",
                        &label,
                        target,
                        None,
                        default_display_id,
                    )
                    .await;
                let final_r = apply_optional(r, target.optional);
                (label, final_r)
            }
            FlowCommand::LongPressOn {
                target,
                duration_ms,
            } => {
                let label = format!("longPressOn({})", target.describe());
                let hold = duration_ms.map(|ms| ms as f64 / 1000.0);
                let r = self
                    .exec_target_action_with_heal(
                        "long_press",
                        &label,
                        target,
                        hold,
                        default_display_id,
                    )
                    .await;
                let final_r = apply_optional(r, target.optional);
                (label, final_r)
            }
            FlowCommand::InputText { text } => {
                let mut act = named_action("type_text");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.text = Some(text.clone());
                ("inputText".to_string(), client.act(&act).await.map(|_| ()))
            }
            FlowCommand::Scroll { direction } => {
                let mut act = named_action("scroll");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.direction = direction.clone().or_else(|| Some("down".into()));
                ("scroll".to_string(), client.act(&act).await.map(|_| ()))
            }
            FlowCommand::Swipe {
                direction,
                start,
                end,
                duration_ms,
            } => {
                let mut act = named_action("swipe");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.duration = duration_ms.map(|ms| ms as f64 / 1000.0);
                let r = match (start.as_deref(), end.as_deref()) {
                    (Some(s_pt), Some(e_pt)) => {
                        let dims = if s_pt.contains('%') || e_pt.contains('%') {
                            let obs_opts = ObserveOptions {
                                serial: opts.serial.clone(),
                                display_id: act.display_id,
                                elements_mode: Some("none".into()),
                                ..Default::default()
                            };
                            match client.observe(&obs_opts).await {
                                Ok((obs, _)) => {
                                    let w = obs.get("width").and_then(Value::as_u64).unwrap_or(1080)
                                        as u32;
                                    let h =
                                        obs.get("height").and_then(Value::as_u64).unwrap_or(2400)
                                            as u32;
                                    Ok((w, h))
                                }
                                Err(e) => Err(e),
                            }
                        } else {
                            Ok((1, 1))
                        };
                        match dims.and_then(|(w, h)| {
                            let (x1, y1) = resolve_point_coords(s_pt, w, h)?;
                            let (x2, y2) = resolve_point_coords(e_pt, w, h)?;
                            Ok((x1, y1, x2, y2))
                        }) {
                            Ok((x1, y1, x2, y2)) => {
                                act.x = Some(x1);
                                act.y = Some(y1);
                                act.x2 = Some(x2);
                                act.y2 = Some(y2);
                                client.act(&act).await.map(|_| ())
                            }
                            Err(e) => Err(e),
                        }
                    }
                    (Some(_), None) | (None, Some(_)) => Err(CoreError::coded(
                        "FLOW_PARSE_ERROR",
                        "Swipe requires both `start` and `end` when coordinates are specified.",
                    )),
                    (None, None) => {
                        act.direction = direction.clone().or_else(|| Some("up".into()));
                        client.act(&act).await.map(|_| ())
                    }
                };
                ("swipe".to_string(), r)
            }
            FlowCommand::Back => {
                let mut act = named_action("back");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                ("back".to_string(), client.act(&act).await.map(|_| ()))
            }
            FlowCommand::Home => {
                let mut act = named_action("home");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                ("home".to_string(), client.act(&act).await.map(|_| ()))
            }
            FlowCommand::PressKey { key } => {
                let mut act = named_action("press_key");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.key = Some(key.clone());
                (
                    format!("pressKey({key})"),
                    client.act(&act).await.map(|_| ()),
                )
            }
            FlowCommand::AssertVisible(target) => {
                let label = format!("assertVisible({})", target.describe());
                let r = self
                    .assert_visible_with_heal(&label, target, default_display_id)
                    .await;
                (label, apply_optional(r, target.optional))
            }
            FlowCommand::AssertNotVisible(target) => {
                let r =
                    assert_target_visibility(client, target, opts, default_display_id, false).await;
                (
                    format!("assertNotVisible({})", target.describe()),
                    apply_optional(r, target.optional),
                )
            }
            FlowCommand::WaitUntilVisible { target, timeout_ms } => {
                let r = if target.point.is_some() {
                    let mut target_with_timeout = target.clone();
                    target_with_timeout.timeout_ms =
                        Some(timeout_ms.or(target.timeout_ms).unwrap_or(15_000));
                    match assert_target_visibility(
                        client,
                        &target_with_timeout,
                        opts,
                        default_display_id,
                        true,
                    )
                    .await
                    {
                        Ok(()) => Ok(()),
                        Err(e) if e.code() == "ASSERT_VISIBLE_FAILED" => {
                            Err(CoreError::coded("WAIT_TIMEOUT", e.to_string()))
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let w_opts = crate::service::WaitOptions {
                        serial: opts.serial.clone(),
                        selector: target.to_selector_value(),
                        text: if target.to_selector_value().is_none() {
                            target.text.clone()
                        } else {
                            None
                        },
                        display_id: target.display_id.or(default_display_id),
                        timeout: timeout_ms.map(|ms| (ms as f64 / 1000.0).max(0.1)),
                        interval: Some(0.1),
                        ..Default::default()
                    };
                    client.wait(&w_opts).await.map(|_| ())
                };
                (
                    format!("waitUntilVisible({})", target.describe()),
                    apply_optional(r, target.optional),
                )
            }
            FlowCommand::WaitForAnimationToEnd { timeout_ms } => {
                let obs_opts = ObserveOptions {
                    serial: opts.serial.clone(),
                    display_id: default_display_id,
                    wait_stable: true,
                    stable_timeout: timeout_ms.map(|ms| ms as f64 / 1000.0),
                    ..Default::default()
                };
                (
                    "waitForAnimationToEnd".to_string(),
                    client.observe(&obs_opts).await.map(|_| ()),
                )
            }
            FlowCommand::Sleep { ms } => {
                tokio::time::sleep(std::time::Duration::from_millis((*ms).min(30_000))).await;
                (format!("sleep({ms}ms)"), Ok(()))
            }
            FlowCommand::ClearState { app_id } => {
                let pkg = app_id.as_deref().or(default_app_id).map(str::to_string);
                let mut act = named_action("terminate_app");
                act.serial = opts.serial.clone();
                act.session_key = opts.session_key.clone();
                act.control_epoch = opts.control_epoch;
                act.confirm_risky = opts.confirm_risky;
                act.display_id = default_display_id;
                act.package = pkg.clone();
                act.clear_task = true;
                act.kill_existing = true;
                (
                    format!("clearState({})", pkg.as_deref().unwrap_or("")),
                    client.act(&act).await.map(|_| ()),
                )
            }
            FlowCommand::ScrollUntilVisible {
                target,
                direction,
                timeout_ms,
                max_scrolls,
            } => {
                let cap = max_scrolls.unwrap_or(10).clamp(1, 50);
                let deadline = Instant::now()
                    + Duration::from_millis(timeout_ms.unwrap_or(15_000).min(300_000));
                let dir = direction
                    .as_deref()
                    .map(|d| d.trim().to_ascii_lowercase())
                    .filter(|d| !d.is_empty())
                    .unwrap_or_else(|| "down".to_string());
                let mut final_res: CoreResult<()> = Ok(());
                let mut found = false;
                for scroll_idx in 0..=cap {
                    match assert_target_visibility(
                        client,
                        &FlowTarget {
                            timeout_ms: Some(0),
                            ..target.clone()
                        },
                        opts,
                        default_display_id,
                        true,
                    )
                    .await
                    {
                        Ok(()) => {
                            found = true;
                            break;
                        }
                        Err(e) if e.code() == "ASSERT_VISIBLE_FAILED" => {}
                        Err(e) => {
                            final_res = Err(e);
                            break;
                        }
                    }
                    if scroll_idx >= cap || Instant::now() >= deadline {
                        final_res = Err(CoreError::coded(
                            "SCROLL_TARGET_NOT_FOUND",
                            format!(
                                "Target ({}) still not visible after {} scroll(s).",
                                target.describe(),
                                scroll_idx
                            ),
                        ));
                        break;
                    }
                    let mut act = named_action("scroll");
                    act.serial = opts.serial.clone();
                    act.session_key = opts.session_key.clone();
                    act.control_epoch = opts.control_epoch;
                    act.confirm_risky = opts.confirm_risky;
                    act.display_id = target.display_id.or(default_display_id);
                    act.direction = Some(dir.clone());
                    if let Err(e) = client.act(&act).await {
                        final_res = Err(e);
                        break;
                    }
                    // Brief post-scroll settle so animations/fling inertia settle before next observe.
                    let settle = Duration::from_millis(120)
                        .min(deadline.saturating_duration_since(Instant::now()));
                    if !settle.is_zero() {
                        tokio::time::sleep(settle).await;
                    }
                }
                let res = if found {
                    Ok(())
                } else {
                    apply_optional(final_res, target.optional)
                };
                (format!("scrollUntilVisible({})", target.describe()), res)
            }
            FlowCommand::ExtendedWaitUntil {
                visible,
                not_visible,
                timeout_ms,
                optional,
            } => {
                const MAX_EXTENDED_WAIT_TIMEOUT_MS: u64 = 300_000;
                let clamped_ms = timeout_ms
                    .unwrap_or(5_000)
                    .min(MAX_EXTENDED_WAIT_TIMEOUT_MS);
                let deadline = Instant::now() + Duration::from_millis(clamped_ms);
                let mut backoff = Duration::from_millis(50);
                let vis_display = visible
                    .as_ref()
                    .and_then(|t| t.display_id)
                    .or(default_display_id);
                let not_vis_display = not_visible
                    .as_ref()
                    .and_then(|t| t.display_id)
                    .or(default_display_id);
                let same_display = vis_display == not_vis_display;
                let res: CoreResult<()>;
                loop {
                    let mut satisfied = true;
                    let mut shared_frame: Option<(Vec<UiElement>, (u32, u32))> = None;
                    if let Some(vt) = visible {
                        let obs_opts = ObserveOptions {
                            serial: opts.serial.clone(),
                            display_id: vis_display,
                            ..Default::default()
                        };
                        match client.observe(&obs_opts).await {
                            Ok((obs, _)) => {
                                let elements: Vec<UiElement> = obs
                                    .get("elements")
                                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                                    .unwrap_or_default();
                                let w =
                                    obs.get("width").and_then(Value::as_u64).unwrap_or(1080) as u32;
                                let h = obs.get("height").and_then(Value::as_u64).unwrap_or(2400)
                                    as u32;
                                match select_matching_element(&elements, vt, (w, h)) {
                                    Ok(Some(_)) => {
                                        if same_display {
                                            shared_frame = Some((elements, (w, h)));
                                        }
                                    }
                                    Ok(None) => satisfied = false,
                                    Err(e) => {
                                        res = Err(e);
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                res = Err(e);
                                break;
                            }
                        }
                    }
                    if satisfied {
                        if let Some(nt) = not_visible {
                            let eval_res = if let Some((ref elements, dims)) = shared_frame {
                                select_matching_element(elements, nt, dims).map(|m| m.is_none())
                            } else {
                                let obs_opts = ObserveOptions {
                                    serial: opts.serial.clone(),
                                    display_id: not_vis_display,
                                    ..Default::default()
                                };
                                match client.observe(&obs_opts).await {
                                    Ok((obs, _)) => {
                                        let elements: Vec<UiElement> = obs
                                            .get("elements")
                                            .and_then(|v| serde_json::from_value(v.clone()).ok())
                                            .unwrap_or_default();
                                        let w = obs
                                            .get("width")
                                            .and_then(Value::as_u64)
                                            .unwrap_or(1080)
                                            as u32;
                                        let h = obs
                                            .get("height")
                                            .and_then(Value::as_u64)
                                            .unwrap_or(2400)
                                            as u32;
                                        select_matching_element(&elements, nt, (w, h))
                                            .map(|m| m.is_none())
                                    }
                                    Err(e) => Err(e),
                                }
                            };
                            match eval_res {
                                Ok(true) => {}
                                Ok(false) => satisfied = false,
                                Err(e) => {
                                    res = Err(e);
                                    break;
                                }
                            }
                        }
                    }
                    if satisfied {
                        res = Ok(());
                        break;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        let desc = match (visible.as_ref(), not_visible.as_ref()) {
                            (Some(v), Some(n)) => {
                                format!("visible({}) && notVisible({})", v.describe(), n.describe())
                            }
                            (Some(v), None) => format!("visible({})", v.describe()),
                            (None, Some(n)) => format!("notVisible({})", n.describe()),
                            (None, None) => "empty".into(),
                        };
                        res = Err(CoreError::coded(
                            "WAIT_TIMEOUT",
                            format!("extendedWaitUntil({desc}) timed out."),
                        ));
                        break;
                    }
                    let sleep_dur = backoff.min(deadline.saturating_duration_since(now));
                    tokio::time::sleep(sleep_dur).await;
                    backoff = (backoff * 2).min(Duration::from_millis(250));
                }
                let desc = match (visible.as_ref(), not_visible.as_ref()) {
                    (Some(v), Some(n)) => {
                        format!("visible({}) && notVisible({})", v.describe(), n.describe())
                    }
                    (Some(v), None) => format!("visible({})", v.describe()),
                    (None, Some(n)) => format!("notVisible({})", n.describe()),
                    (None, None) => "empty".into(),
                };
                (
                    format!("extendedWaitUntil({desc})"),
                    apply_optional(res, *optional),
                )
            }
        }
    }
}

/// Short display label for a command (used when interpolation fails before execution).
fn leaf_label(cmd: &FlowCommand) -> String {
    serde_json::to_value(cmd)
        .ok()
        .and_then(|v| {
            v.get("command")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .unwrap_or_else(|| "command".into())
}

/// Execute a parsed `FlowSpec` against `AndroidClient` (returning a structured `FlowRunReport`).
pub async fn execute_flow(
    client: &AndroidClient,
    spec: &FlowSpec,
    opts: &FlowRunOptions,
) -> FlowRunReport {
    execute_flow_with_config(client, spec, opts, &FlowEngineConfig::default()).await
}

/// Execute a `FlowSpec` with explicit engine limits / initial `output`.
pub async fn execute_flow_with_config(
    client: &AndroidClient,
    spec: &FlowSpec,
    opts: &FlowRunOptions,
    cfg: &FlowEngineConfig,
) -> FlowRunReport {
    let started = Instant::now();
    let mut engine = FlowEngine::new(client, opts, cfg);
    let scope = ExecScope {
        default_app_id: spec.app_id.as_deref(),
        default_display_id: spec.display_id,
        env: spec.env.clone(),
        depth: 0,
        attempt: 0,
    };
    let run_res = engine.run_commands(&spec.commands, &scope).await;
    let mut steps = engine.steps;
    if let Err(ref e) = run_res {
        if !steps.iter().any(|s| !s.ok && !s.superseded) {
            steps.push(FlowStepOutcome {
                index: steps.len() + 1,
                name: "flow".into(),
                ok: false,
                error: Some(format!("{}: {e}", e.code())),
                ..Default::default()
            });
        }
    }
    let total_steps = steps.len();
    let skipped_steps = steps.iter().filter(|s| s.skipped).count();
    let superseded_steps = steps.iter().filter(|s| s.superseded).count();
    let passed_steps = steps.iter().filter(|s| s.ok && !s.skipped).count();
    let failed_steps = steps.iter().filter(|s| !s.ok && !s.superseded).count();
    let healed_steps = engine.divergences.iter().filter(|d| d.healed).count();
    let mut persisted_cache_path = None;
    if cfg.heal
        && let Some(ref cache_path) = cfg.locator_cache_path
        && !engine.locator_cache.entries.is_empty()
    {
        if engine.locator_cache.flow_name.is_none() {
            engine.locator_cache.flow_name = spec.name.clone();
        }
        if engine.locator_cache.save_yaml(cache_path).is_ok() {
            persisted_cache_path = Some(cache_path.display().to_string());
        }
    }
    FlowRunReport {
        ok: run_res.is_ok() && failed_steps == 0,
        name: spec.name.clone(),
        app_id: spec.app_id.clone(),
        total_steps,
        passed_steps,
        failed_steps,
        skipped_steps,
        superseded_steps,
        healed_steps,
        duration_ms: started.elapsed().as_millis() as u64,
        steps,
        divergences: engine.divergences,
        locator_cache_path: persisted_cache_path,
        output: engine.output,
    }
}

// ---------------------------------------------------------------------------
// Macro Record / Replay + Drift Detection
// ---------------------------------------------------------------------------

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MacroStep {
    pub index: usize,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_resource_id: Option<String>,
    #[serde(default)]
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MacroRecording {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    pub created_at_ms: u64,
    pub steps: Vec<MacroStep>,
}

/// Structured selector-drift diagnostic returned when macro replay diverges from live UI,
/// enabling seamless LLM handoff/recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroDivergence {
    pub step_index: usize,
    pub expected: String,
    pub actual: String,
    pub hint: String,
}

#[derive(Debug, Clone)]
pub struct MacroRecorder {
    recording: MacroRecording,
}

impl MacroRecorder {
    pub fn new(name: impl Into<String>, app_id: Option<String>) -> Self {
        Self {
            recording: MacroRecording {
                name: name.into(),
                app_id,
                created_at_ms: now_epoch_ms(),
                steps: Vec::new(),
            },
        }
    }

    pub fn record_step(&mut self, mut step: MacroStep) -> usize {
        let idx = self.recording.steps.len();
        step.index = idx;
        if step.timestamp_ms == 0 {
            step.timestamp_ms = now_epoch_ms();
        }
        self.recording.steps.push(step);
        idx
    }

    pub fn record_element_tap(&mut self, el: &UiElement, package: Option<&str>) -> usize {
        let mut sel = Map::new();
        if let Some(ref rid) = el.resource_id {
            sel.insert("resource_id".into(), Value::String(rid.clone()));
        }
        if !el.label.trim().is_empty() {
            sel.insert("text".into(), Value::String(el.label.clone()));
        }
        self.record_step(MacroStep {
            index: 0,
            action: "tap".into(),
            selector: if sel.is_empty() {
                None
            } else {
                Some(Value::Object(sel))
            },
            text: None,
            x: Some(f64::from(el.center.0)),
            y: Some(f64::from(el.center.1)),
            package: package
                .map(ToString::to_string)
                .or_else(|| el.package.clone()),
            expected_label: if el.label.is_empty() {
                None
            } else {
                Some(el.label.clone())
            },
            expected_resource_id: el.resource_id.clone(),
            timestamp_ms: now_epoch_ms(),
        })
    }

    pub fn steps(&self) -> &[MacroStep] {
        &self.recording.steps
    }

    pub fn finish(self) -> MacroRecording {
        self.recording
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroReplayReport {
    pub ok: bool,
    pub completed_steps: usize,
    pub total_steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence: Option<MacroDivergence>,
}

/// Pure, deterministic macro step alignment and selector-drift detector (`MacroReplayer`).
pub struct MacroReplayer;

impl MacroReplayer {
    /// Verify whether `step` cleanly aligns with `visible_elements` and `fg_package`.
    ///
    /// Returns `Ok(Some(matched_element))` when selector matches without drift,
    /// `Ok(None)` for non-selector actions (`back`, `home`, `sleep`, etc.), or
    /// `Err(MacroDivergence)` with structured LLM-handoff diagnostics when UI drifted.
    pub fn check_step_alignment(
        step: &MacroStep,
        visible_elements: &[UiElement],
        fg_package: Option<&str>,
    ) -> Result<Option<UiElement>, MacroDivergence> {
        if let (Some(exp_pkg), Some(act_pkg)) = (step.package.as_deref(), fg_package) {
            let exp_l = exp_pkg.trim().to_ascii_lowercase();
            let act_l = act_pkg.trim().to_ascii_lowercase();
            if !exp_l.is_empty()
                && !act_l.is_empty()
                && act_l != exp_l
                && !act_l.starts_with(&format!("{exp_l}."))
            {
                return Err(MacroDivergence {
                    step_index: step.index,
                    expected: format!("foreground package '{exp_pkg}'"),
                    actual: format!("foreground package '{act_pkg}'"),
                    hint: format!(
                        "Foreground app drifted from '{exp_pkg}' to '{act_pkg}'; re-launch '{exp_pkg}' or hand off to LLM."
                    ),
                });
            }
        }

        let Some(ref sel_val) = step.selector else {
            return Ok(None);
        };

        let query = SelectorQuery::parse_value(sel_val).map_err(|e| MacroDivergence {
            step_index: step.index,
            expected: format!("valid selector ({sel_val})"),
            actual: format!("invalid selector: {e}"),
            hint: "Fix malformed recorded selector or re-record macro.".into(),
        })?;

        let ax_nodes: Vec<AxNode> = visible_elements
            .iter()
            .enumerate()
            .map(|(idx, el)| AxNode {
                element_ref: Some(idx.to_string()),
                role: el.role.clone(),
                label: el.label.clone(),
                text: el.label.clone(),
                resource_id: el.resource_id.clone().unwrap_or_default(),
                package: el.package.clone().unwrap_or_default(),
                bounds: AxBounds::new(el.bounds.x, el.bounds.y, el.bounds.width, el.bounds.height),
                clickable: el.clickable,
                enabled: el.enabled,
                focused: el.focused,
                selected: el.selected,
                checked: el.checked,
                ..Default::default()
            })
            .collect();

        let matches: Vec<&UiElement> = query
            .find_matches(&ax_nodes)
            .into_iter()
            .filter_map(|node| {
                node.element_ref
                    .as_deref()
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|idx| visible_elements.get(idx))
            })
            .collect();

        if matches.is_empty() {
            let expected_desc = step
                .expected_resource_id
                .as_deref()
                .or(step.expected_label.as_deref())
                .map(ToString::to_string)
                .unwrap_or_else(|| sel_val.to_string());

            // Suggest closest fuzzy candidate for LLM handoff
            let best = step.expected_label.as_deref().and_then(|exp_lbl| {
                visible_elements
                    .iter()
                    .filter(|e| !e.label.trim().is_empty())
                    .map(|e| (e, fuzzy_text_similarity(exp_lbl, &e.label)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .filter(|(_, sim)| *sim >= 0.35)
            });

            let (actual, hint) = if let Some((cand, sim)) = best {
                (
                    format!(
                        "0 selector matches; closest element is {:?} (id={:?}, similarity={:.2})",
                        cand.label, cand.resource_id, sim
                    ),
                    format!(
                        "Selector drifted for step {}; inspect candidate {} ({:?}) or hand off to LLM.",
                        step.index, cand.element_ref, cand.label
                    ),
                )
            } else {
                let sample_labels: Vec<&str> = visible_elements
                    .iter()
                    .map(|e| e.label.as_str())
                    .filter(|l| !l.trim().is_empty())
                    .take(5)
                    .collect();
                (
                    format!("0 matches; visible labels={sample_labels:?}"),
                    format!(
                        "Target `{expected_desc}` missing at step {}; hand off to LLM to re-observe and recover.",
                        step.index
                    ),
                )
            };

            return Err(MacroDivergence {
                step_index: step.index,
                expected: expected_desc,
                actual,
                hint,
            });
        }

        let chosen = matches[0].clone();
        if let Some(ref exp_rid) = step.expected_resource_id {
            if chosen.resource_id.as_deref() != Some(exp_rid.as_str()) {
                return Err(MacroDivergence {
                    step_index: step.index,
                    expected: format!("resource_id '{exp_rid}'"),
                    actual: format!("resource_id '{:?}'", chosen.resource_id),
                    hint: "Resource ID drifted between app versions; re-verify element before clicking.".into(),
                });
            }
        }
        if let Some(ref exp_lbl) = step.expected_label {
            let sim = fuzzy_text_similarity(exp_lbl, &chosen.label);
            if sim < 0.50 {
                return Err(MacroDivergence {
                    step_index: step.index,
                    expected: format!("label '{exp_lbl}'"),
                    actual: format!("label '{}' (similarity={sim:.2})", chosen.label),
                    hint: format!(
                        "Label on matched element {} changed significantly; hand off to LLM to confirm intent.",
                        chosen.element_ref
                    ),
                });
            }
        }

        Ok(Some(chosen))
    }

    /// Replay a [`MacroRecording`] step-by-step against `client`, stopping cleanly with a
    /// structured [`MacroDivergence`] if any selector or package drifts.
    pub async fn replay(
        client: &AndroidClient,
        recording: &MacroRecording,
        serial: Option<&str>,
        session_key: Option<&str>,
        control_epoch: Option<u64>,
    ) -> CoreResult<MacroReplayReport> {
        let total = recording.steps.len();
        let mut completed = 0usize;

        for step in &recording.steps {
            let (obs, _) = client
                .observe(&ObserveOptions {
                    serial: serial.map(ToString::to_string),
                    ..Default::default()
                })
                .await?;
            let elements: Vec<UiElement> = obs
                .get("elements")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let fg_pkg = obs.get("foreground_package").and_then(Value::as_str);

            match Self::check_step_alignment(step, &elements, fg_pkg) {
                Ok(matched_el) => {
                    let mut act = named_action(&step.action);
                    act.serial = serial.map(ToString::to_string);
                    act.session_key = session_key.map(ToString::to_string);
                    act.control_epoch = control_epoch;
                    act.text = step.text.clone();
                    if let Some(el) = matched_el {
                        act.element_ref = Some(el.element_ref);
                    } else {
                        act.selector = step.selector.clone();
                        act.x = step.x;
                        act.y = step.y;
                    }
                    client.act(&act).await?;
                    completed += 1;
                }
                Err(div) => {
                    return Ok(MacroReplayReport {
                        ok: false,
                        completed_steps: completed,
                        total_steps: total,
                        divergence: Some(div),
                    });
                }
            }
        }

        Ok(MacroReplayReport {
            ok: true,
            completed_steps: completed,
            total_steps: total,
            divergence: None,
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency JUnit XML renderer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JunitFailure {
    pub message: String,
    #[serde(default)]
    pub failure_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JunitTestCase {
    pub name: String,
    pub classname: String,
    pub time_secs: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<JunitFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_out: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JunitSuite {
    pub name: String,
    pub tests: usize,
    pub failures: usize,
    pub errors: usize,
    pub skipped: usize,
    pub time_secs: f64,
    pub cases: Vec<JunitTestCase>,
}

impl JunitSuite {
    pub fn from_cases(name: impl Into<String>, cases: Vec<JunitTestCase>) -> Self {
        let tests = cases.len();
        let failures = cases.iter().filter(|c| c.failure.is_some()).count();
        let skipped = cases.iter().filter(|c| c.skipped.is_some()).count();
        let time_secs: f64 = cases.iter().map(|c| c.time_secs.max(0.0)).sum();
        Self {
            name: name.into(),
            tests,
            failures,
            errors: 0,
            skipped,
            time_secs,
            cases,
        }
    }
}

/// Escape text/attribute values strictly for XML 1.0 (`&`, `<`, `>`, `"`, `'`, stripping invalid
/// ASCII control characters).
pub fn escape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r') => {}
            c => out.push(c),
        }
    }
    out
}

/// Render a [`JunitSuite`] to a self-contained JUnit XML report string.
pub fn render_junit_xml(suite: &JunitSuite) -> String {
    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        xml,
        "<testsuites tests=\"{}\" failures=\"{}\" errors=\"{}\" skipped=\"{}\" time=\"{:.3}\">",
        suite.tests, suite.failures, suite.errors, suite.skipped, suite.time_secs
    );
    let _ = writeln!(
        xml,
        "  <testsuite name=\"{}\" tests=\"{}\" failures=\"{}\" errors=\"{}\" skipped=\"{}\" time=\"{:.3}\">",
        escape_xml(&suite.name),
        suite.tests,
        suite.failures,
        suite.errors,
        suite.skipped,
        suite.time_secs
    );
    for case in &suite.cases {
        let _ = writeln!(
            xml,
            "    <testcase name=\"{}\" classname=\"{}\" time=\"{:.3}\">",
            escape_xml(&case.name),
            escape_xml(&case.classname),
            case.time_secs.max(0.0)
        );
        if let Some(ref fail) = case.failure {
            let ftype = if fail.failure_type.is_empty() {
                "AssertionError"
            } else {
                fail.failure_type.as_str()
            };
            if let Some(ref details) = fail.details {
                let _ = writeln!(
                    xml,
                    "      <failure message=\"{}\" type=\"{}\">{}</failure>",
                    escape_xml(&fail.message),
                    escape_xml(ftype),
                    escape_xml(details)
                );
            } else {
                let _ = writeln!(
                    xml,
                    "      <failure message=\"{}\" type=\"{}\" />",
                    escape_xml(&fail.message),
                    escape_xml(ftype)
                );
            }
        }
        if let Some(ref msg) = case.skipped {
            let _ = writeln!(xml, "      <skipped message=\"{}\" />", escape_xml(msg));
        }
        if let Some(ref stdout) = case.system_out {
            let _ = writeln!(xml, "      <system-out>{}</system-out>", escape_xml(stdout));
        }
        xml.push_str("    </testcase>\n");
    }
    xml.push_str("  </testsuite>\n");
    xml.push_str("</testsuites>\n");
    xml
}

/// Convert a [`FlowRunReport`] into a [`JunitSuite`].
pub fn flow_report_to_junit(report: &FlowRunReport) -> JunitSuite {
    let suite_name = report
        .name
        .clone()
        .or_else(|| report.app_id.clone())
        .unwrap_or_else(|| "agent-android-flow".into());
    let cases = report
        .steps
        .iter()
        .map(|s| JunitTestCase {
            name: format!("step_{}_{}", s.index, s.name),
            classname: suite_name.clone(),
            time_secs: s.duration_ms as f64 / 1000.0,
            failure: if s.superseded {
                None
            } else {
                s.error.as_ref().map(|err| JunitFailure {
                    message: err.clone(),
                    failure_type: "FlowStepError".into(),
                    details: None,
                })
            },
            skipped: if s.skipped {
                Some(s.name.clone())
            } else {
                None
            },
            system_out: if s.superseded {
                s.error
                    .as_ref()
                    .map(|e| format!("superseded retry attempt {}: {e}", s.attempt))
            } else {
                None
            },
        })
        .collect();
    JunitSuite::from_cases(suite_name, cases)
}

// ---------------------------------------------------------------------------
// Trajectory Compiler (`trajectory compile` -> Maestro YAML / QuickJS)
// ---------------------------------------------------------------------------

/// Target format for `trajectory compile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryCompileFormat {
    Maestro,
    QuickJs,
}

impl TrajectoryCompileFormat {
    pub fn parse_str(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "maestro" | "yaml" | "yml" => Ok(Self::Maestro),
            "quickjs" | "js" | "script" => Ok(Self::QuickJs),
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!("Unsupported compile format '{other}' (expected maestro|quickjs)."),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Maestro => "maestro",
            Self::QuickJs => "quickjs",
        }
    }
}

/// Options controlling trajectory-to-flow compilation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrajectoryCompileOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    #[serde(default)]
    pub include_waits: bool,
}

/// Output produced by [`compile_trajectory_to_maestro_yaml`] or [`compile_trajectory_to_quickjs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryCompileReport {
    pub format: TrajectoryCompileFormat,
    pub content: String,
    pub step_count: usize,
    pub skipped_steps: usize,
    pub redacted_secrets_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
}

/// Load a trajectory session directory (containing `manifest.json` + `steps.jsonl`) or a
/// standalone `.jsonl` / stitched `.json` file into `(Option<TrajectoryManifest>, Vec<TrajectoryStep>)`.
pub fn load_trajectory_steps(
    session_or_file: &Path,
) -> CoreResult<(Option<TrajectoryManifest>, Vec<TrajectoryStep>)> {
    if !session_or_file.exists() {
        return Err(CoreError::coded(
            "TRAJECTORY_NOT_FOUND",
            format!(
                "Trajectory path does not exist: {}",
                session_or_file.display()
            ),
        ));
    }

    let (manifest_path, steps_path) = if session_or_file.is_dir() {
        (
            Some(session_or_file.join("manifest.json")),
            session_or_file.join("steps.jsonl"),
        )
    } else {
        let parent_manifest = session_or_file
            .parent()
            .map(|p| p.join("manifest.json"))
            .filter(|p| p.is_file());
        (parent_manifest, session_or_file.to_path_buf())
    };

    let manifest = manifest_path
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<TrajectoryManifest>(&raw).ok());

    let raw = std::fs::read_to_string(&steps_path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok((manifest, Vec::new()));
    }

    // Support stitched JSON (`{"manifest": ..., "steps": [...]}`) or JSON array of steps.
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if let Some(arr) = val.as_array() {
                let steps: Vec<TrajectoryStep> = arr
                    .iter()
                    .filter_map(|v| serde_json::from_value(v.clone()).ok())
                    .collect();
                if !steps.is_empty() {
                    return Ok((manifest, steps));
                }
            } else if let Some(arr) = val.get("steps").and_then(Value::as_array) {
                let parsed_manifest = manifest.or_else(|| {
                    val.get("manifest")
                        .and_then(|m| serde_json::from_value::<TrajectoryManifest>(m.clone()).ok())
                });
                let steps: Vec<TrajectoryStep> = arr
                    .iter()
                    .filter_map(|v| serde_json::from_value(v.clone()).ok())
                    .collect();
                return Ok((parsed_manifest, steps));
            }
        }
    }

    let mut steps = Vec::new();
    for line in raw.lines() {
        let lt = line.trim();
        if lt.is_empty() {
            continue;
        }
        if let Ok(step) = serde_json::from_str::<TrajectoryStep>(lt) {
            steps.push(step);
        }
    }
    Ok((manifest, steps))
}

fn sanitize_env_param_name(raw: &str, fallback_idx: usize) -> String {
    let mut out = String::from("SECRET_");
    let mut prev_us = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_uppercase());
            prev_us = false;
        } else if !prev_us {
            out.push('_');
            prev_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out == "SECRET" || out.is_empty() {
        format!("SECRET_INPUT_{fallback_idx}")
    } else {
        out
    }
}

fn looks_like_secret_text(text: &str, step: &TrajectoryStep) -> bool {
    let low = text.trim().to_ascii_lowercase();
    if low.is_empty()
        || low.contains("[redacted")
        || low.contains("<redacted")
        || low.starts_with("***")
        || low.chars().all(|c| c == '*' || c == '•')
    {
        return true;
    }
    if step.request.get("secret").is_some()
        || step.request.get("alias").is_some()
        || step.request.get("secret_handle").is_some()
    {
        return true;
    }
    if let Some(target_label) = step
        .resolved_target
        .as_ref()
        .and_then(|v| v.get("label").or_else(|| v.get("resource_id")))
        .and_then(Value::as_str)
    {
        let tl = target_label.to_ascii_lowercase();
        if ["pass", "pin", "otp", "token", "secret", "cvv", "ssn"]
            .iter()
            .any(|kw| tl.contains(kw))
        {
            return true;
        }
    }
    false
}

fn extract_action_name(step: &TrajectoryStep) -> String {
    let method = step.method.trim().to_ascii_lowercase();
    if method == "act" || method == "android_act" {
        if let Some(a) = step.request.get("action").and_then(Value::as_str) {
            return a.trim().to_ascii_lowercase();
        }
    }
    method
        .strip_prefix("android_")
        .unwrap_or(&method)
        .to_string()
}

fn extract_step_target(step: &TrajectoryStep) -> Option<FlowTarget> {
    let mut target = FlowTarget::default();
    if let Some(rt) = step.resolved_target.as_ref().and_then(Value::as_object) {
        if let Some(rid) = rt
            .get("resource_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            target.id = Some(rid.to_string());
        }
        if let Some(lbl) = rt
            .get("label")
            .or_else(|| rt.get("text"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            target.text = Some(lbl.to_string());
        }
    }
    if target.id.is_none() && target.text.is_none() {
        if let Some(sel) = step.request.get("selector") {
            if let Some(obj) = sel.as_object() {
                if let Some(rid) = obj
                    .get("resource_id")
                    .or_else(|| obj.get("id"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    target.id = Some(rid.to_string());
                }
                if let Some(txt) = obj
                    .get("text")
                    .or_else(|| obj.get("label"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    target.text = Some(txt.to_string());
                }
            } else if let Some(s) = sel.as_str().filter(|s| !s.trim().is_empty()) {
                target.text = Some(s.to_string());
            }
        }
    }
    if target.id.is_none()
        && target.text.is_none()
        && let Some(txt) = step
            .request
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
    {
        target.text = Some(txt.to_string());
    }
    if target.id.is_none() && target.text.is_none() {
        let x = step.request.get("x").and_then(Value::as_f64).or_else(|| {
            step.resolved_target
                .as_ref()
                .and_then(|v| v.get("x"))
                .and_then(Value::as_f64)
        });
        let y = step.request.get("y").and_then(Value::as_f64).or_else(|| {
            step.resolved_target
                .as_ref()
                .and_then(|v| v.get("y"))
                .and_then(Value::as_f64)
        });
        if let (Some(xv), Some(yv)) = (x, y) {
            target.point = Some(format!("{},{}", xv.round() as i64, yv.round() as i64));
        }
    }
    if target.id.is_some() || target.text.is_some() || target.point.is_some() {
        Some(target)
    } else {
        None
    }
}

fn infer_app_id(
    steps: &[TrajectoryStep],
    manifest: Option<&TrajectoryManifest>,
    opts: &TrajectoryCompileOptions,
) -> Option<String> {
    if let Some(ref explicit) = opts.app_id
        && !explicit.trim().is_empty()
    {
        return Some(explicit.trim().to_string());
    }
    for s in steps {
        if let Some(pkg) = s
            .request
            .get("package")
            .or_else(|| s.request.get("app_id"))
            .and_then(Value::as_str)
            .filter(|p| !p.trim().is_empty())
        {
            return Some(pkg.trim().to_string());
        }
        if let Some(ref fg) = s.foreground_app
            && !fg.trim().is_empty()
        {
            return Some(fg.trim().to_string());
        }
    }
    manifest.and_then(|m| m.annotations.tags.iter().find(|t| t.contains('.')).cloned())
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

/// Compile recorded [`TrajectoryStep`]s into a reproducible Maestro-compatible YAML flow
/// with secrets stripped and parameterized as `${SECRET_...}` placeholders.
pub fn compile_trajectory_to_maestro_yaml(
    steps: &[TrajectoryStep],
    manifest: Option<&TrajectoryManifest>,
    opts: &TrajectoryCompileOptions,
) -> CoreResult<TrajectoryCompileReport> {
    let app_id = infer_app_id(steps, manifest, opts);
    let flow_name = opts
        .name
        .clone()
        .or_else(|| manifest.map(|m| format!("compiled-{}", m.session_id)))
        .unwrap_or_else(|| "compiled-trajectory".to_string());

    let mut body_lines: Vec<String> = Vec::new();
    let mut parameters: Vec<String> = Vec::new();
    let mut step_count = 0usize;
    let mut skipped_steps = 0usize;
    let mut redacted_secrets_count = 0usize;

    for step in steps {
        if !step.ok || step.outcome.as_deref() == Some("unknown") {
            skipped_steps += 1;
            continue;
        }
        let action = extract_action_name(step);
        match action.as_str() {
            "launch" | "open_app" | "launch_app" => {
                let pkg = step
                    .request
                    .get("package")
                    .or_else(|| step.request.get("app_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(p) = pkg {
                    body_lines.push(format!("- launchApp:\n    appId: {}", yaml_quote(p)));
                } else {
                    body_lines.push("- launchApp".into());
                }
                step_count += 1;
            }
            "terminate_app" | "stop_app" => {
                if let Some(p) = step
                    .request
                    .get("package")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    body_lines.push(format!("- stopApp: {}", yaml_quote(p)));
                } else {
                    body_lines.push("- stopApp".into());
                }
                step_count += 1;
            }
            "tap" | "click" => {
                if let Some(t) = extract_step_target(step) {
                    body_lines.push(format_maestro_target_cmd("tapOn", &t, None));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "double_tap" => {
                if let Some(t) = extract_step_target(step) {
                    body_lines.push(format_maestro_target_cmd("doubleTapOn", &t, None));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "long_press" => {
                if let Some(t) = extract_step_target(step) {
                    let dur_ms = step
                        .request
                        .get("hold")
                        .and_then(Value::as_f64)
                        .map(|s| (s * 1000.0).round() as u64);
                    body_lines.push(format_maestro_target_cmd("longPressOn", &t, dur_ms));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "type_text" | "input_text" | "type" => {
                let raw_text = step
                    .request
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if looks_like_secret_text(raw_text, step) {
                    redacted_secrets_count += 1;
                    let param = format!("SECRET_INPUT_{redacted_secrets_count}");
                    push_unique(&mut parameters, param.clone());
                    body_lines.push(format!("- inputText: \"${{{param}}}\""));
                } else {
                    body_lines.push(format!("- inputText: {}", yaml_quote(raw_text)));
                }
                step_count += 1;
            }
            "fill_secret" => {
                redacted_secrets_count += 1;
                let alias = step
                    .request
                    .get("alias")
                    .or_else(|| step.request.get("secret_handle"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let param = sanitize_env_param_name(alias, redacted_secrets_count);
                push_unique(&mut parameters, param.clone());
                if let Some(t) = extract_step_target(step) {
                    body_lines.push(format_maestro_target_cmd("tapOn", &t, None));
                    step_count += 1;
                }
                body_lines.push(format!("- inputText: \"${{{param}}}\""));
                step_count += 1;
            }
            "scroll" => {
                if let Some(dir) = step
                    .request
                    .get("direction")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    body_lines.push(format!("- scroll:\n    direction: {}", yaml_quote(dir)));
                } else {
                    body_lines.push("- scroll".into());
                }
                step_count += 1;
            }
            "swipe" => {
                let dir = step.request.get("direction").and_then(Value::as_str);
                let x1 = step.request.get("x").and_then(Value::as_f64);
                let y1 = step.request.get("y").and_then(Value::as_f64);
                let x2 = step.request.get("x2").and_then(Value::as_f64);
                let y2 = step.request.get("y2").and_then(Value::as_f64);
                if let (Some(a), Some(b), Some(c), Some(d)) = (x1, y1, x2, y2) {
                    body_lines.push(format!(
                        "- swipe:\n    start: \"{},{}\"\n    end: \"{},{}\"",
                        a.round() as i64,
                        b.round() as i64,
                        c.round() as i64,
                        d.round() as i64
                    ));
                } else if let Some(d) = dir {
                    body_lines.push(format!("- swipe:\n    direction: {}", yaml_quote(d)));
                } else {
                    body_lines.push("- swipe:\n    direction: \"up\"".into());
                }
                step_count += 1;
            }
            "back" => {
                body_lines.push("- back".into());
                step_count += 1;
            }
            "home" => {
                body_lines.push("- home".into());
                step_count += 1;
            }
            "press_key" => {
                if let Some(k) = step
                    .request
                    .get("key")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    body_lines.push(format!("- pressKey: {}", yaml_quote(k)));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "wait" | "wait_until_visible" if opts.include_waits => {
                if let Some(t) = extract_step_target(step) {
                    body_lines.push(format_maestro_target_cmd("waitUntilVisible", &t, None));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            _ => {
                skipped_steps += 1;
            }
        }
    }

    let mut yaml = String::new();
    yaml.push_str("# Compiled from agent-android trajectory (secrets parameterized)\n");
    if let Some(ref pkg) = app_id {
        let _ = writeln!(yaml, "appId: {}", yaml_quote(pkg));
    }
    let _ = writeln!(yaml, "name: {}", yaml_quote(&flow_name));
    if !parameters.is_empty() {
        yaml.push_str("env:\n");
        for p in &parameters {
            let _ = writeln!(yaml, "  {p}: \"<SET_{p}>\"");
        }
    }
    yaml.push_str("---\n");
    if body_lines.is_empty() {
        yaml.push_str("- waitForAnimationToEnd\n");
    } else {
        for line in &body_lines {
            yaml.push_str(line);
            yaml.push('\n');
        }
    }

    Ok(TrajectoryCompileReport {
        format: TrajectoryCompileFormat::Maestro,
        content: yaml,
        step_count,
        skipped_steps,
        redacted_secrets_count,
        parameters,
        app_id,
    })
}

fn format_maestro_target_cmd(cmd: &str, target: &FlowTarget, duration_ms: Option<u64>) -> String {
    let mut fields = Vec::new();
    if let Some(ref id) = target.id {
        fields.push(format!("    id: {}", yaml_quote(id)));
    }
    if let Some(ref text) = target.text {
        fields.push(format!("    text: {}", yaml_quote(text)));
    }
    if let Some(ref pt) = target.point {
        fields.push(format!("    point: {}", yaml_quote(pt)));
    }
    if let Some(dur) = duration_ms {
        fields.push(format!("    durationMs: {dur}"));
    }
    if fields.len() == 1 && target.text.is_some() && target.id.is_none() && duration_ms.is_none() {
        return format!(
            "- {cmd}: {}",
            yaml_quote(target.text.as_deref().unwrap_or(""))
        );
    }
    format!("- {cmd}:\n{}", fields.join("\n"))
}

/// Compile recorded [`TrajectoryStep`]s into a reproducible synchronous QuickJS script
/// (`agent-android script`) with secrets stripped and parameterized.
pub fn compile_trajectory_to_quickjs(
    steps: &[TrajectoryStep],
    manifest: Option<&TrajectoryManifest>,
    opts: &TrajectoryCompileOptions,
) -> CoreResult<TrajectoryCompileReport> {
    let app_id = infer_app_id(steps, manifest, opts);
    let flow_name = opts
        .name
        .clone()
        .or_else(|| manifest.map(|m| format!("compiled-{}", m.session_id)))
        .unwrap_or_else(|| "compiled-trajectory".to_string());

    let mut js_lines: Vec<String> = Vec::new();
    let mut parameters: Vec<String> = Vec::new();
    let mut step_count = 0usize;
    let mut skipped_steps = 0usize;
    let mut redacted_secrets_count = 0usize;

    for step in steps {
        if !step.ok || step.outcome.as_deref() == Some("unknown") {
            skipped_steps += 1;
            continue;
        }
        let action = extract_action_name(step);
        match action.as_str() {
            "launch" | "open_app" | "launch_app" => {
                if let Some(pkg) = step
                    .request
                    .get("package")
                    .or_else(|| step.request.get("app_id"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    js_lines.push(format!(
                        "  android.act({{ action: \"launch\", package: {} }});",
                        yaml_quote(pkg)
                    ));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "terminate_app" | "stop_app" => {
                if let Some(pkg) = step
                    .request
                    .get("package")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    js_lines.push(format!(
                        "  android.act({{ action: \"terminate_app\", package: {} }});",
                        yaml_quote(pkg)
                    ));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "tap" | "click" | "double_tap" | "long_press" => {
                if let Some(t) = extract_step_target(step) {
                    let act_name = if action == "click" {
                        "tap"
                    } else {
                        action.as_str()
                    };
                    let payload = quickjs_target_payload(act_name, &t, step);
                    js_lines.push(format!("  android.act({payload});"));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "type_text" | "input_text" | "type" => {
                let raw_text = step
                    .request
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if looks_like_secret_text(raw_text, step) {
                    redacted_secrets_count += 1;
                    let param = format!("SECRET_INPUT_{redacted_secrets_count}");
                    push_unique(&mut parameters, param.clone());
                    js_lines.push(format!(
                        "  android.act({{ action: \"type_text\", text: PARAMS[{k}] }});",
                        k = yaml_quote(&param)
                    ));
                } else {
                    js_lines.push(format!(
                        "  android.act({{ action: \"type_text\", text: {} }});",
                        yaml_quote(raw_text)
                    ));
                }
                step_count += 1;
            }
            "fill_secret" => {
                redacted_secrets_count += 1;
                let alias = step
                    .request
                    .get("alias")
                    .or_else(|| step.request.get("secret_handle"))
                    .and_then(Value::as_str)
                    .unwrap_or("credential_alias");
                let param = sanitize_env_param_name(alias, redacted_secrets_count);
                push_unique(&mut parameters, param.clone());
                js_lines.push(format!(
                    "  // Secret value stripped; supply alias via keychain/vault binding ({param})"
                ));
                js_lines.push(format!(
                    "  android.fillSecret({{ alias: {} }});",
                    yaml_quote(alias)
                ));
                step_count += 1;
            }
            "scroll" => {
                let dir = step
                    .request
                    .get("direction")
                    .and_then(Value::as_str)
                    .unwrap_or("down");
                js_lines.push(format!(
                    "  android.act({{ action: \"scroll\", direction: {} }});",
                    yaml_quote(dir)
                ));
                step_count += 1;
            }
            "swipe" => {
                let dir = step
                    .request
                    .get("direction")
                    .and_then(Value::as_str)
                    .unwrap_or("up");
                js_lines.push(format!(
                    "  android.act({{ action: \"swipe\", direction: {} }});",
                    yaml_quote(dir)
                ));
                step_count += 1;
            }
            "back" => {
                js_lines.push("  android.act({ action: \"back\" });".into());
                step_count += 1;
            }
            "home" => {
                js_lines.push("  android.act({ action: \"home\" });".into());
                step_count += 1;
            }
            "press_key" => {
                if let Some(k) = step
                    .request
                    .get("key")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    js_lines.push(format!(
                        "  android.act({{ action: \"press_key\", key: {} }});",
                        yaml_quote(k)
                    ));
                    step_count += 1;
                } else {
                    skipped_steps += 1;
                }
            }
            "wait" | "wait_until_visible" if opts.include_waits => {
                if let Some(t) = extract_step_target(step) {
                    if let Some(sel) = t.to_selector_value() {
                        js_lines.push(format!("  android.wait({{ selector: {sel} }});"));
                        step_count += 1;
                    } else {
                        skipped_steps += 1;
                    }
                } else {
                    skipped_steps += 1;
                }
            }
            _ => {
                skipped_steps += 1;
            }
        }
    }

    let mut js = String::new();
    let _ = writeln!(
        js,
        "// Compiled synchronous QuickJS script for `agent-android script` (no async/Promise)"
    );
    let _ = writeln!(js, "// Flow: {flow_name}");
    if let Some(ref pkg) = app_id {
        let _ = writeln!(js, "// App: {pkg}");
    }
    js.push_str("const PARAMS = {\n");
    for p in &parameters {
        let _ = writeln!(js, "  {}: \"<SET_{p}>\",", yaml_quote(p));
    }
    js.push_str("};\n\n(() => {\n");
    for line in &js_lines {
        js.push_str(line);
        js.push('\n');
    }
    let _ = writeln!(js, "  return {{ ok: true, compiled_steps: {step_count} }};");
    js.push_str("})();\n");

    Ok(TrajectoryCompileReport {
        format: TrajectoryCompileFormat::QuickJs,
        content: js,
        step_count,
        skipped_steps,
        redacted_secrets_count,
        parameters,
        app_id,
    })
}

fn quickjs_target_payload(action: &str, target: &FlowTarget, step: &TrajectoryStep) -> String {
    let mut obj = Map::new();
    obj.insert("action".into(), Value::String(action.to_string()));
    if let Some(sel) = target.to_selector_value() {
        obj.insert("selector".into(), sel);
    } else if let Some(ref pt) = target.point
        && let Some((xs, ys)) = pt.split_once(',')
        && let (Ok(x), Ok(y)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>())
    {
        obj.insert("x".into(), json!(x));
        obj.insert("y".into(), json!(y));
    }
    if action == "long_press"
        && let Some(hold) = step.request.get("hold").and_then(Value::as_f64)
    {
        obj.insert("hold".into(), json!(hold));
    }
    serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_android_vision::BBox;

    #[test]
    fn parses_maestro_yaml_with_header_comments_env_and_nested_repeat() {
        let yaml = r#"
# Maestro-compatible login flow
appId: com.example.notes
name: Login & Create Note
env:
  TARGET_BTN: "Save Note"
  NOTE_TITLE: "Meeting #1"
---
- launchApp
- tapOn:
    id: "com.example.notes:id/new_note"
    optional: false
- inputText: "${NOTE_TITLE} # inline comment ignored inside quotes"
- doubleTapOn: "Preview"
- longPressOn:
    text: "Attach"
    durationMs: 650
- repeat:
    times: 2
    commands:
      - scroll
      - sleep: 150
- swipe:
    direction: UP
    duration: 300
- assertVisible: "${TARGET_BTN}"
- assertNotVisible: "Error Banner"
- waitUntilVisible:
    text: "Saved"
    timeout: 2000
- waitForAnimationToEnd
- pressKey: Enter
- back
- home
- stopApp
"#;

        let spec = parse_flow_str(yaml).unwrap();
        assert_eq!(spec.app_id.as_deref(), Some("com.example.notes"));
        assert_eq!(spec.name.as_deref(), Some("Login & Create Note"));
        assert_eq!(spec.commands.len(), 15);
        assert!(matches!(
            &spec.commands[0],
            FlowCommand::LaunchApp {
                app_id: Some(pkg),
                ..
            } if pkg == "com.example.notes"
        ));
        assert!(matches!(
            &spec.commands[2],
            FlowCommand::InputText { text } if text.starts_with("Meeting #1")
        ));
        match &spec.commands[5] {
            FlowCommand::Repeat {
                times, commands, ..
            } => {
                assert_eq!(*times, 2);
                assert_eq!(commands.len(), 2);
                assert!(matches!(commands[0], FlowCommand::Scroll { .. }));
                assert!(matches!(commands[1], FlowCommand::Sleep { ms: 150 }));
            }
            other => panic!("expected Repeat, got {other:?}"),
        }
        assert!(matches!(
            &spec.commands[7],
            FlowCommand::AssertVisible(t) if t.text.as_deref() == Some("Save Note")
        ));
    }

    #[test]
    fn parses_json_flow_equivalently() {
        let json_flow = r#"{
            "appId": "com.example.calc",
            "name": "Quick Calc",
            "env": { "DIGIT": "7" },
            "commands": [
                "launchApp",
                { "tapOn": "${DIGIT}" },
                { "assertVisible": { "text": "7" } }
            ]
        }"#;
        let spec = parse_flow_str(json_flow).unwrap();
        assert_eq!(spec.app_id.as_deref(), Some("com.example.calc"));
        assert_eq!(spec.commands.len(), 3);
        assert!(matches!(
            &spec.commands[1],
            FlowCommand::TapOn(t) if t.text.as_deref() == Some("7")
        ));
    }

    #[test]
    fn macro_recorder_and_replayer_detect_selector_drift_for_llm_handoff() {
        let mut recorder = MacroRecorder::new("checkout", Some("com.example.shop".into()));
        let el = UiElement {
            element_ref: "@e4".into(),
            label: "Confirm Order".into(),
            role: "button".into(),
            source: "ax".into(),
            center: (540, 1800),
            bounds: BBox::new(100, 1740, 880, 120),
            resource_id: Some("com.example.shop:id/confirm_btn".into()),
            package: Some("com.example.shop".into()),
            clickable: true,
            enabled: true,
            focused: false,
            selected: false,
            checked: false,
            confidence: None,
        };
        recorder.record_element_tap(&el, Some("com.example.shop"));
        let rec = recorder.finish();

        // Happy path: element still matches
        let matched =
            MacroReplayer::check_step_alignment(&rec.steps[0], &[el], Some("com.example.shop"))
                .unwrap();
        assert_eq!(matched.unwrap().element_ref, "@e4");

        // Drift path: label changed to "Confirm Purchase" & id renamed
        let drifted_el = UiElement {
            element_ref: "@e7".into(),
            label: "Confirm Purchase".into(),
            role: "button".into(),
            source: "ax".into(),
            center: (540, 1820),
            bounds: BBox::new(100, 1760, 880, 120),
            resource_id: Some("com.example.shop:id/purchase_cta".into()),
            package: Some("com.example.shop".into()),
            clickable: true,
            enabled: true,
            focused: false,
            selected: false,
            checked: false,
            confidence: None,
        };
        let div = MacroReplayer::check_step_alignment(
            &rec.steps[0],
            &[drifted_el],
            Some("com.example.shop"),
        )
        .unwrap_err();
        assert_eq!(div.step_index, 0);
        assert!(div.actual.contains("Confirm Purchase"));
        assert!(div.hint.contains("@e7"));
    }

    #[test]
    fn junit_xml_escapes_special_characters_and_control_bytes() {
        let suite = JunitSuite::from_cases(
            "suite & <1>",
            vec![
                JunitTestCase {
                    name: "ok_case".into(),
                    classname: "Bench".into(),
                    time_secs: 0.125,
                    failure: None,
                    skipped: None,
                    system_out: None,
                },
                JunitTestCase {
                    name: "fail_\"case\" '2'".into(),
                    classname: "Bench".into(),
                    time_secs: 0.25,
                    failure: Some(JunitFailure {
                        message: "expected <ok> & got \"err\"\u{0007}".into(),
                        failure_type: "PolicyError".into(),
                        details: Some("line1\nline2 & <tag>".into()),
                    }),
                    skipped: None,
                    system_out: Some("log <entry>".into()),
                },
            ],
        );
        let xml = render_junit_xml(&suite);
        assert!(xml.contains("tests=\"2\" failures=\"1\""));
        assert!(xml.contains("suite &amp; &lt;1&gt;"));
        assert!(xml.contains("fail_&quot;case&quot; &apos;2&apos;"));
        assert!(xml.contains("expected &lt;ok&gt; &amp; got &quot;err&quot;"));
        assert!(!xml.contains('\u{0007}'));
    }

    #[tokio::test]
    async fn execute_flow_runs_offline_against_mock_client() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));
        let spec = parse_flow_str(
            r#"
appId: com.example.app
name: Mock Flow
---
- launchApp
- sleep: 60
- back
"#,
        )
        .unwrap();
        let report = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(report.ok, "unexpected flow failure: {report:?}");
        assert_eq!(report.total_steps, 3);
        let junit = flow_report_to_junit(&report);
        assert_eq!(junit.failures, 0);
        assert_eq!(junit.tests, 3);
    }

    #[tokio::test]
    async fn execute_flow_wait_until_visible_uses_wait_command() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(false, false, false, None, Some(tmp.path()));
        let spec_ok = parse_flow_str(
            r#"
name: Wait Visible Ok
---
- waitUntilVisible:
    text: "Wi-Fi"
    timeout: 500
"#,
        )
        .unwrap();
        let report_ok = execute_flow(&client, &spec_ok, &FlowRunOptions::default()).await;
        assert!(
            report_ok.ok,
            "expected WaitUntilVisible to pass: {report_ok:?}"
        );

        let spec_missing = parse_flow_str(
            r#"
name: Wait Visible Missing
---
- waitUntilVisible:
    text: "DefinitelyMissingFlowText123"
    timeout: 250
"#,
        )
        .unwrap();
        let report_missing = execute_flow(&client, &spec_missing, &FlowRunOptions::default()).await;
        assert!(!report_missing.ok);
        assert!(
            report_missing.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("WAIT_TIMEOUT") || e.contains("Timed out")),
            "unexpected wait failure: {:?}",
            report_missing.steps[0]
        );
    }

    fn make_el(
        element_ref: &str,
        label: &str,
        bounds: BBox,
        resource_id: Option<&str>,
    ) -> UiElement {
        UiElement {
            element_ref: element_ref.into(),
            label: label.into(),
            role: "button".into(),
            source: "ax".into(),
            center: bounds.center(),
            bounds,
            resource_id: resource_id.map(ToString::to_string),
            package: Some("com.example.app".into()),
            clickable: true,
            enabled: true,
            focused: false,
            selected: false,
            checked: false,
            confidence: None,
        }
    }

    #[test]
    fn select_matching_element_honors_index_and_point() {
        let els = vec![
            make_el("@e1", "Submit", BBox::new(10, 100, 200, 80), Some("btn")),
            make_el("@e2", "Submit", BBox::new(10, 300, 200, 80), Some("btn")),
            make_el(
                "@e3",
                "Cancel",
                BBox::new(500, 500, 200, 80),
                Some("cancel"),
            ),
        ];

        // index=0 picks first matching element; index=1 picks second; index=2 is None.
        let t_idx1 = FlowTarget {
            text: Some("Submit".into()),
            index: Some(1),
            ..Default::default()
        };
        let picked = select_matching_element(&els, &t_idx1, (1080, 2400))
            .unwrap()
            .unwrap();
        assert_eq!(picked.element_ref, "@e2");

        let t_idx2 = FlowTarget {
            text: Some("Submit".into()),
            index: Some(2),
            ..Default::default()
        };
        assert!(
            select_matching_element(&els, &t_idx2, (1080, 2400))
                .unwrap()
                .is_none()
        );

        // point matching checks bounds containment (mixed "% , px" included).
        let t_point_hit = FlowTarget {
            point: Some("50%, 520".into()),
            ..Default::default()
        };
        let hit = select_matching_element(&els, &t_point_hit, (1080, 2400))
            .unwrap()
            .unwrap();
        assert_eq!(hit.element_ref, "@e3");

        let t_point_miss = FlowTarget {
            point: Some("50%, 100".into()),
            ..Default::default()
        };
        assert!(
            select_matching_element(&els, &t_point_miss, (1080, 2400))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn mixed_percentage_and_pixel_coordinates_resolve_independently() {
        // "50%, 500" on 1080x2400 -> x=540.0, y=500.0 (NOT y=5000 clamped to 1000).
        let (x, y) = resolve_point_coords("50%, 500", 1080, 2400).unwrap();
        assert!((x - 540.0).abs() < 1e-6);
        assert!((y - 500.0).abs() < 1e-6);

        let mut act = named_action("tap");
        let target = FlowTarget {
            point: Some("50%, 500".into()),
            ..Default::default()
        };
        target_to_action_fields_with_dims(&target, &mut act, Some((1080, 2400))).unwrap();
        assert_eq!(act.x, Some(540.0));
        assert_eq!(act.y, Some(500.0));
        assert_eq!(act.coord_space, None);

        // Pure percentage without dims uses vlm1000 cleanly.
        let mut act_pct = named_action("tap");
        let target_pct = FlowTarget {
            point: Some("50%, 25%".into()),
            ..Default::default()
        };
        target_to_action_fields_with_dims(&target_pct, &mut act_pct, None).unwrap();
        assert_eq!(act_pct.x, Some(500.0));
        assert_eq!(act_pct.y, Some(250.0));
        assert_eq!(act_pct.coord_space.as_deref(), Some("vlm1000"));
    }

    #[tokio::test]
    async fn assert_visible_and_not_visible_honor_timeout_and_display_id_and_index() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(false, false, false, None, Some(tmp.path()));

        // Missing target with timeout_ms polls until timeout elapsed and fails.
        let spec_vis_timeout = parse_flow_str(
            r#"
name: AssertVisible Timeout
displayId: 2
---
- assertVisible:
    text: "NonExistentItem999"
    timeout_ms: 120
    displayId: 3
"#,
        )
        .unwrap();
        assert_eq!(spec_vis_timeout.display_id, Some(2));
        let started = Instant::now();
        let rep = execute_flow(&client, &spec_vis_timeout, &FlowRunOptions::default()).await;
        assert!(!rep.ok);
        assert!(started.elapsed() >= Duration::from_millis(100));
        assert!(
            rep.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("ASSERT_VISIBLE_FAILED"))
        );

        // Index out of bounds fails AssertVisible and passes AssertNotVisible.
        let spec_index = parse_flow_str(
            r#"
name: AssertVisible Index
---
- assertNotVisible:
    text: "Wi-Fi"
    index: 99
    timeout_ms: 30
"#,
        )
        .unwrap();
        let rep_idx = execute_flow(&client, &spec_index, &FlowRunOptions::default()).await;
        assert!(rep_idx.ok, "expected index=99 not visible: {rep_idx:?}");
    }

    #[tokio::test]
    async fn repeat_times_above_max_flow_repeat_times_rejected_with_invalid_params() {
        let too_many = MAX_FLOW_REPEAT_TIMES + 1;
        let yaml = format!(
            "name: Too Many\n---\n- repeat:\n    times: {too_many}\n    commands:\n      - back\n"
        );
        let err = parse_flow_str(&yaml).unwrap_err();
        assert_eq!(err.code(), "INVALID_PARAMS");

        // Also rejected at runtime if constructed directly.
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(false, false, false, None, Some(tmp.path()));
        let spec = FlowSpec {
            commands: vec![FlowCommand::Repeat {
                times: too_many,
                while_cond: None,
                commands: vec![FlowCommand::Back],
            }],
            ..Default::default()
        };
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(!rep.ok);
        assert!(
            rep.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("INVALID_PARAMS"))
        );
    }

    #[test]
    fn substitute_env_never_reads_host_process_env() {
        let mut env = BTreeMap::new();
        env.insert("EXPLICIT_KEY".into(), "explicit_val".into());

        // `PATH` is always present in host env, and `AGENT_ANDROID_SECRET_TEST` might be too.
        // Neither may leak unless explicitly provided in `env`.
        let out = substitute_env_in_str(
            "${EXPLICIT_KEY}:${PATH}:${AGENT_ANDROID_SECRET_TEST}:${MISSING:-fallback}",
            &env,
        );
        assert_eq!(
            out,
            "explicit_val:${PATH}:${AGENT_ANDROID_SECRET_TEST}:fallback"
        );
    }

    #[tokio::test]
    async fn swipe_honors_start_and_end_coordinates_over_direction() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = std::sync::Arc::new(crate::backend::MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        )
        .with_skip_lineage_check_for_test(true);

        let spec = parse_flow_str(
            r#"
name: Swipe Coords
---
- swipe:
    start: "50%, 80%"
    end: "50%, 20%"
    duration: 350
"#,
        )
        .unwrap();
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "expected swipe with coords to succeed: {rep:?}");
        let st = mock.state.lock().unwrap();
        let swipes: Vec<_> = st
            .action_log
            .iter()
            .filter(|e| e.get("x1").is_some() && e.get("x2").is_some())
            .collect();
        assert_eq!(swipes.len(), 1);
        // Mock default screen is 1080x2400 -> 50% = 540, 80% = 1920, 20% = 480
        assert_eq!(swipes[0]["x1"].as_i64(), Some(540));
        assert_eq!(swipes[0]["y1"].as_i64(), Some(1920));
        assert_eq!(swipes[0]["x2"].as_i64(), Some(540));
        assert_eq!(swipes[0]["y2"].as_i64(), Some(480));
    }

    #[tokio::test]
    async fn optional_target_never_swallows_safety_or_unknown_errors() {
        let tmp = tempfile::tempdir().unwrap();
        // Control disabled (`allow_control = false`) -> CONTROL_DISABLED (EXIT_POLICY)
        let client_ro = AndroidClient::mock(false, false, false, None, Some(tmp.path()));
        let spec_tap = parse_flow_str(
            r#"
name: Optional Safety
---
- tapOn:
    text: "Wi-Fi"
    optional: true
"#,
        )
        .unwrap();
        let rep_ro = execute_flow(&client_ro, &spec_tap, &FlowRunOptions::default()).await;
        assert!(!rep_ro.ok);
        assert!(
            rep_ro.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("CONTROL_DISABLED"))
        );

        // Unit check on all policy/unknown error codes
        for code in [
            "ESTOP_ACTIVE",
            "PAUSED_BY_HUMAN",
            "INPUT_QUARANTINED",
            "SESSION_TAINTED",
            "CONTROL_DISABLED",
            "SECRET_SCOPE_DENIED",
            "IRREVERSIBLE_ACTION_BLOCKED",
            "EPOCH_MISMATCH",
            "APPROVAL_REQUIRED",
            "PACKAGE_SCOPE_BLOCKED",
        ] {
            let err = CoreError::policy(code, "blocked");
            assert!(
                apply_optional(Err(err), true).is_err(),
                "{code} must never be swallowed by optional: true"
            );
        }
        assert!(
            apply_optional(Err(CoreError::unknown("ADB_UNKNOWN", "uncertain")), true).is_err(),
            "Outcome::Unknown must never be swallowed by optional: true"
        );
        assert!(
            apply_optional(Err(CoreError::coded("ELEMENT_NOT_FOUND", "missing")), true).is_ok()
        );
        assert!(apply_optional(Err(CoreError::coded("WAIT_TIMEOUT", "timeout")), true).is_ok());
    }

    #[tokio::test]
    async fn optional_visibility_and_point_wait_are_honored() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));

        // AssertVisible / AssertNotVisible / WaitUntilVisible honor optional: true
        let spec = parse_flow_str(
            r#"
name: Optional Visibility And Point Wait
---
- assertVisible:
    text: "DoesNotExist"
    optional: true
    timeout_ms: 20
- assertNotVisible:
    text: "Wi-Fi"
    optional: true
    timeout_ms: 20
- waitUntilVisible:
    text: "DoesNotExist"
    optional: true
    timeout_ms: 50
- waitUntilVisible:
    text: "Wi-Fi"
    point: "900, 460"
    timeout_ms: 100
"#,
        )
        .unwrap();
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(
            rep.ok,
            "expected optional visibility + point wait to pass: {rep:?}"
        );

        // WaitUntilVisible with mismatched point must fail with WAIT_TIMEOUT
        let spec_bad_pt = parse_flow_str(
            r#"
name: Bad Point Wait
---
- waitUntilVisible:
    text: "Wi-Fi"
    point: "10, 10"
    timeout_ms: 60
"#,
        )
        .unwrap();
        let rep_bad = execute_flow(&client, &spec_bad_pt, &FlowRunOptions::default()).await;
        assert!(!rep_bad.ok);
        assert!(
            rep_bad.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("WAIT_TIMEOUT"))
        );
    }

    #[tokio::test]
    async fn run_flow_inline_and_scoped_env_isolation() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = std::sync::Arc::new(crate::backend::MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        )
        .with_skip_lineage_check_for_test(true);

        let yaml = r#"
name: Scoped RunFlow
env:
  GREETING: "outer-hello"
  SHARED: "from-parent"
---
- inputText: "${GREETING}|"
- sleep: 60
- runFlow:
    label: child-override
    env:
      GREETING: "inner-hello"
      ONLY_CHILD: "child-secret"
    commands:
      - inputText: "{{GREETING}}:{{SHARED}}:${ONLY_CHILD}|"
- sleep: 60
- inputText: "${GREETING}"
"#;
        let spec = parse_flow_str(yaml).unwrap();
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "scoped runFlow failed: {rep:?}");
        assert_eq!(rep.passed_steps, 5);
        assert_eq!(rep.steps[0].depth, 0);
        assert_eq!(rep.steps[2].depth, 1);
        assert_eq!(rep.steps[4].depth, 0);

        let st = mock.state.lock().unwrap();
        assert_eq!(
            st.typed_text,
            "outer-hello|inner-hello:from-parent:child-secret|outer-hello"
        );
    }

    #[tokio::test]
    async fn run_flow_subflow_file_loads_and_enforces_confinement_and_depth_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("flows");
        let sub_dir = root.join("sub");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        std::fs::write(
            outside.join("escape.yaml"),
            "name: Escape\n---\n- sleep: 1\n",
        )
        .unwrap();

        // Valid nested sub-flow with env precedence: parent < sub-flow header < call env
        std::fs::write(
            sub_dir.join("leaf.yaml"),
            r#"
env:
  A: "from-leaf-header"
  B: "from-leaf-header"
---
- inputText: "${A}|${B}|${PARENT_ONLY}"
"#,
        )
        .unwrap();

        let main_path = root.join("main.yaml");
        std::fs::write(
            &main_path,
            r#"
name: Main Flow
env:
  A: "from-parent"
  PARENT_ONLY: "parent-val"
---
- runFlow:
    file: "sub/leaf.yaml"
    env:
      A: "from-call-override"
"#,
        )
        .unwrap();

        let spec = parse_flow_file(&main_path, &FlowParseOptions::default()).unwrap();
        let mock = std::sync::Arc::new(crate::backend::MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        )
        .with_skip_lineage_check_for_test(true);
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "sub-flow failed: {rep:?}");
        {
            let st = mock.state.lock().unwrap();
            assert_eq!(
                st.typed_text,
                "from-call-override|from-leaf-header|parent-val"
            );
        }

        // 1. Bare string without root_dir refuses file sub-flows
        let err_unavail = parse_flow_str("- runFlow: sub/leaf.yaml\n").unwrap_err();
        assert_eq!(err_unavail.code(), "FLOW_FILE_UNAVAILABLE");

        // 2. Path traversal `../outside/escape.yaml` rejected with FLOW_PATH_ESCAPE
        let traversal_path = root.join("traversal.yaml");
        std::fs::write(&traversal_path, "- runFlow: ../outside/escape.yaml\n").unwrap();
        let err_trav = parse_flow_file(&traversal_path, &FlowParseOptions::default()).unwrap_err();
        assert_eq!(err_trav.code(), "FLOW_PATH_ESCAPE");

        // 3. Absolute path rejected with FLOW_PATH_ESCAPE
        let abs_path = root.join("abs.yaml");
        std::fs::write(
            &abs_path,
            format!("- runFlow: {}\n", outside.join("escape.yaml").display()),
        )
        .unwrap();
        let err_abs = parse_flow_file(&abs_path, &FlowParseOptions::default()).unwrap_err();
        assert_eq!(err_abs.code(), "FLOW_PATH_ESCAPE");

        // 4. Disallowed extension rejected with FLOW_PATH_INVALID
        let bad_ext = root.join("bad_ext.yaml");
        std::fs::write(&bad_ext, "- runFlow: sub/secret.txt\n").unwrap();
        let err_ext = parse_flow_file(&bad_ext, &FlowParseOptions::default()).unwrap_err();
        assert_eq!(err_ext.code(), "FLOW_PATH_INVALID");

        // 5. Symlink escape rejected on Unix
        #[cfg(unix)]
        {
            let link_path = root.join("escape_link.yaml");
            std::os::unix::fs::symlink(outside.join("escape.yaml"), &link_path).unwrap();
            let sym_caller = root.join("sym_caller.yaml");
            std::fs::write(&sym_caller, "- runFlow: escape_link.yaml\n").unwrap();
            let err_sym = parse_flow_file(&sym_caller, &FlowParseOptions::default()).unwrap_err();
            assert_eq!(err_sym.code(), "FLOW_PATH_ESCAPE");
        }

        // 6. Cyclic file reference rejected with FLOW_RECURSION_LIMIT
        let cyc_a = root.join("cyc_a.yaml");
        let cyc_b = root.join("cyc_b.yaml");
        std::fs::write(&cyc_a, "- runFlow: cyc_b.yaml\n").unwrap();
        std::fs::write(&cyc_b, "- runFlow: cyc_a.yaml\n").unwrap();
        let err_cyc = parse_flow_file(&cyc_a, &FlowParseOptions::default()).unwrap_err();
        assert_eq!(err_cyc.code(), "FLOW_RECURSION_LIMIT");

        // 7. Max recursion depth guard (> MAX_FLOW_RUN_DEPTH) rejected at parse time
        let mut deep_yaml = String::new();
        for depth in 0..=MAX_FLOW_RUN_DEPTH {
            let pad = "  ".repeat(depth * 3);
            deep_yaml.push_str(&format!("{pad}- runFlow:\n{pad}    commands:\n"));
        }
        let leaf_pad = "  ".repeat((MAX_FLOW_RUN_DEPTH + 1) * 3);
        deep_yaml.push_str(&format!("{leaf_pad}- sleep: 1\n"));
        let err_depth = parse_flow_str(&deep_yaml).unwrap_err();
        assert_eq!(err_depth.code(), "FLOW_RECURSION_LIMIT");
    }

    #[tokio::test]
    async fn run_flow_when_conditions_cover_visible_not_visible_true_and_platform() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));

        let yaml = r#"
name: Conditional RunFlow
env:
  FEATURE_ON: "true"
  FEATURE_OFF: "false"
---
- runFlow:
    label: wifi-visible
    when:
      visible: "Wi-Fi"
      notVisible: "TotallyAbsentBanner"
      true: "${FEATURE_ON}"
      platform: android
    commands:
      - sleep: 1
- runFlow:
    label: skipped-by-not-visible
    when:
      notVisible: "Wi-Fi"
    commands:
      - assertVisible: "WillNeverExecute"
- runFlow:
    label: skipped-by-false-expr
    when:
      true: "${FEATURE_OFF}"
    commands:
      - assertVisible: "WillNeverExecute2"
- runFlow:
    label: skipped-by-platform
    when:
      platform: ios
    commands:
      - assertVisible: "WillNeverExecute3"
"#;
        let spec = parse_flow_str(yaml).unwrap();
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "when conditions failed: {rep:?}");
        assert_eq!(rep.passed_steps, 1);
        assert_eq!(rep.skipped_steps, 3);
        assert_eq!(rep.failed_steps, 0);

        let junit = flow_report_to_junit(&rep);
        assert_eq!(junit.failures, 0);
        assert_eq!(junit.skipped, 3);
        let xml = render_junit_xml(&junit);
        assert!(xml.contains("<skipped message="));
    }

    #[tokio::test]
    async fn repeat_times_and_while_enforce_safety_cap_and_stop_when_condition_clears() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));

        // 1. repeat.times executes exact count
        let spec_times = parse_flow_str(
            r#"
name: Repeat Times
---
- repeat:
    times: 3
    commands:
      - sleep: 1
"#,
        )
        .unwrap();
        let rep_times = execute_flow(&client, &spec_times, &FlowRunOptions::default()).await;
        assert!(rep_times.ok);
        assert_eq!(rep_times.passed_steps, 3);

        // 2. repeat.while stops cleanly when explicit `times` cap is reached
        let spec_explicit_cap = parse_flow_str(
            r#"
name: Repeat While Explicit Cap
---
- repeat:
    times: 2
    while:
      visible: "Wi-Fi"
    commands:
      - sleep: 1
"#,
        )
        .unwrap();
        let rep_cap = execute_flow(&client, &spec_explicit_cap, &FlowRunOptions::default()).await;
        assert!(rep_cap.ok);
        assert_eq!(rep_cap.passed_steps, 2);

        // 3. repeat.while without explicit `times` hits safety cap -> FLOW_LOOP_LIMIT
        let spec_unbounded = parse_flow_str(
            r#"
name: Repeat While Safety Cap
---
- repeat:
    while:
      visible: "Wi-Fi"
    commands:
      - sleep: 1
"#,
        )
        .unwrap();
        let cfg = FlowEngineConfig {
            max_while_iterations: 4,
            ..Default::default()
        };
        let rep_limit =
            execute_flow_with_config(&client, &spec_unbounded, &FlowRunOptions::default(), &cfg)
                .await;
        assert!(!rep_limit.ok);
        assert_eq!(rep_limit.passed_steps, 4);
        assert!(
            rep_limit
                .steps
                .last()
                .and_then(|s| s.error.as_deref())
                .is_some_and(|e| e.contains("FLOW_LOOP_LIMIT")),
            "expected FLOW_LOOP_LIMIT: {rep_limit:?}"
        );
    }

    #[tokio::test]
    async fn retry_recovers_recoverable_failure_and_never_retries_policy_refusals() {
        let tmp = tempfile::tempdir().unwrap();
        let client_ro = AndroidClient::mock(false, false, false, None, Some(tmp.path()));

        // Policy refusal (CONTROL_DISABLED) must NEVER be retried
        let spec_policy = parse_flow_str(
            r#"
name: Retry Policy Refusal
---
- retry:
    maxRetries: 3
    commands:
      - tapOn: "Wi-Fi"
"#,
        )
        .unwrap();
        let cfg_fast = FlowEngineConfig {
            retry_backoff_ms: 0,
            ..Default::default()
        };
        let rep_ro = execute_flow_with_config(
            &client_ro,
            &spec_policy,
            &FlowRunOptions::default(),
            &cfg_fast,
        )
        .await;
        assert!(!rep_ro.ok);
        assert_eq!(rep_ro.steps.len(), 1, "policy refusal must not retry");
        assert_eq!(rep_ro.superseded_steps, 0);
        assert!(
            rep_ro.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("CONTROL_DISABLED"))
        );

        // Exhausted retries on missing element records superseded failures + final failure
        let spec_exhaust = parse_flow_str(
            r#"
name: Retry Exhaust
---
- retry:
    maxRetries: 2
    commands:
      - assertVisible:
          text: "NeverExists123"
          timeout_ms: 1
"#,
        )
        .unwrap();
        let rep_ex = execute_flow_with_config(
            &client_ro,
            &spec_exhaust,
            &FlowRunOptions::default(),
            &cfg_fast,
        )
        .await;
        assert!(!rep_ex.ok);
        assert_eq!(rep_ex.steps.len(), 3);
        assert_eq!(rep_ex.superseded_steps, 2);
        assert_eq!(rep_ex.failed_steps, 1);

        // maxRetries > MAX_FLOW_RETRIES rejected at parse time
        let err_too_many = parse_flow_str(&format!(
            "- retry:\n    maxRetries: {}\n    commands:\n      - sleep: 1\n",
            MAX_FLOW_RETRIES + 1
        ))
        .unwrap_err();
        assert_eq!(err_too_many.code(), "INVALID_PARAMS");
    }

    #[cfg(feature = "scripting")]
    #[tokio::test]
    async fn eval_script_shares_output_interpolates_templates_and_enforces_sandbox() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = std::sync::Arc::new(crate::backend::MockAndroidBackend::new());
        let client = AndroidClient::with_backend(
            mock.clone(),
            None,
            true,
            false,
            false,
            None,
            tmp.path().to_path_buf(),
        )
        .with_skip_lineage_check_for_test(true);

        // 1. evalScript mutates output, drives while loop, interpolates ${output.foo} & {{output.foo}}
        let yaml = r#"
name: EvalScript Flow
env:
  PREFIX: "usr"
---
- evalScript: "output.foo = env.PREFIX + '_' + maestro.platform; output.count = 0; output.user = { name: 'Ada' };"
- repeat:
    while:
      true: "${output.count < 3}"
    commands:
      - evalScript: "${output.count = output.count + 1}"
- inputText: "${output.foo}|{{output.user.name}}|${output.count + 10}"
- assertVisible: "${output.count === 3 ? 'Wi-Fi' : 'MISSING'}"
"#;
        let spec = parse_flow_str(yaml).unwrap();
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "evalScript flow failed: {rep:?}");
        assert_eq!(rep.output.get("foo"), Some(&json!("usr_android")));
        assert_eq!(rep.output.get("count"), Some(&json!(3)));
        {
            let st = mock.state.lock().unwrap();
            assert_eq!(st.typed_text, "usr_android|Ada|13");
        }

        // 2. Retry recovering via evalScript-mutated state -> ok=true, junit failures=0!
        let spec_retry_ok = parse_flow_str(
            r#"
name: Retry Recovers Via EvalScript
---
- evalScript: "output.tries = 0;"
- retry:
    maxRetries: 2
    commands:
      - evalScript: "output.tries = output.tries + 1;"
      - assertVisible:
          text: "${output.tries >= 2 ? 'Wi-Fi' : 'NotReadyYet'}"
          timeout_ms: 1
"#,
        )
        .unwrap();
        let cfg_fast = FlowEngineConfig {
            retry_backoff_ms: 0,
            ..Default::default()
        };
        let rep_retry = execute_flow_with_config(
            &client,
            &spec_retry_ok,
            &FlowRunOptions::default(),
            &cfg_fast,
        )
        .await;
        assert!(rep_retry.ok, "expected retry to recover: {rep_retry:?}");
        assert_eq!(rep_retry.output.get("tries"), Some(&json!(2)));
        assert_eq!(rep_retry.superseded_steps, 1);
        assert_eq!(rep_retry.failed_steps, 0);
        let junit = flow_report_to_junit(&rep_retry);
        assert_eq!(junit.failures, 0);

        // 3. Sandbox strips eval / Function / constructor escape
        for hostile in [
            "eval('1+1')",
            "Function('return 1')()",
            "(function(){}).constructor('return 1')()",
        ] {
            let s = parse_flow_str(&format!("- evalScript: \"{hostile}\"\n")).unwrap();
            let r = execute_flow(&client, &s, &FlowRunOptions::default()).await;
            assert!(!r.ok, "hostile script `{hostile}` must fail");
            assert!(
                r.steps[0]
                    .error
                    .as_deref()
                    .is_some_and(|e| e.contains("FLOW_SCRIPT_ERROR")),
                "expected FLOW_SCRIPT_ERROR for `{hostile}`, got {:?}",
                r.steps[0]
            );
        }

        // 4. Infinite loop hits FLOW_SCRIPT_TIMEOUT
        let spec_loop = parse_flow_str("- evalScript: \"while (true) {}\"\n").unwrap();
        let cfg_short = FlowEngineConfig {
            script_timeout_ms: 40,
            ..Default::default()
        };
        let rep_to =
            execute_flow_with_config(&client, &spec_loop, &FlowRunOptions::default(), &cfg_short)
                .await;
        assert!(!rep_to.ok);
        assert!(
            rep_to.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("FLOW_SCRIPT_TIMEOUT")),
            "expected FLOW_SCRIPT_TIMEOUT: {:?}",
            rep_to.steps[0]
        );

        // 5. Oversized output hits FLOW_OUTPUT_TOO_LARGE
        let spec_big =
            parse_flow_str("- evalScript: \"output.blob = 'x'.repeat(70000);\"\n").unwrap();
        let rep_big = execute_flow(&client, &spec_big, &FlowRunOptions::default()).await;
        assert!(!rep_big.ok);
        assert!(
            rep_big.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("FLOW_OUTPUT_TOO_LARGE")),
            "expected FLOW_OUTPUT_TOO_LARGE: {:?}",
            rep_big.steps[0]
        );
    }

    #[tokio::test]
    async fn clear_state_scroll_until_visible_and_extended_wait_until_work_offline() {
        let tmp = tempfile::tempdir().unwrap();
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));

        let spec = parse_flow_str(
            r#"
appId: com.example.notes
name: Extended Maestro Commands
---
- clearState
- scrollUntilVisible:
    element: "Wi-Fi"
    direction: DOWN
    maxScrolls: 3
- extendedWaitUntil:
    visible: "Wi-Fi"
    notVisible: "DefinitelyGoneText"
    timeout: 200
"#,
        )
        .unwrap();
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "extended commands failed: {rep:?}");
        assert_eq!(rep.passed_steps, 3);

        // scrollUntilVisible on missing element hits SCROLL_TARGET_NOT_FOUND
        let spec_miss = parse_flow_str(
            r#"
name: Scroll Miss
---
- scrollUntilVisible:
    element: "NeverOnScreenXYZ"
    maxScrolls: 2
    timeout: 500
"#,
        )
        .unwrap();
        let rep_miss = execute_flow(&client, &spec_miss, &FlowRunOptions::default()).await;
        assert!(!rep_miss.ok);
        assert!(
            rep_miss.steps[0]
                .error
                .as_deref()
                .is_some_and(|e| e.contains("SCROLL_TARGET_NOT_FOUND"))
        );
    }

    #[tokio::test]
    async fn stop_app_executes_and_multi_key_yaml_and_regex_unicode_visibility_work() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("child.yaml"),
            "- assertVisible: \"${GREETING}\"\n",
        )
        .unwrap();
        let main_path = tmp.path().join("main.yaml");
        std::fs::write(
            &main_path,
            r#"
appId: com.example.notes
---
- stopApp
- tapOn: "NeverExistsButton"
  optional: true
  label: "dismiss optional dialog"
- runFlow: child.yaml
  env:
    GREETING: "Wi-Fi"
  when:
    visible: "NeverExistsCondition"
- assertVisible: "/wi-fi/"
  timeout: 100
"#,
        )
        .unwrap();

        let spec = parse_flow_file(&main_path, &FlowParseOptions::default()).unwrap();
        // Verify multi-key `tapOn` + `optional: true` and `runFlow` + `env` + `when` parsed properly
        match &spec.commands[1] {
            FlowCommand::TapOn(t) => {
                assert_eq!(t.text.as_deref(), Some("NeverExistsButton"));
                assert!(t.optional);
            }
            other => panic!("expected TapOn, got {other:?}"),
        }
        match &spec.commands[2] {
            FlowCommand::RunFlow {
                file, env, when, ..
            } => {
                assert_eq!(file.as_deref(), Some("child.yaml"));
                assert_eq!(env.get("GREETING").map(String::as_str), Some("Wi-Fi"));
                assert!(when.is_some());
            }
            other => panic!("expected RunFlow, got {other:?}"),
        }

        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));
        let rep = execute_flow(&client, &spec, &FlowRunOptions::default()).await;
        assert!(rep.ok, "flow failed: {rep:?}");
        // Step 0: stopApp -> terminate_app (must succeed!)
        // Step 1: optional tapOn -> swallowed
        // Step 2: runFlow skipped because when.visible("NeverExistsCondition") is false
        // Step 3: assertVisible "/wi-fi/" matches "Wi-Fi" via regex
        assert!(
            rep.steps
                .iter()
                .any(|s| s.name.starts_with("stopApp") && s.ok)
        );

        // Verify Unicode-normalized matching and case-insensitive `:id/` in visibility matching
        let nbsp_el = UiElement {
            element_ref: "@e1".into(),
            label: "Network\u{00A0}&\nInternet".into(),
            role: "text".into(),
            source: "ax".into(),
            bounds: agent_android_vision::BBox::new(0, 0, 200, 40),
            center: (100, 20),
            resource_id: Some("com.android.settings:id/Wifi_Row".into()),
            package: Some("com.android.settings".into()),
            clickable: true,
            enabled: true,
            confidence: None,
            focused: false,
            selected: false,
            checked: false,
        };
        let t_norm = FlowTarget {
            text: Some("Network & Internet".into()),
            id: Some("wifi_row".into()),
            ..Default::default()
        };
        assert!(
            select_matching_element(std::slice::from_ref(&nbsp_el), &t_norm, (1080, 2400))
                .unwrap()
                .is_some()
        );
        let t_regex = FlowTarget {
            text: Some("/network.*internet/".into()),
            ..Default::default()
        };
        assert!(
            select_matching_element(std::slice::from_ref(&nbsp_el), &t_regex, (1080, 2400))
                .unwrap()
                .is_some()
        );
    }

    fn make_traj_step(seq: u64, method: &str, request: Value, ok: bool) -> TrajectoryStep {
        TrajectoryStep {
            seq,
            ts_ms: 1_750_000_000_000 + seq * 100,
            ts_utc: "2026-12-25T00:00:00Z".into(),
            duration_ms: 40,
            source: "cli".into(),
            method: method.into(),
            parent_seq: None,
            control_epoch: 1,
            owner: "tester".into(),
            owner_hash: "abcd1234".into(),
            peer_pid: None,
            peer_uid: None,
            request_id: None,
            mcp_meta: None,
            request,
            ok,
            outcome: Some(if ok { "done" } else { "not_sent" }.into()),
            error_code: None,
            error_message: None,
            observation_id: None,
            pre_observation_id: None,
            post_observation_id: None,
            foreground_app: Some("com.example.shop".into()),
            flag_secure: Some(false),
            resolved_target: None,
            action_feedback: None,
            screen_changed: Some(true),
            screen_dhash_distance: Some(8),
            timing_ms: BTreeMap::new(),
            response: None,
            artifacts: Vec::new(),
        }
    }

    #[test]
    fn trajectory_compile_generates_parseable_maestro_yaml_and_quickjs_with_parameterized_secrets()
    {
        let mut tap_step = make_traj_step(
            2,
            "act",
            json!({ "action": "tap", "selector": { "text": "Sign in" } }),
            true,
        );
        tap_step.resolved_target = Some(json!({
            "resource_id": "com.example.shop:id/sign_in_btn",
            "label": "Sign in"
        }));

        let steps = vec![
            make_traj_step(
                1,
                "act",
                json!({ "action": "launch", "package": "com.example.shop" }),
                true,
            ),
            tap_step,
            make_traj_step(
                3,
                "act",
                json!({ "action": "type_text", "text": "example-user-handle" }),
                true,
            ),
            make_traj_step(4, "fill_secret", json!({ "alias": "shop_login_key" }), true),
            make_traj_step(
                5,
                "act",
                json!({ "action": "type_text", "text": "[REDACTED:PIN]" }),
                true,
            ),
            make_traj_step(6, "observe", json!({}), true),
            make_traj_step(7, "act", json!({ "action": "back" }), false),
        ];

        let opts = TrajectoryCompileOptions {
            name: Some("Shop Sign-In".into()),
            ..Default::default()
        };
        let maestro = compile_trajectory_to_maestro_yaml(&steps, None, &opts).unwrap();
        assert_eq!(maestro.format, TrajectoryCompileFormat::Maestro);
        assert_eq!(maestro.app_id.as_deref(), Some("com.example.shop"));
        assert_eq!(maestro.redacted_secrets_count, 2);
        assert!(
            maestro
                .parameters
                .contains(&"SECRET_SHOP_LOGIN_KEY".to_string())
        );
        assert!(!maestro.content.contains("[REDACTED:PIN]"));
        // Compiled Maestro YAML must parse cleanly through our own parser!
        let parsed = parse_flow_str(&maestro.content).expect("compiled YAML must parse cleanly");
        assert_eq!(parsed.app_id.as_deref(), Some("com.example.shop"));
        assert!(parsed.commands.len() >= 5);

        let quickjs = compile_trajectory_to_quickjs(&steps, None, &opts).unwrap();
        assert_eq!(quickjs.format, TrajectoryCompileFormat::QuickJs);
        assert_eq!(quickjs.redacted_secrets_count, 2);
        assert!(quickjs.content.contains("android.fillSecret"));
        assert!(!quickjs.content.contains("async "));
        assert!(!quickjs.content.contains("await "));
    }

    #[test]
    fn semantic_locator_cache_yaml_round_trip_and_invalidation() {
        let tmp = tempfile::tempdir().unwrap();
        let flow_path = tmp.path().join("checkout.yaml");
        let sidecar = SemanticLocatorCache::default_sidecar_path(&flow_path);
        assert_eq!(sidecar.file_name().unwrap(), "checkout.cache.yaml");

        let el = UiElement {
            element_ref: "@e3".into(),
            label: "Pay Now".into(),
            role: "button".into(),
            source: "ax".into(),
            bounds: BBox::new(100, 1800, 880, 120),
            center: (540, 1860),
            resource_id: Some("com.example.shop:id/pay_now".into()),
            package: Some("com.example.shop".into()),
            clickable: true,
            enabled: true,
            confidence: Some(1.0),
            focused: false,
            selected: false,
            checked: false,
        };

        let mut cache = SemanticLocatorCache {
            flow_name: Some("Checkout".into()),
            ..Default::default()
        };
        cache.upsert(SemanticLocator::from_ui_element(
            "1:tap:text=\"Pay\"",
            &el,
            (1080, 2400),
        ));
        cache.save_yaml(&sidecar).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&sidecar).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = SemanticLocatorCache::load_yaml(&sidecar).unwrap();
        assert_eq!(loaded.flow_name.as_deref(), Some("Checkout"));
        let loc = loaded.get("1:tap:text=\"Pay\"").expect("entry must load");
        assert_eq!(
            loc.resource_id.as_deref(),
            Some("com.example.shop:id/pay_now")
        );
        assert_eq!(loc.text.as_deref(), Some("Pay Now"));
        assert!(loc.relative_bbox.is_some());

        let mut mutable = loaded;
        assert_eq!(mutable.invalidate_package("com.example.shop"), 1);
        assert!(mutable.entries.is_empty());
    }

    #[tokio::test]
    async fn flow_run_heal_recovers_via_tier2_cache_tier3_fuzzy_and_never_heals_unknown_or_policy()
    {
        // Pure resolver tests: Tier 2 (cache) vs Tier 3 (fuzzy AX)
        let live_wifi = UiElement {
            element_ref: "@e2".into(),
            label: "Wi-Fi & Internet".into(),
            role: "button".into(),
            source: "ax".into(),
            bounds: BBox::new(40, 400, 1000, 120),
            center: (540, 460),
            resource_id: Some("com.android.settings:id/wifi_tile".into()),
            package: Some("com.android.settings".into()),
            clickable: true,
            enabled: true,
            confidence: Some(1.0),
            focused: false,
            selected: false,
            checked: false,
        };
        let stale_target = FlowTarget {
            text: Some("Legacy Wireless Label".into()),
            ..Default::default()
        };
        let cached = SemanticLocator::from_ui_element(
            "1:tap:text=\"Legacy Wireless Label\"",
            &live_wifi,
            (1080, 2400),
        );
        let (m2, tier2, conf2, _) = resolve_healed_element(
            std::slice::from_ref(&live_wifi),
            (1080, 2400),
            &stale_target,
            Some(&cached),
            true,
        )
        .expect("Tier 2 cache should match");
        assert_eq!(tier2, HealTier::Tier2SemanticCache);
        assert_eq!(m2.element_ref, "@e2");
        assert!(conf2 >= 0.90);

        let fuzzy_target = FlowTarget {
            text: Some("Wi-Fi Internet".into()),
            ..Default::default()
        };
        let (m3, tier3, conf3, _) = resolve_healed_element(
            std::slice::from_ref(&live_wifi),
            (1080, 2400),
            &fuzzy_target,
            None,
            true,
        )
        .expect("Tier 3 fuzzy AX should match");
        assert_eq!(tier3, HealTier::Tier3FuzzyAx);
        assert_eq!(m3.element_ref, "@e2");
        assert!(conf3 >= 0.55);

        // Safety invariant: Outcome::Unknown and EXIT_POLICY must NEVER be healable
        let unknown_err = CoreError::unknown("INPUT_TRANSPORT_ERROR", "adb dropped mid-tap");
        assert!(!is_healable_error(&unknown_err));
        let policy_err = CoreError::policy("CONTROL_DISABLED", "read-only");
        assert!(!is_healable_error(&policy_err));

        // End-to-end mock flow run with --heal: mock screen has "Bluetooth" element;
        // slightly drifted target "Bluetooth Devices" heals via Tier 3 and persists .cache.yaml!
        let tmp = tempfile::tempdir().unwrap();
        let cache_path = tmp.path().join("healed.cache.yaml");
        let client = AndroidClient::mock(true, false, false, None, Some(tmp.path()));
        let spec =
            parse_flow_str("name: Heal Test\n---\n- tapOn: \"Bluetooth Devices\"\n").unwrap();
        let cfg = FlowEngineConfig {
            heal: true,
            locator_cache_path: Some(cache_path.clone()),
            ..Default::default()
        };
        let rep = execute_flow_with_config(&client, &spec, &FlowRunOptions::default(), &cfg).await;
        assert!(rep.ok, "healed flow should succeed: {rep:?}");
        assert_eq!(rep.healed_steps, 1);
        assert_eq!(rep.divergences.len(), 1);
        assert!(rep.divergences[0].healed);
        assert_eq!(
            rep.divergences[0].resolved_tier,
            Some(HealTier::Tier3FuzzyAx)
        );
        assert!(
            cache_path.is_file(),
            "locator cache sidecar should be persisted"
        );

        // Second run with the persisted cache resolves via Tier 2!
        let rep2 = execute_flow_with_config(&client, &spec, &FlowRunOptions::default(), &cfg).await;
        assert!(rep2.ok, "second healed flow should succeed: {rep2:?}");
        assert_eq!(rep2.divergences.len(), 1);
        assert_eq!(
            rep2.divergences[0].resolved_tier,
            Some(HealTier::Tier2SemanticCache)
        );
    }
}
