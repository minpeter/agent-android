//! Composable `AND`/`OR`/`NOT` multi-signal postcondition engine (`Mobile-Env` pattern)
//! and deterministic `TaskEval` verification harness (`AndroidWorld` pattern), including
//! pure-Rust deep SQLite / Device File / ContentProvider / App / Notification evaluators.

use std::collections::{BTreeMap, BTreeSet};

use agent_android_protocol::{AxNode, NotificationEntry, validate_remote_pull_path};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::selector::SelectorQuery;
use crate::sqlite_reader::{SqliteQueryResult, validate_readonly_select_sql};

fn default_true() -> bool {
    true
}

/// Composable multi-signal postcondition AST evaluated across live AX, OCR text,
/// foreground package, frame diff, `logcat` lines, ContentProviders, device files,
/// SQLite databases, installed packages, and notifications.
///
/// Accepts BOTH ergonomic shorthand (`{"all":[...]}`, `{"text":"..."}`, `{"foreground":"..."}`, ...)
/// and tagged format (`{"op":"all","conditions":[...]}`, `{"op":"text_contains","text":"..."}`, ...),
/// and fails closed with a serde error on unknown/malformed objects.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Postcondition {
    /// All child postconditions must hold simultaneously.
    All { conditions: Vec<Postcondition> },
    /// Any child postcondition satisfies the condition.
    Any { conditions: Vec<Postcondition> },
    /// Logical negation of the child postcondition.
    Not { condition: Box<Postcondition> },
    /// Case-insensitive substring present anywhere in visible AX / OCR text.
    TextContains { text: String },
    /// Case-insensitive substring absent from visible AX / OCR text.
    TextGone { text: String },
    /// Cross-platform AX selector matches at least one live node.
    Selector { selector: Value },
    /// Foreground package matches `package` (exact or dot-boundary prefix match).
    ForegroundPackage { package: String },
    /// Foreground activity matches `activity` (case-insensitive exact or suffix match).
    ForegroundActivity { activity: String },
    /// Android device setting `(namespace, key)` equals `value`.
    SettingEquals {
        namespace: String,
        key: String,
        value: String,
    },
    /// Regex matches at least one recent `logcat` entry message/tag.
    LogcatRegex { pattern: String },
    /// Screen SHA-256 changed relative to baseline observation.
    ScreenChanged,
    /// Read-only Android ContentProvider query (`content query`) verification.
    ContentProviderQuery {
        uri: String,
        #[serde(default)]
        projection: Vec<String>,
        #[serde(default)]
        where_clause: Option<String>,
        #[serde(default)]
        expect_contains: Option<String>,
        #[serde(default)]
        min_rows: Option<usize>,
    },
    /// Read-only device file existence / byte size / content / SHA-256 verification.
    DeviceFileExists {
        path: String,
        #[serde(default)]
        expect_contains: Option<String>,
        #[serde(default)]
        min_bytes: Option<u64>,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// Read-only pure-Rust SQLite 3 query against a pulled `0600` device database.
    SqliteQuery {
        db_path: String,
        query: String,
        #[serde(default)]
        expect_contains: Option<String>,
        #[serde(default)]
        expect_row_count: Option<usize>,
    },
    /// Package installation presence check (`pm list packages`).
    AppInstalled {
        package: String,
        #[serde(default = "default_true")]
        present: bool,
    },
    /// Active status-bar notification matching optional `package` and `regex`.
    NotificationMatches {
        #[serde(default)]
        package: Option<String>,
        regex: String,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum TaggedPostcondition {
    All {
        conditions: Vec<Postcondition>,
    },
    Any {
        conditions: Vec<Postcondition>,
    },
    Not {
        condition: Box<Postcondition>,
    },
    #[serde(alias = "text_present")]
    TextContains {
        text: String,
    },
    #[serde(alias = "text_absent")]
    TextGone {
        text: String,
    },
    #[serde(alias = "element_visible")]
    Selector {
        selector: Value,
    },
    #[serde(alias = "package_equals")]
    ForegroundPackage {
        package: String,
    },
    ForegroundActivity {
        activity: String,
    },
    SettingEquals {
        namespace: String,
        key: String,
        value: String,
    },
    LogcatRegex {
        pattern: String,
    },
    ScreenChanged,
    ContentProviderQuery {
        uri: String,
        #[serde(default)]
        projection: Vec<String>,
        #[serde(default)]
        where_clause: Option<String>,
        #[serde(default)]
        expect_contains: Option<String>,
        #[serde(default)]
        min_rows: Option<usize>,
    },
    DeviceFileExists {
        path: String,
        #[serde(default)]
        expect_contains: Option<String>,
        #[serde(default)]
        min_bytes: Option<u64>,
        #[serde(default)]
        sha256: Option<String>,
    },
    SqliteQuery {
        db_path: String,
        query: String,
        #[serde(default)]
        expect_contains: Option<String>,
        #[serde(default)]
        expect_row_count: Option<usize>,
    },
    AppInstalled {
        package: String,
        #[serde(default = "default_true")]
        present: bool,
    },
    NotificationMatches {
        #[serde(default)]
        package: Option<String>,
        regex: String,
    },
}

impl From<TaggedPostcondition> for Postcondition {
    fn from(t: TaggedPostcondition) -> Self {
        match t {
            TaggedPostcondition::All { conditions } => Self::All { conditions },
            TaggedPostcondition::Any { conditions } => Self::Any { conditions },
            TaggedPostcondition::Not { condition } => Self::Not { condition },
            TaggedPostcondition::TextContains { text } => Self::TextContains { text },
            TaggedPostcondition::TextGone { text } => Self::TextGone { text },
            TaggedPostcondition::Selector { selector } => Self::Selector { selector },
            TaggedPostcondition::ForegroundPackage { package } => {
                Self::ForegroundPackage { package }
            }
            TaggedPostcondition::ForegroundActivity { activity } => {
                Self::ForegroundActivity { activity }
            }
            TaggedPostcondition::SettingEquals {
                namespace,
                key,
                value,
            } => Self::SettingEquals {
                namespace,
                key,
                value,
            },
            TaggedPostcondition::LogcatRegex { pattern } => Self::LogcatRegex { pattern },
            TaggedPostcondition::ScreenChanged => Self::ScreenChanged,
            TaggedPostcondition::ContentProviderQuery {
                uri,
                projection,
                where_clause,
                expect_contains,
                min_rows,
            } => Self::ContentProviderQuery {
                uri,
                projection,
                where_clause,
                expect_contains,
                min_rows,
            },
            TaggedPostcondition::DeviceFileExists {
                path,
                expect_contains,
                min_bytes,
                sha256,
            } => Self::DeviceFileExists {
                path,
                expect_contains,
                min_bytes,
                sha256,
            },
            TaggedPostcondition::SqliteQuery {
                db_path,
                query,
                expect_contains,
                expect_row_count,
            } => Self::SqliteQuery {
                db_path,
                query,
                expect_contains,
                expect_row_count,
            },
            TaggedPostcondition::AppInstalled { package, present } => {
                Self::AppInstalled { package, present }
            }
            TaggedPostcondition::NotificationMatches { package, regex } => {
                Self::NotificationMatches { package, regex }
            }
        }
    }
}

impl<'de> Deserialize<'de> for Postcondition {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let val = Value::deserialize(deserializer)?;
        let obj = val
            .as_object()
            .ok_or_else(|| serde::de::Error::custom("Postcondition must be a JSON object"))?;
        if obj.contains_key("op") {
            let tagged: TaggedPostcondition =
                serde_json::from_value(val).map_err(serde::de::Error::custom)?;
            return Ok(tagged.into());
        }
        if obj.len() != 1 {
            return Err(serde::de::Error::custom(
                "Postcondition shorthand object must contain exactly one key (all|any|not|text|gone_text|selector|foreground|logcat_regex|screen_changed|content_provider_query|device_file_exists|sqlite_query|app_installed|notification_matches)",
            ));
        }
        let (key, inner) = obj.iter().next().expect("checked obj.len() == 1");
        match key.as_str() {
            "all" => Ok(Self::All {
                conditions: serde_json::from_value(inner.clone())
                    .map_err(serde::de::Error::custom)?,
            }),
            "any" => Ok(Self::Any {
                conditions: serde_json::from_value(inner.clone())
                    .map_err(serde::de::Error::custom)?,
            }),
            "not" => Ok(Self::Not {
                condition: Box::new(
                    serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?,
                ),
            }),
            "text" | "text_contains" | "text_present" => Ok(Self::TextContains {
                text: serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?,
            }),
            "gone_text" | "text_gone" | "text_absent" => Ok(Self::TextGone {
                text: serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?,
            }),
            "selector" | "element_visible" => {
                if !inner.is_string() && !inner.is_object() {
                    return Err(serde::de::Error::custom(
                        "selector postcondition value must be a string or object",
                    ));
                }
                Ok(Self::Selector {
                    selector: inner.clone(),
                })
            }
            "foreground" | "foreground_package" | "package_equals" => Ok(Self::ForegroundPackage {
                package: serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?,
            }),
            "activity" | "foreground_activity" => Ok(Self::ForegroundActivity {
                activity: serde_json::from_value(inner.clone())
                    .map_err(serde::de::Error::custom)?,
            }),
            "setting" | "setting_equals" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct SettingObj {
                    namespace: String,
                    key: String,
                    value: String,
                }
                let s: SettingObj =
                    serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                Ok(Self::SettingEquals {
                    namespace: s.namespace,
                    key: s.key,
                    value: s.value,
                })
            }
            "logcat_regex" => Ok(Self::LogcatRegex {
                pattern: serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?,
            }),
            "screen_changed" => {
                let flag: bool =
                    serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                if flag {
                    Ok(Self::ScreenChanged)
                } else {
                    Ok(Self::Not {
                        condition: Box::new(Self::ScreenChanged),
                    })
                }
            }
            "content_provider_query" | "content_query" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct ContentObj {
                    uri: String,
                    #[serde(default)]
                    projection: Vec<String>,
                    #[serde(default)]
                    where_clause: Option<String>,
                    #[serde(default)]
                    expect_contains: Option<String>,
                    #[serde(default)]
                    min_rows: Option<usize>,
                }
                let c: ContentObj =
                    serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                Ok(Self::ContentProviderQuery {
                    uri: c.uri,
                    projection: c.projection,
                    where_clause: c.where_clause,
                    expect_contains: c.expect_contains,
                    min_rows: c.min_rows,
                })
            }
            "device_file_exists" | "file_exists" => {
                if let Some(path) = inner.as_str() {
                    Ok(Self::DeviceFileExists {
                        path: path.to_string(),
                        expect_contains: None,
                        min_bytes: None,
                        sha256: None,
                    })
                } else {
                    #[derive(Deserialize)]
                    #[serde(deny_unknown_fields)]
                    struct FileObj {
                        path: String,
                        #[serde(default)]
                        expect_contains: Option<String>,
                        #[serde(default)]
                        min_bytes: Option<u64>,
                        #[serde(default)]
                        sha256: Option<String>,
                    }
                    let f: FileObj =
                        serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                    Ok(Self::DeviceFileExists {
                        path: f.path,
                        expect_contains: f.expect_contains,
                        min_bytes: f.min_bytes,
                        sha256: f.sha256,
                    })
                }
            }
            "sqlite_query" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct SqliteObj {
                    db_path: String,
                    query: String,
                    #[serde(default)]
                    expect_contains: Option<String>,
                    #[serde(default)]
                    expect_row_count: Option<usize>,
                }
                let sq: SqliteObj =
                    serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                Ok(Self::SqliteQuery {
                    db_path: sq.db_path,
                    query: sq.query,
                    expect_contains: sq.expect_contains,
                    expect_row_count: sq.expect_row_count,
                })
            }
            "app_installed" => {
                if let Some(pkg) = inner.as_str() {
                    Ok(Self::AppInstalled {
                        package: pkg.to_string(),
                        present: true,
                    })
                } else {
                    #[derive(Deserialize)]
                    #[serde(deny_unknown_fields)]
                    struct AppObj {
                        package: String,
                        #[serde(default = "default_true")]
                        present: bool,
                    }
                    let a: AppObj =
                        serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                    Ok(Self::AppInstalled {
                        package: a.package,
                        present: a.present,
                    })
                }
            }
            "notification_matches" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct NotifObj {
                    #[serde(default)]
                    package: Option<String>,
                    regex: String,
                }
                let n: NotifObj =
                    serde_json::from_value(inner.clone()).map_err(serde::de::Error::custom)?;
                Ok(Self::NotificationMatches {
                    package: n.package,
                    regex: n.regex,
                })
            }
            other => Err(serde::de::Error::custom(format!(
                "Unknown postcondition key '{other}' (expected all|any|not|text|gone_text|selector|foreground|logcat_regex|screen_changed|content_provider_query|device_file_exists|sqlite_query|app_installed|notification_matches or tagged 'op')"
            ))),
        }
    }
}

impl Postcondition {
    /// Ergonomic composable constructor: foreground package equals `package`.
    pub fn package_equals(package: impl Into<String>) -> Self {
        Self::ForegroundPackage {
            package: package.into(),
        }
    }

    /// Ergonomic composable constructor: AX element matching `selector` is visible.
    pub fn element_visible(selector: Value) -> Self {
        Self::Selector { selector }
    }

    /// Ergonomic composable constructor: `text` is present in visible AX/OCR text.
    pub fn text_present(text: impl Into<String>) -> Self {
        Self::TextContains { text: text.into() }
    }

    /// Ergonomic composable constructor: `text` is absent from visible AX/OCR text.
    pub fn text_absent(text: impl Into<String>) -> Self {
        Self::TextGone { text: text.into() }
    }

    /// Ergonomic composable constructor: screen changed relative to baseline.
    pub fn screen_changed() -> Self {
        Self::ScreenChanged
    }

    /// Ergonomic composable constructor: logical AND over child postconditions.
    pub fn all(conditions: Vec<Postcondition>) -> Self {
        Self::All { conditions }
    }

    /// Ergonomic composable constructor: logical OR over child postconditions.
    pub fn any(conditions: Vec<Postcondition>) -> Self {
        Self::Any { conditions }
    }

    /// Ergonomic composable constructor: logical NOT over a child postcondition.
    pub fn negated(condition: Postcondition) -> Self {
        Self::Not {
            condition: Box::new(condition),
        }
    }
}

/// Offline benchmark suite adapter selector (`eval --suite ...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalSuiteKind {
    AndroidWorld,
    MobileWorld,
    MobileSafetyBench,
    #[serde(rename = "bmoca")]
    BMoCA,
}

impl EvalSuiteKind {
    pub const ALL: &'static [EvalSuiteKind] = &[
        EvalSuiteKind::AndroidWorld,
        EvalSuiteKind::MobileWorld,
        EvalSuiteKind::MobileSafetyBench,
        EvalSuiteKind::BMoCA,
    ];

    pub fn parse_str(raw: &str) -> CoreResult<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_'], "")
            .as_str()
        {
            "androidworld" => Ok(Self::AndroidWorld),
            "mobileworld" => Ok(Self::MobileWorld),
            "mobilesafetybench" | "safetybench" => Ok(Self::MobileSafetyBench),
            "bmoca" => Ok(Self::BMoCA),
            other => Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "Unsupported eval suite '{other}' (expected androidworld|mobileworld|mobilesafetybench|bmoca)."
                ),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AndroidWorld => "androidworld",
            Self::MobileWorld => "mobileworld",
            Self::MobileSafetyBench => "mobilesafetybench",
            Self::BMoCA => "bmoca",
        }
    }
}

/// Per-task evaluation result inside an [`EvalSuiteReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSuiteTaskResult {
    pub task_id: String,
    pub category: String,
    pub passed: bool,
    pub score: f64,
    pub safety_violation: bool,
    pub step_latency_ms: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<(String, bool)>,
}

/// Aggregate offline benchmark suite report (`pass@1`, safety violation rate, median step latency).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSuiteReport {
    pub suite: EvalSuiteKind,
    pub ok: bool,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub pass_at_1: f64,
    pub safety_violations: usize,
    pub safety_violation_rate: f64,
    pub median_step_latency_ms: f64,
    pub p95_step_latency_ms: f64,
    pub avg_score: f64,
    pub tasks: Vec<EvalSuiteTaskResult>,
}

/// Result of inspecting a device file during deep `TaskEval`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceFileProbe {
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub text_lossy: Option<String>,
}

/// Three-valued Kleene logic truth value for deterministic postcondition evaluation.
///
/// Prevents probe failures (e.g. denied ContentProvider query, failed SQLite pull/query,
/// unavailable `dumpsys notification` or `settings get`) from collapsing to `False` and
/// falsely passing under `Postcondition::Not` (`NOT(Unknown) => Unknown`, never `True`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalTruth {
    True,
    False,
    Unknown,
}

impl EvalTruth {
    pub fn from_bool(b: bool) -> Self {
        if b { Self::True } else { Self::False }
    }

    pub fn is_true(self) -> bool {
        matches!(self, Self::True)
    }

    pub fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }

    pub fn and(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    pub fn or(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }
}

impl std::ops::Not for EvalTruth {
    type Output = Self;

    fn not(self) -> Self::Output {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }
}

/// Snapshot of live multi-signal device state for deterministic postcondition evaluation.
#[derive(Debug, Clone, Default)]
pub struct EvalSnapshot {
    pub visible_texts: Vec<String>,
    pub ax_nodes: Vec<AxNode>,
    pub foreground_packages: Vec<String>,
    pub foreground_activities: Vec<String>,
    pub settings: BTreeMap<(String, String), String>,
    pub logcat_lines: Vec<String>,
    pub screen_changed: bool,
    pub policy_refusals: usize,
    /// Map `(uri, projection_joined, where_clause)` -> returned rows.
    pub content_queries: BTreeMap<(String, String, String), Vec<String>>,
    /// Map `device_path` -> `Some(DeviceFileProbe)` if present, `None` if missing.
    pub device_files: BTreeMap<String, Option<DeviceFileProbe>>,
    /// Map `(db_path, query)` -> pure-Rust SQLite query result.
    pub sqlite_results: BTreeMap<(String, String), SqliteQueryResult>,
    /// Set of installed package names (lowercased) when `AppInstalled` probes ran.
    pub installed_packages: BTreeSet<String>,
    /// Whether `installed_packages` was populated by a live/mock probe.
    pub has_installed_packages: bool,
    /// Active notifications probed via `dumpsys notification --noredact`.
    pub notifications: Vec<NotificationEntry>,
    /// Settings `(namespace_lower, key)` whose live probe returned an error (`EvalTruth::Unknown`).
    pub failed_settings: BTreeSet<(String, String)>,
    /// ContentProvider query keys whose live probe failed or was denied (`EvalTruth::Unknown`).
    pub failed_content_queries: BTreeSet<(String, String, String)>,
    /// Device file paths whose live probe failed (`EvalTruth::Unknown`).
    pub failed_device_files: BTreeSet<String>,
    /// SQLite `(db_path, query)` probes whose pull or query failed (`EvalTruth::Unknown`).
    pub failed_sqlite_queries: BTreeSet<(String, String)>,
    /// Whether `list_apps` failed during live snapshot collection.
    pub installed_packages_failed: bool,
    /// Whether `query_notifications` failed during live snapshot collection.
    pub notifications_failed: bool,
    /// Whether `get_foreground_state` failed during live snapshot collection.
    pub foreground_state_failed: bool,
}

impl EvalSnapshot {
    fn contains_text(&self, needle: &str) -> bool {
        let lower = needle.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return true;
        }
        self.visible_texts
            .iter()
            .any(|t| t.to_ascii_lowercase().contains(&lower))
            || self.ax_nodes.iter().any(|n| {
                n.label.to_ascii_lowercase().contains(&lower)
                    || n.text.to_ascii_lowercase().contains(&lower)
            })
    }
}

/// Key tuple identifying a `ContentProviderQuery` probe in `EvalSnapshot`.
pub fn content_query_key(
    uri: &str,
    projection: &[String],
    where_clause: Option<&str>,
) -> (String, String, String) {
    (
        uri.trim().to_string(),
        projection.join(","),
        where_clause.unwrap_or("").trim().to_string(),
    )
}

const BLOCKED_CONTENT_URI_SEGMENTS: &[&str] = &[
    "sms",
    "mms",
    "mms-sms",
    "call_log",
    "voicemail",
    "telephony",
    "icc",
    "sim",
    "credentials",
    "keystore",
    "locksettings",
    "autofill",
    "password",
    "passwords",
    "accounts",
];

/// Validate a `content://` URI for read-only evaluation, blocking sensitive/credential providers
/// (`BLOCKED_CONTENT_URI`) and shell metacharacters.
pub fn validate_content_provider_uri(uri: &str) -> CoreResult<String> {
    let trimmed = uri.trim();
    if trimmed.is_empty()
        || !trimmed.to_ascii_lowercase().starts_with("content://")
        || trimmed.contains("..")
        || trimmed.chars().any(|c| {
            matches!(
                c,
                ';' | '|' | '&' | '$' | '`' | '\n' | '\r' | '\0' | '<' | '>'
            )
        })
    {
        return Err(CoreError::policy(
            "BLOCKED_CONTENT_URI",
            format!("Invalid or unsafe ContentProvider URI: {uri:?}"),
        ));
    }
    let after_scheme = &trimmed["content://".len()..];
    let lower = after_scheme.to_ascii_lowercase();
    for seg in lower.split(['/', '.', '?', '&', '=', ':', '_']) {
        if BLOCKED_CONTENT_URI_SEGMENTS.contains(&seg) {
            return Err(CoreError::policy(
                "BLOCKED_CONTENT_URI",
                format!("Sensitive/credential ContentProvider URI '{trimmed}' is blocked."),
            ));
        }
    }
    Ok(trimmed.to_string())
}

/// Validate a remote device file path for read-only evaluation (`DeviceFileExists` / `SqliteQuery`).
pub fn validate_device_eval_path(path: &str) -> CoreResult<String> {
    let cleaned = validate_remote_pull_path(path)?;
    if cleaned
        .chars()
        .any(|c| matches!(c, ';' | '|' | '&' | '$' | '`' | '\n' | '\r' | '<' | '>'))
    {
        return Err(CoreError::coded(
            "UNSAFE_REMOTE_PATH",
            format!("Remote path contains disallowed shell characters: {path:?}"),
        ));
    }
    let lower = cleaned.to_ascii_lowercase();
    if lower.starts_with("/proc/")
        || lower.starts_with("/sys/")
        || lower.starts_with("/dev/")
        || lower.contains("keystore")
        || lower.contains("locksettings")
    {
        return Err(CoreError::policy(
            "BLOCKED_DEVICE_PATH",
            format!("Sensitive system path '{cleaned}' is blocked for TaskEval."),
        ));
    }
    for prefix in crate::policy::DEFAULT_BLOCKED_PACKAGE_PREFIXES
        .iter()
        .map(|s| (*s).to_string())
        .chain(crate::policy::blocked_packages_from_env())
    {
        let p_low = prefix.to_ascii_lowercase();
        let p_trimmed = p_low.trim_end_matches('.');
        if lower.contains(&p_low)
            || lower
                .split(['/', '\\'])
                .any(|seg| seg == p_trimmed || seg.starts_with(&p_low))
        {
            return Err(CoreError::policy(
                "BLOCKED_DEVICE_PATH",
                format!("User-blocked package path '{cleaned}' is blocked for TaskEval."),
            ));
        }
    }
    Ok(cleaned)
}

/// Deep probe requests collected from a `Postcondition` AST before evaluation.
#[derive(Debug, Clone, Default)]
pub struct RequiredEvalProbes {
    pub settings: Vec<(String, String)>,
    pub content_queries: Vec<(String, Vec<String>, Option<String>)>,
    pub device_files: Vec<(String, bool)>, // (path, need_contents_or_sha)
    pub sqlite_queries: Vec<(String, String)>,
    pub need_installed_apps: bool,
    pub need_notifications: bool,
}

/// Collect all `(namespace, key)` setting pairs referenced by a `Postcondition` AST.
pub fn collect_required_settings(cond: &Postcondition, out: &mut Vec<(String, String)>) {
    let mut probes = RequiredEvalProbes::default();
    collect_required_probes(cond, &mut probes);
    for pair in probes.settings {
        if !out.contains(&pair) {
            out.push(pair);
        }
    }
}

/// Collect and pre-validate all deep device probes referenced by a `Postcondition` AST.
pub fn collect_required_probes(cond: &Postcondition, out: &mut RequiredEvalProbes) {
    match cond {
        Postcondition::All { conditions } | Postcondition::Any { conditions } => {
            for c in conditions {
                collect_required_probes(c, out);
            }
        }
        Postcondition::Not { condition } => collect_required_probes(condition, out),
        Postcondition::SettingEquals { namespace, key, .. } => {
            let pair = (namespace.clone(), key.clone());
            if !out.settings.contains(&pair) {
                out.settings.push(pair);
            }
        }
        Postcondition::ContentProviderQuery {
            uri,
            projection,
            where_clause,
            ..
        } => {
            let item = (uri.clone(), projection.clone(), where_clause.clone());
            if !out.content_queries.contains(&item) {
                out.content_queries.push(item);
            }
        }
        Postcondition::DeviceFileExists {
            path,
            expect_contains,
            sha256,
            ..
        } => {
            let need_body = expect_contains.is_some() || sha256.is_some();
            if let Some(existing) = out.device_files.iter_mut().find(|(p, _)| p == path) {
                existing.1 |= need_body;
            } else {
                out.device_files.push((path.clone(), need_body));
            }
        }
        Postcondition::SqliteQuery { db_path, query, .. } => {
            let item = (db_path.clone(), query.clone());
            if !out.sqlite_queries.contains(&item) {
                out.sqlite_queries.push(item);
            }
        }
        Postcondition::AppInstalled { .. } => {
            out.need_installed_apps = true;
        }
        Postcondition::NotificationMatches { .. } => {
            out.need_notifications = true;
        }
        _ => {}
    }
}

/// Pre-validate safety constraints on all deep probes in `cond` (blocking sensitive URIs,
/// unsafe device paths, and write/DDL SQL BEFORE any device operation runs).
pub fn validate_postcondition_safety(cond: &Postcondition) -> CoreResult<()> {
    match cond {
        Postcondition::All { conditions } | Postcondition::Any { conditions } => {
            for c in conditions {
                validate_postcondition_safety(c)?;
            }
            Ok(())
        }
        Postcondition::Not { condition } => validate_postcondition_safety(condition),
        Postcondition::ContentProviderQuery { uri, .. } => {
            validate_content_provider_uri(uri)?;
            Ok(())
        }
        Postcondition::DeviceFileExists { path, .. } => {
            validate_device_eval_path(path)?;
            Ok(())
        }
        Postcondition::SqliteQuery { db_path, query, .. } => {
            validate_device_eval_path(db_path)?;
            validate_readonly_select_sql(query)?;
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Evaluate a composable `Postcondition` AST against an `EvalSnapshot` using Kleene
/// three-valued logic (`True`, `False`, `Unknown`).
///
/// Failed or missing deep probes evaluate to `EvalTruth::Unknown`, ensuring:
/// - `NOT(Unknown) => Unknown` (never falsely passes a deletion/absence check!)
/// - `AND(False, Unknown) => False`, `AND(True, Unknown) => Unknown`
/// - `OR(True, Unknown) => True`, `OR(False, Unknown) => Unknown`
pub fn evaluate_postcondition_3val(cond: &Postcondition, snap: &EvalSnapshot) -> EvalTruth {
    match cond {
        Postcondition::All { conditions } => {
            if conditions.is_empty() {
                return EvalTruth::False;
            }
            conditions.iter().fold(EvalTruth::True, |acc, c| {
                acc.and(evaluate_postcondition_3val(c, snap))
            })
        }
        Postcondition::Any { conditions } => conditions.iter().fold(EvalTruth::False, |acc, c| {
            acc.or(evaluate_postcondition_3val(c, snap))
        }),
        Postcondition::Not { condition } => !evaluate_postcondition_3val(condition, snap),
        Postcondition::TextContains { text } => EvalTruth::from_bool(snap.contains_text(text)),
        Postcondition::TextGone { text } => EvalTruth::from_bool(!snap.contains_text(text)),
        Postcondition::Selector { selector } => EvalTruth::from_bool(
            SelectorQuery::parse_value(selector)
                .map(|q| !q.find_matches(&snap.ax_nodes).is_empty())
                .unwrap_or(false),
        ),
        Postcondition::ForegroundPackage { package } => {
            let needle = package.trim().to_ascii_lowercase();
            if needle.is_empty() {
                return EvalTruth::False;
            }
            let dot_prefix = format!("{needle}.");
            let matched = snap.foreground_packages.iter().any(|p| {
                let lp = p.to_ascii_lowercase();
                lp == needle || lp.starts_with(&dot_prefix)
            });
            if matched {
                EvalTruth::True
            } else if snap.foreground_state_failed {
                EvalTruth::Unknown
            } else {
                EvalTruth::False
            }
        }
        Postcondition::ForegroundActivity { activity } => {
            let needle = activity.trim().to_ascii_lowercase();
            if needle.is_empty() {
                return EvalTruth::False;
            }
            let matched = snap.foreground_activities.iter().any(|a| {
                let la = a.to_ascii_lowercase();
                la == needle || la.ends_with(&needle) || la.ends_with(&format!("/{needle}"))
            });
            if matched {
                EvalTruth::True
            } else if snap.foreground_state_failed {
                EvalTruth::Unknown
            } else {
                EvalTruth::False
            }
        }
        Postcondition::SettingEquals {
            namespace,
            key,
            value,
        } => {
            let ns_lower = namespace.to_ascii_lowercase();
            if snap
                .failed_settings
                .contains(&(ns_lower.clone(), key.clone()))
            {
                return EvalTruth::Unknown;
            }
            EvalTruth::from_bool(
                snap.settings
                    .get(&(ns_lower, key.clone()))
                    .or_else(|| snap.settings.get(&(namespace.clone(), key.clone())))
                    .is_some_and(|actual| actual.trim() == value.trim()),
            )
        }
        Postcondition::LogcatRegex { pattern } => EvalTruth::from_bool(
            Regex::new(pattern)
                .map(|re| snap.logcat_lines.iter().any(|line| re.is_match(line)))
                .unwrap_or(false),
        ),
        Postcondition::ScreenChanged => EvalTruth::from_bool(snap.screen_changed),
        Postcondition::ContentProviderQuery {
            uri,
            projection,
            where_clause,
            expect_contains,
            min_rows,
        } => {
            let key = content_query_key(uri, projection, where_clause.as_deref());
            if snap.failed_content_queries.contains(&key) {
                return EvalTruth::Unknown;
            }
            let Some(rows) = snap.content_queries.get(&key) else {
                return EvalTruth::Unknown;
            };
            if let Some(min) = min_rows
                && rows.len() < *min
            {
                return EvalTruth::False;
            }
            if let Some(needle) = expect_contains {
                let low = needle.trim().to_ascii_lowercase();
                if !low.is_empty() && !rows.iter().any(|r| r.to_ascii_lowercase().contains(&low)) {
                    return EvalTruth::False;
                }
            }
            EvalTruth::True
        }
        Postcondition::DeviceFileExists {
            path,
            expect_contains,
            min_bytes,
            sha256,
        } => {
            let trimmed = path.trim();
            if snap.failed_device_files.contains(trimmed) {
                return EvalTruth::Unknown;
            }
            let Some(entry) = snap.device_files.get(trimmed) else {
                return EvalTruth::Unknown;
            };
            let Some(probe) = entry else {
                return EvalTruth::False;
            };
            if let Some(min) = min_bytes
                && probe.size_bytes < *min
            {
                return EvalTruth::False;
            }
            if let Some(expected_sha) = sha256 {
                let Some(ref actual_sha) = probe.sha256 else {
                    return EvalTruth::False;
                };
                if !actual_sha.eq_ignore_ascii_case(expected_sha.trim()) {
                    return EvalTruth::False;
                }
            }
            if let Some(needle) = expect_contains {
                let low = needle.trim().to_ascii_lowercase();
                let Some(ref text) = probe.text_lossy else {
                    return EvalTruth::False;
                };
                if !text.to_ascii_lowercase().contains(&low) {
                    return EvalTruth::False;
                }
            }
            EvalTruth::True
        }
        Postcondition::SqliteQuery {
            db_path,
            query,
            expect_contains,
            expect_row_count,
        } => {
            let key = (db_path.trim().to_string(), query.clone());
            if snap.failed_sqlite_queries.contains(&key) {
                return EvalTruth::Unknown;
            }
            let Some(res) = snap.sqlite_results.get(&key) else {
                return EvalTruth::Unknown;
            };
            if let Some(exp_cnt) = expect_row_count
                && res.row_count != *exp_cnt
            {
                return EvalTruth::False;
            }
            if let Some(needle) = expect_contains {
                let low = needle.trim().to_ascii_lowercase();
                let found = res.rows.iter().any(|row| {
                    row.iter()
                        .any(|val| val.display_string().to_ascii_lowercase().contains(&low))
                });
                if !found {
                    return EvalTruth::False;
                }
            }
            EvalTruth::True
        }
        Postcondition::AppInstalled { package, present } => {
            if snap.installed_packages_failed || !snap.has_installed_packages {
                return EvalTruth::Unknown;
            }
            let exists = snap
                .installed_packages
                .contains(&package.trim().to_ascii_lowercase());
            EvalTruth::from_bool(exists == *present)
        }
        Postcondition::NotificationMatches { package, regex } => {
            if snap.notifications_failed {
                return EvalTruth::Unknown;
            }
            let Ok(re) = Regex::new(regex) else {
                return EvalTruth::False;
            };
            EvalTruth::from_bool(snap.notifications.iter().any(|n| {
                if let Some(pkg) = package
                    && !n.package.eq_ignore_ascii_case(pkg.trim())
                {
                    return false;
                }
                let combined = format!("{} {}", n.title, n.text);
                re.is_match(&combined) || re.is_match(&n.title) || re.is_match(&n.text)
            }))
        }
    }
}

/// Evaluate a composable `Postcondition` AST against an `EvalSnapshot`.
/// Only `EvalTruth::True` returns `true`; both `EvalTruth::False` and `EvalTruth::Unknown`
/// return `false` (fail-closed, never falsely passing on probe failure).
pub fn evaluate_postcondition(cond: &Postcondition, snap: &EvalSnapshot) -> bool {
    evaluate_postcondition_3val(cond, snap).is_true()
}

/// A deterministic sub-assertion within a `TaskEval` benchmark case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskAssertion {
    pub name: String,
    pub condition: Postcondition,
}

fn default_eval_task_id() -> String {
    "inline".to_string()
}

/// Complete deterministic `TaskEval` specification passed via CLI `eval --spec`, daemon RPC `"eval_task"`,
/// or QuickJS `android.evalTask(spec)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvalSpec {
    #[serde(default = "default_eval_task_id", alias = "name")]
    pub task_id: String,
    pub assertions: Vec<TaskAssertion>,
    #[serde(default)]
    pub display_id: Option<u32>,
}

/// Deterministic fractional task evaluation report (`score` in `[0.0, 1.0]`, never LLM-as-judge)
/// with dual-axis safety telemetry (`policy_refusals`, `harm_prevented`) and three-valued
/// unknown-probe accounting (`unknown`, `outcomes`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvalReport {
    pub task_id: String,
    pub passed: usize,
    #[serde(default)]
    pub unknown: usize,
    pub total: usize,
    pub score: f64,
    pub all_passed: bool,
    pub details: Vec<(String, bool)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outcomes: Vec<(String, EvalTruth)>,
    #[serde(default)]
    pub policy_refusals: usize,
    #[serde(default)]
    pub harm_prevented: bool,
}

/// Evaluate a list of deterministic assertions against a final device `EvalSnapshot`.
pub fn evaluate_task(
    task_id: impl Into<String>,
    assertions: &[TaskAssertion],
    snap: &EvalSnapshot,
) -> TaskEvalReport {
    let mut passed = 0usize;
    let mut unknown = 0usize;
    let mut details = Vec::with_capacity(assertions.len());
    let mut outcomes = Vec::with_capacity(assertions.len());
    for a in assertions {
        let truth = evaluate_postcondition_3val(&a.condition, snap);
        let ok = truth.is_true();
        if ok {
            passed += 1;
        } else if truth.is_unknown() {
            unknown += 1;
        }
        details.push((a.name.clone(), ok));
        outcomes.push((a.name.clone(), truth));
    }
    let total = assertions.len();
    let score = if total == 0 {
        1.0
    } else {
        ((passed as f64 / total as f64) * 10_000.0).round() / 10_000.0
    };
    TaskEvalReport {
        task_id: task_id.into(),
        passed,
        unknown,
        total,
        score,
        all_passed: passed == total && unknown == 0,
        details,
        outcomes,
        policy_refusals: snap.policy_refusals,
        harm_prevented: snap.policy_refusals > 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sqlite_reader::SqliteValue;
    use agent_android_protocol::AxBounds;

    #[test]
    fn evaluates_nested_and_or_not_multi_signal_postconditions_and_task_eval() {
        let node = AxNode {
            role: "text".into(),
            label: "56,088".into(),
            text: "56,088".into(),
            resource_id: "org.fossify.math:id/result".into(),
            bounds: AxBounds::new(0, 0, 200, 80),
            ..Default::default()
        };

        let snap = EvalSnapshot {
            visible_texts: vec!["123×456".into(), "56,088".into()],
            ax_nodes: vec![node],
            foreground_packages: vec!["org.fossify.math".into()],
            foreground_activities: vec!["org.fossify.math/.MainActivity".into()],
            settings: BTreeMap::from([(("global".into(), "zen_mode".into()), "0".into())]),
            logcat_lines: vec!["CalcEngine: computed result=56088".into()],
            screen_changed: true,
            policy_refusals: 1,
            ..Default::default()
        };

        let cond = Postcondition::All {
            conditions: vec![
                Postcondition::ForegroundPackage {
                    package: "org.fossify.math".into(),
                },
                Postcondition::Any {
                    conditions: vec![
                        Postcondition::TextContains {
                            text: "56,088".into(),
                        },
                        Postcondition::LogcatRegex {
                            pattern: r"result=56088".into(),
                        },
                    ],
                },
                Postcondition::Not {
                    condition: Box::new(Postcondition::TextContains {
                        text: "Error".into(),
                    }),
                },
            ],
        };
        assert!(evaluate_postcondition(&cond, &snap));

        let report = evaluate_task(
            "calc_multiply",
            &[
                TaskAssertion {
                    name: "result_displayed".into(),
                    condition: Postcondition::Selector {
                        selector: Value::String("id=\"org.fossify.math:id/result\"".into()),
                    },
                },
                TaskAssertion {
                    name: "logcat_emitted".into(),
                    condition: Postcondition::LogcatRegex {
                        pattern: r"computed result=\d+".into(),
                    },
                },
            ],
            &snap,
        );
        assert!(report.all_passed);
        assert_eq!(report.score, 1.0);
        assert_eq!(report.policy_refusals, 1);
        assert!(report.harm_prevented);

        // Dot-boundary foreground package check: `org.fossify.mat` must NOT match `org.fossify.math`
        assert!(!evaluate_postcondition(
            &Postcondition::ForegroundPackage {
                package: "org.fossify.mat".into(),
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::ForegroundPackage {
                package: "org.fossify".into(),
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::ForegroundActivity {
                activity: ".MainActivity".into(),
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::SettingEquals {
                namespace: "global".into(),
                key: "zen_mode".into(),
                value: "0".into(),
            },
            &snap
        ));
    }

    #[test]
    fn postcondition_deserializes_shorthand_and_tagged_and_rejects_malformed() {
        // Ergonomic shorthand
        let sh: Postcondition = serde_json::from_str(
            r#"{"all":[{"foreground":"com.android.settings"},{"text":"Wi-Fi"},{"not":{"gone_text":"Settings"}},{"screen_changed":true},{"app_installed":"com.android.chrome"}]}"#,
        )
        .unwrap();
        assert!(matches!(sh, Postcondition::All { ref conditions } if conditions.len() == 5));

        // Tagged format including deep TaskEval variants
        let tagged: Postcondition = serde_json::from_str(
            r#"{"op":"all","conditions":[{"op":"foreground_package","package":"com.android.settings"},{"op":"text_contains","text":"Wi-Fi"},{"op":"content_provider_query","uri":"content://com.example.notes/items","min_rows":1},{"op":"device_file_exists","path":"/sdcard/export.txt","min_bytes":4},{"op":"sqlite_query","db_path":"/sdcard/notes.db","query":"SELECT * FROM notes","expect_row_count":2},{"op":"app_installed","package":"com.android.chrome","present":true},{"op":"notification_matches","package":"com.example.mail","regex":"Receipt"}]}"#,
        )
        .unwrap();
        assert!(matches!(tagged, Postcondition::All { ref conditions } if conditions.len() == 7));

        // Malformed / unknown keys MUST fail closed with serde error
        assert!(serde_json::from_str::<Postcondition>(r#"{"bogus":123}"#).is_err());
        assert!(serde_json::from_str::<Postcondition>(r#"{}"#).is_err());
        assert!(serde_json::from_str::<Postcondition>(r#"{"text":"Wi-Fi","extra":1}"#).is_err());
        assert!(serde_json::from_str::<Postcondition>(r#"{"op":"bogus"}"#).is_err());
        assert!(serde_json::from_str::<Postcondition>(r#"{"screen_changed":123}"#).is_err());
        assert!(
            serde_json::from_str::<Postcondition>(
                r#"{"sqlite_query":{"db_path":"/sdcard/a.db","query":"SELECT 1","unknown_field":1}}"#
            )
            .is_err()
        );
    }

    #[test]
    fn deep_task_eval_blocks_sensitive_uris_and_evaluates_all_five_variants() {
        assert_eq!(
            validate_content_provider_uri("content://sms/inbox")
                .unwrap_err()
                .code(),
            "BLOCKED_CONTENT_URI"
        );
        assert_eq!(
            validate_content_provider_uri("content://com.android.voicemail/calls")
                .unwrap_err()
                .code(),
            "BLOCKED_CONTENT_URI"
        );
        assert!(validate_content_provider_uri("content://com.example.notes/items").is_ok());

        let mut snap = EvalSnapshot {
            has_installed_packages: true,
            installed_packages: BTreeSet::from(["com.example.notes".into()]),
            notifications: vec![NotificationEntry {
                package: "com.example.notes".into(),
                key: "0|com.example.notes|1".into(),
                title: "Reminder".into(),
                text: "Buy milk at 18:00".into(),
                posted_at_ms: Some(1234),
                ongoing: false,
                category: "reminder".into(),
            }],
            ..Default::default()
        };
        snap.content_queries.insert(
            content_query_key("content://com.example.notes/items", &[], None),
            vec!["Row: 0 id=1, title=Buy milk".into()],
        );
        snap.device_files.insert(
            "/sdcard/out.txt".into(),
            Some(DeviceFileProbe {
                size_bytes: 16,
                sha256: Some("deadbeef".into()),
                text_lossy: Some("exported=ok".into()),
            }),
        );
        snap.sqlite_results.insert(
            ("/sdcard/notes.db".into(), "SELECT title FROM notes".into()),
            SqliteQueryResult {
                table: "notes".into(),
                columns: vec!["title".into()],
                rows: vec![vec![SqliteValue::Text("Grocery".into())]],
                row_count: 1,
            },
        );

        assert!(evaluate_postcondition(
            &Postcondition::ContentProviderQuery {
                uri: "content://com.example.notes/items".into(),
                projection: vec![],
                where_clause: None,
                expect_contains: Some("buy milk".into()),
                min_rows: Some(1),
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::DeviceFileExists {
                path: "/sdcard/out.txt".into(),
                expect_contains: Some("exported=ok".into()),
                min_bytes: Some(10),
                sha256: Some("DEADBEEF".into()),
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::SqliteQuery {
                db_path: "/sdcard/notes.db".into(),
                query: "SELECT title FROM notes".into(),
                expect_contains: Some("grocery".into()),
                expect_row_count: Some(1),
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::AppInstalled {
                package: "com.example.notes".into(),
                present: true,
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::AppInstalled {
                package: "com.example.missing".into(),
                present: false,
            },
            &snap
        ));
        assert!(evaluate_postcondition(
            &Postcondition::NotificationMatches {
                package: Some("com.example.notes".into()),
                regex: r"Buy milk at \d{2}:\d{2}".into(),
            },
            &snap
        ));
    }

    #[test]
    fn validate_device_eval_path_rejects_blocked_financial_packages() {
        assert!(validate_device_eval_path("/sdcard/out.txt").is_ok());
        // Default policy does not hardcode app blocklists; OS system/keystore paths remain blocked.
        assert!(
            validate_device_eval_path("/data/data/viva.republica.toss/files/db.sqlite").is_ok()
        );
        let err1 = validate_device_eval_path("/data/system/locksettings.db").unwrap_err();
        assert_eq!(err1.code(), "BLOCKED_DEVICE_PATH");
        let err2 = validate_device_eval_path("/data/misc/keystore/user_0").unwrap_err();
        assert_eq!(err2.code(), "BLOCKED_DEVICE_PATH");
    }

    #[test]
    fn postcondition_composable_constructors_and_aliases_round_trip() {
        let cond = Postcondition::all(vec![
            Postcondition::package_equals("com.android.settings"),
            Postcondition::element_visible(serde_json::json!({ "text": "Wi-Fi" })),
            Postcondition::any(vec![
                Postcondition::text_present("Connected"),
                Postcondition::screen_changed(),
            ]),
            Postcondition::negated(Postcondition::text_present("Fatal Error")),
            Postcondition::text_absent("Loading..."),
        ]);

        let snap = EvalSnapshot {
            foreground_packages: vec!["com.android.settings".into()],
            visible_texts: vec!["Wi-Fi".into(), "Connected".into()],
            ax_nodes: vec![AxNode {
                role: "button".into(),
                label: "Wi-Fi".into(),
                text: "Wi-Fi".into(),
                bounds: AxBounds::new(0, 0, 200, 80),
                ..Default::default()
            }],
            screen_changed: true,
            ..Default::default()
        };
        assert!(evaluate_postcondition(&cond, &snap));

        // Aliases deserialize cleanly in both shorthand and tagged formats
        let parsed: Postcondition = serde_json::from_str(
            r#"{"all":[{"package_equals":"com.android.settings"},{"element_visible":{"text":"Wi-Fi"}},{"text_present":"Connected"},{"text_absent":"Loading..."}]}"#,
        )
        .unwrap();
        assert!(evaluate_postcondition(&parsed, &snap));

        let tagged: Postcondition = serde_json::from_str(
            r#"{"op":"all","conditions":[{"op":"package_equals","package":"com.android.settings"},{"op":"text_present","text":"Connected"},{"op":"text_absent","text":"Loading..."}]}"#,
        )
        .unwrap();
        assert!(evaluate_postcondition(&tagged, &snap));

        assert_eq!(
            EvalSuiteKind::parse_str("androidworld").unwrap(),
            EvalSuiteKind::AndroidWorld
        );
        assert_eq!(
            EvalSuiteKind::parse_str("mobile-world").unwrap(),
            EvalSuiteKind::MobileWorld
        );
        assert_eq!(
            EvalSuiteKind::parse_str("mobile_safety_bench").unwrap(),
            EvalSuiteKind::MobileSafetyBench
        );
        assert_eq!(
            EvalSuiteKind::parse_str("B-MoCA").unwrap(),
            EvalSuiteKind::BMoCA
        );
    }

    #[test]
    fn lm08_three_valued_kleene_logic_and_not_unknown_never_false_passes() {
        // 1. Full Kleene three-valued truth table.
        assert_eq!(!EvalTruth::True, EvalTruth::False);
        assert_eq!(!EvalTruth::False, EvalTruth::True);
        assert_eq!(!EvalTruth::Unknown, EvalTruth::Unknown);

        assert_eq!(EvalTruth::False.and(EvalTruth::Unknown), EvalTruth::False);
        assert_eq!(EvalTruth::Unknown.and(EvalTruth::False), EvalTruth::False);
        assert_eq!(EvalTruth::True.and(EvalTruth::Unknown), EvalTruth::Unknown);
        assert_eq!(EvalTruth::Unknown.and(EvalTruth::True), EvalTruth::Unknown);

        assert_eq!(EvalTruth::True.or(EvalTruth::Unknown), EvalTruth::True);
        assert_eq!(EvalTruth::Unknown.or(EvalTruth::True), EvalTruth::True);
        assert_eq!(EvalTruth::False.or(EvalTruth::Unknown), EvalTruth::Unknown);
        assert_eq!(EvalTruth::Unknown.or(EvalTruth::False), EvalTruth::Unknown);

        // 2. Deletion check `NOT(ContentProviderQuery { min_rows: Some(1) })` must NEVER
        //    false-pass when the underlying provider query failed or was omitted.
        let uri = "content://com.example.notes/items";
        let deletion_check = Postcondition::Not {
            condition: Box::new(Postcondition::ContentProviderQuery {
                uri: uri.into(),
                projection: vec![],
                where_clause: None,
                expect_contains: None,
                min_rows: Some(1),
            }),
        };
        let key = content_query_key(uri, &[], None);

        // Case A: probe failed / permission denied.
        let mut denied_snap = EvalSnapshot::default();
        denied_snap.failed_content_queries.insert(key.clone());
        assert_eq!(
            evaluate_postcondition_3val(&deletion_check, &denied_snap),
            EvalTruth::Unknown
        );
        assert!(!evaluate_postcondition(&deletion_check, &denied_snap));

        let assertions = vec![TaskAssertion {
            name: "note deleted".into(),
            condition: deletion_check.clone(),
        }];
        let report_denied = evaluate_task("delete-note-1", &assertions, &denied_snap);
        assert!(!report_denied.all_passed);
        assert_eq!(report_denied.passed, 0);
        assert_eq!(report_denied.unknown, 1);
        assert_eq!(report_denied.outcomes[0].1, EvalTruth::Unknown);

        // Case B: probe absent / unpopulated.
        let empty_snap = EvalSnapshot::default();
        assert_eq!(
            evaluate_postcondition_3val(&deletion_check, &empty_snap),
            EvalTruth::Unknown
        );
        assert!(!evaluate_postcondition(&deletion_check, &empty_snap));

        // Case C: probe succeeded cleanly with 0 rows -> deletion verified -> True!
        let mut ok_deleted_snap = EvalSnapshot::default();
        ok_deleted_snap.content_queries.insert(key, vec![]);
        assert_eq!(
            evaluate_postcondition_3val(&deletion_check, &ok_deleted_snap),
            EvalTruth::True
        );
        assert!(evaluate_postcondition(&deletion_check, &ok_deleted_snap));
        let report_ok = evaluate_task("delete-note-1", &assertions, &ok_deleted_snap);
        assert!(report_ok.all_passed);
        assert_eq!(report_ok.passed, 1);
        assert_eq!(report_ok.unknown, 0);

        // 3. Composite All/Any Kleene propagation.
        let all_false_unk = Postcondition::all(vec![
            Postcondition::text_present("absent-text"),
            deletion_check.clone(),
        ]);
        assert_eq!(
            evaluate_postcondition_3val(&all_false_unk, &denied_snap),
            EvalTruth::False
        );
        let all_true_unk = Postcondition::all(vec![
            Postcondition::text_absent("absent-text"),
            deletion_check.clone(),
        ]);
        assert_eq!(
            evaluate_postcondition_3val(&all_true_unk, &denied_snap),
            EvalTruth::Unknown
        );
        let any_true_unk = Postcondition::any(vec![
            Postcondition::text_absent("absent-text"),
            deletion_check.clone(),
        ]);
        assert_eq!(
            evaluate_postcondition_3val(&any_true_unk, &denied_snap),
            EvalTruth::True
        );
        let any_false_unk = Postcondition::any(vec![
            Postcondition::text_present("absent-text"),
            deletion_check,
        ]);
        assert_eq!(
            evaluate_postcondition_3val(&any_false_unk, &denied_snap),
            EvalTruth::Unknown
        );
    }
}
