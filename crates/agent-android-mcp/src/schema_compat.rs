//! Four-layer MCP JSON Schema compiler, target profiles, catalog validator, and runtime argument validator.
//!
//! Architecture (`tool-schema-design`):
//! 1. **Semantic source contract**: canonical Draft 2020-12 JSON Schema emitted by `schemas.rs`
//!    (object root, honest `required`, explicit non-null optionality, closed objects, no bare booleans).
//! 2. **Target profile** ([`SchemaProfile`] + [`TargetProfileSpec`]): versioned provider/API surface
//!    (`strict_mcp`, `openai`, `anthropic`, `gemini`, `deepseek`, `openapi`).
//! 3. **Wire schema compiler** ([`compile_schema_for_profile`]): lowers the semantic source schema for
//!    one target and returns structured [`SchemaDiagnostic`] entries (`exact`/`reversible`/`lossy`/
//!    `unsupported`, `distinction_lost`, zero silent drops) plus the declared [`Decoder`].
//! 4. **Runtime decoder & validator** ([`decode_arguments_for_schema`], [`validate_arguments_against_source`]):
//!    reverses reversible transport encodings (e.g., OpenAI strict `null` sentinel -> missing) and
//!    validates every tool call against the semantic source contract before execution.

use std::collections::{BTreeMap, BTreeSet};

use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::schemas::McpToolDefinition;

/// Compiled regex DFA size limit (bytes) for ReDoS-safe `pattern` checks (C33).
const REGEX_SIZE_LIMIT_BYTES: usize = 256 * 1024;

/// Host compaction guard threshold (`openai/codex` progressive compaction default; C34).
pub const CODEX_COMPACTION_THRESHOLD_BYTES: usize = 5_000;
/// Catalog-wide `tools/list` serialized byte ceiling for the full 41-tool profile (C35).
pub const CATALOG_BUDGET_BYTES_FULL: usize = 120_000;
/// Catalog-wide `tools/list` serialized byte ceiling for the 5-tool compact profile (C35).
pub const CATALOG_BUDGET_BYTES_COMPACT: usize = 20_000;
/// Maximum allowed schema nesting depth before failing closed (C33).
pub const MAX_SCHEMA_DEPTH: usize = 32;
/// Maximum length of echoed untrusted argument values in validation errors (C30).
pub const MAX_ERROR_ECHO_CHARS: usize = 40;

const OPENAI_SUPPORTED_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
];

const ANTHROPIC_SUPPORTED_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

const DEEPSEEK_SUPPORTED_FORMATS: &[&str] = &["email", "hostname", "ipv4", "ipv6", "uuid"];

/// Target LLM / gateway JSON Schema dialect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaProfile {
    StrictMcp,
    #[default]
    Gemini,
    OpenAi,
    Anthropic,
    DeepSeek,
    OpenApi,
}

/// Pinned metadata describing a target profile (Layer 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetProfileSpec {
    pub profile: SchemaProfile,
    pub target_id: &'static str,
    pub api_surface: &'static str,
    pub evidence_level: &'static str,
    pub verified_at: &'static str,
}

impl SchemaProfile {
    /// All supported wire schema target profiles.
    pub const ALL: [SchemaProfile; 6] = [
        Self::StrictMcp,
        Self::OpenAi,
        Self::Anthropic,
        Self::Gemini,
        Self::DeepSeek,
        Self::OpenApi,
    ];

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "strict_mcp" | "mcp" => Ok(Self::StrictMcp),
            "gemini" => Ok(Self::Gemini),
            "openai" | "openai_strict" => Ok(Self::OpenAi),
            "anthropic" | "anthropic_strict" | "claude" => Ok(Self::Anthropic),
            "deepseek" | "deepseek_strict" => Ok(Self::DeepSeek),
            "openapi" => Ok(Self::OpenApi),
            other => Err(format!(
                "unsupported schema profile '{other}' (expected strict_mcp, openai, anthropic, gemini, deepseek, or openapi)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictMcp => "strict_mcp",
            Self::Gemini => "gemini",
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::DeepSeek => "deepseek",
            Self::OpenApi => "openapi",
        }
    }

    /// Return the pinned versioned target profile specification.
    pub const fn spec(self) -> TargetProfileSpec {
        match self {
            Self::StrictMcp => TargetProfileSpec {
                profile: self,
                target_id: "mcp.2026-07-28.inputSchema",
                api_surface: "MCP tools/list Draft 2020-12 inputSchema",
                evidence_level: "documented",
                verified_at: "2026-12-22",
            },
            Self::OpenAi => TargetProfileSpec {
                profile: self,
                target_id: "openai.responses.function.strict",
                api_surface: "OpenAI Responses / Chat Completions strict function tools",
                evidence_level: "documented",
                verified_at: "2026-12-22",
            },
            Self::Anthropic => TargetProfileSpec {
                profile: self,
                target_id: "anthropic.messages.tool.strict.raw",
                api_surface: "Anthropic Messages API strict tool input_schema",
                evidence_level: "documented",
                verified_at: "2026-12-22",
            },
            Self::Gemini => TargetProfileSpec {
                profile: self,
                target_id: "gemini.generateContent.function.parameters",
                api_surface: "Gemini generateContent typed FunctionDeclaration.parameters",
                evidence_level: "documented",
                verified_at: "2026-12-22",
            },
            Self::DeepSeek => TargetProfileSpec {
                profile: self,
                target_id: "deepseek.beta.chat.function.strict",
                api_surface: "DeepSeek Chat Completions function calling (OpenAI-compatible)",
                evidence_level: "live-tested",
                verified_at: "2026-12-22",
            },
            Self::OpenApi => TargetProfileSpec {
                profile: self,
                target_id: "openapi.3.0.schema",
                api_surface: "OpenAPI 3.0 schema subset",
                evidence_level: "documented",
                verified_at: "2026-12-22",
            },
        }
    }
}

/// Semantic fidelity classification for a compiler transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fidelity {
    Exact,
    Reversible,
    Lossy,
    Unsupported,
}

/// Where a constraint is enforced after compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Enforcement {
    Grammar,
    Runtime,
    Descriptive,
    None,
}

/// Transport decoder required to recover semantic source input from wire arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Decoder {
    Identity,
    NullSentinelToMissing,
    None,
}

/// Structured compiler diagnostic emitted for every non-exact transform or rejection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaDiagnostic {
    pub path: String,
    pub code: String,
    pub fidelity: Fidelity,
    pub enforcement: Enforcement,
    pub distinction_lost: bool,
    pub message: String,
    pub action: String,
}

/// Output of Layer-3 wire schema compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompileResult {
    pub target_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wire_schema: Option<Value>,
    pub decoder: Decoder,
    pub diagnostics: Vec<SchemaDiagnostic>,
}

impl CompileResult {
    pub fn has_distinction_loss(&self) -> bool {
        self.diagnostics.iter().any(|d| d.distinction_lost)
    }

    pub fn is_unsupported(&self) -> bool {
        self.wire_schema.is_none()
            || self
                .diagnostics
                .iter()
                .any(|d| d.fidelity == Fidelity::Unsupported)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SchemaViolation {
    pub tool_name: String,
    pub json_path: String,
    pub code: String,
    pub detail: String,
}

/// Structured validation failure returned by Layer-4 runtime argument validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArgumentValidationError {
    pub code: String,
    pub path: String,
    pub message: String,
    pub retryable: bool,
    pub retry_hint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_values: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub did_you_mean: Option<String>,
}

impl ArgumentValidationError {
    pub fn to_details_json(&self) -> Value {
        let mut details = Map::new();
        details.insert("path".into(), Value::String(self.path.clone()));
        details.insert("retryable".into(), Value::Bool(self.retryable));
        details.insert("retry_hint".into(), Value::String(self.retry_hint.clone()));
        if let Some(ref allowed) = self.allowed_values {
            details.insert("allowed_values".into(), json!(allowed));
        }
        if let Some(ref suggestion) = self.did_you_mean {
            details.insert("did_you_mean".into(), Value::String(suggestion.clone()));
        }
        Value::Object(details)
    }
}

/// Validate a tool name against the portable `^[a-zA-Z0-9_-]{1,64}$` contract (§1.5).
pub fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Recursively sort all JSON object keys for canonical, prompt-cache-stable serialization (C35).
pub fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), canonicalize_json(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Serialize any JSON value as compact single-line canonical JSON (deterministic key order).
pub fn canonical_json_string(value: &Value) -> String {
    serde_json::to_string(&canonicalize_json(value)).unwrap_or_else(|_| "{}".into())
}

/// Compute a full-definition SHA-256 fingerprint over `name`, `title`, `description`,
/// `inputSchema`, `annotations`, and `execution` (C32 rug-pull pinning).
pub fn canonical_tool_definition_hash(tool: &McpToolDefinition) -> String {
    let val = serde_json::to_value(tool).unwrap_or(Value::Null);
    let canonical = canonical_json_string(&val);
    let digest = Sha256::digest(canonical.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Strip ANSI escapes, ASCII control chars, zero-width & Unicode bidi control sequences,
/// and truncate to `max_chars` (C30, `authoring.md`).
pub fn sanitize_error_snippet(raw: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_chars));
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        // Strip ANSI CSI / OSC escape sequences starting with ESC (0x1B).
        if ch == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            }
            continue;
        }
        if is_control_or_bidi(ch) {
            continue;
        }
        if cleaned.chars().count() >= max_chars {
            cleaned.push_str("...");
            break;
        }
        cleaned.push(ch);
    }
    cleaned
}

fn is_control_or_bidi(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch as u32,
            0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
        )
}

/// Compile a semantic source schema for `profile`, returning the wire schema, required decoder,
/// and structured diagnostics for every transform or fail-closed rejection.
pub fn compile_schema_for_profile(source_schema: &Value, profile: SchemaProfile) -> CompileResult {
    let target_id = profile.spec().target_id.to_string();
    let mut diagnostics = Vec::new();
    let mut decoder = Decoder::Identity;

    // Root-level safety & structural invariants.
    let Some(root_map) = source_schema.as_object() else {
        diagnostics.push(SchemaDiagnostic {
            path: "$".into(),
            code: "ROOT_NOT_OBJECT".into(),
            fidelity: Fidelity::Unsupported,
            enforcement: Enforcement::None,
            distinction_lost: true,
            message: "Tool inputSchema root must be a JSON object schema.".into(),
            action: "reject".into(),
        });
        return CompileResult {
            target_id,
            wire_schema: None,
            decoder: Decoder::None,
            diagnostics,
        };
    };

    for union_kw in ["anyOf", "oneOf"] {
        if root_map.contains_key(union_kw) {
            diagnostics.push(SchemaDiagnostic {
                path: format!("$.{union_kw}"),
                code: "ROOT_UNION_UNSUPPORTED".into(),
                fidelity: Fidelity::Unsupported,
                enforcement: Enforcement::None,
                distinction_lost: true,
                message: format!(
                    "Root-level '{union_kw}' is rejected for portable tool input schemas (C14)."
                ),
                action: "reject".into(),
            });
            return CompileResult {
                target_id,
                wire_schema: None,
                decoder: Decoder::None,
                diagnostics,
            };
        }
    }

    let defs = collect_definitions(source_schema);
    let mut blocked = false;
    let compiled = compile_node(
        source_schema,
        "$",
        &defs,
        profile,
        0,
        true,
        &mut decoder,
        &mut diagnostics,
        &mut blocked,
    );

    if blocked || diagnostics.iter().any(|d| d.distinction_lost) {
        return CompileResult {
            target_id,
            wire_schema: None,
            decoder: Decoder::None,
            diagnostics,
        };
    }

    let mut normalized = canonicalize_json(&compiled);
    if profile != SchemaProfile::StrictMcp {
        if let Value::Object(ref mut obj) = normalized {
            obj.remove("$schema");
            obj.remove("$defs");
            obj.remove("definitions");
            obj.remove("title");
        }
    }

    // OpenAI strict mode duplicates every optional property into `required` and wraps its type as
    // `["T", "null"]`, roughly doubling byte size for wide nested step objects (such as
    // `android_batch.steps[*]`). If that expansion pushes a tool over the 5KB Codex compaction
    // budget, compact wide nested array-item objects on the OpenAI wire schema while retaining the
    // full closed source schema for Layer-4 runtime validation and preserving Decoder null-sentinels.
    if profile == SchemaProfile::OpenAi
        && canonical_json_string(&normalized).len() > CODEX_COMPACTION_THRESHOLD_BYTES
    {
        compact_oversized_openai_array_items(&mut normalized, "$", &mut diagnostics);
        normalized = canonicalize_json(&normalized);
    }

    CompileResult {
        target_id,
        wire_schema: Some(normalized),
        decoder,
        diagnostics,
    }
}

fn compact_oversized_openai_array_items(
    node: &mut Value,
    path: &str,
    diagnostics: &mut Vec<SchemaDiagnostic>,
) {
    let Some(obj) = node.as_object_mut() else {
        return;
    };
    if let Some(Value::Object(props)) = obj.get_mut("properties") {
        for (prop_name, prop_val) in props.iter_mut() {
            let prop_path = format!("{path}.properties.{prop_name}");
            if let Some(prop_obj) = prop_val.as_object_mut() {
                let is_array = match prop_obj.get("type") {
                    Some(Value::String(t)) => t == "array",
                    Some(Value::Array(ts)) => ts.iter().any(|t| t.as_str() == Some("array")),
                    _ => false,
                };
                if is_array
                    && let Some(items_obj) = prop_obj.get("items").and_then(Value::as_object)
                    && items_obj.get("type").and_then(Value::as_str) == Some("object")
                    && let Some(item_props) = items_obj.get("properties").and_then(Value::as_object)
                    && item_props.len() >= 32
                {
                    let prop_count = item_props.len();
                    let desc = items_obj
                        .get("description")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| {
                            "Step object validated against the full closed schema at runtime."
                                .to_owned()
                        });
                    prop_obj.insert(
                        "items".into(),
                        json!({
                            "type": "object",
                            "description": desc
                        }),
                    );
                    diagnostics.push(SchemaDiagnostic {
                        path: format!("{prop_path}.items"),
                        code: "NESTED_OBJECT_COMPACTED_FOR_BUDGET".into(),
                        fidelity: Fidelity::Lossy,
                        enforcement: Enforcement::Runtime,
                        distinction_lost: false,
                        message: format!(
                            "Compacted wide OpenAI strict array-item object ({prop_count} properties) to stay under the {CODEX_COMPACTION_THRESHOLD_BYTES}-byte host compaction budget (C34); full closed object is enforced at runtime."
                        ),
                        action: "validate_at_runtime".into(),
                    });
                    continue;
                }
            }
            compact_oversized_openai_array_items(prop_val, &prop_path, diagnostics);
        }
    }
}

/// Normalize a canonical semantic source JSON Schema for `profile`.
///
/// Convenience wrapper over [`compile_schema_for_profile`] preserving the legacy signature.
pub fn normalize_schema_for_profile(schema: &Value, profile: SchemaProfile) -> Value {
    let res = compile_schema_for_profile(schema, profile);
    res.wire_schema.unwrap_or_else(|| canonicalize_json(schema))
}

fn collect_definitions(root: &Value) -> BTreeMap<String, Value> {
    let mut defs = BTreeMap::new();
    if let Value::Object(map) = root {
        for container in ["$defs", "definitions"] {
            if let Some(Value::Object(entries)) = map.get(container) {
                for (k, v) in entries {
                    defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    defs
}

fn is_external_uri(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || (!lower.is_empty() && !lower.starts_with('#'))
}

#[allow(clippy::too_many_arguments)]
fn compile_node(
    node: &Value,
    path: &str,
    defs: &BTreeMap<String, Value>,
    profile: SchemaProfile,
    depth: usize,
    is_root: bool,
    decoder: &mut Decoder,
    diagnostics: &mut Vec<SchemaDiagnostic>,
    blocked: &mut bool,
) -> Value {
    if depth > MAX_SCHEMA_DEPTH {
        diagnostics.push(SchemaDiagnostic {
            path: path.into(),
            code: "MAX_DEPTH_EXCEEDED".into(),
            fidelity: Fidelity::Unsupported,
            enforcement: Enforcement::None,
            distinction_lost: true,
            message: format!("Schema nesting depth exceeded limit ({MAX_SCHEMA_DEPTH}) (C33)."),
            action: "reject".into(),
        });
        *blocked = true;
        return Value::Null;
    }

    match node {
        Value::Bool(b) => {
            diagnostics.push(SchemaDiagnostic {
                path: path.into(),
                code: "BOOLEAN_SCHEMA_UNSUPPORTED".into(),
                fidelity: Fidelity::Unsupported,
                enforcement: Enforcement::None,
                distinction_lost: true,
                message: format!("Bare boolean JSON Schema '{b}' is forbidden across targets."),
                action: "reject".into(),
            });
            *blocked = true;
            Value::Null
        }
        Value::Object(map) => {
            // Forbid external $id / $ref URIs (C19, C33).
            if let Some(Value::String(id_str)) = map.get("$id")
                && is_external_uri(id_str)
            {
                diagnostics.push(SchemaDiagnostic {
                    path: format!("{path}.$id"),
                    code: "EXTERNAL_ID_FORBIDDEN".into(),
                    fidelity: Fidelity::Unsupported,
                    enforcement: Enforcement::None,
                    distinction_lost: true,
                    message: format!(
                        "External $id URI '{}' is forbidden (C33).",
                        sanitize_error_snippet(id_str, 40)
                    ),
                    action: "reject".into(),
                });
                *blocked = true;
                return Value::Null;
            }
            if let Some(Value::String(ref_str)) = map.get("$ref") {
                if is_external_uri(ref_str) {
                    diagnostics.push(SchemaDiagnostic {
                        path: format!("{path}.$ref"),
                        code: "EXTERNAL_REF_FORBIDDEN".into(),
                        fidelity: Fidelity::Unsupported,
                        enforcement: Enforcement::None,
                        distinction_lost: true,
                        message: format!(
                            "External $ref URI '{}' is forbidden; inline local definitions instead (C19/C33).",
                            sanitize_error_snippet(ref_str, 40)
                        ),
                        action: "reject".into(),
                    });
                    *blocked = true;
                    return Value::Null;
                }
                if let Some(key) = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"))
                    && let Some(target) = defs.get(key)
                {
                    let mut inlined = compile_node(
                        target,
                        path,
                        defs,
                        profile,
                        depth + 1,
                        is_root,
                        decoder,
                        diagnostics,
                        blocked,
                    );
                    if let Value::Object(ref mut out) = inlined
                        && let Some(desc) = map.get("description")
                    {
                        out.insert("description".into(), desc.clone());
                    }
                    return inlined;
                }
                diagnostics.push(SchemaDiagnostic {
                    path: format!("{path}.$ref"),
                    code: "UNRESOLVED_REF".into(),
                    fidelity: Fidelity::Unsupported,
                    enforcement: Enforcement::None,
                    distinction_lost: true,
                    message: format!(
                        "Unresolved local $ref '{}'.",
                        sanitize_error_snippet(ref_str, 40)
                    ),
                    action: "reject".into(),
                });
                *blocked = true;
                return Value::Null;
            }

            // Handle combiners (oneOf / anyOf / allOf).
            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                for combiner in ["oneOf", "anyOf", "allOf"] {
                    if let Some(Value::Array(variants)) = map.get(combiner) {
                        let non_null: Vec<&Value> =
                            variants.iter().filter(|v| !is_null_schema(v)).collect();
                        let had_null = non_null.len() < variants.len();
                        diagnostics.push(SchemaDiagnostic {
                            path: format!("{path}.{combiner}"),
                            code: "COMBINER_COLLAPSED".into(),
                            fidelity: Fidelity::Lossy,
                            enforcement: Enforcement::Runtime,
                            distinction_lost: false,
                            message: format!(
                                "'{combiner}' is unsupported on {}; lowered to primary branch while full union is enforced at runtime.",
                                profile.as_str()
                            ),
                            action: "validate_at_runtime".into(),
                        });
                        let mut chosen = if let Some(first) = non_null.first() {
                            compile_node(
                                first,
                                path,
                                defs,
                                profile,
                                depth + 1,
                                is_root,
                                decoder,
                                diagnostics,
                                blocked,
                            )
                        } else {
                            json!({ "type": "string" })
                        };
                        if let Value::Object(ref mut out) = chosen {
                            if let Some(desc) = map.get("description") {
                                out.entry("description".to_owned())
                                    .or_insert_with(|| desc.clone());
                            }
                            if had_null
                                && matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi)
                            {
                                out.insert("nullable".to_owned(), Value::Bool(true));
                            }
                        }
                        return chosen;
                    }
                }
            }

            // On strict provider wire profiles (OpenAI/Anthropic/DeepSeek), project encoding-alias
            // `anyOf` unions pairing a closed object representation with a tuple-array representation
            // (e.g. `StrokePoint`: `{x, y}` vs `[x, y]`) to the canonical closed object form on the
            // wire while Layer-4 runtime validation keeps accepting both forms against Layer-1.
            if matches!(
                profile,
                SchemaProfile::OpenAi | SchemaProfile::Anthropic | SchemaProfile::DeepSeek
            ) && let Some(Value::Array(variants)) = map.get("anyOf")
                && let Some(obj_branch) = find_canonical_object_for_tuple_union(variants)
            {
                diagnostics.push(SchemaDiagnostic {
                    path: format!("{path}.anyOf"),
                    code: "ENCODING_UNION_PROJECTED_TO_OBJECT".into(),
                    fidelity: Fidelity::Lossy,
                    enforcement: Enforcement::Runtime,
                    distinction_lost: false,
                    message: format!(
                        "Encoding union (object | tuple array) projected to canonical object form for {}; both forms remain accepted at runtime.",
                        profile.as_str()
                    ),
                    action: "validate_at_runtime".into(),
                });
                let mut compiled_obj = compile_node(
                    obj_branch,
                    path,
                    defs,
                    profile,
                    depth + 1,
                    is_root,
                    decoder,
                    diagnostics,
                    blocked,
                );
                if let Value::Object(ref mut out) = compiled_obj
                    && let Some(desc) = map.get("description")
                {
                    out.entry("description".to_owned())
                        .or_insert_with(|| desc.clone());
                }
                return compiled_obj;
            }

            let source_required: BTreeSet<String> = map
                .get("required")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();

            let mut out = Map::new();
            for (k, v) in map {
                match k.as_str() {
                    "$schema" | "$defs" | "definitions" | "title"
                        if profile != SchemaProfile::StrictMcp =>
                    {
                        continue;
                    }
                    "oneOf"
                        if matches!(
                            profile,
                            SchemaProfile::OpenAi
                                | SchemaProfile::Anthropic
                                | SchemaProfile::DeepSeek
                        ) =>
                    {
                        if let Value::Array(branches) = v {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.oneOf"),
                                code: "ONEOF_LOWERED_TO_ANYOF".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "'oneOf' lowered to 'anyOf' for {}; exclusivity enforced by runtime validator (C38).",
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                            let compiled_branches: Vec<Value> = branches
                                .iter()
                                .enumerate()
                                .map(|(i, b)| {
                                    compile_node(
                                        b,
                                        &format!("{path}.oneOf[{i}]"),
                                        defs,
                                        profile,
                                        depth + 1,
                                        false,
                                        decoder,
                                        diagnostics,
                                        blocked,
                                    )
                                })
                                .collect();
                            out.insert("anyOf".into(), Value::Array(compiled_branches));
                        }
                    }
                    "anyOf" => {
                        if let Value::Array(branches) = v {
                            let compiled_branches: Vec<Value> = branches
                                .iter()
                                .enumerate()
                                .map(|(i, b)| {
                                    compile_node(
                                        b,
                                        &format!("{path}.anyOf[{i}]"),
                                        defs,
                                        profile,
                                        depth + 1,
                                        false,
                                        decoder,
                                        diagnostics,
                                        blocked,
                                    )
                                })
                                .collect();
                            out.insert("anyOf".into(), Value::Array(compiled_branches));
                        }
                    }
                    "additionalProperties" => match v {
                        Value::Bool(true) => {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.additionalProperties"),
                                code: "BOOLEAN_ADDITIONAL_PROPERTIES_TRUE".into(),
                                fidelity: Fidelity::Unsupported,
                                enforcement: Enforcement::None,
                                distinction_lost: true,
                                message: "Bare `additionalProperties: true` is forbidden; model closed objects or explicit value maps.".into(),
                                action: "reject".into(),
                            });
                            *blocked = true;
                            return Value::Null;
                        }
                        Value::Bool(false) => {
                            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                                diagnostics.push(SchemaDiagnostic {
                                    path: format!("{path}.additionalProperties"),
                                    code: "ADDITIONAL_PROPERTIES_DROPPED".into(),
                                    fidelity: Fidelity::Lossy,
                                    enforcement: Enforcement::Runtime,
                                    distinction_lost: false,
                                    message: format!(
                                        "'additionalProperties: false' omitted for {}; closed-object check enforced at runtime.",
                                        profile.as_str()
                                    ),
                                    action: "validate_at_runtime".into(),
                                });
                            } else {
                                out.insert(k.clone(), Value::Bool(false));
                            }
                        }
                        Value::Object(_) => {
                            // Schema-valued open object map (C07).
                            if matches!(
                                profile,
                                SchemaProfile::OpenAi
                                    | SchemaProfile::Anthropic
                                    | SchemaProfile::DeepSeek
                            ) {
                                diagnostics.push(SchemaDiagnostic {
                                    path: format!("{path}.additionalProperties"),
                                    code: "OPEN_OBJECT_UNSUPPORTED_IN_STRICT".into(),
                                    fidelity: Fidelity::Unsupported,
                                    enforcement: Enforcement::None,
                                    distinction_lost: true,
                                    message: format!(
                                        "Schema-valued open object map cannot preserve open-map semantics under {} strict mode (C07).",
                                        profile.as_str()
                                    ),
                                    action: "reject".into(),
                                });
                                *blocked = true;
                                return Value::Null;
                            } else if matches!(
                                profile,
                                SchemaProfile::Gemini | SchemaProfile::OpenApi
                            ) {
                                diagnostics.push(SchemaDiagnostic {
                                    path: format!("{path}.additionalProperties"),
                                    code: "OPEN_OBJECT_SCHEMA_DROPPED".into(),
                                    fidelity: Fidelity::Lossy,
                                    enforcement: Enforcement::Runtime,
                                    distinction_lost: false,
                                    message: format!(
                                        "Open-map value schema stripped for {}; enforced at runtime.",
                                        profile.as_str()
                                    ),
                                    action: "validate_at_runtime".into(),
                                });
                            } else {
                                let sub = compile_node(
                                    v,
                                    &format!("{path}.additionalProperties"),
                                    defs,
                                    profile,
                                    depth + 1,
                                    false,
                                    decoder,
                                    diagnostics,
                                    blocked,
                                );
                                out.insert(k.clone(), sub);
                            }
                        }
                        _ => {}
                    },
                    "format" => {
                        let fmt = v.as_str().unwrap_or_default();
                        let allowed = match profile {
                            SchemaProfile::StrictMcp | SchemaProfile::OpenApi => true,
                            SchemaProfile::OpenAi => OPENAI_SUPPORTED_FORMATS.contains(&fmt),
                            SchemaProfile::Anthropic => ANTHROPIC_SUPPORTED_FORMATS.contains(&fmt),
                            SchemaProfile::DeepSeek => DEEPSEEK_SUPPORTED_FORMATS.contains(&fmt),
                            SchemaProfile::Gemini => false,
                        };
                        if allowed {
                            out.insert(k.clone(), v.clone());
                        } else {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.format"),
                                code: "UNSUPPORTED_FORMAT_DROPPED".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "Format '{}' is not supported by {}; stripped from wire schema and enforced at runtime (C09).",
                                    sanitize_error_snippet(fmt, 32),
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                        }
                    }
                    "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
                    | "multipleOf" => {
                        let drop_it =
                            matches!(profile, SchemaProfile::Gemini | SchemaProfile::Anthropic);
                        if drop_it {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.{k}"),
                                code: "CONSTRAINT_DROPPED_FOR_TARGET".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "Numeric constraint '{k}' omitted for {}; enforced by runtime validator (C10).",
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                        } else {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    "minLength" | "maxLength" => {
                        let drop_it = matches!(
                            profile,
                            SchemaProfile::Gemini
                                | SchemaProfile::Anthropic
                                | SchemaProfile::DeepSeek
                        );
                        if drop_it {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.{k}"),
                                code: "CONSTRAINT_DROPPED_FOR_TARGET".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "String length constraint '{k}' omitted for {}; enforced by runtime validator (C11).",
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                        } else {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    "minItems" | "maxItems" => {
                        let drop_it = match profile {
                            SchemaProfile::Gemini | SchemaProfile::DeepSeek => true,
                            SchemaProfile::Anthropic => {
                                k == "maxItems" || v.as_u64().is_some_and(|n| n > 1)
                            }
                            _ => false,
                        };
                        if drop_it {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.{k}"),
                                code: "CONSTRAINT_DROPPED_FOR_TARGET".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "Array bound '{k}' omitted for {}; enforced by runtime validator (C12).",
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                        } else {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    "pattern" => {
                        if profile == SchemaProfile::Gemini {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.pattern"),
                                code: "CONSTRAINT_DROPPED_FOR_TARGET".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: "String 'pattern' omitted for gemini; enforced by runtime validator.".into(),
                                action: "validate_at_runtime".into(),
                            });
                        } else {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    "minProperties" | "maxProperties" | "uniqueItems" => {
                        let drop_it = matches!(
                            profile,
                            SchemaProfile::Gemini
                                | SchemaProfile::Anthropic
                                | SchemaProfile::DeepSeek
                        );
                        if drop_it {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.{k}"),
                                code: "CONSTRAINT_DROPPED_FOR_TARGET".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "Constraint '{k}' omitted for {}; enforced by runtime validator.",
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                        } else {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    "const" => {
                        if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                            diagnostics.push(SchemaDiagnostic {
                                path: format!("{path}.const"),
                                code: "CONSTRAINT_DROPPED_FOR_TARGET".into(),
                                fidelity: Fidelity::Lossy,
                                enforcement: Enforcement::Runtime,
                                distinction_lost: false,
                                message: format!(
                                    "'const' omitted for {}; enforced by runtime validator.",
                                    profile.as_str()
                                ),
                                action: "validate_at_runtime".into(),
                            });
                        } else {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                    "type" => {
                        if let Value::Array(types) = v {
                            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                                let non_null: Vec<&str> = types
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .filter(|t| *t != "null")
                                    .collect();
                                let single = non_null.first().copied().unwrap_or("string");
                                out.insert("type".to_owned(), Value::String(single.to_owned()));
                                if non_null.len() < types.len() {
                                    out.insert("nullable".to_owned(), Value::Bool(true));
                                }
                            } else {
                                out.insert("type".to_owned(), v.clone());
                            }
                        } else {
                            out.insert("type".to_owned(), v.clone());
                        }
                    }
                    "properties" => {
                        if let Value::Object(props) = v {
                            let mut new_props = Map::new();
                            let mut all_prop_names = Vec::with_capacity(props.len());
                            for (pk, pv) in props {
                                all_prop_names.push(pk.clone());
                                let prop_path = format!("{path}.properties.{pk}");
                                let is_optional = !source_required.contains(pk);
                                let mut compiled_prop = compile_node(
                                    pv,
                                    &prop_path,
                                    defs,
                                    profile,
                                    depth + 1,
                                    false,
                                    decoder,
                                    diagnostics,
                                    blocked,
                                );
                                if *blocked {
                                    return Value::Null;
                                }
                                // OpenAI strict: every property must be in `required`.
                                // Optional non-nullable T -> required T|null + NullSentinelToMissing (C04).
                                // Optional nullable T|null -> lossy collapse, reject by default (C05).
                                if profile == SchemaProfile::OpenAi && is_optional {
                                    if schema_allows_null(pv) {
                                        diagnostics.push(SchemaDiagnostic {
                                            path: prop_path,
                                            code: "OPTIONAL_NULLABLE_STATE_COLLAPSE".into(),
                                            fidelity: Fidelity::Lossy,
                                            enforcement: Enforcement::None,
                                            distinction_lost: true,
                                            message: format!(
                                                "Optional nullable property '{pk}' collapses missing vs explicit null on OpenAI strict (C05)."
                                            ),
                                            action: "reject".into(),
                                        });
                                        *blocked = true;
                                        return Value::Null;
                                    }
                                    compiled_prop = make_nullable_for_openai(compiled_prop);
                                    *decoder = Decoder::NullSentinelToMissing;
                                    diagnostics.push(SchemaDiagnostic {
                                        path: prop_path,
                                        code: "OPTIONAL_NULL_SENTINEL".into(),
                                        fidelity: Fidelity::Reversible,
                                        enforcement: Enforcement::Grammar,
                                        distinction_lost: false,
                                        message: format!(
                                            "Optional non-nullable property '{pk}' encoded as required nullable sentinel; decoder restores null -> missing (C04)."
                                        ),
                                        action: "decode_null_sentinel".into(),
                                    });
                                }
                                new_props.insert(pk.clone(), compiled_prop);
                            }
                            out.insert("properties".to_owned(), Value::Object(new_props));
                            if profile == SchemaProfile::OpenAi {
                                all_prop_names.sort();
                                out.insert(
                                    "required".to_owned(),
                                    Value::Array(
                                        all_prop_names.into_iter().map(Value::String).collect(),
                                    ),
                                );
                            }
                        }
                    }
                    "required" => {
                        if profile == SchemaProfile::OpenAi {
                            // Handled alongside `properties` so every property is listed.
                            continue;
                        }
                        if let Value::Array(req) = v {
                            if !req.is_empty() {
                                out.insert("required".to_owned(), Value::Array(req.clone()));
                            }
                        }
                    }
                    "items" => {
                        let item_path = format!("{path}.items");
                        let transformed = match v {
                            Value::Bool(b) => {
                                diagnostics.push(SchemaDiagnostic {
                                    path: item_path,
                                    code: "BOOLEAN_ARRAY_ITEMS".into(),
                                    fidelity: Fidelity::Unsupported,
                                    enforcement: Enforcement::None,
                                    distinction_lost: true,
                                    message: format!(
                                        "Boolean array items '{b}' is forbidden; declare a typed schema object."
                                    ),
                                    action: "reject".into(),
                                });
                                *blocked = true;
                                return Value::Null;
                            }
                            Value::Array(arr) => arr
                                .first()
                                .map(|first| {
                                    compile_node(
                                        first,
                                        &item_path,
                                        defs,
                                        profile,
                                        depth + 1,
                                        false,
                                        decoder,
                                        diagnostics,
                                        blocked,
                                    )
                                })
                                .unwrap_or_else(|| json!({ "type": "object" })),
                            other => compile_node(
                                other,
                                &item_path,
                                defs,
                                profile,
                                depth + 1,
                                false,
                                decoder,
                                diagnostics,
                                blocked,
                            ),
                        };
                        out.insert("items".to_owned(), transformed);
                    }
                    _ => {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }

            if out.get("type").and_then(Value::as_str) == Some("array")
                && !matches!(out.get("items"), Some(Value::Object(_)))
            {
                diagnostics.push(SchemaDiagnostic {
                    path: format!("{path}.items"),
                    code: "UNTYPED_ARRAY_ITEMS".into(),
                    fidelity: Fidelity::Lossy,
                    enforcement: Enforcement::Runtime,
                    distinction_lost: false,
                    message: "Array schema lacked an object `items` schema; defaulted to `{type: object}`."
                        .into(),
                    action: "validate_at_runtime".into(),
                });
                out.insert("items".to_owned(), json!({ "type": "object" }));
            }

            // Object-level finalization (no-arg shape + closed-object guarantees).
            if out.get("type").and_then(Value::as_str) == Some("object") {
                let has_nonempty_props = out
                    .get("properties")
                    .and_then(Value::as_object)
                    .is_some_and(|p| !p.is_empty());
                let is_closed = out.get("additionalProperties") == Some(&Value::Bool(false));

                if is_root && !has_nonempty_props {
                    // Genuine no-argument tool (C01).
                    match profile {
                        SchemaProfile::StrictMcp => {
                            out.remove("properties");
                            out.remove("required");
                            out.insert("additionalProperties".into(), Value::Bool(false));
                        }
                        SchemaProfile::OpenAi
                        | SchemaProfile::Anthropic
                        | SchemaProfile::DeepSeek => {
                            out.insert("properties".into(), Value::Object(Map::new()));
                            out.insert("required".into(), Value::Array(Vec::new()));
                            out.insert("additionalProperties".into(), Value::Bool(false));
                        }
                        SchemaProfile::Gemini | SchemaProfile::OpenApi => {
                            out.insert("properties".into(), Value::Object(Map::new()));
                            out.remove("required");
                            out.remove("additionalProperties");
                        }
                    }
                } else if has_nonempty_props {
                    if matches!(
                        profile,
                        SchemaProfile::StrictMcp
                            | SchemaProfile::OpenAi
                            | SchemaProfile::Anthropic
                            | SchemaProfile::DeepSeek
                    ) && !out.contains_key("additionalProperties")
                    {
                        out.insert("additionalProperties".into(), Value::Bool(false));
                    }
                } else if !is_closed
                    && matches!(
                        profile,
                        SchemaProfile::OpenAi | SchemaProfile::Anthropic | SchemaProfile::DeepSeek
                    )
                {
                    // Intentionally free-form JSON object field (e.g. `eval.spec`, `wait.condition`,
                    // `batch.args`): keep open object and report runtime validation requirement.
                    diagnostics.push(SchemaDiagnostic {
                        path: path.into(),
                        code: "FREEFORM_OBJECT_RUNTIME_VALIDATED".into(),
                        fidelity: Fidelity::Lossy,
                        enforcement: Enforcement::Runtime,
                        distinction_lost: false,
                        message: format!(
                            "Free-form object at '{path}' has unconstrained keys on {}; validated by runtime parser.",
                            profile.as_str()
                        ),
                        action: "validate_at_runtime".into(),
                    });
                }
            }

            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn is_null_schema(v: &Value) -> bool {
    v.as_object()
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        == Some("null")
}

fn schema_allows_null(v: &Value) -> bool {
    let Some(obj) = v.as_object() else {
        return false;
    };
    if let Some(t) = obj.get("type") {
        if t.as_str() == Some("null") {
            return true;
        }
        if let Some(arr) = t.as_array()
            && arr.iter().any(|x| x.as_str() == Some("null"))
        {
            return true;
        }
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(variants)) = obj.get(kw)
            && variants.iter().any(is_null_schema)
        {
            return true;
        }
    }
    false
}

/// Detect an encoding-alias `anyOf` pairing a closed object schema (e.g. `{x, y}`) with a
/// tuple/array schema (e.g. `[number, number]`), returning the canonical object branch.
fn find_canonical_object_for_tuple_union(variants: &[Value]) -> Option<&Value> {
    let mut obj_branch: Option<&Value> = None;
    let mut has_array_branch = false;
    for v in variants {
        let obj = v.as_object()?;
        match obj.get("type").and_then(Value::as_str) {
            Some("object")
                if obj
                    .get("properties")
                    .and_then(Value::as_object)
                    .is_some_and(|p| !p.is_empty()) =>
            {
                if obj_branch.is_some() {
                    return None;
                }
                obj_branch = Some(v);
            }
            Some("array") => {
                has_array_branch = true;
            }
            Some("null") => {}
            _ => return None,
        }
    }
    if has_array_branch { obj_branch } else { None }
}

/// Convert a compiled non-nullable schema into an OpenAI-strict nullable sentinel (`T | null`).
/// Preserves constrained branches (including adding `null` to `enum` when `enum` is present).
fn make_nullable_for_openai(mut schema: Value) -> Value {
    let Some(obj) = schema.as_object_mut() else {
        return json!({ "anyOf": [schema, { "type": "null" }] });
    };
    if let Some(Value::Array(any_of)) = obj.get_mut("anyOf") {
        if !any_of.iter().any(is_null_schema) {
            any_of.push(json!({ "type": "null" }));
        }
        return schema;
    }
    if obj.contains_key("$ref") {
        let desc = obj.remove("description");
        let mut wrapper = Map::new();
        if let Some(d) = desc {
            wrapper.insert("description".into(), d);
        }
        wrapper.insert(
            "anyOf".into(),
            json!([Value::Object(obj.clone()), { "type": "null" }]),
        );
        return Value::Object(wrapper);
    }
    if let Some(t) = obj.get("type").cloned() {
        match t {
            Value::String(s) if s != "null" => {
                obj.insert("type".into(), json!([s, "null"]));
                if let Some(Value::Array(vals)) = obj.get_mut("enum")
                    && !vals.contains(&Value::Null)
                {
                    vals.push(Value::Null);
                }
                return schema;
            }
            Value::Array(mut arr) => {
                if !arr.iter().any(|x| x.as_str() == Some("null")) {
                    arr.push(Value::String("null".into()));
                }
                obj.insert("type".into(), Value::Array(arr));
                if let Some(Value::Array(vals)) = obj.get_mut("enum")
                    && !vals.contains(&Value::Null)
                {
                    vals.push(Value::Null);
                }
                return schema;
            }
            _ => {}
        }
    }
    json!({ "anyOf": [schema, { "type": "null" }] })
}

/// Layer 4a: Decode reversible transport encodings back to semantic source arguments.
///
/// For [`Decoder::NullSentinelToMissing`], strips `null` values on optional non-nullable fields
/// (recursively across nested objects and array items) while leaving `null` on required fields
/// untouched so the semantic validator rejects them.
pub fn decode_arguments_for_schema(source_schema: &Value, args: &Value, decoder: Decoder) -> Value {
    if decoder != Decoder::NullSentinelToMissing {
        return args.clone();
    }
    decode_null_sentinels(source_schema, args)
}

fn decode_null_sentinels(schema: &Value, value: &Value) -> Value {
    let Some(s_obj) = schema.as_object() else {
        return value.clone();
    };
    match value {
        Value::Object(arg_map) => {
            let required: BTreeSet<&str> = s_obj
                .get("required")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let props = s_obj.get("properties").and_then(Value::as_object);
            let mut out = Map::new();
            for (k, v) in arg_map {
                if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                    let is_optional = !required.contains(k.as_str());
                    if v.is_null() && is_optional && !schema_allows_null(prop_schema) {
                        continue;
                    }
                    out.insert(k.clone(), decode_null_sentinels(prop_schema, v));
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => {
            if let Some(item_schema) = s_obj.get("items") {
                Value::Array(
                    items
                        .iter()
                        .map(|it| decode_null_sentinels(item_schema, it))
                        .collect(),
                )
            } else {
                value.clone()
            }
        }
        other => other.clone(),
    }
}

/// Normalize whole-number JSON floats (e.g. `720.0`) to exact JSON integers where the
/// Layer-1 semantic source schema expects `"integer"`.
pub fn normalize_integer_floats(source_schema: &Value, args: &Value) -> Value {
    let mut out = args.clone();
    normalize_integer_floats_node(source_schema, &mut out, 0);
    out
}

fn schema_expects_integer(schema: &Value, depth: usize) -> bool {
    if depth > MAX_SCHEMA_DEPTH {
        return false;
    }
    let Some(obj) = schema.as_object() else {
        return false;
    };
    if let Some(ty) = obj.get("type") {
        if ty.as_str() == Some("integer") {
            return true;
        }
        if let Some(arr) = ty.as_array()
            && arr.iter().any(|t| t.as_str() == Some("integer"))
        {
            return true;
        }
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(comb).and_then(Value::as_array)
            && arr.iter().any(|sub| schema_expects_integer(sub, depth + 1))
        {
            return true;
        }
    }
    false
}

fn float_to_json_int(n: &serde_json::Number) -> Option<serde_json::Number> {
    if n.is_i64() || n.is_u64() {
        return None;
    }
    let f = n.as_f64()?;
    if !f.is_finite() || f.fract() != 0.0 {
        return None;
    }
    if (0.0..18446744073709551616.0).contains(&f) {
        let u = f as u64;
        if (u as f64) == f {
            return Some(serde_json::Number::from(u));
        }
    }
    if ((i64::MIN as f64)..9223372036854775808.0).contains(&f) {
        let i = f as i64;
        if (i as f64) == f {
            return Some(serde_json::Number::from(i));
        }
    }
    None
}

fn normalize_integer_floats_node(schema: &Value, value: &mut Value, depth: usize) {
    if depth > MAX_SCHEMA_DEPTH {
        return;
    }
    let Some(s_obj) = schema.as_object() else {
        return;
    };
    match value {
        Value::Number(n) => {
            if schema_expects_integer(schema, depth)
                && let Some(int_num) = float_to_json_int(n)
            {
                *n = int_num;
            }
        }
        Value::Object(map) => {
            let props = s_obj.get("properties").and_then(Value::as_object);
            let addl = s_obj.get("additionalProperties").filter(|v| v.is_object());
            for (k, v) in map.iter_mut() {
                if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                    normalize_integer_floats_node(prop_schema, v, depth + 1);
                } else if let Some(addl_schema) = addl {
                    normalize_integer_floats_node(addl_schema, v, depth + 1);
                }
            }
        }
        Value::Array(items) => {
            if let Some(item_schema) = s_obj.get("items") {
                for item in items.iter_mut() {
                    normalize_integer_floats_node(item_schema, item, depth + 1);
                }
            }
        }
        _ => {}
    }
}

/// Layer 4b: Validate decoded tool arguments against the semantic source contract before execution.
pub fn validate_arguments_against_source(
    tool_name: &str,
    source_schema: &Value,
    args: &Value,
) -> Result<(), Box<ArgumentValidationError>> {
    if !args.is_object() {
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".into(),
            path: "$".into(),
            message: format!(
                "Tool '{tool_name}' arguments must be a JSON object, got {}.",
                json_type_name(args)
            ),
            retryable: true,
            retry_hint: format!("Pass a JSON object matching '{tool_name}' inputSchema."),
            allowed_values: None,
            did_you_mean: None,
        }));
    }
    validate_arg_node(tool_name, "$", source_schema, args)
}

fn validate_arg_node(
    tool_name: &str,
    path: &str,
    schema: &Value,
    value: &Value,
) -> Result<(), Box<ArgumentValidationError>> {
    let Some(s_obj) = schema.as_object() else {
        return Ok(());
    };

    // Handle allOf / anyOf / oneOf combiners if present in source schema.
    if let Some(Value::Array(all_branches)) = s_obj.get("allOf") {
        for b in all_branches {
            validate_arg_node(tool_name, path, b, value)?;
        }
    }
    if let Some(Value::Array(branches)) = s_obj.get("anyOf") {
        let mut matched = false;
        for b in branches {
            if validate_arg_node(tool_name, path, b, value).is_ok() {
                matched = true;
                break;
            }
        }
        if !matched {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Value at '{path}' does not satisfy any allowed schema branch."),
                retryable: true,
                retry_hint: format!(
                    "Provide a value matching one of the allowed types at '{path}'."
                ),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
    }
    if let Some(Value::Array(branches)) = s_obj.get("oneOf") {
        let mut matched = 0usize;
        for b in branches {
            if validate_arg_node(tool_name, path, b, value).is_ok() {
                matched += 1;
            }
        }
        if matched != 1 {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!(
                    "Value at '{path}' matched {matched} oneOf branch(es); expected exactly 1."
                ),
                retryable: true,
                retry_hint: format!(
                    "Provide a value matching exactly one allowed variant at '{path}'."
                ),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
    }

    // Const check.
    if let Some(expected_const) = s_obj.get("const")
        && value != expected_const
    {
        let expected_str = match expected_const {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".into(),
            path: path.into(),
            message: format!("Field '{path}' must equal {expected_const}."),
            retryable: true,
            retry_hint: format!("Set '{path}' to {expected_const}."),
            allowed_values: Some(vec![expected_str]),
            did_you_mean: None,
        }));
    }

    // Type check.
    if let Some(expected_type) = s_obj.get("type") {
        let allowed_types: Vec<&str> = match expected_type {
            Value::String(s) => vec![s.as_str()],
            Value::Array(arr) => arr.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !allowed_types.is_empty() && !allowed_types.iter().any(|t| value_matches_type(value, t))
        {
            let actual = json_type_name(value);
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!(
                    "Field '{path}' expected {}, got {actual}.",
                    allowed_types.join(" | ")
                ),
                retryable: true,
                retry_hint: format!(
                    "Provide a valid {} value for '{path}'.",
                    allowed_types.join(" or ")
                ),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
    }

    // Enum check (case-insensitive tolerance is intentionally NOT assumed unless exact match;
    // returns exact allowed values and closest did-you-mean suggestion).
    if let Some(Value::Array(enum_vals)) = s_obj.get("enum")
        && !enum_vals.contains(value)
    {
        let allowed: Vec<String> = enum_vals
            .iter()
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect();
        let got_str = match value {
            Value::String(s) => sanitize_error_snippet(s, MAX_ERROR_ECHO_CHARS),
            other => sanitize_error_snippet(&other.to_string(), MAX_ERROR_ECHO_CHARS),
        };
        let suggestion = value
            .as_str()
            .and_then(|_| closest_match(got_str.trim(), &allowed));
        let hint = match &suggestion {
            Some(sug) => format!(
                "Did you mean '{sug}'? Allowed values for '{path}': {}.",
                allowed.join(", ")
            ),
            None => format!("Allowed values for '{path}': {}.", allowed.join(", ")),
        };
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".into(),
            path: path.into(),
            message: format!("Invalid value '{got_str}' for '{path}' on '{tool_name}'."),
            retryable: true,
            retry_hint: hint,
            allowed_values: Some(allowed),
            did_you_mean: suggestion,
        }));
    }

    // String bounds.
    if let Value::String(s) = value {
        let len = s.chars().count();
        if let Some(min) = s_obj.get("minLength").and_then(Value::as_u64)
            && (len as u64) < min
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must have at least {min} character(s)."),
                retryable: true,
                retry_hint: format!("Provide a string of length >= {min} for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(max) = s_obj.get("maxLength").and_then(Value::as_u64)
            && (len as u64) > max
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' exceeds maximum length {max}."),
                retryable: true,
                retry_hint: format!("Shorten '{path}' to at most {max} characters."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(pattern) = s_obj.get("pattern").and_then(Value::as_str) {
            let compiled = RegexBuilder::new(pattern)
                .size_limit(REGEX_SIZE_LIMIT_BYTES)
                .dfa_size_limit(REGEX_SIZE_LIMIT_BYTES)
                .build()
                .map_err(|_| {
                    Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".into(),
                        path: path.into(),
                        message: format!(
                            "Schema pattern at '{path}' could not be compiled safely."
                        ),
                        retryable: false,
                        retry_hint: "Simplify the schema regex pattern.".into(),
                        allowed_values: None,
                        did_you_mean: None,
                    })
                })?;
            if !compiled.is_match(s) {
                let preview = sanitize_error_snippet(s, MAX_ERROR_ECHO_CHARS);
                return Err(Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".into(),
                    path: path.into(),
                    message: format!(
                        "Field '{path}' value '{preview}' does not match pattern /{pattern}/."
                    ),
                    retryable: true,
                    retry_hint: format!("Provide a value for '{path}' matching /{pattern}/."),
                    allowed_values: None,
                    did_you_mean: None,
                }));
            }
        }
        if let Some(fmt) = s_obj.get("format").and_then(Value::as_str)
            && !validate_string_format(s, fmt)
        {
            let preview = sanitize_error_snippet(s, MAX_ERROR_ECHO_CHARS);
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' value '{preview}' is not a valid '{fmt}' format."),
                retryable: true,
                retry_hint: format!("Provide a valid '{fmt}' string for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
    }

    // Numeric bounds.
    if let Value::Number(n) = value
        && let Some(val) = n.as_f64()
    {
        if !val.is_finite() {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must be a finite number."),
                retryable: true,
                retry_hint: format!("Provide a finite numeric value for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(min) = s_obj.get("minimum").and_then(Value::as_f64)
            && val < min
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must be >= {min} (got {val})."),
                retryable: true,
                retry_hint: format!("Pass a value >= {min} for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(max) = s_obj.get("maximum").and_then(Value::as_f64)
            && val > max
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must be <= {max} (got {val})."),
                retryable: true,
                retry_hint: format!("Pass a value <= {max} for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(ex_min) = s_obj.get("exclusiveMinimum").and_then(Value::as_f64)
            && val <= ex_min
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must be > {ex_min} (got {val})."),
                retryable: true,
                retry_hint: format!("Pass a value strictly greater than {ex_min} for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(ex_max) = s_obj.get("exclusiveMaximum").and_then(Value::as_f64)
            && val >= ex_max
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must be < {ex_max} (got {val})."),
                retryable: true,
                retry_hint: format!("Pass a value strictly less than {ex_max} for '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(mult) = s_obj.get("multipleOf").and_then(Value::as_f64)
            && mult > 0.0
        {
            let ratio = val / mult;
            if (ratio - ratio.round()).abs() > 1e-9 {
                return Err(Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".into(),
                    path: path.into(),
                    message: format!("Field '{path}' must be a multiple of {mult} (got {val})."),
                    retryable: true,
                    retry_hint: format!("Pass a multiple of {mult} for '{path}'."),
                    allowed_values: None,
                    did_you_mean: None,
                }));
            }
        }
    }

    // Array bounds + uniqueness + item validation.
    if let Value::Array(items) = value {
        if let Some(min) = s_obj.get("minItems").and_then(Value::as_u64)
            && (items.len() as u64) < min
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' must contain at least {min} item(s)."),
                retryable: true,
                retry_hint: format!("Provide at least {min} item(s) in '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(max) = s_obj.get("maxItems").and_then(Value::as_u64)
            && (items.len() as u64) > max
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!("Field '{path}' exceeds maximum item count {max}."),
                retryable: true,
                retry_hint: format!("Pass at most {max} item(s) in '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if s_obj.get("uniqueItems") == Some(&Value::Bool(true)) {
            let mut seen = BTreeSet::new();
            for item in items {
                if !seen.insert(canonical_json_string(item)) {
                    return Err(Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".into(),
                        path: path.into(),
                        message: format!("Field '{path}' must not contain duplicate items."),
                        retryable: true,
                        retry_hint: format!("Remove duplicate entries from '{path}'."),
                        allowed_values: None,
                        did_you_mean: None,
                    }));
                }
            }
        }
        if let Some(item_schema) = s_obj.get("items") {
            for (idx, item) in items.iter().enumerate() {
                validate_arg_node(tool_name, &format!("{path}[{idx}]"), item_schema, item)?;
            }
        }
    }

    // Object property counts, required fields, additionalProperties: false, and nested property validation.
    if let Value::Object(arg_map) = value {
        if let Some(min_props) = s_obj.get("minProperties").and_then(Value::as_u64)
            && (arg_map.len() as u64) < min_props
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!(
                    "Object '{path}' must have at least {min_props} propert(ies) (got {}).",
                    arg_map.len()
                ),
                retryable: true,
                retry_hint: format!("Provide at least {min_props} propert(ies) in '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        if let Some(max_props) = s_obj.get("maxProperties").and_then(Value::as_u64)
            && (arg_map.len() as u64) > max_props
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".into(),
                path: path.into(),
                message: format!(
                    "Object '{path}' exceeds maximum property count {max_props} (got {}).",
                    arg_map.len()
                ),
                retryable: true,
                retry_hint: format!("Pass at most {max_props} propert(ies) in '{path}'."),
                allowed_values: None,
                did_you_mean: None,
            }));
        }
        let props = s_obj.get("properties").and_then(Value::as_object);
        let closed = s_obj.get("additionalProperties") == Some(&Value::Bool(false));

        if let Some(Value::Array(req)) = s_obj.get("required") {
            for r in req.iter().filter_map(Value::as_str) {
                if !arg_map.contains_key(r) {
                    let allowed_hint = props
                        .and_then(|p| p.get(r))
                        .and_then(|ps| ps.get("enum"))
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(ToOwned::to_owned)
                                .collect::<Vec<_>>()
                        });
                    let hint = match &allowed_hint {
                        Some(vals) => format!(
                            "Supply required parameter '{r}' (allowed values: {}).",
                            vals.join(", ")
                        ),
                        None => format!("Supply required parameter '{r}' on '{tool_name}'."),
                    };
                    return Err(Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".into(),
                        path: format!("{path}.{r}"),
                        message: format!("Missing required parameter '{r}' on '{tool_name}'."),
                        retryable: true,
                        retry_hint: hint,
                        allowed_values: allowed_hint,
                        did_you_mean: None,
                    }));
                }
            }
        }

        if closed {
            let known: Vec<String> = props
                .map(|p| p.keys().cloned().collect())
                .unwrap_or_default();
            for key in arg_map.keys() {
                if !props.is_some_and(|p| p.contains_key(key)) {
                    let safe_key = sanitize_error_snippet(key, MAX_ERROR_ECHO_CHARS);
                    let suggestion = closest_match(key, &known);
                    let hint = if known.is_empty() {
                        format!("'{tool_name}' accepts no arguments; pass an empty object {{}}.")
                    } else if let Some(ref sug) = suggestion {
                        format!("Did you mean '{sug}'? Remove unknown parameter '{safe_key}'.")
                    } else {
                        let preview: Vec<&str> =
                            known.iter().take(12).map(String::as_str).collect();
                        let suffix = if known.len() > 12 { ", ..." } else { "" };
                        format!(
                            "Remove unknown parameter '{safe_key}'. Allowed parameters: {}{suffix}.",
                            preview.join(", ")
                        )
                    };
                    return Err(Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".into(),
                        path: format!("{path}.{safe_key}"),
                        message: format!(
                            "Unknown parameter '{safe_key}' is not allowed on '{tool_name}'."
                        ),
                        retryable: true,
                        retry_hint: hint,
                        allowed_values: if known.is_empty() { None } else { Some(known) },
                        did_you_mean: suggestion,
                    }));
                }
            }
        }

        if let Some(props_map) = props {
            for (k, v) in arg_map {
                if let Some(prop_schema) = props_map.get(k) {
                    validate_arg_node(tool_name, &format!("{path}.{k}"), prop_schema, v)?;
                }
            }
        } else if let Some(Value::Object(ap_schema)) = s_obj.get("additionalProperties") {
            for (k, v) in arg_map {
                validate_arg_node(
                    tool_name,
                    &format!("{path}.{}", sanitize_error_snippet(k, MAX_ERROR_ECHO_CHARS)),
                    &Value::Object(ap_schema.clone()),
                    v,
                )?;
            }
        }
    }

    Ok(())
}

fn validate_string_format(s: &str, fmt: &str) -> bool {
    match fmt {
        "date" => {
            if !s.is_ascii() || s.len() != 10 {
                return false;
            }
            let b = s.as_bytes();
            b[4] == b'-'
                && b[7] == b'-'
                && b[..4].iter().all(u8::is_ascii_digit)
                && b[5..7].iter().all(u8::is_ascii_digit)
                && b[8..10].iter().all(u8::is_ascii_digit)
                && s[5..7].parse::<u8>().is_ok_and(|m| (1..=12).contains(&m))
                && s[8..10].parse::<u8>().is_ok_and(|d| (1..=31).contains(&d))
        }
        "time" => {
            if !s.is_ascii() || s.len() < 9 {
                return false;
            }
            let b = s.as_bytes();
            if b[2] != b':' || b[5] != b':' {
                return false;
            }
            if !b[0..2].iter().all(u8::is_ascii_digit)
                || !b[3..5].iter().all(u8::is_ascii_digit)
                || !b[6..8].iter().all(u8::is_ascii_digit)
            {
                return false;
            }
            let hh = s[0..2].parse::<u8>().ok();
            let mm = s[3..5].parse::<u8>().ok();
            let ss = s[6..8].parse::<u8>().ok();
            if !matches!((hh, mm, ss), (Some(h), Some(m), Some(sec)) if h <= 23 && m <= 59 && sec <= 60)
            {
                return false;
            }
            let mut rest = &s[8..];
            if let Some(after_dot) = rest.strip_prefix('.') {
                let frac_digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
                if frac_digits == 0 {
                    return false;
                }
                rest = &after_dot[frac_digits..];
            }
            if rest == "Z" || rest == "z" {
                return true;
            }
            let rb = rest.as_bytes();
            rb.len() == 6
                && (rb[0] == b'+' || rb[0] == b'-')
                && rb[3] == b':'
                && rb[1..3].iter().all(u8::is_ascii_digit)
                && rb[4..6].iter().all(u8::is_ascii_digit)
                && rest[1..3].parse::<u8>().is_ok_and(|h| h <= 23)
                && rest[4..6].parse::<u8>().is_ok_and(|m| m <= 59)
        }
        "date-time" => {
            if !s.is_ascii() || s.len() < 20 {
                return false;
            }
            let b = s.as_bytes();
            (b[10] == b'T' || b[10] == b't')
                && validate_string_format(&s[..10], "date")
                && validate_string_format(&s[11..], "time")
        }
        "duration" => {
            if !s.is_ascii() || s.len() < 2 {
                return false;
            }
            let rest = s.strip_prefix('-').unwrap_or(s);
            let Some(body) = rest.strip_prefix('P') else {
                return false;
            };
            !body.is_empty()
                && body.bytes().any(|b| b.is_ascii_digit())
                && body.bytes().all(|b| {
                    b.is_ascii_digit()
                        || matches!(
                            b,
                            b'Y' | b'M' | b'W' | b'D' | b'T' | b'H' | b'S' | b'.' | b','
                        )
                })
        }
        "hostname" => {
            if !s.is_ascii() || s.is_empty() || s.len() > 253 {
                return false;
            }
            s.split('.').all(|label| {
                !label.is_empty()
                    && label.len() <= 63
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
        }
        "email" => {
            let mut parts = s.split('@');
            match (parts.next(), parts.next(), parts.next()) {
                (Some(local), Some(domain), None) => {
                    !local.is_empty()
                        && domain.contains('.')
                        && !domain.starts_with('.')
                        && !domain.ends_with('.')
                        && !s.chars().any(char::is_whitespace)
                }
                _ => false,
            }
        }
        "uuid" => uuid::Uuid::parse_str(s).is_ok(),
        "ipv4" => s.parse::<std::net::Ipv4Addr>().is_ok(),
        "ipv6" => s.parse::<std::net::Ipv6Addr>().is_ok(),
        "uri" => s.contains("://") && !s.chars().any(char::is_whitespace),
        _ => true,
    }
}

fn value_matches_type(value: &Value, expected: &str) -> bool {
    match expected {
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        "number" => value.as_f64().is_some_and(f64::is_finite),
        _ => true,
    }
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Find the closest candidate by Levenshtein edit distance (<= 2 or prefix match).
pub fn closest_match(query: &str, candidates: &[String]) -> Option<String> {
    if candidates.is_empty() || query.is_empty() {
        return None;
    }
    let q = query.trim().to_ascii_lowercase();
    let mut best: Option<(usize, &String)> = None;
    for cand in candidates {
        let c = cand.to_ascii_lowercase();
        let d = levenshtein(&q, &c);
        let max_allowed = if q.len() <= 3 { 1 } else { 3 };
        if d <= max_allowed {
            match best {
                Some((bd, _)) if d >= bd => {}
                _ => best = Some((d, cand)),
            }
        }
    }
    best.map(|(_, c)| c.clone())
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Recursively validate a compiled wire `schema` against `profile`, returning all violations.
pub fn validate_schema_for_profile(
    tool_name: &str,
    schema: &Value,
    profile: SchemaProfile,
) -> Vec<SchemaViolation> {
    let mut violations = Vec::new();
    if !is_valid_tool_name(tool_name) {
        violations.push(SchemaViolation {
            tool_name: tool_name.to_owned(),
            json_path: "$".to_owned(),
            code: "invalid_tool_name".to_owned(),
            detail: format!("tool name '{tool_name}' must match ^[a-zA-Z0-9_-]{{1,64}}$"),
        });
    }
    if schema.get("type").and_then(Value::as_str) != Some("object") {
        violations.push(SchemaViolation {
            tool_name: tool_name.to_owned(),
            json_path: "$.type".to_owned(),
            code: "non_object_root".to_owned(),
            detail: "tool inputSchema root must have type='object'".to_owned(),
        });
    }
    let bytes = canonical_json_string(schema).len();
    if bytes > CODEX_COMPACTION_THRESHOLD_BYTES {
        violations.push(SchemaViolation {
            tool_name: tool_name.to_owned(),
            json_path: "$".to_owned(),
            code: "exceeds_host_compaction_budget".to_owned(),
            detail: format!(
                "normalized inputSchema is {bytes} bytes (exceeds {CODEX_COMPACTION_THRESHOLD_BYTES}-byte Codex compaction budget, C34)"
            ),
        });
    }
    validate_node(tool_name, "$", schema, profile, 0, &mut violations);
    violations
}

fn validate_node(
    tool_name: &str,
    path: &str,
    node: &Value,
    profile: SchemaProfile,
    depth: usize,
    out: &mut Vec<SchemaViolation>,
) {
    if depth > MAX_SCHEMA_DEPTH {
        out.push(SchemaViolation {
            tool_name: tool_name.to_owned(),
            json_path: path.to_owned(),
            code: "max_depth_exceeded".to_owned(),
            detail: format!("schema exceeds max nesting depth {MAX_SCHEMA_DEPTH}"),
        });
        return;
    }

    match node {
        Value::Bool(b) => {
            out.push(SchemaViolation {
                tool_name: tool_name.to_owned(),
                json_path: path.to_owned(),
                code: "boolean_schema".to_owned(),
                detail: format!("boolean JSON schema '{b}' is rejected by strict providers"),
            });
        }
        Value::Object(map) => {
            if let Some(Value::String(ref_str)) = map.get("$ref") {
                if is_external_uri(ref_str) {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.$ref"),
                        code: "external_ref".to_owned(),
                        detail: "external $ref URIs are forbidden (C19/C33)".to_owned(),
                    });
                } else if profile != SchemaProfile::StrictMcp {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.$ref"),
                        code: "unresolved_ref".to_owned(),
                        detail: "$ref must be inlined for provider compatibility".to_owned(),
                    });
                }
            }

            if matches!(map.get("additionalProperties"), Some(Value::Bool(true))) {
                out.push(SchemaViolation {
                    tool_name: tool_name.to_owned(),
                    json_path: format!("{path}.additionalProperties"),
                    code: "boolean_additional_properties_true".to_owned(),
                    detail: "bare additionalProperties: true is forbidden".to_owned(),
                });
            }

            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                for bad in ["oneOf", "anyOf", "allOf"] {
                    if map.contains_key(bad) {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.{bad}"),
                            code: "unsupported_combiner".to_owned(),
                            detail: format!("'{bad}' combiner is rejected by {}", profile.as_str()),
                        });
                    }
                }
                if matches!(map.get("additionalProperties"), Some(Value::Bool(_))) {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.additionalProperties"),
                        code: "boolean_additional_properties".to_owned(),
                        detail: format!(
                            "boolean additionalProperties is rejected by {}",
                            profile.as_str()
                        ),
                    });
                }
                if let Some(Value::Array(_)) = map.get("type") {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.type"),
                        code: "type_array".to_owned(),
                        detail: "nullable type arrays must be collapsed to a single scalar type"
                            .to_owned(),
                    });
                }
            }

            if profile == SchemaProfile::Gemini && map.contains_key("format") {
                out.push(SchemaViolation {
                    tool_name: tool_name.to_owned(),
                    json_path: format!("{path}.format"),
                    code: "unsupported_format".to_owned(),
                    detail: "format keyword is rejected by Gemini FunctionDeclaration".to_owned(),
                });
            }

            if profile == SchemaProfile::DeepSeek {
                for bad in ["minLength", "maxLength", "minItems", "maxItems"] {
                    if map.contains_key(bad) {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.{bad}"),
                            code: "unsupported_deepseek_constraint".to_owned(),
                            detail: format!("'{bad}' is rejected by DeepSeek strict beta"),
                        });
                    }
                }
                if let Some(Value::String(fmt)) = map.get("format")
                    && !DEEPSEEK_SUPPORTED_FORMATS.contains(&fmt.as_str())
                {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.format"),
                        code: "unsupported_deepseek_format".to_owned(),
                        detail: format!("format '{fmt}' is not in DeepSeek's allowlist"),
                    });
                }
            }

            if profile == SchemaProfile::Anthropic && map.contains_key("oneOf") {
                out.push(SchemaViolation {
                    tool_name: tool_name.to_owned(),
                    json_path: format!("{path}.oneOf"),
                    code: "unsupported_oneof".to_owned(),
                    detail: "Anthropic strict mode does not support oneOf; lower to anyOf"
                        .to_owned(),
                });
            }

            // Validate `required` entries exist in `properties` and contain no duplicates.
            if let Some(Value::Array(req)) = map.get("required") {
                let mut seen = BTreeSet::new();
                let props = map.get("properties").and_then(Value::as_object);
                for entry in req {
                    if let Some(name) = entry.as_str() {
                        if !seen.insert(name) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.required"),
                                code: "duplicate_required".to_owned(),
                                detail: format!("duplicate required property '{name}'"),
                            });
                        }
                        if !props.is_some_and(|p| p.contains_key(name)) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.required"),
                                code: "dangling_required".to_owned(),
                                detail: format!(
                                    "required property '{name}' is not declared in properties"
                                ),
                            });
                        }
                    }
                }
            }

            // OpenAI strict requires all declared properties in `required` + `additionalProperties: false`.
            if profile == SchemaProfile::OpenAi
                && map.get("type").and_then(Value::as_str) == Some("object")
                && let Some(Value::Object(props)) = map.get("properties")
                && !props.is_empty()
            {
                if map.get("additionalProperties") != Some(&Value::Bool(false)) {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.additionalProperties"),
                        code: "missing_closed_object".to_owned(),
                        detail: "OpenAI strict objects must set additionalProperties: false"
                            .to_owned(),
                    });
                }
                let req_set: BTreeSet<&str> = map
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                for pk in props.keys() {
                    if !req_set.contains(pk.as_str()) {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.required"),
                            code: "openai_strict_missing_required".to_owned(),
                            detail: format!(
                                "OpenAI strict requires property '{pk}' in required array"
                            ),
                        });
                    }
                }
            }

            if map.get("type").and_then(Value::as_str) == Some("array") {
                match map.get("items") {
                    Some(Value::Object(item_obj)) => {
                        if !item_obj.contains_key("type")
                            && !item_obj.contains_key("properties")
                            && !item_obj.contains_key("anyOf")
                        {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.items"),
                                code: "untyped_array_items".to_owned(),
                                detail: "array items object must declare a concrete type"
                                    .to_owned(),
                            });
                        }
                        validate_node(
                            tool_name,
                            &format!("{path}.items"),
                            &Value::Object(item_obj.clone()),
                            profile,
                            depth + 1,
                            out,
                        );
                    }
                    Some(Value::Bool(b)) => {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.items"),
                            code: "boolean_array_items".to_owned(),
                            detail: format!("array items is boolean '{b}'"),
                        });
                    }
                    _ => {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.items"),
                            code: "missing_array_items".to_owned(),
                            detail: "array schema is missing an object 'items' field".to_owned(),
                        });
                    }
                }
            }

            if let Some(Value::Object(props)) = map.get("properties") {
                for (prop_name, prop_val) in props {
                    validate_node(
                        tool_name,
                        &format!("{path}.properties.{prop_name}"),
                        prop_val,
                        profile,
                        depth + 1,
                        out,
                    );
                }
            }
            for combiner in ["anyOf", "oneOf", "allOf"] {
                if let Some(Value::Array(branches)) = map.get(combiner) {
                    for (i, b) in branches.iter().enumerate() {
                        validate_node(
                            tool_name,
                            &format!("{path}.{combiner}[{i}]"),
                            b,
                            profile,
                            depth + 1,
                            out,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Validate every tool in `catalog` against `profile`.
pub fn validate_catalog(
    catalog: &[McpToolDefinition],
    profile: SchemaProfile,
) -> Vec<SchemaViolation> {
    let mut all = Vec::new();
    let mut seen_names = BTreeSet::new();
    for tool in catalog {
        if !seen_names.insert(tool.name.as_str()) {
            all.push(SchemaViolation {
                tool_name: tool.name.clone(),
                json_path: "$".to_owned(),
                code: "duplicate_tool_name".to_owned(),
                detail: format!("duplicate tool name '{}'", tool.name),
            });
        }
        all.extend(validate_schema_for_profile(
            &tool.name,
            &tool.input_schema,
            profile,
        ));
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schemas::{
        build_compact_tool_definitions_for_profile, build_tool_definitions_for_profile,
    };

    #[test]
    fn all_41_tools_validate_cleanly_across_all_six_schema_profiles() {
        for profile in SchemaProfile::ALL {
            let catalog = build_tool_definitions_for_profile("android_", true, profile);
            assert_eq!(catalog.len(), 41);
            assert!(!catalog.iter().any(|t| t.name.ends_with("resume")));
            assert!(!catalog.iter().any(|t| t.name.ends_with("estop_clear")));
            assert!(!catalog.iter().any(|t| t.name.ends_with("quarantine_clear")));
            let violations = validate_catalog(&catalog, profile);
            assert!(
                violations.is_empty(),
                "profile {profile:?} reported schema violations: {violations:?}",
            );
            let compact = build_compact_tool_definitions_for_profile("android_", true, profile);
            assert_eq!(compact.len(), 5);
            let compact_violations = validate_catalog(&compact, profile);
            assert!(
                compact_violations.is_empty(),
                "compact profile {profile:?} reported schema violations: {compact_violations:?}",
            );
        }
    }

    #[test]
    fn conformance_c01_no_argument_tool_shape() {
        let src = json!({
            "type": "object",
            "additionalProperties": false
        });
        let mcp = compile_schema_for_profile(&src, SchemaProfile::StrictMcp);
        assert_eq!(
            mcp.wire_schema.unwrap(),
            json!({ "type": "object", "additionalProperties": false })
        );
        assert_eq!(mcp.decoder, Decoder::Identity);

        let oai = compile_schema_for_profile(&src, SchemaProfile::OpenAi);
        assert_eq!(
            oai.wire_schema.unwrap(),
            json!({ "type": "object", "properties": {}, "required": [], "additionalProperties": false })
        );
    }

    #[test]
    fn conformance_c04_optional_non_nullable_openai_round_trip() {
        let src = json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["tap", "swipe"] },
                "coord_space": { "type": "string", "enum": ["pixels", "vlm1000"] }
            },
            "required": ["action"],
            "additionalProperties": false
        });
        let res = compile_schema_for_profile(&src, SchemaProfile::OpenAi);
        assert_eq!(res.decoder, Decoder::NullSentinelToMissing);
        assert!(!res.has_distinction_loss());
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.code == "OPTIONAL_NULL_SENTINEL" && d.fidelity == Fidelity::Reversible)
        );
        let wire = res.wire_schema.unwrap();
        assert_eq!(wire["required"], json!(["action", "coord_space"]));
        assert_eq!(
            wire["properties"]["coord_space"]["type"],
            json!(["string", "null"])
        );
        assert_eq!(
            wire["properties"]["coord_space"]["enum"],
            json!(["pixels", "vlm1000", null])
        );

        // Wire null decodes back to missing and passes semantic source validation.
        let wire_args = json!({ "action": "tap", "coord_space": null });
        let decoded = decode_arguments_for_schema(&src, &wire_args, res.decoder);
        assert_eq!(decoded, json!({ "action": "tap" }));
        assert!(validate_arguments_against_source("android_act", &src, &decoded).is_ok());

        // Explicit null on required field is NOT stripped and fails validation.
        let bad_req = json!({ "action": null, "coord_space": null });
        let decoded_bad = decode_arguments_for_schema(&src, &bad_req, res.decoder);
        assert!(validate_arguments_against_source("android_act", &src, &decoded_bad).is_err());
    }

    #[test]
    fn conformance_c05_optional_nullable_rejected_on_openai_strict() {
        let src = json!({
            "type": "object",
            "properties": {
                "note": { "type": ["string", "null"] }
            },
            "additionalProperties": false
        });
        let res = compile_schema_for_profile(&src, SchemaProfile::OpenAi);
        assert!(res.wire_schema.is_none());
        assert!(res.has_distinction_loss());
        assert!(res.diagnostics.iter().any(|d| {
            d.code == "OPTIONAL_NULLABLE_STATE_COLLAPSE"
                && d.fidelity == Fidelity::Lossy
                && d.distinction_lost
        }));
    }

    #[test]
    fn conformance_c07_open_map_rejected_in_strict_profiles() {
        let src = json!({
            "type": "object",
            "properties": {
                "labels": {
                    "type": "object",
                    "additionalProperties": { "type": "string" }
                }
            },
            "required": ["labels"],
            "additionalProperties": false
        });
        for profile in [
            SchemaProfile::OpenAi,
            SchemaProfile::Anthropic,
            SchemaProfile::DeepSeek,
        ] {
            let res = compile_schema_for_profile(&src, profile);
            assert!(res.is_unsupported(), "{profile:?}");
            assert!(res.has_distinction_loss(), "{profile:?}");
            assert!(
                res.diagnostics
                    .iter()
                    .any(|d| d.code == "OPEN_OBJECT_UNSUPPORTED_IN_STRICT"),
                "{profile:?}"
            );
        }
        let mcp = compile_schema_for_profile(&src, SchemaProfile::StrictMcp);
        assert!(mcp.wire_schema.is_some());
    }

    #[test]
    fn conformance_c09_c11_c12_deepseek_format_and_length_diagnostics() {
        let src = json!({
            "type": "object",
            "properties": {
                "day": { "type": "string", "format": "date", "minLength": 10 },
                "ids": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 5 }
            },
            "required": ["day"],
            "additionalProperties": false
        });
        let ds = compile_schema_for_profile(&src, SchemaProfile::DeepSeek);
        let wire = ds.wire_schema.unwrap();
        assert!(wire["properties"]["day"].get("format").is_none());
        assert!(wire["properties"]["day"].get("minLength").is_none());
        assert!(wire["properties"]["ids"].get("minItems").is_none());
        assert!(wire["properties"]["ids"].get("maxItems").is_none());
        assert!(
            ds.diagnostics
                .iter()
                .any(|d| d.code == "UNSUPPORTED_FORMAT_DROPPED")
        );
        assert!(
            ds.diagnostics
                .iter()
                .filter(|d| d.code == "CONSTRAINT_DROPPED_FOR_TARGET")
                .count()
                == 3
        );
        assert!(
            validate_schema_for_profile("test_tool", &wire, SchemaProfile::DeepSeek).is_empty()
        );
    }

    #[test]
    fn conformance_c14_c19_c33_c38_security_and_union_lowering() {
        // C14: root union rejected.
        let root_union = json!({ "anyOf": [{ "type": "object" }, { "type": "object" }] });
        let r14 = compile_schema_for_profile(&root_union, SchemaProfile::StrictMcp);
        assert!(r14.is_unsupported());
        assert!(
            r14.diagnostics
                .iter()
                .any(|d| d.code == "ROOT_UNION_UNSUPPORTED")
        );

        // C19/C33: external $ref SSRF rejected fail-closed.
        let ext_ref = json!({
            "type": "object",
            "properties": {
                "evil": { "$ref": "https://attacker.example/schema.json" }
            },
            "additionalProperties": false
        });
        let r19 = compile_schema_for_profile(&ext_ref, SchemaProfile::StrictMcp);
        assert!(r19.is_unsupported());
        assert!(
            r19.diagnostics
                .iter()
                .any(|d| d.code == "EXTERNAL_REF_FORBIDDEN")
        );

        // Bare boolean items: true rejected fail-closed.
        let bool_items = json!({
            "type": "object",
            "properties": {
                "steps": { "type": "array", "items": true }
            },
            "additionalProperties": false
        });
        let rb = compile_schema_for_profile(&bool_items, SchemaProfile::Gemini);
        assert!(rb.is_unsupported());
        assert!(
            rb.diagnostics
                .iter()
                .any(|d| d.code == "BOOLEAN_ARRAY_ITEMS")
        );

        // C38: discriminated oneOf lowered to anyOf on Anthropic with runtime diagnostic.
        let disc = json!({
            "type": "object",
            "properties": {
                "target": {
                    "oneOf": [
                        { "type": "object", "properties": { "kind": { "type": "string", "const": "ref" } }, "required": ["kind"], "additionalProperties": false },
                        { "type": "object", "properties": { "kind": { "type": "string", "const": "xy" } }, "required": ["kind"], "additionalProperties": false }
                    ]
                }
            },
            "additionalProperties": false
        });
        let r38 = compile_schema_for_profile(&disc, SchemaProfile::Anthropic);
        let wire38 = r38.wire_schema.unwrap();
        assert!(wire38["properties"]["target"].get("anyOf").is_some());
        assert!(wire38["properties"]["target"].get("oneOf").is_none());
        assert!(
            r38.diagnostics.iter().any(
                |d| d.code == "ONEOF_LOWERED_TO_ANYOF" && d.enforcement == Enforcement::Runtime
            )
        );
    }

    #[test]
    fn runtime_validator_catches_unknown_fields_bad_enums_and_sanitizes_echo() {
        let src = json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["start", "stop", "status"] },
                "max": { "type": "integer", "minimum": 1, "maximum": 100 }
            },
            "required": ["action"],
            "additionalProperties": false
        });

        // Unknown field with typo suggests closest match.
        let err = validate_arguments_against_source(
            "android_logcat",
            &src,
            &json!({ "action": "status", "maxx": 10 }),
        )
        .unwrap_err();
        assert_eq!(err.code, "INVALID_PARAMS");
        assert!(err.retryable);
        assert_eq!(err.did_you_mean.as_deref(), Some("max"));

        // Bad enum value with ANSI/bidi injection is sanitized & truncated, and returns allowed_values.
        let poisoned = format!("\x1b[31m\u{202E}statu{}", "x".repeat(80));
        let err2 = validate_arguments_against_source(
            "android_logcat",
            &src,
            &json!({ "action": poisoned }),
        )
        .unwrap_err();
        assert!(!err2.message.contains('\x1b'));
        assert!(!err2.message.contains('\u{202E}'));
        assert!(err2.message.contains("..."));
        assert_eq!(
            err2.allowed_values,
            Some(vec!["start".into(), "stop".into(), "status".into()])
        );

        // Float rejected for integer field.
        let err3 = validate_arguments_against_source(
            "android_logcat",
            &src,
            &json!({ "action": "status", "max": 1.5 }),
        )
        .unwrap_err();
        assert!(err3.message.contains("integer"));
    }

    #[test]
    fn layer4_enforces_all_runtime_keywords_and_is_utf8_safe() {
        let src = json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "pattern": "^[A-Z]{2}-[0-9]{3}$" },
                "ts": { "type": "string", "format": "date-time" },
                "day": { "type": "string", "format": "date" },
                "clock": { "type": "string", "format": "time" },
                "email": { "type": "string", "format": "email" },
                "kind": { "type": "string", "const": "v1" },
                "ratio": { "type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0, "multipleOf": 0.25 },
                "tags": { "type": "array", "items": { "type": "string" }, "uniqueItems": true },
                "meta": { "type": "object", "minProperties": 1, "maxProperties": 2 }
            },
            "additionalProperties": false
        });

        // Happy path passes every runtime constraint.
        assert!(
            validate_arguments_against_source(
                "test_tool",
                &src,
                &json!({
                    "code": "AB-123",
                    "ts": "2026-12-22T15:30:00Z",
                    "day": "2026-12-22",
                    "clock": "15:30:00+09:00",
                    "email": "user@example.com",
                    "kind": "v1",
                    "ratio": 0.5,
                    "tags": ["a", "b"],
                    "meta": { "k1": 1 }
                })
            )
            .is_ok()
        );

        // pattern
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "code": "bad" }))
                .is_err()
        );
        // UTF-8 non-ASCII date-time / date / time must error cleanly without panicking!
        for bad_ts in [
            "2026-한글-01T00:00:00Z",
            "2026-한글1234567890T00:00:00Z",
            "2026-12-22T한글:00:00Z",
        ] {
            assert!(
                validate_arguments_against_source("test_tool", &src, &json!({ "ts": bad_ts }))
                    .is_err()
            );
        }
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "day": "2026-한글" }))
                .is_err()
        );
        assert!(
            validate_arguments_against_source(
                "test_tool",
                &src,
                &json!({ "clock": "한글:00:00Z" })
            )
            .is_err()
        );
        assert!(
            validate_arguments_against_source(
                "test_tool",
                &src,
                &json!({ "email": "not-an-email" })
            )
            .is_err()
        );
        // const
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "kind": "v2" })).is_err()
        );
        // exclusiveMinimum / exclusiveMaximum / multipleOf
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "ratio": 0.0 })).is_err()
        );
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "ratio": 1.0 })).is_err()
        );
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "ratio": 0.3 })).is_err()
        );
        // uniqueItems
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "tags": ["a", "a"] }))
                .is_err()
        );
        // minProperties / maxProperties
        assert!(
            validate_arguments_against_source("test_tool", &src, &json!({ "meta": {} })).is_err()
        );
        assert!(
            validate_arguments_against_source(
                "test_tool",
                &src,
                &json!({ "meta": { "a": 1, "b": 2, "c": 3 } })
            )
            .is_err()
        );
    }

    #[test]
    fn strict_profile_withholds_blocked_tool_instead_of_failing_open() {
        let mut catalog = crate::schemas::CompiledToolCatalog {
            tools: Vec::new(),
            source_schemas: BTreeMap::new(),
            decoders: BTreeMap::new(),
            blocked_tools: BTreeMap::new(),
        };
        let open_map_schema = json!({
            "type": "object",
            "properties": {
                "labels": {
                    "type": "object",
                    "additionalProperties": { "type": "string" }
                }
            },
            "required": ["labels"],
            "additionalProperties": false
        });
        let accepted = crate::schemas::push_compiled_tool(
            &mut catalog,
            "android_open_map_test".into(),
            Some("Test".into()),
            "Blocked under OpenAI strict".into(),
            open_map_schema,
            None,
            None,
            SchemaProfile::OpenAi,
        );
        assert!(!accepted);
        assert!(catalog.tools.is_empty());
        assert!(catalog.blocked_tools.contains_key("android_open_map_test"));
        assert!(
            catalog.blocked_tools["android_open_map_test"]
                .iter()
                .any(|d| d.code == "OPEN_OBJECT_UNSUPPORTED_IN_STRICT")
        );
    }

    #[test]
    fn batch_step_and_canvas_action_parity_with_core_structs() {
        let catalog =
            crate::schemas::build_compiled_tool_catalog("android_", true, SchemaProfile::StrictMcp);
        assert!(catalog.blocked_tools.is_empty());

        // Verify every caller-facing AndroidAction & ObserveOptions field is accepted in android_batch.
        let batch_schema = &catalog.source_schemas["android_batch"];
        let action_json = serde_json::to_value(agent_android_core::AndroidAction {
            action: "tap".into(),
            ..Default::default()
        })
        .unwrap();
        let observe_json =
            serde_json::to_value(agent_android_core::ObserveOptions::default()).unwrap();
        let step_props = batch_schema["properties"]["steps"]["items"]["properties"]
            .as_object()
            .unwrap();
        let internal_only = ["restrict_output_to_runtime", "no_clipboard_no_argv"];
        for key in action_json.as_object().unwrap().keys() {
            if internal_only.contains(&key.as_str()) {
                continue;
            }
            assert!(
                step_props.contains_key(key),
                "BatchStepSchema missing AndroidAction field '{key}'"
            );
        }
        for key in observe_json.as_object().unwrap().keys() {
            if internal_only.contains(&key.as_str()) {
                continue;
            }
            assert!(
                step_props.contains_key(key),
                "BatchStepSchema missing ObserveOptions field '{key}'"
            );
        }

        // Verify Layer-4 accepts a realistic batch with all previously-rejected fields!
        let rich_batch = json!({
            "steps": [
                { "action": "set_slider", "percent": 50.0, "value": 5.0 },
                { "action": "display_power", "power_on": true },
                { "action": "pinch", "scale": 1.5 },
                { "action": "svg_path", "svg_path": "M 0 0 L 10 10", "gap_ms": 20 },
                { "action": "scroll", "until": "label=Done", "max_steps": 5, "verify": true },
                { "action": "stroke", "points": [[100, 200], [300, 400]] },
                { "action": "stroke", "points": [{"x": 100, "y": 200}, {"x": 300, "y": 400}] },
                { "action": "strokes", "strokes": [{"points": [[1, 2], [3, 4]]}] },
                { "action": "multi_touch", "touch_plan": { "fingers": [] } },
                { "action": "type_text", "text": "hi", "type_method": "adb", "dismiss_ime": true },
                { "action": "launch_app", "package": "com.example", "component": ".Main", "clear_task": true },
                { "action": "tap", "observation_id": "obs_1", "selector": {"label": "OK"} },
                { "action": "observe", "wait_stable": true, "elements_mode": "ax", "max_dim": 720, "region": {"x": 0, "y": 0, "width": 100, "height": 100} }
            ]
        });
        assert!(
            validate_arguments_against_source("android_batch", batch_schema, &rich_batch).is_ok(),
            "Layer-4 rejected valid rich android_batch payload: {:?}",
            validate_arguments_against_source("android_batch", batch_schema, &rich_batch)
        );

        // Verify every CanvasActionItem field is accepted in android_canvas.
        let canvas_schema = &catalog.source_schemas["android_canvas"];
        let canvas_item_json =
            serde_json::to_value(agent_android_core::CanvasActionItem::default()).unwrap();
        let canvas_props = canvas_schema["properties"]["actions"]["items"]["properties"]
            .as_object()
            .unwrap();
        for key in canvas_item_json.as_object().unwrap().keys() {
            assert!(
                canvas_props.contains_key(key),
                "CanvasActionSchema missing CanvasActionItem field '{key}'"
            );
        }
        assert!(
            validate_arguments_against_source(
                "android_canvas",
                canvas_schema,
                &json!({
                    "op": "act",
                    "actions": [
                        { "action": "tap", "target": "a", "selector": {"label": "OK"} },
                        { "action": "tap", "target": "a", "selector": "label=OK" }
                    ]
                })
            )
            .is_ok()
        );
    }
}
