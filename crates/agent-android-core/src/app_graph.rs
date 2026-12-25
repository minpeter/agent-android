//! Pure-Rust flat-JSONL AppGraph navigation cache and procedural MemoryStore.
//!
//! - [`AppGraph`] models observed Android screens ([`ScreenFingerprint`], [`AppGraphNode`]) and
//!   verified UI transitions ([`AppGraphEdge`]), providing BFS shortest-path routing
//!   ([`AppGraph::find_path`]) without any external graph/DB crate.
//! - [`AppGraphStore`] persists graph updates in append-only `0600` JSONL files with
//!   malformed-line resilience and symlink refusal.
//! - [`ProceduralMemory`] / [`MemoryStore`] tracks package-scoped task outcomes and ranks
//!   recalled procedures by Laplace-smoothed success rate, recency, and optional query relevance,
//!   persisted as `0600` JSONL.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use agent_android_protocol::AxNode;
use agent_android_vision::UiElement;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::runtime_paths::{ensure_private_dir, write_private_bytes};
use crate::selector::fuzzy_text_similarity;

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn ensure_not_symlink(path: &Path) -> CoreResult<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "UNSAFE_FILE_PATH",
            format!("Refusing symlink persistence path: {}", path.display()),
        ));
    }
    Ok(())
}

fn append_private_jsonl_line(path: &Path, line: &str) -> CoreResult<()> {
    ensure_not_symlink(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        ensure_private_dir(parent)?;
    }

    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    file.write_all(line.as_bytes())?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// AppGraph
// ---------------------------------------------------------------------------

/// Deterministic structural fingerprint of an observed Android screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenFingerprint {
    /// Short deterministic hex digest (16 hex chars / 64 bits from SHA-256).
    pub id: String,
    pub package: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activity: Option<String>,
    /// Normalized sorted structural tokens (`role|resource_id|label_hint`) used to derive `id`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signature_tokens: Vec<String>,
}

impl ScreenFingerprint {
    /// Build a deterministic fingerprint from package, optional activity, and structural tokens.
    pub fn new(
        package: impl Into<String>,
        activity: Option<String>,
        mut signature_tokens: Vec<String>,
    ) -> Self {
        let package = package.into().trim().to_string();
        let activity = activity
            .map(|a| a.trim().to_string())
            .filter(|a| !a.is_empty());
        signature_tokens.retain(|t| !t.trim().is_empty());
        signature_tokens.sort();
        signature_tokens.dedup();
        if signature_tokens.len() > 64 {
            signature_tokens.truncate(64);
        }

        let mut hasher = Sha256::new();
        hasher.update(b"agent-android-screen-v1\n");
        hasher.update(package.to_ascii_lowercase().as_bytes());
        hasher.update(b"\n");
        if let Some(ref act) = activity {
            hasher.update(act.to_ascii_lowercase().as_bytes());
        }
        hasher.update(b"\n");
        for tok in &signature_tokens {
            hasher.update(tok.as_bytes());
            hasher.update(b"\n");
        }
        let digest = hasher.finalize();
        let mut id = String::with_capacity(16);
        for b in &digest[..8] {
            use std::fmt::Write as _;
            let _ = write!(id, "{b:02x}");
        }

        Self {
            id,
            package,
            activity,
            signature_tokens,
        }
    }

    /// Derive a [`ScreenFingerprint`] from observed [`UiElement`]s.
    pub fn from_elements(
        package: impl Into<String>,
        activity: Option<String>,
        elements: &[UiElement],
    ) -> Self {
        let tokens: Vec<String> = elements
            .iter()
            .filter(|e| e.clickable || e.resource_id.is_some() || !e.label.trim().is_empty())
            .map(|e| {
                let role = e.role.trim().to_ascii_lowercase();
                let rid = e
                    .resource_id
                    .as_deref()
                    .map(|r| {
                        r.rsplit('/')
                            .next()
                            .unwrap_or(r)
                            .trim()
                            .to_ascii_lowercase()
                    })
                    .unwrap_or_default();
                let lbl: String = e
                    .label
                    .trim()
                    .to_ascii_lowercase()
                    .chars()
                    .take(24)
                    .collect();
                format!("{role}|{rid}|{lbl}")
            })
            .collect();
        Self::new(package, activity, tokens)
    }

    /// Derive a [`ScreenFingerprint`] from raw [`AxNode`]s.
    pub fn from_ax_nodes(
        package: impl Into<String>,
        activity: Option<String>,
        nodes: &[AxNode],
    ) -> Self {
        let tokens: Vec<String> = nodes
            .iter()
            .filter(|n| {
                n.clickable
                    || !n.resource_id.trim().is_empty()
                    || !n.label.trim().is_empty()
                    || !n.text.trim().is_empty()
            })
            .map(|n| {
                let role = n.role.trim().to_ascii_lowercase();
                let rid = n
                    .resource_id
                    .rsplit('/')
                    .next()
                    .unwrap_or(&n.resource_id)
                    .trim()
                    .to_ascii_lowercase();
                let raw_lbl = if !n.label.trim().is_empty() {
                    n.label.trim()
                } else {
                    n.text.trim()
                };
                let lbl: String = raw_lbl.to_ascii_lowercase().chars().take(24).collect();
                format!("{role}|{rid}|{lbl}")
            })
            .collect();
        Self::new(package, activity, tokens)
    }
}

/// A unique screen vertex in [`AppGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppGraphNode {
    pub screen_id: String,
    pub fingerprint: ScreenFingerprint,
    pub package: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_labels: Vec<String>,
    #[serde(default = "default_one_u64")]
    pub visit_count: u64,
    #[serde(default)]
    pub first_seen_ms: u64,
    #[serde(default)]
    pub last_seen_ms: u64,
}

const fn default_one_u64() -> u64 {
    1
}

impl AppGraphNode {
    pub fn from_fingerprint(
        fingerprint: ScreenFingerprint,
        title: Option<String>,
        sample_labels: Vec<String>,
    ) -> Self {
        let now = now_epoch_ms();
        Self {
            screen_id: fingerprint.id.clone(),
            package: fingerprint.package.clone(),
            activity: fingerprint.activity.clone(),
            fingerprint,
            title,
            sample_labels,
            visit_count: 1,
            first_seen_ms: now,
            last_seen_ms: now,
        }
    }
}

/// A directed UI transition between two observed screens in [`AppGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppGraphEdge {
    pub from_screen_id: String,
    pub to_screen_id: String,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_label: Option<String>,
    #[serde(default)]
    pub success_count: u64,
    #[serde(default)]
    pub failure_count: u64,
    #[serde(default)]
    pub avg_duration_ms: u64,
    #[serde(default)]
    pub last_used_ms: u64,
}

impl AppGraphEdge {
    /// Edge reliability score in `[0.0, 1.0]` using Laplace smoothing.
    pub fn reliability(&self) -> f64 {
        (self.success_count as f64 + 1.0)
            / (self.success_count as f64 + self.failure_count as f64 + 2.0)
    }

    fn key(&self) -> (String, String, String, String) {
        let sel_str = self
            .selector
            .as_ref()
            .and_then(|v| serde_json::to_string(v).ok())
            .unwrap_or_default();
        (
            self.from_screen_id.clone(),
            self.to_screen_id.clone(),
            self.action.clone(),
            sel_str,
        )
    }
}

/// Pure-Rust in-memory directed navigation graph across observed app screens.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AppGraph {
    pub nodes: BTreeMap<String, AppGraphNode>,
    pub edges: Vec<AppGraphEdge>,
}

impl AppGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn get_node(&self, screen_id: &str) -> Option<&AppGraphNode> {
        self.nodes.get(screen_id)
    }

    /// Insert or merge a screen node, incrementing `visit_count` and refreshing timestamps/labels.
    pub fn upsert_node(&mut self, mut node: AppGraphNode) -> &AppGraphNode {
        let now = if node.last_seen_ms == 0 {
            now_epoch_ms()
        } else {
            node.last_seen_ms
        };
        if node.first_seen_ms == 0 {
            node.first_seen_ms = now;
        }
        node.last_seen_ms = now;
        let id = node.screen_id.clone();

        self.nodes
            .entry(id.clone())
            .and_modify(|existing| {
                existing.visit_count = existing.visit_count.saturating_add(node.visit_count.max(1));
                existing.last_seen_ms = existing.last_seen_ms.max(node.last_seen_ms);
                if existing.title.is_none() {
                    existing.title = node.title.clone();
                }
                if existing.activity.is_none() {
                    existing.activity = node.activity.clone();
                }
                if existing.sample_labels.is_empty() && !node.sample_labels.is_empty() {
                    existing.sample_labels = node.sample_labels.clone();
                }
            })
            .or_insert(node);

        self.nodes.get(&id).expect("node just inserted")
    }

    /// Record or merge a directed transition edge between two screens.
    #[allow(clippy::too_many_arguments)]
    pub fn record_transition(
        &mut self,
        from_screen_id: impl Into<String>,
        to_screen_id: impl Into<String>,
        action: impl Into<String>,
        selector: Option<Value>,
        target_label: Option<String>,
        succeeded: bool,
        duration_ms: u64,
    ) -> AppGraphEdge {
        let now = now_epoch_ms();
        let candidate = AppGraphEdge {
            from_screen_id: from_screen_id.into(),
            to_screen_id: to_screen_id.into(),
            action: action.into(),
            selector,
            target_label,
            success_count: u64::from(succeeded),
            failure_count: u64::from(!succeeded),
            avg_duration_ms: duration_ms,
            last_used_ms: now,
        };
        self.merge_edge(candidate)
    }

    /// Merge an [`AppGraphEdge`] record (used both for live recording and JSONL replay).
    pub fn merge_edge(&mut self, incoming: AppGraphEdge) -> AppGraphEdge {
        let key = incoming.key();
        if let Some(existing) = self.edges.iter_mut().find(|e| e.key() == key) {
            let prev_total = existing
                .success_count
                .saturating_add(existing.failure_count);
            let add_total = incoming
                .success_count
                .saturating_add(incoming.failure_count)
                .max(1);
            let new_total = prev_total.saturating_add(add_total);
            existing.success_count = existing
                .success_count
                .saturating_add(incoming.success_count);
            existing.failure_count = existing
                .failure_count
                .saturating_add(incoming.failure_count);
            existing.avg_duration_ms = existing
                .avg_duration_ms
                .saturating_mul(prev_total)
                .saturating_add(incoming.avg_duration_ms.saturating_mul(add_total))
                .checked_div(new_total)
                .unwrap_or(incoming.avg_duration_ms);
            existing.last_used_ms = existing.last_used_ms.max(incoming.last_used_ms);
            if existing.target_label.is_none() {
                existing.target_label = incoming.target_label;
            }
            return existing.clone();
        }
        self.edges.push(incoming.clone());
        incoming
    }

    /// Return outgoing edges from `screen_id`, ordered by reliability descending then recency.
    pub fn outgoing_edges(&self, screen_id: &str) -> Vec<&AppGraphEdge> {
        let mut out: Vec<&AppGraphEdge> = self
            .edges
            .iter()
            .filter(|e| e.from_screen_id == screen_id)
            .collect();
        out.sort_by(|a, b| {
            b.reliability()
                .total_cmp(&a.reliability())
                .then_with(|| b.last_used_ms.cmp(&a.last_used_ms))
        });
        out
    }

    /// Return all nodes belonging to `package` (case-insensitive exact match).
    pub fn nodes_for_package(&self, package: &str) -> Vec<&AppGraphNode> {
        let needle = package.trim().to_ascii_lowercase();
        self.nodes
            .values()
            .filter(|n| n.package.to_ascii_lowercase() == needle)
            .collect()
    }

    /// Find the shortest verified transition sequence from `from` to `to` using BFS.
    ///
    /// - Returns `Some(vec![])` if `from == to`.
    /// - Skips edges with zero recorded successes (`success_count == 0`).
    /// - Among edges between the same pair of screens, prefers the highest-reliability / most-recent edge.
    pub fn find_path(&self, from: &str, to: &str) -> Option<Vec<AppGraphEdge>> {
        if from == to {
            return Some(Vec::new());
        }
        if !self.nodes.contains_key(from) && !self.edges.iter().any(|e| e.from_screen_id == from) {
            return None;
        }

        // Build adjacency choosing the strongest edge for each (u, v) pair.
        let mut adj: HashMap<&str, Vec<&AppGraphEdge>> = HashMap::new();
        for edge in &self.edges {
            if edge.success_count == 0 {
                continue;
            }
            adj.entry(edge.from_screen_id.as_str())
                .or_default()
                .push(edge);
        }
        for list in adj.values_mut() {
            list.sort_by(|a, b| {
                b.reliability()
                    .total_cmp(&a.reliability())
                    .then_with(|| b.last_used_ms.cmp(&a.last_used_ms))
                    .then_with(|| a.to_screen_id.cmp(&b.to_screen_id))
            });
        }

        let mut queue: VecDeque<&str> = VecDeque::new();
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut parent: HashMap<&str, (&str, &AppGraphEdge)> = HashMap::new();

        visited.insert(from);
        queue.push_back(from);

        while let Some(curr) = queue.pop_front() {
            let Some(neighbors) = adj.get(curr) else {
                continue;
            };
            for edge in neighbors {
                let next = edge.to_screen_id.as_str();
                if !visited.insert(next) {
                    continue;
                }
                parent.insert(next, (curr, edge));
                if next == to {
                    let mut path = Vec::new();
                    let mut cursor = to;
                    while cursor != from {
                        let (prev, via) = parent[cursor];
                        path.push((*via).clone());
                        cursor = prev;
                    }
                    path.reverse();
                    return Some(path);
                }
                queue.push_back(next);
            }
        }
        None
    }
}

/// Append-only JSONL record stored on disk by [`AppGraphStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AppGraphRecord {
    Node(AppGraphNode),
    Edge(AppGraphEdge),
}

/// Diagnostic summary returned when loading an [`AppGraphStore`] JSONL file.
#[derive(Debug, Clone)]
pub struct AppGraphLoadReport {
    pub graph: AppGraph,
    pub loaded_records: usize,
    pub malformed_lines: usize,
}

/// Flat-JSONL `0600` private file store for [`AppGraph`].
#[derive(Debug, Clone)]
pub struct AppGraphStore {
    path: PathBuf,
}

impl AppGraphStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load an [`AppGraph`] from the JSONL file, gracefully skipping any malformed/truncated lines.
    /// Returns an empty graph if the file does not exist yet.
    pub fn load(&self) -> CoreResult<AppGraph> {
        Ok(self.load_with_report()?.graph)
    }

    /// Load an [`AppGraph`] along with record and malformed-line counts.
    pub fn load_with_report(&self) -> CoreResult<AppGraphLoadReport> {
        ensure_not_symlink(&self.path)?;
        if !self.path.exists() {
            return Ok(AppGraphLoadReport {
                graph: AppGraph::new(),
                loaded_records: 0,
                malformed_lines: 0,
            });
        }
        let file = fs::File::open(&self.path)?;
        let reader = BufReader::new(file);
        let mut graph = AppGraph::new();
        let mut loaded_records = 0usize;
        let mut malformed_lines = 0usize;

        for line_res in reader.lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => {
                    malformed_lines += 1;
                    continue;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<AppGraphRecord>(trimmed) {
                Ok(AppGraphRecord::Node(node)) => {
                    graph.upsert_node(node);
                    loaded_records += 1;
                }
                Ok(AppGraphRecord::Edge(edge)) => {
                    graph.merge_edge(edge);
                    loaded_records += 1;
                }
                Err(_) => {
                    malformed_lines += 1;
                }
            }
        }

        Ok(AppGraphLoadReport {
            graph,
            loaded_records,
            malformed_lines,
        })
    }

    /// Append a single [`AppGraphNode`] record to the `0600` JSONL file.
    pub fn append_node(&self, node: &AppGraphNode) -> CoreResult<()> {
        let rec = AppGraphRecord::Node(node.clone());
        let line = serde_json::to_string(&rec)?;
        append_private_jsonl_line(&self.path, &line)
    }

    /// Append a single [`AppGraphEdge`] record to the `0600` JSONL file.
    pub fn append_edge(&self, edge: &AppGraphEdge) -> CoreResult<()> {
        let rec = AppGraphRecord::Edge(edge.clone());
        let line = serde_json::to_string(&rec)?;
        append_private_jsonl_line(&self.path, &line)
    }

    /// Atomically compact and persist the full [`AppGraph`] snapshot as `0600` JSONL.
    pub fn save_snapshot(&self, graph: &AppGraph) -> CoreResult<()> {
        let mut buf = String::new();
        for node in graph.nodes.values() {
            let line = serde_json::to_string(&AppGraphRecord::Node(node.clone()))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        for edge in &graph.edges {
            let line = serde_json::to_string(&AppGraphRecord::Edge(edge.clone()))?;
            buf.push_str(&line);
            buf.push('\n');
        }
        write_private_bytes(&self.path, buf.as_bytes())
    }
}

// ---------------------------------------------------------------------------
// Procedural MemoryStore
// ---------------------------------------------------------------------------

/// A single learned procedural memory entry scoped to an Android package and task pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub package: String,
    pub task_pattern: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub action_sequence: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selector_hints: Vec<String>,
    #[serde(default)]
    pub successes: u64,
    #[serde(default)]
    pub failures: u64,
    #[serde(default)]
    pub avg_duration_ms: u64,
    #[serde(default)]
    pub created_at_ms: u64,
    #[serde(default)]
    pub last_used_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl MemoryEntry {
    /// Deterministic ID derived from `(package, normalized_task_pattern)`.
    pub fn derive_id(package: &str, task_pattern: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"agent-android-memory-v1\n");
        hasher.update(package.trim().to_ascii_lowercase().as_bytes());
        hasher.update(b"\n");
        hasher.update(task_pattern.trim().to_ascii_lowercase().as_bytes());
        let digest = hasher.finalize();
        let mut id = String::with_capacity(16);
        for b in &digest[..8] {
            use std::fmt::Write as _;
            let _ = write!(id, "{b:02x}");
        }
        id
    }

    /// Raw empirical success rate in `[0.0, 1.0]`.
    pub fn success_rate(&self) -> f64 {
        let total = self.successes.saturating_add(self.failures);
        if total == 0 {
            0.0
        } else {
            self.successes as f64 / total as f64
        }
    }

    /// Laplace-smoothed reliability score in `(0.0, 1.0)` favoring proven repeated successes.
    pub fn smoothed_success_rate(&self) -> f64 {
        (self.successes as f64 + 1.0) / (self.successes as f64 + self.failures as f64 + 2.0)
    }
}

/// Scored recall hit returned by [`ProceduralMemory::recall_for_package`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecalledMemory {
    pub entry: MemoryEntry,
    pub score: f64,
    pub success_rate: f64,
    pub recency_score: f64,
    pub query_relevance: f64,
}

/// Pure-Rust in-memory procedural memory store with success-rate + recency + relevance ranking.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProceduralMemory {
    entries: BTreeMap<String, MemoryEntry>,
}

impl ProceduralMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> Vec<&MemoryEntry> {
        self.entries.values().collect()
    }

    pub fn get(&self, id: &str) -> Option<&MemoryEntry> {
        self.entries.get(id)
    }

    /// Record a task execution outcome for `(package, task_pattern)`, merging statistics if an
    /// entry already exists.
    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &mut self,
        package: impl Into<String>,
        task_pattern: impl Into<String>,
        action_sequence: Vec<String>,
        selector_hints: Vec<String>,
        succeeded: bool,
        duration_ms: u64,
        timestamp_ms: Option<u64>,
    ) -> MemoryEntry {
        let package = package.into().trim().to_string();
        let task_pattern = task_pattern.into().trim().to_string();
        let now = timestamp_ms.unwrap_or_else(now_epoch_ms);
        let id = MemoryEntry::derive_id(&package, &task_pattern);

        let incoming = MemoryEntry {
            id: id.clone(),
            package,
            task_pattern,
            action_sequence,
            selector_hints,
            successes: u64::from(succeeded),
            failures: u64::from(!succeeded),
            avg_duration_ms: duration_ms,
            created_at_ms: now,
            last_used_ms: now,
            tags: Vec::new(),
            notes: None,
        };
        self.merge_entry(incoming)
    }

    /// Merge a [`MemoryEntry`] delta (used for both live updates and append-only JSONL replay).
    pub fn merge_entry(&mut self, incoming: MemoryEntry) -> MemoryEntry {
        let id = if incoming.id.trim().is_empty() {
            MemoryEntry::derive_id(&incoming.package, &incoming.task_pattern)
        } else {
            incoming.id.clone()
        };

        if let Some(existing) = self.entries.get_mut(&id) {
            let prev_total = existing.successes.saturating_add(existing.failures);
            let add_total = incoming.successes.saturating_add(incoming.failures).max(1);
            let new_total = prev_total.saturating_add(add_total);
            existing.successes = existing.successes.saturating_add(incoming.successes);
            existing.failures = existing.failures.saturating_add(incoming.failures);
            existing.avg_duration_ms = existing
                .avg_duration_ms
                .saturating_mul(prev_total)
                .saturating_add(incoming.avg_duration_ms.saturating_mul(add_total))
                .checked_div(new_total)
                .unwrap_or(incoming.avg_duration_ms);
            existing.created_at_ms = if existing.created_at_ms == 0 {
                incoming.created_at_ms
            } else if incoming.created_at_ms == 0 {
                existing.created_at_ms
            } else {
                existing.created_at_ms.min(incoming.created_at_ms)
            };
            existing.last_used_ms = existing.last_used_ms.max(incoming.last_used_ms);
            // Prefer replacing action sequence on verified success, or if previously empty.
            if (incoming.successes > 0 || existing.action_sequence.is_empty())
                && !incoming.action_sequence.is_empty()
            {
                existing.action_sequence = incoming.action_sequence;
            }
            for hint in incoming.selector_hints {
                if !hint.trim().is_empty() && !existing.selector_hints.contains(&hint) {
                    existing.selector_hints.push(hint);
                }
            }
            for tag in incoming.tags {
                if !tag.trim().is_empty() && !existing.tags.contains(&tag) {
                    existing.tags.push(tag);
                }
            }
            if incoming.notes.is_some() {
                existing.notes = incoming.notes;
            }
            return existing.clone();
        }

        let mut stored = incoming;
        stored.id = id.clone();
        self.entries.insert(id, stored.clone());
        stored
    }

    /// Recall procedural memories for `package`, ranked by combined success-rate, recency, and
    /// optional `query` similarity.
    pub fn recall_for_package(
        &self,
        package: &str,
        query: Option<&str>,
        limit: usize,
        now_ms: Option<u64>,
    ) -> Vec<RecalledMemory> {
        let pkg_needle = package.trim().to_ascii_lowercase();
        let pkg_dot = format!("{pkg_needle}.");
        let now = now_ms.unwrap_or_else(now_epoch_ms);
        let query_clean = query.map(str::trim).filter(|q| !q.is_empty());

        const HALF_LIFE_MS: f64 = 14.0 * 24.0 * 60.0 * 60.0 * 1_000.0; // 14 days

        let mut hits: Vec<RecalledMemory> = self
            .entries
            .values()
            .filter(|e| {
                let ep = e.package.to_ascii_lowercase();
                ep == pkg_needle || ep.starts_with(&pkg_dot)
            })
            .map(|e| {
                let success_rate = e.smoothed_success_rate();
                let age_ms = now.saturating_sub(e.last_used_ms) as f64;
                let recency_score = 1.0 / (1.0 + (age_ms / HALF_LIFE_MS));

                let query_relevance = match query_clean {
                    Some(q) => {
                        let base_sim = fuzzy_text_similarity(q, &e.task_pattern);
                        let hint_sim = e
                            .selector_hints
                            .iter()
                            .chain(e.tags.iter())
                            .map(|h| fuzzy_text_similarity(q, h))
                            .fold(0.0_f64, f64::max);
                        base_sim.max(hint_sim * 0.9)
                    }
                    None => 1.0,
                };

                let score = if query_clean.is_some() {
                    0.45 * success_rate + 0.20 * recency_score + 0.35 * query_relevance
                } else {
                    0.65 * success_rate + 0.35 * recency_score
                };

                RecalledMemory {
                    entry: e.clone(),
                    score: (score * 10_000.0).round() / 10_000.0,
                    success_rate: (success_rate * 10_000.0).round() / 10_000.0,
                    recency_score: (recency_score * 10_000.0).round() / 10_000.0,
                    query_relevance: (query_relevance * 10_000.0).round() / 10_000.0,
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.entry.last_used_ms.cmp(&a.entry.last_used_ms))
                .then_with(|| a.entry.id.cmp(&b.entry.id))
        });

        if limit > 0 && hits.len() > limit {
            hits.truncate(limit);
        }
        hits
    }
}

/// Diagnostic summary returned when loading a [`MemoryStore`] JSONL file.
#[derive(Debug, Clone)]
pub struct MemoryLoadReport {
    pub memory: ProceduralMemory,
    pub loaded_records: usize,
    pub malformed_lines: usize,
}

/// Flat-JSONL `0600` private file store for [`ProceduralMemory`].
#[derive(Debug, Clone)]
pub struct MemoryStore {
    path: PathBuf,
}

impl MemoryStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load [`ProceduralMemory`] from the JSONL file, gracefully skipping malformed lines.
    pub fn load(&self) -> CoreResult<ProceduralMemory> {
        Ok(self.load_with_report()?.memory)
    }

    /// Load [`ProceduralMemory`] along with record and malformed-line counts.
    pub fn load_with_report(&self) -> CoreResult<MemoryLoadReport> {
        ensure_not_symlink(&self.path)?;
        if !self.path.exists() {
            return Ok(MemoryLoadReport {
                memory: ProceduralMemory::new(),
                loaded_records: 0,
                malformed_lines: 0,
            });
        }
        let file = fs::File::open(&self.path)?;
        let reader = BufReader::new(file);
        let mut memory = ProceduralMemory::new();
        let mut loaded_records = 0usize;
        let mut malformed_lines = 0usize;

        for line_res in reader.lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => {
                    malformed_lines += 1;
                    continue;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<MemoryEntry>(trimmed) {
                Ok(entry) => {
                    memory.merge_entry(entry);
                    loaded_records += 1;
                }
                Err(_) => {
                    malformed_lines += 1;
                }
            }
        }

        Ok(MemoryLoadReport {
            memory,
            loaded_records,
            malformed_lines,
        })
    }

    /// Append a single [`MemoryEntry`] outcome delta to the `0600` JSONL file.
    pub fn append_entry(&self, entry: &MemoryEntry) -> CoreResult<()> {
        let line = serde_json::to_string(entry)?;
        append_private_jsonl_line(&self.path, &line)
    }

    /// Record an outcome directly to disk (append-only `0600` JSONL) and return the delta entry.
    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &self,
        package: impl Into<String>,
        task_pattern: impl Into<String>,
        action_sequence: Vec<String>,
        selector_hints: Vec<String>,
        succeeded: bool,
        duration_ms: u64,
        timestamp_ms: Option<u64>,
    ) -> CoreResult<MemoryEntry> {
        let mut mem = ProceduralMemory::new();
        let delta = mem.record_outcome(
            package,
            task_pattern,
            action_sequence,
            selector_hints,
            succeeded,
            duration_ms,
            timestamp_ms,
        );
        self.append_entry(&delta)?;
        Ok(delta)
    }

    /// Atomically compact and persist the full [`ProceduralMemory`] snapshot as `0600` JSONL.
    pub fn save_snapshot(&self, memory: &ProceduralMemory) -> CoreResult<()> {
        let mut buf = String::new();
        for entry in memory.entries() {
            let line = serde_json::to_string(entry)?;
            buf.push_str(&line);
            buf.push('\n');
        }
        write_private_bytes(&self.path, buf.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_android_vision::BBox;
    use serde_json::json;

    fn sample_el(label: &str, rid: &str) -> UiElement {
        UiElement {
            element_ref: "@e1".into(),
            role: "button".into(),
            label: label.into(),
            bounds: BBox::new(100, 200, 200, 80),
            center: (200, 240),
            clickable: true,
            enabled: true,
            focused: false,
            selected: false,
            checked: false,
            resource_id: Some(rid.into()),
            package: Some("com.android.settings".into()),
            source: "ax".into(),
            confidence: Some(1.0),
        }
    }

    #[test]
    fn screen_fingerprint_is_order_independent_and_package_sensitive() {
        let e1 = sample_el("Network & internet", "com.android.settings:id/net");
        let e2 = sample_el("Bluetooth", "com.android.settings:id/bt");
        let fp_a = ScreenFingerprint::from_elements(
            "com.android.settings",
            Some(".SettingsHomepageActivity".into()),
            &[e1.clone(), e2.clone()],
        );
        let fp_b = ScreenFingerprint::from_elements(
            "com.android.settings",
            Some(".SettingsHomepageActivity".into()),
            &[e2, e1.clone()],
        );
        let fp_other_pkg = ScreenFingerprint::from_elements(
            "com.example.other",
            Some(".SettingsHomepageActivity".into()),
            &[e1],
        );
        assert_eq!(fp_a.id, fp_b.id);
        assert_eq!(fp_a.id.len(), 16);
        assert_ne!(fp_a.id, fp_other_pkg.id);
    }

    #[test]
    fn app_graph_bfs_finds_shortest_verified_path_and_handles_cycles() {
        let mut g = AppGraph::new();
        for name in ["home", "settings", "network", "wifi", "about"] {
            let fp = ScreenFingerprint::new(
                "com.android.settings",
                Some(name.into()),
                vec![name.into()],
            );
            g.upsert_node(AppGraphNode {
                screen_id: name.into(),
                fingerprint: fp,
                package: "com.android.settings".into(),
                activity: Some(name.into()),
                title: Some(name.into()),
                sample_labels: vec![name.into()],
                visit_count: 1,
                first_seen_ms: 100,
                last_seen_ms: 100,
            });
        }

        // Longer route: home -> about -> settings -> network -> wifi (4 hops)
        g.record_transition(
            "home",
            "about",
            "tap",
            Some(json!({"text": "About"})),
            Some("About".into()),
            true,
            40,
        );
        g.record_transition("about", "settings", "back", None, None, true, 30);
        g.record_transition(
            "settings",
            "network",
            "tap",
            Some(json!({"text": "Network"})),
            Some("Network".into()),
            true,
            50,
        );
        g.record_transition(
            "network",
            "wifi",
            "tap",
            Some(json!({"text": "Wi-Fi"})),
            Some("Wi-Fi".into()),
            true,
            45,
        );
        // Cycle back to home
        g.record_transition("wifi", "home", "home", None, None, true, 20);
        // Failed direct shortcut (must be ignored because success_count == 0)
        g.record_transition(
            "home",
            "wifi",
            "tap",
            Some(json!({"text": "Broken"})),
            None,
            false,
            15,
        );
        // Shorter verified route: home -> settings -> network -> wifi (3 hops)
        g.record_transition(
            "home",
            "settings",
            "launch",
            None,
            Some("Settings".into()),
            true,
            80,
        );

        let path = g.find_path("home", "wifi").expect("path must exist");
        assert_eq!(path.len(), 3);
        assert_eq!(path[0].to_screen_id, "settings");
        assert_eq!(path[1].to_screen_id, "network");
        assert_eq!(path[2].to_screen_id, "wifi");

        assert_eq!(g.find_path("home", "home"), Some(vec![]));
        assert_eq!(g.find_path("home", "nonexistent"), None);
    }

    #[test]
    fn app_graph_store_persists_0600_jsonl_and_skips_malformed_lines() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("app_graph.jsonl");
        let store = AppGraphStore::new(&path);

        let fp_a = ScreenFingerprint::new(
            "com.example.shop",
            Some(".Home".into()),
            vec!["button|cart|cart".into()],
        );
        let fp_b = ScreenFingerprint::new(
            "com.example.shop",
            Some(".Cart".into()),
            vec!["button|checkout|checkout".into()],
        );
        let node_a =
            AppGraphNode::from_fingerprint(fp_a.clone(), Some("Home".into()), vec!["Cart".into()]);
        let node_b = AppGraphNode::from_fingerprint(
            fp_b.clone(),
            Some("Cart".into()),
            vec!["Checkout".into()],
        );

        store.append_node(&node_a).unwrap();
        store.append_node(&node_b).unwrap();
        store
            .append_edge(&AppGraphEdge {
                from_screen_id: fp_a.id.clone(),
                to_screen_id: fp_b.id.clone(),
                action: "tap".into(),
                selector: Some(json!({"text": "Cart"})),
                target_label: Some("Cart".into()),
                success_count: 2,
                failure_count: 0,
                avg_duration_ms: 42,
                last_used_ms: 1_700_000_000_000,
            })
            .unwrap();

        // Inject malformed/truncated JSONL line to verify resilience
        append_private_jsonl_line(&path, "{broken json line").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let report = store.load_with_report().unwrap();
        assert_eq!(report.loaded_records, 3);
        assert_eq!(report.malformed_lines, 1);
        assert_eq!(report.graph.node_count(), 2);
        assert_eq!(report.graph.edge_count(), 1);
        let route = report.graph.find_path(&fp_a.id, &fp_b.id).unwrap();
        assert_eq!(route.len(), 1);
        assert_eq!(route[0].action, "tap");

        // Snapshot compaction removes malformed lines and preserves graph
        store.save_snapshot(&report.graph).unwrap();
        let reloaded = store.load_with_report().unwrap();
        assert_eq!(reloaded.malformed_lines, 0);
        assert_eq!(reloaded.graph.node_count(), 2);
        assert_eq!(reloaded.graph.edge_count(), 1);
    }

    #[test]
    fn procedural_memory_and_store_rank_by_success_rate_recency_and_query() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("procedural_memory.jsonl");
        let store = MemoryStore::new(&path);

        let now = 1_750_000_000_000u64;
        let old = now - 60 * 24 * 60 * 60 * 1_000; // 60 days ago

        // Reliable recent entry (3 successes)
        for i in 0..3 {
            store
                .record_outcome(
                    "com.android.settings",
                    "toggle wifi off",
                    vec!["tap(Network & internet)".into(), "tap(Internet)".into()],
                    vec!["id:wifi_toggle".into()],
                    true,
                    120 + i * 10,
                    Some(now - 1_000),
                )
                .unwrap();
        }
        // Unreliable entry (0 successes, 3 failures)
        for _ in 0..3 {
            store
                .record_outcome(
                    "com.android.settings",
                    "toggle wifi via quick panel",
                    vec!["swipe(down)".into()],
                    vec!["text:Wi-Fi".into()],
                    false,
                    200,
                    Some(now),
                )
                .unwrap();
        }
        // Stale entry (1 success, 60 days old)
        store
            .record_outcome(
                "com.android.settings",
                "enable dark theme",
                vec!["tap(Display)".into(), "tap(Dark theme)".into()],
                vec!["id:dark_mode".into()],
                true,
                150,
                Some(old),
            )
            .unwrap();
        // Different package (should be filtered out)
        store
            .record_outcome(
                "org.fossify.notes",
                "create note",
                vec!["tap(New)".into()],
                vec![],
                true,
                90,
                Some(now),
            )
            .unwrap();

        // Inject corrupt line
        append_private_jsonl_line(&path, "not valid json").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = store.load_with_report().unwrap();
        assert_eq!(loaded.malformed_lines, 1);
        assert_eq!(loaded.memory.len(), 4);

        let recalled =
            loaded
                .memory
                .recall_for_package("com.android.settings", Some("wifi"), 5, Some(now));
        assert_eq!(recalled.len(), 3);
        // Reliable recent wifi entry must rank #1
        assert_eq!(recalled[0].entry.task_pattern, "toggle wifi off");
        assert_eq!(recalled[0].entry.successes, 3);
        assert!(recalled[0].score > recalled[1].score);

        // Without query, reliable recent entry beats both stale and failing entries
        let all_settings =
            loaded
                .memory
                .recall_for_package("com.android.settings", None, 2, Some(now));
        assert_eq!(all_settings.len(), 2);
        assert_eq!(all_settings[0].entry.task_pattern, "toggle wifi off");
    }
}
