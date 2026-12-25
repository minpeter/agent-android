//! Compact Aside-style indented Accessibility Tree DSL (`ax_dsl.rs`).
//!
//! Features:
//! - Single-pass Babel-style wrapper distiller (unwraps single-child unlabeled structural
//!   containers while hoisting `resource_id`, collapses name-repeating static text children,
//!   drops nameless decorative images).
//! - Semantic row grouping (folds single-control rows like `switch`/`checkbox`/`slider` +
//!   same-row labels into a single concise line) + O(N) `HintParts` duplicate-label
//!   disambiguation (`in:"<row>"`).
//! - `query` (substring / `/regex/` / `role:...`), `scope` (`@eN`), `interactive_only`,
//!   `max_depth` (`[+M children]`) while **preserving original `@eN` IDs**.
//! - 80/20 head-tail budget truncation (`max_lines`) so bottom CTAs (`Checkout`, `Confirm`,
//!   tab bars) survive long feeds.

use std::collections::{HashMap, HashSet};

use agent_android_protocol::AxNode;
use agent_android_vision::UiElement;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};

/// Rendering and filtering options for [`render_ax_dsl`] / [`render_ui_elements_dsl`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AxDslOptions {
    /// Substring, `/regex/`, or `role:<name>` filter (preserves active `@eN` refs).
    #[serde(default)]
    pub query: Option<String>,
    /// Optional `@eN` subtree scope (preserves active `@eN` refs).
    #[serde(default)]
    pub scope: Option<String>,
    /// Keep only interactive controls + nearest section/heading/row ancestors.
    #[serde(default)]
    pub interactive_only: bool,
    /// Collapse subtrees deeper than `max_depth` with `[+M children]`.
    #[serde(default)]
    pub max_depth: Option<usize>,
    /// Budget cap in rendered lines using 80% head / 20% tail truncation.
    #[serde(default)]
    pub max_lines: Option<usize>,
    /// Include compact `(cx,cy)` centers on ref lines.
    #[serde(default)]
    pub include_bounds: bool,
    /// Single-pass decorative wrapper hoisting (default: true).
    #[serde(default = "default_true")]
    pub hoist_wrappers: bool,
    /// Semantic single-control row folding + `in:"<row>"` disambiguation (default: true).
    #[serde(default = "default_true")]
    pub group_rows: bool,
}

/// High-level options for `AndroidClient::read_tree`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadTreeOptions {
    #[serde(default)]
    pub serial: Option<String>,
    #[serde(default)]
    pub display_id: Option<u32>,
    #[serde(default)]
    pub app_only: bool,
    #[serde(default)]
    pub interactive_only: bool,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub max_depth: Option<usize>,
    #[serde(default)]
    pub max_lines: Option<usize>,
    /// Diff mode: `"auto"` (default), `"full"`, or `"diff_only"`.
    #[serde(default)]
    pub diff_mode: Option<String>,
    #[serde(default)]
    pub include_bounds: bool,
    /// Wait up to 4s for transient AX loading indicators to clear (default: true).
    #[serde(default = "default_true")]
    pub settle_loading: bool,
}

const fn default_true() -> bool {
    true
}

impl AxDslOptions {
    pub fn compact_default() -> Self {
        Self {
            hoist_wrappers: true,
            group_rows: true,
            ..Self::default()
        }
    }
}

/// Metadata header emitted on line 1 of the compact AX DSL.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AxDslHeader {
    pub app: Option<String>,
    pub keyboard_visible: bool,
    pub snapshot_rev: Option<String>,
    pub viewport: Option<(u32, u32)>,
}

/// One structured line in the rendered AX tree (also consumed by [`crate::ax_diff`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxDslLine {
    pub depth: usize,
    pub element_ref: Option<String>,
    pub role: String,
    pub label: String,
    pub flags: Vec<String>,
    pub row_hint: Option<String>,
    pub package: Option<String>,
    pub rendered: String,
}

/// Complete compact AX tree snapshot returned by `ax_dsl`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AxDslSnapshot {
    pub header: String,
    pub tree: String,
    pub lines: Vec<AxDslLine>,
    pub focused_ref: Option<String>,
    pub total_nodes: usize,
    pub shown_nodes: usize,
    pub truncated_lines: usize,
}

#[derive(Debug, Clone)]
struct TreeNode {
    element_ref: Option<String>,
    role: String,
    label: String,
    value: Option<String>,
    resource_id: Option<String>,
    package: Option<String>,
    hint: Option<String>,
    error: Option<String>,
    state_desc: Option<String>,
    range: Option<(f64, f64, f64)>,
    bounds: (i32, i32, i32, i32),
    clickable: bool,
    enabled: bool,
    focused: bool,
    selected: bool,
    checked: bool,
    checkable: bool,
    scrollable: bool,
    can_scroll_forward: bool,
    can_scroll_backward: bool,
    password: bool,
    editable: bool,
    heading: bool,
    pane_title: Option<String>,
    children: Vec<TreeNode>,
    row_hint: Option<String>,
}

impl TreeNode {
    fn is_interactive(&self) -> bool {
        self.clickable
            || self.editable
            || self.checkable
            || self.checked
            || self.scrollable
            || matches!(
                self.role.as_str(),
                "button"
                    | "switch"
                    | "toggle"
                    | "checkbox"
                    | "radio"
                    | "input"
                    | "edittext"
                    | "slider"
                    | "tab"
                    | "link"
                    | "menuitem"
                    | "spinner"
            )
    }

    fn is_structural_wrapper(&self) -> bool {
        let generic_role = matches!(
            self.role.as_str(),
            "container" | "group" | "view" | "other" | "layout" | "frame"
        );
        generic_role
            && self.label.trim().is_empty()
            && self.value.is_none()
            && self.pane_title.is_none()
            && !self.clickable
            && !self.editable
            && !self.scrollable
            && !self.focused
            && !self.selected
            && !self.checked
            && !self.heading
    }

    fn is_nameless_decorative_image(&self) -> bool {
        matches!(self.role.as_str(), "image" | "imageview")
            && self.label.trim().is_empty()
            && self.hint.is_none()
            && !self.clickable
            && !self.focused
            && self.children.is_empty()
    }

    fn is_single_control_widget(&self) -> bool {
        matches!(
            self.role.as_str(),
            "switch" | "toggle" | "checkbox" | "radio" | "slider"
        )
    }
}

fn escape_inline(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\n' | '\r' | '\t' => out.push(' '),
            '"' => out.push('\''),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn canonical_role(node: &AxNode) -> String {
    let web = node.web_role.trim().to_ascii_lowercase();
    if !web.is_empty() {
        return match web.as_str() {
            "heading" => "heading".into(),
            "link" => "link".into(),
            "combobox" | "textbox" | "searchbox" => "input".into(),
            "tab" => "tab".into(),
            "listitem" => "row".into(),
            "button" => "button".into(),
            "checkbox" => "checkbox".into(),
            "switch" => "switch".into(),
            "radio" => "radio".into(),
            "slider" => "slider".into(),
            other => other.to_string(),
        };
    }
    if node.heading {
        return "heading".into();
    }
    let cls = node.class_name.to_ascii_lowercase();
    let role = node.role.trim().to_ascii_lowercase();
    if cls.contains("edittext") || role == "edittext" || role == "input" {
        return "input".into();
    }
    if cls.contains("switch") || role == "switch" || role == "toggle" {
        return "switch".into();
    }
    if cls.contains("checkbox") || role == "checkbox" {
        return "checkbox".into();
    }
    if cls.contains("radiobutton") || role == "radio" {
        return "radio".into();
    }
    if cls.contains("seekbar") || cls.contains("slider") || role == "slider" {
        return "slider".into();
    }
    if cls.contains("recyclerview") || cls.contains("listview") || cls.contains("scrollview") {
        return "list".into();
    }
    if cls.contains("webview") {
        return "webview".into();
    }
    if cls.contains("imageview") && !node.is_click_target() {
        return "image".into();
    }
    if role.is_empty() || role == "other" || role == "view" {
        if node.is_click_target() {
            "button".into()
        } else {
            "container".into()
        }
    } else {
        role
    }
}

fn build_forest_from_ax(nodes: &[AxNode]) -> Vec<TreeNode> {
    if nodes.is_empty() {
        return Vec::new();
    }
    // Reconstruct hierarchy using (window_id, depth) stack.
    let mut flat: Vec<(usize, TreeNode)> = Vec::with_capacity(nodes.len());
    for n in nodes {
        let lbl = [n.label.as_str(), n.text.as_str(), n.content_desc.as_str()]
            .into_iter()
            .map(escape_inline)
            .find(|s| !s.is_empty())
            .unwrap_or_default();
        let role = canonical_role(n);
        let editable = role == "input" || n.class_name.to_ascii_lowercase().contains("edittext");
        let value = if editable && !n.text.trim().is_empty() && n.text.trim() != n.hint.trim() {
            Some(escape_inline(&n.text))
        } else {
            None
        };
        let range = match (n.range_min, n.range_max, n.range_current) {
            (Some(mn), Some(mx), Some(cur)) => Some((mn, mx, cur)),
            _ => None,
        };
        flat.push((
            n.depth,
            TreeNode {
                element_ref: n.element_ref.clone(),
                role,
                label: lbl,
                value,
                resource_id: (!n.resource_id.trim().is_empty())
                    .then(|| n.resource_id.trim().to_string()),
                package: (!n.package.trim().is_empty()).then(|| n.package.trim().to_string()),
                hint: (!n.hint.trim().is_empty()).then(|| escape_inline(&n.hint)),
                error: (!n.error.trim().is_empty()).then(|| escape_inline(&n.error)),
                state_desc: (!n.state_desc.trim().is_empty()).then(|| escape_inline(&n.state_desc)),
                range,
                bounds: (n.bounds.x, n.bounds.y, n.bounds.width, n.bounds.height),
                clickable: n.is_click_target(),
                enabled: n.enabled,
                focused: n.focused,
                selected: n.selected,
                checked: n.checked,
                checkable: n.checkable,
                scrollable: n.scrollable || n.can_scroll_forward || n.can_scroll_backward,
                can_scroll_forward: n.can_scroll_forward,
                can_scroll_backward: n.can_scroll_backward,
                password: n.password,
                editable,
                heading: n.heading,
                pane_title: n
                    .pane_title
                    .as_deref()
                    .map(escape_inline)
                    .filter(|s| !s.is_empty()),
                children: Vec::new(),
                row_hint: None,
            },
        ));
    }

    // Build nested tree from depth-ordered pre-order sequence.
    let mut stack: Vec<(usize, TreeNode)> = Vec::new();
    let mut roots: Vec<TreeNode> = Vec::new();

    for (depth, node) in flat {
        while let Some(&(top_depth, _)) = stack.last() {
            if top_depth >= depth {
                let (_, finished) = stack.pop().unwrap();
                if let Some((_, parent)) = stack.last_mut() {
                    parent.children.push(finished);
                } else {
                    roots.push(finished);
                }
            } else {
                break;
            }
        }
        stack.push((depth, node));
    }
    while let Some((_, finished)) = stack.pop() {
        if let Some((_, parent)) = stack.last_mut() {
            parent.children.push(finished);
        } else {
            roots.push(finished);
        }
    }
    roots
}

/// Single-pass Babel-style distiller:
/// 1. Drop nameless decorative images.
/// 2. Unwrap single-child generic structural wrappers (hoisting `resource_id` and `element_ref`).
/// 3. Collapse name-repeating sole static text child into clickable parent.
/// 4. Optionally fold single-control rows (static labels + 1 switch/checkbox/radio/slider).
fn distill_nodes(nodes: Vec<TreeNode>, hoist_wrappers: bool, group_rows: bool) -> Vec<TreeNode> {
    let mut out = Vec::with_capacity(nodes.len());
    for mut node in nodes {
        node.children = distill_nodes(node.children, hoist_wrappers, group_rows);

        if hoist_wrappers && node.is_nameless_decorative_image() {
            continue;
        }

        // Collapse `button "Save" -> text "Save"` duplicate child.
        if hoist_wrappers
            && !node.label.is_empty()
            && node.children.len() == 1
            && node.children[0].children.is_empty()
            && node.children[0].role == "text"
            && node.children[0].label.eq_ignore_ascii_case(&node.label)
            && !node.children[0].is_interactive()
        {
            let child = node.children.remove(0);
            if node.element_ref.is_none() {
                node.element_ref = child.element_ref;
            }
            if node.resource_id.is_none() {
                node.resource_id = child.resource_id;
            }
        }

        // Semantic row folding: container with 1-3 static text nodes + 1 switch/checkbox/radio/slider.
        if group_rows && !node.children.is_empty() && node.children.len() <= 4 {
            let control_indices: Vec<usize> = node
                .children
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_single_control_widget() && c.children.is_empty())
                .map(|(i, _)| i)
                .collect();
            let all_others_text = node.children.iter().enumerate().all(|(i, c)| {
                control_indices.contains(&i)
                    || (c.role == "text" && c.children.is_empty() && !c.is_interactive())
            });
            if control_indices.len() == 1 && all_others_text && node.children.len() >= 2 {
                let ci = control_indices[0];
                let mut labels: Vec<String> = Vec::new();
                for (i, c) in node.children.iter().enumerate() {
                    if i != ci && !c.label.is_empty() {
                        labels.push(c.label.clone());
                    }
                }
                let mut ctrl = node.children.remove(ci);
                if !ctrl.label.is_empty()
                    && !labels.iter().any(|l| l.eq_ignore_ascii_case(&ctrl.label))
                {
                    labels.push(ctrl.label.clone());
                }
                if !labels.is_empty() {
                    ctrl.label = labels.join(" — ");
                }
                if ctrl.element_ref.is_none() {
                    ctrl.element_ref = node.element_ref.take();
                }
                if ctrl.resource_id.is_none() {
                    ctrl.resource_id = node.resource_id.take();
                }
                out.push(ctrl);
                continue;
            }
        }

        // Unwrap single-child generic structural wrappers (preserving hoisted rid & ref).
        if hoist_wrappers && node.is_structural_wrapper() {
            if node.children.is_empty() {
                continue;
            }
            if node.children.len() == 1 {
                let mut child = node.children.remove(0);
                if child.resource_id.is_none() {
                    child.resource_id = node.resource_id;
                }
                if child.element_ref.is_none() {
                    child.element_ref = node.element_ref;
                }
                out.push(child);
                continue;
            }
        }

        out.push(node);
    }
    out
}

/// O(N) `HintParts` duplicate-control disambiguation: when >= 2 interactive controls share
/// `(role, lowercase_label)`, annotate each with `in:"<nearest parent/sibling row text>"`.
fn annotate_duplicate_row_hints(roots: &mut [TreeNode]) {
    let mut counts: HashMap<(String, String), usize> = HashMap::new();
    fn count_walk(nodes: &[TreeNode], counts: &mut HashMap<(String, String), usize>) {
        for n in nodes {
            if n.is_interactive() && !n.label.is_empty() {
                *counts
                    .entry((n.role.clone(), n.label.to_lowercase()))
                    .or_insert(0) += 1;
            }
            count_walk(&n.children, counts);
        }
    }
    count_walk(roots, &mut counts);

    let duplicated: HashSet<(String, String)> = counts
        .into_iter()
        .filter(|(_, c)| *c >= 2)
        .map(|(k, _)| k)
        .collect();
    if duplicated.is_empty() {
        return;
    }

    fn apply_walk(
        nodes: &mut [TreeNode],
        parent_ctx: Option<&str>,
        duplicated: &HashSet<(String, String)>,
    ) {
        // Compute a concise sibling text context inside the current container.
        let sibling_ctx: Option<String> = nodes
            .iter()
            .find(|c| !c.is_interactive() && !c.label.is_empty())
            .map(|c| c.label.clone());

        for n in nodes.iter_mut() {
            let key = (n.role.clone(), n.label.to_lowercase());
            if n.is_interactive() && duplicated.contains(&key) {
                let hint = sibling_ctx
                    .as_deref()
                    .or(parent_ctx)
                    .filter(|h| !h.eq_ignore_ascii_case(&n.label));
                if let Some(h) = hint {
                    let short: String = h.chars().take(36).collect();
                    n.row_hint = Some(short);
                }
            }
            let next_ctx = if !n.label.is_empty() {
                Some(n.label.as_str())
            } else if let Some(ref pt) = n.pane_title {
                Some(pt.as_str())
            } else {
                parent_ctx
            };
            apply_walk(&mut n.children, next_ctx, duplicated);
        }
    }
    apply_walk(roots, None, &duplicated);
}

enum QueryFilter {
    Role(String),
    Regex(regex::Regex),
    Substring(String),
}

impl QueryFilter {
    fn parse(raw: &str) -> Option<Self> {
        let t = raw.trim();
        if t.is_empty() {
            return None;
        }
        if let Some(role) = t.strip_prefix("role:") {
            let r = role.trim().to_ascii_lowercase();
            if !r.is_empty() {
                return Some(Self::Role(r));
            }
        }
        if t.len() >= 2 && t.starts_with('/') {
            if let Some(end) = t[1..].rfind('/') {
                let pat = &t[1..1 + end];
                let flags = &t[2 + end..];
                let ci = flags.contains('i');
                if let Ok(re) = RegexBuilder::new(pat)
                    .case_insensitive(ci)
                    .size_limit(64 * 1024)
                    .build()
                {
                    return Some(Self::Regex(re));
                }
            }
        }
        Some(Self::Substring(t.to_lowercase()))
    }

    fn matches(&self, node: &TreeNode) -> bool {
        match self {
            Self::Role(r) => node.role.eq_ignore_ascii_case(r),
            Self::Regex(re) => {
                re.is_match(&node.label)
                    || node.value.as_deref().is_some_and(|v| re.is_match(v))
                    || node.hint.as_deref().is_some_and(|h| re.is_match(h))
                    || node
                        .resource_id
                        .as_deref()
                        .is_some_and(|id| re.is_match(id))
            }
            Self::Substring(sub) => {
                node.label.to_lowercase().contains(sub)
                    || node.role.to_lowercase().contains(sub)
                    || node
                        .value
                        .as_deref()
                        .is_some_and(|v| v.to_lowercase().contains(sub))
                    || node
                        .hint
                        .as_deref()
                        .is_some_and(|h| h.to_lowercase().contains(sub))
                    || node
                        .resource_id
                        .as_deref()
                        .is_some_and(|id| id.to_lowercase().contains(sub))
                    || node
                        .element_ref
                        .as_deref()
                        .is_some_and(|r| r.to_lowercase().contains(sub))
            }
        }
    }
}

fn find_scope_subtree(nodes: &[TreeNode], scope_ref: &str) -> Option<TreeNode> {
    let norm = scope_ref.trim().to_ascii_lowercase();
    for n in nodes {
        if n.element_ref
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case(&norm))
        {
            return Some(n.clone());
        }
        if let Some(found) = find_scope_subtree(&n.children, &norm) {
            return Some(found);
        }
    }
    None
}

fn filter_tree(
    nodes: Vec<TreeNode>,
    query: Option<&QueryFilter>,
    interactive_only: bool,
) -> Vec<TreeNode> {
    if query.is_none() && !interactive_only {
        return nodes;
    }
    let mut out = Vec::new();
    for mut node in nodes {
        let self_ok = (!interactive_only || node.is_interactive() || node.heading)
            && query.is_none_or(|q| q.matches(&node));
        node.children = filter_tree(node.children, query, interactive_only);
        if self_ok || !node.children.is_empty() {
            out.push(node);
        }
    }
    out
}

fn count_all_nodes(nodes: &[TreeNode]) -> usize {
    nodes.iter().map(|n| 1 + count_all_nodes(&n.children)).sum()
}

fn format_node_flags(node: &TreeNode) -> Vec<String> {
    let mut flags = Vec::new();
    if node.checked {
        flags.push("checked".into());
    }
    if !node.enabled {
        flags.push("disabled".into());
    }
    if node.focused {
        flags.push("focused".into());
    }
    if node.selected {
        flags.push("selected".into());
    }
    if node.editable {
        flags.push("editable".into());
    }
    if node.password {
        flags.push("password".into());
    }
    if node.can_scroll_forward && node.can_scroll_backward {
        flags.push("scrollable=both".into());
    } else if node.can_scroll_forward {
        flags.push("scrollable=down".into());
    } else if node.can_scroll_backward {
        flags.push("scrollable=up".into());
    } else if node.scrollable {
        flags.push("scrollable".into());
    }
    if let Some((mn, mx, cur)) = node.range {
        flags.push(format!("range={cur:.0}/{mn:.0}..{mx:.0}"));
    }
    if let Some(ref sd) = node.state_desc {
        if !sd.eq_ignore_ascii_case("on") && !sd.eq_ignore_ascii_case("off") {
            flags.push(format!("state=\"{sd}\""));
        }
    }
    if let Some(ref h) = node.hint {
        if !h.eq_ignore_ascii_case(&node.label) {
            flags.push(format!("hint=\"{h}\""));
        }
    }
    if let Some(ref err) = node.error {
        flags.push(format!("error=\"{err}\""));
    }
    flags
}

fn emit_lines(
    nodes: &[TreeNode],
    depth: usize,
    opts: &AxDslOptions,
    out: &mut Vec<AxDslLine>,
    focused_ref: &mut Option<String>,
) {
    for node in nodes {
        if node.focused && focused_ref.is_none() {
            *focused_ref = node.element_ref.clone();
        }
        let indent = "  ".repeat(depth);
        let flags = format_node_flags(node);
        let mut line = String::new();
        line.push_str(&indent);
        if let Some(ref r) = node.element_ref {
            line.push_str(r);
            line.push(' ');
        }
        line.push_str(&node.role);
        if !node.label.is_empty() {
            line.push_str(" \"");
            line.push_str(&node.label);
            line.push('"');
        } else if let Some(ref pt) = node.pane_title {
            line.push_str(" \"");
            line.push_str(pt);
            line.push('"');
        }
        if let Some(ref val) = node.value {
            line.push_str(" = \"");
            line.push_str(val);
            line.push('"');
        }
        if let Some(ref rh) = node.row_hint {
            line.push_str(" in:\"");
            line.push_str(rh);
            line.push('"');
        }
        if !flags.is_empty() {
            line.push_str(" [");
            line.push_str(&flags.join(", "));
            line.push(']');
        }
        if opts.include_bounds && node.bounds.2 > 0 && node.bounds.3 > 0 {
            let cx = node.bounds.0 + node.bounds.2 / 2;
            let cy = node.bounds.1 + node.bounds.3 / 2;
            line.push_str(&format!(" ({cx},{cy})"));
        }

        let hit_depth_cap = opts.max_depth.is_some_and(|md| depth >= md);
        if hit_depth_cap && !node.children.is_empty() {
            let hidden = count_all_nodes(&node.children);
            line.push_str(&format!(" [+{hidden} children]"));
        }

        out.push(AxDslLine {
            depth,
            element_ref: node.element_ref.clone(),
            role: node.role.clone(),
            label: node.label.clone(),
            flags,
            row_hint: node.row_hint.clone(),
            package: node.package.clone(),
            rendered: line,
        });

        if !hit_depth_cap {
            emit_lines(&node.children, depth + 1, opts, out, focused_ref);
        }
    }
}

/// Apply `browser-use`-style **80% head / 20% tail** line truncation so bottom Confirm/Pay/TabBar
/// controls remain visible even on long 300-node feeds.
pub fn truncate_lines_80_20(lines: Vec<String>, max_lines: usize) -> (Vec<String>, usize) {
    if max_lines == 0 || lines.len() <= max_lines {
        return (lines, 0);
    }
    if max_lines <= 3 {
        let cut = lines.len().saturating_sub(max_lines);
        return (lines.into_iter().take(max_lines).collect(), cut);
    }
    let budget = max_lines - 1; // reserve 1 line for the ellipsis marker
    let head = ((budget * 4) / 5).max(1);
    let tail = budget.saturating_sub(head).max(1);
    let head = budget.saturating_sub(tail);
    let cut = lines.len().saturating_sub(head + tail);
    let mut out = Vec::with_capacity(max_lines);
    out.extend_from_slice(&lines[..head]);
    out.push(format!(
        "... {cut} lines cut (pass query= or scope= to expand) ..."
    ));
    out.extend_from_slice(&lines[lines.len() - tail..]);
    (out, cut)
}

fn format_header(header: &AxDslHeader) -> String {
    let mut parts = Vec::new();
    if let Some(ref app) = header.app {
        parts.push(format!("app={app}"));
    }
    parts.push(format!(
        "kb={}",
        if header.keyboard_visible {
            "visible"
        } else {
            "hidden"
        }
    ));
    if let Some(ref rev) = header.snapshot_rev {
        parts.push(format!("rev={rev}"));
    }
    if let Some((w, h)) = header.viewport {
        parts.push(format!("viewport={w}x{h}"));
    }
    format!("# {}", parts.join(" | "))
}

/// Render Android [`AxNode`]s into a compact indented Aside-style AX Tree DSL.
pub fn render_ax_dsl(nodes: &[AxNode], header: &AxDslHeader, opts: &AxDslOptions) -> AxDslSnapshot {
    let total_nodes = nodes.len();
    let mut forest = build_forest_from_ax(nodes);
    forest = distill_nodes(forest, opts.hoist_wrappers, opts.group_rows);
    if opts.group_rows {
        annotate_duplicate_row_hints(&mut forest);
    }

    if let Some(ref scope_ref) = opts.scope {
        forest = match find_scope_subtree(&forest, scope_ref) {
            Some(sub) => vec![sub],
            None => Vec::new(),
        };
    }

    let query_filter = opts.query.as_deref().and_then(QueryFilter::parse);
    forest = filter_tree(forest, query_filter.as_ref(), opts.interactive_only);

    let mut dsl_lines = Vec::new();
    let mut focused_ref = None;
    emit_lines(&forest, 0, opts, &mut dsl_lines, &mut focused_ref);

    let shown_nodes = dsl_lines.len();
    let rendered_body: Vec<String> = dsl_lines.iter().map(|l| l.rendered.clone()).collect();
    let (body_lines, truncated_lines) = match opts.max_lines {
        Some(cap) => truncate_lines_80_20(rendered_body, cap),
        None => (rendered_body, 0),
    };

    let header_line = format_header(header);
    let mut all_lines = Vec::with_capacity(body_lines.len() + 2);
    all_lines.push(header_line.clone());
    all_lines.extend(body_lines);
    if let Some(ref fref) = focused_ref {
        all_lines.push(format!("Focused: {fref}"));
    }

    AxDslSnapshot {
        header: header_line,
        tree: all_lines.join("\n"),
        lines: dsl_lines,
        focused_ref,
        total_nodes,
        shown_nodes,
        truncated_lines,
    }
}

/// Render fused [`UiElement`]s (e.g. from `observe()` hybrid AX+Vision+OCR) into the same
/// compact Aside-style DSL, preserving every `@eN` ref.
pub fn render_ui_elements_dsl(
    elements: &[UiElement],
    header: &AxDslHeader,
    opts: &AxDslOptions,
) -> AxDslSnapshot {
    let total_nodes = elements.len();
    let mut roots: Vec<TreeNode> = elements
        .iter()
        .map(|el| TreeNode {
            element_ref: (!el.element_ref.is_empty()).then(|| el.element_ref.clone()),
            role: el.role.clone(),
            label: escape_inline(&el.label),
            value: None,
            resource_id: el.resource_id.clone(),
            package: el.package.clone(),
            hint: None,
            error: None,
            state_desc: None,
            range: None,
            bounds: (el.bounds.x, el.bounds.y, el.bounds.width, el.bounds.height),
            clickable: el.clickable,
            enabled: el.enabled,
            focused: el.focused,
            selected: el.selected,
            checked: el.checked,
            checkable: el.role.eq_ignore_ascii_case("switch")
                || el.role.eq_ignore_ascii_case("checkbox")
                || el.role.eq_ignore_ascii_case("radio"),
            scrollable: false,
            can_scroll_forward: false,
            can_scroll_backward: false,
            password: false,
            editable: el.role.eq_ignore_ascii_case("input")
                || el.role.eq_ignore_ascii_case("edittext"),
            heading: el.role.eq_ignore_ascii_case("heading"),
            pane_title: None,
            children: Vec::new(),
            row_hint: None,
        })
        .collect();

    if opts.group_rows {
        annotate_duplicate_row_hints(&mut roots);
    }
    if let Some(ref scope_ref) = opts.scope {
        roots = match find_scope_subtree(&roots, scope_ref) {
            Some(sub) => vec![sub],
            None => Vec::new(),
        };
    }
    let query_filter = opts.query.as_deref().and_then(QueryFilter::parse);
    roots = filter_tree(roots, query_filter.as_ref(), opts.interactive_only);

    let mut dsl_lines = Vec::new();
    let mut focused_ref = None;
    emit_lines(&roots, 0, opts, &mut dsl_lines, &mut focused_ref);

    let shown_nodes = dsl_lines.len();
    let rendered_body: Vec<String> = dsl_lines.iter().map(|l| l.rendered.clone()).collect();
    let (body_lines, truncated_lines) = match opts.max_lines {
        Some(cap) => truncate_lines_80_20(rendered_body, cap),
        None => (rendered_body, 0),
    };

    let header_line = format_header(header);
    let mut all_lines = Vec::with_capacity(body_lines.len() + 2);
    all_lines.push(header_line.clone());
    all_lines.extend(body_lines);
    if let Some(ref fref) = focused_ref {
        all_lines.push(format!("Focused: {fref}"));
    }

    AxDslSnapshot {
        header: header_line,
        tree: all_lines.join("\n"),
        lines: dsl_lines,
        focused_ref,
        total_nodes,
        shown_nodes,
        truncated_lines,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_android_protocol::AxBounds;

    fn mk_ax(depth: usize, role: &str, label: &str, ref_id: Option<&str>) -> AxNode {
        AxNode {
            element_ref: ref_id.map(ToString::to_string),
            role: role.into(),
            label: label.into(),
            depth,
            enabled: true,
            bounds: AxBounds::new(0, 0, 200, 60),
            ..Default::default()
        }
    }

    #[test]
    fn hoists_wrappers_and_folds_single_control_rows() {
        let mut sw = mk_ax(3, "switch", "", Some("@e7"));
        sw.checked = true;
        sw.clickable = true;
        let nodes = vec![
            mk_ax(0, "container", "", None),
            mk_ax(1, "container", "", None),
            mk_ax(2, "container", "", None),
            mk_ax(3, "text", "Wi-Fi", None),
            mk_ax(3, "text", "Office-5G", None),
            sw,
        ];
        let snap = render_ax_dsl(
            &nodes,
            &AxDslHeader {
                app: Some("com.android.settings".into()),
                snapshot_rev: Some("r1".into()),
                viewport: Some((1080, 2400)),
                keyboard_visible: false,
            },
            &AxDslOptions::compact_default(),
        );
        assert_eq!(snap.shown_nodes, 1);
        assert!(
            snap.tree
                .contains("@e7 switch \"Wi-Fi — Office-5G\" [checked]")
        );
    }

    #[test]
    fn query_and_scope_preserve_original_refs() {
        let mut b1 = mk_ax(1, "button", "Cancel", Some("@e11"));
        b1.clickable = true;
        let mut b2 = mk_ax(1, "button", "Pay Now", Some("@e73"));
        b2.clickable = true;
        let nodes = vec![mk_ax(0, "list", "Checkout", Some("@e1")), b1, b2];
        let snap = render_ax_dsl(
            &nodes,
            &AxDslHeader::default(),
            &AxDslOptions {
                query: Some("/Pay/i".into()),
                ..AxDslOptions::compact_default()
            },
        );
        assert!(snap.tree.contains("@e73 button \"Pay Now\""));
        assert!(!snap.tree.contains("@e11"));
    }

    #[test]
    fn duplicate_buttons_get_row_hints() {
        let mut del1 = mk_ax(2, "button", "Delete", Some("@e3"));
        del1.clickable = true;
        let mut del2 = mk_ax(2, "button", "Delete", Some("@e6"));
        del2.clickable = true;
        let nodes = vec![
            mk_ax(0, "list", "", None),
            mk_ax(1, "row", "", None),
            mk_ax(2, "text", "Alice", None),
            del1,
            mk_ax(1, "row", "", None),
            mk_ax(2, "text", "Bob", None),
            del2,
        ];
        let snap = render_ax_dsl(
            &nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        assert!(
            snap.tree.contains("@e3 button \"Delete\" in:\"Alice\""),
            "{}",
            snap.tree
        );
        assert!(
            snap.tree.contains("@e6 button \"Delete\" in:\"Bob\""),
            "{}",
            snap.tree
        );
    }

    #[test]
    fn head_tail_80_20_truncation_keeps_bottom_cta() {
        let lines: Vec<String> = (1..=100)
            .map(|i| format!("@e{i} text \"Item {i}\""))
            .collect();
        let (out, cut) = truncate_lines_80_20(lines, 10);
        assert_eq!(out.len(), 10);
        assert!(cut > 0);
        assert!(out[0].contains("Item 1"));
        assert!(out.last().unwrap().contains("Item 100"));
        assert!(out.iter().any(|l| l.contains("lines cut")));
    }
}
