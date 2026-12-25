//! Tree-aware `+`/`-`/`~` structural diff & automatic diff-only mode (`ax_diff.rs`).
//!
//! Compares consecutive [`AxDslSnapshot`]s while:
//! - Filtering volatile `com.android.systemui` status-bar clock/battery/signal lines.
//! - Coalescing same-`@eN` (or same `(role, label)`) removals+additions into a single `~` line
//!   (e.g. `~ @e4 switch "Airplane Mode" [checked: false -> true]`).
//! - Supporting `DiffMode::Auto | DiffMode::Full | DiffMode::DiffOnly`:
//!   - `Auto` returns `"(unchanged since rN)"` on no-op, compact diff when changed lines `< 40%`,
//!     and automatically falls back to full tree on foreground switch or large delta (`>= 40%`).

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::ax_dsl::{AxDslLine, AxDslSnapshot};

/// Controls whether observations return a full compact tree or an incremental structural diff.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffMode {
    #[default]
    Auto,
    Full,
    DiffOnly,
}

impl DiffMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "full" => Some(Self::Full),
            "diff" | "diff_only" | "diffonly" => Some(Self::DiffOnly),
            _ => None,
        }
    }
}

/// Output of [`diff_ax_dsl_snapshots`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AxTreeDiff {
    /// `"full"`, `"diff"`, or `"unchanged"`.
    pub mode: String,
    pub screen_changed: bool,
    pub changes_since: Option<String>,
    pub snapshot_rev: Option<String>,
    pub additions: usize,
    pub removals: usize,
    pub modifications: usize,
    pub unchanged: usize,
    /// Rendered compact tree or `+`/`-`/`~` structural diff text.
    pub text: String,
    pub diff_lines: Vec<String>,
}

fn is_volatile_systemui_line(line: &AxDslLine) -> bool {
    if line.package.as_deref() != Some("com.android.systemui") {
        return false;
    }
    let lbl = line.label.trim();
    // Filter status-bar clock (`9:41`, `12:30`), battery (`85%`), carrier/signal icons.
    if lbl.ends_with('%') && lbl[..lbl.len() - 1].chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    if let Some((hh, mm)) = lbl.split_once(':') {
        if (1..=2).contains(&hh.len())
            && mm.len() == 2
            && hh.bytes().all(|b| b.is_ascii_digit())
            && mm.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    let low = lbl.to_ascii_lowercase();
    low.contains("battery") || low.contains("wifi signal") || low.contains("mobile signal")
}

fn canonical_key(line: &AxDslLine) -> String {
    format!(
        "{}|{}|{}|{}|{}",
        line.element_ref.as_deref().unwrap_or(""),
        line.role,
        line.label,
        line.flags.join(","),
        line.row_hint.as_deref().unwrap_or("")
    )
}

fn anchor_key(line: &AxDslLine) -> Option<String> {
    if let Some(ref r) = line.element_ref {
        if !r.is_empty() {
            return Some(format!("ref:{r}"));
        }
    }
    if !line.label.is_empty() {
        return Some(format!(
            "lbl:{}|{}|{}",
            line.role,
            line.label.to_lowercase(),
            line.row_hint.as_deref().unwrap_or("")
        ));
    }
    None
}

fn format_modification_line(prev: &AxDslLine, curr: &AxDslLine) -> String {
    let ref_prefix = curr
        .element_ref
        .as_deref()
        .map(|r| format!("{r} "))
        .unwrap_or_default();
    let prev_flags: HashSet<&str> = prev.flags.iter().map(String::as_str).collect();
    let curr_flags: HashSet<&str> = curr.flags.iter().map(String::as_str).collect();
    let mut deltas = Vec::new();

    if prev.label != curr.label {
        deltas.push(format!("\"{}\" -> \"{}\"", prev.label, curr.label));
    }
    for f in &curr.flags {
        if !prev_flags.contains(f.as_str()) {
            deltas.push(format!("+{f}"));
        }
    }
    for f in &prev.flags {
        if !curr_flags.contains(f.as_str()) {
            deltas.push(format!("-{f}"));
        }
    }
    if deltas.is_empty() {
        format!("~ {}", curr.rendered.trim_start())
    } else {
        format!(
            "~ {ref_prefix}{} \"{}\" [{}]",
            curr.role,
            curr.label,
            deltas.join(", ")
        )
    }
}

/// Compute a tree-aware `+`/`-`/`~` structural diff between two [`AxDslSnapshot`]s.
pub fn diff_ax_dsl_snapshots(
    prev: Option<&AxDslSnapshot>,
    curr: &AxDslSnapshot,
    prev_rev: Option<&str>,
    curr_rev: Option<&str>,
    foreground_changed: bool,
    mode: DiffMode,
) -> AxTreeDiff {
    let Some(prev) = prev.filter(|_| !foreground_changed && mode != DiffMode::Full) else {
        return AxTreeDiff {
            mode: "full".into(),
            screen_changed: true,
            changes_since: prev_rev.map(ToString::to_string),
            snapshot_rev: curr_rev.map(ToString::to_string),
            additions: curr.lines.len(),
            removals: 0,
            modifications: 0,
            unchanged: 0,
            text: curr.tree.clone(),
            diff_lines: Vec::new(),
        };
    };

    let prev_lines: Vec<&AxDslLine> = prev
        .lines
        .iter()
        .filter(|l| !is_volatile_systemui_line(l))
        .collect();
    let curr_lines: Vec<&AxDslLine> = curr
        .lines
        .iter()
        .filter(|l| !is_volatile_systemui_line(l))
        .collect();

    let prev_keys: HashSet<String> = prev_lines.iter().map(|l| canonical_key(l)).collect();
    let curr_keys: HashSet<String> = curr_lines.iter().map(|l| canonical_key(l)).collect();

    let mut prev_by_anchor: HashMap<String, &AxDslLine> = HashMap::new();
    for &pl in &prev_lines {
        if !curr_keys.contains(&canonical_key(pl))
            && let Some(ak) = anchor_key(pl)
        {
            prev_by_anchor.entry(ak).or_insert(pl);
        }
    }

    let mut diff_lines: Vec<String> = Vec::new();
    let mut additions = 0usize;
    let mut removals = 0usize;
    let mut modifications = 0usize;
    let mut unchanged = 0usize;
    let mut matched_prev_anchors: HashSet<String> = HashSet::new();
    let mut skipped_run = 0usize;

    let flush_skipped = |skipped: &mut usize, out: &mut Vec<String>| {
        if *skipped > 0 {
            out.push(format!("  ... ({} unchanged)", *skipped));
            *skipped = 0;
        }
    };

    for &cl in &curr_lines {
        let ck = canonical_key(cl);
        if prev_keys.contains(&ck) {
            unchanged += 1;
            skipped_run += 1;
            continue;
        }
        flush_skipped(&mut skipped_run, &mut diff_lines);
        if let Some(ak) = anchor_key(cl)
            && let Some(&pl) = prev_by_anchor.get(&ak)
            && matched_prev_anchors.insert(ak)
        {
            modifications += 1;
            diff_lines.push(format_modification_line(pl, cl));
        } else {
            additions += 1;
            diff_lines.push(format!("+ {}", cl.rendered.trim_start()));
        }
    }

    for &pl in &prev_lines {
        if curr_keys.contains(&canonical_key(pl)) {
            continue;
        }
        if anchor_key(pl).is_some_and(|ak| matched_prev_anchors.contains(&ak)) {
            continue;
        }
        flush_skipped(&mut skipped_run, &mut diff_lines);
        removals += 1;
        diff_lines.push(format!("- {}", pl.rendered.trim_start()));
    }

    let total_changes = additions + removals + modifications;
    if total_changes == 0 {
        let since = prev_rev.unwrap_or("prev");
        return AxTreeDiff {
            mode: "unchanged".into(),
            screen_changed: false,
            changes_since: prev_rev.map(ToString::to_string),
            snapshot_rev: curr_rev.map(ToString::to_string),
            additions: 0,
            removals: 0,
            modifications: 0,
            unchanged,
            text: format!("(unchanged since {since}; {unchanged} nodes, ref IDs preserved)"),
            diff_lines: Vec::new(),
        };
    }

    let denom = curr_lines.len().max(prev_lines.len()).max(1);
    if mode == DiffMode::Auto && (total_changes * 100) / denom >= 40 {
        return AxTreeDiff {
            mode: "full".into(),
            screen_changed: true,
            changes_since: prev_rev.map(ToString::to_string),
            snapshot_rev: curr_rev.map(ToString::to_string),
            additions,
            removals,
            modifications,
            unchanged,
            text: curr.tree.clone(),
            diff_lines,
        };
    }

    let since = prev_rev.unwrap_or("prev");
    let mut header = format!(
        "# diff vs {since} (+{additions} -{removals} ~{modifications}, unchanged={unchanged})"
    );
    if let Some(ref fref) = curr.focused_ref {
        diff_lines.push(format!("Focused: {fref}"));
    }
    header.push('\n');
    header.push_str(&diff_lines.join("\n"));

    AxTreeDiff {
        mode: "diff".into(),
        screen_changed: true,
        changes_since: prev_rev.map(ToString::to_string),
        snapshot_rev: curr_rev.map(ToString::to_string),
        additions,
        removals,
        modifications,
        unchanged,
        text: header,
        diff_lines,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax_dsl::{AxDslHeader, AxDslOptions, render_ax_dsl};
    use agent_android_protocol::{AxBounds, AxNode};

    fn mk_node(ref_id: &str, role: &str, label: &str, checked: bool, pkg: &str) -> AxNode {
        AxNode {
            element_ref: Some(ref_id.into()),
            role: role.into(),
            label: label.into(),
            package: pkg.into(),
            checked,
            enabled: true,
            clickable: true,
            bounds: AxBounds::new(0, 0, 200, 60),
            ..Default::default()
        }
    }

    #[test]
    fn coalesces_state_toggle_into_tilde_line_and_ignores_systemui_clock() {
        let prev_nodes = vec![
            mk_node("@e1", "text", "12:01", false, "com.android.systemui"),
            mk_node("@e2", "switch", "Wi-Fi", false, "com.android.settings"),
            mk_node("@e3", "button", "Bluetooth", false, "com.android.settings"),
            mk_node("@e4", "button", "Display", false, "com.android.settings"),
            mk_node("@e5", "button", "Sound", false, "com.android.settings"),
        ];
        let curr_nodes = vec![
            mk_node("@e1", "text", "12:02", false, "com.android.systemui"),
            mk_node("@e2", "switch", "Wi-Fi", true, "com.android.settings"),
            mk_node("@e3", "button", "Bluetooth", false, "com.android.settings"),
            mk_node("@e4", "button", "Display", false, "com.android.settings"),
            mk_node("@e5", "button", "Sound", false, "com.android.settings"),
        ];
        let p = render_ax_dsl(
            &prev_nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        let c = render_ax_dsl(
            &curr_nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        let d = diff_ax_dsl_snapshots(Some(&p), &c, Some("r1"), Some("r2"), false, DiffMode::Auto);
        assert_eq!(d.mode, "diff");
        assert_eq!(d.modifications, 1);
        assert_eq!(d.additions, 0);
        assert_eq!(d.removals, 0);
        assert!(
            d.text.contains("~ @e2 switch \"Wi-Fi\" [+checked]"),
            "{}",
            d.text
        );
        assert!(!d.text.contains("12:02"));
    }

    #[test]
    fn clock_only_change_reports_unchanged() {
        let prev_nodes = vec![
            mk_node("@e1", "text", "9:41", false, "com.android.systemui"),
            mk_node("@e2", "button", "Save", false, "com.example.app"),
        ];
        let curr_nodes = vec![
            mk_node("@e1", "text", "9:42", false, "com.android.systemui"),
            mk_node("@e2", "button", "Save", false, "com.example.app"),
        ];
        let p = render_ax_dsl(
            &prev_nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        let c = render_ax_dsl(
            &curr_nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        let d = diff_ax_dsl_snapshots(Some(&p), &c, Some("r1"), Some("r2"), false, DiffMode::Auto);
        assert_eq!(d.mode, "unchanged");
        assert!(!d.screen_changed);
        assert!(d.text.contains("unchanged since r1"));
    }

    #[test]
    fn auto_diff_falls_back_to_full_on_large_delta() {
        let prev_nodes = vec![
            mk_node("@e1", "button", "Old1", false, "com.example.app"),
            mk_node("@e2", "button", "Old2", false, "com.example.app"),
        ];
        let curr_nodes = vec![
            mk_node("@e3", "button", "New1", false, "com.example.app"),
            mk_node("@e4", "button", "New2", false, "com.example.app"),
        ];
        let p = render_ax_dsl(
            &prev_nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        let c = render_ax_dsl(
            &curr_nodes,
            &AxDslHeader::default(),
            &AxDslOptions::compact_default(),
        );
        let d = diff_ax_dsl_snapshots(Some(&p), &c, Some("r1"), Some("r2"), false, DiffMode::Auto);
        assert_eq!(d.mode, "full");
        assert_eq!(d.text, c.tree);
    }
}
