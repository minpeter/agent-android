//! 4-pass spatial + [`RowAnchorRef`] scroll-surviving `@eN` reference stabilizer for Android.
//!
//! Ported from `agent-iphone`'s order-independent bipartite spatial matcher and `RowAnchorRef`
//! sibling-context anchor so `@eN` refs survive:
//! 1. Exact `(package, resource_id, role)` + nearest centroid (`<= tol_id`),
//! 2. `RowAnchorRef` `(role, normalized_label, sibling_context_hash)` across list scrolling
//!    (even when vertical bounds IoU drops to `0.0`),
//! 3. Exact `(role, normalized_label)` + spatial proximity (`IoU >= 0.25` or dist `<= tol_lbl`),
//! 4. Same `role` + strong geometric overlap (`IoU >= 0.60`, surviving dynamic edits/counters).
//!
//! Resets to `@e1` on wholesale screen changes (`match_ratio < 0.20` or foreground package switch),
//! and never recycles a retired `@eK` within the same screen lifecycle.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use agent_android_protocol::AxNode;
use agent_android_vision::{BBox, UiElement};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Row-anchored, scroll-surviving accessibility element reference.
///
/// Survives `RecyclerView`/`ListView`/`LazyColumn` scroll shifts even when vertical bounds and
/// array indices change, by anchoring on `(role, resource_id, label)` plus a hash of the
/// element's same-row sibling context.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RowAnchorRef {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub sibling_context_hash: String,
}

impl RowAnchorRef {
    /// Capture a scroll-surviving [`RowAnchorRef`] for `node` within `nodes`.
    pub fn from_ax_node(nodes: &[AxNode], node: &AxNode) -> Self {
        let rid = non_empty_trimmed(&node.resource_id);
        let lbl = effective_ax_label(node);
        Self {
            role: node.role.clone(),
            resource_id: rid,
            label: lbl,
            sibling_context_hash: compute_ax_sibling_context_hash(nodes, node),
        }
    }

    /// Capture a scroll-surviving [`RowAnchorRef`] for `el` within `elements` using same-row
    /// visual/Y-band sibling context when full AX parent paths are unavailable.
    pub fn from_ui_element(elements: &[UiElement], el: &UiElement) -> Self {
        let lbl = non_empty_trimmed(&el.label).map(|s| normalize_ref_label(&s));
        Self {
            role: el.role.clone(),
            resource_id: el.resource_id.as_deref().and_then(non_empty_trimmed),
            label: lbl,
            sibling_context_hash: compute_ui_sibling_context_hash(elements, el),
        }
    }
}

fn non_empty_trimmed(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

fn effective_ax_label(node: &AxNode) -> Option<String> {
    [
        node.label.as_str(),
        node.text.as_str(),
        node.content_desc.as_str(),
    ]
    .into_iter()
    .find_map(non_empty_trimmed)
    .map(|s| normalize_ref_label(&s))
}

fn normalize_ref_label(raw: &str) -> String {
    let stripped = strip_switch_suffix(raw.trim());
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_switch_suffix(s: &str) -> &str {
    for suffix in [
        " [ON]", " [OFF]", " (ON)", " (OFF)", " [on]", " [off]", " (on)", " (off)",
    ] {
        if let Some(prefix) = s.strip_suffix(suffix) {
            return prefix.trim_end();
        }
    }
    s
}

fn parent_index_path(index_path: &str) -> Option<&str> {
    index_path.rsplit_once('.').map(|(parent, _)| parent)
}

/// Compute a stable 16-hex-char SHA-256 fingerprint of an [`AxNode`]'s same-row sibling context
/// (siblings sharing the same `window_id`, `depth`, and parent `index_path`, or same horizontal
/// band when `index_path` is empty).
pub fn compute_ax_sibling_context_hash(nodes: &[AxNode], target: &AxNode) -> String {
    let mut hasher = Sha256::new();
    let mut sibling_count = 0usize;

    let target_parent = parent_index_path(&target.index_path);
    let target_cy = target.bounds.center().1;
    let row_band = (target.bounds.height.max(24) * 3) / 4;

    let mut sib_entries: Vec<(String, String, String)> = Vec::new();
    for sib in nodes {
        if std::ptr::eq(sib, target) {
            continue;
        }
        let same_row = if let Some(tp) = target_parent {
            sib.window_id == target.window_id
                && sib.depth == target.depth
                && parent_index_path(&sib.index_path) == Some(tp)
        } else {
            sib.window_id == target.window_id
                && (sib.bounds.center().1 - target_cy).abs() <= row_band
                && sib.bounds.x != target.bounds.x
        };
        if !same_row {
            continue;
        }
        let lbl = effective_ax_label(sib).unwrap_or_default();
        let rid = sib.resource_id.trim().to_string();
        if lbl.is_empty() && rid.is_empty() {
            continue;
        }
        sib_entries.push((sib.role.clone(), rid, lbl));
    }

    // Sort by (role, rid, label) so minor DOM reordering inside a row doesn't break the hash.
    sib_entries.sort();
    for (role, rid, lbl) in &sib_entries {
        sibling_count += 1;
        hasher.update(role.as_bytes());
        hasher.update([0x1f]);
        hasher.update(rid.as_bytes());
        hasher.update([0x1f]);
        hasher.update(lbl.as_bytes());
        hasher.update([0x1e]);
    }

    if sibling_count == 0 {
        hasher.update(b"no-siblings:");
        hasher.update(target.role.as_bytes());
    }

    digest_hex_16(&hasher.finalize())
}

/// Compute a 16-hex-char SHA-256 fingerprint of a [`UiElement`]'s same-row sibling context
/// (elements in the same horizontal band whose vertical center sits within `max(28, 0.75 * h)`).
pub fn compute_ui_sibling_context_hash(elements: &[UiElement], target: &UiElement) -> String {
    let mut hasher = Sha256::new();
    let target_cy = target.center.1;
    let row_band = ((f64::from(target.bounds.height.max(24)) * 0.75).round() as i32).max(28);
    let mut sib_entries: Vec<(String, String, String)> = Vec::new();

    for sib in elements {
        if std::ptr::eq(sib, target) {
            continue;
        }
        if (sib.center.1 - target_cy).abs() > row_band {
            continue;
        }
        // Skip full-row container wrappers that enclose target vertically.
        if sib.bounds.height > target.bounds.height.max(1) * 3 {
            continue;
        }
        let lbl = normalize_ref_label(&sib.label);
        let rid = sib.resource_id.as_deref().unwrap_or("").trim().to_string();
        if lbl.is_empty() && rid.is_empty() {
            continue;
        }
        sib_entries.push((sib.role.clone(), rid, lbl));
    }

    sib_entries.sort();
    if sib_entries.is_empty() {
        hasher.update(b"no-siblings:");
        hasher.update(target.role.as_bytes());
    } else {
        for (role, rid, lbl) in &sib_entries {
            hasher.update(role.as_bytes());
            hasher.update([0x1f]);
            hasher.update(rid.as_bytes());
            hasher.update([0x1f]);
            hasher.update(lbl.as_bytes());
            hasher.update([0x1e]);
        }
    }

    digest_hex_16(&hasher.finalize())
}

fn digest_hex_16(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Resolve a [`RowAnchorRef`] against fresh [`AxNode`]s, matching stably across scroll shifts
/// and tree re-indexing.
pub fn resolve_row_anchor<'a>(nodes: &'a [AxNode], anchor: &RowAnchorRef) -> Option<&'a AxNode> {
    let mut best: Option<(u32, &'a AxNode)> = None;

    for node in nodes {
        if !node.role.eq_ignore_ascii_case(&anchor.role) {
            continue;
        }
        let node_rid = non_empty_trimmed(&node.resource_id);
        let node_lbl = effective_ax_label(node);

        let id_match = match (&anchor.resource_id, &node_rid) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        let label_match = match (&anchor.label, &node_lbl) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            (None, None) => true,
            _ => false,
        };
        let sib_hash = compute_ax_sibling_context_hash(nodes, node);
        let sib_match = sib_hash == anchor.sibling_context_hash;

        let score = if id_match && label_match && sib_match {
            400
        } else if anchor.resource_id.is_some() && id_match && sib_match {
            300
        } else if anchor.label.is_some() && label_match && sib_match {
            250
        } else if anchor.resource_id.is_some() && id_match && label_match {
            200
        } else if anchor.resource_id.is_some() && id_match {
            150
        } else {
            continue;
        };

        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, node));
        }
    }
    best.map(|(_, n)| n)
}

fn center_dist_f64(a: (i32, i32), b: (i32, i32)) -> f64 {
    let dx = f64::from(a.0 - b.0);
    let dy = f64::from(a.1 - b.1);
    (dx * dx + dy * dy).sqrt()
}

fn bounds_iou_f64(a: &BBox, b: &BBox) -> f64 {
    a.iou(b)
}

/// Summary of one stabilization pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StabilizeSummary {
    pub matched: usize,
    pub minted: usize,
    pub retired: usize,
    pub reset_sequence: bool,
}

/// Perform 4-pass spatial + [`RowAnchorRef`] scroll-surviving ref stabilization on `curr`.
///
/// Updates `next_id`, `retired`, and `issued` monotonically. Resets to `@e1` when
/// `foreground_changed` is `true` or when `matched / max(curr, prev) < 0.20`.
#[allow(clippy::too_many_arguments)]
pub fn stabilize_element_refs_4pass(
    prev: Option<&[UiElement]>,
    curr: &mut [UiElement],
    foreground_changed: bool,
    next_id: &mut u64,
    retired: &mut HashSet<String>,
    issued: &mut HashSet<String>,
) -> StabilizeSummary {
    if curr.is_empty() {
        return StabilizeSummary::default();
    }

    let Some(prev) = prev.filter(|p| !p.is_empty() && !foreground_changed) else {
        if let Some(old_prev) = prev {
            for pel in old_prev {
                if !pel.element_ref.is_empty() {
                    retired.insert(pel.element_ref.clone());
                }
            }
        }
        *next_id = 0;
        for el in curr.iter_mut() {
            *next_id += 1;
            let assigned = format!("@e{}", *next_id);
            issued.insert(assigned.clone());
            retired.remove(&assigned);
            el.element_ref = assigned;
        }
        return StabilizeSummary {
            matched: 0,
            minted: curr.len(),
            retired: prev.map_or(0, <[UiElement]>::len),
            reset_sequence: true,
        };
    };

    let max_extent = prev
        .iter()
        .chain(curr.iter())
        .map(|el| (el.bounds.x + el.bounds.width).max(el.bounds.y + el.bounds.height))
        .max()
        .unwrap_or(1080) as f64;
    let tol_id = (max_extent * 0.09).clamp(60.0, 240.0);
    let tol_lbl = (max_extent * 0.065).clamp(45.0, 180.0);

    let prev_anchors: Vec<RowAnchorRef> = prev
        .iter()
        .map(|el| RowAnchorRef::from_ui_element(prev, el))
        .collect();
    let curr_anchors: Vec<RowAnchorRef> = curr
        .iter()
        .map(|el| RowAnchorRef::from_ui_element(curr, el))
        .collect();

    let mut used_prev = vec![false; prev.len()];
    let mut matched: Vec<Option<usize>> = vec![None; curr.len()];

    // Pass 1: exact (package, resource_id, role) + nearest center (`<= tol_id`).
    let mut pass1: Vec<(f64, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        let Some(cid) = cel.resource_id.as_deref().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        for (pi, pel) in prev.iter().enumerate() {
            if pel.role != cel.role
                || pel.package != cel.package
                || pel.resource_id.as_deref() != Some(cid)
            {
                continue;
            }
            let dist = center_dist_f64(cel.center, pel.center);
            if dist <= tol_id {
                pass1.push((dist, ci, pi));
            }
        }
    }
    pass1.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
    });
    for (_, ci, pi) in pass1 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
        }
    }

    // Pass 2: RowAnchorRef `(role, label, sibling_context_hash)` — survives list scroll even when
    // vertical coordinates shift by hundreds of pixels and IoU == 0!
    let mut pass2: Vec<(i32, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() {
            continue;
        }
        let ca = &curr_anchors[ci];
        if ca.label.is_none() && ca.resource_id.is_none() {
            continue;
        }
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi] || pel.role != cel.role || pel.package != cel.package {
                continue;
            }
            let pa = &prev_anchors[pi];
            if pa.sibling_context_hash != ca.sibling_context_hash {
                continue;
            }
            let lbl_ok = match (&ca.label, &pa.label) {
                (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                (None, None) => ca.resource_id.is_some() && ca.resource_id == pa.resource_id,
                _ => false,
            };
            if !lbl_ok {
                continue;
            }
            // Prefer minimal horizontal shift (scroll moves Y, keeps X aligned).
            let dx = (cel.center.0 - pel.center.0).abs();
            let dy = (cel.center.1 - pel.center.1).abs();
            if dx <= (tol_lbl as i32).max(90) {
                pass2.push((dx * 4 + dy, ci, pi));
            }
        }
    }
    pass2.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
    for (_, ci, pi) in pass2 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
        }
    }

    // Pass 3: exact (role, normalized_label) + spatial proximity (`IoU >= 0.25` or dist `<= tol_lbl`).
    let mut pass3: Vec<(f64, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() {
            continue;
        }
        let clbl = normalize_ref_label(&cel.label);
        if clbl.is_empty() {
            continue;
        }
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi] || pel.role != cel.role {
                continue;
            }
            let plbl = normalize_ref_label(&pel.label);
            if !plbl.eq_ignore_ascii_case(&clbl) {
                continue;
            }
            let iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
            let dist = center_dist_f64(cel.center, pel.center);
            if iou >= 0.25 || dist <= tol_lbl {
                pass3.push((dist, ci, pi));
            }
        }
    }
    pass3.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
    });
    for (_, ci, pi) in pass3 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
        }
    }

    // Pass 4: same `role` + strong geometric overlap (`IoU >= 0.60`, catching in-place edits).
    let mut pass4: Vec<(f64, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() {
            continue;
        }
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi] || pel.role != cel.role {
                continue;
            }
            let iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
            if iou >= 0.60 {
                pass4.push((iou, ci, pi));
            }
        }
    }
    pass4.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
    });
    for (_, ci, pi) in pass4 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
        }
    }

    let match_count = matched.iter().filter(|m| m.is_some()).count();
    let denom = curr.len().max(prev.len()).max(1);
    if (match_count as f64 / denom as f64) < 0.20 {
        for pel in prev {
            if !pel.element_ref.is_empty() {
                retired.insert(pel.element_ref.clone());
            }
        }
        *next_id = 0;
        for el in curr.iter_mut() {
            *next_id += 1;
            let assigned = format!("@e{}", *next_id);
            issued.insert(assigned.clone());
            retired.remove(&assigned);
            el.element_ref = assigned;
        }
        return StabilizeSummary {
            matched: 0,
            minted: curr.len(),
            retired: prev.len(),
            reset_sequence: true,
        };
    }

    // Scan ALL `prev` elements so newly appearing elements never collide with just-retired IDs.
    let mut max_seen = *next_id;
    for pel in prev {
        if let Ok(num) = pel
            .element_ref
            .trim_start_matches('@')
            .trim_start_matches('e')
            .parse::<u64>()
        {
            max_seen = max_seen.max(num);
        }
    }
    *next_id = max_seen;

    let mut still_present: HashSet<String> = HashSet::with_capacity(curr.len());
    let mut minted = 0usize;
    for (ci, el) in curr.iter_mut().enumerate() {
        let assigned = if let Some(pi) = matched[ci] {
            prev[pi].element_ref.clone()
        } else {
            *next_id += 1;
            minted += 1;
            format!("@e{}", *next_id)
        };
        issued.insert(assigned.clone());
        retired.remove(&assigned);
        still_present.insert(assigned.clone());
        el.element_ref = assigned;
    }

    let mut newly_retired = 0usize;
    for pel in prev {
        if !pel.element_ref.is_empty() && !still_present.contains(&pel.element_ref) {
            if retired.insert(pel.element_ref.clone()) {
                newly_retired += 1;
            }
        }
    }

    StabilizeSummary {
        matched: match_count,
        minted,
        retired: newly_retired,
        reset_sequence: false,
    }
}

/// Stateful wrapper around [`stabilize_element_refs_4pass`] for callers outside `AndroidClient`.
#[derive(Debug, Default)]
pub struct SpatialRefStabilizer {
    next_id: u64,
    last_foreground: Option<String>,
    last_elements: Vec<UiElement>,
    retired: HashSet<String>,
    issued: HashSet<String>,
    /// Legacy-compatible identity map for callers inspecting active keys.
    active: HashMap<String, String>,
}

impl SpatialRefStabilizer {
    pub fn stabilize(
        &mut self,
        elements: &mut [UiElement],
        foreground_package: Option<&str>,
    ) -> StabilizeSummary {
        let fg_changed = match (self.last_foreground.as_deref(), foreground_package) {
            (Some(a), Some(b)) => a != b,
            _ => false,
        };
        let prev = (!self.last_elements.is_empty()).then_some(self.last_elements.as_slice());
        let summary = stabilize_element_refs_4pass(
            prev,
            elements,
            fg_changed,
            &mut self.next_id,
            &mut self.retired,
            &mut self.issued,
        );
        self.last_foreground = foreground_package.map(ToString::to_string);
        self.last_elements = elements.to_vec();
        self.active.clear();
        for el in elements.iter() {
            self.active.insert(el.element_ref.clone(), el.label.clone());
        }
        summary
    }

    pub fn classify_missing(&self, base_ref: &str) -> &'static str {
        let norm = base_ref.to_ascii_lowercase();
        if self.retired.iter().any(|r| r.eq_ignore_ascii_case(&norm)) {
            "ref_retired"
        } else {
            "ref_unknown"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_android_protocol::AxBounds;

    fn mk_ui(
        role: &str,
        label: &str,
        rid: Option<&str>,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> UiElement {
        let bounds = BBox::new(x, y, w, h);
        UiElement {
            element_ref: String::new(),
            label: label.to_string(),
            role: role.to_string(),
            source: "ax".to_string(),
            center: bounds.center(),
            bounds,
            resource_id: rid.map(ToString::to_string),
            package: Some("com.android.settings".to_string()),
            clickable: true,
            enabled: true,
            confidence: None,
            focused: false,
            selected: false,
            checked: false,
        }
    }

    #[test]
    fn row_anchor_survives_vertical_scroll_with_zero_iou() {
        let mut stab = SpatialRefStabilizer::default();
        let mut frame1 = vec![
            mk_ui("text", "Wi-Fi", None, 40, 300, 300, 60),
            mk_ui("switch", "Toggle", None, 900, 300, 120, 60),
            mk_ui("text", "Bluetooth", None, 40, 460, 300, 60),
            mk_ui("switch", "Toggle", None, 900, 460, 120, 60),
        ];
        stab.stabilize(&mut frame1, Some("com.android.settings"));
        let wifi_sw = frame1[1].element_ref.clone();
        let bt_sw = frame1[3].element_ref.clone();
        assert_ne!(wifi_sw, bt_sw);

        // Scroll up by 400px (zero IoU overlap with previous boxes)
        let mut frame2 = vec![
            mk_ui("text", "Wi-Fi", None, 40, -100, 300, 60),
            mk_ui("switch", "Toggle", None, 900, -100, 120, 60),
            mk_ui("text", "Bluetooth", None, 40, 60, 300, 60),
            mk_ui("switch", "Toggle", None, 900, 60, 120, 60),
        ];
        let summary = stab.stabilize(&mut frame2, Some("com.android.settings"));
        assert!(!summary.reset_sequence);
        assert_eq!(frame2[1].element_ref, wifi_sw);
        assert_eq!(frame2[3].element_ref, bt_sw);
    }

    #[test]
    fn pass4_preserves_ref_during_in_place_text_edit() {
        let mut stab = SpatialRefStabilizer::default();
        let mut frame1 = vec![
            mk_ui("input", "Search", None, 40, 120, 900, 90),
            mk_ui("button", "Cancel", None, 950, 120, 110, 90),
        ];
        stab.stabilize(&mut frame1, Some("com.android.settings"));
        let input_ref = frame1[0].element_ref.clone();

        // User typed "Wi-Fi" into the search box (same role + identical bounds)
        let mut frame2 = vec![
            mk_ui("input", "Wi-Fi", None, 40, 120, 900, 90),
            mk_ui("button", "Cancel", None, 950, 120, 110, 90),
        ];
        stab.stabilize(&mut frame2, Some("com.android.settings"));
        assert_eq!(frame2[0].element_ref, input_ref);
    }

    #[test]
    fn foreground_switch_resets_sequence_to_e1() {
        let mut stab = SpatialRefStabilizer::default();
        let mut f1 = vec![
            mk_ui("button", "A", None, 10, 10, 100, 50),
            mk_ui("button", "B", None, 10, 80, 100, 50),
        ];
        stab.stabilize(&mut f1, Some("com.example.one"));
        let mut f2 = vec![mk_ui("button", "A", None, 10, 10, 100, 50)];
        let sum = stab.stabilize(&mut f2, Some("com.example.two"));
        assert!(sum.reset_sequence);
        assert_eq!(f2[0].element_ref, "@e1");
    }

    #[test]
    fn ax_row_anchor_resolves_duplicate_buttons_across_scroll() {
        let mk_node = |path: &str, role: &str, label: &str, y: i32| AxNode {
            role: role.into(),
            label: label.into(),
            depth: 2,
            window_id: Some(1),
            index_path: path.into(),
            bounds: AxBounds::new(40, y, 200, 50),
            ..Default::default()
        };
        let before = vec![
            mk_node("0.0.0", "text", "Alice", 200),
            mk_node("0.0.1", "button", "Delete", 200),
            mk_node("0.1.0", "text", "Bob", 360),
            mk_node("0.1.1", "button", "Delete", 360),
        ];
        let anchor = RowAnchorRef::from_ax_node(&before, &before[3]);
        let after = vec![
            mk_node("0.0.0", "text", "Bob", 120),
            mk_node("0.0.1", "button", "Delete", 120),
            mk_node("0.1.0", "text", "Charlie", 280),
            mk_node("0.1.1", "button", "Delete", 280),
        ];
        let resolved = resolve_row_anchor(&after, &anchor).expect("Bob's Delete should match");
        assert_eq!(resolved.index_path, "0.0.1");
        assert_eq!(resolved.bounds.y, 120);
    }
}
