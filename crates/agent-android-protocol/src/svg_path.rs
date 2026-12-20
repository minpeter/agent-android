//! Pure-Rust SVG path (`d="..."`) parser, curve flattener, sharp-corner stroke resampler,
//! and batched [`TouchPlan`] compiler for continuous Android touchscreen drawing.
//!
//! Supports all standard W3C SVG 1.1 / SVG 2 path commands (`M/m`, `L/l`, `H/h`, `V/v`,
//! `C/c`, `S/s`, `Q/q`, `T/t`, `A/a`, `Z/z`) with zero external dependencies and zero `unsafe`.

use crate::error::{ProtocolError, ProtocolResult};
use crate::gestures::{TouchAction, TouchPlan, TouchPlanStep};

/// Maximum `TouchPlan` steps accepted by Helper DEX `inject_touch_plan` in a single request.
pub const MAX_HELPER_TOUCH_PLAN_STEPS: usize = 4096;

/// One continuous stroke segment in physical screen pixels for batched `strokes` / `svg_path` execution.
#[derive(Debug, Clone)]
pub struct StrokeSegment {
    /// Ordered waypoints `(x, y)` in physical screen pixels (`>= 2` points).
    pub points: Vec<(i32, i32)>,
    /// Stroke duration in milliseconds (clamped `30..=15_000`).
    pub duration_ms: u32,
    /// Optional explicit sample count (defaults to ~60 Hz adaptive pacing).
    pub steps: Option<usize>,
}

/// Optional coordinate transform applied to flattened SVG path sub-polylines.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgPathTransform {
    /// Uniform scale multiplier (default `1.0` when `fit_box` is not provided).
    pub scale: Option<f64>,
    /// X offset in target coordinates (default `0.0`).
    pub offset_x: f64,
    /// Y offset in target coordinates (default `0.0`).
    pub offset_y: f64,
    /// Optional target bounding box `(x, y, width, height)` to fit & center the SVG path into
    /// while preserving aspect ratio. Overrides `scale`/`offset_x`/`offset_y` when set.
    pub fit_box: Option<(f64, f64, f64, f64)>,
    /// Curve subdivisions per cubic/quadratic Bezier or arc segment (default `16`, clamped `4..=64`).
    pub curve_steps: Option<usize>,
}

/// Resample a polyline with sharp-corner preservation (turning angle `> 40°` lands on the exact
/// vertex with `corner_dwell` extra stationary frames for crisp Android canvas corners, while
/// smooth curves use uniform arc-length interpolation).
pub fn resample_stroke_path_with_corners(
    points: &[(i32, i32)],
    steps: usize,
    corner_dwell: usize,
) -> Vec<(i32, i32)> {
    if points.len() < 2 || steps == 0 {
        return points.to_vec();
    }
    let mut cleaned: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    for &(x, y) in points {
        let pt = (f64::from(x), f64::from(y));
        if cleaned
            .last()
            .is_none_or(|&(px, py)| (px - pt.0).abs() > 0.5 || (py - pt.1).abs() > 0.5)
        {
            cleaned.push(pt);
        }
    }
    if cleaned.len() < 2 {
        return vec![points[0], points[points.len() - 1]];
    }

    let cos_threshold = 40.0_f64.to_radians().cos();
    let mut split_indices = vec![0usize];
    for i in 1..cleaned.len().saturating_sub(1) {
        let (ax, ay) = cleaned[i - 1];
        let (bx, by) = cleaned[i];
        let (cx, cy) = cleaned[i + 1];
        let v1x = bx - ax;
        let v1y = by - ay;
        let v2x = cx - bx;
        let v2y = cy - by;
        let l1 = v1x.hypot(v1y);
        let l2 = v2x.hypot(v2y);
        if l1 >= 2.0 && l2 >= 2.0 {
            let cos_theta = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_theta < cos_threshold {
                split_indices.push(i);
            }
        }
    }
    split_indices.push(cleaned.len() - 1);

    let sub_lens: Vec<f64> = split_indices
        .windows(2)
        .map(|w| polyline_length(&cleaned[w[0]..=w[1]]))
        .collect();
    let total_len: f64 = sub_lens.iter().sum();
    if total_len < 1e-6 {
        return vec![points[0], points[points.len() - 1]];
    }

    let mut out: Vec<(i32, i32)> =
        Vec::with_capacity(steps + 1 + split_indices.len() * corner_dwell);
    for (seg_idx, w) in split_indices.windows(2).enumerate() {
        let sub = &cleaned[w[0]..=w[1]];
        let sub_steps = ((steps as f64) * (sub_lens[seg_idx] / total_len))
            .round()
            .max(1.0) as usize;
        let resampled = resample_arc_length(sub, sub_steps);
        if seg_idx == 0 {
            out.extend_from_slice(&resampled);
        } else {
            out.extend_from_slice(&resampled[1..]);
        }
        if seg_idx + 1 < sub_lens.len() && corner_dwell > 0 {
            if let Some(&corner_pt) = out.last() {
                for _ in 0..corner_dwell {
                    out.push(corner_pt);
                }
            }
        }
    }
    out
}

fn polyline_length(pts: &[(f64, f64)]) -> f64 {
    pts.windows(2)
        .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
        .sum()
}

fn resample_arc_length(pts: &[(f64, f64)], steps: usize) -> Vec<(i32, i32)> {
    let n = steps.max(1);
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for w in pts.windows(2) {
        let d = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        cum.push(cum.last().copied().unwrap_or(0.0) + d);
    }
    let total = *cum.last().unwrap_or(&0.0);
    let mut out = Vec::with_capacity(n + 1);
    if total < 1e-6 {
        let p = (pts[0].0.round() as i32, pts[0].1.round() as i32);
        out.push(p);
        out.push(p);
        return out;
    }
    let mut seg = 0usize;
    for i in 0..=n {
        let target = total * (i as f64 / n as f64);
        while seg + 1 < cum.len() - 1 && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let frac = if (s1 - s0).abs() < 1e-9 {
            0.0
        } else {
            ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
        };
        let x = pts[seg].0 + (pts[seg + 1].0 - pts[seg].0) * frac;
        let y = pts[seg].1 + (pts[seg + 1].1 - pts[seg].1) * frac;
        out.push((x.round().max(0.0) as i32, y.round().max(0.0) as i32));
    }
    out
}

/// Compile one or more [`StrokeSegment`]s into validated [`TouchPlan`] batch(es) (chunked to
/// `<= 4096` steps each for Helper DEX `inject_touch_plan` compatibility).
pub fn build_strokes_touch_plans(
    strokes: &[StrokeSegment],
    gap_ms: u32,
    display_id: Option<u32>,
) -> ProtocolResult<Vec<TouchPlan>> {
    if strokes.is_empty() {
        return Err(ProtocolError::coded(
            "INVALID_PARAMS",
            "strokes requires at least one stroke segment.",
        ));
    }
    if strokes.len() > 512 {
        return Err(ProtocolError::coded(
            "INVALID_PARAMS",
            format!(
                "strokes supports at most 512 segments per call (got {}).",
                strokes.len()
            ),
        ));
    }
    let gap = gap_ms.clamp(5, 2000);
    let mut plans: Vec<TouchPlan> = Vec::new();
    let mut current_steps: Vec<TouchPlanStep> = Vec::new();
    let mut cursor_ms: u32 = 0;

    for (idx, seg) in strokes.iter().enumerate() {
        if seg.points.len() < 2 {
            return Err(ProtocolError::coded(
                "INVALID_PARAMS",
                format!("stroke[{idx}] requires at least 2 waypoints."),
            ));
        }
        let dur_ms = seg.duration_ms.clamp(30, 15_000);
        let default_steps = ((dur_ms / 16).max(2) as usize).clamp(4, 240);
        let target_steps = seg.steps.unwrap_or(default_steps).clamp(2, 600);
        let sampled = resample_stroke_path_with_corners(&seg.points, target_steps, 2);
        let needed = sampled.len() + 1; // down + moves + up
        if needed > MAX_HELPER_TOUCH_PLAN_STEPS {
            return Err(ProtocolError::coded(
                "INVALID_PARAMS",
                format!(
                    "stroke[{idx}] expands to {needed} steps exceeding Helper DEX limit {MAX_HELPER_TOUCH_PLAN_STEPS}"
                ),
            ));
        }
        if !current_steps.is_empty() && current_steps.len() + needed > MAX_HELPER_TOUCH_PLAN_STEPS {
            let plan = TouchPlan {
                steps: std::mem::take(&mut current_steps),
                display_id,
            };
            plan.validate()
                .map_err(|m| ProtocolError::coded("TOUCH_PLAN_INVALID", m))?;
            plans.push(plan);
            cursor_ms = 0;
        }
        let start_ms = if current_steps.is_empty() {
            0
        } else {
            cursor_ms.saturating_add(gap)
        };
        let n = sampled.len();
        let (x0, y0) = (sampled[0].0.max(0), sampled[0].1.max(0));
        current_steps.push(TouchPlanStep {
            t_ms: start_ms,
            pointer_id: 0,
            action: TouchAction::Down,
            x: x0,
            y: y0,
        });
        let denom = (n.saturating_sub(1)).max(1) as f64;
        for (i, &(px, py)) in sampled.iter().enumerate().skip(1) {
            let t_ms =
                start_ms.saturating_add(((f64::from(dur_ms)) * (i as f64 / denom)).round() as u32);
            current_steps.push(TouchPlanStep {
                t_ms,
                pointer_id: 0,
                action: TouchAction::Move,
                x: px.max(0),
                y: py.max(0),
            });
        }
        let end_ms = start_ms.saturating_add(dur_ms);
        let (xe, ye) = sampled.last().copied().unwrap_or((x0, y0));
        current_steps.push(TouchPlanStep {
            t_ms: end_ms,
            pointer_id: 0,
            action: TouchAction::Up,
            x: xe.max(0),
            y: ye.max(0),
        });
        cursor_ms = end_ms;
    }

    if !current_steps.is_empty() {
        let plan = TouchPlan {
            steps: current_steps,
            display_id,
        };
        plan.validate()
            .map_err(|m| ProtocolError::coded("TOUCH_PLAN_INVALID", m))?;
        plans.push(plan);
    }

    Ok(plans)
}

/// Parse an SVG `d` attribute string into one or more continuous polylines `(x, y)`.
///
/// Each `M`/`m` subpath with at least 2 distinct points produces one polyline in the output.
/// Curves (`C/S/Q/T/A`) are flattened into smooth point sequences, while sharp corners between
/// straight commands (`L/H/V/Z`) remain exact vertices so downstream sharp-corner resampling
/// preserves crisp geometric angles.
pub fn flatten_svg_path(
    d: &str,
    transform: SvgPathTransform,
) -> ProtocolResult<Vec<Vec<(f64, f64)>>> {
    let tokens = tokenize_svg_path(d)?;
    if tokens.is_empty() {
        return Err(ProtocolError::coded("INVALID_PARAMS", "svg_path is empty"));
    }
    let curve_steps = transform.curve_steps.unwrap_or(16).clamp(4, 64);

    let mut subpaths: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();

    let mut idx = 0usize;
    let mut cmd: Option<char> = None;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut start_x = 0.0f64;
    let mut start_y = 0.0f64;
    let mut last_cubic_ctrl: Option<(f64, f64)> = None;
    let mut last_quad_ctrl: Option<(f64, f64)> = None;

    let flush = |cur: &mut Vec<(f64, f64)>, out: &mut Vec<Vec<(f64, f64)>>| {
        if cur.len() >= 2 {
            out.push(std::mem::take(cur));
        } else {
            cur.clear();
        }
    };

    while idx < tokens.len() {
        match tokens[idx] {
            Token::Cmd(c) => {
                cmd = Some(c);
                idx += 1;
                if matches!(c, 'Z' | 'z') {
                    if !current.is_empty()
                        && ((cx - start_x).abs() > 1e-6 || (cy - start_y).abs() > 1e-6)
                    {
                        current.push((start_x, start_y));
                    }
                    cx = start_x;
                    cy = start_y;
                    last_cubic_ctrl = None;
                    last_quad_ctrl = None;
                    flush(&mut current, &mut subpaths);
                    cmd = None;
                    continue;
                }
            }
            Token::Num(_) => {
                if cmd.is_none() {
                    return Err(ProtocolError::coded(
                        "INVALID_PARAMS",
                        "svg_path must start with a path command (e.g. M)",
                    ));
                }
            }
        }

        let Some(active_cmd) = cmd else {
            continue;
        };

        if idx >= tokens.len() || matches!(tokens[idx], Token::Cmd(_)) {
            continue;
        }

        match active_cmd {
            'M' | 'm' => {
                let (x, y) = read_pair(&tokens, &mut idx)?;
                flush(&mut current, &mut subpaths);
                if active_cmd == 'm' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                start_x = cx;
                start_y = cy;
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                cmd = Some(if active_cmd == 'm' { 'l' } else { 'L' });
            }
            'L' | 'l' => {
                let (x, y) = read_pair(&tokens, &mut idx)?;
                if active_cmd == 'l' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                if current.is_empty() {
                    current.push((start_x, start_y));
                }
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'H' | 'h' => {
                let x = read_num(&tokens, &mut idx)?;
                if active_cmd == 'h' {
                    cx += x;
                } else {
                    cx = x;
                }
                if current.is_empty() {
                    current.push((start_x, start_y));
                }
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'V' | 'v' => {
                let y = read_num(&tokens, &mut idx)?;
                if active_cmd == 'v' {
                    cy += y;
                } else {
                    cy = y;
                }
                if current.is_empty() {
                    current.push((start_x, start_y));
                }
                current.push((cx, cy));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'C' | 'c' => {
                let (x1, y1) = read_pair(&tokens, &mut idx)?;
                let (x2, y2) = read_pair(&tokens, &mut idx)?;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y, c2x, c2y, ex, ey) = if active_cmd == 'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x1, y1, x2, y2, x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * u * cx
                        + 3.0 * u * u * t * c1x
                        + 3.0 * u * t * t * c2x
                        + t * t * t * ex;
                    let py = u * u * u * cy
                        + 3.0 * u * u * t * c1y
                        + 3.0 * u * t * t * c2y
                        + t * t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_cubic_ctrl = Some((c2x, c2y));
                last_quad_ctrl = None;
            }
            'S' | 's' => {
                let (x2, y2) = read_pair(&tokens, &mut idx)?;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y) = match last_cubic_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let (c2x, c2y, ex, ey) = if active_cmd == 's' {
                    (cx + x2, cy + y2, cx + x, cy + y)
                } else {
                    (x2, y2, x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * u * cx
                        + 3.0 * u * u * t * c1x
                        + 3.0 * u * t * t * c2x
                        + t * t * t * ex;
                    let py = u * u * u * cy
                        + 3.0 * u * u * t * c1y
                        + 3.0 * u * t * t * c2y
                        + t * t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_cubic_ctrl = Some((c2x, c2y));
                last_quad_ctrl = None;
            }
            'Q' | 'q' => {
                let (x1, y1) = read_pair(&tokens, &mut idx)?;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y, ex, ey) = if active_cmd == 'q' {
                    (cx + x1, cy + y1, cx + x, cy + y)
                } else {
                    (x1, y1, x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * cx + 2.0 * u * t * c1x + t * t * ex;
                    let py = u * u * cy + 2.0 * u * t * c1y + t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_quad_ctrl = Some((c1x, c1y));
                last_cubic_ctrl = None;
            }
            'T' | 't' => {
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (c1x, c1y) = match last_quad_ctrl {
                    Some((px, py)) => (2.0 * cx - px, 2.0 * cy - py),
                    None => (cx, cy),
                };
                let (ex, ey) = if active_cmd == 't' {
                    (cx + x, cy + y)
                } else {
                    (x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                for s in 1..=curve_steps {
                    let t = (s as f64) / (curve_steps as f64);
                    let u = 1.0 - t;
                    let px = u * u * cx + 2.0 * u * t * c1x + t * t * ex;
                    let py = u * u * cy + 2.0 * u * t * c1y + t * t * ey;
                    current.push((px, py));
                }
                cx = ex;
                cy = ey;
                last_quad_ctrl = Some((c1x, c1y));
                last_cubic_ctrl = None;
            }
            'A' | 'a' => {
                let rx = read_num(&tokens, &mut idx)?;
                let ry = read_num(&tokens, &mut idx)?;
                let x_rot_deg = read_num(&tokens, &mut idx)?;
                let large_arc = read_num(&tokens, &mut idx)? != 0.0;
                let sweep = read_num(&tokens, &mut idx)? != 0.0;
                let (x, y) = read_pair(&tokens, &mut idx)?;
                let (ex, ey) = if active_cmd == 'a' {
                    (cx + x, cy + y)
                } else {
                    (x, y)
                };
                if current.is_empty() {
                    current.push((cx, cy));
                }
                flatten_svg_arc(
                    cx,
                    cy,
                    rx,
                    ry,
                    x_rot_deg,
                    large_arc,
                    sweep,
                    ex,
                    ey,
                    curve_steps,
                    &mut current,
                );
                cx = ex;
                cy = ey;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            other => {
                return Err(ProtocolError::coded(
                    "INVALID_PARAMS",
                    format!("unsupported SVG path command '{other}'"),
                ));
            }
        }
    }
    flush(&mut current, &mut subpaths);

    if subpaths.is_empty() {
        return Err(ProtocolError::coded(
            "INVALID_PARAMS",
            "svg_path produced no drawable subpaths with >= 2 points",
        ));
    }

    if let Some((bx, by, bw, bh)) = transform.fit_box {
        if !bx.is_finite()
            || !by.is_finite()
            || !bw.is_finite()
            || !bh.is_finite()
            || bw <= 0.0
            || bh <= 0.0
        {
            return Err(ProtocolError::coded(
                "INVALID_PARAMS",
                "svg_path fit_box width and height must be finite and > 0",
            ));
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for path in &subpaths {
            for &(px, py) in path {
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }
        let src_w = (max_x - min_x).max(1e-6);
        let src_h = (max_y - min_y).max(1e-6);
        let scale = (bw / src_w).min(bh / src_h);
        let pad_x = bx + (bw - src_w * scale) * 0.5;
        let pad_y = by + (bh - src_h * scale) * 0.5;
        for path in &mut subpaths {
            for pt in path.iter_mut() {
                pt.0 = pad_x + (pt.0 - min_x) * scale;
                pt.1 = pad_y + (pt.1 - min_y) * scale;
            }
        }
    } else {
        let s = transform.scale.unwrap_or(1.0);
        if !s.is_finite() || s <= 0.0 {
            return Err(ProtocolError::coded(
                "INVALID_PARAMS",
                "svg_path scale must be finite and > 0",
            ));
        }
        if (s - 1.0).abs() > 1e-9
            || transform.offset_x.abs() > 1e-9
            || transform.offset_y.abs() > 1e-9
        {
            for path in &mut subpaths {
                for pt in path.iter_mut() {
                    pt.0 = transform.offset_x + pt.0 * s;
                    pt.1 = transform.offset_y + pt.1 * s;
                }
            }
        }
    }

    Ok(subpaths)
}

#[derive(Debug, Clone, Copy)]
enum Token {
    Cmd(char),
    Num(f64),
}

fn tokenize_svg_path(d: &str) -> ProtocolResult<Vec<Token>> {
    let bytes = d.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() {
            out.push(Token::Cmd(b as char));
            i += 1;
            continue;
        }
        let start = i;
        if b == b'+' || b == b'-' {
            i += 1;
        }
        let mut saw_digit = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                saw_digit = true;
                i += 1;
            }
        }
        if !saw_digit {
            return Err(ProtocolError::coded(
                "INVALID_PARAMS",
                format!(
                    "unexpected character '{}' in svg_path at byte {start}",
                    bytes[start] as char
                ),
            ));
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let exp_start = i;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let mut exp_digits = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                exp_digits = true;
                i += 1;
            }
            if !exp_digits {
                i = exp_start;
            }
        }
        let num_str = &d[start..i];
        let val: f64 = num_str.parse().map_err(|_| {
            ProtocolError::coded(
                "INVALID_PARAMS",
                format!("invalid number '{num_str}' in svg_path"),
            )
        })?;
        if !val.is_finite() {
            return Err(ProtocolError::coded(
                "INVALID_PARAMS",
                "non-finite number in svg_path",
            ));
        }
        out.push(Token::Num(val));
    }
    Ok(out)
}

fn read_num(tokens: &[Token], idx: &mut usize) -> ProtocolResult<f64> {
    match tokens.get(*idx) {
        Some(Token::Num(v)) => {
            *idx += 1;
            Ok(*v)
        }
        _ => Err(ProtocolError::coded(
            "INVALID_PARAMS",
            "unexpected end of numeric arguments in svg_path",
        )),
    }
}

fn read_pair(tokens: &[Token], idx: &mut usize) -> ProtocolResult<(f64, f64)> {
    let x = read_num(tokens, idx)?;
    let y = read_num(tokens, idx)?;
    Ok((x, y))
}

#[allow(clippy::too_many_arguments)]
fn flatten_svg_arc(
    x1: f64,
    y1: f64,
    rx_in: f64,
    ry_in: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep: bool,
    x2: f64,
    y2: f64,
    steps: usize,
    out: &mut Vec<(f64, f64)>,
) {
    if (x1 - x2).abs() < 1e-9 && (y1 - y2).abs() < 1e-9 {
        return;
    }
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1e-9 || ry < 1e-9 {
        out.push((x2, y2));
        return;
    }

    let phi = x_rot_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();

    let dx2 = (x1 - x2) * 0.5;
    let dy2 = (y1 - y2) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-12);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * -(ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) * 0.5;

    let angle_between = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy))
            .sqrt()
            .max(1e-12);
        let a = (dot / len).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 { -a } else { a }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = angle_between(1.0, 0.0, ux, uy);
    let mut dtheta = angle_between(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= std::f64::consts::TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += std::f64::consts::TAU;
    }

    let segs =
        ((dtheta.abs() / std::f64::consts::FRAC_PI_2).ceil() as usize).max(1) * (steps / 2).max(4);
    let segs = segs.clamp(4, 128);
    for i in 1..=segs {
        let theta = theta1 + dtheta * (i as f64 / segs as f64);
        let (st, ct) = theta.sin_cos();
        let px = cos_phi * rx * ct - sin_phi * ry * st + cx;
        let py = sin_phi * rx * ct + cos_phi * ry * st + cy;
        out.push((px, py));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flattens_multi_subpath_svg_and_builds_validated_touch_plans() {
        let d = "M0 10 L10 0 L20 10 Z M0 20 C5 10 15 30 20 20";
        let paths = flatten_svg_path(
            d,
            SvgPathTransform {
                fit_box: Some((100.0, 200.0, 200.0, 200.0)),
                curve_steps: Some(8),
                ..Default::default()
            },
        )
        .expect("svg_path should parse");
        assert_eq!(paths.len(), 2);

        let segments: Vec<StrokeSegment> = paths
            .iter()
            .map(|p| StrokeSegment {
                points: p
                    .iter()
                    .map(|&(x, y)| (x.round() as i32, y.round() as i32))
                    .collect(),
                duration_ms: 120,
                steps: Some(12),
            })
            .collect();
        let plans = build_strokes_touch_plans(&segments, 20, Some(0)).expect("touch plans");
        assert_eq!(plans.len(), 1);
        assert!(plans[0].validate().is_ok());
        assert_eq!(plans[0].duration_ms(), 260); // 120 + 20 gap + 120
    }

    #[test]
    fn preserves_sharp_corner_vertex_with_dwell() {
        let pts = vec![(100, 100), (300, 100), (300, 300)];
        let resampled = resample_stroke_path_with_corners(&pts, 20, 2);
        let corner_hits = resampled.iter().filter(|&&p| p == (300, 100)).count();
        assert!(
            corner_hits >= 3,
            "expected exact corner + 2 dwell frames, got {corner_hits}"
        );
    }
}
