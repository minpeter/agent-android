//! Visual heuristics complementing Android `dumpsys` for banner & call guards.

use std::collections::VecDeque;

use image::{RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::error::VisionResult;

pub const BANNER_GUARD_MAX_Y_RATIO: f64 = 0.25;
pub const BANNER_DISMISS_FROM_NORM: (f64, f64) = (0.5, 0.16);
pub const BANNER_DISMISS_TO_NORM: (f64, f64) = (0.5, 0.03);
pub const DEFAULT_BANNER_WAIT_TIMEOUT: f64 = 2.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BannerDetectionResult {
    pub detected: bool,
    pub confidence: f64,
    pub y_top_ratio: Option<f64>,
    pub y_bot_ratio: Option<f64>,
    pub margin_contrast: f64,
    pub border_strength: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallButtonNorm {
    pub cx: f64,
    pub cy: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallDetectionResult {
    pub detected: bool,
    pub mode: Option<String>,
    pub confidence: f64,
    pub red_button: Option<CallButtonNorm>,
    pub green_button: Option<CallButtonNorm>,
    pub reason: String,
}

fn rgb_l1(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    ((a.0 - b.0).abs() + (a.1 - b.1).abs() + (a.2 - b.2).abs()) / 3.0
}

fn px_f64(raw: &[u8], stride: usize, r: usize, c: usize) -> (f64, f64, f64) {
    let idx = r * stride + c * 3;
    (
        f64::from(raw[idx]),
        f64::from(raw[idx + 1]),
        f64::from(raw[idx + 2]),
    )
}

fn rgb_luma(rgb: (f64, f64, f64)) -> f64 {
    0.299 * rgb.0 + 0.587 * rgb.1 + 0.114 * rgb.2
}

fn changed_pixel_ratio_rgb(a: &RgbImage, b: &RgbImage, threshold: u8) -> f64 {
    if a.dimensions() != b.dimensions() || a.width() == 0 || a.height() == 0 {
        return 0.0;
    }
    let ra = a.as_raw();
    let rb = b.as_raw();
    let total = (a.width() as usize) * (a.height() as usize);
    let mut changed = 0usize;
    for i in 0..total {
        let base = i * 3;
        let d = ra[base]
            .abs_diff(rb[base])
            .max(ra[base + 1].abs_diff(rb[base + 1]))
            .max(ra[base + 2].abs_diff(rb[base + 2]));
        if d > threshold {
            changed += 1;
        }
    }
    changed as f64 / total.max(1) as f64
}

fn top_band_card_contrast(img: &RgbImage, is_wide: bool) -> f64 {
    let (width, height) = img.dimensions();
    if width < 40 || height < 80 {
        return 0.0;
    }
    let crop_h = ((f64::from(height) * 0.28).round() as u32)
        .max(28)
        .min(height);
    let cropped = image::imageops::crop_imm(img, 0, 0, width, crop_h).to_image();
    let (grid_w, grid_h) = (200usize, 140usize);
    let strip =
        image::imageops::resize(&cropped, grid_w as u32, grid_h as u32, FilterType::Triangle);
    let raw = strip.as_raw();
    let stride = grid_w * 3;
    let (left_m, right_m, inner_l) = if is_wide {
        (0..12, 188..200, 56..144)
    } else {
        (0..4, 196..200, 16..185)
    };
    let mut best_md = 0.0f64;
    for r in (10..120).step_by(2) {
        let mut l_sum = (0.0, 0.0, 0.0);
        let l_cnt = (left_m.end - left_m.start).max(1) as f64;
        for c in left_m.clone() {
            let p = px_f64(raw, stride, r, c);
            l_sum.0 += p.0;
            l_sum.1 += p.1;
            l_sum.2 += p.2;
        }
        let mut r_sum = (0.0, 0.0, 0.0);
        let r_cnt = (right_m.end - right_m.start).max(1) as f64;
        for c in right_m.clone() {
            let p = px_f64(raw, stride, r, c);
            r_sum.0 += p.0;
            r_sum.1 += p.1;
            r_sum.2 += p.2;
        }
        let m_avg = (
            (l_sum.0 / l_cnt + r_sum.0 / r_cnt) * 0.5,
            (l_sum.1 / l_cnt + r_sum.1 / r_cnt) * 0.5,
            (l_sum.2 / l_cnt + r_sum.2 / r_cnt) * 0.5,
        );
        let mut rs = Vec::new();
        let mut gs = Vec::new();
        let mut bs = Vec::new();
        for c in inner_l.clone().step_by(4) {
            let idx = r * stride + c * 3;
            rs.push(raw[idx]);
            gs.push(raw[idx + 1]);
            bs.push(raw[idx + 2]);
        }
        if rs.is_empty() {
            continue;
        }
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        let mid = rs.len() / 2;
        let med = (f64::from(rs[mid]), f64::from(gs[mid]), f64::from(bs[mid]));
        let md = rgb_l1(med, m_avg);
        if md > best_md {
            best_md = md;
        }
    }
    best_md
}

/// Detect whether a floating heads-up push notification banner occupies the top band
/// (supporting portrait phones, dark-mode Weber contrast, tablets/landscape card-width search,
/// midline-gutter rejection, and optional baseline localized diff).
pub fn detect_top_push_banner(
    img: &RgbImage,
    baseline: Option<&RgbImage>,
) -> BannerDetectionResult {
    let (width, height) = img.dimensions();
    if width < 40 || height < 80 {
        return BannerDetectionResult {
            detected: false,
            confidence: 0.0,
            y_top_ratio: None,
            y_bot_ratio: None,
            margin_contrast: 0.0,
            border_strength: 0.0,
            reason: "image_too_small".to_string(),
        };
    }

    let is_wide = width >= height || width >= 1400;
    let top_ratio = if is_wide { 0.30f64 } else { 0.28f64 };
    let crop_h = ((f64::from(height) * top_ratio).round() as u32)
        .max(28)
        .min(height);
    let (grid_w, grid_h) = (200usize, 140usize);
    let cropped = image::imageops::crop_imm(img, 0, 0, width, crop_h).to_image();
    let strip =
        image::imageops::resize(&cropped, grid_w as u32, grid_h as u32, FilterType::Triangle);
    let raw = strip.as_raw();
    let stride = grid_w * 3;

    let (card_left_c, card_right_c) = if is_wide {
        let mut best_c = 50usize;
        let mut best_score = 0.0f64;
        for c_l in 24..76usize {
            let c_r = grid_w - 1 - c_l;
            let mut sum_edge = 0.0f64;
            let mut rows_hit = 0usize;
            for r in (10..115).step_by(2) {
                let le = rgb_l1(
                    px_f64(raw, stride, r, c_l + 2),
                    px_f64(raw, stride, r, c_l - 2),
                );
                let re = rgb_l1(
                    px_f64(raw, stride, r, c_r - 2),
                    px_f64(raw, stride, r, c_r + 2),
                );
                let se = le.min(re);
                if se >= 8.0 {
                    sum_edge += se;
                    rows_hit += 1;
                }
            }
            if rows_hit >= 6 && sum_edge > best_score {
                best_score = sum_edge;
                best_c = c_l;
            }
        }
        if best_score > 0.0 {
            (best_c, grid_w - 1 - best_c)
        } else {
            (10usize, grid_w - 11)
        }
    } else {
        (10usize, grid_w - 11)
    };

    let inner_start = (card_left_c + 6).min(grid_w / 2 - 4);
    let inner_end = card_right_c.saturating_sub(5).max(grid_w / 2 + 4);
    let l_margin_start = card_left_c.saturating_sub(10);
    let l_margin_end = card_left_c.saturating_sub(3).max(l_margin_start + 1);
    let r_margin_start = (card_right_c + 4).min(grid_w - 1);
    let r_margin_end = (card_right_c + 11).min(grid_w).max(r_margin_start + 1);

    let mut margin_diff = vec![0.0f64; grid_h];
    let mut margin_rgb = vec![(0.0f64, 0.0f64, 0.0f64); grid_h];
    let mut side_edge = vec![0.0f64; grid_h];
    let mut card_row = vec![false; grid_h];
    let mut dark_mode_rows = 0usize;
    let mut total_card_rows = 0usize;

    let edge_l_lo = card_left_c.saturating_sub(6).max(2);
    let edge_l_hi = (card_left_c + 7).min(grid_w / 2 - 4);
    let edge_r_lo = card_right_c.saturating_sub(6).max(grid_w / 2 + 4);
    let edge_r_hi = (card_right_c + 7).min(grid_w - 2);

    for r in 6..134 {
        let mut l_sum = (0.0, 0.0, 0.0);
        let l_cnt = (l_margin_end - l_margin_start).max(1) as f64;
        for c in l_margin_start..l_margin_end {
            let p = px_f64(raw, stride, r, c);
            l_sum.0 += p.0;
            l_sum.1 += p.1;
            l_sum.2 += p.2;
        }
        let mut r_sum = (0.0, 0.0, 0.0);
        let r_cnt = (r_margin_end - r_margin_start).max(1) as f64;
        for c in r_margin_start..r_margin_end {
            let p = px_f64(raw, stride, r, c);
            r_sum.0 += p.0;
            r_sum.1 += p.1;
            r_sum.2 += p.2;
        }
        let l_avg = (l_sum.0 / l_cnt, l_sum.1 / l_cnt, l_sum.2 / l_cnt);
        let r_avg = (r_sum.0 / r_cnt, r_sum.1 / r_cnt, r_sum.2 / r_cnt);
        let lr_diff = rgb_l1(l_avg, r_avg);
        let m_avg = (
            (l_avg.0 + r_avg.0) * 0.5,
            (l_avg.1 + r_avg.1) * 0.5,
            (l_avg.2 + r_avg.2) * 0.5,
        );
        margin_rgb[r] = m_avg;

        let mut rs = Vec::with_capacity(43);
        let mut gs = Vec::with_capacity(43);
        let mut bs = Vec::with_capacity(43);
        for c in (inner_start..inner_end).step_by(4) {
            let idx = r * stride + c * 3;
            rs.push(raw[idx]);
            gs.push(raw[idx + 1]);
            bs.push(raw[idx + 2]);
        }
        if rs.is_empty() {
            continue;
        }
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        let mid = rs.len() / 2;
        let med = (f64::from(rs[mid]), f64::from(gs[mid]), f64::from(bs[mid]));
        let md = rgb_l1(med, m_avg);
        margin_diff[r] = md;

        let mut max_l_edge = 0.0f64;
        for c in edge_l_lo..edge_l_hi {
            let d = rgb_l1(px_f64(raw, stride, r, c + 2), px_f64(raw, stride, r, c - 1));
            if d > max_l_edge {
                max_l_edge = d;
            }
        }
        let mut max_r_edge = 0.0f64;
        for c in edge_r_lo..edge_r_hi {
            let d = rgb_l1(px_f64(raw, stride, r, c - 2), px_f64(raw, stride, r, c + 1));
            if d > max_r_edge {
                max_r_edge = d;
            }
        }
        let se = max_l_edge.min(max_r_edge);
        side_edge[r] = se;

        let margin_luma = rgb_luma(m_avg);
        let card_luma = rgb_luma(med);
        let is_dark_bg = margin_luma < 45.0;
        let weber_contrast = (card_luma - margin_luma).abs() / margin_luma.max(12.0);
        let standard_hit = (md >= 22.0 && se >= 12.0) || (md >= 12.0 && se >= 24.0);
        let dark_mode_hit = is_dark_bg && md >= 8.0 && se >= 7.0 && weber_contrast >= 0.25;
        if lr_diff <= 50.0 && (standard_hit || dark_mode_hit) {
            card_row[r] = true;
            total_card_rows += 1;
            if dark_mode_hit && !standard_hit {
                dark_mode_rows += 1;
            }
        }
    }

    let is_dark_mode_card = total_card_rows > 0 && dark_mode_rows * 2 >= total_card_rows;

    let mut best_run: Option<(usize, usize)> = None;
    let mut r = 6usize;
    while r <= 132 {
        if !card_row[r] {
            r += 1;
            continue;
        }
        let start = r;
        let mut end = r;
        while end < 132 {
            if card_row[end + 1] {
                end += 1;
            } else if end + 2 <= 132 && card_row[end + 2] {
                end += 2;
            } else {
                break;
            }
        }
        if best_run.is_none_or(|(bs, be)| end - start > be - bs) {
            best_run = Some((start, end));
        }
        r = end + 1;
    }

    if let Some((r_top, r_bot)) = best_run {
        let y_top_ratio = (r_top as f64 / grid_h as f64) * top_ratio;
        let y_bot_ratio = ((r_bot + 1) as f64 / grid_h as f64) * top_ratio;
        let span_ratio = y_bot_ratio - y_top_ratio;
        let (max_top, max_bot, min_span, max_span) = if is_wide {
            (0.12, 0.27, 0.04, 0.24)
        } else {
            (0.115, 0.244, 0.045, 0.185)
        };
        if (0.015..=max_top).contains(&y_top_ratio)
            && y_bot_ratio <= max_bot
            && (min_span..=max_span).contains(&span_ratio)
        {
            let inner_top = (r_top + 2).min(r_bot);
            let inner_bot = r_bot.saturating_sub(2).max(inner_top);
            let count = (inner_bot - inner_top + 1).max(1) as f64;
            let avg_md: f64 = (inner_top..=inner_bot).map(|i| margin_diff[i]).sum::<f64>() / count;
            let avg_se: f64 = (inner_top..=inner_bot).map(|i| side_edge[i]).sum::<f64>() / count;

            let horiz_c_start = (inner_start + 4).min(grid_w / 2 - 2);
            let horiz_c_end = inner_end.saturating_sub(4).max(grid_w / 2 + 2);
            let horiz_edge_at = |row_idx: usize| -> f64 {
                let mut best_e = 0.0f64;
                for off in -2isize..=2 {
                    let rr = row_idx as isize + off;
                    if rr < 2 || rr >= (grid_h as isize - 2) {
                        continue;
                    }
                    let rr = rr as usize;
                    let mut acc = 0.0;
                    let mut cnt = 0usize;
                    for c in (horiz_c_start..horiz_c_end).step_by(4) {
                        acc += rgb_l1(
                            px_f64(raw, stride, rr - 2, c),
                            px_f64(raw, stride, rr + 2, c),
                        );
                        cnt += 1;
                    }
                    let val = acc / cnt.max(1) as f64;
                    if val > best_e {
                        best_e = val;
                    }
                }
                best_e
            };

            let min_h_edge = horiz_edge_at(r_top).min(horiz_edge_at(r_bot));
            let below_end = (r_bot + 7).min(134);
            let below_clear = if r_bot + 3 < below_end {
                let below_cnt = (below_end - (r_bot + 3)) as f64;
                let below_md: f64 = ((r_bot + 3)..below_end)
                    .map(|i| margin_diff[i])
                    .sum::<f64>()
                    / below_cnt;
                let below_cap = if is_dark_mode_card {
                    (avg_md * 0.65).max(8.0)
                } else {
                    (avg_md * 0.65).max(20.0)
                };
                below_md < below_cap
            } else {
                true
            };

            let mut all_r = Vec::new();
            let mut all_g = Vec::new();
            let mut all_b = Vec::new();
            let mut samples = Vec::new();
            for rr in (inner_top..=inner_bot).step_by(2) {
                for c in (inner_start..inner_end).step_by(4) {
                    let idx = rr * stride + c * 3;
                    let p = (raw[idx], raw[idx + 1], raw[idx + 2]);
                    samples.push(p);
                    all_r.push(p.0);
                    all_g.push(p.1);
                    all_b.push(p.2);
                }
            }
            all_r.sort_unstable();
            all_g.sort_unstable();
            all_b.sort_unstable();
            let m_idx = all_r.len() / 2;
            let card_bg = (
                f64::from(all_r[m_idx]),
                f64::from(all_g[m_idx]),
                f64::from(all_b[m_idx]),
            );
            let matching = samples
                .iter()
                .filter(|p| {
                    rgb_l1((f64::from(p.0), f64::from(p.1), f64::from(p.2)), card_bg) <= 26.0
                })
                .count();
            let uniform_ratio = matching as f64 / samples.len().max(1) as f64;

            let mut m_sum = (0.0f64, 0.0f64, 0.0f64);
            for m in &margin_rgb[inner_top..=inner_bot] {
                m_sum.0 += m.0;
                m_sum.1 += m.1;
                m_sum.2 += m.2;
            }
            let avg_margin_rgb = (m_sum.0 / count, m_sum.1 / count, m_sum.2 / count);
            let card_vs_margin = rgb_l1(card_bg, avg_margin_rgb);
            let mut has_midline_gutter = false;
            if card_vs_margin >= 18.0 {
                let row_count = (inner_bot - inner_top + 1).max(1) as f64;
                let mut consecutive_gutter_cols = 0usize;
                for c in 76..124 {
                    let mut bg_rows = 0usize;
                    for rr in inner_top..=inner_bot {
                        let px = px_f64(raw, stride, rr, c);
                        let d_margin = rgb_l1(px, avg_margin_rgb);
                        let d_card = rgb_l1(px, card_bg);
                        if d_margin <= 22.0 && d_margin + 12.0 < d_card {
                            bg_rows += 1;
                        }
                    }
                    if (bg_rows as f64 / row_count) >= 0.70 {
                        consecutive_gutter_cols += 1;
                        if consecutive_gutter_cols >= 3 {
                            has_midline_gutter = true;
                            break;
                        }
                    } else {
                        consecutive_gutter_cols = 0;
                    }
                }
            }

            if has_midline_gutter {
                return BannerDetectionResult {
                    detected: false,
                    confidence: 0.0,
                    y_top_ratio: Some(y_top_ratio),
                    y_bot_ratio: Some(y_bot_ratio),
                    margin_contrast: avg_md,
                    border_strength: avg_se.min(min_h_edge),
                    reason: "rejected_midline_gutter".to_string(),
                };
            }

            let (min_h_req, min_uniform_req) = if is_dark_mode_card {
                (6.5, 0.55)
            } else {
                (10.0, 0.45)
            };
            if below_clear && min_h_edge >= min_h_req && uniform_ratio >= min_uniform_req {
                let conf = (0.45
                    + ((avg_md / 120.0) * 0.30).min(0.30)
                    + ((avg_se / 80.0) * 0.15).min(0.15)
                    + ((min_h_edge / 60.0) * 0.10).min(0.10))
                .min(1.0);
                return BannerDetectionResult {
                    detected: true,
                    confidence: conf,
                    y_top_ratio: Some(y_top_ratio),
                    y_bot_ratio: Some(y_bot_ratio),
                    margin_contrast: avg_md,
                    border_strength: avg_se.min(min_h_edge),
                    reason: "floating_top_banner_card".to_string(),
                };
            }
        }
    }

    if let Some(base) = baseline {
        let base_owned;
        let base_ref: &RgbImage = if base.dimensions() != img.dimensions() {
            base_owned = image::imageops::resize(base, width, height, FilterType::Triangle);
            &base_owned
        } else {
            base
        };

        let bx0 = (f64::from(width) * 0.04).round() as u32;
        let by0 = (f64::from(height) * 0.05).round() as u32;
        let bw = ((f64::from(width) * 0.92).round() as u32)
            .max(1)
            .min(width.saturating_sub(bx0));
        let bh = ((f64::from(height) * 0.17).round() as u32)
            .max(1)
            .min(height.saturating_sub(by0));

        let body_y0 = (f64::from(height) * 0.26).round() as u32;
        let body_h = ((f64::from(height) * 0.69).round() as u32)
            .max(1)
            .min(height.saturating_sub(body_y0));

        let base_band = image::imageops::crop_imm(base_ref, bx0, by0, bw, bh).to_image();
        let cur_band = image::imageops::crop_imm(img, bx0, by0, bw, bh).to_image();
        let base_body = image::imageops::crop_imm(base_ref, 0, body_y0, width, body_h).to_image();
        let cur_body = image::imageops::crop_imm(img, 0, body_y0, width, body_h).to_image();

        let cur_contrast = top_band_card_contrast(img, is_wide);
        let base_contrast = top_band_card_contrast(base_ref, is_wide);
        let margin_w = ((f64::from(width) * 0.02).round() as u32).max(1).min(width);
        let margin_diff_ratio = changed_pixel_ratio_rgb(
            &image::imageops::crop_imm(base_ref, 0, by0, margin_w, bh).to_image(),
            &image::imageops::crop_imm(img, 0, by0, margin_w, bh).to_image(),
            16,
        );
        let band_diff_ratio = changed_pixel_ratio_rgb(&base_band, &cur_band, 16);
        let body_diff_ratio = changed_pixel_ratio_rgb(&base_body, &cur_body, 16);

        if cur_contrast > base_contrast + 5.0
            && margin_diff_ratio < 0.15
            && band_diff_ratio >= 0.30
            && body_diff_ratio < 0.03
        {
            return BannerDetectionResult {
                detected: true,
                confidence: (0.55 + band_diff_ratio * 0.4).min(0.95),
                y_top_ratio: Some(0.05),
                y_bot_ratio: Some(0.22),
                margin_contrast: cur_contrast,
                border_strength: 0.0,
                reason: "baseline_localized_top_banner_diff".to_string(),
            };
        }
    }

    BannerDetectionResult {
        detected: false,
        confidence: 0.0,
        y_top_ratio: None,
        y_bot_ratio: None,
        margin_contrast: 0.0,
        border_strength: 0.0,
        reason: "no_banner".to_string(),
    }
}

struct ColorBlob {
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    fill_ratio: f64,
    circularity: f64,
}

#[allow(clippy::too_many_arguments)]
fn find_blobs(
    mask: &[Vec<u8>],
    grid_w: usize,
    grid_h: usize,
    x0_ratio: f64,
    x1_ratio: f64,
    y0_ratio: f64,
    y1_ratio: f64,
    screen_aspect: f64,
    min_pixels: usize,
    min_btn_w: f64,
    max_btn_w: f64,
) -> Vec<ColorBlob> {
    let mut visited = vec![vec![0u8; grid_w]; grid_h];
    let mut blobs = Vec::new();
    let roi_w = x1_ratio - x0_ratio;
    let roi_h = y1_ratio - y0_ratio;

    for r in 0..grid_h {
        for c in 0..grid_w {
            if mask[r][c] == 0 || visited[r][c] != 0 {
                continue;
            }
            let mut q = VecDeque::new();
            q.push_back((r, c));
            visited[r][c] = 1;
            let (mut min_r, mut max_r, mut min_c, mut max_c) = (r, r, c, c);
            let (mut sum_r, mut sum_c, mut count) = (0usize, 0usize, 0usize);

            while let Some((cr, cc)) = q.pop_front() {
                count += 1;
                sum_r += cr;
                sum_c += cc;
                min_r = min_r.min(cr);
                max_r = max_r.max(cr);
                min_c = min_c.min(cc);
                max_c = max_c.max(cc);
                let neighbors = [
                    (cr.wrapping_sub(1), cc),
                    (cr + 1, cc),
                    (cr, cc.wrapping_sub(1)),
                    (cr, cc + 1),
                ];
                for (nr, nc) in neighbors {
                    if nr < grid_h && nc < grid_w && mask[nr][nc] != 0 && visited[nr][nc] == 0 {
                        visited[nr][nc] = 1;
                        q.push_back((nr, nc));
                    }
                }
            }

            if count < min_pixels {
                continue;
            }
            let bw = max_c - min_c + 1;
            let bh = max_r - min_r + 1;
            let fill = count as f64 / (bw * bh) as f64;
            let w_norm = (bw as f64 / grid_w as f64) * roi_w;
            let h_norm = (bh as f64 / grid_h as f64) * roi_h;
            if !(min_btn_w..=max_btn_w).contains(&w_norm) {
                continue;
            }
            let aspect = (w_norm * screen_aspect) / h_norm.max(1e-6);
            if !(0.65..=1.55).contains(&aspect) || fill < 0.40 {
                continue;
            }
            let corners_filled = if bw >= 6 && bh >= 6 {
                let inset_r = (bh / 10).max(1);
                let inset_c = (bw / 10).max(1);
                let r_lo = (min_r + inset_r).min(max_r);
                let r_hi = max_r.saturating_sub(inset_r).max(min_r);
                let c_lo = (min_c + inset_c).min(max_c);
                let c_hi = max_c.saturating_sub(inset_c).max(min_c);
                [
                    mask[r_lo][c_lo],
                    mask[r_lo][c_hi],
                    mask[r_hi][c_lo],
                    mask[r_hi][c_hi],
                ]
                .into_iter()
                .filter(|&v| v != 0)
                .count()
            } else {
                0
            };
            if fill >= 0.89 && corners_filled >= 3 {
                continue;
            }
            let aspect_score = (1.0 - (aspect - 1.0).abs() / 0.55).clamp(0.0, 1.0);
            let fill_score = (1.0 - (fill - 0.72).abs() / 0.35).clamp(0.0, 1.0);
            let circularity = 0.5 * aspect_score + 0.5 * fill_score;
            let cx = x0_ratio + ((sum_c as f64 / count as f64) / grid_w as f64) * roi_w;
            let cy = y0_ratio + ((sum_r as f64 / count as f64) / grid_h as f64) * roi_h;
            blobs.push(ColorBlob {
                cx,
                cy,
                w: w_norm,
                h: h_norm,
                fill_ratio: fill,
                circularity,
            });
        }
    }
    blobs
}

fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f64, f64, f64) {
    let rf = f64::from(r) / 255.0;
    let gf = f64::from(g) / 255.0;
    let bf = f64::from(b) / 255.0;
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;
    let val = max;
    let sat = if max > 1e-6 { delta / max } else { 0.0 };
    let hue = if delta <= 1e-6 {
        0.0
    } else if (max - rf).abs() < 1e-9 {
        60.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if (max - gf).abs() < 1e-9 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };
    (hue, sat, val)
}

#[allow(clippy::too_many_arguments)]
fn scan_call_region(
    img: &RgbImage,
    mode: &str,
    x0_ratio: f64,
    x1_ratio: f64,
    y0_ratio: f64,
    y1_ratio: f64,
    grid_w: usize,
    grid_h: usize,
    min_pixels: usize,
    min_btn_w: f64,
    max_btn_w: f64,
    min_dx: f64,
    max_dx: f64,
    max_dy: f64,
) -> Option<CallDetectionResult> {
    let (width, height) = img.dimensions();
    let x0 = (f64::from(width) * x0_ratio).round() as u32;
    let y0 = (f64::from(height) * y0_ratio).round() as u32;
    let x1 = ((f64::from(width) * x1_ratio).round() as u32)
        .max(x0 + 1)
        .min(width);
    let y1 = ((f64::from(height) * y1_ratio).round() as u32)
        .max(y0 + 1)
        .min(height);
    let roi = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
    let resized = image::imageops::resize(&roi, grid_w as u32, grid_h as u32, FilterType::Triangle);
    let raw = resized.as_raw();
    let stride = grid_w * 3;

    let mut red_mask = vec![vec![0u8; grid_w]; grid_h];
    let mut green_mask = vec![vec![0u8; grid_w]; grid_h];
    let mut red_count = 0usize;
    let mut green_count = 0usize;

    for r in 0..grid_h {
        for c in 0..grid_w {
            let idx = r * stride + c * 3;
            let (pr, pg, pb) = (raw[idx], raw[idx + 1], raw[idx + 2]);
            let (hue, sat, val) = rgb_to_hsv(pr, pg, pb);
            if sat >= 0.42 && val >= 0.55 {
                if hue <= 18.0 || hue >= 342.0 {
                    red_mask[r][c] = 1;
                    red_count += 1;
                } else if (82.0..=160.0).contains(&hue) {
                    green_mask[r][c] = 1;
                    green_count += 1;
                }
            }
        }
    }

    if red_count < min_pixels || green_count < min_pixels {
        return None;
    }

    let screen_aspect = f64::from(width) / f64::from(height);
    let red_blobs = find_blobs(
        &red_mask,
        grid_w,
        grid_h,
        x0_ratio,
        x1_ratio,
        y0_ratio,
        y1_ratio,
        screen_aspect,
        min_pixels,
        min_btn_w,
        max_btn_w,
    );
    let green_blobs = find_blobs(
        &green_mask,
        grid_w,
        grid_h,
        x0_ratio,
        x1_ratio,
        y0_ratio,
        y1_ratio,
        screen_aspect,
        min_pixels,
        min_btn_w,
        max_btn_w,
    );
    if red_blobs.is_empty() || green_blobs.is_empty() {
        return None;
    }

    let mut best: Option<(f64, &ColorBlob, &ColorBlob)> = None;
    for rb in &red_blobs {
        for gb in &green_blobs {
            let dx = gb.cx - rb.cx;
            let dy = (gb.cy - rb.cy).abs();
            if !(min_dx..=max_dx).contains(&dx) || dy > max_dy {
                continue;
            }
            let size_ratio = rb.w.min(gb.w) / rb.w.max(gb.w).max(1e-6);
            if size_ratio < 0.55 {
                continue;
            }
            if mode == "fullscreen" {
                let midpoint = (rb.cx + gb.cx) * 0.5;
                if rb.cx >= 0.45 || gb.cx <= 0.55 || (midpoint - 0.5).abs() > 0.16 {
                    continue;
                }
            }
            let align_score = (1.0 - dy / max_dy.max(1e-6)).clamp(0.0, 1.0);
            let circ_avg = (rb.circularity + gb.circularity) * 0.5;
            let score = (0.48
                + size_ratio * 0.20
                + circ_avg * 0.18
                + align_score * 0.08
                + (rb.fill_ratio + gb.fill_ratio) * 0.04)
                .min(0.99);
            if best.is_none_or(|(s, _, _)| score > s) {
                best = Some((score, rb, gb));
            }
        }
    }

    let (conf, rb, gb) = best?;
    Some(CallDetectionResult {
        detected: true,
        mode: Some(mode.to_string()),
        confidence: conf,
        red_button: Some(CallButtonNorm {
            cx: rb.cx,
            cy: rb.cy,
            w: rb.w,
            h: rb.h,
        }),
        green_button: Some(CallButtonNorm {
            cx: gb.cx,
            cy: gb.cy,
            w: gb.w,
            h: gb.h,
        }),
        reason: format!("incoming_call_{mode}"),
    })
}

/// Detect incoming call UI (compact top heads-up call banner or full-screen decline/accept circles).
pub fn detect_incoming_call(img: &RgbImage) -> CallDetectionResult {
    let (w, h) = img.dimensions();
    if w < 40 || h < 80 {
        return CallDetectionResult {
            detected: false,
            mode: None,
            confidence: 0.0,
            red_button: None,
            green_button: None,
            reason: "image_too_small".to_string(),
        };
    }

    let is_wide = w >= h || w >= 1400;
    let (top_x0, top_x1, top_y1, top_min_w, top_max_w, top_min_dx, top_max_dx, top_min_px) =
        if is_wide {
            (0.25, 0.85, 0.18, 0.025, 0.16, 0.03, 0.28, 12)
        } else {
            (0.55, 0.96, 0.16, 0.07, 0.20, 0.08, 0.28, 18)
        };

    if let Some(hit) = scan_call_region(
        img,
        "top_banner",
        top_x0,
        top_x1,
        0.012,
        top_y1,
        140,
        70,
        top_min_px,
        top_min_w,
        top_max_w,
        top_min_dx,
        top_max_dx,
        0.03,
    ) {
        return hit;
    }

    let (full_min_w, full_max_w, full_min_dx, full_max_dx, full_min_px) = if is_wide {
        (0.045, 0.24, 0.18, 0.78, 22)
    } else {
        (0.11, 0.28, 0.35, 0.75, 35)
    };

    if let Some(hit) = scan_call_region(
        img,
        "fullscreen",
        0.06,
        0.94,
        0.70,
        0.93,
        160,
        80,
        full_min_px,
        full_min_w,
        full_max_w,
        full_min_dx,
        full_max_dx,
        0.05,
    ) {
        return hit;
    }

    CallDetectionResult {
        detected: false,
        mode: None,
        confidence: 0.0,
        red_button: None,
        green_button: None,
        reason: "no_call".to_string(),
    }
}

/// Detect a floating push notification banner card near the top notification band, using
/// dark-mode Weber contrast, card-width validation, and midline-gutter rejection.
pub fn visual_top_banner_hint(png_bytes: &[u8]) -> VisionResult<bool> {
    let img = image::load_from_memory(png_bytes)?;
    let rgb = img.to_rgb8();
    Ok(detect_top_push_banner(&rgb, None).detected)
}

/// Number of samples per axis in the [`is_blank_screenshot`] grid (`32 x 32 = 1024` samples).
pub const BLANK_GRID: u32 = 32;
/// Luma (`0..=255`) strictly below which a sampled pixel counts as "black".
pub const BLANK_LUMA_THRESHOLD: u32 = 8;
/// Minimum percentage of grid samples that must be black/transparent to call a frame blank.
pub const BLANK_MIN_PERCENT: u32 = 98;

/// Fast blank / black-frame detector for tightly packed RGB24 buffers (zero PNG decode).
///
/// Uses the exact same `32 x 32` grid sampling and Rec.601 luma threshold as
/// [`is_blank_screenshot`]. Returns `false` if dimensions are zero or the buffer is too small.
pub fn is_blank_rgb24(rgb: &[u8], width: u32, height: u32) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let Some(expected) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
    else {
        return false;
    };
    if rgb.len() < expected {
        return false;
    }
    let stride = width as usize * 3;
    let mut blank = 0u32;
    for gy in 0..BLANK_GRID {
        let y = (((u64::from(gy) * 2 + 1) * u64::from(height) / (u64::from(BLANK_GRID) * 2)) as u32)
            .min(height - 1) as usize;
        let row = y * stride;
        for gx in 0..BLANK_GRID {
            let x = (((u64::from(gx) * 2 + 1) * u64::from(width) / (u64::from(BLANK_GRID) * 2))
                as u32)
                .min(width - 1) as usize;
            let idx = row + x * 3;
            let luma = (299 * u32::from(rgb[idx])
                + 587 * u32::from(rgb[idx + 1])
                + 114 * u32::from(rgb[idx + 2]))
                / 1000;
            if luma < BLANK_LUMA_THRESHOLD {
                blank += 1;
            }
        }
    }
    blank * 100 >= BLANK_MIN_PERCENT * BLANK_GRID * BLANK_GRID
}

/// Fast blank / black-frame detector for screenshots (e.g. `FLAG_SECURE` windows, screen-off
/// captures, failed encoder frames).
///
/// Samples a `32 x 32` grid spread over the whole image; a sample is "blank" when its alpha is `0`
/// or its Rec.601 luma is `< 8`. Returns `true` when at least `98%` of the samples are blank.
/// Undecodable / empty input returns `false` (it is not provably a blank frame).
pub fn is_blank_screenshot(png_bytes: &[u8]) -> bool {
    if png_bytes.is_empty() {
        return false;
    }
    let Ok(img) = image::load_from_memory(png_bytes) else {
        return false;
    };
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return false;
    }
    let mut blank = 0u32;
    for gy in 0..BLANK_GRID {
        let y = ((u64::from(gy) * 2 + 1) * u64::from(h) / (u64::from(BLANK_GRID) * 2)) as u32;
        for gx in 0..BLANK_GRID {
            let x = ((u64::from(gx) * 2 + 1) * u64::from(w) / (u64::from(BLANK_GRID) * 2)) as u32;
            let p = rgba.get_pixel(x.min(w - 1), y.min(h - 1));
            let luma =
                (299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2])) / 1000;
            if p[3] == 0 || luma < BLANK_LUMA_THRESHOLD {
                blank += 1;
            }
        }
    }
    blank * 100 >= BLANK_MIN_PERCENT * BLANK_GRID * BLANK_GRID
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    fn png(img: RgbaImage) -> Vec<u8> {
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn detects_black_and_fully_transparent_frames() {
        assert!(is_blank_screenshot(&png(RgbaImage::from_pixel(
            200,
            400,
            Rgba([0, 0, 0, 255])
        ))));
        assert!(is_blank_screenshot(&png(RgbaImage::from_pixel(
            200,
            400,
            Rgba([200, 90, 30, 0])
        ))));
        // Near-black (luma 7) still blank; luma 8 is not.
        assert!(is_blank_screenshot(&png(RgbaImage::from_pixel(
            64,
            64,
            Rgba([7, 7, 7, 255])
        ))));
        assert!(!is_blank_screenshot(&png(RgbaImage::from_pixel(
            64,
            64,
            Rgba([8, 8, 8, 255])
        ))));
    }

    #[test]
    fn rejects_normal_content_and_tiny_sparse_content_threshold() {
        assert!(!is_blank_screenshot(&png(RgbaImage::from_pixel(
            100,
            100,
            Rgba([245, 245, 245, 255])
        ))));
        // A bright block covering ~10% of the area => not blank.
        let mut img = RgbaImage::from_pixel(320, 320, Rgba([0, 0, 0, 255]));
        for y in 0..100 {
            for x in 0..100 {
                img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        assert!(!is_blank_screenshot(&png(img)));
        // A single bright sample row/col pair survives only if >2% of samples bright: one stripe
        // of width 1/32 of the image hits 32 of 1024 samples (3.1%) => not blank.
        let mut stripe = RgbaImage::from_pixel(320, 320, Rgba([0, 0, 0, 255]));
        for y in 0..320 {
            for x in 150..170 {
                stripe.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        assert!(!is_blank_screenshot(&png(stripe)));
        // A tiny speck (< 2% of samples) is still considered blank.
        let mut speck = RgbaImage::from_pixel(320, 320, Rgba([0, 0, 0, 255]));
        for y in 0..20 {
            for x in 0..20 {
                speck.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        assert!(is_blank_screenshot(&png(speck)));
    }

    #[test]
    fn invalid_or_empty_bytes_are_not_blank() {
        assert!(!is_blank_screenshot(&[]));
        assert!(!is_blank_screenshot(b"not an image"));
    }

    #[test]
    fn is_blank_rgb24_matches_is_blank_screenshot() {
        let black = vec![0u8; 64 * 64 * 3];
        assert!(is_blank_rgb24(&black, 64, 64));

        let dim = vec![7u8; 64 * 64 * 3];
        assert!(is_blank_rgb24(&dim, 64, 64));

        let visible = vec![8u8; 64 * 64 * 3];
        assert!(!is_blank_rgb24(&visible, 64, 64));

        let white = vec![240u8; 64 * 64 * 3];
        assert!(!is_blank_rgb24(&white, 64, 64));

        assert!(!is_blank_rgb24(&[], 0, 0));
        assert!(!is_blank_rgb24(&[0u8; 10], 64, 64));
    }

    #[test]
    fn detect_top_push_banner_handles_dark_mode_weber_and_rejects_midline_gutter() {
        // Dark-mode phone screen (bg luma ~12) with floating dark-gray notification card (luma ~34)
        let mut dark = RgbImage::from_pixel(400, 800, image::Rgb([12, 12, 14]));
        for y in 40..120u32 {
            for x in 20..380u32 {
                dark.put_pixel(x, y, image::Rgb([34, 34, 38]));
            }
        }
        let res = detect_top_push_banner(&dark, None);
        assert!(
            res.detected,
            "dark-mode Weber banner should be detected: {res:?}"
        );

        // Split two-column widget with background-colored midline gutter -> MUST be rejected
        let mut split = RgbImage::from_pixel(400, 800, image::Rgb([240, 240, 240]));
        for y in 40..120u32 {
            for x in 20..185u32 {
                split.put_pixel(x, y, image::Rgb([40, 40, 40]));
            }
            for x in 215..380u32 {
                split.put_pixel(x, y, image::Rgb([40, 40, 40]));
            }
        }
        let split_res = detect_top_push_banner(&split, None);
        assert!(
            !split_res.detected,
            "two-column widget must not trigger banner: {split_res:?}"
        );
        assert_eq!(split_res.reason, "rejected_midline_gutter");
    }

    #[test]
    fn detect_incoming_call_detects_circles_and_rejects_rectangular_bars() {
        // Fullscreen incoming call: red circle on left (x=0.25, y=0.82), green circle on right (x=0.75, y=0.82)
        let mut call = RgbImage::from_pixel(400, 800, image::Rgb([20, 24, 30]));
        let draw_circle = |img: &mut RgbImage, cx: i32, cy: i32, r: i32, col: image::Rgb<u8>| {
            for y in (cy - r).max(0)..=(cy + r).min(img.height() as i32 - 1) {
                for x in (cx - r).max(0)..=(cx + r).min(img.width() as i32 - 1) {
                    let dx = x - cx;
                    let dy = y - cy;
                    if dx * dx + dy * dy <= r * r {
                        img.put_pixel(x as u32, y as u32, col);
                    }
                }
            }
        };
        draw_circle(&mut call, 100, 656, 36, image::Rgb([235, 45, 45]));
        draw_circle(&mut call, 300, 656, 36, image::Rgb([45, 210, 75]));
        let res = detect_incoming_call(&call);
        assert!(res.detected, "expected fullscreen call detection: {res:?}");
        assert_eq!(res.mode.as_deref(), Some("fullscreen"));

        // Solid filled rectangular red/green squares -> rejected by corner-fill check
        let mut rects = RgbImage::from_pixel(400, 800, image::Rgb([20, 24, 30]));
        for y in 620..692u32 {
            for x in 64..136u32 {
                rects.put_pixel(x, y, image::Rgb([235, 45, 45]));
            }
            for x in 264..336u32 {
                rects.put_pixel(x, y, image::Rgb([45, 210, 75]));
            }
        }
        let rect_res = detect_incoming_call(&rects);
        assert!(
            !rect_res.detected,
            "solid filled rectangles must not trigger call guard: {rect_res:?}"
        );
    }
}
