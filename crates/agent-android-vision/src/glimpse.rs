//! Native-resolution "Glimpse" crop-and-zoom pipeline for fine-grained GUI grounding.
//!
//! Operates on raw pre-downscale screenshots to crop around a target bounding box, point,
//! or `@eN` element ref with configurable padding & zoom, caps encoded output strictly to
//! `<= 1920px` on the long edge, returns exact crop-to-screen coordinate transform metadata
//! (`origin_x`, `origin_y`, `scale`, `coord_space`), and filters/remaps all elements
//! intersecting the crop.

use std::io::Cursor;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat};
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::ocr::{BBox, UiElement};
use crate::som::{
    DEFAULT_INLINE_IMAGE_QUALITY, InlineImageBlock, MAX_INLINE_IMAGE_MAX_DIM, RegionCrop,
    SomOptions, draw_som_markup_on_image,
};

/// Default pixel padding added around a target bbox or element when cropping a glimpse.
pub const DEFAULT_GLIMPSE_PADDING_PX: u32 = 48;
/// Default magnification factor applied to the cropped region (before `<= 1920px` capping).
pub const DEFAULT_GLIMPSE_ZOOM: f64 = 2.0;
/// Minimum permitted magnification factor.
pub const MIN_GLIMPSE_ZOOM: f64 = 0.25;
/// Maximum permitted magnification factor.
pub const MAX_GLIMPSE_ZOOM: f64 = 8.0;
/// Hard output long-edge cap (`<= 1920px`), matching MCP inline image ceilings.
pub const MAX_GLIMPSE_DIM: u32 = MAX_INLINE_IMAGE_MAX_DIM;
/// Default half-extent (px) when glimpsing around a single `(x, y)` coordinate point.
pub const DEFAULT_GLIMPSE_POINT_HALF_EXTENT_PX: u32 = 160;

/// Target specification for a native-resolution glimpse crop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GlimpseTarget {
    /// Crop around an explicit screen-space bounding box.
    BBox { bbox: BBox },
    /// Crop around a screen-space `(x, y)` center point with optional half-extents.
    Point {
        x: i32,
        y: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        half_width: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        half_height: Option<u32>,
    },
    /// Crop around a named element reference (e.g. `"@e4"` or `"e4"`).
    ElementRef {
        #[serde(rename = "ref")]
        element_ref: String,
    },
}

/// Configuration for [`render_glimpse_png`] and [`render_glimpse_from_image`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlimpseOptions {
    pub target: GlimpseTarget,
    /// Padding (px in target coordinate space) added to every side of the resolved target box.
    #[serde(default = "default_glimpse_padding")]
    pub padding_px: u32,
    /// Desired magnification factor (`0.25..=8.0`), automatically bounded by `max_dim <= 1920`.
    #[serde(default = "default_glimpse_zoom")]
    pub zoom: f64,
    /// Output image long-edge ceiling (clamped to `<= 1920px`).
    #[serde(default = "default_glimpse_max_dim")]
    pub max_dim: u32,
    /// Output encoding format: `"png"` or `"jpeg"` (default `"jpeg"`).
    #[serde(default = "default_glimpse_format")]
    pub format: String,
    /// JPEG quality (`10..=100`, ignored for PNG).
    #[serde(default = "default_glimpse_quality")]
    pub quality: u8,
    /// Coordinate space label for `transform.coord_space` (`"pixel"` or `"point"`).
    #[serde(default = "default_glimpse_coord_space")]
    pub coord_space: String,
    /// Optional logical display size `(w, h)` when `elements`/target coordinates differ from raw
    /// screenshot pixel dimensions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_size: Option<(u32, u32)>,
    /// Whether to draw Set-of-Mark annotations on the zoomed crop for intersecting elements.
    #[serde(default)]
    pub draw_som: bool,
    /// Optional SoM rendering overrides when `draw_som` is `true`.
    #[serde(skip)]
    pub som_options: Option<SomOptions>,
}

const fn default_glimpse_padding() -> u32 {
    DEFAULT_GLIMPSE_PADDING_PX
}
const fn default_glimpse_zoom() -> f64 {
    DEFAULT_GLIMPSE_ZOOM
}
const fn default_glimpse_max_dim() -> u32 {
    MAX_GLIMPSE_DIM
}
fn default_glimpse_format() -> String {
    "jpeg".to_string()
}
const fn default_glimpse_quality() -> u8 {
    DEFAULT_INLINE_IMAGE_QUALITY
}
fn default_glimpse_coord_space() -> String {
    "pixel".to_string()
}

impl GlimpseOptions {
    pub fn around_bbox(bbox: BBox) -> Self {
        Self {
            target: GlimpseTarget::BBox { bbox },
            padding_px: DEFAULT_GLIMPSE_PADDING_PX,
            zoom: DEFAULT_GLIMPSE_ZOOM,
            max_dim: MAX_GLIMPSE_DIM,
            format: default_glimpse_format(),
            quality: DEFAULT_INLINE_IMAGE_QUALITY,
            coord_space: default_glimpse_coord_space(),
            logical_size: None,
            draw_som: false,
            som_options: None,
        }
    }

    pub fn around_point(x: i32, y: i32) -> Self {
        Self {
            target: GlimpseTarget::Point {
                x,
                y,
                half_width: None,
                half_height: None,
            },
            ..Self::around_bbox(BBox::default())
        }
    }

    pub fn around_ref(element_ref: impl Into<String>) -> Self {
        Self {
            target: GlimpseTarget::ElementRef {
                element_ref: element_ref.into(),
            },
            ..Self::around_bbox(BBox::default())
        }
    }
}

/// Exact affine mapping between zoomed glimpse crop pixels and full-screen coordinates.
///
/// Mapping formulas:
/// - `screen_x = origin_x + crop_x / scale_x`
/// - `screen_y = origin_y + crop_y / scale_y`
/// - `crop_x = (screen_x - origin_x) * scale_x`
/// - `crop_y = (screen_y - origin_y) * scale_y`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlimpseTransform {
    /// Crop left origin in screen coordinates (`coord_space`).
    pub origin_x: u32,
    /// Crop top origin in screen coordinates (`coord_space`).
    pub origin_y: u32,
    /// Unscaled crop width in screen coordinates.
    pub crop_width: u32,
    /// Unscaled crop height in screen coordinates.
    pub crop_height: u32,
    /// Encoded glimpse output image width (`<= 1920`).
    pub output_width: u32,
    /// Encoded glimpse output image height (`<= 1920`).
    pub output_height: u32,
    /// Effective isotropic zoom ratio (`output_pixels / screen_crop_units`).
    pub scale: f64,
    /// Exact horizontal zoom ratio (`output_width / crop_width`).
    pub scale_x: f64,
    /// Exact vertical zoom ratio (`output_height / crop_height`).
    pub scale_y: f64,
    /// Screen coordinate space (`"pixel"` or `"point"`).
    pub coord_space: String,
}

impl GlimpseTransform {
    /// Map a point `(cx, cy)` in encoded glimpse image pixels back to full-screen coordinates.
    pub fn crop_to_screen(&self, cx: f64, cy: f64) -> (f64, f64) {
        let sx = if self.scale_x > 0.0 {
            self.scale_x
        } else {
            1.0
        };
        let sy = if self.scale_y > 0.0 {
            self.scale_y
        } else {
            1.0
        };
        (
            f64::from(self.origin_x) + cx / sx,
            f64::from(self.origin_y) + cy / sy,
        )
    }

    /// Map a point `(sx, sy)` in full-screen coordinates into encoded glimpse image pixels.
    pub fn screen_to_crop(&self, sx: f64, sy: f64) -> (f64, f64) {
        (
            (sx - f64::from(self.origin_x)) * self.scale_x,
            (sy - f64::from(self.origin_y)) * self.scale_y,
        )
    }

    /// Map a bounding box in glimpse image pixels back to full-screen coordinates.
    pub fn bbox_crop_to_screen(&self, b: BBox) -> BBox {
        let (x0, y0) = self.crop_to_screen(f64::from(b.x), f64::from(b.y));
        let (x1, y1) = self.crop_to_screen(f64::from(b.x2()), f64::from(b.y2()));
        let rx0 = x0.round() as i32;
        let ry0 = y0.round() as i32;
        let rx1 = x1.round() as i32;
        let ry1 = y1.round() as i32;
        BBox::new(rx0, ry0, (rx1 - rx0).max(1), (ry1 - ry0).max(1))
    }

    /// Map a screen-space bounding box into clipped glimpse image pixels.
    pub fn bbox_screen_to_crop(&self, b: BBox) -> BBox {
        let (x0, y0) = self.screen_to_crop(f64::from(b.x), f64::from(b.y));
        let (x1, y1) = self.screen_to_crop(f64::from(b.x2()), f64::from(b.y2()));
        let rx0 = (x0.round() as i32).clamp(0, self.output_width as i32);
        let ry0 = (y0.round() as i32).clamp(0, self.output_height as i32);
        let rx1 = (x1.round() as i32).clamp(rx0, self.output_width as i32);
        let ry1 = (y1.round() as i32).clamp(ry0, self.output_height as i32);
        BBox::new(rx0, ry0, (rx1 - rx0).max(1), (ry1 - ry0).max(1))
    }

    /// Zoom-consistency confidence error (`0.0` at crop center, `1.0` at crop edge/corner).
    ///
    /// Implements the zero-cost zoom-consistency routing metric: a refined step-2 click close
    /// to the glimpse center confirms the coarse step-1 localization.
    pub fn zoom_consistency_error(&self, crop_point: (f64, f64)) -> f64 {
        let half_w = (f64::from(self.output_width) * 0.5).max(1.0);
        let half_h = (f64::from(self.output_height) * 0.5).max(1.0);
        let dx = (crop_point.0 - half_w) / half_w;
        let dy = (crop_point.1 - half_h) / half_h;
        ((dx * dx + dy * dy).sqrt() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
    }
}

/// Element intersecting a glimpse crop, carrying both its original screen element and
/// crop-space projected geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlimpseElement {
    pub element: UiElement,
    pub crop_bounds: BBox,
    pub crop_center: (i32, i32),
    pub overlap_ratio: f64,
}

/// Output of [`render_glimpse_png`] / [`render_glimpse_from_image`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlimpseResult {
    #[serde(skip_serializing)]
    pub image_bytes: Vec<u8>,
    pub mime_type: String,
    pub inline_image: InlineImageBlock,
    pub transform: GlimpseTransform,
    pub resolved_target_bbox: BBox,
    pub elements: Vec<GlimpseElement>,
}

fn normalize_ref_id(raw: &str) -> String {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix('@') {
        format!("@{}", rest.to_ascii_lowercase())
    } else if t.starts_with('e') || t.starts_with('E') {
        format!("@{}", t.to_ascii_lowercase())
    } else {
        format!("@e{}", t.to_ascii_lowercase())
    }
}

/// Resolve a [`GlimpseTarget`] into a clamped [`RegionCrop`] inside `screen_w x screen_h`
/// along with the unpadded resolved target [`BBox`].
pub fn resolve_glimpse_crop(
    target: &GlimpseTarget,
    elements: &[UiElement],
    screen_w: u32,
    screen_h: u32,
    padding_px: u32,
) -> VisionResult<(RegionCrop, BBox)> {
    if screen_w == 0 || screen_h == 0 {
        return Err(VisionError::InvalidArgs(
            "Glimpse screen dimensions must be non-zero.".into(),
        ));
    }

    let raw_target = match target {
        GlimpseTarget::BBox { bbox } => {
            if bbox.width <= 0 || bbox.height <= 0 {
                return Err(VisionError::InvalidArgs(format!(
                    "Glimpse target bbox must have positive width and height, got {bbox:?}."
                )));
            }
            *bbox
        }
        GlimpseTarget::Point {
            x,
            y,
            half_width,
            half_height,
        } => {
            let hw = half_width
                .unwrap_or(DEFAULT_GLIMPSE_POINT_HALF_EXTENT_PX)
                .max(8) as i32;
            let hh = half_height
                .unwrap_or(DEFAULT_GLIMPSE_POINT_HALF_EXTENT_PX)
                .max(8) as i32;
            BBox::new(x.saturating_sub(hw), y.saturating_sub(hh), hw * 2, hh * 2)
        }
        GlimpseTarget::ElementRef { element_ref } => {
            let wanted = normalize_ref_id(element_ref);
            let found = elements
                .iter()
                .find(|el| normalize_ref_id(&el.element_ref) == wanted)
                .ok_or_else(|| {
                    VisionError::InvalidArgs(format!(
                        "Glimpse target element ref '{element_ref}' not found in observation."
                    ))
                })?;
            if found.bounds.width <= 0 || found.bounds.height <= 0 {
                return Err(VisionError::InvalidArgs(format!(
                    "Glimpse target element '{}' has empty bounds {:?}.",
                    found.element_ref, found.bounds
                )));
            }
            found.bounds
        }
    };

    let sw = screen_w as i32;
    let sh = screen_h as i32;
    let pad = padding_px as i32;

    let x0 = raw_target.x.saturating_sub(pad).clamp(0, sw - 1);
    let y0 = raw_target.y.saturating_sub(pad).clamp(0, sh - 1);
    let x1 = raw_target.x2().saturating_add(pad).clamp(x0 + 1, sw);
    let y1 = raw_target.y2().saturating_add(pad).clamp(y0 + 1, sh);

    let crop = RegionCrop {
        x: x0 as u32,
        y: y0 as u32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    Ok((crop, raw_target))
}

/// Filter `elements` to those intersecting `crop` and project their bounds into zoomed glimpse
/// image pixel coordinates using `transform`.
pub fn filter_elements_in_crop(
    elements: &[UiElement],
    crop: RegionCrop,
    transform: &GlimpseTransform,
) -> Vec<GlimpseElement> {
    let cx0 = crop.x as i32;
    let cy0 = crop.y as i32;
    let cx1 = crop.x.saturating_add(crop.width) as i32;
    let cy1 = crop.y.saturating_add(crop.height) as i32;

    let mut out = Vec::new();
    for el in elements {
        let b = el.bounds;
        if b.width <= 0 || b.height <= 0 {
            continue;
        }
        let ix0 = b.x.max(cx0);
        let iy0 = b.y.max(cy0);
        let ix1 = b.x2().min(cx1);
        let iy1 = b.y2().min(cy1);
        if ix1 <= ix0 || iy1 <= iy0 {
            continue;
        }
        let inter_area = i64::from(ix1 - ix0) * i64::from(iy1 - iy0);
        let el_area = b.area().max(1);
        let overlap_ratio = ((inter_area as f64 / el_area as f64) * 10_000.0).round() / 10_000.0;
        let clipped_screen = BBox::new(ix0, iy0, ix1 - ix0, iy1 - iy0);
        let crop_bounds = transform.bbox_screen_to_crop(clipped_screen);
        let crop_center = crop_bounds.center();
        out.push(GlimpseElement {
            element: el.clone(),
            crop_bounds,
            crop_center,
            overlap_ratio,
        });
    }
    out
}

/// Render a native-resolution glimpse from an already-decoded [`DynamicImage`].
pub fn render_glimpse_from_image(
    img: &DynamicImage,
    elements: &[UiElement],
    opts: &GlimpseOptions,
) -> VisionResult<GlimpseResult> {
    let (phys_w, phys_h) = img.dimensions();
    if phys_w == 0 || phys_h == 0 {
        return Err(VisionError::InvalidArgs("Glimpse image is empty.".into()));
    }
    let (screen_w, screen_h) = match opts.logical_size {
        Some((lw, lh)) if lw > 0 && lh > 0 => (lw, lh),
        _ => (phys_w, phys_h),
    };

    let (screen_crop, resolved_target_bbox) =
        resolve_glimpse_crop(&opts.target, elements, screen_w, screen_h, opts.padding_px)?;

    // Project logical crop into physical screenshot pixels before cropping so native pixels are preserved.
    let phys_sx = f64::from(phys_w) / f64::from(screen_w);
    let phys_sy = f64::from(phys_h) / f64::from(screen_h);
    let px_x0 = ((f64::from(screen_crop.x) * phys_sx).floor() as u32).min(phys_w - 1);
    let px_y0 = ((f64::from(screen_crop.y) * phys_sy).floor() as u32).min(phys_h - 1);
    let px_x1 = ((f64::from(screen_crop.x + screen_crop.width) * phys_sx).ceil() as u32)
        .clamp(px_x0 + 1, phys_w);
    let px_y1 = ((f64::from(screen_crop.y + screen_crop.height) * phys_sy).ceil() as u32)
        .clamp(px_y0 + 1, phys_h);
    let px_w = px_x1 - px_x0;
    let px_h = px_y1 - px_y0;

    let cropped = img.crop_imm(px_x0, px_y0, px_w, px_h);

    let req_zoom = if opts.zoom.is_finite() {
        opts.zoom.clamp(MIN_GLIMPSE_ZOOM, MAX_GLIMPSE_ZOOM)
    } else {
        DEFAULT_GLIMPSE_ZOOM
    };
    let cap = opts.max_dim.clamp(64, MAX_GLIMPSE_DIM);

    let desired_w = (f64::from(px_w) * req_zoom).round().max(1.0);
    let desired_h = (f64::from(px_h) * req_zoom).round().max(1.0);
    let desired_long = desired_w.max(desired_h);
    let cap_factor = if desired_long > f64::from(cap) {
        f64::from(cap) / desired_long
    } else {
        1.0
    };
    let out_w = ((desired_w * cap_factor).round() as u32).clamp(1, cap);
    let out_h = ((desired_h * cap_factor).round() as u32).clamp(1, cap);

    let mut zoomed = if out_w == px_w && out_h == px_h {
        cropped
    } else {
        let filter = if out_w >= px_w || out_h >= px_h {
            FilterType::CatmullRom
        } else {
            FilterType::Triangle
        };
        cropped.resize_exact(out_w, out_h, filter)
    };

    let scale_x = f64::from(out_w) / f64::from(screen_crop.width.max(1));
    let scale_y = f64::from(out_h) / f64::from(screen_crop.height.max(1));
    let scale = ((scale_x + scale_y) * 0.5 * 10_000.0).round() / 10_000.0;

    let coord_space = if opts.coord_space.trim().is_empty() {
        "pixel".to_string()
    } else {
        opts.coord_space.trim().to_ascii_lowercase()
    };

    let transform = GlimpseTransform {
        origin_x: screen_crop.x,
        origin_y: screen_crop.y,
        crop_width: screen_crop.width,
        crop_height: screen_crop.height,
        output_width: out_w,
        output_height: out_h,
        scale,
        scale_x: (scale_x * 10_000.0).round() / 10_000.0,
        scale_y: (scale_y * 10_000.0).round() / 10_000.0,
        coord_space,
    };

    let filtered = filter_elements_in_crop(elements, screen_crop, &transform);

    if opts.draw_som && !filtered.is_empty() {
        let crop_elems: Vec<UiElement> = filtered
            .iter()
            .map(|ge| {
                let mut e = ge.element.clone();
                e.bounds = ge.crop_bounds;
                e.center = ge.crop_center;
                e
            })
            .collect();
        let mut rgba = zoomed.to_rgba8();
        let som_opts = opts.som_options.unwrap_or_else(SomOptions::adaptive_v2);
        draw_som_markup_on_image(&mut rgba, &crop_elems, som_opts);
        zoomed = DynamicImage::ImageRgba8(rgba);
    }

    let fmt = opts.format.trim().to_ascii_lowercase();
    let (image_bytes, mime_type) = if fmt == "png" {
        let mut buf = Vec::new();
        zoomed.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)?;
        (buf, "image/png".to_string())
    } else {
        let rgb = DynamicImage::ImageRgb8(zoomed.to_rgb8());
        let mut buf = Vec::new();
        let mut enc = JpegEncoder::new_with_quality(&mut buf, opts.quality.clamp(10, 100));
        enc.encode_image(&rgb)?;
        (buf, "image/jpeg".to_string())
    };

    let inline_image = InlineImageBlock {
        block_type: "image".to_string(),
        data: B64.encode(&image_bytes),
        mime_type: mime_type.clone(),
    };

    Ok(GlimpseResult {
        image_bytes,
        mime_type,
        inline_image,
        transform,
        resolved_target_bbox,
        elements: filtered,
    })
}

/// Decode PNG/JPEG screenshot bytes and render a native-resolution glimpse crop-and-zoom.
pub fn render_glimpse_png(
    png_bytes: &[u8],
    elements: &[UiElement],
    opts: &GlimpseOptions,
) -> VisionResult<GlimpseResult> {
    let img = image::load_from_memory(png_bytes)?;
    render_glimpse_from_image(&img, elements, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn sample_png(w: u32, h: u32) -> Vec<u8> {
        let mut img = RgbaImage::from_pixel(w, h, Rgba([240, 244, 250, 255]));
        for y in 200..260u32.min(h) {
            for x in 100..220u32.min(w) {
                img.put_pixel(x, y, Rgba([30, 90, 220, 255]));
            }
        }
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    fn make_elem(n: usize, x: i32, y: i32, w: i32, h: i32) -> UiElement {
        UiElement {
            element_ref: format!("@e{n}"),
            label: format!("Item {n}"),
            role: "button".into(),
            source: "ax".into(),
            bounds: BBox::new(x, y, w, h),
            center: (x + w / 2, y + h / 2),
            clickable: true,
            enabled: true,
            ..Default::default()
        }
    }

    #[test]
    fn glimpse_crops_zooms_and_roundtrips_screen_coordinates() {
        let png = sample_png(1080, 2400);
        let elems = vec![
            make_elem(1, 100, 200, 120, 60),
            make_elem(2, 160, 220, 40, 40),
            make_elem(3, 800, 1800, 100, 80),
        ];

        let mut opts = GlimpseOptions::around_ref("@e1");
        opts.padding_px = 40;
        opts.zoom = 2.0;
        opts.format = "png".into();
        let res = render_glimpse_png(&png, &elems, &opts).unwrap();

        assert_eq!(res.mime_type, "image/png");
        assert_eq!(&res.image_bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(res.transform.origin_x, 60);
        assert_eq!(res.transform.origin_y, 160);
        assert_eq!(res.transform.crop_width, 200);
        assert_eq!(res.transform.crop_height, 140);
        assert_eq!(res.transform.output_width, 400);
        assert_eq!(res.transform.output_height, 280);
        assert!((res.transform.scale - 2.0).abs() < 1e-3);
        assert_eq!(res.transform.coord_space, "pixel");

        // Exact crop <-> screen round-trip.
        let (cx, cy) = res.transform.screen_to_crop(160.0, 230.0);
        assert!((cx - 200.0).abs() < 1e-3);
        assert!((cy - 140.0).abs() < 1e-3);
        let (sx, sy) = res.transform.crop_to_screen(cx, cy);
        assert!((sx - 160.0).abs() < 1e-3);
        assert!((sy - 230.0).abs() < 1e-3);

        // Only intersecting elements (@e1 and @e2) are returned; distant @e3 is filtered out.
        let refs: Vec<&str> = res
            .elements
            .iter()
            .map(|e| e.element.element_ref.as_str())
            .collect();
        assert_eq!(refs, vec!["@e1", "@e2"]);
        assert_eq!(res.elements[0].overlap_ratio, 1.0);
        assert_eq!(res.elements[0].crop_bounds, BBox::new(80, 80, 240, 120));

        // Center point has near-zero zoom consistency error; corner approaches 1.0.
        assert!(res.transform.zoom_consistency_error((200.0, 140.0)) < 0.01);
        assert!(res.transform.zoom_consistency_error((0.0, 0.0)) > 0.95);
    }

    #[test]
    fn glimpse_caps_output_at_1920px_and_supports_point_and_som() {
        let png = sample_png(1200, 2400);
        let elems = vec![make_elem(1, 100, 100, 900, 900)];
        let mut opts = GlimpseOptions::around_bbox(BBox::new(100, 100, 900, 900));
        opts.padding_px = 50;
        opts.zoom = 4.0; // 1000 * 4 = 4000 -> must cap at 1920!
        opts.max_dim = 4096; // even if caller asks for >1920, ceiling enforces 1920
        opts.draw_som = true;
        let res = render_glimpse_png(&png, &elems, &opts).unwrap();

        assert_eq!(res.mime_type, "image/jpeg");
        assert!(res.transform.output_width <= 1920);
        assert!(res.transform.output_height <= 1920);
        assert_eq!(
            res.transform.output_width.max(res.transform.output_height),
            1920
        );

        let pt_opts = GlimpseOptions::around_point(10, 10);
        let pt_res = render_glimpse_png(&png, &elems, &pt_opts).unwrap();
        assert_eq!(pt_res.transform.origin_x, 0);
        assert_eq!(pt_res.transform.origin_y, 0);
    }

    #[test]
    fn glimpse_rejects_unknown_ref_and_empty_bbox() {
        let png = sample_png(400, 400);
        assert!(render_glimpse_png(&png, &[], &GlimpseOptions::around_ref("@e99")).is_err());
        assert!(
            render_glimpse_png(
                &png,
                &[],
                &GlimpseOptions::around_bbox(BBox::new(0, 0, 0, 10))
            )
            .is_err()
        );
    }
}
