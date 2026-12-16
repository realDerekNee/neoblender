//! Reference outline comparison (`neoblender compare`, MCP `nb_observe` mode `compare`).
//!
//! How well do scene objects, seen from one camera, match the subject of a reference picture (a photo, a render,
//! a drawing)? The answer is numbers an agent can act on instead of judging two pictures by eye: overlap (IoU),
//! edge distances in pixels and in scene units, centre offset, size ratio, and the places where the two outlines
//! are farthest apart, each traced back to the 3D surface point it shows and the move in the view plane that would
//! close it.
//!
//! The design follows angelo's outline comparison (call-me-sensei-app/angelo, GPL-3.0; its public design documents
//! `doc/angelo/agent_execution.rst`, "Over the view, or as outlines", and `doc/angelo/goal_mode.rst`): both outlines
//! normalised alike (thin gaps closed, specks dropped, holes filled unless the reference is a cut-out), distances
//! measured both ways, up to six farthest gaps with the surface point they show, and the reference's subject found
//! from its transparency or a plain background. Only the design was borrowed. This implementation is NeoBlender's
//! own (silhouettes are ray cast on NeoBlender's BVH, distances use an exact Euclidean distance transform) and no
//! angelo code was copied. See THIRD_PARTY_NOTICES.md.

use crate::bvh::{flatten_scene_tris, Bvh};
use crate::image::ImageBuffer;
use crate::studio::{build_view_camera, StudioView, ViewCamera};
use crate::textures::decode_image;
use neoblender_ir::{Aabb, EvaluatedFrame, Scene, Units, Vec3};
use rayon::prelude::*;
use serde_json::{json, Value};

/// How the reference is placed over the view before measuring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    /// As framed: the camera decides where the model lands. Right when the camera matches the picture's viewpoint.
    None,
    /// The reference's subject is moved and uniformly scaled onto the model's silhouette (centroid and area), so
    /// the numbers measure shape and proportion only. Right for orthographic drawings, whose framing is arbitrary.
    Fit,
}

impl Align {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "camera" | "as_framed" => Some(Self::None),
            "fit" | "shape" => Some(Self::Fit),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fit => "fit",
        }
    }
}

/// Options of [`compare_reference`].
#[derive(Debug, Clone)]
pub struct CompareOptions {
    /// `Camera` (the scene's active camera) or one of the orthographic studio views (`Front`, `Back`, `Left`,
    /// `Right`, `Top`) or `Iso`. `Quad` is refused.
    pub view: StudioView,
    /// Object ids or tags to draw; empty: every visible object except floors and backdrops.
    pub targets: Vec<String>,
    /// Longer side of the comparison picture in pixels (64–2048). The shorter side follows the reference's aspect.
    pub size: u32,
    /// `None`: [`Align::Fit`] for the orthographic views, [`Align::None`] for the camera and iso views.
    pub align: Option<Align>,
    /// Overlap (IoU) at which `passed` is true.
    pub pass_at: f64,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self {
            view: StudioView::Camera,
            targets: Vec::new(),
            size: 512,
            align: None,
            pass_at: 0.9,
        }
    }
}

/// A decoded reference picture, upright (a JPEG's EXIF orientation applied).
#[derive(Debug, Clone)]
pub struct ReferenceImage {
    pub width: u32,
    pub height: u32,
    /// 8-bit RGBA, rows top to bottom.
    pub rgba: Vec<u8>,
    /// The EXIF orientation that was applied (2–8), if any.
    pub exif_orientation: Option<u16>,
}

/// Decode a PNG or JPEG reference (sniffed from the bytes). Pictures more than 8 times wider than tall (or taller
/// than wide) are refused: their subject would be a few pixels high.
pub fn decode_reference(bytes: &[u8]) -> Result<ReferenceImage, String> {
    let img = decode_image(bytes)?;
    let (mut w, mut h, mut rgba) = (img.width, img.height, img.rgba);
    let mut applied = None;
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        if let Some(o) = jpeg_exif_orientation(bytes).filter(|&o| o != 1) {
            (w, h, rgba) = apply_orientation(w, h, &rgba, o);
            applied = Some(o);
        }
    }
    if w == 0 || h == 0 {
        return Err("the reference picture is empty".into());
    }
    let ratio = w.max(h) as f64 / w.min(h) as f64;
    if ratio > 8.0 {
        return Err(format!(
            "the reference is {w}x{h}, more than 8 times longer than it is wide; crop it around the subject"
        ));
    }
    Ok(ReferenceImage {
        width: w,
        height: h,
        rgba,
        exif_orientation: applied,
    })
}

/// Where the reference's subject came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectFrom {
    /// A cut-out: its alpha is the subject, and holes in it are compared.
    Transparency,
    /// The median colour of the picture's border is the background; everything clearly different is the subject.
    PlainBackground,
    /// As `PlainBackground`, but a second colour covers a fifth of the border or more, so the colour taken as
    /// background may be the subject's own (a shirt filling the frame's bottom). Measured, with a note.
    AmbiguousBackground,
}

impl SubjectFrom {
    fn name(self) -> &'static str {
        match self {
            Self::Transparency => "TRANSPARENCY",
            Self::PlainBackground => "PLAIN_BACKGROUND",
            Self::AmbiguousBackground => "AMBIGUOUS_BACKGROUND",
        }
    }
}

/// One place where the outlines are far apart.
#[derive(Debug, Clone)]
pub struct Gap {
    /// `OUT`: the reference reaches past the model here (grow it); `IN`: the model reaches past the reference
    /// (a part the reference doesn't have, or too wide here).
    pub kind: &'static str,
    /// Distance between the outlines in pixels and in scene units (at the surface point's depth).
    pub px: f64,
    pub dist: f64,
    /// The model's outline pixel (x right, y down) and the reference outline pixel nearest to it.
    pub model_px: [u32; 2],
    pub reference_px: [u32; 2],
    /// The object and the 3D surface point the model's outline pixel shows.
    pub object: Option<String>,
    pub surface: Option<[f64; 3]>,
    /// World-space move in the view plane, from `surface` to the reference's outline.
    pub moved: Option<[f64; 3]>,
}

/// Result of [`compare_reference`]. Distances in scene units unless named `_px`.
#[derive(Debug, Clone)]
pub struct CompareReport {
    pub view: &'static str,
    pub width: u32,
    pub height: u32,
    pub units: Units,
    /// Drawn objects with the share of the picture each covers (largest first).
    pub targets: Vec<(String, f64)>,
    /// True when no targets were named (every visible object except floors and backdrops).
    pub default_targets: bool,
    pub subject_from: SubjectFrom,
    pub reference_size: [u32; 2],
    pub exif_orientation: Option<u16>,
    pub align: Align,
    /// Fit only: scale applied to the reference and its centroid's shift onto the model's, in pixels.
    pub fit_scale: f64,
    pub fit_shift_px: [f64; 2],
    /// Measured after alignment (the same as framing when `align` is `None`).
    pub iou: f64,
    pub mean_px: f64,
    pub p95_px: f64,
    pub max_px: f64,
    /// Size of one pixel in scene units at the median depth of the model's outline.
    pub pixel_size: f64,
    pub gaps: Vec<Gap>,
    /// As framed, before any alignment: overlap, the model's centre from the reference subject's (x right,
    /// y down, pixels) and the square root of their areas' ratio (model / reference).
    pub framing_iou: f64,
    pub centre_offset_px: [f64; 2],
    pub size_ratio: f64,
    pub pass_at: f64,
    pub passed: bool,
    pub notes: Vec<String>,
}

fn units_label(u: Units) -> &'static str {
    match u {
        Units::Meters => "m",
        Units::Centimeters => "cm",
        Units::Millimeters => "mm",
        Units::Inches => "in",
        Units::Feet => "ft",
    }
}

fn view_name(v: StudioView) -> &'static str {
    match v {
        StudioView::Camera => "cam",
        StudioView::Front => "front",
        StudioView::Back => "back",
        StudioView::Left => "left",
        StudioView::Right => "right",
        StudioView::Top => "top",
        StudioView::Iso => "iso",
        StudioView::Quad => "quad",
    }
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Overlap shown to 3 decimals, rounded down, so a shown value never reads as passing when it does not.
fn iou3(v: f64) -> f64 {
    (v * 1000.0).floor() / 1000.0
}

/// `v` rounded to `digits` significant digits (0 stays 0, -0 becomes 0).
fn sig(v: f64, digits: i32) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return 0.0;
    }
    let s = 10f64.powi(digits - v.abs().log10().ceil() as i32);
    let r = (v * s).round() / s;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

fn r6(v: f64) -> f64 {
    sig(v, 6)
}

fn r4(v: f64) -> f64 {
    sig(v, 4)
}

/// A pixel offset for text, without "-0".
fn px_txt(v: f64) -> String {
    if v.abs() < 0.5 {
        "0".into()
    } else {
        format!("{v:+.0}")
    }
}

impl CompareReport {
    /// The `compare` object of the CLI's JSON report and of MCP.
    pub fn to_json(&self) -> Value {
        let gaps: Vec<Value> = self
            .gaps
            .iter()
            .map(|g| {
                json!({
                    "kind": g.kind,
                    "px": r3(g.px),
                    "dist": r6(g.dist),
                    "object": g.object,
                    "surface": g.surface.map(|p| p.map(r6)),
                    "move": g.moved.map(|p| p.map(r6)),
                    "model_px": g.model_px,
                    "reference_px": g.reference_px,
                })
            })
            .collect();
        json!({
            "view": self.view,
            "width": self.width,
            "height": self.height,
            "units": units_label(self.units),
            "targets": self.targets.iter().take(32).map(|(id, share)| json!({"id": id, "share": r3(*share)})).collect::<Vec<_>>(),
            "targets_total": self.targets.len(),
            "default_targets": self.default_targets,
            "reference": {
                "subject_from": self.subject_from.name(),
                "holes": if self.subject_from == SubjectFrom::Transparency { "COMPARED" } else { "FILLED" },
                "size": self.reference_size,
                "exif_orientation": self.exif_orientation,
            },
            "align": if self.align == Align::Fit {
                json!({"mode": self.align.name(), "scale": r3(self.fit_scale), "shift_px": self.fit_shift_px.map(r3)})
            } else {
                json!({"mode": self.align.name()})
            },
            "iou": iou3(self.iou),
            "mean_px": r3(self.mean_px),
            "p95_px": r3(self.p95_px),
            "max_px": r3(self.max_px),
            "mean": r6(self.mean_px * self.pixel_size),
            "p95": r6(self.p95_px * self.pixel_size),
            "max": r6(self.max_px * self.pixel_size),
            "pixel_size": r6(self.pixel_size),
            "gaps": gaps,
            "framing": {
                "iou": iou3(self.framing_iou),
                "centre_offset_px": self.centre_offset_px.map(r3),
                "size_ratio": r3(self.size_ratio),
            },
            "pass_at": self.pass_at,
            "passed": self.passed,
            "notes": self.notes,
        })
    }

    /// Compact text for the CLI and MCP.
    pub fn to_text(&self) -> String {
        let u = units_label(self.units);
        let mut s = format!(
            "COMPARE {} {}x{} · {} target{} · reference: {}\n",
            self.view,
            self.width,
            self.height,
            self.targets.len(),
            if self.targets.len() == 1 { "" } else { "s" },
            match self.subject_from {
                SubjectFrom::Transparency => "cut-out (alpha)",
                SubjectFrom::PlainBackground => "plain background",
                SubjectFrom::AmbiguousBackground => "ambiguous background",
            }
        );
        s.push_str(&format!(
            "  overlap (IoU) {:.3} · pass at {:.2}: {}\n",
            iou3(self.iou),
            self.pass_at,
            if self.passed { "PASS" } else { "NO" }
        ));
        s.push_str(&format!(
            "  edges: mean {:.1} px ({} {u}) · p95 {:.1} px · max {:.1} px · 1 px = {} {u}\n",
            self.mean_px,
            r4(self.mean_px * self.pixel_size),
            self.p95_px,
            self.max_px,
            r4(self.pixel_size)
        ));
        let framing = format!(
            "centre offset {},{} px · size ratio {:.3}",
            px_txt(self.centre_offset_px[0]),
            px_txt(self.centre_offset_px[1]),
            self.size_ratio
        );
        if self.align == Align::Fit {
            s.push_str(&format!(
                "  aligned (fit): reference scaled {:.3}, shifted {},{} px; as framed: IoU {:.3}, {framing}\n",
                self.fit_scale,
                px_txt(self.fit_shift_px[0]),
                px_txt(self.fit_shift_px[1]),
                iou3(self.framing_iou)
            ));
        } else {
            s.push_str(&format!("  framing: {framing}\n"));
        }
        for (i, g) in self.gaps.iter().enumerate() {
            let on = g.object.as_deref().map(|o| format!(" on {o}")).unwrap_or_default();
            let at = g
                .surface
                .map(|p| format!(" at ({}, {}, {})", r4(p[0]), r4(p[1]), r4(p[2])))
                .unwrap_or_default();
            let mv = g
                .moved
                .map(|m| format!(" → move ({}, {}, {})", r4(m[0]), r4(m[1]), r4(m[2])))
                .unwrap_or_default();
            s.push_str(&format!(
                "  GAP {} {} {:.0} px ({} {u}){on}{at}{mv}\n",
                i + 1,
                g.kind,
                g.px,
                r4(g.dist)
            ));
        }
        for n in &self.notes {
            s.push_str(&format!("  NOTE: {n}\n"));
        }
        s.pop();
        s
    }
}

/// Compare the silhouette of `opts.targets` at `opts.view` with the subject of `reference`. Returns the report
/// and a picture of the comparison: the reference dimmed, the reference's subject outlined in orange and the
/// model's in cyan, each pixel only one of them covers tinted its colour, gaps numbered.
pub fn compare_reference(
    scene: &Scene,
    frame: &EvaluatedFrame,
    reference: &ReferenceImage,
    opts: &CompareOptions,
) -> Result<(CompareReport, ImageBuffer), String> {
    if opts.view == StudioView::Quad {
        return Err("compare needs one view: cam, front, back, left, right, top or iso (not quad)".into());
    }
    if opts.view == StudioView::Camera && scene.cameras.is_empty() {
        return Err(
            "the scene has no camera: add cam(...) at the reference's viewpoint, or compare from front, right, top, \
             left, back or iso"
                .into(),
        );
    }
    if !(0.0..=1.0).contains(&opts.pass_at) {
        return Err(format!("pass_at must be between 0 and 1, got {}", opts.pass_at));
    }
    let (w, h) = canvas_size(reference.width, reference.height, opts.size);
    let (wu, hu) = (w as usize, h as usize);
    let mut notes = Vec::new();

    // Reference: downsample, find the subject, normalise.
    let ref_px = downsample(reference, w, h);
    let (mut ref_mask, subject_from) = subject_mask(&ref_px, wu, hu)?;
    if subject_from == SubjectFrom::AmbiguousBackground {
        notes.push(
            "reference_background_ambiguous: a second colour covers a fifth of the picture's border or more, so \
             the colour taken as background may be part of the subject; a cut-out PNG (transparent background) \
             is outlined exactly"
                .into(),
        );
    }
    let closed_px = (1.5 * w.max(h) as f64 / 1024.0).max(1.0);
    let min_part = ((wu * hu) as f64 * 0.001).ceil() as usize;
    let fill_holes = subject_from != SubjectFrom::Transparency;
    normalize(&mut ref_mask, wu, hu, closed_px, fill_holes, min_part);
    if !ref_mask.iter().any(|&m| m != 0) {
        return Err("no subject found in the reference: everything in it reads as background".into());
    }
    if touches_border(&ref_mask, wu, hu) {
        notes.push("reference_subject_cropped: the reference's subject reaches the picture's edge, so part of it may be cut off".into());
    }

    // Model: targets, camera, silhouette.
    let (target_ids, default_targets) = resolve_targets(scene, &opts.targets)?;
    let (all_tris, _, obj_ids) = flatten_scene_tris(scene, frame);
    let wanted: Vec<bool> = obj_ids.iter().map(|id| target_ids.contains(id)).collect();
    let tris: Vec<_> = all_tris.into_iter().filter(|t| wanted[t.obj_idx as usize]).collect();
    if tris.is_empty() {
        return Err(format!(
            "the targets have no geometry to draw: {}",
            target_ids.join(", ")
        ));
    }
    let mut aabb = Aabb::EMPTY;
    for t in &tris {
        let (lo, hi) = t.aabb();
        aabb = aabb.merge(&Aabb {
            min: Vec3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64),
            max: Vec3::new(hi[0] as f64, hi[1] as f64, hi[2] as f64),
        });
    }
    let aspect = w as f64 / h as f64;
    let (cam, _) = build_view_camera(scene, frame, opts.view, &aabb, aspect, None);
    let bvh = Bvh::build(tris);
    let sil = silhouette(&bvh, &cam, wu, hu);
    let mut model_mask = sil.mask.clone();
    normalize(&mut model_mask, wu, hu, closed_px, fill_holes, min_part);
    let model_area = model_mask.iter().filter(|&&m| m != 0).count();
    if model_area == 0 {
        return Err(format!(
            "nothing of the targets is in view from {} ({}); check the camera or the targets",
            view_name(opts.view),
            target_ids.join(", ")
        ));
    }

    // Shares of the picture per object (raw silhouette).
    let mut counts = vec![0usize; obj_ids.len()];
    for o in sil.obj.iter().flatten() {
        counts[*o as usize] += 1;
    }
    let mut targets: Vec<(String, f64)> = target_ids
        .iter()
        .map(|id| {
            let n = obj_ids.iter().position(|o| o == id).map(|i| counts[i]).unwrap_or(0);
            (id.clone(), n as f64 / (wu * hu) as f64)
        })
        .collect();
    targets.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let off: Vec<&str> = targets
        .iter()
        .filter(|(_, s)| *s == 0.0)
        .map(|(id, _)| id.as_str())
        .collect();
    if !off.is_empty() {
        notes.push(format!(
            "targets_not_in_view: {} (they draw nothing from this view)",
            off.join(", ")
        ));
    }
    if let Some((id, share)) = targets.iter().find(|(_, s)| *s > 0.6) {
        notes.push(format!(
            "target_fills_view: {id} covers {:.0}% of the picture; a floor, backdrop or wall inflates the overlap, so \
             name the targets to compare",
            share * 100.0
        ));
    }

    // Framing (as framed) stats.
    let ref_area = ref_mask.iter().filter(|&&m| m != 0).count();
    let (cr, ct) = (centroid(&ref_mask, wu, hu), centroid(&model_mask, wu, hu));
    let framing_iou = iou(&model_mask, &ref_mask);
    let centre_offset_px = [ct[0] - cr[0], ct[1] - cr[1]];
    let size_ratio = (model_area as f64 / ref_area as f64).sqrt();

    // Alignment.
    let align = opts.align.unwrap_or(match opts.view {
        StudioView::Camera | StudioView::Iso => Align::None,
        _ => Align::Fit,
    });
    let mut ref_rgb: Vec<[f32; 4]> = ref_px;
    let (mut fit_scale, mut fit_shift_px) = (1.0, [0.0, 0.0]);
    if align == Align::Fit {
        fit_scale = size_ratio;
        fit_shift_px = centre_offset_px;
        let (m, rgb, clipped) = warp_similarity(&ref_mask, &ref_rgb, wu, hu, cr, ct, fit_scale);
        ref_mask = m;
        ref_rgb = rgb;
        if clipped {
            notes.push(
                "reference_cropped_by_alignment: scaled onto the model, part of the reference's subject falls outside \
                 the picture"
                    .into(),
            );
        }
    }
    let iou_now = if align == Align::Fit {
        iou(&model_mask, &ref_mask)
    } else {
        framing_iou
    };

    // Edge distances, both ways.
    let model_edges = edges(&model_mask, wu, hu);
    let ref_edges = edges(&ref_mask, wu, hu);
    if ref_edges.is_empty() {
        return Err("the reference's subject has no outline in the picture after alignment".into());
    }
    let d_to_ref = edt_sq(&seeds(&ref_edges, wu * hu), wu, hu);
    let d_to_model = edt_sq(&seeds(&model_edges, wu * hu), wu, hu);
    let mut dists: Vec<f32> = Vec::with_capacity(model_edges.len() + ref_edges.len());
    dists.extend(model_edges.iter().map(|&i| d_to_ref[i].sqrt()));
    dists.extend(ref_edges.iter().map(|&i| d_to_model[i].sqrt()));
    let mean_px = dists.iter().map(|&d| d as f64).sum::<f64>() / dists.len() as f64;
    let mut sorted = dists.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p95_px = sorted[((sorted.len() - 1) as f64 * 0.95).round() as usize] as f64;
    let max_px = *sorted.last().unwrap_or(&0.0) as f64;

    // Pixel size at the median depth of the model's outline.
    let px_at = |depth: f64| -> f64 {
        if cam.is_ortho {
            2.0 * cam.half_h / h as f64
        } else {
            2.0 * depth.max(1e-9) * cam.half_h / h as f64
        }
    };
    let mut depths: Vec<f64> = model_edges
        .iter()
        .filter_map(|&i| sil.hit[i].map(|p| (p - cam.eye).dot(cam.forward)))
        .collect();
    depths.sort_by(|a, b| a.total_cmp(b));
    let median_depth = depths.get(depths.len() / 2).copied().unwrap_or(1.0);
    let pixel_size = px_at(median_depth);

    // Gaps: farthest places, spread along both outlines.
    let mut cands: Vec<(f32, u8, usize)> = Vec::new();
    cands.extend(
        ref_edges
            .iter()
            .map(|&i| (d_to_model[i].sqrt(), 0u8, i))
            .filter(|c| c.0 >= 2.0),
    );
    cands.extend(
        model_edges
            .iter()
            .map(|&i| (d_to_ref[i].sqrt(), 1u8, i))
            .filter(|c| c.0 >= 2.0),
    );
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let spread = (0.1 * w.max(h) as f64).max(8.0);
    let mut picked: Vec<(usize, usize)> = Vec::new(); // (model pixel, reference pixel)
    for &(_, src, i) in &cands {
        if picked.len() == 6 {
            break;
        }
        let (mi, ri) = if src == 0 {
            (nearest(&model_edges, i, wu), i)
        } else {
            (i, nearest(&ref_edges, i, wu))
        };
        let near = picked
            .iter()
            .any(|&(m, r)| pix_dist(m, mi, wu) < spread || pix_dist(r, ri, wu) < spread);
        if !near {
            picked.push((mi, ri));
        }
    }
    let gaps: Vec<Gap> = picked
        .iter()
        .map(|&(mi, ri)| {
            let (mx, my) = (mi % wu, mi / wu);
            let (rx, ry) = (ri % wu, ri / wu);
            let px = pix_dist(mi, ri, wu);
            // OUT: the reference reaches past the model (its outline lies outside the model's silhouette).
            let kind = if model_mask[ri] == 0 { "OUT" } else { "IN" };
            let hit = nearest_hit(&sil, mi, wu, hu, (3.0 * closed_px).ceil() as usize + 2);
            let (surface, moved, object, dist) = match hit {
                Some((p, o)) => {
                    let ps = px_at((p - cam.eye).dot(cam.forward));
                    let (dx, dy) = (rx as f64 - mx as f64, ry as f64 - my as f64);
                    let m = cam.right * (dx * ps) + cam.up * (-dy * ps);
                    (
                        Some(p.to_array()),
                        Some(m.to_array()),
                        Some(obj_ids[o as usize].clone()),
                        px * ps,
                    )
                }
                None => (None, None, None, px * pixel_size),
            };
            Gap {
                kind,
                px,
                dist,
                model_px: [mx as u32, my as u32],
                reference_px: [rx as u32, ry as u32],
                object,
                surface,
                moved,
            }
        })
        .collect();

    let passed = iou_now >= opts.pass_at;
    let report = CompareReport {
        view: view_name(opts.view),
        width: w,
        height: h,
        units: scene.units,
        targets,
        default_targets,
        subject_from,
        reference_size: [reference.width, reference.height],
        exif_orientation: reference.exif_orientation,
        align,
        fit_scale,
        fit_shift_px,
        iou: iou_now,
        mean_px,
        p95_px,
        max_px,
        pixel_size,
        gaps,
        framing_iou,
        centre_offset_px,
        size_ratio,
        pass_at: opts.pass_at,
        passed,
        notes,
    };
    let picture = draw_overlay(
        &report,
        &ref_rgb,
        &ref_mask,
        &model_mask,
        &ref_edges,
        &model_edges,
        wu,
        hu,
    );
    Ok((report, picture))
}

// ---------------------------------------------------------------------------------------------------------------
// Targets and silhouette

fn is_floor(id: &str, tags: &[String]) -> bool {
    tags.iter().any(|t| t == "floor" || t == "backdrop") || id.contains("floor") || id.contains("ground")
}

/// Visible mesh objects named (by id or tag) or, with nothing named, every visible one except floors and
/// backdrops (the same rule the studio views use to frame the hero geometry).
fn resolve_targets(scene: &Scene, requested: &[String]) -> Result<(Vec<String>, bool), String> {
    let drawable = |id: &String| {
        scene
            .objects
            .get(id)
            .is_some_and(|o| o.visible && scene.meshes.contains_key(&o.mesh_id))
    };
    if requested.is_empty() {
        let mut ids: Vec<String> = scene
            .objects
            .iter()
            .filter(|(id, o)| drawable(id) && !is_floor(id, &o.tags))
            .map(|(id, _)| id.clone())
            .collect();
        if ids.is_empty() {
            ids = scene.objects.keys().filter(|id| drawable(id)).cloned().collect();
        }
        if ids.is_empty() {
            return Err("the scene has no visible object to compare".into());
        }
        return Ok((ids, true));
    }
    let mut ids: Vec<String> = Vec::new();
    for name in requested {
        if let Some(obj) = scene.objects.get(name) {
            if !obj.visible {
                return Err(format!("target '{name}' is hidden"));
            }
            if !drawable(name) {
                return Err(format!("target '{name}' has no geometry"));
            }
            if !ids.contains(name) {
                ids.push(name.clone());
            }
            continue;
        }
        let tagged: Vec<String> = scene
            .objects
            .iter()
            .filter(|(id, o)| drawable(id) && o.tags.iter().any(|t| t == name))
            .map(|(id, _)| id.clone())
            .collect();
        if tagged.is_empty() {
            let hint = scene
                .objects
                .keys()
                .min_by_key(|id| levenshtein(id, name))
                .filter(|id| levenshtein(id, name) <= 3)
                .map(|id| format!(" (did you mean '{id}'?)"))
                .unwrap_or_default();
            return Err(format!("unknown target '{name}': no object or tag of that name{hint}"));
        }
        for id in tagged {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    Ok((ids, false))
}

fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = (prev + usize::from(ca != cb)).min(row[j] + 1).min(cur + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

struct Silhouette {
    /// 1 where any of a pixel's four samples hits a target (as an antialiased picture shows a pixel the subject
    /// only touches).
    mask: Vec<u8>,
    /// The first hit among the pixel's samples: world point and object index.
    hit: Vec<Option<Vec3>>,
    obj: Vec<Option<u32>>,
}

fn silhouette(bvh: &Bvh, cam: &ViewCamera, w: usize, h: usize) -> Silhouette {
    const SUB: [(f64, f64); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
    let rows: Vec<Vec<(u8, Option<Vec3>, Option<u32>)>> = (0..h)
        .into_par_iter()
        .map(|y| {
            (0..w)
                .map(|x| {
                    for (sx, sy) in SUB {
                        let ndc_x = 2.0 * (x as f64 + sx) / w as f64 - 1.0;
                        let ndc_y = 1.0 - 2.0 * (y as f64 + sy) / h as f64;
                        let (o, d) = cam.pixel_ray(ndc_x, ndc_y);
                        let of = [o.x as f32, o.y as f32, o.z as f32];
                        let df = [d.x as f32, d.y as f32, d.z as f32];
                        if let Some(hit) = bvh.intersect(of, df, 1e-5, f32::MAX) {
                            let p = o + d * hit.t as f64;
                            return (1, Some(p), Some(bvh.tris[hit.tri_idx as usize].obj_idx));
                        }
                    }
                    (0, None, None)
                })
                .collect()
        })
        .collect();
    let mut s = Silhouette {
        mask: Vec::with_capacity(w * h),
        hit: Vec::with_capacity(w * h),
        obj: Vec::with_capacity(w * h),
    };
    for row in rows {
        for (m, p, o) in row {
            s.mask.push(m);
            s.hit.push(p);
            s.obj.push(o);
        }
    }
    s
}

/// The hit nearest to pixel `i` within `radius` pixels (outline pixels added by closing a gap have none).
fn nearest_hit(s: &Silhouette, i: usize, w: usize, h: usize, radius: usize) -> Option<(Vec3, u32)> {
    let (x0, y0) = ((i % w) as i64, (i / w) as i64);
    let mut best: Option<(i64, Vec3, u32)> = None;
    let r = radius as i64;
    for y in (y0 - r).max(0)..=(y0 + r).min(h as i64 - 1) {
        for x in (x0 - r).max(0)..=(x0 + r).min(w as i64 - 1) {
            let j = y as usize * w + x as usize;
            if let (Some(p), Some(o)) = (s.hit[j], s.obj[j]) {
                let d = (x - x0).pow(2) + (y - y0).pow(2);
                if best.as_ref().is_none_or(|b| d < b.0) {
                    best = Some((d, p, o));
                }
            }
        }
    }
    best.map(|(_, p, o)| (p, o))
}

// ---------------------------------------------------------------------------------------------------------------
// Reference picture

fn canvas_size(rw: u32, rh: u32, size: u32) -> (u32, u32) {
    let long = size.clamp(64, 2048);
    let short = |a: u32, b: u32| ((long as f64 * a as f64 / b as f64).round() as u32).max(16);
    if rw >= rh {
        (long, short(rh, rw))
    } else {
        (short(rw, rh), long)
    }
}

/// Area-average the reference onto the canvas. Colour is averaged by alpha weight; alpha is averaged.
fn downsample(r: &ReferenceImage, w: u32, h: u32) -> Vec<[f32; 4]> {
    let (rw, rh) = (r.width as usize, r.height as usize);
    let span = |i: u32, n: u32, src: usize| -> (usize, usize) {
        let a = (i as f64 * src as f64 / n as f64).floor() as usize;
        let b = ((i + 1) as f64 * src as f64 / n as f64).ceil() as usize;
        (a.min(src - 1), b.clamp(a + 1, src))
    };
    (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let (y0, y1) = span(y, h, rh);
            (0..w).map(move |x| {
                let (x0, x1) = span(x, w, rw);
                let (mut c, mut cw, mut a, mut plain) = ([0.0f64; 3], 0.0f64, 0.0f64, [0.0f64; 3]);
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let p = &r.rgba[(sy * rw + sx) * 4..][..4];
                        let al = p[3] as f64 / 255.0;
                        for k in 0..3 {
                            c[k] += p[k] as f64 * al;
                            plain[k] += p[k] as f64;
                        }
                        cw += al;
                        a += p[3] as f64;
                    }
                }
                let n = ((y1 - y0) * (x1 - x0)) as f64;
                let col = if cw > 1e-9 {
                    [c[0] / cw, c[1] / cw, c[2] / cw]
                } else {
                    [plain[0] / n, plain[1] / n, plain[2] / n]
                };
                [col[0] as f32, col[1] as f32, col[2] as f32, (a / n) as f32]
            })
        })
        .collect()
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// The reference's subject: its alpha for a cut-out, else every pixel clearly unlike the border's median colour.
fn subject_mask(px: &[[f32; 4]], w: usize, h: usize) -> Result<(Vec<u8>, SubjectFrom), String> {
    let n = w * h;
    let clear = px.iter().filter(|p| p[3] < 128.0).count();
    if clear == n {
        return Err("the reference is fully transparent".into());
    }
    if clear as f64 >= 0.005 * n as f64 {
        return Ok((
            px.iter().map(|p| u8::from(p[3] >= 128.0)).collect(),
            SubjectFrom::Transparency,
        ));
    }
    let bw = (w.min(h) / 64).max(1);
    let mut border: Vec<[f32; 3]> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if x < bw || y < bw || x >= w - bw || y >= h - bw {
                let p = px[y * w + x];
                border.push([p[0], p[1], p[2]]);
            }
        }
    }
    // Colour clusters along the border: 8 levels per channel, each bin counted with its neighbours so a gentle
    // gradient (a studio backdrop) stays one cluster.
    let bin = |c: [f32; 3]| c.map(|v| (v.clamp(0.0, 255.0) as usize) >> 5);
    let mut hist = [0usize; 512];
    for &c in &border {
        let b = bin(c);
        hist[b[0] * 64 + b[1] * 8 + b[2]] += 1;
    }
    let near = |a: [usize; 3], b: [usize; 3]| (0..3).all(|k| a[k].abs_diff(b[k]) <= 1);
    let share = |b: [usize; 3], skip: Option<[usize; 3]>| -> usize {
        let mut n = 0;
        for (i, &c) in hist.iter().enumerate() {
            let o = [i / 64, (i / 8) % 8, i % 8];
            if c > 0 && near(o, b) && skip.is_none_or(|s| !near(o, s)) {
                n += c;
            }
        }
        n
    };
    let bins = || (0..512).filter(|&i| hist[i] > 0).map(|i| [i / 64, (i / 8) % 8, i % 8]);
    let top = bins()
        .max_by_key(|&b| (share(b, None), std::cmp::Reverse(b)))
        .unwrap_or([0, 0, 0]);
    let top_share = share(top, None) as f64 / border.len() as f64;
    if top_share < 0.5 {
        return Err(
            "the reference's background is busy (no one colour fills half its border), so its subject can't be \
             outlined; give a cut-out PNG with a transparent background, or a picture of the subject on a plain \
             background"
                .into(),
        );
    }
    let second = bins()
        .filter(|&b| !near(b, top))
        .map(|b| share(b, Some(top)))
        .max()
        .unwrap_or(0) as f64
        / border.len() as f64;
    let in_top: Vec<[f32; 3]> = border.iter().copied().filter(|&c| near(bin(c), top)).collect();
    let mut bg = [0.0f32; 3];
    for (k, b) in bg.iter_mut().enumerate() {
        let mut ch: Vec<f32> = in_top.iter().map(|c| c[k]).collect();
        *b = median(&mut ch);
    }
    let diff = |c: [f32; 3]| (0..3).map(|k| (c[k] - bg[k]).abs()).fold(0.0f32, f32::max);
    let mut bd: Vec<f32> = in_top.iter().map(|&c| diff(c)).collect();
    let thr = (3.0 * median(&mut bd)).max(18.0);
    let from = if second >= 0.2 {
        SubjectFrom::AmbiguousBackground
    } else {
        SubjectFrom::PlainBackground
    };
    Ok((
        px.iter().map(|p| u8::from(diff([p[0], p[1], p[2]]) > thr)).collect(),
        from,
    ))
}

fn touches_border(m: &[u8], w: usize, h: usize) -> bool {
    let row = |y: usize| (0..w).filter(|&x| m[y * w + x] != 0).count();
    let col = |x: usize| (0..h).filter(|&y| m[y * w + x] != 0).count();
    row(0) >= 3 || row(h - 1) >= 3 || col(0) >= 3 || col(w - 1) >= 3
}

fn jpeg_exif_orientation(b: &[u8]) -> Option<u16> {
    let mut i = 2;
    while i + 4 <= b.len() {
        if b[i] != 0xFF {
            return None;
        }
        let marker = b[i + 1];
        if marker == 0xFF {
            i += 1;
            continue;
        }
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        if (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            i += 2;
            continue;
        }
        let len = u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
        if len < 2 || i + 2 + len > b.len() {
            return None;
        }
        let seg = &b[i + 4..i + 2 + len];
        if marker == 0xE1 && seg.starts_with(b"Exif\0\0") {
            return tiff_orientation(&seg[6..]);
        }
        i += 2 + len;
    }
    None
}

fn tiff_orientation(t: &[u8]) -> Option<u16> {
    let le = match t.get(0..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let r16 = |o: usize| -> Option<u16> {
        let s = t.get(o..o + 2)?;
        Some(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let r32 = |o: usize| -> Option<u32> {
        let s: [u8; 4] = t.get(o..o + 4)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        })
    };
    if r16(2)? != 42 {
        return None;
    }
    let ifd = r32(4)? as usize;
    let count = r16(ifd)? as usize;
    for k in 0..count.min(512) {
        let e = ifd + 2 + 12 * k;
        if r16(e)? == 0x0112 {
            let v = r16(e + 8)?;
            return (1..=8).contains(&v).then_some(v);
        }
    }
    None
}

/// Turn stored pixels upright for EXIF orientation `o` (2–8).
fn apply_orientation(w: u32, h: u32, rgba: &[u8], o: u16) -> (u32, u32, Vec<u8>) {
    let (w, h) = (w as usize, h as usize);
    let swap = o >= 5;
    let (dw, dh) = if swap { (h, w) } else { (w, h) };
    let mut out = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        for x in 0..dw {
            let (sx, sy) = match o {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                8 => (w - 1 - y, x),
                _ => (x, y),
            };
            out[(y * dw + x) * 4..][..4].copy_from_slice(&rgba[(sy * w + sx) * 4..][..4]);
        }
    }
    (dw as u32, dh as u32, out)
}

// ---------------------------------------------------------------------------------------------------------------
// Masks

/// Squared Euclidean distance from every pixel to the nearest seed (exact, Felzenszwalb–Huttenlocher).
fn edt_sq(seed: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e20;
    fn pass(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
        let n = f.len();
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -INF;
        z[1] = INF;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
                if s <= z[k] && k > 0 {
                    k -= 1;
                    continue;
                }
                if s <= z[k] {
                    // k == 0: replace the first parabola.
                    v[0] = q;
                    z[0] = -INF;
                    z[1] = INF;
                    break;
                }
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = INF;
                break;
            }
        }
        k = 0;
        for (q, o) in out.iter_mut().enumerate() {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let p = v[k];
            let d = q as f32 - p as f32;
            *o = d * d + f[p];
        }
    }
    let init: Vec<f32> = seed.iter().map(|&s| if s { 0.0 } else { INF }).collect();
    // Columns.
    let cols: Vec<Vec<f32>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let f: Vec<f32> = (0..h).map(|y| init[y * w + x]).collect();
            let mut out = vec![0.0f32; h];
            let (mut v, mut z) = (vec![0usize; h], vec![0.0f32; h + 1]);
            pass(&f, &mut out, &mut v, &mut z);
            out
        })
        .collect();
    // Rows.
    let rows: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let f: Vec<f32> = (0..w).map(|x| cols[x][y]).collect();
            let mut out = vec![0.0f32; w];
            let (mut v, mut z) = (vec![0usize; w], vec![0.0f32; w + 1]);
            pass(&f, &mut out, &mut v, &mut z);
            out
        })
        .collect();
    rows.concat()
}

fn seeds(idx: &[usize], n: usize) -> Vec<bool> {
    let mut s = vec![false; n];
    for &i in idx {
        s[i] = true;
    }
    s
}

/// Close gaps narrower than `2 * r`, remove lines thinner than `2 * r`, drop parts smaller than `min_part` pixels,
/// and fill holes if asked.
fn normalize(m: &mut [u8], w: usize, h: usize, r: f64, fill_holes: bool, min_part: usize) {
    // Closing on a padded canvas, so a subject cut by the picture's edge is not eaten from that edge.
    let pad = r.ceil() as usize + 1;
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    let mut seed = vec![false; pw * ph];
    for y in 0..h {
        for x in 0..w {
            seed[(y + pad) * pw + x + pad] = m[y * w + x] != 0;
        }
    }
    let r2 = (r * r) as f32 + 1e-3;
    let grow = |s: &[bool]| -> Vec<bool> { edt_sq(s, pw, ph).iter().map(|&d| d <= r2).collect() };
    let not = |s: &[bool]| -> Vec<bool> { s.iter().map(|&v| !v).collect() };
    // Closing (grow, then shrink): slits and gaps narrower than 2r join, so strands read as one mass.
    let closed = not(&grow(&not(&grow(&seed))));
    // Opening (shrink, then grow): lines thinner than 2r go, such as a drawing's ground or dimension line, or a
    // wire too thin to measure at this size.
    let opened = grow(&not(&grow(&not(&closed))));
    for y in 0..h {
        for x in 0..w {
            m[y * w + x] = u8::from(opened[(y + pad) * pw + x + pad]);
        }
    }
    // Specks.
    for comp in components(m, w, h, 1, true) {
        if comp.len() < min_part {
            for i in comp {
                m[i] = 0;
            }
        }
    }
    // Holes: background regions that don't reach the picture's edge.
    if fill_holes {
        for comp in components(m, w, h, 0, false) {
            let edge = comp.iter().any(|&i| {
                let (x, y) = (i % w, i / w);
                x == 0 || y == 0 || x == w - 1 || y == h - 1
            });
            if !edge {
                for i in comp {
                    m[i] = 1;
                }
            }
        }
    }
}

/// Connected regions of pixels equal to `value` (8-connected or 4-connected).
fn components(m: &[u8], w: usize, h: usize, value: u8, eight: bool) -> Vec<Vec<usize>> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if seen[start] || m[start] != value {
            continue;
        }
        let mut comp = Vec::new();
        seen[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            comp.push(i);
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if (dx == 0 && dy == 0) || (!eight && dx != 0 && dy != 0) {
                        continue;
                    }
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !seen[j] && m[j] == value {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(comp);
    }
    out
}

/// Mask pixels with a 4-neighbour outside the mask (the picture's edge counts as outside).
fn edges(m: &[u8], w: usize, h: usize) -> Vec<usize> {
    let mut e = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if m[i] == 0 {
                continue;
            }
            let out = x == 0
                || y == 0
                || x == w - 1
                || y == h - 1
                || m[i - 1] == 0
                || m[i + 1] == 0
                || m[i - w] == 0
                || m[i + w] == 0;
            if out {
                e.push(i);
            }
        }
    }
    e
}

fn centroid(m: &[u8], w: usize, h: usize) -> [f64; 2] {
    let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
    for y in 0..h {
        for x in 0..w {
            if m[y * w + x] != 0 {
                sx += x as f64 + 0.5;
                sy += y as f64 + 0.5;
                n += 1.0;
            }
        }
    }
    if n == 0.0 {
        [w as f64 / 2.0, h as f64 / 2.0]
    } else {
        [sx / n, sy / n]
    }
}

fn iou(a: &[u8], b: &[u8]) -> f64 {
    let (mut inter, mut uni) = (0usize, 0usize);
    for (&x, &y) in a.iter().zip(b) {
        inter += usize::from(x != 0 && y != 0);
        uni += usize::from(x != 0 || y != 0);
    }
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

fn pix_dist(a: usize, b: usize, w: usize) -> f64 {
    let (ax, ay, bx, by) = ((a % w) as f64, (a / w) as f64, (b % w) as f64, (b / w) as f64);
    ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
}

/// The pixel of `set` nearest to `i` (first in picture order among equals).
fn nearest(set: &[usize], i: usize, w: usize) -> usize {
    let mut best = (f64::MAX, i);
    for &j in set {
        let d = pix_dist(i, j, w);
        if d < best.0 {
            best = (d, j);
        }
    }
    best.1
}

/// Move the reference's subject so its centroid lands on `to` and scale it by `s` about it (nearest sample).
/// Returns the warped mask and colours, and whether part of the subject fell outside the picture.
fn warp_similarity(
    mask: &[u8],
    rgb: &[[f32; 4]],
    w: usize,
    h: usize,
    from: [f64; 2],
    to: [f64; 2],
    s: f64,
) -> (Vec<u8>, Vec<[f32; 4]>, bool) {
    let mut m = vec![0u8; w * h];
    // Outside the moved picture: the average colour of its border, so the comparison reads as one picture.
    let mut fill = [0.0f32; 4];
    let mut n = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                for k in 0..4 {
                    fill[k] += rgb[y * w + x][k];
                }
                n += 1.0;
            }
        }
    }
    let mut c = vec![fill.map(|v| v / n); w * h];
    for y in 0..h {
        for x in 0..w {
            let sx = from[0] + (x as f64 + 0.5 - to[0]) / s - 0.5;
            let sy = from[1] + (y as f64 + 0.5 - to[1]) / s - 0.5;
            let (ix, iy) = (sx.round(), sy.round());
            if ix >= 0.0 && iy >= 0.0 && (ix as usize) < w && (iy as usize) < h {
                let j = iy as usize * w + ix as usize;
                m[y * w + x] = mask[j];
                c[y * w + x] = rgb[j];
            }
        }
    }
    // Does any subject pixel map outside the picture?
    let mut clipped = false;
    'outer: for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] == 0 {
                continue;
            }
            let tx = to[0] + (x as f64 + 0.5 - from[0]) * s;
            let ty = to[1] + (y as f64 + 0.5 - from[1]) * s;
            if tx < 0.0 || ty < 0.0 || tx > w as f64 || ty > h as f64 {
                clipped = true;
                break 'outer;
            }
        }
    }
    (m, c, clipped)
}

// ---------------------------------------------------------------------------------------------------------------
// Picture

#[allow(clippy::too_many_arguments)]
fn draw_overlay(
    rep: &CompareReport,
    rgb: &[[f32; 4]],
    ref_mask: &[u8],
    model_mask: &[u8],
    ref_edges: &[usize],
    model_edges: &[usize],
    w: usize,
    h: usize,
) -> ImageBuffer {
    const ORANGE: [f32; 3] = [255.0, 140.0, 20.0];
    const CYAN: [f32; 3] = [20.0, 200.0, 255.0];
    let mut img = ImageBuffer::new(w as u32, h as u32, [0, 0, 0, 255]);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let p = rgb[i];
            // Transparent reference pixels over a grey checkerboard, then dimmed towards grey.
            let check = if ((x / 8) + (y / 8)) % 2 == 0 { 150.0 } else { 110.0 };
            let a = p[3] / 255.0;
            let mut c = [0.0f32; 3];
            for k in 0..3 {
                let v = p[k] * a + check * (1.0 - a);
                c[k] = 0.45 * v + 0.55 * 70.0;
            }
            let tint = match (ref_mask[i] != 0, model_mask[i] != 0) {
                (true, false) => Some(ORANGE),
                (false, true) => Some(CYAN),
                (true, true) => Some([235.0, 235.0, 235.0]),
                _ => None,
            };
            if let Some(t) = tint {
                let k = if t[0] == 235.0 { 0.18 } else { 0.5 };
                for j in 0..3 {
                    c[j] = c[j] * (1.0 - k) + t[j] * k;
                }
            }
            img.set_pixel(x as u32, y as u32, [c[0] as u8, c[1] as u8, c[2] as u8, 255]);
        }
    }
    let px = |c: [f32; 3]| [c[0] as u8, c[1] as u8, c[2] as u8, 255];
    for &i in ref_edges {
        img.set_pixel((i % w) as u32, (i / w) as u32, px(ORANGE));
    }
    for &i in model_edges {
        img.set_pixel((i % w) as u32, (i / w) as u32, px(CYAN));
    }
    let scale = if w.max(h) >= 900 { 2 } else { 1 };
    for (n, g) in rep.gaps.iter().enumerate() {
        let (mx, my) = (g.model_px[0] as f32 + 0.5, g.model_px[1] as f32 + 0.5);
        let (rx, ry) = (g.reference_px[0] as f32 + 0.5, g.reference_px[1] as f32 + 0.5);
        img.draw_thick_line(mx, my, rx, ry, 1.0, [255, 255, 255, 255]);
        img.draw_circle(mx, my, 3.0 * scale as f32, [255, 255, 255, 255]);
        let label = format!("{}", n + 1);
        let lx = (mx as i32 + 5).min(w as i32 - 8 * scale as i32);
        let ly = (my as i32 - 10 * scale as i32).max(2);
        img.draw_text_5x7(lx, ly, &label, [255, 255, 255, 255], scale as u32);
    }
    let caption = format!(
        "IOU {:.3}  MEAN {:.1}PX  P95 {:.1}PX  {}",
        iou3(rep.iou),
        rep.mean_px,
        rep.p95_px,
        if rep.align == Align::Fit {
            "ALIGN FIT"
        } else {
            "AS FRAMED"
        }
    );
    img.draw_rect(0, 0, w as u32, 11 * scale as u32, [0, 0, 0, 255], true);
    img.draw_text_5x7(3, 2, &caption, [255, 255, 255, 255], scale as u32);
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_dsl::SceneSession;
    use neoblender_kernel::evaluate_frame;

    fn brute_edt(seed: &[bool], w: usize, h: usize) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                seed.iter()
                    .enumerate()
                    .filter(|(_, &s)| s)
                    .map(|(j, _)| {
                        let (sx, sy) = ((j % w) as f32, (j / w) as f32);
                        (x - sx).powi(2) + (y - sy).powi(2)
                    })
                    .fold(1e20f32, f32::min)
            })
            .collect()
    }

    #[test]
    fn distance_transform_is_exact() {
        let (w, h) = (23, 17);
        let mut state = 12345u32;
        let seed: Vec<bool> = (0..w * h)
            .map(|_| {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                (state >> 16) % 29 == 0
            })
            .collect();
        assert!(seed.iter().any(|&s| s));
        assert_eq!(edt_sq(&seed, w, h), brute_edt(&seed, w, h));
        let one: Vec<bool> = (0..w * h).map(|i| i == 0).collect();
        assert_eq!(edt_sq(&one, w, h), brute_edt(&one, w, h));
    }

    #[test]
    fn normalising_closes_thin_gaps_drops_specks_and_fills_holes() {
        let (w, h) = (40, 30);
        let mut m = vec![0u8; w * h];
        // Two blocks a 1-pixel slit apart, a ring with a hole, and a speck.
        for y in 5..15 {
            for x in 5..12 {
                m[y * w + x] = 1;
            }
            for x in 13..20 {
                m[y * w + x] = 1;
            }
        }
        for y in 18..28 {
            for x in 24..34 {
                let ring = !(21..25).contains(&y) || !(27..31).contains(&x);
                m[y * w + x] = u8::from(ring);
            }
        }
        m[2 * w + 37] = 1;
        let mut filled = m.clone();
        normalize(&mut filled, w, h, 1.0, true, 3);
        assert_eq!(filled[10 * w + 12], 1, "slit closed");
        assert_eq!(filled[22 * w + 28], 1, "hole filled");
        assert_eq!(filled[2 * w + 37], 0, "speck dropped");
        let mut kept = m.clone();
        normalize(&mut kept, w, h, 1.0, false, 3);
        assert_eq!(kept[22 * w + 28], 0, "hole kept for a cut-out");
        // Closing must not grow a convex block.
        assert_eq!(filled[4 * w + 8], 0);
        assert_eq!(filled[15 * w + 8], 0);
    }

    fn picture(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> ReferenceImage {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&f(x, y));
            }
        }
        ReferenceImage {
            width: w,
            height: h,
            rgba,
            exif_orientation: None,
        }
    }

    #[test]
    fn subject_from_alpha_plain_or_busy_background() {
        let square = |x: u32, y: u32| (30..70).contains(&x) && (20..60).contains(&y);
        let cut = picture(
            100,
            80,
            |x, y| if square(x, y) { [200, 50, 50, 255] } else { [0, 0, 0, 0] },
        );
        let (m, from) = subject_mask(&downsample(&cut, 100, 80), 100, 80).unwrap();
        assert_eq!(from, SubjectFrom::Transparency);
        assert_eq!(m.iter().filter(|&&v| v != 0).count(), 40 * 40);
        let plain = picture(100, 80, |x, y| {
            if square(x, y) {
                [60, 70, 80, 255]
            } else {
                [240, 238, 236, 255]
            }
        });
        let (m, from) = subject_mask(&downsample(&plain, 100, 80), 100, 80).unwrap();
        assert_eq!(from, SubjectFrom::PlainBackground);
        assert_eq!(m.iter().filter(|&&v| v != 0).count(), 40 * 40);
        let busy = picture(100, 80, |x, y| {
            let v = ((x * 37 + y * 91) % 255) as u8;
            [v, 255 - v, (v / 2).wrapping_mul(3), 255]
        });
        let e = subject_mask(&downsample(&busy, 100, 80), 100, 80).unwrap_err();
        assert!(e.contains("busy"), "{e}");
    }

    #[test]
    fn exif_orientation_is_read_and_applied() {
        // APP1 Exif, big endian, one IFD entry: Orientation (0x0112) = 6.
        let mut tiff = b"MM\0\x2a\0\0\0\x08".to_vec();
        tiff.extend_from_slice(&[0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0]);
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xE1];
        jpg.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        jpg.extend_from_slice(&app1);
        jpg.extend_from_slice(&[0xFF, 0xDA, 0, 2]);
        assert_eq!(jpeg_exif_orientation(&jpg), Some(6));
        // A 3x2 picture whose top-left pixel is red: rotated 90° clockwise it is 2x3 with red at top-right.
        let p = picture(3, 2, |x, y| {
            if x == 0 && y == 0 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 0, 255]
            }
        });
        let (w, h, out) = apply_orientation(p.width, p.height, &p.rgba, 6);
        assert_eq!((w, h), (2, 3));
        assert_eq!(&out[4..8], &[255, 0, 0, 255], "row 0, column 1");
        let (w, h, out) = apply_orientation(p.width, p.height, &p.rgba, 8);
        assert_eq!((w, h), (2, 3));
        assert_eq!(&out[(2 * 2) * 4..][..4], &[255, 0, 0, 255]);
    }

    fn scene(src: &str) -> (Scene, EvaluatedFrame) {
        let mut s = SceneSession::new();
        s.eval_script(src, true).unwrap();
        let ev = evaluate_frame(&s.scene, 0.0);
        (s.scene, ev)
    }

    /// The silhouette of a scene as a cut-out reference picture.
    fn cutout_of(src: &str, view: StudioView, w: u32, h: u32) -> ReferenceImage {
        let (sc, ev) = scene(src);
        let (ids, _) = resolve_targets(&sc, &[]).unwrap();
        let (tris, _, obj) = flatten_scene_tris(&sc, &ev);
        let tris: Vec<_> = tris
            .into_iter()
            .filter(|t| ids.contains(&obj[t.obj_idx as usize]))
            .collect();
        let mut aabb = Aabb::EMPTY;
        for t in &tris {
            let (lo, hi) = t.aabb();
            aabb = aabb.merge(&Aabb {
                min: Vec3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64),
                max: Vec3::new(hi[0] as f64, hi[1] as f64, hi[2] as f64),
            });
        }
        let (cam, _) = build_view_camera(&sc, &ev, view, &aabb, w as f64 / h as f64, None);
        let sil = silhouette(&Bvh::build(tris), &cam, w as usize, h as usize);
        picture(w, h, |x, y| {
            if sil.mask[(y * w + x) as usize] != 0 {
                [90, 90, 90, 255]
            } else {
                [0, 0, 0, 0]
            }
        })
    }

    const CAM_SCENE: &str =
        "box(1, 1, 2) | ground()\nfloor = plane(20, 20)\ncam(\"c\", pos=(0, -8, 1), target=(0, 0, 1), lens=50)";

    #[test]
    fn a_scene_matches_its_own_silhouette() {
        let reference = cutout_of(CAM_SCENE, StudioView::Camera, 400, 300);
        let (sc, ev) = scene(CAM_SCENE);
        let (rep, pic) = compare_reference(
            &sc,
            &ev,
            &reference,
            &CompareOptions {
                size: 400,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((rep.width, rep.height), (400, 300));
        assert_eq!((pic.width, pic.height), (400, 300));
        assert!(rep.iou > 0.995, "{}", rep.to_text());
        assert!(rep.mean_px < 0.2 && rep.max_px <= 1.0, "{}", rep.to_text());
        assert!(rep.gaps.is_empty());
        assert!(rep.passed);
        assert_eq!(rep.subject_from, SubjectFrom::Transparency);
        assert!(rep.default_targets);
        assert_eq!(
            rep.targets.len(),
            1,
            "the floor is left out by default: {:?}",
            rep.targets
        );
        // 1 px at 8 m with a 50 mm lens on 36 mm film over 400 px: 8 * 36 / 50 / 400 m.
        assert!(
            (rep.pixel_size - 8.0 * 36.0 / 50.0 / 400.0).abs() < 0.002,
            "{}",
            rep.pixel_size
        );
    }

    #[test]
    fn a_taller_reference_gives_out_gaps_with_an_upward_move() {
        // Reference: the box 2.6 tall instead of 2; same camera.
        let taller = CAM_SCENE.replace("box(1, 1, 2)", "box(1, 1, 2.6)");
        let reference = cutout_of(&taller, StudioView::Camera, 400, 300);
        let (sc, ev) = scene(CAM_SCENE);
        let (rep, _) = compare_reference(
            &sc,
            &ev,
            &reference,
            &CompareOptions {
                size: 400,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rep.iou < 0.85 && rep.iou > 0.6, "{}", rep.to_text());
        assert!(!rep.passed);
        let g = &rep.gaps[0];
        assert_eq!(g.kind, "OUT", "{}", rep.to_text());
        let mv = g.moved.unwrap();
        let surf = g.surface.unwrap();
        // The top face at z = 2 must move up by about 0.6 (perspective: a little less at the far edge).
        assert!((surf[2] - 2.0).abs() < 0.05, "{}", rep.to_text());
        assert!(mv[2] > 0.45 && mv[2] < 0.7 && mv[0].abs() < 0.05, "{}", rep.to_text());
        assert!(rep.size_ratio < 1.0);
        // Model reaching past a shorter reference: IN.
        let shorter = CAM_SCENE.replace("box(1, 1, 2)", "box(1, 1, 1.4)");
        let reference = cutout_of(&shorter, StudioView::Camera, 400, 300);
        let (rep, _) = compare_reference(
            &sc,
            &ev,
            &reference,
            &CompareOptions {
                size: 400,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.gaps[0].kind, "IN", "{}", rep.to_text());
        assert!(rep.gaps[0].moved.unwrap()[2] < -0.45);
    }

    #[test]
    fn fit_alignment_ignores_framing_but_not_proportion() {
        // Front view, reference drawn as a plain-background picture with a different margin and position.
        let (sc, ev) = scene("b = box(1, 1, 2) | ground()");
        let same_shape = picture(300, 300, |x, y| {
            if (40..90).contains(&x) && (100..200).contains(&y) {
                [20, 20, 20, 255]
            } else {
                [250, 250, 250, 255]
            }
        });
        let opts = CompareOptions {
            view: StudioView::Front,
            size: 300,
            ..Default::default()
        };
        let (rep, _) = compare_reference(&sc, &ev, &same_shape, &opts).unwrap();
        assert_eq!(rep.align, Align::Fit);
        assert!(rep.iou > 0.97, "{}", rep.to_text());
        assert!(rep.framing_iou < 0.5, "{}", rep.to_text());
        // Twice as wide in the drawing: proportions differ, fit can't hide it.
        let wide = picture(300, 300, |x, y| {
            if (40..140).contains(&x) && (100..200).contains(&y) {
                [20, 20, 20, 255]
            } else {
                [250, 250, 250, 255]
            }
        });
        let (rep, _) = compare_reference(&sc, &ev, &wide, &opts).unwrap();
        assert!(rep.iou < 0.8, "{}", rep.to_text());
        // Scaled to the model's area, the square is shorter than the 1 x 2 box: the box reaches past it at the
        // top and bottom (the largest gaps), and the square past the box at the sides.
        assert_eq!(rep.gaps[0].kind, "IN", "{}", rep.to_text());
        let top = rep.gaps[0].moved.unwrap();
        assert!(top[2].abs() > 0.2 && top[0].abs() < 0.05, "{}", rep.to_text());
    }

    #[test]
    fn errors_name_the_problem() {
        let (sc, ev) = scene("b = box(1, 1, 1)");
        let r = picture(64, 64, |x, y| {
            if (20..40).contains(&x) && (20..40).contains(&y) {
                [0, 0, 0, 255]
            } else {
                [255, 255, 255, 255]
            }
        });
        let e = compare_reference(&sc, &ev, &r, &CompareOptions::default()).unwrap_err();
        assert!(e.contains("no camera"), "{e}");
        let opts = CompareOptions {
            view: StudioView::Front,
            targets: vec!["bb".into()],
            ..Default::default()
        };
        let e = compare_reference(&sc, &ev, &r, &opts).unwrap_err();
        assert!(e.contains("did you mean 'b'"), "{e}");
        assert!(decode_reference(b"GIF89a").is_err());
        // Half black, half white: two colours share the border, so the subject is ambiguous, not busy.
        let halves = picture(
            64,
            64,
            |x, _| if x < 32 { [0, 0, 0, 255] } else { [255, 255, 255, 255] },
        );
        let (_, from) = subject_mask(&downsample(&halves, 64, 64), 64, 64).unwrap();
        assert_eq!(from, SubjectFrom::AmbiguousBackground);
    }
}
