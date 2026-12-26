use crate::check::unit_suffix;
use crate::mesh::TopologyStats;
use crate::scene::Units;
use serde::{Deserialize, Serialize};

/// Lengths are in meters whatever the scene's `units()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ContactRelation {
    Intersecting { depth_m: f64 },
    Contact,
    NearGap { gap_m: f64 },
    Disjoint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContactPair {
    pub a: String,
    pub b: String,
    pub relation: ContactRelation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartLint {
    pub id: String,
    pub stats: TopologyStats,
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
    /// Meters, whatever the scene's `units()`.
    pub floating_gap_m: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraFramingReport {
    pub camera_id: String,
    /// Width / height of the picture the framing was judged for (reports from before it existed: 16 / 9).
    #[serde(default = "sixteen_nine")]
    pub aspect: f64,
    pub coverage_x: f64,
    pub coverage_y: f64,
    pub clipped_objects: Vec<String>,
    pub behind_camera: Vec<String>,
    pub hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalIssue {
    pub frame: f64,
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LintReport {
    /// The scene's `units()`: the compact text gives lengths in these (the `_m` fields stay in meters).
    #[serde(default, skip_serializing_if = "is_meters")]
    pub units: Units,
    pub parts: Vec<PartLint>,
    pub contacts: Vec<ContactPair>,
    pub framing: Option<CameraFramingReport>,
    /// Nonblocking delivery checks at the requested still frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composition: Option<CompositionReport>,
    pub temporal_issues: Vec<TemporalIssue>,
    pub warnings: Vec<String>,
}

fn is_meters(u: &Units) -> bool {
    *u == Units::Meters
}

fn sixteen_nine() -> f64 {
    16.0 / 9.0
}

/// `16:9`, `4:3`, `1:1`, ... for a width / height ratio, else `2.39:1`.
pub fn aspect_label(aspect: f64) -> String {
    for h in 1..=32u32 {
        let w = (aspect * h as f64).round();
        if w >= 1.0 && (w / h as f64 - aspect).abs() <= 1e-3 * aspect {
            return format!("{}:{}", w as u32, h);
        }
    }
    format!("{aspect:.2}:1")
}

impl LintReport {
    pub fn is_clean(&self) -> bool {
        let non_wt = self
            .parts
            .iter()
            .any(|p| !p.stats.watertight || p.stats.non_manifold_edges > 0);
        let inter = self
            .contacts
            .iter()
            .any(|c| matches!(c.relation, ContactRelation::Intersecting { .. }));
        let clipped = self
            .framing
            .as_ref()
            .map(|f| !f.clipped_objects.is_empty() || !f.behind_camera.is_empty())
            .unwrap_or(false);
        !non_wt && !inter && !clipped && self.temporal_issues.is_empty() && self.warnings.is_empty()
    }

    /// Include a nonblocking composition tip alongside the ordinary diagnostics.
    /// Keep the clean flag and compact output stable for constraint-only consumers.
    pub fn feedback_text(&self) -> String {
        let mut text = self.to_compact_text();
        if let Some(f) = &self.framing {
            if f.clipped_objects.is_empty() && f.behind_camera.is_empty() {
                if let Some(tip) = &f.hint {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str("FRAMING TIP: ");
                    text.push_str(tip);
                }
            }
        }
        if let Some(review) = &self.composition {
            let first = review.feedback();
            if text.is_empty() {
                return first;
            }
            return format!("{first}\n{text}");
        }
        text
    }

    /// Zero-noise compact representation: empty string when completely clean!
    pub fn to_compact_text(&self) -> String {
        if self.is_clean() {
            return String::new();
        }
        let mut lines = Vec::new();
        let (scale, u) = (self.units.to_meters_scale(), unit_suffix(self.units));
        for p in &self.parts {
            if !p.stats.watertight || p.stats.non_manifold_edges > 0 {
                lines.push(format!(
                    "TOPO[{}]: wt={} nm={} bnd={} degen={}",
                    p.id,
                    p.stats.watertight,
                    p.stats.non_manifold_edges,
                    p.stats.boundary_edges,
                    p.stats.degenerate_tris
                ));
            }
        }
        for c in &self.contacts {
            match c.relation {
                ContactRelation::Intersecting { depth_m } => {
                    lines.push(format!(
                        "INTERSECT[{} <-> {}]: depth={:.4}{u}",
                        c.a,
                        c.b,
                        depth_m / scale
                    ));
                }
                ContactRelation::NearGap { gap_m } => {
                    lines.push(format!("NEAR_GAP[{} <-> {}]: gap={:.4}{u}", c.a, c.b, gap_m / scale));
                }
                _ => {}
            }
        }
        if let Some(f) = &self.framing {
            if !f.clipped_objects.is_empty() || !f.behind_camera.is_empty() {
                lines.push(format!(
                    "FRAME[{}, {}]: cov=({:.0}%x{:.0}%) clipped={:?} behind={:?}{}",
                    f.camera_id,
                    aspect_label(f.aspect),
                    f.coverage_x * 100.0,
                    f.coverage_y * 100.0,
                    f.clipped_objects,
                    f.behind_camera,
                    f.hint.as_deref().map(|h| format!(" | hint: {}", h)).unwrap_or_default()
                ));
            }
        }
        for t in &self.temporal_issues {
            lines.push(format!("ANIM@f{:.1}[{}]: {}", t.frame, t.kind, t.detail));
        }
        for w in &self.warnings {
            lines.push(format!("WARN: {}", w));
        }
        lines.join("\n")
    }
}

/// Non-photometric, single-frame estimates. Fractions refer to the subject's
/// own in-frame silhouette. Clipping outside the image is a separate flag.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompositionReport {
    pub camera_id: String,
    pub frame: f64,
    pub sample_size: [usize; 2],
    pub subjects: Vec<SubjectVisibility>,
    pub edges: Vec<ExposedEdge>,
    pub missing_material: Vec<String>,
    /// Implicit clay and deliberately assigned studio_clay share one material.
    pub default_clay: Vec<String>,
    pub camera: Option<CameraSuggestion>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SubjectVisibility {
    pub label: String,
    pub visible_fraction: f64,
    pub visible_pixels: usize,
    pub projected_pixels: usize,
    pub clipped: bool,
    pub behind_camera: bool,
    pub blockers: Vec<Occluder>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Occluder {
    pub id: String,
    pub pixels: usize,
    pub fraction: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExposedEdge {
    pub id: String,
    /// One sample on the border against empty space, from the top left.
    pub at: [f64; 2],
    pub pixels: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraSuggestion {
    pub command: String,
    pub predicted: Vec<SubjectVisibility>,
}

impl CompositionReport {
    pub fn feedback(&self) -> String {
        let mut lines = Vec::new();
        if self.sample_size[0] > 0 {
            lines.push(format!(
                "Active camera '{}' at frame {} ({}×{} geometric mask)",
                self.camera_id, self.frame, self.sample_size[0], self.sample_size[1]
            ));
        }
        for s in &self.subjects {
            let mut line = format!(
                "MUST_SEE[{}] {:.1}% ({}/{} in-frame mask pixels)",
                s.label,
                100. * s.visible_fraction,
                s.visible_pixels,
                s.projected_pixels
            );
            if s.clipped {
                line.push_str(" CLIPPED");
            }
            if s.behind_camera {
                line.push_str(" BEHIND_CAMERA");
            }
            if s.projected_pixels == 0 {
                line.push_str(" no footprint (off screen, hidden or too small)");
            } else if (1..24).contains(&s.visible_pixels) {
                line.push_str(" tiny footprint, verify at delivery size");
            }
            for b in &s.blockers {
                line.push_str(&format!(" blocked by {} {:.1}%", b.id, 100. * b.fraction));
            }
            lines.push(line);
        }
        if let Some(c) = &self.camera {
            lines.push(format!("TRY VIEW (still) {}", c.command));
        }
        for e in &self.edges {
            lines.push(format!("SET_EDGE[{}] meets empty space at ({:.0}%, {:.0}%) from top left. Extend it or tag(\"edge_ok\") if intended.",e.id,100.*e.at[0],100.*e.at[1]));
        }
        for (kind, ids, tip) in [
            ("MISSING_MATERIAL", &self.missing_material, "assign mat(...)"),
            (
                "DEFAULT_CLAY",
                &self.default_clay,
                "check for omitted mat(...) or tag(\"clay_ok\") if intentional",
            ),
        ] {
            if !ids.is_empty() {
                let batch = &ids[..ids.len().min(12)];
                lines.push(format!("{kind} ({}) [{}] {tip}", ids.len(), batch.join(", ")));
            }
        }
        lines.extend(self.notes.iter().cloned());
        lines.join("\n")
    }
}
