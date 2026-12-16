//! Reports of the export checks (`neoblender check`) and spatial measurements (`neoblender measure`); the analysis
//! lives in `neoblender_kernel::check` / `neoblender_kernel::measure`. Like [`crate::LintReport`], the compact text is
//! one line per finding and a single totals line when everything is clean.

use crate::scene::Units;
use serde::{Deserialize, Serialize};

/// What the scene is being checked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckProfile {
    /// Topology and orientation.
    #[default]
    General,
    /// + triangle budget, UVs, mirrored / non-uniform object scale.
    Game,
    /// + open and non-manifold edges are errors, size in mm, volume in cm³, wall thickness.
    Print,
}

impl CheckProfile {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "general" | "default" => Some(Self::General),
            "game" => Some(Self::Game),
            "print" | "3d-print" | "3dprint" => Some(Self::Print),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Game => "game",
            Self::Print => "print",
        }
    }
}

/// UV layer statistics (only for meshes that carry one UV per vertex).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UvStats {
    /// Triangles with area in 3D but none in UV space (a texture smears across them).
    pub zero_area_tris: usize,
    /// Vertices whose UV lies outside 0..1 (fine for tiling textures).
    pub outside_unit: usize,
    pub min: [f64; 2],
    pub max: [f64; 2],
}

/// Topology and orientation of one mesh in its own space.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshAnalysis {
    pub triangles: usize,
    pub vertices: usize,
    /// Edges used by one triangle (positions welded at 1e-6, as in lint).
    pub boundary_edges: usize,
    /// Edges used by three or more triangles.
    pub non_manifold_edges: usize,
    /// Edges whose two triangles run the same way along them (one of the two is flipped).
    pub inconsistent_edges: usize,
    /// Triangles wound against the rest of their shell (the smaller side of each edge-connected shell).
    pub flipped_tris: usize,
    /// Edge-connected shells whose winding cannot be made consistent (Möbius-like).
    pub non_orientable_shells: usize,
    /// Closed, consistently wound shells whose normals all point inward (nested shells excluded).
    pub inverted_shells: usize,
    /// Closed, consistently wound shells.
    pub closed_shells: usize,
    /// Closed shells inside an odd number of other closed shells: the inner wall of a hollow part (winds inward)
    /// or a part inside another (winds outward); their winding is not judged.
    pub nested_shells: usize,
    /// Vertex-connected pieces.
    pub shells: usize,
    /// Vertices sharing a position with another vertex (not welded: smooth normals break there).
    pub duplicate_verts: usize,
    /// Vertices no triangle uses.
    pub loose_verts: usize,
    /// Loose vertices outside the triangles' bounding box: they move the object's bounds (`ground()`, `on()`,
    /// framing, print size).
    pub loose_verts_outside: usize,
    /// Edges shorter than the 1e-6 weld distance.
    pub zero_length_edges: usize,
    /// Triangles with (near) zero area.
    pub degenerate_tris: usize,
    /// Signed volume in mesh units³ (negative: inside out).
    pub signed_volume: f64,
    pub area: f64,
    pub uv: Option<UvStats>,
}

impl MeshAnalysis {
    /// Closed two-manifold surface with consistent winding.
    pub fn watertight(&self) -> bool {
        self.triangles > 0
            && self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.inconsistent_edges == 0
            && self.non_orientable_shells == 0
    }

    /// Every outer (not nested) closed shell points inward.
    pub fn inside_out(&self) -> bool {
        self.inverted_shells > 0 && self.inverted_shells == self.closed_shells - self.nested_shells
    }
}

/// Wall thickness estimated by casting rays inward from the surface along `-normal` (print profile).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WallThickness {
    pub min_mm: f64,
    /// 5% of the sampled surface area is thinner than this.
    pub p5_mm: f64,
    pub samples: usize,
}

/// One object's check result. Lengths are in scene units unless the name says otherwise.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectCheck {
    pub id: String,
    pub mesh: MeshAnalysis,
    /// World bounding-box size.
    pub size: [f64; 3],
    /// Object scale in world space (column lengths; the first is negative for a mirroring transform).
    pub scale: [f64; 3],
    /// World volume (|signed volume| x |det|).
    pub volume: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_mm: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume_cm3: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall: Option<WallThickness>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub info: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub profile: CheckProfile,
    pub units: Units,
    /// Per-object triangle budget (game profile, or when set explicitly).
    pub tri_budget: Option<usize>,
    pub frame: f64,
    pub objects: Vec<ObjectCheck>,
    pub total_tris: usize,
    pub errors: usize,
    pub warnings: usize,
}

impl CheckReport {
    pub fn is_clean(&self) -> bool {
        self.errors == 0 && self.warnings == 0
    }

    /// `ERROR[obj]: …` / `WARN[obj]: …` / `INFO[obj]: …` lines (findings of one object joined by `; `; objects
    /// with the same line, such as instances, share it: `INFO[a, b, +3]`), then a totals line. A clean
    /// general/game check is that one line.
    pub fn to_compact_text(&self) -> String {
        // (tag, text) in order of first appearance, with the objects that have it.
        let mut groups: Vec<(&str, String, Vec<&str>)> = Vec::new();
        for o in &self.objects {
            for (tag, items) in [("ERROR", &o.errors), ("WARN", &o.warnings), ("INFO", &o.info)] {
                if items.is_empty() {
                    continue;
                }
                let text = items.join("; ");
                match groups.iter_mut().find(|g| g.0 == tag && g.1 == text) {
                    Some(g) => g.2.push(&o.id),
                    None => groups.push((tag, text, vec![&o.id])),
                }
            }
        }
        let mut lines: Vec<String> = groups
            .into_iter()
            .map(|(tag, text, ids)| {
                let mut who = ids.iter().take(3).copied().collect::<Vec<_>>().join(", ");
                if ids.len() > 3 {
                    who.push_str(&format!(", +{}", ids.len() - 3));
                }
                format!("{tag}[{who}]: {text}")
            })
            .collect();
        let budget = self
            .tri_budget
            .map(|b| format!(", budget {b}/object"))
            .unwrap_or_default();
        if self.is_clean() {
            lines.push(format!(
                "CHECK {}: CLEAN ({} objects, {} tris{budget})",
                self.profile.name(),
                self.objects.len(),
                self.total_tris
            ));
        } else {
            lines.push(format!(
                "CHECK {}: {} error{}, {} warning{} ({} objects, {} tris{budget})",
                self.profile.name(),
                self.errors,
                if self.errors == 1 { "" } else { "s" },
                self.warnings,
                if self.warnings == 1 { "" } else { "s" },
                self.objects.len(),
                self.total_tris
            ));
        }
        lines.join("\n")
    }
}

/// Short unit suffix for compact text.
pub fn unit_suffix(units: Units) -> &'static str {
    match units {
        Units::Meters => "m",
        Units::Centimeters => "cm",
        Units::Millimeters => "mm",
        Units::Inches => "in",
        Units::Feet => "ft",
    }
}

fn v3(v: [f64; 3]) -> String {
    format!("({:.4}, {:.4}, {:.4})", v[0], v[1], v[2])
}

/// How two objects' volumes relate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairRelation {
    Disjoint,
    /// Surfaces meet (distance 0) without crossing.
    Touching,
    /// Surfaces cross.
    Intersecting,
    AInsideB,
    BInsideA,
}

/// Exact closest distance between two objects' surfaces, and how they relate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairMeasure {
    pub a: String,
    pub b: String,
    pub relation: PairRelation,
    /// Closest distance between the two surfaces (0 when they touch or cross).
    pub distance: f64,
    pub point_a: [f64; 3],
    pub point_b: [f64; 3],
    /// Triangle pairs whose surfaces cross.
    pub crossing_tri_pairs: usize,
    /// Deepest vertex of one object inside the other (sampled), when they intersect.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth: Option<f64>,
    /// Containment is only decided for closed meshes.
    pub a_closed: bool,
    pub b_closed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RayHitMeasure {
    pub object: String,
    pub distance: f64,
    pub point: [f64; 3],
    pub normal: [f64; 3],
    /// The ray hit the back of the surface (it started inside the object, or the mesh is flipped there).
    pub backface: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RayMeasure {
    pub origin: [f64; 3],
    pub dir: [f64; 3],
    pub hit: Option<RayHitMeasure>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundsMeasure {
    pub id: String,
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub size: [f64; 3],
    pub center: [f64; 3],
    /// Bottom slightly above the ground plane (2 mm to 5 cm), in scene units, as computed by lint (`floating_gap_m`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub floating_gap: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Measurement {
    Between(PairMeasure),
    Ray(RayMeasure),
    Bounds(BoundsMeasure),
}

impl Measurement {
    /// One compact line, lengths in scene units.
    pub fn to_compact_text(&self, units: Units) -> String {
        let u = unit_suffix(units);
        match self {
            Self::Between(p) => {
                let at = if p.distance > 0.0 {
                    format!("closest {} on {} / {} on {}", v3(p.point_a), p.a, v3(p.point_b), p.b)
                } else {
                    format!("at {}", v3(p.point_a))
                };
                let rel = match p.relation {
                    PairRelation::Disjoint => format!("{:.4}{u} apart", p.distance),
                    PairRelation::Touching => "touching (no crossing)".to_string(),
                    PairRelation::Intersecting => format!(
                        "INTERSECTING ({} crossing tri pairs{})",
                        p.crossing_tri_pairs,
                        p.depth
                            .map(|d| format!(", a vertex {d:.4}{u} deep"))
                            .unwrap_or_default()
                    ),
                    PairRelation::AInsideB => format!("{} INSIDE {}, clearance {:.4}{u}", p.a, p.b, p.distance),
                    PairRelation::BInsideA => format!("{} INSIDE {}, clearance {:.4}{u}", p.b, p.a, p.distance),
                };
                let open = match (p.a_closed, p.b_closed) {
                    (true, true) => String::new(),
                    (false, true) => format!(" [{} open: containment not tested]", p.a),
                    (true, false) => format!(" [{} open: containment not tested]", p.b),
                    (false, false) => " [both open: containment not tested]".to_string(),
                };
                format!("DIST[{} <-> {}]: {rel}; {at}{open}", p.a, p.b)
            }
            Self::Ray(r) => match &r.hit {
                Some(h) => format!(
                    "RAY{}->{}: hit {} at {:.4}{u}, point {}, normal ({:.3}, {:.3}, {:.3}){}",
                    v3(r.origin),
                    v3(r.dir),
                    h.object,
                    h.distance,
                    v3(h.point),
                    h.normal[0],
                    h.normal[1],
                    h.normal[2],
                    if h.backface { " (backface)" } else { "" }
                ),
                None => format!("RAY{}->{}: no hit", v3(r.origin), v3(r.dir)),
            },
            Self::Bounds(b) => format!(
                "BOUNDS[{}]: min {} max {} size {} {u}{}",
                b.id,
                v3(b.min),
                v3(b.max),
                v3(b.size),
                b.floating_gap
                    .map(|g| format!("; bottom {g:.4}{u} above ground (floating?)"))
                    .unwrap_or_default()
            ),
        }
    }
}
