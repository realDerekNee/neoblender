//! Verification of declared expectations: `expect(...)` in the DSL, checked once the whole script is built
//! (declarations and report types in `neoblender_ir::expect`).
//!
//! The design follows the declared "expected checks" of angelo (Call Me Sensei / Hyperbond Studio Pte. Ltd.,
//! GPL-3.0-or-later): typed checks stated next to an edit and verified by the host, a failure reports what was
//! observed instead of a bare `false`, and only stated checks certify intent. Design only, from angelo's public
//! design documents; no angelo source code was copied or translated. The measurements are NeoBlender's own:
//! [`measure_between`] / [`measure_bounds`], [`check_objects`], and the camera projection of lint's framing.

use crate::check::{analyze_mesh, check_objects, CheckOptions};
use crate::kinematics::{camera_at, evaluate_frame};
use crate::measure::{measure_between, measure_bounds, world_mesh};
use neoblender_ir::{
    fmt_len, unit_suffix, Anchor, EvaluatedFrame, ExpectReport, ExpectResult, ExpectSpec, Expectation, Mat4,
    MeshAnalysis, PairMeasure, PairRelation, Scene, Units, Vec3,
};
use std::collections::{BTreeMap, HashMap};

/// Default tolerance of the length comparisons: 0.1 mm, in scene units.
pub fn default_tolerance(units: Units) -> f64 {
    1e-4 / units.to_meters_scale()
}

/// Default aspect of `expect("in_frame")`: 16:9, the aspect `cam(..., frame=...)` frames for (`aspect=` to change it).
pub const DEFAULT_FRAME_ASPECT: f64 = 16.0 / 9.0;

/// Does object id `id` match `pattern`? `*` stands for any run of characters; without one it is the exact id.
pub fn pattern_matches(pattern: &str, id: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if parts.len() == 1 {
        return pattern == id;
    }
    if id.len() < first.len() + last.len() || !id.starts_with(first) || !id.ends_with(last) {
        return false;
    }
    let mut rest = &id[first.len()..id.len() - last.len()];
    for part in &parts[1..parts.len() - 1] {
        match rest.find(part) {
            Some(i) => rest = &rest[i + part.len()..],
            None => return false,
        }
    }
    true
}

/// Verify every expectation on `scene`. Each one is evaluated at its own `frame=`, else at `frame`, else at the
/// timeline start. Missing objects make that expectation fail (they are not errors here).
pub fn verify_expectations(scene: &Scene, exps: &[Expectation], frame: Option<f64>) -> ExpectReport {
    let start = scene.timeline.start_frame as f64;
    let mut frames: Vec<EvaluatedFrame> = Vec::new();
    let mut analyses: HashMap<String, MeshAnalysis> = HashMap::new();
    let mut results = Vec::with_capacity(exps.len());
    for e in exps {
        let f = e.frame.or(frame).unwrap_or(start);
        let idx = match frames.iter().position(|ev| ev.frame == f) {
            Some(i) => i,
            None => {
                frames.push(evaluate_frame(scene, f));
                frames.len() - 1
            }
        };
        let cx = Ctx {
            scene,
            ev: &frames[idx],
            units: scene.units,
        };
        results.push(cx.verify(e, &mut analyses));
    }
    let failed = results.iter().filter(|r| !r.pass).count();
    ExpectReport {
        units: scene.units,
        total: results.len(),
        passed: results.len() - failed,
        failed,
        results,
    }
}

/// The verdict on one object or object pair.
struct Verdict {
    pass: bool,
    observed: String,
    measured: BTreeMap<String, f64>,
    hint: Option<String>,
    /// How far from (or close to) failing; the largest among the failing ones is reported.
    dev: f64,
}

impl Verdict {
    fn new(pass: bool, observed: impl Into<String>) -> Self {
        Self {
            pass,
            observed: observed.into(),
            measured: BTreeMap::new(),
            hint: None,
            dev: 0.0,
        }
    }

    /// Could not be measured (no mesh, no triangles, ...): a failure that says why.
    fn broken(why: String) -> Self {
        Self::new(false, why.trim_start_matches("measure: ").to_string()).dev(f64::INFINITY)
    }

    fn with(mut self, key: &str, value: f64) -> Self {
        self.measured.insert(key.to_string(), value);
        self
    }

    fn dev(mut self, dev: f64) -> Self {
        self.dev = dev;
        self
    }

    fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

/// Objects (or pairs) and their verdicts, or why there was nothing to check.
type Members = Result<Vec<(Vec<String>, Verdict)>, String>;

struct Ctx<'a> {
    scene: &'a Scene,
    ev: &'a EvaluatedFrame,
    units: Units,
}

fn v3(p: [f64; 3]) -> String {
    format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2])
}

const AXES: [&str; 3] = ["x", "y", "z"];

impl Ctx<'_> {
    /// A distance, gap or tolerance (small metre values in mm).
    fn len(&self, v: f64) -> String {
        fmt_len(v, self.units)
    }

    /// A coordinate or size, always in scene units.
    fn val(&self, v: f64) -> String {
        format!("{v:.4} {}", unit_suffix(self.units))
    }

    fn tol(&self, tol: Option<f64>) -> f64 {
        tol.unwrap_or_else(|| default_tolerance(self.units))
    }

    /// The ids a subject stands for: the object itself, or every visible mesh object matching a pattern.
    fn resolve(&self, subject: &str) -> Result<Vec<String>, String> {
        let scene = self.scene;
        if subject.contains('*') {
            let ids: Vec<String> = scene
                .objects
                .values()
                .filter(|o| o.visible && scene.meshes.contains_key(&o.mesh_id) && pattern_matches(subject, &o.id))
                .map(|o| o.id.clone())
                .collect();
            if ids.is_empty() {
                Err(format!("no visible object matches '{subject}'"))
            } else {
                Ok(ids)
            }
        } else if scene.objects.contains_key(subject) {
            Ok(vec![subject.to_string()])
        } else {
            Err(format!("no object '{subject}'"))
        }
    }

    /// Every pair of (different) objects the two subjects stand for, measured.
    fn pairs(&self, a: &str, b: &str, judge: impl Fn(&str, &str, &PairMeasure) -> Verdict) -> Members {
        let (ia, ib) = (self.resolve(a)?, self.resolve(b)?);
        let mut out = Vec::new();
        for x in &ia {
            for y in ib.iter().filter(|y| *y != x) {
                let v = match measure_between(self.scene, self.ev, x, y) {
                    Ok(m) => judge(x, y, &m),
                    Err(e) => Verdict::broken(e),
                };
                out.push((vec![x.clone(), y.clone()], v));
            }
        }
        Ok(out)
    }

    fn singles(&self, a: &str, mut judge: impl FnMut(&str) -> Verdict) -> Members {
        Ok(self
            .resolve(a)?
            .into_iter()
            .map(|id| (vec![id.clone()], judge(&id)))
            .collect())
    }

    fn verify(&self, e: &Expectation, analyses: &mut HashMap<String, MeshAnalysis>) -> ExpectResult {
        let mut res = ExpectResult {
            line: e.line,
            kind: e.kind(),
            subjects: e.subjects().into_iter().map(String::from).collect(),
            pass: false,
            observed: String::new(),
            want: String::new(),
            measured: BTreeMap::new(),
            hint: None,
            checked: 0,
            failed: 0,
            worst: Vec::new(),
            frame: self.ev.frame,
        };
        let members = match &e.spec {
            ExpectSpec::Touch { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("touch within {}", self.len(tol));
                self.pairs(a, b, |x, y, m| self.touch(x, y, m, tol))
            }
            ExpectSpec::Gap { a, b, min, max, tol } => {
                let tol = self.tol(*tol);
                let (lo, hi) = (min.unwrap_or(0.0), max.unwrap_or(f64::INFINITY));
                res.want = match max {
                    Some(hi) => format!("gap {}..{}", self.len(lo), self.len(*hi)),
                    None => format!("gap >= {}", self.len(lo)),
                } + &format!(" +- {}", self.len(tol));
                self.pairs(a, b, |x, y, m| self.gap(x, y, m, lo, hi, tol))
            }
            ExpectSpec::Apart { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("apart: gap > {}", self.len(tol));
                self.pairs(a, b, |x, y, m| self.apart(x, y, m, tol))
            }
            ExpectSpec::Inside { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("inside {b} (its solid, or its bounds without crossing it)");
                self.pairs(a, b, |x, y, m| self.inside(x, y, m, tol))
            }
            ExpectSpec::Size { a, want, tol } => {
                let tol = self.tol(*tol);
                res.want = self.axes_want("", want, tol);
                self.singles(a, |id| self.size(id, want, tol))
            }
            ExpectSpec::Pos { a, want, anchor, tol } => {
                let tol = self.tol(*tol);
                res.want = self.axes_want(&format!("{} at ", anchor.name()), want, tol);
                self.singles(a, |id| self.pos(id, want, *anchor, tol))
            }
            ExpectSpec::Watertight { a } => {
                res.want = "closed two-manifold mesh with consistent winding".into();
                self.singles(a, |id| self.watertight(id, analyses))
            }
            ExpectSpec::Check { a, profile } => {
                res.want = format!("no ERROR from the {} check", profile.name());
                self.check(a.as_deref(), *profile, &mut res);
                return res;
            }
            ExpectSpec::InFrame { a, cam: name, aspect } => {
                let cam = camera_at(self.scene, self.ev, name.as_deref());
                let label = cam.as_ref().map(|c| c.id.as_str()).or(name.as_deref()).unwrap_or("?");
                res.want = format!("every vertex inside camera '{label}' (aspect {aspect:.2})");
                match cam {
                    Some(cam) => self.singles(a, |id| self.in_frame(id, &cam, *aspect)),
                    None => Err(format!("no camera '{label}'")),
                }
            }
            ExpectSpec::Count { n, pattern, tag } => {
                self.count(*n, pattern.as_deref(), tag.as_deref(), &mut res);
                return res;
            }
            ExpectSpec::Material { a, name } => {
                res.want = format!("material '{name}'");
                self.singles(a, |id| self.material(id, name))
            }
        };
        fold(&mut res, members);
        res
    }

    fn axes_want(&self, prefix: &str, want: &[Option<f64>; 3], tol: f64) -> String {
        let parts: Vec<String> = (0..3)
            .filter_map(|k| want[k].map(|w| format!("{} {}", AXES[k], self.val(w))))
            .collect();
        format!("{prefix}{} +- {}", parts.join(", "), self.len(tol))
    }

    /// Surfaces cross, but how deep is unknown: open meshes, or a part passing through another.
    fn crossing(&self, m: &PairMeasure) -> Verdict {
        let what = if m.a_closed && m.b_closed {
            "with no sampled vertex inside the other: one part passes through the other"
        } else {
            "overlap depth unknown (open mesh)"
        };
        Verdict::new(
            false,
            format!("surfaces cross ({} crossing tri pairs) {what}", m.crossing_tri_pairs),
        )
        .with("crossing_tri_pairs", m.crossing_tri_pairs as f64)
        .dev(f64::INFINITY)
    }

    fn contained(&self, a: &str, b: &str, m: &PairMeasure) -> Verdict {
        let (inner, outer) = if m.relation == PairRelation::AInsideB {
            (a, b)
        } else {
            (b, a)
        };
        Verdict::new(
            false,
            format!("{inner} is inside {outer}'s solid (clearance {})", self.len(m.distance)),
        )
        .with("distance", m.distance)
        .dev(f64::INFINITY)
    }

    fn closest(&self, a: &str, b: &str, m: &PairMeasure) -> String {
        format!("closest points {} on {a}, {} on {b}", v3(m.point_a), v3(m.point_b))
    }

    fn touch(&self, a: &str, b: &str, m: &PairMeasure, tol: f64) -> Verdict {
        match m.relation {
            PairRelation::Disjoint => Verdict::new(m.distance <= tol, format!("{} apart", self.len(m.distance)))
                .with("distance", m.distance)
                .dev(m.distance)
                .hint(self.closest(a, b, m)),
            PairRelation::Touching => Verdict::new(true, "touching").with("distance", 0.0),
            PairRelation::Intersecting => match m.depth {
                Some(d) => Verdict::new(d <= tol, format!("overlapping, {} deep", self.len(d)))
                    .with("distance", 0.0)
                    .with("depth", d)
                    .dev(d)
                    .hint(format!("{} crossing tri pairs", m.crossing_tri_pairs)),
                None => self.crossing(m),
            },
            PairRelation::AInsideB | PairRelation::BInsideA => self.contained(a, b, m),
        }
    }

    fn gap(&self, a: &str, b: &str, m: &PairMeasure, lo: f64, hi: f64, tol: f64) -> Verdict {
        let signed = match m.relation {
            PairRelation::Disjoint => m.distance,
            PairRelation::Touching => 0.0,
            PairRelation::Intersecting => match m.depth {
                Some(d) => -d,
                None => return self.crossing(m),
            },
            PairRelation::AInsideB | PairRelation::BInsideA => return self.contained(a, b, m),
        };
        let observed = if signed > 0.0 {
            format!("gap {}", self.len(signed))
        } else if signed == 0.0 {
            "touching (gap 0)".to_string()
        } else {
            format!("overlapping, {} deep", self.len(-signed))
        };
        let v = Verdict::new(signed >= lo - tol && signed <= hi + tol, observed)
            .with("gap", signed)
            .dev((lo - signed).max(signed - hi));
        if signed > 0.0 {
            v.hint(self.closest(a, b, m))
        } else {
            v
        }
    }

    fn apart(&self, a: &str, b: &str, m: &PairMeasure, tol: f64) -> Verdict {
        match m.relation {
            PairRelation::Disjoint => Verdict::new(m.distance > tol, format!("gap {}", self.len(m.distance)))
                .with("distance", m.distance)
                .dev(-m.distance)
                .hint(self.closest(a, b, m)),
            PairRelation::Touching => Verdict::new(false, "touching").with("distance", 0.0),
            PairRelation::Intersecting => match m.depth {
                Some(d) => Verdict::new(false, format!("overlapping, {} deep", self.len(d)))
                    .with("depth", d)
                    .dev(f64::INFINITY),
                None => self.crossing(m),
            },
            PairRelation::AInsideB | PairRelation::BInsideA => self.contained(a, b, m),
        }
    }

    fn inside(&self, a: &str, b: &str, m: &PairMeasure, tol: f64) -> Verdict {
        let (ba, bb) = match (
            measure_bounds(self.scene, self.ev, a),
            measure_bounds(self.scene, self.ev, b),
        ) {
            (Ok(x), Ok(y)) => (x, y),
            (Err(e), _) | (_, Err(e)) => return Verdict::broken(e),
        };
        // How far a's box sticks out of b's (negative: the margin inside), and on which side.
        let (mut out, mut side) = (f64::NEG_INFINITY, String::new());
        for k in 0..3 {
            for (o, s) in [(bb.min[k] - ba.min[k], "-"), (ba.max[k] - bb.max[k], "+")] {
                if o > out {
                    (out, side) = (o, format!("{s}{}", AXES[k]));
                }
            }
        }
        let within = out <= tol;
        match m.relation {
            PairRelation::AInsideB => {
                Verdict::new(true, format!("inside {b}'s solid (clearance {})", self.len(m.distance)))
                    .with("distance", m.distance)
                    .with("outside", out)
                    .dev(out)
            }
            PairRelation::BInsideA => Verdict::new(false, format!("{b} is inside {a}'s solid (the other way round)"))
                .with("distance", m.distance)
                .dev(f64::INFINITY),
            PairRelation::Intersecting => match m.depth {
                Some(d) if d <= tol && within => {
                    Verdict::new(true, format!("within {b}'s bounds, surfaces touch")).with("outside", out)
                }
                Some(d) => Verdict::new(false, format!("crosses {b}'s surface, {} deep", self.len(d)))
                    .with("depth", d)
                    .with("outside", out)
                    .dev(f64::INFINITY),
                None => self.crossing(m),
            },
            PairRelation::Disjoint | PairRelation::Touching if within => Verdict::new(
                true,
                format!(
                    "within {b}'s bounds, not crossing its surface (clearance {})",
                    self.len(m.distance)
                ),
            )
            .with("distance", m.distance)
            .with("outside", out)
            .dev(out),
            PairRelation::Disjoint | PairRelation::Touching => {
                Verdict::new(false, format!("outside {b}'s bounds by {} on {side}", self.len(out)))
                    .with("distance", m.distance)
                    .with("outside", out)
                    .dev(out)
            }
        }
    }

    fn size(&self, id: &str, want: &[Option<f64>; 3], tol: f64) -> Verdict {
        let s = match measure_bounds(self.scene, self.ev, id) {
            Ok(b) => b.size,
            Err(e) => return Verdict::broken(e),
        };
        let dev = (0..3)
            .filter_map(|k| want[k].map(|w| (s[k] - w).abs()))
            .fold(0.0, f64::max);
        Verdict::new(
            dev <= tol,
            format!(
                "size {:.4} x {:.4} x {:.4} {}",
                s[0],
                s[1],
                s[2],
                unit_suffix(self.units)
            ),
        )
        .with("x", s[0])
        .with("y", s[1])
        .with("z", s[2])
        .dev(dev)
    }

    fn pos(&self, id: &str, want: &[Option<f64>; 3], anchor: Anchor, tol: f64) -> Verdict {
        let b = match measure_bounds(self.scene, self.ev, id) {
            Ok(b) => b,
            Err(e) => return Verdict::broken(e),
        };
        let mut p = b.center;
        match anchor {
            Anchor::Center => {}
            Anchor::Bottom => p[2] = b.min[2],
            Anchor::Top => p[2] = b.max[2],
        }
        let dev = (0..3)
            .filter_map(|k| want[k].map(|w| (p[k] - w).abs()))
            .fold(0.0, f64::max);
        Verdict::new(
            dev <= tol,
            format!("{} at {} {}", anchor.name(), v3(p), unit_suffix(self.units)),
        )
        .with("x", p[0])
        .with("y", p[1])
        .with("z", p[2])
        .dev(dev)
    }

    fn watertight(&self, id: &str, analyses: &mut HashMap<String, MeshAnalysis>) -> Verdict {
        let obj = &self.scene.objects[id];
        let Some(mesh) = self.scene.meshes.get(&obj.mesh_id) else {
            return Verdict::broken(format!("'{id}' has no mesh"));
        };
        let an = analyses
            .entry(obj.mesh_id.clone())
            .or_insert_with(|| analyze_mesh(mesh));
        let issues: Vec<String> = [
            (an.boundary_edges, "boundary (open) edges"),
            (an.non_manifold_edges, "non-manifold edges"),
            (an.inconsistent_edges, "edges with inconsistent winding"),
            (an.non_orientable_shells, "non-orientable shells"),
        ]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, what)| format!("{n} {what}"))
        .collect();
        let observed = if an.watertight() {
            format!("closed ({} tris)", an.triangles)
        } else if an.triangles == 0 {
            "no triangles".to_string()
        } else {
            issues.join(", ")
        };
        Verdict::new(an.watertight(), observed)
            .with("boundary_edges", an.boundary_edges as f64)
            .with("non_manifold_edges", an.non_manifold_edges as f64)
            .with("inconsistent_edges", an.inconsistent_edges as f64)
            .with("non_orientable_shells", an.non_orientable_shells as f64)
            .dev((an.boundary_edges + an.non_manifold_edges + an.inconsistent_edges) as f64)
    }

    fn check(&self, a: Option<&str>, profile: neoblender_ir::CheckProfile, res: &mut ExpectResult) {
        let ids = match a.map(|s| self.resolve(s)).transpose() {
            Ok(ids) => ids,
            Err(why) => {
                res.observed = why;
                return;
            }
        };
        let opts = CheckOptions {
            profile,
            tri_budget: None,
            frame: Some(self.ev.frame),
        };
        let rep = check_objects(self.scene, &opts, |o| ids.as_ref().is_none_or(|v| v.contains(&o.id)));
        let bad: Vec<_> = rep.objects.iter().filter(|o| !o.errors.is_empty()).collect();
        res.checked = rep.objects.len();
        res.failed = bad.len();
        res.pass = !rep.objects.is_empty() && bad.is_empty();
        res.measured.insert("errors".into(), rep.errors as f64);
        res.measured.insert("warnings".into(), rep.warnings as f64);
        res.observed = if rep.objects.is_empty() {
            "no visible mesh object to check".to_string()
        } else if bad.is_empty() {
            let n = rep.objects.len();
            format!(
                "no errors ({} warning{}, {n} object{})",
                rep.warnings,
                if rep.warnings == 1 { "" } else { "s" },
                if n == 1 { "" } else { "s" }
            )
        } else {
            let mut s: Vec<String> = bad
                .iter()
                .take(2)
                .map(|o| format!("ERROR[{}]: {}", o.id, o.errors.join("; ")))
                .collect();
            if bad.len() > 2 {
                s.push(format!("+{} more objects with errors", bad.len() - 2));
            }
            s.join(" ")
        };
        if res.checked > 1 && !bad.is_empty() {
            res.worst = vec![bad[0].id.clone()];
        }
    }

    fn in_frame(&self, id: &str, cam: &neoblender_ir::Camera, aspect: f64) -> Verdict {
        let mesh = match world_mesh(self.scene, self.ev, id) {
            Ok(m) => m,
            Err(e) => return Verdict::broken(e),
        };
        if mesh.positions.is_empty() {
            return Verdict::broken(format!("'{id}' has no vertices"));
        }
        let eye = Vec3::from_array(cam.position);
        let view = Mat4::look_at(
            eye,
            Vec3::from_array(cam.target),
            Vec3::from_array(cam.up_at(self.ev.frame)),
        );
        let vp = Mat4::perspective(cam.fov_y_rad(aspect), aspect, 0.05, 500.0).mul(&view);
        let (mut lo, mut hi, mut behind) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2], 0usize);
        for p in &mesh.positions {
            match vp.project_point(Vec3::from_array(*p)) {
                Some((ndc, w)) if w > 0.0 => {
                    for (k, c) in [ndc.x, ndc.y].into_iter().enumerate() {
                        lo[k] = lo[k].min(c);
                        hi[k] = hi[k].max(c);
                    }
                }
                _ => behind += 1,
            }
        }
        let hint = "move the camera back or use a wider lens; cam(..., frame=\"all\") frames every object";
        if behind > 0 {
            return Verdict::new(
                false,
                format!(
                    "{behind} of {} vertices behind camera '{}'",
                    mesh.positions.len(),
                    cam.id
                ),
            )
            .with("behind", behind as f64)
            .dev(f64::INFINITY)
            .hint(hint);
        }
        let reach = lo.iter().chain(&hi).fold(0.0f64, |m, c| m.max(c.abs()));
        let edges: Vec<&str> = [
            (lo[0] < -1.0, "left"),
            (hi[0] > 1.0, "right"),
            (lo[1] < -1.0, "bottom"),
            (hi[1] > 1.0, "top"),
        ]
        .iter()
        .filter(|(cut, _)| *cut)
        .map(|(_, e)| *e)
        .collect();
        let mut observed = format!(
            "spans x {:.2}..{:.2}, y {:.2}..{:.2} of the -1..1 frame",
            lo[0], hi[0], lo[1], hi[1]
        );
        if !edges.is_empty() {
            observed.push_str(&format!("; cut off at the {} edge", edges.join(" and ")));
        }
        let v = Verdict::new(edges.is_empty(), observed)
            .with("x_min", lo[0])
            .with("x_max", hi[0])
            .with("y_min", lo[1])
            .with("y_max", hi[1])
            .dev(reach);
        if edges.is_empty() {
            v
        } else {
            v.hint(hint)
        }
    }

    fn count(&self, n: usize, pattern: Option<&str>, tag: Option<&str>, res: &mut ExpectResult) {
        let scene = self.scene;
        let ids: Vec<&str> = scene
            .objects
            .values()
            .filter(|o| {
                o.visible
                    && scene.meshes.contains_key(&o.mesh_id)
                    && pattern.is_none_or(|p| pattern_matches(p, &o.id))
                    && tag.is_none_or(|t| o.tags.iter().any(|x| x == t))
            })
            .map(|o| o.id.as_str())
            .collect();
        let mut names = ids.iter().take(5).copied().collect::<Vec<_>>().join(", ");
        if ids.len() > 5 {
            names.push_str(&format!(", +{}", ids.len() - 5));
        }
        let filter = pattern.map(|p| format!(" matching '{p}'")).unwrap_or_default()
            + &tag.map(|t| format!(" tagged '{t}'")).unwrap_or_default();
        res.want = format!("{n} visible objects{filter}");
        res.observed = if ids.is_empty() {
            "0 objects".to_string()
        } else {
            format!("{} objects: {names}", ids.len())
        };
        res.pass = ids.len() == n;
        res.checked = 1;
        res.failed = usize::from(!res.pass);
        res.measured.insert("count".into(), ids.len() as f64);
    }

    fn material(&self, id: &str, want: &str) -> Verdict {
        let mid = &self.scene.objects[id].material_id;
        // `mat("checker", scale=1.2)` makes a customised copy named `checker_1`.
        let base = mid
            .rsplit_once('_')
            .filter(|(_, n)| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
            .map_or(mid.as_str(), |(b, _)| b);
        let pass = mid.eq_ignore_ascii_case(want)
            || base.eq_ignore_ascii_case(want)
            || self
                .scene
                .materials
                .get(mid)
                .is_some_and(|m| m.name.eq_ignore_ascii_case(want));
        Verdict::new(pass, format!("material '{mid}'"))
    }
}

/// All members must pass; `observed` describes the first failing one with the largest deviation, else the one
/// closest to failing.
fn fold(res: &mut ExpectResult, members: Members) {
    let members = match members {
        Ok(m) => m,
        Err(why) => {
            res.observed = why;
            return;
        }
    };
    res.checked = members.len();
    res.failed = members.iter().filter(|(_, v)| !v.pass).count();
    res.pass = res.checked > 0 && res.failed == 0;
    let mut worst: Option<&(Vec<String>, Verdict)> = None;
    for m in &members {
        let worse = worst.is_none_or(|w| ((!m.1.pass), m.1.dev) > ((!w.1.pass), w.1.dev));
        if worse {
            worst = Some(m);
        }
    }
    let Some((names, v)) = worst else {
        res.observed = "nothing to check (the subjects are the same object)".to_string();
        return;
    };
    res.observed = if members.len() > 1 {
        res.worst = names.clone();
        format!("{}: {}", names.join("~"), v.observed)
    } else {
        v.observed.clone()
    };
    res.measured = v.measured.clone();
    res.hint = v.hint.clone();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::tests::{moved, scene_of};
    use crate::primitives::make_box;
    use neoblender_ir::{AnimChannel, AnimTrack, AutoFrameSpec, Camera, Easing, Keyframe, Transform};

    #[test]
    fn patterns_match_ids() {
        assert!(pattern_matches("bolt_*", "bolt_1_0"));
        assert!(pattern_matches("*_0", "bolt_1_0"));
        assert!(pattern_matches("b*t*0", "bolt_1_0"));
        assert!(pattern_matches("*", "x"));
        assert!(pattern_matches("bolt", "bolt"));
        assert!(!pattern_matches("bolt", "bolt_1"));
        assert!(!pattern_matches("bolt_*", "nut_1"));
        assert!(!pattern_matches("ab*ba", "aba"), "prefix and suffix may not overlap");
    }

    #[test]
    fn named_cameras_evaluate_like_the_active_one() {
        let mut s = scene_of(vec![
            ("a", make_box(1.0, 1.0, 1.0), Transform::IDENTITY),
            ("b", make_box(1.0, 1.0, 1.0), moved(3.0, 0.0, 0.0)),
        ]);
        let framed = |id: &str, az: f64| Camera {
            id: id.into(),
            auto_frame: Some(AutoFrameSpec {
                target_ids: Vec::new(),
                azimuth_deg: az,
                elevation_deg: 20.0,
                fill: 0.7,
            }),
            ..Camera::default()
        };
        s.cameras = vec![framed("front", 0.0), framed("side", 90.0), framed("moving", 45.0)];
        let key = |frame: f64, value: [f64; 3]| Keyframe {
            frame,
            value,
            easing: Easing::Linear,
        };
        s.animations.push(AnimTrack {
            target_id: "moving".into(),
            channel: AnimChannel::CameraPos,
            keyframes: vec![key(0.0, [1.0, 2.0, 3.0]), key(10.0, [4.0, 5.0, 6.0])],
        });
        for frame in [0.0, 5.0] {
            let ev = evaluate_frame(&s, frame);
            assert_eq!(camera_at(&s, &ev, None).unwrap().position, ev.camera_pos);
            for id in ["side", "moving"] {
                let cam = camera_at(&s, &ev, Some(id)).unwrap();
                let mut first = s.clone();
                first.cameras.sort_by_key(|c| c.id != id);
                let ev2 = evaluate_frame(&first, frame);
                assert_eq!(
                    (cam.position, cam.target),
                    (ev2.camera_pos, ev2.camera_target),
                    "{id} @ {frame}"
                );
            }
        }
        assert!(camera_at(&s, &evaluate_frame(&s, 0.0), Some("nope")).is_none());
    }

    #[test]
    fn missing_objects_fail_instead_of_erroring() {
        let s = scene_of(vec![
            ("a", make_box(1.0, 1.0, 1.0), Transform::IDENTITY),
            ("b", make_box(1.0, 1.0, 1.0), moved(3.0, 0.0, 0.0)),
        ]);
        let exp = |spec| Expectation {
            line: 7,
            frame: None,
            spec,
        };
        let r = verify_expectations(
            &s,
            &[
                exp(ExpectSpec::Apart {
                    a: "a".into(),
                    b: "b".into(),
                    tol: None,
                }),
                exp(ExpectSpec::Touch {
                    a: "a".into(),
                    b: "gone".into(),
                    tol: None,
                }),
            ],
            None,
        );
        assert_eq!((r.total, r.passed, r.failed), (2, 1, 1));
        assert!((r.results[0].measured["distance"] - 2.0).abs() < 1e-12);
        assert_eq!(r.results[1].observed, "no object 'gone'");
        assert_eq!(
            r.to_compact_text(),
            "EXPECT FAIL[a~gone] L7 touch: no object 'gone' (want touch within 0.10 mm)\nEXPECT: 1 of 2 failed"
        );
    }
}
