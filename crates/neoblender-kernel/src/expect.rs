//! Verification of declared expectations: `expect(...)` in the DSL, checked once the whole script is built
//! (declarations and report types in `neoblender_ir::expect`).
//!
//! The design follows the declared "expected checks" of angelo (Call Me Sensei / Hyperbond Studio Pte. Ltd.,
//! GPL-3.0-or-later): typed checks stated next to an edit and verified by the host, a failure reports what was
//! observed instead of a bare `false`, and only stated checks certify intent. Design only, from angelo's public
//! design documents; no angelo source code was copied or translated. The measurements are NeoBlender's own:
//! [`crate::measure_between`] / [`measure_bounds`], [`crate::check_objects`], and the camera projection of lint's framing.

use crate::check::{analyze_mesh, check_frame_objects, CheckOptions};
#[cfg(test)]
use crate::kinematics::evaluate_frame;
use crate::kinematics::{camera_at, FrameSampler};
use crate::measure::{measure_bounds, measure_surfaces, mesh_pose, MeasuredSurface};
use neoblender_ir::{
    fmt_len, unit_suffix, Aabb, Anchor, EvaluatedFrame, ExpectReport, ExpectResult, ExpectSpec, Expectation, Mat4,
    MeshAnalysis, PairMeasure, PairRelation, RelationAxis, Scene, Units, Vec3,
};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

mod relations;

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
    verify_scheduled(scene, exps, frame.unwrap_or(scene.timeline.start_frame as f64), None)
}

/// Reuse the requested pose. A statement's own frame still takes precedence.
pub fn verify_expectations_at(scene: &Scene, exps: &[Expectation], ev: &EvaluatedFrame) -> ExpectReport {
    verify_scheduled(scene, exps, ev.frame, Some(ev))
}

fn verify_scheduled(
    scene: &Scene,
    exps: &[Expectation],
    default: f64,
    selected: Option<&EvaluatedFrame>,
) -> ExpectReport {
    let frame = |i: usize| exps[i].frame.unwrap_or(default);
    let mut analyses = HashMap::new();
    // Group by frame so we only keep one additional pose and its query
    // cache alive, even for thousands of interleaved checks. Preserve the
    // original declaration order in the report and within each group.
    let mut order: Vec<usize> = (0..exps.len()).collect();
    if (1..exps.len()).any(|i| frame(i) != frame(0)) {
        order.sort_unstable_by_key(|&i| (frame(i).to_bits(), i));
    }
    let mut results: Vec<_> = (0..exps.len()).map(|_| None).collect();
    let mut sampler = FrameSampler::new(scene);
    for group in order.chunk_by(|&i, &j| frame(i) == frame(j)) {
        let f = frame(group[0]);
        let ev = selected.filter(|ev| ev.frame == f).unwrap_or_else(|| sampler.sample(f));
        let cx = Ctx {
            scene,
            ev,
            units: scene.units,
        };
        let mut queries = Measurements::new(group.len() > 1);
        for &i in group {
            results[i] = Some(cx.verify(&exps[i], &mut analyses, &mut queries));
        }
    }
    let results: Vec<_> = results.into_iter().map(Option::unwrap).collect();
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

/// Only the worst observation is reported. Keep the first on a tie and
/// count every member without retaining a Cartesian product of strings.
#[derive(Default)]
struct Observations {
    checked: usize,
    failed: usize,
    worst: Option<(Vec<String>, Verdict)>,
}

impl Observations {
    fn record(&mut self, ids: &[&str], verdict: Verdict) {
        self.checked += 1;
        self.failed += usize::from(!verdict.pass);
        if self
            .worst
            .as_ref()
            .is_none_or(|(_, w)| (!verdict.pass, verdict.dev) > (!w.pass, w.dev))
        {
            self.worst = Some((ids.iter().map(|id| id.to_string()).collect(), verdict));
        }
    }
}

type Members = Result<Observations, String>;

/// Valid only inside one verification of an immutable scene. Ordered
/// pairs preserve the original closest-point witness for reversed queries.
struct Measurements<'s> {
    remaining: usize,
    meshes: HashMap<(u64, &'s str), Rc<MeasuredSurface>>,
    pairs: HashMap<(u64, &'s str, &'s str), PairMeasure>,
    reuse_pairs: bool,
}

impl<'s> Measurements<'s> {
    fn new(reuse_pairs: bool) -> Self {
        Self {
            remaining: 32 << 20,
            meshes: HashMap::new(),
            pairs: HashMap::new(),
            reuse_pairs,
        }
    }

    fn surface(&mut self, cx: &Ctx<'s, '_>, id: &'s str, keep: bool) -> Result<Rc<MeasuredSurface>, String> {
        let key = (cx.ev.frame.to_bits(), id);
        if let Some(hit) = self.meshes.get(&key) {
            return Ok(hit.clone());
        }
        let surface = Rc::new(MeasuredSurface::new(cx.scene, cx.ev, id)?);
        let cost = surface.bytes();
        if keep && cost <= self.remaining && self.meshes.len() < 8192 {
            self.remaining -= cost;
            self.meshes.insert(key, surface.clone());
        }
        Ok(surface)
    }

    fn verdict(
        &mut self,
        cx: &Ctx<'s, '_>,
        a: &'s str,
        b: &'s str,
        keep: [bool; 2],
        judge: &impl Fn(&str, &str, &PairMeasure) -> Verdict,
    ) -> Result<Verdict, String> {
        let key = (cx.ev.frame.to_bits(), a, b);
        if let Some(m) = self.pairs.get(&key) {
            return Ok(judge(a, b, m));
        }
        let left = self.surface(cx, a, keep[0])?;
        let right = self.surface(cx, b, keep[1])?;
        let m = measure_surfaces(a, b, &left, &right)?;
        let v = judge(a, b, &m);
        if self.reuse_pairs && self.pairs.len() < 4096 && a.len() + b.len() <= 512 {
            self.pairs.insert(key, m);
        }
        Ok(v)
    }
}

/// In an apart or minimum-gap check a successful pair with a larger
/// gap cannot replace the worst result. Never approximate a reported
/// distance, a failed count or a closest point.
struct Minimum {
    pass_above: f64,
    offset: f64,
}

impl Minimum {
    fn can_omit(&self, a: &Aabb, b: &Aabb, worst: &Verdict) -> bool {
        let lower = a.signed_distance(b);
        let threshold = if worst.pass {
            self.pass_above.max(self.offset - worst.dev)
        } else {
            self.pass_above
        };
        if lower <= threshold.max(0.) {
            return false;
        }
        let bb = a.merge(b);
        // measure_between treats tiny separations as touching. Also keep
        // the full test around ties and large world-space translations.
        let margin = bb.diagonal() * 1e-7 + 1e-12 * (bb.min.length() + bb.max.length());
        lower > threshold.max(0.) + margin
    }
}

struct Ctx<'s, 'f> {
    scene: &'s Scene,
    ev: &'f EvaluatedFrame,
    units: Units,
}

fn v3(p: [f64; 3]) -> String {
    format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2])
}

const AXES: [&str; 3] = ["x", "y", "z"];

impl<'s> Ctx<'s, '_> {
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
    fn resolve(&self, subject: &str) -> Result<Vec<&'s str>, String> {
        let scene = self.scene;
        if subject.contains('*') {
            let ids: Vec<&str> = scene
                .objects
                .values()
                .filter(|o| o.visible && scene.meshes.contains_key(&o.mesh_id) && pattern_matches(subject, &o.id))
                .map(|o| o.id.as_str())
                .collect();
            if ids.is_empty() {
                Err(format!("no visible object matches '{subject}'"))
            } else {
                Ok(ids)
            }
        } else if let Some((name, _)) = scene.objects.get_key_value(subject) {
            Ok(vec![name.as_str()])
        } else {
            Err(format!("no object '{subject}'"))
        }
    }

    /// Every pair of different objects the two subjects stand for, in
    /// scene order. Missing geometry yields the same diagnostic as measure.
    fn pairs(
        &self,
        a: &str,
        b: &str,
        queries: &mut Measurements<'s>,
        minimum: Option<Minimum>,
        judge: impl Fn(&str, &str, &PairMeasure) -> Verdict,
    ) -> Members {
        let (ia, ib) = (self.resolve(a)?, self.resolve(b)?);
        let mut out = Observations::default();
        // In a one-to-many check retain the common object. Each member
        // on the other side is needed only once, and repeated declarations
        // can reuse the exact pair result without pinning all its geometry.
        let keep = [ia.len() == 1 || ib.len() > 1, ib.len() == 1 || ia.len() > 1];
        let many = minimum.is_some() && ia.len().saturating_mul(ib.len()) >= 4;
        let bounds = |id: &str| -> Option<&Aabb> {
            if !many {
                return None;
            }
            let object = self.scene.objects.get(id)?;
            let mesh = self.scene.meshes.get(&object.mesh_id)?;
            if mesh.indices.is_empty() || !mesh.skin_joints.is_empty() {
                return None;
            }
            self.ev.object_aabb.get(id)
        };
        let right: Vec<_> = ib.into_iter().map(|y| (y, bounds(y))).collect();
        for x in ia {
            let left = bounds(x);
            for &(y, bb) in &right {
                if y == x {
                    continue;
                }
                if let (Some(rule), Some(a), Some(b), Some((_, worst))) = (&minimum, left, bb, &out.worst) {
                    if rule.can_omit(a, b, worst) {
                        out.checked += 1;
                        continue;
                    }
                }
                let v = queries
                    .verdict(self, x, y, keep, &judge)
                    .unwrap_or_else(Verdict::broken);
                out.record(&[x, y], v);
            }
        }
        Ok(out)
    }

    fn singles(&self, a: &str, mut judge: impl FnMut(&str) -> Verdict) -> Members {
        let mut out = Observations::default();
        for id in self.resolve(a)? {
            out.record(&[id], judge(id));
        }
        Ok(out)
    }

    fn verify(
        &self,
        e: &Expectation,
        analyses: &mut HashMap<String, MeshAnalysis>,
        queries: &mut Measurements<'s>,
    ) -> ExpectResult {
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
                self.pairs(a, b, queries, None, |x, y, m| self.touch(x, y, m, tol))
            }
            ExpectSpec::Gap { a, b, min, max, tol } => {
                let tol = self.tol(*tol);
                let (lo, hi) = (min.unwrap_or(0.0), max.unwrap_or(f64::INFINITY));
                res.want = match max {
                    Some(hi) => format!("gap {}..{}", self.len(lo), self.len(*hi)),
                    None => format!("gap >= {}", self.len(lo)),
                } + &format!(" +- {}", self.len(tol));
                self.pairs(
                    a,
                    b,
                    queries,
                    max.is_none().then_some(Minimum {
                        pass_above: lo - tol,
                        offset: lo,
                    }),
                    |x, y, m| self.gap(x, y, m, lo, hi, tol),
                )
            }
            ExpectSpec::Apart { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("apart: gap > {}", self.len(tol));
                self.pairs(
                    a,
                    b,
                    queries,
                    Some(Minimum {
                        pass_above: tol,
                        offset: 0.,
                    }),
                    |x, y, m| self.apart(x, y, m, tol),
                )
            }
            ExpectSpec::Inside { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("inside {b} (its solid, or its bounds without crossing it)");
                self.pairs(a, b, queries, None, |x, y, m| self.inside(x, y, m, tol))
            }
            ExpectSpec::Offset {
                a,
                b,
                axis,
                anchor,
                reference,
                min,
                max,
                tol,
            } => {
                let tol = self.tol(*tol);
                let range = match (min, max) {
                    (Some(lo), Some(hi)) => format!("{}..{}", self.len(*lo), self.len(*hi)),
                    (Some(lo), None) => format!(">= {}", self.len(*lo)),
                    (None, Some(hi)) => format!("<= {}", self.len(*hi)),
                    _ => {
                        res.observed = "offset needs at least one bound".into();
                        return res;
                    }
                };
                let axis = relations::index(*axis);
                res.want = format!(
                    "{} of {a} minus {} of {b} on {} {range} +- {}",
                    anchor.name(),
                    reference.name(),
                    AXES[axis],
                    self.len(tol)
                );
                self.offset(
                    a,
                    b,
                    axis,
                    [*anchor, *reference],
                    [min.unwrap_or(f64::NEG_INFINITY), max.unwrap_or(f64::INFINITY)],
                    tol,
                )
            }
            ExpectSpec::Supported { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("{a} on top of {b} within {}", self.len(tol));
                self.pairs(a, b, queries, None, |x, y, m| self.supported(x, y, m, tol))
            }
            ExpectSpec::Connected { a, b, tol } => {
                let tol = self.tol(*tol);
                res.want = format!("solids connected within {}", self.len(tol));
                self.pairs(a, b, queries, None, |x, y, m| self.connected(x, y, m, tol))
            }
            ExpectSpec::Straight {
                a,
                b,
                c,
                plane_normal,
                anchor,
                tol,
            } => {
                let tol = self.tol(*tol);
                let plane = match plane_normal {
                    None => "3D",
                    Some(RelationAxis::X) => "yz",
                    Some(RelationAxis::Y) => "xz",
                    Some(RelationAxis::Z) => "xy",
                };
                res.want = format!(
                    "{b} on {a}–{c} segment ({}, {plane}) within {}",
                    anchor.name(),
                    self.len(tol)
                );
                self.straight([a, b, c], *plane_normal, *anchor, tol)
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
        let p = match self.anchor_point(id, anchor) {
            Ok(p) => p,
            Err(e) => return Verdict::broken(e),
        };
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
        let pose = neoblender_ir::MeshPose::at_frame(self.scene, self.ev, obj, mesh);
        let posed;
        let an = if pose.skinned() {
            posed = analyze_mesh(&pose.surface());
            &posed
        } else {
            analyses
                .entry(obj.mesh_id.clone())
                .or_insert_with(|| analyze_mesh(mesh))
        };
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
        let rep = check_frame_objects(self.scene, self.ev, &opts, |o| {
            ids.as_ref().is_none_or(|v| v.contains(&o.id.as_str()))
        });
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
        let pose = match mesh_pose(self.scene, self.ev, id) {
            Ok(m) => m,
            Err(e) => return Verdict::broken(e),
        };
        let mesh = pose.source();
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
        for p in pose.vertices() {
            match vp.project_point(p) {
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
    res.checked = members.checked;
    res.failed = members.failed;
    res.pass = res.checked > 0 && res.failed == 0;
    let Some((names, v)) = members.worst else {
        res.observed = "nothing to check (the subjects are the same object)".to_string();
        return;
    };
    res.observed = if res.checked > 1 {
        res.worst = names;
        format!("{}: {}", res.worst.join("~"), v.observed)
    } else {
        v.observed
    };
    res.measured = v.measured;
    res.hint = v.hint;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::tests::{moved, scene_of};
    use crate::primitives::make_box;
    use neoblender_ir::{AnimChannel, AnimTrack, AutoFrameSpec, Camera, Easing, Keyframe, Transform};

    #[test]
    fn minimum_bounds_match_exhaustive_pairs_including_failures_ties_and_empty_meshes() {
        use crate::primitives::make_sphere;
        let mut empty = make_box(1., 1., 1.);
        empty.indices.clear();
        let mut scene = scene_of(vec![
            ("a0", make_box(1., 1., 1.), Transform::IDENTITY),
            ("a1", make_sphere(0.5, 12, 6), moved(0., 3., 0.)),
            ("b0", make_box(1., 1., 1.), moved(2., 0., 0.)),
            ("b1", make_box(1., 1., 1.), moved(-2., 0., 0.)),
            ("b2", make_sphere(0.5, 12, 6), moved(2.1, 3., 0.)),
            ("b3", make_box(1., 1., 1.), moved(1e6, 0., 0.)),
            ("b4", empty, moved(2e6, 0., 0.)),
        ]);
        for x in [3., 1.9, 1.00000001, 0.9, 0.] {
            scene.objects.get_mut("b2").unwrap().transform = moved(x, 3., 0.);
            let ev = evaluate_frame(&scene, 0.);
            let cx = Ctx {
                scene: &scene,
                ev: &ev,
                units: scene.units,
            };
            for min in [None, Some(-0.1), Some(0.), Some(1.), Some(1.1)] {
                for tol in [0., 0.1, 1.] {
                    let run = |fast: bool| {
                        let mut cache = Measurements::new(true);
                        let rule = fast.then_some(Minimum {
                            pass_above: min.map_or(tol, |v| v - tol),
                            offset: min.unwrap_or(0.),
                        });
                        let obs = cx
                            .pairs("a*", "b*", &mut cache, rule, |a, b, m| {
                                if let Some(lo) = min {
                                    cx.gap(a, b, m, lo, f64::INFINITY, tol)
                                } else {
                                    cx.apart(a, b, m, tol)
                                }
                            })
                            .unwrap();
                        let calls = cache.pairs.len();
                        let (names, v) = obs.worst.unwrap();
                        ((obs.checked, obs.failed, names, v.observed, v.measured, v.hint), calls)
                    };
                    let (full, n) = run(false);
                    let (fast, k) = run(true);
                    assert_eq!(fast, full);
                    assert_eq!(fast.0, 10);
                    assert!(k < n, "{k} {n}");
                }
            }
        }
    }

    #[test]
    fn measured_geometry_is_scoped_to_a_frame_and_pair_order() {
        let scene = scene_of(vec![
            ("plate", make_box(1., 1., 1.), Transform::IDENTITY),
            ("cap", make_box(1., 1., 1.), moved(0., 0., 1.)),
        ]);
        let mut queries = Measurements::new(true);
        for (frame, z, touching) in [(0., 1., true), (7., 2., false), (0., 1., true)] {
            let mut ev = evaluate_frame(&scene, frame);
            ev.object_world
                .insert("cap".into(), Mat4::from_translation(Vec3::new(0., 0., z)));
            let cx = Ctx {
                scene: &scene,
                ev: &ev,
                units: scene.units,
            };
            for (a, b) in [("plate", "cap"), ("cap", "plate")] {
                let v = queries
                    .verdict(&cx, a, b, [true, true], &|a, b, m| cx.touch(a, b, m, 0.))
                    .unwrap();
                assert_eq!(v.pass, touching);
                let m = &queries.pairs[&(frame.to_bits(), a, b)];
                assert_eq!((m.a.as_str(), m.b.as_str()), (a, b));
                assert_eq!(m.distance, z - 1.);
            }
        }
        assert_eq!(queries.meshes.len(), 4);
        assert_eq!(queries.pairs.len(), 4);
    }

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
