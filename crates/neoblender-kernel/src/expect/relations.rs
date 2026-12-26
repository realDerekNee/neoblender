//! Relative constraints use each sampled pose. No scene names or assumptions
//! about which horizontal direction points towards a particular building.
use super::*;

pub(super) fn index(axis: RelationAxis) -> usize {
    match axis {
        RelationAxis::X => 0,
        RelationAxis::Y => 1,
        RelationAxis::Z => 2,
    }
}

impl Ctx<'_, '_> {
    pub(super) fn anchor_point(&self, id: &str, anchor: Anchor) -> Result<[f64; 3], String> {
        if anchor == Anchor::Origin {
            return self
                .ev
                .object_world
                .get(id)
                .map(|world| world.transform_point(Vec3::ZERO).to_array())
                .filter(|point| point.iter().all(|v| v.is_finite()))
                .ok_or_else(|| format!("no finite world origin for '{id}'"));
        }
        let b = measure_bounds(self.scene, self.ev, id)?;
        let mut p = b.center;
        if anchor == Anchor::Bottom {
            p[2] = b.min[2];
        } else if anchor == Anchor::Top {
            p[2] = b.max[2];
        }
        Ok(p)
    }

    pub(super) fn offset(
        &self,
        a: &str,
        b: &str,
        axis: usize,
        [anchor, reference]: [Anchor; 2],
        [lo, hi]: [f64; 2],
        tol: f64,
    ) -> Members {
        let mut out = Observations::default();
        // Compute each member's point once, including for patterns.
        let right = self
            .resolve(b)?
            .into_iter()
            .map(|id| Ok((id, self.anchor_point(id, reference)?[axis])))
            .collect::<Result<Vec<_>, String>>()?;
        for x in self.resolve(a)? {
            let p = self.anchor_point(x, anchor)?[axis];
            for &(y, q) in &right {
                if x == y {
                    continue;
                }
                let distance = p - q;
                let deviation = (lo - distance).max(distance - hi);
                let axis_name = AXES[axis];
                let verdict = Verdict::new(
                    distance.is_finite() && deviation <= tol,
                    format!("signed {axis_name} offset {}", self.len(distance)),
                )
                .with("offset", distance)
                .with("a", p)
                .with("b", q)
                .dev(deviation);
                let verdict = if verdict.pass {
                    verdict
                } else {
                    let sign = if distance < lo { "+" } else { "-" };
                    verdict.hint(format!(
                        "Move {x} by {} along {sign}{axis_name} relative to {y}",
                        self.len(deviation)
                    ))
                };
                out.record(&[x, y], verdict);
            }
        }
        Ok(out)
    }

    /// A flat support has its top at the load's bottom. Exact pair distance
    /// also rules out the empty space over a cutout or between separate legs.
    pub(super) fn supported(&self, a: &str, b: &str, m: &PairMeasure, tol: f64) -> Verdict {
        let bounds = |id: &str| measure_bounds(self.scene, self.ev, id);
        let (load, base) = match (bounds(a), bounds(b)) {
            (Ok(load), Ok(base)) => (load, base),
            (Err(e), _) | (_, Err(e)) => return Verdict::broken(e),
        };
        let dz = load.min[2] - base.max[2];
        let overlap = |k: usize| load.max[k].min(base.max[k]) - load.min[k].max(base.min[k]);
        let width = overlap(0);
        let depth = overlap(1);
        let v = if width <= 0. || depth <= 0. {
            Verdict::new(false, "no overlapping footprint")
                .dev(f64::INFINITY)
                .hint(format!("Align {a} over {b} in x and y"))
        } else if dz.abs() > tol {
            let direction = if dz > 0. { "Lower" } else { "Raise" };
            Verdict::new(false, format!("bottom minus support top {}", self.len(dz)))
                .dev(dz.abs())
                .hint(format!("{direction} {a} by {} to meet {b}", self.len(dz.abs())))
        } else {
            self.touch(a, b, m, tol)
        };
        v.with("vertical_gap", dz)
            .with("x_overlap", width)
            .with("y_overlap", depth)
    }

    pub(super) fn connected(&self, a: &str, b: &str, m: &PairMeasure, tol: f64) -> Verdict {
        match m.relation {
            PairRelation::Disjoint | PairRelation::Touching => self.touch(a, b, m, tol),
            PairRelation::Intersecting => Verdict::new(true, "surfaces intersect").with("distance", 0.),
            PairRelation::AInsideB | PairRelation::BInsideA => {
                Verdict::new(true, "solids overlap by containment").with("distance", 0.)
            }
        }
    }

    pub(super) fn straight(&self, ids: [&str; 3], normal: Option<RelationAxis>, anchor: Anchor, tol: f64) -> Members {
        let point = |id: &str| -> Result<Vec3, String> {
            if !self.scene.objects.contains_key(id) {
                return Err(format!("no object '{id}'"));
            }
            let mut p = self.anchor_point(id, anchor)?;
            if let Some(n) = normal {
                p[index(n)] = 0.;
            }
            Ok(Vec3::from_array(p))
        };
        let [left, middle, right] = ids;
        let a = point(left)?;
        let b = point(middle)?;
        let c = point(right)?;
        let ac = c - a;
        let len = ac.length_sq();
        if len <= 0. || !len.is_finite() {
            return Err(format!(
                "'{left}' and '{right}' need distinct endpoints in the selected plane"
            ));
        }
        let t = (b - a).dot(ac) / len;
        let nearest = a + ac * t.clamp(0., 1.);
        let d = (b - nearest).length();
        let mut v = Verdict::new(d <= tol, format!("{} from the segment at t={t:.4}", self.len(d)))
            .with("distance", d)
            .with("t", t)
            .dev(d);
        if !v.pass {
            v = v.hint(format!(
                "Move {middle} toward the segment joining {left} and {right}. Keep them on the same pivot."
            ));
        }
        let mut result = Observations::default();
        result.record(&ids, v);
        Ok(result)
    }
}
