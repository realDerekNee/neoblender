//! Declared expected results: `expect(kind, ...)` in the DSL states what a script means to build (a fit, a
//! clearance, a size from the brief, a part in frame), and the engine verifies it once the whole script is built.
//! The verification lives in `neoblender_kernel::expect`; this module holds the declarations and the report.
//!
//! The design follows the declared "expected checks" of angelo (Call Me Sensei / Hyperbond Studio Pte. Ltd.,
//! GPL-3.0-or-later): the agent states typed checks next to its edit, the host verifies them, a failed check
//! reports what it observed instead of a bare `false`, and only checks that were stated certify intent (nothing
//! passes by default). Only that design was borrowed, from angelo's public design documents; no angelo source code
//! was copied or translated.

use crate::check::{unit_suffix, CheckProfile};
use crate::scene::Units;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What an expectation checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectKind {
    Touch,
    Gap,
    Apart,
    Inside,
    Size,
    Pos,
    Watertight,
    Check,
    InFrame,
    Count,
    Material,
    Offset,
    Supported,
    Connected,
    Straight,
}

impl ExpectKind {
    /// Every kind, as written in `expect("...")`.
    pub const NAMES: &'static [&'static str] = &[
        "touch",
        "gap",
        "apart",
        "inside",
        "size",
        "pos",
        "watertight",
        "check",
        "in_frame",
        "count",
        "material",
        "offset",
        "supported",
        "connected",
        "straight",
    ];

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "touch" => Self::Touch,
            "gap" => Self::Gap,
            "apart" => Self::Apart,
            "inside" => Self::Inside,
            "size" => Self::Size,
            "pos" => Self::Pos,
            "watertight" => Self::Watertight,
            "check" => Self::Check,
            "in_frame" => Self::InFrame,
            "count" => Self::Count,
            "material" => Self::Material,
            "straight" => Self::Straight,
            "connected" => Self::Connected,
            "supported" => Self::Supported,
            "offset" => Self::Offset,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Touch => "touch",
            Self::Gap => "gap",
            Self::Apart => "apart",
            Self::Inside => "inside",
            Self::Size => "size",
            Self::Pos => "pos",
            Self::Watertight => "watertight",
            Self::Check => "check",
            Self::InFrame => "in_frame",
            Self::Count => "count",
            Self::Material => "material",
            Self::Straight => "straight",
            Self::Connected => "connected",
            Self::Supported => "supported",
            Self::Offset => "offset",
        }
    }
}

/// Axis in world space for a relative placement or the normal of a projection plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationAxis {
    X,
    Y,
    Z,
}

/// A point of an object's world bounds or its posed local origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Anchor {
    #[default]
    Center,
    /// Bottom-center (NeoBlender's object pivot).
    Bottom,
    /// Top-center.
    Top,
    /// Local zero transformed by the object hierarchy. Also works with empty nodes.
    Origin,
}

impl Anchor {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "center" | "centre" => Self::Center,
            "bottom" => Self::Bottom,
            "top" => Self::Top,
            "origin" => Self::Origin,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Center => "center",
            Self::Bottom => "bottom",
            Self::Top => "top",
            Self::Origin => "origin",
        }
    }
}

/// One declared check. Objects are ids or patterns with `*` (every visible object matching, each must pass).
/// Lengths are in scene units; `tol: None` is the default tolerance (0.1 mm in scene units).
#[derive(Debug, Clone, PartialEq)]
pub enum ExpectSpec {
    /// Surfaces meet: closest distance and overlap depth both within `tol`.
    Touch { a: String, b: String, tol: Option<f64> },
    /// Signed clearance (negative = overlap depth) within `min..max`; `min` defaults to 0 (no overlap).
    Gap {
        a: String,
        b: String,
        min: Option<f64>,
        max: Option<f64>,
        tol: Option<f64>,
    },
    /// No contact: closest distance more than `tol`.
    Apart { a: String, b: String, tol: Option<f64> },
    /// `a` inside `b`'s solid, or within `b`'s bounds without crossing its surface (a cavity, a container).
    Inside { a: String, b: String, tol: Option<f64> },
    /// Signed distance along a world axis from b's reference point to a's anchor.
    Offset {
        a: String,
        b: String,
        axis: RelationAxis,
        anchor: Anchor,
        reference: Anchor,
        min: Option<f64>,
        max: Option<f64>,
        tol: Option<f64>,
    },
    /// Horizontal support: a rests on the top of b.
    Supported { a: String, b: String, tol: Option<f64> },
    /// Solid parts meeting or overlapping, allowing an insertion joint.
    Connected { a: String, b: String, tol: Option<f64> },
    /// b lies on segment a-c, optionally ignoring depth along the plane normal.
    Straight {
        a: String,
        b: String,
        c: String,
        plane_normal: Option<RelationAxis>,
        anchor: Anchor,
        tol: Option<f64>,
    },
    /// World bounding-box size per axis.
    Size {
        a: String,
        want: [Option<f64>; 3],
        tol: Option<f64>,
    },
    /// Position of a bounding-box anchor per axis.
    Pos {
        a: String,
        want: [Option<f64>; 3],
        anchor: Anchor,
        tol: Option<f64>,
    },
    /// Closed two-manifold mesh with consistent winding.
    Watertight { a: String },
    /// No ERROR from the export check (`neoblender check`) of `a` (or the whole scene).
    Check { a: Option<String>, profile: CheckProfile },
    /// Every vertex of `a` inside the frame of camera `cam` (default: the active camera).
    InFrame {
        a: String,
        cam: Option<String>,
        aspect: f64,
    },
    /// Number of visible objects, optionally matching a pattern and / or carrying a tag.
    Count {
        n: usize,
        pattern: Option<String>,
        tag: Option<String>,
    },
    /// The object's material (a preset name also matches its customised copies, e.g. `checker_1`).
    Material { a: String, name: String },
}

/// An `expect(...)` statement as recorded during evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Expectation {
    /// Script line of the `expect(...)` call.
    pub line: usize,
    /// Frame to verify at (`None`: the timeline start, or the frame the caller asks for).
    pub frame: Option<f64>,
    pub spec: ExpectSpec,
}

impl Expectation {
    pub fn kind(&self) -> ExpectKind {
        match &self.spec {
            ExpectSpec::Touch { .. } => ExpectKind::Touch,
            ExpectSpec::Gap { .. } => ExpectKind::Gap,
            ExpectSpec::Apart { .. } => ExpectKind::Apart,
            ExpectSpec::Inside { .. } => ExpectKind::Inside,
            ExpectSpec::Size { .. } => ExpectKind::Size,
            ExpectSpec::Pos { .. } => ExpectKind::Pos,
            ExpectSpec::Watertight { .. } => ExpectKind::Watertight,
            ExpectSpec::Check { .. } => ExpectKind::Check,
            ExpectSpec::InFrame { .. } => ExpectKind::InFrame,
            ExpectSpec::Count { .. } => ExpectKind::Count,
            ExpectSpec::Material { .. } => ExpectKind::Material,
            ExpectSpec::Straight { .. } => ExpectKind::Straight,
            ExpectSpec::Connected { .. } => ExpectKind::Connected,
            ExpectSpec::Supported { .. } => ExpectKind::Supported,
            ExpectSpec::Offset { .. } => ExpectKind::Offset,
        }
    }

    /// The object ids / patterns it names, in order (a count's pattern included).
    pub fn subjects(&self) -> Vec<&str> {
        match &self.spec {
            ExpectSpec::Touch { a, b, .. }
            | ExpectSpec::Gap { a, b, .. }
            | ExpectSpec::Apart { a, b, .. }
            | ExpectSpec::Inside { a, b, .. }
            | ExpectSpec::Supported { a, b, .. }
            | ExpectSpec::Connected { a, b, .. }
            | ExpectSpec::Offset { a, b, .. } => vec![a, b],
            ExpectSpec::Straight { a, b, c, .. } => vec![a, b, c],
            ExpectSpec::Size { a, .. }
            | ExpectSpec::Pos { a, .. }
            | ExpectSpec::Watertight { a }
            | ExpectSpec::InFrame { a, .. }
            | ExpectSpec::Material { a, .. } => vec![a],
            ExpectSpec::Check { a, .. } => a.iter().map(|s| s.as_str()).collect(),
            ExpectSpec::Count { pattern, .. } => pattern.iter().map(|s| s.as_str()).collect(),
        }
    }

    /// The same check (the line aside): declaring it again replaces the earlier one.
    pub fn same_check(&self, other: &Self) -> bool {
        self.frame == other.frame && self.spec == other.spec
    }
}

/// The verdict on one `expect(...)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectResult {
    pub line: usize,
    pub kind: ExpectKind,
    /// Objects / patterns as declared.
    pub subjects: Vec<String>,
    pub pass: bool,
    /// What was found (lengths in scene units, small metre values in mm).
    pub observed: String,
    /// What was declared.
    pub want: String,
    /// The numbers behind `observed`: lengths in scene units, counts and frame coordinates as plain numbers.
    pub measured: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Objects (or object pairs) checked; a pattern can match several and every one must pass.
    pub checked: usize,
    pub failed: usize,
    /// The object (pair) `observed` describes when several were checked: a failing one, else the closest to
    /// failing.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub worst: Vec<String>,
    pub frame: f64,
}

impl ExpectResult {
    /// `EXPECT FAIL[a~b] L12 touch: ... (want ...)`.
    pub fn to_compact_text(&self) -> String {
        let several = if self.checked > 1 {
            if self.pass {
                format!("; all {} pass", self.checked)
            } else {
                format!("; {} of {} fail", self.failed, self.checked)
            }
        } else {
            String::new()
        };
        let hint = match (&self.hint, self.pass) {
            (Some(h), false) => format!(" | hint: {h}"),
            _ => String::new(),
        };
        format!(
            "EXPECT {}[{}] L{} {}: {} (want {}){several}{hint}",
            if self.pass { "ok" } else { "FAIL" },
            if self.subjects.is_empty() {
                "scene".to_string()
            } else {
                self.subjects.join("~")
            },
            self.line,
            self.kind.name(),
            self.observed,
            self.want
        )
    }
}

/// Every declared expectation of a scene, verified.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectReport {
    pub units: Units,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub results: Vec<ExpectResult>,
}

impl ExpectReport {
    pub fn all_passed(&self) -> bool {
        self.failed == 0
    }

    /// Failing expectations, one line each, then a totals line (`EXPECT: all 4 passed` when nothing failed).
    pub fn to_compact_text(&self) -> String {
        self.text(false)
    }

    /// Every expectation (`EXPECT ok[...]` and `EXPECT FAIL[...]`), then the totals line.
    pub fn to_full_text(&self) -> String {
        self.text(true)
    }

    fn text(&self, all: bool) -> String {
        let multiple_frames = self.results.windows(2).any(|r| r[0].frame != r[1].frame);
        let mut lines: Vec<String> = self
            .results
            .iter()
            .filter(|r| all || !r.pass)
            .map(|r| {
                let s = r.to_compact_text();
                if multiple_frames {
                    format!("{s} [frame {}]", r.frame)
                } else {
                    s
                }
            })
            .collect();
        lines.push(if self.failed == 0 {
            format!("EXPECT: all {} passed", self.total)
        } else {
            format!("EXPECT: {} of {} failed", self.failed, self.total)
        });
        lines.join("\n")
    }
}

/// A length for expectation text: scene units, except that metre values under 0.1 show in mm (`4.30 mm`).
pub fn fmt_len(v: f64, units: Units) -> String {
    let (x, u) = match units {
        Units::Meters if v.abs() < 0.1 => (v * 1000.0, "mm"),
        _ => (v, unit_suffix(units)),
    };
    if !x.is_finite() {
        return format!("{x} {u}");
    }
    let prec = if x == 0.0 || x.abs() >= 0.01 {
        if u == "mm" {
            2
        } else {
            4
        }
    } else {
        6
    };
    format!("{x:.prec$} {u}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_read_in_scene_units() {
        assert_eq!(fmt_len(0.0043, Units::Meters), "4.30 mm");
        assert_eq!(fmt_len(1.2, Units::Meters), "1.2000 m");
        assert_eq!(fmt_len(4.3, Units::Millimeters), "4.30 mm");
        assert_eq!(fmt_len(0.43, Units::Centimeters), "0.4300 cm");
        assert_eq!(fmt_len(0.0, Units::Inches), "0.0000 in");
        assert_eq!(fmt_len(0.000_001, Units::Meters), "0.001000 mm");
    }

    #[test]
    fn kinds_round_trip() {
        for &n in ExpectKind::NAMES {
            assert_eq!(ExpectKind::parse(n).unwrap().name(), n);
        }
        assert!(ExpectKind::parse("tuoch").is_none());
        assert_eq!(Anchor::parse("Bottom"), Some(Anchor::Bottom));
    }
}
