//! Display transforms matching Blender's color management, so NeoBlender PNGs look like Blender renders.
//!
//! * `AgX` (Blender's default view): exact when Blender's own `AgX_Base_sRGB.cube` can be found on this
//!   machine (Blender.app, a `bpy` wheel next to the binary, or `HB_AGX_LUT`); the LUT is read at run
//!   time and cached as raw floats, never redistributed. Without it, a published analytic AgX fit is used.
//! * `Standard`: plain sRGB OETF.
//!
//! Pipeline for AgX (Blender 5.x "AgX Base Rec.1886" view on an sRGB display):
//!   linear Rec.709 -> FilmLight E-Gamut -> log2 allocation [-12.47393, +12.526069] -> 57^3 LUT (tetrahedral)
//!   -> Rec.1886 decode (x^2.4) -> sRGB piecewise encode.

use crate::image::{linear_to_srgb as srgb_oetf, linear_to_srgb_u8};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewTransform {
    AgX,
    /// AgX with the "punchy" look: more contrast and saturation on AgX's display-encoded output (CDL power 1.35,
    /// saturation 1.4, the look of the widely used AgX reference shaders), for product and advertising stills.
    AgXPunchy,
    Standard,
    AcesThree,
    Neutral,
    AgxThree,
    Reinhard,
    Cineon,
}

impl Default for ViewTransform {
    fn default() -> Self {
        ViewTransform::AgX
    }
}

impl ViewTransform {
    /// Canonical spelling used by the CLI and capture files.
    pub fn name(self) -> &'static str {
        match self {
            Self::AgX => "agx",
            Self::AgXPunchy => "agx-punchy",
            Self::Standard => "standard",
            Self::AcesThree => "aces-three",
            Self::Neutral => "neutral",
            Self::AgxThree => "agx-three",
            Self::Reinhard => "reinhard",
            Self::Cineon => "cineon",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "agx" => Some(Self::AgX),
            "agx-punchy" | "agx_punchy" | "punchy" => Some(Self::AgXPunchy),
            "standard" | "srgb" | "none" => Some(Self::Standard),
            "aces-three" => Some(Self::AcesThree),
            "neutral" => Some(Self::Neutral),
            "agx-three" => Some(Self::AgxThree),
            "reinhard" => Some(Self::Reinhard),
            "cineon" => Some(Self::Cineon),
            _ => None,
        }
    }
}

const LOG2_MIN: f32 = -12.47393;
const LOG2_MAX: f32 = 12.526_069;

// linear Rec.709 -> XYZ (D65) -> FilmLight E-Gamut, combined
const REC709_TO_EGAMUT: [[f32; 3]; 3] = [
    [0.559_460_08, 0.304_776_31, 0.135_812_97],
    [0.076_232_93, 0.787_953_62, 0.135_774_92],
    [0.065_537_14, 0.164_542_92, 0.769_741_78],
];

pub struct AgxLut {
    n: usize,
    data: Vec<[f32; 3]>, // index = (r * n + g) * n + b
}

static LUT: OnceLock<Option<AgxLut>> = OnceLock::new();

fn candidate_lut_paths() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = neoblender_ir::envvar::var("AGX_LUT") {
        v.push(PathBuf::from(p));
    }
    let rel = "datafiles/colormanagement/luts/AgX_Base_sRGB.cube";
    let mut roots: Vec<PathBuf> = Vec::new();
    for app in [
        "/Applications",
        "/Applications/Blender",
        &format!("{}/Applications", std::env::var("HOME").unwrap_or_default()),
    ] {
        if let Ok(rd) = std::fs::read_dir(app) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("Blender") && name.ends_with(".app") {
                    roots.push(e.path().join("Contents/Resources"));
                }
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        // <repo>/target/release/neoblender -> <repo>/.venv-bpy/lib/python3.*/site-packages/bpy
        for anc in exe.ancestors().skip(1).take(4) {
            let lib = anc.join(".venv-bpy/lib");
            if let Ok(rd) = std::fs::read_dir(&lib) {
                for e in rd.flatten() {
                    roots.push(e.path().join("site-packages/bpy"));
                }
            }
        }
    }
    for linux in ["/usr/share/blender", "/opt/blender"] {
        roots.push(PathBuf::from(linux));
    }
    // Windows installs: C:\Program Files\Blender Foundation\Blender 5.x\<version>\datafiles
    for var in ["ProgramFiles", "ProgramW6432"] {
        if let Some(pf) = std::env::var_os(var) {
            if let Ok(rd) = std::fs::read_dir(Path::new(&pf).join("Blender Foundation")) {
                roots.extend(rd.flatten().map(|e| e.path()));
            }
        }
    }
    // A Blender install the bridge is pointed at (Linux / Windows tarballs keep `<version>/datafiles` next to the
    // executable).
    for var in ["NEOBLENDER_BLENDER", "HYPERBLEND_BLENDER"] {
        if let Some(dir) = std::env::var_os(var).and_then(|b| PathBuf::from(b).parent().map(Path::to_path_buf)) {
            roots.push(dir);
        }
    }
    for r in roots {
        if let Ok(rd) = std::fs::read_dir(&r) {
            let mut vers: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.join(rel).is_file())
                .collect();
            vers.sort();
            for p in vers.into_iter().rev() {
                v.push(p.join(rel));
            }
        }
    }
    v
}

fn cache_path() -> Option<PathBuf> {
    Some(crate::cache_dir::neoblender_cache_dir().join("agx_base_srgb.f32"))
}

fn parse_cube(text: &str) -> Option<AgxLut> {
    let mut n = 0usize;
    let mut vals: Vec<[f32; 3]> = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(rest) = s.strip_prefix("LUT_3D_SIZE") {
            n = rest.trim().parse().ok()?;
            vals.reserve(n * n * n);
            continue;
        }
        let c = s.as_bytes()[0];
        if c.is_ascii_alphabetic() {
            continue;
        }
        let mut it = s.split_whitespace().map(|t| t.parse::<f32>());
        let (Some(Ok(r)), Some(Ok(g)), Some(Ok(b))) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        vals.push([r, g, b]);
    }
    if n < 2 || vals.len() != n * n * n {
        return None;
    }
    // .cube order: red fastest. Re-index to (r * n + g) * n + b.
    let mut data = vec![[0.0f32; 3]; n * n * n];
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                data[(r * n + g) * n + b] = vals[(b * n + g) * n + r];
            }
        }
    }
    Some(AgxLut { n, data })
}

fn load_lut() -> Option<AgxLut> {
    if neoblender_ir::envvar::var("AGX_ANALYTIC").is_ok() {
        return None;
    }
    if let Some(cp) = cache_path() {
        if let Ok(bytes) = std::fs::read(&cp) {
            if bytes.len() >= 4 {
                let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                if n >= 2 && bytes.len() == 4 + n * n * n * 12 {
                    let mut data = Vec::with_capacity(n * n * n);
                    for c in bytes[4..].chunks_exact(12) {
                        data.push([
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                            f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                        ]);
                    }
                    return Some(AgxLut { n, data });
                }
            }
        }
    }
    for p in candidate_lut_paths() {
        if let Ok(text) = std::fs::read_to_string(&p) {
            if let Some(lut) = parse_cube(&text) {
                if let Some(cp) = cache_path() {
                    let mut bytes = Vec::with_capacity(4 + lut.data.len() * 12);
                    bytes.extend_from_slice(&(lut.n as u32).to_le_bytes());
                    for v in &lut.data {
                        for c in v {
                            bytes.extend_from_slice(&c.to_le_bytes());
                        }
                    }
                    if let Some(parent) = cp.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let tmp = cp.with_extension("tmp");
                    if std::fs::write(&tmp, &bytes).is_ok() {
                        let _ = std::fs::rename(&tmp, &cp);
                    }
                }
                return Some(lut);
            }
        }
    }
    None
}

/// True when Blender's exact AgX LUT is in use (false = analytic fallback).
pub fn agx_is_exact() -> bool {
    LUT.get_or_init(load_lut).is_some()
}

#[cfg(target_os = "macos")]
pub(crate) fn agx_gpu_lut() -> Option<(u32, &'static [[f32; 3]], [[f32; 4]; 3], [f32; 4])> {
    let lut = LUT.get_or_init(load_lut).as_ref()?;
    Some((
        lut.n as u32,
        &lut.data,
        REC709_TO_EGAMUT.map(|x| [x[0], x[1], x[2], 0.]),
        [LOG2_MIN, LOG2_MAX, 0., 0.],
    ))
}

/// Blender's AgX Base sRGB LUT as loaded for [`display_encode`]: size `n` and `n^3` RGB entries indexed
/// `(r * n + g) * n + b` (GPU display transforms upload it).
#[allow(dead_code)]
pub(crate) fn agx_lut() -> Option<(usize, &'static [[f32; 3]])> {
    LUT.get_or_init(load_lut).as_ref().map(|l| (l.n, l.data.as_slice()))
}

/// Constants of the LUT path of [`display_encode`] (Rec.709 -> AgX log encoding), shared with GPU ports.
#[allow(dead_code)]
pub(crate) const AGX_LOG2_RANGE: (f32, f32) = (LOG2_MIN, LOG2_MAX);
#[allow(dead_code)]
pub(crate) const AGX_REC709_TO_EGAMUT: [[f32; 3]; 3] = REC709_TO_EGAMUT;

impl AgxLut {
    #[inline]
    fn at(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        self.data[(r * self.n + g) * self.n + b]
    }

    #[inline]
    fn tetra(&self, x: [f32; 3]) -> [f32; 3] {
        let m = (self.n - 1) as f32;
        let fx = x[0].clamp(0.0, 1.0) * m;
        let fy = x[1].clamp(0.0, 1.0) * m;
        let fz = x[2].clamp(0.0, 1.0) * m;
        let ix = (fx as usize).min(self.n - 2);
        let iy = (fy as usize).min(self.n - 2);
        let iz = (fz as usize).min(self.n - 2);
        let (r, g, b) = (fx - ix as f32, fy - iy as f32, fz - iz as f32);
        let c000 = self.at(ix, iy, iz);
        let c111 = self.at(ix + 1, iy + 1, iz + 1);
        let (w0, w1, w2, w3, c1, c2);
        if r >= g {
            if g >= b {
                w0 = 1.0 - r;
                w1 = r - g;
                w2 = g - b;
                w3 = b;
                c1 = self.at(ix + 1, iy, iz);
                c2 = self.at(ix + 1, iy + 1, iz);
            } else if r >= b {
                w0 = 1.0 - r;
                w1 = r - b;
                w2 = b - g;
                w3 = g;
                c1 = self.at(ix + 1, iy, iz);
                c2 = self.at(ix + 1, iy, iz + 1);
            } else {
                w0 = 1.0 - b;
                w1 = b - r;
                w2 = r - g;
                w3 = g;
                c1 = self.at(ix, iy, iz + 1);
                c2 = self.at(ix + 1, iy, iz + 1);
            }
        } else if b > g {
            w0 = 1.0 - b;
            w1 = b - g;
            w2 = g - r;
            w3 = r;
            c1 = self.at(ix, iy, iz + 1);
            c2 = self.at(ix, iy + 1, iz + 1);
        } else if b > r {
            w0 = 1.0 - g;
            w1 = g - b;
            w2 = b - r;
            w3 = r;
            c1 = self.at(ix, iy + 1, iz);
            c2 = self.at(ix, iy + 1, iz + 1);
        } else {
            w0 = 1.0 - g;
            w1 = g - r;
            w2 = r - b;
            w3 = b;
            c1 = self.at(ix, iy + 1, iz);
            c2 = self.at(ix + 1, iy + 1, iz);
        }
        [
            w0 * c000[0] + w1 * c1[0] + w2 * c2[0] + w3 * c111[0],
            w0 * c000[1] + w1 * c1[1] + w2 * c2[1] + w3 * c111[1],
            w0 * c000[2] + w1 * c1[2] + w2 * c2[2] + w3 * c111[2],
        ]
    }
}

/// Rec.1886 decode followed by sRGB OETF. Above the sRGB toe their exponents
/// cancel, so preserve the exact display transform without two expensive powf calls.
#[inline]
fn rec1886_to_srgb(v: f32) -> f32 {
    let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    // 0.0031308^(1/2.4); strictly below this, sRGB uses its linear toe.
    const TOE: f32 = 0.09047385;
    if v <= TOE {
        12.92 * v.powf(2.4)
    } else {
        1.055 * v - 0.055
    }
}

#[inline]
fn mat3(m: &[[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
        m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
        m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2],
    ]
}

/// Analytic AgX approximation (Filament / three.js formulation of Blender's AgX).
#[inline]
fn agx_linear(c: [f32; 3]) -> [f32; 3] {
    agx_with_power(c, |v| v.powf(2.2))
}

#[inline]
fn agx_with_power(c: [f32; 3], power: impl Fn(f32) -> f32) -> [f32; 3] {
    const S2R: [[f32; 3]; 3] = [
        [0.6274, 0.3293, 0.0433],
        [0.0691, 0.9195, 0.0113],
        [0.0164, 0.0880, 0.8956],
    ];
    const R2S: [[f32; 3]; 3] = [
        [1.6605, -0.5876, -0.0728],
        [-0.1246, 1.1329, -0.0083],
        [-0.0182, -0.1006, 1.1187],
    ];
    const INSET: [[f32; 3]; 3] = [
        // GLSL mat3 literals are column-major; mat3() above consumes rows.
        [0.856_627_15, 0.095_121_24, 0.048_251_61],
        [0.137_318_97, 0.761_241_99, 0.101_439_04],
        [0.111_898_21, 0.076_799_42, 0.811_302_37],
    ];
    const OUTSET: [[f32; 3]; 3] = [
        [1.127_100_6, -0.110_606_64, -0.016_493_94],
        [-0.141_329_76, 1.157_823_7, -0.016_493_94],
        [-0.141_329_76, -0.110_606_64, 1.251_936_4],
    ];
    let mut v = mat3(&INSET, mat3(&S2R, c));
    for x in v.iter_mut() {
        let l = ((x.max(1e-10)).log2() + 12.47393) / (4.026_069 + 12.47393);
        let t = l.clamp(0.0, 1.0);
        let t2 = t * t;
        let t4 = t2 * t2;
        *x = 15.5 * t4 * t2 - 40.14 * t4 * t + 31.96 * t4 - 6.868 * t2 * t + 0.4298 * t2 + 0.1191 * t - 0.00232;
    }
    let mut o = mat3(&OUTSET, v);
    for x in o.iter_mut() {
        *x = power(x.max(0.0));
    }
    mat3(&R2S, o)
}

#[inline]
fn agx_analytic(c: [f32; 3]) -> [f32; 3] {
    agx_linear(c).map(srgb_oetf)
}

// Source three.js transfer curves in scene-linear Rec.709. These are
// distinct from Blender AgX and are only selected by captured source scenes.
fn aces_three(c: [f32; 3]) -> [f32; 3] {
    let a = mat3(
        &[
            [0.59719, 0.35458, 0.04823],
            [0.076, 0.90834, 0.01566],
            [0.0284, 0.13383, 0.83777],
        ],
        c.map(|x| x / 0.6),
    );
    let b = a.map(|x| (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.432951) + 0.238081));
    mat3(
        &[
            [1.60475, -0.53108, -0.07367],
            [-0.10208, 1.10813, -0.00605],
            [-0.00327, -0.07276, 1.07602],
        ],
        b,
    )
    .map(|x| x.clamp(0., 1.))
}
fn neutral(c: [f32; 3]) -> [f32; 3] {
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let c = c.map(|x| x - offset);
    let p = c[0].max(c[1]).max(c[2]);
    if p < 0.76 {
        return c;
    }
    let np = 1. - 0.24 * 0.24 / (p + 0.24 - 0.76);
    let g = 1. - 1. / (0.15 * (p - np) + 1.);
    c.map(|x| (x * np / p) * (1. - g) + np * g)
}
// Keep linear results until the caller selects float or byte output.
// LUT AgX and the punchy look already operate on encoded values.
enum DisplayRgb {
    Linear([f32; 3]),
    Encoded([f32; 3]),
}

#[inline]
fn exposure_scale(stops: f32) -> f32 {
    if stops == 0.0 {
        1.0
    } else {
        stops.exp2()
    }
}

#[inline]
fn exposed(c: [f32; 3], k: f32) -> [f32; 3] {
    [
        if c[0].is_finite() { (c[0] * k).max(0.0) } else { 0.0 },
        if c[1].is_finite() { (c[1] * k).max(0.0) } else { 0.0 },
        if c[2].is_finite() { (c[2] * k).max(0.0) } else { 0.0 },
    ]
}

#[inline]
fn transform(c: [f32; 3], view: ViewTransform, k: f32) -> DisplayRgb {
    use DisplayRgb::{Encoded, Linear};
    let c = exposed(c, k);
    match view {
        ViewTransform::Standard => Linear(c),
        ViewTransform::AcesThree => Linear(aces_three(c)),
        ViewTransform::Neutral => Linear(neutral(c)),
        ViewTransform::AgxThree => Linear(agx_linear(c)),
        ViewTransform::Reinhard => Linear(c.map(|x| x / (1. + x))),
        ViewTransform::Cineon => Linear(c.map(|x| {
            let x = (x - 0.004).max(0.);
            ((x * (6.2 * x + 0.5)) / (x * (6.2 * x + 1.7) + 0.06)).powf(2.2)
        })),
        ViewTransform::AgX => match LUT.get_or_init(load_lut) {
            Some(lut) => {
                let o = agx_base_encoded(lut, c);
                Encoded(o.map(rec1886_to_srgb))
            }
            None => Linear(agx_linear(c)),
        },
        ViewTransform::AgXPunchy => match LUT.get_or_init(load_lut) {
            Some(lut) => {
                let o = punchy(agx_base_encoded(lut, c));
                Encoded(o.map(rec1886_to_srgb))
            }
            // The analytic fit returns sRGB-encoded values: close enough to Rec.1886 for the look.
            None => Encoded(punchy(agx_analytic(c))),
        },
    }
}

/// AgX Base output (Rec.1886-encoded, 0..1) of scene-linear Rec.709 `c`.
#[inline]
fn agx_base_encoded(lut: &AgxLut, c: [f32; 3]) -> [f32; 3] {
    let e = mat3(&REC709_TO_EGAMUT, c);
    let floor = LOG2_MIN.exp2();
    let l = [
        ((e[0].max(floor)).log2() - LOG2_MIN) / (LOG2_MAX - LOG2_MIN),
        ((e[1].max(floor)).log2() - LOG2_MIN) / (LOG2_MAX - LOG2_MIN),
        ((e[2].max(floor)).log2() - LOG2_MIN) / (LOG2_MAX - LOG2_MIN),
    ];
    lut.tetra(l)
}

/// The "punchy" AgX look on display-encoded values: ASC CDL power 1.35, then saturation 1.4 about Rec.709 luma.
#[inline]
fn punchy(o: [f32; 3]) -> [f32; 3] {
    const POWER: f32 = 1.35;
    saturate(o.map(|v| v.clamp(0.0, 1.0).powf(POWER)))
}

#[inline]
fn saturate(p: [f32; 3]) -> [f32; 3] {
    const SAT: f32 = 1.4;
    let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    p.map(|v| (luma + SAT * (v - luma)).clamp(0.0, 1.0))
}

/// Map scene-linear Rec.709 radiance to display-encoded sRGB in [0, 1].
#[inline]
pub fn display_encode(c: [f32; 3], view: ViewTransform, exposure_stops: f32) -> [f32; 3] {
    match transform(c, view, exposure_scale(exposure_stops)) {
        DisplayRgb::Linear(l) => l.map(srgb_oetf),
        DisplayRgb::Encoded(d) => d,
    }
}

// wasm32 implements powf in software. Only the 8-bit analytic path can
// use an interpolant: retain the original float transform for other users.
// At the final quantization boundary we use the original formula again.
#[cfg(any(target_arch = "wasm32", test))]
mod analytic_bytes {
    use super::*;
    const N: usize = 4096;
    pub(super) struct Table {
        power: Vec<f32>,
        grade: Vec<f32>,
    }
    pub(super) fn tables() -> &'static Table {
        static TABLE: OnceLock<Table> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut power = Vec::with_capacity(N + 1);
            let mut grade = Vec::with_capacity(N + 1);
            for i in 0..=N {
                let x = i as f32 / N as f32;
                power.push(x.powf(2.2));
                grade.push(srgb_oetf(x * x).powf(1.35));
            }
            Table { power, grade }
        })
    }
    #[inline]
    fn interp(a: &[f32], x: f32) -> f32 {
        let pos = x * N as f32;
        let i = (pos as usize).min(N - 1);
        a[i] + (a[i + 1] - a[i]) * (pos - i as f32)
    }

    // Stay on the analytic transform even if a native test host has
    // Blender's LUT installed. The byte encoder selects this path once.
    fn reference(input: [f32; 3], punch: bool) -> [u8; 4] {
        let [r, g, b] = if punch {
            punchy(agx_analytic(input)).map(|v| (v * 255. + 0.5) as u8)
        } else {
            agx_linear(input).map(linear_to_srgb_u8)
        };
        [r, g, b, 255]
    }

    #[inline]
    pub(super) fn pixel(t: &Table, input: [f32; 3], punch: bool) -> [u8; 4] {
        // On [0,1], max |(x^2.2)''| <= 2.64. Linear interpolation
        // contributes <2e-8 before f32 rounding. Preserve extended values.
        let linear = agx_with_power(input, |v| if v <= 1. { interp(&t.power, v) } else { v.powf(2.2) });
        let mut out = [0, 0, 0, 255];
        if punch {
            // Sampling in sqrt coordinates keeps the shadow end dense.
            // The sRGB break falls in one interval, where we use powf.
            let p = linear.map(|x| {
                let x = x.clamp(0., 1.);
                if (0.0030..0.0033).contains(&x) {
                    srgb_oetf(x).powf(1.35)
                } else {
                    interp(&t.grade, x.sqrt())
                }
            });
            let rgb = saturate(p);
            for i in 0..3 {
                let y = rgb[i] * 255.;
                let byte = (y + 0.5) as u8;
                // Reserve 0.01 of a code (about 4e-5 encoded) for
                // interpolation and accumulated f32 rounding, including
                // the matrix, the steepest shadow slope and saturation.
                if (y - byte as f32).abs() >= 0.49 {
                    return reference(input, punch);
                }
                out[i] = byte;
            }
        } else {
            for i in 0..3 {
                let a = linear_to_srgb_u8(linear[i] - 0.000002);
                let b = linear_to_srgb_u8(linear[i] + 0.000002);
                if a != b {
                    return reference(input, punch);
                }
                out[i] = a;
            }
        }
        out
    }

    #[test]
    fn interpolated_bytes_match_the_analytic_transform() {
        let table = tables();
        let check = |input| {
            for punch in [true, false] {
                assert_eq!(
                    pixel(table, input, punch),
                    reference(input, punch),
                    "{input:?} punch={punch}"
                );
            }
        };
        for c in [
            [f32::MAX, 0., 1.],
            [f32::INFINITY, f32::NAN, -1.],
            [0., 0.0031308, 0.],
            [0.; 3],
            [f32::MIN_POSITIVE; 3],
        ] {
            for scale in [0., 1., 2., f32::INFINITY] {
                check(exposed(c, scale));
            }
        }
        // Traverse all the output code boundaries on a log-grey ramp,
        // plus a reproducible HDR sweep including deeply saturated colors.
        let mut seed = 42_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.
        };
        for i in 0..65536 {
            let v = (i as f32 * (24. / 65536.) - 17.).exp2();
            check([v; 3]);
            check([v * next(), v * next(), v * next()]);
            check([v, 0., v * next()]);
        }
    }
}

#[inline]
fn exact_bytes(c: [f32; 3], view: ViewTransform, scale: f32) -> [u8; 4] {
    let [r, g, b] = match transform(c, view, scale) {
        DisplayRgb::Linear(l) => l.map(linear_to_srgb_u8),
        DisplayRgb::Encoded(d) => d.map(|x| (x * 255.0 + 0.5).clamp(0.0, 255.0) as u8),
    };
    [r, g, b, 255]
}

/// Prepare the view and exposure once when encoding many pixels, including
/// films whose RGB channels must first be averaged or deinterleaved.
#[inline]
pub fn rgba8_encoder(view: ViewTransform, exposure_stops: f32) -> impl Fn([f32; 3]) -> [u8; 4] + Copy {
    let scale = exposure_scale(exposure_stops);
    #[cfg(target_arch = "wasm32")]
    let analytic = (view == ViewTransform::AgxThree
        || (matches!(view, ViewTransform::AgX | ViewTransform::AgXPunchy) && !agx_is_exact()))
    .then(analytic_bytes::tables);
    move |c| {
        #[cfg(target_arch = "wasm32")]
        if let Some(t) = analytic {
            return analytic_bytes::pixel(t, exposed(c, scale), view == ViewTransform::AgXPunchy);
        }
        exact_bytes(c, view, scale)
    }
}

#[inline]
pub fn display_rgba8(c: [f32; 3], view: ViewTransform, exposure_stops: f32) -> [u8; 4] {
    rgba8_encoder(view, exposure_stops)(c)
}

pub(crate) fn display_image(
    width: u32,
    height: u32,
    hdr: &[[f32; 3]],
    view: ViewTransform,
    stops: f32,
) -> crate::ImageBuffer {
    use rayon::prelude::*;
    let count = width as usize * height as usize;
    let encode = rgba8_encoder(view, stops);
    let mut rgba = vec![0; count * 4];
    rgba.par_chunks_exact_mut(4).zip(&hdr[..count]).for_each(|(dst, &c)| {
        dst.copy_from_slice(&encode(c));
    });
    crate::ImageBuffer { width, height, rgba }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_frames_match_the_float_transform() {
        let mut inputs = vec![[0., f32::NAN, f32::INFINITY], [f32::NEG_INFINITY, -1., 0.0031308]];
        inputs.extend((0..4096).map(|i| {
            let x = i as f32 / 4096.;
            [x * x, x * 0.4, x * 6.]
        }));
        for view in [
            ViewTransform::Standard,
            ViewTransform::AgX,
            ViewTransform::AgXPunchy,
            ViewTransform::AgxThree,
            ViewTransform::AcesThree,
            ViewTransform::Reinhard,
            ViewTransform::Cineon,
            ViewTransform::Neutral,
        ] {
            for stops in [-2., 0., 0.75] {
                let image = display_image(683, 6, &inputs, view, stops);
                for (&c, bytes) in inputs.iter().zip(image.rgba.chunks_exact(4)) {
                    let expected = display_encode(c, view, stops).map(|v| (v * 255. + 0.5).clamp(0., 255.) as u8);
                    assert_eq!(
                        bytes,
                        [expected[0], expected[1], expected[2], 255],
                        "{view:?} {c:?} {stops}"
                    );
                }
            }
        }
    }

    #[test]
    fn rec1886_srgb_cancellation_matches_reference() {
        for i in 0..=65536 {
            let v = i as f32 / 65536.0;
            let reference = srgb_oetf(v.powf(2.4));
            let fast = rec1886_to_srgb(v);
            assert!((reference - fast).abs() < 5e-7, "{v}: {reference} vs {fast}");
        }
        for v in [-1.0, 1.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let reference = srgb_oetf(v.clamp(0.0, 1.0).powf(2.4));
            assert!((reference - rec1886_to_srgb(v)).abs() < 5e-7);
        }
    }

    #[test]
    fn agx_monotonic_and_bounded() {
        let mut prev = -1.0f32;
        let mut prev_analytic = -1.0f32;
        for k in -40..30 {
            let v = (k as f32 * 0.5).exp2();
            let d = display_encode([v, v, v], ViewTransform::AgX, 0.0);
            assert!(d[0] >= prev - 1e-4, "AgX must be monotonic");
            assert!((0.0..=1.0).contains(&d[0]));
            prev = d[0];
            let analytic = agx_analytic([v; 3]);
            assert!(analytic[0] >= prev_analytic - 1e-4, "analytic AgX must be monotonic");
            assert!(analytic.iter().all(|x| (0.0..=1.0).contains(x)));
            prev_analytic = analytic[0];
        }
        // mid grey 0.18 maps near Blender's AgX value (~0.47-0.50 display)
        let g = display_encode([0.18; 3], ViewTransform::AgX, 0.0)[0];
        assert!((0.40..0.56).contains(&g), "mid grey -> {g}");
        let a = agx_analytic([0.18; 3])[0];
        assert!((0.40..0.56).contains(&a), "analytic mid grey -> {a}");
    }
}
