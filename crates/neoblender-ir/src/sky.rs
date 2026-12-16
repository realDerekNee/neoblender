//! Where the sun is for a place, a date and a time, and a physically based clear sky lit by it.
//!
//! * [`solar_position`]: NOAA's solar position equations (the NOAA Global Monitoring Laboratory solar
//!   calculator, after Meeus, *Astronomical Algorithms*): elevation (true, and apparent with NOAA's refraction
//!   model), azimuth, declination and equation of time, plus that day's sunrise, solar noon and sunset. Within
//!   about 0.01 deg of the US Naval Observatory for 1900-2100 (see the tests).
//! * [`Atmosphere`] / [`SkyModel`]: a spherical shell of air (Rayleigh), aerosol (Mie, its amount from Preetham's
//!   turbidity through the Angstrom relation) and ozone. Sky radiance is single scattering integrated along each
//!   view ray plus multiple scattering by the isotropic series approximation of Hillaire (EGSR 2020); the sun's
//!   colour and irradiance at the ground come from the transmittance through the same air, so the sun light and
//!   the sky always agree.
//!
//! Units: radiance and irradiance are NeoBlender light units (Cycles W/m2), with the sun above the atmosphere at
//! [`SUN_TOA`] (5 W/m2 = the real 1361 W/m2 scaled by 1/272), so a clear high sun lands near NeoBlender's default
//! `light_sun` energy of 3.5. Directions: +Z up, +Y north, +X east; `north_deg` turns geographic north
//! counter-clockwise about +Z, like `rot(0, 0, north_deg)` turns the scene.
//!
//! The feature (a real sun for a place and time, a physical sky, aerial haze) follows the design of angelo's
//! "Sky and Sun" (call-me-sensei-app/angelo, GPL-3.0). Only the idea was borrowed; no angelo code was read or
//! copied. The equations are the published ones cited above. See THIRD_PARTY_NOTICES.md.

use crate::scene::Sky;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------------------------------------------
// Solar position (NOAA)
// ---------------------------------------------------------------------------------------------------------------

/// Position of the sun for an observer, from [`solar_position`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarPosition {
    /// Apparent elevation of the sun's centre above the horizon, degrees (NOAA's refraction model included).
    pub elevation_deg: f64,
    /// Geometric elevation (no refraction), degrees.
    pub true_elevation_deg: f64,
    /// Azimuth, degrees clockwise from geographic north (90 = east, 180 = south).
    pub azimuth_deg: f64,
    /// Solar declination, degrees.
    pub declination_deg: f64,
    /// Equation of time, minutes (true solar time minus mean solar time).
    pub equation_of_time_min: f64,
    /// Local clock time of sunrise (minutes after local midnight); `None` in polar day or night.
    pub sunrise_min: Option<f64>,
    /// Local clock time of solar noon (minutes after local midnight).
    pub solar_noon_min: f64,
    /// Local clock time of sunset (minutes after local midnight); `None` in polar day or night.
    pub sunset_min: Option<f64>,
    /// `true` when the sun stays up all day, `false` when it stays down (only meaningful when sunrise is `None`).
    pub polar_day: bool,
}

/// Parse `"YYYY-MM-DD"` (a real Gregorian date in 1900-2100).
pub fn parse_date(s: &str) -> Result<(i32, u32, u32), String> {
    let p: Vec<&str> = s.trim().split('-').collect();
    let bad = || format!("date=\"{s}\": expected \"YYYY-MM-DD\", e.g. \"2026-12-21\"");
    if p.len() != 3 || p[0].len() != 4 || p[1].is_empty() || p[2].is_empty() {
        return Err(bad());
    }
    let y: i32 = p[0].parse().map_err(|_| bad())?;
    let m: u32 = p[1].parse().map_err(|_| bad())?;
    let d: u32 = p[2].parse().map_err(|_| bad())?;
    if !(1900..=2100).contains(&y) {
        return Err(format!(
            "date=\"{s}\": the solar position equations hold for years 1900-2100"
        ));
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return Err(format!("date=\"{s}\": month must be 01-12")),
    };
    if d == 0 || d > days {
        return Err(format!("date=\"{s}\": that month has {days} days"));
    }
    Ok((y, m, d))
}

/// Parse `"HH:MM"` or `"HH:MM:SS"` (24-hour clock) into minutes after midnight.
pub fn parse_time(s: &str) -> Result<f64, String> {
    let p: Vec<&str> = s.trim().split(':').collect();
    let bad = || format!("time=\"{s}\": expected \"HH:MM\" or \"HH:MM:SS\" on a 24-hour clock, e.g. \"16:30\"");
    if !(2..=3).contains(&p.len()) {
        return Err(bad());
    }
    let h: u32 = p[0].parse().map_err(|_| bad())?;
    let m: u32 = p[1].parse().map_err(|_| bad())?;
    let sec: f64 = if p.len() == 3 {
        p[2].parse().map_err(|_| bad())?
    } else {
        0.0
    };
    if h > 23 || m > 59 || !(0.0..60.0).contains(&sec) {
        return Err(bad());
    }
    Ok(h as f64 * 60.0 + m as f64 + sec / 60.0)
}

/// Julian day at 0h UT of a Gregorian calendar date (Meeus 7.1).
fn julian_day(year: i32, month: u32, day: u32) -> f64 {
    let (mut y, mut m) = (year as f64, month as f64);
    if m <= 2.0 {
        y -= 1.0;
        m += 12.0;
    }
    let a = (y / 100.0).floor();
    let b = 2.0 - a + (a / 4.0).floor();
    (365.25 * (y + 4716.0)).floor() + (30.6001 * (m + 1.0)).floor() + day as f64 + b - 1524.5
}

/// Declination (deg) and equation of time (min) at Julian day `jd` (NOAA spreadsheet equations).
fn sun_declination_eot(jd: f64) -> (f64, f64) {
    let t = (jd - 2451545.0) / 36525.0;
    let l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)).rem_euclid(360.0);
    let m = 357.52911 + t * (35999.05029 - 0.0001537 * t);
    let e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t);
    let mr = m.to_radians();
    let c = mr.sin() * (1.914602 - t * (0.004817 + 0.000014 * t))
        + (2.0 * mr).sin() * (0.019993 - 0.000101 * t)
        + (3.0 * mr).sin() * 0.000289;
    let true_long = l0 + c;
    let omega = (125.04 - 1934.136 * t).to_radians();
    let app_long = true_long - 0.00569 - 0.00478 * omega.sin();
    let eps0 = 23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0;
    let eps = (eps0 + 0.00256 * omega.cos()).to_radians();
    let decl = (eps.sin() * app_long.to_radians().sin()).asin().to_degrees();
    let y = (eps / 2.0).tan().powi(2);
    let l0r = l0.to_radians();
    let eot = 4.0
        * (y * (2.0 * l0r).sin() - 2.0 * e * mr.sin() + 4.0 * e * y * mr.sin() * (2.0 * l0r).cos()
            - 0.5 * y * y * (4.0 * l0r).sin()
            - 1.25 * e * e * (2.0 * mr).sin())
        .to_degrees();
    (decl, eot)
}

/// NOAA's atmospheric refraction (degrees) for a true elevation `e` (degrees), standard conditions.
pub fn refraction_deg(e: f64) -> f64 {
    if e > 85.0 {
        return 0.0;
    }
    let te = e.to_radians().tan();
    let arcsec = if e > 5.0 {
        58.1 / te - 0.07 / te.powi(3) + 0.000086 / te.powi(5)
    } else if e > -0.575 {
        1735.0 + e * (-518.2 + e * (103.4 + e * (-12.79 + e * 0.711)))
    } else {
        -20.772 / te
    };
    arcsec / 3600.0
}

/// Sun position for latitude / longitude (degrees, north and east positive), a calendar date, a local clock
/// time (minutes after local midnight) and the local offset from UTC in hours (east positive, e.g. 2 for Cairo
/// in winter, 9.5 for central Australia).
pub fn solar_position(
    lat_deg: f64,
    lon_deg: f64,
    year: i32,
    month: u32,
    day: u32,
    local_minutes: f64,
    utc_offset_h: f64,
) -> SolarPosition {
    let jd0 = julian_day(year, month, day);
    let jd_at = |local_min: f64| jd0 + (local_min - utc_offset_h * 60.0) / 1440.0;
    let (decl, eot) = sun_declination_eot(jd_at(local_minutes));
    let lat = lat_deg.to_radians();
    let d = decl.to_radians();
    // True solar time and hour angle (degrees, positive in the afternoon).
    let tst = (local_minutes + eot + 4.0 * lon_deg - 60.0 * utc_offset_h).rem_euclid(1440.0);
    let ha = tst / 4.0 - 180.0;
    let har = ha.to_radians();
    let sin_el = (lat.sin() * d.sin() + lat.cos() * d.cos() * har.cos()).clamp(-1.0, 1.0);
    let true_el = sin_el.asin().to_degrees();
    // Azimuth clockwise from north: robust atan2 form of NOAA's arccos expression (no division at the zenith).
    let az = (-(d.cos()) * har.sin())
        .atan2(d.sin() * lat.cos() - d.cos() * lat.sin() * har.cos())
        .to_degrees()
        .rem_euclid(360.0);
    // Solar noon and the sunrise / sunset hour angle (sun's upper limb on the horizon with standard refraction,
    // zenith 90.833 deg), each refined twice with the declination and equation of time at its own moment.
    let noon_at = |e: f64| 720.0 - 4.0 * lon_deg - e + utc_offset_h * 60.0;
    let mut noon = noon_at(eot);
    for _ in 0..2 {
        noon = noon_at(sun_declination_eot(jd_at(noon)).1);
    }
    let ha_rise = |dec: f64| {
        let dr = dec.to_radians();
        let c = 90.833f64.to_radians().cos() / (lat.cos() * dr.cos()) - lat.tan() * dr.tan();
        if c.abs() <= 1.0 {
            Ok(c.acos().to_degrees())
        } else {
            Err(c < -1.0)
        }
    };
    let event = |sign: f64| -> Result<f64, bool> {
        let mut t = noon + sign * 4.0 * ha_rise(decl)?;
        for _ in 0..2 {
            let (dec, e) = sun_declination_eot(jd_at(t));
            t = noon_at(e) + sign * 4.0 * ha_rise(dec)?;
        }
        Ok(t)
    };
    let (rise, set) = (event(-1.0), event(1.0));
    let polar_day = matches!(rise, Err(true));
    SolarPosition {
        elevation_deg: true_el + refraction_deg(true_el),
        true_elevation_deg: true_el,
        azimuth_deg: az,
        declination_deg: decl,
        equation_of_time_min: eot,
        sunrise_min: rise.ok(),
        solar_noon_min: noon,
        sunset_min: set.ok(),
        polar_day,
    }
}

/// Unit vector toward the sun in scene space for an elevation and a compass azimuth (degrees): +Z up, +Y north,
/// +X east, with geographic north turned `north_deg` counter-clockwise about +Z from +Y.
pub fn sun_vector(elevation_deg: f64, azimuth_deg: f64, north_deg: f64) -> [f64; 3] {
    let (e, a, n) = (
        elevation_deg.to_radians(),
        azimuth_deg.to_radians(),
        north_deg.to_radians(),
    );
    let (x, y, z) = (e.cos() * a.sin(), e.cos() * a.cos(), e.sin());
    [x * n.cos() - y * n.sin(), x * n.sin() + y * n.cos(), z]
}

/// `"HH:MM"` for minutes after midnight (wrapped into one day).
pub fn format_clock(minutes: f64) -> String {
    let m = (minutes.round() as i64).rem_euclid(1440);
    format!("{:02}:{:02}", m / 60, m % 60)
}

// ---------------------------------------------------------------------------------------------------------------
// Atmosphere (spectral)
// ---------------------------------------------------------------------------------------------------------------

/// Irradiance (luminance-weighted) of the sun above the atmosphere at `strength=1`, NeoBlender units (W/m2):
/// 1361 W/m2 / 272.
pub const SUN_TOA: f64 = 5.0;
/// Changes whenever the sky's radiance changes for the same settings (keys baked-map caches).
pub const SKY_MODEL_VERSION: &str = "spectral8-d65-v2";
/// Planet radius (m).
pub const EARTH_RADIUS: f64 = 6_360_000.0;
/// Radius of the top of the atmosphere (m).
pub const ATMOSPHERE_TOP: f64 = 6_460_000.0;
/// Scale height of the aerosol layer (m); the haze's height too.
pub const AEROSOL_HEIGHT: f64 = 1200.0;
/// Koschmieder's constant: visibility = 3.912 / extinction (2 % contrast left).
pub const KOSCHMIEDER: f64 = 3.912;

/// Spectral bands (centre wavelengths, nm, 40 nm wide) the light is carried in; converted to linear Rec.709 RGB
/// (D65 white) through the CIE 1931 observer at the end.
const NL: usize = 8;
const BANDS_NM: [f64; NL] = [420.0, 460.0, 500.0, 540.0, 580.0, 620.0, 660.0, 700.0];
const BAND_WIDTH_NM: f64 = 40.0;
/// Air (Rayleigh) scattering at sea level at 550 nm, per metre; it goes as lambda^-4.
const RAYLEIGH_550: f64 = 13.558e-6;
const RAYLEIGH_HEIGHT: f64 = 8000.0;
/// Ozone absorption at 550 nm at the peak of its layer (per metre; the layer is a tent 25 +- 15 km), and the
/// Chappuis band's shape relative to 550 nm at the band centres (approximate room-temperature cross-sections).
const OZONE_550: f64 = 1.881e-6;
const OZONE_SHAPE: [f64; NL] = [0.01, 0.11, 0.34, 0.81, 1.44, 1.28, 0.53, 0.22];
const ANGSTROM_ALPHA: f64 = 1.3;
const MIE_ALBEDO: f64 = 0.9;
const MIE_G: f64 = 0.8;
/// Temperature of the black body the sun's spectrum above the atmosphere is taken as (K).
const SUN_KELVIN: f64 = 5778.0;

type Rgb = [f64; 3];
type Spec = [f64; NL];

#[inline]
fn rgb(f: impl Fn(usize) -> f64) -> Rgb {
    [f(0), f(1), f(2)]
}

#[inline]
fn spec(f: impl Fn(usize) -> f64) -> Spec {
    std::array::from_fn(f)
}

/// Piecewise Gaussian of Wyman, Sloan and Shirley's CIE 1931 fit (JCGT 2013).
#[inline]
fn lobe(l: f64, mu: f64, s1: f64, s2: f64) -> f64 {
    let t = (l - mu) / if l < mu { s1 } else { s2 };
    (-0.5 * t * t).exp()
}

/// CIE 1931 2-degree colour matching functions (Wyman, Sloan and Shirley's multi-lobe fit), `l` in nm.
fn cie_xyz(l: f64) -> [f64; 3] {
    [
        1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2),
        0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1),
        1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8),
    ]
}

/// Per band, its share of linear Rec.709 R, G, B (D65 white, as Blender's sky) for sunlight above the atmosphere:
/// the band's integral of the colour matching functions weighted by the solar black body, through the
/// XYZ -> Rec.709 matrix, scaled so that unattenuated sunlight has luminance 1. That sunlight is the 5778 K black
/// body's slightly warm white, (1.11, 0.98, 0.91).
fn band_weights() -> [Rgb; NL] {
    let planck = |l: f64| {
        let m = l * 1e-9;
        m.powi(-5) / ((1.438_777e-2 / (m * SUN_KELVIN)).exp() - 1.0)
    };
    let mut w = [[0.0; 3]; NL];
    let mut luminance = 0.0;
    for (b, c) in BANDS_NM.iter().enumerate() {
        let mut xyz = [0.0; 3];
        for k in 0..40 {
            let l = c - 0.5 * BAND_WIDTH_NM + (k as f64 + 0.5) * BAND_WIDTH_NM / 40.0;
            let (f, s) = (cie_xyz(l), planck(l));
            for i in 0..3 {
                xyz[i] += f[i] * s;
            }
        }
        w[b] = [
            3.2406 * xyz[0] - 1.5372 * xyz[1] - 0.4986 * xyz[2],
            -0.9689 * xyz[0] + 1.8758 * xyz[1] + 0.0415 * xyz[2],
            0.0557 * xyz[0] - 0.2040 * xyz[1] + 1.0570 * xyz[2],
        ];
        luminance += xyz[1];
    }
    for wb in &mut w {
        for v in wb.iter_mut() {
            *v /= luminance;
        }
    }
    w
}

/// Distance from radius `r` along a ray with zenith cosine `mu` to the top of the atmosphere.
#[inline]
fn dist_to_top(r: f64, mu: f64) -> f64 {
    let disc = r * r * (mu * mu - 1.0) + ATMOSPHERE_TOP * ATMOSPHERE_TOP;
    (-r * mu + disc.max(0.0).sqrt()).max(0.0)
}

/// Distance to the ground when the ray hits it.
#[inline]
fn dist_to_ground(r: f64, mu: f64) -> Option<f64> {
    if mu >= 0.0 {
        return None;
    }
    let disc = r * r * (mu * mu - 1.0) + EARTH_RADIUS * EARTH_RADIUS;
    (disc >= 0.0).then(|| (-r * mu - disc.sqrt()).max(0.0))
}

/// Radius after travelling `t` from radius `r` along zenith cosine `mu`.
#[inline]
fn advance(r: f64, mu: f64, t: f64) -> f64 {
    (r * r + t * t + 2.0 * r * mu * t).max(0.0).sqrt()
}

/// Clear-sky atmosphere for a turbidity, carried in eight 40 nm spectral bands (420-700 nm).
#[derive(Debug, Clone, PartialEq)]
pub struct Atmosphere {
    pub turbidity: f64,
    ground_albedo: Spec,
    rayleigh: Spec,
    ozone: Spec,
    mie_ext: Spec,
    mie_sca: Spec,
    weights: [Rgb; NL],
}

impl Atmosphere {
    /// Turbidity as Preetham's: 1 = clean air (Rayleigh only), 2 very clear, 3 clear, 6 hazy, 10 very hazy.
    /// The aerosol's vertical optical depth is `beta * lambda^-1.3` with Angstrom's `beta = 0.04608 T - 0.04586`
    /// (lambda in micrometres). `ground_albedo` is linear RGB, spread over the bands each channel covers.
    pub fn new(turbidity: f64, ground_albedo: Rgb) -> Self {
        let beta = (0.04608 * turbidity - 0.04586).max(0.0);
        let mie_ext = spec(|k| beta * (BANDS_NM[k] * 1e-3).powf(-ANGSTROM_ALPHA) / AEROSOL_HEIGHT);
        Self {
            turbidity,
            ground_albedo: spec(|k| {
                let l = BANDS_NM[k];
                ground_albedo[if l < 490.0 {
                    2
                } else if l < 590.0 {
                    1
                } else {
                    0
                }]
            }),
            rayleigh: spec(|k| RAYLEIGH_550 * (550.0 / BANDS_NM[k]).powi(4)),
            ozone: spec(|k| OZONE_550 * OZONE_SHAPE[k]),
            mie_ext,
            mie_sca: spec(|k| mie_ext[k] * MIE_ALBEDO),
            weights: band_weights(),
        }
    }

    /// Linear Rec.709 RGB of a spectrum given per band as a fraction of the sun above the atmosphere.
    #[inline]
    fn to_rgb(&self, s: &Spec) -> Rgb {
        let mut c = [0.0; 3];
        for (k, w) in self.weights.iter().enumerate() {
            for i in 0..3 {
                c[i] += w[i] * s[k];
            }
        }
        c.map(|v| v.max(0.0))
    }

    /// Rayleigh and Mie scattering coefficients at altitude `h` (m).
    #[inline]
    fn scattering(&self, h: f64) -> (Spec, Spec) {
        let (dr, dm) = ((-h / RAYLEIGH_HEIGHT).exp(), (-h / AEROSOL_HEIGHT).exp());
        (spec(|k| self.rayleigh[k] * dr), spec(|k| self.mie_sca[k] * dm))
    }

    /// Extinction coefficient at altitude `h` (m).
    #[inline]
    fn extinction(&self, h: f64) -> Spec {
        let (dr, dm) = ((-h / RAYLEIGH_HEIGHT).exp(), (-h / AEROSOL_HEIGHT).exp());
        let dz = (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0);
        spec(|k| self.rayleigh[k] * dr + self.mie_ext[k] * dm + self.ozone[k] * dz)
    }

    /// Optical depth from radius `r` along zenith cosine `mu` to the top of the atmosphere. Each stretch of the
    /// ray is integrated with a quadratic substitution that crowds samples where the air is densest (the start,
    /// or the lowest point of a ray that dips below its local horizon).
    fn optical_depth(&self, r: f64, mu: f64, n: usize) -> Spec {
        let end = dist_to_top(r, mu);
        let mut tau = [0.0; NL];
        let mut seg = |a: f64, b: f64, dense_at_b: bool| {
            let len = b - a;
            if len <= 0.0 {
                return;
            }
            for i in 0..n {
                let s = (i as f64 + 0.5) / n as f64;
                let t = if dense_at_b { b - len * s * s } else { a + len * s * s };
                let w = 2.0 * len * s / n as f64;
                let e = self.extinction(advance(r, mu, t) - EARTH_RADIUS);
                for k in 0..NL {
                    tau[k] += e[k] * w;
                }
            }
        };
        if mu < 0.0 {
            let perigee = (-r * mu).min(end);
            seg(0.0, perigee, true);
            seg(perigee, end, false);
        } else {
            seg(0.0, end, false);
        }
        tau
    }

    fn transmittance_spec(&self, h: f64, mu: f64) -> Spec {
        let r = EARTH_RADIUS + h.max(0.0);
        if dist_to_ground(r, mu).is_some() {
            return [0.0; NL];
        }
        let tau = self.optical_depth(r, mu, 256);
        spec(|k| (-tau[k]).exp())
    }

    /// Colour (linear RGB) of sunlight that left space white, after the air from altitude `h` (m) toward zenith
    /// cosine `mu`; black when the ray hits the ground.
    pub fn transmittance(&self, h: f64, mu: f64) -> Rgb {
        self.to_rgb(&self.transmittance_spec(h, mu))
    }

    /// Sun irradiance at sea level on a plane facing the sun, linear RGB at `strength=1` (NeoBlender W/m2):
    /// [`SUN_TOA`] through the air at the sun's elevation (degrees).
    pub fn sun_irradiance(&self, elevation_deg: f64) -> Rgb {
        let t = self.transmittance(0.0, elevation_deg.to_radians().sin());
        rgb(|k| SUN_TOA * t[k])
    }

    /// Meteorological visibility at sea level (m) of this air: Koschmieder's 3.912 / extinction at 550 nm.
    pub fn visibility(&self) -> f64 {
        let beta = (0.04608 * self.turbidity - 0.04586).max(0.0);
        KOSCHMIEDER / (beta * 0.55f64.powf(-ANGSTROM_ALPHA) / AEROSOL_HEIGHT + RAYLEIGH_550)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Sky radiance
// ---------------------------------------------------------------------------------------------------------------

/// Transmittance table (optical depth) over altitude x view angle in Bruneton's parameterisation (rays that reach
/// space only), vertex-centred: the first row is sea level exactly.
const T_NR: usize = 64;
const T_NMU: usize = 256;
/// Multiple-scattering table over altitude (sqrt spacing) x sun zenith cosine.
const MS_NH: usize = 32;
const MS_NMU: usize = 32;
const MS_DIRS: usize = 64;
const MS_STEPS: usize = 20;
/// Steps along a view ray of the sky (quadratically spaced: dense near the observer).
const VIEW_STEPS: usize = 32;
/// Below the horizon the world fades from the horizon's colour to the lit ground over a few degrees: weight of
/// the ground is `1 - exp(-sin(depression) / GROUND_FADE)`.
const GROUND_FADE: f64 = 0.03;

const H_ATM: f64 = ATMOSPHERE_TOP - EARTH_RADIUS;

#[inline]
fn horizon_len() -> f64 {
    (ATMOSPHERE_TOP * ATMOSPHERE_TOP - EARTH_RADIUS * EARTH_RADIUS).sqrt()
}

/// (r, mu) -> table coordinates in [0, 1]^2 (x: altitude, y: view angle), for rays that reach space.
#[inline]
fn trans_uv(r: f64, mu: f64) -> (f64, f64) {
    let hl = horizon_len();
    let rho = (r * r - EARTH_RADIUS * EARTH_RADIUS).max(0.0).sqrt();
    let d = dist_to_top(r, mu);
    let (d_min, d_max) = (ATMOSPHERE_TOP - r, rho + hl);
    let y = if d_max > d_min {
        (d - d_min) / (d_max - d_min)
    } else {
        0.0
    };
    ((rho / hl).clamp(0.0, 1.0), y.clamp(0.0, 1.0))
}

/// Table coordinates -> (r, mu).
#[inline]
fn trans_rmu(x: f64, y: f64) -> (f64, f64) {
    let hl = horizon_len();
    let rho = hl * x;
    let r = (rho * rho + EARTH_RADIUS * EARTH_RADIUS).sqrt();
    let (d_min, d_max) = (ATMOSPHERE_TOP - r, rho + hl);
    let d = d_min + y * (d_max - d_min);
    let mu = if d <= 0.0 {
        1.0
    } else {
        ((hl * hl - rho * rho - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0)
    };
    (r, mu)
}

/// Bilinear lookup in a vertex-centred `nx` x `ny` table at (x, y) in [0, 1]^2.
#[inline]
fn bilinear(table: &[Spec], nx: usize, ny: usize, x: f64, y: f64) -> Spec {
    let fx = x.clamp(0.0, 1.0) * (nx - 1) as f64;
    let fy = y.clamp(0.0, 1.0) * (ny - 1) as f64;
    let (ix, iy) = ((fx as usize).min(nx - 2), (fy as usize).min(ny - 2));
    let (tx, ty) = (fx - ix as f64, fy - iy as f64);
    let at = |i: usize, j: usize| &table[j * nx + i];
    let (a, b, c, d) = (at(ix, iy), at(ix + 1, iy), at(ix, iy + 1), at(ix + 1, iy + 1));
    spec(|k| (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty)
}

#[inline]
fn rayleigh_phase(nu: f64) -> f64 {
    3.0 / (16.0 * PI) * (1.0 + nu * nu)
}

/// Cornette-Shanks phase function (Mie, asymmetry `MIE_G`).
#[inline]
fn mie_phase(nu: f64) -> f64 {
    let g = MIE_G;
    3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + nu * nu) / ((2.0 + g * g) * (1.0 + g * g - 2.0 * g * nu).powf(1.5))
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Equirectangular direction of texel (i, j) of a `w` x `h` map, as NeoBlender's world maps (Cycles' mapping:
/// u = 0.5 - atan2(y, x) / 2pi, row 0 at the zenith).
#[inline]
pub fn equirect_dir(i: usize, j: usize, w: usize, h: usize) -> [f64; 3] {
    let u = (i as f64 + 0.5) / w as f64;
    let theta = (j as f64 + 0.5) / h as f64 * PI;
    let phi = (0.5 - u) * 2.0 * PI;
    [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()]
}

/// The clear sky for one sun direction, with its lookup tables: [`SkyModel::radiance`] per direction, or a whole
/// world map with [`SkyModel::bake_row`] + [`SkyModel::finish_equirect`].
pub struct SkyModel {
    pub atmosphere: Atmosphere,
    /// Unit vector toward the sun.
    pub sun: [f64; 3],
    trans: Vec<Spec>,
    ms: Vec<Spec>,
}

impl SkyModel {
    pub fn new(sky: &Sky) -> Self {
        let atmosphere = Atmosphere::new(
            sky.turbidity as f64,
            rgb(|k| (sky.ground_albedo[k] as f64).clamp(0.0, 1.0)),
        );
        let s = sky.sun_dir;
        let l = dot(s, s).sqrt();
        let sun = if l > 1e-12 && l.is_finite() {
            [s[0] / l, s[1] / l, s[2] / l]
        } else {
            [0.0, 0.0, 1.0]
        };
        let mut trans = vec![[0.0; NL]; T_NR * T_NMU];
        for j in 0..T_NMU {
            for i in 0..T_NR {
                let (r, mu) = trans_rmu(i as f64 / (T_NR - 1) as f64, j as f64 / (T_NMU - 1) as f64);
                trans[j * T_NR + i] = atmosphere.optical_depth(r, mu, 48);
            }
        }
        let mut m = Self {
            atmosphere,
            sun,
            trans,
            ms: Vec::new(),
        };
        m.ms = m.build_multiple_scattering();
        m
    }

    /// Sun transmittance at radius `r` toward zenith cosine `mu` (0 when the planet blocks it).
    #[inline]
    fn sun_trans(&self, r: f64, mu: f64) -> Spec {
        if dist_to_ground(r, mu).is_some() {
            return [0.0; NL];
        }
        let (x, y) = trans_uv(r, mu);
        let tau = bilinear(&self.trans, T_NR, T_NMU, x, y);
        spec(|k| (-tau[k]).exp())
    }

    #[inline]
    fn ms_lookup(&self, h: f64, mu_s: f64) -> Spec {
        let x = (h.clamp(0.0, H_ATM) / H_ATM).sqrt();
        bilinear(&self.ms, MS_NMU, MS_NH, (mu_s + 1.0) * 0.5, x)
    }

    /// Hillaire's multiple-scattering table: per altitude and sun angle, the isotropic radiance that all orders of
    /// scattering past the first add per unit scattering coefficient and unit sun irradiance, `L2 / (1 - f_ms)`,
    /// from 64 directions around the point (second order with the ground's bounce, then the geometric series).
    fn build_multiple_scattering(&self) -> Vec<Spec> {
        let atm = &self.atmosphere;
        let golden = PI * (3.0 - 5f64.sqrt());
        let dirs: Vec<[f64; 3]> = (0..MS_DIRS)
            .map(|k| {
                let z = 1.0 - (2 * k + 1) as f64 / MS_DIRS as f64;
                let s = (1.0 - z * z).max(0.0).sqrt();
                let p = k as f64 * golden;
                [s * p.cos(), s * p.sin(), z]
            })
            .collect();
        let iso = 1.0 / (4.0 * PI);
        let mut out = vec![[0.0; NL]; MS_NH * MS_NMU];
        for jh in 0..MS_NH {
            let x = jh as f64 / (MS_NH - 1) as f64;
            let h = (x * x * H_ATM).min(H_ATM - 1.0);
            let r = EARTH_RADIUS + h;
            for im in 0..MS_NMU {
                let mu_s = -1.0 + 2.0 * im as f64 / (MS_NMU - 1) as f64;
                let sun = [(1.0 - mu_s * mu_s).max(0.0).sqrt(), 0.0, mu_s];
                let (mut l2, mut fms) = ([0.0; NL], [0.0; NL]);
                for d in &dirs {
                    let mu = d[2];
                    let ground = dist_to_ground(r, mu);
                    let end = ground.unwrap_or_else(|| dist_to_top(r, mu));
                    let dt = end / MS_STEPS as f64;
                    let nu = dot(*d, sun);
                    let (mut lum, mut f, mut tr) = ([0.0; NL], [0.0; NL], [1.0; NL]);
                    for i in 0..MS_STEPS {
                        let t = (i as f64 + 0.5) * dt;
                        let rp = advance(r, mu, t);
                        let hp = rp - EARTH_RADIUS;
                        let mu_sp = (r * mu_s + t * nu) / rp;
                        let (sr, sm) = atm.scattering(hp);
                        let ext = atm.extinction(hp);
                        let ts = self.sun_trans(rp, mu_sp);
                        for k in 0..NL {
                            let sca = sr[k] + sm[k];
                            let seg = (-ext[k] * dt).exp();
                            let int = (1.0 - seg) / ext[k];
                            lum[k] += tr[k] * sca * iso * ts[k] * int;
                            f[k] += tr[k] * sca * int;
                            tr[k] *= seg;
                        }
                    }
                    if let Some(tg) = ground {
                        let rg = advance(r, mu, tg);
                        let mu_g = ((r * mu_s + tg * nu) / rg).max(0.0);
                        let ts = self.sun_trans(rg, mu_g);
                        for k in 0..NL {
                            lum[k] += tr[k] * atm.ground_albedo[k] / PI * ts[k] * mu_g;
                        }
                    }
                    for k in 0..NL {
                        l2[k] += lum[k] / MS_DIRS as f64;
                        fms[k] += f[k] / MS_DIRS as f64;
                    }
                }
                out[jh * MS_NMU + im] = spec(|k| l2[k] / (1.0 - fms[k]).max(1e-3));
            }
        }
        out
    }

    /// Radiance of the sky (linear RGB per unit sun irradiance above the atmosphere, sun disc excluded) arriving at
    /// a sea level observer from unit direction `dir`; directions below the horizon are clamped onto it.
    pub fn radiance(&self, dir: [f64; 3]) -> Rgb {
        let atm = &self.atmosphere;
        let r0 = EARTH_RADIUS;
        let mut v = dir;
        if v[2] < 0.0 {
            let l = (v[0] * v[0] + v[1] * v[1]).sqrt().max(1e-12);
            v = [v[0] / l, v[1] / l, 0.0];
        }
        let mu = v[2];
        let nu = dot(v, self.sun);
        let (pr, pm) = (rayleigh_phase(nu), mie_phase(nu));
        let end = dist_to_top(r0, mu);
        let (mut lum, mut tr) = ([0.0; NL], [1.0; NL]);
        let mut t0 = 0.0;
        for i in 0..VIEW_STEPS {
            let s1 = (i + 1) as f64 / VIEW_STEPS as f64;
            let t1 = end * s1 * s1;
            let (t, dt) = (0.5 * (t0 + t1), t1 - t0);
            t0 = t1;
            let rp = advance(r0, mu, t);
            let hp = rp - EARTH_RADIUS;
            let mu_sp = (r0 * self.sun[2] + t * nu) / rp;
            let (sr, sm) = atm.scattering(hp);
            let ext = atm.extinction(hp);
            let ts = self.sun_trans(rp, mu_sp);
            let ms = self.ms_lookup(hp, mu_sp);
            for k in 0..NL {
                let src = ts[k] * (sr[k] * pr + sm[k] * pm) + ms[k] * (sr[k] + sm[k]);
                let seg = (-ext[k] * dt).exp();
                lum[k] += tr[k] * src * (1.0 - seg) / ext[k];
                tr[k] *= seg;
            }
        }
        atm.to_rgb(&lum)
    }

    /// Colour of this sky's sun at sea level (from the table; [`Atmosphere::transmittance`] integrates directly).
    pub fn sun_transmittance_at_ground(&self) -> Rgb {
        self.atmosphere.to_rgb(&self.sun_trans(EARTH_RADIUS, self.sun[2]))
    }

    /// Rows of an `h`-row equirectangular map whose centres look at or above the horizon.
    pub fn upper_rows(h: usize) -> usize {
        h.div_ceil(2)
    }

    /// Fill upper row `j` (`j < upper_rows(h)`) of a `w` x `h` world map with radiance at `strength=1`.
    pub fn bake_row(&self, w: usize, h: usize, j: usize, row: &mut [[f32; 3]]) {
        for (i, o) in row.iter_mut().enumerate().take(w) {
            let l = self.radiance(equirect_dir(i, j, w, h));
            *o = [
                (l[0] * SUN_TOA) as f32,
                (l[1] * SUN_TOA) as f32,
                (l[2] * SUN_TOA) as f32,
            ];
        }
    }

    /// Complete a world map whose upper rows are baked: the rows below the horizon become the ground (Lambert
    /// albedo lit by the sun and the baked sky) fading in from the horizon's colour over a few degrees.
    pub fn finish_equirect(&self, w: usize, h: usize, px: &mut [[f32; 3]]) {
        let upper = Self::upper_rows(h);
        let solid = (2.0 * PI / w as f64) * (PI / h as f64);
        let mut sky_e = [0.0f64; 3];
        for j in 0..upper {
            let theta = (j as f64 + 0.5) / h as f64 * PI;
            let wgt = theta.cos().max(0.0) * theta.sin() * solid;
            for p in &px[j * w..(j + 1) * w] {
                for k in 0..3 {
                    sky_e[k] += p[k] as f64 * wgt;
                }
            }
        }
        let ts = self.sun_transmittance_at_ground();
        let cos_s = self.sun[2].max(0.0);
        // Ground albedo per RGB channel: the band split in `Atmosphere::new` is exact for a flat grey.
        let alb = |k: usize| {
            let band = [6, 3, 0][k];
            self.atmosphere.ground_albedo[band]
        };
        let ground = rgb(|k| alb(k) / PI * (SUN_TOA * ts[k] * cos_s + sky_e[k]));
        let horizon: Vec<Rgb> = (0..w)
            .map(|i| {
                let phi = (0.5 - (i as f64 + 0.5) / w as f64) * 2.0 * PI;
                let l = self.radiance([phi.cos(), phi.sin(), 0.0]);
                rgb(|k| l[k] * SUN_TOA)
            })
            .collect();
        for j in upper..h {
            let depression = -equirect_dir(0, j, w, h)[2];
            let g = 1.0 - (-depression.max(0.0) / GROUND_FADE).exp();
            for i in 0..w {
                let c = rgb(|k| horizon[i][k] * (1.0 - g) + ground[k] * g);
                px[j * w + i] = [c[0] as f32, c[1] as f32, c[2] as f32];
            }
        }
    }

    /// Whole `w` x `h` world map at `strength=1` on one thread (the renderer bakes the rows in parallel; every
    /// texel depends only on its own direction, so both give the same bits).
    pub fn bake_equirect(&self, w: usize, h: usize) -> Vec<[f32; 3]> {
        let mut px = vec![[0.0f32; 3]; w * h];
        for j in 0..Self::upper_rows(h) {
            self.bake_row(w, h, j, &mut px[j * w..(j + 1) * w]);
        }
        self.finish_equirect(w, h, &mut px);
        px
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(lat: f64, lon: f64, date: &str, time: &str, tz: f64) -> SolarPosition {
        let (y, m, d) = parse_date(date).unwrap();
        solar_position(lat, lon, y, m, d, parse_time(time).unwrap(), tz)
    }

    fn ang_diff(a: f64, b: f64) -> f64 {
        ((a - b + 540.0).rem_euclid(360.0) - 180.0).abs()
    }

    /// Against the US Naval Observatory (aa.usno.navy.mil celnav API, fetched 2026-12-16): Hc is the computed
    /// altitude without refraction, Zn the azimuth from north. The last case is NREL SPA's worked example
    /// (Reda & Andreas 2004: 2003-10-17 12:30:30 MST at Golden, CO; SPA azimuth 194.34024 deg).
    #[test]
    fn solar_position_matches_usno() {
        let cases = [
            // lat, lon, UT date, UT time, Hc, Zn
            (29.9792, 31.1342, "2026-12-21", "14:30:00", 4.858968, 239.344662),
            (-25.3444, 131.0369, "2026-12-21", "08:00:00", 25.644899, 254.883308),
            (39.742476, -105.1786, "2003-10-17", "19:30:30", 39.873917, 194.340229),
            (0.0, 0.0, "2026-03-20", "12:00:00", 88.140231, 91.400374),
        ];
        for (lat, lon, date, time, hc, zn) in cases {
            let p = pos(lat, lon, date, time, 0.0);
            assert!(
                (p.true_elevation_deg - hc).abs() < 0.02,
                "{lat},{lon} {date} {time}: elevation {} vs USNO {hc}",
                p.true_elevation_deg
            );
            // Azimuth error grows as the sun nears the zenith (88 deg here): 0.02 deg of arc there is 0.6 deg of
            // azimuth, so compare the arc on the sky.
            let arc = ang_diff(p.azimuth_deg, zn) * p.true_elevation_deg.to_radians().cos();
            assert!(
                arc < 0.02,
                "{lat},{lon} {date} {time}: azimuth {} vs USNO {zn}",
                p.azimuth_deg
            );
        }
        // The same moment given as local time with its offset is the same sun.
        let a = pos(29.9792, 31.1342, "2026-12-21", "16:30", 2.0);
        let b = pos(29.9792, 31.1342, "2026-12-21", "14:30", 0.0);
        assert!((a.elevation_deg - b.elevation_deg).abs() < 1e-9 && (a.azimuth_deg - b.azimuth_deg).abs() < 1e-9);
        // Apparent = true + NOAA refraction: about 0.17 deg at 5 deg elevation (USNO lists 0.171).
        assert!((a.elevation_deg - a.true_elevation_deg - 0.171).abs() < 0.01);
    }

    /// Sunrise / solar noon / sunset against USNO's one-day table (local time, rounded to the minute there).
    #[test]
    fn rise_noon_set_match_usno() {
        let cases = [
            // Giza, December solstice
            (29.9792, 31.1342, "2026-12-21", 2.0, "06:47", "11:53", "17:00"),
            // Greenwich, June solstice (BST)
            (51.4769, -0.0005, "2026-06-21", 1.0, "04:43", "13:02", "21:21"),
            // Uluru (ACST)
            (-25.3444, 131.0369, "2026-12-21", 9.5, "05:52", "12:44", "19:35"),
            // Ahu Tongariki (Easter Island summer time)
            (-27.1258, -109.2769, "2026-12-21", -5.0, "07:20", "14:15", "21:11"),
            // Equator, March equinox
            (0.0, 0.0, "2026-03-20", 0.0, "06:04", "12:07", "18:11"),
        ];
        for (lat, lon, date, tz, rise, noon, set) in cases {
            let p = pos(lat, lon, date, "12:00", tz);
            let close = |got: Option<f64>, want: &str| {
                let w = parse_time(want).unwrap();
                got.is_some_and(|g| (g - w).abs() <= 1.0)
            };
            assert!(
                close(p.sunrise_min, rise),
                "{date} {lat}: sunrise {:?} vs {rise}",
                p.sunrise_min.map(format_clock)
            );
            assert!(
                close(Some(p.solar_noon_min), noon),
                "{date} {lat}: noon {} vs {noon}",
                format_clock(p.solar_noon_min)
            );
            assert!(
                close(p.sunset_min, set),
                "{date} {lat}: sunset {:?} vs {set}",
                p.sunset_min.map(format_clock)
            );
        }
        // Equinox noon at the equator: the sun within half a degree of the zenith.
        let p = pos(0.0, 0.0, "2026-03-20", "12:07", 0.0);
        assert!(p.elevation_deg > 89.5, "{}", p.elevation_deg);
        // Polar night and polar day: no sunrise.
        let night = pos(78.22, 15.65, "2026-12-21", "12:00", 1.0);
        assert!(night.sunrise_min.is_none() && !night.polar_day && night.elevation_deg < 0.0);
        let day = pos(78.22, 15.65, "2026-06-21", "00:30", 2.0);
        assert!(day.sunrise_min.is_none() && day.polar_day && day.elevation_deg > 0.0);
    }

    #[test]
    fn date_and_time_parsing() {
        assert_eq!(parse_date("2024-02-29").unwrap(), (2024, 2, 29));
        assert!(parse_date("2026-02-29").is_err());
        assert!(parse_date("2026-13-01").is_err());
        assert!(parse_date("21/12/2026").is_err());
        assert!(parse_date("1850-01-01").is_err());
        assert_eq!(parse_time("16:30").unwrap(), 990.0);
        assert_eq!(parse_time("06:05:30").unwrap(), 365.5);
        assert!(parse_time("24:00").is_err());
        assert!(parse_time("4pm").is_err());
        assert_eq!(format_clock(1019.6), "17:00");
    }

    #[test]
    fn sun_vector_convention() {
        let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-12);
        // East on the horizon is +X, north +Y, the zenith +Z.
        assert!(close(sun_vector(0.0, 90.0, 0.0), [1.0, 0.0, 0.0]));
        assert!(close(sun_vector(0.0, 0.0, 0.0), [0.0, 1.0, 0.0]));
        assert!(close(sun_vector(90.0, 123.0, 0.0), [0.0, 0.0, 1.0]));
        // north=90: geographic north is the scene's -X (+Y turned 90 deg counter-clockwise).
        assert!(close(sun_vector(0.0, 0.0, 90.0), [-1.0, 0.0, 0.0]));
    }

    /// The table-free optical depth integrator agrees with brute force, including rays that dip below their
    /// horizon from altitude.
    #[test]
    fn optical_depth_quadrature() {
        let atm = Atmosphere::new(3.0, [0.3; 3]);
        for (h, mu) in [
            (0.0, 1.0),
            (0.0, 0.05),
            (0.0, 0.0),
            (2000.0, -0.02),
            (20_000.0, -0.1),
            (60_000.0, 0.3),
        ] {
            let r = EARTH_RADIUS + h;
            let fast = atm.optical_depth(r, mu, 256);
            let end = dist_to_top(r, mu);
            let n = 400_000;
            let mut slow = [0.0; NL];
            for i in 0..n {
                let t = (i as f64 + 0.5) / n as f64 * end;
                let e = atm.extinction(advance(r, mu, t) - EARTH_RADIUS);
                for k in 0..NL {
                    slow[k] += e[k] * end / n as f64;
                }
            }
            for k in 0..NL {
                assert!(
                    (fast[k] - slow[k]).abs() <= 2e-3 * slow[k] + 1e-6,
                    "h={h} mu={mu}: {fast:?} vs {slow:?}"
                );
            }
        }
    }

    /// Clean air (turbidity 1) has the textbook vertical optical depths; turbidity sets visibility and the sun's
    /// colour: high sun near white, golden hour warm and dim.
    #[test]
    fn atmosphere_physics() {
        let clean = Atmosphere::new(1.0, [0.3; 3]);
        let tau = clean.optical_depth(EARTH_RADIUS, 1.0, 256);
        // Straight up through clean air: Rayleigh's column (0.108 at 550 nm, as lambda^-4), the trace of aerosol
        // left at turbidity 1, and ozone's 15 km tent.
        for k in 0..NL {
            let want = clean.rayleigh[k] * RAYLEIGH_HEIGHT * (1.0 - (-H_ATM / RAYLEIGH_HEIGHT).exp())
                + clean.mie_ext[k] * AEROSOL_HEIGHT
                + clean.ozone[k] * 15_000.0;
            assert!((tau[k] - want).abs() < 2e-3 * want, "band {k}: {} vs {want}", tau[k]);
        }
        assert!((RAYLEIGH_550 * RAYLEIGH_HEIGHT - 0.108).abs() < 0.001);
        // Sunlight above the atmosphere: luminance 1, the 5778 K black body's warm white in D65 Rec.709.
        let sun = clean.to_rgb(&[1.0; NL]);
        let lum = 0.2126 * sun[0] + 0.7152 * sun[1] + 0.0722 * sun[2];
        assert!((lum - 1.0).abs() < 0.01, "{sun:?}");
        assert!(
            (sun[1] / sun[0] - 0.88).abs() < 0.02 && (sun[2] / sun[0] - 0.82).abs() < 0.03,
            "{sun:?}"
        );
        let clear = Atmosphere::new(3.0, [0.3; 3]);
        assert!((clear.visibility() - 21_600.0).abs() < 400.0, "{}", clear.visibility());
        assert!(Atmosphere::new(8.0, [0.3; 3]).visibility() < 8000.0);
        let noon = clear.sun_irradiance(60.0);
        assert!(noon[0] > 3.5 && noon[0] < 4.5, "{noon:?}");
        assert!(noon[2] / noon[0] > 0.6, "high sun stays near white: {noon:?}");
        let gold = clear.sun_irradiance(5.0);
        assert!(gold[0] < 0.25 * noon[0], "golden hour is dim: {gold:?}");
        assert!(
            gold[1] / gold[0] < 0.5 && gold[2] / gold[0] < 0.15,
            "golden hour is warm: {gold:?}"
        );
        // Below the horizon nothing arrives.
        assert_eq!(clear.transmittance(0.0, -0.01), [0.0; 3]);
    }

    fn sky(sun_elev: f64, sun_az: f64, turbidity: f32) -> SkyModel {
        SkyModel::new(&Sky {
            sun_dir: sun_vector(sun_elev, sun_az, 0.0),
            turbidity,
            ground_albedo: [0.3; 3],
        })
    }

    /// The sky is blue overhead at midday, brightest around the sun, and turns warm near the sun at golden hour;
    /// the table's sun transmittance matches the direct integration that sets the sun light.
    #[test]
    fn sky_radiance_behaves() {
        let m = sky(50.0, 180.0, 3.0);
        let zen = m.radiance([0.0, 0.0, 1.0]);
        assert!(zen[2] > zen[1] && zen[1] > zen[0], "blue zenith: {zen:?}");
        let toward = m.radiance(sun_vector(30.0, 180.0, 0.0));
        let away = m.radiance(sun_vector(30.0, 0.0, 0.0));
        let lum = |c: Rgb| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!(lum(toward) > 2.0 * lum(away), "{toward:?} vs {away:?}");
        // Diffuse sky light on the ground against the direct sun: 10-45 % for clear to lightly hazy air (turbidity 3
        // is an aerosol optical depth of 0.2 at 550 nm, with ground bounce from albedo 0.3).
        let (w, h) = (128, 64);
        let px = m.bake_equirect(w, h);
        let solid = (2.0 * PI / w as f64) * (PI / h as f64);
        let mut e = 0.0;
        for j in 0..SkyModel::upper_rows(h) {
            let th = (j as f64 + 0.5) / h as f64 * PI;
            for p in &px[j * w..(j + 1) * w] {
                e += lum([p[0] as f64, p[1] as f64, p[2] as f64]) * th.cos().max(0.0) * th.sin() * solid;
            }
        }
        let direct = lum(m.atmosphere.sun_irradiance(50.0)) * 50f64.to_radians().sin();
        assert!(e / direct > 0.1 && e / direct < 0.45, "diffuse/direct {}", e / direct);
        let thin = sky(50.0, 180.0, 2.0).bake_equirect(w, h);
        assert!(
            thin[0][2] < px[0][2] * 1.5
                && thin.iter().map(|p| p[1]).sum::<f32>() < px.iter().map(|p| p[1]).sum::<f32>()
        );
        // Table vs direct transmittance at the ground, high and low sun.
        for elev in [50.0, 8.0, 2.0] {
            let mm = sky(elev, 180.0, 3.0);
            let a = mm.sun_transmittance_at_ground();
            let b = mm.atmosphere.transmittance(0.0, elev.to_radians().sin());
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() <= 0.01 * b[k] + 1e-6, "elev {elev}: {a:?} vs {b:?}");
            }
        }
        // Golden hour: the sky around the sun is warm, the sky overhead still blue but darker than at midday.
        let g = sky(3.0, 240.0, 3.0);
        let near = g.radiance(sun_vector(4.0, 240.0, 0.0));
        assert!(near[0] > near[2], "warm glow near a low sun: {near:?}");
        let gz = g.radiance([0.0, 0.0, 1.0]);
        assert!(lum(gz) < 0.5 * lum(zen), "{gz:?} vs {zen:?}");
    }

    /// Baking is deterministic and puts the sky's brightest texel next to the sun.
    #[test]
    fn sky_bake_is_deterministic_and_sun_aligned() {
        let m = sky(20.0, 135.0, 3.0);
        let (w, h) = (96, 48);
        let a = m.bake_equirect(w, h);
        let b = sky(20.0, 135.0, 3.0).bake_equirect(w, h);
        assert!(a
            .iter()
            .zip(&b)
            .all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits)));
        let (mut best, mut at) = (0.0f32, 0);
        for (k, p) in a.iter().enumerate() {
            let l = p[0] + p[1] + p[2];
            if l > best {
                best = l;
                at = k;
            }
        }
        let d = equirect_dir(at % w, at / w, w, h);
        let ang = dot(d, m.sun).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(ang < 6.0, "brightest texel {ang} deg from the sun");
    }
}
