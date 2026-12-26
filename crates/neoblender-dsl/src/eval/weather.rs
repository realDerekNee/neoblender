//! A weather call owns one directional light and a disc-free environment.
//! No camera, object bounds, geometry, exposure or local practicals are changed.
use super::{EvalArgs, SceneSession, Value};
use neoblender_ir::{EnvPreset, Environment, Light, LightKind};

impl SceneSession {
    pub(super) fn weather(&mut self, a: &EvalArgs) -> Result<Value, String> {
        if a.pos.len() > 1 || (!a.pos.is_empty() && a.kw.contains_key("preset")) {
            return Err("weather: give one preset, e.g. weather(\"dawn\", azimuth=-60)".into());
        }
        for key in a.kw.keys() {
            if !matches!(key.as_str(), "preset" | "azimuth" | "strength" | "energy") {
                return Err(format!(
                    "weather: unknown {key}=. Use azimuth= in degrees, strength= for sky fill or energy= for the key"
                ));
            }
        }
        let preset = a.str_or(0, "preset", "")?;
        // Elevation and angular diameter in degrees. Colour is linear.
        let (world, elevation, diameter, angle, fill, energy, tint): (_, f64, _, _, _, _, _) =
            match preset.to_ascii_lowercase().as_str() {
                "dawn" | "morning" | "sunrise" => (EnvPreset::Dawn, 13., 1.6, -62., 0.68, 5.65, [1., 0.568, 0.273]),
                "noon" | "midday" => (EnvPreset::Noon, 57., 1.2, -43., 0.81, 4.65, [1., 0.936, 0.822]),
                "overcast" | "cloudy" => (EnvPreset::CloudBank, 38., 47., -55., 0.70, 2.05, [1., 0.98, 0.95]),
                "night" | "moonlit" => (EnvPreset::Moonlit, 34., 9., 57., 1., 0.62, [0.43, 0.625, 1.]),
                _ => {
                    return Err(format!(
                        "weather: unknown preset '{preset}'. Choose dawn, noon, overcast or night"
                    ))
                }
            };
        let level = |name: &str, default: f64| -> Result<f32, String> {
            let v = a.f64_or(99, name, default)? as f32;
            if !v.is_finite() || v < 0. {
                return Err(format!("weather: {name}= must be finite and non-negative"));
            }
            Ok(v)
        };
        let strength = level("strength", fill)?;
        let energy = level("energy", energy)?;
        let azimuth = a.f64_or(99, "azimuth", angle)?;
        if !azimuth.is_finite() {
            return Err("weather: azimuth= must be a finite angle in degrees".into());
        }
        let (s, c) = (azimuth % 360.).to_radians().sin_cos();
        let (h, r) = elevation.to_radians().sin_cos();
        let prev = &self.scene.environment;
        self.scene.environment = Environment {
            preset: world,
            strength,
            look: prev.look,
            grade: prev.grade.clone(),
            bloom: prev.bloom.clone(),
            ..Environment::default()
        };
        self.sky_sun = None;
        self.sky_line = 0;
        self.push_light(
            "weather",
            Light {
                id: "weather_key".to_string(),
                kind: LightKind::Sun {
                    direction: [-s * r, c * r, -h],
                    angle_deg: diameter,
                },
                energy,
                color: tint,
            },
            None,
        );
        Ok(Value::Unit)
    }
}
