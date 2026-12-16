//! A sun placed by place and time (`light_sun(lat=, lon=, date=, time=, utc=)`), the physical sky that follows it
//! (`env("sky")`) and haze / ground fog (`visibility=`, `ground_fog=`), through the DSL.

use neoblender_dsl::SceneSession;
use neoblender_ir::sky::{solar_position, sun_vector, Atmosphere};
use neoblender_ir::{EnvPreset, Light, LightKind};

const GIZA: &str = "lat=29.9792, lon=31.1342, date=\"2026-12-21\", time=\"16:30\", utc=2";

fn eval(src: &str) -> SceneSession {
    let mut s = SceneSession::new();
    s.eval_script(src, true).unwrap_or_else(|e| panic!("{e}\n{src}"));
    s
}

fn err(src: &str) -> String {
    SceneSession::new().eval_script(src, true).expect_err(src)
}

fn sun<'a>(s: &'a SceneSession, id: &str) -> (&'a Light, [f64; 3], f64) {
    let l = s.scene.lights.iter().find(|l| l.id == id).expect("sun light");
    let LightKind::Sun { direction, angle_deg } = l.kind else {
        panic!("not a sun")
    };
    (l, direction, angle_deg)
}

fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < tol)
}

#[test]
fn sun_by_place_and_time() {
    let s = eval(&format!("light_sun(\"sun\", {GIZA})"));
    let (l, dir, angle) = sun(&s, "sun");
    let p = solar_position(29.9792, 31.1342, 2026, 12, 21, 16.5 * 60.0, 2.0);
    let toward = sun_vector(p.elevation_deg, p.azimuth_deg, 0.0);
    assert!(close(dir, toward.map(|v| -v), 1e-12), "{dir:?} vs {toward:?}");
    // Low in the west-south-west: +X east, +Y north.
    assert!(
        toward[0] < -0.4 && toward[1] < -0.4 && toward[2] > 0.0 && toward[2] < 0.1,
        "{toward:?}"
    );
    assert_eq!(angle, 0.53, "the real sun's angular size");
    // Colour and energy: the default sky's air at that elevation, red-heavy and dim (golden hour).
    let e = Atmosphere::new(2.2, [0.3; 3]).sun_irradiance(p.elevation_deg);
    assert!((l.energy as f64 - e[0]).abs() < 1e-5, "{} vs {e:?}", l.energy);
    assert!(
        l.color[0] == 1.0 && l.color[1] < 0.6 && l.color[2] < 0.2,
        "{:?}",
        l.color
    );
    assert!(l.energy < 1.0);
    assert!(s.warnings().is_empty(), "{:?}", s.warnings());
    // A high sun is brighter and whiter.
    let noon = eval("light_sun(\"sun\", lat=29.9792, lon=31.1342, date=\"2026-06-21\", time=\"12:30\", utc=3)");
    let (n, ..) = sun(&noon, "sun");
    assert!(n.energy > 3.0 && n.color[2] > 0.6, "{} {:?}", n.energy, n.color);
    // Given energy / colour are kept.
    let given = eval(&format!("light_sun(\"sun\", {GIZA}, energy=2, color=#ffffff, angle=1)"));
    let (g, _, ga) = sun(&given, "sun");
    assert_eq!((g.energy, g.color, ga), (2.0, [1.0, 1.0, 1.0], 1.0));
}

#[test]
fn north_turns_the_sun_with_the_scene() {
    let a = eval(&format!("light_sun(\"sun\", {GIZA})"));
    let b = eval(&format!("light_sun(\"sun\", {GIZA}, north=90)"));
    let (_, da, _) = sun(&a, "sun");
    let (_, db, _) = sun(&b, "sun");
    // Turning the scene 90 deg counter-clockwise turns the light with it.
    assert!(close(db, [-da[1], da[0], da[2]], 1e-12), "{da:?} {db:?}");
}

#[test]
fn utc_defaults_to_mean_solar_time_with_a_warning() {
    let s = eval("light_sun(\"sun\", lat=0, lon=30, date=\"2026-03-20\", time=\"12:00\")");
    assert!(
        s.warnings()
            .iter()
            .any(|w| w.contains("no utc=") && w.contains("UTC+2.00")),
        "{:?}",
        s.warnings()
    );
    let (_, dir, _) = sun(&s, "sun");
    assert!(
        -dir[2] > 0.99,
        "mean solar noon at the equinox, equator: sun overhead ({dir:?})"
    );
    // tz= is the same as utc=; hours as a number are accepted for time=.
    let a = eval(&format!("light_sun(\"sun\", {})", GIZA.replace("utc=", "tz=")));
    let b = eval("light_sun(\"sun\", lat=29.9792, lon=31.1342, date=\"2026-12-21\", time=16.5, utc=2)");
    assert_eq!(sun(&a, "sun").1, sun(&b, "sun").1);
}

#[test]
fn sky_follows_the_sun_light() {
    // env before or after the sun: the same world.
    let a = eval(&format!("env(\"sky\")\nlight_sun(\"sun\", {GIZA})"));
    let b = eval(&format!("light_sun(\"sun\", {GIZA})\nenv(\"sky\")"));
    assert_eq!(a.scene.environment, b.scene.environment);
    assert_eq!(a.scene.environment.preset, EnvPreset::Sky);
    let sky = a.scene.environment.sky.clone().unwrap();
    let (_, dir, _) = sun(&a, "sun");
    assert!(close(sky.sun_dir, dir.map(|v| -v), 1e-12));
    assert_eq!(sky.turbidity, 2.2);
    // The sky brings the haze of its own air.
    let haze = a.scene.environment.haze.clone().unwrap();
    assert!((haze.visibility as f64 - Atmosphere::new(2.2, [0.3; 3]).visibility()).abs() < 1.0);
    assert_eq!(haze.fog_visibility, 0.0);
    // A plain sun works too, and later turns move the sky along.
    let mut s = eval("light_sun(\"key\", dir=(0, 1, -1))\nenv(\"sky\", turbidity=4, ground=#808080)");
    let sky = s.scene.environment.sky.clone().unwrap();
    assert!(
        close(sky.sun_dir, [0.0, -(0.5f64.sqrt()), 0.5f64.sqrt()], 1e-12),
        "{:?}",
        sky.sun_dir
    );
    s.eval_script("light_sun(\"key\", dir=(1, 0, -1))", false).unwrap();
    let sky = s.scene.environment.sky.clone().unwrap();
    assert!(
        close(sky.sun_dir, [-(0.5f64.sqrt()), 0.0, 0.5f64.sqrt()], 1e-12),
        "{:?}",
        sky.sun_dir
    );
    // Several suns: the geographic one, or the one named with sun=.
    let g = eval(&format!(
        "light_sun(\"rim\", dir=(0,0,-1))\nlight_sun(\"sun\", {GIZA})\nenv(\"sky\")"
    ));
    assert!(close(
        g.scene.environment.sky.clone().unwrap().sun_dir,
        sun(&g, "sun").1.map(|v| -v),
        1e-12
    ));
    let n = eval(&format!(
        "light_sun(\"rim\", dir=(0,0,-1))\nlight_sun(\"sun\", {GIZA})\nenv(\"sky\", sun=\"rim\")"
    ));
    assert!(close(
        n.scene.environment.sky.clone().unwrap().sun_dir,
        [0.0, 0.0, 1.0],
        1e-12
    ));
}

#[test]
fn hazier_air_makes_a_redder_dimmer_sun() {
    let clear = eval(&format!("light_sun(\"sun\", {GIZA})\nenv(\"sky\", turbidity=2)"));
    let hazy = eval(&format!("light_sun(\"sun\", {GIZA})\nenv(\"sky\", turbidity=6)"));
    let (c, ..) = sun(&clear, "sun");
    let (h, ..) = sun(&hazy, "sun");
    assert!(h.energy < c.energy && h.color[1] < c.color[1], "{c:?} vs {h:?}");
    // strength= scales the sun with the sky.
    let bright = eval(&format!(
        "light_sun(\"sun\", {GIZA})\nenv(\"sky\", turbidity=2, strength=2)"
    ));
    assert!((sun(&bright, "sun").0.energy - 2.0 * c.energy).abs() < 1e-5);
    // Replacing the sun by another kind of light ends its place-and-time link (no stale updates, no panic).
    let mut s = eval(&format!("light_sun(\"sun\", {GIZA})"));
    s.eval_script("light_point(\"sun\", pos=(0,0,3), energy=50)", false)
        .unwrap();
    assert_eq!(s.scene.lights.len(), 1);
    assert_eq!(s.scene.lights[0].energy, 50.0);
}

#[test]
fn haze_and_ground_fog_on_any_world() {
    let s = eval("env(\"overcast\", visibility=800, ground_fog=40, fog_height=3)");
    let h = s.scene.environment.haze.clone().unwrap();
    assert_eq!((h.visibility, h.fog_visibility, h.fog_height), (800.0, 40.0, 3.0));
    assert!(s.scene.environment.sky.is_none());
    let off = eval(&format!("light_sun(\"sun\", {GIZA})\nenv(\"sky\", visibility=0)"));
    assert!(off.scene.environment.haze.is_none());
    assert!(eval("env(\"overcast\")").scene.environment.haze.is_none());
}

#[test]
fn errors_say_what_to_change() {
    let below = err("light_sun(\"sun\", lat=29.9792, lon=31.1342, date=\"2026-12-21\", time=\"19:00\", utc=2)");
    assert!(
        below.contains("below the horizon") && below.contains("sunrise 06:47") && below.contains("sunset 17:00"),
        "{below}"
    );
    let polar = err("light_sun(\"sun\", lat=78.2, lon=15.6, date=\"2026-12-21\", time=\"12:00\", utc=1)");
    assert!(polar.contains("polar night"), "{polar}");
    assert!(err("light_sun(\"sun\", lat=29.9, lon=31.1, date=\"2026-12-21\")").contains("missing time="));
    assert!(
        err("light_sun(\"sun\", lat=95, lon=31.1, date=\"2026-12-21\", time=\"12:00\", utc=2)").contains("latitude")
    );
    assert!(
        err("light_sun(\"sun\", lat=29.9, lon=31.1, date=\"2026-02-30\", time=\"12:00\", utc=2)").contains("28 days")
    );
    assert!(
        err("light_sun(\"sun\", lat=29.9, lon=31.1, date=\"2026-12-21\", time=\"25:00\", utc=2)").contains("HH:MM")
    );
    assert!(
        err("light_sun(\"sun\", lat=29.9, lon=31.1, date=\"2026-12-21\", time=\"12:00\", utc=20)").contains("-12..14")
    );
    assert!(
        err("light_sun(\"sun\", lat=29.9, lon=31.1, date=\"2026-12-21\", time=\"12:00\", utc=2, tz=2)")
            .contains("give one")
    );
    assert!(err(&format!("light_sun(\"sun\", {GIZA}, dir=(0,0,-1))")).contains("both place the sun"));
    assert!(err("env(\"sky\")").contains("there is none"));
    assert!(err("light_sun(\"a\", dir=(0,0,-1))\nlight_sun(\"b\", dir=(1,0,-1))\nenv(\"sky\")").contains("sun=\"a\""));
    assert!(err("light_sun(\"sun\", dir=(0,0,-1))\nenv(\"sky\", sun=\"moon\")").contains("unknown sun light 'moon'"));
    assert!(err("light_sun(\"sun\", dir=(0,0,-1))\nenv(\"sky\", turbidity=12)").contains("turbidity"));
    assert!(err("env(\"overcast\", turbidity=3)").contains("only applies to env(\"sky\")"));
    assert!(err("env(\"overcast\", fog_height=3)").contains("ground_fog="));
    assert!(err("env(\"overcast\", visibility=-5)").contains("distance"));
    // All or nothing: a failed script leaves the session as it was.
    let mut s = eval("env(\"overcast\")");
    assert!(s.eval_script("env(\"sky\")", false).is_err());
    assert_eq!(s.scene.environment.preset, EnvPreset::Overcast);
}

#[test]
fn scripts_without_the_new_features_serialize_as_before() {
    let s = eval("env(\"sunset\", strength=0.8)\nlight_sun(\"sun\", dir=(-0.6,-0.5,-1), energy=3.5)\nb = box(1,1,1)");
    let json = serde_json::to_string(&s.scene).unwrap();
    assert!(!json.contains("\"sky\"") && !json.contains("\"haze\""), "{json}");
    let (l, _, angle) = sun(&s, "sun");
    assert_eq!((l.energy, l.color, angle), (3.5, [1.0, 0.96, 0.90], 1.5));
}
