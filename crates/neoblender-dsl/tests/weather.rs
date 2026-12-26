use neoblender_dsl::SceneSession;
use neoblender_ir::{EnvPreset, LightKind};

#[test]
fn each_weather_rig_owns_one_key_and_distinct_ambient_light() {
    let mut s = SceneSession::new();
    s.eval_script(
        "light_area(\"shop\",pos=(1,-3,3),target=(0,0,0),size=(2,2),energy=60)",
        true,
    )
    .unwrap();
    for (name, preset) in [
        ("dawn", EnvPreset::Dawn),
        ("noon", EnvPreset::Noon),
        ("overcast", EnvPreset::CloudBank),
        ("night", EnvPreset::Moonlit),
    ] {
        s.eval_script(&format!("weather(\"{name}\")"), false).unwrap();
        assert_eq!(s.scene.lights.len(), 2);
        assert_eq!(s.scene.environment.preset, preset);
        assert!(s.scene.environment.sky.is_none());
        assert!(s.scene.lights.iter().any(|l| l.id == "shop" && l.energy == 60.));
        let k = s.scene.lights.iter().find(|l| l.id == "weather_key").unwrap();
        let LightKind::Sun { direction, angle_deg } = &k.kind else {
            panic!()
        };
        assert!(direction[2] < 0.);
        match name {
            "dawn" => assert!(k.color[0] > 2. * k.color[2] && direction[2] > -0.4),
            "noon" => assert!(direction[2] < -0.8),
            "overcast" => assert!(*angle_deg > 20.),
            "night" => assert!(k.color[0] < k.color[2] && k.energy < 1.),
            _ => unreachable!(),
        }
    }
}
#[test]
fn rotate_the_key_without_moving_the_camera_or_multiplying_lights() {
    let mut s = SceneSession::new();
    s.eval_script(
        "weather(\"noon\")\nweather(\"dawn\",azimuth=90,strength=0.6,energy=4)",
        true,
    )
    .unwrap();
    assert_eq!(s.scene.environment.strength, 0.6);
    assert_eq!(s.scene.lights.len(), 1);
    let key = &s.scene.lights[0];
    assert_eq!(key.energy, 4.);
    let LightKind::Sun { direction, .. } = &key.kind else {
        panic!()
    };
    assert!(direction[0] < -0.9 && direction[1].abs() < 1e-9);
    assert!(s.scene.cameras.is_empty());
}
#[test]
fn weather_validates_before_replacing_the_world() {
    let mut s = SceneSession::new();
    s.eval_script("weather(\"night\")", true).unwrap();
    for arg in [
        "\"fog\"",
        "\"noon\",intensity=1",
        "\"noon\",energy=-1",
        "\"noon\",strength=-1",
        "\"noon\",2",
    ] {
        assert!(s.eval_script(&format!("weather({arg})"), false).is_err());
        assert_eq!(s.scene.environment.preset, EnvPreset::Moonlit);
        assert_eq!(s.scene.lights.len(), 1);
    }
}
