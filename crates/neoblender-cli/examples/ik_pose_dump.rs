// Dump NeoBlender's evaluated rig joints per frame as JSON (IK parity against Blender, see bench/ik_parity.py).
//   cargo run --release -p neoblender-cli --example ik_pose_dump -- <scene.nb | scene.json> <out.json> [f0 f1]
// `scene.json` is NeoBlender IR, e.g. from `neoblender bpy script.py --native-only --ir scene.json`.
use serde_json::{json, Map, Value};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ik_pose_dump <scene.nb|scene.json> <out.json> [f0 f1]");
        std::process::exit(2);
    }
    let src = std::fs::read_to_string(&args[1]).expect("read scene");
    let scene: neoblender_ir::Scene = if args[1].ends_with(".json") {
        serde_json::from_str(&src).expect("parse IR json")
    } else {
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(&src, true).expect("eval script");
        session.scene
    };
    let f0: u32 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(scene.timeline.start_frame);
    let f1: u32 = args
        .get(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(scene.timeline.end_frame);
    let mut frames = Map::new();
    for f in f0..=f1 {
        let ev = neoblender_kernel::evaluate_frame(&scene, f64::from(f));
        let mut rigs: Map<String, Value> = Map::new();
        for ((rig, bone), (delta, head, tail)) in &ev.bone_world {
            let rot: Vec<Vec<f64>> = (0..3).map(|r| (0..3).map(|c| delta.cols[c][r]).collect()).collect();
            let entry = rigs.entry(rig.clone()).or_insert_with(|| Value::Object(Map::new()));
            entry
                .as_object_mut()
                .unwrap()
                .insert(bone.clone(), json!({"head": head, "tail": tail, "delta": rot}));
        }
        for track in &scene.animations {
            if let neoblender_ir::AnimChannel::IkTarget { tip_bone, .. } = &track.channel {
                if let (Some(v), Some(Value::Object(rig))) =
                    (track.sample(f64::from(f)), rigs.get_mut(&track.target_id))
                {
                    let t = rig.entry("__ik_targets__").or_insert_with(|| Value::Object(Map::new()));
                    t.as_object_mut().unwrap().insert(tip_bone.clone(), json!(v));
                }
            }
        }
        frames.insert(f.to_string(), Value::Object(rigs));
    }
    let out = json!({"engine": "neoblender", "frames": frames});
    std::fs::write(&args[2], serde_json::to_vec(&out).unwrap()).expect("write json");
    eprintln!("ik_pose_dump: {} frames -> {}", f1 + 1 - f0, args[2]);
}
