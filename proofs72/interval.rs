
#[test]
fn review72_cut_inside_shutter() {
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(include_str!("../../../fixtures72/midcut.nb"), true).unwrap();
    let sample = |t| neoblender_kernel::evaluate_frame(&session.scene, t);
    let (end, starts) = gpu_shutter_poses(0., 1., 2, &sample);
    let focal = |p: &EvaluatedFrame| p.camera_optics.lens_mm.unwrap();
    assert_eq!(focal(&sample(0.25)), 24.);
    assert_eq!(focal(&sample(0.5)), 96.);
    // The same adjacent pair passed to Metal and CUDA in try_trace_frame.
    let sf0 = &starts[0];
    let sf1 = starts.get(1).or(Some(&end)).unwrap();
    println!("interval [0, .5) endpoints {} -> {}, timeline midpoint {}", focal(sf0), focal(sf1), focal(&sample(0.25)));
    assert_eq!(focal(sf1), focal(&sample(0.5f64.next_down())), "preceding span must hold 24 mm to the cut");
}
