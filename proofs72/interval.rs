
#[test]
fn review72_cut_inside_shutter() {
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(include_str!("../../../fixtures72/midcut.nb"), true).unwrap();
    let sample = |t| neoblender_kernel::evaluate_frame(&session.scene, t);
    let (ends, starts) = gpu_shutter_poses(0., 1., 2, &sample);
    let focal = |p: &EvaluatedFrame| p.camera_optics.lens_mm.unwrap();
    assert_eq!(focal(&sample(0.25)), 24.);
    assert_eq!(focal(&sample(0.5)), 96.);
    // The same adjacent pair passed to Metal and CUDA in try_trace_frame.
    let sf0 = &starts[0];
    let sf1 = &ends[0];
    assert_eq!(focal(&starts[1]),96.);
    assert_eq!(focal(&ends[1]),96.);
    println!("interval [0, .5) endpoints {} -> {}, timeline midpoint {}", focal(sf0), focal(sf1), focal(&sample(0.25)));
    assert_eq!(focal(sf1), focal(&sample(0.5f64.next_down())), "preceding span must hold 24 mm to the cut");
}

#[test]
fn review72_public_frame_and_timeline_controls() {
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(include_str!("../../../fixtures72/zoom.nb"), true).unwrap();
    let scene = &session.scene;
    let sample = |t| neoblender_kernel::evaluate_frame(scene,t);
    let (start,mid,end) = (sample(0.),sample(0.5),sample(1.));
    let render = |last: Option<&EvaluatedFrame>, poses: &[EvaluatedFrame]| {
        let mut renderer = AnimSequenceRenderer::new(scene,&start,96,64,2,false,false);
        renderer.render_frame(scene,&start,last,poses,0).rgba
    };
    let sharp = render(None,&[]);
    let supplied = render(Some(&end),std::slice::from_ref(&start));
    let midpoint = render(None,std::slice::from_ref(&mid));
    let changed = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a,b)|a != b).count();
    assert_ne!(sharp,midpoint);
    println!("one supplied start + camera end: {} pixels vs start, {} vs midpoint",changed(&supplied,&sharp),changed(&supplied,&midpoint));
    let with_mid = render(Some(&end),std::slice::from_ref(&mid));
    println!("one supplied midpoint + camera end: {} pixels vs start, {} vs midpoint",changed(&with_mid,&sharp),changed(&with_mid,&midpoint));
    assert_eq!(with_mid,midpoint);
    let recovered = cpu_poses(&start,None,Some(&sample),1.,1,2).next().unwrap();
    assert_eq!(recovered.camera_optics.lens_mm,Some(60.));
    assert_eq!(render(None,&[recovered]),midpoint);
}
