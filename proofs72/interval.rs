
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

#[test]
fn review72_followed_subject_never_moves_relative_to_its_camera_at_a_cut() {
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(include_str!("../../../fixtures72/follow-cut.nb"), true).unwrap();
    let scene = &session.scene;
    let sample = |t| neoblender_kernel::evaluate_frame(scene, t);
    let eye = |pose: &EvaluatedFrame| crate::pathtracer::resolve_gpu_camera(scene, pose, 1.5).0.eye[0];
    for (time, expected) in [(0.,-3.),(0.25,-3.),(0.5,3.),(0.75,3.)] {
        let pose = sample(time);
        println!("t={time} camera={} target={} subject={}", eye(&pose),pose.camera_target[0],pose.scene_aabb.center().x);
        assert_eq!(pose.scene_aabb.center().x,expected);
        assert_eq!(eye(&pose),expected as f32);
    }
    for motion_steps in [2,1] {
        let options = VideoOptions { shutter:1., motion_steps, ..Default::default() };
        let plan = GpuShutter::new(scene,16,options);
        let Ok(steps) = plan.steps_at(0.) else { continue };
        let (ends,starts)=gpu_shutter_poses(0.,1.,steps,&sample);
        for (start,end) in starts.iter().zip(&ends) {
            println!("requested {motion_steps} planned {steps} frozen subject x={} camera {} -> {}", start.scene_aabb.center().x, eye(start), eye(end));
            assert_eq!(eye(start),eye(end),"camera pans while the followed geometry is held at the start");
        }
    }
}

#[test]
fn review72_decimal_cut_alignment() {
    let mut failed = vec![];
    for (duration,cut) in [(1.,0.5),(0.5,0.5),(0.1,0.1),(0.6,0.3),(0.8,0.4)] {
        let mut session = neoblender_dsl::SceneSession::new();
        let input=include_str!("../../../fixtures72/midcut.nb").replace("0..0.5", &format!("0..{cut}"));
        session.eval_script(&input, true).unwrap();
        let scene=&session.scene;
        let options=VideoOptions { shutter:duration, motion_steps:1,..Default::default() };
        let plan=GpuShutter::new(scene,16,options);
        let result=plan.steps_at(0.);
        println!("shutter {duration} actual {} cut {} -> {result:?}",plan.duration,cut);
        if let Ok(count)=result {
            let evaluate=|t| neoblender_kernel::evaluate_frame(scene,t);
            let (ends,starts)=gpu_shutter_poses(0.,plan.duration,count,&evaluate);
            for (a,b) in starts.iter().zip(ends.iter()) {
                assert_eq!(a.camera_optics.lens_mm,b.camera_optics.lens_mm,"step became a zoom");
            }
        } else {failed.push((duration,cut));}
    }
    assert!(failed.is_empty(),"representable cuts rejected: {failed:?}");
}

#[test]
fn review72_right_limit_after_nonzero_start() {
    let mut wrong=Vec::new();
    for (from,to) in [(0.,1.),(0.3,1.),(0.15,0.5)] {
        let mut session=neoblender_dsl::SceneSession::new();
        let text=include_str!("../../../fixtures72/step.nb").replace("0..1",&format!("{from}..{to}"));
        session.eval_script(&text,true).unwrap();
        let scene=&session.scene;
        let plan=GpuShutter::new(scene,16,VideoOptions {shutter:1.,motion_steps:1,..Default::default()});
        let steps=plan.steps_at(0.).unwrap();
        let evaluate=|t| neoblender_kernel::evaluate_frame(scene,t);
        let (ends,starts)=gpu_shutter_poses(0.,1.,steps,&evaluate);
        let a=starts[0].camera_optics.lens_mm.unwrap();
        let b=ends[0].camera_optics.lens_mm.unwrap();
        println!("Step {from}..{to}: first segment [{},{}] with lens {a} -> {b}",starts[0].frame,ends[0].frame);
        assert_eq!(evaluate(to).camera_optics.lens_mm,Some(96.));
        if a!=24. || b!=24. {wrong.push((from,to));}
    }
    assert!(wrong.is_empty(),"cut leaked into previous interval: {wrong:?}");
}

#[test]
fn review72_thirds_of_decimal_shutters() {
    let mut errors=vec![];
    for (duration,cut,expect) in [(0.3,0.1,1),(0.3,0.2,2),(0.6,0.2,1),(0.6,0.4,2),(0.9,0.3,1)] {
        let mut session=neoblender_dsl::SceneSession::new();
        session.eval_script(&include_str!("../../../fixtures72/midcut.nb").replace("0..0.5",&format!("0..{cut}")),true).unwrap();
        let scene=&session.scene;
        let options=VideoOptions{ shutter:duration,motion_steps:1,..Default::default() };
        let plan=GpuShutter::new(scene,3,options);
        let result=plan.steps_at(0.);
        println!("thirds shutter {duration} cut {cut} -> {result:?}");
        if let Ok(steps)=result {
            assert_eq!(steps,3);
            let (ends,starts)=gpu_shutter_poses(0.,plan.duration,steps,&|t|neoblender_kernel::evaluate_frame(scene,t));
            for (i,(a,b)) in starts.iter().zip(&ends).enumerate() {
                let lens=Some(if i<expect {24.} else {96.});
                assert_eq!(a.camera_optics.lens_mm,lens);
                assert_eq!(b.camera_optics.lens_mm,lens);
            }
        } else {
            errors.push((duration,cut));
        }
    }
    assert!(errors.is_empty(),"exact thirds rejected: {errors:?}");
}

#[test]
fn review72_cuts_after_frame_zero() {
    // Shift a single exposure and its cut by an integer number of frames.
    // Both the interval count and the side of each key should be invariant.
    let mut wrong=Vec::new();
    for (shift,cut) in [(0.,0.14),(1.,1.14),(2.,2.14),(10.,10.14)] {
        let mut session=neoblender_dsl::SceneSession::new();
        let text=include_str!("../../../fixtures72/midcut.nb").replace("frames=2","frames=12")
            .replace("0..0.5",&format!("{shift}..{cut}"));
        session.eval_script(&text,true).unwrap();
        let scene=&session.scene;
        for (duration,want) in [(0.14,1),(0.28,2),(0.42,3)] {
            let options=VideoOptions{shutter:duration,motion_steps:1,..Default::default()};
            let plan=GpuShutter::new(scene,16,options);
            let result=plan.steps_at(shift);
            println!("shift={shift} shutter={duration} cut={cut} plan={result:?}");
            if let Ok(count)=result {
                assert_eq!(count,want);
                let (ends,starts)=gpu_shutter_poses(shift,plan.duration,count,&|t|neoblender_kernel::evaluate_frame(scene,t));
                for (i,(a,b)) in starts.iter().zip(ends.iter()).enumerate() {
                    let lens=Some(if i==0{24.}else{96.});
                    assert_eq!(a.camera_optics.lens_mm,lens);
                    assert_eq!(b.camera_optics.lens_mm,lens);
                }
            } else {wrong.push((shift,duration,cut));}
        }
    }
    assert!(wrong.is_empty(),"integer timeline translation changed the cut: {wrong:?}");
}
