
#[cfg(all(test, feature = "cuda"))]
#[test]
fn review72_visibility_survives_animation_upload() {
    let mut failures = Vec::new();
    for (name, mask) in [
        ("visible",""),
        ("camera", r#"ray_visibility("cover",camera=false)"#),
        ("shadow", r#"ray_visibility("cover",shadow=false)"#),
        ("light", r#"ray_visibility("key",glossy=false)"#),
    ] {
        let mut session=neoblender_dsl::SceneSession::new();
        let script=format!(r#"timeline(fps=24,frames=2)
cover=box(1,1,1)
other=box(1,1,1) | move(2,0,0)
light_area("key",pos=(0,-3,3),target=(0,0,0),size=(1,1),energy=50)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
{mask}
"#);
        session.eval_script(&script,true).unwrap();
        let scene=&session.scene;
        let frame=neoblender_kernel::evaluate_frame(scene,0.);
        let (still,..)=prepare_still(scene,&frame,&PathTraceOptions::default(),false,false,|_,_|{});
        let expected=still.validate_cuda_visibility().is_err();
        assert_eq!(expected,!mask.is_empty());
        let hidden=still.tris.iter().filter(|t|still.mats[t.mat_idx as usize].m.ray_hidden!=0).count();
        for (route,inc) in [
            ("cuda",crate::bvh::IncrementalSceneTris::new(scene,&frame)),
            ("metal",crate::bvh::IncrementalSceneTris::for_metal(scene,&frame)),
        ] {
            let masked=inc.tris.iter().filter(|t|inc.materials[t.mat_idx as usize].ray_hidden!=0).count();
            let rejected=anim_ctx(scene,&inc,24).validate_cuda_visibility().is_err();
            println!("{name} {route} still masked {hidden}/{} animation {masked}/{} cuda check still={expected} anim={rejected}",still.tris.len(),inc.tris.len());
            if masked!=hidden || expected!=rejected {failures.push((name,route));}
        }
    }
    assert!(failures.is_empty(),"animation dropped visibility: {failures:?}");
}
