#[test]
#[ignore]
fn study_glass_energy() {
    let prefix = std::env::var("NB_DUMP_AOV").unwrap();
    let spp=std::env::var("N_STUDY").unwrap_or("512".into()).parse().unwrap();
    let cases=std::env::var("STUDY_CASES").unwrap();
    for case in cases.split(';') {
        let mut iter=case.split(',');
        let name=iter.next().unwrap();
        let x=iter.next().unwrap().parse().unwrap();
        let y=iter.next().unwrap().parse().unwrap();
        let mut session=neoblender_dsl::SceneSession::new();
        session.eval_script(&std::fs::read_to_string(format!("target/vol5/film/{name}/035.nb")).unwrap(),true).unwrap();
        let scene=&session.scene;
        let ev=neoblender_kernel::evaluate_frame(scene,scene.timeline.start_frame as f64);
        for id in std::env::var("STUDY_MODES").unwrap().split(',') {
            super::STUDY.store(id.parse().unwrap(),std::sync::atomic::Ordering::Relaxed);
            let opts=PathTraceOptions{width:1920,height:1080,window:Some(PixelRect{x,y,w:12,h:12}),samples:spp,denoise:false,seed:1237,device:RenderDevice::Cpu,..Default::default()};
            let (_,stats)=render_pathtrace_with_stats(scene,&ev,&opts);
            assert_eq!(stats.device,"cpu");
            let bytes=std::fs::read(format!("{prefix}.aov")).unwrap();
            assert_eq!(bytes.len(),8+144*36);
            let mut mean=[0f64;3];
            for (i,v) in bytes[8..8+144*12].chunks_exact(4).enumerate(){
                let y=f32::from_le_bytes(v.try_into().unwrap());
                assert!(y.is_finite());
                mean[i%3]+=y as f64/144.;
            }
            println!("STUDY {name} {x} {y} {id} {spp} {} {} {}",mean[0],mean[1],mean[2]);
        }
    }
}
