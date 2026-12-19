from build import build,here
s=(here/'probe.rs').read_text().replace('render_pathtrace_with_stats(&scene, &frame, &opts)', '''{
    use neoblender_render::pathtracer::{PreparedMetalStill, StillLimits};
    let mut still=PreparedMetalStill::new(&scene,&frame,&opts,[0.;2],0.,&[]).unwrap();
    if std::env::var_os("NB_UNFILTERED").is_some() {
        still=still.with_limits(StillLimits{bounces:[4,4,12],clamp:[0.,if std::env::var_os("NB_KEEPCLAMP").is_some(){10.}else{0.}],
              blur_glossy:if std::env::var_os("NB_KEEPBLUR").is_some(){1.}else{0.},
              filter_scale:1.,ao_bounces:0,ao_distance:1.},&Default::default()).unwrap();
    }
    still.render(opts.samples,opts.seed,opts.denoise).unwrap()
}''')
build("production-scenes",s)
