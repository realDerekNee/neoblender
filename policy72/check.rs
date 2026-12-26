
#[cfg(test)]
mod review72_routes {
    use neoblender_render::{VideoMode, VideoOptions, temporal::CameraFrame};

    #[derive(Default)]
    struct Repairs;
    // PLAN
    impl Plan {
        // LAYOUT
    }
    fn shot_size([w,h]:[u32;2]) -> Result<(),String> {
        let frame = CameraFrame {
            eye: [0.,0.,0.], fwd: [0.,1.,0.], right: [1.,0.,0.], up: [0.,0.,1.],
            half_w: 0.5, half_h: 0.5*h as f32/w as f32,
        };
        let frames = vec![frame;3];
        let scale = 1.25_f32;
        let k = 1usize;
        // LIMITS
        Plan::layout(frames,k,[w,h],scale).map(drop)
    }
    fn preflight([w,h]:[u32;2], last:u32, env:&[(&str,&str)]) -> Result<(),String> {
        super::check_movie_filter_size((w,h),
            VideoMode::PathTrace{ samples:8, denoise:true },
            VideoOptions::default(),
            super::MovieClip { range: &(0u32..=last).into(), has_visibility:false, gif:false },
            ||true,
            |key| env.iter().find(|(name,_)| *name == key).map(|(_,s)|s.to_string()), ||shot_size([w,h]))
    }
    #[test]
    fn shot_dimensions_are_checked_before_writing_companions() {
        let mut bad = vec![];
        for dims in [[96,64],[2,8],[2560,1440],[3840,2160]] {
            let cli = preflight(dims,2,&[("ANIM_SHOT","1")]);
            let layout = shot_size(dims);
            println!("shot {dims:?} CLI {cli:?}, planner {layout:?}");
            if cli.is_ok() != layout.is_ok() { bad.push(dims); }
        }
        assert!(bad.is_empty(), "companions may be published before shot rejection for {bad:?}");
    }
    #[test]
    fn short_temporal_clip_is_an_independent_still_sequence() {
        // video_temporal::render returns render_stills unconditionally for <3 frames.
        // --mp4-range 0:0, 8 spp, zero shutter, explicit Metal NN. The still
        // filter may use tiled OIDN on a size error. Compare identical routes.
        let check = |v,last| preflight([2162,2160],last,&[("VIDEO_DENOISE",v),("DENOISER","metal")]);
        let still = check("still",0);
        let temporal = check("temporal",0);
        println!("one frame CLI temporal {temporal:?}, CLI still {still:?}");
        assert!(temporal.is_ok() && still.is_ok());
        assert!(check("temporal",1).is_ok());
        assert!(check("temporal",2).is_err());
    }
}
