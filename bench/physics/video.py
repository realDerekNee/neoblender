from fixtures import *
from build import build as compile_branch, work, here
import sys
v=scene(dict(slider=block(-.076,-.28,0,.076,.28,.50,mat([.87,.03,.02],ior=1.5,roughness=.24)),
             floor=plane(0,mat(.58),-3,3,-3,3)),
        [lamp(-.58,.34,1.5,.3,9)],env=.035,lens=44,eye=(0,-2,1.58),aim=(0,0,.14),up=(0,0,1))
(work/'motion.json').write_text(json.dumps(v))
for name in sys.argv[1:]:
    if name=='video-10x':
        call='''let mut stats=AnimRenderStats::default();
        let mut file=std::fs::File::create(format!("{out}/candidate.rgba")).unwrap();
        video::render_transport_rgba(&scene,&frames,[w,h],4,&std::env::var("PHYS_SPEC").unwrap_or_else(|_|"16,queue1".into()),&mut file,&mut stats).unwrap();'''
    elif name=='video-denoise':
        call='''let stats=render_video_mp4_on_device(&scene,&frames,None,w,h,
        VideoMode::PathTrace{samples:64,denoise:true},VideoOptions::default(),RenderDevice::Gpu,
        std::path::Path::new(&format!("{out}/candidate.mp4"))).unwrap();'''
    else: raise ValueError(name)
    main=(here/'probe.rs').read_text().split('fn main()')[0]
    main+=(here/'motion.rs').read_text().replace('// RENDER_VIDEO',call)
    main+='''fn main() {
        let args:Vec<String>=std::env::args().collect();
        motion(&serde_json::from_reader(std::fs::File::open(&args[1]).unwrap()).unwrap(),&args[2]);
    }'''
    compile_branch(name,main)
