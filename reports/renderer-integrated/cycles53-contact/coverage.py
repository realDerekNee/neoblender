"""Count actual overlay candidates in native R27b geometry. No rendering or Metal device."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
BASE = "bf8b8255d120fdc58d7868630535fa0b204eac53"
PROBE = r'''
#[test]
fn native_overlay_census() {
    let args = std::fs::read(std::env::var("CENSUS_JOBS").unwrap()).unwrap();
    let jobs: Vec<(String,String,u32,u32,Vec<u32>)> = serde_json::from_slice(&args).unwrap();
    for (name, path, w, h, frames) in jobs {
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(&std::fs::read_to_string(path).unwrap(), true).unwrap();
        let scene = &session.scene;
        // Match the BTreeMap traversal in bvh::flatten_scene_tris.
        let ids: Vec<_> = scene.objects.iter()
            .filter(|(_,obj)| obj.visible && scene.meshes.contains_key(&obj.mesh_id))
            .map(|(id,_)| id.as_str()).collect();
        for frame in frames {
            let ev = neoblender_kernel::evaluate_frame(scene, frame as f64);
            let opts = crate::PathTraceOptions { width:w, height:h, ..Default::default() };
            let (ctx, ..) = crate::pathtracer::prepare_still(scene,&ev,&opts,false,false,|_,_| {});
            let tris = &ctx.tris;
            let mats: Vec<MatG> = ctx.mats.iter().map(mat_g).collect();
            CLASSIFY
            let (mut flags,mut partners) = paired_flags(tris,&mats);
            crate::contact_pair::mark_overlays(tris,&mut flags,&mut partners,|m| classes[m as usize]==0);
            let mut objects = std::collections::BTreeMap::new();
            for (t, flag) in tris.iter().zip(&flags) {
                if flag.0 < 0. { *objects.entry(ids[t.obj_idx as usize]).or_insert(0usize) += 1; }
            }
            println!("CENSUS {}",serde_json::json!({"scene":name,"frame":frame,"triangles":tris.len(),
                     "flagged":objects.values().sum::<usize>(),"by_object":objects}));
        }
    }
}
'''


def main(assets, out):
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='.cpu-contacts-') as tmp:
        folder = Path(tmp)
        subprocess.run(['git','archive','-o',str(folder/'tree.tar'),BASE,'--','crates','Cargo.toml','Cargo.lock'
                        ],cwd=ROOT,check=True)
        subprocess.run(['tar','xf','tree.tar'],cwd=folder,check=True)
        (folder/'bench').symlink_to(ROOT/'bench',target_is_directory=True)
        src=folder/'crates/neoblender-render/src'
        p=src/'pathtracer.rs'
        text=p.read_text()
        assert text.count('\nfn prepare_still(')==1
        p.write_text(text.replace('\nfn prepare_still(', '\npub(crate) fn prepare_still('))
        p=src/'metal_pt.rs'
        text=p.read_text()
        start=text.index('let classes: Vec<u8> = ctx')
        block=text[start:text.index('let core = attempt.core',start)]
        p.write_text(text+PROBE.replace('CLASSIFY',block))
        jobs=[]
        for job in json.loads((ROOT/'bench/unified/suite.json').read_text())['development']:
            if job['backend']!='native':
                continue
            f=assets.resolve()/job['source']
            assert hashlib.sha256(f.read_bytes()).hexdigest()==job['source_sha256']
            jobs.append([job['id'],str(f),*job['size'],list(range(job['frames']))])
        (folder/'jobs.json').write_text(json.dumps(jobs))
        env=dict({k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))},
                 NB_RENDER_CORE='0',NB_DEVICE='cpu',NB_STILL_NESTED_FACES='0',RAYON_NUM_THREADS='3',
                 CENSUS_JOBS=str(folder/'jobs.json'),TMPDIR=str(folder))
        res=subprocess.run(['cargo','test','--offline','--locked','--release','-j','3',
                            '-p','neoblender-render','--features','huge-scenes,bench-oidn-commands',
                            '--lib','--','--exact','metal_pt::native_overlay_census','--nocapture'],
                           cwd=folder,env=env,stdout=subprocess.PIPE,check=True,text=True)
        rows=[json.loads(s[7:]) for s in res.stdout.splitlines() if s.startswith('CENSUS ')]
        assert len(rows)==sum(len(j[-1]) for j in jobs)
        out.write_text('[\n'+',\n'.join(json.dumps(row) for row in rows)+'\n]\n')
        for job in jobs:
            flagged=[r['flagged'] for r in rows if r['scene']==job[0]]
            print(job[0],len(flagged),min(flagged),max(flagged))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('assets',type=Path)
    ap.add_argument('out',type=Path)
    a=ap.parse_args()
    main(a.assets,a.out)
