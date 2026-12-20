"""Benchmark-only memoization for a frozen fixture. No scene data enter the renderer tree."""

import shutil
import sys
from pathlib import Path

import product_metal as pm
import trace_cpu_film as cpu
import trace_general as g
from trace_breakdown import dump
from trace_schedule import swap

IMPL = r"""
    let Some(file) = std::env::var_os("CORE_CONTACT_FIXTURE") else {
        return contact_update(tris,mats,false).unwrap();
    };
    let path = std::path::PathBuf::from(file);
    // These are all inputs read by contact_update and contact_pair. The
    // material test itself is included for each primitive, in upload order.
    let mut key = Vec::with_capacity(8+60*tris.len());
    key.extend_from_slice(&(tris.len() as u64).to_le_bytes());
    for t in tris {
        for x in [t.v0,t.e1,t.e2,t.geo_n].into_iter().flatten() {
            key.extend_from_slice(&x.to_le_bytes());
        }
        for x in [t.mat_idx,t.obj_idx,u32::from(mats[t.mat_idx as usize].p1[2]>1e-5)] {
            key.extend_from_slice(&x.to_le_bytes());
        }
    }
    if path.is_file() {
        let data=std::fs::read(&path).unwrap();
        assert!(data.starts_with(&key),"changed geometry or transmission mask");
        let rest=&data[key.len()..];
        assert_eq!(rest.len()%4,0);
        let mut words=rest.chunks_exact(4).map(|c|u32::from_le_bytes(c.try_into().unwrap()));
        let mut flags=Vec::with_capacity(tris.len());
        for _ in tris {
            let f=f32::from_bits(words.next().unwrap());
            flags.push((f,std::array::from_fn(|_|f32::from_bits(words.next().unwrap()))));
        }
        let n=words.next().unwrap();
        assert_eq!(n as usize,words.len());
        eprintln!("fixture: reused {} contact records",flags.len());
        return (flags,words.collect());
    }
    let result=contact_update(tris,mats,false).unwrap();
    assert_eq!(result.0.len(),tris.len());
    for (f,v) in &result.0 {
        for x in [*f,v[0],v[1],v[2]] {key.extend_from_slice(&x.to_le_bytes());}
    }
    key.extend_from_slice(&u32::try_from(result.1.len()).unwrap().to_le_bytes());
    for i in &result.1 {key.extend_from_slice(&i.to_le_bytes());}
    let mut dst=std::fs::OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
    std::io::Write::write_all(&mut dst,&key).unwrap();
    eprintln!("fixture: stored {} contact records",tris.len());
    result"""

BASE = pm.work / "contacts-161"
EXES = {n: BASE / f"production{n}" for n in (153, 155, 158, 160)}
LIB = Path("crates/neoblender-render/src")


def build(root):
    BASE.mkdir()
    info = {}
    for n, exe in EXES.items():
        folder = pm.work / f"production-{n}"
        src = BASE / str(n)
        shutil.copytree(folder, src)
        host = src / LIB / "metal_pt.rs"
        before = host.read_text()
        swap(
            host,
            '    contact_update(tris, mats, false).expect("initial contact buffers")',
            IMPL,
        )
        for k in ["contact_pair.rs", "bvh.rs"]:
            assert (src / LIB / k).read_bytes() == (g.BUILD / LIB / k).read_bytes()
        start = before.index("fn paired_flags")
        end = before.index("struct ContactCache")
        assert before[start:end] in (g.BUILD / LIB / "metal_pt.rs").read_text()
        for f in (src / "crates").rglob("*.rs"):
            f.touch()
        cpu.BUILD = src
        shutil.copy2(cpu.build("production"), exe)
        info[n] = {
            "exe": pm.digest(exe),
            "shader": pm.digest(src / LIB / "metal_pt.metal"),
            "shader_equal": (src / LIB / "metal_pt.metal").read_bytes()
            == (folder / LIB / "metal_pt.metal").read_bytes(),
            "contact": pm.digest(src / LIB / "contact_pair.rs"),
        }
        print(n, info[n], flush=True)
    dump(root / "round153/contact-programs.json", info)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
