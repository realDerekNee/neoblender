"""Export only committed source. Omit results, caches, user files and the four sealed projects."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ["Cargo.toml","Cargo.lock","README.md","SKILL.md","THIRD_PARTY_NOTICES.md","crates","profiles",
         "examples/03_robot_arm_ik.nb","examples/05_bpy_compat.py","grammar","interop/three/bake_blend.py","neoblender_bridge",
         "bench/production/height_fields.py","bench/production/surface_maps.py",
         "bench/integrated","bench/unified","bench/huge","bench/first_frame","bench/core","bench/scenes"]


def make(out,rev):
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT)
    rev=git("rev-parse","--verify",rev+"^{commit}").decode().strip()
    prefix="NeoBlender-"+rev[:12]+"/"
    stream=io.BytesIO(git("archive","--format=tar",rev,"--",*SCOPE))
    sums={}
    with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as dest:
        with tarfile.open(fileobj=stream) as archive:
            # Do not ship the superseded candidate runbook beside the final START.md.
            final_guide = "bench/unified/START.md" in archive.getnames()
            for f in archive:
                if f.isdir() or (final_guide and f.name == "bench/unified/README.md"):
                    continue
                if not f.isfile() or f.name.endswith((".blend",".env",".raw",".albedo",".oidn",".f32")):
                    raise ValueError(f.name)
                data=archive.extractfile(f).read()
                sums[f.name]=hashlib.sha256(data).hexdigest()
                dest.writestr(prefix+f.name,data)
        dest.writestr(prefix+"KIT.json",json.dumps(dict(revision=rev,sha256=sums),indent=2)+"\n")
    print(prefix,len(sums),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--rev",default="HEAD")
    args=p.parse_args()
    make(args.out,args.rev)
