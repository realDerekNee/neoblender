"""Replay the optics controls after the Step and decimal shutter fixes."""
from pathlib import Path

src = Path('crates/neoblender-render/src')
pt = (src/'pathtracer.rs').read_text()
assert ''.join(pt.split()).count('letsf1=self.shutter_camera_ends.get(sub_i)') == 2
with (src/'video.rs').open('a') as out:
    out.write(Path('proofs72/interval.rs').read_text())
with (src/'region.rs').open('a') as out:
    out.write(Path('proofs72/chroma.rs').read_text())
bvh = src/'bvh.rs'
s = bvh.read_text()
start = s.index('    fn scene_with(mesh: TriMesh, rot_z: f64) -> Scene {')
bvh.write_text(s[:start] + Path('proofs72/skin.rs').read_text() + s[start:])
