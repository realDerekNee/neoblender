"""Append diagnostic tests to a disposable checkout only."""
from pathlib import Path

src = Path('crates/neoblender-render/src')
pt = (src/'pathtracer.rs').read_text()
assert ''.join(pt.split()).count('letsf1=self.shutter_camera_ends.get(sub_i)') == 2
with (src/'video.rs').open('a') as out:
    out.write(Path('proofs72/interval.rs').read_text())
with (src/'region.rs').open('a') as out:
    out.write(Path('proofs72/chroma.rs').read_text())
