"""Copy two diagnostic unit tests into a disposable CI checkout only."""
from pathlib import Path

src = Path('crates/neoblender-render/src')
pt = (src/'pathtracer.rs').read_text()
assert pt.count('let sf1 = shutter_subframes.get(sub_i + 1).or(next_frame_for_cam_blur);') == 2
pos = pt.index('guided_chroma::apply(wu, &color, &albedo, &mut v);')
gate = pt[pt.rindex('if output == Output::Still',0,pos):pt.index('if output == Output::Still',pos)]
with (src/'pathtracer.rs').open('a') as out:
    out.write(Path('proofs72/chroma.rs').read_text().replace('// POST_OIDN_GATE',gate))
with (src/'video.rs').open('a') as out:
    out.write(Path('proofs72/interval.rs').read_text())
