"""Run the actual CLI predicate against the actual Metal shot layout on Linux.
Use only dimensions and camera metadata. No buffers, shader code or files.
"""
from pathlib import Path

render = Path("crates/neoblender-render/src")
shot = (render/"metal_post/shot.rs").read_text()
temporal = (render/"video_temporal.rs").read_text()
src = Path("crates/neoblender-cli/src/requests.rs")
# Retain both size checks and Plan::layout verbatim. Repairs is only stored.
limits = shot[shot.index("    if !(1..=MAX_VIEWS"):shot.index("    let env = &scene.environment;")]
layout = shot[shot.index("    fn layout("):shot.index("    fn trace(")]
plan = shot[shot.index("const MAX_VIEWS:"):shot.index("pub(crate) fn plan(")]
assert 'unwrap_or_else(|_| "1.25".into())' in shot
assert '|| frames.len() < 3' in temporal.split('pub(crate) fn render(')[1].split('return crate::video::render_stills')[0]
tests = Path("policy72/check.rs").read_text()
out = tests.replace("// PLAN",plan).replace("// LIMITS",limits).replace("// LAYOUT",layout)
with src.open("a") as f:
    f.write(out)
