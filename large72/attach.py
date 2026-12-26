from pathlib import Path

root = Path("crates/neoblender-render/src")
here = Path(__file__).parent
def between(s, a, b):
    i=s.index(a)
    return s[i:s.index(b,i+len(a))]
def append(to, text):
    with (root/to).open("a") as f:
        f.write("\n"+text+"\n")
def source(file):
    return (root/file).read_text()

# Run the real cache, warmup, exposure and tile host logic against a no-op API.
oidn=source("oidn.rs")
warm=between(oidn,"fn spawn_gpu_build(","fn as_bytes(")
assert warm.count("gpu_device()")==1
(root/"oidn.rs").write_text(oidn.replace(warm,warm.replace("gpu_device()","Some(review_large72::mock())")))
for part in ["oidn.rs","tiles.rs"]:
    append("oidn.rs" if part=="oidn.rs" else "oidn/tiles.rs",(here/part).read_text())

# Port only data containers and memory access. Use the product's methods.
huge=source("huge.rs")
inst=source("huge/instanced.rs")
motion=source("huge/instanced/motion.rs")
host=(here/"geometry.rs").read_text()
for marker, text in {
    "VALIDATION":between(huge,"fn validate_positions(","fn validate_indices("),
    "SHAPE":between(inst,"struct Shape {","#[derive(Deserialize)]"),
    "AREAS":between(inst,"fn triangle_light_areas(","// The light draw"),
    "EMITTERS":between(inst,"#[derive(Default)]\nstruct Emitters","fn mesh_emission("),
    "BUDGET":source("huge/instanced/build_budget.rs"),
    "BOUNDARY":(here/"boundary.rs").read_text(),
    "MOTION":between(motion,"#[derive(Deserialize)]","pub(super) fn patch("),
    "DENSITY":between(inst,"let (lamps, inv_area) = if emitter_area","camera.push(")
}.items():
    assert host.count("//@"+marker)==1
    host=host.replace("//@"+marker,text)
append("lib.rs",host)
# Extract actual scalar shader logic up to the point where geometry is read.
metal=source("huge/instanced.metal")
unit=next(x for x in source("metal_pt.metal").splitlines() if x.startswith("inline float to_unit("))
assert "lu.x=fract(to_unit(shift)+float(sid)/float(batch.spp));" in metal
head=between(metal,"    uint lo=0u,hi=as_type<uint>(cdf[0]);","    h.type=intersection_type::triangle;")
ids=between(metal,"inline uint2 source_ids(","inline ProjectHit source_hit(").replace("thread const","const")
cpp=(here/"draw.cpp").read_text().replace("//@UNIT",unit).replace("//@HEAD",head).replace("//@IDS",ids)
(here/"probe.cpp").write_text(cpp)
nn=source("metal_nn.rs")
pt=source("metal_pt.rs")
temporal=source("metal_temporal.rs")
assert "let available = need_paths.max(wf.cap_paths.min(npx));" in pt
assert "params.sample_count = step.samples;" in pt
assert "let compact_limit = if paced { batch } else { u32::MAX };" in pt
assert "batch, full_batch, available, compact_limit)" in pt
assert "const TIERS: usize = 4;" in temporal
anim=(here/"animation.rs").read_text()
for marker, text in {
    "COMMANDS":between(nn,"struct FilterCommands(","impl Net {"),
    "CHECK":between(nn,"fn check(cb:","fn read_rgb("),
    "LIMIT":between(pt,"fn anim_wf_batch(","pub(crate) struct GpuImage"),
    "PLAN":between(temporal,"pub(super) struct Plan {","pub(crate) struct Repair<")
}.items():
    anim=anim.replace("//@"+marker,text)
append("lib.rs",anim)
# Identical host counters on the pre-tiling OIDN implementation.
prior=Path("before/crates/neoblender-render/src/oidn.rs").read_text()
prior=prior.replace("if let Some(gd) = gpu_device() {","if let Some(gd) = Some(review_large72::mock()) {",1)
assert "Some(review_large72::mock())" in between(prior,"fn spawn_gpu_build(","fn as_bytes(")
tests=(here/"oidn.rs").read_text().split("    #[test]\n    fn one_finite_highlight")[0]+"}\n"
(root/"prior_oidn.rs").write_text(prior+"\n"+tests.replace('eprintln!("guide ','eprintln!("before guide ').replace('eprintln!("warm ','eprintln!("before warm '))
append("lib.rs","#[cfg(test)] mod prior_oidn;")
