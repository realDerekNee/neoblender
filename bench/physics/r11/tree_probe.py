"""Build an isolated fused-kernel meter. Never use its images for cohort scoring."""
from drive import C, STAGE, OUTPUT, Run, compile_probe, dump, footprint, instrument, sha, snapshot

REV="5af3ee1b04b21e3bf04e7808090040399c672eba"
DEST=STAGE/"tree"
BINARY=DEST/"meter"
REPORT=OUTPUT/"light-tree"


def replace(src,key,value):
    assert src.count(key)==1,(key,src.count(key))
    return src.replace(key,value)


def build():
    base=Run(REV)
    base.valid()
    footprint()
    d=DEST/"src"
    snapshot(d,REV)
    instrument(d)
    host=d/C/"src/metal_pt.rs"
    shader=d/C/"src/metal_pt.metal"
    # Only the no-mesh-light test fixture can borrow these uniform parameters.
    h=host.read_text()
    h=h.replace("mesh_sphere: v4(ls.mesh_center, ls.mesh_radius),",'''mesh_sphere: {
            assert!(ls.mesh_entry.is_none());
            let param = |k| std::env::var(k).map_or(0.0_f32, |s| s.parse::<f32>().unwrap());
            [param("R11_METER"),param("R11_ENV"),param("R11_MASS"),param("R11_SOURCE")]
        },''',1)
    assert h.count('param("R11_METER")')==1
    host.write_text(h)
    s=shader.read_text()
    s=replace(s,"    if (int(idx) == c.P->env_entry) {\n        return c.P->light_irrad.x;",'''
    // Shared by select_light and light_sel_pdf. Leave both untouched at zero.
    if (c.P->mesh_sphere.z > 0.f && c.P->n_sel==2u && c.P->env_entry>=0) {
        float mass=(c.P->mesh_sphere.z-.5f*LIGHT_MIX_FLOOR)/(1.f-LIGHT_MIX_FLOOR);
        return int(idx)==c.P->env_entry ? (1.f-mass) : mass;
    }
    if (int(idx) == c.P->env_entry) {
        return c.P->light_irrad.x*(c.P->mesh_sphere.y>0.f ? c.P->mesh_sphere.y : 1.f);''')
    s=replace(s,"int bounce, float scale = 1.f) {\n    float3 add;",'''int bounce, float scale = 1.f,
                       uint source = 0u, float probability = 0.f, uint material = 0u) {
    // For this non-emissive, non-volumetric fixture all NEE goes through here.
    // RGB carries three independent scalar counters. No throughput or RNG writes.
    uint meter = uint(c.P->mesh_sphere.x);
    if (meter>0u) {
        float limit = c.P->limits.w ? c.P->controls.y : c.P->transport.indirect;
        float sum = dot(abs(cc),float3(1.f));
        float loss = max(0.f,sum-limit)*scale;
        if (bounce>0 && sum>limit && limit>0.f) {
            uint k = meter==1u ? source :
                     meter==2u ? min(uint(bounce)-1u,2u) :
                     meter==4u ? (probability<.10f ? 0u : (probability<.30f ? 1u : 2u)) :
                     meter==5u ? material : 0u;
            if (meter==1u || source==1u) {
                if (meter==3u) L+=float3(1.f,probability,probability*loss);
                else L[k]+=loss;
            }
        }
        return;
    }
    // Counterfactual: same paths, same MIS, change ONLY the area-light
    // clipping threshold as if its selection mass were q. Not a transport fix.
    if (c.P->mesh_sphere.w>0.f && source==1u && bounce>0 && !NB_UNCLAMPED) {
        float limit=c.P->transport.indirect*c.P->mesh_sphere.w/probability;
        float sum=dot(abs(cc),float3(1.f));
        L+=scale*(sum>limit ? cc*(limit/sum) : cc);
        return;
    }
    float3 add;''')
    s=replace(s,"int(st.bounce), correction*(paired_nee ? .5f : 1.f));",'''int(st.bounce), correction*(paired_nee ? .5f : 1.f),
                                    int(ls.emitter)==P.env_entry ? 2u : 1u, light_sel_pdf(c,p,ls.emitter,n),
                                    m.p1.z>0.f ? 0u : (m.base.w<.35f ? 1u : 2u));''')
    shader.write_text(s)
    compile_probe(REV,d,BINARY)
    from library import measure
    code,size,lib=measure(BINARY,shader.read_bytes())
    REPORT.mkdir(exist_ok=True)
    dump(REPORT/"probe.json",dict(commit=REV,production=sha(base.binary),diagnostic=code,
          diagnostic_metal=sha(shader),diagnostic_rust=sha(host),metallib=lib,metallib_bytes=size))
    footprint()


if __name__=="__main__": build()
