"""Spend extra paths where the probe or the coverage estimate predicts unresolved detail."""


def apply(core, edit, replace):
    rs = core / "metal_temporal.rs"
    rs.write_text(
        edit(
            rs.read_text(),
            "Stratum::MovingAndEdges => [64,16,8,4],",
            "Stratum::MovingAndEdges => [64,40,12,4],",
        )
    )
    path = core / "metal_temporal.metal"
    s = path.read_text()
    s = edit(
        s,
        "        float risk=saturate((hi-lo)/(hi+lo+.03f));",
        """        float risk=saturate((hi-lo)/(hi+lo+.03f));
        // Add a low-contrast noise floor only when the observed per-tile
        // relative standard error exceeds the flat-surface tolerance.
        if(err2>9.f*.085f*.085f)risk=max(risk,.065f);""",
    )
    s = replace(
        s,
        "    if(spec>.12f && (boundary",
        "    uint k=atomic_fetch_add_explicit(count+tier",
        """    if(spec>.12f && (boundary || turn>.00065f || risk>.13f)) tier=0;
    else if (boundary || curve>.004f || spec>.12f || risk>.54f || (noisy&&risk>.27f)) tier=1;
    else if (curve>.00024f || dynamic || reveal || noisy || risk>.165f || p.size.w==0u) tier=2;
    else if (risk>.03f || curve>.00002f) tier=3;
    else return;""",
    )
    s = edit(
        s,
        "    if(moves(a) && p.w>=2) support=0.f;",
        """    if(moves(a) || risk>.39f) support=0.f;
    if(a.normal.w>=0.h) support*=1.f-smoothstep(.075f,.21f,risk);""",
    )
    path.write_text(s)
