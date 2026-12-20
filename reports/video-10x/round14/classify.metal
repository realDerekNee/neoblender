        float3 unit = dot(n,n)>1.e-12f ? normalize(n) : tri.gn.xyz;
        MatG m=materials[tri.mat];
        float facing=saturate(abs(dot(unit,normalize(ray_for(p,xy)))));
        float f=1.f-facing;
        float fresnel=f*f*f*f*f;
        float mirror=max(saturate(m.p1.x), max(m.p1.z,m.p1.w));
        float gloss=(1.f-smoothstep(.09f,.52f,m.base.w))*mix(.24f,1.f,max(fresnel,mirror));

        // A denoised, independent low-resolution sample is used *only* for
        // allocation. Never mix the guide with the final full-resolution RGB.
        uint2 dim=uint2(p.weights.xy);
        int2 tile=int2((float2(xy)+.5f)*float2(dim)/float2(p.size.xy));
        float lo=INFINITY, hi=0.f;
        for (int j=-1;j<=1;j++) for (int i=-1;i<=1;i++) {
            uint2 pt=uint2(clamp(tile+int2(i,j),int2(0),int2(dim)-1));
            float z=dot(float3(guide[pt.y*dim.x+pt.x]),float3(.25f,.65f,.1f));
            lo=min(z,lo);
            hi=max(z,hi);
        }
        float risk=saturate((hi-lo)/(hi+lo+.03f));
        // Exact integer up to 2047 in the spare half. Includes moving flag,
        // 5-bit specular sensitivity, 5-bit local illumination contrast.
        uint bits=uint(round(31.f*gloss)) + 32u*uint(round(risk*31.f)) + 1024u*(flags[tri.obj]&1u);
        v.normal=half4(half3(unit),half(bits));
    }
    depth[xy.y*p.size.x+xy.x]=v;
}

inline float gloss_of(Surface a) { return float(uint(a.normal.w)&31u)/31.f; }
inline float risk_of(Surface a) { return float((uint(a.normal.w)>>5u)&31u)/31.f; }
inline bool moves(Surface a) { return uint(a.normal.w)>=1024u; }
inline float3 outgoing(float3 incoming,Surface a) {
    return reflect(normalize(incoming),float3(a.normal.xyz));
}

// -- queue --
kernel void find_detail(constant Inputs &p [[buffer(0)]], device const Surface *depth [[buffer(1)]],
    device const uint *moving [[buffer(2)]], device atomic_uint *count [[buffer(3)]],
    device uint *indices [[buffer(4)]], device const Surface *previous [[buffer(5)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint idx=xy.y*p.size.x+xy.x;
    Surface a=depth[idx];
    float3 direction=outgoing(ray_for(p,xy),a);
    float3 n=float3(a.normal.xyz);
    bool boundary=false, dynamic=moves(a);
    float spec=gloss_of(a), risk=risk_of(a), turn=0.f, curve=0.f;
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) {
        if(x==0 && y==0) continue;
        int2 uv=clamp(int2(xy)+int2(x,y),int2(0),int2(p.size.xy)-1);
        Surface b=depth[uint(uv.y)*p.size.x+uint(uv.x)];
        float3 dn=n-float3(b.normal.xyz);
        float3 diff=direction-outgoing(ray_for(p,uint2(uv)),b);
        curve=max(curve,dot(dn,dn));
        turn=max(turn,dot(diff,diff));
        spec=max(spec,gloss_of(b));
        dynamic=dynamic||moves(b);
        boundary|=a.obj!=b.obj || abs(b.z-a.z)>.013f*a.z;
    }
    bool reveal=p.size.w!=0u && previous[idx].obj!=a.obj;
    uint tier;
    if(spec>.12f && (boundary || turn>.00065f || risk>.13f)) tier=0;
    else if (boundary || curve>.009f || spec>.12f || risk>.60f) tier=1;
    else if (curve>.00035f || dynamic || reveal || risk>.31f) tier=2;
    else if (risk>.09f || curve>.000025f) tier=3;
    else return;
    uint k=atomic_fetch_add_explicit(count+tier,1u,memory_order_relaxed);
    indices[k+tier*p.size.x*p.size.y]=idx;
}
