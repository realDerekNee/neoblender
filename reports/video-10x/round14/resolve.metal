// Reproject each neighboring observation in its own object coordinates.
// A depth match alone cannot distinguish a brass bevel from a flat face.
inline float4 history(constant View &v,device const float4 *worlds,float3 local, Surface anchor,
    device const Surface *surf,device const packed_float3 *im,uint2 size,
    float3 current,float3 rayDirection,float reject) {
    float3 world=transform_point(worlds,anchor.obj,local);
    float3 d=world-v.eye.xyz;
    float z=dot(d,v.fwd.xyz);
    if(z<=1.e-6f) return 0.f;
    float2 uv=(.5f+.5f*float2(dot(d,v.right.xyz)/v.right.w,-dot(d,v.up.xyz)/v.up.w)/z)*float2(size)-.5f;
    if(any(uv<0.f)||any(uv>float2(size)-1.f))return 0.f;
    int2 xy=int2(floor(uv));
    float2 t=uv-float2(xy);
    float3 c=0.f;
    float w=0.f, spec=gloss_of(anchor);
    for(int y=0;y<2;y++)for(int x=0;x<2;x++) {
        uint j=index_clamped(xy+int2(x,y),size);
        Surface b=surf[j];
        if(b.obj!=anchor.obj || abs(b.z-z)>.003f*z || abs(spec-gloss_of(b))>.09f) continue;
        float3 dn=float3(anchor.normal.xyz-b.normal.xyz);
        float3 dr=rayDirection-outgoing(d,b);
        float distance2=dot(dr,dr);
        if(dot(dn,dn)>.004f || (spec>.12f && distance2>.0006f)) continue;
        float a=(x?t.x:1.f-t.x)*(y?t.y:1.f-t.y);
        a*=exp2(-2200.f*spec*distance2);
        c+=a*float3(im[j]); w+=a;
    }
    if(w<.96f) return 0.f;
    c/=w;
    float3 delta=(c-current)/(c+current+.028f);
    float err=dot(delta,delta);
    // High residuals indicate changes in visibility or shadow, including
    // moving shadows on stationary receivers. Never force a historical tap.
    if(err>mix(.092f,.0035f,reject))return 0.f;
    float weight=(1.f-reject)*exp2(-(6.f+180.f*reject)*err);
    return float4(c*weight,weight);
}

// -- motion --
    uint2 size=p.size.xy;
    uint idx=xy.y*size.x+xy.x;
    Surface a=depth[idx];
    float3 c=now[idx];
    float4 sum=float4(c,1.f);
    if(a.obj!=0xffffffffu) {
        float3 d=ray_for(p,xy), rayDirection=outgoing(d,a);
        float3 world=p.camera.eye.xyz+a.z*d;
        float3 local=transform_point(inv,a.obj,world);
        float spec=gloss_of(a), risk=risk_of(a);
        float3 n=float3(a.normal.xyz);
        float contrast=0.f;
        float4 neighborhood=0.f;
        bool seam=false;
        for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++) {
            uint i=index_clamped(int2(xy)+int2(x,y),size);
            Surface b=depth[i];
            float3 dn=n-float3(b.normal.xyz);
            float ds=dot(dn,dn);
            float3 color=now[i];
            float3 e=(color-c)/(color+c+.028f);
            float err=dot(e,e);
            bool nearTap=max(abs(x),abs(y))<=1;
            if(nearTap) contrast=max(contrast,err);
            if(a.obj!=b.obj || abs(a.z-b.z)>.012f*a.z || ds>.003f) {
                seam|=nearTap;
                continue;
            }
            float wt=exp2(-.16f*float(x*x+y*y)-65.f*err-660.f*ds);
            neighborhood+=wt*float4(color,1.f);
        }
        float edge=smoothstep(.009f,.14f,contrast);
        float reject=max(max(smoothstep(.08f,.67f,spec),edge),seam?.88f:0.f);
        reject=max(reject,moves(a)?.26f:.31f*smoothstep(.15f,.65f,risk));
        if(reject<.999f){
            if(p.weights.x>=1.f)sum+=history(p.left,lw,local,a,ld,l,size,c,rayDirection,reject);
            if(p.weights.y>=1.f)sum+=history(p.right,rw,local,a,rd,r,size,c,rayDirection,reject);
            if(p.weights.x>=2.f)sum+=history(p.before,pw,local,a,pd,prior,size,c,rayDirection,reject);
            if(p.weights.y>=2.f)sum+=history(p.after,nw,local,a,nd,next,size,c,rayDirection,reject);
        }
        // Dampen residual noise only on the current observation. Protect
        // both sides of a high-contrast footprint before normalizing.
        float gain=.85f*(1.f-reject)*smoothstep(4.f,13.f,neighborhood.w);
        sum.xyz+=gain*(neighborhood.xyz/max(neighborhood.w,1.f)-c);
    }
    uint n=simd_sum(sum.w>1.001f?1u:0u);
    if(simd_is_first() && n) atomic_fetch_add_explicit(count,n,memory_order_relaxed);
    out[idx]=max(0.f,sum.rgb/sum.w);
}
