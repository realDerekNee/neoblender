// NeoBlender Metal path tracer: a line-by-line port of pathtracer.rs (Cycles-matched shading) that uses the
// GPU's ray-tracing hardware for intersection. Keep it in sync with the CPU tracer; the Rust side checks the
// two agree statistically (tests/gpu_parity).

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

#define PI_F 3.14159265358979323846f
#define TAU_F 6.28318530717958647692f
#define INV_PI_F 0.31830988618379067154f

constant uint MAX_DIFFUSE = 4;
constant uint MAX_TRANSMISSION = 12;
constant uint MAX_TRANSPARENT = 8;
constant uint MAX_VOLUME = 0;
#ifndef NB_REF
#define NB_REF 0
#endif
#ifndef NB_UNCLAMPED
#define NB_UNCLAMPED 0
#endif
#ifndef NB_RECIPROCAL
#define NB_RECIPROCAL 1
#endif
#ifndef NB_BLUR
#define NB_BLUR 1
#endif
constant uint MAX_GLOSSY = NB_RECIPROCAL ? 8u : 4u;
constant float CLAMP_INDIRECT = 30.0f;
constant float FILTER_GLOSSY = 1.0f;
constant float COAT_IOR = 1.5f;
constant float WEIGHT_CUTOFF = 1e-5f;
constant uint TAB_RES = 16;

// Compile-time specialization constants: dead-strip transparent intersection_query and volume math when unused.
constant bool FC_HAS_TRANSPARENT [[function_constant(0)]];
constant bool FC_HAS_VOLUME [[function_constant(1)]];
// Alpha transparency and physical transmission are different scene features. Without any
// transmissive BSDF, specialize away the large GGX refraction branches of the closure.
constant bool FC_HAS_TRANSMISSION [[function_constant(2)]];
constant bool FC_HAS_TEXTURE [[function_constant(3)]];
constant bool FC_HAS_RASTER [[function_constant(4)]];
constant bool FC_ADAPTIVE [[function_constant(5)]];
constant bool FC_LIGHTMIX [[function_constant(6)]];
constant bool FC_GRID [[function_constant(7)]];
// Keep intersection_query out of ordinary small-scene specializations.
constant bool FC_SOURCE_QUERY [[function_constant(8)]];
// Bit 0: random walk, 1: native fibers, 2: object-space Voronoi fields.
// Remove the unused loops and their live traversal state from fused kernels.
constant uint FC_PATH_FEATURES [[function_constant(9)]];

// Keep scalar alignment and member order in sync with pathtracer/transport.rs.
struct Transport {
    uint diffuse, glossy, transmission, transparent;
    float direct, indirect, inv_blur;
    uint caustics, volume, directional, flat_lights, pad1;
};
struct Params {
    uint width, height, sample_start, sample_count;
    uint seed, max_bounce;
    Transport transport;
    uint n_lights, n_mesh;
    int env_entry, mesh_entry;
    uint env_w, env_h;
    float env_strength, env_total;
    uint env_solid, n_sel;
    float4 env_solid_color; // xyz = solid radiance, w = Mapping rotation in turns
    float4 camera_bg;
    float4 eye, fwd, right, up;
    float half_w, half_h, aperture, focus;
    float pixel_spread, fog_anisotropy; uint has_transparent, n_opaque;
    float4 fog_color_density;
    float adaptive_threshold; uint adaptive_min_spp, has_cam_motion, guide_mode;
    float4 eye1, fwd1, right1, up1;
    float4 raster_lighting;
    float4 mesh_sphere; // xyz = mesh light bounding center, w = radius
    float4 light_irrad; // x = env local selection weight (2 * 0.25*env.power(), R16), y = mesh_power
    // Region renders: the width x height buffers hold the frame pixels from (win_x, win_y) of a film_w x film_h
    // frame; cameras and samplers use frame coordinates. film_w == 0: the buffers are the whole frame.
    uint win_x, win_y, film_w, film_h;
    // Wavefront passes of a region render: samples are added to the accumulators in groups of this many (the full
    // frame's pass size); 0 = the whole pass at once.
    uint sample_group, pad_g0, group_count, precise_hit;
    float4 glass_guide;
    uint4 limits;     // diffuse, glossy, transmission, use overrides (fused stills only)
    float4 controls;  // RGB sum clamp direct / indirect, glossy blur, filter width ratio
    uint4 curves; // points per strand (0 disables), material, triangle count, point count
    float4 fast_gi; // AO bounces, AO distance, emitter selection mode, filter bank
    uint2 transparency; // source transparent limit, present (zero is meaningful)
    float ao_factor;
    uint ao_pad;
};

// Frame pixel of buffer pixel `p`, and the frame size the camera spans (see Params).
inline uint2 film_px(constant Params &P, uint2 p) { return p + uint2(P.win_x, P.win_y); }
inline float2 film_size(constant Params &P) {
    return P.film_w != 0u ? float2(float(P.film_w), float(P.film_h)) : float2(float(P.width), float(P.height));
}

struct AliasEntry { float prob; uint alias; };
struct TriG { float4 gn; half4 n0, n1, n2; uint mat, obj; };
struct TriV { float4 v0, e1, e2; };
// base = (rgb, roughness); p1 = (metallic, ior, transmission, coat); p2 = (coat_rough, transparency, bump_strength, bump_distance)
struct MatG { float4 base, p1, p2, emis, color2; uint proc; float pscale; float pa; uint flags; };
// kind 0 rect: a=(c, lu) b=(u, lv) c=(v,0) d=(n,0); kind 1 point/spot: a=(p, r) b=(axis, cos_half) c=(smooth,..); kind 2 sun: a=(d, cos_half) b=(t,0) c=(bt,0)
struct LightG { uint kind, has_spot, group; float falloff_smooth; float4 a, b, c, d, le; };
struct MeshL { uint tri; float area; float pm; uint pad1; float4 le; };

struct ImageDescG { uint4 info; float4 row0,row1; };
struct TexMatG { uint4 ids0, ids1; float4 factors; };
struct TexTriG { float4 a,b,c; };
struct TexSceneG { uint4 bg; float4 fog,fog_color; };
struct Ctx {
#ifdef NB_PATH_LOG
    device float4 *path_log;
#endif
    constant Params *P;
    device const TriG *tris;
    device const TriV *triv;
    device const MatG *mats;
    device const float4 *objinv;
    constant LightG *lights;
    device const float *sel_cdf;
    device const float *sel_pdf;
    device const MeshL *meshl;
    device const AliasEntry *mesh_alias;
    device const uint *tri_to_mesh;
    device const float4 *env_px;
    device const AliasEntry *env_alias;
    device const float *tab; // e[256] | e_avg[16] | s_ior[4096] | glass_e[4096] | glass_e_inv[4096] | glass_e_avg[256] | glass_e_inv_avg[256]
    constant uint *sobol;
    device const float *ftab;
    device const uint *prim_to_tri;
    device const uint *partners;
    device const uint *pixels;
    device const ImageDescG *images;
    device const TexMatG *texmats;
    device const TexTriG *uvs;
    device const TexSceneG *texscene;
    uint simd_width;
    device float4 *layers; // this pixel of plane zero (world), only for FC_LIGHTMIX
};

// ------------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------------

inline float avg3(float3 a) { return (a.x + a.y + a.z) * (1.0f / 3.0f); }
inline float maxc(float3 a) { return max(a.x, max(a.y, a.z)); }
inline bool is_zero(float3 a) { return a.x == 0.0f && a.y == 0.0f && a.z == 0.0f; }
inline float3 safe_normalize(float3 a) {
    float l = length(a);
    return l > 1e-20f ? a / l : float3(0, 0, 1);
}
// CPU parity: image transforms and wrapping precede sampling; decode sRGB
// texels before interpolation. UV channels are independent for each map.
inline float2 tex_transform(ImageDescG m,float2 uv) {
    return float2(dot(m.row0.xyz,float3(uv,1)),dot(m.row1.xyz,float3(uv,1)));
}
inline int tex_index(int i,int n,uint wrap) {
    if (wrap==0u) return ((i%n)+n)%n;
    if (wrap==2u) { int x=((i%(2*n))+2*n)%(2*n); return x>=n?2*n-1-x:x; }
    return clamp(i,0,n-1);
}
inline float4 texel(thread const Ctx &c,ImageDescG m,int x,int y,bool height_w) {
    uint off=m.info.x+uint(tex_index(y,int(m.info.z),(m.info.w>>6)&3u))*m.info.y+uint(tex_index(x,int(m.info.y),(m.info.w>>4)&3u));
    uint p=c.pixels[off];
    float4 r=float4(p&255u,(p>>8)&255u,(p>>16)&255u,p>>24)*(1.f/255.f);
    if (m.info.w&1u) r.xyz=select(pow((r.xyz+0.055f)/1.055f,float3(2.4f)),r.xyz/12.92f,r.xyz<=0.04045f);
    if (height_w) r.w=r.w<=.04045f ? r.w/12.92f : pow((r.w+.055f)/1.055f,2.4f);
    return r;
}
inline float4 sample_image(thread const Ctx &c,uint id,float2 uv,bool height_w=false) {
    if (id==0xffffffffu) return float4(1);
    ImageDescG m=c.images[id]; uv=tex_transform(m,uv);
    if(m.info.w&2u)uv.y=1.f-uv.y;
    if(!all(isfinite(uv)))return float4(1);
    float2 xy=uv*float2(m.info.yz)-0.5f;
    if(m.info.w&4u){int2 p=int2(floor(xy+.5f));return texel(c,m,p.x,p.y,height_w);}
    int2 p=int2(floor(xy)); float2 f=fract(xy);
    return mix(mix(texel(c,m,p.x,p.y,height_w),texel(c,m,p.x+1,p.y,height_w),f.x),
               mix(texel(c,m,p.x,p.y+1,height_w),texel(c,m,p.x+1,p.y+1,height_w),f.x),f.y);
}
inline float2 map_uv(float4 uv,uint flags){return (flags&8u)?uv.zw:uv.xy;}
inline float4 sample_map(thread const Ctx &c,uint id,uint tri,float u,float v) {
    if(id==0xffffffffu)return float4(1);
    TexTriG t=c.uvs[tri];float4 uv=(1.f-u-v)*t.a+u*t.b+v*t.c;
    return sample_image(c,id,map_uv(uv,c.images[id].info.w));
}
inline float texture_alpha(thread const Ctx &c,uint tri,float u,float v) {
    uint mid=c.tris[tri].mat;
    float tr=c.mats[mid].p2.y;
    if(FC_HAS_TEXTURE){
        TexMatG tm=c.texmats[mid];
        if((tm.ids1.w&2u)||tm.factors.w>0.f){
            float a=clamp((1.f-tr)*sample_map(c,tm.ids0.x,tri,u,v).w*sample_map(c,tm.ids1.x,tri,u,v).y,0.f,1.f);
            if(tm.factors.w>0.f&&a<tm.factors.w)return 1.f;
            return (tm.ids1.w&2u)?1.f-a:0.f;
        }
    }
    return tr;
}
inline float3 tangent_normal(TriV g,float2 du,float2 dv,float3 n,float3 local) {
    float det=du.x*dv.y-du.y*dv.x;
    if (abs(det)<=1.e-10f) return n;
    float3 tr=(g.e1.xyz*dv.y-g.e2.xyz*du.y)/det,br=(g.e2.xyz*du.x-g.e1.xyz*dv.x)/det;
    float3 tang=tr-n*dot(tr,n);float len=length(tang);tang=len>1e-12f?tang/len:float3(0);
    float3 bitang=cross(n,tang);if(dot(bitang,br)<0.f)bitang=-bitang;
    float3 bumped=tang*local.x+bitang*local.y+n*local.z;
    float bl=length(bumped);
    return bl>1e-12f ? bumped/bl : n;
}
// Interpolate in the same face regions as the Image Texture node. The
// blend is evaluated per hit, so a bevel can cross two seams in one face.
inline float3 box_weights(float3 n, float blend) {
    float3 a=abs(n);
    a/=max(dot(a,float3(1)),1.e-18f);
    float t=.5f*(1.f+blend);
    if (a.x>t*(a.x+max(a.y,a.z))) return float3(1,0,0);
    if (a.y>t*(a.y+max(a.x,a.z))) return float3(0,1,0);
    if (a.z>t*(a.z+max(a.x,a.y))) return float3(0,0,1);
    if (blend<=0.f) return float3(1,0,0);
    if (a.z<(1.f-t)*(a.y+a.x)) {
        float x=saturate((a.x/(a.x+a.y)+t-1.f)/blend);
        return float3(x,1.f-x,0);
    }
    if (a.x<(1.f-t)*(a.y+a.z)) {
        float y=saturate((a.y/(a.y+a.z)+t-1.f)/blend);
        return float3(0,y,1.f-y);
    }
    if (a.y<(1.f-t)*(a.z+a.x)) {
        float x=saturate((a.x/(a.x+a.z)+t-1.f)/blend);
        return float3(x,0,1.f-x);
    }
    return max(((2.f-t)*a+(t-1.f))/blend,float3(0));
}
inline float3 decode_byte_color(float3 b) {
    return select(pow((b+.055f)/1.055f,float3(2.4f)),b/12.92f,b<=.04045f);
}
inline void box_surface(thread const Ctx &c,uint tri,float3 p,bool backfacing,
                        thread float3 &base,thread float &rough,thread float &metal,thread float3 &n) {
    uint mid=c.tris[tri].mat;
    TexMatG tm=c.texmats[mid];
    device const float4 *rows=c.objinv+uint(c.mats[mid].pscale);
    float4 pos=float4(p,1.f);
    float3 q=float3(dot(rows[0],pos),dot(rows[1],pos),dot(rows[2],pos));
    float3 dir=backfacing ? -n : n;
    float3 facing=float3(dot(rows[3].xyz,dir),dot(rows[4].xyz,dir),dot(rows[5].xyz,dir));
    float3 weights=box_weights(facing,rows[3].w);
    float3 rgb=0.f, normal=0.f;
    float r=0.f, metalness=0.f;
    for (uint face=0;face<3;face++) {
        float w=weights[face];
        if(w<=0.f)continue;
        float2 uv=face==0 ? q.yz : (face==1 ? q.xz : q.yx);
        if(face==0 ? facing.x<0.f : facing[face]>0.f) uv.x=1.f-uv.x;
        float3 b=sample_image(c,tm.ids0.x,uv).xyz;
        // Each face is a separate texture lookup, with its own transfer.
        if(c.mats[mid].flags&1048576u)b=decode_byte_color(b);
        rgb+=w*b;
        r+=w*sample_image(c,tm.ids0.y,uv).y;
        if (tm.ids0.z!=0xffffffffu) metalness+=w*sample_image(c,tm.ids0.z,uv).z;
        normal+=w*sample_image(c,tm.ids1.y,uv).xyz;
    }
    base*=rgb;
    rough*=r;
    if (tm.ids0.z!=0xffffffffu) metal*=metalness;
    if(tm.ids1.y!=0xffffffffu) {
        TexTriG t=c.uvs[tri];
        float3 local=normal*2.f-1.f;
        local.xy*=tm.factors.xy;
        n=tangent_normal(c.triv[tri],t.b.xy-t.a.xy,t.c.xy-t.a.xy,n,local);
    }
}
// The linear RGB before Hue/Saturation also feeds Bump.Height. Each
// image keeps its own footprint and is decoded after bilinear lookup.
inline float3 tiled_color(thread const Ctx &c, TexMatG tm, float2 uv, float scale) {
    float3 a = decode_byte_color(sample_image(c, tm.ids0.x, uv).xyz);
    float3 b = decode_byte_color(sample_image(c, tm.ids1.z, uv * scale).xyz);
    return mix(a, b, tm.factors.z) * sample_image(c, tm.ids1.y, uv).xyz;
}
inline void sample_surface(thread const Ctx &c,uint tri,float u,float v,thread float3 &base,thread float &rough,thread float &metal,thread float3 &emission,thread float3 &n,thread bool &unlit){
    TexMatG tm=c.texmats[c.tris[tri].mat];
    if(!(tm.ids1.w&1u))return;
    device const MatG &m = c.mats[c.tris[tri].mat];
    if (m.flags & 524288u) {
        float4 params = c.objinv[uint(m.pscale)];
        if (params.w == 4.f) {
            TexTriG t = c.uvs[tri];
            float2 uv = t.a.xy + u * (t.b.xy - t.a.xy) + v * (t.c.xy - t.a.xy);
            float3 rgb = tiled_color(c, tm, uv, params.z);
            float value = max(rgb.x, max(rgb.y, rgb.z));
            base *= max(mix(float3(value), rgb, tm.factors.x), float3(0));
            return;
        }
    }
    float4 b=sample_map(c,tm.ids0.x,tri,u,v);
    // Only Blender cutouts with a connected Alpha socket store associated
    // RGB. Undo association after filtering and before byte-space decode.
    if ((c.mats[c.tris[tri].mat].flags&67108864u) && b.w>0.f && b.w<1.f)
        b.xyz /= b.w;
    // Cycles filters byte image textures in their stored space. Opt in
    // only for source bytes, leaving decoded atlas and glTF maps alone.
    if(c.mats[c.tris[tri].mat].flags&1048576u)
        b.xyz=decode_byte_color(b.xyz);
    unlit=(tm.ids1.w&4u)!=0u;
    float r=sample_map(c,tm.ids0.y,tri,u,v).y;
    if(c.mats[c.tris[tri].mat].flags&8388608u) {
        // The first image also supplies roughness. Filter each on its
        // original grid, then mix in linear space before applying curves.
        device const float4 *lut=c.objinv+uint(c.mats[c.tris[tri].mat].pa);
        float d=decode_byte_color(float3(r)).x;
        float x=256.f*saturate(dot(lut[0].xyz,float3(d,b.x,1.f)));
        float y=256.f*saturate(d);
        uint i=min(uint(x),255u),j=min(uint(y),255u);
        b.xyz=float3(mix(lut[i+1u].x,lut[i+2u].x,x-float(i)));
        r=mix(lut[j+1u].y,lut[j+2u].y,y-float(j));
    }
    base*=b.xyz*mix(1.f,sample_map(c,tm.ids1.z,tri,u,v).x,clamp(tm.factors.z,0.f,1.f));
    rough*=r;metal*=sample_map(c,tm.ids0.z,tri,u,v).z;
    emission*=unlit?b.xyz:sample_map(c,tm.ids0.w,tri,u,v).xyz;
    if(tm.ids1.y!=0xffffffffu && !(c.mats[c.tris[tri].mat].flags&(64u|524288u))){
        ImageDescG m=c.images[tm.ids1.y];TexTriG t=c.uvs[tri];TriV g=c.triv[tri];
        float2 p0=tex_transform(m,map_uv(t.a,m.info.w)),p1=tex_transform(m,map_uv(t.b,m.info.w)),p2=tex_transform(m,map_uv(t.c,m.info.w));
        float3 l=sample_map(c,tm.ids1.y,tri,u,v).xyz*2.f-1.f;l.xy*=tm.factors.xy;
        n=tangent_normal(g,p1-p0,p2-p0,n,l);
    }
}
inline void make_frame(float3 n, thread float3 &t, thread float3 &b) {
    float s = copysign(1.0f, n.z);
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}
inline float3 to_local(float3 v, float3 t, float3 b, float3 n) { return float3(dot(v, t), dot(v, b), dot(v, n)); }
inline float3 to_world(float3 v, float3 t, float3 b, float3 n) { return v.x * t + v.y * b + v.z * n; }
inline float power_heuristic(float a, float b) {
    float a2 = a * a, b2 = b * b;
    if (a2 + b2 <= 0.0f || !isfinite(a2)) return 1.0f;
    return a2 / (a2 + b2);
}
inline float2 sample_disk(float u1, float u2) {
    float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f) return float2(0);
    float r, phi;
    if (a * a > b * b) { r = a; phi = (PI_F / 4.0f) * (b / a); }
    else { r = b; phi = (PI_F / 2.0f) - (PI_F / 4.0f) * (a / b); }
    return float2(r * cos(phi), r * sin(phi));
}
inline float3 sample_cos_hemisphere(float u1, float u2) {
    float2 d = sample_disk(u1, u2);
    return float3(d.x, d.y, sqrt(max(1.0f - d.x * d.x - d.y * d.y, 0.0f)));
}
inline float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * cos_theta, 1e-6f);
    return (1.0f - g2) / (4.0f * PI_F * denom * sqrt(denom));
}
inline float3 sample_hg(float3 d, float g, float u1, float u2, thread float &pdf) {
    float z = 2.f * u1 - 1.f;
    float den = 1.f + g * z;
    // Expand the usual (1+g*g - ((1-g*g)/(1+g*z))^2)/(2*g).
    float cos_theta = clamp((2.f*z*(1.f+g*g) + g*(3.f+z*z+g*g*(z*z-1.f))) /
                            (2.f*den*den), -1.f, 1.f);
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
    float phi = TAU_F * u2;
    float3 t, b;
    make_frame(d, t, b);
    pdf = hg_phase(cos_theta, g);
    return safe_normalize(to_world(float3(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta), t, b, d));
}
inline float3 ensure_valid_specular_reflection(float3 ng, float3 i, float3 n) {
    float iz = dot(i, ng);
    if (iz <= 0.0f) return ng;
    float ndi = dot(n, i);
    if (ndi <= 1e-4f) {
        float t = clamp((1e-3f - ndi) / max(iz - ndi, 1e-6f), 0.0f, 1.0f);
        n = safe_normalize(n * (1.0f - t) + ng * t);
        ndi = dot(n, i);
    }
    float3 r = n * (2.0f * ndi) - i;
    float threshold = min(0.9f * iz, 0.01f);
    if (dot(ng, r) >= threshold) return n;
    float3 xv = n - ng * dot(n, ng);
    if (dot(xv, xv) < 1e-12f) return ng;
    float3 x = safe_normalize(xv);
    float ix = dot(i, x);
    float a = ix * ix + iz * iz;
    float b = 2.0f * (a + iz * threshold);
    float c = (threshold + iz) * (threshold + iz);
    float disc = sqrt(max(b * b - 4.0f * a * c, 0.0f));
    float nz2 = ix < 0.0f ? 0.25f * (b + disc) / a : 0.25f * (b - disc) / a;
    float nx = sqrt(max(1.0f - nz2, 0.0f));
    float nz = sqrt(max(nz2, 0.0f));
    return safe_normalize(x * nx + ng * nz);
}
// A long camera ray can lose its last bits on the way back to a floor at
// z=0. The signed residual in o+d*t may exceed the normal offset itself.
// When eight relative rounding units reach the fixed near-zero offset, use
// the hardware barycentrics instead. A constant axis then stays exactly on
// the plane. Keep ray clearance, contact partners and shadow tmin unchanged.
constant float ORIGIN_STEP = 1.f / 65536.f;
inline bool long_segment(constant Params &P, float t) {
    return P.precise_hit && t >= ORIGIN_STEP / (8.f * FLT_EPSILON);
}
inline float3 surface_point(thread const Ctx &c, float3 o, float3 d, float t, uint tri, float u, float v) {
    if (long_segment(*c.P, t)) {
        TriV tv = c.triv[tri];
        return tv.v0.xyz + (u * tv.e1.xyz + v * tv.e2.xyz);
    }
    return o + d * t;
}

// Ray Tracing Gems ch. 6: robust origin offset along the (ray-side) geometric normal.
inline float3 offset_ray(float3 p, float3 n) {
    const float origin = 1.0f / 32.0f;
    const float float_scale = ORIGIN_STEP;
    const float int_scale = 256.0f;
    int3 of_i = int3(int_scale * n.x, int_scale * n.y, int_scale * n.z);
    float3 p_i = float3(as_type<float>(as_type<int>(p.x) + ((p.x < 0) ? -of_i.x : of_i.x)),
                        as_type<float>(as_type<int>(p.y) + ((p.y < 0) ? -of_i.y : of_i.y)),
                        as_type<float>(as_type<int>(p.z) + ((p.z < 0) ? -of_i.z : of_i.z)));
    return float3(fabs(p.x) < origin ? p.x + float_scale * n.x : p_i.x,
                  fabs(p.y) < origin ? p.y + float_scale * n.y : p_i.y,
                  fabs(p.z) < origin ? p.z + float_scale * n.z : p_i.z);
}

// ------------------------------------------------------------------------------------------------
// Owen-scrambled Sobol (identical integer math to sampler.rs)
// ------------------------------------------------------------------------------------------------

inline uint hash_u32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
inline uint hash_combine(uint seed, uint v) { return seed ^ (v + 0x9e3779b9u + (seed << 6) + (seed >> 2)); }
inline uint laine_karras(uint x, uint seed) {
    x += seed; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return x;
}
inline uint nus(uint x, uint seed) { return reverse_bits(laine_karras(reverse_bits(x), seed)); }
inline float to_unit(uint x) { return min(float(x >> 8) * (1.0f / 16777216.0f), 0.99999994f); }

struct Sampler { uint pixel_seed; uint sample_index; uint group; };
inline Sampler sampler_new(uint px, uint py, uint frame_seed, uint si) {
    Sampler s;
    s.pixel_seed = hash_u32(hash_combine(hash_u32((px * 0x8da6b343u) ^ (py * 0xd8163841u)), frame_seed));
    s.sample_index = si;
    s.group = 0;
    return s;
}
inline uint sobol(constant uint *T, uint index, uint dim) {
    if (dim == 0u) return reverse_bits(index);
    constant uint *t = T + dim * 1024u;
    return t[index & 0xffu] ^ t[256u + ((index >> 8) & 0xffu)] ^ t[512u + ((index >> 16) & 0xffu)] ^ t[768u + (index >> 24)];
}
inline float4 next4(thread Sampler &s, constant uint *T) {
    uint seed = hash_u32(hash_combine(s.pixel_seed, s.group));
    s.group += 1;
    uint idx = nus(s.sample_index, seed);
    float4 o;
    for (uint d = 0; d < 4; d++) {
        uint sv = sobol(T, idx, d);
        uint dseed = hash_u32(hash_combine(seed, d + 1));
        o[d] = to_unit(nus(sv, dseed));
    }
    return o;
}
inline float next1(thread Sampler &s) {
    uint seed = hash_u32(hash_combine(s.pixel_seed ^ 0xa511e9b3u, s.group));
    s.group += 1;
    uint idx = nus(s.sample_index, seed);
    return to_unit(nus(reverse_bits(idx), hash_u32(seed ^ 0x68e31da4u)));
}

// ------------------------------------------------------------------------------------------------
// Cycles procedural textures (cycles_tex.rs)
// ------------------------------------------------------------------------------------------------

inline uint rotl(uint x, uint k) { return (x << k) | (x >> (32u - k)); }
inline uint texture_hash_final(uint a, uint b, uint c) {
    c ^= b; c -= rotl(b, 14);
    a ^= c; a -= rotl(c, 11);
    b ^= a; b -= rotl(a, 25);
    c ^= b; c -= rotl(b, 16);
    a ^= c; a -= rotl(c, 4);
    b ^= a; b -= rotl(a, 14);
    c ^= b; c -= rotl(b, 24);
    return c;
}
inline uint hash_uint3(uint kx, uint ky, uint kz) {
    uint init = 0xdeadbeefu + (3u << 2) + 13u;
    return texture_hash_final(init + kx, init + ky, init + kz);
}
// Curves Info.Random is a persistent material attribute. In a single
// evaluated strand set its two keys are the curve index and zero. Use
// the full inclusive float conversion, independent of path RNG state.
inline float curve_random(uint strand) {
    uint init = 0xdeadbeefu + (2u << 2) + 13u;
    return float(texture_hash_final(init + strand, init, init)) * 0x1p-32f;
}
// The 3D F1 lattice uses PCG3D on signed integer cells. Multiply
// modulo 2^32, but preserve the sign in the middle arithmetic shift.
inline float3 cell_jitter(int3 lattice) {
    uint3 v=as_type<uint3>(lattice)*1664525u+1013904223u;
    for(int i=0;i<2;i++){
        v.x+=v.y*v.z;
        v.y+=v.z*v.x;
        v.z+=v.x*v.y;
        if(!i) v^=as_type<uint3>(as_type<int3>(v)>>16);
    }
    return float3(v&0x7fffffffu)*(1.f/2147483647.f);
}

// F1 distance and analytic derivative in 3D texture coordinates.
inline float4 cell_f1(float3 p) {
    float3 cell=floor(p), local=p-cell, grad=float3(0.f);
    float best=INFINITY;
    for(int k=0;k<27;++k){
        float3 offset=float3(k%3-1,(k/3)%3-1,k/9-1);
        float3 jitter=cell_jitter(int3(cell+offset));
        float3 delta=local-offset-jitter;
        float d=dot(delta,delta);
        if(d<best){grad=delta;best=d;}
    }
    float dist=sqrt(best);
    return float4(dist,grad/max(dist,1.e-9f));
}

inline float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
constant float3 GRAD3_LUT[16] = {
    float3( 1,  1,  0), float3(-1,  1,  0), float3( 1, -1,  0), float3(-1, -1,  0),
    float3( 1,  0,  1), float3(-1,  0,  1), float3( 1,  0, -1), float3(-1,  0, -1),
    float3( 0,  1,  1), float3( 0, -1,  1), float3( 0,  1, -1), float3( 0, -1, -1),
    float3( 1,  1,  0), float3( 0, -1,  1), float3(-1,  1,  0), float3( 0, -1, -1),
};
inline float dfade(float t) { float tm = t - 1.0f; return 30.0f * t * t * tm * tm; }
inline float grad3(uint hash, float x, float y, float z) {
    uint h = hash & 15u;
    float u = h < 8u ? x : y;
    float v = h < 4u ? y : ((h == 12u || h == 14u) ? x : z);
    return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}
inline float4 perlin_3d_grad(float x, float y, float z) {
    float flx = floor(x), fly = floor(y), flz = floor(z);
    float fx = x - flx, fy = y - fly, fz = z - flz;
    uint x0 = uint(int(flx)), y0 = uint(int(fly)), z0 = uint(int(flz));
    uint x1 = x0 + 1u, y1 = y0 + 1u, z1 = z0 + 1u;
    float u = fade(fx), v = fade(fy), w = fade(fz);
    float du = dfade(fx), dv = dfade(fy), dw = dfade(fz);
    float3 g000 = GRAD3_LUT[hash_uint3(x0, y0, z0) & 15u];
    float3 g100 = GRAD3_LUT[hash_uint3(x1, y0, z0) & 15u];
    float3 g010 = GRAD3_LUT[hash_uint3(x0, y1, z0) & 15u];
    float3 g110 = GRAD3_LUT[hash_uint3(x1, y1, z0) & 15u];
    float3 g001 = GRAD3_LUT[hash_uint3(x0, y0, z1) & 15u];
    float3 g101 = GRAD3_LUT[hash_uint3(x1, y0, z1) & 15u];
    float3 g011 = GRAD3_LUT[hash_uint3(x0, y1, z1) & 15u];
    float3 g111 = GRAD3_LUT[hash_uint3(x1, y1, z1) & 15u];
    float d000 = dot(g000, float3(fx,        fy,        fz));
    float d100 = dot(g100, float3(fx - 1.0f, fy,        fz));
    float d010 = dot(g010, float3(fx,        fy - 1.0f, fz));
    float d110 = dot(g110, float3(fx - 1.0f, fy - 1.0f, fz));
    float d001 = dot(g001, float3(fx,        fy,        fz - 1.0f));
    float d101 = dot(g101, float3(fx - 1.0f, fy,        fz - 1.0f));
    float d011 = dot(g011, float3(fx,        fy - 1.0f, fz - 1.0f));
    float d111 = dot(g111, float3(fx - 1.0f, fy - 1.0f, fz - 1.0f));
    float k0 = d000;
    float k1 = d100 - d000;
    float k2 = d010 - d000;
    float k3 = d001 - d000;
    float k4 = d000 - d100 - d010 + d110;
    float k5 = d000 - d010 - d001 + d011;
    float k6 = d000 - d100 - d001 + d101;
    float k7 = -d000 + d100 + d010 - d110 + d001 - d101 - d011 + d111;
    float val = k0 + k1 * u + k2 * v + k3 * w + k4 * u * v + k5 * v * w + k6 * w * u + k7 * u * v * w;
    float3 gi = mix(mix(mix(g000, g100, u), mix(g010, g110, u), v),
                    mix(mix(g001, g101, u), mix(g011, g111, u), v), w);
    float3 gr = gi + float3(du * (k1 + k4 * v + k6 * w + k7 * v * w),
                            dv * (k2 + k5 * w + k4 * u + k7 * w * u),
                            dw * (k3 + k6 * u + k5 * v + k7 * u * v));
    return float4(val, gr);
}
inline float4 snoise_3d_grad(float3 p) {
    float4 r = perlin_3d_grad(p.x, p.y, p.z);
    return isfinite(r.x) ? (0.9820f * r) : float4(0.0f);
}
inline float4 noise_fbm_grad(float3 p, float detail, float roughness, float lacunarity) {
    float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f;
    float3 gsum = float3(0.0f);
    int n = int(detail);
    for (int i = 0; i <= n; i++) {
        float4 t = snoise_3d_grad(fscale * p);
        sum += t.x * amp;
        gsum += t.yzw * (amp * fscale);
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    float rmd = detail - floor(detail);
    if (rmd != 0.0f) {
        float4 t = snoise_3d_grad(fscale * p);
        float sum2 = sum + t.x * amp;
        float3 gsum2 = gsum + t.yzw * (amp * fscale);
        float inv1 = 0.5f / maxamp;
        float inv2 = 0.5f / (maxamp + amp);
        float v = mix(sum * inv1 + 0.5f, sum2 * inv2 + 0.5f, rmd);
        float3 g = mix(gsum * inv1, gsum2 * inv2, rmd);
        return float4(v, g);
    }
    float inv = 0.5f / maxamp;
    return float4(sum * inv + 0.5f, gsum * inv);
}
inline float4 tex_noise_fac_grad(float3 co, float scale, float detail, float roughness, float lacunarity) {
    float4 r = noise_fbm_grad(co * scale, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f), lacunarity);
    return float4(r.x, r.yzw * scale);
}
inline float4 wave_sin_grad(uint kind, float3 p_in, float distortion, float detail, float dscale, float droughness) {
    float3 p = (p_in + 0.000001f) * 0.999999f;
    float n;
    float3 gn;
    if (kind == 0u) {
        float r = sqrt(p.x * p.x + p.y * p.y);
        n = r * 20.0f;
        gn = r > 1e-7f ? float3(p.x / r * 20.0f, p.y / r * 20.0f, 0.0f) : float3(0.0f);
    } else {
        n = (p.x + p.y + p.z) * 10.0f;
        gn = float3(10.0f, 10.0f, 10.0f);
    }
    if (distortion != 0.0f) {
        float4 fg = noise_fbm_grad(p * dscale, clamp(detail, 0.0f, 15.0f), clamp(droughness, 0.0f, 1.0f), 2.0f);
        n += distortion * (fg.x * 2.0f - 1.0f);
        gn += (distortion * 2.0f * dscale) * fg.yzw;
    }
    float a = n - PI_F * 0.5f;
    float val = 0.5f + 0.5f * sin(a);
    float3 gv = (0.5f * cos(a) * 0.999999f) * gn;
    return float4(val, gv);
}
inline float bi_mix(float v0, float v1, float v2, float v3, float x, float y) {
    float x1 = 1.0f - x;
    return (1.0f - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x);
}
inline float perlin_3d(float x, float y, float z) {
    float flx = floor(x), fly = floor(y), flz = floor(z);
    float fx = x - flx, fy = y - fly, fz = z - flz;
    uint x0 = uint(int(flx)), y0 = uint(int(fly)), z0 = uint(int(flz));
    uint x1 = x0 + 1u, y1 = y0 + 1u, z1 = z0 + 1u;
    float u = fade(fx), v = fade(fy), w = fade(fz);
    float a = bi_mix(grad3(hash_uint3(x0, y0, z0), fx, fy, fz),
                     grad3(hash_uint3(x1, y0, z0), fx - 1.0f, fy, fz),
                     grad3(hash_uint3(x0, y1, z0), fx, fy - 1.0f, fz),
                     grad3(hash_uint3(x1, y1, z0), fx - 1.0f, fy - 1.0f, fz), u, v);
    float b = bi_mix(grad3(hash_uint3(x0, y0, z1), fx, fy, fz - 1.0f),
                     grad3(hash_uint3(x1, y0, z1), fx - 1.0f, fy, fz - 1.0f),
                     grad3(hash_uint3(x0, y1, z1), fx, fy - 1.0f, fz - 1.0f),
                     grad3(hash_uint3(x1, y1, z1), fx - 1.0f, fy - 1.0f, fz - 1.0f), u, v);
    return (1.0f - w) * a + w * b;
}
inline float snoise_3d(float3 p) {
    float r = perlin_3d(p.x, p.y, p.z);
    return 0.9820f * (isfinite(r) ? r : 0.0f);
}
inline float noise_fbm(float3 p, float detail, float roughness, float lacunarity) {
    float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f;
    int n = int(detail);
    for (int i = 0; i <= n; i++) {
        float t = snoise_3d(fscale * p);
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    float rmd = detail - floor(detail);
    if (rmd != 0.0f) {
        float t = snoise_3d(fscale * p);
        float sum2 = sum + t * amp;
        float a = 0.5f * sum / maxamp + 0.5f;
        float b = 0.5f * sum2 / (maxamp + amp) + 0.5f;
        return (1.0f - rmd) * a + rmd * b;
    }
    return 0.5f * sum / maxamp + 0.5f;
}
inline float tex_noise_fac(float3 co, float scale, float detail, float roughness, float lacunarity) {
    return noise_fbm(co * scale, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f), lacunarity);
}
// kind: 0 rings Z, 1 bands diagonal
inline float wave_sin(uint kind, float3 p_in, float distortion, float detail, float dscale, float droughness) {
    float3 p = (p_in + 0.000001f) * 0.999999f;
    float n = kind == 0u ? sqrt(p.x * p.x + p.y * p.y) * 20.0f : (p.x + p.y + p.z) * 10.0f;
    if (distortion != 0.0f) {
        n += distortion * (noise_fbm(p * dscale, clamp(detail, 0.0f, 15.0f), clamp(droughness, 0.0f, 1.0f), 2.0f) * 2.0f - 1.0f);
    }
    return 0.5f + 0.5f * sin(n - PI_F * 0.5f);
}
inline float svm_checker(float3 p) {
    float x = (p.x + 0.000001f) * 0.999999f, y = (p.y + 0.000001f) * 0.999999f, z = (p.z + 0.000001f) * 0.999999f;
    uint xi = uint(abs(int(floor(x)))), yi = uint(abs(int(floor(y)))), zi = uint(abs(int(floor(z))));
    return (uint((xi % 2u) == (yi % 2u)) == (zi % 2u)) ? 1.0f : 0.0f;
}
inline float eval_height(device const MatG &m, float3 co) {
    switch (m.proc) {
        case 1: return tex_noise_fac(co, m.pscale, m.pa, 0.55f, 2.0f);
        case 2: return svm_checker(co * m.pscale);
        case 3: {
            float s = max(m.pscale, 0.1f);
            return wave_sin(0u, float3(co.x * s, co.y * s, co.z * 0.22f * s), max(m.pa * 0.45f, 1.0f), 4.5f, 2.0f, 0.55f);
        }
        case 4: {
            float s = max(m.pscale, 0.1f);
            return wave_sin(1u, co * s, 8.5f, 6.0f, 2.0f, 0.6f);
        }
        case 5: {
            float3 q = float3(co.x * m.pscale, co.y * max(m.pscale * 0.08f, 1.0f), co.z * m.pscale);
            return tex_noise_fac(q, 1.0f, 8.0f, 0.65f, 2.0f);
        }
        default: return 0.0f;
    }
}
inline float4 eval_height_grad(device const MatG &m, float3 co) {
    switch (m.proc) {
        case 1: return tex_noise_fac_grad(co, m.pscale, m.pa, 0.55f, 2.0f);
        case 2: return float4(svm_checker(co * m.pscale), 0.0f, 0.0f, 0.0f);
        case 3: {
            float s = max(m.pscale, 0.1f);
            float3 sc = float3(s, s, 0.22f * s);
            float4 r = wave_sin_grad(0u, co * sc, max(m.pa * 0.45f, 1.0f), 4.5f, 2.0f, 0.55f);
            return float4(r.x, r.yzw * sc);
        }
        case 4: {
            float s = max(m.pscale, 0.1f);
            float4 r = wave_sin_grad(1u, co * s, 8.5f, 6.0f, 2.0f, 0.6f);
            return float4(r.x, r.yzw * s);
        }
        case 5: {
            float3 sc = float3(m.pscale, max(m.pscale * 0.08f, 1.0f), m.pscale);
            float4 r = tex_noise_fac_grad(co * sc, 1.0f, 8.0f, 0.65f, 2.0f);
            return float4(r.x, r.yzw * sc);
        }
        default: return float4(0.0f);
    }
}
inline float3 color_ramp2(float fac, float p0, float3 c0, float p1, float3 c1) {
    if (fac <= p0) return c0;
    if (fac >= p1) return c1;
    return c0 + (c1 - c0) * ((fac - p0) / (p1 - p0));
}
inline float map_range01(float v, float to_min, float to_max) {
    float r = to_min + v * (to_max - to_min);
    return clamp(r, min(to_min, to_max), max(to_min, to_max));
}
inline void graph_from_fac(device const MatG &m, float f, thread float3 &albedo, thread float &rough) {
    float3 base = m.base.xyz;
    float r = m.base.w;
    albedo = base;
    rough = r;
    switch (m.proc) {
        case 1: albedo = base + (m.color2.xyz - base) * clamp(f, 0.0f, 1.0f); break;
        case 2: albedo = f == 1.0f ? base : m.color2.xyz; break;
        case 3:
            albedo = color_ramp2(f, 0.2f, m.color2.xyz, 0.8f, base);
            rough = map_range01(f, max(r - 0.10f, 0.05f), min(r + 0.10f, 0.98f));
            break;
        case 4: albedo = color_ramp2(f, 0.25f, base, 0.85f, m.color2.xyz); break;
        case 5: {
            float delta = clamp(m.pa * 0.6f, 0.02f, 0.35f);
            rough = map_range01(f, max(r - delta, 0.02f), min(r + delta, 0.95f));
            break;
        }
        default: break;
    }
}

// ------------------------------------------------------------------------------------------------
// microfacet (microfacet.rs)
// ------------------------------------------------------------------------------------------------

constant float MIN_GGX_ALPHA = 1e-4f;
// Smith masking for isotropic Beckmann. Use a direct normal-distribution
// draw except at grazing incidence, where the visible GGX proposal avoids
// wasting most of the directions. The PDF switch depends only on wi.
inline float beckmann_lambda(float z, float a2) {
    float a = z*rsqrt(max(1.e-20f,a2*(1.f-z*z)));
    if (a >= 1.6f) return 0.f;
    return max(0.f,(1.f-1.259f*a+.396f*a*a)/(3.535f*a+2.181f*a*a));
}
inline float3 beckmann_normal(float alpha, float u, float v) {
    float r = alpha*sqrt(-log(max(1.f-u,1.e-12f)));
    float phi = 2.f*PI_F*v;
    return normalize(float3(r*cos(phi),r*sin(phi),1.f));
}

inline float ggx_alpha(float alpha) { return max(alpha, MIN_GGX_ALPHA); }
inline float ggx_d_at(float3 n, float3 h, float a2) {
    float c = dot(n, h);
    float c2 = min(c * c, 1.0f);
    // Near the delta limit cos(theta) rounds to 1. Cross-product
    // sin² retains the angle and avoids c²*(a²-1)+1 cancellation.
    float s2;
    if (a2 < 1e-4f) {
        float3 s = cross(n, h);
        s2 = dot(s, s);
    } else {
        s2 = 1.0f - c2;
    }
    float d = s2 + c2 * a2;
    return a2 / max(PI_F * d * d, 1e-30f);
}
inline float ggx_lambda(float c, float a2) {
    float c2 = max(c * c, 1e-12f);
    float tan2 = max((1.0f - c2) / c2, 0.0f);
    return 0.5f * (sqrt(1.0f + a2 * tan2) - 1.0f);
}
inline float2 fresnel_dielectric(float cos_i, float eta) {
    float ci = clamp(cos_i, 0.0f, 1.0f);
    float sin_t2 = (1.0f - ci * ci) / (eta * eta);
    if (sin_t2 >= 1.0f) return float2(1.0f, 0.0f);
    float ct = sqrt(1.0f - sin_t2);
    float rs = (ci - eta * ct) / (ci + eta * ct);
    float rp = (eta * ci - ct) / (eta * ci + ct);
    return float2(0.5f * (rs * rs + rp * rp), ct);
}
inline float f0_from_ior(float ior) { float r = (ior - 1.0f) / (ior + 1.0f); return r * r; }
inline float fresnel_dielectric_fss(float eta) {
    if (eta < 1.0f) return 0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
    return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}
inline float3 sample_vndf(float3 wi, float alpha, float u1, float u2) {
    float3 v = float3(alpha * wi.x, alpha * wi.y, wi.z);
    v /= max(length(v), 1e-12f);
    float phi = TAU_F * u1;
    float z = (1.0f - u2) * (1.0f + v.z) - v.z;
    float st = sqrt(max(1.0f - z * z, 0.0f));
    float3 h = float3(st * cos(phi) + v.x, st * sin(phi) + v.y, z + v.z);
    float3 m = float3(alpha * h.x, alpha * h.y, max(h.z, 1e-7f));
    return m / length(m);
}
inline void lerp_idx(float x, thread uint &i0, thread uint &i1, thread float &t) {
    float xx = clamp(x, 0.0f, 1.0f) * float(TAB_RES - 1);
    i0 = min(uint(xx), TAB_RES - 1);
    i1 = min(i0 + 1, TAB_RES - 1);
    t = xx - float(i0);
}
inline float2 tab_e(device const float *tab, float alpha, float mu) {
    uint r0, r1, y0, y1; float tr, ty;
    lerp_idx(sqrt(max(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrt(max(mu, 0.0f)), y0, y1, ty);
    float a = tab[r0 * TAB_RES + y0] * (1.0f - ty) + tab[r0 * TAB_RES + y1] * ty;
    float b = tab[r1 * TAB_RES + y0] * (1.0f - ty) + tab[r1 * TAB_RES + y1] * ty;
    float e = a * (1.0f - tr) + b * tr;
    device const float *ea = tab + TAB_RES * TAB_RES;
    float eav = ea[r0] * (1.0f - tr) + ea[r1] * tr;
    return float2(e, eav);
}
inline float table_lerp3(device const float *s, uint r0, uint r1, uint y0, uint y1, uint z0, uint z1,
                         float tr, float ty, float tz) {
    uint a = (r0 * TAB_RES + y0) * TAB_RES, b = (r0 * TAB_RES + y1) * TAB_RES;
    uint c = (r1 * TAB_RES + y0) * TAB_RES, d = (r1 * TAB_RES + y1) * TAB_RES;
    float q0 = mix(s[a + z0], s[a + z1], tz);
    float q1 = mix(s[b + z0], s[b + z1], tz);
    float q2 = mix(s[c + z0], s[c + z1], tz);
    float q3 = mix(s[d + z0], s[d + z1], tz);
    return mix(mix(q0, q1, ty), mix(q2, q3, ty), tr);
}
inline float tab_s_ior(device const float *tab, float alpha, float mu, float ior) {
    device const float *s = tab + TAB_RES * TAB_RES + TAB_RES;
    uint r0, r1, y0, y1, z0, z1; float tr, ty, tz;
    lerp_idx(sqrt(max(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrt(max(mu, 0.0f)), y0, y1, ty);
    lerp_idx(sqrt(fabs((ior - 1.0f) / (ior + 1.0f))), z0, z1, tz);
    return table_lerp3(s, r0, r1, y0, y1, z0, z1, tr, ty, tz);
}
inline float3 energy_multiplier(device const float *tab, float alpha, float mu, float3 fss) {
    float2 ee = tab_e(tab, alpha, mu);
    float missing = (1.0f - ee.x) / ee.x;
    float3 out;
    for (int k = 0; k < 3; k++) {
        float f = fss[k];
        float fms = f * ee.y / max(1.0f - f * (1.0f - ee.y), 1e-6f);
        out[k] = 1.0f + fms * missing;
    }
    return out;
}
inline float2 lookup_glass(device const float *tab, float alpha, float mu, float eta, uint offset) {
    uint OFF_GE = offset;
    uint OFF_GE_INV = OFF_GE + TAB_RES * TAB_RES * TAB_RES;
    uint OFF_GE_AVG = OFF_GE_INV + TAB_RES * TAB_RES * TAB_RES;
    uint OFF_GE_INV_AVG = OFF_GE_AVG + TAB_RES * TAB_RES;
    device const float *tbl = eta >= 1.0f ? (tab + OFF_GE) : (tab + OFF_GE_INV);
    device const float *tavg = eta >= 1.0f ? (tab + OFF_GE_AVG) : (tab + OFF_GE_INV_AVG);
    uint r0, r1, y0, y1, z0, z1; float tr, ty, tz;
    lerp_idx(sqrt(max(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrt(max(mu, 0.0f)), y0, y1, ty);
    lerp_idx(sqrt(fabs((eta - 1.0f) / (eta + 1.0f))), z0, z1, tz);
    float acc = table_lerp3(tbl, r0, r1, y0, y1, z0, z1, tr, ty, tz);
    float eav = mix(mix(tavg[r0 * TAB_RES + z0], tavg[r0 * TAB_RES + z1], tz),
                    mix(tavg[r1 * TAB_RES + z0], tavg[r1 * TAB_RES + z1], tz), tr);
    return float2(acc, eav);
}
inline float2 tab_glass_e(device const float *tab, float alpha, float mu, float eta) {
    uint offset = TAB_RES * TAB_RES + TAB_RES + TAB_RES * TAB_RES * TAB_RES;
    return clamp(lookup_glass(tab, alpha, mu, eta, offset), 1.e-3f, 1.f);
}
inline float3 glass_energy_multiplier(device const float *tab, float alpha, float mu, float eta, float3 tint_t, bool directional = false) {
    if (alpha <= 1e-4f) return float3(1.0f);
    float2 ee = tab_glass_e(tab, alpha, mu, eta);
    float missing = (1.0f - ee.x) / ee.x;
    float fss = fresnel_dielectric_fss(eta);
    float3 out;
    for (int k = 0; k < 3; k++) {
        float c = directional ? tint_t[k] : tint_t[k] + (1.0f - tint_t[k]) * fss;
        float fms = c * ee.y / max(1.0f - c * (1.0f - ee.y), 1e-6f);
        out[k] = 1.0f + fms * missing;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------
// Principled closure
// ------------------------------------------------------------------------------------------------

#define K_DIFFUSE 0u
#define K_SPEC 1u
#define K_METAL 2u
#define K_COAT 3u
#define K_GLASS 4u
#define K_FIBER 5u
#define K_CONE 6u
#define K_SHEEN 7u
#define K_TRANSLUCENT 8u
#define L_DIFFUSE 0u
#define L_GLOSSY 1u
#define L_TRANSMIT 2u
#define L_STRAIGHT 3u
#define L_MIRROR 4u
#define L_REFRACT 5u
#define MAX_LOBES 5
#define GUIDE_ROUGHNESS 0.075f

// tint: metal F0 (Schlick base) or glass transmission tint; unused by the other lobes.
// Filter Glossy broadens the sampled distribution after material setup.
// Its artificial width must not feed the directional energy tables or
// the exit attenuation of an overlying layer. Retain both widths.
struct Lobe { uint kind; float alpha; float eta; float sw; float3 n; float3 tint; float3 weight; float intrinsic; };
struct Closure {
    bool directional;
    uint caustics;
#if NB_RECIPROCAL
    device const float *tab;
#endif
    Lobe lobes[MAX_LOBES]; uint n; float sw_sum; float3 emission; float3 ng; };
// Denoiser-guide accumulation (Cycles: diffuse-ish lobes' albedo, specular chains pass through).
struct Aov { float3 diff_alb; float3 spec_alb; float3 nsum; float sum_w; float nonspec_w; bool weighted; };

inline void push_lobe(thread Closure &c, Lobe l, float3 albedo, float guide_alpha, bool want_aov, thread Aov &aov) {
    if (c.n < MAX_LOBES && l.sw > 0.0f) {
        l.intrinsic = guide_alpha;
        c.lobes[c.n] = l;
        c.n += 1;
        c.sw_sum += l.sw;
        if (want_aov) {
            if (aov.weighted) {
                // Denoising features use reflected energy and GGX alpha (not
                // perceptual roughness), independent of path-selection weights.
                float diffuse = l.kind==K_DIFFUSE ? 1.f : smoothstep(0.f,.15f,guide_alpha);
                float w = avg3(albedo);
                aov.diff_alb += albedo*diffuse;
                aov.spec_alb += albedo*(1.f-diffuse);
                aov.nonspec_w += w*diffuse;
                aov.nsum += l.n*w;
                aov.sum_w += w;
                return;
            }
            // guide_alpha is GGX alpha, i.e. perceptual roughness squared.
            // Follow only near-delta chains; rough metal surfaces must contribute
            // their albedo and normal instead of noisy reflected scenery.
            if (l.kind == K_DIFFUSE || guide_alpha > GUIDE_ROUGHNESS * GUIDE_ROUGHNESS) {
                aov.diff_alb += albedo;
                aov.nonspec_w += l.sw;
            } else {
                aov.spec_alb += albedo;
            }
            aov.nsum += l.n * l.sw;
            aov.sum_w += l.sw;
        }
    }
}

// See pathtracer.rs for the normalization and sampling measure.
// The additive multiple-scattering lobe includes the first bounce's
// tint too. Keep the attenuation of buried layers in sync with evaluation.
inline float3 multi_tint(float3 color, float avg_loss) {
    return color * color * (1.f - avg_loss) / max(1.f - color * avg_loss, float3(1.e-6f));
}

inline float layer_reflection(device const float *tab, float alpha, float mu, float eta) {
    if (alpha == 0.f) return fresnel_dielectric(mu, eta).x;
    float2 ee = tab_e(tab, alpha, mu);
    float s = tab_s_ior(tab, alpha, mu, max(eta, 1.f / eta));
    float single = mix(f0_from_ior(eta), 1.f, s);
    float f = fresnel_dielectric_fss(eta);
    float multi = multi_tint(float3(f), 1.f - ee.y).x;
    return saturate(mix(multi, single, ee.x));
}

// Directional and mean flux blocked between dielectric interfaces.
// See pathtracer/coat.rs. The reference-only table follows the product
// and glass reflection tables. Its first dimension is coat roughness.
inline float2 coat_loss(device const float *tab, float alpha, float mu, float eta, float coat_alpha) {
    if (eta < 1.f) return float2(0.f);
    uint slice = TAB_RES * TAB_RES * TAB_RES;
    device const float *data = tab + TAB_RES + 5u * TAB_RES * TAB_RES + 5u * slice + 3072u; // sheen LTC precedes reflection data
    uint c0, c1, r0, r1, y0, y1, z0, z1;
    float tc, tr, ty, tz;
    lerp_idx(sqrt(coat_alpha), c0, c1, tc);
    lerp_idx(sqrt(alpha), r0, r1, tr);
    lerp_idx(sqrt(mu), y0, y1, ty);
    lerp_idx(sqrt((eta - 1.f) / (eta + 1.f)), z0, z1, tz);
    float a = table_lerp3(data + c0 * slice, r0, r1, y0, y1, z0, z1, tr, ty, tz);
    float b = table_lerp3(data + c1 * slice, r0, r1, y0, y1, z0, z1, tr, ty, tz);
    float mean = table_lerp3(data + TAB_RES * slice, c0, c1, r0, r1, z0, z1, tc, tr, tz);
    return float2(mix(a, b, tc), mean);
}

// Directional LTC scale, shear and single-scatter albedo. See sheen_ltc.in.
inline float3 sheen_ltc(device const float *tab, float mu, float roughness) {
    float2 st = saturate(float2(mu, roughness)) * 31.f;
    uint2 q = min(uint2(st), uint2(30u));
    float2 f = st - float2(q);
    float3 abc;
    const uint offset = TAB_RES * (3u * TAB_RES * TAB_RES + 3u * TAB_RES + 1u);
    for (uint k = 0; k < 3; ++k) {
        device const float *r = tab + offset + 1024u*k + q.x + 32u*q.y;
        abc[k] = mix(mix(r[0], r[1], f.x), mix(r[32], r[33], f.x), f.y);
    }
    return abc;
}

inline Closure build_closure(bool directional, uint caustics, device const MatG &m, device const float *tab, float3 base, float rough_in, float coat_roughness, float surface_ior, float3 n, float3 ng,
                             float3 wi, bool backfacing, float blur, bool want_aov, thread Aov &aov, float metal, float3 emission, bool unlit, float3 sheen_n, float3 coat_n, float gain=1.f, bool second=false, float4 sheen_layer=float4(0), float sheen_rough=.5f) {
    Closure c;
#if NB_RECIPROCAL
    c.tab = tab;
#endif
    c.directional = directional;
    c.caustics = caustics;
    bool reciprocal = NB_RECIPROCAL && !directional;
    c.n = 0; c.sw_sum = 0.0f; c.emission = float3(0); c.ng = ng;
    if (FC_HAS_TEXTURE && unlit) {c.emission=emission;return c;}
    float3 w = float3(gain);
    float rough = clamp(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float metallic_in = metal, ior_in = surface_ior, trans_in = m.p1.z, coat_in = second ? m.p2.w : m.p1.w;

    if ((m.flags & 256u) || (second && sheen_layer.w > 0.f)) {
        float4 sheet = second ? sheen_layer : m.color2;
        float3 abc = sheen_ltc(tab, dot(sheen_n,wi), second ? sheen_rough : m.pa);
        if (abc.x > 1.e-5f && abc.z > 1.e-5f) {
            float energy = saturate(abc.z * sheet.w);
            float3 weight = gain * energy * sheet.xyz;
            // Sheen is diffuse for bump shadowing. The LTC parameters
            // already occupy alpha and eta, so keep the reference in tint.
            float3 reference=(m.flags&524288u) ? coat_n : float3(0);
            Lobe sheen = Lobe{K_SHEEN,abc.x,abc.y,avg3(weight),sheen_n,reference,weight};
            push_lobe(c, sheen, weight, 1.f, want_aov, aov);
            w *= 1.f - energy;
        }
    }
    float coat_w = reciprocal ? saturate(coat_in) : max(coat_in, 0.0f);
    if ((caustics & 1u) && coat_w > WEIGHT_CUTOFF) {
        float3 cn = ensure_valid_specular_reflection(ng, wi, coat_n);
        float cr = clamp(coat_roughness, 0.0f, 1.0f);
        float ca = cr * cr;
        float mu = max(dot(wi, cn), 0.0f);
        float f0 = f0_from_ior(COAT_IOR);
        float albedo = reciprocal ? layer_reflection(tab, ca, mu, COAT_IOR)
                              : mix(f0, 1.0f, tab_s_ior(tab, ca, mu, COAT_IOR));
        float3 em = reciprocal ? float3(1.f) : energy_multiplier(tab, ca, mu, float3(fresnel_dielectric_fss(COAT_IOR)));
        float3 cw = w * coat_w;
        Lobe l; l.kind = K_COAT; l.n = cn; l.alpha = max(ca, blur); l.eta = COAT_IOR; l.tint = float3(1);
        l.weight = cw * em; l.sw = avg3(cw) * albedo;
        push_lobe(c, l, cw * albedo, ca, want_aov, aov);
        float a = coat_w * albedo;
        w = max(w - a * w, float3(0));
    }
    float coat_entry = w.x;
    if (!is_zero(emission)) c.emission = emission * w;

    if (m.flags & 512u) {
        // Emission was already scaled at extraction for the mesh-light CDF.
        float3 wt = m.color2.xyz * m.color2.w;
        Lobe lt = Lobe{K_TRANSLUCENT,1.f,1.f,avg3(wt),wi,float3(0),wt};
        push_lobe(c, lt, wt, 1.f, want_aov, aov);
        w *= 1.f-m.color2.w;
    }
    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    float mu = max(dot(wi, sn), 0.0f);
    float3 cb = clamp(base, 0.0f, 1.0f);

    if (m.flags & 4096u) {
        float3 tint = (m.flags&33554432u) ? cb : m.color2.xyz;
        float3 reflectance = tint*m.color2.w;
        float3 axis = (m.flags&4194304u) ? ensure_valid_specular_reflection(ng,wi,coat_n) : sn;
        float model = (m.flags&32768u) ? -2.f : -1.f;
        Lobe l = Lobe{K_METAL, max(alpha0,blur), model, avg3(reflectance),axis,tint,float3(m.color2.w)};
        push_lobe(c,l,reflectance,alpha0,want_aov,aov);
        w *= 1.f-m.color2.w;
        ior_in=1.f;
    }
    float metallic = clamp(metallic_in, 0.0f, 1.0f);
    if (metallic > WEIGHT_CUTOFF) {
        float3 fss = mix(cb, float3(1.0f), 1.0f / 21.0f);
        float3 em = reciprocal ? float3(1.f) : energy_multiplier(tab, alpha0, mu, fss);
        float3 mw = w * metallic;
        float s = pow(1.0f - mu, 5.0f);
        float3 alb = mix(cb, float3(1.0f), s);
        Lobe l; l.kind = K_METAL; l.n = sn; l.alpha = max(alpha0, blur); l.eta = 1.0f; l.tint = cb;
        if (m.flags & 32u) {
            l.eta = -1.f;
            alb = cb;
            if (m.flags & 32768u) {
                l.eta = -2.f; // isotropic Beckmann, no GGX multiple scattering
                em = float3(1.f);
            } else {
                em = energy_multiplier(tab, alpha0, mu, cb);
            }
        }
        l.weight = mw * em; l.sw = avg3(mw) * avg3(alb);
        if (caustics & 1u) push_lobe(c, l, mw * alb, alpha0, want_aov, aov);
        w *= (1.0f - metallic);
    }

    float ior = max(ior_in, 1e-5f);
    float trans = clamp(trans_in, 0.0f, 1.0f);
    if (FC_HAS_TRANSMISSION && trans > WEIGHT_CUTOFF) {
        float3 tw = w * trans;
        float3 tint_t = sqrt(cb);
        float eta = backfacing ? 1.0f / ior : ior;
        float3 em = reciprocal || eta == 1.f ? float3(1.f) : glass_energy_multiplier(tab, alpha0, mu, eta, tint_t, directional);
        float refl = mix(f0_from_ior(ior), 1.0f, tab_s_ior(tab, alpha0, mu, max(ior, 1.0f / ior)));
        float alb = refl + (1.0f - refl) * avg3(tint_t);
        Lobe l; l.kind = K_GLASS; l.n = sn; l.alpha = max(alpha0, blur); l.eta = eta; l.tint = tint_t;
        l.weight = tw * em; l.sw = avg3(tw) * alb;
        if (caustics) push_lobe(c, l, tw * alb, alpha0, want_aov, aov);
        w *= (1.0f - trans);
    }

    // Pass the coat transmission through to the substrate specular lobe.
    if ((caustics & 1u) && fabs(ior - 1.0f) > 1e-6f && maxc(w) > 0.0f) {
        float f0 = f0_from_ior(ior);
        float s = tab_s_ior(tab, alpha0, mu, max(ior, 1.0f / ior));
        float albedo = mix(f0, 1.0f, s);
        float3 em = reciprocal ? float3(1.f) : energy_multiplier(tab, alpha0, mu, float3(fresnel_dielectric_fss(ior)));
        // Multiscatter darkening em * E rides on the layer, as Cycles' closure_layer_albedo (pathtracer.rs).
        float layer = reciprocal ? layer_reflection(tab, alpha0, mu, ior)
                             : albedo * em.x * tab_e(tab, alpha0, mu).x;
        Lobe l; l.kind = K_SPEC; l.n = sn; l.alpha = max(alpha0, blur); l.eta = ior;
        l.tint = (m.flags & (524288u | 128u)) ? coat_n : float3(0);
        l.weight = w * em; l.sw = avg3(w) * layer;
        float escaped = layer;
        if (reciprocal && coat_w > WEIGHT_CUTOFF) {
            float cr = saturate(m.p2.x);
            float blocked = coat_loss(tab, alpha0, mu, ior, cr * cr).x;
            escaped = max(0.f, layer - coat_w * blocked / coat_entry);
        }
        push_lobe(c, l, w * escaped, alpha0, want_aov, aov);
        w = max(w * (1.0f - escaped), float3(0));
    }

    float3 dw = max(base, float3(0)) * w;
    if (maxc(dw) > 0.0f) {
        Lobe l; l.kind = K_DIFFUSE; l.n = n; l.alpha = 1.0f; l.eta = 1.0f; l.tint = float3(1);
        if(m.flags&524288u) {
            l.eta=0.f;
            l.tint=coat_n;
        }
        if(m.flags&64u){ l.kind=K_CONE; l.eta=m.pscale; }
        l.weight = dw; l.sw = avg3(dw);
        push_lobe(c, l, dw, 1.0f, want_aov, aov);
    }
    return c;
}

// Round hair model. z=sin(theta)=dot(wo,T), dOmega=dz dphi.
// The Chiang longitudinal density is the marginal of a tilted spherical
// exponential. Azimuth uses a logistic distribution truncated to [-pi,pi].
// R, TT, TRT and the internally reflected remainder share one mixture PDF.
struct FiberTerms {
    float3 a,b;
    float3 r,tt,trt,residual;
    float4 prob,variance;
    float3 azimuth;
    float s,scale;
    float sin_i,cos_i;
};

inline float fiber_scale(float r) {
    return max(.1f,5.969f+r*(-.215f+r*(2.532f+r*(-10.73f+r*(5.574f+r*.245f)))));
}
inline float fiber_variance(float beta) {
    float v=beta*(.726f+.812f*beta)+3.7f*pow(beta,20.f);
    return v*v;
}
inline FiberTerms fiber_terms(thread const Lobe &l,float3 wi) {
    FiberTerms f;
    float z = clamp(dot(wi,l.n),-.99999f,.99999f);
    f.a=safe_normalize(wi-z*l.n);
    f.b=cross(l.n,f.a);
    float h=clamp(dot(l.tint,f.b),-.9999f,.9999f);
    float cos_i=sqrt(1.f-z*z);
    float cos_t=sqrt(max(1.f-z*z/(l.eta*l.eta),.01f));
    float gamma_i=asin(h),gamma_t=asin(h*cos_i/(l.eta*cos_t));
    float F=fresnel_dielectric(cos_i*cos(gamma_i),l.eta).x;
    // A fiber carries the absorption coefficient, longitudinal
    // variance and azimuthal scale, all computed once at intersection.
    float3 tr=exp(-l.weight*(2.f*cos(gamma_t)/cos_t));
    f.r=float3(F);
    f.tt=tr*((1.f-F)*(1.f-F));
    f.trt=f.tt*(tr*F);
    f.residual=f.trt*(tr*F)/max(1.f-tr*F,float3(.0001f));
    float3 luma=float3(.2126f,.7152f,.0722f);
    f.prob=float4(F,dot(f.tt,luma),dot(f.trt,luma),dot(f.residual,luma));
    f.prob/=max(dot(f.prob,float4(1)),1.e-8f);
    f.sin_i=z; f.cos_i=cos_i;
    f.variance=l.alpha*float4(1,.25,4,4);
    f.s=l.sw;
    f.scale=1.f/tanh(.5f*PI_F/f.s);
    f.azimuth=float3(2.f*gamma_i,PI_F+2.f*(gamma_i-gamma_t),2.f*gamma_i-4.f*gamma_t);
    return f;
}
// exp(-x) I0(x) for x>=0. Power series for small arguments,
// asymptotic expansion above eight to avoid overflow on smooth fibers.
inline float4 fiber_i0e(float4 x) {
    float4 y=min(x,8.f);
    y*=.25f*y;
    float4 term=1.f, sum=1.f;
    for(int j=1;j<=14;j++){term*=y/float(j*j); sum+=term;}
    float4 u=1.f/max(x,8.f);
    float4 large=sqrt(u/TAU_F)*(1.f+u*(.125f+u*(.0703125f+u*(.07324219f+u*.1121521f))));
    return select(large,exp(-x)*sum,x<=8.f);
}
inline float4 fiber_eval(thread const Lobe &l,float3 wi,float3 wo) {
    FiberTerms f=fiber_terms(l,wi);
    float phi=atan2(dot(f.b,wo),dot(f.a,wo));
    float z=clamp(dot(l.n,wo),-1.f,1.f), cc=f.cos_i*sqrt(1.f-z*z);
    float4 iv=1.f/f.variance;
    float4 axial=fiber_i0e(iv*cc)*exp(min(0.f,cc-1.f-z*f.sin_i)*iv)*iv/(1.f-exp(-2.f*iv));
    float3 delta=phi-f.azimuth;
    delta-=TAU_F*round(delta/TAU_F);
    float3 v=exp(-abs(delta)/f.s);
    float3 az=f.scale*v/(f.s*(1.f+v)*(1.f+v));
    float4 pdf=axial*float4(az,1.f/TAU_F);
    return float4(f.r*pdf.x+f.tt*pdf.y+f.trt*pdf.z+f.residual*pdf.w,dot(f.prob,pdf));
}
inline float3 fiber_sample(thread const Lobe &l,float3 wi,float4 u, thread uint &label) {
    FiberTerms f=fiber_terms(l,wi);
    int i=u.x<f.prob.x ? 0 : (u.x<f.prob.x+f.prob.y ? 1 : (u.x<1.f-f.prob.w ? 2:3));
    label=i==0 ? L_GLOSSY:L_TRANSMIT;
    float v=f.variance[i];
    float c=clamp(1.f+v*log(max(1.e-20f,mix(exp(-2.f/v),1.f,u.y))),-1.f,1.f);
    float z=clamp(-c*f.sin_i+sqrt(max(0.f,1.f-c*c))*cos(TAU_F*u.z)*f.cos_i,-1.f,1.f);
    float q=clamp(.5f+(u.w-.5f)/f.scale,1.e-7f,.9999999f);
    float phi=i==3 ? TAU_F*u.w:f.azimuth[i]+f.s*log(q/(1.f-q));
    return z*l.n+sqrt(max(0.f,1.f-z*z))*(f.a*cos(phi)+f.b*sin(phi));
}

// returns f*cos in xyz, pdf in w
inline float bump_visibility(float3 reference,float3 normal,float3 wo,bool smooth=true) {
    if (is_zero(reference)) return 1.f;
    float z=dot(reference,wo), alignment=dot(reference,normal);
    if (z*alignment<0.f) return 0.f;
    if (!smooth || abs(alignment)>=1.f || abs(z)>=1.f) return 1.f;
    if (abs(z)<1.e-6f) return 0.f;
    float a2=saturate(.125f*(1.f/max(1.e-12f,alignment*alignment)-1.f));
    return 1.f/(1.f+ggx_lambda(z,a2));
}
inline float4 eval_lobe(thread const Lobe &l, float3 wi, float3 wo, bool geo_trans, bool directional = false) {
    if (l.kind != K_DIFFUSE && l.kind <= K_GLASS && l.alpha == 0.f) return float4(0);
    float3 n = l.n;
    if (l.kind == K_FIBER) return fiber_eval(l,wi,wo);
    if (l.kind == K_TRANSLUCENT) {
        float pdf = geo_trans ? max(0.f,-dot(n,wo))*INV_PI_F : 0.f;
        return float4(l.weight*pdf,pdf);
    }
    if (l.kind == K_SHEEN) {
        float z = dot(n,wo);
        if (geo_trans || z <= 0.f) return float4(0);
        float3 axis = wi - n*dot(wi,n);
        float3 t, b;
        make_frame(n,t,b);
        if (dot(axis,axis) > 1.e-9f) t = normalize(axis);
        // Inverse transform (a*x + b*z, a*y, z). Include the solid-angle Jacobian.
        float a = l.alpha, shear = l.eta;
        float3 v = a*(wo-n*z) + shear*z*t;
        float d = a / max(dot(v,v)+z*z, 1.e-12f);
        float pdf = INV_PI_F*z*d*d;
        float shadow=bump_visibility(l.tint,n,wo);
        return shadow>0.f ? float4(l.weight*(pdf*shadow),pdf) : float4(0);
    }
    if(l.kind==K_CONE) {
        if(geo_trans) return float4(0);
        // Integrate max(0,A cos(phi)+B) over uniformly oriented normals
        // with fixed inclination. The same marginal drives the MIS density.
        float mu=clamp(dot(n,wo),-1.f,1.f);
        float a=sqrt(max(0.f,(1.f-mu*mu)*(1.f-l.eta*l.eta)));
        float b=l.eta*mu;
        float avg=max(0.f,b);
        if(a>abs(b)) avg=(sqrt(max(0.f,a*a-b*b))+b*acos(-b/a))*INV_PI_F;
        float pdf=avg*INV_PI_F;
        return float4(l.weight*pdf,pdf);
    }
    if (l.kind == K_DIFFUSE) {
        if (geo_trans) return float4(0);
        float c = dot(n, wo);
        if (c <= 0.0f) return float4(0);
        // GGX masking changes the value, never the proposal density.
        // Diffuse has no IOR. Zero encodes a smoothed bump boundary,
        // negative a hard one, and positive an ordinary unperturbed lobe.
        float shadow=l.eta<=0.f ? bump_visibility(l.tint,n,wo,l.eta==0.f) : 1.f;
        if (shadow==0.f) return float4(0);
        return float4(l.weight * (c * INV_PI_F*shadow), c * INV_PI_F);
    }
    if (!FC_HAS_TRANSMISSION || l.kind != K_GLASS) {
        if (geo_trans) return float4(0);
        float cni = dot(n, wi), cno = dot(n, wo);
        if (cni <= 0.0f || cno <= 0.0f) return float4(0);
        float3 h = safe_normalize(wi + wo);
        float chi = max(dot(h, wi), 0.0f);
        float3 f;
        if (l.kind == K_METAL) {
            float s = pow(1.0f - chi, 5.0f);
            f = l.eta<0.f ? l.tint : mix(l.tint, float3(1.0f), s);
        } else {
            f = float3(fresnel_dielectric(chi, l.eta).x);
        }
        float alpha = ggx_alpha(l.alpha);
        float a2 = alpha * alpha;
        if (l.kind == K_METAL && l.eta == -2.f) {
            // Use the transverse component for sharp highlights to avoid
            // cancellation in 1-cos^2(theta).
            float z = clamp(dot(n,h),0.f,1.f);
            float z2 = max(z*z,1.e-12f);
            float3 t = cross(n,h);
            float d = exp(-dot(t,t)/(a2*z2))*INV_PI_F/(a2*z2*z2);
            float g = .25f*d/(cni*(1.f+beckmann_lambda(cni,a2)+beckmann_lambda(cno,a2)));
            float pdf = cni > alpha ? .25f*d*z/max(chi,1.e-12f)
                : .25f*ggx_d_at(n,h,a2)/(cni*(1.f+ggx_lambda(cni,a2)));
            return float4(l.weight*f*g,pdf);
        }
        float d = ggx_d_at(n, h, a2);
        float li = ggx_lambda(cni, a2), lo = ggx_lambda(cno, a2);
        float common = d / cni * 0.25f;
        float pdf = common / (1.0f + li);
        float g = common / (1.0f + li + lo);
        return float4(l.weight * f * g, pdf);
    }
    float cni = dot(n, wi);
    if (cni <= 0.0f) return float4(0);
    float cno = dot(n, wo);
    bool is_trans = cno < 0.0f;
    if (is_trans != geo_trans) return float4(0);
    float eta = l.eta;
    if (eta == 1.f) return float4(0); // discrete straight-through only
    float3 hu = is_trans ? -(wo * eta + wi) : (wi + wo);
    float hl = length(hu);
    if (hl <= 1e-12f) return float4(0);
    // The reference cosine proposal also reaches directions for which
    // the single-scatter transmission has no support (pathtracer.rs).
    float3 h = hu / hl;
    float chi = dot(h, wi), cho = dot(h, wo);
    if (!directional && (NB_REF || NB_RECIPROCAL) && is_trans && (chi * cho >= 0.f || chi * dot(h, n) <= 0.f)) return float4(0);
    float fr = fresnel_dielectric(fabs(chi), eta).x;
    float3 refl = float3(fr);
    float3 tr = l.tint * (1.0f - fr);
    float pr = avg3(refl) / max(avg3(refl) + avg3(tr), 1e-12f);
    float alpha = ggx_alpha(l.alpha);
    float a2 = alpha * alpha;
    float d = ggx_d_at(n, h, a2);
    float li = ggx_lambda(cni, a2), lo = ggx_lambda(cno, a2);
    float common = d / cni * (is_trans ? (eta / hl) * (eta / hl) * fabs(chi * cho) : 0.25f);
    float lobe_pdf = is_trans ? 1.0f - pr : pr;
    float pdf = common * lobe_pdf / (1.0f + li);
    float g = common / (1.0f + li + lo);
    return float4(l.weight * (is_trans ? tr : refl) * g, pdf);
}

#if NB_RECIPROCAL
inline float2 residual_energy(device const float *tab, thread const Lobe &l, float mu) {
    if (l.kind > K_GLASS) return float2(0.f);
    if (l.kind == K_DIFFUSE || l.kind > K_GLASS || l.intrinsic <= 1.e-4f || (l.kind == K_GLASS && l.eta == 1.f)) return float2(0);
    if (l.kind == K_GLASS) {
        uint offset = 3 * TAB_RES * TAB_RES + TAB_RES + 3 * TAB_RES * TAB_RES * TAB_RES + 3072u; // sheen LTC precedes reflection data
        return lookup_glass(tab, l.intrinsic, mu, l.eta, offset);
    }
    float2 ee = tab_e(tab, l.intrinsic, mu);
    return max(1.f - ee, float2(0));
}

// See pathtracer.rs. The specular substrate shares min(Ti, To) through
// its coat. Diffuse exit normalization integrates the joint transmission.
inline float exit_layer(thread const Closure &c, uint kind, float3 wo) {
    if (kind == K_COAT) return 1.f;
    float exit = 1.f, coat_w = 0.f, coat_alpha = 0.f, spec_alpha = 0.f, spec_eta = 1.f;
    bool spec = false;
    float returned_mean = 0.f;
    for (uint i = 0; i < c.n; ++i) {
        uint slot = i;
        Lobe cover = c.lobes[slot];
        if (cover.sw <= 0.f) continue;
        if (cover.kind == K_COAT) {
            coat_w = cover.weight.x;
            coat_alpha = cover.intrinsic;
            exit -= coat_w * layer_reflection(c.tab, coat_alpha, abs(dot(wo, cover.n)), cover.eta);
            if (kind == K_SPEC) {
                float entry = 1.f - cover.sw;
                return entry > 0.f ? min(exit, entry) / entry : 0.f;
            }
        } else if (cover.kind == K_SPEC && kind == K_DIFFUSE) {
            spec = true;
            spec_alpha = cover.intrinsic;
            spec_eta = cover.eta;
            float mu = abs(dot(wo, cover.n));
            float escaped = layer_reflection(c.tab, spec_alpha, mu, spec_eta);
            if (coat_w > 0.f) {
                float2 blocked = coat_loss(c.tab, spec_alpha, mu, spec_eta, coat_alpha);
                if (exit > 0.f) escaped = max(0.f, escaped - coat_w * blocked.x / exit);
                returned_mean = coat_w * blocked.y;
            }
            exit *= 1.f - escaped;
        }
    }
    if (coat_w == 0.f && !spec) return 1.f;
    float coat_sum = 0.f, spec_sum = 0.f;
    for (uint i = 0; i < 16; ++i) {
        float mu = sqrt((float(i) + 0.5f) / 16.f);
        float r = coat_w > 0.f ? layer_reflection(c.tab, coat_alpha, mu, COAT_IOR) : 0.f;
        coat_sum += r;
        if (spec) spec_sum += (1.f - coat_w * r) * layer_reflection(c.tab, spec_alpha, mu, spec_eta);
    }
    float mean = 1.f - coat_w * (coat_sum / 16.f) - spec_sum / 16.f + returned_mean;
    return max(0.f, exit) / max(mean, 1e-6f);
}

// Shared with pathtracer/conductor.rs. Apply one factor on each leg.
inline float3 conductor_gain(device const float *tab, thread const Lobe &l, float mu) {
    uint slice = TAB_RES * TAB_RES * TAB_RES;
    device const float *values = tab + TAB_RES + 5u * TAB_RES * TAB_RES + (6u + TAB_RES) * slice + 3072u; // sheen LTC precedes reflection data
    uint r0, r1, y0, y1;
    float tr, ty;
    lerp_idx(sqrt(l.intrinsic), r0, r1, tr);
    lerp_idx(sqrt(max(mu, 0.f)), y0, y1, ty);
    float3 gain;
    for (int k=0; k<3; ++k) {
        uint z0, z1; float tz;
        lerp_idx(sqrt(l.tint[k]), z0, z1, tz);
        gain[k] = table_lerp3(values, r0, r1, y0, y1, z0, z1, tr, ty, tz);
    }
    return gain;
}

inline float4 compensated_lobe(thread const Closure &c, thread const Lobe &l, float3 wi, float3 wo, bool trans) {
    float4 r = eval_lobe(l, wi, wo, trans, c.directional);
    if (l.kind > K_GLASS) return r;
    if (l.kind == K_GLASS && !(c.caustics & (trans ? 2u : 1u))) return float4(0);
    if (c.directional) return r;
    float2 loss = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));
    float p = min(loss.x, 0.9f);
    r.w *= 1.f - p;
    float mu = trans ? -dot(l.n, wo) : dot(l.n, wo);
    if (l.kind == K_METAL) {
        if (!trans && mu > 0.f && l.intrinsic > 1.e-4f) {
            r.w += p * mu * INV_PI_F;
            r.xyz *= conductor_gain(c.tab,l,dot(l.n,wi)) * conductor_gain(c.tab,l,mu);
        }
    } else if (trans && l.kind == K_GLASS && l.eta != 1.f) {
        float ext = l.eta >= 1.f ? dot(l.n, wi) : -dot(l.n, wo);
        r.xyz *= glass_energy_multiplier(c.tab, l.intrinsic, max(ext, 0.f), max(l.eta, 1.f / l.eta), l.tint);
    } else if (!trans && mu > 0.f && loss.x > 0.f) {
        r.w += p * mu * INV_PI_F;
        float out = residual_energy(c.tab, l, mu).x;
        float factor = loss.x * out * mu * INV_PI_F / max(loss.y, 1.e-8f);
        float fresnel = fresnel_dielectric_fss(l.eta);
        float3 color = float3(fresnel);
        if (l.kind == K_GLASS) color = mix(l.tint, float3(1.f), fresnel);
        r.xyz += l.weight * multi_tint(color, loss.y) * factor;
    }
    r.xyz *= exit_layer(c, l.kind, wo);
    return r;
}
#endif

constant uint HARD_NORMAL_BOUNDARY = 1u << 29;

// A tangent normal may point towards light below the original smooth
// surface. Keep the face-forward, pre-map normal for Cycles' visibility
// test. Do this before merging the independent second Principled shader.
// The glossy test belongs only to evaluation, see eval_closure().
inline void bound_mapped_lobes(thread Closure &cl, float3 smooth_n, bool soften) {
    for (uint i=0; i<cl.n; ++i) {
        thread Lobe &l=cl.lobes[i];
        if (l.kind==K_DIFFUSE) {
            l.eta=soften ? 0.f : -1.f;
            l.tint=smooth_n;
        } else if (l.kind==K_SPEC) {
            l.tint=smooth_n;
        }
    }
}

inline float4 eval_closure(thread const Closure &c, float3 wi, float3 wo, uint sampled=0xffffffffu,
                           thread float *diffuse_share=nullptr) {
    bool geo_trans = dot(c.ng, wo) < 0.0f;
    float3 f = float3(0);
    float pdf = 0.0f;
    float diffuse_pdf = 0.f;
    for (uint i = 0; i < c.n; ++i) {
        // The reference normal stored for a displaced dielectric bounds
        // support of the entire evaluated lobe, including GGX multiple
        // scattering. Cycles tests this side for NEE and other-lobe eval
        // only. Keep the density of a sampled glossy event intact.
        if (c.lobes[i].kind==K_SPEC && i!=sampled &&
            dot(c.lobes[i].tint,wo)*dot(c.lobes[i].tint,c.lobes[i].n)<0.f) continue;
#if NB_RECIPROCAL
        if (c.lobes[i].sw <= 0.f) continue;
        float4 r = compensated_lobe(c, c.lobes[i], wi, wo, geo_trans);
#else
        float4 r = eval_lobe(c.lobes[i], wi, wo, geo_trans);
#endif
        f += r.xyz;
        pdf += c.lobes[i].sw * r.w;
        if (diffuse_share) {
            uint k=c.lobes[i].kind;
            if (k==K_DIFFUSE || k==K_SHEEN || k==K_CONE) diffuse_pdf += c.lobes[i].sw * r.w;
        }
    }
    // Conditional probability of L_DIFFUSE given the sampled direction.
    if (diffuse_share) *diffuse_share = pdf>0.f ? saturate(diffuse_pdf/pdf) : 0.f;
    return float4(f, c.sw_sum > 0.0f ? pdf / c.sw_sum : 0.0f);
}

// At a smooth glass exit, roulette can discard a dark path just before
// it reaches the emitter. Carry its original weight through this interface.
// Changing roulette before a nonlinear clamp would alter the mean, so
// keep the source policy on clamped paths, including prepared stills.
inline bool defer_glass_rr(constant Params &params, thread const Closure &cl, bool back, uint transmitted) {
    float limit = params.limits.w ? params.controls.y : params.transport.indirect;
    return FC_HAS_TRANSMISSION && back && transmitted > 0u && cl.n == 1u &&
           cl.lobes[0].kind == K_GLASS && cl.lobes[0].alpha == 0.f &&
           (NB_UNCLAMPED || limit == 0.f);
}

inline bool sample_closure(thread const Ctx &ctx, thread const Closure &c, float3 wi, float4 u, float3 p, float4 guide, thread float3 &wo, thread float3 &f, thread float &pdf, thread uint &label) {
    if (c.n == 0 || c.sw_sum <= 0.0f) return false;
    float target = u.x * c.sw_sum;
    float acc = 0.0f;
    uint li = c.n - 1;
    for (uint i = 0; i < c.n; i++) {
        acc += c.lobes[i].sw;
        if (target < acc) { li = i; break; }
    }
    Lobe l = c.lobes[li];
    if (l.kind == K_METAL && l.alpha == 0.f) {
        float cosine = saturate(dot(wi, l.n));
        wo = 2.f * cosine * l.n - wi;
        f = l.weight * mix(l.tint, float3(1.f), pow(1.f - cosine, 5.f));
        pdf = l.sw / c.sw_sum;
        label = L_MIRROR;
        return dot(c.ng, wo) > 0.f;
    }
    if (FC_HAS_TRANSMISSION && l.kind == K_GLASS && l.eta == 1.f) {
        if (!(c.caustics & 2u)) return false;
        wo = -wi;
        f = l.weight * l.tint;
        pdf = l.sw / c.sw_sum;
        label = L_STRAIGHT;
        return true;
    }
    // A zero-width lobe has discrete mass in both BSDF conventions.
    if (l.kind != K_DIFFUSE && l.kind <= K_GLASS && l.alpha == 0.f) {
        float ci = saturate(dot(wi,l.n));
        float2 fc = fresnel_dielectric(ci,l.eta);
        wo = 2.f * ci * l.n - wi;
        float3 value = float3(fc.x);
        pdf = l.sw / c.sw_sum;
        label = L_MIRROR;
        if (l.kind == K_GLASS) {
            float3 tr = (1.f - fc.x) * l.tint;
            float pr = fc.x / max(fc.x + avg3(tr), 1.e-12f);
            if (u.w < pr) {
                pdf *= pr;
            } else {
                wo = safe_normalize(l.n * (ci / l.eta - fc.y) - wi / l.eta);
                value = tr;
                pdf *= 1.f - pr;
                label = L_REFRACT;
            }
        }
        if ((dot(c.ng,wo) < 0.f) != (label == L_REFRACT) || pdf <= 0.f) return false;
        if (l.kind == K_GLASS && !(c.caustics & (label == L_REFRACT ? 2u : 1u))) return false;
        f = l.weight * value;
#if NB_RECIPROCAL
        if (!c.directional) f *= exit_layer(c,l.kind,wo);
#endif
        return true;
    }
    float correction = 1.f;
    float3 t, b;
    make_frame(l.n, t, b);
#if NB_RECIPROCAL
    float prob = c.directional ? 0.f : min(residual_energy(c.tab, l, max(dot(l.n, wi), 0.f)).x, 0.9f);
    if (u.y < prob) {
        wo = to_world(sample_cos_hemisphere(u.y / prob, u.z), t, b, l.n);
        label = L_GLOSSY;
    } else
#endif
    if (l.kind == K_FIBER) {
        wo=fiber_sample(l,wi,u,label);
    } else if (l.kind == K_TRANSLUCENT) {
        wo = -to_world(sample_cos_hemisphere(u.y,u.z),t,b,l.n);
        label = L_TRANSMIT;
    } else if (l.kind == K_SHEEN) {
        float3 axis = wi - l.n*dot(l.n,wi);
        if (dot(axis,axis) > 1.e-9f) { t = normalize(axis); b = cross(l.n,t); }
        float3 v = sample_cos_hemisphere(u.y,u.z);
        wo = safe_normalize(t*(v.x-l.eta*v.z) + b*v.y + l.n*(l.alpha*v.z));
        label = L_DIFFUSE;
    } else if(l.kind==K_CONE){
        float phi=TAU_F*u.w;
        float3 axis=l.n*l.eta+sqrt(max(0.f,1.f-l.eta*l.eta))*(t*cos(phi)+b*sin(phi));
        make_frame(axis,t,b);
        wo=to_world(sample_cos_hemisphere(u.y,u.z),t,b,axis);
        label=L_DIFFUSE;
    } else if (l.kind == K_DIFFUSE) {
        wo = to_world(sample_cos_hemisphere(u.y, u.z), t, b, l.n);
        // Change only the conditional proposal of the diffuse lobe. The
        // original mixture PDF is still used by MIS and the glossy filter.
        // u.w was unused for diffuse, independent of the lobe choice.
        // Mirror-folded area sample. See mirror_proposal in pathtracer.rs.
        // No shortcuts around intersection, shadows, or the mirror boundary.
        if ((NB_REF || NB_RECIPROCAL) && guide.w <= 0.f && all(guide == ctx.P->glass_guide) && dot(guide.xyz, guide.xyz) > 0.5f) {
            float3 m = guide.xyz;
            float3 origin = p + 2.f * (guide.w - dot(m, p)) * m;
            for (uint i = 0; i < ctx.P->n_lights; ++i) {
                LightG light = ctx.lights[i];
                // Match the forward lamp hit mask. NEE-only rectangles
                // cannot be reached by a diffuse -> mirror continuation.
                if (light.kind != 0u || (light.has_spot & 4u)) continue;
                float3 v = light.a.xyz - origin, normal = light.d.xyz;
                float3 a = light.b.xyz, b = light.c.xyz;
                float lu = light.a.w, lv = light.b.w, height = dot(v, normal);
                if (lu * lv <= 0.f || abs(height) < 1.e-6f) continue;
                bool lamp = u.w < 0.5f;
                if (lamp) {
                    float3 q = a * (lu * (u.y - 0.5f)) + b * (lv * (u.z - 0.5f));
                    wo = safe_normalize(reflect(v + q, m));
                }
                float cosine = dot(l.n, wo) * INV_PI_F;
                if (cosine <= 0.f) return false;
                float3 dir = reflect(wo, m);
                float d = dot(dir, normal);
                float dist = d != 0.f ? height / d : 0.f;
                float3 off = dir * dist - v;
                bool inside = abs(dot(off, a)) <= lu * 0.5f && abs(dot(off, b)) <= lv * 0.5f;
                float density = dist > 0.f && (lamp || inside) ? dist * dist / (lu * lv * abs(d)) : 0.f;
                correction = 2.f * cosine / (cosine + density);
                break;
            }
        }
        else if (!NB_REF && guide.w<0.f && dot(l.n,guide.xyz)>0.f) {
            // Tilt the projected disk using the tangential part of the
            // incident moment. With x along the tilt, p = cos/pi * (1+k*x).
            // Invert the linear density along each disk chord. This
            // preserves Sobol order, never aims below the shading horizon
            // and retains at least 35% of the cosine density everywhere.
            float3 tilt = guide.xyz - dot(l.n,guide.xyz)*l.n;
            float len = length(tilt);
            if (len>1.e-5f) {
                float k = min(1.5f*len,.65f);
                float3 axis = tilt/len;
                float x = dot(axis,wo), z = dot(l.n,wo);
                float half_chord_sq = x*x+z*z;
                float q = 2.f*x+k*half_chord_sq;
                float xp = q/(1.f+sqrt(max(0.f,1.f+k*q)));
                float zp = sqrt(max(0.f,half_chord_sq-xp*xp));
                wo += axis*(xp-x)+l.n*(zp-z);
                correction = 1.f/(1.f+k*xp);
            }
        } else if (!NB_REF && FC_HAS_TRANSMISSION && guide.w>0.f) {
            float3 delta=guide.xyz-p;
            float d2=max(dot(delta,delta),1.e-12f);
            float3 axis=delta*rsqrt(d2);
            float sin2=guide.w*guide.w/d2;
            if (sin2>0.0025f && sin2<0.99f && dot(l.n,axis)>0.f) {
                float edge=sqrt(1.f-sin2);
                float mix_p=0.25f;
                if (u.w<mix_p) {
                    float z=1.f-u.y*(1.f-edge);
                    float phi=2.f*PI_F*u.z;
                    float r=sqrt(max(0.f,1.f-z*z));
                    float3 ax,ay;
                    make_frame(axis,ax,ay);
                    wo=to_world(float3(r*cos(phi),r*sin(phi),z),ax,ay,axis);
                }
                float cosine=dot(l.n,wo);
                if (cosine<=0.f) return false;
                float cone=dot(axis,wo)>=edge ? 0.5f/(1.f-edge) : 0.f;
                correction=cosine/((1.f-mix_p)*cosine+mix_p*cone);
            }
        }
        label = L_DIFFUSE;
    } else {
#if NB_RECIPROCAL
        u.y = (u.y - prob) / (1.f - prob);
#endif
        float3 wil = to_local(wi, t, b, l.n);
        if (wil.z <= 0.0f) return false;
        float alpha = ggx_alpha(l.alpha);
        float3 hl = (l.kind == K_METAL && l.eta == -2.f && wil.z > alpha)
            ? beckmann_normal(alpha,u.y,u.z) : sample_vndf(wil,alpha,u.y,u.z);
        float3 h = to_world(hl, t, b, l.n);
        float chi = dot(wi, h);
        if (chi <= 0.0f) return false;
        if (FC_HAS_TRANSMISSION && l.kind == K_GLASS) {
            float2 fc = fresnel_dielectric(chi, l.eta);
            float refl = fc.x;
            float tr = avg3(l.tint * (1.0f - fc.x));
            float pr = refl / max(refl + tr, 1e-12f);
            if (u.w < pr) {
                wo = h * (2.0f * chi) - wi;
                label = L_GLOSSY;
            } else {
                float inv = 1.0f / l.eta;
                wo = safe_normalize(h * (chi * inv - fc.y) - wi * inv);
                label = L_TRANSMIT;
            }
        } else {
            wo = h * (2.0f * chi) - wi;
            label = L_GLOSSY;
        }
    }
    bool gtrans = dot(c.ng, wo) < 0.0f;
    if (l.kind != K_FIBER && (label == L_TRANSMIT) != gtrans) return false;
    float4 e = eval_closure(c, wi, wo, li);
    if (!(e.w > 0.0f) || is_zero(e.xyz)) return false;
    f = e.xyz*correction;
    pdf = e.w;
    return true;
}

// ------------------------------------------------------------------------------------------------
// World map (envmap.rs)
// ------------------------------------------------------------------------------------------------

inline float2 dir_to_uv(float3 d) {
    float u = 0.5f - atan2(d.y, d.x) / TAU_F;
    float v = 1.0f - atan2(length(d.xy), d.z) / PI_F;
    return float2(u - floor(u), v);
}
inline bool env_black(thread const Ctx &c) { return c.P->env_strength <= 0.0f || c.P->env_total <= 0.0f; }
inline float3 env_texel(thread const Ctx &c, int i, int j) {
    int w = int(c.P->env_w), h = int(c.P->env_h);
    int ii = ((i % w) + w) % w;
    int jj = (c.P->env_solid & 3u) == 2u ? ((j % h) + h) % h : clamp(j, 0, h - 1);
    return c.env_px[jj * w + ii].xyz;
}
inline float3 env_texture(thread const Ctx &c, float3 d) {
    float2 uv = dir_to_uv(d);
    uv.x -= c.P->env_solid_color.w;
    uv.x -= floor(uv.x);
    float x = uv.x * float(c.P->env_w) - 0.5f;
    float y = (1.0f - uv.y) * float(c.P->env_h) - 0.5f;
    float x0 = floor(x), y0 = floor(y);
    float fx = x - x0, fy = y - y0;
    int i0 = int(x0), j0 = int(y0);
    float3 a = env_texel(c, i0, j0), b = env_texel(c, i0 + 1, j0), cc = env_texel(c, i0, j0 + 1), e = env_texel(c, i0 + 1, j0 + 1);
    float3 top = a + (b - a) * fx;
    float3 bot = cc + (e - cc) * fx;
    return (top + (bot - top) * fy) * c.P->env_strength;
}
inline float3 env_eval(thread const Ctx &c,float3 d) {
    if ((c.P->env_solid & 1u) != 0u) return c.P->env_solid_color.xyz * c.P->env_strength;
    return env_texture(c,d);
}
inline uint find_cdf(device const float *cdf, uint n, float u) {
    // largest i with cdf[i] <= u within [0, n-1]; cdf has n+1 entries
    uint lo = 0, hi = n;
    while (lo + 1 < hi) {
        uint mid = (lo + hi) / 2;
        if (cdf[mid] <= u) lo = mid; else hi = mid;
    }
    return min(lo, n > 0 ? n - 1 : 0u);
}
inline float env_pdf_texel(thread const Ctx &c, uint i, uint j) {
    uint w = c.P->env_w;
    float3 px = c.env_px[j * w + i].xyz;
    float lum = max(0.2126f * px.x + 0.7152f * px.y + 0.0722f * px.z, 0.0f) + 1e-6f;
    return lum / c.P->env_total; // exact solid-angle integral from EnvMap::sampling_integral
}
inline float env_pdf(thread const Ctx &c, float3 d) {
    if (env_black(c)) return 0.0f;
    if ((c.P->env_solid & 1u) != 0u) return 1.0f / (4.0f * PI_F);
    float2 uv = dir_to_uv(d);
    uv.x -= c.P->env_solid_color.w;
    uv.x -= floor(uv.x);
    uint i = min(uint(uv.x * float(c.P->env_w)), c.P->env_w - 1);
    uint j = min(uint((1.0f - uv.y) * float(c.P->env_h)), c.P->env_h - 1);
    return env_pdf_texel(c, i, j);
}
inline bool env_sample(thread const Ctx &c, float u1, float u2, thread float3 &d, thread float3 &le, thread float &pdf) {
    if (env_black(c)) return false;
    if ((c.P->env_solid & 1u) != 0u) {
        float z = 1.0f - 2.0f * u1;
        float r = sqrt(max(1.0f - z * z, 0.0f));
        float phi = TAU_F * u2;
        d = float3(r * cos(phi), r * sin(phi), z);
        le = env_eval(c, d);
        pdf = 1.0f / (4.0f * PI_F);
        return true;
    }
    uint w = c.P->env_w, h = c.P->env_h;
    uint n = w * h;
    float scaled = u1 * float(n);
    uint idx = min(uint(scaled), n - 1u);
    float rem = clamp(scaled - float(idx), 0.0f, 1.0f);
    AliasEntry e = c.env_alias[idx];
    uint k;
    float fx;
    if (rem < e.prob) {
        k = idx;
        fx = e.prob > 0.0f ? clamp(rem / e.prob, 0.0f, 1.0f) : 0.5f;
    } else {
        k = e.alias;
        float denom = 1.0f - e.prob;
        fx = denom > 0.0f ? clamp((rem - e.prob) / denom, 0.0f, 1.0f) : 0.5f;
    }
    // Invert the Mapping rotation for source-to-world sampling.
    fx += c.P->env_solid_color.w * float(w);
    uint j = k / w;
    uint i = k - j * w;
    // Linearly sample z using sin²(theta/2) from the nearer pole, as in EnvMap::sample.
    bool south = j >= h - j;
    uint row = south ? h - 1u - j : j;
    float fy = south ? 1.0f - u2 : u2;
    float delta = 0.5f * PI_F / float(h);
    float a = sin(float(row) * delta), b = sin(float(row + 1u) * delta);
    float q = clamp(a * a + fy * (b * b - a * a), 0.0f, 1.0f);
    float r = 2.0f * sqrt(q * (1.0f - q));
    float z = (1.0f - 2.0f * q) * (south ? -1.0f : 1.0f);
    float phi = (0.5f - (float(i) + fx) / float(w)) * TAU_F;
    d = float3(r * cos(phi), r * sin(phi), z);
    pdf = env_pdf(c, d);
    le = env_eval(c, d);
    return true;
}

// ------------------------------------------------------------------------------------------------
// Lights
// ------------------------------------------------------------------------------------------------

inline float rect_sample(float3 p, float3 cc, float3 axu, float lu, float3 axv, float lv, bool has_rand, float r1, float r2, thread float3 &out, bool solid_only=false) {
    float3 corner = cc - axu * (lu * 0.5f) - axv * (lv * 0.5f);
    float3 x = axu, y = axv;
    float3 z = cross(x, y);
    float3 dir = corner - p;
    float z0 = dot(dir, z);
    if (z0 > 0.0f) { z = -z; z0 = -z0; }
    float x0 = dot(dir, x), y0 = dot(dir, y);
    float x1 = x0 + lu, y1 = y0 + lv;
    float diff[4] = {x0 - x1, y1 - y0, x1 - x0, y0 - y1};
    float base[4] = {y0, x1, y1, x0};
    float nz[4];
    for (int k = 0; k < 4; k++) {
        float v = base[k] * diff[k];
        nz[k] = v / max(sqrt(z0 * z0 * diff[k] * diff[k] + v * v), 1e-30f);
    }
    float g0 = acos(clamp(-nz[0] * nz[1], -1.0f, 1.0f));
    float g1 = acos(clamp(-nz[1] * nz[2], -1.0f, 1.0f));
    float g2 = acos(clamp(-nz[2] * nz[3], -1.0f, 1.0f));
    float g3 = acos(clamp(-nz[3] * nz[0], -1.0f, 1.0f));
    float b0 = nz[0], b1 = nz[2];
    float b0sq = b0 * b0;
    float k = TAU_F - g2 - g3;
    float s = g0 + g1 - k;
    // The spherical excess loses precision for tiny emitters. For a BSDF
    // hit the caller passes the intersection in out, so both paths use
    // the same area-to-solid-angle Jacobian at that point.
    if (!(s > 1e-3f)) {
        // A portal query has no incoming hit point in out. Return the
        // same fallback signal in both directions. window_sample draws
        // by area and window_pdf uses the actual intersection distance.
        if (solid_only) return 0.f;
        if (has_rand) out = cc + x * (lu * (r1 - 0.5f)) + y * (lv * (r2 - 0.5f));
        float3 to = out - p;
        float d2 = dot(to, to);
        float denom = lu * lv * fabs(dot(cc - p, z));
        return denom > 0.0f ? d2 * sqrt(d2) / denom : 0.0f;
    }
    if (has_rand) {
        float au = r1 * s + k;
        float fu = (cos(au) * b0 - b1) / sin(au);
        float cu = 1.0f / sqrt(fu * fu + b0sq) * (fu > 0.0f ? 1.0f : -1.0f);
        cu = clamp(cu, -1.0f, 1.0f);
        float xu = -(cu * z0) / max(sqrt(1.0f - cu * cu), 1e-7f);
        xu = clamp(xu, x0, x1);
        float z0sq = z0 * z0;
        float dd = sqrt(xu * xu + z0sq);
        float h0 = y0 / sqrt(dd * dd + y0 * y0);
        float h1 = y1 / sqrt(dd * dd + y1 * y1);
        float hv = h0 + r2 * (h1 - h0);
        float hv2 = hv * hv;
        float yv = hv2 < 1.0f - 1e-6f ? (hv * dd) / sqrt(1.0f - hv2) : y1;
        out = p + x * xu + y * yv + z * z0;
    }
    return 1.0f / s;
}
inline bool rect_intersect(float3 o, float3 d, float3 cc, float3 u, float3 v, float lu, float lv, float3 n, thread float &t) {
    float dn = dot(d, n);
    if (dn >= 0.0f) return false;
    t = dot(cc - o, n) / dn;
    if (!(t > 0.0f)) return false;
    float3 q = o + d * t - cc;
    return fabs(dot(q, u)) <= lu * 0.5f && fabs(dot(q, v)) <= lv * 0.5f;
}

// Area profiles store equal-area widths so flux, falloff, and the light
// selection table keep their meaning. The actual ellipse has semiaxes
// (width, height) / sqrt(pi). Use its projected density on both MIS paths.
constant uint AREA_ELLIPSE = 1u << 31;
inline bool area_ellipse(LightG l) {
    return (l.has_spot & AREA_ELLIPSE) != 0u;
}
inline float ellipse_density(LightG l, float3 origin, float3 q) {
    float projected=dot(origin-l.a.xyz,l.d.xyz);
    float dist=length(q-origin);
    float denom=l.a.w*l.b.w*projected;
    return denom>0.f ? dist*dist*dist/denom : 0.f;
}
inline bool area_intersect(LightG l, float3 o, float3 d, thread float &t) {
    if (!area_ellipse(l))
        return rect_intersect(o,d,l.a.xyz,l.b.xyz,l.c.xyz,l.a.w,l.b.w,l.d.xyz,t);
    float dn=dot(d,l.d.xyz);
    if (dn>=0.f || l.a.w<=0.f || l.b.w<=0.f) return false;
    t=dot(l.a.xyz-o,l.d.xyz)/dn;
    if (!(t>0.f)) return false;
    float3 q=o+d*t-l.a.xyz;
    float2 xy=float2(dot(q,l.b.xyz)/l.a.w,dot(q,l.c.xyz)/l.b.w);
    return dot(xy,xy)<=INV_PI_F;
}
inline float area_density(LightG l, float3 p, float3 q) {
    if (area_ellipse(l)) return ellipse_density(l,p,q);
    return rect_sample(p,l.a.xyz,l.b.xyz,l.a.w,l.c.xyz,l.b.w,false,0.f,0.f,q);
}

// Same MIS domain as the CPU. pdf excludes discrete light selection.
struct AnalyticHit { float dist; float3 le; float pdf; };

inline AnalyticHit sun_hit(float3 cone_weight, float cos_half) {
    // Recover radiance from the weight used for cone sampling.
    float pdf = 1.0f / (TAU_F * (1.0f - cos_half));
    return AnalyticHit{INFINITY, cone_weight * pdf, pdf};
}

inline float disk_pdf(float r, float d2, float cs) {
    return d2 / (PI_F * r * r * max(cs, 1e-6f));
}

inline float quadratic_factor(LightG l, float dist2);
// Only bit 0 describes a spot. A finite depth is encoded above bit
// 2 and is tested separately by lamp_visible_at on both techniques.
// An unshadowed NEE sample must not compete with an occluded hit.
inline bool disk_has_mis(LightG l) {
    return l.a.w > 0.f && (l.has_spot & 7u) == 0u;
}
inline bool round_light_hit(LightG l, float3 o, float3 d, float3 source, float limit, thread AnalyticHit &hit) {
    if (l.kind == 1u && disk_has_mis(l)) {
        // Through alpha the emitter still faces the original scattering point.
        float3 axis = safe_normalize(l.a.xyz - source);
        float cs = dot(d, axis);
        if (cs <= 0.0f) return false;
        float3 to = l.a.xyz - o;
        float dist = dot(to, axis) / cs;
        float3 delta = d * dist - to;
        if (dist <= 0.0f || dist >= limit || dot(delta, delta) > l.a.w * l.a.w) return false;
        float3 full = (o + dist * d) - source;
        hit = AnalyticHit{dist, l.le.xyz * quadratic_factor(l, dot(full, full)), disk_pdf(l.a.w, dot(full, full), cs)};
        return true;
    }
    if (l.kind == 2u && !isfinite(limit) && l.a.w < 1.0f && dot(d, l.a.xyz) >= l.a.w) {
        hit = sun_hit(l.le.xyz, l.a.w);
        return true;
    }
    return false;
}

// A finite back-facing sky emitter is transparent from outside. Ordinary
// world portals have zero flags and never clip the environment.
inline bool finite_sky(thread const Ctx &c) {
    return c.P->limits.w>1u && (c.lights[c.P->n_lights].has_spot&1u);
}
inline float sky_distance(thread const Ctx &c,float3 origin,float3 dir,uint mask) {
    float dist=INFINITY;
    for(uint k=1u;k<c.P->limits.w;++k){
        LightG l=c.lights[c.P->n_lights+k-1u];
        float t;
        if ((l.has_spot&mask) && rect_intersect(origin,dir,l.a.xyz,l.b.xyz,l.c.xyz,l.a.w,l.b.w,-l.d.xyz,t))
            dist=min(dist,t);
    }
    return dist;
}

// A mixture of complete-sphere environment sampling and portal sampling
// through all portals. Recompute the same density at the previous vertex
// for rays that escape, including overlap between openings.
inline float portal_weight(LightG l,float3 p,bool equal) {
    float3 delta=l.a.xyz-p;
    // Blender area lights point down local -Z. l.d is the cross of
    // the two local portal axes, hence the opposite sign.
    if(equal) return dot(delta,l.d.xyz)>1.e-4f ? 1.f : 0.f;
    float den=dot(delta,delta);
    float area=l.a.w*l.b.w;
    if ((l.has_spot&1u) && dot(delta,l.d.xyz)<=0.f) return 0.f;
    float z=abs(dot(delta,l.d.xyz));
    return z<1.e-5f ? 0.f : area*z*rsqrt(max(den,1.e-10f))/max(den,area*.2f);
}
// For sky panoramas use a spherical rectangle. Keep area sampling for
// near-degenerate solid angles, including in the reverse MIS density.
inline float window_solid(LightG l,float3 p,bool draw,float2 u,thread float3 &q) {
    float pdf=rect_sample(p,l.a.xyz,l.b.xyz,l.a.w,l.c.xyz,l.b.w,draw,u.x,u.y,q,true);
    return pdf>0.f && pdf<1000.f ? pdf : 0.f;
}
inline float window_pdf(thread const Ctx &c,float3 p,float3 d,bool source_weights=false) {
    float uniform=env_pdf(c,d);
    if (c.P->limits.w<=1u) return uniform;
    bool equal=source_weights || c.P->fast_gi.z==9.f;
    float total=0.f, xp=0.f;
    for(uint k=1u;k<c.P->limits.w;k++){
        LightG l=c.lights[c.P->n_lights+k-1u];
        float w=portal_weight(l,p,equal);
        total+=w;
        float cosd=dot(d,l.d.xyz);
        float t;
        if(w>0.f && rect_intersect(p,d,l.a.xyz,l.b.xyz,l.c.xyz,l.a.w,l.b.w,cosd>0.f?-l.d.xyz:l.d.xyz,t))
        {
            float3 dummy;
            float pdf=c.P->fast_gi.z>=3.f ? window_solid(l,p,false,float2(0.f),dummy) : 0.f;
            xp+=w*(pdf>0.f ? pdf : t*t/(l.a.w*l.b.w*abs(cosd)));
        }
    }
    if(total<=0.f) return uniform;
    return equal ? .5f*(uniform+xp/total) : .15f*uniform+.85f*xp/total;
}
inline bool window_sample(thread const Ctx &c,float3 p,float4 u,thread float3 &d,thread float3 &le,thread float &pdf){
    if(c.P->limits.w<=1u) return env_sample(c,u.y,u.z,d,le,pdf);
    float sum=0.f;
    bool equal=c.P->fast_gi.z==9.f;
    float mass=equal ? .5f : .85f;
    if(u.w<mass){
        for(uint k=1u;k<c.P->limits.w;k++) sum+=portal_weight(c.lights[c.P->n_lights+k-1u],p,equal);
    }
    if(sum>0.f){
        float f=min(u.w/mass,.9999999f)*sum;
        uint chosen=0u;
        for(uint k=1u;k<c.P->limits.w;k++){
            uint i=c.P->n_lights+k-1u;
            float w=portal_weight(c.lights[i],p,equal);
            if(w>0.f) chosen=i;
            f-=w;
            if(f<0.f) break;
        }
        LightG l=c.lights[chosen];
        float3 q;
        if(c.P->fast_gi.z>=3.f && window_solid(l,p,true,u.yz,q)>0.f)
            d=safe_normalize(q-p);
        else
            d=safe_normalize(l.a.xyz-p+(u.y-.5f)*l.b.xyz*l.a.w+(u.z-.5f)*l.c.xyz*l.b.w);
        le=env_eval(c,d);
    } else if(!env_sample(c,u.y,u.z,d,le,pdf)) return false;
    pdf=window_pdf(c,p,d);
    return pdf>0.f && isfinite(pdf);
}

// Optional Emission -> Mix with an empty socket, factor = clamp(ray length / reach).
// Apply to both MIS strategies, in both the fused and wavefront kernels.
inline float lamp_factor(float reach,float distance) {
    if(reach==0.f) return 1.f;
    float u=saturate(1.f-distance/abs(reach));
    return reach>0.f ? u : u*u*u*(10.f+u*(6.f*u-15.f));
}
inline float quadratic_factor(LightG l, float dist2) {
    return l.falloff_smooth > 0.f ? dist2 / (l.falloff_smooth + dist2) : 1.f;
}
inline float3 rect_radiance(LightG l, float distance) {
    return l.le.xyz*lamp_factor(l.c.w,distance)*quadratic_factor(l,distance*distance);
}
// Off-axis film shift changes the ray slope, not the thin-lens focal plane.
// Blender's near clip applies only to primary rays, after sampling the lens.
inline float3 clip_primary(constant Params &P, float3 o, float3 d) {
    return P.eye.w>0.f ? o + d*(P.eye.w/max(dot(P.fwd.xyz,d),1.e-6f)) : o;
}
struct LightSample { float reference_ratio; float3 dir; float dist; float3 le; float pdf; bool mis; bool unshadowed; uint group; uint emitter; };

constant uint MAX_LOCAL_LIGHTS = 16u;
constant float LIGHT_MIX_FLOOR = 0.02f;

inline float lum3(float3 v) { return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z; }

// Local irradiance estimate [W/m^2] of light entry `idx` at world point `p`.
// Matches CPU `light_local_weight` identically so CPU/Metal parity and MIS stay exact.
inline float light_local_weight(thread const Ctx &c, float3 p, uint idx) {
    if (int(idx) == c.P->env_entry) {
        return c.P->light_irrad.x;
    }
    if (int(idx) == c.P->mesh_entry) {
        float mr = c.P->mesh_sphere.w;
        float d = max(length(c.P->mesh_sphere.xyz - p) - mr, max(mr, 0.25f));
        return c.P->light_irrad.y / (4.0f * PI_F * d * d);
    }
    LightG l = c.lights[idx];
    if (l.kind == 0u) {
        float3 to = l.a.xyz - p;
        float dot_front = -dot(to, l.d.xyz);
        if (dot_front <= 0.0f) return 0.0f;
        float dist2 = dot(to, to);
        float d2 = max(dist2, l.d.w);
        float cos_e = max(dot_front * rsqrt(dist2 + 1e-12f), 0.05f);
        // Preserve proposal support for nonzero parts of large emitters.
        float fade = max(.02f,lamp_factor(l.c.w,sqrt(dist2)));
        return l.le.w * cos_e / d2 * fade;
    }
    if (l.kind == 1u) {
        float3 to = l.a.xyz - p;
        float dist2 = dot(to, to);
        float d2 = max(dist2, l.d.w);
        float att = 1.0f;
        if ((l.has_spot&1u) != 0u) {
            float inv_d = rsqrt(max(dist2, 1e-12f));
            float cs = -dot(to, l.b.xyz) * inv_d;
            float r = l.a.w;
            if (r > 0.0f) {
                float sin_e = min(r * inv_d, 1.0f);
                float cos_e = sqrt(max(1.0f - sin_e * sin_e, 0.0f));
                float sin_i = sqrt(max(1.0f - cs * cs, 0.0f));
                cs = min(cs * cos_e + sin_i * sin_e, 1.0f);
            }
            float cos_half = l.b.w, smooth = l.c.x;
            if (smooth > 0.0f) {
                float t = clamp((cs - cos_half) / smooth, 0.0f, 1.0f);
                att = t * t * (3.0f - 2.0f * t);
            } else {
                att = cs > cos_half ? 1.0f : 0.0f;
            }
            if (att <= 0.0f) return 0.0f;
        }
        return l.le.w * att / d2;
    }
    return l.le.w;
}

// A separate stratum for the environment (or emissive mesh group).
// Return its mass and index for both directions of MIS.
inline float group_mass(thread const Ctx &c, thread int &index) {
    float mode = c.P->fast_gi.z;
    index = mode == 5.f ? c.P->mesh_entry : c.P->env_entry;
    return (index >= 0 && c.P->n_sel > 1u) ? (mode == 5.f ? .5f : .33333333f) : 0.f;
}
// Estimate the visible hemisphere of an extended emitter. Keep a positive
// residual for grazing reflection, transmission and partially visible areas.
inline float projected_weight(thread const Ctx &c,float3 p,uint i,float3 normal) {
    float g=light_local_weight(c,p,i);
    if (!(FC_PATH_FEATURES & 1u) || !c.P->limits.w || c.P->fast_gi.z!=-1.f || is_zero(normal)) return g;
    if (i>=c.P->n_lights || c.lights[i].kind==2u) return .35f*g;
    float3 to=c.lights[i].a.xyz-p;
    float inv=rsqrt(max(dot(to,to),1.e-12f));
    float mu=dot(normal,to)*inv;
    float radius=min(1.f,sqrt(max(c.lights[i].d.w,0.f))*inv);
    return g*(.09f+.5f*(mu+sqrt(mu*mu+radius*radius)));
}

// A power-CDF block followed by point-dependent panel sampling. Two
// streaming passes avoid one private array per lane. Keep the CDF for the
// grid/RIS kernels: their separate radiance correction uses that measure.
constant uint PANEL_BLOCK = 128u;

inline float panel_weight(thread const Ctx &c, float3 p, uint i) {
    if (i < c.P->n_lights && c.lights[i].kind == 0u) {
        LightG l = c.lights[i];
        float3 to = p - l.a.xyz;
        float front = dot(to, l.d.xyz);
        if (front <= 0.f) return 0.f;
        float d2 = dot(to, to);
        float area = l.a.w * l.b.w;
        float flux = sqrt(dot(l.le.xyz, l.le.xyz) / 3.f) * area;
        float projected = max(front * rsqrt(max(d2, 1e-20f)), 0.05f);
        return flux * projected / max(d2, 0.25f * area);
    }
    return light_local_weight(c, p, i);
}

// Negative u requests evaluation of a specific emitter at the MIS origin.
__attribute__((noinline)) float panel_distribution(thread const Ctx &c, float3 p, float u,
                                                    thread uint &idx) {
    uint first = idx / PANEL_BLOCK * PANEL_BLOCK;
    uint end = min(first + PANEL_BLOCK, c.P->n_sel);
    float total = 0.f;
    bool panels = false;
    for (uint i = first; i < end; ++i) {
        panels |= i < c.P->n_lights && c.lights[i].kind == 0u;
        total += panel_weight(c, p, i);
    }
    if (!panels || !isfinite(total) || total <= 0.f) return c.sel_pdf[idx];
    float base = c.sel_cdf[first], limit = c.sel_cdf[end];
    float scale = (1.f - LIGHT_MIX_FLOOR) / total;
    float floor_p = LIGHT_MIX_FLOOR / float(end - first);
    float sum = 0.f, lo = base;
    for (uint i = first; i < end; ++i) {
        sum += panel_weight(c, p, i);
        float t = sum * scale + float(i - first + 1u) * floor_p;
        float hi = i + 1u == end ? limit : min(base + (limit - base) * t, limit);
        if (u < 0.f ? i == idx : u < hi) {
            idx = i;
            return hi - lo;
        }
        lo = hi;
    }
    return 0.f;
}

inline float light_sel_pdf(thread const Ctx &c, float3 p, uint target, float3 normal=float3(0)) {
    uint n = c.P->n_sel;
    if (n == 0u) return 0.0f;
    // Flat light distribution uses the same CDF and masses on both MIS paths.
    if (!FC_GRID && c.P->transport.flat_lights && c.P->fast_gi.z==0.f && !c.P->limits.w) {
        return c.sel_pdf[target];
    }
    if ((c.P->fast_gi.z >= 4.f && c.P->fast_gi.z < 6.f) || c.P->fast_gi.z>=10.f) {
        int index;
        float mass = group_mass(c,index);
        if (mass > 0.f) return int(target) == index ? mass : (1.f-mass)/float(n-1u);
    }
    if (c.P->fast_gi.z==8.f) {
        if (int(target)==c.P->env_entry) return c.P->light_irrad.x;
        if (int(target)==c.P->mesh_entry) return .5f-c.P->light_irrad.x;
        return .5f/float(c.P->n_lights);
    }
    if (c.P->fast_gi.z==9.f && c.P->mesh_entry>=0 && n>1u)
        return int(target)==c.P->mesh_entry ? .5f : .5f/float(n-1u);
    if (c.P->fast_gi.z>=2.f) return 1.f/float(n);
    if (n > MAX_LOCAL_LIGHTS || c.P->fast_gi.z>0.f) {
        if (FC_GRID && c.P->light_irrad.w != 0.f || c.P->fast_gi.z > 0.f) return c.sel_pdf[target];
        return panel_distribution(c, p, -1.f, target);
    }
    if (n == 1u) return light_local_weight(c, p, 0u) > 0.0f ? 1.0f : 0.0f;
    float sum_w = 0.0f, tw = 0.0f;
    uint n_pos = 0u;
    for (uint i = 0u; i < n; ++i) {
        float w = projected_weight(c, p, i, normal);
        if (w > 0.0f) {
            sum_w += w;
            n_pos += 1u;
            if (i == target) tw = w;
        }
    }
    if (sum_w <= 0.0f || n_pos == 0u || tw <= 0.0f) return 0.0f;
    return (1.0f - LIGHT_MIX_FLOOR) * (tw / sum_w) + LIGHT_MIX_FLOOR / float(n_pos);
}

inline bool select_light(thread const Ctx &c, float3 p, float u, thread uint &out_idx, thread float &out_psel, float3 normal) {
    uint n = c.P->n_sel;
    if (n == 0u) return false;
    // Flat light distribution uses the same CDF and masses on both MIS paths.
    if (!FC_GRID && c.P->transport.flat_lights && c.P->fast_gi.z==0.f && !c.P->limits.w) {
        out_idx = find_cdf(c.sel_cdf, n, u);
        out_psel = c.sel_pdf[out_idx];
        return out_psel > 0.f;
    }
    if ((c.P->fast_gi.z >= 4.f && c.P->fast_gi.z < 6.f) || c.P->fast_gi.z>=10.f) {
        int index;
        float mass = group_mass(c,index);
        if (mass > 0.f) {
            if (u < mass) { out_idx = uint(index); out_psel = mass; }
            else {
                uint j = min(uint((u-mass)/(1.f-mass)*float(n-1u)),n-2u);
                out_idx = j + uint(int(j) >= index);
                out_psel = (1.f-mass)/float(n-1u);
            }
            return true;
        }
    }
    if (c.P->fast_gi.z==8.f) {
        uint lamps=c.P->n_lights;
        if(u<.5f) out_idx=min(uint(2.f*u*float(lamps)),lamps-1u);
        else out_idx=uint(u-.5f<c.P->light_irrad.x ? c.P->env_entry : c.P->mesh_entry);
        out_psel=light_sel_pdf(c,p,out_idx);
        return out_psel>0.f;
    }
    if (c.P->fast_gi.z==9.f && c.P->mesh_entry>=0 && n>1u) {
        // Half the probability goes to the mesh group. All other entries
        // (including the background) share the rest. Slot order is arbitrary.
        uint mesh=uint(c.P->mesh_entry);
        uint i=min(uint(2.f*u*float(n-1u)),n-2u);
        out_idx=u<.5f ? i+uint(i>=mesh) : mesh;
        out_psel=light_sel_pdf(c,p,out_idx);
        return true;
    }
    if (c.P->fast_gi.z>=2.f) {
        out_idx=min(uint(u*float(n)),n-1u); out_psel=1.f/float(n);
        return true;
    }
    if (n > MAX_LOCAL_LIGHTS || c.P->fast_gi.z>0.f) {
        uint idx = find_cdf(c.sel_cdf, n, u);
        float psel = (FC_GRID && c.P->light_irrad.w != 0.f || c.P->fast_gi.z > 0.f) ? c.sel_pdf[idx] : panel_distribution(c, p, u, idx);
        if (psel <= 0.0f) return false;
        out_idx = idx; out_psel = psel;
        return true;
    }
    if (n == 1u) {
        if (light_local_weight(c, p, 0u) <= 0.0f) return false;
        out_idx = 0u; out_psel = 1.0f;
        return true;
    }
    float ws[MAX_LOCAL_LIGHTS];
    float sum_w = 0.0f;
    uint n_pos = 0u, last_pos = 0u;
    for (uint i = 0u; i < n; ++i) {
        float w = projected_weight(c, p, i, normal);
        ws[i] = w;
        if (w > 0.0f) {
            sum_w += w;
            n_pos += 1u;
            last_pos = i;
        }
    }
    if (sum_w <= 0.0f || n_pos == 0u) return false;
    float inv_sum = (1.0f - LIGHT_MIX_FLOOR) / sum_w;
    float floor_p = LIGHT_MIX_FLOOR / float(n_pos);
    float acc = 0.0f;
    for (uint i = 0u; i < n; ++i) {
        if (ws[i] > 0.0f) {
            float prob = ws[i] * inv_sum + floor_p;
            acc += prob;
            if (u < acc || i == last_pos) {
                out_idx = i; out_psel = prob;
                return true;
            }
        }
    }
    return false;
}

// World-space light distribution shared by all paths in a cell. The original
// selection PDF still defines a partition of unity with BSDF hits. We correct
// the light sample's radiance separately, so a ray offset cannot change the
// MIS weight at a cell boundary. See light_grid.rs for the CDF layout.
inline uint emitter_end(constant Params &p) {
    return p.light_irrad.z > 0.f ? uint(p.light_irrad.z)-1u : p.n_lights;
}

// Positive even if the emitter's centre is behind the horizon. The proxy
// only affects variance. The actual BSDF and visibility are evaluated once.
inline float reservoir_target(thread const Ctx &c,float3 p,float3 normal,uint i) {
    float g=light_local_weight(c,p,i);
    if (i<c.P->n_lights && c.lights[i].kind!=2u) {
        float3 to=c.lights[i].a.xyz-p;
        g*=0.05f+fabs(dot(normal,to))*rsqrt(max(dot(to,to),1.e-12f));
    }
    return max(g,1.e-12f);
}

// Primary-only RIS proxy. Integrate an approximate GGX lobe over the
// angular extent of the emitter, retaining a broad base for non-specular
// energy. Visibility and the actual BSDF are evaluated only at the winner.
struct GuideLobe { float3 wi; float rough; float metal; };
inline float guided_target(thread const Ctx &c, float3 p, float3 n, uint i, GuideLobe b) {
    float g=light_local_weight(c,p,i);
    if (i>=c.P->n_lights || c.lights[i].kind==2u) return max(g,1.e-12f);
    LightG l=c.lights[i];
    float3 to=l.a.xyz-p;
    float d2=max(dot(to,to),1.e-12f);
    float3 wo=to*rsqrt(d2);
    float NoV=max(dot(n,b.wi),0.08f);
    float NoL=max(dot(n,wo),0.f);
    float3 h=b.wi+wo;
    float NoH=max(0.f,dot(n,h))*rsqrt(max(dot(h,h),1.e-10f));
    float alpha=b.rough*b.rough;
    float a2=clamp(alpha*alpha+0.25f*l.d.w/d2,0.0016f,1.f);
    float den=max(1.f+(a2-1.f)*NoH*NoH,a2);
    float f=mix(0.04f,0.8f,b.metal);
    float spec=f*a2/(den*den*4.f*NoV)*min(1.f,NoL*8.f);
    return max(g*(0.08f+NoL*(1.f-b.metal)+min(spec,64.f)),1.e-12f);
}

inline uint grid_light(thread const Ctx &c,float3 p,float3 normal,float u,uint seed,uint mode,bool primary,GuideLobe guide,
                       thread float &correction) {
    bool guided=(mode&512u)!=0u;
    uint count=guided && !primary ? 1u : mode&255u;
    device const float *data=c.sel_cdf;
    uint dim=uint(data[3]);
    float3 lo=float3(data[0], data[1], data[2]), scale=float3(data[4], data[5], data[6]);
    uint3 xyz=uint3(clamp((p-lo)*scale,0.f,float(dim-1u)));
    uint cell=xyz.x+dim*(xyz.y+dim*xyz.z);
    uint n=c.P->n_sel;
    device const float *row=data+8+cell*(n+1u);
    uint picked=find_cdf(row,n,u);
    float q=row[picked+1u]-row[picked];
    if (count==1u) {
        correction=c.sel_pdf[picked]/q;
        return picked;
    }
    // Streaming RIS over interleaved strata. Only one visibility query. Each
    // candidate has the same marginal distribution. Given all candidates, the
    // conditional expectation is their mean f/q even with correlated strata.
    float total=0.f, selected=0.f;
    for (uint k=0u;k<count;++k) {
        float uk=to_unit((uint(u*16777216.f) ^ (k*(16777216u/count))) << 8);
        uint i=k==0u ? picked : find_cdf(row,n,uk);
        float prob=row[i+1u]-row[i];
        float g=guided ? guided_target(c,p,normal,i,guide) : reservoir_target(c,p,normal,i);
        float w=g/prob;
        total+=w;
        if (k==0u || to_unit(hash_u32(seed+k)) * total < w) {
            picked=i;
            selected=g;
        }
    }
    float W=total/(float(count)*selected);
    // One spatial ReSTIR DI merge at the primary surface. Reuse the light ID
    // and normalized weight, never the neighbour's visibility or BSDF. No
    // shuffles from inactive lanes, no framebuffer history and no extra pass.
    // Both reservoirs have equal M and full support on the same discrete IDs.
    if ((mode&256u)!=0u && primary && simd_sum(1u)==c.simd_width && (c.simd_width&1u)==0u) {
        uint other=simd_shuffle_xor(picked,1u);
        float other_W=simd_shuffle_xor(W,1u);
        float proxy=reservoir_target(c,p,normal,other);
        float incoming=proxy*other_W;
        float sum=total/float(count)+incoming;
        if (to_unit(hash_u32(seed^0x62d4c8f3u))*sum<incoming) {
            picked=other;
            selected=proxy;
        }
        W=0.5f*sum/selected;
    }
    correction=c.sel_pdf[picked]*W;
    return picked;
}

// Preserve the light-selection distribution. Reject a disallowed draw
// without redistributing its probability to the remaining emitters.
inline bool lamp_visible_at(thread const Ctx &c,uint idx,uint bounce) {
    if (idx>=c.P->n_lights) return true;
    uint stop=(c.lights[idx].has_spot & ~AREA_ELLIPSE)>>3u;
    return !stop || bounce<stop;
}

// Prepared stills retain the low-variance proposal q. A clamp is nonlinear:
// apply it at the reference selection density p, then multiply by p/q.
// Direct lighting and a later BSDF hit must agree on the same MIS density.
inline bool flat_clamp(thread const Ctx &c, int bounce) {
    return !NB_UNCLAMPED && !FC_GRID && c.P->transport.flat_lights && c.P->limits.w &&
           c.P->fast_gi.z==0.f && (bounce>0 ? c.P->controls.y : c.P->controls.x)>0.f;
}
inline float hit_selection(thread const Ctx &c, uint bounce, uint i, float proposal) {
    return flat_clamp(c, int(bounce)-1) ? c.sel_pdf[i] : proposal;
}

inline bool sample_emitter(thread const Ctx &c, float3 p, float4 u, uint idx, float psel, thread LightSample &out) {
    out.emitter = idx;
    out.unshadowed = idx<c.P->n_lights && (c.lights[idx].has_spot&2u);
    out.reference_ratio = c.P->transport.flat_lights && psel>0.f ? c.sel_pdf[idx]/psel : 1.f;
    out.group = !FC_LIGHTMIX ? 0u : int(idx) == c.P->env_entry ? 0u :
        (int(idx) == c.P->mesh_entry ? 1u : c.lights[idx].group);
    if (int(idx) == c.P->env_entry) {
        float3 d, le; float pdf;
        if (!window_sample(c,p,u,d,le,pdf)) return false;
        float dist=INFINITY;
        if (finite_sky(c)) {
            dist=sky_distance(c,p,d,1u);
            if (!isfinite(dist)) return false;
        }
        out.dir = d; out.dist = dist; out.le = le; out.pdf = pdf * psel; out.mis = true;
        return true;
    }
    if (int(idx) == c.P->mesh_entry) {
        uint nm = c.P->n_mesh;
        if (nm == 0u) return false;
        float scaled = u.w * float(nm);
        uint bucket = min(uint(scaled), nm - 1u);
        float rem = clamp(scaled - float(bucket), 0.0f, 1.0f);
        AliasEntry ae = c.mesh_alias[bucket];
        uint mi = rem < ae.prob ? bucket : ae.alias;
        MeshL ml = c.meshl[mi];
        float pm = ml.pm;
        TriV tv = c.triv[ml.tri];
        float a = u.y, b = u.z;
        if (a + b > 1.0f) { a = 1.0f - a; b = 1.0f - b; }
        float3 q = tv.v0.xyz + tv.e1.xyz * a + tv.e2.xyz * b;
        float3 to = q - p;
        float d2 = dot(to, to);
        if (d2 <= 1e-12f) return false;
        float dist = sqrt(d2);
        float3 dir = to / dist;
        float cos_l = fabs(dot(c.tris[ml.tri].gn.xyz, dir));
        if (cos_l <= 1e-6f) return false;
        out.dir = dir; out.dist = dist; out.le = ml.le.xyz; out.pdf = psel * pm / ml.area * d2 / cos_l; out.mis = true;
        // Use the same UV emission at a sampled light point and a BSDF hit.
        if (FC_HAS_TEXTURE) {
            TexMatG tm=c.texmats[c.tris[ml.tri].mat];
            out.le *= sample_map(c,tm.ids0.w,ml.tri,a,b).xyz;
        }
        return true;
    }
    LightG l = c.lights[idx];
    if (l.kind == 0u) {
        float3 cc = l.a.xyz, au = l.b.xyz, av = l.c.xyz, ln = l.d.xyz;
        float lu = l.a.w, lv = l.b.w;
        if (dot(p - cc, ln) <= 0.0f) return false;
        float3 q;
        float pdf;
        if (area_ellipse(l)) {
            float2 xy=sample_disk(u.y,u.z)*sqrt(INV_PI_F);
            q=cc+au*(lu*xy.x)+av*(lv*xy.y);
            pdf=ellipse_density(l,p,q);
        } else {
            pdf=rect_sample(p,cc,au,lu,av,lv,true,u.y,u.z,q);
        }
        if (pdf <= 0.0f) return false;
        float3 to = q - p;
        float dist = length(to);
        if (dist <= 1e-7f) return false;
        out.dir = to / dist; out.dist = dist; out.le = rect_radiance(l, dist); out.pdf = pdf * psel;
        out.mis = !(l.has_spot&4u) && !(c.P->limits.w && (c.P->guide_mode&16u));
        return true;
    }
    if (l.kind == 1u) {
        float3 lp = l.a.xyz;
        float r = l.a.w;
        float3 q = lp;
        float3 lightn = safe_normalize(p - lp);
        if (r > 0.0f) {
            float3 t, b;
            make_frame(lightn, t, b);
            float2 dd = sample_disk(u.y, u.z);
            q = q + t * (dd.x * r) + b * (dd.y * r);
        }
        float3 to = q - p;
        float d2 = dot(to, to);
        if (d2 <= 1e-12f) return false;
        float dist = sqrt(d2);
        float3 dir = to / dist;
        float3 le = l.le.xyz * quadratic_factor(l,d2);
        if ((l.has_spot&1u) != 0u) {
            float cs = dot(-dir, l.b.xyz);
            float cos_half = l.b.w, smooth = l.c.x;
            float att;
            if (smooth > 0.0f) {
                float t = clamp((cs - cos_half) / smooth, 0.0f, 1.0f);
                att = t * t * (3.0f - 2.0f * t);
            } else {
                att = cs > cos_half ? 1.0f : 0.0f;
            }
            if (att <= 0.0f) return false;
            le *= att;
        }
        float pdf = r > 0.0f ? disk_pdf(r, d2, fabs(dot(lightn, -dir))) : d2;
        out.dir = dir; out.dist = dist; out.le = le; out.pdf = pdf * psel;
        out.mis = disk_has_mis(l) && !(c.P->limits.w && (c.P->guide_mode & 16u));
        return true;
    }
    // sun
    float3 sd = l.a.xyz;
    float cos_half = l.a.w;
    out.dir = sd; out.dist = INFINITY; out.le = l.le.xyz; out.pdf = psel; out.mis = false;
    if (cos_half < 1.0f) {
        float dz = (1.0f - cos_half) * u.y;
        float r = sqrt(dz * (2.0f - dz));
        float phi = TAU_F * u.z;
        out.dir = safe_normalize(to_world(float3(r * cos(phi), r * sin(phi), 1.0f - dz), l.b.xyz, l.c.xyz, sd));
        AnalyticHit sun = sun_hit(l.le.xyz, cos_half);
        out.le = sun.le; out.pdf *= sun.pdf; out.mis = true;
    }
    return true;
}

inline bool sample_light(thread const Ctx &c, float3 p, float4 u, thread LightSample &out,
                         float3 normal, thread const Sampler &s,bool primary,GuideLobe guide) {
    uint idx=0u;
    float psel=0.f;
    uint mode=uint(c.P->light_irrad.w);
    if (!FC_GRID || mode==0u) {
        if (!select_light(c,p,u.x,idx,psel,normal)) return false;
        return sample_emitter(c,p,u,idx,psel,out);
    }
    float correction;
    uint seed=hash_u32(hash_combine(s.pixel_seed ^ 0xbf58476du,s.sample_index) ^ hash_u32(s.group));
    idx=grid_light(c,p,normal,u.x,seed,mode,primary,guide,correction);
    if (!sample_emitter(c,p,u,idx,c.sel_pdf[idx],out)) return false;
    out.le*=correction;
    return true;
}

// ------------------------------------------------------------------------------------------------
// Ray queries
// ------------------------------------------------------------------------------------------------

// Two acceleration structures: `accel` holds opaque triangles, `taccel` the alpha-transparent ones (only
// valid when has_transparent). prim_to_tri = [opaque ids..., transparent ids...].
struct Accels { primitive_acceleration_structure opaque; primitive_acceleration_structure transp; };

struct HitG { bool hit; float t; float u; float v; uint tri; };

// The ray state already carries a source primitive for alpha/null continuation.
// Reserve the high bit for *real* surface scatters starting on the face itself.
// Keep the all-ones no-source sentinel distinct.
constant uint EXACT_SURFACE_BIT = 0x80000000u;
constant uint SOURCE_ALPHA_BIT = 0x40000000u;
constant uint SURFACE_TRI_MASK = 0x3fffffffu;

// A paired event consists of two different objects' opposing, coincident
// geometric faces, one transmissive and one substrate. The error bound
// recognizes floating-point representations of the *same* plane; it is
// not an origin displacement or a gap-closing threshold for transport.
inline bool paired_faces(thread const Ctx &c, uint source, uint target, float3 p) {
    if (source == target) return false;
    TriG a = c.tris[source], b = c.tris[target];
    if (a.obj == b.obj || dot(a.gn.xyz,b.gn.xyz) > -0.9999f) return false;
    bool at = c.mats[a.mat].p1.z > WEIGHT_CUTOFF;
    bool bt = c.mats[b.mat].p1.z > WEIGHT_CUTOFF;
    if (at == bt) return false;
    float3 av = c.triv[source].v0.xyz, bv = c.triv[target].v0.xyz;
    float err = 4.0f * FLT_EPSILON * max(maxc(abs(p)),max(maxc(abs(av)),maxc(abs(bv))));
    return abs(dot(av-bv, a.gn.xyz)) <= err && abs(dot(av-bv,b.gn.xyz)) <= err;
}
inline bool is_paired_hit(thread const Ctx &c, uint skip, uint hit, float t, float3 p) {
    if (skip == 0xffffffffu || (skip & EXACT_SURFACE_BIT) == 0u) return false;
    uint source=skip & SURFACE_TRI_MASK;
    if(c.tris[source].gn.w<1.5f || c.tris[hit].gn.w<1.5f) return false;
    float err = 4.0f * FLT_EPSILON * maxc(abs(p));
    return t <= err && paired_faces(c,source,hit,p);
}
// Detect the simultaneous boundary using the compact precomputed partner list
// (pure barycentric projection, zero BVH traversal) with fallback to a short
// point probe only if a triangle exceeded 255 partners.
inline HitG paired_boundary_fast(thread const Ctx &c, float3 p, uint source) {
    HitG out; out.hit = false;
    TriG st = c.tris[source];
    if (st.gn.w < 2.5f) return out;
    uint packed = c.partners[source];
    uint off = packed >> 8;
    uint cnt = packed & 0xffu;
    for (uint k = 0u; k < cnt; ++k) {
        uint t = c.partners[off + k];
        TriV tv = c.triv[t];
        float3 a = tv.e1.xyz, b = tv.e2.xyz, q = p - tv.v0.xyz;
        float3 n = cross(a, b);
        float n2 = dot(n, n);
        if (n2 <= 1e-20f) continue;
        float inv = 1.0f / n2;
        float u = dot(cross(q, b), n) * inv;
        float v = dot(cross(a, q), n) * inv;
        if (u >= -1e-4f && v >= -1e-4f && u + v <= 1.0f + 1e-4f) {
            out.hit = true; out.t = 0.0f; out.tri = t;
            out.u = max(u, 0.0f); out.v = max(v, 0.0f);
            return out;
        }
    }
    return out;
}

__attribute__((noinline)) HitG paired_boundary(thread const Accels &A, thread const Ctx &c, float3 p, uint source) {
    TriG st = c.tris[source];
    if (st.gn.w > 2.5f) return paired_boundary_fast(c, p, source);
    HitG out; out.hit = false;
    if (st.gn.w < 1.5f) return out;
    TriV sv = c.triv[source];
    float3 n = st.gn.xyz;
    float err = 4.0f * FLT_EPSILON * max(maxc(abs(p)),maxc(abs(sv.v0.xyz)));
    if (err <= 0.0f) return out;
    intersection_params ip; ip.assume_geometry_type(geometry_type::triangle);
    ip.force_opacity(forced_opacity::non_opaque);
    ray probe(p-n*err,n,0.0f,2.0f*err);
    for (uint pass=0u;pass<2u;++pass) {
        if (pass==0u && c.P->n_opaque==0u) continue;
        if (pass==1u && (!FC_HAS_TRANSPARENT || c.P->has_transparent==0u)) continue;
        intersection_query<triangle_data> q;
        if (pass==0u) q.reset(probe,A.opaque,ip); else q.reset(probe,A.transp,ip);
        while(q.next()) {
            if(q.get_candidate_intersection_type()!=intersection_type::triangle) continue;
            uint t=c.prim_to_tri[(pass==0u?0u:c.P->n_opaque)+q.get_candidate_primitive_id()];
            if (paired_faces(c,source,t,p)) q.commit_triangle_intersection();
        }
        if (q.get_committed_intersection_type()==intersection_type::triangle) {
            out.hit=true; out.t=0.0f;
            out.tri=c.prim_to_tri[(pass==0u?0u:c.P->n_opaque)+q.get_committed_primitive_id()];
            float2 uv=q.get_committed_triangle_barycentric_coord();
            out.u=uv.x;out.v=uv.y;
            return out;
        }
    }
    return out;
}

// Keep the uncommon exact-contact traversal out of the ordinary closest-hit
// function's live register set. Only a transmissive source sets the marker.
__attribute__((noinline)) HitG exact_surface_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri) {
    HitG out;
    out.hit = false;
    float tmax = INFINITY;

    uint skip = skip_tri & SURFACE_TRI_MASK;
    bool source_alpha = FC_HAS_TRANSPARENT && (skip_tri & SOURCE_ALPHA_BIT) != 0u;
    HitG partner;partner.hit=false;
    if(c.tris[skip].gn.w>1.5f) partner=paired_boundary(A,c,o,skip);
    if (partner.hit && dot(d,c.tris[skip].gn.xyz)>0.0f) return partner;
    uint reject = partner.hit ? partner.tri : skip;
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    float nd = fabs(dot(d, c.tris[skip].gn.xyz));
    // Tiny plane-clearance tmin for hardware-first ray: escapes the source plane
    // (<= ~0.5 um normal distance, far below a 10 um gap) while preserving exact
    // zero-distance partner handling above. Grazing rays keep tmin = 0.
    float hw_tmin = (nd > 0.05f) ? min(16.0f * FLT_EPSILON * max(maxc(abs(o)), 1.0f) / nd, 5e-7f) : 0.0f;
    if (c.P->n_opaque > 0u) {
        if (source_alpha && !partner.hit) {
            auto h = it.intersect(ray(o, d, 0.0f, tmax),A.opaque);
            if (h.type == intersection_type::triangle) {
                out.hit = true; out.t = h.distance; tmax = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[h.primitive_id];
            }
        } else {
            auto hh = it.intersect(ray(o, d, hw_tmin, tmax), A.opaque);
            if (hh.type == intersection_type::triangle) {
                uint htri = c.prim_to_tri[hh.primitive_id];
                if (htri != skip && htri != reject) {
                    out.hit = true; out.t = hh.distance; tmax = hh.distance;
                    out.u = hh.triangle_barycentric_coord.x; out.v = hh.triangle_barycentric_coord.y;
                    out.tri = htri;
                } else {
                    intersection_params ip;
                    ip.assume_geometry_type(geometry_type::triangle);
                    ip.force_opacity(forced_opacity::non_opaque);
                    intersection_query<triangle_data> q;
                    q.reset(ray(o, d, 0.0f, tmax),A.opaque, ip);
                    while (q.next()) {
                        if (q.get_candidate_intersection_type() == intersection_type::triangle &&
                           c.prim_to_tri[q.get_candidate_primitive_id()] != skip &&
                           c.prim_to_tri[q.get_candidate_primitive_id()] != reject) q.commit_triangle_intersection();
                    }
                    if (q.get_committed_intersection_type() == intersection_type::triangle) {
                        out.hit = true; out.t = q.get_committed_distance(); tmax = out.t;
                        float2 uv = q.get_committed_triangle_barycentric_coord();
                        out.u = uv.x; out.v = uv.y; out.tri = c.prim_to_tri[q.get_committed_primitive_id()];
                    }
                }
            }
        }
    }
    if (FC_HAS_TRANSPARENT && c.P->has_transparent != 0u) {
        if (!source_alpha && !partner.hit) {
            auto h = it.intersect(ray(o, d, 0.0f, tmax),A.transp);
            if (h.type == intersection_type::triangle && h.distance < tmax) {
                out.hit = true; out.t = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[c.P->n_opaque + h.primitive_id];
            }
        } else {
            auto hh = it.intersect(ray(o, d, hw_tmin, tmax), A.transp);
            if (hh.type == intersection_type::triangle && hh.distance < tmax) {
                uint htri = c.prim_to_tri[c.P->n_opaque + hh.primitive_id];
                if (htri != skip && htri != reject) {
                    out.hit = true; out.t = hh.distance;
                    out.u = hh.triangle_barycentric_coord.x; out.v = hh.triangle_barycentric_coord.y;
                    out.tri = htri;
                } else {
                    intersection_params ip;
                    ip.assume_geometry_type(geometry_type::triangle);
                    ip.force_opacity(forced_opacity::non_opaque);
                    intersection_query<triangle_data> q;
                    q.reset(ray(o, d, 0.0f, tmax),A.transp, ip);
                    while (q.next()) {
                        if (q.get_candidate_intersection_type() == intersection_type::triangle &&
                           c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()] != skip &&
                           c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()] != reject) q.commit_triangle_intersection();
                    }
                    if (q.get_committed_intersection_type() == intersection_type::triangle &&
                       q.get_committed_distance() < tmax) {
                        out.hit = true; out.t = q.get_committed_distance();
                        float2 uv = q.get_committed_triangle_barycentric_coord();
                        out.u = uv.x; out.v = uv.y; out.tri = c.prim_to_tri[c.P->n_opaque + q.get_committed_primitive_id()];
                    }
                }
            }
        }
    }
    return out;
}

// Pure hardware closest-hit for rays with no skip_tri (no intersection_query).
inline HitG closest_hit_hw(thread const Accels &A, thread const Ctx &c, float3 o, float3 d) {
    HitG out;
    out.hit = false;
    float tmax = INFINITY;
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    if (c.P->n_opaque > 0u) {
        auto h = it.intersect(ray(o, d, 0.0f, tmax), A.opaque);
        if (h.type == intersection_type::triangle) {
            out.hit = true; out.t = h.distance; tmax = h.distance;
            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
            out.tri = c.prim_to_tri[h.primitive_id];
        }
    }
    if (FC_HAS_TRANSPARENT && c.P->has_transparent != 0u) {
        auto h = it.intersect(ray(o, d, 0.0f, tmax), A.transp);
        if (h.type == intersection_type::triangle && h.distance < tmax) {
            out.hit = true; out.t = h.distance;
            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
            out.tri = c.prim_to_tri[c.P->n_opaque + h.primitive_id];
        }
    }
    return out;
}

inline HitG closest_hit_fast(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri) {
    if (!FC_HAS_TRANSPARENT || skip_tri == 0xffffffffu) {
        return closest_hit_hw(A, c, o, d);
    }
    HitG out;
    out.hit = false;
    float tmax = INFINITY;
    // After a transparent pass-through, trace from exact `o` skipping `skip_tri` so thin gaps (e.g. 10um)
    // between glass and a floor behind it are never teleported across by an origin offset.
    if (c.P->n_opaque > 0u) {
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        auto h = it.intersect(ray(o, d, 1e-7f, tmax), A.opaque);
        if (h.type == intersection_type::triangle) {
            out.hit = true; out.t = h.distance; tmax = h.distance;
            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
            out.tri = c.prim_to_tri[h.primitive_id];
        }
    }
    if (FC_HAS_TRANSPARENT && c.P->has_transparent != 0u) {
        intersection_params ip;
        ip.assume_geometry_type(geometry_type::triangle);
        intersection_query<triangle_data> q;
        q.reset(ray(o, d, 0.0f, tmax), A.transp, ip);
        while (q.next()) {
            if (q.get_candidate_intersection_type() == intersection_type::triangle) {
                uint tri = c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()];
                if (tri != skip_tri && q.get_candidate_triangle_distance() > 1e-7f) {
                    q.commit_triangle_intersection();
                }
            }
        }
        if (q.get_committed_intersection_type() == intersection_type::triangle && q.get_committed_distance() < tmax) {
            out.hit = true; out.t = q.get_committed_distance();
            out.u = q.get_committed_triangle_barycentric_coord().x;
            out.v = q.get_committed_triangle_barycentric_coord().y;
            out.tri = c.prim_to_tri[c.P->n_opaque + q.get_committed_primitive_id()];
        }
    }
    return out;
}

// For regular (offset) departures the alpha bit without the exact bit
// records the one face the outgoing ray cannot hit. A triangle is planar.
// On very large triangles even a positive offset from the plane may round
// back to a hit. Retry only on a matching primitive, without increasing
// tmin or discarding neighbouring triangles or thin blockers.
inline bool departing(uint skip) {
    return (skip & ~SURFACE_TRI_MASK) == SOURCE_ALPHA_BIT;
}
inline uint departure_id(constant Params &P, uint tri) {
    // A short ray can land on a large triangle. Its span controls the
    // hardware intersection error, independently of the incoming distance.
    // Reject only the specific planar primitive the path just left.
    return FC_SOURCE_QUERY && P.precise_hit != 0u && tri < SURFACE_TRI_MASK
        ? tri | SOURCE_ALPHA_BIT : 0xffffffffu;
}
__attribute__((noinline)) HitG other_face(thread const Accels &A, thread const Ctx &c, float3 o, float3 d,
                                          uint source, float limit, bool opaque_only) {
    HitG out;
    out.hit = false;
    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);
    ip.force_opacity(forced_opacity::non_opaque);
    for (uint pass=0; pass<2; ++pass) {
        if (pass==0 && c.P->n_opaque==0u) continue;
        if (pass && (opaque_only || !FC_HAS_TRANSPARENT || !c.P->has_transparent)) break;
        uint base = pass ? c.P->n_opaque : 0u;
        ray r(o, d, 0.f, limit);
        intersection_query<triangle_data> q;
        if (!pass) q.reset(r, A.opaque, ip);
        else q.reset(r, A.transp, ip);
        while (q.next()) {
            if (q.get_candidate_intersection_type()==intersection_type::triangle &&
                c.prim_to_tri[base+q.get_candidate_primitive_id()] != source) q.commit_triangle_intersection();
        }
        if (q.get_committed_intersection_type()==intersection_type::triangle) {
            out.hit=true;
            out.t=limit=q.get_committed_distance();
            out.tri=c.prim_to_tri[base+q.get_committed_primitive_id()];
            float2 uv=q.get_committed_triangle_barycentric_coord();
            out.u=uv.x; out.v=uv.y;
        }
    }
    return out;
}

inline HitG closest_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri) {
    // Exact surface continuation. The source belongs to exactly one AS:
    // only that AS needs candidate filtering, the other uses hardware closest.
    // Force non-opaque explicitly or Metal auto-commits opaque source hits.
    if (FC_HAS_TRANSMISSION && skip_tri != 0xffffffffu && (skip_tri & EXACT_SURFACE_BIT)) {
        return exact_surface_hit(A, c, o, d, skip_tri);
    }
    return closest_hit_fast(A, c, o, d, skip_tri);
}

// Reject the large noncontact area of a substrate triangle before a point
// probe. The host bounds are rounded outwards in barycentric space.
inline bool possible_pair_uv(TriV tv,float2 uv) {
    uint a=uint(tv.v0.w),b=uint(tv.e1.w);
    float2 lo=float2(a&4095u,b&4095u)/4095.f;
    float2 hi=float2(a>>12,b>>12)/4095.f;
    return all(uv>=lo) && all(uv<=hi);
}

// At a coincident exit, traversal tie order must not choose the opaque
// substrate ahead of the dielectric. Only the beauty ray path uses this
// ordering helper (guide kernels have separate buffer layouts).
inline HitG beauty_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip) {
    bool check_source = FC_SOURCE_QUERY && c.P->precise_hit && departing(skip);
    HitG h=closest_hit(A,c,o,d,check_source ? 0xffffffffu : skip);
    if (check_source && h.hit && h.tri == (skip & SURFACE_TRI_MASK))
        h=other_face(A,c,o,d,h.tri,INFINITY,false);
    if (FC_HAS_TRANSMISSION && h.hit && c.tris[h.tri].gn.w>1.5f && c.mats[c.tris[h.tri].mat].p1.z<=WEIGHT_CUTOFF && dot(d,c.tris[h.tri].gn.xyz)<0.f) {
        // The ray arriving from inside the dielectric must scatter at its
        // exit first; after it already did so, retain the substrate hit.
        if (!(skip!=0xffffffffu && (skip&EXACT_SURFACE_BIT) && is_paired_hit(c,skip,h.tri,h.t,o))) {
            TriV tv=c.triv[h.tri];
            if (!possible_pair_uv(tv,float2(h.u,h.v))) return h;
            float3 p=tv.v0.xyz+h.u*tv.e1.xyz+h.v*tv.e2.xyz;
            HitG partner=paired_boundary(A,c,p,h.tri);
            if (partner.hit && dot(d,c.tris[partner.tri].gn.xyz)>0.0f) {
                partner.t=h.t;return partner;
            }
        }
    }
    return h;
}

// Only alpha transparency lets light through (glass blocks shadow rays, like Cycles).
// Opaque blockers use `so` (offset from surface); transparent surfaces trace from `p - d*1e-6` skipping
// `skip_tri` so coplanar glass resting on opaque geometry still attenuates shadows cleanly.
inline float4 facing_response(thread const Ctx &c,device const MatG &m,float mu) {
    float s = saturate(abs(mu))*256.f;
    uint i=min(uint(s),255u);
    device const float4 *table=c.objinv+uint(m.pa);
    return mix(table[i],table[i+1u],s-float(i));
}

// Ribbon hits are points on the ray-facing strip. Launch secondary rays at
// the hit and reject near hits using the *candidate's* local diameter. An
// origin shifted to a source cylinder misses fine occlusion between strands.
inline bool curve_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d,
                      float tmax, thread HitG &h, thread uint &segment) {
    intersector<curve_data> it;
    it.assume_geometry_type(geometry_type::curve);
    it.force_opacity(forced_opacity::opaque);
    uint stride = c.P->curves.x;
    float2 kind = c.mats[c.P->curves.y].color2.zw; // ribbon, cubic
    device const float4 *cp = reinterpret_cast<device const float4 *>(c.triv + c.P->curves.z);
    float start = 0.f;
    while (start < tmax) {
        auto hit = it.intersect(ray(o + start*d, d, 0.f, tmax-start), A.transp);
        if (hit.type != intersection_type::curve) return false;
        uint seg = hit.primitive_id;
        float u = hit.curve_parameter, t = hit.distance + start;
        bool accept = kind.x == 0.f || kind.y == 0.f || (u > 0.f && u < 1.f);
        if (kind.x > 0.f && accept) {
            uint i = seg + seg / (stride - 1u);
            float a = cp[i].w, b = cp[i+1u].w;
            float r = mix(a, b, u);
            if (kind.y > 0.f) {
                uint local = seg % (stride - 1u);
                float prev = cp[i - uint(local > 0u)].w;
                float next = cp[i + 1u + uint(local + 2u < stride)].w;
                float c1 = .5f*(b-prev), c2 = prev-2.5f*a+2.f*b-.5f*next;
                float c3 = 1.5f*(a-b)+.5f*(next-prev);
                r = a + u*(c1 + u*(c2 + u*c3));
            }
            accept = t * length(d) > 2.f*r;
        }
        if (accept) {
            h = HitG{true, t, u, 0.f, 0u};
            segment = seg;
            return true;
        }
        if (!(t >= start)) return false;
        // Advancing tmin alone can return the same rounded intersection
        // on a Metal strip. Move forward along the ray and preserve its
        // original upper bound and distance for the next candidate.
        float3 origin = o + start*d;
        start = max(t + 2.e-7f, nextafter(t, INFINITY));
        if (all(origin == o + start*d)) {
            // A world-space ulp can exceed the near-hit epsilon far from
            // the origin. Advance one representable step on the major axis.
            float3 a = abs(d);
            uint k = a.x > a.y ? 0u : 1u;
            if (a.z > a[k]) k = 2u;
            if (!(a[k] > 0.f)) return false;
            float next = nextafter(origin[k], copysign(INFINITY, d[k]));
            start += abs(next - origin[k]) / a[k];
        }
    }
    return false;
}

// Only the opaque query moves its origin. Aim it back at the sampled
// triangle, or an offset larger than the end margin can put the emitter
// inside its own shadow segment. Keep p and d for transparency, MIS and BSDF.
constant uint SHADOW_RAMP = 1u << 28;
constant uint SHADOW_MESH = 1u << 31;
constant float SHADOW_END = 1.f - 1.e-4f;

inline float shadow_tr(thread const Accels &A, thread const Ctx &c, float3 p, float3 so, float3 d, float light_dist,
                       uint skip_tri, uint max_crossings, bool mesh_sample = false) {
    float tmax = isfinite(light_dist) ? light_dist * SHADOW_END : INFINITY;
    if (finite_sky(c) && sky_distance(c,p,d,4u)<tmax) return 0.f;
    if ((FC_PATH_FEATURES & 2u) && c.P->curves.x) {
        HitG curve;
        uint seg;
        if (curve_hit(A, c, so, d, tmax, curve, seg)) return 0.f;
    }
    if (c.P->n_opaque > 0u) {
        float3 direction = d;
        float end = tmax;
        if (mesh_sample) {
            float3 segment = d * light_dist + (p - so);
            float distance = length(segment);
            if (distance > 1.e-8f) {
                direction = segment / distance;
                end = distance * SHADOW_END;
            }
        }
        ray r(so, direction, 0.0f, end);
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        it.accept_any_intersection(true);
        auto h=it.intersect(r, A.opaque);
        if (h.type == intersection_type::triangle) {
            if (!FC_SOURCE_QUERY || !c.P->precise_hit || skip_tri == 0xffffffffu || c.prim_to_tri[h.primitive_id] != skip_tri ||
                other_face(A,c,so,direction,skip_tri,end,true).hit) return 0.f;
        }
    }
    if (!FC_HAS_TRANSPARENT || c.P->has_transparent == 0u) return 1.0f;
    float eps = 1e-6f;
    ray rt(p - d * eps, d, 0.0f, isfinite(tmax) ? tmax + eps : INFINITY);
    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);
    ip.accept_any_intersection(true);
    intersection_query<triangle_data> q;
    q.reset(rt, A.transp, ip);
    float trans = 1.0f;
    uint crossings = 0;
    while (q.next()) {
        if (q.get_candidate_intersection_type() == intersection_type::triangle) {
            uint tri = c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()];
            if (tri == skip_tri) continue;
            float2 uv=q.get_candidate_triangle_barycentric_coord();
            if ((c.mats[c.tris[tri].mat].flags & (16u|8192u)) != 0u) continue;
            float pass = texture_alpha(c,tri,uv.x,uv.y);
            device const MatG &mat=c.mats[c.tris[tri].mat];
            if (mat.flags & (131072u | SHADOW_RAMP)) {
                TriG t=c.tris[tri];
                float3 n=(1.f-uv.x-uv.y)*float3(t.n0.xyz)+uv.x*float3(t.n1.xyz)+uv.y*float3(t.n2.xyz);
                float mu=dot(length(n)>1.e-7f ? normalize(n) : t.gn.xyz,d);
                float4 curve = facing_response(c, mat, mu);
                // A shadow-only node branch can amplify transmission. Its
                // response is independent of the ordinary surface lobes.
                pass = (mat.flags & SHADOW_RAMP) ? curve.x : mat.color2.x * (1.f - curve.w);
            }
            trans *= pass;
            crossings += 1;
            if (pass <= 0.0f || crossings > max_crossings || trans < 1e-4f) {
                q.abort();
                return 0.0f;
            }
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) return 0.0f;
    return trans;
}

inline float3 add_clamped(constant Params &P, thread float3 &L, float3 cc, int bounce_for_clamp) {
    if (!(isfinite(cc.x) && isfinite(cc.y) && isfinite(cc.z))) return float3(0.f);
    if (!NB_UNCLAMPED) {
        float limit = bounce_for_clamp > 0 ? P.transport.indirect : P.transport.direct;
        float s = fabs(cc.x) + fabs(cc.y) + fabs(cc.z);
        if (limit > 0.f && s > limit) cc *= limit / s;
    }
    L += cc;
    return cc;
}

// One thread owns a pixel for a whole pass. No atomics, no per-group paths.
inline void accumulate(thread const Ctx &c, uint group, thread float3 &L, float3 cc, int bounce, float scale = 1.f) {
    float3 add;
    if (c.P->limits.w) {
        if (!all(isfinite(cc))) return;
        float limit = NB_UNCLAMPED ? 0.f : (bounce>0 ? c.P->controls.y : c.P->controls.x);
        float sum = dot(abs(cc),float3(1.f));
        add = (limit>0.f && sum>limit) ? cc * (limit/sum) : cc;
        add *= scale; // average independent estimators after the source clamp
        L += add;
    } else {
        add = add_clamped(*c.P, L, cc, bounce);
    }
    if (FC_LIGHTMIX) c.layers[group * c.P->width * c.P->height].xyz += add;
}

inline float3 xform_point(thread const Ctx &c, uint obj, float3 p) {
    float4 r0 = c.objinv[obj * 3], r1 = c.objinv[obj * 3 + 1], r2 = c.objinv[obj * 3 + 2];
    return float3(r0.x * p.x + r0.y * p.y + r0.z * p.z + r0.w,
                  r1.x * p.x + r1.y * p.y + r1.z * p.z + r1.w,
                  r2.x * p.x + r2.y * p.y + r2.z * p.z + r2.w);
}
inline float3 xform_dir(thread const Ctx &c, uint obj, float3 v) {
    float4 r0 = c.objinv[obj * 3], r1 = c.objinv[obj * 3 + 1], r2 = c.objinv[obj * 3 + 2];
    return float3(r0.x * v.x + r0.y * v.y + r0.z * v.z, r1.x * v.x + r1.y * v.y + r1.z * v.z, r2.x * v.x + r2.y * v.y + r2.z * v.z);
}
// Transform an object-space gradient covector to world space via transpose(objinv_3x3).
inline float3 xform_grad(thread const Ctx &c, uint obj, float3 g) {
    float4 r0 = c.objinv[obj * 3], r1 = c.objinv[obj * 3 + 1], r2 = c.objinv[obj * 3 + 2];
    return float3(r0.x * g.x + r1.x * g.y + r2.x * g.z,
                  r0.y * g.x + r1.y * g.y + r2.y * g.z,
                  r0.z * g.x + r1.z * g.y + r2.z * g.z);
}

// The guide pass only needs lobe sampling weights, normals and guide
// albedos. Do not construct the full radiance closure (GGX multiscatter
// energy multipliers, emission and BSDF weights are never read here).
// Keep the same lobe order and arithmetic as build_closure.
// Every non-diffuse closure uses the same corrected shading normal here.
// Only a selected glass lobe can refract; all other ideal lobes reflect
// identically. Four scalar weights in original lobe order replace the
// dynamically indexed lobe array and its register spills.
struct GuideClosure { float4 ideal_sw; float3 spec_n, diff_alb, spec_alb, nsum; float sum_w, nonspec_w, eta, tint_mean; };
inline void push_guide(thread GuideClosure &g, uint kind, float3 n, float alpha, float eta,
                       float tint_mean, float sw, float3 albedo) {
    if (sw <= 0.0f) return;
    if (kind == K_DIFFUSE || alpha > GUIDE_ROUGHNESS * GUIDE_ROUGHNESS) {
        g.diff_alb += albedo;
        g.nonspec_w += sw;
    } else {
        g.spec_alb += albedo;
        if (kind == K_COAT) g.ideal_sw.x = sw;
        else if (kind == K_METAL) g.ideal_sw.y = sw;
        else if (kind == K_GLASS) { g.ideal_sw.z = sw; g.eta = eta; g.tint_mean = tint_mean; }
        else g.ideal_sw.w = sw;
    }
    g.nsum += n * sw;
    g.sum_w += sw;
}
inline GuideClosure build_guide_closure(device const MatG &m, device const float *tab,
                                        float3 base, float rough_in, float3 n, float3 ng,
                                        float3 wi, bool backfacing) {
    GuideClosure g;
    g.ideal_sw = float4(0); g.diff_alb = float3(0); g.spec_alb = float3(0); g.nsum = float3(0);
    g.sum_w = 0.0f; g.nonspec_w = 0.0f; g.eta = 1.0f; g.tint_mean = 1.0f;
    float3 w = float3(1.0f);
    float rough = clamp(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    g.spec_n = sn;
    float mu = max(dot(wi, sn), 0.0f);
    float coat_w = max(m.p1.w, 0.0f);
    if (coat_w > WEIGHT_CUTOFF) {
        float cr = clamp(m.p2.x, 0.0f, 1.0f);
        float ca = cr * cr;
        float f0 = f0_from_ior(COAT_IOR);
        float albedo = NB_RECIPROCAL ? layer_reflection(tab, ca, mu, COAT_IOR)
                              : mix(f0, 1.0f, tab_s_ior(tab, ca, mu, COAT_IOR));
        float3 cw = w * coat_w;
        push_guide(g, K_COAT, sn, ca, COAT_IOR, 1.0f, avg3(cw) * albedo, cw * albedo);
        float a = coat_w * albedo;
        w = max(w - a * w, float3(0));
    }
    float3 cb = clamp(base, 0.0f, 1.0f);
    float metallic = clamp(m.p1.x, 0.0f, 1.0f);
    if (metallic > WEIGHT_CUTOFF) {
        float3 mw = w * metallic;
        float s = pow(1.0f - mu, 5.0f);
        float3 alb = mix(cb, float3(1.0f), s);
        push_guide(g, K_METAL, sn, alpha0, 1.0f, avg3(cb), avg3(mw) * avg3(alb), mw * alb);
        w *= (1.0f - metallic);
    }
    float ior = max(m.p1.y, 1e-5f);
    float trans = clamp(m.p1.z, 0.0f, 1.0f);
    float refl = -1.0f;
    if (trans > WEIGHT_CUTOFF) {
        float3 tw = w * trans;
        float tint_mean = avg3(sqrt(cb));
        float eta = backfacing ? 1.0f / ior : ior;
        refl = mix(f0_from_ior(ior), 1.0f, tab_s_ior(tab, alpha0, mu, max(ior, 1.0f / ior)));
        float alb = refl + (1.0f - refl) * tint_mean;
        push_guide(g, K_GLASS, sn, alpha0, eta, tint_mean, avg3(tw) * alb, tw * alb);
        w *= (1.0f - trans);
    }
    if (fabs(ior - 1.0f) > 1e-6f && maxc(w) > 0.0f) {
        float albedo = refl >= 0.0f ? refl : mix(f0_from_ior(ior), 1.0f, tab_s_ior(tab, alpha0, mu, max(ior, 1.0f / ior)));
        albedo *= energy_multiplier(tab, alpha0, mu, float3(fresnel_dielectric_fss(ior))).x * tab_e(tab, alpha0, mu).x;
        push_guide(g, K_SPEC, sn, alpha0, ior, 1.0f, avg3(w) * albedo, w * albedo);
        w = max(w * (1.0f - albedo), float3(0));
    }
    float3 dw = max(base, float3(0)) * w;
    if (maxc(dw) > 0.0f) push_guide(g, K_DIFFUSE, n, 1.0f, 1.0f, 1.0f, avg3(dw), dw);
    return g;
}

// Pure-hardware + analytical paired_boundary_fast traversal for the auxiliary
// specular guide pass: exact contact ordering at dielectric/substrate planes
// without intersection_query register overhead.
inline HitG guide_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    HitG out;
    out.hit = false;
    if (skip != 0xffffffffu && (skip & EXACT_SURFACE_BIT) != 0u) {
        uint sid = skip & SURFACE_TRI_MASK;
        bool source_alpha = FC_HAS_TRANSPARENT && (skip & SOURCE_ALPHA_BIT) != 0u;
        TriG st = c.tris[sid];
        HitG partner;
        partner.hit = false;
        if (st.gn.w > 2.5f) {
            partner = paired_boundary_fast(c, o, sid);
        }
        if (partner.hit && dot(d, st.gn.xyz) > 0.0f) {
            return partner;
        }
        float nd = fabs(dot(d, st.gn.xyz));
        float hw_tmin = (nd > 0.02f) ? min(32.0f * FLT_EPSILON * max(maxc(abs(o)), 1.0f) / nd, 2e-6f) : 2e-6f;
        float tmax = INFINITY;
        if (c.P->n_opaque > 0u) {
            float tmin_op = (source_alpha && !partner.hit) ? 0.0f : hw_tmin;
            auto h = it.intersect(ray(o, d, tmin_op, tmax), A.opaque);
            if (h.type == intersection_type::triangle) {
                out.hit = true; out.t = h.distance; tmax = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[h.primitive_id];
            }
        }
        if (FC_HAS_TRANSPARENT && c.P->has_transparent != 0u) {
            float tmin_tr = (!source_alpha && !partner.hit) ? 0.0f : hw_tmin;
            auto h = it.intersect(ray(o, d, tmin_tr, tmax), A.transp);
            if (h.type == intersection_type::triangle && h.distance < tmax) {
                out.hit = true; out.t = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[c.P->n_opaque + h.primitive_id];
            }
        }
    } else {
        float tmin_r = (FC_HAS_TRANSPARENT && skip != 0xffffffffu) ? 1e-7f : 0.0f;
        float tmax = INFINITY;
        if (c.P->n_opaque > 0u) {
            auto h = it.intersect(ray(o, d, tmin_r, tmax), A.opaque);
            if (h.type == intersection_type::triangle) {
                out.hit = true; out.t = h.distance; tmax = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[h.primitive_id];
            }
        }
        if (FC_HAS_TRANSPARENT && c.P->has_transparent != 0u) {
            auto h = it.intersect(ray(o, d, tmin_r, tmax), A.transp);
            if (h.type == intersection_type::triangle && h.distance < tmax) {
                out.hit = true; out.t = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[c.P->n_opaque + h.primitive_id];
            }
        }
    }
    if (out.hit) {
        float4 gn = c.tris[out.tri].gn;
        if (gn.w > 2.5f && dot(d, gn.xyz) < 0.0f && c.mats[c.tris[out.tri].mat].p1.z <= WEIGHT_CUTOFF) {
            if (!is_paired_hit(c, skip, out.tri, out.t, o) && possible_pair_uv(c.triv[out.tri], float2(out.u, out.v))) {
                TriV tv = c.triv[out.tri];
                float3 p = tv.v0.xyz + out.u * tv.e1.xyz + out.v * tv.e2.xyz;
                HitG p2 = paired_boundary_fast(c, p, out.tri);
                if (p2.hit && dot(d, c.tris[p2.tri].gn.xyz) > 0.0f) {
                    p2.t = out.t;
                    out = p2;
                }
            }
        }
    }
    return out;
}

// Auxiliary specular-only path using deterministic expected-value splitting over
// alpha passthrough and ideal Fresnel reflection/refraction. Eliminates binary
// alpha/Fresnel speckle noise in the guide AOVs while preserving exact contact
// event order, emissive surfaces, and studio area-light highlights.
struct GuideBranch {
    packed_float3 o;
    uint skip;
    packed_half3 d;
    ushort step;
    packed_half3 tp;
    ushort _pad;
};

inline void specular_guide(thread const Accels &A, thread const Ctx &c,
                           float3 o0, float3 d0, HitG h0,
                           thread float3 &alb, thread float3 &normal) {
    alb = float3(0.0f);
    float3 nsum = float3(0.0f);
    GuideBranch stack[6];
    int sp = 0;

    float3 o = o0, d = d0, tp = float3(1.0f);
    uint skip = 0xffffffffu, step = 0u;
    HitG h = h0;
    bool have_hit = true;
    uint budget = 0u;

    while (budget < 32u) {
        budget += 1u;
        if (!have_hit) {
            h = guide_hit(A, c, o, d, skip);
            have_hit = true;
        }
        bool pop = false;
        float t_geo = h.hit ? h.t : INFINITY;
        if (step > 0u) {
            float t_lt = t_geo;
            float3 hit_le = float3(0);
            bool found = false;
            for (uint li = 0u; li < emitter_end(*c.P); ++li) {
                AnalyticHit hit;
                LightG l = c.lights[li];
                if (l.kind == 0u) {
                    float t;
                    if (!area_intersect(l,o,d,t) || t >= t_lt) continue;
                    hit = AnalyticHit{t, l.le.xyz, 0.0f};
                } else if (!round_light_hit(l, o, d, o, t_lt, hit)) continue;
                t_lt = hit.dist;
                hit_le = hit.le;
                found = true;
            }
            if (found) {
                alb += tp * min(hit_le, float3(4.0f));
                pop = true;
            }
        }
        if (!pop && !h.hit) {
            alb += tp * min(env_eval(c, d), float3(4.0f));
            pop = true;
        }
        if (!pop && step >= 12u) {
            alb += tp * min(env_eval(c, d), float3(4.0f));
            pop = true;
        }
        if (!pop) {
            TriG tri = c.tris[h.tri];
            device const MatG &m = c.mats[tri.mat];
            float3 p = (tri.gn.w > 1.5f)
                ? (c.triv[h.tri].v0.xyz + h.u * c.triv[h.tri].e1.xyz + h.v * c.triv[h.tri].e2.xyz)
                : surface_point(c, o, d, h.t, h.tri, h.u, h.v);
            bool paired = (tri.gn.w > 1.5f) && is_paired_hit(c, skip, h.tri, h.t, o);
            float a_pass = FC_HAS_TRANSPARENT ? clamp(m.p2.y, 0.0f, 1.0f) : 0.0f;
            float a_surf = 1.0f - a_pass;
            if (a_pass > 1e-4f) {
                float3 pass_tp = tp * a_pass;
                uint pass_skip = (tri.gn.w > 1.5f) ? (h.tri | EXACT_SURFACE_BIT | SOURCE_ALPHA_BIT) : h.tri;
                if (a_surf <= 1e-4f) {
                    o = p; skip = pass_skip; step += 1u; have_hit = false;
                    continue;
                }
                if (maxc(pass_tp) >= 0.02f && sp < 6) {
                    stack[sp].o = p; stack[sp].d = half3(d); stack[sp].tp = half3(pass_tp);
                    stack[sp].skip = pass_skip; stack[sp].step = ushort(step + 1u);
                    sp += 1;
                }
                tp *= a_surf;
            }
            if (maxc(tp) < 0.015f) {
                pop = true;
            } else {
                float3 wi = -d, gn = tri.gn.xyz;
                bool backfacing = dot(gn, wi) < 0.0f;
                float3 ng = backfacing ? -gn : gn;
                float3 nraw = (1.0f - h.u - h.v) * float3(tri.n0.xyz) + h.u * float3(tri.n1.xyz) + h.v * float3(tri.n2.xyz);
                float nl = length(nraw);
                float3 n = nl > 1e-7f ? nraw / nl : gn;
                float3 base = m.base.xyz;
                float rough = m.base.w;
                if (m.proc != 0u) {
                    float3 co = xform_point(c, tri.obj, p);
                    if ((m.flags & 1u) != 0u) {
                        float4 hg = eval_height_grad(m, co);
                        graph_from_fac(m, hg.x, base, rough);
                        float3 gw = xform_grad(c, tri.obj, hg.yzw);
                        float3 grad = gw - n * dot(gw, n);
                        float3 nb = safe_normalize(n - grad * m.p2.w);
                        n = safe_normalize(nb * m.p2.z + n * (1.0f - m.p2.z));
                    } else {
                        graph_from_fac(m, eval_height(m, co), base, rough);
                    }
                }
                if (backfacing) n = -n;
                GuideClosure cl = build_guide_closure(m, c.tab, base, rough, n, ng, wi, backfacing);
                float spec_w = cl.sum_w - cl.nonspec_w;
                if (spec_w <= 0.0f || spec_w < 0.75f * cl.sum_w || maxc(m.emis.xyz) > 0.0f) {
                    alb += tp * min(cl.diff_alb + m.emis.xyz, float3(4.0f));
                    float3 hn = safe_normalize(dot(cl.nsum, cl.nsum) > 0.0f ? cl.nsum : n);
                    nsum += hn * avg3(tp);
                    pop = true;
                } else {
                    float ci = max(dot(wi, cl.spec_n), 0.0f);
                    float3 refl = 2.0f * ci * cl.spec_n - wi;
                    bool near_hit = m.p1.z > WEIGHT_CUTOFF && (tri.gn.w > 1.5f ||
                        (tri.gn.w > 0.5f && (c.triv[h.tri].v0.w == 0.0f || possible_pair_uv(c.triv[h.tri], float2(h.u, h.v)))));
                    bool use_exact = (near_hit || paired) && h.tri < SURFACE_TRI_MASK;
                    uint exact_skip = h.tri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & (2u|8192u|131072u|SHADOW_RAMP))) ? SOURCE_ALPHA_BIT : 0u);
                    float3 next_tp = tp * cl.spec_alb;
                    if (cl.ideal_sw.z > 0.0f) {
                        float2 fc = fresnel_dielectric(ci, cl.eta);
                        float pr = fc.x / max(fc.x + (1.0f - fc.x) * cl.tint_mean, 1e-12f);
                        float3 refr = refl;
                        bool can_refr = false;
                        if (fc.y > 0.0f) {
                            float inv = 1.0f / cl.eta;
                            float3 rr = safe_normalize(cl.spec_n * (ci * inv - fc.y) - wi * inv);
                            if (dot(ng, rr) < 0.0f) {
                                refr = rr;
                                can_refr = true;
                            }
                        }
                        if (can_refr) {
                            float3 r_tp = next_tp * pr;
                            float3 t_tp = next_tp * (1.0f - pr);
                            if (maxc(r_tp) >= 0.01f && sp < 6) {
                                stack[sp].o = use_exact ? p : offset_ray(p, dot(ng, refl) >= 0.0f ? ng : -ng);
                                stack[sp].d = half3(refl);
                                stack[sp].tp = half3(r_tp);
                                stack[sp].skip = use_exact ? exact_skip : 0xffffffffu;
                                stack[sp].step = ushort(step + 1u);
                                sp += 1;
                            }
                            if (maxc(t_tp) >= 0.015f) {
                                o = use_exact ? p : offset_ray(p, dot(ng, refr) >= 0.0f ? ng : -ng);
                                d = refr;
                                tp = t_tp;
                                skip = use_exact ? exact_skip : 0xffffffffu;
                                step += 1u;
                                have_hit = false;
                                continue;
                            }
                            pop = true;
                        } else {
                            if (maxc(next_tp) >= 0.015f) {
                                o = use_exact ? p : offset_ray(p, dot(ng, refl) >= 0.0f ? ng : -ng);
                                d = refl;
                                tp = next_tp;
                                skip = use_exact ? exact_skip : 0xffffffffu;
                                step += 1u;
                                have_hit = false;
                                continue;
                            }
                            pop = true;
                        }
                    } else {
                        if (maxc(next_tp) >= 0.015f) {
                            o = use_exact ? p : offset_ray(p, dot(ng, refl) >= 0.0f ? ng : -ng);
                            d = refl;
                            tp = next_tp;
                            skip = use_exact ? exact_skip : 0xffffffffu;
                            step += 1u;
                            have_hit = false;
                            continue;
                        }
                        pop = true;
                    }
                }
            }
        }
        if (pop) {
            if (sp <= 0) break;
            sp -= 1;
            o = float3(stack[sp].o); d = float3(stack[sp].d); tp = float3(stack[sp].tp);
            skip = stack[sp].skip; step = uint(stack[sp].step);
            have_hit = false;
        }
    }
    normal = dot(nsum, nsum) > 1e-12f ? safe_normalize(nsum) : float3(0.0f);
}

inline bool wants_ideal_guide(device const MatG &m) {
    return m.base.w <= GUIDE_ROUGHNESS && (m.p1.x > 0.5f || m.p1.z > 0.5f);
}

// Per-lane path state; path_step advances one segment (exactly the CPU tracer's loop body).
struct PathState {
    float3 o, d, tp, L, albedo, normal, aov_tp, mis_n;
    // Distance from the last real scatter survives null/alpha intersections.
    float mis_pdf, min_ray_pdf, path_len, mis_distance, prim_depth, raster_depth;
    float ray_spread, footprint;
    uint bounce, n_diff, n_gloss, n_trans, n_transp, n_vol, guard, skip_tri;
    bool camera_ray, terminate_next, aov_open, glossy_ray, diffuse_ray;
};

inline void path_init(thread PathState &st, constant Params &P, float3 o, float3 d, float3 center) {
    st.o = clip_primary(P,o,d); st.d = d;
    // Near clipping moves the ray origin, not the focus of the ray cone.
    // The compact differential is the mean angular width of a pixel at
    // the pinhole direction, before jittering the origin across the lens.
    float z=max(dot(P.fwd.xyz,center),0.f);
    float2 px=float2(P.half_w,P.half_h)*(2.f*z)/float2(film_size(P));
    float3 dx=safe_normalize(center+px.x*P.right.xyz)-center;
    float3 dy=safe_normalize(center+px.y*P.up.xyz)-center;
    st.ray_spread=.5f*(length(dx)+length(dy));
    st.footprint=length(st.o-o)*st.ray_spread;
    st.tp = float3(1); st.L = float3(0); st.albedo = float3(0); st.normal = float3(0); st.aov_tp = float3(1);
    st.mis_n=float3(0);
    st.mis_pdf = 0.0f; st.min_ray_pdf = FLT_MAX; st.path_len = 0.0f; st.mis_distance = 0.0f; st.prim_depth = 65000.0f; st.raster_depth=-1.f;
    st.bounce = 0; st.n_diff = 0; st.n_gloss = 0; st.n_trans = 0; st.n_transp = 0; st.n_vol = 0; st.guard = 0;
    st.skip_tri = 0xffffffffu;
    st.camera_ray = true; st.glossy_ray=false; st.diffuse_ray=false; st.terminate_next = false; st.aov_open = true;
}

inline float vol_eq_pdf(float3 o, float3 d, float t_geo, float3 lp, float t) {
    float3 to_l = lp - o;
    float delta = dot(to_l, d);
    float d_sq = max(dot(to_l, to_l) - delta * delta, 1e-8f);
    float big_d = sqrt(d_sq);
    float ta = atan2(-delta, big_d);
    float tb = isfinite(t_geo) ? atan2(t_geo - delta, big_d) : (0.5f * PI_F);
    float dt = tb - ta;
    if (dt <= 1e-6f) return 0.0f;
    float dist_sq = d_sq + (t - delta) * (t - delta);
    return big_d / (dt * dist_sq);
}

// Beer-Lambert at infinity is a channel-wise limit. Avoid 0 * infinity.
inline float3 fog_transmittance(float3 sigma, float distance) {
    if (isfinite(distance)) return exp(-sigma * distance);
    return select(float3(0.f), float3(1.f), sigma == 0.f);
}

// Extend the existing single-scattering distance estimator with one phase
// continuation. The directly lit segment has already been estimated, so
// roulette only branches the indirect path versus the unscattered surface.
// The caller still applies Beer transmission on the surface branch.
inline bool continue_volume(thread Sampler &s, float3 tr, float3 scatter_weight, float g,
                            thread float3 &tp, thread float3 &d, thread float &mis_pdf) {
    float mass = 1.f - avg3(tr);
    float q = maxc(tr) == 0.f ? 1.f : clamp(mass, 0.02f, 0.98f);
    if (q < 1.f && next1(s) >= q) {
        tp /= (1.f - q);
        return false;
    }
    float u = next1(s);
    float v = next1(s);
    tp *= scatter_weight / q;
    d = sample_hg(d, g, u, v, mis_pdf);
    return true;
}

inline bool sample_vol_distance(thread const Ctx &c, float3 o, float3 d, float t_geo, float u0, float u1,
                                thread float &out_t, thread float3 &out_w) {
    constant Params &P = *c.P;
    float3 sigma_t = P.fog_color_density.xyz * P.fog_color_density.w;
    float d_guide = avg3(sigma_t);
    if (d_guide <= 0.f) return false;
    float tr_guide = isfinite(t_geo) ? exp(-d_guide * t_geo) : 0.0f;
    float c_exp = 1.0f - tr_guide;
    if (c_exp <= 1e-7f) return false;

    uint n_fin = 0u;
    for (uint li = 0u; li < P.n_lights; li++) {
        uint k = c.lights[li].kind;
        if (k == 0u || k == 1u) n_fin += 1u;
    }
    float t_cap = isfinite(t_geo) ? (t_geo * (1.0f - 1e-5f)) : 1e9f;
    float t;
    if (n_fin == 0u || u0 < 0.5f) {
        t = clamp(-log(max(1.0f - u1 * c_exp, 1e-7f)) / d_guide, min(1e-6f, t_cap), t_cap);
    } else {
        uint pick = min(uint(((u0 - 0.5f) * 2.0f) * float(n_fin)), n_fin - 1u);
        uint idx = 0u;
        float3 lp = float3(0.0f);
        for (uint li = 0u; li < P.n_lights; li++) {
            LightG l = c.lights[li];
            if (l.kind == 0u || l.kind == 1u) {
                if (idx == pick) { lp = l.a.xyz; break; }
                idx += 1u;
            }
        }
        float3 to_l = lp - o;
        float delta = dot(to_l, d);
        float d_sq = max(dot(to_l, to_l) - delta * delta, 1e-8f);
        float big_d = sqrt(d_sq);
        float ta = atan2(-delta, big_d);
        float tb = isfinite(t_geo) ? atan2(t_geo - delta, big_d) : (0.5f * PI_F);
        t = clamp(delta + big_d * tan(ta + u1 * (tb - ta)), min(1e-6f, t_cap), t_cap);
    }
    float p_exp = d_guide * exp(-d_guide * t) / c_exp;
    float pdf_t;
    if (n_fin == 0u) {
        pdf_t = p_exp;
    } else {
        float eq_sum = 0.0f;
        for (uint li = 0u; li < P.n_lights; li++) {
            LightG l = c.lights[li];
            if (l.kind == 0u || l.kind == 1u) {
                eq_sum += vol_eq_pdf(o, d, t_geo, l.a.xyz, t);
            }
        }
        pdf_t = 0.5f * p_exp + 0.5f * (eq_sum / float(n_fin));
    }
    if (!(pdf_t > 1e-12f)) return false;
    out_t = t;
    out_w = (sigma_t * exp(-sigma_t * t)) / pdf_t;
    return true;
}

inline void atomic_add_f32(device float *addr, float val) {
    if (val == 0.0f || !isfinite(val)) return;
    device atomic_uint *uaddr = (device atomic_uint *)addr;
    uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
    for (uint iter = 0u; iter < 64u; iter++) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// Returns false once the path has terminated (its result is in st.L / st.albedo / st.normal).
// Isotropic random walk. Sample the distance from a mixture of three
// exponentials. A boundary has mass T and an interior collision density
// sigma_t*T. In both cases divide by the full mixture, not the chosen channel.
inline float walk_uniform(thread uint &rng) {
    rng += 0x9e3779b9u;
    return to_unit(hash_u32(rng));
}

inline bool random_walk(thread const Accels &a, thread const Ctx &c, uint material,
                        float3 radius, float3 albedo, float3 n, float4 u, thread float3 &dir,
                        thread float3 &p, thread HitG &hit, thread float3 &weight,
                        uint rng, Sampler sequence) {
    float3 color = saturate(albedo);
    // Legacy isotropic radius convention and single-scattering albedo fit.
    float3 sigma = (4.f * PI_F) / max(radius, float3(1.e-6f));
    float3 alpha = clamp(mix(1.8260524f * pow(atan(5.112468f * color), float3(1.096861f)),
                              .4963102f * pow(atan(4.235009f * color), float3(2.40603f)),
                              sqrt(sqrt(color))), 0.f, .999999f);
    // Keep the walk's dimension allocation separate from lighting and
    // continuation. Its variable length must not perturb their sequence.
    bool qmc = c.P->limits.w && (c.P->guide_mode&128u);
    bool dwivedi = c.P->limits.w && (c.P->guide_mode&512u);
    sequence.pixel_seed=hash_u32(sequence.pixel_seed^0x14b92351u);
    float beta=0.f, integral=0.f;
    if(dwivedi) {
        float amax=max(maxc(alpha),1.e-5f);
        // Reciprocal diffusion length. Limit the proposal's pole only,
        // never the actual phase function or transmittance.
        beta=clamp(sqrt(saturate(1.f-pow(amax,2.44294f-.0215813f*amax+.578637f/amax))),.002f,.999f);
        integral=log((1.f+beta)/(1.f-beta));
    }
    float stretch=1.f;
    bool biased_direction=false;
    float3 origin = offset_ray(p,-n);
    uint entry = hit.tri;
    weight = float3(1);
    intersection_params flags;
    flags.assume_geometry_type(geometry_type::triangle);
    flags.force_opacity(forced_opacity::non_opaque);
    // The safety bound applies per invocation, independent of path depth.
    for(uint k=0; k<128u; ++k) {
        float3 w = weight * alpha;
        float total = w.x+w.y+w.z;
        if (!(total>0.f)) return false;
        w /= total;
        float4 stratified = qmc ? next4(sequence,c.sobol) : float4(0);
        float choose = k ? (qmc ? stratified.x : walk_uniform(rng)) : u.w;
        float rate = choose<w.x ? sigma.x : (choose<w.x+w.y ? sigma.y : sigma.z);
        float travel=qmc ? stratified.y : walk_uniform(rng);
        float distance = -log(1.f-travel) / (biased_direction ? rate*stretch : rate);
        // Most free flights have no intersection, or a valid nearest exit.
        // Use fixed-function traversal first. A tooth, nested surface or the
        // entry primitive can hide the real boundary, so retain the full
        // filtered traversal for these cases.
        ray segment(origin,dir,0.f,distance);
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        auto nearest=it.intersect(segment,a.opaque);
        bool exit = nearest.type==intersection_type::triangle;
        uint boundary = 0u;
        float2 uv = float2(0.f);
        float t = distance;
        if (exit) {
            boundary = c.prim_to_tri[nearest.primitive_id];
            if ((k || boundary!=entry) && c.tris[boundary].mat==material && dot(c.tris[boundary].gn.xyz,dir)>0.f) {
                t=nearest.distance;
                uv=nearest.triangle_barycentric_coord;
            } else {
                intersection_query<triangle_data> q;
                q.reset(segment,a.opaque,flags);
                while(q.next()) {
                    if(q.get_candidate_intersection_type()!=intersection_type::triangle) continue;
                    uint j = c.prim_to_tri[q.get_candidate_primitive_id()];
                    if ((k || j!=entry) && c.tris[j].mat==material && dot(c.tris[j].gn.xyz,dir)>0.f)
                        q.commit_triangle_intersection();
                }
                exit = q.get_committed_intersection_type()==intersection_type::triangle;
                if (exit) {
                    t=q.get_committed_distance();
                    boundary=c.prim_to_tri[q.get_committed_primitive_id()];
                    uv=q.get_committed_triangle_barycentric_coord();
                }
            }
        }
        float3 mass = exp(-t*sigma);
        if (!exit) mass *= sigma;
        float pdf = dot(w,mass);
        if (dwivedi && k>0u) {
            // Joint directional/distance balance MIS. The isotropic phase
            // cancels. Exits use survival mass, collisions use density.
            float3 alternative = exp((-t*stretch)*sigma);
            if(!exit) alternative*=sigma*stretch;
            float ratio=2.f*beta/(integral*stretch);
            pdf=.5f*(pdf+ratio*dot(w,alternative));
        }
        if (!(pdf>0.f)) return false;
        weight *= mass / pdf;
        if (exit) {
            hit.tri=boundary;
            hit.u=uv.x; hit.v=uv.y; hit.t=t;
            p=surface_point(c,origin,dir,t,hit.tri,uv.x,uv.y);
            return true;
        }
        weight *= alpha;
        // A fixed survival ceiling amplifies nearly conservative channels
        // exponentially. The walk already has a hard iteration bound.
        if (k>=3u) {
            float keep = min(maxc(weight),(!c.P->limits.w || (c.P->guide_mode&1024u)) ? .95f : 1.f);
            if (walk_uniform(rng)>=keep) return false;
            weight /= keep;
        }
        origin += t*dir;
        float latitude=qmc ? stratified.z : walk_uniform(rng);
        float phi=2.f*PI_F*(qmc ? stratified.w : walk_uniform(rng));
        float z=2.f*latitude-1.f;
        if(dwivedi){
            biased_direction=latitude<.5f;
            z=biased_direction ? (1.f-(1.f+beta)*exp(-2.f*latitude*integral))/beta : 4.f*latitude-3.f;
            z=clamp(z,-1.f,1.f);
            stretch=1.f-beta*z;
        }
        float r = sqrt(max(0.f,1.f-z*z));
        dir = float3(r*cos(phi),r*sin(phi),z);
        if(dwivedi) {
            float3 tx,ty;
            make_frame(n,tx,ty);
            dir=to_world(dir,tx,ty,n);
        }
    }
    return false;
}

// For round primitives, the BSDF accounts for travel across the fiber. Continue on
// the outgoing side of its circular cross section, also for shadow rays.
inline float3 fiber_origin(float3 center,float3 axis,float radius,float3 dir) {
    float3 radial=safe_normalize(dir-axis*dot(axis,dir));
    return center+radial*(radius*1.002f+1.e-7f);
}

inline float3 soft_light(float3 a, float3 b) {
    return a * (a + 2.f * b * (1.f - a));
}

inline float3 strand_color(device const float4 *rows, uint strand, float h) {
    float4 lo = rows[0], hi = rows[1];
    float x = saturate(h) * 256.f;
    uint i = min(255u, uint(x));
    float3 tint = mix(rows[2u+i].xyz, rows[3u+i].xyz, x - float(i));
    device const float4 *root = rows + 259u + 2u*strand;
    float3 mask = soft_light(mix(tint, root[0].xyz, lo.w), root[1].xyz);
    float3 base = mix(lo.xyz, hi.xyz, saturate(h));
    return mix(base, soft_light(base, mask), hi.w);
}

inline float layer_ior(float ior,float mu,float blend,float gain) {
    float eta=1.f/max(1.e-5f,1.f-blend);
    float level=gain*fresnel_dielectric(abs(mu),eta).x;
    float root=min(.99f,sqrt(2.f*level*f0_from_ior(ior)));
    return (1.f+root)/(1.f-root);
}

// Object-space bump offsets are taken in the compact differential frame
// at the hit. Camera right/up and projected screen-space rays cross
// different cell boundaries, especially at grazing angles.
inline float3 cell_gradient(thread const Ctx &c,uint slot,float3 p,float3 n,float3 ng,float scale,float4 field,float step) {
    if (step>1.e-8f) {
        float3 axis=cross(float3(1),ng);
        if (dot(axis,axis)<1.e-12f) axis=cross(float3(-1,1,1),ng);
        float3 x=safe_normalize(axis)*step, y=cross(ng,x);
        float3 rx=cross(y,n),ry=cross(n,x);
        float det=dot(x,rx);
        if (abs(det)>1.e-16f) {
            float hx=cell_f1(xform_point(c,slot,p+x)*scale).x-field.x;
            float hy=cell_f1(xform_point(c,slot,p+y)*scale).x-field.x;
            return (hx*rx+hy*ry)/det;
        }
    }
    float3 grad=xform_grad(c,slot,field.yzw*scale);
    return grad-n*dot(n,grad);
}

// Two UNORM16 fields, high byte first. Unpacking commutes with texture filtering.
inline float2 surface_heights(thread const Ctx &c,uint id,float2 uv) {
    float4 s=sample_image(c,id,uv);
    return (256.f*s.xz+s.yw)*(1.f/257.f);
}
inline float3 perturb_height(float3 n,float3 x,float3 y,float2 dh,float distance,float strength) {
    float3 u=cross(y,n),v=cross(n,x);
    float det=dot(x,u);
    if (abs(det)<1.e-16f) return n;
    float3 slope=dh.x*u+dh.y*v;
    float3 unit=safe_normalize(n-slope*(distance/det));
    return safe_normalize(mix(n,unit,strength));
}
inline float noise_height(device const float4 *data,float3 p) {
    float4 v=float4(p,1.f);
    float3 co=float3(dot(data[0],v),dot(data[1],v),dot(data[2],v));
    float4 f=data[3];
    return tex_noise_fac(co,f.x,f.y,f.z,f.w);
}
inline float3 noise_normal(device const float4 *data,float3 p,float3 n,float3 ng,float width) {
    if(width<=1.e-8f)return n;
    float3 axis=cross(float3(1),ng);
    if(dot(axis,axis)<1.e-12f)axis=cross(float3(-1,1,1),ng);
    float3 x=safe_normalize(axis)*width, y=cross(ng,x);
    float h=noise_height(data,p);
    float2 dh=float2(noise_height(data,p+x),noise_height(data,p+y))-h;
    return perturb_height(n,x,y,dh,data[4].y,data[4].x);
}
inline float3 height_normal(thread const Ctx &c,uint tri,float u,float v,float3 n,float3 ng,
                            float footprint,float4 params,bool backfacing,thread float3 &reference) {
    TriV g=c.triv[tri];
    float3 rx=cross(g.e2.xyz,ng),ry=cross(ng,g.e1.xyz);
    float det=dot(g.e1.xyz,rx);
    if(abs(det)<1.e-15f || footprint<=1.e-8f)return n;
    // Reconstruct the same isotropic surface differential from the ray cone
    // on each triangle. Solve for barycentric changes in world units.
    float3 axis=cross(float3(1),ng);
    if(dot(axis,axis)<1.e-12f)axis=cross(float3(-1,1,1),ng);
    float3 x=safe_normalize(axis)*footprint, y=cross(ng,x);
    TexTriG t=c.uvs[tri];
    float2 du=t.b.xy-t.a.xy,dv=t.c.xy-t.a.xy;
    float2 uv=t.a.xy+u*du+v*dv;
    float2 dx=(dot(rx,x)*du+dot(ry,x)*dv)/det;
    float2 dy=(dot(rx,y)*du+dot(ry,y)*dv)/det;
    uint id=c.texmats[c.tris[tri].mat].ids1.y;
    if (params.w == 4.f) {
        TexMatG tm = c.texmats[c.tris[tri].mat];
        float3 luma = float3(.2126f, .7152f, .0722f);
        float center = dot(tiled_color(c, tm, uv, params.z), luma);
        float2 h = float2(dot(tiled_color(c, tm, uv + dx, params.z), luma),
                          dot(tiled_color(c, tm, uv + dy, params.z), luma));
        return perturb_height(n, x, y, h - center, params.y, params.x);
    }
    // The automatic Displacement-to-Bump node uses width 0.1. A shader
    // Bump has its own width (1 for the supported graphs). Use the same
    // step in the finite difference and its denominator.
    const float width=.1f;
    float2 sx=uv+width*dx,sy=uv+width*dy;
    float gain=params.z*(n.x+n.y+n.z)/width;
    if(params.w==3.f) {
        // A Normal Map uses the mesh tangent frame. Automatic displacement
        // independently changes the surface used for BSDF shadow masking.
        // Decode the scalar before bilinear filtering, leaving XYZ linear.
        float4 center=sample_image(c,id,uv,true);
        float2 dh=float2(sample_image(c,id,sx,true).w,sample_image(c,id,sy,true).w)-center.w;
        reference=perturb_height(n,x,y,dh,gain,1.f);
        float3 local=center.xyz*2.f-1.f;
        local.xy*=params.x;
        local.z=mix(1.f,local.z,saturate(params.x));
        float side=backfacing ? -1.f : 1.f;
        return side*tangent_normal(g,du,dv,side*n,local);
    }
    float2 a=surface_heights(c,id,uv);
    float2 b=surface_heights(c,id,uv+dx);
    float2 d=surface_heights(c,id,uv+dy);
    float2 heights=float2(b.x,d.x)-a.x;
    // A nested RGB mix can read Blue from the original sRGB base.
    // Filter the bytes on their own grid, then decode, then mix heights.
    if (params.w==5.f) {
        uint color=c.texmats[c.tris[tri].mat].ids0.x;
        float center=decode_byte_color(sample_image(c,color,uv).xyz).b;
        float2 other=float2(decode_byte_color(sample_image(c,color,uv+dx).xyz).b,
                            decode_byte_color(sample_image(c,color,uv+dy).xyz).b);
        heights=.5f*(heights+(other-center));
    }
    float3 displaced=n;
    if(params.w==1.f || params.w==5.f) {
        // Nested Bump is bypassed while Cycles builds the displacement
        // derivative. Its Normal-to-Value conversion sees the input normal.
        gain*=avg3(n);
    }
    if(gain!=0.f) {
        float2 dh=float2(surface_heights(c,id,sx).y,surface_heights(c,id,sy).y)-a.y;
        displaced=perturb_height(n,x,y,dh,gain,1.f);
    }
    // Automatic bump displacement changes the shading surface. Only
    // the additional BSDF bump should be masked against that surface.
    reference=displaced;
    return perturb_height(displaced,x,y,heights,params.y,params.x);
}

// Scene portals behind ray-selective panes can return different radiance
// for shadow and continuation rays. Keep their partition of unity fixed
// while improving the proposal. The NEE denominator remains the *actual*
// direction density. The same reference weight is used on escape.
inline float portal_mis_density(thread const Ctx &c,float3 p,float3 d) {
    uint n=c.P->n_sel;
    float probability=(c.P->mesh_entry>=0 && n>1u) ? .5f/float(n-1u) : 1.f/float(n);
    return probability*window_pdf(c,p,d,true);
}

inline float still_mis(constant Params &P,float a,float b,bool nee) {
    if(P.limits.w && (P.guide_mode&1u)) return nee || b<=0.f ? 1.f : 0.f;
    if(P.limits.w && (P.guide_mode&2u)) return a/max(a+b,1.e-30f);
    return power_heuristic(a,b);
}

inline bool path_step(thread const Accels &accel, thread const Ctx &c, thread PathState &st, thread Sampler &s, float4 incident=float4(0)) {
    if (st.guard >= 64) return false;
    st.guard += 1;
#ifdef NB_PATH_LOG
#define PATH_ROW(slot, value) if(c.path_log) c.path_log[(st.guard-1u)*20u+(slot)]=(value)
#else
#define PATH_ROW(slot, value)
#endif
    PATH_ROW(0,float4(st.o,float(st.guard)));
    PATH_ROW(1,float4(st.d,float(st.bounce)));
    PATH_ROW(2,float4(st.tp,st.mis_pdf));
    PATH_ROW(3,float4(st.L,st.mis_distance));
    constant Params &P = *c.P;
    uint transparent_limit=P.transparency.y ? P.transparency.x : P.transport.transparent;
    uint remaining=transparent_limit-min(transparent_limit,st.n_transp);
    float3 o = st.o, d = st.d;
    {
        uint incoming_skip = st.skip_tri;
        HitG h = beauty_hit(accel, c, o, d, incoming_skip);
        bool fiber=false;
        uint seg=0;
        if ((FC_PATH_FEATURES & 2u) && P.curves.x) {
            // The hair branch uses a valid dummy triangle slot for masked reads.
            fiber = curve_hit(accel, c, o, d, h.hit ? h.t : INFINITY, h, seg);
        }
        st.skip_tri = 0xffffffffu;
        // Cycles path_state_ao_bounce excludes transmission and the first
        // glossy reflection. The terminal segment may still see emission,
        // alpha transparency or the world. Its tmax applies to lamps too.
        uint ao_depth = st.bounce - st.n_trans - uint(st.n_gloss > 0u);
        bool ao_ray = P.fast_gi.x > 0.f && ao_depth >= uint(P.fast_gi.x);
        // Cycles advances tmin at a transparent hit without changing the
        // ray origin. Here a skipped pane moves o, so it must consume the
        // distance already traveled since the last scattering event.
        float ray_end = ao_ray && P.fast_gi.y > 0.f
                      ? max(0.f, P.fast_gi.y - st.mis_distance) : INFINITY;
        if (ao_ray) {
            st.terminate_next=true;
            if(h.hit && h.t>ray_end) h.hit=false;
        }
        float t_geo = h.hit ? h.t : ray_end;
        bool cards=finite_sky(c);
        bool card_hit=false;
        if(cards) {
            float t=sky_distance(c,o,d,st.camera_ray ? 2u : 1u);
            if (t<t_geo) { t_geo=t; h.hit=false; card_hit=true; }
        }

        float3 sigma_t = FC_HAS_VOLUME ? (P.fog_color_density.xyz * P.fog_color_density.w) : float3(0.0f);
        bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.0f);

        if (!st.camera_ray) {
            for (uint li = 0; li < emitter_end(P); li++) {
                LightG l = c.lights[li];
                if ((l.has_spot&4u) || (P.limits.w && (P.guide_mode&16u)) ||
                    !lamp_visible_at(c,li,st.bounce-1u)) continue;
                float t;
                AnalyticHit hit;
                if (l.kind != 0u) {
                    if (l.kind == 2u && !FC_LIGHTMIX && P.limits.w && li + 1u == P.group_count) continue;
                    if (!round_light_hit(l, o, d, o - d * st.mis_distance, t_geo, hit)) continue;
                } else if (area_intersect(l,o,d,t) && t < t_geo) {
                    float3 dummy;
                    float3 mis_o = o - d * st.mis_distance;
                    dummy = o + d * t;
                    float pdf_sa = area_density(l,mis_o,dummy);
                    hit = AnalyticHit{t, rect_radiance(l, t), pdf_sa};
                } else continue;
                float lp = hit.pdf * hit_selection(c,st.bounce,li,light_sel_pdf(c, (o - d * st.mis_distance), li,st.mis_n));
                float w = st.mis_pdf > 0.0f ? still_mis(P,st.mis_pdf,lp,false) : 1.0f;
                float3 clt = st.tp * hit.le * w;
                if (has_vol) {
                    clt *= fog_transmittance(sigma_t, hit.dist);
                }
                accumulate(c, l.group, st.L, clt, int(st.bounce) - 1);
                PATH_ROW(14,float4(clt,float(li+1u)));
                PATH_ROW(15,float4(hit.pdf,lp,w,hit.dist));
                if (st.aov_open) {
                    st.albedo += st.aov_tp * min(hit.le, float3(4.0f));
                    st.aov_open = false;
                }
            }
        }

        if (has_vol) {
            if (!st.terminate_next) {
                float u0 = next1(s);
                float u1 = next1(s);
                float4 u_light = next4(s, c.sobol);
                float t_vol; float3 vol_w;
                if (sample_vol_distance(c, o, d, t_geo, u0, u1, t_vol, vol_w)) {
                    float3 pv = o + d * t_vol;
                    LightSample ls;
                    if (sample_light(c, pv, u_light, ls, float3(0.f), s,false,GuideLobe{float3(0.f),1.f,0.f})) {
                        if (ls.pdf > 0.0f && isfinite(ls.dist) && !is_zero(ls.le) && lamp_visible_at(c,ls.emitter,st.bounce)) {
                            float3 tr_med = exp(-sigma_t * ls.dist);
                            if (maxc(tr_med) > 1e-6f) {
                                float vis = ls.unshadowed ? 1.f : shadow_tr(accel, c, pv, pv, ls.dir, ls.dist, 0xffffffffu, remaining);
                                if (vis > 0.0f) {
                                    float correction = flat_clamp(c,int(st.bounce)) ? ls.reference_ratio : 1.f;
                                    float ph = hg_phase(dot(d, ls.dir), P.fog_anisotropy);
                                    if (ls.mis && st.n_vol < P.transport.volume) ph *= power_heuristic(ls.pdf*correction, ph);
                                    accumulate(c, ls.group, st.L, st.tp * vol_w * tr_med * ls.le * (ph * vis / (ls.pdf*correction)), int(st.bounce), correction);
                                }
                            }
                        }
                    }
                    if (st.n_vol < P.transport.volume && continue_volume(s, fog_transmittance(sigma_t, t_geo),
                            vol_w, P.fog_anisotropy, st.tp, st.d, st.mis_pdf)) {
                        st.o = pv;
                        st.path_len += t_vol;
                        st.mis_distance = 0.f;
                        st.min_ray_pdf = min(st.min_ray_pdf, st.mis_pdf);
                        ++st.n_vol;
                        st.terminate_next = ++st.bounce > P.max_bounce;
                        st.diffuse_ray = false; st.camera_ray = false;
                        return true;
                    }
                }
            }
            float3 tr_geo = fog_transmittance(sigma_t, t_geo);
            if (maxc(tr_geo) <= 1e-8f) return false;
            st.tp *= tr_geo;
        }

        if (!h.hit) {
            float3 le = st.camera_ray && P.camera_bg.w > 0.0f ? P.camera_bg.xyz : env_eval(c, d);
            if (cards && !card_hit) le=float3(0);
            if (ao_ray && !card_hit) le *= P.ao_factor;
            if (st.camera_ray && (P.env_solid&3u)==3u) le=env_texture(c,d);
            if (FC_HAS_TEXTURE && st.camera_ray && c.texscene->bg.x!=0xffffffffu) {
                float k=max(dot(d,P.fwd.xyz),1e-6f);
                le=sample_image(c,c.texscene->bg.x,float2(.5f+.5f*dot(d,P.right.xyz)/(k*P.half_w),.5f-.5f*dot(d,P.up.xyz)/(k*P.half_h))).xyz;
            }
            float w = 1.0f;
            if (!st.camera_ray && st.mis_pdf > 0.0f && P.env_entry >= 0) {
                float3 last=o-d*st.mis_distance;
                // An AO-limited escape can see sky behind an opaque wall
                // that still blocks a full-length direct-light shadow ray.
                // Use the source partition for both techniques on this edge.
                bool source=P.fast_gi.z==10.f || (P.fast_gi.z==11.f && (!st.diffuse_ray || ao_ray));
                float density=source ? portal_mis_density(c,last,d)
                    : window_pdf(c,last,d)*hit_selection(c,st.bounce,uint(P.env_entry),light_sel_pdf(c,last,uint(P.env_entry),st.mis_n));
                w = still_mis(P,st.mis_pdf,density,false);
            }
            accumulate(c, 0u, st.L, st.tp * le * w, int(st.bounce) - 1);
            PATH_ROW(16,float4(st.L,w));
            PATH_ROW(17,float4(le,1.f));
            if (st.aov_open) st.albedo += st.aov_tp * min(le, float3(4.0f));
            return false;
        }

        TriG tri = c.tris[h.tri];
        device const MatG &m = c.mats[fiber?P.curves.y:tri.mat];
        float3 p = surface_point(c, o, d, h.t, h.tri, h.u, h.v);
        PATH_ROW(4,float4(p,float(h.tri+1u)));
        PATH_ROW(5,float4(tri.gn.xyz,float(tri.mat+1u)));
        bool paired = FC_HAS_TRANSMISSION && is_paired_hit(c,incoming_skip,h.tri,h.t,p);
        if (st.camera_ray) st.prim_depth = min(h.t, 65000.0f);
        st.path_len += h.t;
        st.footprint += h.t*st.ray_spread;
        float3 wi = -d;
        float3 gn = tri.gn.xyz;
        bool backfacing = dot(gn, wi) < 0.0f;
        float3 ng = backfacing ? -gn : gn;
        float wgt = 1.0f - h.u - h.v;
        float3 nraw = wgt * float3(tri.n0.xyz) + h.u * float3(tri.n1.xyz) + h.v * float3(tri.n2.xyz);
        float nl = length(nraw);
        float3 n = nl > 1e-7f ? nraw / nl : gn;

        float3 tangent=float3(0),center=p;
        float2 root=float2(0);
        float intercept=0.f, radius=0.f;
        if(fiber) {
            uint stride=P.curves.x, strand=seg/(stride-1u), point=seg+strand;
            device const float4 *cp=reinterpret_cast<device const float4 *>(c.triv+P.curves.z);
            device const float2 *uv=reinterpret_cast<device const float2 *>(cp+P.curves.w);
            float4 a=cp[point],b=cp[point+1u],v=mix(a,b,h.u);
            float3 derivative=b.xyz-a.xyz;
            if(m.color2.w>0.f) {
                // Metal intersects a cubic strip. Evaluate its center and
                // slope at the returned parameter for the fiber BSDF too.
                uint local=seg%(stride-1u);
                float4 prev=cp[point-uint(local>0u)];
                float4 next=cp[point+1u+uint(local+2u<stride)];
                float4 c1=.5f*(b-prev), c2=prev-2.5f*a+2.f*b-.5f*next;
                float4 c3=1.5f*(a-b)+.5f*(next-prev);
                v=a+h.u*(c1+h.u*(c2+h.u*c3));
                derivative=c1.xyz+h.u*(2.f*c2.xyz+3.f*h.u*c3.xyz);
            }
            center=v.xyz; radius=max(v.w,0.f);
            tangent=safe_normalize(derivative);
            p=o+d*h.t;
            if (m.color2.z>0.f) {
                // Flat intersections lie on a view-facing strip. Reconstruct the
                // signed offset on the equivalent cylinder, not a binary +/- normal.
                float3 side=safe_normalize(cross(tangent,wi));
                float h0=clamp(dot(p-center,side)/max(radius,1.e-10f),-.9999f,.9999f);
                n=ng=gn=h0*side+sqrt(1.f-h0*h0)*cross(side,tangent);
            } else n=ng=gn=safe_normalize(p-center);
            if(dot(tangent,tangent)<.99f || dot(n,n)<.99f) return false;
            backfacing=false;
            root=clamp(uv[strand],.006f,.994f);
            // The geometric parameter is local to the segment. Interpolate
            // the arclength attribute even on a cubic intersection.
            device const float *arc=reinterpret_cast<device const float *>(uv+P.curves.w/stride);
            intercept=mix(arc[point],arc[point+1u],h.u);
        }
        // The Light Path switch belongs to the incoming ray. Null events
        // preserve its diffuse bit, MIS distance and all scattering budgets.
        bool pane = (m.flags&131072u)!=0u;
        float4 angle=float4(0);
        if (m.flags&(131072u|262144u)) angle=facing_response(c,m,dot(wi,n));
        bool bypass=pane && st.diffuse_ray;
        if (FC_HAS_TRANSPARENT) {
            bool skip_pane = (m.flags & 16u) && !st.camera_ray && !st.glossy_ray;
            float transparency = skip_pane ? 1.f : texture_alpha(c,h.tri,h.u,h.v);
            if (bypass) transparency=1.f-angle.w;
            if (transparency > 0.0f) {
                float ua = next1(s);
                if (ua < transparency) {
                    if (bypass) st.tp*=m.color2.x;
                    // A surface invisible to the current ray is not a shader
                    // event. Count only real transparent bounces in new snapshots.
                    if (!skip_pane || !P.transparency.y) {
                        if (remaining == 0u) return false;
                        st.n_transp += 1;
                    }
                    st.mis_distance += h.t;
                    if (FC_HAS_TRANSMISSION && tri.gn.w>1.5f) {
                        TriV tv=c.triv[h.tri];
                        st.o=tv.v0.xyz+h.u*tv.e1.xyz+h.v*tv.e2.xyz;
                        st.skip_tri=h.tri|EXACT_SURFACE_BIT|SOURCE_ALPHA_BIT;
                    } else {st.o = p;st.skip_tri = h.tri;}
                    return true;
                }
            }
        }

        if (FC_HAS_TEXTURE && st.camera_ray && st.raster_depth<0.f && c.texscene->fog.w>0.f) st.raster_depth=st.path_len*dot(d,P.fwd.xyz);
        float3 smooth_n = n;
        float3 base = (m.flags&262144u) ? angle.xyz : m.base.xyz;
        float rough = m.base.w;
        if (m.proc != 0u) {
            float3 co = xform_point(c, tri.obj, p);
            if ((m.flags & 1u) != 0u && st.min_ray_pdf >= 1.0f) {
                float4 hg = eval_height_grad(m, co);
                graph_from_fac(m, hg.x, base, rough);
                float strength = m.p2.z, distance = m.p2.w;
                float3 gw = xform_grad(c, tri.obj, hg.yzw);
                float3 grad = gw - n * dot(gw, n);
                float3 nb = safe_normalize(n - grad * distance);
                n = safe_normalize(nb * strength + n * (1.0f - strength));
            } else {
                float hc = eval_height(m, co);
                graph_from_fac(m, hc, base, rough);
            }
        }
        float metal=m.p1.x;float3 emission=m.emis.xyz;bool unlit=false;
        if (fiber && (m.flags & (1u << 27))) {
            base *= strand_color(c.objinv + uint(m.pa), seg / (P.curves.x - 1u), intercept);
        } else if (fiber && FC_HAS_TEXTURE) {
            uint id=c.texmats[P.curves.y].ids0.x;
            float length_index=clamp(intercept*8.f-.5f,0.f,7.f);
            uint a=uint(length_index), b=min(a+1u,7u);
            float2 uv1=(root+float2(a%4u,a/4u))/float2(4,2);
            float2 uv2=(root+float2(b%4u,b/4u))/float2(4,2);
            base*=mix(sample_image(c,id,uv1).xyz,sample_image(c,id,uv2).xyz,fract(length_index));
        } else if(FC_HAS_TEXTURE && (m.flags&2097152u))box_surface(c,h.tri,p,backfacing,base,rough,metal,n);
        else if(FC_HAS_TEXTURE)sample_surface(c,h.tri,h.u,h.v,base,rough,metal,emission,n,unlit);
        if (FC_HAS_TEXTURE && (m.flags&1024u)) {
            TexTriG corners=c.uvs[h.tri];
            float shift=(1.f-h.u-h.v)*corners.a.z+h.u*corners.b.z+h.v*corners.c.z;
            // Base color may already include a constant closure weight.
            base += shift*min(base,m.base.xyz-base);
        }
        float coat_roughness=m.p2.x, surface_ior=m.p1.y;
        if (FC_HAS_TEXTURE && !fiber) {
            uint id = c.texmats[tri.mat].ids1.w >> 8u;
            if (id) {
                float spec = sample_map(c,id-1u,h.tri,h.u,h.v).x;
                float root = min(.99f,sqrt(2.f*spec*f0_from_ior(surface_ior)));
                surface_ior = (1.f+root)/(1.f-root);
            }
        }
        // The coat normal socket is independent of Principled Normal. A
        // procedural bump on the base alone leaves the coat smooth.
        float3 coat_n = (m.flags&4194304u) ? smooth_n : n;
        if (m.flags & 16384u) surface_ior=layer_ior(surface_ior,dot(wi,n),m.pscale,m.pa);
        if ((FC_PATH_FEATURES & 4u) && (m.flags & 128u)) {
            uint slot=uint(m.pa);
            float4 params=c.objinv[3u*slot+3u], curves=c.objinv[3u*slot+4u];
            float gain=c.objinv[3u*slot+5u].x;
            float4 f=cell_f1(xform_point(c,slot,p)*params.x);
            rough=f.x*curves.x+curves.y;
            coat_roughness=f.x*curves.z+curves.w;
            if(gain>0.f) surface_ior=layer_ior(surface_ior,dot(wi,n),params.w,gain);
            float3 grad=cell_gradient(c,slot,p,n,ng,params.x,f,st.footprint);
            float3 bumped=safe_normalize(n-params.z*grad);
            n=safe_normalize(mix(n,bumped,saturate(params.y)));
        }
        if (backfacing) n = -n;
        if (m.flags & 16777216u)
            n=noise_normal(c.objinv+uint(m.pscale),p,n,ng,st.footprint);
        if (FC_HAS_TEXTURE && (m.flags & 524288u)) {
            float3 reference=n;
            n=height_normal(c,h.tri,h.u,h.v,n,ng,st.footprint,c.objinv[uint(m.pscale)],backfacing,reference);
            coat_n=backfacing ? -reference : reference;
        }
        // Unresolved slope variance also broadens the specular lobe.
        if (m.flags & 64u) rough=min(1.f,pow(pow(rough,4.f)+1.f-m.pscale*m.pscale,.25f));

        float blur_pdf = (P.limits.w ? P.controls.z : P.transport.inv_blur) * st.min_ray_pdf;
        float blur = (NB_BLUR && (P.limits.w || P.transport.inv_blur > 0.f)) && blur_pdf < 1.0f ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

        Aov aov; aov.weighted=P.limits.w && !P.curves.x && !(P.guide_mode&64u);
        aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
        float3 sheen_n = n;
        PATH_ROW(6,float4(base,rough));
        PATH_ROW(7,float4(n,metal));
        if ((m.flags & (64u|256u)) == (64u|256u)) {
            // Keep the azimuth distribution of unresolved displacement in
            // the grazing sheen response. A single mean normal loses this.
            float3 t,b;
            make_frame(n,t,b);
            float phase = to_unit(hash_combine(s.pixel_seed, s.group));
            float angle = TAU_F * fract(phase + float(s.sample_index)*.618033989f);
            sheen_n = n*m.pscale + (t*cos(angle)+b*sin(angle))*sqrt(max(0.f,1.f-m.pscale*m.pscale));
        }
        float pair_mix = (m.flags & 65536u) ? m.color2.w : 0.f;
        // A metallic Mix Shader can have seven lobes. Sample one *whole*
        // closure before NEE and continuation so the same conditional PDF
        // is used on both paths. Selection probability cancels mix weight.
        // In particular the second coat must never cover the first metal.
        if (pair_mix>0.f && c.objinv[uint(m.pa)].w>0.f)
            pair_mix = next1(s)<pair_mix ? 1.f : 0.f;
        float reflection = bypass ? 1.f : (pane ? angle.w : 0.f);
        Closure cl = build_closure(P.transport.directional != 0, st.diffuse_ray ? P.transport.caustics : 3u, m, c.tab, base, rough, coat_roughness, surface_ior, n, ng, wi, backfacing, blur, st.aov_open, aov, metal, emission, unlit, sheen_n, backfacing ? -coat_n : coat_n,1.f-pair_mix-reflection);
        // Height fields carry their own reference. Cone-filtered maps
        // represent a distribution, not a single resolved tangent normal.
        if (FC_HAS_TEXTURE && cl.directional && !fiber && !(m.flags & (64u|524288u)) &&
            c.texmats[tri.mat].ids1.y!=0xffffffffu) {
            bound_mapped_lobes(cl, backfacing ? -smooth_n : smooth_n, !(m.flags & HARD_NORMAL_BOUNDARY));
        }
        if (reflection>0.f) {
            float alpha=m.color2.y*m.color2.y;
            float3 tint=angle.xyz*reflection;
            float3 axis=ensure_valid_specular_reflection(ng,wi,n);
            Lobe glossy=Lobe{K_METAL,max(alpha,blur),-1.f,avg3(tint),axis,angle.xyz,float3(reflection)};
            push_lobe(cl,glossy,tint,alpha,st.aov_open,aov);
        }
        if (pair_mix>0.f) {
            // 2 base lobes + 2 dielectric lobes + 1 optional clearcoat.
            // Weight the two closures before both MIS and guide evaluation.
            float4 params=c.objinv[uint(m.pa)];
            float ior2=layer_ior(m.p1.y,dot(wi,smooth_n),params.x,params.y);
            float3 sn2=backfacing ? -smooth_n : smooth_n;
            Closure second=build_closure(P.transport.directional != 0, st.diffuse_ray ? P.transport.caustics : 3u, m,c.tab,m.color2.xyz,m.p2.z,m.p2.x,ior2,sn2,ng,wi,backfacing,blur,st.aov_open,aov,params.w,float3(0),false,sn2,sn2,pair_mix,true,c.objinv[uint(m.pa)+1u],params.z);
            for(uint j=0;j<second.n && cl.n<MAX_LOBES;++j) {
                cl.lobes[cl.n++]=second.lobes[j];
                cl.sw_sum+=second.lobes[j].sw;
            }
        }

        if (fiber) {
            float random=1.f + m.color2.y * (2.f*curve_random(seg/(P.curves.x-1u))-1.f);
            float radial=clamp(m.color2.x*random,.04f,.95f);
            // Glossy filtering applies to the converted angular widths,
            // not to the pigment or the incoming material roughness.
            float v=max(blur,fiber_variance(clamp(rough*random,.04f,.95f)));
            float scale=max(blur,.62665707f*(radial*(.265f+1.194f*radial)+5.372f*pow(radial,22.f)));
            float3 k=log(clamp(base,.0001f,1.f))/fiber_scale(radial);
            cl.n=1; cl.sw_sum=scale; cl.emission=float3(0); cl.ng=ng;
            cl.lobes[0]=Lobe{K_FIBER,v,max(m.p1.y,1.01f),scale,tangent,n,k*k};
            if (st.aov_open) {
                // Chiang's closure normal is transverse, independent of the
                // sampled azimuth around a subpixel strand. Express it in camera space.
                float3 side=cross(tangent,wi);
                float3 y=safe_normalize(side);
                float h0=clamp(dot(n,y),-.9999f,.9999f);
                float F=fresnel_dielectric(length(side)*sqrt(1.f-h0*h0),cl.lobes[0].eta).x;
                aov.diff_alb=exp(k*fiber_scale(v))+F;
                aov.nsum=float3(dot(y,P.right.xyz),dot(y,P.up.xyz),dot(y,P.fwd.xyz));
                aov.sum_w=1.f; aov.nonspec_w=1.f;
            }
        }
        // Commit entry guides even when absorption or roulette kills the
        // walk. Its throughput must not affect the surface features.
        if (st.aov_open) {
            if (aov.weighted) {
                float inv = aov.sum_w>0.f ? 1.f/aov.sum_w : 0.f;
                float here = smoothstep(0.f,.5f,aov.nonspec_w*inv);
                float3 g = aov.nsum*inv;
                float3 view = float3(dot(g,P.right.xyz),dot(g,P.up.xyz),dot(g,P.fwd.xyz));
                st.normal += view*(avg3(st.aov_tp)*here);
                st.albedo += st.aov_tp*(aov.diff_alb*here+min(cl.emission,float3(4.f)));
                st.aov_tp *= aov.spec_alb*(1.f-here);
                st.aov_open = maxc(st.aov_tp)>1.e-4f;
            } else if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w || maxc(cl.emission) > 0.0f) {
                st.albedo = st.aov_tp * min(aov.diff_alb + cl.emission, float3(4.0f));
                st.normal = safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n);
                st.aov_open = false;
                if ((FC_PATH_FEATURES & 2u) && P.curves.x && !fiber) {
                    float3 g=st.normal;
                    st.normal=float3(dot(g,P.right.xyz),dot(g,P.up.xyz),dot(g,P.fwd.xyz));
                }
            } else {
                st.aov_tp *= aov.spec_alb;
            }
        }

        // Split the diffuse lobe after computing surface Fresnel and the
        // denoising guides. A walk exits at a new surface with its own NEE,
        // shadow test and indirect continuation. Coat/specular stay at entry.
        if ((FC_PATH_FEATURES & 1u) && (m.flags & 4u) && !backfacing && !st.terminate_next && cl.n
            && cl.lobes[cl.n-1u].kind==K_DIFFUSE) {
            Lobe diff = cl.lobes[cl.n-1u];
            float fraction = m.color2.w;
            float prob = saturate(fraction * diff.sw / cl.sw_sum);
            float4 u = next4(s,c.sobol);
            if (u.x<prob) {
                uint seed = hash_combine(s.pixel_seed,hash_combine(s.sample_index,s.group));
                float3 gain;
                bool refract_entry = (m.flags & 2048u) != 0u;
                float3 t,b,entry;
                if (refract_entry) {
                    // Principled legacy SSS uses the refracted visible-normal
                    // distribution. Surface Fresnel is already in diff.weight.
                    float3 axis = ensure_valid_specular_reflection(ng,wi,n);
                    float3 local_wi;
                    make_frame(axis,t,b);
                    local_wi = to_local(wi,t,b,axis);
                    if (local_wi.z<=0.f) return false;
                    float3 micro = to_world(sample_vndf(local_wi,ggx_alpha(rough*rough),u.y,u.z),t,b,axis);
                    entry = refract(-wi,micro,1.f/clamp(surface_ior,1.01f,3.8f));
                    if (dot(ng,entry)>=0.f) return false;
                } else {
                    make_frame(-ng,t,b);
                    entry = to_world(sample_cos_hemisphere(u.y,u.z),t,b,-ng);
                }
                if (!random_walk(accel,c,tri.mat,m.color2.xyz,base,ng,u,entry,p,h,gain,seed,s)) return false;
                tri = c.tris[h.tri];
                // As in Cycles the exiting segment is reversed before
                // shading. Its original direction is now the incoming Wi.
                n = ng = gn = tri.gn.xyz;
                wi = entry;
                if (refract_entry) {
                    float3 smooth = (1.f-h.u-h.v)*float3(tri.n0.xyz)+h.u*float3(tri.n1.xyz)+h.v*float3(tri.n2.xyz);
                    if (dot(smooth,ng)>1.e-6f) n=normalize(smooth);
                    if ((FC_PATH_FEATURES & 4u) && (m.flags&128u)) {
                        // The diffuse exit closure has its own bump shadow.
                        // Test the outgoing light against the exit smooth
                        // normal, independent of the incident triangle.
                        diff.eta=0.f;
                        diff.tint=n;
                        uint slot=uint(m.pa);
                        float4 params=c.objinv[3u*slot+3u];
                        float4 field=cell_f1(xform_point(c,slot,p)*params.x);
                        float3 grad=xform_grad(c,slot,field.yzw*params.x);
                        grad-=n*dot(n,grad);
                        n=safe_normalize(mix(n,safe_normalize(n-params.z*grad),saturate(params.y)));
                        n=ensure_valid_specular_reflection(ng,wi,n);
                    }
                }
                paired = false;
                st.tp *= gain * (fraction/prob) * diff.weight / max(base,float3(1.e-6f));
                diff.n = n; diff.weight=float3(1); diff.sw=1.f;
                cl.ng=ng; cl.n=1u; cl.sw_sum=1.f; cl.lobes[0]=diff;
                cl.emission=float3(0);
            } else {
                st.tp /= (1.f-prob);
                cl.sw_sum -= fraction*diff.sw;
                diff.weight *= 1.f-fraction; diff.sw *= 1.f-fraction;
                if(diff.sw>0.f) cl.lobes[cl.n-1u]=diff; else --cl.n;
            }
        }

        if(FC_HAS_RASTER && st.camera_ray && !is_zero(P.raster_lighting.xyz) && !unlit)
            accumulate(c, 0u, st.L, st.tp*P.raster_lighting.xyz*base*(1.f-metal)*(1.f-m.p1.z),int(st.bounce)-1);
        if (!is_zero(cl.emission) && (!FC_HAS_RASTER || (uint(P.raster_lighting.w)&1u)==0u || st.camera_ray)) {
            float w = 1.0f;
            if (!st.camera_ray && st.mis_pdf > 0.0f && P.mesh_entry >= 0) {
                uint mli = c.tri_to_mesh[h.tri];
                if (mli != 0xffffffffu) {
                    MeshL ml = c.meshl[mli];
                    float pm = ml.pm;
                    float cos_l = max(fabs(dot(gn, d)), 1e-6f);
                    float dist = h.t + st.mis_distance;
                    float lp = hit_selection(c,st.bounce,uint(P.mesh_entry),light_sel_pdf(c, o - d * st.mis_distance, uint(P.mesh_entry),st.mis_n)) * pm / ml.area * dist * dist / cos_l;
                    w = still_mis(P,st.mis_pdf,lp,false);
                }
            }
            accumulate(c, 1u, st.L, st.tp * cl.emission * w, int(st.bounce) - 1);
            PATH_ROW(16,float4(st.L,w));
            PATH_ROW(17,float4(cl.emission,2.f));
        }

        if (st.terminate_next) return false;

        if (st.bounce > ((P.limits.w && (P.guide_mode&8u)) ? 0 : 1) && !(P.limits.w && (P.guide_mode&32u)) &&
            !defer_glass_rr(P,cl,backfacing,st.n_trans)) {
            float prob = min(sqrt(maxc(st.tp)), 1.0f);
            if (prob <= 0.0f) return false;
            if (prob < 1.0f) {
                if (next1(s) >= prob) return false;
                st.tp *= 1.0f / prob;
            }
        }

        if (cl.n == 0) return false;
        PATH_ROW(8,float4(st.tp,cl.sw_sum));

        bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
        float4 u_light = next4(s, c.sobol);
        float4 u_bsdf = next4(s, c.sobol);

        // Two antithetic estimates of the same conditional integral.
        // Both retain the single-proposal PDF used on emitter hits.
        // A random walk has already selected a surface or a volume
        // branch. Estimate direct light twice conditionally at that vertex.
        // Neither MIS density includes the antithetic shift, and clamping
        // applies to each unscaled contribution before averaging.
        bool paired_nee = (P.fast_gi.z == 6.f && !st.camera_ray) ||
                          ((FC_PATH_FEATURES & 1u) && P.limits.w && st.camera_ray && (m.flags & 4u));
        uint sun = !FC_LIGHTMIX && P.limits.w ? P.group_count : 0u;
        bool split_sun = false;
        if (sun && !paired_nee && rough < .45f && blur < .18f) {
            LightG l = c.lights[sun-1u];
            // Decide before drawing either direction. Replace just the
            // disk part of the mixture by its own sample on sharp lobes.
            split_sun = l.d.y > 0.f && dot(reflect(-wi,n),l.a.xyz) > .94f;
        }
        for (uint k = 0; k < (paired_nee || split_sun ? 2u : 1u); ++k) {
            float4 draw = k ? fract(u_light + float4(.5f,.5f,.5f,.5f)) : u_light;
            LightSample ls;
            bool dedicated = split_sun && k == 1u;
            bool valid = dedicated ? sample_emitter(c,p,u_light,sun-1u,1.f,ls)
                                   : sample_light(c,p,draw,ls,n,s,st.camera_ray,GuideLobe{wi,rough,metal});
            if (valid && (dedicated || !split_sun || ls.emitter+1u != sun) && lamp_visible_at(c,ls.emitter,st.bounce)) {
                if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                    bool background=P.fast_gi.z>=10.f && int(ls.emitter)==P.env_entry;
                    // A diffuse sample spends exactly one AO bounce. Predict
                    // its terminal state before choosing a continuation lobe.
                    bool diffuse_ao=P.fast_gi.x>0.f && ao_depth+1u>=uint(P.fast_gi.x);
                    float diffuse=0.f;
                    float4 fe = eval_closure(cl, wi, ls.dir,0xffffffffu,
                                             background && P.fast_gi.z==11.f && !diffuse_ao ? &diffuse : nullptr);
                    if (!is_zero(fe.xyz)) {
                        float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                        if (fiber) so = m.color2.z > 0.f ? p : fiber_origin(center,tangent,radius,ls.dir);
                        float3 tr_med = has_vol ? fog_transmittance(sigma_t, ls.dist) : float3(1.0f);
                        if (maxc(tr_med) > 1e-6f) {
                            float vis = ls.unshadowed ? 1.f : shadow_tr(accel, c, p, so, ls.dir, ls.dist, h.tri, remaining,
                                                                          int(ls.emitter) == P.mesh_entry && !fiber);
                            if (vis > 0.0f) {
                                bool flat = flat_clamp(c,int(st.bounce));
                                float correction = flat ? ls.reference_ratio : 1.f;
                                float w=1.f;
                                if (ls.mis && !direct_only) {
                                    w=still_mis(P,ls.pdf*correction,fe.w,true);
                                    // Only nonterminal diffuse rays share the full
                                    // shadow visibility. The proposal in the estimator
                                    // denominator remains the actual draw density.
                                    if (background && diffuse<1.f)
                                        w=mix(still_mis(P,portal_mis_density(c,p,ls.dir),fe.w,true),w,diffuse);
                                }
                                accumulate(c, ls.group, st.L, st.tp * tr_med * fe.xyz * ls.le * (vis * w / (ls.pdf*correction)), int(st.bounce), correction*(paired_nee ? .5f : 1.f));
#ifdef NB_PATH_LOG
                                uint light_id=0u;float select_pdf=0.f;
                                if (dedicated) { light_id=sun-1u; select_pdf=1.f; }
                                else select_light(c,p,draw.x,light_id,select_pdf,n);
                                PATH_ROW(9,float4(float(light_id+1u),select_pdf,ls.pdf,fe.w));
                                PATH_ROW(10,float4(fe.xyz,vis));
                                PATH_ROW(11,float4(ls.le,w));
                                PATH_ROW(12,float4(st.L,ls.dist));
                                PATH_ROW(13,float4(ls.dir,ls.mis?1.f:0.f));
#endif
                            }
                        }
                    }
                }
            }
        }

        if (direct_only)return false;
        float3 wo, f; float pdf; uint label;
        float4 proposal = !NB_REF && st.camera_ray && incident.w<0.f ? incident : P.glass_guide;
        if (!sample_closure(c, cl, wi, u_bsdf, p, proposal, wo, f, pdf, label)) return false;
        st.tp *= f * (1.0f / pdf);
        // Complete the same direct integral on BSDF samples, once, at
        // this vertex. Shadow and card visibility use the same ray origins
        // and transparent budget as explicit sampling, including at depth limits.
        if (sun && lamp_visible_at(c,sun-1u,st.bounce)) {
            LightG l = c.lights[sun-1u];
            if (dot(wo,l.a.xyz) >= l.a.w) {
                float q = (split_sun ? 1.f : light_sel_pdf(c,p,sun-1u,n)) * l.d.x;
                float w = label == L_STRAIGHT ? 1.f : still_mis(P,pdf,q,false);
                float3 so = offset_ray(p,dot(ng,wo)>=0.f ? ng : -ng);
                if (fiber) so = m.color2.z > 0.f ? p : fiber_origin(center,tangent,radius,wo);
                float vis = (l.has_spot&2u) ? 1.f : shadow_tr(accel,c,p,so,wo,INFINITY,h.tri,remaining);
                float3 value = st.tp * l.le.xyz * (l.d.x * w * vis);
                accumulate(c,0u,st.L,value,int(st.bounce));
                PATH_ROW(14,float4(value,-float(sun)));
                PATH_ROW(15,float4(l.d.x,q,w,vis));
            }
        }
        PATH_ROW(18,float4(f,pdf));
        PATH_ROW(19,float4(wo,float(label+1u)));
#undef PATH_ROW
        if (maxc(st.tp) <= 0.0f || !isfinite(st.tp.x)) return false;
        st.bounce += 1;
        if (st.bounce > P.max_bounce) st.terminate_next = true;
        st.glossy_ray = label == L_GLOSSY || label == L_MIRROR;
        st.diffuse_ray = label == L_DIFFUSE;
        if (label == L_DIFFUSE) { st.n_diff += 1; if (st.n_diff > (P.limits.w ? P.limits.x : P.transport.diffuse)) st.terminate_next = true; }
        else if (label == L_GLOSSY || label == L_MIRROR) { st.n_gloss += 1; if (!NB_REF && st.n_gloss > (P.limits.w ? P.limits.y : P.transport.glossy)) st.terminate_next = true; }
        else { st.n_trans += 1; if (st.n_trans > (P.limits.w ? P.limits.z : P.transport.transmission)) st.terminate_next = true; }
        // Null surfaces do not change this normal. Reverse emitter PDFs
        // use the same orientation as the forward next-event proposal.
        st.mis_n=n;
        st.mis_pdf = (label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR) ? 0.f : pdf;
        st.mis_distance = 0.0f;
        if (label != L_STRAIGHT && label != L_REFRACT && label != L_MIRROR) st.min_ray_pdf = min(st.min_ray_pdf, pdf);
        st.diffuse_ray = label == L_DIFFUSE;
        st.camera_ray = false;
        // At edges keep the existing numerical offset to avoid hitting a
        // neighboring triangle of the same surface due to rounding.
        if (fiber) {
            st.o = m.color2.z > 0.f ? p : fiber_origin(center,tangent,radius,wo);
            st.skip_tri=0xffffffffu;
        } else if (FC_HAS_TRANSMISSION && ((m.p1.z > WEIGHT_CUTOFF && tri.gn.w>0.5f) || paired) && h.tri < SURFACE_TRI_MASK &&
            min(1.0f - h.u - h.v, min(h.u, h.v)) > 2e-7f) {
            TriV tv = c.triv[h.tri];
            st.o = tv.v0.xyz + h.u * tv.e1.xyz + h.v * tv.e2.xyz;
            st.skip_tri = h.tri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & (2u|8192u|131072u|SHADOW_RAMP))) ? SOURCE_ALPHA_BIT : 0u);
        } else {
            st.o = offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
            st.skip_tri = departure_id(P, h.tri);
        }
        st.d = wo;
    }
    return true;
}

inline float filter_offset(device const float *t, constant Params &P, float u) {
    if (P.limits.w) t += 1024u * uint(P.fast_gi.w);
    float x = u * 1023.0f;
    uint i = min(uint(x), 1022u);
    float f = x - float(i);
    return t[i] * (1.0f - f) + t[i + 1] * f;
}

// The auxiliary pass runs after color accumulation and before denoising, only
// for scenes with near-delta glass or mirrors. Keep the main kernels lean and
// leave direct non-specular guide pixels, sample counts and depth untouched.
kernel void ideal_guides(constant Params &P [[buffer(0)]],
                         device const TriG *tris [[buffer(1)]],
                         device const MatG *mats [[buffer(2)]],
                         device const float4 *objinv [[buffer(3)]],
                         device const float4 *env_px [[buffer(4)]],
                         device const float *tab [[buffer(5)]],
                         constant const float4 *guide_random [[buffer(6)]],
                         device const float *ftab [[buffer(7)]],
                         device const uint *prim_to_tri [[buffer(8)]],
                         primitive_acceleration_structure accel [[buffer(9)]],
                         primitive_acceleration_structure taccel [[buffer(10)]],
                         device float4 *acc_a [[buffer(11)]],
                         device float4 *acc_n [[buffer(12)]],
                         device const TriV *triv [[buffer(13)]],
                         device const uint *partners [[buffer(14)]],
                         constant LightG *lights [[buffer(15)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height) return;
    Ctx c;
    c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv;
    c.lights = lights; c.partners = partners;
    c.env_px = env_px; c.tab = tab; c.ftab = ftab; c.prim_to_tri = prim_to_tri;
    Accels A; A.opaque = accel; A.transp = taccel;
    uint idx = gid.y * P.width + gid.x;
    uint2 fp = film_px(P, gid);
    float W = film_size(P).x, H = film_size(P).y;
    float sx = (2.0f * (float(fp.x) + 0.5f) / W - 1.0f) * P.half_w + P.right.w;
    float sy = (1.0f - 2.0f * (float(fp.y) + 0.5f) / H) * P.half_h + P.up.w;
    float3 o = P.eye.xyz;
    float3 d = safe_normalize(P.fwd.xyz + P.right.xyz * sx + P.up.xyz * sy);
    HitG center = closest_hit_fast(A, c, clip_primary(P,o,d), d, 0xffffffffu);
    if (!center.hit || !wants_ideal_guide(mats[tris[center.tri].mat])) return;
    float3 sa = float3(0), sn = float3(0);
    // High-alpha blended interfaces are mostly straight-through. Keep the
    // full coherent guide sequence for physical glass and opaque mirrors.
    uint count = P.sample_count;
    float4 pix_shift = fract(float4(
        float(fp.x) * 0.754877666f + float(fp.y) * 0.569840291f,
        float(fp.x) * 0.618033989f + float(fp.y) * 0.381966011f,
        float(fp.x) * 0.324717957f + float(fp.y) * 0.220744085f,
        float(fp.x) * 0.465571232f + float(fp.y) * 0.682327804f));
    for (uint si = 0u; si < count; ++si) {
        // Coherent low-discrepancy camera filter/lens samples also prevent
        // tiny subpixel jitter from becoming spurious high-frequency guide noise.
        constant const float4 *random = guide_random + si * 34u;
        float4 uc = random[0];
        float fx = float(fp.x) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
        float fy = float(fp.y) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
        sx = (2.0f * fx / W - 1.0f) * P.half_w + P.right.w;
        sy = (1.0f - 2.0f * fy / H) * P.half_h + P.up.w;
        float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
        if (P.has_cam_motion != 0u) {
            float rt = random[1].x;
            eye = mix(eye, P.eye1.xyz, rt);
            fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
            right = safe_normalize(mix(right, P.right1.xyz, rt));
            up = safe_normalize(cross(right, fwd));
        }
        d = safe_normalize(fwd + right * sx + up * sy);
        o = eye;
        if (P.aperture > 0.0f) {
            float2 dd = sample_disk(uc.z, uc.w);
            float3 lens = right * (dd.x * P.aperture) + up * (dd.y * P.aperture);
            float ft = P.focus / max(dot(d, fwd), 1e-6f);
            float3 pf = eye + d * ft;
            o = eye + lens;
            d = safe_normalize(pf - o);
        }
        o = clip_primary(P,o,d);
        HitG hit = guide_hit(A, c, o, d, 0xffffffffu);
        float3 alb, nrm;
        specular_guide(A, c, o, d, hit, alb, nrm);
        sa += alb; sn += nrm;
    }
    float scale = acc_a[idx].w / float(count);
    acc_a[idx].xyz = sa * scale;
    acc_n[idx].xyz = sn * scale;
}

// Build a compact GPU queue of pixels whose pinhole first hit is an ideal guide material.
// Dispatched as 2D 8x8 tiles so compacted neighboring pixels stay spatially coherent.
kernel void mark_ideal_guides(constant Params &P [[buffer(0)]],
                              device const TriG *tris [[buffer(1)]],
                              device const MatG *mats [[buffer(2)]],
                              device const uint *prim_to_tri [[buffer(3)]],
                              primitive_acceleration_structure accel [[buffer(4)]],
                              primitive_acceleration_structure taccel [[buffer(5)]],
                              device uint *queue [[buffer(6)]],
                              device atomic_uint *count [[buffer(7)]],
                              uint2 gid [[thread_position_in_grid]]) {
    bool active = false;
    uint idx = 0u;
    if (gid.x < P.width && gid.y < P.height) {
        idx = gid.y * P.width + gid.x;
        Ctx c; c.P = &P; c.tris = tris; c.mats = mats; c.prim_to_tri = prim_to_tri;
        Accels A; A.opaque = accel; A.transp = taccel;
        uint2 fp = film_px(P, gid);
        float sx = (2.0f * (float(fp.x) + 0.5f) / film_size(P).x - 1.0f) * P.half_w + P.right.w;
        float sy = (1.0f - 2.0f * (float(fp.y) + 0.5f) / film_size(P).y) * P.half_h + P.up.w;
        float3 d = safe_normalize(P.fwd.xyz + P.right.xyz * sx + P.up.xyz * sy);
        HitG hit = closest_hit_fast(A,c,clip_primary(P,P.eye.xyz,d),d,0xffffffffu);
        if (hit.hit && wants_ideal_guide(mats[tris[hit.tri].mat])) {
            active = true;
            if (P.guide_mode == 0u && mats[tris[hit.tri].mat].p2.y >= 0.5f) idx |= 0x80000000u;
        }
    }
    uint n = active ? 1u : 0u;
    uint prefix = simd_prefix_exclusive_sum(n);
    uint total = simd_sum(n), base = 0u;
    if (simd_is_first() && total) base = atomic_fetch_add_explicit(count, total, memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (active) queue[base + prefix] = idx;
}
kernel void prep_ideal_guides(device uint *ctrl [[buffer(0)]], constant uint &lanes [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) { uint pixels=128u/lanes; ctrl[1] = (ctrl[0] + pixels - 1u) / pixels; ctrl[2] = 1u; ctrl[3] = 1u; }
}
kernel void compact_ideal_guides(constant Params &P [[buffer(0)]],
                         device const TriG *tris [[buffer(1)]],
                         device const MatG *mats [[buffer(2)]],
                         device const float4 *objinv [[buffer(3)]],
                         device const float4 *env_px [[buffer(4)]],
                         device const float *tab [[buffer(5)]],
                         constant const float4 *guide_random [[buffer(6)]],
                         device const float *ftab [[buffer(7)]],
                         device const uint *prim_to_tri [[buffer(8)]],
                         primitive_acceleration_structure accel [[buffer(9)]],
                         primitive_acceleration_structure taccel [[buffer(10)]],
                         device float4 *acc_a [[buffer(11)]],
                         device float4 *acc_n [[buffer(12)]],
                         device const uint *queue [[buffer(13)]],
                         device const uint *ctrl [[buffer(14)]],
                         constant uint &lanes [[buffer(15)]],
                         device const TriV *triv [[buffer(16)]],
                         device const uint *partners [[buffer(17)]],
                         constant LightG *lights [[buffer(18)]],
                         uint tid [[thread_position_in_grid]]) {
    uint lane = lanes == 1u ? 0u : (tid % lanes);
    uint qi = lanes == 1u ? tid : (tid / lanes);
    if (qi >= ctrl[0]) return;
    uint packed = queue[qi];
    uint idx = packed & 0x7fffffffu;
    uint count = P.sample_count;
    uint2 gid = film_px(P, uint2(idx % P.width, idx / P.width));
    float4 pix_shift = fract(float4(
        float(gid.x) * 0.754877666f + float(gid.y) * 0.569840291f,
        float(gid.x) * 0.618033989f + float(gid.y) * 0.381966011f,
        float(gid.x) * 0.324717957f + float(gid.y) * 0.220744085f,
        float(gid.x) * 0.465571232f + float(gid.y) * 0.682327804f));
    Ctx c;
    c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv;
    c.lights = lights; c.partners = partners;
    c.env_px = env_px; c.tab = tab; c.ftab = ftab; c.prim_to_tri = prim_to_tri;
    Accels A; A.opaque = accel; A.transp = taccel;
    float W = film_size(P).x, H = film_size(P).y;
    float sx, sy;
    float3 o, d;
    float3 sa = float3(0), sn = float3(0);
    for (uint si = lane; si < count; si += lanes) {
        // Coherent low-discrepancy camera filter/lens samples also prevent
        // tiny subpixel jitter from becoming spurious high-frequency guide noise.
        constant const float4 *random = guide_random + si * 34u;
        float4 uc = random[0];
        float fx = float(gid.x) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
        float fy = float(gid.y) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
        sx = (2.0f * fx / W - 1.0f) * P.half_w + P.right.w;
        sy = (1.0f - 2.0f * fy / H) * P.half_h + P.up.w;
        float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
        if (P.has_cam_motion != 0u) {
            float rt = random[1].x;
            eye = mix(eye, P.eye1.xyz, rt);
            fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
            right = safe_normalize(mix(right, P.right1.xyz, rt));
            up = safe_normalize(cross(right, fwd));
        }
        d = safe_normalize(fwd + right * sx + up * sy);
        o = eye;
        if (P.aperture > 0.0f) {
            float2 dd = sample_disk(uc.z, uc.w);
            float3 lens = right * (dd.x * P.aperture) + up * (dd.y * P.aperture);
            float ft = P.focus / max(dot(d, fwd), 1e-6f);
            float3 pf = eye + d * ft;
            o = eye + lens;
            d = safe_normalize(pf - o);
        }
        o = clip_primary(P,o,d);
        HitG hit = guide_hit(A, c, o, d, 0xffffffffu);
        float3 alb, nrm;
        specular_guide(A, c, o, d, hit, alb, nrm);
        sa += alb; sn += nrm;
    }
    for(uint delta=lanes/2u;delta>0;delta/=2u){
        sa += float3(simd_shuffle_xor(sa.x,delta),simd_shuffle_xor(sa.y,delta),simd_shuffle_xor(sa.z,delta));
        sn += float3(simd_shuffle_xor(sn.x,delta),simd_shuffle_xor(sn.y,delta),simd_shuffle_xor(sn.z,delta));
    }
    if (lane == 0u) {
        float scale = acc_a[idx].w / float(count);
        acc_a[idx].xyz = sa * scale;
        acc_n[idx].xyz = sn * scale;
    }
}

// Post-Pass-1 temporal radiance reuse: casts a center primary ray to record
// surface hits, reprojects previous-frame radiance via 4-tap geometry-aware
// bilinear lookup, validates against the 3x3 current-frame spatial neighborhood
// (catching moving shadows on frame 1), blends ONLY radiance (keeping acc_a and
// acc_n 100% current-frame), and compacts rejected/glass/disoccluded pixels into
// refine_q for coherent Pass-3 refinement.
struct HistoryHit { float depth; uint tri; float u, v; };

// Moving transparent objects can cast caustics, affect shadow rays or appear
// in reflections outside their bounds. Use history only to validate the
// current sample prefix. No previous RGB enters the resulting accumulator.
// Reject specular receivers, disocclusions and geometric boundaries even
// if their pilot samples happen to agree with the previous frame.
inline bool glass_prefix_stable(constant Params &P, constant Params &Q,
                                device const TriG *tris, device const TriV *triv,
                                device const TriV *old_triv, device const MatG *mats,
                                device const HistoryHit *old_hits, device const float4 *old_hist_c,
                                device const float4 *acc_c, device const float4 *acc_a,
                                device const float4 *acc_n, constant float4 *guards, uint count,
                                uint idx, HitG h, float3 d, float3 avg, float n) {
    uint px = idx % P.width, py = idx / P.width;
    if (px == 0u || py == 0u || px + 1u >= P.width || py + 1u >= P.height) return false;
    float2 uv = float2(px, py) + 0.5f;
    for (uint i = 0u; i < count; ++i) {
        float4 r = guards[i];
        if (all(uv >= r.xy) && all(uv <= r.zw)) return false;
    }
    float3 to = d;
    if (h.hit) {
        device const MatG &m = mats[tris[h.tri].mat];
        if (m.p1.z > 1.e-5f || m.p2.y > 0.f || m.p1.x > 0.25f || m.base.w < 0.35f ||
            m.p1.w > 0.f || !is_zero(m.emis.xyz) || m.proc != 0u) return false;
        TriV t = triv[h.tri], ot = old_triv[h.tri];
        float3 p = t.v0.xyz + h.u * t.e1.xyz + h.v * t.e2.xyz;
        float3 op = ot.v0.xyz + h.u * ot.e1.xyz + h.v * ot.e2.xyz;
        if (dot(p - op, p - op) > 1.e-10f) return false;
        to = op - Q.eye.xyz;
    }
    float z = dot(to, Q.fwd.xyz);
    if (z <= 1.e-5f) return false;
    float2 screen = float2(0.5f + 0.5f * dot(to, Q.right.xyz) / (z * Q.half_w),
                           0.5f - 0.5f * dot(to, Q.up.xyz) / (z * Q.half_h)) * float2(Q.width, Q.height);
    if (!all(screen >= 0.f) || !all(screen < float2(Q.width, Q.height))) return false;
    uint pi = uint(screen.y) * Q.width + uint(screen.x);
    HistoryHit ph = old_hits[pi];
    if (ph.tri != (h.hit ? h.tri : 0xffffffffu)) return false;
    if (h.hit) {
        float pd = length(to);
        if (fabs(ph.depth - pd) > max(0.005f, 0.015f * pd)) return false;
    }
    float4 prev = old_hist_c[pi];
    if (prev.w < 1.f || !all(isfinite(prev))) return false;
    float y = dot(avg, float3(0.2126f, 0.7152f, 0.0722f));
    float variance = max(0.f, acc_c[idx].w / n - y * y);
    float tol = 0.003f + 0.25f * y;
    if (variance > n * tol * tol || maxc(abs(prev.xyz - avg)) > 2.0f * tol) return false;
    // The full guarded pass only reads acc_c, so neighbours still have the
    // same pilot sample count until the separate refinement dispatch.
    float3 a = acc_a[idx].xyz / n;
    float4 guide = acc_n[idx] / n;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint j = uint(int(py) + dy) * P.width + uint(int(px) + dx);
            float4 g = acc_n[j] / n;
            if (abs(g.w - guide.w) > max(0.02f, 0.03f * guide.w) ||
                maxc(abs(g.xyz - guide.xyz)) > 0.15f ||
                maxc(abs(acc_a[j].xyz / n - a)) > 0.025f ||
                maxc(abs(acc_c[j].xyz / n - avg)) > 3.0f * tol) return false;
        }
    }
    return true;
}

kernel void history_init_ctrl(device uint *ctrl [[buffer(0)]], constant uint &grid_y [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        ctrl[0] = 0u;
        ctrl[4] = 0u;
        ctrl[5] = max(grid_y, 1u);
        ctrl[6] = 1u;
    }
}

kernel void history_merge(constant Params &P [[buffer(0)]], constant Params &Q [[buffer(1)]],
    device const TriG *tris [[buffer(2)]], device const TriV *triv [[buffer(3)]], device const TriV *old_triv [[buffer(4)]],
    device const MatG *mats [[buffer(5)]], device const uint *p2t [[buffer(6)]],
    primitive_acceleration_structure accel [[buffer(7)]], primitive_acceleration_structure taccel [[buffer(8)]],
    device const HistoryHit *old_hits [[buffer(9)]], device HistoryHit *hits [[buffer(10)]],
    device const float4 *old_hist_c [[buffer(11)]], device float4 *hist_c [[buffer(12)]],
    device const float4 *acc_c [[buffer(13)]], device const float4 *acc_a [[buffer(14)]], device const float4 *acc_n [[buffer(15)]],
    device uint *refine_q [[buffer(16)]], device atomic_uint *refine_ctrl [[buffer(17)]],
    constant uint4 &config [[buffer(18)]], constant uint4 &config2 [[buffer(19)]],
    constant float4 *guards [[buffer(20)]],
    uint idx [[thread_position_in_grid]]) {
    uint npx = P.width * P.height;
    bool need_refine = false;
    bool glass_px = false;
    if (idx < npx) {
        Ctx c; c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.prim_to_tri = p2t;
        Accels A; A.opaque = accel; A.transp = taccel;
        uint px = idx % P.width, py = idx / P.width;
        float sx = (2.f * (float(px) + 0.5f) / float(P.width) - 1.f) * P.half_w + P.right.w;
        float sy = (1.f - 2.f * (float(py) + 0.5f) / float(P.height)) * P.half_h + P.up.w;
        float3 d = safe_normalize(P.fwd.xyz + P.right.xyz * sx + P.up.xyz * sy);
        HitG h = closest_hit_fast(A, c, P.eye.xyz, d, 0xffffffffu);
        if (h.hit) {
            device const MatG &gm = mats[tris[h.tri].mat];
            glass_px = (gm.p1.z > 0.001f || gm.p2.y > 0.001f);
        }
        HistoryHit hh;
        hh.depth = h.hit ? h.t : 65000.f;
        hh.tri = h.hit ? h.tri : 0xffffffffu;
        hh.u = h.hit ? h.u : 0.f;
        hh.v = h.hit ? h.v : 0.f;
        hits[idx] = hh;

        float fresh_n = max(acc_a[idx].w, 1.f);
        float3 fresh_avg = acc_c[idx].xyz / fresh_n;
        if (config.x == 0u) {
            hist_c[idx] = float4(fresh_avg, fresh_n);
        } else if (config2.z != 0u) {
            hist_c[idx] = float4(fresh_avg, fresh_n);
            need_refine = !glass_prefix_stable(P, Q, tris, triv, old_triv, mats, old_hits, old_hist_c,
                acc_c, acc_a, acc_n, guards, config2.z, idx, h, d, fresh_avg, fresh_n);
        } else if (h.hit && (any(P.eye.xyz != Q.eye.xyz) || any(P.fwd.xyz != Q.fwd.xyz)) &&
                   mats[tris[h.tri].mat].base.w < .45f && is_zero(mats[tris[h.tri].mat].emis.xyz)) {
            // The edge and non-edge cases both reject history on these
            // view-dependent hits. Skip nine guide reads and reprojection.
            hist_c[idx] = float4(fresh_avg, fresh_n);
            need_refine = config.w != 0u;
        } else {
            // Single fused 3x3 neighborhood pass: detects depth/normal/silhouette edges AND
            // gathers same-surface radiance mean/std and albedo range in one memory pass.
            float4 an0 = acc_n[idx];
            float d0 = an0.w / fresh_n;
            float3 n0 = safe_normalize(an0.xyz);
            bool sky0 = (d0 > 60000.f);
            bool is_edge = false;
            float3 m1 = float3(0.f), m2 = float3(0.f);
            float3 amin = float3(1e9f), amax = float3(-1e9f);
            float cnt = 0.f;
            bool cam_moved_edge = any(P.eye.xyz != Q.eye.xyz) || any(P.fwd.xyz != Q.fwd.xyz);
            for (int dy = -1; dy <= 1; dy++) {
                int yy = int(py) + dy;
                if (yy < 0 || yy >= int(P.height)) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = int(px) + dx;
                    if (xx < 0 || xx >= int(P.width)) continue;
                    uint ni = uint(yy) * P.width + uint(xx);
                    float nn = max(acc_a[ni].w, 1.f);
                    float4 ann = acc_n[ni];
                    float dn = ann.w / nn;
                    bool skyn = (dn > 60000.f);
                    float3 nnrm = safe_normalize(ann.xyz);
                    if (sky0 != skyn || (!sky0 && (fabs(dn - d0) > max(0.08f, 0.12f * d0) || (!cam_moved_edge && dot(nnrm, n0) < 0.80f)))) {
                        is_edge = true;
                    }
                    if (!sky0 && !skyn && fabs(dn - d0) <= max(0.02f, 0.05f * d0) && dot(nnrm, n0) >= 0.85f) {
                        float3 cc = acc_c[ni].xyz / nn;
                        float3 aa = acc_a[ni].xyz / nn;
                        amin = min(amin, aa); amax = max(amax, aa);
                        m1 += cc; m2 += cc * cc; cnt += 1.f;
                    }
                }
            }
            if (is_edge) {
                hist_c[idx] = float4(fresh_avg, fresh_n);
                need_refine = (config.w != 0u);
            } else if (!h.hit) {
                float z = dot(d, Q.fwd.xyz);
                bool accepted = false;
                if (z > 1e-5f) {
                    float2 screen = float2(0.5f + 0.5f * dot(d, Q.right.xyz) / (z * Q.half_w),
                                           0.5f - 0.5f * dot(d, Q.up.xyz) / (z * Q.half_h)) * float2(Q.width, Q.height);
                    if (all(screen >= 0.5f) && all(screen < float2(Q.width, Q.height) - 0.5f)) {
                        uint pi = uint(screen.y) * Q.width + uint(screen.x);
                        if (old_hits[pi].tri == 0xffffffffu && old_hist_c[pi].w >= 1.f && all(isfinite(old_hist_c[pi]))) {
                            float3 oh = old_hist_c[pi].xyz;
                            if (maxc(abs(oh - fresh_avg)) <= 0.06f * max(maxc(fresh_avg), 0.05f)) {
                                float w = min(old_hist_c[pi].w, float(config.y));
                                float3 merged = (fresh_avg * fresh_n + oh * w) / (fresh_n + w);
                                hist_c[idx] = float4(merged, min(fresh_n + w, float(config.z)));
                                accepted = true;
                            }
                        }
                    }
                }
                if (!accepted) hist_c[idx] = float4(fresh_avg, fresh_n);
            } else {
                TriG tg = tris[h.tri];
                device const MatG &m = mats[tg.mat];
                if (!is_zero(m.emis.xyz)) {
                    hist_c[idx] = float4(fresh_avg, fresh_n);
                } else {
                    bool cam_moved = any(P.eye.xyz != Q.eye.xyz) || any(P.fwd.xyz != Q.fwd.xyz);
                    TriV t = triv[h.tri], ot = old_triv[h.tri];
                    float3 p = t.v0.xyz + h.u * t.e1.xyz + h.v * t.e2.xyz;
                    float3 op = ot.v0.xyz + h.u * ot.e1.xyz + h.v * ot.e2.xyz;
                    bool surf_moved = dot(p - op, p - op) > 1e-10f;
                    bool is_glass = (m.p1.z > 0.001f || m.p2.y > 0.001f);
                    bool is_glossy = (m.p1.x > 0.25f && m.base.w < 0.35f) || (m.base.w < 0.12f && m.p1.w > 0.5f);
                    float cz = dot(p - P.eye.xyz, P.fwd.xyz);
                    float blur = P.aperture * fabs(1.f - cz / max(P.focus, 1e-6f)) / (max(cz, 1e-6f) * P.half_h) * float(P.height) * 0.5f;
                    bool eligible = !is_glass && !surf_moved && !(cam_moved && (is_glossy || m.base.w < 0.45f)) && (blur <= 3.5f);

                    bool reprojected = false;
                    float3 hist_avg = float3(0.f);
                    float hist_n = 0.f;
                    if (eligible) {
                        float3 to = op - Q.eye.xyz;
                        float z = dot(to, Q.fwd.xyz);
                        if (z > 1e-5f) {
                            float2 screen = float2(0.5f + 0.5f * dot(to, Q.right.xyz) / (z * Q.half_w),
                                                   0.5f - 0.5f * dot(to, Q.up.xyz) / (z * Q.half_h)) * float2(Q.width, Q.height);
                            if (all(screen >= 0.5f) && all(screen < float2(Q.width, Q.height) - 0.5f)) {
                                float pd = length(to);
                                float2 uv = screen - 0.5f;
                                int x0 = int(floor(uv.x)), y0 = int(floor(uv.y));
                                float fx = uv.x - float(x0), fy = uv.y - float(y0);
                                float3 old_gn = safe_normalize(cross(ot.e1.xyz, ot.e2.xyz));
                                float3 sum_c = float3(0.f);
                                float sum_n = 0.f, sum_w = 0.f;
                                for (int dy = 0; dy <= 1; dy++) {
                                    int yy = clamp(y0 + dy, 0, int(Q.height) - 1);
                                    float wy = (dy == 0) ? (1.f - fy) : fy;
                                    for (int dx = 0; dx <= 1; dx++) {
                                        int xx = clamp(x0 + dx, 0, int(Q.width) - 1);
                                        float wx = (dx == 0) ? (1.f - fx) : fx;
                                        float bw = wx * wy;
                                        if (bw < 1e-4f) continue;
                                        uint pi = uint(yy) * Q.width + uint(xx);
                                        HistoryHit ph = old_hits[pi];
                                        if (ph.tri == 0xffffffffu) continue;
                                        if (tris[ph.tri].obj != tg.obj) continue;
                                        if (fabs(ph.depth - pd) > max(0.005f, 0.015f * pd)) continue;
                                        if (!cam_moved) {
                                            if (fabs(dot(tris[ph.tri].gn.xyz, tg.gn.xyz)) < 0.85f) continue;
                                        } else {
                                            TriV pot = old_triv[ph.tri];
                                            float3 pgn = safe_normalize(cross(pot.e1.xyz, pot.e2.xyz));
                                            if (fabs(dot(pgn, old_gn)) < 0.85f) continue;
                                        }
                                        float4 hc = old_hist_c[pi];
                                        if (hc.w < 1.f || !all(isfinite(hc))) continue;
                                        sum_c += hc.xyz * bw;
                                        sum_n += hc.w * bw;
                                        sum_w += bw;
                                    }
                                }
                                if (sum_w > 0.25f) {
                                    hist_avg = sum_c / sum_w;
                                    hist_n = sum_n / sum_w;
                                    reprojected = true;
                                }
                            }
                        }
                    }

                    bool accepted = false;
                    bool high_freq_tex = cam_moved && (maxc(amax - amin) > 0.03f);
                    if (reprojected && cnt >= 1.f && !high_freq_tex) {
                        m1 /= cnt;
                        float3 sig = sqrt(max(m2 / cnt - m1 * m1, float3(0.f)));
                        float3 diff = abs(hist_avg - m1);
                        float3 hard = 2.4f * sig + 0.05f * max(m1, float3(0.005f)) + 0.002f;
                        if (all(diff <= hard)) {
                            float3 lim = 1.35f * sig + 0.025f * max(m1, float3(0.005f)) + 0.001f;
                            float3 clamped = clamp(hist_avg, max(m1 - lim, float3(0.f)), m1 + lim);
                            float w = min(hist_n, float(config.y));
                            float3 merged = (fresh_avg * fresh_n + clamped * w) / (fresh_n + w);
                            hist_c[idx] = float4(merged, min(fresh_n + w, float(config.z)));
                            accepted = true;
                        }
                    }
                    if (!accepted) {
                        hist_c[idx] = float4(fresh_avg, fresh_n);
                        need_refine = (config.w != 0u);
                    }
                }
            }
        }
    }
    // Refine queue entry = pixel index | (refine sample count << 24): primary-visible transmissive pixels
    // (glass, contact rings seen through it) can get a different count than other rejected pixels.
    uint n_ref_px = min(glass_px ? config2.y : config2.x, 255u);
    if (n_ref_px == 0u) need_refine = false;
    uint lane = need_refine ? 1u : 0u;
    uint off = simd_prefix_exclusive_sum(lane);
    uint tot = simd_sum(lane);
    uint base = 0u;
    if (simd_is_first() && tot > 0u) {
        base = atomic_fetch_add_explicit(&refine_ctrl[0], tot, memory_order_relaxed);
        uint tgs = (base + tot + 63u) / 64u;
        if (tgs > atomic_load_explicit(&refine_ctrl[4], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&refine_ctrl[4], tgs, memory_order_relaxed);
        }
    }
    base = simd_broadcast_first(base);
    if (need_refine) {
        refine_q[base + off] = idx | (n_ref_px << 24);
    }
}

// All lanes must finish reading the 3x3 pilot neighborhood before any lane
// replaces a pilot value with reprojected radiance. Only an accepted history
// sample has more weight than the fresh prefix. Preserve rejected sums exactly.
kernel void history_apply(device const float4 *hist_c [[buffer(0)]],
                          device const float4 *acc_a [[buffer(1)]],
                          device float4 *acc_c [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    float fresh_n = max(acc_a[idx].w, 1.f);
    float4 history = hist_c[idx];
    if (history.w > fresh_n) acc_c[idx].xyz = history.xyz * fresh_n;
}

// Compact Pass-3 megakernel refinement parallelized across BOTH (pixel, sample)
// via indirect grid (tgs, refine_spp, 1) for full GPU core occupancy.
inline void atomic_add_f32_ref(device float *addr, float val) {
    if (val == 0.0f) return;
    device atomic_uint *u = (device atomic_uint *)addr;
    uint expected = atomic_load_explicit(u, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(u, &expected, desired, memory_order_relaxed, memory_order_relaxed)) break;
    }
}

kernel void render_refine(primitive_acceleration_structure accel [[buffer(0)]],
                          constant Params &P [[buffer(1)]],
                          device const TriG *tris [[buffer(2)]],
                          device const TriV *triv [[buffer(3)]],
                          device const MatG *mats [[buffer(4)]],
                          device const float4 *objinv [[buffer(5)]],
                          constant LightG *lights [[buffer(6)]],
                          device const float *sel_cdf [[buffer(7)]],
                          device const float *sel_pdf [[buffer(8)]],
                          device const MeshL *meshl [[buffer(9)]],
                          device const AliasEntry *mesh_alias [[buffer(10)]],
                          device const uint *tri_to_mesh [[buffer(11)]],
                          device const float4 *env_px [[buffer(12)]],
                          device const AliasEntry *env_alias [[buffer(13)]],
                          device const float *tab [[buffer(15)]],
                          constant uint *sobol_t [[buffer(16)]],
                          device const float *ftab [[buffer(17)]],
                          device const uint *prim_to_tri [[buffer(18)]],
                          primitive_acceleration_structure taccel [[buffer(19)]],
                          device float4 *acc_c [[buffer(20)]],
                          device float4 *acc_a [[buffer(21)]],
                          device float4 *acc_n [[buffer(22)]],
                          device const uint *refine_q [[buffer(23)]],
                          device const uint *refine_ctrl [[buffer(24)]],
                          device float4 *hist_c [[buffer(25)]],
                          device const uint *partners [[buffer(30)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint n_ref = refine_ctrl[0];
    // The indirect grid is (ceil(n_ref/64)*64, 8). Transpose
    // groups of eight samples so all contributions to a pixel live
    // in the same SIMD group. Padding only drops whole subgroups.
    bool packed8 = P.pad_g0 != 0u;
    uint tid = packed8 ? (gid.x >> 3) + gid.y * (((n_ref + 63u) >> 6) * 8u) : gid.x;
    uint k = packed8 ? (gid.x & 7u) : gid.y;
    if (tid >= n_ref || k >= P.sample_count) return;
    uint entry = refine_q[tid];
    uint idx = entry & 0xffffffu;
    if (k >= (entry >> 24)) return;
    uint px = idx % P.width, py = idx / P.width;
    Ctx c;
    c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv; c.lights = lights;
    c.sel_cdf = sel_cdf; c.sel_pdf = sel_pdf; c.meshl = meshl; c.mesh_alias = mesh_alias; c.tri_to_mesh = tri_to_mesh;
    c.env_px = env_px; c.env_alias = env_alias; c.tab = tab; c.sobol = sobol_t; c.ftab = ftab;
    c.prim_to_tri = prim_to_tri;
    c.partners = partners;
    Accels A;
    A.opaque = accel; A.transp = taccel;

    float W = float(P.width), H = float(P.height);
    float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
    uint si = P.sample_start + k + (P.guide_mode >> 16);
    Sampler s = sampler_new(px, py, P.seed, si);
    float4 uc = next4(s, sobol_t);
    float fx = float(px) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
    float fy = float(py) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
    float sx = (2.0f * fx / W - 1.0f) * P.half_w + P.right.w;
    float sy = (1.0f - 2.0f * fy / H) * P.half_h + P.up.w;
    float3 dir = safe_normalize(fwd + right * sx + up * sy);
    float3 o = eye, d = dir;
    if (P.aperture > 0.0f) {
        float2 dd = sample_disk(uc.z, uc.w);
        float3 lens = right * (dd.x * P.aperture) + up * (dd.y * P.aperture);
        float ft = P.focus / max(dot(dir, fwd), 1e-6f);
        float3 pf = eye + dir * ft;
        o = eye + lens;
        d = safe_normalize(pf - o);
    }
    PathState st;
    path_init(st,P,o,d,dir);
#ifdef NB_PATH_LOG
    c.path_log=nullptr;
#endif
    while (path_step(A, c, st, s)) {}
    float lum = 0.2126f * st.L.x + 0.7152f * st.L.y + 0.0722f * st.L.z;
    if (packed8) {
        float4 radiance = float4(st.L, lum * lum);
        float4 albedo = float4(st.albedo, 1.f);
        float4 normal = float4(st.normal, st.prim_depth);
        for (uint delta = 4; delta > 0; delta >>= 1) {
            radiance += simd_shuffle_xor(radiance, delta);
            albedo += simd_shuffle_xor(albedo, delta);
            normal += simd_shuffle_xor(normal, delta);
        }
        if (k == 0u) {
            // This is the sole writer for the pixel, so the final history
            // is known without another indirect dispatch and round trip.
            float4 sum = acc_c[idx] + radiance;
            float4 guide = acc_a[idx] + albedo;
            acc_c[idx] = sum;
            acc_a[idx] = guide;
            acc_n[idx] += normal;
            float total = max(guide.w, 1.f);
            hist_c[idx] = float4(sum.xyz / total, total);
        }
        return;
    }
    device float *pc = (device float *)&acc_c[idx];
    device float *pa = (device float *)&acc_a[idx];
    device float *pn = (device float *)&acc_n[idx];
    atomic_add_f32_ref(pc + 0, st.L.x);
    atomic_add_f32_ref(pc + 1, st.L.y);
    atomic_add_f32_ref(pc + 2, st.L.z);
    atomic_add_f32_ref(pc + 3, lum * lum);
    atomic_add_f32_ref(pa + 0, st.albedo.x);
    atomic_add_f32_ref(pa + 1, st.albedo.y);
    atomic_add_f32_ref(pa + 2, st.albedo.z);
    atomic_add_f32_ref(pa + 3, 1.0f);
    atomic_add_f32_ref(pn + 0, st.normal.x);
    atomic_add_f32_ref(pn + 1, st.normal.y);
    atomic_add_f32_ref(pn + 2, st.normal.z);
    atomic_add_f32_ref(pn + 3, st.prim_depth);
}

kernel void history_update_refined(device const float4 *acc_c [[buffer(0)]],
                                   device const float4 *acc_a [[buffer(1)]],
                                   device const uint *refine_q [[buffer(2)]],
                                   device const uint *refine_ctrl [[buffer(3)]],
                                   device float4 *hist_c [[buffer(4)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.y != 0u || gid.x >= refine_ctrl[0]) return;
    uint idx = refine_q[gid.x] & 0xffffffu;
    float tot_n = max(acc_a[idx].w, 1.0f);
    hist_c[idx] = float4(acc_c[idx].xyz / tot_n, tot_n);
}

kernel void render(primitive_acceleration_structure accel [[buffer(0)]],
                   constant Params &P [[buffer(1)]],
                   device const TriG *tris [[buffer(2)]],
                   device const TriV *triv [[buffer(3)]],
                   device const MatG *mats [[buffer(4)]],
                   device const float4 *objinv [[buffer(5)]],
                   constant LightG *lights [[buffer(6)]],
                   device const float *sel_cdf [[buffer(7)]],
                   device const float *sel_pdf [[buffer(8)]],
                   device const MeshL *meshl [[buffer(9)]],
                   device const AliasEntry *mesh_alias [[buffer(10)]],
                   device const uint *tri_to_mesh [[buffer(11)]],
                   device const float4 *env_px [[buffer(12)]],
                   device const AliasEntry *env_alias [[buffer(13)]],
                   device float4 *groups [[buffer(14),function_constant(FC_LIGHTMIX)]],
                   device const float *tab [[buffer(15)]],
                   constant uint *sobol_t [[buffer(16)]],
                   device const float *ftab [[buffer(17)]],
                   device const uint *prim_to_tri [[buffer(18)]],
                   primitive_acceleration_structure taccel [[buffer(19)]],
                   device float4 *acc_c [[buffer(20)]],
                   device float4 *acc_a [[buffer(21)]],
                   device float4 *acc_n [[buffer(22)]],
                   device const uint *pixels [[buffer(23),function_constant(FC_HAS_TEXTURE)]],
                   device const ImageDescG *images [[buffer(24),function_constant(FC_HAS_TEXTURE)]],
                   device const TexMatG *texmats [[buffer(25),function_constant(FC_HAS_TEXTURE)]],
                   device const TexTriG *uvs [[buffer(26),function_constant(FC_HAS_TEXTURE)]],
                   device const TexSceneG *texscene [[buffer(27),function_constant(FC_HAS_TEXTURE)]],
                   device float4 *acc_h [[buffer(28),function_constant(FC_ADAPTIVE)]],
                   device const uint *active [[buffer(29),function_constant(FC_ADAPTIVE)]],
                   device const uint *partners [[buffer(30)]],
                   uint simd_width [[threads_per_simdgroup]],
                   uint2 gid [[thread_position_in_grid]]) {
    // Single-kernel stills dispatch horizontal bands, in film order.
    // Animation sets this field to zero. A wavefront kernel uses it for
    // sample grouping instead and never enters this function.
    gid.y += P.sample_group;
    if (gid.x >= P.width || gid.y >= P.height) return;
    bool packed = FC_ADAPTIVE && (P.guide_mode & 0x1000u) && P.pad_g0 != 0u;
    if (FC_ADAPTIVE && packed) {
        uint lane = gid.y * P.width + gid.x;
        if (lane >= P.pad_g0) return;
        uint pixel = active[lane];
        gid = uint2(pixel % P.width, pixel / P.width);
    }
    Ctx c;
    c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv; c.lights = lights;
    c.sel_cdf = sel_cdf; c.sel_pdf = sel_pdf; c.meshl = meshl; c.mesh_alias = mesh_alias; c.tri_to_mesh = tri_to_mesh;
    c.env_px = env_px; c.env_alias = env_alias; c.tab = tab; c.sobol = sobol_t; c.ftab = ftab;
    c.prim_to_tri = prim_to_tri;
    c.partners = partners;
    c.simd_width = simd_width;
    if(FC_HAS_TEXTURE){c.pixels=pixels;c.images=images;c.texmats=texmats;c.uvs=uvs;c.texscene=texscene;}
    Accels A;
    A.opaque = accel; A.transp = taccel;

    uint idx = gid.y * P.width + gid.x;
    if (FC_LIGHTMIX) {
        c.layers = groups + idx;
        if (P.sample_start == 0u) {
            for (uint i = 0; i < P.group_count; ++i) c.layers[i * P.width * P.height] = float4(0.f);
        }
    }
    uint px = film_px(P, gid).x, py = film_px(P, gid).y;
    float W = film_size(P).x, H = film_size(P).y;
    float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
    float3 sc = float3(0), sa = float3(0), sn = float3(0);
    float sum_lum2 = 0.0f;
    float sum_depth = 0.0f;
    float n_done = 0.0f;
    bool skip_pixel = false;
    float3 class_a = float3(0.f);
    if (FC_ADAPTIVE) {skip_pixel = !packed && active[idx]==0u;}
    else if (P.adaptive_threshold > 0.0f && P.sample_start >= P.adaptive_min_spp) {
        float4 ac = acc_c[idx];
        float n = max(acc_a[idx].w, 1.0f);
        float mean = (0.2126f * ac.x + 0.7152f * ac.y + 0.0722f * ac.z) / n;
        float var = max(ac.w / n - mean * mean, 0.0f);
        float err = sqrt(var / n) / max(mean, 0.01f);
        if (err < P.adaptive_threshold) skip_pixel = true;
    }
    // One sample at a time for the whole SIMD group: lanes start camera rays together, which keeps rays and
    // shading coherent (measured faster than regenerating finished lanes with new samples).
    if (!skip_pixel) {
        bool guiding = P.fast_gi.z==7.f;
        uint moment_idx=P.width*P.height+idx;
        float4 guide_moment=guiding && P.sample_start>0u ? acc_c[moment_idx] : float4(0);
        for (uint k = 0; k < P.sample_count; k++) {
            uint si = P.sample_start + k + (P.guide_mode >> 16);
            if ((P.guide_mode & 0x100u) && si < uint(acc_a[idx].w)) continue;
            Sampler s = sampler_new(px, py, P.seed, si);
            if(P.limits.w && (P.guide_mode&4u)) s.pixel_seed=hash_u32(hash_combine(s.pixel_seed,si));
            float4 uc = next4(s, sobol_t);
            float fx = float(px) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
            float fy = float(py) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
            float sx = (2.0f * fx / W - 1.0f) * P.half_w + P.right.w;
            float sy = (1.0f - 2.0f * fy / H) * P.half_h + P.up.w;
            float3 c_eye = eye, c_fwd = fwd, c_right = right, c_up = up;
            if (P.has_cam_motion != 0u) {
                float rt = to_unit(hash_u32(hash_combine(s.pixel_seed ^ 0x517cc1b7u, si)));
                c_eye = mix(eye, P.eye1.xyz, rt);
                c_fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
                c_right = safe_normalize(mix(right, P.right1.xyz, rt));
                c_up = safe_normalize(cross(c_right, c_fwd));
            }
            float3 dir = safe_normalize(c_fwd + c_right * sx + c_up * sy);
            float3 o = c_eye, d = dir;
            if (P.aperture > 0.0f) {
                float2 dd = sample_disk(uc.z, uc.w);
                float3 lens = c_right * (dd.x * P.aperture) + c_up * (dd.y * P.aperture);
                float ft = P.focus / max(dot(dir, c_fwd), 1e-6f);
                float3 pf = c_eye + dir * ft;
                o = c_eye + lens;
                d = safe_normalize(pf - o);
            }
            PathState st;
            path_init(st,P,o,d,dir);
            // Learn only from already completed neighboring paths in this render.
            // No camera image, cache, target, or extra pilot pass is read.
            float4 incident=float4(0);
            if (guiding && guide_moment.w>1.e-6f) {
                incident=float4(guide_moment.xyz/guide_moment.w,-1.f);
            }
            float3 outgoing=float3(0), direct=float3(0);
#ifdef NB_PATH_LOG
            c.path_log=(P.width==1u && P.height==1u && P.limits.w && si<64u) ? acc_c+1+si*64u*20u : nullptr;
#endif
            while (path_step(A, c, st, s, incident)) {
                if (guiding && st.bounce==1u && st.n_diff==1u) {
                    outgoing=st.d;
                    direct=st.L;
                }
            }
            if (guiding) {
                float weight=dot(outgoing,outgoing)>.5f ? max(0.f,avg3(st.L-direct)) : 0.f;
                float4 observed=float4(outgoing,1.f)*weight;
                guide_moment+=simd_sum(observed)-observed;
            }
            if(FC_HAS_TEXTURE && st.raster_depth>=0.f){
                float4 f=c.texscene->fog;float z=st.raster_depth;float a;
                if(f.z>0.f)a=1.f-exp(-pow(f.z*z,2.f));
                else {float t=clamp((z-f.x)/max(f.y-f.x,1e-6f),0.f,1.f);a=t*t*(3.f-2.f*t);}
                st.L=mix(st.L,c.texscene->fog_color.xyz,a);
            }
#ifdef NB_PATH_LOG
            // At the first vertex the entry radiance and distance are
            // always zero. Store the terminal RGB there, including misses.
            if (c.path_log) c.path_log[3] = float4(st.L,-1.f);
#endif
            sc += st.L; sa += st.albedo; sn += st.normal;
            if (FC_ADAPTIVE && (popcount(si & 0xaaaaaaaau)&1u)) class_a+=st.L;
            float lum = 0.2126f * st.L.x + 0.7152f * st.L.y + 0.0722f * st.L.z;
            sum_lum2 += lum * lum;
            sum_depth += st.prim_depth;
            n_done += 1.0f;
        }
        if (guiding) acc_c[moment_idx]=guide_moment;
    }
    if (FC_ADAPTIVE) {
        if(P.sample_start==0u) acc_h[idx]=float4(class_a,0.f);
        else if(n_done>0.f) acc_h[idx]+=float4(class_a,0.f);
    }
    if (P.sample_start == 0u && !(P.guide_mode & 0x100u)) {
        acc_c[idx] = float4(sc, sum_lum2);
        acc_a[idx] = float4(sa, n_done);
        acc_n[idx] = float4(sn, sum_depth);
    } else if (n_done > 0.0f) {
        acc_c[idx] += float4(sc, sum_lum2);
        acc_a[idx] += float4(sa, n_done);
        acc_n[idx] += float4(sn, sum_depth);
    }
}

// ------------------------------------------------------------------------------------------------
// Wavefront path tracer (split intersect / shade / shadow + SIMD-compacted active path queues)
// ------------------------------------------------------------------------------------------------

struct WfRay {
    float4 o_skip; // xyz = origin, w = as_type<float>(skip_tri)
    float4 d_len;  // xyz = dir,    w = distance since previous nontransparent scatter
};

struct WfState {
    float4 tp_mis;     // xyz = tp,     w = mis_pdf
    float4 aov_minpdf; // xyz = aov_tp, w = min_ray_pdf
    uint4 meta;        // x = pixel_idx, y = sample_index, z = group|guard|bounce|n_vol, w = counts|flags
};

struct WfOut {
    float4 L;   // xyz = radiance, w = 1.0 if path was spawned (adaptive tracking)
    half4 alb;  // xyz = albedo
    half4 nrm;  // xyz = normal
};

struct WfShadow {
    float4 so_dist;  // xyz = shifted shadow origin, w = light distance before the end margin
    float4 d_pid;    // xyz = shadow dir,    w = as_type<float>(pid)
    float4 c_bclamp; // xyz = contrib,       w = as_type<float>(bounce | transparent_bounces << 8 | mesh flag)
};

constant uint WF_TG = 64u;

kernel void wf_init(device uint *ctrl [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        for (uint i = 0u; i < 20u; i++) ctrl[i] = 0u;
    }
}

kernel void wf_raygen(constant Params &P [[buffer(0)]],
                      constant uint *sobol_t [[buffer(1)]],
                      device const float *ftab [[buffer(2)]],
                      device WfRay *rays [[buffer(3)]],
                      device WfState *states [[buffer(4)]],
                      device WfOut *outs [[buffer(5)]],
                      device uint *q_out [[buffer(6)]],
                      device atomic_uint *ctrl [[buffer(7)]],
                      device const float4 *acc_c [[buffer(8)]],
                      device const float4 *acc_a [[buffer(9)]],
                      device const uint *active [[buffer(10)]],
                      uint3 gid [[thread_position_in_grid]]) {
    // After a convergence check, the dense queue is a permutation of
    // surviving pixels. Keep sampler and accumulation coordinates physical.
    uint live = (P.guide_mode & 0x1000u) ? P.pad_g0 : 0u;
    uint lane_idx = gid.y * P.width + gid.x;
    uint npx = live ? live : P.width * P.height;
    bool valid = gid.x < P.width && lane_idx < npx && gid.z < P.sample_count;
    uint pid = 0u;
    if (valid) {
        uint pixel_idx = live ? active[lane_idx] : lane_idx;
        pid = gid.z * npx + lane_idx;
        if ((P.guide_mode & 0x100u) && P.sample_start + gid.z < uint(acc_a[pixel_idx].w)) {
            valid=false;outs[pid].L=float4(0);
        }
        if (valid && (P.guide_mode & 0x800u)) {
            if(!live && active[pixel_idx]==0u){valid=false;outs[pid].L=float4(0.f);}
        } else if (valid && P.adaptive_threshold > 0.0f && P.sample_start >= P.adaptive_min_spp) {
            float4 ac = acc_c[pixel_idx];
            float n = max(acc_a[pixel_idx].w, 1.0f);
            float mean = (0.2126f * ac.x + 0.7152f * ac.y + 0.0722f * ac.z) / n;
            float var = max(ac.w / n - mean * mean, 0.0f);
            float err = sqrt(var / n) / max(mean, 0.01f);
            if (err < P.adaptive_threshold) {
                valid = false;
                outs[pid].L = float4(0.0f);
            }
        }
        if (valid) {
            uint si = P.sample_start + gid.z + (P.guide_mode >> 16);
            uint2 coord = live ? uint2(pixel_idx % P.width, pixel_idx / P.width) : gid.xy;
            uint2 film = film_px(P, coord);
            uint px = film.x, py = film.y;
            Sampler s = sampler_new(px, py, P.seed, si);
            float4 uc = next4(s, sobol_t);
            float W = film_size(P).x, H = film_size(P).y;
            float fx = float(px) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
            float fy = float(py) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
            float sx = (2.0f * fx / W - 1.0f) * P.half_w + P.right.w;
            float sy = (1.0f - 2.0f * fy / H) * P.half_h + P.up.w;
            float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
            if (P.has_cam_motion != 0u) {
                float rt = to_unit(hash_u32(hash_combine(s.pixel_seed ^ 0x517cc1b7u, si)));
                eye = mix(eye, P.eye1.xyz, rt);
                fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
                right = safe_normalize(mix(right, P.right1.xyz, rt));
                up = safe_normalize(cross(right, fwd));
            }
            float3 dir = safe_normalize(fwd + right * sx + up * sy);
            float3 o = eye, d = dir;
            if (P.aperture > 0.0f) {
                float2 dd = sample_disk(uc.z, uc.w);
                float3 lens = right * (dd.x * P.aperture) + up * (dd.y * P.aperture);
                float ft = P.focus / max(dot(dir, fwd), 1e-6f);
                float3 pf = eye + dir * ft;
                o = eye + lens;
                d = safe_normalize(pf - o);
            }
            rays[pid].o_skip = float4(clip_primary(P,o,d), as_type<float>(0xffffffffu));
            rays[pid].d_len = float4(d, 0.0f);
            states[pid].tp_mis = float4(1.0f, 1.0f, 1.0f, 0.0f);
            states[pid].aov_minpdf = float4(1.0f, 1.0f, 1.0f, FLT_MAX);
            // camera_ray=1 (bit 24), terminate_next=0 (bit 25), aov_open=1 (bit 26)
            states[pid].meta = uint4(pixel_idx, si, s.group, (1u << 24) | (1u << 26));
            outs[pid].L = float4(0.0f, 0.0f, 0.0f, 1.0f);
            outs[pid].alb = half4(0.0h);
            outs[pid].nrm = half4(0.0h, 0.0h, 0.0h, 65000.0h);
        }
    }
    uint lane = valid ? 1u : 0u;
    uint off = simd_prefix_exclusive_sum(lane);
    uint tot = simd_sum(lane);
    uint base = 0u;
    if (simd_is_first() && tot > 0u) {
        base = atomic_fetch_add_explicit(&ctrl[0], tot, memory_order_relaxed);
    }
    base = simd_broadcast_first(base);
    if (valid) {
        q_out[base + off] = pid;
    }
}

kernel void wf_prep_step(device uint *ctrl [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        uint n_act = ctrl[0];
        ctrl[2] = n_act;
        ctrl[0] = 0u;
        ctrl[1] = 0u;
        ctrl[12] = 0u;
        uint tgs = (n_act + WF_TG - 1u) / WF_TG;
        ctrl[4] = tgs;
        ctrl[5] = tgs > 0u ? 1u : 0u;
        ctrl[6] = tgs > 0u ? 1u : 0u;
        ctrl[8] = 0u;
        ctrl[9] = 1u;
        ctrl[10] = 1u;
        ctrl[16] = 0u;
        ctrl[17] = 1u;
        ctrl[18] = 1u;
    }
}

kernel void wf_prep_exact(device uint *ctrl [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        uint n_ex = ctrl[12];
        ctrl[13] = n_ex;
        ctrl[12] = 0u;
        uint tgs = (n_ex + WF_TG - 1u) / WF_TG;
        ctrl[16] = tgs;
        ctrl[17] = tgs > 0u ? 1u : 0u;
        ctrl[18] = tgs > 0u ? 1u : 0u;
    }
}

// Fast-path wavefront traversal: pure hardware intersector + analytical
// paired_boundary_fast with ZERO intersection_query overhead in registers.
// Only rare grazing self-hits or >255-partner overflow triangles spill to q_exact.
kernel void wf_intersect(primitive_acceleration_structure accel [[buffer(0)]],
                         primitive_acceleration_structure taccel [[buffer(1)]],
                         constant Params &P [[buffer(2)]],
                         device const uint *prim_to_tri [[buffer(3)]],
                         device const WfRay *rays [[buffer(4)]],
                         device float4 *hits [[buffer(5)]],
                         device const uint *q_in [[buffer(6)]],
                         device atomic_uint *ctrl [[buffer(7)]],
                         device const TriG *tris [[buffer(8)]],
                         device const MatG *mats [[buffer(9)]],
                         device const TriV *triv [[buffer(10)]],
                         device uint *q_exact [[buffer(11)]],
                         device const uint *partners [[buffer(12)]],
                         uint tid [[thread_position_in_grid]]) {
    uint n_act = atomic_load_explicit(&ctrl[2], memory_order_relaxed);
    bool need_exact = false;
    uint pid = 0u;
    if (tid < n_act) {
        pid = q_in[tid];
        WfRay r = rays[pid];
        float3 o = r.o_skip.xyz;
        float3 d = r.d_len.xyz;
        uint skip = as_type<uint>(r.o_skip.w);
        Ctx c;
        c.P = &P;
        c.prim_to_tri = prim_to_tri;
        c.tris = tris;
        c.mats = mats;
        c.triv = triv;
        c.partners = partners;
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        HitG out;
        out.hit = false;
        if (FC_HAS_TRANSMISSION && skip != 0xffffffffu && (skip & EXACT_SURFACE_BIT) != 0u) {
            uint sid = skip & SURFACE_TRI_MASK;
            bool source_alpha = FC_HAS_TRANSPARENT && (skip & SOURCE_ALPHA_BIT) != 0u;
            TriG st = tris[sid];
            HitG partner;
            partner.hit = false;
            if (st.gn.w > 2.5f) {
                partner = paired_boundary_fast(c, o, sid);
            } else if (st.gn.w > 1.5f) {
                need_exact = true;
            }
            if (!need_exact && partner.hit && dot(d, st.gn.xyz) > 0.0f) {
                out = partner;
            } else if (!need_exact) {
                uint reject = partner.hit ? partner.tri : sid;
                float nd = fabs(dot(d, st.gn.xyz));
                float hw_tmin = (nd > 0.05f) ? min(32.0f * FLT_EPSILON * max(maxc(abs(o)), 1.0f) / nd, 2e-6f) : 0.0f;
                float tmax = INFINITY;
                if (P.n_opaque > 0u) {
                    float tmin_op = (source_alpha && !partner.hit) ? 0.0f : hw_tmin;
                    auto h = it.intersect(ray(o, d, tmin_op, tmax), accel);
                    if (h.type == intersection_type::triangle) {
                        uint htri = prim_to_tri[h.primitive_id];
                        if ((!source_alpha || partner.hit) && (htri == sid || htri == reject)) {
                            if (h.distance < 1e-5f) {
                                h = it.intersect(ray(o, d, h.distance + 5e-7f, tmax), accel);
                                if (h.type == intersection_type::triangle) {
                                    htri = prim_to_tri[h.primitive_id];
                                    if (htri == sid || htri == reject) {
                                        need_exact = true;
                                    } else {
                                        out.hit = true; out.t = h.distance; tmax = h.distance;
                                        out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                                        out.tri = htri;
                                    }
                                }
                            } else {
                                need_exact = true;
                            }
                        } else {
                            out.hit = true; out.t = h.distance; tmax = h.distance;
                            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                            out.tri = htri;
                        }
                    }
                }
                if (!need_exact && FC_HAS_TRANSPARENT && P.has_transparent != 0u) {
                    float tmin_tr = (!source_alpha && !partner.hit) ? 0.0f : hw_tmin;
                    auto h = it.intersect(ray(o, d, tmin_tr, tmax), taccel);
                    if (h.type == intersection_type::triangle && h.distance < tmax) {
                        uint htri = prim_to_tri[P.n_opaque + h.primitive_id];
                        if ((source_alpha || partner.hit) && (htri == sid || htri == reject)) {
                            if (h.distance < 1e-5f) {
                                h = it.intersect(ray(o, d, h.distance + 5e-7f, tmax), taccel);
                                if (h.type == intersection_type::triangle && h.distance < tmax) {
                                    htri = prim_to_tri[P.n_opaque + h.primitive_id];
                                    if (htri == sid || htri == reject) {
                                        need_exact = true;
                                    } else {
                                        out.hit = true; out.t = h.distance;
                                        out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                                        out.tri = htri;
                                    }
                                }
                            } else {
                                need_exact = true;
                            }
                        } else {
                            out.hit = true; out.t = h.distance;
                            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                            out.tri = htri;
                        }
                    }
                }
            }
        } else {
            float tmin_r = (FC_HAS_TRANSPARENT && skip != 0xffffffffu && !(FC_SOURCE_QUERY && P.precise_hit && departing(skip))) ? 1e-7f : 0.0f;
            float tmax = INFINITY;
            if (P.n_opaque > 0u) {
                auto h = it.intersect(ray(o, d, tmin_r, tmax), accel);
                if (h.type == intersection_type::triangle) {
                    out.hit = true; out.t = h.distance; tmax = h.distance;
                    out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                    out.tri = prim_to_tri[h.primitive_id];
                }
            }
            if (FC_HAS_TRANSPARENT && P.has_transparent != 0u) {
                auto h = it.intersect(ray(o, d, tmin_r, tmax), taccel);
                if (h.type == intersection_type::triangle && h.distance < tmax) {
                    uint htri = prim_to_tri[P.n_opaque + h.primitive_id];
                    if (skip != 0xffffffffu && htri == skip) {
                        if (h.distance < 1e-5f) {
                            h = it.intersect(ray(o, d, h.distance + 5e-7f, tmax), taccel);
                            if (h.type == intersection_type::triangle && h.distance < tmax) {
                                htri = prim_to_tri[P.n_opaque + h.primitive_id];
                                if (htri == skip) {
                                    need_exact = true;
                                } else {
                                    out.hit = true; out.t = h.distance;
                                    out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                                    out.tri = htri;
                                }
                            }
                        } else {
                            need_exact = true;
                        }
                    } else {
                        out.hit = true; out.t = h.distance;
                        out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                        out.tri = htri;
                    }
                }
            }
        }
        if (FC_SOURCE_QUERY && P.precise_hit && departing(skip) && out.hit && out.tri == (skip & SURFACE_TRI_MASK)) {
            Accels a;
            a.opaque = accel; a.transp = taccel;
            out = other_face(a, c, o, d, out.tri, INFINITY, false);
        }
        if (!need_exact && FC_HAS_TRANSMISSION && out.hit) {
            float4 gn = tris[out.tri].gn;
            if (gn.w > 1.5f && dot(d, gn.xyz) < 0.0f && mats[tris[out.tri].mat].p1.z <= WEIGHT_CUTOFF) {
                if (!is_paired_hit(c, skip, out.tri, out.t, o) && possible_pair_uv(triv[out.tri], float2(out.u, out.v))) {
                    if (gn.w > 2.5f) {
                        TriV tv = triv[out.tri];
                        float3 p = tv.v0.xyz + out.u * tv.e1.xyz + out.v * tv.e2.xyz;
                        HitG p2 = paired_boundary_fast(c, p, out.tri);
                        if (p2.hit && dot(d, tris[p2.tri].gn.xyz) > 0.0f) {
                            p2.t = out.t;
                            out = p2;
                        }
                    } else {
                        hits[pid] = float4(out.t, out.u, out.v, as_type<float>(out.tri));
                        need_exact = true;
                    }
                }
            }
        }
        if (!need_exact) {
            hits[pid] = out.hit ? float4(out.t, out.u, out.v, as_type<float>(out.tri))
                                : float4(INFINITY, 0.0f, 0.0f, as_type<float>(0xffffffffu));
        }
    }
    if (FC_HAS_TRANSMISSION || FC_HAS_TRANSPARENT) {
        uint lane = need_exact ? 1u : 0u;
        uint off = simd_prefix_exclusive_sum(lane);
        uint tot = simd_sum(lane);
        uint base = 0u;
        if (simd_is_first() && tot > 0u) {
            base = atomic_fetch_add_explicit(&ctrl[12], tot, memory_order_relaxed);
            uint tgs = (base + tot + WF_TG - 1u) / WF_TG;
            if (tgs > atomic_load_explicit(&ctrl[16], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&ctrl[16], tgs, memory_order_relaxed);
            }
        }
        base = simd_broadcast_first(base);
        if (need_exact) {
            q_exact[base + off] = pid;
        }
    }
}

// Slow-path wavefront traversal: handles only rare grazing self-hits or
// >255-partner overflow triangles that need intersection_query filtering.
kernel void wf_intersect_exact(primitive_acceleration_structure accel [[buffer(0)]],
                               primitive_acceleration_structure taccel [[buffer(1)]],
                               constant Params &P [[buffer(2)]],
                               device const uint *prim_to_tri [[buffer(3)]],
                               device const WfRay *rays [[buffer(4)]],
                               device float4 *hits [[buffer(5)]],
                               device const uint *q_exact [[buffer(6)]],
                               device const uint *ctrl [[buffer(7)]],
                               device const TriG *tris [[buffer(8)]],
                               device const MatG *mats [[buffer(9)]],
                               device const TriV *triv [[buffer(10)]],
                               device const uint *partners [[buffer(11)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= ctrl[12]) return;
    uint pid = q_exact[tid];
    WfRay r = rays[pid];
    uint skip = as_type<uint>(r.o_skip.w);
    Ctx c;
    c.P = &P;
    c.prim_to_tri = prim_to_tri;
    c.tris = tris; c.mats = mats; c.triv = triv; c.partners = partners;
    Accels A;
    A.opaque = accel;
    A.transp = taccel;
    if (skip != 0xffffffffu) {
        HitG h = beauty_hit(A, c, r.o_skip.xyz, r.d_len.xyz, skip);
        hits[pid] = h.hit ? float4(h.t, h.u, h.v, as_type<float>(h.tri))
                          : float4(INFINITY, 0.0f, 0.0f, as_type<float>(0xffffffffu));
    } else {
        float4 wh = hits[pid];
        uint htri = as_type<uint>(wh.w);
        if (htri != 0xffffffffu) {
            TriV tv = triv[htri];
            float3 p = tv.v0.xyz + wh.y * tv.e1.xyz + wh.z * tv.e2.xyz;
            HitG partner = paired_boundary(A, c, p, htri);
            if (partner.hit && dot(r.d_len.xyz, tris[partner.tri].gn.xyz) > 0.0f) {
                hits[pid] = float4(wh.x, partner.u, partner.v, as_type<float>(partner.tri));
            }
        }
    }
}

kernel void wf_shade(constant Params &P [[buffer(0)]],
                     device const TriG *tris [[buffer(1)]],
                     device const TriV *triv [[buffer(2)]],
                     device const MatG *mats [[buffer(3)]],
                     device const float4 *objinv [[buffer(4)]],
                     constant LightG *lights [[buffer(5)]],
                     device const float *sel_cdf [[buffer(6)]],
                     device const float *sel_pdf [[buffer(7)]],
                     device const MeshL *meshl [[buffer(8)]],
                     device const AliasEntry *mesh_alias [[buffer(9)]],
                     device const uint *tri_to_mesh [[buffer(10)]],
                     device const float4 *env_px [[buffer(11)]],
                     device const AliasEntry *env_alias [[buffer(12)]],
                     device const float *tab [[buffer(14)]],
                     constant uint *sobol_t [[buffer(15)]],
                     device WfRay *rays [[buffer(16)]],
                     device const float4 *hits [[buffer(17)]],
                     device WfState *states [[buffer(18)]],
                     device WfOut *outs [[buffer(19)]],
                     device WfShadow *shadows [[buffer(20)]],
                     device const uint *q_in [[buffer(21)]],
                     device uint *q_out [[buffer(22)]],
                     device atomic_uint *ctrl [[buffer(23)]],
                     device float4 *shadows_p [[buffer(24)]],
                     uint simd_width [[threads_per_simdgroup]],
                     uint tid [[thread_position_in_grid]]) {
    uint n_act = atomic_load_explicit(&ctrl[2], memory_order_relaxed);
    bool alive = false;
    bool emit_shadow = false;
    bool emit_vol_shadow = false;
    uint pid = 0u;
    WfShadow sh;
    WfShadow sh_vol;
    float4 sh_p = float4(0.0f);
    float4 sh_vol_p = float4(0.0f);

    if (tid < n_act) {
        pid = q_in[tid];
        WfRay wr = rays[pid];
        float4 wh = hits[pid];
        WfState ws = states[pid];

        uint pixel_idx = ws.meta.x;
        uint sample_index = ws.meta.y;
        uint z = ws.meta.z;
        uint wbits = ws.meta.w;

        uint2 fp = film_px(P, uint2(pixel_idx % P.width, pixel_idx / P.width));
        Sampler s = sampler_new(fp.x, fp.y, P.seed, sample_index);
        s.group = z & 0x3ffu;
        uint guard = (z >> 10) & 0xffu;
        uint bounce = (z >> 18) & 0xffu;
        uint n_vol = (z >> 26) & 0x3fu;

        uint n_diff = wbits & 0x3fu;
        uint n_gloss = (wbits >> 6) & 0x3fu;
        uint n_trans = (wbits >> 12) & 0x3fu;
        uint n_transp = (wbits >> 18) & 0x3fu;
        bool diffuse_ray = (wbits & (1u << 27)) != 0;
        bool camera_ray = ((wbits >> 24) & 1u) != 0u;
        bool terminate_next = ((wbits >> 25) & 1u) != 0u;
        bool aov_open = ((wbits >> 26) & 1u) != 0u;

        float3 o = wr.o_skip.xyz;
        float3 d = wr.d_len.xyz;
        float mis_distance = wr.d_len.w;
        float3 tp = ws.tp_mis.xyz;
        float mis_pdf = ws.tp_mis.w;
        float3 aov_tp = ws.aov_minpdf.xyz;
        float min_ray_pdf = ws.aov_minpdf.w;

        float3 L_add = float3(0.0f);
        uint next_skip = 0xffffffffu;

        Ctx c;
        c.simd_width = simd_width;
        c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv; c.lights = lights;
        c.sel_cdf = sel_cdf; c.sel_pdf = sel_pdf; c.meshl = meshl; c.mesh_alias = mesh_alias; c.tri_to_mesh = tri_to_mesh;
        c.env_px = env_px; c.env_alias = env_alias; c.tab = tab; c.sobol = sobol_t;

        do {
            if (guard >= 64u) break;
            guard += 1u;

            uint htri = as_type<uint>(wh.w);
            bool hhit = (htri != 0xffffffffu);
            float t_geo = hhit ? wh.x : INFINITY;

            float3 sigma_t = FC_HAS_VOLUME ? (P.fog_color_density.xyz * P.fog_color_density.w) : float3(0.0f);
            bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.0f);

            if (!camera_ray) {
                for (uint li = 0u; li < emitter_end(P); li++) {
                    LightG l = lights[li];
                    float t;
                    AnalyticHit hit;
                    if (l.kind != 0u) {
                        if (!round_light_hit(l, o, d, o - d * mis_distance, t_geo, hit)) continue;
                    } else if (area_intersect(l,o,d,t) && t < t_geo) {
                        float3 dummy;
                        float3 mis_o = o - d * mis_distance;
                        dummy = o + d * t;
                        float pdf_sa = area_density(l,mis_o,dummy);
                        hit = AnalyticHit{t, rect_radiance(l, t), pdf_sa};
                    } else continue;
                    float lp = hit.pdf * light_sel_pdf(c, (o - d * mis_distance), li);
                    float w = mis_pdf > 0.0f ? power_heuristic(mis_pdf, lp) : 1.0f;
                    float3 clt = tp * hit.le * w;
                    if (has_vol) {
                        clt *= fog_transmittance(sigma_t, hit.dist);
                    }
                    add_clamped(P, L_add, clt, int(bounce) - 1);
                    if (aov_open) {
                        outs[pid].alb = half4(half3(aov_tp * min(hit.le, float3(4.0f))), 0.0h);
                        aov_open = false;
                    }
                }
            }

            if (has_vol) {
                if (!terminate_next) {
                    float u0 = next1(s);
                    float u1 = next1(s);
                    float4 u_light = next4(s, sobol_t);
                    float t_vol; float3 vol_w;
                    if (sample_vol_distance(c, o, d, t_geo, u0, u1, t_vol, vol_w)) {
                        float3 pv = o + d * t_vol;
                        LightSample ls;
                        if (sample_light(c, pv, u_light, ls, float3(0.f), s,false,GuideLobe{float3(0.f),1.f,0.f})) {
                            if (ls.pdf > 0.0f && isfinite(ls.dist) && !is_zero(ls.le)) {
                                float3 tr_med = exp(-sigma_t * ls.dist);
                                if (maxc(tr_med) > 1e-6f) {
                                    float ph = hg_phase(dot(d, ls.dir), P.fog_anisotropy);
                                    if (ls.mis && n_vol < P.transport.volume) ph *= power_heuristic(ls.pdf, ph);
                                    sh_vol.so_dist = float4(pv, ls.dist);
                                    sh_vol.d_pid = float4(ls.dir, as_type<float>(pid));
                                    sh_vol.c_bclamp = float4(tp * vol_w * tr_med * ls.le * (ph / ls.pdf), as_type<float>((bounce & 0xffu) | (n_transp << 8)));
                                    sh_vol_p = float4(pv, as_type<float>(0xffffffffu));
                                    emit_vol_shadow = true;
                                }
                            }
                        }
                        if (n_vol < P.transport.volume && continue_volume(s, fog_transmittance(sigma_t, t_geo),
                                vol_w, P.fog_anisotropy, tp, d, mis_pdf)) {
                            o = pv;
                            mis_distance = 0.f;
                            min_ray_pdf = min(min_ray_pdf, mis_pdf);
                            ++n_vol;
                            terminate_next = ++bounce > P.max_bounce;
                            diffuse_ray = false; camera_ray = false;
                            alive = true;
                            break;
                        }
                    }
                }
                float3 tr_geo = fog_transmittance(sigma_t, t_geo);
                if (maxc(tr_geo) <= 1e-8f) break;
                tp *= tr_geo;
            }

            if (!hhit) {
                float3 le = camera_ray && P.camera_bg.w > 0.0f ? P.camera_bg.xyz : env_eval(c, d);
                float w = 1.0f;
                if (!camera_ray && mis_pdf > 0.0f && P.env_entry >= 0) {
                    w = power_heuristic(mis_pdf, env_pdf(c, d) * light_sel_pdf(c, o - d * mis_distance, uint(P.env_entry)));
                }
                add_clamped(P, L_add, tp * le * w, int(bounce) - 1);
                if (aov_open) {
                    outs[pid].alb = half4(half3(aov_tp * min(le, float3(4.0f))), 0.0h);
                }
                break;
            }

            TriG tri = tris[htri];
            device const MatG &m = mats[tri.mat];
            float3 p = surface_point(c, o, d, wh.x, htri, wh.y, wh.z);
            bool paired = FC_HAS_TRANSMISSION && tri.gn.w > 1.5f && is_paired_hit(c,as_type<uint>(wr.o_skip.w),htri,wh.x,p);
            if (camera_ray) {
                outs[pid].nrm.w = half(min(wh.x, 65000.0f));
                // Both modes keep L.w positive for valid samples. They
                // are mutually exclusive. Count primary glass for focus,
                // or matte primary receivers in the diffuse experiment.
                if ((P.guide_mode & 0x8000u) && m.p1.z > WEIGHT_CUTOFF)
                    outs[pid].L.w = 2.0f;
                if ((P.guide_mode & 0x2000u) && m.base.w >= 0.3f && m.p1.z <= WEIGHT_CUTOFF &&
                    m.p1.x <= WEIGHT_CUTOFF && m.p1.w <= WEIGHT_CUTOFF && maxc(m.emis.xyz) == 0.0f)
                    outs[pid].L.w = 2.0f;
            }
            float3 wi = -d;
            float3 gn = tri.gn.xyz;
            bool backfacing = dot(gn, wi) < 0.0f;
            float3 ng = backfacing ? -gn : gn;
            float wgt = 1.0f - wh.y - wh.z;
            float3 nraw = wgt * float3(tri.n0.xyz) + wh.y * float3(tri.n1.xyz) + wh.z * float3(tri.n2.xyz);
            float nl = length(nraw);
            float3 n = nl > 1e-7f ? nraw / nl : gn;

            if (FC_HAS_TRANSPARENT) {
                float transparency = m.p2.y;
                if (transparency > 0.0f) {
                    float ua = next1(s);
                    if (ua < transparency) {
                        n_transp += 1u;
                        if (n_transp > P.transport.transparent) break;
                        mis_distance += wh.x;
                        if (FC_HAS_TRANSMISSION && tri.gn.w>1.5f) {
                            TriV tv=c.triv[htri];
                            o=tv.v0.xyz+wh.y*tv.e1.xyz+wh.z*tv.e2.xyz;
                            next_skip=htri|EXACT_SURFACE_BIT|SOURCE_ALPHA_BIT;
                        } else {o=p;next_skip=htri;}
                        alive = true;
                        break;
                    }
                }
            }

            float3 base = m.base.xyz;
            float rough = m.base.w;
            if (m.proc != 0u) {
                float3 co = xform_point(c, tri.obj, p);
                if ((m.flags & 1u) != 0u && min_ray_pdf >= 1.0f) {
                    float4 hg = eval_height_grad(m, co);
                    graph_from_fac(m, hg.x, base, rough);
                    float strength = m.p2.z, distance = m.p2.w;
                    float3 gw = xform_grad(c, tri.obj, hg.yzw);
                    float3 grad = gw - n * dot(gw, n);
                    float3 nb = safe_normalize(n - grad * distance);
                    n = safe_normalize(nb * strength + n * (1.0f - strength));
                } else {
                    float hc = eval_height(m, co);
                    graph_from_fac(m, hc, base, rough);
                }
            }
            if (backfacing) n = -n;

            float blur_pdf = P.transport.inv_blur * min_ray_pdf;
            float blur = NB_BLUR && P.transport.inv_blur > 0.f && blur_pdf < 1.0f ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

            Aov aov; aov.weighted=false;
            aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
            Closure cl = build_closure(P.transport.directional != 0, diffuse_ray ? P.transport.caustics : 3u, m, tab, base, rough, m.p2.x, m.p1.y, n, ng, wi, backfacing, blur, aov_open, aov, m.p1.x, m.emis.xyz, false, n, n);

            if(FC_HAS_RASTER && camera_ray && !is_zero(P.raster_lighting.xyz))
                add_clamped(P, L_add,tp*P.raster_lighting.xyz*base*(1.f-m.p1.x)*(1.f-m.p1.z),int(bounce)-1);
            if (!is_zero(cl.emission) && (!FC_HAS_RASTER || (uint(P.raster_lighting.w)&1u)==0u || camera_ray)) {
                float w = 1.0f;
                if (!camera_ray && mis_pdf > 0.0f && P.mesh_entry >= 0) {
                    uint mli = tri_to_mesh[htri];
                    if (mli != 0xffffffffu) {
                        MeshL ml = meshl[mli];
                        float pm = ml.pm;
                        float cos_l = max(fabs(dot(gn, d)), 1e-6f);
                        float dist = wh.x + mis_distance;
                        float lp = light_sel_pdf(c, o - d * mis_distance, uint(P.mesh_entry)) * pm / ml.area * dist * dist / cos_l;
                        w = power_heuristic(mis_pdf, lp);
                    }
                }
                add_clamped(P, L_add, tp * cl.emission * w, int(bounce) - 1);
            }

            if (aov_open) {
                if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w || maxc(cl.emission) > 0.0f) {
                    outs[pid].alb = half4(half3(aov_tp * min(aov.diff_alb + cl.emission, float3(4.0f))), 0.0h);
                    outs[pid].nrm.xyz = half3(safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n));
                    aov_open = false;
                } else {
                    aov_tp *= aov.spec_alb;
                }
            }

            if (terminate_next) break;

            if (bounce > 1u && !defer_glass_rr(P,cl,backfacing,n_trans)) {
                float prob = min(sqrt(maxc(tp)), 1.0f);
                if (prob <= 0.0f) break;
                if (prob < 1.0f) {
                    if (next1(s) >= prob) break;
                    tp *= 1.0f / prob;
                }
            }

            if (cl.n == 0) break;

            bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
            float4 u_light = next4(s, sobol_t);
            float4 u_bsdf = next4(s, sobol_t);

            LightSample ls;
            if (sample_light(c, p, u_light, ls, n, s,camera_ray,GuideLobe{wi,rough,m.p1.x})) {
                if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                    float4 fe = eval_closure(cl, wi, ls.dir);
                    if (!is_zero(fe.xyz)) {
                        float3 tr_med = has_vol ? fog_transmittance(sigma_t, ls.dist) : float3(1.0f);
                        if (maxc(tr_med) > 1e-6f) {
                            float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            float3 contrib = tp * tr_med * fe.xyz * ls.le * (w / ls.pdf);
                            if (maxc(contrib) > 1e-6f) {
                                float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                                sh.so_dist = float4(so, ls.dist);
                                sh.d_pid = float4(ls.dir, as_type<float>(pid));
                                // Store the mesh flag above the bounce counters.
                                uint flags = int(ls.emitter) == P.mesh_entry ? SHADOW_MESH : 0u;
                                sh.c_bclamp = float4(contrib, as_type<float>((bounce & 0xffu) | (n_transp << 8) | flags));
                                sh_p = float4(p, as_type<float>(htri));
                                emit_shadow = true;
                            }
                        }
                    }
                }
            }

            if (direct_only)break;
            float3 wo, f; float pdf; uint label;
            if (!sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label)) break;
            tp *= f * (1.0f / pdf);
            if (maxc(tp) <= 0.0f || !isfinite(tp.x)) break;
            bounce += 1u;
            if (bounce > P.max_bounce) terminate_next = true;
            if (label == L_DIFFUSE) { n_diff += 1u; if (n_diff > P.transport.diffuse) terminate_next = true; }
            else if (label == L_GLOSSY || label == L_MIRROR) { n_gloss += 1u; if (!NB_REF && n_gloss > P.transport.glossy) terminate_next = true; }
            else { n_trans += 1u; if (n_trans > P.transport.transmission) terminate_next = true; }
            mis_pdf = (label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR) ? 0.f : pdf;
            mis_distance = 0.0f;
            if (label != L_STRAIGHT && label != L_REFRACT && label != L_MIRROR) min_ray_pdf = min(min_ray_pdf, pdf);
            diffuse_ray = label == L_DIFFUSE;
            camera_ray = false;
            // Use the same exact interior-face/self-exclusion rule as path_step.
            // For near (flag == 1) triangles, cull hits outside the conservative
            // barycentric bounds of nearby triangles so large side walls touching
            // a plinth only along one edge stay on the fast hardware path.
            bool near_hit = m.p1.z > WEIGHT_CUTOFF && (tri.gn.w > 1.5f ||
                (tri.gn.w > 0.5f && (c.triv[htri].v0.w == 0.0f || possible_pair_uv(c.triv[htri], float2(wh.y, wh.z)))));
            if (FC_HAS_TRANSMISSION && (near_hit || paired) && htri < SURFACE_TRI_MASK &&
                min(1.0f - wh.y - wh.z, min(wh.y, wh.z)) > 2e-7f) {
                TriV tv = c.triv[htri];
                o = tv.v0.xyz + wh.y * tv.e1.xyz + wh.z * tv.e2.xyz;
                next_skip = htri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & (2u|8192u|131072u|SHADOW_RAMP))) ? SOURCE_ALPHA_BIT : 0u);
            } else {
                o = offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
                next_skip = departure_id(P, htri);
            }
            d = wo;
            alive = true;
        } while (false);

        if (!is_zero(L_add)) {
            outs[pid].L.xyz += L_add;
        }
        if (alive) {
            rays[pid].o_skip = float4(o, as_type<float>(next_skip));
            rays[pid].d_len = float4(d, mis_distance);
            states[pid].tp_mis = float4(tp, mis_pdf);
            states[pid].aov_minpdf = float4(aov_tp, min_ray_pdf);
            uint nz = (s.group & 0x3ffu) | ((guard & 0xffu) << 10) | ((bounce & 0xffu) << 18) | ((n_vol & 0x3fu) << 26);
            uint nw = (n_diff & 0x3fu) | ((n_gloss & 0x3fu) << 6) | ((n_trans & 0x3fu) << 12) | ((n_transp & 0x3fu) << 18)
                    | (diffuse_ray ? (1u << 27) : 0u) | (camera_ray ? (1u << 24) : 0u) | (terminate_next ? (1u << 25) : 0u) | (aov_open ? (1u << 26) : 0u);
            states[pid].meta = uint4(pixel_idx, sample_index, nz, nw);
        }
    }

    // SIMD-group ballot compaction for shadow rays (surface NEE + optional volumetric NEE)
    uint slane = (emit_shadow ? 1u : 0u) + (FC_HAS_VOLUME && emit_vol_shadow ? 1u : 0u);
    uint soff = simd_prefix_exclusive_sum(slane);
    uint stot = simd_sum(slane);
    uint sbase = 0u;
    if (simd_is_first() && stot > 0u) {
        sbase = atomic_fetch_add_explicit(&ctrl[1], stot, memory_order_relaxed);
        uint stgs = (sbase + stot + WF_TG - 1u) / WF_TG;
        if (stgs > atomic_load_explicit(&ctrl[8], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&ctrl[8], stgs, memory_order_relaxed);
        }
    }
    sbase = simd_broadcast_first(sbase);
    uint sidx = sbase + soff;
    if (emit_shadow) {
        shadows[sidx] = sh;
        if (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit) || (as_type<uint>(sh.c_bclamp.w) & SHADOW_MESH)) {
            shadows_p[sidx] = sh_p;
        }
        sidx += 1u;
    }
    if (FC_HAS_VOLUME && emit_vol_shadow) {
        shadows[sidx] = sh_vol;
        if (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit)) {
            shadows_p[sidx] = sh_vol_p;
        }
    }

    // SIMD-group ballot compaction for continuing paths
    uint alane = alive ? 1u : 0u;
    uint aoff = simd_prefix_exclusive_sum(alane);
    uint atot = simd_sum(alane);
    uint abase = 0u;
    if (simd_is_first() && atot > 0u) {
        abase = atomic_fetch_add_explicit(&ctrl[0], atot, memory_order_relaxed);
    }
    abase = simd_broadcast_first(abase);
    if (alive) {
        q_out[abase + aoff] = pid;
    }
}

kernel void wf_prep_shadow(device uint *ctrl [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        uint n_sh = ctrl[1];
        ctrl[3] = n_sh;
        uint tgs = (n_sh + WF_TG - 1u) / WF_TG;
        ctrl[8] = tgs;
        ctrl[9] = tgs > 0u ? 1u : 0u;
        ctrl[10] = tgs > 0u ? 1u : 0u;
    }
}

kernel void wf_shadow(primitive_acceleration_structure accel [[buffer(0)]],
                      primitive_acceleration_structure taccel [[buffer(1)]],
                      constant Params &P [[buffer(2)]],
                      device const TriG *tris [[buffer(3)]],
                      device const MatG *mats [[buffer(4)]],
                      device const uint *prim_to_tri [[buffer(5)]],
                      device const WfShadow *shadows [[buffer(6)]],
                      device WfOut *outs [[buffer(7)]],
                      device const uint *ctrl [[buffer(8)]],
                      device const float4 *shadows_p [[buffer(9)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid >= ctrl[1]) return;
    WfShadow sh = shadows[tid];
    Ctx c;
    c.P = &P;
    c.tris = tris;
    c.mats = mats;
    c.prim_to_tri = prim_to_tri;
    Accels A;
    A.opaque = accel;
    A.transp = taccel;
    uint counts = as_type<uint>(sh.c_bclamp.w);
    bool mesh_sample = (counts & SHADOW_MESH) != 0u;
    float3 sp = (FC_HAS_TRANSPARENT || mesh_sample) ? shadows_p[tid].xyz : float3(0.0f);
    uint skip_tri = (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit)) ? as_type<uint>(shadows_p[tid].w) : 0xffffffffu;
    // A shadow ray inherits the transparent bounce count of its parent path.
    counts &= ~SHADOW_MESH;
    float vis = shadow_tr(A, c, sp, sh.so_dist.xyz, sh.d_pid.xyz, sh.so_dist.w, skip_tri,
                          P.transport.transparent - min(counts >> 8, P.transport.transparent), mesh_sample);
    if (vis > 0.0f) {
        uint pid = as_type<uint>(sh.d_pid.w);
        float3 cc = sh.c_bclamp.xyz * vis;
        if (isfinite(cc.x) && isfinite(cc.y) && isfinite(cc.z)) {
            int bclamp = int(counts & 0xffu);
            if (!NB_UNCLAMPED) {
                float limit = bclamp > 0 ? P.transport.indirect : P.transport.direct;
                float s = fabs(cc.x) + fabs(cc.y) + fabs(cc.z);
                if (limit > 0.f && s > limit) cc *= limit / s;
            }
            if (FC_HAS_VOLUME) {
                device float *Lp = (device float *)&outs[pid].L;
                atomic_add_f32(Lp + 0, cc.x);
                atomic_add_f32(Lp + 1, cc.y);
                atomic_add_f32(Lp + 2, cc.z);
            } else {
                outs[pid].L.xyz += cc;
            }
        }
    }
}

// Accumulate the batch samples k0..k1 of pixel idx into the accumulation buffers, exactly as one pass of that
// many samples does (the first pass of a render stores instead of adding).
inline void wf_resolve_range(constant Params &P, device const WfOut *outs, device float4 *acc_c, device float4 *acc_a,
                             device float4 *acc_n, device float4 *acc_h, uint npx, uint idx, uint lane_idx, uint k0, uint k1) {
    float3 sc = float3(0.0f), sa = float3(0.0f), sn = float3(0.0f);
    float sum_lum2 = 0.0f;
    float sum_depth = 0.0f;
    float n_done = 0.0f;
    float3 class_a=float3(0.f);
    float primary_class = 0.f;
    for (uint k = k0; k < k1; k++) {
        WfOut o = outs[k * npx + lane_idx];
        if (o.L.w > 0.5f) {
            float3 c = o.L.xyz;
            primary_class += o.L.w > 1.5f ? 1.f : 0.f;
            sc += c;
            if ((P.guide_mode&0x800u) && (popcount((P.sample_start+k)&0xaaaaaaaau)&1u)) class_a+=c;
            sa += float3(o.alb.xyz);
            sn += float3(o.nrm.xyz);
            sum_depth += float(o.nrm.w);
            float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            sum_lum2 += lum * lum;
            n_done += 1.0f;
        }
    }
    bool first = P.sample_start + k0 == 0u;
    if(P.guide_mode&0x800u){
        if(first) acc_h[idx]=float4(class_a,primary_class);
        else if(n_done>0.f) acc_h[idx]+=float4(class_a,primary_class);
    }
    if (first && !(P.guide_mode & 0x100u)) {
        acc_c[idx] = float4(sc, sum_lum2);
        acc_a[idx] = float4(sa, n_done);
        acc_n[idx] = float4(sn, sum_depth);
    } else if (n_done > 0.0f) {
        acc_c[idx] += float4(sc, sum_lum2);
        acc_a[idx] += float4(sa, n_done);
        acc_n[idx] += float4(sn, sum_depth);
    }
}

kernel void wf_resolve(constant Params &P [[buffer(0)]],
                       device const WfOut *outs [[buffer(1)]],
                       device float4 *acc_c [[buffer(2)]],
                       device float4 *acc_a [[buffer(3)]],
                       device float4 *acc_n [[buffer(4)]],
                       device float4 *acc_h [[buffer(5)]],
                       device const uint *indices [[buffer(6)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height) return;
    uint live = (P.guide_mode & 0x1000u) ? P.pad_g0 : 0u;
    uint lane_idx = gid.y * P.width + gid.x;
    uint npx = live ? live : P.width * P.height;
    if (lane_idx >= npx) return;
    uint idx = live ? indices[lane_idx] : lane_idx;
    // Region renders trace several of the full frame's passes at once; their samples are still added in the full
    // frame's groups (sample_group), so every pixel's sums are bit-identical to the full render's.
    uint group = P.sample_group != 0u ? P.sample_group : P.sample_count;
    for (uint k0 = 0u; k0 < P.sample_count; k0 += group)
        wf_resolve_range(P, outs, acc_c, acc_a, acc_n, acc_h, npx, idx, lane_idx, k0, min(k0 + group, P.sample_count));
}

// Compact Pass-3 wavefront raygen & resolve over refine_q[0..n_refine].
kernel void wf_raygen_refine(constant Params &P [[buffer(0)]],
                             constant uint *sobol_t [[buffer(1)]],
                             device const float *ftab [[buffer(2)]],
                             device WfRay *rays [[buffer(3)]],
                             device WfState *states [[buffer(4)]],
                             device WfOut *outs [[buffer(5)]],
                             device uint *q_out [[buffer(6)]],
                             device atomic_uint *ctrl [[buffer(7)]],
                             device const uint *refine_q [[buffer(8)]],
                             device const uint *refine_ctrl [[buffer(9)]],
                             constant uint &refine_base [[buffer(10)]],
                             uint tid [[thread_position_in_grid]]) {
    uint n_ref = refine_ctrl[0];
    bool valid_px = tid < n_ref;
    uint entry = valid_px ? refine_q[tid] : 0u;
    uint pixel_idx = entry & 0xffffffu;
    uint n_px = entry >> 24;
    uint px = pixel_idx % P.width, py = pixel_idx / P.width;
    float W = float(P.width), H = float(P.height);
    float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
    uint sobol_off = P.guide_mode >> 16;
    for (uint k = 0u; k < P.sample_count; k++) {
        uint pid = k * n_ref + tid;
        bool valid = valid_px && (refine_base + k) < n_px;
        uint lane = valid ? 1u : 0u;
        uint off = simd_prefix_exclusive_sum(lane);
        uint tot = simd_sum(lane);
        if (valid) {
            uint si = P.sample_start + k + sobol_off;
            Sampler s = sampler_new(px, py, P.seed, si);
            float4 uc = next4(s, sobol_t);
            float fx = float(px) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
            float fy = float(py) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
            float sx = (2.0f * fx / W - 1.0f) * P.half_w + P.right.w;
            float sy = (1.0f - 2.0f * fy / H) * P.half_h + P.up.w;
            float3 dir = safe_normalize(fwd + right * sx + up * sy);
            float3 o = eye, d = dir;
            if (P.aperture > 0.0f) {
                float2 dd = sample_disk(uc.z, uc.w);
                float3 lens = right * (dd.x * P.aperture) + up * (dd.y * P.aperture);
                float ft = P.focus / max(dot(dir, fwd), 1e-6f);
                float3 pf = eye + dir * ft;
                o = eye + lens;
                d = safe_normalize(pf - o);
            }
            rays[pid].o_skip = float4(clip_primary(P,o,d), as_type<float>(0xffffffffu));
            rays[pid].d_len = float4(d, 0.0f);
            states[pid].tp_mis = float4(1.0f, 1.0f, 1.0f, 0.0f);
            states[pid].aov_minpdf = float4(1.0f, 1.0f, 1.0f, FLT_MAX);
            states[pid].meta = uint4(pixel_idx, si, s.group, (1u << 24) | (1u << 26));
            outs[pid].L = float4(0.0f, 0.0f, 0.0f, 1.0f);
            outs[pid].alb = half4(0.0h);
            outs[pid].nrm = half4(0.0h, 0.0h, 0.0h, 65000.0h);
        }
        uint base = 0u;
        if (simd_is_first() && tot > 0u) {
            base = atomic_fetch_add_explicit(&ctrl[0], tot, memory_order_relaxed);
        }
        base = simd_broadcast_first(base);
        if (valid) {
            q_out[base + off] = pid;
        }
    }
}

kernel void wf_resolve_refine(constant Params &P [[buffer(0)]],
                              device const WfOut *outs [[buffer(1)]],
                              device float4 *acc_c [[buffer(2)]],
                              device float4 *acc_a [[buffer(3)]],
                              device float4 *acc_n [[buffer(4)]],
                              device const uint *refine_q [[buffer(5)]],
                              device const uint *refine_ctrl [[buffer(6)]],
                              device float4 *hist_c [[buffer(7)]],
                              constant uint &refine_base [[buffer(8)]],
                              uint tid [[thread_position_in_grid]]) {
    uint n_ref = refine_ctrl[0];
    if (tid >= n_ref) return;
    uint entry = refine_q[tid];
    uint idx = entry & 0xffffffu;
    uint n_px = entry >> 24;
    float3 sc = float3(0.0f), sa = float3(0.0f), sn = float3(0.0f);
    float sum_lum2 = 0.0f, sum_depth = 0.0f, n_done = 0.0f;
    for (uint k = 0u; k < P.sample_count && (refine_base + k) < n_px; k++) {
        WfOut o = outs[k * n_ref + tid];
        if (o.L.w > 0.5f) {
            float3 c = o.L.xyz;
            sc += c;
            sa += float3(o.alb.xyz);
            sn += float3(o.nrm.xyz);
            sum_depth += float(o.nrm.w);
            float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            sum_lum2 += lum * lum;
            n_done += 1.0f;
        }
    }
    if (n_done > 0.0f) {
        acc_c[idx] += float4(sc, sum_lum2);
        acc_a[idx] += float4(sa, n_done);
        acc_n[idx] += float4(sn, sum_depth);
        float tot_n = max(acc_a[idx].w, 1.0f);
        hist_c[idx] = float4(acc_c[idx].xyz / tot_n, tot_n);
    }
}

// Cycles shared adaptive criterion: half-buffer error and 3x3 neighbour check.
// Host dispatches only at Adaptive::next_stop; stopped pixels never resume.
kernel void adaptive_check(constant Params &P [[buffer(0)]], device const float4 *sum [[buffer(1)]],
    device const float4 *half_sum [[buffer(2)]], device const float4 *aov [[buffer(3)]],
    device const uint *active [[buffer(4)]],device uint *own [[buffer(5)]],device const float4 *normals [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if(i>=P.width*P.height)return;
    if(!active[i]){own[i]=1u;return;}
    float n=max(aov[i].w,1.f);
    float3 c=sum[i].xyz,d=abs(c-2.f*half_sum[i].xyz);
    float err=(d.x+d.y+d.z)/n/(1e-4f+sqrt(max((c.x+c.y+c.z)/n,0.f)));
    if (P.guide_mode & 0x4000u) {
        // Classify the pilot once on the GPU. Retain the full budget on
        // guide discontinuities. Dilate afterwards with the ordinary mask.
        float3 a = aov[i].xyz / n;
        float3 normal = normals[i].xyz / n;
        float z = normals[i].w / n;
        uint x=i % P.width, y=i / P.width;
        bool detail=false;
        for (uint k=0u;k<4u;++k){
            uint j= k==0u ? (x>1?i-2u:i) : k==1u ? (x+2u<P.width?i+2u:i) :
               k==2u ? (y>1?i-2u*P.width:i) : (y+2u<P.height?i+2u*P.width:i);
            float3 dn=normals[j].xyz/n - normal;
            float3 da=aov[j].xyz/n - a;
            detail=detail || dot(dn,dn)>0.0004f || dot(da,da)>0.0009f
                || abs(normals[j].w/n - z)>0.04f*max(abs(z),1e-6f);
        }
        if (P.guide_mode & 0x8000u)
            detail = detail || half_sum[i].w>0.f || maxc(c)>0.00010f*n;
        own[i]=detail ? 0u : 1u;
        return;
    }
    float threshold=P.adaptive_threshold;
    if ((P.guide_mode & 0x2000u) && n >= 128.f && half_sum[i].w == n) {
        // Reject mixed-material footprints, very dark receivers and large
        // relative second moments. Neighbour dilation still follows.
        float lum = dot(c, float3(0.2126f,0.7152f,0.0722f)) / n;
        if (lum > 0.01f && sum[i].w <= 3.25f * n * lum * lum)
            threshold *= 3.f;
    }
    own[i]=err<threshold?1u:0u;
}
kernel void adaptive_dilate(constant Params &P [[buffer(0)]],device const uint *own [[buffer(1)]],
    device uint *active [[buffer(2)]],device atomic_uint *count [[buffer(3)]],device uint *indices [[buffer(4)]],uint2 gid [[thread_position_in_grid]]) {
    bool valid=gid.x<P.width && gid.y<P.height;bool stay=false;
    if(valid){
        uint i=gid.y*P.width+gid.x;
        bool conv=true;
        for(int y=max(0,int(gid.y)-1);y<=min(int(P.height)-1,int(gid.y)+1);++y)
            for(int x=max(0,int(gid.x)-1);x<=min(int(P.width)-1,int(gid.x)+1);++x)
                conv=conv && own[uint(y)*P.width+uint(x)]!=0u;
        stay=active[i]!=0u && !conv;active[i]=stay?1u:0u;
    }
    uint cnt=simd_sum(stay?1u:0u);
    uint base=0;
    if(simd_is_first() && cnt) base=atomic_fetch_add_explicit(count,cnt,memory_order_relaxed);
    if(P.guide_mode & 0x1000u) {
        base=simd_broadcast_first(base);
        uint off=simd_prefix_exclusive_sum(stay ? 1u : 0u);
        if(stay) indices[base+off]=gid.y*P.width+gid.x;
    }
}


// Optional last pass on the opaque, full-frame OIDN result. Average only
// where albedo and normal agree across a nine-pixel footprint. Illuminate
// a plane with a sharp reflection and the local variance suppresses the
// contribution. No guide or colour output from a previous frame is used.
kernel void still_smooth_plane(device const packed_float3 *color [[buffer(0)]],
                               device const packed_float3 *albedo [[buffer(1)]],
                               device const packed_float3 *normal [[buffer(2)]],
                               constant uint2 &size [[buffer(3)]],
                               device packed_float3 *dst [[buffer(4)]],
                               uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * size.x + p.x;
    float3 c = color[i], a = albedo[i], n = normal[i];
    dst[i] = packed_float3(c);
    if (any(p < 4u) || any(p + 4u >= size)) return;
    float3 sum = 0.f, sq = 0.f;
    for (uint y = p.y - 4u; y <= p.y + 4u; y += 2u) {
        for (uint x = p.x - 4u; x <= p.x + 4u; x += 2u) {
            uint j = y * size.x + x;
            float3 da = float3(albedo[j]) - a, dn = float3(normal[j]) - n;
            if (dot(da,da) > 1e-5f || dot(dn,dn) > 1e-5f) return;
            float3 diff = float3(color[j]) - c;
            sum += diff;
            sq += diff * diff;
        }
    }
    float3 mean = sum * 0.04f;
    float sigma = maxc(abs(c)) * 0.065f + 0.0003f;
    float r = maxc(max(sq * 0.04f - mean * mean, 0.f)) / (sigma * sigma);
    dst[i] = packed_float3(c + mean / (1.f + r*r));
}
