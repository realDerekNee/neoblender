// NeoBlender Metal path tracer: a line-by-line port of pathtracer.rs (Cycles-matched shading) that uses the
// GPU's ray-tracing hardware for intersection. Keep it in sync with the CPU tracer; the Rust side checks the
// two agree statistically (tests/gpu_parity).

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

// MatG visibility is [24..28]. Alpha gloss belongs to TexMatG, below its level-map index.
#define MATERIAL_TINTED_GLOSS (1u << 29)
#define MATERIAL_NOISE_BUMP (1u << 30)
#define TEXTURE_ALPHA_GLOSS (1u << 3)
#define PI_F 3.14159265358979323846f
#define TAU_F 6.28318530717958647692f
#define INV_PI_F 0.31830988618379067154f

#ifdef NB_SCENE_GLOSSY
constant uint MAX_DIFFUSE = NB_SCENE_DIFFUSE;
constant uint MAX_TRANSMISSION = NB_SCENE_TRANS;
constant uint MAX_TRANSPARENT = NB_SCENE_TRANSPARENT;
#else
constant uint MAX_DIFFUSE = 4;
constant uint MAX_TRANSMISSION = 12;
constant uint MAX_TRANSPARENT = 8;
#endif
#ifndef NB_REF
#define NB_REF 0
#endif
#ifndef NB_GLASS_WALK
#define NB_GLASS_WALK 0
#endif
#ifndef NB_INLINE_OPAQUE
#define NB_INLINE_OPAQUE 0
#endif
#ifndef NB_CURVES
#define NB_CURVES 0
#endif
#ifndef NB_MATERIALS
#define NB_MATERIALS 0
#endif
#ifndef NB_FIXED_REF
#define NB_FIXED_REF 0
#endif
#ifndef NB_LAYER_MEAN
#define NB_LAYER_MEAN 1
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
#ifdef NB_SCENE_GLOSSY
constant uint MAX_GLOSSY = NB_SCENE_GLOSSY;
constant float CLAMP_INDIRECT = NB_SCENE_CLAMP;
constant float FILTER_GLOSSY = NB_SCENE_FILTER;
#else
#ifndef NB_GLOSSY_LIMIT
#define NB_GLOSSY_LIMIT (NB_RECIPROCAL ? 8u : 4u)
#endif
constant uint MAX_GLOSSY = NB_GLOSSY_LIMIT;
#ifdef NB_CLAMP_VALUE
constant float CLAMP_INDIRECT = NB_CLAMP_VALUE;
#else
constant float CLAMP_INDIRECT = 30.0f;
#endif
#ifdef NB_FILTER_VALUE
constant float FILTER_GLOSSY = NB_FILTER_VALUE;
#else
constant float FILTER_GLOSSY = 1.0f;
#endif
#endif // NB_SCENE_GLOSSY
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
// Only specialized for opt-in still wavefront shading. Principled has
// one lobe per kind. Fixed indices let the compiler eliminate unused
// fields and specialize each evaluation, without changing the mixture.
constant bool FC_FIXED_LOBES [[function_constant(9)]];
// Nonzero only when every analytic light is rectangular. Local entries
// include environment and mesh, which must be checked before lights[idx].
constant uint FC_RECT_ENTRIES [[function_constant(10)]];
constant bool FC_TABLE [[function_constant(15)]];
constant uint FC_ANIM_LIGHTS [[function_constant(16)]];
constant bool FC_MESH_VOLUME [[function_constant(11)]];
constant bool FC_RECT_PROJECTED [[function_constant(12)]];
// Bit 0: random walk, 1: native fibers, 2: object-space Voronoi fields.
// Remove the unused loops and their live traversal state from fused kernels.
constant uint FC_PATH_FEATURES [[function_constant(13)]];
// Opt-in fixed-shutter specialization: plain materials and solid sky, no
// metals, exclusively rectangular emitters, exclusively distant emitters.
constant uint FC_SHUTTER [[function_constant(14)]];
constant uint FEATURES = is_function_constant_defined(FC_SHUTTER) ? FC_SHUTTER : 0u;
constant bool SIMPLE_SURFACES = (FEATURES & 1u) != 0u;
constant bool NO_METAL = (FEATURES & 2u) != 0u;
constant bool ONLY_RECT = (FEATURES & 4u) != 0u;
constant bool ONLY_SUN = (FEATURES & 8u) != 0u;
#if NB_INLINE_OPAQUE
constant bool FC_INLINE_RAYS [[function_constant(17)]];
#endif
// 0 = general. Bounded single scattering uses 1 for uniform density,
// 2 for trilinear buffer reads or 3 for the hardware 3D sampler.
// 4 specializes homogeneous fog for a short, opaque analytic light list.
// All distance and transmittance calculations still use the uniform field.
constant uint FC_FOG_VARIANT [[function_constant(18)]];
constant bool FC_RIG_FOG = FC_FOG_VARIANT == 4u;
constant uint FC_FOG_MODE = FC_RIG_FOG ? 1u : FC_FOG_VARIANT;
#if NB_INLINE_OPAQUE
constant bool FC_SHADE_RAYS = FC_INLINE_RAYS || FC_RIG_FOG;
#else
constant bool FC_SHADE_RAYS = FC_RIG_FOG;
#endif
#ifdef NB_STILL_EXTRAS
// Only the ordinary still wavefront sets this bit, from the current
// scene's Transport. Unrelated kernels retain the dynamic choice.
constant bool FC_WF_DIRECTIONAL [[function_constant(19)]];
constant bool WF_DIRECTIONAL = is_function_constant_defined(FC_WF_DIRECTIONAL) && FC_WF_DIRECTIONAL;
// Only the eligible still wf_shade pipeline needs the primary-emitter tag.
constant bool FC_WF_EMITTERS [[function_constant(20)]];
#endif
#ifdef NB_PACKED_LOBES
// Maximum number of nonempty packed lobes, proven from the material table.
constant uint FC_WF_LOBE_LIMIT [[function_constant(21)]];
constant uint WF_LOBE_LIMIT = is_function_constant_defined(FC_WF_LOBE_LIMIT) ? FC_WF_LOBE_LIMIT : 0u;
// opaque_lobe_limit admits only a coat over a conductor or dielectric.
// Procedural base, roughness and bump do not change the lobe kinds.
// The other packed pipeline has its own material contract.
constant bool WF_PLAIN_OPAQUE = WF_LOBE_LIMIT != 0u && !FC_HAS_TRANSMISSION;
constant bool FC_WF_BUMP_VISIBILITY [[function_constant(22)]];
constant bool WF_BUMP_VISIBILITY = is_function_constant_defined(FC_WF_BUMP_VISIBILITY) ? FC_WF_BUMP_VISIBILITY : false;
#endif

// Keep scalar alignment and member order in sync with pathtracer/transport.rs.
struct Transport {
    uint diffuse, glossy, transmission, transparent;
    float direct, indirect, inv_blur;
    uint caustics, volume, directional, flat_lights, packet_shift;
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
    float4 fog_center, fog_extent; // w = smoke frequency, phase respectively
    uint volume_bounces, grid_offset, grid_steps, liquid_offset;
    float4 liquid_center, liquid_extent, shell_center, shell_extent;
    float4 liquid_s, liquid_a, liquid_guide;
    uint4 limits;     // diffuse, glossy, transmission, use overrides (fused stills only)
    float4 controls;  // RGB sum clamp direct / indirect, glossy blur, filter width ratio
    uint4 curves; // points per strand (0 disables), material, triangle count, point count
    float4 fast_gi; // AO bounces, AO distance, emitter selection mode, filter bank
    uint packed_refine, replay_stride_minus_one, replay_offset, flight_guide;
    uint2 transparency; // source transparent limit, present (zero is meaningful)
    float ao_factor;
    uint strand_colors_start; // objinv row + 1, independent of ray visibility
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
struct TexMatG { uint4 ids0, ids1; float4 factors, slab; };
struct TexTriG { float4 a,b,c; };
struct TexSceneG { uint4 bg; float4 fog,fog_color; };
struct Ctx {
#ifdef NB_PATH_LOG
    device float4 *path_log;
#endif
    texture3d<float> density;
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
inline bool has_mapped_alpha(thread const TexMatG &tm) {
    return (tm.ids1.w & 2u) != 0u || tm.factors.w > 0.f;
}
inline float texture_alpha(thread const Ctx &c,uint tri,float u,float v) {
    uint mid=c.tris[tri].mat;
    float tr=c.mats[mid].p2.y;
    if(FC_HAS_TEXTURE){
        TexMatG tm=c.texmats[mid];
        if(has_mapped_alpha(tm)){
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
    if ((tm.ids1.w & TEXTURE_ALPHA_GLOSS) && b.w>0.f && b.w<1.f)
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
    float cos_theta;
    if (fabs(g) < 1e-3f) {
        cos_theta = 1.0f - 2.0f * u1;
    } else {
        float sq = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cos_theta = clamp((1.0f + g * g - sq * sq) / (2.0f * g), -1.0f, 1.0f);
    }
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
// Grain (proc 6): random value in [0, 1) of the cell containing p (cycles_tex::grain_fac, same integer hash).
inline float grain_fac(float3 p) {
    int3 ci = int3(floor(p));
    uint3 c = uint3(ci);
    uint h = (c.x * 73856093u) ^ (c.y * 19349663u) ^ (c.z * 83492791u);
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return float(h >> 8) * (1.0f / 16777216.0f);
}
inline float eval_height(device const MatG &m, float3 co) {
    switch (m.proc) {
        case 6: return grain_fac(co * m.pscale);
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
        case 6: return float4(grain_fac(co * m.pscale), 0.0f, 0.0f, 0.0f);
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
        case 6: albedo = clamp(base * (1.0f + m.pa * (2.0f * f - 1.0f)), 0.0f, 1.0f); break;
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
    if (eta == 1.f) return float3(1.f);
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
// Ray visibility (Cycles' Ray Visibility), the RayVisibility bits of neoblender-ir. A material's flags bits 2-6 hold
// the ray types that pass through its surfaces; a light's high group byte those that do not see it.
#define WF_DIFFUSE_BIT (1u << 31)
#define RV_CAMERA 1u
#define RV_DIFFUSE 2u
#define RV_GLOSSY 4u
#define RV_TRANSMISSION 8u
#define RV_SHADOW 16u
inline uint mat_hidden(device const MatG &m) { return (m.flags >> 24u) & 31u; }
// The ray type a lobe sends (or takes direct light through): diffuse, glossy, or transmission for glass refraction.
inline uint lobe_ray(uint kind, bool geo_trans) {
    return kind == K_DIFFUSE ? RV_DIFFUSE : (kind == K_GLASS && geo_trans) ? RV_TRANSMISSION : RV_GLOSSY;
}
inline uint label_ray(uint label) {
    return label == L_DIFFUSE ? RV_DIFFUSE : (label == L_GLOSSY || label == L_MIRROR) ? RV_GLOSSY : RV_TRANSMISSION;
}

// tint: metal F0 (Schlick base) or glass transmission tint; unused by the other lobes.
// Filter Glossy broadens the sampled distribution after material setup.
// Its artificial width must not feed the directional energy tables or
// the exit attenuation of an overlying layer. Retain both widths.
struct Lobe { uint kind; float alpha; float eta; float sw; float3 n; float3 tint; float3 weight; float intrinsic; };
#ifdef NB_PACKED_LOBES
inline void set_bump_reference(thread Lobe &l, float3 reference_n) {
    if (l.kind == K_DIFFUSE) {
        // Use the same diffuse masking model as an explicit bump map.
        l.eta = 0.f;
        l.tint = reference_n;
    }
}
#endif
struct Closure {
#if !NB_REF
    bool directional;
    uint caustics;
#endif
#if NB_CURVES
    device const MatG *curve;
#endif
#if NB_RECIPROCAL
    device const float *tab;
#if NB_LAYER_MEAN
    float2 layer_sums; // coat, specular
#endif
#endif
    Lobe lobes[MAX_LOBES]; uint n; float sw_sum; float3 emission; float3 ng; };
inline bool use_directional(thread const Closure &c) {
#if NB_REF
    return false;
#else
#ifdef NB_STILL_EXTRAS
    return WF_DIRECTIONAL || c.directional;
#else
    return c.directional;
#endif
#endif
}
inline uint allowed_caustics(thread const Closure &c) {
#if NB_REF
    return 3u;
#else
    return c.caustics;
#endif
}
// Denoiser-guide accumulation (Cycles: diffuse-ish lobes' albedo, specular chains pass through).
struct Aov { float3 diff_alb; float3 spec_alb; float3 nsum; float sum_w; float nonspec_w; bool weighted; };

inline void push_lobe(thread Closure &c, Lobe l, float3 albedo, float guide_alpha, bool want_aov, thread Aov &aov) {
    if (c.n < MAX_LOBES && l.sw > 0.0f) {
        l.intrinsic = guide_alpha;
        if (FC_FIXED_LOBES) c.lobes[l.kind] = l;
#ifdef NB_PACKED_LOBES
        else if (WF_LOBE_LIMIT != 0u) {
            if (WF_LOBE_LIMIT == 1u || c.n == 0u) c.lobes[0] = l;
            else if (WF_LOBE_LIMIT == 2u || c.n == 1u) c.lobes[1] = l;
            else c.lobes[2] = l;
        }
#endif
        // Plain opaque surfaces have at most metallic, specular and diffuse
        // lobes in that order. Statically address each instead of storing an
        // indexed array of five lobes for the lifetime of the path step.
        else if (SIMPLE_SURFACES) {
            if (c.n == 0u) c.lobes[0] = l;
            else if (c.n == 1u) c.lobes[1] = l;
            else if (!NO_METAL) c.lobes[2] = l;
        } else c.lobes[c.n] = l;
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

#if NB_RECIPROCAL
// exit_layer needs the mean joint transmission. Integrate the specular
// reflection beneath its coat, retaining the same 16 samples and order.
inline float2 layer_sums(device const float *tab, float coat_w, float coat_alpha,
                         bool spec, float spec_alpha, float spec_eta) {
    float coat_sum = 0.f, spec_sum = 0.f;
    for (uint i = 0; i < 16; ++i) {
        float mu = sqrt((float(i) + 0.5f) / 16.f);
        float r = coat_w > 0.f ? layer_reflection(tab, coat_alpha, mu, COAT_IOR) : 0.f;
        coat_sum += r;
        if (spec) spec_sum += (1.f - coat_w * r) * layer_reflection(tab, spec_alpha, mu, spec_eta);
    }
    return float2(coat_sum, spec_sum);
}

#if NB_LAYER_MEAN
// Ordinary materials leave two unused lanes in MatG. Zero requests
// per-hit evaluation, including any dynamically modified parameters.
kernel void prepare_layer_means(device MatG *mats [[buffer(0)]],
                                device const float *tab [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    device MatG &m = mats[i];
    if ((m.flags & ~3u) != 0u) return;
    float cr = saturate(m.p2.x);
    float r = saturate(m.base.w);
    float ior = max(m.p1.y, 1.e-5f);
    float coat = m.p1.w > WEIGHT_CUTOFF ? saturate(m.p1.w) : 0.f;
    bool spec = abs(ior - 1.f) > 1.e-6f;
    float2 sums = layer_sums(tab, coat, cr*cr, spec, r*r, ior);
    m.emis.w = sums.x;
    m.color2.w = sums.y;
}
#endif
#endif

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

#if NB_CURVES
// Coefficients in the private material tail use exactly the same
// sqrt(mu) intervals as tab_e, tab_s_ior and the four-axis coat table.
// The last row is duplicated, so mu = 1 never needs a sentinel read.
inline float4 cached_coat(device const MatG *records, float mu) {
    float x = sqrt(saturate(mu)) * float(TAB_RES - 1);
    uint i = min(uint(x), TAB_RES - 1);
    float t = x-float(i);
    device const MatG &r=records[i];
    return saturate(mix(r.base,r.p1,t) + (t*(1.f-t))*r.p2);
}
#endif

inline Closure build_closure(bool directional, uint caustics, device const MatG &m, device const float *tab, float3 base, float rough_in, float coat_roughness, float surface_ior, float3 n, float3 ng,
                             float3 wi, bool backfacing, float blur, bool want_aov, thread Aov &aov, float metal, float3 emission, bool unlit, float3 sheen_n, float3 coat_n, float gain=1.f, bool second=false, float4 sheen_layer=float4(0), float sheen_rough=.5f, float3 entry_tint=float3(1)) {
    Closure c;
#ifdef NB_PACKED_LOBES
    if (FC_FIXED_LOBES || WF_LOBE_LIMIT != 0u) c = Closure{};
#else
    if (FC_FIXED_LOBES) c = Closure{};
#endif
#if NB_CURVES
    c.curve = nullptr;
    float4 entry_row=0.f;
    uint offset = (m.flags == 0x80000000u) ? uint(m.pa) : 0u;
    if (FC_FIXED_LOBES && !FC_HAS_TEXTURE && offset && rough_in == m.base.w && blur == 0.f &&
        (m.p1.x == 0.f || (metal == 1.f && all(base == m.base.xyz))))
        c.curve = (&m) + offset;
#endif
#if NB_RECIPROCAL
    c.tab = tab;
#if NB_LAYER_MEAN
    c.layer_sums = 0.f;
#endif
#endif
#if NB_REF
    // The host always resolves strict transport independently of .blend
    // settings. Remove both per-closure fields on this shader variant.
    directional = false;
#else
#ifdef NB_STILL_EXTRAS
    directional = WF_DIRECTIONAL || directional;
#endif
    c.directional = directional;
    c.caustics = caustics;
#endif
    bool reciprocal = NB_RECIPROCAL && !directional;
    c.n = 0; c.sw_sum = 0.0f; c.emission = float3(0); c.ng = ng;
    if (FC_HAS_TEXTURE && unlit) {c.emission=emission;return c;}
    float3 w = float3(gain);
    float rough = clamp(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float metallic_in = metal, ior_in = surface_ior, trans_in = m.p1.z, coat_in = second ? m.p2.w : m.p1.w;

#ifdef NB_PACKED_LOBES
    if (!WF_PLAIN_OPAQUE && ((m.flags & 256u) || (second && sheen_layer.w > 0.f))) {
#else
    if ((m.flags & 256u) || (second && sheen_layer.w > 0.f)) {
#endif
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
    if (!SIMPLE_SURFACES && coat_w > WEIGHT_CUTOFF) {
        float3 cn = ensure_valid_specular_reflection(ng, wi, coat_n);
        float cr = clamp(coat_roughness, 0.0f, 1.0f);
        float ca = cr * cr;
        float mu = max(dot(wi, cn), 0.0f);
        float f0 = f0_from_ior(COAT_IOR);
#if NB_CURVES
        if (c.curve) entry_row=cached_coat(c.curve,mu);
        float albedo = c.curve ? entry_row.x :
#else
        float albedo =
#endif
                      reciprocal ? layer_reflection(tab, ca, mu, COAT_IOR)
                              : mix(f0, 1.0f, tab_s_ior(tab, ca, mu, COAT_IOR));
        float3 em = reciprocal ? float3(1.f) : energy_multiplier(tab, ca, mu, float3(fresnel_dielectric_fss(COAT_IOR)));
        float3 cw = w * coat_w;
        Lobe l; l.kind = K_COAT; l.n = cn; l.alpha = max(ca, blur); l.eta = COAT_IOR; l.tint = float3(1);
#if NB_RECIPROCAL && NB_LAYER_MEAN
        if ((m.flags & ~3u) == 0u && gain == 1.f && !second && cr == saturate(m.p2.x))
            c.layer_sums.x = m.emis.w;
#endif
        l.weight = cw * em; l.sw = avg3(cw) * albedo;
        push_lobe(c, l, cw * albedo, ca, want_aov, aov);
        float a = coat_w * albedo;
        w = max(w - a * w, float3(0));
    }
    float coat_entry = w.x;
    if (!SIMPLE_SURFACES && !is_zero(emission)) c.emission = emission * w;

#ifdef NB_PACKED_LOBES
    if (!WF_PLAIN_OPAQUE && (m.flags & 512u)) {
#else
    if (m.flags & 512u) {
#endif
        // Emission was already scaled at extraction for the mesh-light CDF.
        float3 wt = m.color2.xyz * m.color2.w;
        Lobe lt = Lobe{K_TRANSLUCENT,1.f,1.f,avg3(wt),wi,float3(0),wt};
        push_lobe(c, lt, wt, 1.f, want_aov, aov);
        w *= 1.f-m.color2.w;
    }
    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    float mu = max(dot(wi, sn), 0.0f);
    float3 cb = clamp(base, 0.0f, 1.0f);

#ifdef NB_PACKED_LOBES
    if (!WF_PLAIN_OPAQUE && (m.flags & 4096u)) {
#else
    if (m.flags & 4096u) {
#endif
        float3 tint = (m.flags & MATERIAL_TINTED_GLOSS) ? cb : m.color2.xyz;
        float3 reflectance = tint*m.color2.w;
        float3 axis = (m.flags&4194304u) ? ensure_valid_specular_reflection(ng,wi,coat_n) : sn;
        float model = (m.flags&32768u) ? -2.f : -1.f;
        Lobe l = Lobe{K_METAL, max(alpha0,blur), model, avg3(reflectance),axis,tint,float3(m.color2.w)};
        push_lobe(c,l,reflectance,alpha0,want_aov,aov);
        w *= 1.f-m.color2.w;
        ior_in=1.f;
    }
    float metallic = clamp(metallic_in, 0.0f, 1.0f);
    if (!NO_METAL && metallic > WEIGHT_CUTOFF) {
        float3 fss = mix(cb, float3(1.0f), 1.0f / 21.0f);
        float3 em = reciprocal ? float3(1.f) : energy_multiplier(tab, alpha0, mu, fss);
        float3 mw = w * metallic;
        float s = pow(1.0f - mu, 5.0f);
        float3 alb = mix(cb, float3(1.0f), s);
        Lobe l; l.kind = K_METAL; l.n = sn; l.alpha = max(alpha0, blur); l.eta = 1.0f; l.tint = cb;
#ifdef NB_PACKED_LOBES
        if (!WF_PLAIN_OPAQUE && (m.flags & 32u)) {
#else
        if (m.flags & 32u) {
#endif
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
#if NB_CURVES && NB_MATERIALS
        // No remaining substrate, even if the conductor is covered.
        if (FC_FIXED_LOBES && metallic == 1.f) return c;
#endif
        w *= (1.0f - metallic);
    }

    float ior = max(ior_in, 1e-5f);
    float trans = clamp(trans_in, 0.0f, 1.0f);
    if (FC_HAS_TRANSMISSION && trans > WEIGHT_CUTOFF) {
        float3 tw = w * trans;
        float3 tint_t = sqrt(cb);
        if (FC_HAS_TEXTURE && !backfacing) tint_t *= entry_tint;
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
        float layer =
#if NB_CURVES
            c.curve ? entry_row.y :
#endif
            reciprocal ? layer_reflection(tab, alpha0, mu, ior)
                             : albedo * em.x * tab_e(tab, alpha0, mu).x;
        Lobe l; l.kind = K_SPEC; l.n = sn; l.alpha = max(alpha0, blur); l.eta = ior;
        l.tint = (m.flags & (524288u | 128u)) ? coat_n : float3(0);
#if NB_RECIPROCAL && NB_LAYER_MEAN
        // Intrinsic roughness drives the integral, even after Filter Glossy.
        // A map, a mixed closure or a missing coat can change the joint term.
        float static_r = saturate(m.base.w);
        if ((m.flags & ~3u) == 0u && gain == 1.f && !second &&
            alpha0 == static_r * static_r && ior == max(m.p1.y, 1.e-5f) &&
            (coat_w <= WEIGHT_CUTOFF || c.layer_sums.x > 0.f))
            c.layer_sums.y = m.color2.w;
#endif
        l.weight = w * em; l.sw = avg3(w) * layer;
        float escaped = layer;
        if (reciprocal && coat_w > WEIGHT_CUTOFF) {
            float cr = saturate(m.p2.x);
            float blocked =
#if NB_CURVES
                c.curve ? entry_row.z :
#endif
                coat_loss(tab, alpha0, mu, ior, cr * cr).x;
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
inline float bump_visibility(float3 reference,float3 normal,float3 wo) {
    if (is_zero(reference)) return 1.f;
    float z=dot(reference,wo), alignment=dot(reference,normal);
    if (z*alignment<0.f) return 0.f;
    if (abs(alignment)>=1.f || abs(z)>=1.f) return 1.f;
    if (abs(z)<1.e-6f) return 0.f;
    float a2=saturate(.125f*(1.f/max(1.e-12f,alignment*alignment)-1.f));
    return 1.f/(1.f+ggx_lambda(z,a2));
}
inline float4 eval_lobe(thread const Lobe &l, float3 wi, float3 wo, bool geo_trans, bool directional = false) {
    if (l.kind != K_DIFFUSE && l.kind <= K_GLASS && l.alpha == 0.f) return float4(0);
    float3 n = l.n;
#ifdef NB_PACKED_LOBES
    if (!WF_PLAIN_OPAQUE) {
#endif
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
#ifdef NB_PACKED_LOBES
    }
#endif
    if (l.kind == K_DIFFUSE) {
        if (geo_trans) return float4(0);
        float c = dot(n, wo);
        if (c <= 0.0f) return float4(0);
        // GGX masking changes the value, never the proposal density.
        float shadow=l.eta==0.f ? bump_visibility(l.tint,n,wo) : 1.f;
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
        if (!NO_METAL && l.kind == K_METAL) {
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
    // Directional closures already apply their entrance attenuation in build_closure.
    // Match the CPU compensated_lobe and the sampled-direction path. Only the
    // reciprocal model needs a second, normalized exit attenuation.
    if (use_directional(c) || kind == K_COAT) return 1.f;
    float exit = 1.f, coat_w = 0.f, coat_alpha = 0.f, spec_alpha = 0.f, spec_eta = 1.f;
    bool spec = false;
    float returned_mean = 0.f;
    for (uint i = 0; i < (FC_FIXED_LOBES ? 2u : c.n); ++i) {
        uint slot = FC_FIXED_LOBES ? (i == 0u ? K_COAT : K_SPEC) : i;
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
    float2 sums;
#if NB_LAYER_MEAN
    if ((coat_w > 0.f) == (c.layer_sums.x > 0.f) && (!spec || c.layer_sums.y > 0.f)) {
        sums = float2(c.layer_sums.x, spec ? c.layer_sums.y : 0.f);
    } else
#endif
    {
        sums = layer_sums(c.tab, coat_w, coat_alpha, spec, spec_alpha, spec_eta);
    }
    float mean = 1.f - coat_w * (sums.x / 16.f) - sums.y / 16.f + returned_mean;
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

#if NB_CURVES && NB_MATERIALS
inline float3 metal_direction(device const MatG *curve, float mu) {
    float x=sqrt(saturate(mu))*float(TAB_RES-1);
    uint i=min(uint(x),TAB_RES-1);
    return mix(curve[i].base.xyz,curve[i].p1.xyz,x-float(i));
}
#endif

inline float4 compensated_lobe(thread const Closure &c, thread const Lobe &l, float3 wi, float3 wo, bool trans) {
    float4 r = eval_lobe(l, wi, wo, trans, use_directional(c));
    if (l.kind > K_GLASS) return r;
    if (l.kind == K_GLASS && !(allowed_caustics(c) & (trans ? 2u : 1u))) return float4(0);
    if (use_directional(c)) return r;
    float2 loss = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));
    float p = min(loss.x, 0.9f);
    r.w *= 1.f - p;
    float mu = trans ? -dot(l.n, wo) : dot(l.n, wo);
    if (l.kind == K_METAL) {
        if (!trans && mu > 0.f && l.intrinsic > 1.e-4f) {
            r.w += p * mu * INV_PI_F;
#if NB_CURVES && NB_MATERIALS
            if (c.curve) {
                r.xyz *= metal_direction(c.curve,dot(l.n,wi)) * metal_direction(c.curve,mu);
            } else
#endif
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
    return r;
}

#if NB_FIXED_REF
// Fixed slots share exactly the reciprocal exit factors of the generic loop.
template<uint K>
inline void add_fixed_ref(thread const Closure &c, float3 wi, float3 wo, bool trans,
                          thread float3 &f, thread float &pdf) {
    Lobe l = c.lobes[K];
    if (l.sw <= 0.f) return;
    l.kind = K; // push_lobe's fixed-slot invariant
    float4 r = compensated_lobe(c, l, wi, wo, trans);
    f += r.xyz * exit_layer(c, K, wo);
    pdf += l.sw * r.w;
}
#endif
#ifdef NB_STILL_EXTRAS
// The still-only variant respects light visibility even on fixed slots.
template<uint K>
inline void add_still_ref(thread const Closure &c, float3 wi, float3 wo, bool trans,
                          thread float3 &f, thread float &pdf, uint hidden) {
    Lobe l = c.lobes[K];
    if (l.sw <= 0.f || (lobe_ray(K, trans) & hidden) != 0u) return;
    l.kind = K; // push_lobe's fixed-slot invariant
    float4 r = compensated_lobe(c, l, wi, wo, trans);
    f += r.xyz * exit_layer(c, K, wo);
    pdf += l.sw * r.w;
}
#endif
#endif

inline void add_lobe(thread const Lobe &l, float3 wi, float3 wo, bool trans,
                     thread float3 &f, thread float &pdf) {
    if (l.sw > 0.f) {
        float4 r = eval_lobe(l, wi, wo, trans);
        f += r.xyz;
        pdf += l.sw * r.w;
    }
}

inline float4 eval_closure(thread const Closure &c, float3 wi, float3 wo, uint sampled=0xffffffffu,
                           thread float *diffuse_share=nullptr, uint hidden=0u) {
    bool geo_trans = dot(c.ng, wo) < 0.0f;
#ifdef NB_STILL_SIMPLE_DIFFUSE
    // Every eligible lobe evaluates to zero across the surface. The sole
    // diffuse case has unit exit attenuation and still uses its actual
    // proposal weight. Keep multiply/divide order and light visibility.
    if (WF_PLAIN_OPAQUE && !diffuse_share) {
        if (geo_trans) return float4(0);
        if (c.n == 1u && c.lobes[0].kind == K_DIFFUSE) {
            if (hidden & RV_DIFFUSE) return float4(0);
            Lobe l = c.lobes[0];
            l.kind = K_DIFFUSE;
            float4 r = eval_lobe(l, wi, wo, false, true);
            return float4(r.xyz, c.sw_sum > 0.f ? (l.sw * r.w) / c.sw_sum : 0.f);
        }
    }
#endif
    float3 f = float3(0);
    float pdf = 0.0f;
    float diffuse_pdf = 0.f;
    bool behind_spec = FC_FIXED_LOBES && c.lobes[K_SPEC].sw>0.f && sampled!=K_SPEC &&
        dot(c.lobes[K_SPEC].tint,wo)*dot(c.lobes[K_SPEC].tint,c.lobes[K_SPEC].n)<0.f;
#if NB_RECIPROCAL
#ifdef NB_STILL_EXTRAS
    if (WF_DIRECTIONAL && FC_FIXED_LOBES && !diffuse_share) {
        // Match the packed closure's insertion order for both NEE and
        // the sampled direction. Respect each light's visibility mask.
        add_still_ref<K_COAT>(c, wi, wo, geo_trans, f, pdf, hidden);
        add_still_ref<K_METAL>(c, wi, wo, geo_trans, f, pdf, hidden);
        if (FC_HAS_TRANSMISSION) add_still_ref<K_GLASS>(c, wi, wo, geo_trans, f, pdf, hidden);
        if (!behind_spec) add_still_ref<K_SPEC>(c, wi, wo, geo_trans, f, pdf, hidden);
        add_still_ref<K_DIFFUSE>(c, wi, wo, geo_trans, f, pdf, hidden);
    } else
#endif
#if NB_FIXED_REF
    if (FC_FIXED_LOBES && !diffuse_share && !hidden) {
        // Same numeric slot order as the physical loop below.
        add_fixed_ref<K_DIFFUSE>(c, wi, wo, geo_trans, f, pdf);
        if (!behind_spec) add_fixed_ref<K_SPEC>(c, wi, wo, geo_trans, f, pdf);
        add_fixed_ref<K_METAL>(c, wi, wo, geo_trans, f, pdf);
        add_fixed_ref<K_COAT>(c, wi, wo, geo_trans, f, pdf);
        if (FC_HAS_TRANSMISSION) add_fixed_ref<K_GLASS>(c, wi, wo, geo_trans, f, pdf);
    } else
#endif
#ifdef NB_PACKED_LOBES
    for (uint i = 0; i < (FC_FIXED_LOBES ? MAX_LOBES : WF_LOBE_LIMIT ? WF_LOBE_LIMIT : c.n); ++i) {
#else
    for (uint i = 0; i < (FC_FIXED_LOBES ? MAX_LOBES : c.n); ++i) {
#endif
        if (c.lobes[i].sw <= 0.f) continue;
        if (hidden != 0u && (lobe_ray(c.lobes[i].kind, geo_trans) & hidden) != 0u) continue;
        if (c.lobes[i].kind==K_SPEC && i!=sampled &&
            dot(c.lobes[i].tint,wo)*dot(c.lobes[i].tint,c.lobes[i].n)<0.f) continue;
        float4 r = compensated_lobe(c, c.lobes[i], wi, wo, geo_trans);
        f += r.xyz * exit_layer(c, c.lobes[i].kind, wo);
        pdf += c.lobes[i].sw * r.w;
        if (diffuse_share) {
            uint k = c.lobes[i].kind;
            if (k==K_DIFFUSE || k==K_SHEEN || k==K_CONE) diffuse_pdf += c.lobes[i].sw * r.w;
        }
    }
#else
    if (FC_FIXED_LOBES && hidden == 0u) {
        // Preserve both evaluation and CDF order from build_closure.
        add_lobe(c.lobes[K_COAT], wi, wo, geo_trans, f, pdf);
        add_lobe(c.lobes[K_METAL], wi, wo, geo_trans, f, pdf);
        if (FC_HAS_TRANSMISSION) add_lobe(c.lobes[K_GLASS], wi, wo, geo_trans, f, pdf);
        if (!behind_spec) add_lobe(c.lobes[K_SPEC], wi, wo, geo_trans, f, pdf);
        add_lobe(c.lobes[K_DIFFUSE], wi, wo, geo_trans, f, pdf);
    } else if (SIMPLE_SURFACES && !diffuse_share && !FC_HAS_TEXTURE) {
        if(c.n > 0u) {
            float4 r = eval_lobe(c.lobes[0],wi,wo,geo_trans);
            f += r.xyz;
            pdf += c.lobes[0].sw * r.w;
        }
        if(c.n > 1u) {
            float4 r = eval_lobe(c.lobes[1],wi,wo,geo_trans);
            f += r.xyz;
            pdf += c.lobes[1].sw * r.w;
        }
        if(!NO_METAL && c.n > 2u) {
            float4 r = eval_lobe(c.lobes[2],wi,wo,geo_trans);
            f += r.xyz;
            pdf += c.lobes[2].sw * r.w;
        }
    } else for (uint i = 0; i < (FC_FIXED_LOBES ? MAX_LOBES : c.n); i++) {
        // A dielectric reflection may leak through the displaced surface
        // when evaluated for a light or another BSDF sample. Cycles only
        // applies the side test here, not to a sampled glossy lobe.
        if (c.lobes[i].kind==K_SPEC && i!=sampled &&
            dot(c.lobes[i].tint,wo)*dot(c.lobes[i].tint,c.lobes[i].n)<0.f) continue;
        if (c.lobes[i].sw <= 0.f || (lobe_ray(c.lobes[i].kind, geo_trans) & hidden) != 0u) continue;
        float4 r = eval_lobe(c.lobes[i], wi, wo, geo_trans);
        f += r.xyz;
        pdf += c.lobes[i].sw * r.w;
        if (diffuse_share) {
            uint k=c.lobes[i].kind;
            if (k==K_DIFFUSE || k==K_SHEEN || k==K_CONE) diffuse_pdf += c.lobes[i].sw * r.w;
        }
    }
#endif
    // Conditional probability of L_DIFFUSE given the sampled direction.
    if (diffuse_share) *diffuse_share = pdf>0.f ? saturate(diffuse_pdf/pdf) : 0.f;
    return float4(f, c.sw_sum > 0.0f ? pdf / c.sw_sum : 0.0f);
}

// A zero-width single glass lobe samples a discrete mass, not a GGX
// density. Keep the random dimension and the Fresnel probability unchanged.
inline bool delta_glass(constant Params &P, thread const Closure &c) {
    return FC_HAS_TRANSMISSION && (P.guide_mode & 0x40u) && c.n == 1u &&
           c.lobes[0].kind == K_GLASS && c.lobes[0].alpha == 0.f && c.lobes[0].eta != 1.f;
}
inline bool sample_delta_glass(thread const Closure &c, float3 wi, float u,
                              thread float3 &wo, thread float3 &f, thread float &mass, thread uint &label) {
    Lobe l = c.lobes[0];
    float chi = dot(wi, l.n);
    if (chi <= 0.f) return false;
    if (l.eta == 1.f) {
        wo = -wi; f = l.weight*l.tint; mass = 1.f; label = L_STRAIGHT;
        return true;
    }
    float2 fc = fresnel_dielectric(chi, l.eta);
    float3 tr = l.tint * (1.f - fc.x);
    float pr = fc.x / max(fc.x + avg3(tr), 1e-12f);
    if (u < pr) {
        wo = l.n * (2.f * chi) - wi;
        f = l.weight * fc.x;
        mass = pr;
        label = L_GLOSSY;
    } else {
        float inv = 1.f / l.eta;
        wo = safe_normalize(l.n * (chi * inv - fc.y) - wi * inv);
        f = l.weight * tr;
        mass = 1.f - pr;
        label = L_TRANSMIT;
    }
    return mass > 0.f && ((label == L_TRANSMIT) == (dot(c.ng, wo) < 0.f));
}

inline Lobe pick_lobe(thread const Closure &c, float target, thread uint &li) {
    li = 0u;
#ifdef NB_PACKED_LOBES
    if (WF_LOBE_LIMIT == 1u) return c.lobes[0];
    if (WF_LOBE_LIMIT == 2u || WF_LOBE_LIMIT == 3u) {
        if (c.n == 1u || target < c.lobes[0].sw) return c.lobes[0];
        if (WF_LOBE_LIMIT == 3u && c.n == 3u && !(target < c.lobes[0].sw + c.lobes[1].sw)) {
            li = 2u;
            return c.lobes[2];
        }
        li = 1u;
        return c.lobes[1];
    }
#endif
    if (FC_FIXED_LOBES) {
        // A rounded target can equal sw_sum. Fall back to the last
        // non-empty lobe, just as in the packed array.
        float acc = 0.f;
        Lobe l = c.lobes[K_COAT];
        acc += l.sw;
        if (target < acc) return l;
        if (c.lobes[K_METAL].sw > 0.f) {
            l = c.lobes[K_METAL];
            acc += l.sw;
            if (target < acc) return l;
        }
        if (FC_HAS_TRANSMISSION && c.lobes[K_GLASS].sw > 0.f) {
            l = c.lobes[K_GLASS];
            acc += l.sw;
            if (target < acc) return l;
        }
        if (c.lobes[K_SPEC].sw > 0.f) {
            l = c.lobes[K_SPEC];
            acc += l.sw;
            if (target < acc) return l;
        }
        return c.lobes[K_DIFFUSE].sw > 0.f ? c.lobes[K_DIFFUSE] : l;
    }
    float acc = 0.0f;
    Lobe l;
    if (SIMPLE_SURFACES) {
        l = c.lobes[0];
        acc += l.sw;
        if (c.n > 1u && !(target < acc)) {
            li = 1u;
            l = c.lobes[li];
            acc += l.sw;
            if (!NO_METAL && c.n > 2u && !(target < acc)) { li = 2u; l = c.lobes[li]; }
        }
    } else {
        li = c.n - 1;
        for (uint i = 0; i < c.n; i++) {
            acc += c.lobes[i].sw;
            if (target < acc) { li = i; break; }
        }
        l = c.lobes[li];
    }
    return l;
}

inline bool sample_closure(thread const Ctx &ctx, thread const Closure &c, float3 wi, float4 u, float3 p, float4 guide, thread float3 &wo, thread float3 &f, thread float &pdf, thread uint &label) {
    if (c.n == 0 || c.sw_sum <= 0.0f) return false;
    float target = u.x * c.sw_sum;
    uint li;
    Lobe l = pick_lobe(c, target, li);
    if (FC_FIXED_LOBES) li = l.kind;
    if (l.kind == K_METAL && l.alpha == 0.f) {
        float cosine = saturate(dot(wi, l.n));
        wo = 2.f * cosine * l.n - wi;
        f = l.weight * mix(l.tint, float3(1.f), pow(1.f - cosine, 5.f));
        pdf = l.sw / c.sw_sum;
        label = L_MIRROR;
        return dot(c.ng, wo) > 0.f;
    }
    if (FC_HAS_TRANSMISSION && l.kind == K_GLASS && l.eta == 1.f) {
        if (!(allowed_caustics(c) & 2u)) return false;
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
        if (l.kind == K_GLASS && !(allowed_caustics(c) & (label == L_REFRACT ? 2u : 1u))) return false;
        f = l.weight * value;
#if NB_RECIPROCAL
        if (!use_directional(c)) f *= exit_layer(c,l.kind,wo);
#endif
        return true;
    }
    float correction = 1.f;
    float3 t, b;
    make_frame(l.n, t, b);
#if NB_RECIPROCAL
    float2 loss = use_directional(c) ? float2(0.f) : residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));
    float prob = min(loss.x, 0.9f);
    if (u.y < prob) {
        wo = to_world(sample_cos_hemisphere(u.y / prob, u.z), t, b, l.n);
        label = L_GLOSSY;
    } else
#endif
#ifdef NB_PACKED_LOBES
    if (!WF_PLAIN_OPAQUE && l.kind == K_FIBER) {
#else
    if (l.kind == K_FIBER) {
#endif
        wo=fiber_sample(l,wi,u,label);
#ifdef NB_PACKED_LOBES
    } else if (!WF_PLAIN_OPAQUE && l.kind == K_TRANSLUCENT) {
#else
    } else if (l.kind == K_TRANSLUCENT) {
#endif
        wo = -to_world(sample_cos_hemisphere(u.y,u.z),t,b,l.n);
        label = L_TRANSMIT;
#ifdef NB_PACKED_LOBES
    } else if (!WF_PLAIN_OPAQUE && l.kind == K_SHEEN) {
#else
    } else if (l.kind == K_SHEEN) {
#endif
        float3 axis = wi - l.n*dot(l.n,wi);
        if (dot(axis,axis) > 1.e-9f) { t = normalize(axis); b = cross(l.n,t); }
        float3 v = sample_cos_hemisphere(u.y,u.z);
        wo = safe_normalize(t*(v.x-l.eta*v.z) + b*v.y + l.n*(l.alpha*v.z));
        label = L_DIFFUSE;
#ifdef NB_PACKED_LOBES
    } else if(!WF_PLAIN_OPAQUE && l.kind==K_CONE){
#else
    } else if(l.kind==K_CONE){
#endif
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
    if (SIMPLE_SURFACES || (c.P->env_solid & 1u) != 0u) return c.P->env_solid_color.xyz * c.P->env_strength;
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
    if (SIMPLE_SURFACES || (c.P->env_solid & 1u) != 0u) return 1.0f / (4.0f * PI_F);
    float2 uv = dir_to_uv(d);
    uv.x -= c.P->env_solid_color.w;
    uv.x -= floor(uv.x);
    uint i = min(uint(uv.x * float(c.P->env_w)), c.P->env_w - 1);
    uint j = min(uint((1.0f - uv.y) * float(c.P->env_h)), c.P->env_h - 1);
    return env_pdf_texel(c, i, j);
}
inline bool env_sample(thread const Ctx &c, float u1, float u2, float coin, thread float3 &d, thread float3 &le, thread float &pdf) {
    if (env_black(c)) return false;
    if (SIMPLE_SURFACES || (c.P->env_solid & 1u) != 0u) {
        float z = 1.0f - 2.0f * u1;
        float r = sqrt(max(1.0f - z * z, 0.0f));
        float phi = TAU_F * u2;
        d = float3(r * cos(phi), r * sin(phi), z);
        le = env_eval(c, d);
        pdf = 1.0f / (4.0f * PI_F);
        return true;
    }
    uint w = c.P->env_w, h = c.P->env_h;
    // A single 24-bit draw cannot address every 8K texel, let alone
    // supply an alias decision too. Pick the axes independently, keeping
    // the sub-texel fractions for jitter and a separate draw for the coin.
    float sx = u1 * float(w), sy = u2 * float(h);
    uint col = min(uint(sx), w - 1u), row_index = min(uint(sy), h - 1u);
    uint idx = row_index * w + col;
    AliasEntry e = c.env_alias[idx];
    uint k = coin < e.prob ? idx : e.alias;
    float fx = sx - float(col);
    u2 = sy - float(row_index);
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
    if(c.P->limits.w<=1u) return env_sample(c,u.y,u.z,u.w,d,le,pdf);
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
    } else {
        // Condition on the chosen interval. A zero-weight portal falls
        // back to the environment from the lower interval as well.
        float coin = u.w < mass ? u.w / mass : (u.w - mass) / (1.f - mass);
        if(!env_sample(c,u.y,u.z,min(coin,.99999994f),d,le,pdf)) return false;
    }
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
inline float primary_clip_distance(constant Params &P, float3 d) {
    return P.eye.w > 0.f ? P.eye.w / max(dot(P.fwd.xyz,d), 1.e-6f) : 0.f;
}
inline float3 clip_primary(constant Params &P, float3 o, float3 d) {
    return P.eye.w>0.f ? o + d*primary_clip_distance(P,d) : o;
}
struct LightSample { float reference_ratio; float3 dir; float dist; float3 le; float pdf; bool mis; bool unshadowed; uint group; uint emitter; uint hidden; };

constant uint MAX_LOCAL_LIGHTS = 16u;
constant float LIGHT_MIX_FLOOR = 0.02f;

inline float lum3(float3 v) { return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z; }

// Local irradiance estimate [W/m^2] of light entry `idx` at world point `p`.
// Matches CPU `light_local_weight` identically so CPU/Metal parity and MIS stay exact.
inline float light_local_weight(thread const Ctx &c, float3 p, uint idx) {
    if (int(idx) == c.P->env_entry) {
        return c.P->light_irrad.x;
    }
    if (!SIMPLE_SURFACES && int(idx) == c.P->mesh_entry) {
        float mr = c.P->mesh_sphere.w;
        float d = max(length(c.P->mesh_sphere.xyz - p) - mr, max(mr, 0.25f));
        return c.P->light_irrad.y / (4.0f * PI_F * d * d);
    }
    LightG l = c.lights[idx];
    if (FC_RECT_ENTRIES != 0u || ONLY_RECT || (!ONLY_SUN && l.kind == 0u)) {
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
    if (!ONLY_SUN && l.kind == 1u) {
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
    uint n = FC_RECT_ENTRIES != 0u ? FC_RECT_ENTRIES : (FC_ANIM_LIGHTS ? FC_ANIM_LIGHTS : c.P->n_sel);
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
    uint n = FC_RECT_ENTRIES != 0u ? FC_RECT_ENTRIES : (FC_ANIM_LIGHTS ? FC_ANIM_LIGHTS : c.P->n_sel);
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
    uint stop=c.lights[idx].has_spot>>3u;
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
    out.hidden = 0u;
    out.reference_ratio = c.P->transport.flat_lights && psel>0.f ? c.sel_pdf[idx]/psel : 1.f;
    out.group = !FC_LIGHTMIX ? 0u : int(idx) == c.P->env_entry ? 0u :
        (int(idx) == c.P->mesh_entry ? 1u : (c.lights[idx].group & 0xffffffu));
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
    if (!SIMPLE_SURFACES && int(idx) == c.P->mesh_entry) {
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
            // Constant coverage is baked into ml.le. Only mapped emitters
            // need the local opaque fraction at this draw. Keep the MIS PDF.
            if (has_mapped_alpha(tm)) out.le *= 1.f - texture_alpha(c,ml.tri,a,b);
        }
        out.hidden = mat_hidden(c.mats[c.tris[ml.tri].mat]);
        return true;
    }
    LightG l = c.lights[idx];
    out.hidden = l.group >> 24u;
    if (FC_RECT_ENTRIES != 0u || ONLY_RECT || (!ONLY_SUN && l.kind == 0u)) {
        float3 cc = l.a.xyz, au = l.b.xyz, av = l.c.xyz, ln = l.d.xyz;
        float lu = l.a.w, lv = l.b.w;
        if (dot(p - cc, ln) <= 0.0f) return false;
        float3 q;
        float pdf = rect_sample(p, cc, au, lu, av, lv, true, u.y, u.z, q);
        if (pdf <= 0.0f) return false;
        float3 to = q - p;
        float dist = length(to);
        if (dist <= 1e-7f) return false;
        out.dir = to / dist; out.dist = dist; out.le = rect_radiance(l, dist); out.pdf = pdf * psel;
        out.mis = !(l.has_spot&4u) && !(c.P->limits.w && (c.P->guide_mode&16u));
        return true;
    }
    if (!ONLY_SUN && l.kind == 1u) {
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

// A receiver-facing proposal for short rectangle lists. Keep the original
// selection PMF in the MIS heuristic on *both* techniques. The proposal
// has at least a quarter of its support even at grazing angles. One light
// is evaluated and one visibility query is issued, as in the local path.
inline bool projected_emitter(thread const Ctx &c, float3 p, float3 normal,
                              float4 u, thread LightSample &out) {
    float2 weights[8];
    float2 total=0.f;
    uint count=0u, last=0u;
    for(uint i=0u;i<FC_RECT_ENTRIES;i++) {
        float w=light_local_weight(c,p,i);
        float proj=1.f;
        if(i<c.P->n_lights && int(i)!=c.P->mesh_entry && int(i)!=c.P->env_entry && w>0.f) {
            LightG l=c.lights[i];
            float3 v=l.a.xyz-p;
            float w2=max(dot(v,v),1.e-12f);
            // Soften the horizon by the apparent emitter size. Preserve a
            // broad proposal for the environment and emissive meshes.
            float inv=rsqrt(w2+l.d.w);
            proj=clamp(dot(normal,v)*inv + 0.4f*sqrt(l.d.w)*inv,0.f,1.f);
        }
        weights[i]=float2(w,w*proj);
        if(w>0.f) {total+=weights[i]; count+=1; last=i;}
    }
    if(count==0u || !(total.x>0.f)) return false;
    float floor_p=LIGHT_MIX_FLOOR/float(count);
    float sum=0.f;
    for(uint i=0u;i<FC_RECT_ENTRIES;i++) {
        float2 v=weights[i];
        if(v.x<=0.f) continue;
        float original=(1.f-LIGHT_MIX_FLOOR)*(v.x/total.x)+floor_p;
        float facing=total.y>0.f ? (1.f-LIGHT_MIX_FLOOR)*(v.y/total.y)+floor_p : original;
        float prob=0.25f*original+0.75f*facing;
        sum+=prob;
        if(u.x<sum || i==last) {
            if(!sample_emitter(c,p,u,i,original,out)) return false;
            out.le*=original/prob;
            return true;
        }
    }
    return false;
}

inline bool sample_light(thread const Ctx &c, float3 p, float4 u, thread LightSample &out,
                         float3 normal, thread const Sampler &s,bool primary,GuideLobe guide) {
    uint idx=0u;
    float psel=0.f;
    uint mode=uint(c.P->light_irrad.w);
    if (!FC_GRID || mode==0u) {
        if (FC_RECT_PROJECTED && primary && guide.rough>=0.3f && guide.metal<0.35f)
            return projected_emitter(c,p,normal,u,out);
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
// One budget across both acceleration structures and all nested candidate
// searches of a ray. Native intersector.intersect() is opaque to MSL.
// A cutoff kills the ray, never a miss that would inject environment light.
constant uint QUERY_LIMIT = 4096u;
constant uint BOUNCE_LIMIT = 64u;
// packed_refine bit zero belongs to video. Stills store the aligned
// counter byte offset and a sort bit here, independent of guide_mode.
constant uint SORT_OPAQUE = 2u;
constant uint HDR_PATH_GUIDE = 1u;

// Only the auxiliary input is range-limited for storage. Keep the path
// throughput before converting to half, including transmitted emitters.
inline half4 wf_path_guide(constant Params &P, float3 tp, float3 value) {
    float3 guide = (P.replay_stride_minus_one & HDR_PATH_GUIDE)
        ? min(tp * value, float3(65504.f))
        : tp * min(value, float3(4.f));
    return half4(half3(guide), 0.0h);
}
inline void record_limit(device atomic_uint *counts, uint index) {
    if (counts && atomic_fetch_add_explicit(counts + index, 1u, memory_order_relaxed) == 0xffffffffu)
        atomic_store_explicit(counts + 3u, 1u, memory_order_relaxed);
}
inline device atomic_uint *wf_limits(constant Params &P, device atomic_uint *ctrl) {
    uint offset = P.packed_refine >> 2;
    return offset ? ctrl + offset : nullptr;
}
inline float4 aborted_hit() { return float4(-1.f, 0.f, 0.f, as_type<float>(0xffffffffu)); }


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
// Overlap is not a hit. Exclude only the source primitive during traversal.
// As in Cycles, keep the point if this *direction* projects back into the
// source triangle. A ray on a shared edge needs the usual offset instead.
inline float3 overlay_origin(TriV tri, float3 p, float3 dir, float3 ng) {
    float3 a = tri.v0.xyz - p;
    float3 b = (tri.v0.xyz + tri.e1.xyz) - p;
    float3 c = (tri.v0.xyz + tri.e2.xyz) - p;
    float3 edges = float3(dot(dir, cross(a + b, b - a)),
                          dot(dir, cross(b + c, c - b)),
                          dot(dir, cross(c + a, a - c)));
    float eps = FLT_EPSILON * abs(edges.x + edges.y + edges.z);
    bool interior = eps > 0.f && (min(edges.x, min(edges.y, edges.z)) >= eps || maxc(edges) <= -eps);
    return interior ? p : offset_ray(p, dot(ng, dir) >= 0.f ? ng : -ng);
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

__attribute__((noinline)) HitG paired_boundary(thread const Accels &A, thread const Ctx &c, float3 p, uint source, thread uint &left) {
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
            if (--left == 0u) { q.abort(); return HitG{}; }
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
__attribute__((noinline)) HitG exact_surface_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri, thread uint &left) {
    HitG out;
    out.hit = false;
    float tmax = INFINITY;

    uint skip = skip_tri & SURFACE_TRI_MASK;
    bool source_alpha = FC_HAS_TRANSPARENT && (skip_tri & SOURCE_ALPHA_BIT) != 0u;
    HitG partner;partner.hit=false;
    if(c.tris[skip].gn.w>1.5f) partner=paired_boundary(A,c,o,skip, left);
    if (!left) return HitG{};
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
                        if (--left == 0u) { q.abort(); return HitG{}; }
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
                        if (--left == 0u) { q.abort(); return HitG{}; }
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
inline HitG closest_hit_hw(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, float tmin = 0.f) {
    HitG out;
    out.hit = false;
    float tmax = INFINITY;
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    if (c.P->n_opaque > 0u) {
        auto h = it.intersect(ray(o, d, tmin, tmax), A.opaque);
        if (h.type == intersection_type::triangle) {
            out.hit = true; out.t = h.distance; tmax = h.distance;
            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
            out.tri = c.prim_to_tri[h.primitive_id];
        }
    }
    if (FC_HAS_TRANSPARENT && c.P->has_transparent != 0u) {
        auto h = it.intersect(ray(o, d, tmin, tmax), A.transp);
        if (h.type == intersection_type::triangle && h.distance < tmax) {
            out.hit = true; out.t = h.distance;
            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
            out.tri = c.prim_to_tri[c.P->n_opaque + h.primitive_id];
        }
    }
    return out;
}

// Pinhole guide classification and history use the same camera visibility.
// Keep the original ray origin so t remains a full distance across null hits.
inline HitG camera_guide_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d) {
    HitG h = closest_hit_hw(A, c, o, d);
    if (FC_HAS_TRANSPARENT) {
        uint left = min(c.P->transport.transparent, BOUNCE_LIMIT);
        while (h.hit) {
            device const MatG &m = c.mats[c.tris[h.tri].mat];
            if (!(mat_hidden(m) & RV_CAMERA) && m.p2.y < 1.f) break;
            if (left == 0u) return HitG{};
            --left;
            h = closest_hit_hw(A, c, o, d, nextafter(h.t, INFINITY));
        }
    }
    return h;
}

inline HitG closest_hit_fast(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri, thread uint &left) {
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
            if (--left == 0u) { q.abort(); return HitG{}; }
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
                                          uint source, float limit, bool opaque_only, thread uint &left) {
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
            if (--left == 0u) { q.abort(); return HitG{}; }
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

inline HitG closest_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri, thread uint &left) {
    // Exact surface continuation. The source belongs to exactly one AS:
    // only that AS needs candidate filtering, the other uses hardware closest.
    // Force non-opaque explicitly or Metal auto-commits opaque source hits.
    if (FC_HAS_TRANSMISSION && skip_tri != 0xffffffffu && (skip_tri & EXACT_SURFACE_BIT)) {
        return exact_surface_hit(A, c, o, d, skip_tri, left);
    }
    return closest_hit_fast(A, c, o, d, skip_tri, left);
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
inline HitG beauty_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip, thread uint &left) {
    bool check_source = FC_SOURCE_QUERY && c.P->precise_hit && departing(skip);
    HitG h=closest_hit(A,c,o,d,check_source ? 0xffffffffu : skip, left);
    if (check_source && h.hit && h.tri == (skip & SURFACE_TRI_MASK))
        h=other_face(A,c,o,d,h.tri,INFINITY,false, left);
    if (FC_HAS_TRANSMISSION && h.hit && c.tris[h.tri].gn.w>1.5f && c.mats[c.tris[h.tri].mat].p1.z<=WEIGHT_CUTOFF && dot(d,c.tris[h.tri].gn.xyz)<0.f) {
        // The ray arriving from inside the dielectric must scatter at its
        // exit first; after it already did so, retain the substrate hit.
        if (!(skip!=0xffffffffu && (skip&EXACT_SURFACE_BIT) && is_paired_hit(c,skip,h.tri,h.t,o))) {
            TriV tv=c.triv[h.tri];
            if (!possible_pair_uv(tv,float2(h.u,h.v))) return h;
            float3 p=tv.v0.xyz+h.u*tv.e1.xyz+h.v*tv.e2.xyz;
            HitG partner=paired_boundary(A,c,p,h.tri, left);
            if (!left) return HitG{};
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

inline float shadow_tr(thread const Accels &A, thread const Ctx &c, float3 p, float3 so, float3 d, float tmax, uint skip_tri, uint max_crossings,
                       device atomic_uint *limits) {
#ifdef NB_STAGE_NO_SHADOW
    if (c.P->limits.w) return 1.f;
#endif
    uint left = QUERY_LIMIT;
    if (finite_sky(c) && sky_distance(c,p,d,4u)<tmax) return 0.f;
    if ((FC_PATH_FEATURES & 2u) && c.P->curves.x) {
        HitG curve;
        uint seg;
        if (curve_hit(A, c, so, d, tmax, curve, seg)) return 0.f;
    }
    if (c.P->n_opaque > 0u) {
        ray r(so, d, 0.0f, tmax);
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        it.accept_any_intersection(true);
        auto h=it.intersect(r, A.opaque);
        if (h.type == intersection_type::triangle) {
            if (!FC_SOURCE_QUERY || !c.P->precise_hit || skip_tri == 0xffffffffu || c.prim_to_tri[h.primitive_id] != skip_tri) return 0.f;
            if (other_face(A,c,so,d,skip_tri,tmax,true,left).hit) return 0.f;
            if (!left) { record_limit(limits, 1u); return 0.f; }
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
        if (--left == 0u) { q.abort(); record_limit(limits, 1u); return 0.f; }
        if (q.get_candidate_intersection_type() == intersection_type::triangle) {
            uint tri = c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()];
            if (tri == skip_tri) continue;
            if ((mat_hidden(c.mats[c.tris[tri].mat]) & RV_SHADOW) != 0u) continue;
            float2 uv=q.get_candidate_triangle_barycentric_coord();
            if ((c.mats[c.tris[tri].mat].flags & (16u|8192u)) != 0u) continue;
            float pass = texture_alpha(c,tri,uv.x,uv.y);
            device const MatG &mat=c.mats[c.tris[tri].mat];
            if (mat.flags & 131072u) {
                TriG t=c.tris[tri];
                float3 n=(1.f-uv.x-uv.y)*float3(t.n0.xyz)+uv.x*float3(t.n1.xyz)+uv.y*float3(t.n2.xyz);
                float mu=dot(length(n)>1.e-7f ? normalize(n) : t.gn.xyz,d);
                pass=mat.color2.x*(1.f-facing_response(c,mat,mu).w);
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

// After an alpha pass, Cycles uses transparent depth for survival.
// mis_distance is carried across null hits and reset at real scatters.
// Keep non-volume recipes on their previous random sequence.
inline bool roulette_depth(uint bounce, uint transparent, float mis_distance) {
    return (FC_HAS_VOLUME && FC_HAS_TRANSPARENT && mis_distance > 0.f ? transparent : bounce) > 1u;
}

inline bool survive_surface(thread float3 &tp, thread Sampler &s, float mass) {
    float prob = mass >= 0.f ? mass : min(sqrt(maxc(fabs(tp))), 1.0f);
    if (prob <= 0.f) return false;
    if (prob < 1.f) {
        if (next1(s) >= prob) return false;
        tp *= 1.0f / prob;
    }
    return true;
}

// Bit 9 in stills only. Match Cycles blur_glossy = sample_clamp_indirect = 0.
inline bool sharp_caustics(constant Params &P) { return (P.guide_mode & 0x200u) != 0u; }
inline float3 add_clamped(constant Params &P, thread float3 &L, float3 cc, int bounce_for_clamp) {
    if (!(isfinite(cc.x) && isfinite(cc.y) && isfinite(cc.z))) return float3(0.f);
    if (!NB_UNCLAMPED && (!sharp_caustics(P) || P.transport.directional)) {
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
    if (!SIMPLE_SURFACES && coat_w > WEIGHT_CUTOFF) {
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
    if (!NO_METAL && metallic > WEIGHT_CUTOFF) {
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
    ushort rtype;
};

inline void specular_guide(thread const Accels &A, thread const Ctx &c,
                           float3 o0, float3 d0, HitG h0,
                           thread float3 &alb, thread float3 &normal) {
    alb = float3(0.0f);
    float3 nsum = float3(0.0f);
    GuideBranch stack[6];
    int sp = 0;

    float3 o = o0, d = d0, tp = float3(1.0f);
    uint skip = 0xffffffffu, step = 0u, rtype = RV_CAMERA;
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
                    if (!rect_intersect(o, d, l.a.xyz, l.b.xyz, l.c.xyz, l.a.w, l.b.w, l.d.xyz, t) || t >= t_lt) continue;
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
            // Null intersections keep the incoming ray class, including when
            // a Fresnel branch has been saved on the guide stack.
            bool hidden = FC_HAS_TRANSPARENT && (mat_hidden(m) & rtype) != 0u;
            float a_pass = hidden ? 1.f : (FC_HAS_TRANSPARENT ? clamp(m.p2.y, 0.0f, 1.0f) : 0.0f);
            float a_surf = 1.0f - a_pass;
            if (a_pass > 1e-4f) {
                float3 pass_tp = tp * a_pass;
                uint pass_skip = (tri.gn.w > 1.5f) ? (h.tri | EXACT_SURFACE_BIT | SOURCE_ALPHA_BIT) : h.tri;
                if (a_surf <= 1e-4f) {
                    o = p; skip = pass_skip; step += uint(!hidden); have_hit = false;
                    continue;
                }
                if (maxc(pass_tp) >= 0.02f && sp < 6) {
                    stack[sp].o = p; stack[sp].d = half3(d); stack[sp].tp = half3(pass_tp);
                    stack[sp].skip = pass_skip; stack[sp].step = ushort(step + 1u);
                    stack[sp].rtype = ushort(rtype);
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
                if (!SIMPLE_SURFACES && m.proc != 0u) {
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
                    uint exact_skip = h.tri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & (2u|8192u|131072u)) || mat_hidden(m) != 0u) ? SOURCE_ALPHA_BIT : 0u);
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
                                stack[sp].rtype = ushort(RV_GLOSSY);
                                sp += 1;
                            }
                            if (maxc(t_tp) >= 0.015f) {
                                o = use_exact ? p : offset_ray(p, dot(ng, refr) >= 0.0f ? ng : -ng);
                                d = refr;
                                rtype = RV_TRANSMISSION;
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
                                rtype = RV_GLOSSY;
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
                            rtype = RV_GLOSSY;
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
            rtype = uint(stack[sp].rtype);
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
    // Only the experimental path sampler consumes these at the first real hit.
    float3 surface_n;
    float surface_rough, surface_distance, guide_distance;
    uint surface_id, guide_tag;
    bool dielectric;
    uint rtype;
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
    st.rtype = RV_CAMERA;
    st.camera_ray = true; st.glossy_ray=false; st.diffuse_ray=false; st.terminate_next = false; st.aov_open = true;
    st.surface_distance=65000.f; st.guide_distance=65000.f;
    st.guide_tag=0u; st.surface_n=0.f; st.surface_id=0u; st.surface_rough=1.f; st.dielectric=false;
}

// World, or one axis-aligned local volume. x == 0 denotes the legacy world.
inline bool local_fog(constant Params &P) { return P.fog_extent.x > 0.f; }
inline float2 medium_clip(float3 center, float3 r, float3 o, float3 d, float end) {
    float3 q = center-o;
    bool3 parallel = abs(d) < 1e-12f;
    if (any(parallel & (abs(q) > r))) return float2(0.f);
    float3 inv = 1.f / select(d, float3(1.f), parallel);
    float3 a = (q-r)*inv, b = (q+r)*inv;
    float3 lo = select(min(a,b), float3(0.f), parallel);
    float3 hi = select(max(a,b), float3(end), parallel);
    return float2(max(0.f, maxc(lo)), min(end, -maxc(-hi)));
}

inline float2 fog_segment(constant Params &P, float3 o, float3 d, float end) {
    return medium_clip(P.fog_center.xyz,P.fog_extent.xyz,o,d,end);
}
inline float span_length(float2 s) { return max(s.y-s.x,0.f); }
// Stackless volume boundary BVH, encoded by neoblender_ir::Boundary.
// A forward sweep measures every interior interval, including concave re-entry.
// Half-open projected edges avoid counting a face diagonal twice.
struct CrossingsG { float len; float next; bool inside; uint hits; };
inline bool accepts_edge(float2 a, float2 b, float f, bool positive) {
    return f == 0.f ? ((a.y<b.y || (a.y==b.y && a.x>b.x))==positive) : ((f>0.f)==positive);
}
inline float3 axis_order(float3 v,uint k) {
    return k==2u ? v : (k==0u ? v.yzx : v.zxy);
}
inline float3 mesh_project(float3 v,uint k,float3 step) {
    float3 p=axis_order(v,k);
    return float3(p.xy-step.xy*p.z,p.z*step.z);
}
inline float edge2(float2 a,float2 b) {
    // Preserve antisymmetry for oppositely directed edges.
    return a.x*b.y - a.y*b.x;
}
__attribute__((noinline)) CrossingsG crossings(device const float4 *tree,float3 o,float3 d,float after,float end) {
    uint k=abs(d.x)>abs(d.y)?0u:1u;
    if(abs(d.z)>abs(d[k])) k=2u;
    float3 ray=axis_order(d,k);
    float3 step=float3(ray.xy,1.f)/ray.z;
    float sum=0.f, next=INFINITY;
    int winding=0;
    uint hits=0u;
    uint ptr=0u, stop=uint(tree[0].w);
    bool3 parallel=d==float3(0.f);
    float3 inv=1.f/select(d,float3(1.f),parallel);
    while(ptr<stop) {
        float4 low=tree[ptr], high=tree[ptr+1u];
        float3 a=(low.xyz-o)*inv, b=(high.xyz-o)*inv;
        float enter=max(after,maxc(select(min(a,b),float3(0.f),parallel)));
        float leave=-maxc(-select(max(a,b),float3(INFINITY),parallel));
        if (leave<enter || any(parallel & ((o<low.xyz)|(o>high.xyz)))) {
            ptr+=uint(low.w);
            continue;
        }
        ptr+=2u;
        for(uint n=0u;n<uint(high.w);++n) {
            float3 x=mesh_project(tree[ptr].xyz-o,k,step);
            float3 y=mesh_project(tree[ptr+1u].xyz-o,k,step);
            float3 z=mesh_project(tree[ptr+2u].xyz-o,k,step);
            ptr+=3u;
            float u=edge2(y.xy,z.xy), v=edge2(z.xy,x.xy), w=edge2(x.xy,y.xy);
            float det=u+v+w;
            bool positive=det>0.f;
            if(det==0.f || !accepts_edge(y.xy,z.xy,u,positive) || !accepts_edge(z.xy,x.xy,v,positive)
                || !accepts_edge(x.xy,y.xy,w,positive)) continue;
            float t=(u*x.z+v*y.z+w*z.z)/det;
            if(t>after){
                int s=positive==(ray.z>0.f)?1:-1;
                winding+=s;
                hits+=uint(t<end);
                sum+=float(s)*(min(end,t)-after);
                next=min(next,t);
            }
        }
    }
    return CrossingsG{clamp(sum,0.f,end-after),next,winding>0,hits};
}
inline bool contains_medium(thread const Ctx &c,float3 p,bool liquid) {
    constant Params &P=*c.P;
    float3 center=liquid?P.liquid_center.xyz:P.shell_center.xyz;
    float3 extent=liquid?P.liquid_extent.xyz:P.shell_extent.xyz;
    if(any(abs(p-center)>extent))return false;
    if(!FC_MESH_VOLUME)return true;
    return crossings(c.env_px+(liquid?P.liquid_offset:P.grid_offset),p,float3(1.f,.32117f,.16349f),0.f,INFINITY).inside;
}
inline float fog_g(thread const Ctx &c,float3 p) {
    constant Params &P=*c.P;
    return P.liquid_extent.w>0.f && contains_medium(c,p,true) ? P.liquid_center.w : P.fog_anisotropy;
}
inline uint fog_steps(constant Params &P,float len){
    if(P.grid_steps==0u)return 16u;
    return uint(clamp(ceil(len*(float(P.grid_steps)*0.25f)),4.f,float(P.grid_steps)));
}
inline float grid_layer(uchar4 layer, float2 f) {
    float4 v=float4(layer)/255.f;
    return mix(mix(v.x,v.y,f.x),mix(v.z,v.w,f.x),f.y);
}
inline float fog_field(thread const Ctx &c, float3 p) {
    constant Params &P=*c.P;
    if(FC_FOG_MODE==1u) return 1.f;
    if(FC_FOG_MODE==3u){
        constexpr sampler tex(coord::normalized, address::clamp_to_edge, filter::linear);
        float3 uvw=((p-P.fog_center.xyz)/P.fog_extent.xyz+1.f)*0.5f;
        return c.density.sample(tex,uvw,level(0.f)).r;
    }
    if(FC_FOG_MODE>=2u || P.grid_steps>0u){
        // neoblender_ir::FOG_GRID. X is contiguous. Address a cell at its center.
        const uint3 n=uint3(160,104,96);
        float3 q=clamp(((p-P.fog_center.xyz)/P.fog_extent.xyz+1.f)*0.5f*float3(n)-0.5f,float3(0.f),float3(n-1u));
        uint3 i=min(uint3(q),n-2u);
        float3 f=q-float3(i);
        device const uchar4 *buf=(device const uchar4 *)(c.env_px+P.grid_offset);
        uint k=2u*(i.x+n.x*(i.y+n.y*i.z));
        return mix(grid_layer(buf[k],f.xy),grid_layer(buf[k+1u],f.xy),f.z);
    }
    if (P.fog_center.w <= 0.f) return 1.f;
    float3 offset = p-P.fog_center.xyz;
    float3 q = offset*P.fog_center.w;
    float t = P.fog_extent.w;
    float e = sin(dot(q,float3(-5.1f,8.3f,6.4f))+t);
    float d = sin(dot(q,float3(4.7f,2.8f,-4.3f))-t+0.48f*e);
    float band = sin(dot(q,float3(2.2f,-1.7f,3.6f))+0.7f*t+0.68f*d);
    float a = sin(dot(q,float3(-0.85f,1.4f,0.8f))-0.6f*t+0.92f*band);
    float wave = 0.5f+0.5f*sin(dot(q,float3(0.35f,0.32f,1.9f))+t+1.45f*a);
    return wave*wave*saturate(3.f*(1.f-maxc(abs(offset)/P.fog_extent.xyz)));
}

// A zero-extinction component passes even at infinite distance.
inline float3 fog_transmittance(float3 sigma, float distance) {
    if (isfinite(distance)) return exp(-sigma * distance);
    return select(float3(0.f), float3(1.f), sigma == 0.f);
}

inline float3 fog_tr(thread const Ctx &c, float3 sigma, float3 o, float3 d, float end) {
    constant Params &P=*c.P;
    if (FC_FOG_MODE==0u && !local_fog(P)) return fog_transmittance(sigma,end);
    float2 seg = fog_segment(P,o,d,end);
    float depth = seg.y-seg.x;
    if (depth <= 0.f) return float3(1.f);
    if(FC_FOG_MODE==0u && P.liquid_extent.w>0.f){
        float wall=span_length(medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,end));
        if(wall<=0.f)return exp(-sigma*depth);
        if(FC_MESH_VOLUME){
            wall=crossings(c.env_px+P.grid_offset,o,d,seg.x,seg.y).len;
        }
        float wet=span_length(medium_clip(P.liquid_center.xyz,P.liquid_extent.xyz,o,d,end));
        if(FC_MESH_VOLUME && wall<=0.f)return exp(-sigma*depth);
        if(FC_MESH_VOLUME && wet>0.f) wet=crossings(c.env_px+P.liquid_offset,o,d,seg.x,seg.y).len;
        return exp(-sigma*max(0.f,depth-wall)-(P.liquid_s.xyz+P.liquid_a.xyz)*wet);
    }
    if (FC_FOG_MODE>=2u || (FC_FOG_MODE==0u && P.fog_center.w > 0.f)) {
        float sum = 0.f;
        uint n=fog_steps(P,depth); float dt=depth/float(n);
        #pragma clang loop unroll(disable)
        for (uint k=0u;k<n;k++) sum += fog_field(c,o+d*(seg.x+(float(k)+0.5f)*dt));
        depth = sum*dt;
    }
    return exp(-sigma*depth);
}

// Importance proposal towards a panel outside a clear bottle. Snell's law at
// the dominant face supplies a direction, never an assumed visible path.
// The actual BSDFs and all occluders still participate in tracing.
inline float3 liquid_direction(constant Params &P,float3 pos,float3 d,float2 u,thread float3 &weight){
    float g=P.liquid_center.w, pdf;
    float3 delta=P.liquid_guide.xyz-pos;
    if(P.liquid_guide.w<=0.f || length(delta)<1e-5f)return sample_hg(d,g,u.x,u.y,pdf);
    float3 dir=normalize(delta);
    float3 s=abs(dir)/P.liquid_extent.xyz;
    float3 mask=s.x>max(s.y,s.z)?float3(1,0,0):(s.y>s.z?float3(0,1,0):float3(0,0,1));
    float3 normal=sign(dir)*mask;
    float3 axis=-refract(-dir,normal,1.f/P.liquid_guide.w);
    const float prob=0.46f, focus=0.91f;
    float3 wo=u.x<prob ? sample_hg(axis,focus,u.x/prob,u.y,pdf)
                       : sample_hg(d,g,(u.x-prob)/(1.f-prob),u.y,pdf);
    float ph=hg_phase(dot(wo,d),g);
    weight*=ph/mix(ph,hg_phase(dot(wo,axis),focus),prob);
    return wo;
}

// Primary-flight guide for fixed-sample wavefront renders. Two rows per
// pixel, followed by scratch for the volume direct term of each live path.
// Only read statistics from fully resolved batches of the current frame.
#ifndef NB_FLIGHT_PILOT
#define NB_FLIGHT_PILOT 16u
#endif
#ifndef NB_MESH_FLIGHT_PILOT
#define NB_MESH_FLIGHT_PILOT 64u
#endif
constant uint FLIGHT_ROWS = NB_UNCLAMPED ? 2u : 3u;
// Negative priors are control states, never probabilities.
constant float PHYSICAL_FLIGHT = -2.f;
constant float EMPTY_HISTORY = -1.f;
inline bool collect_flights(constant Params &p) {
    uint stop = (p.guide_mode & 0x4000u) ? min(128u, p.adaptive_min_spp) : 128u;
    return (p.flight_guide != 0u) && p.sample_start<stop;
}
inline float3 flight_prior(constant Params &p, device const float4 *history, uint idx) {
    if (p.sample_start<4u) return EMPTY_HISTORY;
    int x=int(idx%p.width), y=int(idx/p.width);
    float4 s=0.f, t=0.f;
    for(int j=-1;j<=1;++j){
        int row=clamp(y+2*j,0,int(p.height)-1)*int(p.width);
        for(int i=-1;i<=1;++i){
            int col=clamp(x+2*i,0,int(p.width)-1);
            float w=float((2-abs(i))*(2-abs(j)));
            s+=history[2*(row+col)]*w;
            t+=history[2*(row+col)+1]*w;
        }
    }
    if (maxc(t.xyz)<=1e-12f) return EMPTY_HISTORY;
    float loss=t.w>0.f ? 1.f-exp(-s.w/t.w) : 1.f;
    return clamp(s.xyz/max(t.xyz,1e-12f),0.f,1.f)/max(loss,1e-6f);
}

// A camera segment before the glass can scatter even if a later
// refracted segment misses the liquid. In capped mode its sampling PDF
// affects the post-clamp expectation. Filter the two energy estimates,
// but keep the optical depth of the centre pixel. Read only complete
// pilot passes, never the film or the current sample. The horizontal
// pass reuses the direct-light scratch after resolve has consumed it.
inline void flight_filter(device const float4 *src, uint index, int x, int width, uint stride,
                          thread float3 &s, thread float3 &t) {
    for(int i=-5;i<=5;++i) {
        if(x+i<0 || x+i>=width) continue;
        float w=exp(-float(i*i)/4.5f);
        uint off=2u*uint(int(index)+i*int(stride));
        s+=src[off].xyz*w;
        t+=src[off+1].xyz*w;
    }
}
kernel void wf_flight_rows(constant Params &P [[buffer(0)]],device float4 *h [[buffer(1)]],
                           uint2 xy [[thread_position_in_grid]]) {
    if(xy.x>=P.width || xy.y>=P.height) return;
    uint i=xy.y*P.width+xy.x, n=P.width*P.height;
    float3 s=0.f,t=0.f;
    flight_filter(h,i,int(xy.x),int(P.width),1u,s,t);
    h[3u*n+2u*i]=float4(s,0.f);
    h[3u*n+2u*i+1u]=float4(t,0.f);
}
kernel void wf_flight_columns(constant Params &P [[buffer(0)]],device float4 *h [[buffer(1)]],
                              uint2 xy [[thread_position_in_grid]]) {
    if(xy.x>=P.width || xy.y>=P.height) return;
    uint i=xy.y*P.width+xy.x, n=P.width*P.height;
    float3 s=0.f,t=0.f;
    flight_filter(h+3u*n,i,int(xy.y),int(P.height),P.width,s,t);
    float count=h[2u*i+1u].w;
    float loss=count>0.f ? 1.f-exp(-h[2u*i].w/count) : 1.f;
    float3 prior=maxc(t)<=1e-12f ? float3(EMPTY_HISTORY)
        : clamp(s/max(t,1e-12f),0.f,1.f)/max(loss,1e-6f);
    h[2u*n+i]=float4(prior,0.f);
}

// Match the conditional mixture used by the terminal emitter. Use the
// incoming throughput at each span, including earlier no-scatter weights.
inline float3 flight_channels(float3 tp, float3 tr, float3 albedo) {
    float3 prior=abs(tp)*(tr+albedo*(1.f-tr)*tp);
    float sum=prior.x+prior.y+prior.z;
    return sum>1e-20f ? prior/sum : float3(1.f/3.f);
}

// Draw the scatter/transmit choice and the distance separately. A quarter
// of the proposal always follows physical extinction. Account for the
// mixture before any later indirect clamp, even after alpha-only surfaces.
// The two uniforms are independent. Recycle the conditional survival
// variate on disjoint spans, keeping channel selection independent.
inline bool guide_span(float3 ext,float3 scatter,float len,float3 throughput,float3 prior,
                       thread float2 &u,thread float3 &weight,thread float &dist) {
    float3 tr=exp(-ext*len);
    if (maxc(scatter)<=0.f) { weight*=tr; return false; }
    float3 lost=1.f-tr;
    float3 albedo=scatter/max(ext,1e-30f);
    float3 channel=flight_channels(throughput,tr,albedo);
    float3 pdf=channel*lost;
    bool guided=FC_HAS_TRANSPARENT && prior.x>=EMPTY_HISTORY;
    if(guided){
        float3 target=prior.x<0.f ? float3(0.5f) : min(1.f,maxc(lost)*prior);
        pdf=channel*select(float3(0.f),0.25f*lost+0.75f*target,lost>0.f);
    }
    float p=saturate(pdf.x+pdf.y+pdf.z);
    if (u.y>=p || p<=0.f) {
        float inv=1.f/max(1.f-p,1e-30f);
        u.y=min((u.y-p)*inv,0.99999994f);
        weight*=tr*inv;
        return false;
    }
    float r=min(u.x,0.99999994f)*p;
    uint ch=r<pdf.x ? 0u : (r<pdf.x+pdf.y ? 1u : 2u);
    if (pdf[ch]==0.f) ch=pdf.y>0.f ? 1u : (pdf.x>0.f ? 0u : 2u);
    dist=min(len,-log(max(1.f-lost[ch]*(u.y/p),1e-30f))/max(ext[ch],1e-30f));
    float3 through=exp(-dist*ext);
    float density=guided ? dot(pdf,ext*through/max(lost,1e-30f)) : dot(channel,ext*through);
    weight*=scatter*through/max(density,1e-30f);
    return true;
}

// Reuse the next boundary up to the end of the current ray segment.
// A concave re-entry still performs a fresh sweep when required.
inline void advance_boundary(device const float4 *tree,float3 o,float3 d,float cursor,
                             float end,thread CrossingsG &hit) {
    if (cursor<hit.next) return;
    if (hit.hits>1u) {
        hit=crossings(tree,o,d,cursor,end);
    } else {
        hit.inside=!hit.inside;
        hit.next=end;
    }
}
// Terminal path to a forward emitter. Track probability and throughput
// separately through every volume boundary, including concave re-entry.
// An accepted null surface divides out roulette. A lamp in the medium
// does not. See the independent two-mirror Cycles test in bench/volume/v5.
inline float forward_step(thread float3 &tp,thread float &mass,float3 tr,float3 albedo,
                          bool active,bool flight,bool boundary) {
    float rr=sqrt(clamp(maxc(tp),0.f,1.f));
    float q=1.f;
    if(active && flight) {
        q=saturate(dot(flight_channels(tp,tr,albedo),tr));
    }
    if(boundary) q*=rr;
    mass*=q;
    tp*=tr/max(q,1e-30f);
    return active && !boundary ? rr : 1.f;
}
inline bool forward_box(float2 hit,float cursor,thread float &stop) {
    if(hit.y<=hit.x || cursor>=hit.y)return false;
    bool inside=cursor>=hit.x;
    stop=min(stop,inside?hit.y:hit.x);
    return inside;
}
__attribute__((noinline)) float3 forward_emitter(thread const Ctx &ctx, float3 o, float3 d,
        float end,float3 tp,float3 c,float3 sigma,bool flight) {
    constant Params &P=*ctx.P;
    float2 seg=fog_segment(P,o,d,end);
    if(seg.y<=seg.x)return c;
    float mass=1.f, lamp=1.f;
    if(seg.x>0.f) forward_step(tp,mass,1.f,0.f,false,false,true);
    if(FC_FOG_MODE==0u && P.liquid_extent.w>0.f) {
        // Reuse each physical interval for Beer attenuation and
        // survival. Do not intersect the medium a second time.
        float3 tr_path=1.f;
        float2 wall=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,seg.y);
        float2 wet=medium_clip(P.liquid_center.xyz,P.liquid_extent.xyz,o,d,seg.y);
        float at=seg.x;
        CrossingsG skin={0.f,seg.y,false,0u},fluid=skin;
        bool mesh=FC_MESH_VOLUME && wall.y>wall.x;
        if(mesh){
            skin=crossings(ctx.env_px+P.grid_offset,o,d,at,seg.y);
            if(wet.y>wet.x)fluid=crossings(ctx.env_px+P.liquid_offset,o,d,at,seg.y);
        }
        while(at<seg.y){
            float stop=seg.y;
            bool shell,liquid;
            if(mesh) {
                advance_boundary(ctx.env_px+P.grid_offset,o,d,at,seg.y,skin);
                advance_boundary(ctx.env_px+P.liquid_offset,o,d,at,seg.y,fluid);
                shell=skin.inside;
                liquid=fluid.inside;
                stop=min(seg.y,min(skin.next,fluid.next));
            } else {
                shell=forward_box(wall,at,stop);
                liquid=forward_box(wet,at,stop);
            }
            float3 scatter=liquid ? P.liquid_s.xyz : (shell ? float3(0.f) : sigma);
            float3 ext=liquid ? scatter+P.liquid_a.xyz : scatter;
            float3 tr=exp(ext*(at-stop));
            tr_path*=tr;
            lamp=forward_step(tp,mass,tr,scatter/max(ext,1e-30f),maxc(ext)>0.f,
                               flight && maxc(scatter)>0.f,stop<end);
            at=stop;
        }
        c*=tr_path;
    } else {
        float3 tr=fog_tr(ctx,sigma,o,d,end);
        c*=tr;
        lamp=forward_step(tp,mass,tr,1.f,maxc(sigma)>0.f,flight,seg.y<end);
    }
    // The shared accumulator and both forward-hit kernels use one preset.
    if (NB_UNCLAMPED || ctx.P->transport.indirect <= 0.f) return c * lamp;
    return c*(lamp*min(1.f,ctx.P->transport.indirect*mass/max(dot(abs(c),float3(1.f)),1e-30f)));
}

// Combine the continuation decisions at invisible interfaces. Only the
// channel proposal sees the compensated throughput until the final draw.
inline float3 flight_enter(float3 tp,float3 weight,thread float &mass) {
    if(mass<0.f)return tp;
    float3 carry=tp/max(mass,1e-30f);
    mass*=sqrt(saturate(maxc(carry*weight)));
    return carry;
}

inline bool nested_flight(thread const Ctx &c,float3 o,float3 d,float end,float2 seg,float2 wall,float3 sigma,
                           float4 u,thread float3 &weight,thread float &t,thread float3 &wo,
                           float3 tp,float3 prior,thread float &tau,thread float &mass){
    constant Params &P=*c.P;
    float2 wet=medium_clip(P.liquid_center.xyz,P.liquid_extent.xyz,o,d,seg.y);
    CrossingsG skin={0.f,seg.y,false,0u}, fluid=skin;
    float2 pair=u.xy;
    float at=seg.x;
    bool mesh=FC_MESH_VOLUME && wall.y>wall.x;
    if(mesh) {
        skin=crossings(c.env_px+P.grid_offset,o,d,at,seg.y);
        if(wet.y>wet.x)fluid=crossings(c.env_px+P.liquid_offset,o,d,at,seg.y);
    }
    if(at>0.f)flight_enter(tp,weight,mass);
    // Strict progress, one iteration per distinct boundary hit.
    while(at<seg.y) {
        float stop=seg.y;
        bool shell,liquid;
        if(mesh) {
            advance_boundary(c.env_px+P.grid_offset,o,d,at,seg.y,skin);
            advance_boundary(c.env_px+P.liquid_offset,o,d,at,seg.y,fluid);
            shell=skin.inside;
            liquid=fluid.inside;
            stop=min(seg.y,min(skin.next,fluid.next));
        } else {
            shell=forward_box(wall,at,stop);
            liquid=forward_box(wet,at,stop);
        }
        float3 carry=flight_enter(tp,weight,mass);
        float start=at, len=stop-start;
        at=stop;
        if(shell && !liquid)continue;
        float3 scatter=liquid?P.liquid_s.xyz:sigma;
        float3 ext=liquid?scatter+P.liquid_a.xyz:sigma;
        if(FC_HAS_TRANSPARENT && prior.x>=EMPTY_HISTORY) tau+=len*maxc(ext);
        float dist;
        if(!guide_span(ext,scatter,len,carry*weight,prior,pair,weight,dist))continue;
        t=start+dist;
        float pdf;
        if(liquid)wo=liquid_direction(P,o+d*t,d,u.zw,weight);
        else wo=sample_hg(d,P.fog_anisotropy,u.z,u.w,pdf);
        return true;
    }
    if(seg.y<end)flight_enter(tp,weight,mass);
    return false;
}

// Indirect free flight. Nested media use conditional channel probabilities;
// plain fog and smoke retain the uniform channel proposal.
inline bool volume_flight(thread const Ctx &c, float3 o, float3 d, float end, float3 sigma,
                          float4 u, thread float3 &weight, thread float &t, thread float3 &wo,
                          float3 tp,float3 prior,thread float &tau,thread float &interval_mass) {
    constant Params &P=*c.P;
    float2 seg = local_fog(P) ? fog_segment(P,o,d,end) : float2(0.f,end);
    weight = float3(1.f);
    if (seg.y <= seg.x) { interval_mass=-1.f; return false; }
    if(P.liquid_extent.w>0.f) {
        float2 wall=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,seg.y);
        return nested_flight(c,o,d,end,seg,wall,sigma,u,weight,t,wo,tp,prior,tau,interval_mass);
    }
    float rate = sigma[min(uint(3.f*u.x),2u)];
    float target = rate > 0.f ? -log(max(1.f-u.y,1e-8f))/rate : INFINITY;
    float mass = seg.y-seg.x;
    t = seg.x+target;
    if (P.fog_center.w > 0.f) {
        uint n=fog_steps(P,mass); float dt=mass/float(n);
        mass = 0.f;
        #pragma clang loop unroll(disable)
        for (uint i=0; i<n; ++i) {
            float start = seg.x+float(i)*dt;
            float rho = fog_field(c,o+d*(start+0.5f*dt));
            float after = mass + dt*rho;
            if (target < after) {
                t = start + (target-mass)/rho;
                mass = after;
                break;
            }
            mass = after;
        }
    }
    bool scatter = target < mass;
    float3 w;
    if (scatter) w = sigma*exp(-sigma*target);
    else w = fog_transmittance(sigma, mass);
    weight = w * (3.f/max(w.x+w.y+w.z,1e-30f));
    if (scatter) {
        float pdf;
        wo = sample_hg(d,P.fog_anisotropy,u.z,u.w,pdf);
    }
    return scatter;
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

// A finite rectangle can subtend almost a hemisphere as the scattering
// point approaches its face. Cosine to the centre goes to zero here.
// On near passes sample the strip-like falloff 1/(distance + radius)
// across the entire front interval. The change of variables has unit
// Jacobian for the signed ray distance z = side * (t - plane).
// A zero inverse PDF asks the caller for its general distance proposal.
inline bool near_panel_distance(LightG l, float3 q, float3 d, float2 seg, float u,
                                thread float &t, thread float &inv_pdf) {
    float nd = dot(l.d.xyz, d);
    if (abs(nd) <= 0.125f) return true;
    float plane = dot(l.d.xyz, q) / nd;
    float side = nd < 0.f ? -1.f : 1.f;
    float2 along = side * (seg - plane);
    float lo = max(min(along.x, along.y), 0.f), hi = max(along.x, along.y);
    if (hi <= lo) return false;
    float3 local = d * plane - q;
    float2 span = float2(l.a.w, l.b.w);
    float2 gap = abs(float2(dot(local, l.b.xyz), dot(local, l.c.xyz))) - 0.5f * span;
    float edge = length(max(gap, 0.f));
    float width = min(span.x, span.y);
    if (edge < width && lo < max(span.x, span.y) && width > 1e-5f) {
        float a = 0.5f * width + edge;
        float k = log((a + hi) / (a + lo));
        if (k > 1e-5f) {
            float shifted = (a + lo) * exp(k * u);
            t = clamp(plane + side * (shifted - a), seg.x, seg.y);
            inv_pdf = shifted * k;
        }
    }
    return true;
}

// A delta spot illuminates a single angular interval on a line. From the
// emitter, the normalized direction to the line is e*cos(theta)+d*sin(theta).
// Intersect A*cos(theta)+B*sin(theta) > cos_half before tracing the shadow.
// Uniform theta cancels the inverse-square term. Keep the soft edge in le.
inline bool volume_nee(thread const Ctx &c, float3 o, float3 d, float t_geo,
                       float u0, float u1, float4 u, thread const Sampler &s, thread float3 &pv,
                       thread float3 &weight, thread LightSample &ls, thread float &phase_g, int forced = -1) {
    constant Params &P = *c.P;
    phase_g=P.fog_anisotropy;
    if (P.n_sel == 0u || t_geo <= 0.0f) return false;
    // Select the emitter first. Uniform selection gives every lamp support,
    // including a tight spot with low integrated power. Keep the legacy
    // point-dependent selector for mesh emitters, environment and large rigs.
    // The core samples one emitter. Enumerating a small rig instead
    // conditions on a given emitter, so the selection PDF is one and
    // the stratum already supplies its own conditional angle variate.
    bool paired = ((P.precise_hit & 1u) != 0u || forced >= 0) && P.n_sel == P.n_lights && P.n_sel <= MAX_LOCAL_LIGHTS;
    uint idx = forced >= 0 ? uint(forced) : min(uint(u.x * float(P.n_sel)), P.n_sel-1u);
    // In a uniform analytic rig the fractional part of the light selector
    // is uniform conditional on the selected light. Use the same scrambled
    // Sobol dimension for the angle or length. In particular, the samples
    // for a narrow spot continue to stratify its entire clipped interval.
    // Area shape coordinates still use independent y,z. Keep all other
    // sample groups aligned, including fallback and mesh-light selection.
    if (forced < 0 && paired && (FC_FOG_MODE!=0u || P.grid_steps>0u || P.liquid_extent.w>0.f))
        u1=min(0.99999994f,u.x*float(P.n_sel)-float(idx));
    bool bounded=FC_FOG_MODE!=0u || local_fog(P);
    float2 seg = bounded ? fog_segment(P,o,d,t_geo) : float2(0.f,t_geo);
    if (seg.y <= seg.x) return false;
    float t = 0.f, inv_pdf = 0.f;
    if (paired && (c.lights[idx].has_spot&1u) != 0u && c.lights[idx].a.w == 0.f) {
        LightG l = c.lights[idx];
        float3 q = l.a.xyz - o;
        float delta = dot(q, d);
        float3 perp = delta*d - q;
        float r = length(perp);
        if (r > 1e-5f && l.b.w > 0.f) {
            float A = dot(l.b.xyz, perp) / r, B = dot(l.b.xyz, d);
            float amp = sqrt(A*A + B*B);
            if (amp <= l.b.w) return false;
            float center = atan2(B,A);
            float spread = acos(clamp(l.b.w/amp,0.f,1.f));
            float lo = max(atan2(seg.x-delta,r), center-spread);
            float hi = min(isfinite(seg.y) ? atan2(seg.y-delta,r) : 0.5f*PI_F, center+spread);
            if (hi <= lo) return false;
            float h = r*tan(mix(lo,hi,u1));
            t = clamp(delta+h,seg.x,seg.y);
            inv_pdf = (hi-lo)*(r*r+h*h)/r;
        }
    }
    // For nested media randomly alternate two normalized estimators. The
    // regular proposal covers a whole liquid layer and the angular one
    // resolves panels close to a refracting wall. Each uses its own PDF.
    // Front half-space of a one-sided panel. Account for its finite size
    // in the distance proposal only. sample_emitter evaluates the exact solid
    // angle and visibility at the selected position.
    // FC_GRID controls selection among 17+ lights. The density field
    // of a participating medium is independently present in small rigs.
    if (paired && c.lights[idx].kind == 0u &&
        (forced >= 0 || FC_FOG_MODE>=2u || (FC_FOG_MODE==0u && (!bounded || P.grid_steps>0u || (P.liquid_extent.w>0.f && u0<0.5f))))) {
        LightG l = c.lights[idx];
        float3 q = l.a.xyz - o;
        if (P.grid_steps > 0u && !near_panel_distance(l,q,d,seg,u1,t,inv_pdf)) return false;
        if (inv_pdf <= 0.f) {
            float delta = dot(q,d);
            float3 perp = delta*d-q;
            float r = sqrt(dot(perp,perp) + (l.a.w*l.a.w+l.b.w*l.b.w)/12.f);
            float A = dot(l.d.xyz,perp)/r, B = dot(l.d.xyz,d);
            float center = atan2(B,A);
            float lo = max(atan2(seg.x-delta,r)-center, -0.5f*PI_F);
            float hi = min((isfinite(seg.y) ? atan2(seg.y-delta,r) : 0.5f*PI_F)-center, 0.5f*PI_F);
            // Projected area multiplies the angular density by cos(theta-center).
            // The sine is its CDF up to normalization.
            float a = sin(lo), b = sin(hi);
            if (hi > lo && b-a > 1e-5f) {
                float v = mix(a,b,u1);
                float h = r*tan(center+asin(v));
                t = clamp(delta+h,seg.x,seg.y);
                inv_pdf = (b-a)*(r*r+h*h)/(r*sqrt(max(1.f-v*v,1e-12f)));
            }
        }
    }
    if (inv_pdf <= 0.f && bounded) {
        t = mix(seg.x,seg.y,u1);
        inv_pdf = seg.y-seg.x;
    }
    if (inv_pdf > 0.f) {
        float3 sigma = P.fog_color_density.xyz * P.fog_color_density.w;
        float3 pos=o+d*t;
        float3 source=sigma*(bounded?fog_field(c,pos):1.f);
        if(FC_FOG_MODE>=2u && is_zero(source)) return false;
        if(FC_MESH_VOLUME && P.liquid_extent.w>0.f){
            // Sweep from the sampled point back towards the camera. Its
            // starting winding identifies the medium and its interval sum
            // gives transmittance, without two more point-in-solid queries.
            float length=t-seg.x;
            float2 wall=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,pos,-d,length);
            float3 optical=sigma*length;
            if(wall.y>wall.x) {
                CrossingsG skin=crossings(c.env_px+P.grid_offset,pos,-d,0.f,length);
                CrossingsG fluid={0.f,length,false,0u};
                float2 wet=medium_clip(P.liquid_center.xyz,P.liquid_extent.xyz,pos,-d,length);
                if(wet.y>wet.x && (skin.inside || skin.len>0.f))
                    fluid=crossings(c.env_px+P.liquid_offset,pos,-d,0.f,length);
                if(skin.inside && !fluid.inside)return false;
                if(fluid.inside){source=P.liquid_s.xyz; phase_g=P.liquid_center.w;}
                optical=sigma*max(0.f,length-skin.len)+(P.liquid_s.xyz+P.liquid_a.xyz)*fluid.len;
            }
            weight=source*exp(-optical)*inv_pdf;
        } else {
            if(FC_FOG_MODE==0u && P.liquid_extent.w>0.f && contains_medium(c,pos,false)){
                if(!contains_medium(c,pos,true))return false;
                source=P.liquid_s.xyz;
                phase_g=P.liquid_center.w;
            }
            weight=source * fog_tr(c,sigma,o,d,t) * inv_pdf;
        }
    } else if (!sample_vol_distance(c,o,d,t_geo,u0,u1,t,weight)) return false;
    pv = o + d*t;
    if (paired) return sample_emitter(c,pv,u,idx,forced >= 0 ? 1.f : 1.f/float(P.n_sel),ls);
    return sample_light(c,pv,u,ls,float3(0.f),s,false,GuideLobe{float3(0.f),1.f,0.f});
}

// Integrate each light over the illuminated part of the segment.
// Stratify the angular coordinate, randomize a rank-1 lattice for the
// finite source, and test visibility at the sampled scattering vertex.
inline float3 fog_integral(thread const Accels &A, thread const Ctx &c, float3 o, float3 d,
                           float t_geo,float3 tp,float u0,float4 u,thread const Sampler &s,uint bounce) {
    constant Params &P=*c.P;
    float3 sigma=P.fog_color_density.xyz*P.fog_color_density.w;
    float3 sum=0.f;
    const uint strata=4u;
    float3 shift=0.f;
    for(uint i=0;i<P.n_lights*strata;i++) {
        uint k=i/strata;
        float4 q=float4(fract(u.xyz+shift),u.w);
        q.x=(q.x+float(i%strata))/float(strata);
        shift+=float3(.358898944f,.618033989f,.414213562f);
        float3 x,w;LightSample ls;float g;
        if(!volume_nee(c,o,d,t_geo,u0,q.x,q,s,x,w,ls,g,int(k)) || !(ls.pdf>0.f))continue;
        if(shadow_tr(A,c,x,x,ls.dir,ls.dist*(1.f-1.e-4f),0xffffffffu,0u,nullptr)==0.f)continue;
        float3 value=w*ls.le*fog_tr(c,sigma,x,ls.dir,ls.dist)*(hg_phase(dot(d,ls.dir),g)/ls.pdf);
        add_clamped(P,sum,tp*value*float(P.n_lights),int(bounce));
    }
    return sum/float(P.n_lights*strata);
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
                        uint rng, Sampler sequence, device atomic_uint *limits) {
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
                uint left = QUERY_LIMIT;
                while(q.next()) {
                    if (--left == 0u) { q.abort(); record_limit(limits, 0u); return false; }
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

// Use per-pixel secants across Voronoi cell boundaries. The analytic
// gradient is discontinuous there. Retain it for indirect rays.
inline float3 cell_gradient(thread const Ctx &c,uint slot,float3 p,float3 n,float3 d,float scale,float4 field,bool camera) {
    if (camera) {
        float depth=dot(p-c.P->eye.xyz,c.P->fwd.xyz);
        float step=depth*(2.f*c.P->half_w/film_size(*c.P).x);
        float dn=dot(d,n);
        if (abs(dn)>1.e-4f && step>1.e-7f) {
            float3 u=c.P->right.xyz,v=c.P->up.xyz;
            float3 x=(u-d*(dot(n,u)/dn))*step, y=(v-d*(dot(n,v)/dn))*step;
            float3 rx=cross(y,n),ry=cross(n,x);
            float det=dot(x,rx);
            if(abs(det)>1.e-15f) {
                float hx=cell_f1(xform_point(c,slot,p+x)*scale).x-field.x;
                float hy=cell_f1(xform_point(c,slot,p+y)*scale).x-field.x;
                return (hx*rx+hy*ry)/det;
            }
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
    float3 displaced=n;
    if(params.w==1.f) {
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

inline bool path_step(thread const Accels &accel, thread const Ctx &c, thread PathState &st, thread Sampler &s,
                      device atomic_uint *limits = nullptr, float4 incident = float4(0)) {
    if (st.guard >= BOUNCE_LIMIT) { record_limit(limits, 2u); return false; }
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
#ifdef NB_STAGE_HIST
    // Count main-ray queries before intersection. guard includes null
    // crossings, bounce does not. Never instrument normal timed kernels.
    // Spread contended path counters across independent cache lines.
    device atomic_uint *hist = limits + 4 + (s.pixel_seed & 1023u) * 136u;
    uint hop = min(st.guard - 1u, 31u);
    atomic_fetch_add_explicit(hist + hop, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(hist + 32u + min(st.bounce,31u), 1u, memory_order_relaxed);
    if (st.terminate_next) atomic_fetch_add_explicit(hist + 64u + hop, 1u, memory_order_relaxed);
    atomic_fetch_max_explicit(hist + 128u, st.bounce, memory_order_relaxed);
    atomic_fetch_max_explicit(hist + 129u, st.n_gloss, memory_order_relaxed);
    atomic_fetch_max_explicit(hist + 130u, st.n_diff, memory_order_relaxed);
    atomic_fetch_max_explicit(hist + 131u, st.n_trans, memory_order_relaxed);
    atomic_fetch_max_explicit(hist + 132u, st.n_vol, memory_order_relaxed);
    atomic_fetch_max_explicit(hist + 133u, st.n_transp, memory_order_relaxed);
#endif
    uint transparent_limit=P.transparency.y ? P.transparency.x : P.transport.transparent;
    uint remaining=transparent_limit-min(transparent_limit,st.n_transp);
    float3 o = st.o, d = st.d;
    {
        uint incoming_skip = st.skip_tri;
        uint left = QUERY_LIMIT;
        HitG h = beauty_hit(accel, c, o, d, incoming_skip, left);
        if (!left) { record_limit(limits, 0u); return false; }
        bool fiber=false;
        uint seg=0;
        if ((FC_PATH_FEATURES & 2u) && P.curves.x) {
            // The hair branch uses a valid dummy triangle slot for masked reads.
            fiber = curve_hit(accel, c, o, d, h.hit ? h.t : INFINITY, h, seg);
        }
#ifdef NB_STAGE_HIT
        if (P.limits.w) {
            st.L = h.hit ? float3(h.u, h.v, saturate(h.t)) : float3(0.f);
            return false;
        }
#endif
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
        bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.f || P.liquid_extent.w > 0.f);
        float interval_mass=-1.f;

        if (!st.camera_ray && st.mis_pdf >= 0.f) {
            for (uint li = 0; li < emitter_end(P); li++) {
                LightG l = c.lights[li];
                if ((l.has_spot&4u) || (P.limits.w && (P.guide_mode&16u)) || !lamp_visible_at(c,li,st.bounce-1u)) continue;
                if ((l.group >> 24u) & st.rtype) continue;
                float t;
                AnalyticHit hit;
                if (l.kind != 0u) {
                    if (l.kind == 2u && !FC_LIGHTMIX && P.limits.w && li + 1u == P.group_count) continue;
                    if (!round_light_hit(l, o, d, o - d * st.mis_distance, t_geo, hit)) continue;
                } else if (rect_intersect(o, d, l.a.xyz, l.b.xyz, l.c.xyz, l.a.w, l.b.w, l.d.xyz, t) && t < t_geo) {
                    float3 dummy;
                    float3 mis_o = o - d * st.mis_distance;
                    dummy = o + d * t;
                    float pdf_sa = rect_sample(mis_o, l.a.xyz, l.b.xyz, l.a.w, l.c.xyz, l.b.w, false, 0.0f, 0.0f, dummy);
                    hit = AnalyticHit{t, rect_radiance(l, t), pdf_sa};
                } else continue;
                float lp = hit.pdf * hit_selection(c,st.bounce,li,light_sel_pdf(c, (o - d * st.mis_distance), li,st.mis_n));
                float w = st.mis_pdf > 0.0f ? still_mis(P,st.mis_pdf,lp,false) : 1.0f;
                float3 clt = st.tp * hit.le * w;
                if (!sharp_caustics(P) && FC_HAS_VOLUME && local_fog(P) && st.bounce > 1u &&
                    roulette_depth(st.bounce, st.n_transp, st.mis_distance)) {
                    bool flight=!st.terminate_next && st.n_vol<P.volume_bounces && st.bounce<P.max_bounce;
                    clt = forward_emitter(c,o,d,hit.dist,st.tp,clt,sigma_t,flight);
                } else if (has_vol) {
                    clt *= fog_tr(c,sigma_t,o,d,hit.dist);
                }
                accumulate(c, l.group & 0xffffffu, st.L, clt, int(st.bounce) - 1);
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
                float3 pv, vol_w; LightSample ls; float phase_g;
                if (volume_nee(c,o,d,t_geo,u0,u1,u_light,s,pv,vol_w,ls,phase_g)) {
                    if (ls.pdf > 0.0f && !is_zero(ls.le) && lamp_visible_at(c,ls.emitter,st.bounce)) {
                        float3 tr_med = fog_tr(c,sigma_t,pv,ls.dir,ls.dist);
                        if (maxc(tr_med) > 1e-6f) {
                            float tmax = ls.dist * (1.0f - 1e-4f);
                            float vis = ls.unshadowed ? 1.f : shadow_tr(accel, c, pv, pv, ls.dir, tmax, 0xffffffffu, remaining, limits);
                            if (vis > 0.0f) {
                                float correction = flat_clamp(c,int(st.bounce)) ? ls.reference_ratio : 1.f;
                                float ph = hg_phase(dot(d,ls.dir),phase_g);
                                accumulate(c, ls.group, st.L, st.tp * vol_w * tr_med * ls.le * (ph * vis / (ls.pdf*correction)), int(st.bounce), correction);
                            }
                        }
                    }
                }
            }
            float3 tr_geo;
            if (!st.terminate_next && st.n_vol < P.volume_bounces && st.bounce < P.max_bounce) {
                float t; float3 wo;
                float tau=0.f;
                if(P.liquid_extent.w>0.f && roulette_depth(st.bounce,st.n_transp,st.mis_distance))interval_mass=1.f;
                if (volume_flight(c,o,d,t_geo,sigma_t,next4(s,c.sobol),tr_geo,t,wo,st.tp,PHYSICAL_FLIGHT,tau,interval_mass)) {
                    st.tp *= tr_geo;
                    if(interval_mass>=0.f && !survive_surface(st.tp,s,interval_mass))return false;
                    // Filter subsequent glossy lobes using the physical
                    // phase PDF, independent of the proposal chosen above.
                    st.min_ray_pdf = min(st.min_ray_pdf,hg_phase(dot(d,wo),fog_g(c,o+d*t)));
                    st.o = o+d*t; st.d = wo;
                    st.n_vol++; st.bounce++;
                    // Direct light was integrated independently along the segment.
                    // Suppress only the next hit on a light covered by that estimator.
                    st.mis_pdf = -1.f; st.mis_distance = 0.f;
                    st.diffuse_ray = false;
        st.camera_ray = false; st.aov_open = false;
                    st.path_len += t; return true;
                }
            } else {
                tr_geo = fog_tr(c,sigma_t,o,d,t_geo);
            }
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
            if (st.mis_pdf < 0.f && P.env_entry >= 0) w = 0.f;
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
        // A null hit preserves the last MIS vertex. Cycles tests the
        // incoming ray's transparent depth, independently of surface depth.
        uint rr_depth = (FC_HAS_TRANSPARENT && st.mis_distance > 0.f) ? st.n_transp : st.bounce;
        bool rr = P.limits.w ? (rr_depth > ((P.guide_mode&8u) ? 0u : 1u) && !(P.guide_mode&32u))
                             : roulette_depth(st.bounce, st.n_transp, st.mis_distance);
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
            if (mat_hidden(m) & st.rtype) transparency = 1.f;
            if (transparency > 0.0f) {
                float ua = next1(s);
                if (ua < transparency) {
                    if ((FC_HAS_VOLUME || P.limits.w) && rr && !survive_surface(st.tp, s, interval_mass)) {
#ifdef NB_STAGE_HIST
                        atomic_fetch_add_explicit(hist + 96u + hop, 1u, memory_order_relaxed);
#endif
                        return false;
                    }
                    if (bypass) st.tp*=m.color2.x;
                    // A surface invisible to the current ray is not a shader
                    // event. Count only real transparent bounces in new snapshots.
                    if (!skip_pane || !P.transparency.y) {
                        if (remaining == 0u) return false;
                        st.n_transp += 1;
                        // Unlike the other five kernel caps, Cycles stores
                        // transparent_max_bounce verbatim, without adding one.
                        if (P.transparency.y && st.n_transp >= transparent_limit) st.terminate_next = true;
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

        // Only a visible camera event owns the depth AOV. Include the near
        // clip and every straight-through segment; a miss keeps the sentinel.
        if (st.camera_ray) st.prim_depth = min(primary_clip_distance(P, d) + st.path_len, 65000.0f);

        // Null hits above must consume alpha first. On a prepared, dark secondary
        // surface with closed guides there is nothing left to accumulate on
        // termination. Texture emission only multiplies m.emis. Random walks
        // can change both the sampler and throughput and must keep the old order.
        // An emissive hit must collect its MIS contribution before roulette.
#if !defined(NB_PATH_LOG) && !defined(NB_LATE_SURFACE_RR)
        if (P.limits.w && !FC_HAS_VOLUME && !FC_HAS_RASTER && !fiber &&
            !st.camera_ray && !st.aov_open && is_zero(m.emis.xyz)) {
            if (st.terminate_next) return false;
            if (rr && !(m.flags & 4u)) {
                if (!survive_surface(st.tp, s, interval_mass)) {
#ifdef NB_STAGE_HIST
                    atomic_fetch_add_explicit(hist + 96u + hop, 1u, memory_order_relaxed);
#endif
                    return false;
                }
                // No sampling between here and the late site for these materials.
                rr = false;
            }
        }
#endif

        if (FC_HAS_TEXTURE && st.camera_ray && st.raster_depth<0.f && c.texscene->fog.w>0.f) st.raster_depth=st.path_len*dot(d,P.fwd.xyz);
        float3 smooth_n = n;
        float3 base = (m.flags&262144u) ? angle.xyz : m.base.xyz;
        float rough = m.base.w;
        if (!SIMPLE_SURFACES && m.proc != 0u) {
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
        if (fiber && P.strand_colors_start != 0u) {
            base *= strand_color(c.objinv + (P.strand_colors_start - 1u), seg / (P.curves.x - 1u), intercept);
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
            float3 grad=cell_gradient(c,slot,p,n,d,params.x,f,st.camera_ray);
            float3 bumped=safe_normalize(n-params.z*grad);
            n=safe_normalize(mix(n,bumped,saturate(params.y)));
        }
        if (backfacing) n = -n;
        if (m.flags & MATERIAL_NOISE_BUMP)
            n=noise_normal(c.objinv+uint(m.pscale),p,n,ng,st.footprint);
        if (FC_HAS_TEXTURE && (m.flags & 524288u)) {
            float3 reference=n;
            n=height_normal(c,h.tri,h.u,h.v,n,ng,st.footprint,c.objinv[uint(m.pscale)],backfacing,reference);
            coat_n=backfacing ? -reference : reference;
        }
        // A smooth captured sheet has no interior segment. Decide after
        // texture evaluation so mapped roughness or metal can opt a pixel
        // back into the full BSDF. See trace_path on the CPU.
        float3 entry_tint = 1.f;
        if (FC_HAS_TEXTURE && FC_HAS_TRANSMISSION && !fiber && m.p1.z > WEIGHT_CUTOFF) {
            float4 slab = c.texmats[tri.mat].slab;
            entry_tint = slab.xyz;
            if (slab.w != 0.f && m.p1.z >= .999f && metal <= .001f && rough <= .001f && m.p1.w <= .001f) {
                float3 sn = ensure_valid_specular_reflection(ng, wi, n);
                float f = fresnel_dielectric(max(0.f, dot(wi, sn)), max(m.p1.y, 1.001f)).x;
                if (next1(s) < f) {
                    float3 wo = safe_normalize(2.f * dot(wi, sn) * sn - wi);
                    if (dot(wo, ng) <= 0.f) return false;
                    st.d = wo;
                    st.camera_ray = false;
                    st.glossy_ray = true;
                    st.diffuse_ray = false;
                    st.rtype = RV_GLOSSY;
                    st.mis_pdf = 0.f;
                    st.mis_distance = 0.f;
                    st.bounce++;
                    st.n_gloss++;
                    if (st.bounce > P.max_bounce || (!NB_REF && st.n_gloss > P.transport.glossy)) return false;
                } else {
                    // Straight transmission keeps the previous MIS vertex,
                    // ray visibility and camera state, just like a null hit.
                    if (!remaining) return false;
                    st.tp *= base;
                    st.mis_distance += h.t;
                    st.n_transp++;
                }
                st.o = offset_ray(p, dot(ng, st.d) >= 0.f ? ng : -ng);
                // A straight-through thin pane advances the new origin slightly.
                if (st.camera_ray) st.path_len += dot(st.o - p, d);
                st.skip_tri = departure_id(P, h.tri);
                return !NB_REF || st.bounce < P.max_bounce;
            }
        }
        // Unresolved slope variance also broadens the specular lobe.
        if (m.flags & 64u) rough=min(1.f,pow(pow(rough,4.f)+1.f-m.pscale*m.pscale,.25f));

        float blur_pdf = (P.limits.w ? P.controls.z : P.transport.inv_blur) * st.min_ray_pdf;
        float blur = (NB_BLUR && (P.limits.w || P.transport.inv_blur > 0.f)) && (P.transport.directional || !sharp_caustics(P)) && blur_pdf < 1.0f ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

        Aov aov; aov.weighted=P.limits.w && !P.curves.x && !(P.guide_mode&64u);
        aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
        if (st.camera_ray) {
            st.surface_n=n;
            st.surface_distance=min(st.path_len,65000.f);
            st.surface_id=tri.mat+1u;
            st.surface_rough=rough;
            st.dielectric=m.p1.z>WEIGHT_CUTOFF;
        }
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
        Closure cl = build_closure(P.transport.directional != 0, st.diffuse_ray ? P.transport.caustics : 3u, m, c.tab, base, rough, coat_roughness, surface_ior, n, ng, wi, backfacing, blur, st.aov_open, aov, metal, emission, unlit, sheen_n, backfacing ? -coat_n : coat_n,1.f-pair_mix-reflection,false,float4(0),.5f,entry_tint);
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
                st.guide_distance=min(st.path_len,65000.f);
                st.guide_tag=1u+hash_combine(tri.obj,tri.mat);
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
                if (!random_walk(accel,c,tri.mat,m.color2.xyz,base,ng,u,entry,p,h,gain,seed,s,limits)) return false;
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
            if (!st.camera_ray && st.mis_pdf != 0.0f && P.mesh_entry >= 0) {
                uint mli = c.tri_to_mesh[h.tri];
                if (mli != 0xffffffffu) {
                    MeshL ml = c.meshl[mli];
                    float pm = ml.pm;
                    float cos_l = max(fabs(dot(gn, d)), 1e-6f);
                    float dist = h.t + st.mis_distance;
                    float lp = hit_selection(c,st.bounce,uint(P.mesh_entry),light_sel_pdf(c, o - d * st.mis_distance, uint(P.mesh_entry),st.mis_n)) * pm / ml.area * dist * dist / cos_l;
                    w = st.mis_pdf < 0.f ? 0.f : still_mis(P,st.mis_pdf,lp,false);
                }
            }
            accumulate(c, 1u, st.L, st.tp * cl.emission * w, int(st.bounce) - 1);
            PATH_ROW(16,float4(st.L,w));
            PATH_ROW(17,float4(cl.emission,2.f));
        }

        if (st.terminate_next) return false;

        if (rr && !survive_surface(st.tp, s, interval_mass)) {
#ifdef NB_STAGE_HIST
            atomic_fetch_add_explicit(hist + 96u + hop, 1u, memory_order_relaxed);
#endif
            return false;
        }

        if (cl.n == 0) return false;
        PATH_ROW(8,float4(st.tp,cl.sw_sum));

        bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
        bool delta = delta_glass(P, cl);
        float4 u_light = next4(s, c.sobol);
        float4 u_bsdf = next4(s, c.sobol);

        // Two antithetic estimates of the same conditional integral.
        // Both retain the single-proposal PDF used on emitter hits.
        bool paired_nee = P.fast_gi.z == 6.f && !st.camera_ray;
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
            if (delta) break;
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
                                             background && P.fast_gi.z==11.f && !diffuse_ao ? &diffuse : nullptr, ls.hidden);
                    if (!is_zero(fe.xyz)) {
                        float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                        if (fiber) so = m.color2.z > 0.f ? p : fiber_origin(center,tangent,radius,ls.dir);
                        float tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : INFINITY;
                        float3 tr_med = has_vol ? fog_tr(c,sigma_t,p,ls.dir,ls.dist) : float3(1.0f);
                        if (maxc(tr_med) > 1e-6f) {
                            float vis = ls.unshadowed ? 1.f : shadow_tr(accel, c, p, so, ls.dir, tmax, h.tri, remaining, limits);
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
        if (delta) {
            if (!sample_delta_glass(cl, wi, u_bsdf.w, wo, f, pdf, label)) return false;
        } else if (!sample_closure(c, cl, wi, u_bsdf, p, proposal, wo, f, pdf, label)) return false;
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
                float vis = (l.has_spot&2u) ? 1.f : shadow_tr(accel,c,p,so,wo,INFINITY,h.tri,remaining, limits);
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
        st.mis_pdf = (delta || label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR) ? 0.f : pdf;
        st.mis_distance = 0.0f;
        if (!delta && label != L_STRAIGHT && label != L_REFRACT && label != L_MIRROR) st.min_ray_pdf = min(st.min_ray_pdf, pdf);
        st.diffuse_ray = label == L_DIFFUSE;
        st.camera_ray = false;
        st.rtype = label_ray(label);
        // At edges keep the existing numerical offset to avoid hitting a
        // neighboring triangle of the same surface due to rounding.
        if (fiber) {
            st.o = m.color2.z > 0.f ? p : fiber_origin(center,tangent,radius,wo);
            st.skip_tri=0xffffffffu;
        } else if (FC_HAS_TRANSMISSION && ((m.p1.z > WEIGHT_CUTOFF && tri.gn.w>0.5f) || paired) && h.tri < SURFACE_TRI_MASK &&
            min(1.0f - h.u - h.v, min(h.u, h.v)) > 2e-7f) {
            TriV tv = c.triv[h.tri];
            st.o = tv.v0.xyz + h.u * tv.e1.xyz + h.v * tv.e2.xyz;
            st.skip_tri = h.tri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & (2u|8192u|131072u)) || mat_hidden(m) != 0u) ? SOURCE_ALPHA_BIT : 0u);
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

// The same shutter time drives pose, zoom, lens radius and the focal
// plane. Interpolate focal length (inverse frustum slope) for a zoom.
inline float4 shutter_optics(constant Params &P, float t) {
    float2 start = float2(P.half_w, P.half_h);
    float2 end = float2(P.right1.w, P.up1.w);
    float2 half_size = all(start == end) ? start : 1.f / mix(1.f / start, 1.f / end, t);
    float radius = P.aperture;
    if (radius != P.eye1.w) {
        if (radius > 0.f && P.eye1.w > 0.f) {
            // The timeline interpolates the f-stop, not the pupil radius.
            // Up to a fixed sensor scale, f-stop = 1 / (half_w * radius).
            float stop = mix(1.f / (start.x * radius), 1.f / (end.x * P.eye1.w), t);
            radius = 1.f / (half_size.x * stop);
        } else {
            // A pinhole has no finite f-stop.
            radius = mix(radius, P.eye1.w, t);
        }
    }
    return float4(half_size, radius, mix(P.focus, P.fwd1.w, t));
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
                         uint2 local_px [[thread_position_in_grid]]) {
    uint2 gid = local_px + uint2(P.pad_g0, P.group_count);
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
    HitG center = camera_guide_hit(A, c, clip_primary(P,o,d), d);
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
        float4 optics = float4(P.half_w, P.half_h, P.aperture, P.focus);
        float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
        if (P.has_cam_motion != 0u) {
            float rt = random[1].x;
            optics = shutter_optics(P, rt);
            eye = mix(eye, P.eye1.xyz, rt);
            fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
            right = safe_normalize(mix(right, P.right1.xyz, rt));
            up = safe_normalize(cross(right, fwd));
        }
        sx = (2.0f * fx / W - 1.0f) * optics.x + P.right.w;
        sy = (1.0f - 2.0f * fy / H) * optics.y + P.up.w;
        d = safe_normalize(fwd + right * sx + up * sy);
        o = eye;
        if (optics.z > 0.0f) {
            float2 dd = sample_disk(uc.z, uc.w);
            float3 lens = right * (dd.x * optics.z) + up * (dd.y * optics.z);
            float ft = optics.w / max(dot(d, fwd), 1e-6f);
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
                              uint2 local_px [[thread_position_in_grid]]) {
    uint2 gid = local_px + uint2(P.pad_g0, P.group_count);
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
        HitG hit = camera_guide_hit(A, c, clip_primary(P,P.eye.xyz,d), d);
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
        float4 optics = float4(P.half_w, P.half_h, P.aperture, P.focus);
        float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
        if (P.has_cam_motion != 0u) {
            float rt = random[1].x;
            optics = shutter_optics(P, rt);
            eye = mix(eye, P.eye1.xyz, rt);
            fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
            right = safe_normalize(mix(right, P.right1.xyz, rt));
            up = safe_normalize(cross(right, fwd));
        }
        sx = (2.0f * fx / W - 1.0f) * optics.x + P.right.w;
        sy = (1.0f - 2.0f * fy / H) * optics.y + P.up.w;
        d = safe_normalize(fwd + right * sx + up * sy);
        o = eye;
        if (optics.z > 0.0f) {
            float2 dd = sample_disk(uc.z, uc.w);
            float3 lens = right * (dd.x * optics.z) + up * (dd.y * optics.z);
            float ft = optics.w / max(dot(d, fwd), 1e-6f);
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
        HitG h = camera_guide_hit(A, c, P.eye.xyz, d);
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
        } else if (h.hit && (any(P.eye.xyz != Q.eye.xyz) || any(P.fwd.xyz != Q.fwd.xyz)
                             || (fresh_n == 3.f && config.w != 0u && config2.x == 1u)) &&
                   mats[tris[h.tri].mat].base.w < .45f && is_zero(mats[tris[h.tri].mat].emis.xyz)) {
            // Keep the complete sampling block on low-roughness surfaces
            // when a moving camera settles. Letting individual pixels skip
            // the fourth path on a new stationary frame causes visible speckle.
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
    bool packed8 = (P.packed_refine & 1u) != 0u;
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
    // Single-kernel stills dispatch horizontal bands in film order.
    // The ordered shutter sentinel is not a row offset.
    bool ordered = !FC_ADAPTIVE && P.sample_group==0xffffffffu;
    if (!ordered) gid.y += P.sample_group;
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

    // A second, sparse dispatch can replay exactly the same film pixels in
    // the tail of each accumulation buffer. Ordinary renders set both to 0.
    uint idx = gid.y * P.width + gid.x + P.replay_offset;
    uint2 pixel = film_px(P, gid * (1u + P.replay_stride_minus_one));
    uint px = pixel.x, py = pixel.y;
    if (FC_LIGHTMIX) {
        c.layers = groups + idx;
        if (P.sample_start == 0u) {
            for (uint i = 0; i < P.group_count; ++i) c.layers[i * P.width * P.height] = float4(0.f);
        }
    }
    float W = film_size(P).x, H = film_size(P).y;
    float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
    float3 sc = float3(0), sa = float3(0), sn = float3(0);
    float sum_lum2 = 0.0f;
    float sum_depth = 0.0f;
    float n_done = 0.0f;
    bool skip_pixel = false;
    // Continue the running sum in registers, in the same order as the
    // one-sample shutter. Never let a failed command become a new prefix.
    if(ordered && P.sample_start!=0u) {
        float4 c0=acc_c[idx],a0=acc_a[idx],n0=acc_n[idx];
        sc=c0.xyz;sa=a0.xyz;sn=n0.xyz;
        sum_lum2=c0.w;sum_depth=n0.w;n_done=a0.w;
    }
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
            float4 optics = float4(P.half_w, P.half_h, P.aperture, P.focus);
            float3 c_eye = eye, c_fwd = fwd, c_right = right, c_up = up;
            if (P.has_cam_motion != 0u) {
                float rt = to_unit(hash_u32(hash_combine(s.pixel_seed ^ 0x517cc1b7u, si)));
                optics = shutter_optics(P, rt);
                c_eye = mix(eye, P.eye1.xyz, rt);
                c_fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
                c_right = safe_normalize(mix(right, P.right1.xyz, rt));
                c_up = safe_normalize(cross(c_right, c_fwd));
            }
            float sx = (2.0f * fx / W - 1.0f) * optics.x + P.right.w;
            float sy = (1.0f - 2.0f * fy / H) * optics.y + P.up.w;
            float3 dir = safe_normalize(c_fwd + c_right * sx + c_up * sy);
            float3 o = c_eye, d = dir;
            if (optics.z > 0.0f) {
                float2 dd = sample_disk(uc.z, uc.w);
                float3 lens = c_right * (dd.x * optics.z) + c_up * (dd.y * optics.z);
                float ft = optics.w / max(dot(dir, c_fwd), 1e-6f);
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
            uint byte_offset = P.packed_refine & ~3u;
            device atomic_uint *limits = byte_offset
                ? reinterpret_cast<device atomic_uint *>(acc_c + byte_offset/16u) : nullptr;
            while (path_step(A, c, st, s, limits, incident)) {
#ifdef NB_STAGE_PRIMARY
                if (P.limits.w) break;
#endif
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
    // Uneven shutter intervals scale only the local sum, including the
    // second moment. albedo.w stays an exact count of completed paths.
    // Ordered packets already contain a prefix and always have zero weight.
    if (P.fwd.w > 0.f) {
        float weight = P.fwd.w;
        sc *= weight; sa *= weight; sn *= weight;
        sum_lum2 *= weight; sum_depth *= weight;
        class_a *= weight;
    }
    if (FC_ADAPTIVE) {
        if(P.sample_start==0u) acc_h[idx]=float4(class_a,0.f);
        else if(n_done>0.f) acc_h[idx]+=float4(class_a,0.f);
    }
    if (ordered || (P.sample_start == 0u && !(P.guide_mode & 0x100u))) {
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

// In the ordinary adaptive wavefront, L.w and half_sum.w can carry a
// coverage tag. Leave pilot classifiers, flight histories, importance
// weights and replay passes alone. Queue compaction and delta sampling
// do not change the meaning of either channel.
inline bool layered_coverage_pass(constant Params &P) {
    constexpr uint compatible = 0x1000u | 0x40u | 0x20u;
    return (P.guide_mode & ~compatible) == 0x800u && P.flight_guide == 0u;
}

struct WfOut {
    float4 L;   // xyz = radiance, w = 1.0 if path was spawned (adaptive tracking)
    half4 alb;  // xyz = albedo
    half4 nrm;  // xyz = normal
};

struct WfShadow {
    float4 so_tmax;  // xyz = shadow origin, w = tmax
    float4 d_pid;    // xyz = shadow dir,    w = as_type<float>(pid)
    float4 c_bclamp; // xyz = contrib,       w = as_type<float>(bounce | transparent_bounces << 8)
};

constant uint WF_TG = 64u;

kernel void wf_init(device uint *ctrl [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        for (uint i = 0u; i < 20u; i++) ctrl[i] = 0u;
    }
}

// Compact dispatches store their live count in pad_g0. Dense strips
// reuse that slot for their queue stride, independent of the full film.
inline uint wf_strip_stride(constant Params &P) {
    return (P.guide_mode & 0x1000u) ? 0u : P.pad_g0;
}

// Transpose the full packets of a compact work list. Keep each packet
// coherent and leave any partial packet exactly in place. Column c in
// this ragged matrix has floor(n/16) + (c < n%16) packets. The sum of
// all previous column lengths is c*(n/16)+min(c,n%16), so the intervals
// are disjoint and cover the list once. No film or random index changes.
inline uint wf_active_lane(constant Params &P, uint lane, uint live) {
#if NB_GLASS_WALK
    uint shift = P.transport.packet_shift;
    if (shift == 6u || shift == 8u) {
        uint packet = lane >> shift;
        uint n = live >> shift;
        if (packet < n) {
            uint col = packet & 15u;
            uint perm = col * (n >> 4) + min(col, n & 15u) + (packet >> 4);
            return (perm << shift) + (lane & ((1u << shift) - 1u));
        }
    }
#endif
    return lane;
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
    // Wavefront stills do not replay animation. Reuse the replay offset
    // slot as a row offset in both wavefront entry points. Never offset
    // the physical pixel twice when dispatching over compact indices.
    gid.y += P.replay_offset;
    // After a convergence check, the dense queue is a permutation of
    // surviving pixels. Keep sampler and accumulation coordinates physical.
    uint live = (P.guide_mode & 0x1000u) ? P.pad_g0 : 0u;
    uint lane_idx = gid.y * P.width + gid.x;
    uint npx = live ? live : P.width * P.height;
    bool valid = gid.x < P.width && lane_idx < npx && gid.z < P.sample_count;
    uint pid = 0u;
    if (valid) {
        uint pixel_idx = live ? active[wf_active_lane(P,lane_idx,live)] : lane_idx;
        // Only the queue is strip-local. The film pixel and Sobol
        // dimensions in states[pid] always remain in full-frame coordinates.
        uint stride = wf_strip_stride(P);
        pid = stride ? gid.z * stride + lane_idx - P.replay_offset * P.width : gid.z * npx + lane_idx;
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
            // A neighbour can wake this pixel after one or more skipped
            // intervals. Continue its own Sobol sequence without holes.
            uint start = P.adaptive_min_spp == 0xffffffffu && P.sample_start
                ? uint(acc_a[pixel_idx].w) : P.sample_start;
            uint si = start + gid.z + (P.guide_mode >> 16);
            uint2 coord = live ? uint2(pixel_idx % P.width, pixel_idx / P.width) : gid.xy;
            uint2 film = film_px(P, coord);
            uint px = film.x, py = film.y;
            Sampler s = sampler_new(px, py, P.seed, si);
            float4 uc = next4(s, sobol_t);
            // Edge-only queue. The tail of the reconstruction filter can cover
            // a tiny fraction of a very bright emitter or glossy rim. Sample
            // that tail more frequently and undo the change of variables in
            // the resolve, outside the path throughput / roulette calculation.
            float camera_weight=1.f;
            if ((P.guide_mode & 0x10000u)!=0u) {
                float2 u=uc.xy;
                uc.xy=.5f-.5f*cos(PI_F*u);
                camera_weight=.25f*PI_F*PI_F*sin(PI_F*u.x)*sin(PI_F*u.y);
            }
            float W = film_size(P).x, H = film_size(P).y;
            float fx = float(px) + 0.5f + filter_offset(ftab, P, uc.x) * (P.limits.w ? P.controls.w : 1.f);
            float fy = float(py) + 0.5f + filter_offset(ftab, P, uc.y) * (P.limits.w ? P.controls.w : 1.f);
            float4 optics = float4(P.half_w, P.half_h, P.aperture, P.focus);
            float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
            if (P.has_cam_motion != 0u) {
                float rt = to_unit(hash_u32(hash_combine(s.pixel_seed ^ 0x517cc1b7u, si)));
                optics = shutter_optics(P, rt);
                eye = mix(eye, P.eye1.xyz, rt);
                fwd = safe_normalize(mix(fwd, P.fwd1.xyz, rt));
                right = safe_normalize(mix(right, P.right1.xyz, rt));
                up = safe_normalize(cross(right, fwd));
            }
            float sx = (2.0f * fx / W - 1.0f) * optics.x + P.right.w;
            float sy = (1.0f - 2.0f * fy / H) * optics.y + P.up.w;
            float3 dir = safe_normalize(fwd + right * sx + up * sy);
            float3 o = eye, d = dir;
            if (optics.z > 0.0f) {
                float2 dd = sample_disk(uc.z, uc.w);
                float3 lens = right * (dd.x * optics.z) + up * (dd.y * optics.z);
                float ft = optics.w / max(dot(dir, fwd), 1e-6f);
                float3 pf = eye + dir * ft;
                o = eye + lens;
                d = safe_normalize(pf - o);
            }
            rays[pid].o_skip = float4(clip_primary(P,o,d), as_type<float>(0xffffffffu));
            rays[pid].d_len = float4(d, 0.0f);
            states[pid].tp_mis = float4(1.0f, 1.0f, 1.0f, 0.0f);
            states[pid].aov_minpdf = float4(1.0f, 1.0f, 1.0f, FLT_MAX);
            // camera_ray=1 (bit 24), terminate_next=0 (bit 25), aov_open=1 (bit 26)
            states[pid].meta = uint4(pixel_idx, si, s.group, (1u << 24) | (1u << 26) | (RV_CAMERA << 27));
            outs[pid].L = float4(0.0f, 0.0f, 0.0f, (P.guide_mode & 0x10000u) ? 1.f+camera_weight : 1.f);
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

inline void wf_prep_step_impl(device uint *ctrl, uint tid) {
    if (tid == 0u) {
        uint n_act = ctrl[0];
        ctrl[2] = n_act;
        ctrl[0] = 0u;
        ctrl[1] = 0u;
        ctrl[12] = 0u;
        ctrl[14] = ctrl[15] = 0u; // hit and miss reservations, one pair per bounce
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

kernel void wf_prep_step(device uint *ctrl [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    wf_prep_step_impl(ctrl, tid);
}

// Persistent opaque bindings share wf_shade slots. Only queue roles alternate.
kernel void wf_prep_step_bound(device uint *ctrl [[buffer(23)]], uint tid [[thread_position_in_grid]]) {
    wf_prep_step_impl(ctrl, tid);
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
inline HitG wf_candidate(primitive_acceleration_structure accel,
                         primitive_acceleration_structure taccel, constant Params &P,
                         device const uint *prim_to_tri, WfRay r,
                         device const TriG *tris, device const MatG *mats,
                         device const TriV *triv, device const uint *partners,
                         thread bool &need_exact, thread uint &left) {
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
        out = other_face(a, c, o, d, out.tri, INFINITY, false, left);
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
                    need_exact = true;
                }
            }
        }
    }
    return out;
}

inline void wf_intersect_impl(primitive_acceleration_structure accel,
                         primitive_acceleration_structure taccel,
                         constant Params &P,
                         device const uint *prim_to_tri,
                         device const WfRay *rays,
                         device float4 *hits,
                         device const uint *q_in,
                         device atomic_uint *ctrl,
                         device const TriG *tris,
                         device const MatG *mats,
                         device const TriV *triv,
                         device uint *q_exact,
                         device const uint *partners,
                         uint tid) {
    uint n_act = atomic_load_explicit(&ctrl[2], memory_order_relaxed);
    bool need_exact = false;
    bool found = false;
    uint left = QUERY_LIMIT;
    uint pid = 0u;
    if (tid < n_act) {
        pid = q_in[tid];
        WfRay r = rays[pid];
        HitG out = wf_candidate(accel,taccel,P,prim_to_tri,r,tris,mats,triv,partners,need_exact,left);
        if (need_exact && out.hit && as_type<uint>(r.o_skip.w)==0xffffffffu)
            hits[pid] = float4(out.t, out.u, out.v, as_type<float>(out.tri));
        if (!left) {
            record_limit(wf_limits(P, ctrl), 0u);
            need_exact = false;
            hits[pid] = aborted_hit();
        } else if (!need_exact) {
            hits[pid] = out.hit ? float4(out.t, out.u, out.v, as_type<float>(out.tri))
                                : float4(INFINITY, 0.0f, 0.0f, as_type<float>(0xffffffffu));
        }
        found = out.hit;
    }
    // Only opaque scenes have an unused exact queue. Group shade work
    // by writing IDs from opposite ends, leaving paths, Sobol indices and
    // sample reduction in film order. The two counts sum to n_act, so the
    // reserved ranges partition [0,n_act) even for partial SIMD groups.
    if (!FC_HAS_TRANSMISSION && !FC_HAS_TRANSPARENT && (P.packed_refine & SORT_OPAQUE)) {
        for (uint bin = 0u; bin < 2u; ++bin) {
            bool take = tid < n_act && found == (bin == 0u);
            uint rank = simd_prefix_exclusive_sum(uint(take));
            uint count = simd_sum(uint(take));
            uint head = 0u;
            if (simd_is_first() && count)
                head = atomic_fetch_add_explicit(&ctrl[14 + bin], count, memory_order_relaxed);
            head = simd_broadcast_first(head);
            if (take) {
                uint i = head + rank;
                q_exact[bin == 0u ? i : n_act - 1u - i] = pid;
            }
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
    wf_intersect_impl(accel, taccel, P, prim_to_tri, rays, hits, q_in, ctrl, tris, mats, triv, q_exact, partners, tid);
}

// Persistent opaque bindings share wf_shade slots. Only queue roles alternate.
kernel void wf_intersect_bound(primitive_acceleration_structure accel [[buffer(25)]],
                         primitive_acceleration_structure taccel [[buffer(27)]],
                         constant Params &P [[buffer(0)]],
                         device const uint *prim_to_tri [[buffer(26)]],
                         device const WfRay *rays [[buffer(16)]],
                         device float4 *hits [[buffer(17)]],
                         device const uint *q_in [[buffer(21)]],
                         device atomic_uint *ctrl [[buffer(23)]],
                         device const TriG *tris [[buffer(1)]],
                         device const MatG *mats [[buffer(3)]],
                         device const TriV *triv [[buffer(2)]],
                         device uint *q_exact [[buffer(28)]],
                         device const uint *partners [[buffer(29)]],
                         uint tid [[thread_position_in_grid]]) {
    wf_intersect_impl(accel, taccel, P, prim_to_tri, rays, hits, q_in, ctrl, tris, mats, triv, q_exact, partners, tid);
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
                               device atomic_uint *ctrl [[buffer(7)]],
                               device const TriG *tris [[buffer(8)]],
                               device const MatG *mats [[buffer(9)]],
                               device const TriV *triv [[buffer(10)]],
                               device const uint *partners [[buffer(11)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= atomic_load_explicit(&ctrl[12], memory_order_relaxed)) return;
    uint left = QUERY_LIMIT;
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
        HitG h = beauty_hit(A, c, r.o_skip.xyz, r.d_len.xyz, skip, left);
        hits[pid] = h.hit ? float4(h.t, h.u, h.v, as_type<float>(h.tri))
                          : float4(INFINITY, 0.0f, 0.0f, as_type<float>(0xffffffffu));
    } else {
        float4 wh = hits[pid];
        uint htri = as_type<uint>(wh.w);
        if (htri != 0xffffffffu) {
            TriV tv = triv[htri];
            float3 p = tv.v0.xyz + wh.y * tv.e1.xyz + wh.z * tv.e2.xyz;
            HitG partner = paired_boundary(A, c, p, htri, left);
            if (partner.hit && dot(r.d_len.xyz, tris[partner.tri].gn.xyz) > 0.0f) {
                hits[pid] = float4(wh.x, partner.u, partner.v, as_type<float>(partner.tri));
            }
        }
    }
    if (!left) {
        record_limit(wf_limits(P, ctrl), 0u);
        hits[pid] = aborted_hit();
    }
}

// The first strip is (E, E_back, S, _). The two constant entries
// at TAB_RES are followed by a second strip. Only the angle coordinate
// is left after specializing each trilinear table to a fixed material.
// Nonlinear gain and mixing still happen *after* interpolation.
inline float4 studio_knot(device const float4 *row, float mu) {
    uint lo,hi;
    float f;
    lerp_idx(sqrt(max(mu,0.f)),lo,hi,f);
    return mix(row[lo],row[hi],f);
}
inline float2 studio_loss(device const float4 *row, float mu, float eta) {
    float4 loss=studio_knot(row+TAB_RES+2u,mu);
    return eta>=1.f ? loss.xz : loss.yw;
}
inline float studio_layer(float alpha,float eta,float mu,float3 energy,float mean_loss) {
    if(alpha==0.f)return fresnel_dielectric(mu,eta).x;
    float single=mix(f0_from_ior(eta),1.f,energy.z);
    float multi=multi_tint(float3(fresnel_dielectric_fss(eta)),mean_loss).x;
    return saturate(mix(multi,single,energy.x));
}

// Narrow GGX on a pure dielectric. Sample the same visible normals, but
// use only the BSDF strategy. All emitters in this specialization subtend
// nonzero solid angle. The microfacet D, refraction Jacobian and incidence
// factors cancel in f*cos/pdf. No delta approximation or glossy filtering.
template<bool want_pdf, bool zero_loss=false>
inline bool transport_glass(thread const Closure &cl,float3 wi,float4 u,thread float3 &wo,thread float3 &ratio,thread uint &label,thread float &residual,thread float &pdf,
                            device const float4 *row=nullptr, bool sliced=false, bool needs_mis=true) {
    Lobe l=cl.lobes[0];
    float ci=dot(l.n,wi);
    if(ci<=0.f)return false;
    if(l.eta==1.f){
        wo=-wi; ratio=l.weight*l.tint; label=L_STRAIGHT; residual=u.w; pdf=0.f;
        return true;
    }
    float3 x,y;
    make_frame(l.n,x,y);
#if NB_RECIPROCAL
    float2 loss=(zero_loss || use_directional(cl))?float2(0.f):(sliced?studio_loss(row,ci,l.eta):residual_energy(cl.tab,l,ci));
    float prob=min(loss.x,.9f);
    if(u.y<prob) {
        wo=to_world(sample_cos_hemisphere(u.y/prob,u.z),x,y,l.n);
        if(dot(wo,cl.ng)<=0.f)return false;
        float4 value=compensated_lobe(cl,l,wi,wo,false);
        if(!(value.w>0.f))return false;
        pdf=value.w;
        ratio=value.xyz/pdf;
        residual=u.w;
        label=L_GLOSSY;
        return true;
    }
    u.y=(u.y-prob)/(1.f-prob);
#endif
    float alpha=ggx_alpha(l.alpha);
    float3 h=to_world(sample_vndf(to_local(wi,x,y,l.n),alpha,u.y,u.z),x,y,l.n);
    float chi=dot(wi,h);
    if(chi<=0.f)return false;
    float2 fc=fresnel_dielectric(chi,l.eta);
    float3 tr=l.tint*(1.f-fc.x);
    float pr=fc.x/max(fc.x+avg3(tr),1.e-12f);
    if(u.w<pr) {
        wo=h*(2.f*chi)-wi;
        ratio=l.weight*(fc.x/pr);
        label=L_GLOSSY;
    } else {
        float inv=1.f/l.eta;
        wo=safe_normalize(h*(chi*inv-fc.y)-wi*inv);
        ratio=l.weight*tr/(1.f-pr);
        label=L_TRANSMIT;
    }
    // Partition the branch dimension, not the independent VNDF sample.
    residual=clamp(label==L_GLOSSY ? u.w/pr : (u.w-pr)/(1.f-pr),0.f,0.99999994f);
    float co=dot(l.n,wo);
    if((label==L_TRANSMIT)!=(dot(cl.ng,wo)<0.f) || (label==L_TRANSMIT)!=(co<0.f))return false;
    float gi=1.f+ggx_lambda(ci,alpha*alpha);
    if(want_pdf)pdf=0.f;
    if((want_pdf && needs_mis)
#if NB_RECIPROCAL
       || (prob>0.f && label==L_GLOSSY)
#endif
    ) {
        // Keep the sampled half vector. Reconstructing it by subtracting
        // near-identical directions loses precision near the delta limit.
        float factor=.25f*pr;
        if(label==L_TRANSMIT) {
            float denom=chi-l.eta*fc.y;
            factor=(1.f-pr)*l.eta*l.eta*chi*fc.y/max(1.e-20f,denom*denom);
        }
        pdf=ggx_d_at(l.n,h,alpha*alpha)*factor/(ci*gi);
    }
    ratio*=gi/(gi+ggx_lambda(co,alpha*alpha));
#if NB_RECIPROCAL
    // Both reciprocal rows and the transmission multiplier's
    // coefficient are identically zero on this specialization.
    if(zero_loss || use_directional(cl))return true;
    if(label==L_TRANSMIT) {
        float ext=l.eta>=1.f?ci:-co;
        float3 gain;
        if(sliced) {
            float e=studio_knot(row,ext).x;
            gain=1.f+row[TAB_RES].xyz*((1.f-e)/e);
        }else gain=glass_energy_multiplier(cl.tab,l.alpha,ext,max(l.eta,1.f/l.eta),l.tint);
        ratio*=gain/(1.f-prob);
        if(want_pdf)pdf*=1.f-prob;
    }else if(prob>0.f) {
        float q=co*INV_PI_F;
        float out=sliced?studio_loss(row,co,l.eta).x:residual_energy(cl.tab,l,co).x;
        float3 tint=mix(l.tint,float3(1.f),fresnel_dielectric_fss(l.eta));
        float3 numerator=ratio*pdf+l.weight*multi_tint(tint,loss.y)*(loss.x*out*q/max(loss.y,1.e-8f));
        pdf=mix(pdf,q,prob);
        if(!(pdf>0.f))return false;
        ratio=numerator/pdf;
    }
#endif
    return true;
}

inline bool table_glass(thread const Closure &cl,float3 wi,float4 u,thread float3 &wo,thread float3 &ratio,thread uint &label,thread float &residual) {
    float unused;
    return transport_glass<false>(cl,wi,u,wo,ratio,label,residual,unused);
}

// Table transport. Camera visibility is tested by the primary ray at gather
// time, before any contribution is added. This avoids filtering the boundary
// of the glass into the visible table. Only L S+ D E is replaced.
constant float CAUSTIC_UNIT = 16384.f;
inline float2 table_uv(constant Params &P, device const uint *m, float3 p, thread float &inv_area) {
    if (m[29] == 1u || m[29]==4u || m[29]>=6u) {
        float scale = as_type<float>(m[26]);
        inv_area = scale * scale;
        return (p.xy - as_type<float2>(uint2(m[24],m[25]))) * scale + 0.5f * float(m[27]);
    }
    float3 v = p - P.eye.xyz;
    float z = dot(v, P.fwd.xyz);
    if (z <= 0.f) return float2(-1.f);
    float2 film = float2(P.width, P.height);
    // d(pixel x,y)/d(table area) for a pinhole; the cosine is in v.z.
    inv_area = film.x*film.y*fabs(v.z)/(4.f*P.half_w*P.half_h*z*z*z);
    float2 q = float2(dot(v,P.right.xyz)/P.half_w,-dot(v,P.up.xyz)/P.half_h);
    return (0.5f + 0.5f * q/z)*film;
}

kernel void caustic_emit(constant Params &P [[buffer(0)]], device uint *m [[buffer(1)]],
    primitive_acceleration_structure accel [[buffer(2)]], device const TriG *tris [[buffer(3)]],
    device const TriV *triv [[buffer(4)]], device const MatG *mats [[buffer(5)]],
    device const uint *p2t [[buffer(6)]], constant LightG *lights [[buffer(7)]],
    constant uint *sobol_t [[buffer(8)]],device const float *tab [[buffer(9)]], uint tid [[thread_position_in_grid]]) {
    uint i = tid + P.sample_start;
    Sampler s = sampler_new(0u,0u,P.seed^0x8e5ec4d1u,i);
    float4 u = next4(s,sobol_t);
    // Sample the power mixture with a nonzero floor for dim fill lights.
    float sum = 0.f;
    for (uint j=0u;j<P.n_lights;j++) sum += lights[j].le.w;
    bool progressive=(m[21]&4u)!=0u;
    uint li=0u;
    float prob=0.f;
    if(progressive) {
        // Each emitter receives a contiguous Sobol interval. Use the
        // actual integer quota in its PDF, including the final remainder.
        float cdf=0.f;
        uint begin=0u;
        for(;li<P.n_lights;li++) {
            cdf+=.9f*lights[li].le.w/sum+.1f/float(P.n_lights);
            uint end=li+1u==P.n_lights ? P.sample_count :
                clamp(uint(round(cdf*float(P.sample_count))),begin+1u,
                      P.sample_count-(P.n_lights-1u-li));
            if(i<end) {
                prob=float(end-begin)/float(P.sample_count);
                break;
            }
            begin=end;
        }
    } else {
        float sel = to_unit(hash_u32(i^P.seed));
        for (;li<P.n_lights;li++) {
            prob=0.9f*lights[li].le.w/sum+0.1f/float(P.n_lights);
            if (sel<prob || li+1u==P.n_lights) break;
            sel-=prob;
        }
    }
    LightG l=lights[li];
    float3 o=l.a.xyz+(u.x-.5f)*l.a.w*l.b.xyz+(u.y-.5f)*l.b.w*l.c.xyz;
    float3 v=P.glass_guide.xyz-o;
    float r2=P.glass_guide.w*P.glass_guide.w, dist2=dot(v,v);
    float inv=dist2<=r2 ? 2.f : 1.f-sqrt(max(0.f,1.f-r2/dist2));
    float3 axis=dist2<=r2 ? l.d.xyz : normalize(v), ax,ay;
    make_frame(axis,ax,ay);
    float z=1.f-inv*u.z, rr=sqrt(max(0.f,1.f-z*z)), phi=6.28318530718f*u.w;
    float3 d=to_world(float3(rr*cos(phi),rr*sin(phi),z),ax,ay,axis);
    float ce=dot(d,l.d.xyz);
    if (ce<=0.f) return;
    // Cone solid angle / pi, area PDF and light choice PDF. A hit histogram
    // already includes the receiver cosine, so it must not be applied twice.
    float3 power=l.le.xyz*(l.a.w*l.b.w*ce*2.f*inv/(float(P.sample_count)*prob));
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    uint refl=0u, trans=0u;
    uint limit=m[29]==4u ? min(6u,P.max_bounce) : P.max_bounce;
    for (uint b=0u;b<=limit;b++) {
        auto h=it.intersect(ray(o,d,0.000002f,INFINITY),accel);
        if (h.type!=intersection_type::triangle) return;
        uint k=p2t[h.primitive_id];
        TriG t=tris[k];
        TriV tv=triv[k];
        float2 uv=h.triangle_barycentric_coord;
        o=tv.v0.xyz+uv.x*tv.e1.xyz+uv.y*tv.e2.xyz;
        device const MatG &mat=mats[t.mat];
        if (mat.p1.z==0.f) {
            if (b==0u || d.z>=0.f || t.gn.z<0.99999f || (m[29]!=8u && fabs(o.z-P.focus)>0.00002f)) return;
            float inv_area=0.f;
            float2 q=table_uv(P,m,o,inv_area);
            if (!all(q>=0.f) || !all(q<float2(m[27],m[28]))) return;
            uint at=32u+4u*(uint(q.x)+uint(q.y)*m[27]);
            device atomic_uint *a=reinterpret_cast<device atomic_uint *>(m);
            if(m[29]==8u) {
                // Four independent winner slots. A noisy proposal only
                // changes variance, since no photon energy is gathered.
                float2 oct=-d.xy/(fabs(d.x)+fabs(d.y)+fabs(d.z));
                uint2 bits=uint2(clamp((oct+1.f)*1023.5f+0.5f,0.f,2047.f));
                uint rank=hash_u32(i^0x21367c45u);
                uint entry=bits.x|(bits.y<<11u)|(rank&0xffc00000u);
                atomic_fetch_max_explicit(a+at+(rank&3u),entry,memory_order_relaxed);
                atomic_fetch_add_explicit(a+30,1u,memory_order_relaxed);
                return;
            }
            if (m[29]==3u) {
                if (refl!=0u || trans<2u) return;
                // One deterministic, randomly prioritised seed per pixel.
                float2 oct=-d.xy/(fabs(d.x)+fabs(d.y)+fabs(d.z));
                uint2 bits=uint2(clamp((oct+1.f)*1023.5f+0.5f,0.f,2047.f));
                uint seed=bits.x|(bits.y<<11u)|(li<<22u)|(hash_u32(i^0x26c5a91bu)&0xfc000000u);
                atomic_fetch_max_explicit(a+at+3+4u*m[27]*m[28],seed,memory_order_relaxed);
                atomic_fetch_add_explicit(a+30,1u,memory_order_relaxed);
                return;
            }
            // Disjoint bins for camera paths with different remaining depths.
            // Sum suffixes after the separable filters, never duplicate flux.
            if(m[29]==6u) {
                uint bin=(b>8u || refl>3u) ? 0u : b>6u ? 1u : b>4u ? 2u : 3u;
                at+=4u*m[27]*m[28]*bin;
            }
            if(m[29]==7u) {
                // Nested (bounce, glossy) budgets: 12/P.transport.glossy, 10/4, 8/4, 8/3,
                // 6/2, 4/2, 2/1, 2/0. Each photon is deposited only once.
                uint by_depth=b>10u?0u:b>8u?1u:b>6u?3u:b>4u?4u:b>2u?5u:7u;
                uint by_refl=refl>4u?0u:refl==4u?2u:refl==3u?3u:refl==2u?5u:refl==1u?6u:7u;
                at+=4u*m[27]*m[28]*min(by_depth,by_refl);
            }
            float3 value=power*(inv_area*CAUSTIC_UNIT);
            if (!all(value>=0.f) || maxc(value)>4.e9f) {
                atomic_store_explicit(a+31,1u,memory_order_relaxed);
                return;
            }
            if(progressive) {
                // Cloud-in-cell in the *receiver plane*. The four deposits
                // sum to the same integer flux as one point hit. Clamp
                // border recipients, never the photon's radiance.
                uint w=m[27],h=m[28];
                uint plane=at-4u*(uint(q.x)+uint(q.y)*w);
                float2 center=clamp(q-.5f,float2(0.f),float2(w-1u,h-1u));
                uint2 lo=uint2(center),hi=min(lo+1u,uint2(w-1u,h-1u));
                float2 f=fract(center);
                uint4 at4=plane+4u*(uint4(lo.x,hi.x,lo.x,hi.x)+w*uint4(lo.y,lo.y,hi.y,hi.y));
                for(uint j=0u;j<3u;j++) {
                    uint inc=uint(value[j]+.5f);
                    uint north=min(inc,uint(round(float(inc)*f.y)));
                    uint south=inc-north;
                    uint left=min(south,uint(round(float(south)*f.x)));
                    uint right=min(north,uint(round(float(north)*f.x)));
                    uint4 parts=uint4(south-left,left,north-right,right);
                    for(uint k=0u;k<4u;k++) {
                        uint old=atomic_fetch_add_explicit(a+at4[k]+j,parts[k],memory_order_relaxed);
                        if(old+parts[k]<old)atomic_store_explicit(a+31,1u,memory_order_relaxed);
                    }
                }
            } else {
                for(uint j=0u;j<3u;j++) {
                    uint inc=uint(value[j]+0.5f);
                    uint was=atomic_fetch_add_explicit(a+at+j,inc,memory_order_relaxed);
                    if (was+inc<was) atomic_store_explicit(a+31,1u,memory_order_relaxed);
                }
            }
            atomic_fetch_add_explicit(a+at+3,1u,memory_order_relaxed);
            atomic_fetch_add_explicit(a+30,1u,memory_order_relaxed);
            return;
        }
        bool back=dot(t.gn.xyz,d)>0.f;
        float3 ng=back ? -t.gn.xyz : t.gn.xyz;
        float3 ns=(1.f-uv.x-uv.y)*float3(t.n0.xyz)+uv.x*float3(t.n1.xyz)+uv.y*float3(t.n2.xyz);
        ns=dot(ns,ns)>1.e-10f ? normalize(back ? -ns : ns) : ng;
        ns=ensure_valid_specular_reflection(ng,-d,ns);
        float eta=back ? 1.f/mat.p1.y : mat.p1.y;
        // Sample the same visible-normal distribution as the eye path.
        float alpha=mat.base.w*mat.base.w;
        float3 smooth_n=ns, incoming=-d;
        float4 ub=next4(s,sobol_t);
        if((m[21]&2u)!=0u){
            uint h0=hash_u32(hash_combine(i,P.seed^b));
            ub=float4(0.f,to_unit(h0),to_unit(hash_u32(h0+1u)),to_unit(hash_u32(h0+2u)));
        }
#if NB_RECIPROCAL
        // Importance transport: use the same additional reflection
        // density as the camera. Its probability depends on the light
        // incidence cosine. The external glass gain is reciprocal.
        float si0=dot(smooth_n,incoming);
        if(si0<=0.f)return;
        Lobe gl;gl.kind=K_GLASS;gl.alpha=alpha;gl.intrinsic=alpha;gl.eta=eta;gl.tint=sqrt(max(mat.base.xyz,float3(0.f)));
        float2 loss=P.transport.directional ? float2(0.f) : residual_energy(tab,gl,si0);
        float prob_ms=min(loss.x,.9f);
        if(ub.y<prob_ms) {
            make_frame(ns,ax,ay);
            d=to_world(sample_cos_hemisphere(ub.y/prob_ms,ub.z),ax,ay,ns);
            if(dot(d,ng)<=0.f || ++refl>P.transport.glossy)return;
            // Only need the sampled half-vector to evaluate the mixture.
            ns=safe_normalize(d+incoming);
        } else {
            ub.y=(ub.y-prob_ms)/(1.f-prob_ms);
#endif
        if (alpha>0.f) {
            make_frame(ns,ax,ay);
            float3 wil=to_local(-d,ax,ay,ns);
            ns=to_world(sample_vndf(wil,ggx_alpha(alpha),ub.y,ub.z),ax,ay,ns);
        }
        float ci=-dot(d,ns);
        if(ci<=0.f) return;
        float2 fc=fresnel_dielectric(ci,eta);
        if(ub.w<fc.x) {
            d=normalize(d+ns*(2.f*ci));
            if(dot(d,ng)<=0.f || ++refl>P.transport.glossy) return;
        } else {
            d=normalize((d+ns*ci)/eta-ns*fc.y);
            if(dot(d,ng)>=0.f || ++trans>P.transport.transmission) return;
            power*=sqrt(max(mat.base.xyz,float3(0.f)));
        }
#if NB_RECIPROCAL
        }
#endif
        if ((m[21]&1u)!=0u) {
            // Convert importance transport from geometric to shading normals.
            // Use the exit cosine for the reciprocal (eye) energy multiplier.
            float si=dot(smooth_n,incoming),so=fabs(dot(smooth_n,d));
            float gi=dot(ng,incoming),go=fabs(dot(ng,d));
            if(min(si*go,gi*so)<=0.f) return;
            float a=ggx_alpha(alpha);
            float lambda=1.f+ggx_lambda(si,a*a);
            float masking=lambda/(lambda+ggx_lambda(so,a*a));
#if NB_RECIPROCAL
            if(P.transport.directional) {
                // For importance transport use the reverse camera event's
                // incident angle and its side of the dielectric.
                float rev_eta=dot(d,ng)<0.f ? 1.f/eta : eta;
                power*=glass_energy_multiplier(tab,alpha,so,rev_eta,gl.tint,true)*masking;
            } else if(dot(d,ng)<0.f) {
                float ext=eta>=1.f?si:so;
                power*=glass_energy_multiplier(tab,alpha,ext,max(eta,1.f/eta),gl.tint)/(1.f-prob_ms);
                power*=masking;
            } else if(prob_ms>0.f) {
                float pr=fresnel_dielectric(dot(incoming,ns),eta).x;
                float single=ggx_d_at(smooth_n,ns,a*a)*(.25f*pr)/(si*lambda);
                float q=so*INV_PI_F;
                float out=residual_energy(tab,gl,so).x;
                float3 tint=mix(gl.tint,float3(1.f),fresnel_dielectric_fss(eta));
                float3 extra=multi_tint(tint,loss.y)*(loss.x*out*q/max(loss.y,1.e-8f));
                power*=(single*masking+extra)/max(mix(single,q,prob_ms),1.e-20f);
            } else power*=masking;
#else
            float rev_eta=dot(d,ng)<0.f ? 1.f/eta : eta;
            power*=glass_energy_multiplier(tab,alpha,so,rev_eta,sqrt(max(mat.base.xyz,float3(0.f))),P.transport.directional!=0u)*masking;
#endif
            power*=(si*go)/(gi*so);
        }
    }
}

// Shared by queued and opaque inline visibility. Apply indirect
// clamping and finite checks in exactly the same order.
inline void wf_apply_shadow(primitive_acceleration_structure accel, primitive_acceleration_structure taccel,
                            constant Params &P, device const TriG *tris, device const MatG *mats,
                            device const uint *prim_to_tri, WfShadow sh, device WfOut *outs,
                            device atomic_uint *ctrl, float3 sp, uint skip_tri) {
    Ctx c;
    c.P = &P;
    c.tris = tris;
    c.mats = mats;
    c.prim_to_tri = prim_to_tri;
    Accels A;
    A.opaque = accel;
    A.transp = taccel;
    // A shadow ray inherits the transparent bounce count of its parent path.
    uint counts = as_type<uint>(sh.c_bclamp.w);
    float vis = shadow_tr(A, c, sp, sh.so_tmax.xyz, sh.d_pid.xyz, sh.so_tmax.w, skip_tri,
                          P.transport.transparent - min(counts >> 8, P.transport.transparent), wf_limits(P, ctrl));
    if (vis > 0.0f) {
        uint pid = as_type<uint>(sh.d_pid.w);
        float3 cc = sh.c_bclamp.xyz * vis;
        if (isfinite(cc.x) && isfinite(cc.y) && isfinite(cc.z)) {
            int bclamp = int(counts & 0xffu);
            if (!NB_UNCLAMPED && (!sharp_caustics(P) || P.transport.directional)) {
                float limit = bclamp > 0 ? P.transport.indirect : P.transport.direct;
                float s = fabs(cc.x) + fabs(cc.y) + fabs(cc.z);
                if (limit > 0.f && s > limit) cc *= limit / s;
            }
            // Only the opaque bound and inline paths use this helper.
            // A lane owns the only contribution to its path here.
            outs[pid].L.xyz += cc;
        }
    }
}

// Separable kernel density estimate in world or sensor coordinates. Never
// filter the camera image, material or direct shadow. All weights sum to one.
kernel void caustic_filter(constant Params &P [[buffer(0)]],device uint *m [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    uint w=m[27],h=m[28],n=w*h;
    device float4 *planes=reinterpret_cast<device float4 *>(m+32);
    // Adaptive photon density estimate. Use the *light* samples alone
    // for orientation, never any camera pixel, reference or screen ROI.
    // Six: a pilot density across all disjoint path lengths. Square
    // root stabilizes the variance of the gradient in the dim flanks.
    if(P.sample_start==6u) {
        device const uint4 *bins=reinterpret_cast<device const uint4 *>(m+32);
        float3 flux=0.f;
        for(uint k=0u;k<8u;k++)flux+=float3(bins[i+k*n].xyz);
        planes[i+8u*n]=float4(sqrt(avg3(flux)/CAUSTIC_UNIT),0.f,0.f,0.f);
        return;
    }
    if(P.sample_start==7u) {
        // Pool gradients over a 7x7 window. G / trace(G) is isotropic
        // in noise and becomes a projector on the normal of a ridge.
        int x=int(i%w), y=int(i/w);
        float3 g=0.f;
        device const float4 *pilot=planes+8u*n;
        for(int dy=-3;dy<=3;dy++)for(int dx=-3;dx<=3;dx++) {
            int xx=x+dx,yy=y+dy;
            if(xx<2 || yy<2 || xx>=int(w)-2 || yy>=int(h)-2)continue;
            int k=xx+yy*int(w);
            float a=pilot[k+2].x-pilot[k-2].x;
            float b=pilot[k+2*int(w)].x-pilot[k-2*int(w)].x;
            g+=float3(a*a,2.f*a*b,b*b);
        }
        float trace=g.x+g.z;
        float3 radial=float3(1.f,0.f,1.f);
        float3 G=trace>1.e-16f?g/trace:.5f*radial;
        float coherence=length(float2(G.x-G.z,G.y));
        float ratio=float(P.adaptive_min_spp)*.1f;
        float inv=1.f/(ratio*ratio);
        float3 precision=mix(.5f*(1.f+inv)*radial,inv*radial+(1.f-inv)*G,coherence);
        float3 q=precision*(-.5f/(P.adaptive_threshold*P.adaptive_threshold));
        float den=0.f;
        for(int dy=-3;dy<=3;dy++)for(int dx=-3;dx<=3;dx++) {
            if(uint(x+dx)>=w || uint(y+dy)>=h)continue;
            den+=exp(dot(q,float3(dx*dx,dx*dy,dy*dy)));
        }
        // Reuse dead per-slice hit counters. RGB atomics are left
        // intact. No change to the original two-buffer memory bound.
        device uint *dst=m+32u+4u*i+3u;
        dst[0]=as_type<uint>(q.x);
        dst[4u*n]=as_type<uint>(q.y);
        dst[8u*n]=as_type<uint>(q.z);
        dst[12u*n]=as_type<uint>(1.f/den);
        return;
    }
    if(P.sample_start==8u) {
        // Gather a source-normalized splat. At borders the denominator
        // counts only real destinations. One matrix for all RGB layers.
        int x=int(i%w), y=int(i/w);
        device const uint4 *bins=reinterpret_cast<device const uint4 *>(m+32);
        float3 sum[8];
        for(uint k=0u;k<8u;k++)sum[k]=0.f;
        for(int dy=-3;dy<=3;dy++)for(int dx=-3;dx<=3;dx++) {
            if(uint(x+dx)>=w || uint(y+dy)>=h)continue;
            uint j=uint(x+dx)+uint(y+dy)*w;
            float3 q=as_type<float3>(uint3(bins[j].w,bins[j+n].w,bins[j+2u*n].w));
            float wt=exp(dot(q,float3(dx*dx,dx*dy,dy*dy)))*as_type<float>(bins[j+3u*n].w);
            for(uint k=0u;k<8u;k++)sum[k]+=wt*float3(bins[j+k*n].xyz);
        }
        for(uint k=0u;k<8u;k++)planes[i+(8u+k)*n]=float4(sum[k]/CAUSTIC_UNIT,0.f);
        return;
    }
    if(P.sample_start==5u) {
        // Estimate the local trend separately from the narrow density
        // reconstruction. This scalar is used only as a slope limiter.
        // Read an immutable plane and write into the unused second half.
        uint pos=i%n,x=pos%w,y=pos/w;
        float total=0.f,den=0.f;
        for(int v=-2;v<=2;v++) for(int u=-2;u<=2;u++) {
            if(uint(int(x)+u)>=w || uint(int(y)+v)>=h)continue;
            float wgt=float((3-abs(v))*(3-abs(u)));
            total+=wgt*avg3(planes[int(i)+v*int(w)+u].xyz);
            den+=wgt;
        }
        planes[i+n*m[20]]=float4(planes[i].xyz,total/den);
        return;
    }
    if(P.sample_start==3u) {
        // Exchange equal and opposite flux along each valid pair. A dark
        // neighbour can give up at most 1/8 of its own channel per pair.
        // No clipping of the final field and no extrapolation at the border.
        uint cell=i%n;
        uint x=cell%w,y=cell/w,d=P.adaptive_min_spp;
        float3 a=planes[i].xyz;
        float3 exchange=0.f;
        for(uint axis=0u;axis<4u;axis++) {
            uint pos=axis<2u?x:y;
            uint count=axis<2u?w:h;
            uint jump=axis<2u?d:d*w;
            bool left=(axis&1u)!=0u;
            if(left?pos<d:pos+d>=count)continue;
            uint j=left?i-jump:i+jump;
            float3 b=planes[j].xyz;
            if(P.sample_count==0u) {
                // Minmod limiter across four equally spaced centres.
                // On either side of a peak, at a step, or on a plateau
                // opposing slopes suppress the exchange. A matched pair
                // computes the same donor RGB and exactly opposite signs.
                if(left?(pos<2u*d || pos+d>=count):(pos<d || pos+2u*d>=count))continue;
                float a0=planes[i].w,b0=planes[j].w;
                float c0=planes[left?i+jump:i-jump].w;
                float d0=planes[left?j-jump:j+jump].w;
                float sign_ab=a0>=b0?1.f:-1.f;
                float mag=max(0.f,min(abs(a0-b0),min(sign_ab*(c0-a0),sign_ab*(b0-d0))));
                float portion=min(.2f,P.adaptive_threshold*mag/max(1.e-7f,min(a0,b0)));
                exchange+=sign_ab*portion*(a0>=b0?b:a);
            } else {
                float3 limit=min(a,b)*0.125f;
                exchange+=clamp((a-b)*P.adaptive_threshold,-limit,limit);
            }
        }
        planes[i+n*m[20]]=float4(a+exchange,0.f);
        return;
    }
    if(P.sample_start==4u) {
        planes[i]=planes[i+n*m[20]];
        return;
    }
    if(P.sample_start==2u) {
        float4 sum=planes[i+(m[20]-1u)*n];
        for(int k=int(m[20])-2;k>=0;k--) {
            uint j=i+uint(k)*n;
            sum+=planes[j];
            planes[j]=sum;
        }
        return;
    }
    uint slice=i/n;
    i%=n;
    bool first=P.sample_start==0u;
    int delta=first ? 1 : int(w);
    int pos=int(first ? i%w : i/w);
    float sigma=P.adaptive_threshold;
    int radius=int(ceil(3.f*sigma));
    float3 sum=0.f;float den=0.f;
    device uint4 *cells=reinterpret_cast<device uint4 *>(m+32)+slice*n;
    n*=m[20];
    for(int j=max(-radius,-pos);j<=min(radius,int(first?w:h)-1-pos);j++) {
        float wt=exp(-0.5f*float(j*j)/(sigma*sigma));
        uint k=uint(int(i)+j*delta);
        sum+=wt*(first ? float3(cells[k].xyz)/CAUSTIC_UNIT : as_type<float3>(cells[k+n].xyz));
        den+=wt;
    }
    cells[i+(first?n:0u)]=as_type<uint4>(float4(sum/den,0.f));
}
inline bool table_lookup(constant Params &P,device atomic_uint *ctrl,float3 p,uint slice,thread float3 &out) {
    device const uint *m=reinterpret_cast<device const uint *>(ctrl);
    float unused=0.f;
    float2 q=table_uv(P,m,p,unused)-.5f;
    uint w=m[27],h=m[28];
    if(!all(q>=0.f) || !all(q<float2(w-1u,h-1u))) return false;
    uint i=uint(q.x)+uint(q.y)*w+slice*w*h;
    float2 f=fract(q);
    device const float4 *c=reinterpret_cast<device const float4 *>(m+32);
    out=mix(mix(c[i].xyz,c[i+1].xyz,f.x),mix(c[i+w].xyz,c[i+w+1].xyz,f.x),f.y);
    return true;
}

// All-transmission specular manifold. A successful Newton solve provides an
// importance proposal only. No determinant weights or missing-branch bias
// from treating a single root as the entire integral.
inline bool manifold_residual(primitive_acceleration_structure accel,
    device const TriG *tris, device const TriV *triv, device const MatG *mats,
    device const uint *p2t, thread const LightG &l,float3 o,float3 d,
    thread float2 &e, thread uint &chain) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    chain=0u;
    for(uint b=0u;b<=8u;b++) {
        auto h=it.intersect(ray(o,d,2.e-6f,INFINITY),accel);
        if (h.type!=intersection_type::triangle) {
            float den=dot(d,l.d.xyz);
            if (b<2u || den>=-1.e-5f) return false;
            float dist=dot(l.a.xyz-o,l.d.xyz)/den;
            float3 delta=(o-l.a.xyz)+d*dist;
            e=float2(dot(delta,l.b.xyz),dot(delta,l.c.xyz));
            return dist>0.f && all(abs(e)<float2(l.a.w,l.b.w)*1.5f);
        }
        uint k=p2t[h.primitive_id];
        TriG t=tris[k];
        device const MatG &mat=mats[t.mat];
        if(mat.p1.z==0.f)return false;
        bool back=dot(t.gn.xyz,d)>0.f;
        chain=hash_combine(chain,2u*t.obj+uint(back));
        float2 uv=h.triangle_barycentric_coord;
        TriV tv=triv[k];
        o=tv.v0.xyz+uv.x*tv.e1.xyz+uv.y*tv.e2.xyz;
        float3 ng=back ? -t.gn.xyz : t.gn.xyz;
        float3 ns=(1.f-uv.x-uv.y)*float3(t.n0.xyz)+uv.x*float3(t.n1.xyz)+uv.y*float3(t.n2.xyz);
        if (dot(ns,ns)<=1.e-10f) return false;
        ns=ensure_valid_specular_reflection(ng,-d,normalize(back ? -ns : ns));
        float ci=-dot(ns,d);
        float eta=back ? 1.f/mat.p1.y : mat.p1.y;
        float ct=fresnel_dielectric(ci,eta).y;
        if(ct<=0.f || ci<=0.f)return false;
        d=normalize((d+ns*ci)/eta-ns*ct);
        if(dot(d,ng)>=0.f)return false;
    }
    return false;
}

kernel void caustic_solve(constant Params &P [[buffer(0)]],device uint *m [[buffer(1)]],
    primitive_acceleration_structure accel [[buffer(2)]],device const TriG *tris [[buffer(3)]],
    device const TriV *triv [[buffer(4)]],device const MatG *mats [[buffer(5)]],
    device const uint *p2t [[buffer(6)]],constant LightG *lights [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
    uint seed=m[32u+4u*(i+P.width*P.height)+3u];
    if (!seed) return;
    device atomic_uint *a=reinterpret_cast<device atomic_uint *>(m);
    atomic_fetch_add_explicit(a+22,1u,memory_order_relaxed);
    float2 uv=(float2(i%P.width,i/P.width)+0.5f)/float2(P.width,P.height);
    float3 view=P.fwd.xyz+(2.f*uv.x-1.f)*P.half_w*P.right.xyz+(1.f-2.f*uv.y)*P.half_h*P.up.xyz;
    if(view.z>=-1.e-6f) return;
    float3 p=P.eye.xyz+view*((P.focus-P.eye.z)/view.z);
    float2 xy=float2(seed&2047u,(seed>>11u)&2047u)*(2.f/2047.f)-1.f;
    float3 d=normalize(float3(xy,max(0.f,1.f-fabs(xy.x)-fabs(xy.y))));
    LightG l=lights[(seed>>22u)&15u];
    float2 wh=float2(l.a.w,l.b.w);
    float last=INFINITY;
    uint prev=0u;
    // Differentiate in the tangent plane. A branch change or noncontracting
    // step means ordinary cosine sampling for this pixel.
    for (uint step=0u;step<5u;step++) {
        float3 x,y;
        make_frame(d,x,y);
        const float h=0.00025f;
        float2 e,ex,ey; uint c,cx,cy;
        if(!manifold_residual(accel,tris,triv,mats,p2t,l,p,d,e,c) ||
            (step && prev!=c) || length(e)>=last ||
            !manifold_residual(accel,tris,triv,mats,p2t,l,p,normalize(d+h*x),ex,cx) ||
            !manifold_residual(accel,tris,triv,mats,p2t,l,p,normalize(d+h*y),ey,cy) ||
            c!=cx || c!=cy) return;
        float2 dx=(ex-e)/h,dy=(ey-e)/h;
        float det=dx.x*dy.y-dx.y*dy.x;
        if(fabs(det)<1.e-3f) return;
        if(all(abs(e)<wh*0.01f)) {
            float radius=clamp(sqrt(l.a.w*l.b.w/(PI_F*fabs(det)))*1.45f,0.02f,0.22f);
            device float4 *map=reinterpret_cast<device float4 *>(m+32);
            map[i]=float4(d,cos(radius));
            atomic_fetch_add_explicit(a+23,1u,memory_order_relaxed);
            return;
        }
        last=length(e);
        prev=c;
        float2 delta=float2(dy.y*e.x-dy.x*e.y,dx.x*e.y-dx.y*e.x)/det;
        if(length(delta)>.35f)return;
        d=normalize(d-x*delta.x-y*delta.y);
        if(d.z<0.01f) return;
    }
}
inline bool manifold_sample(device atomic_uint *ctrl,uint i,float4 u, thread float3 &wo,thread float &pdf,thread float &ratio) {
    device const float4 *map=reinterpret_cast<device const float4 *>(ctrl+32);
    float4 q=map[i];
    if(!(q.w>0.95f && q.w<1.f))return true;
    const float mix_p=0.38f;
    if(u.w<mix_p) {
        float3 x,y;make_frame(q.xyz,x,y);
        float z=1.f-u.y*(1.f-q.w),phi=2.f*PI_F*u.z;
        float r=sqrt(max(0.f,1.f-z*z));
        wo=to_world(float3(r*cos(phi),r*sin(phi),z),x,y,q.xyz);
        if(wo.z<=0.f)return false;
    }
    float cone=dot(q.xyz,wo)>=q.w ? .5f/(1.f-q.w) : 0.f;
    ratio=wo.z/((1.f-mix_p)*wo.z+mix_p*cone);
    pdf=wo.z/PI_F;
    return true;
}

// Nested path families in both directions. The committed layer is the
// largest one that respects the remaining path and glossy limits.
inline uint cascade_layer(constant Params &P,uint remaining,uint glossy) {
    uint depth=remaining>=10u?1u:remaining>=8u?2u:remaining>=6u?4u:remaining>=4u?5u:6u;
    uint left=P.transport.glossy-min(P.transport.glossy,glossy);
    uint refl=left>=4u?1u:left==3u?3u:left==2u?4u:left==1u?6u:7u;
    return max(depth,refl);
}
inline uint cascade_depth(uint layer) {
    return layer==1u?10u:layer<4u?8u:layer==4u?6u:layer==5u?4u:2u;
}
inline uint cascade_gloss(constant Params &P,uint layer) {
    return layer==0u?P.transport.glossy:layer<=2u?4u:layer==3u?3u:layer<=5u?2u:layer==6u?1u:0u;
}

// A bounded eye walk for the same small, static dielectric + Lambertian
// scenes. Preserve wavefront ray generation, sample order, accumulation,
// adaptive mask, guide pass and denoiser. At diffuse hits sample each finite
// rectangle once, use the BSDF for the world and the map for L S+ D.
// A specular chain outside map support continues all the way to emitters.
kernel void caustic_eye(constant Params &P [[buffer(0)]],device atomic_uint *ctrl [[buffer(1)]],
    primitive_acceleration_structure accel [[buffer(2)]],device const TriG *tris [[buffer(3)]],
    device const TriV *triv [[buffer(4)]],device const MatG *mats [[buffer(5)]],
    device const uint *p2t [[buffer(6)]],constant LightG *lights [[buffer(7)]],
    constant uint *sobol_t [[buffer(8)]],device const float *tab [[buffer(9)]],
    device const WfRay *rays [[buffer(10)]], device const WfState *states [[buffer(11)]],
    device WfOut *outs [[buffer(12)]],uint pid [[thread_position_in_grid]]) {
    if(outs[pid].L.w==0.f)return;
    uint4 meta=states[pid].meta;
    Sampler sampler=sampler_new(meta.x%P.width,meta.x/P.width,P.seed,meta.y);
    sampler.group=meta.z;
    float3 o=rays[pid].o_skip.xyz,d=rays[pid].d_len.xyz;
    float3 tp=1.f,L=0.f,env=P.env_solid_color.xyz*P.env_strength;
    uint trans=0u,gloss=0u,diff=0u;
    uint accounted_until=0u,accounted_gloss=0u;
    bool last_diffuse=false;
    float residual=-1.f;
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    for(uint b=0u;b<=P.max_bounce+1u;b++) {
        auto h=it.intersect(ray(o,d,2.e-6f,INFINITY),accel);
        bool hit=h.type==intersection_type::triangle;
        if (b>0u && !last_diffuse && (b>accounted_until || gloss>accounted_gloss)) {
            for(uint j=0u;j<P.n_lights;j++){
                LightG l=lights[j];
                float t;
                if(rect_intersect(o,d,l.a.xyz,l.b.xyz,l.c.xyz,l.a.w,l.b.w,l.d.xyz,t) &&
                    (!hit || t<h.distance)) L+=tp*l.le.xyz;
            }
        }
        if (!hit) {
            L+=tp*((b==0u && P.camera_bg.w>0.f)? P.camera_bg.xyz : env);
            if(!diff)outs[pid].alb.xyz=half3(tp*min(env,4.f));
            break;
        }
        if(b>P.max_bounce || trans>P.transport.transmission || gloss>P.transport.glossy || diff>P.transport.diffuse)break;
        uint k=p2t[h.primitive_id];
        TriG t=tris[k];
        TriV tv=triv[k];
        float2 uv=h.triangle_barycentric_coord;
        float3 p=tv.v0.xyz+uv.x*tv.e1.xyz+uv.y*tv.e2.xyz;
        device const MatG &m=mats[t.mat];
        if(!b) {
            outs[pid].nrm.w=half(min(h.distance,65000.f));
            if((P.guide_mode&0x8000u) && m.p1.z>0.f)outs[pid].L.w=2.f;
        }
        bool back=dot(t.gn.xyz,d)>0.f;
        float3 ng=back ? -t.gn.xyz : t.gn.xyz;
        if(m.p1.z>0.f){
            last_diffuse=false;
            float3 ns=(1.f-uv.x-uv.y)*float3(t.n0.xyz)+uv.x*float3(t.n1.xyz)+uv.y*float3(t.n2.xyz);
            ns=dot(ns,ns)>1.e-10f?normalize(back ? -ns : ns):ng;
            ns=ensure_valid_specular_reflection(ng,-d,ns);
            float alpha=m.base.w*m.base.w,eta=back?1.f/m.p1.y:m.p1.y;
            Closure cl;
#if !NB_REF
            cl.directional=P.transport.directional!=0u;
            cl.caustics=3u;
#endif
            cl.ng=ng;
            cl.lobes[0].alpha=alpha;
            cl.lobes[0].intrinsic=alpha;
            cl.lobes[0].eta=eta;
            cl.lobes[0].n=ns;
            cl.lobes[0].tint=sqrt(m.base.xyz);
#if NB_RECIPROCAL
            cl.n=1u;cl.tab=tab;
            cl.lobes[0].kind=K_GLASS;cl.lobes[0].sw=1.f;
            cl.lobes[0].weight=use_directional(cl) ?
                glass_energy_multiplier(tab,alpha,max(dot(ns,-d),0.f),eta,cl.lobes[0].tint,true) : float3(1.f);
#else
            cl.lobes[0].weight=glass_energy_multiplier(tab,alpha,max(dot(ns,-d),0.f),eta,cl.lobes[0].tint,use_directional(cl));
#endif
            sampler.group++;
            float4 u=next4(sampler,sobol_t);
            if ((P.guide_mode&0x20u) && residual>=0.f)u.w=residual;
            uint label;
            float3 wo,ratio;
            if(!table_glass(cl,-d,u,wo,ratio,label,residual))break;
            if(label==L_GLOSSY)gloss++;else trans++;
            tp*=ratio;
            // Keep the geometric normal offset consistent with wf_shade.
            // Grazing rays can otherwise re-enter their source triangle.
            o=offset_ray(o+d*h.distance,dot(ng,wo)>=0.f ? ng : -ng);
            d=wo;
        }else{
            if(!diff) {
                outs[pid].alb.xyz=half3(min(tp*m.base.xyz,4.f));
                outs[pid].nrm.xyz=half3(ng);
            }
            diff++;
            tp*=m.base.xyz;
            uint remaining=min(P.max_bounce-b,P.transport.transmission-trans);
            uint layer=b==0u?0u:cascade_layer(P,remaining,gloss);
            float3 indirect;
            accounted_until=0u;
            // In the paired BSDF-only control, ctrl has no map storage.
            if((P.guide_mode&16u) && ng.z>0.99999f && !back && remaining>=2u &&
               table_lookup(P,ctrl,p,layer,indirect)){
                L+=tp*indirect;
                accounted_until=b+1u+(b==0u?P.max_bounce:cascade_depth(layer));
                accounted_gloss=gloss+cascade_gloss(P,layer);
            }
            // Large horizontal triangles self-occlude with an origin on
            // the plane even at positive tmin. Apply the same normal offset
            // as the reference shadow ray, only at the diffuse receiver.
            float3 so=offset_ray(p,ng);
            // Stratify over lights. The BSDF continuation is deliberately
            // excluded from a direct rectangle hit, even on map misses.
            float4 ul=next4(sampler,sobol_t);
            for(uint j=0u;j<P.n_lights;j++) {
                LightG l=lights[j];
                float2 a=j==0u ? ul.xy : ul.zw;
                float3 q=l.a.xyz+(a.x-0.5f)*l.a.w*l.b.xyz+(a.y-0.5f)*l.b.w*l.c.xyz;
                float3 r=q-p;
                float r2=dot(r,r);
                float3 dir=r*rsqrt(max(r2,1.e-16f));
                float ce=dot(l.d.xyz,-dir),cs=dot(ng,dir);
                if(ce<=0.f || cs<=0.f || r2<=1.e-10f)continue;
                auto occ=it.intersect(ray(so,dir,2.e-6f,sqrt(r2)*(1.f-1.e-4f)),accel);
                if(occ.type==intersection_type::none)
                    L+=tp*l.le.xyz*(ce*cs*l.a.w*l.b.w/(PI_F*r2));
            }
            float4 ub=next4(sampler,sobol_t);
            float3 x,y;
            make_frame(ng,x,y);
            d=to_world(sample_cos_hemisphere(ub.y,ub.z),x,y,ng);
            last_diffuse=true;
            residual=-1.f;
            o=so;
        }
    }
    outs[pid].L.xyz=L;
}

// A conductor and a dielectric sharing roughness and normal have the same
// VNDF. Sample that distribution once, retaining both Fresnel functions
// in the numerator and the diffuse probability in the denominator.
// studio_eye has no volumes. FC_HAS_VOLUME is its per-scene Cycles
// directional model. FC_HAS_TEXTURE certifies a zero-blur material table.
struct StudioSurface {
    float3 n,metal,spec,tint,diffuse;
    float alpha,eta,pr;
#if NB_RECIPROCAL
    device const float *tab;
    device const float4 *row;
    float loss, mean_loss, transmission, intrinsic;
#endif
};
inline float4 studio_reflect(thread const StudioSurface &m,float3 wi,float3 wo,float3 ng) {
    if(dot(ng,wo)<=0.f)return 0.f;
    float ci=dot(m.n,wi),co=dot(m.n,wo);
    if(min(ci,co)<=0.f)return 0.f;
    float3 h=safe_normalize(wi+wo);
    float chi=clamp(dot(wi,h),0.f,1.f);
    float3 metal=m.metal*mix(m.tint,float3(1.f),pow(1.f-chi,5.f));
#if NB_RECIPROCAL
    if(!FC_HAS_VOLUME && maxc(m.metal)>0.f && m.alpha>1.e-4f) {
        Lobe l;l.alpha=m.alpha;l.intrinsic=m.intrinsic;l.tint=m.tint;
        metal*=FC_HAS_TEXTURE?studio_knot(m.row+TAB_RES+2u,co).xyz:conductor_gain(m.tab,l,co);
    }
#endif
    float3 f=metal+m.spec*fresnel_dielectric(chi,m.eta).x;
    float a=ggx_alpha(m.alpha),a2=a*a;
    float li=1.f+ggx_lambda(ci,a2);
    float common=ggx_d_at(m.n,h,a2)*(.25f/ci);
    float nd=co*INV_PI_F;
    float3 base=m.diffuse;
    float pr=m.pr;
#if NB_RECIPROCAL
    if(!FC_HAS_VOLUME) {
        float3 energy=0.f;
        if(FC_HAS_TEXTURE && m.spec.x>0.f)energy=studio_knot(m.row,co).xyz;
        if(maxc(m.diffuse)>0.f && m.spec.x>0.f) {
            float exit=FC_HAS_TEXTURE?studio_layer(m.alpha,m.eta,co,energy,m.row[TAB_RES+2u].w):
                                                       layer_reflection(m.tab,m.alpha,co,m.eta);
            base*=(1.f-exit)/max(1.e-6f,m.transmission);
        }
        if(m.loss>0.f && m.spec.x>0.f) {
            float out=max(0.f,1.f-(FC_HAS_TEXTURE?energy.x:tab_e(m.tab,m.alpha,co).x));
            base+=m.spec*multi_tint(float3(fresnel_dielectric_fss(m.eta)),m.mean_loss)
                 *(m.loss*out/max(m.mean_loss,1.e-8f));
        }
        pr*=1.f-min(m.loss,.9f);
    }
#endif
    return float4(base*nd+f*(common/(li+ggx_lambda(co,a2))),mix(nd,common/li,pr));
}
// The Fresnel decision after the first stratified interface already
// has an independent conditional uniform variate. Use dimensions 0,1
// of the current Owen group for VNDF and fetch its third coordinate
// only at the first interface. The skipped coordinates are never reused.
inline float4 studio_pair(thread Sampler &s,constant uint *T,float carry) {
    uint seed=hash_u32(hash_combine(s.pixel_seed,s.group++));
    uint idx=nus(s.sample_index,seed);
    float u=to_unit(nus(reverse_bits(idx),hash_u32(hash_combine(seed,1u))));
    float v=to_unit(nus(sobol(T,idx,1u),hash_u32(hash_combine(seed,2u))));
    float w=carry;
    if(w<0.f)w=to_unit(nus(sobol(T,idx,2u),hash_u32(hash_combine(seed,3u))));
    return float4(0.f,u,v,w);
}
// Product variant of the fused camera walk. Glossy receivers need the
// conditional PDFs of both lobes: a Lambertian irradiance lookup would
// double-count the specular image and defeat Filter Glossy and clamping.
// Use BSDF sampling on smooth interfaces. At wider lobes combine one
// uniform-area rectangle proposal with the BSDF sample using MIS.
// Reorder only the execution of a pixel's complete packet. A low first
// Fresnel coordinate makes reflection more likely at the first interface.
// A stable rank also handles unaligned packets and repeated Sobol prefixes.
// Order keys use the exact camera.z mapping from next4, including its
// group-zero scrambles. No assumption about direction-number bits.
template<uint count, bool cohorts=false>
inline uint studio_order(uint base,uint rank,uint seed,constant uint *T) {
    uint scramble=hash_u32(hash_combine(seed,0u));
    uint zseed=hash_u32(hash_combine(scramble,3u));
    uint keys[count];
    #pragma unroll
    for(uint k=0u;k<count;k++){
        uint slot=k;
        if(cohorts) {
            // In a 16-sample block the half-buffer bit is bit1 xor
            // bit3 (plus a constant). Encode that bit in base's bit 1.
            slot=(k&1u)|((k&6u)<<1u)|((base^(k>>1u))&2u);
        }
        uint idx=nus((cohorts?(base&~15u):base)+slot,scramble);
        uint z=nus(sobol(T,idx,2u),zseed);
        keys[k]=(z&0xffffff00u)|slot;
    }
    // Select one order statistic by an insertion network. Each invocation
    // in the SIMD group asks for the same rank for a different pixel.
    #pragma unroll
    for(uint k=1u;k<count;k++){
        uint v=keys[k];
        #pragma unroll
        for(uint j=k;j>0u;j--){
            uint a=keys[j-1u];
            keys[j]=max(v,a);
            v=min(v,a);
        }
        keys[0]=v;
    }
    uint result=keys[0];
    #pragma unroll
    for(uint k=1u;k<count;k++)if(rank==k)result=keys[k];
    return result&15u;
}

// A continued path has the same virtual throughput, bounce budget and
// clamp as the stochastic survivor. Marginalize only *after* the clamp.
inline void studio_add(constant Params &P,thread float3 &L,float3 cc,int depth,float mass) {
    float3 value=0.f;
    add_clamped(P,value,cc,depth);
    L+=mass*value;
}

kernel void studio_eye(constant Params &P [[buffer(0)]],device atomic_uint *ctrl [[buffer(1)]],
    primitive_acceleration_structure accel [[buffer(2)]],device const TriG *tris [[buffer(3)]],
    device const TriV *triv [[buffer(4)]],device const MatG *mats [[buffer(5)]],
    device const uint *p2t [[buffer(6)]],constant LightG *lights [[buffer(7)]],
    constant uint *sobol_t [[buffer(8)]],device const float *tab [[buffer(9)]],
    device const float *ftab [[buffer(10)]],device const uint *active [[buffer(11)]],
    device WfOut *outs [[buffer(12)]],device const float4 *acc_a [[buffer(13)]],
    device const float4 *curves [[buffer(14)]],
    uint pid [[thread_position_in_grid]]) {
    // No exported ray or bounce state is needed between generation and
    // traversal. Recover the physical pixel before generating any sample.
    uint live=(P.guide_mode&0x1000u)?P.pad_g0:0u;
    uint lanes=live?live:P.width*P.height;
    uint lane=pid%lanes;
    uint pixel=live?active[lane]:lane;
    uint sample=P.sample_start+pid/lanes;
    uint2 film=film_px(P,uint2(pixel%P.width,pixel/P.width));
    Sampler s=sampler_new(film.x,film.y,P.seed,sample+(P.guide_mode>>16));
    uint pack=(P.group_count>>11u)&12u;
    // Compact HD dispatches may contain just one sample per pixel.
    // Complete each block before a convergence check. With midpoint
    // allocation the check at 24 splits only the second block.
    if((P.group_count&32768u) && (P.group_count&64u) &&
       (!(P.group_count&15u) || sample<16u || sample>=32u)) {
        uint base=sample&~15u;
        uint parity=(sample^(sample>>2u))&2u;
        uint rank=(sample&1u)|((sample>>1u)&6u);
        uint k=studio_order<8u,true>(base|parity,rank,s.pixel_seed,sobol_t);
        s.sample_index=base+k+(P.guide_mode>>16);
    } else if((pack==4u || pack==8u) && (P.group_count&64u)) {
        uint base=pid/lanes;
        uint rank=base&(pack-1u);
        base-=rank;
        if(base+pack<=P.sample_count) {
            uint k=pack==4u?studio_order<4u>(s.sample_index-rank,rank,s.pixel_seed,sobol_t):
                              studio_order<8u>(s.sample_index-rank,rank,s.pixel_seed,sobol_t);
            // Restore the original path slot *before* all mask tests.
            // Both active and skipped results reach wf_resolve in their
            // original order. No new dimensions or reordered summation.
            sample=P.sample_start+base+k;
            s.sample_index=sample+(P.guide_mode>>16);
            pid=(base+k)*lanes+lane;
        }
    }
    if(((P.guide_mode&0x100u) && sample<uint(acc_a[pixel].w)) ||
       ((P.guide_mode&0x800u) && !live && !active[pixel])) {
        outs[pid].L=0.f;
        return;
    }
    float4 uc=next4(s,sobol_t);
    float fx=float(film.x)+.5f+filter_offset(ftab,P,uc.x);
    float fy=float(film.y)+.5f+filter_offset(ftab,P,uc.y);
    float sx=(2.f*fx/film_size(P).x-1.f)*P.half_w;
    float sy=(1.f-2.f*fy/film_size(P).y)*P.half_h;
    float3 o=P.eye.xyz,d=safe_normalize(P.fwd.xyz+P.right.xyz*sx+P.up.xyz*sy);
    if(P.aperture>0.f) {
        float2 dd=sample_disk(uc.z,uc.w);
        float3 lens=P.right.xyz*(dd.x*P.aperture)+P.up.xyz*(dd.y*P.aperture);
        float3 pf=o+d*(P.focus/max(dot(d,P.fwd.xyz),1.e-6f));
        o+=lens;
        d=safe_normalize(pf-o);
    }
    WfOut result;
    result.L=float4(0.f,0.f,0.f,1.f);
    result.alb=half4(0.h);
    result.nrm=half4(0.h,0.h,0.h,65000.h);
    float3 tp=1.f,L=0.f,env=P.env_solid_color.xyz*P.env_strength;
    uint trans=0u,gloss=0u,diff=0u;
    float mis=0.f,min_pdf=FLT_MAX,carry=-1.f;
    bool aov_open=true, guided=false;
    float correction=1.f,mass=1.f;
    float3 prefix=0.f;
    float3 alb=1.f;
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    for(uint b=0u;b<=P.max_bounce+1u;b++) {
        auto h=it.intersect(ray(o,d,1.e-7f,INFINITY),accel);
        bool hit=h.type==intersection_type::triangle;
        // In the planar variant every rectangle connection following a
        // diffuse event is integrated at that event, including one
        // mirror bounce. Keep the camera's view of the mirror itself.
        bool chord=false;
        if(FC_HAS_TRANSMISSION && (P.group_count&32u) && hit) {
            float3 start=o-P.glass_guide.xyz;
            float3 end=start+d*h.distance;
            chord=max(dot(start,start),dot(end,end))<P.glass_guide.w;
        }
        if(b>0u && !chord && (FC_HAS_TRANSMISSION || diff==0u)) {
            for(uint j=0u;j<P.n_lights;j++){
                LightG l=lights[j];
                float t;
                if(rect_intersect(o,d,l.a.xyz,l.b.xyz,l.c.xyz,l.a.w,l.b.w,l.d.xyz,t) &&
                    (!hit || t<h.distance)) {
                    float lp=t*t/(max(1.e-10f,-dot(d,l.d.xyz))*l.a.w*l.b.w*float(P.n_lights));
                    float wt=mis>0.f?power_heuristic(mis,lp):1.f;
                    studio_add(P,L,tp*l.le.xyz*wt,int(b)-1,mass);
                    if(aov_open){result.alb.xyz=half3(alb*min(l.le.xyz,4.f));aov_open=false;}
                }
            }
        }
        if (!hit) {
            float3 e=b==0u && P.camera_bg.w>0.f?P.camera_bg.xyz:env;
            studio_add(P,L,tp*e,int(b)-1,mass);
            if(aov_open)result.alb.xyz=half3(alb*min(e,4.f));
            break;
        }
        uint k=p2t[h.primitive_id];
        TriG t=tris[k];
        float2 uv=h.triangle_barycentric_coord;
        device const MatG &m=mats[t.mat];
        bool glass=m.p1.z>0.f;
        if(!b)result.nrm.w=half(min(h.distance,65000.f));
        if((P.guide_mode&0x8000u) && diff==0u && glass)
            result.L.w=((P.group_count>>16u) && (!b || result.L.w==3.f))?3.f:2.f;
        if(b>P.max_bounce || trans>P.transport.transmission || gloss>P.transport.glossy || diff>P.transport.diffuse)break;
        bool back=dot(t.gn.xyz,d)>0.f;
        float3 ng=back ? -t.gn.xyz : t.gn.xyz;
        float3 wi=-d;
        float3 n=(1.f-uv.x-uv.y)*float3(t.n0.xyz)+uv.x*float3(t.n1.xyz)+uv.y*float3(t.n2.xyz);
        n=dot(n,n)>1.e-12f?normalize(back?-n:n):ng;
        float3 p=o+d*h.distance;
        // A small origin offset only helps on closely spaced interfaces.
        // Keep the full offset on large receivers to avoid self-shadowing.
        bool fine=glass && (P.guide_mode&1u);
        if((!glass && abs(ng.z)>.99999f) || fine){
            TriV tv=triv[k];
            p=tv.v0.xyz+uv.x*tv.e1.xyz+uv.y*tv.e2.xyz;
        }
        // With a single plane, a reflected segment unfolds into a
        // straight segment to the virtual emitter. Reflection preserves
        // area, so its Jacobian is cos(emitter) / total_distance^2.
        // No flux clamp, radius or screen-space outlier rejection.
        if(!FC_HAS_TRANSMISSION) {
            float3 color=clamp(m.base.xyz,0.f,1.f);
            float3 so=offset_ray(p,ng);
            if(m.p1.x==1.f) {
                float3 fr=mix(color,float3(1.f),pow(1.f-saturate(dot(ng,wi)),5.f));
                tp*=fr;
                if(aov_open)alb*=fr;
                d=reflect(d,ng);
                o=so;
                gloss++;
                continue;
            }
            if(aov_open) {
                result.alb.xyz=half3(alb*color);
                result.nrm.xyz=half3(ng);
                aov_open=false;
            }
            tp*=color;
            if(maxc(tp)<=0.f)break;
            float4 u=next4(s,sobol_t);
            uint j=min(uint(u.x*P.n_lights),P.n_lights-1u);
            LightG light=lights[j];
            float3 q=light.a.xyz+(u.y-.5f)*light.a.w*light.b.xyz+(u.z-.5f)*light.b.w*light.c.xyz;
            float3 flux=tp*light.le.xyz*(INV_PI_F*light.a.w*light.b.w*float(P.n_lights));
            float3 N=P.glass_guide.xyz;
            float a=dot(p,N)-P.glass_guide.w;
            float z=dot(q,N)-P.glass_guide.w;
            for(uint via=0u;via<2u;via++) {
                if(via && (a*z<=0.f || b>=P.max_bounce || diff>=P.transport.diffuse))continue;
                float3 v=(via?q-2.f*z*N:q)-p;
                float r2=dot(v,v);
                if(r2<=1.e-12f)continue;
                float3 ds=v*rsqrt(r2);
                float3 de=via?reflect(ds,N):ds;
                float cs=dot(ng,ds),ce=-dot(light.d.xyz,de);
                if(cs<=0.f || ce<=0.f)continue;
                float3 value=flux*(ce*cs/r2);
                if(!via) {
                    auto blocker=it.intersect(ray(so,ds,1.e-7f,sqrt(r2)*.9999f),accel);
                    if(blocker.type==intersection_type::none)L+=value;
                    continue;
                }
                // Query the finite mirror itself, not just its infinite
                // support plane. Check both legs including other blockers.
                float3 x=p+v*(a/(a+z));
                float3 u1=x-so;
                float l1=length(u1);
                if(l1<2.e-6f)continue;
                auto first=it.intersect(ray(so,u1/l1,1.e-7f,l1*1.0001f+1.e-6f),accel);
                if(first.type!=intersection_type::triangle)continue;
                uint mat=tris[p2t[first.primitive_id]].mat;
                if(mats[mat].p1.x!=1.f)continue;
                float3 xs=offset_ray(x,a>0.f?N:-N);
                float3 u2=q-xs;
                float l2=length(u2);
                if(l2<2.e-6f)continue;
                auto second=it.intersect(ray(xs,u2/l2,1.e-7f,l2*.9999f),accel);
                if(second.type!=intersection_type::none)continue;
                float3 tint=clamp(mats[mat].base.xyz,0.f,1.f);
                L+=value*mix(tint,float3(1.f),pow(1.f-saturate(abs(dot(ds,N))),5.f));
            }
            float4 ub=next4(s,sobol_t);
            float3 tx,ty;
            make_frame(ng,tx,ty);
            d=to_world(sample_cos_hemisphere(ub.y,ub.z),tx,ty,ng);
            o=so;
            diff++;
            continue;
        }
        bool filter=NB_BLUR && !FC_HAS_TEXTURE && (P.transport.directional || !sharp_caustics(P)) && P.transport.inv_blur>0.f;
        float blur_pdf=P.transport.inv_blur*min_pdf;
        float blur=filter && blur_pdf<1.f ? .5f*sqrt(1.f-blur_pdf):0.f;
        bool metal=m.p1.x==1.f;
        float a0=m.base.w*m.base.w;
        float alpha=max(blur,a0);
        float3 ns=ensure_valid_specular_reflection(ng,wi,n);
        float mu=max(dot(ns,wi),0.f);
        float eta=glass && back?1.f/m.p1.y:m.p1.y;
        float3 cb=clamp(m.base.xyz,0.f,1.f);
        // Material slices supplement, never alias, the reciprocal tables.
        device const float4 *row=curves;
        float3 energy=1.f;
        if(FC_HAS_TEXTURE) {
            row+=t.mat*(2u*TAB_RES+2u);
            uint lo,hi;
            float f;
            lerp_idx(sqrt(mu),lo,hi,f);
            energy=mix(row[lo].xyz,row[hi].xyz,f);
        }
        Closure cl;
        StudioSurface surface;
        if(glass) {
            cl.n=1u; cl.ng=ng;
#if !NB_REF
            cl.directional=FC_HAS_VOLUME;cl.caustics=3u;
#endif
#if NB_RECIPROCAL
            cl.tab=tab;
#endif
            Lobe l;l.sw=1.f;
            l.kind=K_GLASS;l.eta=eta;l.alpha=alpha;l.intrinsic=a0;l.n=ns;
            l.tint=sqrt(cb);
#if NB_RECIPROCAL
            if(!FC_HAS_VOLUME)l.weight=1.f;
            else
#endif
            if(FC_HAS_TEXTURE) {
                float e=back?energy.y:energy.x;
                l.weight=1.f+row[TAB_RES+uint(back)].xyz*((1.f-e)/e);
            } else l.weight=glass_energy_multiplier(tab,a0,mu,eta,l.tint,use_directional(cl));
            cl.lobes[0]=l;
            if(aov_open){
                float fr=mix(f0_from_ior(m.p1.y),1.f,FC_HAS_TEXTURE?energy.z:tab_s_ior(tab,a0,mu,m.p1.y));
                alb*=fr+(1.f-fr)*avg3(l.tint);
                if(a0>GUIDE_ROUGHNESS*GUIDE_ROUGHNESS){
                    result.alb.xyz=half3(alb);
                    result.nrm.xyz=half3(ns);
                    aov_open=false;
                }
            }
        }else{
            surface.n=ns;surface.alpha=alpha;surface.eta=eta;surface.tint=cb;
            surface.metal=surface.spec=surface.diffuse=0.f;
#if NB_RECIPROCAL
            surface.tab=tab;
            surface.row=row;
            surface.intrinsic=a0;
            float2 loss=(FC_HAS_VOLUME || alpha<=1.e-4f) ? float2(0.f) :
                (FC_HAS_TEXTURE?float2(max(0.f,1.f-energy.x),row[TAB_RES+2u].w):
                                              max(1.f-tab_e(tab,alpha,mu),float2(0.f)));
            surface.loss=loss.x;
            surface.mean_loss=loss.y;
            surface.transmission=1.f;
#endif
            float3 ma=0.f;
            if(m.p1.x>0.f) {
                ma=m.p1.x*mix(cb,float3(1.f),pow(1.f-mu,5.f));
#if NB_RECIPROCAL
                Lobe metal_lobe;metal_lobe.tint=cb;metal_lobe.alpha=alpha;metal_lobe.intrinsic=a0;
                if(!FC_HAS_VOLUME) {
                    float3 em=FC_HAS_TEXTURE?studio_knot(row+TAB_RES+2u,mu).xyz:
                                    (alpha>1.e-4f?conductor_gain(tab,metal_lobe,mu):float3(1.f));
                    surface.metal=m.p1.x*em;
                }else
#endif
                {
                    float3 em=FC_HAS_TEXTURE?1.f+row[TAB_RES].xyz*((1.f-energy.x)/energy.x):
                        energy_multiplier(tab,a0,mu,mix(cb,float3(1.f),1.f/21.f));
                    surface.metal=m.p1.x*em;
                }
            }
            float sw=0.f,dw=0.f;
            if(!metal){
                float remain=1.f-m.p1.x;
#if NB_RECIPROCAL
                if(!FC_HAS_VOLUME) {
                    surface.spec=remain;
                    sw=remain*(FC_HAS_TEXTURE?studio_layer(a0,eta,mu,energy,row[TAB_RES+2u].w):layer_reflection(tab,a0,mu,eta));
                    if(FC_HAS_TEXTURE)surface.transmission=row[TAB_RES].w;
                    else if(maxc(cb)>0.f) {
                        float sum_r=0.f;
                        for(uint k=0;k<16;k++)sum_r+=layer_reflection(tab,a0,sqrt((float(k)+.5f)/16.f),eta);
                        surface.transmission=1.f-sum_r/16.f;
                    }
                } else
#endif
                {
                    float f0=f0_from_ior(eta);
                    float fr=mix(f0,1.f,FC_HAS_TEXTURE?energy.z:tab_s_ior(tab,a0,mu,max(eta,1.f/eta)));
                    float3 es=FC_HAS_TEXTURE?1.f+row[TAB_RES+1u].xyz*((1.f-energy.x)/energy.x):
                        energy_multiplier(tab,a0,mu,float3(fresnel_dielectric_fss(eta)));
                    surface.spec=remain*es;
                    sw=fr*surface.spec.x*(FC_HAS_TEXTURE?energy.x:tab_e(tab,a0,mu).x);
                }
                surface.diffuse=cb*max(0.f,remain-sw);
                dw=avg3(surface.diffuse);
            }
            float sum=avg3(ma)+sw+dw;
            if(sum<=0.f)break;
            surface.pr=1.f-dw/sum;
            if(aov_open){
                bool wide=a0>GUIDE_ROUGHNESS*GUIDE_ROUGHNESS;
                float3 a=ma+sw;
                if(wide || dw*4.f>sum) {
                    result.alb.xyz=half3(alb*(wide?a+surface.diffuse:surface.diffuse));
                    result.nrm.xyz=half3(ns);
                    aov_open=false;
                }else alb*=a;
            }
        }
        if (b>1u) {
            float survive=min(sqrt(maxc(tp)),1.f);
            if(survive<=0.f)break;
            if(survive<1.f) {
                if((P.group_count&2048u) && glass && diff==0u) {
                    // The only nonzero branch has probability survive.
                    // Retain the original auxiliary guides on killed paths
                    // and consume exactly the same Sobol dimension.
                    if(aov_open) {
                        if(next1(s)>=survive)aov_open=false;
                    } else s.group++;
                    mass*=survive;
                }else if((P.group_count&1024u) && (P.guide_mode&0x20u) && glass && carry>=0.f) {
                    // Within the selected Fresnel interval the residual
                    // is uniform. The surviving part maps back onto [0,1).
                    // Advance the independent group as in the base path.
                    s.group++;
                    if(carry>=survive)break;
                    carry=min(carry/survive,0.99999994f);
                }else if(next1(s)>=survive)break;
                tp/=survive;
            }
        }
        // In this opaque-intersection kernel FC_HAS_TRANSPARENT certifies
        // a scene of *exact* (roughness zero) delta dielectric materials.
        bool delta=glass && (FC_HAS_TRANSPARENT || (alpha==0.f && (P.guide_mode&0x40u)));
        // Even a narrow conductor has a dim tail. Without a light
        // proposal the adaptive pilot can observe only zeros in the
        // reflection and permanently erase that tail.
        // Only in studio_eye, FC_HAS_RASTER means that all interfaces
        // are below the original light-sampling threshold. FC_GRID
        // additionally certifies zero loss, including back sides.
        bool nee=!glass || (!FC_HAS_RASTER && alpha>=0.035f);
        // Keep the same random dimension after skipping a light draw.
        if (nee) {
            float4 ul=next4(s,sobol_t);
            uint j=min(uint(ul.x*P.n_lights), P.n_lights-1u);
            LightG l=lights[j];
            float3 q=l.a.xyz+(ul.y-.5f)*l.a.w*l.b.xyz+(ul.z-.5f)*l.b.w*l.c.xyz;
            float3 r=q-p;
            float t2=dot(r,r);
            float3 ld=r*rsqrt(max(t2,1.e-16f));
            float ce=-dot(ld,l.d.xyz);
            if(ce>0.f && t2>1.e-12f) {
                float lp=t2/(ce*l.a.w*l.b.w*float(P.n_lights));
#if NB_RECIPROCAL
                float4 e=glass && !FC_HAS_RASTER?compensated_lobe(cl,cl.lobes[0],wi,ld,dot(ng,ld)<0.f):studio_reflect(surface,wi,ld,ng);
#else
                float4 e=glass?eval_lobe(cl.lobes[0],wi,ld,dot(ng,ld)<0.f):studio_reflect(surface,wi,ld,ng);
#endif
                if(maxc(e.xyz)>0.f) {
                    float3 so=offset_ray(p,dot(ng,ld)>0.f?ng:-ng);
                    auto shadow=it.intersect(ray(so,ld,1.e-7f,sqrt(t2)*.9999f),accel);
                    if(shadow.type==intersection_type::none)
                        studio_add(P,L,tp*l.le.xyz*e.xyz*(power_heuristic(lp,e.w)/lp),int(b),mass);
                }
            }
        }
        else s.group++;
        uint label;
        float3 f,wo;
        float pdf;
        bool strata=(P.guide_mode&0x20u) && glass;
        // The pinhole never uses the two lens coordinates. Integrate
        // camera position and primary lobe as one three-dimensional
        // Sobol projection. Leave both VNDF coordinates independent.
        bool pinhole=b==0u && (P.group_count&64u) && P.aperture==0.f;
        if(pinhole && strata)carry=uc.z;
        float4 ub;
        if(delta && strata && carry>=0.f) s.group++;
        else if(strata && !delta && (P.group_count&16u))ub=studio_pair(s,sobol_t,carry);
        else ub=next4(s,sobol_t);
        if(strata && carry>=0.f)ub.w=carry;
        if(pinhole && !glass) {
            // In direction mode the independent BSDF group still
            // chooses the lobe. The camera group supplies a 4D joint
            // sample of the pixel footprint and outgoing distribution.
            if(P.group_count&128u)ub.yz=uc.zw;
            else ub.x=uc.z;
        }
        carry=-1.f;
        if(delta){
            if(!sample_delta_glass(cl,wi,ub.w,wo,f,pdf,label))break;
            if(strata)carry=clamp(label==L_GLOSSY?ub.w/pdf:1.f-(1.f-ub.w)/pdf,0.f,0.99999994f);
            tp*=f/pdf;
        }else if(!FC_HAS_TRANSPARENT && glass){
            // Without next-event estimation or blur there is no use
            // for a refraction Jacobian. The reflection mixture still
            // evaluates its complete proposal even on these paths.
            if(FC_GRID) {
                if(!transport_glass<true,true>(cl,wi,ub,wo,f,label,carry,pdf,row,true,false))break;
            }else if(!transport_glass<true>(cl,wi,ub,wo,f,label,carry,pdf,row,FC_HAS_TEXTURE,nee || filter))break;
            tp*=f;
        }else{
            // Select one directional proposal independently of the
            // sample that chooses the lobe. Preserve the original density
            // for path termination, BSDF/light MIS and glossy filtering.
            float3 axis=0.f;
            float mix_p=0.f;
            constexpr float cap=0.012f; // 1 - cos(theta)
            if(FC_TABLE && (P.guide_mode&2u) && !guided && ng.z>.99999f) {
                device const uint *m0=reinterpret_cast<device const uint *>(ctrl);
                float inv_area;
                float2 q=table_uv(P,m0,p,inv_area);
                if(all(q>=0.f) && all(q<float2(m0[27],m0[28]))) {
                    uint pos=32u+4u*(uint(q.x)+uint(q.y)*m0[27])+min(3u,uint(4.f*ub.w));
                    uint seed=m0[pos];
                    if(seed){
                        float2 xy=float2(seed&2047u,(seed>>11u)&2047u)*(2.f/2047.f)-1.f;
                        axis=normalize(float3(xy,max(0.f,1.f-fabs(xy.x)-fabs(xy.y))));
                        mix_p=0.12f;
                    }
                }
            }
            bool cone=ub.x<mix_p;
            float3 tx,ty;
            if(cone){
                make_frame(axis,tx,ty);
                float c=1.f-cap*ub.y;
                float r=sqrt(max(0.f,1.f-c*c)),phi=TAU_F*ub.z;
                wo=to_world(float3(r*cos(phi),r*sin(phi),c),tx,ty,axis);
            }else{
                make_frame(ns,tx,ty);
                if(ub.x<mix(mix_p,1.f,surface.pr)){
#if NB_RECIPROCAL
                    float prob=min(surface.loss,.9f);
                    if(ub.y<prob)wo=to_world(sample_cos_hemisphere(ub.y/prob,ub.z),tx,ty,ns);
                    else
#else
                    float prob=0.f;
#endif
                    {
                        float3 hl=sample_vndf(to_local(wi,tx,ty,ns),ggx_alpha(alpha),(ub.y-prob)/(1.f-prob),ub.z);
                        float3 h=to_world(hl,tx,ty,ns);
                        float chi=dot(wi,h);
                        if(chi<=0.f)break;
                        wo=h*(2.f*chi)-wi;
                    }
                    label=L_GLOSSY;
                }else{
                    wo=to_world(sample_cos_hemisphere(ub.y,ub.z),tx,ty,ns);
                    label=L_DIFFUSE;
                }
            }
            float4 fe=studio_reflect(surface,wi,wo,ng);
            if(fe.w<=0.f || is_zero(fe.xyz))break;
            pdf=fe.w;
            if(mix_p>0.f) {
                if(cone) {
                    // Sample the conditional lobe as in the original
                    // BSDF mixture, so per-lobe bounce limits still apply.
                    float diffuse_pdf=(1.f-surface.pr)*max(dot(ns,wo),0.f)*INV_PI_F;
                    label=ub.x*pdf<mix_p*diffuse_pdf?L_DIFFUSE:L_GLOSSY;
                }
                float q=dot(wo,axis)>=1.f-cap?1.f/(TAU_F*cap):0.f;
                correction=pdf/mix(pdf,q,mix_p);
                prefix=L;
                guided=true;
            }
            tp*=fe.xyz/pdf;
            // A pinhole leaves camera.w free. On an unguided opaque
            // primary event, the directional sample also leaves ub.w
            // unused. Use exactly one as the first Fresnel coordinate
            // if the very next surface is glass. Never reuse a value
            // consumed by lobe selection, the lens or cone guiding.
            if(pinhole && !FC_TABLE) {
                if(P.group_count&256u)carry=ub.w;
                else if(P.group_count&512u)carry=uc.w;
            }
        }
        if(!delta)min_pdf=min(min_pdf,pdf);
        mis=nee?pdf:0.f;
        if(label==L_GLOSSY)gloss++;else if(label==L_DIFFUSE)diff++;else trans++;
        float3 side=dot(ng,wo)>=0.f?ng:-ng;
        o=fine?p+side*max(1.e-7f,8.f*FLT_EPSILON*maxc(abs(p))):offset_ray(p,side);
        d=wo;
    }
    // Apply the density ratio to the suffix after clamping each
    // contribution, leaving direct illumination at the receiver intact.
    result.L.xyz=(FC_TABLE && guided)?prefix+correction*(L-prefix):L;
    outs[pid]=result;
}

// Pure Lambertian camera hits use a uniform square mapped to a cosine
// hemisphere. Histogram in that square so that its Jacobian cancels.
// Pilot paths deposit only their first transmitted area-light contribution.
// 16*16 pixels * 32 pilot paths * 512 max weight fits in 22 bits.
inline device atomic_uint *caustic_tile(device atomic_uint *ctrl, uint2 fp, uint width) {
    return ctrl + 24u + ((fp.y >> 4) * ((width + 15u) >> 4) + (fp.x >> 4)) * 1057u;
}
inline uint caustic_bin(float2 u) {
    uint2 b = min(uint2(u * 32.f), uint2(31u));
    return b.y * 32u + b.x;
}
inline void caustic_record(device atomic_uint *tile, uint bin, float3 value) {
    if (!all(isfinite(value))) return;
    uint mass = uint(clamp(maxc(value) * 16.f, 0.f, 512.f));
    if (!mass) return;
    atomic_fetch_add_explicit(tile, mass, memory_order_relaxed);
    atomic_fetch_add_explicit(tile + 1 + (bin >> 5), mass, memory_order_relaxed);
    atomic_fetch_add_explicit(tile + 33 + bin, mass, memory_order_relaxed);
}
inline uint caustic_select(device atomic_uint *line, uint total, thread float &u) {
    float x = u * float(total);
    uint prefix = 0u;
    for (uint i = 0; i < 32u; ++i) {
        uint w = atomic_load_explicit(line + i, memory_order_relaxed);
        if (x < float(prefix + w)) {
            u = clamp((x - float(prefix)) / float(w), 0.f, 0.99999994f);
            return i;
        }
        prefix += w;
    }
    return 31u;
}
inline float caustic_sample(device atomic_uint *tile, thread float4 &u) {
    uint total = atomic_load_explicit(tile, memory_order_relaxed);
    if (total == 0u) return 1.f;
    // Defensive mixture. Every direction remains reachable, even after
    // very sparse training. Weight *both* techniques by the same density.
    float mix_p = 0.55f * min(1.f, float(total) * (1.f / 2048.f));
    uint bin = caustic_bin(u.yz);
    if (u.w < mix_p) {
        float rx = u.y, ry = u.z;
        uint row = caustic_select(tile + 1, total, ry);
        uint count = atomic_load_explicit(tile + 1 + row, memory_order_relaxed);
        uint col = caustic_select(tile + 33 + row * 32u, count, rx);
        bin = row * 32u + col;
        u.yz = min((float2(col, row) + float2(rx, ry)) / 32.f, float2(0.99999994f));
    }
    uint w = atomic_load_explicit(tile + 33 + bin, memory_order_relaxed);
    return 1.f / ((1.f - mix_p) + mix_p * (1024.f * float(w) / float(total)));
}

inline bool varying_normal(TriG tri){
    float3 d=abs(float3(tri.n1.xyz)-float3(tri.n0.xyz))+abs(float3(tri.n2.xyz)-float3(tri.n0.xyz));
    return maxc(d)>.001f;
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
                     device float4 *flight_history [[buffer(13)]],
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
                     primitive_acceleration_structure accel [[buffer(25),function_constant(FC_SHADE_RAYS)]],
                     device const uint *prim_to_tri [[buffer(26),function_constant(FC_SHADE_RAYS)]],
#if NB_GLASS_WALK
                     device const uint *walk_partners [[buffer(27),function_constant(FC_INLINE_RAYS)]],
#endif
                     texture3d<float> density [[texture(0)]],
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
        float4 wh;
#if NB_GLASS_WALK
        if (FC_INLINE_RAYS) {
            wh = float4(0.f); // filled at each step, including the first
        } else
#elif NB_INLINE_OPAQUE & 1
        if (FC_INLINE_RAYS) {
            // Only the one-query opaque path. Source query, exact
            // contacts and transparent traversal keep wf_intersect.
            wh = float4(INFINITY, 0.0f, 0.0f, as_type<float>(0xffffffffu));
            if (P.n_opaque > 0u) {
                intersector<triangle_data> it;
                it.assume_geometry_type(geometry_type::triangle);
                it.force_opacity(forced_opacity::opaque);
                auto hit = it.intersect(ray(wr.o_skip.xyz, wr.d_len.xyz, 0.0f, INFINITY), accel);
                if (hit.type == intersection_type::triangle) {
                    wh = float4(hit.distance, hit.triangle_barycentric_coord, as_type<float>(prim_to_tri[hit.primitive_id]));
                }
            }
        } else
#endif
        {
            wh = hits[pid];
        }
        WfState ws = states[pid];

        uint pixel_idx = ws.meta.x;
        uint sample_index = ws.meta.y;
        uint z = ws.meta.z;
        uint wbits = ws.meta.w;

        uint2 fp = film_px(P, uint2(pixel_idx % P.width, pixel_idx / P.width));
        Sampler s = sampler_new(fp.x, fp.y, P.seed, sample_index);
        s.group = z & 0x3ffu;
        uint guard = (z >> 10) & 0xffu;
        if(FC_HAS_TRANSPARENT && collect_flights(P) && guard==0u)
            flight_history[FLIGHT_ROWS*P.width*P.height+pid]=0.f;
        uint bounce = (z >> 18) & 0xffu;
        uint n_vol = (z >> 26) & 0x3fu;

        uint n_diff = wbits & 0x3fu;
        uint n_gloss = (wbits >> 6) & 0x3fu;
        uint n_trans = (wbits >> 12) & 0x3fu;
        uint n_transp = (wbits >> 18) & 0x3fu;
        // Bits 27..30 hold visibility, including the camera bit.
        bool diffuse_ray = (wbits & WF_DIFFUSE_BIT) != 0;
        bool camera_ray = ((wbits >> 24) & 1u) != 0u;
        bool terminate_next = ((wbits >> 25) & 1u) != 0u;
        bool aov_open = ((wbits >> 26) & 1u) != 0u;
        // Ray type of this segment (RV_* bits 27-30; ray visibility).
        uint rtype = (wbits >> 27) & 15u;

        float3 o = wr.o_skip.xyz;
        float3 d = wr.d_len.xyz;
        // No alpha passthrough in this mode: the otherwise zero distance
        // transports the proposal ratio independently of roulette and MIS.
        bool learned = (P.guide_mode & 0x80u) != 0u;
        bool chain = (P.guide_mode & 0x20u) != 0u;
        bool manifold = FC_TABLE && (P.guide_mode & 8u) != 0u;
        float mis_distance = learned || manifold || chain ? 0.f : wr.d_len.w;
        float weight = (learned || manifold) && !camera_ray ? wr.d_len.w : 1.f;
        float next_weight = weight;
        float carry = -1.f;
        float3 tp = ws.tp_mis.xyz;
        float mis_pdf = ws.tp_mis.w;
        float3 aov_tp = ws.aov_minpdf.xyz;
        float min_ray_pdf = ws.aov_minpdf.w;

        // The opaque rig uses the otherwise unbound flight-history slot for
        // the projection film followed by one coverage flag per triangle.
        // Exclude both halves of an MIS pair for projected connections.
        bool projecting = FC_RIG_FOG && P.group_count != 0u;
        uint lamp = P.group_count - 1u;
        uint previous = as_type<uint>(wr.o_skip.w);
        uint source = previous & SURFACE_TRI_MASK;
        bool projected_parent = projecting && bounce == 1u && departing(previous) &&
                                source < P.n_opaque && flight_history[P.width*P.height + source].x > 0.f;
        bool reflect_all = projected_parent && varying_normal(tris[source]);
        float3 L_add = float3(0.0f);
        uint next_skip = 0xffffffffu;

        Ctx c;
        c.density = density;
        c.simd_width = simd_width;
        c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv; c.lights = lights;
        c.sel_cdf = sel_cdf; c.sel_pdf = sel_pdf; c.meshl = meshl; c.mesh_alias = mesh_alias; c.tri_to_mesh = tri_to_mesh;
        c.env_px = env_px; c.env_alias = env_alias; c.tab = tab; c.sobol = sobol_t;

#if NB_GLASS_WALK
        // Same Sobol stream, throughput, mask and accumulation order. A live
        // lane can stay local for several bounces before the next compaction.
        // The host permits this only with one AS, no volume, no source query.
        uint segment=0u;
        do {
            if (FC_INLINE_RAYS) {
                c.prim_to_tri=prim_to_tri;
                c.partners=walk_partners;
                wr.o_skip.xyz=o;
                wr.d_len.xyz=d;
                bool exact=false;
                uint left=QUERY_LIMIT;
                HitG h=wf_candidate(accel,accel,P,prim_to_tri,wr,tris,mats,triv,walk_partners,exact,left);
                if (left && exact) {
                    // Same rare boundary lookup as wf_intersect_exact. The
                    // coincident opaque substrate must not win a tie.
                    Accels a; a.opaque=accel; a.transp=accel;
                    uint skip=as_type<uint>(wr.o_skip.w);
                    if (skip!=0xffffffffu) {
                        h=beauty_hit(a,c,o,d,skip,left);
                    } else if (h.hit) {
                        TriV tv=triv[h.tri];
                        HitG other=paired_boundary(a,c,tv.v0.xyz+h.u*tv.e1.xyz+h.v*tv.e2.xyz,h.tri,left);
                        if (other.hit && dot(d,tris[other.tri].gn.xyz)>0.f) {
                            other.t=h.t;
                            h=other;
                        }
                    }
                }
                if (!left) {
                    record_limit(wf_limits(P,ctrl),0u);
                    alive=false;
                    break;
                }
                wh=h.hit ? float4(h.t,h.u,h.v,as_type<float>(h.tri))
                         : float4(INFINITY,0.f,0.f,as_type<float>(0xffffffffu));
                alive=false;
                next_skip=0xffffffffu;
                L_add=float3(0.f);
            }
#endif
        do {
            if (wh.x < 0.f) break; // traversal cutoff, preserve prior radiance
            if (guard >= BOUNCE_LIMIT) { record_limit(wf_limits(P, ctrl), 2u); break; }
            guard += 1u;

            uint htri = as_type<uint>(wh.w);
            bool hhit = (htri != 0xffffffffu);
            float t_geo = hhit ? wh.x : INFINITY;

            float3 sigma_t = FC_HAS_VOLUME ? (P.fog_color_density.xyz * P.fog_color_density.w) : float3(0.0f);
            bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.f || P.liquid_extent.w > 0.f);
            float interval_mass=-1.f;

            // albedo.w records the bounce AFTER scattering at the receiver.
            // Keep the direct light at that bounce and any indirect paths
            // beyond the prepass depth. Never suppress a second diffuse hit.
            bool layered=FC_TABLE && (P.guide_mode & 1u);
            bool cascade=layered && (P.guide_mode&4u);
            bool deep=FC_TABLE && !layered && (P.guide_mode&4u);
            uint marker=uint(outs[pid].alb.w);
            uint start=marker&31u;
            uint layer=(marker>>5u)&7u;
            bool mapped=FC_TABLE && (P.guide_mode&0x10u) && !camera_ray && (cascade||n_diff==1u) && start>0u;
            uint cap=deep ? min(6u,P.max_bounce) : P.max_bounce;
            if(layered && layer>0u) {
                cap=cascade ? cascade_depth(layer) : (10u-layer*2u);
                uint max_refl=cascade ? cascade_gloss(P,layer) : 3u;
                mapped=mapped && n_gloss<=(marker>>8u)+max_refl;
            }
            if (!camera_ray && !projected_parent && mis_pdf >= 0.f && !(mapped && bounce>start && bounce-start<=cap)) {
                for (uint li = 0u; li < emitter_end(P); li++) {
                    LightG l = lights[li];
                    if ((l.group >> 24u) & rtype) continue;
                    float t;
                    AnalyticHit hit;
                    if (FC_RECT_ENTRIES == 0u && l.kind != 0u) {
                        if (!round_light_hit(l, o, d, o - d * mis_distance, t_geo, hit)) continue;
                    } else if (rect_intersect(o, d, l.a.xyz, l.b.xyz, l.c.xyz, l.a.w, l.b.w, l.d.xyz, t) && t < t_geo) {
                        float3 dummy;
                        float3 mis_o = o - d * mis_distance;
                        dummy = o + d * t;
                        float pdf_sa = rect_sample(mis_o, l.a.xyz, l.b.xyz, l.a.w, l.c.xyz, l.b.w, false, 0.0f, 0.0f, dummy);
                        hit = AnalyticHit{t, rect_radiance(l, t), pdf_sa};
                    } else continue;
                    float lp = hit.pdf * light_sel_pdf(c, (o - d * mis_distance), li);
                    float w = mis_pdf > 0.0f ? power_heuristic(mis_pdf, lp) : 1.0f;
                    float3 clt = tp * hit.le * w;
                    if (!sharp_caustics(P) && FC_HAS_VOLUME && local_fog(P) && bounce > 1u &&
                        roulette_depth(bounce, n_transp, mis_distance)) {
                        bool flight=FC_FOG_MODE==0u && !terminate_next && n_vol<P.volume_bounces && bounce<P.max_bounce;
                        clt = forward_emitter(c,o,d,hit.dist,tp,clt,sigma_t,flight);
                    } else if (has_vol) {
                        clt *= fog_tr(c,sigma_t,o,d,hit.dist);
                    }
                    add_clamped(P, L_add, clt, int(bounce) - 1);
                    if (learned && P.sample_start < 32u && n_trans > 0u && n_diff == 1u &&
                        outs[pid].alb.w > 0.h) {
                        uint bin = uint(outs[pid].alb.w) - 1u;
                        caustic_record(caustic_tile(ctrl, fp, P.width), bin, clt);
                        outs[pid].alb.w = 0.h;
                    }
                    if (aov_open) {
                        outs[pid].alb = wf_path_guide(P, aov_tp, hit.le);
                        aov_open = false;
                    }
                }
            }

            if (has_vol) {
                if (!terminate_next) {
                    float u0 = next1(s);
                    float u1 = next1(s);
                    float4 u_light = next4(s, sobol_t);
                    float3 pv, vol_w; LightSample ls; float phase_g;
                    if (FC_RIG_FOG) {
                        Accels rig;
                        rig.opaque = accel;
                        rig.transp = accel;
                        c.prim_to_tri = prim_to_tri;
                        L_add += fog_integral(rig,c,o,d,t_geo,tp,u0,u_light,s,bounce);
                    } else if (volume_nee(c,o,d,t_geo,u0,u1,u_light,s,pv,vol_w,ls,phase_g)) {
                        if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                            float3 tr_med = fog_tr(c,sigma_t,pv,ls.dir,ls.dist);
                            if (maxc(tr_med) > 1e-6f) {
                                float ph = hg_phase(dot(d,ls.dir),phase_g);
                                sh_vol.so_tmax = float4(pv, ls.dist * (1.0f - 1e-4f));
                                sh_vol.d_pid = float4(ls.dir, as_type<float>(pid));
                                sh_vol.c_bclamp = float4(tp * vol_w * tr_med * ls.le * (ph / ls.pdf), as_type<float>((bounce & 0xffu) | (n_transp << 8) | ((bounce==0u && collect_flights(P)) ? 0x80000000u : 0u)));
                                sh_vol_p = float4(pv, as_type<float>(0xffffffffu));
                                emit_vol_shadow = true;
                            }
                        }
                    }
                }
                float3 tr_geo;
                if (FC_FOG_MODE==0u && !terminate_next && n_vol < P.volume_bounces && bounce < P.max_bounce) {
                    float t; float3 wo;
                    bool guided=FC_HAS_TRANSPARENT && bounce==0u && (P.flight_guide != 0u);
                    float3 prior=PHYSICAL_FLIGHT; float tau=0.f;
                    if(guided) {
                        // Fog before the glass contributes to the camera-ray
                        // mixture even if refraction or the silhouette takes
                        // the path outside the liquid's bounding box.
                        if(!NB_UNCLAMPED) {
                            uint pilot=FC_MESH_VOLUME ? NB_MESH_FLIGHT_PILOT : NB_FLIGHT_PILOT;
                            if(P.guide_mode & 0x4000u) pilot=min(pilot,P.adaptive_min_spp);
                            prior=P.sample_start<pilot ? float3(EMPTY_HISTORY)
                                : flight_history[2u*P.width*P.height+pixel_idx].xyz;
                        } else {
                            float2 slab=medium_clip(P.shell_center.xyz,P.shell_extent.xyz,o,d,t_geo);
                            if(slab.y>slab.x)
                                slab=medium_clip(P.liquid_center.xyz,P.liquid_extent.xyz,P.eye.xyz,d,INFINITY);
                            if(slab.y>slab.x) prior=flight_prior(P,flight_history,pixel_idx);
                        }
                    }
                    if(P.liquid_extent.w>0.f && roulette_depth(bounce,n_transp,mis_distance))interval_mass=1.f;
                    bool scattered=volume_flight(c,o,d,t_geo,sigma_t,next4(s,sobol_t),tr_geo,t,wo,tp,prior,tau,interval_mass);
                    // L.w > 0.5 denotes a valid sample. 0.75 marks primary scatter.
                    if(guided && collect_flights(P)) outs[pid].L.w=scattered ? 0.75f : outs[pid].L.w+tau;
                    if (scattered) {
                        tp *= tr_geo;
                        if(interval_mass>=0.f && !survive_surface(tp,s,interval_mass))break;
                        min_ray_pdf = min(min_ray_pdf,hg_phase(dot(d,wo),fog_g(c,o+d*t)));
                        o = o+d*t; d = wo;
                        n_vol++; bounce++;
                        // Direct light was integrated independently along the segment.
                        // Suppress only the next hit on a light covered by that estimator.
                        mis_pdf = -1.f; mis_distance = 0.f;
                        diffuse_ray = false;
            camera_ray = false; aov_open = false;
                        alive = true; break;
                    }
                } else if (FC_FOG_MODE!=0u && !hhit &&
                           (camera_ray && P.camera_bg.w>0.f ? is_zero(P.camera_bg.xyz) : P.env_strength==0.f)) {
                    // Direct volume lighting and finite emitters are already
                    // evaluated. There is no remaining radiance to attenuate.
                    tr_geo = 1.f;
                } else {
                    tr_geo = fog_tr(c,sigma_t,o,d,t_geo);
                }
                if (maxc(tr_geo) <= 1e-8f) break;
                tp *= tr_geo;
            }

            if (!hhit) {
                float3 le = camera_ray && P.camera_bg.w > 0.0f ? P.camera_bg.xyz : env_eval(c, d);
                float w = 1.0f;
                if (mis_pdf < 0.f && P.env_entry >= 0) w = 0.f;
                if (!camera_ray && mis_pdf > 0.0f && P.env_entry >= 0) {
                    w = power_heuristic(mis_pdf, env_pdf(c, d) * light_sel_pdf(c, o - d * mis_distance, uint(P.env_entry)));
                }
                add_clamped(P, L_add, tp * le * w, int(bounce) - 1);
                if (aov_open) {
                    outs[pid].alb = wf_path_guide(P, aov_tp, le);
                }
                break;
            }

            TriG tri = tris[htri];
            device const MatG &m = mats[tri.mat];
            float3 p = surface_point(c, o, d, wh.x, htri, wh.y, wh.z);
            bool paired = FC_HAS_TRANSMISSION && tri.gn.w > 1.5f && is_paired_hit(c,as_type<uint>(wr.o_skip.w),htri,wh.x,p);
#ifdef NB_PACKED_LOBES
            // Tag the last complete pilot group only. A compacted ray
            // still carries its physical film index. Edges may see both
            // materials, so concurrent samples OR into a per-pixel word.
            uint pilot_end = P.replay_stride_minus_one >> 8;
            if (camera_ray && pilot_end && P.sample_start + P.sample_count == pilot_end &&
                (P.packed_refine >> 2) == 20u + P.width * P.height && m.base.w <= 0.10f) {
                bool glass = m.p1.z > 0.5f;
                bool glossy = m.p1.x > 0.5f || fabs(m.p1.y - 1.f) > 1.e-4f;
                if (glass || glossy)
                    atomic_fetch_or_explicit(ctrl + 20u + pixel_idx, glass ? 2u : 1u, memory_order_relaxed);
            }
#endif
            // Two transmissions followed by another transmissive interface
            // establish a layered footprint before the next BSDF draw or
            // roulette. Include specular views of the stack. Require no
            // emitter hit, brightness threshold or agreement between paths.
            if (FC_HAS_TRANSMISSION && !FC_HAS_VOLUME && !NB_REF && n_diff == 0u &&
                n_trans >= 2u && m.p1.z > WEIGHT_CUTOFF && layered_coverage_pass(P))
                outs[pid].L.w = 2.f;
            // A glossy floor can be nearly black for the whole pilot even
            // when its reflected glass has high variance. Mark the actual
            // reflected interface, not every pixel on the floor.
            if ((P.guide_mode & 0x400u) && !camera_ray && n_diff == 0u && m.p1.z > WEIGHT_CUTOFF)
                outs[pid].L.w = 2.0f;
            float3 wi = -d;
            float3 gn = tri.gn.xyz;
            bool backfacing = dot(gn, wi) < 0.0f;
            float3 ng = backfacing ? -gn : gn;
            float wgt = 1.0f - wh.y - wh.z;
            float3 nraw = wgt * float3(tri.n0.xyz) + wh.y * float3(tri.n1.xyz) + wh.z * float3(tri.n2.xyz);
            float nl = length(nraw);
            float3 n = nl > 1e-7f ? nraw / nl : gn;

            bool rr = roulette_depth(bounce, n_transp, mis_distance);
            if (FC_HAS_TRANSPARENT) {
                float transparency = (mat_hidden(m) & rtype) != 0u ? 1.0f : m.p2.y;
                if (transparency > 0.0f) {
                    float ua = next1(s);
                    if (ua < transparency) {
                        if (FC_HAS_VOLUME && rr && !survive_surface(tp, s, interval_mass)) break;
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

            if (camera_ray) {
                outs[pid].nrm.w = half(min(primary_clip_distance(P, d) + mis_distance + wh.x, 65000.0f));
                // Both modes keep L.w positive for valid samples. They
                // are mutually exclusive. Count primary glass for focus,
                // or matte primary receivers in the diffuse experiment.
                if ((P.guide_mode & 0x8000u) && m.p1.z > WEIGHT_CUTOFF)
                    outs[pid].L.w = 2.0f;
                if ((P.guide_mode & 0x2000u) && m.base.w >= 0.3f && m.p1.z <= WEIGHT_CUTOFF &&
                    m.p1.x <= WEIGHT_CUTOFF && m.p1.w <= WEIGHT_CUTOFF && maxc(m.emis.xyz) == 0.0f)
                    outs[pid].L.w = 2.0f;
            }
            float3 base = m.base.xyz;
            float rough = m.base.w;
#ifdef NB_PACKED_LOBES
            float3 reference_n = float3(0);
#endif
            if (!SIMPLE_SURFACES && m.proc != 0u) {
                float3 co = xform_point(c, tri.obj, p);
                if ((m.flags & 1u) != 0u && min_ray_pdf >= 1.0f) {
#ifdef NB_PACKED_LOBES
                    if (WF_PLAIN_OPAQUE && WF_BUMP_VISIBILITY)
                        reference_n = backfacing ? -n : n;
#endif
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
            float blur = NB_BLUR && P.transport.inv_blur > 0.f && (P.transport.directional || !sharp_caustics(P)) && blur_pdf < 1.0f ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

            Aov aov; aov.weighted=false;
            aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
            Closure cl = build_closure(P.transport.directional != 0, diffuse_ray ? P.transport.caustics : 3u, m, tab, base, rough, m.p2.x, m.p1.y, n, ng, wi, backfacing, blur, aov_open, aov, m.p1.x, m.emis.xyz, false, n, n);
#ifdef NB_PACKED_LOBES
            // Diffuse is last if present. Keep the packed slots statically
            // addressed and leave glossy tint, sample weights and AOVs alone.
            if (WF_PLAIN_OPAQUE && WF_BUMP_VISIBILITY && !is_zero(reference_n)) {
                if (cl.n == 1u) set_bump_reference(cl.lobes[0], reference_n);
                if (WF_LOBE_LIMIT >= 2u && cl.n == 2u) set_bump_reference(cl.lobes[1], reference_n);
                if (WF_LOBE_LIMIT >= 3u && cl.n == 3u) set_bump_reference(cl.lobes[2], reference_n);
            }
#endif

            if(FC_HAS_RASTER && camera_ray && !is_zero(P.raster_lighting.xyz))
                add_clamped(P, L_add,tp*P.raster_lighting.xyz*base*(1.f-m.p1.x)*(1.f-m.p1.z),int(bounce)-1);
            if (!is_zero(cl.emission) && (!FC_HAS_RASTER || (uint(P.raster_lighting.w)&1u)==0u || camera_ray)) {
#ifdef NB_STILL_EXTRAS
                // Two agreeing halves can still miss subpixel emitter edges.
                // Keep an observed primary hit and its regular dilation ring
                // active. Do not classify reflected or indirect contributions.
                if (FC_WF_EMITTERS && camera_ray &&
                    !FC_HAS_VOLUME && !FC_HAS_TRANSMISSION && !FC_HAS_TRANSPARENT &&
                    !NB_REF && layered_coverage_pass(P))
                    outs[pid].L.w = 2.f;
#endif
                float w = 1.0f;
                if (!camera_ray && mis_pdf != 0.0f && P.mesh_entry >= 0) {
                    uint mli = tri_to_mesh[htri];
                    if (mli != 0xffffffffu) {
                        MeshL ml = meshl[mli];
                        float pm = ml.pm;
                        float cos_l = max(fabs(dot(gn, d)), 1e-6f);
                        float dist = wh.x + mis_distance;
                        float lp = light_sel_pdf(c, o - d * mis_distance, uint(P.mesh_entry)) * pm / ml.area * dist * dist / cos_l;
                        w = mis_pdf < 0.f ? 0.f : power_heuristic(mis_pdf, lp);
                    }
                }
                add_clamped(P, L_add, tp * cl.emission * w, int(bounce) - 1);
            }

            if (aov_open) {
                if (projecting && camera_ray) {
                    // The residual includes scatter up to the first surface.
                    // Following a glossy lobe here would blur its silhouette.
                    outs[pid].alb = wf_path_guide(P, aov_tp, aov.diff_alb + aov.spec_alb + cl.emission);
                    outs[pid].nrm.xyz = half3(n);
                    aov_open = false;
                } else if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w || maxc(cl.emission) > 0.0f) {
                    outs[pid].alb = wf_path_guide(P, aov_tp, aov.diff_alb + cl.emission);
                    outs[pid].nrm.xyz = half3(safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n));
                    aov_open = false;
                } else {
                    aov_tp *= aov.spec_alb;
                }
            }

            if (terminate_next) break;

            if (rr && !survive_surface(tp, s, interval_mass)) break;

            if (cl.n == 0) break;

            bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
            bool delta = delta_glass(P, cl);
            bool single = FC_TABLE && (P.guide_mode&2u) && !delta && cl.n==1u && cl.lobes[0].kind==K_GLASS;
            float4 u_light = next4(s, sobol_t);
            float4 u_bsdf = next4(s, sobol_t);

            const bool overlay = FC_SOURCE_QUERY && P.precise_hit && tri.gn.w < 0.f &&
                                 htri < SURFACE_TRI_MASK;
            LightSample ls;
            bool separate = projecting && camera_ray && flight_history[P.width*P.height + htri].x > 0.f;
            if (!single && !delta && !separate &&
                sample_light(c, p, u_light, ls, n, s,camera_ray,GuideLobe{wi,rough,m.p1.x}) &&
                !reflect_all && !(projected_parent && ls.emitter == lamp) && !(mapped && bounce-start<cap && m.p1.z>0.f && isfinite(ls.dist))) {
                if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                    float4 fe = eval_closure(cl, wi, ls.dir, 0xffffffffu, nullptr, ls.hidden);
                    if (!is_zero(fe.xyz)) {
                        float3 tr_med = has_vol ? fog_tr(c,sigma_t,p,ls.dir,ls.dist) : float3(1.0f);
                        if (maxc(tr_med) > 1e-6f) {
                            float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            float3 contrib = tp * tr_med * fe.xyz * ls.le * (w / ls.pdf);
                            if (maxc(contrib) > 1e-6f) {
                                float3 so = overlay ? overlay_origin(c.triv[htri], p, ls.dir, ng) :
                                    offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                                float tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : INFINITY;
                                sh.so_tmax = float4(so, tmax);
                                sh.d_pid = float4(ls.dir, as_type<float>(pid));
                                sh.c_bclamp = float4(contrib, as_type<float>((bounce & 0xffu) | (n_transp << 8)));
                                sh_p = float4(p, as_type<float>(htri));
                                emit_shadow = true;
                            }
                        }
                    }
                }
            }

            if (direct_only)break;
            float3 wo, f; float pdf; uint label;
            if (FC_TABLE && (P.guide_mode & 0x10u) && cl.n==1u && cl.lobes[0].kind==K_DIFFUSE) {
                // Only the most recent receiver owns the light prefix. A
                // second diffuse hit terminates the previous replacement.
                outs[pid].alb.w=0.h;
                uint remaining=min(P.max_bounce-min(bounce,P.max_bounce),P.transport.transmission-min(n_trans,P.transport.transmission));
                bool behind=layered && !camera_ray && remaining>=4u && n_diff==0u && n_gloss<=1u;
                bool eligible=camera_ray || behind || (deep && n_diff==0u && n_gloss==0u && remaining>=cap);
                uint slice=behind ? (remaining>=8u ? 1u : remaining>=6u ? 2u : 3u) : 0u;
                if(cascade && !camera_ray) {
                    eligible=remaining>=2u && n_gloss<=4u;
                    slice=cascade_layer(P,remaining,n_gloss);
                }
                float3 indirect;
                if(eligible && gn.z>0.99999f && !backfacing && table_lookup(P,ctrl,p,slice,indirect)) {
                    L_add+=tp*cl.lobes[0].weight*indirect;
                    outs[pid].alb.w=half((bounce+1u)|(slice<<5u)|(n_gloss<<8u));
                }
            }
            if (learned && camera_ray && cl.n == 1u && cl.lobes[0].kind == K_DIFFUSE) {
                if (P.sample_start < 32u) {
                    // albedo.w is unused, and exactly represents 1..1024.
                    outs[pid].alb.w = half(1u + caustic_bin(u_bsdf.yz));
                } else {
                    // Independent scramble for directions sampled against
                    // the learned proposal. Keep the original cosine MIS PDF.
                    Sampler independent = sampler_new(fp.x, fp.y, P.seed ^ 0x49861b35u, sample_index - 32u);
                    u_bsdf = next4(independent, sobol_t);
                    next_weight = caustic_sample(caustic_tile(ctrl, fp, P.width), u_bsdf);
                }
            }
            if (single) {
                if(chain && !camera_ray && wr.d_len.w>=0.f) u_bsdf.w=wr.d_len.w;
                if(!table_glass(cl,wi,u_bsdf,wo,f,label,carry))break;
                pdf=1.f;
            } else if (delta) {
                // Successive ideal interfaces partition one stratified
                // variate. Its conditional residual stays uniform in [0,1).
                float u = chain && !camera_ray && wr.d_len.w >= 0.f ? wr.d_len.w : u_bsdf.w;
                if (!sample_delta_glass(cl, wi, u, wo, f, pdf, label)) break;
                if (chain) carry = clamp(label == L_GLOSSY ? u/pdf : 1.f-(1.f-u)/pdf, 0.f, 0.99999994f);
            } else if (!sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label)) break;
            if (manifold && camera_ray && gn.z>0.99999f && !backfacing && label==L_DIFFUSE && cl.n==1u) {
                float original=pdf;
                if(!manifold_sample(ctrl,fp.x+P.width*fp.y,u_bsdf,wo,pdf,next_weight)) break;
                f*=pdf/original;
            }
            tp *= f * (1.0f / pdf);
            if (maxc(tp) <= 0.0f || !isfinite(tp.x)) break;
            bounce += 1u;
            if (bounce > P.max_bounce) terminate_next = true;
            if (label == L_DIFFUSE) { n_diff += 1u; if (n_diff > P.transport.diffuse) terminate_next = true; }
            else if (label == L_GLOSSY || label == L_MIRROR) { n_gloss += 1u; if (!NB_REF && n_gloss > P.transport.glossy) terminate_next = true; }
            else { n_trans += 1u; if (n_trans > P.transport.transmission) terminate_next = true; }
            mis_pdf = (single || delta || label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR) ? 0.f : pdf;
            // The next analytic light hit is already in the reflected integral.
            if (reflect_all) mis_pdf = -1.f;
            mis_distance = 0.0f;
            if (!delta && label != L_STRAIGHT && label != L_REFRACT && label != L_MIRROR) min_ray_pdf = min(min_ray_pdf, pdf);
            diffuse_ray = label == L_DIFFUSE;
            camera_ray = false;
            rtype = label_ray(label);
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
                next_skip = htri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & (2u|8192u|131072u)) || mat_hidden(m) != 0u) ? SOURCE_ALPHA_BIT : 0u);
            } else {
                o = overlay ? overlay_origin(c.triv[htri], p, wo, ng) :
                              offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
                next_skip = departure_id(P, htri);
            }
            d = wo;
            alive = true;
        } while (false);

        // Host dispatches at most 64 steps. Count only a live continuation,
        // not ordinary termination at a configured depth or by roulette.
        if (alive && guard >= BOUNCE_LIMIT) {
            record_limit(wf_limits(P, ctrl), 2u);
            alive = false;
        }
        if (!is_zero(L_add)) {
            outs[pid].L.xyz += L_add * weight;
        }
        if (emit_shadow) sh.c_bclamp.xyz *= weight;
#if NB_GLASS_WALK
            if (FC_INLINE_RAYS) {
                if (emit_shadow) {
                    wf_apply_shadow(accel,accel,P,tris,mats,prim_to_tri,sh,outs,ctrl,float3(0.f),0xffffffffu);
                    emit_shadow=false;
                }
                wr.o_skip.w=as_type<float>(next_skip);
            }
        } while (FC_INLINE_RAYS && alive && ++segment < NB_GLASS_WALK);
#endif
        if (alive) {
            rays[pid].o_skip = float4(o, as_type<float>(next_skip));
            rays[pid].d_len = float4(d, (learned || manifold) ? next_weight : (chain ? carry : mis_distance));
            states[pid].tp_mis = float4(tp, mis_pdf);
            states[pid].aov_minpdf = float4(aov_tp, min_ray_pdf);
            uint nz = (s.group & 0x3ffu) | ((guard & 0xffu) << 10) | ((bounce & 0xffu) << 18) | ((n_vol & 0x3fu) << 26);
            uint nw = (n_diff & 0x3fu) | ((n_gloss & 0x3fu) << 6) | ((n_trans & 0x3fu) << 12) | ((n_transp & 0x3fu) << 18)
                    | (diffuse_ray ? WF_DIFFUSE_BIT : 0u) | (camera_ray ? (1u << 24) : 0u) | (terminate_next ? (1u << 25) : 0u) | (aov_open ? (1u << 26) : 0u)
                    | ((rtype & 15u) << 27);
            states[pid].meta = uint4(pixel_idx, sample_index, nz, nw);
        }
    }

#if NB_INLINE_OPAQUE & 2
    if (FC_INLINE_RAYS) {
        // No volume or transparency here. Each lane owns one output
        // and contributes at most one shadow ray to it.
        if (emit_shadow) {
            wf_apply_shadow(accel, accel, P, tris, mats, prim_to_tri, sh, outs, ctrl, float3(0.0f), 0xffffffffu);
        }
    } else
#endif
    {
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
            if (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit)) {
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

inline void wf_shadow_impl(primitive_acceleration_structure accel,
                      primitive_acceleration_structure taccel,
                      constant Params &P,
                      device const TriG *tris,
                      device const MatG *mats,
                      device const uint *prim_to_tri,
                      device const WfShadow *shadows,
                      device WfOut *outs,
                      device atomic_uint *ctrl,
                      device const float4 *shadows_p,
                      uint tid) {
    if (tid >= atomic_load_explicit(&ctrl[1], memory_order_relaxed)) return;
    WfShadow sh = shadows[tid];
    float3 sp = FC_HAS_TRANSPARENT ? shadows_p[tid].xyz : float3(0.0f);
    uint skip_tri = (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit)) ? as_type<uint>(shadows_p[tid].w) : 0xffffffffu;
    wf_apply_shadow(accel, taccel, P, tris, mats, prim_to_tri, sh, outs, ctrl, sp, skip_tri);
}

kernel void wf_shadow(primitive_acceleration_structure accel [[buffer(0)]],
                      primitive_acceleration_structure taccel [[buffer(1)]],
                      constant Params &P [[buffer(2)]],
                      device const TriG *tris [[buffer(3)]],
                      device const MatG *mats [[buffer(4)]],
                      device const uint *prim_to_tri [[buffer(5)]],
                      device const WfShadow *shadows [[buffer(6)]],
                      device WfOut *outs [[buffer(7)]],
                      device atomic_uint *ctrl [[buffer(8)]],
                      device const float4 *shadows_p [[buffer(9)]],
                      device float4 *flight_history [[buffer(10)]],
                      uint tid [[thread_position_in_grid]]) {
    // wf_shade reserves one contiguous span per live path, even when
    // the two entries straddle a SIMD or a threadgroup boundary. Only
    // the leader writes radiance, in surface then medium order. Different
    // paths can still reserve queue space in any order.
    uint count = atomic_load_explicit(&ctrl[1], memory_order_relaxed);
    if (tid >= count) return;
    uint pid = as_type<uint>(shadows[tid].d_pid.w);
    if (FC_HAS_VOLUME && tid > 0u && as_type<uint>(shadows[tid-1u].d_pid.w) == pid) return;
    bool pair = FC_HAS_VOLUME && tid+1u < count && as_type<uint>(shadows[tid+1u].d_pid.w) == pid;
    for (uint index = tid; index <= tid + uint(pair); ++index) {
        WfShadow sh = shadows[index];
        float3 sp = FC_HAS_TRANSPARENT ? shadows_p[index].xyz : float3(0.0f);
        uint skip_tri = (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit)) ? as_type<uint>(shadows_p[index].w) : 0xffffffffu;
        Ctx c; c.P=&P; c.tris=tris; c.mats=mats; c.prim_to_tri=prim_to_tri;
        Accels A; A.opaque=accel; A.transp=taccel;
        // A shadow ray inherits the transparent bounce count of its parent path.
        uint counts = as_type<uint>(sh.c_bclamp.w);
        float vis = shadow_tr(A, c, sp, sh.so_tmax.xyz, sh.d_pid.xyz, sh.so_tmax.w, skip_tri,
                              P.transport.transparent - min((counts >> 8)&0xffu, P.transport.transparent), wf_limits(P, ctrl));
        if (vis > 0.0f) {
            float3 cc = sh.c_bclamp.xyz * vis;
            if (isfinite(cc.x) && isfinite(cc.y) && isfinite(cc.z)) {
                int bclamp = int(counts & 0xffu);
                if (!NB_UNCLAMPED && (!sharp_caustics(P) || P.transport.directional)) {
                    float limit = bclamp > 0 ? P.transport.indirect : P.transport.direct;
                    float s = fabs(cc.x) + fabs(cc.y) + fabs(cc.z);
                    if (limit > 0.f && s > limit) cc *= limit / s;
                }
                if (FC_HAS_VOLUME) {
                    // Only one primary volume shadow can be emitted per step.
                    // Its light is scattered even on a transmitted continuation.
                    if(FC_HAS_TRANSPARENT && (counts&0x80000000u))
                        flight_history[FLIGHT_ROWS*P.width*P.height+pid].xyz+=cc;
                }
                outs[pid].L.xyz += cc;
            }
        }
    }
}

// Persistent opaque bindings share wf_shade slots. Only queue roles alternate.
kernel void wf_shadow_bound(primitive_acceleration_structure accel [[buffer(25)]],
                      primitive_acceleration_structure taccel [[buffer(27)]],
                      constant Params &P [[buffer(0)]],
                      device const TriG *tris [[buffer(1)]],
                      device const MatG *mats [[buffer(3)]],
                      device const uint *prim_to_tri [[buffer(26)]],
                      device const WfShadow *shadows [[buffer(20)]],
                      device WfOut *outs [[buffer(19)]],
                      device atomic_uint *ctrl [[buffer(23)]],
                      device const float4 *shadows_p [[buffer(24)]],
                      uint tid [[thread_position_in_grid]]) {
    wf_shadow_impl(accel, taccel, P, tris, mats, prim_to_tri, shadows, outs, ctrl, shadows_p, tid);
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
    uint start = P.adaptive_min_spp == 0xffffffffu && (P.sample_start || k0)
        ? uint(acc_a[idx].w) - k0 : P.sample_start;
    float primary_class = 0.f;
    float4 guide=0.f,energy=0.f;
    for (uint k = k0; k < k1; k++) {
        WfOut o = outs[k * npx + lane_idx];
        if (o.L.w > 0.5f) {
            float3 c = (P.guide_mode&0x10000u) ? (o.L.w-1.f)*o.L.xyz : o.L.xyz;
            if(collect_flights(P)){
                bool transmitted=o.L.w>=1.f;
                float3 scattered=transmitted?acc_h[FLIGHT_ROWS*npx+k*npx+lane_idx].xyz:c;
                guide+=float4(scattered,max(o.L.w-1.f,0.f));
                energy+=float4(c,transmitted?1.f:0.f);
            }
            primary_class += o.L.w > 2.5f ? 2.f : o.L.w > 1.5f ? 1.f : 0.f;
            sc += c;
            if ((P.guide_mode&0x800u) && (popcount((start+k)&0xaaaaaaaau)&1u)) class_a+=c;
            sa += float3(o.alb.xyz);
            sn += float3(o.nrm.xyz);
            sum_depth += float(o.nrm.w);
            float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            sum_lum2 += lum * lum;
            n_done += 1.0f;
        }
    }
    // This resolve may cover just part of one shutter interval.
    if (P.fwd.w > 0.f) {
        float weight = P.fwd.w;
        sc *= weight; sa *= weight; sn *= weight;
        sum_lum2 *= weight; sum_depth *= weight;
        class_a *= weight;
    }
    bool first = P.sample_start + k0 == 0u;
    if(collect_flights(P)){
        uint p=2u*idx;
        if(first) {acc_h[p]=guide; acc_h[p+1u]=energy;}
        else {acc_h[p]+=guide; acc_h[p+1u]+=energy;}
    }
    // A guided liquid pilot reserves this binding for per-pixel flight
    // history. Do not overwrite it with the ordinary half-buffer sum.
    if((P.guide_mode&0x800u) && P.flight_guide==0u){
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
    gid.y += P.replay_offset; // Same logical row as wf_raygen.
    if (gid.x >= P.width || gid.y >= P.height) return;
    uint live = (P.guide_mode & 0x1000u) ? P.pad_g0 : 0u;
    uint lane_idx = gid.y * P.width + gid.x;
    uint npx = live ? live : P.width * P.height;
    if (lane_idx >= npx) return;
    uint idx = live ? indices[wf_active_lane(P,lane_idx,live)] : lane_idx;
    // Region renders trace several of the full frame's passes at once; their samples are still added in the full
    // frame's groups (sample_group), so every pixel's sums are bit-identical to the full render's.
    uint stride = wf_strip_stride(P);
    if (stride) {
        npx = stride;
        lane_idx -= P.replay_offset * P.width;
    }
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
            states[pid].meta = uint4(pixel_idx, si, s.group, (1u << 24) | (1u << 26) | (RV_CAMERA << 27));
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

// The first Sobol prefix has no class-A sample. For an explicitly
// requested opaque pilot, use the other 16 pixels at radii 1 and 3
// instead. Never test the radiance of the pixel being allocated. Sharp
// changes in normals, albedo or light and the film edges retain work.
// The short-range guides can agree in a gap between reflective
// objects. Keep the ordinary split estimator there. A wider ring
// reads the same immutable one-sample guides, never the centre RGB.
inline uint plane_changes(uint x, uint y, uint w, uint h, int r,
                          float3 n, float3 a, device const float4 *aov,
                          device const float4 *normals, bool opposite) {
    uint edges=0u, sides=0u;
    for(int dy=-r; dy<=r; dy+=r) for(int dx=-r; dx<=r; dx+=r) {
        if(!dx && !dy) continue;
        uint j=uint(clamp(int(y)+dy,0,int(h)-1))*w+uint(clamp(int(x)+dx,0,int(w)-1));
        float3 b=aov[j].xyz;
        if(any(abs(n-normals[j].xyz)>0.045f) ||
           any(abs(a-b)>0.02f+0.03f*max(abs(a),abs(b)))) {
            ++edges;
            if(opposite) {
                // Opposite positions on a 3x3 stencil sum to eight.
                uint bit=uint(4+3*(dy/r)+dx/r);
                if(sides & (1u<<(8u-bit))) return 9u; // outside the count range
                sides |= 1u<<bit;
            }
        }
    }
    return edges;
}

inline uint still_neighbors_flat(uint i, uint w, uint h, bool planes, uint edge_mode,
                                 device const float4 *sum, device const float4 *aov,
                                 device const float4 *normals) {
    uint x=i%w, y=i/w;
    if(x<3u || y<3u || x+3u>=w || y+3u>=h) return 0u;
    float sum_peak=0.f, peak=0.f;
    bool quiet=true, wide_flat=true;
    bool slot=planes && edge_mode==5u;
    float3 n=normals[i-1u].xyz, a=aov[i-1u].xyz, c=sum[i-1u].xyz;
    for(int r=1; r<=3; r+=2) {
        for(int dy=-r; dy<=r; dy+=r) {
            for(int dx=-r; dx<=r; dx+=r) {
                if(dx==0 && dy==0) continue;
                uint j=uint(int(y)+dy)*w+uint(int(x)+dx);
                float3 u=aov[j].xyz, v=sum[j].xyz;
                if(!all(abs(n-normals[j].xyz)<=0.045f) ||
                   !all(abs(a-u)<=0.02f+0.03f*max(abs(a),abs(u)))) {
                    if(!slot || r==1) return 0u;
                    wide_flat=false;
                }
                quiet=quiet && all(abs(c-v)<=0.001f+0.05f*max(abs(c),abs(v)));
                if(!planes && !quiet) return 0u;
                float brightness=maxc(v);
                sum_peak+=brightness;
                peak=max(peak,brightness);
            }
        }
    }
    if(planes && edge_mode!=0u && sum_peak>16.f*0.0045f && peak<4.f && sum_peak<16.f) {
        uint local_edges=plane_changes(x,y,w,h,8,n,a,aov,normals,slot);
        // A locally flat patch with two opposing guide edges is likely
        // to have variable visibility. Keep its independent pilot tag.
        if(slot && local_edges==9u) return 3u;
        if(edge_mode==1u || edge_mode==3u || slot) {
            if(local_edges>0u) return 0u;
        } else if(local_edges>=2u || plane_changes(x,y,w,h,16,n,a,aov,normals,false)>=3u) {
            return 0u;
        }
    }
    if(!wide_flat) return 0u;
    float dim=(edge_mode==2u || edge_mode==3u || slot) ? 0.007f:0.0045f;
    if(quiet || (planes && peak<6.f*dim && sum_peak<16.f*dim)) return 1u;
    // Tag a bounded, uniform receiver once. Do not revisit the centre
    // sample's brightness when enforcing its prefix at four or eight.
    return planes && peak<4.f && sum_peak<16.f ? 2u:0u;
}

// Cycles shared adaptive criterion: half-buffer error and 3x3 neighbour check.
// Host dispatches only at Adaptive::next_stop; stopped pixels never resume.
#ifdef NB_PACKED_LOBES
// An ordinary adaptive check owns every decision before the extension.
// Reuse its dilation, active mask and compaction after this pass too.
kernel void specular_reserve(constant Params &P [[buffer(0)]],
                             device const float4 *sum [[buffer(1)]],
                             device const float4 *half_sum [[buffer(2)]],
                             device const float4 *aov [[buffer(3)]],
                             device const uint *active [[buffer(4)]],
                             device uint *own [[buffer(5)]],
                             device const uint *tags [[buffer(8)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= P.width * P.height) return;
    if (!active[i]) { own[i] = 1u; return; }
    uint kind = tags[20u + i] & ((P.replay_stride_minus_one >> 2u) & 3u);
    float n = max(1.f, aov[i].w);
    float3 y = float3(.2126f, .7152f, .0722f);
    float mean = dot(sum[i].xyz, y) / n;
    float var = max(0.f, sum[i].w / n - mean * mean) / max(1.f, n - 1.f);
    float diff = dot(abs(sum[i].xyz - 2.f * half_sum[i].xyz), y) / n;
    float threshold = P.adaptive_threshold * P.adaptive_threshold;
    // A dark reflection with SNR below six, or disagreeing half films.
    // Through glass compare absolute uncertainty to the adaptive target.
    bool glossy = (kind & 1u) && (mean * mean < 36.f * var || diff > .2f * mean);
    bool glass = (kind & 2u) &&
        (var > .35f * threshold * (mean + .25f) || diff * diff > threshold * (mean + .25f));
    own[i] = glossy || glass ? 0u : 1u;
}
#endif
kernel void adaptive_check(constant Params &P [[buffer(0)]], device const float4 *sum [[buffer(1)]],
    device const float4 *half_sum [[buffer(2)]], device const float4 *aov [[buffer(3)]],
    device const uint *active [[buffer(4)]],device uint *own [[buffer(5)]],device const float4 *normals [[buffer(6)]],
    device atomic_uint *limits [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if(i>=P.width*P.height)return;
    if(!active[i]){own[i]=1u;return;}
    if(P.sample_start+P.sample_count==1u && (atomic_load_explicit(&limits[3],memory_order_relaxed)&32u)) {
        uint code=atomic_load_explicit(&limits[3],memory_order_relaxed);
        bool planes=((code>>8)&255u)!=0u;
        if ((code&(1u<<20)) && (P.guide_mode&0xc080u)==0x8080u) {
            // Exterior pilot. Include every observed primary glass hit. No
            // observed glass means no stopping. Full 4/8-sample checks remain
            // mandatory in the padded interval, including the reflected image.
            bool through=half_sum[i].w>0.f;
            uint x=i%P.width;
            uint l=simd_max(through ? P.width-x : 0u);
            uint r=simd_max(through ? x+1u : 0u);
            if(simd_is_first() && r) {
                atomic_fetch_max_explicit(&limits[1],l,memory_order_relaxed);
                atomic_fetch_max_explicit(&limits[2],r,memory_order_relaxed);
            }
            // Use the two disjoint neighbour rings only. Discard the opaque
            // plane tags so they cannot change a later glass decision.
            own[i]=still_neighbors_flat(i,P.width,P.height,true,0u,sum,aov,normals)==1u ? 1u:0u;
        } else {
            own[i]=still_neighbors_flat(i,P.width,P.height,planes,(code>>16)&7u,sum,aov,normals);
        }
        return;
    }
    // wf_resolve accumulates the coverage tag across all completed
    // groups. Reserve the remaining budget on the first observation.
    // The regular 3x3 mask also keeps the sampled silhouette alive.
    if (layered_coverage_pass(P) && half_sum[i].w > 0.f) {
        own[i] = 0u;
        return;
    }
    float n=max(aov[i].w,1.f);
    float3 c=sum[i].xyz,d=abs(c-2.f*half_sum[i].xyz);
    float err=(d.x+d.y+d.z)/n/(1e-4f+sqrt(max((c.x+c.y+c.z)/n,0.f)));
    if ((P.guide_mode&0xc400u)==0x8000u && P.sample_start+P.sample_count==4u) {
        // All lanes participate on the first check, including the entire
        // receiver. Dilation uses these bounds only after an encoder fence.
        bool through=half_sum[i].w>0.f;
        uint x=i%P.width;
        uint l=simd_max(through ? P.width-x : 0u);
        uint r=simd_max(through ? x+1u : 0u);
        if(simd_is_first() && r) {
            atomic_fetch_max_explicit(&limits[1],l,memory_order_relaxed);
            atomic_fetch_max_explicit(&limits[2],r,memory_order_relaxed);
        }
        own[i]=err<P.adaptive_threshold ? 2u:0u;
        return;
    }
    // A rare transmitted emitter can be absent in both halves of a
    // short pilot. Decide from first-surface class, never its radiance.
    // The host clears bit 6 at the floor. Normal dilation includes edges.
    if ((P.guide_mode&0xc400u)==0x8000u && half_sum[i].w>0.f &&
        (atomic_load_explicit(&limits[3],memory_order_relaxed)&64u)) {
        own[i]=0u;
        return;
    }
    // Freeze a budget on the 8-sample pilot. Read the primary class at
    // the centre but *only* other pixels' radiance. With independent random
    // streams, a rare emitter hitting the centre cannot extend its own run.
    // Empty pilots do not establish low variance in transmissive interiors.
    if ((P.guide_mode&0xc080u)==0x8080u && P.sample_start+P.sample_count==8u &&
        (atomic_load_explicit(&limits[3],memory_order_relaxed)&(1u<<20)) &&
        n==8.f && half_sum[i].w==n) {
        uint x=i%P.width, y=i/P.width;
        if(x>0u && x+1u<P.width && y>0u && y+1u<P.height) {
            bool interior=true;
            float energy=0.f, second=0.f;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if(dx==0 && dy==0) continue;
                uint j=uint(int(y)+dy)*P.width+uint(int(x)+dx);
                interior=interior && half_sum[j].w==n && all(abs(normals[j].xyz)<0.01f*n);
                energy+=dot(sum[j].xyz,float3(0.2126f,0.7152f,0.0722f));
                second+=sum[j].w;
            }
            if(interior) {
                // E[L^2]/E[L]^2 over 64 observations. Low confidence
                // receives the conservative cap. Mixed edges use split error.
                float e2=energy*energy;
                bool balance=(atomic_load_explicit(&limits[3],memory_order_relaxed)>>21)!=0u;
                own[i]=(energy<0.064f || 64.f*second>4.f*e2) ? 64u :
                    (64.f*second>2.f*e2 ? (balance ? 64u : 32u) : (balance ? 32u : 16u));
                return;
            }
        }
    }
    // Stop a sparse, fully transmissive interior on an identical
    // prefix whether this pixel has seen a rare emitter or not. Test
    // its primary class and the eight *other* paths' guides/radiance.
    // Mixed silhouettes retain the original half-buffer error test.
    if (P.sample_start+P.sample_count==48u && (P.guide_mode&0xc480u)==0x8080u &&
        (atomic_load_explicit(&limits[3],memory_order_relaxed)&128u) &&
        n==48.f && half_sum[i].w==n) {
        uint x=i%P.width, y=i/P.width;
        if(x>0u && x+1u<P.width && y>0u && y+1u<P.height) {
            bool interior=true;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if(dx==0 && dy==0) continue;
                uint j=uint(int(y)+dy)*P.width+uint(int(x)+dx);
                interior=interior && half_sum[j].w==n &&
                    all(abs(normals[j].xyz)<0.01f*n) && maxc(sum[j].xyz)<n;
            }
            if(interior) { own[i]=3u; return; }
        }
    }
    if (P.guide_mode & 0x400u) {
        // Noisy dark reflections and specular chains on matte receivers
        // can have the *same* class-A/B sums. Use both the second moment
        // and an RGB half-buffer guard (including chromatic edges).
        float y = dot(c,float3(0.2126f,0.7152f,0.0722f)) / n;
        float var = max(0.f, sum[i].w / n - y*y);
        float tol = P.adaptive_threshold * (y + 0.006f);
        uint primary_limit=P.group_count>>16u;
        // Full coverage requires a primary dielectric hit on every
        // ray. Even one silhouette or reflection path keeps the full cap.
        if(primary_limit && n>=float(primary_limit) && half_sum[i].w==2.f*n) {
            own[i]=2u;
            return;
        }
        bool glass = half_sum[i].w > 0.f;
        // Prevent selection of false zeroes on dark specular paths. A
        // guided receiver must get samples from the post-pilot proposal.
        bool protect = (glass && n < 128.f) ||
                       (glass && y < 0.002f && n < 256.f) ||
                       (sharp_caustics(P) && n < 64.f);
        // Do not spend the full relative-error budget on the black
        // pedestal of smooth receivers. A mixed glass footprint, dark
        // specular chain or noisy RGB half-buffer retains the original
        // guard. No change to path weights, sample order or radiance.
        uint alloc=P.group_count&15u;
        bool interior=false;
        if (alloc>=2u && !protect) {
            float marked=half_sum[i].w;
            bool mixed=marked>0.f && marked<(primary_limit?2.f*n:n);
            float3 normal=normals[i].xyz/n;
            bool smooth=dot(normal,normal)>.999f;
            if (!mixed && (smooth || !glass)) {
                interior=alloc>=4u && n>=256.f && (!glass || y>.025f);
                float factor=alloc==3u?2.25f:alloc==4u?1.f:1.5f;
                // Retain the original tolerance on dark glass.
                float floor=sqrt(max(y,0.f)+0.001f)*.24f;
                float candidate=P.adaptive_threshold*max(y+.006f,floor);
                if(!glass && alloc!=4u)tol=min(tol*3.f,candidate*factor);
                else if(y>.025f)tol*=sqrt(factor);
            }
        }
        bool stable = var <= (n-1.f)*tol*tol && maxc(d)/n <= 2.5f*tol;
        // A fully covered interior with a margin on BOTH tests can
        // stop on its own. Mixed footprints always use neighbour vetoes.
        bool confident = interior && var<=.5625f*(n-1.f)*tol*tol && maxc(d)/n<=1.875f*tol;
        own[i] = !protect && stable ? (confident?2u:1u) : 0u;
        return;
    }
    if ((P.guide_mode & 0x4000u) && (P.liquid_extent.w > 0.f || (P.replay_stride_minus_one & 2u))) {
        if (P.liquid_extent.w > 0.f) {
            // Save both decisions from the same pilot. A second pass
            // uses the saved tier, never the newly accumulated brightness.
            if (P.adaptive_min_spp && P.sample_start>=P.adaptive_min_spp) {
                own[i]=active[i]==2u ? 1u : 0u;
                return;
            }
            // Detect sparse caustics and the transition between stable
            // transmission and high-variance grazing paths separately.
            // ESS = (sum Y)^2/sum(Y^2). After 3x3 dilation the smallest
            // offset is still two pixels: an individual radiance sample
            // cannot directly set its own final denominator.
            int2 p=int2(i % P.width, i / P.width);
            bool glint=false;
            uint stable=0, noisy=0;
            for (int y=-6; y<=6 && !glint; y+=3)
                for (int x=-6; x<=6; x+=3) {
                    int2 q=p+int2(x,y);
                    if ((!x && !y) || any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                    float4 v=sum[uint(q.y)*P.width+uint(q.x)];
                    float Y=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                    // Keep a minimum absolute energy for an isolated
                    // event. Reducing the pilot must not amplify every
                    // one-off path into a specular neighbourhood.
                    if (maxc(v.xyz)>max(256.f,1.2f*n) && Y*Y<5.f*v.w) { glint=true; break; }
                    if(v.w>0.f) {
                        stable+=uint(Y*Y>0.28f*n*v.w);
                        noisy+=uint(Y*Y<0.07f*n*v.w);
                    }
                }
            // Very rare specular paths can be separated by a dark
            // interval several pixels wide. Only a high-energy event
            // can schedule this wider search footprint. Moderate
            // fluctuations in a smooth medium stay in the near tier.
            for(int y=-18; y<=18 && !glint; y+=3)
                for(int x=-18; x<=18; x+=3) {
                    if(max(abs(x),abs(y))<=6) continue;
                    int2 q=p+int2(x,y);
                    if(any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                    float4 v=sum[uint(q.y)*P.width+uint(q.x)];
                    if(maxc(v.xyz)<=max(768.f,4.f*n)) continue;
                    float Y=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                    if(Y*Y<5.f*v.w){glint=true; break;}
                }
            own[i]=glint ? 0u : (stable>=3u && noisy>=8u ? 2u : 1u);
            return;
        }
        if (n<float(P.adaptive_min_spp)) {
            // Early, geometry-only pass. Keep even a single hit and its
            // immediate neighbours, regardless of the measured radiance.
            // The miss sentinel half(65000) is positive. Check
            // the normal and any strictly closer primary depth.
            float4 surface=normals[i];
            bool hit=any(surface.xyz!=0.f) || surface.w<float(half(65000.f))*n;
            own[i]=hit ? 0u : 1u;
            return;
        }
        if (P.adaptive_min_spp && P.sample_start>=P.adaptive_min_spp) {
            // Second check on focused homogeneous fog only. A glint can be
            // subpixel: sample dim pixels next to a bright reflection too.
            // Never let a sample select its own final denominator.
            int2 p=int2(i % P.width,i / P.width);
            bool rim=false;
            for (int y=-2; y<=2 && !rim; ++y)
                for (int x=-2; x<=2; ++x) {
                    int2 q=p+int2(x,y);
                    if ((!x && !y) || any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                    uint j=uint(q.y)*P.width+uint(q.x);
                    float4 v=sum[j];
                    float samples=max(aov[j].w,1.f);
                    float ysum=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                    // A subpixel glint may have a moderate average even
                    // when a few paths carry nearly all of its energy.
                    // Only use variance from the completed edge tier.
                    bool sparse=samples>=n && ysum>0.035f*samples && ysum*ysum<0.02f*samples*v.w;
                    if (maxc(v.xyz)>3.f*samples || sparse) { rim=true; break; }
                }
            own[i]=rim ? 0u : 1u;
            return;
        }
        // Classify the pilot once on the GPU. Retain the full budget on
    }
    if (P.guide_mode & 0x4000u) {
        // Classify the active pixels on the GPU. Retain the full budget on
        // guide discontinuities. Dilate afterwards with the ordinary mask.
        float3 a = aov[i].xyz / n;
        float3 normal = normals[i].xyz / n;
        float z = normals[i].w / n;
        uint x=i % P.width, y=i / P.width;
        // The optional second pass keeps silhouette, depth and sharp
        // material boundaries. A smooth variation of normals across a
        // textured surface no longer forces the entire object to the cap.
        // Inactive neighbours can have fewer samples.
        // adaptive_min_spp is the explicit first stop in this mode. No
        // guide bits are borrowed from caustic or temporal experiments.
        bool second=P.adaptive_min_spp>0u && P.sample_start+P.sample_count>P.adaptive_min_spp;
        float normal2 = second ? 0.0576f : 0.0004f;
        float albedo2 = second ? 0.1296f : 0.0009f;
        bool detail=false;
        uint flags = atomic_load_explicit(&limits[3],memory_order_relaxed);
        // In bright flat glass many guide values describe a secondary
        // surface. Check observed lighting and primary depth as well as
        // rejecting large guide jumps, then use the same 3x3 dilation.
        bool bright=(flags&8u) && !second && n>=12.f && half_sum[i].w==n && maxc(c)>n;
        float3 mean=c/n;
        for (uint k=0u;k<4u;++k){
            uint j= k==0u ? (x>1?i-2u:i) : k==1u ? (x+2u<P.width?i+2u:i) :
               k==2u ? (y>1?i-2u*P.width:i) : (y+2u<P.height?i+2u*P.width:i);
            float nj=max(aov[j].w,1.f);
            float3 dn=normals[j].xyz/nj - normal;
            float3 da=aov[j].xyz/nj - a;
            bool jump=abs(normals[j].w/nj - z)>0.04f*max(abs(z),1e-6f);
            detail=detail || dot(dn,dn)>normal2 || dot(da,da)>albedo2 || jump;
            if (bright) {
                float3 other=sum[j].xyz/nj;
                bright = !jump && dot(dn,dn)<0.16f && dot(da,da)<0.25f &&
                         all(abs(mean-other) <= 0.50f*max(mean,0.1f));
            }
        }
        if(P.grid_steps>0u && !detail) {
            // A bright shaft in free space has no normal discontinuity.
            // Collect evidence outside the 3x3 dilation footprint.
            float3 light=0.f;
            uint count=0;
            for(int j=-3;j<=3;j+=3) for(int k=-3;k<=3;k+=3) {
                int2 q=int2(x,y)+int2(k,j);
                if ((!j && !k) || any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                light+=sum[uint(q.y)*P.width+uint(q.x)].xyz;
                count++;
            }
            detail=maxc(light)>float(count)*n*1.1f;
        }
        bool early=P.sample_start+P.sample_count<P.adaptive_min_spp;
        bool error_aware=(flags&16u)!=0u;
        // A split estimate can vanish by chance. Require the
        // second-moment diagnostic too. No albedo or absolute darkness cut.
        float lum_n=dot(c,float3(0.2126f,0.7152f,0.0722f));
        float scatter=max(0.f,n*sum[i].w-lum_n*lum_n);
        float split=d.x+d.y+d.z;
        float rgb_sum=c.x+c.y+c.z;
        float tol=min(P.adaptive_threshold,0.25f);
        bool precise=lum_n>0.f && scatter<=(n-1.f)*tol*tol*lum_n*lum_n &&
                     split<=tol*rgb_sum;
        if (early && !(P.guide_mode&0x8000u)) {
            if (error_aware) {
                own[i]=(!detail && n>=4.f && precise && err<tol) ? 1u : 0u;
                return;
            }
            // A low pilot estimate is not evidence of a dark material.
            // Keep all dim receivers through the pilot regardless of
            // albedo. Only the separate bright surround can retire here.
            bool lit=n>=4.f && min(a.x,min(a.y,a.z))>0.7f && min(c.x,min(c.y,c.z))>0.50f*n;
            own[i]=!detail && lit ? 1u : 0u;
            return;
        }
        // A smooth dark receiver can carry a reflected image of a
        // transmissive object. Record the span of direct transmission,
        // then protect that band during the second dilation. Never
        // attempt to synthesize or cache the reflected illumination.
        uint weak=1u;
        if (P.guide_mode & 0x8000u) {
            bool through=half_sum[i].w>0.f;
            // At the optional first decision use the same span, but a
            // lower threshold outside it. Keep the stricter pilot guides.
            bool span=second || (flags&1u)!=0u;
            // A smooth transmissive interior may have an effectively
            // deterministic highlight. Require agreement between split
            // sample means AND a bounded luminance second moment. Never
            // retire mixed footprints, dark reflections or guide edges.
            // The span reduction must still include retired glass.
            bool stable=false;
            if (bright) {
                float lum=dot(c,float3(0.2126f,0.7152f,0.0722f));
                stable=lum>0.5f*n && sum[i].w*n<=2.f*lum*lum &&
                       (d.x+d.y+d.z)<=0.25f*(c.x+c.y+c.z);
            }
            if ((flags&4u) && second && n>=32.f && !detail && half_sum[i].w==n) {
                float lum=dot(c,float3(0.2126f,0.7152f,0.0722f));
                stable=lum>0.01f*n && sum[i].w*n<=2.5f*lum*lum &&
                       (d.x+d.y+d.z)<=0.24f*(c.x+c.y+c.z);
            }
            if (error_aware) {
                // Preserve the glass outline, mixed footprints and weak
                // reflected detail. Permit variance-based stops in the
                // uniform interior even if specular AOV normals diverge.
                stable = !early && half_sum[i].w == n && (bright || !detail) &&
                         precise && (second || (bright && n>=12.f)) &&
                         lum_n>n*0.01f;
            }
            float limit=second ? 0.004f : (span ? 0.002f : 0.00010f);
            detail = detail || through || maxc(c)>limit*n;
            if (span) {
                uint l=simd_max(through ? P.width-x : 0u);
                uint r=simd_max(through ? x+1u : 0u);
                if(simd_is_first() && r){
                    atomic_fetch_max_explicit(&limits[1],l,memory_order_relaxed);
                    atomic_fetch_max_explicit(&limits[2],r,memory_order_relaxed);
                }
                if (maxc(c)>0.00010f*n) weak=2u;
            }
            if (early) {
                // Mark 2 is vetoed by the entire transmission span in
                // adaptive_dilate, including padding and the no-span case.
                own[i]=span && !detail && maxc(c)<0.00020f*n ? 2u : 0u;
                return;
            }
            if (stable) {
                own[i]=1u;
                return;
            }
        }
        if (error_aware && !(P.guide_mode&0x8000u) && !second) {
            // High-signal pixels with unreliable split means retain the
            // second evaluation even on a smooth opaque surface.
            detail = detail || (err>tol && !precise);
        }
        own[i]=detail ? 0u : weak;
        return;
    }
    // Active tag 2 belongs only to the opaque plane allocator. Its
    // split test can still retain an adjacent edge via ordinary dilation.
    float threshold=active[i]==2u ? 0.70f : P.adaptive_threshold;
    if ((P.guide_mode & 0x2000u) && n >= 128.f && half_sum[i].w == n) {
        // Reject mixed-material footprints, very dark receivers and large
        // relative second moments. Neighbour dilation still follows.
        float lum = dot(c, float3(0.2126f,0.7152f,0.0722f)) / n;
        if (lum > 0.01f && sum[i].w <= 3.25f * n * lum * lum)
            threshold *= 3.f;
    }
    uint mark=err<threshold?1u:0u;
    // A view of a specular receiver can have a large split error despite
    // a low contribution to the film error. Protect mixed edges and
    // receivers with a non-specular guide in any neighbouring sample.
    // Carry a separate bit through the dilation fence: the centre's
    // local cap cannot change another pixel's convergence decision.
    if ((P.guide_mode&0xc080u)==0x8080u && half_sum[i].w==0.f &&
        (P.sample_start+P.sample_count==32u || P.sample_start+P.sample_count==48u) &&
        (atomic_load_explicit(&limits[3],memory_order_relaxed)>>21)==P.sample_start+P.sample_count) {
        uint x=i%P.width, y=i/P.width;
        bool ok=x>0u && x+1u<P.width && y>0u && y+1u<P.height;
        if(ok) {
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if(dx==0 && dy==0) continue;
                uint j=uint(int(y)+dy)*P.width+uint(int(x)+dx);
                ok=ok && half_sum[j].w==0.f && all(abs(normals[j].xyz)<0.01f*max(aov[j].w,1.f));
            }
        }
        if(ok) mark |= 128u;
    }
    own[i]=mark;
}
kernel void adaptive_dilate(constant Params &P [[buffer(0)]],device const uint *own [[buffer(1)]],
    device uint *active [[buffer(2)]],device atomic_uint *count [[buffer(3)]],device uint *indices [[buffer(4)]],uint2 gid [[thread_position_in_grid]]) {
    bool valid=gid.x<P.width && gid.y<P.height;bool stay=false;
    if(valid){
        uint i=gid.y*P.width+gid.x;
        if ((P.guide_mode & 0x4000u) && (P.liquid_extent.w > 0.f || (P.replay_stride_minus_one & 2u))) {
        bool final_rim=(P.guide_mode & 0x4000u) && P.adaptive_min_spp && P.sample_start>=P.adaptive_min_spp;
        // 0 = long, 1 = done, 2 = intermediate. Full refinement
        // wins over the intermediate tier in a mixed neighbourhood.
        bool full=own[i]==0u;
        bool extra=own[i]==2u;
        if(!final_rim) {
            for(int y=max(0,int(gid.y)-1);y<=min(int(P.height)-1,int(gid.y)+1);++y)
                for(int x=max(0,int(gid.x)-1);x<=min(int(P.width)-1,int(gid.x)+1);++x) {
                    uint state=own[uint(y)*P.width+uint(x)];
                    full=full || state==0u;
                    extra=extra || state==2u;
                }
        }
        stay=active[i]!=0u && (full || extra);
        active[i]=stay ? (full ? 1u : 2u) : 0u;
        } else {
        bool conv=true;
        bool protect=false;
        bool glass_min=(P.guide_mode&0xc000u)==0x8000u &&
            (P.sample_start+P.sample_count==4u ||
             (P.sample_start+P.sample_count==1u && (atomic_load_explicit(&count[3],memory_order_relaxed)&(1u<<20))));
        if (glass_min || ((P.guide_mode&0xc000u)==0xc000u && P.adaptive_min_spp>0u &&
            (P.sample_start+P.sample_count>P.adaptive_min_spp ||
             (atomic_load_explicit(&count[3],memory_order_relaxed)&1u)!=0u))) {
            uint l=P.width-atomic_load_explicit(&count[1],memory_order_relaxed);
            uint r=atomic_load_explicit(&count[2],memory_order_relaxed);
            uint pad=max(8u,P.width/40u);
            protect=r==0u || (gid.x+pad>=l && gid.x<r+pad);
        }
        // The pilot already tested two rings. Dilating again would leak the
        // centre pixel back into its own stop decision via a neighbour.
        uint options=atomic_load_explicit(&count[3],memory_order_relaxed);
        bool pilot=P.sample_start+P.sample_count==1u && (options&32u);
        uint plane_end=(options>>8)&255u;
        uint target=0u;
        if ((options&(1u<<20)) && (P.guide_mode&0xc080u)==0x8080u) {
            target=P.sample_start+P.sample_count==8u ? own[i] : active[i];
            if(target<16u) target=0u;
        }
        bool slots=plane_end!=0u && ((options>>16)&7u)==5u;
        if(target!=0u) {
            conv=P.sample_start+P.sample_count>=target;
        } else if((own[i]&128u)!=0u) {
            conv=true;
        } else if(slots && active[i]==3u && P.sample_start+P.sample_count<32u) {
            // Only prevent retirement. Do not force neighbours to continue,
            // or retire a high-error pixel at the minimum.
            conv=false;
        } else if(active[i]==2u && plane_end!=0u && P.sample_start+P.sample_count>=plane_end) {
            conv=true;
        } else if(P.sample_start+P.sample_count==48u && (P.guide_mode&0xc080u)==0x8080u &&
           own[i]==3u && (atomic_load_explicit(&count[3],memory_order_relaxed)&128u)) {
            conv=true;
        } else if(pilot) {
            conv=own[i]==1u && !protect;
        } else for(int y=max(0,int(gid.y)-1);y<=min(int(P.height)-1,int(gid.y)+1);++y)
            for(int x=max(0,int(gid.x)-1);x<=min(int(P.width)-1,int(gid.x)+1);++x) {
                uint mark=own[uint(y)*P.width+uint(x)]&127u;
                conv=conv && mark!=0u && !(protect && mark==2u);
            }
        stay=active[i]!=0u && !conv && !((P.guide_mode&0x400u) && own[i]==2u);
        uint tag=pilot && own[i]==2u ? 2u : active[i];
        if(slots && pilot && own[i]==3u) tag=3u;
        active[i]=stay ? (target!=0u ? target : tag) : 0u;
        }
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
                               constant uint4 &args [[buffer(3)]],
                               device packed_float3 *dst [[buffer(4)]],
                               uint2 p [[thread_position_in_grid]]) {
    uint2 size=args.xy;
    uint i = p.y * size.x + p.x;
    float3 c = color[i], a = albedo[i], n = normal[i];
    dst[i] = packed_float3(c);
    if (any(p < 4u) || any(p + 4u >= size)) return;
    // Packed margins already average several columns, but retain one
    // noisy estimate per scanline. A separate, symmetric vertical mean
    // preserves a linear gradient. Test every row so a thin reflection
    // or guide boundary cannot hide between subsampled taps.
    if (args.z && maxc(abs(c))<0.012f && maxc(a)<0.75f && p.y>=16u && p.y+16u<size.y) {
        float3 delta = 0.f;
        float limit = maxc(abs(c))*0.15f + 0.00018f;
        for(uint dy=1u;dy<=16u;dy++) {
            uint j=i-dy*size.x, k=i+dy*size.x;
            float3 lo=float3(albedo[j])-a, hi=float3(albedo[k])-a;
            if (maxc(max(abs(lo),abs(hi)))>0.03f || maxc(abs(lo+hi))>0.009f ||
                maxc(abs(float3(normal[j])-n))>0.003f || maxc(abs(float3(normal[k])-n))>0.003f) return;
            float3 low=float3(color[j])-c, high=float3(color[k])-c;
            if(maxc(abs(low+high))>limit || maxc(max(abs(low),abs(high)))>5.f*limit) return;
            delta += low + high;
        }
        dst[i] = packed_float3(c + delta * (1.f/33.f));
        return;
    }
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


// Pre-filter path samples for video. A packet represents one of four film
// strata, not a rendered source pixel. Accumulate direct and diffuse light
// separately from energy arriving *after* a first glossy/transmissive event.
struct PathPacket {
    half4 surface;    // xyz = first event + diffuse continuation, w = depth
    half4 secondary;  // xyz = glossy/transmission continuation, w = effective range
    half4 albedo;     // w = material code, bitcast
    half4 normal;     // denoiser normal and first-hit roughness
    half4 geometry;   // first-hit shading normal, dielectric flag
};
inline half3 path_rgb(float3 v) {
    return half3(select(0.f,clamp(v,-65000.f,65000.f),isfinite(v)));
}
// A uniform set of optical probes is shared by neighbouring pixels.
// The ID describes a path prefix, not its measured brightness.
struct FootprintFilter {
    float mass[9];  // integrated Blackman-Harris mass on one side, sums to one
    uint cells;     // samples per native film pixel on each axis
    uint reserved;
};
inline float3 film_beam(constant Params &P,float2 uv) {
    return safe_normalize(P.fwd.xyz+P.right.xyz*((2.f*uv.x-1.f)*P.half_w)
                           +P.up.xyz*((1.f-2.f*uv.y)*P.half_h));
}
// Thin horizontal and vertical boundaries alias when every row has the
// same abscissas. Stagger rows and columns with a mirrored 4-point pattern.
// The classifier and the actual light path must hit the identical subcell.
inline float2 probe_location(int2 pixel,uint mode){
    float2 center=float2(pixel)+.5f;
    if(!(mode&16777216u))return center;
    const float rank[4]={-.125f,.375f,-.375f,.125f};
    return center+float2(rank[pixel.y&3],-rank[pixel.x&3]);
}
inline uint sheet_id(thread const Ctx &c,HitG h){
    if(!h.hit)return 0u;
    TriG tri=c.tris[h.tri];
    // Keep a triangle split on a plane invisible to the estimator.
    return 1u+hash_combine(tri.obj,tri.mat);
}
struct OpticalFace { uint plane,tri; float distance; packed_float3 shading; };
kernel void transport_visibility(primitive_acceleration_structure accel [[buffer(0)]],
                   constant Params &P [[buffer(1)]],
                   device const TriG *tris [[buffer(2)]],
                   device const TriV *triv [[buffer(3)]],
                   device const MatG *mats [[buffer(4)]],
                   device const uint *prim_to_tri [[buffer(18)]],
                   primitive_acceleration_structure taccel [[buffer(19)]],
                   device const uint *pixels [[buffer(23),function_constant(FC_HAS_TEXTURE)]],
                   device const ImageDescG *images [[buffer(24),function_constant(FC_HAS_TEXTURE)]],
                   device const TexMatG *texmats [[buffer(25),function_constant(FC_HAS_TEXTURE)]],
                   device const TexTriG *uvs [[buffer(26),function_constant(FC_HAS_TEXTURE)]],
                   device const TexSceneG *texscene [[buffer(27),function_constant(FC_HAS_TEXTURE)]],
                   device uint *grid [[buffer(20)]],
                   device uchar4 *angles [[buffer(29)]],
                   device OpticalFace *faces [[buffer(13)]],
                   uint2 gid [[thread_position_in_grid]]) {
    Ctx c;
    c.P=&P; c.tris=tris; c.triv=triv; c.mats=mats; c.prim_to_tri=prim_to_tri;
    if(FC_HAS_TEXTURE){c.pixels=pixels;c.images=images;c.texmats=texmats;c.uvs=uvs;c.texscene=texscene;}
    Accels A;
    A.opaque=accel; A.transp=taccel;
    uint2 pixel=film_px(P,gid);
    float3 d=film_beam(P,probe_location(int2(pixel),P.guide_mode)/film_size(P));
    HitG first=closest_hit_hw(A,c,P.eye.xyz,d);
    uint id=sheet_id(c,first);
    if(P.right1.w>0.f && all((pixel&3u)==uint2(2u))){
        // Fix the light and closure dimensions to a reference film lattice,
        // but retain an independent jitter for the current camera ray.
        uint2 p=pixel/4u;
        float3 v=first.hit?(P.eye.xyz-P.eye1.xyz)+first.t*d:d;
        float z=dot(v,P.fwd1.xyz);
        float2 pos=float2(p);
        if(z>1.e-6f){
            float2 a=float2(dot(v,P.right1.xyz)/P.right1.w,-dot(v,P.up1.xyz)/P.up1.w);
            pos=(.5f+.5f*a/z)*film_size(P)*.25f;
        }
        uint2 tile=as_type<uint2>(int2(floor(clamp(pos,-1.e7f,1.e7f))));
        uint key=hash_combine(tile.x,tile.y);
        if(P.fwd1.w>0.f){
            uint width=255u;
            if(first.hit){
                TriV tri=triv[first.tri];
                float3 e=tri.e1.xyz,f=tri.e2.xyz;
                float longest=max(max(length(e),length(f)),length(e-f));
                float footprint=first.t*8.f*P.half_w/float(P.film_w);
                float span=abs(dot(cross(e,f),d))/max(longest*footprint,1.e-12f);
                width=uint(clamp(span,0.f,255.f));
            }
            key=(key&0xffffffu)|(width<<24u);
        }
        ((device uint*)faces)[p.y*(P.film_w/4u)+p.x]=key;
    }
    if((P.guide_mode&0x80000000u) && all((pixel&3u)==uint2(2u))){
        // Pixels across the shortest projected altitude. One cheap estimate
        // for all strata; it depends on the view, not on a scene identifier.
        float span=255.f;
        if(first.hit){
            TriV tri=triv[first.tri];
            float3 e=tri.e1.xyz,f=tri.e2.xyz;
            float longest=max(max(length(e),length(f)),length(e-f));
            float footprint=first.t*8.f*P.half_w/float(P.film_w);
            span=abs(dot(cross(e,f),d))/max(longest*footprint,1.e-12f);
        }
        ((device uchar*)faces)[(pixel.y/4u)*(P.film_w/4u)+pixel.x/4u]=uchar(clamp(span,0.f,255.f));
    }
    OpticalFace face={0u,0u,0.f,packed_float3(0.f)};
    bool polished=false;
    uchar4 cone=uchar4(127,127,127,255);
    if(first.hit && !(P.guide_mode&2048u)){
        TriG g=tris[first.tri];
        device const MatG &m=mats[g.mat];
        float rough=m.base.w;
        if(FC_HAS_TEXTURE) {
            TexMatG tm=texmats[g.mat];
            if(tm.ids1.w&1u)rough*=sample_map(c,tm.ids0.y,first.tri,first.u,first.v).y;
        }
        // Only odd/odd sites (or the low clamped border) supply a
        // cone at 4x4. Always trace the complete polished visibility grid.
        bool needs_cone=P.fwd1.w<1.5f || all(((pixel&1u)!=0u) | (pixel==0u));
        if(rough<=GUIDE_ROUGHNESS || ((P.guide_mode&32768u) && needs_cone && rough<.7f)){
            float3 wi=-d, ng=dot(g.gn.xyz,wi)>0.f?g.gn.xyz:-g.gn.xyz;
            float3 n=safe_normalize((1.f-first.u-first.v)*float3(g.n0.xyz)
                     +first.u*float3(g.n1.xyz)+first.v*float3(g.n2.xyz));
            float3 base=m.base.xyz,emission=m.emis.xyz;
            float metal=m.p1.x;
            bool unlit=false;
            rough=m.base.w;
            if(FC_HAS_TEXTURE)sample_surface(c,first.tri,first.u,first.v,base,rough,metal,emission,n,unlit);
            n=ensure_valid_specular_reflection(ng,wi,dot(wi,n)>=0.f?n:-n);
            float3 r=reflect(d,n);
            if(rough<=GUIDE_ROUGHNESS){
                float3 point=P.eye.xyz+first.t*d;
                HitG other=closest_hit_hw(A,c,offset_ray(point,ng),r);
                if((P.guide_mode&67108864u) && m.p1.z<=WEIGHT_CUTOFF &&
                   dot(n,safe_normalize(ng))>((P.guide_mode&1073741824u)?.995f:.999999f)) {
                    face.shading=packed_float3(n);
                    face.plane=first.tri+1u;
                    face.tri=other.hit?other.tri+1u:0u;
                    face.distance=other.hit?first.t+other.t:65000.f;
                }
                id=hash_combine(id,sheet_id(c,other));
                if((P.guide_mode&268435456u) && other.hit){
                    TriG t=tris[other.tri];
                    device const MatG &mat=mats[t.mat];
                    float3 sn=safe_normalize((1.f-other.u-other.v)*float3(t.n0.xyz)
                                      +other.u*float3(t.n1.xyz)+other.v*float3(t.n2.xyz));
                    float3 al=mat.base.xyz,le=mat.emis.xyz;
                    float w=mat.base.w,metallic=mat.p1.x;
                    bool flat=false;
                    if(FC_HAS_TEXTURE)sample_surface(c,other.tri,other.u,other.v,al,w,metallic,le,sn,flat);
                    if(w<=GUIDE_ROUGHNESS && mat.p1.z<=WEIGHT_CUTOFF){
                        float3 point2=offset_ray(point,ng)+other.t*r;
                        float3 normal2=dot(r,t.gn.xyz)<0.f?t.gn.xyz:-t.gn.xyz;
                        sn=ensure_valid_specular_reflection(normal2,-r,dot(-r,sn)>0.f?sn:-sn);
                        HitG tail=closest_hit_hw(A,c,offset_ray(point2,normal2),reflect(r,sn));
                        id=hash_combine(id,sheet_id(c,tail));
                    }
                }
                polished=true;
            }else if(metal>.3f || rough<.35f){
                // Direction in [-1,1], and the width of the GGX lobe.
                cone=uchar4(uchar3(clamp(127.5f*(r+1.f)+.5f,0.f,255.f)),
                            uchar(clamp(255.f*rough*rough+.5f,1.f,254.f)));
            }
        }
    }
    if(P.guide_mode&8192u)id=(id&0x7fffffffu)|(uint(polished)<<31u);
    if(P.guide_mode&67108864u)faces[pixel.y*P.film_w+pixel.x]=face;
    grid[pixel.y*P.film_w+pixel.x]=id;
    if(P.guide_mode&32768u)angles[pixel.y*P.film_w+pixel.x]=cone;
}

// Split a half pixel (4 spp) or quadrant (8 spp) into a central sheet and
// the complement. Draw a representative from each conditional distribution.
// Each nontrivial layer gets a representative. Equal IDs use the native sampler.
struct Layers {
    float2 pos[3];
    float fraction;
    uint alternate;
    float second;
    bool sharp;
};
inline Layers optical_layers(constant Params &P,constant FootprintFilter &F,
        device const uint *grid,uint2 px,uint lane,uint salt,bool count_only,
        uint alt=0u,float assigned=0.f) {
    bool pair=P.sample_count==1u && !(P.guide_mode&8192u);
    uint side=lane&1u, row=pair?0u:(lane>>1u);
    int axis=int(F.cells), span=axis*3/2;
    int2 dims=int2(P.film_w,P.film_h)*(axis/2);
    int2 mid=int2(px)*axis+axis/2;
    int2 step=int2(side?1:-1,row?1:-1);
    int2 start=mid-int2(side?0:1,row?0:1);
    uint key=grid[start.y*dims.x+start.x];
    float other=0.f;
    Layers result;
    result.pos[0]=result.pos[1]=float2(0.f);
    result.fraction=1.f;
    result.second=assigned;
    result.alternate=alt;
    result.pos[2]=float2(0.f);
    float largest=0.f;
    result.sharp=(key>>31u)!=0u;
    for(int y=0;y<(pair?2*span:span);y++){
        int iy=pair?(y<span?y:2*span-1-y):y;
        int py=pair?mid.y+y-span:start.y+y*step.y;
        int scan=clamp(py,0,dims.y-1)*dims.x;
        float wy=F.mass[iy]*(pair?.5f:1.f);
        for(int x=0;x<span;x++){
            int dx=start.x+x*step.x;
            uint k=grid[scan+clamp(dx,0,dims.x-1)];
            float part=F.mass[x]*wy;
            if(k!=key){
                other+=part;
                if(count_only && part>largest){largest=part;result.alternate=k;}
            }
            if(part>.01f && (k>>31u))result.sharp=true;
        }
    }
    float epsilon=(P.guide_mode&8192u)?.004f:.0005f;
    if(other<epsilon||other>1.f-epsilon)return result;
    result.fraction=1.f-other;
    if(count_only){
        // The central endpoint, the strongest noncentral cell's endpoint,
        // and the remainder. Keep a third integral only where both of the
        // latter have nontrivial sensor mass. No competing colour history.
        if((P.guide_mode&134217728u) && result.sharp && other>.016f){
            float subset=0.f;
            for(int v=0;v<span;v++){
                int scan=clamp(start.y+v*step.y,0,dims.y-1)*dims.x;
                for(int u=0;u<span;u++){
                    int col=clamp(start.x+u*step.x,0,dims.x-1);
                    if(grid[scan+col]==result.alternate)subset+=F.mass[v]*F.mass[u];
                }
            }
            if(subset>.008f && other-subset>.008f)result.second=subset;
        }
        return result;
    }
    uint seed=hash_combine(px.y*P.film_w+px.x,hash_combine(P.seed,pair?side:lane));
    // Systematic resampling of each conditional CDF. A shared random phase
    // retains the marginal law of each draw. With several paths per layer,
    // avoid choosing the same tiny bright cell over and over.
    bool apportion=(P.guide_mode&4194304u)!=0u;
    if(salt && !apportion)seed=hash_combine(seed,salt);
    float2 u=float2(to_unit(hash_u32(seed)),to_unit(hash_u32(seed+1u)));
    if(apportion)u=fract(u+float(salt)/float(P.sample_count));
    float3 target=float3(float2(1.f-other,other)*u,-1.f);
    if(assigned>0.f){
        target.y=assigned*u.y;
        target.z=(other-assigned)*fract(to_unit(hash_u32(seed+2u))+float(salt)/float(P.sample_count));
    }
    for(int y=0;y<(pair?2*span:span);y++){
        int iy=pair?(y<span?y:2*span-1-y):y;
        int py=pair?mid.y+y-span:start.y+y*step.y;
        int scan=clamp(py,0,dims.y-1)*dims.x;
        float wy=F.mass[iy]*(pair?.5f:1.f);
        for(int x=0;x<span;x++){
            int dx=start.x+x*step.x;
            uint value=grid[scan+clamp(dx,0,dims.x-1)];
            uint region=value==key?0u:(assigned>0.f && value!=alt?2u:1u);
            if(target[region]<0.f)continue;
            result.pos[region]=probe_location(int2(dx,py),P.guide_mode)/float(axis);
            target[region]-=F.mass[x]*wy;
        }
    }
    return result;
}

// Signed area of a projected triangle clipped to the unit sensor cell.
// Integrate clamp(x,0,1) dy along each edge after y clipping. This is
// Green's theorem on the intersection, without per-thread polygon arrays.
inline float area_primitive(float x){
    float u=saturate(x);
    return .5f*u*u+max(0.f,x-1.f);
}
inline float clipped_edge(float2 a,float2 b){
    float lo=saturate(a.y),hi=saturate(b.y);
    if(lo==hi)return 0.f;
    float2 x=a.x+(float2(lo,hi)-a.y)*((b.x-a.x)/(b.y-a.y));
    float dx=x.y-x.x;
    float mean=abs(dx)<1.e-4f?saturate(.5f*(x.x+x.y)):
        (area_primitive(x.y)-area_primitive(x.x))/dx;
    return (hi-lo)*mean;
}
inline float2 unfold_vertex(constant Params &P,float3 v,float3 origin,float3 normal,
                          float2 cell,float2 size,thread bool &valid){
    float3 r=v-2.f*normal*dot(normal,v-origin)-P.eye.xyz;
    float z=dot(r,P.fwd.xyz);
    if(z<=1.e-4f){valid=false;return float2(0);}
    float2 screen=float2(dot(r,P.right.xyz)/P.half_w,-dot(r,P.up.xyz)/P.half_h);
    return (.5f+.5f*screen/z)*size-cell;
}
inline float orient2d(float2 a,float2 b,float2 q){
    float2 u=b-a,v=q-a;
    return u.x*v.y-u.y*v.x;
}
inline bool interior(float2 a,float2 b,float2 c,float2 q){
    float3 e=float3(orient2d(a,b,q),orient2d(b,c,q),orient2d(c,a,q));
    return all(e>=0.f)||all(e<=0.f);
}
// Only one planar reflector, one near silhouette, one adjacent background.
// No change of light paths, sampler seeds, bins, or reference data.
inline float clip_mass(constant Params &P,constant FootprintFilter &F,
        device const TriG *tris,device const TriV *triv,device const OpticalFace *faces,
        device const uint *grid,device atomic_uint *counts,uint2 xy,float original){
    int2 dims=int2(P.film_w,P.film_h)*int(F.cells/2u);
    int2 mid=int2(xy/2u)*int(F.cells)+int(F.cells/2u);
    int2 step=2*int2(xy%2u)-1;
    int2 start=mid+(step-1)/2;
    uint key=grid[start.y*dims.x+start.x];
    float diff=0.f;
    bool witness=(hash_u32(xy.y*P.film_w+xy.x)&127u)==0u;
    uint intersections=0u;
    for(int iy=0;iy<9;iy++)for(int ix=0;ix<9;ix++){
        float mass=F.mass[ix]*F.mass[iy];
        if(mass<.0001f)continue;
        int2 uv=start+step*int2(ix,iy);
        if(any(uv<1)||any(uv+1>=dims))continue;
        int id=uv.y*dims.x+uv.x;
        uint own=grid[id];
        if(witness)atomic_fetch_add_explicit(counts+104,1u,memory_order_relaxed);
        if(!(own>>31u))continue;
        if(witness)atomic_fetch_add_explicit(counts+105,1u,memory_order_relaxed);
        int other=-1;
        bool unsupported=false;
        for(int k=0;k<4;k++){
            int peer=id+(k==0?-1:k==1?1:k==2?-dims.x:dims.x);
            if(grid[peer]==own)continue;
            if(other>=0 && grid[peer]!=grid[other])unsupported=true;
            other=peer;
        }
        if(unsupported||other<0||(own!=key && grid[other]!=key))continue;
        if(witness)atomic_fetch_add_explicit(counts+106,1u,memory_order_relaxed);
        OpticalFace l=faces[id],r=faces[other];
        if(witness && l.plane && r.plane)atomic_fetch_add_explicit(counts+112,1u,memory_order_relaxed);
        if(witness && l.plane && l.plane==r.plane)atomic_fetch_add_explicit(counts+113,1u,memory_order_relaxed);
        if(!l.plane||l.plane!=r.plane||abs(l.distance-r.distance)<.001f*min(l.distance,r.distance))continue;
        if(witness)atomic_fetch_add_explicit(counts+107,1u,memory_order_relaxed);
        bool front=l.distance<r.distance;
        uint object=front?l.tri:r.tri;
        if(!object)continue;
        if(witness)atomic_fetch_add_explicit(counts+108,1u,memory_order_relaxed);
        uint t=l.plane-1u;
        float3 normal=safe_normalize(tris[t].gn.xyz);
        float3 origin=triv[t].v0.xyz;
        TriV v=triv[object-1u];
        if(P.guide_mode&1073741824u) {
            // A planar receiver may have a nearly constant shading normal
            // displaced from its geometric normal by a baked texture.
            // Hold the reflected direction fixed around the current sample.
            // This is a local approximation, not a second global mirror.
            float3 nl=float3(l.shading),nr=float3(r.shading);
            if(length(nl-nr)>.00003f)continue;
            float3 beam=film_beam(P,probe_location(uv,P.guide_mode)/float2(dims));
            float den=dot(normal,beam);
            if(abs(den)<.0001f)continue;
            float rayT=dot(normal,origin-P.eye.xyz)/den;
            if(rayT<=0.f)continue;
            origin=P.eye.xyz+rayT*beam;
            v.v0.xyz-=offset_ray(origin,den>0.f?-normal:normal)-origin;
            normal=nl;
        }
        bool valid=true;
        float2 cell=float2(uv),size=float2(dims);
        float2 a=unfold_vertex(P,v.v0.xyz,origin,normal,cell,size,valid);
        float2 b=unfold_vertex(P,v.v0.xyz+v.e1.xyz,origin,normal,cell,size,valid);
        float2 c=unfold_vertex(P,v.v0.xyz+v.e2.xyz,origin,normal,cell,size,valid);
        if(!valid)continue;
        if(witness)atomic_fetch_add_explicit(counts+109,1u,memory_order_relaxed);
        int2 pos=int2(other%dims.x,other/dims.x);
        if(interior(a,b,c,probe_location(uv,P.guide_mode)-cell)!=front ||
           interior(a,b,c,probe_location(pos,P.guide_mode)-cell)==front)continue;
        if(witness)atomic_fetch_add_explicit(counts+110,1u,memory_order_relaxed);
        float clipped=saturate(abs(clipped_edge(a,b)+clipped_edge(b,c)+clipped_edge(c,a)));
        if(!isfinite(clipped)||clipped<=1.e-5f||clipped>=.99999f)continue;
        if(witness)atomic_fetch_add_explicit(counts+111,1u,memory_order_relaxed);
        float exchanged=front?1.f-clipped:clipped;
        diff+=(own==key?-1.f:1.f)*exchanged*mass;
        intersections++;
        // A small, geometry-only witness set for a second, independent
        // polygon implementation in the offline audit. Never feeds back.
        if((hash_u32(uint(id))&7u)==0u){
            uint k=atomic_fetch_add_explicit(counts+6,1u,memory_order_relaxed);
            if(k<12u) {
                float data[8]={a.x,a.y,b.x,b.y,c.x,c.y,clipped,float(front)};
                for(uint i=0;i<8;i++)atomic_store_explicit(counts+8+8*k+i,as_type<uint>(data[i]),memory_order_relaxed);
            }
        }
    }
    float value=clamp(original+diff,.004f,.996f);
    if(intersections){
        atomic_fetch_add_explicit(counts+4,1u,memory_order_relaxed);
        atomic_fetch_add_explicit(counts+5,uint(abs(value-original)*128.f+.5f),memory_order_relaxed);
    }
    return value;
}

// At most three entries per quadrant. The queues contain disjoint light-path
// integrals, not correction pixels. Binning equal path counts avoids making
// each SIMD group wait for the longest specular chain.
kernel void transport_bins(constant Params &P [[buffer(1)]],
        device PathPacket *ring [[buffer(14)]],
        device const TriG *tris [[buffer(2)]],device const TriV *triv [[buffer(3)]],
        device const OpticalFace *faces [[buffer(13)]],
        device const uint *grid [[buffer(20)]],constant FootprintFilter &F [[buffer(21)]],
        device uint *jobs [[buffer(22)]],device atomic_uint *counts [[buffer(28)]],
        device const uchar4 *angles [[buffer(29)]],
        uint2 gid [[thread_position_in_grid]]){
    uint2 xy=film_px(P,gid);
    uint n=P.film_w*P.film_h;
    uint sid=(xy.x&1u)+2u*(xy.y&1u);
    uint id=xy.y*P.film_w+xy.x;
    if(F.reserved==99u) {
        // Protected regions were classified when this slot entered the
        // ring. Rebuild only their task list, without retaining past jobs.
        if(ring[id].normal.w== -4.h) {
            uint q=atomic_fetch_add_explicit(counts+2,1u,memory_order_relaxed);
            jobs[4u*n+q]=id;
        }
        return;
    }
    Layers l=optical_layers(P,F,grid,xy/2u,sid,0u,true);
    bool mixed=l.fraction<1.f;
    bool sharp=l.sharp;
    if((P.guide_mode&67108864u)&&mixed){
        float clipped=sharp?clip_mass(P,F,tris,triv,faces,grid,counts,xy,l.fraction):l.fraction;
        jobs[7u*n+id]=as_type<uint>(clipped);
    }
    uint bin=uint(sharp)+uint(mixed);
    if(P.guide_mode&32768u){
        // Difference of reflected directions across one pixel, relative
        // to the width of the microfacet distribution. No image gradients.
        uint step=F.cells/2u;
        uint2 dim=uint2(P.film_w,P.film_h)*step;
        uint2 uv=xy*step+step/2u;
        uchar4 central=angles[uv.y*dim.x+uv.x];
        if(central.w<255u){
            float radius=max(float(central.w)/255.f,.012f);
            float spread=0.f;
            for(uint k=0;k<4;k++){
                int2 delta=k<2u?int2(k?1:-1,0):int2(0,k==2u?1:-1);
                uint2 t=uint2(clamp(int2(uv)+delta*int(step),0,int2(dim)-1));
                uchar4 neighbour=angles[t.y*dim.x+t.x];
                if(neighbour.w<255u)spread=max(spread,length(float3(central.xyz)-float3(neighbour.xyz))/127.5f);
                else spread=max(spread,radius);
            }
            float ratio=spread/radius;
            bool wide=(P.guide_mode&131072u)!=0u;
            bool second=ratio>.12f || radius<(wide?.025f:.075f);
            bool third=ratio>.8f || (mixed && ratio>.12f);
            bin=max(bin,third?2u:uint(second));
        }
    }
    if(F.reserved>=20u && F.reserved<=27u){
        // All four quadrants make the same decision. Probe IDs contain the
        // first object/material plus a reflected endpoint for polished hits.
        uint2 center=xy/2u*F.cells+F.cells/2u;
        uint2 shape=uint2(P.film_w,P.film_h)*(F.cells/2u);
        uint key=grid[center.y*shape.x+center.x];
        bool risk=false;
        int radius=F.reserved==23u?2:(F.reserved==27u?5:(F.reserved>=24u?4:3));
        for(int v=-radius;v<radius;v++)for(int u=-radius;u<radius;u++){
            uint2 pt=uint2(clamp(int2(center)+int2(u,v),0,int2(shape)-1));
            uint other=grid[pt.y*shape.x+pt.x];
            risk|=key!=other;
        }
        if(risk){
            uint q=atomic_fetch_add_explicit(counts+2,1u,memory_order_relaxed);
            jobs[4u*n+q]=id;
            // No past or future frame may borrow one of these samples.
            PathPacket nullp={half4(0),half4(0),half4(0),half4(0,0,0,-4),half4(0,0,0,-1)};
            ring[id]=nullp;
            return;
        }
        // With a protected contour the remaining noise can be spatially
        // broad. Use a second stratum even on diffuse surfaces in this ablation.
        bin=F.reserved==26u?1u:min(bin,1u);
    }
    if(F.reserved>=13u && F.reserved<=15u && !mixed && !sharp){
        if(F.reserved==13u && bin==1u && (sid==0u || sid==3u))bin=0u;
        if(F.reserved==14u && bin==1u && (sid!=0u))bin=0u;
        if(F.reserved==15u && bin==1u && ((xy.x^xy.y^P.seed)&1u))bin=0u;
    }
    if((F.reserved==17u || F.reserved==32u) && !sharp && !mixed && bin==1u){
        if(F.reserved==17u || ((xy.x^xy.y^P.seed)&1u))bin=0u;
    }
    if(!mixed && !sharp && bin==1u){
        if(F.reserved==42u || ((F.reserved==43u || F.reserved==29u) && ((xy.x^xy.y^P.seed)&1u)))bin=0u;
    }
    // On a broad, uninterrupted footprint a single full-filter sample
    // represents the pixel. Never rotate it among four off-centre sites:
    // the ray used for reprojection must also be the pixel-centre ray.
    bool single_site=false;
    if(F.reserved>=53u && !mixed && !sharp && (bin<2u || F.reserved>=66u)){
        uint2 p=xy/2u;
        uint extent=((device const uint*)faces)[p.y*(P.film_w/2u)+p.x]>>24u;
        uint pitch=P.film_w*2u;
        uint origin=p.y*4u*pitch+p.x*4u;
        uint key=grid[origin];
        bool edge=key!=grid[origin+3u] || key!=grid[origin+3u*pitch] || key!=grid[origin+3u*pitch+3u];
        uint threshold=F.reserved==53u?32u:(F.reserved==54u?64u:(F.reserved==55u?128u:16u));
        if(F.reserved>=60u)threshold=(F.reserved==62u || F.reserved>=66u)?16u:32u;
        bool broad=!edge && extent>=threshold;
        uint phase=(xy.x^xy.y^P.seed)&1u;
        if(F.reserved>=60u){
            // Preserve two strata when the lobe changes rapidly. The full
            // width and four corner IDs are shared by the four decisions.
            if(F.reserved>=71u){
                // Four-corner disagreement always keeps full coverage.
                uint angular=bin;
                if(!edge && bin==1u)bin=0u;
                bool reduce=F.reserved==72u || F.reserved==74u || F.reserved==76u || F.reserved==77u || F.reserved==85u;
                // Leave 7 of 8 angular extras, stagger the omission over
                // independent cells of the reference film and over time.
                if(F.reserved==84u){
                    uint key24=((device const uint*)faces)[p.y*(P.film_w/2u)+p.x];
                    reduce=((P.sample_group>>2u)^key24)&1u;
                }
                if(!edge && angular==2u && reduce && phase && (sid&1u)==(P.sample_group>>1u&1u))bin=0u;
                if(angular==2u)broad=false;
                bool diagonal=F.reserved==73u || F.reserved==74u || F.reserved==76u ||
                              (F.reserved==86u && (P.sample_group&2u));
                if(!edge && !broad && angular<2u && extent>=4u && diagonal && phase){
                    PathPacket hole={half4(0),half4(0),half4(0),half4(0,0,0,-3),half4(0,0,0,-1)};
                    ring[id]=hole;
                    return;
                }
            }else if(F.reserved>=66u){
                // Preserve both paths on discontinuities. Only the extra
                // sample on a smooth but narrow angular lobe is optional.
                uint ratio_bin=bin;
                if(!edge && bin==1u && (F.reserved!=70u || phase))bin=0u;
                if(!edge && bin==2u && F.reserved!=70u && (phase || F.reserved==67u))bin=0u;
                if(ratio_bin==2u)broad=false;
            }
            single_site=broad && F.reserved!=65u && (F.reserved!=63u || extent>=64u);
            if(single_site && sid!=0u){
                PathPacket blank={half4(0),half4(0),half4(0),half4(0,0,0,-5),half4(0,0,0,-1)};
                ring[id]=blank;
                return;
            }
            if((F.reserved==61u || F.reserved==62u || F.reserved==65u) && !edge)bin=0u;
            if(F.reserved==64u && phase && !edge)bin=0u;
        }
        if(broad && phase && !single_site && (F.reserved!=57u || bin==0u)){
            PathPacket blank={half4(0),half4(0),half4(0),half4(0,0,0,-3),half4(0,0,0,-1)};
            ring[id]=blank;
            return;
        }
        if(broad || F.reserved==56u || (F.reserved==57u && phase))bin=0u;
    }
    if(F.reserved>=34u && F.reserved<=38u && !mixed && !sharp){
        uint2 p=xy/2u;
        uint span=((device const uchar*)faces)[p.y*(P.film_w/2u)+p.x];
        uint pitch=P.film_w*2u;
        uint origin=p.y*4u*pitch+p.x*4u;
        uint key=grid[origin];
        bool edge=key!=grid[origin+3u] || key!=grid[origin+3u*pitch] || key!=grid[origin+3u*pitch+3u];
        // Wide planes have enough support to make a quarter-rate lattice
        // useful. The dense and coarse sets always share one stratum.
        uint turn=P.seed&3u;
        uint strata=4u;
        if(!edge){
            uint detail=F.reserved==34u?8u:(F.reserved==35u?16u:32u);
            if(span>=detail && bin!=2u)strata=2u;
            if(span>=detail*2u && bin<2u && F.reserved!=37u)strata=1u;
            if(F.reserved==36u && span>=16u)strata=bin==2u?2u:1u;
        }
        if(strata<4u){
            if(sid!=turn && (strata==1u || (sid^turn)!=3u)){
                PathPacket blank={half4(0),half4(0),half4(0),half4(0,0,0,-3),half4(0,0,0,-1)};
                ring[id]=blank;
                return;
            }
            bin=0u;
        }
    }
    // Sample opposing sensor quadrants on alternating frames. A discontinuity
    // in primary IDs keeps the whole pixel, including any mixed quadrant.
    bool thinner=F.reserved==19u || F.reserved==30u || F.reserved==31u || F.reserved==33u || F.reserved==40u || F.reserved==41u;
    if(((F.reserved>=3u && F.reserved<=12u) || thinner) && !mixed){
        uint2 origin=xy/2u*F.cells+F.cells/2u-1u;
        uint pitch=P.film_w*(F.cells/2u);
        uint index=origin.y*pitch+origin.x;
        uint key=grid[index];
        bool edge=key!=grid[index+1u] || key!=grid[index+pitch] || key!=grid[index+pitch+1u];
        bool keep=edge || (sharp && F.reserved!=6u);
        if(thinner){
            if(F.reserved==19u || F.reserved==31u || F.reserved==41u)keep|=bin==2u;
            if(F.reserved==33u)keep|=bin!=0u;
            if(!keep && F.reserved!=31u)bin=0u;
        }else if(F.reserved>=7u){
            // Separate a low-cost single sample from a doubled, narrow-lobe sample.
            if(F.reserved==7u){keep=true;bin=0;}
            else if(F.reserved==8u){keep=true;if(bin<2u && !sharp && !edge)bin=0;}
            else if(F.reserved==10u){keep|=bin==2u;}
            else keep|=bin>0u;
        }
        if(!keep && ((xy.x^xy.y^P.seed)&1u)){
            // An invalid normal is a hole, distinct from a real black sample.
            PathPacket empty={half4(0),half4(0),half4(0),half4(0,0,0,-3),half4(0,0,0,-1)};
            ring[id]=empty;
            return;
        }
        if(!keep && (F.reserved==6u || (F.reserved==3u && bin<2u)))bin=0u;
        if(F.reserved==5u && !keep)bin=0u;
    }
    // For a weighted sum with comparable within-layer variances the
    // equal-cost optimum is proportional to coverage. Round each tier up
    // independently so that even a thin complement has at least one path.
    bool apportion=mixed && (P.guide_mode&4194304u);
    if(apportion)bin=min(bin,uint(l.fraction>.25f)+uint(l.fraction>.5f));
    bool multi=(P.guide_mode&134217728u)!=0u;
    bool three=l.second>0.f;
    uint capacity=multi?3u:2u;
    // Keep adjacent jobs in a SIMD group in the same spatial order.
    // Every active lane participates in the three scans, regardless of bin.
    // The returned block of indices is disjoint from all complements.
    uint a=0u;
    if(F.reserved>=83u){
        for(uint batch=0u;batch<3u;batch++){
            uint add=uint(bin==batch);
            uint idx=simd_prefix_exclusive_sum(add);
            uint total=simd_sum(add), offset=0u;
            if(simd_is_first() && total>0u)
                offset=atomic_fetch_add_explicit(counts+batch,total,memory_order_relaxed);
            offset=simd_broadcast_first(offset);
            if(add)a=offset+idx;
        }
    }else{
        a=atomic_fetch_add_explicit(counts+bin,1u,memory_order_relaxed);
    }
    jobs[bin*capacity*n+a]=id|(single_site?0x20000000u:0u);
    if(P.guide_mode&33554432u) {
        uint secondary=mixed?1u+atomic_fetch_add_explicit(counts+3,1u+uint(three),memory_order_relaxed):0u;
        jobs[3u*capacity*n+id]=secondary|(uint(three)<<31u);
        if(three){
            jobs[10u*n+id]=l.alternate;
            jobs[11u*n+id]=as_type<uint>(l.second);
            atomic_fetch_add_explicit(counts+114,1u,memory_order_relaxed);
        }
    }
    if(mixed){
        uint k=(sharp && F.reserved<20u)?2u:1u;
        if(apportion)k=min(k,uint(l.fraction<.75f)+uint(l.fraction<.5f));
        uint b=atomic_fetch_add_explicit(counts+k,1u,memory_order_relaxed);
        jobs[k*capacity*n+b]=id|0x80000000u;
        if(three){
            uint bin3=uint(1.f-l.fraction-l.second>.25f);
            uint offset=atomic_fetch_add_explicit(counts+bin3,1u,memory_order_relaxed);
            jobs[bin3*capacity*n+offset]=id|0x40000000u;
        }
    }
}

kernel void transport_paths(primitive_acceleration_structure accel [[buffer(0)]],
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
                   device const uint *pixels [[buffer(23),function_constant(FC_HAS_TEXTURE)]],
                   device const ImageDescG *images [[buffer(24),function_constant(FC_HAS_TEXTURE)]],
                   device const TexMatG *texmats [[buffer(25),function_constant(FC_HAS_TEXTURE)]],
                   device const TexTriG *uvs [[buffer(26),function_constant(FC_HAS_TEXTURE)]],
                   device const TexSceneG *texscene [[buffer(27),function_constant(FC_HAS_TEXTURE)]],
                   device const uint *partners [[buffer(30)]],
                   device const uint *grid [[buffer(20)]],
                   constant FootprintFilter &F [[buffer(21)]],
                   device uint *jobs [[buffer(22)]],
                   device PathPacket *packets [[buffer(14)]],
                   device uint *tail [[buffer(28)]],
                   device const uint *keys [[buffer(29)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height) return;
    Ctx c;
    c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv; c.lights = lights;
    c.sel_cdf = sel_cdf; c.sel_pdf = sel_pdf; c.meshl = meshl; c.mesh_alias = mesh_alias; c.tri_to_mesh = tri_to_mesh;
    c.env_px = env_px; c.env_alias = env_alias; c.tab = tab; c.sobol = sobol_t; c.ftab = ftab;
    c.prim_to_tri = prim_to_tri;
    c.partners = partners;
    if(FC_HAS_TEXTURE){c.pixels=pixels;c.images=images;c.texmats=texmats;c.uvs=uvs;c.texscene=texscene;}
    Accels A;
    A.opaque = accel; A.transp = taccel;

    uint2 xy=film_px(P,gid);
    // A separate post-capture dispatch traces an independent Sobol net
    // through the native Blackman-Harris filter at 1/64 of the sensors.
    if(F.reserved==2u){
        uint2 block=xy/16u, px=block*8u+uint2(3u,5u);
        uint k=(xy.y&15u)*16u+(xy.x&15u);
        Sampler s=sampler_new(px.x,px.y,P.seed^0x93c819a1u,k);
        float4 a=next4(s,sobol_t);
        float2 offset=float2(filter_offset(ftab,P,a.x),filter_offset(ftab,P,a.y));
        float3 d=film_beam(P,(float2(px)+.5f+offset)/(.5f*film_size(P)));
        PathState st;
        path_init(st,P,P.eye.xyz,d,d);
        while(path_step(A,c,st,s)){}
        uint obs=block.y*(P.film_w/16u)+block.x;
        uint j=12u*P.film_w*P.film_h+2u*(304u*obs+k);
        jobs[j]=st.guide_tag;
        jobs[j+1]=as_type<uint>(dot(st.L,float3(.2126f,.7152f,.0722f)));
        return;
    }
    bool separate=(P.guide_mode&8192u)!=0u;
    bool single_site=false;
    uint extra=0u,alt=0u;
    bool multi=(P.guide_mode&134217728u)!=0u;
    float assigned=0.f;
    if(separate){
        uint job=jobs[P.sample_start+gid.y*P.width+gid.x];
        extra=(job>>31u)?1u:((job>>30u)?2u:0u);
        // The 2x sensor is limited to 2^24 sites. Bit 29 is independent of
        // both endpoint flags, which occupy the two high bits.
        single_site=(job&0x20000000u)!=0u;
        uint index=job&0x1fffffffu;
        if(multi){
            uint size=P.film_w*P.film_h;
            if(jobs[9u*size+index]>>31u){
                alt=jobs[10u*size+index];
                assigned=as_type<float>(jobs[11u*size+index]);
            }
        }
        xy=uint2(index%P.film_w,index/P.film_w);
    }
    float2 uv=(float2(xy)+.5f)/film_size(P);
    float3 eye=P.eye.xyz;
    float3 d=safe_normalize(P.fwd.xyz+P.right.xyz*((2.f*uv.x-1.f)*P.half_w)
                                   +P.up.xyz*((1.f-2.f*uv.y)*P.half_h));
    float3 surface=0.f,secondary=0.f,alb=0.f,nrm=0.f;
    float depth=65000.f, range=65000.f,rough=1.f;
    float3 n=0.f;
    uint material=0u;
    bool glass=false, follow=false;
    uint2 native=xy/2u;
    uint stratum=(xy.x&1u)+2u*(xy.y&1u);
    if(F.reserved>=20u && F.reserved<=27u && P.sample_count>=16u){
        // Deterministic current-frame Sobol paths with the production film
        // filter. Partition by index, without conditioning on a grid cell.
        for(uint k=0;k<P.sample_count;k++){
            Sampler s=sampler_new(native.x,native.y,P.seed,k*4u+stratum);
            float4 uc=next4(s,sobol_t);
            float2 delta=float2(filter_offset(ftab,P,uc.x),filter_offset(ftab,P,uc.y));
            float3 dir=film_beam(P,(float2(native)+.5f+delta)/(.5f*film_size(P)));
            PathState st;
            path_init(st,P,eye,dir,dir);
            while(path_step(A,c,st,s)){}
            surface+=st.L;alb+=st.albedo;nrm+=st.normal;
        }
        float norm=1.f/float(P.sample_count);
        PathPacket exact={half4(path_rgb(surface*norm),0.h),half4(0),half4(path_rgb(alb*norm),0.h),
                          half4(path_rgb(nrm*norm),-4.h),half4(0,0,0,-1)};
        packets[xy.y*P.film_w+xy.x]=exact;
        return;
    }
    bool sensor=(P.guide_mode&16u)!=0u;
    float2 native_size=.5f*film_size(P);
    bool cells=P.guide_mode&1024u;
    Layers layers;
    layers.fraction=1.f;
    bool economic=(F.reserved>=16u && F.reserved<=19u)||F.reserved>=28u;
    bool symmetric=(F.reserved>=17u && F.reserved<=19u) || (F.reserved>=30u && F.reserved<=33u);
    // The classifier has already determined that a zero-offset cell is
    // single-layer. Consulting its job word avoids a second footprint scan.
    if(cells && (!economic || jobs[6u*P.film_w*P.film_h+xy.y*P.film_w+xy.x]!=0u))
        layers=optical_layers(P,F,grid,native,stratum,0u,false,alt,assigned);
    bool mixed=layers.fraction<1.f;
    float amplitude=1.f;
    uint guide_tag=0u;
    bool one_endpoint=true;
    bool join=(P.guide_mode&262144u)!=0u;
    bool control=(P.guide_mode&524288u)!=0u;
    for(uint k=0;k<P.sample_count;k++){
        Sampler s=sampler_new(xy.x,xy.y,P.seed,k);
        float4 uc=next4(s,sobol_t);
        if(single_site){
            if((F.reserved>=68u && F.reserved<=70u) || F.reserved>=75u){
                // Accumulate the sensor dimensions in the same world grid
                // as the light dimensions, retaining the complete filter.
                uint key=keys[native.y*(P.film_w/2u)+native.x]&0xffffffu;
                Sampler camera_s=sampler_new(key,0u,0xdad54315u,P.sample_group);
                uc=next4(camera_s,sobol_t);
            }
            float2 offset=float2(filter_offset(ftab,P,uc.x),filter_offset(ftab,P,uc.y));
            d=film_beam(P,(float2(native)+.5f+offset)/native_size);
        }else if(symmetric && !mixed){
            // Consecutive Sobol indices on each diagonal. A random variable
            // and its antithetic copy have zero first moment as a pair.
            uint side=stratum&1u;
            uint which=(stratum^(stratum>>1u)^P.seed)&1u;
            uint si=4u*k+2u*which+side;
            s=sampler_new(native.x,native.y,P.seed,si);
            uc=next4(s,sobol_t);
            float2 signs=2.f*float2(side,stratum>>1u)-1.f;
            float2 displacement=.33517954f; // conditional mean of the half filter
            if(P.sample_count==2u){
                displacement=(k==0u)?float2(.08966f):float2(.58070f);
            }
            if(F.reserved==31u||F.reserved==32u){
                // Preserve the full sensor distribution, using the same
                // offset magnitudes for opposite quadrants.
                Sampler sensor_s=sampler_new(native.x,native.y,P.seed^0x967a4b1du,2u*k+which);
                float2 a=next4(sensor_s,sobol_t).xy;
                displacement=float2(filter_offset(ftab,P,.5f+.5f*a.x),filter_offset(ftab,P,.5f+.5f*a.y));
            }
            d=film_beam(P,(float2(native)+.5f+signs*displacement)/native_size);
        }else if(F.reserved>=75u && !mixed){
            // Conditional jitter from a direct half-filter draw instead of
            // searching a four-element net. Light dimensions are independent.
            float2 a=(float2(stratum&1u,stratum>>1u)+uc.xy)*.5f;
            float2 offset=float2(filter_offset(ftab,P,a.x),filter_offset(ftab,P,a.y));
            d=film_beam(P,(float2(native)+.5f+offset)/native_size);
        }else if(sensor) {
            // Sort each 4-sample native Sobol net into quadrants. The
            // original sample index travels with the camera ray, so the
            // path dimensions retain their digital stratification.
            for(uint j=0;j<4;j++){
                s=sampler_new(native.x,native.y,P.seed+extra*0x6d2b79f5u,k*4u+j);
                uc=next4(s,sobol_t);
                if((uint(uc.x>=.5f)+2u*uint(uc.y>=.5f))==stratum)break;
            }
            float2 offset=float2(filter_offset(ftab,P,uc.x),filter_offset(ftab,P,uc.y));
            float2 pos=(float2(native)+.5f+offset)/native_size;
            d=safe_normalize(P.fwd.xyz+P.right.xyz*((2.f*pos.x-1.f)*P.half_w)
                            +P.up.xyz*((1.f-2.f*pos.y)*P.half_h));
        }
        float weight=1.f;
        if(mixed && control)amplitude=.5f;
        if(mixed && !control) {
            if(separate && k>0u)layers=optical_layers(P,F,grid,native,stratum,k,false,alt,assigned);
            uint index=separate?extra:(P.sample_count==1u?stratum/2u:k);
            d=film_beam(P,layers.pos[index]/native_size);
            weight=2.f*(index==0u?layers.fraction:1.f-layers.fraction);
            if(separate) {
                amplitude=weight*.5f;
                if(assigned>0.f && extra)amplitude=extra==1u?assigned:1.f-layers.fraction-assigned;
                if(P.guide_mode&67108864u){
                    float fraction=as_type<float>(jobs[7u*P.film_w*P.film_h+xy.y*P.film_w+xy.x]);
                    amplitude=extra?1.f-fraction:fraction;
                }
                weight=1.f;
            }
            else if(P.sample_count==1u){amplitude=weight;weight=1.f;}
        }
        if(((F.reserved>=40u && F.reserved<=44u) || F.reserved>=53u) && !mixed) {
            uint clock=P.sample_group;
            uint key=keys[native.y*(P.film_w/2u)+native.x];
            uint pair=(stratum^(stratum>>1u)^P.seed)&1u;
            uint index=(F.reserved<=41u)?2u*clock+(stratum&1u):4u*clock+stratum;
            // Extra paths and the rarer off-diagonal samples have their
            // own scrambled sequences. Avoid counting a sample twice.
            uint domain=k*2u+(F.reserved<=41u?pair:0u);
            if(F.reserved>=53u){
                key&=0xffffffu;
                // New paths on a dense diagonal supplement the common pair.
                domain=2u*k+pair;
                index=2u*clock+(stratum&1u);
                if(single_site){domain=0u;index=clock;}
            }
            s=sampler_new(key,domain,0xdad54315u,index);
            s.group=1u;
        }
        PathState st;
        path_init(st,P,eye,d,d);
        bool split=false, classified=false;
        float3 primary=0.f;
        float transmitted=0.f;
        float3 prefix=0.f;
        float expand=1.f;
        bool allocated=false;
        while(path_step(A,c,st,s)){
            if(!classified && !st.camera_ray){
                classified=true;
                if(k==0u) follow=st.aov_open;
                primary=st.L;
                split=st.n_gloss>0u || st.n_trans>0u;
            }
            if(split && st.n_trans>0u && transmitted==0.f && st.n_diff>0u)
                transmitted=st.path_len;
            if(F.reserved>=89u && F.reserved<=94u && !allocated && !st.aov_open &&
               st.bounce>=(F.reserved>=92u?2u:3u)){
                // Instead of truncating all dim indirect paths, share
                // the continuation budget across a short coprime cycle.
                // All lanes agree on the phase. Scale the suffix, never
                // throughput, so path probabilities and clamping are intact.
                uint mode=(F.reserved-89u)%3u;
                uint period=mode==2u?5u:3u;
                uint live=mode==0u?2u:(mode==1u?1u:2u);
                if((2u*P.sample_group)%period>=live)break;
                allocated=true;
                prefix=st.L;
                expand=float(period)/float(live);
            }
        }
        if(allocated)st.L=prefix+(st.L-prefix)*expand;
        if(k==0u){
            guide_tag=st.guide_tag;
            n=st.surface_n; material=st.surface_id; rough=st.surface_rough;
            depth=st.surface_distance; range=depth; glass=st.dielectric;
            if(join && follow && !glass && guide_tag!=0u){
                range=max(depth,st.guide_distance);
            }else if((P.guide_mode&128u) || (follow && (P.guide_mode&64u))) {
                // A current-only chain needs no correspondence ray.
            } else if(follow && (P.guide_mode&256u)){
                // Unfold the complete specular chain. A planar mirror
                // preserves optical length but a lens generally does not.
                range=max(depth,st.guide_distance);
            } else if(glass){
                // Straight-through approximation for a thin pane.
                range=max(depth,transmitted);
            } else if(material && rough<.4f && !(economic && rough>=.001f && !follow)){
                // A finite GGX lobe uses directional agreement, not the
                // distance to a perfect-mirror hit. Avoid the discarded hit.
                float3 o=offset_ray(eye+depth*d,n);
                uint left=QUERY_LIMIT;
                HitG hit=beauty_hit(A,c,o,reflect(d,n),0xffffffffu,left);
                range=hit.hit ? min(depth+hit.t,65000.f) : 65000.f;
            }
        }
        if(F.reserved==1u && all((native&7u)==uint2(3u,5u))){
            uint obs=(native.y/8u)*(P.film_w/16u)+native.x/8u;
            uint j=12u*P.film_w*P.film_h+2u*(304u*obs+256u+12u*stratum+4u*extra+k);
            jobs[j]=st.guide_tag;
            // Negative is absent, zero (including an environment miss) is valid.
            jobs[j+1]=as_type<uint>(1.f+dot(st.L,float3(.2126f,.7152f,.0722f)));
        }
        if(join && follow){
            // Do not transfer a packet containing different guide surfaces.
            one_endpoint &= st.guide_tag==guide_tag && st.n_trans==0u;
            if(P.guide_mode&1048576u)
                one_endpoint &= abs(st.guide_distance-range)<.004f*max(range,1.e-5f);
        }
        if(split) {surface+=weight*primary; secondary+=weight*(st.L-primary);}
        else surface+=weight*st.L;
        alb+=weight*st.albedo; nrm+=weight*st.normal;
    }
    float inv=1.f/float(P.sample_count);
    if(join && follow){
        if(!one_endpoint || glass || guide_tag==0u)range=depth;
        else material=0x8000u|(hash_combine(material,guide_tag)&0x77ffu);
    }
    PathPacket out;
    out.surface=half4(path_rgb(surface*inv),half(depth));
    out.secondary=half4(path_rgb(secondary*inv),half(clamp(range,0.f,65000.f)));
    out.albedo=half4(path_rgb(alb*inv),as_type<half>(ushort(material)));
    // A still-open AOV is supplied by a later surface.
    out.normal=half4(path_rgb(nrm*inv),follow?-1.h:half(rough));
    if(mixed && !separate)out.normal.w=-2.h;
    // Coverage is at most one. A magnitude of two is an unambiguous
    // full-pixel sample marker, retaining the original transmission sign.
    if(single_site)amplitude=2.f;
    out.geometry=half4(half3(n),cells?half(glass?amplitude:-amplitude):(glass?1.h:0.h));
    uint index=xy.y*P.film_w+xy.x;
    uint plane=P.film_w*P.film_h;
    if(P.guide_mode&33554432u) {
        uint idx=jobs[(multi?9u:6u)*plane+index];
        if(extra){
            uint offset=idx&0x7fffffffu;
            if(offset) ((device PathPacket *)(tail+plane))[offset+extra-2u]=out;
        }else{
            tail[index]=idx;
            packets[index]=out;
        }
        return;
    }
    packets[index+extra*plane]=out;
    if(separate && !mixed && !extra)packets[index+plane].geometry.w=0.h;
}

// Fresh-prefix sampling for proven uniform opaque shutters. No new arguments
// on the tracing kernel: its existing continue-to-target mode skips the work.
// Clip the growing emitter footprint against each slab over a common t.
// Radius is per-axis and includes the entire rectangular emitter, not just
// a ray to its center. False positives conservatively cost fresh samples.
inline bool stable_overlap(float3 p, float3 d, float3 radius, float3 lo, float3 hi, float end) {
    float t0=0.f, t1=end;
    for(uint j=0; j<3; ++j) {
        float v=d[j]+radius[j], w=d[j]-radius[j];
        float a=lo[j]-p[j], b=hi[j]-p[j];
        if(v>0.f) t0=max(t0,a/v);
        else if(v<0.f) t1=min(t1,a/v);
        else if(a>0.f) return false;
        if(w>0.f) t1=min(t1,b/w);
        else if(w<0.f) t0=max(t0,b/w);
        else if(b<0.f) return false;
        if(t0>t1) return false;
    }
    return true;
}

inline bool stable_blocked(float3 pos, float halo, constant Params &P, constant Params &prev,
                           device const LightG *lights, constant float4 *boxes) {
    for(uint b=0; b<uint(boxes[0].x); ++b) {
        float3 lo=boxes[1+2*b].xyz-halo, hi=boxes[2+2*b].xyz+halo;
        if(stable_overlap(pos,P.eye.xyz-pos,float3(0.f),lo,hi,1.f) ||
           stable_overlap(pos,prev.eye.xyz-pos,float3(0.f),lo,hi,1.f)) return true;
        for(uint k=0; k<P.n_lights; ++k) {
            LightG l=lights[k];
            if(l.kind==2u) {
                if(l.a.w<=0.f) return true;
                float slope=sqrt(max(0.f,1.f-l.a.w*l.a.w))/l.a.w;
                if(stable_overlap(pos,l.a.xyz,float3(slope),lo,hi,FLT_MAX)) return true;
            } else {
                float3 radius=l.kind==0u ? .5f*(abs(l.b.xyz)*l.a.w+abs(l.c.xyz)*l.b.w) : float3(l.a.w);
                if(stable_overlap(pos,l.a.xyz-pos,radius,lo,hi,1.f)) return true;
            }
        }
    }
    return false;
}

kernel void stable_merge(device float4 *C [[buffer(0)]], device float4 *A [[buffer(1)]],
                         device float4 *N [[buffer(2)]], device const float4 *oldC [[buffer(3)]],
                         device const float4 *oldA [[buffer(4)]], device const float4 *oldN [[buffer(5)]],
                         device const LightG *lights [[buffer(6)]], device uchar *mark [[buffer(7)]],
                         constant Params &prev [[buffer(8)]], constant float4 *boxes [[buffer(9)]],
                         constant Params &P [[buffer(10)]], uint2 gid [[thread_position_in_grid]]) {
    uint i=gid.y*P.width+gid.x+P.replay_offset;
    uint2 pixel=film_px(P,gid*(1u+P.replay_stride_minus_one));
    const bool primary=P.replay_offset==0u;
    float fresh=float(P.sample_start);
    if(A[i].w!=fresh) return; // sentinel remains invalid, forcing a retry
    if(primary) mark[i]=0;
    float4 c=C[i]/fresh, a=A[i]/fresh, n=N[i]/fresh;
    // Mixed foreground/background, silhouettes and rough normals keep the full budget.
    if(!(n.w>0.f && n.w<64999.f && dot(n.xyz,n.xyz)>.997f)) return;
    float2 q=(float2(pixel)+.5f)/film_size(P)*2.f-1.f;
    float3 dir=normalize(P.fwd.xyz+P.right.xyz*(q.x*P.half_w)-P.up.xyz*(q.y*P.half_h));
    float3 pos=P.eye.xyz+dir*n.w, ray=pos-prev.eye.xyz;
    float footprint=max(n.w*P.pixel_spread,1e-6f);
    if(stable_blocked(pos,3.f*footprint,P,prev,lights,boxes)) {
        if(primary) mark[i]=2;
        return;
    }
    float z=dot(ray,prev.fwd.xyz);
    if(z<=0.f) return;
    float2 uv=float2(dot(ray,prev.right.xyz)/prev.half_w,-dot(ray,prev.up.xyz)/prev.half_h);
    float2 xy=(uv/z+1.f)*.5f*film_size(prev)-.5f;
    if(!all(xy>=0.f) || !all(xy<film_size(prev)-1.f)) return;
    uint2 ij=uint2(xy);
    float2 f=fract(xy);
    float range=length(ray), scale=max(maxc(c.xyz),.015f);
    float4 history=float4(0.f);
    float3 low=float3(FLT_MAX), high=float3(0.f);
    for(uint j=0;j<4;++j) {
        uint index=(ij.y+(j>>1u))*prev.width+ij.x+(j&1u);
        float4 old_n=oldN[index]*(1.f/64.f);
        if(abs(old_n.w-range)>max(3.f*footprint,.001f*range) ||
           dot(old_n.xyz,n.xyz)<.996f || maxc(abs(oldA[index].xyz*(1.f/64.f)-a.xyz))>.012f) return;
        float4 x=oldC[index]*(1.f/64.f);
        low=min(low,x.xyz); high=max(high,x.xyz);
        history+=x*((j&1u)?f.x:1.f-f.x)*((j&2u)?f.y:1.f-f.y);
    }
    // Bound the bilinear footprint and the current view-dependent residual.
    float err=maxc(abs(c.xyz-history.xyz));
    if(maxc(high-low)>.18f*scale+.007f || err>.22f*scale+.005f || !all(isfinite(history))) return;
    // The current sample count is logged separately from radiance weight.
    // Normals, depth and albedo come entirely from this frame, never stale guides.
    float keep=min(.70f,1.f-fresh/64.f);
    C[i]=mix(c,history,keep)*64.f;
    A[i]=float4(a.xyz*64.f,64.f);
    N[i]=n*64.f;
    if(primary) mark[i]=1;
}

// Camera visibility was clipped on the CPU. A three-node triangle rule
// integrates projected area, including the Blackman-Harris sensor response.
// Light-space visibility and optical length are evaluated at each node.
struct BeamNode { packed_float3 flux; half2 offset; };
static_assert(sizeof(BeamNode)==16, "Beam node layout");
struct BeamPatch { float2 uv[3]; uint index,cell; };
inline float2 sensor(constant Params &p,float3 x){
    float3 q=x-p.eye.xyz;
    float2 xy=float2(dot(q,p.right.xyz)/p.half_w,-dot(q,p.up.xyz)/p.half_h)/dot(q,p.fwd.xyz);
    return .5f*float2(p.width,p.height)*(1.f+xy);
}
inline float beam_filter(float x) {
    // Blackman-Harris, integral over the full three-pixel support.
    float cs=cos((TAU_F/3.f)*x);
    return (.35875f+.48829f*cs+.14128f*(2.f*cs*cs-1.f)+.01168f*cs*(4.f*cs*cs-3.f))/(3.f*.35875f);
}
// Integrate a rectangular source using a truncated Cauchy in each
// tangent direction about the mirror reflection. Include the exact density
// and the area-to-solid-angle Jacobian. Fall back to area at grazing angles.
inline bool incident_panel(LightG l,float3 p,float3 wi,float3 n,float rough,float2 u, thread LightSample &ls){
    float3 center=l.a.xyz-p;
    float distance=-dot(center,l.d.xyz);
    if(distance<=0.f)return false;
    float3 axis=reflect(-wi,n);
    float cos_o=-dot(axis,l.d.xyz);
    float2 size=float2(l.a.w,l.b.w);
    float2 xy=(u-.5f)*size;
    float pdf=1.f/(size.x*size.y);
    if(cos_o>.05f) {
        float z=distance/cos_o;
        float2 c=float2(dot(axis*z-center,l.b.xyz),dot(axis*z-center,l.c.xyz));
        float2 tilt=float2(dot(axis,l.b.xyz),dot(axis,l.c.xyz))/cos_o;
        float2 r=max(2.f*rough*rough,.001f)*z*sqrt(1.f+tilt*tilt);
        float2 lo=atan((-.5f*size-c)/r);
        float2 width=atan((.5f*size-c)/r)-lo;
        if(all(width>1.e-3f)) {
            float2 d=tan(lo+u*width);
            xy=clamp(c+r*d,-.5f*size,.5f*size);
            float2 density=1.f/(width*r*(1.f+d*d));
            pdf=density.x*density.y;
        }
    }
    float3 v=center+l.b.xyz*xy.x+l.c.xyz*xy.y;
    float t=length(v);
    ls.le=rect_radiance(l,t);
    ls.dir=v/t;ls.dist=t;ls.pdf=pdf*t*t*t/distance;ls.hidden=l.group>>24u;
    return ls.pdf>0.f;
}

// On flat receivers only the dominant punctual source is split out.
// On varying normals integrate all lights on the first reflection to
// resolve thin highlights. Deeper paths and all fog remain on the camera.
inline float3 reflected_light(thread const Accels &A,thread const Ctx &c,thread const Closure &cl,
                             float3 p,float3 wi,float3 ng,float3 tr,uint source,uint lamp,float4 u,uint key) {
    constant Params &P=*c.P;
    float3 wo,f;float pdf;uint label;
    if(!sample_closure(c,cl,wi,u,p,P.glass_guide,wo,f,pdf,label) || !(pdf>0.f))return 0.f;
    bool diffuse=label==L_DIFFUSE;
    if(diffuse?P.transport.diffuse==0u:P.transport.glossy==0u)return 0.f;
    float3 o=offset_ray(p,dot(ng,wo)>=0.f?ng:-ng);
    uint left=QUERY_LIMIT;
    HitG h=beauty_hit(A,c,o,wo,departure_id(P,source),left);
    if(!h.hit)return 0.f;
    float3 q=surface_point(c,o,wo,h.t,h.tri,h.u,h.v);
    TriG tri=c.tris[h.tri];
    device const MatG &m=c.mats[tri.mat];
    bool back=dot(wo,tri.gn.xyz)>0.f;
    float3 g=back?-tri.gn.xyz:tri.gn.xyz;
    float3 normal=(1.f-h.u-h.v)*float3(tri.n0.xyz)+h.u*float3(tri.n1.xyz)+h.v*float3(tri.n2.xyz);
    float3 n=length(normal)>1.e-7f?(back?-1.f:1.f)*normalize(normal):g;
    float bp=P.transport.inv_blur*pdf;
    float blur=NB_BLUR && P.transport.inv_blur>0.f && (P.transport.directional||!sharp_caustics(P)) && bp<1.f ? sqrt(1.f-bp)*.5f:0.f;
    Aov aux={};
    Closure second=build_closure(P.transport.directional!=0u,diffuse?P.transport.caustics:3u,m,c.tab,m.base.xyz,m.base.w,m.p2.x,m.p1.y,n,g,-wo,back,blur,false,aux,m.p1.x,m.emis.xyz,false,n,n);
    float3 sum=0.f;
    float3 sigma=P.fog_color_density.xyz*P.fog_color_density.w;
    float3 w=tr*f*exp(-sigma*span_length(fog_segment(P,o,wo,h.t)))/pdf;
    for(uint i=0;i<P.n_lights;i++) {
        if(i!=lamp && !varying_normal(c.tris[source]))continue;
        float sel=light_sel_pdf(c,q,i,n);
        if(!(sel>0.f))continue;
        LightSample ls;
        float2 z=float2(to_unit(hash_u32(key+4u+2u*i)),to_unit(hash_u32(key+5u+2u*i)));
        if(!sample_emitter(c,q,float4(0.f,z,0.f),i,1.f,ls)||!(ls.pdf>0.f))continue;
        float3 bsdf=eval_closure(second,-wo,ls.dir,0xffffffffu,nullptr,ls.hidden).xyz;
        if(is_zero(bsdf))continue;
        float3 so=offset_ray(q,dot(g,ls.dir)>=0.f?g:-g);
        if(shadow_tr(A,c,q,so,ls.dir,ls.dist*(1.f-1e-4f),h.tri,0u,nullptr)==0.f)continue;
        float3 col=w*bsdf*ls.le*exp(-sigma*span_length(fog_segment(P,q,ls.dir,ls.dist)))/ls.pdf;
        // Clamp the conditional contribution at the original light
        // selection mass, before summing over the enumerated sources.
        float3 r=0.f;
        add_clamped(P,r,col/sel,1);
        sum+=r*sel;
    }
    return sum;
}

kernel void beam_integral(constant Params &P [[buffer(0)]],
                          device const TriG *tris [[buffer(1)]],
                          device const TriV *triv [[buffer(2)]],
                          device const MatG *mats [[buffer(3)]],
                          constant LightG *lights [[buffer(4)]],
                          device const float *tab [[buffer(5)]],
                          device const BeamPatch *pieces [[buffer(6)]],
                          device BeamNode *film [[buffer(7)]],
                          primitive_acceleration_structure accel [[buffer(8)]],
                          device const uint *mapping [[buffer(9)]],
                          constant uint &first [[buffer(10)]],
                          uint tid [[thread_position_in_grid]]) {
    uint id=tid+first;
    Accels A;
    A.opaque=accel;A.transp=accel;
    Ctx c;
    c.P=&P;c.lights=lights;c.tab=tab;c.prim_to_tri=mapping;c.triv=triv;c.tris=tris;c.mats=mats;
    uint li=(P.group_count&0x7fffffffu)-1u;
    for(uint j=0u;j<3u;j++) film[3u*id+j]=BeamNode{};
    BeamPatch patch=pieces[id];
    TriV t=triv[patch.index];
    TriG tri=tris[patch.index];
    device const MatG &m=mats[tri.mat];
    float2 a=patch.uv[0], b=patch.uv[1], e=patch.uv[2];
    float2 pa=sensor(P,t.v0.xyz+t.e1.xyz*a.x+t.e2.xyz*a.y);
    float2 pb=sensor(P,t.v0.xyz+t.e1.xyz*b.x+t.e2.xyz*b.y)-pa;
    float2 pe=sensor(P,t.v0.xyz+t.e1.xyz*e.x+t.e2.xyz*e.y)-pa;
    float area=.5f*fabs(pb.x*pe.y-pb.y*pe.x);
    if(!(area>0.f))return;
    float3 sigma=P.fog_color_density.xyz*P.fog_color_density.w;
    for(uint j=0u;j<3u;j++) {
        float2 uv=(a+b+e)*(1.f/6.f)+patch.uv[j]*.5f;
        float3 p=t.v0.xyz+t.e1.xyz*uv.x+t.e2.xyz*uv.y;
        LightSample ls;

        float3 wi=safe_normalize(P.eye.xyz-p);
        bool back=dot(wi,tri.gn.xyz)<0.f;
        float3 ng=back?-tri.gn.xyz:tri.gn.xyz;
        float3 normal=(1.f-uv.x-uv.y)*float3(tri.n0.xyz)+uv.x*float3(tri.n1.xyz)+uv.y*float3(tri.n2.xyz);
        float3 n=length(normal)>1.e-7f?(back?-1.f:1.f)*normalize(normal):ng;
        Aov aux={};
        Closure cl=build_closure(P.transport.directional!=0u,3u,m,tab,m.base.xyz,m.base.w,m.p2.x,m.p1.y,n,ng,wi,back,0.f,false,aux,m.p1.x,m.emis.xyz,false,n,n);
        float tr_eye=span_length(fog_segment(P,p,wi,length(P.eye.xyz-p)));
        float3 flux=0.f;
        for(uint k=0u;k<P.n_lights;k++){
            LightG l=lights[k];
            if(l.kind!=1u || !sample_emitter(c,p,float4(0.f),k,1.f,ls)||!(ls.pdf>0.f))continue;
            float3 f=eval_closure(cl,wi,ls.dir,0xffffffffu,nullptr,ls.hidden).xyz;
            if(is_zero(f))continue;
            float3 so=offset_ray(p,dot(ng,ls.dir)>=0.f?ng:-ng);
            if(shadow_tr(A,c,p,so,ls.dir,ls.dist*(1.f-1e-4f),patch.index,0u,nullptr)==0.f)continue;
            float dist=span_length(fog_segment(P,p,ls.dir,ls.dist));
            flux+=f*ls.le*exp(-sigma*dist)/ls.pdf;
        }
        for(uint k=0u;k<P.n_lights;k++){
            LightG l=lights[k];
            if(l.kind!=0u)continue;
            uint seq=3u*id+j;
            uint seed=hash_u32(P.seed^k);
            float2 shift=float2(to_unit(seq*3242174889u+seed),to_unit(seq*2447445414u+hash_u32(seed)));
            float3 integral=0.f;
            // Fibonacci lattice (13/34) with a per-node shift.
            const uint num=34u;
            #pragma clang loop unroll(disable)
            for(uint elem=0;elem<num;elem++){
                float2 u=fract(shift+float2(1.f,13.f)*(float(elem)/float(num)));
                float width = m.p1.w > 0.f ? sqrt(m.base.w*m.p2.x) : m.base.w;
                if(!incident_panel(l,p,wi,n,width,u,ls))continue;
                float3 f=eval_closure(cl,wi,ls.dir,0xffffffffu,nullptr,ls.hidden).xyz;
                if(is_zero(f))continue;
                float3 so=offset_ray(p,dot(ng,ls.dir)>=0.f?ng:-ng);
                if(shadow_tr(A,c,p,so,ls.dir,ls.dist*(1.f-1e-4f),patch.index,0u,nullptr)==0.f)continue;
                float dist=span_length(fog_segment(P,p,ls.dir,ls.dist));
                float3 df=f*ls.le*exp(-sigma*dist)/ls.pdf;
                if(all(isfinite(df)))integral+=df;
            }
            flux+=integral/float(num);
        }
        float3 tr=exp(-sigma*tr_eye);
        uint seq=3u*id+j;
        uint key=hash_u32(P.seed^patch.index);
        float3 outgoing=0.f;
        // A shifted prime lattice for the BSDF variables. There is no
        // change to the shared camera pilot or its continuation budget.
        uint count=varying_normal(tri) ? 31u:1u;
        float4 rot=float4(to_unit(hash_u32(seq+key)),to_unit(hash_u32(3u*seq+1u+key)),to_unit(hash_u32(13u*seq+2u+key)),to_unit(hash_u32(23u*seq+3u+key)));
        for(uint k=0;k<count;k++){
            float4 u=fract(rot+float(k)*float4(1,12,9,14)/float(count));
            outgoing+=reflected_light(A,c,cl,p,wi,ng,tr,patch.index,li,u,hash_u32(seq+key+38193u*k));
        }
        flux=(flux*tr+outgoing/float(count))*(area/3.f);
        if(is_zero(flux)||!all(isfinite(flux)))continue;
        float2 xy=sensor(P,p);
        float2 center=float2(patch.cell%P.width,patch.cell/P.width)+.5f;
        film[3u*id+j]=BeamNode{packed_float3(flux),half2(xy-center)};
    }
}

kernel void beam_resolve(constant uint *shape [[buffer(0)]],
                         device const uint *cells [[buffer(1)]],
                         device const BeamNode *values [[buffer(2)]],
                         device float4 *film [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]){
    uint w=shape[0],h=shape[1],idx=tid+shape[2];
    int2 xy=int2(idx%w,idx/w);
    float3 rgb=0.f;
    for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++) {
        int2 q=xy+int2(dx,dy);
        if(any(q<0)||q.x>=int(w)||q.y>=int(h))continue;
        for(uint k=cells[q.y*w+q.x];k!=0xffffffffu;k=cells[w*h+k]){
            for(uint j=0u;j<3u;j++){
                BeamNode node=values[k*3u+j];
                float2 delta=float2(node.offset)+float2(dx,dy);
                if(any(abs(delta)>1.5f))continue;
                rgb+=float3(node.flux)*(beam_filter(delta.x)*beam_filter(delta.y));
            }
        }
    }
    film[idx]=float4(rgb,0.f);
}
