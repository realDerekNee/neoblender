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
#ifndef NB_GLOSSY_LIMIT
#define NB_GLOSSY_LIMIT (NB_RECIPROCAL ? 8u : 4u)
#endif
constant uint MAX_GLOSSY = NB_GLOSSY_LIMIT;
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
constant bool FC_MESH_VOLUME [[function_constant(9)]];
// 0 = general. Bounded single scattering uses 1 for uniform density,
// 2 for trilinear buffer reads or 3 for the hardware 3D sampler.
constant uint FC_FOG_MODE [[function_constant(10)]];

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
    float4 fog_center, fog_extent; // w = smoke frequency, phase respectively
    uint volume_bounces, grid_offset, grid_steps, liquid_offset;
    float4 liquid_center, liquid_extent, shell_center, shell_extent;
    float4 liquid_s, liquid_a, liquid_guide;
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
struct LightG { uint kind, has_spot, group, pad1; float4 a, b, c, d, le; };
struct MeshL { uint tri; float area; float pm; uint pad1; float4 le; };

struct ImageDescG { uint4 info; float4 row0,row1; };
struct TexMatG { uint4 ids0, ids1; float4 factors; };
struct TexTriG { float4 a,b,c; };
struct TexSceneG { uint4 bg; float4 fog,fog_color; };
struct Ctx {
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
inline float4 texel(thread const Ctx &c,ImageDescG m,int x,int y) {
    uint off=m.info.x+uint(tex_index(y,int(m.info.z),(m.info.w>>6)&3u))*m.info.y+uint(tex_index(x,int(m.info.y),(m.info.w>>4)&3u));
    uint p=c.pixels[off];
    float4 r=float4(p&255u,(p>>8)&255u,(p>>16)&255u,p>>24)*(1.f/255.f);
    if (m.info.w&1u) r.xyz=select(pow((r.xyz+0.055f)/1.055f,float3(2.4f)),r.xyz/12.92f,r.xyz<=0.04045f);
    return r;
}
inline float4 sample_image(thread const Ctx &c,uint id,float2 uv) {
    if (id==0xffffffffu) return float4(1);
    ImageDescG m=c.images[id]; uv=tex_transform(m,uv);
    if(m.info.w&2u)uv.y=1.f-uv.y;
    if(!all(isfinite(uv)))return float4(1);
    float2 xy=uv*float2(m.info.yz)-0.5f;
    if(m.info.w&4u){int2 p=int2(floor(xy+.5f));return texel(c,m,p.x,p.y);}
    int2 p=int2(floor(xy)); float2 f=fract(xy);
    return mix(mix(texel(c,m,p.x,p.y),texel(c,m,p.x+1,p.y),f.x),mix(texel(c,m,p.x,p.y+1),texel(c,m,p.x+1,p.y+1),f.x),f.y);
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
inline void sample_surface(thread const Ctx &c,uint tri,float u,float v,thread float3 &base,thread float &rough,thread float &metal,thread float3 &emission,thread float3 &n,thread bool &unlit){
    TexMatG tm=c.texmats[c.tris[tri].mat];
    if(!(tm.ids1.w&1u))return;
    float4 b=sample_map(c,tm.ids0.x,tri,u,v);
    unlit=(tm.ids1.w&4u)!=0u;
    base*=b.xyz*mix(1.f,sample_map(c,tm.ids1.z,tri,u,v).x,clamp(tm.factors.z,0.f,1.f));
    rough*=sample_map(c,tm.ids0.y,tri,u,v).y;metal*=sample_map(c,tm.ids0.z,tri,u,v).z;
    emission*=unlit?b.xyz:sample_map(c,tm.ids0.w,tri,u,v).xyz;
    if(tm.ids1.y!=0xffffffffu){
        ImageDescG m=c.images[tm.ids1.y];TexTriG t=c.uvs[tri];TriV g=c.triv[tri];
        float2 p0=tex_transform(m,map_uv(t.a,m.info.w)),p1=tex_transform(m,map_uv(t.b,m.info.w)),p2=tex_transform(m,map_uv(t.c,m.info.w));
        float2 du=p1-p0,dv=p2-p0;float det=du.x*dv.y-du.y*dv.x;
        if(fabs(det)>1e-10f){
            float3 tr=(g.e1.xyz*dv.y-g.e2.xyz*du.y)/det,br=(g.e2.xyz*du.x-g.e1.xyz*dv.x)/det;
            float3 tang=tr-n*dot(tr,n);float len=length(tang);tang=len>1e-12f?tang/len:float3(0);
            float3 bitang=cross(n,tang);if(dot(bitang,br)<0.f)bitang=-bitang;
            float3 l=sample_map(c,tm.ids1.y,tri,u,v).xyz*2.f-1.f;l.xy*=tm.factors.xy;
            float3 bumped=tang*l.x+bitang*l.y+n*l.z;float bl=length(bumped);if(bl>1e-12f)n=bumped/bl;
        }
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
inline uint hash_uint3(uint kx, uint ky, uint kz) {
    uint init = 0xdeadbeefu + (3u << 2) + 13u;
    uint a = init + kx, b = init + ky, c = init + kz;
    c ^= b; c -= rotl(b, 14);
    a ^= c; a -= rotl(c, 11);
    b ^= a; b -= rotl(a, 25);
    c ^= b; c -= rotl(b, 16);
    a ^= c; a -= rotl(c, 4);
    b ^= a; b -= rotl(a, 14);
    c ^= b; c -= rotl(b, 24);
    return c;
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
#define L_DIFFUSE 0u
#define L_GLOSSY 1u
#define L_TRANSMIT 2u
#define L_STRAIGHT 3u
#define L_MIRROR 4u
#define L_REFRACT 5u
#define MAX_LOBES 5
#define GUIDE_ROUGHNESS 0.075f

// tint: metal F0 (Schlick base) or glass transmission tint; unused by the other lobes.
struct Lobe { uint kind; float alpha; float eta; float sw; float3 n; float3 tint; float3 weight; };
struct Closure {
    bool directional;
    uint caustics;
#if NB_RECIPROCAL
    device const float *tab;
#endif
    Lobe lobes[MAX_LOBES]; uint n; float sw_sum; float3 emission; float3 ng; };
// Denoiser-guide accumulation (Cycles: diffuse-ish lobes' albedo, specular chains pass through).
struct Aov { float3 diff_alb; float3 spec_alb; float3 nsum; float sum_w; float nonspec_w; };

inline void push_lobe(thread Closure &c, Lobe l, float3 albedo, float guide_alpha, bool want_aov, thread Aov &aov) {
    if (c.n < MAX_LOBES && l.sw > 0.0f) {
        c.lobes[c.n] = l;
        c.n += 1;
        c.sw_sum += l.sw;
        if (want_aov) {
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
    device const float *data = tab + TAB_RES + 5u * TAB_RES * TAB_RES + 5u * slice;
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

inline Closure build_closure(bool directional, uint caustics, device const MatG &m, device const float *tab, float3 base, float rough_in, float3 n, float3 ng,
                             float3 wi, bool backfacing, float blur, bool want_aov, thread Aov &aov, float metal, float3 emission, bool unlit) {
    Closure c;
#if NB_RECIPROCAL
    c.tab = tab;
#endif
    c.directional = directional;
    c.caustics = caustics;
    bool reciprocal = NB_RECIPROCAL && !directional;
    c.n = 0; c.sw_sum = 0.0f; c.emission = float3(0); c.ng = ng;
    if (FC_HAS_TEXTURE && unlit) {c.emission=emission;return c;}
    float3 w = float3(1.0f);
    float rough = clamp(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float metallic_in = metal, ior_in = m.p1.y, trans_in = m.p1.z, coat_in = m.p1.w;

    float coat_w = reciprocal ? saturate(coat_in) : max(coat_in, 0.0f);
    if ((caustics & 1u) && coat_w > WEIGHT_CUTOFF) {
        float3 cn = ensure_valid_specular_reflection(ng, wi, n);
        float cr = clamp(m.p2.x, 0.0f, 1.0f);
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

    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    float mu = max(dot(wi, sn), 0.0f);
    float3 cb = clamp(base, 0.0f, 1.0f);

    float metallic = clamp(metallic_in, 0.0f, 1.0f);
    if (metallic > WEIGHT_CUTOFF) {
        float3 fss = mix(cb, float3(1.0f), 1.0f / 21.0f);
        float3 em = reciprocal ? float3(1.f) : energy_multiplier(tab, alpha0, mu, fss);
        float3 mw = w * metallic;
        float s = pow(1.0f - mu, 5.0f);
        float3 alb = mix(cb, float3(1.0f), s);
        Lobe l; l.kind = K_METAL; l.n = sn; l.alpha = max(alpha0, blur); l.eta = 1.0f; l.tint = cb;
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
        Lobe l; l.kind = K_SPEC; l.n = sn; l.alpha = max(alpha0, blur); l.eta = ior; l.tint = float3(1);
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
        l.weight = dw; l.sw = avg3(dw);
        push_lobe(c, l, dw, 1.0f, want_aov, aov);
    }
    return c;
}

// returns f*cos in xyz, pdf in w
inline float4 eval_lobe(thread const Lobe &l, float3 wi, float3 wo, bool geo_trans, bool directional = false) {
    if (l.kind != K_DIFFUSE && l.alpha == 0.f) return float4(0);
    float3 n = l.n;
    if (l.kind == K_DIFFUSE) {
        if (geo_trans) return float4(0);
        float c = dot(n, wo);
        if (c <= 0.0f) return float4(0);
        return float4(l.weight * (c * INV_PI_F), c * INV_PI_F);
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
            f = mix(l.tint, float3(1.0f), s);
        } else {
            f = float3(fresnel_dielectric(chi, l.eta).x);
        }
        float alpha = ggx_alpha(l.alpha);
        float a2 = alpha * alpha;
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
    if (l.kind == K_DIFFUSE || l.alpha <= 1.e-4f || (l.kind == K_GLASS && l.eta == 1.f)) return float2(0);
    if (l.kind == K_GLASS) {
        uint offset = 3 * TAB_RES * TAB_RES + TAB_RES + 3 * TAB_RES * TAB_RES * TAB_RES;
        return lookup_glass(tab, l.alpha, mu, l.eta, offset);
    }
    float2 ee = tab_e(tab, l.alpha, mu);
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
            coat_alpha = cover.alpha;
            exit -= coat_w * layer_reflection(c.tab, coat_alpha, abs(dot(wo, cover.n)), cover.eta);
            if (kind == K_SPEC) {
                float entry = 1.f - cover.sw;
                return entry > 0.f ? min(exit, entry) / entry : 0.f;
            }
        } else if (cover.kind == K_SPEC && kind == K_DIFFUSE) {
            spec = true;
            spec_alpha = cover.alpha;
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
    device const float *values = tab + TAB_RES + 5u * TAB_RES * TAB_RES + (6u + TAB_RES) * slice;
    uint r0, r1, y0, y1;
    float tr, ty;
    lerp_idx(sqrt(l.alpha), r0, r1, tr);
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
    if (l.kind == K_GLASS && !(c.caustics & (trans ? 2u : 1u))) return float4(0);
    if (c.directional) return r;
    float2 loss = residual_energy(c.tab, l, max(dot(l.n, wi), 0.f));
    float p = min(loss.x, 0.9f);
    r.w *= 1.f - p;
    float mu = trans ? -dot(l.n, wo) : dot(l.n, wo);
    if (l.kind == K_METAL) {
        if (!trans && mu > 0.f && l.alpha > 1.e-4f) {
            r.w += p * mu * INV_PI_F;
            r.xyz *= conductor_gain(c.tab,l,dot(l.n,wi)) * conductor_gain(c.tab,l,mu);
        }
    } else if (trans && l.kind == K_GLASS && l.eta != 1.f) {
        float ext = l.eta >= 1.f ? dot(l.n, wi) : -dot(l.n, wo);
        r.xyz *= glass_energy_multiplier(c.tab, l.alpha, max(ext, 0.f), max(l.eta, 1.f / l.eta), l.tint);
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

inline float4 eval_closure(thread const Closure &c, float3 wi, float3 wo) {
    bool geo_trans = dot(c.ng, wo) < 0.0f;
    float3 f = float3(0);
    float pdf = 0.0f;
#if NB_RECIPROCAL
    for (uint i = 0; i < c.n; ++i) {
        if (c.lobes[i].sw <= 0.f) continue;
        float4 r = compensated_lobe(c, c.lobes[i], wi, wo, geo_trans);
        f += r.xyz;
        pdf += c.lobes[i].sw * r.w;
    }
#else
    for (uint i = 0; i < c.n; i++) {
        float4 r = eval_lobe(c.lobes[i], wi, wo, geo_trans);
        f += r.xyz;
        pdf += c.lobes[i].sw * r.w;
    }
#endif
    return float4(f, c.sw_sum > 0.0f ? pdf / c.sw_sum : 0.0f);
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
    if (l.kind != K_DIFFUSE && l.alpha == 0.f) {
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
    if (l.kind == K_DIFFUSE) {
        wo = to_world(sample_cos_hemisphere(u.y, u.z), t, b, l.n);
        // Change only the conditional proposal of the diffuse lobe. The
        // original mixture PDF is still used by MIS and the glossy filter.
        // u.w was unused for diffuse, independent of the lobe choice.
        // Mirror-folded area sample. See mirror_proposal in pathtracer.rs.
        // No shortcuts around intersection, shadows, or the mirror boundary.
        if ((NB_REF || NB_RECIPROCAL) && guide.w <= 0.f && dot(guide.xyz, guide.xyz) > 0.5f) {
            float3 m = guide.xyz;
            float3 origin = p + 2.f * (guide.w - dot(m, p)) * m;
            for (uint i = 0; i < ctx.P->n_lights; ++i) {
                LightG light = ctx.lights[i];
                if (light.kind != 0u) continue;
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
        if (!NB_REF && FC_HAS_TRANSMISSION && guide.w>0.f) {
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
        float3 hl = sample_vndf(wil, ggx_alpha(l.alpha), u.y, u.z);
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
    if ((label == L_TRANSMIT) != gtrans) return false;
    float4 e = eval_closure(c, wi, wo);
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
    int jj = c.P->env_solid == 2u ? ((j % h) + h) % h : clamp(j, 0, h - 1);
    return c.env_px[jj * w + ii].xyz;
}
inline float3 env_eval(thread const Ctx &c, float3 d) {
    if (c.P->env_solid == 1u) return c.P->env_solid_color.xyz * c.P->env_strength;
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
    if (c.P->env_solid == 1u) return 1.0f / (4.0f * PI_F);
    float2 uv = dir_to_uv(d);
    uv.x -= c.P->env_solid_color.w;
    uv.x -= floor(uv.x);
    uint i = min(uint(uv.x * float(c.P->env_w)), c.P->env_w - 1);
    uint j = min(uint((1.0f - uv.y) * float(c.P->env_h)), c.P->env_h - 1);
    return env_pdf_texel(c, i, j);
}
inline bool env_sample(thread const Ctx &c, float u1, float u2, thread float3 &d, thread float3 &le, thread float &pdf) {
    if (env_black(c)) return false;
    if (c.P->env_solid == 1u) {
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

inline float rect_sample(float3 p, float3 cc, float3 axu, float lu, float3 axv, float lv, bool has_rand, float r1, float r2, thread float3 &out) {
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

inline bool round_light_hit(LightG l, float3 o, float3 d, float3 source, float limit, thread AnalyticHit &hit) {
    if (l.kind == 1u && l.a.w > 0.0f && l.has_spot == 0u) {
        // Through alpha the emitter still faces the original scattering point.
        float3 axis = safe_normalize(l.a.xyz - source);
        float cs = dot(d, axis);
        if (cs <= 0.0f) return false;
        float3 to = l.a.xyz - o;
        float dist = dot(to, axis) / cs;
        float3 delta = d * dist - to;
        if (dist <= 0.0f || dist >= limit || dot(delta, delta) > l.a.w * l.a.w) return false;
        float3 full = (o + dist * d) - source;
        hit = AnalyticHit{dist, l.le.xyz, disk_pdf(l.a.w, dot(full, full), cs)};
        return true;
    }
    if (l.kind == 2u && !isfinite(limit) && l.a.w < 1.0f && dot(d, l.a.xyz) >= l.a.w) {
        hit = sun_hit(l.le.xyz, l.a.w);
        return true;
    }
    return false;
}

struct LightSample { float3 dir; float dist; float3 le; float pdf; bool mis; uint group; };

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
        return l.le.w * cos_e / d2;
    }
    if (l.kind == 1u) {
        float3 to = l.a.xyz - p;
        float dist2 = dot(to, to);
        float d2 = max(dist2, l.d.w);
        float att = 1.0f;
        if (l.has_spot != 0u) {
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

inline float light_sel_pdf(thread const Ctx &c, float3 p, uint target) {
    uint n = c.P->n_sel;
    if (n == 0u) return 0.0f;
    // Flat light distribution uses the same CDF and masses on both MIS paths.
    if (!FC_GRID && c.P->transport.flat_lights) {
        return c.sel_pdf[target];
    }
    if (n > MAX_LOCAL_LIGHTS) {
        if (FC_GRID && c.P->light_irrad.w != 0.f) return c.sel_pdf[target];
        return panel_distribution(c, p, -1.f, target);
    }
    if (n == 1u) return light_local_weight(c, p, 0u) > 0.0f ? 1.0f : 0.0f;
    float sum_w = 0.0f, tw = 0.0f;
    uint n_pos = 0u;
    for (uint i = 0u; i < n; ++i) {
        float w = light_local_weight(c, p, i);
        if (w > 0.0f) {
            sum_w += w;
            n_pos += 1u;
            if (i == target) tw = w;
        }
    }
    if (sum_w <= 0.0f || n_pos == 0u || tw <= 0.0f) return 0.0f;
    return (1.0f - LIGHT_MIX_FLOOR) * (tw / sum_w) + LIGHT_MIX_FLOOR / float(n_pos);
}

inline bool select_light(thread const Ctx &c, float3 p, float u, thread uint &out_idx, thread float &out_psel) {
    uint n = c.P->n_sel;
    if (n == 0u) return false;
    // Flat light distribution uses the same CDF and masses on both MIS paths.
    if (!FC_GRID && c.P->transport.flat_lights) {
        out_idx = find_cdf(c.sel_cdf, n, u);
        out_psel = c.sel_pdf[out_idx];
        return out_psel > 0.f;
    }
    if (n > MAX_LOCAL_LIGHTS) {
        uint idx = find_cdf(c.sel_cdf, n, u);
        float psel = (FC_GRID && c.P->light_irrad.w != 0.f) ? c.sel_pdf[idx] : panel_distribution(c, p, u, idx);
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
        float w = light_local_weight(c, p, i);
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

inline bool sample_emitter(thread const Ctx &c, float3 p, float4 u, uint idx, float psel, thread LightSample &out) {
    out.group = !FC_LIGHTMIX ? 0u : int(idx) == c.P->env_entry ? 0u :
        (int(idx) == c.P->mesh_entry ? 1u : c.lights[idx].group);
    if (int(idx) == c.P->env_entry) {
        float3 d, le; float pdf;
        if (!env_sample(c, u.y, u.z, d, le, pdf)) return false;
        out.dir = d; out.dist = INFINITY; out.le = le; out.pdf = pdf * psel; out.mis = true;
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
        return true;
    }
    LightG l = c.lights[idx];
    if (l.kind == 0u) {
        float3 cc = l.a.xyz, au = l.b.xyz, av = l.c.xyz, ln = l.d.xyz;
        float lu = l.a.w, lv = l.b.w;
        if (dot(p - cc, ln) <= 0.0f) return false;
        float3 q;
        float pdf = rect_sample(p, cc, au, lu, av, lv, true, u.y, u.z, q);
        if (pdf <= 0.0f) return false;
        float3 to = q - p;
        float dist = length(to);
        if (dist <= 1e-7f) return false;
        out.dir = to / dist; out.dist = dist; out.le = l.le.xyz; out.pdf = pdf * psel; out.mis = true;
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
        float3 le = l.le.xyz;
        if (l.has_spot != 0u) {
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
        out.dir = dir; out.dist = dist; out.le = le; out.pdf = pdf * psel; out.mis = r > 0.0f && l.has_spot == 0u;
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
        if (!select_light(c,p,u.x,idx,psel)) return false;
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
inline float shadow_tr(thread const Accels &A, thread const Ctx &c, float3 p, float3 so, float3 d, float tmax, uint skip_tri, uint max_crossings) {
    if (c.P->n_opaque > 0u) {
        ray r(so, d, 0.0f, tmax);
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        it.accept_any_intersection(true);
        auto h=it.intersect(r, A.opaque);
        if (h.type == intersection_type::triangle) {
            if (!FC_SOURCE_QUERY || !c.P->precise_hit || skip_tri == 0xffffffffu || c.prim_to_tri[h.primitive_id] != skip_tri ||
                other_face(A,c,so,d,skip_tri,tmax,true).hit) return 0.f;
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
            float pass = texture_alpha(c,tri,uv.x,uv.y);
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
    float prob = mass >= 0.f ? mass : min(sqrt(maxc(tp)), 1.0f);
    if (prob <= 0.f) return false;
    if (prob < 1.f) {
        if (next1(s) >= prob) return false;
        tp *= 1.0f / prob;
    }
    return true;
}

// Matches Transport::nee_coverage. Only surface NEE with no competing
// emitter-hit estimator uses the deterministic material fraction.
inline float nee_coverage(constant Params &P, float pass, uint bounce) {
    float cap = bounce > 0u ? P.transport.indirect : P.transport.direct;
    return !NB_UNCLAMPED && cap > 0.f && pass > 0.f && pass < 1.f ? 1.f - pass : 1.f;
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
inline void accumulate(thread const Ctx &c, uint group, thread float3 &L, float3 cc, int bounce) {
    float3 add = add_clamped(*c.P, L, cc, bounce);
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
                    uint exact_skip = h.tri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & 2u)) ? SOURCE_ALPHA_BIT : 0u);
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
    float3 o, d, tp, L, albedo, normal, aov_tp;
    // Distance from the last real scatter survives null/alpha intersections.
    float mis_pdf, min_ray_pdf, path_len, mis_distance, prim_depth, raster_depth;
    uint bounce, n_diff, n_gloss, n_trans, n_transp, n_vol, guard, skip_tri;
    bool camera_ray, terminate_next, aov_open, diffuse_ray;
};

inline void path_init(thread PathState &st, float3 o, float3 d) {
    st.o = o; st.d = d;
    st.tp = float3(1); st.L = float3(0); st.albedo = float3(0); st.normal = float3(0); st.aov_tp = float3(1);
    st.mis_pdf = 0.0f; st.min_ray_pdf = FLT_MAX; st.path_len = 0.0f; st.mis_distance = 0.0f; st.prim_depth = 65000.0f; st.raster_depth=-1.f;
    st.bounce = 0; st.n_diff = 0; st.n_gloss = 0; st.n_trans = 0; st.n_transp = 0; st.n_vol = 0; st.guard = 0;
    st.skip_tri = 0xffffffffu;
    st.diffuse_ray = false; st.camera_ray = true; st.terminate_next = false; st.aov_open = true;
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
constant uint FLIGHT_GUIDE = 0x200u;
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
    return (p.guide_mode&FLIGHT_GUIDE) && p.sample_start<stop;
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
    float3 w = scatter ? sigma*exp(-sigma*target) : fog_transmittance(sigma,mass);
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
                       thread float3 &weight, thread LightSample &ls, thread float &phase_g) {
    constant Params &P = *c.P;
    phase_g=P.fog_anisotropy;
    if (P.n_sel == 0u || t_geo <= 0.0f) return false;
    // Select the emitter first. Uniform selection gives every lamp support,
    // including a tight spot with low integrated power. Keep the legacy
    // point-dependent selector for mesh emitters, environment and large rigs.
    bool paired = P.precise_hit != 0u && P.n_sel == P.n_lights && P.n_sel <= MAX_LOCAL_LIGHTS;
    uint idx = min(uint(u.x * float(P.n_sel)), P.n_sel-1u);
    // In a uniform analytic rig the fractional part of the light selector
    // is uniform conditional on the selected light. Use the same scrambled
    // Sobol dimension for the angle or length. In particular, the samples
    // for a narrow spot continue to stratify its entire clipped interval.
    // Area shape coordinates still use independent y,z. Keep all other
    // sample groups aligned, including fallback and mesh-light selection.
    if (paired && (FC_FOG_MODE!=0u || P.grid_steps>0u || P.liquid_extent.w>0.f))
        u1=min(0.99999994f,u.x*float(P.n_sel)-float(idx));
    bool bounded=FC_FOG_MODE!=0u || local_fog(P);
    float2 seg = bounded ? fog_segment(P,o,d,t_geo) : float2(0.f,t_geo);
    if (seg.y <= seg.x) return false;
    float t = 0.f, inv_pdf = 0.f;
    if (paired && c.lights[idx].has_spot != 0u && c.lights[idx].a.w == 0.f) {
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
        (FC_FOG_MODE>=2u || (FC_FOG_MODE==0u && (!bounded || P.grid_steps>0u || (P.liquid_extent.w>0.f && u0<0.5f))))) {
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
    if (paired) return sample_emitter(c,pv,u,idx,1.f/float(P.n_sel),ls);
    return sample_light(c,pv,u,ls,float3(0.f),s,false,GuideLobe{float3(0.f),1.f,0.f});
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
inline bool path_step(thread const Accels &accel, thread const Ctx &c, thread PathState &st, thread Sampler &s) {
    if (st.guard >= 64) return false;
    st.guard += 1;
    constant Params &P = *c.P;
    float3 o = st.o, d = st.d;
    {
        uint incoming_skip = st.skip_tri;
        HitG h = beauty_hit(accel, c, o, d, incoming_skip);
        st.skip_tri = 0xffffffffu;
        float t_geo = h.hit ? h.t : INFINITY;

        float3 sigma_t = FC_HAS_VOLUME ? (P.fog_color_density.xyz * P.fog_color_density.w) : float3(0.0f);
        bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.f || P.liquid_extent.w > 0.f);
        float interval_mass=-1.f;

        if (!st.camera_ray && st.mis_pdf >= 0.f) {
            for (uint li = 0; li < emitter_end(P); li++) {
                LightG l = c.lights[li];
                float t;
                AnalyticHit hit;
                if (l.kind != 0u) {
                    if (!round_light_hit(l, o, d, o - d * st.mis_distance, t_geo, hit)) continue;
                } else if (rect_intersect(o, d, l.a.xyz, l.b.xyz, l.c.xyz, l.a.w, l.b.w, l.d.xyz, t) && t < t_geo) {
                    float3 dummy;
                    float3 mis_o = o - d * st.mis_distance;
                    dummy = o + d * t;
                    float pdf_sa = rect_sample(mis_o, l.a.xyz, l.b.xyz, l.a.w, l.c.xyz, l.b.w, false, 0.0f, 0.0f, dummy);
                    hit = AnalyticHit{t, l.le.xyz, pdf_sa};
                } else continue;
                float lp = hit.pdf * light_sel_pdf(c, (o - d * st.mis_distance), li);
                float w = st.mis_pdf > 0.0f ? power_heuristic(st.mis_pdf, lp) : 1.0f;
                float3 clt = st.tp * hit.le * w;
                if (FC_HAS_VOLUME && local_fog(P) && st.bounce > 1u &&
                    roulette_depth(st.bounce, st.n_transp, st.mis_distance)) {
                    bool flight=!st.terminate_next && st.n_vol<P.volume_bounces && st.bounce<P.max_bounce;
                    clt = forward_emitter(c,o,d,hit.dist,st.tp,clt,sigma_t,flight);
                } else if (has_vol) {
                    clt *= fog_tr(c,sigma_t,o,d,hit.dist);
                }
                accumulate(c, l.group, st.L, clt, int(st.bounce) - 1);
                if (st.aov_open) {
                    st.albedo = st.aov_tp * min(hit.le, float3(4.0f));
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
                    if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                        float3 tr_med = fog_tr(c,sigma_t,pv,ls.dir,ls.dist);
                        if (maxc(tr_med) > 1e-6f) {
                            float tmax = ls.dist * (1.0f - 1e-4f);
                            float vis = shadow_tr(accel, c, pv, pv, ls.dir, tmax, 0xffffffffu, P.transport.transparent-st.n_transp);
                            if (vis > 0.0f) {
                                float ph = hg_phase(dot(d,ls.dir),phase_g);
                                accumulate(c, ls.group, st.L, st.tp * vol_w * tr_med * ls.le * (ph * vis / ls.pdf), int(st.bounce));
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
            if (FC_HAS_TEXTURE && st.camera_ray && c.texscene->bg.x!=0xffffffffu) {
                float k=max(dot(d,P.fwd.xyz),1e-6f);
                le=sample_image(c,c.texscene->bg.x,float2(.5f+.5f*dot(d,P.right.xyz)/(k*P.half_w),.5f-.5f*dot(d,P.up.xyz)/(k*P.half_h))).xyz;
            }
            float w = 1.0f;
            if (st.mis_pdf < 0.f && P.env_entry >= 0) w = 0.f;
            if (!st.camera_ray && st.mis_pdf > 0.0f && P.env_entry >= 0) {
                w = power_heuristic(st.mis_pdf, env_pdf(c, d) * light_sel_pdf(c, o - d * st.mis_distance, uint(P.env_entry)));
            }
            accumulate(c, 0u, st.L, st.tp * le * w, int(st.bounce) - 1);
            if (st.aov_open) st.albedo = st.aov_tp * min(le, float3(4.0f));
            return false;
        }

        TriG tri = c.tris[h.tri];
        device const MatG &m = c.mats[tri.mat];
        float3 p = surface_point(c, o, d, h.t, h.tri, h.u, h.v);
        bool paired = FC_HAS_TRANSMISSION && is_paired_hit(c,incoming_skip,h.tri,h.t,p);
        if (st.camera_ray) st.prim_depth = min(h.t, 65000.0f);
        st.path_len += h.t;
        float3 wi = -d;
        float3 gn = tri.gn.xyz;
        bool backfacing = dot(gn, wi) < 0.0f;
        float3 ng = backfacing ? -gn : gn;
        float wgt = 1.0f - h.u - h.v;
        float3 nraw = wgt * float3(tri.n0.xyz) + h.u * float3(tri.n1.xyz) + h.v * float3(tri.n2.xyz);
        float nl = length(nraw);
        float3 n = nl > 1e-7f ? nraw / nl : gn;

        bool rr = roulette_depth(st.bounce, st.n_transp, st.mis_distance);
        uint shadow_depth = st.n_transp;
        float coverage = 1.f;
        bool shadow_only = false;
        if (FC_HAS_TRANSPARENT) {
            float transparency = texture_alpha(c,h.tri,h.u,h.v);
            coverage = nee_coverage(P, transparency, st.bounce);
            if (transparency > 0.0f) {
                float ua = next1(s);
                if (ua < transparency) {
                    if (FC_HAS_VOLUME && rr && !survive_surface(st.tp, s, interval_mass)) return false;
                    st.n_transp += 1;
                    shadow_only = coverage < 1.f && !st.terminate_next;
                    if (!shadow_only && st.n_transp > P.transport.transparent) return false;
                    st.mis_distance += h.t;
                    if (FC_HAS_TRANSMISSION && tri.gn.w>1.5f) {
                        TriV tv=c.triv[h.tri];
                        st.o=tv.v0.xyz+h.u*tv.e1.xyz+h.v*tv.e2.xyz;
                        st.skip_tri=h.tri|EXACT_SURFACE_BIT|SOURCE_ALPHA_BIT;
                    } else {st.o = p;st.skip_tri = h.tri;}
                    if (!shadow_only) return true;
                }
            }
        }

        if (!shadow_only && FC_HAS_TEXTURE && st.camera_ray && st.raster_depth<0.f && c.texscene->fog.w>0.f) st.raster_depth=st.path_len*dot(d,P.fwd.xyz);
        float3 base = m.base.xyz;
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
        if(FC_HAS_TEXTURE)sample_surface(c,h.tri,h.u,h.v,base,rough,metal,emission,n,unlit);
        if (backfacing) n = -n;

        float blur_pdf = P.transport.inv_blur * st.min_ray_pdf;
        float blur = NB_BLUR && P.transport.inv_blur > 0.f && blur_pdf < 1.0f ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

        Aov aov;
        aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
        Closure cl = build_closure(P.transport.directional != 0, st.diffuse_ray ? P.transport.caustics : 3u, m, c.tab, base, rough, n, ng, wi, backfacing, blur, st.aov_open, aov, metal, emission, unlit);

        if(!shadow_only && FC_HAS_RASTER && st.camera_ray && !is_zero(P.raster_lighting.xyz) && !unlit)
            accumulate(c, 0u, st.L, st.tp*P.raster_lighting.xyz*base*(1.f-metal)*(1.f-m.p1.z),int(st.bounce)-1);
        if (!shadow_only && !is_zero(cl.emission) && (!FC_HAS_RASTER || (uint(P.raster_lighting.w)&1u)==0u || st.camera_ray)) {
            float w = 1.0f;
            if (!st.camera_ray && st.mis_pdf != 0.0f && P.mesh_entry >= 0) {
                uint mli = c.tri_to_mesh[h.tri];
                if (mli != 0xffffffffu) {
                    MeshL ml = c.meshl[mli];
                    float pm = ml.pm;
                    float cos_l = max(fabs(dot(gn, d)), 1e-6f);
                    float dist = h.t + st.mis_distance;
                    float lp = light_sel_pdf(c, o - d * st.mis_distance, uint(P.mesh_entry)) * pm / ml.area * dist * dist / cos_l;
                    w = st.mis_pdf < 0.f ? 0.f : power_heuristic(st.mis_pdf, lp);
                }
            }
            accumulate(c, 1u, st.L, st.tp * cl.emission * w, int(st.bounce) - 1);
        }

        if (!shadow_only && st.aov_open) {
            if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w || maxc(cl.emission) > 0.0f) {
                st.albedo = st.aov_tp * min(aov.diff_alb + cl.emission, float3(4.0f));
                st.normal = safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n);
                st.aov_open = false;
            } else {
                st.aov_tp *= aov.spec_alb;
            }
        }

        if (st.terminate_next) return false;

        if (!shadow_only && rr && !survive_surface(st.tp, s, interval_mass)) return false;

        if (cl.n == 0) return shadow_only && st.n_transp <= P.transport.transparent;

        bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
        // Sampling a local shadow must not advance the transmitted ray.
        Sampler draw = s;
        float3 direct_tp = st.tp;
        if (shadow_only && !FC_HAS_VOLUME && rr && !survive_surface(direct_tp, draw, interval_mass)) return st.n_transp <= P.transport.transparent;
        float4 u_light = next4(draw, c.sobol);
        float4 u_bsdf = next4(draw, c.sobol);

        LightSample ls;
        if (sample_light(c, p, u_light, ls, n, draw,st.camera_ray,GuideLobe{wi,rough,metal})) {
            if ((!shadow_only || !ls.mis) && ls.pdf > 0.0f && !is_zero(ls.le)) {
                float4 fe = eval_closure(cl, wi, ls.dir);
                if (!ls.mis) fe.xyz *= coverage;
                if (!is_zero(fe.xyz)) {
                    float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                    float tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : INFINITY;
                    float3 tr_med = has_vol ? fog_tr(c,sigma_t,p,ls.dir,ls.dist) : float3(1.0f);
                    if (maxc(tr_med) > 1e-6f) {
                        float vis = shadow_tr(accel, c, p, so, ls.dir, tmax, h.tri, P.transport.transparent-shadow_depth);
                        if (vis > 0.0f) {
                            float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            accumulate(c, ls.group, st.L, direct_tp * tr_med * fe.xyz * ls.le * (vis * w / ls.pdf), int(st.bounce));
                        }
                    }
                }
            }
        }

        if (shadow_only) return st.n_transp <= P.transport.transparent;
        s = draw;
        if (direct_only)return false;
        float3 wo, f; float pdf; uint label;
        if (!sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label)) return false;
        st.tp *= f * (1.0f / pdf);
        if (maxc(st.tp) <= 0.0f || !isfinite(st.tp.x)) return false;
        st.bounce += 1;
        if (st.bounce > P.max_bounce) st.terminate_next = true;
        if (label == L_DIFFUSE) { st.n_diff += 1; if (st.n_diff > P.transport.diffuse) st.terminate_next = true; }
        else if (label == L_GLOSSY || label == L_MIRROR) { st.n_gloss += 1; if (!NB_REF && st.n_gloss > P.transport.glossy) st.terminate_next = true; }
        else { st.n_trans += 1; if (st.n_trans > P.transport.transmission) st.terminate_next = true; }
        st.mis_pdf = (label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR) ? 0.f : pdf;
        st.mis_distance = 0.0f;
        if (label != L_STRAIGHT && label != L_REFRACT && label != L_MIRROR) st.min_ray_pdf = min(st.min_ray_pdf, pdf);
        st.diffuse_ray = label == L_DIFFUSE;
        st.camera_ray = false;
        // At edges keep the existing numerical offset to avoid hitting a
        // neighboring triangle of the same surface due to rounding.
        if (FC_HAS_TRANSMISSION && ((m.p1.z > WEIGHT_CUTOFF && tri.gn.w>0.5f) || paired) && h.tri < SURFACE_TRI_MASK &&
            min(1.0f - h.u - h.v, min(h.u, h.v)) > 2e-7f) {
            TriV tv = c.triv[h.tri];
            st.o = tv.v0.xyz + h.u * tv.e1.xyz + h.v * tv.e2.xyz;
            st.skip_tri = h.tri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & 2u)) ? SOURCE_ALPHA_BIT : 0u);
        } else {
            st.o = offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
            st.skip_tri = departure_id(P, h.tri);
        }
        st.d = wo;
    }
    return true;
}

inline float filter_offset(device const float *t, float u) {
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
    float sx = (2.0f * (float(fp.x) + 0.5f) / W - 1.0f) * P.half_w;
    float sy = (1.0f - 2.0f * (float(fp.y) + 0.5f) / H) * P.half_h;
    float3 o = P.eye.xyz;
    float3 d = safe_normalize(P.fwd.xyz + P.right.xyz * sx + P.up.xyz * sy);
    HitG center = closest_hit_fast(A, c, o, d, 0xffffffffu);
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
        float fx = float(fp.x) + 0.5f + filter_offset(ftab, uc.x);
        float fy = float(fp.y) + 0.5f + filter_offset(ftab, uc.y);
        sx = (2.0f * fx / W - 1.0f) * P.half_w;
        sy = (1.0f - 2.0f * fy / H) * P.half_h;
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
        float sx = (2.0f * (float(fp.x) + 0.5f) / film_size(P).x - 1.0f) * P.half_w;
        float sy = (1.0f - 2.0f * (float(fp.y) + 0.5f) / film_size(P).y) * P.half_h;
        float3 d = safe_normalize(P.fwd.xyz + P.right.xyz * sx + P.up.xyz * sy);
        HitG hit = closest_hit_fast(A,c,P.eye.xyz,d,0xffffffffu);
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
        float fx = float(gid.x) + 0.5f + filter_offset(ftab, uc.x);
        float fy = float(gid.y) + 0.5f + filter_offset(ftab, uc.y);
        sx = (2.0f * fx / W - 1.0f) * P.half_w;
        sy = (1.0f - 2.0f * fy / H) * P.half_h;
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
        float sx = (2.f * (float(px) + 0.5f) / float(P.width) - 1.f) * P.half_w;
        float sy = (1.f - 2.f * (float(py) + 0.5f) / float(P.height)) * P.half_h;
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
    float fx = float(px) + 0.5f + filter_offset(ftab, uc.x);
    float fy = float(py) + 0.5f + filter_offset(ftab, uc.y);
    float sx = (2.0f * fx / W - 1.0f) * P.half_w;
    float sy = (1.0f - 2.0f * fy / H) * P.half_h;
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
    path_init(st, o, d);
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
        for (uint k = 0; k < P.sample_count; k++) {
            uint si = P.sample_start + k + (P.guide_mode >> 16);
            if ((P.guide_mode & 0x100u) && si < uint(acc_a[idx].w)) continue;
            Sampler s = sampler_new(px, py, P.seed, si);
            float4 uc = next4(s, sobol_t);
            float fx = float(px) + 0.5f + filter_offset(ftab, uc.x);
            float fy = float(py) + 0.5f + filter_offset(ftab, uc.y);
            float sx = (2.0f * fx / W - 1.0f) * P.half_w;
            float sy = (1.0f - 2.0f * fy / H) * P.half_h;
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
            path_init(st, o, d);
            while (path_step(A, c, st, s)) {}
            if(FC_HAS_TEXTURE && st.raster_depth>=0.f){
                float4 f=c.texscene->fog;float z=st.raster_depth;float a;
                if(f.z>0.f)a=1.f-exp(-pow(f.z*z,2.f));
                else {float t=clamp((z-f.x)/max(f.y-f.x,1e-6f),0.f,1.f);a=t*t*(3.f-2.f*t);}
                st.L=mix(st.L,c.texscene->fog_color.xyz,a);
            }
            sc += st.L; sa += st.albedo; sn += st.normal;
            if (FC_ADAPTIVE && (popcount(si & 0xaaaaaaaau)&1u)) class_a+=st.L;
            float lum = 0.2126f * st.L.x + 0.7152f * st.L.y + 0.0722f * st.L.z;
            sum_lum2 += lum * lum;
            sum_depth += st.prim_depth;
            n_done += 1.0f;
        }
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
            float fx = float(px) + 0.5f + filter_offset(ftab, uc.x);
            float fy = float(py) + 0.5f + filter_offset(ftab, uc.y);
            float sx = (2.0f * fx / W - 1.0f) * P.half_w;
            float sy = (1.0f - 2.0f * fy / H) * P.half_h;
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
            rays[pid].o_skip = float4(o, as_type<float>(0xffffffffu));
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
        if(FC_HAS_TRANSPARENT && collect_flights(P) && guard==0u)
            flight_history[FLIGHT_ROWS*P.width*P.height+pid]=0.f;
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
        c.density = density;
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
            bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.f || P.liquid_extent.w > 0.f);
            float interval_mass=-1.f;

            if (!camera_ray && mis_pdf >= 0.f) {
                for (uint li = 0u; li < emitter_end(P); li++) {
                    LightG l = lights[li];
                    float t;
                    AnalyticHit hit;
                    if (l.kind != 0u) {
                        if (!round_light_hit(l, o, d, o - d * mis_distance, t_geo, hit)) continue;
                    } else if (rect_intersect(o, d, l.a.xyz, l.b.xyz, l.c.xyz, l.a.w, l.b.w, l.d.xyz, t) && t < t_geo) {
                        float3 dummy;
                        float3 mis_o = o - d * mis_distance;
                        dummy = o + d * t;
                        float pdf_sa = rect_sample(mis_o, l.a.xyz, l.b.xyz, l.a.w, l.c.xyz, l.b.w, false, 0.0f, 0.0f, dummy);
                        hit = AnalyticHit{t, l.le.xyz, pdf_sa};
                    } else continue;
                    float lp = hit.pdf * light_sel_pdf(c, (o - d * mis_distance), li);
                    float w = mis_pdf > 0.0f ? power_heuristic(mis_pdf, lp) : 1.0f;
                    float3 clt = tp * hit.le * w;
                    if (FC_HAS_VOLUME && local_fog(P) && bounce > 1u &&
                        roulette_depth(bounce, n_transp, mis_distance)) {
                        bool flight=FC_FOG_MODE==0u && !terminate_next && n_vol<P.volume_bounces && bounce<P.max_bounce;
                        clt = forward_emitter(c,o,d,hit.dist,tp,clt,sigma_t,flight);
                    } else if (has_vol) {
                        clt *= fog_tr(c,sigma_t,o,d,hit.dist);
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
                    float3 pv, vol_w; LightSample ls; float phase_g;
                    if (volume_nee(c,o,d,t_geo,u0,u1,u_light,s,pv,vol_w,ls,phase_g)) {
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
                    bool guided=FC_HAS_TRANSPARENT && bounce==0u && (P.guide_mode&FLIGHT_GUIDE);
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

            bool rr = roulette_depth(bounce, n_transp, mis_distance);
            uint shadow_depth = n_transp;
            float coverage = 1.f;
            bool shadow_only = false;
            if (FC_HAS_TRANSPARENT) {
                float transparency = m.p2.y;
                coverage = nee_coverage(P, transparency, bounce);
                if (transparency > 0.0f) {
                    float ua = next1(s);
                    if (ua < transparency) {
                        if (FC_HAS_VOLUME && rr && !survive_surface(tp, s, interval_mass)) break;
                        n_transp += 1u;
                        shadow_only = coverage < 1.f && !terminate_next;
                        if (!shadow_only && n_transp > P.transport.transparent) break;
                        mis_distance += wh.x;
                        if (FC_HAS_TRANSMISSION && tri.gn.w>1.5f) {
                            TriV tv=c.triv[htri];
                            o=tv.v0.xyz+wh.y*tv.e1.xyz+wh.z*tv.e2.xyz;
                            next_skip=htri|EXACT_SURFACE_BIT|SOURCE_ALPHA_BIT;
                        } else {o=p;next_skip=htri;}
                        alive = n_transp <= P.transport.transparent;
                        if (!shadow_only) break;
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

            Aov aov;
            aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
            Closure cl = build_closure(P.transport.directional != 0, diffuse_ray ? P.transport.caustics : 3u, m, tab, base, rough, n, ng, wi, backfacing, blur, aov_open, aov, m.p1.x, m.emis.xyz, false);

            if(!shadow_only && FC_HAS_RASTER && camera_ray && !is_zero(P.raster_lighting.xyz))
                add_clamped(P, L_add,tp*P.raster_lighting.xyz*base*(1.f-m.p1.x)*(1.f-m.p1.z),int(bounce)-1);
            if (!shadow_only && !is_zero(cl.emission) && (!FC_HAS_RASTER || (uint(P.raster_lighting.w)&1u)==0u || camera_ray)) {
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

            if (!shadow_only && aov_open) {
                if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w || maxc(cl.emission) > 0.0f) {
                    outs[pid].alb = half4(half3(aov_tp * min(aov.diff_alb + cl.emission, float3(4.0f))), 0.0h);
                    outs[pid].nrm.xyz = half3(safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n));
                    aov_open = false;
                } else {
                    aov_tp *= aov.spec_alb;
                }
            }

            if (terminate_next) break;

            if (!shadow_only && rr && !survive_surface(tp, s, interval_mass)) break;

            if (cl.n == 0) break;

            bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
            // Sampling a local shadow must not advance the transmitted ray.
            Sampler draw = s;
            float3 direct_tp = tp;
            if (shadow_only && !FC_HAS_VOLUME && rr && !survive_surface(direct_tp, draw, interval_mass)) break;
            float4 u_light = next4(draw, sobol_t);
            float4 u_bsdf = next4(draw, sobol_t);

            LightSample ls;
            if (sample_light(c, p, u_light, ls, n, draw,camera_ray,GuideLobe{wi,rough,m.p1.x})) {
                if ((!shadow_only || !ls.mis) && ls.pdf > 0.0f && !is_zero(ls.le)) {
                    float4 fe = eval_closure(cl, wi, ls.dir);
                    if (!ls.mis) fe.xyz *= coverage;
                    if (!is_zero(fe.xyz)) {
                        float3 tr_med = has_vol ? fog_tr(c,sigma_t,p,ls.dir,ls.dist) : float3(1.0f);
                        if (maxc(tr_med) > 1e-6f) {
                            float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            float3 contrib = direct_tp * tr_med * fe.xyz * ls.le * (w / ls.pdf);
                            if (maxc(contrib) > 1e-6f) {
                                float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                                float tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : INFINITY;
                                sh.so_tmax = float4(so, tmax);
                                sh.d_pid = float4(ls.dir, as_type<float>(pid));
                                sh.c_bclamp = float4(contrib, as_type<float>((bounce & 0xffu) | (shadow_depth << 8)));
                                sh_p = float4(p, as_type<float>(htri));
                                emit_shadow = true;
                            }
                        }
                    }
                }
            }

            if (shadow_only) break;
            s = draw;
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
                next_skip = htri | EXACT_SURFACE_BIT | ((m.p2.y > 0.0f || (m.flags & 2u)) ? SOURCE_ALPHA_BIT : 0u);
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
                      device float4 *flight_history [[buffer(10)]],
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
    float3 sp = FC_HAS_TRANSPARENT ? shadows_p[tid].xyz : float3(0.0f);
    uint skip_tri = (FC_HAS_TRANSPARENT || (FC_SOURCE_QUERY && P.precise_hit)) ? as_type<uint>(shadows_p[tid].w) : 0xffffffffu;
    // A shadow ray inherits the transparent bounce count of its parent path.
    uint counts = as_type<uint>(sh.c_bclamp.w);
    float vis = shadow_tr(A, c, sp, sh.so_tmax.xyz, sh.d_pid.xyz, sh.so_tmax.w, skip_tri,
                          P.transport.transparent - min((counts >> 8)&0xffu, P.transport.transparent));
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
                // Only one primary volume shadow can be emitted per step.
                // Its light is scattered even on a transmitted continuation.
                if(FC_HAS_TRANSPARENT && (counts&0x80000000u))
                    flight_history[FLIGHT_ROWS*P.width*P.height+pid].xyz+=cc;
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
    float4 guide=0.f,energy=0.f;
    for (uint k = k0; k < k1; k++) {
        WfOut o = outs[k * npx + lane_idx];
        if (o.L.w > 0.5f) {
            float3 c = o.L.xyz;
            if(collect_flights(P)){
                bool transmitted=o.L.w>=1.f;
                float3 scattered=transmitted?acc_h[FLIGHT_ROWS*npx+k*npx+lane_idx].xyz:c;
                guide+=float4(scattered,max(o.L.w-1.f,0.f));
                energy+=float4(c,transmitted?1.f:0.f);
            }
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
    if(collect_flights(P)){
        uint p=2u*idx;
        if(first) {acc_h[p]=guide; acc_h[p+1u]=energy;}
        else {acc_h[p]+=guide; acc_h[p+1u]+=energy;}
    }
    // A guided liquid pilot reserves this binding for per-pixel flight
    // history. Do not overwrite it with the ordinary half-buffer sum.
    if((P.guide_mode&0x800u) && !(P.guide_mode&FLIGHT_GUIDE)){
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
            float fx = float(px) + 0.5f + filter_offset(ftab, uc.x);
            float fy = float(py) + 0.5f + filter_offset(ftab, uc.y);
            float sx = (2.0f * fx / W - 1.0f) * P.half_w;
            float sy = (1.0f - 2.0f * fy / H) * P.half_h;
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
            rays[pid].o_skip = float4(o, as_type<float>(0xffffffffu));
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
    float3 c=sum[i].xyz;
    if (P.guide_mode & 0x4000u) {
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
            for(int y=-21; y<=21 && !glint; y+=3)
                for(int x=-21; x<=21; x+=3) {
                    if(max(abs(x),abs(y))<=6) continue;
                    int2 q=p+int2(x,y);
                    if(any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                    float4 v=sum[uint(q.y)*P.width+uint(q.x)];
                    if(maxc(v.xyz)<=max(768.f,4.f*n)) continue;
                    float Y=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                    if(Y*Y<5.f*v.w){glint=true; break;}
                }
            // A grazing reflection can be a series of moderate, sparse
            // events on a thin line. Require distinct evidence on the
            // same axis outside the dilation footprint. Save this decision
            // from the pilot only, as for an isolated high-energy event.
            uint aligned=0;
            for (int k=0; k<4 && !glint; ++k) {
                int2 axis=k==0 ? int2(1,0) : int2(k==1 ? 0 : k==2 ? 1 : -1,1);
                uint hits=0;
                for (int j=-13; j<=13; ++j) {
                    if (abs(j)<3) continue;
                    int2 q=p+j*axis;
                    if (any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                    float4 v=sum[uint(q.y)*P.width+uint(q.x)];
                    if (maxc(v.xyz)<=max(64.f,0.5f*n)) continue;
                    float Y=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                    if (Y*Y<5.f*v.w && ++hits>=3u) { glint=true; break; }
                }
                aligned=max(aligned,hits);
            }
            own[i]=glint ? 0u : (aligned>=2u || (stable>=3u && noisy>=8u) ? 2u : 1u);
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
        // guide discontinuities. Dilate afterwards with the ordinary mask.
        float3 a = aov[i].xyz / n;
        float3 normal = normals[i].xyz / n;
        float z = normals[i].w / n;
        uint x=i % P.width, y=i / P.width;
        bool detail=false;
        for (uint k=0u;k<4u;++k){
            uint j= k==0u ? (x>1?i-2u:i) : k==1u ? (x+2u<P.width?i+2u:i) :
               k==2u ? (y>1?i-2u*P.width:i) : (y+2u<P.height?i+2u*P.width:i);
            float other=max(aov[j].w,1.f);
            float3 dn=normals[j].xyz/other - normal;
            float3 da=aov[j].xyz/other - a;
            detail=detail || dot(dn,dn)>0.0004f || dot(da,da)>0.0009f
                || abs(normals[j].w/other - z)>0.04f*max(abs(z),1e-6f);
        }
        // A polished face can sit between edges while its normal, depth
        // and base colour stay constant. For focused homogeneous fog,
        // detect rare reflections on the completed receiver pass. Only
        // read neighbours two pixels away: subsequent 3x3 dilation can
        // never let this pixel's radiance choose its own denominator.
        // This pipeline is compiled once, without function constants.
        if (P.fog_color_density.w>0.f && maxc(P.fog_color_density.xyz)>0.f &&
            P.grid_steps==0u && !detail && n>=64.f) {
            int2 p=int2(x,y);
            for(uint k=0u;k<4u;++k) {
                int2 axis=k<2u ? int2(2,0) : int2(0,2);
                int2 q=p+((k&1u)!=0u ? axis : -axis);
                if(any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                uint j=uint(q.y)*P.width+uint(q.x);
                float samples=aov[j].w;
                if(samples<n)continue;
                float4 v=sum[j];
                float Y=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                float sse=max(0.f,v.w-Y*Y/samples);
                if(sse>0.8f*(Y+0.001f*samples)){detail=true; break;}
            }
        }
        if(P.grid_steps>0u && !detail) {
            // A bright shaft in free space has no normal discontinuity.
            // Collect evidence outside the 3x3 dilation footprint.
            float3 light=0.f;
            uint count=0, variable=0;
            for(int j=-3;j<=3;j+=3) for(int k=-3;k<=3;k+=3) {
                int2 q=int2(x,y)+int2(k,j);
                if ((!j && !k) || any(q<0) || q.x>=int(P.width) || q.y>=int(P.height)) continue;
                float4 v=sum[uint(q.y)*P.width+uint(q.x)];
                light+=v.xyz;
                // First-order variance after a square-root transfer is
                // proportional to Var(Y)/mean(Y). A dim shaft can have
                // a heavy tail even though its mean is well below white.
                // One extreme sample must not select the entire patch.
                float Y=dot(v.xyz,float3(0.2126f,0.7152f,0.0722f));
                float sse=max(0.f,v.w-Y*Y/n);
                variable+=uint(sse>0.5f*(Y+0.001f*n));
                count++;
            }
            detail=maxc(light)>float(count)*n*1.1f || (count>0u && variable*2u>=count);
        }
        if (P.guide_mode & 0x8000u)
            detail = detail || half_sum[i].w>0.f || maxc(c)>0.00010f*n;
        own[i]=detail ? 0u : 1u;
        return;
    }
    float3 d=abs(c-2.f*half_sum[i].xyz);
    float err=(d.x+d.y+d.z)/n/(1e-4f+sqrt(max((c.x+c.y+c.z)/n,0.f)));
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
