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
constant bool FC_STUDIO_FLUX [[function_constant(9)]];
constant bool FC_TABLE [[function_constant(15)]];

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

// A zero-extinction component passes even at infinite distance.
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
        bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.0f);

        if (!st.camera_ray) {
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
                float lp = hit.pdf * light_sel_pdf(c, o - d * st.mis_distance, li);
                float w = st.mis_pdf > 0.0f ? power_heuristic(st.mis_pdf, lp) : 1.0f;
                float3 clt = st.tp * hit.le * w;
                if (has_vol) {
                    clt *= fog_transmittance(sigma_t, hit.dist);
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
                float t_vol; float3 vol_w;
                if (sample_vol_distance(c, o, d, t_geo, u0, u1, t_vol, vol_w)) {
                    float3 pv = o + d * t_vol;
                    LightSample ls;
                    if (sample_light(c, pv, u_light, ls, float3(0.f), s,false,GuideLobe{float3(0.f),1.f,0.f})) {
                        if (ls.pdf > 0.0f && isfinite(ls.dist) && !is_zero(ls.le)) {
                            float3 tr_med = exp(-sigma_t * ls.dist);
                            if (maxc(tr_med) > 1e-6f) {
                                float tmax = ls.dist * (1.0f - 1e-4f);
                                float vis = shadow_tr(accel, c, pv, pv, ls.dir, tmax, 0xffffffffu, P.transport.transparent-st.n_transp);
                                if (vis > 0.0f) {
                                    float ph = hg_phase(dot(d, ls.dir), P.fog_anisotropy);
                                    if (ls.mis && st.n_vol < P.transport.volume) ph *= power_heuristic(ls.pdf, ph);
                                    accumulate(c, ls.group, st.L, st.tp * vol_w * tr_med * ls.le * (ph * vis / ls.pdf), int(st.bounce));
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
            if (FC_HAS_TEXTURE && st.camera_ray && c.texscene->bg.x!=0xffffffffu) {
                float k=max(dot(d,P.fwd.xyz),1e-6f);
                le=sample_image(c,c.texscene->bg.x,float2(.5f+.5f*dot(d,P.right.xyz)/(k*P.half_w),.5f-.5f*dot(d,P.up.xyz)/(k*P.half_h))).xyz;
            }
            float w = 1.0f;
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

        if (FC_HAS_TRANSPARENT) {
            float transparency = texture_alpha(c,h.tri,h.u,h.v);
            if (transparency > 0.0f) {
                float ua = next1(s);
                if (ua < transparency) {
                    st.n_transp += 1;
                    if (st.n_transp > P.transport.transparent) return false;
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
        float blur = NB_BLUR && P.transport.inv_blur > 0.f && blur_pdf < 1.0f && (P.transport.directional || !sharp_caustics(P)) ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

        Aov aov;
        aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
        Closure cl = build_closure(P.transport.directional != 0, st.diffuse_ray ? P.transport.caustics : 3u, m, c.tab, base, rough, n, ng, wi, backfacing, blur, st.aov_open, aov, metal, emission, unlit);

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
                    float lp = light_sel_pdf(c, o - d * st.mis_distance, uint(P.mesh_entry)) * pm / ml.area * dist * dist / cos_l;
                    w = power_heuristic(st.mis_pdf, lp);
                }
            }
            accumulate(c, 1u, st.L, st.tp * cl.emission * w, int(st.bounce) - 1);
        }

        if (st.aov_open) {
            if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w || maxc(cl.emission) > 0.0f) {
                st.albedo = st.aov_tp * min(aov.diff_alb + cl.emission, float3(4.0f));
                st.normal = safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n);
                st.aov_open = false;
            } else {
                st.aov_tp *= aov.spec_alb;
            }
        }

        if (st.terminate_next) return false;

        if (st.bounce > 1) {
            float prob = min(sqrt(maxc(st.tp)), 1.0f);
            if (prob <= 0.0f) return false;
            if (prob < 1.0f) {
                if (next1(s) >= prob) return false;
                st.tp *= 1.0f / prob;
            }
        }

        if (cl.n == 0) return false;

        bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
        bool delta = delta_glass(P, cl);
        float4 u_light = next4(s, c.sobol);
        float4 u_bsdf = next4(s, c.sobol);

        LightSample ls;
        if (!delta && sample_light(c, p, u_light, ls, n, s,st.camera_ray,GuideLobe{wi,rough,metal})) {
            if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                float4 fe = eval_closure(cl, wi, ls.dir);
                if (!is_zero(fe.xyz)) {
                    float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                    float tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : INFINITY;
                    float3 tr_med = has_vol ? fog_transmittance(sigma_t, ls.dist) : float3(1.0f);
                    if (maxc(tr_med) > 1e-6f) {
                        float vis = shadow_tr(accel, c, p, so, ls.dir, tmax, h.tri, P.transport.transparent-st.n_transp);
                        if (vis > 0.0f) {
                            float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            accumulate(c, ls.group, st.L, st.tp * tr_med * fe.xyz * ls.le * (vis * w / ls.pdf), int(st.bounce));
                        }
                    }
                }
            }
        }

        if (direct_only)return false;
        float3 wo, f; float pdf; uint label;
        if (delta) {
            if (!sample_delta_glass(cl, wi, u_bsdf.w, wo, f, pdf, label)) return false;
        } else if (!sample_closure(c, cl, wi, u_bsdf, p, P.glass_guide, wo, f, pdf, label)) return false;
        st.tp *= f * (1.0f / pdf);
        if (maxc(st.tp) <= 0.0f || !isfinite(st.tp.x)) return false;
        st.bounce += 1;
        if (st.bounce > P.max_bounce) st.terminate_next = true;
        if (label == L_DIFFUSE) { st.n_diff += 1; if (st.n_diff > P.transport.diffuse) st.terminate_next = true; }
        else if (label == L_GLOSSY || label == L_MIRROR) { st.n_gloss += 1; if (!NB_REF && st.n_gloss > P.transport.glossy) st.terminate_next = true; }
        else { st.n_trans += 1; if (st.n_trans > P.transport.transmission) st.terminate_next = true; }
        bool discrete = delta || label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR;
        st.mis_pdf = discrete ? 0.f : pdf;
        st.mis_distance = 0.0f;
        if (!discrete) st.min_ray_pdf = min(st.min_ray_pdf, pdf);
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
    float3 x,y;
    make_frame(l.n,x,y);
#if NB_RECIPROCAL
    float2 loss=(zero_loss || cl.directional)?float2(0.f):(sliced?studio_loss(row,ci,l.eta):residual_energy(cl.tab,l,ci));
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
    if(zero_loss || cl.directional)return true;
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
        Lobe gl;gl.kind=K_GLASS;gl.alpha=alpha;gl.eta=eta;gl.tint=sqrt(max(mat.base.xyz,float3(0.f)));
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
            cl.directional=P.transport.directional!=0u;
            cl.caustics=3u;
            cl.ng=ng;
            cl.lobes[0].alpha=alpha;
            cl.lobes[0].eta=eta;
            cl.lobes[0].n=ns;
            cl.lobes[0].tint=sqrt(m.base.xyz);
#if NB_RECIPROCAL
            cl.n=1u;cl.tab=tab;
            cl.lobes[0].kind=K_GLASS;cl.lobes[0].sw=1.f;
            cl.lobes[0].weight=cl.directional ?
                glass_energy_multiplier(tab,alpha,max(dot(ns,-d),0.f),eta,cl.lobes[0].tint,true) : float3(1.f);
#else
            cl.lobes[0].weight=glass_energy_multiplier(tab,alpha,max(dot(ns,-d),0.f),eta,cl.lobes[0].tint,cl.directional);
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
    float loss, mean_loss, transmission;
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
        Lobe l;l.alpha=m.alpha;l.tint=m.tint;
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

// An aligned 16-path packet has a common scrambled-index prefix.
// XOR the Sobol contribution of the high 28 bits just once. The four
// direction numbers for dimension 2 are full rank on their top nibble,
// and nested scrambling permutes those 16 cells. Thus comparing the
// top nibble is exact, even for either subset of eight paths.
inline uint studio_packet(uint base,uint parity,uint rank,uint seed,constant uint *T) {
    uint scramble=hash_u32(hash_combine(seed,0u));
    uint zseed=hash_u32(hash_combine(scramble,3u));
    uint prefix=sobol(T,nus(base,scramble)&~15u,2u);
    uint mask=0u;
    uint cells[8];
    #pragma unroll
    for(uint k=0u;k<8u;k++) {
        uint slot=(k&1u)|((k&6u)<<1u)|((parity^(k>>1u))&2u);
        uint idx=nus(base+slot,scramble);
        uint cell=nus(prefix^T[2048u+(idx&15u)],zseed)>>28u;
        cells[k]=cell;
        mask|=1u<<cell;
    }
    uint target=0u;
    #pragma unroll
    for(uint stride=8u;stride;stride>>=1u) {
        uint below=popcount(mask&((1u<<stride)-1u));
        if(rank>=below){target+=stride;mask>>=stride;rank-=below;}
    }
    uint k=0u;
    #pragma unroll
    for(uint i=1u;i<8u;i++)if(cells[i]==target)k=i;
    return (k&1u)|((k&6u)<<1u)|((parity^(k>>1u))&2u);
}

// Skip unused coordinates without shifting the Owen dimension or
// replacing the two VNDF samples. A new glass chain still draws w.
inline float4 studio_chain(thread Sampler &s,constant uint *T,float carry) {
    uint seed=hash_u32(hash_combine(s.pixel_seed,s.group++));
    uint idx=nus(s.sample_index,seed);
    float y=to_unit(nus(sobol(T,idx,1u),hash_u32(hash_combine(seed,2u))));
    float z=to_unit(nus(sobol(T,idx,2u),hash_u32(hash_combine(seed,3u))));
    if(carry<0.f)carry=to_unit(nus(sobol(T,idx,3u),hash_u32(hash_combine(seed,4u))));
    return float4(0.f,y,z,carry);
}

// A continued path has the same virtual throughput, bounce budget and
// clamp as the stochastic survivor. Marginalize only *after* the clamp.
inline void studio_add(constant Params &P,thread float3 &L,float3 cc,int depth,float mass) {
    float3 value=0.f;
    add_clamped(P,value,cc,depth);
    L+=mass*value;
}

// Density of the actual piecewise-linear inverse CDF is the reciprocal
// of its segment width, up to a common constant. Exchange only between
// adjacent centres that straddle this film position. Both directions
// select the same unordered pair. Border pairs are disabled in gather.
inline float studio_transfer(device const float *ft, float u, float x) {
    if(!(abs(x)<1.f) || x==0.f)return 0.f;
    float other=x-copysign(1.f,x);
    if(other<ft[0] || other>=ft[1023])return 0.f;
    uint i=min(uint(u*1023.f),1022u),j=0u;
    #pragma unroll
    for(uint step=512u;step;step>>=1u) {
        if(ft[j+step]<=other)j+=step;
    }
    j=min(j,1022u);
    float a=ft[i+1u]-ft[i],b=ft[j+1u]-ft[j];
    return copysign(a/max(a+b,1.e-12f),x);
}

kernel void studio_eye(constant Params &P [[buffer(0)]],device atomic_uint *ctrl [[buffer(1)]],
    primitive_acceleration_structure accel [[buffer(2)]],device const TriG *tris [[buffer(3)]],
    device const TriV *triv [[buffer(4)]],device const MatG *mats [[buffer(5)]],
    device const uint *p2t [[buffer(6)]],constant LightG *lights [[buffer(7)]],
    constant uint *sobol_t [[buffer(8)]],device const float *tab [[buffer(9)]],
    device const float *ftab [[buffer(10)]],device const uint *active [[buffer(11)]],
    device WfOut *outs [[buffer(12)]],device const float4 *acc_a [[buffer(13)]],
    device const float4 *curves [[buffer(14)]],
    device half2 *flux_weights [[buffer(15),function_constant(FC_STUDIO_FLUX)]],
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
        uint k=FC_ADAPTIVE?studio_packet(base,parity,rank,s.pixel_seed,sobol_t):
                            studio_order<8u,true>(base|parity,rank,s.pixel_seed,sobol_t);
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
    float dx=filter_offset(ftab,uc.x),dy=filter_offset(ftab,uc.y);
    if(FC_STUDIO_FLUX)flux_weights[pid]=half2(studio_transfer(ftab,uc.x,dx),studio_transfer(ftab,uc.y,dy));
    float fx=float(film.x)+.5f+dx;
    float fy=float(film.y)+.5f+dy;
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
        // With one proposal per rectangle, n_j * p_j in the power
        // heuristic is the full solid-angle density for light j. The
        // same factor applies at its matching BSDF ray hit below.
        float inverse_choice=FC_SOURCE_QUERY?float(P.n_lights):1.f;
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
                    float lp=t*t/(max(1.e-10f,-dot(d,l.d.xyz))*l.a.w*l.b.w*inverse_choice);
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
        bool filter=NB_BLUR && !FC_HAS_TEXTURE && !sharp_caustics(P) && P.transport.inv_blur>0.f;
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
            cl.directional=FC_HAS_VOLUME;cl.caustics=3u;
#if NB_RECIPROCAL
            cl.tab=tab;
#endif
            Lobe l;l.sw=1.f;
            l.kind=K_GLASS;l.eta=eta;l.alpha=alpha;l.n=ns;
            l.tint=sqrt(cb);
#if NB_RECIPROCAL
            if(!FC_HAS_VOLUME)l.weight=1.f;
            else
#endif
            if(FC_HAS_TEXTURE) {
                float e=back?energy.y:energy.x;
                l.weight=1.f+row[TAB_RES+uint(back)].xyz*((1.f-e)/e);
            } else l.weight=glass_energy_multiplier(tab,a0,mu,eta,l.tint,cl.directional);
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
                Lobe metal_lobe;metal_lobe.tint=cb;metal_lobe.alpha=alpha;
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
            uint chosen=min(uint(ul.x*P.n_lights), P.n_lights-1u);
            for(uint k=0u;k<(FC_SOURCE_QUERY?1u:P.n_lights);k++) {
                uint j=FC_SOURCE_QUERY?chosen:k;
                // Shift each stratum on the unit torus. No extra Owen
                // dimensions or change to subsequent lobe samples.
                float2 uv_light=FC_SOURCE_QUERY?ul.yz:fract(ul.yz+float2(.375f,.625f)*float(k));
                LightG l=lights[j];
                float3 q=l.a.xyz+(uv_light.x-.5f)*l.a.w*l.b.xyz+(uv_light.y-.5f)*l.b.w*l.c.xyz;
                float3 r=q-p;
                float t2=dot(r,r);
                float3 ld=r*rsqrt(max(t2,1.e-16f));
                float ce=-dot(ld,l.d.xyz);
                if(ce>0.f && t2>1.e-12f) {
                    float lp=t2/(ce*l.a.w*l.b.w*inverse_choice);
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
        else if(FC_LIGHTMIX && strata && !delta)ub=studio_chain(s,sobol_t,carry);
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
            if (!camera_ray && !(mapped && bounce>start && bounce-start<=cap)) {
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
                    if (has_vol) {
                        clt *= fog_transmittance(sigma_t, hit.dist);
                    }
                    add_clamped(P, L_add, clt, int(bounce) - 1);
                    if (learned && P.sample_start < 32u && n_trans > 0u && n_diff == 1u &&
                        outs[pid].alb.w > 0.h) {
                        uint bin = uint(outs[pid].alb.w) - 1u;
                        caustic_record(caustic_tile(ctrl, fp, P.width), bin, clt);
                        outs[pid].alb.w = 0.h;
                    }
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
                                    sh_vol.so_tmax = float4(pv, ls.dist * (1.0f - 1e-4f));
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
            // A glossy floor can be nearly black for the whole pilot even
            // when its reflected glass has high variance. Mark the actual
            // reflected interface, not every pixel on the floor.
            if ((P.guide_mode & 0x400u) && !camera_ray && n_diff == 0u && m.p1.z > WEIGHT_CUTOFF)
                outs[pid].L.w = 2.0f;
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
            float blur = NB_BLUR && P.transport.inv_blur > 0.f && blur_pdf < 1.0f && (P.transport.directional || !sharp_caustics(P)) ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

            Aov aov;
            aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
            Closure cl = build_closure(P.transport.directional != 0, diffuse_ray ? P.transport.caustics : 3u, m, tab, base, rough, n, ng, wi, backfacing, blur, aov_open, aov, m.p1.x, m.emis.xyz, false);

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

            if (bounce > 1u) {
                float prob = min(sqrt(maxc(tp)), 1.0f);
                if (prob <= 0.0f) break;
                if (prob < 1.0f) {
                    if (next1(s) >= prob) break;
                    tp *= 1.0f / prob;
                }
            }

            if (cl.n == 0) break;

            bool direct_only=FC_HAS_RASTER && (uint(P.raster_lighting.w)&2u) && rough>0.075f && m.p1.z<=WEIGHT_CUTOFF;
            bool delta = delta_glass(P, cl);
            bool single = FC_TABLE && (P.guide_mode&2u) && !delta && cl.n==1u && cl.lobes[0].kind==K_GLASS;
            float4 u_light = next4(s, sobol_t);
            float4 u_bsdf = next4(s, sobol_t);

            LightSample ls;
            if (!single && !delta && sample_light(c, p, u_light, ls, n, s,camera_ray,GuideLobe{wi,rough,m.p1.x}) &&
                !(mapped && bounce-start<cap && m.p1.z>0.f && isfinite(ls.dist))) {
                if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                    float4 fe = eval_closure(cl, wi, ls.dir);
                    if (!is_zero(fe.xyz)) {
                        float3 tr_med = has_vol ? fog_transmittance(sigma_t, ls.dist) : float3(1.0f);
                        if (maxc(tr_med) > 1e-6f) {
                            float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            float3 contrib = tp * tr_med * fe.xyz * ls.le * (w / ls.pdf);
                            if (maxc(contrib) > 1e-6f) {
                                float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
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
            bool discrete = delta || label == L_STRAIGHT || label == L_REFRACT || label == L_MIRROR;
            mis_pdf = (single || discrete) ? 0.f : pdf;
            mis_distance = 0.0f;
            if (!discrete) min_ray_pdf = min(min_ray_pdf, pdf);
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
            outs[pid].L.xyz += L_add * weight;
        }
        if (emit_shadow) sh.c_bclamp.xyz *= weight;
        if (alive) {
            rays[pid].o_skip = float4(o, as_type<float>(next_skip));
            rays[pid].d_len = float4(d, (learned || manifold) ? next_weight : (chain ? carry : mis_distance));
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
                          P.transport.transparent - min(counts >> 8, P.transport.transparent));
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
            primary_class += o.L.w > 2.5f ? 2.f : o.L.w > 1.5f ? 1.f : 0.f;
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

// Four outgoing weighted sums per source pixel. No atomic additions,
// no filtered data in adaptive_check, no need for a live neighbour
// index during a compacted dispatch. The two axial exchanges share
// the overlap term equally; the retained weight is (1-x)*(1-y).
kernel void studio_flux_resolve(constant Params &P [[buffer(0)]],
                       device const WfOut *outs [[buffer(1)]],
                       device float4 *acc_c [[buffer(2)]],
                       device float4 *acc_a [[buffer(3)]],
                       device float4 *acc_n [[buffer(4)]],
                       device float4 *acc_h [[buffer(5)]],
                       device const uint *indices [[buffer(6)]],
                       device const half2 *weights [[buffer(7)]],
                       device float4 *flux [[buffer(8)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if(gid.x>=P.width || gid.y>=P.height)return;
    uint live=(P.guide_mode&0x1000u)?P.pad_g0:0u;
    uint lane=gid.y*P.width+gid.x,npx=live?live:P.width*P.height;
    if(lane>=npx)return;
    uint idx=live?indices[lane]:lane;
    uint group=P.sample_group!=0u?P.sample_group:P.sample_count;
    for(uint k=0u;k<P.sample_count;k+=group)
        wf_resolve_range(P,outs,acc_c,acc_a,acc_n,acc_h,npx,idx,lane,k,min(k+group,P.sample_count));
    if(P.sample_start && outs[lane].L.w==0.f)return;
    float4 lo=0.f,hi=0.f,up=0.f,dn=0.f;
    for(uint k=0u;k<P.sample_count;k++){
        uint slot=k*npx+lane;
        if(outs[slot].L.w==0.f)continue;
        float2 v=float2(weights[slot]),w=abs(v);
        float2 a=w*(1.f-.5f*w.yx);
        float4 c=float4(outs[slot].L.xyz,1.f);
        if(v.x<0.f)lo+=a.x*c;else hi+=a.x*c;
        if(v.y<0.f)up+=a.y*c;else dn+=a.y*c;
    }
    device float4 *dst=flux+4u*idx;
    if(P.sample_start){lo+=dst[0];hi+=dst[1];up+=dst[2];dn+=dst[3];}
    dst[0]=lo;dst[1]=hi;dst[2]=up;dst[3]=dn;
}

// For a fixed pair and sample counts, p_i(x)*a_ij(x) == p_j(x)*a_ji(x).
// Each exchange therefore integrates to zero for arbitrary radiance,
// including sub-pixel discontinuities. The optional ratio estimator
// normalizes the measured mass to preserve constants at finite spp.
kernel void studio_flux_gather(constant Params &P [[buffer(0)]],
                               device float4 *acc_c [[buffer(1)]],
                               device const float4 *acc_a [[buffer(2)]],
                               device const float4 *flux [[buffer(3)]],
                               uint2 p [[thread_position_in_grid]]) {
    if(p.x>=P.width || p.y>=P.height)return;
    uint i=p.x+P.width*p.y;
    float n=acc_a[i].w;
    if(n<=0.f)return;
    float4 delta=0.f;
    for(uint d=0u;d<4u;d++){
        uint stride=d<2u?1u:P.width;
        uint pos=d<2u?p.x:p.y;
        uint width=d<2u?P.width:P.height;
        if((d&1u)?(pos+1u>=width):!pos)continue;
        uint j=(d&1u)?i+stride:i-stride;
        float m=acc_a[j].w;
        if(m<=0.f)continue;
        float balance=min(n,m)/max(n,m);
        delta+=balance*(flux[4u*j+(d^1u)]/m-flux[4u*i+d]/n);
    }
    float mass=(P.group_count&4096u)?1.f+delta.w:1.f;
    if(mass>1.e-5f)acc_c[i].xyz=(acc_c[i].xyz+n*delta.xyz)/mass;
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
    float3 c=sum[i].xyz,d=abs(c-2.f*half_sum[i].xyz);
    float err=(d.x+d.y+d.z)/n/(1e-4f+sqrt(max((c.x+c.y+c.z)/n,0.f)));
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
                interior=(alloc==4u || alloc==5u) && n>=256.f && (!glass || y>.025f);
                float factor=alloc==3u?2.25f:alloc==4u?1.f:1.5f;
                // Retain the original tolerance on dark glass.
                float floor=sqrt(max(y,0.f)+0.001f)*.24f;
                float candidate=P.adaptive_threshold*max(y+.006f,floor);
                if(!glass && alloc!=4u)tol=min(tol*3.f,candidate*factor);
                else if(y>.025f)tol*=sqrt(factor);
            }
            // A smooth receiving surface may see glass in *some*
            // reflection paths. Requiring all 8 neighbours to stop
            // penalizes an entire tile around one high-variance path.
            // Mode 6 keeps mode 2's tolerance, minimum observations
            // and dark guard. Require both independent margins below.
            if(alloc==6u)interior=smooth && n>=64.f && (!glass || y>.002f);
        }
        bool stable = var <= (n-1.f)*tol*tol && maxc(d)/n <= 2.5f*tol;
        // Only a qualified interior with a margin on BOTH tests can
        // stop on its own. Otherwise the 3x3 neighbourhood must agree.
        bool confident = interior && var<=.5625f*(n-1.f)*tol*tol && maxc(d)/n<=1.875f*tol;
        own[i] = !protect && stable ? (confident?2u:1u) : 0u;
        return;
    }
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
        stay=active[i]!=0u && !conv && own[i]!=2u;active[i]=stay?1u:0u;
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
