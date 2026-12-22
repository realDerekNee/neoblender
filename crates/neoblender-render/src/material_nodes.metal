// Active only in the separate prepared-still graph pipeline. All bytecode,
// backward register references and variable-length rows were checked on the CPU.
inline float node_div(float a, float b) { return b != 0.f ? a / b : 0.f; }
inline float3 node_div3(float3 a, float3 b) { return select(a / b, float3(0), b == 0.f); }
inline float3 node_unit(float3 x) { return dot(x, x) > 1.e-30f ? normalize(x) : float3(0); }
inline float node_math(uint op, float a, float b, float c) {
    switch (op & 127u) {
    case 0:
        return a + b;
    case 1:
        return a - b;
    case 2:
        return a * b;
    case 3:
        return node_div(a, b);
    case 4:
        return a * b + c;
    case 5:
        return a < 0.f ? (floor(b) == b ? pow(-a, b) * (fmod(abs(b), 2.f) > 0.f ? -1.f : 1.f) : 0.f) : pow(a, b);
    case 6:
        return a > 0.f && b > 0.f ? node_div(log(a), log(b)) : 0.f;
    case 7:
        return sqrt(max(a, 0.f));
    case 8:
        return a > 0.f ? rsqrt(a) : 0.f;
    case 9:
        return abs(a);
    case 10:
        return exp(a);
    case 11:
        return min(a, b);
    case 12:
        return max(a, b);
    case 13:
        return a < b ? 1.f : 0.f;
    case 14:
        return a > b ? 1.f : 0.f;
    case 15:
        return sign(a);
    case 16:
        return abs(a - b) <= max(1.192093e-7f, c) ? 1.f : 0.f;
    case 17:
        return floor(a + .5f);
    case 18:
        return floor(a);
    case 19:
        return ceil(a);
    case 20:
        return trunc(a);
    case 21:
        return fract(a);
    case 22:
        return b != 0.f ? fmod(a, b) : 0.f;
    case 23:
        return a - b * floor(node_div(a, b));
    case 24:
        return floor(node_div(a, b)) * b;
    case 25:
        return b != c ? a - (b - c) * floor((a - c) / (b - c)) : c;
    case 26:
        return b != 0.f ? abs(fract((a - b) / (.5f * 4.f * b)) * 2.f * b - b) : 0.f;
    case 27:
        return sin(a);
    case 28:
        return cos(a);
    case 29:
        return tan(a);
    case 30:
        return asin(clamp(a, -1.f, 1.f));
    case 31:
        return acos(clamp(a, -1.f, 1.f));
    case 32:
        return atan(a);
    case 33:
        return atan2(a, b);
    case 34:
        return sinh(a);
    case 35:
        return cosh(a);
    case 36:
        return tanh(a);
    case 37:
        return a * (PI_F / 180.f);
    case 38:
        return a * (180.f / PI_F);
    default: {
        float h = max(c - abs(a - b), 0.f);
        float f = node_div(h * h * h, 6.f * c * c);
        return (op & 127u) == 39u ? min(a, b) - f : max(a, b) + f;
    }
    }
}
inline float3 node_vec(uint op, float3 a, float3 b, float3 c, float f) {
    switch (op) {
    case 0:
        return a + b;
    case 1:
        return a - b;
    case 2:
        return a * b;
    case 3:
        return node_div3(a, b);
    case 4:
        return a * b + c;
    case 5:
        return cross(a, b);
    case 6:
        return b * node_div(dot(a, b), dot(b, b));
    case 7:
        return reflect(a, node_unit(b));
    case 8:
        return float3(dot(a, b));
    case 9:
        return float3(distance(a, b));
    case 10:
        return float3(length(a));
    case 11:
        return f * a;
    case 12:
        return node_unit(a);
    case 13:
        return abs(a);
    case 14:
        return min(a, b);
    case 15:
        return max(a, b);
    case 16:
        return floor(a);
    case 17:
        return ceil(a);
    case 18:
        return fract(a);
    case 19:
        return select(fmod(a, b), float3(0), b == 0.f);
    case 20:
        return floor(node_div3(a, b)) * b;
    case 21:
        return sin(a);
    case 22:
        return cos(a);
    case 23:
        return tan(a);
    case 24:
        return select(a - (b - c) * floor(node_div3(a - c, b - c)), c, b == c);
    case 25:
        return faceforward(a, b, c);
    default:
        return refract(a, node_unit(b), f);
    }
}
inline float3 node_mix(uint mode, float f, float3 a, float3 b) {
    if (mode & 32u)
        f = saturate(f);
    float3 y = b;
    switch (mode & 31u) {
    case 1:
        y = a + b;
        break;
    case 2:
        y = a * b;
        break;
    case 3:
        y = a - b;
        break;
    case 4:
        y = a + b - a * b;
        break;
    case 5:
        y = select(a / b, a, b == 0.f);
        break;
    case 6:
        y = abs(a - b);
        break;
    case 7:
        y = min(a, b);
        break;
    case 8:
        y = max(a, b);
        break;
    case 9:
        y = select(2.f * a * b, 1.f - 2.f * (1.f - a) * (1.f - b), a > .5f);
        break;
    case 10:
        y = select(saturate(a / max(1.f - f * b, 1.e-8f)), float3(0), a == 0.f);
        f = 1.f;
        break;
    case 11:
        y = saturate(1.f - (1.f - a) / max(1.f - f + f * b, 1.e-8f));
        f = 1.f;
        break;
    case 12:
        y = a + 2.f * b - 1.f;
        break;
    case 13:
        y = (1.f - a) * b * a + a * (a + b - a * b);
        break;
    case 14: // VALUE. Keep the old hue and saturation.
    case 15: // COLOR. Keep the old value.
    case 16: // HUE
    case 17: { // SATURATION
        float va=maxc(a), vb=maxc(b);
        float ca=va-min(a.x,min(a.y,a.z)), cb=vb-min(b.x,min(b.y,b.z));
        uint op=mode & 31u;
        if(op==14u) y=va!=0.f ? a*(vb/va) : float3(vb);
        else if(op==15u) y=cb>0.f && vb!=0.f ? b*(va/vb) : a;
        else if(op==16u) y=cb>0.f ? va+(b-vb)*(ca/cb) : a;
        else y=ca>0.f ? va+(a-va)*(va*node_div(cb,vb)/ca) : a;
        break;
    }
    }
    float3 result = mix(a, y, f);
    return (mode & 64u) ? saturate(result) : result;
}
inline float3 node_mapping(uint mode, float3 v, float3 loc, float3 rot, float3 scale) {
    float3 a = cos(rot), b = sin(rot);
    float3x3 r = float3x3(float3(a.z * a.y, b.z * a.y, -b.y),
                          float3(a.z * b.y * b.x - b.z * a.x, b.z * b.y * b.x + a.z * a.x, a.y * b.x),
                          float3(a.z * b.y * a.x + b.z * b.x, b.z * b.y * a.x - a.z * b.x, a.y * a.x));
    if (mode == 1u)
        return node_div3((v - loc) * r, scale);
    if (mode == 3u)
        return node_unit(r * node_div3(v, scale));
    return r * (scale * v) + (mode == 0u ? loc : float3(0));
}
inline float3 node_hash(float3 p) {
    uint3 k = as_type<uint3>(p);
    return float3(hash_uint3(k.x, k.y, k.z), cell_hash4(k, as_type<uint>(1.f)), cell_hash4(k, as_type<uint>(2.f))) /
           4294967295.f;
}
inline float3 node_offset(float seed) {
    uint3 a = uint3(0xdeadbeefu + 21u + as_type<uint>(seed));
    uint3 b = uint3(0xdeadbeefu + 21u) + as_type<uint3>(float3(0, 1, 2)), c = uint3(0xdeadbeefu + 21u);
#define NODE_STEP(x, y, k)                                                                                             \
    x ^= y;                                                                                                            \
    x -= (y << k) | (y >> (32 - k))
    NODE_STEP(c, b, 14);
    NODE_STEP(a, c, 11);
    NODE_STEP(b, a, 25);
    NODE_STEP(c, b, 16);
    NODE_STEP(a, c, 4);
    NODE_STEP(b, a, 14);
    NODE_STEP(c, b, 24);
#undef NODE_STEP
    return 100.f + float3(c) * (100.f / 4294967295.f);
}
// Integer PCG3D (Cycles Voronoi). The signed shift matters for negative cells.
inline float3 node_cell_jitter(float3 cell) {
    uint3 v = as_type<uint3>(int3(cell)) * 1664525u + 1013904223u;
    for (int i = 0; i < 2; i++) {
        v.x += v.y * v.z;
        v.y += v.z * v.x;
        v.z += v.x * v.y;
        if (!i)
            v ^= as_type<uint3>(as_type<int3>(v) >> 16);
    }
    return float3(v & 0x7fffffffu) / 2147483647.f;
}
inline float3 node_cells(float3 p, float scale, float randomness, uint mode) {
    float3 origin = floor(p * scale), delta = p * scale - origin, first = 0.f, second = 0.f;
    float a = INFINITY, b = INFINITY;
    for (int k = 0; k < 27; k++) {
        float3 d = float3(k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1);
        float3 v = d + node_cell_jitter(origin + d) * saturate(randomness);
        float r = length(delta - v);
        if (r < a) {
            b = a;
            second = first;
            a = r;
            first = d;
        } else if (r < b) {
            b = r;
            second = d;
        }
    }
    float3 cell = origin + ((mode & 4u) ? second : first);
    if ((mode & 3u) == 1u)
        return node_cell_jitter(cell);
    if ((mode & 3u) == 2u)
        return (cell + node_cell_jitter(cell) * randomness) * node_div(1.f, scale);
    return float3(mode & 4u ? b : a);
}
inline float node_gradient(float3 v, uint mode) {
    float x = saturate(v.x);
    switch (mode) {
    case 0:
        return x;
    case 1:
        return x * x;
    case 2:
        return smoothstep(0.f, 1.f, x);
    case 3:
        return saturate((v.x + v.y) * .5f);
    case 4:
        return atan2(v.y, v.x) / TAU_F + .5f;
    default: {
        float r = max(1.f - length(v), 0.f);
        return mode == 5u ? r * r : r;
    }
    }
}
inline float3 node_magic(float3 v, float d, uint mode) {
    float x = sin(dot(v, float3(5))), y = cos(dot(v, float3(-5, 5, -5))), z = -cos(dot(v, float3(-5, -5, 5)));
    uint depth = mode & 15u;
    if (depth) {
        x *= d;
        y *= d;
        z *= d;
        y = -d * cos(x - y + z);
    }
    if (depth > 1)
        x = d * cos(x - y - z);
    if (depth > 2)
        z = -d * sin(x + y + z);
    if (depth > 3)
        x = -d * cos(-x + y - z);
    if (depth > 4)
        y = -d * sin(-x + y + z);
    if (depth > 5)
        y = -d * cos(-x + y + z);
    if (depth > 6)
        x = d * cos(x + y + z);
    if (depth > 7)
        z = d * sin(x + y - z);
    if (depth > 8)
        x = -d * cos(-x - y + z);
    if (depth > 9)
        y = -d * sin(x - y + z);
    float3 q = .5f - float3(x, y, z) * (d == 0.f ? 1.f : .5f / d);
    return (mode & 16u) ? q : float3(avg3(q));
}
inline float4 node_texel(device const float4 *im, int2 p, int2 size, uint mode) {
    uint wrap=mode & 3u;
    if (wrap == 3u && (any(p < 0) || any(p >= size)))
        return float4(0);
    uint index=uint(tex_index(p.x,size.x,wrap) + size.x*tex_index(p.y,size.y,wrap));
    if(mode & 128u)
        return float4(reinterpret_cast<device const uchar4 *>(im)[index]) * (1.f/255.f);
    return im[index];
}
inline float4 node_filtered(device const float4 *im, float2 uv, int2 size, uint mode) {
    float2 xy = clamp(uv, -16384.f, 16384.f) * float2(size) - .5f;
    if (mode & 4u)
        return node_texel(im, int2(floor(xy + .5f)), size, mode);
    int2 p = int2(floor(xy));
    float2 f = fract(xy);
#ifdef NB_INSTANCED
    if(mode&256u){
        float2 t=1.f-f;
        float2 weights[4]={t*t*t/6.f,(4.f-6.f*f*f+3.f*f*f*f)/6.f,(4.f-6.f*t*t+3.f*t*t*t)/6.f,f*f*f/6.f};
        float4 v=0.f;
        for(int j=0;j<4;++j) for(int i=0;i<4;++i)
            v+=weights[i].x*weights[j].y*node_texel(im,p+int2(i-1,j-1),size,mode);
        return v;
    }
#endif
    return mix(mix(node_texel(im, p, size, mode), node_texel(im, p + int2(1, 0), size, mode), f.x),
               mix(node_texel(im, p + int2(0, 1), size, mode), node_texel(im, p + 1, size, mode), f.x), f.y);
}
inline float4 node_decoded(float4 x, uint mode) {
    if ((mode & 32u) && x.w > 0.f)
        x.xyz /= x.w;
    if (mode & 64u)
        x.xyz = select(pow((x.xyz + .055f) / 1.055f, float3(2.4f)), x.xyz / 12.92f, x.xyz <= .04045f);
    return x;
}
inline float4 node_image(device const float4 *im, float2 uv, int2 size, uint mode) {
    return node_decoded(node_filtered(im, uv, size, mode), mode);
}
#ifdef NB_INSTANCED
// A texture handle in the table at the start of the instanced atlas.
struct NodeImage { texture2d<float> image; };
// The texture holds the atlas texels unchanged, so the sampler filters the
// same stored values as node_filtered. Unassociating alpha and decoding sRGB
// follow the filter, as Cycles does for byte images kept in sRGB.
inline float4 node_sampled(texture2d<float> t, float2 uv, uint mode) {
    constexpr sampler repeat_l(coord::normalized, address::repeat, filter::linear);
    constexpr sampler extend_l(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler mirror_l(coord::normalized, address::mirrored_repeat, filter::linear);
    constexpr sampler clip_l(coord::normalized, address::clamp_to_zero, filter::linear);
    constexpr sampler repeat_n(coord::normalized, address::repeat, filter::nearest);
    constexpr sampler extend_n(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler mirror_n(coord::normalized, address::mirrored_repeat, filter::nearest);
    constexpr sampler clip_n(coord::normalized, address::clamp_to_zero, filter::nearest);
    uv = clamp(uv, -16384.f, 16384.f);
    switch ((mode & 3u) | ((mode & 4u) ? 4u : 0u)) {
    case 0u: return t.sample(repeat_l, uv, level(0));
    case 1u: return t.sample(extend_l, uv, level(0));
    case 2u: return t.sample(mirror_l, uv, level(0));
    case 3u: return t.sample(clip_l, uv, level(0));
    case 4u: return t.sample(repeat_n, uv, level(0));
    case 5u: return t.sample(extend_n, uv, level(0));
    case 6u: return t.sample(mirror_n, uv, level(0));
    default: return t.sample(clip_n, uv, level(0));
    }
}
#endif
inline float3 node_box_weights(float3 normal, float blend) {
    float3 n = abs(normal);
    n /= max(n.x + n.y + n.z, 1.e-9f);
    float limit = .5f * (1.f + blend);
    for (uint i = 0; i < 3; i++) {
        uint j = (i + 1u) % 3u, k = (i + 2u) % 3u;
        if (n[i] > limit * (n[i] + max(n[j], n[k]))) {
            float3 w = 0.f;
            w[i] = 1.f;
            return w;
        }
    }
    if (blend == 0.f)
        return float3(1, 0, 0);
    for (uint i = 0; i < 3; i++) {
        uint j = (i + 1u) % 3u, k = (i + 2u) % 3u;
        if (n[k] < (1.f - limit) * (n[i] + n[j])) {
            float3 w = 0.f;
            w[i] = saturate((n[i] / (n[i] + n[j]) + limit - 1.f) / blend);
            w[j] = 1.f - w[i];
            return w;
        }
    }
    return ((2.f - limit) * n + limit - 1.f) / blend;
}
// Per-ray data is separate from geometry. Visibility and light samples do not
// inherit camera flags from the path that requested them.
struct NodeRay {
    uint flags=0;
    uint4 depth=0;
    float distance=0.f;
    uint transparent=0;
    float4 probe=float4(0,0,0,1);
};
struct NodePoint {
#ifdef NB_INSTANCED
    float3 localPosition, fiberTangent, emitter;
    float ribbonHeight;
    float2 window,allowCaustics;
    float4 strand, strandColor;
    float random;
    float3x3 normalToWorld;
    device const float4 *channels;
    uint channelStride;
#if NB_GENERATED_SHIFT
    float4 restStep;
#endif
#endif
    NodeRay ray;
    float3 view;
    float edge, pixel;
    float3 p, n, ng, wi, du, dv, t, b, axis, local_n;
    float2 uv;
    float3 bary;
    uint3 attributes;
    bool back;
};
inline NodePoint node_point(thread const Ctx &ctx, uint tri, float u, float v, float3 wi, device const float4 *g) {
    NodePoint q;
    TriG face = ctx.tris[tri];
    TriV geo = ctx.triv[tri];
    TexTriG uv = ctx.uvs[tri];
    q.bary = float3(1.f - u - v, u, v);
    q.p = geo.v0.xyz + geo.e1.xyz * u + geo.e2.xyz * v;
    q.wi = wi;
    float3 view=q.p-ctx.P->eye.xyz;
    q.view=float3(dot(view,ctx.P->right.xyz),dot(view,ctx.P->up.xyz),dot(view,ctx.P->fwd.xyz));
    q.pixel=abs(2.f*q.view.z*ctx.P->half_w/film_size(*ctx.P).x);
    float3 lengths=float3(length(geo.e1.xyz-geo.e2.xyz),length(geo.e2.xyz),length(geo.e1.xyz));
    float3 edge=q.bary*length(cross(geo.e1.xyz,geo.e2.xyz))/max(lengths,1.e-20f);
    q.edge=min(edge.x,min(edge.y,edge.z));
    q.back = dot(face.gn.xyz, wi) < 0.f;
    q.ng = q.back ? -face.gn.xyz : face.gn.xyz;
    float3 sn = q.bary.x * float3(face.n0.xyz) + u * float3(face.n1.xyz) + v * float3(face.n2.xyz);
    q.n = length(sn) > 1.e-7f ? normalize(sn) * (q.back ? -1.f : 1.f) : q.ng;
    q.local_n = safe_normalize(float3(dot(g[8].xyz, q.n), dot(g[9].xyz, q.n), dot(g[10].xyz, q.n)));
    q.uv = q.bary.x * uv.a.xy + u * uv.b.xy + v * uv.c.xy;
    q.attributes = uint3(max(float3(uv.a.z, uv.b.z, uv.c.z), 0.f));
    float2 e = uv.b.xy - uv.a.xy, f = uv.c.xy - uv.a.xy;
    float det = e.x * f.y - e.y * f.x;
    make_frame(q.n, q.t, q.b);
    q.du = q.dv = 0.f;
    if (abs(det) > 1.e-12f) {
        q.du = (geo.e1.xyz * f.y - geo.e2.xyz * e.y) / det;
        q.dv = (geo.e2.xyz * e.x - geo.e1.xyz * f.x) / det;
        q.t = safe_normalize(q.du - dot(q.n, q.du) * q.n);
        q.b = cross(q.n, q.t) * sign(dot(cross(q.n, q.t), q.dv));
    }
    float2 xy = (float2(dot(g[0], float4(q.p, 1)), dot(g[1], float4(q.p, 1))) - g[3].xy) * g[4].xy - .5f;
    float3 tangent = xy.x * g[1].xyz - xy.y * g[0].xyz;
    q.axis = length(tangent) > 1.e-8f ? safe_normalize(tangent - q.n * dot(tangent, q.n)) : q.t;
    return q;
}
constant float NODE_STEP_SIZE = .0005f;
#if NB_BUMP_FOOTPRINT
// A compact camera differential is expanded around the geometric normal.
// The UV tangent frame remains independent for normal maps and anisotropy.
inline float3 bump_x(float3 ng){
    float3 v=cross(float3(1),ng);
    if(is_zero(v))v=cross(float3(-1,1,1),ng);
    return safe_normalize(v);
}
inline float3 node_coordinate(thread const NodePoint &q, device const float4 *g, uint mode, float width=.1f) {
    float3 delta=0.f;
    if(mode>=32u){
        float3 x=bump_x(q.ng);
        delta=(mode<64u?x:cross(q.ng,x))*(q.pixel*width);
    }
#else
inline float3 node_coordinate(thread const NodePoint &q, device const float4 *g, uint mode) {
    float3 delta = mode < 32u ? float3(0) : NODE_STEP_SIZE * (mode < 64u ? q.t : q.b);
#endif
    float4 p = float4(q.p + delta, 1.);
    float3 local = float3(dot(g[0], p), dot(g[1], p), dot(g[2], p));
#ifdef NB_INSTANCED
    local=q.localPosition;
    if(mode>=32u)local+=transpose(q.normalToWorld)*delta;
    if(mode%32u==15u) return float3(q.random);
    if(mode%32u==10u) return q.emitter;
#endif
    switch (mode % 32u) {
    case 0:
        return (local - g[3].xyz) * g[4].xyz + select(float3(0), float3(.5f), g[4].xyz == 0.f);
    case 1:
        return local;
    case 2: {
        float3 d = cross(q.du, q.dv);
        float2 uv = float2(dot(d, cross(delta, q.dv)), dot(d, cross(q.du, delta))) / max(dot(d, d), 1.e-20f);
        return float3(q.uv + uv, 0);
    }
    case 3:
        return p.xyz;
    case 4:
        return q.n;
    case 5:
        return q.ng;
    case 6:
        return q.wi;
    case 7:
        return float3(q.back ? 1.f : 0.f);
    case 8:
        return q.axis;
    case 9:
        return reflect(-q.wi, q.n);
    case 10:
        return g[6].xyz;
    case 11:
        return g[5].xyz;
    case 12:
        return float3(g[5].w);
    case 13:
        return float3(g[6].w);
    case 14:
        return float3(g[7].x);
    case 15:
        return float3(g[7].y);
    default:
        return q.local_n;
    }
}

// Hann-windowed complex Gabor impulses. Hash the cell and impulse index
// independently of the camera so animation does not change their positions.
inline float node_gabor(float3 p, float frequency, float anis, float3 orientation, uint mode){
    bool spatial=(mode&4u)!=0u;
    float2 z=0.f;
    float iso=1.f-saturate(anis);
    if(!spatial)p.z=0.f;
    int reach=spatial?1:0;
    for(int dz=-reach;dz<=reach;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        float3 cell=floor(p)+float3(dx,dy,dz);
        for(uint j=0u;j<8u;j++){
            float k=float(j*3u),sgn;
            float3 center,axis;
            if(spatial){
                uint3 h=as_type<uint3>(cell);
                float seed=k+1.f;
                center=float3(cell_hash4(h,as_type<uint>(seed)),cell_hash4(h.zxy,as_type<uint>(seed)),cell_hash4(h.yzx,as_type<uint>(seed)))/4294967295.f;
                float2 rnd=float2(cell_hash4(h,as_type<uint>(k)),cell_hash4(h.yzx,as_type<uint>(k)))/4294967295.f;
                float3 t=node_unit(orientation);
                float theta=acos(clamp(t.z,-1.f,1.f))+iso*PI_F*rnd.x,phi=atan2(t.y,t.x)+iso*PI_F*rnd.y;
                axis=float3(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta));
                sgn=cell_hash4(h,as_type<uint>(k+2.f))<2147483648u?-1.f:1.f;
            }else{
                float3 seed=float3(cell.xy,k+1.f);
                center=float3(node_hash(seed).x,node_hash(seed.zxy).x,0);
                float a=orientation.x+(node_hash(float3(cell.xy,k)).x-.5f)*PI_F*iso;
                axis=float3(cos(a),sin(a),0);
                sgn=node_hash(float3(cell.xy,k+2.f)).x<.5f?-1.f:1.f;
            }
            float3 x=p-cell-center;
            float rr=dot(x,x);
            if(rr<1.f){
                float angle=TAU_F*max(.001f,frequency)*dot(axis,x);
                z+=sgn*.5f*(1.f+cos(PI_F*rr))*exp(-PI_F*rr)*float2(cos(angle),sin(angle));
            }
        }
    }
    float norm=spatial?5.04537849f:6.f;
    return (mode&3u)==0u?.5f+.5f*z.y/norm:(mode&3u)==1u?.5f+atan2(z.y,z.x)/TAU_F:length(z)/norm;
}

// Both the checked interpreter and the specialized evaluator use one
// implementation. Literal opcodes let Metal remove the switch and dead loads.
__attribute__((always_inline)) inline void node_op(device const float4 *g,thread const NodePoint &q,
    thread float4 *r,uint i,uint code,uint mode,uint len,uint4 j,uint4 k,uint2 extra,device const float4 *rows){
    if(code==0u){
        r[i]=rows[0];
        return;
    }
        float3 a = r[j.x].xyz, b = r[j.y].xyz, c = r[j.z].xyz, d = r[j.w].xyz;
        float3 val = 0.f;
        switch (code) {
        case 1:
#if NB_BUMP_FOOTPRINT
            val = node_coordinate(q, g, mode, len ? rows[0].x : .1f);
#else
            val = node_coordinate(q, g, mode);
#endif
            break;
        case 2:
            val = float3(mode ? dot(a, float3(.2126f, .7152f, .0722f)) : avg3(a));
            break;
        case 3:
            val = float3(a.x * (mode ? saturate(b.x) : 1.f - saturate(b.x)));
            break;
        case 4: {
            float f = node_math(mode, a.x, b.x, c.x);
            val = float3((mode & 128u) ? saturate(f) : f);
            break;
        }
        case 5:
            val = node_vec(mode, a, b, c, d.x);
            break;
        case 6:
            val = node_mix(mode, a.x, b, c);
            break;
        case 7:
            val = float3(r[j.x][mode]);
            break;
        case 8:
            val = float3(a.x, b.x, c.x);
            break;
        case 9:
            val = node_mapping(mode, a, b, c, d);
            break;
        case 10: {
            float4 rgba = rows[1];
            for (uint m = 2; m < len; m += 2) {
                float lo = rows[m - 2].x, hi = rows[m].x;
                float f = saturate(node_div(a.x - lo, hi - lo));
                if ((mode & 3u) == 1u)
                    f = a.x >= hi ? 1.f : 0.f;
                if ((mode & 3u) == 2u)
                    f = smoothstep(0.f, 1.f, f);
                rgba = mix(rows[m - 1], rows[m + 1], f);
                if (a.x < hi)
                    break;
            }
            val = mode & 4u ? float3(rgba.w) : rgba.xyz;
            break;
        }
        case 11: {
            float mu = abs(dot(safe_normalize(b), q.wi));
            float eta = mode == 0u ? max(a.x, 1.e-5f) : 1.f / max(1.f - a.x, 1.e-5f);
            float blend = clamp(a.x, 0.f, .99999f);
            float exponent = blend < .5f ? 2.f * blend : .5f / (1.f - blend);
            val = float3(mode == 2u ? 1.f - pow(mu, exponent) : fresnel_dielectric(mu, q.back ? 1.f / eta : eta).x);
            break;
        }
        case 12: {
            device const float4 *values = g + uint(g[11].z);
            uint3 ix = min(q.attributes, uint3(uint(g[11].w) - 1u));
            float4 attr = values[ix.x] * q.bary.x + values[ix.y] * q.bary.y + values[ix.z] * q.bary.z;
            val = mode == 3u ? float3(attr.w) : mode >= 2u ? float3(avg3(attr.xyz)) : attr.xyz;
            break;
        }
        case 13: {
#if NB_BUMP_FOOTPRINT
            float3 x=bump_x(q.ng), y=cross(q.ng,x);
            float3 u=cross(y,d), v=cross(d,x);
            float step=q.pixel*(len ? rows[0].x : .1f);
            float det=dot(x,u)*step;
            if(abs(det)<1.e-12f){val=d;break;}
            float3 grad=(u*(b.x-a.x)+v*(c.x-a.x))/det;
#else
            float3 grad = (q.t * (b.x - a.x) + q.b * (c.x - a.x)) / NODE_STEP_SIZE;
#endif
            float amount = r[k.y].x * ((mode & 1u) ? -1.f : 1.f);
            if (mode & 2u)
                amount *= length(float3(dot(g[8].xyz, q.n), dot(g[9].xyz, q.n), dot(g[10].xyz, q.n)));
            val = safe_normalize(mix(d, safe_normalize(d - amount * grad), saturate(r[k.x].x)));
            break;
        }
        case 14: {
            float3 v = 2.f * a - 1.f;
            float strength = max(0.f, b.x);
            if (mode == 0u) {
                v.xy *= strength;
                v.z = mix(1.f, v.z, saturate(strength));
                if (g[10].w == 1.f && g[11].w > 0.f) {
                    device const float4 *tangents = g + uint(g[11].z);
                    uint3 ix = min(q.attributes, uint3(uint(g[11].w) - 1u));
                    float4 t = tangents[ix.x] * q.bary.x + tangents[ix.y] * q.bary.y + tangents[ix.z] * q.bary.z;
                    float facing = q.back ? -1.f : 1.f;
                    float3 sn = q.local_n * facing;
                    float3 mapped = t.xyz * v.x + cross(sn, t.xyz) * t.w * v.y + sn * v.z;
#ifdef NB_INSTANCED
                    val = safe_normalize(q.normalToWorld*mapped)*facing;
#else
                    val = safe_normalize(mapped.x * g[0].xyz + mapped.y * g[1].xyz + mapped.z * g[2].xyz) * facing;
#endif
                } else
                    val = safe_normalize((q.back ? -1.f : 1.f) * (q.t * v.x + q.b * v.y) + q.n * v.z);
            } else {
                float3 normal = mode == 1u ? v : v.x * g[0].xyz + v.y * g[1].xyz + v.z * g[2].xyz;
                val = safe_normalize(mix(q.n, safe_normalize(normal) * (q.back ? -1.f : 1.f), strength));
            }
            if (is_zero(val))
                val = q.n;
            break;
        }
        case 15: {
            device const float4 *im = g + uint(g[7].z) + 256u * uint(rows[0].x);
            int2 size = int2(rows[0].yz);
            float4 rgba = 0.f;
#ifdef NB_INSTANCED
            // A nonzero slot selects the hardware sampler; cubic filtering
            // and images without a texture stay in software.
            uint slot = len > 1u && !(mode & 256u) ? uint(rows[1].x) : 0u;
            if (slot) {
                texture2d<float> t = reinterpret_cast<device const NodeImage *>(g + uint(g[7].z))[slot - 1u].image;
                if (mode & 8u) {
                    float3 n = q.local_n, w = node_box_weights(n, rows[0].w);
                    if (w.x > 0.f)
                        rgba += w.x * node_decoded(node_sampled(t, float2(n.x < 0.f ? 1.f - a.y : a.y, a.z), mode), mode);
                    if (w.y > 0.f)
                        rgba += w.y * node_decoded(node_sampled(t, float2(n.y > 0.f ? 1.f - a.x : a.x, a.z), mode), mode);
                    if (w.z > 0.f)
                        rgba += w.z * node_decoded(node_sampled(t, float2(n.z > 0.f ? 1.f - a.y : a.y, a.x), mode), mode);
                } else
                    rgba = node_decoded(node_sampled(t, a.xy, mode), mode);
            } else
#endif
            if (mode & 8u) {
                float3 n = q.local_n, w = node_box_weights(n, rows[0].w);
                if (w.x > 0.f)
                    rgba += w.x * node_image(im, float2(n.x < 0.f ? 1.f - a.y : a.y, a.z), size, mode);
                if (w.y > 0.f)
                    rgba += w.y * node_image(im, float2(n.y > 0.f ? 1.f - a.x : a.x, a.z), size, mode);
                if (w.z > 0.f)
                    rgba += w.z * node_image(im, float2(n.z > 0.f ? 1.f - a.y : a.y, a.x), size, mode);
            } else
                rgba = node_image(im, a.xy, size, mode);
            val = mode & 16u ? float3(rgba.w) : rgba.xyz;

            break;
        }
        case 16:
            val = float3(node_gradient(a, mode));
            break;
        case 17: {
            float f = svm_checker(a * b.x);
            val = mode ? mix(d, c, f) : float3(f);
            break;
        }
        case 18: {
            float3 p = a * b.x;
            float lac = r[k.x].x, dist = r[k.y].x, detail = clamp(c.x, 0.f, 15.f), rough = max(d.x, 0.f);
            if (dist != 0.f)
                p += dist * float3(snoise_3d(p + node_offset(0)), snoise_3d(p + node_offset(1)),
                                   snoise_3d(p + node_offset(2)));
            if (mode & 2u) {
                float3 sum = 0.f;
                float amp = 1.f;
                float3 x = 0.f;
                for (int octave = 0; octave <= int(ceil(detail)); octave++) {
                    // With unit lacunarity all octaves have identical coordinates.
                    // Reuse the lookup but preserve the signed accumulation order.
                    if (octave == 0 || lac != 1.f) {
                        x = float3(snoise_3d(p));
                        if (mode & 1u) {
                            x.y = snoise_3d(p + node_offset(3));
                            x.z = snoise_3d(p + node_offset(4));
                        }
                    }
                    sum += amp * x * saturate(detail + 1.f - float(octave));
                    p *= lac;
                    amp *= rough;
                }
                val = sum;
                break;
            }
            val = float3(noise_fbm(p, detail, rough, lac));
            if (mode & 1u) {
                val.y = noise_fbm(p + node_offset(3), detail, rough, lac);
                val.z = noise_fbm(p + node_offset(4), detail, rough, lac);
            }
            break;
        }
        case 19:
            val = node_cells(a, b.x, c.x, mode);
            break;
        case 20: {
            float3 p = (a * b.x + .000001f) * .999999f;
            uint axis = mode & 7u;
            float phase = axis < 3u ? p[axis] * 20.f
                                    : (axis == 3u ? dot(p, float3(10))
                                                  : 20.f * length(axis == 4u   ? p.yz
                                                                  : axis == 5u ? p.xz
                                                                               : p.xy));
            if (axis == 7u)
                phase = length(p) * 20.f;
            phase += r[k.z].x;
            if (c.x != 0.f)
                phase += c.x * (2.f * noise_fbm(p * r[k.x].x, clamp(d.x, 0.f, 15.f), r[k.y].x, 2.f) - 1.f);
            val = float3(mode < 8u    ? .5f - .5f * cos(phase)
                         : mode < 16u ? fract(phase / TAU_F)
                                      : 2.f * abs(fract(phase / TAU_F + .5f) - .5f));
            break;
        }
        case 21:
            val = node_magic(a * b.x, c.x, mode);
            break;
        case 22: {
            float2 p = a.xy * r[k.x].x;
            float4 cfg = rows[0];
            float w = max(r[extra.x].x, 1.e-7f), h = max(r[extra.y].x, 1.e-7f);
            int y = int(floor(p.y / h));
            if (cfg.y > 0.f && cfg.w > 0.f) {
                if (y % max(1, int(cfg.w)) == 0)
                    w *= max(cfg.z, 1.e-7f);
                if (y % max(1, int(cfg.y)) == 0)
                    p.x += w * cfg.x;
            }
            int x = int(floor(p.x / w));
            float2 edge = min(p - float2(x, y) * float2(w, h), float2(x + 1, y + 1) * float2(w, h) - p);
            float dist = min(edge.x, edge.y), joint = r[k.y].x, s = r[k.z].x;
            float f = dist >= joint ? 0.f : (s == 0.f ? 1.f : smoothstep(0.f, s, 1.f - dist / joint));
            uint hash = ((uint(y) << 16) + (uint(x) & 65535u) + 1013u) & 0x7fffffffu;
            hash ^= hash >> 13;
            uint v = (hash * (hash * hash * 60493u + 19990303u) + 1376312589u) & 0x7fffffffu;
            val = mode ? mix(mix(b, c, saturate(float(v) / 2147483648.f + r[k.w].x)), d, f) : float3(f);
            break;
        }
        case 23:
#ifdef NB_INSTANCED
            if (mode & 2u) {
                // The 1-, 2- and 3-component procedural hashes share a final
                // mixer. Adjust all three starting words for the key length.
                uint x=as_type<uint>(a.x);
                val=float3(hash_uint3(x-8u,0u-8u,0u-8u),
                           hash_uint3(x-4u,as_type<uint>(1.f)-4u,0u-4u),
                           hash_uint3(x-4u,as_type<uint>(2.f)-4u,0u-4u))/4294967295.f;
                if (!(mode & 1u)) val=val.xxx;
                break;
            }
#endif
            val = node_hash(a);
            if (!mode)
                val = val.xxx;
            break;
        case 24: {
            float3 x = saturate(b) * 256.f, mapped;
            uint3 idx = min(uint3(x), uint3(255));
            for (uint j = 0; j < 3; j++)
                mapped[j] = mix(rows[idx[j]][j], rows[idx[j] + 1][j], x[j] - float(idx[j]));
            val = mix(b, mapped, a.x);
            break;
        }
        case 27: val=max(0.f,a*(1.f+c.x)+b.x-.5f*c.x); break;
        case 28: val=b.x==0.f?float3(1):select(a,pow(max(a,0.f),float3(b.x)),a>0.f);break;
        case 29: {
            float3 to=r[k.x].xyz;
            float3 f=node_div3(a-b,c-b);
            if((mode&3u)==1u){float3 steps=r[k.y].xyz;f=node_div3(floor(f*(steps+1.f)),steps);}
            if((mode&3u)>=2u){
                f=saturate(f);
                f=(mode&3u)==2u?f*f*(3.f-2.f*f):f*f*f*(f*(6.f*f-15.f)+10.f);
            }
            val=mix(d,to,f);
            if(mode&4u)val=clamp(val,min(d,to),max(d,to));
            val=select(val,float3(0),c==b);
            break;
        }
        case 30: val=float3(mode?clamp(a.x,min(b.x,c.x),max(b.x,c.x)):min(max(a.x,b.x),c.x)); break;
        case 31:
        case 39: {
            float f=code==39u ? acos(clamp(-node_unit(a).z,-1.f,1.f))/PI_F :
                mode?(a.x-800.f)/11200.f:(a.x-380.f)/400.f;
            float x=saturate(f)*256.f;
            uint i0=min(uint(x),255u);
            val=max(0.f,mix(rows[i0].xyz,rows[i0+1].xyz,x-float(i0)));
            if(code==39u)val*=b.x;
            else if(!mode && (f<0.f || f>=1.f))val=0.f;
            break;
        }
        case 32: val=mode==0u?node_unit(q.view):float3(mode==1u?q.view.z:length(q.view));break;
        case 33: {
            float t=q.ray.distance;
            val=float3(a.x*(mode==0u?1.f:mode==1u?t:t*t)*(b.x>0.f?node_div(t*t,t*t+b.x):1.f));break;
        }
        case 34: val=float3(q.edge<.5f*a.x*(mode?q.pixel:1.f)?1.f:0.f);break;
        case 35: {
            val=q.t;
            if(!mode && g[10].w==1.f && g[11].w>0.f){
                uint3 ids=min(q.attributes,uint3(uint(g[11].w)-1u));
                device const float4 *buf=g+uint(g[11].z);
                float3 local=(buf[ids.x]*q.bary.x+buf[ids.y]*q.bary.y+buf[ids.z]*q.bary.z).xyz;
                float3 v=g[8].xyz*local.x+g[9].xyz*local.y+g[10].xyz*local.z;
                val=node_unit(v-dot(v,q.n)*q.n);
            }else if(mode){
                float3 co=node_coordinate(q,g,0u)-.5f;
                float3 t=cross(mode==1u?float3(1,0,0):mode==2u?float3(0,1,0):float3(0,0,1),co);
                t=t.x*g[0].xyz+t.y*g[1].xyz+t.z*g[2].xyz;
                val=node_unit(t-dot(t,q.n)*q.n);
            }
            break;
        }
        case 36: {
            uint4 depth=q.ray.depth;
            float y=mode<8u?float((q.ray.flags>>mode)&1u):mode==8u?q.ray.distance:
                mode==9u?float(depth.x):mode==10u?float(depth.y):mode==11u?float(depth.z):
                mode==12u?float(q.ray.transparent):mode==13u?float(depth.w):0.f;
            val=float3(y);
            break;
        }
#ifdef NB_PREPARED_GRAPH
        case 37:
            // AO's scalar socket has no tint. Bevel returns the sampled normal.
            if (mode&2u) val=is_zero(q.ray.probe.xyz)?b:q.ray.probe.xyz;
            else val=((mode&1u)?float3(1.f):c)*q.ray.probe.w;
            break;
#else
        case 37: val=(mode&2u)?(is_zero(q.ray.probe.xyz)?b:q.ray.probe.xyz):c*q.ray.probe.w;break;
#endif
#ifdef NB_INSTANCED
        case 40: val=mode==4u?q.n:float3(mode==5u?q.strand.w:mode==0u?float(q.channelStride==0u):q.strand[mode-1u]); break;
        case 41: val=float3(q.window,0);break;
#ifdef NB_HOSEK
        case 43: {
            // Hosek-Wilkie XYZ, evaluated at the linked direction. Clamp the
            // zenith term at the horizon *after* computing the solar angle.
            float3 dir = safe_normalize(a);
            float ct = max(dir.z, .001f);
            float cg = clamp(dot(dir, rows[0].xyz), -1.f, 1.f);
            float3 g = rows[9].xyz;
            float3 den = max(1.f + g*g - 2.f*g*cg, 1.e-8f);
            float3 mie = (1.f + cg*cg) / (den * sqrt(den));
            float3 grad = 1.f + rows[1].xyz * exp(rows[2].xyz / (ct + .01f));
            float3 xyz = grad * rows[10].xyz *
                (rows[3].xyz + rows[4].xyz * exp(rows[5].xyz * acos(cg)) +
                 rows[6].xyz * (cg*cg) + rows[7].xyz * mie + rows[8].xyz * sqrt(ct));
            val = max(float3(dot(xyz, float3(3.240970f, -1.537383f, -.498611f)),
                             dot(xyz, float3(-.969244f, 1.875968f, .041555f)),
                             dot(xyz, float3(.055630f, -.203977f, 1.056972f))), 0.f);
            break;
        }
#endif
        case 42: {
            float4 value=q.strandColor;
            if(q.channelStride!=0u){
                device const float4 *buf=q.channels+(mode/8u)*q.channelStride;
                float3 weights=q.bary;
#if NB_GENERATED_SHIFT
                if(mode%8u==5u||mode%8u==6u){
                    float2 d=mode%8u==5u?q.restStep.xy:q.restStep.zw;
#if NB_BUMP_FOOTPRINT
                    d*=len ? rows[0].x : .1f;
#endif
                    weights+=float3(-d.x-d.y,d);
                    mode=0u;
                }
#endif
                value=buf[q.attributes.x]*weights.x+buf[q.attributes.y]*weights.y+buf[q.attributes.z]*weights.z;
            }
            uint field=mode%8u;
            val=field==3u?float3(value.w):field>=2u?float3(avg3(value.xyz)):value.xyz;
            break;
        }
#endif
        case 38: val=float3(node_gabor(a*b.x,c.x,d.x,r[k.x].xyz,mode));break;
        case 26:
            r[i] = float4(max(a * b.x, 0.f), saturate(c.x));
            return;
        case 25: {
            float3 rgb = r[k.x].xyz;
            float hi = maxc(rgb), lo = min(rgb.x, min(rgb.y, rgb.z)), span = hi - lo;
            float angle = 0.f;
            if (span > 0.f) {
                angle = hi == rgb.x   ? (rgb.y - rgb.z) / span
                        : hi == rgb.y ? 2.f + (rgb.z - rgb.x) / span
                                      : 4.f + (rgb.x - rgb.y) / span;
            }
            float hue = angle / 6.f + a.x - .5f;
            float sat = saturate(b.x * node_div(span, hi));
            float3 primary = saturate(abs(fract(hue + float3(0, 2.f / 3.f, 1.f / 3.f)) * 6.f - 3.f) - 1.f);
            val = max(mix(rgb, c.x * hi * mix(float3(1), primary, sat), d.x), 0.f);
            break;
        }
        }
    r[i] = float4(val, 1);
}

#if defined(NB_PLAIN_GRAPH) || (defined(NB_INSTANCED) && NB_WAVE)
__attribute__((always_inline)) inline
#else
__attribute__((noinline))
#endif
device const float4 *node_eval(device const float4 *g, thread const NodePoint &q,
                                                         thread float4 *r) {
    // NB_COMPILED_GRAPH
#ifndef NB_UNROLLED
    device const float4 *op = g + 12;
    for (uint i = 0; i < uint(g[11].x); i++) {
        uint len=uint(op[0].z);
#ifdef NB_INSTANCED
        uint slot=uint(op[0].w);
#else
        uint slot=i;
#endif
        node_op(g,q,r,slot,uint(op[0].x),uint(op[0].y),len,uint4(op[1]),uint4(op[2]),uint2(op[3].xy),op+4);
        op+=4+len;
    }
    return op;
#endif
}

#ifndef NB_PLAIN_GRAPH
// Approximate CIE 1931 XYZ quadrature, 400..700 nm at 15 nm intervals,
// normalized to a white reflector under a 6500 K illuminant.
constant float3 node_spectral[21] = {
    float3(0.00082187f, -0.00099771f, 0.00962321f),  float3(0.01341617f, -0.00983873f, 0.06117290f),
    float3(0.02711024f, -0.03012603f, 0.22605915f),  float3(0.03612104f, -0.03636272f, 0.29014488f),
    float3(-0.00122962f, -0.01573405f, 0.27087863f), float3(-0.03373073f, 0.01811298f, 0.16536461f),
    float3(-0.06802179f, 0.06113075f, 0.06763640f),  float3(-0.10505655f, 0.11922937f, 0.02003179f),
    float3(-0.13033263f, 0.19238886f, -0.00733986f), float3(-0.10186264f, 0.22552095f, -0.02041827f),
    float3(-0.01760913f, 0.21073562f, -0.02354565f), float3(0.09871463f, 0.16496485f, -0.02142407f),
    float3(0.21493457f, 0.10286478f, -0.01662345f),  float3(0.29476092f, 0.04000339f, -0.01079374f),
    float3(0.30481631f, -0.00397959f, -0.00575174f), float3(0.23540725f, -0.01785527f, -0.00267638f),
    float3(0.13903224f, -0.01357200f, -0.00121904f), float3(0.06335941f, -0.00577187f, -0.00060492f),
    float3(0.02224595f, -0.00119682f, -0.00031156f), float3(0.00594065f, 0.00020358f, -0.00014573f),
    float3(0.00116184f, 0.00027966f, -0.00005717f),
};
inline float3 node_film(float mu, float eta, float2 film) {
    float nf = max(film.y, 1.e-5f);
    float s2 = max(0.f, 1.f - mu * mu);
    if (s2 >= nf * nf || s2 >= eta * eta)
        return float3(1);
    float ct = sqrt(1.f - s2 / (nf * nf)), cs = sqrt(1.f - s2 / (eta * eta));
    float2 x = float2(mu, nf * mu), y = float2(nf * ct, ct);
    float2 z = float2(nf * ct, eta * ct), t = float2(eta * cs, nf * cs);
    float2 a = (x - y) / (x + y), b = (z - t) / (z + t), ab = a * b;
    float3 rgb = 0.f;
    float phase = 2.f * TAU_F * nf * ct * film.x;
    for (uint i = 0; i < 21u; i++) {
        float2 wave = 2.f * ab * cos(phase / (400.f + 15.f * float(i)));
        float2 reflectance = (a * a + b * b + wave) / (1.f + ab * ab + wave);
        rgb += node_spectral[i] * (.5f * (reflectance.x + reflectance.y));
    }
    return saturate(rgb);
}
inline float3 node_spec(float mu, float eta, float3 tint, float2 film) {
    float f0 = f0_from_ior(eta);
    if (!NB_COMPACT && film.x > .1f) {
        float3 f = node_film(mu, eta, film);
        return f * mix(float3(1), tint, saturate((1.f - f) / max(1.f - f0, 1.e-7f)));
    }
    float v = fresnel_dielectric(mu, eta).x;
    return mix(tint * f0, float3(1), saturate((v - f0) / max(1.f - f0, 1.e-7f)));
}
inline float3 node_vndf(float3 wi, float2 width, float2 u) {
    float3 v = safe_normalize(float3(wi.xy * width, wi.z));
    float z = 1.f - u.y * (1.f + v.z), phi = u.x * TAU_F;
    float2 xy = v.xy + sqrt(max(0.f, 1.f - z * z)) * float2(cos(phi), sin(phi));
    return safe_normalize(float3(xy * width, max(1.e-7f, v.z + z)));
}
inline void node_ggx(thread const Lobe &l, float3 h, float3 wi, float3 wo, thread float &d, thread float &li,
                     thread float &lo) {
    if (l.axis.w <= 0.f)
        return;
    float3 t = l.axis.xyz, b = cross(l.n, t);
    float2 width = max(float2(l.alpha, l.axis.w), float2(1.e-5f));
    float3 m = to_local(h, t, b, l.n);
    float2 slope = m.xy / width;
    float a = dot(slope, slope) + m.z * m.z;
    d = INV_PI_F / (width.x * width.y * a * a);
    float3 i = to_local(wi, t, b, l.n), o = to_local(wo, t, b, l.n);
    float2 ix = i.xy * width, ox = o.xy * width;
    li = .5f * (sqrt(1.f + dot(ix, ix) / max(i.z * i.z, 1.e-15f)) - 1.f);
    lo = .5f * (sqrt(1.f + dot(ox, ox) / max(o.z * o.z, 1.e-15f)) - 1.f);
}
#define NODE_REF(id) reg[uint(leaf[1 + (id) / 4][(id) % 4])]
#define NODE_F(id) NODE_REF(id).x
#define NODE_RGB(id) NODE_REF(id).xyz

// Shadow transmittance and light samples share exactly the surface register program.
inline float4 node_radiance_or_pass(thread const Ctx &ctx, uint tri, float u, float v, float3 wi, bool pass, NodeRay rayInfo=NodeRay{}) {
    device const MatG &m = ctx.mats[ctx.tris[tri].mat];
    device const float4 *g = ctx.objinv + uint(m.pscale);
    NodePoint q = node_point(ctx, tri, u, v, wi, g);
    q.ray=rayInfo;
    float4 reg[64];
    device const float4 *leaf = node_eval(g, q, reg);
    float3 total = 0.f;
    float interact = 0.f;
    for (uint i = 0; i < uint(g[11].y); i++, leaf += 8) {
        uint kind = uint(leaf[0].x);
        float weight = NODE_F(0);
        if (pass) {
            if (kind == 6u)
                total += weight * max(NODE_RGB(1), 0.f);
            else
                interact += weight * (kind == 0u ? saturate(NODE_F(7)) : 1.f);
            if (kind == 0u)
                total += weight * (1.f - saturate(NODE_F(7)));
        } else {
            if (kind == 7u)
                total += weight * NODE_RGB(1) * NODE_F(24);
            if (kind == 0u)
                total += weight * saturate(NODE_F(7)) * NODE_RGB(23) * NODE_F(24);
        }
    }
    return float4(max(total, 0.f), max(interact, 0.f));
}

inline void node_push(thread Closure &cl, thread Aov &aov, bool want, uint kind, float3 n, float3 weight, float3 albedo,
                      float alpha, float eta, float3 tint, float4 axis, float2 film, float3 spec) {
    Lobe l = {kind, alpha, eta, avg3(albedo), n, tint, weight, axis, film, spec};
    push_lobe(cl, l, albedo, alpha, want, aov);
}
// Fujii Oren-Nayar with the multiple scattering compensation from OpenPBR.
inline float node_oren_g(float v) {
    if (v < 1.e-6f)
        return .5f * PI_F - 2.f / 3.f - v;
    float st = sqrt(max(0.f, 1.f - v * v));
    return st * (acos(saturate(v)) - 2.f / 3.f - v * st) + (2.f / 3.f) * st * (1.f - st * st * st) / v;
}
inline float3 node_oren(float3 color, float sigma, float nv, float nl, float vl) {
    float a = 1.f / (PI_F + sigma * (.5f * PI_F - 2.f / 3.f)), b = sigma * a;
    float t = vl - nv * nl;
    if (t > 0.f)
        t /= max(max(nl, nv), 1.e-12f);
    float avg = a * PI_F + b * (TAU_F - 5.6f) / 3.f;
    float loss = (1.f - a * PI_F - b * node_oren_g(nv)) * (1.f - a * PI_F - b * node_oren_g(nl));
    float3 ms = INV_PI_F * color * (avg * loss / max(1.f - avg, 1.e-7f)) / (1.f - color * (1.f - avg));
    return nl * (a + b * t + ms);
}
#ifdef NB_INSTANCED
__attribute__((always_inline)) inline Closure node_surface(uint caustics, thread const Ctx &ctx, thread const NodePoint &q, device const float4 *g,
                            device const float4 *leaf, thread const float4 *reg, float3 wi,float blur,bool want,
                            thread uint &scatter_lobe,
#else
inline Closure node_surface(uint caustics, thread const Ctx &ctx, uint tri, float u, float v, float3 wi, float blur, bool want,
#endif
                            thread Aov &aov, thread float3 &base, thread float &rough, thread float &ior,
                            thread float3 &n, thread float4 &scatter, thread float3 &profile, NodeRay rayInfo) {
#ifndef NB_INSTANCED
    device const float4 *g = ctx.objinv + uint(ctx.mats[ctx.tris[tri].mat].pscale);
    NodePoint q = node_point(ctx, tri, u, v, wi, g);
    q.ray=rayInfo;
    float4 reg[64];
    device const float4 *leaf = node_eval(g, q, reg);
    #endif
    Closure cl;
    cl.tab = ctx.tab;
#ifdef NB_INSTANCED
    // All instanced node graphs are exported from Blender. Ctx::P is
    // absent here. The strict reference keeps its reciprocal closure.
    cl.directional = !NB_REF;
#else
    cl.directional = ctx.P->transport.directional != 0;
#endif
    cl.caustics = caustics;
    cl.n = 0;
    cl.sw_sum = 0.f;
    cl.ng = q.ng;
#ifdef NB_INSTANCED
    // Like Hair Info's Is Strand, a zero corner stride identifies curves.
    // Cycles skips bump shadowing there, even with the material flag set.
    if (q.channelStride != 0u) {
        float3 reference = q.n;
#if NB_BUMP_FOOTPRINT
        if (leaf[0].z > 0.f) reference = reg[uint(leaf[0].z)].xyz;
#endif
        cl.smooth_ref = float4(reference, g[9].w < 0.f ? -1.f : 1.f);
    }
#elif defined(NB_PREPARED_GRAPH)
    cl.smooth_ref = float4(q.n, g[8].w < 0.f ? -1.f : 1.f);
#endif
    cl.emission = 0.f;
    device const float *tab = ctx.tab;
    for (uint i = 0; i < uint(g[11].y); i++, leaf += 8) {
        uint kind = uint(leaf[0].x);
        bool multi = leaf[0].y == 1.f;
        float3 w = float3(NODE_F(0) * saturate(NODE_F(7)));
        if (kind == 6u || maxc(w) <= 0.f)
            continue;
        base = max(NODE_RGB(1), 0.f);
        rough = saturate(NODE_F(3));
        ior = max(NODE_F(4), 1.e-5f);
        n = is_zero(NODE_RGB(2)) ? q.n : safe_normalize(NODE_RGB(2));
        if(!NB_COMPACT && kind==8u){
            float3 ltc=sheen_ltc(tab,dot(n,wi),rough);
            if(ltc.x>1.e-5f && ltc.z>1.e-5f){
                float3 sw=w*base*ltc.z;
                node_push(cl,aov,want,K_SHEEN,n,sw,sw,ltc.x,ltc.y,0.f,0.f,0.f,1.f);
            }
            continue;
        }
        if(!NB_COMPACT && kind==9u){
            float angle=.5f*PI_F*max(.00001f,rough),fade=.5f*PI_F*saturate(ior);
            float3 axis=multi?reflect(-wi,n):n;
            node_push(cl,aov,want,K_TOON,axis,w*base,w*base,angle,fade,n,0.f,0.f,float3(multi?1.f:0.f));
            continue;
        }
#ifdef NB_INSTANCED
        if(!NB_COMPACT && kind==15u){
            float randomFactor=1.f+2.f*(NODE_F(9)-.5f)*saturate(NODE_F(8));
            float beta=clamp(rough*randomFactor,.001f,1.f);
            float radial=NODE_F(5)*randomFactor;
            float3 extinction=log(max(base,1.e-8f))/fiber_scale(radial);
            radial=clamp(radial,.001f,1.f);
            float scale=.62665707f*(radial*(.265f+1.194f*radial)+5.372f*pow(radial,22.f));
            float primary=fiber_variance(max(.001f,beta*(1.f-saturate(NODE_F(6)))));
            float4 params=float4(max(blur,scale),max(blur,primary),0.f,1.f);
            float3 tangent=q.channelStride?q.t:q.fiberTangent;
            // The common fiber basis uses the opposite sign from ribbon v's
            // offset in the azimuthal scattering formula.
            float3 side=safe_normalize(cross(tangent,wi))*q.ribbonHeight;
            node_push(cl,aov,want,K_FIBER,tangent,extinction*extinction,w,
                      max(blur,fiber_variance(beta)),max(1.0001f,ior),side,params,0.f,w);
            continue;
        }
        if(kind==14u){
            bool fallback=is_zero(NODE_RGB(2));
            float3 axis=fallback?(q.channelStride?q.b:q.fiberTangent):safe_normalize(NODE_RGB(2));
            float offset=fallback&&q.channelStride?0.f:-NODE_F(5);
            float3 reflectance=w*base;
            float azimuth=clamp(NODE_F(4),.001f,1.f)*(multi?-1.f:1.f);
            node_push(cl,aov,want,K_FIBER,axis,reflectance,reflectance,clamp(rough,.001f,1.f),azimuth,
                      float3(offset,0,0),float4(q.n,1.f),0.f,1.f);
            continue;
        }
#endif
        if(kind>=10u) continue;
        if (kind == 7u) {
            cl.emission += w * base * NODE_F(24);
            continue;
        }
        if (kind == 1u || kind == 5u) {
            float3 dw = w * base;
            node_push(cl, aov, want, kind == 1u ? K_DIFFUSE : K_TRANSLUCENT, n, dw, dw, 1.f, rough, saturate(base), 0.f,
                      0.f, -1.f);
            continue;
        }
        float3 medium = NODE_RGB(27);
        float4 volume = NODE_REF(26);
        bool thin = !NB_COMPACT && medium.x == 4.f;
#ifndef NB_INSTANCED
        if (medium.x > 0.f && !thin) {
            scatter = volume;
            profile = medium;
        }
#endif
        float3 cn = is_zero(NODE_RGB(12)) ? q.n : safe_normalize(NODE_RGB(12));
        cn = ensure_valid_specular_reflection(q.ng, wi, cn);
        if (!NB_COMPACT && NODE_F(13) > WEIGHT_CUTOFF) {
            float3 ltc = sheen_ltc(tab, dot(cn, wi), saturate(NODE_F(14)));
            if (ltc.x > 1.e-5f && ltc.z > 1.e-5f) {
                float3 sw = w * ltc.z * max(NODE_RGB(15), 0.f) * NODE_F(13);
                node_push(cl, aov, want, K_SHEEN, cn, sw, sw, ltc.x, ltc.y, 0.f, 0.f, 0.f, 1.f);
                w *= max(0.f, 1.f - maxc(max(NODE_RGB(15), 0.f)) * ltc.z * NODE_F(13));
            }
        }
        // Only the reciprocal evaluation adds the multiple-scatter residual.
        // Authored directional layers take their incident gain here instead.
#ifdef NB_PREPARED_GRAPH
#define NB_RECIPROCAL_LAYER (NB_RECIPROCAL && !cl.directional)
#else
#define NB_RECIPROCAL_LAYER NB_RECIPROCAL
#endif
        // With reciprocal transport, compensated_lobe already supplies
        // the energy recovery. Applying the old incident-only gain here
        // would count multiple scattering a second time.
        float coat = NB_RECIPROCAL_LAYER ? saturate(NODE_F(8)) : max(NODE_F(8), 0.f);
#ifdef NB_INSTANCED
        bool reflective=q.allowCaustics.x>0.f, refractive=q.allowCaustics.y>0.f;
#else
        bool reflective=(caustics & 1u) != 0, refractive=(caustics & 2u) != 0;
#endif
        if (reflective && coat > WEIGHT_CUTOFF) {
            float cr = saturate(NODE_F(9)), ca = cr * cr, ce = max(1.f, NODE_F(10)), mu = saturate(dot(cn, wi));
            float albedo = NB_RECIPROCAL_LAYER ? layer_reflection(tab,max(blur,ca),mu,ce) : mix(f0_from_ior(ce), 1.f, tab_s_ior(tab, ca, mu, ce));
            float3 em = NB_RECIPROCAL_LAYER ? float3(1) : energy_multiplier(tab, ca, mu, float3(fresnel_dielectric_fss(ce)));
            node_push(cl, aov, want, K_COAT, cn, w * coat * em, w * coat * albedo, max(blur, ca), ce, 1.f, 0.f, 0.f,
                      1.f);
            float path = rsqrt(max(1.e-8f, 1.f - (1.f - mu * mu) / (ce * ce)));
            w *= max(0.f, 1.f - coat * albedo) * mix(float3(1), pow(max(NODE_RGB(11), 0.f), float3(path)), coat);
        }
        cl.emission += w * NODE_RGB(23) * NODE_F(24);
        float3 sn = ensure_valid_specular_reflection(q.ng, wi, n);
        float mu = saturate(dot(wi, sn)), alpha = rough * rough, ax = max(blur, alpha);
        float glossy_eta = kind == 2u ? -1.f : 1.f;
#ifdef NB_BECKMANN
        // Negative eta marks constant-colour Glossy. -2 selects Beckmann
        // independently of other Glossy nodes in the same shader.
        if (kind == 2u && leaf[0].y == 2.f) glossy_eta = -2.f;
#endif
        float4 axis = 0.f;
        float anis = clamp(NODE_F(18), -.99f, 1.f);
        if (abs(anis) > 1.e-6f) {
            float3 t = is_zero(NODE_RGB(20)) ? q.axis : NODE_RGB(20);
            t = node_unit(t - sn * dot(t, sn));
            float phi = TAU_F * NODE_F(19);
            if (dot(t, t) > .5f) {
                float aspect = sqrt(1.f - .9f * abs(anis));
                if (anis < 0.f)
                    aspect = 1.f / aspect;
                ax = max(blur, alpha / aspect);
                axis = float4(t * cos(phi) + cross(sn, t) * sin(phi), max(blur, alpha * aspect));
#ifdef NB_BECKMANN
                if (glossy_eta == -2.f) {
                    // A standalone Glossy socket uses signed anisotropy.
                    float stretch = anis < 0.f ? 1.f / (1.f + anis) : 1.f - anis;
                    ax = max(blur, alpha * stretch);
                    axis.w = max(blur, alpha / stretch);
                }
#endif
            }
        }
#ifdef NB_BECKMANN
        if (glossy_eta == -2.f && ax * (axis.w > 0.f ? axis.w : ax) <= 2.e-10f) {
            ax = axis.w = 0.f;
        }
#endif
        float2 film = NB_COMPACT ? float2(0) : float2(NODE_F(21), NODE_F(22));
        float3 spec = max(NODE_RGB(17), 0.f);
        float3 cb = saturate(base);
        float metal = kind == 2u ? 1.f : saturate(NODE_F(5));
        if (metal > WEIGHT_CUTOFF) {
            float3 fss = kind == 2u ? cb : mix(cb, float3(1), 1.f / 21.f);
            float3 em = multi && !NB_REF && !NB_RECIPROCAL_LAYER ? energy_multiplier(tab, alpha, mu, fss) : float3(1);
            float3 alb = kind == 2u ? cb : mix(cb, float3(1), pow(1.f - mu, 5.f));
            if(reflective) node_push(cl, aov, want, K_METAL, sn, w * metal * em, w * metal * alb, ax, glossy_eta, cb,
                      axis, film, spec);
            w *= 1.f - metal;
        }
        float trans = kind == 3u || kind == 4u ? 1.f : saturate(NODE_F(6));
        if (thin && trans > WEIGHT_CUTOFF && maxc(w) > 0.f) {
            // Sum internal reflections in a parallel sheet. Only the transmitted
            // lobe changes hemispheres, without the bulk change of direction.
            float2 fc = fresnel_dielectric(mu, ior);
            float3 fr = node_spec(mu, ior, spec, film);
            float3 r1 = fr;
            float3 absorption = fc.y > 0.f ? pow(cb, float3(1.f / fc.y)) : float3(0);
            float3 b = r1 * absorption;
            float3 through = absorption * (1.f - fr) * (1.f - fr) / max(1.f - b * b, 1.e-6f);
            float3 rw = w * trans * (r1 + through * b);
            float3 tw = w * trans * through;
            float ta =
                saturate(alpha * sqrt(max(0.f, 3.4f * (ior - 1.f) * (ior - .5f) * (ior - .5f) / (ior * ior * ior))));
            node_push(cl, aov, want, K_METAL, sn, rw * energy_multiplier(tab, alpha, mu, spec), rw, ax, -1.f, 1.f, 0.f,
                      0.f, 1.f);
            node_push(cl, aov, want, K_THIN, sn, tw * energy_multiplier(tab, ta, mu, float3(1)), tw, max(blur, ta),
                      -1.f, 1.f, 0.f, 0.f, 1.f);
            w *= 1.f - trans;
        } else if (trans > WEIGHT_CUTOFF && maxc(w) > 0.f) {
            float eta = q.back ? 1.f / ior : ior;
            float3 tr = kind == 0u ? sqrt(cb) : float3(1);
            float3 tw = w * trans * (kind == 0u ? float3(1) : base);
            // Preserve single-scatter and refraction-only nodes. Multi-GGX glass
            // uses the same loss term in sampling and evaluation on both profiles.
            Lobe glass={K_GLASS,ax,eta,avg3(tw),sn,tr,tw,axis,film,kind==4u?float3(-1):spec,multi&&kind!=4u,alpha};
            if (cl.directional && multi && kind != 4u && eta != 1.f)
                glass.weight *= glass_energy_multiplier(tab, alpha, mu, eta, tr, true);
            if(reflective||refractive) push_lobe(cl,glass,tw,ax,want,aov);
            w *= 1.f - trans;
        }
        if (maxc(w) <= 0.f)
            continue;
        float f0 = saturate(2.f * max(NODE_F(16), 0.f) * f0_from_ior(ior));
        float root = min(.99999f, sqrt(f0));
        float eta = (1.f + root) / (1.f - root);
        if (ior < 1.f)
            eta = 1.f / eta;
        if (reflective && (eta != 1.f || film.x > .1f)) {
            float s = tab_s_ior(tab, alpha, mu, max(eta, 1.f / eta));
            float3 alb = film.x > .1f ? node_film(mu, eta, film) : mix(f0 * spec, float3(1), s);
            float3 em =
                multi && !NB_REF && !NB_RECIPROCAL_LAYER ? energy_multiplier(tab, alpha, mu, float3(fresnel_dielectric_fss(eta)) * spec) : float3(1);
            // Cycles attenuates the substrate once using the specular
            // albedo at the incident angle, even for a single dielectric.
            // Keep the reciprocal integral exclusive to the reference path.
            const float3 layer = NB_RECIPROCAL_LAYER && film.x<=.1f ? float3(layer_reflection(tab,ax,mu,eta)) * spec : alb * em * tab_e(tab, alpha, mu).x;
            float3 proposal = layer;
#ifdef NB_MASKED_LIGHT_PDF
            // Cycles uses the Schlick estimate times its GGX darkening
            // for closure selection. The reciprocal layer stays unchanged.
            if (NB_RECIPROCAL_LAYER && film.x <= .1f) {
                float3 fss = float3(fresnel_dielectric_fss(eta)) * spec;
                float3 gain = multi ? energy_multiplier(tab, alpha, mu, fss) : float3(1.f);
                proposal = alb * tab_e(tab, alpha, mu).x * gain;
            }
#endif
            node_push(cl, aov, want, K_SPEC, sn, w * em, w * proposal, ax, eta, 1.f, axis, film, spec);
            w *= max(1.f - maxc(layer), 0.f);
        }
#undef NB_RECIPROCAL_LAYER
        float3 dw = w * base;
        if (thin && volume.w > 0.f) {
            float3 tw = dw * volume.w * saturate(.5f + .5f * medium.y);
            dw -= tw;
            node_push(cl, aov, want, K_TRANSLUCENT, n, tw, tw, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f);
        }
#ifdef NB_INSTANCED
        // The projected diffusion profile belongs to this leaf. A Mix
        // may have emitted an unrelated diffuse closure before it.
        uint slot = cl.n;
#endif
        node_push(cl, aov, want, K_DIFFUSE, n, dw, dw, 1.f, saturate(NODE_F(25)), cb, 0.f, 0.f, -1.f);
#ifdef NB_INSTANCED
        if (medium.x > 0.f && !thin && cl.n > slot) {
#ifdef NB_LEGACY_WALK
            // The legacy walk uses the same effective IOR as the
            // Principled specular layer, after its level adjustment.
            if (medium.x == 1.f) ior = eta;
#endif
            scatter_lobe = slot;
            scatter = volume;
            profile = medium;
        }
#endif
    }
    return cl;
}
// Uniform coefficients, valid inside one closed, consistently oriented shell.
struct NodeMedium {
    float3 extinction, scattering, emission;
    float anisotropy;
};
inline NodeMedium node_medium(device const float4 *g, bool camera=false){
    NodePoint q={};
    q.ray.flags=uint(camera);
    float4 reg[64];
    device const float4 *leaf=node_eval(g,q,reg);
    uint kind=uint(leaf->x);
    float density=max(NODE_F(3),0.f);
    float3 color=max(0.f,NODE_RGB(1));
    float3 scattering=kind==11u?float3(0):color*density;
    float3 absorb=kind==12u?float3(0):max(0.f,1.f-color)*density;
    if(kind==13u) absorb*=max(0.f,1.f-sqrt(max(NODE_RGB(5),0.f)));
    return NodeMedium{scattering+absorb,scattering,max(0.f,NODE_RGB(23)*NODE_F(24)),clamp(NODE_F(4),-.999f,.999f)};
}
#undef NODE_REF
#undef NODE_F
#undef NODE_RGB

// Invert the dipole diffuse-reflectance fit for the skin profile.
inline float3 node_skin_radius(float3 color, float eta) {
    float inv = 1.f / eta;
    float dr = inv * (.710f - 1.44f * inv) + .668f + .0636f * eta;
    float k = (4.f / 3.f) * (1.f + dr) / (1.f - dr);
    float3 lo = 0.f, hi = 1.f;
    for (int i = 0; i < 12; i++) {
        float3 x = .5f * (lo + hi), d = sqrt(3.f * (1.f - x));
        bool3 lower = .5f * x * exp(-d) * (1.f + exp(-k * d)) < color;
        lo = select(lo, x, lower);
        hi = select(x, hi, lower);
    }
    float3 a = select(.5f * (lo + hi), float3(.999999f), color >= .995f);
    return sqrt(3.f * (1.f - a));
}

#endif // NB_PLAIN_GRAPH
