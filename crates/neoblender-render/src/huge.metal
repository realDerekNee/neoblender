// Indexed, two-level Metal RT path for opaque diffuse assets. All materials
// use the same integrator. No scene tags, baked visibility or screen caches.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Params {
    float4 eye, forward, right, up, sun, sky;
    uint4 frame;  // width, height, seed, total samples
    uint4 batch;  // first sample, sample count
};
struct Geometry {
    float4 color;
    uint vertexStart, index, uv, textureStart, size;
    uint affine, pad[2];
};
struct Instance {
    packed_float3 axes[3];
    packed_float3 offset;
    uint flags, mask, functionOffset, mesh;
};
struct Surface {
    float3 albedo, normal, origin;
};

inline uint hash32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float random01(uint x) { return float(hash32(x) >> 8) * 0x1p-24f; }

// A separately shifted Hammersley set per pixel. Permute the cosine
// samples relative to the lens so repeated subpixel positions do not
// select the same hemisphere directions on successive pixels.
inline float2 sequence(uint i, uint n, uint key) {
    return fract(float2(float(i) / float(n), float(reverse_bits(i))*0x1p-32f)
                 + float2(random01(key), random01(key+1)));
}

inline float3 cosineDirection(float3 n, float2 uv) {
    float3 x = normalize(cross(abs(n.z)<0.95f ? float3(0,0,1) : float3(0,1,0),n));
    float c;
    float s = sincos(2*M_PI_F*uv.y,c);
    return sqrt(uv.x)*(c*x+s*cross(n,x))+sqrt(1.0f-uv.x)*n;
}

inline float3 texel(const device uchar4 *data, uint index) {
    return float3(data[index].zyx)*(1.0f/255.0f);
}
inline float3 bilinear(const device uchar4 *data, uint side, float2 uv) {
    float2 t = fract(uv)*float(side)-0.5f;
    uint2 a = uint2(int2(floor(t))) & (side-1);
    uint2 b = (a+1) & (side-1);
    float2 d = fract(t);
    return mix(mix(texel(data,a.x+a.y*side), texel(data,b.x+a.y*side), d.x),
               mix(texel(data,a.x+b.y*side), texel(data,b.x+b.y*side), d.x), d.y);
}

using Hit = intersection_result<triangle_data, instancing, curve_data>;
inline Surface surface(Hit hit, ray r, const device Geometry *geometry, const device Instance *instances,
                       const device packed_float3 *positions, const device uint *indices,
                       const device float2 *uv, const device uchar4 *atlas) {
    const device Instance &inst = instances[hit.instance_id];
    const device Geometry &g = geometry[inst.mesh];
    const device packed_float3 *p = positions+g.vertexStart;
    float3 point = r.origin + r.direction*hit.distance;
    float3 color = g.color.xyz;
    float3 n;
    float tolerance = 0;
    if (hit.type == intersection_type::curve) {
        uint i = hit.primitive_id*2;
        float3 center = mix(float3(p[i]),float3(p[i+1]), hit.curve_parameter);
        float3 delta = (point - float3(inst.offset))-center;
        n = dot(delta,delta)>1e-18f ? normalize(delta) : -r.direction;
    } else {
        const device uint *tri = indices+g.index+3*hit.primitive_id;
        uint a = tri[0], b = tri[1], c = tri[2];
        float3 v = p[a];
        float3 e = float3(p[b])-v, f = float3(p[c])-v;
        if (g.affine) {
            float3x3 model(float3(inst.axes[0]),float3(inst.axes[1]),float3(inst.axes[2]));
            e = model*e;
            f = model*f;
        }
        n = normalize(cross(e,f));
        // A near hit on a very large triangle can lose far more than one
        // hit-distance ULP. Reproject to the plane and account for the
        // edge extent when spawning a secondary ray.
        if (g.affine) v = float3(inst.axes[0])*v.x+float3(inst.axes[1])*v.y+float3(inst.axes[2])*v.z;
        point += n*dot(n,v-(point-float3(inst.offset)));
        float3 span = max(abs(e),abs(f));
        tolerance = 2*FLT_EPSILON*max3(span.x,span.y,span.z);
        if (g.size) {
            float2 st = hit.triangle_barycentric_coord;
            float2 coord = uv[g.uv+a]*(1-st.x-st.y)+uv[g.uv+b]*st.x+uv[g.uv+c]*st.y;
            color *= bilinear(atlas+g.textureStart, g.size, coord);
        }
    }
    n = dot(n,r.direction)>0 ? -n : n;
    float epsilon = 8*FLT_EPSILON*max(1.f,max(hit.distance, max3(abs(point.x),abs(point.y),abs(point.z))));
    return Surface{color,n,point+max(epsilon,tolerance)*n};
}

inline float direct(instance_acceleration_structure world, Surface surf, float4 sun) {
    float nl = dot(surf.normal, sun.xyz);
    if (nl<=0.f) return 0.f;
    intersector<triangle_data,instancing,curve_data> shadow;
    shadow.accept_any_intersection(true);
    ray r(surf.origin,sun.xyz,0.f,INFINITY);
    return shadow.intersect(r,world,0xff).type == intersection_type::none ? nl*sun.w : 0.f;
}

struct Guide {
    float4 direct, bounce;  // radiance sums, w = depth sum
    float4 albedo;          // w = number of primary fiber hits
    float4 angle;           // view/sun cosines, sampled view cosine, variation flag
};

kernel void huge_trace(instance_acceleration_structure world [[buffer(0)]],
                       constant Params &params [[buffer(1)]],
                       const device Geometry *geometry [[buffer(2)]],
                       const device Instance *instances [[buffer(3)]],
                       const device packed_float3 *positions [[buffer(4)]],
                       const device uint *indices [[buffer(5)]],
                       const device float2 *uv [[buffer(6)]],
                       const device uchar4 *atlas [[buffer(7)]],
                       device float4 *image [[buffer(8)]],
                       device Guide *guide [[buffer(9)]],
                       uint2 xy [[thread_position_in_grid]]) {
    uint w = params.frame.x, h = params.frame.y;
    uint px = xy.x+xy.y*w;
    uint key = hash32(px ^ hash32(params.frame.z));
    float3 sum = params.batch.x ? image[px].xyz : float3(0);
    bool split = params.batch.z != 0;
    Guide g = {};
    if (split && params.batch.x) g = guide[px];
    intersector<triangle_data,instancing,curve_data> closest;
    for(uint slot=params.batch.x; slot<params.batch.x+params.batch.y; ++slot) {
        uint i=slot;
        if (split && params.frame.w>=8) {
            uint n=params.frame.w;
            // Both indirect samples occur within the first four. Stop only
            // when that pilot saw no curves and constant direct radiance.
            if (slot>=4 && g.albedo.w==0 && g.angle.w==0) {
                if (slot==4) {
                    g.direct*=float(n)*0.25f;
                    g.albedo*=float(n)*0.25f;
                    g.angle.xy*=float(n)*0.25f;
                }
                break;
            }
            // Swap disjoint pairs to spread pilot locations across the film
            // footprint without ever repeating or dropping a later index.
            uint b=n/2+1, c=n/4, d=3*n/4;
            if (slot==1) i=b; else if (slot==b) i=1;
            if (c>3 && slot==2) i=c; else if (c>3 && slot==c) i=2;
            if (slot==3) i=d; else if (slot==d) i=3;
        }
        float2 sub = sequence(i,params.frame.w,key);
        float2 film = (float2(xy)+sub-0.5f*float2(w,h))/float(w);
        float3 d = normalize(params.forward.xyz + params.right.xyz*film.x - params.up.xyz*film.y);
        ray primary(params.eye.xyz,d,0.1f,10000.f);
        Hit h1 = closest.intersect(primary,world,0xff);
        if (h1.type==intersection_type::none) {
            if (split) {
                if (g.direct.w>0) g.angle.w=1;
                g.direct.xyz += params.sky.xyz;
            }
            else sum += params.sky.xyz;
            continue;
        }
        Surface a = surface(h1,primary,geometry,instances,positions,indices,uv,atlas);
        float3 L = float3(direct(world,a,params.sun));
        if (split) {
            if (slot>0 && slot<4 &&
                (g.direct.w==0 || any(abs(g.direct.xyz-a.albedo*L*float(slot))>0.0001f)))
                g.angle.w=1;
            g.direct.xyz += a.albedo*L;
            g.direct.w += h1.distance;
            g.albedo.xyz += a.albedo;
            float2 angles = float2(-dot(a.normal,d),max(dot(a.normal,params.sun.xyz),0.f));
            g.angle.xy += angles;
            g.albedo.w += float(h1.type==intersection_type::curve);
            // Random film shift makes either selected sample marginally uniform.
            if (i!=0 && i!=params.frame.w/2+1) continue;
            g.bounce.w += h1.distance;
            g.angle.z += angles.x;
            L = 0;
        }
        uint j = (i + key%params.frame.w)%params.frame.w;
        if ((params.frame.w & (params.frame.w-1)) == 0)
            j = ((i^key)*0x9e3779b9u)&(params.frame.w-1);
        ray bounce(a.origin,cosineDirection(a.normal, sequence(j,params.frame.w,key+2)),0.f,INFINITY);
        Hit h2 = closest.intersect(bounce,world,0xff);
        if (h2.type==intersection_type::none) {
            L += params.sky.xyz;
        } else {
            Surface b = surface(h2,bounce,geometry,instances,positions,indices,uv,atlas);
            // Cycles stops at the next surface after the diffuse limit.
            // A ray escaping from the last vertex still sees the world.
            float3 incoming = float3(direct(world,b,params.sun));
            uint q = hash32(key^i);
            float3 exitDir = cosineDirection(b.normal,float2(random01(q),random01(q+1)));
            intersector<triangle_data,instancing,curve_data> skyTest;
            skyTest.accept_any_intersection(true);
            ray escape(b.origin,exitDir,0.f,INFINITY);
            if (skyTest.intersect(escape,world,0xff).type==intersection_type::none)
                incoming += params.sky.xyz;
            L += b.albedo*incoming;
        }
        if (split) g.bounce.xyz += a.albedo*L;
        else sum += a.albedo*L;
    }
    if (split) guide[px] = g;
    else image[px] = float4(sum,1);
}

// Regress the noisy lighting against depth and orientation. Use the less
// noisy full-sample features as predictors at the center pixel. The outgoing
// cosine helps distinguish the open sky from the underside of the fur.
inline float3 predict(float4 sum, float4 z, float4 a, float zz, float aa, float za, float ridge) {
    float3 avg=sum.xyz/sum.w;
    float vz=zz-z.w*z.w/sum.w+0.055f*sum.w;
    float va=aa-a.w*a.w/sum.w+ridge*sum.w;
    float cov=za-z.w*a.w/sum.w;
    float3 dz=z.xyz-avg*z.w;
    float3 da=a.xyz-avg*a.w;
    float3 correction = ((va*dz-cov*da)*z.w+(vz*da-cov*dz)*a.w) / (sum.w*(vz*va-cov*cov));
    return clamp(avg-correction,avg*0.05f,avg*3.f);
}

// Filter indirect radiance across matching surfaces. Preserve direct-light
// edges, with a narrow extra filter for subpixel strand coverage.
kernel void reconstruct(constant Params &p [[buffer(0)]],
                        const device Guide *input [[buffer(1)]],
                        device float4 *image [[buffer(2)]],uint2 xy [[thread_position_in_grid]]) {
    uint w = p.frame.x, h = p.frame.y, id = xy.x+xy.y*w;
    Guide center = input[id];
    float spp = float(p.frame.w);
    float4 a = center.albedo/spp;
    float depth = center.direct.w;
    float4 bounced=0, lit=0;
    float4 depthLight=0, depthSun=0;
    float second=0, sunSecond=0;
    float4 facingLight=0, facingSun=0;
    float2 interaction=0, square=0;
    float scale=1000.f/(depth/spp+0.0001f);
    for(int y=-4;y<=4;++y) for(int x=-4;x<=4;++x) {
        int2 t = clamp(int2(xy)+int2(x,y),int2(0),int2(w-1,h-1));
        Guide g = input[t.x+t.y*w];
        float4 d = a-g.albedo/spp;
        float dz = abs(g.direct.w-depth)/(0.01f*depth+1.e-4f);
        float dist = float(x*x+y*y);
        float edge = 46*dot(d,d)+dz;
        float sw = exp2(-0.094f*dist-edge);
        float lw = exp2(-0.65f*dist-edge);
        // Fit lighting versus the depth of the two actually traced samples,
        // then query at the less noisy full-coverage depth. Foreground
        // fibers tend to see more of the sky than fibers behind them.
        float z=clamp((g.bounce.w*0.5f-depth/spp)*scale,-6.f,6.f);
        float4 signal=float4(g.bounce.xyz,1);
        bounced += signal*sw;
        depthLight += signal*(sw*z);
        second += sw*z*z;
        float cameraZ = clamp((g.direct.w-depth)*scale/spp,-6.f,6.f);
        float4 visible = float4(g.direct.xyz,1);
        lit += visible*lw;
        depthSun += visible*(lw*cameraZ);
        sunSecond += lw*cameraZ*cameraZ;
        float2 projected = float2(0.5f*g.angle.z,g.angle.y/spp)-center.angle.xy/spp;
        interaction += float2(sw*z,lw*cameraZ)*projected;
        square += float2(sw,lw)*projected*projected;
        facingLight += signal*(sw*projected.x);
        facingSun += visible*(lw*projected.y);
    }
    float3 avg = bounced.xyz/bounced.w;
    float3 sunPredict=predict(lit,depthSun,facingSun,sunSecond,square.y,interaction.y,0.006f);
    float3 skyPredict=predict(bounced,depthLight,facingLight,second,square.x,interaction.x,0.02f);
    float3 sun = mix(center.direct.xyz,sunPredict,a.w*min(0.7f,8.f/spp));
    float3 indirect = mix(avg,skyPredict,a.w);
    image[id] = float4(sun + 0.5f*spp*indirect,1);
}
