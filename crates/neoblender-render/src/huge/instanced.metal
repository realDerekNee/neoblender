// Included into the native path tracer after its common closure library.
// Submissions write a fresh sample of Combined, Emit and AO at every pixel.
using SceneAS=instance_acceleration_structure;
using ProjectHit=intersection_result<triangle_data,instancing,curve_data>;
struct Batch{uint w,h,sample,spp,seed,lights,pad0,pad1,firstRow;};
// Last lane is a root UV flag for curves, or the linked interior program
// offset for triangles with a combined surface/volume boundary.
struct ProjectMesh{uint base,count,stride,channel,program,flags,indices,rootOrVolume;};
struct ProjectPlacement{packed_float3 x,y,z,offset;float mesh,mask,random,objectID;};
struct Corner{packed_float3 p,n;float2 uv;};
struct LampData{
    float4 center,x,y,z,power,weights;
#if NB_LAMP_RANGE
    float4 range;
#endif
};
#if NB_LAMP_RANGE
// Mix Shader with a Smoother Step mapping of the actual ray distance.
// The same profile applies to a sampled point and to a BSDF light hit.
inline float lamp_range(constant LampData &l,float distance){
    float4 m=l.range;
    if(m.y==0.f)return 1.f;
    if(m.y<0.f){
        float d2=distance*distance;
        float gain=m.y==-1.f?1.f:m.y==-2.f?distance:d2;
        return m.x>0.f ? gain*(d2/(m.x+d2)) : gain;
    }
    float t=saturate((distance-m.x)*m.y);
    float f=t*t*t*(t*(6.f*t-15.f)+10.f);
    return saturate(mix(m.z,m.w,f));
}
#endif
struct Frame{
    float4 rgb,emit,ao;
#if NB_CAMERA_PASSES
    // xyz = camera-visible background, w = filtered mist. The otherwise
    // constant emit.w stores the first camera sample's unfiltered depth.
    float4 skyMist;
#endif
};
#ifdef NB_REPLAY
// One bounded record per pixel and path step, excluding visibility, AO and
// subsurface probe rays. Replay never feeds the scored film.
struct RayRecord {
    float4 origin, direction;
    uint mask, shape, kind, flags;
};
#endif
struct SceneBuffers{
    constant float4 *cam;
    constant LampData *lights;
    device const ProjectMesh *mesh;
    device const ProjectPlacement *places;
    device const Corner *corners;
    device const float4 *points;
    device const float4 *roots;
    device const float *arcs;
    device const float4 *channels;
    device const float4 *programs;
    device const float *tables;
    device atomic_uint *fault;
#ifdef NB_DEBUG_INTERVAL
    uint2 pixel;
#endif
#ifdef NB_REPLAY
    uint variant;
    device uint4 *counts;
#endif
};
// Only physical triangle slices carry a negative mask in the private
// placement table (the hardware descriptor always has the original mask).
// Convert at the intersection boundary, before checking identity or looking
// up a corner, an attribute, a medium or an emitter. The CDF and the wave
// continuation queues already contain source IDs and require no conversion.
inline uint2 source_ids(thread const SceneBuffers &b,uint id,uint primitive){
    float link=b.places[id].mask;
    if(link<0.f)return uint2(uint(-link)-1u,primitive+uint(b.places[id].random));
    return uint2(id,primitive);
}
inline ProjectHit source_hit(thread const SceneBuffers &b,ProjectHit h){
    if(h.type==intersection_type::triangle){
        uint2 key=source_ids(b,h.instance_id,h.primitive_id);
        h.instance_id=key.x;
        h.primitive_id=key.y;
    }
    return h;
}
// Count every candidate, including filtered ribbon and non-local hits.
// The driver owns each individual intersection call. These bounds apply
// to work issued by the shader, never to the internals of a driver call.
enum : uint {
    NB_QUERY_LIMIT=4096u, NB_SHADOW_LIMIT=256u, NB_WALK_LIMIT=96u,
    NB_BAD_QUERY=1u, NB_BAD_INTERVAL=2u, NB_BAD_RAY=4u, NB_WALK_EXHAUSTED=8u
};
inline void reject_walk(thread const SceneBuffers &b,uint reason){
    atomic_fetch_or_explicit(b.fault,reason,memory_order_relaxed);
}
inline bool forward_hit(float prior,float distance,float next){
    return distance>=prior && next>distance && isfinite(next);
}
enum : uint { NB_TRANSMIT=0u, NB_DISK=1u };
#ifdef NB_DEBUG_INTERVAL
// One first failure per site. The host reads only after the command buffer fence.
inline void trace_interval(thread const SceneBuffers &b,uint site,float prior,ProjectHit h,float next){
    device atomic_uint *record=b.fault+1u+site*9u;
    if(atomic_fetch_add_explicit(record,1u,memory_order_relaxed))return;
    uint words[]={b.pixel.x,b.pixel.y,as_type<uint>(prior),as_type<uint>(h.distance),as_type<uint>(next),
                  uint(h.type==intersection_type::curve),h.instance_id,h.primitive_id};
    for(uint i=0;i<8;i++)atomic_store_explicit(record+i+1,words[i],memory_order_relaxed);
}
#endif

// Only a finite positive ribbon distance one representable step below the
// lower bound is eligible for a fresh query. Never move the lower bound back.
inline bool rounded_below(float distance,float lower){
    uint bits=as_type<uint>(distance);
    return bits>0u && bits<0x7f7fffffu && bits+1u==as_type<uint>(lower);
}
// Reject self hits using the radius of the candidate strand, even for rays
// leaving a different strand. A query makes progress through the BVH without
// restarting an intersection at a rounded copy of the previous hit distance.
inline bool accept_ribbon(thread const SceneBuffers &b,uint id,uint primitive,float t,float distance){
    ProjectMesh geo=b.mesh[uint(b.places[id].mesh)];
    uint k=geo.base+primitive+3u*(primitive/(geo.stride-3u))+1u;
    float a=b.points[k].w,c=b.points[k+1].w;
    float x=.5f*(c-b.points[k-1].w),y=.5f*(b.points[k+2].w-a);
    float radius=a+t*(x+t*((3.f*(c-a)-2.f*x-y)+t*(2.f*(a-c)+x+y)));
    return distance>2.f*radius;
}
template<bool retry=false>
inline ProjectHit intersect_scene(SceneAS as,thread const SceneBuffers &b,ray r,uint mask){
#if NB_ROUND
    intersection_query<triangle_data,instancing,curve_data> it;
    if(retry){
        // The instance Opaque flag otherwise bypasses candidate filtering.
        intersection_params ip;
        ip.force_opacity(forced_opacity::non_opaque);
        it.reset(r,as,mask,ip);
    }else it.reset(r,as,mask);
    for(uint candidates=0;it.next();++candidates){
        if(candidates==NB_QUERY_LIMIT){reject_walk(b,NB_BAD_QUERY);return ProjectHit{};}
        if(retry){
            bool curve=it.get_candidate_intersection_type()==intersection_type::curve;
            float t=curve?it.get_candidate_curve_distance():it.get_candidate_triangle_distance();
            if(curve && rounded_below(t,r.min_distance))continue;
            if(!(t>=r.min_distance && isfinite(t))){reject_walk(b,NB_BAD_INTERVAL);return ProjectHit{};}
            if(!curve){it.commit_triangle_intersection();continue;}
        }
        if(it.get_candidate_intersection_type()==intersection_type::curve &&
           accept_ribbon(b,it.get_candidate_instance_id(),it.get_candidate_primitive_id(),
                          it.get_candidate_curve_parameter(),it.get_candidate_curve_distance()))
            it.commit_curve_intersection();
    }
    ProjectHit h={};
    h.type=it.get_committed_intersection_type();
    if(h.type!=intersection_type::none){
        h.distance=it.get_committed_distance();
        h.instance_id=it.get_committed_instance_id();
        h.primitive_id=it.get_committed_primitive_id();
        if(h.type==intersection_type::curve) h.curve_parameter=it.get_committed_curve_parameter();
        else h.triangle_barycentric_coord=it.get_committed_triangle_barycentric_coord();
    }
    return source_hit(b,h);
#else
    intersector<triangle_data,instancing,curve_data> tr;
    return source_hit(b,tr.intersect(r,as,mask));
#endif
}

inline float walk_next(uint site,float t){
    return site==NB_DISK ? t+max(1.e-7f,t*4.f*FLT_EPSILON) : t+max(1.e-6f,t*8.f*FLT_EPSILON);
}

// A rounded curve may hide a valid exit or blocker. Search the identical
// interval once, without committing that candidate. No new sample or bounce.
inline bool check_interval(SceneAS as,thread const SceneBuffers &b,uint site,ray r,
                           thread ProjectHit &hit,thread float &next){
    next=walk_next(site,hit.distance);
    if(forward_hit(r.min_distance,hit.distance,next))return true;
#ifdef NB_DEBUG_INTERVAL
    trace_interval(b,site,r.min_distance,hit,next);
#endif
#if NB_ROUND
    if(hit.type==intersection_type::curve && rounded_below(hit.distance,r.min_distance) &&
       next>hit.distance && isfinite(next)){
        hit=intersect_scene<true>(as,b,r,site==NB_DISK?63u:16u);
        if(hit.type==intersection_type::none)return true;
        next=walk_next(site,hit.distance);
        if(forward_hit(r.min_distance,hit.distance,next))return true;
    }
#endif
    reject_walk(b,NB_BAD_INTERVAL);
    return false;
}

inline float3x3 covectors(float3x3 a){
    float3 x=cross(a[1],a[2]);
    float d=dot(x,a[0]);
    return float3x3(x,cross(a[2],a[0]),cross(a[0],a[1]))*(1.f/copysign(max(abs(d),1.e-30f),d));
}
inline float random_f(thread uint &s){
    s+=0x9e3779b9u;
    return float(hash_u32(s)>>8)*0x1p-24f;
}
inline float2 pair_sample(thread uint &s){
    float a=random_f(s);return float2(a,random_f(s));
}
inline float4 quad_sample(thread uint &s){
    float2 a=pair_sample(s);return float4(a,pair_sample(s));
}
inline float2 polar(float2 u){return float2(cos(TAU_F*u.y),sin(TAU_F*u.y))*sqrt(u.x);}
#if NB_OPTICAL_TREE
// Match the packed vertex normal precision before (not after) barycentric
// interpolation. The discrepancy is visible after several smooth interfaces.
inline float3 optical_corner(float3 n){
    float2 uv=n.xy/(dot(abs(n),float3(1.f))+1.e-6f);
    if(n.z<0.f)uv=copysign(1.f-abs(uv.yx),uv);
    uv=floor(clamp(uv*32767.5f+32768.f,0.f,65535.f))*(2.f/65535.f)-1.f;
    float z=1.f-abs(uv.x)-abs(uv.y);
    return normalize(float3(uv-copysign(float2(max(0.f,-z)),uv),z));
}
#endif
inline float3 surface_offset(float3 p,float3 n,float3 v){
    return p+copysign(1.f,dot(n,v))*n*max(2.e-6f,2.e-6f*maxc(abs(p)));
}
__attribute__((always_inline)) inline NodePoint project_point(thread const SceneBuffers &b,ProjectHit h,ray r,NodeRay info,float2 window){
    NodePoint q={};
    ProjectPlacement inst=b.places[h.instance_id];
    ProjectMesh mesh=b.mesh[uint(inst.mesh)];
    q.random=inst.random;
    q.p=r.origin+h.distance*r.direction;
    q.wi=-r.direction;
    q.emitter=inst.offset;
    q.ray=info;q.ray.distance=h.distance;
    q.window=window;
    q.view=q.p-b.cam[0].xyz;
    q.view=float3(dot(q.view,b.cam[2].xyz),dot(q.view,b.cam[3].xyz),dot(q.view,b.cam[1].xyz));
    // Window on an indirect hit is its own camera projection. Inheriting
    // the primary sample pins reflections of window-mapped emitters to
    // the foreground pixel. The lens sample still owns the primary UV.
    if((info.flags&1u)==0u && abs(q.view.z)>1.e-7f){
        q.window=(q.view.xy/q.view.z-b.cam[4].xy)/(b.cam[4].zw-b.cam[4].xy);
    }
    if(h.type==intersection_type::curve){
        uint strand=h.primitive_id/(mesh.stride-3u);
        uint k=mesh.base+h.primitive_id+3u*strand+1u;
        float4 a=b.points[k],c=b.points[k+1];
        float t=h.curve_parameter;
        float4 va=.5f*(c-b.points[k-1]),vb=.5f*(b.points[k+2]-a);
        float4 m=3.f*(c-a)-2.f*va-vb,u=2.f*(a-c)+va+vb;
        float4 point=a+t*(va+t*(m+t*u));
        // The curve AS and control points share emitter space. A rigid
        // placement moves both the ribbon centre and its tangent. Keep the
        // original position available for object-space shader inputs.
        float3x3 basis=float3x3(float3(inst.x),float3(inst.y),float3(inst.z));
        float3 center=basis*point.xyz+float3(inst.offset);
        float3 tangent=safe_normalize(basis*(va.xyz+t*(2.f*m.xyz+3.f*t*u.xyz)));
        q.fiberTangent=tangent;q.axis=tangent;
        q.n=q.ng=q.local_n=safe_normalize(q.wi-dot(tangent,q.wi)*tangent);
        q.localPosition=point.xyz;
        float3 ribbonAxis=safe_normalize(cross(tangent,q.wi));
        q.ribbonHeight=clamp(dot(q.p-center,ribbonAxis)/max(point.w,1.e-8f),-1.f,1.f);
#if NB_ROUND
        q.ng=q.wi;
        q.n=q.local_n=safe_normalize(q.n*sqrt(max(0.f,1.f-q.ribbonHeight*q.ribbonHeight))+ribbonAxis*q.ribbonHeight);
#else
        q.p=center;
#endif
        q.b=cross(q.n,tangent);q.t=tangent;
        float4 root=b.roots[2u*(mesh.channel+strand)];
        q.uv=root.xy;
        q.strandColor=mesh.rootOrVolume?float4(root.xy,0,1):b.roots[2u*(mesh.channel+strand)+1u];
        // Hair Info Random uses the two-word Jenkins hash of (ordinal, 0).
        // Subtract four from all lanes to reuse the three-word initializer.
        // Old exports use a nonnegative per-system particle index.
        float variation;
        if(root.w<0.f){
            uint ordinal=uint(-root.w)-1u;
            variation=float(hash_uint3(ordinal-4u,0u-4u,0u-4u))/4294967295.f;
        }else variation=to_unit(hash_u32(uint(root.w)));
        q.strand=float4(mix(b.arcs[k],b.arcs[k+1],t),root.z,max(0.f,2.f*point.w),variation);
        return q;
    }
    float3x3 model=float3x3(float3(inst.x),float3(inst.y),float3(inst.z));
    q.normalToWorld=covectors(model);
    uint k=mesh.base+h.primitive_id*3u;
    Corner a=b.corners[k],c=b.corners[k+1],d=b.corners[k+2];
    float2 uv=h.triangle_barycentric_coord;
    float3 weights=float3(1.f-uv.x-uv.y,uv);
    q.bary=weights;
    float3 localP=float3(a.p)*weights.x+float3(c.p)*weights.y+float3(d.p)*weights.z;
    q.localPosition=localP;
    q.p=model*localP+float3(inst.offset);
    float3 x=model*(float3(c.p)-float3(a.p)),y=model*(float3(d.p)-float3(a.p));
    q.ng=safe_normalize(cross(x,y));
    if(dot(cross(model[0],model[1]),model[2])<0.f)q.ng=-q.ng;
    q.back=dot(q.ng,q.wi)<0.f;
#if NB_OPTICAL_TREE
    q.local_n=safe_normalize(optical_corner(a.n)*weights.x+optical_corner(c.n)*weights.y+optical_corner(d.n)*weights.z);
#else
    q.local_n=safe_normalize(float3(a.n)*weights.x+float3(c.n)*weights.y+float3(d.n)*weights.z);
#endif
    if(q.back){q.ng=-q.ng;q.local_n=-q.local_n;}
    q.n=safe_normalize(q.normalToWorld*q.local_n);
    q.uv=weights.x*a.uv+weights.y*c.uv+weights.z*d.uv;
    q.attributes=uint3(0,1,2)+3u*h.primitive_id;
    q.channels=b.channels+mesh.channel;q.channelStride=mesh.count*3u;
    make_frame(q.n,q.t,q.b);
    float2 e=c.uv-a.uv,f=d.uv-a.uv;
    float det=e.x*f.y-e.y*f.x;
    if(abs(det)>1.e-14f){
        q.du=(x*f.y-y*e.y)/det;
        q.dv=(y*e.x-x*f.x)/det;
        q.t=safe_normalize(q.du-dot(q.n,q.du)*q.n);
        q.b=cross(q.n,q.t)*sign(dot(cross(q.n,q.t),q.dv));
    }
#if NB_BUMP_FOOTPRINT
    // Reconstruct compact perspective differentials at the projected hit,
    // including the distance travelled through any transparent camera sheets.
    float2 pixel=(b.cam[4].zw-b.cam[4].xy)/b.cam[10].zw;
    float3 center=q.view/max(1.e-6f,abs(q.view.z));
    float3 axis=safe_normalize(center);
    q.pixel=.5f*length(q.view)*(distance(axis,safe_normalize(center+float3(pixel.x,0,0)))+
                              distance(axis,safe_normalize(center+float3(0,pixel.y,0))));
#endif
#if NB_GENERATED_SHIFT
    // Differentiate interpolated rest positions in the *deformed* tangent
    // plane. This also covers a non-uniform scale or a mirrored instance.
    float3 face=cross(x,y);
#if NB_BUMP_FOOTPRINT
    float3 tx=bump_x(q.ng),ty=cross(q.ng,tx);
    float step=q.pixel;
#else
    float3 tx=q.t,ty=q.b;
    float step=NODE_STEP_SIZE;
#endif
    float inv=step/max(dot(face,face),1.e-30f);
    float3 du=cross(y,face)*inv,dv=cross(face,x)*inv;
    q.restStep=float4(dot(tx,du),dot(tx,dv),dot(ty,du),dot(ty,dv));
#endif
    q.axis=q.t;
    return q;
}
inline ProjectMesh shape(thread const SceneBuffers &b,ProjectHit h){return b.mesh[uint(b.places[h.instance_id].mesh)];}
inline float4 transparency(device const float4 *g,device const float4 *leaf,thread const float4 *values){
    float3 trans=0;
    for(uint j=0;j<uint(g[11].y);j++,leaf+=8){
        uint type=uint(leaf[0].x);
        float weight=values[uint(leaf[1].x)].x;
        if(type==6u)trans+=weight*max(values[uint(leaf[1].y)].xyz,0.f);
        else if(type==0u){
            float alpha=saturate(values[uint(leaf[2].w)].x);
            trans+=weight*(1.f-alpha);
        }
    }
    trans=max(trans,0.f);
    return float4(trans,avg3(trans));
}
// SHADOW_GRAPH
#if NB_QUERY && NB_DEFER && defined(NB_MASKED_LIGHT_PDF) && defined(NB_RAY_SHADOWS)
#define NB_PAIR_VISIBILITY 1
#else
#define NB_PAIR_VISIBILITY 0
#endif
inline float3 extinction(device const float4 *l,thread const float4 *reg){
    float density=max(0.f,reg[uint(l[1].w)].x);
    float3 color=max(0.f,reg[uint(l[1].y)].xyz);
    uint kind=uint(l[0].x);
    if(kind==11u)return max(0.f,1.f-color)*density;
    if(kind==12u)return color*density;
    float3 absorption=max(0.f,1.f-color)*(1.f-sqrt(saturate(reg[uint(l[2].y)].xyz)));
    return density*(color+absorption);
}
#if NB_SCATTERING || NB_MIXED_BOUNDARY
__attribute__((always_inline)) inline device const float4 *medium_eval(
        device const float4 *g,thread const NodePoint &q,thread float4 *r){
    // NB_MEDIUM_GRAPH
}
#endif
#if NB_SCATTERING
struct MediumSpan{
    float3 T,weight;
    float t,g;
};
// Integrate heterogeneous extinction on the same intervals used to sample
// a collision. The exponential target is in optical depth, not world units.
// Both incident and light paths evaluate Generated in local space.
// Keep the free-flight sample and its weight in the same inline path.
// With noinline, identical Junk Shop replays diverged inside the fog on M5 Max.
__attribute__((always_inline)) inline MediumSpan medium_span(thread const SceneBuffers &b,uint id,
       float3 origin,float3 dir,float dist,float target){
    MediumSpan result={};result.T=1;
    ProjectPlacement place=b.places[id];
    ProjectMesh shell=b.mesh[uint(place.mesh)];
    device const float4 *g=b.programs+((shell.flags&256u)?shell.rootOrVolume:shell.program);
    float3x3 inv=transpose(covectors(float3x3(float3(place.x),float3(place.y),float3(place.z))));
    float3 scale=abs((inv*dir)*g[4].xyz);
#if NB_HOMOGENEOUS_MEDIA
    // All domains already use the one-interval branch below. Expose
    // the trip count to Metal for both visibility and free flight.
    constexpr uint n=1u;
#else
    uint n=(shell.flags&512u)?1u:uint(clamp(ceil(maxc(scale)*dist*64.f),1.f,128.f));
#endif
    float step=dist/float(n);
    float4 regs[NB_PROJECT_REGS];
    float3 depth=0.f;
    float proposal=0.f;
    for(uint i=0;i<n;i++){
        NodePoint q={};
        q.p=origin+dir*((float(i)+.5f)*step);
        q.localPosition=inv*(q.p-float3(place.offset));
        auto leaf=medium_eval(g,q,regs);
        float3 loss=extinction(leaf,regs);
        float sigma=maxc(loss);
        if(target<proposal+sigma*step && target>=proposal && sigma>0.f){
            float local=(target-proposal)/sigma;
            result.t=float(i)*step+local;
            float3 color=max(0.f,regs[uint(leaf[1].y)].xyz);
            float3 scatter=uint(leaf[0].x)==11u?float3(0):color*max(0.f,regs[uint(leaf[1].w)].x);
            result.weight=scatter*exp(target-depth-loss*local)/sigma;
            result.g=clamp(regs[uint(leaf[2].x)].x,-.999f,.999f);
        }
        depth+=loss*step;
        proposal+=sigma*step;
    }
    result.T=exp(-depth);
    return result;
}
#endif
__attribute__((noinline)) float3 transmit_scene(SceneAS as,thread const SceneBuffers &b,ray r,float2 window,uint medium,
        uint transparent,float2 weights=float2(1.f,0.f)){
#ifdef NB_REPLAY
    if(b.variant==6u)return 1.f;
#endif
#if NB_QUERY
    // For a scene without absorbing/scattering media, transmission is a
    // product. Evaluate each candidate once, in traversal order. A path
    // crossing more boundaries than the transparent limit is fully blocked.
    intersection_query<triangle_data,instancing,curve_data> it;
    intersection_params ip;
    ip.force_opacity(forced_opacity::non_opaque);
    it.reset(r,as,16u,ip);
    float3 vis=1;
#if NB_PAIR_VISIBILITY
    float3 diffuse=1;
#endif
    // The shadow starts on the incoming path. Every previous transparent
    // bounce consumes one slot in the same project limit.
    uint crossed=transparent;
    for(uint candidates=0;it.next();++candidates){
        if(candidates==NB_QUERY_LIMIT){reject_walk(b,NB_BAD_QUERY);return 0.f;}
        ProjectHit h={};
        h.type=it.get_candidate_intersection_type();
        h.instance_id=it.get_candidate_instance_id();
        h.primitive_id=it.get_candidate_primitive_id();
        h=source_hit(b,h);
        ProjectMesh mesh=shape(b,h);
        if(h.type==intersection_type::curve){
            h.curve_parameter=it.get_candidate_curve_parameter();
            h.distance=it.get_candidate_curve_distance();
#if NB_ROUND
            if(!accept_ribbon(b,h.instance_id,h.primitive_id,h.curve_parameter,h.distance))continue;
#endif
        }else{
            h.triangle_barycentric_coord=it.get_candidate_triangle_barycentric_coord();
            h.distance=it.get_candidate_triangle_distance();
        }
        if((mesh.flags&4u)||++crossed>uint(b.cam[7].x))return 0.f;
        if(mesh.flags&8u)continue;
        NodeRay info={};info.flags=2u;info.transparent=transparent;
        auto q=project_point(b,h,r,info,window);
        device const float4 *g=b.programs+mesh.program;
        float3 tr=shadow_graph(g,q);
        vis*=tr;
#if NB_PAIR_VISIBILITY
        // Both products use the same intersections. Only evaluate a second
        // opacity when a live Light Path socket can distinguish the two rays.
        if(weights.y!=0.f && (NB_RAY_SHADOWS & (1u<<uint(g[7].w)))){
            q.ray.flags=36u;
            q.ray.depth.xy=uint2(1);
            tr=shadow_graph(g,q);
        }
        diffuse*=tr;
        if(max(maxc(vis),maxc(diffuse))<1.e-6f)return 0.f;
#else
        if(maxc(vis)<1.e-6f)return 0.f;
#endif
    }
#if NB_PAIR_VISIBILITY
    // The continuation already integrates (1-w)*D. To recover the non-tree
    // target r*S + (1-r)*D, add w*S + (r-w)*(S-D) on the light draw.
    // This leaves equal visibility unchanged, even with many transparent hits.
    return weights.x*vis + weights.y*(vis-diffuse);
#else
    return vis;
#endif
#else
    // A shadow spawned inside a scattering region must traverse the remaining
    // distance in that region even when its very first crossing is an exit.
    float3 vis=1;float at=0;
    uint stop=uint(b.cam[7].x);
    for(uint j=transparent;j<=stop;++j){
        if(j>=NB_SHADOW_LIMIT){reject_walk(b,NB_BAD_QUERY);return 0.f;}
#ifdef NB_REPLAY
        b.counts[0].y++;
#endif
        auto hit=intersect_scene(as,b,r,16u);
        // Resolve the interval before accumulating extinction or changing media.
        float next;
        if(hit.type!=intersection_type::none && !check_interval(as,b,NB_TRANSMIT,r,hit,next))return 0.f;
        // An opaque blocker makes the preceding medium integral irrelevant.
        if(hit.type!=intersection_type::none && (shape(b,hit).flags&4u))return 0.f;
#if NB_SCATTERING
        if(medium!=0xffffffffu){
            float distance=(hit.type==intersection_type::none?min(1.e4f,r.max_distance):hit.distance)-at;
            vis*=medium_span(b,medium,r.origin+r.direction*at,r.direction,max(0.f,distance),INFINITY).T;
        }
#endif
        if(hit.type==intersection_type::none)return vis;
        auto mesh=shape(b,hit);
        if(!mesh.flags||(mesh.flags&4u))return 0.f;
        if(!(mesh.flags&8u)){
        NodeRay info={};info.flags=2u;info.transparent=j;
#ifdef NB_REPLAY
        b.counts[0].z++;
#endif
        auto q=project_point(b,hit,r,info,window);
        device const float4 *g=b.programs+mesh.program;
        if(mesh.flags&256u)medium=q.back?0xffffffffu:hit.instance_id;
        if(mesh.flags&16u)vis*=shadow_graph(g,q);
#if NB_SHADOW_VM || NB_SCATTERING
        else{
            // Extinction is evaluated inside the segment. No surface
            // closure or additional noise evaluation at a volume boundary.
            if(mesh.flags&2u)medium=q.back?0xffffffffu:hit.instance_id;
#if NB_SHADOW_VM
            // Only an unspecialized transparent surface needs the full VM.
            else {
                float4 values[NB_PROJECT_REGS];
                auto leaf=node_eval(g,q,values);
                vis*=transparency(g,leaf,values).xyz;
            }
#endif
        }
#endif
        if(maxc(vis)<1.e-6f)return 0.f;
        }
        at=hit.distance;
        r.min_distance=next;
        if(r.min_distance>=r.max_distance)return vis;
    }
    return 0.f;
#endif
}
// Directional NEE. Quantize before selection and carry exactly the same
// proposal through the continuation. Zero selects the original isotropic
// proposal for media and fibers. Keep support on the back hemisphere.
inline uint encode_receiver(float3 n){
    uint3 a=uint3(round(clamp(n,-1.f,1.f)*127.f+128.f));
    return a.x|(a.y<<8)|(a.z<<16);
}
inline float3 receiver_dir(uint k){
    return (float3(uint3(k,k>>8,k>>16)&255u)-128.f)*(1.f/127.f);
}
#define NB_SURFACE_PROPOSAL (NB_DEFER || (NB_WAVE && !NB_SCATTERING))
inline uint lamp_kind(constant LampData &l){
#ifdef NB_FIXED_LAMP_KIND
    return NB_FIXED_LAMP_KIND;
#else
    return uint(l.center.w);
#endif
}
inline float light_importance(constant LampData &l,float3 p,uint receiver){
#if NB_SURFACE_PROPOSAL
    // The low 24 bits encode direction. Preserve the lobe restriction in
    // the high byte even when a hit crosses a continuation boundary.
    if((receiver>>24u)!=0u && (uint(l.power.w)&(receiver>>24u))==0u)return 0.f;
#endif
#if NB_WAVE && NB_SCATTERING
    // Broad sources in participating media: temper the near-field
    // estimate and use the norm of RGB power for both sides of MIS.
    float power=length(l.power.xyz);
    constexpr float radius=.5f;
    constexpr float floorWeight=.01f;
#else
    float power=maxc(l.power.xyz);
    constexpr float radius=.25f;
    constexpr float floorWeight=.045f;
#endif
    uint kind=lamp_kind(l);
    if(kind==2u)return power*(receiver?max(.08f,-dot(receiver_dir(receiver),l.z.xyz)):1.f);
    float3 d=l.center.xyz-p;
    float r2=dot(d,d);
    if((kind==0u||kind==4u)&&dot(d,l.z.xyz)>0.f)return 0.f;
    float area=kind==1u?l.x.w*l.x.w:l.x.w*l.y.w;
#if NB_LAMP_RANGE && defined(NB_CLAMP_LAMPS)
    // For a decreasing range profile, bound the radiance using the
    // closest point on the rectangle (also bounds an inscribed ellipse).
    // At the sampled point and the reciprocal hit, keep the exact profile.
    if((kind==0u || kind==4u) && l.range.y>0.f && l.range.z>l.range.w &&
       abs(dot(l.x.xyz,l.y.xyz))<1.e-5f){
        float3 closest=d-l.x.xyz*clamp(dot(d,l.x.xyz),-.5f*l.x.w,.5f*l.x.w)
                         -l.y.xyz*clamp(dot(d,l.y.xyz),-.5f*l.y.w,.5f*l.y.w);
        power*=lamp_range(l,length(closest));
    }
#endif
    float factor=kind==1u?.25f:max(.03f,dot(-d,l.z.xyz)*rsqrt(max(r2,1.e-12f)));
    if(receiver){
        float inv=rsqrt(max(1.e-10f,r2));
        float c=dot(receiver_dir(receiver),d)*inv;
        // Integrate a linear ramp across the apparent half-width.
        float span=min(1.f,.35f*sqrt(area)*inv);
        float t=max(0.f,c+span);
        float w=c>=span?c:t*t/max(1.e-7f,4.f*span);
        factor*=max(floorWeight,w);
    }
    return factor*power/max(1.e-10f,r2+radius*area);
}
// A ribbon can expose a reflection and a transmission lobe even on
// the same geometric side. Use the spatial proposal for ribbons and
// single-lobe camera lighting. Preserve the non-tree heuristic for
// mixed visibility classes and indirect (potentially clamped) light.
// In every case the actual draw probability remains in le.
inline bool restricted_lamp(uint mask){return (mask&14u)!=14u;}
inline float restricted_probability(uint count){
#ifdef NB_MASKED_LIGHT_PDF
    return NB_MASKED_LIGHT_PDF/float(count);
#else
    return 1.f/float(count);
#endif
}
// With shadows disabled, a lamp draw sees through blockers but a BSDF
// continuation still stops there. Use the same non-tree reference PDF
// on both sides. Keep the actual spatial sampling probability in le.
inline bool reference_lamp(bool shadow, bool spatial, uint mask){
#ifdef NB_MASKED_LIGHT_PDF
    if(!shadow)return true;
#endif
    return !spatial && restricted_lamp(mask);
}
#if NB_WORLD
// Rows run north to south. Alpha holds the probability of a tent in
// (longitude, colatitude) space. Interpolating all four channels together
// gives the marginal density even where up to four tent draws overlap.
inline float4 world_bilinear(thread const SceneBuffers &b,float2 uv,float sinTheta){
    float4 meta=b.cam[11];
    uint w=uint(meta.y),h=uint(meta.z);
    device const float *px=b.tables+uint(meta.x);
    float2 st=uv-.5f;
    int2 ij=int2(floor(st));
    // Both callers wrap longitude to [0, w). The half-texel shift can
    // only underflow by one texel. Avoid two integer divisions per lookup.
    uint x=ij.x<0?w-1u:uint(ij.x);
    uint x1=x+1u==w?0u:x+1u;
    uint y=uint(max(0,ij.y))*w,y1=uint(min(int(h)-1,ij.y+1))*w;
    float2 f=fract(st);
    device const packed_float4 *rgb=reinterpret_cast<device const packed_float4 *>(px);
    float4 a=mix(float4(rgb[y+x]),float4(rgb[y+x1]),f.x);
    float4 c=mix(float4(rgb[y1+x]),float4(rgb[y1+x1]),f.x);
    float4 sky=mix(a,c,f.y);
    sky.w/=max(sinTheta,1.e-12f);
    return sky;
}

inline float4 world_lookup(thread const SceneBuffers &b,float3 d){
    float4 meta=b.cam[11];
    float sine=length(d.xy);
    float u=fract(.5f-atan2(d.y,d.x)/TAU_F)*meta.y;
    float v=atan2(sine,d.z)*(meta.z/PI_F);
    return world_bilinear(b,float2(u,v),sine);
}

inline uint world_quantile(device const float *cdf,uint n,float u,thread float &f){
    u=min(u,0.99999994f);
    uint bin=min(uint(u*float(n)),n-1u);
    uint lo=uint(cdf[2u*bin+1u]);
    uint hi=bin+1u==n?n-1u:uint(cdf[2u*bin+3u]);
    if((n&(n-1u))!=0u){
        // Multiplication by n may round a draw into the adjacent bin.
        if(lo && cdf[2u*lo-2u]>u)lo=0;
        if(cdf[2u*hi]<=u)hi=n-1u;
    }
    // A u32 interval can be halved at most 32 times.
    for(uint bit=0;bit<32u && lo<hi;++bit){
        uint mid=lo+(hi-lo)/2u;
        if(cdf[2u*mid]<=u)lo=mid+1u;else hi=mid;
    }
    float a=lo?cdf[2u*lo-2u]:0.f;
    f=saturate((u-a)/(cdf[2u*lo]-a));
    return lo;
}

inline float world_tent(float u){
    float v=2.f*u-1.f;
    return copysign(1.f-sqrt(max(0.f,1.f-abs(v))),v);
}
inline float4 sample_world(thread const SceneBuffers &b,float2 u,thread float3 &direction){
    float4 meta=b.cam[11];
    uint w=uint(meta.y),h=uint(meta.z);
    device const float *rows=b.tables+uint(meta.x)+4u*w*h;
    float fy,fx;
    uint j=world_quantile(rows,h,u.x,fy);
    uint i=world_quantile(rows+2u*(h+j*w),w,u.y,fx);
    // Reuse the independent conditional residuals as tent quantiles.
    // Reflect only latitude at a pole to match clamped image rows.
    float2 uv=float2(i,j)+.5f+float2(world_tent(fx),world_tent(fy));
    uv.x=fract(uv.x/meta.y)*meta.y;
    uv.y=min(abs(uv.y),2.f*meta.z-uv.y);
    float phi=(.5f-uv.x/meta.y)*TAU_F;
    float theta=min(uv.y,meta.z-uv.y)*(PI_F/meta.z);
    float r=sin(theta),z=cos(theta);
    direction=float3(r*cos(phi),r*sin(phi),uv.y>.5f*meta.z?-z:z);
    return world_bilinear(b,uv,r);
}
#endif

struct SampledLamp{float3 dir,le;float dist,misPdf,total,referencePdf;uint mask;bool shadow;
#ifdef NB_CLAMP_LAMPS
    float clampWeight,mixedPdf;
#endif
};
#ifdef NB_CLAMP_LAMPS
#define NB_EMISSION_DRAW (NB_WAVE && !NB_SCATTERING && !NB_OPTICAL_TREE)
// Triangle selection is by transformed area in the non-tree distribution.
// Return the reference density in solid angle, even if the actual point
// proposal on this triangle uses uniform area instead.
inline float triangle_pdf(float density,float3 x,float3 y,float3 a,float n2,float cosine,float d2){
    float longest=max(dot(x,x),max(dot(y,y),dot(y-x,y-x)));
    if(longest*n2*n2>cosine*cosine){
        float3 e=safe_normalize(a+x),f=safe_normalize(a+y);
        a=safe_normalize(a);
        float omega=2.f*atan2(abs(dot(a,cross(e,f))),1.f+dot(a,e)+dot(e,f)+dot(f,a));
        if(omega>0.f)return density*.5f*sqrt(n2)/omega;
    }
    return density*d2*sqrt(d2*n2)/cosine;
}
#if NB_EMISSION_DRAW
// Each entry stores the placement, the local triangle and the upper
// bound of its interval on the 24-bit to_unit() probability grid.
inline device const float *emitter_cdf(thread const SceneBuffers &b){
    return b.tables+as_type<uint>(b.cam[13].w);
}
inline bool draw_emitter(thread const SceneBuffers &b,device const float *cdf,float3 p,float3 u,
                         float density,thread SampledLamp &v){
    uint lo=0u,hi=as_type<uint>(cdf[0]);
    float a=u.x;
    while(lo+1u<hi){
        uint mid=(lo+hi)/2u;
        if(a<cdf[1u+3u*mid])hi=mid;else lo=mid;
    }
    ProjectHit h={};
    h.instance_id=as_type<uint>(cdf[2u+3u*lo]);
    h.primitive_id=as_type<uint>(cdf[3u+3u*lo]);
    h.type=intersection_type::triangle;
    ProjectPlacement inst=b.places[h.instance_id];
    ProjectMesh mesh=b.mesh[uint(inst.mesh)];
    float3x3 model=float3x3(float3(inst.x),float3(inst.y),float3(inst.z));
    uint i=mesh.base+3u*h.primitive_id;
    float3 corner=b.corners[i].p;
    float3 x=model*(float3(b.corners[i+1].p)-corner);
    float3 y=model*(float3(b.corners[i+2].p)-corner);
    float3 origin=model*corner+(float3(inst.offset)-p);
    // Low-distortion, equal-area square-to-triangle map (Heitz).
    float2 uv=u.yz-.5f*min(u.y,u.z);
    float3 d=origin+uv.x*x+uv.y*y,n=cross(x,y);
    float n2=dot(n,n),d2=dot(d,d),cosine=abs(dot(n,d));
    if(!(n2>0.f && d2>0.f && cosine>0.f))return false;
    // Use the actual discrete mass for the estimator. The triangle's
    // area cancels against |n| in the area-to-solid-angle Jacobian.
    float mass=cdf[4u+3u*lo]-(lo?cdf[1u+3u*lo]:0.f);
    float pdf=2.f*mass*d2*sqrt(d2)/cosine;
    float ref=triangle_pdf(density,x,y,origin,n2,cosine,d2);
    if(!(pdf>0.f && ref>0.f && isfinite(pdf) && isfinite(ref)))return false;
    v.dist=sqrt(d2);v.dir=d/v.dist;
    h.distance=v.dist;h.triangle_barycentric_coord=uv;
    NodePoint q=project_point(b,h,ray(p,v.dir,0.f,INFINITY),NodeRay{},float2(0));
    if(!(mesh.flags&(q.back?2048u:1024u)))return false;
    float4 regs[NB_PROJECT_REGS];
    device const float4 *leaf=node_eval(b.programs+mesh.program,q,regs);
    // Host validation allows just one emission leaf, optionally gated by
    // a transparent leaf. node_eval has already evaluated both weights.
    if(leaf[0].x==6.f)leaf+=8;
    // Same weight, opacity, color and strength slots as node_surface.
    float weight=regs[uint(leaf[1].x)].x*saturate(regs[uint(leaf[2].w)].x);
    if(!(weight>0.f))return false;
    float strength=weight*regs[uint(leaf[7].x)].x;
    v.le=max(regs[uint(leaf[1].y)].xyz,0.f)*(strength/pdf);
    v.shadow=true;
    v.mask=14u;
    if(mesh.flags&1u)v.mixedPdf=density*d2*sqrt(d2*n2)/cosine;
    v.misPdf=ref;
    v.clampWeight=ref/pdf;
    return true;
}
#endif
#endif
inline float direct_limit(float limit, thread const SampledLamp &lamp){
#ifdef NB_CLAMP_LAMPS
    return limit*lamp.clampWeight;
#else
    return limit;
#endif
}
#ifdef NB_CLAMP_LAMPS
// Integrate z/r^3 over the rectangle. For a fixed x the marginal
// antiderivative is asin(h*b1)-asin(h*b0), h=x/hypot(x,z).
// Invert that difference, then the conditional CDF y/sqrt(x^2+y^2+z^2).
// A tiny or grazing rectangle uses the area proposal on both MIS paths.
inline float rectangle_solid_angle(constant LampData &l,float3 d,float2 xi,thread float3 &offset){
    float z=abs(dot(l.z.xyz,d)),zz=z*z;
    if(zz<1.e-14f || abs(dot(l.x.xyz,l.y.xyz))>1.e-4f)return 0.f;
    float2 x=dot(d,l.x.xyz)+float2(-.5f,.5f)*l.x.w;
    float2 y=dot(d,l.y.xyz)+float2(-.5f,.5f)*l.y.w;
    float2 a=x*rsqrt(x*x+zz),b=y*rsqrt(y*y+zz);
    if(max(max(abs(a.x),abs(a.y)),max(abs(b.x),abs(b.y)))>.99999f)return 0.f;
    float2 angles=asin(a*b.y)-asin(a*b.x);
    float omega=angles.y-angles.x;
    if(!(omega>1.e-4f))return 0.f;
    // The BSDF hit only queries the PDF. Its sentinel skips both inversions.
    if(xi.x>=0.f){
        float phi=angles.x+xi.x*omega;
        float s=sin(phi*.5f),c=cos(phi*.5f);
        float h=sin(phi)*rsqrt((b.y-b.x)*(b.y-b.x)*c*c+(b.y+b.x)*(b.y+b.x)*s*s);
        h=clamp(h,a.x,a.y);
        float u=clamp(z*h*rsqrt(1.f-h*h),x.x,x.y);
        float r2=u*u+zz;
        float2 t=y*rsqrt(y*y+r2);
        float v=mix(t.x,t.y,xi.y);
        v=clamp(v*sqrt(r2/(1.f-v*v)),y.x,y.y);
        offset=l.x.xyz*(u-dot(d,l.x.xyz))+l.y.xyz*(v-dot(d,l.y.xyz));
    }
    return omega;
}
#endif
inline float draw_importance(constant LampData &l,float3 p,uint receiver,bool temper){
    // A cosine-weighted power estimate can give a glint less than one
    // draw per pixel. Take its geometric mean with a uniform proposal on
    // the same support, before normalizing the distribution.
    float a=light_importance(l,p,receiver);
    return temper?sqrt(max(a,0.f)):a;
}
// Keep both terms of the weight sum. Reassociation would erase the
// rounding residual of FastTwoSum. Only these scalar helpers need it off.
inline float2 lamp_add(float2 s,float a){
#pragma clang fp reassociate(off) contract(off)
    float big=max(s.x,a),small=min(s.x,a);
    float hi=big+small;
    float lo=((big-hi)+small)+s.y;
    float rounded=hi+lo;
    return float2(rounded,(hi-rounded)+lo);
}
// Compare mass*x >= upper*budget before rounding away the low terms.
// The first pair of FMAs shares the same rounded product, so this also
// works when the non-mesh budget is not a power of two.
inline bool lamp_next(float2 mass,float x,float2 upper,float budget){
#pragma clang fp reassociate(off) contract(off)
    float edge=upper.x*budget;
    float high=fma(mass.x,x,-edge);
    float low=fma(-upper.x,budget,edge);
    return high>=fma(upper.y,budget,-fma(mass.y,x,low));
}
__attribute__((always_inline)) inline SampledLamp draw_lamp(thread const SceneBuffers &b,uint count,float3 p,float3 u,bool spatialMis=false,uint receiver=0u,bool surface=true,float skyColumn=-1.f,uint bounce=0u,bool temper=false){
    SampledLamp v={};
#ifdef NB_FIXED_LAMP_COUNT
    count=NB_FIXED_LAMP_COUNT;
#endif
    float2 mass=float2(0.f);
    uint last=count;
    for(uint i=0;i<count;i++){
        float a=draw_importance(b.lights[i],p,receiver,temper);
        if(a>0.f)last=i;
        mass=lamp_add(mass,a);
    }
#if NB_WORLD
    float world=surface?b.cam[11].w:0.f;
    mass=lamp_add(mass,world);
#endif
    float total=mass.x,budget=1.f;
#if NB_EMISSION_DRAW
    // One light draw per event. Only the area represented by the table
    // takes mass from the lamp proposal. Carry its full normalization even
    // when this particular draw is a mesh or misses the source.
    device const float *cdf=emitter_cdf(b);
    float prob=cdf[1];
    budget=1.f-prob;
    total/=budget;
    v.total=total;
    if(u.x<prob){
        draw_emitter(b,cdf,p,u,b.cam[13].z,v);
        return v;
    }
    u.x-=prob;
#else
    v.total=total;
#endif
    if(total<=0.f)return v;
    float2 upper=float2(0.f);
#if NB_WORLD
    float f=total*u.x;
    upper.x=world;
    if(world>0.f && (last==count || !lamp_next(mass,u.x,upper,budget))){
        float2 skyUV=float2(count?f/world:u.x,skyColumn>=0.f?skyColumn:u.y);
        float4 sky=sample_world(b,skyUV,v.dir);
        v.misPdf=sky.w*(world/total);
        v.le=sky.xyz/max(1.e-20f,v.misPdf);
        v.dist=INFINITY;v.shadow=true;v.mask=14u;
        return v;
    }
#endif
    for(uint i=0;i<count;i++){
        constant LampData &l=b.lights[i];
        float a=draw_importance(l,p,receiver,temper);
        if(a<=0.f)continue;
        // Half-open intervals: a draw exactly on the edge belongs to
        // the next lamp. Any residual rounding at the
        // end belongs to the last positive lamp, never a masked one.
        upper=lamp_add(upper,a);
        if(i!=last && lamp_next(mass,u.x,upper,budget))continue;
        uint kind=lamp_kind(l);
#ifdef NB_LAMP_POLICY
        // Cycles tests the bounce limit after the light draw. Rejecting
        // here leaves selection probabilities of all other lamps intact.
        uint flags=uint(l.power.w),limit=flags>>7u;
        if(limit!=0u && bounce>=limit)return v;
#endif
        v.mask=uint(l.power.w)&63u;v.shadow=l.z.w>0.f;
        v.le=l.power.xyz*(total/a);
#ifdef NB_CLAMP_LAMPS
        v.clampWeight=(b.cam[13].y/float(count))*(total/a);
#endif
        if(kind==2u){
            float2 xy=polar(u.yz)*tan(l.y.w*.5f);
            v.dir=normalize(-l.z.xyz+l.x.xyz*xy.x+l.y.xyz*xy.y);v.dist=INFINITY;
            float r=tan(l.y.w*.5f),c=max(0.f,dot(-v.dir,l.z.xyz));
            v.misPdf=r>0.f?a/(total*PI_F*r*r*c*c*c):INFINITY;
        }else{
            float3 delta=l.center.xyz-p;
            float3 x=l.x.xyz,y=l.y.xyz;
            if(kind==1u){
                make_frame(safe_normalize(delta),x,y);
                float2 xy=polar(u.yz)*l.x.w;
                float distance=length(delta);
                delta+=x*xy.x+y*xy.y;
                float jac=distance*powr(max(1.e-12f,dot(delta,delta)),-1.5f);
                v.le*=.25f*INV_PI_F*jac;
                v.misPdf=l.x.w>0.f?a/(total*PI_F*l.x.w*l.x.w*jac):INFINITY;
            }else{
                float2 xy=kind==4u?polar(u.yz)*.5f:u.yz-.5f;
                float3 offset=x*(xy.x*l.x.w)+y*(xy.y*l.y.w);
                float area=l.x.w*l.y.w*(kind==4u?.25f*PI_F:1.f);
#ifdef NB_CLAMP_LAMPS
                float omega=kind==0u?rectangle_solid_angle(l,delta,u.yz,offset):0.f;
                if(omega>0.f){
                    v.le*=INV_PI_F*(omega/area);
                    v.misPdf=a/(total*omega);
                }else
#endif
                {
                    float3 toLight=delta+offset;
                    float inv=rsqrt(max(1.e-10f,dot(toLight,toLight)));
                    float jac=max(0.f,dot(-toLight,l.z.xyz))*inv*inv*inv;
                    v.le*=INV_PI_F*jac;
                    v.misPdf=a/max(1.e-20f,total*jac*area);
                }
                delta+=offset;
            }
            v.dist=length(delta);v.dir=delta/max(1.e-9f,v.dist);
#if NB_LAMP_RANGE
            v.le*=lamp_range(l,v.dist);
#endif
        }
#ifdef NB_LAMP_POLICY
        // An emitter excluded from BSDF sampling has no competing PDF.
        if(flags&64u)v.misPdf=INFINITY;
#endif
#ifdef NB_CLAMP_LAMPS
        // On an unclamped direct path with reciprocal visibility, MIS
        // compares the actual draw PDF to the BSDF. For a clamped path
        // retain the non-tree weights used by both clipped estimators.
        if(b.cam[8].x>0.f || bounce!=0u || !v.shadow)v.misPdf*=v.clampWeight;
#else
        if(reference_lamp(v.shadow,spatialMis,v.mask))v.misPdf*=restricted_probability(count)*total/a;
#endif
#if NB_PAIR_VISIBILITY
        // A competing continuous diffuse draw can hit a finite softbox.
        // Keep the actual spatial selection probability in le and misPdf.
        if(v.shadow&&spatialMis&&receiver&&restricted_lamp(v.mask)&&(v.mask&2u)&&isfinite(v.misPdf))
            v.referencePdf=v.misPdf*restricted_probability(count)*total/a;
#endif
        break;
    }
    return v;
}

// Use the identical heuristic density and solid-angle measure for
// analytic lamp hits and light samples. A sum includes overlapping softboxes.
inline float pair_balance(float pdf,float other){
    float t=other/max(1.e-20f,pdf);
    return 1.f/(1.f+t*t);
}
#if NB_EMISSION_DRAW
// Only split the reference light term. Both directions use the same
// unquantized area heuristic for this split. The discrete draw mass
// affects the estimator and clamp conversion, never the reciprocal
// BSDF hit, which carries the rest in the reference measure.
inline float light_share(float areaPdf,float bsdfPdf,float referenceWeight){
    float balance=areaPdf/(areaPdf+bsdfPdf);
    return min(1.f,balance/max(1.e-20f,referenceWeight));
}
#endif
inline float direct_weight(thread SampledLamp &lamp,float bsdfPdf){
    float weight=pair_balance(lamp.misPdf,bsdfPdf);
#if NB_EMISSION_DRAW
    if(lamp.mixedPdf>0.f){
        float share=light_share(lamp.mixedPdf,bsdfPdf,weight);
        lamp.clampWeight*=share;
        weight*=share;
    }
#endif
    return weight;
}
// Zero signals a delta event. Straight, refracted and mirror rays have
// probability mass, never a finite solid-angle PDF competing with NEE.
inline float lamp_hit_pdf(uint label,float pdf){
    return label==L_STRAIGHT||label==L_REFRACT||label==L_MIRROR ? 0.f : pdf;
}
inline float3 clipped(float3 value,float threshold){
    float intensity=avg3(abs(value));
    return threshold>0.f && intensity>threshold?value*(threshold/intensity):value;
}
inline float3 lamp_hits(thread const SceneBuffers &b,uint count,float total,float3 p,float3 dir,
                         float start,float end,uint mask,float pdf,bool spatialMis,uint receiver,uint depth,
                         float3 throughput=float3(1.f),float limit=0.f){
    float3 radiance=0;
#ifdef NB_FIXED_LAMP_COUNT
    count=NB_FIXED_LAMP_COUNT;
#endif
#if defined(NB_FIXED_LAMP_KIND) && NB_FIXED_LAMP_KIND==2u
    // No directional emitter can precede a finite surface hit.
    if(isfinite(end))return radiance;
#endif
    if(total<=0.f)return radiance;
    for(uint i=0;i<count;i++){
        constant LampData &l=b.lights[i];
        if((uint(l.power.w)&mask)==0u)continue;
#ifdef NB_LAMP_POLICY
        // The previous vertex drew the same lamp at bounce depth - 1.
        // A first mirror hit (depth 1) is still direct illumination.
        uint flags=uint(l.power.w),stop=flags>>7u;
        if(mask!=1u && ((flags&64u)!=0u || (stop!=0u && depth>stop)))continue;
#endif
        uint kind=lamp_kind(l);
        float3 center=l.center.xyz-p;
        float area,jac,scale=1.f;
        if(kind==2u){
            float c=dot(-dir,l.z.xyz),radius=tan(l.y.w*.5f);
            if(isfinite(end)||c<=cos(.5f*l.y.w)||radius<=0.f)continue;
            area=PI_F*radius*radius;
            jac=c*c*c;
            scale=PI_F*jac;
        }else{
            float3 normal=kind==1u?-safe_normalize(center):l.z.xyz;
            float cosine=dot(normal,-dir);
            if(cosine<=0.f)continue;
            float t=dot(-center,normal)/cosine;
            if(t<=start||t>=end)continue;
            float3 pos=t*dir-center;
            if(kind==1u){
                if(dot(pos,pos)>l.x.w*l.x.w||l.x.w<=0.f)continue;
                area=PI_F*l.x.w*l.x.w;scale=.25f;
            }else{
                float2 xy=float2(dot(pos,l.x.xyz)/l.x.w,dot(pos,l.y.xyz)/l.y.w);
                if(kind==4u?dot(xy,xy)>.25f:any(abs(xy)>.5f))continue;
                area=l.x.w*l.y.w*(kind==4u?.25f*PI_F:1.f);
            }
            jac=cosine/(t*t);
#if NB_LAMP_RANGE
            scale*=lamp_range(l,t);
#endif
        }
#ifdef NB_CLAMP_LAMPS
        float3 unused=0;
        float omega=kind==0u?rectangle_solid_angle(l,center,float2(-1.f),unused):0.f;
        float other=b.cam[13].y/(float(count)*(omega>0.f?omega:area*jac));
#else
        float other=reference_lamp(l.z.w>0.f,spatialMis,uint(l.power.w))?restricted_probability(count)/(area*jac):
                    light_importance(l,p,receiver)/(total*area*jac);
#endif
#ifdef NB_CLAMP_LAMPS
        // One surface bounce separates this hit from the direct draw.
        // total includes all probability mass, including skipped lights.
        if(b.cam[8].x==0.f && depth==1u && l.z.w>0.f)
            other*=light_importance(l,p,receiver)*float(count)/(total*b.cam[13].y);
#endif
        float weight=pdf==0.f?1.f:pair_balance(pdf,other);
        // Each intersected lamp writes a separate film contribution.
        // A second emitter must not consume the first one's clamp budget.
        float3 le=l.power.xyz*(scale*INV_PI_F*weight/area);
        radiance+=clipped(throughput*le,limit);
    }
    return radiance;
}
inline float4 visible_bsdf(thread const Closure &cl,float3 wi,float3 wo,uint mask){
#ifdef NB_FULL_SURFACE_LIGHTS
    return eval_closure(cl,wi,wo);
#else
    if((mask&14u)==14u)return eval_closure(cl,wi,wo);
    bool trans=dot(cl.ng,wo)<0.f;
    float4 result=0;
    for(uint i=0;i<cl.n;i++){
        auto l=cl.lobes[i];
        // Legacy hair has distinct reflection and transmission closures.
        // A round curve's geometric normal points along the incoming ray.
        // It does not classify the lamp visibility of the selected closure.
        bool hair=l.kind==K_FIBER&&l.eta<=1.f;
        uint channel=hair?(l.eta<0.f?8u:4u):(trans?8u:(l.kind==K_DIFFUSE?2u:4u));
        float4 val=compensated_lobe(cl,l,wi,wo,trans);
        if(channel&mask)result.xyz+=val.xyz;
        result.w+=val.w*l.sw;
    }
    result.w/=cl.sw_sum;
    return result;
#endif
}

inline float diffusion_return(float3 tint){
    float3 a=saturate(tint);
    // Use a single hue-neutral return probability for projected diffusion.
    // Estimate the effective albedo on both legs, with reflected spectrum a
    // at entry and a*sqrt(a) after one pass. Convert the mean two-pass
    // albedo to a one-leg factor. Neutral tints reduce to substrate_return.
    float3 arriving=a*sqrt(a);
    float before=dot(a,a)/max(1.e-7f,a.x+a.y+a.z);
    float after=dot(arriving,a)/max(1.e-7f,arriving.x+arriving.y+arriving.z);
    return sqrt(.5f*(before+after));
}

// Christensen-Burley profile projected from the incoming point. Balance the
// three projection directions and reservoir-sample all exits on this instance.
inline float3 radial_response(float3 d,float r){
    float3 a=exp(-r/(3.f*d));return select(float3(0),a*(1.f+a*a)/d,r<16.f*d);
}
__attribute__((noinline)) bool scatter_disk(SceneAS as,thread const SceneBuffers &b,uint owner,
        thread float3 &p,thread float3 &ng,thread float3 &surface_n,bool back,
        thread float3 &tp,float3 radius,thread uint &seed,float3 proposal){
    // Project the disk in the geometric frame. The exit uses its own
    // interpolated smooth normal and the entry's front/back orientation.
    float3 n=ng;
    float3 d=max(radius*(.25f*INV_PI_F),1.e-7f);
    float3 x,y;make_frame(n,x,y);
    float3 dir=n,u=x,v=y;
    float axis=proposal.x;
    uint k=0;
    if(axis>=.75f){dir=y;v=n;k=2;}
    else if(axis>=.5f){dir=x;u=n;k=1;}
    float s=3.f*proposal.y,scale=d[min(2u,uint(s))],t=2.f*(1.f-fract(s)*.996379009f);
    float a=powr(t+sqrt(t*t+1.f),1.f/3.f);
    float r=-3.f*log(a-1.f/a)*scale,z=sqrt(max(0.f,256.f*scale*scale-r*r));
    float phi=TAU_F*proposal.z;
    ray test(p+dir*z+r*(u*cos(phi)+v*sin(phi)),-dir,0.f,2.f*z);
    float pdf=avg3(radial_response(d,r)),sum=0;
    if(pdf<=0.f)return false;
    ProjectHit selected={};
    float3 weight=0;
    for(uint step=0;step<48u&&test.min_distance<test.max_distance;step++){
        auto h=intersect_scene(as,b,test,63u);
        if(h.type==intersection_type::none)break;
        float next;
        if(!check_interval(as,b,NB_DISK,test,h,next))return false;
        if(h.type==intersection_type::none)break;
        test.min_distance=next;
        if(h.instance_id!=owner)continue;
        auto q=project_point(b,h,test,NodeRay{},float2(0));
        float3 jac=abs(float3(.5f*dot(n,q.ng),.25f*dot(x,q.ng),.25f*dot(y,q.ng)));
        float3 energy=radial_response(d,length(q.p-p))*(jac[k]/max(1.e-20f,dot(jac,jac)*pdf));
        float w=avg3(abs(energy));
        sum+=w;
        if(random_f(seed)*sum<w){
            weight=energy/w;
            selected=h;
        }
    }
    if(!(sum>0.f))return false;
    // Shade the selected exit once, after reservoir sampling. The bump
    // field is evaluated at the exit UV, never copied from the entry.
    auto exit=project_point(b,selected,test,NodeRay{},float2(0));
    float4 values[NB_PROJECT_REGS];
    device const float4 *g=b.programs+shape(b,selected).program;
    device const float4 *leaf=node_eval(g,exit,values);
    float3 normal=exit.n;
    for(uint j=0;j<uint(g[11].y);j++,leaf+=8){
        if(uint(leaf[0].x)!=0u||leaf[7].z==0.f)continue;
        float3 bump=values[uint(leaf[1].z)].xyz;
        if(!is_zero(bump))normal=safe_normalize(bump);
    }
    p=exit.p;
    surface_n=exit.back!=back?-normal:normal;
    ng=exit.back!=back?-exit.ng:exit.ng;
    tp*=weight*sum;
    return true;
}
#ifdef NB_CLAMP_LAMPS
// The hit carries any portion of the light term not sampled directly.
inline float3 mesh_hit(thread const SceneBuffers &b, ProjectHit h, ProjectMesh mesh,
                       float3 prior, float3 p, float3 value, float pdf, float limit, bool back){
    float density=b.cam[13].z;
    bool sampled=false;
#if NB_EMISSION_DRAW
    sampled=(mesh.flags&4096u) && (uint(b.places[h.instance_id].mask)&14u)==14u &&
            emitter_cdf(b)[1]>0.f;
#endif
    if(!(sampled || limit>0.f) || !(pdf>0.f && density>0.f) ||
       !(mesh.flags&(back?2048u:1024u)) || !(avg3(abs(value))>0.f))
        return clipped(value,limit);
    ProjectPlacement inst=b.places[h.instance_id];
    float3x3 model=float3x3(float3(inst.x),float3(inst.y),float3(inst.z));
    uint i=mesh.base+3u*h.primitive_id;
    float3 v=b.corners[i].p;
    float3 x=model*(float3(b.corners[i+1].p)-v);
    float3 y=model*(float3(b.corners[i+2].p)-v);
    float3 n=cross(x,y),d=p-prior;
    float n2=dot(n,n),d2=dot(d,d),cosine=abs(dot(n,d));
    if(!(n2>0.f && cosine>0.f && d2>0.f))return clipped(value,limit);
    float3 origin=model*v+(float3(inst.offset)-prior);
    float light=triangle_pdf(density,x,y,origin,n2,cosine,d2);
    if(!(light>0.f) || !isfinite(light))return clipped(value,limit);
    float w=pair_balance(pdf,light);
    float3 hit=clipped(value*w,limit);
    float remaining=1.f;
#if NB_EMISSION_DRAW
    if(sampled){
        if(!(mesh.flags&1u))return hit;
        float areaPdf=density*d2*sqrt(d2*n2)/cosine;
        remaining-=light_share(areaPdf,pdf,pair_balance(light,pdf));
    }
#endif
    return hit+remaining*clipped(value*(1.f-w),limit*(light/pdf));
}
#endif
// The per-project inverse CDF uses a normalized UI width of 1.5.
inline float filter_offset_1d(device const float *filter,float u){
    float x=u*1023.f;
    uint i=min(uint(x),1022u);
    return mix(filter[i],filter[i+1],x-float(i))*(1.f/1.5f);
}
inline float2 pupil(float2 u,float4 controls){
    float blades=controls.y;
    if(blades<3.f)return polar(u);
    float t=u.x*blades,angle=TAU_F/blades;
    float a=floor(t)*angle+controls.w;
    float2 start=float2(cos(a),sin(a)),stop=float2(cos(a+angle),sin(a+angle));
    return mix(start,stop,fract(t))*sqrt(u.y);
}
inline float3 visibility(SceneAS as,thread const SceneBuffers &b,float3 p,float3 n,SampledLamp light,
        float2 film,uint medium,uint transparent){
    if(!light.shadow)return float3(1);
    ray shadow(surface_offset(p,n,light.dir),light.dir,0.f,light.dist*.99995f);
    return transmit_scene(as,b,shadow,film,medium,transparent);
}
#if NB_CAMERA_GUIDES
struct CameraFeatures { packed_float3 albedo, normal; };
// Wavefront media have no deferred shadow tickets. During reconstruction,
// path.ao.w is private scratch, not a public AO channel or filter weight.
// Only those paths need to identify coherent first-surface illumination.
#define NB_TRACK_PRIMARY (NB_CAMERA_GUIDES && NB_FOOTPRINT && NB_WAVE && NB_SCATTERING)
// Non-extended adaptive films can reuse emit.w for the guide coverage
// of each ray. Reconstruction restores the public weight to batch.spp.
#define NB_GUIDE_COVERAGE (NB_TRACK_PRIMARY && NB_ADAPTIVE && !NB_CAMERA_PASSES)
static_assert(sizeof(CameraFeatures)==24,"camera guide stride");
#endif
#if NB_FOOTPRINT
// Inverse CDF and relative left/right filter weights at this camera sample.
// Keep centre and border domains separate. These are path samples, not
// filtered pixel values. Each source ray is traced and tested exactly once.
inline float4 camera_cell(device const float4 *table, float u, uint cell, uint width){
    bool mirror=cell+1u==width;
    float q=clamp(u*2048.f-.5f,0.f,2047.f);
    uint i=min(uint(q),2046u);
#if NB_FILTER_GAUSS
    uint base=min(2u,min(cell,width-1u-cell))*2048u;
    mirror=cell>=width-2u;
#else
    uint base=(cell==0u||mirror)?2048u:0u;
#endif
    float4 a=mix(table[base+i],table[base+i+1u],q-float(i));
#if NB_FILTER_GAUSS
    if(mirror)a.x=-a.x;
    return a;
#else
    return mirror?float4(-a.x,a.wzy):a;
#endif
}
// NB_ADAPTIVE_LIBRARY
kernel void reconstruct_instanced(constant Batch &batch [[buffer(1)]],
    constant float4 *cam [[buffer(2)]],
    device const Frame *paths [[buffer(13)]],device const half4 *weights [[buffer(15)]],
#if NB_CAMERA_GUIDES
    device const CameraFeatures *samples [[buffer(17)]],device CameraFeatures *camera [[buffer(18)]],
    device float4 *statistics [[buffer(19)]],
#endif
#if NB_ADAPTIVE
    device uint *budgets [[buffer(25)]],
    device float4 *classA [[buffer(14)]],
    constant float2 &config [[buffer(3)]],
#endif
    device Frame *accum [[buffer(16)]],uint2 xy [[thread_position_in_grid]]){
    bool finalGroup = batch.sample + NB_GROUP == batch.spp;
    uint i=xy.y*batch.w+xy.x;
#if NB_ADAPTIVE
    bool active = needs_camera(xy,batch,budgets);
    // Finalize inactive and active pixels together. Earlier normalization
    // would corrupt the sum if a neighbour later reactivated this pixel.
    if(!active && !finalGroup) {
        if(config.x > 0.f) classA[i].w = 0.f;
        return;
    }
    float3 halfSum = batch.sample ? classA[i].xyz : float3(0.f);
    uint prefix = batch.sample ? (budgets[i] & ~cameraPaused) : 0u;
#endif
#if NB_CAMERA_GUIDES
    // The beauty film is untouched. Track the peak, weighted second
    // moment and squared weight of every contributing camera path.
    float4 stats=batch.sample?statistics[i]:float4(0.f);
#endif
    Frame sum={};
    if(batch.sample)sum=accum[i];
#if NB_CAMERA_GUIDES
    float3 albedo=0.f,normal=0.f;
    if(batch.sample){
        CameraFeatures prior=camera[i];
        albedo=float3(prior.albedo);
        normal=float3(prior.normal);
    }
#endif
    // With independent inverse-CDF draws the camera filter is already
    // in the sampling density. All AOVs and guides use the same prefix.
#if NB_ADAPTIVE
    constexpr int extent=0;
#elif NB_FILTER_GAUSS
    constexpr int extent=2;
    float width=cam[7].w;
    float k=-8.f/(width*width);
#else
    constexpr int extent=1;
#endif
    for(int y=-extent;y<=extent;y++){
        uint sy=xy.y+uint(y);
        if(sy>=batch.h)continue;
        for(int x=-extent;x<=extent;x++){
            uint sx=xy.x+uint(x);
            if(sx>=batch.w)continue;
            uint samples_here=NB_GROUP;
#if NB_ADAPTIVE
            if(!active)samples_here=0;
#endif
            for(uint lane=0;lane<samples_here;lane++){
                uint a=(lane*batch.h+sy)*batch.w+sx;
#if NB_ADAPTIVE
                if(camera_class_a(prefix + lane)) halfSum += paths[a].rgb.xyz;
                constexpr float weight=1.f;
#else
                float4 w=float4(weights[a]);
#if NB_FILTER_GAUSS
                float2 offset=float2(x,y)+w.xy;
                if(any(abs(offset)>1.5f*width))continue;
                float weight=exp(k*dot(offset,offset))*w.z*w.w;
#else
                float wx=x<0?w.y:(x>0?w.x:1.f-w.x-w.y);
                float wy=y<0?w.w:(y>0?w.z:1.f-w.z-w.w);
                float weight=wx*wy;
#endif
#endif
                sum.ao.w+=weight;
                Frame path=paths[a];
                sum.rgb+=weight*path.rgb;
#if NB_CAMERA_GUIDES
                float value=avg3(path.rgb.xyz);
                stats.x=max(stats.x,weight*value);
                stats.y+=weight*value*value;
                stats.z+=weight*weight;
#if NB_TRACK_PRIMARY
                stats.w+=weight*path.ao.w;
#endif
                // Guide edges must follow the same camera footprints as color.
                CameraFeatures aux=samples[a];
                albedo+=weight*float3(aux.albedo);
                normal+=weight*float3(aux.normal);
#endif
#if NB_CAMERA_PASSES
                sum.skyMist+=weight*path.skyMist;
                sum.emit.xyz+=weight*path.emit.xyz;
                if(!batch.sample && !lane && !x && !y)sum.emit.w=path.emit.w;
#else
                sum.emit+=weight*path.emit;
#endif
                sum.ao.xyz+=weight*path.ao.xyz;
            }
        }
    }
#if NB_ADAPTIVE
    budgets[i] = uint(sum.ao.w);
    bool more = config.x > 0.f && camera_unconverged(sum.rgb.xyz,halfSum,sum.ao.w,config);
    classA[i] = float4(halfSum,float(more));
#endif
#if NB_CAMERA_GUIDES
    // Statistics and film own the same per-pixel sample prefix. This can
    // end before the last group of the frame.
    if(finalGroup){
        // Divide the population variance by effective sample count minus
        // one to estimate variance of the mean for unequal filter weights.
        float total=max(sum.ao.w,1.e-20f);
        float energy=avg3(sum.rgb.xyz);
        float mean=energy/total;
        float dof=total*total/max(stats.z,1.e-20f)-1.f;
        float variance=max(0.f,stats.y/total-mean*mean);
        stats.x/=max(1.e-20f,energy);
        stats.y=dof>1.e-5f?variance/dof:0.f;
        stats.w=saturate(stats.w/max(1.e-20f,energy));
    }
    statistics[i]=stats;
#endif
    // Filter all signals with the same realized normalization. In
    // particular a constant transparent plate must have constant alpha.
    if(finalGroup){
        float factor=float(batch.spp)/max(sum.ao.w,1.e-20f);
        sum.rgb*=factor;
#if NB_CAMERA_GUIDES
#if NB_GUIDE_COVERAGE
        // A null crossing contributes the front opacity, then surviving
        // camera paths contribute the layers behind it. Their realized
        // weight need not equal the number of paths. Keep misses in the
        // denominator so silhouettes retain fractional coverage.
        float guide_factor=sum.emit.w>0.f?float(batch.spp)/sum.emit.w:factor;
#else
        float guide_factor=factor;
#endif
        albedo*=guide_factor;
        normal*=guide_factor;
#endif
        sum.emit.xyz*=factor;
        sum.ao.xyz*=factor;
        sum.ao.w=float(batch.spp);
#if NB_CAMERA_PASSES
        sum.skyMist*=factor;
#else
        sum.emit.w=float(batch.spp);
#endif
    }
    accum[i]=sum;
#if NB_CAMERA_GUIDES
    camera[i]=CameraFeatures{packed_float3(albedo),packed_float3(normal)};
#endif
}
#endif
#if NB_DEFER
// One ticket per non-null surface bounce at most. Resolve in the same
// pixel and bounce order without atomics. Alpha and AO stay independent.
struct PendingLight {
    packed_float3 origin;
    float distance;
    packed_float3 direction;
    float limit;
    packed_float3 power;
    uint transparent;
    float2 window;
    float2 weights;
};
kernel void resolve_instanced(SceneAS as [[buffer(0)]],constant Batch &batch [[buffer(1)]],
        constant float4 *cam [[buffer(2)]],constant LampData *lamps [[buffer(3)]],
        device const ProjectMesh *geo [[buffer(4)]],device const ProjectPlacement *instances [[buffer(5)]],
        device const Corner *corners [[buffer(6)]],device const float4 *points [[buffer(7)]],
        device const float4 *roots [[buffer(8)]],device const float *arcs [[buffer(9)]],
        device const float4 *channels [[buffer(10)]],device const float4 *programs [[buffer(11)]],
        device const float *tables [[buffer(12)]],device atomic_uint *fault [[buffer(28)]],
        device Frame *film [[buffer(13)]],
#if NB_ADAPTIVE
        device const uint *budgets [[buffer(25)]],
#endif
        device const PendingLight *pending [[buffer(17)]],uint2 xy [[thread_position_in_grid]]){
    SceneBuffers b={cam,lamps,geo,instances,corners,points,roots,arcs,channels,programs,tables,fault};
#if NB_FOOTPRINT
    xy.y+=batch.firstRow*NB_GROUP;
    uint lane=xy.y%NB_GROUP;
    xy.y/=NB_GROUP;
#if NB_ADAPTIVE
    if(!needs_camera(xy,batch,budgets))return;
#endif
    uint index=xy.y*batch.w+xy.x;
    uint pixels=batch.w*batch.h;
    uint slot=index+lane*pixels;
    Frame sum=film[slot];
#ifdef NB_DEBUG_INTERVAL
    b.pixel=xy+uint2(cam[10].xy);
#endif
    for(uint j=0;j<uint(sum.ao.w);j++){
        PendingLight ticket=pending[slot+j*NB_GROUP*pixels];
        ray r(float3(ticket.origin),float3(ticket.direction),0.f,ticket.distance);
        float3 vis=transmit_scene(as,b,r,ticket.window,0xffffffffu,ticket.transparent,ticket.weights);
        sum.rgb.xyz+=clipped(float3(ticket.power)*vis,ticket.limit);
    }
    film[slot]=sum;
#else
    xy.y+=batch.firstRow;
    uint index=xy.y*batch.w+xy.x;
    uint pixels=batch.w*batch.h;
    Frame sum=film[index];
#ifdef NB_DEBUG_INTERVAL
    b.pixel=xy+uint2(cam[10].xy);
#endif
    for(uint lane=0;lane<NB_GROUP;++lane){
        Frame extra=film[index+lane*pixels];
        if(lane!=0u){
            sum.rgb+=extra.rgb;
            sum.emit+=extra.emit;
            sum.ao.xyz+=extra.ao.xyz;
#if NB_CAMERA_PASSES
            sum.skyMist+=extra.skyMist;
#endif
        }
        for(uint j=0;j<uint(extra.ao.w);j++){
            PendingLight ticket=pending[index+(j*NB_GROUP+lane)*pixels];
            ray r(float3(ticket.origin),float3(ticket.direction),0.f,ticket.distance);
            float3 vis=transmit_scene(as,b,r,ticket.window,0xffffffffu,ticket.transparent,ticket.weights);
            sum.rgb.xyz+=clipped(float3(ticket.power)*vis,ticket.limit);
        }
    }
    sum.ao.w=float(batch.sample+NB_GROUP);
    film[index]=sum;
#endif
}
#endif
#if NB_WAVE
// Gather one batch in increasing sample order, including the accumulated
// earlier batches in lane zero. No readback or unordered floating-point adds.
kernel void fold_samples(device Frame *film [[buffer(0)]], constant uint &pixels [[buffer(1)]],
                        uint index [[thread_position_in_grid]]){
    Frame sum=film[index];
    for(uint lane=1;lane<NB_GROUP;lane++){
        Frame extra=film[index+lane*pixels];
        sum.rgb+=extra.rgb;
        sum.emit+=extra.emit;
        sum.ao+=extra.ao;
#if NB_CAMERA_PASSES
        sum.skyMist+=extra.skyMist;
#endif
    }
    film[index]=sum;
}
// Each surviving path has at most one continuation. Keep the pixel sampler
// attached to it. Neither queue order nor dispatch size affects its sequence.
struct Continuation {
    packed_float3 origin; uint index;
    packed_float3 direction; uint seed;
    packed_float3 weight; float minpdf;
    packed_float3 radiance; float alpha;
    packed_float3 previous; float pdf;
    packed_float3 glow; float total;
    packed_float3 emission; uint group;
    packed_float3 ao;
    // Keep the inverse continuation probability available across
    // volume and surface events. The two bounded counters share a word.
    float rouletteScale;
    // Visibility is six bits. Carry the previous proposal in bit six
    // across regrouping. The high byte carries the receiver lobe class.
    float2 window; uint mask,step;
    uint flags; ushort transparent,scatters; uint medium,instance;
    uint4 depth;
    // Save the closest hit instead of re-intersecting the incoming ray.
    // A resumed surface only needs the incoming origin and direction.
    uint primitive; float distance; float2 uv;
};
static_assert(sizeof(Continuation)==192,"continuation stride");
// The queue shrinks after each bounce. One SIMD group turns 64 bin counts
// into offsets and emits the dispatch size for both following kernels.
enum : uint { NB_BIN_PREFIX = 1024u - 64u };
static_assert(NB_QUEUE_DEPTH+1u<16u && 16u+(NB_QUEUE_DEPTH+1u)*64u<=NB_BIN_PREFIX,"prefix overlaps deep path counts");
kernel void dispatch_paths(constant Batch &batch [[buffer(1)]],device uint *active [[buffer(19)]],
        device uint *groups [[buffer(24)]],uint lane [[thread_index_in_threadgroup]],
        uint width [[threads_per_simdgroup]]){
    // 16 path counts and 13 x 64 bins. Only the final 64 words of the
    // 4 KiB counter buffer are scratch, including at depths 11 and 12.
    uint base=16u+batch.pad1*64u;
    if(width==32u){
        uint lo=active[base+lane],hi=active[base+32u+lane];
        active[NB_BIN_PREFIX+lane]=simd_prefix_exclusive_sum(lo);
        active[NB_BIN_PREFIX+32u+lane]=simd_sum(lo)+simd_prefix_exclusive_sum(hi);
    }else if(lane==0){
        uint sum=0;
        for(uint i=0;i<64u;++i){
            active[NB_BIN_PREFIX+i]=sum;
            sum+=active[base+i];
        }
    }
    if(lane==0){
        groups[0]=max(1u,(active[batch.pad1]+31u)/32u);
        groups[1]=1u;
        groups[2]=1u;
    }
}
// Bin by shader before resuming paths. The rank within a bin is unique.
kernel void order_paths(constant Batch &batch [[buffer(1)]],device const uint *active [[buffer(19)]],
        device const uint *rank_and_bin [[buffer(22)]],device uint *order [[buffer(23)]],uint tid [[thread_position_in_grid]]){
    if(tid>=active[batch.pad1])return;
    uint word=rank_and_bin[tid],slot=word>>6u;
    slot+=active[NB_BIN_PREFIX+(word&63u)];
    order[slot]=tid;
}
#endif
#if NB_NODE_QUERIES || defined(NB_LEGACY_WALK)
// Partitions from the same evaluated placement have different BLAS ids.
// Preserve that identity across material boundaries and reject sibling copies.
inline bool same_placement(thread const SceneBuffers &b,uint id,uint candidate){
    float key=b.places[id].objectID;
    return candidate==id || (key!=0.f && key==b.places[candidate].objectID);
}
#endif
#ifdef NB_LEGACY_WALK
// Wrenninge et al., legacy zero-anisotropy fit as in base.metal.
// Sample free flights from all three channels. A hit contributes escape
// mass, a volume event contributes scattering density instead.
__attribute__((noinline)) bool walk_legacy(SceneAS as,thread const SceneBuffers &b,ProjectHit source,
        thread float3 &p,thread float3 &ng,thread float3 &normal,thread float3 &tp,
        float3 wi,float rough,float ior,float3 tint,float3 radius,float3 u,thread uint &seed){
    float3 x,y;make_frame(normal,x,y);
    float3 eye=to_local(wi,x,y,normal);
    if(!(eye.z>0.f))return false;
    float3 h=to_world(sample_vndf(eye,ggx_alpha(rough*rough),u.x,u.y),x,y,normal);
    float3 dir=refract(-wi,h,1.f/clamp(ior,1.01f,3.8f));
    if(dot(dir,ng)>=0.f)return false;
    float3 color=saturate(tint);
    float3 alpha=clamp(mix(1.8260524f*pow(atan(5.112468f*color),float3(1.096861f)),
                            .4963102f*pow(atan(4.235009f*color),float3(2.40603f)),
                            sqrt(sqrt(color))),0.f,.999999f);
    // The entry's closure weight includes color already.
    float3 weight=min(1.f,alpha/.2f)/max(color,1.e-10f);
    alpha=max(.2f,alpha);
    float3 extinction=(4.f*PI_F)/radius;
    // Half the steps use a Dwivedi direction and conditional distance.
    // Evaluate the joint mixture even if we drew the isotropic component.
    float a=maxc(alpha);
    float L=max(1.00001f,rsqrt(1.f-pow(a,2.44294f-.0215813f*a+.578637f/a)));
    float logRatio=log((L+1.f)/(L-1.f));
    float3 origin=p;
    for(uint step=0;step<256u;++step){
        bool guide=false;
        float stretch=1.f,relative=1.f;
        if(step){
            guide=random_f(seed)<.5f;
            float q=random_f(seed),phi=TAU_F*random_f(seed);
            float z=guide?clamp(L-(L+1.f)*exp(-q*logRatio),-1.f,1.f):2.f*q-1.f;
            float ring=sqrt(max(0.f,1.f-z*z));
            make_frame(ng,x,y);
            dir=to_world(float3(ring*cos(phi),ring*sin(phi),z),x,y,ng);
            stretch=1.f-z/L;
            relative=2.f/((L-z)*logRatio);
        }
        float3 mixture=abs(tp*weight)*alpha;
        float total=mixture.x+mixture.y+mixture.z;
        if(!(total>0.f))return false;
        mixture/=total;
        float c=step?random_f(seed):u.z;
        float rate=c<mixture.x?extinction.x:c<mixture.x+mixture.y?extinction.y:extinction.z;
        float flight=-log(1.f-random_f(seed))/(rate*(guide?stretch:1.f));
        ray segment(origin,dir,0.f,flight);
        intersection_params params;
        params.force_opacity(forced_opacity::non_opaque);
        intersection_query<triangle_data,instancing,curve_data> query;
        query.reset(segment,as,63u,params);
        while(query.next()){
            if(query.get_candidate_intersection_type()!=intersection_type::triangle)continue;
            uint2 key=source_ids(b,query.get_candidate_instance_id(),query.get_candidate_primitive_id());
            if(!same_placement(b,source.instance_id,key.x))continue;
            if(!step && key.x==source.instance_id && key.y==source.primitive_id)continue;
            query.commit_triangle_intersection();
        }
        bool exit=query.get_committed_intersection_type()==intersection_type::triangle;
        float t=exit?query.get_committed_distance():flight;
        float3 tr=exp(-t*extinction);
        if(!exit)tr*=extinction;
        float pdf=dot(mixture,tr);
        if(step){
            float3 guided=exp((-t*stretch)*extinction);
            if(!exit)guided*=stretch*extinction;
            pdf=.5f*(pdf+relative*dot(mixture,guided));
        }
        if(!(pdf>0.f))return false;
        weight*=tr/pdf;
        if(exit){
            ProjectHit hit={};
            hit.type=intersection_type::triangle;
            uint2 key=source_ids(b,query.get_committed_instance_id(),query.get_committed_primitive_id());
            hit.instance_id=key.x;
            hit.primitive_id=key.y;
            hit.triangle_barycentric_coord=query.get_committed_triangle_barycentric_coord();
            // Approach from the outside, including when evaluating a bump map.
            hit.distance=t;
            ray outgoing(origin+(2.f*t)*dir,-dir,0.f,2.f*t);
            NodePoint point=project_point(b,hit,outgoing,NodeRay{},float2(0));
            p=point.p;ng=point.ng;normal=point.n;
#if NB_BUMP_FOOTPRINT
            device const float4 *program=b.programs+shape(b,hit).program;
            float4 regs[NB_PROJECT_REGS];
            device const float4 *leaf=node_eval(program,point,regs);
            for(uint j=0;j<uint(program[11].y);++j,leaf+=8){
                if(uint(leaf[0].x)!=0u || leaf[7].z==0.f)continue;
                float3 bump=regs[uint(leaf[1].z)].xyz;
                if(!is_zero(bump))normal=safe_normalize(bump);
            }
#endif
            tp*=weight;
            return true;
        }
        origin+=dir*t;
        weight*=alpha;
        if(maxc(abs(weight))<1.e-6f)return false;
    }
    return false;
}
#endif
#if NB_NODE_QUERIES
inline float3 instance_bevel(SceneAS as,thread const SceneBuffers &b,ProjectHit h,
        thread const NodePoint &q,float3 normal,float radius,uint samples,Sampler probe,constant uint *net){
    float3 basis=(q.ng.x==q.ng.y && q.ng.x==q.ng.z)?float3(-1,1,1):float3(1);
    float3 t=node_unit(cross(basis,q.ng)),v=cross(q.ng,t);
    float3 sum=0.f;
    probe.pixel_seed=hash_combine(probe.pixel_seed,0x4245564cu);
    uint group=probe.group,first=probe.sample_index*samples;
    for(uint j=0;j<samples;j++){
        probe.group=group;
        probe.sample_index=first+j;
        float2 u=next4(probe,net).xy;
        // Three disk projections with probabilities 1/2, 1/4 and 1/4.
        float3 axis=q.ng,x=t,y=v;
        float phase=2.f*u.x;
        if(u.x>=.5f){
            bool side=u.x<.75f;
            axis=side?t:v;x=side?q.ng:t;y=side?v:q.ng;
            phase=fract(4.f*u.x);
        }
        float lo=0.f,hi=1.f;
        for(uint k=0;k<12u;k++){
            float r=.5f*(lo+hi);
            if(r*r*(10.f+r*(-20.f+r*(15.f-4.f*r)))<u.y)lo=r;else hi=r;
        }
        float r=.5f*(lo+hi),extent=radius*sqrt(max(0.f,1.f-r*r));
        float3 origin=q.p+axis*extent+radius*r*(x*cos(TAU_F*phase)+y*sin(TAU_F*phase));
        ray segment(origin,-axis,0.f,2.f*extent);
        intersection_params ip;
        ip.force_opacity(forced_opacity::non_opaque);
        intersection_query<triangle_data,instancing,curve_data> it;
        it.reset(segment,as,63u,ip);
        for(uint candidates=0;it.next();++candidates){
            if(candidates==NB_QUERY_LIMIT){reject_walk(b,NB_BAD_QUERY);return normal;}
            if(it.get_candidate_intersection_type()!=intersection_type::triangle)continue;
            uint2 key=source_ids(b,it.get_candidate_instance_id(),it.get_candidate_primitive_id());
            if(!same_placement(b,h.instance_id,key.x))continue;
            ProjectHit face={};
            face.instance_id=key.x;face.type=intersection_type::triangle;
            face.primitive_id=key.y;
            face.distance=it.get_candidate_triangle_distance();
            face.triangle_barycentric_coord=it.get_candidate_triangle_barycentric_coord();
            NodePoint s=project_point(b,face,segment,NodeRay{},float2(0));
            float3 pdf=abs(float3(.5f*dot(s.ng,q.ng),.25f*dot(s.ng,t),.25f*dot(s.ng,v)));
            float projected=u.x<.5f?pdf.x:(u.x<.75f?pdf.y:pdf.z);
            float falloff=saturate(1.f-length(s.p-q.p)/radius)/(1.f-r);
            float weight=falloff*falloff*falloff*projected/max(1.e-8f,dot(pdf,pdf));
            sum+=weight*(s.back?-s.n:s.n);
        }
    }
    if(is_zero(sum))return normal;
    return node_unit(normal+node_unit(q.back?-sum:sum)-q.n);
}

inline float2 instance_ao(SceneAS as,thread const SceneBuffers &b,ProjectHit h,
        thread const NodePoint &q,float3 n,float2 radius,uint mode,Sampler probe,constant uint *net){
    if(mode&4u)n=-n;
    float3 x,y;make_frame(n,x,y);
    uint samples=(mode>>4u)+1u;
    uint group=probe.group,first=probe.sample_index*samples;
    probe.pixel_seed=hash_combine(probe.pixel_seed,0x414f5241u);
    float2 visible=0.f;
    bool paired=radius.y>0.f;
    float farthest=max(radius.x,radius.y);
    for(uint j=0;j<samples;j++){
        probe.group=group;probe.sample_index=first+j;
        float2 u=next4(probe,net).xy;
        float3 d=to_world(sample_cos_hemisphere(u.x,u.y),x,y,n);
        ray segment(surface_offset(q.p,q.ng,d),d,0.f,farthest);
#if !NB_ROUND
        // Global AO needs only a blocker. For paired distances the nearest
        // blocker answers both queries. Re-query self hits with filtering.
        if(!(mode&8u)){
            intersector<triangle_data,instancing,curve_data> tr;
            tr.force_opacity(forced_opacity::opaque);
            tr.accept_any_intersection(!paired);
            auto hit=source_hit(b,tr.intersect(segment,as,16u));
            if(hit.type==intersection_type::none){visible+=1.f;continue;}
            if(hit.instance_id!=h.instance_id || hit.primitive_id!=h.primitive_id){
                visible+=select(float2(0),float2(1),radius<hit.distance);
                continue;
            }
        }
#endif
        // A rejected self or non-local hit may hide a valid occluder.
        intersection_params ip;
        ip.force_opacity(forced_opacity::non_opaque);
        intersection_query<triangle_data,instancing,curve_data> it;
        it.reset(segment,as,(mode&8u)?63u:16u,ip);
        float nearest=INFINITY;
        for(uint candidates=0;it.next();++candidates){
            if(candidates==NB_QUERY_LIMIT){reject_walk(b,NB_BAD_QUERY);return float2(0);}
            uint2 key=source_ids(b,it.get_candidate_instance_id(),it.get_candidate_primitive_id());
            if(key.x==h.instance_id && key.y==h.primitive_id)continue;
            if((mode&8u) && !same_placement(b,h.instance_id,key.x))continue;
            if(!paired){nearest=0.f;break;}
            float t=it.get_candidate_intersection_type()==intersection_type::curve?
                it.get_candidate_curve_distance():it.get_candidate_triangle_distance();
            nearest=min(nearest,t);
            if(nearest<=min(radius.x,radius.y))break;
        }
        visible+=select(float2(0),float2(1),radius<nearest);
    }
    return visible/float(samples);
}

// Resolve each query as its instruction executes. Reading compacted
// registers at the end of the graph would use overwritten inputs.
__attribute__((noinline)) device const float4 *eval_queries(SceneAS as,thread const SceneBuffers &b,ProjectHit h,
        thread const NodePoint &q,device const float4 *g,thread float4 *regs,
        Sampler stream,constant uint *net,float min_pdf){
    device const float4 *op=g+12;
    float pairedAO=1.f;
    for(uint i=0;i<uint(g[11].x);i++){
        uint code=uint(op->x),mode=uint(op->y),len=uint(op->z),slot=uint(op->w);
        uint4 ids=uint4(op[1]);
        if(code==37u){
            float radius=regs[ids.x].x;
            float3 normal=node_unit(regs[ids.y].xyz);
            if(is_zero(normal))normal=q.n;
            float3 value;
            if(mode&2u){
                uint count=uint(clamp(regs[ids.z].x,1.f,128.f));
                value=radius>0.f && min_pdf>=8.f?instance_bevel(as,b,h,q,normal,radius,count,stream,net):normal;
            }else{
                float second=op[3].w;
                float ao=second<0.f?pairedAO:1.f;
                if(second>=0.f && radius>0.f){
                    float2 result=instance_ao(as,b,h,q,normal,float2(radius,second),mode,stream,net);
                    ao=result.x;
                    pairedAO=result.y;
                }
                value=((mode&1u)?float3(1):regs[ids.z].xyz)*ao;
            }
            regs[slot]=float4(value,1);
        }else node_op(g,q,regs,slot,code,mode,len,ids,uint4(op[2]),uint2(op[3].xy),op+4);
        op+=4+len;
    }
    return op;
}
#endif

#if NB_DEFER
// Dense lane-local checkpoints for divergent camera walks. A finished
// lane writes zero and commits its film value just once. The shadow
// queue, guide buffers and film itself retain their absolute addresses.
struct WalkState {
    float4 origin, direction;
    float3 weight, radiance, emission, ao, glow, previous;
    float2 window;
    float alpha, minPdf, scale, total, pdf;
    uint mask, receiver, medium, scatters, queued, seed, step;
    uint layered, spatial;
    Sampler stream;
    NodeRay info;
    Frame sum;
};
static_assert(sizeof(WalkState)<=384, "walk buffer stride");
#endif

// NB_OPTICAL_LIBRARY
kernel void trace_instanced(SceneAS as [[buffer(0)]],constant Batch &batch [[buffer(1)]],
        constant float4 *cam [[buffer(2)]],constant LampData *lamps [[buffer(3)]],
        device const ProjectMesh *geo [[buffer(4)]],device const ProjectPlacement *instances [[buffer(5)]],
        device const Corner *corners [[buffer(6)]],device const float4 *points [[buffer(7)]],
        device const float4 *roots [[buffer(8)]],device const float *arcs [[buffer(9)]],
        device const float4 *channels [[buffer(10)]],device const float4 *programs [[buffer(11)]],
        device const float *tables [[buffer(12)]],device atomic_uint *fault [[buffer(28)]],
        device Frame *film [[buffer(13)]],
#if NB_CAMERA_GUIDES
        device CameraFeatures *features [[buffer(24)]],
#endif
#if NB_ADAPTIVE
        device const uint *budgets [[buffer(25)]],
#endif
        constant uint *net [[buffer(14)]],device const float *filter [[buffer(18)]],
#if NB_DEFER
        device PendingLight *pending [[buffer(17)]],
        device WalkState *walk [[buffer(26)]],device atomic_uint *more [[buffer(27)]],
#endif
#if NB_WAVE && !NB_OPTICAL_TREE
        device atomic_uint *active [[buffer(19)]],device const Continuation *prev [[buffer(20)]],device Continuation *next [[buffer(21)]],
        device uint *rank_and_bin [[buffer(22)]],device const uint *order [[buffer(23)]],
#endif
#if NB_FOOTPRINT
        device half4 *weights [[buffer(15)]],
#endif
#ifdef NB_REPLAY
        device RayRecord *records [[buffer(15)]],device uint4 *counts [[buffer(16)]],
#endif
        uint2 xy [[thread_position_in_grid]]){
    SceneBuffers b={cam,lamps,geo,instances,corners,points,roots,arcs,channels,programs,tables,fault};
    // Only camera launches are local. Continuations recover absolute IDs.
#if NB_DEFER
    uint localPath=xy.y*batch.w+xy.x;
    if(batch.pad1 && !walk[localPath].step)return;
#endif
#if NB_OPTICAL_TREE
    xy.y+=batch.firstRow; // each stack lane is independently scheduled
#else
    if(NB_DEFER || !batch.pad1)xy.y+=batch.firstRow*NB_GROUP;
#endif
    uint work_id=xy.y*batch.w+xy.x;
#if NB_OPTICAL_TREE
    // Adjacent SIMD lanes handle the same hit neighborhood even on a
    // partial row. No queue or lane permutation changes a sample address.
    uint lane=work_id%NB_GROUP;
    xy=uint2((work_id/NB_GROUP)%batch.w,work_id/(NB_GROUP*batch.w));
#else
    uint lane=xy.y%NB_GROUP;
    xy.y/=NB_GROUP;
#endif
    uint index=xy.y*batch.w+xy.x;
    uint sid=batch.sample+lane;
#if NB_ADAPTIVE
    if((!batch.pad1 || NB_DEFER) && !needs_camera(xy,batch,budgets))return;
#endif
#ifdef NB_REPLAY
    b.variant=batch.pad0;
    b.counts=counts+index;
    b.counts[0]=0u;
#endif
    uint first=0;
#if NB_WAVE && !NB_OPTICAL_TREE
    uint stage=batch.pad1,tid=work_id;
    if(stage){
        if(tid>=atomic_load_explicit(active+stage,memory_order_relaxed))return;
        tid=order[tid];
        uint address=prev[tid].index;
        lane=address/(batch.w*batch.h);
        sid=batch.sample+lane;
        index=address-lane*(batch.w*batch.h);
        xy=uint2(index%batch.w,index/batch.w);
    }
#endif
#if NB_ADAPTIVE
    // Cycles indexes the sequence by the number of draws for this pixel.
    if(batch.sample) sid=(budgets[index] & ~cameraPaused)+lane;
#endif
    Frame sum={};
#if !NB_FOOTPRINT
    if(lane==0u && batch.sample>0u)sum=film[index];
#else
    uint2 cell=xy;
#endif
#if NB_DEFER
    uint queued=0;
#endif
    uint2 film_size=uint2(batch.w,batch.h);
#if NB_BORDER
    // Shift only the camera and sampler coordinates. Keep the local film
    // and wavefront buffers packed, including across continuation stages.
    xy+=uint2(cam[10].xy);
    film_size=uint2(cam[10].zw);
#endif
#ifdef NB_DEBUG_INTERVAL
    b.pixel=xy;
#endif
    uint pixel=hash_u32((xy.y*film_size.x+xy.x)^hash_u32(batch.seed));
    uint seed;
    float2 window;
    ray r(float3(0.f),float3(0.f,0.f,1.f),0.f,INFINITY);
    Sampler stream=sampler_new(xy.x,xy.y,batch.seed,sid);
    float3 tp=1,L=0,emission=0,ao=0;
    float alpha=1.f,min_pdf=1.e12f;
    float rouletteScale=1.f;
    bool layered=false;
    NodeRay info={};info.flags=1u;
    uint mask=1u;
    bool previousSpatialMis=false;
    uint receiver=0u;
    Ctx ctx;ctx.tab=tables;
    float3 glow=0,previousP=0;
    float previousTotal=0,previousPdf=0;
    uint medium=0xffffffffu,scatters=0u;
#if NB_WAVE && !NB_OPTICAL_TREE
    if(stage){
        Continuation task=prev[tid];
        r=ray(float3(task.origin),float3(task.direction),0.f,INFINITY);
        seed=task.seed;tp=task.weight;min_pdf=task.minpdf;
        L=task.radiance;alpha=task.alpha;previousP=task.previous;previousPdf=task.pdf;
        glow=task.glow;previousTotal=task.total;emission=task.emission;stream.group=task.group;
        ao=task.ao;window=task.window;mask=task.mask&63u;first=task.step;
        previousSpatialMis=(task.mask&64u)!=0u;
        info.flags=task.flags&255u;receiver=(task.flags>>8u)|(task.mask&0xff000000u);info.transparent=task.transparent;medium=task.medium;info.depth=task.depth;
        scatters=task.scatters;
        rouletteScale=task.rouletteScale;
    }else
#endif
    {
        // A continuation already owns a ray, a window and the next Sobol
        // group. Only the initial camera stage draws a filter/lens sample.
        seed=hash_u32(pixel^hash_u32(sid+1u));
        float4 cameraSample=next4(stream,net);
        float2 jitter=cameraSample.xy;
#if NB_ADAPTIVE
        // Cycles integrate_camera_sample centres the first filter draw even
        // without a Z pass. Keep the lens sample and the rest of the stream.
        if(!sid)jitter=float2(.5f);
#endif
#if NB_FOOTPRINT && !NB_ADAPTIVE
        device const float4 *cdf=reinterpret_cast<device const float4 *>(filter);
        float4 fx=camera_cell(cdf,jitter.x,cell.x,batch.w);
        float4 fy=camera_cell(cdf,jitter.y,cell.y,batch.h);
#if NB_FILTER_GAUSS
        weights[index+lane*batch.w*batch.h]=half4(float4(fx.x,fy.x,fx.y,fy.y));
#else
        weights[index+lane*batch.w*batch.h]=half4(float4(fx.yw,fy.yw));
#endif
        window=(float2(xy)+.5f+float2(fx.x,fy.x))/float2(film_size);
#else
        window=(float2(xy)+.5f+cam[7].w*float2(filter_offset_1d(filter,jitter.x),filter_offset_1d(filter,jitter.y)))/float2(film_size);
#endif
        window.y=1.f-window.y;
        float2 plane=mix(cam[4].xy,cam[4].zw,window);
        float2 lens=pupil(cameraSample.zw,cam[9])*cam[2].w;
        lens.x*=cam[9].z;
        float3 delta=cam[2].xyz*lens.x+cam[3].xyz*lens.y;
        float3 d=normalize(cam[1].xyz+plane.x*cam[2].xyz+plane.y*cam[3].xyz-delta/max(.0001f,cam[1].w));
        float z=max(1.e-6f,dot(d,cam[1].xyz));
        r=ray(cam[0].xyz+delta,d,cam[0].w/z,cam[3].w/z);
    }
#if NB_CAMERA_PASSES
    uint filmSlot=index+lane*batch.w*batch.h;
#if NB_WAVE && !NB_OPTICAL_TREE
    if(stage){
        sum.skyMist=film[filmSlot].skyMist;
        sum.emit.w=film[filmSlot].emit.w;
    }else
#endif
    {
        sum.skyMist.w+=1.f;
        if(!sid)sum.emit.w=1.e10f;
    }
#endif
#if NB_CAMERA_GUIDES
    uint guideIndex=index+lane*batch.w*batch.h;
    // Camera rays and their continuations own disjoint cells.
    // The reconstruction pass consumes each batch before the lanes are reused.
    if(first==0u && !batch.pad1 && (NB_FOOTPRINT || batch.sample==0u))features[guideIndex]=CameraFeatures{};
#if NB_PATH_FEATURES
    float3 featureTp=stage?film[guideIndex].emit.xyz:float3(1.f);
    bool wantGuides=any(featureTp!=0.f);
#else
    bool wantGuides=true;
#endif
#else
    bool wantGuides=false;
#endif
#if NB_TRACK_PRIMARY
    float primary=stage?film[guideIndex].ao.w:0.f;
#if NB_GUIDE_COVERAGE
    float coverage=stage?film[guideIndex].emit.w:0.f;
#endif
#endif
#if NB_DEFER
    if(batch.pad1){
        WalkState state=walk[localPath];
        r=ray(state.origin.xyz,state.direction.xyz,state.origin.w,state.direction.w);
        tp=state.weight;L=state.radiance;emission=state.emission;ao=state.ao;
        glow=state.glow;previousP=state.previous;window=state.window;
        alpha=state.alpha;min_pdf=state.minPdf;rouletteScale=state.scale;
        previousTotal=state.total;previousPdf=state.pdf;mask=state.mask;
        receiver=state.receiver;medium=state.medium;scatters=state.scatters;
        queued=state.queued;seed=state.seed;first=state.step;layered=bool(state.layered);
        previousSpatialMis=bool(state.spatial);stream=state.stream;info=state.info;sum=state.sum;
    }
    walk[localPath].step=0u;
#endif
    float4 regs[NB_PROJECT_REGS];
#if NB_OPTICAL_TREE
    OpticalTree tree;tree.count=tree.spawned=0u;
    for(;;){
#endif
    // A zero-length boundary can leave both the ray and its mask
    // unchanged. Allow one retry, then report failure instead of
    // silently returning a biased pixel or waiting for a device reset.
    ray prior=r;
    uint priorMask=mask,stalled=0;
    uint step=first;
    for(;step<NB_WALK_LIMIT;++step){
        if(!all(isfinite(r.origin)) || !all(isfinite(r.direction)) ||
           !any(r.direction!=0.f) || !(r.min_distance>=0.f && r.max_distance>=r.min_distance)){
            reject_walk(b,NB_BAD_RAY);return;
        }
        bool same=step!=first && mask==priorMask && all(prior.origin==r.origin) &&
            all(prior.direction==r.direction) && prior.min_distance==r.min_distance &&
            prior.max_distance==r.max_distance;
        stalled=same?stalled+1u:0u;
        if(stalled>=2u){reject_walk(b,NB_BAD_RAY);return;}
        // Validate the third ray before yielding. Otherwise resetting
        // the retry counter on resume would miss every deferred stall.
#if NB_DEFER
        if(step==first+2u){
            walk[localPath]=WalkState{float4(r.origin,r.min_distance),float4(r.direction,r.max_distance),
                tp,L,emission,ao,glow,previousP,window,alpha,min_pdf,rouletteScale,previousTotal,previousPdf,
                mask,receiver,medium,scatters,queued,seed,step,uint(layered),uint(previousSpatialMis),stream,info,sum};
            atomic_store_explicit(more,1u,memory_order_relaxed);
            return;
        }
#endif
        prior=r;priorMask=mask;
        // The BSDF direction at the last vertex is still a direct-light
        // sample. It can reach a lamp, environment or emissive surface, but
        // must never spawn a new scattering event beyond the bounce budget.
        bool terminal=info.depth.x>uint(cam[6].x)||any(info.depth.yzw>uint3(cam[6].yzw))||
                      (info.transparent>0u&&info.transparent>=uint(cam[7].x));
        bool camera=mask==1u;
        // A hit after a BSDF draw belongs to the previous lighting event.
        // The first such hit is still direct light. A newly sampled lamp at
        // this vertex instead uses the current bounce, including in queues.
        float limit=NB_UNCLAMPED?0.f:rouletteScale*(info.depth.x?cam[8].y:cam[8].x);
        float hitLimit=NB_UNCLAMPED?0.f:rouletteScale*(info.depth.x>1u?cam[8].y:cam[8].x);
        ProjectHit h={};
#if NB_WAVE && !NB_OPTICAL_TREE
        if(stage && step==first){
            h.instance_id=prev[tid].instance;
            h.primitive_id=prev[tid].primitive;
            h.distance=prev[tid].distance;
            bool strand=shape(b,h).stride!=0u;
            h.type=strand?intersection_type::curve:intersection_type::triangle;
            if(strand)h.curve_parameter=prev[tid].uv.x;
            else h.triangle_barycentric_coord=prev[tid].uv;
        }else
#endif
        h=intersect_scene(as,b,r,mask);
        // Straight camera continuations restart at a displaced origin.
        // Keep the original far plane through null surfaces and volume
        // boundaries, without changing the traversal interval or clipping
        // reflected, refracted or shadow rays.
        if(camera && step!=0u && h.type!=intersection_type::none &&
           dot((r.origin-cam[0].xyz)+h.distance*r.direction,cam[1].xyz)>cam[3].w)
            h.type=intersection_type::none;
#ifdef NB_REPLAY
        b.counts[0].x++;
        if(h.type==intersection_type::curve)b.counts[0].w++;
        if(!batch.pad0&&step<NB_REPLAY){
            records[index+batch.w*batch.h*step]=RayRecord{float4(r.origin,r.min_distance),
                float4(r.direction,r.max_distance),mask,h.type==intersection_type::none?0xffffffffu:uint(instances[h.instance_id].mesh),
                uint(h.type==intersection_type::curve),info.flags};
        }
#endif
#if NB_WAVE && !NB_OPTICAL_TREE
        // Shade coherent camera hits immediately. Regroup indirect paths.
        if(!terminal && stage<NB_QUEUE_DEPTH && stage+1u==info.depth.x && h.type!=intersection_type::none && !(shape(b,h).flags&34u)){
#if NB_SCATTERING
        // Group identical instruction sequences even across placements
        // with distinct constants, textures and buffer offsets. Each
        // continuation still evaluates its own program and hit.
        uint bin=uint(programs[shape(b,h).program+8].w)&63u;
#else
        uint bin=hash_u32(shape(b,h).program)&63u;
#endif
        uint lanes=simd_sum(1u),offset=simd_prefix_exclusive_sum(1u);
        uint dest=0;
        if(simd_is_first())dest=atomic_fetch_add_explicit(active+stage+1,lanes,memory_order_relaxed);
        dest=simd_broadcast_first(dest)+offset;
#if NB_TRACK_PRIMARY
        // Write once before the first queue hop. Later stages recover
        // this lane by absolute address, independently of queue order.
        if(!stage)film[guideIndex].ao.w=primary;
#if NB_GUIDE_COVERAGE
        if(!stage)film[guideIndex].emit.w=coverage;
#endif
#endif
#if NB_PATH_FEATURES
        // Radiance and camera emission travel in the continuation itself.
        // Until resolve, its film lane can store the feature throughput.
        // Preserve .w (coverage or depth).
        film[guideIndex].emit.xyz=featureTp;
#endif
        next[dest]=Continuation{packed_float3(r.origin),index+lane*(batch.w*batch.h),packed_float3(r.direction),seed,
            packed_float3(tp),min_pdf,packed_float3(L),alpha,packed_float3(previousP),previousPdf,
            packed_float3(glow),previousTotal,packed_float3(emission),stream.group,packed_float3(ao),
            rouletteScale,
            window,mask|(uint(previousSpatialMis)<<6u)|(receiver&0xff000000u),step,info.flags|(receiver<<8u),ushort(info.transparent),ushort(scatters),medium,h.instance_id,info.depth,h.primitive_id,h.distance,h.type==intersection_type::curve?float2(h.curve_parameter,0):h.triangle_barycentric_coord};
        uint rank=atomic_fetch_add_explicit(active+16u+(stage+1u)*64u+bin,1u,memory_order_relaxed);
        rank_and_bin[dest]=(rank<<6u)|bin;
#if NB_CAMERA_PASSES
        if(!stage){
            film[filmSlot].skyMist=sum.skyMist;
            film[filmSlot].emit.w=sum.emit.w;
        }
#endif
        return;
        }
#endif
        if(!camera&&previousTotal>0.f){
            float offset=max(0.f,dot(r.origin-previousP,r.direction));
            float end=h.type==intersection_type::none?INFINITY:offset+h.distance;
            L+=lamp_hits(b,batch.lights,previousTotal,previousP,r.direction,offset,end,mask,
                         previousPdf,previousSpatialMis,receiver,info.depth.x,tp,hitLimit);
        }
        if(h.type==intersection_type::none){
#if NB_WORLD
            float4 sky=world_lookup(b,r.direction);
            float mis=previousTotal>0.f && previousPdf>0.f?
                pair_balance(previousPdf,sky.w*cam[11].w/previousTotal):1.f;
            float3 background=tp*sky.xyz*mis;
#else
            float3 background=tp*cam[5].xyz;
#endif
#if NB_CAMERA_PASSES
            if(camera)sum.skyMist.xyz+=background;
#elif NB_GUIDE_COVERAGE
            if(camera)coverage+=saturate(avg3(tp));
#endif
#if NB_PATH_FEATURES
            if(wantGuides){
                CameraFeatures current=features[guideIndex];
                current.albedo=packed_float3(float3(current.albedo)+featureTp*clipped(background,hitLimit));
                features[guideIndex]=current;
            }
#endif
            if(cam[5].w>0.f&&camera)alpha=1.f-avg3(tp);
            else L+=clipped(background,hitLimit);
            break;
        }
        auto mesh=shape(b,h);
#ifdef NB_REPLAY
        if(batch.pad0==7u&&info.depth.x>=1u)break;
        if(batch.pad0==8u&&h.type==intersection_type::curve)break;
        if(batch.pad0==9u&&mesh.stride==0u&&uint(programs[mesh.program+11].x)>90u)break;
#endif
        if(any(glow!=0.f))L+=clipped(tp*glow*h.distance,hitLimit);
        // The material can still transmit, bound a volume or emit.
        if(terminal && !(mesh.flags & (1u|2u|64u)))break;
        auto q=project_point(b,h,r,info,window);
        q.allowCaustics=mask==2u?cam[8].zw:float2(1);
#if NB_SCATTERING
        if(medium!=0xffffffffu){
            // As for surfaces, the limit counts indirect bounces. The last
            // allowed segment can still receive directly sampled lighting.
            uint volume_limit=uint(cam[7].y);
            float target=!terminal&&scatters<=volume_limit?-log(max(1.e-8f,1.f-random_f(seed))):INFINITY;
            auto span=medium_span(b,medium,r.origin,r.direction,h.distance,target);
            if(maxc(span.weight)>0.f){
                float3 p=r.origin+span.t*r.direction;
                SampledLamp lamp=draw_lamp(b,batch.lights,p,next4(stream,net).xyz,false,0u,false,-1.f,info.depth.x);
                if((lamp.mask&32u)&&maxc(lamp.le)>0.f){
                    float g=span.g;
                    float den=max(1.e-7f,1.f+g*g-2.f*g*dot(r.direction,lamp.dir));
                    float phase=.25f*INV_PI_F*(1.f-g*g)/(den*sqrt(den));
                    ray shadow(p,lamp.dir,0.f,lamp.dist*.99995f);
                    float3 vis=lamp.shadow?transmit_scene(as,b,shadow,window,medium,info.transparent):float3(1);
                    L+=clipped(tp*span.weight*lamp.le*vis*phase,direct_limit(limit,lamp));
                }
                // The sampled collision also receives indirect illumination.
                // Choose one continuation without dropping the uncollided beam.
                // The direct estimate above covers analytic lamps entirely.
                float w=avg3(span.weight);
                float prob=scatters<volume_limit?clamp(w/(w+avg3(span.T)),.05f,.95f):0.f;
                if(prob>0.f && random_f(seed)<prob){
                    // HG is both phase and sampling PDF. Only the branch
                    // probability remains in the continuation throughput.
                    float2 u=next4(stream,net).xy;
                    float pdf;
                    float3 wo=sample_hg(r.direction,span.g,u.x,u.y,pdf);
                    tp*=span.weight/prob;
                    previousTotal=0.f;previousPdf=0.f;
                    ++info.depth.x;
                    info.flags=128u; // Is Volume Scatter Ray
                    mask=32u;        // visible_volume_scatter
                    ++scatters;
                    r=ray(p,wo,0.f,INFINITY);
                    continue;
                }
                tp/=1.f-prob;
            }
            tp*=span.T;
        }
#endif
        device const float4 *g=programs+mesh.program;
        device const float4 *leaf;
#if NB_NODE_QUERIES
        if(mesh.flags&128u)leaf=eval_queries(as,b,h,q,g,regs,stream,net,min_pdf);
        else
#endif
            leaf=node_eval(g,q,regs);
        if(mesh.flags&2u){
            float3 add=regs[uint(leaf[6].w)].xyz*regs[uint(leaf[7].x)].x;
            glow=max(0.f,glow+(q.back?-add:add));
            // A varying medium may have zero density exactly at the boundary.
            // Only a proven null domain can be skipped until the next surface.
            if(!(mesh.flags&8u)){
                medium=q.back?0xffffffffu:h.instance_id;
            }
            r=ray(surface_offset(q.p,q.ng,r.direction),r.direction,0.f,INFINITY);
            continue;
        }
        float3 p=q.p,ng=q.ng,n=q.n;
        // Reflecting leaves the current medium unchanged. Crossing updates
        // the volume on the same intersection, independent of ray offsets.
        uint across=medium;
        float3 acrossGlow=glow;
#if NB_MIXED_BOUNDARY
        if(mesh.flags&256u){
            across=q.back?0xffffffffu:h.instance_id;
            float4 interior[NB_PROJECT_REGS];
            device const float4 *inner=medium_eval(programs+mesh.rootOrVolume,q,interior);
            float3 add=interior[uint(inner[6].w)].xyz*interior[uint(inner[7].x)].x;
            acrossGlow=max(0.f,glow+(q.back?-add:add));
        }
#endif
        float4 tr=0.f;
        if(mesh.flags&1u)tr=transparency(g,leaf,regs);
#ifdef NB_CAMERA_DEPTH
        // As in film_write_data_passes(), a surface writes its depth first.
        // Below the cutoff this write is provisional. Only an actual camera
        // continuation can replace it. Never reopen an earlier opaque hit.
        bool provisionalDepth=camera && !sid && sum.emit.w==1.e10f &&
            avg3(saturate(1.f-tr.xyz))<cam[13].x;
#endif
#if NB_CAMERA_PASSES
        if(camera){
            // Mist depends on distance, whereas perspective Z is the
            // projection on the camera axis. Evaluate surface coverage
            // before roulette so transparent layers contribute exactly once.
            float3 delta=p-cam[0].xyz;
            float mist=saturate((length(delta)-cam[12].x)*cam[12].y);
            mist=cam[12].z==2.f?mist*mist:cam[12].z==.5f?sqrt(mist):mist;
            sum.skyMist.w-=avg3(tp*saturate(1.f-tr.xyz))*(1.f-mist);
            if(!sid && sum.emit.w==1.e10f)sum.emit.w=dot(delta,cam[1].xyz);
        }
#endif
        float3 wi=q.wi,base=0,profile=0;
        float rough=0,ior=1;
        uint scatter_lobe=MAX_LOBES;
        Aov guides={};float4 scatter=0;
        float blur=!NB_REF&&cam[7].z>0.f?.5f*sqrt(max(0.f,1.f-min_pdf/cam[7].z)):0.f;
        uint caustics=uint(q.allowCaustics.x>0.f)|(uint(q.allowCaustics.y>0.f)<<1u);
        Closure cl=node_surface(caustics,ctx,q,g,leaf,regs,wi,blur,wantGuides && (camera || NB_PATH_FEATURES),scatter_lobe,guides,base,rough,ior,n,scatter,profile,info);
#if NB_PATH_FEATURES
        // Only replace first-hit guides on paths that defer some feature
        // weight. Keep collecting until the deferred albedo vanishes.
        bool firstGuide=false;
        if(wantGuides){
            float f;
            float3 deferred=deferred_albedo(guides,tr.xyz,f);
            bool follow=any(deferred!=0.f);
            firstGuide=camera && !follow && info.transparent==0u;
            if(!firstGuide){
                float opaqueWeight=guides.sum_w+avg3(tr.xyz);
                float3 nsum=opaqueWeight>0.f?guides.normal*(f*avg3(featureTp)/opaqueWeight):float3(0);
                float3 local=float3(dot(nsum,cam[2].xyz),dot(nsum,cam[3].xyz),dot(nsum,cam[1].xyz));
                CameraFeatures current=features[guideIndex];
                float3 alb=f*guides.diffuse+clipped(tp*cl.emission,hitLimit);
                current.albedo=packed_float3(float3(current.albedo)+featureTp*alb);
                current.normal=packed_float3(float3(current.normal)+local);
                features[guideIndex]=current;
            }
            featureTp*=deferred;
            wantGuides=any(featureTp!=0.f);
        }
#endif
        if(camera){
            emission+=tp*cl.emission;
            float3 opacity=saturate(1.f-tr.xyz);
#if NB_CAMERA_GUIDES
#if NB_PATH_FEATURES
            if(firstGuide)
#endif
            {
                float3 alb=guides.diff_alb+guides.spec_alb;
                float3 normal=first_guide_normal(guides);
                // Denoising Normal uses camera forward as +Z in Cycles, independent of detail recovery.
                float3 local=float3(dot(normal,cam[2].xyz),dot(normal,cam[3].xyz),dot(normal,cam[1].xyz));
                CameraFeatures current=features[guideIndex];
                current.albedo=packed_float3(float3(current.albedo)+saturate(tp*alb));
                current.normal=packed_float3(float3(current.normal)+local*saturate(avg3(tp*opacity)));
                features[guideIndex]=current;
            }
#if NB_GUIDE_COVERAGE
            coverage+=saturate(avg3(tp*opacity));
#endif
#endif
#if NB_FILM_AO
            if(any(opacity>0.f)){
                // Cycles surface_shader_ao uses the weighted diffuse normals,
                // falling back to the surface normal, never a final glossy bump.
                float3 diffuseN=0.f;
                for(uint i=0;i<cl.n;i++){
                    Lobe l=cl.lobes[i];
                    if(l.kind==K_DIFFUSE || l.kind==K_TRANSLUCENT || l.kind==K_SHEEN ||
                       (l.kind==K_TOON && l.spec.x==0.f))
                    {
                        float coverage=i==scatter_lobe?1.f-saturate(scatter.w):1.f;
                        diffuseN+=l.n*(coverage*abs(avg3(l.weight)));
                    }
                }
                float3 aoN=is_zero(diffuseN)?q.n:normalize(diffuseN);
                float2 u=next4(stream,net).xy;
                float3 x,y;make_frame(aoN,x,y);
                float3 dir=to_world(sample_cos_hemisphere(u.x,u.y),x,y,aoN);
                float3 visible=transmit_scene(as,b,ray(surface_offset(p,ng,dir),dir,0.f,cam[9].x),window,medium,info.transparent);
                // Match Cycles' integrate_surface_ao: incoming path weight
                // times surface alpha, before the transparent branch draw.
                ao+=tp*opacity*visible;
            }
#endif
        }
#ifdef NB_CLAMP_LAMPS
        if(!camera)L+=mesh_hit(b,h,mesh,previousP,p,tp*cl.emission,previousPdf,hitLimit,q.back);
        else
#endif
        L+=clipped(tp*cl.emission,hitLimit);
        if(mesh.flags&1u){
            // Compete with the BSDFs actually built at this hit. Graph
            // mix factors overcount dark lobes and include discarded ones.
            float prob=tr.w/max(1.e-10f,tr.w+cl.sw_sum);
            // Advance the regular stream even when replacing the camera
            // draw. Each null layer gets its own progressive dimension.
            float decision=random_f(seed);
#if NB_ADAPTIVE
            // Camera transparency is independent of volume scattering.
            if(camera){
                Sampler pass=stream;
                pass.pixel_seed^=0x168cb1c5u;
                pass.group=info.transparent;
                decision=next1(pass);
            }
#endif
            if(decision<prob){
                if(++info.transparent>uint(cam[7].x))break;
#ifdef NB_CAMERA_DEPTH
                // A miss after this transparent step must yield background Z.
                if(provisionalDepth)sum.emit.w=1.e10f;
#endif
                tp*=tr.xyz/prob;
                medium=across;glow=acrossGlow;
                r=ray(surface_offset(p,ng,r.direction),r.direction,0.f,INFINITY);
                continue;
            }
            tp/=max(1.e-8f,1.f-prob);
        }
        if(terminal||cl.sw_sum<=0.f)break;
        // A BSDF hit on an emitter precedes termination. For a continuation
        // through another surface, the first roulette check is at bounce two.
        // Compensate the surviving path before next-event estimation, so its
        // probability also enters the indirect clamp.
#if NB_OPTICAL_TREE
        // Integrate survival instead of killing a visible branch. On a
        // branch of probability p, p*clip(beta/p,L) == clip(beta,p*L).
        if(info.depth.x>1u && maxc(tp)>split_weight){
            float survival=min(1.f,sqrt(maxc(tp)/rouletteScale));
            rouletteScale*=survival;
            // The lamp-hit test preceded this roulette. Direct lighting
            // below, like continuation work, sees only surviving paths.
            limit*=survival;
        }else
#endif
        if(info.depth.x>1u){
            float survive=min(1.f,sqrt(maxc(tp)/rouletteScale));
#if NB_ADAPTIVE
            // Scramble a separate one-dimensional net for each bounce.
            // A shared specular chain then stratifies its survival draws
            // without shifting any BSDF, light or lens dimension.
            Sampler rr=stream;
            rr.pixel_seed^=0x69b8fb03u;
            rr.group=info.depth.x;
            if(next1(rr)>=survive)break;
#else
            if(random_f(seed)>=survive)break;
#endif
            tp/=survive;
        }
        // Direct light at the entry is independent of choosing a continuation.
        // Its BSDF PDF includes the probability of staying on the surface.
        // Keep the Sobol light dimension and the full short continuation
        // for layered surfaces. A direct diffuse exit moves for every
        // sample. CDF strata assume a common receiver across the pixel.
        if(NB_SURFACE_PROPOSAL && camera && !mesh.stride && (cl.n>1u || scatter.w>0.f))layered=true;
        float surface_prob=1.f;
        SampledLamp lamp={};
        bool lit_entry=false;
        bool entrySpatialMis=false;
#ifdef NB_LEGACY_WALK
        // One Principled surface supplies all walk parameters. An unrelated
        // final closure in a mixed graph must never supply the IOR.
        bool walk=profile.x==1.f && profile.y==0.f && all(scatter.xyz>=1.e-8f) &&
                  !mesh.stride && g[11].y==1.f && leaf[0].x==0.f;
#else
        constexpr bool walk=false;
#endif
        if(scatter_lobe<cl.n && scatter.w>0.f && (walk || (maxc(scatter.xyz)>1.e-6f && info.depth.y==0u))){
            uint j=scatter_lobe;
            Lobe l=cl.lobes[j];
            float amount=saturate(scatter.w);
            // Burley samples one of the active RGB profiles. Account
            // for that channel count in selection only. Throughput on
            // both branches still divides by the actual probability.
            float channels=walk?3.f:dot(select(float3(0.f),float3(1.f),scatter.xyz>1.e-6f),float3(1.f));
            float prob=channels*amount*l.sw/(cl.sw_sum+(channels-1.f)*amount*l.sw);
            cl.sw_sum-=l.sw*amount;
            cl.lobes[j].weight*=1.f-amount;
            cl.lobes[j].sw*=1.f-amount;
            if(cl.sw_sum>1.e-7f){
                receiver=encode_receiver(n);
#ifdef NB_MASKED_LIGHT_PDF
                // Full diffusion removes this diffuse lobe from the entry.
                // A sole remaining lobe has one visibility class.
                entrySpatialMis=info.depth.x==0u && cl.n==2 && amount==1.f;
#endif
                SampledLamp light=draw_lamp(b,batch.lights,p,next4(stream,net).xyz,entrySpatialMis,receiver,true,-1.f,info.depth.x);
                lamp.total=light.total;
                if(maxc(light.le)>0.f){
                    float4 eval=visible_bsdf(cl,wi,light.dir,light.mask);
                    float3 direct=tp*eval.xyz*light.le*direct_weight(light,eval.w*(1.f-prob));
                    if(maxc(direct)>0.f)L+=clipped(direct*visibility(as,b,p,ng,light,window,medium,info.transparent),direct_limit(limit,light));
                }
            }
            float4 sample_disk=next4(stream,net);
            if(sample_disk.w<prob){
#ifdef NB_LEGACY_WALK
                if(walk){
                    tp*=l.weight*(amount/max(1.e-7f,prob));
                    if(!walk_legacy(as,b,h,p,ng,n,tp,wi,rough,ior,l.tint,scatter.xyz,sample_disk.xyz,seed)){tp=0.f;break;}
                }else
#endif
                {
                    if(!scatter_disk(as,b,h.instance_id,p,ng,n,q.back,tp,scatter.xyz,seed,sample_disk.xyz)){tp=0.f;break;}
                    tp*=l.weight*(amount/max(1.e-7f,prob));
                    // The projected exit shares the surface Fresnel response.
                    for(uint k=0;k<cl.n;k++){
                        if(cl.lobes[k].kind==K_SPEC)
                            cl.bssrdf_exit=float3(cl.lobes[k].alpha,cl.lobes[k].eta,diffusion_return(l.tint));
                    }
                }
                cl.n=1;cl.sw_sum=1.f;cl.ng=ng;wi=ng;
                cl.smooth_ref=float4(0); // New normal after a subsurface exit.
                cl.lobes[0]=Lobe{K_DIFFUSE,1.f,0.f,1.f,n,float3(1),float3(1)};
            }else{
                surface_prob=1.f-prob;lit_entry=true;
                tp/=max(1.f-prob,1.e-8f);
            }
        }
        if(maxc(tp)<=0.f||cl.sw_sum<=0.f)break;
        previousSpatialMis=entrySpatialMis;
#if NB_OPTICAL_TREE
        // A delta dielectric has only the outgoing lamp-hit estimator.
        // A positive total requests that test with no competing PDF.
        if(cl.n==1u && cl.lobes[0].kind==K_GLASS && cl.lobes[0].alpha==0.f){
            ++stream.group;
            lamp.total=1.f;
        }else
#endif
        if(!lit_entry){
            bool ribbon=h.type==intersection_type::curve;
            receiver=ribbon?0u:encode_receiver(n);
            previousSpatialMis=ribbon;
#if NB_SURFACE_PROPOSAL
            if(camera && cl.bssrdf_exit.y==0.f && cl.n==1u && cl.lobes[0].kind==K_DIFFUSE)receiver|=2u<<24u;
            if(camera && cl.n==1u && cl.lobes[0].kind==K_SPEC)receiver|=4u<<24u;
#endif
#ifdef NB_MASKED_LIGHT_PDF
            // A projected exit is a single diffuse closure too. Keep its
            // surface normal in the proposal and carry the same MIS choice
            // through the continuation queue for a possible BSDF lamp hit.
            previousSpatialMis=previousSpatialMis||(info.depth.x==0u && cl.n==1);
#endif
            float4 lu=next4(stream,net);
            float skyColumn=-1.f;
            // Randomly shifted, evenly spaced light CDF strata for the
            // complete sample budget (including non-powers of two).
            if(camera && !layered){
                uint shift=hash_u32(pixel^0xdacaf7b3u);
#if NB_ADAPTIVE
                // A cap is not the sample count. Use a progressive digital
                // sequence so every power-of-two prefix covers the full CDF.
                lu.x=to_unit(reverse_bits(sid)^shift);
#if NB_WORLD
                skyColumn=lu.w;
#endif
#else
#if NB_EMISSION_DRAW
                // Floating addition before fract() can round away odd
                // grid points across the wrap. Rotate on the grid itself.
                if(emitter_cdf(b)[1]>0.f){
                    uint offset=uint((float(sid)/float(batch.spp))*16777216.f);
                    lu.x=to_unit(shift+(offset<<8));
                }else
#endif
                    lu.x=fract(to_unit(shift)+float(sid)/float(batch.spp));
#if NB_WORLD
                // Scrambled Hammersley pair for the marginal row and
                // conditional column. Keep the independent Sobol coordinates
                // for analytic emitters and all later bounces.
                skyColumn=to_unit(reverse_bits(sid)^hash_u32(pixel^0x85ebca6bu));
#endif
#endif
            }
            bool temper=false;
#if defined(NB_BECKMANN) && defined(NB_CLAMP_LAMPS)
            // Here both MIS directions already use the project's non-tree
            // PDF. Only change the proposal. clampWeight converts both
            // radiance and the clip limit to the new draw probability.
            if(camera && batch.lights>1u && cam[8].x>0.f){
                for(uint j=0;j<cl.n;++j){
                    auto l=cl.lobes[j];
                    temper|=l.kind==K_METAL && l.eta==-2.f && l.alpha>0.f;
                }
            }
#endif
            lamp=draw_lamp(b,batch.lights,p,lu.xyz,previousSpatialMis,receiver,true,skyColumn,info.depth.x,temper);
        }
        if(maxc(lamp.le)>0.f){
            float4 eval=visible_bsdf(cl,wi,lamp.dir,lamp.mask);
            float3 bsdf=eval.xyz;
            float w=direct_weight(lamp,eval.w);
#if NB_DEFER
            float2 weights=float2(1.f,0.f);
#if NB_PAIR_VISIBILITY
            if(lamp.shadow && lamp.referencePdf>0.f && cl.n==1u && cl.lobes[0].kind==K_DIFFUSE){
                // Store both weights before multiplication. This avoids
                // dividing a potentially tiny MIS weight out of the ticket.
                weights=float2(w,pair_balance(lamp.referencePdf,eval.w)-w);
                w=1.f;
            }
#endif
#endif
            bsdf*=w;
            if(maxc(bsdf)>0.f){
#if NB_DEFER
                if(lamp.shadow){
                    uint slot=index+((queued++)*NB_GROUP+lane)*(batch.w*batch.h);
                    pending[slot]=PendingLight{packed_float3(surface_offset(p,ng,lamp.dir)),lamp.dist*.99995f,
                        packed_float3(lamp.dir),direct_limit(limit,lamp),packed_float3(tp*bsdf*lamp.le),info.transparent,window,weights};
                }else L+=clipped(tp*bsdf*lamp.le,direct_limit(limit,lamp));
#else
                // For dim unobstructed contributions, sample visibility
                // proportionally and compensate with inverse probability.
                // Never change the threshold on a clamped contribution.
                float3 energy=tp*bsdf*lamp.le;
                float test=1.f;
#if NB_WAVE && NB_SCATTERING
                if(limit==0.f)test=clamp(128.f*maxc(energy),.03125f,1.f);
#endif
                if(to_unit(hash_u32(seed^0x59d2f41bu^step))<test){
                    float3 vis=visibility(as,b,p,ng,lamp,window,dot(ng,lamp.dir)<0.f?across:medium,info.transparent);
                    L+=clipped(energy*vis,direct_limit(limit,lamp))/test;
                }
#endif
            }
        }
#if NB_SURFACE_PROPOSAL
        // On a smooth mirror/refraction mixture, looking up unoccluded
        // radiance in the deterministic mirror direction is cheap. Use
        // it ONLY to select a lobe. The sampled ray still tests all
        // blockers, and its discrete PDF includes the new probability.
        if(camera && cl.n==2u && cl.lobes[0].alpha==0.f && cl.lobes[1].alpha==0.f){
            for(uint j=0u;j<2u;++j){
                Lobe mirror=cl.lobes[j];
                if(mirror.kind!=K_METAL || cl.lobes[1u-j].kind!=K_GLASS)continue;
                float3 reflected=reflect(-wi,mirror.n);
                float3 incident=lamp_hits(b,batch.lights,1.f,p,reflected,0.f,INFINITY,4u,0.f,false,0u,info.depth.x+1u);
                float extra=mirror.sw*min(16.f,maxc(incident));
                cl.sw_sum+=extra;
                cl.lobes[j].sw+=extra;
            }
        }
#endif
#if NB_TRACK_PRIMARY
        // Capture radiance before sampling the first non-null bounce.
        // Bright sun reflections need not be spatially smooth.
        if(camera)primary=avg3(L);
#endif
        float3 wo,f;uint label;float pdf;
        float4 u=next4(stream,net);
#if NB_OPTICAL_TREE
        bool divided=tree.split(ctx,cl,as,b,net,stream,wi,p,ng,info.depth,min_pdf,lamp.total,receiver,u,tp,rouletteScale);
#endif
        if(!sample_closure(ctx,cl,wi,u,p,float4(0),wo,f,pdf,label))break;
        previousPdf=lamp_hit_pdf(label,pdf*surface_prob);previousP=p;previousTotal=lamp.total;
#if NB_OPTICAL_TREE
        if(divided){tp*=f;rouletteScale*=pdf;}
        else
#endif
        tp*=f/pdf;
        if(!all(isfinite(tp))||maxc(tp)<=0.f)break;
        if(previousPdf>0.f)min_pdf=min(previousPdf,min_pdf);
        info.depth.x++;
        if(label==L_DIFFUSE){mask=2u;info.flags=36u;info.depth.y++;}
        else if(label==L_GLOSSY||label==L_MIRROR){mask=4u;info.flags=40u;info.depth.z++;}
        else {mask=8u;info.flags=64u;info.depth.w++;}
        // Early roulette avoids long, dim continuation chains. Scaling
        // both throughput and clip thresholds makes the estimator
        // E[clip(x/p,L/p)] on survivors equal to clip(x,L) overall.
#if NB_DEFER
        if(!layered && info.depth.x>=3u && info.depth.x<=4u && cam[6].x<=3.f){
            float chance=clamp(maxc(tp)/rouletteScale,.25f,1.f);
            if(to_unit(hash_u32(seed^info.depth.x*0xa511e9b3u))>=chance)break;
            tp/=chance;
            rouletteScale/=chance;
        }
#elif NB_WAVE && !NB_SCATTERING && !NB_OPTICAL_TREE
        // A sole weak glossy lobe can spend most of the work on
        // continuations carrying very little energy. Sample only after
        // evaluating emission, the direct estimator and the full BSDF.
        // Keep at least one in four, and preserve both clamp thresholds
        // at every later hit, including after continuation reordering.
        if(info.depth.x==1u && cl.n==1u && mask==4u && maxc(tp)<.0625f){
            float chance=max(.25f,16.f*maxc(tp));
            if(to_unit(hash_u32(seed^0xa511e9b3u))>=chance)break;
            tp/=chance;
            rouletteScale/=chance;
        }
#elif NB_WAVE && NB_SCATTERING
        // A direct-only medium has no indirect scattering continuation
        // to compete with this surface branch. Preserve the project clamps
        // on surviving paths, including after a change of medium.
        bool directMedium=cam[7].y==0.f;
        if(info.depth.x<=3u && (directMedium || (info.depth.x>=2u && cam[8].y==0.f))){
            float chance=directMedium?clamp(maxc(tp)/rouletteScale,.125f,1.f):clamp(2.f*maxc(tp),.25f,1.f);
#if NB_ADAPTIVE
            // Separate from the later roulette at the next hit, and
            // independent of the light, direction and camera sequences.
            Sampler early=stream;
            early.pixel_seed^=0xd7318a5bu;
            early.group=info.depth.x;
            if(next1(early)>=chance)break;
#else
            if(to_unit(hash_u32(seed^info.depth.x*0xa511e9b3u))>=chance)break;
#endif
            tp/=chance;
            if(directMedium)rouletteScale/=chance;
        }
#endif
        if(dot(ng,wo)<0.f){medium=across;glow=acrossGlow;}
        r=ray(surface_offset(p,ng,wo),wo,0.f,INFINITY);
    }
    if(step==NB_WALK_LIMIT){reject_walk(b,NB_WALK_EXHAUSTED);return;}
#if NB_OPTICAL_TREE
        if(tree.count==0u)break;
        OpticalRay child=tree.pending[--tree.count];
        r=ray(float3(child.origin),float3(child.direction),0.f,INFINITY);
        tp=child.weight;rouletteScale=child.probability;
        info.depth=child.depth;first=info.depth.x;
        mask=child.pdf>0.f?4u:8u;
        info.flags=mask==4u?40u:64u;
        stream.group=child.group;stream.sample_index=child.index;
        min_pdf=child.minPdf;previousP=child.p;previousTotal=child.total;
        previousPdf=child.pdf;receiver=child.receiver;previousSpatialMis=false;
    }
#endif
    if(all(isfinite(L)))sum.rgb+=float4(L,alpha);
#if NB_CAMERA_PASSES
    sum.emit.xyz+=emission;
#else
    sum.emit+=float4(emission,1);
#endif
    sum.ao+=float4(ao,1);
#if NB_TRACK_PRIMARY
    sum.ao.w=info.depth.x==0u?avg3(L):primary;
#if NB_GUIDE_COVERAGE
    sum.emit.w=coverage;
#endif
#endif
#if NB_DEFER
    sum.ao.w=float(queued);
#endif
#ifdef NB_REPLAY
    if(batch.pad0){b.counts[0]=as_type<uint4>(sum.rgb);return;}
#endif
    film[index+lane*(batch.w*batch.h)]=sum;
}
#ifdef NB_REPLAY
// mode 1: camera, 2: camera meshes, 3: camera meshes with single placement,
// 4: path intersections, 5: same plus surface inputs and graph evaluation.
// Accumulate enough of every result to keep the operations observable.
kernel void replay_instanced(SceneAS as [[buffer(0)]],constant Batch &batch [[buffer(1)]],
        constant float4 *cam [[buffer(2)]],constant LampData *lamps [[buffer(3)]],
        device const ProjectMesh *geo [[buffer(4)]],device const ProjectPlacement *instances [[buffer(5)]],
        device const Corner *corners [[buffer(6)]],device const float4 *points [[buffer(7)]],
        device const float4 *roots [[buffer(8)]],device const float *arcs [[buffer(9)]],
        device const float4 *channels [[buffer(10)]],device const float4 *programs [[buffer(11)]],
        device const float *tables [[buffer(12)]],device atomic_uint *fault [[buffer(28)]],
        device float4 *result [[buffer(16)]],
        device const RayRecord *records [[buffer(15)]],uint2 xy [[thread_position_in_grid]]){
    SceneBuffers b={cam,lamps,geo,instances,corners,points,roots,arcs,channels,programs,tables,fault};
    uint index=xy.y*batch.w+xy.x;
    float4 sum=0;
    uint mode=batch.pad0;
    float4 regs[NB_PROJECT_REGS];
    for(uint step=0;step<NB_REPLAY;step++){
        RayRecord rec=records[index+batch.w*batch.h*step];
        if(!rec.mask)break;
        if(mode<=3u&&(rec.mask!=1u||(rec.shape!=0xffffffffu&&(geo[rec.shape].flags&2u))))continue;
        ray r(rec.origin.xyz,rec.direction.xyz,rec.origin.w,rec.direction.w);
        auto h=intersect_scene(as,b,r,mode==2u?64u:mode==3u?128u:rec.mask);
        if(h.type==intersection_type::none){if(mode<=3u)break;continue;}
        sum+=float4(h.distance,float(h.instance_id),float(h.type==intersection_type::curve),1);
        if(mode<=3u)break;
        if(mode==5u){
            NodeRay info={};info.flags=rec.flags;
            auto q=project_point(b,h,r,info,(float2(xy)+.5f)/float2(batch.w,batch.h));
            device const float4 *g=programs+shape(b,h).program;
            auto leaf=node_eval(g,q,regs);
            sum.xy+=regs[uint(leaf[1].y)].xy;
        }
    }
    result[index]=sum;
}
#endif
