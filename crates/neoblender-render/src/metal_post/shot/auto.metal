// Appended after shot.metal. Buffer layouts mirror metal_pt.rs. This cheap
// visibility pass samples the actual packed roughness/metallic maps at hits.
struct ShotMat {float4 base,p1,p2,emis,color2;uint proc;float scale,pa;uint flags;};
struct ShotImage {uint4 info;float4 u,v;};
struct ShotMaps {uint4 ids,other;float4 factors,slab;};
struct ShotUV {float4 a,b,c;};
struct Attr {
    device const ShotTri *tris;
    device const uint *indices;
    device const ShotMat *mats;
    device const uint *pixels;
    device const ShotImage *images;
    device const ShotMaps *maps;
    device const ShotUV *uv;
};

inline int survey_wrap(int i,int n,uint wrap) {
    if(wrap==0u)return ((i%n)+n)%n;
    if(wrap==2u){int x=((i%(2*n))+2*n)%(2*n);return x<n?x:2*n-1-x;}
    return clamp(i,0,n-1);
}

inline float channel(thread const Attr &a,uint image,float4 uv,uint shift) {
    if(image==0xffffffffu)return 1.f;
    ShotImage m=a.images[image];
    float3 f=float3((m.info.w&8u)?uv.zw:uv.xy,1.f);
    float2 p=float2(dot(m.u.xyz,f),dot(m.v.xyz,f));
    if(m.info.w&2u)p.y=1.f-p.y;
    if(!all(isfinite(p)))return 1.f;
    int2 xy=int2(floor(p*float2(m.info.yz)));
    int x=survey_wrap(xy.x,int(m.info.y),(m.info.w>>4)&3u);
    int y=survey_wrap(xy.y,int(m.info.z),(m.info.w>>6)&3u);
    return float((a.pixels[m.info.x+uint(y)*m.info.y+uint(x)]>>shift)&255u)/255.f;
}

// Local front material and the first reflected segment for one film sample.
// Never average normals or ray endpoints across a silhouette.
struct PathSite {
    float z, rough, metal, curve, glass;
    float3 n, r;
    uint material;
};
inline PathSite site(primitive_acceleration_structure scene,primitive_acceleration_structure masks,
                     thread const Attr &a,constant ShotParams &p,float3 eye,float3 d) {
    PathSite s={};
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    auto h=it.intersect(ray(eye,d,0.f,INFINITY),scene);
    bool solid=h.type==intersection_type::triangle;
    uint i=solid?h.primitive_id:0u;
    float2 bc=0.f;
    if(solid){s.z=h.distance;bc=h.triangle_barycentric_coord;}
    if(p.options.x) {
        auto m=it.intersect(ray(eye,d,0.f,INFINITY),masks);
        if(m.type==intersection_type::triangle&&(!solid||m.distance<s.z)) {
            s.z=m.distance;i=p.tune.x+m.primitive_id;bc=m.triangle_barycentric_coord;
            s.glass=1.f;
        }
    }
    if(s.z==0.f)return s;
    uint id=a.indices[i];
    ShotTri t=a.tris[id];
    ShotMat m=a.mats[t.mat];
    s.material=t.mat+1u;
    s.rough=m.base.w;s.metal=m.p1.x;
    s.glass=max(s.glass,m.p1.z);
    if(p.survey.x){
        ShotUV uv=a.uv[id];
        float4 q=(1.f-bc.x-bc.y)*uv.a+bc.x*uv.b+bc.y*uv.c;
        uint4 ids=a.maps[t.mat].ids;
        s.rough*=channel(a,ids.y,q,8u);
        s.metal*=channel(a,ids.z,q,16u);
    }
    float3 n=t.gn.xyz;
    if(dot(n,d)>0.f)n=-n;
    float3 smooth=(1.f-bc.x-bc.y)*float3(t.n0.xyz)+bc.x*float3(t.n1.xyz)+bc.y*float3(t.n2.xyz);
    if(dot(smooth,smooth)>.01f) {
        smooth=normalize(smooth);
        if(dot(smooth,n)<0.f)smooth=-smooth;
        s.curve=smoothstep(.00003f,.003f,1.f-dot(smooth,n));
        n=smooth;
    }
    s.n=n;s.r=reflect(d,n);
    return s;
}
inline float specular_share(PathSite s,float3 d){
    float grazing=pow(1.f-saturate(-dot(d,s.n)),5.f);
    float fresnel=mix(.04f,1.f,s.metal);
    return (1.f-smoothstep(.12f,.34f,s.rough))*saturate(1.75f*(fresnel+(1.f-fresnel)*grazing));
}

inline uint pair_start(constant ShotParams &p){return min(uint(p.time.x),p.post.flags.z-2u);}

// Verify the *world-space* secondary endpoint. Projecting the virtual
// point alone accepts another material, a curved reflector or a new occluder.
inline float2 check_pair(primitive_acceleration_structure scene,primitive_acceleration_structure masks,
                      thread const Attr &a,constant ShotParams &p,PathSite h,float3 d,float reach){
    float3 x=p.post.current.eye.xyz+h.z*d;
    float3 image=x+d*reach;
    float3 target=x+h.r*reach;
    float2 score=0.f;
    for(uint k=0;k<2;k++){
        float3 eye=p.anchors[pair_start(p)+k].eye.xyz;
        float3 v=normalize(image-eye);
        PathSite q=site(scene,masks,a,p,eye,v);
        if(q.material!=h.material||dot(q.n,h.n)<.995f)continue;
        float3 y=eye+q.z*v;
        float z=closest(scene,masks,p.options.x!=0u,y+q.n*.0003f,q.r);
        if(z<=.001f)continue;
        float dist=length(y+q.r*z-target)/max(.001f,h.z+reach);
        float angular=length(q.r-normalize(target-y));
        score[k]=(1.f-smoothstep(.0005f,.006f,dist))*(1.f-smoothstep(.001f,.015f,angular));
    }
    return score;
}

inline bool crosses(float3 x,float3 r,constant ShotParams &p) {
    float3 inv=1.f/select(r,float3(1.e-10f),abs(r)<1.e-10f);
    float3 a=(p.sweptLo.xyz-x)*inv,b=(p.sweptHi.xyz-x)*inv;
    float3 l=min(a,b),u=max(a,b);
    return max(max(l.x,l.y),max(0.f,l.z))<=min(u.x,min(u.y,u.z));
}

inline float2 look(constant ShotParams &p, device const packed_float3 *rgb,device const float *depth,
                   uint idx,float3 x) {
    Camera c=p.anchors[idx];
    uint2 a=p.post.flags.xy;
    float3 v=x-c.eye.xyz;
    float2 uv=film_project(c,v,float2(a));
    uint2 ij=uint2(clamp(uv+.5f,0.f,float2(a)-1.f));
    uint addr=(idx*a.y+ij.y)*a.x+ij.x;
    float z=length(v);
    float discontinuity=smoothstep(.006f,.025f,abs(depth[addr]-z)/max(.0001f,z));
    return float2(bounded_y(float3(rgb[addr])),discontinuity);
}

#define SURVEY_GEOMETRY primitive_acceleration_structure scene [[buffer(4)]], \
    device const float *depth [[buffer(5)]], \
    primitive_acceleration_structure masks [[buffer(7)]], \
    device const ShotTri *tris [[buffer(9)]], device const uint *indices [[buffer(10)]], \
    device const ShotMat *mats [[buffer(11)]],device const uint *pixels [[buffer(12)]], \
    device const ShotImage *images [[buffer(13)]],device const ShotMaps *maps [[buffer(14)]], \
    device const ShotUV *uvs [[buffer(15)]]

kernel void shot_survey(constant ShotParams &p [[buffer(0)]],device const packed_float3 *rgb [[buffer(1)]],
                   device float4 *out [[buffer(3)]],SURVEY_GEOMETRY,uint2 cell [[thread_position_in_grid]]) {
    Attr a={tris,indices,mats,pixels,images,maps,uvs};
    uint step=p.survey.z;
    uint2 xy=min(cell*step+step/2u,p.post.size.xy-1u);
    Camera c=p.post.current;
    float lo=INFINITY,hi=0.f,y0=1.f,y1=0.f,bad=0.f,gloss=0.f,signature=0.f;
    float mixed=0.f,alpha=0.f;
    const float2 off[4]={float2(.375f,.125f),float2(.875f,.375f),float2(.125f,.625f),float2(.625f,.875f)};
    for(uint s=0;s<4;s++){
        float2 pos=float2(xy)+off[s];
        float3 d=ray_dir(c,pos.x,pos.y,p.post.size.x,p.post.size.y);
        PathSite h=site(scene,masks,a,p,c.eye.xyz,d);
        float z=h.z>0.f?h.z:1.e10f;
        lo=min(lo,z);hi=max(hi,z);
        if(h.z<=0.f)continue;
        float3 x=c.eye.xyz+h.z*d;
        float share=specular_share(h,d);
        bool reflective=share>.12f;
        gloss+=reflective?.25f:0.f;
        if(p.survey.y) {
            if(h.rough<.12f&&h.metal>.6f&&signature>=0.f)
                signature=(crosses(x,h.r,p)?-1.f:1.f)*float(h.material);
            continue;
        }
        float2 l=look(p,rgb,depth,pair_start(p),x);
        float2 r=look(p,rgb,depth,pair_start(p)+1u,x);
        float diff=abs(l.x-r.x);
        y0=min(y0,min(l.x,r.x));y1=max(y1,max(l.x,r.x));
        float occ=max(l.y,r.y);
        float angular=0.f;
        if(reflective){
            float reach=closest(scene,masks,p.options.x!=0u,x+h.n*.0003f,h.r);
            if(reach>.001f){
                float2 valid=check_pair(scene,masks,a,p,h,d,reach);
                angular=1.f-min(valid.x,valid.y);
            }
        }
        float change=max(max(occ,h.curve),max(h.glass,reflective?1.f:0.f));
        float error=max(diff,(.16f+.65f*max(l.x,r.x))*angular);
        bad=max(bad,change*smoothstep(.055f,.38f,error));
        alpha=max(alpha,h.glass);
    }
    mixed=hi>lo*1.02f?1.f:0.f;
    if(!p.survey.y)bad=max(bad,max(alpha,mixed)*smoothstep(.04f,.45f,y1-y0));
    out[cell.y*((p.post.size.x+step-1u)/step)+cell.x]=float4(bad,gloss,mixed,signature);
}

// Track both depth layers and coverage until all subpixel directions and
// reflections have been sampled. Avoid treating a mixed pixel as one plane.
kernel void checked_replay(constant ShotParams &p [[buffer(0)]],device const packed_float3 *rgb [[buffer(1)]],
                  device const packed_float3 *lut [[buffer(2)]],device uchar4 *dst [[buffer(3)]],
                  device atomic_uint *misses [[buffer(6)]],device const packed_float3 *patch [[buffer(8)]],
                  device const float4 *layers [[buffer(16)]],SURVEY_GEOMETRY,uint2 xy [[thread_position_in_grid]]) {
    Attr a={tris,indices,mats,pixels,images,maps,uvs};
    uint2 film=p.post.size.xy;
    for(uint j=0;j<p.options.z;++j){
        uint4 r=p.regions[j];
        uint2 pos=xy-r.xy;
        if(all(pos<r.zw)&&all((pos>=16u)|(r.xy==uint2(0)))&&all((r.zw-1u-pos>=16u)|(r.xy+r.zw==film))){
            dst[xy.y*film.x+xy.x]=shot_display(p,lut,0.f,xy,patch);
            return;
        }
    }
    Camera c=p.post.current;
    const float2 off[4]={float2(.375f,.125f),float2(.875f,.375f),float2(.125f,.625f),float2(.625f,.875f)};
    PathSite sites[4];float3 dirs[4];float nearest=INFINITY;
    for(uint i=0;i<4u;i++){
        float2 pos=float2(xy)+off[i];
        dirs[i]=ray_dir(c,pos.x,pos.y,film.x,film.y);
        sites[i]=site(scene,masks,a,p,c.eye.xyz,dirs[i]);
        if(sites[i].z>0.f)nearest=min(nearest,sites[i].z);
    }
    float4 front=0.f,back=0.f;
    float dummy=0.f;
    for(uint i=0;i<4u;i++) {
        PathSite h=sites[i];
        float3 d=dirs[i];
        float3 color=reconstruct(p,rgb,depth,misses,d,h.z,0.f,dummy,float2(1),layers);
        float share=specular_share(h,d);
        if(h.z>0.f && share>.12f && h.glass<.1f) {
            float3 x=c.eye.xyz+h.z*d;
            float reach=closest(scene,masks,p.options.x!=0u,x+h.n*.0003f,h.r);
            if(reach>.001f){
                float2 good=check_pair(scene,masks,a,p,h,d,reach);
                if(max(good.x,good.y)>.05f){
                    float3 alt=reconstruct(p,rgb,depth,misses,d,h.z,float4(h.n,reach),dummy,good,layers);
                    if(alt.x>=0.f)color=mix(color,alt,share*max(good.x,good.y));
                }
            }
        }
        if(h.z>0.f&&h.z<nearest*1.02f)front+=float4(color,1.f);
        else back+=float4(color,1.f);
    }
    float3 hdr=(front.xyz+back.xyz)/(front.w+back.w);
    dst[xy.y*film.x+xy.x]=shot_display(p,lut,hdr,xy,patch);
}
#undef SURVEY_GEOMETRY

// Independent coverage at source silhouettes. A second depth without
// a matching colour sample is never allowed to claim a background colour.
kernel void anchor_layers(constant ShotParams &p [[buffer(0)]],
                    primitive_acceleration_structure scene [[buffer(1)]],
                    device const float *z [[buffer(2)]],device float4 *layers [[buffer(3)]],
                    primitive_acceleration_structure masks [[buffer(7)]],
                    uint3 q [[thread_position_in_grid]]) {
    uint2 a=p.post.flags.xy;
    uint i=(q.z*a.y+q.y)*a.x+q.x;
    float t=z[i];
    float tol=.019f*max(t,.0001f);
    layers[i]=float4(t,0.f,0.f,0.f);
    if(q.x<2u||q.y<2u||q.x+2u>=a.x||q.y+2u>=a.y)return;
    if(abs(z[i+1]-t)<tol && abs(z[i-1]-t)<tol &&
       abs(z[i+a.x]-t)<tol && abs(z[i-a.x]-t)<tol)return;
    Camera c=p.anchors[q.z];
    const float2 off[4]={float2(.375f,.125f),float2(.875f,.375f),float2(.125f,.625f),float2(.625f,.875f)};
    float other=0.f,count=0.f;
    for(uint j=0;j<4;j++){
        float2 pos=float2(q.xy)+off[j];
        float3 d=ray_dir(c,pos.x,pos.y,a.x,a.y);
        float r=closest(scene,masks,p.options.x!=0u,c.eye.xyz,d);
        if(abs(r-t)<=tol)continue;
        if(count>0.f&&abs(r-other/count)>.019f*max(r,.0001f))continue;
        other+=r;count+=1.f;
    }
    if(count==0.f)return;
    other/=count;
    float best=INFINITY;
    int tap=0;
    for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
        int delta=x+y*int(a.x);
        float e=abs(z[int(i)+delta]-other)/max(other,.0001f);
        float cost=e+.004f*float(x*x+y*y);
        if(delta&&cost<best&&e<.019f){best=cost;tap=delta;}
    }
    layers[i]=float4(t,other,.25f*count,float(tap));
}
