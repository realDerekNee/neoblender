// Included after metal_post.metal, using its camera and display transforms.
// The first five half4 fields are shared with metal_pt.metal::PathPacket.
struct PathPacket {
    half4 surface,secondary,albedo,normal,geometry;
};
struct PathEstimate {
    half4 rgb,albedo,normal;
};
struct Batch {
    PostParams post;
    Camera cameras[33];
    uint4 span;
    uint4 moving;
    float4 offsets[33];
    float4 lower,upper;
    float4 swept[2],emitters[16];
};

inline bool alternating(uint scheme){
    return (scheme>=3u && scheme<=12u)||scheme==19u||scheme==30u||scheme==31u||(scheme>=33u && scheme<=38u)||scheme==40u||scheme==41u||scheme>=53u;
}
inline float2 path_project(Camera c,float3 v,uint2 size){
    float k=dot(c.fwd.xyz,v);
    if(k<=1.e-6f)return float2(-10.f);
    float2 xy=float2(dot(v,c.right.xyz)/c.right.w,-dot(v,c.up.xyz)/c.up.w)/k;
    return (.5f*xy+.5f)*float2(size)-.5f;
}
inline float tap_weight(float2 f,uint2 uv){
    float2 q=mix(1.f-f,f,float2(uv));
    return q.x*q.y;
}
inline bool same_surface(PathPacket a,PathPacket b){
    return a.normal.w>=-1.h && as_type<ushort>(a.albedo.w)==as_type<ushort>(b.albedo.w);
}

// Reconstruct each subpixel before the sensor footprint. The light-path
// suffix is a separate Monte Carlo estimate, including zeros for paths
// whose first event was diffuse. Never normalize by glossy successes only.
// Explicitly bind the independent slots, with no raw GPU addresses.
// Offset zero is the sentinel for a quadrant without a complement.
typedef array<device const uint*,21> ExtraPlanes;
inline PathPacket complement(device const PathPacket *buf,device const uint *map,uint idx,uint n,bool sparse,uint layer=1u){
    if(!sparse)return buf[n+idx];
    uint slot=map[idx]&0x7fffffffu;
    if(!slot)return buf[idx];
    return ((device const PathPacket *)(map+n))[slot+layer-2u];
}
inline PathPacket choose_sheet(device const PathPacket *buf,uint idx,uint n,
        bool layered,PathPacket center,device const uint *map,bool sparse){
    PathPacket a=buf[idx];
    if(layered && abs(a.geometry.w)<1.h && !same_surface(a,center)){
        PathPacket b=complement(buf,map,idx,n,sparse);
        if(sparse && (map[idx]>>31u) && !same_surface(b,center))return complement(buf,map,idx,n,sparse,2u);
        return b;
    }
    return a;
}
// A light sample at fraction t is within radius*t of the centre ray.
// Clip affine inequalities per axis, including rays parallel to a slab.
// Track the swept occluder, since a static receiver's material and depth
// are identical on both sides of a moving shadow edge.
inline bool cone_hits(float3 o,float3 delta,float radius,float limit,float3 lo,float3 hi){
    float start=0.f, end=limit;
    for(uint k=0;k<3;k++){
        float a=delta[k]+radius, b=delta[k]-radius;
        float u=lo[k]-o[k], v=hi[k]-o[k];
        if(a>0.f) start=max(start,u/a);
        else if(a<0.f) end=min(end,u/a);
        else if(u>0.f) return false;
        if(b>0.f) end=min(end,v/b);
        else if(b<0.f) start=max(start,v/b);
        else if(v<0.f) return false;
    }
    return start<=end;
}
inline bool changed_visibility(constant Batch &p,float3 x,float z){
    float pixel=max(abs(p.post.current.right.w)/float(p.post.size.x),
                    abs(p.post.current.up.w)/float(p.post.size.y));
    // Half-depth rounding plus the pixel filter and a one-pixel guard.
    float pad=.0001f+abs(z)*(.001f+5.f*pixel);
    float3 lo=p.swept[0].xyz-pad, hi=p.swept[1].xyz+pad;
    if(cone_hits(x,p.post.current.eye.xyz-x,0.f,1.f,lo,hi))return true;
    for(uint l=0;l<uint(p.swept[0].w);l++){
        float4 e=p.emitters[l];
        if(e.w<0.f){
            if(cone_hits(x,e.xyz,-1.f-e.w,1.e16f,lo,hi))return true;
        }else if(cone_hits(x,e.xyz-x,e.w,1.f,lo,hi))return true;
    }
    return false;
}
inline half history_code(constant Batch &p,uint life,float sum){
    return p.swept[1].w==0.f ? 0.h : (life==0u ? -1.h : (sum>1.f ? 1.h : 0.h));
}
inline PathEstimate gather_sheet(constant Batch &p,device const PathPacket *ring,
        uint2 xy,uint layer,thread const ExtraPlanes &tails){
    uint2 sz=p.post.size.xy*2u;
    uint n=sz.x*sz.y,i=xy.y*sz.x+xy.x;
    uint t=p.span.z;
    bool layered=(p.post.flags.x&8192u)!=0u;
    bool sparse=(p.post.flags.x&33554432u)!=0u;
    uint stride=layered&&!sparse?2u*n:n;
    device const PathPacket *currentSlot=ring+(t%p.span.w)*stride;
    PathPacket center=layer?complement(currentSlot,tails[t%21u],i,n,sparse,layer):currentSlot[i];
    float3 a=float3(center.surface.xyz),b=float3(center.secondary.xyz);
    float3 alb=float3(center.albedo.xyz),normal=float3(center.normal.xyz);
    float sum_a=1.f, sum_b=1.f;
    Camera current=p.post.current;
    float2 ctr=float2(xy)+(abs(center.geometry.w)>1.h?1.f:.5f);
    float3 d=ray_dir(current,ctr.x,ctr.y,sz.x,sz.y);
    float z=float(center.surface.w);
    float reach=float(center.secondary.w);
    float3 x=current.eye.xyz+z*d;
    float3 y=current.eye.xyz+reach*d;
    float3 gn=float3(center.geometry.xyz);
    bool split=(p.post.flags.x&1u)!=0u && reach>z*1.0001f;
    bool transmitted=center.geometry.w>0.h;
    bool directional=(p.post.flags.x&65536u) && center.normal.w>0.h && !transmitted;
    // Project a primary hit in the coordinate frame of its rigid island.
    // Never treat a hashed mirror-chain tag as a primary material. Shadows
    // on nearby receivers and reflected positions have a shorter lifetime.
    bool active=p.post.flags.z!=0u;
    uint tag=as_type<ushort>(center.albedo.w);
    bool moving=active && tag<128u && (p.moving[(tag>>5u)&3u]&(1u<<(tag&31u)))!=0u;
    float3 origin=p.offsets[t%p.span.w].xyz;
    uint life=p.post.flags.y;
    if(active){
        float3 v=x-origin;
        float gap=length(v-clamp(v,p.lower.xyz,p.upper.xyz));
        float diameter=max(.001f,length(p.upper.xyz-p.lower.xyz));
        // A changing blocker invalidates both radiance terms, not just the
        // diffuse guide. A moving primary has no stationary incident field.
        if(moving || tag>=128u || transmitted || changed_visibility(p,x,z))life=0u;
        else if(!moving && gap<.33f*diameter)life=min(life,3u);
        else if(split || gap<diameter)life=min(life,8u);
    }
    // For a finite-width lobe, compare actual reflection directions at
    // the two surface points instead of moving a single virtual image.
    if(directional)split=false;
    bool follow=split && (p.post.flags.x&32u)!=0u && center.normal.w<0.h;
    bool match_endpoint=(p.post.flags.x&262144u) && center.normal.w<0.h && split;
    bool local=(p.post.flags.x&64u)!=0u && center.normal.w<0.h && !match_endpoint;
    bool fresh=(p.post.flags.x&128u)!=0u;
    // A nearest lookup has exactly one nonzero tap. Avoid fetching the
    // other three packets, especially when the slot spans two planes.
    uint taps=(p.post.flags.x&2u)?1u:4u;
    // A broad donor has one valid packet in the upper-left slot. Go
    // there directly, without reading up to three empty quadrants.
    if(p.post.size.w>=71u && abs(center.geometry.w)>1.h && !split && !follow && !transmitted && center.normal.w>=0.h){
        float alpha=max(float(center.normal.w)*float(center.normal.w),.015f);
        float3 r=reflect(d,gn);
        for(uint j=p.span.x;life>0u && j<p.span.y;j++){
            if(j==t || (active && abs(int(j)-int(t))>life))continue;
            uint slot=j%p.span.w;
            Camera c=p.cameras[slot];
            float3 v=x-c.eye.xyz+(moving ? p.offsets[slot].xyz-origin : float3(0.f));
            float2 uv=path_project(c,v,sz);
            int2 pos=int2(floor((uv+.5f)*.5f))*2;
            if(any(pos<0) || any(pos>=int2(sz)))continue;
            PathPacket q=ring[stride*slot+uint(pos.y)*sz.x+uint(pos.x)];
            if(q.geometry.w!= -2.h || !same_surface(q,center))continue;
            if(active && dot(gn,float3(q.geometry.xyz))<.99f)continue;
            float expected=length(v);
            float delta=abs(float(q.surface.w)-expected)/max(expected,1.e-6f);
            float w=1.f-smoothstep(.002f,.014f,delta);
            a+=w*float3(q.surface.xyz);alb+=w*float3(q.albedo.xyz);
            normal+=w*float3(q.normal.xyz);sum_a+=w;
            if(directional){
                float3 incoming=ray_dir(c,float(pos.x)+1.f,float(pos.y)+1.f,sz.x,sz.y);
                float3 gap=r-reflect(incoming,float3(q.geometry.xyz));
                w/=1.f+dot(gap,gap)/(4.f*alpha*alpha);
            }
            b+=w*float3(q.secondary.xyz);
            sum_b+=w;
        }
        return PathEstimate{half4(half3(clamp(a/sum_a+b/sum_b,0.f,65000.f)),1.h),
                 half4(half3(alb/sum_a),1.h),half4(half3(normal/sum_a),history_code(p,life,sum_a))};
    }
    for(uint j=p.span.x;life>0u && j<p.span.y;j++){
        if(local)break;
        if(j==t || (active && abs(int(j)-int(t))>life))continue;
        bool distant=abs(int(j)-int(t))>10;
        // No far endpoint borrowing at a mixed cell. Keep curved lobes
        // local in the rate tests and allow the broad footprint to integrate.
        if(distant && (abs(center.geometry.w)<1.h || follow || split ||
            (p.post.size.w>=66u && p.post.size.w<=70u && p.post.size.w!=69u && abs(center.geometry.w)<2.h)))continue;
        uint slot=j%p.span.w;
        device const PathPacket *buf=ring+stride*slot;
        Camera c=p.cameras[slot];
        float3 v=x-c.eye.xyz+(moving ? p.offsets[slot].xyz-origin : float3(0.f));
        float expected=length(v);
        float2 where=path_project(c,v,sz);
        int2 corner=int2(floor(where));
        float2 f=fract(where);
        if(p.post.flags.x&2u)f=round(f);
        if(all(corner>=0)&&all(corner+1<int2(sz))){
            for(uint k=0;k<taps;k++){
                uint2 uv=taps==1u?uint2(f):uint2(k&1u,k>>1u);
                uint2 pos=uint2(corner)+uv;
                PathPacket q=choose_sheet(buf,pos.y*sz.x+pos.x,n,layered&&!distant,center,tails[j%21u],sparse);
                if(alternating(p.post.size.w) && q.normal.w< -2.h){
                    // Choose the closest of four sites on the populated diagonal.
                    if(q.normal.w== -5.h){
                        pos&=~1u;
                    }else if(p.post.size.w>=34u && p.post.size.w<=38u){
                        uint turn=(1u+3u*j)&3u;
                        pos=(pos&~1u)+uint2(turn&1u,turn>>1u);
                    }else{
                        float2 r=where-float2(pos);
                        int2 shift=abs(r.x)>abs(r.y)?int2(r.x<0.f?-1:1,0):int2(0,r.y<0.f?-1:1);
                        pos=uint2(clamp(int2(pos)+shift,0,int2(sz)-1));
                    }
                    q=choose_sheet(buf,pos.y*sz.x+pos.x,n,layered&&!distant,center,tails[j%21u],sparse);
                }
                if(!same_surface(q,center) || (distant && abs(q.geometry.w)<1.h))continue;
                if(active && dot(gn,float3(q.geometry.xyz))<.99f)continue;
                float delta=abs(float(q.surface.w)-expected)/max(expected,1.e-6f);
                float weight=tap_weight(f,uv)*(1.f-smoothstep(.002f,.014f,delta));
                a+=weight*float3(q.surface.xyz);
                if(!follow){
                    alb+=weight*float3(q.albedo.xyz);
                    normal+=weight*float3(q.normal.xyz);
                }
                sum_a+=weight;
                if(!split&&!fresh){
                    float glossy=weight;
                    if(directional && weight>0.f){
                        float2 sample_pos=float2(pos)+(abs(q.geometry.w)>1.h?1.f:.5f);
                        float3 incoming=ray_dir(c,sample_pos.x,sample_pos.y,sz.x,sz.y);
                        float3 diff=reflect(d,gn)-reflect(incoming,float3(q.geometry.xyz));
                        float alpha=max(float(center.normal.w)*float(center.normal.w),.015f);
                        float width=(p.post.flags.x&131072u)?4.f:2.f;
                        glossy/=1.f+dot(diff,diff)/(width*width*alpha*alpha);
                    }
                    b+=glossy*float3(q.secondary.xyz);sum_b+=glossy;
                }
            }
        }
        if(!split)continue;
        float3 virtual_ray=y-c.eye.xyz;
        float projected=length(virtual_ray);
        float denom=dot(gn,virtual_ray);
        if(abs(denom)<1.e-6f)continue;
        float fraction=dot(gn,v)/denom;
        if(fraction<=0.f||fraction>1.f)continue;
        float target=projected*fraction;
        where=path_project(c,virtual_ray,sz);
        corner=int2(floor(where));
        f=fract(where);
        if(p.post.flags.x&2u)f=round(f);
        if(any(corner<0)||any(corner+1>=int2(sz)))continue;
        for(uint k=0;k<taps;k++){
            uint2 uv=taps==1u?uint2(f):uint2(k&1u,k>>1u);
            uint2 pos=uint2(corner)+uv;
            PathPacket q=choose_sheet(buf,pos.y*sz.x+pos.x,n,layered&&!distant,center,tails[j%21u],sparse);
            if(!same_surface(q,center) || (distant && abs(q.geometry.w)<1.h))continue;
                if(active && dot(gn,float3(q.geometry.xyz))<.99f)continue;
            float delta=abs(float(q.surface.w)-target)/max(target,1.e-6f);
            float agreement=dot(float3(q.geometry.xyz),gn);
            float weight=tap_weight(f,uv)*(1.f-smoothstep(.003f,.018f,delta));
            weight*=smoothstep(.99f,.9997f,agreement);
            if(!transmitted){
                float gap=abs(float(q.secondary.w)-projected)/max(projected,1.e-6f);
                weight*=1.f-smoothstep(.015f,.12f,gap);
            }
            if(follow){
                if(q.normal.w>=0.h)continue;
                if(match_endpoint){
                    if(float(q.secondary.w)<=float(q.surface.w))continue;
                    bool strict=(p.post.flags.x&1048576u)!=0u;
                    float3 delta_alb=float3(q.albedo.xyz)-float3(center.albedo.xyz);
                    float3 delta_norm=float3(q.normal.xyz)-float3(center.normal.xyz);
                    float3 delta_geo=float3(q.geometry.xyz)-gn;
                    float rel=abs(float(q.secondary.w)-projected)/max(projected,1.e-6f);
                    float residual=dot(delta_geo,delta_geo)*1024.f+dot(delta_norm,delta_norm)
                                  +dot(delta_alb,delta_alb)+rel*rel*100.f;
                    weight*=1.f-smoothstep(.0001f,strict?.003f:.04f,residual);
                }
                alb+=weight*float3(q.albedo.xyz);
                normal+=weight*float3(q.normal.xyz);
            }
            float3 suffix=float3(q.secondary.xyz);
            if(follow && (p.post.flags.x&268435456u)){
                // The guide includes throughput along the shiny chain.
                // Remodulate only for small, well-conditioned reflectance
                // differences between samples of the same terminal surface.
                float3 from=float3(q.albedo.xyz),to=float3(center.albedo.xyz);
                float3 ratio=clamp((to+.03f)/(from+.03f),.66f,1.5f);
                float3 trust=smoothstep(.025f,.20f,min(from,to));
                suffix*=mix(float3(1.f),ratio,trust);
            }
            b+=weight*suffix;
            sum_b+=weight;
        }
    }
    PathEstimate e;
    e.rgb=half4(half3(clamp(a/sum_a+b/sum_b,0.f,65000.f)),1.h);
    float guide_mass=follow?sum_b:sum_a;
    e.albedo=half4(half3(alb/guide_mass),1.h);
    e.normal=half4(half3(normal/guide_mass),history_code(p,life,max(sum_a,sum_b)));
    // The two representatives in a mixed half pixel have unequal mass.
    // Weigh their estimates after time integration, before the denoiser.
    if(p.post.flags.x&1024u){
        half scale=min(1.h,abs(center.geometry.w));
        e.rgb.xyz*=scale;
        e.albedo.xyz*=scale;
        e.normal.xyz*=scale;
    }
    return e;
}
kernel void integrate_paths(constant Batch &p [[buffer(0)]],
        device const PathPacket *ring [[buffer(1)]],
        device PathEstimate *out [[buffer(2)]],
        device const uint *t0 [[buffer(3)]],
        device const uint *t1 [[buffer(4)]],
        device const uint *t2 [[buffer(5)]],
        device const uint *t3 [[buffer(6)]],
        device const uint *t4 [[buffer(7)]],
        device const uint *t5 [[buffer(8)]],
        device const uint *t6 [[buffer(9)]],
        device const uint *t7 [[buffer(10)]],
        device const uint *t8 [[buffer(11)]],
        device const uint *t9 [[buffer(12)]],
        device const uint *t10 [[buffer(13)]],
        device const uint *t11 [[buffer(14)]],
        device const uint *t12 [[buffer(15)]],
        device const uint *t13 [[buffer(16)]],
        device const uint *t14 [[buffer(17)]],
        device const uint *t15 [[buffer(18)]],
        device const uint *t16 [[buffer(19)]],
        device const uint *t17 [[buffer(20)]],
        device const uint *t18 [[buffer(21)]],
        device const uint *t19 [[buffer(22)]],
        device const uint *t20 [[buffer(23)]],
        uint2 xy [[thread_position_in_grid]]){
    // Two-by-two interleaving would leave most SIMD lanes masked on
    // one-site surfaces. Each 8x8 workgroup now owns a common stratum.
    if(p.post.size.w>=71u){
        xy=(xy&~15u)+2u*(xy&7u)+((xy>>3u)&1u);
    }
    uint2 sz=p.post.size.xy*2u;
    uint n=sz.x*sz.y,i=xy.y*sz.x+xy.x;
    ExtraPlanes tails={t0,t1,t2,t3,t4,t5,t6,t7,t8,t9,t10,t11,t12,t13,t14,t15,t16,t17,t18,t19,t20};
    uint stride=(p.post.flags.x&33554432u)?n:2u*n;
    if(alternating(p.post.size.w) && ring[(p.span.z%p.span.w)*stride+i].normal.w< -2.h){
        PathEstimate skip={half4(0,0,0,-1),half4(0),half4(0)};
        out[i]=skip;
        return;
    }
    if(p.post.size.w>=20u && p.post.size.w<=27u){
        PathPacket central=ring[(p.span.z%p.span.w)*stride+i];
        if(central.normal.w== -4.h){
            PathEstimate native={central.surface,central.albedo,central.normal};
            out[i]=native;
            return;
        }
    }
    PathEstimate e=gather_sheet(p,ring,xy,0u,tails);
    bool audit=p.post.size.w==1u && all(((xy/2u)&7u)==uint2(3u,5u));
    uint obs=(xy.y/16u)*(sz.x/16u)+xy.x/16u;
    uint d=n+obs*12u+((xy.x&1u)+2u*(xy.y&1u))*3u;
    if(audit){
        out[d]=e;
        out[d].rgb.w=abs(ring[(p.span.z%p.span.w)*stride+i].geometry.w);
        PathEstimate empty={half4(0),half4(0),half4(0)};
        out[d+1u]=out[d+2u]=empty;
    }
    if((p.post.flags.x&8192u) && abs(ring[(p.span.z%p.span.w)*stride+i].geometry.w)<1.h){
        PathEstimate b=gather_sheet(p,ring,xy,1u,tails);
        if(audit){
            out[d+1u]=b;
            out[d+1u].rgb.w=abs(complement(ring+(p.span.z%p.span.w)*stride,tails[p.span.z%21u],i,n,true,1u).geometry.w);
        }
        e.rgb.xyz+=b.rgb.xyz;
        e.albedo.xyz+=b.albedo.xyz;
        e.normal.xyz+=b.normal.xyz;
        if((p.post.flags.x&134217728u) && (tails[p.span.z%21u][i]>>31u)){
            PathEstimate c=gather_sheet(p,ring,xy,2u,tails);
        if(audit){
            out[d+2u]=c;
            out[d+2u].rgb.w=abs(complement(ring+(p.span.z%p.span.w)*stride,tails[p.span.z%21u],i,n,true,2u).geometry.w);
        }
            e.rgb.xyz+=c.rgb.xyz;
            e.albedo.xyz+=c.albedo.xyz;
            e.normal.xyz+=c.normal.xyz;
        }
    }
    out[i]=e;
}

// Blackman-Harris sensor. The slightly narrower support accounts for
// subpixel interpolation in time. The one-frame control has no resampling.
inline float film_weight(float x,float width){
    if(abs(x)>=.5f*width)return 0.f;
    float u=6.28318530718f*(x/width+.5f);
    return max(0.f,.35875f-.48829f*cos(u)+.14128f*cos(2.f*u)-.01168f*cos(3.f*u));
}
kernel void develop_film(constant Batch &p [[buffer(0)]],
        device const PathEstimate *image [[buffer(1)]],
        device float4 *rgb [[buffer(2)]], device float4 *alb [[buffer(3)]],
        device float4 *nrm [[buffer(4)]],uint2 xy [[thread_position_in_grid]]) {
    uint2 sz=p.post.size.xy;
    uint i=xy.y*sz.x+xy.x;
    float3 c=0.f,a=0.f,n=0.f;
    float mass=0.f;
    if(p.post.flags.x&512u) {
        uint k=p.post.flags.z;
        uint2 sub=2u*xy+uint2(k&1u,k>>1u);
        PathEstimate e=image[sub.y*sz.x*2u+sub.x];
        rgb[i]=float4(float3(e.rgb.xyz),0.f);
        alb[i]=float4(e.albedo);
        nrm[i]=float4(e.normal);
        return;
    }
    float width=p.post.flags.y>0?2.72f:3.f;
    // Keep neighbouring pixels independent at the NN input. Correlated
    // path noise otherwise looks like real high-frequency image detail.
    if(p.post.flags.x&4u)width=1.5f;
    if(alternating(p.post.size.w)){
        for(uint q=0;q<4u;q++){
            uint2 ij=xy*2u+uint2(q&1u,q>>1u);
            PathEstimate px=image[ij.y*sz.x*2u+ij.x];
            if(px.rgb.w<0.h)continue;
            c+=float3(px.rgb.xyz);a+=float3(px.albedo.xyz);n+=float3(px.normal.xyz);
            mass+=1.f;
        }
        rgb[i]=float4(c/mass,0.f);
        alb[i]=float4(a/mass,1.f);
        nrm[i]=float4(n/mass,0.f);
        return;
    }
    float w[6];
    for(int u=0;u<6;u++)w[u]=film_weight(.5f*(float(u)-2.5f),width);
    for(int v=0;v<6;v++)for(int u=0;u<6;u++){
        int2 ij=clamp(int2(xy)*2+int2(u,v)-2,0,int2(sz)*2-1);
        PathEstimate px=image[uint(ij.y)*sz.x*2u+uint(ij.x)];
        float weight=w[u]*w[v];
        c+=weight*float3(px.rgb.xyz);
        a+=weight*float3(px.albedo.xyz);
        n+=weight*float3(px.normal.xyz);
        mass+=weight;
    }
    rgb[i]=float4(c/mass,0.f);
    alb[i]=float4(a/mass,1.f);
    nrm[i]=float4(n/mass,0.f);
}
kernel void output_film(constant Batch &p [[buffer(0)]],device const packed_float3 *film [[buffer(1)]],
        device const packed_float3 *lut [[buffer(2)]],device uchar4 *rgba [[buffer(3)]],
        uint2 xy [[thread_position_in_grid]]){
    uint i=xy.y*p.post.size.x+xy.x;
    float3 hdr=p.post.flags.w!=0u?((device const float4*)film)[i].xyz:float3(film[i]);
    if(p.post.flags.x&512u) {
        float3 sum=0.f;
        float mass=0.f;
        uint2 size=p.post.size.xy;
        for(int v=0;v<6;v++)for(int u=0;u<6;u++){
            uint2 ij=uint2(clamp(int2(xy)*2+int2(u,v)-2,0,int2(size)*2-1));
            uint k=(ij.x&1u)+2u*(ij.y&1u);
            float w=film_weight(.5f*(float(u)-2.5f),3.f)*film_weight(.5f*(float(v)-2.5f),3.f);
            sum+=w*float3(film[(k*size.y+ij.y/2u)*size.x+ij.x/2u]);
            mass+=w;
        }
        hdr=sum/mass;
    }else if(p.post.flags.x&8u){
        // Add the remaining footprint after the NN has seen independent
        // Monte Carlo residuals, still before the display transform.
        float3 sum=0.f;
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
            int2 ij=clamp(int2(xy)+int2(x,y),0,int2(p.post.size.xy)-1);
            sum+=float3(film[uint(ij.y)*p.post.size.x+uint(ij.x)])*
                 ((x==0?.88f:.06f)*(y==0?.88f:.06f));
        }
        hdr=sum;
    }
    // Inspect the exponent bits before tonemapping, including when the
    // compiler has enabled fast math. Alpha is tested before output.
    if(p.post.size.w>=71u && any((as_type<uint3>(hdr)&0x7f800000u)==0x7f800000u)){
        rgba[i]=uchar4(0);return;
    }
    float3 color=display_rgb(lut,p.post,hdr);
    rgba[i]=uchar4(uchar3(clamp(color*255.f+.5f,0.f,255.f)),255);
}
