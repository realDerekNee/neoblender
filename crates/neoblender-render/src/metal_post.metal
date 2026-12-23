#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Port of temporal.rs and tonemap.rs (same nine-neighbor clamp, exact shared
// AgX LUT). Use safe math: this is a display filter, not a new light estimator.
struct Camera { float4 eye, fwd, right, up; };
struct PostParams {
    Camera current, previous;
    uint4 size; // w, h, AgX table size, previous frame valid
    uint4 flags; // same camera, temporal enabled, bypass NN, dump display stages
    float4 gamut[3];
    float4 logs;
    float4 display; // exposure gain, display mode, vignette amount, reserved
};
inline float3 ray_dir(Camera c, float x,float y,float w,float h) {
    float sx=(2.f*x/w-1.f)*c.right.w,sy=(1.f-2.f*y/h)*c.up.w;
    float3 d=c.fwd.xyz+c.right.xyz*sx+c.up.xyz*sy;
    return d*(1.f/max(sqrt(dot(d,d)),1e-20f));
}
inline float3 sample_lut(device const packed_float3 *lut,uint n,uint3 p) {
    return float3(lut[(p.x*n+p.y)*n+p.z]);
}
inline float3 display_rgb(device const packed_float3 *lut,constant PostParams &P,float3 c) {
    c=select(float3(0),max(c*P.display.x,0.f),isfinite(c));
    if (P.display.y==1.f) {
        // Same Khronos PBR Neutral curve and sRGB encoding as tonemap.rs.
        float m=min(c.x,min(c.y,c.z));
        c-=(m<0.08f ? m-6.25f*m*m : 0.04f);
        float p=max(c.x,max(c.y,c.z));
        if (p>=0.76f) {
            float np=1.f-0.24f*0.24f/(p+0.24f-0.76f);
            float g=1.f-1.f/(0.15f*(p-np)+1.f);
            c=(c*np/p)*(1.f-g)+np*g;
        }
        c=clamp(c,0.f,1.f);
        return select(1.055f*pow(c,float3(1.f/2.4f))-0.055f,12.92f*c,c<=0.0031308f);
    }
    float3 e=float3(dot(P.gamut[0].xyz,c),dot(P.gamut[1].xyz,c),dot(P.gamut[2].xyz,c));
    float3 x=clamp((log2(max(e,exp2(P.logs.x)))-P.logs.x)/(P.logs.y-P.logs.x),0.f,1.f)*float(P.size.z-1u);
    uint3 i=min(uint3(x),P.size.z-2u);float3 f=x-float3(i);
    float r=f.x,g=f.y,b=f.z;float4 w;uint3 a,z;
    if(r>=g) {
        if(g>=b){w=float4(1.f-r,r-g,g-b,b);a=uint3(1,0,0);z=uint3(1,1,0);}
        else if(r>=b){w=float4(1.f-r,r-b,b-g,g);a=uint3(1,0,0);z=uint3(1,0,1);}
        else{w=float4(1.f-b,b-r,r-g,g);a=uint3(0,0,1);z=uint3(1,0,1);}
    }else if(b>g){w=float4(1.f-b,b-g,g-r,r);a=uint3(0,0,1);z=uint3(0,1,1);}
    else if(b>r){w=float4(1.f-g,g-b,b-r,r);a=uint3(0,1,0);z=uint3(0,1,1);}
    else{w=float4(1.f-g,g-r,r-b,b);a=uint3(0,1,0);z=uint3(1,1,0);}
    float3 v=clamp(w.x*sample_lut(lut,P.size.z,i)+w.y*sample_lut(lut,P.size.z,i+a)+w.z*sample_lut(lut,P.size.z,i+z)+w.w*sample_lut(lut,P.size.z,i+1u),0.f,1.f);
    if (P.display.y==2.f) {
        v=pow(v,float3(1.35f));
        float luma=dot(v,float3(0.2126f,0.7152f,0.0722f));
        v=clamp(luma+1.4f*(v-luma),0.f,1.f);
    }
    return select(1.055f*v-.055f,12.92f*pow(v,float3(2.4f)),v<=.09047385f);
}
// Match temporal.rs before both the viewport and tap-set tests. In particular,
// lateral motion must not lose history to a slightly negative row-zero offset.
inline float reprojected_center(float projected, uint extent) {
    float p = projected - .5f, center = round(p);
    return abs(p - center) <= min(8.f * 0x1p-23f * float(extent), .001f) ? center : p;
}
// Catmull-Rom (4x4) resampling of the reprojected history, clamped to the four nearest texels so it
// cannot overshoot. Repeated bilinear resampling under a moving camera low-passes the history a little
// more every frame (soft glass edges, smeared refracted texture); this kernel keeps it sharp.
inline float cr_w(float t,int k) {
    float t2=t*t,t3=t2*t;
    if(k==0)return -.5f*t3+t2-.5f*t;
    if(k==1)return 1.5f*t3-2.5f*t2+1.f;
    if(k==2)return -1.5f*t3+2.f*t2+.5f*t;
    return .5f*t3-.5f*t2;
}
inline float3 history_cr(device const packed_float3 *prev,uint w,uint h,float fx,float fy) {
    int ix0=int(floor(fx)),iy0=int(floor(fy));
    float tx=fx-float(ix0),ty=fy-float(iy0);
    float3 acc=0.f,lo=float3(INFINITY),hi=float3(-INFINITY);
    for(int j=0;j<4;j++) {
        int yy=clamp(iy0-1+j,0,int(h)-1);
        float3 row=0.f;
        for(int k=0;k<4;k++) {
            int xx=clamp(ix0-1+k,0,int(w)-1);
            float3 v=float3(prev[uint(yy)*w+uint(xx)]);
            row+=v*cr_w(tx,k);
            if(j==1||j==2) if(k==1||k==2) {lo=min(lo,v);hi=max(hi,v);}
        }
        acc+=row*cr_w(ty,j);
    }
    return clamp(acc,lo,hi);
}
// Match temporal.rs. A narrow ridge can legitimately lie outside mean +/- sigma.
// The other pixels must show detail: an isolated impulse reaches the statistical
// limit of sqrt(count - 1) sigma, giving zero support even at image borders.
inline float detail_energy(float3 v) {
    v = abs(v);
    return .25f * (v.x + 2.f * v.y + v.z);
}
inline float3 blend_history(float3 cur, float3 hist, float3 m1, float3 m2, float count, float weight) {
    float inv_c = 1.f / count;
    float3 mean = m1 * inv_c, sigma = sqrt(max(m2 * inv_c - mean * mean, 0.f));
    float spread = detail_energy(sigma), offset = detail_energy(cur - mean);
    float limit = (count - 1.f) * spread * spread;
    float support = clamp(2.f * (limit - offset * offset) / max(limit, 1e-12f), 0.f, 1.f);
    float contrast = spread / (detail_energy(mean) + .04f);
    support *= clamp((contrast - .08f) * 18.f, 0.f, 1.f);
    float inv_spread = 1.f / (spread + .004f);
    float excursion = detail_energy(cur - hist) * inv_spread;
    float peak_support = support * (1.f - .3f * clamp((excursion - .3f) * 1.5f, 0.f, 1.f));
    float3 margin = sigma + .02f * abs(mean) + .004f;
    float3 peak = mean + peak_support * (cur - mean);
    float3 clipped = clamp(hist, max(min(mean - margin, peak), 0.f), max(mean + margin, peak));
    // Residual motion after reprojection also catches highlights moving across
    // stationary surfaces. Use a common RGB gate to avoid colored fringes.
    float residual = detail_energy(cur - clipped);
    float mismatch = residual / (detail_energy(cur) + detail_energy(clipped) + .04f);
    float motion = clamp((mismatch - .04f) * 12.5f, 0.f, 1.f);
    // Retain temporal averaging for jitter small relative to the local spread.
    float trough = clamp((detail_energy(mean) - detail_energy(cur)) * inv_spread, 0.f, 1.f);
    float separation = clamp((residual * inv_spread - .45f + .14f * trough) * .9f, 0.f, 1.f);
    weight *= 1.f - support * motion * separation;
    float3 relative = abs(cur - clipped) / (abs(cur) + abs(clipped) + .04f);
    float3 reaction = clamp((relative - .12f) * 2.5f, 0.f, 1.f);
    float3 hw = weight * (1.f - .82f * reaction);
    // Normalize the weights in locally compressed luminance. This
    // bounds the influence of a glint sliding over a dark background.
    float a = detail_energy(cur), b = detail_energy(clipped);
    float gate = clamp((abs(a - b) / (max(a, b) + .02f) - .12f) * 2.f, 0.f, 1.f);
    float3 balanced = hw * (a + .04f) / (mix(float3(b), float3(a), hw) + .04f);
    hw = mix(hw, balanced, .78f * gate);
    return clipped * hw + cur * (1.f - hw);
}

// Spatial neighbors and a consistent reprojected sample both support a
// highlight. A disocclusion has only the spatial evidence. Keep the RGB
// ratios intact and decline to limit a peak at an incomplete border.
inline float3 resolve_peak(float3 cur, float3 hist, bool valid, float3 m1, float3 m2,
                           float count, float top, float weight) {
    float3 result = cur;
    if (valid) {
        float a = detail_energy(cur);
        float agreement = clamp(1.f - 6.f * detail_energy(cur - hist) / (a + .004f), 0.f, 1.f);
        top = max(top, agreement * a);
        result = blend_history(cur, hist, m1, m2, count, weight);
    }
    float lum = detail_energy(result);
    float cap = 1.04f * top + .008f;
    float shrink = clamp(.75f * (lum - cap) / (lum + .004f), 0.f, .24f);
    return result * (1.f - (count == 9.f ? shrink : 0.f));
}

kernel void post_frame(constant PostParams &P [[buffer(0)]],
    device const packed_float3 *curr [[buffer(1)]],device const packed_float3 *alb [[buffer(2)]],
    device const packed_float3 *nrm [[buffer(3)]],device const float *dep [[buffer(4)]],
    device const packed_float3 *prev [[buffer(5)]],device const packed_float3 *pa [[buffer(6)]],
    device const packed_float3 *pn [[buffer(7)]],device const float *pd [[buffer(8)]],
    device const packed_float3 *lut [[buffer(9)]],device packed_float3 *out [[buffer(10)]],
    device uchar4 *rgba [[buffer(11)]],uint i [[thread_position_in_grid]]) {
    uint w=P.size.x,h=P.size.y;if(i>=w*h)return;
    uint x=i%w,y=i/w;float3 cur=float3(curr[i]),hist=cur;bool valid=false;
    if(P.size.w!=0u && P.flags.y!=0u) {
        float d=dep[i];bool sky=!isfinite(d)||d>60000.f;
        if(P.flags.x!=0u) {
            if(x+1u<w&&y+1u<h) {
                float p=pd[i];bool psky=!isfinite(p)||p>60000.f;
                if(sky&&psky)valid=true;
                else if(!sky&&!psky) {
                    float3 delta=abs(float3(alb[i])-float3(pa[i]));
                    valid=abs(d-p)<=.06f*d+.04f && dot(float3(nrm[i]),float3(pn[i]))>.88f && delta.x+delta.y+delta.z<.25f;
                }
                if(valid)hist=float3(prev[i]);
            }
        }else {
            float3 dir=ray_dir(P.current,float(x)+.5f,float(y)+.5f,float(w),float(h));
            float3 pw=P.current.eye.xyz+dir*d;
            float3 rel=sky?dir:(pw-P.previous.eye.xyz);
            float z=dot(rel,P.previous.fwd.xyz);
            if(z>1e-5f) {
                float pu=(dot(rel,P.previous.right.xyz)/z/P.previous.right.w*.5f+.5f)*float(w);
                float pv=(.5f-dot(rel,P.previous.up.xyz)/z/P.previous.up.w*.5f)*float(h);
                float fx=reprojected_center(pu,w),fy=reprojected_center(pv,h);
                if(fx>=0.f&&fy>=0.f&&fx<=float(w)-1.001f&&fy<=float(h)-1.001f) {
                    uint ix=min(uint(pu),w-1u),iy=min(uint(pv),h-1u),pi=iy*w+ix;
                    float p=pd[pi];bool psky=!isfinite(p)||p>60000.f;
                    if(sky&&psky)valid=true;
                    else if(!sky&&!psky) {
                        float3 pdir=ray_dir(P.previous,float(ix)+.5f,float(iy)+.5f,float(w),float(h));
                        float3 delta=abs(float3(alb[i])-float3(pa[pi]));
                        float3 dp=pw-(P.previous.eye.xyz+pdir*p);
                        float tol=.06f*d+.04f;
                        valid=dot(dp,dp)<=tol*tol&&dot(float3(nrm[i]),float3(pn[pi]))>.88f&&delta.x+delta.y+delta.z<.25f;
                    }
                    if(valid) hist=history_cr(prev,w,h,fx,fy);
                }
            }
        }
        float3 m1 = 0.f, m2 = 0.f;
        float cnt = 0.f, top = 0.f;
        for (uint yy = y > 0u ? y-1u : 0u; yy <= min(y+1u,h-1u); yy++) {
            for (uint xx = x > 0u ? x-1u : 0u; xx <= min(x+1u,w-1u); xx++) {
                float3 c = float3(curr[yy*w+xx]);
                m1 += c;
                m2 += c*c;
                cnt += 1.f;
                if (xx != x || yy != y) top = max(top, detail_energy(c));
            }
        }
        float hw = (P.logs.w > 0.f) ? P.logs.w : .75f;
        cur = resolve_peak(cur, hist, valid, m1, m2, cnt, top, hw);
    }
    out[i]=packed_float3(cur);
    float3 c=clamp(display_rgb(lut,P,cur)*255.f+.5f,0.f,255.f);
    if (P.display.z>0.f) {
        // Match look.rs: apply the lens to the quantized display image.
        float2 v=(2.f*float2(x,y)+1.f-float2(w,h))/length(float2(w,h));
        float t=rsqrt(1.f-.55f*min(1.f,P.display.z))-1.f;
        float inv=1.f/(1.f+t*dot(v,v));
        float3 s=floor(c)/255.f;
        float3 lin=select(pow((s+.055f)/1.055f,float3(2.4f)),s/12.92f,s<=.04045f);
        lin*=inv*inv;
        c=clamp(255.f*select(1.055f*pow(lin,float3(1.f/2.4f))-.055f,12.92f*lin,lin<=.0031308f)+.5f,0.f,255.f);
    }
    rgba[i]=uchar4(uchar3(c),255);
}

inline float3 load_curr_gpu(constant PostParams &P, device const packed_float3 *curr_nn,
                            device const float4 *acc_c, device const float4 *acc_a, uint idx) {
    if (P.flags.z == 0u) return float3(curr_nn[idx]);
    float inv = P.logs.z;
    float k = (inv > 0.f) ? inv : (1.f / max(acc_a[idx].w, 1.f));
    return acc_c[idx].xyz * k;
}

// Zero-copy GPU postprocess: reads metal_nn output + raw tracer accumulators directly,
// updates ping-pong history buffers on GPU, and writes display RGBA8 only.
kernel void post_frame_gpu(constant PostParams &P [[buffer(0)]],
    device const packed_float3 *curr_nn [[buffer(1)]],
    device const float4 *acc_c [[buffer(2)]],
    device const float4 *acc_a [[buffer(3)]],
    device const float4 *acc_n [[buffer(4)]],
    device const packed_float3 *prev [[buffer(5)]],
    device const packed_float3 *pa [[buffer(6)]],
    device const packed_float3 *pn [[buffer(7)]],
    device const float *pd [[buffer(8)]],
    device const packed_float3 *lut [[buffer(9)]],
    device packed_float3 *out_c [[buffer(10)]],
    device packed_float3 *out_a [[buffer(11)]],
    device packed_float3 *out_n [[buffer(12)]],
    device float *out_d [[buffer(13)]],
    device uchar4 *rgba [[buffer(14)]],
    uint i [[thread_position_in_grid]]) {
    uint w=P.size.x,h=P.size.y;if(i>=w*h)return;
    uint x=i%w,y=i/w;
    float inv=P.logs.z;
    float k=(inv>0.f)?inv:(1.f/max(acc_a[i].w,1.f));
    float3 alb_i=acc_a[i].xyz*k;
    float4 an_i=acc_n[i];
    float3 nv=an_i.xyz*k;
    float nl=sqrt(dot(nv,nv));
    float3 nrm_i=(nl>1e-6f)?(nv/nl):float3(0.f);
    float d=an_i.w*k;
    float3 cur=load_curr_gpu(P,curr_nn,acc_c,acc_a,i),hist=cur;
    if (P.flags.w != 0u) {
        rgba[w*h+i]=uchar4(uchar3(clamp(display_rgb(lut,P,acc_c[i].xyz*k)*255.f+.5f,0.f,255.f)),255);
        rgba[2u*w*h+i]=uchar4(uchar3(clamp(display_rgb(lut,P,cur)*255.f+.5f,0.f,255.f)),255);
    }
    bool valid=false;
    if(P.size.w!=0u && P.flags.y!=0u) {
        bool sky=!isfinite(d)||d>60000.f;
        if(P.flags.x!=0u) {
            if(x+1u<w&&y+1u<h) {
                float p=pd[i];bool psky=!isfinite(p)||p>60000.f;
                if(sky&&psky)valid=true;
                else if(!sky&&!psky) {
                    float3 delta=abs(alb_i-float3(pa[i]));
                    valid=abs(d-p)<=.06f*d+.04f && dot(nrm_i,float3(pn[i]))>.88f && delta.x+delta.y+delta.z<.25f;
                }
                if(valid)hist=float3(prev[i]);
            }
        }else {
            float3 dir=ray_dir(P.current,float(x)+.5f,float(y)+.5f,float(w),float(h));
            float3 pw=P.current.eye.xyz+dir*d;
            float3 rel=sky?dir:(pw-P.previous.eye.xyz);
            float z=dot(rel,P.previous.fwd.xyz);
            if(z>1e-5f) {
                float pu=(dot(rel,P.previous.right.xyz)/z/P.previous.right.w*.5f+.5f)*float(w);
                float pv=(.5f-dot(rel,P.previous.up.xyz)/z/P.previous.up.w*.5f)*float(h);
                float fx=reprojected_center(pu,w),fy=reprojected_center(pv,h);
                if(fx>=0.f&&fy>=0.f&&fx<=float(w)-1.001f&&fy<=float(h)-1.001f) {
                    uint ix=min(uint(pu),w-1u),iy=min(uint(pv),h-1u),pi=iy*w+ix;
                    float p=pd[pi];bool psky=!isfinite(p)||p>60000.f;
                    if(sky&&psky)valid=true;
                    else if(!sky&&!psky) {
                        float3 pdir=ray_dir(P.previous,float(ix)+.5f,float(iy)+.5f,float(w),float(h));
                        float3 delta=abs(alb_i-float3(pa[pi]));
                        float3 dp=pw-(P.previous.eye.xyz+pdir*p);
                        float tol=.06f*d+.04f;
                        valid=dot(dp,dp)<=tol*tol&&dot(nrm_i,float3(pn[pi]))>.88f&&delta.x+delta.y+delta.z<.25f;
                    }
                    if(valid) hist=history_cr(prev,w,h,fx,fy);
                }
            }
        }
        float3 m1 = 0.f, m2 = 0.f;
        float cnt = 0.f, top = 0.f;
        for (uint yy = y > 0u ? y-1u : 0u; yy <= min(y+1u,h-1u); yy++) {
            for (uint xx = x > 0u ? x-1u : 0u; xx <= min(x+1u,w-1u); xx++) {
                float3 c = load_curr_gpu(P,curr_nn,acc_c,acc_a,yy*w+xx);
                m1 += c;
                m2 += c*c;
                cnt += 1.f;
                if (xx != x || yy != y) top = max(top, detail_energy(c));
            }
        }
        float hw = (P.logs.w > 0.f) ? P.logs.w : .75f;
        cur = resolve_peak(cur, hist, valid, m1, m2, cnt, top, hw);
    }
    out_c[i]=packed_float3(cur);
    out_a[i]=packed_float3(alb_i);
    out_n[i]=packed_float3(nrm_i);
    out_d[i]=d;
    float3 c=clamp(display_rgb(lut,P,cur)*255.f+.5f,0.f,255.f);
    rgba[i]=uchar4(uchar3(c),255);
}
