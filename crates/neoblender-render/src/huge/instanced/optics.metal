// A dimensionless throughput threshold limits tree expansion only.
// Dimmer paths are still traced by the usual single-path estimator.
constant float split_weight=1.e-4f;
// This stack is private to one camera sample. Process reflection first
// so that a long chain of transmitted events doesn't fill the stack.
// At capacity we fall back to sampling the complete BSDF normally.
struct OpticalRay {
    packed_float3 p,origin,direction,weight;
    float probability,minPdf,pdf,total;
    uint receiver,group,index;
    uint4 depth;
};
struct OpticalTree {
    OpticalRay pending[12];
    // Capacity bounds live storage. Also bound total work for deep
    // nested glass, where a shallow stack could still visit a large tree.
    uint count, spawned;

    void push(float3 p,float3 ng,float3 dir,float3 weight,float probability,
              float minPdf,float pdf,float total,uint receiver,Sampler stream,uint4 depth){
        ++spawned;
        pending[count++]=OpticalRay{packed_float3(p),packed_float3(surface_offset(p,ng,dir)),
            packed_float3(dir),packed_float3(weight),probability,minPdf,pdf,total,
            receiver,stream.group,stream.sample_index,depth};
    }

    // Shared light and camera estimates are already in the film. Integrate
    // just the conditional BSDF. Return true only for a discrete split:
    // the caller must include the branch PDF in its clamp and roulette
    // probability, rather than dividing the physical flux by it.
    bool split(thread const Ctx &ctx,thread const Closure &cl,SceneAS as,
               thread const SceneBuffers &b,constant uint *net,thread Sampler &stream,
               float3 wi,float3 p,float3 ng,uint4 depth,float minPdf,float total,uint receiver,
               thread float4 &u,thread float3 &tp,thread float &scale){
        if(cl.n!=1u)return false;
        Lobe l=cl.lobes[0];
        float3 wo,f;
        uint label;
        float pdf;
        if(l.kind==K_GLASS && l.alpha==0.f && l.eta!=1.f && l.spec.x>=0.f &&
           maxc(tp)>split_weight && count<12u && spawned<256u){
            // Use both endpoints of the very same Fresnel CDF. TIR,
            // straight-through or invalid transmission leaves the draw alone.
            float4 other=u;other.w=1.f;
            if(sample_closure(ctx,cl,wi,other,p,float4(0),wo,f,pdf,label) &&
               label==L_REFRACT && pdf>0.f && pdf<1.f){
                push(p,ng,wo,tp*f,scale*pdf,minPdf,0.f,total,receiver,stream,depth+uint4(1,0,0,1));
                u.w=0.f;
                return true;
            }
        }else if(depth.x==0u && count==0u && (l.kind==K_SPEC || l.kind==K_METAL) && l.alpha>0.f && l.alpha<=.1f*.1f){
            // Use the low-roughness reflective classification from the
            // still-path reserve (GGX alpha is roughness squared). Only
            // integrate secondary directions inside the current path.
            // A narrow glossy lobe pointing into geometry can miss the
            // reflection entirely. Stratify its visible-normal distribution
            // with a nested 2x4 Sobol block. No additional primary rays,
            // light samples at this hit, or changes to the MIS density.
            float3 d=reflect(-wi,l.n);
            auto probe=intersect_scene(as,b,ray(surface_offset(p,ng,d),d,0.f,INFINITY),4u);
            if(probe.type!=intersection_type::none){
                tp*=.125f;
                scale*=.125f;
                stream.sample_index*=8u;
                --stream.group;
                for(uint j=1u;j<8u;++j){
                    Sampler angular=stream;
                    angular.sample_index+=j;
                    float4 draw=next4(angular,net);
                    if(sample_closure(ctx,cl,wi,draw,p,float4(0),wo,f,pdf,label)){
                        push(p,ng,wo,tp*(f/pdf),scale,min(minPdf,pdf),pdf,total,receiver,angular,depth+uint4(1,0,1,0));
                    }
                }
                u=next4(stream,net);
            }
        }
        return false;
    }
};
