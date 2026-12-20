// A material-only measurement, with the real instanced graph closure and layer LUT.
// The projected path begins immediately after a successful disk sample.
kernel void audit_cover(device const float *lut [[buffer(0)]],
                        device const float4 *g [[buffer(1)]],
                        device float4 *out [[buffer(2)]],
                        uint id [[thread_position_in_grid]]) {
    uint tag=id/80u;
    uint angle=id%5u;
    float mu=angle==0u?.04f:angle==1u?.12f:angle==2u?.35f:angle==3u?.70f:1.f;
    float rough_in=.10f+.25f*float((id/5u)%4u);
    float eta_in=1.15f+.25f*float((id/20u)%4u);
    float3 ng=float3(0,0,1),wi=float3(.6f,0,.8f), wo=float3(0,sqrt(max(0.f,1.f-mu*mu)),mu);
    float4 reg[28]={};
    reg[0]=1.f; reg[1]=float4(.46f,.28f,.18f,1.f); reg[3]=rough_in;
    reg[4]=tag==2u?1.f:eta_in; reg[5]=tag==3u?1.f:0.f;
    reg[6]=tag==4u?1.f:0.f; reg[7]=1.f; reg[8]=tag==5u?.4f:0.f;
    reg[9]=.27f; reg[10]=1.5f; reg[11]=1.f; reg[16]=.5f;
    reg[17]=tag==6u?float4(.9f,.7f,.8f,1.f):float4(1);
    reg[18]=tag==7u?.2f:0.f;
    if(tag==1u){reg[26]=float4(.01f,.005f,.002f,1.f);reg[27]=1.f;}
    NodePoint q={};q.n=ng;q.ng=ng;q.wi=wi;q.axis=float3(1,0,0);q.allowCaustics=1.f;
    Ctx ctx={};ctx.tab=lut;
    Aov aov={};float3 base,n,profile;float rough,ior;float4 scatter=0.f;
    Closure cl=node_surface(3u,ctx,q,g,g+12,reg,wi,0.f,false,aov,base,rough,ior,n,scatter,profile,NodeRay{});
    if(tag==1u && scatter.w>0.f){
        for(uint j=0;j<cl.n;j++){
            Lobe l=cl.lobes[j];
            if(l.kind!=K_DIFFUSE)continue;
            // PROJECTED_EXIT
            break;
        }
    }
    float4 value=eval_closure(cl,wi,wo);
    float raw=0.f, corrected=0.f, exit=0.f, pdf_change=0.f;
    for(uint j=0;j<cl.n;j++){
        Lobe l=cl.lobes[j];
        if(l.kind!=K_DIFFUSE)continue;
        float4 a=eval_lobe(l,wi,wo,false,cl.directional);
        float4 b=compensated_lobe(cl,l,wi,wo,false);
        raw=a.x; corrected=b.x; exit=exit_layer(cl,l.kind,wo); pdf_change=b.w-a.w;
    }
    float4 visible=visible_bsdf(cl,wi,wo,2u);
    float count=0.f, sample_err=0.f, pdf_err=0.f;
#if !NB_REF
    if(tag<2u){
        for(uint j=0;j<4u;j++){
            float3 direction,f;
            float pdf;
            uint label;
            float4 u=float4(j==0u?.001f:.999f,.05f+.85f*mu,.21f+.17f*float(j),.33f);
            if(!sample_closure(ctx,cl,wi,u,float3(0),float4(0),direction,f,pdf,label)) continue;
            float4 re=visible_bsdf(cl,wi,direction,14u);
            sample_err=max(sample_err,maxc(abs(f-re.xyz))/max(1.e-6f,maxc(abs(re.xyz))));
            pdf_err=max(pdf_err,abs(re.w-pdf)/max(1.e-6f,pdf));
            count+=1.f;
        }
    }
#endif
    out[4u*id+3]=float4(visible.x,count,sample_err,pdf_err);
    out[4u*id]=value;
    out[4u*id+1]=float4(raw,corrected,exit,pdf_change);
    out[4u*id+2]=float4(float(cl.n),float(cl.directional),cl.bssrdf_exit.y,cl.sw_sum);
}
