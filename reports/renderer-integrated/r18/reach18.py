from edit18 import *
def reach(s):
    return rep(s,'    return factor*power/max(1.e-10f,r2+radius*area);',r'''#if NB_LAMP_RANGE
    // A ray-length ramp is monotone but can increase or decrease. Bound it
    // on the whole possible emitter footprint, not just at the centre.
    // This changes only the proposal. sample_lamp and lamp_hits both use it.
    if(l.range.y!=0.f && (kind==0u || kind==4u)){
        float distance=sqrt(r2);
        float span=.5f*length(float2(l.x.w,l.y.w));
        float lo=lamp_range(l,max(0.f,distance-span));
        float hi=lamp_range(l,distance+span);
        float bound=max(lo,hi);
        // Retain positive support for machine rounding at a smooth cutoff.
        factor*=max(bound,FLT_EPSILON);
    }
#endif
    return factor*power/max(1.e-10f,r2+radius*area);''')
edit('paired','reach',{'crates/neoblender-render/src/huge/instanced.metal':reach})
