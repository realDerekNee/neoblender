        // Near a one-sided rectangle the solid angle approaches 2*pi,
        // even though the cosine to the lamp centre goes to zero. Shift
        // the proposal to the closest part of the actual emitting face.
        // A strip subtends roughly width / distance in the middle range.
        // Draw a shifted log distance along the entire front half-line.
        if (FC_GRID) {
            float nd=dot(l.d.xyz,d);
            if (abs(nd)>0.125f) {
                float plane=dot(l.d.xyz,q)/nd;
                float3 local=d*plane-q;
                float2 span=float2(l.a.w,l.b.w);
                float2 gap=abs(float2(dot(local,l.b.xyz),dot(local,l.c.xyz)))-0.5f*span;
                float edge=length(max(gap,0.f));
                float width=min(span.x,span.y);
                float side=nd<0.f ? -1.f : 1.f;
                float2 along=side*(seg-plane);
                float near=max(min(along.x,along.y),0.f), far=max(along.x,along.y);
                if(far<=near)return false;
                if(edge<width && near<max(span.x,span.y) && width>1e-5f) {
                    float a=0.5f*width+edge;
                    float k=log((a+far)/(a+near));
                    if(k>1e-5f){
                        float z=(a+near)*exp(k*u1);
                        t=clamp(plane+side*(z-a),seg.x,seg.y);
                        inv_pdf=z*k;
                    }
                }
            }
        }
