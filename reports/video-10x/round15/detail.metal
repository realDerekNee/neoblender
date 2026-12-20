    if (p.weights.w>0.f) {
        // A wider ring only protects real edges. Avoid turning a shallow
        // view-dependent depth ramp across a floor into a thick outline.
        bool guard=false;
        for (int y=-2;y<=2;y+=2) for (int x=-2;x<=2;x+=2) {
            uint j=index_clamped(int2(xy)+int2(x,y),p.size.xy);
            Surface b=depth[j];
            float3 dv=n-float3(b.normal.xyz);
            guard |= a.obj!=b.obj || dot(dv,dv)>.002f || gloss_of(b)>.12f;
        }
        if (spec>.10f || curve>.002f || (boundary && (guard || risk>.22f))) tier=0;
        else if (guard || boundary || reveal || turn>.0006f || risk>.37f) tier=1;
        else if (noisy || curve>.00015f || risk>.145f || p.size.w==0u) tier=2;
        else if (risk>.069f || curve>.00002f) tier=3;
        else return;
    } else
