from edit18 import *
# Perfect mirror hit has zero pdf, so no competing light strategy.
edit('matched','paired',{'crates/neoblender-render/src/huge/instanced.metal':
    lambda s:rep(s,'p,reflected,0.f,INFINITY,4u,0.f,false,0u);','p,reflected,0.f,INFINITY,4u,0.f,false,0u,false);')})
