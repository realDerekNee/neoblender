// Independent CPU acceleration structure. Count visits in an acyclic TLAS
// and per-asset BLAS. Transform the ray without normalizing local direction
// so distance comparisons stay in world-ray units.
#pragma once
static_assert(sizeof(ProjectPlacement)==64 && sizeof(Corner)==32 && sizeof(ProjectMesh)==32);
struct Box {
    float3 lo=INFINITY, hi=-INFINITY;
    void add(float3 p) {lo=mmin(lo,p); hi=mmax(hi,p);}
    void add(const Box &b){add(b.lo); add(b.hi);}
    float entry(const ray &r,float3 inv) const {
        float3 a=(lo-r.origin)*inv,b=(hi-r.origin)*inv;
        float near=mmax(r.min_distance,simd_reduce_max(mmin(a,b)));
        float far=mmin(r.max_distance,simd_reduce_min(mmax(a,b)));
        return near<=far?near:INFINITY;
    }
};
struct Item {Box box;uint id;};
struct Node {Box box;uint a,b,n;};
struct Tree {
    std::vector<Node> nodes;
    std::vector<uint> ids;
    uint build(std::vector<Item>&p,uint a,uint b){
        assert(b>a);
        Box box,centers;
        for(uint i=a;i<b;i++){
            box.add(p[i].box);
            centers.add(p[i].box.lo+p[i].box.hi);
        }
        uint parent=nodes.size();
        nodes.push_back({box,0,0,0});
        if(b-a<=6){
            nodes[parent].a=ids.size();
            nodes[parent].n=b-a;
            for(uint i=a;i<b;i++)ids.push_back(p[i].id);
        } else {
            float3 range=centers.hi-centers.lo;
            int axis=range.x>=range.y?0:1;
            if(range.z>range[axis])axis=2;
            uint mid=a+(b-a)/2;
            std::nth_element(p.begin()+a,p.begin()+mid,p.begin()+b,[axis](auto &x,auto &y){
                return x.box.lo[axis]+x.box.hi[axis]<y.box.lo[axis]+y.box.hi[axis];
            });
            uint left=build(p,a,mid),right=build(p,mid,b);
            nodes[parent].a=left;
            nodes[parent].b=right;
        }
        return parent;
    }
    template<class Leaf> void walk(ray &r,Leaf leaf)const {
        struct Pending {uint id;float t;} stack[64];
        uint top=0,steps=0;
        float3 inv=1.f/r.direction;
        auto push=[&](uint id,float t){
            if(t<INFINITY){
                if(top>=64)throw std::runtime_error("stack overflow");
                stack[top++]={id,t};
            }
        };
        push(0,nodes[0].box.entry(r,inv));
        while(top){
            if(++steps>nodes.size())throw std::runtime_error("BVH cycle");
            stats.max_stack=std::max(stats.max_stack,top);
            auto [id,t]=stack[--top];
            stats.visited++;
            if(t>r.max_distance)continue;
            auto &q=nodes[id];
            if(q.n){
                for(uint i=q.a;i<q.a+q.n;i++)leaf(ids[i]);
            } else {
                assert(q.a>id && q.b>id && q.a<q.b);
                float a=nodes[q.a].box.entry(r,inv),b=nodes[q.b].box.entry(r,inv);
                if(a<b){push(q.b,b);push(q.a,a);}
                else{push(q.a,a);push(q.b,b);}
            }
        }
    }
};
struct Scene {
    const ProjectMesh *mesh;
    const ProjectPlacement *places;
    const Corner *corners;
    Tree top;
    std::vector<Tree> geometry;
    std::vector<float3x3> inverse;
    Scene(const ProjectMesh *g,uint n,const ProjectPlacement *p,uint m,const Corner *c,uint size)
      :mesh(g),places(p),corners(c),geometry(n),inverse(m){
        std::vector<Item> items;
        uint total=0,empty=0,singular=0;
        for(uint i=0;i<n;i++){
            auto &geo=g[i];
            if(geo.stride || geo.base>size || geo.count>(size-geo.base)/3)throw std::runtime_error("invalid mesh");
            items.clear();
            for(uint j=0;j<geo.count;j++){
                auto *tri=c+geo.base+3*j;
                Box b;
                for(int k=0;k<3;k++){
                    float3 v=tri[k].p;
                    if(!all(isfinite(v)))throw std::runtime_error("invalid triangle");
                    b.add(v);
                }
                items.push_back({b,j});
            }
            if(items.empty()){empty++; continue;}
            geometry[i].build(items,0,items.size());
            total+=items.size();
        }
        items.clear();
        for(uint i=0;i<m;i++){
            auto &x=p[i];
            if(!(x.mesh>=0 && x.mesh<n && x.mesh==floorf(x.mesh)))throw std::runtime_error("bad instance");
            if(geometry[uint(x.mesh)].nodes.empty())continue;
            float3x3 M(x.x,x.y,x.z);
            float det=simd_determinant(M);
            if(det==0 || !std::isfinite(det)){singular++; continue;}
            inverse[i]=simd_inverse(M);
            auto &b=geometry[uint(x.mesh)].nodes[0].box;
            Box global;
            for(int j=0;j<8;j++){
                float3 q;
                for(int k=0;k<3;k++)q[k]=((j>>k)&1)?b.hi[k]:b.lo[k];
                global.add(M*q+float3(x.offset));
            }
            float3 pad=mmax(1.f,mmax(abs(global.lo),abs(global.hi)))*2.e-6f;
            global.lo-=pad;global.hi+=pad;
            items.push_back({global,i});
        }
        top.build(items,0,items.size());
        fprintf(stderr,"meshes=%u triangles=%u placements=%u top_nodes=%zu singular=%u empty=%u\n",
                n,total,m,top.nodes.size(),singular,empty);
    }
    hit_record cast(ray r,uint mask,std::vector<hit_record>*out)const{
        hit_record hit{};
        uint start=stats.visited,count=stats.boxes;
        stats.rays++;
        if(!all(isfinite(r.origin))||!all(isfinite(r.direction))||!std::isfinite(r.min_distance)||
           std::isnan(r.max_distance)||r.min_distance<0.f||!any(r.direction!=0.f)){
            stats.bad++;return hit;
        }
        top.walk(r,[&](uint id){
            const auto &p=places[id];
            if(!(uint(p.mask)&mask))return;
            uint asset=uint(p.mesh);
            ray local(inverse[id]*(r.origin-float3(p.offset)),inverse[id]*r.direction,
                      r.min_distance,r.max_distance);
            stats.boxes++;
            geometry[asset].walk(local,[&](uint primitive){
                stats.triangles++;
                const Corner *tri=corners+mesh[asset].base+3*primitive;
                float3 a=tri[0].p,e1=float3(tri[1].p)-a,e2=float3(tri[2].p)-a;
                float3 v=cross(local.direction,e2);
                float det=dot(e1,v);
                if(det==0.f)return;
                float3 b=local.origin-a;
                float u=dot(b,v)/det;
                if(!(u>=0 && u<=1))return;
                auto w=cross(b,e1);
                float f=dot(local.direction,w)/det;
                if(!(f>=0 && u+f<=1))return;
                float t=dot(e2,w)/det;
                if(!(t>=r.min_distance && t<=r.max_distance && std::isfinite(t)))return;
                hit={intersection_type::triangle,t,0.f,id,primitive,float2{u,f}};
                if(out)out->push_back(hit);
                else local.max_distance=r.max_distance=t;
            });
        });
        if(stats.visited-start>stats.max_nodes){
            stats.max_nodes=stats.visited-start;
            stats.worst_id=hit.type==intersection_type::none?~0u:hit.instance_id;
            stats.worst_mask=mask;
            stats.busiest=hit.type==intersection_type::none?~0u:uint(places[hit.instance_id].mesh);
        }
        stats.max_instances=std::max(stats.max_instances,stats.boxes-count);
        if(!out && hit.type!=intersection_type::none){
            if(stats.instance==hit.instance_id&&stats.primitive==hit.primitive_id)stats.repeats++;
            if(hit.distance<=1.e-6f)stats.self++;
            stats.min_dist=std::min(stats.min_dist,hit.distance);
            stats.instance=hit.instance_id;
            stats.primitive=hit.primitive_id;
            if(stats.mesh==~0u)stats.mesh=uint(places[hit.instance_id].mesh);
        }
        return hit;
    }
};
hit_record closest(const Scene *as,ray r,uint mask){return as->cast(r,mask,nullptr);}
void all_hits(const Scene *as,ray r,uint mask,std::vector<hit_record>&hits){
    as->cast(r,mask,&hits);
    stats.queries++;
    stats.candidates+=hits.size();
    if(hits.size()>stats.max_candidates){
        stats.max_candidates=hits.size();
        stats.crowded=hits[0].instance_id;
        stats.crowded_mesh=uint(as->places[stats.crowded].mesh);
    }
}
