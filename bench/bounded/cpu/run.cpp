#include "compat.h"
#include "shader.h"
#include "scene.h"

template<class T> struct Buffer {
    const T *p;
    size_t count;
    void *data;
    size_t bytes;
    Buffer(const std::string&dir,const std::string&file){
        const auto path=dir+"/"+file;
        size_t offset=0;
        int fd;
        std::ifstream ram(path+".ram");
        if(ram){
            // Optional memory-only staging for low free-space hosts.
            size_t compressed;
            ram>>offset>>bytes>>compressed;
            assert(!compressed && getenv("NB_ARENA"));
            fd=dup(atoi(getenv("NB_ARENA")));
        }else{
            fd=open(path.c_str(),O_RDONLY);
            struct stat st{};
            if(fd<0||fstat(fd,&st))throw std::runtime_error("open "+path);
            bytes=st.st_size;
        }
        assert(bytes && bytes%sizeof(T)==0);
        data=mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,offset);
        close(fd);
        if(data==MAP_FAILED)throw std::runtime_error("mmap "+file);
        count=bytes/sizeof(T);
        p=(const T*)data;
    }
    ~Buffer(){munmap(data,bytes);}
};

int main(int argc,char **argv){
    if(argc!=8){
        fprintf(stderr,"usage: replay EXPORT SEED GROUP FIRST ROWS WIDTH OUT.csv\n");
        return 1;
    }
    std::string root=argv[1];
    uint seed=std::stoul(argv[2]),base=2*std::stoul(argv[3]),first=std::stoul(argv[4]);
    uint rows=std::stoul(argv[5]),width=std::stoul(argv[6]);
    Buffer<ProjectMesh> mesh(root,"meta");
    Buffer<ProjectPlacement> places(root,"instances.bin");
    Buffer<Corner> corners(root,"corners.bin");
    Buffer<float4> channels(root,"channels.bin"),cam(root,"camera"),programs(root,"programs");
    Buffer<LampData> lamps(root,"lamps");
    Buffer<uint> net(root,"net");
    Buffer<float> filter(root,"filter"),tables(root,"tables");
    assert(cam.count>=13);
    uint w=cam.p[10].z,h=cam.p[10].w;
    assert(w>0 && h>0 && uint64_t(w)*h<=10000000 && base<48 && width<=w && rows<=h && first<=h-rows);
    Scene as(mesh.p,mesh.count,places.p,places.count,corners.p,corners.count);
    std::unique_ptr<Frame[]> film(new Frame[2*w*h]);
    std::unique_ptr<CameraFeatures[]> features(new CameraFeatures[2*w*h]);
    std::unique_ptr<float4[]> weights(new float4[2*w*h]);
    std::vector<uint> budgets(((w+7)/8)*((h+7)/8),48);
    uint n=2*width*rows;
    std::vector<Stats> results(n);
    std::atomic_uint cursor{0};
    auto worker=[&]{
        for(;;){
            uint i=cursor.fetch_add(1);
            if(i>=n)return;
            uint x=i%width,y=i/width;
            uint active[256]={},rank=0,order=0;
            Continuation history[2]{};
            stats={};
            for(uint stage=0;stage<=2;stage++){
                stats.stages++;
                Batch batch{w,h,base,48,seed,uint(lamps.count),0,stage,first};
                // A single continuation can be produced by each path. A
                // singleton SIMD group removes sorting, not the resumption.
                trace_instanced(&as,batch,cam.p,lamps.p,mesh.p,places.p,corners.p,nullptr,nullptr,nullptr,
                    channels.p,programs.p,tables.p,
#if CPU_GUARDED
                    &stats.capped,
#endif
                    film.get(),features.get(),budgets.data(),net.p,filter.p,
                    active,&history[1-stage%2],&history[stage%2],&rank,&order,weights.get(),
                    stage?uint2{0,0}:uint2{x,y});
                if(!active[stage+1])break;
                stats.bins[stage]=rank&63;
                auto &next=history[stage%2];
                assert(stage<2 && active[stage+1]==1 && next.index==x+(first+y/2)*w+(y%2)*w*h &&
                       next.instance<places.count && next.primitive<mesh.p[uint(places.p[next.instance].mesh)].count &&
                       (rank>>6)==0);
            }
            auto slot=x+(first+y/2)*w+(y%2)*w*h;
            if(!all(isfinite(film[slot].rgb)))stats.bad++;
            results[i]=stats;
        }
    };
    std::vector<std::thread> pool;
    for(int i=0;i<4;i++)pool.emplace_back(worker);
    for(auto &t:pool)t.join();
    // Rebuild the 64-bin exclusive scan, including per-bin ranks. The
    // actual GPU ordering may permute equal-bin paths but must be a bijection.
    for(int stage=0;stage<2;stage++){
        uint prefix[64]={},count[64]={},sum=0;
        for(auto &s:results)if(s.bins[stage]<64)count[s.bins[stage]]++;
        for(int b=0;b<64;b++){prefix[b]=sum;sum+=count[b];}
        assert(sum<=n && sum<=522828);
        std::vector<bool> seen(sum);
        for(auto &s:results)if(s.bins[stage]<64){
            uint slot=prefix[s.bins[stage]]++;
            assert(slot<sum && !seen[slot]);
            seen[slot]=true;
        }
        fprintf(stderr,"stage=%d sorted=%u unique=%zu\n",stage+1,sum,std::count(seen.begin(),seen.end(),true));
    }
    std::ofstream out(argv[7]);
    out<<"x,y,sample,stages,steps,last_step,depth,transparent,shadow,queries,candidates,max_candidates,rays,nodes,max_nodes,boxes,max_instances,triangles,repeats,self,min_dist,first_mesh,busiest,crowded,crowded_mesh,stack,bad,capped,bin1,bin2,main,ao,worst_id,worst_mask\n";
    size_t total=0,errors=0;
    for(uint i=0;i<n;i++){
        auto &s=results[i];
        total+=s.rays;
        errors+=s.bad+s.capped;
        out<<i%width<<','<<first+i/width/2<<','<<base+i/width%2<<','<<s.stages<<','<<s.steps<<','<<s.last_step<<','
           <<s.deepest<<','<<s.transparent<<','<<s.shadow<<','<<s.queries<<','<<s.candidates<<','<<s.max_candidates<<','
           <<s.rays<<','<<s.visited<<','<<s.max_nodes<<','<<s.boxes<<','<<s.max_instances<<','<<s.triangles<<','
           <<s.repeats<<','<<s.self<<','<<s.min_dist<<','<<int(s.mesh)<<','<<int(s.busiest)<<','<<int(s.crowded)
           <<','<<int(s.crowded_mesh)<<','<<s.max_stack<<','<<s.bad<<','<<s.capped<<','<<s.bins[0]<<','<<s.bins[1]<<','<<s.main<<','<<s.ao
           <<','<<int(s.worst_id)<<','<<s.worst_mask<<'\n';
    }
    out.close();
    fprintf(stderr,"paths=%u rays=%zu errors=%zu\n",n,total,errors);
    return !out || errors?2:0;
}
