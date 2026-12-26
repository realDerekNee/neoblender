#define main previous_suite_main
#include "../lamps72/actual.cpp"
#undef main
int main(){
    constexpr uint grid=1u<<24;
    uint wrong=0, checked=0,skyChecks=0;
    for(uint mesh:{0u,1u,97u,123457u,grid/4,grid/3,grid/2-1,grid/2}){
        const uint budget=grid-mesh;
        float cdf[2]={0,float(mesh)/grid};
        for(uint world:{0u,1u,5u,grid-3}){
            if(world && mesh)continue; // no world on the mesh proposal
            for(uint r:{1u,5u,grid/2-4,grid-4,grid,grid*2,grid*3-12,grid*4}){
                for(uint g:{1u,2u,3u,7u,57u,grid/2+1}){
                    for(uint b:{0u,1u,3u,9u,1023u}){
                        std::array<uint,3> weights={r,g,b};
                        std::sort(weights.begin(),weights.end());
                        do{
                            LampData lamps[3]{};
                            uint64_t sum=world;
                            for(int k=0;k<3;++k){
                                float a=float(weights[k]);assert(uint(a)==weights[k]);
                                lamps[k].power.xyz={a,0,0};lamps[k].z.xyz=-1;
                                sum+=weights[k];
                            }
                            uint64_t prefix=world;
                            for(int k=0;k<4;++k){
                                int64_t edge=int64_t(prefix*budget/sum)+mesh;
                                for(int delta=-2;delta<=2;++delta){
                                    int64_t i=edge+delta;
                                    if(i<0||i>=grid)continue;
                                    int expected=3;
                                    if(i>=mesh){
                                        const uint64_t lhs=uint64_t(i-mesh)*sum;
                                        uint64_t end=uint64_t(world)*budget;
                                        expected=5;
                                        if(lhs>=end){
                                            for(int t=0;t<3;++t){
                                                end+=uint64_t(weights[t])*budget;
                                                if(lhs<end){expected=t;break;}
                                            }
                                        }
                                    }
                                    int actual=draw(to_unit((uint(i)<<8)|107),lamps,cdf,3,float(world));
                                    if(actual!=expected){
                                        if(wrong<80)printf("weights %u %u %u world %u mesh %u slot %lld expected %d got %d\n",weights[0],weights[1],weights[2],world,mesh,(long long)i,expected,actual);
                                        ++wrong;
                                    }
                                    ++checked;
                                    if(world)++skyChecks;
                                }
                                if(k<3)prefix+=weights[k];
                            }
                        }while(std::next_permutation(weights.begin(),weights.end()));
                    }
                }
            }
        }
    }
    printf("integer edge checks=%u with world=%u wrong=%u\n",checked,skyChecks,wrong);
    return wrong?1:0;
}
