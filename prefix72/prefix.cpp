#define main previous_suite_main
#include "../lamps72/actual.cpp"
#undef main

int main(){
    constexpr uint grid=1u<<24;
    uint errors=0;
    for(uint mesh:{0u,grid/2}){
        float cdf[2]={0,float(mesh)/grid};
        const uint budget=grid-mesh;
        // Slot counts, not powers. All actual RGB powers and their true
        // total below are exactly representable even after scaling by 3.
        const std::array<uint,3> widths={budget-4,1,3};
        for(uint scale:{1u,3u}){
            std::array<int,3> ids={0,1,2};
            do{
                LampData lamps[3]{};
                for(int k=0;k<3;++k){
                    int id=ids[k];
                    const uint power=scale*widths[id];
                    float a=float(power);
                    assert(uint(a)==power);
                    lamps[k].power.xyz={id==0?a:0.f,id==2?a:0.f,id==1?a:0.f};
                    lamps[k].z.xyz=-1.f;
                }
                std::array<uint,3> hits{};
                uint drawnMesh=0;
                int first=-1;
                for(uint i=0;i<grid;++i){
                    const int slot=draw(to_unit((i<<8)|107),lamps,cdf,3);
                    if(i<mesh){assert(slot==3); ++drawnMesh; continue;}
                    assert(0<=slot && slot<3);
                    ++hits[ids[slot]];
                    uint j=i-mesh;
                    int expected=j<widths[ids[0]]?0:(j<widths[ids[0]]+widths[ids[1]]?1:2);
                    if(first<0 && slot!=expected)first=int(i);
                }
                assert(drawnMesh==mesh);
                printf("mesh=%u scale=%u order=%c%c%c counts(R,B,G)=%u,%u,%u first_bad=%d\n",
                  mesh,scale,"RBG"[ids[0]],"RBG"[ids[1]],"RBG"[ids[2]],hits[0],hits[1],hits[2],first);
                if(hits!=widths || first>=0)++errors;
            }while(std::next_permutation(ids.begin(),ids.end()));
        }
    }
    printf("order or probability failures=%u/24\n",errors);
    return errors?1:0;
}
