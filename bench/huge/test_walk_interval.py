"""Compile the production Metal interval helpers as C++ with a scripted candidate stream."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HEADER = r"""
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
using namespace std;
using uint = unsigned;
#define thread
#define device
#define NB_ROUND 1
#define NB_DEBUG_INTERVAL 1
template<class T> T as_type(float t){ return bit_cast<T>(t); }
struct Pixel { uint x, y; };
struct SceneBuffers { atomic_uint *fault; Pixel pixel; };
enum class intersection_type { none, triangle, curve };
enum class forced_opacity { non_opaque };
struct ray { float min_distance; };
struct ProjectHit {
    intersection_type type; float distance;
    uint instance_id, primitive_id; float curve_parameter, triangle_barycentric_coord;
};
struct SceneAS { ProjectHit *items; float lower; uint mask; };
struct intersection_params {
    bool filter=false;
    void force_opacity(forced_opacity){filter=true;}
};
int queries;
using triangle_data=int; using instancing=int; using curve_data=int;
template<class...> struct intersection_query {
    ProjectHit *p=nullptr, closest={};
    void reset(ray r,SceneAS as,uint mask,intersection_params params={}){
        assert(r.min_distance==as.lower && mask==as.mask && params.filter);
        ++queries; p=as.items;
    }
    bool next(){if(p->type==intersection_type::none)return false; ++p;return true;}
    auto get_candidate_intersection_type(){return p[-1].type;}
    float get_candidate_curve_distance(){return p[-1].distance;}
    float get_candidate_triangle_distance(){return p[-1].distance;}
    float get_candidate_curve_parameter(){return 0;}
    uint get_candidate_instance_id(){return 1;}
    uint get_candidate_primitive_id(){return 2;}
    void commit_triangle_intersection(){closest=p[-1];}
    void commit_curve_intersection(){closest=p[-1];}
    auto get_committed_intersection_type(){return closest.type;}
    float get_committed_distance(){return closest.distance;}
    uint get_committed_instance_id(){return 1;}
    uint get_committed_primitive_id(){return 2;}
    float get_committed_triangle_barycentric_coord(){return 0;}
    float get_committed_curve_parameter(){return 0;}
};
bool accept_ribbon(const SceneBuffers&,uint,uint,float,float t){return t>.02f;}
"""

CASES = r"""
int main(){
    using enum intersection_type;
    atomic_uint faults[19]={};
    SceneBuffers b{faults,{7,11}};
    float lo=0.0625f, below=nextafterf(lo,0), bad=nextafterf(below,0);
    assert(forward_hit(lo,lo,nextafterf(lo,1)));
    assert(!forward_hit(lo,lo,lo) && !forward_hit(lo,lo,INFINITY));
    assert(!forward_hit(NAN,lo,1) && !forward_hit(lo,NAN,1) && !forward_hit(lo,lo,NAN));
    assert(!rounded_below(-0.f,0.f) && !rounded_below(0.f,FLT_MIN));
    for(auto site:{NB_TRANSMIT,NB_DISK}){
        ProjectHit candidates[]={{curve,below},{triangle,lo},{none}};
        SceneAS as{candidates,lo,site==NB_DISK?63u:16u};
        ProjectHit h{curve,lo}; float next;
        queries=0;
        b.pixel={7,11};
        assert(check_interval(as,b,site,{lo},h,next) && next>lo && !queries);
        h={curve,below};
        assert(check_interval(as,b,site,{lo},h,next) && h.type==triangle && h.distance==lo);
        assert(queries==1 && !faults[0] && next>lo);
        b.pixel={19,23};
        candidates[1]={curve,.25f}; h={curve,below};
        assert(check_interval(as,b,site,{lo},h,next) && h.distance==.25f);
        candidates[1]={none}; h={curve,below};
        assert(check_interval(as,b,site,{lo},h,next) && h.type==none && !faults[0]);
        auto record=faults+1+9*site;
        assert(record[0]==3 && record[1]==7 && record[2]==11);
        assert(record[3]==bit_cast<uint>(lo) && record[4]==bit_cast<uint>(below));
        assert(record[5]==bit_cast<uint>(walk_next(site,below)));
        for(auto invalid:{ProjectHit{triangle,below},ProjectHit{curve,bad},ProjectHit{curve,NAN},
                          ProjectHit{curve,INFINITY},ProjectHit{curve,FLT_MAX}}){
            assert(!check_interval(as,b,site,{lo},invalid,next));
            assert(faults[0].exchange(0)==NB_BAD_INTERVAL && queries==3);
        }
        candidates[1]={curve,bad}; h={curve,below};
        check_interval(as,b,site,{lo},h,next);
        assert(faults[0].exchange(0)==NB_BAD_INTERVAL && queries==4);
    }
}
"""


class IntervalTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "requires a C++20 compiler")
    def test_walk(self):
        path = Path(__file__).resolve().parents[2] / "crates/neoblender-render/src/huge/instanced.metal"
        shader = path.read_text()
        guards = shader[shader.index("enum : uint {\n    NB_QUERY_LIMIT"):shader.index("inline bool accept_ribbon")]
        walk = shader[shader.index("template<bool retry="):shader.index("inline float3x3 covectors")]
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "walk"
            subprocess.run(["clang++", "-std=c++20", "-x", "c++", "-", "-o", exe],
                           input=HEADER + guards + walk + CASES, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
