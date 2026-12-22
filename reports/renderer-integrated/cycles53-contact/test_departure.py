"""Exercise the Metal source's triangle arithmetic without a GPU or an app launch."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SOURCE = (ROOT/'crates/neoblender-render/src/metal_pt.metal').read_text()
PREAMBLE = """
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cfloat>
using std::min;
using std::max;
using std::abs;
using uint = unsigned;
using float3 = float __attribute__((ext_vector_type(3)));
using float4 = float __attribute__((ext_vector_type(4)));
struct TriV { float4 v0,e1,e2; };
float3 cross(float3 a, float3 b) { return a.yzx*b.zxy - a.zxy*b.yzx; }
float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
float maxc(float3 a) { return max(a.x, max(a.y,a.z)); }
// Sentinel for the pre-existing fallback. The magnitude is immaterial.
float3 offset_ray(float3 p, float3 n) { return p + n; }
bool eq(float3 a, float3 b) {return a.x==b.x && a.y==b.y && a.z==b.z;}
#define float3(...) float3{__VA_ARGS__}
#define thread
#define device
"""
CASES = """
int main() {
    for (float scale : {0.0009765625f, 1.f, 1024.f}) {
        for (float shift : {0.f, 4.f}) {
            float4 o = float4{shift,-shift,shift,0};
            float4 x = float4{scale,0,0,0}, y = float4{0,scale,0,0};
            TriV face = {o,x,y};
            float3 p = o.xyz + (x.xyz+y.xyz)*0.25f, normal = {0,0,1};
            for (float side : {-1.f,1.f}) {
                float3 dir = {0.1f,-0.1f,side};
                assert(eq(overlay_origin(face,p,dir,normal),p));
                // Reverse winding and swap the outgoing side.
                assert(eq(overlay_origin(TriV{o,y,x},p,dir,normal),p));
                for (float3 edge : {static_cast<float3>(o.xyz), o.xyz+x.xyz*0.5f, o.xyz+(x.xyz+y.xyz)*0.5f}) {
                    assert(eq(overlay_origin(face,edge,dir,normal),edge+side*normal));
                }
            }
            assert(eq(overlay_origin(face,p,float3{1,0,0},normal),p+normal));
            // Same off-plane origin, two rays: only one projects into the source face.
            float3 lifted = p + normal * (0.25f*scale);
            assert(eq(overlay_origin(face,lifted,normal,normal),lifted));
            assert(eq(overlay_origin(face,lifted,float3{2,0,1},normal),lifted+normal));
        }
    }
}
"""


def function(signature):
    start = SOURCE.index("inline " + signature + "(")
    return SOURCE[start:SOURCE.index("\n}",start)+2]


class OverlayTests(unittest.TestCase):
    def test_intersection_geometry(self):
        source = "\n".join((PREAMBLE, function("float3 overlay_origin"), CASES))
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".overlay-test-") as tmp:
            binary = str(Path(tmp)/"probe")
            subprocess.run(["clang++", "-std=c++17", "-x", "c++", "-o", binary, "-"],
                           input=source, text=True, check=True)
            subprocess.run([binary],check=True)

    def test_both_departures_use_the_ray(self):
        shade = SOURCE.split("kernel void wf_shade(",1)[1].split("\nkernel void ",1)[0]
        self.assertIn("overlay_origin(c.triv[htri], p, ls.dir, ng)",shade)
        self.assertIn("overlay_origin(c.triv[htri], p, wo, ng)",shade)
        self.assertNotIn("covered_departure(c, contacts, htri, wh.yz)) break",shade)
        self.assertIn("next_skip = departure_id(P, htri);",shade)


if __name__ == "__main__":
    unittest.main()
