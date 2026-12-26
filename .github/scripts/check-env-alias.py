"""Run the scalar HDR selection code from all three device sources without a GPU."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "crates/neoblender-render/src"
CHECK = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
using uint = uint32_t;
using std::min;
using std::clamp;
#define clampf std::clamp
struct AliasEntry { float prob; uint alias; };
using NbAlias = AliasEntry;
struct Table { AliasEntry operator[](uint) const { return {.25f, 7u}; } };
struct { Table env_alias; } c;
#define ENV_ALIAS(i) c.env_alias[i]
uint sample(uint w, uint h, float u1, float u2, float coin) {
    /* sampler */
    assert(fx >= 0 && fx < 1 && u2 >= 0 && u2 < 1);
    return k;
}
/* portal */
int main() {
    /* check_portal */
    for (uint w : {1024u, 2048u, 4096u, 8192u, 16384u, 5000u}) {
        uint h = w / 2;
        for (uint i : {0u, 1u, w / 2, w - 1}) {
            // Include odd buckets above the old 24-bit index ceiling.
            float x = (float(i) + .25f) / float(w);
            float y = (float(h) - .25f) / float(h);
            uint hits = 0;
            for (uint j = 0; j < 256; ++j) {
                uint k = sample(w, h, x, y, (float(j) + .5f) / 256.f);
                assert(k == 7 || k == (h - 1) * w + i);
                hits += k != 7;
            }
            assert(hits == 64);
        }
    }
}
"""
for name in ("metal_pt.metal", "huge/base.metal", "cuda/nb_device.h"):
    code = (SRC / name).read_text()
    body = code.split("bool env_sample(", 1)[1].split("h = ", 1)[1].split(";", 1)[1]
    fragment = body.split("// Invert the Mapping rotation", 1)[0]
    test = CHECK.replace("/* sampler */", fragment)
    if name.endswith(".metal"):
        portal = next(line for line in code.splitlines() if "float coin = u.w < mass" in line)
        test = test.replace("/* portal */", """
struct Draw { float w; };
float conditioned(Draw u, float mass) {
""" + portal + """
    return coin;
}
""").replace("/* check_portal */", """
    for (float mass : {.5f, .85f}) {
        // Both the fallback from an empty portal and the upper interval
        // must cover the entire alias threshold range.
        for (float t : {.03125f, .375f, .875f}) {
            assert(std::abs(conditioned({mass * t}, mass) - t) < 1e-6f);
            assert(std::abs(conditioned({mass + (1.f - mass) * t}, mass) - t) < 1e-6f);
        }
    }
""")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        exe = Path(tmp) / "sampler"
        subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                       input=test, text=True, check=True)
        subprocess.run([exe], check=True)
    print(name, "passed")
