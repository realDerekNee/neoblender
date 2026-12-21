"""Adapt the generated camera kernel for Clang. Preserve the shader's sampling,
program interpreter, material variants, path, shadow and medium decisions."""
from pathlib import Path
import sys, re, subprocess as sp

folder = Path(sys.argv[1])
src = (folder/"trace.metal").read_text()
src = re.sub(r"^#include <metal.*?>|^using namespace .*?;", "", src, flags=re.M)
src = sp.check_output(["clang","-P","-E","-x","c++","-"], input=src, text=True)
(folder/"expanded.cpp").write_text(src)

def cut(a,b):
    global src
    i = src.index(a)
    j = src.index(b,i)
    src = src[:i] + src[j:]

cut('kernel void ', 'inline bool needs_camera')
cut('kernel void reconstruct_instanced', 'struct Continuation')
cut('kernel void dispatch_paths', 'inline bool same_placement')
src = re.sub(r'\[\[.*?\]\]', '', src)
src = re.sub(r'\b(kernel|thread|device)\b', '', src)
src = re.sub(r'\bconstant\b', 'const', src)
src = re.sub(r'\bhalf4\b', 'float4',src)
src = re.sub(r'\b((?:float|uint|int|ushort)[234])\(',r'vec<\1>(',src)
src = re.sub(r'\b(max|min|clamp|mix|saturate)\(',r'm\1(',src)
a=src.index('inline float3x3 covectors')
b=src.index('inline float random_f',a)
src=src[:a]+src[a:b].replace('a[','a.columns[')+src[b:]
src=src.replace("model[","model.columns[")
def mark(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,a+b)

guarded = "NB_WALK_LIMIT" in src
src = "#define CPU_GUARDED "+str(int(guarded))+"\n"+src
mark('for(;step<NB_WALK_LIMIT;++step){' if guarded else 'for(uint step=first;step<96u;++step){' ,'stats.visit(step,info.depth.x,info.transparent);')
mark('for(uint j=transparent;j<=stop;++j){' if guarded else 'for(uint j=transparent;j<=uint(b.cam[7].x);++j){','stats.shadow=std::max(stats.shadow,j-transparent+1);')
mark('for(uint bit=0;bit<32u && lo<hi;++bit){' if guarded else 'while(lo<hi){','stats.binary++;')
mark('if(stage && step==first){','assert(stage<=2);')
mark("auto hit=tr.intersect(segment,as,16u);","stats.ao++;")
mark("h=intersect_scene(as,b,r,mask);","stats.main++;")
(folder/"shader.h").write_text(src)
