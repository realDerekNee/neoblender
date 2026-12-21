#pragma once
#include <simd/simd.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <atomic>
#include <array>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <sstream>
#include <stdexcept>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

using namespace simd;
using ushort = unsigned short;
using std::min;
using std::max;
using std::clamp;
using std::abs;
using std::isfinite;
using std::isnan;
using std::isinf;
using atomic_uint = uint;
constexpr int memory_order_relaxed=0;
inline uint atomic_fetch_add_explicit(uint *v,uint n,int){uint old=*v; *v+=n; return old;}
inline uint atomic_load_explicit(const uint *v,int){return *v;}
inline uint simd_sum(uint x){return x;}
inline uint simd_prefix_exclusive_sum(uint){return 0;}
inline bool simd_is_first(){return true;}
inline uint simd_broadcast_first(uint x){return x;}
inline uint reverse_bits(uint x){return __builtin_bitreverse32(x);}
inline float saturate(float x){return std::clamp(x,0.f,1.f);}
inline float fract(float x){return x-floorf(x);}
inline float mix(float a,float b,float t){return a+(b-a)*t;}
inline float rsqrt(float x){return 1.f/sqrtf(x);}
template<class T,class X>T as_type(X x){return __builtin_bit_cast(T,x);}

struct ray {
    float3 origin,direction;
    float min_distance,max_distance;
    ray()=default;
    ray(float3 o,float3 d,float a=0,float b=INFINITY): origin(o),direction(d),min_distance(a),max_distance(b){}
};
enum class intersection_type {none, triangle, curve};
struct hit_record{
    intersection_type type;
    float distance,curve_parameter;
    uint instance_id,primitive_id;
    float2 triangle_barycentric_coord;
};
enum class forced_opacity {opaque,non_opaque};
struct intersection_params {void force_opacity(forced_opacity){}};
struct Scene;
using instance_acceleration_structure=const Scene*;
using triangle_data=int;
using instancing=int;
using curve_data=int;
template<class...> using intersection_result=hit_record;
hit_record closest(const Scene*,ray,uint);
void all_hits(const Scene*,ray,uint,std::vector<hit_record>&);
template<class...>struct intersector:intersection_params {
    void accept_any_intersection(bool){}
    hit_record intersect(ray r,const Scene *as,uint mask){return closest(as,r,mask);}
};
template<class...>struct intersection_query{
    std::vector<hit_record> hits;
    size_t index=0;
    void reset(ray r,const Scene* as,uint m,intersection_params){all_hits(as,r,m,hits);}
    bool next(){return index++ < hits.size();}
    auto get_candidate_instance_id(){return hits[index-1].instance_id;}
    auto get_candidate_primitive_id(){return hits[index-1].primitive_id;}
    auto get_candidate_intersection_type(){return hits[index-1].type;}
    auto get_candidate_triangle_distance(){return hits[index-1].distance;}
    auto get_candidate_curve_distance(){return hits[index-1].distance;}
    auto get_candidate_triangle_barycentric_coord(){return hits[index-1].triangle_barycentric_coord;}
};

#include <cfloat>
using bool3=int3;
struct packed_float3 {
    float x,y,z;
    packed_float3()=default;
    packed_float3(float3 a):x(a.x),y(a.y),z(a.z){}
    operator float3() const {return float3{x,y,z};}
};
template<class T,class X> inline T vec(X x){
    if constexpr(std::is_arithmetic_v<X>) return T(x);
    else if constexpr(std::is_same_v<X,packed_float3>)return static_cast<float3>(x);
    else return __builtin_convertvector(x,T);
}
template<class T,class... X> inline T vec(X... xs){
    T result = {};
    int i=0;
    auto append=[&](auto x){
        if constexpr (std::is_arithmetic_v<decltype(x)>) result[i++]=x;
        else for (int j=0;j<__builtin_vectorelements(x);++j)result[i++]=x[j];
    };
    (append(xs),...);
    return result;
}
template<class A,class B> inline auto mmax(A a,B b){
    using T=decltype(a+b);
    return __builtin_elementwise_max(T(a),T(b));
}
template<class A,class B> inline auto mmin(A a,B b){
    using T=decltype(a+b);
    return __builtin_elementwise_min(T(a),T(b));
}
template<class A,class B,class C> inline auto mclamp(A a,B b,C c){return mmin(mmax(a,b),c);}
template<class A>inline A msaturate(A x){return mclamp(x,0.f,1.f);}
template<class A,class B,class C> inline auto mmix(A a,B b,C t){return a+(b-a)*t;}
inline float3 faceforward(float3 a,float3 b,float3 c){return dot(b,c)<0?a:-a;}
inline float powr(float a,float b){return powf(a,b);}

struct Stats {
    uint bins[2]={64,64}, main=0, ao=0, worst_id=~0u, worst_mask=0;
    uint rays=0, queries=0, steps=0, last_step=0, deepest=0, transparent=0, stages=0;
    uint visited=0, boxes=0, triangles=0, candidates=0, max_candidates=0;
    uint max_nodes=0, max_instances=0, shadow=0, binary=0, bad=0;
    uint repeats=0, self=0, capped=0, mesh=~0u, instance=~0u, primitive=~0u;
    uint material=~0u, busiest=~0u, crowded=~0u, crowded_mesh=~0u, max_stack=0;
    float min_dist=INFINITY;
    void visit(uint step,uint depth,uint trans) {
        steps++;
        last_step=std::max(last_step,step);
        deepest=std::max(deepest,depth);
        transparent=std::max(transparent,trans);
    }
};
inline thread_local Stats stats;

inline uint atomic_fetch_or_explicit(uint *v,uint value,int){uint old=*v;*v|=value;return old;}
