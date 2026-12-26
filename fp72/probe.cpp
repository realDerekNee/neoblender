#define main lamp_suite_main
#include "../lamps72/actual.cpp"
#undef main
extern "C" bool scalar_next(float a,float b,float x,float c,float d,float budget) {
    return lamp_next(float2(a,b),x,float2(c,d),budget);
}
extern "C" float scalar_residual(float a,float b,float c) {
    return lamp_add(float2(a,b),c).y;
}
int main(){
    float cdf[2]={0,0};
    for(uint x:{13981013u,16777215u}){
        bool three=x==16777215;
        LampData lamps[3]{};
        for(auto &l:lamps)l.z.xyz=-1;
        lamps[0].power.xyz={three?50331636.f:5.f,0,0};
        lamps[1].power.xyz={0,three?9.f:1.f,0};
        lamps[2].power.xyz={0,0,3.f};
        float t=to_unit(x<<8);
        int got=draw(t,lamps,cdf,three?3:2);
        float2 prefix=lamp_add(float2(lamps[0].power.xyz.r,0),three?9.f:0);
        float2 total=lamp_add(prefix,three?3.f:1.f);
        bool next=scalar_next(total.x,total.y,t,prefix.x,prefix.y,1.f);
        printf("input=%u total=%g+%g prefix=%.0f+%g next=%d draw=%d expected=%d\n",x,total.x,total.y,prefix.x,prefix.y,next,got,three?2:0);
    }
}
