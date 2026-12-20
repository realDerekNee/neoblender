// Standalone double-precision radiometric control for a dielectric box, a
// diffuse floor and diffuse boxes. Input is rectangular geometry, not a BVH.
// No Blender or Neo code, lookup tables, or ray epsilon offset are used.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>
using namespace std;
constexpr double pi=3.14159265358979323846;
struct V {
    double x=0,y=0,z=0;
    V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(V a)const{return {x*a.x,y*a.y,z*a.z};}
    V operator*(double f)const{return {x*f,y*f,z*f};}
};
istream &operator>>(istream& i,V& p){return i>>p.x>>p.y>>p.z;}
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V unit(V a){return a*(1/sqrt(dot(a,a)));}
struct RNG {
    uint64_t state;
    double u(){
        uint64_t z=(state+=UINT64_C(0x9e3779b97f4a7c15));
        z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
        return double((z^(z>>31))>>11)*0x1p-53;
    }
    double filter(){
        for(;;){
            double s=u()-.5,t=2*pi*s;
            if(u()<.35875+.48829*cos(t)+.14128*cos(2*t)+.01168*cos(3*t))return 3*s;
        }
    }
};
struct Face {
    V origin,ex,ey,n,color;
    int kind; // 0 diffuse, 1 glass, 2 emissive
    double alpha,ior;
};
struct Hit {int id=-1; double t=1e30;};
vector<Face> faces;
bool floorFirst;
V light; double areaWidth,watts,sky;
// A ray that leaves one of two exactly touching surfaces can immediately
// reach the other only when directed towards its front. At a first tie the
// inner glass-air event precedes the receiver in the d -> 0+ air limit.
Hit intersect(V p,V d,int last,double hi=1e30) {
    Hit h{-1,hi};
    constexpr double tol=1e-11;
    for(int i=0;i<int(faces.size());++i){
        if(i==last)continue;
        auto &f=faces[i];
        double den=dot(f.n,d);
        if(abs(den)<1e-15)continue;
        double t=dot(f.origin-p,f.n)/den;
        if(t< -tol || t>h.t+tol || (t<=tol && den>=0))continue;
        V q=p+d*t-f.origin;
        double a=dot(q,f.ex),b=dot(q,f.ey);
        if(a<0 || a>1 || b<0 || b>1)continue;
        if(abs(t-h.t)<=tol && h.id>=0){
            bool prefer=(f.kind==1)!=floorFirst;
            if(!prefer)continue;
        }
        h={i,max(0.,t)};
    }
    return h;
}
struct Frame {
    V x,y,z;
    explicit Frame(V n): z(n) {
        x=unit(cross(abs(n.z)<.9?V{0,0,1}:V{0,1,0},n));
        y=cross(n,x);
    }
    V local(V a)const{return {dot(x,a),dot(y,a),dot(z,a)};}
    V world(V a)const{return x*a.x+y*a.y+z*a.z;}
};
// Projected disk sampling for the GGX distribution of visible normals.
V normal(V v,double a,RNG &r){
    if(a==0)return {0,0,1};
    V w=unit({a*v.x,a*v.y,v.z});
    V t=(w.z<1-1e-15)?unit({-w.y,w.x,0}):V{1,0,0};
    double s=sqrt(r.u()),phi=2*pi*r.u(),x=s*cos(phi),y=s*sin(phi);
    double k=(1+w.z)/2;
    y=(1-k)*sqrt(max(0.,1-x*x))+k*y;
    V m=t*x+cross(w,t)*y+w*sqrt(max(0.,1-x*x-y*y));
    return unit({a*m.x,a*m.y,max(0.,m.z)});
}
double lambda(double z,double a){return .5*(sqrt(1+a*a*max(0.,1/(z*z)-1))-1);}
double sq(double x){return x*x;}
V trace(V p,V d,RNG &r) {
    V L{},through{1,1,1}; int last=-1,nd=0;
    for(int depth=0;depth<=12;++depth){
        Hit h=intersect(p,d,last);
        // An analytic area light is additive. Avoid counting the direct
        // diffuse sample twice. Glass and higher orders use path sampling.
        if(watts>0 && d.z>0 && last>=0 && faces[last].kind==1){
            double t=(light.z-p.z)/d.z;
            V q=p+d*t-light;
            if(t>0 && t<h.t && max(abs(q.x),abs(q.y))<areaWidth/2)
                L=L+through*(watts/(pi*sq(areaWidth)));
        }
        if(h.id<0)return L+through*sky;
        const auto &f=faces[h.id];
        if(f.kind==2)return L+through*f.color;
        if(depth==12)break;
        bool inside=dot(f.n,d)>0;
        V n=inside?f.n*(-1):f.n;
        Frame frame(n);
        p=p+d*h.t;
        last=h.id;
        if(f.kind==1){
            V v=frame.local(d*(-1));
            V m=normal(v,f.alpha,r);
            double ci=clamp(dot(v,m),0.,1.),eta=inside?f.ior:1/f.ior;
            double sin2=sq(eta)*(1-ci*ci);
            double ct=sqrt(max(0.,1-sin2));
            double fr=sin2>=1?1:.5*(sq((eta*ci-ct)/(eta*ci+ct))+sq((ci-eta*ct)/(ci+eta*ct)));
            bool reflected=r.u()<fr;
            V b=reflected?m*(2*ci)-v:m*(ci*eta-ct)-v*eta;
            if((reflected?b.z:-b.z)<=0)break;
            double li=lambda(v.z,f.alpha),lo=lambda(b.z,f.alpha);
            through=through*f.color*((1+li)/(1+li+lo));
            d=unit(frame.world(b));
        }else{
            if(nd++>=4)break;
            through=through*f.color;
            if(watts>0){
                V q=light+V{r.u()-.5,r.u()-.5,0}*areaWidth-p;
                double d2=dot(q,q),dist=sqrt(d2);
                V l=q*(1/dist);
                double a=dot(n,l);
                if(a>0 && l.z>0 && intersect(p,l,last,dist).id<0)
                    L=L+through*(watts*a*l.z/(pi*pi*d2));
            }
            double z=sqrt(r.u()),s=sqrt(1-z*z),a=2*pi*r.u();
            d=frame.world({s*cos(a),s*sin(a),z});
        }
    }
    return L;
}
int main(int argc,char**argv){
    if(argc!=10)return 2;
    int left=atoi(argv[1]),top=atoi(argv[2]),width=atoi(argv[3]),height=atoi(argv[4]);
    int spp=atoi(argv[5]);uint64_t seed=strtoull(argv[6],nullptr,10);
    floorFirst=atoi(argv[7]);
    int threads=atoi(argv[8]);
    V eye,look,up; int w,h,count;double film;
    if(!(cin>>w>>h>>eye>>look>>up>>film>>sky>>light>>areaWidth>>watts>>count))return 3;
    if(left<0||top<0||width<1||height<1||left+width>w||top+height>h||spp<1||threads<1)return 4;
    for(int i=0;i<count;i++){
        Face f;V a,b;
        if(!(cin>>f.kind>>f.color>>f.ior>>f.alpha>>f.origin>>a>>b))return 5;
        f.n=unit(cross(a,b));
        f.ex=a*(1/dot(a,a));f.ey=b*(1/dot(b,b));
        faces.push_back(f);
    }
    V forward=unit(look-eye),right=unit(cross(forward,up)),vertical=cross(right,forward);
    vector<V> out(width*height);
    atomic<int> k{0};
    vector<thread> pool;
    for(int th=0;th<threads;th++)pool.emplace_back([&](){
        int j;
        while((j=k++)<height)for(int i=0;i<width;i++){
            int x=left+i,y=top+j;
            RNG r{seed+uint64_t(y*w+x)*UINT64_C(0xd1342543de82ef95)};
            V sum{};
            for(int l=0;l<spp;l++){
                double a=(x+.5+r.filter()-w*.5)*film/w,b=(h*.5-y-.5-r.filter())*film/w;
                sum=sum+trace(eye,unit(forward+right*a+vertical*b),r);
            }
            out[j*width+i]=sum*(1./spp);
        }
    });
    for(auto &t:pool)t.join();
    static_assert(sizeof(V)==24);
    auto fp=fopen(argv[9],"wb");
    if(!fp || fwrite(out.data(),sizeof(V),out.size(),fp)!=out.size())return 6;
    return fclose(fp)!=0;
}
