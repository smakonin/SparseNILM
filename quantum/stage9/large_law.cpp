// Offline numerical law for a fresh finite-budget search. No quantum controller
// has access to these ranks. The independent time-domain check lives in Python.
// Standard C++17. One Fourier node at a time, in parallel over independent nodes.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace {
struct Z {
    double x=0,y=0;
    Z& operator+=(Z a) {x+=a.x;y+=a.y;return *this;}
    Z& operator-=(Z a) {x-=a.x;y-=a.y;return *this;}
};
constexpr Z one{1,0};
inline Z operator+(Z a,Z b){return {a.x+b.x,a.y+b.y};}
inline Z operator-(Z a,Z b){return {a.x-b.x,a.y-b.y};}
inline Z operator*(Z a,Z b){return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
inline Z operator*(Z a,double b){return {a.x*b,a.y*b};}
inline Z reciprocal(Z a){double b=1/(a.x*a.x+a.y*a.y);return {a.x*b,-a.y*b};}
constexpr int metrics=8;
enum Metric { Address, State, Phases, Reads, CX, Checks, Fallback, Mass };
enum Response { Raise, Hold, Reset };
struct Totals {
    Z v[metrics] = {};
    void add(const Totals& b){for(int j=0;j<metrics;j++)v[j]+=b.v[j];}
};
struct Epoch {
    // Arrival at a single marked address, expected phases, checks,
    // and visits to each unmarked address, all indexed by completion time.
    Z hit,phase,check,unmarked;
    Epoch scaled(Z a) const {return {hit*a,phase*a,check*a,unmarked*a};}
};
struct Geometry {
    int d,ng,K;
    std::vector<int> powers;
    std::vector<double> hit;
    Geometry(int size):d(size) {
        double limit=std::sqrt(double(d));
        for(double m=1;;m=std::min(limit,1.2*m)){
            powers.push_back(int(std::ceil(m)));
            if(m>=limit)break;
        }
        ng=int(powers.size());K=powers.back();
        hit.resize(size_t(d)*K);
        for(int m=1;m<d;m++) {
            double theta=std::asin(std::sqrt(double(m)/d));
            for(int k=0;k<K;k++){
                double p=std::sin((2*k+1)*theta);
                hit[m*K+k]= k ? p*p/m : 1.0/d;
            }
        }
    }
};
struct Kernels {
    // For a holding policy only improvements restart the growth sequence.
    // For a promoting policy any marked draw restarts it.
    const Geometry& geom;
    std::vector<Z> checks,phases,marks;
    std::vector<Epoch> base,extra;
    std::vector<int> stamp;
    Kernels(const Geometry& g,Z z):geom(g), checks(g.ng),phases(g.ng),marks(g.d*g.ng),
                                   base(g.d),extra(g.d),stamp(g.d,-1) {
        std::vector<Z> powers(g.K);
        Z power=z;
        for(auto& v:powers){v=power;power=power*z;}
        for(int m=0;m<g.d;m++){
            Z marked{},calls{},phase{};
            int k=0;
            for(int h=0;h<g.ng;h++){
                int kmax=g.powers[h];
                for(;k<kmax;k++) {
                    marked+=powers[k]*g.hit[m*g.K+k];
                    if(!m){calls+=powers[k];phase+=powers[k]*double(k);}
                }
                double inv=1.0/kmax;
                marks[m*g.ng+h]=marked*inv;
                if(!m){checks[h]=calls*inv;phases[h]=phase*inv;}
            }
            base[m]=make(m,m);
        }
    }
    Epoch make(int m,int exits) const {
        int last=geom.ng-1;
        const Z* marked=&marks[m*geom.ng];
        // At the growth cap the ordinary failure branch is a self-loop.
        Z g=reciprocal(one-checks[last]+marked[last]*exits);
        Z a=g*marked[last],b=g*phases[last],c=g*checks[last];
        for(int h=last-1;h>=0;--h){
            Z fail=checks[h]-marked[h]*exits;
            a=marked[h]+fail*a;
            b=phases[h]+fail*b;
            c=checks[h]+fail*c;
        }
        return {a,b,c,(c-a*m)*(1.0/(geom.d-m))};
    }
    template<int kind>
    const Epoch& get(int m,int r) {
        if constexpr(kind==Raise)return base[m];
        if(m==r)return base[m];
        if(stamp[m]!=r) {
            stamp[m]=r;
            if constexpr(kind==Hold)extra[m]=make(m,r);
            if constexpr(kind==Reset)extra[m]=base[m].scaled(reciprocal(one-base[m].hit*(m-r)));
        }
        return extra[m];
    }
};
struct Start {
    int n,weight,addr0,changed,price;
};
// The state indicator is normally 0 or 1. For a separate, offline
// application accuracy calculation this same column can carry a signed
// terminal loss. It never enters a probability or a search transition.
template<int L> struct Row {
    int bad;
    int m[L],price[L];
};
template<int L> struct Flow {
    Z incoming[L]={};
};
// Store ranks in descending order. At each rank the active lists are a
// contiguous prefix. This shares one kernel per (rank,mark count) at a node.
template<int L> struct Panel {
    int d,count;
    std::vector<Start> starts;
    std::vector<size_t> offset;
    std::vector<Row<L>> data;
    Panel(int size,int num,int planes,const int32_t* src,const int32_t* indices):d(size),count(num),offset(size+1) {
        const int stride=d+1;
        std::vector<const int32_t*> heads(num);
        for(int i=0;i<num;i++)heads[i]=src+size_t(i)*planes*stride;
        std::stable_sort(heads.begin(),heads.end(),[](auto x,auto y){return x[0]>y[0];});
        size_t total=0;
        for(auto p:heads){
            int n=p[0];
            if(n<=d/2||n>d||p[stride]<1||p[2*stride]<0||p[2*stride]>=n)
                throw std::invalid_argument("invalid list");
            total+=n;
            starts.push_back({n,p[stride],p[2*stride],p[3*stride+n],p[(indices[0]+1)*stride+n]});
        }
        data.reserve(total);
        for(int r=d-1;r>=0;r--){
            offset[r+1]=data.size();
            for(auto p:heads){
                if(r>=p[0])break;
                Row<L> rec;
                rec.bad=p[3*stride+r];
                for(int l=0;l<L;l++){
                    int i=indices[l]*stride+r;
                    int m=p[i];
                    if(m<r||m>=p[0]||p[i+stride]<=0)throw std::invalid_argument("invalid rank");
                    rec.m[l]=m;rec.price[l]=p[i+stride];
                }
                data.push_back(rec);
            }
        }
        offset[0]=data.size();
    }
    template<int kind>
    Totals eval(const Geometry& g,Z z) const {
        Kernels cache(g,z);
        std::vector<Flow<L>> flows(count);
        Totals sum;
        for(int i=0;i<count;i++){
            Start h=starts[i];
            double live=double(h.weight)/d;
            flows[i].incoming[0]={live,0};
            sum.v[Checks]+=one*h.weight;
            sum.v[Reads]+=one*(live*h.n);
            if(h.n==d)continue;
            // Padding is a single extra rank. A residual padding incumbent
            // returns address zero with one additional full classical read.
            double init=live*(d-h.n);
            const Epoch& e=cache.base[h.n];
            Z improve=e.hit*init;
            flows[i].incoming[0]+=improve;
            Z residual=one*init-improve*h.n;
            sum.v[Mass]+=residual;
            sum.v[Fallback]+=residual;
            if(h.addr0)sum.v[Address]+=residual;
            if(h.changed)sum.v[State]+=residual*double(h.changed);
            sum.v[Checks]+=e.check*init+residual;
            sum.v[Reads]+=improve*h.n+residual;
            sum.v[CX]+=e.phase*(init*h.price);
            sum.v[Phases]+=e.phase*init;
        }
        for(int r=starts.front().n-1;r>=0;--r) {
            Totals tmp;
            const Row<L>* first=&data[offset[r+1]];
            size_t active=offset[r]-offset[r+1];
            for(size_t i=0;i<active;i++){
                auto& f=flows[i];
                const auto& row=first[i];
                Z promote{},remaining{},ph{},read{},ch{},cx{};
                for(int l=0;l<L;l++){
                    int m=row.m[l];
                    const auto& e=cache.get<kind>(m,r);
                    Z incoming=f.incoming[l]+promote;
                    Z improve=incoming*e.hit;
                    f.incoming[l]+=improve;
                    if constexpr(kind==Raise)promote=improve*(m-r);
                    remaining+=incoming-improve*(kind==Raise?m:r);
                    Z p=incoming*e.phase;
                    cx+=p*row.price[l];
                    ph+=p;
                    ch+=incoming*e.check;
                    read+=incoming*e.unmarked;
                }
                tmp.v[Mass]+=remaining;
                if(r>0)tmp.v[Address]+=remaining;
                if(row.bad)tmp.v[State]+=remaining*double(row.bad);
                tmp.v[CX]+=cx;
                tmp.v[Phases]+=ph;
                tmp.v[Checks]+=ch;
                tmp.v[Reads]+=ch-read*(d+1-starts[i].n);
            }
            sum.add(tmp);
        }
        return sum;
    }
};
template<int L,int kind>
void execute(int d,int num,int planes,const int32_t* src,const int32_t* indices,
             int nodes,const double* z,double* result,int jobs){
    Panel<L> panel(d,num,planes,src,indices);
    Geometry geometry(d);
    std::atomic<int> next{0};
    auto task=[&](){
        for(;;){
            int t=next.fetch_add(1);
            if(t>=nodes)return;
            auto s=panel.template eval<kind>(geometry,Z{z[2*t],z[2*t+1]});
            for(int j=0;j<metrics;j++){
                result[2*(t*metrics+j)]=s.v[j].x;
                result[2*(t*metrics+j)+1]=s.v[j].y;
            }
        }
    };
    std::vector<std::thread> workers;
    try {
        for(int i=1;i<jobs;i++)workers.emplace_back(task);
    } catch(const std::system_error&) { /* finish the work on available threads */ }
    task();
    for(auto& t:workers)t.join();
}
} // namespace
extern "C" int finite_law(int d,int num,int planes,const int32_t* src,
        const int32_t* indices,int nlev,int kind,int nodes,const double* z,double* result,int jobs){
    if(d<2||d>65536||(d&(d-1))||num<1||planes<6||nodes<1||jobs<1)return 1;
    for(int j=0;j<nlev;j++)if(indices[j]<4||indices[j]+1>=planes)return 2;
    try {
#define RUN(L,K) execute<L,K>(d,num,planes,src,indices,nodes,z,result,jobs)
        if(kind==Hold&&nlev==1){RUN(1,Hold);}
        else if(kind==Reset&&nlev==1){RUN(1,Reset);}
        else if(kind==Raise&&nlev==1){RUN(1,Raise);}
        else if(kind==Raise&&nlev==2){RUN(2,Raise);}
        else if(kind==Raise&&nlev==3){RUN(3,Raise);}
        else if(kind==Raise&&nlev==4){RUN(4,Raise);}
        else if(kind==Raise&&nlev==5){RUN(5,Raise);}
        else return 3;
#undef RUN
    } catch(const std::exception&) {return 4;}
    return 0;
}
