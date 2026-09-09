#include "internal/eis_heading_atan2.hpp"
#include <cstdio>
#include <initializer_list>
static std::uint64_t bits(double x){std::uint64_t v;std::memcpy(&v,&x,8);return v;}
int main(){
    std::uint64_t count=0,bad=0,hash=14695981039346656037ull;
    auto check=[&](double y,double x){
        const double v=panostitchkit::internal::eisHeadingAtan2(y,x);
        const auto raw=bits(v);
        for(unsigned j=0;j<8;++j){hash^=(raw>>(j*8))&255;hash*=1099511628211ull;}
#ifdef __APPLE__
        double expected=std::atan2(y,x);
        if(bits(expected)!=raw){if(bad<10)std::printf("y=%a x=%a actual=%a expected=%a\n",y,x,v,expected);++bad;}
#endif
        ++count;
    };
    for(double y:{0.,-0.,1.,-1.,0x1p-1074,-0x1p-1074,0x1.fffffffffffffp1023,-0x1.fffffffffffffp1023})
      for(double x:{0.,-0.,1.,-1.,0x1p-1074,-0x1p-1074,0x1.fffffffffffffp1023,-0x1.fffffffffffffp1023})check(y,x);
    std::uint64_t state=0x765432109abcdef0ull;
    auto next=[&](){state=state*6364136223846793005ull+1442695040888963407ull;return state;};
    for(unsigned i=0;i<1000000;++i){
        double y=double(next()>>11)*0x1p-43-512.;
        double x=double(next()>>11)*0x1p-43-512.;check(y,x);
        std::uint64_t a=next(),b=next();
        if(((a>>52)&2047)==2047)a^=std::uint64_t(1)<<52;
        if(((b>>52)&2047)==2047)b^=std::uint64_t(1)<<52;
        std::memcpy(&y,&a,8);std::memcpy(&x,&b,8);check(y,x);
    }
    for(double scale:{0x1p-512,0x1p-511,1.0,0x1p+511,0x1p+512})
      for(double ratio:{0.125,0.25,0.5,1.0})
        for(double direction:{0.0,std::numeric_limits<double>::infinity()}) {
            double y=scale*ratio;
            for(unsigned j=0;j<64;++j){
                for(double sy:{-1.0,1.0})for(double sx:{-1.0,1.0})check(sy*y,sx*scale);
                y=std::nextafter(y,direction);
            }
        }
    for(double invalid:{std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})
        if(!std::isnan(panostitchkit::internal::eisHeadingAtan2(invalid,1.0)) ||
           !std::isnan(panostitchkit::internal::eisHeadingAtan2(1.0,invalid)))return 2;
    constexpr std::uint64_t expectedHash=0x1f446fa4b4c4b20dull;
#ifdef __APPLE__
    const char* reference="system-libm+hash";
#else
    const char* reference="system-libm-golden-hash";
#endif
    std::printf("samples=%llu reference=%s direct_mismatches=%llu hash=%016llx hash_match=%d\n",
        (unsigned long long)count,reference,(unsigned long long)bad,(unsigned long long)hash,int(hash==expectedHash));
    return bad || hash!=expectedHash?1:0;
}
