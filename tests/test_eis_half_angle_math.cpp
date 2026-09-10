// Pure mathematical inputs. On Apple, compare against actual system libm.
#include "internal/eis_half_angle_math.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <initializer_list>

static std::uint64_t bits(double x){std::uint64_t b;std::memcpy(&b,&x,8);return b;}
int main(){
    std::uint64_t count=0,mismatches=0,hash=14695981039346656037ull;
    auto check=[&](double x){
        double actual=panostitchkit::internal::eisHeadingHalfAngleSin(x);
        const auto value=bits(actual);
        for(unsigned j=0;j<8;++j){hash^=(value>>(8*j))&255;hash*=1099511628211ull;}
#ifdef __APPLE__
        double expected=std::sin(x);
        if(bits(expected)!=value){if(mismatches<8)std::printf("x=%a expected=%a actual=%a\n",x,expected,actual);++mismatches;}
#endif
        ++count;
    };
    for(double center:{0.0,0x1.921fb54442d18p-1,0x1.921fb54442d18p+0,2.0}){
        for(double direction:{-std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity()}){
            double x=center;
            for(unsigned i=0;i<256;++i){if(std::abs(x)<=2.0){check(x);check(-x);}x=std::nextafter(x,direction);}
        }
    }
    std::uint64_t state=0x123456789abcdef0ull;
    for(unsigned i=0;i<1000000;++i){
        state=state*6364136223846793005ull+1442695040888963407ull;
        check(static_cast<double>(state>>11)*0x1p-51-2.0);
    }
    // Small normals and subnormals, both signs, independent of angle grid.
    for(unsigned exponent=0;exponent<=1023;++exponent)for(unsigned j=0;j<32;++j){
        state=state*6364136223846793005ull+1442695040888963407ull;
        std::uint64_t raw=(std::uint64_t(exponent)<<52)|(state&0xfffffffffffffull);
        double x;std::memcpy(&x,&raw,8);check(x);check(-x);
    }
    for(double bad:{2.01,-2.01,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})
        if(!std::isnan(panostitchkit::internal::eisHeadingHalfAngleSin(bad)))return 2;
    // Frozen system-libm result for mathematical inputs above. This is not an
    // EIS output cache and is never used by the SDK implementation.
    constexpr std::uint64_t expectedHash=0xc28790b364e037e8ull;
#ifdef __APPLE__
    const char* reference="system-libm+hash";
#else
    const char* reference="system-libm-golden-hash";
#endif
    std::printf("samples=%llu reference=%s direct_mismatches=%llu hash=%016llx hash_match=%d\n",
        (unsigned long long)count,reference,(unsigned long long)mismatches,
        (unsigned long long)hash,int(hash==expectedHash));
    return mismatches || hash!=expectedHash?1:0;
}
