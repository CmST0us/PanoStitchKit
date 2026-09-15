#include "../src/compensation_validation.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <vector>
using namespace pano::recipes::studio1211::detail;
int main() {
    // Unaligned spans, vector tails, all channel positions, IEEE exceptional values.
    const std::array cases{0.f, -0.f, 4.f, -1.f, 4.000001f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min()};
    for (std::size_t n = 0; n < 67; ++n) for (std::size_t at = 0; at < n; ++at)
        for (float value : cases) {
            std::vector<float> storage(n+1, 1.f); storage[at+1]=value;
            std::span<const float> v(storage.data()+1,n);
            bool light=true,gain=true;
            for(std::size_t i=0;i<n;++i){
                light &= std::isfinite(v[i]) && v[i]>=0 && v[i]<=4;
                gain &= std::isfinite(v[i]) && (i%4==3 || (v[i]>=0 && v[i]<=4));
            }
            if(validLightValues(v,4)!=light || validGainColumns(v)!=gain)return 1;
        }
    if(!validLightValues({},4)||!validGainColumns({}))return 1;
    // Arbitrary float bit patterns compared to the original scalar predicates.
    std::uint32_t state=1;
    for(unsigned k=0;k<10000;++k){
        std::array<float,37> v;for(auto& f:v){state=state*1664525+1013904223;f=std::bit_cast<float>(state);}
        bool light=true,gain=true;
        for(unsigned i=0;i<v.size();++i){light &= std::isfinite(v[i])&&v[i]>=0&&v[i]<=16384;gain &= std::isfinite(v[i])&&(i%4==3||(v[i]>=0&&v[i]<=4));}
        if(validLightValues(v,16384)!=light||validGainColumns(v)!=gain)return 1;
    }
}
