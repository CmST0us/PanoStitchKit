#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "internal/metal_reciprocal.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
namespace panostitchkit {
Result<std::vector<float>> calculateDjiAiWarpThresholds(ConstImageView a,ConstImageView b) {
    if(!a.validate() || !b.validate() || a.width!=b.width || a.height!=b.height || a.format!=b.format ||
       (a.format!=PixelFormat::rgba8 && a.format!=PixelFormat::bgra8) || a.width>16384 || a.height>16384)
        return Status::error(ErrorCode::invalid_argument,"Invalid AI threshold images");
    std::vector<float> output(a.width);
    internal::parallelForRows(a.width,[&](std::size_t begin,std::size_t end){
        for(auto x=begin;x<end;++x){
            int bottom=0,top=int(a.height)-1;
            for(int y=int(b.height)-1;y>=0;--y)if(b.data[y*b.row_stride+x*4+3]<128){bottom=y+1;break;}
            for(int y=0;y<int(a.height);++y)if(a.data[y*a.row_stride+x*4+3]<128){top=std::max(y-1,0);break;}
            if(top-bottom<45){output[x]=0;continue;}
            const float margin=(float(top-bottom)-45.0f)*0.5f,size=float(a.height)+1.0e-6f;
            const float denominator=std::fma(-(float(top)-margin),internal::metalFastReciprocal(size),1.0f);
            const float first=std::fma(margin,internal::metalFastReciprocal(denominator),1.0e-6f);
            const float second=std::fma(size*margin,internal::metalFastReciprocal(float(bottom)+margin),1.0e-6f);
            output[x]=std::min(std::min(first,second),float(a.height));
        }
    });
    return output;
}
}
