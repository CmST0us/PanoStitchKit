#pragma once
#include "panostitchkit/high_precision_coreml.hpp"
#include "panostitchkit/high_precision_tensor.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace hp_post_fixture {
struct Input{panostitchkit::DjiHighPrecisionImageTensors images,masks;panostitchkit::DjiHighPrecisionFlows flows;};
inline constexpr std::size_t sizes[][2]={{3840,384},{6000,600},{7680,768}};
inline Input input(std::size_t w,std::size_t h,unsigned trial){Input in;
 for(unsigned eye=0;eye<2;++eye){in.images[eye].resize(3*w*h);for(std::size_t c=0;c<3;++c)for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)in.images[eye][(c*h+y)*w+x]=std::fma(float((x/7+y/3+c*41+eye*29+trial*17)%256),float(2.0/255.0),-1.f);
 in.flows[eye].resize(2*96*768);in.masks[eye].resize(3*96*768);
 for(std::size_t y=0;y<96;++y)for(std::size_t x=0;x<768;++x){for(unsigned c=0;c<2;++c)in.flows[eye][(c*96+y)*768+x]=trial?float(int((x+3*y+c*19+eye*31)%49)-24)*0.25f:0.f;float alpha=trial?float((x/11+y/7+eye*5)%7)/6.f:1.f;for(unsigned c=0;c<3;++c)in.masks[eye][(c*96+y)*768+x]=alpha;}
 }return in;}
inline std::uint64_t hash(const std::vector<float>& values){std::uint64_t h=14695981039346656037ULL;for(float f:values){std::uint32_t u;std::memcpy(&u,&f,4);for(unsigned k=0;k<4;++k)h=(h^((u>>(8*k))&255))*1099511628211ULL;}return h;}
inline panostitchkit::DjiHighPrecisionImageTensors quantized(const panostitchkit::DjiHighPrecisionImageTensors& images,std::size_t w,std::size_t h){panostitchkit::DjiHighPrecisionImageTensors result;for(unsigned i=0;i<2;++i){auto bytes=panostitchkit::unpackDjiHighPrecisionTensor(images[i],w,h);if(!bytes)throw std::runtime_error(bytes.status().message);auto tensor=panostitchkit::packDjiHighPrecisionTensor(bytes.value().view());if(!tensor)throw std::runtime_error(tensor.status().message);result[i]=std::move(tensor).value();}return result;}
}
