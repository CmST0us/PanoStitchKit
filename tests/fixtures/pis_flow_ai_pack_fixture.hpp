#pragma once
#include "panostitchkit/image.hpp"
namespace ai_pack_fixture {
inline panostitchkit::Image input(unsigned eye,panostitchkit::PixelFormat format){
 panostitchkit::Image image;image.width=960;image.height=96;image.format=format;image.row_stride=960*4+32;image.pixels.resize(image.row_stride*96,0xa5);
 for(unsigned y=0;y<96;++y)for(unsigned x=0;x<960;++x){unsigned i=y*960+x;auto*p=image.pixels.data()+y*image.row_stride+x*4;
  p[0]=std::uint8_t(i+eye*17);p[1]=std::uint8_t(i+85+eye*31);p[2]=std::uint8_t(i+171+eye*47);p[3]=std::uint8_t(i/256+eye*53);
 }
 return image;
}
}
