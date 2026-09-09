// Standalone diagnostic translation unit: reuse actual internal heading setup,
// then print system arithmetic at each boundary. No private runtime is loaded.
#include "../src/eis_rotation.cpp"
#include "../tests/eis_rotation_fixture.hpp"
#include <cstdio>
int main(){
    using namespace panostitchkit;
    for(unsigned index=0;index<32;++index)for(bool product:{false,true}) {
        const auto q=eis_rotation_fixture::anchors(index).back();
        const auto rotation=djiEisQuaternionToRotation3d({-q.y,-q.z,-q.x,q.w});
        const auto primary=multiplyVector(rotation,{{0.,0.,1.}});
        const auto secondary=multiplyVector(rotation,{{0.,product?1.:-1.,0.}});
        float pl=static_cast<float>(std::sqrt(std::fma(primary[0],primary[0],primary[2]*primary[2])));
        float sl=static_cast<float>(std::sqrt(std::fma(secondary[0],secondary[0],secondary[2]*secondary[2])));
        const auto axis=product||sl>pl?secondary:primary;
        double dot=std::fma(axis[0],0.,axis[2]*1.);
        double cross=std::fma(axis[0],1.,-(0.*axis[2]));
        double angle=std::atan2(cross,dot);
        double norm=std::sqrt(std::fma(0.,0.,std::fma(0.,0.,angle*angle)));
        double half=norm*.5;
        auto output=headingFromAxis(axis);
        std::printf("case=%u product=%u x=%a z=%a angle=%a norm=%a sin=%a compat_sin=%a cos=%a qz=%a qw=%a\n",
          index,unsigned(product),cross,dot,angle,norm,std::sin(half),internal::eisHeadingHalfAngleSin(half),std::cos(half),output.z,output.w);
    }
}
