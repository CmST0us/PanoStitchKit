#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>

// Research-only producer layout for the SHA-pinned 1.2.11 bundle. This is a
// subset of PanoContext, not a complete initializer or a production SDK ABI.
inline void setPanoContextGeometry1211(void* context, std::int32_t eye_width,
                                      std::int32_t eye_height,
                                      std::int32_t output_width,
                                      std::int32_t output_height,
                                      bool separate_eye_textures,
                                      std::int32_t stitcher_method) {
    if (!context || eye_width<=0 || eye_height<=0 || output_width<=0 || output_height<=0)
        throw std::runtime_error("Invalid explicit native context geometry");
    auto* bytes=static_cast<unsigned char*>(context);
    auto put=[&](unsigned offset,auto value){std::memcpy(bytes+offset,&value,sizeof(value));};
    // 0x1001563d4 stores an int, not a double dimension.
    put(0x90,std::int32_t(separate_eye_textures));
    put(0x98,double(eye_width));put(0xa0,double(eye_height));
    put(0xa8,0.0);put(0xb0,0.0);
    put(0xb8,double(output_width));put(0xc0,double(output_height));
    // Producer constant pool at 0x10036bc70, copied at 0x1001566bc.
    const std::int32_t dimensions[4]={3840,1920,3840,3840};
    std::memcpy(bytes+0x64,dimensions,sizeof(dimensions));
    put(0x138,std::int32_t(4));
    // 0x10015667c..0x100156698 use these exact float bit patterns.
    put(0x430,std::uint32_t(0x3e4ccccd));
    put(0x448,std::uint32_t(0x3dcccccd));
    put(0x440,1.0F);put(0x444,1.0F);
    put(0x458,stitcher_method);
}
