#pragma once
#include "pano/assembly/machine.hpp"
#include "pano/platforms/apple/video_codec.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
namespace pano::assembly {
Status registerAppleMetalVideo(platforms::metal::MetalContext&,
    std::shared_ptr<platforms::metal::MetalResourcePool>, ProviderRegistry&, BackendDeviceID, platforms::apple::AppleEncoderPolicy = {});
}
