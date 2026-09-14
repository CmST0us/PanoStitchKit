#pragma once
#include "pano/recipes/studio1211/ai_images.hpp"
namespace pano::recipes::studio1211 {
Result<std::shared_ptr<AiImageProcessing>> makeMetalAiImages();
}
