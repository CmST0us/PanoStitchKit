#pragma once
#include "panostitchkit/image.hpp"
namespace panostitchkit::internal {
// Locked sigma 1.5 clamp path; kept separately callable for local MPS comparison.
Result<Image> blurMpsGaussian15Portable(ConstImageView input);
}
