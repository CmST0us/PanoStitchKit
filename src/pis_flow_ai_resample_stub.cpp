#include "panostitchkit/pis_flow_ai_resample.hpp"
namespace panostitchkit {
Result<std::array<Image,2>> resampleDjiAiImages(ConstImageView,ConstImageView,std::size_t,std::size_t,DjiAiImageResampling){return Status::error(ErrorCode::unsupported,"AI image resampling requires system Metal");}
}
