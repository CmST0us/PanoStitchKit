#include "pano/core/identifiers.hpp"

#include <sstream>

namespace pano {

std::string describe(const FrameID& frame) {
    std::ostringstream out;
    out << "clip" << frame.clip.value() << ":epoch" << frame.epoch.value()
        << ':' << frame.sequence;
    return out.str();
}

}  // namespace pano
