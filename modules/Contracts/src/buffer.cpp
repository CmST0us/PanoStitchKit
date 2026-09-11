#include "pano/contracts/buffer.hpp"

namespace pano {

std::string BufferDescriptor::describe() const {
    std::string text = std::to_string(byteSize) + " 字节";
    if (elementStride != 0) {
        text += "（" + std::to_string(elementCount()) + " × " +
                std::to_string(elementStride) + "）";
    }
    return text;
}

}  // namespace pano
