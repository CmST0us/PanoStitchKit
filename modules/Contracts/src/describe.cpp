#include <sstream>

#include "pano/contracts/access.hpp"
#include "pano/contracts/interop.hpp"
#include "pano/contracts/native_layout.hpp"

namespace pano {

std::string describe(Access access) {
    if (!any(access)) return "none";
    std::ostringstream out;
    const auto append = [&out, access](Access flag, const char* name) {
        if (contains(access, flag)) {
            if (out.tellp() != 0) out << '|';
            out << name;
        }
    };
    append(Access::deviceRead, "deviceRead");
    append(Access::deviceWrite, "deviceWrite");
    append(Access::hostMappable, "hostMappable");
    append(Access::deviceCopySource, "copySrc");
    append(Access::deviceCopyTarget, "copyDst");
    append(Access::exportable, "exportable");
    append(Access::renderTarget, "renderTarget");
    return out.str();
}

std::string NativeLayoutToken::describe() const {
    if (linear()) return "linear";
    std::ostringstream out;
    out << producer_ << '#' << payload_;
    return out.str();
}

}  // namespace pano

namespace pano {

std::string_view describe(InteropKind kind) noexcept {
    switch (kind) {
        case InteropKind::nativeShare: return "nativeShare";
        case InteropKind::deviceCopy: return "deviceCopy";
        case InteropKind::hostTransfer: return "hostTransfer";
        case InteropKind::unsupported: return "unsupported";
    }
    return "unknown";
}

}  // namespace pano
