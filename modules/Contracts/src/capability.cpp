#include "pano/contracts/capability.hpp"

#include <sstream>

namespace pano {

std::string CapabilityID::describe() const {
    std::ostringstream out;
    out << name_ << "/v" << version_;
    return out.str();
}

std::string MissingCapabilityReport::describe() const {
    if (empty()) return "no missing capability";
    std::ostringstream out;
    out << "missing capabilities:";
    for (const MissingCapability& entry : missing) {
        out << "\n  stage " << entry.stage.value() << " needs "
            << entry.capability.describe() << ": " << entry.requirement;
    }
    if (!excluded.empty()) {
        out << "\nexcluded candidates:";
        for (const ExcludedCandidate& candidate : excluded) {
            out << "\n  " << candidate.provider << ": " << candidate.reason;
        }
    }
    return out.str();
}

}  // namespace pano
