#pragma once
#include "panostitchkit/pis_flow_ai_coreml.hpp"
namespace panostitchkit::internal {
// Internal until native parity and Linux integration are fully validated.
class OrdinaryModel {
public:
    Status initialize(const std::string& directory);
    bool ready() const noexcept {return !constants_.empty();}
    void reset() noexcept {constants_.clear();}
    Result<DjiPisFlowAiCoreMlOutput> predict(const std::vector<float>& first,const std::vector<float>& second) const;
    // Internal GPU backend consumes the already fingerprint-validated constants.
    const std::vector<std::vector<std::uint16_t>>& constantTensors() const noexcept {return constants_;}
private:
    std::vector<std::vector<std::uint16_t>> constants_;
};
}
