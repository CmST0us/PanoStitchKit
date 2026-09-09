#pragma once
#include <memory>

namespace panostitchkit {
namespace internal {
struct AiModelDmaInputStorage;
struct AiModelDmaInputAccess;
}
// One pair of model-owned input buffers. Copies share a single-use reservation:
// prepare once in GLES, then predict once on its originating model. Buffers stay
// alive through GPU completion and inference, including abandoned preparations.
// valid() means a reservation exists, not that preparation/inference is complete.
// No descriptors or CPU mapping are exposed. Reset does not allow an old input
// to be consumed by a new model. Releasing the last copy may wait for GPU
// completion but never calls GL.
class DjiAiModelDmaInput {
public:
    bool valid() const noexcept { return bool(storage_); }
private:
    friend struct internal::AiModelDmaInputAccess;
    std::shared_ptr<internal::AiModelDmaInputStorage> storage_;
};
}
