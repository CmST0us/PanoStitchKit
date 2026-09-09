#pragma once
#include "panostitchkit/ai_model_dma_input.hpp"
#include "panostitchkit/dma_buf_image.hpp"
#include <array>
#include <atomic>
#include <utility>

namespace panostitchkit::internal {
struct AiModelDmaInputStorage {
    enum class Phase { acquired, writing, ready, consuming, consumed, failed };
    // Identity also retains the RKNN context. Buffer leases retain a separate
    // reservation owner, never this storage: completion ownership cannot cycle.
    std::shared_ptr<void> model;
    std::size_t slot=0;
    std::array<DmaBufImage,2> buffers;
    std::atomic<Phase> phase{Phase::acquired};
    std::shared_ptr<DmaBufCompletion> completion;
    ~AiModelDmaInputStorage(){
        // A GLES submission queue may still own the completion object. Retire
        // its allocation leases now when the client abandons the input, so
        // three different sessions cannot strand all model reservations.
        if(completion)(void)completion->wait();
    }
};
struct AiModelDmaInputAccess {
    static DjiAiModelDmaInput make(std::shared_ptr<AiModelDmaInputStorage> storage) {
        DjiAiModelDmaInput input;input.storage_=std::move(storage);return input;
    }
    static const std::shared_ptr<AiModelDmaInputStorage>& storage(const DjiAiModelDmaInput& input) {
        return input.storage_;
    }
};
}
