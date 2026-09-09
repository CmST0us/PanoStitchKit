#pragma once
namespace panostitchkit::internal {
// Scoped to a synchronous native Linux frame call; reference entry points keep
// their portable arithmetic. Does not propagate to unrelated caller threads.
inline thread_local bool useFastGpuImageProcessing=false;
struct ScopedGpuImageProcessing {
    bool previous=useFastGpuImageProcessing;
    ScopedGpuImageProcessing(){useFastGpuImageProcessing=true;}
    ~ScopedGpuImageProcessing(){useFastGpuImageProcessing=previous;}
    ScopedGpuImageProcessing(const ScopedGpuImageProcessing&)=delete;
    ScopedGpuImageProcessing& operator=(const ScopedGpuImageProcessing&)=delete;
};
}
