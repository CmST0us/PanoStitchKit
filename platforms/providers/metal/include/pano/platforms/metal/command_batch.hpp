#pragma once
#include <functional>
#include <memory>
#include <mutex>
#include <vector>
#include <string>
#include "pano/contracts/resource.hpp"
#include "pano/platforms/metal/context.hpp"
namespace pano::platforms::metal {
// One command chain, capped at four appended stages. The context must outlive
// completion (holdOwner can pin its owner). Producers retain the batch; completions and pool
// annotations refer to it weakly, avoiding lease/completion ownership cycles.
class MetalCommandBatch : public std::enable_shared_from_this<MetalCommandBatch> {
public:
    static Result<std::shared_ptr<MetalCommandBatch>> create(MetalContext&, std::string label = "Metal postprocess batch");
    ~MetalCommandBatch();
    Completion completion() const;
    Result<bool> append(const std::function<Status(void*)>&, bool finish = false);
    Status finish();
    void hold(ResourceLease);
    void holdOwner(std::shared_ptr<void>);
private:
    struct Signal;
    explicit MetalCommandBatch(MetalContext&);
    Status completeLocked();
    Status settle(Status);
    CompletionState poll();
    std::string label_;
    MetalContext* context_;
    RetainedMetalObject command_;
    std::shared_ptr<Signal> signal_;
    std::vector<ResourceLease> leases_;
    std::vector<std::shared_ptr<void>> owners_;
    std::mutex mutex_;
    bool closed_ = false, submitted_ = false;
    std::size_t stages_ = 0;
};
}
