#include "pano/platforms/metal/command_batch.hpp"
#include "pano/platforms/metal/render_pass.hpp"
namespace pano::platforms::metal {
struct MetalCommandBatch::Signal : CompletionSource {
    std::weak_ptr<MetalCommandBatch> batch;
    Status wait() const override {
        if(auto p=batch.lock())return p->finish();
        return CompletionSource::wait();
    }
    CompletionState state() const noexcept override {
        if(auto p=batch.lock()) {
            try { return p->poll(); } catch(...) { return CompletionSource::state(); }
        }
        return CompletionSource::state();
    }
};
MetalCommandBatch::MetalCommandBatch(MetalContext& ctx)
    : context_(&ctx), command_(ctx.runtime()), signal_(std::make_shared<Signal>()) {}
Result<std::shared_ptr<MetalCommandBatch>> MetalCommandBatch::create(MetalContext& ctx, std::string label) {
    auto batch=std::shared_ptr<MetalCommandBatch>(new MetalCommandBatch(ctx));
    batch->label_=std::move(label);
    AutoreleasePool pool(ctx.runtime());
    void* command=ctx.runtime().send<void*>(ctx.commandQueue(),"commandBuffer");
    if(!command)return makeError(domain::platform,ErrorCode::unsupported,"Cannot create Metal command batch");
    ctx.runtime().send<void>(command,"retain");batch->command_.reset(command);
    batch->signal_->batch=batch;
    return batch;
}
MetalCommandBatch::~MetalCommandBatch() { if(command_.get())(void)finish(); }
Completion MetalCommandBatch::completion() const { return Completion{signal_}; }
Status MetalCommandBatch::settle(Status status) {
    closed_=true;
    if(status)signal_->signalReady();else signal_->signalFailed(status.error());
    command_.reset();leases_.clear();owners_.clear();
    return status;
}
Status MetalCommandBatch::completeLocked() {
    if(closed_)return signal_->CompletionSource::wait();
    if(!submitted_)return settle(commitAndWait(context_->runtime(),command_.get(),label_.c_str()));
    context_->runtime().send<void>(command_.get(),"waitUntilCompleted");
    auto error=context_->runtime().send<void*>(command_.get(),"error");
    if(error)return settle(makeError(domain::platform,ErrorCode::deviceLost,errorDescription(context_->runtime(),error)));
    return settle(success());
}
Status MetalCommandBatch::finish() { std::lock_guard lock(mutex_);return completeLocked(); }
CompletionState MetalCommandBatch::poll() {
    std::lock_guard lock(mutex_);
    if(!closed_) {
        if(!submitted_) {context_->runtime().send<void>(command_.get(),"commit");submitted_=true;}
        auto status=context_->runtime().send<unsigned long long>(command_.get(),"status");
        if(status==4||status==5)(void)completeLocked();
    }
    return signal_->CompletionSource::state();
}
Result<bool> MetalCommandBatch::append(const std::function<Status(void*)>& encode,bool finishNow) {
    std::lock_guard lock(mutex_);
    // Bound deferred chains even when a caller repeatedly feeds outputs back in.
    if(closed_||submitted_||stages_>=4) {
        if(auto s=completeLocked();!s)return std::move(s).error();
        return false;
    }
    if(auto s=encode(command_.get());!s)return settle(std::move(s)).error();
    ++stages_;
    if(finishNow)if(auto s=completeLocked();!s)return std::move(s).error();
    return true;
}
void MetalCommandBatch::hold(ResourceLease lease) {
    std::lock_guard lock(mutex_);if(!closed_)leases_.push_back(std::move(lease));
}
void MetalCommandBatch::holdOwner(std::shared_ptr<void> owner) {
    std::lock_guard lock(mutex_);if(!closed_)owners_.push_back(std::move(owner));
}
}
