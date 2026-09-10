#pragma once
#include "panostitchkit/pano_rect.hpp"
#include <memory>
#include <utility>

namespace panostitchkit::internal {
// Internal opt-in for an owner's immutable mask pair. The owner creates a new
// identity on replacement/reset and joins users before changing either mask.
// Public mutable mask calls outside this scope still compare their full bytes.
class PanoMaskSnapshotScope {
    inline static thread_local const PanoMaskSnapshotScope* current_=nullptr;
    const PanoMaskSnapshotScope* previous_=current_;
    const DjiPanoRectMaskPair* masks_;
    std::shared_ptr<const void> identity_;
public:
    PanoMaskSnapshotScope(const DjiPanoRectMaskPair& masks,std::shared_ptr<const void> identity)
        :masks_(&masks),identity_(std::move(identity)){current_=this;}
    ~PanoMaskSnapshotScope(){current_=previous_;}
    PanoMaskSnapshotScope(const PanoMaskSnapshotScope&)=delete;
    PanoMaskSnapshotScope& operator=(const PanoMaskSnapshotScope&)=delete;
    static std::shared_ptr<const void> identityFor(const DjiPanoRectSrgbMask& mask){
        if(current_ && (&mask==&current_->masks_->camera_0_master || &mask==&current_->masks_->camera_1_slave))
            return current_->identity_;
        return {};
    }
};
}
