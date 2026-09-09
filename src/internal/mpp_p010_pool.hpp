#pragma once
#include "panostitchkit/video_toolbox_codec.hpp"
#include <array>
#include <memory>
#include <mutex>

namespace panostitchkit::internal {
// Cache only released frames. Consumers may retain frames or release them on
// another thread, including after the decoder has been destroyed. Two cached
// frames bound retained storage; live consumer frames are never recycled.
class MppP010Pool {
    struct State {
        std::mutex mutex;
        std::array<std::unique_ptr<P010Frame>,2> cached;
    };
    std::shared_ptr<State> state_=std::make_shared<State>();
public:
    MppP010Pool()=default;
    MppP010Pool(const MppP010Pool&)=delete;
    MppP010Pool& operator=(const MppP010Pool&)=delete;

    // The decoder validates geometry before calling. Plane contents are not
    // cleared on reuse: it must overwrite every component before publishing.
    std::shared_ptr<P010Frame> acquire(std::uint32_t width,std::uint32_t height){
        std::unique_ptr<P010Frame> frame;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            for(auto& cached:state_->cached)if(cached){frame=std::move(cached);break;}
        }
        if(!frame)frame=std::make_unique<P010Frame>();
        frame->width=width;frame->height=height;
        frame->pts={};frame->duration={};frame->color={};
        frame->pixel_format=VideoToolboxPixelFormat::p010_video_range;
        frame->y_plane.resize(std::size_t(width)*height);
        frame->uv_plane.resize(std::size_t(width)*(height/2));
        return std::shared_ptr<P010Frame>(frame.release(),
            [weak=std::weak_ptr<State>(state_)](P010Frame* returned) noexcept {
                std::unique_ptr<P010Frame> owned(returned);
                if(auto state=weak.lock()){
                    std::lock_guard<std::mutex> lock(state->mutex);
                    for(auto& cached:state->cached)if(!cached){cached=std::move(owned);break;}
                }
            });
    }
};
} // namespace panostitchkit::internal
