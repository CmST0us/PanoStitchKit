#include "../src/internal/mpp_p010_pool.hpp"
#include <algorithm>
#include <atomic>
#include <iostream>
#include <thread>
#include <vector>

using panostitchkit::internal::MppP010Pool;
int main(){
    MppP010Pool pool;
    auto original=pool.acquire(32,16);
    std::fill(original->y_plane.begin(),original->y_plane.end(),0xabc0);
    std::fill(original->uv_plane.begin(),original->uv_plane.end(),0x1240);
    original->pts={123,50};
    auto retained=original;
    auto* storage=original->y_plane.data();
    original.reset();
    auto next=pool.acquire(32,16);
    if(next->y_plane.data()==storage || retained->y_plane[0]!=0xabc0)return 1;
    // Keep next live, so only retained's storage is available to recycle.
    retained.reset();
    auto recycled=pool.acquire(32,16);
    if(recycled->y_plane.data()!=storage || recycled->pts.valid() ||
       recycled->y_plane[0]!=0xabc0 || recycled->uv_plane[0]!=0x1240)return 2;
    recycled.reset();
    auto resized=pool.acquire(8,4);
    if(resized->width!=8 || resized->height!=4 || resized->y_plane.size()!=32 || resized->uv_plane.size()!=16)return 3;
    // Concurrent shared_ptr destruction and acquisition must not return a live
    // frame. Each thread fills both planes, yields, then checks its own values.
    std::vector<std::thread> threads;
    std::atomic<bool> bad{false};
    for(unsigned t=0;t<4;++t)threads.emplace_back([&,t]{
        for(unsigned i=0;i<1000;++i){
            auto frame=pool.acquire(64,32);
            const auto marker=std::uint16_t((t+1)*1000+i);
            std::fill(frame->y_plane.begin(),frame->y_plane.end(),marker);
            std::fill(frame->uv_plane.begin(),frame->uv_plane.end(),marker);
            std::this_thread::yield();
            if(!std::all_of(frame->y_plane.begin(),frame->y_plane.end(),[&](auto v){return v==marker;}) ||
               !std::all_of(frame->uv_plane.begin(),frame->uv_plane.end(),[&](auto v){return v==marker;}))bad=true;
        }
    });
    for(auto& thread:threads)thread.join();
    if(bad)return 4;
    std::shared_ptr<panostitchkit::P010Frame> survivor;
    {
        MppP010Pool temporary;
        survivor=temporary.acquire(16,8);
        survivor->y_plane[0]=0xffc0;
    }
    if(survivor->y_plane[0]!=0xffc0)return 5;
    std::thread late_release([frame=std::move(survivor)]() mutable {frame.reset();});
    late_release.join();
    std::cout<<"MPP P010 pool: retained ownership, storage reuse, resize, concurrent release and decoder lifetime passed\n";
}
