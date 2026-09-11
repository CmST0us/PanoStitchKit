#pragma once

// 一帧的多路观测。
//
// 旧接口用两个同类型参数的先后顺序表示 master/slave，调用方必须记住
// "先 slave 后 master"这类约定，传反了不会报错，只会得到一张接缝错位的
// 全景图。这里每一路观测都由 CameraID 标记，顺序不承载语义。

#include <optional>
#include <vector>

#include "pano/contracts/image.hpp"
#include "pano/core/identifiers.hpp"
#include "pano/core/time.hpp"

namespace pano {

// 一路相机在某一时刻的观测。
struct CameraObservation {
    CameraID camera;
    MediaTime presentationTime;
    ImageSurface image;
    // 这一帧的时长。
    //
    // 解码器手里有它（`DecodedPicture::duration`），而观测一度把它丢掉。
    // 计划以编码结束时那是个真的洞：编码器拿不到时长就只能自己按帧率假设一个，
    // 而变帧率的素材上那个假设是错的。**丢字段的地方不会报错**，所以它在这里。
    MediaTime duration;
};

// 同一采集时刻的完整观测集合。构造后不可变。
class FrameSet {
public:
    FrameSet() = default;
    FrameSet(FrameID id, std::vector<CameraObservation> observations)
        : id_(id), observations_(std::move(observations)) {}

    const FrameID& id() const noexcept { return id_; }
    const std::vector<CameraObservation>& observations() const noexcept {
        return observations_;
    }
    std::size_t cameraCount() const noexcept { return observations_.size(); }

    // 按 CameraID 取观测。缺该路时返回 nullptr——不返回"第 0 路"。
    const CameraObservation* observation(CameraID camera) const noexcept;

private:
    FrameID id_;
    std::vector<CameraObservation> observations_;
};

}  // namespace pano
