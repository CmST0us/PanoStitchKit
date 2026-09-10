// 身份的契约：强类型不可混用，缺失与零可区分，帧序连续性可判定。

#include <iostream>
#include <type_traits>
#include <unordered_map>

#include "pano/core/identifiers.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

void testStrongTyping() {
    // 不同标签的 ID 之间不可互相构造，也不可比较。把相机号当 stage 号
    // 传进去应当在编译期失败。
    static_assert(!std::is_convertible_v<CameraID, StageID>);
    static_assert(!std::is_convertible_v<StageID, CameraID>);
    static_assert(!std::is_constructible_v<CameraID, StageID>);
    // 也不能从裸整数隐式构造。
    static_assert(!std::is_convertible_v<std::uint32_t, CameraID>);
    static_assert(std::is_constructible_v<CameraID, std::uint32_t>);
}

void testMissingIsNotZero() {
    // 默认构造表示"未指定"，它与任何已指定的身份都不同。
    CHECK(!CameraID{}.valid());
    CHECK(!ClipID{}.valid());
    CHECK(CameraID{1}.valid());
    CHECK(CameraID{} != CameraID{1});
}

void testFrameSequencing() {
    const ClipID clip{7};
    const Epoch epoch{1};
    const FrameID first{clip, epoch, 0};
    const FrameID second{clip, epoch, 1};
    const FrameID third{clip, epoch, 2};

    CHECK(second.follows(first));
    CHECK(third.follows(second));
    CHECK(!third.follows(first));      // 跳帧不是"连续"
    CHECK(!first.follows(second));     // 倒退不是"连续"
    CHECK(first.next() == second);

    // seek 或算法切换建立新 epoch。新 epoch 的 0 帧不接续旧 epoch 的末帧，
    // 即使 sequence 看起来是连着的。
    const FrameID after_seek{clip, Epoch{2}, 0};
    CHECK(!after_seek.follows(third));
    CHECK(!after_seek.sameSequenceAs(third));

    // 不同 clip 之间同样没有连续性。
    const FrameID other_clip{ClipID{8}, epoch, 1};
    CHECK(!other_clip.follows(first));
    CHECK(!other_clip.sameSequenceAs(first));
}

void testHashable() {
    std::unordered_map<FrameID, int> seen;
    const FrameID frame{ClipID{1}, Epoch{1}, 42};
    seen[frame] = 1;
    CHECK(seen.count(frame) == 1);
    CHECK(seen.count(FrameID{ClipID{1}, Epoch{2}, 42}) == 0);

    std::unordered_map<CameraID, int> cameras;
    cameras[CameraID{3}] = 1;
    CHECK(cameras.count(CameraID{3}) == 1);
}

void testDescribe() {
    const std::string text = describe(FrameID{ClipID{1}, Epoch{2}, 3});
    CHECK(text.find("clip1") != std::string::npos);
    CHECK(text.find("epoch2") != std::string::npos);
    CHECK(text.find('3') != std::string::npos);
}

}  // namespace

int main() {
    testStrongTyping();
    testMissingIsNotZero();
    testFrameSequencing();
    testHashable();
    testDescribe();

    if (failures != 0) {
        std::cerr << failures << " identifier assertion(s) failed\n";
        return 1;
    }
    std::cout << "identifier contracts passed\n";
    return 0;
}
