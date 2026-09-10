// 配对契约：按 PTS 而非到达顺序、缺眼必须报错、重复时间戳必须报错、
// EOS 后残留即缺眼、容差必须显式声明。

#include <iostream>

#include "pano/runtime/frame_joiner.hpp"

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

constexpr CameraID kLeft{1};
constexpr CameraID kRight{2};
constexpr ClipID kClip{1};
constexpr Epoch kEpoch{1};

MediaTime pts(std::int64_t value) {
    return MediaTime::makeUnchecked(value, 90000, clocks::presentation);
}

CameraObservation observation(CameraID camera, std::int64_t time) {
    return CameraObservation{camera, pts(time), ImageSurface{}};
}

FrameJoiner makeJoiner(JoinPolicy policy = {}) {
    return FrameJoiner{kClip, kEpoch, {kLeft, kRight}, policy};
}

void testPairsByTimeNotArrivalOrder() {
    FrameJoiner joiner = makeJoiner();
    // 解码器重排：右路先吐出第 0 帧和第 1 帧，左路才开始。
    CHECK(joiner.submit(observation(kRight, 0)).hasValue());
    CHECK(joiner.submit(observation(kRight, 1800)).hasValue());
    auto incomplete = joiner.tryJoin();
    CHECK(incomplete.hasValue() && !incomplete.value().has_value());

    CHECK(joiner.submit(observation(kLeft, 0)).hasValue());
    auto first = joiner.tryJoin();
    CHECK(first.hasValue() && first.value().has_value());
    if (first && first.value()) {
        const FrameSet& set = *first.value();
        CHECK(set.id().sequence == 0);
        CHECK(set.cameraCount() == 2);
        // 观测按 CameraID 取，不按位置。
        CHECK(set.observation(kLeft) != nullptr);
        CHECK(set.observation(kRight) != nullptr);
        CHECK(set.observation(CameraID{3}) == nullptr);
    }

    CHECK(joiner.submit(observation(kLeft, 1800)).hasValue());
    auto second = joiner.tryJoin();
    CHECK(second.hasValue() && second.value().has_value());
    if (second && second.value()) CHECK(second.value()->id().sequence == 1);
    CHECK(joiner.joinedCount() == 2);
}

void testMissingEyeIsAnError() {
    FrameJoiner joiner = makeJoiner();
    // 左路缺了 1800 这一刻，直接给出 3600。
    CHECK(joiner.submit(observation(kRight, 1800)).hasValue());
    CHECK(joiner.submit(observation(kLeft, 3600)).hasValue());
    auto joined = joiner.tryJoin();
    // 严格配对下这是错误，不是"跳过这一帧继续"。
    CHECK(!joined);
    if (!joined) CHECK(joined.error().code() == ErrorCode::invalidFormat);
}

void testDuplicateTimestampIsRejected() {
    FrameJoiner joiner = makeJoiner();
    CHECK(joiner.submit(observation(kLeft, 1800)).hasValue());
    // 同一路的同一时刻出现两次：上游有问题，静默覆盖只会推迟暴露。
    auto duplicate = joiner.submit(observation(kLeft, 1800));
    CHECK(!duplicate.hasValue());
    if (!duplicate) CHECK(duplicate.error().code() == ErrorCode::invalidFormat);

    // 不同 timescale 表示的同一时刻同样算重复。
    FrameJoiner other = makeJoiner();
    CHECK(other.submit(CameraObservation{
                           kLeft, MediaTime::makeUnchecked(1, 2, clocks::presentation),
                           ImageSurface{}})
              .hasValue());
    CHECK(!other.submit(CameraObservation{
                            kLeft,
                            MediaTime::makeUnchecked(45000, 90000,
                                                     clocks::presentation),
                            ImageSurface{}})
               .hasValue());
}

void testUnknownCameraIsRejected() {
    FrameJoiner joiner = makeJoiner();
    auto rejected = joiner.submit(observation(CameraID{9}, 0));
    CHECK(!rejected.hasValue());
    if (!rejected) CHECK(rejected.error().code() == ErrorCode::invalidArgument);
}

void testBacklogIsBounded() {
    JoinPolicy policy;
    policy.maxPending = 2;
    FrameJoiner joiner = makeJoiner(policy);
    CHECK(joiner.submit(observation(kRight, 0)).hasValue());
    CHECK(joiner.submit(observation(kRight, 1800)).hasValue());
    // 另一路一直没来，积压到上限就必须报错，而不是无界缓存。
    auto overflow = joiner.submit(observation(kRight, 3600));
    CHECK(!overflow.hasValue());
    if (!overflow) CHECK(overflow.error().code() == ErrorCode::wouldBlock);
    CHECK(joiner.pendingCount(kRight) == 2);
    CHECK(joiner.pendingCount(kLeft) == 0);
}

void testEndOfStreamDetectsLeftovers() {
    FrameJoiner joiner = makeJoiner();
    CHECK(joiner.submit(observation(kLeft, 0)).hasValue());
    CHECK(joiner.submit(observation(kRight, 0)).hasValue());
    auto joined = joiner.tryJoin();
    CHECK(joined.hasValue() && joined.value().has_value());
    // 两路都排空后没有残留：正常结束。
    CHECK(joiner.endOfStream().hasValue());

    FrameJoiner unbalanced = makeJoiner();
    CHECK(unbalanced.submit(observation(kRight, 0)).hasValue());
    // 右路多出一帧而左路没有：这就是缺眼，必须报错而不是当作正常结束。
    auto leftover = unbalanced.endOfStream();
    CHECK(!leftover.hasValue());
    if (!leftover) CHECK(leftover.error().code() == ErrorCode::invalidFormat);
    // EOS 之后不再接收观测。
    CHECK(!unbalanced.submit(observation(kLeft, 0)).hasValue());
}

void testToleranceMustBeDeclared() {
    // 默认严格：相差一个 tick 也不配对。
    FrameJoiner strict = makeJoiner();
    CHECK(strict.submit(observation(kLeft, 1800)).hasValue());
    CHECK(strict.submit(observation(kRight, 1801)).hasValue());
    CHECK(!strict.tryJoin());

    // 显式声明容差后才允许。这不是"更宽容一点"的默认值。
    JoinPolicy tolerant;
    tolerant.tolerance = pts(2);
    FrameJoiner relaxed = makeJoiner(tolerant);
    CHECK(relaxed.submit(observation(kLeft, 1800)).hasValue());
    CHECK(relaxed.submit(observation(kRight, 1801)).hasValue());
    auto joined = relaxed.tryJoin();
    CHECK(joined.hasValue() && joined.value().has_value());

    // 超出容差仍然报错。
    FrameJoiner limited = makeJoiner(tolerant);
    CHECK(limited.submit(observation(kLeft, 1800)).hasValue());
    CHECK(limited.submit(observation(kRight, 1810)).hasValue());
    CHECK(!limited.tryJoin());
}

void testInvalidTimeIsRejected() {
    FrameJoiner joiner = makeJoiner();
    // 未初始化的时间不是"零时刻"。
    auto rejected = joiner.submit(
        CameraObservation{kLeft, MediaTime{}, ImageSurface{}});
    CHECK(!rejected.hasValue());
}

}  // namespace

int main() {
    testPairsByTimeNotArrivalOrder();
    testMissingEyeIsAnError();
    testDuplicateTimestampIsRejected();
    testUnknownCameraIsRejected();
    testBacklogIsBounded();
    testEndOfStreamDetectsLeftovers();
    testToleranceMustBeDeclared();
    testInvalidTimeIsRejected();

    if (failures != 0) {
        std::cerr << failures << " frame joiner assertion(s) failed\n";
        return 1;
    }
    std::cout << "frame joiner contracts passed\n";
    return 0;
}
