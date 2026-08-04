#include <cstdlib>
#include <iostream>
#include <string>

#include "panostitchkit/osv_frame_scheduler.hpp"

namespace {

using panostitchkit::DecodedVideoFrame;
using panostitchkit::OsvCamera;
using panostitchkit::OsvDualCameraFrameScheduler;
using panostitchkit::VideoCodecTime;

[[noreturn]] void fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

VideoCodecTime pts(std::int64_t value) {
    return VideoCodecTime{value, 30000};
}

DecodedVideoFrame frame(std::int64_t value) {
    DecodedVideoFrame result;
    result.pts = pts(value);
    result.duration = pts(1001);
    return result;
}

void registerPair(OsvDualCameraFrameScheduler* scheduler,
                  std::int64_t value) {
    expect(scheduler->registerSubmittedFrame(
               OsvCamera::camera01_slave, pts(value)).ok(),
           "登记 slave PTS 失败");
    expect(scheduler->registerSubmittedFrame(
               OsvCamera::camera00_master, pts(value)).ok(),
           "登记 master PTS 失败");
}

void testOutOfOrderCallbacksRemainOrdered() {
    OsvDualCameraFrameScheduler scheduler;
    registerPair(&scheduler, 0);
    registerPair(&scheduler, 1001);

    expect(scheduler.pushDecodedFrame(OsvCamera::camera01_slave,
                                      frame(1001)).ok(),
           "乱序 slave 后帧入队失败");
    expect(scheduler.pushDecodedFrame(OsvCamera::camera00_master,
                                      frame(0)).ok(),
           "master 首帧入队失败");
    expect(scheduler.pushDecodedFrame(OsvCamera::camera00_master,
                                      frame(1001)).ok(),
           "master 后帧入队失败");
    auto blocked = scheduler.popReady();
    expect(blocked && !blocked.value().has_value(),
           "调度器越过缺失的较早 slave 帧输出了后帧");

    expect(scheduler.pushDecodedFrame(OsvCamera::camera01_slave,
                                      frame(0)).ok(),
           "slave 首帧入队失败");
    auto first = scheduler.popReady();
    expect(first && first.value().has_value() &&
               first.value()->pts.value == 0,
           "首个输出 PTS 不是 0");
    auto second = scheduler.popReady();
    expect(second && second.value().has_value() &&
               second.value()->pts.value == 1001,
           "第二个输出 PTS 不是 1001");
    expect(scheduler.endInput(OsvCamera::camera01_slave).ok() &&
               scheduler.endInput(OsvCamera::camera00_master).ok(),
           "正常 EOF 标记失败");
    expect(scheduler.finish().ok() && scheduler.finished() &&
               scheduler.emittedPairCount() == 2U,
           "正常乱序序列没有完成");
}

void testDuplicatePtsFailsClosed() {
    OsvDualCameraFrameScheduler scheduler;
    expect(scheduler.registerSubmittedFrame(
               OsvCamera::camera01_slave, pts(0)).ok(),
           "首次登记失败");
    expect(!scheduler.registerSubmittedFrame(
                OsvCamera::camera01_slave, pts(0)),
           "重复输入 PTS 没有失败");
    expect(scheduler.failed(), "重复 PTS 后未进入失败态");

    OsvDualCameraFrameScheduler decoded_duplicate;
    registerPair(&decoded_duplicate, 0);
    expect(decoded_duplicate.pushDecodedFrame(
               OsvCamera::camera01_slave, frame(0)).ok(),
           "首次解码输出入队失败");
    expect(!decoded_duplicate.pushDecodedFrame(
                OsvCamera::camera01_slave, frame(0)),
           "重复解码输出 PTS 没有失败");

    OsvDualCameraFrameScheduler emitted_duplicate;
    registerPair(&emitted_duplicate, 0);
    expect(emitted_duplicate.pushDecodedFrame(
               OsvCamera::camera01_slave, frame(0)).ok() &&
               emitted_duplicate.pushDecodedFrame(
                   OsvCamera::camera00_master, frame(0)).ok(),
           "emit 后重复 fixture 入队失败");
    auto emitted = emitted_duplicate.popReady();
    expect(emitted && emitted.value().has_value(),
           "emit 后重复 fixture 没有输出首对");
    expect(!emitted_duplicate.pushDecodedFrame(
                OsvCamera::camera01_slave, frame(0)),
           "已经 emit 的 PTS 再次回调没有立即失败");
}

void testMissingEyeFailsClosed() {
    OsvDualCameraFrameScheduler scheduler;
    expect(scheduler.registerSubmittedFrame(
               OsvCamera::camera01_slave, pts(0)).ok(),
           "登记 slave 首帧失败");
    expect(!scheduler.registerSubmittedFrame(
                OsvCamera::camera00_master, pts(1001)),
           "两眼错位 PTS 没有立即失败");

    OsvDualCameraFrameScheduler eof_missing_eye;
    expect(eof_missing_eye.registerSubmittedFrame(
               OsvCamera::camera01_slave, pts(0)).ok(),
           "登记 EOF 缺眼 fixture 失败");
    expect(!eof_missing_eye.endInput(OsvCamera::camera00_master),
           "master EOF 缺失对应 PTS 没有失败");
}

void testEofWithMissingDecodedFrameFails() {
    OsvDualCameraFrameScheduler scheduler;
    registerPair(&scheduler, 0);
    expect(scheduler.endInput(OsvCamera::camera01_slave).ok() &&
               scheduler.endInput(OsvCamera::camera00_master).ok(),
           "EOF 标记失败");
    expect(scheduler.pushDecodedFrame(OsvCamera::camera01_slave,
                                      frame(0)).ok(),
           "EOF 后异步 slave 输出不应被拒绝");
    auto ready = scheduler.popReady();
    expect(ready && !ready.value().has_value(),
           "缺 master 时错误输出了 frame pair");
    expect(!scheduler.finish(), "EOF 缺解码眼时 finish 没有失败");
}

void testCleanEmptyEof() {
    OsvDualCameraFrameScheduler scheduler;
    expect(scheduler.endInput(OsvCamera::camera01_slave).ok() &&
               scheduler.endInput(OsvCamera::camera00_master).ok(),
           "空流 EOF 标记失败");
    expect(scheduler.finish().ok(), "空流 EOF 应可正常完成");
}

void testUnregisteredOutputFails() {
    OsvDualCameraFrameScheduler scheduler;
    expect(!scheduler.pushDecodedFrame(OsvCamera::camera01_slave,
                                       frame(0)),
           "未登记的解码输出没有失败");
}

void testInvalidCameraEnumFails() {
    const auto invalid = static_cast<OsvCamera>(99);
    OsvDualCameraFrameScheduler submitted;
    expect(!submitted.registerSubmittedFrame(invalid, pts(0)) &&
               submitted.failed(),
           "非法 camera 枚举被当作 master 登记");

    OsvDualCameraFrameScheduler decoded;
    expect(!decoded.pushDecodedFrame(invalid, frame(0)) && decoded.failed(),
           "非法 camera 枚举被当作 master 解码输出");

    OsvDualCameraFrameScheduler ended;
    expect(!ended.endInput(invalid) && ended.failed(),
           "非法 camera 枚举被当作 master EOF");
}

}  // namespace

int main() {
    testOutOfOrderCallbacksRemainOrdered();
    testDuplicatePtsFailsClosed();
    testMissingEyeFailsClosed();
    testEofWithMissingDecodedFrameFails();
    testCleanEmptyEof();
    testUnregisteredOutputFails();
    testInvalidCameraEnumFails();
    std::cout << "osv_frame_scheduler tests passed\n";
    return 0;
}
