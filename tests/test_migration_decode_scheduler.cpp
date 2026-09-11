// 迁移等价性对照：解码调度的有序屏障。
//
// 这一层没有像素，只有**决策**：哪些帧对应该出现、以什么顺序出现、哪些输入
// 组合必须让实例永久失败。所以对照扫的是操作序列——两边喂同一串
// register / push / pop / endInput / finish，逐步比较成败与输出顺序。
//
// 光比对"最后都成功了"是不够的：这个组件的价值几乎全在拒绝上。只看输出的
// 配对器在一路缺帧时会让另一路的后续帧和更晚的帧配上，整段视频从那一帧起
// 两眼错开——画面仍然合理，接缝却全程偏。所以每一种失败模式都单独列用例，
// 并统计真的触发了几种。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "panostitchkit/osv_frame_scheduler.hpp"

#include "pano/runtime/decode_scheduler.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

constexpr pano::CameraID kSlave{1};
constexpr pano::CameraID kMaster{2};
const pano::ClipID kClip{7};
const pano::Epoch kEpoch{1};

// 两侧各跑一遍同一串操作，逐步比较。
struct Pair {
    panostitchkit::OsvDualCameraFrameScheduler legacy;
    pano::DecodeScheduler migrated{kClip, kEpoch, {kSlave, kMaster}};

    // slot 0 = slave、1 = master，与旧实现的约定一致。
    bool registerSubmitted(std::size_t slot, std::int64_t value,
                           std::int32_t timescale, const std::string& label) {
        const auto camera = slot == 0U
                                ? panostitchkit::OsvCamera::camera01_slave
                                : panostitchkit::OsvCamera::camera00_master;
        const bool want =
            legacy.registerSubmittedFrame(camera, {value, timescale}).ok();
        const auto time = pano::MediaTime::makeUnchecked(value, timescale,
                                                         pano::clocks::presentation);
        const bool got = static_cast<bool>(migrated.registerSubmitted(
            slot == 0U ? kSlave : kMaster, time));
        check(want == got, label + "：登记的成败一致");
        return want;
    }

    bool pushDecoded(std::size_t slot, std::int64_t value,
                     std::int32_t timescale, const std::string& label) {
        const auto camera = slot == 0U
                                ? panostitchkit::OsvCamera::camera01_slave
                                : panostitchkit::OsvCamera::camera00_master;
        panostitchkit::DecodedVideoFrame frame;
        frame.pts = {value, timescale};
        const bool want = legacy.pushDecodedFrame(camera, std::move(frame)).ok();
        pano::CameraObservation observation;
        observation.camera = slot == 0U ? kSlave : kMaster;
        observation.presentationTime = pano::MediaTime::makeUnchecked(
            value, timescale, pano::clocks::presentation);
        const bool got = static_cast<bool>(
            migrated.pushDecoded(observation.camera, std::move(observation)));
        check(want == got, label + "：解码输出的成败一致");
        return want;
    }

    // 返回取到的 PTS（取不到时为空）。
    std::optional<std::int64_t> popReady(const std::string& label) {
        auto want = legacy.popReady();
        auto got = migrated.popReady();
        check(want.ok() == static_cast<bool>(got), label + "：取帧的成败一致");
        if (!want.ok() || !got) return std::nullopt;
        check(want.value().has_value() == got.value().has_value(),
              label + "：是否取到帧一致");
        if (!want.value().has_value() || !got.value().has_value()) {
            return std::nullopt;
        }
        const auto& observations = got.value()->observations();
        check(observations.size() == 2U, label + "：帧对含两路观测");
        // **按有理数比，不按数值比。** 新的 FrameSet 每路各带自己的
        // presentationTime，两路 timescale 不同时数值当然不同；旧结构只有一个
        // PTS。要比的是"同一时刻"，不是"同一对整数"。
        bool sameTime = true;
        for (const auto& observation : observations) {
            const auto left =
                static_cast<__int128>(observation.presentationTime.value()) *
                want.value()->pts.timescale;
            const auto right = static_cast<__int128>(want.value()->pts.value) *
                               observation.presentationTime.timescale();
            if (left != right) sameTime = false;
        }
        check(sameTime, label + "：取到的时刻一致");
        // 两路必须都在，且 CameraID 没有互换。
        check(got.value()->observation(kSlave) != nullptr &&
                  got.value()->observation(kMaster) != nullptr,
              label + "：两路都能按 CameraID 取到");
        return want.value()->pts.value;
    }

    bool endInput(std::size_t slot, const std::string& label) {
        const auto camera = slot == 0U
                                ? panostitchkit::OsvCamera::camera01_slave
                                : panostitchkit::OsvCamera::camera00_master;
        const bool want = legacy.endInput(camera).ok();
        const bool got =
            static_cast<bool>(migrated.endInput(slot == 0U ? kSlave : kMaster));
        check(want == got, label + "：EOF 的成败一致");
        return want;
    }

    bool finish(const std::string& label) {
        const bool want = legacy.finish().ok();
        const bool got = static_cast<bool>(migrated.finish());
        check(want == got, label + "：finish 的成败一致");
        check(legacy.failed() == migrated.failed(), label + "：失败标记一致");
        check(legacy.finished() == migrated.finished(), label + "：完成标记一致");
        check(legacy.emittedPairCount() == migrated.emittedCount(),
              label + "：已输出帧对数一致");
        check(legacy.pendingDecodedFrameCount() == migrated.pendingDecodedCount(),
              label + "：待配对解码帧数一致");
        return want;
    }
};

}  // namespace

int main() {
    std::printf("解码调度的迁移对照\n");

    std::set<std::string> triggeredFailures;
    std::size_t emittedTotal = 0;

    // ---- 正常路径：解码乱序到达 ----
    {
        Pair pair;
        const std::int64_t times[] = {0, 1001, 2002, 3003, 4004};
        for (std::int64_t value : times) {
            pair.registerSubmitted(0, value, 30000, "正常/登记 slave");
            pair.registerSubmitted(1, value, 30000, "正常/登记 master");
        }
        // 故意乱序：解码器会重排，这正是这个组件存在的理由。
        const int order[][2] = {{1, 2}, {0, 0}, {1, 0}, {0, 2}, {0, 1},
                                {1, 4}, {1, 1}, {0, 3}, {0, 4}, {1, 3}};
        std::vector<std::int64_t> emitted;
        for (const auto& step : order) {
            pair.pushDecoded(static_cast<std::size_t>(step[0]),
                             times[step[1]], 30000, "正常/解码输出");
            for (;;) {
                auto value = pair.popReady("正常/取帧");
                if (!value) break;
                emitted.push_back(*value);
            }
        }
        check(emitted.size() == 5U, "正常路径输出了五对");
        bool ascending = true;
        for (std::size_t index = 1; index < emitted.size(); ++index) {
            if (emitted[index] <= emitted[index - 1]) ascending = false;
        }
        check(ascending, "正常路径的输出 PTS 严格递增");
        emittedTotal += emitted.size();
        pair.endInput(0, "正常/EOF slave");
        pair.endInput(1, "正常/EOF master");
        check(pair.finish("正常/finish"), "正常路径 finish 成功");
    }

    // ---- 不同 timescale：交叉相乘比较 ----
    {
        Pair pair;
        // slave 用 30000、master 用 90000，同一时刻的数值不同。
        for (int index = 0; index < 4; ++index) {
            pair.registerSubmitted(0, index * 1001, 30000, "异 timescale/slave");
            pair.registerSubmitted(1, index * 3003, 90000, "异 timescale/master");
        }
        for (int index = 3; index >= 0; --index) {
            pair.pushDecoded(0, index * 1001, 30000, "异 timescale/解码 slave");
            pair.pushDecoded(1, index * 3003, 90000, "异 timescale/解码 master");
        }
        std::size_t count = 0;
        while (pair.popReady("异 timescale/取帧")) ++count;
        check(count == 4U, "不同 timescale 的四对都配上了");
        emittedTotal += count;
        pair.endInput(0, "异 timescale/EOF slave");
        pair.endInput(1, "异 timescale/EOF master");
        check(pair.finish("异 timescale/finish"), "不同 timescale 的 finish 成功");
    }

    // ---- 大时间戳：交叉相乘必须用更宽的中间类型 ----
    //
    // 比较是 `value × 另一路的 timescale`。timescale 取微秒（1,000,000）、
    // 时间走到 1e7 秒量级（约 116 天，设备 uptime 或墙钟派生的 PTS 会到这个
    // 量级）时，这个乘积就越过 int64 了。两边都用 128 位中间类型，所以结果
    // 仍然正确——把它换成 int64 会让排序在这一档整个乱掉。
    {
        Pair pair;
        const std::int64_t base = 10'000'000'000'000;  // 1e13 / 1e6 = 1e7 秒
        const std::int64_t step = 1'000'000;           // 1 秒
        for (int index = 0; index < 4; ++index) {
            pair.registerSubmitted(0, base + index * step, 1'000'000, "大时间戳/登记");
            pair.registerSubmitted(1, base + index * step, 1'000'000, "大时间戳/登记");
        }
        for (int index = 3; index >= 0; --index) {
            pair.pushDecoded(0, base + index * step, 1'000'000, "大时间戳/解码");
            pair.pushDecoded(1, base + index * step, 1'000'000, "大时间戳/解码");
        }
        std::vector<std::int64_t> emitted;
        for (;;) {
            auto value = pair.popReady("大时间戳/取帧");
            if (!value) break;
            emitted.push_back(*value);
        }
        check(emitted.size() == 4U, "大时间戳的四对都配上了");
        bool ascending = true;
        for (std::size_t index = 1; index < emitted.size(); ++index) {
            if (emitted[index] <= emitted[index - 1]) ascending = false;
        }
        check(ascending, "大时间戳下输出仍然严格递增");
        emittedTotal += emitted.size();
        pair.endInput(0, "大时间戳/EOF");
        pair.endInput(1, "大时间戳/EOF");
        check(pair.finish("大时间戳/finish"), "大时间戳的 finish 成功");
    }

    // 上面那组虽然乘积已经越过 int64，但两个值挨得近、**同向回绕**，相对顺序
    // 反而保住了——把中间类型换成 int64 跑对照是 0 处失败。真正会出错的是两个
    // 乘积**分别落在回绕边界两侧**的时候，所以这里专门取那一对：
    // 9'223'372'036'000 × 1e6 刚好在 int64 上界之内，再往后一帧就越过去了。
    //
    // 这两个值不是杜撰的：timescale 取微秒时它们对应约 106.7 天，正是设备
    // uptime 派生的 PTS 会走到的量级。
    {
        Pair pair;
        const std::int64_t justUnder = 9'223'372'036'000;
        const std::int64_t justOver = 9'223'372'037'000;
        pair.registerSubmitted(0, justUnder, 1'000'000, "回绕边界/登记");
        pair.registerSubmitted(1, justUnder, 1'000'000, "回绕边界/登记");
        pair.registerSubmitted(0, justOver, 1'000'000, "回绕边界/登记");
        pair.registerSubmitted(1, justOver, 1'000'000, "回绕边界/登记");
        pair.pushDecoded(0, justOver, 1'000'000, "回绕边界/解码");
        pair.pushDecoded(1, justOver, 1'000'000, "回绕边界/解码");
        pair.pushDecoded(0, justUnder, 1'000'000, "回绕边界/解码");
        pair.pushDecoded(1, justUnder, 1'000'000, "回绕边界/解码");
        std::vector<std::int64_t> emitted;
        for (;;) {
            auto value = pair.popReady("回绕边界/取帧");
            if (!value) break;
            emitted.push_back(*value);
        }
        check(emitted.size() == 2U, "回绕边界的两对都配上了");
        if (emitted.size() == 2U) {
            check(emitted[0] == justUnder && emitted[1] == justOver,
                  "回绕边界两侧的先后顺序正确");
        }
        emittedTotal += emitted.size();
        pair.endInput(0, "回绕边界/EOF");
        pair.endInput(1, "回绕边界/EOF");
        check(pair.finish("回绕边界/finish"), "回绕边界的 finish 成功");
    }

    // ---- 各种必须失败的输入 ----
    struct Case {
        const char* name;
        void (*run)(Pair&);
    };
    const Case cases[] = {
        {"登记的 PTS 不递增",
         [](Pair& pair) {
             pair.registerSubmitted(0, 2002, 30000, "递增/1");
             pair.registerSubmitted(0, 1001, 30000, "递增/2");
         }},
        {"登记了重复 PTS",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "重复登记/1");
             pair.registerSubmitted(0, 1001, 30000, "重复登记/2");
         }},
        {"两眼登记的 PTS 不同",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "不同/slave");
             pair.registerSubmitted(1, 2002, 30000, "不同/master");
         }},
        {"解码输出没登记过",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "未登记/登记");
             pair.registerSubmitted(1, 1001, 30000, "未登记/登记");
             pair.pushDecoded(0, 2002, 30000, "未登记/解码");
         }},
        {"解码输出重复",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "重复解码/登记");
             pair.registerSubmitted(1, 1001, 30000, "重复解码/登记");
             pair.pushDecoded(0, 1001, 30000, "重复解码/1");
             pair.pushDecoded(0, 1001, 30000, "重复解码/2");
         }},
        {"EOF 后还登记",
         [](Pair& pair) {
             pair.endInput(0, "EOF 后登记/EOF");
             pair.registerSubmitted(0, 1001, 30000, "EOF 后登记/登记");
         }},
        {"重复 EOF",
         [](Pair& pair) {
             pair.endInput(0, "重复 EOF/1");
             pair.endInput(0, "重复 EOF/2");
         }},
        {"一眼 EOF 时另一眼还有未配对登记",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "缺眼/登记");
             pair.endInput(1, "缺眼/EOF master");
         }},
        {"finish 前没有两眼 EOF",
         [](Pair& pair) { pair.finish("未 EOF/finish"); }},
        {"EOF 时还有没取走的帧对",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "未取走/登记");
             pair.registerSubmitted(1, 1001, 30000, "未取走/登记");
             pair.pushDecoded(0, 1001, 30000, "未取走/解码");
             pair.pushDecoded(1, 1001, 30000, "未取走/解码");
             pair.endInput(0, "未取走/EOF");
             pair.endInput(1, "未取走/EOF");
             pair.finish("未取走/finish");
         }},
        {"EOF 时有配不上对的解码输出",
         [](Pair& pair) {
             pair.registerSubmitted(0, 1001, 30000, "孤儿/登记");
             pair.registerSubmitted(1, 1001, 30000, "孤儿/登记");
             pair.pushDecoded(0, 1001, 30000, "孤儿/解码");
             pair.endInput(0, "孤儿/EOF");
             pair.endInput(1, "孤儿/EOF");
             pair.finish("孤儿/finish");
         }},
    };
    for (const Case& item : cases) {
        Pair pair;
        item.run(pair);
        // 两边都必须落到永久失败。
        check(pair.legacy.failed() && pair.migrated.failed(),
              std::string(item.name) + "：两边都永久失败");
        if (pair.legacy.failed() && pair.migrated.failed()) {
            triggeredFailures.insert(item.name);
        }
        // 失败之后的每一次调用都必须继续失败，不能"恢复"。
        check(!pair.registerSubmitted(0, 999999, 30000,
                                      std::string(item.name) + "/失败后登记"),
              std::string(item.name) + "：失败后仍然拒绝");
    }
    check(triggeredFailures.size() == 11U, "十一种失败模式都触发到了");
    // 注：finish 里"还有没配上对的解码输出"那条检查**到不了**。上面"孤儿解码
    // 输出"那组用例会先被"仍有缺路的解码帧"拦下；推一遍不变量也能看出来
    // （见 decode_scheduler.cpp 里的说明）。把那条检查删掉跑对照是 0 处失败，
    // 那是"不可达"而不是"不承重"——两边都照样保留它。
    check(emittedTotal == 15U, "正常路径一共输出了十五对（对照不是靠拒绝凑出来的）");

    // ---- 不跳过未到齐的最早帧 ----
    //
    // 这是这个组件与"只看输出的配对器"最本质的区别：第 0 帧的 master 迟迟不到时，
    // 已经到齐的第 1 帧**不能**先输出。
    {
        Pair pair;
        pair.registerSubmitted(0, 0, 30000, "不跳过/登记");
        pair.registerSubmitted(1, 0, 30000, "不跳过/登记");
        pair.registerSubmitted(0, 1001, 30000, "不跳过/登记");
        pair.registerSubmitted(1, 1001, 30000, "不跳过/登记");
        pair.pushDecoded(0, 1001, 30000, "不跳过/解码");
        pair.pushDecoded(1, 1001, 30000, "不跳过/解码");
        pair.pushDecoded(0, 0, 30000, "不跳过/解码");
        check(!pair.popReady("不跳过/取帧").has_value(),
              "第 0 帧没到齐时不输出第 1 帧");
        check(pair.migrated.emittedCount() == 0U, "此时一对都没输出");
        pair.pushDecoded(1, 0, 30000, "不跳过/解码补齐");
        auto first = pair.popReady("不跳过/取第一帧");
        check(first.has_value() && *first == 0, "补齐后先输出第 0 帧");
        auto second = pair.popReady("不跳过/取第二帧");
        check(second.has_value() && *second == 1001, "然后才是第 1 帧");
    }

    // ---- 构造错误 ----
    {
        pano::DecodeScheduler empty{kClip, kEpoch, {}};
        check(empty.failed(), "空的相机列表是构造错误");
        pano::DecodeScheduler duplicated{kClip, kEpoch, {kSlave, kSlave}};
        check(duplicated.failed(), "重复的相机列表是构造错误");
        pano::DecodeScheduler scheduler{kClip, kEpoch, {kSlave, kMaster}};
        const pano::CameraID stranger{99};
        check(!scheduler.registerSubmitted(
                  stranger, pano::MediaTime::makeUnchecked(
                                0, 30000, pano::clocks::presentation)),
              "不属于这个 rig 的相机被拒绝");
    }
    {
        pano::DecodeScheduler scheduler{kClip, kEpoch, {kSlave, kMaster}};
        // 时钟必须是呈现时钟：解码时钟上的 PTS 数值可比但语义不同。
        check(!scheduler.registerSubmitted(
                  kSlave, pano::MediaTime::makeUnchecked(0, 30000,
                                                         pano::clocks::decode)),
              "解码时钟上的 PTS 被拒绝");
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
