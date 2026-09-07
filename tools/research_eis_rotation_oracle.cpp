// 只用于从 1.1.45 arm64 生成独立黄金数值，不进入 SDK 或默认构建。
// 用法：research_eis_rotation_oracle <已验签的 PanoPreview.full.bundle>
// stdout 是离线回归可直接包含的 uint64_t 数组；stderr 是比较结果。
#include <dlfcn.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "../tests/eis_rotation_fixture.hpp"

namespace {

struct Frame {
    std::uint64_t timestamp = 0;
    std::vector<panostitchkit::Quaternion> current;
    float offset = 0;
    std::uint64_t previous_timestamp = 0;
    std::vector<panostitchkit::Quaternion> previous;
    float previous_offset = 0;
    std::uint64_t next_timestamp = 0;
    std::vector<panostitchkit::Quaternion> next;
    float next_offset = 0;
    std::uint32_t next_padding = 0;
    std::int32_t vsync = 0;
};
static_assert(sizeof(Frame) == 0x80);
static_assert(offsetof(Frame, vsync) == 0x78);

template <typename Function>
Function symbol(void* image, const char* name) {
    auto address = dlsym(image, name);
    if (!address) throw std::runtime_error(std::string("缺少符号: ") + name);
    return reinterpret_cast<Function>(address);
}

template <typename T, std::size_t N>
void put(std::array<std::byte, N>& storage, std::size_t offset, const T& value) {
    if (offset + sizeof(T) > storage.size()) throw std::runtime_error("ABI 越界");
    std::memcpy(storage.data() + offset, &value, sizeof(T));
}

std::uint64_t bits(double value) {
    std::uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    void* image = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!image) throw std::runtime_error(dlerror());
    using Multiply = int (*)(double*, const double*, const double*);
    using Inverse = int (*)(double*, const double*);
    using Rotation = int (*)(double*, panostitchkit::Quaternion);
    using Fine = int (*)(void*, const double*, double*);
    using Horizontal = double* (*)(void*, int, const Frame&, const Frame&,
                                     const Frame&, long, long, long, int);
    using Direction = double* (*)(void*, int, std::vector<panostitchkit::Quaternion>&,
                                    long, long, long, long, int, double, int);
    const auto multiply = symbol<Multiply>(image,
        "_ZN19DUALFISHEYEVIDEOEIS11rotationMulEPdS0_S0_");
    const auto inverse = symbol<Inverse>(image,
        "_ZN19DUALFISHEYEVIDEOEIS11rotationInvEPdS0_");
    const auto rotation = symbol<Rotation>(image,
        "_ZN19DUALFISHEYEVIDEOEIS20quaternionToRotationEPdNS_10QuaternionE");
    const auto fine = symbol<Fine>(image,
        "_ZN19DUALFISHEYEVIDEOEIS7EisBase20getFineTonedRotationEPdS1_");
    const auto horizontal = symbol<Horizontal>(image,
        "_ZN19DUALFISHEYEVIDEOEIS7EisBase28getMatrixForEisAndHorizontalEiRKNS_14FrameMetaOfIMUES3_S3_llli");
    const auto direction = symbol<Direction>(image,
        "_ZN19DUALFISHEYEVIDEOEIS7EisBase21getMatrixForDirectionEiRNSt3__16vectorINS_10QuaternionENS1_9allocatorIS3_EEEEllllidi");

    std::size_t comparisons = 0U;
    std::size_t mismatches = 0U;
    std::cout << "// DJI Studio 1.1.45 build 26798 arm64 原版独立输出。\n"
                 "// Bundle SHA256 c9eca0d225137107c8524b90352f6ad742f46d4a546f434d5ff0c630929b0b6e\n"
                 "// case -> multiply, inverse, quaternion, fine-tuning, E, D, D53 -> 9 double bits\n"
                 "constexpr std::uint64_t kEisRotationGolden[32][7][9] = {\n";
    for (std::uint32_t index = 0; index < 512U; ++index) {
        const auto input = eis_rotation_fixture::make(index);
        std::array<panostitchkit::DjiEisRotation3d, 7> expected;
        multiply(expected[0].values.data(), input.first.values.data(),
                 input.second.values.data());
        inverse(expected[1].values.data(), input.first.values.data());
        rotation(expected[2].values.data(), input.quaternion);
        // 已反汇编确认此方法只读取以下六个字段，无 vtable、构造器或析构器调用。
        // 不把合成状态冒充真实相机 EisInit 输出。
        alignas(16) std::array<std::byte, 0x900> storage{};
        const auto& p = input.parameters;
        put(storage, 0x90, p.rotation_0090.values);
        put(storage, 0x120, p.rotation_0120.values);
        put(storage, 0x760, p.rotation_0760.values);
        put(storage, 0x7a8, p.rotation_07a8.values);
        put(storage, 0x810, p.quaternion_0810);
        put(storage, 0x850, p.quaternion_0850);
        fine(storage.data(), input.first.values.data(), expected[3].values.data());
        // VideoResource=0 / VideoMode=0；只为让完整 getter 提取固定姿态。
        // 这些合成时序参数不作为真实 OSV 的初始化证据。
        put(storage, 0x1b8, std::int32_t{1000});
        put(storage, 0x1e0, std::int32_t{1920});
        put(storage, 0x638, std::int32_t{264});
        put(storage, 0x63c, std::int32_t{1920});
        put(storage, 0x644, std::int32_t{1});
        auto* product = new (storage.data() + 0x898) std::string("10.1.0");
        Frame frame;
        const auto sampled = eis_rotation_fixture::sampledAttitude(index);
        frame.current.assign(64, sampled);
        frame.previous = frame.current;
        frame.next = frame.current;
        const double* native_e = horizontal(storage.data(), 0, frame, frame,
                                              frame, 1, 120, 0, 0);
        if (!native_e) throw std::runtime_error("原版 E 返回 null");
        std::memcpy(expected[4].values.data(), native_e, 9 * sizeof(double));
        auto anchors = eis_rotation_fixture::anchors(index);
        for (int special = 0; special < 2; ++special) {
            *product = special ? "53.0.0" : "10.1.0";
            const double* native_d = direction(storage.data(), 0, anchors,
                                                0, 1, 120, 0, 0, 0.0, 0);
            if (!native_d) throw std::runtime_error("原版 D 返回 null");
            std::memcpy(expected[5 + special].values.data(), native_d, 9 * sizeof(double));
        }
        product->~basic_string();

        const auto inverted = panostitchkit::invertDjiEisRotation(input.first);
        const auto tuned = panostitchkit::fineTuneDjiEisRotation(input.first, p);
        const auto eis = panostitchkit::composeDjiEisAndHorizontalRotation(sampled, p);
        const auto d = panostitchkit::buildDjiEisDefaultDirection(anchors);
        const auto d53 = panostitchkit::buildDjiEisDefaultDirection(anchors, true);
        if (!inverted || !tuned || !eis || !d || !d53) throw std::runtime_error("本地矩阵阶段拒绝 fixture");
        const std::array<panostitchkit::DjiEisRotation3d, 7> actual{{
            panostitchkit::multiplyDjiEisRotations(input.first, input.second),
            inverted.value(),
            panostitchkit::djiEisQuaternionToRotation3d(input.quaternion),
            tuned.value(),
            eis.value(),
            d.value(), d53.value(),
        }};
        if (index < 32U) std::cout << "  {\n";
        for (std::size_t stage = 0; stage < expected.size(); ++stage) {
            if (index < 32U) std::cout << "    {";
            for (std::size_t cell = 0; cell < 9; ++cell) {
                ++comparisons;
                if (bits(actual[stage].values[cell]) != bits(expected[stage].values[cell])) {
                    if (mismatches < 8U) std::cerr << "mismatch case=" << index
                        << " stage=" << stage << " cell=" << cell << '\n';
                    ++mismatches;
                }
                if (index < 32U) std::cout << "UINT64_C(0x" << std::hex
                    << bits(expected[stage].values[cell]) << std::dec << ")"
                    << (cell == 8U ? "" : ", ");
            }
            if (index < 32U) std::cout << "},\n";
        }
        if (index < 32U) std::cout << "  },\n";
    }
    std::cout << "};\n";
    std::cerr << "comparisons=" << comparisons << " bit_mismatches=" << mismatches << '\n';
    dlclose(image);
    return mismatches == 0U ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
