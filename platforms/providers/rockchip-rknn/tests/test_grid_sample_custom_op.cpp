// `cstGridSample` 在真板子上的回路。
//
// ## 这条用例填的是编译期看不见的那个洞
//
// D-7 的教训：RKNN 的编译器把一个算子标成 CPU 并**返回成功**，与"CPU 上真有这个
// kernel"是两件事。`GridSample` 正是后者不成立的一个——板子上 `rknn_init` 直接失败。
// 换成自定义算子之后，编译期同样是沉默的：产物照常生成，只是节点被标成"用户提供"。
// 所以"这条路走通了"这句话只能在板子上说。
//
// ## 为什么不拿 NNFlow 当判据
//
// NNFlow 是 412 MB、十九个输入。它跑通只说明"没崩"，说不出坐标是不是 xy 序、
// `padding` 属性有没有被读到、`align_corners` 有没有接反。夹具是六个**只含一个
// `cstGridSample`** 的最小图，参照来自 onnxruntime 的标准 `GridSample`，六组两两
// 互不相同（最大差 0.41–1.54）。
//
// ## 不注册那一次是必须的
//
// 只验"注册之后算得对"无法排除"这一步其实被别的实现接走了"。所以有一次**故意不
// 注册**：那一次必须失败。它不成立的话，上面六组全对也不能证明这份 C 实现被调用过。
//
// 没有 RKNN 运行时或没有夹具时返回 77（跳过）。

#include <rknn_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "pano/platforms/rockchip/rknn_custom_ops.hpp"
#include "pano/platforms/rockchip/rknn_inference.hpp"

namespace {

using namespace pano;
using pano::platforms::rockchip::gridSampleCustomOpInvocations;
using pano::platforms::rockchip::registerGridSampleCustomOp;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 夹具的形状，与 `build_grid_sample_fixture.py` 的常量对应。**写死在这里是有意的**：
// 从文件大小反推形状的话，换了夹具之后对照会悄悄换成另一个几何。
constexpr std::size_t kBatch = 2;
constexpr std::size_t kChannels = 2;
constexpr std::size_t kHeight = 4;
constexpr std::size_t kWidth = 5;
constexpr std::size_t kOutHeight = 3;
constexpr std::size_t kOutWidth = 3;
constexpr std::size_t kSourceElements = kBatch * kChannels * kHeight * kWidth;
constexpr std::size_t kGridElements = kBatch * kOutHeight * kOutWidth * 2U;
constexpr std::size_t kOutputElements = kBatch * kChannels * kOutHeight * kOutWidth;

// fp16 的输出舍入：|v| < 1 时不超过 2⁻¹¹ ≈ 4.9e-4。夹具的数都是 1/64 的倍数，
// 在 fp16 里精确，所以输入那一侧不贡献误差。
constexpr float kTolerance = 1.0e-3F;

const char* fixtureRoot() {
#ifdef PANO_GRID_SAMPLE_FIXTURES
    return PANO_GRID_SAMPLE_FIXTURES;
#else
    return nullptr;
#endif
}

std::vector<float> readFloats(const std::filesystem::path& path,
                              std::size_t expected) {
    std::ifstream stream(path, std::ios::binary);
    std::vector<float> values(expected);
    if (!stream.read(reinterpret_cast<char*>(values.data()),
                     static_cast<std::streamsize>(expected * sizeof(float)))) {
        return {};
    }
    return values;
}

// NCHW → NHWC。
//
// **两条路都量过，只有这一条对。** 模型的输入张量在产物里是 NHWC
// （`attr.fmt=1`，dims 从 [2,2,4,5] 被 permute 成 [2,4,5,2]）。`rknn_input::fmt`
// 文档上说的是"buf 里的字节怎么排、转换由运行时做"，但在 RK3588 / librknnrt 2.3.2
// 上把它填成 `RKNN_TENSOR_NCHW` 的结果是**算子收到全零**（`rknn_inputs_set` 与
// `rknn_run` 都返回 0）。填 NHWC 而字节不动则是一张乱掉的图。所以这里自己排。
std::vector<float> toNhwc(const std::vector<float>& values, std::size_t batch,
                          std::size_t channels, std::size_t height,
                          std::size_t width) {
    std::vector<float> packed(values.size());
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = 0; x < width; ++x) {
                    const std::size_t from =
                        ((n * channels + c) * height + y) * width + x;
                    const std::size_t to =
                        ((n * height + y) * width + x) * channels + c;
                    packed[to] = values[from];
                }
            }
        }
    }
    return packed;
}

std::vector<unsigned char> readBytes(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return {};
    const auto size = static_cast<std::size_t>(stream.tellg());
    stream.seekg(0);
    std::vector<unsigned char> bytes(size);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(size))) {
        return {};
    }
    return bytes;
}

// 一个变体跑一遍。`registerOp` 为假时是那条反证。
// 返回"这一次 run 成功了吗"。
bool runVariant(const std::filesystem::path& model,
                const std::vector<float>& source,
                const std::vector<float>& grid, bool registerOp,
                std::vector<float>& into, bool describe = false) {
    const auto bytes = readBytes(model);
    if (bytes.empty()) return false;
    rknn_context context = 0;
    if (rknn_init(&context, const_cast<unsigned char*>(bytes.data()),
                  static_cast<std::uint32_t>(bytes.size()), 0,
                  nullptr) != RKNN_SUCC) {
        // init 本身失败也算这一次跑不通——自定义算子的类型名在产物里被标成
        // "用户提供"，所以这里**本应**通得过，通不过要作为失败报出来。
        std::printf("      rknn_init 失败：%s\n", model.filename().c_str());
        return false;
    }
    struct Guard {
        rknn_context handle;
        ~Guard() { rknn_destroy(handle); }
    } guard{context};

    if (registerOp) {
        const auto before = gridSampleCustomOpInvocations();
        const auto status = registerGridSampleCustomOp(context);
        if (!status) {
            std::printf("      注册失败：%s\n", status.error().message().c_str());
            return false;
        }
        if (describe) {
            // 注册**不会**试调 compute（量出来是 +0），所以下面那个"恰好一次"
            // 数的是真正的派发，不是一次验证。
            std::printf("      注册时回调被调用 %zu 次\n",
                        gridSampleCustomOpInvocations() - before);
        }
    }

    rknn_input_output_num counts{};
    if (rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts)) !=
            RKNN_SUCC ||
        counts.n_input != 2U || counts.n_output != 1U) {
        std::printf("      夹具必须是两进一出\n");
        return false;
    }
    // 坐标张量在 ONNX 里声明成 `[N, Hout, Wout, 2]`，工具链按 NCHW 读它的维度
    // （N=2, C=3, H=3, W=2），所以这里的 permute 也要按那个解释来。
    const auto sourceNhwc = toNhwc(source, kBatch, kChannels, kHeight, kWidth);
    const auto gridNhwc =
        toNhwc(grid, kBatch, kOutHeight, kOutWidth, 2U);

    // 按名字定槽位：下标顺序在不同的转换下会变，而接反不会报错。
    std::array<rknn_input, 2> tensors{};
    for (std::uint32_t index = 0; index < 2U; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        if (rknn_query(context, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) !=
            RKNN_SUCC) {
            return false;
        }
        if (describe) {
            std::printf("      入 %-6s fmt=%d type=%d dims=[%u,%u,%u,%u]\n",
                        attr.name, static_cast<int>(attr.fmt),
                        static_cast<int>(attr.type), attr.dims[0], attr.dims[1],
                        attr.dims[2], attr.dims[3]);
        }
        const bool isSource = std::string{attr.name} == "source";
        const auto& values = isSource ? sourceNhwc : gridNhwc;
        tensors[index].index = index;
        tensors[index].buf = const_cast<float*>(values.data());
        tensors[index].size =
            static_cast<std::uint32_t>(values.size() * sizeof(float));
        tensors[index].type = RKNN_TENSOR_FLOAT32;
        // **按我们缓冲的布局报，不是按模型的。** `rknn_input::fmt` 说的是
        // `buf` 里的字节怎么排，转换由运行时做。夹具的两个张量都是 ONNX 声明的
        // NCHW，而模型内部是 NHWC（`attr.fmt=1`，dims 被permute 成 [2,4,5,2]）——
        // 照抄 attr.fmt 的话字节不动而语义变了，结果是一张乱掉的图，
        // 且 `rknn_inputs_set` 照样返回成功。
        tensors[index].fmt = attr.fmt;
        tensors[index].pass_through = 0;
    }
    if (const int code = rknn_inputs_set(context, 2U, tensors.data());
        code != RKNN_SUCC) {
        std::printf("      inputs_set=%d\n", code);
        return false;
    }
    const int runCode = rknn_run(context, nullptr);
    if (runCode != RKNN_SUCC) return false;

    if (describe) {
        rknn_tensor_attr attr{};
        attr.index = 0;
        if (rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)) ==
            RKNN_SUCC) {
            // 输出是 NCHW（fmt=0），与参照同序，所以取回来不用再排。
            std::printf("      出 %-6s fmt=%d type=%d dims=[%u,%u,%u,%u]\n",
                        attr.name, static_cast<int>(attr.fmt),
                        static_cast<int>(attr.type), attr.dims[0], attr.dims[1],
                        attr.dims[2], attr.dims[3]);
        }
    }
    into.assign(kOutputElements, 0.0F);
    rknn_output result{};
    result.index = 0;
    result.is_prealloc = 1;
    result.want_float = 1;
    result.buf = into.data();
    result.size = static_cast<std::uint32_t>(into.size() * sizeof(float));
    if (rknn_outputs_get(context, 1U, &result, nullptr) != RKNN_SUCC) {
        return false;
    }
    rknn_outputs_release(context, 1U, &result);
    return true;
}

}  // namespace

int main() {
    const char* root = fixtureRoot();
    if (root == nullptr || !std::filesystem::is_directory(root)) {
        std::printf("没有 cstGridSample 的夹具，跳过\n");
        return 77;
    }
    if (!pano::platforms::rockchip::rknnAvailable()) {
        std::printf("这台机器上没有 RKNN 运行时，跳过\n");
        return 77;
    }
    const std::filesystem::path base{root};
    const auto source = readFloats(base / "source.f32", kSourceElements);
    const auto grid = readFloats(base / "grid.f32", kGridElements);
    if (source.empty() || grid.empty()) {
        std::printf("夹具的输入读不出来，跳过\n");
        return 77;
    }

    std::printf("cstGridSample 在 librknnrt 上的回路（夹具 %s）\n", root);
    static const char* const kVariants[] = {
        "zeros-half", "zeros-align", "border-half",
        "border-align", "reflection-half", "reflection-align"};

    std::vector<std::vector<float>> measured;
    for (const char* name : kVariants) {
        const auto before = gridSampleCustomOpInvocations();
        std::vector<float> output;
        const bool ran = runVariant(base / (std::string{name} + ".rknn"), source,
                                    grid, true, output, measured.empty());
        check(ran, std::string{name} + "：注册之后跑得通");
        if (!ran) continue;
        // **回调真的被调用了**：模型跑通不足以说明这一步是我们算的。
        check(gridSampleCustomOpInvocations() == before + 1U,
              std::string{name} + "：回调被调用了恰好一次");
        const auto expected =
            readFloats(base / (std::string{name} + ".reference.f32"),
                       kOutputElements);
        if (expected.empty()) {
            check(false, std::string{name} + "：参照读得出来");
            continue;
        }
        float worst = 0.0F;
        std::size_t at = 0;
        for (std::size_t index = 0; index < kOutputElements; ++index) {
            const float difference = std::fabs(output[index] - expected[index]);
            if (difference > worst) {
                worst = difference;
                at = index;
            }
        }
        std::printf("      %s：最大绝对差 %.3e（第 %zu 个：参照 %.7f 实测 %.7f）\n",
                    name, static_cast<double>(worst), at,
                    static_cast<double>(expected[at]),
                    static_cast<double>(output[at]));
        check(worst <= kTolerance,
              std::string{name} + "：与 onnxruntime 的 GridSample 一致（1e-3 内）");
        measured.push_back(output);
    }

    // 六组必须互不相同：参照里它们两两差 0.41 以上，所以"六组都对"不可能由
    // 属性被忽略而平凡满足——除非实测也跟着都一样。
    if (measured.size() == 6U) {
        bool allDiffer = true;
        for (std::size_t a = 0; a < measured.size(); ++a) {
            for (std::size_t b = a + 1U; b < measured.size(); ++b) {
                float worst = 0.0F;
                for (std::size_t index = 0; index < kOutputElements; ++index) {
                    worst = std::max(worst,
                                     std::fabs(measured[a][index] - measured[b][index]));
                }
                if (worst <= kTolerance) allDiffer = false;
            }
        }
        check(allDiffer, "六个变体的实测结果两两不同（属性真的被读到了）");
    }

    // 反证：不注册的那一次必须跑不通。
    std::vector<float> ignored;
    const bool ranWithout =
        runVariant(base / "zeros-half.rknn", source, grid, false, ignored);
    check(!ranWithout, "不注册时跑不通（这一步确实由我们的实现接的）");

    // 顺带量一件事：在**没有**自定义算子的模型上注册，会不会被拒。
    // 这决定 `RknnInference::create()` 能不能无条件注册——猜是不行的，要量。
#ifdef PANO_RKNN_TEST_MODEL
    if (std::filesystem::is_regular_file(PANO_RKNN_TEST_MODEL)) {
        const auto bytes = readBytes(PANO_RKNN_TEST_MODEL);
        rknn_context plain = 0;
        if (!bytes.empty() &&
            rknn_init(&plain, const_cast<unsigned char*>(bytes.data()),
                      static_cast<std::uint32_t>(bytes.size()), 0,
                      nullptr) == RKNN_SUCC) {
            const auto status = registerGridSampleCustomOp(plain);
            const std::string verdict = status
                ? std::string{"接受"}
                : "拒绝（" + status.error().message() + "）";
            std::printf("      在不含 cstGridSample 的模型上注册：%s\n",
                        verdict.c_str());
            rknn_destroy(plain);
        }
    }
#endif

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
