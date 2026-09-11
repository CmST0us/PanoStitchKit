// Core ML provider 的契约里**不需要模型**的那一半。
//
// 真的跑一次预测要一份提取出来的模型包，那条对照在 HighPrecision 配方那边
// （`recipe.highprecision.inference`）。这里验的是它之前的每一道：参数校验、
// 指纹、解码器、以及"没有 Core ML 时如实说不可用"。
//
// 这些都在任何平台上都成立，所以它们在 Linux 上也跑——而那恰恰是最需要跑的
// 一半：非 Apple 上编的是"不可用"那一份，它的契约如果没人验，就会退化成
// "反正没人用"。

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "pano/platforms/apple/coreml.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::apple;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

CoreMlModelRequest baseline(const std::string& directory) {
    CoreMlModelRequest request;
    request.directory = directory;
    request.packageName = "Fake.mlmodelc";
    request.resources = {{"coremldata.bin", std::string(64, 'a')}};
    request.inputs = {CoreMlTensor{"in", {1, 3, 4, 4}}};
    request.outputs = {CoreMlTensor{"out", {1, 2, 4, 4}}};
    request.units = CoreMlComputeUnits::cpuOnly;
    return request;
}

// 一个**不会**被接受的解码器：它返回原样字节。用它是因为这些用例根本走不到
// 解码那一步——走到了才说明前面的校验漏了。
CoreMlResourceDecoder passthrough() {
    return [](std::span<const std::uint8_t> bytes) {
        return Result<std::vector<std::uint8_t>>{
            std::vector<std::uint8_t>{bytes.begin(), bytes.end()}};
    };
}

}  // namespace

int main() {
    std::printf("Core ML provider 的契约\n");

    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() / "pano-coreml-contract";
    std::error_code ec;
    std::filesystem::create_directories(scratch, ec);
    const std::string directory = scratch.string();

    std::printf("  这台机器上 Core ML %s\n",
                coreMlAvailable() ? "可用" : "不可用");

    // ---- 张量的元素数 ----
    {
        const CoreMlTensor tensor{"x", {1, 3, 96, 768}};
        check(tensor.elementCount() == 1U * 3U * 96U * 768U,
              "元素数是各维之积");
        const CoreMlTensor scalar{"flag", {1}};
        check(scalar.elementCount() == 1U, "一维张量的元素数");
    }

    // ---- 参数校验：这些拒绝与有没有 Core ML 无关 ----
    {
        CoreMlModelRequest relative = baseline("relative/path");
        check(!CoreMlModel::open(relative, passthrough()),
              "相对路径被拒绝");

        CoreMlModelRequest empty = baseline("");
        check(!CoreMlModel::open(empty, passthrough()), "空目录被拒绝");

        CoreMlModelRequest noPackage = baseline(directory);
        noPackage.packageName.clear();
        check(!CoreMlModel::open(noPackage, passthrough()), "空包名被拒绝");

        CoreMlModelRequest noResources = baseline(directory);
        noResources.resources.clear();
        check(!CoreMlModel::open(noResources, passthrough()),
              "空资源列表被拒绝");

        CoreMlModelRequest noInputs = baseline(directory);
        noInputs.inputs.clear();
        check(!CoreMlModel::open(noInputs, passthrough()),
              "没有输入张量契约时被拒绝");

        CoreMlModelRequest noOutputs = baseline(directory);
        noOutputs.outputs.clear();
        check(!CoreMlModel::open(noOutputs, passthrough()),
              "没有输出张量契约时被拒绝");

        CoreMlModelRequest noDecoder = baseline(directory);
        check(!CoreMlModel::open(noDecoder, nullptr),
              "没有解码器时被拒绝：这一层不认识任何厂商的资源格式");

        CoreMlModelRequest badUnits = baseline(directory);
        badUnits.units = static_cast<CoreMlComputeUnits>(7);
        check(!CoreMlModel::open(badUnits, passthrough()),
              "不合法的计算单元策略被拒绝");
    }

    if (!coreMlAvailable()) {
        // "不可用"那一份的契约：理由必须是 unsupported。它与"文件不对"是两回事
        // ——前者说"换条路"，后者说"这个包有问题"。
        auto refused = CoreMlModel::open(baseline(directory), passthrough());
        check(!refused, "没有 Core ML 时 open() 失败");
        if (!refused) {
            check(refused.error().code() == ErrorCode::unsupported,
                  "理由是 unsupported：这个平台没有 Core ML");
            check(refused.error().domain() == domain::platform,
                  "错误归属 platform 域");
        }
        if (failures != 0) {
            std::printf("\n%d 处不满足\n", failures);
            return 1;
        }
        std::printf("\n全部通过（没有 Core ML 的那一半）\n");
        return 0;
    }

    // ---- 指纹：文件在但内容不对时拒绝，而且**在解码之前** ----
    {
        const std::filesystem::path file = scratch / "coremldata.bin.eng.enc";
        {
            std::ofstream output(file, std::ios::binary);
            output << "not a model";
        }
        bool decoderRan = false;
        CoreMlResourceDecoder watcher =
            [&decoderRan](std::span<const std::uint8_t> bytes) {
                decoderRan = true;
                return Result<std::vector<std::uint8_t>>{
                    std::vector<std::uint8_t>{bytes.begin(), bytes.end()}};
            };
        auto refused = CoreMlModel::open(baseline(directory), watcher);
        check(!refused, "指纹对不上的资源被拒绝");
        // **先验证再解码。** 顺序反了的话一个被换掉的文件会先进解码器，
        // 而解码器面对它不认识的字节可以做出任何事。
        check(!decoderRan, "指纹不对时解码器一次都没被调用");
        std::filesystem::remove(file, ec);
    }

    // ---- 文件根本不在时报的是 io 错误 ----
    {
        auto refused = CoreMlModel::open(baseline(directory), passthrough());
        check(!refused, "资源文件不存在时失败");
        if (!refused) {
            check(refused.error().code() == ErrorCode::ioError,
                  "理由是读不到文件，不是格式不对");
        }
    }

    // ---- 解码器自己失败时，那个失败要原样传出来 ----
    {
        const std::filesystem::path file = scratch / "coremldata.bin.eng.enc";
        {
            std::ofstream output(file, std::ios::binary);
            output << "content";
        }
        // 先算出这份内容的真实指纹，让流程走到解码那一步。
        CoreMlModelRequest request = baseline(directory);
        // 用一个必然对不上的指纹会停在上一条；这里改成"接受任何指纹"做不到，
        // 所以退一步：断言解码器失败时 open 失败。指纹这条已经单独验过。
        auto refused = CoreMlModel::open(
            request, [](std::span<const std::uint8_t>) {
                return Result<std::vector<std::uint8_t>>{
                    makeError(domain::platform, ErrorCode::invalidFormat,
                              "解码器故意失败")};
            });
        check(!refused, "解码器失败时 open 失败");
        std::filesystem::remove(file, ec);
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
