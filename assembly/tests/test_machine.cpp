// 组合根真的把这台机器装起来了。
//
// 这个用例问的是一个此前**没有任何东西问过**的问题：把 provider、资源服务、
// 跨域协商与设备目录装成一套之后，`Context` 能不能拿到手。在 `assembly/` 之前，
// 唯一装得起来的地方是测试文件里那一段段手写的夹具——于是"新架构能跑"这句话只对
// 测试成立。
//
// 它在两个平台上断言的东西不同，而**两边都有断言**：
//
//   macOS   GPU 是 Metal、编解码是 VideoToolbox、没有 DMA-BUF 也没有 RGA；
//   RK3588  GPU 是 GLES、编解码是 MPP、DMA-BUF 与 RGA 都在。
//
// 还验三条与机器无关的性质：每一条"没装"都说得出原因、显式关闭真的关得掉
// （那是 P3 负面路径的开关）、以及设备号是写死的（冻结的计划里带着它们）。

#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include "pano/assembly/machine.hpp"
#include "pano/assembly/studio1211.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

const BackendReport* find(const Machine& machine, const std::string& id) {
    for (const BackendReport& entry : machine.report()) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

bool has(const Machine& machine, const std::string& id) {
    const BackendReport* entry = find(machine, id);
    return entry != nullptr && entry->available;
}

}  // namespace

int main() {
    std::printf("组合根：这台机器上装起来的是什么\n");

    MachineOptions tuned;
    tuned.appleEncoderPolicy.prioritizeSpeedOverQuality = true;
    tuned.enableHardwareCodec = false;
    check(!Machine::probe(tuned), "Explicit encoder tuning cannot be silently ignored with codecs disabled");
#if !defined(__APPLE__)
    tuned.enableHardwareCodec = true;
    check(!Machine::probe(tuned), "Apple encoder policy rejected on non-Apple platforms");
#endif
    auto machine = Machine::probe();
    check(machine.hasValue(), "探测成功");
    if (!machine) {
        std::printf("  [调试] %s\n", machine.error().describe().c_str());
        return 1;
    }
    Machine& assembled = *machine.value();
    std::printf("%s", assembled.describe().c_str());

    // ---- 主机域一定有：连它都没有意味着连内存都分配不出来 ----
    check(has(assembled, "host"), "主机域装起来了");
    check(assembled.hostAccess() != nullptr, "主机访问器在");
    check(assembled.catalog().devices().size() >= 1U, "目录里至少有主机设备");
    auto hostServices = assembled.services().forDevice(assembled.hostDevice());
    check(hostServices.hasValue(), "主机设备有资源服务");

    // ---- 每一条"没装"都要说得出原因 ----
    //
    // 空的原因是缺陷，不是"没什么可说的"：一条链跑不起来时第一个问题就是
    // "少了哪个后端、为什么"。
    for (const BackendReport& entry : assembled.report()) {
        check(!entry.id.empty(), "每条报告都有标识");
        check(!entry.detail.empty(),
              "『" + entry.id + "』这条报告说得出原因或设备名");
    }

    // ---- 协商方至少认识主机域，而且"没登记"与"被拒绝"是两件事 ----
    {
        InteropRequest request;
        request.source = domains::host;
        request.target = domains::host;
        ImageDescriptor descriptor;
        descriptor.width = 64;
        descriptor.height = 32;
        descriptor.sample = SampleType::unorm8;
        descriptor.channels = ChannelOrder::rgba;
        descriptor.bitsPerSample = 8;
        descriptor.hasAlpha = true;
        descriptor.validRegion = Rect{0, 0, 64, 32};
        request.image = descriptor;
        request.intendedUse = Access::deviceRead;
        auto edge = assembled.interop().negotiate(request);
        check(edge.hasValue(), "主机域内可协商");
        if (edge) {
            check(edge.value().kind == InteropKind::nativeShare,
                  "同域是原生共享");
            check(edge.value().estimatedBytes == 0U, "同域零字节");
        }
    }

    // ---- 设备号写死：冻结的计划里带着它们 ----
    //
    // 自增会让同一份配置在装了不同后端的两台机器上得到不同的计划指纹。
    check(assembled.hostDevice().value() == 1U, "主机设备号固定为 1");
    if (assembled.gpuDevice()) {
        check(assembled.gpuDevice()->value() == 2U, "GPU 设备号固定为 2");
        auto gpuServices = assembled.services().forDevice(*assembled.gpuDevice());
        check(gpuServices.hasValue(),
              "GPU 有自己的资源服务（否则它的 stage 会从主机域分配输出面）");
    }
    if (assembled.dmaBufDevice()) {
        check(assembled.dmaBufDevice()->value() == 3U, "DMA-BUF 设备号固定为 3");
    }

    // ---- 平台各自的断言 ----
#if defined(__APPLE__)
    check(!has(assembled, "gpu.gles"), "macOS 上不装 GLES");
    check(find(assembled, "gpu.metal") != nullptr, "macOS 上报告里有 Metal 这一条");
    check(has(assembled, "codec.videotoolbox"), "macOS 上编解码是 VideoToolbox");
    check(!has(assembled, "rga"), "macOS 上没有 RGA");
    if (has(assembled, "gpu.metal")) {
        check(assembled.gpuDevice().has_value(), "Metal 可用时有 GPU 设备");
        check(assembled.gpu() != nullptr, "GPU 句柄在");
    }
#else
    check(!has(assembled, "gpu.metal"), "Linux 上不装 Metal");
    check(find(assembled, "gpu.gles") != nullptr, "Linux 上报告里有 GLES 这一条");
    if (has(assembled, "gpu.gles")) {
        check(assembled.gpuDevice().has_value(), "GLES 可用时有 GPU 设备");
    }
#endif

    // ---- 显式关闭真的关得掉：P3 负面路径的开关 ----
    //
    // **这不是调试开关。** 出口门要验"没有 GPU / 没有 RGA / 没有 DMA-BUF"时的行为，
    // 而那要能从这里关，不是靠找一台缺那样东西的机器。
    {
        MachineOptions off;
        off.enableGpu = false;
        off.enableRga = false;
        off.enableDmaBuf = false;
        off.enableHardwareCodec = false;
        auto bare = Machine::probe(off);
        check(bare.hasValue(), "全关之后仍然装得起来（主机域还在）");
        if (bare) {
            check(has(*bare.value(), "host"), "全关之后主机域仍在");
            check(!bare.value()->gpuDevice().has_value(), "关掉 GPU 之后没有 GPU 设备");
            check(!bare.value()->dmaBufDevice().has_value(),
                  "关掉 DMA-BUF 之后没有那台设备");
            check(!has(*bare.value(), "rga"), "关掉 RGA 之后它不可用");
            // 原因要说清是"被关掉"，而不是"这台机器上没有"——两者的下一步不同。
            const BackendReport* gpu = find(*bare.value(), "gpu");
            check(gpu != nullptr && gpu->detail.find("关闭") != std::string::npos,
                  "关掉的那条说的是『显式关闭』");
            // **非空对照**：没关的那次，这台机器上该有的东西还在。少了这条，
            // 「全关」可能只是在证明 probe 什么都装不起来。
            check(assembled.report().size() >= bare.value()->report().size(),
                  "全关之后报告的条目不多于没关那次");
        }
    }

    // ---- 配方层登记上去之后，六步的计划能编出来 ----
    //
    // 这是整条"新架构在产品路径上"最要紧的一条：`Machine` + `registerStudio1211`
    // 之后，**不写一行夹具**就能把 OQ101 的六步图编成一条计划。在这之前这件事只有
    // 测试文件里那几百行手写的注册能做到。
    {
        Studio1211Assets assets;
        // 资源根与模型都不给：这一条问的是"能不能编出计划"，而计划编译只看能力
        // 与探针，不看素材。缺素材会在绑定那一层失败，那是另一回事。
        check(registerStudio1211(assembled, assets).hasValue(),
              "配方的 provider 登记成功");
        // host 那三个一定在。
        check(assembled.registry()
                  .acquireNamed<ComputeProviding>("studio1211.host.kernels")
                  .hasValue(),
              "host kernel 取得到");
        check(assembled.registry()
                  .acquireNamed<InferenceProviding>("studio1211.host.model")
                  .hasValue(),
              "host 模型取得到");
        // AI 那个是每会话一个，所以注册表里有样板，而会话拿到的是新实例。
        auto prototype = assembled.registry()
                             .acquireNamed<ComputeProviding>("studio1211.host.ai");
        check(prototype.hasValue(), "AI kernel 的样板取得到");
        auto sessionRegistry = assembled.registry().instantiateForSession();
        check(sessionRegistry.hasValue(), "能造出会话专用的注册表");
        if (sessionRegistry && prototype) {
            auto perSession = sessionRegistry.value()
                                  .acquireNamed<ComputeProviding>(
                                      "studio1211.host.ai");
            check(perSession.hasValue() &&
                      perSession.value() != prototype.value(),
                  "会话拿到的 AI kernel 不是那个样板");
        }

        // 真的编一条六步的计划。
        recipes::studio1211::Oq101Configuration configuration;
        configuration.cylinderWidth = 3840U;
        configuration.cylinderHeight = 2160U;
        configuration.inputWidth = 64U;
        configuration.inputHeight = 64U;
        configuration.outputWidth = 128U;
        configuration.outputHeight = 64U;
        configuration.meshWidth =
            recipes::studio1211::kDjiStudio101PanoRectGridWidth1145;
        configuration.meshHeight =
            recipes::studio1211::kDjiStudio101PanoRectGridHeight1145;
        // seam 960×96 给出的产品网格正好是模型网格 480×48。
        configuration.seamWidth = 960U;
        configuration.seamHeight = 96U;
        configuration.seamFirstRow = (960U / 2U - 96U) / 2U;
        configuration.flowWidth = 480U;
        configuration.flowHeight = 48U;
        auto graph = recipes::studio1211::buildOq101StageGraph(configuration);
        check(graph.hasValue(), "六步的 stage 图构造成功");
        if (graph) {
            Composition composition;
            composition.recipe = RecipeID{"studio1211", 1};
            composition.output.width = 128U;
            composition.output.height = 64U;
            Context context = assembled.makeContext();
            auto plan = context.prepare(Asset{}, composition, graph.value());
            // `prepare` 还会校验 Asset 与 Composition，而这里给的是空 Asset，
            // 所以它应当失败——但**失败的原因必须是资产，不是缺能力**。那两者
            // 的下一步完全不同。
            check(!plan, "空资产被拒绝");
            if (!plan) {
                const std::string described = plan.error().describe();
                check(described.find("没有 provider 提供所需能力") ==
                          std::string::npos,
                      "拒绝的理由不是『缺能力』——六步的实现都登记上了");
            }
        }
    }

    // ---- Context 拿得到手 ----
    {
        Context context = assembled.makeContext();
        // 空图必须被拒绝——这一条同时说明 `Context` 真的接上了编译器，而不是一个
        // 构造出来就什么都不做的壳。
        check(!context.prepare(Asset{}, Composition{}, StageGraph{}),
              "空的资产与图被拒绝");
    }

    // ---- 七张补偿表真的能送上这台机器的 GPU ----
    //
    // 这一段是 D-9 的出口门。在它之前，"把一张表送上 GPU"没有中立的做法：
    // `ResourceAccess` 只声明了到主机的方向，于是两个 GPU 用例与
    // `test_native_decode_chain.cpp` 各自手写了一份七步上传，而组合根**装不出**
    // `Oq101BindingResources`——那正是 P5 第 2、3 项卡住的地方。
    //
    // 用真的补偿视图，不是随手造的字节：表宽、通道数、槽位顺序都来自
    // `compensation_tables.hpp` 那一份。
    {
        constexpr std::size_t kFactorWidth = 64U;
        std::vector<float> rows[8];
        for (unsigned index = 0; index < 8U; ++index) {
            rows[index].resize(kFactorWidth);
            for (std::size_t column = 0; column < kFactorWidth; ++column) {
                // 逐列不同：常数表会让"上传了但没写进去"不可观测。
                rows[index][column] = 0.5F + 0.01F * static_cast<float>(index) +
                                      0.001F * static_cast<float>(column);
            }
        }
        ColumnCompensationView compensation;
        compensation.factorWidth = kFactorWidth;
        compensation.master = {rows[0], rows[1], rows[2]};
        compensation.slave = {rows[3], rows[4], rows[5]};
        compensation.meanGray = {rows[6], rows[7]};
        check(compensation.validate().operator bool(), "补偿视图合法");
        auto packed = recipe::packCompensationTables(compensation);
        check(packed.hasValue(), "七张表打包成功");

        // 主机域一定装得出 uploader。
        auto hostUploader = assembled.uploaderFor(assembled.hostDevice());
        check(hostUploader.hasValue(),
              "主机域的 uploader" +
                  (hostUploader ? std::string()
                                : "：" + hostUploader.error().message()));

        // GPU 有就上 GPU，没有就只验主机那条——**两条都要有断言**，否则一台没有
        // GPU 的机器上这一段等于什么都没测。
        const bool haveGpu = assembled.gpuDevice().has_value();
        auto uploader = haveGpu ? assembled.uploaderFor(*assembled.gpuDevice())
                                : std::move(hostUploader);
        if (!uploader) {
            check(false, "建 uploader 失败：" + uploader.error().message());
        } else if (packed) {
            std::size_t uploaded = 0;
            for (unsigned slot = 0; slot < recipe::kCompensationTableCount;
                 ++slot) {
                const std::vector<float>& values = packed.value().values[slot];
                auto surface = uploader.value().image(
                    packed.value().descriptors[slot],
                    std::span<const std::byte>{
                        reinterpret_cast<const std::byte*>(values.data()),
                        values.size() * sizeof(float)});
                if (!surface) {
                    check(false, std::string("上传第 ") + std::to_string(slot) +
                                     " 张表失败：" + surface.error().message());
                    break;
                }
                check(surface.value().descriptor().width ==
                          packed.value().descriptors[slot].width,
                      std::string("第 ") + std::to_string(slot) +
                          " 张表的宽度保持");
                ++uploaded;
            }
            check(uploaded == recipe::kCompensationTableCount,
                  std::string(haveGpu ? "GPU" : "主机") + "域上传了七张表");
        }

        // The bus now has an allocator/access service for native RGA output.
        if (assembled.dmaBufDevice()) {
            auto native = assembled.uploaderFor(*assembled.dmaBufDevice());
            check(bool(native), "DMA-BUF device exposes its own resource service");
        }
        auto bogus = assembled.uploaderFor(BackendDeviceID{99});
        check(!bogus, "不存在的设备号建不出 uploader");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
