#include "pano/recipes/studio1211/host_compute.hpp"

#include <cstring>
#include <utility>
#include <vector>

#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/global_rotation.hpp"
#include "pano/platforms/host/nv12_bt709.hpp"
#include "pano/platforms/host/p010_bt709.hpp"
#include "pano/recipes/studio1211/compensation_tables.hpp"

namespace pano::recipes::studio1211 {
namespace {

// 这个 kernel 的输出必须是 BGRA8Unorm。`renderPanoRectCpuRemapBgra8` 复现的是
// 产品的 `rectEisCpuMaskSamplingShader`，它的 MRT 就是这个格式；换一种格式不是
// "同一个 kernel 的另一种输出"，是另一条数值链。
bool isBgra8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::bgra &&
        descriptor.bitsPerSample == 8 && descriptor.hasAlpha;
}

// 遮罩是 4 通道 8 位，编码方式写在描述符的 transfer 里。
//
// 四个通道装的是同一个码值（着色器读 `.r`）。**用 4 通道而不是 R8**，是因为
// GL ES 核心没有单通道 sRGB 格式：R8 的话 GLES 只能在着色器里算 EOTF，
// 与硬件的舍入不同。见头文件。
bool isMask(const ImageDescriptor& descriptor) {
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8) {
        return false;
    }
    if (descriptor.channels != ChannelOrder::rgba &&
        descriptor.channels != ChannelOrder::bgra) {
        return false;
    }
    // 编码方式必须**显式**。unspecified 不能默认成 sRGB——1.2.11 的 PNG 回退
    // 路径就是非 sRGB 的，猜错了整条过渡带的亮度都会偏。
    return descriptor.color.transfer == ColorSpec::Transfer::sRgb ||
        descriptor.color.transfer == ColorSpec::Transfer::linear;
}

// 硬件解码器交出来的那种面：P010（10 bit 4:2:0，两个 plane 交错 CbCr）。
//
// `bitsPerSample` 是 **10**，不是 16。`ImageDescriptor` 的注释把这条写死了：
// 「unorm16 容器里的 10 bit 样本记 10，不是 16」——容器宽度由 `sample` 说，
// 这一项说的是**有效位深**。`AppleVideoEncoding` 的 `isHostP010` 也是 10；写成
// 16 会让这一步声明的格式与解码器宣告的格式不相等，而计划里那个描述符正是下游
// 唯一能核对的东西。
// NV12：8 位半平面。与 `isP010` 分开列，两者只差样本类型与有效位——
// 合成一条"半平面"判据会让 10 bit 的面被 8 bit 那条路收下。
bool isNv12(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.bitsPerSample == 8;
}

bool isP010(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm16 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.bitsPerSample == 10;
}

// 两眼输入必须是 RGBA16Float。产品的 ordinary Main10 链在这里采的是 half 原图，
// 不是 8 bit 代理——`pano_rect.hpp` 的抬头把这条写成了硬约束。
bool isRgba16Float(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::float16 &&
        descriptor.channels == ChannelOrder::rgba &&
        descriptor.bitsPerSample == 16;
}

Result<platforms::host::Rgba16FloatSpan> asRgba16Float(
    const MappedImageView& view) {
    auto plane = view.plane(0U);
    if (!plane) return std::move(plane).error();
    platforms::host::Rgba16FloatSpan span;
    span.data = reinterpret_cast<const std::uint16_t*>(plane.value().data);
    span.width = plane.value().width;
    span.height = plane.value().height;
    // `Rgba16FloatSpan::rowStride` 的单位是**字节**，尽管 data 是 uint16*
    // （`rowAt()` 里先转 uint8* 再加）。这里一度按元素数换算过，于是 16 宽的
    // 图给出 64 而不是 128，validate() 当场判成"行跨度不足"。
    span.rowStride = plane.value().rowStride;
    auto ok = span.validate();
    if (!ok) return std::move(ok).error();
    return span;
}

// 把两张映射出来的 R8 面拷成 `PanoRectMaskPair`。
//
// 这里**必须**逐行拷：映射视图的行跨度未必等于宽度，而 PanoRectSrgbMask 里
// 的 encoded_red 是紧密排列的。按整块 memcpy 会在有 padding 的面上整幅错位。
Result<PanoRectMaskPair> copyMaskPair(const MappedImageView& masterView,
                                      const MappedImageView& slaveView,
                                      bool masterSrgb, bool slaveSrgb) {
    PanoRectMaskPair masks;
    const std::pair<const MappedImageView*, PanoRectSrgbMask*> sides[2] = {
        {&masterView, &masks.camera_0_master},
        {&slaveView, &masks.camera_1_slave},
    };
    for (const auto& side : sides) {
        auto plane = side.first->plane(0U);
        if (!plane) return std::move(plane).error();
        side.second->width = plane.value().width;
        side.second->height = plane.value().height;
        side.second->encoded_red.resize(
            static_cast<std::size_t>(plane.value().width) *
            plane.value().height);
        for (std::uint32_t row = 0; row < plane.value().height; ++row) {
            const std::uint8_t* source =
                plane.value().data + row * plane.value().rowStride;
            std::uint8_t* target = side.second->encoded_red.data() +
                static_cast<std::size_t>(row) * plane.value().width;
            // 四个通道装的是同一个码值，取第 0 个——着色器读的也是 `.r`。
            for (std::uint32_t x = 0; x < plane.value().width; ++x) {
                target[x] = source[x * 4U];
            }
        }
    }
    masks.camera_0_master.srgb_sampling = masterSrgb;
    masks.camera_1_slave.srgb_sampling = slaveSrgb;
    return masks;
}

}  // namespace

bool Studio1211HostCompute::supports(const ComputeRequest& request) const {
    if (!request.output.valid()) return false;
    // 不认识的名字如实拒绝。**不要**去匹配前缀或忽略大小写：kernel 名是契约，
    // 宽松匹配会让一个拼错的名字悄悄落到别的实现上。
    if (request.kernel == kP010DecodeKernel) {
        // 两只眼进、两只眼出。**一次两只**：见 `kP010DecodeKernel` 的抬头。
        return request.imageInputCount == 2U &&
            request.bufferInputCount == 0U &&
            request.outputCount == 2U &&
            request.parameterBytes == sizeof(P010DecodeKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kGlobalRotationKernel) {
        // 一张全景进、一张全景出。没有缓冲输入。
        return request.imageInputCount == 1U &&
            request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(GlobalRotationKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kP010EncodeKernel) {
        // 一张全景进、一张 P010 出。
        return request.imageInputCount == 1U &&
            request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(P010EncodeKernelParameters) &&
            isP010(request.output);
    }
    if (request.kernel == kNv12EncodeKernel) {
        // 一张全景进、一张 NV12 出。与 P010 那一条逐条相同，只有输出格式不同。
        return request.imageInputCount == 1U &&
            request.bufferInputCount == 0U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(Nv12EncodeKernelParameters) &&
            isNv12(request.output);
    }
    if (request.kernel == kPanoRectKernel) {
        // 四张图（两眼 + 两张遮罩）、两块网格缓冲、两张 MRT。
        // 要一张输出的请求如实拒绝：产品的 PanoRect 就是双 MRT，只收一张的
        // 调用方要么会丢一眼，要么会把光栅跑两遍。
        return request.imageInputCount == 4U &&
            request.bufferInputCount == 2U &&
            request.outputCount == 2U &&
            request.parameterBytes == sizeof(PanoRectKernelParameters) &&
            isBgra8(request.output);
    }
    if (request.kernel == kCylinderKernel) {
        // 三张图：slave 原图、master 原图、AI 拼好的 seam。两块缓冲：网格的
        // master / slave texcoord 表。
        return request.imageInputCount == 3U &&
            request.bufferInputCount == 2U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(CylinderKernelParameters) &&
            isRgba16Float(request.output);
    }
    if (request.kernel == kCylinderCpstKernel) {
        // 上面三张，**加上七张逐列补偿表**。七张而不是把它们合成一张：
        // 它们的宽度不同（因子表、alpha 表、边缘表各有自己的宽度），
        // 而 Metal 那边它们本来就是七张一行高的浮点纹理。
        return request.imageInputCount == 10U &&
            request.bufferInputCount == 2U &&
            request.outputCount == 1U &&
            request.parameterBytes == sizeof(CylinderCpstKernelParameters) &&
            isRgba16Float(request.output);
    }
    return false;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submit(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "host 配方 kernel 不支持这次请求：" + request.kernel);
    }
    // 数量由 provider 自己核对，不相信调用方——`media.hpp` 明写了这一条，
    // 而且明写了对不上时不要按较短的那个截断。
    if (images.size() != request.imageInputCount ||
        buffers.size() != request.bufferInputCount ||
        parameters.size() != request.parameterBytes ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid()) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "输出写租约无效");
        }
        if (output.descriptor().domain != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出不在本 provider 的资源域上");
        }
    }
    // 所有输入必须与本 provider 同域。跨域要先由 `ResourceInterop` 协商出一条
    // 边并插入显式的 Transfer 节点——在这里"顺手读一下"就等于绕过预算与诊断。
    for (const ImageSurface& image : images) {
        if (!image.valid()) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "输入图像面无效");
        }
        if (image.domain() != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入图像不在本 provider 的资源域上");
        }
    }
    for (const BufferSurface& buffer : buffers) {
        if (!buffer.valid() || buffer.domain() != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入缓冲无效或不在本 provider 的资源域上");
        }
    }

    if (request.kernel == kP010DecodeKernel) {
        return submitP010Decode(request, images, parameters, outputs);
    }
    if (request.kernel == kP010EncodeKernel) {
        return submitP010Encode(request, images, parameters, outputs);
    }
    if (request.kernel == kNv12EncodeKernel) {
        return submitNv12Encode(request, images, parameters, outputs);
    }
    if (request.kernel == kGlobalRotationKernel) {
        return submitGlobalRotation(request, images, parameters, outputs);
    }
    if (request.kernel == kCylinderKernel) {
        return submitCylinder(request, images, buffers, parameters, outputs);
    }
    if (request.kernel == kCylinderCpstKernel) {
        return submitCylinderCpst(request, images, buffers, parameters, outputs);
    }
    return submitPanoRect(request, images, buffers, parameters, outputs);
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitGlobalRotation(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    GlobalRotationKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转的参数尺寸与输出描述不一致");
    }
    if (!isRgba16Float(images[0].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "全局旋转的输入必须是 RGBA16Float");
    }
    auto view = access_->mapRead(images[0]);
    if (!view) return std::move(view).error();
    auto source = asRgba16Float(*view.value());
    if (!source) return std::move(source).error();
    GlobalRotation3 rotation;
    rotation.values = params.rowMajor;
    auto rendered = platforms::host::renderGlobalRotationRgba16Float(
        source.value(), rotation, params.outputWidth, params.outputHeight);
    if (!rendered) return std::move(rendered).error();

    auto target = access_->mapOutput(outputs[0], request.output);
    if (!target) return std::move(target).error();
    auto plane = target.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes =
        static_cast<std::size_t>(params.outputWidth) * 4U *
        sizeof(std::uint16_t);
    for (std::uint32_t row = 0; row < params.outputHeight; ++row) {
        std::memcpy(plane.value().data + row * plane.value().rowStride,
                    rendered.value().half_bits.data() +
                        static_cast<std::size_t>(row) * params.outputWidth * 4U,
                    rowBytes);
    }
    // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
    target.value().reset();
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitP010Encode(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    P010EncodeKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.width != request.output.width ||
        params.height != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 编码转换的参数尺寸与输出描述不一致");
    }
    // Cb/Cr 每 2×2 一对，所以宽高必须都是偶数。奇数不会报错，只会让最后一行
    // 或一列的色度取到越界的那一对。
    if (params.width % 2U != 0U || params.height % 2U != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 的宽高必须都是偶数");
    }
    const ImageDescriptor& source = images[0].descriptor();
    if (!isRgba16Float(source)) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "P010 编码转换的输入必须是 RGBA16Float");
    }
    if (source.width != params.width || source.height != params.height) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "P010 编码转换的输入尺寸与参数不一致");
    }

    auto view = access_->mapRead(images[0]);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    auto target = access_->mapOutput(outputs[0], request.output);
    if (!target) return std::move(target).error();
    auto luma = target.value()->plane(0U);
    if (!luma) return std::move(luma).error();
    auto chroma = target.value()->plane(1U);
    if (!chroma) return std::move(chroma).error();

    platforms::host::ConstRgba16FloatImage input;
    input.width = params.width;
    input.height = params.height;
    input.rowStrideBytes = plane.value().rowStride;
    input.data = std::span<const std::uint16_t>{
        reinterpret_cast<const std::uint16_t*>(plane.value().data),
        plane.value().rowStride / sizeof(std::uint16_t) * params.height};
    platforms::host::P010Image output;
    output.width = params.width;
    output.height = params.height;
    output.luma = {std::span<std::uint16_t>{
                       reinterpret_cast<std::uint16_t*>(luma.value().data),
                       luma.value().rowStride / sizeof(std::uint16_t) *
                           params.height},
                   luma.value().rowStride};
    output.chroma = {std::span<std::uint16_t>{
                         reinterpret_cast<std::uint16_t*>(chroma.value().data),
                         chroma.value().rowStride / sizeof(std::uint16_t) *
                             (params.height / 2U)},
                     chroma.value().rowStride};
    if (Status ok = platforms::host::convertRgba16FloatToP010(input, output);
        !ok) {
        return std::move(ok).error();
    }
    // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
    target.value().reset();
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitNv12Encode(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    Nv12EncodeKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.width != request.output.width ||
        params.height != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "NV12 编码转换的参数尺寸与输出描述不一致");
    }
    if (params.width % 2U != 0U || params.height % 2U != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "NV12 的宽高必须都是偶数");
    }
    const ImageDescriptor& source = images[0].descriptor();
    if (!isRgba16Float(source)) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "NV12 编码转换的输入必须是 RGBA16Float");
    }
    if (source.width != params.width || source.height != params.height) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "NV12 编码转换的输入尺寸与参数不一致");
    }

    auto view = access_->mapRead(images[0]);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    auto target = access_->mapOutput(outputs[0], request.output);
    if (!target) return std::move(target).error();
    auto luma = target.value()->plane(0U);
    if (!luma) return std::move(luma).error();
    auto chroma = target.value()->plane(1U);
    if (!chroma) return std::move(chroma).error();

    platforms::host::ConstRgba16FloatImage input;
    input.width = params.width;
    input.height = params.height;
    input.rowStrideBytes = plane.value().rowStride;
    input.data = std::span<const std::uint16_t>{
        reinterpret_cast<const std::uint16_t*>(plane.value().data),
        plane.value().rowStride / sizeof(std::uint16_t) * params.height};
    platforms::host::Nv12Image output;
    output.width = params.width;
    output.height = params.height;
    output.lumaRowStride = luma.value().rowStride;
    output.chromaRowStride = chroma.value().rowStride;
    output.luma = std::span<std::uint8_t>{
        luma.value().data, luma.value().rowStride * params.height};
    output.chroma = std::span<std::uint8_t>{
        chroma.value().data, chroma.value().rowStride * (params.height / 2U)};
    if (Status ok = platforms::host::convertRgba16FloatToNv12(input, output);
        !ok) {
        return std::move(ok).error();
    }
    // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
    target.value().reset();
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitP010Decode(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    P010DecodeKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.width != request.output.width ||
        params.height != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "P010 转换的参数尺寸与输出描述不一致");
    }
    // **两眼的顺序原样保留**：images[0] 出 outputs[0]。这一步不换位——换位的
    // 那一处是 Cylinder（它的契约是 slave 在前），而在这里换会让下游的两次换位
    // 抵消掉，画面看起来对，只是两眼各带了另一只的颜色转换舍入。
    for (std::size_t eye = 0; eye < images.size(); ++eye) {
        const ImageDescriptor& descriptor = images[eye].descriptor();
        if (!isP010(descriptor)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "P010 转换的输入必须是 P010")
                .with("eye", std::to_string(eye));
        }
        if (descriptor.width != params.width ||
            descriptor.height != params.height) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "P010 输入的尺寸与参数不一致")
                .with("eye", std::to_string(eye));
        }
        auto view = access_->mapRead(images[eye]);
        if (!view) return std::move(view).error();
        auto luma = view.value()->plane(0U);
        if (!luma) return std::move(luma).error();
        auto chroma = view.value()->plane(1U);
        if (!chroma) return std::move(chroma).error();

        auto target = access_->mapOutput(outputs[eye], request.output);
        if (!target) return std::move(target).error();
        auto plane = target.value()->plane(0U);
        if (!plane) return std::move(plane).error();

        platforms::host::ConstP010Image input;
        input.width = params.width;
        input.height = params.height;
        input.luma = {std::span<const std::uint16_t>{
                          reinterpret_cast<const std::uint16_t*>(
                              luma.value().data),
                          luma.value().rowStride / sizeof(std::uint16_t) *
                              params.height},
                      luma.value().rowStride};
        input.chroma = {std::span<const std::uint16_t>{
                            reinterpret_cast<const std::uint16_t*>(
                                chroma.value().data),
                            chroma.value().rowStride / sizeof(std::uint16_t) *
                                (params.height / 2U)},
                        chroma.value().rowStride};
        platforms::host::Rgba16FloatImage output;
        output.width = params.width;
        output.height = params.height;
        output.rowStrideBytes = plane.value().rowStride;
        output.data = std::span<std::uint16_t>{
            reinterpret_cast<std::uint16_t*>(plane.value().data),
            plane.value().rowStride / sizeof(std::uint16_t) * params.height};
        if (Status ok = platforms::host::convertP010ToRgba16Float(input, output);
            !ok) {
            return std::move(ok).error();
        }
    }
    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (WritableLease& output : outputs) {
        // host 上算完就是算完了：**已完成**的信号，与这个适配里另外三个
        // kernel 一致。给一个默认构造的 `Completion` 会让下游一直等一个
        // 永远不会到的信号。
        auto lease = std::move(output).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    return published;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitPanoRect(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    PanoRectKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    // 行区间的两种错法要分开报：倒序与越界是不同的输入错误。
    if (params.masterRowBegin > params.masterRowEnd ||
        params.slaveRowBegin > params.slaveRowEnd) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "网格行区间倒序");
    }
    if (params.masterRowEnd > params.meshHeight ||
        params.slaveRowEnd > params.meshHeight) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "网格行区间超出网格高度");
    }

    if (!isRgba16Float(images[0].descriptor()) ||
        !isRgba16Float(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两眼输入必须是 RGBA16Float");
    }
    if (!isMask(images[2].descriptor()) || !isMask(images[3].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "PanoRect 的两张遮罩必须是 4 通道 8 位，"
                         "且显式标明 sRGB 或线性编码");
    }

    // **按元素数比，不按字节数比**：elementStride 与 sizeof(PanoMeshTexCoord)
    // 对不上时字节数可能仍然"够大"，而那种情况下逐元素读到的是错位的数据，
    // 不是越界。
    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    auto masterView = access_->mapRead(images[0]);
    if (!masterView) return std::move(masterView).error();
    auto slaveView = access_->mapRead(images[1]);
    if (!slaveView) return std::move(slaveView).error();
    auto masterMaskView = access_->mapRead(images[2]);
    if (!masterMaskView) return std::move(masterMaskView).error();
    auto slaveMaskView = access_->mapRead(images[3]);
    if (!slaveMaskView) return std::move(slaveMaskView).error();
    auto masterMeshView = access_->mapReadBuffer(buffers[0]);
    if (!masterMeshView) return std::move(masterMeshView).error();
    auto slaveMeshView = access_->mapReadBuffer(buffers[1]);
    if (!slaveMeshView) return std::move(slaveMeshView).error();

    auto master = asRgba16Float(*masterView.value());
    if (!master) return std::move(master).error();
    auto slave = asRgba16Float(*slaveView.value());
    if (!slave) return std::move(slave).error();

    EisDualCameraCpuMesh mesh;
    mesh.width = params.meshWidth;
    mesh.height = params.meshHeight;
    mesh.masterRowBegin = params.masterRowBegin;
    mesh.masterRowEnd = params.masterRowEnd;
    mesh.slaveRowBegin = params.slaveRowBegin;
    mesh.slaveRowEnd = params.slaveRowEnd;
    mesh.master.resize(meshPoints);
    mesh.slave.resize(meshPoints);
    std::memcpy(mesh.master.data(), masterMeshView.value()->data(),
                meshPoints * sizeof(PanoMeshTexCoord));
    std::memcpy(mesh.slave.data(), slaveMeshView.value()->data(),
                meshPoints * sizeof(PanoMeshTexCoord));

    auto masks = copyMaskPair(
        *masterMaskView.value(), *slaveMaskView.value(),
        images[2].descriptor().color.transfer == ColorSpec::Transfer::sRgb,
        images[3].descriptor().color.transfer == ColorSpec::Transfer::sRgb);
    if (!masks) return std::move(masks).error();

    // **按全幅的坐标渲染那一条带。** 见 `PanoRectKernelParameters::panoramaHeight`：
    // 把输出面的高度当全幅会把整个球压进这几百行。
    const std::uint32_t panoramaHeight =
        params.panoramaHeight != 0U ? params.panoramaHeight : params.outputHeight;
    if (static_cast<std::uint64_t>(params.firstRow) + params.outputHeight >
        panoramaHeight) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "PanoRect 的带子越出全幅光栅")
            .with("firstRow", std::to_string(params.firstRow))
            .with("rows", std::to_string(params.outputHeight))
            .with("panoramaHeight", std::to_string(panoramaHeight));
    }
    auto rendered = renderPanoRectCpuMeshBgra8Rows(
        mesh, masks.value(), params.outputWidth, panoramaHeight, params.firstRow,
        params.outputHeight, master.value(), slave.value());
    if (!rendered) return std::move(rendered).error();

    // **顺序在这里显式写出来。** outputs 按 camera 序号：[0]=master/lower、
    // [1]=slave/upper；而 `PanoRectBgra8Pair` 的字段顺序是 upper 在前。两处
    // 不一致是有意的，靠"看起来一一对应"写就会把两眼互换而不报任何错。
    const platforms::host::ImageBuffer* const ordered[2] = {
        &rendered.value().lower,  // camera 0 / master
        &rendered.value().upper,  // camera 1 / slave
    };

    const std::size_t rowBytes = static_cast<std::size_t>(params.outputWidth) *
        pano::bytesPerPixel(request.output.sample,
                                       request.output.channels);
    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        auto target = access_->mapOutput(outputs[index], request.output);
        if (!target) return std::move(target).error();
        auto plane = target.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t row = 0; row < params.outputHeight; ++row) {
            std::memcpy(plane.value().data + row * plane.value().rowStride,
                        ordered[index]->pixels.data() +
                            row * ordered[index]->rowStride,
                        rowBytes);
        }
        // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
        target.value().reset();
        auto lease = std::move(outputs[index]).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }

    ++dispatches_;
    return published;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitCylinder(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    CylinderKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    // 行区间必须落在网格高度内且非倒序。**逐条比，不合并**：
    // `begin <= end <= height` 写成一条链式比较看着紧凑，但越界与倒序是两种
    // 不同的输入错误，合并之后诊断分不出是哪一种。
    if (params.masterRowBegin > params.masterRowEnd ||
        params.slaveRowBegin > params.slaveRowEnd) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "网格行区间倒序");
    }
    if (params.masterRowEnd > params.meshHeight ||
        params.slaveRowEnd > params.meshHeight) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "网格行区间超出网格高度");
    }

    // 纹理顺序：colorTexture0 = slave/Camera01（顶），colorTexture1 =
    // master/Camera00（底），第三张是 AI 拼好的 seam。这个顺序写在
    // `renderEisCpuCylinderRgba16Float` 的注释里，颠倒了不会报错，只会上下翻。
    if (!isRgba16Float(images[0].descriptor()) ||
        !isRgba16Float(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的两眼原图必须是 RGBA16Float");
    }
    // 下游也会拒绝非 BGRA 的 seam，但它收的是 `View`——`sample` 与
    // `bitsPerSample` 在转换时就丢了，只剩 ChannelOrder。所以一张 unorm16/bgra
    // 的 seam 下游看不出问题，会被按 8 位采样，读到错位的像素而不是错误。
    // **那种输入只有这里拦得住**，这条不是重复校验。
    if (!isBgra8(images[2].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的 seam 输入必须是 BGRA8（AI 输出的原格式，"
                         "不要人工升位）");
    }

    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    auto slaveView = access_->mapRead(images[0]);
    if (!slaveView) return std::move(slaveView).error();
    auto masterView = access_->mapRead(images[1]);
    if (!masterView) return std::move(masterView).error();
    auto seamView = access_->mapRead(images[2]);
    if (!seamView) return std::move(seamView).error();
    auto masterMesh = access_->mapReadBuffer(buffers[0]);
    if (!masterMesh) return std::move(masterMesh).error();
    auto slaveMesh = access_->mapReadBuffer(buffers[1]);
    if (!slaveMesh) return std::move(slaveMesh).error();

    auto slaveColor = asRgba16Float(*slaveView.value());
    if (!slaveColor) return std::move(slaveColor).error();
    auto masterColor = asRgba16Float(*masterView.value());
    if (!masterColor) return std::move(masterColor).error();

    auto seamPlane = seamView.value()->plane(0U);
    if (!seamPlane) return std::move(seamPlane).error();
    platforms::host::ImageSpan seam{seamPlane.value().data,
                                    seamPlane.value().rowStride,
                                    images[2].descriptor()};
    if (Status ok = seam.validate(); !ok) return std::move(ok).error();

    EisDualCameraCpuMesh mesh;
    mesh.width = params.meshWidth;
    mesh.height = params.meshHeight;
    mesh.masterRowBegin = params.masterRowBegin;
    mesh.masterRowEnd = params.masterRowEnd;
    mesh.slaveRowBegin = params.slaveRowBegin;
    mesh.slaveRowEnd = params.slaveRowEnd;
    mesh.master.resize(meshPoints);
    mesh.slave.resize(meshPoints);
    std::memcpy(mesh.master.data(), masterMesh.value()->data(),
                meshPoints * sizeof(PanoMeshTexCoord));
    std::memcpy(mesh.slave.data(), slaveMesh.value()->data(),
                meshPoints * sizeof(PanoMeshTexCoord));

    EisCpuCylinderOptions options;
    options.stitch_width = params.stitchWidth;
    options.effect_control.texture_height = params.effectTextureHeight;
    options.mesh_contains_intra_frame_stabilization =
        params.meshContainsIntraFrameStabilization != 0U;

    auto rendered = renderEisCpuCylinderRgba16Float(
        mesh, slaveColor.value(), masterColor.value(), seam,
        params.outputWidth, params.outputHeight, options);
    if (!rendered) return std::move(rendered).error();

    auto target = access_->mapOutput(outputs[0], request.output);
    if (!target) return std::move(target).error();
    auto plane = target.value()->plane(0U);
    if (!plane) return std::move(plane).error();

    const std::size_t rowBytes = static_cast<std::size_t>(params.outputWidth) *
        4U * sizeof(std::uint16_t);
    for (std::uint32_t row = 0; row < params.outputHeight; ++row) {
        std::memcpy(plane.value().data + row * plane.value().rowStride,
                    reinterpret_cast<const std::uint8_t*>(
                        rendered.value().half_bits.data()) +
                        row * rendered.value().rowStride,
                    rowBytes);
    }

    ++dispatches_;
    target.value().reset();
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<std::vector<ResourceLease>> Studio1211HostCompute::submitCylinderCpst(
    const ComputeRequest& request, std::span<const ImageSurface> images,
    std::span<const BufferSurface> buffers,
    std::span<const std::byte> parameters, std::span<WritableLease> outputs) {
    CylinderCpstKernelParameters params{};
    std::memcpy(&params, parameters.data(), sizeof(params));
    if (params.outputWidth != request.output.width ||
        params.outputHeight != request.output.height) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的输出尺寸与请求的输出描述不一致");
    }
    if (params.meshWidth == 0U || params.meshHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "参数块里的网格尺寸不能为零");
    }
    if (params.masterRowBegin > params.masterRowEnd ||
        params.slaveRowBegin > params.slaveRowEnd) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "网格行区间倒序");
    }
    if (params.masterRowEnd > params.meshHeight ||
        params.slaveRowEnd > params.meshHeight) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "网格行区间超出网格高度");
    }
    // **host 这条链没有纹理缩放。** 接一个不是 1 的值就得发明一个产品没有的
    // 行为；如实拒绝比那诚实。Metal 那边它是着色器的一个参数。
    if (params.textureScale != 1.0F) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "host 的柱面实现只接 textureScale == 1");
    }
    if (Status ok = validateCpstAlphaHeights(params.extAlphaHeight,
                                             params.edgeExtAlphaHeight,
                                             params.cpstSourceHeight);
        !ok) {
        return std::move(ok).error();
    }

    if (!isRgba16Float(images[0].descriptor()) ||
        !isRgba16Float(images[1].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的两眼原图必须是 RGBA16Float");
    }
    if (!isBgra8(images[2].descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "Cylinder 的 seam 输入必须是 BGRA8");
    }
    // 七张补偿表：一行高的 float32。四通道的三个分量装 Y/Cr/Cb，两通道的装
    // master/slave 两路——与 Metal 那边的纹理布局是同一套，因为那边它们本来
    // 就是这七张纹理。
    // 哪一张几个通道由 `compensation_tables.hpp` 说，不在这里再写一份。
    for (unsigned table = 0; table < kCompensationTableCount; ++table) {
        const auto slot = static_cast<CompensationTableSlot>(table);
        const ImageDescriptor& descriptor =
            images[cylinderCpstImageIndex(slot)].descriptor();
        if (descriptor.height != 1U || descriptor.width == 0U ||
            descriptor.sample != SampleType::float32 ||
            descriptor.bitsPerSample != 32) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "逐列补偿表必须是一行高的 float32")
                .with("table", compensationTableName(slot));
        }
        const ChannelOrder expected = compensationTableChannels(slot) == 4U
                                          ? ChannelOrder::rgba
                                          : ChannelOrder::rg;
        if (descriptor.channels != expected) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "逐列补偿表的通道数与它承载的分量数不符")
                .with("table", compensationTableName(slot));
        }
    }

    const std::size_t meshPoints =
        static_cast<std::size_t>(params.meshWidth) * params.meshHeight;
    for (const BufferSurface& buffer : buffers) {
        if (buffer.descriptor().elementStride != sizeof(PanoMeshTexCoord)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素跨度与 PanoMeshTexCoord 不符");
        }
        if (buffer.descriptor().elementCount() != meshPoints) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "网格缓冲的元素数与网格尺寸不符");
        }
    }

    auto slaveView = access_->mapRead(images[0]);
    if (!slaveView) return std::move(slaveView).error();
    auto masterView = access_->mapRead(images[1]);
    if (!masterView) return std::move(masterView).error();
    auto seamView = access_->mapRead(images[2]);
    if (!seamView) return std::move(seamView).error();
    auto masterMesh = access_->mapReadBuffer(buffers[0]);
    if (!masterMesh) return std::move(masterMesh).error();
    auto slaveMesh = access_->mapReadBuffer(buffers[1]);
    if (!slaveMesh) return std::move(slaveMesh).error();

    auto slaveColor = asRgba16Float(*slaveView.value());
    if (!slaveColor) return std::move(slaveColor).error();
    auto masterColor = asRgba16Float(*masterView.value());
    if (!masterColor) return std::move(masterColor).error();
    auto seamPlane = seamView.value()->plane(0U);
    if (!seamPlane) return std::move(seamPlane).error();
    platforms::host::ImageSpan seam{seamPlane.value().data,
                                    seamPlane.value().rowStride,
                                    images[2].descriptor()};
    if (Status ok = seam.validate(); !ok) return std::move(ok).error();

    // 七张表拆回二十行。**顺序写出来**：装错一个分量不会报错，只会让补偿在
    // 某一路或某一个通道上失效。
    std::unique_ptr<MappedImageView> tables[kCompensationTableCount];
    for (unsigned table = 0; table < kCompensationTableCount; ++table) {
        auto view = access_->mapRead(
            images[cylinderCpstImageIndex(
                static_cast<CompensationTableSlot>(table))]);
        if (!view) return std::move(view).error();
        tables[table] = std::move(view).value();
    }
    const auto row = [&](unsigned table, unsigned channel,
                         unsigned channels) -> Result<std::vector<float>> {
        auto plane = tables[table]->plane(0U);
        if (!plane) return std::move(plane).error();
        const std::size_t width =
            images[cylinderCpstImageIndex(
                       static_cast<CompensationTableSlot>(table))]
                .descriptor()
                .width;
        const auto* values =
            reinterpret_cast<const float*>(plane.value().data);
        std::vector<float> out(width);
        for (std::size_t index = 0; index < width; ++index) {
            out[index] = values[index * channels + channel];
        }
        return out;
    };
    AiSepCpstPayload cpst;
    cpst.factor_width = images[3].descriptor().width;
    cpst.ext_alpha_h = params.extAlphaHeight;
    cpst.edge_ext_alpha_h = params.edgeExtAlphaHeight;
    struct Slot {
        std::vector<float>* target;
        CompensationTableSlot table;
        unsigned channel;
    };
    // 表号与通道数都从枚举取：数字写在这里就会变成第二份说法，而两份说法
    // 分叉时画面只是某一路补偿失效。
    constexpr auto kFactor00 = CompensationTableSlot::factor00;
    constexpr auto kFactor01 = CompensationTableSlot::factor01;
    constexpr auto kAlpha = CompensationTableSlot::alpha;
    constexpr auto kMeanGray = CompensationTableSlot::meanGray;
    constexpr auto kEdge00 = CompensationTableSlot::edgeFactor00;
    constexpr auto kEdge01 = CompensationTableSlot::edgeFactor01;
    constexpr auto kEdgeAlpha = CompensationTableSlot::edgeAlpha;
    const Slot slots[] = {
        {&cpst.y00, kFactor00, 0U},         {&cpst.cr00, kFactor00, 1U},
        {&cpst.cb00, kFactor00, 2U},        {&cpst.y01, kFactor01, 0U},
        {&cpst.cr01, kFactor01, 1U},        {&cpst.cb01, kFactor01, 2U},
        {&cpst.alpha00, kAlpha, 0U},        {&cpst.alpha01, kAlpha, 1U},
        {&cpst.mean_gray00, kMeanGray, 0U}, {&cpst.mean_gray01, kMeanGray, 1U},
        {&cpst.edge_y_00, kEdge00, 0U},     {&cpst.edge_cr_00, kEdge00, 1U},
        {&cpst.edge_cb_00, kEdge00, 2U},    {&cpst.edge_y_01, kEdge01, 0U},
        {&cpst.edge_cr_01, kEdge01, 1U},    {&cpst.edge_cb_01, kEdge01, 2U},
        {&cpst.edge_alpha_00, kEdgeAlpha, 0U},
        {&cpst.edge_alpha_01, kEdgeAlpha, 1U},
    };
    // **边缘高度为零时那三张表是占位，不是数据。**
    //
    // 产品这条路上没有边缘表：参考实现的 getter 省略全部 edge key
    // （`compensation_images.cpp` 把 1.2.11 的那处 32 位截断记成了理由），所以
    // `edgeExtAlphaHeight` 恒为 0。可是 stage 的图像输入数是固定的十张，那三张
    // 必须有面，于是 `packCompensationTables` 给出 1 宽的占位。把占位当数据拆
    // 出来会让 payload 的 `validate()` 拒绝（"edge 高度为零但 edge 数据非空"）,
    // 而那条拒绝是对的——是这里不该拆。
    //
    // 占位本身也要核对：真的边缘表配上 0 高度说明调用方少写了一个参数，静静
    // 忽略它会让边缘补偿整段失效而不报错。
    const bool edgePlaceholders = params.edgeExtAlphaHeight == 0;
    if (edgePlaceholders) {
        for (const CompensationTableSlot slot :
             {CompensationTableSlot::edgeFactor00,
              CompensationTableSlot::edgeFactor01,
              CompensationTableSlot::edgeAlpha}) {
            if (images[cylinderCpstImageIndex(slot)].descriptor().width != 1U) {
                return makeError(domain::platform, ErrorCode::invalidArgument,
                                 "边缘 alpha 高度为零，但边缘表不是 1 宽的占位")
                    .with("table", compensationTableName(slot))
                    .with("width",
                          std::to_string(images[cylinderCpstImageIndex(slot)]
                                             .descriptor()
                                             .width));
            }
        }
    }
    for (const Slot& slot : slots) {
        const bool isEdge = slot.table == CompensationTableSlot::edgeFactor00 ||
            slot.table == CompensationTableSlot::edgeFactor01 ||
            slot.table == CompensationTableSlot::edgeAlpha;
        if (edgePlaceholders && isEdge) continue;
        auto values = row(static_cast<unsigned>(slot.table), slot.channel,
                          compensationTableChannels(slot.table));
        if (!values) return std::move(values).error();
        *slot.target = std::move(values).value();
    }
    cpst.valid = true;
    if (Status ok = cpst.validate(); !ok) return std::move(ok).error();

    EisDualCameraCpuMesh mesh;
    mesh.width = params.meshWidth;
    mesh.height = params.meshHeight;
    mesh.masterRowBegin = params.masterRowBegin;
    mesh.masterRowEnd = params.masterRowEnd;
    mesh.slaveRowBegin = params.slaveRowBegin;
    mesh.slaveRowEnd = params.slaveRowEnd;
    mesh.master.resize(meshPoints);
    mesh.slave.resize(meshPoints);
    std::memcpy(mesh.master.data(), masterMesh.value()->data(),
                meshPoints * sizeof(PanoMeshTexCoord));
    std::memcpy(mesh.slave.data(), slaveMesh.value()->data(),
                meshPoints * sizeof(PanoMeshTexCoord));

    EisCpuCylinderOptions options;
    options.stitch_width = params.stitchWidth;
    // host 那条链里 CPST 的 alpha 比例是相对 `effect_control.texture_height`
    // 算的，而那正是参数块里的 `cpstSourceHeight`——不是输入面的高度。
    options.effect_control.texture_height = params.cpstSourceHeight;
    options.mesh_contains_intra_frame_stabilization =
        params.meshContainsIntraFrameStabilization != 0U;

    auto rendered = renderEisCpuCylinderRgba16Float(
        mesh, slaveColor.value(), masterColor.value(), seam,
        params.outputWidth, params.outputHeight, cpst, options);
    if (!rendered) return std::move(rendered).error();

    auto target = access_->mapOutput(outputs[0], request.output);
    if (!target) return std::move(target).error();
    auto plane = target.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes = static_cast<std::size_t>(params.outputWidth) *
        4U * sizeof(std::uint16_t);
    for (std::uint32_t line = 0; line < params.outputHeight; ++line) {
        std::memcpy(plane.value().data + line * plane.value().rowStride,
                    reinterpret_cast<const std::uint8_t*>(
                        rendered.value().half_bits.data()) +
                        line * rendered.value().rowStride,
                    rowBytes);
    }
    ++dispatches_;
    target.value().reset();
    auto lease = std::move(outputs[0]).publish(immediateCompletion());
    if (!lease) return std::move(lease).error();
    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

}  // namespace pano::recipes::studio1211
