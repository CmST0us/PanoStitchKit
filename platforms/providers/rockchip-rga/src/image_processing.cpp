#include "pano/platforms/rockchip/image_processing.hpp"

#include <utility>

#include "pano/platforms/rockchip/rga.hpp"

namespace pano::platforms::rockchip {
namespace {

using interop::dmabuf::kDmaBufDomain;

// RGA 在这一版里接的格式。**列出来而不是"凡是 8 位就行"**：
// 不在这张表里的格式 RGA 可能挑不到核，而那报的是 "no core match"，
// 与"这个 provider 不做这种格式"是两回事。
bool isSupportedFormat(const ImageDescriptor& descriptor) {
    if (descriptor.sample == SampleType::unorm8 &&
        (descriptor.channels == ChannelOrder::rgba ||
         descriptor.channels == ChannelOrder::bgra)) {
        return true;
    }
    if (descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        (descriptor.sample == SampleType::unorm8 ||
         descriptor.sample == SampleType::unorm16)) {
        return true;
    }
    return false;
}

// 是否是 RGBA8 之外的（也就是 YUV 的）格式。RGA 这条路上只有这两类。
bool isYuv(const ImageDescriptor& descriptor) noexcept {
    return descriptor.channels == ChannelOrder::yuv420SemiPlanar;
}

}  // namespace

ColorSpec::Matrix rgaActualMatrix(const ImageOperationRequest& request) noexcept {
    const bool sourceYuv = isYuv(request.source);
    const bool destinationYuv = isYuv(request.destination);
    if (sourceYuv && !destinationYuv) {
        // **YUV→RGB：BT.709**（2026-09-12 起）。色彩空间值此前写在源通道上被忽略、
        // 回落到 BT.601；D-6 改正之后它写在目的通道上，真的生效。实测数据在
        // `rga_im2d.cpp` 里那段注释。
        return ColorSpec::Matrix::bt709;
    }
    if (!sourceYuv && destinationYuv) {
        // RGB→YUV：legacy 把值放在了目的通道上，生效，确实是 BT.709。
        return ColorSpec::Matrix::bt709;
    }
    // 同类之间不转矩阵（YUV→YUV 是重排，RGB→RGB 是拷贝），所以"实际用了哪个
    // 矩阵"没有意义——按请求里的说法算相符。
    return request.destination.color.matrix;
}

bool rgaMatrixAgrees(const ImageOperationRequest& request) noexcept {
    const ColorSpec::Matrix declared = request.destination.color.matrix;
    if (declared == ColorSpec::Matrix::unspecified) return true;
    return declared == rgaActualMatrix(request);
}

bool RgaImageProcessing::supports(const ImageOperationRequest& request) const {
    // 这台机器上没有 RGA 时如实说不。返回 true 然后在第一帧失败，正是
    // `supports()` 存在要避免的事。
    if (!queryRgaSupport().available) return false;
    // **全景投影、任意 warp、融合不在这里。** `ImageProcessing` 的抬头明写了
    // 这一条，而 RGA 正是它描述的那种固定功能硬件。
    if (request.operation != ImageOperation::convert &&
        request.operation != ImageOperation::copy) {
        return false;
    }
    if (!request.source.valid() || !request.destination.valid()) return false;
    if (!isSupportedFormat(request.source) ||
        !isSupportedFormat(request.destination)) {
        return false;
    }
    // **声明的矩阵与实际会用的那个必须相符。** 见 `rgaMatrixAgrees` 的抬头。
    // D-6 改正之后两个方向都是 BT.709，所以这条检查现在很少拦住什么——留着是因为
    // 它拦的是"声明与实际不符"，而不是"某个具体的矩阵"：下一次有人改那两行时，
    // 声明会跟着一起变还是落后，全靠它。
    if (!rgaMatrixAgrees(request)) return false;
    // copy 不改格式也不改尺寸；改了就不是 copy 了。
    if (request.operation == ImageOperation::copy) {
        return request.source.width == request.destination.width &&
            request.source.height == request.destination.height &&
            request.source.sample == request.destination.sample &&
            request.source.channels == request.destination.channels;
    }
    // convert 这一版不改尺寸——缩放要先确定 RGA 的滤波与 portable 路径是否
    // 逐位一致，那是另一件事。
    return request.source.width == request.destination.width &&
        request.source.height == request.destination.height;
}

Result<ResourceLease> RgaImageProcessing::submit(
    const ImageOperationRequest& request, const ImageSurface& source,
    WritableLease destination) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "RGA 不做这次操作");
    }
    if (!source.valid() || source.domain() != kDmaBufDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "RGA 的源必须是 DMA-BUF 域的面");
    }
    if (!destination.valid() ||
        destination.descriptor().domain != kDmaBufDomain) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "RGA 的目的必须是 DMA-BUF 域的面");
    }
    // 提交的两端描述必须与请求一致——请求是计划筛候选时用的那份事实，
    // 提交时换一份就等于绕过了筛选。
    if (!(source.descriptor() == request.source)) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "提交的源描述与请求不一致");
    }
    // **源与目的不能是同一块。** RGA 原地转换的行为未定义，后果是输出一半新
    // 一半旧，而那不会报错。在发起之前就拒。
    if (source.lease().descriptor().allocation ==
        destination.descriptor().allocation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "RGA 不能原地转换：源与目的必须是两块不同的分配");
    }
    // 持有句柄不等于可以读。
    if (Status ready = source.ready().wait(); !ready) {
        return std::move(ready).error();
    }

    auto sourceImage = pool_->imageFor(source.lease().descriptor());
    if (!sourceImage) return std::move(sourceImage).error();
    auto destinationImage = pool_->imageFor(destination.descriptor());
    if (!destinationImage) return std::move(destinationImage).error();

    if (Status ok = convertDmaBuf(sourceImage.value(), destinationImage.value());
        !ok) {
        return std::move(ok).error();
    }
    ++operations_;
    // `convertDmaBuf` 是同步的（IM_SYNC）：返回时目的缓冲在设备端已完成，
    // 所以发布一个立即就绪的 Completion 是**真的**。改成异步提交的那天，
    // 这里必须换成真正的完成信号。
    return std::move(destination).publish(pano::Completion{});
}

}  // namespace pano::platforms::rockchip
