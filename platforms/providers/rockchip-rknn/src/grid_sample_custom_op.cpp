// `cstGridSample` 在 librknnrt 上的实现。只在有 RKNN 的平台编译。
//
// 抬头的理由写在 `rknn_custom_ops.hpp` 里。这一份只做四件事：核对张量的形状与
// 类型、把 fp16 解成 float、调 host 那份重采样、再打回 fp16。**数值不在这里。**

#include "pano/platforms/rockchip/rknn_custom_ops.hpp"

#include <rknn_api.h>
#include <rknn_custom_op.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/grid_sample.hpp"

namespace pano::platforms::rockchip {
namespace {

// 回调是 C 的函数指针，`rknn_custom_op` 里没有可挂用户数据的字段，所以计数只能
// 是这个翻译单元里的静态量。用 atomic：同一个进程里可以有多个 context，
// 各自在自己的线程里 run。
std::atomic<std::size_t> g_invocations{0};

// 每次 compute 都从张量属性重新读几何。**不缓存**：同一个 context 里十个
// `cstGridSample` 的形状互不相同（288×6×48 与 1152×12×96 两种），缓存上一次的
// 几何会在第二个节点上算错，而不会报错。
struct Geometry {
    std::size_t batch = 0;
    std::size_t channels = 0;
    std::size_t height = 0;
    std::size_t width = 0;
    std::size_t outHeight = 0;
    std::size_t outWidth = 0;
};

void complain(const char* what) {
    std::fprintf(stderr, "cstGridSample: %s\n", what);
}

// 只接 fp16 与 fp32。模型是 `float_dtype='float16'` 编的，所以实际会是前者；
// fp32 留着是因为换配置时它会变，而"类型不对"必须是一次失败。
bool floatingType(rknn_tensor_type type) {
    return type == RKNN_TENSOR_FLOAT16 || type == RKNN_TENSOR_FLOAT32;
}

// 布局。**NHWC 不能当成 NCHW 用**：同一个 dims 数组在两种布局下字节序完全不同，
// 而接错了只会让流场变形。所以这里只接 NCHW（图里声明的就是它）与 UNDEFINED
// （运行时对 CPU 张量不一定填），别的如实拒绝并把收到的值说出来。
bool declaredLayout(const rknn_tensor_attr& attr) {
    if (attr.fmt == RKNN_TENSOR_NCHW || attr.fmt == RKNN_TENSOR_UNDEFINED) {
        return true;
    }
    std::fprintf(stderr, "cstGridSample: 张量 %s 的布局是 %d，这一层只按 NCHW 解\n",
                 attr.name, static_cast<int>(attr.fmt));
    return false;
}

std::size_t elementCount(const rknn_tensor_attr& attr) {
    std::size_t count = 1;
    for (std::uint32_t index = 0; index < attr.n_dims; ++index) {
        count *= attr.dims[index];
    }
    return count;
}

// 把张量读成 float。fp16 用 Core 里那份精确解码，不是 `__fp16`——后者在
// -ffast-math 下的次正规处理是实现定义的。
bool readFloats(const rknn_custom_op_tensor& tensor, std::size_t expected,
                std::vector<float>& into) {
    const std::size_t count = elementCount(tensor.attr);
    if (count != expected) {
        complain("张量的元素数与它声明的维度不符");
        return false;
    }
    if (tensor.mem.virt_addr == nullptr) {
        complain("张量没有可读的虚拟地址");
        return false;
    }
    into.resize(count);
    if (tensor.attr.type == RKNN_TENSOR_FLOAT16) {
        if (tensor.mem.size < count * sizeof(std::uint16_t)) {
            complain("fp16 张量的缓冲比它的元素数小");
            return false;
        }
        const auto* source =
            static_cast<const std::uint16_t*>(tensor.mem.virt_addr);
        for (std::size_t index = 0; index < count; ++index) {
            into[index] = decodeBinary16(source[index]);
        }
        return true;
    }
    if (tensor.mem.size < count * sizeof(float)) {
        complain("fp32 张量的缓冲比它的元素数小");
        return false;
    }
    std::memcpy(into.data(), tensor.mem.virt_addr, count * sizeof(float));
    return true;
}

bool writeFloats(const rknn_custom_op_tensor& tensor,
                 const std::vector<float>& from) {
    if (tensor.mem.virt_addr == nullptr) {
        complain("输出张量没有可写的虚拟地址");
        return false;
    }
    if (tensor.attr.type == RKNN_TENSOR_FLOAT16) {
        if (tensor.mem.size < from.size() * sizeof(std::uint16_t)) {
            complain("输出的 fp16 缓冲比结果小");
            return false;
        }
        auto* destination = static_cast<std::uint16_t*>(tensor.mem.virt_addr);
        for (std::size_t index = 0; index < from.size(); ++index) {
            destination[index] = encodeBinary16(from[index]);
        }
        return true;
    }
    if (tensor.mem.size < from.size() * sizeof(float)) {
        complain("输出的 fp32 缓冲比结果小");
        return false;
    }
    std::memcpy(tensor.mem.virt_addr, from.data(), from.size() * sizeof(float));
    return true;
}

// 取一个整数算子属性。`rknn_custom_op_get_op_attr` 没有返回码，所以"取不到"
// 只能从 n_elems / data 看出来——**默认值不能悄悄用**：align_corners 取错会
// 让整张图偏半个像素，而那不会报错。
bool integerAttribute(rknn_custom_op_context* context, const char* name,
                      std::int64_t& into) {
    rknn_custom_op_attr attribute{};
    rknn_custom_op_get_op_attr(context, name, &attribute);
    if (attribute.n_elems != 1U || attribute.data == nullptr) {
        std::fprintf(stderr, "cstGridSample: 取不到整数属性 %s\n", name);
        return false;
    }
    switch (attribute.dtype) {
        case RKNN_TENSOR_INT64:
            into = *static_cast<const std::int64_t*>(attribute.data);
            return true;
        case RKNN_TENSOR_INT32:
            into = *static_cast<const std::int32_t*>(attribute.data);
            return true;
        case RKNN_TENSOR_INT16:
            into = *static_cast<const std::int16_t*>(attribute.data);
            return true;
        case RKNN_TENSOR_INT8:
            into = *static_cast<const std::int8_t*>(attribute.data);
            return true;
        case RKNN_TENSOR_UINT8:
            into = *static_cast<const std::uint8_t*>(attribute.data);
            return true;
        default:
            std::fprintf(stderr,
                         "cstGridSample: 属性 %s 的类型 %d 不是整数\n", name,
                         static_cast<int>(attribute.dtype));
            return false;
    }
}

bool readGeometry(const rknn_custom_op_tensor& source,
                  const rknn_custom_op_tensor& grid,
                  const rknn_custom_op_tensor& destination, Geometry& into) {
    if (source.attr.n_dims != 4U || grid.attr.n_dims != 4U ||
        destination.attr.n_dims != 4U) {
        complain("三个张量都必须是四维的");
        return false;
    }
    if (!declaredLayout(source.attr) || !declaredLayout(grid.attr) ||
        !declaredLayout(destination.attr)) {
        return false;
    }
    if (!floatingType(source.attr.type) || !floatingType(grid.attr.type) ||
        !floatingType(destination.attr.type)) {
        complain("三个张量都必须是 fp16 或 fp32");
        return false;
    }
    if (grid.attr.dims[3] != 2U) {
        complain("坐标张量的最后一维必须是 2（xy）");
        return false;
    }
    into.batch = source.attr.dims[0];
    into.channels = source.attr.dims[1];
    into.height = source.attr.dims[2];
    into.width = source.attr.dims[3];
    into.outHeight = grid.attr.dims[1];
    into.outWidth = grid.attr.dims[2];
    if (grid.attr.dims[0] != source.attr.dims[0]) {
        complain("源与坐标的批必须相同");
        return false;
    }
    // 输出的形状由 `shape_infer` 在编译期定；这里核对一遍，对不上说明两侧的
    // 推断不一致，而那会让后续算子读到错位的字节。
    if (destination.attr.dims[0] != source.attr.dims[0] ||
        destination.attr.dims[1] != source.attr.dims[1] ||
        destination.attr.dims[2] != into.outHeight ||
        destination.attr.dims[3] != into.outWidth) {
        complain("输出的形状与 [N,C,Hout,Wout] 不符");
        return false;
    }
    return true;
}

int computeGridSample(rknn_custom_op_context* context,
                      rknn_custom_op_tensor* inputs, std::uint32_t inputCount,
                      rknn_custom_op_tensor* outputs,
                      std::uint32_t outputCount) {
    if (context == nullptr || inputs == nullptr || outputs == nullptr ||
        inputCount != 2U || outputCount != 1U) {
        complain("必须是两进一出");
        return RKNN_ERR_PARAM_INVALID;
    }
    Geometry geometry;
    if (!readGeometry(inputs[0], inputs[1], outputs[0], geometry)) {
        return RKNN_ERR_PARAM_INVALID;
    }

    std::int64_t alignCorners = 0;
    std::int64_t padding = 0;
    if (!integerAttribute(context, "align_corners", alignCorners) ||
        !integerAttribute(context, "padding", padding)) {
        return RKNN_ERR_PARAM_INVALID;
    }
    platforms::host::GridSampleOptions options;
    options.alignCorners = alignCorners != 0;
    switch (padding) {
        case kGridSamplePaddingZeros:
            options.padding = platforms::host::GridSamplePadding::zeros;
            break;
        case kGridSamplePaddingBorder:
            options.padding = platforms::host::GridSamplePadding::border;
            break;
        case kGridSamplePaddingReflection:
            options.padding = platforms::host::GridSamplePadding::reflection;
            break;
        default:
            // 穷举，**不给默认**：导出器与这里的编码错开时，落到零填充上会让
            // warp 的边缘变黑，而那看起来像是模型的问题。
            std::fprintf(stderr,
                         "cstGridSample: padding 属性是 %lld，只认 0/1/2\n",
                         static_cast<long long>(padding));
            return RKNN_ERR_PARAM_INVALID;
    }

    // 每帧十次的路径，缓冲用 thread_local 复用：1152×1×12×96 的一批解成 float
    // 是 5 MB，每次调用新分配一遍是白搭。thread_local 而不是静态：不同 context
    // 可以在不同线程里 run。
    thread_local std::vector<float> sourceHost;
    thread_local std::vector<float> gridHost;
    thread_local std::vector<float> destinationHost;
    const std::size_t sourceCount =
        geometry.batch * geometry.channels * geometry.height * geometry.width;
    const std::size_t gridCount =
        geometry.batch * geometry.outHeight * geometry.outWidth * 2U;
    const std::size_t destinationCount = geometry.batch * geometry.channels *
        geometry.outHeight * geometry.outWidth;
    if (!readFloats(inputs[0], sourceCount, sourceHost) ||
        !readFloats(inputs[1], gridCount, gridHost)) {
        return RKNN_ERR_PARAM_INVALID;
    }
    destinationHost.assign(destinationCount, 0.0F);

    const auto status = platforms::host::gridSampleBilinearBatch(
        sourceHost, geometry.batch, geometry.channels, geometry.height,
        geometry.width, gridHost, geometry.outHeight, geometry.outWidth,
        destinationHost, options);
    if (!status) {
        std::fprintf(stderr, "cstGridSample: %s\n",
                     status.error().message().c_str());
        return RKNN_ERR_PARAM_INVALID;
    }
    if (!writeFloats(outputs[0], destinationHost)) {
        return RKNN_ERR_PARAM_INVALID;
    }
    g_invocations.fetch_add(1U, std::memory_order_relaxed);
    return RKNN_SUCC;
}

}  // namespace

Status registerGridSampleCustomOp(std::uint64_t contextHandle) {
    static_assert(sizeof(rknn_context) <= sizeof(std::uint64_t),
                  "rknn_context 放不进 uint64_t");
    if (contextHandle == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "注册自定义算子需要一个已经 init 过的 context");
    }
    rknn_custom_op op{};
    op.version = 1;
    op.target = RKNN_TARGET_TYPE_CPU;
    std::snprintf(op.op_type, sizeof(op.op_type), "%s",
                  kGridSampleCustomOpType);
    // OpenCL 的那三个字段留空：target 是 CPU，没有 kernel 源码。
    op.compute = &computeGridSample;
    // `compute_native` 厂商标注"not supported now, set it to nullptr"。
    op.compute_native = nullptr;
    const auto context = static_cast<rknn_context>(contextHandle);
    if (const int code = rknn_register_custom_ops(context, &op, 1U);
        code != RKNN_SUCC) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         std::string{"注册自定义算子 "} +
                             kGridSampleCustomOpType +
                             " 失败：" + std::to_string(code));
    }
    return {};
}

std::size_t gridSampleCustomOpInvocations() noexcept {
    return g_invocations.load(std::memory_order_relaxed);
}

}  // namespace pano::platforms::rockchip
