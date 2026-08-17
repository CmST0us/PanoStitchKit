#include <cuda.h>
#include <dlfcn.h>
#include <nvrtc.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu_compute_backend.hpp"
#include "gpu_compute_cuda_kernels.hpp"
#include "panostitchkit/eis_mesh.hpp"

namespace panostitchkit {
namespace internal {
namespace {

// 与 Metal/EGL 后端相同的做法：驱动符号全部 dlopen 解析，libpanostitchkit
// 因此不会对 libcuda / libnvrtc 产生链接期依赖，没有 NVIDIA 栈的机器上只是
// 该后端返回 unsupported。
#define PANOSTITCHKIT_CUDA_FUNCTIONS(X)                                      \
    X(cuInit)                                                                \
    X(cuDriverGetVersion)                                                    \
    X(cuDeviceGetCount)                                                      \
    X(cuDeviceGet)                                                           \
    X(cuDeviceGetName)                                                       \
    X(cuDeviceGetAttribute)                                                  \
    X(cuDevicePrimaryCtxRetain)                                              \
    X(cuDevicePrimaryCtxRelease)                                             \
    X(cuCtxSetCurrent)                                                       \
    X(cuCtxSynchronize)                                                      \
    X(cuModuleLoadData)                                                      \
    X(cuModuleGetFunction)                                                   \
    X(cuModuleUnload)                                                        \
    X(cuMemAlloc)                                                            \
    X(cuMemFree)                                                             \
    X(cuMemcpyHtoD)                                                          \
    X(cuMemcpyDtoH)                                                          \
    X(cuLaunchKernel)                                                        \
    X(cuGetErrorString)

#define PANOSTITCHKIT_NVRTC_FUNCTIONS(X)                                     \
    X(nvrtcCreateProgram)                                                    \
    X(nvrtcCompileProgram)                                                   \
    X(nvrtcDestroyProgram)                                                   \
    X(nvrtcGetPTX)                                                           \
    X(nvrtcGetPTXSize)                                                       \
    X(nvrtcGetProgramLog)                                                    \
    X(nvrtcGetProgramLogSize)                                                \
    X(nvrtcGetErrorString)

// 驱动 ABI 对若干入口使用 _v2 后缀，dlsym 必须按实际导出名解析。
const char* driverSymbolName(const char* name) {
    const std::string text(name);
    if (text == "cuMemAlloc" || text == "cuMemFree" ||
        text == "cuMemcpyHtoD" || text == "cuMemcpyDtoH" ||
        text == "cuDevicePrimaryCtxRelease") {
        static thread_local std::string versioned;
        versioned = text + "_v2";
        return versioned.c_str();
    }
    return name;
}

struct CudaApi {
#define PANOSTITCHKIT_DECLARE(name) decltype(&::name) name = nullptr;
    PANOSTITCHKIT_CUDA_FUNCTIONS(PANOSTITCHKIT_DECLARE)
    PANOSTITCHKIT_NVRTC_FUNCTIONS(PANOSTITCHKIT_DECLARE)
#undef PANOSTITCHKIT_DECLARE

    void* cuda_handle = nullptr;
    void* nvrtc_handle = nullptr;

    ~CudaApi() {
        if (nvrtc_handle != nullptr) dlclose(nvrtc_handle);
        if (cuda_handle != nullptr) dlclose(cuda_handle);
    }

    Status load() {
        cuda_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (cuda_handle == nullptr) {
            cuda_handle = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (cuda_handle == nullptr) {
            return Status::error(ErrorCode::unsupported,
                                 "无法加载 libcuda，CUDA 后端不可用");
        }
        for (const char* candidate :
             {"libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"}) {
            nvrtc_handle = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
            if (nvrtc_handle != nullptr) break;
        }
        if (nvrtc_handle == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "无法加载 libnvrtc，CUDA 后端需要运行期编译 kernel");
        }
#define PANOSTITCHKIT_RESOLVE_CUDA(name)                                     \
    name = reinterpret_cast<decltype(&::name)>(                              \
        dlsym(cuda_handle, driverSymbolName(#name)));                        \
    if (name == nullptr) {                                                   \
        return Status::error(ErrorCode::unsupported,                         \
                             "CUDA 驱动缺少符号 " #name);                    \
    }
#define PANOSTITCHKIT_RESOLVE_NVRTC(name)                                    \
    name = reinterpret_cast<decltype(&::name)>(dlsym(nvrtc_handle, #name));  \
    if (name == nullptr) {                                                   \
        return Status::error(ErrorCode::unsupported,                         \
                             "NVRTC 缺少符号 " #name);                       \
    }
        PANOSTITCHKIT_CUDA_FUNCTIONS(PANOSTITCHKIT_RESOLVE_CUDA)
        PANOSTITCHKIT_NVRTC_FUNCTIONS(PANOSTITCHKIT_RESOLVE_NVRTC)
#undef PANOSTITCHKIT_RESOLVE_NVRTC
#undef PANOSTITCHKIT_RESOLVE_CUDA
        return Status::success();
    }

    Status check(CUresult result, const char* stage) const {
        if (result == CUDA_SUCCESS) return Status::success();
        const char* detail = nullptr;
        if (cuGetErrorString != nullptr) {
            cuGetErrorString(result, &detail);
        }
        return Status::error(
            ErrorCode::io_error,
            std::string("CUDA ") + stage + " 失败: " +
                (detail != nullptr ? detail : "未知错误"));
    }
};

// 按命名槽位跨帧缓存的设备内存。cuMemAlloc/cuMemFree 是驱动里的同步慢
// 路径，逐帧 8K 输入下的分配 churn 会盖过 kernel 本身；槽位容量只增不减，
// 在 backend destroy 时统一释放。本后端实例只被 GpuComputeSession 串行
// 使用，不需要租约模型。
class DeviceBufferCache {
public:
    explicit DeviceBufferCache(const CudaApi& api) : api_(api) {}

    ~DeviceBufferCache() { release(); }

    DeviceBufferCache(const DeviceBufferCache&) = delete;
    DeviceBufferCache& operator=(const DeviceBufferCache&) = delete;

    // 调用方必须已把正确的 CUcontext 设为当前。
    Result<CUdeviceptr> upload(const char* slot, const void* host,
                               std::size_t bytes) {
        Slot& cached = slots_[slot];
        if (cached.capacity < bytes) {
            if (cached.pointer != 0) {
                api_.cuMemFree(cached.pointer);
                cached = Slot{};
            }
            CUdeviceptr device = 0;
            Status allocated = api_.check(api_.cuMemAlloc(&device, bytes),
                                          "分配设备内存");
            if (!allocated) return allocated;
            cached = {device, bytes};
        }
        if (host != nullptr) {
            Status copied = api_.check(
                api_.cuMemcpyHtoD(cached.pointer, host, bytes),
                "上传设备内存");
            if (!copied) return copied;
        }
        return cached.pointer;
    }

    void release() {
        for (auto& entry : slots_) {
            if (entry.second.pointer != 0) {
                api_.cuMemFree(entry.second.pointer);
            }
        }
        slots_.clear();
    }

private:
    struct Slot {
        CUdeviceptr pointer = 0;
        std::size_t capacity = 0U;
    };

    const CudaApi& api_;
    std::unordered_map<std::string, Slot> slots_;
};

std::vector<float> packMeshUv(
    const std::vector<DjiPanoMeshTexCoord>& source) {
    std::vector<float> packed(source.size() * 2U);
    for (std::size_t index = 0; index < source.size(); ++index) {
        packed[index * 2U] = source[index].u;
        packed[index * 2U + 1U] = source[index].v;
    }
    return packed;
}

// RGBA16Float 视图的紧密 half 位型。行跨度已经紧密时直接引用调用方内存，
// 免去一次全幅 CPU 拷贝；否则展平到 storage。
const std::uint16_t* tightHalfImage(ConstRgba16FloatImageView view,
                                    std::vector<std::uint16_t>& storage) {
    const std::size_t tight_row = view.width * 4U * sizeof(std::uint16_t);
    if (view.row_stride == tight_row) {
        return view.data;
    }
    storage.resize(view.width * view.height * 4U);
    for (std::size_t row = 0; row < view.height; ++row) {
        const auto* source = reinterpret_cast<const std::uint8_t*>(view.data) +
                             row * view.row_stride;
        std::memcpy(storage.data() + row * view.width * 4U, source,
                    tight_row);
    }
    return storage.data();
}

// BGRA8 在 host 侧换成 RGBA，与 OpenGL ES 后端保持同一约定。
std::vector<std::uint8_t> packBgraAsRgba(ConstImageView view) {
    std::vector<std::uint8_t> packed(view.width * view.height * 4U);
    for (std::size_t row = 0; row < view.height; ++row) {
        const std::uint8_t* source = view.data + row * view.row_stride;
        std::uint8_t* target = packed.data() + row * view.width * 4U;
        for (std::size_t column = 0; column < view.width; ++column) {
            target[column * 4U + 0U] = source[column * 4U + 2U];
            target[column * 4U + 1U] = source[column * 4U + 1U];
            target[column * 4U + 2U] = source[column * 4U + 0U];
            target[column * 4U + 3U] = source[column * 4U + 3U];
        }
    }
    return packed;
}

std::vector<float> packCpstRow(
    std::size_t width,
    const std::vector<const std::vector<float>*>& sources) {
    std::vector<float> packed(width * 4U, 0.0F);
    for (std::size_t channel = 0; channel < sources.size() && channel < 4U;
         ++channel) {
        const std::vector<float>* source = sources[channel];
        if (source == nullptr) continue;
        const std::size_t count = std::min(width, source->size());
        for (std::size_t index = 0; index < count; ++index) {
            packed[index * 4U + channel] = (*source)[index];
        }
    }
    return packed;
}

}  // namespace

class CudaComputeBackend final : public GpuComputeBackendImpl {
public:
    ~CudaComputeBackend() override { destroy(); }

    Status create() {
        Status loaded = api_.load();
        if (!loaded) return loaded;
        Status device = selectDevice();
        if (!device) return device;
        Status compiled = compileModule();
        if (!compiled) {
            destroy();
            return compiled;
        }
        return Status::success();
    }

    Status createForProbe() {
        Status loaded = api_.load();
        if (!loaded) return loaded;
        return selectDevice();
    }

    GpuComputeDeviceInfo deviceInfo() const override { return info_; }

    Result<Rgba16FloatImage> globalRotation(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& rotation,
        std::size_t output_width,
        std::size_t output_height) override;

    Result<Rgba16FloatImage> cpstCylinder(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options,
        float texture_scale) override;

    Result<DjiPanoRectBgra8Pair> panoRectRows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave) override;

private:
    CudaApi api_;
    DeviceBufferCache buffers_{api_};
    CUdevice device_ = 0;
    CUcontext context_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction global_rotation_ = nullptr;
    CUfunction pano_rect_ = nullptr;
    CUfunction cpst_cylinder_ = nullptr;
    GpuComputeDeviceInfo info_;
    int compute_major_ = 0;
    int compute_minor_ = 0;

    Status selectDevice();
    Status compileModule();
    void destroy();

    Status makeCurrent() {
        return api_.check(api_.cuCtxSetCurrent(context_), "切换上下文");
    }

    Status launch(CUfunction function, std::size_t width, std::size_t height,
                  void** arguments, const char* stage) {
        constexpr unsigned int kBlock = 16U;
        const unsigned int grid_x =
            static_cast<unsigned int>((width + kBlock - 1U) / kBlock);
        const unsigned int grid_y =
            static_cast<unsigned int>((height + kBlock - 1U) / kBlock);
        Status launched = api_.check(
            api_.cuLaunchKernel(function, grid_x, grid_y, 1U, kBlock, kBlock,
                                1U, 0U, nullptr, arguments, nullptr),
            stage);
        if (!launched) return launched;
        return api_.check(api_.cuCtxSynchronize(), stage);
    }
};

Status CudaComputeBackend::selectDevice() {
    Status initialized = api_.check(api_.cuInit(0), "cuInit");
    if (!initialized) {
        // 没有驱动或没有设备时是预期情况，用 unsupported 表达而不是 io_error。
        return Status::error(
            ErrorCode::unsupported,
            "CUDA 驱动不可用或没有可见设备: " + initialized.message);
    }
    int count = 0;
    Status counted =
        api_.check(api_.cuDeviceGetCount(&count), "枚举 CUDA 设备");
    if (!counted) return counted;
    if (count <= 0) {
        return Status::error(ErrorCode::unsupported,
                             "当前进程看不到任何 CUDA 设备");
    }
    Status got = api_.check(api_.cuDeviceGet(&device_, 0), "获取 CUDA 设备");
    if (!got) return got;

    char name[256] = {};
    api_.cuDeviceGetName(name, static_cast<int>(sizeof(name) - 1U), device_);
    api_.cuDeviceGetAttribute(
        &compute_major_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        device_);
    api_.cuDeviceGetAttribute(
        &compute_minor_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        device_);
    int max_texture = 0;
    api_.cuDeviceGetAttribute(
        &max_texture, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH, device_);
    int driver_version = 0;
    api_.cuDriverGetVersion(&driver_version);

    Status retained = api_.check(
        api_.cuDevicePrimaryCtxRetain(&context_, device_), "获取主上下文");
    if (!retained) return retained;
    Status current = makeCurrent();
    if (!current) return current;

    info_.backend = GpuComputeBackend::cuda;
    info_.device_name = name;
    info_.api_version =
        "CUDA " + std::to_string(driver_version / 1000) + "." +
        std::to_string((driver_version % 1000) / 10) + " sm_" +
        std::to_string(compute_major_) + std::to_string(compute_minor_);
    info_.max_texture_size =
        max_texture > 0 ? static_cast<std::size_t>(max_texture) : 0U;
    // CUDA 后端只在真实 NVIDIA 设备上建立，不存在软件光栅化路径。
    info_.software_rasterizer = false;
    return Status::success();
}

Status CudaComputeBackend::compileModule() {
    nvrtcProgram program = nullptr;
    nvrtcResult created = api_.nvrtcCreateProgram(
        &program, kPanoStitchKitCudaSource, "panostitchkit.cu", 0, nullptr,
        nullptr);
    if (created != NVRTC_SUCCESS) {
        return Status::error(
            ErrorCode::io_error,
            std::string("NVRTC 无法创建 program: ") +
                api_.nvrtcGetErrorString(created));
    }
    const std::string architecture =
        "--gpu-architecture=compute_" + std::to_string(compute_major_) +
        std::to_string(compute_minor_);
    const char* options[] = {architecture.c_str(), "-default-device"};
    const nvrtcResult compiled =
        api_.nvrtcCompileProgram(program, 2, options);
    std::string log;
    std::size_t log_size = 0U;
    api_.nvrtcGetProgramLogSize(program, &log_size);
    if (log_size > 1U) {
        log.resize(log_size);
        api_.nvrtcGetProgramLog(program, log.data());
    }
    if (compiled != NVRTC_SUCCESS) {
        api_.nvrtcDestroyProgram(&program);
        return Status::error(
            ErrorCode::io_error,
            std::string("NVRTC 编译 kernel 失败: ") +
                api_.nvrtcGetErrorString(compiled) + "\n" + log);
    }
    std::size_t ptx_size = 0U;
    api_.nvrtcGetPTXSize(program, &ptx_size);
    std::string ptx(ptx_size, '\0');
    api_.nvrtcGetPTX(program, ptx.data());
    api_.nvrtcDestroyProgram(&program);

    Status loaded = api_.check(api_.cuModuleLoadData(&module_, ptx.c_str()),
                               "加载 PTX 模块");
    if (!loaded) return loaded;
    const struct {
        CUfunction* target;
        const char* name;
    } entries[] = {
        {&global_rotation_, "panostitchkit_global_rotation"},
        {&pano_rect_, "panostitchkit_pano_rect"},
        {&cpst_cylinder_, "panostitchkit_cpst_cylinder"},
    };
    for (const auto& entry : entries) {
        Status found = api_.check(
            api_.cuModuleGetFunction(entry.target, module_, entry.name),
            "查找 kernel 入口");
        if (!found) return found;
    }
    return Status::success();
}

void CudaComputeBackend::destroy() {
    if (context_ != nullptr) {
        // 槽位释放需要正确的上下文为当前。
        api_.cuCtxSetCurrent(context_);
        buffers_.release();
    }
    if (module_ != nullptr) {
        api_.cuModuleUnload(module_);
        module_ = nullptr;
    }
    if (context_ != nullptr) {
        api_.cuDevicePrimaryCtxRelease(device_);
        context_ = nullptr;
    }
}

Result<Rgba16FloatImage> CudaComputeBackend::globalRotation(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& rotation,
    std::size_t output_width,
    std::size_t output_height) {
    Status current = makeCurrent();
    if (!current) return current;

    std::vector<std::uint16_t> staging;
    const std::uint16_t* source = tightHalfImage(input, staging);
    const std::size_t source_bytes =
        input.width * input.height * 4U * sizeof(std::uint16_t);
    auto device_source =
        buffers_.upload("global_rotation.input", source, source_bytes);
    if (!device_source) return device_source.status();
    const std::size_t output_elements = output_width * output_height * 4U;
    auto device_target = buffers_.upload(
        "global_rotation.output", nullptr,
        output_elements * sizeof(std::uint16_t));
    if (!device_target) return device_target.status();

    int src_width = static_cast<int>(input.width);
    int src_height = static_cast<int>(input.height);
    int dst_width = static_cast<int>(output_width);
    int dst_height = static_cast<int>(output_height);
    CUdeviceptr src_pointer = device_source.value();
    CUdeviceptr dst_pointer = device_target.value();
    float m[9];
    for (int index = 0; index < 9; ++index) m[index] = rotation.values[index];
    void* arguments[] = {
        &src_pointer, &src_width, &src_height,
        &dst_pointer, &dst_width, &dst_height,
        &m[0], &m[1], &m[2], &m[3], &m[4], &m[5], &m[6], &m[7], &m[8],
    };
    Status launched = launch(global_rotation_, output_width, output_height,
                             arguments, "全局旋转 kernel");
    if (!launched) return launched;

    auto allocated = Rgba16FloatImage::allocate(output_width, output_height);
    if (!allocated) return allocated.status();
    Rgba16FloatImage image = std::move(allocated).value();
    Status copied = api_.check(
        api_.cuMemcpyDtoH(image.half_bits.data(), dst_pointer,
                          output_elements * sizeof(std::uint16_t)),
        "读回全局旋转结果");
    if (!copied) return copied;
    return image;
}

Result<Rgba16FloatImage> CudaComputeBackend::cpstCylinder(
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView slave,
    ConstRgba16FloatImageView master,
    ConstImageView seam,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,
    float texture_scale) {
    Status current = makeCurrent();
    if (!current) return current;

    std::vector<std::uint16_t> slave_staging;
    std::vector<std::uint16_t> master_staging;
    const std::uint16_t* slave_host = tightHalfImage(slave, slave_staging);
    const std::uint16_t* master_host = tightHalfImage(master, master_staging);
    const std::size_t slave_bytes =
        slave.width * slave.height * 4U * sizeof(std::uint16_t);
    const std::size_t master_bytes =
        master.width * master.height * 4U * sizeof(std::uint16_t);
    const auto seam_host = packBgraAsRgba(seam);
    const auto master_uv_host = packMeshUv(mesh.master);
    const auto slave_uv_host = packMeshUv(mesh.slave);

    const std::size_t alpha_width =
        std::max<std::size_t>(1U, static_cast<std::size_t>(cpst.ext_alpha_h));
    const std::size_t edge_alpha_width = std::max<std::size_t>(
        1U, static_cast<std::size_t>(cpst.edge_ext_alpha_h));
    const std::size_t edge_factor_width =
        cpst.edge_ext_alpha_h == 0 ? 1U : cpst.factor_width;
    const bool has_alpha = cpst.ext_alpha_h != 0;
    const bool has_edge = cpst.edge_ext_alpha_h != 0;

    const auto factor00_host = packCpstRow(
        cpst.factor_width, {&cpst.y00, &cpst.cr00, &cpst.cb00});
    const auto factor01_host = packCpstRow(
        cpst.factor_width, {&cpst.y01, &cpst.cr01, &cpst.cb01});
    const auto alpha_host = packCpstRow(
        alpha_width,
        has_alpha ? std::vector<const std::vector<float>*>{&cpst.alpha00,
                                                           &cpst.alpha01}
                  : std::vector<const std::vector<float>*>{});
    const auto edge_factor00_host = packCpstRow(
        edge_factor_width,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_y_00, &cpst.edge_cr_00, &cpst.edge_cb_00}
                 : std::vector<const std::vector<float>*>{});
    const auto edge_factor01_host = packCpstRow(
        edge_factor_width,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_y_01, &cpst.edge_cr_01, &cpst.edge_cb_01}
                 : std::vector<const std::vector<float>*>{});
    const auto edge_alpha_host = packCpstRow(
        edge_alpha_width,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_alpha_00, &cpst.edge_alpha_01}
                 : std::vector<const std::vector<float>*>{});

    const auto bytes_of = [](const auto& container) {
        return container.size() * sizeof(container[0]);
    };
    auto device_slave =
        buffers_.upload("cylinder.slave", slave_host, slave_bytes);
    if (!device_slave) return device_slave.status();
    auto device_master =
        buffers_.upload("cylinder.master", master_host, master_bytes);
    if (!device_master) return device_master.status();
    auto device_seam = buffers_.upload("cylinder.seam", seam_host.data(),
                                       bytes_of(seam_host));
    if (!device_seam) return device_seam.status();
    auto device_factor00 = buffers_.upload(
        "cylinder.factor00", factor00_host.data(), bytes_of(factor00_host));
    if (!device_factor00) return device_factor00.status();
    auto device_factor01 = buffers_.upload(
        "cylinder.factor01", factor01_host.data(), bytes_of(factor01_host));
    if (!device_factor01) return device_factor01.status();
    auto device_alpha = buffers_.upload(
        "cylinder.alpha", alpha_host.data(), bytes_of(alpha_host));
    if (!device_alpha) return device_alpha.status();
    auto device_edge_factor00 = buffers_.upload(
        "cylinder.edge_factor00", edge_factor00_host.data(),
        bytes_of(edge_factor00_host));
    if (!device_edge_factor00) return device_edge_factor00.status();
    auto device_edge_factor01 = buffers_.upload(
        "cylinder.edge_factor01", edge_factor01_host.data(),
        bytes_of(edge_factor01_host));
    if (!device_edge_factor01) return device_edge_factor01.status();
    auto device_edge_alpha = buffers_.upload(
        "cylinder.edge_alpha", edge_alpha_host.data(),
        bytes_of(edge_alpha_host));
    if (!device_edge_alpha) return device_edge_alpha.status();
    auto device_master_uv = buffers_.upload(
        "cylinder.master_uv", master_uv_host.data(),
        bytes_of(master_uv_host));
    if (!device_master_uv) return device_master_uv.status();
    auto device_slave_uv = buffers_.upload(
        "cylinder.slave_uv", slave_uv_host.data(), bytes_of(slave_uv_host));
    if (!device_slave_uv) return device_slave_uv.status();

    const std::size_t output_elements = output_width * output_height * 4U;
    auto device_target = buffers_.upload(
        "cylinder.output", nullptr, output_elements * sizeof(std::uint16_t));
    if (!device_target) return device_target.status();

    CUdeviceptr slave_pointer = device_slave.value();
    CUdeviceptr master_pointer = device_master.value();
    CUdeviceptr seam_pointer = device_seam.value();
    CUdeviceptr factor00_pointer = device_factor00.value();
    CUdeviceptr factor01_pointer = device_factor01.value();
    CUdeviceptr alpha_pointer = device_alpha.value();
    CUdeviceptr edge_factor00_pointer = device_edge_factor00.value();
    CUdeviceptr edge_factor01_pointer = device_edge_factor01.value();
    CUdeviceptr edge_alpha_pointer = device_edge_alpha.value();
    CUdeviceptr master_uv_pointer = device_master_uv.value();
    CUdeviceptr slave_uv_pointer = device_slave_uv.value();
    CUdeviceptr dst_pointer = device_target.value();

    int slave_width = static_cast<int>(slave.width);
    int slave_height = static_cast<int>(slave.height);
    int master_width = static_cast<int>(master.width);
    int master_height = static_cast<int>(master.height);
    int seam_width = static_cast<int>(seam.width);
    int seam_height = static_cast<int>(seam.height);
    int factor_width = static_cast<int>(cpst.factor_width);
    int alpha_width_i = static_cast<int>(alpha_width);
    int edge_factor_width_i = static_cast<int>(edge_factor_width);
    int edge_alpha_width_i = static_cast<int>(edge_alpha_width);
    int mesh_width = static_cast<int>(mesh.width);
    int mesh_height = static_cast<int>(mesh.height);
    int dst_width = static_cast<int>(output_width);
    int dst_height = static_cast<int>(output_height);
    float stitch_width = options.stitch_width;
    const float source_height = static_cast<float>(slave.height);
    float ext_alpha_ratio =
        static_cast<float>(cpst.ext_alpha_h) / source_height;
    float edge_ext_alpha_ratio =
        static_cast<float>(cpst.edge_ext_alpha_h) / source_height;

    void* arguments[] = {
        &slave_pointer, &slave_width, &slave_height,
        &master_pointer, &master_width, &master_height,
        &seam_pointer, &seam_width, &seam_height,
        &factor00_pointer, &factor01_pointer, &alpha_pointer,
        &edge_factor00_pointer, &edge_factor01_pointer, &edge_alpha_pointer,
        &factor_width, &alpha_width_i, &edge_factor_width_i,
        &edge_alpha_width_i,
        &master_uv_pointer, &slave_uv_pointer, &mesh_width, &mesh_height,
        &dst_pointer, &dst_width, &dst_height,
        &stitch_width, &texture_scale, &ext_alpha_ratio,
        &edge_ext_alpha_ratio,
    };
    Status launched = launch(cpst_cylinder_, output_width, output_height,
                             arguments, "CPST Cylinder kernel");
    if (!launched) return launched;

    auto allocated = Rgba16FloatImage::allocate(output_width, output_height);
    if (!allocated) return allocated.status();
    Rgba16FloatImage image = std::move(allocated).value();
    Status copied = api_.check(
        api_.cuMemcpyDtoH(image.half_bits.data(), dst_pointer,
                          output_elements * sizeof(std::uint16_t)),
        "读回 Cylinder 结果");
    if (!copied) return copied;
    return image;
}

Result<DjiPanoRectBgra8Pair> CudaComputeBackend::panoRectRows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    ConstRgba16FloatImageView master,
    ConstRgba16FloatImageView slave) {
    Status current = makeCurrent();
    if (!current) return current;

    std::vector<std::uint16_t> master_staging;
    std::vector<std::uint16_t> slave_staging;
    const std::uint16_t* master_host = tightHalfImage(master, master_staging);
    const std::uint16_t* slave_host = tightHalfImage(slave, slave_staging);
    const std::size_t master_bytes =
        master.width * master.height * 4U * sizeof(std::uint16_t);
    const std::size_t slave_bytes =
        slave.width * slave.height * 4U * sizeof(std::uint16_t);
    const auto master_uv_host = packMeshUv(mesh.master);
    const auto slave_uv_host = packMeshUv(mesh.slave);
    const auto bytes_of = [](const auto& container) {
        return container.size() * sizeof(container[0]);
    };

    auto device_master =
        buffers_.upload("pano_rect.master", master_host, master_bytes);
    if (!device_master) return device_master.status();
    auto device_slave =
        buffers_.upload("pano_rect.slave", slave_host, slave_bytes);
    if (!device_slave) return device_slave.status();
    auto device_master_mask = buffers_.upload(
        "pano_rect.master_mask", masks.camera_0_master.encoded_red.data(),
        masks.camera_0_master.encoded_red.size());
    if (!device_master_mask) return device_master_mask.status();
    auto device_slave_mask = buffers_.upload(
        "pano_rect.slave_mask", masks.camera_1_slave.encoded_red.data(),
        masks.camera_1_slave.encoded_red.size());
    if (!device_slave_mask) return device_slave_mask.status();
    auto device_master_uv = buffers_.upload(
        "pano_rect.master_uv", master_uv_host.data(),
        bytes_of(master_uv_host));
    if (!device_master_uv) return device_master_uv.status();
    auto device_slave_uv = buffers_.upload(
        "pano_rect.slave_uv", slave_uv_host.data(), bytes_of(slave_uv_host));
    if (!device_slave_uv) return device_slave_uv.status();

    const std::size_t output_bytes = output_width * row_count * 4U;
    auto device_upper =
        buffers_.upload("pano_rect.upper", nullptr, output_bytes);
    if (!device_upper) return device_upper.status();
    auto device_lower =
        buffers_.upload("pano_rect.lower", nullptr, output_bytes);
    if (!device_lower) return device_lower.status();

    CUdeviceptr master_pointer = device_master.value();
    CUdeviceptr slave_pointer = device_slave.value();
    CUdeviceptr master_mask_pointer = device_master_mask.value();
    CUdeviceptr slave_mask_pointer = device_slave_mask.value();
    CUdeviceptr master_uv_pointer = device_master_uv.value();
    CUdeviceptr slave_uv_pointer = device_slave_uv.value();
    CUdeviceptr upper_pointer = device_upper.value();
    CUdeviceptr lower_pointer = device_lower.value();

    int master_width = static_cast<int>(master.width);
    int master_height = static_cast<int>(master.height);
    int slave_width = static_cast<int>(slave.width);
    int slave_height = static_cast<int>(slave.height);
    int master_mask_width = static_cast<int>(masks.camera_0_master.width);
    int master_mask_height = static_cast<int>(masks.camera_0_master.height);
    int slave_mask_width = static_cast<int>(masks.camera_1_slave.width);
    int slave_mask_height = static_cast<int>(masks.camera_1_slave.height);
    int mesh_width = static_cast<int>(mesh.width);
    int mesh_height = static_cast<int>(mesh.height);
    int output_width_i = static_cast<int>(output_width);
    int output_height_i = static_cast<int>(output_height);
    int first_row_i = static_cast<int>(first_row);
    int row_count_i = static_cast<int>(row_count);

    void* arguments[] = {
        &master_pointer, &master_width, &master_height,
        &slave_pointer, &slave_width, &slave_height,
        &master_mask_pointer, &master_mask_width, &master_mask_height,
        &slave_mask_pointer, &slave_mask_width, &slave_mask_height,
        &master_uv_pointer, &slave_uv_pointer, &mesh_width, &mesh_height,
        &upper_pointer, &lower_pointer,
        &output_width_i, &output_height_i, &first_row_i, &row_count_i,
    };
    Status launched = launch(pano_rect_, output_width, row_count, arguments,
                             "PanoRect kernel");
    if (!launched) return launched;

    const auto read_back = [&](CUdeviceptr pointer) -> Result<Image> {
        auto allocated =
            Image::allocate(output_width, row_count, PixelFormat::bgra8);
        if (!allocated) return allocated.status();
        Image image = std::move(allocated).value();
        std::vector<std::uint8_t> host(output_bytes);
        Status copied = api_.check(
            api_.cuMemcpyDtoH(host.data(), pointer, output_bytes),
            "读回 PanoRect MRT");
        if (!copied) return copied;
        for (std::size_t row = 0; row < row_count; ++row) {
            std::memcpy(image.pixels.data() + row * image.row_stride,
                        host.data() + row * output_width * 4U,
                        output_width * 4U);
        }
        return image;
    };
    auto upper = read_back(upper_pointer);
    if (!upper) return upper.status();
    auto lower = read_back(lower_pointer);
    if (!lower) return lower.status();
    return DjiPanoRectBgra8Pair{std::move(upper).value(),
                                std::move(lower).value()};
}

Result<std::unique_ptr<GpuComputeBackendImpl>> createCudaComputeBackend() {
    auto backend = std::make_unique<CudaComputeBackend>();
    Status created = backend->create();
    if (!created) return created;
    return std::unique_ptr<GpuComputeBackendImpl>(std::move(backend));
}

Result<GpuComputeDeviceInfo> probeCudaComputeDevice() {
    CudaComputeBackend backend;
    Status created = backend.createForProbe();
    if (!created) return created;
    return backend.deviceInfo();
}

}  // namespace internal
}  // namespace panostitchkit
