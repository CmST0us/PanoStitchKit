// DJI Studio 1.1.45 的 OQ101 EIS + 普通并行 PISFlowAi_Sep +
// ordinary Main10 RGBA16Float 基础链。
//
// 标准输入是 camera 0、camera 1 横向拼接的 rgba64le；标准输出仍为
// rgba64le。默认输出保持 Osmo 360 原生 2:1 尺寸：输入 3840×3840 时输出
// 7680×3840。基础链顺序为：rgba64le 输入适配为 half → 2400-slice rolling
// CPU mesh → ordinary PanoRect half→BGRA8Unorm MRT → 普通 MNN AI seam →
// ordinary cylinder half/BGRA8 + CPST colorAdjust=1 → ordinary 全局 half
// D/E 增稳 → rgba64le 输出适配。
//
// rgba64le↔half 是本工具为 ffmpeg 管道提供的边界适配器，不是 DJI Studio
// 的视频解码/编码实现。全局旋转也是 CPU 重放，其浮点运算与 Metal
// fast-math 不保证逐位相同；因此即使本工具严格消费同帧 7 组 CPST 数据，
// 仍不能标记为 Studio 端到端逐像素 1:1。模型、资源、CPST 与已知分发
// ABI 均继续失败闭合，禁止静默退回非 AI 或 colorAdjust=0 路径。

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <unistd.h>

#include "panostitchkit/dji_eis_runtime.hpp"
#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/panostitchkit.hpp"

namespace {

constexpr std::size_t kChannels = 4U;
constexpr std::size_t kAiFlowHeight = 48U;

bool parseSize(const char* text, std::size_t& value) {
    try {
        std::size_t consumed = 0U;
        const unsigned long long parsed = std::stoull(text, &consumed, 10);
        if (consumed == 0U || text[consumed] != '\0' || parsed == 0U ||
            parsed > std::numeric_limits<std::size_t>::max()) {
            return false;
        }
        value = static_cast<std::size_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool checkedMultiply(std::size_t first,
                     std::size_t second,
                     std::size_t& result) noexcept {
    if (first != 0U &&
        second > std::numeric_limits<std::size_t>::max() / first) {
        return false;
    }
    result = first * second;
    return true;
}

bool nativeLittleEndian() noexcept {
    const std::uint16_t one = 1U;
    return *reinterpret_cast<const std::uint8_t*>(&one) == 1U;
}

bool readFrame(std::istream& stream,
               std::uint8_t* data,
               std::size_t size,
               bool& clean_eof) {
    clean_eof = false;
    std::size_t offset = 0U;
    while (offset < size) {
        const std::size_t request = std::min<std::size_t>(
            size - offset,
            static_cast<std::size_t>(
                std::numeric_limits<std::streamsize>::max()));
        stream.read(reinterpret_cast<char*>(data + offset),
                    static_cast<std::streamsize>(request));
        const std::streamsize received = stream.gcount();
        if (received <= 0) {
            clean_eof = offset == 0U && stream.eof();
            return false;
        }
        offset += static_cast<std::size_t>(received);
    }
    return true;
}

bool writeFrame(int descriptor, const std::uint8_t* data, std::size_t size) {
    std::size_t offset = 0U;
    while (offset < size) {
        const std::size_t request = std::min<std::size_t>(
            size - offset,
            static_cast<std::size_t>(
                std::numeric_limits<ssize_t>::max()));
        const ssize_t written = ::write(descriptor, data + offset, request);
        if (written <= 0) {
            return false;
        }
        offset += static_cast<std::size_t>(written);
    }
    return true;
}

class RawOutputDescriptor {
public:
    RawOutputDescriptor() = default;
    ~RawOutputDescriptor() {
        if (descriptor_ >= 0) {
            ::close(descriptor_);
        }
    }

    bool redirectProductStdout() {
        descriptor_ = ::dup(STDOUT_FILENO);
        return descriptor_ >= 0 &&
               ::dup2(STDERR_FILENO, STDOUT_FILENO) >= 0;
    }

    int get() const noexcept { return descriptor_; }

private:
    int descriptor_ = -1;
};

panostitchkit::DjiPisFlowAiSepOptions makeAiOptions(
    const std::filesystem::path& application,
    const panostitchkit::DjiStudio1145ResourcePaths& resources,
    std::size_t seam_width,
    std::size_t seam_height,
    bool use_dinfer) {
    const std::filesystem::path frameworks =
        application / "Contents/Frameworks";
    const std::filesystem::path dual =
        frameworks / "DualStitcher.framework";
    panostitchkit::DjiPisFlowAiSepOptions options;
    options.product_version = "10.1.0";
    options.seam_width = seam_width;
    options.seam_height_wide = seam_height;
    options.pixel_format = panostitchkit::PixelFormat::bgra8;
    options.crop_ratio_top = 1.0F;
    options.crop_ratio_bottom = 1.0F;
    options.use_dinfer = use_dinfer;
    options.low_level_color_adjust = true;
    options.paths.dual_stitcher_library =
        (dual / "Versions/A/DualStitcher").string();
    options.paths.openmcv_library =
        (frameworks / "openmcv2.framework/openmcv2").string();
    options.paths.ml_fis_library =
        (frameworks / "ml_fis.framework/ml_fis").string();
    options.paths.mnn_library =
        (frameworks / "libMNN.3.1.2.dylib").string();
    options.paths.dinfer_library =
        (frameworks / "libdInfer.dylib").string();
    options.paths.default_metallib =
        (dual / "Resources/default.metallib").string();
    // 模型固定依赖 SDK 内验签快照；不能因应用升级静默切换模型。
    options.paths.model_root = resources.ai_model_root;
    return options;
}

panostitchkit::ConstImageView cropRows(
    const panostitchkit::Image& image,
    std::size_t first_row,
    std::size_t height) noexcept {
    return {
        image.pixels.data() + first_row * image.row_stride,
        image.width,
        height,
        image.row_stride,
        image.format,
    };
}

void adaptRgba64leUnormToHalfInPlace(
    std::vector<std::uint16_t>& samples) noexcept {
    constexpr float kUnorm16Scale = 1.0F / 65535.0F;
    for (std::uint16_t& sample : samples) {
        sample = panostitchkit::encodeIeee754Binary16(
            static_cast<float>(sample) * kUnorm16Scale);
    }
}

void adaptHalfToRgba64leUnormInPlace(
    panostitchkit::Rgba16FloatImage& image) noexcept {
    for (std::uint16_t& sample : image.half_bits) {
        const float value = panostitchkit::decodeIeee754Binary16(sample);
        if (std::isnan(value) || value <= 0.0F) {
            sample = 0U;
        } else if (value >= 1.0F) {
            sample = std::numeric_limits<std::uint16_t>::max();
        } else {
            // 这是 ffmpeg 管道边界的 UNORM16 适配，不代表 Studio 编码器。
            sample = static_cast<std::uint16_t>(
                std::floor(value * 65535.0F + 0.5F));
        }
    }
}

std::uint64_t meshSignature(
    const panostitchkit::DjiEisDualCameraCpuMesh& mesh) noexcept {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    const auto consume = [&](const std::vector<panostitchkit::DjiPanoMeshTexCoord>& values) {
        for (const auto& value : values) {
            std::uint32_t words[2]{};
            std::memcpy(&words[0], &value.u, sizeof(float));
            std::memcpy(&words[1], &value.v, sizeof(float));
            for (const std::uint32_t word : words) {
                hash ^= word;
                hash *= UINT64_C(1099511628211);
            }
        }
    };
    consume(mesh.master);
    consume(mesh.slave);
    return hash;
}

double matrixDifference(
    const std::array<double, 9>& first,
    const std::array<double, 9>& second) noexcept {
    double maximum = 0.0;
    for (std::size_t index = 0U; index < first.size(); ++index) {
        maximum = std::max(maximum, std::abs(first[index] - second[index]));
    }
    return maximum;
}

panostitchkit::Status validateOq101Metadata(
    const panostitchkit::DjiVideoMetadata& metadata,
    std::size_t input_width,
    std::size_t input_height) {
    if (metadata.product_schema != "oq101" ||
        metadata.product_name != "Osmo 360") {
        return panostitchkit::Status::error(
            panostitchkit::ErrorCode::unsupported,
            "该 OQ101 ordinary Main10 基础链只接受 oq101 / Osmo 360 元数据");
    }
    if (!metadata.calibration || metadata.imu_frames.empty() ||
        !metadata.sensor_width || !metadata.sensor_height ||
        !metadata.readout_time || !metadata.imu_sampling_rate ||
        !metadata.sensor_frame_rate || !metadata.eis_itd_value ||
        !metadata.lro_value || !metadata.sensor_direction) {
        return panostitchkit::Status::error(
            panostitchkit::ErrorCode::invalid_format,
            "OQ101 元数据缺少 EIS 所需标定、时序或 IMU 字段");
    }
    if (*metadata.sensor_width != input_width ||
        *metadata.sensor_height != input_height) {
        return panostitchkit::Status::error(
            panostitchkit::ErrorCode::invalid_argument,
            "输入鱼眼尺寸与 OQ101 sensorWidth/sensorHeight 不一致");
    }
    return panostitchkit::Status::success();
}

}  // 命名空间

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr
            << "用法: pano_stitch_dji_eis_mnn_10bit_stream 输入宽 输入高 "
               "元数据.OSV [--output-width 宽] [--output-height 高] "
               "[--backend mnn|studio] [--dji-studio-app 路径]\n"
            << "标准输入/输出均为 rgba64le；默认输出 2*输入宽 × 输入高，"
               "默认 backend=mnn。\n";
        return 2;
    }
    if (!nativeLittleEndian()) {
        std::cerr << "rgba64le 流式适配器只支持 little-endian 主机\n";
        return 2;
    }

    std::size_t input_width = 0U;
    std::size_t input_height = 0U;
    if (!parseSize(argv[1], input_width) ||
        !parseSize(argv[2], input_height)) {
        std::cerr << "输入尺寸无效\n";
        return 2;
    }
    if (input_width > std::numeric_limits<std::size_t>::max() / 2U) {
        std::cerr << "默认输出宽度溢出\n";
        return 2;
    }
    const std::filesystem::path metadata_path = argv[3];
    std::size_t output_width = input_width * 2U;
    std::size_t output_height = input_height;
    std::string backend = "mnn";
    std::filesystem::path dji_application = "/Applications/DJI Studio.app";
    for (int index = 4; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--backend" && index + 1 < argc) {
            backend = argv[++index];
        } else if (argument.rfind("--backend=", 0U) == 0U) {
            backend = argument.substr(std::string("--backend=").size());
        } else if (argument == "--output-width" && index + 1 < argc) {
            if (!parseSize(argv[++index], output_width)) {
                std::cerr << "--output-width 无效\n";
                return 2;
            }
        } else if (argument == "--output-height" && index + 1 < argc) {
            if (!parseSize(argv[++index], output_height)) {
                std::cerr << "--output-height 无效\n";
                return 2;
            }
        } else if (argument == "--dji-studio-app" && index + 1 < argc) {
            dji_application = argv[++index];
        } else {
            std::cerr << "未知或不完整参数: " << argument << '\n';
            return 2;
        }
    }
    if (backend != "studio" && backend != "mnn") {
        std::cerr << "--backend 只接受 studio 或 mnn\n";
        return 2;
    }
    if (output_height > std::numeric_limits<std::size_t>::max() / 2U ||
        output_width != output_height * 2U) {
        std::cerr << "正式 Osmo 360 输出必须严格为 2:1\n";
        return 2;
    }

    auto parsed_metadata =
        panostitchkit::readDjiVideoMetadata(metadata_path.string());
    if (!parsed_metadata) {
        std::cerr << "读取 DJI 视频元数据失败: "
                  << parsed_metadata.status().message << '\n';
        return 1;
    }
    panostitchkit::DjiVideoMetadata metadata =
        std::move(parsed_metadata).value();
    const panostitchkit::Status metadata_status =
        validateOq101Metadata(metadata, input_width, input_height);
    if (!metadata_status) {
        std::cerr << "拒绝该元数据: " << metadata_status.message << '\n';
        return 1;
    }

    panostitchkit::DjiStudioSeamGeometryOptions geometry_options;
    geometry_options.half_size =
        static_cast<double>(output_width) * 0.5;
    geometry_options.stitch_type = 3;
    geometry_options.ai_crop_ratio_top = 1.0F;
    geometry_options.ai_crop_ratio_bottom = 1.0F;
    auto geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    if (!geometry || geometry.value().width != output_width ||
        geometry.value().extracted_height == 0U ||
        geometry.value().extracted_height > output_height ||
        geometry.value().core_height != geometry.value().extracted_height ||
        output_width > std::numeric_limits<std::size_t>::max() /
                           kAiFlowHeight ||
        (output_width * kAiFlowHeight) % geometry.value().core_height != 0U) {
        std::cerr << "SDK 恢复的普通 AI seam 几何与目标全景不一致\n";
        return 1;
    }
    const std::size_t seam_width = geometry.value().width;
    const std::size_t seam_height = geometry.value().extracted_height;
    const std::size_t seam_first_row =
        (output_height - seam_height) / 2U;
    const std::size_t flow_width =
        seam_width * kAiFlowHeight / seam_height;

    auto resources = panostitchkit::resolveDjiStudio1145Resources();
    if (!resources) {
        std::cerr << "解析 DJI Studio 1.1.45 资源失败: "
                  << resources.status().message << '\n';
        return 1;
    }
    auto masks = panostitchkit::loadDjiStudio101PanoRectMasks1145(
        resources.value().root);
    if (!masks) {
        std::cerr << "读取 10.1 PanoRect mask 失败: "
                  << masks.status().message << '\n';
        return 1;
    }
    auto base_cameras = panostitchkit::makeDjiEisDualCameraParameters(
        *metadata.calibration);
    if (!base_cameras) {
        std::cerr << "把 OQ101 标定转换为 EIS 相机参数失败: "
                  << base_cameras.status().message << '\n';
        return 1;
    }

    panostitchkit::DjiEisCpuMeshOptions mesh_options;
    mesh_options.grid_width =
        panostitchkit::kDjiStudio101PanoRectGridWidth1145;
    mesh_options.grid_height =
        panostitchkit::kDjiStudio101PanoRectGridHeight1145;
    mesh_options.sensor_width = input_width;
    mesh_options.sensor_height = input_height;
    mesh_options.camera_lens_type =
        panostitchkit::DjiEisCameraLensType::ftheta_8;
    mesh_options.pano_lens_type = 0;
    panostitchkit::DjiEisPanoRollingIndexOptions rolling_index_options;
    rolling_index_options.source_height =
        static_cast<std::size_t>(
            panostitchkit::kDjiPanoRollingSliceExtent);
    rolling_index_options.slice_offset =
        panostitchkit::kDjiPanoRollingSliceStart;
    rolling_index_options.slice_count =
        panostitchkit::kDjiPanoRollingSliceCount;
    panostitchkit::DjiEisPanoRollingCpuMeshState rolling_state;

    // DJI/MNN 会直接写 stdout。永久把进程 stdout 转到 stderr，同时保留原始
    // 管道描述符专门输出 rgba64le，避免任何产品日志破坏帧边界。
    RawOutputDescriptor raw_output;
    if (!raw_output.redirectProductStdout()) {
        std::cerr << "无法隔离 DJI/MNN 日志与 RGBA16 帧输出\n";
        return 1;
    }

    panostitchkit::DjiEisRuntimeHost eis_runtime;
    panostitchkit::DjiEisRuntimeOptions eis_runtime_options;
    eis_runtime_options.bundle_path = resources.value().eis_runtime_bundle;
    const panostitchkit::Status eis_initialized =
        eis_runtime.initialize(metadata, eis_runtime_options);
    if (!eis_initialized) {
        std::cerr << "初始化版本锁定 DJI EIS D/E Runtime Host 失败: "
                  << eis_initialized.message << '\n';
        return 1;
    }

    panostitchkit::DjiPisFlowAiSepHost ai_host;
    const panostitchkit::Status ai_initialized = ai_host.initialize(
        makeAiOptions(dji_application, resources.value(), seam_width,
                      seam_height, backend == "studio"));
    if (!ai_initialized) {
        std::cerr << "初始化 DJI PISFlowAi_Sep/" << backend << " 失败: "
                  << ai_initialized.message << '\n';
        return 1;
    }

    std::size_t one_camera_samples = 0U;
    std::size_t two_camera_samples = 0U;
    std::size_t input_bytes = 0U;
    std::size_t combined_stride = 0U;
    if (!checkedMultiply(input_width, input_height, one_camera_samples) ||
        !checkedMultiply(one_camera_samples, kChannels,
                         one_camera_samples) ||
        !checkedMultiply(one_camera_samples, 2U, two_camera_samples) ||
        !checkedMultiply(two_camera_samples, sizeof(std::uint16_t),
                         input_bytes) ||
        !checkedMultiply(input_width * 2U, kChannels,
                         combined_stride) ||
        !checkedMultiply(combined_stride, sizeof(std::uint16_t),
                         combined_stride)) {
        std::cerr << "rgba64le 输入帧尺寸溢出\n";
        return 2;
    }
    std::vector<std::uint16_t> stacked(two_camera_samples);

    std::cerr
        << "OQ101 ordinary Main10 RGBA16Float 链已初始化：输入="
        << input_width << 'x'
        << input_height << "×2，输出=" << output_width << 'x'
        << output_height << "，mesh=" << mesh_options.grid_width << 'x'
        << mesh_options.grid_height << "，rolling=2400 slices/level0→3轮，"
        << "AI=" << seam_width << 'x' << seam_height << "，flow="
        << flow_width << 'x' << kAiFlowHeight << "，backend=" << backend
        << "，PanoRect=RGBA16Float→BGRA8Unorm，AI_compensate=true，"
           "cylinder=RGBA16Float+BGRA8，global=RGBA16Float，"
           "cylinder_cpst_color_adjust=1 active，"
           "pipe_adapter=rgba64le↔half，CPU_global_fast_math≠Metal，"
           "非端到端逐像素1:1\n";

    std::optional<std::uint64_t> first_mesh_signature;
    std::optional<std::array<double, 9>> first_global_matrix;
    std::size_t changed_mesh_frames = 0U;
    std::size_t changed_global_frames = 0U;
    std::size_t frame_index = 0U;
    for (;;) {
        bool clean_eof = false;
        if (!readFrame(std::cin,
                       reinterpret_cast<std::uint8_t*>(stacked.data()),
                       input_bytes,
                       clean_eof)) {
            if (clean_eof) {
                break;
            }
            std::cerr << "输入在第 " << frame_index << " 帧中途结束\n";
            return 1;
        }
        if (frame_index >= metadata.imu_frames.size()) {
            std::cerr << "rgba64le 输入帧超过 OSV 元数据帧数\n";
            return 1;
        }

        // ffmpeg 的 rgba64le 是 UNORM16 管道格式；ordinary Main10 的内部
        // Metal 纹理则是 RGBA16Float。逐样本归一化并按 binary16 RNE 收窄，
        // 随后整条拼接/增稳链都把这些 uint16 当作 half 位型。
        adaptRgba64leUnormToHalfInPlace(stacked);

        const std::uint16_t* camera_0 = stacked.data();
        const std::uint16_t* camera_1 =
            stacked.data() + input_width * kChannels;
        // OSV 双路固定顺序：第一路是 Camera01/slave，第二路是
        // Camera00/master。不提供交换开关，避免把研究变体误当正式路径。
        const panostitchkit::ConstRgba16FloatImageView master{
            camera_1,
            input_width,
            input_height,
            combined_stride,
        };
        const panostitchkit::ConstRgba16FloatImageView slave{
            camera_0,
            input_width,
            input_height,
            combined_stride,
        };

        const auto* previous = frame_index == 0U
            ? nullptr : &metadata.imu_frames[frame_index - 1U];
        const auto* following = frame_index + 1U < metadata.imu_frames.size()
            ? &metadata.imu_frames[frame_index + 1U] : nullptr;

        auto slice_rotations =
            panostitchkit::buildDjiEisVideoPanoRollingRotations(
                metadata,
                metadata.imu_frames[frame_index],
                {},
                previous,
                following);
        if (!slice_rotations) {
            std::cerr << "第 " << frame_index
                      << " 帧构造正式 rolling 切片旋转失败: "
                      << slice_rotations.status().message << '\n';
            return 1;
        }
        panostitchkit::DjiEisCpuCameraParameters master_parameters =
            base_cameras.value().master;
        panostitchkit::DjiEisCpuCameraParameters slave_parameters =
            base_cameras.value().slave;
        master_parameters.rotations =
            std::move(slice_rotations.value().master);
        slave_parameters.rotations =
            std::move(slice_rotations.value().slave);
        auto rolling_mesh = panostitchkit::updateDjiEisPanoRollingCpuMesh(
            rolling_state,
            mesh_options,
            master_parameters,
            slave_parameters,
            0,
            0,
            rolling_index_options);
        if (!rolling_mesh) {
            std::cerr << "第 " << frame_index
                      << " 帧三轮 rolling mesh 失败: "
                      << rolling_mesh.status().message << '\n';
            return 1;
        }
        const std::uint64_t current_mesh_signature =
            meshSignature(rolling_mesh.value());
        if (!first_mesh_signature) {
            first_mesh_signature = current_mesh_signature;
        } else if (current_mesh_signature != *first_mesh_signature) {
            ++changed_mesh_frames;
        }

        auto global_matrices = eis_runtime.matrices(metadata, frame_index);
        if (!global_matrices) {
            std::cerr << "第 " << frame_index
                      << " 帧调用项目默认 Direction/EIS D/E 失败: "
                      << global_matrices.status().message << '\n';
            return 1;
        }
        const auto& global_values =
            global_matrices.value().studio_view.row_major;
        double global_delta = 0.0;
        if (!first_global_matrix) {
            first_global_matrix = global_values;
        } else {
            global_delta = matrixDifference(*first_global_matrix,
                                            global_values);
            if (global_delta > 1.0e-12) {
                ++changed_global_frames;
            }
        }

        auto views = panostitchkit::renderDjiPanoRectCpuMeshBgra8(
            rolling_mesh.value(),
            masks.value(),
            output_width,
            output_height,
            master,
            slave);
        if (!views) {
            std::cerr << "渲染第 " << frame_index
                      << " 帧 ordinary PanoRect half→BGRA8 MRT 失败: "
                      << views.status().message << '\n';
            return 1;
        }
        const panostitchkit::ConstImageView upper_seam = cropRows(
            views.value().upper, seam_first_row, seam_height);
        const panostitchkit::ConstImageView lower_seam = cropRows(
            views.value().lower, seam_first_row, seam_height);

        panostitchkit::DjiStudioStitchOptions dispatch;
        dispatch.stitch_type = 3;
        dispatch.product_version = "10.1.0";
        dispatch.enable_parallel_stitching = true;
        dispatch.parallel_stitching_mask = 0xffU;
        dispatch.pis_flow_ai_sep_host = &ai_host;
        dispatch.ai_sep_use_dinfer = backend == "studio";
        dispatch.low_level_color_adjust = true;
        dispatch.compensate = true;
        dispatch.use_lsc = false;
        auto stitched =
            panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
                upper_seam,
                lower_seam,
                dispatch);
        if (!stitched) {
            std::cerr << "DJI PISFlowAi_Sep/" << backend << " 第 "
                      << frame_index << " 帧失败: "
                      << stitched.status().message << '\n';
            return 1;
        }
        const auto& product = stitched.value();
        if (product.resolved_type !=
                panostitchkit::DjiStudioStitchType::ai_flow ||
            product.device_type !=
                panostitchkit::DjiStudioDeviceType::type_2 ||
            !product.used_parallel_stitching ||
            (product.parallel_stitch_status & UINT64_C(0x10)) == 0U ||
            (product.parallel_stitch_status & UINT64_C(0xa0)) != 0U) {
            std::cerr
                << "严格 10.1.0/DEVICE_TYPE=2 并行 AI 分发校验失败\n";
            return 1;
        }
        const panostitchkit::Status seam_status = product.seam.view().validate();
        if (!seam_status ||
            product.seam.format != panostitchkit::PixelFormat::bgra8 ||
            product.seam.width != seam_width ||
            product.seam.height != seam_height) {
            std::cerr << "产品 MNN seam 不是预期的 BGRA8 几何: "
                      << (!seam_status ? seam_status.message : "尺寸或格式不一致")
                      << '\n';
            return 1;
        }

        // compensate=true 的 OQ101 工程必须消费同一帧
        // getCpstFactorsResult 的完整读回。这里在 cylinder API
        // 自身校验之前再做一层调用方失败闭合：禁止缺失时
        // 静默切到 colorAdjust=0，也禁止复用上一帧 payload。
        if (!product.has_ai_sep_cylinder_cpst) {
            std::cerr << "DJI PISFlowAi_Sep/" << backend << " 第 "
                      << frame_index
                      << " 帧 compensate=true 但缺失同帧 Cylinder CPST\n";
            return 1;
        }
        const auto& cylinder_cpst = product.ai_sep_cylinder_cpst;
        const panostitchkit::Status cylinder_cpst_status =
            cylinder_cpst.validate();
        if (!cylinder_cpst_status) {
            std::cerr << "DJI PISFlowAi_Sep/" << backend << " 第 "
                      << frame_index << " 帧 Cylinder CPST 校验失败: "
                      << cylinder_cpst_status.message << '\n';
            return 1;
        }
        if (cylinder_cpst.factor_width != seam_width ||
            cylinder_cpst.factor_width != product.seam.width) {
            std::cerr << "DJI PISFlowAi_Sep/" << backend << " 第 "
                      << frame_index << " 帧 Cylinder CPST factor_width="
                      << cylinder_cpst.factor_width << "，期望=" << seam_width
                      << '\n';
            return 1;
        }
        if (static_cast<std::size_t>(cylinder_cpst.ext_alpha_h) >
                slave.height ||
            static_cast<std::size_t>(cylinder_cpst.edge_ext_alpha_h) >
                slave.height) {
            std::cerr << "DJI PISFlowAi_Sep/" << backend << " 第 "
                      << frame_index
                      << " 帧 Cylinder CPST alpha 高度超过原图高度: ext="
                      << cylinder_cpst.ext_alpha_h << "，edge_ext="
                      << cylinder_cpst.edge_ext_alpha_h << "，source="
                      << slave.height << '\n';
            return 1;
        }
        const panostitchkit::DjiPisFlowAiResult& flow =
            product.ai_sep_internal_flow;
        const panostitchkit::Status flow_grid_status =
            flow.alignment_grid.validate();
        if (!flow_grid_status ||
            flow.computation_width != flow_width ||
            flow.computation_height != kAiFlowHeight ||
            flow.alignment_grid.width != flow_width ||
            flow.alignment_grid.height != kAiFlowHeight ||
            flow.flow_thresholds.size() != seam_width ||
            !std::isfinite(flow.flow_scale_w) ||
            !std::isfinite(flow.flow_scale_h) ||
            flow.flow_scale_w <= 0.0F || flow.flow_scale_h <= 0.0F) {
            std::cerr << "产品私有 flow/threshold/scale 几何无效: "
                      << (!flow_grid_status ? flow_grid_status.message
                                            : "字段不一致")
                      << '\n';
            return 1;
        }

        // Studio 不把两张已 warp 整图按行 memcpy 回填；产品下一段是
        // eisCylinderPass：外围直接以 rolling Camera00/01 mesh 采原鱼眼，
        // 中央才按 texCoord02.v 递增采 AI seam。这个中间 V 约定还会与随后
        // rotate pass 的 framebuffer V 约定配对，不能省略或用普通回填代替。
        const auto padding = panostitchkit::buildDjiPanoRectPaddingParams(
            static_cast<std::int32_t>(input_height));
        panostitchkit::DjiEisCpuCylinderOptions cylinder_options;
        cylinder_options.stitch_width =
            static_cast<float>(seam_height) /
            static_cast<float>(output_height);
        cylinder_options.effect_control = {
            padding.texture_height,
            padding.padding,
        };
        cylinder_options.mesh_contains_intra_frame_stabilization = true;
        auto panorama = panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            rolling_mesh.value(),
            slave,
            master,
            product.seam.view(),
            output_width,
            output_height,
            cylinder_cpst,
            cylinder_options);
        if (!panorama) {
            std::cerr << "渲染 ordinary RGBA16Float eisCylinderPass 失败: "
                      << panorama.status().message << '\n';
            return 1;
        }

        // 产品在 runtime studio_view 右侧还无条件乘固定 Ry(-pi/2)
        // cylinder 坐标基；它不是用户 Euler，不能靠导出后旋转补偿。
        auto global_rotation =
            panostitchkit::makeDjiOsmo360GlobalRotation(
                global_matrices.value());
        if (!global_rotation) {
            std::cerr << "构造正式 cylinder 固定坐标基失败: "
                      << global_rotation.status().message << '\n';
            return 1;
        }
        auto stabilized =
            panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
                panorama.value().view(),
                global_rotation.value(),
                output_width,
                output_height);
        if (!stabilized) {
            std::cerr << "第 " << frame_index
                      << " 帧 ordinary RGBA16Float 全局 D/E 增稳失败: "
                      << stabilized.status().message << '\n';
            return 1;
        }

        // 输出管道约定仍是 rgba64le。此处只做边界 UNORM16 适配；真正的
        // Studio Main10 视频编码、YUV 矩阵与量化不在 SDK 像素链复现范围内。
        adaptHalfToRgba64leUnormInPlace(stabilized.value());
        if (!writeFrame(
                raw_output.get(),
                reinterpret_cast<const std::uint8_t*>(
                    stabilized.value().half_bits.data()),
                stabilized.value().half_bits.size() *
                    sizeof(std::uint16_t))) {
            std::cerr << "写出第 " << frame_index << " 帧失败\n";
            return 1;
        }

        float flow_min = std::numeric_limits<float>::infinity();
        float flow_max = -std::numeric_limits<float>::infinity();
        for (const float value : flow.alignment_grid.values) {
            if (!std::isfinite(value)) {
                std::cerr << "产品私有 flow 含非有限值\n";
                return 1;
            }
            flow_min = std::min(flow_min, value);
            flow_max = std::max(flow_max, value);
        }
        ++frame_index;
        std::cerr
            << "已完成 EIS+PISFlowAi_Sep/" << backend
            << "+RGBA16Float 第 "
            << frame_index << " 帧，status=0x" << std::hex
            << product.parallel_stitch_status << std::dec
            << "，mesh_hash=0x" << std::hex << current_mesh_signature
            << std::dec << "，global_delta=" << global_delta
            << "，flow=[" << flow_min << ',' << flow_max << ']'
            << "，cpst_factor_width=" << cylinder_cpst.factor_width
            << "，cpst_ext=" << cylinder_cpst.ext_alpha_h
            << "，cpst_edge_ext=" << cylinder_cpst.edge_ext_alpha_h
            << '\n';
    }

    if (frame_index == 0U) {
        std::cerr << "没有收到任何 rgba64le 输入帧\n";
        return 1;
    }
    std::cerr
        << "OQ101 EIS+PISFlowAi_Sep/" << backend
        << "+ordinary RGBA16Float CPST colorAdjust=1 链完成，共 "
        << frame_index
        << " 帧；rolling_mesh_changed=" << changed_mesh_frames
        << "，global_matrix_changed=" << changed_global_frames
        << "；cylinder CPST color_adjust=1 active；rgba64le 边界适配与"
           " CPU global fast-math 仍不等于 Studio 端到端逐像素 1:1\n";
    return 0;
}
