// DJI Studio 1.1.45 OQ101 ordinary Main10 的裸流适配器。
//
// 本工具只负责 rgba64le 管道 I/O、UNORM16↔IEEE binary16 边界转换和日志；
// rolling mesh、PanoRect、PISFlowAi_Sep、同帧 CPST、Cylinder 与 D/E 全局
// 增稳均由 SDK 公共有状态类 DjiOq101Main10Stitcher 执行。标准输入按行横向
// 放置 Camera01/slave、Camera00/master，标准输出为一张 2:1 rgba64le 全景。
// rgba64le 仍只是 ffmpeg 管道适配格式，不等于 Studio 原生 P010 编解码链。

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "panostitchkit/panostitchkit.hpp"

namespace {

constexpr std::size_t kChannels = 4U;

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

bool readFrame(int descriptor,
               std::uint8_t* data,
               std::size_t size,
               bool& clean_eof) {
    clean_eof = false;
    std::size_t offset = 0U;
    while (offset < size) {
        const std::size_t request = std::min<std::size_t>(
            size - offset,
            static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
        const ssize_t received = ::read(descriptor, data + offset, request);
        if (received < 0 && errno == EINTR) {
            continue;
        }
        if (received <= 0) {
            clean_eof = received == 0 && offset == 0U;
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
            static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
        const ssize_t written = ::write(descriptor, data + offset, request);
        if (written < 0 && errno == EINTR) {
            continue;
        }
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

}  // 命名空间

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr
            << "用法: pano_stitch_dji_eis_mnn_10bit_stream 输入宽 输入高 "
               "元数据.OSV [--output-width 宽] [--output-height 高] "
               "[--backend mnn|studio] [--compute-backend metal|cpu] "
               "[--dji-studio-app 路径]\n"
            << "标准输入/输出均为 rgba64le；默认输出 2*输入宽 × 输入高，"
               "默认 backend=mnn、compute-backend=metal。"
               "--global-backend 保留为兼容别名。\n";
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
    std::string compute_backend = "metal";
    std::filesystem::path dji_application = "/Applications/DJI Studio.app";
    for (int index = 4; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--backend" && index + 1 < argc) {
            backend = argv[++index];
        } else if (argument.rfind("--backend=", 0U) == 0U) {
            backend = argument.substr(std::string("--backend=").size());
        } else if ((argument == "--compute-backend" ||
                    argument == "--global-backend") &&
                   index + 1 < argc) {
            compute_backend = argv[++index];
        } else if (argument.rfind("--compute-backend=", 0U) == 0U) {
            compute_backend =
                argument.substr(std::string("--compute-backend=").size());
        } else if (argument.rfind("--global-backend=", 0U) == 0U) {
            compute_backend =
                argument.substr(std::string("--global-backend=").size());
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
    if (compute_backend != "metal" && compute_backend != "cpu") {
        std::cerr << "--compute-backend 只接受 metal 或 cpu\n";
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

    // DJI/MNN 会直接写 stdout。永久把进程 stdout 转到 stderr，同时保留原始
    // 管道描述符专门输出 rgba64le，避免任何产品日志破坏帧边界。
    RawOutputDescriptor raw_output;
    if (!raw_output.redirectProductStdout()) {
        std::cerr << "无法隔离 DJI/MNN 日志与 RGBA16 帧输出\n";
        return 1;
    }

    panostitchkit::DjiOq101Main10StitcherOptions options;
    options.input_width = input_width;
    options.input_height = input_height;
    options.output_width = output_width;
    options.output_height = output_height;
    options.ai_backend = backend == "studio"
        ? panostitchkit::DjiOq101Main10AiBackend::studio
        : panostitchkit::DjiOq101Main10AiBackend::mnn;
    options.compute_backend = compute_backend == "metal"
        ? panostitchkit::DjiOq101Main10ComputeBackend::metal
        : panostitchkit::DjiOq101Main10ComputeBackend::cpu;
    options.dji_studio_application = dji_application.string();

    panostitchkit::DjiOq101Main10Stitcher stitcher;
    const panostitchkit::Status initialized =
        stitcher.initialize(metadata, options);
    if (!initialized) {
        std::cerr << "初始化 OQ101 ordinary Main10 SDK 主链失败: "
                  << initialized.message << '\n';
        return 1;
    }
    const auto configuration = stitcher.configuration();

    std::size_t one_camera_samples = 0U;
    std::size_t two_camera_samples = 0U;
    std::size_t input_bytes = 0U;
    std::size_t combined_width = 0U;
    std::size_t combined_stride = 0U;
    if (!checkedMultiply(input_width, input_height, one_camera_samples) ||
        !checkedMultiply(one_camera_samples, kChannels,
                         one_camera_samples) ||
        !checkedMultiply(one_camera_samples, 2U, two_camera_samples) ||
        !checkedMultiply(two_camera_samples, sizeof(std::uint16_t),
                         input_bytes) ||
        !checkedMultiply(input_width, 2U, combined_width) ||
        !checkedMultiply(combined_width, kChannels, combined_stride) ||
        !checkedMultiply(combined_stride, sizeof(std::uint16_t),
                         combined_stride)) {
        std::cerr << "rgba64le 输入帧尺寸溢出\n";
        return 2;
    }
    std::vector<std::uint16_t> stacked(two_camera_samples);

    std::cerr
        << "OQ101 ordinary Main10 RGBA16Float 链已初始化：输入="
        << configuration.input_width << 'x' << configuration.input_height
        << "×2，输出=" << configuration.output_width << 'x'
        << configuration.output_height << "，mesh="
        << configuration.mesh_width << 'x' << configuration.mesh_height
        << "，rolling=2400 slices/level0→3轮，AI="
        << configuration.seam_width << 'x' << configuration.seam_height
        << "，flow=" << configuration.flow_width << 'x'
        << configuration.flow_height << "，backend=" << backend
        << "，compute_backend=" << compute_backend
        << "，PanoRect=RGBA16Float→BGRA8Unorm，AI_compensate=true，"
           "cylinder=RGBA16Float+BGRA8，global=RGBA16Float，"
           "cylinder_cpst_color_adjust=1 active，"
           "pipe_adapter=rgba64le↔half，非端到端逐像素1:1\n";

    std::size_t frame_index = 0U;
    for (;;) {
        bool clean_eof = false;
        // 裸帧可达约 225 MiB；直接使用无格式 POSIX read，避免 libc++
        // stdin streambuf 在管道上反复进入 stdio 锁路径。
        if (!readFrame(STDIN_FILENO,
                       reinterpret_cast<std::uint8_t*>(stacked.data()),
                       input_bytes,
                       clean_eof)) {
            if (clean_eof) {
                break;
            }
            std::cerr << "输入在第 " << frame_index << " 帧中途结束\n";
            return 1;
        }
        if (frame_index >= stitcher.metadataFrameCount()) {
            std::cerr << "rgba64le 输入帧超过 OSV 元数据帧数\n";
            return 1;
        }

        const panostitchkit::Status input_conversion =
            panostitchkit::convertUnorm16ToIeee754Binary16InPlace(
                stacked.data(), stacked.size());
        if (!input_conversion) {
            std::cerr << "第 " << frame_index
                      << " 帧 rgba64le→RGBA16Float 转换失败: "
                      << input_conversion.message << '\n';
            return 1;
        }

        const std::uint16_t* camera_0 = stacked.data();
        const std::uint16_t* camera_1 =
            stacked.data() + input_width * kChannels;
        const panostitchkit::ConstRgba16FloatImageView slave{
            camera_0,
            input_width,
            input_height,
            combined_stride,
        };
        const panostitchkit::ConstRgba16FloatImageView master{
            camera_1,
            input_width,
            input_height,
            combined_stride,
        };

        auto processed = stitcher.processFrame(frame_index, slave, master);
        if (!processed) {
            std::cerr << "OQ101 SDK 第 " << frame_index
                      << " 帧拼接/增稳失败: "
                      << processed.status().message << '\n';
            return 1;
        }
        auto frame = std::move(processed).value();
        const panostitchkit::Status output_conversion =
            panostitchkit::convertIeee754Binary16ToUnorm16InPlace(
                frame.panorama.half_bits.data(),
                frame.panorama.half_bits.size());
        if (!output_conversion) {
            std::cerr << "第 " << frame_index
                      << " 帧 RGBA16Float→rgba64le 转换失败: "
                      << output_conversion.message << '\n';
            return 1;
        }
        if (!writeFrame(
                raw_output.get(),
                reinterpret_cast<const std::uint8_t*>(
                    frame.panorama.half_bits.data()),
                frame.panorama.half_bits.size() * sizeof(std::uint16_t))) {
            std::cerr << "写出第 " << frame_index << " 帧失败\n";
            return 1;
        }

        const auto& diagnostics = frame.diagnostics;
        ++frame_index;
        std::cerr
            << "已完成 EIS+PISFlowAi_Sep/" << backend
            << "+RGBA16Float 第 " << frame_index
            << " 帧，status=0x" << std::hex
            << diagnostics.parallel_stitch_status << std::dec
            << "，mesh_hash=0x" << std::hex
            << diagnostics.rolling_mesh_signature << std::dec
            << "，global_delta=" << diagnostics.global_delta_from_first
            << "，flow=[" << diagnostics.flow_min << ','
            << diagnostics.flow_max << ']'
            << "，cpst_factor_width=" << diagnostics.cpst_factor_width
            << "，cpst_ext=" << diagnostics.cpst_ext_alpha_height
            << "，cpst_edge_ext="
            << diagnostics.cpst_edge_ext_alpha_height << '\n';
    }

    if (frame_index == 0U) {
        std::cerr << "没有收到任何 rgba64le 输入帧\n";
        return 1;
    }
    std::cerr
        << "OQ101 EIS+PISFlowAi_Sep/" << backend
        << "+ordinary RGBA16Float CPST colorAdjust=1 链完成，共 "
        << frame_index << " 帧；rolling_mesh_changed="
        << stitcher.rollingMeshChangedCount()
        << "，global_matrix_changed=" << stitcher.globalMatrixChangedCount()
        << "；compute_backend=" << compute_backend
        << "；cylinder CPST color_adjust=1 active；rgba64le 边界适配与"
           "原生 P010 编解码仍不等于 Studio 端到端逐像素 1:1\n";
    return 0;
}
