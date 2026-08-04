// 使用 DJI Studio 1.1.45 的 PISFlowAiAB + MNN 对已重映射 seam 做真实 AI 拼缝。
//
// 标准输入：相机 0、相机 1 横向拼接的紧密 BGRA8 帧。
// 标准输出：3840x1920 紧密 BGRA8 全景帧。输出仍保持 DJI remap 的原始方向；
// 视频封装阶段应与静态拼接工具一致，再做 equirect pitch=-90 方向归一化。

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include "panostitchkit/panostitchkit.hpp"

namespace {

constexpr std::size_t kPanoramaWidth = 3840U;
constexpr std::size_t kPanoramaHeight = 1920U;
// 1.1.45 的 AI seam 几何：2 * round((3840 / 2) * 0.1) = 384。
constexpr std::size_t kAiSeamHeight = 384U;
constexpr std::size_t kAiSeamFirstRow =
    (kPanoramaHeight - kAiSeamHeight) / 2U;

bool parseSize(const char* text, std::size_t& value) {
    try {
        std::size_t consumed = 0;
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
        const ssize_t written = ::write(
            descriptor, data + offset, static_cast<std::size_t>(request));
        if (written <= 0) {
            return false;
        }
        offset += static_cast<std::size_t>(written);
    }
    return true;
}

float scaledSourceCoordinate(std::uint32_t centipixel,
                             std::size_t source_dimension) noexcept {
    const double raw_pixel = static_cast<double>(centipixel) / 100.0;
    return static_cast<float>(
        raw_pixel * static_cast<double>(source_dimension) / 3840.0);
}

panostitchkit::Result<panostitchkit::PanoramaRemap> buildStaticRemap(
    panostitchkit::DjiPanoRemap& remap_0,
    panostitchkit::DjiPanoRemap& remap_1,
    std::size_t source_width,
    std::size_t source_height) {
    if (remap_0.width != remap_1.width ||
        remap_0.height != remap_1.height ||
        remap_0.width != kPanoramaWidth ||
        remap_0.height != kPanoramaHeight ||
        remap_0.entries.size() != remap_1.entries.size() ||
        remap_0.entries.size() != remap_0.width * remap_0.height) {
        return panostitchkit::Status::error(
            panostitchkit::ErrorCode::invalid_format,
            "两份 DJI remap 的几何不一致");
    }

    panostitchkit::PanoramaRemap output;
    output.output_width = remap_0.width;
    output.output_height = remap_0.height;
    output.master_width = source_width;
    output.master_height = source_height;
    output.slave_width = source_width;
    output.slave_height = source_height;
    output.points.resize(remap_0.entries.size());
    const std::size_t slave_end = static_cast<std::size_t>(
        static_cast<double>(output.output_height) * 0.65);
    const std::size_t master_begin = static_cast<std::size_t>(
        static_cast<double>(output.output_height) * 0.35);
    output.imageL_last_valid_row.assign(
        output.output_width,
        static_cast<std::int32_t>(slave_end - 1U));
    output.imageR_first_valid_row.assign(
        output.output_width,
        static_cast<std::int32_t>(master_begin));

    // remap_0 是 imageL/upper/slave，remap_1 是 imageR/lower/master。
    // 两张视图必须分别保留 alpha，随后 PISFlowAiAB 才能按有效域算流和融合。
    for (std::size_t y = 0U; y < output.output_height; ++y) {
        for (std::size_t x = 0U; x < output.output_width; ++x) {
            const std::size_t index = y * output.output_width + x;
            panostitchkit::RemapPoint& point = output.points[index];
            if (y >= master_begin) {
                const auto& entry = remap_1.entries[index];
                point.master_x = scaledSourceCoordinate(
                    entry.x_centipixel, source_width);
                point.master_y = scaledSourceCoordinate(
                    entry.y_centipixel, source_height);
                point.valid |= 1U;
            }
            if (y < slave_end) {
                const auto& entry = remap_0.entries[index];
                point.slave_x = scaledSourceCoordinate(
                    entry.x_centipixel, source_width);
                point.slave_y = scaledSourceCoordinate(
                    entry.y_centipixel, source_height);
                point.valid |= 2U;
            }
        }
    }
    return output;
}

panostitchkit::DjiPisFlowAiAbOptions makeAiOptions(
    const std::filesystem::path& application) {
    const std::filesystem::path frameworks =
        application / "Contents/Frameworks";
    const std::filesystem::path dual =
        frameworks / "DualStitcher.framework";
    panostitchkit::DjiPisFlowAiAbOptions options;
    options.seam_width = kPanoramaWidth;
    options.seam_height = kAiSeamHeight;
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
    options.paths.model_root =
        (dual /
         "Resources/Stitcher-Mac.bundle/case_00/ai_stitcher_model")
            .string();
    return options;
}

panostitchkit::ConstImageView cropRows(const panostitchkit::Image& image,
                                       std::size_t first_row,
                                       std::size_t height) {
    return {
        image.pixels.data() + first_row * image.row_stride,
        image.width,
        height,
        image.row_stride,
        image.format,
    };
}

panostitchkit::Result<panostitchkit::Image> composePanorama(
    const panostitchkit::Image& upper,
    const panostitchkit::Image& lower,
    const panostitchkit::Image& ai_seam) {
    if (upper.width != kPanoramaWidth ||
        lower.width != kPanoramaWidth ||
        upper.height != kPanoramaHeight ||
        lower.height != kPanoramaHeight ||
        upper.format != panostitchkit::PixelFormat::bgra8 ||
        lower.format != panostitchkit::PixelFormat::bgra8 ||
        ai_seam.width != kPanoramaWidth ||
        ai_seam.height != kAiSeamHeight ||
        ai_seam.format != panostitchkit::PixelFormat::bgra8) {
        return panostitchkit::Status::error(
            panostitchkit::ErrorCode::invalid_format,
            "AI seam 与 3840x1920 BGRA8 回填几何不一致");
    }
    auto allocated = panostitchkit::Image::allocate(
        kPanoramaWidth,
        kPanoramaHeight,
        panostitchkit::PixelFormat::bgra8);
    if (!allocated) {
        return allocated.status();
    }
    panostitchkit::Image output = std::move(allocated).value();
    const std::size_t tight_row = kPanoramaWidth * 4U;
    for (std::size_t y = 0U; y < kPanoramaHeight; ++y) {
        const std::uint8_t* source = nullptr;
        if (y < kAiSeamFirstRow) {
            source = upper.pixels.data() + y * upper.row_stride;
        } else if (y < kAiSeamFirstRow + kAiSeamHeight) {
            source = ai_seam.pixels.data() +
                (y - kAiSeamFirstRow) * ai_seam.row_stride;
        } else {
            source = lower.pixels.data() + y * lower.row_stride;
        }
        std::memcpy(output.pixels.data() + y * output.row_stride,
                    source,
                    tight_row);
    }
    return output;
}

}  // 命名空间

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr
            << "用法: pano_stitch_dji_mnn_stream 输入宽 输入高 "
               "[--swap] [--dji-studio-app 路径]\n";
        return 2;
    }
    std::size_t input_width = 0U;
    std::size_t input_height = 0U;
    if (!parseSize(argv[1], input_width) ||
        !parseSize(argv[2], input_height)) {
        std::cerr << "输入尺寸无效\n";
        return 2;
    }
    bool swap = false;
    std::filesystem::path dji_application = "/Applications/DJI Studio.app";
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--swap") {
            swap = true;
        } else if (argument == "--dji-studio-app" && index + 1 < argc) {
            dji_application = argv[++index];
        } else {
            std::cerr << "未知或不完整参数: " << argument << '\n';
            return 2;
        }
    }

    // DJI/MNN 会直接向进程 stdout 打印后端信息。先保留调用方提供的原始
    // stdout 管道，再把进程 stdout 永久转到 stderr，防止日志污染 BGRA 帧。
    const int raw_output = ::dup(STDOUT_FILENO);
    if (raw_output < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        if (raw_output >= 0) {
            ::close(raw_output);
        }
        std::cerr << "无法隔离 DJI/MNN 日志与原始帧输出\n";
        return 1;
    }

    panostitchkit::DjiStudioSeamGeometryOptions geometry_options;
    geometry_options.half_size =
        static_cast<double>(kPanoramaWidth) * 0.5;
    geometry_options.stitch_type = 3;
    auto geometry =
        panostitchkit::calculateDjiStudioSeamGeometry(geometry_options);
    if (!geometry || geometry.value().width != kPanoramaWidth ||
        geometry.value().extracted_height != kAiSeamHeight ||
        geometry.value().core_height != kAiSeamHeight) {
        std::cerr << "SDK 恢复的 4K AI seam 几何不再是 3840x384\n";
        ::close(raw_output);
        return 1;
    }

    auto resources = panostitchkit::resolveDjiStudio1145Resources();
    if (!resources) {
        std::cerr << "解析 DJI remap 资源失败: "
                  << resources.status().message << '\n';
        return 1;
    }
    auto loaded_0 = panostitchkit::loadDjiPanoRemapLittleEndian(
        resources.value().remap_0, kPanoramaWidth, kPanoramaHeight);
    auto loaded_1 = panostitchkit::loadDjiPanoRemapLittleEndian(
        resources.value().remap_1, kPanoramaWidth, kPanoramaHeight);
    if (!loaded_0 || !loaded_1) {
        std::cerr << "读取 DJI remap 失败: "
                  << (!loaded_0 ? loaded_0.status().message
                                : loaded_1.status().message)
                  << '\n';
        return 1;
    }
    auto remap = buildStaticRemap(
        loaded_0.value(), loaded_1.value(), input_width, input_height);
    if (!remap) {
        std::cerr << "建立静态 rect 映射失败: "
                  << remap.status().message << '\n';
        return 1;
    }
    loaded_0.value().entries.clear();
    loaded_0.value().entries.shrink_to_fit();
    loaded_1.value().entries.clear();
    loaded_1.value().entries.shrink_to_fit();

    panostitchkit::DjiPisFlowAiAbHost ai_host;
    const panostitchkit::Status initialized =
        ai_host.initialize(makeAiOptions(dji_application));
    if (!initialized) {
        std::cerr << "初始化 DJI PISFlowAiAB/MNN 失败: "
                  << initialized.message << '\n';
        return 1;
    }
    std::cerr << "DJI PISFlowAiAB/MNN 已初始化，seam=3840x384，status=0x"
              << std::hex << ai_host.stitchStatus() << std::dec << '\n';

    constexpr std::size_t channels = 4U;
    if (input_width > std::numeric_limits<std::size_t>::max() / channels ||
        input_height > std::numeric_limits<std::size_t>::max() /
                           (input_width * channels) ||
        input_width * input_height * channels >
            std::numeric_limits<std::size_t>::max() / 2U) {
        std::cerr << "输入帧尺寸溢出\n";
        return 2;
    }
    const std::size_t combined_stride = input_width * 2U * channels;
    const std::size_t frame_bytes = combined_stride * input_height;
    std::vector<std::uint8_t> stacked(frame_bytes);

    std::size_t frame_index = 0U;
    for (;;) {
        bool clean_eof = false;
        if (!readFrame(std::cin, stacked.data(), stacked.size(), clean_eof)) {
            if (clean_eof) {
                break;
            }
            std::cerr << "输入在第 " << frame_index << " 帧中途结束\n";
            return 1;
        }
        const std::uint8_t* camera_0 = stacked.data();
        const std::uint8_t* camera_1 =
            stacked.data() + input_width * channels;
        const panostitchkit::ConstImageView master{
            swap ? camera_0 : camera_1,
            input_width,
            input_height,
            combined_stride,
            panostitchkit::PixelFormat::bgra8,
        };
        const panostitchkit::ConstImageView slave{
            swap ? camera_1 : camera_0,
            input_width,
            input_height,
            combined_stride,
            panostitchkit::PixelFormat::bgra8,
        };
        auto views = panostitchkit::renderPanoramaRemapViews(
            master, slave, remap.value());
        if (!views) {
            std::cerr << "渲染第 " << frame_index << " 帧双路全景视图失败: "
                      << views.status().message << '\n';
            return 1;
        }
        const panostitchkit::ConstImageView upper_seam = cropRows(
            views.value().upper, kAiSeamFirstRow, kAiSeamHeight);
        const panostitchkit::ConstImageView lower_seam = cropRows(
            views.value().lower, kAiSeamFirstRow, kAiSeamHeight);

        // 通过 Studio dispatcher 进入 DEVICE_TYPE=3 的版本锁定 Host；这条路径
        // 不允许 portable PISFlowAi 或 simple blend 静默回退。
        panostitchkit::DjiStudioStitchOptions dispatch;
        dispatch.stitch_type = 3;
        dispatch.product_version = "53.0.0";
        dispatch.enable_parallel_stitching = false;
        dispatch.ai_ab_host = &ai_host;
        auto stitched =
            panostitchkit::stitchExtractedDjiSeamsWithDjiStudioDispatch(
                upper_seam, lower_seam, dispatch);
        if (!stitched) {
            std::cerr << "DJI MNN 拼缝第 " << frame_index << " 帧失败: "
                      << stitched.status().message << '\n';
            return 1;
        }
        if (stitched.value().ai_ab_stitch_status == 0U) {
            std::cerr << "DJI MNN 拼缝没有返回产品运行状态\n";
            return 1;
        }
        if (!stitched.value().has_ai_ab_internal_flow) {
            std::cerr << "DJI MNN 拼缝没有回读产品最终 flow/threshold\n";
            return 1;
        }
        const auto& product_flow = stitched.value().ai_ab_internal_flow;
        const auto& values = product_flow.alignment_grid.values;
        const auto& thresholds = product_flow.flow_thresholds;
        if (values.empty() || thresholds.size() != kPanoramaWidth ||
            product_flow.alignment_grid.width == 0U ||
            product_flow.alignment_grid.height != 48U) {
            std::cerr << "DJI MNN 最终 flow/threshold 几何无效\n";
            return 1;
        }
        float flow_min = std::numeric_limits<float>::infinity();
        float flow_max = -std::numeric_limits<float>::infinity();
        for (const float value : values) {
            if (!std::isfinite(value)) {
                std::cerr << "DJI MNN 最终 flow 含非有限值\n";
                return 1;
            }
            flow_min = std::min(flow_min, value);
            flow_max = std::max(flow_max, value);
        }
        for (const float threshold : thresholds) {
            if (!std::isfinite(threshold)) {
                std::cerr << "DJI MNN 最终 threshold 含非有限值\n";
                return 1;
            }
        }
        auto panorama = composePanorama(
            views.value().upper,
            views.value().lower,
            stitched.value().seam);
        if (!panorama) {
            std::cerr << "回填第 " << frame_index << " 帧 AI seam 失败: "
                      << panorama.status().message << '\n';
            return 1;
        }
        if (!writeFrame(raw_output,
                        panorama.value().pixels.data(),
                        panorama.value().pixels.size())) {
            std::cerr << "写出第 " << frame_index << " 帧失败\n";
            ::close(raw_output);
            return 1;
        }
        ++frame_index;
        std::cerr << "已完成真实 DJI MNN AI 拼缝 " << frame_index
                  << " 帧，status=0x" << std::hex
                  << stitched.value().ai_ab_stitch_status << std::dec
                  << "，host_frame_count=" << ai_host.frameCount()
                  << "，flow=" << product_flow.alignment_grid.width << 'x'
                  << product_flow.alignment_grid.height << "，range=["
                  << flow_min << ',' << flow_max << "]\n";
    }
    std::cerr << "DJI MNN AI 拼缝完成，共 " << frame_index << " 帧\n";
    ::close(raw_output);
    return frame_index == 0U ? 1 : 0;
}
