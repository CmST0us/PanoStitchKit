#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "panostitchkit/panostitchkit.hpp"

namespace {

bool parseSize(const char* text, std::size_t& value) {
    try {
        std::size_t consumed = 0;
        const unsigned long long parsed = std::stoull(text, &consumed, 10);
        if (consumed == 0 || text[consumed] != '\0' || parsed == 0 ||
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
    std::size_t offset = 0;
    while (offset < size) {
        const std::size_t request = std::min<std::size_t>(
            size - offset,
            static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()));
        stream.read(reinterpret_cast<char*>(data + offset),
                    static_cast<std::streamsize>(request));
        const std::streamsize received = stream.gcount();
        if (received <= 0) {
            clean_eof = offset == 0 && stream.eof();
            return false;
        }
        offset += static_cast<std::size_t>(received);
    }
    return true;
}

bool nativeLittleEndian() noexcept {
    const std::uint16_t one = 1U;
    return *reinterpret_cast<const std::uint8_t*>(&one) == 1U;
}

void byteSwap16(std::vector<std::uint16_t>& words) noexcept {
    for (std::uint16_t& word : words) {
        word = static_cast<std::uint16_t>(
            (word >> 8U) | static_cast<std::uint16_t>(word << 8U));
    }
}

bool writeRgba16LittleEndian(
    std::ostream& stream,
    const std::vector<std::uint16_t>& words,
    std::vector<std::uint16_t>& scratch) {
    const std::uint16_t* data = words.data();
    if (!nativeLittleEndian()) {
        scratch = words;
        byteSwap16(scratch);
        data = scratch.data();
    }
    if (words.size() >
        static_cast<std::size_t>(
            std::numeric_limits<std::streamsize>::max()) /
            sizeof(std::uint16_t)) {
        return false;
    }
    stream.write(
        reinterpret_cast<const char*>(data),
        static_cast<std::streamsize>(words.size() * sizeof(std::uint16_t)));
    return static_cast<bool>(stream);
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

    // build 26798 的静态 rect 路径中，remap_0 对应上方/slave（stream 0），
    // remap_1 对应下方/master（stream 1）。bin 中的坐标已经是解码后鱼眼
    // 纹理的 (x, y) 像素坐标，不能在此再叠加 90 度旋转。
    for (std::size_t y = 0; y < output.output_height; ++y) {
        for (std::size_t x = 0; x < output.output_width; ++x) {
            const std::size_t index = y * output.output_width + x;
            auto& point = output.points[index];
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
            if (point.valid == 3U) {
                point.master_weight =
                    panostitchkit::djiNovelLinearMasterWeight(
                        output.imageL_last_valid_row[x],
                        output.imageR_first_valid_row[x],
                        output.output_height,
                        y);
            } else {
                point.master_weight = (point.valid & 1U) != 0U ? 1.0F : 0.0F;
            }
        }
    }
    return output;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr
            << "用法: pano_stitch_dji_remap_stream 输入宽 输入高 "
               "[--swap] [--rgba16le]\n"
            << "标准输入是相机 0、相机 1 横向拼接的紧密帧；默认输入/输出为 "
               "BGRA8，--rgba16le 改为 RGBA16LE。输出固定为 3840x1920。\n";
        return 2;
    }
    std::size_t input_width = 0;
    std::size_t input_height = 0;
    if (!parseSize(argv[1], input_width) ||
        !parseSize(argv[2], input_height)) {
        std::cerr << "输入尺寸无效\n";
        return 2;
    }
    bool swap = false;
    bool rgba16le = false;
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--swap" && !swap) {
            swap = true;
        } else if (argument == "--rgba16le" && !rgba16le) {
            rgba16le = true;
        } else {
            std::cerr << "未知或重复参数: " << argument << '\n';
            return 2;
        }
    }

    auto resources = panostitchkit::resolveDjiStudio1145Resources();
    if (!resources) {
        std::cerr << "解析 DJI 资源失败: "
                  << resources.status().message << '\n';
        return 1;
    }
    auto loaded_0 = panostitchkit::loadDjiPanoRemapLittleEndian(
        resources.value().remap_0, 3840U, 1920U);
    if (!loaded_0) {
        std::cerr << "读取 remap_0 失败: "
                  << loaded_0.status().message << '\n';
        return 1;
    }
    auto loaded_1 = panostitchkit::loadDjiPanoRemapLittleEndian(
        resources.value().remap_1, 3840U, 1920U);
    if (!loaded_1) {
        std::cerr << "读取 remap_1 失败: "
                  << loaded_1.status().message << '\n';
        return 1;
    }
    auto remap = buildStaticRemap(
        loaded_0.value(), loaded_1.value(), input_width, input_height);
    if (!remap) {
        std::cerr << "建立静态 rect 映射失败: "
                  << remap.status().message << '\n';
        return 1;
    }
    // 像素映射建好后立即释放两份 59 MB 的磁盘解码表，降低视频循环峰值内存。
    loaded_0.value().entries.clear();
    loaded_0.value().entries.shrink_to_fit();
    loaded_1.value().entries.clear();
    loaded_1.value().entries.shrink_to_fit();

    constexpr std::size_t channels = 4U;
    if (input_width > std::numeric_limits<std::size_t>::max() / channels ||
        input_height > std::numeric_limits<std::size_t>::max() /
                           (input_width * channels) ||
        input_width * input_height * channels >
            std::numeric_limits<std::size_t>::max() / 2U) {
        std::cerr << "输入帧尺寸溢出\n";
        return 2;
    }
    const std::size_t camera_samples =
        input_width * input_height * channels;
    const std::size_t combined_width = input_width * 2U;

    if (rgba16le) {
        if (camera_samples >
            std::numeric_limits<std::size_t>::max() /
                (2U * sizeof(std::uint16_t))) {
            std::cerr << "RGBA16LE 输入帧字节数溢出\n";
            return 2;
        }
        const std::size_t frame_samples = camera_samples * 2U;
        const std::size_t combined_stride =
            combined_width * channels * sizeof(std::uint16_t);
        std::vector<std::uint16_t> stacked(frame_samples);
        std::vector<std::uint16_t> output_scratch;
        std::size_t frame_index = 0U;
        for (;;) {
            bool clean_eof = false;
            if (!readFrame(
                    std::cin,
                    reinterpret_cast<std::uint8_t*>(stacked.data()),
                    stacked.size() * sizeof(std::uint16_t),
                    clean_eof)) {
                if (clean_eof) break;
                std::cerr << "输入在第 " << frame_index << " 帧中途结束\n";
                return 1;
            }
            if (!nativeLittleEndian()) {
                byteSwap16(stacked);
            }
            const std::uint16_t* camera_0 = stacked.data();
            const std::uint16_t* camera_1 =
                stacked.data() + input_width * channels;
            const panostitchkit::ConstRgba16ImageView master{
                swap ? camera_0 : camera_1,
                input_width,
                input_height,
                combined_stride};
            const panostitchkit::ConstRgba16ImageView slave{
                swap ? camera_1 : camera_0,
                input_width,
                input_height,
                combined_stride};
            auto panorama = panostitchkit::applyPanoramaRemapRgba16(
                master, slave, remap.value());
            if (!panorama) {
                std::cerr << "SDK RGBA16 拼接第 " << frame_index
                          << " 帧失败: " << panorama.status().message << '\n';
                return 1;
            }
            if (!writeRgba16LittleEndian(
                    std::cout,
                    panorama.value().pixels,
                    output_scratch)) {
                std::cerr << "写出第 " << frame_index << " 帧失败\n";
                return 1;
            }
            ++frame_index;
            if (frame_index == 1U || frame_index % 10U == 0U) {
                std::cerr << "已拼接 " << frame_index << " 帧（RGBA16LE）\n";
            }
        }
        std::cerr << "拼接完成，共 " << frame_index << " 帧（RGBA16LE）\n";
        return frame_index == 0U ? 1 : 0;
    }

    const std::size_t combined_stride = combined_width * channels;
    const std::size_t frame_bytes = combined_stride * input_height;
    std::vector<std::uint8_t> stacked(frame_bytes);

    std::size_t frame_index = 0;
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
            panostitchkit::PixelFormat::bgra8};
        const panostitchkit::ConstImageView slave{
            swap ? camera_1 : camera_0,
            input_width,
            input_height,
            combined_stride,
            panostitchkit::PixelFormat::bgra8};
        auto panorama = panostitchkit::applyPanoramaRemap(
            master, slave, remap.value());
        if (!panorama) {
            std::cerr << "SDK 拼接第 " << frame_index << " 帧失败: "
                      << panorama.status().message << '\n';
            return 1;
        }
        const auto& image = panorama.value();
        std::cout.write(reinterpret_cast<const char*>(image.pixels.data()),
                        static_cast<std::streamsize>(image.pixels.size()));
        if (!std::cout) {
            std::cerr << "写出第 " << frame_index << " 帧失败\n";
            return 1;
        }
        ++frame_index;
        if (frame_index == 1U || frame_index % 10U == 0U) {
            std::cerr << "已拼接 " << frame_index << " 帧\n";
        }
    }
    std::cerr << "拼接完成，共 " << frame_index << " 帧\n";
    return frame_index == 0U ? 1 : 0;
}
