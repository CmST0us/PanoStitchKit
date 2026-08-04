// 用 DJI Studio 1.1.45 正式 EIS runtime 输出真实 OQ101 素材的 D/E/M oracle。
// 本工具不进入默认构建；传入 OSV 和可选帧数（缺省 5）。缺省复现普通
// 全景 Direction(frame0)，显式 direction-lock 才切换到有状态方向锁定。

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "panostitchkit/panostitchkit.hpp"

namespace {

void printMatrix(const char* label,
                 const panostitchkit::DjiEisRuntimeMatrix3& matrix) {
    std::cout << ' ' << label << '=';
    for (std::size_t index = 0U; index < matrix.row_major.size(); ++index) {
        if (index != 0U) std::cout << ',';
        std::cout << matrix.row_major[index];
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) {
        std::cerr << "用法: research_oq101_eis_runtime_probe <OSV> [帧数] "
                     "[direction-lock]\n";
        return 2;
    }
    std::size_t count = 5U;
    if (argc >= 3) {
        const long parsed = std::strtol(argv[2], nullptr, 10);
        if (parsed < 1) return 2;
        count = static_cast<std::size_t>(parsed);
    }
    auto metadata = panostitchkit::readDjiVideoMetadata(argv[1]);
    if (!metadata) {
        std::cerr << metadata.status().message << '\n';
        return 1;
    }
    panostitchkit::DjiEisRuntimeOptions options;
    if (argc == 4) {
        if (std::string(argv[3]) != "direction-lock") return 2;
        options.direction_lock_enabled = true;
    }
    panostitchkit::DjiEisRuntimeHost host;
    const panostitchkit::Status initialized =
        host.initialize(metadata.value(), options);
    if (!initialized) {
        std::cerr << initialized.message << '\n';
        return 1;
    }
    count = std::min(count, metadata.value().imu_frames.size());
    std::cout << "direction_mode="
              << (options.direction_lock_enabled ? "direction-lock" :
                                                   "frame0")
              << '\n'
              << std::setprecision(15);
    for (std::size_t frame = 0U; frame < count; ++frame) {
        auto matrices = host.matrices(metadata.value(), frame);
        if (!matrices) {
            std::cerr << "frame " << frame << ": "
                      << matrices.status().message << '\n';
            return 1;
        }
        std::cout << "frame=" << frame;
        printMatrix("D", matrices.value().direction_lock);
        printMatrix("E", matrices.value().eis_and_horizontal);
        printMatrix("M", matrices.value().studio_view);
        std::cout << '\n';
    }
    return 0;
}
