// Source-only replay of independent Studio 1.2.11 mesh captures.
#include "panostitchkit/panostitchkit.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
int main(int argc, char** argv) try {
    check(argc == 4, "Usage: OSV native-capture-directory frame-count");
    auto parsed = panostitchkit::readDjiVideoMetadata(argv[1]);
    check(parsed.ok(), parsed.status().message);
    const auto& metadata = parsed.value();
    check(metadata.calibration && metadata.sensor_width && metadata.sensor_height,
          "Missing camera metadata");
    const auto count = std::stoul(argv[3]);
    check(count > 0 && count <= metadata.imu_frames.size(), "Invalid frame count");
    auto cameras = panostitchkit::makeDjiEisDualCameraParameters(*metadata.calibration);
    auto rotations_options = metadata.product_schema == "oq102"
        ? panostitchkit::makeDjiOq102PanoRollingOptions(*metadata.calibration)
        : panostitchkit::makeDjiOq101PanoRollingOptions(*metadata.calibration);
    check(cameras.ok() && rotations_options.ok(), "Source camera initialization failed");
    panostitchkit::DjiEisCpuMeshOptions options;
    options.grid_width = 240;
    options.grid_height = 120;
    options.sensor_width = *metadata.sensor_width;
    options.sensor_height = *metadata.sensor_height;
    options.camera_lens_type = panostitchkit::DjiEisCameraLensType::ftheta_8;
    options.pano_lens_type = 0;
    panostitchkit::DjiEisPanoRollingCpuMeshState state;
    std::size_t words = 0;
    for (std::size_t frame = 0; frame < count; ++frame) {
        auto rotations = panostitchkit::buildDjiEisVideoPanoRollingRotations(
            metadata, metadata.imu_frames[frame], rotations_options.value(),
            frame ? &metadata.imu_frames[frame - 1] : nullptr,
            frame + 1 < metadata.imu_frames.size() ? &metadata.imu_frames[frame + 1] : nullptr);
        check(rotations.ok(), "Source rotations failed");
        auto master = cameras.value().master, slave = cameras.value().slave;
        master.rotations = std::move(rotations.value().master);
        slave.rotations = std::move(rotations.value().slave);
        auto mesh = panostitchkit::updateDjiEisPanoRollingCpuMesh(state, options, master, slave, 0, 0);
        check(mesh.ok(), "Source mesh failed");
        for (unsigned eye = 0; eye < 2; ++eye) {
            const auto path = std::filesystem::path(argv[2]) /
                (std::to_string(frame) + (eye ? "-master.uv" : "-slave.uv"));
            std::ifstream input(path, std::ios::binary);
            check(bool(input), "Missing native capture: " + path.string());
            std::vector<char> expected{std::istreambuf_iterator<char>(input), {}};
            const auto& actual = eye ? mesh.value().master : mesh.value().slave;
            check(expected.size() == actual.size() * sizeof(actual[0]), "Wrong capture size");
            check(std::memcmp(expected.data(), actual.data(), expected.size()) == 0,
                  "Native mesh mismatch: " + path.string());
            words += expected.size() / sizeof(float);
        }
    }
    std::cout << "frames=" << count << " float_words=" << words << " mismatches=0\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
