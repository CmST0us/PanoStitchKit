#include <cstdlib>
#include <iostream>

#include "panostitchkit/osv_demuxer.hpp"

namespace {

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "osv_demuxer test failed: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace

int main() {
    if (panostitchkit::ffmpegOsvDemuxAvailable()) {
        auto empty = panostitchkit::OsvDemuxer::open("");
        expect(!empty, "empty path must fail");
        expect(empty.status().code == panostitchkit::ErrorCode::invalid_argument,
               "empty path error code");

        auto network = panostitchkit::OsvDemuxer::open(
            "https://invalid.example.invalid/input.OSV");
        expect(!network, "network URL must fail closed");
        expect(network.status().code == panostitchkit::ErrorCode::unsupported,
               "network URL error code");

        auto missing = panostitchkit::OsvDemuxer::open(
            "/path/that/does/not/exist/panostitchkit.OSV");
        expect(!missing, "missing local file must fail");
        expect(missing.status().code == panostitchkit::ErrorCode::io_error,
               "missing file error code");
    } else {
        auto unavailable = panostitchkit::OsvDemuxer::open("input.OSV");
        expect(!unavailable, "stub open must fail");
        expect(unavailable.status().code ==
                   panostitchkit::ErrorCode::unsupported,
               "stub error code");
    }

    std::cout << "osv_demuxer tests passed\n";
    return 0;
}
