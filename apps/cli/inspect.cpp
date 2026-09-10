#include <iomanip>
#include <iostream>
#include <string>

#include "panostitchkit/panostitchkit.hpp"

namespace {

template <typename T>
void printOptional(const std::optional<T>& value) {
    if (value) {
        std::cout << *value;
    } else {
        std::cout << "null";
    }
}

void printLens(const panostitchkit::FactoryLensCalibration& lens,
               const char* indentation) {
    std::cout << indentation << "{\n"
              << indentation << "  \"imageSize\": [" << lens.image_width << ", "
              << lens.image_height << "],\n"
              << indentation << "  \"intrinsic\": {\"fx\": " << lens.fx
              << ", \"fy\": " << lens.fy << ", \"cx\": " << lens.cx
              << ", \"cy\": " << lens.cy << ", \"xi\": " << lens.xi << "},\n"
              << indentation << "  \"distortionCounts\": {\"radial\": "
              << static_cast<unsigned>(lens.radial_count)
              << ", \"tangential\": "
              << static_cast<unsigned>(lens.tangential_count) << "},\n"
              << indentation << "  \"ypr\": [" << lens.yaw << ", "
              << lens.pitch << ", " << lens.roll << "],\n"
              << indentation << "  \"cameraExtrinsicXyzw\": ["
              << lens.camera_extrinsic.x << ", "
              << lens.camera_extrinsic.y << ", "
              << lens.camera_extrinsic.z << ", "
              << lens.camera_extrinsic.w << "],\n"
              << indentation << "  \"cameraImuExtrinsicXyzw\": ["
              << lens.camera_imu_extrinsic.x << ", "
              << lens.camera_imu_extrinsic.y << ", "
              << lens.camera_imu_extrinsic.z << ", "
              << lens.camera_imu_extrinsic.w << "],\n"
              << indentation << "  \"cameraImuCalibrationEnabled\": "
              << (lens.camera_imu_calibration_enabled ? "true" : "false") << "\n"
              << indentation << "}";
}

void printJsonString(const std::string& value) {
    std::cout << '"';
    for (const unsigned char character : value) {
        switch (character) {
            case '"': std::cout << "\\\""; break;
            case '\\': std::cout << "\\\\"; break;
            case '\b': std::cout << "\\b"; break;
            case '\f': std::cout << "\\f"; break;
            case '\n': std::cout << "\\n"; break;
            case '\r': std::cout << "\\r"; break;
            case '\t': std::cout << "\\t"; break;
            default:
                if (character < 0x20U) {
                    std::cout << "\\u00" << std::hex << std::setw(2)
                              << std::setfill('0')
                              << static_cast<unsigned>(character)
                              << std::dec << std::setfill(' ');
                } else {
                    std::cout << static_cast<char>(character);
                }
                break;
        }
    }
    std::cout << '"';
}

void printVideoFrame(const panostitchkit::VideoImuFrame& frame,
                     const char* indentation) {
    const panostitchkit::TimedVideoAttitude* attitude =
        frame.preferredAttitude();
    std::cout << indentation << "{\n"
              << indentation << "  \"frameSequence\": "
              << frame.frame_sequence << ",\n"
              << indentation << "  \"frameTimestamp\": "
              << frame.frame_timestamp << ",\n"
              << indentation << "  \"streamId\": " << frame.stream_id
              << ",\n"
              << indentation << "  \"deviceTimestamp\": ";
    printOptional(frame.device_timestamp);
    std::cout << ",\n" << indentation << "  \"deviceFrequency\": ";
    printOptional(frame.device_frequency);
    std::cout << ",\n" << indentation << "  \"vsyncPosition\": ";
    printOptional(frame.vsync_position);
    std::cout << ",\n" << indentation << "  \"exposureTime\": [";
    for (std::size_t index = 0; index < frame.exposure_time.size(); ++index) {
        if (index != 0) {
            std::cout << ", ";
        }
        std::cout << frame.exposure_time[index];
    }
    std::cout << "],\n" << indentation << "  \"attitudeSource\": ";
    if (frame.multi_current) {
        printJsonString("multiCurrent");
    } else if (frame.attitude_after_fusion) {
        printJsonString("attitudeAfterFusion");
    } else {
        std::cout << "null";
    }
    std::cout << ",\n" << indentation << "  \"attitudeTimestamp\": ";
    if (attitude != nullptr) {
        std::cout << attitude->timestamp;
    } else {
        std::cout << "null";
    }
    std::cout << ",\n" << indentation << "  \"attitudeSampleCount\": "
              << (attitude == nullptr ? 0U : attitude->imu_to_world.size())
              << "\n" << indentation << "}";
}

void printVideoMetadata(const panostitchkit::DjiVideoMetadata& metadata) {
    std::cout << "{\n  \"type\": \"djiVideoMetadata\",\n"
              << "  \"productSchema\": ";
    printJsonString(metadata.product_schema);
    std::cout << ",\n  \"clipHeader\": {\n"
              << "    \"protoFileName\": ";
    printJsonString(metadata.proto_file_name);
    std::cout << ",\n    \"libraryProtoVersion\": ";
    printJsonString(metadata.library_proto_version);
    std::cout << ",\n    \"productProtoVersion\": ";
    printJsonString(metadata.product_proto_version);
    std::cout << ",\n    \"productName\": ";
    printJsonString(metadata.product_name);
    std::cout << "\n  },\n  \"timing\": {\n"
              << "    \"readoutTime\": ";
    printOptional(metadata.readout_time);
    std::cout << ",\n    \"sensorDirection\": ";
    printOptional(metadata.sensor_direction);
    std::cout << ",\n    \"imuSamplingRate\": ";
    printOptional(metadata.imu_sampling_rate);
    std::cout << ",\n    \"sensorFrameRate\": ";
    printOptional(metadata.sensor_frame_rate);
    std::cout << ",\n    \"itdValue\": ";
    printOptional(metadata.itd_value);
    std::cout << ",\n    \"eisItdValue\": ";
    printOptional(metadata.eis_itd_value);
    std::cout << ",\n    \"lroValue\": ";
    printOptional(metadata.lro_value);
    std::cout << ",\n    \"sensorWidth\": ";
    printOptional(metadata.sensor_width);
    std::cout << ",\n    \"sensorHeight\": ";
    printOptional(metadata.sensor_height);
    std::cout << "\n  },\n  \"calibration\": ";
    if (metadata.calibration) {
        std::cout << "{\n    \"master\": ";
        printLens(metadata.calibration->master, "    ");
        std::cout << ",\n    \"slave\": ";
        printLens(metadata.calibration->slave, "    ");
        auto panorama_to_imu =
            panostitchkit::djiVideoPanoramaToImu(metadata);
        if (panorama_to_imu) {
            const auto& quaternion = panorama_to_imu.value();
            std::cout << ",\n    \"panoramaToImuXyzw\": ["
                      << quaternion.x << ", " << quaternion.y << ", "
                      << quaternion.z << ", " << quaternion.w << "]";
        }
        std::cout << "\n  },\n";
    } else {
        std::cout << "null,\n";
    }
    std::cout << "  \"metadataTrackCount\": "
              << metadata.metadata_track_count << ",\n"
              << "  \"metadataSampleCount\": "
              << metadata.metadata_sample_count << ",\n"
              << "  \"imuFrameCount\": " << metadata.imu_frames.size()
              << ",\n  \"firstFrame\": ";
    if (metadata.imu_frames.empty()) {
        std::cout << "null,\n  \"lastFrame\": null\n";
    } else {
        printVideoFrame(metadata.imu_frames.front(), "  ");
        std::cout << ",\n  \"lastFrame\": ";
        printVideoFrame(metadata.imu_frames.back(), "  ");
        std::cout << '\n';
    }
    std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: pano-inspect INPUT.dng|INPUT.OSV|INPUT.mp4\n";
        return 2;
    }

    auto result = panostitchkit::readDngMetadata(argv[1]);
    if (!result) {
        auto video = panostitchkit::readDjiVideoMetadata(argv[1]);
        if (!video) {
            std::cerr << "pano-inspect: neither DNG nor DJI MP4 metadata "
                      << "could be decoded\n"
                      << "  DNG: " << result.status().message << '\n'
                      << "  MP4: " << video.status().message << '\n';
            return 1;
        }
        std::cout << std::setprecision(15);
        printVideoMetadata(video.value());
        return 0;
    }
    const auto& metadata = result.value();
    std::cout << std::setprecision(15);
    std::cout << "{\n"
              << "  \"byteOrder\": \""
              << (metadata.byte_order == panostitchkit::ByteOrder::little_endian
                      ? "little"
                      : "big")
              << "\",\n"
              << "  \"bigTiff\": " << (metadata.is_bigtiff ? "true" : "false")
              << ",\n"
              << "  \"xmp\": {\n"
              << "    \"readoutTimer\": ";
    printOptional(metadata.xmp.readout_timer);
    std::cout << ",\n    \"sensorDirection\": ";
    printOptional(metadata.xmp.sensor_direction);
    std::cout << ",\n    \"imuSamplingRate\": ";
    printOptional(metadata.xmp.imu_sampling_rate);
    std::cout << ",\n    \"itdValue\": ";
    printOptional(metadata.xmp.itd_value);
    std::cout << ",\n    \"sensorWidth\": ";
    printOptional(metadata.xmp.sensor_width);
    std::cout << ",\n    \"sensorHeight\": ";
    printOptional(metadata.xmp.sensor_height);
    std::cout << "\n  },\n";

    if (metadata.attitude) {
        const auto& attitude = *metadata.attitude;
        std::cout << "  \"attitude\": {\"word0\": " << attitude.word0
                  << ", \"word1\": " << attitude.word1
                  << ", \"packedWordsLowFirst\": "
                  << attitude.packedWordsLowFirst()
                  << ", \"quaternionCount\": "
                  << attitude.imu_to_world.size()
                  << ", \"trailingScalar\": " << attitude.trailing_scalar << "},\n";
    } else {
        std::cout << "  \"attitude\": null,\n";
    }

    if (metadata.calibration) {
        std::cout << "  \"calibration\": {\n    \"master\": ";
        printLens(metadata.calibration->master, "    ");
        std::cout << ",\n    \"slave\": ";
        printLens(metadata.calibration->slave, "    ");
        std::cout << "\n  }\n";
    } else {
        std::cout << "  \"calibration\": null\n";
    }
    std::cout << "}\n";
    return 0;
}
