// 把一条 OSV 片段的 DJI 元数据按 JSON 打出来。
//
// **它只读新架构的解析器**（`pano::cameras::dji::readVideoMetadata`）。旧实现退场
// 之前这个工具走的是 `panostitchkit/panostitchkit.hpp` 的那一份，而两份解析同一批
// 字节——留着两份就是留两个可以分叉的事实，而分叉那天是"同一个片段被两个工具读出
// 两种朝向"。
//
// 与退场之前的输出相比少了一节：**DNG（RAW 静态图）的元数据**。新架构里没有它的
// 对应件（那条路上只有视频），所以这里不装作有——需要它的那天要先在相机插件里把
// 那份解析迁进来，而不是让这个工具继续依赖旧库。
//
// 顶层的形状（`type` / `productSchema` / `clipHeader` / `timing` / `calibration`）
// 与之前一致：外面有按它读的脚本。

#include <cstdio>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>

#include "pano/cameras/dji/video_metadata.hpp"

namespace {

namespace dji = pano::cameras::dji;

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
                              << static_cast<unsigned>(character) << std::dec
                              << std::setfill(' ');
                } else {
                    std::cout << static_cast<char>(character);
                }
        }
    }
    std::cout << '"';
}

template <typename T>
void printOptional(const std::optional<T>& value) {
    if (value) {
        std::cout << *value;
    } else {
        // **缺字段与零不是一回事。** 0 度的温度、0 的 ITD 都是有效值，而把缺失
        // 打成 0 会让读它的脚本算出一个看起来精确的错数。
        std::cout << "null";
    }
}

void printQuaternion(const pano::Quaternion& value) {
    std::cout << "[" << value.x << ", " << value.y << ", " << value.z << ", "
              << value.w << "]";
}

void printLens(const dji::FactoryLensCalibration& lens,
               const char* indentation) {
    std::cout << indentation << "{\n"
              << indentation << "  \"imageSize\": [" << lens.imageWidth << ", "
              << lens.imageHeight << "],\n"
              << indentation << "  \"intrinsic\": {\"fx\": " << lens.fx
              << ", \"fy\": " << lens.fy << ", \"cx\": " << lens.cx
              << ", \"cy\": " << lens.cy << ", \"xi\": " << lens.xi << "},\n"
              << indentation << "  \"distortionCounts\": {\"radial\": "
              << static_cast<unsigned>(lens.radialCount)
              << ", \"tangential\": "
              << static_cast<unsigned>(lens.tangentialCount) << "},\n"
              << indentation << "  \"ypr\": [" << lens.yaw << ", " << lens.pitch
              << ", " << lens.roll << "],\n"
              << indentation << "  \"cameraExtrinsicXyzw\": ";
    printQuaternion(lens.cameraExtrinsic);
    std::cout << ",\n" << indentation << "  \"cameraImuExtrinsicXyzw\": ";
    printQuaternion(lens.cameraImuExtrinsic);
    std::cout << ",\n"
              << indentation << "  \"cameraImuCalibrationEnabled\": "
              << (lens.cameraImuCalibrationEnabled ? "true" : "false") << ",\n"
              << indentation << "  \"temperatureCompensation\": {\"enabled\": "
              << (lens.temperatureCompensationEnabled ? "true" : "false")
              << ", \"k\": " << lens.temperatureCompensationK << "}\n"
              << indentation << "}";
}

void printAttitude(const char* name, const std::optional<dji::TimedAttitude>& attitude) {
    std::cout << "    \"" << name << "\": ";
    if (!attitude) {
        std::cout << "null";
        return;
    }
    std::cout << "{\"timestamp\": " << attitude->timestamp
              << ", \"vsync\": " << attitude->vsync
              << ", \"offset\": " << attitude->offset
              << ", \"imuToWorld\": [";
    for (std::size_t index = 0; index < attitude->imuToWorld.size(); ++index) {
        if (index != 0U) std::cout << ", ";
        printQuaternion(attitude->imuToWorld[index]);
    }
    std::cout << "]}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "用法：pano-inspect <输入.osv>\n";
        return 2;
    }
    auto metadata = dji::readVideoMetadata(argv[1]);
    if (!metadata) {
        std::cerr << "读不出元数据：" << metadata.error().message() << "\n";
        return 1;
    }
    const dji::VideoMetadata& value = metadata.value();
    std::cout << std::setprecision(15);
    std::cout << "{\n  \"type\": \"djiVideoMetadata\",\n  \"productSchema\": ";
    printJsonString(value.productSchema);
    std::cout << ",\n  \"clipHeader\": {\n    \"protoFileName\": ";
    printJsonString(value.clip.protoFileName);
    std::cout << ",\n    \"libraryProtoVersion\": ";
    printJsonString(value.clip.libraryProtoVersion);
    std::cout << ",\n    \"productProtoVersion\": ";
    printJsonString(value.clip.productProtoVersion);
    std::cout << ",\n    \"productName\": ";
    printJsonString(value.clip.productName);
    std::cout << "\n  },\n  \"timing\": {\n    \"readoutTime\": ";
    printOptional(value.clip.readoutTime);
    std::cout << ",\n    \"sensorDirection\": ";
    printOptional(value.clip.sensorDirection);
    std::cout << ",\n    \"imuSamplingRate\": ";
    printOptional(value.clip.imuSamplingRate);
    std::cout << ",\n    \"sensorFrameRate\": ";
    printOptional(value.clip.sensorFrameRate);
    std::cout << ",\n    \"itdValue\": ";
    printOptional(value.clip.itdValue);
    // **wire 上的 ITD 与采样要用的 ITD 是两个值。** 部分机型进增稳前会按传感器
    // 高度改写它的符号与大小；两个都打出来，因为"用了哪一个"是一条真的会错的事。
    std::cout << ",\n    \"eisItdValue\": ";
    printOptional(value.eisItdValue);
    std::cout << ",\n    \"lroValue\": ";
    printOptional(value.clip.lroValue);
    std::cout << ",\n    \"sensorWidth\": ";
    printOptional(value.clip.sensorWidth);
    std::cout << ",\n    \"sensorHeight\": ";
    printOptional(value.clip.sensorHeight);
    std::cout << "\n  },\n  \"calibration\": ";
    if (value.calibration) {
        std::cout << "{\n    \"master\":\n";
        printLens(value.calibration->master, "    ");
        std::cout << ",\n    \"slave\":\n";
        printLens(value.calibration->slave, "    ");
        std::cout << ",\n    \"lensModel\": " << value.calibration->lensModel
                  << "\n  }";
    } else {
        std::cout << "null";
    }
    std::cout << ",\n  \"tracks\": {\"count\": " << value.trackCount
              << ", \"indices\": [";
    for (std::size_t index = 0; index < value.trackIndices.size(); ++index) {
        if (index != 0U) std::cout << ", ";
        std::cout << value.trackIndices[index];
    }
    std::cout << "]},\n  \"samples\": " << value.sampleCount
              << ",\n  \"frameCounts\": {\"imu\": " << value.imuFrames.size()
              << ", \"temperature\": " << value.temperatureFrames.size()
              << ", \"exposure\": " << value.exposureFrames.size() << "}";
    // 第一个 IMU 帧整份打出来：**一份样本比一个计数说明得多**——朝向、时间戳、
    // 曝光都在里面，而"解析对不对"通常一眼就看得见。
    if (!value.imuFrames.empty()) {
        const dji::ImuFrame& frame = value.imuFrames.front();
        std::cout << ",\n  \"firstImuFrame\": {\n    \"frameSequence\": "
                  << frame.frameSequence << ",\n    \"frameTimestamp\": "
                  << frame.frameTimestamp << ",\n    \"streamId\": "
                  << frame.streamId << ",\n    \"deviceTimestamp\": ";
        printOptional(frame.deviceTimestamp);
        std::cout << ",\n    \"deviceFrequency\": ";
        printOptional(frame.deviceFrequency);
        std::cout << ",\n    \"vsyncPosition\": ";
        printOptional(frame.vsyncPosition);
        std::cout << ",\n    \"sensorTemperature\": ";
        printOptional(frame.sensorTemperature);
        std::cout << ",\n";
        printAttitude("attitudeAfterFusion", frame.attitudeAfterFusion);
        std::cout << ",\n";
        printAttitude("multiCurrent", frame.multiCurrent);
        std::cout << "\n  }";
    }
    std::cout << "\n}\n";
    return 0;
}
