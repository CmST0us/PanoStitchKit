#pragma once

// DJI OQ 系列的相机 profile。
//
// 这是机型语义的**唯一**转换点。旧主链里有 24 处
// `product_schema == "oq102" ? ... : ...`，散布在投影、rolling、遮罩与温度
// 补偿各处；那正是架构文档禁止的"机型特例渗入算法"。这里把它们收敛成
// profile 输出的数据：下游只看到 CameraRig 与一个明确的投影顺序，再也不
// 需要问"这是不是 oq102"。
//
// 本模块只依赖 PanoContracts。它不解析容器、不读文件，也不引入旧 SDK 类型。

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pano/contracts/camera.hpp"
#include "pano/core/math.hpp"

namespace pano::cameras::dji {

// 已知机型。字符串在这里解析一次，之后领域里不再出现机型名。
enum class ProductModel {
    // 产品版本 10.1.0。
    oq101,
    // 产品版本 10.2.0。
    oq102,
};

std::string_view describe(ProductModel model) noexcept;

// CameraID 按 **OSV 流序**固定分配，与机型无关：
// 流 0 是旧公共 API 里名为 slave 的槽位，流 1 是 master 槽位。
// 这两个名字在旧接口里只是槽位标签，不表达几何角色——用它们的先后顺序
// 传参正是错位的来源。
inline constexpr CameraID kStream0{1};
inline constexpr CameraID kStream1{2};

// 建立 rig 所需的事实。中立结构：不引用任何旧 SDK 类型，因此这个插件
// 不依赖迁移期的旧库。
struct LensCalibrationInput {
    double principalPointX = 0.0;
    double principalPointY = 0.0;
    double focalLengthX = 0.0;
    double focalLengthY = 0.0;
    std::vector<double> radial;
    std::vector<double> tangential;
    // 统一模型的镜面参数与传感器 skew。出厂标定会给出它们。
    double xi = 0.0;
    double skew = 0.0;
    std::uint32_t imageWidth = 0;
    std::uint32_t imageHeight = 0;
    // 相机相对 rig 的外参。
    Quaternion cameraExtrinsic = Quaternion::identity();
    // 相机相对 IMU 的外参。
    Quaternion cameraImuExtrinsic = Quaternion::identity();
    bool cameraImuCalibrationEnabled = false;
};

struct RigInput {
    std::string productSchema;
    std::string productName;
    // 解析器已按 Studio 的 InnateMeta 顺序给出；wire 上 PanoDewarpParams
    // 的字段 1、2 分别是 native_refine_slave 与 native_refine_master，
    // 换序已在解析时完成。
    //
    // 已知限制：PanoDewarpParams 实际带有 24 组标定——除 native_refine 外
    // 还有镜头保护镜（lens_guards）、水下/水上（water_proof_*）以及若干
    // 按对焦距离细分的 native_refine_far_* 变体。当前只取 native_refine，
    // 因此镜头保护镜与水下配置尚不能表达。这是范围限制，不是默认值：
    // 需要它们时要扩展本结构，而不是把 native_refine 当成通用近似。
    LensCalibrationInput stream0;
    LensCalibrationInput stream1;
    // 整帧读出耗时，单位由 readoutTimescale 决定。
    std::optional<std::uint64_t> readoutTime;
    std::int32_t readoutTimescale = 1000000;
    // 传感器读出方向的原始编码，取值见 dvtm_library.proto 的
    // SensorReadDirection.SenorReadDirectionType（0..7 的角点+扫描轴组合）。
    //
    // 注意：DNG 的 XMP `drone-dji:SensorDirection` 是**另一套编码**
    //（旧实现按正负号判断反向扫描）。两者不能共用同一个解码器。
    std::optional<std::int32_t> sensorDirection;
    std::optional<std::uint32_t> imuSamplingRate;
    std::optional<float> sensorFrameRate;
    std::uint64_t frameCount = 0;
};

// profile 的输出。机型差异全部体现在这里的数据上，不再是下游的条件分支。
struct ResolvedProfile {
    ProductModel model;
    CaptureDescriptor capture;
    CameraRig rig;
    // 投影阶段消费相机的顺序。
    //
    // 依据旧主链的注释：「公共输入槽位保持 OSV 流序。产品 10.1.0 在原生
    // 渲染边界交换两路，10.2.0 不交换。」因此 oq102 是 {stream0, stream1}，
    // oq101 是 {stream1, stream0}。这条差异到此为止。
    std::vector<CameraID> projectionOrder;
    // IMU 采样所在的时间轴。缺失时不臆造默认值。
    std::optional<MediaTime> imuSampleInterval;
    // 原始标定按流序保留，供需要完整系数的配方使用。
    LensCalibrationInput stream0Calibration;
    LensCalibrationInput stream1Calibration;

    const LensCalibrationInput* calibrationFor(CameraID camera) const noexcept;
};

// 从机型字符串解析。未知机型明确失败，不猜测。
Result<ProductModel> parseProductModel(std::string_view schema,
                                       std::string_view productName);

// 解析一次机型语义，产出与机型无关的 rig。
Result<ResolvedProfile> resolveProfile(const RigInput& input, ClipID clip);

}  // namespace pano::cameras::dji
