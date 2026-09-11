#pragma once

// 全景网格与 EIS 的 CPU 几何。
//
// 这些结构是**上传给 GPU 的 buffer 的内存镜像**，不是内部数据结构：顶点
// 是 float4、纹理坐标是连续 float2、索引是 uint32，布局和字段顺序都由
// GPU 侧的 ABI 决定。看起来多余的东西（重复的经度端点、跨行的退化索引、
// 只填一半的最后一行）都是 ABI 的一部分，整理掉会让上传的 buffer 与
// 着色器的预期错位。
//
// 标定用配方自己的 LensCalibration，而不是相机插件的类型：这里只需要
// 几何参数，机型语义在相机插件里已经转换过一次，不该再依赖回去。

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/eis_rotation.hpp"

namespace pano::recipes::studio1211 {

// 出厂标定里参与网格几何的那一部分。
//
// 相机插件解出的 FactoryLensCalibration 还带着遮挡轮廓、外参四元数等
// 与网格无关的字段；组合层把需要的搬过来即可。
struct LensCalibration {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double xi = 0.0;
    std::array<double, 10> radial{};
    std::uint8_t radialCount = 0;
    std::array<double, 2> tangential{};
    std::uint8_t tangentialCount = 0;
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    // 标定所用的图像尺寸。为 0 或 1 表示这份标定没有记录自己的分辨率，投影时
    // 退回源图尺寸——那等于"标定就是在这个分辨率上做的"。网格构造用不到这两项，
    // 全景 remap 的坐标缩放要用。
    std::uint16_t imageWidth = 0;
    std::uint16_t imageHeight = 0;
    std::int16_t calibrationTemperature = 0;
    double temperatureCompensationK = 0.0;
    // EIS 的全局校准会用到：10.2.0 按这个布尔决定是否采用相机-IMU 四元数，
    // 10.1.0 则按两颗镜头的标定温度是否 >=1 决定——同一个判断在两个机型上
    // 读的是**不同的字段**。
    bool cameraImuCalibrationEnabled = false;
    Quaternion cameraImuExtrinsic;
};

struct DualLensCalibration {
    LensCalibration master;
    LensCalibration slave;
};



// PanoRectPass/PanoSpherePass 上传到 Metal 的单个 float4 顶点。
struct PanoMeshVertex {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float w = 1.0F;
};

// 产品 CPU mesh 与 Metal vertex buffer 共用的连续 float2 纹理坐标。
struct PanoMeshTexCoord {
    float u = 0.0F;
    float v = 0.0F;
};

enum class PanoMeshPrimitive : std::int32_t {
    triangles = 0,
    triangleStrip = 1,
};

// initSphereWithCpuGrid/initRectWithCpuGrid 的可移植内存镜像。CPU sphere 会
// 填充 modelTexcoords，CPU rect 的该数组为空；initRectWithCSV 也复用此
// 几何容器并填入自己的模型 UV。索引均为产品使用的 uint32_t。
struct PanoCpuGrid {
    std::size_t width = 0;
    std::size_t height = 0;
    PanoMeshPrimitive primitive = PanoMeshPrimitive::triangles;
    std::vector<PanoMeshVertex> vertices;
    std::vector<PanoMeshTexCoord> modelTexcoords;
    std::vector<std::uint32_t> indices;
};

// DJI Studio 的 remap0.bin/remap1.bin 单项 ABI。磁盘格式固定为两个
// little-endian uint32_t，单位是 0.01 个源图像像素；它不是 float2。
struct PanoRemapEntry {
    std::uint32_t xCentipixel = 0;
    std::uint32_t yCentipixel = 0;
};

// 已解码的 W×H 行主序静态映射。磁盘首行直接放在 entries[0]；产品在构建
// rect 网格时才执行纵向翻转，解码阶段不能预先翻转。
struct PanoRemap {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<PanoRemapEntry> entries;
};

// PanoRectPass 的静态 remap 构建结果。geometry 保存 float4 顶点、可选的
// 模型 UV 和 triangle-strip 索引；camera_0/1_texcoords 分别对应传入的
// remap0/remap1，名称不猜测上层当前交换过的 master/slave 语义。
struct PanoRemapRectGrid {
    PanoCpuGrid geometry;
    std::vector<PanoMeshTexCoord> camera0Texcoords;
    std::vector<PanoMeshTexCoord> camera1Texcoords;
};

// PanoSpherePass 的静态 CSV 构建结果。字段顺序对应产品的 vertices、
// texCoords00、texCoords01、texCoords02 与 indices 五份 CPU 数组。
struct PanoRemapSphereGrid {
    PanoCpuGrid geometry;
    std::vector<PanoMeshTexCoord> camera0Texcoords;
    std::vector<PanoMeshTexCoord> camera1Texcoords;
};

// initRectWithCSV 从 PanoContext 读取的三个额外字段。remap 自身的宽高对应
// PanoContext+0x64/+0x68；sourceWidth/sourceHeight 对应 +0x6c/+0x70，
// sampleStep 对应 +0x88。
struct PanoRectCsvOptions {
    std::size_t sourceWidth = 3840;
    std::size_t sourceHeight = 3840;
    std::size_t sampleStep = 1;
};

// PanoRectPass fragment buffer 0 的 8 字节内存镜像。build 26798 先写原始
// 纹理高度，再按高度查询固定 padding 表；两个字段都按 Metal int 传入。
struct PanoRectPaddingParams {
    std::int32_t textureHeight = 0;
    std::int32_t padding = 0;
};

// 复现 DJI Studio 1.1.45 build 26798 的 paddingDict 查询。正式表包含
// 1472/1920/2880/2976/3840/5632/5984，当前七项的值均为 0；未知高度在
// Objective-C 中经 nil.intValue 同样得到 0。保留显式 API，避免把该 ABI
// 错写成由调用方任意指定的裁边量。
PanoRectPaddingParams buildPanoRectPaddingParams(
    std::int32_t textureHeight) noexcept;

// CreateLegacyPanoContext 最终写入的两个路径字符串。缺省值是资源目录内的
// 相对文件名；非空 override 按调用方原值保留，也可以是绝对路径。mask00 对应
// context +0x118，正式消费者把它加载为 inward；mask01 对应 +0x120/outward。
// 本结构只描述路径选择，不表示已经解码、缩放或上传 Metal 纹理。
struct PanoRectMaskFilenames {
    std::string mask00Inward;
    std::string mask01Outward;
};

// 复现 build 26798 的缺省文件名选择。两个非空 override 分别独立优先；
// 空字符串按产品回退。未知产品与 10.1.0 同走 101 fisheye 缺省分支。
PanoRectMaskFilenames resolvePanoRectMaskFilenames1145(
    const std::string& productVersion,
    const std::string& mask00Override = {},
    const std::string& mask01Override = {});

// initSphereWithCSV/initSphereWithCSV2 从 PanoContext 读取的字段。
// sourceWidth/sourceHeight/sampleStep 分别对应 +0x6c/+0x70/+0x88；
// context8cNonzero 对应 +0x8c 是否非零，非零时经度整体增加 pi/2。
struct PanoSphereCsvOptions {
    std::size_t sourceWidth = 3840;
    std::size_t sourceHeight = 3840;
    std::size_t sampleStep = 1;
    float radius = 1.0F;
    bool context8cNonzero = false;
};

// 按 DJI Studio 1.1.45 的固定 little-endian ABI 解码内存或文件。字节数
// 必须精确等于 width*height*8；函数会在分配前检查 32 位尺寸与乘法溢出。
Result<PanoRemap> decodePanoRemapLittleEndian(
    const std::vector<std::uint8_t>& bytes,
    std::size_t width,
    std::size_t height);
Result<PanoRemap> loadPanoRemapLittleEndian(
    const std::string& path,
    std::size_t width,
    std::size_t height);

// 复现 initRectWithGridInt：输入行按 (H-1-y)*W+x 读取，两分量均按
// raw/(3840*100) 归一化。该路径的 rect 顶点 y 从 -1 增长到 +1，不能复用
// initRectWithCpuGrid 中 y 从 +1 降到 -1 的顶点数组。
Result<PanoRemapRectGrid> buildPanoRectGridInt(
    const PanoRemap& remap0,
    const PanoRemap& remap1);

// 复现 initRectWithCSV：以 sampleStep 对 W×H remap 下采样，输出尺寸为
// ceil(W/step)×ceil(H/step)，并按 100*(source_dimension-1) 归一化 UV。
// sampleStep>1 时两眼的纵向端点选择不同，函数保留产品的该差异。
Result<PanoRemapRectGrid> buildPanoRectCsvGrid(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoRectCsvOptions& options = {});

// 复现 build 26798 当前由 rect.mesh 与 sphere.mesh 调用的
// initSphereWithCSV。令 C=ceil(W/sampleStep)、R=ceil(H/sampleStep)：
// 产品会生成 (C+1)*(R+1) 个顶点，并保留最后一行及跨行索引等异常布局；
// 这些看似多余的数据是 ABI 的一部分，不能整理成普通球面网格。
Result<PanoRemapSphereGrid> buildPanoSphereCsvGrid(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoSphereCsvOptions& options = {});

// 复现同一二进制内无直接调用交叉引用的 initSphereWithCSV2 遗留导出。
// 它同样分配 (C+1)*(R+1) 个顶点，却只填前 R 行，并以 C 为索引行跨度、
// 保留重复退化索引；该函数只用于版本审计，不表示 build 26798 会选择 CSV2。
Result<PanoRemapSphereGrid> buildPanoSphereCsv2Grid(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoSphereCsvOptions& options = {});

// 复现 PanoSpherePass 的 initSphereWithCpuGrid。网格包含经度重复端点，
// 每个格子生成两个三角形；scale 在正式 EIS sphere 路径中为 1。
Result<PanoCpuGrid> buildPanoSphereCpuGrid(
    std::size_t width,
    std::size_t height,
    float scale = 1.0F);

// 复现 PanoRectPass 的 initRectWithCpuGrid。顶点覆盖 [-1,1]×[1,-1]，
// 索引采用逐行 triangle strip，并在相邻行之间插入两个退化索引。
Result<PanoCpuGrid> buildPanoRectCpuGrid(
    std::size_t width,
    std::size_t height);

// EisBase 构造器保存的全局相机模型数值。build 26798 的正式全景 CPU mesh
// 只观察到 5 与 8；其他值不能用普通 f-theta 路径猜测性代替。
enum class EisCameraLensType : std::int32_t {
    unifiedCentral5 = 5,
    fTheta8 = 8,
};

// computeMeshData 按值接收的 Intrinsic 语义镜像。radial 在 type 8 必须至少
// 有五项，tangential 在两种模型中都必须至少有两项。
struct EisCameraIntrinsic {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::vector<double> radial;
    std::vector<double> tangential;

    // type 5 使用 xi 和 skew；type 8 忽略二者。
    double xi = 0.0;
    double skew = 0.0;

    float calibrationTemperature = 0.0F;
    float temperatureCompensationK = 0.0F;
    // 至少两项时优先使用 1 + dt*k[0] + dt^2*k[1]。
    std::vector<float> temperatureCompensationK1;
};

// computeMeshData 直接按行读取的 double 3×3 extrinsic。它与 math.hpp 的
// 列主序 Mat3 不共享裸存储，避免调用方无意中转置产品矩阵。
struct EisExtrinsicMatrix3 {
    std::array<double, 9> rowMajor{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};
};

// 一颗相机生成 CPU texture-coordinate buffer 所需的数据。rotationIndices
// 为空时按产品静态路径全部取 0；rotations 为空时使用一张单位矩阵。
// effectiveSensorTemperature 必须已经完成产品上层的缺失值回退/跨帧平滑。
struct EisCpuCameraParameters {
    EisCameraIntrinsic intrinsic;
    EisExtrinsicMatrix3 extrinsic;
    std::vector<std::int32_t> rotationIndices;
    std::vector<EisMatrix4> rotations;
    float effectiveSensorTemperature = 0.0F;
};

struct EisDualCameraParameters {
    EisCpuCameraParameters master;
    EisCpuCameraParameters slave;
};

// 把 DNG/OSV innate 标定转换为 computeMeshData 所需的公开结构，避免工具层
// 重复猜测私有 ABI。radial/tangential 只复制 count 指定的前缀；extrinsic
// 使用 djiExtrinsicRotation(pitch,yaw,roll) 并显式转存为行主序。OQ101 标定
// 没有二项式 k1 数组，因此保持 temperatureCompensationK1 为空，并使用
// scalar temperatureCompensationK；初始有效温度取 calibrationTemperature。
Result<EisCpuCameraParameters> makeEisCpuCameraParameters(
    const LensCalibration& calibration);

// 按 PanoramaCalibration 的 master/slave 顺序转换两颗相机。
Result<EisDualCameraParameters> makeEisDualCameraParameters(
    const DualLensCalibration& calibration);

// EisGetCpuMeshForPanoCamera* 公开 ABI 中 8 字节 SensorTemperature 的语义。
struct EisSensorTemperature {
    bool valid = false;
    float value = 0.0F;
};

// 产品构造器把上一温度初始化为各相机的标定温度；随后 master/slave 独立
// 保存滤波值。DirectionLock 最近帧号不属于该状态，由逐帧输入显式提供。
struct EisCpuTemperatureState {
    bool initialized = false;
    float previousMaster = 0.0F;
    float previousSlave = 0.0F;
};

struct EisCpuTemperatureFrame {
    std::int32_t frameIndex = 0;
    std::int64_t directionLockLastFrameIndex = 0;
    // EisBase+0xd99 是两颗 intrinsic 的 tempCompenEnable 逻辑与；为 false
    // 时两颗相机都回退到各自标定温度。
    bool bothTemperatureCompensationEnabled = false;
    EisSensorTemperature master;
    EisSensorTemperature slave;
};

struct EisDualCameraEffectiveTemperature {
    float master = 0.0F;
    float slave = 0.0F;
};

// 清空跨帧滤波，并按 EisBase 构造器行为写入两颗相机的标定温度。
void resetEisCpuTemperatureState(
    EisCpuTemperatureState& state,
    const EisCameraIntrinsic& master,
    const EisCameraIntrinsic& slave) noexcept;

// 复现公开 CPU mesh 方法进入 computeMeshData 前的温度选择。有效外部温度
// 只拒绝 < -100；产品不会额外拒绝 NaN。非零帧且距离 DirectionLock 最近帧
// 不超过 29 时执行 fma(input,0.8,previous*0x1.9999999999998p-3)，否则直接
// 采用输入；这里的 previous 权重不是最近的 double 0.2。
EisDualCameraEffectiveTemperature updateEisCpuTemperatures(
    EisCpuTemperatureState& state,
    const EisCameraIntrinsic& masterIntrinsic,
    const EisCameraIntrinsic& slaveIntrinsic,
    const EisCpuTemperatureFrame& frame) noexcept;

struct EisCpuMeshOptions {
    std::size_t gridWidth = 0;
    std::size_t gridHeight = 0;
    std::size_t sensorWidth = 0;
    std::size_t sensorHeight = 0;
    EisCameraLensType cameraLensType =
        EisCameraLensType::fTheta8;

    // EisBase+0x704 的 LensType。0 使用标准经纬射线；1/2/3 使用 build
    // 26798 主程序 __TEXT,__const 中已锁定的 121 项角度表。
    std::int32_t panoLensType = 0;
};

constexpr std::size_t kEisLensThetaSampleCount = 121U;

// DJI Studio 1.1.45 build 26798 的四张 0x1e4 字节 float 表。common 是
// 0..120 度输入轴；其余三张是 LensType 1/2/3 的输出轴。返回值只读且在
// 进程生命周期内稳定，便于调用方做版本指纹与数值审计。
struct EisLensThetaTables1145 {
    std::array<float, kEisLensThetaSampleCount> common;
    std::array<float, kEisLensThetaSampleCount> lensType1;
    std::array<float, kEisLensThetaSampleCount> lensType2;
    std::array<float, kEisLensThetaSampleCount> lensType3;
};

const EisLensThetaTables1145& eisLensThetaTables1145() noexcept;

// LensType=0 时 master/slave 都是标准经纬射线；1/2/3 时复现
// EisBase::initPart0 的两套 findThetaOut 变换，slave 使用 atan2(r,-y)，
// master 使用 atan2(r,+y)。
struct EisDualCameraPanoRays {
    std::vector<PanoMeshVertex> master;
    std::vector<PanoMeshVertex> slave;
};

Result<EisDualCameraPanoRays> buildEisDualCameraPanoRays(
    std::size_t width,
    std::size_t height,
    std::int32_t panoLensType);

struct EisDualCameraCpuMesh {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<PanoMeshTexCoord> master;
    std::vector<PanoMeshTexCoord> slave;
    std::size_t masterRowBegin = 0;
    std::size_t masterRowEnd = 0;
    std::size_t slaveRowBegin = 0;
    std::size_t slaveRowEnd = 0;
};

// 复现 EisBase::initPart0 在 LensType=0 时的 W×H 个 float4 射线。这里使用
// 网格端点 x/(W-1)、y/(H-1)，不是输出像素中心。
Result<std::vector<PanoMeshVertex>> buildEisStandardPanoRays(
    std::size_t width,
    std::size_t height);

// 复现 getCpuMeshForPanoCameraMaster/Slave 的 computeMeshData 核心：slave
// 写 [0,trunc(0.65H))，master 写 [trunc(0.35H),H)，其余坐标保持 (0,0)。
// 输出已经按产品除以 sensorWidth-1/sensorHeight-1，可直接上传为 float2。
// 两个整数分母会先按 scvtf 收窄到 float，再提升为 double 参与除法。
Result<EisDualCameraCpuMesh> buildEisDualCameraCpuMesh(
    const EisCpuMeshOptions& options,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave);

// Pano rolling 路径把上一轮 W×H projected UV 的 v 映射到切片旋转表。该路径
// 与 CameraModel::derollingMapHex 的连续相位四元数 API 不同，不能混用。
struct EisPanoRollingIndexOptions {
    std::size_t sourceHeight = 1920;
    std::int32_t sliceOffset = 240;
    std::size_t sliceCount = 2400;
};

// 精确执行 clamp(trunc(fmaf(v,float(sourceHeight-1),float(offset))),
// 0,sliceCount-1)。输入必须是上一轮 computeMeshData 的完整 W×H float2；
// 即使相机活动行只覆盖 65%，产品也为全部网格点生成索引。按 AArch64 fcvtzs
// 语义，NaN 映射为 0，正负无穷经饱和与 clamp 后映射为末项/0。
Result<std::vector<std::int32_t>> buildEisPanoRollingRotationIndices(
    const std::vector<PanoMeshTexCoord>& projectedUv,
    const EisPanoRollingIndexOptions& options = {});

// 从一次静态 computeMeshData 的结果开始，复现 Pano rolling 的 1 轮或 3 轮
// 整数索引迭代。master/slave.rotations 必须各有 sliceCount 张矩阵；传入的
// rotationIndices 会被上一轮 UV 重建。该低级函数不保存 level-2 cache；需要
// 完整分派时应调用下方有状态入口，不能传 iterationCount=0 冒充 level 2。
Result<EisDualCameraCpuMesh> refineEisPanoRollingCpuMesh(
    const EisCpuMeshOptions& meshOptions,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave,
    const EisDualCameraCpuMesh& staticMesh,
    std::size_t iterationCount,
    const EisPanoRollingIndexOptions& indexOptions = {});

// EisBase::DeRollingLevel 的实际分派结果。DJI Studio 1.1.45 只把请求值 1
// 与 2 作为独立分支；请求值 0、3 及其他未知值都会进入三轮分支。
enum class EisPanoRollingLevel : std::int32_t {
    oneIteration = 1,
    staticCache = 2,
    threeIterations = 3,
};

// 复现 EisBase 两颗相机各自的 level-2 指针。产品没有 frame、温度、请求
// level 或元数据 cache key，也没有运行期失效逻辑；缓存只受 EisBase 实例
// 生命周期约束。Portable API 的 state 因而必须跟随同一条视频/EIS 实例复用，
// seek 不应自动清空；重建 EisBase 的等价时机才调用 reset。
struct EisPanoRollingCpuMeshState {
    bool masterStaticCached = false;
    bool slaveStaticCached = false;
    EisDualCameraCpuMesh level2StaticMesh;
};

// VideoMode=4 无条件强制 level 2；其他 VideoMode 下，请求 1/2 原样保留，
// 其余请求值统一归一为 level 3。该 VideoMode 是 EisBase+0x8b4，不是
// VideoResource。
EisPanoRollingLevel resolveEisPanoRollingLevel(
    std::int32_t requestedLevel,
    std::int32_t videoMode) noexcept;

// 清空 master/slave 两份 level-2 静态缓存，等价于销毁并重建 EisBase。
void resetEisPanoRollingCpuMeshState(
    EisPanoRollingCpuMeshState& state) noexcept;

// 复现正式 Pano rolling 入口的完整 level 分派：
//
// - level 1：每帧从静态 mesh 开始执行一轮整数索引迭代；
// - level 2：两颗相机分别在首次命中时捕获静态 mesh，之后只复制缓存；
// - level 3：每帧从静态 mesh 开始执行三轮整数索引迭代。
//
// level-2 cache 命中后会像产品一样忽略本次 master/slave 的旋转、温度和
// intrinsic 等逐帧输入；它也不会因请求切到 level 1/3 而失效。mesh 几何与
// 固定标定属于 EisBase 实例配置，调用方若要更换它们必须先 reset state。
Result<EisDualCameraCpuMesh> updateEisPanoRollingCpuMesh(
    EisPanoRollingCpuMeshState& state,
    const EisCpuMeshOptions& meshOptions,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave,
    std::int32_t requestedLevel,
    std::int32_t videoMode,
    const EisPanoRollingIndexOptions& indexOptions = {});

}  // namespace pano::recipes::studio1211
