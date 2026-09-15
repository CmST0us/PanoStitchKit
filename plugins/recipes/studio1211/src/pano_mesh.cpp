// 全景网格与 EIS 的 CPU 几何。
//
// 本文件是 DJI Studio 1.1.45 build 26798 的逐位复刻，包括三张按位模式抄下
// 的角度表和一批"看起来多余但属于 ABI"的布局。因此实现按机械变换搬运，
// 原有逐处说明"为什么不能整理"的注释全部保留——逐行重打这样的代码只会
// 引入转写错误。
//
// 行并行来自 host provider：网格生成逐行独立，并行与串行逐位相同。

#include "pano/recipes/studio1211/pano_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

#include "pano/platforms/host/parallel_for.hpp"

namespace pano::recipes::studio1211 {
using platforms::host::parallelForRows;
}

namespace pano::recipes::studio1211 {
namespace {

constexpr float kPiFloat = 3.1415927410125732421875F;
constexpr float kNegativeHalfPiFloat = -1.57079637050628662109375F;
constexpr double kPi = 3.14159265358979323846264338327950288;
// build 26798 的常量池不是最近的 double 0.2，而是低两个 ULP 的该位模式。
constexpr double kPreviousTemperatureWeight = 0x1.9999999999998p-3;
constexpr double kRemapReferenceDimension = 3840.0;
constexpr double kRemapCentipixelScale = 100.0;

// 以下三张表直接按 little-endian binary32 位模式抄自 build 26798 arm64
// __TEXT,__const；用位模式而不是十进制字面量，避免编译器重新舍入。
// LensType 1：arm64 切片偏移 0x344d418，SHA-256
// 9fad21f1bd68f232fe3c5daadfa49d90e17230273d35469136bdfa21e61a636d。
constexpr std::array<std::uint32_t, kEisLensThetaSampleCount>
    kLensType1Bits{{
        0x00000000U, 0x3f8312faU, 0x400311efU, 0x4044984fU,
        0x40830dccU, 0x40a3cd69U, 0x40c48a83U, 0x40e544a9U,
        0x4102fdb7U, 0x41135737U, 0x4123aea7U, 0x413403ddU,
        0x414456b5U, 0x4154a70eU, 0x4164f4ceU, 0x41753fdfU,
        0x4182c418U, 0x418ae6daU, 0x41930832U, 0x419b281fU,
        0x41a346a1U, 0x41ab63baU, 0x41b37f70U, 0x41bb99c9U,
        0x41c3b2cbU, 0x41cbca80U, 0x41d3e0f3U, 0x41dbf62fU,
        0x41e40a40U, 0x41ec1d34U, 0x41f42f19U, 0x41fc3ffcU,
        0x420227f6U, 0x42062f7eU, 0x420a369bU, 0x420e3d56U,
        0x421243b8U, 0x421649c7U, 0x421a4f8cU, 0x421e550fU,
        0x42225a58U, 0x42265f6eU, 0x422a645aU, 0x422e6923U,
        0x42326dd1U, 0x4236726bU, 0x423a76faU, 0x423e7b85U,
        0x42428014U, 0x424684afU, 0x424a895dU, 0x424e8e22U,
        0x42529326U, 0x425699a7U, 0x425a9d57U, 0x425ea2feU,
        0x4262a8bbU, 0x4266aed1U, 0x426ab537U, 0x426ebbfaU,
        0x4272c322U, 0x4276cab9U, 0x427ad2c7U, 0x427edb55U,
        0x42817237U, 0x4283770dU, 0x42857c32U, 0x428781abU,
        0x4289877dU, 0x428b8dadU, 0x428d9441U, 0x428f9b3fU,
        0x4291a2abU, 0x4293aa8cU, 0x4295b2e7U, 0x4297bbc3U,
        0x4299c526U, 0x429bcf16U, 0x429dd999U, 0x429fe4b6U,
        0x42a1f074U, 0x42a3fcdaU, 0x42a609eeU, 0x42a817b8U,
        0x42aa263fU, 0x42ac358bU, 0x42ae45a3U, 0x42b05691U,
        0x42b26859U, 0x42b47b0bU, 0x42b68e97U, 0x42b8a35cU,
        0x42bab712U, 0x42bccf39U, 0x42bee720U, 0x42c0ffe5U,
        0x42c319d6U, 0x42c53553U, 0x42c7501cU, 0x42ca0000U,
        0x42cc0000U, 0x42ce0000U, 0x42d00000U, 0x42d20000U,
        0x42d40000U, 0x42d60000U, 0x42d80000U, 0x42da0000U,
        0x42dc0000U, 0x42de0000U, 0x42e00000U, 0x42e20000U,
        0x42e40000U, 0x42e60000U, 0x42e80000U, 0x42ea0000U,
        0x42ec0000U, 0x42ee0000U, 0x42f00000U, 0x42f20000U,
        0x42f40000U,
    }};

// LensType 2：arm64 切片偏移 0x344d5fc，SHA-256
// c3ba159233ca24f34603467716f6a8d67c712aebd2e30000518c883bd5239dc8。
constexpr std::array<std::uint32_t, kEisLensThetaSampleCount>
    kLensType2Bits{{
        0x00000000U, 0x3f9cca4bU, 0x401cabddU, 0x406ab670U,
        0x409c344bU, 0x40c2d3feU, 0x40e92e68U, 0x41079c82U,
        0x411a756aU, 0x412d1e31U, 0x413f93ddU, 0x4151d431U,
        0x4163dd98U, 0x4175af1bU, 0x4183a427U, 0x418c549cU,
        0x4194e923U, 0x419d621dU, 0x41a5c00cU, 0x41ae038cU,
        0x41b62d4eU, 0x41be3e11U, 0x41c6369fU, 0x41ce17c8U,
        0x41d5e25fU, 0x41dd9738U, 0x41e53724U, 0x41ecc2f3U,
        0x41f43b6dU, 0x41fba157U, 0x42017ab8U, 0x42051c37U,
        0x4208b581U, 0x420c46eaU, 0x420fd0c4U, 0x4213535aU,
        0x4216cef7U, 0x421a43e1U, 0x421db259U, 0x42211a9fU,
        0x42247cefU, 0x4227d980U, 0x422b308aU, 0x422e823eU,
        0x4231cecdU, 0x42351663U, 0x4238592cU, 0x423b9751U,
        0x423ed0f6U, 0x42420641U, 0x42453753U, 0x4248644cU,
        0x424b8d4bU, 0x424eb26bU, 0x4251d3c7U, 0x4254f178U,
        0x42580b96U, 0x425b2236U, 0x425e356dU, 0x4261454eU,
        0x426451ebU, 0x42675b54U, 0x426a6199U, 0x426d64c8U,
        0x427064edU, 0x42736215U, 0x42765c4bU, 0x42795397U,
        0x427c4803U, 0x427f3996U, 0x4281142bU, 0x42828a25U,
        0x4283febbU, 0x428571efU, 0x4286e3c2U, 0x42885435U,
        0x4289c347U, 0x428b30faU, 0x428c9d4cU, 0x428e083cU,
        0x428f71c8U, 0x4290d9efU, 0x429240acU, 0x4293a5feU,
        0x429509dfU, 0x42966c4dU, 0x4297cd41U, 0x42992cb7U,
        0x429a8aa8U, 0x429be70eU, 0x429d41e1U, 0x429e9b1aU,
        0x429ff2afU, 0x42a14899U, 0x42a29cccU, 0x42a3ef40U,
        0x42a53fe7U, 0x42a68eb8U, 0x42a7dba5U, 0x42a926a1U,
        0x42aa6f9fU, 0x42abb68fU, 0x42acfb62U, 0x42ae3e09U,
        0x42af7e71U, 0x42b0bc8aU, 0x42b1f842U, 0x42b33184U,
        0x42b4683cU, 0x42b59c57U, 0x42b6cdbeU, 0x42b80000U,
        0x42ba0000U, 0x42bc0000U, 0x42be0000U, 0x42c00000U,
        0x42c20000U, 0x42c40000U, 0x42c60000U, 0x42c80000U,
        0x42ca0000U,
    }};

// LensType 3：arm64 切片偏移 0x344d9c4，SHA-256
// e04f7ee9c24898b92bad21e1ffbf44a7acf2e3408e2d1532c5ffbeab34ddee99。
constexpr std::array<std::uint32_t, kEisLensThetaSampleCount>
    kLensType3Bits{{
        0x00000000U, 0x3f8c5b79U, 0x400c546eU, 0x40526d1aU,
        0x408c3878U, 0x40af2cacU, 0x40d20fffU, 0x40f4df74U,
        0x410bcc20U, 0x411d1be6U, 0x412e5de0U, 0x413f90fdU,
        0x4150b44dU, 0x4161c6feU, 0x4172c85dU, 0x4181dbeaU,
        0x418a4a75U, 0x4192afa1U, 0x419b0b4bU, 0x41a35d5bU,
        0x41aba5c5U, 0x41b3e487U, 0x41bc19a8U, 0x41c44534U,
        0x41cc6741U, 0x41d47fe8U, 0x41dc8f4bU, 0x41e4958cU,
        0x41ec92d4U, 0x41f4874cU, 0x41fc7323U, 0x42022b44U,
        0x420618d5U, 0x420a025dU, 0x420de7f7U, 0x4211c9baU,
        0x4215a7c2U, 0x42198226U, 0x421d5901U, 0x42212c6cU,
        0x4224fc7fU, 0x4228c953U, 0x422c9301U, 0x423059a1U,
        0x42341d4aU, 0x4237de13U, 0x423b9c14U, 0x423f5763U,
        0x42431017U, 0x4246c644U, 0x424a7a00U, 0x424e2b62U,
        0x4251da7cU, 0x42558764U, 0x4259322dU, 0x425cdaecU,
        0x426081b4U, 0x42642697U, 0x4267c9aaU, 0x426b6afdU,
        0x426f0aa5U, 0x4272a8b1U, 0x42764535U, 0x4279e042U,
        0x427d79e7U, 0x4280891cU, 0x428254a1U, 0x42841f8bU,
        0x4285e9e2U, 0x4287b3aeU, 0x42897cf6U, 0x428b45c1U,
        0x428d0e15U, 0x428ed5fbU, 0x42909d77U, 0x42926490U,
        0x42942b4bU, 0x4295f1afU, 0x4297b7c0U, 0x42997d82U,
        0x429b42faU, 0x429d082bU, 0x429ecd19U, 0x42a091c7U,
        0x42a25636U, 0x42a41a69U, 0x42a5de60U, 0x42a7a21dU,
        0x42a9659fU, 0x42ab28e6U, 0x42acebefU, 0x42aeaebaU,
        0x42b07143U, 0x42b23388U, 0x42b3f583U, 0x42b5b730U,
        0x42b77889U, 0x42b93988U, 0x42bafa26U, 0x42bcba5aU,
        0x42be7b25U, 0x42c00000U, 0x42c20000U, 0x42c40000U,
        0x42c60000U, 0x42c80000U, 0x42ca0000U, 0x42cc0000U,
        0x42ce0000U, 0x42d00000U, 0x42d20000U, 0x42d40000U,
        0x42d60000U, 0x42d80000U, 0x42da0000U, 0x42dc0000U,
        0x42de0000U, 0x42e00000U, 0x42e20000U, 0x42e40000U,
        0x42e60000U,
    }};

float floatFromBits(std::uint32_t bits) noexcept {
    float value = 0.0F;
    static_assert(sizeof(value) == sizeof(bits), "float 必须是 binary32");
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::array<float, kEisLensThetaSampleCount> floatsFromBits(
    const std::array<std::uint32_t, kEisLensThetaSampleCount>& bits) {
    std::array<float, kEisLensThetaSampleCount> values{};
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = floatFromBits(bits[index]);
    }
    return values;
}

EisLensThetaTables1145 makeEisLensThetaTables1145() {
    EisLensThetaTables1145 tables{};
    // common 位于 arm64 切片偏移 0x344d7e0，SHA-256 为
    // bd6027cadbd48769ed300eeb688835f75fa48e813cda22a36a790e699b0d5a05。
    // 0..120 均可由整数无损表示为 binary32，逐项生成与原始 484 字节一致。
    for (std::size_t index = 0; index < tables.common.size(); ++index) {
        tables.common[index] = static_cast<float>(index);
    }
    tables.lensType1 = floatsFromBits(kLensType1Bits);
    tables.lensType2 = floatsFromBits(kLensType2Bits);
    tables.lensType3 = floatsFromBits(kLensType3Bits);
    return tables;
}

Result<std::size_t> checkedRemapCount(std::size_t width,
                                      std::size_t height,
                                      bool require_mesh) {
    const std::size_t minimum = require_mesh ? 2U : 1U;
    if (width < minimum || height < minimum) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            require_mesh
                ? "DJI remap 网格宽高必须都不小于 2"
                : "DJI remap 文件宽高必须都不小于 1");
    }
    const std::size_t i32_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (width > i32_max || height > i32_max ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI remap 尺寸超出产品 32 位索引或发生乘法溢出");
    }
    const std::size_t count = width * height;
    if (count > std::numeric_limits<std::size_t>::max() / 8U) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI remap 字节数发生乘法溢出");
    }
    return count;
}

Status validateRemapPair(const PanoRemap& remap0,
                         const PanoRemap& remap1) {
    auto count = checkedRemapCount(remap0.width, remap0.height, true);
    if (!count) {
        return std::move(count).error();
    }
    if (remap1.width != remap0.width ||
        remap1.height != remap0.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "两份 DJI remap 的宽高不一致");
    }
    if (remap0.entries.size() != count.value() ||
        remap1.entries.size() != count.value()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "DJI remap 的项目数量与声明宽高不一致");
    }
    if (count.value() - 1U > static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI remap 网格顶点索引超出 uint32_t");
    }
    return success();
}

Result<std::size_t> checkedRectStripIndexCount(std::size_t width,
                                               std::size_t height) {
    const std::size_t strips = height - 1U;
    const std::size_t joins = strips - 1U;
    const std::size_t maximum =
        std::numeric_limits<std::size_t>::max();
    if (strips > maximum / 2U || joins > maximum / 2U) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI rect triangle-strip 索引数量溢出");
    }
    const std::size_t strip_factor = 2U * strips;
    const std::size_t join_count = 2U * joins;
    if (width > (maximum - join_count) / strip_factor) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI rect triangle-strip 索引数量溢出");
    }
    return width * strip_factor + join_count;
}

void fillRectStripIndices(std::size_t width,
                          std::size_t height,
                          std::vector<std::uint32_t>& indices) {
    for (std::size_t row = 0; row + 1U < height; ++row) {
        if (row != 0U) {
            indices.push_back(static_cast<std::uint32_t>(
                (row + 1U) * width - 1U));
            indices.push_back(static_cast<std::uint32_t>(row * width));
        }
        for (std::size_t column = 0; column < width; ++column) {
            indices.push_back(static_cast<std::uint32_t>(
                row * width + column));
            indices.push_back(static_cast<std::uint32_t>(
                (row + 1U) * width + column));
        }
    }
}

std::uint32_t readLittleEndianU32(const std::uint8_t* bytes) noexcept {
    return static_cast<std::uint32_t>(bytes[0]) |
        (static_cast<std::uint32_t>(bytes[1]) << 8U) |
        (static_cast<std::uint32_t>(bytes[2]) << 16U) |
        (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

const std::array<float, kEisLensThetaSampleCount>*
selectLensThetaTable(
    const EisLensThetaTables1145& tables,
    std::int32_t panoLensType) noexcept {
    switch (panoLensType) {
        case 1:
            return &tables.lensType1;
        case 2:
            return &tables.lensType2;
        case 3:
            return &tables.lensType3;
        default:
            return nullptr;
    }
}

float findThetaOut(
    float theta,
    const std::array<float, kEisLensThetaSampleCount>& common,
    const std::array<float, kEisLensThetaSampleCount>& mapped) noexcept {
    // 产品逐项把 common 的 float 先 fcvtzs 再 scvtf 后比较。锁定表恰为
    // 0..120 的整数，显式转换仍保留这两次 AArch64 转换的语义。
    std::size_t found = 0U;
    while (found < common.size()) {
        const float truncated = static_cast<float>(
            static_cast<std::int32_t>(common[found]));
        if (theta <= truncated) {
            break;
        }
        ++found;
    }

    const std::size_t last = common.size() - 1U;
    const std::size_t lower = std::min(
        found == 0U ? 0U : found - 1U, last);
    std::size_t upper = lower + 1U;
    float interpolation = 0.0F;
    if (upper <= last) {
        const float numerator = theta - common[lower];
        const float denominator = common[upper] - common[lower];
        interpolation = numerator / denominator;
    } else {
        upper = last;
    }

    // findThetaOut 并非普通的全 double lerp：右端权重先在 float 中相乘，
    // 左端和 (1-t) 才提升为 double 并执行一条 fmadd，最后再收窄为 float。
    const double left = static_cast<double>(mapped[lower]);
    const double one_minus =
        1.0 - static_cast<double>(interpolation);
    const float right_weighted = interpolation * mapped[upper];
    return static_cast<float>(std::fma(
        left,
        one_minus,
        static_cast<double>(right_weighted)));
}

PanoMeshVertex transformLensRay(
    const PanoMeshVertex& ray,
    const std::array<float, kEisLensThetaSampleCount>& common,
    const std::array<float, kEisLensThetaSampleCount>& mapped,
    bool master) noexcept {
    // initPart0 只用 x/z 形成径向量，随后针对两颗相机使用相反的 y 方向。
    const float radial = std::sqrt(std::fma(
        ray.x, ray.x, ray.z * ray.z));
    float theta = std::atan2(radial, master ? ray.y : -ray.y);
    theta *= 180.0F;
    const float theta_degrees = static_cast<float>(
        static_cast<double>(theta) / kPi);
    const float theta_absolute = std::fabs(theta_degrees);
    const float mapped_theta = findThetaOut(
        theta_absolute, common, mapped);
    const float signed_theta =
        (theta_degrees / theta_absolute) * mapped_theta;
    const double theta_radians =
        (static_cast<double>(signed_theta) / 180.0) * kPi;
    const double signed_radial = master
        ? static_cast<double>(radial)
        : static_cast<double>(-radial);
    const float transformed_y = static_cast<float>(
        signed_radial / std::tan(theta_radians));
    return {ray.x, transformed_y, ray.z, ray.w};
}

Result<std::size_t> checkedGridCount(std::size_t width,
                                     std::size_t height,
                                     const char* label) {
    if (width < 2U || height < 2U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的宽高必须都不小于 2");
    }
    const std::size_t i32_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (width > i32_max || height > i32_max ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            std::string(label) + " 的网格尺寸超出产品 32 位范围");
    }
    return width * height;
}

bool finite(double value) noexcept {
    return std::isfinite(value);
}

Status validateIntrinsic(const EisCameraIntrinsic& intrinsic,
                         EisCameraLensType lens_type,
                         const char* label) {
    if (!(intrinsic.fx > 0.0) || !(intrinsic.fy > 0.0) ||
        !finite(intrinsic.fx) || !finite(intrinsic.fy) ||
        !finite(intrinsic.cx) || !finite(intrinsic.cy) ||
        !finite(intrinsic.xi) || !finite(intrinsic.skew) ||
        !std::isfinite(intrinsic.calibrationTemperature) ||
        !std::isfinite(intrinsic.temperatureCompensationK)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的 EIS intrinsic 含无效标量");
    }
    if (intrinsic.tangential.size() < 2U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的 EIS intrinsic 至少需要两项切向系数");
    }
    if (lens_type == EisCameraLensType::fTheta8 &&
        intrinsic.radial.size() < 5U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的 type 8 intrinsic 至少需要五项径向系数");
    }
    for (double value : intrinsic.radial) {
        if (!finite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                std::string(label) + " 的径向系数含非有限值");
        }
    }
    for (double value : intrinsic.tangential) {
        if (!finite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                std::string(label) + " 的切向系数含非有限值");
        }
    }
    for (float value : intrinsic.temperatureCompensationK1) {
        if (!std::isfinite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                std::string(label) + " 的温度补偿系数含非有限值");
        }
    }
    return success();
}

EisMatrix4 identityMatrix4() noexcept {
    EisMatrix4 result;
    result.values = {{
        1.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 0.0F, 1.0F,
    }};
    return result;
}

EisCpuCameraParameters staticCameraParameters(
    const EisCpuCameraParameters& camera) {
    EisCpuCameraParameters result;
    result.intrinsic = camera.intrinsic;
    result.extrinsic = camera.extrinsic;
    result.effectiveSensorTemperature =
        camera.effectiveSensorTemperature;
    // getCpuMeshForPanoCameraMaster/Slave 的静态入口不读取逐切片旋转；
    // computeMeshData 在该路径使用单位矩阵与索引 0。
    return result;
}

Status validateCamera(const EisCpuCameraParameters& camera,
                      EisCameraLensType lens_type,
                      std::size_t count,
                      const char* label) {
    const Status intrinsic = validateIntrinsic(
        camera.intrinsic, lens_type, label);
    if (!intrinsic) {
        return intrinsic;
    }
    for (double value : camera.extrinsic.rowMajor) {
        if (!finite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                std::string(label) + " 的 extrinsic 含非有限值");
        }
    }
    if (!camera.rotationIndices.empty() &&
        camera.rotationIndices.size() != count) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的 rotation index 数量与网格不一致");
    }
    const std::size_t rotation_count = camera.rotations.empty()
        ? 1U
        : camera.rotations.size();
    for (const EisMatrix4& rotation : camera.rotations) {
        for (float value : rotation.values) {
            if (!std::isfinite(value)) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                    std::string(label) + " 的切片旋转矩阵含非有限值");
            }
        }
    }
    for (std::int32_t index : camera.rotationIndices) {
        if (index < 0 || static_cast<std::size_t>(index) >= rotation_count) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                std::string(label) + " 的切片旋转索引越界");
        }
    }
    return success();
}

double focalTemperatureScale(
    const EisCameraIntrinsic& intrinsic,
    float sensor_temperature) noexcept {
    const float delta_float =
        sensor_temperature - intrinsic.calibrationTemperature;
    const double delta = static_cast<double>(delta_float);
    if (intrinsic.temperatureCompensationK1.size() >= 2U) {
        const double quadratic = delta * delta * static_cast<double>(
            intrinsic.temperatureCompensationK1[1]);
        return 1.0 + std::fma(
            delta,
            static_cast<double>(intrinsic.temperatureCompensationK1[0]),
            quadratic);
    }
    return std::fma(
        delta,
        static_cast<double>(intrinsic.temperatureCompensationK),
        1.0);
}

PanoMeshVertex applyExtrinsic(
    const PanoMeshVertex& ray,
    const EisExtrinsicMatrix3& extrinsic) noexcept {
    const auto& matrix = extrinsic.rowMajor;
    const double ray_x = static_cast<double>(ray.x);
    const double ray_y = static_cast<double>(ray.y);
    const double ray_z = static_cast<double>(ray.z);
    const float qx = static_cast<float>(std::fma(
        matrix[2], ray_z,
        std::fma(matrix[0], ray_x, matrix[1] * ray_y)));
    const float qy = static_cast<float>(std::fma(
        matrix[5], ray_z,
        std::fma(matrix[3], ray_x, matrix[4] * ray_y)));
    const float qz = static_cast<float>(std::fma(
        matrix[8], ray_z,
        std::fma(matrix[6], ray_x, matrix[7] * ray_y)));

    return {qx, qy, qz, 1.0F};
}

PanoMeshVertex applySliceRotation(const PanoMeshVertex& point,
                                  const EisMatrix4& rotation) noexcept {
    const float qx = point.x, qy = point.y, qz = point.z;
    // computeMeshData 对列主序 float4x4 依次读取 0/1/2、4/5/6、8/9/10。
    return {
        std::fma(rotation.values[2], qz,
                 std::fma(rotation.values[0], qx,
                          rotation.values[1] * qy)),
        std::fma(rotation.values[6], qz,
                 std::fma(rotation.values[4], qx,
                          rotation.values[5] * qy)),
        std::fma(rotation.values[10], qz,
                 std::fma(rotation.values[8], qx,
                          rotation.values[9] * qy)),
        1.0F,
    };
}

PanoMeshTexCoord projectFTheta8(
    const PanoMeshVertex& point,
    const EisCameraIntrinsic& intrinsic,
    double focal_scale,
    double sensor_width_minus_one,
    double sensor_height_minus_one) noexcept {
    const float radial = std::sqrt(std::fma(
        point.x, point.x, point.y * point.y));
    const float theta_float = std::atan2(radial, point.z);
    const double theta = static_cast<double>(theta_float);
    const double theta2 = theta * theta;
    const double theta3 = theta2 * theta;
    const double theta5 = theta2 * theta3;
    const double theta7 = theta2 * theta5;
    const double theta9 = theta2 * theta7;
    const double theta11 = theta2 * theta9;
    double rho = std::fma(intrinsic.radial[0], theta3, theta);
    rho = std::fma(intrinsic.radial[1], theta5, rho);
    rho = std::fma(intrinsic.radial[2], theta7, rho);
    rho = std::fma(intrinsic.radial[3], theta9, rho);
    rho = std::fma(intrinsic.radial[4], theta11, rho);

    const double radial_double = static_cast<double>(radial);
    const double x = rho * static_cast<double>(point.x) / radial_double;
    const double y = rho * static_cast<double>(point.y) / radial_double;
    const double p0 = intrinsic.tangential[0];
    const double p1 = intrinsic.tangential[1];
    // 产品先用一条 fmadd 形成 rho²+2x² / rho²+2y²；拆成乘法和加法会在
    // 非零切向畸变时产生一 ULP 差异。
    const double rho2_plus_2x2 = std::fma(rho, rho, x * (x + x));
    const double rho2_plus_2y2 = std::fma(rho, rho, y * (y + y));
    const double xd = std::fma(
        p1, rho2_plus_2x2,
        std::fma(2.0 * p0 * x, y, x));
    const double yd = std::fma(
        2.0 * p1 * x, y,
        std::fma(p0, rho2_plus_2y2, y));
    const double u = std::fma(
        intrinsic.fx * focal_scale, xd, intrinsic.cx) /
        sensor_width_minus_one;
    const double v = std::fma(
        intrinsic.fy * focal_scale, yd, intrinsic.cy) /
        sensor_height_minus_one;
    return {static_cast<float>(u), static_cast<float>(v)};
}

float computeFr5(const std::vector<double>& coefficients,
                 float radius_squared) noexcept {
    if (coefficients.empty()) {
        return 1.0F;
    }
    if (coefficients.size() == 1U) {
        return static_cast<float>(std::fma(
            coefficients[0], static_cast<double>(radius_squared), 1.0));
    }
    if (coefficients.size() <= 9U) {
        float power = radius_squared * radius_squared;
        double result = coefficients[1] * static_cast<double>(power);
        result = std::fma(
            coefficients[0], static_cast<double>(radius_squared), result);
        for (std::size_t index = 2U; index < coefficients.size(); ++index) {
            power *= radius_squared;
            result = std::fma(
                coefficients[index], static_cast<double>(power), result);
        }
        return static_cast<float>(result + 1.0);
    }

    // 大于九项时产品落入逐项 float 收窄的通用循环。
    float result = 1.0F;
    float power = radius_squared;
    for (double coefficient : coefficients) {
        result = static_cast<float>(std::fma(
            coefficient,
            static_cast<double>(power),
            static_cast<double>(result)));
        power *= radius_squared;
    }
    return result;
}

PanoMeshTexCoord projectUnifiedCentral5(
    const PanoMeshVertex& point,
    const EisCameraIntrinsic& intrinsic,
    double focal_scale,
    double sensor_width_minus_one,
    double sensor_height_minus_one) noexcept {
    const double denominator = intrinsic.xi + static_cast<double>(point.z);
    if (!(denominator > 0.0)) {
        return {};
    }
    const float x = static_cast<float>(
        static_cast<double>(point.x) / denominator);
    const float y = static_cast<float>(
        static_cast<double>(point.y) / denominator);
    const float radius_squared = std::fma(x, x, y * y);
    const float fr = computeFr5(intrinsic.radial, radius_squared);
    const double x_double = static_cast<double>(x);
    const double y_double = static_cast<double>(y);
    const double r2 = static_cast<double>(radius_squared);
    const double p0 = intrinsic.tangential[0];
    const double p1 = intrinsic.tangential[1];
    // build 26798 分别以 fmadd(x+x,x,r²) 和 fmadd(y+y,y,r²) 形成两项；
    // 保留该收窄顺序，不能代数化为 r²+2*x*x。
    const double r2_plus_2x2 = std::fma(
        x_double + x_double, x_double, r2);
    const double r2_plus_2y2 = std::fma(
        y_double + y_double, y_double, r2);
    const float xd = static_cast<float>(std::fma(
        p1, r2_plus_2x2,
        std::fma(2.0 * p0 * x_double, y_double,
                 static_cast<double>(fr * x))));
    const float yd = static_cast<float>(std::fma(
        2.0 * p1 * x_double, y_double,
        std::fma(p0, r2_plus_2y2,
                 static_cast<double>(fr * y))));

    // skew*yd 和最后的 +cx 在产品中分别舍入；把 cx 融入内层 fma 会改变 ULP。
    const double u_distorted = std::fma(
        intrinsic.fx * focal_scale,
        static_cast<double>(xd),
        intrinsic.skew * static_cast<double>(yd));
    const double u_numerator = intrinsic.cx + u_distorted;
    const double v_numerator = std::fma(
        intrinsic.fy * focal_scale,
        static_cast<double>(yd),
        intrinsic.cy);
    return {
        static_cast<float>(u_numerator / sensor_width_minus_one),
        static_cast<float>(v_numerator / sensor_height_minus_one),
    };
}

Status fillCameraCoordinates(
    const std::vector<PanoMeshVertex>& rays,
    std::size_t width,
    std::size_t begin_row,
    std::size_t end_row,
    double sensor_width_minus_one,
    double sensor_height_minus_one,
    EisCameraLensType lens_type,
    const EisCpuCameraParameters& camera,
    std::vector<PanoMeshTexCoord>& output, bool extrinsicApplied) {
    const EisMatrix4 identity = identityMatrix4();
    const double focal_scale = focalTemperatureScale(
        camera.intrinsic, camera.effectiveSensorTemperature);
    const auto fill_rows=[&](std::size_t first,std::size_t last) {
    for (std::size_t row = first+begin_row; row < last+begin_row; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
            const std::size_t index = row * width + column;
            const std::int32_t rotation_index =
                camera.rotationIndices.empty()
                    ? 0
                    : camera.rotationIndices[index];
            const EisMatrix4& rotation = camera.rotations.empty()
                ? identity
                : camera.rotations[static_cast<std::size_t>(rotation_index)];
            const PanoMeshVertex point = applySliceRotation(
                extrinsicApplied ? rays[index] : applyExtrinsic(rays[index], camera.extrinsic), rotation);
            if (lens_type == EisCameraLensType::fTheta8) {
                output[index] = projectFTheta8(
                    point, camera.intrinsic, focal_scale,
                    sensor_width_minus_one, sensor_height_minus_one);
            } else {
                output[index] = projectUnifiedCentral5(
                    point, camera.intrinsic, focal_scale,
                    sensor_width_minus_one, sensor_height_minus_one);
            }
        }
    }
    };
    if ((end_row-begin_row)*width>=4096)
        parallelForRows(end_row-begin_row,fill_rows);
    else
        fill_rows(0,end_row-begin_row);
    return success();
}

}  // namespace

Result<EisCpuCameraParameters> makeEisCpuCameraParameters(
    const LensCalibration& calibration) {
    if (calibration.radialCount > calibration.radial.size() ||
        calibration.tangentialCount > calibration.tangential.size()) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "innate 相机标定的畸变系数计数越界");
    }
    EisCpuCameraParameters output;
    output.intrinsic.fx = calibration.fx;
    output.intrinsic.fy = calibration.fy;
    output.intrinsic.cx = calibration.cx;
    output.intrinsic.cy = calibration.cy;
    output.intrinsic.xi = calibration.xi;
    output.intrinsic.radial.assign(
        calibration.radial.begin(),
        calibration.radial.begin() + calibration.radialCount);
    output.intrinsic.tangential.assign(
        calibration.tangential.begin(),
        calibration.tangential.begin() + calibration.tangentialCount);
    output.intrinsic.calibrationTemperature =
        static_cast<float>(calibration.calibrationTemperature);
    output.intrinsic.temperatureCompensationK =
        static_cast<float>(calibration.temperatureCompensationK);
    output.effectiveSensorTemperature =
        output.intrinsic.calibrationTemperature;

    // Native constructor: divide degrees first, then use its truncated pi.
    constexpr double pi = 0x1.921fb542fe938p+1;
    output.extrinsic.rowMajor = threeAxisEisRotation(
        (calibration.pitch / 180.0) * pi,
        (calibration.yaw / 180.0) * pi,
        (calibration.roll / 180.0) * pi).values;
    return output;
}

Result<EisDualCameraParameters> makeEisDualCameraParameters(
    const DualLensCalibration& calibration) {
    auto master = makeEisCpuCameraParameters(calibration.master);
    if (!master) return std::move(master).error();
    auto slave = makeEisCpuCameraParameters(calibration.slave);
    if (!slave) return std::move(slave).error();
    return EisDualCameraParameters{
        std::move(master).value(), std::move(slave).value()};
}

const EisLensThetaTables1145& eisLensThetaTables1145() noexcept {
    static const EisLensThetaTables1145 tables =
        makeEisLensThetaTables1145();
    return tables;
}

Result<PanoRemap> decodePanoRemapLittleEndian(
    const std::vector<std::uint8_t>& bytes,
    std::size_t width,
    std::size_t height) {
    auto count = checkedRemapCount(width, height, false);
    if (!count) {
        return std::move(count).error();
    }
    const std::size_t expected_bytes = count.value() * 8U;
    if (bytes.size() != expected_bytes) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "DJI remap 字节数必须精确等于 width*height*8");
    }

    PanoRemap output;
    output.width = width;
    output.height = height;
    output.entries.resize(count.value());
    for (std::size_t index = 0; index < count.value(); ++index) {
        const std::uint8_t* source = bytes.data() + index * 8U;
        output.entries[index] = {
            readLittleEndianU32(source),
            readLittleEndianU32(source + 4U),
        };
    }
    return output;
}

Result<PanoRemap> loadPanoRemapLittleEndian(
    const std::string& path,
    std::size_t width,
    std::size_t height) {
    auto count = checkedRemapCount(width, height, false);
    if (!count) {
        return std::move(count).error();
    }
    const std::size_t expected_bytes = count.value() * 8U;
    if (expected_bytes > static_cast<std::size_t>(
            std::numeric_limits<std::streamsize>::max()) ||
        expected_bytes > static_cast<std::size_t>(
            std::numeric_limits<std::streamoff>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI remap 文件大小超出标准流可读取范围");
    }

    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return makeError(domain::contracts, ErrorCode::ioError,
            "无法打开 DJI remap 文件: " + path);
    }
    const std::streampos end = stream.tellg();
    if (end < std::streampos(0) ||
        static_cast<std::streamoff>(end) !=
            static_cast<std::streamoff>(expected_bytes)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "DJI remap 文件大小与声明宽高不一致: " + path);
    }
    stream.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(expected_bytes);
    stream.read(
        reinterpret_cast<char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size()));
    if (!stream || stream.gcount() !=
            static_cast<std::streamsize>(bytes.size())) {
        return makeError(domain::contracts, ErrorCode::ioError,
            "读取 DJI remap 文件失败: " + path);
    }
    return decodePanoRemapLittleEndian(bytes, width, height);
}

Result<PanoRemapRectGrid> buildPanoRectGridInt(
    const PanoRemap& remap0,
    const PanoRemap& remap1) {
    const Status pair_status = validateRemapPair(remap0, remap1);
    if (!pair_status) {
        return std::move(pair_status).error();
    }
    auto index_count = checkedRectStripIndexCount(
        remap0.width, remap0.height);
    if (!index_count) {
        return std::move(index_count).error();
    }

    const std::size_t width = remap0.width;
    const std::size_t height = remap0.height;
    const std::size_t count = width * height;
    PanoRemapRectGrid output;
    output.geometry.width = width;
    output.geometry.height = height;
    output.geometry.primitive = PanoMeshPrimitive::triangleStrip;
    output.geometry.vertices.resize(count);
    output.geometry.indices.reserve(index_count.value());
    output.camera0Texcoords.resize(count);
    output.camera1Texcoords.resize(count);

    const double width_denominator = static_cast<double>(width - 1U);
    const double height_denominator = static_cast<double>(height - 1U);
    for (std::size_t row = 0; row < height; ++row) {
        const float y = static_cast<float>(
            (static_cast<double>(row) / height_denominator - 0.5) * 2.0);
        const std::size_t source_row = height - 1U - row;
        for (std::size_t column = 0; column < width; ++column) {
            const std::size_t output_index = row * width + column;
            const std::size_t source_index = source_row * width + column;
            const float x = static_cast<float>(
                (static_cast<double>(column) / width_denominator - 0.5) *
                2.0);
            output.geometry.vertices[output_index] = {x, y, 0.0F, 1.0F};

            const PanoRemapEntry& entry_0 =
                remap0.entries[source_index];
            const PanoRemapEntry& entry_1 =
                remap1.entries[source_index];
            output.camera0Texcoords[output_index] = {
                static_cast<float>(
                    (static_cast<double>(entry_0.xCentipixel) /
                     kRemapReferenceDimension) /
                    kRemapCentipixelScale),
                static_cast<float>(
                    (static_cast<double>(entry_0.yCentipixel) /
                     kRemapReferenceDimension) /
                    kRemapCentipixelScale),
            };
            output.camera1Texcoords[output_index] = {
                static_cast<float>(
                    (static_cast<double>(entry_1.xCentipixel) /
                     kRemapReferenceDimension) /
                    kRemapCentipixelScale),
                static_cast<float>(
                    (static_cast<double>(entry_1.yCentipixel) /
                     kRemapReferenceDimension) /
                    kRemapCentipixelScale),
            };
        }
    }
    fillRectStripIndices(width, height, output.geometry.indices);
    return output;
}

Result<PanoRemapRectGrid> buildPanoRectCsvGrid(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoRectCsvOptions& options) {
    const Status pair_status = validateRemapPair(remap0, remap1);
    if (!pair_status) {
        return std::move(pair_status).error();
    }
    const std::size_t i32_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (options.sourceWidth < 2U || options.sourceHeight < 2U ||
        options.sourceWidth > i32_max ||
        options.sourceHeight > i32_max ||
        options.sampleStep == 0U || options.sampleStep > i32_max) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI CSV rect 的源图宽高必须在 [2, INT32_MAX]，步长必须为正");
    }

    // 产品用 ceil(double(dimension)/double(step))，这里用无溢出的整数等价式。
    const std::size_t output_width =
        remap0.width / options.sampleStep +
        (remap0.width % options.sampleStep != 0U ? 1U : 0U);
    const std::size_t output_height =
        remap0.height / options.sampleStep +
        (remap0.height % options.sampleStep != 0U ? 1U : 0U);
    auto output_count = checkedRemapCount(
        output_width, output_height, true);
    if (!output_count) {
        return std::move(output_count).error();
    }
    auto index_count = checkedRectStripIndexCount(
        output_width, output_height);
    if (!index_count) {
        return std::move(index_count).error();
    }

    PanoRemapRectGrid output;
    output.geometry.width = output_width;
    output.geometry.height = output_height;
    output.geometry.primitive = PanoMeshPrimitive::triangleStrip;
    output.geometry.vertices.resize(output_count.value());
    output.geometry.modelTexcoords.resize(output_count.value());
    output.geometry.indices.reserve(index_count.value());
    output.camera0Texcoords.resize(output_count.value());
    output.camera1Texcoords.resize(output_count.value());

    const double output_width_minus_one =
        static_cast<double>(output_width - 1U);
    const double output_height_minus_one =
        static_cast<double>(output_height - 1U);
    const double source_width_minus_one =
        static_cast<double>(options.sourceWidth - 1U);
    const double source_height_minus_one =
        static_cast<double>(options.sourceHeight - 1U);
    for (std::size_t row = 0; row < output_height; ++row) {
        const float y = static_cast<float>(
            (static_cast<double>(row) / output_height_minus_one - 0.5) *
            2.0);
        const std::size_t source_row_0 =
            options.sampleStep * (output_height - 1U - row);
        const std::size_t source_row_1 =
            remap0.height - 1U - row * options.sampleStep;
        for (std::size_t column = 0; column < output_width; ++column) {
            const std::size_t output_index = row * output_width + column;
            const std::size_t source_column = column * options.sampleStep;
            const std::size_t source_index_0 =
                source_row_0 * remap0.width + source_column;
            const std::size_t source_index_1 =
                source_row_1 * remap0.width + source_column;
            if (source_index_0 >= remap0.entries.size() ||
                source_index_1 >= remap1.entries.size()) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                    "DJI CSV rect 的下采样索引超出 remap");
            }

            const float x = static_cast<float>(
                (static_cast<double>(column) / output_width_minus_one -
                 0.5) * 2.0);
            output.geometry.vertices[output_index] = {x, y, 0.0F, 1.0F};
            output.geometry.modelTexcoords[output_index] = {
                static_cast<float>(
                    static_cast<double>(column) / output_width_minus_one),
                static_cast<float>(
                    1.0 - static_cast<double>(row) /
                        output_height_minus_one),
            };

            const PanoRemapEntry& entry_0 =
                remap0.entries[source_index_0];
            const PanoRemapEntry& entry_1 =
                remap1.entries[source_index_1];
            output.camera0Texcoords[output_index] = {
                static_cast<float>(
                    (static_cast<double>(entry_0.xCentipixel) /
                     source_width_minus_one) /
                    kRemapCentipixelScale),
                static_cast<float>(
                    (static_cast<double>(entry_0.yCentipixel) /
                     source_height_minus_one) /
                    kRemapCentipixelScale),
            };
            output.camera1Texcoords[output_index] = {
                static_cast<float>(
                    (static_cast<double>(entry_1.xCentipixel) /
                     source_width_minus_one) /
                    kRemapCentipixelScale),
                static_cast<float>(
                    (static_cast<double>(entry_1.yCentipixel) /
                     source_height_minus_one) /
                    kRemapCentipixelScale),
            };
        }
    }
    fillRectStripIndices(
        output_width, output_height, output.geometry.indices);
    return output;
}

namespace {

enum class SphereCsvVariant {
    csv1,
    csv2,
};

Result<PanoRemapSphereGrid> buildPanoSphereCsvGridImpl(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoSphereCsvOptions& options,
    SphereCsvVariant variant) {
    const Status pair_status = validateRemapPair(remap0, remap1);
    if (!pair_status) {
        return std::move(pair_status).error();
    }
    const std::size_t i32_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (options.sourceWidth < 2U || options.sourceHeight < 2U ||
        options.sourceWidth > i32_max ||
        options.sourceHeight > i32_max ||
        options.sampleStep == 0U || options.sampleStep > i32_max ||
        !std::isfinite(options.radius)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI CSV sphere 的源图宽高必须在 [2, INT32_MAX]，步长必须为正，半径必须有限");
    }

    // arm64 先以 double 做除法和 ceil，再转回 int32；正整数输入下，下式与其
    // 精确等价，同时不会在 dimension+step-1 处溢出。
    const std::size_t columns =
        remap0.width / options.sampleStep +
        (remap0.width % options.sampleStep != 0U ? 1U : 0U);
    const std::size_t rows =
        remap0.height / options.sampleStep +
        (remap0.height % options.sampleStep != 0U ? 1U : 0U);
    if (columns < 2U || rows < 2U || columns >= i32_max ||
        rows >= i32_max) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI CSV sphere 下采样后的 C、R 必须都不小于 2 且可执行 32 位加一");
    }

    const std::size_t vertex_width = columns + 1U;
    // CSV2 的 madd w24,w8,w25,w8 也分配 (C+1)*(R+1)，但后面的
    // 行循环只写 R 行；calloc 留下的整条零行是可观察 ABI。
    const std::size_t vertex_height = rows + 1U;
    const std::size_t populated_height =
        variant == SphereCsvVariant::csv1 ? rows + 1U : rows;
    if (vertex_width > i32_max || vertex_height > i32_max ||
        vertex_width > i32_max / vertex_height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI CSV sphere 顶点数量超出产品 int32 输出范围");
    }
    const std::size_t vertex_count = vertex_width * vertex_height;

    const std::size_t index_columns =
        variant == SphereCsvVariant::csv1 ? columns + 1U : columns - 1U;
    const std::size_t index_rows = rows - 1U;
    if (index_rows != 0U && index_columns > i32_max / index_rows) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI CSV sphere 索引格数量超出产品 int32 范围");
    }
    const std::size_t index_cells = index_rows * index_columns;
    if (index_cells > i32_max / 6U) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DJI CSV sphere 索引数量超出产品 int32 输出范围");
    }
    const std::size_t index_count = index_cells * 6U;

    PanoRemapSphereGrid output;
    output.geometry.width = vertex_width;
    output.geometry.height = vertex_height;
    output.geometry.primitive = PanoMeshPrimitive::triangles;
    output.geometry.vertices.resize(vertex_count);
    if (variant == SphereCsvVariant::csv2) {
        std::fill(
            output.geometry.vertices.begin(),
            output.geometry.vertices.end(),
            PanoMeshVertex{0.0F, 0.0F, 0.0F, 0.0F});
    }
    output.geometry.modelTexcoords.resize(vertex_count);
    output.geometry.indices.reserve(index_count);
    output.camera0Texcoords.resize(vertex_count);
    output.camera1Texcoords.resize(vertex_count);

    const double radius = static_cast<double>(options.radius);
    const double latitude_step = kPi / static_cast<double>(rows - 1U);
    const double longitude_denominator = static_cast<double>(
        variant == SphereCsvVariant::csv1 ? columns : columns - 1U);
    const double longitude_step = (2.0 * kPi) / longitude_denominator;
    const double longitude_offset =
        options.context8cNonzero ? kPi * 0.5 : 0.0;
    const double model_u_denominator =
        static_cast<double>(columns - 1U);
    const double model_v_denominator =
        static_cast<double>(rows - 1U);
    const double source_width_minus_one =
        static_cast<double>(options.sourceWidth - 1U);
    const double source_height_minus_one =
        static_cast<double>(options.sourceHeight - 1U);

    for (std::size_t row = 0; row < populated_height; ++row) {
        const double latitude =
            latitude_step * static_cast<double>(row);
        const double latitude_sine = std::sin(latitude);
        const double latitude_cosine = std::cos(latitude);
        const double radial = latitude_sine * radius;
        const float z = static_cast<float>(latitude_cosine * radius);
        const float model_v = static_cast<float>(
            1.0 - static_cast<double>(row) / model_v_denominator);

        for (std::size_t column = 0; column < vertex_width; ++column) {
            const double longitude =
                longitude_step * static_cast<double>(column) +
                longitude_offset;
            const double longitude_sine = std::sin(longitude);
            const double longitude_cosine = std::cos(longitude);
            const std::size_t output_index = row * vertex_width + column;
            output.geometry.vertices[output_index] = {
                static_cast<float>(radial * longitude_cosine),
                static_cast<float>(radial * longitude_sine),
                z,
                1.0F,
            };
            // 两个导出都按 C-1 归一化模型 u；CSV1 的经度分母却是 C，
            // CSV2 的顶点列数又是 C+1。这里故意不把它们“修正”为常规 UV。
            output.geometry.modelTexcoords[output_index] = {
                static_cast<float>(
                    static_cast<double>(column) / model_u_denominator),
                model_v,
            };

            std::size_t source_index_0 = 0U;
            std::size_t source_index_1 = 0U;
            if (row < rows) {
                const std::size_t wrapped_column = column % columns;
                const std::size_t source_column =
                    wrapped_column * options.sampleStep;
                const std::size_t source_row_0 =
                    options.sampleStep * (rows - 1U - row);
                const std::size_t source_row_1 =
                    remap0.height - 1U - row * options.sampleStep;
                source_index_0 =
                    source_row_0 * remap0.width + source_column;
                source_index_1 =
                    source_row_1 * remap0.width + source_column;
            }
            if (source_index_0 >= remap0.entries.size() ||
                source_index_1 >= remap1.entries.size()) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                    "DJI CSV sphere 的下采样索引超出 remap");
            }
            const PanoRemapEntry& entry_0 =
                remap0.entries[source_index_0];
            const PanoRemapEntry& entry_1 =
                remap1.entries[source_index_1];
            output.camera0Texcoords[output_index] = {
                static_cast<float>(
                    (static_cast<double>(entry_0.xCentipixel) /
                     source_width_minus_one) /
                    kRemapCentipixelScale),
                static_cast<float>(
                    (static_cast<double>(entry_0.yCentipixel) /
                     source_height_minus_one) /
                    kRemapCentipixelScale),
            };
            output.camera1Texcoords[output_index] = {
                static_cast<float>(
                    (static_cast<double>(entry_1.xCentipixel) /
                     source_width_minus_one) /
                    kRemapCentipixelScale),
                static_cast<float>(
                    (static_cast<double>(entry_1.yCentipixel) /
                     source_height_minus_one) /
                    kRemapCentipixelScale),
            };
        }
    }

    if (variant == SphereCsvVariant::csv1) {
        // 产品每行写 C+1 个“格”，最后一个会跨到下一行；最后一行额外顶点
        // 正是为了让末行的该跨行索引仍落在已分配范围内。
        for (std::size_t row = 0; row + 1U < rows; ++row) {
            for (std::size_t column = 0; column <= columns; ++column) {
                const std::uint32_t top = static_cast<std::uint32_t>(
                    row * (columns + 1U) + column);
                const std::uint32_t bottom = static_cast<std::uint32_t>(
                    (row + 1U) * (columns + 1U) + column);
                output.geometry.indices.push_back(top);
                output.geometry.indices.push_back(bottom);
                output.geometry.indices.push_back(bottom + 1U);
                output.geometry.indices.push_back(top);
                output.geometry.indices.push_back(bottom + 1U);
                output.geometry.indices.push_back(top + 1U);
            }
        }
    } else {
        // CSV2 明明分配 C+1 列和 R+1 行、只填 R 行，却以 C 为索引行跨度；
        // 第二组三角形的两个端点各重复一次。该退化序列直接来自
        // 0x101efc124..0x101efc180。
        for (std::size_t row = 0; row + 1U < rows; ++row) {
            for (std::size_t column = 1U; column < columns; ++column) {
                const std::uint32_t top = static_cast<std::uint32_t>(
                    row * columns + column - 1U);
                const std::uint32_t bottom = static_cast<std::uint32_t>(
                    (row + 1U) * columns + column - 1U);
                const std::uint32_t top_right = top + 1U;
                const std::uint32_t bottom_right = bottom + 1U;
                output.geometry.indices.push_back(top);
                output.geometry.indices.push_back(bottom);
                output.geometry.indices.push_back(top_right);
                output.geometry.indices.push_back(top_right);
                output.geometry.indices.push_back(bottom_right);
                output.geometry.indices.push_back(bottom_right);
            }
        }
    }
    return output;
}

}  // namespace

Result<PanoRemapSphereGrid> buildPanoSphereCsvGrid(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoSphereCsvOptions& options) {
    return buildPanoSphereCsvGridImpl(
        remap0, remap1, options, SphereCsvVariant::csv1);
}

Result<PanoRemapSphereGrid> buildPanoSphereCsv2Grid(
    const PanoRemap& remap0,
    const PanoRemap& remap1,
    const PanoSphereCsvOptions& options) {
    return buildPanoSphereCsvGridImpl(
        remap0, remap1, options, SphereCsvVariant::csv2);
}

void resetEisCpuTemperatureState(
    EisCpuTemperatureState& state,
    const EisCameraIntrinsic& master,
    const EisCameraIntrinsic& slave) noexcept {
    state.initialized = true;
    state.previousMaster = master.calibrationTemperature;
    state.previousSlave = slave.calibrationTemperature;
}

namespace {

float selectEffectiveTemperature(
    float calibrationTemperature,
    float previous_temperature,
    const EisSensorTemperature& input,
    const EisCpuTemperatureFrame& frame) noexcept {
    // fcmp + b.mi 只拒绝有序的小于关系；NaN 因而会沿用外部输入。
    if (!frame.bothTemperatureCompensationEnabled ||
        !input.valid || input.value < -100.0F) {
        return calibrationTemperature;
    }
    const std::int64_t frame64 = frame.frameIndex;
    const bool direction_lock_near =
        frame.directionLockLastFrameIndex >= frame64 - 29 &&
        frame.directionLockLastFrameIndex <= frame64 + 29;
    if (frame.frameIndex == 0 || !direction_lock_near) {
        return input.value;
    }
    return static_cast<float>(std::fma(
        static_cast<double>(input.value),
        0.8,
        static_cast<double>(previous_temperature) *
            kPreviousTemperatureWeight));
}

}  // namespace

EisDualCameraEffectiveTemperature updateEisCpuTemperatures(
    EisCpuTemperatureState& state,
    const EisCameraIntrinsic& masterIntrinsic,
    const EisCameraIntrinsic& slaveIntrinsic,
    const EisCpuTemperatureFrame& frame) noexcept {
    if (!state.initialized) {
        resetEisCpuTemperatureState(
            state, masterIntrinsic, slaveIntrinsic);
    }
    EisDualCameraEffectiveTemperature output;
    output.master = selectEffectiveTemperature(
        masterIntrinsic.calibrationTemperature,
        state.previousMaster,
        frame.master,
        frame);
    output.slave = selectEffectiveTemperature(
        slaveIntrinsic.calibrationTemperature,
        state.previousSlave,
        frame.slave,
        frame);
    state.previousMaster = output.master;
    state.previousSlave = output.slave;
    return output;
}

Result<PanoCpuGrid> buildPanoSphereCpuGrid(
    std::size_t width,
    std::size_t height,
    float scale) {
    auto count_result = checkedGridCount(width, height, "sphere CPU mesh");
    if (!count_result) {
        return std::move(count_result).error();
    }
    if (!std::isfinite(scale)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "sphere CPU mesh 的 scale 不是有限值");
    }

    const std::size_t count = count_result.value();
    const std::size_t cells = (width - 1U) * (height - 1U);
    if (cells > std::numeric_limits<std::size_t>::max() / 6U ||
        count - 1U > static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "sphere CPU mesh 的索引数量超出产品 uint32 范围");
    }

    PanoCpuGrid output;
    output.width = width;
    output.height = height;
    output.primitive = PanoMeshPrimitive::triangles;
    output.vertices.resize(count);
    output.modelTexcoords.resize(count);
    output.indices.reserve(cells * 6U);

    const double scale_double = static_cast<double>(scale);
    // 产品先计算步长，再按行列索引相乘；与先做归一化除法再乘 π 并非逐位等价。
    const double latitude_step = kPi / static_cast<double>(height - 1U);
    const double longitude_step =
        (2.0 * kPi) / static_cast<double>(width - 1U);
    for (std::size_t row = 0; row < height; ++row) {
        const double latitude = latitude_step * static_cast<double>(row);
        const double latitude_sine = std::sin(latitude);
        const double latitude_cosine = std::cos(latitude);
        for (std::size_t column = 0; column < width; ++column) {
            const double longitude =
                longitude_step * static_cast<double>(column) + kPi * 0.5;
            const std::size_t index = row * width + column;
            output.vertices[index] = {
                static_cast<float>(
                    -scale_double * latitude_sine * std::cos(longitude)),
                static_cast<float>(
                    scale_double * latitude_sine * std::sin(longitude)),
                static_cast<float>(scale_double * latitude_cosine),
                1.0F,
            };
            output.modelTexcoords[index] = {
                static_cast<float>(
                    static_cast<double>(column) /
                    static_cast<double>(width - 1U)),
                static_cast<float>(
                    1.0 - static_cast<double>(row) /
                    static_cast<double>(height - 1U)),
            };
        }
    }

    for (std::size_t row = 0; row + 1U < height; ++row) {
        for (std::size_t column = 0; column + 1U < width; ++column) {
            const std::uint32_t top_left = static_cast<std::uint32_t>(
                row * width + column);
            const std::uint32_t top_right = top_left + 1U;
            const std::uint32_t bottom_left = static_cast<std::uint32_t>(
                (row + 1U) * width + column);
            const std::uint32_t bottom_right = bottom_left + 1U;
            output.indices.push_back(top_left);
            output.indices.push_back(bottom_left);
            output.indices.push_back(top_right);
            output.indices.push_back(top_right);
            output.indices.push_back(bottom_left);
            output.indices.push_back(bottom_right);
        }
    }
    return output;
}

Result<PanoCpuGrid> buildPanoRectCpuGrid(
    std::size_t width,
    std::size_t height) {
    auto count_result = checkedGridCount(width, height, "rect CPU mesh");
    if (!count_result) {
        return std::move(count_result).error();
    }
    const std::size_t count = count_result.value();
    if (count - 1U > static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "rect CPU mesh 的索引超出产品 uint32 范围");
    }
    const std::size_t strips = height - 1U;
    if (strips >
        (std::numeric_limits<std::size_t>::max() - 2U * (strips - 1U)) /
            (2U * width)) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "rect CPU mesh 的 triangle-strip 索引数量溢出");
    }

    PanoCpuGrid output;
    output.width = width;
    output.height = height;
    output.primitive = PanoMeshPrimitive::triangleStrip;
    output.vertices.resize(count);
    output.indices.reserve(2U * width * strips + 2U * (strips - 1U));

    for (std::size_t row = 0; row < height; ++row) {
        const double y = -2.0 * (
            static_cast<double>(row) / static_cast<double>(height - 1U) -
            0.5);
        for (std::size_t column = 0; column < width; ++column) {
            const double x = 2.0 * (
                static_cast<double>(column) /
                    static_cast<double>(width - 1U) -
                0.5);
            output.vertices[row * width + column] = {
                static_cast<float>(x),
                static_cast<float>(y),
                0.0F,
                1.0F,
            };
        }
    }

    for (std::size_t row = 0; row + 1U < height; ++row) {
        if (row != 0U) {
            output.indices.push_back(static_cast<std::uint32_t>(
                (row + 1U) * width - 1U));
            output.indices.push_back(static_cast<std::uint32_t>(row * width));
        }
        for (std::size_t column = 0; column < width; ++column) {
            output.indices.push_back(static_cast<std::uint32_t>(
                row * width + column));
            output.indices.push_back(static_cast<std::uint32_t>(
                (row + 1U) * width + column));
        }
    }
    return output;
}

PanoRectPaddingParams buildPanoRectPaddingParams(
    std::int32_t textureHeight) noexcept {
    // commonSetup: 中的七个 NSNumber key 在 build 26798 都映射到 0；
    // objectForKeyedSubscript: 对未知 key 返回 nil，随后 intValue 仍为 0。
    switch (textureHeight) {
        case 1472:
        case 1920:
        case 2880:
        case 2976:
        case 3840:
        case 5632:
        case 5984:
        default:
            return {textureHeight, 0};
    }
}

PanoRectMaskFilenames resolvePanoRectMaskFilenames1145(
    const std::string& productVersion,
    const std::string& mask00Override,
    const std::string& mask01Override) {
    const char* default_mask00 = "101_mask_fisheye_91_8_l.png";
    const char* default_mask01 = "101_mask_fisheye_91_8_r.png";
    if (productVersion == "53.0.0") {
        default_mask00 = "default-mask-slave.png";
        default_mask01 = "default-mask-master.png";
    } else if (productVersion == "10.2.0" ||
               productVersion == "00.1.0") {
        default_mask00 = "102_mask_01.png";
        default_mask01 = "102_mask_00.png";
    }
    return {
        mask00Override.empty() ? default_mask00 : mask00Override,
        mask01Override.empty() ? default_mask01 : mask01Override,
    };
}

Result<std::vector<PanoMeshVertex>> buildEisStandardPanoRays(
    std::size_t width,
    std::size_t height) {
    auto count_result = checkedGridCount(width, height, "EIS CPU ray mesh");
    if (!count_result) {
        return std::move(count_result).error();
    }

    std::vector<PanoMeshVertex> rays(count_result.value());
    const float width_denominator = static_cast<float>(width - 1U);
    const float height_denominator = static_cast<float>(height - 1U);
    const double pi_promoted = static_cast<double>(kPiFloat);
    for (std::size_t row = 0; row < height; ++row) {
        const float vertical =
            static_cast<float>(row) / height_denominator;
        const float latitude = std::fma(
            vertical, kPiFloat, kNegativeHalfPiFloat);
        const float latitude_sine = std::sin(latitude);
        const float latitude_cosine = std::cos(latitude);
        for (std::size_t column = 0; column < width; ++column) {
            const float horizontal =
                static_cast<float>(column) / width_denominator;
            const double longitude_double = std::fma(
                static_cast<double>(horizontal) * 2.0,
                pi_promoted,
                -pi_promoted);
            const float longitude = static_cast<float>(longitude_double);
            const float longitude_sine = std::sin(longitude);
            const float longitude_cosine = std::cos(longitude);
            rays[row * width + column] = {
                latitude_cosine * longitude_sine,
                latitude_sine,
                latitude_cosine * longitude_cosine,
                1.0F,
            };
        }
    }
    return rays;
}

Result<EisDualCameraPanoRays> buildEisDualCameraPanoRays(
    std::size_t width,
    std::size_t height,
    std::int32_t panoLensType) {
    // 必须先拒绝未知 LensType，再按 W×H 分配标准射线。否则直接调用该 API
    // 时，一个非法枚举配合超大但仍在 32 位范围内的尺寸会先触发巨额分配，
    // 而不是按产品版本边界快速返回 unsupported。
    if (panoLensType < 0 || panoLensType > 3) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "Pano LensType 只支持 DJI Studio 1.1.45 已锁定的 0/1/2/3");
    }
    auto standard = buildEisStandardPanoRays(width, height);
    if (!standard) {
        return std::move(standard).error();
    }

    EisDualCameraPanoRays output;
    if (panoLensType == 0) {
        output.master = standard.value();
        output.slave = standard.value();
        return output;
    }

    const EisLensThetaTables1145& tables =
        eisLensThetaTables1145();
    const auto* mapped = selectLensThetaTable(
        tables, panoLensType);
    // 上方已验证 1..3；保留空指针防线，避免表选择器后续扩展时越界。
    if (mapped == nullptr) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "Pano LensType 的版本锁定角度表不存在");
    }

    output.master.resize(standard.value().size());
    output.slave.resize(standard.value().size());
    for (std::size_t index = 0; index < standard.value().size(); ++index) {
        const PanoMeshVertex& ray = standard.value()[index];
        output.master[index] = transformLensRay(
            ray, tables.common, *mapped, true);
        output.slave[index] = transformLensRay(
            ray, tables.common, *mapped, false);
    }
    return output;
}

static Result<EisDualCameraCpuMesh> buildCpuMesh(
    const EisCpuMeshOptions& options,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave, bool full_static_rows) {
    auto count_result = checkedGridCount(
        options.gridWidth, options.gridHeight, "EIS CPU texture mesh");
    if (!count_result) {
        return std::move(count_result).error();
    }
    if (options.sensorWidth < 2U || options.sensorHeight < 2U ||
        options.sensorWidth > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max()) ||
        options.sensorHeight > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "EIS sensor 宽高必须在 [2, INT32_MAX] 内");
    }
    if (options.panoLensType < 0 || options.panoLensType > 3) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "Pano LensType 只支持 DJI Studio 1.1.45 已锁定的 0/1/2/3");
    }
    if (options.cameraLensType !=
            EisCameraLensType::fTheta8 &&
        options.cameraLensType !=
            EisCameraLensType::unifiedCentral5) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "仅支持已锁定的 EIS CamLensType 5 与 8");
    }
    const std::size_t count = count_result.value();
    const Status master_status = validateCamera(
        master, options.cameraLensType, count, "master");
    if (!master_status) {
        return std::move(master_status).error();
    }
    const Status slave_status = validateCamera(
        slave, options.cameraLensType, count, "slave");
    if (!slave_status) {
        return std::move(slave_status).error();
    }

    // Projection rays depend only on the grid and lens mapping, never on the
    // frame's rotations or temperature. Reuse them across rolling iterations.
    struct RayCache {
        std::size_t width=0,height=0;std::int32_t lens=-1;
        EisDualCameraPanoRays rays, cameraRays;
        EisExtrinsicMatrix3 masterExtrinsic, slaveExtrinsic;
        bool cameraRaysValid = false;
    };
    static thread_local RayCache cache;
    EisDualCameraPanoRays uncached;
    const EisDualCameraPanoRays* rays=nullptr;
    if(cache.width==options.gridWidth&&cache.height==options.gridHeight&&cache.lens==options.panoLensType){
        rays=&cache.rays;
    } else {
        auto built=buildEisDualCameraPanoRays(options.gridWidth,options.gridHeight,options.panoLensType);
        if(!built)return std::move(built).error();
        if(count<=262144){
            cache.width=options.gridWidth;cache.height=options.gridHeight;cache.lens=options.panoLensType;
            cache.rays=std::move(built).value();rays=&cache.rays;
            cache.cameraRaysValid=false;
        } else {uncached=std::move(built).value();rays=&uncached;}
    }

    // Cache only the rounded extrinsic result. Slice rotation remains a separate
    // operation, preserving the original double FMA -> float -> float FMA order.
    // Bitwise keys distinguish signed zero and invalidate when calibration changes.
    const bool extrinsicApplied = rays == &cache.rays;
    if (extrinsicApplied) {
        auto same = [](const EisExtrinsicMatrix3& a, const EisExtrinsicMatrix3& b) {
            return std::memcmp(a.rowMajor.data(), b.rowMajor.data(), sizeof(double) * a.rowMajor.size()) == 0;
        };
        if (!cache.cameraRaysValid || !same(cache.masterExtrinsic, master.extrinsic) ||
            !same(cache.slaveExtrinsic, slave.extrinsic)) {
            cache.cameraRays.master.resize(count);
            cache.cameraRays.slave.resize(count);
            for (std::size_t i = 0; i < count; ++i) {
                cache.cameraRays.master[i] = applyExtrinsic(cache.rays.master[i], master.extrinsic);
                cache.cameraRays.slave[i] = applyExtrinsic(cache.rays.slave[i], slave.extrinsic);
            }
            cache.masterExtrinsic = master.extrinsic;
            cache.slaveExtrinsic = slave.extrinsic;
            cache.cameraRaysValid = true;
        }
        rays = &cache.cameraRays;
    }

    EisDualCameraCpuMesh output;
    output.width = options.gridWidth;
    output.height = options.gridHeight;
    output.master.resize(count);
    output.slave.resize(count);
    output.masterRowBegin = static_cast<std::size_t>(
        static_cast<double>(options.gridHeight) * 0.35);
    output.masterRowEnd = options.gridHeight;
    output.slaveRowBegin = 0U;
    output.slaveRowEnd = static_cast<std::size_t>(
        static_cast<double>(options.gridHeight) * 0.65);

    // 产品先用 scvtf 写入 float，再提升成 double 参与除法。直接从整数转 double
    // 会在 sensor 尺寸超过 2^24 时绕过产品的 binary32 舍入。
    const double sensor_width_minus_one = static_cast<double>(
        static_cast<float>(options.sensorWidth - 1U));
    const double sensor_height_minus_one = static_cast<double>(
        static_cast<float>(options.sensorHeight - 1U));
    Status status = fillCameraCoordinates(
        rays->master, options.gridWidth,
        full_static_rows ? 0U : output.masterRowBegin, output.masterRowEnd,
        sensor_width_minus_one, sensor_height_minus_one,
        options.cameraLensType, master, output.master, extrinsicApplied);
    if (!status) {
        return std::move(status).error();
    }
    status = fillCameraCoordinates(
        rays->slave, options.gridWidth,
        output.slaveRowBegin, full_static_rows ? options.gridHeight : output.slaveRowEnd,
        sensor_width_minus_one, sensor_height_minus_one,
        options.cameraLensType, slave, output.slave, extrinsicApplied);
    if (!status) {
        return std::move(status).error();
    }
    return output;
}

Result<EisDualCameraCpuMesh> buildEisDualCameraCpuMesh(
    const EisCpuMeshOptions& options,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave) {
    return buildCpuMesh(options, master, slave, false);
}

Result<std::vector<std::int32_t>> buildEisPanoRollingRotationIndices(
    const std::vector<PanoMeshTexCoord>& projectedUv,
    const EisPanoRollingIndexOptions& options) {
    if (projectedUv.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "Pano rolling 索引输入不能为空");
    }
    if (options.sourceHeight == 0U || options.sliceCount == 0U ||
        options.sourceHeight > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max()) ||
        options.sliceCount > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "Pano rolling source height 与 slice count 必须在产品 32 位范围内");
    }

    const float source_scale = static_cast<float>(
        options.sourceHeight - 1U);
    const float offset = static_cast<float>(options.sliceOffset);
    const std::int32_t last = static_cast<std::int32_t>(
        options.sliceCount - 1U);
    std::vector<std::int32_t> indices(projectedUv.size());
    for (std::size_t index = 0; index < projectedUv.size(); ++index) {
        const float vertical = projectedUv[index].v;
        const float raw = std::fma(vertical, source_scale, offset);
        // AArch64 fcvtzs 对 NaN 产生 0，对溢出值饱和；随后的 max/min clamp
        // 因而得到以下结果。先分支还能避免 C++ 非有限 float 转 int 的未定义行为。
        if (std::isnan(raw) || raw <= 0.0F) {
            indices[index] = 0;
        } else if (raw >= static_cast<float>(last)) {
            indices[index] = last;
        } else {
            // raw 已被范围检查约束到 int32 正区间；转换即产品 fcvtzs 的向零截断。
            indices[index] = static_cast<std::int32_t>(raw);
        }
    }
    return indices;
}

Result<EisDualCameraCpuMesh> refineEisPanoRollingCpuMesh(
    const EisCpuMeshOptions& meshOptions,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave,
    const EisDualCameraCpuMesh& staticMesh,
    std::size_t iterationCount,
    const EisPanoRollingIndexOptions& indexOptions) {
    auto count_result = checkedGridCount(
        meshOptions.gridWidth,
        meshOptions.gridHeight,
        "Pano rolling CPU mesh");
    if (!count_result) {
        return std::move(count_result).error();
    }
    const std::size_t count = count_result.value();
    const std::size_t master_begin = static_cast<std::size_t>(
        static_cast<double>(meshOptions.gridHeight) * 0.35);
    const std::size_t slave_end = static_cast<std::size_t>(
        static_cast<double>(meshOptions.gridHeight) * 0.65);
    if (staticMesh.width != meshOptions.gridWidth ||
        staticMesh.height != meshOptions.gridHeight ||
        staticMesh.master.size() != count ||
        staticMesh.slave.size() != count ||
        staticMesh.masterRowBegin != master_begin ||
        staticMesh.masterRowEnd != meshOptions.gridHeight ||
        staticMesh.slaveRowBegin != 0U ||
        staticMesh.slaveRowEnd != slave_end) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "Pano rolling static mesh 的尺寸或 master/slave 活动行不符合产品布局");
    }
    if (iterationCount != 1U && iterationCount != 3U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "Pano rolling 只接受产品有效的 1 轮或 3 轮迭代");
    }
    if (master.rotations.size() != indexOptions.sliceCount ||
        slave.rotations.size() != indexOptions.sliceCount) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "Pano rolling 两颗相机的切片旋转数量必须等于 sliceCount");
    }

    EisDualCameraCpuMesh current = staticMesh;
    EisCpuCameraParameters rolling_master = master;
    EisCpuCameraParameters rolling_slave = slave;
    for (std::size_t iteration = 0; iteration < iterationCount; ++iteration) {
        auto master_indices = buildEisPanoRollingRotationIndices(
            current.master, indexOptions);
        if (!master_indices) {
            return std::move(master_indices).error();
        }
        auto slave_indices = buildEisPanoRollingRotationIndices(
            current.slave, indexOptions);
        if (!slave_indices) {
            return std::move(slave_indices).error();
        }
        rolling_master.rotationIndices =
            std::move(master_indices).value();
        rolling_slave.rotationIndices =
            std::move(slave_indices).value();

        auto next = buildEisDualCameraCpuMesh(
            meshOptions, rolling_master, rolling_slave);
        if (!next) {
            return std::move(next).error();
        }

        // computeMeshData 每轮只覆盖各相机活动行；范围外保留静态/上一轮 UV。
        for (std::size_t row = master_begin;
             row < meshOptions.gridHeight;
             ++row) {
            const std::size_t begin = row * meshOptions.gridWidth;
            std::copy_n(
                next.value().master.begin() +
                    static_cast<std::ptrdiff_t>(begin),
                meshOptions.gridWidth,
                current.master.begin() + static_cast<std::ptrdiff_t>(begin));
        }
        for (std::size_t row = 0; row < slave_end; ++row) {
            const std::size_t begin = row * meshOptions.gridWidth;
            std::copy_n(
                next.value().slave.begin() +
                    static_cast<std::ptrdiff_t>(begin),
                meshOptions.gridWidth,
                current.slave.begin() + static_cast<std::ptrdiff_t>(begin));
        }
    }
    return current;
}

EisPanoRollingLevel resolveEisPanoRollingLevel(
    std::int32_t requestedLevel,
    std::int32_t videoMode) noexcept {
    if (videoMode == 4 || requestedLevel == 2) {
        return EisPanoRollingLevel::staticCache;
    }
    if (requestedLevel == 1) {
        return EisPanoRollingLevel::oneIteration;
    }
    return EisPanoRollingLevel::threeIterations;
}

void resetEisPanoRollingCpuMeshState(
    EisPanoRollingCpuMeshState& state) noexcept {
    state.masterStaticCached = false;
    state.slaveStaticCached = false;
    state.level2StaticMesh = {};
}

Result<EisDualCameraCpuMesh> updateEisPanoRollingCpuMesh(
    EisPanoRollingCpuMeshState& state,
    const EisCpuMeshOptions& meshOptions,
    const EisCpuCameraParameters& master,
    const EisCpuCameraParameters& slave,
    std::int32_t requestedLevel,
    std::int32_t videoMode,
    const EisPanoRollingIndexOptions& indexOptions) {
    const EisPanoRollingLevel effective_level =
        resolveEisPanoRollingLevel(requestedLevel, videoMode);

    if (effective_level == EisPanoRollingLevel::staticCache &&
        state.masterStaticCached && state.slaveStaticCached) {
        // 产品在 cache 命中时只按固定 EisBase 网格字节数 memcpy；不会读取
        // 本帧 frame、温度、旋转或 level，也不会重新校验 intrinsic。
        return state.level2StaticMesh;
    }

    const EisCpuCameraParameters static_master =
        staticCameraParameters(master);
    const EisCpuCameraParameters static_slave =
        staticCameraParameters(slave);
    // Rolling starts with a full static mesh; level 2 has only active rows.
    auto staticMesh = buildCpuMesh(
        meshOptions, static_master, static_slave,
        effective_level != EisPanoRollingLevel::staticCache);
    if (!staticMesh) {
        return std::move(staticMesh).error();
    }

    if (effective_level == EisPanoRollingLevel::staticCache) {
        // 主、从相机在产品中分别占用 +0x680/+0x678。正式 Pano caller 对
        // 同一帧依次请求两颗相机；这里一次构建成对结果，但仍独立保留两份
        // 捕获标志和缓冲，避免后续把一颗相机的缓存错误复用于另一颗。
        if (!state.masterStaticCached) {
            state.level2StaticMesh.width = staticMesh.value().width;
            state.level2StaticMesh.height = staticMesh.value().height;
            state.level2StaticMesh.masterRowBegin =
                staticMesh.value().masterRowBegin;
            state.level2StaticMesh.masterRowEnd =
                staticMesh.value().masterRowEnd;
            state.level2StaticMesh.master = staticMesh.value().master;
            state.masterStaticCached = true;
        }
        if (!state.slaveStaticCached) {
            state.level2StaticMesh.width = staticMesh.value().width;
            state.level2StaticMesh.height = staticMesh.value().height;
            state.level2StaticMesh.slaveRowBegin =
                staticMesh.value().slaveRowBegin;
            state.level2StaticMesh.slaveRowEnd =
                staticMesh.value().slaveRowEnd;
            state.level2StaticMesh.slave = staticMesh.value().slave;
            state.slaveStaticCached = true;
        }
        return state.level2StaticMesh;
    }

    const std::size_t iterationCount =
        effective_level == EisPanoRollingLevel::oneIteration
        ? 1U
        : 3U;
    return refineEisPanoRollingCpuMesh(
        meshOptions,
        master,
        slave,
        staticMesh.value(),
        iterationCount,
        indexOptions);
}

}  // namespace pano::recipes::studio1211
