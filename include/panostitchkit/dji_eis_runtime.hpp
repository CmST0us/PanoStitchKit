#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct DjiVideoMetadata;

// DJI Studio 1.1.45 私有 EIS 返回的 double 3×3。原生数组按 row-major
// 排列；该类型刻意不复用列主序 Mat3，避免调用方无意中转置 D 或 E。
struct DjiEisRuntimeMatrix3 {
    std::array<double, 9> row_major{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};

    double operator()(int row, int column) const noexcept {
        return row_major[static_cast<std::size_t>(row * 3 + column)];
    }
};

struct DjiEisRuntimeFrameMatrices {
    std::size_t frame_index = 0U;
    // 当前方向模式的正式输出 D。字段名为兼容既有调用方保留：默认值来自
    // EisGetMatrixForDirection(frame0)，仅 direction_lock_enabled=true 时来自
    // EisGetMatrixForDirectionLock(当前帧)。
    DjiEisRuntimeMatrix3 direction_lock;
    // EisGetMatrixForEisAndHorizontal 的正式输出 E。
    DjiEisRuntimeMatrix3 eis_and_horizontal;
    // Studio cylinder/sphere 交给 Metal M*d 的数学矩阵：
    // (C^T*(D*E)*C)^T，C=[[0,0,1],[0,-1,0],[1,0,0]]。末尾
    // 转置来自 wrapper row-major 连续值被原样解释为 GLK/Metal 列。
    DjiEisRuntimeMatrix3 studio_view;
};

struct DjiEisRuntimeOptions {
    // 非空时显式选择经过版本验签的派生 bundle；为空时从 1.1.45 资源包
    // runtime/PanoPreview.full.bundle 解析。未知 SHA-256 一律拒绝。
    std::string bundle_path;
    std::string resource_root;

    // 正式普通全景为 VideoResource=0、VideoMode=0。当前 Host 只验证这条
    // OQ101 路径，其他值不开放猜测性覆盖。
    std::int32_t camera_direction = 0;

    // DJI Studio 普通全景的 panorama.direction_lock 缺省为 0：方向锚严格
    // 取 getFrameMetaEx(0)，即第 0 帧融合姿态及其时序字段。只有显式开启后
    // 才进入有状态 DirectionLock 分支；不能用它代替普通导出的缺省方向。
    bool direction_lock_enabled = false;
};

// 可选的 DJI Studio 1.1.45 arm64 Runtime Host。它直接调用版本锁定二进制，
// 不以可移植近似冒充正式 D/E。初始化会验证 OSV schema、全部必要元数据、
// 标定、Mach-O SHA-256 和导出 ABI；任何缺项均 fail-closed。
//
// matrices() 只允许从 0 开始严格递增调用。缺省方向矩阵每帧都严格使用
// frame0 的 fusion vector/timestamp/exposure/frameTimestamp/ImuVsyncPos/offset，
// 因此 D0 固定；ImuVsyncPos 缺省按 proto3 语义取相位 0，绝不回退到
// DeviceAttitude.vsync 累计计数。E 仍按当前帧计算。DirectionLock 模式还会
// 维护跨帧状态，并按容器 PTS（微秒）的 [t-4000,t] 与 [t+1,t+4001]
// 查询动态 first-physical 窗口：
// 端点先最近邻映射到帧，再按半开帧区间展开其中全部物理姿态。metadata 必须
// 与 initialize() 使用的是同一片段，且在 Host 生命周期内保持有效。首次进入
// 私有 Runtime 后若本帧返回空指针或非有限矩阵，Host 会立即失效，必须 reset()
// 或重新 initialize()，不能用同一帧号重试可能已经推进的私有时序。
class DjiEisRuntimeHost {
public:
    DjiEisRuntimeHost();
    ~DjiEisRuntimeHost();

    DjiEisRuntimeHost(const DjiEisRuntimeHost&) = delete;
    DjiEisRuntimeHost& operator=(const DjiEisRuntimeHost&) = delete;
    DjiEisRuntimeHost(DjiEisRuntimeHost&&) noexcept;
    DjiEisRuntimeHost& operator=(DjiEisRuntimeHost&&) noexcept;

    Status initialize(const DjiVideoMetadata& metadata,
                      const DjiEisRuntimeOptions& options = {});

    Result<DjiEisRuntimeFrameMatrices> matrices(
        const DjiVideoMetadata& metadata,
        std::size_t frame_index);

    void reset() noexcept;
    bool ready() const noexcept;
    std::size_t nextFrameIndex() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
