#pragma once

// 把两路输入按网格重映射到全景时，provider 需要的输入视图。
//
// 为什么这属于契约层：网格由**配方**产生（哪一代固件、哪种镜头模型、行区间
// 怎么分），由**provider**消费（上传成顶点缓冲再光栅化）。两边都不该认识对方
// ——配方不知道 GL 还是 Metal，provider 不知道 OQ101 还是 OQ102。
//
// 因此视图是**自描述**的：连网格拓扑（顶点位置与索引）都由调用方给出，
// provider 不去推导。旧实现里 GLES 后端直接调用 `buildDjiPanoRectCpuGrid`，
// 等于让平台层知道了配方的网格约定；那条依赖在这里被切断。

#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"

namespace pano {

// 两路（master = camera 0、slave = camera 1）共用同一套顶点与索引，各自一套
// UV。行区间表示每一路实际覆盖的网格行范围——两路在中间重叠，边缘各自留空。
struct WarpMeshView {
    std::size_t width = 0;
    std::size_t height = 0;

    // 顶点位置，每个顶点四个 float（clip space x/y/z/w），长度 width*height*4。
    std::span<const float> positions;
    // triangle strip 索引。
    std::span<const std::uint32_t> indices;
    // 每个顶点两个 float（u/v），长度各 width*height*2。
    std::span<const float> masterUv;
    std::span<const float> slaveUv;

    // 半开区间 [begin, end)。区间外的 UV 保持 (0,0)，由遮罩负责裁掉。
    std::size_t masterRowBegin = 0;
    std::size_t masterRowEnd = 0;
    std::size_t slaveRowBegin = 0;
    std::size_t slaveRowEnd = 0;

    Status validate() const;
};

// 单通道覆盖遮罩。
struct CoverageMaskView {
    std::size_t width = 0;
    std::size_t height = 0;
    // 每像素一个字节。长度必须精确等于 width*height——不接受行尾 padding，
    // 因为遮罩是解压产物，多出来的字节意味着解压出错而不是对齐。
    std::span<const std::uint8_t> samples;
    // true 时码值是 sRGB 编码的，采样必须先做 EOTF 再在线性域滤波。
    // 1.2.11 的 PNG 回退是**直接按码值采样**，两者不同，混用会让接缝亮度错。
    bool srgbEncoded = true;

    Status validate() const;
};

struct WarpMaskPair {
    // camera 0 / master。
    CoverageMaskView master;
    // camera 1 / slave。
    CoverageMaskView slave;

    Status validate() const;
};

}  // namespace pano
