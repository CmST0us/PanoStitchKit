#pragma once

// `cylinder_cpst` 的七张逐列补偿表：**槽位顺序**与**打包格式**的唯一一份定义。
//
// 为什么要单独一个文件：这七张表在四个地方被按下标取用——host 适配把它们拆回
// 二十行、Metal 适配把它们绑成十个纹理编号、GLES 适配同样、两个用例各自造一套
// 测试数据。顺序错一格**不会报错**，只会让补偿加到别的通道上。这不是假想的风险：
// GLES 适配第一版把 mean_gray 绑成了 edgeFactor00、把 edgeAlpha 整个丢掉，板子上
// 表现为 32768 个半字里 7166 个不同（边缘补偿那一片），只有把参考图逐半字比出来
// 才看得见。
//
// 所以这里既给槽位枚举，也给打包实现。上传属于 provider（要 pool 与 access），
// 这一层只负责"哪一张、多宽、几个通道、字节怎么排"。
//
// ## 十个图输入里的位置
//
// `cylinder_cpst` 的图输入是 slave、master、seam，然后才是这七张表，所以
// 表 i 的图输入下标是 `3 + i`。`cylinderCpstImageIndex()` 是这句话的唯一出处。
//
// ## 不参与的那几张仍然要建
//
// `extAlphaHeight == 0` / `edgeExtAlphaHeight == 0` 表示那一路不参与，但纹理
// 还得建成 1 宽的占位——少一张会让后面每一张的绑定编号错位，而错位不报错。
// mean_gray 更特殊：两个着色器都不读它（Metal 里明确 `(void)mean_gray;`），
// 它纯粹是为了占住编号而存在。

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/contracts/column_compensation.hpp"
#include "pano/contracts/image.hpp"

namespace pano::recipes::studio1211 {

// 七张表的槽位。**数值就是顺序**，不要重排。
enum class CompensationTableSlot : unsigned {
    factor00 = 0,      // master 的 y / cr / cb
    factor01 = 1,      // slave 的 y / cr / cb
    alpha = 2,         // 两路的主 alpha
    meanGray = 3,      // 两路的平均灰度；着色器不读，只占编号
    edgeFactor00 = 4,  // master 的边缘 y / cr / cb
    edgeFactor01 = 5,  // slave 的边缘 y / cr / cb
    edgeAlpha = 6,     // 两路的边缘 alpha
};

constexpr std::size_t kCompensationTableCount = 7U;

// 七张表之前的那三张图（slave、master、seam）。
constexpr unsigned kCylinderCpstFirstTableInput = 3U;

// 某一张表在 `cylinder_cpst` 十个图输入里的下标。
constexpr unsigned cylinderCpstImageIndex(CompensationTableSlot slot) noexcept {
    return kCylinderCpstFirstTableInput + static_cast<unsigned>(slot);
}

// 某一张表占几个通道。**只看槽位，不看内容**：三通道因子占 4 个通道（第四个
// 不用），两路 alpha 占 2 个。适配层验收输入描述符时用的就是这一份。
constexpr unsigned compensationTableChannels(
    CompensationTableSlot slot) noexcept {
    switch (slot) {
        case CompensationTableSlot::factor00:
        case CompensationTableSlot::factor01:
        case CompensationTableSlot::edgeFactor00:
        case CompensationTableSlot::edgeFactor01:
            return 4U;
        case CompensationTableSlot::alpha:
        case CompensationTableSlot::meanGray:
        case CompensationTableSlot::edgeAlpha:
            break;
    }
    return 2U;
}

// 某一张表的名字。诊断与缓存槽名用。
constexpr const char* compensationTableName(
    CompensationTableSlot slot) noexcept {
    switch (slot) {
        case CompensationTableSlot::factor00: return "factor00";
        case CompensationTableSlot::factor01: return "factor01";
        case CompensationTableSlot::alpha: return "alpha";
        case CompensationTableSlot::meanGray: return "mean_gray";
        case CompensationTableSlot::edgeFactor00: return "edge_factor00";
        case CompensationTableSlot::edgeFactor01: return "edge_factor01";
        case CompensationTableSlot::edgeAlpha: break;
    }
    return "edge_alpha";
}

// 一张表的形状。
struct CompensationTableSpec {
    // 诊断与缓存槽名用，例如 "factor00"。
    const char* name = "";
    // 4 或 2。三通道因子占 4 个通道（第四个不用），两路 alpha 占 2 个。
    unsigned channels = 0;
    // 采样数，也就是纹理宽度。不参与时是占位的 1。
    std::uint32_t width = 0;
    // 这一张是占位（那一路不参与）。占位表的内容不被着色器读。
    bool placeholder = false;
};

// 七张表的形状。只看宽度与参与标志，不看内容，所以不会失败。
std::array<CompensationTableSpec, kCompensationTableCount>
compensationTableSpecs(const ColumnCompensationView& compensation) noexcept;

// 一张表的图描述符：width×1 的 float32，rgba 或 rg。
ImageDescriptor compensationTableDescriptor(const CompensationTableSpec& spec);

// 打包一张表：`width * channels` 个 float，逐列交错。缺的通道是 0。
Result<std::vector<float>> packCompensationTable(
    const ColumnCompensationView& compensation, CompensationTableSlot slot);

// 七张表一次打包。描述符与数值同序，直接对应 `Oq101BindingResources::
// compensationTables`。
struct PackedColumnCompensation {
    std::array<CompensationTableSpec, kCompensationTableCount> specs{};
    std::array<ImageDescriptor, kCompensationTableCount> descriptors{};
    std::array<std::vector<float>, kCompensationTableCount> values{};
};

Result<PackedColumnCompensation> packCompensationTables(
    const ColumnCompensationView& compensation);

}  // namespace pano::recipes::studio1211
