// 七张逐列补偿表的槽位与打包格式。
//
// 这个用例钉的不是数值，是**编号**。补偿表接错一格不会报错：host 适配会把它拆
// 成错位的二十行，两个 GPU 适配会把它绑到错位的纹理编号上，画面只是某一路或某
// 一个通道的补偿失效。GLES 适配第一版就是这么错的——mean_gray 绑成了
// edgeFactor00、edgeAlpha 整个丢掉，直到把板子上的输出逐半字比出来才看见。
//
// 所以这里的做法是：打包一次，再用 `host_compute.cpp` 拆表时用的**同一张
// (表, 通道, 通道数) 映射**拆回来，要求逐位取回原来的十八行。映射写错、通道数
// 写错、某一张表少建，都会让某一行取不回来。

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "pano/recipes/studio1211/compensation_tables.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
using pano::ColumnCompensationView;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::size_t kFactorWidth = 64U;
constexpr std::int32_t kAlphaHeight = 12;
constexpr std::int32_t kEdgeAlphaHeight = 9;

// 十八行，逐列各不相同。**常数行会让"列索引接错了"不可观测**，同一个常数用在
// 两行上会让"两路接反了"也不可观测。
struct Payload {
    std::vector<float> rows[18];
};

Payload makePayload() {
    Payload payload;
    const auto fill = [](std::vector<float>* values, std::size_t count,
                         float base, float step) {
        values->resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            (*values)[index] = base + step * static_cast<float>(index);
        }
    };
    fill(&payload.rows[0], kFactorWidth, 0.80F, 0.0010F);   // y00
    fill(&payload.rows[1], kFactorWidth, 0.90F, 0.0005F);   // cr00
    fill(&payload.rows[2], kFactorWidth, 1.10F, -0.0004F);  // cb00
    fill(&payload.rows[3], kFactorWidth, 1.20F, -0.0009F);  // y01
    fill(&payload.rows[4], kFactorWidth, 1.05F, 0.0003F);   // cr01
    fill(&payload.rows[5], kFactorWidth, 0.85F, 0.0006F);   // cb01
    fill(&payload.rows[6], static_cast<std::size_t>(kAlphaHeight), 0.10F,
         0.05F);  // alpha00
    fill(&payload.rows[7], static_cast<std::size_t>(kAlphaHeight), 0.20F,
         0.04F);  // alpha01
    fill(&payload.rows[8], kFactorWidth, 0.40F, 0.0007F);   // mean_gray00
    fill(&payload.rows[9], kFactorWidth, 0.60F, -0.0008F);  // mean_gray01
    fill(&payload.rows[10], kFactorWidth, 0.020F, 0.00004F);   // edge_y_00
    fill(&payload.rows[11], kFactorWidth, -0.010F, 0.00002F);  // edge_cr_00
    fill(&payload.rows[12], kFactorWidth, 0.030F, -0.00003F);  // edge_cb_00
    fill(&payload.rows[13], kFactorWidth, -0.015F, 0.00005F);  // edge_y_01
    fill(&payload.rows[14], kFactorWidth, 0.025F, -0.00001F);  // edge_cr_01
    fill(&payload.rows[15], kFactorWidth, -0.020F, 0.00006F);  // edge_cb_01
    fill(&payload.rows[16], static_cast<std::size_t>(kEdgeAlphaHeight), 0.25F,
         0.03F);  // edge_alpha_00
    fill(&payload.rows[17], static_cast<std::size_t>(kEdgeAlphaHeight), 0.75F,
         -0.02F);  // edge_alpha_01
    return payload;
}

ColumnCompensationView viewOf(const Payload& payload) {
    ColumnCompensationView compensation;
    compensation.factorWidth = kFactorWidth;
    compensation.extAlphaHeight = kAlphaHeight;
    compensation.edgeExtAlphaHeight = kEdgeAlphaHeight;
    compensation.master = {payload.rows[0], payload.rows[1], payload.rows[2]};
    compensation.slave = {payload.rows[3], payload.rows[4], payload.rows[5]};
    compensation.alphas = {payload.rows[6], payload.rows[7]};
    compensation.meanGray = {payload.rows[8], payload.rows[9]};
    compensation.edgeMaster = {payload.rows[10], payload.rows[11],
                               payload.rows[12]};
    compensation.edgeSlave = {payload.rows[13], payload.rows[14],
                              payload.rows[15]};
    compensation.edgeAlphas = {payload.rows[16], payload.rows[17]};
    return compensation;
}

// `plugins/recipes/studio1211/src/host_compute.cpp` 里那张 `slots[]` 的抄本。
// **这是断言，不是引用**：它是另一条独立写下的事实，两边分叉时这个用例失败。
struct Unpack {
    int row;
    unsigned table;
    unsigned channel;
    unsigned channels;
};

constexpr Unpack kUnpack[18] = {
    {0, 0U, 0U, 4U},  {1, 0U, 1U, 4U},  {2, 0U, 2U, 4U},
    {3, 1U, 0U, 4U},  {4, 1U, 1U, 4U},  {5, 1U, 2U, 4U},
    {6, 2U, 0U, 2U},  {7, 2U, 1U, 2U},
    {8, 3U, 0U, 2U},  {9, 3U, 1U, 2U},
    {10, 4U, 0U, 4U}, {11, 4U, 1U, 4U}, {12, 4U, 2U, 4U},
    {13, 5U, 0U, 4U}, {14, 5U, 1U, 4U}, {15, 5U, 2U, 4U},
    {16, 6U, 0U, 2U}, {17, 6U, 1U, 2U},
};

}  // namespace

int main() {
    std::printf("studio1211 的七张逐列补偿表\n");

    const Payload payload = makePayload();
    const ColumnCompensationView compensation = viewOf(payload);
    check(compensation.validate().operator bool(), "补偿视图通过契约校验");

    // —— 槽位编号 ——
    //
    // 十个图输入：slave、master、seam，然后七张表。mean_gray 是 images[6]，
    // 不是最后一张——这正是 GLES 适配错过的那一格。
    check(recipe::kCompensationTableCount == 7U, "七张表");
    check(recipe::cylinderCpstImageIndex(
              recipe::CompensationTableSlot::factor00) == 3U,
          "factor00 是 images[3]");
    check(recipe::cylinderCpstImageIndex(
              recipe::CompensationTableSlot::alpha) == 5U,
          "alpha 是 images[5]");
    check(recipe::cylinderCpstImageIndex(
              recipe::CompensationTableSlot::meanGray) == 6U,
          "mean_gray 是 images[6]");
    check(recipe::cylinderCpstImageIndex(
              recipe::CompensationTableSlot::edgeFactor00) == 7U,
          "edgeFactor00 是 images[7]");
    check(recipe::cylinderCpstImageIndex(
              recipe::CompensationTableSlot::edgeAlpha) == 9U,
          "edgeAlpha 是 images[9]");

    // —— 形状 ——
    auto packed = recipe::packCompensationTables(compensation);
    if (!packed) {
        check(false, "打包失败：" + packed.error().message());
        return 1;
    }
    const recipe::PackedColumnCompensation& tables = packed.value();
    const unsigned expectedChannels[7] = {4U, 4U, 2U, 2U, 4U, 4U, 2U};
    const std::uint32_t expectedWidth[7] = {
        kFactorWidth, kFactorWidth, static_cast<std::uint32_t>(kAlphaHeight),
        kFactorWidth, kFactorWidth, kFactorWidth,
        static_cast<std::uint32_t>(kEdgeAlphaHeight)};
    for (unsigned index = 0; index < 7U; ++index) {
        const std::string label = std::string("表 ") + std::to_string(index) +
                                  "（" + tables.specs[index].name + "）";
        check(tables.specs[index].channels == expectedChannels[index],
              label + " 的通道数");
        check(tables.specs[index].width == expectedWidth[index],
              label + " 的宽度");
        check(!tables.specs[index].placeholder, label + " 不是占位");
        check(tables.values[index].size() ==
                  static_cast<std::size_t>(expectedWidth[index]) *
                      expectedChannels[index],
              label + " 的 float 个数");
        check(tables.descriptors[index].width == expectedWidth[index] &&
                  tables.descriptors[index].height == 1U &&
                  tables.descriptors[index].sample == pano::SampleType::float32 &&
                  tables.descriptors[index].bitsPerSample == 32U,
              label + " 的描述符");
        check(tables.descriptors[index].channels ==
                  (expectedChannels[index] == 4U ? pano::ChannelOrder::rgba
                                                 : pano::ChannelOrder::rg),
              label + " 的通道序");
    }

    // —— 拆回来 ——
    //
    // 十八行逐位取回。取不回来说明打包顺序与 host 适配拆表的顺序分叉了。
    unsigned recovered = 0;
    for (const Unpack& slot : kUnpack) {
        const std::vector<float>& row = payload.rows[slot.row];
        const std::vector<float>& table = tables.values[slot.table];
        check(tables.specs[slot.table].channels == slot.channels,
              "行 " + std::to_string(slot.row) + " 的通道数与打包一致");
        bool same = table.size() == row.size() * slot.channels;
        for (std::size_t index = 0; same && index < row.size(); ++index) {
            same = table[index * slot.channels + slot.channel] == row[index];
        }
        check(same, "行 " + std::to_string(slot.row) + " 逐位取回");
        if (same) ++recovered;
    }
    check(recovered == 18U, "十八行全部取回");

    // 反向：**按错一格就该取不回来**。少了这一条，上面十八条在"打包全是 0 而
    // payload 也全是 0"一类的空洞情形下会一起通过。
    {
        const std::vector<float>& meanGrayTable =
            tables.values[static_cast<unsigned>(
                recipe::CompensationTableSlot::meanGray)];
        const std::vector<float>& edgeTable =
            tables.values[static_cast<unsigned>(
                recipe::CompensationTableSlot::edgeFactor00)];
        bool differs = false;
        for (std::size_t index = 0; index < kFactorWidth; ++index) {
            if (meanGrayTable[index * 2U] != edgeTable[index * 4U]) {
                differs = true;
                break;
            }
        }
        check(differs, "mean_gray 与 edgeFactor00 的内容不同（错位可观测）");
        bool nonZero = false;
        for (const float value : meanGrayTable) {
            if (value != 0.0F) {
                nonZero = true;
                break;
            }
        }
        check(nonZero, "mean_gray 表不是全零");
    }

    // 两路接反了也该可观测。
    {
        ColumnCompensationView swapped = compensation;
        swapped.master = compensation.slave;
        swapped.slave = compensation.master;
        auto other = recipe::packCompensationTables(swapped);
        check(other.hasValue(), "两路对调后仍然能打包");
        if (other) {
            check(other.value().values[0] != tables.values[0] &&
                      other.value().values[1] != tables.values[1],
                  "两路对调后 factor00/factor01 的字节不同");
        }
    }

    // —— 不参与的那几张仍然要建 ——
    //
    // 少建一张不会报错，只会让后面每一张的绑定编号错位一位。
    {
        ColumnCompensationView minimal;
        minimal.factorWidth = kFactorWidth;
        minimal.master = {payload.rows[0], payload.rows[1], payload.rows[2]};
        minimal.slave = {payload.rows[3], payload.rows[4], payload.rows[5]};
        check(minimal.validate().operator bool(), "只有因子的视图也合法");
        auto bare = recipe::packCompensationTables(minimal);
        if (!bare) {
            check(false, "最小视图打包失败：" + bare.error().message());
        } else {
            const recipe::PackedColumnCompensation& t = bare.value();
            check(t.values.size() == 7U, "最小视图仍然是七张表");
            check(t.specs[2].placeholder && t.specs[2].width == 1U,
                  "alpha 退成 1 宽占位");
            check(t.specs[3].placeholder && t.specs[3].width == kFactorWidth,
                  "mean_gray 是占位但保持因子宽度");
            check(t.specs[4].placeholder && t.specs[4].width == 1U &&
                      t.specs[5].placeholder && t.specs[5].width == 1U &&
                      t.specs[6].placeholder && t.specs[6].width == 1U,
                  "三张边缘表退成 1 宽占位");
            check(!t.specs[0].placeholder && !t.specs[1].placeholder,
                  "两张因子表不是占位");
            bool allZero = true;
            for (unsigned index = 2; index < 7U; ++index) {
                for (const float value : t.values[index]) {
                    if (value != 0.0F) allZero = false;
                }
            }
            check(allZero, "五张占位表的内容是零");
            // 正向对照：因子表仍然带着数值。否则"全零"可能只说明打包整体失效。
            bool factorVaries = false;
            for (std::size_t index = 1; index < kFactorWidth; ++index) {
                if (t.values[0][index * 4U] != t.values[0][0]) factorVaries = true;
            }
            check(factorVaries, "最小视图里的因子表逐列变化");
        }
    }

    // —— 拒绝 ——
    {
        ColumnCompensationView broken = compensation;
        std::vector<float> shortRow(kFactorWidth - 1U, 1.0F);
        broken.master = {shortRow, payload.rows[1], payload.rows[2]};
        auto result = recipe::packCompensationTables(broken);
        check(!result, "短了一列的因子被拒绝");
    }
    {
        ColumnCompensationView broken = compensation;
        std::vector<float> withNan(payload.rows[0]);
        withNan[3] = std::nanf("");
        broken.master = {withNan, payload.rows[1], payload.rows[2]};
        auto result = recipe::packCompensationTables(broken);
        check(!result, "含 NaN 的因子被拒绝");
    }
    {
        ColumnCompensationView broken = compensation;
        broken.factorWidth = 0;
        auto result = recipe::packCompensationTables(broken);
        check(!result, "零宽的补偿被拒绝");
    }

    if (failures == 0) {
        std::printf("  七张表的槽位、形状与打包格式全部一致\n");
    }
    return failures == 0 ? 0 : 1;
}
