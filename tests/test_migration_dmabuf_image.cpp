// 迁移等价性对照：新的 dmabuf 互操作与旧的 panostitchkit::DmaBufImage。
//
// 比较的是**判断**而不是数值：布局校验的接受/拒绝，以及身份判定的相同/不同。
// 这一层的价值全在拒绝上——放松一点，导入时就会读到分配之外的内存；身份判定
// 少比一项，缓存就会交出装着别人内容的纹理。两者都不报错。
//
// 随机布局刻意在合法边界两侧密集取样，而不是均匀乱撒：均匀随机几乎全是非法的，
// 那样"两边都拒绝"就成了平凡的一致。

#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/dma_buf_image.hpp"
#include "internal/dma_buf_identity.hpp"

#include <fcntl.h>
#include <unistd.h>

#include "pano/interop/dmabuf/allocation.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

std::shared_ptr<void> makeLease() {
    return std::shared_ptr<void>(new int(1), [](void* p) { delete static_cast<int*>(p); });
}

struct Pair {
    panostitchkit::DmaBufImage legacy;
    pano::interop::dmabuf::Image migrated;
};

// 同一组取值填进两种结构。字段逐个抄——漏掉的那个会保持默认值，随机取值下
// 必然让两边的判断分叉，所以这里不需要额外的断言来守它。
Pair makePair(std::mt19937& rng, const std::shared_ptr<void>& lease) {
    namespace dmabuf = pano::interop::dmabuf;
    static const panostitchkit::DmaBufPixelFormat legacyFormats[] = {
        panostitchkit::DmaBufPixelFormat::rgba8,
        panostitchkit::DmaBufPixelFormat::nv12,
        panostitchkit::DmaBufPixelFormat::nv15,
        panostitchkit::DmaBufPixelFormat::afbc_yuv420_10bit,
    };
    static const dmabuf::PixelFormat migratedFormats[] = {
        dmabuf::PixelFormat::rgba8, dmabuf::PixelFormat::nv12,
        dmabuf::PixelFormat::nv15, dmabuf::PixelFormat::afbcYuv420_10bit,
    };
    std::uniform_int_distribution<unsigned> pick(0, 3);
    const unsigned format = pick(rng);
    const bool afbc = format == 3U;

    // 在合法值附近取样：先算出"刚好合法"的一组，再在每一项上加一点扰动。
    std::uniform_int_distribution<unsigned> blocks(1, 8);
    std::uniform_int_distribution<int> jitter(-2, 2);
    // 存储尺寸**有时**取 8 的倍数而非 16 的倍数：AFBC 要求 16 对齐，永远喂
    // 16 的倍数会让那条检查形同虚设——反向验证时把 `&15` 改成 `&7` 一处都不
    // 失败，就是这么发现的。
    std::uniform_int_distribution<unsigned> alignment(0, 3);
    const unsigned step = alignment(rng) == 0U ? 8U : 16U;
    const std::uint32_t storageWidth = blocks(rng) * step;
    const std::uint32_t storageHeight = blocks(rng) * step;
    const std::uint32_t width = afbc
        ? storageWidth - static_cast<std::uint32_t>(2 * (int(blocks(rng)) % 3))
        : storageWidth;
    const std::uint32_t height = afbc
        ? storageHeight - static_cast<std::uint32_t>(2 * (int(blocks(rng)) % 3))
        : storageHeight;

    Pair pair;
    pair.legacy.fd = 3;
    pair.migrated.fd = 3;
    pair.legacy.lease = lease;
    pair.migrated.lease = lease;
    pair.legacy.width = pair.migrated.width = width;
    pair.legacy.height = pair.migrated.height = height;
    pair.legacy.storage_height = pair.migrated.storageHeight = storageHeight;
    pair.legacy.format = legacyFormats[format];
    pair.migrated.format = migratedFormats[format];

    if (afbc) {
        pair.legacy.storage_width = pair.migrated.storageWidth = storageWidth;
        const std::uint32_t crop = static_cast<std::uint32_t>(
            2 * (int(blocks(rng)) % 2));
        pair.legacy.crop_left = pair.migrated.cropLeft = crop;
        pair.legacy.crop_top = pair.migrated.cropTop = crop;
        const std::uint32_t stride =
            static_cast<std::uint32_t>(std::size_t(storageWidth) * 10U / 8U);
        pair.legacy.stride_bytes = pair.migrated.strideBytes =
            static_cast<std::uint32_t>(std::max(0, int(stride) + jitter(rng)));
        const auto count = std::size_t(storageWidth / 16U) * (storageHeight / 16U);
        const std::size_t minimum =
            ((count * 16U + 63U) & ~std::size_t(63U)) + count * 512U;
        pair.legacy.size_bytes = pair.migrated.sizeBytes =
            static_cast<std::size_t>(std::max<long long>(
                0, static_cast<long long>(minimum) + jitter(rng)));
    } else {
        std::size_t row = 0;
        std::size_t rows = storageHeight;
        switch (format) {
            case 0: row = std::size_t(width) * 4U; break;
            case 1: row = width; rows += storageHeight / 2U; break;
            default:
                row = (std::size_t(width) * 10U + 7U) / 8U;
                rows += storageHeight / 2U;
                break;
        }
        pair.legacy.stride_bytes = pair.migrated.strideBytes =
            static_cast<std::uint32_t>(std::max(0, int(row) + jitter(rng)));
        pair.legacy.size_bytes = pair.migrated.sizeBytes =
            static_cast<std::size_t>(std::max<long long>(
                0, static_cast<long long>(row * rows) + jitter(rng)));
    }
    return pair;
}

}  // namespace

int main() {
    constexpr unsigned kTrials = 3000;
    std::mt19937 rng(0x444D4142u);  // "DMAB"
    const std::shared_ptr<void> lease = makeLease();
    unsigned accepted = 0;
    unsigned rejected = 0;

    std::vector<Pair> pairs;
    pairs.reserve(kTrials);
    for (unsigned trial = 0; trial < kTrials; ++trial) {
        pairs.push_back(makePair(rng, lease));
        const auto& pair = pairs.back();
        const bool legacyOk = pair.legacy.validate().ok();
        const bool migratedOk = pair.migrated.validate().operator bool();
        check(legacyOk == migratedOk,
              "trial " + std::to_string(trial) + "：布局判断一致");
        if (legacyOk) ++accepted; else ++rejected;
    }
    // 两端都要真的出现过，否则"判断一致"是平凡的。
    check(accepted > 0, "确实有被接受的布局");
    check(rejected > 0, "确实有被拒绝的布局");

    // 身份判定：同一批样本两两比，两边必须给出同样的相同/不同。
    unsigned same = 0;
    unsigned different = 0;
    for (unsigned i = 0; i + 1 < 400U && i + 1 < pairs.size(); ++i) {
        for (unsigned j = i; j < i + 3U && j < pairs.size(); ++j) {
            const bool legacySame = panostitchkit::internal::sameDmaBufImageIdentity(
                pairs[i].legacy, pairs[j].legacy);
            const bool migratedSame = pano::interop::dmabuf::sameIdentity(
                pairs[i].migrated, pairs[j].migrated);
            check(legacySame == migratedSame,
                  "identity " + std::to_string(i) + "/" + std::to_string(j) +
                      "：身份判断一致");
            if (legacySame) ++same; else ++different;
        }
    }
    check(same > 0, "确实有被判成同一块的样本");
    check(different > 0, "确实有被判成两块的样本");

    // 逐字段的单点改动：两两比较的样本往往同时差很多字段，漏比其中一项不会
    // 改变结论——反向验证时把 `cropTop` 的比较去掉，一处都不失败。所以这里
    // 每次**只改一个字段**，要求两边都判成"两块"。
    {
        Pair base = makePair(rng, lease);
        const struct {
            const char* name;
            void (*mutate)(Pair&);
        } mutations[] = {
            {"width", [](Pair& p) { p.legacy.width += 2; p.migrated.width += 2; }},
            {"height", [](Pair& p) { p.legacy.height += 2; p.migrated.height += 2; }},
            {"stride", [](Pair& p) { p.legacy.stride_bytes += 4; p.migrated.strideBytes += 4; }},
            {"storageHeight", [](Pair& p) { p.legacy.storage_height += 16; p.migrated.storageHeight += 16; }},
            {"sizeBytes", [](Pair& p) { p.legacy.size_bytes += 1; p.migrated.sizeBytes += 1; }},
            {"storageWidth", [](Pair& p) { p.legacy.storage_width += 16; p.migrated.storageWidth += 16; }},
            {"cropLeft", [](Pair& p) { p.legacy.crop_left += 2; p.migrated.cropLeft += 2; }},
            {"cropTop", [](Pair& p) { p.legacy.crop_top += 2; p.migrated.cropTop += 2; }},
            {"fd", [](Pair& p) { p.legacy.fd += 1; p.migrated.fd += 1; }},
            // 换成一个**确定不同**的格式：基准样本本身可能就是 nv12，写死
            // 成 nv12 会变成空操作，于是"改动之后不再是同一块"永远失败。
            {"format", [](Pair& p) {
                 const bool wasRgba =
                     p.legacy.format == panostitchkit::DmaBufPixelFormat::rgba8;
                 p.legacy.format = wasRgba
                     ? panostitchkit::DmaBufPixelFormat::nv12
                     : panostitchkit::DmaBufPixelFormat::rgba8;
                 p.migrated.format = wasRgba
                     ? pano::interop::dmabuf::PixelFormat::nv12
                     : pano::interop::dmabuf::PixelFormat::rgba8; }},
        };
        for (const auto& mutation : mutations) {
            Pair changed = base;
            mutation.mutate(changed);
            const bool legacySame =
                panostitchkit::internal::sameDmaBufImageIdentity(base.legacy,
                                                                 changed.legacy);
            const bool migratedSame = pano::interop::dmabuf::sameIdentity(
                base.migrated, changed.migrated);
            check(legacySame == migratedSame,
                  std::string("单点改动 ") + mutation.name + "：判断一致");
            check(!migratedSame,
                  std::string("单点改动 ") + mutation.name + " 之后不再是同一块");
        }
    }

    // lease 不同但描述字段完全相同：必须判成两块。fd 会被回收，只比描述会错。
    {
        const std::shared_ptr<void> other = makeLease();
        Pair a = makePair(rng, lease);
        Pair b = a;
        b.legacy.lease = other;
        b.migrated.lease = other;
        const bool legacySame = panostitchkit::internal::sameDmaBufImageIdentity(
            a.legacy, b.legacy);
        const bool migratedSame =
            pano::interop::dmabuf::sameIdentity(a.migrated, b.migrated);
        check(legacySame == migratedSame, "不同 lease 的判断一致");
        check(!legacySame, "描述相同但 lease 不同被判成两块");
    }

    // 分配身份与布局比较：旧实现把这两个判据藏在 GLES 后端的私有静态函数里，
    // 无法从外部调用，所以这里只能核对新实现的**语义**与旧代码写的一致——
    // 逐字段比较 fstat 的五项，以及布局的九项。两者的字段列表就是那段代码。
    {
        const char* path = "/tmp/pano_dmabuf_migration_probe";
        const int fd = ::open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (fd >= 0) {
            ::write(fd, "0123456789", 10);
            auto identity = pano::interop::dmabuf::allocationIdentity(fd);
            check(identity.operator bool(), "取到了分配身份");
            if (identity) {
                const int duplicated = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
                if (duplicated >= 0) {
                    auto other = pano::interop::dmabuf::allocationIdentity(duplicated);
                    check(other.operator bool() &&
                              pano::interop::dmabuf::sameAllocation(identity.value(),
                                                                    other.value()),
                          "dup 的 fd 指向同一块分配");
                    ::close(duplicated);
                }
            }
            ::close(fd);
            ::unlink(path);
        }
        // 布局比较必须与身份比较分开：前者不看 fd 与 lease。旧的 sameDmaLayout
        // 正是这样，缓存据此在"同一块分配、同一布局"时复用纹理。
        Pair a = makePair(rng, lease);
        Pair b = a;
        b.migrated.lease = makeLease();
        b.migrated.fd += 1;
        check(pano::interop::dmabuf::sameLayout(a.migrated, b.migrated),
              "布局比较不看 fd 与 lease");
        check(!pano::interop::dmabuf::sameIdentity(a.migrated, b.migrated),
              "身份比较看 fd 与 lease");
    }

    if (failures == 0) {
        std::printf("%u 组随机布局（接受 %u / 拒绝 %u）与 %u 组身份判定"
                    "（相同 %u / 不同 %u）全部一致\n",
                    kTrials, accepted, rejected, same + different, same, different);
    } else {
        std::printf("\n共 %d 处不一致（只打印前 20 条）\n", failures);
    }
    return failures == 0 ? 0 : 1;
}
