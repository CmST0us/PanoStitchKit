// 协商方的契约。
//
// 它替掉的是 `FakeInterop` 那张"预先登记的边表"。区别不是实现细节：边表回答的是
// "我被告知这条边存在"，而协商方回答的是"两端各自说能不能"。后者才是
// `interop.hpp` 要求的东西——前者会让一条实际上不存在的边在计划里成立。
//
// 这里用的是**替身 adapter**，因为真实 adapter 的回答依赖机器（有没有 EGL 的
// DMA-BUF 导入扩展、有没有 Metal）。替身让四种结论与它们的**顺序**都能被钉住：
// 先原生共享、再设备内复制、最后主机搬运。顺序错了会让一条本可零拷贝的边悄悄
// 退化成一次 8K 回读，而那不报错，只是慢十倍。

#include <cstdio>
#include <string>

#include "pano/interop/negotiator.hpp"

namespace {

using namespace pano;
using namespace pano::interop;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr ResourceDomainID kLeft{"test.left"};
constexpr ResourceDomainID kRight{"test.right"};
constexpr ResourceDomainID kThird{"test.third"};

// 可配置的替身：每一条回答都能单独开关，于是每一条分支都能被单独走到。
class Stub : public DomainInterop {
public:
    explicit Stub(ResourceDomainID id) : id_(id) {}

    ResourceDomainID domain() const noexcept override { return id_; }
    bool canExport(const ImageDescriptor&, const NativeLayoutToken& layout,
                   Access) const override {
        return exports_ && (!layoutMatters_ || layout == accepted_);
    }
    bool canImport(const ImageDescriptor&, const NativeLayoutToken& layout,
                   Access) const override {
        return imports_ && (!layoutMatters_ || layout == accepted_);
    }
    bool canReadToHost(const ImageDescriptor&) const override {
        return readable_;
    }
    bool canWriteFromHost(const ImageDescriptor&) const override {
        return writable_;
    }
    bool canDeviceCopyTo(ResourceDomainID target,
                         const ImageDescriptor&) const override {
        return deviceCopy_ && target == copyTarget_;
    }

    Stub& exports(bool value) { exports_ = value; return *this; }
    Stub& imports(bool value) { imports_ = value; return *this; }
    Stub& readable(bool value) { readable_ = value; return *this; }
    Stub& writable(bool value) { writable_ = value; return *this; }
    Stub& deviceCopyTo(ResourceDomainID target) {
        deviceCopy_ = true;
        copyTarget_ = target;
        return *this;
    }
    Stub& onlyLayout(NativeLayoutToken layout) {
        layoutMatters_ = true;
        accepted_ = std::move(layout);
        return *this;
    }

private:
    ResourceDomainID id_;
    bool exports_ = false;
    bool imports_ = false;
    bool readable_ = false;
    bool writable_ = false;
    bool deviceCopy_ = false;
    ResourceDomainID copyTarget_;
    bool layoutMatters_ = false;
    NativeLayoutToken accepted_;
};

ImageDescriptor rgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

InteropRequest request(ResourceDomainID from, ResourceDomainID to) {
    InteropRequest value;
    value.source = from;
    value.target = to;
    value.image = rgba8(64, 32);
    value.intendedUse = Access::deviceRead;
    return value;
}

}  // namespace

int main() {
    std::printf("跨资源域协商方的契约\n");

    // ---- 登记 ----
    {
        Negotiator negotiator;
        check(!negotiator.add(nullptr), "空 adapter 被拒绝");
        auto nameless = std::make_shared<Stub>(ResourceDomainID{});
        check(!negotiator.add(nameless), "没有域名的 adapter 被拒绝");
        check(negotiator.add(std::make_shared<Stub>(kLeft)).hasValue(),
              "登记一个域");
        // 两份不同的回答会让协商结果取决于登记顺序。
        check(!negotiator.add(std::make_shared<Stub>(kLeft)),
              "同一个域重复登记被拒绝");
        check(negotiator.domains().size() == 1U, "登记了一个域");
    }

    // ---- 没登记的域：说"没人回答"，不是"被拒绝" ----
    //
    // 两者对调用方是不同的事：前者说"这台机器上没装那个 adapter"，
    // 后者说"那条边不存在"。混成一个会让一次部署缺失看起来像设计限制。
    {
        Negotiator negotiator;
        (void)negotiator.add(std::make_shared<Stub>(kLeft));
        auto edge = negotiator.negotiate(request(kLeft, kRight));
        check(!edge, "有一端没登记时协商失败");
        if (!edge) {
            check(edge.error().code() == ErrorCode::notReady,
                  "理由是没人回答（notReady），不是不支持");
        }
    }

    // ---- 同域恒为原生共享，零字节 ----
    {
        Negotiator negotiator;
        (void)negotiator.add(std::make_shared<Stub>(kLeft));
        auto edge = negotiator.negotiate(request(kLeft, kLeft));
        check(edge.hasValue(), "同域协商成功");
        if (edge) {
            check(edge.value().kind == InteropKind::nativeShare, "同域是原生共享");
            check(edge.value().estimatedBytes == 0U, "同域零字节");
        }
    }

    // ---- 原生共享要**两端都说能** ----
    {
        // 只有源能导出：不成。
        Negotiator onlyExport;
        auto left = std::make_shared<Stub>(kLeft);
        auto right = std::make_shared<Stub>(kRight);
        left->exports(true);
        (void)onlyExport.add(left);
        (void)onlyExport.add(right);
        auto refused = onlyExport.negotiate(request(kLeft, kRight));
        check(refused.hasValue() &&
                  refused.value().kind == InteropKind::unsupported,
              "只有源能导出时不给原生共享");
        if (refused) {
            check(refused.value().reason.find("不可导入") != std::string::npos,
                  "诊断里写明是目标端拒绝的");
        }

        // 两端都能：成。
        right->imports(true);
        auto shared = onlyExport.negotiate(request(kLeft, kRight));
        check(shared.hasValue() &&
                  shared.value().kind == InteropKind::nativeShare,
              "两端都说能时给原生共享");
        if (shared) check(shared.value().estimatedBytes == 0U, "原生共享零字节");
    }

    // ---- 布局要匹配：tiled 的东西不因为宽高相同就能导入 ----
    {
        Negotiator negotiator;
        auto left = std::make_shared<Stub>(kLeft);
        auto right = std::make_shared<Stub>(kRight);
        const NativeLayoutToken tiled{"test.tiler", 0x41};
        left->exports(true).imports(true);
        right->exports(true).imports(true).onlyLayout(tiled);
        left->readable(true);
        right->writable(true);
        (void)negotiator.add(left);
        (void)negotiator.add(right);

        // 线性布局：目标只认 tiled，所以原生共享不成。
        InteropRequest linear = request(kLeft, kRight);
        linear.allowHostTransfer = true;
        auto fallback = negotiator.negotiate(linear);
        check(fallback.hasValue() &&
                  fallback.value().kind == InteropKind::hostTransfer,
              "布局对不上时退到主机搬运（策略允许）");

        // 同一块 tiled 布局：原生共享成立。
        InteropRequest matching = request(kLeft, kRight);
        matching.layout = tiled;
        auto direct = negotiator.negotiate(matching);
        check(direct.hasValue() &&
                  direct.value().kind == InteropKind::nativeShare,
              "布局对得上时给原生共享");
        if (direct) {
            // 原生共享时目标拿到的**仍然是源的布局**。
            check(direct.value().resultLayout == tiled,
                  "原生共享保留源的布局");
        }
    }

    // ---- 顺序：原生共享优先于设备内复制，设备内复制优先于主机搬运 ----
    //
    // 顺序错了会让一条本可零拷贝的边悄悄退化成一次回读，而那不报错。
    {
        Negotiator negotiator;
        auto left = std::make_shared<Stub>(kLeft);
        auto right = std::make_shared<Stub>(kRight);
        left->exports(true).readable(true).deviceCopyTo(kRight);
        right->imports(true).writable(true);
        (void)negotiator.add(left);
        (void)negotiator.add(right);
        InteropRequest all = request(kLeft, kRight);
        all.allowHostTransfer = true;
        auto edge = negotiator.negotiate(all);
        check(edge.hasValue() && edge.value().kind == InteropKind::nativeShare,
              "三条路都通时选原生共享");

        // 去掉导入能力：应当落到设备内复制，而**不是**主机搬运。
        right->imports(false);
        auto copy = negotiator.negotiate(all);
        check(copy.hasValue() && copy.value().kind == InteropKind::deviceCopy,
              "不能原生共享但能设备内复制时选设备内复制");
        if (copy) {
            check(copy.value().estimatedBytes == 64U * 32U * 4U,
                  "设备内复制算一遍字节");
            check(copy.value().resultLayout.linear(),
                  "复制之后由目标按自己的布局存放");
        }

        // 设备内复制的目标必须对得上：拷到第三个域不成立。
        (void)negotiator.add(std::make_shared<Stub>(kThird));
        InteropRequest other = request(kLeft, kThird);
        other.allowHostTransfer = false;
        auto refused = negotiator.negotiate(other);
        check(refused.hasValue() &&
                  refused.value().kind == InteropKind::unsupported,
              "设备内复制只对它声明的那个目标成立");
    }

    // ---- 主机搬运必须由策略显式允许，而且算两遍字节 ----
    {
        Negotiator negotiator;
        auto left = std::make_shared<Stub>(kLeft);
        auto right = std::make_shared<Stub>(kRight);
        left->readable(true);
        right->writable(true);
        (void)negotiator.add(left);
        (void)negotiator.add(right);

        InteropRequest denied = request(kLeft, kRight);
        denied.allowHostTransfer = false;
        auto refused = negotiator.negotiate(denied);
        check(refused.hasValue() &&
                  refused.value().kind == InteropKind::unsupported,
              "策略不允许主机搬运时如实拒绝");
        if (refused) {
            check(refused.value().reason.find("策略不允许") != std::string::npos,
                  "诊断里写明是策略拒绝的，不是能力不够");
        }

        InteropRequest allowed = denied;
        allowed.allowHostTransfer = true;
        auto edge = negotiator.negotiate(allowed);
        check(edge.hasValue() && edge.value().kind == InteropKind::hostTransfer,
              "策略允许时给主机搬运");
        if (edge) {
            // 读出来一遍、写进去一遍。只算一遍会让预算低估一半，而这条边正是
            // 最需要被预算看见的那条。
            check(edge.value().estimatedBytes == 2U * 64U * 32U * 4U,
                  "主机搬运算两遍字节");
            check(edge.value().copies(), "它被记成一次复制");
        }
    }

    // ---- 连主机搬运也不可行时，说清是哪一端 ----
    {
        Negotiator negotiator;
        auto left = std::make_shared<Stub>(kLeft);
        auto right = std::make_shared<Stub>(kRight);
        right->writable(true);  // 源读不出来
        (void)negotiator.add(left);
        (void)negotiator.add(right);
        InteropRequest allowed = request(kLeft, kRight);
        allowed.allowHostTransfer = true;
        auto refused = negotiator.negotiate(allowed);
        check(refused.hasValue() &&
                  refused.value().kind == InteropKind::unsupported,
              "源读不到主机内存时失败");
        if (refused) {
            check(refused.value().reason.find("源读不到") != std::string::npos,
                  "诊断指出是源端");
        }
    }

    // ---- 半平面的字节数按 1.5 个样本算 ----
    //
    // 按 4 通道算会把一次 8K P010 的传输预算高估 2.7 倍，而预算是硬约束。
    {
        Negotiator negotiator;
        auto left = std::make_shared<Stub>(kLeft);
        auto right = std::make_shared<Stub>(kRight);
        left->readable(true);
        right->writable(true);
        (void)negotiator.add(left);
        (void)negotiator.add(right);
        InteropRequest p010 = request(kLeft, kRight);
        p010.allowHostTransfer = true;
        p010.image.channels = ChannelOrder::yuv420SemiPlanar;
        p010.image.sample = SampleType::unorm16;
        p010.image.bitsPerSample = 10;
        // 半平面没有 alpha 通道；留着 hasAlpha 会让描述本身不合法
        // （`ImageDescriptor::valid()` 会拒），协商就问不到字节数那一步。
        p010.image.hasAlpha = false;
        auto edge = negotiator.negotiate(p010);
        check(edge.hasValue(), "P010 协商成功");
        if (edge) {
            // 64×32，每像素 3 个字节（2 字节 × 1.5 样本），来回两遍。
            check(edge.value().estimatedBytes == 2U * 64U * 32U * 3U,
                  "P010 按 1.5 个样本算，不是 4 通道");
        }
    }

    // ---- 输入校验 ----
    {
        Negotiator negotiator;
        (void)negotiator.add(std::make_shared<Stub>(kLeft));
        InteropRequest nameless = request(ResourceDomainID{}, kLeft);
        check(!negotiator.negotiate(nameless), "无效的源域被拒绝");
        InteropRequest empty = request(kLeft, kLeft);
        empty.image = ImageDescriptor{};
        check(!negotiator.negotiate(empty), "无效的图像描述被拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
