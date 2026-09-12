#include "pano/assembly/studio1211_bindings.hpp"

#include "pano/recipes/studio1211/ai_compute.hpp"

#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "pano/recipes/studio1211/compensation_tables.hpp"
#include "pano/recipes/studio1211/resources.hpp"

namespace pano::assembly {
namespace {

namespace recipe = recipes::studio1211;

// 遮罩面的描述。四个通道装同一个码值——**着色器读的是 `.r`**，另外三个是为了
// 让它保持 RGBA8（派生文件来自 MTKTextureLoader 上传的 BGRA8）。
//
// `transfer` 就是 `PanoRectSrgbMask::srgb_sampling` 的载体：适配层靠它决定要不要
// 过 sRGB EOTF（`host_compute.cpp` 与 `gles_compute.cpp` 读的都是这一项）。1.2.11
// 的两张都不过 EOTF，所以这里是 `linear`——写成 sRgb 会让遮罩整体变亮，而不报错。
ImageDescriptor maskDescriptor(const recipe::PanoRectSrgbMask& mask) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(mask.width);
    descriptor.height = static_cast<std::uint32_t>(mask.height);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.color.transfer = mask.srgb_sampling
        ? ColorSpec::Transfer::sRgb
        : ColorSpec::Transfer::linear;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

Result<ImageSurface> uploadMask(const DomainUploader& uploader,
                                const recipe::PanoRectSrgbMask& mask) {
    const ImageDescriptor descriptor = maskDescriptor(mask);
    const std::size_t pixels =
        static_cast<std::size_t>(mask.width) * mask.height;
    // **这一条目前走不到**：唯一的调用方喂进来的是 `loadPanoRectSrgbMaskGzip` 的
    // 输出，而那个函数已经保证解压长度精确等于 width*height。留着它不是多余的仪式
    // ——少了它，一份长度不对的遮罩会变成下面那个循环的**越界读**，而越界读既不
    // 报错也不一定崩。
    if (mask.encoded_red.size() != pixels) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "遮罩的码值数量与尺寸不符")
            .with("expected", std::to_string(pixels))
            .with("actual", std::to_string(mask.encoded_red.size()));
    }
    std::vector<std::uint8_t> rgba(pixels * 4U);
    for (std::size_t index = 0; index < pixels; ++index) {
        const std::uint8_t code = mask.encoded_red[index];
        rgba[index * 4U + 0U] = code;
        rgba[index * 4U + 1U] = code;
        rgba[index * 4U + 2U] = code;
        // 原文件是不透明的 BGRA8；alpha 不参与采样。
        rgba[index * 4U + 3U] = 255U;
    }
    return uploader.image(
        descriptor,
        std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(rgba.data()), rgba.size()});
}

Result<BufferSurface> uploadMeshSide(
    const DomainUploader& uploader,
    const std::vector<recipe::PanoMeshTexCoord>& points) {
    BufferDescriptor descriptor;
    descriptor.elementStride =
        static_cast<std::uint32_t>(sizeof(recipe::PanoMeshTexCoord));
    descriptor.byteSize =
        static_cast<std::uint64_t>(descriptor.elementStride) * points.size();
    return uploader.buffer(
        descriptor,
        std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(points.data()),
            points.size() * sizeof(recipe::PanoMeshTexCoord)});
}

}  // namespace

Result<recipe::Oq101BindingResources> uploadOq101ClipResources(
    Machine& machine, BackendDeviceID device, const std::string& resourceRoot,
    const std::string& productSchema, CameraID masterCamera,
    CameraID slaveCamera) {
    if (masterCamera == slaveCamera) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "两只眼不能用同一个相机号");
    }
    // 机型决定读哪一组遮罩。**不猜**：认不出来的 schema 如实拒绝，而不是按
    // OQ101 试一把——试出来的尺寸对不上时，报出来的会是"文件坏了"。
    auto masks = productSchema == "oq101"
        ? recipe::loadOq101PanoRectMasks(resourceRoot)
        : productSchema == "oq102"
              ? recipe::loadOq102PanoRectMasks(resourceRoot)
              : Result<recipe::PanoRectMaskPair>{makeError(
                    domain::runtime, ErrorCode::unsupported,
                    "这条配方只认 oq101 与 oq102 两种 schema")
                                                    .with("schema",
                                                          productSchema)};
    if (!masks) return std::move(masks).error();

    auto uploader = machine.uploaderFor(device);
    if (!uploader) return std::move(uploader).error();

    auto master = uploadMask(uploader.value(), masks.value().camera_0_master);
    if (!master) return std::move(master).error();
    auto slave = uploadMask(uploader.value(), masks.value().camera_1_slave);
    if (!slave) return std::move(slave).error();

    recipe::Oq101BindingResources resources;
    resources.masterCamera = masterCamera;
    resources.slaveCamera = slaveCamera;
    resources.masterMask = std::move(master).value();
    resources.slaveMask = std::move(slave).value();
    // 网格那几样由逐帧入口补上，所以这里的 `valid()` 还是 false——**这是有意的**，
    // 交给 `Oq101Bindings::create` 的必须是补齐之后的那一份。
    return resources;
}

Status uploadOq101FrameResources(
    Machine& machine, BackendDeviceID device,
    const recipe::EisDualCameraCpuMesh& mesh,
    const std::optional<ColumnCompensationView>& compensation,
    recipe::Oq101BindingResources& resources) {
    if (mesh.master.empty() || mesh.master.size() != mesh.slave.size()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "两路网格为空或长度不等");
    }
    if (mesh.master.size() != mesh.width * mesh.height) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "网格点数与声明的宽高不符")
            .with("expected", std::to_string(mesh.width * mesh.height))
            .with("actual", std::to_string(mesh.master.size()));
    }
    auto uploader = machine.uploaderFor(device);
    if (!uploader) return std::move(uploader).error();

    auto master = uploadMeshSide(uploader.value(), mesh.master);
    if (!master) return std::move(master).error();
    auto slave = uploadMeshSide(uploader.value(), mesh.slave);
    if (!slave) return std::move(slave).error();

    std::vector<ImageSurface> tables;
    if (compensation.has_value()) {
        auto packed = recipe::packCompensationTables(*compensation);
        if (!packed) return std::move(packed).error();
        tables.reserve(recipe::kCompensationTableCount);
        for (unsigned slot = 0; slot < recipe::kCompensationTableCount; ++slot) {
            const std::vector<float>& values = packed.value().values[slot];
            auto surface = uploader.value().image(
                packed.value().descriptors[slot],
                std::span<const std::byte>{
                    reinterpret_cast<const std::byte*>(values.data()),
                    values.size() * sizeof(float)});
            if (!surface) {
                return std::move(surface).error().with(
                    "table", packed.value().specs[slot].name);
            }
            tables.push_back(std::move(surface).value());
        }
    }

    // 全都上传成了才动 `resources`：半份资源比没有资源更难查，而且
    // `Oq101Bindings::create` 只看 `valid()`，看不出是哪一半旧的。
    resources.masterMesh = master.value();
    resources.slaveMesh = slave.value();
    // **网格与 texcoord 是同一对面。** 见 `Oq101BindingResources::masterTexcoord`
    // 的注释：OQ101 的产品路径上旧实现把同一个 rolling mesh 同时交给两个 stage。
    resources.masterTexcoord = std::move(master).value();
    resources.slaveTexcoord = std::move(slave).value();
    resources.compensationTables = std::move(tables);
    return success();
}

Status attachOq101Compensation(Machine& machine, BackendDeviceID device,
                               const PanoramaSession& session,
                               recipe::Oq101BindingResources& resources) {
    auto provider = session.providers().acquireNamed<ComputeProviding>(
        kStudio1211HostAi);
    if (!provider) {
        return std::move(provider).error().with("provider",
                                                kStudio1211HostAi);
    }
    // 动态转换而不是静态：注册表交出来的是协议指针，而"它是不是配方那一个实现"
    // 只有这里能问。转失败说明这个名字被别的实现占了——那时静静接一个空交接口
    // 会让柱面那一步每帧都失败。
    auto ai = std::dynamic_pointer_cast<recipe::Studio1211AiCompute>(
        provider.value());
    if (ai == nullptr) {
        return makeError(domain::runtime, ErrorCode::unsupported,
                         "会话里那个 AI provider 不是 studio1211 的实现")
            .with("provider", kStudio1211HostAi);
    }
    auto uploader = machine.uploaderFor(device);
    if (!uploader) return std::move(uploader).error();

    resources.compensationExchange = ai->compensationTables();
    resources.compensationUploader =
        std::make_shared<const DomainUploader>(std::move(uploader).value());
    // 两条来路互斥。写死的那七张留着不会报错，只会让人以为还在用它们。
    resources.compensationTables.clear();
    return success();
}

}  // namespace pano::assembly
