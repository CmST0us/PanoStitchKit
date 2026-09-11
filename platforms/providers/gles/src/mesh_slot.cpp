#include "pano/platforms/gles/mesh_slot.hpp"

#include <utility>
#include <vector>

namespace pano::platforms::gles {

struct GlesMeshSlot::State {
    const GlApi* api = nullptr;
    GlUint vertexArray = 0;
    GlUint positions = 0;
    GlUint masterUv = 0;
    GlUint slaveUv = 0;
    GlUint modelUv = 0;
    GlUint indices = 0;
    std::size_t gridWidth = 0;
    std::size_t gridHeight = 0;
    bool withModelUv = false;
    GlSizei indexCount = 0;
    std::uint64_t generation = 0;

    void release() noexcept {
        if (api == nullptr || !api->loaded()) {
            vertexArray = positions = masterUv = slaveUv = modelUv = indices = 0;
            gridWidth = gridHeight = 0;
            indexCount = 0;
            withModelUv = false;
            return;
        }
        for (GlUint* buffer : {&positions, &masterUv, &slaveUv, &modelUv, &indices}) {
            if (*buffer != 0) {
                api->glDeleteBuffers(1, buffer);
                *buffer = 0;
            }
        }
        if (vertexArray != 0) {
            api->glDeleteVertexArrays(1, &vertexArray);
            vertexArray = 0;
        }
        gridWidth = gridHeight = 0;
        indexCount = 0;
        withModelUv = false;
    }
};

GlesMeshSlot::GlesMeshSlot(const GlApi& api) noexcept
    : state_(std::make_unique<State>()) {
    state_->api = &api;
}

GlesMeshSlot::~GlesMeshSlot() {
    if (state_ != nullptr) state_->release();
}

GlesMeshSlot::GlesMeshSlot(GlesMeshSlot&&) noexcept = default;
GlesMeshSlot& GlesMeshSlot::operator=(GlesMeshSlot&&) noexcept = default;

void GlesMeshSlot::clear() noexcept { state_->release(); }

GlSizei GlesMeshSlot::indexCount() const noexcept { return state_->indexCount; }
std::uint64_t GlesMeshSlot::generation() const noexcept {
    return state_->generation;
}

Status GlesMeshSlot::upload(const WarpMeshView& mesh, bool withModelUv) {
    const GlApi& api = *state_->api;
    if (!api.loaded()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表尚未加载");
    }
    if (Status valid = mesh.validate(); !valid) return valid;

    const std::size_t uvBytes = mesh.masterUv.size_bytes();
    const bool rebuild = state_->vertexArray == 0 ||
                         state_->gridWidth != mesh.width ||
                         state_->gridHeight != mesh.height ||
                         state_->withModelUv != withModelUv;
    if (rebuild) {
        state_->release();

        // model UV 是 column/(W-1)、row/(H-1)。两个整数分母先各自转 double
        // 再相除——与 Metal 侧逐语句一致，换成 float 除法会差最后一位。
        std::vector<float> modelUv;
        if (withModelUv) {
            modelUv.resize(mesh.width * mesh.height * 2U);
            for (std::size_t row = 0; row < mesh.height; ++row) {
                for (std::size_t column = 0; column < mesh.width; ++column) {
                    const std::size_t at = (row * mesh.width + column) * 2U;
                    modelUv[at] = static_cast<float>(
                        static_cast<double>(column) /
                        static_cast<double>(mesh.width - 1U));
                    modelUv[at + 1U] = static_cast<float>(
                        static_cast<double>(row) /
                        static_cast<double>(mesh.height - 1U));
                }
            }
        }

        api.glGenVertexArrays(1, &state_->vertexArray);
        if (state_->vertexArray == 0) {
            return makeError(domain::platform, ErrorCode::ioError,
                             "无法创建网格 VAO");
        }
        api.glBindVertexArray(state_->vertexArray);

        const auto attribute = [&](GlUint location, const void* data,
                                   std::size_t bytes, GlInt components,
                                   GlEnum usage) {
            GlUint buffer = 0;
            api.glGenBuffers(1, &buffer);
            api.glBindBuffer(kGlArrayBuffer, buffer);
            api.glBufferData(kGlArrayBuffer, static_cast<GlSizeiptr>(bytes), data,
                             usage);
            api.glEnableVertexAttribArray(location);
            api.glVertexAttribPointer(location, components, kGlFloat, kGlFalse, 0,
                                      nullptr);
            return buffer;
        };
        state_->positions = attribute(0U, mesh.positions.data(),
                                      mesh.positions.size_bytes(), 4, kGlStaticDraw);
        // 两眼 UV 每帧变化，分配为 DYNAMIC_DRAW；内容在下面统一写。
        state_->masterUv = attribute(1U, nullptr, uvBytes, 2, kGlDynamicDraw);
        state_->slaveUv = attribute(2U, nullptr, uvBytes, 2, kGlDynamicDraw);
        if (withModelUv) {
            state_->modelUv = attribute(3U, modelUv.data(),
                                        modelUv.size() * sizeof(float), 2,
                                        kGlStaticDraw);
        }
        api.glGenBuffers(1, &state_->indices);
        api.glBindBuffer(kGlElementArrayBuffer, state_->indices);
        api.glBufferData(kGlElementArrayBuffer,
                         static_cast<GlSizeiptr>(mesh.indices.size_bytes()),
                         mesh.indices.data(), kGlStaticDraw);

        state_->gridWidth = mesh.width;
        state_->gridHeight = mesh.height;
        state_->withModelUv = withModelUv;
        state_->indexCount = static_cast<GlSizei>(mesh.indices.size());
        ++state_->generation;
    } else {
        api.glBindVertexArray(state_->vertexArray);
    }

    api.glBindBuffer(kGlArrayBuffer, state_->masterUv);
    api.glBufferSubData(kGlArrayBuffer, 0, static_cast<GlSizeiptr>(uvBytes),
                        mesh.masterUv.data());
    api.glBindBuffer(kGlArrayBuffer, state_->slaveUv);
    api.glBufferSubData(kGlArrayBuffer, 0, static_cast<GlSizeiptr>(uvBytes),
                        mesh.slaveUv.data());
    return checkGlError(api, "更新网格顶点缓冲");
}

}  // namespace pano::platforms::gles
