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
        // 再相除，与旧实现逐字一致。
        //
        // 但要说清：这一条**不是**承重的。反向验证时把它换成 float 除法，一个
        // 用例都不失败——那是预期，不是覆盖漏洞。除法的双舍入是无害的：double
        // 有 53 位有效，而 2×24+2 = 50 ≤ 53，因此对任意 float 操作数，
        // `float(double(a)/double(b))` 恒等于 `float(a)/float(b)`。穷举
        // 1,250 万组验证过，零差异。
        //
        // 两者真正会分叉的地方在 2²⁴ 之外——那时 `size_t → float` 的转换本身
        // 就已经舍入了（16777217/16777219 两条路径不同）。网格尺寸离那里差好
        // 几个数量级。保留 double 写法是因为迁移期的规则是逐字搬运，不是因为
        // 它改变结果。详见 docs/validation/fp-contract-hypothesis.md 末节。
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

Status GlesMeshSlot::MeshTopology::validate() const {
    if (width < 2U || height < 2U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "网格至少要 2×2 个顶点");
    }
    if (positions.size() != width * height * 4U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "顶点位置的长度与网格尺寸不符");
    }
    if (indices.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "网格没有索引");
    }
    // 索引必须落在顶点范围内。越界索引在驱动里是未定义行为——有的驱动读到
    // 垃圾，有的直接掉设备，**都不会报错**。
    const std::size_t vertices = width * height;
    for (std::uint32_t index : indices) {
        if (static_cast<std::size_t>(index) >= vertices) {
            return makeError(domain::platform, ErrorCode::outOfBounds,
                             "网格索引超出顶点数量");
        }
    }
    return success();
}

Status GlesMeshSlot::bindDeviceUv(const MeshTopology& topology,
                                  bool withModelUv, GlUint masterUv,
                                  GlUint slaveUv) {
    const GlApi& api = *state_->api;
    if (!api.loaded()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "GLES 入口表尚未加载");
    }
    if (Status valid = topology.validate(); !valid) return valid;
    if (masterUv == 0U || slaveUv == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "两眼 UV 的设备缓冲不能为空");
    }

    const bool rebuild = state_->vertexArray == 0 ||
                         state_->gridWidth != topology.width ||
                         state_->gridHeight != topology.height ||
                         state_->withModelUv != withModelUv;
    if (rebuild) {
        state_->release();

        // model UV 的算法与 `upload()` 逐字相同——两条路必须给出同一份数据，
        // 否则同一个网格在两条路上会得到不同的采样坐标。
        std::vector<float> modelUv;
        if (withModelUv) {
            modelUv.resize(topology.width * topology.height * 2U);
            for (std::size_t row = 0; row < topology.height; ++row) {
                for (std::size_t column = 0; column < topology.width; ++column) {
                    const std::size_t at = (row * topology.width + column) * 2U;
                    modelUv[at] = static_cast<float>(
                        static_cast<double>(column) /
                        static_cast<double>(topology.width - 1U));
                    modelUv[at + 1U] = static_cast<float>(
                        static_cast<double>(row) /
                        static_cast<double>(topology.height - 1U));
                }
            }
        }

        api.glGenVertexArrays(1, &state_->vertexArray);
        if (state_->vertexArray == 0) {
            return makeError(domain::platform, ErrorCode::ioError,
                             "无法创建网格 VAO");
        }
        api.glBindVertexArray(state_->vertexArray);

        const auto ownedAttribute = [&](GlUint location, const void* data,
                                        std::size_t bytes, GlInt components) {
            GlUint buffer = 0;
            api.glGenBuffers(1, &buffer);
            api.glBindBuffer(kGlArrayBuffer, buffer);
            api.glBufferData(kGlArrayBuffer, static_cast<GlSizeiptr>(bytes), data,
                             kGlStaticDraw);
            api.glEnableVertexAttribArray(location);
            api.glVertexAttribPointer(location, components, kGlFloat, kGlFalse, 0,
                                      nullptr);
            return buffer;
        };
        state_->positions = ownedAttribute(0U, topology.positions.data(),
                                           topology.positions.size_bytes(), 4);
        if (withModelUv) {
            state_->modelUv = ownedAttribute(3U, modelUv.data(),
                                             modelUv.size() * sizeof(float), 2);
        }
        api.glGenBuffers(1, &state_->indices);
        api.glBindBuffer(kGlElementArrayBuffer, state_->indices);
        api.glBufferData(kGlElementArrayBuffer,
                         static_cast<GlSizeiptr>(topology.indices.size_bytes()),
                         topology.indices.data(), kGlStaticDraw);

        state_->gridWidth = topology.width;
        state_->gridHeight = topology.height;
        state_->withModelUv = withModelUv;
        state_->indexCount = static_cast<GlSizei>(topology.indices.size());
        ++state_->generation;
    } else {
        api.glBindVertexArray(state_->vertexArray);
    }

    // **每次都重绑 attribute 1/2。** VAO 记的是"调用 glVertexAttribPointer
    // 那一刻绑着的缓冲"，而调用方下一帧给的可能是另一个分配——不重绑就会继续
    // 画上一帧的 UV，而且不会有任何地方报错。
    //
    // 这两块缓冲由调用方拥有：`state_->masterUv/slaveUv` 保持为 0，
    // `release()` 因此不会去删别人的对象。
    api.glBindBuffer(kGlArrayBuffer, masterUv);
    api.glEnableVertexAttribArray(1U);
    api.glVertexAttribPointer(1U, 2, kGlFloat, kGlFalse, 0, nullptr);
    api.glBindBuffer(kGlArrayBuffer, slaveUv);
    api.glEnableVertexAttribArray(2U);
    api.glVertexAttribPointer(2U, 2, kGlFloat, kGlFalse, 0, nullptr);

    return checkGlError(api, "绑定调用方的网格 UV 缓冲");
}

}  // namespace pano::platforms::gles
