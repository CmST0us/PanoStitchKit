// Private GLES recipe implementation; CPU solvers consume only these summaries.
namespace gl = platforms::gles;
namespace host = platforms::host;
constexpr const char *kStatisticsShader =
#include "gles_statistics_shader.inc"
    ;
struct GpuStatisticsFrame {
    GlesContext &context;
    GlesResourceCache cache;
    ImageDescriptor descriptor;
    std::array<GlUint, 2> textures{};
    GlUint output = 0, mask = 0, tables = 0, geometry = 0;
    explicit GpuStatisticsFrame(GlesContext &c) : context(c), cache(c.api()) {}

    Status initialize(ImageDescriptor d) {
        descriptor = d;
        const auto w = d.width, h = d.height;
        auto out = cache.buffer("statistics.output", gl::kGlShaderStorageBuffer, w * 158UL * 4);
        auto m =
            cache.buffer("statistics.mask", gl::kGlShaderStorageBuffer, w * std::size_t(h) * 4);
        auto t = cache.buffer("statistics.tables", gl::kGlShaderStorageBuffer,
                              (512UL + (h + 1UL) * 4) * 4);
        auto g =
            cache.buffer("statistics.geometry", gl::kGlShaderStorageBuffer, (w * 3UL + 64) * 4);
        if (!out)
            return out.error();
        if (!m)
            return m.error();
        if (!t)
            return t.error();
        if (!g)
            return g.error();
        output = out.value();
        mask = m.value();
        tables = t.value();
        geometry = g.value();
        std::vector<float> values(512 + (h + 1) * 4);
        for (unsigned i = 0; i < 256; ++i) {
            values[i] = decodeBinary16(encodeBinary16(float(i) / 255.0f));
            values[256 + i] = float(i) / 255.0f;
        }
        for (unsigned i = 0; i <= h; ++i) {
            values[512 + i * 4] = i > 1 ? host::metalFastReciprocal(float(i) - 1) : 0;
            values[513 + i * 4] = i ? std::max(.1f, 4 * host::metalFastReciprocal(float(i))) : .1f;
            values[514 + i * 4] = host::metalFastReciprocal(std::fma(float(i), .4f, 1e-5f));
        }
        return cache.uploadBuffer("statistics.tables", gl::kGlShaderStorageBuffer, values.data(),
                                  values.size() * 4);
    }
    Status dispatch(int mode, float masked = 0, float valid = 0, float threshold = 0) {
        std::string shader = kStatisticsShader;
        shader.insert(shader.find('\n') + 1, "#define STAT_MODE " + std::to_string(mode) + "\n");
        auto p = context.computeProgram("compensation.statistics." + std::to_string(mode),
                                        shader.c_str());
        if (!p)
            return p.error();
        const auto &api = context.api();
        auto program = p.value();
        api.glUseProgram(program);
        const auto uniform = [&](const char *n) { return api.glGetUniformLocation(program, n); };
        api.glUniform1ui(uniform("w"), descriptor.width);
        api.glUniform1ui(uniform("h"), descriptor.height);
        api.glUniform1i(uniform("mode"), mode);
        api.glUniform1i(uniform("swap_rb"), descriptor.channels == ChannelOrder::rgba);
        api.glUniform1f(uniform("masked"), masked);
        api.glUniform1f(uniform("valid"), valid);
        api.glUniform1f(uniform("edge_threshold"), threshold);
        api.glUniform1f(uniform("inverse_height"),
                        host::metalFastReciprocal(float(descriptor.height)));
        for (unsigned eye = 0; eye < 2; ++eye) {
            api.glActiveTexture(gl::kGlTexture0 + eye);
            api.glBindTexture(gl::kGlTexture2d, textures[eye]);
        }
        api.glUniform1i(uniform("first_image"), 0);
        api.glUniform1i(uniform("second_image"), 1);
        const GlUint buffers[] = {output, mask, tables, geometry};
        for (unsigned i = 0; i < 4; ++i)
            api.glBindBufferBase(gl::kGlShaderStorageBuffer, i, buffers[i]);
        api.glDispatchCompute((descriptor.width + 63) / 64, mode == 2 ? 16 : mode == 3 ? 2 : 1, 1);
        api.glMemoryBarrier(gl::kGlShaderStorageBarrierBit);
        return gl::checkGlError(api, "compensation statistics dispatch");
    }
    Result<std::vector<std::uint32_t>> read(std::size_t words) {
        ProfileScope profile{"compensation.gles.summary_read"};
        std::vector<std::uint32_t> result(words);
        const auto &api = context.api();
        // Explicit readback only; this does not make GLES resource leases host-mappable.
        api.glMemoryBarrier(gl::kGlBufferUpdateBarrierBit);
        api.glBindBuffer(gl::kGlShaderStorageBuffer, output);
        void *mapped =
            api.glMapBufferRange(gl::kGlShaderStorageBuffer, 0, words * 4, gl::kGlMapReadBit);
        if (!mapped)
            return makeError(domain::platform, ErrorCode::ioError,
                             "Cannot map GPU statistics summary");
        std::memcpy(result.data(), mapped, words * 4);
        if (!api.glUnmapBuffer(gl::kGlShaderStorageBuffer))
            return makeError(domain::platform, ErrorCode::ioError,
                             "GPU statistics summary became invalid");
        if (auto ok = gl::checkGlError(api, "statistics summary readback"); !ok)
            return ok.error();
        return result;
    }
    Result<host::ColorStatistics> color(const host::ColorColumnGeometry &g) {
        ProfileScope profile{"compensation.gles.color"};
        const auto w = descriptor.width, h = descriptor.height;
        if (g.validLeft.size() != w || g.validRight.size() != w || g.columnBlocks.size() != w)
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid resident color geometry size");
        std::vector<std::int32_t> data(w * 3 + 64);
        for (unsigned x = 0; x < w; ++x) {
            if (g.validLeft[x] < 0 || g.validRight[x] < 0 || g.validLeft[x] > int(h) ||
                g.validRight[x] > int(h) || g.columnBlocks[x] < 0 || g.columnBlocks[x] >= 64)
                return makeError(domain::platform, ErrorCode::invalidArgument,
                                 "Invalid resident color geometry");
            data[x] = g.validLeft[x];
            data[w + x] = g.validRight[x];
            data[2 * w + x] = g.columnBlocks[x];
        }
        for (unsigned i = 0; i < 64; ++i)
            data[3 * w + i] = g.blockTrusted[i];
        if (auto ok = context.makeCurrent(); !ok)
            return ok.error();
        if (auto ok = cache.uploadBuffer("statistics.geometry", gl::kGlShaderStorageBuffer,
                                         data.data(), data.size() * 4);
            !ok)
            return ok.error();
        if (auto ok = dispatch(4); !ok)
            return ok.error();
        auto words = read(w * 16);
        if (!words)
            return words.error();
        host::ColorStatistics out;
        out.counts.assign(words.value().begin(), words.value().begin() + 4 * w);
        const auto copy = [&](auto &v, unsigned offset) {
            v.resize(4 * w);
            std::memcpy(v.data(), words.value().data() + offset, 4 * w * 4);
        };
        copy(out.y, 4 * w);
        copy(out.cr, 8 * w);
        copy(out.cb, 12 * w);
        return out;
    }
    Result<CompensationCollectedStatistics> collect(float masked, float valid, float threshold) {
        ProfileScope profile{"compensation.gles.reduce"};
        if (auto ok = dispatch(0, masked, valid); !ok)
            return ok.error();
        if (auto ok = dispatch(1, 0, 0, threshold); !ok)
            return ok.error();
        if (auto ok = dispatch(2); !ok)
            return ok.error();
        if (auto ok = dispatch(3); !ok)
            return ok.error();
        const auto w = descriptor.width;
        auto words = read(w * 158);
        if (!words)
            return words.error();
        const auto *p = words.value().data();
        CompensationCollectedStatistics out;
        auto &hist = out.histogram;
        hist.validLeft.assign(p, p + w);
        hist.validRight.assign(p + w, p + 2 * w);
        hist.matches.assign(p + 2 * w, p + 3 * w);
        hist.gray.resize(4 * w);
        std::memcpy(hist.gray.data(), p + 3 * w, w * 16);
        hist.histogram.assign(p + 7 * w, p + 55 * w);
        auto &e = out.edge;
        p += 55 * w;
        for (unsigned i = 0; i < 3; ++i)
            e.columns[i].assign(p + i * w, p + (i + 1) * w);
        for (unsigned i = 0; i < 4; ++i) {
            e.curves[i].resize(w);
            std::memcpy(e.curves[i].data(), p + (3 + i) * w, w * 4);
        }
        for (unsigned eye = 0; eye < 2; ++eye) {
            e.lightInfos[eye].assign(32 * 1920, 0);
            for (unsigned k = 0; k < 32; ++k)
                std::memcpy(e.lightInfos[eye].data() + k * 1920, p + (7 + eye * 32 + k) * w, w * 4);
            e.histogram[eye].assign(1024, 0);
            for (unsigned x = 0; x < w; ++x) {
                unsigned block = std::min(x / std::max(w / 64, 1u), 63u);
                for (unsigned k = 0; k < 16; ++k)
                    e.histogram[eye][block * 16 + k] += int(p[71 * w + (eye * w + x) * 16 + k]);
            }
        }
        return out;
    }
};
