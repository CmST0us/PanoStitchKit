// SPDX-License-Identifier: LicenseRef-Proprietary
#include "pano_viewport_item.h"
#include "pano_controller.h"
#include "pano_ffi.h"

#include <QFile>
#include <rhi/qrhi.h>
#include <rhi/qshader.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr float kDegToRad = 3.14159265359f / 180.0f;

struct alignas(16) PanoUniformBlock {
    float cam[4];   // yaw_rad, pitch_rad, roll_rad, fov_rad
    float view[4];  // aspect, mode, ab_split, flip_y
    float color[4]; // exposure, contrast, saturation, temp_shift
    float flags[4]; // dlog_lut, show_roi, source_kind, horizon_lock
};

QShader loadShader(const QString &path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        return {};
    }
    return QShader::fromSerialized(f.readAll());
}

class PanoViewportRenderer : public QQuickRhiItemRenderer {
public:
    void initialize(QRhiCommandBuffer *cb) override {
        Q_UNUSED(cb);
        QRhi *r = rhi();
        if (!r) return;

        if (!m_ubuf) {
            m_ubuf.reset(r->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::UniformBuffer, sizeof(PanoUniformBlock)));
            m_ubuf->create();
        }
        if (!m_sampler) {
            m_sampler.reset(r->newSampler(
                QRhiSampler::Linear, QRhiSampler::Linear, QRhiSampler::None,
                QRhiSampler::Repeat, QRhiSampler::ClampToEdge));
            m_sampler->create();
        }
        if (!m_tex) {
            createTexture(r, 4, 4);
        }
        rebuildPipelineIfNeeded(r);
    }

    void synchronize(QQuickRhiItem *baseItem) override {
        auto *item = static_cast<PanoViewportItem *>(baseItem);
        m_engine = item->controller() ? item->controller()->engineHandle() : nullptr;

        m_yawRad = static_cast<float>(item->yaw()) * kDegToRad;
        m_pitchRad = static_cast<float>(item->pitch()) * kDegToRad;
        m_rollRad = static_cast<float>(item->roll()) * kDegToRad;
        m_fovRad = static_cast<float>(item->fov()) * kDegToRad;
        m_mode = static_cast<float>(item->renderMode());
        m_abSplit = item->abCompare() ? static_cast<float>(item->abSplit()) : -1.0f;
        m_dlogLut = item->dlogLut() ? 1.0f : 0.0f;
        m_exposure = static_cast<float>(item->exposure());
        m_contrast = static_cast<float>(item->contrast()) / 100.0f;
        m_saturation = static_cast<float>(item->saturation()) / 100.0f;
        m_tempShift = static_cast<float>(item->temperature() - 5200) / 2300.0f;
        m_showRoi = item->showRoiBox() ? 1.0f : 0.0f;

        if (m_engine) {
            PanoPlaybackSnapshot snap{};
            pano_wb_get_snapshot(m_engine, &snap);
            if (snap.frame_generation == 0 || snap.frame_width == 0 || snap.frame_height == 0) {
                m_hasFrame = false;
                m_uploadedGen = 0;
                m_hasPendingUpload = false;
            } else if (snap.frame_generation != m_uploadedGen) {
                const size_t need = static_cast<size_t>(snap.frame_width) * snap.frame_height * 4;
                if (m_stagingRgba.size() < need) {
                    m_stagingRgba.resize(need);
                }
                uint32_t w = 0, h = 0, kind = 0;
                const uint64_t gen = pano_wb_copy_frame_rgba(
                    m_engine, m_uploadedGen, m_stagingRgba.data(), m_stagingRgba.size(), &w, &h, &kind);
                if (gen != 0 && w > 0 && h > 0) {
                    m_pendingGen = gen;
                    m_pendingW = w;
                    m_pendingH = h;
                    m_sourceKind = static_cast<float>(kind);
                    m_hasPendingUpload = true;
                    m_hasFrame = true;
                }
            } else {
                m_hasFrame = true;
            }
        } else {
            m_hasFrame = false;
        }
    }

    void render(QRhiCommandBuffer *cb) override {
        QRhi *r = rhi();
        if (!r || !renderTarget()) return;

        if (m_hasPendingUpload) {
            if (!m_tex || m_texW != m_pendingW || m_texH != m_pendingH) {
                createTexture(r, m_pendingW, m_pendingH);
                m_srbDirty = true;
            }
        }
        rebuildPipelineIfNeeded(r);
        if (!m_pipeline || !m_srb) return;

        QRhiResourceUpdateBatch *u = r->nextResourceUpdateBatch();
        if (m_hasPendingUpload && m_tex) {
            QRhiTextureSubresourceUploadDescription sub(
                m_stagingRgba.data(),
                static_cast<int>(static_cast<size_t>(m_pendingW) * m_pendingH * 4));
            u->uploadTexture(m_tex.get(), QRhiTextureUploadDescription({0, 0, sub}));
            m_uploadedGen = m_pendingGen;
            m_hasPendingUpload = false;
        }

        const QSize outSize = renderTarget()->pixelSize();
        const float aspect = outSize.height() > 0
                                 ? static_cast<float>(outSize.width()) / static_cast<float>(outSize.height())
                                 : 16.0f / 9.0f;

        PanoUniformBlock ub{};
        ub.cam[0] = m_yawRad;
        ub.cam[1] = m_pitchRad;
        ub.cam[2] = m_rollRad;
        ub.cam[3] = m_fovRad;
        ub.view[0] = aspect;
        ub.view[1] = m_mode;
        ub.view[2] = m_abSplit;
        ub.view[3] = r->isYUpInNDC() ? 1.0f : 0.0f;
        ub.color[0] = m_exposure;
        ub.color[1] = m_contrast;
        ub.color[2] = m_saturation;
        ub.color[3] = m_tempShift;
        ub.flags[0] = m_dlogLut;
        ub.flags[1] = m_showRoi;
        ub.flags[2] = m_sourceKind;
        ub.flags[3] = m_hasFrame ? 1.0f : 0.0f;

        u->updateDynamicBuffer(m_ubuf.get(), 0, sizeof(PanoUniformBlock), &ub);

        cb->beginPass(renderTarget(), QColor(11, 12, 16, 255), {1.0f, 0}, u);
        cb->setGraphicsPipeline(m_pipeline.get());
        cb->setViewport(QRhiViewport(0, 0, outSize.width(), outSize.height()));
        cb->setShaderResources(m_srb.get());
        cb->draw(3);
        cb->endPass();
    }

private:
    void createTexture(QRhi *r, uint32_t w, uint32_t h) {
        m_tex.reset(r->newTexture(QRhiTexture::RGBA8, QSize(static_cast<int>(w), static_cast<int>(h)), 1));
        m_tex->create();
        m_texW = w;
        m_texH = h;
        m_srbDirty = true;
    }

    void rebuildPipelineIfNeeded(QRhi *r) {
        if (!renderTarget() || !m_ubuf || !m_tex || !m_sampler) return;
        if (m_srbDirty || !m_srb) {
            m_srb.reset(r->newShaderResourceBindings());
            m_srb->setBindings({
                QRhiShaderResourceBinding::uniformBuffer(
                    0,
                    QRhiShaderResourceBinding::VertexStage | QRhiShaderResourceBinding::FragmentStage,
                    m_ubuf.get()),
                QRhiShaderResourceBinding::sampledTexture(
                    1,
                    QRhiShaderResourceBinding::FragmentStage,
                    m_tex.get(),
                    m_sampler.get()),
            });
            m_srb->create();
            m_srbDirty = false;
        }

        QRhiRenderPassDescriptor *rp = renderTarget()->renderPassDescriptor();
        if (!m_pipeline || m_lastRp != rp) {
            const QShader vs = loadShader(QStringLiteral(":/shaders/pano.vert.qsb"));
            const QShader fs = loadShader(QStringLiteral(":/shaders/pano.frag.qsb"));
            if (!vs.isValid() || !fs.isValid()) return;

            m_pipeline.reset(r->newGraphicsPipeline());
            m_pipeline->setShaderStages({
                {QRhiShaderStage::Vertex, vs},
                {QRhiShaderStage::Fragment, fs},
            });
            m_pipeline->setVertexInputLayout({});
            m_pipeline->setShaderResourceBindings(m_srb.get());
            m_pipeline->setRenderPassDescriptor(rp);
            m_pipeline->create();
            m_lastRp = rp;
        }
    }

    PanoWorkbench *m_engine = nullptr;
    std::unique_ptr<QRhiBuffer> m_ubuf;
    std::unique_ptr<QRhiTexture> m_tex;
    std::unique_ptr<QRhiSampler> m_sampler;
    std::unique_ptr<QRhiShaderResourceBindings> m_srb;
    std::unique_ptr<QRhiGraphicsPipeline> m_pipeline;
    QRhiRenderPassDescriptor *m_lastRp = nullptr;

    uint32_t m_texW = 0;
    uint32_t m_texH = 0;
    bool m_srbDirty = true;

    std::vector<uint8_t> m_stagingRgba;
    uint64_t m_uploadedGen = 0;
    uint64_t m_pendingGen = 0;
    uint32_t m_pendingW = 0;
    uint32_t m_pendingH = 0;
    bool m_hasPendingUpload = false;

    float m_yawRad = 0.0f;
    float m_pitchRad = 0.0f;
    float m_rollRad = 0.0f;
    float m_fovRad = 86.0f * kDegToRad;
    float m_mode = 0.0f;
    float m_abSplit = -1.0f;
    float m_dlogLut = 1.0f;
    float m_exposure = 0.0f;
    float m_contrast = 0.0f;
    float m_saturation = 0.0f;
    float m_tempShift = 0.0f;
    float m_showRoi = 0.0f;
    float m_sourceKind = 0.0f;
    bool m_hasFrame = false;
};

} // namespace

PanoViewportItem::PanoViewportItem(QQuickItem *parent)
    : QQuickRhiItem(parent) {
    setAlphaBlending(false);
}

QQuickRhiItemRenderer *PanoViewportItem::createRenderer() {
    return new PanoViewportRenderer();
}

void PanoViewportItem::setController(PanoController *c) {
    if (m_controller == c) return;
    m_controller = c;
    emit controllerChanged();
    update();
}

void PanoViewportItem::setRenderMode(int m) { if (m_renderMode != m) { m_renderMode = m; emit paramsChanged(); update(); } }
void PanoViewportItem::setYaw(double v) { if (m_yaw != v) { m_yaw = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setPitch(double v) { if (m_pitch != v) { m_pitch = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setRoll(double v) { if (m_roll != v) { m_roll = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setFov(double v) { if (m_fov != v) { m_fov = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setAbCompare(bool v) { if (m_abCompare != v) { m_abCompare = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setAbSplit(double v) { if (m_abSplit != v) { m_abSplit = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setDlogLut(bool v) { if (m_dlogLut != v) { m_dlogLut = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setExposure(double v) { if (m_exposure != v) { m_exposure = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setContrast(double v) { if (m_contrast != v) { m_contrast = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setSaturation(double v) { if (m_saturation != v) { m_saturation = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setTemperature(int v) { if (m_temperature != v) { m_temperature = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setShowRoiBox(bool v) { if (m_showRoiBox != v) { m_showRoiBox = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setFrameGeneration(quint64 g) { if (m_frameGeneration != g) { m_frameGeneration = g; emit paramsChanged(); update(); } }
