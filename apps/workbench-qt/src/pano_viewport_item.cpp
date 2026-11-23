// SPDX-License-Identifier: LicenseRef-Proprietary
#include "pano_viewport_item.h"
#include "pano_controller.h"
#include "pano_ffi.h"

#include <QElapsedTimer>
#include <QFile>
#include <QQuickWindow>
#include <rhi/qrhi.h>
#include <rhi/qshader.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr float kDegToRad = 3.14159265359f / 180.0f;

struct alignas(16) PanoUniformBlock {
    float cam[4];     // yaw_rad, pitch_rad, roll_rad, fov_rad
    float view[4];    // aspect, mode, ab_split, flip_y
    float color[4];   // exposure, contrast, saturation, temp_shift
    float flags[4];   // dlog_lut, show_roi, source_kind, has_frame
    float texSize[4]; // tex_w, tex_h, 1/tex_w, 1/tex_h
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
        if (!m_syncClock.isValid()) {
            m_syncClock.start();
        }
        const qint64 syncEnterNs = m_syncClock.nsecsElapsed();

        auto *item = static_cast<PanoViewportItem *>(baseItem);
        auto *ctrl = item->controller();
        m_engine = ctrl ? ctrl->engineHandle() : nullptr;

        PanoPlaybackSnapshot snap{};
        if (m_engine) {
            pano_wb_get_snapshot(m_engine, &snap);
            if (snap.frame_generation == 0 || snap.frame_width == 0 || snap.frame_height == 0) {
                m_hasFrame = false;
                m_uploadedGen = 0;
                m_uploadedFrameIndex = 0;
                m_pendingFrameIndex = 0;
                m_hasPendingUpload = false;
            } else if (snap.frame_generation != m_uploadedGen) {
                const size_t need = static_cast<size_t>(snap.frame_width) * snap.frame_height * 4;
                if (m_stagingRgba.size() < need) {
                    m_stagingRgba.resize(need);
                }
                uint32_t w = 0, h = 0, kind = 0, frameIdx = 0;
                const uint64_t gen = pano_wb_copy_frame_rgba(
                    m_engine, m_uploadedGen, m_stagingRgba.data(), m_stagingRgba.size(),
                    &w, &h, &kind, &frameIdx);
                if (gen != 0 && w > 0 && h > 0) {
                    m_pendingGen = gen;
                    m_pendingW = w;
                    m_pendingH = h;
                    m_pendingFrameIndex = frameIdx;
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

        // 移动跟随、主体跟踪 & 关键帧运镜模式统一走 60Hz/120Hz VSync 锁相单调亚帧插值：
        // - 暂停/拖动时严格锁定「即将上屏的真实整数帧号」；
        // - 播放时基于硬件 VSync 周期均值 + Rust 高精度帧发布时戳驱动亚帧平滑演进，
        //   让 30fps 视频之上的相机摇摄、俯仰、旋转与缩放达到满显示器刷新率丝滑过渡。
        double yawDeg = item->yaw();
        double pitchDeg = item->pitch();
        double rollDeg = item->roll();
        double fovDeg = item->fov();
        const bool imuFollowActive =
            ctrl && ctrl->reframeTrackMode() == 1 && ctrl->hasImuTrack();
        const bool subjectFollowActive =
            ctrl && ctrl->reframeTrackMode() == 2 && ctrl->hasSubjectTrack();
        const bool keyframeAnimActive = ctrl && ctrl->hasAnimatedKeyframes();
        if (m_engine && m_hasFrame && (imuFollowActive || subjectFollowActive || keyframeAnimActive)) {
            const uint32_t activeFrameIndex =
                m_hasPendingUpload ? m_pendingFrameIndex : m_uploadedFrameIndex;
            double evalFramePos = static_cast<double>(activeFrameIndex);
            if (snap.is_playing != 0 && snap.is_loading == 0) {
                const double fps = snap.content_fps > 1.0f
                                       ? static_cast<double>(snap.content_fps)
                                       : 29.97003;
                const double copyElapsedSec =
                    std::max(0.0, (m_syncClock.nsecsElapsed() - syncEnterNs) * 1e-9);
                const double rawAgeSec =
                    std::max(0.0, static_cast<double>(snap.frame_age_secs) - copyElapsedSec);
                const double ageFrames = std::clamp(rawAgeSec * fps, 0.0, 1.5);
                const double targetFrame = static_cast<double>(activeFrameIndex) + ageFrames;
                const double dtSec = (m_lastSyncNs > 0)
                                         ? std::clamp((syncEnterNs - m_lastSyncNs) * 1e-9, 0.0, 0.1)
                                         : 0.0;
                m_lastSyncNs = syncEnterNs;

                if (dtSec >= 0.004 && dtSec <= 0.040) {
                    if (m_avgVsyncSec <= 0.0) {
                        m_avgVsyncSec = dtSec;
                    } else {
                        m_avgVsyncSec += (dtSec - m_avgVsyncSec) * 0.08;
                    }
                }

                if (!m_wasSmoothPlaying || std::abs(targetFrame - m_smoothFramePos) > 1.8) {
                    m_smoothFramePos = targetFrame;
                    m_wasSmoothPlaying = true;
                } else if (dtSec > 1e-4) {
                    const double vsyncSec =
                        (m_avgVsyncSec > 0.0 && std::abs(dtSec - m_avgVsyncSec) < m_avgVsyncSec * 0.45)
                            ? m_avgVsyncSec
                            : dtSec;
                    const double nominalStep = vsyncSec * fps;
                    const double err = targetFrame - m_smoothFramePos;
                    const double step = std::clamp(
                        nominalStep + err * 0.06,
                        nominalStep * 0.40,
                        std::max(nominalStep * 1.60, 0.02));
                    const double maxFrame = static_cast<double>(
                        std::max<uint32_t>(1, snap.total_frames) - 1);
                    m_smoothFramePos = std::clamp(m_smoothFramePos + step, 0.0, maxFrame);
                }
                evalFramePos = m_smoothFramePos;
            } else {
                m_wasSmoothPlaying = false;
                m_lastSyncNs = 0;
                m_smoothFramePos = evalFramePos;
            }

            if (imuFollowActive) {
                float baseYaw = 0.0f;
                float basePitch = 0.0f;
                if (pano_wb_eval_imu_track_subframe(
                        m_engine,
                        evalFramePos,
                        static_cast<float>(ctrl->imuSmoothness()),
                        ctrl->imuFollowPitch() ? 1 : 0,
                        ctrl->imuReverse() ? 1 : 0,
                        &baseYaw,
                        &basePitch)) {
                    yawDeg = static_cast<double>(baseYaw) + ctrl->imuOffsetYaw();
                    pitchDeg = static_cast<double>(basePitch) + ctrl->imuOffsetPitch();
                }
            } else if (subjectFollowActive) {
                float baseYaw = 0.0f;
                float basePitch = 0.0f;
                float targetFov = static_cast<float>(fovDeg);
                const float aspect = static_cast<float>(ctrl->viewportAspectRatio());
                if (pano_wb_eval_subject_track_subframe(
                        m_engine,
                        evalFramePos,
                        static_cast<float>(ctrl->subjectSmoothness()),
                        static_cast<uint8_t>(ctrl->subjectFramingMode()),
                        ctrl->subjectFollowPitch() ? 1 : 0,
                        ctrl->subjectAutoZoom() ? 1 : 0,
                        static_cast<float>(ctrl->subjectBaseFov()),
                        aspect,
                        item->renderMode(),
                        &baseYaw,
                        &basePitch,
                        &targetFov)) {
                    yawDeg = static_cast<double>(baseYaw) + ctrl->subjectOffsetYaw();
                    pitchDeg = static_cast<double>(basePitch) + ctrl->subjectOffsetPitch();
                    if (ctrl->subjectAutoZoom()) {
                        fovDeg = std::clamp(static_cast<double>(targetFov), 15.0, ctrl->maxFov());
                    }
                }
            } else if (keyframeAnimActive && snap.is_playing != 0 && snap.is_loading == 0) {
                ctrl->evalKeyframesAtFramePos(evalFramePos, yawDeg, pitchDeg, rollDeg, fovDeg);
            }
        } else {
            m_wasSmoothPlaying = false;
            m_lastSyncNs = 0;
        }

        m_yawRad = static_cast<float>(yawDeg) * kDegToRad;
        m_pitchRad = static_cast<float>(pitchDeg) * kDegToRad;
        m_rollRad = static_cast<float>(rollDeg) * kDegToRad;
        m_fovRad = static_cast<float>(fovDeg) * kDegToRad;
        m_mode = static_cast<float>(item->renderMode());
        m_abSplit = item->abCompare() ? static_cast<float>(item->abSplit()) : -1.0f;
        m_dlogLut = item->dlogLut() ? 1.0f : 0.0f;
        m_exposure = static_cast<float>(item->exposure());
        m_contrast = static_cast<float>(item->contrast()) / 100.0f;
        m_saturation = static_cast<float>(item->saturation()) / 100.0f;
        m_tempShift = static_cast<float>(item->temperature() - 5200) / 2300.0f;
        m_showRoi = item->showRoiBox() ? 1.0f : 0.0f;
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
            m_uploadedFrameIndex = m_pendingFrameIndex;
            m_hasPendingUpload = false;
        }

        const QSize outSize = renderTarget()->pixelSize();
        const float aspect = outSize.height() > 0
                                 ? static_cast<float>(outSize.width()) / static_cast<float>(outSize.height())
                                 : 16.0f / 9.0f;

        const float tw = static_cast<float>(std::max<uint32_t>(1, m_texW));
        const float th = static_cast<float>(std::max<uint32_t>(1, m_texH));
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
        ub.texSize[0] = tw;
        ub.texSize[1] = th;
        ub.texSize[2] = 1.0f / tw;
        ub.texSize[3] = 1.0f / th;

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
    uint32_t m_uploadedFrameIndex = 0;
    uint32_t m_pendingFrameIndex = 0;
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
    bool m_wasSmoothPlaying = false;
    double m_smoothFramePos = 0.0;
    double m_avgVsyncSec = 0.0;
    QElapsedTimer m_syncClock;
    qint64 m_lastSyncNs = 0;
};

} // namespace

PanoViewportItem::PanoViewportItem(QQuickItem *parent)
    : QQuickRhiItem(parent) {
    setAlphaBlending(false);
    QObject::connect(this, &QQuickItem::windowChanged, this, &PanoViewportItem::bindWindow);
}

QQuickRhiItemRenderer *PanoViewportItem::createRenderer() {
    return new PanoViewportRenderer();
}

void PanoViewportItem::bindWindow(QQuickWindow *win) {
    if (m_winConn) {
        QObject::disconnect(m_winConn);
        m_winConn = {};
    }
    if (win) {
        m_winConn = QObject::connect(
            win, &QQuickWindow::frameSwapped,
            this, &PanoViewportItem::onFrameSwapped,
            Qt::QueuedConnection);
    }
}

void PanoViewportItem::onFrameSwapped() {
    if (!isVisible() || !m_controller) return;
    if (m_controller->isPlaying() &&
        ((m_controller->reframeTrackMode() == 1 && m_controller->hasImuTrack()) ||
         (m_controller->reframeTrackMode() == 2 && m_controller->hasSubjectTrack()) ||
         m_controller->hasAnimatedKeyframes())) {
        if (m_renderMode <= 2 || m_renderMode == 6) {
            update();
        }
    }
}

void PanoViewportItem::setController(PanoController *c) {
    if (m_controller == c) return;
    if (m_trackConn) {
        QObject::disconnect(m_trackConn);
        m_trackConn = {};
    }
    if (m_subjectConn) {
        QObject::disconnect(m_subjectConn);
        m_subjectConn = {};
    }
    if (m_kfConn) {
        QObject::disconnect(m_kfConn);
        m_kfConn = {};
    }
    if (m_playConn) {
        QObject::disconnect(m_playConn);
        m_playConn = {};
    }
    m_controller = c;
    if (m_controller) {
        m_trackConn = QObject::connect(
            m_controller, &PanoController::reframeTrackChanged, this, &QQuickItem::update);
        m_subjectConn = QObject::connect(
            m_controller, &PanoController::subjectTrackChanged, this, &QQuickItem::update);
        m_kfConn = QObject::connect(
            m_controller, &PanoController::keyframesChanged, this, &QQuickItem::update);
        m_playConn = QObject::connect(
            m_controller, &PanoController::playbackStateChanged, this, &QQuickItem::update);
    }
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
