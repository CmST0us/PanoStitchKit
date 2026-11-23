// SPDX-License-Identifier: LicenseRef-Proprietary
#include "cutit_viewport_item.h"
#include "cutit_controller.h"
#include "cutit_ffi.h"

#include <QColor>
#include <QElapsedTimer>
#include <QFile>
#include <QMutexLocker>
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

struct alignas(16) CompositorUniformBlock {
    float cam[4];     // yaw_rad, pitch_rad, roll_rad, fov_rad
    float view[4];    // aspect, mode (0..6=pano, 7=flat2D), ab_split, flip_y
    float color[4];   // exposure, contrast, saturation, temp_shift
    float flags[4];   // dlog_lut, show_roi, source_kind, has_frame
    float texSize[4]; // tex_w, tex_h, 1/tex_w, 1/tex_h
    float xform[4];   // posX, posY, scaleX, scaleY
    float xform2[4];  // rotRad, opacity, blendMode, texAspect
    float mask[4];    // maskType, sizeX, sizeY, feather
    float mask2[4];   // centerX, centerY, rotRad, invert
    float fx[4];      // blur, vignette, grain, timeSeed
    float bg[4];      // bgR, bgG, bgB, bgBlurMode
    float ovRect[4];  // overlay cx, cy, halfW, halfH
    float ovStyle[4]; // overlay opacity, cornerRadius, rotRad, hasOverlay
};

QShader loadShader(const QString &path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        return {};
    }
    return QShader::fromSerialized(f.readAll());
}

class CutitViewportRenderer : public QQuickRhiItemRenderer {
public:
    void initialize(QRhiCommandBuffer *cb) override {
        Q_UNUSED(cb);
        QRhi *r = rhi();
        if (!r) return;

        if (!m_ubuf) {
            m_ubuf.reset(r->newBuffer(QRhiBuffer::Dynamic, QRhiBuffer::UniformBuffer, sizeof(CompositorUniformBlock)));
            m_ubuf->create();
        }
        if (!m_panoSampler) {
            m_panoSampler.reset(r->newSampler(
                QRhiSampler::Linear, QRhiSampler::Linear, QRhiSampler::None,
                QRhiSampler::Repeat, QRhiSampler::ClampToEdge));
            m_panoSampler->create();
        }
        if (!m_clampSampler) {
            m_clampSampler.reset(r->newSampler(
                QRhiSampler::Linear, QRhiSampler::Linear, QRhiSampler::None,
                QRhiSampler::ClampToEdge, QRhiSampler::ClampToEdge));
            m_clampSampler->create();
        }
        if (!m_tex) {
            createBaseTexture(r, 4, 4);
        }
        if (!m_overlayTex) {
            createOverlayTexture(r, 4, 4);
        }
        rebuildPipelineIfNeeded(r);
    }

    void synchronize(QQuickRhiItem *baseItem) override {
        if (!m_syncClock.isValid()) {
            m_syncClock.start();
        }
        const qint64 syncEnterNs = m_syncClock.nsecsElapsed();

        auto *item = static_cast<CutitViewportItem *>(baseItem);
        auto *ctrl = item->controller();
        m_minimapOnly = item->minimapOnly();
        m_engine = ctrl ? ctrl->engineHandle() : nullptr;

        // Canvas background
        const QColor bgColor(ctrl ? ctrl->canvasBgColor() : QStringLiteral("#000000"));
        m_bgR = bgColor.redF();
        m_bgG = bgColor.greenF();
        m_bgB = bgColor.blueF();
        m_bgBlurMode = ctrl ? static_cast<float>(ctrl->canvasBgMode()) : 0.0f;

        if (!ctrl || (!ctrl->hasActiveVisual() && !m_minimapOnly)) {
            m_hasFrame = false;
            m_hasOverlay = false;
            return;
        }

        const QVariantMap base = ctrl->activeBaseProps();
        const bool isPano = m_minimapOnly || ctrl->activeBaseIsPano360();
        const int clipRenderMode = m_minimapOnly ? 6 : (isPano ? base.value(QStringLiteral("renderMode"), 0).toInt() : 7);

        double yawDeg = base.value(QStringLiteral("yaw"), 0.0).toDouble();
        double pitchDeg = base.value(QStringLiteral("pitch"), 0.0).toDouble();
        double rollDeg = base.value(QStringLiteral("roll"), 0.0).toDouble();
        double fovDeg = base.value(QStringLiteral("fov"), 86.0).toDouble();

        if (isPano && m_engine) {
            CutitPlaybackSnapshotC snap{};
            cutit_get_playback_snapshot(m_engine, &snap);
            if (snap.frame_generation == 0 || snap.frame_width == 0 || snap.frame_height == 0) {
                m_hasFrame = false;
                m_uploadedGen = 0;
                m_uploadedFrameIndex = 0;
                m_pendingFrameIndex = 0;
                m_hasPendingUpload = false;
            } else if (!m_lastUploadedWasPano || snap.frame_generation != m_uploadedGen) {
                const size_t need = static_cast<size_t>(snap.frame_width) * snap.frame_height * 4;
                if (m_stagingRgba.size() < need) {
                    m_stagingRgba.resize(need);
                }
                uint32_t w = 0, h = 0, kind = 0, frameIdx = 0;
                const uint64_t gen = cutit_copy_pano_frame_rgba(
                    m_engine,
                    m_lastUploadedWasPano ? m_uploadedGen : 0,
                    m_stagingRgba.data(),
                    m_stagingRgba.size(),
                    &w, &h, &kind, &frameIdx);
                if (gen != 0 && w > 0 && h > 0) {
                    m_pendingGen = gen;
                    m_pendingW = w;
                    m_pendingH = h;
                    m_pendingFrameIndex = frameIdx;
                    m_sourceKind = static_cast<float>(kind);
                    m_hasPendingUpload = true;
                    m_lastUploadedWasPano = true;
                    m_hasFrame = true;
                }
            } else {
                m_hasFrame = true;
            }

            // 60Hz/120Hz VSync PLL sub-frame camera smoothing for 360° follow/tracking/keyframes
            const bool imuFollowActive = ctrl->reframeTrackMode() == 1 && ctrl->hasImuTrack();
            const bool subjectFollowActive = ctrl->reframeTrackMode() == 2 && ctrl->hasSubjectTrack();
            const bool keyframeAnimActive = ctrl->hasAnimatedKeyframes();
            if (m_hasFrame && (imuFollowActive || subjectFollowActive || keyframeAnimActive)) {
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
                        m_avgVsyncSec = (m_avgVsyncSec <= 0.0)
                                            ? dtSec
                                            : m_avgVsyncSec + (dtSec - m_avgVsyncSec) * 0.08;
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
                    float by = 0.0f, bp = 0.0f;
                    if (cutit_eval_imu_track_subframe(
                            m_engine, evalFramePos,
                            static_cast<float>(ctrl->imuSmoothness()),
                            ctrl->imuFollowPitch() ? 1 : 0,
                            ctrl->imuReverse() ? 1 : 0,
                            &by, &bp)) {
                        yawDeg = static_cast<double>(by) + ctrl->imuOffsetYaw();
                        pitchDeg = static_cast<double>(bp) + ctrl->imuOffsetPitch();
                    }
                } else if (subjectFollowActive) {
                    float by = 0.0f, bp = 0.0f, tfov = static_cast<float>(fovDeg);
                    if (cutit_eval_subject_track_subframe(
                            m_engine, evalFramePos,
                            static_cast<float>(ctrl->subjectSmoothness()),
                            static_cast<uint8_t>(ctrl->subjectFramingMode()),
                            ctrl->subjectFollowPitch() ? 1 : 0,
                            ctrl->subjectAutoZoom() ? 1 : 0,
                            static_cast<float>(ctrl->subjectBaseFov()),
                            static_cast<float>(ctrl->canvasAspect()),
                            clipRenderMode,
                            &by, &bp, &tfov)) {
                        yawDeg = static_cast<double>(by) + ctrl->subjectOffsetYaw();
                        pitchDeg = static_cast<double>(bp) + ctrl->subjectOffsetPitch();
                        if (ctrl->subjectAutoZoom()) {
                            fovDeg = std::clamp(static_cast<double>(tfov), 15.0, ctrl->activeMaxFov());
                        }
                    }
                } else if (keyframeAnimActive && snap.is_playing != 0 && snap.is_loading == 0) {
                    ctrl->evalKeyframesAtFramePos(evalFramePos, yawDeg, pitchDeg, rollDeg, fovDeg);
                }
            } else {
                m_wasSmoothPlaying = false;
                m_lastSyncNs = 0;
            }
        } else {
            // Standard 2D Video / Image base clip from shared PAL decoded frame buffer
            m_wasSmoothPlaying = false;
            m_lastSyncNs = 0;
            auto &fb = ctrl->flatFrameBuffer();
            QMutexLocker lk(&fb.mutex);
            if (fb.generation == 0 || fb.width == 0 || fb.height == 0 || fb.rgba.empty()) {
                m_hasFrame = false;
            } else {
                if (m_lastUploadedWasPano || fb.generation != m_uploadedGen) {
                    m_stagingRgba = fb.rgba;
                    m_pendingGen = fb.generation;
                    m_pendingW = fb.width;
                    m_pendingH = fb.height;
                    m_sourceKind = 3.0f;
                    m_hasPendingUpload = true;
                    m_lastUploadedWasPano = false;
                }
                m_hasFrame = true;
            }
        }

        // Optional PiP overlay video/image layer
        m_hasOverlay = false;
        if (!m_minimapOnly && ctrl->hasOverlayMedia()) {
            auto &ov = ctrl->overlayFrameBuffer();
            QMutexLocker lk(&ov.mutex);
            if (ov.generation != 0 && ov.width > 0 && ov.height > 0 && !ov.rgba.empty()) {
                if (ov.generation != m_uploadedOverlayGen) {
                    m_overlayStagingRgba = ov.rgba;
                    m_pendingOverlayGen = ov.generation;
                    m_pendingOverlayW = ov.width;
                    m_pendingOverlayH = ov.height;
                    m_hasPendingOverlayUpload = true;
                }
                m_hasOverlay = true;
                const QVariantMap rect = ctrl->activeOverlayMediaRect();
                m_ovCx = static_cast<float>(rect.value(QStringLiteral("cx"), 0.78).toDouble());
                m_ovCy = static_cast<float>(rect.value(QStringLiteral("cy"), 0.24).toDouble());
                m_ovHalfW = static_cast<float>(rect.value(QStringLiteral("halfW"), 0.16).toDouble());
                m_ovHalfH = static_cast<float>(rect.value(QStringLiteral("halfH"), 0.16).toDouble());
                m_ovOpacity = static_cast<float>(rect.value(QStringLiteral("opacity"), 1.0).toDouble());
                m_ovRotRad = static_cast<float>(rect.value(QStringLiteral("rotationDeg"), 0.0).toDouble()) * kDegToRad;
            }
        }

        m_yawRad = static_cast<float>(yawDeg) * kDegToRad;
        m_pitchRad = static_cast<float>(pitchDeg) * kDegToRad;
        m_rollRad = static_cast<float>(rollDeg) * kDegToRad;
        m_fovRad = static_cast<float>(fovDeg) * kDegToRad;
        m_mode = static_cast<float>(clipRenderMode);
        m_abSplit = (!m_minimapOnly && ctrl->abCompare()) ? static_cast<float>(ctrl->abSplit()) : -1.0f;

        m_dlogLut = base.value(QStringLiteral("dlogLut"), false).toBool() ? 1.0f : 0.0f;
        m_exposure = static_cast<float>(base.value(QStringLiteral("exposure"), 0.0).toDouble());
        m_contrast = static_cast<float>(base.value(QStringLiteral("contrast"), 0.0).toDouble()) / 100.0f;
        m_saturation = static_cast<float>(base.value(QStringLiteral("saturation"), 0.0).toDouble()) / 100.0f;
        m_tempShift = static_cast<float>(base.value(QStringLiteral("temperature"), 5200).toInt() - 5200) / 2300.0f;
        m_showRoi = (clipRenderMode == 3 && ctrl->inspectMode() == 3) ? 1.0f : 0.0f;

        m_posX = static_cast<float>(base.value(QStringLiteral("posX"), 0.0).toDouble());
        m_posY = static_cast<float>(base.value(QStringLiteral("posY"), 0.0).toDouble());
        m_scaleX = static_cast<float>(base.value(QStringLiteral("scaleX"), 1.0).toDouble());
        m_scaleY = static_cast<float>(base.value(QStringLiteral("scaleY"), 1.0).toDouble());
        m_rotRad = static_cast<float>(base.value(QStringLiteral("rotationDeg"), 0.0).toDouble()) * kDegToRad;
        m_opacity = static_cast<float>(base.value(QStringLiteral("opacity"), 1.0).toDouble());
        m_blendMode = static_cast<float>(base.value(QStringLiteral("blendMode"), 0).toInt());

        m_maskType = static_cast<float>(base.value(QStringLiteral("maskType"), 0).toInt());
        m_maskSizeX = static_cast<float>(base.value(QStringLiteral("maskSizeX"), 0.68).toDouble());
        m_maskSizeY = static_cast<float>(base.value(QStringLiteral("maskSizeY"), 0.68).toDouble());
        m_maskFeather = static_cast<float>(base.value(QStringLiteral("maskFeather"), 0.06).toDouble());
        m_maskCenterX = static_cast<float>(base.value(QStringLiteral("maskCenterX"), 0.5).toDouble());
        m_maskCenterY = static_cast<float>(base.value(QStringLiteral("maskCenterY"), 0.5).toDouble());
        m_maskRotRad = static_cast<float>(base.value(QStringLiteral("maskRotation"), 0.0).toDouble()) * kDegToRad;
        m_maskInvert = base.value(QStringLiteral("maskInvert"), false).toBool() ? 1.0f : 0.0f;

        m_blur = static_cast<float>(base.value(QStringLiteral("blur"), 0.0).toDouble());
        m_vignette = static_cast<float>(base.value(QStringLiteral("vignette"), 0.0).toDouble());
        m_grain = static_cast<float>(base.value(QStringLiteral("grain"), 0.0).toDouble());
        m_timeSeed = static_cast<float>(std::fmod(ctrl->playheadSecs() * 17.3, 100.0));
    }

    void render(QRhiCommandBuffer *cb) override {
        QRhi *r = rhi();
        if (!r || !renderTarget()) return;

        if (m_hasPendingUpload) {
            if (!m_tex || m_texW != m_pendingW || m_texH != m_pendingH) {
                createBaseTexture(r, m_pendingW, m_pendingH);
            }
        }
        if (m_hasPendingOverlayUpload) {
            if (!m_overlayTex || m_overlayTexW != m_pendingOverlayW || m_overlayTexH != m_pendingOverlayH) {
                createOverlayTexture(r, m_pendingOverlayW, m_pendingOverlayH);
            }
        }
        rebuildPipelineIfNeeded(r);
        if (!m_pipeline || !m_srb) return;

        QRhiResourceUpdateBatch *u = r->nextResourceUpdateBatch();
        if (m_hasPendingUpload && m_tex && !m_stagingRgba.empty()) {
            const int byteCount = static_cast<int>(static_cast<size_t>(m_pendingW) * m_pendingH * 4);
            if (static_cast<int>(m_stagingRgba.size()) >= byteCount) {
                QRhiTextureSubresourceUploadDescription sub(m_stagingRgba.data(), byteCount);
                u->uploadTexture(m_tex.get(), QRhiTextureUploadDescription({0, 0, sub}));
                m_uploadedGen = m_pendingGen;
                m_uploadedFrameIndex = m_pendingFrameIndex;
            }
            m_hasPendingUpload = false;
        }
        if (m_hasPendingOverlayUpload && m_overlayTex && !m_overlayStagingRgba.empty()) {
            const int byteCount = static_cast<int>(static_cast<size_t>(m_pendingOverlayW) * m_pendingOverlayH * 4);
            if (static_cast<int>(m_overlayStagingRgba.size()) >= byteCount) {
                QRhiTextureSubresourceUploadDescription sub(m_overlayStagingRgba.data(), byteCount);
                u->uploadTexture(m_overlayTex.get(), QRhiTextureUploadDescription({0, 0, sub}));
                m_uploadedOverlayGen = m_pendingOverlayGen;
            }
            m_hasPendingOverlayUpload = false;
        }

        const QSize outSize = renderTarget()->pixelSize();
        const float aspect = outSize.height() > 0
                                 ? static_cast<float>(outSize.width()) / static_cast<float>(outSize.height())
                                 : 16.0f / 9.0f;
        const float tw = static_cast<float>(std::max<uint32_t>(1, m_texW));
        const float th = static_cast<float>(std::max<uint32_t>(1, m_texH));

        CompositorUniformBlock ub{};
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
        ub.xform[0] = m_posX;
        ub.xform[1] = m_posY;
        ub.xform[2] = m_scaleX;
        ub.xform[3] = m_scaleY;
        ub.xform2[0] = m_rotRad;
        ub.xform2[1] = m_opacity;
        ub.xform2[2] = m_blendMode;
        ub.xform2[3] = tw / th;
        ub.mask[0] = m_maskType;
        ub.mask[1] = m_maskSizeX;
        ub.mask[2] = m_maskSizeY;
        ub.mask[3] = m_maskFeather;
        ub.mask2[0] = m_maskCenterX;
        ub.mask2[1] = m_maskCenterY;
        ub.mask2[2] = m_maskRotRad;
        ub.mask2[3] = m_maskInvert;
        ub.fx[0] = m_blur;
        ub.fx[1] = m_vignette;
        ub.fx[2] = m_grain;
        ub.fx[3] = m_timeSeed;
        ub.bg[0] = m_bgR;
        ub.bg[1] = m_bgG;
        ub.bg[2] = m_bgB;
        ub.bg[3] = m_bgBlurMode;
        ub.ovRect[0] = m_ovCx;
        ub.ovRect[1] = m_ovCy;
        ub.ovRect[2] = m_ovHalfW;
        ub.ovRect[3] = m_ovHalfH;
        ub.ovStyle[0] = m_ovOpacity;
        ub.ovStyle[1] = 0.0f;
        ub.ovStyle[2] = m_ovRotRad;
        ub.ovStyle[3] = m_hasOverlay ? 1.0f : 0.0f;

        u->updateDynamicBuffer(m_ubuf.get(), 0, sizeof(CompositorUniformBlock), &ub);

        cb->beginPass(renderTarget(), QColor(0, 0, 0, 255), {1.0f, 0}, u);
        cb->setGraphicsPipeline(m_pipeline.get());
        cb->setViewport(QRhiViewport(0, 0, outSize.width(), outSize.height()));
        cb->setShaderResources(m_srb.get());
        cb->draw(3);
        cb->endPass();
    }

private:
    void createBaseTexture(QRhi *r, uint32_t w, uint32_t h) {
        m_tex.reset(r->newTexture(QRhiTexture::RGBA8, QSize(static_cast<int>(w), static_cast<int>(h)), 1));
        m_tex->create();
        m_texW = w;
        m_texH = h;
        m_srbDirty = true;
    }

    void createOverlayTexture(QRhi *r, uint32_t w, uint32_t h) {
        m_overlayTex.reset(r->newTexture(QRhiTexture::RGBA8, QSize(static_cast<int>(w), static_cast<int>(h)), 1));
        m_overlayTex->create();
        m_overlayTexW = w;
        m_overlayTexH = h;
        m_srbDirty = true;
    }

    void rebuildPipelineIfNeeded(QRhi *r) {
        if (!renderTarget() || !m_ubuf || !m_tex || !m_overlayTex || !m_panoSampler || !m_clampSampler) return;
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
                    m_panoSampler.get()),
                QRhiShaderResourceBinding::sampledTexture(
                    2,
                    QRhiShaderResourceBinding::FragmentStage,
                    m_overlayTex.get(),
                    m_clampSampler.get()),
            });
            m_srb->create();
            m_srbDirty = false;
        }

        QRhiRenderPassDescriptor *rp = renderTarget()->renderPassDescriptor();
        if (!m_pipeline || m_lastRp != rp) {
            const QShader vs = loadShader(QStringLiteral(":/shaders/compositor.vert.qsb"));
            const QShader fs = loadShader(QStringLiteral(":/shaders/compositor.frag.qsb"));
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

    CutitEngine *m_engine = nullptr;
    std::unique_ptr<QRhiBuffer> m_ubuf;
    std::unique_ptr<QRhiTexture> m_tex;
    std::unique_ptr<QRhiTexture> m_overlayTex;
    std::unique_ptr<QRhiSampler> m_panoSampler;
    std::unique_ptr<QRhiSampler> m_clampSampler;
    std::unique_ptr<QRhiShaderResourceBindings> m_srb;
    std::unique_ptr<QRhiGraphicsPipeline> m_pipeline;
    QRhiRenderPassDescriptor *m_lastRp = nullptr;

    uint32_t m_texW = 0, m_texH = 0;
    uint32_t m_overlayTexW = 0, m_overlayTexH = 0;
    bool m_srbDirty = true;
    bool m_minimapOnly = false;
    bool m_lastUploadedWasPano = true;

    std::vector<uint8_t> m_stagingRgba;
    std::vector<uint8_t> m_overlayStagingRgba;
    uint64_t m_uploadedGen = 0, m_pendingGen = 0;
    uint64_t m_uploadedOverlayGen = 0, m_pendingOverlayGen = 0;
    uint32_t m_uploadedFrameIndex = 0, m_pendingFrameIndex = 0;
    uint32_t m_pendingW = 0, m_pendingH = 0;
    uint32_t m_pendingOverlayW = 0, m_pendingOverlayH = 0;
    bool m_hasPendingUpload = false;
    bool m_hasPendingOverlayUpload = false;

    float m_yawRad = 0.0f, m_pitchRad = 0.0f, m_rollRad = 0.0f, m_fovRad = 86.0f * kDegToRad;
    float m_mode = 0.0f, m_abSplit = -1.0f;
    float m_dlogLut = 0.0f, m_exposure = 0.0f, m_contrast = 0.0f, m_saturation = 0.0f, m_tempShift = 0.0f;
    float m_showRoi = 0.0f, m_sourceKind = 0.0f;
    float m_posX = 0.0f, m_posY = 0.0f, m_scaleX = 1.0f, m_scaleY = 1.0f, m_rotRad = 0.0f, m_opacity = 1.0f, m_blendMode = 0.0f;
    float m_maskType = 0.0f, m_maskSizeX = 0.68f, m_maskSizeY = 0.68f, m_maskFeather = 0.06f;
    float m_maskCenterX = 0.5f, m_maskCenterY = 0.5f, m_maskRotRad = 0.0f, m_maskInvert = 0.0f;
    float m_blur = 0.0f, m_vignette = 0.0f, m_grain = 0.0f, m_timeSeed = 0.0f;
    float m_bgR = 0.0f, m_bgG = 0.0f, m_bgB = 0.0f, m_bgBlurMode = 0.0f;
    float m_ovCx = 0.78f, m_ovCy = 0.24f, m_ovHalfW = 0.16f, m_ovHalfH = 0.16f, m_ovOpacity = 1.0f, m_ovRotRad = 0.0f;
    bool m_hasFrame = false;
    bool m_hasOverlay = false;

    bool m_wasSmoothPlaying = false;
    double m_smoothFramePos = 0.0;
    double m_avgVsyncSec = 0.0;
    QElapsedTimer m_syncClock;
    qint64 m_lastSyncNs = 0;
};

} // namespace

CutitViewportItem::CutitViewportItem(QQuickItem *parent)
    : QQuickRhiItem(parent) {
    setAlphaBlending(false);
    QObject::connect(this, &QQuickItem::windowChanged, this, &CutitViewportItem::bindWindow);
}

QQuickRhiItemRenderer *CutitViewportItem::createRenderer() {
    return new CutitViewportRenderer();
}

void CutitViewportItem::bindWindow(QQuickWindow *win) {
    if (m_winConn) {
        QObject::disconnect(m_winConn);
        m_winConn = {};
    }
    if (win) {
        m_winConn = QObject::connect(
            win, &QQuickWindow::frameSwapped,
            this, &CutitViewportItem::onFrameSwapped,
            Qt::QueuedConnection);
    }
}

void CutitViewportItem::onFrameSwapped() {
    if (!isVisible() || !m_controller) return;
    if (m_controller->isPlaying() && m_controller->activeBaseIsPano360() &&
        ((m_controller->reframeTrackMode() == 1 && m_controller->hasImuTrack()) ||
         (m_controller->reframeTrackMode() == 2 && m_controller->hasSubjectTrack()) ||
         m_controller->hasAnimatedKeyframes())) {
        update();
    }
}

void CutitViewportItem::setController(CutitController *c) {
    if (m_controller == c) return;
    QObject::disconnect(m_visualConn);
    QObject::disconnect(m_reframeConn);
    QObject::disconnect(m_subjectConn);
    QObject::disconnect(m_kfConn);
    QObject::disconnect(m_playConn);
    QObject::disconnect(m_previewConn);
    QObject::disconnect(m_projectConn);

    m_controller = c;
    if (m_controller) {
        m_visualConn = QObject::connect(m_controller, &CutitController::activeVisualChanged, this, &QQuickItem::update);
        m_reframeConn = QObject::connect(m_controller, &CutitController::reframeChanged, this, &QQuickItem::update);
        m_subjectConn = QObject::connect(m_controller, &CutitController::subjectChanged, this, &QQuickItem::update);
        m_kfConn = QObject::connect(m_controller, &CutitController::keyframesChanged, this, &QQuickItem::update);
        m_playConn = QObject::connect(m_controller, &CutitController::playbackChanged, this, &QQuickItem::update);
        m_previewConn = QObject::connect(m_controller, &CutitController::previewUiChanged, this, &QQuickItem::update);
        m_projectConn = QObject::connect(m_controller, &CutitController::projectChanged, this, &QQuickItem::update);
    }
    emit controllerChanged();
    update();
}

void CutitViewportItem::setMinimapOnly(bool v) {
    if (m_minimapOnly != v) {
        m_minimapOnly = v;
        emit paramsChanged();
        update();
    }
}

void CutitViewportItem::setFrameGeneration(quint64 g) {
    if (m_frameGeneration != g) {
        m_frameGeneration = g;
        emit paramsChanged();
        update();
    }
}
