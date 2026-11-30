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
    float lens[4];    // eyez (0..1), roi_aspect, reserved, reserved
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
        if (!m_gradeTex) {
            m_gradeTex.reset(r->newTexture(QRhiTexture::RGBA32F, QSize(512, 512), 1));
            m_gradeTex->create();
            m_gradeDirty = true;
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
        m_controller = ctrl;
        m_engine = ctrl ? ctrl->engineHandle() : nullptr;

        PanoPlaybackSnapshot snap{};
        float syncedFrameAgeSec = 0.0f;
        if (m_engine) {
            pano_wb_get_snapshot(m_engine, &snap);
            syncedFrameAgeSec = snap.frame_age_secs;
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
                float copiedAgeSec = 0.0f;
                const uint64_t gen = pano_wb_copy_frame_rgba_timed(
                    m_engine, m_uploadedGen, m_stagingRgba.data(), m_stagingRgba.size(),
                    &w, &h, &kind, &frameIdx, &copiedAgeSec);
                if (gen != 0 && w > 0 && h > 0) {
                    syncedFrameAgeSec = copiedAgeSec;
                    // Minimap (renderMode == 6) 仅约 150×75 像素：8× 步进下采样上传 (200KB vs 13.1MB)，
                    // 将每帧双份 GPU 纹理上传带宽削减 98%，彻底消除与 Metal 拼接器的总线竞争。
                    if (item->renderMode() == 6 && w >= 640 && h >= 320) {
                        const uint32_t mw = w / 8;
                        const uint32_t mh = h / 8;
                        m_minimapRgba.resize(static_cast<size_t>(mw) * mh * 4);
                        for (uint32_t y = 0; y < mh; ++y) {
                            const uint8_t *srcRow =
                                m_stagingRgba.data() + static_cast<size_t>(y * 8 + 4) * w * 4;
                            uint8_t *dstRow = m_minimapRgba.data() + static_cast<size_t>(y) * mw * 4;
                            for (uint32_t x = 0; x < mw; ++x) {
                                std::memcpy(dstRow + x * 4, srcRow + (x * 8 + 4) * 4, 4);
                            }
                        }
                        m_pendingGen = gen;
                        m_pendingW = mw;
                        m_pendingH = mh;
                        m_pendingUseMinimap = true;
                    } else {
                        m_pendingGen = gen;
                        m_pendingW = w;
                        m_pendingH = h;
                        m_pendingUseMinimap = false;
                    }
                    m_pendingFrameIndex = frameIdx;
                    m_sourceKind = static_cast<float>(kind);
                    m_hasPendingUpload = true;
                    if (!m_hasFrame) m_gradeDirty = true;
                    m_hasFrame = true;

                    const qint64 publishNs =
                        syncEnterNs -
                        static_cast<qint64>(static_cast<double>(syncedFrameAgeSec) * 1e9);
                    if (m_lastNewFrameNs > 0 && frameIdx == m_lastTrackedFrameIndex + 1) {
                        const double fdt = (publishNs - m_lastNewFrameNs) * 1e-9;
                        if (fdt >= 0.008 && fdt <= 0.120) {
                            if (m_avgFramePeriodSec <= 0.0) {
                                m_avgFramePeriodSec = fdt;
                            } else {
                                m_avgFramePeriodSec += (fdt - m_avgFramePeriodSec) * 0.12;
                            }
                        }
                    }
                    m_lastNewFrameNs = publishNs;
                    m_lastTrackedFrameIndex = frameIdx;
                }
            } else {
                const double copyElapsedSec =
                    std::max(0.0, (m_syncClock.nsecsElapsed() - syncEnterNs) * 1e-9);
                syncedFrameAgeSec = static_cast<float>(
                    std::max(0.0, static_cast<double>(snap.frame_age_secs) - copyElapsedSec));
                m_hasFrame = true;
            }
        } else {
            m_hasFrame = false;
        }

        // 移动跟随、主体跟踪 & 关键帧运镜模式的恒速锁定单调 VSync 亚帧插值：
        // 1) 同锁原子读取 `(activeFrameIndex, syncedFrameAgeSec)` 并反推精确发布时刻，消除 VSync 量化抖动；
        // 2) 以连续比例速率微调 `[0.72, 1.28]` 取代跨帧硬跳 `max(pos, frameBase)` 与 `0.98` 软墙急刹，
        //    使 120Hz 每帧步长恒定度达 ~1.19×，即使 `Yaw 平滑 = 0` 也丝滑等速推进、零顿挫；
        // 3) 后台视觉 FOE 完成安装偏角标定升级时自动启用 ~0.5s 指数过渡混合，杜绝播放中途视角瞬跳。
        double yawDeg = item->yaw();
        double pitchDeg = item->pitch();
        double rollDeg = item->roll();
        double fovDeg = item->fov();
        double eyezVal = item->eyez();
        const bool imuFollowActive =
            ctrl && ctrl->reframeTrackMode() == 1 && ctrl->hasImuTrack();
        const bool subjectFollowActive =
            ctrl && ctrl->reframeTrackMode() == 2 && ctrl->hasSubjectTrack();
        const bool keyframeAnimActive = ctrl && ctrl->hasAnimatedKeyframes();
        double syncDtSec = 0.0;
        if (m_engine && m_hasFrame && (imuFollowActive || subjectFollowActive || keyframeAnimActive)) {
            const uint32_t activeFrameIndex =
                m_hasPendingUpload ? m_pendingFrameIndex : m_uploadedFrameIndex;
            double evalFramePos = static_cast<double>(activeFrameIndex);
            if (snap.is_playing != 0 && snap.is_loading == 0) {
                const double nominalFps = snap.content_fps > 1.0f
                                              ? static_cast<double>(snap.content_fps)
                                              : 29.97003;
                if (m_avgFramePeriodSec <= 0.005) {
                    m_avgFramePeriodSec = 1.0 / nominalFps;
                }
                const double effectiveFps = 1.0 / m_avgFramePeriodSec;
                const double frameBase = static_cast<double>(activeFrameIndex);
                const double ageFrames =
                    std::clamp(static_cast<double>(syncedFrameAgeSec) * effectiveFps, 0.0, 1.60);
                const double targetFrame = frameBase + ageFrames;
                const double dtSec = (m_lastSyncNs > 0)
                                         ? std::clamp((syncEnterNs - m_lastSyncNs) * 1e-9, 0.0, 0.1)
                                         : 0.0;
                syncDtSec = dtSec;
                m_lastSyncNs = syncEnterNs;

                if (dtSec >= 0.004 && dtSec <= 0.040) {
                    if (m_avgVsyncSec <= 0.0) {
                        m_avgVsyncSec = dtSec;
                    } else {
                        m_avgVsyncSec += (dtSec - m_avgVsyncSec) * 0.08;
                    }
                }

                const bool jumpedOrLooped =
                    !m_wasSmoothPlaying ||
                    (frameBase + 0.65 < m_smoothFramePos) ||
                    (frameBase - m_smoothFramePos > 3.5);
                if (jumpedOrLooped) {
                    m_smoothFramePos = targetFrame;
                    m_wasSmoothPlaying = true;
                } else if (dtSec > 1e-4) {
                    const double vsyncSec =
                        (m_avgVsyncSec > 0.0 && std::abs(dtSec - m_avgVsyncSec) < m_avgVsyncSec * 0.45)
                            ? m_avgVsyncSec
                            : dtSec;
                    const double nominalStep = vsyncSec * effectiveFps;
                    const double err = targetFrame - m_smoothFramePos;
                    const double rateScale = std::clamp(1.0 + err * 0.35, 0.72, 1.28);
                    const double nextPos = std::clamp(
                        m_smoothFramePos + nominalStep * rateScale,
                        frameBase - 0.35,
                        frameBase + 1.65);
                    const double maxFrame = static_cast<double>(
                        std::max<uint32_t>(1, snap.total_frames) - 1);
                    m_smoothFramePos = std::clamp(
                        std::max(m_smoothFramePos, nextPos), 0.0, maxFrame);
                }
                evalFramePos = m_smoothFramePos;
            } else {
                m_wasSmoothPlaying = false;
                m_lastSyncNs = 0;
                m_lastNewFrameNs = 0;
                m_avgFramePeriodSec = 0.0;
                m_smoothFramePos = evalFramePos;
                m_revBlendYaw = 0.0;
                m_revBlendPitch = 0.0;
                m_revBlendRoll = 0.0;
            }

            if (imuFollowActive) {
                float baseYaw = 0.0f;
                float basePitch = 0.0f;
                float baseRoll = 0.0f;
                if (pano_wb_eval_imu_track_subframe_3axis(
                        m_engine,
                        evalFramePos,
                        static_cast<float>(ctrl->imuYawSmoothness()),
                        static_cast<float>(ctrl->imuPitchSmoothness()),
                        static_cast<float>(ctrl->imuRollSmoothness()),
                        ctrl->imuFollowPitch() ? 1 : 0,
                        ctrl->imuFollowRoll() ? 1 : 0,
                        ctrl->imuReverse() ? 1 : 0,
                        &baseYaw,
                        &basePitch,
                        &baseRoll)) {
                    const uint64_t curRev = ctrl->velocityTrackRev();
                    auto shortestDeg = [](double from, double to) {
                        double d = std::fmod(to - from + 540.0, 360.0);
                        if (d < 0.0) d += 360.0;
                        return d - 180.0;
                    };
                    if (m_hasLastImuBase && curRev != m_lastVelocityRev &&
                        snap.is_playing != 0 && snap.is_loading == 0) {
                        m_revBlendYaw += shortestDeg(static_cast<double>(baseYaw), m_lastImuBaseYaw);
                        m_revBlendPitch += static_cast<double>(m_lastImuBasePitch) - static_cast<double>(basePitch);
                        m_revBlendRoll += shortestDeg(static_cast<double>(baseRoll), m_lastImuBaseRoll);
                    }
                    if (syncDtSec > 0.0) {
                        const double decay = std::exp(-syncDtSec / 0.22);
                        m_revBlendYaw *= decay;
                        m_revBlendPitch *= decay;
                        m_revBlendRoll *= decay;
                        if (std::abs(m_revBlendYaw) < 1e-3) m_revBlendYaw = 0.0;
                        if (std::abs(m_revBlendPitch) < 1e-3) m_revBlendPitch = 0.0;
                        if (std::abs(m_revBlendRoll) < 1e-3) m_revBlendRoll = 0.0;
                    }
                    m_lastVelocityRev = curRev;
                    m_lastImuBaseYaw = static_cast<double>(baseYaw);
                    m_lastImuBasePitch = static_cast<double>(basePitch);
                    m_lastImuBaseRoll = static_cast<double>(baseRoll);
                    m_hasLastImuBase = true;

                    yawDeg = static_cast<double>(baseYaw) + m_revBlendYaw + ctrl->imuOffsetYaw();
                    pitchDeg = std::clamp(
                        static_cast<double>(basePitch) + m_revBlendPitch + ctrl->imuOffsetPitch(),
                        -89.5, 89.5);
                    rollDeg = static_cast<double>(baseRoll) + m_revBlendRoll + ctrl->imuOffsetRoll();
                }
            } else {
                m_hasLastImuBase = false;
                m_revBlendYaw = 0.0;
                m_revBlendPitch = 0.0;
                m_revBlendRoll = 0.0;
                if (subjectFollowActive) {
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
                            ctrl->eyezMode(),
                            &baseYaw,
                            &basePitch,
                            &targetFov)) {
                        yawDeg = static_cast<double>(baseYaw) + ctrl->subjectOffsetYaw();
                        pitchDeg = static_cast<double>(basePitch) + ctrl->subjectOffsetPitch();
                        if (ctrl->subjectAutoZoom()) {
                            fovDeg = std::clamp(static_cast<double>(targetFov), 15.0, ctrl->maxFov());
                        }
                        eyezVal = ctrl->effectiveEyezForFov(fovDeg);
                    }
                } else if (keyframeAnimActive && snap.is_playing != 0 && snap.is_loading == 0) {
                    ctrl->evalKeyframesAtFramePos(
                        evalFramePos, yawDeg, pitchDeg, rollDeg, fovDeg, &eyezVal);
                }
            }
        } else {
            m_wasSmoothPlaying = false;
            m_lastSyncNs = 0;
            m_hasLastImuBase = false;
            m_revBlendYaw = 0.0;
            m_revBlendPitch = 0.0;
            m_revBlendRoll = 0.0;
        }

        m_yawRad = static_cast<float>(yawDeg) * kDegToRad;
        m_pitchRad = static_cast<float>(pitchDeg) * kDegToRad;
        m_rollRad = static_cast<float>(rollDeg) * kDegToRad;
        m_fovRad = static_cast<float>(fovDeg) * kDegToRad;
        m_eyez = static_cast<float>(std::clamp(eyezVal, 0.0, 1.0));
        m_roiAspect = ctrl ? static_cast<float>(ctrl->reframeAspectRatio()) : 16.0f / 9.0f;
        const float nextMode = static_cast<float>(item->renderMode());
        if ((m_mode >= 5) != (nextMode >= 5)) m_gradeDirty = true;
        m_mode = nextMode;
        m_abSplit = item->abCompare() ? static_cast<float>(item->abSplit()) : -1.0f;
        const int recovery = ctrl ? ctrl->previewRecovery(item->dlogLut()) : 0;
        const bool avata = ctrl && ctrl->currentAvata();
        const PanoColorGrade grade{float(item->exposure()), float(item->contrast()),
                                   float(item->saturation()), float(item->temperature())};
        const int output = ctrl ? ctrl->colorOutput() : 0;
        const int clip = ctrl ? ctrl->currentClipIndex() : -1;
        const QString root = ctrl ? ctrl->resourceRoot() : QString();
        if (m_output != output || m_clip != clip || m_root != root || m_recovery != recovery || avata != m_avata || std::memcmp(&grade, &m_grade, sizeof(grade)) != 0) {
            m_output = output;
            m_clip = clip;
            m_root = root;
            m_recovery = recovery;
            m_avata = avata;
            m_grade = grade;
            m_gradeDirty = true;
        }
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
        const bool brightSdr = m_output >= 3 && m_output <= 6
            && (m_recovery == 0 || m_recovery == 1 || m_recovery == 4 || m_recovery == 7 || m_recovery == 8);
        const bool neural = m_output == 2 || brightSdr;
        const bool wantsHdr = neural && m_mode < 5 && m_hasFrame;
        if (wantsHdr && (!m_hdrTex || m_hdrTex->pixelSize() != m_tex->pixelSize())) {
            m_hdrTex.reset(r->newTexture(QRhiTexture::RGBA8, m_tex->pixelSize(), 1));
            m_hdrTex->create();
            m_srbDirty = true;
        } else if (!wantsHdr && m_hdrTex) {
            m_hdrTex.reset();
            m_srbDirty = true;
        }
        rebuildPipelineIfNeeded(r);
        if (!m_pipeline || !m_srb) return;

        QRhiResourceUpdateBatch *u = r->nextResourceUpdateBatch();
        const bool refreshColor = m_gradeDirty;
        if (m_gradeDirty) {
            m_gradeDirty = false;
            m_hdrReady = false;
            m_hdr.reset();
            if (wantsHdr) {
                m_hdr.reset(pano_wb_hdr_monitor_new(m_root.toUtf8().constData(), m_recovery, m_avata, m_grade, m_output));
                if (!m_hdr) reportHdrError();
            }
            m_gradeMode = 0;
            const bool gradeActive = !neural && (m_output > 0 || m_recovery > 0 || m_grade.exposure != 0 || m_grade.contrast != 0
                || m_grade.saturation != 0 || m_grade.temperature != 5200);
            if (gradeActive) {
                m_gradePixels.resize(512 * 512 * 4);
                m_gradeMode = pano_wb_color_atlas(m_recovery, m_avata, m_grade, m_output,
                                                    m_gradePixels.data(), m_gradePixels.size(), &m_gradeSize);
                if (m_gradeMode) {
                    QRhiTextureSubresourceUploadDescription sub(m_gradePixels.data(), int(m_gradePixels.size()*sizeof(float)));
                    u->uploadTexture(m_gradeTex.get(), QRhiTextureUploadDescription({0, 0, sub}));
                }
            }
        }
        if (m_hdr && m_hasFrame && (m_hasPendingUpload || refreshColor)) {
            const size_t bytes = size_t(m_pendingW) * m_pendingH * 4;
            const auto &raw = m_pendingUseMinimap ? m_minimapRgba : m_stagingRgba;
            m_hdrPixels.assign(raw.begin(), raw.begin() + bytes);
            m_hdrReady = pano_wb_hdr_monitor_render(m_hdr.get(), m_pendingW, m_pendingH, m_pendingFrameIndex,
                                                   m_hdrPixels.data(), bytes);
            if (m_hdrReady) {
                QRhiTextureSubresourceUploadDescription sub(m_hdrPixels.data(), int(bytes));
                u->uploadTexture(m_hdrTex.get(), QRhiTextureUploadDescription({0, 0, sub}));
            } else {
                reportHdrError();
                m_hdr.reset();
            }
        }
        if (m_hasPendingUpload && m_tex) {
            const uint8_t *uploadSrc =
                m_pendingUseMinimap ? m_minimapRgba.data() : m_stagingRgba.data();
            QRhiTextureSubresourceUploadDescription sub(
                uploadSrc,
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
        ub.color[0] = float(m_gradeSize);
        ub.flags[0] = m_hdrReady ? 3.0f : float(m_gradeMode);
        ub.flags[1] = m_showRoi;
        ub.flags[2] = m_sourceKind;
        ub.flags[3] = m_hasFrame ? 1.0f : 0.0f;
        ub.texSize[0] = tw;
        ub.texSize[1] = th;
        ub.texSize[2] = 1.0f / tw;
        ub.texSize[3] = 1.0f / th;
        ub.lens[0] = m_eyez;
        ub.lens[1] = m_roiAspect > 0.1f ? m_roiAspect : aspect;
        ub.lens[2] = 0.0f;
        ub.lens[3] = 0.0f;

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
                QRhiShaderResourceBinding::sampledTexture(2, QRhiShaderResourceBinding::FragmentStage,
                                                          m_gradeTex.get(), m_sampler.get()),
                QRhiShaderResourceBinding::sampledTexture(3, QRhiShaderResourceBinding::FragmentStage,
                                                          m_hdrTex ? m_hdrTex.get() : m_tex.get(), m_sampler.get()),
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

    void reportHdrError() {
        if (m_controller) QMetaObject::invokeMethod(m_controller, "reportHdrPreviewError", Qt::QueuedConnection);
    }

    QPointer<PanoController> m_controller;
    int m_output = 0;
    int m_clip = -1;
    QString m_root;
    std::unique_ptr<PanoHdrPreview, decltype(&pano_wb_hdr_monitor_free)> m_hdr{nullptr, pano_wb_hdr_monitor_free};
    std::unique_ptr<QRhiTexture> m_hdrTex;
    std::vector<uint8_t> m_hdrPixels;
    bool m_hdrReady = false;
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
    std::vector<uint8_t> m_minimapRgba;
    uint64_t m_uploadedGen = 0;
    uint64_t m_pendingGen = 0;
    uint32_t m_uploadedFrameIndex = 0;
    uint32_t m_pendingFrameIndex = 0;
    uint32_t m_lastTrackedFrameIndex = 0;
    uint32_t m_pendingW = 0;
    uint32_t m_pendingH = 0;
    bool m_pendingUseMinimap = false;
    bool m_hasPendingUpload = false;

    float m_yawRad = 0.0f;
    float m_pitchRad = 0.0f;
    float m_rollRad = 0.0f;
    float m_fovRad = 86.0f * kDegToRad;
    float m_eyez = 0.5549f;
    float m_roiAspect = 16.0f / 9.0f;
    float m_mode = 0.0f;
    float m_abSplit = -1.0f;
    std::unique_ptr<QRhiTexture> m_gradeTex;
    std::vector<float> m_gradePixels;
    PanoColorGrade m_grade{0, 0, 0, 5200};
    int m_recovery = 0;
    bool m_avata = false;
    uint32_t m_gradeMode = 0;
    uint32_t m_gradeSize = 33;
    bool m_gradeDirty = true;
    float m_showRoi = 0.0f;
    float m_sourceKind = 0.0f;
    bool m_hasFrame = false;
    bool m_wasSmoothPlaying = false;
    bool m_hasLastImuBase = false;
    uint64_t m_lastVelocityRev = 0;
    double m_lastImuBaseYaw = 0.0;
    double m_lastImuBasePitch = 0.0;
    double m_lastImuBaseRoll = 0.0;
    double m_revBlendYaw = 0.0;
    double m_revBlendPitch = 0.0;
    double m_revBlendRoll = 0.0;
    double m_smoothFramePos = 0.0;
    double m_avgVsyncSec = 0.0;
    double m_avgFramePeriodSec = 0.0;
    QElapsedTimer m_syncClock;
    qint64 m_lastSyncNs = 0;
    qint64 m_lastNewFrameNs = 0;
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
        // 仅主视口 (renderMode <= 2) 按显示器刷新率重绘；小地图按视频帧刷新即可，避免双倍 120Hz 负载。
        if (m_renderMode <= 2) {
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
    QObject::disconnect(m_colorConn);
    m_controller = c;
    if (m_controller) {
        m_colorConn = QObject::connect(m_controller, &PanoController::colorChanged, this, &QQuickItem::update);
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
void PanoViewportItem::setEyez(double v) { if (std::abs(m_eyez - v) > 1e-5) { m_eyez = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setAbCompare(bool v) { if (m_abCompare != v) { m_abCompare = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setAbSplit(double v) { if (m_abSplit != v) { m_abSplit = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setDlogLut(bool v) { if (m_dlogLut != v) { m_dlogLut = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setExposure(double v) { if (m_exposure != v) { m_exposure = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setContrast(double v) { if (m_contrast != v) { m_contrast = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setSaturation(double v) { if (m_saturation != v) { m_saturation = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setTemperature(int v) { if (m_temperature != v) { m_temperature = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setShowRoiBox(bool v) { if (m_showRoiBox != v) { m_showRoiBox = v; emit paramsChanged(); update(); } }
void PanoViewportItem::setFrameGeneration(quint64 g) { if (m_frameGeneration != g) { m_frameGeneration = g; emit paramsChanged(); update(); } }
