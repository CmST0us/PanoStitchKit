// SPDX-License-Identifier: LicenseRef-Proprietary
#include "pano_controller.h"
#include "thumbnail_provider.h"

#include <QDesktopServices>
#include <QDir>
#include <QFileInfo>
#include <QImage>
#include <QMetaObject>
#include <QProcess>
#include <QSettings>
#include <QUrl>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {

double wrapAngle180(double deg) {
    double a = std::fmod(deg + 540.0, 360.0);
    if (a < 0.0) {
        a += 360.0;
    }
    return a - 180.0;
}

double shortestDeltaDeg(double fromDeg, double toDeg) {
    double d = std::fmod(toDeg - fromDeg + 540.0, 360.0);
    if (d < 0.0) {
        d += 360.0;
    }
    return d - 180.0;
}

double computeCurveY(double yaw, double fov) {
    const double n = 0.50 - (yaw / 180.0) * 0.22 - ((fov - 86.0) / 110.0) * 0.22;
    return std::clamp(n, 0.16, 0.84);
}

QString formatSmpte(double secs, double fps) {
    const double s = std::max(0.0, secs);
    const int mm = static_cast<int>(s) / 60;
    const int ss = static_cast<int>(s) % 60;
    const int ff = static_cast<int>(std::fmod(s, 1.0) * std::max(1.0, fps));
    return QStringLiteral("%1:%2:%3")
        .arg(mm, 2, 10, QLatin1Char('0'))
        .arg(ss, 2, 10, QLatin1Char('0'))
        .arg(ff, 2, 10, QLatin1Char('0'));
}

QString formatMinSec(double secs) {
    const double s = std::max(0.0, secs);
    const int mm = static_cast<int>(s) / 60;
    const double rem = s - mm * 60.0;
    return QStringLiteral("%1:%2")
        .arg(mm, 2, 10, QLatin1Char('0'))
        .arg(rem, 4, 'f', 1, QLatin1Char('0'));
}

// 与 crates/contracts/src/reframe.rs::optimal_eyez 逐项严格一致：
// 按垂直视场角 fovDeg 与取景画幅宽高比 aspect 自动求解边缘拉伸与直线桶形弯曲的帕累托最优点。
double optimalEyez(double fovDeg, double aspect) {
    if (!std::isfinite(fovDeg) || !std::isfinite(aspect)) {
        return 0.0;
    }
    const double fovClamped = std::clamp(fovDeg, 5.0, 179.0);
    const double asp = std::clamp(aspect, 0.25, 4.0);
    const double halfY = fovClamped * (3.14159265358979323846 / 180.0) * 0.5;
    const double diag = std::hypot(1.0, asp);
    const double thetaPDeg =
        2.0 * std::atan(std::tan(halfY * 0.5) * 0.88 * diag) * (180.0 / 3.14159265358979323846);
    if (thetaPDeg <= 22.0) {
        return 0.0;
    }
    const double u = (thetaPDeg - 22.0) / 19.0;
    const double u2 = u * u;
    const double base = 0.64 * u2 / (1.0 + u2);
    const double extraT = std::clamp((thetaPDeg - 78.0) / 36.0, 0.0, 1.0);
    return std::clamp(base + 0.18 * extraT * extraT, 0.0, 0.82);
}

// 与 crates/contracts/src/reframe.rs::optimal_linear_eyez 逐项严格一致：
// 线性去畸变（Dewarping）微球心后移曲线，在人眼直线弯曲阈值内消除广角边缘拉伸。
double optimalLinearEyez(double fovDeg, double aspect) {
    if (!std::isfinite(fovDeg) || !std::isfinite(aspect)) {
        return 0.0;
    }
    const double fovClamped = std::clamp(fovDeg, 5.0, 160.0);
    const double asp = std::clamp(aspect, 0.25, 4.0);
    const double halfY = fovClamped * (3.14159265358979323846 / 180.0) * 0.5;
    const double diag = std::hypot(1.0, asp);
    const double thetaPDeg =
        2.0 * std::atan(std::tan(halfY * 0.5) * 0.88 * diag) * (180.0 / 3.14159265358979323846);
    if (thetaPDeg <= 24.0) {
        return 0.0;
    }
    const double u = (thetaPDeg - 24.0) / 21.0;
    const double u2 = u * u;
    return std::clamp(0.38 * u2 / (0.85 + u2), 0.0, 0.38);
}

double presetEyez(int preset, double fovDeg, double aspect) {
    if (preset == 1) {
        return optimalLinearEyez(fovDeg, aspect); // 线性：直线优先微球心偏置（消除边缘拉伸）
    }
    if (preset == 3) {
        return 1.0; // 小行星：共形球极投影
    }
    return optimalEyez(fovDeg, aspect); // 广角 / 超广：帕累托最优自动平衡
}

int presetToReframeRenderMode(int preset) {
    if (preset == 3) {
        return 2; // Stereographic / 小行星
    }
    return 0; // General Perspective (线性 optimalLinearEyez, 广角/超广 optimalEyez)
}

uint32_t presetToExportReframeProjection(int preset) {
    if (preset == 1) {
        return 4; // Linear (optimal_linear_eyez(fov, aspect))
    }
    if (preset == 3) {
        return 2; // Stereographic
    }
    return 3; // Natural (optimal_eyez(fov, aspect))
}

QString policyToCliString(int policy) {
    switch (policy) {
    case 1:
        return QStringLiteral("speed");
    case 2:
        return QStringLiteral("realtime");
    default:
        return QStringLiteral("default");
    }
}

} // namespace

PanoController::PanoController(QObject *parent)
    : QObject(parent) {
    loadDenoiseSettings();
    m_engine = pano_wb_create(&PanoController::onEngineNotify, this);
    resolveResources(QString());
    pollEngine();
}

PanoController::~PanoController() {
    if (m_engine) {
        pano_wb_destroy(m_engine);
        m_engine = nullptr;
    }
}

void PanoController::onEngineNotify(void *userData) {
    auto *self = static_cast<PanoController *>(userData);
    if (!self) {
        return;
    }
    bool expected = false;
    if (self->m_notifyQueued.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        QMetaObject::invokeMethod(self, &PanoController::pollEngine, Qt::QueuedConnection);
    }
}

void PanoController::resolveResources(const QString &configured) {
    char buf[1024] = {};
    const QByteArray cfgUtf8 = configured.toUtf8();
    const int ok = pano_wb_resolve_resources(cfgUtf8.constData(), buf, sizeof(buf));
    m_resourcesValid = (ok != 0);
    m_resourceRoot = m_resourcesValid ? QString::fromUtf8(buf) : configured;
    if (m_engine) {
        const QByteArray resUtf8 = m_resourceRoot.toUtf8();
        pano_wb_set_resource_root(m_engine, resUtf8.constData());
        m_hasCoreMlTracking = (pano_wb_coreml_tracking_available(m_engine) != 0);
    } else {
        m_hasCoreMlTracking = false;
    }
    emit resourcesChanged();
}

void PanoController::loadDenoiseSettings() {
    QSettings settings;
    m_flatDenoiseChecked = settings.value(QStringLiteral("key_export_denoise_checked"), false).toBool();
    m_flatDenoiseType = std::clamp(settings.value(QStringLiteral("key_export_denoise_type"), 0).toInt(), 0, 1);
    m_panoDenoiseChecked = settings.value(QStringLiteral("key_export_pano_denoise_checked"), false).toBool();
    m_panoDenoiseType = std::clamp(settings.value(QStringLiteral("key_export_pano_denoise_type"), 0).toInt(), 0, 1);
}

void PanoController::saveDenoiseSettings() const {
    QSettings settings;
    settings.setValue(QStringLiteral("key_export_denoise_checked"), m_flatDenoiseChecked);
    settings.setValue(QStringLiteral("key_export_denoise_type"), m_flatDenoiseType);
    settings.setValue(QStringLiteral("key_export_pano_denoise_checked"), m_panoDenoiseChecked);
    settings.setValue(QStringLiteral("key_export_pano_denoise_type"), m_panoDenoiseType);
}

void PanoController::setError(const QString &err) {
    if (m_lastError == err) {
        return;
    }
    m_lastError = err;
    emit errorChanged();
}

void PanoController::clearError() {
    setError(QString());
}

void PanoController::pollEngine() {
    m_notifyQueued.store(false, std::memory_order_release);
    if (!m_engine) {
        return;
    }

    PanoPlaybackSnapshot snap{};
    pano_wb_get_snapshot(m_engine, &snap);
    m_gpuBackend = snap.gpu_backend;

    const bool frameChanged = (snap.frame_generation != m_frameGen);
    m_frameGen = snap.frame_generation;

    const bool playChanged = (m_isPlaying != (snap.is_playing != 0)) ||
                             (m_isLoading != (snap.is_loading != 0));
    m_isPlaying = (snap.is_playing != 0);
    m_isLoading = (snap.is_loading != 0);

    // Poll background Visual-IMU FOE velocity analysis progress & automatic track upgrade
    bool velocityChanged = false;
    uint8_t velStatus = 0;
    float velProgress = 0.0f;
    uint64_t velRev = 0;
    pano_wb_get_velocity_analysis_state(m_engine, &velStatus, &velProgress, &velRev);
    if (velStatus != m_velocityStatus ||
        std::abs(velProgress - m_velocityProgress) > 0.02f ||
        velRev != m_velocityTrackRev) {
        const bool revChanged = (velRev != m_velocityTrackRev);
        m_velocityStatus = velStatus;
        m_velocityProgress = velProgress;
        m_velocityTrackRev = velRev;
        velocityChanged = true;
        if (revChanged && m_hasImuTrack) {
            if (m_reframeTrackMode == 1) {
                refreshImuFollowCurve();
                applyImuTrackAtPlayhead();
            }
        }
    }

    // Poll background 360° Subject Tracking state & live partial track updates
    bool subjectChanged = false;
    PanoSubjectTrackStateC sst{};
    pano_wb_get_subject_track_state(m_engine, &sst);
    const bool hasSubjNow = (sst.tracked_frames > 0 && (sst.status == 1 || sst.status == 2));
    const bool usedMlNow = (sst.used_coreml_reid != 0);
    const QString labelNow = QString::fromUtf8(sst.target_label);
    if (sst.status != m_subjectStatus ||
        std::abs(sst.progress - m_subjectProgress) > 0.015f ||
        sst.revision != m_subjectTrackRev ||
        hasSubjNow != m_hasSubjectTrack ||
        sst.target_class_id != m_subjectTargetClassId ||
        usedMlNow != m_subjectUsedCoreMl ||
        labelNow != m_subjectTargetLabel) {
        const bool revChanged = (sst.revision != m_subjectTrackRev);
        m_subjectStatus = sst.status;
        m_subjectProgress = sst.progress;
        m_subjectTrackRev = sst.revision;
        m_subjectAnchorFrame = sst.anchor_frame;
        m_subjectTrackedFrames = sst.tracked_frames;
        m_subjectLockRatio = sst.lock_ratio;
        m_subjectTargetClassId = sst.target_class_id;
        m_subjectUsedCoreMl = usedMlNow;
        m_subjectTargetLabel = labelNow;
        m_hasSubjectTrack = hasSubjNow;
        subjectChanged = true;
        if (revChanged && m_reframeTrackMode == 2) {
            refreshSubjectFollowCurve();
            if (m_hasSubjectTrack) {
                applySubjectTrackAtPlayhead();
            }
            updateSubjectBoxProjection();
            velocityChanged = true; // 通知时间轴曲线刷新 followCurve
        }
    }

    // Frame-locked playhead & camera sync (eliminates 1e-4 threshold drops & paused-seek lag)
    bool posChanged = false;
    if (snap.total_frames > 0) {
        const bool frameIdxChanged =
            (snap.frame_index != m_frameIndex) || (snap.total_frames != m_totalFrames);
        if (frameIdxChanged || m_isPlaying) {
            m_totalFrames = snap.total_frames;
            m_contentFps = snap.content_fps > 1.0f ? snap.content_fps : 30.0f;
            m_frameIndex = snap.frame_index;
            double p = static_cast<double>(m_frameIndex) / std::max<uint32_t>(1, m_totalFrames - 1);
            if (m_isPlaying && p > m_trimOut) {
                p = m_trimIn;
                m_frameIndex = static_cast<uint32_t>(
                    std::round(p * std::max<uint32_t>(1, m_totalFrames - 1)));
                pano_wb_seek_frame(m_engine, m_frameIndex);
            }
            const double clamped = std::clamp(p, 0.0, 1.0);
            if (frameIdxChanged || std::abs(clamped - m_playheadPos) > 1e-6) {
                m_playheadPos = clamped;
                posChanged = true;
                // 播放期间主视口已由 120Hz 渲染线程直接采样亚帧轨迹；GUI 侧读数降频至 ~10Hz，
                // 避免 30Hz QML 文本/滑杆重排阻塞 Qt Quick 渲染线程同步点导致掉帧。
                const bool highRateFollowPlaying =
                    m_isPlaying && (m_reframeTrackMode == 1 || m_reframeTrackMode == 2);
                if (!highRateFollowPlaying || m_frameIndex == 0 || (m_frameIndex % 3) == 0) {
                    interpolateAtPlayhead();
                }
                syncActiveKeyframe();
            }
        }
    }

    // Real 64-bin RGB histogram update (throttled to ~10Hz during playback to minimize QVariant heap churn)
    if (frameChanged && (!m_isPlaying || m_frameIndex == 0 || (m_frameIndex % 3) == 0)) {
        if (m_frameGen > 0) {
            std::array<uint32_t, PANO_HISTOGRAM_BINS> r{}, g{}, b{};
            pano_wb_get_histogram(m_engine, r.data(), g.data(), b.data());
            QVariantList rl, gl, bl;
            rl.reserve(PANO_HISTOGRAM_BINS);
            gl.reserve(PANO_HISTOGRAM_BINS);
            bl.reserve(PANO_HISTOGRAM_BINS);
            for (int i = 0; i < PANO_HISTOGRAM_BINS; ++i) {
                rl.append(static_cast<double>(r[i]) / 1000.0);
                gl.append(static_cast<double>(g[i]) / 1000.0);
                bl.append(static_cast<double>(b[i]) / 1000.0);
            }
            m_histR = std::move(rl);
            m_histG = std::move(gl);
            m_histB = std::move(bl);
        } else {
            m_histR.clear();
            m_histG.clear();
            m_histB.clear();
        }
        emit histogramChanged();
    }

    // Surface engine runtime error (e.g. stitched preview missing resources)
    char errBuf[256] = {};
    pano_wb_get_error(m_engine, errBuf, sizeof(errBuf));
    const QString engineErr = QString::fromUtf8(errBuf);
    if (!engineErr.isEmpty() && engineErr != m_lastError) {
        setError(engineErr);
    }

    // Export progress & sequential queue progression
    PanoExportStateC est{};
    pano_wb_get_export_state(m_engine, &est);
    const QString statusStr = QString::fromUtf8(est.status);
    const QString detailStr = QString::fromUtf8(est.detail);
    const bool wasExporting = m_isExporting;
    bool expChanged = (m_isExporting != (est.is_exporting != 0)) ||
                      (m_exportStatus != statusStr) ||
                      (m_exportDetail != detailStr) ||
                      (std::abs(m_exportProgress - est.progress_ratio) > 0.002);

    if (m_activeQueueIndex >= 0 && m_activeQueueIndex < m_renderQueue.size()) {
        auto &job = m_renderQueue[m_activeQueueIndex];
        m_isExporting = (est.is_exporting != 0);
        m_exportProgress = est.progress_ratio;
        m_exportFps = est.fps;
        m_exportStatus = statusStr;
        if (!detailStr.isEmpty()) {
            m_exportDetail = detailStr;
            job.detailText = detailStr;
        }

        if (est.is_exporting) {
            job.state = 1;
            job.progress = est.progress_ratio;
            job.fps = est.fps;
            job.statusText = QStringLiteral("%1%").arg(static_cast<int>(std::round(est.progress_ratio * 100.0)));
            emit renderQueueChanged();
        } else if (est.is_finished && (wasExporting || job.state == 1)) {
            if (est.has_error) {
                job.state = 3;
                job.progress = 0.0;
                job.fps = 0.0;
                job.statusText = QStringLiteral("失败");
                setError(statusStr);
            } else if (statusStr.contains(QStringLiteral("取消"))) {
                job.state = 4;
                job.progress = 0.0;
                job.fps = 0.0;
                job.statusText = QStringLiteral("已取消");
            } else {
                job.state = 2;
                job.progress = 1.0;
                job.fps = est.fps;
                job.statusText = QStringLiteral("已完成");
                m_lastExportedPath = job.outputPath;
            }
            m_activeQueueIndex = -1;
            emit renderQueueChanged();
            expChanged = true;
            pumpRenderQueue();
        }
    } else if (wasExporting && !est.is_exporting) {
        m_isExporting = false;
        expChanged = true;
    }

    if (velocityChanged) {
        emit reframeTrackChanged();
    }
    if (subjectChanged) {
        emit subjectTrackChanged();
    }
    if (frameChanged) {
        if (m_subjectSelectActive && m_hasCoreMlTracking && m_frameGen > 0) {
            detectViewportSubjects(0.0);
        }
        emit frameUpdated();
    }
    if (playChanged) {
        emit playbackStateChanged();
    }
    if (posChanged) {
        emit playheadChanged();
    }
    if (expChanged) {
        emit exportProgressChanged();
    }
}

QVariantList PanoController::clips() const {
    QVariantList list;
    list.reserve(m_clips.size());
    for (int i = 0; i < m_clips.size(); ++i) {
        const auto &c = m_clips[i];
        QVariantMap m;
        m[QStringLiteral("index")] = i;
        m[QStringLiteral("id")] = c.id;
        m[QStringLiteral("name")] = c.name;
        m[QStringLiteral("formatBadge")] = c.formatBadge.isEmpty() ? QStringLiteral("OSV") : c.formatBadge;
        m[QStringLiteral("dimensions")] = c.dimensions;
        m[QStringLiteral("colorSpace")] = c.colorSpace;
        m[QStringLiteral("bitDepth")] = c.bitDepth;
        m[QStringLiteral("fpsLabel")] = QStringLiteral("%1p").arg(static_cast<int>(std::round(c.fps)));
        m[QStringLiteral("durationLabel")] = QStringLiteral("%1:%2")
                                                 .arg(static_cast<int>(c.durationSecs) / 60, 2, 10, QLatin1Char('0'))
                                                 .arg(static_cast<int>(c.durationSecs) % 60, 2, 10, QLatin1Char('0'));
        m[QStringLiteral("hasThumb")] = c.hasThumb;
        list.append(m);
    }
    return list;
}

QString PanoController::currentClipName() const {
    return (m_currentClip >= 0 && m_currentClip < m_clips.size()) ? m_clips[m_currentClip].name : QString();
}

QString PanoController::currentClipSpecs() const {
    if (m_currentClip < 0 || m_currentClip >= m_clips.size()) {
        return QString();
    }
    const auto &c = m_clips[m_currentClip];
    return QStringLiteral("%1 · %2p · %3")
        .arg(c.dimensions)
        .arg(static_cast<int>(std::round(c.fps)))
        .arg(c.colorSpace);
}

QString PanoController::currentProductName() const {
    return (m_currentClip >= 0 && m_currentClip < m_clips.size()) ? m_clips[m_currentClip].productName : QStringLiteral("—");
}

QString PanoController::currentDimensions() const {
    if (m_currentClip < 0 || m_currentClip >= m_clips.size()) {
        return QStringLiteral("—");
    }
    const auto &c = m_clips[m_currentClip];
    return QStringLiteral("%1 · %2 fps · %3").arg(c.dimensions).arg(c.fps, 0, 'f', 2).arg(c.bitDepth);
}

QString PanoController::currentImuSummary() const {
    if (m_currentClip < 0 || m_currentClip >= m_clips.size()) {
        return QStringLiteral("—");
    }
    const auto &c = m_clips[m_currentClip];
    return c.imuSamples > 0 ? QStringLiteral("%1 帧姿态").arg(c.imuSamples) : QStringLiteral("无 IMU");
}

QString PanoController::currentCalibrationText() const {
    if (m_currentClip < 0 || m_currentClip >= m_clips.size()) {
        return QStringLiteral("—");
    }
    return m_clips[m_currentClip].hasCalibration ? QStringLiteral("已内嵌标定") : QStringLiteral("默认标定");
}

QVariantList PanoController::imuCurve() const {
    return (m_currentClip >= 0 && m_currentClip < m_clips.size()) ? m_clips[m_currentClip].imuCurve : QVariantList();
}

double PanoController::durationSecs() const {
    return (m_currentClip >= 0 && m_currentClip < m_clips.size()) ? m_clips[m_currentClip].durationSecs : 0.0;
}

QString PanoController::currentTimecode() const {
    return formatSmpte(m_playheadPos * durationSecs(), m_contentFps);
}

QString PanoController::totalTimecode() const {
    return formatSmpte(durationSecs(), m_contentFps);
}

QString PanoController::gpuBackendName() const {
    switch (m_gpuBackend) {
    case 1:
        return QStringLiteral("Metal");
    case 2:
        return QStringLiteral("CUDA");
    default:
        return QStringLiteral("CPU");
    }
}

double PanoController::trimmedDurationSecs() const {
    const double d = durationSecs();
    if (d <= 0.0) {
        return 0.0;
    }
    return std::max(0.1, (m_trimOut - m_trimIn) * d);
}

QString PanoController::trimRangeText() const {
    const double d = durationSecs();
    if (d <= 0.0) {
        return QStringLiteral("—");
    }
    return QStringLiteral("%1 – %2").arg(formatMinSec(m_trimIn * d), formatMinSec(m_trimOut * d));
}

QVariantList PanoController::keyframesVariant() const {
    QVariantList out;
    out.reserve(m_keyframes.size());
    for (int i = 0; i < m_keyframes.size(); ++i) {
        const auto &k = m_keyframes[i];
        QVariantMap m;
        m[QStringLiteral("pos")] = k.pos;
        m[QStringLiteral("yaw")] = k.yaw;
        m[QStringLiteral("pitch")] = k.pitch;
        m[QStringLiteral("roll")] = k.roll;
        m[QStringLiteral("fov")] = k.fov;
        m[QStringLiteral("projectionPreset")] = k.projectionPreset;
        m[QStringLiteral("easing")] = k.easing;
        m[QStringLiteral("curveY")] = k.curveY;
        m[QStringLiteral("selected")] = (i == m_activeKfIndex);
        out.append(m);
    }
    return out;
}

void PanoController::computeOutputDimensions(uint32_t &outW, uint32_t &outH) const {
    if (m_exportType == 1) {
        // 360° ERP (2:1)
        if (m_exportRes == 1) {
            outW = 7680;
            outH = 3840;
        } else {
            outW = 3840;
            outH = 1920;
        }
        return;
    }
    // Flat DirectReframe based on aspectIndex + exportRes (0=1080p, 1=4K)
    const bool is4k = (m_exportRes == 1);
    switch (m_aspectIndex) {
    case 1: // 9:16
        outW = is4k ? 2160 : 1080;
        outH = is4k ? 3840 : 1920;
        break;
    case 2: // 1:1
        outW = is4k ? 2160 : 1080;
        outH = is4k ? 2160 : 1080;
        break;
    default: // 16:9
        outW = is4k ? 3840 : 1920;
        outH = is4k ? 2160 : 1080;
        break;
    }
}

QString PanoController::exportOutputDimText() const {
    uint32_t w = 0, h = 0;
    computeOutputDimensions(w, h);
    return QStringLiteral("%1×%2").arg(w).arg(h);
}

int PanoController::estimatedSizeMb() const {
    const double d = durationSecs();
    if (d <= 0.0) {
        return 0;
    }
    // Note: pano-export --frames exports [0 .. trimOut]
    const double outDur = (m_trimOut < 0.995) ? (m_trimOut * d) : d;
    return static_cast<int>(std::round(outDur * m_exportBitrateMbps / 8.0));
}

QVariantList PanoController::renderQueue() const {
    QVariantList out;
    out.reserve(m_renderQueue.size());
    for (int i = 0; i < m_renderQueue.size(); ++i) {
        const auto &j = m_renderQueue[i];
        QVariantMap m;
        m[QStringLiteral("index")] = i;
        m[QStringLiteral("name")] = j.name;
        m[QStringLiteral("outputPath")] = j.outputPath;
        m[QStringLiteral("spec")] = j.spec;
        m[QStringLiteral("state")] = j.state;
        m[QStringLiteral("progress")] = j.progress;
        m[QStringLiteral("fps")] = j.fps;
        m[QStringLiteral("status")] = j.statusText;
        m[QStringLiteral("detail")] = j.detailText;
        out.append(m);
    }
    return out;
}

double PanoController::effectiveEyezForFov(double fovDeg) const {
    return presetEyez(m_projectionPreset, fovDeg, reframeAspectRatio());
}

double PanoController::eyez() const {
    if (hasAnimatedKeyframes() && m_interpEyez >= 0.0) {
        return std::clamp(m_interpEyez, 0.0, 1.0);
    }
    return effectiveEyezForFov(m_fov);
}

float PanoController::eyezMode() const {
    if (m_projectionPreset == 1) {
        return -2.0f; // Rust 端自动调用 optimal_linear_eyez(fov, aspect)
    }
    if (m_projectionPreset == 3) {
        return 1.0f;
    }
    return -1.0f; // Rust 端自动调用 optimal_eyez(fov, aspect)
}

double PanoController::maxFov() const {
    if (m_projectionPreset == 1) {
        return 78.0; // 线性模式限定物理直线定焦视场范围 [15°, 78°]（等效 >=14mm 镜头），更大视场归属广角/超广
    }
    if (m_projectionPreset >= 2) {
        return 175.0;
    }
    return 165.0;
}

int PanoController::effectiveViewportMode() const {
    if (m_inspectMode == 1) {
        return 4; // Seam inspect
    }
    if (m_inspectMode == 2) {
        return 5; // Dual fisheye
    }
    if (m_inspectMode == 3 || m_aspectIndex == 3) {
        return 3; // Equirectangular (with ROI box if inspectMode == 3 or aspectIndex == 3)
    }
    if (hasAnimatedKeyframes()) {
        return 0; // General Perspective smoothly interpolates eyez across 0..1 (including Stereographic=1.0)
    }
    return presetToReframeRenderMode(m_projectionPreset);
}

double PanoController::reframeAspectRatio() const {
    switch (m_aspectIndex) {
    case 1:
        return 9.0 / 16.0;
    case 2:
        return 1.0;
    default:
        return 16.0 / 9.0;
    }
}

double PanoController::viewportAspectRatio() const {
    const int m = effectiveViewportMode();
    if (m == 3 || m == 4 || m == 5) {
        return 2.0;
    }
    return reframeAspectRatio();
}

double PanoController::defaultYaw() const {
    return (m_currentClip >= 0 && m_currentClip < m_clips.size()) ? m_clips[m_currentClip].defaultYaw : 0.0;
}

double PanoController::defaultPitch() const {
    return (m_currentClip >= 0 && m_currentClip < m_clips.size()) ? m_clips[m_currentClip].defaultPitch : 0.0;
}

QString PanoController::subjectStatusText() const {
    if (m_subjectSelectActive) {
        if (!m_detectedSubjects.isEmpty()) {
            return QStringLiteral("识别到 %1 个目标 · 点击或框选").arg(m_detectedSubjects.size());
        }
        return QStringLiteral("拖动框选主体…");
    }
    if (m_subjectStatus == 1) {
        const int pct = std::clamp(static_cast<int>(std::round(m_subjectProgress * 100.0f)), 1, 99);
        if (!m_subjectTargetLabel.isEmpty()) {
            return QStringLiteral("跟踪 %1 · %2%…").arg(m_subjectTargetLabel).arg(pct);
        }
        return QStringLiteral("跟踪中 %1%…").arg(pct);
    }
    if (m_subjectStatus == 3) {
        return QStringLiteral("当前素材缺少标定");
    }
    if (!m_hasSubjectTrack) {
        return m_hasCoreMlTracking ? QStringLiteral("CoreML 就绪 · 待选主体") : QStringLiteral("待框选画面主体");
    }
    const int dy = static_cast<int>(std::round(m_subjectOffsetYaw));
    const int dp = static_cast<int>(std::round(m_subjectOffsetPitch));
    const int lockPct = std::clamp(static_cast<int>(std::round(m_subjectLockRatio * 100.0f)), 0, 100);
    const QString clsPrefix = m_subjectTargetLabel.isEmpty()
                                  ? QString()
                                  : QStringLiteral("%1 · ").arg(m_subjectTargetLabel);
    if (dy == 0 && dp == 0) {
        const QString frameTag = (m_subjectFramingMode == 1)
                                     ? QStringLiteral("左三分")
                                     : ((m_subjectFramingMode == 2) ? QStringLiteral("右三分")
                                                                    : QStringLiteral("居中"));
        return QStringLiteral("%1已锁定 %2% · %3").arg(clsPrefix).arg(lockPct).arg(frameTag);
    }
    auto fmtSigned = [](int v) {
        return QStringLiteral("%1%2°").arg(v > 0 ? QStringLiteral("+") : QString()).arg(v);
    };
    if (dp == 0) {
        return QStringLiteral("%1偏航 %2").arg(clsPrefix, fmtSigned(dy));
    }
    if (dy == 0) {
        return QStringLiteral("%1俯仰 %2").arg(clsPrefix, fmtSigned(dp));
    }
    return QStringLiteral("%1%2/%3").arg(clsPrefix, fmtSigned(dy), fmtSigned(dp));
}

double PanoController::subjectAnchorPos() const {
    if (m_totalFrames <= 1) {
        return 0.0;
    }
    return std::clamp(
        static_cast<double>(m_subjectAnchorFrame) / static_cast<double>(m_totalFrames - 1),
        0.0, 1.0);
}

int PanoController::imuPreset() const {
    if (m_imuSmoothness == 60 && !m_imuFollowPitch && !m_imuFollowRoll) {
        return 0; // 稳像漫步
    }
    if (m_imuSmoothness == 10 && m_imuFollowPitch && m_imuPitchSmoothness == 85 &&
        m_imuFollowRoll && m_imuRollSmoothness == 85) {
        return 1; // 骑行过弯
    }
    if (m_imuSmoothness == 0 && m_imuFollowPitch && m_imuPitchSmoothness == 25 &&
        m_imuFollowRoll && m_imuRollSmoothness == 25) {
        return 2; // FPV 锁定
    }
    return -1;
}

QString PanoController::imuFollowStatusText() const {
    if (!m_hasImuTrack) {
        return QStringLiteral("无 IMU 姿态数据");
    }
    if (m_velocityStatus == 1) {
        const int pct = std::clamp(static_cast<int>(std::round(m_velocityProgress * 100.0f)), 1, 99);
        return QStringLiteral("分析速度方向 %1%…").arg(pct);
    }
    const QString srcTag = (m_velocityStatus == 2)
                               ? QStringLiteral("视觉+IMU")
                               : ((m_velocityStatus == 3) ? QStringLiteral("视觉光流")
                                                          : QStringLiteral("IMU 航向"));
    const int dy = static_cast<int>(std::round(m_imuOffsetYaw));
    const int dp = static_cast<int>(std::round(m_imuOffsetPitch));
    const int dr = static_cast<int>(std::round(m_imuOffsetRoll));
    if (dy == 0 && dp == 0 && dr == 0) {
        if (m_imuReverse) {
            return QStringLiteral("%1 · 反向 180°").arg(srcTag);
        }
        if (m_imuFollowPitch && m_imuFollowRoll) {
            return QStringLiteral("%1 · 三轴跟随").arg(srcTag);
        }
        if (m_imuFollowRoll) {
            return QStringLiteral("%1 · 含压弯").arg(srcTag);
        }
        return m_imuFollowPitch ? QStringLiteral("%1 · 含俯仰").arg(srcTag)
                                : QStringLiteral("%1 · 速度跟随").arg(srcTag);
    }
    auto fmtSigned = [](int v) {
        return QStringLiteral("%1%2°").arg(v > 0 ? QStringLiteral("+") : QString()).arg(v);
    };
    if (dp == 0 && dr == 0) {
        return QStringLiteral("%1 · 偏航 %2").arg(srcTag, fmtSigned(dy));
    }
    if (dy == 0 && dr == 0) {
        return QStringLiteral("%1 · 俯仰 %2").arg(srcTag, fmtSigned(dp));
    }
    if (dy == 0 && dp == 0) {
        return QStringLiteral("%1 · 滚转 %2").arg(srcTag, fmtSigned(dr));
    }
    return QStringLiteral("%1 · %2/%3").arg(srcTag, fmtSigned(dy), fmtSigned(dp));
}

void PanoController::setPlayheadPos(double pos) { scrubTo(pos); }

void PanoController::setYaw(double v) {
    const double wrapped = wrapAngle180(v);
    if (std::abs(wrapped - m_yaw) < 1e-4) return;
    m_yaw = wrapped;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetYaw = wrapAngle180(m_yaw - m_imuBaseYaw);
        refreshImuFollowCurve();
        emit reframeTrackChanged();
    } else if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        m_subjectOffsetYaw = wrapAngle180(m_yaw - m_subjectBaseYaw);
        refreshSubjectFollowCurve();
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
        emit reframeTrackChanged();
    } else {
        updateActiveKeyframeFromCamera();
    }
    emit cameraChanged();
}

void PanoController::setPitch(double v) {
    // 取消俯仰移动上限：支持跨天顶/天底连续 360° 环绕，不改 roll。
    const double wrapped = wrapAngle180(v);
    if (std::abs(wrapped - m_pitch) < 1e-4) return;
    m_pitch = wrapped;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetPitch = wrapAngle180(m_pitch - m_imuBasePitch);
        emit reframeTrackChanged();
    } else if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        m_subjectOffsetPitch = wrapAngle180(m_pitch - m_subjectBasePitch);
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
    } else {
        updateActiveKeyframeFromCamera();
    }
    emit cameraChanged();
}

void PanoController::setRoll(double v) {
    const double wrapped = wrapAngle180(v);
    if (std::abs(wrapped - m_roll) < 1e-4) return;
    m_roll = wrapped;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetRoll = wrapAngle180(m_roll - m_imuBaseRoll);
        emit reframeTrackChanged();
    } else if (m_reframeTrackMode == 0) {
        updateActiveKeyframeFromCamera();
    } else if (m_reframeTrackMode == 2) {
        updateSubjectBoxProjection();
    }
    emit cameraChanged();
}

void PanoController::setFov(double v) {
    const double clamped = std::clamp(v, 15.0, maxFov());
    if (std::abs(clamped - m_fov) < 1e-4) return;
    m_fov = clamped;
    m_interpEyez = -1.0;
    if (m_reframeTrackMode == 0) {
        updateActiveKeyframeFromCamera();
    } else if (m_reframeTrackMode == 2) {
        m_subjectBaseFov = clamped;
        if (m_hasSubjectTrack) {
            applySubjectTrackAtPlayhead();
        }
        updateSubjectBoxProjection();
    }
    emit cameraChanged();
}

void PanoController::setReframeTrackMode(int mode) {
    const int c = std::clamp(mode, 0, 2);
    if (c == 1 && !m_hasImuTrack) {
        return;
    }
    if (c == 2 && !hasClips()) {
        return;
    }
    if (m_reframeTrackMode == c) {
        return;
    }
    pushUndoState();
    m_reframeTrackMode = c;
    if (m_reframeTrackMode == 1) {
        m_subjectSelectActive = false;
        if (!m_detectedSubjects.isEmpty()) {
            m_detectedSubjects.clear();
            emit detectedSubjectsChanged();
        }
        // IMU 移动跟随依赖 EIS 世界系稳定；确保防抖与地平线锁定同步开启，预览与导出 1:1 对齐。
        bool stitchChanged = false;
        if (!m_stabilize) {
            m_stabilize = true;
            stitchChanged = true;
        }
        if (!m_horizonLock) {
            m_horizonLock = true;
            stitchChanged = true;
        }
        if (stitchChanged) {
            pushStitchOptions();
            emit stitchOptionsChanged();
        }
        if (m_engine) {
            pano_wb_start_velocity_analysis(m_engine);
            pano_wb_get_velocity_analysis_state(
                m_engine, &m_velocityStatus, &m_velocityProgress, &m_velocityTrackRev);
        }
        refreshImuFollowCurve();
        applyImuTrackAtPlayhead();
    } else if (m_reframeTrackMode == 2) {
        // 主体跟踪同样在 EIS 世界系球面执行，确保防抖与地平线锁定开启且视口处于可框选模式。
        bool stitchChanged = false;
        bool vpChanged = false;
        if (!m_stabilize) {
            m_stabilize = true;
            stitchChanged = true;
        }
        if (!m_horizonLock) {
            m_horizonLock = true;
            stitchChanged = true;
        }
        if (m_inspectMode == 1 || m_inspectMode == 2) {
            m_inspectMode = 0;
            stitchChanged = true;
            vpChanged = true;
        }
        if (stitchChanged) {
            pushStitchOptions();
            emit stitchOptionsChanged();
        }
        if (vpChanged) {
            emit viewportModeChanged();
        }
        if (m_hasSubjectTrack) {
            m_subjectSelectActive = false;
            refreshSubjectFollowCurve();
            applySubjectTrackAtPlayhead();
        } else {
            m_followCurve.clear();
            if (m_subjectStatus != 1) {
                if (m_isPlaying && m_engine) {
                    pano_wb_set_playing(m_engine, 0);
                }
                m_subjectSelectActive = true;
                if (m_hasCoreMlTracking) {
                    detectViewportSubjects(0.0);
                }
            }
        }
    } else {
        m_subjectSelectActive = false;
        if (!m_detectedSubjects.isEmpty()) {
            m_detectedSubjects.clear();
            emit detectedSubjectsChanged();
        }
        if (m_keyframes.size() >= 2) {
            interpolateAtPlayhead();
        }
        syncActiveKeyframe();
    }
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
    emit reframeTrackChanged();
    emit cameraChanged();
}

void PanoController::setImuFollowPitch(bool v) {
    if (m_imuFollowPitch == v) {
        return;
    }
    m_imuFollowPitch = v;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        applyImuTrackAtPlayhead();
    }
    emit reframeTrackChanged();
}

void PanoController::setImuFollowRoll(bool v) {
    if (m_imuFollowRoll == v) {
        return;
    }
    m_imuFollowRoll = v;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        applyImuTrackAtPlayhead();
    }
    emit reframeTrackChanged();
}

void PanoController::setImuReverse(bool v) {
    if (m_imuReverse == v) {
        return;
    }
    pushUndoState();
    m_imuReverse = v;
    if (m_hasImuTrack) {
        refreshImuFollowCurve();
        if (m_reframeTrackMode == 1) {
            applyImuTrackAtPlayhead();
        }
    }
    emit reframeTrackChanged();
}

void PanoController::setImuSmoothness(int v) {
    setImuYawSmoothness(v);
}

void PanoController::setImuYawSmoothness(int v) {
    const int c = std::clamp(v, 0, 100);
    if (m_imuSmoothness == c) {
        return;
    }
    m_imuSmoothness = c;
    if (m_hasImuTrack) {
        refreshImuFollowCurve();
        if (m_reframeTrackMode == 1) {
            applyImuTrackAtPlayhead();
        }
    }
    emit reframeTrackChanged();
}

void PanoController::setImuPitchSmoothness(int v) {
    const int c = std::clamp(v, 0, 100);
    const bool changed = (m_imuPitchSmoothness != c) || !m_imuFollowPitch;
    if (!changed) {
        return;
    }
    m_imuPitchSmoothness = c;
    m_imuFollowPitch = true;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        applyImuTrackAtPlayhead();
    }
    emit reframeTrackChanged();
}

void PanoController::setImuRollSmoothness(int v) {
    const int c = std::clamp(v, 0, 100);
    const bool changed = (m_imuRollSmoothness != c) || !m_imuFollowRoll;
    if (!changed) {
        return;
    }
    m_imuRollSmoothness = c;
    m_imuFollowRoll = true;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        applyImuTrackAtPlayhead();
    }
    emit reframeTrackChanged();
}

void PanoController::applyImuPreset(int preset) {
    pushUndoState();
    switch (preset) {
    case 1: // 骑行过弯：Yaw 实时入弯，俯仰/横滚强平滑滤除颠簸与摇车并保留柔顺坡度/压弯
        m_imuSmoothness = 10;
        m_imuFollowPitch = true;
        m_imuPitchSmoothness = 85;
        m_imuFollowRoll = true;
        m_imuRollSmoothness = 85;
        break;
    case 2: // FPV 锁定：车把第一视角紧锁
        m_imuSmoothness = 0;
        m_imuFollowPitch = true;
        m_imuPitchSmoothness = 25;
        m_imuFollowRoll = true;
        m_imuRollSmoothness = 25;
        break;
    default: // 稳像漫步：高平滑偏航 + 水平地平线锁定
        m_imuSmoothness = 60;
        m_imuFollowPitch = false;
        m_imuPitchSmoothness = 80;
        m_imuFollowRoll = false;
        m_imuRollSmoothness = 85;
        break;
    }
    if (m_hasImuTrack) {
        refreshImuFollowCurve();
        if (m_reframeTrackMode == 1) {
            applyImuTrackAtPlayhead();
        }
    }
    emit reframeTrackChanged();
}

void PanoController::setSubjectFramingMode(int mode) {
    const int c = std::clamp(mode, 0, 2);
    if (m_subjectFramingMode == c) {
        return;
    }
    pushUndoState();
    m_subjectFramingMode = c;
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
    }
    emit subjectTrackChanged();
}

void PanoController::setSubjectSmoothness(int v) {
    const int c = std::clamp(v, 0, 100);
    if (m_subjectSmoothness == c) {
        return;
    }
    m_subjectSmoothness = c;
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        refreshSubjectFollowCurve();
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
        emit reframeTrackChanged();
    }
    emit subjectTrackChanged();
}

void PanoController::setSubjectFollowPitch(bool v) {
    if (m_subjectFollowPitch == v) {
        return;
    }
    m_subjectFollowPitch = v;
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
    }
    emit subjectTrackChanged();
}

void PanoController::setSubjectAutoZoom(bool v) {
    if (m_subjectAutoZoom == v) {
        return;
    }
    m_subjectAutoZoom = v;
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        if (!v) {
            m_fov = std::clamp(m_subjectBaseFov, 15.0, maxFov());
        }
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
    }
    emit subjectTrackChanged();
}

void PanoController::setShowSubjectBox(bool v) {
    if (m_showSubjectBox == v) {
        return;
    }
    m_showSubjectBox = v;
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
}

void PanoController::setProjectionPreset(int preset) {
    pushUndoState();
    m_projectionPreset = std::clamp(preset, 0, 3);
    if (m_inspectMode != 0 && m_inspectMode != 4) {
        m_inspectMode = 0;
        pushStitchOptions();
        emit stitchOptionsChanged();
    }
    m_interpEyez = -1.0;
    switch (m_projectionPreset) {
    case 0: // 广角 (帕累托最优自动平衡畸变与防拉伸)
        m_fov = 86.0;
        break;
    case 1: // 线性 (对齐 DJI Studio dewarping: ~22mm 标准广角线性视场 + 微球心偏置消除边缘拉伸)
        m_fov = 54.0;
        break;
    case 2: // 超广 (帕累托最优防拉伸超广角，拒绝鱼眼圆碗畸变)
        m_fov = 115.0;
        break;
    case 3: // 小行星 Stereographic (eyez=1.0)
        m_fov = 134.0;
        m_pitch = -58.0;
        if (m_reframeTrackMode == 1 && m_hasImuTrack) {
            m_imuOffsetPitch = wrapAngle180(m_pitch - m_imuBasePitch);
            emit reframeTrackChanged();
        } else if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
            m_subjectOffsetPitch = wrapAngle180(m_pitch - m_subjectBasePitch);
            emit subjectTrackChanged();
        }
        break;
    }
    m_fov = std::clamp(m_fov, 15.0, maxFov());
    if (m_reframeTrackMode == 0) {
        updateActiveKeyframeFromCamera();
    } else if (m_reframeTrackMode == 2) {
        m_subjectBaseFov = m_fov;
        if (m_hasSubjectTrack) {
            applySubjectTrackAtPlayhead();
        }
        updateSubjectBoxProjection();
    }
    emit cameraChanged();
    emit viewportModeChanged();
}

void PanoController::setAspectIndex(int idx) {
    const int c = std::clamp(idx, 0, 3);
    if (m_aspectIndex == c) return;
    m_aspectIndex = c;
    if (c == 3 && m_exportType == 0) {
        m_exportType = 1;
        emit exportConfigChanged();
    } else if (c < 3 && m_exportType == 1) {
        m_exportType = 0;
        emit exportConfigChanged();
    } else {
        emit exportConfigChanged();
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
    } else if (m_reframeTrackMode == 0 && m_keyframes.size() >= 2) {
        interpolateAtPlayhead();
    }
    emit cameraChanged();
    emit viewOptionsChanged();
    emit viewportModeChanged();
}

void PanoController::setEasingMode(int mode) {
    const int c = std::clamp(mode, 0, 2);
    if (m_easingMode == c) return;
    m_easingMode = c;
    if (m_activeKfIndex >= 0 && m_activeKfIndex < m_keyframes.size()) {
        m_keyframes[m_activeKfIndex].easing = c;
        emit keyframesChanged();
    }
    emit keyframeSelectionChanged();
}

void PanoController::setShowGrid(bool v) { if (m_showGrid != v) { m_showGrid = v; emit viewOptionsChanged(); } }
void PanoController::setShowMinimap(bool v) { if (m_showMinimap != v) { m_showMinimap = v; emit viewOptionsChanged(); } }
void PanoController::setAbCompare(bool v) { if (m_abCompare != v) { m_abCompare = v; emit viewOptionsChanged(); } }
void PanoController::setAbSplit(double v) { const double c = std::clamp(v, 0.12, 0.88); if (std::abs(m_abSplit - c) > 1e-4) { m_abSplit = c; emit viewOptionsChanged(); } }
void PanoController::setAutoKeyframe(bool v) { if (m_autoKeyframe != v) { m_autoKeyframe = v; emit viewOptionsChanged(); } }

void PanoController::setStitchMode(int mode) {
    const int c = std::clamp(mode, 0, 3);
    if (m_stitchMode == c) return;
    m_stitchMode = c;
    pushStitchOptions();
    emit stitchOptionsChanged();
}
void PanoController::setStabilize(bool v) {
    if (m_stabilize == v) return;
    m_stabilize = v;
    if (!m_stabilize) {
        m_horizonLock = false;
        if (m_reframeTrackMode == 1 || m_reframeTrackMode == 2) {
            m_reframeTrackMode = 0;
            m_subjectSelectActive = false;
            updateSubjectBoxProjection();
            emit subjectTrackChanged();
            emit reframeTrackChanged();
        }
    }
    pushStitchOptions();
    emit stitchOptionsChanged();
}
void PanoController::setHorizonLock(bool v) {
    if (m_horizonLock == v) return;
    m_horizonLock = v;
    if (m_horizonLock && !m_stabilize) {
        m_stabilize = true;
    }
    if (!m_horizonLock && (m_reframeTrackMode == 1 || m_reframeTrackMode == 2)) {
        m_reframeTrackMode = 0;
        m_subjectSelectActive = false;
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
        emit reframeTrackChanged();
    }
    pushStitchOptions();
    emit stitchOptionsChanged();
}
void PanoController::setAchromatization(bool v) {
    if (m_achromatization == v) return;
    m_achromatization = v;
    pushStitchOptions();
    emit stitchOptionsChanged();
}
void PanoController::setGopSkip(bool v) {
    if (m_gopSkip == v) return;
    m_gopSkip = v;
    emit stitchOptionsChanged();
}
void PanoController::setInspectMode(int mode) {
    const int c = std::clamp(mode, 0, 4);
    if (m_inspectMode == c) return;
    m_inspectMode = c;
    if ((m_inspectMode == 1 || m_inspectMode == 2) && m_subjectSelectActive) {
        m_subjectSelectActive = false;
        emit subjectTrackChanged();
    }
    pushStitchOptions();
    updateSubjectBoxProjection();
    emit stitchOptionsChanged();
    emit viewportModeChanged();
}

void PanoController::setColorOutput(int mode) {
    if (mode < 0 || mode > 14 || m_colorOutput == mode) return;
    m_colorOutput = mode;
    emit colorChanged();
}

bool PanoController::currentAvata() const {
    return m_currentClip >= 0 && m_currentClip < m_clips.size() && m_clips[m_currentClip].avata;
}

int PanoController::previewRecovery(bool recoverLog) const {
    if (m_currentClip < 0 || m_currentClip >= m_clips.size()) return 0;
    const auto &clip = m_clips[m_currentClip];
    const auto &cs = clip.colorSpace;
    if ((recoverLog || m_colorOutput != 0) && cs.contains(QStringLiteral("D-Log"), Qt::CaseInsensitive)) {
        if (cs.contains(QStringLiteral("D-Log M"), Qt::CaseInsensitive)) return 1;
        if (cs.contains(QStringLiteral("D-Log 2"), Qt::CaseInsensitive)) return 7;
        auto model = clip.productName.toLower().remove(' ').remove('-');
        if (model.startsWith(QStringLiteral("dji"))) model.remove(0, 3);
        return model.startsWith(QStringLiteral("mavic3")) ? 8 : 4;
    }
    if (recoverLog) return 1;
    if (cs.contains(QStringLiteral("HLG"), Qt::CaseInsensitive)) return clip.softwareSdr ? 5 : 2;
    if (cs.contains(QStringLiteral("PQ"), Qt::CaseInsensitive)) return clip.softwareSdr ? 6 : 3;
    if (m_colorOutput != 0 && cs.contains(QStringLiteral("D-Cinelike"))) return 1;
    return 0;
}

void PanoController::setDlogLut(bool v) { if (m_dlogLut != v) { m_dlogLut = v; emit colorChanged(); } }
void PanoController::setExposure(double v) { const double c = std::clamp(v, -2.0, 2.0); if (std::abs(m_exposure - c) > 1e-4) { m_exposure = c; emit colorChanged(); } }
void PanoController::setContrast(double v) { const double c = std::clamp(v, -50.0, 50.0); if (std::abs(m_contrast - c) > 1e-4) { m_contrast = c; emit colorChanged(); } }
void PanoController::setSaturation(double v) { const double c = std::clamp(v, -50.0, 50.0); if (std::abs(m_saturation - c) > 1e-4) { m_saturation = c; emit colorChanged(); } }
void PanoController::setTemperature(int v) { const int c = std::clamp(v, 3200, 7500); if (m_temperature != c) { m_temperature = c; emit colorChanged(); } }

void PanoController::setTrimIn(double v) {
    const double c = std::clamp(v, 0.0, m_trimOut - 0.05);
    if (std::abs(m_trimIn - c) < 1e-4) return;
    m_trimIn = c;
    emit trimChanged();
    emit exportConfigChanged();
}
void PanoController::setTrimOut(double v) {
    const double c = std::clamp(v, m_trimIn + 0.05, 1.0);
    if (std::abs(m_trimOut - c) < 1e-4) return;
    m_trimOut = c;
    emit trimChanged();
    emit exportConfigChanged();
}

void PanoController::setExportType(int v) {
    const int c = std::clamp(v, 0, 1);
    if (m_exportType == c) return;
    m_exportType = c;
    emit exportConfigChanged();
}
void PanoController::setExportRes(int v) {
    const int c = std::clamp(v, 0, 1);
    if (m_exportRes == c) return;
    m_exportRes = c;
    emit exportConfigChanged();
}
void PanoController::setEncoderPolicy(int v) {
    const int c = std::clamp(v, 0, 2);
    if (m_encoderPolicy == c) return;
    m_encoderPolicy = c;
    emit exportConfigChanged();
}
void PanoController::setExportDenoiseChecked(bool checked) {
    bool &slot = (m_exportType == 1) ? m_panoDenoiseChecked : m_flatDenoiseChecked;
    if (slot == checked) return;
    slot = checked;
    saveDenoiseSettings();
    emit exportConfigChanged();
}
void PanoController::setExportDenoiseType(int type) {
    const int c = std::clamp(type, 0, 1);
    int &slot = (m_exportType == 1) ? m_panoDenoiseType : m_flatDenoiseType;
    if (slot == c) return;
    slot = c;
    saveDenoiseSettings();
    emit exportConfigChanged();
}
void PanoController::setExportDenoise(int v) {
    const int c = std::clamp(v, 0, 2);
    if (exportDenoise() == c) return;
    bool &chkSlot = (m_exportType == 1) ? m_panoDenoiseChecked : m_flatDenoiseChecked;
    int &typeSlot = (m_exportType == 1) ? m_panoDenoiseType : m_flatDenoiseType;
    if (c == 0) {
        chkSlot = false;
    } else {
        chkSlot = true;
        typeSlot = c - 1;
    }
    saveDenoiseSettings();
    emit exportConfigChanged();
}
void PanoController::setExportBitrateMbps(int v) {
    const int c = std::clamp(v, 20, 150);
    if (m_exportBitrateMbps == c) return;
    m_exportBitrateMbps = c;
    emit exportConfigChanged();
}

void PanoController::saveCurrentClipEdit() {
    if (m_currentClip < 0 || m_currentClip >= m_clips.size()) return;
    auto &e = m_clips[m_currentClip].edit;
    e.playheadPos = m_playheadPos;
    e.trimIn = m_trimIn;
    e.trimOut = m_trimOut;
    e.yaw = m_yaw;
    e.pitch = m_pitch;
    e.roll = m_roll;
    e.fov = m_fov;
    e.reframeTrackMode = m_reframeTrackMode;
    e.imuFollowPitch = m_imuFollowPitch;
    e.imuFollowRoll = m_imuFollowRoll;
    e.imuReverse = m_imuReverse;
    e.imuSmoothness = m_imuSmoothness;
    e.imuPitchSmoothness = m_imuPitchSmoothness;
    e.imuRollSmoothness = m_imuRollSmoothness;
    e.imuOffsetYaw = m_imuOffsetYaw;
    e.imuOffsetPitch = m_imuOffsetPitch;
    e.imuOffsetRoll = m_imuOffsetRoll;
    e.subjectFramingMode = m_subjectFramingMode;
    e.subjectSmoothness = m_subjectSmoothness;
    e.subjectFollowPitch = m_subjectFollowPitch;
    e.subjectAutoZoom = m_subjectAutoZoom;
    e.showSubjectBox = m_showSubjectBox;
    e.subjectOffsetYaw = m_subjectOffsetYaw;
    e.subjectOffsetPitch = m_subjectOffsetPitch;
    e.subjectBaseFov = m_subjectBaseFov;
    e.projectionPreset = m_projectionPreset;
    e.aspectIndex = m_aspectIndex;
    e.easingMode = m_easingMode;
    e.stitchMode = m_stitchMode;
    e.stabilize = m_stabilize;
    e.horizonLock = m_horizonLock;
    e.achromatization = m_achromatization;
    e.gopSkip = m_gopSkip;
    e.colorOutput = m_colorOutput;
    e.dlogLut = m_dlogLut;
    e.exposure = m_exposure;
    e.contrast = m_contrast;
    e.saturation = m_saturation;
    e.temperature = m_temperature;
    e.keyframes = m_keyframes;
}

void PanoController::loadClipEdit(int index) {
    if (index < 0 || index >= m_clips.size()) return;
    const auto &e = m_clips[index].edit;
    m_playheadPos = e.playheadPos;
    m_trimIn = e.trimIn;
    m_trimOut = e.trimOut;
    m_yaw = e.yaw;
    m_pitch = e.pitch;
    m_roll = e.roll;
    m_fov = e.fov;
    m_interpEyez = -1.0;
    m_reframeTrackMode = e.reframeTrackMode;
    m_imuFollowPitch = e.imuFollowPitch;
    m_imuFollowRoll = e.imuFollowRoll;
    m_imuReverse = e.imuReverse;
    m_imuSmoothness = e.imuSmoothness;
    m_imuPitchSmoothness = e.imuPitchSmoothness;
    m_imuRollSmoothness = e.imuRollSmoothness;
    m_imuOffsetYaw = e.imuOffsetYaw;
    m_imuOffsetPitch = e.imuOffsetPitch;
    m_imuOffsetRoll = e.imuOffsetRoll;
    m_subjectFramingMode = e.subjectFramingMode;
    m_subjectSmoothness = e.subjectSmoothness;
    m_subjectFollowPitch = e.subjectFollowPitch;
    m_subjectAutoZoom = e.subjectAutoZoom;
    m_showSubjectBox = e.showSubjectBox;
    m_subjectOffsetYaw = e.subjectOffsetYaw;
    m_subjectOffsetPitch = e.subjectOffsetPitch;
    m_subjectBaseFov = e.subjectBaseFov;
    m_projectionPreset = e.projectionPreset;
    m_fov = std::clamp(e.fov, 15.0, maxFov());
    m_aspectIndex = e.aspectIndex;
    m_easingMode = e.easingMode;
    m_stitchMode = e.stitchMode;
    m_stabilize = e.stabilize;
    m_horizonLock = e.horizonLock;
    m_achromatization = e.achromatization;
    m_gopSkip = e.gopSkip;
    m_colorOutput = e.colorOutput;
    m_dlogLut = e.dlogLut;
    m_exposure = e.exposure;
    m_contrast = e.contrast;
    m_saturation = e.saturation;
    m_temperature = e.temperature;
    m_keyframes = e.keyframes;
    m_undoStack.clear();
    m_redoStack.clear();
    syncActiveKeyframe();
}

void PanoController::activateClipAt(int index) {
    m_subjectSelectActive = false;
    m_subjectStatus = 0;
    m_subjectProgress = 0.0f;
    m_subjectTrackRev = 0;
    m_subjectAnchorFrame = 0;
    m_subjectTrackedFrames = 0;
    m_subjectLockRatio = 0.0f;
    m_subjectTargetClassId = -1;
    m_subjectTargetLabel.clear();
    m_subjectUsedCoreMl = false;
    m_detectedSubjects.clear();
    m_hasSubjectTrack = false;
    m_subjectBaseYaw = 0.0;
    m_subjectBasePitch = 0.0;
    m_subjectBoxVisible = false;
    emit detectedSubjectsChanged();

    if (index < 0 || index >= m_clips.size()) {
        m_currentClip = -1;
        m_totalFrames = 0;
        m_frameIndex = 0;
        m_playheadPos = 0.0;
        m_hasImuTrack = false;
        m_reframeTrackMode = 0;
        m_imuOffsetYaw = 0.0;
        m_imuOffsetPitch = 0.0;
        m_imuOffsetRoll = 0.0;
        m_imuBaseYaw = 0.0;
        m_imuBasePitch = 0.0;
        m_imuBaseRoll = 0.0;
        m_subjectOffsetYaw = 0.0;
        m_subjectOffsetPitch = 0.0;
        m_velocityStatus = 0;
        m_velocityProgress = 0.0f;
        m_velocityTrackRev = 0;
        m_followCurve.clear();
        m_keyframes.clear();
        m_activeKfIndex = -1;
        if (m_engine) {
            pano_wb_clear_source(m_engine);
        }
        emit currentClipChanged();
        emit reframeTrackChanged();
        emit subjectTrackChanged();
        emit subjectBoxChanged();
        emit playheadChanged();
        emit keyframesChanged();
        emit keyframeSelectionChanged();
        emit trimChanged();
        emit exportConfigChanged();
        emit historyChanged();
        return;
    }

    m_currentClip = index;
    loadClipEdit(index);
    if (m_reframeTrackMode == 2) {
        // 切换素材后主体轨迹按新素材重新框选
        m_reframeTrackMode = 0;
    }
    const auto &clip = m_clips[index];
    m_hasImuTrack = clip.hasImuTrack;
    m_contentFps = static_cast<float>(clip.fps);
    m_totalFrames = static_cast<uint32_t>(std::max(1, clip.totalFrames));
    m_frameIndex = static_cast<uint32_t>(std::round(m_playheadPos * std::max<uint32_t>(1, m_totalFrames - 1)));

    pushStitchOptions();
    if (m_engine) {
        const QByteArray utf8 = clip.path.toUtf8();
        PanoMetadataC meta{};
        if (pano_wb_activate_source(m_engine, utf8.constData(), &meta) != 0) {
            setError(QString::fromUtf8(meta.error_message));
        } else {
            clearError();
            m_hasImuTrack = (meta.has_imu_track != 0);
            m_clips[index].hasImuTrack = m_hasImuTrack;
            if (!m_hasImuTrack && m_reframeTrackMode == 1) {
                m_reframeTrackMode = 0;
            }
            if (m_reframeTrackMode == 1 && m_hasImuTrack) {
                pano_wb_start_velocity_analysis(m_engine);
            }
            pano_wb_get_velocity_analysis_state(
                m_engine, &m_velocityStatus, &m_velocityProgress, &m_velocityTrackRev);
            refreshImuFollowCurve();
            if (m_reframeTrackMode == 1 && m_hasImuTrack) {
                applyImuTrackAtPlayhead();
            }
            if (m_frameIndex > 0) {
                pano_wb_seek_frame(m_engine, m_frameIndex);
            }
        }
    }

    emit currentClipChanged();
    emit reframeTrackChanged();
    emit subjectTrackChanged();
    emit subjectBoxChanged();
    emit cameraChanged();
    emit viewOptionsChanged();
    emit stitchOptionsChanged();
    emit colorChanged();
    emit trimChanged();
    emit keyframesChanged();
    emit keyframeSelectionChanged();
    emit playheadChanged();
    emit exportConfigChanged();
    emit viewportModeChanged();
    emit historyChanged();
}

void PanoController::selectClip(int index) {
    if (index < 0 || index >= m_clips.size() || index == m_currentClip) {
        return;
    }
    saveCurrentClipEdit();
    activateClipAt(index);
}

void PanoController::removeClip(int index) {
    if (index < 0 || index >= m_clips.size()) {
        return;
    }
    if (m_thumbProvider) {
        m_thumbProvider->removeThumbnail(m_clips[index].id);
    }
    const bool wasCurrent = (index == m_currentClip);
    if (!wasCurrent && index < m_currentClip) {
        --m_currentClip;
    }
    m_clips.removeAt(index);
    emit clipsChanged();

    if (m_clips.isEmpty()) {
        activateClipAt(-1);
    } else if (wasCurrent) {
        const int nextIdx = std::min(index, static_cast<int>(m_clips.size()) - 1);
        activateClipAt(nextIdx);
    }
}

bool PanoController::importFileUrl(const QUrl &fileUrl) {
    return importFileUrls({fileUrl}) > 0;
}

int PanoController::importFileUrls(const QList<QUrl> &fileUrls) {
    if (fileUrls.isEmpty()) {
        return 0;
    }
    constexpr uint32_t kThumbW = 320;
    constexpr uint32_t kThumbH = 160;
    std::vector<uint8_t> thumbBuf(kThumbW * kThumbH * 4);

    int importedCount = 0;
    int firstNewIndex = -1;

    for (const QUrl &url : fileUrls) {
        const QString localPath = url.isLocalFile() ? url.toLocalFile() : url.toString();
        if (localPath.isEmpty()) {
            continue;
        }
        const QByteArray utf8 = localPath.toUtf8();
        std::array<char, 2048> canonBuf{};
        QString canonicalPath = localPath;
        if (pano_wb_canonical_clip_path(utf8.constData(), canonBuf.data(), canonBuf.size()) == 0) {
            const QString resolved = QString::fromUtf8(canonBuf.data());
            if (!resolved.isEmpty()) {
                canonicalPath = resolved;
            }
        }

        // Avoid duplicating an already-loaded path or multi-chapter/LRF sibling; select it instead.
        int existing = -1;
        for (int i = 0; i < m_clips.size(); ++i) {
            if (m_clips[i].path == localPath ||
                (!m_clips[i].canonicalPath.isEmpty() && m_clips[i].canonicalPath == canonicalPath)) {
                existing = i;
                break;
            }
        }
        if (existing >= 0) {
            if (firstNewIndex < 0) firstNewIndex = existing;
            ++importedCount;
            continue;
        }

        PanoMetadataC meta{};
        uint8_t hasThumb = 0;
        const int rc = pano_wb_probe_clip(
            utf8.constData(),
            &meta,
            thumbBuf.data(),
            kThumbW,
            kThumbH,
            &hasThumb);
        if (rc != 0) {
            const QString msg = QString::fromUtf8(meta.error_message);
            setError(msg.isEmpty() ? QStringLiteral("无法打开素材：%1").arg(QFileInfo(localPath).fileName()) : msg);
            continue;
        }

        QFileInfo fi(localPath);
        ClipEntry entry;
        entry.id = QString::number(m_nextClipId++);
        entry.name = fi.fileName();
        entry.path = localPath;
        entry.canonicalPath = canonicalPath;
        const QString extUpper = fi.suffix().toUpper();
        entry.formatBadge = extUpper.isEmpty() ? QStringLiteral("OSV") : extUpper;
        entry.avata = meta.avata != 0;
        entry.softwareSdr = meta.software_sdr != 0;
        entry.productName = QString::fromUtf8(meta.product_name);
        entry.dimensions = QString::fromUtf8(meta.dimensions);
        entry.colorSpace = QString::fromUtf8(meta.color_space);
        entry.bitDepth = QString::fromUtf8(meta.bit_depth);
        entry.fps = meta.fps > 1.0f ? meta.fps : 29.97;
        entry.durationSecs = meta.duration_secs > 0.05 ? meta.duration_secs : 0.0;
        entry.totalFrames = static_cast<int>(std::max<uint32_t>(1, meta.total_frames));
        entry.imuSamples = static_cast<int>(meta.imu_samples);
        entry.hasCalibration = (meta.has_calibration != 0);
        entry.hasImuTrack = (meta.has_imu_track != 0);
        entry.hasThumb = (hasThumb != 0);
        entry.defaultYaw = wrapAngle180(static_cast<double>(meta.default_yaw_deg));
        entry.defaultPitch = wrapAngle180(static_cast<double>(meta.default_pitch_deg));
        entry.edit.yaw = entry.defaultYaw;
        entry.edit.pitch = entry.defaultPitch;
        entry.edit.roll = 0.0;
        entry.edit.playheadPos = 0.0;

        if (entry.imuSamples > 1) {
            entry.imuCurve.reserve(PANO_IMU_CURVE_SAMPLES);
            for (int i = 0; i < PANO_IMU_CURVE_SAMPLES; ++i) {
                entry.imuCurve.append(static_cast<double>(meta.imu_curve[i]));
            }
        }

        // Auto-enable D-Log M LUT when clip is genuinely D-Log M
        entry.edit.dlogLut = entry.colorSpace.contains(QStringLiteral("D-Log"), Qt::CaseInsensitive);

        if (entry.hasThumb && m_thumbProvider) {
            QImage img(thumbBuf.data(), kThumbW, kThumbH, kThumbW * 4, QImage::Format_RGBA8888);
            m_thumbProvider->setThumbnail(entry.id, img.copy());
        }

        if (m_currentClip >= 0) {
            saveCurrentClipEdit();
        }
        m_clips.append(entry);
        if (firstNewIndex < 0) {
            firstNewIndex = m_clips.size() - 1;
        }
        ++importedCount;
    }

    if (importedCount > 0) {
        emit clipsChanged();
        if (firstNewIndex >= 0) {
            activateClipAt(firstNewIndex);
        }
    }
    return importedCount;
}

void PanoController::setResourceRootUrl(const QUrl &folderUrl) {
    const QString path = folderUrl.isLocalFile() ? folderUrl.toLocalFile() : folderUrl.toString();
    if (path.isEmpty()) return;
    resolveResources(path);
    if (!m_resourcesValid) {
        setError(QStringLiteral("所选目录未包含算法资源包 (Stitcher-Mac.bundle / ml_fis.framework)"));
    } else {
        clearError();
    }
}

void PanoController::togglePlay() {
    if (m_engine && hasClips()) {
        pano_wb_toggle_play(m_engine);
    }
}

void PanoController::stepFrame(int delta) {
    if (!hasClips() || m_totalFrames <= 1) return;
    const int next = std::clamp(static_cast<int>(m_frameIndex) + delta, 0, static_cast<int>(m_totalFrames - 1));
    scrubTo(static_cast<double>(next) / static_cast<double>(m_totalFrames - 1));
}

void PanoController::scrubTo(double normalizedPos) {
    if (!hasClips()) return;
    const double clamped = std::clamp(normalizedPos, 0.0, 1.0);
    m_playheadPos = clamped;
    m_frameIndex = static_cast<uint32_t>(std::round(clamped * std::max<uint32_t>(1, m_totalFrames - 1)));
    if (m_engine) {
        pano_wb_seek_frame(m_engine, m_frameIndex);
    }
    interpolateAtPlayhead();
    syncActiveKeyframe();
    emit playheadChanged();
}

void PanoController::orbitBy(double deltaYaw, double deltaPitch) {
    if (!hasClips()) return;
    // 拖动取景基于地平线与当前屏幕正交基：
    // - 当 roll == 0 时严格沿世界水平面平移 yaw 与调节 pitch，绝不引入 roll 滚转；
    // - 当用户手动设定了非零 roll 或开启了骑行压弯横滚跟随时，先将鼠标水平/垂直拖动向量逆旋回未滚转基，
    //   确保视口内左右拖动始终沿画面水平方向移动，而不会发生斜向串轴。
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double rollRad = m_roll * kDegToRad;
    const double cr = std::cos(rollRad);
    const double sr = std::sin(rollRad);
    const double unrolledYaw = cr * deltaYaw + sr * deltaPitch;
    const double unrolledPitch = -sr * deltaYaw + cr * deltaPitch;
    const double effDeltaYaw =
        (std::cos(m_pitch * kDegToRad) < 0.0) ? -unrolledYaw : unrolledYaw;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetYaw = wrapAngle180(m_imuOffsetYaw + effDeltaYaw);
        m_imuOffsetPitch = wrapAngle180(m_imuOffsetPitch + unrolledPitch);
        m_yaw = wrapAngle180(m_imuBaseYaw + m_imuOffsetYaw);
        m_pitch = wrapAngle180(m_imuBasePitch + m_imuOffsetPitch);
        refreshImuFollowCurve();
        emit reframeTrackChanged();
        emit cameraChanged();
        return;
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        m_subjectOffsetYaw = wrapAngle180(m_subjectOffsetYaw + effDeltaYaw);
        m_subjectOffsetPitch = wrapAngle180(m_subjectOffsetPitch + unrolledPitch);
        m_yaw = wrapAngle180(m_subjectBaseYaw + m_subjectOffsetYaw);
        m_pitch = wrapAngle180(m_subjectBasePitch + m_subjectOffsetPitch);
        refreshSubjectFollowCurve();
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
        emit reframeTrackChanged();
        emit cameraChanged();
        return;
    }
    m_yaw = wrapAngle180(m_yaw + effDeltaYaw);
    m_pitch = wrapAngle180(m_pitch + unrolledPitch);
    updateActiveKeyframeFromCamera();
    emit cameraChanged();
}

void PanoController::zoomFovBy(double deltaFov) {
    if (!hasClips()) return;
    setFov(m_fov + deltaFov);
}

void PanoController::jumpFromMinimap(double u, double v) {
    if (!hasClips()) return;
    const double targetYaw = wrapAngle180((std::clamp(u, 0.0, 1.0) - 0.5) * 360.0);
    const double targetPitch = wrapAngle180((0.5 - std::clamp(v, 0.0, 1.0)) * 180.0);
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetYaw = wrapAngle180(targetYaw - m_imuBaseYaw);
        m_imuOffsetPitch = wrapAngle180(targetPitch - m_imuBasePitch);
        m_yaw = targetYaw;
        m_pitch = targetPitch;
        refreshImuFollowCurve();
        emit reframeTrackChanged();
        emit cameraChanged();
        return;
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        m_subjectOffsetYaw = wrapAngle180(targetYaw - m_subjectBaseYaw);
        m_subjectOffsetPitch = wrapAngle180(targetPitch - m_subjectBasePitch);
        m_yaw = targetYaw;
        m_pitch = targetPitch;
        refreshSubjectFollowCurve();
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
        emit reframeTrackChanged();
        emit cameraChanged();
        return;
    }
    m_yaw = targetYaw;
    m_pitch = targetPitch;
    updateActiveKeyframeFromCamera();
    emit cameraChanged();
}

void PanoController::recenterCamera() {
    if (!hasClips()) return;
    pushUndoState();
    m_roll = 0.0;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetYaw = 0.0;
        m_imuOffsetPitch = 0.0;
        m_imuOffsetRoll = 0.0;
        refreshImuFollowCurve();
        applyImuTrackAtPlayhead();
        emit reframeTrackChanged();
        return;
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        m_subjectOffsetYaw = 0.0;
        m_subjectOffsetPitch = 0.0;
        refreshSubjectFollowCurve();
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
        emit reframeTrackChanged();
        return;
    }
    m_yaw = defaultYaw();
    m_pitch = defaultPitch();
    updateActiveKeyframeFromCamera();
    emit cameraChanged();
}

void PanoController::resetReframe() {
    if (!hasClips()) return;
    pushUndoState();
    m_roll = 0.0;
    m_fov = 86.0;
    m_projectionPreset = 0;
    m_interpEyez = -1.0;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        m_imuOffsetYaw = 0.0;
        m_imuOffsetPitch = 0.0;
        m_imuOffsetRoll = 0.0;
        refreshImuFollowCurve();
        applyImuTrackAtPlayhead();
        emit reframeTrackChanged();
        emit viewportModeChanged();
        return;
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        m_subjectOffsetYaw = 0.0;
        m_subjectOffsetPitch = 0.0;
        m_subjectBaseFov = 86.0;
        m_subjectFramingMode = 0;
        refreshSubjectFollowCurve();
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
        emit subjectTrackChanged();
        emit reframeTrackChanged();
        emit viewportModeChanged();
        return;
    }
    m_yaw = defaultYaw();
    m_pitch = defaultPitch();
    updateActiveKeyframeFromCamera();
    emit cameraChanged();
    emit viewportModeChanged();
}

void PanoController::resetImuOffset() {
    if (!hasClips() || !m_hasImuTrack) return;
    if (!hasImuOffset()) return;
    pushUndoState();
    m_imuOffsetYaw = 0.0;
    m_imuOffsetPitch = 0.0;
    m_imuOffsetRoll = 0.0;
    refreshImuFollowCurve();
    if (m_reframeTrackMode == 1) {
        applyImuTrackAtPlayhead();
    }
    emit reframeTrackChanged();
}

void PanoController::bakeImuTrackToKeyframes() {
    if (!hasClips() || !m_hasImuTrack || !m_engine) return;
    constexpr uint32_t kMaxBakeCount = 32;
    std::array<PanoImuKeyframeC, kMaxBakeCount> buf{};
    const uint32_t count = pano_wb_bake_imu_keyframes_3axis(
        m_engine,
        static_cast<float>(m_imuSmoothness),
        static_cast<float>(m_imuPitchSmoothness),
        static_cast<float>(m_imuRollSmoothness),
        m_imuFollowPitch ? 1 : 0,
        m_imuFollowRoll ? 1 : 0,
        m_imuReverse ? 1 : 0,
        static_cast<float>(m_imuOffsetYaw),
        static_cast<float>(m_imuOffsetPitch),
        static_cast<float>(m_imuOffsetRoll),
        static_cast<float>(m_fov),
        2.0f,
        kMaxBakeCount,
        buf.data());
    if (count < 2) {
        return;
    }
    pushUndoState();
    m_keyframes.clear();
    m_keyframes.reserve(static_cast<int>(count));
    for (uint32_t i = 0; i < count; ++i) {
        KeyframeData kf;
        kf.pos = std::clamp(buf[i].pos, 0.0, 1.0);
        kf.yaw = wrapAngle180(static_cast<double>(buf[i].yaw_deg));
        kf.pitch = wrapAngle180(static_cast<double>(buf[i].pitch_deg));
        kf.roll = wrapAngle180(static_cast<double>(buf[i].roll_deg));
        kf.fov = std::clamp(static_cast<double>(buf[i].fov_deg), 15.0, maxFov());
        kf.projectionPreset = m_projectionPreset;
        kf.easing = 1; // Linear: 保持连续转向角速度恒定，避免段间余弦归零“一顿一抽”
        kf.curveY = computeCurveY(kf.yaw, kf.fov);
        m_keyframes.append(kf);
    }
    sortKeyframes();
    m_reframeTrackMode = 0;
    interpolateAtPlayhead();
    syncActiveKeyframe();
    emit reframeTrackChanged();
    emit keyframesChanged();
    emit keyframeSelectionChanged();
    emit cameraChanged();
    emit viewportModeChanged();
}

void PanoController::startSubjectSelection() {
    if (!hasClips()) return;
    if (m_isPlaying && m_engine) {
        pano_wb_set_playing(m_engine, 0);
    }
    bool stitchChanged = false;
    bool vpChanged = false;
    if (!m_stabilize) {
        m_stabilize = true;
        stitchChanged = true;
    }
    if (!m_horizonLock) {
        m_horizonLock = true;
        stitchChanged = true;
    }
    if (m_inspectMode == 1 || m_inspectMode == 2) {
        m_inspectMode = 0;
        stitchChanged = true;
        vpChanged = true;
    }
    if (stitchChanged) {
        pushStitchOptions();
        emit stitchOptionsChanged();
    }
    if (vpChanged) {
        emit viewportModeChanged();
    }
    if (m_reframeTrackMode != 2) {
        m_reframeTrackMode = 2;
        emit reframeTrackChanged();
    }
    m_subjectSelectActive = true;
    if (m_hasCoreMlTracking) {
        detectViewportSubjects(0.0);
    }
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
}

void PanoController::cancelSubjectSelection() {
    if (!m_subjectSelectActive) return;
    m_subjectSelectActive = false;
    if (!m_detectedSubjects.isEmpty()) {
        m_detectedSubjects.clear();
        emit detectedSubjectsChanged();
    }
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
}

void PanoController::detectViewportSubjects(double viewAspect) {
    m_detectedSubjects.clear();
    if (!hasClips() || !m_engine || m_frameGen == 0 || !m_hasCoreMlTracking) {
        emit detectedSubjectsChanged();
        emit subjectTrackChanged();
        return;
    }
    constexpr uint32_t kMaxDet = 24;
    std::array<PanoDetectedSubjectC, kMaxDet> buf{};
    const float aspect = static_cast<float>(viewAspect > 0.2 ? viewAspect : viewportAspectRatio());
    const uint32_t n = pano_wb_detect_viewport_subjects(
        m_engine,
        static_cast<float>(m_yaw),
        static_cast<float>(m_pitch),
        static_cast<float>(m_roll),
        static_cast<float>(m_fov),
        aspect,
        effectiveViewportMode(),
        static_cast<float>(eyez()),
        0.28f,
        buf.data(),
        kMaxDet);
    m_detectedSubjects.reserve(static_cast<int>(n));
    for (uint32_t i = 0; i < n; ++i) {
        QVariantMap m;
        m[QStringLiteral("x")] = static_cast<double>(buf[i].x);
        m[QStringLiteral("y")] = static_cast<double>(buf[i].y);
        m[QStringLiteral("width")] = static_cast<double>(buf[i].width);
        m[QStringLiteral("height")] = static_cast<double>(buf[i].height);
        m[QStringLiteral("confidence")] = static_cast<double>(buf[i].confidence);
        m[QStringLiteral("classId")] = static_cast<int>(buf[i].class_id);
        m[QStringLiteral("label")] = QString::fromUtf8(buf[i].label);
        m_detectedSubjects.append(m);
    }
    emit detectedSubjectsChanged();
    emit subjectTrackChanged();
}

void PanoController::selectDetectedSubject(int index, double viewAspect) {
    if (index < 0 || index >= m_detectedSubjects.size()) {
        return;
    }
    const QVariantMap m = m_detectedSubjects[index].toMap();
    const double x = m.value(QStringLiteral("x")).toDouble();
    const double y = m.value(QStringLiteral("y")).toDouble();
    const double w = m.value(QStringLiteral("width")).toDouble();
    const double h = m.value(QStringLiteral("height")).toDouble();
    const int clsId = m.value(QStringLiteral("classId"), -1).toInt();
    startSubjectTracking(x, y, x + w, y + h, viewAspect, clsId);
}

void PanoController::startSubjectTracking(
    double u0, double v0, double u1, double v1, double viewAspect, int targetClassId) {
    if (!hasClips() || !m_engine || m_totalFrames == 0) {
        m_subjectSelectActive = false;
        emit subjectTrackChanged();
        return;
    }
    const double lu = std::clamp(std::min(u0, u1), 0.0, 1.0);
    const double ru = std::clamp(std::max(u0, u1), 0.0, 1.0);
    const double tv = std::clamp(std::min(v0, v1), 0.0, 1.0);
    const double bv = std::clamp(std::max(v0, v1), 0.0, 1.0);
    if ((ru - lu) < 0.015 || (bv - tv) < 0.015) {
        return;
    }

    // 手动框选时自动与当前 AI 检测框做 IoU 匹配，无缝继承 COCO 语义类别
    int resolvedClassId = targetClassId;
    if (resolvedClassId < 0 && !m_detectedSubjects.isEmpty()) {
        double bestIou = 0.42;
        const double areaA = (ru - lu) * (bv - tv);
        for (const QVariant &v : m_detectedSubjects) {
            const QVariantMap m = v.toMap();
            const double dx0 = m.value(QStringLiteral("x")).toDouble();
            const double dy0 = m.value(QStringLiteral("y")).toDouble();
            const double dw = m.value(QStringLiteral("width")).toDouble();
            const double dh = m.value(QStringLiteral("height")).toDouble();
            const double dx1 = dx0 + dw;
            const double dy1 = dy0 + dh;
            const double iw = std::max(0.0, std::min(ru, dx1) - std::max(lu, dx0));
            const double ih = std::max(0.0, std::min(bv, dy1) - std::max(tv, dy0));
            const double inter = iw * ih;
            const double denom = areaA + dw * dh - inter;
            const double iou = denom > 1e-6 ? (inter / denom) : 0.0;
            if (iou > bestIou) {
                bestIou = iou;
                resolvedClassId = m.value(QStringLiteral("classId"), -1).toInt();
            }
        }
    }

    pushUndoState();
    m_subjectSelectActive = false;
    if (!m_detectedSubjects.isEmpty()) {
        m_detectedSubjects.clear();
        emit detectedSubjectsChanged();
    }
    m_subjectOffsetYaw = 0.0;
    m_subjectOffsetPitch = 0.0;
    m_subjectBaseFov = m_fov;
    if (m_reframeTrackMode != 2) {
        m_reframeTrackMode = 2;
    }

    const uint32_t lastFrame = m_totalFrames > 0 ? (m_totalFrames - 1) : 0;
    const uint32_t anchor = std::min(m_frameIndex, lastFrame);
    uint32_t startF = static_cast<uint32_t>(std::llround(m_trimIn * static_cast<double>(lastFrame)));
    uint32_t endF = static_cast<uint32_t>(std::llround(m_trimOut * static_cast<double>(lastFrame)));
    startF = std::min(startF, anchor);
    endF = std::max(endF, anchor);
    endF = std::min(endF, lastFrame);

    PanoSubjectTrackRequestC req{};
    req.anchor_frame = anchor;
    req.start_frame = startF;
    req.end_frame = endF;
    req.box_u0 = static_cast<float>(lu);
    req.box_v0 = static_cast<float>(tv);
    req.box_u1 = static_cast<float>(ru);
    req.box_v1 = static_cast<float>(bv);
    req.yaw_deg = static_cast<float>(m_yaw);
    req.pitch_deg = static_cast<float>(m_pitch);
    req.roll_deg = static_cast<float>(m_roll);
    req.fov_deg = static_cast<float>(m_fov);
    req.aspect = static_cast<float>(viewAspect > 0.2 ? viewAspect : viewportAspectRatio());
    req.render_mode = effectiveViewportMode();
    req.eyez = static_cast<float>(eyez());
    req.target_class_id = static_cast<int16_t>(resolvedClassId);

    if (pano_wb_start_subject_tracking(m_engine, &req)) {
        PanoSubjectTrackStateC sst{};
        pano_wb_get_subject_track_state(m_engine, &sst);
        m_subjectStatus = sst.status;
        m_subjectProgress = sst.progress;
        m_subjectTrackRev = sst.revision;
        m_subjectAnchorFrame = sst.anchor_frame;
        m_subjectTrackedFrames = sst.tracked_frames;
        m_subjectLockRatio = sst.lock_ratio;
        m_subjectTargetClassId = sst.target_class_id;
        m_subjectUsedCoreMl = (sst.used_coreml_reid != 0);
        m_subjectTargetLabel = QString::fromUtf8(sst.target_label);
        m_hasSubjectTrack = (sst.tracked_frames > 0 && (sst.status == 1 || sst.status == 2));
    }
    emit subjectTrackChanged();
    emit reframeTrackChanged();
}

void PanoController::stopSubjectTracking() {
    if (!m_engine) return;
    pano_wb_stop_subject_tracking(m_engine);
    PanoSubjectTrackStateC sst{};
    pano_wb_get_subject_track_state(m_engine, &sst);
    m_subjectStatus = sst.status;
    m_subjectProgress = sst.progress;
    m_subjectTrackRev = sst.revision;
    m_subjectTrackedFrames = sst.tracked_frames;
    m_subjectLockRatio = sst.lock_ratio;
    m_hasSubjectTrack = (sst.tracked_frames > 0 && (sst.status == 1 || sst.status == 2));
    if (m_reframeTrackMode == 2) {
        refreshSubjectFollowCurve();
        if (m_hasSubjectTrack) {
            applySubjectTrackAtPlayhead();
        }
        updateSubjectBoxProjection();
    }
    emit subjectTrackChanged();
    emit reframeTrackChanged();
}

void PanoController::clearSubjectTrack() {
    if (m_engine) {
        pano_wb_clear_subject_track(m_engine);
    }
    m_subjectSelectActive = false;
    m_subjectStatus = 0;
    m_subjectProgress = 0.0f;
    m_subjectTrackedFrames = 0;
    m_subjectLockRatio = 0.0f;
    m_subjectTargetClassId = -1;
    m_subjectTargetLabel.clear();
    m_subjectUsedCoreMl = false;
    m_hasSubjectTrack = false;
    m_subjectOffsetYaw = 0.0;
    m_subjectOffsetPitch = 0.0;
    m_subjectBoxVisible = false;
    if (!m_detectedSubjects.isEmpty()) {
        m_detectedSubjects.clear();
        emit detectedSubjectsChanged();
    }
    if (m_reframeTrackMode == 2) {
        m_followCurve.clear();
    }
    emit subjectBoxChanged();
    emit subjectTrackChanged();
    emit reframeTrackChanged();
}

void PanoController::resetSubjectOffset() {
    if (!hasClips() || !m_hasSubjectTrack) return;
    if (!hasSubjectOffset()) return;
    pushUndoState();
    m_subjectOffsetYaw = 0.0;
    m_subjectOffsetPitch = 0.0;
    refreshSubjectFollowCurve();
    if (m_reframeTrackMode == 2) {
        applySubjectTrackAtPlayhead();
        updateSubjectBoxProjection();
    }
    emit subjectTrackChanged();
    emit reframeTrackChanged();
}

void PanoController::bakeSubjectTrackToKeyframes() {
    if (!hasClips() || !m_hasSubjectTrack || !m_engine) return;
    constexpr uint32_t kMaxBakeCount = 24;
    std::array<PanoImuKeyframeC, kMaxBakeCount> buf{};
    const uint32_t count = pano_wb_bake_subject_keyframes(
        m_engine,
        static_cast<float>(m_subjectSmoothness),
        static_cast<uint8_t>(m_subjectFramingMode),
        m_subjectFollowPitch ? 1 : 0,
        m_subjectAutoZoom ? 1 : 0,
        static_cast<float>(m_subjectOffsetYaw),
        static_cast<float>(m_subjectOffsetPitch),
        static_cast<float>(m_roll),
        static_cast<float>(m_subjectBaseFov),
        static_cast<float>(viewportAspectRatio()),
        effectiveViewportMode(),
        eyezMode(),
        2.0f,
        kMaxBakeCount,
        buf.data());
    if (count < 2) {
        return;
    }
    pushUndoState();
    m_keyframes.clear();
    m_keyframes.reserve(static_cast<int>(count));
    for (uint32_t i = 0; i < count; ++i) {
        KeyframeData kf;
        kf.pos = std::clamp(buf[i].pos, 0.0, 1.0);
        kf.yaw = wrapAngle180(static_cast<double>(buf[i].yaw_deg));
        kf.pitch = wrapAngle180(static_cast<double>(buf[i].pitch_deg));
        kf.roll = wrapAngle180(static_cast<double>(buf[i].roll_deg));
        kf.fov = std::clamp(static_cast<double>(buf[i].fov_deg), 15.0, maxFov());
        kf.projectionPreset = m_projectionPreset;
        kf.easing = 1; // Linear 保持平滑角速度连续
        kf.curveY = computeCurveY(kf.yaw, kf.fov);
        m_keyframes.append(kf);
    }
    sortKeyframes();
    m_reframeTrackMode = 0;
    m_subjectSelectActive = false;
    if (!m_detectedSubjects.isEmpty()) {
        m_detectedSubjects.clear();
        emit detectedSubjectsChanged();
    }
    interpolateAtPlayhead();
    syncActiveKeyframe();
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
    emit reframeTrackChanged();
    emit keyframesChanged();
    emit keyframeSelectionChanged();
    emit cameraChanged();
    emit viewportModeChanged();
}

void PanoController::resetColor() {
    m_exposure = 0.0;
    m_contrast = 0.0;
    m_saturation = 0.0;
    m_temperature = 5200;
    emit colorChanged();
}

void PanoController::toggleKeyframeAtPlayhead() {
    if (!hasClips() || m_reframeTrackMode != 0) return;
    pushUndoState();
    const int prevMode = effectiveViewportMode();
    if (m_activeKfIndex >= 0 && m_activeKfIndex < m_keyframes.size()) {
        m_keyframes.removeAt(m_activeKfIndex);
        m_activeKfIndex = -1;
    } else {
        KeyframeData kf;
        kf.pos = m_playheadPos;
        kf.yaw = m_yaw;
        kf.pitch = m_pitch;
        kf.roll = m_roll;
        kf.fov = m_fov;
        kf.projectionPreset = m_projectionPreset;
        kf.easing = m_easingMode;
        kf.curveY = computeCurveY(m_yaw, m_fov);
        m_keyframes.append(kf);
        sortKeyframes();
    }
    syncActiveKeyframe();
    emit keyframesChanged();
    if (effectiveViewportMode() != prevMode) {
        emit viewportModeChanged();
    }
}

void PanoController::jumpPrevKeyframe() {
    if (m_keyframes.isEmpty()) return;
    int target = m_keyframes.size() - 1;
    for (int i = m_keyframes.size() - 1; i >= 0; --i) {
        if (m_keyframes[i].pos < m_playheadPos - 0.015) {
            target = i;
            break;
        }
    }
    selectKeyframe(target);
}

void PanoController::jumpNextKeyframe() {
    if (m_keyframes.isEmpty()) return;
    int target = 0;
    for (int i = 0; i < m_keyframes.size(); ++i) {
        if (m_keyframes[i].pos > m_playheadPos + 0.015) {
            target = i;
            break;
        }
    }
    selectKeyframe(target);
}

void PanoController::selectKeyframe(int index) {
    if (index < 0 || index >= m_keyframes.size()) return;
    const auto &k = m_keyframes[index];
    m_activeKfIndex = index;
    m_playheadPos = k.pos;
    m_yaw = k.yaw;
    m_pitch = k.pitch;
    m_roll = k.roll;
    m_fov = k.fov;
    m_easingMode = k.easing;
    m_projectionPreset = k.projectionPreset;
    m_interpEyez = -1.0;
    if (m_engine && m_totalFrames > 0) {
        m_frameIndex = static_cast<uint32_t>(std::round(m_playheadPos * std::max<uint32_t>(1, m_totalFrames - 1)));
        pano_wb_seek_frame(m_engine, m_frameIndex);
    }
    emit playheadChanged();
    emit cameraChanged();
    emit viewportModeChanged();
    emit keyframesChanged();
    emit keyframeSelectionChanged();
}

void PanoController::moveKeyframe(int index, double normalizedPos) {
    if (index < 0 || index >= m_keyframes.size()) return;
    const double p = std::clamp(normalizedPos, m_trimIn, m_trimOut);
    m_keyframes[index].pos = p;
    m_playheadPos = p;
    sortKeyframes();
    syncActiveKeyframe();
    emit playheadChanged();
    emit keyframesChanged();
}

void PanoController::undo() {
    if (m_undoStack.isEmpty()) return;
    m_redoStack.append({m_yaw, m_pitch, m_roll, m_fov,
                        m_reframeTrackMode, m_imuFollowPitch,
                        m_imuFollowRoll, m_imuReverse, m_imuSmoothness, m_imuPitchSmoothness,
                        m_imuRollSmoothness, m_imuOffsetYaw, m_imuOffsetPitch, m_imuOffsetRoll,
                        m_subjectFramingMode, m_subjectSmoothness, m_subjectFollowPitch,
                        m_subjectAutoZoom, m_subjectOffsetYaw, m_subjectOffsetPitch, m_subjectBaseFov,
                        m_projectionPreset, m_trimIn, m_trimOut, m_keyframes});
    const auto s = m_undoStack.takeLast();
    m_yaw = s.yaw; m_pitch = s.pitch; m_roll = s.roll; m_fov = s.fov;
    m_interpEyez = -1.0;
    m_reframeTrackMode = s.reframeTrackMode;
    if (m_reframeTrackMode == 1 && !m_hasImuTrack) m_reframeTrackMode = 0;
    if (m_reframeTrackMode == 2 && !m_hasSubjectTrack) m_reframeTrackMode = 0;
    m_imuFollowPitch = s.imuFollowPitch;
    m_imuFollowRoll = s.imuFollowRoll;
    m_imuReverse = s.imuReverse;
    m_imuSmoothness = s.imuSmoothness;
    m_imuPitchSmoothness = s.imuPitchSmoothness;
    m_imuRollSmoothness = s.imuRollSmoothness;
    m_imuOffsetYaw = s.imuOffsetYaw;
    m_imuOffsetPitch = s.imuOffsetPitch;
    m_imuOffsetRoll = s.imuOffsetRoll;
    m_subjectFramingMode = s.subjectFramingMode;
    m_subjectSmoothness = s.subjectSmoothness;
    m_subjectFollowPitch = s.subjectFollowPitch;
    m_subjectAutoZoom = s.subjectAutoZoom;
    m_subjectOffsetYaw = s.subjectOffsetYaw;
    m_subjectOffsetPitch = s.subjectOffsetPitch;
    m_subjectBaseFov = s.subjectBaseFov;
    m_projectionPreset = s.projectionPreset;
    m_trimIn = s.trimIn; m_trimOut = s.trimOut;
    m_keyframes = s.keyframes;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        refreshImuFollowCurve();
        applyImuTrackAtPlayhead();
    } else if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        refreshSubjectFollowCurve();
        applySubjectTrackAtPlayhead();
    }
    syncActiveKeyframe();
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
    emit reframeTrackChanged();
    emit cameraChanged();
    emit trimChanged();
    emit keyframesChanged();
    emit viewportModeChanged();
    emit historyChanged();
}

void PanoController::redo() {
    if (m_redoStack.isEmpty()) return;
    m_undoStack.append({m_yaw, m_pitch, m_roll, m_fov,
                        m_reframeTrackMode, m_imuFollowPitch,
                        m_imuFollowRoll, m_imuReverse, m_imuSmoothness, m_imuPitchSmoothness,
                        m_imuRollSmoothness, m_imuOffsetYaw, m_imuOffsetPitch, m_imuOffsetRoll,
                        m_subjectFramingMode, m_subjectSmoothness, m_subjectFollowPitch,
                        m_subjectAutoZoom, m_subjectOffsetYaw, m_subjectOffsetPitch, m_subjectBaseFov,
                        m_projectionPreset, m_trimIn, m_trimOut, m_keyframes});
    const auto s = m_redoStack.takeLast();
    m_yaw = s.yaw; m_pitch = s.pitch; m_roll = s.roll; m_fov = s.fov;
    m_interpEyez = -1.0;
    m_reframeTrackMode = s.reframeTrackMode;
    if (m_reframeTrackMode == 1 && !m_hasImuTrack) m_reframeTrackMode = 0;
    if (m_reframeTrackMode == 2 && !m_hasSubjectTrack) m_reframeTrackMode = 0;
    m_imuFollowPitch = s.imuFollowPitch;
    m_imuFollowRoll = s.imuFollowRoll;
    m_imuReverse = s.imuReverse;
    m_imuSmoothness = s.imuSmoothness;
    m_imuPitchSmoothness = s.imuPitchSmoothness;
    m_imuRollSmoothness = s.imuRollSmoothness;
    m_imuOffsetYaw = s.imuOffsetYaw;
    m_imuOffsetPitch = s.imuOffsetPitch;
    m_imuOffsetRoll = s.imuOffsetRoll;
    m_subjectFramingMode = s.subjectFramingMode;
    m_subjectSmoothness = s.subjectSmoothness;
    m_subjectFollowPitch = s.subjectFollowPitch;
    m_subjectAutoZoom = s.subjectAutoZoom;
    m_subjectOffsetYaw = s.subjectOffsetYaw;
    m_subjectOffsetPitch = s.subjectOffsetPitch;
    m_subjectBaseFov = s.subjectBaseFov;
    m_projectionPreset = s.projectionPreset;
    m_trimIn = s.trimIn; m_trimOut = s.trimOut;
    m_keyframes = s.keyframes;
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        refreshImuFollowCurve();
        applyImuTrackAtPlayhead();
    } else if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        refreshSubjectFollowCurve();
        applySubjectTrackAtPlayhead();
    }
    syncActiveKeyframe();
    updateSubjectBoxProjection();
    emit subjectTrackChanged();
    emit reframeTrackChanged();
    emit cameraChanged();
    emit trimChanged();
    emit keyframesChanged();
    emit viewportModeChanged();
    emit historyChanged();
}

QUrl PanoController::suggestedExportFolder() const {
    if (m_currentClip >= 0 && m_currentClip < m_clips.size()) {
        return QUrl::fromLocalFile(QFileInfo(m_clips[m_currentClip].path).absolutePath());
    }
    return QUrl::fromLocalFile(QDir::homePath());
}

QString PanoController::suggestedExportName() const {
    const QString base = (m_currentClip >= 0 && m_currentClip < m_clips.size())
                             ? QFileInfo(m_clips[m_currentClip].name).completeBaseName()
                             : QStringLiteral("export");
    const QString suffix = (m_exportType == 1)
                               ? QStringLiteral("360")
                               : (m_aspectIndex == 1 ? QStringLiteral("9x16")
                                                     : (m_aspectIndex == 2 ? QStringLiteral("1x1") : QStringLiteral("16x9")));
    return QStringLiteral("%1_%2.mp4").arg(base, suffix);
}

QUrl PanoController::suggestedExportFileUrl() const {
    const QString dir = (m_currentClip >= 0 && m_currentClip < m_clips.size())
                            ? QFileInfo(m_clips[m_currentClip].path).absolutePath()
                            : QDir::homePath();
    return QUrl::fromLocalFile(QDir(dir).filePath(suggestedExportName()));
}

QString PanoController::serializeKeyframesForExport(int totalFrames) const {
    if (m_reframeTrackMode == 1 && m_hasImuTrack && m_engine) {
        const int32_t needed = pano_wb_format_imu_keyframes_3axis(
            m_engine,
            static_cast<float>(m_imuSmoothness),
            static_cast<float>(m_imuPitchSmoothness),
            static_cast<float>(m_imuRollSmoothness),
            m_imuFollowPitch ? 1 : 0,
            m_imuFollowRoll ? 1 : 0,
            m_imuReverse ? 1 : 0,
            static_cast<float>(m_imuOffsetYaw),
            static_cast<float>(m_imuOffsetPitch),
            static_cast<float>(m_imuOffsetRoll),
            static_cast<float>(m_fov),
            nullptr,
            0);
        if (needed <= 0) {
            return QString();
        }
        std::vector<char> buf(static_cast<size_t>(needed) + 2, '\0');
        const int32_t written = pano_wb_format_imu_keyframes_3axis(
            m_engine,
            static_cast<float>(m_imuSmoothness),
            static_cast<float>(m_imuPitchSmoothness),
            static_cast<float>(m_imuRollSmoothness),
            m_imuFollowPitch ? 1 : 0,
            m_imuFollowRoll ? 1 : 0,
            m_imuReverse ? 1 : 0,
            static_cast<float>(m_imuOffsetYaw),
            static_cast<float>(m_imuOffsetPitch),
            static_cast<float>(m_imuOffsetRoll),
            static_cast<float>(m_fov),
            buf.data(),
            buf.size());
        if (written > 0) {
            const int32_t actual = std::min<int32_t>(written, static_cast<int32_t>(buf.size() - 1));
            return QString::fromUtf8(buf.data(), actual);
        }
        return QString();
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack && m_engine) {
        std::vector<char> buf(65536, '\0');
        uint32_t outW = 1920, outH = 1080;
        computeOutputDimensions(outW, outH);
        const float exportAspect = outH > 0 ? static_cast<float>(outW) / static_cast<float>(outH) : 16.0f / 9.0f;
        const int32_t reframeRenderMode = presetToReframeRenderMode(m_projectionPreset);
        const int32_t written = pano_wb_format_subject_keyframes(
            m_engine,
            static_cast<float>(m_subjectSmoothness),
            static_cast<uint8_t>(m_subjectFramingMode),
            m_subjectFollowPitch ? 1 : 0,
            m_subjectAutoZoom ? 1 : 0,
            static_cast<float>(m_subjectOffsetYaw),
            static_cast<float>(m_subjectOffsetPitch),
            static_cast<float>(m_roll),
            static_cast<float>(m_subjectBaseFov),
            exportAspect,
            reframeRenderMode,
            eyezMode(),
            buf.data(),
            buf.size());
        if (written > 0) {
            return QString::fromUtf8(buf.data(), written);
        }
        return QString();
    }
    if (m_keyframes.size() < 2 || totalFrames <= 1) {
        return QString();
    }
    uint32_t outW = 1920, outH = 1080;
    computeOutputDimensions(outW, outH);
    const double exportAspect = outH > 0 ? static_cast<double>(outW) / static_cast<double>(outH) : 16.0 / 9.0;
    const bool allAuto = std::all_of(m_keyframes.begin(), m_keyframes.end(), [](const KeyframeData &k) {
        return k.projectionPreset == 0 || k.projectionPreset == 2;
    });
    const bool allLinear = std::all_of(m_keyframes.begin(), m_keyframes.end(), [](const KeyframeData &k) {
        return k.projectionPreset == 1;
    });
    const bool allStereo = std::all_of(m_keyframes.begin(), m_keyframes.end(), [](const KeyframeData &k) {
        return k.projectionPreset == 3;
    });
    const bool emitExplicitEyez = !(allAuto || allLinear || allStereo);

    QStringList items;
    items.reserve(m_keyframes.size());
    int64_t lastFrame = -1;
    for (const auto &k : m_keyframes) {
        int64_t f = static_cast<int64_t>(std::llround(k.pos * static_cast<double>(totalFrames - 1)));
        if (f <= lastFrame) {
            f = lastFrame + 1;
        }
        lastFrame = f;
        if (emitExplicitEyez) {
            const double kfEyez = presetEyez(k.projectionPreset, k.fov, exportAspect);
            items.append(QStringLiteral("%1:%2:%3:%4:%5:%6")
                             .arg(f)
                             .arg(k.yaw, 0, 'f', 2)
                             .arg(k.pitch, 0, 'f', 2)
                             .arg(k.roll, 0, 'f', 2)
                             .arg(k.fov, 0, 'f', 2)
                             .arg(std::clamp(kfEyez, 0.0, 1.0), 0, 'f', 4));
        } else {
            items.append(QStringLiteral("%1:%2:%3:%4:%5")
                             .arg(f)
                             .arg(k.yaw, 0, 'f', 2)
                             .arg(k.pitch, 0, 'f', 2)
                             .arg(k.roll, 0, 'f', 2)
                             .arg(k.fov, 0, 'f', 2));
        }
    }
    return items.join(QLatin1Char(';'));
}

RenderJob PanoController::buildJobForCurrentClip(const QString &outputPath) const {
    const auto &clip = m_clips[m_currentClip];
    RenderJob job;
    job.name = QFileInfo(outputPath).fileName();
    job.inputPath = clip.path;
    job.outputPath = outputPath;
    computeOutputDimensions(job.outputWidth, job.outputHeight);
    job.bitrateBps = static_cast<uint32_t>(m_exportBitrateMbps) * 1000000U;
    job.maxFrames = (m_trimOut < 0.995 && clip.totalFrames > 0)
                        ? static_cast<uint32_t>(std::max<int>(1, static_cast<int>(std::round(m_trimOut * clip.totalFrames))))
                        : 0;
    job.stitchMode = m_stitchMode;
    job.stabilize = m_stabilize;
    job.horizonLock = m_horizonLock;
    job.achromatization = m_achromatization;
    job.reframe = (m_exportType == 0);
    job.reframeYawDeg = static_cast<float>(m_yaw);
    job.reframePitchDeg = static_cast<float>(m_pitch);
    job.reframeRollDeg = static_cast<float>(m_roll);
    job.reframeFovDeg = static_cast<float>(m_fov);
    job.reframeKeyframes = job.reframe ? serializeKeyframesForExport(clip.totalFrames) : QString();
    if (m_reframeTrackMode == 0 && m_keyframes.size() >= 2) {
        const bool allLinear = std::all_of(m_keyframes.begin(), m_keyframes.end(), [](const KeyframeData &k) {
            return k.projectionPreset == 1;
        });
        const bool allStereo = std::all_of(m_keyframes.begin(), m_keyframes.end(), [](const KeyframeData &k) {
            return k.projectionPreset == 3;
        });
        job.reframeProjection = allLinear ? 4 : (allStereo ? 2 : 3);
    } else {
        job.reframeProjection = presetToExportReframeProjection(m_projectionPreset);
    }
    job.gopSkip = m_gopSkip;
    job.logRecovery = m_dlogLut ? previewRecovery(true) : 0;
    job.colorOutput = m_colorOutput;
    job.grade = {float(m_exposure), float(m_contrast), float(m_saturation), float(m_temperature)};
    job.denoise = exportDenoise();
    job.encoderPolicy = policyToCliString(m_encoderPolicy);

    const QString modeTag = job.reframe
                                ? (m_reframeTrackMode == 2
                                       ? QStringLiteral("跟踪")
                                       : (m_reframeTrackMode == 1 ? QStringLiteral("跟随") : QStringLiteral("取景")))
                                : QStringLiteral("360°");
    job.spec = QStringLiteral("%1×%2 · %3 · %4M")
                   .arg(job.outputWidth)
                   .arg(job.outputHeight)
                   .arg(modeTag)
                   .arg(m_exportBitrateMbps);
    if (job.denoise == 1) {
        job.spec += QStringLiteral(" · 轻度降噪");
    } else if (job.denoise == 2) {
        job.spec += QStringLiteral(" · 标准降噪");
    }
    job.state = 0;
    job.statusText = QStringLiteral("等待");
    return job;
}

void PanoController::enqueueCurrentClip() {
    if (!hasClips() || m_currentClip < 0 || m_currentClip >= m_clips.size()) {
        setError(QStringLiteral("请先导入素材后再加入导出队列"));
        return;
    }
    const QString dir = QFileInfo(m_clips[m_currentClip].path).absolutePath();
    QString outPath = QDir(dir).filePath(suggestedExportName());
    // Avoid clobbering another pending job with the exact same path
    int suffixIdx = 2;
    const QFileInfo baseFi(outPath);
    while (std::any_of(m_renderQueue.begin(), m_renderQueue.end(),
                       [&](const RenderJob &j) { return j.outputPath == outPath; })) {
        outPath = QDir(dir).filePath(QStringLiteral("%1_%2.mp4").arg(baseFi.completeBaseName()).arg(suffixIdx++));
    }
    m_renderQueue.append(buildJobForCurrentClip(outPath));
    emit renderQueueChanged();
    pumpRenderQueue();
}

void PanoController::startExportToUrl(const QUrl &outputUrl) {
    if (!hasClips() || m_currentClip < 0 || m_currentClip >= m_clips.size()) {
        setError(QStringLiteral("请先导入素材"));
        return;
    }
    const QString outPath = outputUrl.isLocalFile() ? outputUrl.toLocalFile() : outputUrl.toString();
    if (outPath.isEmpty()) return;

    m_renderQueue.append(buildJobForCurrentClip(outPath));
    emit renderQueueChanged();
    pumpRenderQueue();
}

void PanoController::pumpRenderQueue() {
    if (m_activeQueueIndex >= 0 || !m_engine) {
        return;
    }
    for (int i = 0; i < m_renderQueue.size(); ++i) {
        if (m_renderQueue[i].state == 0) {
            launchJob(i);
            return;
        }
    }
}

void PanoController::launchJob(int queueIndex) {
    if (!m_engine || queueIndex < 0 || queueIndex >= m_renderQueue.size()) {
        return;
    }
    // 导出前暂停预览播放并退出后台成片预览流，避免与导出进程争夺 VideoToolbox / ANE / Metal 资源。
    if (m_isPlaying) {
        pano_wb_set_playing(m_engine, 0);
    }
    if (m_inspectMode == 4) {
        m_inspectMode = 0;
        pushStitchOptions();
        emit stitchOptionsChanged();
        emit viewportModeChanged();
    }

    auto &job = m_renderQueue[queueIndex];
    m_activeQueueIndex = queueIndex;
    job.state = 1;
    job.progress = 0.0;
    job.fps = 0.0;
    job.statusText = QStringLiteral("启动中…");
    job.detailText.clear();

    m_isExporting = true;
    m_exportProgress = 0.0;
    m_exportFps = 0.0;
    m_exportStatus = QStringLiteral("启动导出…");
    m_exportDetail.clear();
    emit renderQueueChanged();
    emit exportProgressChanged();

    const QByteArray inUtf8 = job.inputPath.toUtf8();
    const QByteArray outUtf8 = job.outputPath.toUtf8();
    const QByteArray resUtf8 = m_resourceRoot.toUtf8();
    const QByteArray kfUtf8 = job.reframeKeyframes.toUtf8();
    const QByteArray polUtf8 = job.encoderPolicy.toUtf8();

    PanoExportRequestC req{};
    req.input_path = inUtf8.constData();
    req.output_path = outUtf8.constData();
    req.resource_root = resUtf8.constData();
    req.output_width = job.outputWidth;
    req.output_height = job.outputHeight;
    req.bitrate_bps = job.bitrateBps;
    req.max_frames = job.maxFrames;
    req.stabilize = job.stabilize ? 1 : 0;
    req.horizon_correct = job.horizonLock ? 1 : 0;
    req.achromatization = job.achromatization ? 1 : 0;
    req.overwrite = 1;
    req.reframe = job.reframe ? 1 : 0;
    req.reframe_yaw_deg = job.reframeYawDeg;
    req.reframe_pitch_deg = job.reframePitchDeg;
    req.reframe_roll_deg = job.reframeRollDeg;
    req.reframe_fov_deg = job.reframeFovDeg;
    req.reframe_projection = job.reframeProjection;
    req.reframe_keyframes = kfUtf8.constData();
    req.no_gop_skip = job.gopSkip ? 0 : 1;
    req.encoder_policy = polUtf8.constData();
    req.dlog_lut = job.logRecovery;
    req.denoise = static_cast<uint8_t>(job.denoise);
    pano_wb_start_color_export(m_engine, &req, job.stitchMode, job.grade, job.colorOutput);
}

void PanoController::cancelExport() {
    if (!m_engine) return;
    pano_wb_cancel_export(m_engine);
    if (m_activeQueueIndex >= 0 && m_activeQueueIndex < m_renderQueue.size()) {
        m_renderQueue[m_activeQueueIndex].state = 4;
        m_renderQueue[m_activeQueueIndex].progress = 0.0;
        m_renderQueue[m_activeQueueIndex].fps = 0.0;
        m_renderQueue[m_activeQueueIndex].statusText = QStringLiteral("已取消");
        m_activeQueueIndex = -1;
    }
    m_isExporting = false;
    m_exportProgress = 0.0;
    m_exportFps = 0.0;
    m_exportStatus = QStringLiteral("已取消");
    emit renderQueueChanged();
    emit exportProgressChanged();
}

void PanoController::removeQueueItem(int index) {
    if (index < 0 || index >= m_renderQueue.size()) return;
    if (index == m_activeQueueIndex) {
        cancelExport();
    } else if (index < m_activeQueueIndex) {
        --m_activeQueueIndex;
    }
    m_renderQueue.removeAt(index);
    emit renderQueueChanged();
}

void PanoController::clearFinishedQueue() {
    for (int i = m_renderQueue.size() - 1; i >= 0; --i) {
        if (m_renderQueue[i].state >= 2) {
            if (i < m_activeQueueIndex) {
                --m_activeQueueIndex;
            }
            m_renderQueue.removeAt(i);
        }
    }
    emit renderQueueChanged();
}

void PanoController::revealFile(const QString &path) const {
    if (path.isEmpty()) return;
#ifdef Q_OS_MACOS
    QProcess::startDetached(QStringLiteral("open"), {QStringLiteral("-R"), path});
#else
    QDesktopServices::openUrl(QUrl::fromLocalFile(QFileInfo(path).absolutePath()));
#endif
}

void PanoController::pushUndoState() {
    m_undoStack.append({m_yaw, m_pitch, m_roll, m_fov,
                        m_reframeTrackMode, m_imuFollowPitch,
                        m_imuFollowRoll, m_imuReverse, m_imuSmoothness, m_imuPitchSmoothness,
                        m_imuRollSmoothness, m_imuOffsetYaw, m_imuOffsetPitch, m_imuOffsetRoll,
                        m_subjectFramingMode, m_subjectSmoothness, m_subjectFollowPitch,
                        m_subjectAutoZoom, m_subjectOffsetYaw, m_subjectOffsetPitch, m_subjectBaseFov,
                        m_projectionPreset, m_trimIn, m_trimOut, m_keyframes});
    if (m_undoStack.size() > 40) {
        m_undoStack.removeFirst();
    }
    m_redoStack.clear();
    emit historyChanged();
}

void PanoController::pushStitchOptions() {
    if (!m_engine) return;
    PanoStitchOptionsC o{};
    o.stitch_mode = m_stitchMode;
    o.stabilize = m_stabilize ? 1 : 0;
    o.horizon_correct = m_horizonLock ? 1 : 0;
    o.achromatization = m_achromatization ? 1 : 0;
    o.inspect_mode = m_inspectMode;
    pano_wb_set_stitch_options(m_engine, &o);
}

void PanoController::applyImuTrackAtPlayhead() {
    if (!m_engine || !m_hasImuTrack) {
        return;
    }
    float baseYaw = 0.0f;
    float basePitch = 0.0f;
    float baseRoll = 0.0f;
    const uint8_t ok = pano_wb_eval_imu_track_frame_3axis(
        m_engine,
        m_frameIndex,
        static_cast<float>(m_imuSmoothness),
        static_cast<float>(m_imuPitchSmoothness),
        static_cast<float>(m_imuRollSmoothness),
        m_imuFollowPitch ? 1 : 0,
        m_imuFollowRoll ? 1 : 0,
        m_imuReverse ? 1 : 0,
        &baseYaw,
        &basePitch,
        &baseRoll);
    if (!ok) {
        return;
    }
    m_imuBaseYaw = wrapAngle180(static_cast<double>(baseYaw));
    m_imuBasePitch = wrapAngle180(static_cast<double>(basePitch));
    m_imuBaseRoll = wrapAngle180(static_cast<double>(baseRoll));
    m_yaw = wrapAngle180(m_imuBaseYaw + m_imuOffsetYaw);
    m_pitch = wrapAngle180(m_imuBasePitch + m_imuOffsetPitch);
    m_roll = wrapAngle180(m_imuBaseRoll + m_imuOffsetRoll);
    emit cameraChanged();
}

void PanoController::refreshImuFollowCurve() {
    m_followCurve.clear();
    if (!m_engine || !m_hasImuTrack) {
        return;
    }
    constexpr uint32_t kCurveSamples = 128;
    std::array<float, kCurveSamples> samples{};
    const uint32_t n = pano_wb_get_imu_track_curve(
        m_engine,
        static_cast<float>(m_imuSmoothness),
        static_cast<float>(m_imuOffsetYaw),
        m_imuReverse ? 1 : 0,
        samples.data(),
        kCurveSamples);
    m_followCurve.reserve(static_cast<int>(n));
    for (uint32_t i = 0; i < n; ++i) {
        m_followCurve.append(static_cast<double>(samples[i]));
    }
}

void PanoController::applySubjectTrackAtPlayhead() {
    if (!m_engine || !m_hasSubjectTrack) {
        return;
    }
    float baseYaw = 0.0f;
    float basePitch = 0.0f;
    float targetFov = static_cast<float>(m_subjectBaseFov);
    const uint8_t ok = pano_wb_eval_subject_track_subframe(
        m_engine,
        static_cast<double>(m_frameIndex),
        static_cast<float>(m_subjectSmoothness),
        static_cast<uint8_t>(m_subjectFramingMode),
        m_subjectFollowPitch ? 1 : 0,
        m_subjectAutoZoom ? 1 : 0,
        static_cast<float>(m_subjectBaseFov),
        static_cast<float>(viewportAspectRatio()),
        effectiveViewportMode(),
        eyezMode(),
        &baseYaw,
        &basePitch,
        &targetFov);
    if (!ok) {
        return;
    }
    m_subjectBaseYaw = wrapAngle180(static_cast<double>(baseYaw));
    m_subjectBasePitch = wrapAngle180(static_cast<double>(basePitch));
    m_yaw = wrapAngle180(m_subjectBaseYaw + m_subjectOffsetYaw);
    m_pitch = wrapAngle180(m_subjectBasePitch + m_subjectOffsetPitch);
    if (m_subjectAutoZoom) {
        m_fov = std::clamp(static_cast<double>(targetFov), 15.0, maxFov());
    }
    updateSubjectBoxProjection();
    emit cameraChanged();
}

void PanoController::refreshSubjectFollowCurve() {
    m_followCurve.clear();
    if (!m_engine || !m_hasSubjectTrack) {
        return;
    }
    constexpr uint32_t kCurveSamples = 128;
    std::array<float, kCurveSamples> samples{};
    const uint32_t n = pano_wb_get_subject_track_curve(
        m_engine,
        static_cast<float>(m_subjectSmoothness),
        static_cast<float>(m_subjectOffsetYaw),
        samples.data(),
        kCurveSamples);
    m_followCurve.reserve(static_cast<int>(n));
    for (uint32_t i = 0; i < n; ++i) {
        m_followCurve.append(static_cast<double>(samples[i]));
    }
}

void PanoController::updateSubjectBoxProjection() {
    if (m_reframeTrackMode != 2 || !m_hasSubjectTrack || !m_engine || !m_showSubjectBox || m_subjectSelectActive) {
        if (m_subjectBoxVisible) {
            m_subjectBoxVisible = false;
            emit subjectBoxChanged();
        }
        return;
    }
    PanoSubjectBoxC box{};
    const uint8_t ok = pano_wb_project_subject_box(
        m_engine,
        static_cast<double>(m_frameIndex),
        static_cast<float>(m_subjectSmoothness),
        static_cast<float>(m_yaw),
        static_cast<float>(m_pitch),
        static_cast<float>(m_roll),
        static_cast<float>(m_fov),
        static_cast<float>(viewportAspectRatio()),
        effectiveViewportMode(),
        static_cast<float>(eyez()),
        &box);
    const bool vis = (ok != 0 && box.visible != 0);
    const bool changed = (vis != m_subjectBoxVisible) ||
                         std::abs(m_subjectBoxX - box.x) > 1e-4 ||
                         std::abs(m_subjectBoxY - box.y) > 1e-4 ||
                         std::abs(m_subjectBoxW - box.width) > 1e-4 ||
                         std::abs(m_subjectBoxH - box.height) > 1e-4 ||
                         std::abs(m_subjectBoxConfidence - box.confidence) > 1e-3;
    m_subjectBoxVisible = vis;
    if (vis) {
        m_subjectBoxX = box.x;
        m_subjectBoxY = box.y;
        m_subjectBoxW = box.width;
        m_subjectBoxH = box.height;
        m_subjectBoxConfidence = box.confidence;
    }
    if (changed) {
        emit subjectBoxChanged();
    }
}

bool PanoController::evalKeyframesAtFramePos(
    double framePos,
    double &outYaw,
    double &outPitch,
    double &outRoll,
    double &outFov,
    double *outEyez) const {
    if (m_keyframes.size() < 2 || m_totalFrames <= 1) {
        return false;
    }
    const double pos = std::clamp(
        framePos / static_cast<double>(std::max<uint32_t>(1, m_totalFrames - 1)), 0.0, 1.0);
    const KeyframeData *a = &m_keyframes.first();
    const KeyframeData *b = &m_keyframes.last();
    if (pos <= a->pos) {
        b = a;
    } else if (pos >= b->pos) {
        a = b;
    } else {
        for (int i = 0; i < m_keyframes.size() - 1; ++i) {
            if (pos >= m_keyframes[i].pos && pos <= m_keyframes[i + 1].pos) {
                a = &m_keyframes[i];
                b = &m_keyframes[i + 1];
                break;
            }
        }
    }
    double t = (b->pos > a->pos + 1e-6) ? (pos - a->pos) / (b->pos - a->pos) : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    if (a->easing == 0) {
        t = 0.5 * (1.0 - std::cos(3.14159265359 * t)); // Matches ReframeInterpolation::Smooth
    } else if (a->easing == 2) {
        t = 1.0 - std::pow(1.0 - t, 3.0);
    }

    const double dy = shortestDeltaDeg(a->yaw, b->yaw);
    const double dp = shortestDeltaDeg(a->pitch, b->pitch);
    const double dr = shortestDeltaDeg(a->roll, b->roll);

    outYaw = wrapAngle180(a->yaw + dy * t);
    outPitch = wrapAngle180(a->pitch + dp * t);
    outRoll = wrapAngle180(a->roll + dr * t);
    outFov = a->fov + (b->fov - a->fov) * t;
    if (outEyez) {
        const double aspect = reframeAspectRatio();
        const bool autoA = (a->projectionPreset == 0 || a->projectionPreset == 2);
        const bool autoB = (b->projectionPreset == 0 || b->projectionPreset == 2);
        const bool linA = (a->projectionPreset == 1);
        const bool linB = (b->projectionPreset == 1);
        if (autoA && autoB) {
            *outEyez = optimalEyez(outFov, aspect);
        } else if (linA && linB) {
            *outEyez = optimalLinearEyez(outFov, aspect);
        } else {
            const double ezA = presetEyez(a->projectionPreset, a->fov, aspect);
            const double ezB = presetEyez(b->projectionPreset, b->fov, aspect);
            *outEyez = std::clamp(ezA + (ezB - ezA) * t, 0.0, 1.0);
        }
    }
    return true;
}

void PanoController::interpolateAtPlayhead() {
    if (m_reframeTrackMode == 1 && m_hasImuTrack) {
        applyImuTrackAtPlayhead();
        return;
    }
    if (m_reframeTrackMode == 2 && m_hasSubjectTrack) {
        applySubjectTrackAtPlayhead();
        return;
    }
    if (m_keyframes.size() < 2) {
        m_interpEyez = -1.0;
        return;
    }
    const double framePos = m_playheadPos * static_cast<double>(std::max<uint32_t>(1, m_totalFrames - 1));
    double nextYaw = m_yaw, nextPitch = m_pitch, nextRoll = m_roll, nextFov = m_fov;
    double nextEyez = eyez();
    if (!evalKeyframesAtFramePos(framePos, nextYaw, nextPitch, nextRoll, nextFov, &nextEyez)) {
        return;
    }
    const int prevMode = effectiveViewportMode();
    m_yaw = nextYaw;
    m_pitch = nextPitch;
    m_roll = nextRoll;
    m_fov = nextFov;
    m_interpEyez = nextEyez;

    const KeyframeData *a = &m_keyframes.first();
    const KeyframeData *b = &m_keyframes.last();
    if (m_playheadPos <= a->pos) {
        b = a;
    } else if (m_playheadPos >= b->pos) {
        a = b;
    } else {
        for (int i = 0; i < m_keyframes.size() - 1; ++i) {
            if (m_playheadPos >= m_keyframes[i].pos && m_playheadPos <= m_keyframes[i + 1].pos) {
                a = &m_keyframes[i];
                b = &m_keyframes[i + 1];
                break;
            }
        }
    }
    const double t = (b->pos > a->pos + 1e-6)
                         ? std::clamp((m_playheadPos - a->pos) / (b->pos - a->pos), 0.0, 1.0)
                         : 0.0;
    const int nextPreset = (t < 0.5) ? a->projectionPreset : b->projectionPreset;
    const bool presetChanged = (nextPreset != m_projectionPreset);
    m_projectionPreset = nextPreset;
    emit cameraChanged();
    if (presetChanged || effectiveViewportMode() != prevMode) {
        emit viewportModeChanged();
    }
}

void PanoController::syncActiveKeyframe() {
    int found = -1;
    for (int i = 0; i < m_keyframes.size(); ++i) {
        if (std::abs(m_keyframes[i].pos - m_playheadPos) < 0.014) {
            found = i;
            break;
        }
    }
    if (found != m_activeKfIndex) {
        m_activeKfIndex = found;
        if (found >= 0) {
            m_easingMode = m_keyframes[found].easing;
        }
        emit keyframeSelectionChanged();
        emit keyframesChanged();
    }
}

void PanoController::updateActiveKeyframeFromCamera() {
    if (m_activeKfIndex >= 0 && m_activeKfIndex < m_keyframes.size()) {
        auto &k = m_keyframes[m_activeKfIndex];
        k.yaw = m_yaw;
        k.pitch = m_pitch;
        k.roll = m_roll;
        k.fov = m_fov;
        k.projectionPreset = m_projectionPreset;
        k.curveY = computeCurveY(m_yaw, m_fov);
        emit keyframesChanged();
    } else if (m_autoKeyframe && !m_keyframes.isEmpty()) {
        const int prevMode = effectiveViewportMode();
        KeyframeData kf;
        kf.pos = m_playheadPos;
        kf.yaw = m_yaw;
        kf.pitch = m_pitch;
        kf.roll = m_roll;
        kf.fov = m_fov;
        kf.projectionPreset = m_projectionPreset;
        kf.easing = m_easingMode;
        kf.curveY = computeCurveY(m_yaw, m_fov);
        m_keyframes.append(kf);
        sortKeyframes();
        syncActiveKeyframe();
        emit keyframesChanged();
        if (effectiveViewportMode() != prevMode) {
            emit viewportModeChanged();
        }
    }
}

void PanoController::sortKeyframes() {
    std::sort(m_keyframes.begin(), m_keyframes.end(),
              [](const KeyframeData &a, const KeyframeData &b) { return a.pos < b.pos; });
}
