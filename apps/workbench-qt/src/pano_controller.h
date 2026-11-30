// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QList>
#include <QObject>
#include <QString>
#include <QUrl>
#include <QVariantList>
#include <QVariantMap>
#include <QVector>
#include <QtQml/qqmlregistration.h>

#include <atomic>
#include <cmath>
#include <cstdint>

#include "pano_ffi.h"

class ThumbnailProvider;

struct KeyframeData {
    double pos = 0.0; // 0.0 .. 1.0 timeline normalized
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    double fov = 86.0;
    int projectionPreset = 0; // 0=广角, 1=线性, 2=超广, 3=小行星
    int easing = 0;           // 0=smooth, 1=linear, 2=snap
    double curveY = 0.5;
};

struct ClipEditState {
    double playheadPos = 0.0;
    double trimIn = 0.0;
    double trimOut = 1.0;
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    double fov = 86.0;
    int reframeTrackMode = 0; // 0=关键帧, 1=移动跟随(IMU), 2=主体跟踪
    bool imuFollowPitch = false;
    bool imuFollowRoll = false;
    bool imuReverse = false;
    int imuSmoothness = 60;
    int imuPitchSmoothness = 80;
    int imuRollSmoothness = 85;
    double imuOffsetYaw = 0.0;
    double imuOffsetPitch = 0.0;
    double imuOffsetRoll = 0.0;
    int subjectFramingMode = 0; // 0=居中, 1=左三分, 2=右三分
    int subjectSmoothness = 55;
    bool subjectFollowPitch = true;
    bool subjectAutoZoom = false;
    bool showSubjectBox = true;
    double subjectOffsetYaw = 0.0;
    double subjectOffsetPitch = 0.0;
    double subjectBaseFov = 86.0;
    int projectionPreset = 0;
    int aspectIndex = 0; // 0=16:9, 1=9:16, 2=1:1, 3=360°
    int easingMode = 0;
    int stitchMode = 2; // 0=光流, 1=AI光流, 2=高精度, 3=智能增强
    bool stabilize = true;
    bool horizonLock = true;
    bool achromatization = true;
    bool gopSkip = true;
    bool dlogLut = false;
    int colorOutput = 0;
    double exposure = 0.0;
    double contrast = 0.0;
    double saturation = 0.0;
    int temperature = 5200;
    QVector<KeyframeData> keyframes;
};

struct ClipEntry {
    bool avata = false;
    bool softwareSdr = false;
    QString id;
    QString name;
    QString path;
    QString canonicalPath;
    QString formatBadge;
    QString productName;
    QString dimensions;
    QString colorSpace;
    QString bitDepth;
    double fps = 30.0;
    double durationSecs = 0.0;
    int totalFrames = 0;
    int imuSamples = 0;
    bool hasCalibration = false;
    bool hasImuTrack = false;
    bool hasThumb = false;
    double defaultYaw = 0.0;
    double defaultPitch = 0.0;
    QVariantList imuCurve;
    ClipEditState edit;
};

struct RenderJob {
    QString name;
    QString inputPath;
    QString outputPath;
    QString spec;
    uint32_t outputWidth = 3840;
    uint32_t outputHeight = 2160;
    uint32_t bitrateBps = 80000000;
    uint32_t maxFrames = 0;
    int stitchMode = 2;
    bool stabilize = true;
    bool horizonLock = true;
    bool achromatization = true;
    bool reframe = true;
    float reframeYawDeg = 0.0f;
    float reframePitchDeg = 0.0f;
    float reframeRollDeg = 0.0f;
    float reframeFovDeg = 86.0f;
    uint32_t reframeProjection = 3; // 0=perspective, 1=equidistant, 2=stereographic, 3=natural, 4=linear
    QString reframeKeyframes;
    bool gopSkip = true;
    uint8_t logRecovery = 0;
    PanoColorGrade grade{};
    int colorOutput = 0;
    int denoise = 0; // 0=关闭, 1=轻度, 2=标准
    QString encoderPolicy = QStringLiteral("speed");

    // 0=等待, 1=导出中, 2=已完成, 3=失败, 4=已取消
    int state = 0;
    double progress = 0.0;
    double fps = 0.0;
    QString statusText = QStringLiteral("等待");
    QString detailText;
};

struct UndoSnapshot {
    double yaw, pitch, roll, fov;
    int reframeTrackMode;
    bool imuFollowPitch;
    bool imuFollowRoll;
    bool imuReverse;
    int imuSmoothness;
    int imuPitchSmoothness;
    int imuRollSmoothness;
    double imuOffsetYaw, imuOffsetPitch, imuOffsetRoll;
    int subjectFramingMode;
    int subjectSmoothness;
    bool subjectFollowPitch;
    bool subjectAutoZoom;
    double subjectOffsetYaw, subjectOffsetPitch;
    double subjectBaseFov;
    int projectionPreset;
    double trimIn, trimOut;
    QVector<KeyframeData> keyframes;
};

class PanoController : public QObject {
    Q_OBJECT
    QML_ELEMENT

    // Clip & Playback
    Q_PROPERTY(QVariantList clips READ clips NOTIFY clipsChanged)
    Q_PROPERTY(bool hasClips READ hasClips NOTIFY clipsChanged)
    Q_PROPERTY(int currentClipIndex READ currentClipIndex NOTIFY currentClipChanged)
    Q_PROPERTY(QString currentClipName READ currentClipName NOTIFY currentClipChanged)
    Q_PROPERTY(QString currentClipSpecs READ currentClipSpecs NOTIFY currentClipChanged)
    Q_PROPERTY(QString currentProductName READ currentProductName NOTIFY currentClipChanged)
    Q_PROPERTY(QString currentDimensions READ currentDimensions NOTIFY currentClipChanged)
    Q_PROPERTY(QString currentImuSummary READ currentImuSummary NOTIFY currentClipChanged)
    Q_PROPERTY(QString currentCalibrationText READ currentCalibrationText NOTIFY currentClipChanged)
    Q_PROPERTY(QVariantList imuCurve READ imuCurve NOTIFY currentClipChanged)

    Q_PROPERTY(double playheadPos READ playheadPos WRITE setPlayheadPos NOTIFY playheadChanged)
    Q_PROPERTY(QString currentTimecode READ currentTimecode NOTIFY playheadChanged)
    Q_PROPERTY(QString totalTimecode READ totalTimecode NOTIFY currentClipChanged)
    Q_PROPERTY(double durationSecs READ durationSecs NOTIFY currentClipChanged)
    Q_PROPERTY(bool isPlaying READ isPlaying NOTIFY playbackStateChanged)
    Q_PROPERTY(bool isLoading READ isLoading NOTIFY playbackStateChanged)
    Q_PROPERTY(bool hasFrame READ hasFrame NOTIFY frameUpdated)
    Q_PROPERTY(QString gpuBackendName READ gpuBackendName CONSTANT)
    Q_PROPERTY(quint64 frameGeneration READ frameGeneration NOTIFY frameUpdated)
    Q_PROPERTY(QString lastError READ lastError NOTIFY errorChanged)

    // Resources
    Q_PROPERTY(QString resourceRoot READ resourceRoot NOTIFY resourcesChanged)
    Q_PROPERTY(bool resourcesValid READ resourcesValid NOTIFY resourcesChanged)

    // Camera & Reframing
    Q_PROPERTY(double yaw READ yaw WRITE setYaw NOTIFY cameraChanged)
    Q_PROPERTY(double pitch READ pitch WRITE setPitch NOTIFY cameraChanged)
    Q_PROPERTY(double roll READ roll WRITE setRoll NOTIFY cameraChanged)
    Q_PROPERTY(double fov READ fov WRITE setFov NOTIFY cameraChanged)
    Q_PROPERTY(double eyez READ eyez NOTIFY cameraChanged)
    Q_PROPERTY(double maxFov READ maxFov NOTIFY viewportModeChanged)
    Q_PROPERTY(double defaultYaw READ defaultYaw NOTIFY currentClipChanged)
    Q_PROPERTY(double defaultPitch READ defaultPitch NOTIFY currentClipChanged)
    Q_PROPERTY(double refYaw READ refYaw NOTIFY cameraChanged)
    Q_PROPERTY(double refPitch READ refPitch NOTIFY cameraChanged)
    Q_PROPERTY(double refRoll READ refRoll NOTIFY cameraChanged)
    Q_PROPERTY(int reframeTrackMode READ reframeTrackMode WRITE setReframeTrackMode NOTIFY reframeTrackChanged)
    Q_PROPERTY(bool imuFollowPitch READ imuFollowPitch WRITE setImuFollowPitch NOTIFY reframeTrackChanged)
    Q_PROPERTY(bool imuFollowRoll READ imuFollowRoll WRITE setImuFollowRoll NOTIFY reframeTrackChanged)
    Q_PROPERTY(bool imuReverse READ imuReverse WRITE setImuReverse NOTIFY reframeTrackChanged)
    Q_PROPERTY(int imuSmoothness READ imuSmoothness WRITE setImuSmoothness NOTIFY reframeTrackChanged)
    Q_PROPERTY(int imuYawSmoothness READ imuYawSmoothness WRITE setImuYawSmoothness NOTIFY reframeTrackChanged)
    Q_PROPERTY(int imuPitchSmoothness READ imuPitchSmoothness WRITE setImuPitchSmoothness NOTIFY reframeTrackChanged)
    Q_PROPERTY(int imuRollSmoothness READ imuRollSmoothness WRITE setImuRollSmoothness NOTIFY reframeTrackChanged)
    Q_PROPERTY(int imuPreset READ imuPreset NOTIFY reframeTrackChanged)
    Q_PROPERTY(bool hasImuTrack READ hasImuTrack NOTIFY currentClipChanged)
    Q_PROPERTY(bool hasImuOffset READ hasImuOffset NOTIFY reframeTrackChanged)
    Q_PROPERTY(QString imuFollowStatusText READ imuFollowStatusText NOTIFY reframeTrackChanged)
    Q_PROPERTY(QVariantList followCurve READ followCurve NOTIFY reframeTrackChanged)

    // Subject Bounding-Box Tracking & Follow Composition (+ CoreML 80-Class Detection & Re-ID)
    Q_PROPERTY(bool hasCoreMlTracking READ hasCoreMlTracking NOTIFY resourcesChanged)
    Q_PROPERTY(QVariantList detectedSubjects READ detectedSubjects NOTIFY detectedSubjectsChanged)
    Q_PROPERTY(QString subjectTargetLabel READ subjectTargetLabel NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool subjectUsedCoreMl READ subjectUsedCoreMl NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool subjectSelectActive READ subjectSelectActive NOTIFY subjectTrackChanged)
    Q_PROPERTY(int subjectTrackStatus READ subjectTrackStatus NOTIFY subjectTrackChanged)
    Q_PROPERTY(double subjectTrackProgress READ subjectTrackProgress NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool hasSubjectTrack READ hasSubjectTrack NOTIFY subjectTrackChanged)
    Q_PROPERTY(int subjectFramingMode READ subjectFramingMode WRITE setSubjectFramingMode NOTIFY subjectTrackChanged)
    Q_PROPERTY(int subjectSmoothness READ subjectSmoothness WRITE setSubjectSmoothness NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool subjectFollowPitch READ subjectFollowPitch WRITE setSubjectFollowPitch NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool subjectAutoZoom READ subjectAutoZoom WRITE setSubjectAutoZoom NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool showSubjectBox READ showSubjectBox WRITE setShowSubjectBox NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool hasSubjectOffset READ hasSubjectOffset NOTIFY subjectTrackChanged)
    Q_PROPERTY(QString subjectStatusText READ subjectStatusText NOTIFY subjectTrackChanged)
    Q_PROPERTY(double subjectAnchorPos READ subjectAnchorPos NOTIFY subjectTrackChanged)
    Q_PROPERTY(bool subjectBoxVisible READ subjectBoxVisible NOTIFY subjectBoxChanged)
    Q_PROPERTY(double subjectBoxX READ subjectBoxX NOTIFY subjectBoxChanged)
    Q_PROPERTY(double subjectBoxY READ subjectBoxY NOTIFY subjectBoxChanged)
    Q_PROPERTY(double subjectBoxW READ subjectBoxW NOTIFY subjectBoxChanged)
    Q_PROPERTY(double subjectBoxH READ subjectBoxH NOTIFY subjectBoxChanged)
    Q_PROPERTY(double subjectBoxConfidence READ subjectBoxConfidence NOTIFY subjectBoxChanged)

    Q_PROPERTY(int projectionPreset READ projectionPreset WRITE setProjectionPreset NOTIFY cameraChanged)
    Q_PROPERTY(int aspectIndex READ aspectIndex WRITE setAspectIndex NOTIFY viewOptionsChanged)
    Q_PROPERTY(int easingMode READ easingMode WRITE setEasingMode NOTIFY keyframeSelectionChanged)

    // View overlays & A/B Compare
    Q_PROPERTY(bool showGrid READ showGrid WRITE setShowGrid NOTIFY viewOptionsChanged)
    Q_PROPERTY(bool showMinimap READ showMinimap WRITE setShowMinimap NOTIFY viewOptionsChanged)
    Q_PROPERTY(bool abCompare READ abCompare WRITE setAbCompare NOTIFY viewOptionsChanged)
    Q_PROPERTY(double abSplit READ abSplit WRITE setAbSplit NOTIFY viewOptionsChanged)
    Q_PROPERTY(bool autoKeyframe READ autoKeyframe WRITE setAutoKeyframe NOTIFY viewOptionsChanged)

    // Stitch & Diagnostics
    Q_PROPERTY(bool smartStitchAvailable READ smartStitchAvailable CONSTANT)
    Q_PROPERTY(int stitchMode READ stitchMode WRITE setStitchMode NOTIFY stitchOptionsChanged)
    Q_PROPERTY(bool stabilize READ stabilize WRITE setStabilize NOTIFY stitchOptionsChanged)
    Q_PROPERTY(bool horizonLock READ horizonLock WRITE setHorizonLock NOTIFY stitchOptionsChanged)
    Q_PROPERTY(bool achromatization READ achromatization WRITE setAchromatization NOTIFY stitchOptionsChanged)
    Q_PROPERTY(bool gopSkip READ gopSkip WRITE setGopSkip NOTIFY stitchOptionsChanged)
    Q_PROPERTY(int inspectMode READ inspectMode WRITE setInspectMode NOTIFY stitchOptionsChanged)

    // Color Grading & Real Histogram
    Q_PROPERTY(bool dlogLut READ dlogLut WRITE setDlogLut NOTIFY colorChanged)
    Q_PROPERTY(double exposure READ exposure WRITE setExposure NOTIFY colorChanged)
    Q_PROPERTY(double contrast READ contrast WRITE setContrast NOTIFY colorChanged)
    Q_PROPERTY(double saturation READ saturation WRITE setSaturation NOTIFY colorChanged)
    Q_PROPERTY(int temperature READ temperature WRITE setTemperature NOTIFY colorChanged)
    Q_PROPERTY(QVariantList histR READ histR NOTIFY histogramChanged)
    Q_PROPERTY(QVariantList histG READ histG NOTIFY histogramChanged)
    Q_PROPERTY(QVariantList histB READ histB NOTIFY histogramChanged)

    // Timeline Trim & Keyframes
    Q_PROPERTY(double trimIn READ trimIn WRITE setTrimIn NOTIFY trimChanged)
    Q_PROPERTY(double trimOut READ trimOut WRITE setTrimOut NOTIFY trimChanged)
    Q_PROPERTY(double trimmedDurationSecs READ trimmedDurationSecs NOTIFY trimChanged)
    Q_PROPERTY(QString trimRangeText READ trimRangeText NOTIFY trimChanged)
    Q_PROPERTY(QVariantList keyframes READ keyframesVariant NOTIFY keyframesChanged)
    Q_PROPERTY(bool onKeyframe READ onKeyframe NOTIFY keyframeSelectionChanged)
    Q_PROPERTY(int activeKeyframeIndex READ activeKeyframeIndex NOTIFY keyframeSelectionChanged)
    Q_PROPERTY(bool canUndo READ canUndo NOTIFY historyChanged)
    Q_PROPERTY(bool canRedo READ canRedo NOTIFY historyChanged)

    // Export & Real Queue
    Q_PROPERTY(int exportType READ exportType WRITE setExportType NOTIFY exportConfigChanged)
    Q_PROPERTY(int exportRes READ exportRes WRITE setExportRes NOTIFY exportConfigChanged)
    Q_PROPERTY(int encoderPolicy READ encoderPolicy WRITE setEncoderPolicy NOTIFY exportConfigChanged)
    Q_PROPERTY(bool exportDenoiseChecked READ exportDenoiseChecked WRITE setExportDenoiseChecked NOTIFY exportConfigChanged)
    Q_PROPERTY(int exportDenoiseType READ exportDenoiseType WRITE setExportDenoiseType NOTIFY exportConfigChanged)
    Q_PROPERTY(int exportDenoise READ exportDenoise WRITE setExportDenoise NOTIFY exportConfigChanged)
    Q_PROPERTY(int exportBitrateMbps READ exportBitrateMbps WRITE setExportBitrateMbps NOTIFY exportConfigChanged)
    Q_PROPERTY(QString exportOutputDimText READ exportOutputDimText NOTIFY exportConfigChanged)
    Q_PROPERTY(int estimatedSizeMb READ estimatedSizeMb NOTIFY exportConfigChanged)
    Q_PROPERTY(bool isExporting READ isExporting NOTIFY exportProgressChanged)
    Q_PROPERTY(double exportProgress READ exportProgress NOTIFY exportProgressChanged)
    Q_PROPERTY(double exportFps READ exportFps NOTIFY exportProgressChanged)
    Q_PROPERTY(QString exportStatus READ exportStatus NOTIFY exportProgressChanged)
    Q_PROPERTY(QString exportDetail READ exportDetail NOTIFY exportProgressChanged)
    Q_PROPERTY(QString lastExportedPath READ lastExportedPath NOTIFY exportProgressChanged)
    Q_PROPERTY(QVariantList renderQueue READ renderQueue NOTIFY renderQueueChanged)
    Q_PROPERTY(int queueCount READ queueCount NOTIFY renderQueueChanged)

    // Effective shader render mode for main PanoViewportItem
    Q_PROPERTY(int effectiveViewportMode READ effectiveViewportMode NOTIFY viewportModeChanged)

public:
    explicit PanoController(QObject *parent = nullptr);
    ~PanoController() override;

    void setThumbnailProvider(ThumbnailProvider *provider) { m_thumbProvider = provider; }
    PanoWorkbench *engineHandle() const { return m_engine; }

    // Property getters
    QVariantList clips() const;
    bool hasClips() const { return !m_clips.isEmpty(); }
    int currentClipIndex() const { return m_currentClip; }
    QString currentClipName() const;
    int previewRecovery(bool recoverLog) const;
    bool currentAvata() const;
    Q_PROPERTY(int colorOutput READ colorOutput WRITE setColorOutput NOTIFY colorChanged)
    int colorOutput() const { return m_colorOutput; }
    void setColorOutput(int mode);
    Q_INVOKABLE void reportHdrPreviewError() { setError(QStringLiteral("智能 HDR 预览需要 Rec.709 输入、完整的 HDR 模型和 Apple Silicon Metal 设备。")); }
    QString currentClipSpecs() const;
    QString currentProductName() const;
    QString currentDimensions() const;
    QString currentImuSummary() const;
    QString currentCalibrationText() const;
    QVariantList imuCurve() const;

    double playheadPos() const { return m_playheadPos; }
    QString currentTimecode() const;
    QString totalTimecode() const;
    double durationSecs() const;
    bool isPlaying() const { return m_isPlaying; }
    bool isLoading() const { return m_isLoading; }
    bool hasFrame() const { return m_frameGen > 0; }
    QString gpuBackendName() const;
    quint64 frameGeneration() const { return m_frameGen; }
    QString lastError() const { return m_lastError; }

    QString resourceRoot() const { return m_resourceRoot; }
    bool resourcesValid() const { return m_resourcesValid; }

    double yaw() const { return m_yaw; }
    double pitch() const { return m_pitch; }
    double roll() const { return m_roll; }
    double fov() const { return m_fov; }
    double eyez() const;
    double effectiveEyezForFov(double fovDeg) const;
    float eyezMode() const;
    double maxFov() const;
    double defaultYaw() const;
    double defaultPitch() const;
    double refYaw() const {
        if (m_reframeTrackMode == 1 && m_hasImuTrack) return m_imuBaseYaw;
        if (m_reframeTrackMode == 2 && m_hasSubjectTrack) return m_subjectBaseYaw;
        return defaultYaw();
    }
    double refPitch() const {
        if (m_reframeTrackMode == 1 && m_hasImuTrack) return m_imuBasePitch;
        if (m_reframeTrackMode == 2 && m_hasSubjectTrack) return m_subjectBasePitch;
        return defaultPitch();
    }
    double refRoll() const {
        if (m_reframeTrackMode == 1 && m_hasImuTrack) return m_imuBaseRoll;
        return 0.0;
    }
    int reframeTrackMode() const { return m_reframeTrackMode; }
    bool imuFollowPitch() const { return m_imuFollowPitch; }
    bool imuFollowRoll() const { return m_imuFollowRoll; }
    bool imuReverse() const { return m_imuReverse; }
    int imuSmoothness() const { return m_imuSmoothness; }
    int imuYawSmoothness() const { return m_imuSmoothness; }
    int imuPitchSmoothness() const { return m_imuPitchSmoothness; }
    int imuRollSmoothness() const { return m_imuRollSmoothness; }
    int imuPreset() const;
    bool hasImuTrack() const { return m_hasImuTrack; }
    bool hasImuOffset() const {
        return std::abs(m_imuOffsetYaw) > 0.5 || std::abs(m_imuOffsetPitch) > 0.5 ||
               std::abs(m_imuOffsetRoll) > 0.5;
    }
    double imuOffsetYaw() const { return m_imuOffsetYaw; }
    double imuOffsetPitch() const { return m_imuOffsetPitch; }
    double imuOffsetRoll() const { return m_imuOffsetRoll; }
    uint64_t velocityTrackRev() const { return m_velocityTrackRev; }
    QString imuFollowStatusText() const;
    QVariantList followCurve() const { return m_followCurve; }

    bool hasCoreMlTracking() const { return m_hasCoreMlTracking; }
    QVariantList detectedSubjects() const { return m_detectedSubjects; }
    QString subjectTargetLabel() const { return m_subjectTargetLabel; }
    bool subjectUsedCoreMl() const { return m_subjectUsedCoreMl; }
    bool subjectSelectActive() const { return m_subjectSelectActive; }
    int subjectTrackStatus() const { return static_cast<int>(m_subjectStatus); }
    double subjectTrackProgress() const { return static_cast<double>(m_subjectProgress); }
    bool hasSubjectTrack() const { return m_hasSubjectTrack; }
    int subjectFramingMode() const { return m_subjectFramingMode; }
    int subjectSmoothness() const { return m_subjectSmoothness; }
    bool subjectFollowPitch() const { return m_subjectFollowPitch; }
    bool subjectAutoZoom() const { return m_subjectAutoZoom; }
    bool showSubjectBox() const { return m_showSubjectBox; }
    bool hasSubjectOffset() const {
        return std::abs(m_subjectOffsetYaw) > 0.5 || std::abs(m_subjectOffsetPitch) > 0.5;
    }
    double subjectOffsetYaw() const { return m_subjectOffsetYaw; }
    double subjectOffsetPitch() const { return m_subjectOffsetPitch; }
    double subjectBaseFov() const { return m_subjectBaseFov; }
    QString subjectStatusText() const;
    double subjectAnchorPos() const;
    bool subjectBoxVisible() const { return m_subjectBoxVisible; }
    double subjectBoxX() const { return m_subjectBoxX; }
    double subjectBoxY() const { return m_subjectBoxY; }
    double subjectBoxW() const { return m_subjectBoxW; }
    double subjectBoxH() const { return m_subjectBoxH; }
    double subjectBoxConfidence() const { return m_subjectBoxConfidence; }

    int projectionPreset() const { return m_projectionPreset; }
    int aspectIndex() const { return m_aspectIndex; }
    int easingMode() const { return m_easingMode; }

    bool showGrid() const { return m_showGrid; }
    bool showMinimap() const { return m_showMinimap; }
    bool abCompare() const { return m_abCompare; }
    double abSplit() const { return m_abSplit; }
    bool autoKeyframe() const { return m_autoKeyframe; }

    static bool smartStitchAvailable() {
#if defined(Q_OS_MACOS) && defined(Q_PROCESSOR_ARM_64)
        return true;
#else
        return false;
#endif
    }
    int stitchMode() const { return m_stitchMode; }
    bool stabilize() const { return m_stabilize; }
    bool horizonLock() const { return m_horizonLock; }
    bool achromatization() const { return m_achromatization; }
    bool gopSkip() const { return m_gopSkip; }
    int inspectMode() const { return m_inspectMode; }

    bool dlogLut() const { return m_dlogLut; }
    double exposure() const { return m_exposure; }
    double contrast() const { return m_contrast; }
    double saturation() const { return m_saturation; }
    int temperature() const { return m_temperature; }
    QVariantList histR() const { return m_histR; }
    QVariantList histG() const { return m_histG; }
    QVariantList histB() const { return m_histB; }

    double trimIn() const { return m_trimIn; }
    double trimOut() const { return m_trimOut; }
    double trimmedDurationSecs() const;
    QString trimRangeText() const;
    QVariantList keyframesVariant() const;
    bool hasAnimatedKeyframes() const { return m_reframeTrackMode == 0 && m_keyframes.size() >= 2; }
    bool evalKeyframesAtFramePos(
        double framePos,
        double &outYaw,
        double &outPitch,
        double &outRoll,
        double &outFov,
        double *outEyez = nullptr) const;
    bool onKeyframe() const { return m_activeKfIndex >= 0; }
    int activeKeyframeIndex() const { return m_activeKfIndex; }
    bool canUndo() const { return !m_undoStack.isEmpty(); }
    bool canRedo() const { return !m_redoStack.isEmpty(); }

    int exportType() const { return m_exportType; }
    int exportRes() const { return m_exportRes; }
    int encoderPolicy() const { return m_encoderPolicy; }
    bool exportDenoiseChecked() const { return (m_exportType == 1) ? m_panoDenoiseChecked : m_flatDenoiseChecked; }
    int exportDenoiseType() const { return (m_exportType == 1) ? m_panoDenoiseType : m_flatDenoiseType; }
    int exportDenoise() const { return exportDenoiseChecked() ? (exportDenoiseType() + 1) : 0; }
    int exportBitrateMbps() const { return m_exportBitrateMbps; }
    QString exportOutputDimText() const;
    int estimatedSizeMb() const;
    bool isExporting() const { return m_isExporting; }
    double exportProgress() const { return m_exportProgress; }
    double exportFps() const { return m_exportFps; }
    QString exportStatus() const { return m_exportStatus; }
    QString exportDetail() const { return m_exportDetail; }
    QString lastExportedPath() const { return m_lastExportedPath; }
    QVariantList renderQueue() const;
    int queueCount() const { return m_renderQueue.size(); }

    int effectiveViewportMode() const;
    double viewportAspectRatio() const;
    double reframeAspectRatio() const;

    // Property setters
    void setPlayheadPos(double pos);
    void setYaw(double v);
    void setPitch(double v);
    void setRoll(double v);
    void setFov(double v);
    void setReframeTrackMode(int mode);
    void setImuFollowPitch(bool v);
    void setImuFollowRoll(bool v);
    void setImuReverse(bool v);
    void setImuSmoothness(int v);
    void setImuYawSmoothness(int v);
    void setImuPitchSmoothness(int v);
    void setImuRollSmoothness(int v);
    void setSubjectFramingMode(int mode);
    void setSubjectSmoothness(int v);
    void setSubjectFollowPitch(bool v);
    void setSubjectAutoZoom(bool v);
    void setShowSubjectBox(bool v);
    void setProjectionPreset(int preset);
    void setAspectIndex(int idx);
    void setEasingMode(int mode);
    void setShowGrid(bool v);
    void setShowMinimap(bool v);
    void setAbCompare(bool v);
    void setAbSplit(double v);
    void setAutoKeyframe(bool v);
    void setStitchMode(int mode);
    void setStabilize(bool v);
    void setHorizonLock(bool v);
    void setAchromatization(bool v);
    void setGopSkip(bool v);
    void setInspectMode(int mode);
    void setDlogLut(bool v);
    void setExposure(double v);
    void setContrast(double v);
    void setSaturation(double v);
    void setTemperature(int v);
    void setTrimIn(double v);
    void setTrimOut(double v);
    void setExportType(int v);
    void setExportRes(int v);
    void setEncoderPolicy(int v);
    void setExportDenoiseChecked(bool checked);
    void setExportDenoiseType(int type);
    void setExportDenoise(int v);
    void setExportBitrateMbps(int v);

    // Invokable actions for QML
    Q_INVOKABLE void selectClip(int index);
    Q_INVOKABLE void removeClip(int index);
    Q_INVOKABLE bool importFileUrl(const QUrl &fileUrl);
    Q_INVOKABLE int importFileUrls(const QList<QUrl> &fileUrls);
    Q_INVOKABLE void setResourceRootUrl(const QUrl &folderUrl);
    Q_INVOKABLE void clearError();

    Q_INVOKABLE void togglePlay();
    Q_INVOKABLE void stepFrame(int delta);
    Q_INVOKABLE void scrubTo(double normalizedPos);
    Q_INVOKABLE void orbitBy(double deltaYaw, double deltaPitch);
    Q_INVOKABLE void zoomFovBy(double deltaFov);
    Q_INVOKABLE void jumpFromMinimap(double u, double v);
    Q_INVOKABLE void recenterCamera();
    Q_INVOKABLE void resetReframe();
    Q_INVOKABLE void resetImuOffset();
    Q_INVOKABLE void applyImuPreset(int preset);
    Q_INVOKABLE void bakeImuTrackToKeyframes();
    Q_INVOKABLE void startSubjectSelection();
    Q_INVOKABLE void cancelSubjectSelection();
    Q_INVOKABLE void detectViewportSubjects(double viewAspect = 0.0);
    Q_INVOKABLE void selectDetectedSubject(int index, double viewAspect = 0.0);
    Q_INVOKABLE void startSubjectTracking(
        double u0, double v0, double u1, double v1, double viewAspect, int targetClassId = -1);
    Q_INVOKABLE void stopSubjectTracking();
    Q_INVOKABLE void clearSubjectTrack();
    Q_INVOKABLE void resetSubjectOffset();
    Q_INVOKABLE void bakeSubjectTrackToKeyframes();
    Q_INVOKABLE void resetColor();

    Q_INVOKABLE void toggleKeyframeAtPlayhead();
    Q_INVOKABLE void jumpPrevKeyframe();
    Q_INVOKABLE void jumpNextKeyframe();
    Q_INVOKABLE void selectKeyframe(int index);
    Q_INVOKABLE void moveKeyframe(int index, double normalizedPos);
    Q_INVOKABLE void undo();
    Q_INVOKABLE void redo();

    Q_INVOKABLE QUrl suggestedExportFolder() const;
    Q_INVOKABLE QString suggestedExportName() const;
    Q_INVOKABLE QUrl suggestedExportFileUrl() const;
    Q_INVOKABLE void enqueueCurrentClip();
    Q_INVOKABLE void startExportToUrl(const QUrl &outputUrl);
    Q_INVOKABLE void cancelExport();
    Q_INVOKABLE void removeQueueItem(int index);
    Q_INVOKABLE void clearFinishedQueue();
    Q_INVOKABLE void revealFile(const QString &path) const;

signals:
    void clipsChanged();
    void currentClipChanged();
    void playheadChanged();
    void playbackStateChanged();
    void frameUpdated();
    void errorChanged();
    void resourcesChanged();
    void cameraChanged();
    void reframeTrackChanged();
    void subjectTrackChanged();
    void subjectBoxChanged();
    void detectedSubjectsChanged();
    void viewOptionsChanged();
    void stitchOptionsChanged();
    void colorChanged();
    void histogramChanged();
    void trimChanged();
    void keyframesChanged();
    void keyframeSelectionChanged();
    void historyChanged();
    void exportConfigChanged();
    void exportProgressChanged();
    void renderQueueChanged();
    void viewportModeChanged();

private slots:
    void pollEngine();

private:
    static void onEngineNotify(void *userData);
    void resolveResources(const QString &configured);
    void loadDenoiseSettings();
    void saveDenoiseSettings() const;
    void setError(const QString &err);
    void saveCurrentClipEdit();
    void loadClipEdit(int index);
    void activateClipAt(int index);
    void computeOutputDimensions(uint32_t &outW, uint32_t &outH) const;
    RenderJob buildJobForCurrentClip(const QString &outputPath) const;
    QString serializeKeyframesForExport(int totalFrames) const;
    void pumpRenderQueue();
    void launchJob(int queueIndex);

    void pushUndoState();
    void pushStitchOptions();
    void interpolateAtPlayhead();
    void applyImuTrackAtPlayhead();
    void refreshImuFollowCurve();
    void applySubjectTrackAtPlayhead();
    void refreshSubjectFollowCurve();
    void updateSubjectBoxProjection();
    void syncActiveKeyframe();
    void updateActiveKeyframeFromCamera();
    void sortKeyframes();

    PanoWorkbench *m_engine = nullptr;
    ThumbnailProvider *m_thumbProvider = nullptr;
    std::atomic_bool m_notifyQueued{false};
    uint64_t m_nextClipId = 1;

    QVector<ClipEntry> m_clips;
    int m_currentClip = -1;

    double m_playheadPos = 0.0;
    quint64 m_frameGen = 0;
    uint32_t m_frameIndex = 0;
    uint32_t m_totalFrames = 0;
    float m_contentFps = 30.0f;
    bool m_isPlaying = false;
    bool m_isLoading = false;
    uint8_t m_gpuBackend = 0;
    QString m_lastError;

    QString m_resourceRoot;
    bool m_resourcesValid = false;

    double m_yaw = 0.0;
    double m_pitch = 0.0;
    double m_roll = 0.0;
    double m_fov = 86.0;
    double m_interpEyez = -1.0; // >= 0 only during cross-preset keyframe transition
    int m_reframeTrackMode = 0; // 0=关键帧, 1=移动跟随(IMU), 2=主体跟踪
    bool m_imuFollowPitch = false;
    bool m_imuFollowRoll = false;
    bool m_imuReverse = false;
    int m_imuSmoothness = 60;
    int m_imuPitchSmoothness = 80;
    int m_imuRollSmoothness = 85;
    bool m_hasImuTrack = false;
    double m_imuBaseYaw = 0.0;
    double m_imuBasePitch = 0.0;
    double m_imuBaseRoll = 0.0;
    double m_imuOffsetYaw = 0.0;
    double m_imuOffsetPitch = 0.0;
    double m_imuOffsetRoll = 0.0;
    uint8_t m_velocityStatus = 0; // 0=idle/imu, 1=analyzing, 2=visual+imu rigid, 3=visual foe, 4=imu fallback
    float m_velocityProgress = 0.0f;
    uint64_t m_velocityTrackRev = 0;
    QVariantList m_followCurve;

    bool m_hasCoreMlTracking = false;
    QVariantList m_detectedSubjects;
    QString m_subjectTargetLabel;
    int m_subjectTargetClassId = -1;
    bool m_subjectUsedCoreMl = false;
    bool m_subjectSelectActive = false;
    uint8_t m_subjectStatus = 0; // 0=idle, 1=tracking, 2=ready, 3=failed
    float m_subjectProgress = 0.0f;
    uint64_t m_subjectTrackRev = 0;
    uint32_t m_subjectAnchorFrame = 0;
    uint32_t m_subjectTrackedFrames = 0;
    float m_subjectLockRatio = 0.0f;
    bool m_hasSubjectTrack = false;
    int m_subjectFramingMode = 0; // 0=居中, 1=左三分, 2=右三分
    int m_subjectSmoothness = 55;
    bool m_subjectFollowPitch = true;
    bool m_subjectAutoZoom = false;
    bool m_showSubjectBox = true;
    double m_subjectBaseYaw = 0.0;
    double m_subjectBasePitch = 0.0;
    double m_subjectOffsetYaw = 0.0;
    double m_subjectOffsetPitch = 0.0;
    double m_subjectBaseFov = 86.0;
    bool m_subjectBoxVisible = false;
    double m_subjectBoxX = 0.0;
    double m_subjectBoxY = 0.0;
    double m_subjectBoxW = 0.0;
    double m_subjectBoxH = 0.0;
    double m_subjectBoxConfidence = 0.0;

    int m_projectionPreset = 0; // 0=广角(Persp), 1=线性(Persp), 2=超广(Equidist), 3=小行星(Stereo)
    int m_aspectIndex = 0;      // 0=16:9, 1=9:16, 2=1:1, 3=360°
    int m_easingMode = 0;

    bool m_showGrid = true;
    bool m_showMinimap = true;
    bool m_abCompare = false;
    double m_abSplit = 0.5;
    bool m_autoKeyframe = true;

    int m_stitchMode = 2; // 0=光流, 1=AI光流, 2=高精度, 3=智能增强
    bool m_stabilize = true;
    bool m_horizonLock = true;
    bool m_achromatization = true;
    bool m_gopSkip = true;
    int m_inspectMode = 0; // 0=实时, 1=接缝, 2=双鱼眼, 3=视锥, 4=成片

    int m_colorOutput = 0;
    bool m_dlogLut = false;
    double m_exposure = 0.0;
    double m_contrast = 0.0;
    double m_saturation = 0.0;
    int m_temperature = 5200;
    QVariantList m_histR;
    QVariantList m_histG;
    QVariantList m_histB;

    double m_trimIn = 0.0;
    double m_trimOut = 1.0;
    QVector<KeyframeData> m_keyframes;
    int m_activeKfIndex = -1;

    QVector<UndoSnapshot> m_undoStack;
    QVector<UndoSnapshot> m_redoStack;

    int m_exportType = 0;    // 0=平面取景(DirectReframe), 1=全景 360°
    int m_exportRes = 1;     // Flat: 0=1080p, 1=4K | 360: 0=4K, 1=8K
    int m_encoderPolicy = 1; // 0=默认, 1=速度(默认推荐), 2=实时
    bool m_flatDenoiseChecked = false;
    int m_flatDenoiseType = 0; // 0=轻度(light), 1=标准(basic)
    bool m_panoDenoiseChecked = false;
    int m_panoDenoiseType = 0; // 0=轻度(light), 1=标准(basic)
    int m_exportBitrateMbps = 80;
    bool m_isExporting = false;
    double m_exportProgress = 0.0;
    double m_exportFps = 0.0;
    QString m_exportStatus = QStringLiteral("就绪");
    QString m_exportDetail;
    QString m_lastExportedPath;
    QVector<RenderJob> m_renderQueue;
    int m_activeQueueIndex = -1;
};
