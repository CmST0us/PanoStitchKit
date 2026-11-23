// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QColor>
#include <QMutex>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QUrl>
#include <QVariantList>
#include <QVariantMap>
#include <QVector>

#include <atomic>
#include <cstdint>
#include <vector>

#include "cutit_ffi.h"

class ThumbnailProvider;

struct ReframeKeyframe {
    QString id;
    double timeSecs = 0.0; // relative to clip start
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    double fov = 86.0;
    int easingPreset = 0; // 0=EaseInOut, 1=Linear, 2=EaseIn, 3=EaseOut, 4=Cinematic, 5=Snap, 6=Overshoot
    double x1 = 0.42;
    double y1 = 0.0;
    double x2 = 0.58;
    double y2 = 1.0;
};

struct ClipElement {
    QString id;
    QString trackId;
    QString assetId;
    QString sourcePath;
    QString type; // "video", "image", "text", "graphic", "audio", "effect"
    QString name;

    double startSecs = 0.0;
    double durationSecs = 5.0;
    double trimStartSecs = 0.0;
    double trimEndSecs = 0.0;
    double sourceDurationSecs = 5.0;
    double sourceFps = 30.0;
    int sourceWidth = 1920;
    int sourceHeight = 1080;

    bool isPano360 = false;
    bool muted = false;
    bool hidden = false;
    bool hasThumbnail = false;
    bool hasImuTrack = false;
    QVariantList waveformPeaks;
    QVariantList imuCurve;

    // 2D Transform & Blending
    double posX = 0.0;       // -1..1
    double posY = 0.0;       // -1..1
    double scaleX = 1.0;     // 0.05..4.0
    double scaleY = 1.0;
    double rotationDeg = 0.0;
    double opacity = 1.0;    // 0..1
    int blendMode = 0;       // 0=Normal, 1=Multiply, 2=Screen, 3=Overlay, 4=Darken, 5=Lighten

    // Analytic GPU Mask
    int maskType = 0;        // 0=None..7=CinematicBars
    double maskSizeX = 0.68;
    double maskSizeY = 0.68;
    double maskCenterX = 0.5;
    double maskCenterY = 0.5;
    double maskRotation = 0.0;
    double maskFeather = 0.06;
    bool maskInvert = false;

    // Color & Effects & Transitions
    bool dlogLut = false;
    double exposure = 0.0;
    double contrast = 0.0;
    double saturation = 0.0;
    int temperature = 5200;
    double blur = 0.0;
    double vignette = 0.0;
    double grain = 0.0;
    QString effectPreset;
    QString transitionIn = QStringLiteral("none");
    double transitionInDur = 0.5;
    QString transitionOut = QStringLiteral("none");
    double transitionOutDur = 0.5;

    // Speed & Audio
    double speed = 1.0;
    bool reversed = false;
    double volume = 1.0;
    double fadeInSecs = 0.0;
    double fadeOutSecs = 0.0;
    bool audioSeparated = false;

    // Text
    QString textContent = QStringLiteral("Double-click to edit");
    QString fontFamily = QStringLiteral("Inter");
    int fontSize = 54;
    QString textColor = QStringLiteral("#ffffff");
    QString textBgColor = QStringLiteral("#000000");
    double textBgOpacity = 0.0;
    int textAlign = 1; // 0=Left, 1=Center, 2=Right
    bool fontBold = true;
    bool fontItalic = false;
    bool fontUnderline = false;
    double letterSpacing = 0.0;

    // Graphic / Sticker
    QString graphicShape = QStringLiteral("rect"); // rect, ellipse, star, arrow, badge, callout
    QString fillColor = QStringLiteral("#16a8f5");
    QString strokeColor = QStringLiteral("#ffffff");
    double strokeWidth = 2.0;
    double cornerRadius = 12.0;

    // 360° Reframe
    int renderMode = 0; // 0=Perspective, 1=Equidistant, 2=TinyPlanet, 3=Equirect, 4=Seam, 5=Fisheye
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
    double fov = 86.0;
    int reframeTrackMode = 0; // 0=Keyframe, 1=MovementFollow, 2=SubjectTrack
    QVector<ReframeKeyframe> keyframes;
};

struct TimelineTrack {
    QString id;
    QString name;
    QString type; // "video", "text", "graphic", "effect", "audio"
    bool isMain = false;
    bool muted = false;
    bool hidden = false;
    bool locked = false;
    QVector<ClipElement> elements;
};

struct EditorScene {
    QString id;
    QString name;
    bool isMain = false;
    QVector<TimelineTrack> tracks;
    QVector<double> bookmarks;
};

struct MediaAsset {
    QString id;
    QString name;
    QString path;
    QString kind; // "pano360", "video", "image", "audio"
    QString dimensionsText;
    QString productName;
    QString colorSpace;
    QString bitDepth;
    int width = 0;
    int height = 0;
    int totalFrames = 0;
    double fps = 30.0;
    double durationSecs = 5.0;
    qint64 fileSizeBytes = 0;
    bool hasAudio = false;
    bool isPano360 = false;
    bool hasImuTrack = false;
    bool hasThumbnail = false;
    double defaultYaw = 0.0;
    double defaultPitch = 0.0;
    QVariantList waveformPeaks;
    QVariantList imuCurve;
};

/// 线程安全的平面视频/图片/叠加层 RGBA 帧缓冲（供 QRhi 渲染线程零卡顿读取）。
struct SharedRgbaFrame {
    mutable QMutex mutex;
    uint64_t generation = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

/// CutIt 统一非线性剪辑 + 360° 全景引擎控制器（平台无关，全部硬件加速经 `cutit-engine -> cutit-pal` 隔离）。
class CutitController : public QObject {
    Q_OBJECT

    // PAL Capabilities & Project
    Q_PROPERTY(QString capabilitiesBadge READ capabilitiesBadge CONSTANT)
    Q_PROPERTY(QString gpuDeviceName READ gpuDeviceName CONSTANT)
    Q_PROPERTY(QString platformName READ platformName CONSTANT)
    Q_PROPERTY(bool aiTrackingAvailable READ aiTrackingAvailable CONSTANT)
    Q_PROPERTY(QString projectName READ projectName WRITE setProjectName NOTIFY projectChanged)
    Q_PROPERTY(int canvasWidth READ canvasWidth WRITE setCanvasWidth NOTIFY projectChanged)
    Q_PROPERTY(int canvasHeight READ canvasHeight WRITE setCanvasHeight NOTIFY projectChanged)
    Q_PROPERTY(double canvasAspect READ canvasAspect NOTIFY projectChanged)
    Q_PROPERTY(QString canvasPreset READ canvasPreset NOTIFY projectChanged)
    Q_PROPERTY(double projectFps READ projectFps WRITE setProjectFps NOTIFY projectChanged)
    Q_PROPERTY(int canvasBgMode READ canvasBgMode WRITE setCanvasBgMode NOTIFY projectChanged)
    Q_PROPERTY(QString canvasBgColor READ canvasBgColor WRITE setCanvasBgColor NOTIFY projectChanged)
    Q_PROPERTY(QString resourceRoot READ resourceRoot NOTIFY projectChanged)
    Q_PROPERTY(bool resourcesReady READ resourcesReady NOTIFY projectChanged)
    Q_PROPERTY(QString statusBanner READ statusBanner NOTIFY statusBannerChanged)

    // Scenes
    Q_PROPERTY(QVariantList scenes READ scenes NOTIFY scenesChanged)
    Q_PROPERTY(int activeSceneIndex READ activeSceneIndex NOTIFY scenesChanged)
    Q_PROPERTY(QString activeSceneName READ activeSceneName NOTIFY scenesChanged)

    // Media Library
    Q_PROPERTY(QVariantList mediaAssets READ mediaAssets NOTIFY mediaAssetsChanged)

    // Timeline & Selection
    Q_PROPERTY(QVariantList tracks READ tracks NOTIFY timelineChanged)
    Q_PROPERTY(QVariantList bookmarks READ bookmarks NOTIFY timelineChanged)
    Q_PROPERTY(QString selectedElementId READ selectedElementId NOTIFY selectionChanged)
    Q_PROPERTY(QVariantMap selectedElement READ selectedElement NOTIFY selectionChanged)
    Q_PROPERTY(bool hasSelection READ hasSelection NOTIFY selectionChanged)
    Q_PROPERTY(bool snappingEnabled READ snappingEnabled WRITE setSnappingEnabled NOTIFY timelineUiChanged)
    Q_PROPERTY(bool rippleEditingEnabled READ rippleEditingEnabled WRITE setRippleEditingEnabled NOTIFY timelineUiChanged)
    Q_PROPERTY(double zoomLevel READ zoomLevel WRITE setZoomLevel NOTIFY timelineUiChanged)
    Q_PROPERTY(double snapIndicatorSecs READ snapIndicatorSecs NOTIFY timelineUiChanged)
    Q_PROPERTY(bool canUndo READ canUndo NOTIFY undoChanged)
    Q_PROPERTY(bool canRedo READ canRedo NOTIFY undoChanged)

    // Playback & Preview State
    Q_PROPERTY(double playheadSecs READ playheadSecs WRITE setPlayheadSecs NOTIFY playbackChanged)
    Q_PROPERTY(double totalDurationSecs READ totalDurationSecs NOTIFY timelineChanged)
    Q_PROPERTY(QString playheadTimecode READ playheadTimecode NOTIFY playbackChanged)
    Q_PROPERTY(QString totalTimecode READ totalTimecode NOTIFY timelineChanged)
    Q_PROPERTY(bool isPlaying READ isPlaying NOTIFY playbackChanged)
    Q_PROPERTY(bool isLoading READ isLoading NOTIFY playbackChanged)
    Q_PROPERTY(double playbackFps READ playbackFps NOTIFY playbackChanged)
    Q_PROPERTY(quint64 frameGeneration READ frameGeneration NOTIFY frameChanged)
    Q_PROPERTY(bool activeBaseIsPano360 READ activeBaseIsPano360 NOTIFY activeVisualChanged)
    Q_PROPERTY(bool hasActiveVisual READ hasActiveVisual NOTIFY activeVisualChanged)
    Q_PROPERTY(QVariantMap activeBaseProps READ activeBaseProps NOTIFY activeVisualChanged)
    Q_PROPERTY(QVariantList activeOverlayElements READ activeOverlayElements NOTIFY activeVisualChanged)
    Q_PROPERTY(bool hasOverlayMedia READ hasOverlayMedia NOTIFY activeVisualChanged)
    Q_PROPERTY(QVariantMap activeOverlayMediaRect READ activeOverlayMediaRect NOTIFY activeVisualChanged)

    // Preview Viewport Controls
    Q_PROPERTY(bool abCompare READ abCompare WRITE setAbCompare NOTIFY previewUiChanged)
    Q_PROPERTY(double abSplit READ abSplit WRITE setAbSplit NOTIFY previewUiChanged)
    Q_PROPERTY(bool showMinimap READ showMinimap WRITE setShowMinimap NOTIFY previewUiChanged)
    Q_PROPERTY(bool showGuides READ showGuides WRITE setShowGuides NOTIFY previewUiChanged)
    Q_PROPERTY(int guideType READ guideType WRITE setGuideType NOTIFY previewUiChanged)
    Q_PROPERTY(double previewZoom READ previewZoom WRITE setPreviewZoom NOTIFY previewUiChanged)

    // 360° Stitch & Inspect
    Q_PROPERTY(int stitchMode READ stitchMode WRITE setStitchMode NOTIFY stitchChanged)
    Q_PROPERTY(bool stabilize READ stabilize WRITE setStabilize NOTIFY stitchChanged)
    Q_PROPERTY(bool horizonCorrect READ horizonCorrect WRITE setHorizonCorrect NOTIFY stitchChanged)
    Q_PROPERTY(bool achromatization READ achromatization WRITE setAchromatization NOTIFY stitchChanged)
    Q_PROPERTY(int inspectMode READ inspectMode WRITE setInspectMode NOTIFY stitchChanged)

    // 360° Reframe Camera + IMU Movement Follow + AI Subject Tracking
    Q_PROPERTY(int reframeTrackMode READ reframeTrackMode WRITE setReframeTrackMode NOTIFY reframeChanged)
    Q_PROPERTY(bool hasImuTrack READ hasImuTrack NOTIFY reframeChanged)
    Q_PROPERTY(int velocityStatus READ velocityStatus NOTIFY reframeChanged)
    Q_PROPERTY(double velocityProgress READ velocityProgress NOTIFY reframeChanged)
    Q_PROPERTY(double imuSmoothness READ imuSmoothness WRITE setImuSmoothness NOTIFY reframeChanged)
    Q_PROPERTY(bool imuFollowPitch READ imuFollowPitch WRITE setImuFollowPitch NOTIFY reframeChanged)
    Q_PROPERTY(bool imuReverse READ imuReverse WRITE setImuReverse NOTIFY reframeChanged)
    Q_PROPERTY(double imuOffsetYaw READ imuOffsetYaw WRITE setImuOffsetYaw NOTIFY reframeChanged)
    Q_PROPERTY(double imuOffsetPitch READ imuOffsetPitch WRITE setImuOffsetPitch NOTIFY reframeChanged)
    Q_PROPERTY(QVariantList followCurvePoints READ followCurvePoints NOTIFY reframeChanged)

    Q_PROPERTY(bool subjectSelectMode READ subjectSelectMode WRITE setSubjectSelectMode NOTIFY subjectChanged)
    Q_PROPERTY(QVariantList detectedSubjects READ detectedSubjects NOTIFY subjectChanged)
    Q_PROPERTY(int subjectStatus READ subjectStatus NOTIFY subjectChanged)
    Q_PROPERTY(double subjectProgress READ subjectProgress NOTIFY subjectChanged)
    Q_PROPERTY(bool hasSubjectTrack READ hasSubjectTrack NOTIFY subjectChanged)
    Q_PROPERTY(bool subjectUsedAiReid READ subjectUsedAiReid NOTIFY subjectChanged)
    Q_PROPERTY(QString subjectLabel READ subjectLabel NOTIFY subjectChanged)
    Q_PROPERTY(double subjectLockRatio READ subjectLockRatio NOTIFY subjectChanged)
    Q_PROPERTY(double subjectSmoothness READ subjectSmoothness WRITE setSubjectSmoothness NOTIFY subjectChanged)
    Q_PROPERTY(int subjectFramingMode READ subjectFramingMode WRITE setSubjectFramingMode NOTIFY subjectChanged)
    Q_PROPERTY(bool subjectFollowPitch READ subjectFollowPitch WRITE setSubjectFollowPitch NOTIFY subjectChanged)
    Q_PROPERTY(bool subjectAutoZoom READ subjectAutoZoom WRITE setSubjectAutoZoom NOTIFY subjectChanged)
    Q_PROPERTY(bool subjectShowBox READ subjectShowBox WRITE setSubjectShowBox NOTIFY subjectChanged)
    Q_PROPERTY(double subjectOffsetYaw READ subjectOffsetYaw WRITE setSubjectOffsetYaw NOTIFY subjectChanged)
    Q_PROPERTY(double subjectOffsetPitch READ subjectOffsetPitch WRITE setSubjectOffsetPitch NOTIFY subjectChanged)
    Q_PROPERTY(QVariantMap subjectBoxRect READ subjectBoxRect NOTIFY subjectBoxChanged)

    // Keyframes & Easing
    Q_PROPERTY(QVariantList selectedClipKeyframes READ selectedClipKeyframes NOTIFY keyframesChanged)
    Q_PROPERTY(int selectedKeyframeIndex READ selectedKeyframeIndex WRITE setSelectedKeyframeIndex NOTIFY keyframesChanged)
    Q_PROPERTY(double bezierX1 READ bezierX1 NOTIFY keyframesChanged)
    Q_PROPERTY(double bezierY1 READ bezierY1 NOTIFY keyframesChanged)
    Q_PROPERTY(double bezierX2 READ bezierX2 NOTIFY keyframesChanged)
    Q_PROPERTY(double bezierY2 READ bezierY2 NOTIFY keyframesChanged)
    Q_PROPERTY(int bezierPreset READ bezierPreset NOTIFY keyframesChanged)

    // Real 64-bin RGB Histogram
    Q_PROPERTY(QVariantList histRed READ histRed NOTIFY histogramChanged)
    Q_PROPERTY(QVariantList histGreen READ histGreen NOTIFY histogramChanged)
    Q_PROPERTY(QVariantList histBlue READ histBlue NOTIFY histogramChanged)

    // Export
    Q_PROPERTY(bool isExporting READ isExporting NOTIFY exportChanged)
    Q_PROPERTY(double exportProgress READ exportProgress NOTIFY exportChanged)
    Q_PROPERTY(QString exportStatus READ exportStatus NOTIFY exportChanged)
    Q_PROPERTY(QString exportDetail READ exportDetail NOTIFY exportChanged)
    Q_PROPERTY(double exportFps READ exportFps NOTIFY exportChanged)
    Q_PROPERTY(bool exportHasError READ exportHasError NOTIFY exportChanged)
    Q_PROPERTY(QVariantList exportQueue READ exportQueue NOTIFY exportChanged)

public:
    explicit CutitController(QObject *parent = nullptr);
    ~CutitController() override;

    void setThumbnailProvider(ThumbnailProvider *provider);
    CutitEngine *engineHandle() const { return m_engine; }
    SharedRgbaFrame &flatFrameBuffer() { return m_flatFrame; }
    SharedRgbaFrame &overlayFrameBuffer() { return m_overlayFrame; }

    // Capabilities & Project getters
    QString capabilitiesBadge() const { return m_capsBadge; }
    QString gpuDeviceName() const { return m_gpuName; }
    QString platformName() const { return m_platformName; }
    bool aiTrackingAvailable() const { return m_aiTrackingAvailable; }
    QString projectName() const { return m_projectName; }
    void setProjectName(const QString &name);
    int canvasWidth() const { return m_canvasWidth; }
    void setCanvasWidth(int w);
    int canvasHeight() const { return m_canvasHeight; }
    void setCanvasHeight(int h);
    double canvasAspect() const { return m_canvasHeight > 0 ? static_cast<double>(m_canvasWidth) / m_canvasHeight : 16.0 / 9.0; }
    QString canvasPreset() const { return m_canvasPreset; }
    double projectFps() const { return m_projectFps; }
    void setProjectFps(double fps);
    int canvasBgMode() const { return m_canvasBgMode; }
    void setCanvasBgMode(int m);
    QString canvasBgColor() const { return m_canvasBgColor; }
    void setCanvasBgColor(const QString &c);
    QString resourceRoot() const { return m_resourceRoot; }
    bool resourcesReady() const { return m_resourcesReady; }
    QString statusBanner() const { return m_statusBanner; }

    QVariantList scenes() const;
    int activeSceneIndex() const { return m_activeSceneIdx; }
    QString activeSceneName() const;

    QVariantList mediaAssets() const;
    QVariantList tracks() const;
    QVariantList bookmarks() const;
    QString selectedElementId() const { return m_selectedElementId; }
    QVariantMap selectedElement() const;
    bool hasSelection() const { return findElementById(m_selectedElementId) != nullptr; }

    bool snappingEnabled() const { return m_snappingEnabled; }
    void setSnappingEnabled(bool v);
    bool rippleEditingEnabled() const { return m_rippleEditingEnabled; }
    void setRippleEditingEnabled(bool v);
    double zoomLevel() const { return m_zoomLevel; }
    void setZoomLevel(double v);
    double snapIndicatorSecs() const { return m_snapIndicatorSecs; }
    bool canUndo() const { return !m_undoStack.isEmpty(); }
    bool canRedo() const { return !m_redoStack.isEmpty(); }

    double playheadSecs() const { return m_playheadSecs; }
    void setPlayheadSecs(double secs);
    double totalDurationSecs() const;
    QString playheadTimecode() const;
    QString totalTimecode() const;
    bool isPlaying() const { return m_isPlaying; }
    bool isLoading() const { return m_isLoading; }
    double playbackFps() const { return m_playbackFps; }
    quint64 frameGeneration() const { return m_frameGeneration; }
    bool activeBaseIsPano360() const { return m_activeBaseIsPano360; }
    bool hasActiveVisual() const { return m_hasActiveVisual; }
    QVariantMap activeBaseProps() const { return m_activeBaseProps; }
    QVariantList activeOverlayElements() const { return m_activeOverlayElements; }
    bool hasOverlayMedia() const { return m_hasOverlayMedia; }
    QVariantMap activeOverlayMediaRect() const { return m_activeOverlayMediaRect; }

    bool abCompare() const { return m_abCompare; }
    void setAbCompare(bool v);
    double abSplit() const { return m_abSplit; }
    void setAbSplit(double v);
    bool showMinimap() const { return m_showMinimap; }
    void setShowMinimap(bool v);
    bool showGuides() const { return m_showGuides; }
    void setShowGuides(bool v);
    int guideType() const { return m_guideType; }
    void setGuideType(int v);
    double previewZoom() const { return m_previewZoom; }
    void setPreviewZoom(double v);

    int stitchMode() const { return m_stitchMode; }
    void setStitchMode(int v);
    bool stabilize() const { return m_stabilize; }
    void setStabilize(bool v);
    bool horizonCorrect() const { return m_horizonCorrect; }
    void setHorizonCorrect(bool v);
    bool achromatization() const { return m_achromatization; }
    void setAchromatization(bool v);
    int inspectMode() const { return m_inspectMode; }
    void setInspectMode(int v);

    int reframeTrackMode() const;
    void setReframeTrackMode(int m);
    bool hasImuTrack() const { return m_activePanoHasImu; }
    int velocityStatus() const { return m_velocityStatus; }
    double velocityProgress() const { return m_velocityProgress; }
    double imuSmoothness() const { return m_imuSmoothness; }
    void setImuSmoothness(double v);
    bool imuFollowPitch() const { return m_imuFollowPitch; }
    void setImuFollowPitch(bool v);
    bool imuReverse() const { return m_imuReverse; }
    void setImuReverse(bool v);
    double imuOffsetYaw() const { return m_imuOffsetYaw; }
    void setImuOffsetYaw(double v);
    double imuOffsetPitch() const { return m_imuOffsetPitch; }
    void setImuOffsetPitch(double v);
    QVariantList followCurvePoints() const { return m_followCurvePoints; }

    bool subjectSelectMode() const { return m_subjectSelectMode; }
    void setSubjectSelectMode(bool v);
    QVariantList detectedSubjects() const { return m_detectedSubjects; }
    int subjectStatus() const { return m_subjectStatus; }
    double subjectProgress() const { return m_subjectProgress; }
    bool hasSubjectTrack() const { return m_subjectStatus == 2 && m_subjectTrackedFrames > 0; }
    bool subjectUsedAiReid() const { return m_subjectUsedAiReid; }
    QString subjectLabel() const { return m_subjectLabel; }
    double subjectLockRatio() const { return m_subjectLockRatio; }
    double subjectSmoothness() const { return m_subjectSmoothness; }
    void setSubjectSmoothness(double v);
    int subjectFramingMode() const { return m_subjectFramingMode; }
    void setSubjectFramingMode(int v);
    bool subjectFollowPitch() const { return m_subjectFollowPitch; }
    void setSubjectFollowPitch(bool v);
    bool subjectAutoZoom() const { return m_subjectAutoZoom; }
    void setSubjectAutoZoom(bool v);
    bool subjectShowBox() const { return m_subjectShowBox; }
    void setSubjectShowBox(bool v);
    double subjectOffsetYaw() const { return m_subjectOffsetYaw; }
    void setSubjectOffsetYaw(double v);
    double subjectOffsetPitch() const { return m_subjectOffsetPitch; }
    void setSubjectOffsetPitch(double v);
    QVariantMap subjectBoxRect() const { return m_subjectBoxRect; }

    QVariantList selectedClipKeyframes() const;
    int selectedKeyframeIndex() const { return m_selectedKfIdx; }
    void setSelectedKeyframeIndex(int idx);
    double bezierX1() const { return m_bezierX1; }
    double bezierY1() const { return m_bezierY1; }
    double bezierX2() const { return m_bezierX2; }
    double bezierY2() const { return m_bezierY2; }
    int bezierPreset() const { return m_bezierPreset; }

    QVariantList histRed() const { return m_histRed; }
    QVariantList histGreen() const { return m_histGreen; }
    QVariantList histBlue() const { return m_histBlue; }

    bool isExporting() const { return m_isExporting; }
    double exportProgress() const { return m_exportProgress; }
    QString exportStatus() const { return m_exportStatus; }
    QString exportDetail() const { return m_exportDetail; }
    double exportFps() const { return m_exportFps; }
    bool exportHasError() const { return m_exportHasError; }
    QVariantList exportQueue() const { return m_exportQueue; }

    // Used by CutitViewportItem (thread-safe read on render sync)
    bool hasAnimatedKeyframes() const;
    double subjectBaseFov() const { return m_subjectBaseFov; }
    double activeMaxFov() const;
    void evalKeyframesAtFramePos(double framePos, double &yaw, double &pitch, double &roll, double &fov) const;

    // Invokable actions for QML
    Q_INVOKABLE void newProject();
    Q_INVOKABLE void setCanvasPreset(const QString &preset);
    Q_INVOKABLE bool saveProjectToUrl(const QUrl &fileUrl);
    Q_INVOKABLE bool loadProjectFromUrl(const QUrl &fileUrl);
    Q_INVOKABLE void setResourceRootUrl(const QUrl &dirUrl);

    // Scenes
    Q_INVOKABLE void addScene(const QString &name);
    Q_INVOKABLE void switchScene(int index);
    Q_INVOKABLE void renameScene(int index, const QString &name);
    Q_INVOKABLE void deleteScene(int index);

    // Media Bin
    Q_INVOKABLE void importFileUrls(const QList<QUrl> &urls);
    Q_INVOKABLE void removeMediaAsset(const QString &assetId);
    Q_INVOKABLE void addAssetToTimeline(const QString &assetId, double startSecs = -1.0);

    // Elements & Tracks
    Q_INVOKABLE void selectElement(const QString &elementId);
    Q_INVOKABLE void clearSelection();
    Q_INVOKABLE void updateSelectedProp(const QString &key, const QVariant &value);
    Q_INVOKABLE void updateElementTransform(const QString &elementId, double posX, double posY, double scaleX, double scaleY, double rotationDeg);
    Q_INVOKABLE void updateElementText(const QString &elementId, const QString &text);

    Q_INVOKABLE void addTextElement(const QString &presetName, const QString &text, double startSecs = -1.0);
    Q_INVOKABLE void addGraphicElement(const QString &shape, const QString &label, const QString &fillHex, double startSecs = -1.0);
    Q_INVOKABLE void addEffectElement(const QString &preset, const QString &label, double startSecs = -1.0);
    Q_INVOKABLE void addSoundElement(const QString &label, double durationSecs, double startSecs = -1.0);
    Q_INVOKABLE void applyTransitionToSelected(const QString &transitionId, bool isOut = false);
    Q_INVOKABLE void applyEffectPresetToSelected(const QString &preset);
    Q_INVOKABLE void importSubtitleUrl(const QUrl &fileUrl);
    Q_INVOKABLE bool exportSrtUrl(const QUrl &fileUrl);

    // Timeline Editing
    Q_INVOKABLE void splitAtPlayhead();
    Q_INVOKABLE void splitLeft();
    Q_INVOKABLE void splitRight();
    Q_INVOKABLE void duplicateSelected();
    Q_INVOKABLE void deleteSelected();
    Q_INVOKABLE void copySelected();
    Q_INVOKABLE void pasteAtPlayhead();
    Q_INVOKABLE void separateOrRecoverAudio();
    Q_INVOKABLE void freezeFrameAtPlayhead();
    Q_INVOKABLE double moveElement(const QString &elementId, const QString &targetTrackId, double proposedStartSecs, bool commitUndo = true);
    Q_INVOKABLE void clearSnapIndicator();
    Q_INVOKABLE void trimElement(const QString &elementId, bool isLeftEdge, double newEdgeSecs);
    Q_INVOKABLE void toggleElementMute(const QString &elementId);
    Q_INVOKABLE void toggleElementHidden(const QString &elementId);
    Q_INVOKABLE void addTrack(const QString &type);
    Q_INVOKABLE void toggleTrackMute(const QString &trackId);
    Q_INVOKABLE void toggleTrackHidden(const QString &trackId);
    Q_INVOKABLE void toggleTrackLock(const QString &trackId);
    Q_INVOKABLE void toggleBookmarkAtPlayhead();
    Q_INVOKABLE void removeBookmark(double secs);
    Q_INVOKABLE void undo();
    Q_INVOKABLE void redo();

    // Playback & Transport
    Q_INVOKABLE void togglePlay();
    Q_INVOKABLE void setPlaying(bool playing);
    Q_INVOKABLE void stepFrames(int deltaFrames);
    Q_INVOKABLE void stepSeconds(double deltaSecs);
    Q_INVOKABLE void seekToStart();
    Q_INVOKABLE void seekToEnd();
    Q_INVOKABLE void seekToTimecode(const QString &tc);
    Q_INVOKABLE QString formatTimecode(double secs) const;

    // 360° Interactive Orbit, Presets, Keyframes, Movement Follow & AI Subject Tracking
    Q_INVOKABLE void orbitCamera(double deltaYawDeg, double deltaPitchDeg);
    Q_INVOKABLE void zoomFov(double deltaFovDeg);
    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void applyProjectionPreset(const QString &preset);
    Q_INVOKABLE void addOrUpdateKeyframe();
    Q_INVOKABLE void deleteSelectedKeyframe();
    Q_INVOKABLE void stepKeyframe(int dir);
    Q_INVOKABLE void setBezierPreset(int preset);
    Q_INVOKABLE void setBezierPoints(double x1, double y1, double x2, double y2);
    Q_INVOKABLE void startVelocityAnalysis();
    Q_INVOKABLE void bakeImuKeyframes();
    Q_INVOKABLE void detectViewportSubjects();
    Q_INVOKABLE void selectDetectedSubject(int index);
    Q_INVOKABLE void startSubjectTrackingRect(double u0, double v0, double u1, double v1, int targetClassId = -1);
    Q_INVOKABLE void stopSubjectTracking();
    Q_INVOKABLE void clearSubjectTrack();
    Q_INVOKABLE void bakeSubjectKeyframes();
    Q_INVOKABLE void loadDemoScene();

    // Unified Hardware Export
    Q_INVOKABLE void startExport(
        const QString &fileName,
        const QString &format,
        const QString &codec,
        int qualityIndex,
        int resolutionIndex,
        bool isPanoErp,
        bool includeAudio,
        bool noGopSkip);
    Q_INVOKABLE void cancelExport();
    Q_INVOKABLE void clearExportQueue();

signals:
    void projectChanged();
    void statusBannerChanged();
    void scenesChanged();
    void mediaAssetsChanged();
    void timelineChanged();
    void selectionChanged();
    void timelineUiChanged();
    void undoChanged();
    void playbackChanged();
    void frameChanged();
    void activeVisualChanged();
    void previewUiChanged();
    void stitchChanged();
    void reframeChanged();
    void subjectChanged();
    void subjectBoxChanged();
    void keyframesChanged();
    void histogramChanged();
    void exportChanged();

private slots:
    void onRustEngineNotify();
    void onPlaybackTick();

private:
    static void rustNotifyCallback(void *userData);

    EditorScene &activeScene();
    const EditorScene &activeScene() const;
    void initDefaultScene(EditorScene &scene, const QString &name, bool isMain);
    ClipElement *findElementById(const QString &id);
    const ClipElement *findElementById(const QString &id) const;
    TimelineTrack *findTrackById(const QString &id);
    TimelineTrack *findOrCreateTrackOfType(const QString &type, bool preferMain = false);

    void pushUndoSnapshot();
    void restoreSceneSnapshot(const EditorScene &snap);
    void setStatusBanner(const QString &msg);

    void syncActiveMediaAtPlayhead(bool forceSeek = false);
    void ensurePanoSourceActivated(const QString &path, bool hasImu);
    void applyStitchConfigToEngine();
    void updateActiveVisualSnapshot();
    void updateFollowCurve();
    void updateSubjectBoxOverlay(double evalFramePos);
    void refreshHistogramFromEngine();
    QString serializeClipKeyframes(const ClipElement &el) const;
    QVariantMap clipToVariantMap(const ClipElement &el) const;

    CutitEngine *m_engine = nullptr;
    ThumbnailProvider *m_thumbProvider = nullptr;
    std::atomic_bool m_notifyPending{false};

    // Capabilities
    QString m_capsBadge;
    QString m_gpuName;
    QString m_platformName;
    bool m_aiTrackingAvailable = false;

    // Project
    QString m_projectName = QStringLiteral("Untitled Project");
    int m_canvasWidth = 1920;
    int m_canvasHeight = 1080;
    QString m_canvasPreset = QStringLiteral("16:9");
    double m_projectFps = 30.0;
    int m_canvasBgMode = 0;
    QString m_canvasBgColor = QStringLiteral("#000000");
    QString m_resourceRoot;
    bool m_resourcesReady = false;
    QString m_statusBanner;

    // Scenes & Undo/Redo
    QVector<EditorScene> m_scenes;
    int m_activeSceneIdx = 0;
    QVector<EditorScene> m_undoStack;
    QVector<EditorScene> m_redoStack;
    QVector<MediaAsset> m_mediaAssets;

    // Selection & Clipboard
    QString m_selectedElementId;
    bool m_hasClipboard = false;
    ClipElement m_clipboardElement;
    bool m_snappingEnabled = true;
    bool m_rippleEditingEnabled = false;
    double m_zoomLevel = 1.0; // 1.0 => 64 px/sec
    double m_snapIndicatorSecs = -1.0;
    int m_idCounter = 1;

    // Playback & Media Sync
    QTimer m_playTimer;
    double m_playheadSecs = 0.0;
    bool m_isPlaying = false;
    bool m_isLoading = false;
    double m_playbackFps = 0.0;
    quint64 m_frameGeneration = 0;
    QString m_activePanoPath;
    bool m_activePanoHasImu = false;
    QString m_activeBaseClipId;
    bool m_activeBaseIsPano360 = false;
    bool m_hasActiveVisual = false;
    QVariantMap m_activeBaseProps;
    QVariantList m_activeOverlayElements;
    bool m_hasOverlayMedia = false;
    QVariantMap m_activeOverlayMediaRect;
    QString m_lastFlatDecodeKey;
    QString m_lastOverlayDecodeKey;
    SharedRgbaFrame m_flatFrame;
    SharedRgbaFrame m_overlayFrame;

    // Preview UI
    bool m_abCompare = false;
    double m_abSplit = 0.5;
    bool m_showMinimap = true;
    bool m_showGuides = false;
    int m_guideType = 0; // 0=RuleOfThirds, 1=SafeArea, 2=Crosshair, 3=GoldenRatio
    double m_previewZoom = 1.0;

    // 360° Stitch
    int m_stitchMode = 0;
    bool m_stabilize = true;
    bool m_horizonCorrect = true;
    bool m_achromatization = false;
    int m_inspectMode = 0;

    // 360° Follow & Tracking
    int m_velocityStatus = 0;
    double m_velocityProgress = 0.0;
    uint64_t m_velocityRevision = 0;
    double m_imuSmoothness = 0.65;
    bool m_imuFollowPitch = false;
    bool m_imuReverse = false;
    double m_imuOffsetYaw = 0.0;
    double m_imuOffsetPitch = 0.0;
    QVariantList m_followCurvePoints;

    bool m_subjectSelectMode = false;
    QVariantList m_detectedSubjects;
    int m_subjectStatus = 0;
    double m_subjectProgress = 0.0;
    uint64_t m_subjectRevision = 0;
    uint32_t m_subjectTrackedFrames = 0;
    bool m_subjectUsedAiReid = false;
    QString m_subjectLabel;
    double m_subjectLockRatio = 0.0;
    double m_subjectSmoothness = 0.62;
    int m_subjectFramingMode = 0; // 0=Center, 1=LeftThird, 2=RightThird
    bool m_subjectFollowPitch = true;
    bool m_subjectAutoZoom = true;
    bool m_subjectShowBox = true;
    double m_subjectOffsetYaw = 0.0;
    double m_subjectOffsetPitch = 0.0;
    double m_subjectBaseFov = 86.0;
    QVariantMap m_subjectBoxRect;

    // Keyframe & Bezier UI state
    int m_selectedKfIdx = -1;
    int m_bezierPreset = 0;
    double m_bezierX1 = 0.42;
    double m_bezierY1 = 0.0;
    double m_bezierX2 = 0.58;
    double m_bezierY2 = 1.0;

    // Histogram
    QVariantList m_histRed;
    QVariantList m_histGreen;
    QVariantList m_histBlue;

    // Export
    bool m_isExporting = false;
    double m_exportProgress = 0.0;
    QString m_exportStatus = QStringLiteral("Ready");
    QString m_exportDetail;
    double m_exportFps = 0.0;
    bool m_exportHasError = false;
    QVariantList m_exportQueue;
};
