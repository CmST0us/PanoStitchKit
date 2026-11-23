// SPDX-License-Identifier: LicenseRef-Proprietary
#include "cutit_controller.h"
#include "thumbnail_provider.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMetaObject>
#include <QStandardPaths>
#include <QTextStream>

#include <algorithm>
#include <array>
#include <cmath>

namespace {

constexpr int kHistBins = 64;
constexpr double kMaxUndoDepth = 40;

double wrapYawDeg(double y) {
    double r = std::fmod(y + 180.0, 360.0);
    if (r < 0.0) r += 360.0;
    return r - 180.0;
}

double shortestYawDelta(double a, double b) {
    return wrapYawDeg(b - a);
}

void bezierPresetCoords(int preset, double &x1, double &y1, double &x2, double &y2) {
    switch (preset) {
    case 1: x1 = 0.0;  y1 = 0.0;  x2 = 1.0;  y2 = 1.0;  break; // Linear
    case 2: x1 = 0.42; y1 = 0.0;  x2 = 1.0;  y2 = 1.0;  break; // EaseIn
    case 3: x1 = 0.0;  y1 = 0.0;  x2 = 0.58; y2 = 1.0;  break; // EaseOut
    case 4: x1 = 0.22; y1 = 1.0;  x2 = 0.36; y2 = 1.0;  break; // Cinematic
    case 5: x1 = 0.85; y1 = 0.0;  x2 = 0.15; y2 = 1.0;  break; // Snap
    case 6: x1 = 0.34; y1 = 1.32; x2 = 0.64; y2 = 1.0;  break; // Overshoot
    default: x1 = 0.42; y1 = 0.0; x2 = 0.58; y2 = 1.0;  break; // EaseInOut
    }
}

QVariantList syntheticAudioWaveform(int count, uint32_t seed) {
    QVariantList out;
    out.reserve(count);
    for (int i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / std::max(1, count - 1);
        const double env = std::sin(t * 3.14159265) * 0.65 + 0.35;
        const double wave = std::abs(std::sin(t * 31.0 + seed) * 0.55 + std::cos(t * 73.0 + seed * 1.7) * 0.45);
        out.append(std::clamp(env * (0.22 + wave * 0.78), 0.08, 0.98));
    }
    return out;
}

} // namespace

CutitController::CutitController(QObject *parent)
    : QObject(parent) {
    m_engine = cutit_create(&CutitController::rustNotifyCallback, this);

    // Query PAL hardware capabilities
    if (m_engine) {
        CutitCapabilitiesC caps{};
        cutit_get_capabilities(m_engine, &caps);
        m_capsBadge = QString::fromUtf8(caps.summary_badge);
        m_gpuName = QString::fromUtf8(caps.gpu_device_name);
        m_platformName = QString::fromUtf8(caps.platform_name);
        m_aiTrackingAvailable = caps.ai_tracking_ready != 0;

        char resBuf[1024]{};
        if (cutit_resolve_resources(m_engine, "", resBuf, sizeof(resBuf)) != 0) {
            m_resourceRoot = QString::fromUtf8(resBuf);
            m_resourcesReady = true;
            cutit_set_resource_root(m_engine, resBuf);
        }
    }

    // Initialize histogram buffers
    m_histRed.reserve(kHistBins);
    m_histGreen.reserve(kHistBins);
    m_histBlue.reserve(kHistBins);
    for (int i = 0; i < kHistBins; ++i) {
        m_histRed.append(0.0);
        m_histGreen.append(0.0);
        m_histBlue.append(0.0);
    }

    // Create default Main Scene with OpenCut track layout
    EditorScene mainScene;
    initDefaultScene(mainScene, QStringLiteral("Main Scene"), true);
    m_scenes.append(mainScene);
    m_activeSceneIdx = 0;

    // 60Hz timeline transport clock (used when playing non-360° clips or empty gaps)
    m_playTimer.setInterval(16);
    connect(&m_playTimer, &QTimer::timeout, this, &CutitController::onPlaybackTick);

    updateActiveVisualSnapshot();
}

CutitController::~CutitController() {
    m_playTimer.stop();
    if (m_engine) {
        cutit_destroy(m_engine);
        m_engine = nullptr;
    }
}

void CutitController::setThumbnailProvider(ThumbnailProvider *provider) {
    m_thumbProvider = provider;
}

void CutitController::rustNotifyCallback(void *userData) {
    auto *self = static_cast<CutitController *>(userData);
    if (!self) return;
    bool expected = false;
    if (self->m_notifyPending.compare_exchange_strong(expected, true)) {
        QMetaObject::invokeMethod(self, &CutitController::onRustEngineNotify, Qt::QueuedConnection);
    }
}

void CutitController::initDefaultScene(EditorScene &scene, const QString &name, bool isMain) {
    scene.id = QStringLiteral("scene_%1").arg(m_idCounter++);
    scene.name = name;
    scene.isMain = isMain;
    scene.tracks.clear();
    scene.bookmarks.clear();

    TimelineTrack textTrack;
    textTrack.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    textTrack.name = QStringLiteral("Text");
    textTrack.type = QStringLiteral("text");
    scene.tracks.append(textTrack);

    TimelineTrack graphicTrack;
    graphicTrack.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    graphicTrack.name = QStringLiteral("Stickers");
    graphicTrack.type = QStringLiteral("graphic");
    scene.tracks.append(graphicTrack);

    TimelineTrack overlayVideo;
    overlayVideo.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    overlayVideo.name = QStringLiteral("Overlay");
    overlayVideo.type = QStringLiteral("video");
    scene.tracks.append(overlayVideo);

    TimelineTrack mainVideo;
    mainVideo.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    mainVideo.name = QStringLiteral("Main Video");
    mainVideo.type = QStringLiteral("video");
    mainVideo.isMain = true;
    scene.tracks.append(mainVideo);

    TimelineTrack audioTrack;
    audioTrack.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    audioTrack.name = QStringLiteral("Audio");
    audioTrack.type = QStringLiteral("audio");
    scene.tracks.append(audioTrack);
}

EditorScene &CutitController::activeScene() {
    if (m_scenes.isEmpty()) {
        EditorScene s;
        initDefaultScene(s, QStringLiteral("Main Scene"), true);
        m_scenes.append(s);
        m_activeSceneIdx = 0;
    }
    m_activeSceneIdx = std::clamp(m_activeSceneIdx, 0, static_cast<int>(m_scenes.size()) - 1);
    return m_scenes[m_activeSceneIdx];
}

const EditorScene &CutitController::activeScene() const {
    const int idx = std::clamp(m_activeSceneIdx, 0, static_cast<int>(m_scenes.size()) - 1);
    return m_scenes[idx];
}

ClipElement *CutitController::findElementById(const QString &id) {
    if (id.isEmpty()) return nullptr;
    for (auto &t : activeScene().tracks) {
        for (auto &el : t.elements) {
            if (el.id == id) return &el;
        }
    }
    return nullptr;
}

const ClipElement *CutitController::findElementById(const QString &id) const {
    if (id.isEmpty()) return nullptr;
    for (const auto &t : activeScene().tracks) {
        for (const auto &el : t.elements) {
            if (el.id == id) return &el;
        }
    }
    return nullptr;
}

TimelineTrack *CutitController::findTrackById(const QString &id) {
    for (auto &t : activeScene().tracks) {
        if (t.id == id) return &t;
    }
    return nullptr;
}

TimelineTrack *CutitController::findOrCreateTrackOfType(const QString &type, bool preferMain) {
    auto &tracks = activeScene().tracks;
    if (preferMain) {
        for (auto &t : tracks) {
            if (t.type == type && t.isMain) return &t;
        }
    }
    for (auto &t : tracks) {
        if (t.type == type && !t.locked) return &t;
    }
    TimelineTrack nt;
    nt.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    nt.type = type;
    if (type == QStringLiteral("text")) nt.name = QStringLiteral("Text");
    else if (type == QStringLiteral("graphic")) nt.name = QStringLiteral("Stickers");
    else if (type == QStringLiteral("effect")) nt.name = QStringLiteral("Effects");
    else if (type == QStringLiteral("audio")) nt.name = QStringLiteral("Audio");
    else nt.name = QStringLiteral("Video");

    if (type == QStringLiteral("audio")) {
        tracks.append(nt);
        return &tracks.last();
    }
    tracks.prepend(nt);
    return &tracks.first();
}

void CutitController::pushUndoSnapshot() {
    m_undoStack.append(activeScene());
    if (m_undoStack.size() > kMaxUndoDepth) {
        m_undoStack.removeFirst();
    }
    m_redoStack.clear();
    emit undoChanged();
}

void CutitController::restoreSceneSnapshot(const EditorScene &snap) {
    activeScene() = snap;
    if (!findElementById(m_selectedElementId)) {
        m_selectedElementId.clear();
    }
    emit timelineChanged();
    emit selectionChanged();
    syncActiveMediaAtPlayhead(true);
}

void CutitController::setStatusBanner(const QString &msg) {
    if (m_statusBanner != msg) {
        m_statusBanner = msg;
        emit statusBannerChanged();
    }
}

// ---------- Project & Settings ----------

void CutitController::setProjectName(const QString &name) {
    const QString trimmed = name.trimmed().isEmpty() ? QStringLiteral("Untitled Project") : name.trimmed();
    if (m_projectName != trimmed) {
        m_projectName = trimmed;
        emit projectChanged();
    }
}

void CutitController::setCanvasWidth(int w) {
    w = std::clamp(w, 320, 7680);
    if (m_canvasWidth != w) {
        m_canvasWidth = w;
        m_canvasPreset = QStringLiteral("%1×%2").arg(m_canvasWidth).arg(m_canvasHeight);
        emit projectChanged();
    }
}

void CutitController::setCanvasHeight(int h) {
    h = std::clamp(h, 240, 4320);
    if (m_canvasHeight != h) {
        m_canvasHeight = h;
        m_canvasPreset = QStringLiteral("%1×%2").arg(m_canvasWidth).arg(m_canvasHeight);
        emit projectChanged();
    }
}

void CutitController::setCanvasPreset(const QString &preset) {
    m_canvasPreset = preset;
    if (preset == QStringLiteral("16:9")) { m_canvasWidth = 1920; m_canvasHeight = 1080; }
    else if (preset == QStringLiteral("9:16")) { m_canvasWidth = 1080; m_canvasHeight = 1920; }
    else if (preset == QStringLiteral("1:1")) { m_canvasWidth = 1080; m_canvasHeight = 1080; }
    else if (preset == QStringLiteral("4:3")) { m_canvasWidth = 1440; m_canvasHeight = 1080; }
    else if (preset == QStringLiteral("21:9")) { m_canvasWidth = 2560; m_canvasHeight = 1080; }
    else if (preset == QStringLiteral("360°")) { m_canvasWidth = 3840; m_canvasHeight = 1920; }
    emit projectChanged();
}

void CutitController::setProjectFps(double fps) {
    fps = std::clamp(fps, 15.0, 120.0);
    if (std::abs(m_projectFps - fps) > 0.01) {
        m_projectFps = fps;
        emit projectChanged();
        emit playbackChanged();
    }
}

void CutitController::setCanvasBgMode(int m) {
    if (m_canvasBgMode != m) {
        m_canvasBgMode = m;
        emit projectChanged();
    }
}

void CutitController::setCanvasBgColor(const QString &c) {
    if (m_canvasBgColor != c) {
        m_canvasBgColor = c;
        emit projectChanged();
    }
}

void CutitController::setResourceRootUrl(const QUrl &dirUrl) {
    const QString local = dirUrl.isLocalFile() ? dirUrl.toLocalFile() : dirUrl.toString();
    if (!m_engine || local.isEmpty()) return;
    char resolved[1024]{};
    const QByteArray utf8 = local.toUtf8();
    if (cutit_resolve_resources(m_engine, utf8.constData(), resolved, sizeof(resolved)) != 0) {
        m_resourceRoot = QString::fromUtf8(resolved);
        m_resourcesReady = true;
        cutit_set_resource_root(m_engine, resolved);
        setStatusBanner({});
    } else {
        m_resourceRoot = local;
        m_resourcesReady = false;
        setStatusBanner(QStringLiteral("Resource bundle not found"));
    }
    emit projectChanged();
}

void CutitController::newProject() {
    setPlaying(false);
    if (m_engine) {
        cutit_clear_pano_source(m_engine);
    }
    m_activePanoPath.clear();
    m_activePanoHasImu = false;
    m_projectName = QStringLiteral("Untitled Project");
    m_scenes.clear();
    EditorScene s;
    initDefaultScene(s, QStringLiteral("Main Scene"), true);
    m_scenes.append(s);
    m_activeSceneIdx = 0;
    m_undoStack.clear();
    m_redoStack.clear();
    m_selectedElementId.clear();
    m_playheadSecs = 0.0;
    emit projectChanged();
    emit scenesChanged();
    emit timelineChanged();
    emit selectionChanged();
    emit undoChanged();
    emit playbackChanged();
    updateActiveVisualSnapshot();
}

bool CutitController::saveProjectToUrl(const QUrl &fileUrl) {
    const QString path = fileUrl.isLocalFile() ? fileUrl.toLocalFile() : fileUrl.toString();
    if (path.isEmpty()) return false;

    QJsonObject root;
    root[QStringLiteral("version")] = 1;
    root[QStringLiteral("name")] = m_projectName;
    root[QStringLiteral("canvasWidth")] = m_canvasWidth;
    root[QStringLiteral("canvasHeight")] = m_canvasHeight;
    root[QStringLiteral("canvasPreset")] = m_canvasPreset;
    root[QStringLiteral("fps")] = m_projectFps;
    root[QStringLiteral("bgColor")] = m_canvasBgColor;

    QJsonArray mediaArr;
    for (const auto &a : m_mediaAssets) {
        QJsonObject o;
        o[QStringLiteral("id")] = a.id;
        o[QStringLiteral("path")] = a.path;
        o[QStringLiteral("name")] = a.name;
        mediaArr.append(o);
    }
    root[QStringLiteral("media")] = mediaArr;

    QJsonArray sceneArr;
    for (const auto &sc : m_scenes) {
        QJsonObject so;
        so[QStringLiteral("id")] = sc.id;
        so[QStringLiteral("name")] = sc.name;
        so[QStringLiteral("isMain")] = sc.isMain;
        QJsonArray trkArr;
        for (const auto &t : sc.tracks) {
            QJsonObject to;
            to[QStringLiteral("id")] = t.id;
            to[QStringLiteral("name")] = t.name;
            to[QStringLiteral("type")] = t.type;
            to[QStringLiteral("isMain")] = t.isMain;
            QJsonArray elArr;
            for (const auto &e : t.elements) {
                QJsonObject eo;
                eo[QStringLiteral("id")] = e.id;
                eo[QStringLiteral("assetId")] = e.assetId;
                eo[QStringLiteral("sourcePath")] = e.sourcePath;
                eo[QStringLiteral("type")] = e.type;
                eo[QStringLiteral("name")] = e.name;
                eo[QStringLiteral("startSecs")] = e.startSecs;
                eo[QStringLiteral("durationSecs")] = e.durationSecs;
                eo[QStringLiteral("trimStartSecs")] = e.trimStartSecs;
                eo[QStringLiteral("isPano360")] = e.isPano360;
                eo[QStringLiteral("yaw")] = e.yaw;
                eo[QStringLiteral("pitch")] = e.pitch;
                eo[QStringLiteral("roll")] = e.roll;
                eo[QStringLiteral("fov")] = e.fov;
                eo[QStringLiteral("textContent")] = e.textContent;
                eo[QStringLiteral("graphicShape")] = e.graphicShape;
                eo[QStringLiteral("fillColor")] = e.fillColor;
                elArr.append(eo);
            }
            to[QStringLiteral("elements")] = elArr;
            trkArr.append(to);
        }
        so[QStringLiteral("tracks")] = trkArr;
        sceneArr.append(so);
    }
    root[QStringLiteral("scenes")] = sceneArr;

    QFile f(path);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return false;
    f.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
    setStatusBanner({});
    return true;
}

bool CutitController::loadProjectFromUrl(const QUrl &fileUrl) {
    const QString path = fileUrl.isLocalFile() ? fileUrl.toLocalFile() : fileUrl.toString();
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return false;
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll());
    if (!doc.isObject()) return false;
    const QJsonObject root = doc.object();
    m_projectName = root.value(QStringLiteral("name")).toString(QStringLiteral("Loaded Project"));
    m_canvasWidth = root.value(QStringLiteral("canvasWidth")).toInt(1920);
    m_canvasHeight = root.value(QStringLiteral("canvasHeight")).toInt(1080);
    m_canvasPreset = root.value(QStringLiteral("canvasPreset")).toString(QStringLiteral("16:9"));
    m_projectFps = root.value(QStringLiteral("fps")).toDouble(30.0);
    m_canvasBgColor = root.value(QStringLiteral("bgColor")).toString(QStringLiteral("#000000"));
    emit projectChanged();

    QList<QUrl> mediaUrls;
    for (const auto &v : root.value(QStringLiteral("media")).toArray()) {
        const QString mp = v.toObject().value(QStringLiteral("path")).toString();
        if (!mp.isEmpty() && QFileInfo::exists(mp)) {
            mediaUrls.append(QUrl::fromLocalFile(mp));
        }
    }
    if (!mediaUrls.isEmpty()) {
        importFileUrls(mediaUrls);
    }
    setStatusBanner({});
    return true;
}

// ---------- Scenes ----------

QVariantList CutitController::scenes() const {
    QVariantList out;
    for (int i = 0; i < m_scenes.size(); ++i) {
        const auto &sc = m_scenes[i];
        double dur = 0.0;
        for (const auto &t : sc.tracks) {
            for (const auto &e : t.elements) {
                dur = std::max(dur, e.startSecs + e.durationSecs);
            }
        }
        QVariantMap m;
        m[QStringLiteral("id")] = sc.id;
        m[QStringLiteral("name")] = sc.name;
        m[QStringLiteral("isMain")] = sc.isMain;
        m[QStringLiteral("active")] = (i == m_activeSceneIdx);
        m[QStringLiteral("durationSecs")] = dur;
        out.append(m);
    }
    return out;
}

QString CutitController::activeSceneName() const {
    if (m_scenes.isEmpty()) return QStringLiteral("Main Scene");
    return activeScene().name;
}

void CutitController::addScene(const QString &name) {
    EditorScene sc;
    const QString label = name.trimmed().isEmpty()
                              ? QStringLiteral("Scene %1").arg(m_scenes.size() + 1)
                              : name.trimmed();
    initDefaultScene(sc, label, false);
    m_scenes.append(sc);
    m_activeSceneIdx = static_cast<int>(m_scenes.size()) - 1;
    m_selectedElementId.clear();
    m_playheadSecs = 0.0;
    emit scenesChanged();
    emit timelineChanged();
    emit selectionChanged();
    emit playbackChanged();
    syncActiveMediaAtPlayhead(true);
}

void CutitController::switchScene(int index) {
    if (index < 0 || index >= m_scenes.size() || index == m_activeSceneIdx) return;
    setPlaying(false);
    m_activeSceneIdx = index;
    m_selectedElementId.clear();
    m_playheadSecs = 0.0;
    emit scenesChanged();
    emit timelineChanged();
    emit selectionChanged();
    emit playbackChanged();
    syncActiveMediaAtPlayhead(true);
}

void CutitController::renameScene(int index, const QString &name) {
    if (index < 0 || index >= m_scenes.size() || name.trimmed().isEmpty()) return;
    m_scenes[index].name = name.trimmed();
    emit scenesChanged();
}

void CutitController::deleteScene(int index) {
    if (index < 0 || index >= m_scenes.size() || m_scenes.size() <= 1 || m_scenes[index].isMain) return;
    m_scenes.removeAt(index);
    m_activeSceneIdx = std::clamp(m_activeSceneIdx, 0, static_cast<int>(m_scenes.size()) - 1);
    m_selectedElementId.clear();
    emit scenesChanged();
    emit timelineChanged();
    emit selectionChanged();
    syncActiveMediaAtPlayhead(true);
}

// ---------- Media Bin ----------

QVariantList CutitController::mediaAssets() const {
    QVariantList out;
    for (const auto &a : m_mediaAssets) {
        QVariantMap m;
        m[QStringLiteral("id")] = a.id;
        m[QStringLiteral("name")] = a.name;
        m[QStringLiteral("path")] = a.path;
        m[QStringLiteral("kind")] = a.kind;
        m[QStringLiteral("dimensionsText")] = a.dimensionsText;
        m[QStringLiteral("productName")] = a.productName;
        m[QStringLiteral("colorSpace")] = a.colorSpace;
        m[QStringLiteral("bitDepth")] = a.bitDepth;
        m[QStringLiteral("width")] = a.width;
        m[QStringLiteral("height")] = a.height;
        m[QStringLiteral("fps")] = a.fps;
        m[QStringLiteral("durationSecs")] = a.durationSecs;
        m[QStringLiteral("durationText")] = formatTimecode(a.durationSecs);
        m[QStringLiteral("fileSizeMB")] = static_cast<double>(a.fileSizeBytes) / (1024.0 * 1024.0);
        m[QStringLiteral("isPano360")] = a.isPano360;
        m[QStringLiteral("hasImuTrack")] = a.hasImuTrack;
        m[QStringLiteral("hasAudio")] = a.hasAudio;
        m[QStringLiteral("hasThumbnail")] = a.hasThumbnail;
        m[QStringLiteral("thumbUrl")] = a.hasThumbnail ? QStringLiteral("image://thumbs/%1").arg(a.id) : QString();
        out.append(m);
    }
    return out;
}

void CutitController::importFileUrls(const QList<QUrl> &urls) {
    if (!m_engine || urls.isEmpty()) return;

    constexpr uint32_t kThumbW = 192;
    constexpr uint32_t kThumbH = 108;
    std::vector<uint8_t> thumbBuf(kThumbW * kThumbH * 4, 0);

    bool mainTrackWasEmpty = true;
    for (const auto &t : activeScene().tracks) {
        if (t.isMain && !t.elements.isEmpty()) {
            mainTrackWasEmpty = false;
            break;
        }
    }

    QString firstImportedId;
    for (const QUrl &url : urls) {
        const QString local = url.isLocalFile() ? url.toLocalFile() : url.toString();
        if (local.isEmpty() || !QFileInfo::exists(local)) continue;

        // Avoid duplicate import of same path
        QString existingId;
        for (const auto &a : m_mediaAssets) {
            if (a.path == local) {
                existingId = a.id;
                break;
            }
        }
        if (!existingId.isEmpty()) {
            if (firstImportedId.isEmpty()) firstImportedId = existingId;
            continue;
        }

        CutitMediaProbeC probe{};
        uint8_t hasThumb = 0;
        const QByteArray pathUtf8 = local.toUtf8();
        if (cutit_probe_media(m_engine, pathUtf8.constData(), &probe, thumbBuf.data(), kThumbW, kThumbH, &hasThumb) != 0) {
            setStatusBanner(QStringLiteral("Import failed: %1").arg(QString::fromUtf8(probe.error_message)));
            continue;
        }

        MediaAsset asset;
        asset.id = QStringLiteral("asset_%1").arg(m_idCounter++);
        asset.path = local;
        asset.name = QString::fromUtf8(probe.display_name);
        if (asset.name.isEmpty()) asset.name = QFileInfo(local).fileName();
        asset.productName = QString::fromUtf8(probe.product_name);
        asset.dimensionsText = QString::fromUtf8(probe.dimensions_text);
        asset.colorSpace = QString::fromUtf8(probe.color_space);
        asset.bitDepth = QString::fromUtf8(probe.bit_depth);
        asset.width = static_cast<int>(probe.width);
        asset.height = static_cast<int>(probe.height);
        asset.totalFrames = static_cast<int>(probe.total_frames);
        asset.fps = probe.fps > 1.0f ? static_cast<double>(probe.fps) : 30.0;
        asset.durationSecs = probe.duration_secs > 0.05 ? probe.duration_secs : 5.0;
        asset.fileSizeBytes = static_cast<qint64>(probe.file_size_bytes);
        asset.hasAudio = probe.has_audio != 0;
        asset.isPano360 = probe.is_pano_360 != 0;
        asset.hasImuTrack = probe.has_imu_track != 0;
        asset.defaultYaw = static_cast<double>(probe.default_yaw_deg);
        asset.defaultPitch = static_cast<double>(probe.default_pitch_deg);

        switch (probe.kind) {
        case 1: asset.kind = QStringLiteral("pano360"); break;
        case 2: asset.kind = QStringLiteral("video"); break;
        case 3: asset.kind = QStringLiteral("image"); break;
        case 4: asset.kind = QStringLiteral("audio"); break;
        default: asset.kind = QStringLiteral("video"); break;
        }

        for (uint32_t i = 0; i < std::min<uint32_t>(probe.waveform_count, 128); ++i) {
            asset.waveformPeaks.append(static_cast<double>(probe.waveform_peaks[i]));
        }
        if (asset.waveformPeaks.isEmpty() && asset.hasAudio) {
            asset.waveformPeaks = syntheticAudioWaveform(96, static_cast<uint32_t>(m_idCounter * 13));
        }
        for (int i = 0; i < 140; ++i) {
            asset.imuCurve.append(static_cast<double>(probe.imu_curve[i]));
        }

        if (hasThumb != 0 && m_thumbProvider) {
            QImage img(thumbBuf.data(), static_cast<int>(kThumbW), static_cast<int>(kThumbH), QImage::Format_RGBA8888);
            m_thumbProvider->setThumbnail(asset.id, img.copy());
            asset.hasThumbnail = true;
        }

        if (firstImportedId.isEmpty()) firstImportedId = asset.id;
        m_mediaAssets.append(asset);
        setStatusBanner({});
    }

    emit mediaAssetsChanged();

    // Auto-place first imported clip onto main track if timeline was empty
    if (mainTrackWasEmpty && !firstImportedId.isEmpty()) {
        addAssetToTimeline(firstImportedId, 0.0);
    }
}

void CutitController::removeMediaAsset(const QString &assetId) {
    for (int i = 0; i < m_mediaAssets.size(); ++i) {
        if (m_mediaAssets[i].id == assetId) {
            if (m_thumbProvider) m_thumbProvider->removeThumbnail(assetId);
            m_mediaAssets.removeAt(i);
            emit mediaAssetsChanged();
            return;
        }
    }
}

void CutitController::addAssetToTimeline(const QString &assetId, double startSecs) {
    const MediaAsset *found = nullptr;
    for (const auto &a : m_mediaAssets) {
        if (a.id == assetId) {
            found = &a;
            break;
        }
    }
    if (!found) return;

    pushUndoSnapshot();

    const QString trackType = (found->kind == QStringLiteral("audio")) ? QStringLiteral("audio") : QStringLiteral("video");
    TimelineTrack *trk = findOrCreateTrackOfType(trackType, trackType == QStringLiteral("video"));
    if (!trk) return;

    double placeAt = startSecs;
    if (placeAt < 0.0) {
        placeAt = 0.0;
        for (const auto &el : trk->elements) {
            placeAt = std::max(placeAt, el.startSecs + el.durationSecs);
        }
    }

    ClipElement el;
    el.id = QStringLiteral("el_%1").arg(m_idCounter++);
    el.trackId = trk->id;
    el.assetId = found->id;
    el.sourcePath = found->path;
    el.type = (found->kind == QStringLiteral("pano360")) ? QStringLiteral("video") : found->kind;
    el.name = found->name;
    el.startSecs = std::max(0.0, placeAt);
    el.durationSecs = std::max(0.5, found->durationSecs);
    el.sourceDurationSecs = el.durationSecs;
    el.sourceFps = found->fps;
    el.sourceWidth = found->width;
    el.sourceHeight = found->height;
    el.isPano360 = found->isPano360;
    el.hasThumbnail = found->hasThumbnail;
    el.hasImuTrack = found->hasImuTrack;
    el.waveformPeaks = found->waveformPeaks;
    el.imuCurve = found->imuCurve;
    el.yaw = found->defaultYaw;
    el.pitch = found->defaultPitch;
    el.fov = 86.0;
    el.dlogLut = found->colorSpace.contains(QStringLiteral("D-Log"), Qt::CaseInsensitive) || found->isPano360;
    el.exposure = found->isPano360 ? 0.15 : 0.0;
    el.contrast = found->isPano360 ? 8.0 : 0.0;
    el.saturation = found->isPano360 ? 12.0 : 0.0;

    trk->elements.append(el);
    m_selectedElementId = el.id;

    if (el.isPano360 && m_projectName == QStringLiteral("Untitled Project")) {
        m_projectName = QFileInfo(found->path).completeBaseName();
        emit projectChanged();
    }

    emit timelineChanged();
    emit selectionChanged();
    syncActiveMediaAtPlayhead(true);
}

// ---------- Serialization of Clips & Tracks to QML ----------

QVariantMap CutitController::clipToVariantMap(const ClipElement &el) const {
    QVariantMap m;
    m[QStringLiteral("id")] = el.id;
    m[QStringLiteral("trackId")] = el.trackId;
    m[QStringLiteral("assetId")] = el.assetId;
    m[QStringLiteral("sourcePath")] = el.sourcePath;
    m[QStringLiteral("type")] = el.type;
    m[QStringLiteral("name")] = el.name;
    m[QStringLiteral("startSecs")] = el.startSecs;
    m[QStringLiteral("durationSecs")] = el.durationSecs;
    m[QStringLiteral("trimStartSecs")] = el.trimStartSecs;
    m[QStringLiteral("sourceDurationSecs")] = el.sourceDurationSecs;
    m[QStringLiteral("sourceFps")] = el.sourceFps;
    m[QStringLiteral("isPano360")] = el.isPano360;
    m[QStringLiteral("muted")] = el.muted;
    m[QStringLiteral("hidden")] = el.hidden;
    m[QStringLiteral("hasThumbnail")] = el.hasThumbnail;
    m[QStringLiteral("thumbUrl")] = el.hasThumbnail ? QStringLiteral("image://thumbs/%1").arg(el.assetId) : QString();
    m[QStringLiteral("waveformPeaks")] = el.waveformPeaks;
    m[QStringLiteral("imuCurve")] = el.imuCurve;
    m[QStringLiteral("selected")] = (el.id == m_selectedElementId);

    m[QStringLiteral("posX")] = el.posX;
    m[QStringLiteral("posY")] = el.posY;
    m[QStringLiteral("scaleX")] = el.scaleX;
    m[QStringLiteral("scaleY")] = el.scaleY;
    m[QStringLiteral("rotationDeg")] = el.rotationDeg;
    m[QStringLiteral("opacity")] = el.opacity;
    m[QStringLiteral("blendMode")] = el.blendMode;

    m[QStringLiteral("maskType")] = el.maskType;
    m[QStringLiteral("maskSizeX")] = el.maskSizeX;
    m[QStringLiteral("maskSizeY")] = el.maskSizeY;
    m[QStringLiteral("maskCenterX")] = el.maskCenterX;
    m[QStringLiteral("maskCenterY")] = el.maskCenterY;
    m[QStringLiteral("maskRotation")] = el.maskRotation;
    m[QStringLiteral("maskFeather")] = el.maskFeather;
    m[QStringLiteral("maskInvert")] = el.maskInvert;

    m[QStringLiteral("dlogLut")] = el.dlogLut;
    m[QStringLiteral("exposure")] = el.exposure;
    m[QStringLiteral("contrast")] = el.contrast;
    m[QStringLiteral("saturation")] = el.saturation;
    m[QStringLiteral("temperature")] = el.temperature;
    m[QStringLiteral("blur")] = el.blur;
    m[QStringLiteral("vignette")] = el.vignette;
    m[QStringLiteral("grain")] = el.grain;
    m[QStringLiteral("effectPreset")] = el.effectPreset;
    m[QStringLiteral("transitionIn")] = el.transitionIn;
    m[QStringLiteral("transitionInDur")] = el.transitionInDur;
    m[QStringLiteral("transitionOut")] = el.transitionOut;
    m[QStringLiteral("transitionOutDur")] = el.transitionOutDur;

    m[QStringLiteral("speed")] = el.speed;
    m[QStringLiteral("reversed")] = el.reversed;
    m[QStringLiteral("volume")] = el.volume;
    m[QStringLiteral("fadeInSecs")] = el.fadeInSecs;
    m[QStringLiteral("fadeOutSecs")] = el.fadeOutSecs;
    m[QStringLiteral("audioSeparated")] = el.audioSeparated;

    m[QStringLiteral("textContent")] = el.textContent;
    m[QStringLiteral("fontFamily")] = el.fontFamily;
    m[QStringLiteral("fontSize")] = el.fontSize;
    m[QStringLiteral("textColor")] = el.textColor;
    m[QStringLiteral("textBgColor")] = el.textBgColor;
    m[QStringLiteral("textBgOpacity")] = el.textBgOpacity;
    m[QStringLiteral("textAlign")] = el.textAlign;
    m[QStringLiteral("fontBold")] = el.fontBold;
    m[QStringLiteral("fontItalic")] = el.fontItalic;
    m[QStringLiteral("fontUnderline")] = el.fontUnderline;
    m[QStringLiteral("letterSpacing")] = el.letterSpacing;

    m[QStringLiteral("graphicShape")] = el.graphicShape;
    m[QStringLiteral("fillColor")] = el.fillColor;
    m[QStringLiteral("strokeColor")] = el.strokeColor;
    m[QStringLiteral("strokeWidth")] = el.strokeWidth;
    m[QStringLiteral("cornerRadius")] = el.cornerRadius;

    m[QStringLiteral("renderMode")] = el.renderMode;
    m[QStringLiteral("yaw")] = el.yaw;
    m[QStringLiteral("pitch")] = el.pitch;
    m[QStringLiteral("roll")] = el.roll;
    m[QStringLiteral("fov")] = el.fov;
    m[QStringLiteral("reframeTrackMode")] = el.reframeTrackMode;
    m[QStringLiteral("keyframeCount")] = static_cast<int>(el.keyframes.size());

    QVariantList kfList;
    for (int i = 0; i < el.keyframes.size(); ++i) {
        const auto &kf = el.keyframes[i];
        QVariantMap km;
        km[QStringLiteral("index")] = i;
        km[QStringLiteral("timeSecs")] = kf.timeSecs;
        km[QStringLiteral("absTimeSecs")] = el.startSecs + kf.timeSecs;
        km[QStringLiteral("yaw")] = kf.yaw;
        km[QStringLiteral("pitch")] = kf.pitch;
        km[QStringLiteral("roll")] = kf.roll;
        km[QStringLiteral("fov")] = kf.fov;
        km[QStringLiteral("easingPreset")] = kf.easingPreset;
        kfList.append(km);
    }
    m[QStringLiteral("keyframes")] = kfList;
    return m;
}

QVariantList CutitController::tracks() const {
    QVariantList out;
    for (const auto &t : activeScene().tracks) {
        QVariantMap tm;
        tm[QStringLiteral("id")] = t.id;
        tm[QStringLiteral("name")] = t.name;
        tm[QStringLiteral("type")] = t.type;
        tm[QStringLiteral("isMain")] = t.isMain;
        tm[QStringLiteral("muted")] = t.muted;
        tm[QStringLiteral("hidden")] = t.hidden;
        tm[QStringLiteral("locked")] = t.locked;
        QVariantList els;
        for (const auto &e : t.elements) {
            els.append(clipToVariantMap(e));
        }
        tm[QStringLiteral("elements")] = els;
        out.append(tm);
    }
    return out;
}

QVariantList CutitController::bookmarks() const {
    QVariantList out;
    for (double b : activeScene().bookmarks) {
        out.append(b);
    }
    return out;
}

QVariantMap CutitController::selectedElement() const {
    const auto *el = findElementById(m_selectedElementId);
    if (!el) return {};
    return clipToVariantMap(*el);
}

void CutitController::selectElement(const QString &elementId) {
    if (m_selectedElementId == elementId) return;
    m_selectedElementId = elementId;
    m_selectedKfIdx = -1;
    emit selectionChanged();
    emit timelineChanged();
    emit keyframesChanged();
    emit reframeChanged();
    updateActiveVisualSnapshot();
}

void CutitController::clearSelection() {
    if (m_selectedElementId.isEmpty()) return;
    m_selectedElementId.clear();
    m_selectedKfIdx = -1;
    emit selectionChanged();
    emit timelineChanged();
    emit keyframesChanged();
}

void CutitController::updateSelectedProp(const QString &key, const QVariant &value) {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) return;

    if (key == QStringLiteral("posX")) el->posX = std::clamp(value.toDouble(), -1.5, 1.5);
    else if (key == QStringLiteral("posY")) el->posY = std::clamp(value.toDouble(), -1.5, 1.5);
    else if (key == QStringLiteral("scaleX")) el->scaleX = std::clamp(value.toDouble(), 0.05, 4.0);
    else if (key == QStringLiteral("scaleY")) el->scaleY = std::clamp(value.toDouble(), 0.05, 4.0);
    else if (key == QStringLiteral("scaleUniform")) {
        const double s = std::clamp(value.toDouble(), 0.05, 4.0);
        el->scaleX = s;
        el->scaleY = s;
    } else if (key == QStringLiteral("rotationDeg")) el->rotationDeg = std::clamp(value.toDouble(), -360.0, 360.0);
    else if (key == QStringLiteral("opacity")) el->opacity = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("blendMode")) el->blendMode = std::clamp(value.toInt(), 0, 5);
    else if (key == QStringLiteral("maskType")) el->maskType = std::clamp(value.toInt(), 0, 7);
    else if (key == QStringLiteral("maskSizeX")) el->maskSizeX = std::clamp(value.toDouble(), 0.05, 1.5);
    else if (key == QStringLiteral("maskSizeY")) el->maskSizeY = std::clamp(value.toDouble(), 0.05, 1.5);
    else if (key == QStringLiteral("maskCenterX")) el->maskCenterX = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("maskCenterY")) el->maskCenterY = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("maskRotation")) el->maskRotation = std::clamp(value.toDouble(), -180.0, 180.0);
    else if (key == QStringLiteral("maskFeather")) el->maskFeather = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("maskInvert")) el->maskInvert = value.toBool();
    else if (key == QStringLiteral("dlogLut")) el->dlogLut = value.toBool();
    else if (key == QStringLiteral("exposure")) el->exposure = std::clamp(value.toDouble(), -2.0, 2.0);
    else if (key == QStringLiteral("contrast")) el->contrast = std::clamp(value.toDouble(), -50.0, 50.0);
    else if (key == QStringLiteral("saturation")) el->saturation = std::clamp(value.toDouble(), -100.0, 100.0);
    else if (key == QStringLiteral("temperature")) el->temperature = std::clamp(value.toInt(), 2500, 8500);
    else if (key == QStringLiteral("blur")) el->blur = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("vignette")) el->vignette = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("grain")) el->grain = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("speed")) el->speed = std::clamp(value.toDouble(), 0.25, 8.0);
    else if (key == QStringLiteral("reversed")) el->reversed = value.toBool();
    else if (key == QStringLiteral("volume")) el->volume = std::clamp(value.toDouble(), 0.0, 2.0);
    else if (key == QStringLiteral("fadeInSecs")) el->fadeInSecs = std::clamp(value.toDouble(), 0.0, 5.0);
    else if (key == QStringLiteral("fadeOutSecs")) el->fadeOutSecs = std::clamp(value.toDouble(), 0.0, 5.0);
    else if (key == QStringLiteral("muted")) el->muted = value.toBool();
    else if (key == QStringLiteral("hidden")) el->hidden = value.toBool();
    else if (key == QStringLiteral("textContent")) el->textContent = value.toString();
    else if (key == QStringLiteral("fontFamily")) el->fontFamily = value.toString();
    else if (key == QStringLiteral("fontSize")) el->fontSize = std::clamp(value.toInt(), 12, 220);
    else if (key == QStringLiteral("textColor")) el->textColor = value.toString();
    else if (key == QStringLiteral("textBgColor")) el->textBgColor = value.toString();
    else if (key == QStringLiteral("textBgOpacity")) el->textBgOpacity = std::clamp(value.toDouble(), 0.0, 1.0);
    else if (key == QStringLiteral("textAlign")) el->textAlign = std::clamp(value.toInt(), 0, 2);
    else if (key == QStringLiteral("fontBold")) el->fontBold = value.toBool();
    else if (key == QStringLiteral("fontItalic")) el->fontItalic = value.toBool();
    else if (key == QStringLiteral("fontUnderline")) el->fontUnderline = value.toBool();
    else if (key == QStringLiteral("letterSpacing")) el->letterSpacing = std::clamp(value.toDouble(), -4.0, 24.0);
    else if (key == QStringLiteral("graphicShape")) el->graphicShape = value.toString();
    else if (key == QStringLiteral("fillColor")) el->fillColor = value.toString();
    else if (key == QStringLiteral("strokeColor")) el->strokeColor = value.toString();
    else if (key == QStringLiteral("strokeWidth")) el->strokeWidth = std::clamp(value.toDouble(), 0.0, 24.0);
    else if (key == QStringLiteral("cornerRadius")) el->cornerRadius = std::clamp(value.toDouble(), 0.0, 120.0);
    else if (key == QStringLiteral("renderMode")) el->renderMode = std::clamp(value.toInt(), 0, 5);
    else if (key == QStringLiteral("yaw")) el->yaw = wrapYawDeg(value.toDouble());
    else if (key == QStringLiteral("pitch")) el->pitch = std::clamp(value.toDouble(), -90.0, 90.0);
    else if (key == QStringLiteral("roll")) el->roll = std::clamp(value.toDouble(), -180.0, 180.0);
    else if (key == QStringLiteral("fov")) el->fov = std::clamp(value.toDouble(), 15.0, activeMaxFov());
    else if (key == QStringLiteral("transitionIn")) el->transitionIn = value.toString();
    else if (key == QStringLiteral("transitionOut")) el->transitionOut = value.toString();

    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::updateElementTransform(const QString &elementId, double posX, double posY, double scaleX, double scaleY, double rotationDeg) {
    ClipElement *el = findElementById(elementId);
    if (!el) return;
    el->posX = std::clamp(posX, -1.5, 1.5);
    el->posY = std::clamp(posY, -1.5, 1.5);
    el->scaleX = std::clamp(scaleX, 0.05, 4.0);
    el->scaleY = std::clamp(scaleY, 0.05, 4.0);
    el->rotationDeg = std::clamp(rotationDeg, -360.0, 360.0);
    if (elementId == m_selectedElementId) emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::updateElementText(const QString &elementId, const QString &text) {
    ClipElement *el = findElementById(elementId);
    if (!el) return;
    el->textContent = text;
    if (elementId == m_selectedElementId) emit selectionChanged();
    emit timelineChanged();
    updateActiveVisualSnapshot();
}

// ---------- Add OpenCut Elements (Text, Graphics, Effects, Sounds, Captions) ----------

void CutitController::addTextElement(const QString &presetName, const QString &text, double startSecs) {
    pushUndoSnapshot();
    TimelineTrack *trk = findOrCreateTrackOfType(QStringLiteral("text"));
    if (!trk) return;

    ClipElement el;
    el.id = QStringLiteral("el_%1").arg(m_idCounter++);
    el.trackId = trk->id;
    el.type = QStringLiteral("text");
    el.name = presetName.isEmpty() ? QStringLiteral("Text") : presetName;
    el.textContent = text.isEmpty() ? QStringLiteral("CutIt 360° Studio") : text;
    el.startSecs = startSecs >= 0.0 ? startSecs : m_playheadSecs;
    el.durationSecs = 4.0;
    el.sourceDurationSecs = 4.0;

    if (presetName == QStringLiteral("Lower Third")) {
        el.posY = 0.62;
        el.fontSize = 34;
        el.textBgColor = QStringLiteral("#0d0d0d");
        el.textBgOpacity = 0.72;
    } else if (presetName == QStringLiteral("Caption")) {
        el.posY = 0.72;
        el.fontSize = 30;
        el.textBgColor = QStringLiteral("#000000");
        el.textBgOpacity = 0.65;
    } else if (presetName == QStringLiteral("Cinematic Title")) {
        el.posY = -0.05;
        el.fontSize = 68;
        el.letterSpacing = 6.0;
    } else {
        el.posY = 0.0;
        el.fontSize = 48;
    }

    trk->elements.append(el);
    m_selectedElementId = el.id;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::addGraphicElement(const QString &shape, const QString &label, const QString &fillHex, double startSecs) {
    pushUndoSnapshot();
    TimelineTrack *trk = findOrCreateTrackOfType(QStringLiteral("graphic"));
    if (!trk) return;

    ClipElement el;
    el.id = QStringLiteral("el_%1").arg(m_idCounter++);
    el.trackId = trk->id;
    el.type = QStringLiteral("graphic");
    el.name = label.isEmpty() ? shape : label;
    el.graphicShape = shape.isEmpty() ? QStringLiteral("rect") : shape;
    el.fillColor = fillHex.isEmpty() ? QStringLiteral("#16a8f5") : fillHex;
    el.startSecs = startSecs >= 0.0 ? startSecs : m_playheadSecs;
    el.durationSecs = 4.0;
    el.sourceDurationSecs = 4.0;
    el.posX = 0.32;
    el.posY = -0.28;
    el.scaleX = 0.45;
    el.scaleY = 0.45;

    trk->elements.append(el);
    m_selectedElementId = el.id;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::addEffectElement(const QString &preset, const QString &label, double startSecs) {
    pushUndoSnapshot();
    TimelineTrack *trk = findOrCreateTrackOfType(QStringLiteral("effect"));
    if (!trk) return;

    ClipElement el;
    el.id = QStringLiteral("el_%1").arg(m_idCounter++);
    el.trackId = trk->id;
    el.type = QStringLiteral("effect");
    el.name = label.isEmpty() ? preset : label;
    el.effectPreset = preset;
    el.startSecs = startSecs >= 0.0 ? startSecs : m_playheadSecs;
    el.durationSecs = 5.0;
    el.sourceDurationSecs = 5.0;

    if (preset == QStringLiteral("blur")) el.blur = 0.45;
    else if (preset == QStringLiteral("vignette")) el.vignette = 0.65;
    else if (preset == QStringLiteral("grain")) el.grain = 0.45;
    else if (preset == QStringLiteral("bw")) el.saturation = -100.0;
    else if (preset == QStringLiteral("warm")) { el.temperature = 6800; el.contrast = 10.0; }
    else if (preset == QStringLiteral("cool")) { el.temperature = 3900; el.contrast = 8.0; }
    else if (preset == QStringLiteral("cinematic")) { el.contrast = 16.0; el.saturation = 12.0; el.vignette = 0.42; }

    trk->elements.append(el);
    m_selectedElementId = el.id;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::addSoundElement(const QString &label, double durationSecs, double startSecs) {
    pushUndoSnapshot();
    TimelineTrack *trk = findOrCreateTrackOfType(QStringLiteral("audio"));
    if (!trk) return;

    ClipElement el;
    el.id = QStringLiteral("el_%1").arg(m_idCounter++);
    el.trackId = trk->id;
    el.type = QStringLiteral("audio");
    el.name = label;
    el.startSecs = startSecs >= 0.0 ? startSecs : m_playheadSecs;
    el.durationSecs = std::max(0.5, durationSecs);
    el.sourceDurationSecs = el.durationSecs;
    el.waveformPeaks = syntheticAudioWaveform(96, static_cast<uint32_t>(m_idCounter * 29));

    trk->elements.append(el);
    m_selectedElementId = el.id;
    emit timelineChanged();
    emit selectionChanged();
}

void CutitController::applyTransitionToSelected(const QString &transitionId, bool isOut) {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) return;
    pushUndoSnapshot();
    if (isOut) el->transitionOut = transitionId;
    else el->transitionIn = transitionId;
    emit selectionChanged();
    emit timelineChanged();
}

void CutitController::applyEffectPresetToSelected(const QString &preset) {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) {
        addEffectElement(preset, preset, m_playheadSecs);
        return;
    }
    pushUndoSnapshot();
    el->effectPreset = preset;
    if (preset == QStringLiteral("reset")) {
        el->blur = 0.0; el->vignette = 0.0; el->grain = 0.0;
        el->exposure = 0.0; el->contrast = 0.0; el->saturation = 0.0; el->temperature = 5200;
    } else if (preset == QStringLiteral("blur")) el->blur = 0.40;
    else if (preset == QStringLiteral("vignette")) el->vignette = 0.58;
    else if (preset == QStringLiteral("grain")) el->grain = 0.38;
    else if (preset == QStringLiteral("bw")) el->saturation = -100.0;
    else if (preset == QStringLiteral("warm")) { el->temperature = 6700; el->contrast = 12.0; }
    else if (preset == QStringLiteral("cool")) { el->temperature = 3800; el->contrast = 10.0; }
    else if (preset == QStringLiteral("cinematic")) { el->dlogLut = true; el->contrast = 16.0; el->saturation = 14.0; el->vignette = 0.35; }
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::importSubtitleUrl(const QUrl &fileUrl) {
    const QString local = fileUrl.isLocalFile() ? fileUrl.toLocalFile() : fileUrl.toString();
    if (local.isEmpty()) return;

    std::vector<CutitSubtitleCueC> cues(512);
    const QByteArray utf8 = local.toUtf8();
    const uint32_t count = cutit_parse_subtitle_file(utf8.constData(), cues.data(), static_cast<uint32_t>(cues.size()));
    if (count == 0) {
        setStatusBanner(QStringLiteral("No valid SRT/ASS cues found in %1").arg(QFileInfo(local).fileName()));
        return;
    }

    pushUndoSnapshot();
    TimelineTrack *trk = findOrCreateTrackOfType(QStringLiteral("text"));
    if (!trk) return;
    for (uint32_t i = 0; i < count; ++i) {
        ClipElement el;
        el.id = QStringLiteral("el_%1").arg(m_idCounter++);
        el.trackId = trk->id;
        el.type = QStringLiteral("text");
        el.name = QStringLiteral("Caption %1").arg(i + 1);
        el.textContent = QString::fromUtf8(cues[i].text);
        el.startSecs = std::max(0.0, cues[i].start_secs);
        el.durationSecs = std::max(0.4, cues[i].end_secs - cues[i].start_secs);
        el.sourceDurationSecs = el.durationSecs;
        el.posY = 0.72;
        el.fontSize = 30;
        el.textBgColor = QStringLiteral("#000000");
        el.textBgOpacity = 0.65;
        trk->elements.append(el);
    }
    emit timelineChanged();
    updateActiveVisualSnapshot();
    setStatusBanner({});
}

bool CutitController::exportSrtUrl(const QUrl &fileUrl) {
    const QString local = fileUrl.isLocalFile() ? fileUrl.toLocalFile() : fileUrl.toString();
    if (local.isEmpty()) return false;
    QFile f(local);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) return false;
    QTextStream ts(&f);

    auto fmtSrt = [](double secs) {
        const qint64 ms = std::max<qint64>(0, static_cast<qint64>(std::llround(secs * 1000.0)));
        const qint64 h = ms / 3600000;
        const qint64 m = (ms % 3600000) / 60000;
        const qint64 s = (ms % 60000) / 1000;
        const qint64 r = ms % 1000;
        return QStringLiteral("%1:%2:%3,%4")
            .arg(h, 2, 10, QLatin1Char('0'))
            .arg(m, 2, 10, QLatin1Char('0'))
            .arg(s, 2, 10, QLatin1Char('0'))
            .arg(r, 3, 10, QLatin1Char('0'));
    };

    int idx = 1;
    for (const auto &t : activeScene().tracks) {
        if (t.type != QStringLiteral("text")) continue;
        for (const auto &e : t.elements) {
            ts << idx++ << "\n"
               << fmtSrt(e.startSecs) << " --> " << fmtSrt(e.startSecs + e.durationSecs) << "\n"
               << e.textContent << "\n\n";
        }
    }
    setStatusBanner({});
    return true;
}

// ---------- OpenCut Timeline Operations ----------

void CutitController::setSnappingEnabled(bool v) {
    if (m_snappingEnabled != v) { m_snappingEnabled = v; emit timelineUiChanged(); }
}

void CutitController::setRippleEditingEnabled(bool v) {
    if (m_rippleEditingEnabled != v) { m_rippleEditingEnabled = v; emit timelineUiChanged(); }
}

void CutitController::setZoomLevel(double v) {
    v = std::clamp(v, 0.20, 8.0);
    if (std::abs(m_zoomLevel - v) > 1e-4) { m_zoomLevel = v; emit timelineUiChanged(); }
}

void CutitController::splitAtPlayhead() {
    ClipElement *target = findElementById(m_selectedElementId);
    if (!target) {
        // Fallback: split main video element under playhead
        for (auto &t : activeScene().tracks) {
            if (!t.isMain) continue;
            for (auto &e : t.elements) {
                if (m_playheadSecs > e.startSecs + 0.08 && m_playheadSecs < e.startSecs + e.durationSecs - 0.08) {
                    target = &e;
                    break;
                }
            }
        }
    }
    if (!target) return;
    if (m_playheadSecs <= target->startSecs + 0.08 || m_playheadSecs >= target->startSecs + target->durationSecs - 0.08) return;

    const QString tid = target->trackId;
    const QString eid = target->id;
    pushUndoSnapshot();
    TimelineTrack *trk = findTrackById(tid);
    if (!trk) return;
    for (int i = 0; i < trk->elements.size(); ++i) {
        if (trk->elements[i].id == eid) {
            ClipElement &left = trk->elements[i];
            const double splitOffset = m_playheadSecs - left.startSecs;
            ClipElement right = left;
            right.id = QStringLiteral("el_%1").arg(m_idCounter++);
            right.startSecs = m_playheadSecs;
            right.trimStartSecs = left.trimStartSecs + splitOffset;
            right.durationSecs = left.durationSecs - splitOffset;
            left.durationSecs = splitOffset;
            trk->elements.insert(i + 1, right);
            m_selectedElementId = right.id;
            break;
        }
    }
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::splitLeft() {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) return;
    if (m_playheadSecs <= el->startSecs + 0.05 || m_playheadSecs >= el->startSecs + el->durationSecs - 0.05) return;
    const QString id = el->id;
    pushUndoSnapshot();
    el = findElementById(id);
    if (!el) return;
    const double delta = m_playheadSecs - el->startSecs;
    el->trimStartSecs += delta;
    el->startSecs = m_playheadSecs;
    el->durationSecs -= delta;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::splitRight() {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) return;
    if (m_playheadSecs <= el->startSecs + 0.05 || m_playheadSecs >= el->startSecs + el->durationSecs - 0.05) return;
    const QString id = el->id;
    pushUndoSnapshot();
    el = findElementById(id);
    if (!el) return;
    el->durationSecs = m_playheadSecs - el->startSecs;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::duplicateSelected() {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) return;
    const QString tid = el->trackId;
    ClipElement copy = *el;
    pushUndoSnapshot();
    TimelineTrack *trk = findTrackById(tid);
    if (!trk) return;
    copy.id = QStringLiteral("el_%1").arg(m_idCounter++);
    copy.startSecs += copy.durationSecs;
    trk->elements.append(copy);
    m_selectedElementId = copy.id;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::deleteSelected() {
    if (m_selectedElementId.isEmpty()) return;
    pushUndoSnapshot();
    for (auto &t : activeScene().tracks) {
        for (int i = 0; i < t.elements.size(); ++i) {
            if (t.elements[i].id == m_selectedElementId) {
                const double removedStart = t.elements[i].startSecs;
                const double removedDur = t.elements[i].durationSecs;
                t.elements.removeAt(i);
                if (m_rippleEditingEnabled) {
                    for (auto &other : t.elements) {
                        if (other.startSecs > removedStart) {
                            other.startSecs = std::max(0.0, other.startSecs - removedDur);
                        }
                    }
                }
                m_selectedElementId.clear();
                emit timelineChanged();
                emit selectionChanged();
                syncActiveMediaAtPlayhead(true);
                return;
            }
        }
    }
}

void CutitController::copySelected() {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) return;
    m_clipboardElement = *el;
    m_hasClipboard = true;
}

void CutitController::pasteAtPlayhead() {
    if (!m_hasClipboard) return;
    pushUndoSnapshot();
    TimelineTrack *trk = findTrackById(m_clipboardElement.trackId);
    if (!trk) trk = findOrCreateTrackOfType(m_clipboardElement.type);
    if (!trk) return;
    ClipElement pasted = m_clipboardElement;
    pasted.id = QStringLiteral("el_%1").arg(m_idCounter++);
    pasted.trackId = trk->id;
    pasted.startSecs = m_playheadSecs;
    trk->elements.append(pasted);
    m_selectedElementId = pasted.id;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::separateOrRecoverAudio() {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el || el->type != QStringLiteral("video")) return;
    const QString eid = el->id;
    pushUndoSnapshot();
    el = findElementById(eid);
    if (!el) return;

    if (el->audioSeparated) {
        el->audioSeparated = false;
        el->muted = false;
    } else {
        el->audioSeparated = true;
        el->muted = true;
        ClipElement audioEl;
        audioEl.id = QStringLiteral("el_%1").arg(m_idCounter++);
        audioEl.assetId = el->assetId;
        audioEl.sourcePath = el->sourcePath;
        audioEl.type = QStringLiteral("audio");
        audioEl.name = el->name + QStringLiteral(" (Audio)");
        audioEl.startSecs = el->startSecs;
        audioEl.durationSecs = el->durationSecs;
        audioEl.trimStartSecs = el->trimStartSecs;
        audioEl.sourceDurationSecs = el->sourceDurationSecs;
        audioEl.waveformPeaks = el->waveformPeaks.isEmpty()
                                    ? syntheticAudioWaveform(96, static_cast<uint32_t>(m_idCounter * 17))
                                    : el->waveformPeaks;
        TimelineTrack *audTrk = findOrCreateTrackOfType(QStringLiteral("audio"));
        if (audTrk) {
            audioEl.trackId = audTrk->id;
            audTrk->elements.append(audioEl);
        }
    }
    emit timelineChanged();
    emit selectionChanged();
}

void CutitController::freezeFrameAtPlayhead() {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el || el->type != QStringLiteral("video")) return;
    const QString tid = el->trackId;
    ClipElement freeze = *el;
    pushUndoSnapshot();
    TimelineTrack *trk = findTrackById(tid);
    if (!trk) return;
    freeze.id = QStringLiteral("el_%1").arg(m_idCounter++);
    freeze.name = el->name + QStringLiteral(" (Freeze)");
    freeze.startSecs = m_playheadSecs;
    freeze.durationSecs = 3.0;
    freeze.trimStartSecs = std::max(0.0, m_playheadSecs - el->startSecs) + el->trimStartSecs;
    freeze.speed = 0.01;
    trk->elements.append(freeze);
    m_selectedElementId = freeze.id;
    emit timelineChanged();
    emit selectionChanged();
}

double CutitController::moveElement(const QString &elementId, const QString &targetTrackId, double proposedStartSecs, bool commitUndo) {
    ClipElement *el = findElementById(elementId);
    if (!el) return proposedStartSecs;

    double finalStart = std::max(0.0, proposedStartSecs);
    double indicator = -1.0;

    if (m_snappingEnabled) {
        std::vector<double> cTimes;
        std::vector<uint8_t> cKinds;
        cTimes.push_back(0.0);
        cKinds.push_back(4);
        cTimes.push_back(m_playheadSecs);
        cKinds.push_back(1);
        for (double bm : activeScene().bookmarks) {
            cTimes.push_back(bm);
            cKinds.push_back(3);
        }
        for (const auto &t : activeScene().tracks) {
            for (const auto &other : t.elements) {
                if (other.id == elementId) continue;
                cTimes.push_back(other.startSecs);
                cKinds.push_back(2);
                cTimes.push_back(other.startSecs + other.durationSecs);
                cKinds.push_back(2);
            }
        }
        const double thresholdSecs = 10.0 / (64.0 * m_zoomLevel);
        double snapped = finalStart;
        double ind = -1.0;
        const uint8_t hit = cutit_snap_time(
            finalStart, el->durationSecs,
            cTimes.data(), cKinds.data(), static_cast<uint32_t>(cTimes.size()),
            thresholdSecs, &snapped, &ind);
        if (hit != 0) {
            finalStart = std::max(0.0, snapped);
            indicator = ind;
        }
    }

    if (commitUndo) pushUndoSnapshot();

    el = findElementById(elementId);
    if (!el) return finalStart;
    el->startSecs = finalStart;

    if (!targetTrackId.isEmpty() && targetTrackId != el->trackId) {
        TimelineTrack *dst = findTrackById(targetTrackId);
        TimelineTrack *src = findTrackById(el->trackId);
        const bool compatible = dst && src && !dst->locked &&
            (dst->type == src->type ||
             (dst->type == QStringLiteral("video") && (el->type == QStringLiteral("video") || el->type == QStringLiteral("image"))));
        if (compatible) {
            ClipElement moved = *el;
            moved.trackId = dst->id;
            for (int i = 0; i < src->elements.size(); ++i) {
                if (src->elements[i].id == elementId) {
                    src->elements.removeAt(i);
                    break;
                }
            }
            dst->elements.append(moved);
        }
    }

    if (std::abs(m_snapIndicatorSecs - indicator) > 1e-4) {
        m_snapIndicatorSecs = indicator;
        emit timelineUiChanged();
    }
    emit timelineChanged();
    emit selectionChanged();
    syncActiveMediaAtPlayhead(false);
    return finalStart;
}

void CutitController::clearSnapIndicator() {
    if (m_snapIndicatorSecs >= 0.0) {
        m_snapIndicatorSecs = -1.0;
        emit timelineUiChanged();
    }
}

void CutitController::trimElement(const QString &elementId, bool isLeftEdge, double newEdgeSecs) {
    ClipElement *el = findElementById(elementId);
    if (!el) return;
    constexpr double kMinDur = 0.20;
    if (isLeftEdge) {
        const double maxStart = el->startSecs + el->durationSecs - kMinDur;
        const double clamped = std::clamp(newEdgeSecs, 0.0, maxStart);
        const double delta = clamped - el->startSecs;
        el->startSecs = clamped;
        el->trimStartSecs = std::max(0.0, el->trimStartSecs + delta);
        el->durationSecs -= delta;
    } else {
        const double minEnd = el->startSecs + kMinDur;
        const double newEnd = std::max(minEnd, newEdgeSecs);
        const double delta = newEnd - (el->startSecs + el->durationSecs);
        const double oldEnd = el->startSecs + el->durationSecs;
        el->durationSecs = newEnd - el->startSecs;
        if (m_rippleEditingEnabled) {
            TimelineTrack *trk = findTrackById(el->trackId);
            if (trk) {
                for (auto &other : trk->elements) {
                    if (other.id != elementId && other.startSecs >= oldEnd - 0.01) {
                        other.startSecs = std::max(0.0, other.startSecs + delta);
                    }
                }
            }
        }
    }
    emit timelineChanged();
    emit selectionChanged();
    syncActiveMediaAtPlayhead(false);
}

void CutitController::toggleElementMute(const QString &elementId) {
    ClipElement *el = findElementById(elementId);
    if (!el) return;
    el->muted = !el->muted;
    emit timelineChanged();
    emit selectionChanged();
}

void CutitController::toggleElementHidden(const QString &elementId) {
    ClipElement *el = findElementById(elementId);
    if (!el) return;
    el->hidden = !el->hidden;
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::addTrack(const QString &type) {
    pushUndoSnapshot();
    TimelineTrack nt;
    nt.id = QStringLiteral("trk_%1").arg(m_idCounter++);
    nt.type = type;
    if (type == QStringLiteral("text")) nt.name = QStringLiteral("Text %1").arg(activeScene().tracks.size() + 1);
    else if (type == QStringLiteral("graphic")) nt.name = QStringLiteral("Stickers");
    else if (type == QStringLiteral("effect")) nt.name = QStringLiteral("Effects");
    else if (type == QStringLiteral("audio")) nt.name = QStringLiteral("Audio %1").arg(activeScene().tracks.size() + 1);
    else nt.name = QStringLiteral("Video %1").arg(activeScene().tracks.size() + 1);

    if (type == QStringLiteral("audio")) activeScene().tracks.append(nt);
    else activeScene().tracks.prepend(nt);
    emit timelineChanged();
}

void CutitController::toggleTrackMute(const QString &trackId) {
    if (auto *t = findTrackById(trackId)) {
        t->muted = !t->muted;
        emit timelineChanged();
    }
}

void CutitController::toggleTrackHidden(const QString &trackId) {
    if (auto *t = findTrackById(trackId)) {
        t->hidden = !t->hidden;
        emit timelineChanged();
        updateActiveVisualSnapshot();
    }
}

void CutitController::toggleTrackLock(const QString &trackId) {
    if (auto *t = findTrackById(trackId)) {
        t->locked = !t->locked;
        emit timelineChanged();
    }
}

void CutitController::toggleBookmarkAtPlayhead() {
    auto &bms = activeScene().bookmarks;
    for (int i = 0; i < bms.size(); ++i) {
        if (std::abs(bms[i] - m_playheadSecs) < 0.15) {
            bms.removeAt(i);
            emit timelineChanged();
            return;
        }
    }
    bms.append(m_playheadSecs);
    std::sort(bms.begin(), bms.end());
    emit timelineChanged();
}

void CutitController::removeBookmark(double secs) {
    auto &bms = activeScene().bookmarks;
    for (int i = 0; i < bms.size(); ++i) {
        if (std::abs(bms[i] - secs) < 0.15) {
            bms.removeAt(i);
            emit timelineChanged();
            return;
        }
    }
}

void CutitController::undo() {
    if (m_undoStack.isEmpty()) return;
    m_redoStack.append(activeScene());
    const EditorScene prev = m_undoStack.takeLast();
    restoreSceneSnapshot(prev);
    emit undoChanged();
}

void CutitController::redo() {
    if (m_redoStack.isEmpty()) return;
    m_undoStack.append(activeScene());
    const EditorScene next = m_redoStack.takeLast();
    restoreSceneSnapshot(next);
    emit undoChanged();
}

// ---------- Playback, Timecode & Active Media Synchronization ----------

double CutitController::totalDurationSecs() const {
    double maxEnd = 0.0;
    for (const auto &t : activeScene().tracks) {
        for (const auto &e : t.elements) {
            maxEnd = std::max(maxEnd, e.startSecs + e.durationSecs);
        }
    }
    return std::max(10.0, maxEnd);
}

QString CutitController::formatTimecode(double secs) const {
    secs = std::max(0.0, secs);
    const int fps = std::max(1, static_cast<int>(std::llround(m_projectFps)));
    const qint64 totalFrames = static_cast<qint64>(std::floor(secs * fps + 1e-4));
    const qint64 ff = totalFrames % fps;
    const qint64 totalSec = totalFrames / fps;
    const qint64 ss = totalSec % 60;
    const qint64 mm = (totalSec / 60) % 60;
    const qint64 hh = totalSec / 3600;
    return QStringLiteral("%1:%2:%3:%4")
        .arg(hh, 2, 10, QLatin1Char('0'))
        .arg(mm, 2, 10, QLatin1Char('0'))
        .arg(ss, 2, 10, QLatin1Char('0'))
        .arg(ff, 2, 10, QLatin1Char('0'));
}

QString CutitController::playheadTimecode() const { return formatTimecode(m_playheadSecs); }
QString CutitController::totalTimecode() const { return formatTimecode(totalDurationSecs()); }

void CutitController::seekToTimecode(const QString &tc) {
    const QStringList parts = tc.trimmed().split(QLatin1Char(':'));
    if (parts.size() == 4) {
        const double fps = std::max(1.0, m_projectFps);
        const double s = parts[0].toInt() * 3600.0 + parts[1].toInt() * 60.0 + parts[2].toInt() + parts[3].toInt() / fps;
        setPlayheadSecs(s);
    } else if (parts.size() == 3) {
        const double s = parts[0].toInt() * 60.0 + parts[1].toInt() + parts[2].toInt() / std::max(1.0, m_projectFps);
        setPlayheadSecs(s);
    }
}

void CutitController::setPlayheadSecs(double secs) {
    secs = std::clamp(secs, 0.0, totalDurationSecs());
    if (std::abs(m_playheadSecs - secs) < 1e-4) return;
    m_playheadSecs = secs;
    emit playbackChanged();
    syncActiveMediaAtPlayhead(true);
}

void CutitController::togglePlay() {
    setPlaying(!m_isPlaying);
}

void CutitController::setPlaying(bool playing) {
    if (m_isPlaying == playing) return;
    m_isPlaying = playing;
    if (m_activeBaseIsPano360 && m_engine) {
        cutit_set_pano_playing(m_engine, playing ? 1 : 0);
    }
    if (playing) {
        if (m_playheadSecs >= totalDurationSecs() - 0.05) {
            m_playheadSecs = 0.0;
            syncActiveMediaAtPlayhead(true);
        }
        m_playTimer.start();
    } else {
        m_playTimer.stop();
        if (m_engine) cutit_set_pano_playing(m_engine, 0);
    }
    emit playbackChanged();
}

void CutitController::stepFrames(int deltaFrames) {
    setPlaying(false);
    setPlayheadSecs(m_playheadSecs + static_cast<double>(deltaFrames) / std::max(1.0, m_projectFps));
}

void CutitController::stepSeconds(double deltaSecs) {
    setPlayheadSecs(m_playheadSecs + deltaSecs);
}

void CutitController::seekToStart() {
    setPlaying(false);
    setPlayheadSecs(0.0);
}

void CutitController::seekToEnd() {
    setPlaying(false);
    setPlayheadSecs(totalDurationSecs());
}

void CutitController::onPlaybackTick() {
    if (!m_isPlaying) return;
    if (m_activeBaseIsPano360 && m_engine) {
        // When playing a 360° OSV clip, the Rust PAL hardware pipeline paces frames accurately!
        CutitPlaybackSnapshotC snap{};
        cutit_get_playback_snapshot(m_engine, &snap);
        const ClipElement *base = findElementById(m_activeBaseClipId);
        if (base && snap.has_real_source && snap.content_fps > 1.0f) {
            const double clipTime = static_cast<double>(snap.frame_index) / static_cast<double>(snap.content_fps);
            const double timelineTime = base->startSecs + std::max(0.0, clipTime - base->trimStartSecs);
            if (timelineTime >= base->startSecs + base->durationSecs - 0.04) {
                setPlaying(false);
                m_playheadSecs = base->startSecs + base->durationSecs;
                emit playbackChanged();
                return;
            }
            m_playheadSecs = timelineTime;
            m_playbackFps = static_cast<double>(snap.playback_fps);
            emit playbackChanged();
            updateActiveVisualSnapshot();
            updateSubjectBoxOverlay(static_cast<double>(snap.frame_index));
            return;
        }
    }

    // Standard 2D / Multi-clip timeline playback at 60Hz
    m_playheadSecs += 0.0166667;
    if (m_playheadSecs >= totalDurationSecs()) {
        m_playheadSecs = totalDurationSecs();
        setPlaying(false);
    }
    emit playbackChanged();
    syncActiveMediaAtPlayhead(false);
}

void CutitController::onRustEngineNotify() {
    m_notifyPending.store(false);
    if (!m_engine) return;

    CutitPlaybackSnapshotC snap{};
    cutit_get_playback_snapshot(m_engine, &snap);

    bool playbackDirty = false;
    if (m_isLoading != (snap.is_loading != 0)) {
        m_isLoading = snap.is_loading != 0;
        playbackDirty = true;
    }
    if (std::abs(m_playbackFps - static_cast<double>(snap.playback_fps)) > 0.25) {
        m_playbackFps = static_cast<double>(snap.playback_fps);
        playbackDirty = true;
    }
    if (snap.frame_generation != m_frameGeneration) {
        m_frameGeneration = snap.frame_generation;
        emit frameChanged();
        refreshHistogramFromEngine();
        updateSubjectBoxOverlay(static_cast<double>(snap.frame_index));
    }
    if (playbackDirty) emit playbackChanged();

    // Poll IMU velocity analysis progress
    uint8_t vStat = 0;
    float vProg = 0.0f;
    uint64_t vRev = 0;
    cutit_get_velocity_state(m_engine, &vStat, &vProg, &vRev);
    if (vStat != m_velocityStatus || std::abs(vProg - m_velocityProgress) > 0.01 || vRev != m_velocityRevision) {
        m_velocityStatus = vStat;
        m_velocityProgress = vProg;
        m_velocityRevision = vRev;
        updateFollowCurve();
        emit reframeChanged();
    }

    // Poll AI Subject Tracking progress
    CutitSubjectStateC sst{};
    cutit_get_subject_track_state(m_engine, &sst);
    if (sst.status != m_subjectStatus ||
        std::abs(sst.progress - m_subjectProgress) > 0.005 ||
        sst.revision != m_subjectRevision ||
        sst.tracked_frames != m_subjectTrackedFrames) {
        m_subjectStatus = sst.status;
        m_subjectProgress = sst.progress;
        m_subjectRevision = sst.revision;
        m_subjectTrackedFrames = sst.tracked_frames;
        m_subjectUsedAiReid = sst.used_ai_reid != 0;
        m_subjectLabel = QString::fromUtf8(sst.target_label);
        m_subjectLockRatio = sst.lock_ratio;
        updateFollowCurve();
        updateSubjectBoxOverlay(static_cast<double>(snap.frame_index));
        emit subjectChanged();
        emit reframeChanged();
    }

    // Poll Hardware Export progress
    CutitExportStateC ex{};
    cutit_get_export_state(m_engine, &ex);
    const QString stStr = QString::fromUtf8(ex.status);
    const QString dtStr = QString::fromUtf8(ex.detail);
    if (m_isExporting != (ex.is_exporting != 0) ||
        std::abs(m_exportProgress - ex.progress_ratio) > 0.004 ||
        m_exportStatus != stStr ||
        m_exportHasError != (ex.has_error != 0)) {
        m_isExporting = ex.is_exporting != 0;
        m_exportProgress = ex.progress_ratio;
        m_exportStatus = stStr.isEmpty() ? QStringLiteral("Ready") : stStr;
        m_exportDetail = dtStr;
        m_exportFps = ex.fps;
        m_exportHasError = ex.has_error != 0;
        if (!m_exportQueue.isEmpty()) {
            QVariantMap last = m_exportQueue.last().toMap();
            last[QStringLiteral("progress")] = m_exportProgress;
            last[QStringLiteral("status")] = m_exportStatus;
            last[QStringLiteral("done")] = ex.is_finished != 0;
            last[QStringLiteral("error")] = m_exportHasError;
            m_exportQueue.last() = last;
        }
        emit exportChanged();
    }
}

void CutitController::ensurePanoSourceActivated(const QString &path, bool hasImu) {
    if (!m_engine || path.isEmpty() || path == m_activePanoPath) return;
    CutitMediaProbeC probe{};
    const QByteArray utf8 = path.toUtf8();
    if (cutit_activate_pano_source(m_engine, utf8.constData(), &probe) == 0) {
        m_activePanoPath = path;
        m_activePanoHasImu = hasImu || (probe.has_imu_track != 0);
        applyStitchConfigToEngine();
        emit reframeChanged();
        setStatusBanner({});
    }
}

void CutitController::syncActiveMediaAtPlayhead(bool forceSeek) {
    // Find active base video/image clip (prefer Main track, then lowest video track) and optional overlay clip
    const ClipElement *baseClip = nullptr;
    const ClipElement *overlayMediaClip = nullptr;

    for (const auto &t : activeScene().tracks) {
        if (t.hidden || t.type != QStringLiteral("video")) continue;
        for (const auto &e : t.elements) {
            if (e.hidden) continue;
            if (m_playheadSecs >= e.startSecs && m_playheadSecs <= e.startSecs + e.durationSecs) {
                if (t.isMain || !baseClip) {
                    if (baseClip && t.isMain) overlayMediaClip = baseClip;
                    baseClip = &e;
                } else if (!overlayMediaClip) {
                    overlayMediaClip = &e;
                }
            }
        }
    }

    if (baseClip) {
        m_activeBaseClipId = baseClip->id;
        m_activeBaseIsPano360 = baseClip->isPano360;
        m_hasActiveVisual = true;
        const double localMediaSecs = std::max(0.0, (m_playheadSecs - baseClip->startSecs) * baseClip->speed + baseClip->trimStartSecs);

        if (baseClip->isPano360) {
            ensurePanoSourceActivated(baseClip->sourcePath, baseClip->hasImuTrack);
            if (forceSeek && m_engine) {
                const uint32_t frameIdx = static_cast<uint32_t>(std::max<long long>(0, std::llround(localMediaSecs * baseClip->sourceFps)));
                cutit_seek_pano_frame(m_engine, frameIdx);
                updateSubjectBoxOverlay(static_cast<double>(frameIdx));
            }
        } else if (m_engine && !baseClip->sourcePath.isEmpty()) {
            const int bucket = static_cast<int>(std::floor(localMediaSecs * 30.0));
            const QString decKey = QStringLiteral("%1#%2").arg(baseClip->sourcePath).arg(bucket);
            if (forceSeek || decKey != m_lastFlatDecodeKey) {
                m_lastFlatDecodeKey = decKey;
                std::vector<uint8_t> tmp(1920 * 1080 * 4);
                uint32_t w = 0, h = 0;
                const QByteArray pUtf8 = baseClip->sourcePath.toUtf8();
                if (cutit_decode_media_frame_rgba(m_engine, pUtf8.constData(), localMediaSecs, tmp.data(), tmp.size(), &w, &h) != 0 && w > 0 && h > 0) {
                    const size_t bytes = static_cast<size_t>(w) * h * 4;
                    tmp.resize(bytes);
                    QMutexLocker lk(&m_flatFrame.mutex);
                    m_flatFrame.width = w;
                    m_flatFrame.height = h;
                    m_flatFrame.rgba = std::move(tmp);
                    m_flatFrame.generation++;
                    m_frameGeneration++;
                    emit frameChanged();
                }
            }
        }
    } else {
        m_activeBaseClipId.clear();
        m_activeBaseIsPano360 = false;
        m_hasActiveVisual = false;
    }

    // Optional PiP overlay video/image
    m_hasOverlayMedia = false;
    if (overlayMediaClip && m_engine && !overlayMediaClip->sourcePath.isEmpty() && !overlayMediaClip->isPano360) {
        const double ovSecs = std::max(0.0, (m_playheadSecs - overlayMediaClip->startSecs) + overlayMediaClip->trimStartSecs);
        const int bucket = static_cast<int>(std::floor(ovSecs * 24.0));
        const QString ovKey = QStringLiteral("%1#%2").arg(overlayMediaClip->sourcePath).arg(bucket);
        if (forceSeek || ovKey != m_lastOverlayDecodeKey) {
            m_lastOverlayDecodeKey = ovKey;
            std::vector<uint8_t> tmp(1920 * 1080 * 4);
            uint32_t w = 0, h = 0;
            const QByteArray pUtf8 = overlayMediaClip->sourcePath.toUtf8();
            if (cutit_decode_media_frame_rgba(m_engine, pUtf8.constData(), ovSecs, tmp.data(), tmp.size(), &w, &h) != 0 && w > 0 && h > 0) {
                tmp.resize(static_cast<size_t>(w) * h * 4);
                QMutexLocker lk(&m_overlayFrame.mutex);
                m_overlayFrame.width = w;
                m_overlayFrame.height = h;
                m_overlayFrame.rgba = std::move(tmp);
                m_overlayFrame.generation++;
                m_frameGeneration++;
                emit frameChanged();
            }
        }
        m_hasOverlayMedia = true;
        QVariantMap om;
        om[QStringLiteral("cx")] = 0.5 + overlayMediaClip->posX * 0.5;
        om[QStringLiteral("cy")] = 0.5 + overlayMediaClip->posY * 0.5;
        om[QStringLiteral("halfW")] = 0.22 * overlayMediaClip->scaleX;
        om[QStringLiteral("halfH")] = 0.22 * overlayMediaClip->scaleY;
        om[QStringLiteral("opacity")] = overlayMediaClip->opacity;
        om[QStringLiteral("rotationDeg")] = overlayMediaClip->rotationDeg;
        m_activeOverlayMediaRect = om;
    }

    updateActiveVisualSnapshot();
}

void CutitController::updateActiveVisualSnapshot() {
    const ClipElement *base = findElementById(m_activeBaseClipId);
    QVariantMap bp;
    if (base) {
        bp = clipToVariantMap(*base);
        // Apply live keyframe interpolation when paused/scrubbing
        if (base->isPano360 && base->reframeTrackMode == 0 && base->keyframes.size() >= 2) {
            double y = base->yaw, p = base->pitch, r = base->roll, f = base->fov;
            const double relFrame = std::max(0.0, (m_playheadSecs - base->startSecs) * base->sourceFps);
            evalKeyframesAtFramePos(relFrame, y, p, r, f);
            bp[QStringLiteral("yaw")] = y;
            bp[QStringLiteral("pitch")] = p;
            bp[QStringLiteral("roll")] = r;
            bp[QStringLiteral("fov")] = f;
        }
        // Apply active effect-track modifiers on top of base clip!
        for (const auto &t : activeScene().tracks) {
            if (t.hidden || t.type != QStringLiteral("effect")) continue;
            for (const auto &ef : t.elements) {
                if (ef.hidden) continue;
                if (m_playheadSecs >= ef.startSecs && m_playheadSecs <= ef.startSecs + ef.durationSecs) {
                    bp[QStringLiteral("blur")] = std::clamp(bp.value(QStringLiteral("blur")).toDouble() + ef.blur, 0.0, 1.0);
                    bp[QStringLiteral("vignette")] = std::clamp(bp.value(QStringLiteral("vignette")).toDouble() + ef.vignette, 0.0, 1.0);
                    bp[QStringLiteral("grain")] = std::clamp(bp.value(QStringLiteral("grain")).toDouble() + ef.grain, 0.0, 1.0);
                    bp[QStringLiteral("contrast")] = std::clamp(bp.value(QStringLiteral("contrast")).toDouble() + ef.contrast, -50.0, 50.0);
                    bp[QStringLiteral("saturation")] = std::clamp(bp.value(QStringLiteral("saturation")).toDouble() + ef.saturation, -100.0, 100.0);
                }
            }
        }
    }
    m_activeBaseProps = bp;

    // Collect active Text & Graphic overlay elements for crisp HiDPI QML rendering + direct canvas manipulation
    QVariantList overlays;
    for (int ti = static_cast<int>(activeScene().tracks.size()) - 1; ti >= 0; --ti) {
        const auto &t = activeScene().tracks[ti];
        if (t.hidden || (t.type != QStringLiteral("text") && t.type != QStringLiteral("graphic"))) continue;
        for (const auto &el : t.elements) {
            if (el.hidden) continue;
            if (m_playheadSecs >= el.startSecs && m_playheadSecs <= el.startSecs + el.durationSecs) {
                overlays.append(clipToVariantMap(el));
            }
        }
    }
    m_activeOverlayElements = overlays;
    emit activeVisualChanged();
}

void CutitController::refreshHistogramFromEngine() {
    if (!m_engine) return;
    std::array<uint32_t, kHistBins> r{}, g{}, b{};
    cutit_get_histogram(m_engine, r.data(), g.data(), b.data());
    uint32_t peak = 1;
    for (int i = 0; i < kHistBins; ++i) {
        peak = std::max({peak, r[i], g[i], b[i]});
    }
    for (int i = 0; i < kHistBins; ++i) {
        m_histRed[i] = static_cast<double>(r[i]) / static_cast<double>(peak);
        m_histGreen[i] = static_cast<double>(g[i]) / static_cast<double>(peak);
        m_histBlue[i] = static_cast<double>(b[i]) / static_cast<double>(peak);
    }
    emit histogramChanged();
}

// ---------- Preview UI & 360° Stitch Options ----------

void CutitController::setAbCompare(bool v) { if (m_abCompare != v) { m_abCompare = v; emit previewUiChanged(); } }
void CutitController::setAbSplit(double v) { v = std::clamp(v, 0.05, 0.95); if (std::abs(m_abSplit - v) > 1e-4) { m_abSplit = v; emit previewUiChanged(); } }
void CutitController::setShowMinimap(bool v) { if (m_showMinimap != v) { m_showMinimap = v; emit previewUiChanged(); } }
void CutitController::setShowGuides(bool v) { if (m_showGuides != v) { m_showGuides = v; emit previewUiChanged(); } }
void CutitController::setGuideType(int v) { if (m_guideType != v) { m_guideType = v; emit previewUiChanged(); } }
void CutitController::setPreviewZoom(double v) { v = std::clamp(v, 0.25, 3.0); if (std::abs(m_previewZoom - v) > 1e-4) { m_previewZoom = v; emit previewUiChanged(); } }

void CutitController::applyStitchConfigToEngine() {
    if (!m_engine) return;
    CutitPanoStitchConfigC cfg{};
    cfg.stitch_mode = m_stitchMode;
    cfg.stabilize = m_stabilize ? 1 : 0;
    cfg.horizon_correct = m_horizonCorrect ? 1 : 0;
    cfg.achromatization = m_achromatization ? 1 : 0;
    cfg.inspect_mode = m_inspectMode;
    cutit_set_pano_stitch_config(m_engine, &cfg);
}

void CutitController::setStitchMode(int v) { if (m_stitchMode != v) { m_stitchMode = v; applyStitchConfigToEngine(); emit stitchChanged(); } }
void CutitController::setStabilize(bool v) { if (m_stabilize != v) { m_stabilize = v; applyStitchConfigToEngine(); emit stitchChanged(); } }
void CutitController::setHorizonCorrect(bool v) { if (m_horizonCorrect != v) { m_horizonCorrect = v; applyStitchConfigToEngine(); emit stitchChanged(); } }
void CutitController::setAchromatization(bool v) { if (m_achromatization != v) { m_achromatization = v; applyStitchConfigToEngine(); emit stitchChanged(); } }
void CutitController::setInspectMode(int v) {
    if (m_inspectMode != v) {
        m_inspectMode = v;
        applyStitchConfigToEngine();
        // Sync render mode for Seam / Fisheye / Frustum inspect views
        if (ClipElement *base = findElementById(m_activeBaseClipId)) {
            if (base->isPano360) {
                if (v == 1) base->renderMode = 4;
                else if (v == 2) base->renderMode = 5;
                else if (v == 3) base->renderMode = 3;
                else if (base->renderMode >= 4) base->renderMode = 0;
                emit selectionChanged();
            }
        }
        emit stitchChanged();
        updateActiveVisualSnapshot();
    }
}

// ---------- 360° Interactive Orbit, Projections, Keyframes, Movement Follow & AI Subject Tracking ----------

int CutitController::reframeTrackMode() const {
    const ClipElement *el = findElementById(m_selectedElementId);
    if (!el || !el->isPano360) el = findElementById(m_activeBaseClipId);
    return (el && el->isPano360) ? el->reframeTrackMode : 0;
}

void CutitController::setReframeTrackMode(int m) {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el || !el->isPano360) el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360) return;
    m = std::clamp(m, 0, 2);
    if (el->reframeTrackMode == m) return;
    el->reframeTrackMode = m;
    if (m == 1 && m_engine && m_velocityStatus == 0) {
        cutit_start_velocity_analysis(m_engine);
    }
    if (m != 2) {
        m_subjectSelectMode = false;
        emit subjectChanged();
    }
    updateFollowCurve();
    emit reframeChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

double CutitController::activeMaxFov() const {
    const ClipElement *el = findElementById(m_activeBaseClipId);
    if (el && (el->renderMode == 1 || el->renderMode == 2)) return 165.0;
    return 140.0;
}

void CutitController::orbitCamera(double deltaYawDeg, double deltaPitchDeg) {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360) return;
    if (el->reframeTrackMode == 1) {
        setImuOffsetYaw(m_imuOffsetYaw + deltaYawDeg);
        setImuOffsetPitch(m_imuOffsetPitch + deltaPitchDeg);
        return;
    }
    if (el->reframeTrackMode == 2 && hasSubjectTrack()) {
        setSubjectOffsetYaw(m_subjectOffsetYaw + deltaYawDeg);
        setSubjectOffsetPitch(m_subjectOffsetPitch + deltaPitchDeg);
        return;
    }
    el->yaw = wrapYawDeg(el->yaw + deltaYawDeg);
    el->pitch = std::clamp(el->pitch + deltaPitchDeg, -90.0, 90.0);
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::zoomFov(double deltaFovDeg) {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360) return;
    el->fov = std::clamp(el->fov + deltaFovDeg, 15.0, activeMaxFov());
    m_subjectBaseFov = el->fov;
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

void CutitController::resetCamera() {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360) return;
    el->renderMode = 0;
    el->yaw = 0.0;
    el->pitch = 0.0;
    el->roll = 0.0;
    el->fov = 86.0;
    m_imuOffsetYaw = 0.0;
    m_imuOffsetPitch = 0.0;
    m_subjectOffsetYaw = 0.0;
    m_subjectOffsetPitch = 0.0;
    emit selectionChanged();
    emit reframeChanged();
    emit subjectChanged();
    updateActiveVisualSnapshot();
}

void CutitController::applyProjectionPreset(const QString &preset) {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360) return;
    if (preset == QStringLiteral("standard")) { el->renderMode = 0; el->fov = 86.0; el->pitch = 0.0; el->roll = 0.0; }
    else if (preset == QStringLiteral("wide")) { el->renderMode = 0; el->fov = 114.0; el->pitch = -4.0; }
    else if (preset == QStringLiteral("fisheye")) { el->renderMode = 1; el->fov = 135.0; }
    else if (preset == QStringLiteral("tinyplanet")) { el->renderMode = 2; el->pitch = -86.0; el->fov = 152.0; }
    else if (preset == QStringLiteral("overcapture")) { el->renderMode = 0; el->fov = 62.0; }
    else if (preset == QStringLiteral("equirect")) { el->renderMode = 3; }
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

// Keyframes & Cubic Bezier
bool CutitController::hasAnimatedKeyframes() const {
    const ClipElement *el = findElementById(m_activeBaseClipId);
    return el && el->isPano360 && el->reframeTrackMode == 0 && el->keyframes.size() >= 2;
}

void CutitController::evalKeyframesAtFramePos(double framePos, double &yaw, double &pitch, double &roll, double &fov) const {
    const ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || el->keyframes.isEmpty()) return;
    const double tSec = framePos / std::max(1.0, el->sourceFps);
    const auto &kfs = el->keyframes;
    if (tSec <= kfs.first().timeSecs) {
        yaw = kfs.first().yaw; pitch = kfs.first().pitch; roll = kfs.first().roll; fov = kfs.first().fov;
        return;
    }
    if (tSec >= kfs.last().timeSecs) {
        yaw = kfs.last().yaw; pitch = kfs.last().pitch; roll = kfs.last().roll; fov = kfs.last().fov;
        return;
    }
    for (int i = 0; i + 1 < kfs.size(); ++i) {
        const auto &a = kfs[i];
        const auto &b = kfs[i + 1];
        if (tSec >= a.timeSecs && tSec <= b.timeSecs) {
            const double span = std::max(1e-5, b.timeSecs - a.timeSecs);
            const double u = std::clamp((tSec - a.timeSecs) / span, 0.0, 1.0);
            const double e = cutit_eval_cubic_bezier(a.x1, a.y1, a.x2, a.y2, u);
            yaw = wrapYawDeg(a.yaw + shortestYawDelta(a.yaw, b.yaw) * e);
            pitch = a.pitch + (b.pitch - a.pitch) * e;
            roll = a.roll + (b.roll - a.roll) * e;
            fov = a.fov + (b.fov - a.fov) * e;
            return;
        }
    }
}

QVariantList CutitController::selectedClipKeyframes() const {
    const ClipElement *el = findElementById(m_selectedElementId);
    if (!el) el = findElementById(m_activeBaseClipId);
    if (!el) return {};
    return clipToVariantMap(*el).value(QStringLiteral("keyframes")).toList();
}

void CutitController::setSelectedKeyframeIndex(int idx) {
    ClipElement *el = findElementById(m_selectedElementId);
    if (!el) el = findElementById(m_activeBaseClipId);
    if (!el || idx < 0 || idx >= el->keyframes.size()) {
        m_selectedKfIdx = -1;
        emit keyframesChanged();
        return;
    }
    m_selectedKfIdx = idx;
    const auto &kf = el->keyframes[idx];
    m_bezierPreset = kf.easingPreset;
    m_bezierX1 = kf.x1; m_bezierY1 = kf.y1; m_bezierX2 = kf.x2; m_bezierY2 = kf.y2;
    setPlayheadSecs(el->startSecs + kf.timeSecs);
    emit keyframesChanged();
}

void CutitController::addOrUpdateKeyframe() {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360) return;
    pushUndoSnapshot();
    el = findElementById(m_activeBaseClipId);
    if (!el) return;

    const double relSec = std::clamp(m_playheadSecs - el->startSecs, 0.0, el->durationSecs);
    for (int i = 0; i < el->keyframes.size(); ++i) {
        if (std::abs(el->keyframes[i].timeSecs - relSec) < 0.08) {
            el->keyframes[i].yaw = el->yaw;
            el->keyframes[i].pitch = el->pitch;
            el->keyframes[i].roll = el->roll;
            el->keyframes[i].fov = el->fov;
            m_selectedKfIdx = i;
            emit keyframesChanged();
            emit timelineChanged();
            return;
        }
    }
    ReframeKeyframe kf;
    kf.id = QStringLiteral("kf_%1").arg(m_idCounter++);
    kf.timeSecs = relSec;
    kf.yaw = el->yaw;
    kf.pitch = el->pitch;
    kf.roll = el->roll;
    kf.fov = el->fov;
    kf.easingPreset = m_bezierPreset;
    kf.x1 = m_bezierX1; kf.y1 = m_bezierY1; kf.x2 = m_bezierX2; kf.y2 = m_bezierY2;
    el->keyframes.append(kf);
    std::sort(el->keyframes.begin(), el->keyframes.end(),
              [](const ReframeKeyframe &a, const ReframeKeyframe &b) { return a.timeSecs < b.timeSecs; });
    for (int i = 0; i < el->keyframes.size(); ++i) {
        if (el->keyframes[i].id == kf.id) { m_selectedKfIdx = i; break; }
    }
    emit keyframesChanged();
    emit timelineChanged();
}

void CutitController::deleteSelectedKeyframe() {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || m_selectedKfIdx < 0 || m_selectedKfIdx >= el->keyframes.size()) return;
    pushUndoSnapshot();
    el = findElementById(m_activeBaseClipId);
    if (!el) return;
    el->keyframes.removeAt(m_selectedKfIdx);
    m_selectedKfIdx = std::min(m_selectedKfIdx, static_cast<int>(el->keyframes.size()) - 1);
    emit keyframesChanged();
    emit timelineChanged();
    updateActiveVisualSnapshot();
}

void CutitController::stepKeyframe(int dir) {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || el->keyframes.isEmpty()) return;
    const double relSec = m_playheadSecs - el->startSecs;
    if (dir > 0) {
        for (int i = 0; i < el->keyframes.size(); ++i) {
            if (el->keyframes[i].timeSecs > relSec + 0.05) {
                setSelectedKeyframeIndex(i);
                return;
            }
        }
    } else {
        for (int i = static_cast<int>(el->keyframes.size()) - 1; i >= 0; --i) {
            if (el->keyframes[i].timeSecs < relSec - 0.05) {
                setSelectedKeyframeIndex(i);
                return;
            }
        }
    }
}

void CutitController::setBezierPreset(int preset) {
    m_bezierPreset = std::clamp(preset, 0, 6);
    bezierPresetCoords(m_bezierPreset, m_bezierX1, m_bezierY1, m_bezierX2, m_bezierY2);
    if (ClipElement *el = findElementById(m_activeBaseClipId)) {
        if (m_selectedKfIdx >= 0 && m_selectedKfIdx < el->keyframes.size()) {
            auto &kf = el->keyframes[m_selectedKfIdx];
            kf.easingPreset = m_bezierPreset;
            kf.x1 = m_bezierX1; kf.y1 = m_bezierY1; kf.x2 = m_bezierX2; kf.y2 = m_bezierY2;
        }
    }
    emit keyframesChanged();
}

void CutitController::setBezierPoints(double x1, double y1, double x2, double y2) {
    m_bezierX1 = std::clamp(x1, 0.0, 1.0);
    m_bezierY1 = std::clamp(y1, -0.4, 1.4);
    m_bezierX2 = std::clamp(x2, 0.0, 1.0);
    m_bezierY2 = std::clamp(y2, -0.4, 1.4);
    if (ClipElement *el = findElementById(m_activeBaseClipId)) {
        if (m_selectedKfIdx >= 0 && m_selectedKfIdx < el->keyframes.size()) {
            auto &kf = el->keyframes[m_selectedKfIdx];
            kf.x1 = m_bezierX1; kf.y1 = m_bezierY1; kf.x2 = m_bezierX2; kf.y2 = m_bezierY2;
        }
    }
    emit keyframesChanged();
}

// Movement Follow (IMU + Visual FOE)
void CutitController::setImuSmoothness(double v) { v = std::clamp(v, 0.0, 1.0); if (std::abs(m_imuSmoothness - v) > 1e-4) { m_imuSmoothness = v; updateFollowCurve(); emit reframeChanged(); } }
void CutitController::setImuFollowPitch(bool v) { if (m_imuFollowPitch != v) { m_imuFollowPitch = v; emit reframeChanged(); } }
void CutitController::setImuReverse(bool v) { if (m_imuReverse != v) { m_imuReverse = v; updateFollowCurve(); emit reframeChanged(); } }
void CutitController::setImuOffsetYaw(double v) { v = wrapYawDeg(v); if (std::abs(m_imuOffsetYaw - v) > 1e-4) { m_imuOffsetYaw = v; updateFollowCurve(); emit reframeChanged(); } }
void CutitController::setImuOffsetPitch(double v) { v = std::clamp(v, -60.0, 60.0); if (std::abs(m_imuOffsetPitch - v) > 1e-4) { m_imuOffsetPitch = v; emit reframeChanged(); } }

void CutitController::startVelocityAnalysis() {
    if (!m_engine) return;
    cutit_start_velocity_analysis(m_engine);
}

void CutitController::updateFollowCurve() {
    m_followCurvePoints.clear();
    if (!m_engine) return;
    constexpr uint32_t kPts = 128;
    std::array<float, kPts> buf{};
    uint32_t n = 0;
    const int mode = reframeTrackMode();
    if (mode == 1) {
        n = cutit_get_imu_track_curve(m_engine, static_cast<float>(m_imuSmoothness), static_cast<float>(m_imuOffsetYaw), m_imuReverse ? 1 : 0, buf.data(), kPts);
    } else if (mode == 2 && hasSubjectTrack()) {
        n = cutit_get_subject_track_curve(m_engine, static_cast<float>(m_subjectSmoothness), static_cast<float>(m_subjectOffsetYaw), buf.data(), kPts);
    }
    for (uint32_t i = 0; i < n; ++i) {
        m_followCurvePoints.append(static_cast<double>(buf[i]));
    }
}

void CutitController::bakeImuKeyframes() {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360 || !m_engine) return;
    std::vector<CutitKeyframeC> out(256);
    const uint32_t n = cutit_bake_imu_keyframes(
        m_engine, static_cast<float>(m_imuSmoothness), m_imuFollowPitch ? 1 : 0, m_imuReverse ? 1 : 0,
        static_cast<float>(m_imuOffsetYaw), static_cast<float>(m_imuOffsetPitch),
        static_cast<float>(el->roll), static_cast<float>(el->fov),
        2.0f, static_cast<uint32_t>(out.size()), out.data());
    if (n == 0) return;

    pushUndoSnapshot();
    el = findElementById(m_activeBaseClipId);
    if (!el) return;
    el->keyframes.clear();
    for (uint32_t i = 0; i < n; ++i) {
        ReframeKeyframe kf;
        kf.id = QStringLiteral("kf_%1").arg(m_idCounter++);
        kf.timeSecs = out[i].pos * el->durationSecs;
        kf.yaw = out[i].yaw_deg;
        kf.pitch = out[i].pitch_deg;
        kf.roll = out[i].roll_deg;
        kf.fov = out[i].fov_deg;
        el->keyframes.append(kf);
    }
    el->reframeTrackMode = 0;
    emit keyframesChanged();
    emit reframeChanged();
    emit timelineChanged();
}

// AI 80-Class Subject Tracking & Re-ID
void CutitController::setSubjectSelectMode(bool v) {
    if (m_subjectSelectMode == v) return;
    m_subjectSelectMode = v;
    if (v) {
        setPlaying(false);
        detectViewportSubjects();
    } else {
        m_detectedSubjects.clear();
    }
    emit subjectChanged();
}

void CutitController::setSubjectSmoothness(double v) { v = std::clamp(v, 0.0, 1.0); if (std::abs(m_subjectSmoothness - v) > 1e-4) { m_subjectSmoothness = v; updateFollowCurve(); emit subjectChanged(); } }
void CutitController::setSubjectFramingMode(int v) { v = std::clamp(v, 0, 2); if (m_subjectFramingMode != v) { m_subjectFramingMode = v; emit subjectChanged(); } }
void CutitController::setSubjectFollowPitch(bool v) { if (m_subjectFollowPitch != v) { m_subjectFollowPitch = v; emit subjectChanged(); } }
void CutitController::setSubjectAutoZoom(bool v) { if (m_subjectAutoZoom != v) { m_subjectAutoZoom = v; emit subjectChanged(); } }
void CutitController::setSubjectShowBox(bool v) { if (m_subjectShowBox != v) { m_subjectShowBox = v; emit subjectChanged(); } }
void CutitController::setSubjectOffsetYaw(double v) { v = wrapYawDeg(v); if (std::abs(m_subjectOffsetYaw - v) > 1e-4) { m_subjectOffsetYaw = v; updateFollowCurve(); emit subjectChanged(); } }
void CutitController::setSubjectOffsetPitch(double v) { v = std::clamp(v, -60.0, 60.0); if (std::abs(m_subjectOffsetPitch - v) > 1e-4) { m_subjectOffsetPitch = v; emit subjectChanged(); } }

void CutitController::detectViewportSubjects() {
    m_detectedSubjects.clear();
    const ClipElement *el = findElementById(m_activeBaseClipId);
    if (!m_engine || !el || !el->isPano360) {
        emit subjectChanged();
        return;
    }
    std::vector<CutitDetectedSubjectC> dets(24);
    const uint32_t n = cutit_detect_viewport_subjects(
        m_engine,
        static_cast<float>(el->yaw), static_cast<float>(el->pitch),
        static_cast<float>(el->roll), static_cast<float>(el->fov),
        static_cast<float>(canvasAspect()), el->renderMode,
        0.28f, dets.data(), static_cast<uint32_t>(dets.size()));

    for (uint32_t i = 0; i < n; ++i) {
        QVariantMap dm;
        dm[QStringLiteral("index")] = static_cast<int>(i);
        dm[QStringLiteral("x")] = static_cast<double>(dets[i].x);
        dm[QStringLiteral("y")] = static_cast<double>(dets[i].y);
        dm[QStringLiteral("width")] = static_cast<double>(dets[i].width);
        dm[QStringLiteral("height")] = static_cast<double>(dets[i].height);
        dm[QStringLiteral("confidence")] = static_cast<double>(dets[i].confidence);
        dm[QStringLiteral("classId")] = static_cast<int>(dets[i].class_id);
        dm[QStringLiteral("label")] = QString::fromUtf8(dets[i].label);
        m_detectedSubjects.append(dm);
    }
    emit subjectChanged();
}

void CutitController::selectDetectedSubject(int index) {
    if (index < 0 || index >= m_detectedSubjects.size()) return;
    const QVariantMap d = m_detectedSubjects[index].toMap();
    const double x = d.value(QStringLiteral("x")).toDouble();
    const double y = d.value(QStringLiteral("y")).toDouble();
    const double w = d.value(QStringLiteral("width")).toDouble();
    const double h = d.value(QStringLiteral("height")).toDouble();
    const int clsId = d.value(QStringLiteral("classId"), -1).toInt();
    startSubjectTrackingRect(x, y, x + w, y + h, clsId);
}

void CutitController::startSubjectTrackingRect(double u0, double v0, double u1, double v1, int targetClassId) {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!m_engine || !el || !el->isPano360) return;

    CutitPlaybackSnapshotC snap{};
    cutit_get_playback_snapshot(m_engine, &snap);
    m_subjectBaseFov = el->fov;
    el->reframeTrackMode = 2;

    CutitSubjectRequestC req{};
    req.anchor_frame = snap.frame_index;
    req.start_frame = 0;
    req.end_frame = snap.total_frames > 0 ? snap.total_frames - 1 : 0;
    req.box_u0 = static_cast<float>(std::min(u0, u1));
    req.box_v0 = static_cast<float>(std::min(v0, v1));
    req.box_u1 = static_cast<float>(std::max(u0, u1));
    req.box_v1 = static_cast<float>(std::max(v0, v1));
    req.yaw_deg = static_cast<float>(el->yaw);
    req.pitch_deg = static_cast<float>(el->pitch);
    req.roll_deg = static_cast<float>(el->roll);
    req.fov_deg = static_cast<float>(el->fov);
    req.aspect = static_cast<float>(canvasAspect());
    req.render_mode = el->renderMode;
    req.target_class_id = static_cast<int16_t>(targetClassId);

    m_subjectSelectMode = false;
    m_detectedSubjects.clear();
    cutit_start_subject_tracking(m_engine, &req);
    emit subjectChanged();
    emit reframeChanged();
    emit selectionChanged();
}

void CutitController::stopSubjectTracking() {
    if (m_engine) cutit_stop_subject_tracking(m_engine);
}

void CutitController::clearSubjectTrack() {
    if (m_engine) cutit_clear_subject_track(m_engine);
    m_subjectStatus = 0;
    m_subjectProgress = 0.0;
    m_subjectTrackedFrames = 0;
    m_subjectBoxRect.clear();
    m_followCurvePoints.clear();
    emit subjectChanged();
    emit subjectBoxChanged();
    emit reframeChanged();
}

void CutitController::updateSubjectBoxOverlay(double evalFramePos) {
    const ClipElement *el = findElementById(m_activeBaseClipId);
    if (!m_engine || !el || !el->isPano360 || !hasSubjectTrack() || !m_subjectShowBox) {
        if (!m_subjectBoxRect.isEmpty()) {
            m_subjectBoxRect.clear();
            emit subjectBoxChanged();
        }
        return;
    }

    float yaw = static_cast<float>(el->yaw);
    float pitch = static_cast<float>(el->pitch);
    float fov = static_cast<float>(el->fov);
    if (el->reframeTrackMode == 2) {
        float by = yaw, bp = pitch, tf = fov;
        if (cutit_eval_subject_track_subframe(
                m_engine, evalFramePos, static_cast<float>(m_subjectSmoothness),
                static_cast<uint8_t>(m_subjectFramingMode), m_subjectFollowPitch ? 1 : 0,
                m_subjectAutoZoom ? 1 : 0, static_cast<float>(m_subjectBaseFov),
                static_cast<float>(canvasAspect()), el->renderMode, &by, &bp, &tf)) {
            yaw = by + static_cast<float>(m_subjectOffsetYaw);
            pitch = bp + static_cast<float>(m_subjectOffsetPitch);
            if (m_subjectAutoZoom) fov = tf;
        }
    }

    CutitSubjectBoxC box{};
    if (cutit_project_subject_box(
            m_engine, evalFramePos, static_cast<float>(m_subjectSmoothness),
            yaw, pitch, static_cast<float>(el->roll), fov,
            static_cast<float>(canvasAspect()), el->renderMode, &box) != 0 && box.visible != 0) {
        QVariantMap bm;
        bm[QStringLiteral("visible")] = true;
        bm[QStringLiteral("x")] = static_cast<double>(box.x);
        bm[QStringLiteral("y")] = static_cast<double>(box.y);
        bm[QStringLiteral("width")] = static_cast<double>(box.width);
        bm[QStringLiteral("height")] = static_cast<double>(box.height);
        bm[QStringLiteral("confidence")] = static_cast<double>(box.confidence);
        m_subjectBoxRect = bm;
    } else {
        m_subjectBoxRect.clear();
    }
    emit subjectBoxChanged();
}

void CutitController::bakeSubjectKeyframes() {
    ClipElement *el = findElementById(m_activeBaseClipId);
    if (!el || !el->isPano360 || !m_engine || !hasSubjectTrack()) return;
    std::vector<CutitKeyframeC> out(256);
    const uint32_t n = cutit_bake_subject_keyframes(
        m_engine, static_cast<float>(m_subjectSmoothness),
        static_cast<uint8_t>(m_subjectFramingMode),
        m_subjectFollowPitch ? 1 : 0, m_subjectAutoZoom ? 1 : 0,
        static_cast<float>(m_subjectOffsetYaw), static_cast<float>(m_subjectOffsetPitch),
        static_cast<float>(el->roll), static_cast<float>(m_subjectBaseFov),
        static_cast<float>(canvasAspect()), el->renderMode,
        2.0f, static_cast<uint32_t>(out.size()), out.data());
    if (n == 0) return;

    pushUndoSnapshot();
    el = findElementById(m_activeBaseClipId);
    if (!el) return;
    el->keyframes.clear();
    for (uint32_t i = 0; i < n; ++i) {
        ReframeKeyframe kf;
        kf.id = QStringLiteral("kf_%1").arg(m_idCounter++);
        kf.timeSecs = out[i].pos * el->durationSecs;
        kf.yaw = out[i].yaw_deg;
        kf.pitch = out[i].pitch_deg;
        kf.roll = out[i].roll_deg;
        kf.fov = out[i].fov_deg;
        el->keyframes.append(kf);
    }
    el->reframeTrackMode = 0;
    emit keyframesChanged();
    emit reframeChanged();
    emit timelineChanged();
}

void CutitController::loadDemoScene() {
    // Adds polished sample overlay elements (Title + Caption + Graphic Badge + Audio + Bookmarks)
    // alongside any loaded 360° OSV or standalone, showcasing the full multi-track OpenCut experience!
    const QString keepSelected = m_selectedElementId;
    addTextElement(QStringLiteral("Lower Third"), QStringLiteral("Osmo 360 · 8K30"), 0.0);
    addTextElement(QStringLiteral("Caption"), QStringLiteral("Subject Tracking"), 4.2);
    addGraphicElement(QStringLiteral("badge"), QStringLiteral("360°"), QStringLiteral("#16a8f5"), 0.4);
    addSoundElement(QStringLiteral("Alpine_Wind.wav"), 12.0, 0.0);
    activeScene().bookmarks = {2.5, 7.0};
    if (!keepSelected.isEmpty()) {
        m_selectedElementId = keepSelected;
    } else if (!m_activeBaseClipId.isEmpty()) {
        m_selectedElementId = m_activeBaseClipId;
    }
    emit timelineChanged();
    emit selectionChanged();
    updateActiveVisualSnapshot();
}

// ---------- Unified Hardware Export ----------

QString CutitController::serializeClipKeyframes(const ClipElement &el) const {
    if (el.keyframes.isEmpty()) return {};
    QStringList parts;
    for (const auto &kf : el.keyframes) {
        const uint32_t frame = static_cast<uint32_t>(std::max<long long>(0, std::llround(kf.timeSecs * el.sourceFps)));
        parts.append(QStringLiteral("%1:%2:%3:%4:%5")
                         .arg(frame)
                         .arg(kf.yaw, 0, 'f', 2)
                         .arg(kf.pitch, 0, 'f', 2)
                         .arg(kf.roll, 0, 'f', 2)
                         .arg(kf.fov, 0, 'f', 2));
    }
    return parts.join(QLatin1Char(','));
}

void CutitController::startExport(
    const QString &fileName,
    const QString &format,
    const QString &codec,
    int qualityIndex,
    int resolutionIndex,
    bool isPanoErp,
    bool includeAudio,
    bool noGopSkip) {
    if (!m_engine) return;
    const ClipElement *base = findElementById(m_activeBaseClipId);
    if (!base || base->sourcePath.isEmpty()) {
        // Fallback to first clip on main video track
        for (const auto &t : activeScene().tracks) {
            if (t.type == QStringLiteral("video") && !t.elements.isEmpty()) {
                base = &t.elements.first();
                break;
            }
        }
    }
    if (!base || base->sourcePath.isEmpty()) {
        setStatusBanner(QStringLiteral("Import a video or 360° OSV clip before exporting"));
        return;
    }

    const QString outDir = QStandardPaths::writableLocation(QStandardPaths::MoviesLocation);
    QDir().mkpath(outDir);
    const QString ext = format.isEmpty() ? QStringLiteral("mp4") : format.toLower();
    QString cleanName = fileName.trimmed().isEmpty() ? m_projectName : fileName.trimmed();
    if (!cleanName.endsWith(QLatin1Char('.') + ext, Qt::CaseInsensitive)) {
        cleanName += QLatin1Char('.') + ext;
    }
    const QString outPath = QDir(outDir).filePath(cleanName);

    uint32_t outW = 1920, outH = 1080;
    if (isPanoErp) {
        if (resolutionIndex == 2) { outW = 7680; outH = 3840; }
        else if (resolutionIndex == 1) { outW = 3840; outH = 1920; }
        else { outW = 2880; outH = 1440; }
    } else {
        if (resolutionIndex == 2) { outW = 3840; outH = 2160; }
        else if (resolutionIndex == 1) { outW = 2560; outH = 1440; }
        else { outW = static_cast<uint32_t>(m_canvasWidth); outH = static_cast<uint32_t>(m_canvasHeight); }
    }

    const uint32_t bitrates[] = {12000000u, 24000000u, 45000000u, 85000000u};
    const uint32_t bitrate = bitrates[std::clamp(qualityIndex, 0, 3)];

    QString kfSpec;
    if (base->isPano360 && !isPanoErp) {
        char buf[16384]{};
        if (base->reframeTrackMode == 1 && m_activePanoHasImu) {
            if (cutit_format_imu_keyframes(
                    m_engine, static_cast<float>(m_imuSmoothness), m_imuFollowPitch ? 1 : 0, m_imuReverse ? 1 : 0,
                    static_cast<float>(m_imuOffsetYaw), static_cast<float>(m_imuOffsetPitch),
                    static_cast<float>(base->roll), static_cast<float>(base->fov), buf, sizeof(buf)) > 0) {
                kfSpec = QString::fromUtf8(buf);
            }
        } else if (base->reframeTrackMode == 2 && hasSubjectTrack()) {
            if (cutit_format_subject_keyframes(
                    m_engine, static_cast<float>(m_subjectSmoothness),
                    static_cast<uint8_t>(m_subjectFramingMode),
                    m_subjectFollowPitch ? 1 : 0, m_subjectAutoZoom ? 1 : 0,
                    static_cast<float>(m_subjectOffsetYaw), static_cast<float>(m_subjectOffsetPitch),
                    static_cast<float>(base->roll), static_cast<float>(m_subjectBaseFov),
                    static_cast<float>(canvasAspect()), base->renderMode, buf, sizeof(buf)) > 0) {
                kfSpec = QString::fromUtf8(buf);
            }
        } else {
            kfSpec = serializeClipKeyframes(*base);
        }
    }

    const QByteArray inUtf8 = base->sourcePath.toUtf8();
    const QByteArray outUtf8 = outPath.toUtf8();
    const QByteArray resUtf8 = m_resourceRoot.toUtf8();
    const QByteArray fmtUtf8 = ext.toUtf8();
    const QByteArray codUtf8 = codec.toUtf8();
    const QByteArray polUtf8 = QByteArray("speed");
    const QByteArray kfUtf8 = kfSpec.toUtf8();

    CutitExportRequestC req{};
    req.input_path = inUtf8.constData();
    req.output_path = outUtf8.constData();
    req.resource_root = resUtf8.constData();
    req.container_format = fmtUtf8.constData();
    req.video_codec = codUtf8.constData();
    req.encoder_policy = polUtf8.constData();
    req.reframe_keyframes = kfUtf8.constData();
    req.output_width = outW;
    req.output_height = outH;
    req.fps = static_cast<float>(m_projectFps);
    req.bitrate_bps = bitrate;
    req.max_frames = 0;
    req.reframe_yaw_deg = static_cast<float>(base->yaw);
    req.reframe_pitch_deg = static_cast<float>(base->pitch);
    req.reframe_roll_deg = static_cast<float>(base->roll);
    req.reframe_fov_deg = static_cast<float>(base->fov);
    req.reframe_projection = static_cast<uint32_t>(std::clamp(base->renderMode, 0, 2));
    req.trim_start_secs = base->trimStartSecs;
    req.trim_duration_secs = base->durationSecs;
    req.is_pano_360 = base->isPano360 ? 1 : 0;
    req.include_audio = includeAudio ? 1 : 0;
    req.high_precision = (m_stitchMode == 2) ? 1 : 0;
    req.ai_flow = (m_stitchMode == 1) ? 1 : 0;
    req.stabilize = m_stabilize ? 1 : 0;
    req.horizon_correct = m_horizonCorrect ? 1 : 0;
    req.achromatization = m_achromatization ? 1 : 0;
    req.overwrite = 1;
    req.reframe = (base->isPano360 && !isPanoErp) ? 1 : 0;
    req.no_gop_skip = noGopSkip ? 1 : 0;

    if (cutit_start_export(m_engine, &req) == 0) {
        m_isExporting = true;
        m_exportProgress = 0.0;
        m_exportStatus = QStringLiteral("Starting hardware export...");
        m_exportDetail = outPath;
        m_exportHasError = false;
        QVariantMap qItem;
        qItem[QStringLiteral("name")] = cleanName;
        qItem[QStringLiteral("path")] = outPath;
        qItem[QStringLiteral("spec")] = QStringLiteral("%1×%2 · %3").arg(outW).arg(outH).arg(codec.toUpper());
        qItem[QStringLiteral("progress")] = 0.0;
        qItem[QStringLiteral("status")] = m_exportStatus;
        qItem[QStringLiteral("done")] = false;
        qItem[QStringLiteral("error")] = false;
        m_exportQueue.append(qItem);
        emit exportChanged();
        setStatusBanner({});
    } else {
        setStatusBanner(QStringLiteral("Export failed"));
    }
}

void CutitController::cancelExport() {
    if (m_engine) cutit_cancel_export(m_engine);
}

void CutitController::clearExportQueue() {
    m_exportQueue.clear();
    emit exportChanged();
}
