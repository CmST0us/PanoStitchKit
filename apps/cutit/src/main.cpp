// SPDX-License-Identifier: LicenseRef-Proprietary

#include <QCommandLineParser>
#include <QFontDatabase>
#include <QGuiApplication>
#include <QImage>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>
#include <QUrl>

#include "cutit_controller.h"
#include "thumbnail_provider.h"

int main(int argc, char *argv[]) {
    QGuiApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("CutIt"));
    app.setOrganizationName(QStringLiteral("PanoStitchKit"));

    QQuickStyle::setStyle(QStringLiteral("Basic"));

    QCommandLineParser parser;
    parser.addHelpOption();
    QCommandLineOption sizeOpt(QStringLiteral("size"), QStringLiteral("Initial window WxH"), QStringLiteral("WxH"));
    QCommandLineOption snapshotOpt(QStringLiteral("snapshot"), QStringLiteral("Capture window PNG and exit"), QStringLiteral("path"));
    QCommandLineOption openOpt(QStringLiteral("open"), QStringLiteral("Open media files (OSV/MP4/PNG/WAV)"), QStringLiteral("file"));
    QCommandLineOption lightOpt(QStringLiteral("light"), QStringLiteral("Start in light theme"));
    QCommandLineOption demoOpt(QStringLiteral("demo"), QStringLiteral("Populate demo overlay tracks"));
    QCommandLineOption detectOpt(QStringLiteral("detect-subjects"), QStringLiteral("Trigger AI subject detection before snapshot"));
    QCommandLineOption tabOpt(QStringLiteral("prop-tab"), QStringLiteral("Initial property tab id"), QStringLiteral("tab"));
    parser.addOption(sizeOpt);
    parser.addOption(snapshotOpt);
    parser.addOption(openOpt);
    parser.addOption(lightOpt);
    parser.addOption(demoOpt);
    parser.addOption(detectOpt);
    parser.addOption(tabOpt);
    parser.process(app);

    int initialW = 1600;
    int initialH = 920;
    if (parser.isSet(sizeOpt)) {
        const QStringList parts = parser.value(sizeOpt).split(QLatin1Char('x'), Qt::SkipEmptyParts);
        if (parts.size() == 2) {
            initialW = std::max(1200, parts[0].toInt());
            initialH = std::max(720, parts[1].toInt());
        }
    }

    const QString sysFont = QFontDatabase::systemFont(QFontDatabase::GeneralFont).family();
    const QString monoFont = QFontDatabase::systemFont(QFontDatabase::FixedFont).family();

    auto *thumbProvider = new ThumbnailProvider();
    CutitController controller;
    controller.setThumbnailProvider(thumbProvider);

    QQmlApplicationEngine engine;
    engine.addImageProvider(QStringLiteral("thumbs"), thumbProvider);
    engine.rootContext()->setContextProperty(QStringLiteral("cutit"), &controller);
    engine.rootContext()->setContextProperty(QStringLiteral("initialWinW"), initialW);
    engine.rootContext()->setContextProperty(QStringLiteral("initialWinH"), initialH);
    engine.rootContext()->setContextProperty(QStringLiteral("startLightTheme"), parser.isSet(lightOpt));
    engine.rootContext()->setContextProperty(QStringLiteral("initialPropTab"), parser.value(tabOpt));
    engine.rootContext()->setContextProperty(QStringLiteral("sysFontFamily"), sysFont);
    engine.rootContext()->setContextProperty(QStringLiteral("monoFontFamily"), monoFont);

    QList<QUrl> startupUrls;
    for (const QString &f : parser.values(openOpt)) {
        startupUrls.append(QUrl::fromLocalFile(f));
    }
    for (const QString &pos : parser.positionalArguments()) {
        startupUrls.append(QUrl::fromLocalFile(pos));
    }
    if (!startupUrls.isEmpty()) {
        controller.importFileUrls(startupUrls);
    }
    if (parser.isSet(demoOpt)) {
        controller.loadDemoScene();
    }

    QObject::connect(
        &engine,
        &QQmlApplicationEngine::objectCreationFailed,
        &app,
        []() { QCoreApplication::exit(1); },
        Qt::QueuedConnection);

    engine.loadFromModule(QStringLiteral("CutIt"), QStringLiteral("Main"));
    if (engine.rootObjects().isEmpty()) {
        return 1;
    }

    if (parser.isSet(snapshotOpt)) {
        const QString outPath = parser.value(snapshotOpt);
        const bool runDetect = parser.isSet(detectOpt);
        auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().constFirst());
        if (win) {
            QTimer::singleShot(1100, win, [win, &controller, runDetect, outPath]() {
                if (runDetect) {
                    controller.setReframeTrackMode(2);
                    controller.setSubjectSelectMode(true);
                    controller.detectViewportSubjects();
                }
                QTimer::singleShot(runDetect ? 350 : 120, win, [win, outPath]() {
                    const QImage img = win->grabWindow();
                    img.save(outPath);
                    QCoreApplication::quit();
                });
            });
        }
    }

    return app.exec();
}
