// SPDX-License-Identifier: LicenseRef-Proprietary

#include <QCommandLineParser>
#include <QGuiApplication>
#include <QImage>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>
#include <QUrl>

#include "pano_controller.h"
#include "thumbnail_provider.h"

int main(int argc, char *argv[]) {
    QGuiApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("PanoStitchKit"));
    app.setOrganizationName(QStringLiteral("PanoStitchKit"));

    QQuickStyle::setStyle(QStringLiteral("Basic"));

    QCommandLineParser parser;
    parser.addHelpOption();
    QCommandLineOption sizeOpt(QStringLiteral("size"), QStringLiteral("Initial window WxH"), QStringLiteral("WxH"));
    QCommandLineOption snapshotOpt(QStringLiteral("snapshot"), QStringLiteral("Capture window PNG and exit"), QStringLiteral("path"));
    QCommandLineOption openOpt(QStringLiteral("open"), QStringLiteral("Open an OSV/MP4 source file"), QStringLiteral("file"));
    parser.addOption(sizeOpt);
    parser.addOption(snapshotOpt);
    parser.addOption(openOpt);
    parser.process(app);

    int initialW = 1600;
    int initialH = 900;
    if (parser.isSet(sizeOpt)) {
        const QStringList parts = parser.value(sizeOpt).split(QLatin1Char('x'), Qt::SkipEmptyParts);
        if (parts.size() == 2) {
            initialW = std::max(1280, parts[0].toInt());
            initialH = std::max(720, parts[1].toInt());
        }
    }

    auto *thumbProvider = new ThumbnailProvider();
    PanoController controller;
    controller.setThumbnailProvider(thumbProvider);

    QQmlApplicationEngine engine;
    engine.addImageProvider(QStringLiteral("thumbs"), thumbProvider);
    engine.rootContext()->setContextProperty(QStringLiteral("pano"), &controller);
    engine.rootContext()->setContextProperty(QStringLiteral("initialWinW"), initialW);
    engine.rootContext()->setContextProperty(QStringLiteral("initialWinH"), initialH);

    // Import CLI --open files (supports multiple --open or positional arguments)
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

    QObject::connect(
        &engine,
        &QQmlApplicationEngine::objectCreationFailed,
        &app,
        []() { QCoreApplication::exit(1); },
        Qt::QueuedConnection);

    engine.loadFromModule(QStringLiteral("PanoWorkbench"), QStringLiteral("Main"));
    if (engine.rootObjects().isEmpty()) {
        return 1;
    }

    if (parser.isSet(snapshotOpt)) {
        const QString outPath = parser.value(snapshotOpt);
        auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().constFirst());
        if (win) {
            QTimer::singleShot(450, win, [win, outPath]() {
                const QImage img = win->grabWindow();
                img.save(outPath);
                QCoreApplication::quit();
            });
        }
    }

    return app.exec();
}
