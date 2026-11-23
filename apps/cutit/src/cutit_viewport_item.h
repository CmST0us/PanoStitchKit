// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QColor>
#include <QtQuick/QQuickRhiItem>
#include <QtQml/qqmlregistration.h>

class CutitController;

/// 跨平台 Qt QRhi GPU 合成视口（支持 360° 球面 Catmull-Rom 重取景 + 2D 变换/蒙版/调色/滤镜/画中画叠加）。
class CutitViewportItem : public QQuickRhiItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(CutitController *controller READ controller WRITE setController NOTIFY controllerChanged)
    Q_PROPERTY(bool minimapOnly READ minimapOnly WRITE setMinimapOnly NOTIFY paramsChanged)
    Q_PROPERTY(quint64 frameGeneration READ frameGeneration WRITE setFrameGeneration NOTIFY paramsChanged)

public:
    explicit CutitViewportItem(QQuickItem *parent = nullptr);

    QQuickRhiItemRenderer *createRenderer() override;

    CutitController *controller() const { return m_controller; }
    void setController(CutitController *c);

    bool minimapOnly() const { return m_minimapOnly; }
    void setMinimapOnly(bool v);

    quint64 frameGeneration() const { return m_frameGeneration; }
    void setFrameGeneration(quint64 g);

signals:
    void controllerChanged();
    void paramsChanged();

private:
    void bindWindow(QQuickWindow *win);
    void onFrameSwapped();

    CutitController *m_controller = nullptr;
    QMetaObject::Connection m_visualConn;
    QMetaObject::Connection m_reframeConn;
    QMetaObject::Connection m_subjectConn;
    QMetaObject::Connection m_kfConn;
    QMetaObject::Connection m_playConn;
    QMetaObject::Connection m_previewConn;
    QMetaObject::Connection m_projectConn;
    QMetaObject::Connection m_winConn;
    bool m_minimapOnly = false;
    quint64 m_frameGeneration = 0;
};
