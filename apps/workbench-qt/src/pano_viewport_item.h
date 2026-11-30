// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QtQuick/QQuickRhiItem>
#include <QtQml/qqmlregistration.h>

class PanoController;

class PanoViewportItem : public QQuickRhiItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(PanoController *controller READ controller WRITE setController NOTIFY controllerChanged)
    Q_PROPERTY(int renderMode READ renderMode WRITE setRenderMode NOTIFY paramsChanged)
    Q_PROPERTY(double yaw READ yaw WRITE setYaw NOTIFY paramsChanged)
    Q_PROPERTY(double pitch READ pitch WRITE setPitch NOTIFY paramsChanged)
    Q_PROPERTY(double roll READ roll WRITE setRoll NOTIFY paramsChanged)
    Q_PROPERTY(double fov READ fov WRITE setFov NOTIFY paramsChanged)
    Q_PROPERTY(double eyez READ eyez WRITE setEyez NOTIFY paramsChanged)
    Q_PROPERTY(bool abCompare READ abCompare WRITE setAbCompare NOTIFY paramsChanged)
    Q_PROPERTY(double abSplit READ abSplit WRITE setAbSplit NOTIFY paramsChanged)
    Q_PROPERTY(bool dlogLut READ dlogLut WRITE setDlogLut NOTIFY paramsChanged)
    Q_PROPERTY(double exposure READ exposure WRITE setExposure NOTIFY paramsChanged)
    Q_PROPERTY(double contrast READ contrast WRITE setContrast NOTIFY paramsChanged)
    Q_PROPERTY(double saturation READ saturation WRITE setSaturation NOTIFY paramsChanged)
    Q_PROPERTY(int temperature READ temperature WRITE setTemperature NOTIFY paramsChanged)
    Q_PROPERTY(bool showRoiBox READ showRoiBox WRITE setShowRoiBox NOTIFY paramsChanged)
    Q_PROPERTY(quint64 frameGeneration READ frameGeneration WRITE setFrameGeneration NOTIFY paramsChanged)

public:
    explicit PanoViewportItem(QQuickItem *parent = nullptr);

    QQuickRhiItemRenderer *createRenderer() override;

    PanoController *controller() const { return m_controller; }
    void setController(PanoController *c);

    int renderMode() const { return m_renderMode; }
    void setRenderMode(int m);

    double yaw() const { return m_yaw; }
    void setYaw(double v);

    double pitch() const { return m_pitch; }
    void setPitch(double v);

    double roll() const { return m_roll; }
    void setRoll(double v);

    double fov() const { return m_fov; }
    void setFov(double v);

    double eyez() const { return m_eyez; }
    void setEyez(double v);

    bool abCompare() const { return m_abCompare; }
    void setAbCompare(bool v);

    double abSplit() const { return m_abSplit; }
    void setAbSplit(double v);

    bool dlogLut() const { return m_dlogLut; }
    void setDlogLut(bool v);

    double exposure() const { return m_exposure; }
    void setExposure(double v);

    double contrast() const { return m_contrast; }
    void setContrast(double v);

    double saturation() const { return m_saturation; }
    void setSaturation(double v);

    int temperature() const { return m_temperature; }
    void setTemperature(int v);

    bool showRoiBox() const { return m_showRoiBox; }
    void setShowRoiBox(bool v);

    quint64 frameGeneration() const { return m_frameGeneration; }
    void setFrameGeneration(quint64 g);

signals:
    void controllerChanged();
    void paramsChanged();

private:
    void bindWindow(QQuickWindow *win);
    void onFrameSwapped();

    PanoController *m_controller = nullptr;
    QMetaObject::Connection m_trackConn;
    QMetaObject::Connection m_colorConn;
    QMetaObject::Connection m_subjectConn;
    QMetaObject::Connection m_kfConn;
    QMetaObject::Connection m_playConn;
    QMetaObject::Connection m_winConn;
    int m_renderMode = 0;
    double m_yaw = 18.0;
    double m_pitch = -3.0;
    double m_roll = 0.0;
    double m_fov = 86.0;
    double m_eyez = 0.6122;
    bool m_abCompare = false;
    double m_abSplit = 0.5;
    bool m_dlogLut = true;
    double m_exposure = 0.2;
    double m_contrast = 10.0;
    double m_saturation = 14.0;
    int m_temperature = 5400;
    bool m_showRoiBox = false;
    quint64 m_frameGeneration = 0;
};
