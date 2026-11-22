// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QColor>
#include <QQuickItem>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

/// GPU SceneGraph (QSGGeometryNode) 渲染的时间轴运镜样条与真实 IMU 角速度曲线。
class MotionCurveItem : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(QVariantList keyframes READ keyframes WRITE setKeyframes NOTIFY changed)
    Q_PROPERTY(QVariantList imuCurve READ imuCurve WRITE setImuCurve NOTIFY changed)
    Q_PROPERTY(QVariantList followCurve READ followCurve WRITE setFollowCurve NOTIFY changed)
    Q_PROPERTY(bool followMode READ followMode WRITE setFollowMode NOTIFY changed)
    Q_PROPERTY(double trimIn READ trimIn WRITE setTrimIn NOTIFY changed)
    Q_PROPERTY(double trimOut READ trimOut WRITE setTrimOut NOTIFY changed)
    Q_PROPERTY(QColor curveColor READ curveColor WRITE setCurveColor NOTIFY changed)
    Q_PROPERTY(QColor imuColor READ imuColor WRITE setImuColor NOTIFY changed)

public:
    explicit MotionCurveItem(QQuickItem *parent = nullptr);

    QVariantList keyframes() const { return m_keyframes; }
    void setKeyframes(const QVariantList &kfs);

    QVariantList imuCurve() const { return m_imuCurve; }
    void setImuCurve(const QVariantList &curve);

    QVariantList followCurve() const { return m_followCurve; }
    void setFollowCurve(const QVariantList &curve);

    bool followMode() const { return m_followMode; }
    void setFollowMode(bool on);

    double trimIn() const { return m_trimIn; }
    void setTrimIn(double v);

    double trimOut() const { return m_trimOut; }
    void setTrimOut(double v);

    QColor curveColor() const { return m_curveColor; }
    void setCurveColor(const QColor &c);

    QColor imuColor() const { return m_imuColor; }
    void setImuColor(const QColor &c);

signals:
    void changed();

protected:
    QSGNode *updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) override;

private:
    QVariantList m_keyframes;
    QVariantList m_imuCurve;
    QVariantList m_followCurve;
    bool m_followMode = false;
    double m_trimIn = 0.0;
    double m_trimOut = 1.0;
    QColor m_curveColor = QColor(245, 158, 11, 230);
    QColor m_imuColor = QColor(16, 185, 129, 130);
};
