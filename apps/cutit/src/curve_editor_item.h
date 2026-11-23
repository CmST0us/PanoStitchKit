// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QColor>
#include <QQuickItem>
#include <QtQml/qqmlregistration.h>

/// OpenCut 风格可交互三次贝塞尔缓动曲线编辑器（底层数学调用 Rust `cutit_eval_cubic_bezier`）。
class CurveEditorItem : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(double x1 READ x1 WRITE setX1 NOTIFY curveChanged)
    Q_PROPERTY(double y1 READ y1 WRITE setY1 NOTIFY curveChanged)
    Q_PROPERTY(double x2 READ x2 WRITE setX2 NOTIFY curveChanged)
    Q_PROPERTY(double y2 READ y2 WRITE setY2 NOTIFY curveChanged)
    Q_PROPERTY(QColor strokeColor READ strokeColor WRITE setStrokeColor NOTIFY curveChanged)
    Q_PROPERTY(QColor guideColor READ guideColor WRITE setGuideColor NOTIFY curveChanged)

public:
    explicit CurveEditorItem(QQuickItem *parent = nullptr);

    double x1() const { return m_x1; }
    void setX1(double v);

    double y1() const { return m_y1; }
    void setY1(double v);

    double x2() const { return m_x2; }
    void setX2(double v);

    double y2() const { return m_y2; }
    void setY2(double v);

    QColor strokeColor() const { return m_strokeColor; }
    void setStrokeColor(const QColor &c);

    QColor guideColor() const { return m_guideColor; }
    void setGuideColor(const QColor &c);

signals:
    void curveChanged();

protected:
    QSGNode *updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) override;

private:
    double m_x1 = 0.42;
    double m_y1 = 0.0;
    double m_x2 = 0.58;
    double m_y2 = 1.0;
    QColor m_strokeColor{22, 168, 245, 255};
    QColor m_guideColor{128, 128, 128, 130};
};
