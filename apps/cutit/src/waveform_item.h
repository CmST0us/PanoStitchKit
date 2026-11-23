// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QColor>
#include <QQuickItem>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

/// GPU SceneGraph 音频波形 / 360° IMU 运动曲线条形绘制器。
class WaveformItem : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(QVariantList peaks READ peaks WRITE setPeaks NOTIFY changed)
    Q_PROPERTY(QColor barColor READ barColor WRITE setBarColor NOTIFY changed)
    Q_PROPERTY(bool lineMode READ lineMode WRITE setLineMode NOTIFY changed)

public:
    explicit WaveformItem(QQuickItem *parent = nullptr);

    QVariantList peaks() const { return m_peaks; }
    void setPeaks(const QVariantList &v);

    QColor barColor() const { return m_barColor; }
    void setBarColor(const QColor &c);

    bool lineMode() const { return m_lineMode; }
    void setLineMode(bool v);

signals:
    void changed();

protected:
    QSGNode *updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) override;

private:
    QVariantList m_peaks;
    QColor m_barColor{255, 255, 255, 190};
    bool m_lineMode = false;
};
