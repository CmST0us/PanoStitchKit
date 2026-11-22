// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QQuickItem>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

/// GPU SceneGraph (QSGGeometryNode) 渲染的实时 64-bin RGB 直方图。
class HistogramItem : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(QVariantList redBins READ redBins WRITE setRedBins NOTIFY changed)
    Q_PROPERTY(QVariantList greenBins READ greenBins WRITE setGreenBins NOTIFY changed)
    Q_PROPERTY(QVariantList blueBins READ blueBins WRITE setBlueBins NOTIFY changed)

public:
    explicit HistogramItem(QQuickItem *parent = nullptr);

    QVariantList redBins() const { return m_r; }
    void setRedBins(const QVariantList &v);

    QVariantList greenBins() const { return m_g; }
    void setGreenBins(const QVariantList &v);

    QVariantList blueBins() const { return m_b; }
    void setBlueBins(const QVariantList &v);

signals:
    void changed();

protected:
    QSGNode *updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) override;

private:
    QVariantList m_r;
    QVariantList m_g;
    QVariantList m_b;
};
