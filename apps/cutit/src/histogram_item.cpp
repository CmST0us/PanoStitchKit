// SPDX-License-Identifier: LicenseRef-Proprietary
#include "histogram_item.h"

#include <QColor>
#include <QSGFlatColorMaterial>
#include <QSGGeometry>
#include <QSGGeometryNode>
#include <QSGNode>

#include <algorithm>

namespace {

void updateChannelFill(QSGGeometryNode *node, const QVariantList &bins, float w, float h, const QColor &color) {
    auto *mat = static_cast<QSGFlatColorMaterial *>(node->material());
    if (!mat) {
        mat = new QSGFlatColorMaterial();
        node->setMaterial(mat);
        node->setFlag(QSGNode::OwnsMaterial);
    }
    mat->setColor(color);

    auto *geom = node->geometry();
    if (!geom) {
        geom = new QSGGeometry(QSGGeometry::defaultAttributes_Point2D(), 0);
        geom->setDrawingMode(QSGGeometry::DrawTriangleStrip);
        node->setGeometry(geom);
        node->setFlag(QSGNode::OwnsGeometry);
    }

    const int n = bins.size();
    if (n < 2 || w <= 2.0f || h <= 2.0f) {
        geom->allocate(0);
        node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
        return;
    }

    geom->allocate(n * 2);
    auto *v = geom->vertexDataAsPoint2D();
    for (int i = 0; i < n; ++i) {
        const float x = (static_cast<float>(i) / static_cast<float>(n - 1)) * w;
        const float val = std::clamp(bins[i].toFloat(), 0.0f, 1.0f);
        const float y = h - val * (h - 4.0f);
        v[i * 2].set(x, y);
        v[i * 2 + 1].set(x, h);
    }
    node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
}

void updateChannelLine(QSGGeometryNode *node, const QVariantList &bins, float w, float h, const QColor &color) {
    auto *mat = static_cast<QSGFlatColorMaterial *>(node->material());
    if (!mat) {
        mat = new QSGFlatColorMaterial();
        node->setMaterial(mat);
        node->setFlag(QSGNode::OwnsMaterial);
    }
    mat->setColor(color);

    auto *geom = node->geometry();
    if (!geom) {
        geom = new QSGGeometry(QSGGeometry::defaultAttributes_Point2D(), 0);
        geom->setDrawingMode(QSGGeometry::DrawLineStrip);
        geom->setLineWidth(1.0f);
        node->setGeometry(geom);
        node->setFlag(QSGNode::OwnsGeometry);
    }

    const int n = bins.size();
    if (n < 2 || w <= 2.0f || h <= 2.0f) {
        geom->allocate(0);
        node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
        return;
    }

    geom->allocate(n);
    auto *v = geom->vertexDataAsPoint2D();
    for (int i = 0; i < n; ++i) {
        const float x = (static_cast<float>(i) / static_cast<float>(n - 1)) * w;
        const float val = std::clamp(bins[i].toFloat(), 0.0f, 1.0f);
        const float y = h - val * (h - 4.0f);
        v[i].set(x, y);
    }
    node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
}

} // namespace

HistogramItem::HistogramItem(QQuickItem *parent)
    : QQuickItem(parent) {
    setFlag(ItemHasContents, true);
}

void HistogramItem::setRedBins(const QVariantList &v) {
    m_r = v;
    emit changed();
    update();
}
void HistogramItem::setGreenBins(const QVariantList &v) {
    m_g = v;
    emit changed();
    update();
}
void HistogramItem::setBlueBins(const QVariantList &v) {
    m_b = v;
    emit changed();
    update();
}

QSGNode *HistogramItem::updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) {
    auto *root = oldNode ? oldNode : new QSGNode();
    while (root->childCount() < 6) {
        root->appendChildNode(new QSGGeometryNode());
    }

    const float w = static_cast<float>(width());
    const float h = static_cast<float>(height());

    updateChannelFill(static_cast<QSGGeometryNode *>(root->childAtIndex(0)), m_r, w, h, QColor(239, 68, 68, 52));
    updateChannelFill(static_cast<QSGGeometryNode *>(root->childAtIndex(1)), m_g, w, h, QColor(34, 197, 94, 48));
    updateChannelFill(static_cast<QSGGeometryNode *>(root->childAtIndex(2)), m_b, w, h, QColor(22, 168, 245, 58));
    updateChannelLine(static_cast<QSGGeometryNode *>(root->childAtIndex(3)), m_r, w, h, QColor(248, 113, 113, 200));
    updateChannelLine(static_cast<QSGGeometryNode *>(root->childAtIndex(4)), m_g, w, h, QColor(74, 222, 128, 185));
    updateChannelLine(static_cast<QSGGeometryNode *>(root->childAtIndex(5)), m_b, w, h, QColor(56, 189, 248, 215));

    return root;
}
