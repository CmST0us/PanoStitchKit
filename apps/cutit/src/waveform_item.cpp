// SPDX-License-Identifier: LicenseRef-Proprietary
#include "waveform_item.h"

#include <QSGFlatColorMaterial>
#include <QSGGeometry>
#include <QSGGeometryNode>
#include <QSGNode>

#include <algorithm>
#include <cmath>

WaveformItem::WaveformItem(QQuickItem *parent)
    : QQuickItem(parent) {
    setFlag(ItemHasContents, true);
}

void WaveformItem::setPeaks(const QVariantList &v) {
    m_peaks = v;
    emit changed();
    update();
}

void WaveformItem::setBarColor(const QColor &c) {
    if (m_barColor == c) return;
    m_barColor = c;
    emit changed();
    update();
}

void WaveformItem::setLineMode(bool v) {
    if (m_lineMode == v) return;
    m_lineMode = v;
    emit changed();
    update();
}

QSGNode *WaveformItem::updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) {
    auto *node = static_cast<QSGGeometryNode *>(oldNode);
    if (!node) {
        node = new QSGGeometryNode();
        auto *mat = new QSGFlatColorMaterial();
        node->setMaterial(mat);
        node->setFlag(QSGNode::OwnsMaterial);
        auto *geom = new QSGGeometry(QSGGeometry::defaultAttributes_Point2D(), 0);
        node->setGeometry(geom);
        node->setFlag(QSGNode::OwnsGeometry);
    }

    auto *mat = static_cast<QSGFlatColorMaterial *>(node->material());
    mat->setColor(m_barColor);
    auto *geom = node->geometry();

    const float w = static_cast<float>(width());
    const float h = static_cast<float>(height());
    const int n = m_peaks.size();
    if (n < 2 || w <= 2.0f || h <= 2.0f) {
        geom->allocate(0);
        node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
        return node;
    }

    if (m_lineMode) {
        geom->setDrawingMode(QSGGeometry::DrawLineStrip);
        geom->setLineWidth(1.0f);
        geom->allocate(n);
        auto *v = geom->vertexDataAsPoint2D();
        for (int i = 0; i < n; ++i) {
            const float x = (static_cast<float>(i) / static_cast<float>(n - 1)) * w;
            const float val = std::clamp(m_peaks[i].toFloat(), 0.0f, 1.0f);
            const float y = (1.0f - val) * (h - 6.0f) + 3.0f;
            v[i].set(x, y);
        }
    } else {
        // Symmetric vertical waveform bars rendered as triangles
        const int barCount = std::clamp(static_cast<int>(w / 3.0f), 8, std::min(n, 256));
        geom->setDrawingMode(QSGGeometry::DrawTriangles);
        geom->allocate(barCount * 6);
        auto *v = geom->vertexDataAsPoint2D();
        const float stepX = w / static_cast<float>(barCount);
        const float barW = std::max(1.2f, stepX * 0.56f);
        const float midY = h * 0.5f;
        for (int i = 0; i < barCount; ++i) {
            const int srcIdx = std::clamp((i * n) / barCount, 0, n - 1);
            const float amp = std::clamp(m_peaks[srcIdx].toFloat(), 0.06f, 1.0f);
            const float halfH = std::max(1.2f, amp * (h * 0.44f));
            const float x0 = i * stepX + (stepX - barW) * 0.5f;
            const float x1 = x0 + barW;
            const float y0 = midY - halfH;
            const float y1 = midY + halfH;
            const int base = i * 6;
            v[base + 0].set(x0, y0);
            v[base + 1].set(x1, y0);
            v[base + 2].set(x0, y1);
            v[base + 3].set(x1, y0);
            v[base + 4].set(x1, y1);
            v[base + 5].set(x0, y1);
        }
    }

    node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
    return node;
}
