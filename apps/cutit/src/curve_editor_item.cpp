// SPDX-License-Identifier: LicenseRef-Proprietary
#include "curve_editor_item.h"
#include "cutit_ffi.h"

#include <QSGFlatColorMaterial>
#include <QSGGeometry>
#include <QSGGeometryNode>
#include <QSGNode>

#include <algorithm>

namespace {

void configureLineNode(QSGGeometryNode *node, const QColor &color, float lineWidth) {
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
        node->setGeometry(geom);
        node->setFlag(QSGNode::OwnsGeometry);
    }
    // Metal / D3D12 only support 1.0 line width; keep uniform 1.0f for zero driver warnings
    Q_UNUSED(lineWidth);
    geom->setLineWidth(1.0f);
}

} // namespace

CurveEditorItem::CurveEditorItem(QQuickItem *parent)
    : QQuickItem(parent) {
    setFlag(ItemHasContents, true);
}

void CurveEditorItem::setX1(double v) { v = std::clamp(v, 0.0, 1.0); if (m_x1 != v) { m_x1 = v; emit curveChanged(); update(); } }
void CurveEditorItem::setY1(double v) { v = std::clamp(v, -0.4, 1.4); if (m_y1 != v) { m_y1 = v; emit curveChanged(); update(); } }
void CurveEditorItem::setX2(double v) { v = std::clamp(v, 0.0, 1.0); if (m_x2 != v) { m_x2 = v; emit curveChanged(); update(); } }
void CurveEditorItem::setY2(double v) { v = std::clamp(v, -0.4, 1.4); if (m_y2 != v) { m_y2 = v; emit curveChanged(); update(); } }
void CurveEditorItem::setStrokeColor(const QColor &c) { if (m_strokeColor != c) { m_strokeColor = c; emit curveChanged(); update(); } }
void CurveEditorItem::setGuideColor(const QColor &c) { if (m_guideColor != c) { m_guideColor = c; emit curveChanged(); update(); } }

QSGNode *CurveEditorItem::updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) {
    auto *root = oldNode ? oldNode : new QSGNode();
    while (root->childCount() < 3) {
        root->appendChildNode(new QSGGeometryNode());
    }

    const float w = static_cast<float>(width());
    const float h = static_cast<float>(height());
    const float pad = 12.0f;
    const float pw = std::max(4.0f, w - pad * 2.0f);
    const float ph = std::max(4.0f, h - pad * 2.0f);

    auto mapX = [&](double nx) { return pad + static_cast<float>(nx) * pw; };
    auto mapY = [&](double ny) { return pad + static_cast<float>(1.0 - ny) * ph; };

    // Handle tangent 1: (0,0) -> (x1,y1)
    auto *h1 = static_cast<QSGGeometryNode *>(root->childAtIndex(0));
    configureLineNode(h1, m_guideColor, 1.2f);
    h1->geometry()->allocate(2);
    auto *v1 = h1->geometry()->vertexDataAsPoint2D();
    v1[0].set(mapX(0.0), mapY(0.0));
    v1[1].set(mapX(m_x1), mapY(m_y1));
    h1->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);

    // Handle tangent 2: (1,1) -> (x2,y2)
    auto *h2 = static_cast<QSGGeometryNode *>(root->childAtIndex(1));
    configureLineNode(h2, m_guideColor, 1.2f);
    h2->geometry()->allocate(2);
    auto *v2 = h2->geometry()->vertexDataAsPoint2D();
    v2[0].set(mapX(1.0), mapY(1.0));
    v2[1].set(mapX(m_x2), mapY(m_y2));
    h2->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);

    // Main cubic-bezier curve via Rust math kernel
    auto *curve = static_cast<QSGGeometryNode *>(root->childAtIndex(2));
    configureLineNode(curve, m_strokeColor, 2.2f);
    constexpr int kSteps = 64;
    curve->geometry()->allocate(kSteps + 1);
    auto *vc = curve->geometry()->vertexDataAsPoint2D();
    for (int i = 0; i <= kSteps; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kSteps);
        const double y = cutit_eval_cubic_bezier(m_x1, m_y1, m_x2, m_y2, t);
        vc[i].set(mapX(t), mapY(y));
    }
    curve->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);

    return root;
}
