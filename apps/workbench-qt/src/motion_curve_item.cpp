// SPDX-License-Identifier: LicenseRef-Proprietary
#include "motion_curve_item.h"

#include <QPointF>
#include <QSGFlatColorMaterial>
#include <QSGGeometry>
#include <QSGGeometryNode>
#include <QSGNode>
#include <QVariantMap>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

void buildRibbon(QSGGeometryNode *node, const std::vector<QPointF> &pts, float halfThickness, const QColor &color) {
    auto *mat = static_cast<QSGFlatColorMaterial *>(node->material());
    if (!mat) {
        mat = new QSGFlatColorMaterial();
        node->setMaterial(mat);
        node->setFlag(QSGNode::OwnsMaterial);
    }
    mat->setColor(color);

    const int n = static_cast<int>(pts.size());
    auto *geom = node->geometry();
    if (!geom) {
        geom = new QSGGeometry(QSGGeometry::defaultAttributes_Point2D(), 0);
        geom->setDrawingMode(QSGGeometry::DrawTriangleStrip);
        node->setGeometry(geom);
        node->setFlag(QSGNode::OwnsGeometry);
    }

    if (n < 2) {
        geom->allocate(0);
        node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
        return;
    }

    geom->allocate(n * 2);
    auto *v = geom->vertexDataAsPoint2D();
    for (int i = 0; i < n; ++i) {
        const QPointF pPrev = pts[std::max(0, i - 1)];
        const QPointF pNext = pts[std::min(n - 1, i + 1)];
        double dx = pNext.x() - pPrev.x();
        double dy = pNext.y() - pPrev.y();
        const double len = std::hypot(dx, dy);
        double nx = 0.0, ny = -1.0;
        if (len > 1e-5) {
            nx = -dy / len;
            ny = dx / len;
        }
        v[i * 2].set(static_cast<float>(pts[i].x() + nx * halfThickness),
                     static_cast<float>(pts[i].y() + ny * halfThickness));
        v[i * 2 + 1].set(static_cast<float>(pts[i].x() - nx * halfThickness),
                         static_cast<float>(pts[i].y() - ny * halfThickness));
    }
    node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
}

void buildAreaFill(QSGGeometryNode *node, const std::vector<QPointF> &pts, float bottomY, const QColor &color) {
    auto *mat = static_cast<QSGFlatColorMaterial *>(node->material());
    if (!mat) {
        mat = new QSGFlatColorMaterial();
        node->setMaterial(mat);
        node->setFlag(QSGNode::OwnsMaterial);
    }
    mat->setColor(color);

    const int n = static_cast<int>(pts.size());
    auto *geom = node->geometry();
    if (!geom) {
        geom = new QSGGeometry(QSGGeometry::defaultAttributes_Point2D(), 0);
        geom->setDrawingMode(QSGGeometry::DrawTriangleStrip);
        node->setGeometry(geom);
        node->setFlag(QSGNode::OwnsGeometry);
    }
    if (n < 2) {
        geom->allocate(0);
        node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
        return;
    }
    geom->allocate(n * 2);
    auto *v = geom->vertexDataAsPoint2D();
    for (int i = 0; i < n; ++i) {
        v[i * 2].set(static_cast<float>(pts[i].x()), static_cast<float>(pts[i].y()));
        v[i * 2 + 1].set(static_cast<float>(pts[i].x()), bottomY);
    }
    node->markDirty(QSGNode::DirtyGeometry | QSGNode::DirtyMaterial);
}

} // namespace

MotionCurveItem::MotionCurveItem(QQuickItem *parent)
    : QQuickItem(parent) {
    setFlag(ItemHasContents, true);
}

void MotionCurveItem::setKeyframes(const QVariantList &kfs) {
    m_keyframes = kfs;
    emit changed();
    update();
}
void MotionCurveItem::setImuCurve(const QVariantList &curve) {
    m_imuCurve = curve;
    emit changed();
    update();
}
void MotionCurveItem::setFollowCurve(const QVariantList &curve) {
    m_followCurve = curve;
    emit changed();
    update();
}
void MotionCurveItem::setFollowMode(bool on) {
    if (m_followMode != on) {
        m_followMode = on;
        emit changed();
        update();
    }
}
void MotionCurveItem::setTrimIn(double v) { if (m_trimIn != v) { m_trimIn = v; emit changed(); update(); } }
void MotionCurveItem::setTrimOut(double v) { if (m_trimOut != v) { m_trimOut = v; emit changed(); update(); } }
void MotionCurveItem::setCurveColor(const QColor &c) { if (m_curveColor != c) { m_curveColor = c; emit changed(); update(); } }
void MotionCurveItem::setImuColor(const QColor &c) { if (m_imuColor != c) { m_imuColor = c; emit changed(); update(); } }

QSGNode *MotionCurveItem::updatePaintNode(QSGNode *oldNode, UpdatePaintNodeData *) {
    auto *root = oldNode ? oldNode : new QSGNode();
    while (root->childCount() < 4) {
        root->appendChildNode(new QSGGeometryNode());
    }

    auto *midlineNode = static_cast<QSGGeometryNode *>(root->childAtIndex(0));
    auto *imuNode = static_cast<QSGGeometryNode *>(root->childAtIndex(1));
    auto *areaNode = static_cast<QSGGeometryNode *>(root->childAtIndex(2));
    auto *splineNode = static_cast<QSGGeometryNode *>(root->childAtIndex(3));

    const float w = static_cast<float>(width());
    const float h = static_cast<float>(height());
    if (w <= 2.0f || h <= 2.0f) {
        return root;
    }

    // 1. Subtle horizontal centerline
    buildRibbon(midlineNode, {QPointF(0.0, h * 0.5), QPointF(w, h * 0.5)}, 0.5f, QColor(255, 255, 255, 16));

    // 2. Real IMU angular velocity curve from OSV metadata (only drawn when present)
    std::vector<QPointF> imuPts;
    const int nImu = m_imuCurve.size();
    if (nImu >= 2) {
        imuPts.reserve(nImu);
        for (int i = 0; i < nImu; ++i) {
            const double f = static_cast<double>(i) / static_cast<double>(nImu - 1);
            const double mag = std::clamp(m_imuCurve[i].toDouble(), 0.0, 1.0);
            const double ny = 0.84 - mag * 0.34;
            imuPts.emplace_back(f * w, ny * h);
        }
    }
    buildRibbon(imuNode, imuPts, 0.85f, m_imuColor);

    // 3. Keyframe cubic Bezier / Linear / Snap spline OR smoothed IMU movement-direction trajectory
    std::vector<QPointF> splinePts;
    if (m_followMode) {
        const int nf = m_followCurve.size();
        if (nf >= 2) {
            splinePts.reserve(nf);
            for (int i = 0; i < nf; ++i) {
                const double f = static_cast<double>(i) / static_cast<double>(nf - 1);
                const double ny = std::clamp(m_followCurve[i].toDouble(), 0.12, 0.88);
                splinePts.emplace_back(f * w, ny * h);
            }
        }
    } else {
        std::vector<QPointF> kpts;
        std::vector<int> easings;
        kpts.reserve(m_keyframes.size());
        easings.reserve(m_keyframes.size());
        for (const QVariant &item : m_keyframes) {
            const QVariantMap m = item.toMap();
            kpts.emplace_back(m.value(QStringLiteral("pos")).toDouble() * w,
                              m.value(QStringLiteral("curveY"), 0.5).toDouble() * h);
            easings.push_back(m.value(QStringLiteral("easing"), 0).toInt());
        }

        if (kpts.size() >= 2) {
            constexpr int kSegSamples = 24;
            for (size_t i = 0; i + 1 < kpts.size(); ++i) {
                const QPointF p0 = kpts[i];
                const QPointF p3 = kpts[i + 1];
                const int ease = easings[i];
                const int start = (i == 0) ? 0 : 1;
                if (ease == 1) {
                    // Linear segment
                    if (i == 0) splinePts.push_back(p0);
                    splinePts.push_back(p3);
                } else if (ease == 2) {
                    // Snap (fast-out / hold-tail curve)
                    const QPointF p1(p0.x() + (p3.x() - p0.x()) * 0.14, p3.y());
                    const QPointF p2(p0.x() + (p3.x() - p0.x()) * 0.30, p3.y());
                    for (int s = start; s <= kSegSamples; ++s) {
                        const double t = static_cast<double>(s) / kSegSamples;
                        const double u = 1.0 - t;
                        const double x = u * u * u * p0.x() + 3.0 * u * u * t * p1.x() +
                                         3.0 * u * t * t * p2.x() + t * t * t * p3.x();
                        const double y = u * u * u * p0.y() + 3.0 * u * u * t * p1.y() +
                                         3.0 * u * t * t * p2.y() + t * t * t * p3.y();
                        splinePts.emplace_back(x, y);
                    }
                } else {
                    // Smooth ease-in-out
                    const double mx = (p0.x() + p3.x()) * 0.5;
                    const QPointF p1(mx, p0.y());
                    const QPointF p2(mx, p3.y());
                    for (int s = start; s <= kSegSamples; ++s) {
                        const double t = static_cast<double>(s) / kSegSamples;
                        const double u = 1.0 - t;
                        const double x = u * u * u * p0.x() + 3.0 * u * u * t * p1.x() +
                                         3.0 * u * t * t * p2.x() + t * t * t * p3.x();
                        const double y = u * u * u * p0.y() + 3.0 * u * u * t * p1.y() +
                                         3.0 * u * t * t * p2.y() + t * t * t * p3.y();
                        splinePts.emplace_back(x, y);
                    }
                }
            }
        }
    }

    QColor areaCol = m_curveColor;
    areaCol.setAlpha(m_followMode ? 32 : 24);
    buildAreaFill(areaNode, splinePts, h, areaCol);
    buildRibbon(splineNode, splinePts, m_followMode ? 1.5f : 1.25f, m_curveColor);

    return root;
}
