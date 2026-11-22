// SPDX-License-Identifier: LicenseRef-Proprietary
#include "thumbnail_provider.h"

#include <QMutexLocker>

ThumbnailProvider::ThumbnailProvider()
    : QQuickImageProvider(QQuickImageProvider::Image) {}

QImage ThumbnailProvider::requestImage(const QString &id, QSize *size, const QSize &requestedSize) {
    QMutexLocker locker(&m_mutex);
    QImage img = m_thumbs.value(id);
    if (img.isNull()) {
        img = QImage(160, 80, QImage::Format_RGBA8888);
        img.fill(QColor(18, 21, 30));
    }
    if (size) {
        *size = img.size();
    }
    if (requestedSize.width() > 0 && requestedSize.height() > 0) {
        return img.scaled(requestedSize, Qt::KeepAspectRatioByExpanding, Qt::SmoothTransformation);
    }
    return img;
}

void ThumbnailProvider::setThumbnail(const QString &id, const QImage &image) {
    QMutexLocker locker(&m_mutex);
    m_thumbs.insert(id, image);
}

void ThumbnailProvider::removeThumbnail(const QString &id) {
    QMutexLocker locker(&m_mutex);
    m_thumbs.remove(id);
}
