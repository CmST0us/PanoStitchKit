// SPDX-License-Identifier: LicenseRef-Proprietary
#pragma once

#include <QHash>
#include <QImage>
#include <QMutex>
#include <QQuickImageProvider>
#include <QString>

/// 为媒体库提供真实 2:1 首帧全景缩略图（image://thumbs/<id>）。
class ThumbnailProvider : public QQuickImageProvider {
public:
    ThumbnailProvider();

    QImage requestImage(const QString &id, QSize *size, const QSize &requestedSize) override;

    void setThumbnail(const QString &id, const QImage &image);
    void removeThumbnail(const QString &id);

private:
    mutable QMutex m_mutex;
    QHash<QString, QImage> m_thumbs;
};
