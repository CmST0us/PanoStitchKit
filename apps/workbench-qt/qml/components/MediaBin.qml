// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts
import PanoWorkbench

Rectangle {
    id: root

    property var controller
    property bool expanded: true
    signal importRequested()
    signal queueRequested()

    width: expanded ? Theme.mediaBinWidth : 0
    clip: true
    color: Theme.panelBg

    Behavior on width { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }

    // Right hairline
    Rectangle {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.right: parent.right
        width: 1
        color: Theme.hairline
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.rightMargin: 1
        spacing: 0

        // Header
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: 40

            Text {
                anchors.left: parent.left
                anchors.leftMargin: 14
                anchors.verticalCenter: parent.verticalCenter
                text: "素材"
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }

            Rectangle {
                anchors.right: parent.right
                anchors.rightMargin: 10
                anchors.verticalCenter: parent.verticalCenter
                width: 24
                height: 24
                radius: Theme.radiusSm
                color: addMa.containsMouse ? Theme.surfaceHover : "transparent"

                Text {
                    anchors.centerIn: parent
                    text: "+"
                    color: addMa.containsMouse ? Theme.textPrimary : Theme.textSecondary
                    font.pixelSize: 16
                    font.weight: Font.Medium
                }

                MouseArea {
                    id: addMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.importRequested()
                }
            }

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Theme.hairline
            }
        }

        // Media List or Empty Import Action
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true

            // Quiet empty state when no real files imported
            Item {
                visible: !root.controller || !root.controller.hasClips
                anchors.fill: parent

                Column {
                    anchors.centerIn: parent
                    spacing: 10
                    width: parent.width - 28

                    Rectangle {
                        width: parent.width
                        height: 36
                        radius: Theme.radiusMd
                        color: emptyAddMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                        border.width: 1
                        border.color: emptyAddMa.containsMouse ? Theme.primaryBorder : Theme.hairline

                        Text {
                            anchors.centerIn: parent
                            text: "+ 导入素材"
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }

                        MouseArea {
                            id: emptyAddMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.importRequested()
                        }
                    }

                    Text {
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: ".OSV / .LRF / .MP4 / .MOV"
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: 10
                    }
                }
            }

            // Scrollable 2:1 panoramic clip cards with real decoded thumbnails
            ListView {
                id: clipList
                visible: root.controller && root.controller.hasClips
                anchors.fill: parent
                topMargin: 10
                bottomMargin: 10
                leftMargin: 10
                rightMargin: 10
                spacing: 8
                clip: true
                model: root.controller ? root.controller.clips : []

                delegate: Rectangle {
                    id: clipCard
                    required property var modelData
                    required property int index
                    readonly property bool selected: root.controller && root.controller.currentClipIndex === index

                    width: clipList.width - 20
                    height: cardCol.implicitHeight + 14
                    radius: Theme.radiusMd
                    color: selected ? Theme.primarySoft : (cardMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg)
                    border.width: 1
                    border.color: selected ? Theme.primary : Theme.hairline

                    MouseArea {
                        id: cardMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: if (root.controller) root.controller.selectClip(index)
                    }

                    Column {
                        id: cardCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 7
                        spacing: 6

                        // 2:1 real equirectangular thumbnail
                        Rectangle {
                            width: parent.width
                            height: Math.round(width * 0.48)
                            radius: Theme.radiusSm
                            color: "#0b0d14"
                            clip: true

                            Image {
                                anchors.fill: parent
                                visible: modelData.hasThumb
                                source: modelData.hasThumb ? ("image://thumbs/" + modelData.id) : ""
                                fillMode: Image.PreserveAspectCrop
                                asynchronous: true
                                cache: false
                            }

                            Rectangle {
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                height: 22
                                gradient: Gradient {
                                    GradientStop { position: 0.0; color: "#00000000" }
                                    GradientStop { position: 1.0; color: "#cc080a10" }
                                }
                            }

                            Text {
                                anchors.left: parent.left
                                anchors.bottom: parent.bottom
                                anchors.margins: 5
                                text: modelData.formatBadge || "OSV"
                                color: "#f8fafc"
                                font.family: Theme.fontMono
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                            }

                            Text {
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.margins: 5
                                text: modelData.durationLabel
                                color: "#f8fafc"
                                font.family: Theme.fontMono
                                font.pixelSize: 10
                            }

                            // Hover remove button
                            Rectangle {
                                visible: cardMa.containsMouse || rmMa.containsMouse
                                anchors.right: parent.right
                                anchors.top: parent.top
                                anchors.margins: 4
                                width: 18
                                height: 18
                                radius: 9
                                color: rmMa.containsMouse ? Theme.danger : "#b0090b10"

                                Text {
                                    anchors.centerIn: parent
                                    text: "×"
                                    color: "#ffffff"
                                    font.pixelSize: 12
                                    font.weight: Font.Bold
                                }

                                MouseArea {
                                    id: rmMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: function(mouse) {
                                        mouse.accepted = true
                                        if (root.controller) root.controller.removeClip(index)
                                    }
                                }
                            }
                        }

                        Text {
                            width: parent.width
                            text: modelData.name
                            elide: Text.ElideMiddle
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                        }

                        Item {
                            width: parent.width
                            height: 14
                            Text {
                                anchors.left: parent.left
                                text: modelData.dimensions + " · " + modelData.fpsLabel
                                color: Theme.textMuted
                                font.family: Theme.fontMono
                                font.pixelSize: 10
                            }
                            Text {
                                anchors.right: parent.right
                                text: modelData.colorSpace
                                color: Theme.textMuted
                                font.family: Theme.fontMono
                                font.pixelSize: 10
                            }
                        }
                    }
                }
            }
        }

        // Persistent compact Render Queue progress dock at bottom of Media Bin
        Rectangle {
            id: queueDock
            Layout.fillWidth: true
            Layout.preferredHeight: 68
            color: "#101219"

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                height: 1
                color: Theme.hairline
            }

            readonly property var focusJob: {
                if (!root.controller || root.controller.renderQueue.length === 0) return null
                var list = root.controller.renderQueue
                for (var i = 0; i < list.length; ++i) {
                    if (list[i].state === 1) return list[i]
                }
                return list[list.length - 1]
            }

            Column {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 6

                Item {
                    width: parent.width
                    height: 14
                    Text {
                        anchors.left: parent.left
                        text: root.controller && root.controller.isExporting ? "导出中" : "队列"
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    Text {
                        anchors.right: parent.right
                        text: queueDock.focusJob ? queueDock.focusJob.status : "空闲"
                        color: queueDock.focusJob && queueDock.focusJob.state === 3 ? Theme.danger : Theme.textSecondary
                        font.family: Theme.fontMono
                        font.pixelSize: 11
                    }
                }

                Rectangle {
                    width: parent.width
                    height: 4
                    radius: 2
                    color: "#252936"
                    Rectangle {
                        height: parent.height
                        radius: 2
                        width: parent.width * (queueDock.focusJob ? Math.max(0, Math.min(1, queueDock.focusJob.progress)) : 0)
                        color: (queueDock.focusJob && queueDock.focusJob.state === 2) ? Theme.success : Theme.primary
                    }
                }

                Item {
                    width: parent.width
                    height: 14
                    Text {
                        anchors.left: parent.left
                        anchors.right: fpsLbl.left
                        anchors.rightMargin: 6
                        elide: Text.ElideMiddle
                        text: queueDock.focusJob ? queueDock.focusJob.name : "无任务"
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: 10
                    }
                    Text {
                        id: fpsLbl
                        anchors.right: parent.right
                        text: (queueDock.focusJob && queueDock.focusJob.fps > 0)
                              ? (Math.round(queueDock.focusJob.fps) + " fps")
                              : ""
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: 10
                    }
                }
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: root.queueRequested()
            }
        }
    }
}
