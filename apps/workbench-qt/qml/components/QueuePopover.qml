// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import PanoWorkbench

Rectangle {
    id: root

    property var controller
    signal closeRequested()

    width: 312
    height: Math.min(380, contentCol.implicitHeight + 24)
    radius: Theme.radiusLg
    color: "#f5161922"
    border.width: 1
    border.color: "#32384b"

    Column {
        id: contentCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 12
        spacing: 8

        Item {
            width: parent.width
            height: 18
            Text {
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                text: "导出队列"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }
            Row {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                spacing: 10
                Text {
                    visible: root.controller && root.controller.queueCount > 0
                    text: "清理已完成"
                    color: clrMa.containsMouse ? Theme.textPrimary : Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: 11
                    MouseArea {
                        id: clrMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                        onClicked: if (root.controller) root.controller.clearFinishedQueue()
                    }
                }
                Text {
                    text: root.controller ? root.controller.gpuBackendName : "GPU"
                    color: Theme.success
                    font.family: Theme.fontMono
                    font.pixelSize: 11
                }
            }
        }

        Rectangle { width: parent.width; height: 1; color: Theme.hairline }

        // Empty state
        Item {
            visible: !root.controller || root.controller.queueCount === 0
            width: parent.width
            height: 44
            Text {
                anchors.centerIn: parent
                text: "暂无导出任务"
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: 11
            }
        }

        Repeater {
            model: root.controller ? root.controller.renderQueue : []

            delegate: Rectangle {
                required property var modelData
                required property int index
                width: contentCol.width
                height: 58
                radius: Theme.radiusMd
                color: Theme.surfaceBg
                border.width: 1
                border.color: modelData.state === 1 ? Theme.primaryBorder : Theme.hairline

                Column {
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 5

                    Item {
                        width: parent.width
                        height: 15
                        Text {
                            anchors.left: parent.left
                            anchors.right: actRow.left
                            anchors.rightMargin: 6
                            text: modelData.name
                            elide: Text.ElideMiddle
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: 11
                            font.weight: Font.Medium
                        }
                        Row {
                            id: actRow
                            anchors.right: parent.right
                            spacing: 6
                            Text {
                                text: modelData.status
                                color: modelData.state === 2 ? Theme.success
                                       : (modelData.state === 3 ? Theme.danger
                                          : (modelData.state === 1 ? Theme.primaryHover : Theme.textMuted))
                                font.family: Theme.fontMono
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                            }
                            Text {
                                visible: modelData.state === 2
                                text: "定位"
                                color: Theme.primaryHover
                                font.family: Theme.fontSans
                                font.pixelSize: 10
                                MouseArea {
                                    anchors.fill: parent; anchors.margins: -3; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.revealFile(modelData.outputPath)
                                }
                            }
                            Text {
                                visible: modelData.state === 1
                                text: "取消"
                                color: Theme.danger
                                font.family: Theme.fontSans
                                font.pixelSize: 10
                                MouseArea {
                                    anchors.fill: parent; anchors.margins: -3; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.cancelExport()
                                }
                            }
                            Text {
                                visible: modelData.state !== 1
                                text: "×"
                                color: Theme.textMuted
                                font.pixelSize: 12
                                MouseArea {
                                    anchors.fill: parent; anchors.margins: -3; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.removeQueueItem(index)
                                }
                            }
                        }
                    }

                    Text {
                        width: parent.width
                        elide: Text.ElideRight
                        text: modelData.fps > 0
                              ? (modelData.spec + " · " + Math.round(modelData.fps) + " fps")
                              : modelData.spec
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: 10
                    }

                    Rectangle {
                        width: parent.width
                        height: 3.5
                        radius: 2
                        color: "#262b38"
                        Rectangle {
                            height: parent.height
                            radius: 2
                            width: parent.width * Math.max(0, Math.min(1, modelData.progress))
                            color: modelData.state === 2 ? Theme.success : (modelData.state === 3 ? Theme.danger : Theme.primary)
                        }
                    }
                }
            }
        }

        Rectangle {
            readonly property bool canAdd: root.controller && root.controller.hasClips
            width: parent.width
            height: 30
            radius: Theme.radiusMd
            opacity: canAdd ? 1.0 : 0.45
            color: addMa.containsMouse && canAdd ? Theme.primaryHover : Theme.primary

            Text {
                anchors.centerIn: parent
                text: "加入当前片段"
                color: "#ffffff"
                font.family: Theme.fontSans
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }

            MouseArea {
                id: addMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: parent.canAdd ? Qt.PointingHandCursor : Qt.ArrowCursor
                onClicked: if (parent.canAdd) root.controller.enqueueCurrentClip()
            }
        }
    }
}
