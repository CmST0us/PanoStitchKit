// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts
import QtQuick.Shapes
import PanoWorkbench

Rectangle {
    id: root

    property var controller
    property bool mediaBinVisible: true
    property bool queueOpen: false
    property bool exportActive: false

    signal toggleMediaBin()
    signal toggleQueue()
    signal openExport()

    height: Theme.topBarHeight
    color: Theme.panelBg

    // Bottom hairline
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 1
        color: Theme.hairline
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 14
        anchors.rightMargin: 14
        spacing: 12

        // Left: Media bin toggle + current clip + aspect ratio segmented control
        RowLayout {
            spacing: 10
            Layout.fillWidth: true

            // Sidebar toggle icon button
            Rectangle {
                width: 30
                height: 28
                radius: Theme.radiusMd
                color: root.mediaBinVisible ? Theme.primarySoft : (sbMa.containsMouse ? Theme.surfaceHover : "transparent")
                border.width: 1
                border.color: root.mediaBinVisible ? Theme.primaryBorder : "transparent"

                Shape {
                    width: 15
                    height: 13
                    anchors.centerIn: parent
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: root.mediaBinVisible ? Theme.textPrimary : Theme.textSecondary
                        strokeWidth: 1.5
                        fillColor: "transparent"
                        PathSvg { path: "M 1.5 1.5 L 13.5 1.5 L 13.5 11.5 L 1.5 11.5 Z M 5.5 1.5 L 5.5 11.5" }
                    }
                }

                MouseArea {
                    id: sbMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.toggleMediaBin()
                }
            }

            Text {
                text: (root.controller && root.controller.hasClips) ? root.controller.currentClipName : "未打开素材"
                color: (root.controller && root.controller.hasClips) ? Theme.textPrimary : Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: 13
                font.weight: (root.controller && root.controller.hasClips) ? Font.DemiBold : Font.Normal
                elide: Text.ElideMiddle
                Layout.maximumWidth: 220
            }

            Text {
                visible: root.controller && root.controller.hasClips
                text: root.controller ? root.controller.currentClipSpecs : ""
                color: Theme.textMuted
                font.family: Theme.fontMono
                font.pixelSize: 11
            }

            // Aspect ratio segmented pill (16:9 / 9:16 / 1:1 / 360°)
            Rectangle {
                height: 28
                width: aspectRow.implicitWidth + 6
                radius: Theme.radiusMd
                color: Theme.surfaceBg
                border.width: 1
                border.color: Theme.hairline

                Row {
                    id: aspectRow
                    anchors.centerIn: parent
                    spacing: 2

                    Repeater {
                        model: ["16:9", "9:16", "1:1", "360°"]
                        delegate: Rectangle {
                            required property string modelData
                            required property int index
                            readonly property bool active: root.controller && root.controller.aspectIndex === index
                            height: 22
                            width: aspTxt.implicitWidth + 14
                            radius: Theme.radiusSm
                            color: active ? Theme.panelBg : (aspMa.containsMouse ? Theme.surfaceHover : "transparent")
                            border.width: active ? 1 : 0
                            border.color: active ? "#2d3344" : "transparent"

                            Text {
                                id: aspTxt
                                anchors.centerIn: parent
                                text: modelData
                                color: active ? Theme.textPrimary : Theme.textSecondary
                                font.family: Theme.fontMono
                                font.pixelSize: 11
                                font.weight: active ? Font.DemiBold : Font.Normal
                            }

                            MouseArea {
                                id: aspMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: if (root.controller) root.controller.aspectIndex = index
                            }
                        }
                    }
                }
            }
        }

        // Center: Undo / Redo + Split Compare
        RowLayout {
            spacing: 6

            // Undo
            Rectangle {
                width: 28
                height: 28
                radius: Theme.radiusMd
                color: undoMa.containsMouse && enabled ? Theme.surfaceHover : "transparent"
                opacity: enabled ? 1.0 : 0.35
                enabled: root.controller && root.controller.canUndo

                Shape {
                    width: 14
                    height: 14
                    anchors.centerIn: parent
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: Theme.textSecondary
                        strokeWidth: 1.5
                        fillColor: "transparent"
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        PathSvg { path: "M 5 5 L 2 8 L 5 11 M 2 8 L 9.5 8 C 11.5 8 12.5 9.2 12.5 11 L 12.5 12" }
                    }
                }

                MouseArea {
                    id: undoMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: if (root.controller) root.controller.undo()
                }
            }

            // Redo
            Rectangle {
                width: 28
                height: 28
                radius: Theme.radiusMd
                color: redoMa.containsMouse && enabled ? Theme.surfaceHover : "transparent"
                opacity: enabled ? 1.0 : 0.35
                enabled: root.controller && root.controller.canRedo

                Shape {
                    width: 14
                    height: 14
                    anchors.centerIn: parent
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: Theme.textSecondary
                        strokeWidth: 1.5
                        fillColor: "transparent"
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        PathSvg { path: "M 9 5 L 12 8 L 9 11 M 12 8 L 4.5 8 C 2.5 8 1.5 9.2 1.5 11 L 1.5 12" }
                    }
                }

                MouseArea {
                    id: redoMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: if (root.controller) root.controller.redo()
                }
            }

            Rectangle { width: 1; height: 16; color: Theme.hairline }

            // Split A/B Compare button
            Rectangle {
                readonly property bool active: root.controller && root.controller.abCompare
                height: 28
                width: abRow.implicitWidth + 16
                radius: Theme.radiusMd
                color: active ? Theme.primarySoft : (abMa.containsMouse ? Theme.surfaceHover : "transparent")
                border.width: 1
                border.color: active ? Theme.primaryBorder : "transparent"

                Row {
                    id: abRow
                    anchors.centerIn: parent
                    spacing: 6

                    Shape {
                        width: 14
                        height: 12
                        anchors.verticalCenter: parent.verticalCenter
                        preferredRendererType: Shape.CurveRenderer
                        ShapePath {
                            strokeColor: parent.parent.active ? Theme.textPrimary : Theme.textSecondary
                            strokeWidth: 1.4
                            fillColor: "transparent"
                            PathSvg { path: "M 1.5 1.5 L 12.5 1.5 L 12.5 10.5 L 1.5 10.5 Z M 7 1.5 L 7 10.5" }
                        }
                    }

                    Text {
                        text: "对比"
                        color: parent.parent.active ? Theme.textPrimary : Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }

                MouseArea {
                    id: abMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: if (root.controller) root.controller.abCompare = !root.controller.abCompare
                }
            }
        }

        // Right: Hardware indicator + Queue pill + Export CTA
        RowLayout {
            spacing: 8
            Layout.alignment: Qt.AlignRight

            Row {
                spacing: 6
                Rectangle {
                    width: 6
                    height: 6
                    radius: 3
                    color: Theme.success
                    anchors.verticalCenter: parent.verticalCenter
                }
                Text {
                    text: root.controller ? root.controller.gpuBackendName : "GPU"
                    color: Theme.textSecondary
                    font.family: Theme.fontMono
                    font.pixelSize: 11
                    anchors.verticalCenter: parent.verticalCenter
                }
            }

            Rectangle {
                height: 28
                width: qRow.implicitWidth + 16
                radius: Theme.radiusMd
                color: root.queueOpen ? Theme.primarySoft : (qMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg)
                border.width: 1
                border.color: root.queueOpen ? Theme.primary : Theme.hairline

                Row {
                    id: qRow
                    anchors.centerIn: parent
                    spacing: 6

                    Text {
                        text: "队列"
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        anchors.verticalCenter: parent.verticalCenter
                    }

                    Rectangle {
                        height: 17
                        width: Math.max(18, qCntTxt.implicitWidth + 10)
                        radius: 8.5
                        color: Theme.primarySoft
                        anchors.verticalCenter: parent.verticalCenter

                        Text {
                            id: qCntTxt
                            anchors.centerIn: parent
                            text: root.controller ? root.controller.queueCount.toString() : "0"
                            color: Theme.primaryHover
                            font.family: Theme.fontMono
                            font.pixelSize: 10
                            font.weight: Font.Bold
                        }
                    }
                }

                MouseArea {
                    id: qMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.toggleQueue()
                }
            }

            Rectangle {
                height: 28
                width: 64
                radius: Theme.radiusMd
                color: expMa.containsMouse ? Theme.primaryHover : Theme.primary
                border.width: root.exportActive ? 1.5 : 0
                border.color: "#93c5fd"

                Text {
                    anchors.centerIn: parent
                    text: "导出"
                    color: "#ffffff"
                    font.family: Theme.fontSans
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                }

                MouseArea {
                    id: expMa
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.openExport()
                }
            }
        }
    }
}
