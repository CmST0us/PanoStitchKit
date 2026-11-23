// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts
import QtQuick.Shapes
import PanoWorkbench

Rectangle {
    id: root

    property var controller

    height: Theme.timelineHeight
    color: Theme.canvasBg

    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: 1
        color: Theme.hairline
        z: 10
    }

    function fmtRuler(frac) {
        var d = root.controller ? root.controller.durationSecs : 0.0
        var s = Math.max(0, frac * d)
        var mm = Math.floor(s / 60)
        var ss = Math.floor(s % 60)
        return (mm < 10 ? "0" : "") + mm + ":" + (ss < 10 ? "0" : "") + ss
    }

    // Full-timeline click + drag scrubbing (underneath trim handles & keyframe diamonds)
    MouseArea {
        id: scrubArea
        anchors.fill: parent
        cursorShape: (root.controller && root.controller.hasClips) ? Qt.PointingHandCursor : Qt.ArrowCursor
        function scrubX(mx) {
            if (!root.controller || !root.controller.hasClips) return
            var norm = Math.max(0.0, Math.min(1.0, (mx - 16) / Math.max(1, width - 32)))
            root.controller.scrubTo(norm)
        }
        onPressed: function(mouse) { scrubX(mouse.x) }
        onPositionChanged: function(mouse) { if (pressed) scrubX(mouse.x) }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // 1. Tick-marked Time Ruler
        Rectangle {
            id: ruler
            Layout.fillWidth: true
            Layout.preferredHeight: 34
            color: Theme.panelBg

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Theme.hairline
            }

            Repeater {
                model: 57
                delegate: Rectangle {
                    required property int index
                    readonly property bool major: (index % 8) === 0
                    x: 16 + (ruler.width - 32) * (index / 56.0)
                    anchors.bottom: parent.bottom
                    width: 1
                    height: major ? 9 : 5
                    color: major ? "#475569" : "#282e3d"
                }
            }

            Repeater {
                model: (root.controller && root.controller.hasClips) ? 8 : 0
                delegate: Text {
                    required property int index
                    x: Math.max(16, Math.min(ruler.width - implicitWidth - 16,
                        16 + (ruler.width - 32) * (index / 7.0) - (index === 0 ? 0 : (index === 7 ? implicitWidth : implicitWidth / 2))))
                    anchors.top: parent.top
                    anchors.topMargin: 7
                    text: root.fmtRuler(index / 7.0)
                    color: Theme.textMuted
                    font.family: Theme.fontMono
                    font.pixelSize: 10
                }
            }
        }

        // 2. Clip Track with Draggable In/Out Trim Handles
        Item {
            id: clipBand
            Layout.fillWidth: true
            Layout.preferredHeight: 84

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Theme.hairlineSubtle
            }

            readonly property real trackLeft: 16
            readonly property real trackW: Math.max(100, width - 32)

            // Full darkened track rail
            Rectangle {
                x: clipBand.trackLeft
                width: clipBand.trackW
                y: 12
                height: parent.height - 24
                radius: Theme.radiusMd
                color: "#11131b"
                border.width: 1
                border.color: Theme.hairlineSubtle
            }

            // Active trimmed segment (only when a real clip is loaded)
            Rectangle {
                id: trimSegment
                visible: root.controller && root.controller.hasClips
                readonly property real tIn: root.controller ? root.controller.trimIn : 0.0
                readonly property real tOut: root.controller ? root.controller.trimOut : 1.0
                x: clipBand.trackLeft + clipBand.trackW * tIn
                width: Math.max(40, clipBand.trackW * (tOut - tIn))
                y: 10
                height: parent.height - 20
                radius: Theme.radiusMd
                border.width: 1.5
                border.color: Theme.primary
                clip: true

                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: "#3b2563eb" }
                    GradientStop { position: 0.5; color: "#2d1d4ed8" }
                    GradientStop { position: 1.0; color: "#3b2563eb" }
                }

                Text {
                    anchors.left: parent.left
                    anchors.leftMargin: 22
                    anchors.top: parent.top
                    anchors.topMargin: 10
                    text: root.controller ? root.controller.currentClipName : ""
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                }

                Text {
                    anchors.left: parent.left
                    anchors.leftMargin: 22
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 10
                    text: root.controller ? root.controller.currentClipSpecs : ""
                    color: Theme.textSecondary
                    font.family: Theme.fontMono
                    font.pixelSize: 10
                }

                Text {
                    anchors.right: parent.right
                    anchors.rightMargin: 22
                    anchors.top: parent.top
                    anchors.topMargin: 10
                    text: root.controller ? (root.controller.trimmedDurationSecs.toFixed(1) + "s") : ""
                    color: "#e2e8f0"
                    font.family: Theme.fontMono
                    font.pixelSize: 11
                }

                // Tactile Left Trim Handle (||)
                Rectangle {
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: 12
                    color: Theme.primary

                    Row {
                        anchors.centerIn: parent
                        spacing: 2
                        Rectangle { width: 1.2; height: 18; color: "#ccffffff" }
                        Rectangle { width: 1.2; height: 18; color: "#ccffffff" }
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.SizeHorCursor
                        onPositionChanged: function(mouse) {
                            if (!pressed || !root.controller) return
                            var pt = mapToItem(clipBand, mouse.x, mouse.y)
                            root.controller.trimIn = (pt.x - clipBand.trackLeft) / clipBand.trackW
                        }
                    }
                }

                // Tactile Right Trim Handle (||)
                Rectangle {
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: 12
                    color: Theme.primary

                    Row {
                        anchors.centerIn: parent
                        spacing: 2
                        Rectangle { width: 1.2; height: 18; color: "#ccffffff" }
                        Rectangle { width: 1.2; height: 18; color: "#ccffffff" }
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.SizeHorCursor
                        onPositionChanged: function(mouse) {
                            if (!pressed || !root.controller) return
                            var pt = mapToItem(clipBand, mouse.x, mouse.y)
                            root.controller.trimOut = (pt.x - clipBand.trackLeft) / clipBand.trackW
                        }
                    }
                }
            }
        }

        // 3. Keyframe Motion Curve + Real IMU Angular Velocity Lane
        Item {
            id: kfLane
            Layout.fillWidth: true
            Layout.fillHeight: true

            readonly property real trackLeft: 16
            readonly property real trackW: Math.max(100, width - 32)

            MotionCurveItem {
                x: kfLane.trackLeft
                width: kfLane.trackW
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                keyframes: root.controller ? root.controller.keyframes : []
                imuCurve: root.controller ? root.controller.imuCurve : []
                followCurve: root.controller ? root.controller.followCurve : []
                followMode: root.controller ? (root.controller.reframeTrackMode === 1 || root.controller.reframeTrackMode === 2) : false
                trimIn: root.controller ? root.controller.trimIn : 0.0
                trimOut: root.controller ? root.controller.trimOut : 1.0
                curveColor: (root.controller && root.controller.reframeTrackMode === 2)
                            ? "#38bdf8"
                            : ((root.controller && root.controller.reframeTrackMode === 1) ? Theme.success : Theme.keyframe)
                imuColor: (root.controller && root.controller.reframeTrackMode >= 1) ? "#4010b981" : "#8010b981"
            }

            // Subject Tracking Anchor Frame Pin (Mode 2)
            Item {
                visible: root.controller && root.controller.reframeTrackMode === 2 && root.controller.hasSubjectTrack
                x: kfLane.trackLeft + kfLane.trackW * (root.controller ? root.controller.subjectAnchorPos : 0.0) - 5
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                width: 10
                z: 5

                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: 1.5
                    color: "#8038bdf8"
                }

                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.top: parent.top
                    anchors.topMargin: 6
                    width: 8
                    height: 8
                    radius: 4
                    color: "#38bdf8"
                    border.width: 1.5
                    border.color: "#0a0c12"
                }
            }

            // Draggable Keyframe Diamonds (Keyframe mode only)
            Repeater {
                model: (root.controller && root.controller.reframeTrackMode === 0) ? root.controller.keyframes : []

                delegate: Item {
                    required property var modelData
                    required property int index

                    width: 22
                    height: 22
                    x: kfLane.trackLeft + kfLane.trackW * modelData.pos - width / 2
                    y: kfLane.height * modelData.curveY - height / 2
                    z: modelData.selected ? 6 : 4

                    Rectangle {
                        anchors.centerIn: parent
                        width: modelData.selected ? 14 : 12
                        height: width
                        rotation: 45
                        radius: 2
                        color: modelData.selected ? "#ffffff" : Theme.keyframe
                        border.width: modelData.selected ? 2.5 : 1.5
                        border.color: modelData.selected ? Theme.keyframe : "#0a0c12"
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: pressed ? Qt.ClosedHandCursor : Qt.PointingHandCursor
                        property real startX: 0
                        property bool dragged: false

                        onPressed: function(mouse) {
                            startX = mouse.x
                            dragged = false
                        }
                        onPositionChanged: function(mouse) {
                            if (!pressed || !root.controller) return
                            if (Math.abs(mouse.x - startX) > 2) dragged = true
                            if (dragged) {
                                var pt = mapToItem(kfLane, mouse.x, mouse.y)
                                root.controller.moveKeyframe(index, (pt.x - kfLane.trackLeft) / kfLane.trackW)
                            }
                        }
                        onReleased: {
                            if (!dragged && root.controller) {
                                root.controller.selectKeyframe(index)
                            }
                        }
                    }
                }
            }
        }
    }

    // Playhead spanning ruler + clip + curve lanes
    Item {
        id: playhead
        visible: root.controller && root.controller.hasClips
        x: 16 + Math.max(1, root.width - 32) * (root.controller ? root.controller.playheadPos : 0.0)
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: 2
        z: 12

        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: 1.5
            color: Theme.danger
        }

        Shape {
            width: 14
            height: 12
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.top: parent.top
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: "transparent"
                fillColor: Theme.danger
                PathSvg { path: "M 0 0 L 14 0 L 14 6.5 L 7 12 L 0 6.5 Z" }
            }
        }
    }
}
