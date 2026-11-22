// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts
import QtQuick.Shapes
import PanoWorkbench

Rectangle {
    id: root

    property var controller
    signal openRequested()

    color: Theme.canvasBg

    function targetAspect() {
        if (!root.controller) return 16.0 / 9.0
        var m = root.controller.effectiveViewportMode
        if (m === 3 || m === 4 || m === 5) return 2.0
        switch (root.controller.aspectIndex) {
        case 1: return 9.0 / 16.0
        case 2: return 1.0
        case 3: return 2.0
        default: return 16.0 / 9.0
        }
    }

    function fmtDeg(v, signed) {
        var n = Math.round(v)
        return (signed && n > 0 ? "+" : "") + n + "°"
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Pure Darkroom Stage
        Item {
            id: well
            Layout.fillWidth: true
            Layout.fillHeight: true

            readonly property real padX: 28
            readonly property real padY: 18
            readonly property real availW: Math.max(120, width - padX * 2)
            readonly property real availH: Math.max(90, height - padY * 2)
            readonly property real asp: root.targetAspect()
            readonly property real fitW: (availW / availH > asp) ? (availH * asp) : availW
            readonly property real fitH: fitW / asp

            Rectangle {
                id: monitorFrame
                width: Math.round(well.fitW)
                height: Math.round(well.fitH)
                anchors.centerIn: parent
                radius: Theme.radiusMd
                color: "#06070b"
                border.width: 1
                border.color: "#22ffffff"
                clip: true

                // Real GPU QRhi 360° Viewport
                PanoViewportItem {
                    id: gpuView
                    anchors.fill: parent
                    anchors.margins: 1
                    controller: root.controller
                    renderMode: root.controller ? root.controller.effectiveViewportMode : 0
                    yaw: root.controller ? root.controller.yaw : 0
                    pitch: root.controller ? root.controller.pitch : 0
                    roll: root.controller ? root.controller.roll : 0
                    fov: root.controller ? root.controller.fov : 86
                    abCompare: root.controller ? root.controller.abCompare : false
                    abSplit: root.controller ? root.controller.abSplit : 0.5
                    dlogLut: root.controller ? root.controller.dlogLut : false
                    exposure: root.controller ? root.controller.exposure : 0.0
                    contrast: root.controller ? root.controller.contrast : 0.0
                    saturation: root.controller ? root.controller.saturation : 0.0
                    temperature: root.controller ? root.controller.temperature : 5200
                    showRoiBox: root.controller ? (root.controller.inspectMode === 3 || root.controller.aspectIndex === 3) : false
                    frameGeneration: root.controller ? root.controller.frameGeneration : 0
                }

                // Quiet empty-stage prompt when no source is loaded
                Item {
                    visible: !root.controller || !root.controller.hasClips
                    anchors.fill: parent
                    z: 20

                    Column {
                        anchors.centerIn: parent
                        spacing: 12

                        Rectangle {
                            anchors.horizontalCenter: parent.horizontalCenter
                            width: 124
                            height: 36
                            radius: Theme.radiusMd
                            color: openBtnMa.containsMouse ? Theme.primaryHover : Theme.primary

                            Text {
                                anchors.centerIn: parent
                                text: "打开素材"
                                color: "#ffffff"
                                font.family: Theme.fontSans
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                            }

                            MouseArea {
                                id: openBtnMa
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: root.openRequested()
                            }
                        }

                        Text {
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: "拖入 .OSV / .MP4 文件"
                            color: Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                        }
                    }
                }

                // Rule-of-thirds composition grid
                Item {
                    anchors.fill: parent
                    visible: root.controller && root.controller.hasFrame && root.controller.showGrid
                    opacity: 0.22

                    Rectangle { x: parent.width / 3; width: 1; height: parent.height; color: "#ffffff" }
                    Rectangle { x: parent.width * 2 / 3; width: 1; height: parent.height; color: "#ffffff" }
                    Rectangle { y: parent.height / 3; height: 1; width: parent.width; color: "#ffffff" }
                    Rectangle { y: parent.height * 2 / 3; height: 1; width: parent.width; color: "#ffffff" }
                }

                // Direct 360° Canvas Gestures: Drag=Orbit, Wheel=Zoom FOV, DoubleClick=Recenter
                MouseArea {
                    id: orbitArea
                    visible: root.controller && root.controller.hasClips
                    anchors.fill: parent
                    cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
                    property real lastX: 0
                    property real lastY: 0

                    onPressed: function(mouse) {
                        lastX = mouse.x
                        lastY = mouse.y
                    }
                    onPositionChanged: function(mouse) {
                        if (!pressed || !root.controller) return
                        var dx = mouse.x - lastX
                        var dy = mouse.y - lastY
                        lastX = mouse.x
                        lastY = mouse.y
                        var sens = root.controller.fov / Math.max(240.0, monitorFrame.height)
                        root.controller.orbitBy(-dx * sens, dy * sens)
                    }
                    onDoubleClicked: if (root.controller) root.controller.recenterCamera()
                    onWheel: function(wheel) {
                        if (!root.controller) return
                        root.controller.zoomFovBy(wheel.angleDelta.y > 0 ? -3.0 : 3.0)
                    }
                }

                // Draggable A/B Split Curtain
                Item {
                    visible: root.controller && root.controller.hasFrame && root.controller.abCompare
                    anchors.fill: parent

                    Rectangle {
                        id: splitLine
                        x: parent.width * (root.controller ? root.controller.abSplit : 0.5) - 1
                        width: 2
                        height: parent.height
                        color: "#e6ffffff"

                        Rectangle {
                            width: 26
                            height: 26
                            radius: 13
                            anchors.centerIn: parent
                            color: "#e00c0f16"
                            border.width: 1.5
                            border.color: "#ffffff"

                            Shape {
                                width: 14
                                height: 12
                                anchors.centerIn: parent
                                preferredRendererType: Shape.CurveRenderer
                                ShapePath {
                                    strokeColor: "#ffffff"
                                    strokeWidth: 1.6
                                    fillColor: "transparent"
                                    capStyle: ShapePath.RoundCap
                                    joinStyle: ShapePath.RoundJoin
                                    PathSvg { path: "M 4.5 2.5 L 1.5 6 L 4.5 9.5 M 9.5 2.5 L 12.5 6 L 9.5 9.5" }
                                }
                            }
                        }

                        MouseArea {
                            anchors.centerIn: parent
                            width: 30
                            height: parent.height
                            cursorShape: Qt.SizeHorCursor
                            onPositionChanged: function(mouse) {
                                if (!pressed || !root.controller) return
                                var pt = mapToItem(monitorFrame, mouse.x, mouse.y)
                                root.controller.abSplit = pt.x / Math.max(1, monitorFrame.width)
                            }
                        }
                    }

                    Rectangle {
                        anchors.left: parent.left
                        anchors.top: parent.top
                        anchors.leftMargin: 12
                        anchors.topMargin: 44
                        height: 22
                        width: 40
                        radius: 4
                        color: "#b0090b10"
                        border.width: 1
                        border.color: "#22ffffff"
                        Text { anchors.centerIn: parent; text: "原色"; color: "#cbd5e1"; font.family: Theme.fontSans; font.pixelSize: 10 }
                    }

                    Rectangle {
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 12
                        height: 22
                        width: 40
                        radius: 4
                        color: "#b0090b10"
                        border.width: 1
                        border.color: "#22ffffff"
                        Text { anchors.centerIn: parent; text: "调色"; color: "#f8fafc"; font.family: Theme.fontSans; font.pixelSize: 10 }
                    }
                }

                // Minimal Tabular Angle HUD (numbers only)
                Rectangle {
                    visible: root.controller && root.controller.hasFrame
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.margins: 12
                    height: 24
                    width: hudRow.implicitWidth + 18
                    radius: 5
                    color: "#a8090b10"
                    border.width: 1
                    border.color: "#1effffff"

                    Row {
                        id: hudRow
                        anchors.centerIn: parent
                        spacing: 10

                        Text {
                            text: "Y " + (root.controller ? root.fmtDeg(root.controller.yaw, true) : "0°")
                            color: "#f8fafc"
                            font.family: Theme.fontMono
                            font.pixelSize: 11
                            font.weight: Font.Medium
                        }
                        Text {
                            text: "P " + (root.controller ? root.fmtDeg(root.controller.pitch, true) : "0°")
                            color: "#f8fafc"
                            font.family: Theme.fontMono
                            font.pixelSize: 11
                            font.weight: Font.Medium
                        }
                        Text {
                            text: "FOV " + (root.controller ? root.fmtDeg(root.controller.fov, false) : "86°")
                            color: "#f8fafc"
                            font.family: Theme.fontMono
                            font.pixelSize: 11
                            font.weight: Font.Medium
                        }
                        Row {
                            visible: root.controller && root.controller.reframeTrackMode === 1 && root.controller.hasImuTrack
                            spacing: 5
                            anchors.verticalCenter: parent.verticalCenter
                            Rectangle {
                                width: 6; height: 6; radius: 3
                                anchors.verticalCenter: parent.verticalCenter
                                color: Theme.success
                            }
                            Text {
                                text: "移动跟随"
                                color: Theme.success
                                font.family: Theme.fontSans
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                            }
                        }
                    }
                }

                // Subtle loading badge during frame decode / production stitched preview warmup
                Rectangle {
                    visible: root.controller && root.controller.isLoading
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 12
                    height: 24
                    width: loadTxt.implicitWidth + 16
                    radius: 5
                    color: "#c8090b10"
                    border.width: 1
                    border.color: "#22ffffff"

                    Text {
                        id: loadTxt
                        anchors.centerIn: parent
                        text: (root.controller && root.controller.inspectMode === 4) ? "渲染成片帧…" : "解码中…"
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: 11
                    }
                }

                // Interactive 360° GPU Minimap (click/drag to jump sphere direction)
                Rectangle {
                    id: minimapBox
                    visible: root.controller && root.controller.hasFrame && root.controller.showMinimap && root.controller.effectiveViewportMode <= 2
                    anchors.left: parent.left
                    anchors.bottom: parent.bottom
                    anchors.margins: 12
                    width: Math.max(120, Math.min(168, Math.round(monitorFrame.width * 0.16)))
                    height: Math.round(width * 0.5)
                    radius: Theme.radiusSm
                    color: "#090b10"
                    border.width: 1
                    border.color: "#3dffffff"
                    clip: true

                    PanoViewportItem {
                        anchors.fill: parent
                        anchors.margins: 1
                        controller: root.controller
                        renderMode: 6
                        yaw: root.controller ? root.controller.yaw : 0
                        pitch: root.controller ? root.controller.pitch : 0
                        fov: root.controller ? root.controller.fov : 86
                        frameGeneration: minimapBox.visible && root.controller ? root.controller.frameGeneration : 0
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.CrossCursor
                        function jump(mx, my) {
                            if (!root.controller) return
                            root.controller.jumpFromMinimap(mx / Math.max(1, width), my / Math.max(1, height))
                        }
                        onPressed: function(mouse) { jump(mouse.x, mouse.y) }
                        onPositionChanged: function(mouse) { if (pressed) jump(mouse.x, mouse.y) }
                    }
                }
            }
        }

        // Bridge Control Bar (62px @ 1080p — directly between Canvas and Timeline)
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: Theme.bridgeBarHeight
            color: "#11131a"

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                height: 1
                color: Theme.hairlineSubtle
            }

            Item {
                anchors.fill: parent
                anchors.leftMargin: 22
                anchors.rightMargin: 22

                // Left: Transport + SMPTE timecode
                Row {
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 8
                    opacity: (root.controller && root.controller.hasClips) ? 1.0 : 0.45

                    Rectangle {
                        width: 28; height: 28; radius: Theme.radiusMd
                        color: prevFMa.containsMouse ? Theme.surfaceHover : "transparent"
                        anchors.verticalCenter: parent.verticalCenter

                        Shape {
                            width: 12; height: 12; anchors.centerIn: parent
                            preferredRendererType: Shape.CurveRenderer
                            ShapePath {
                                strokeColor: Theme.textSecondary; strokeWidth: 1.8; fillColor: "transparent"
                                capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin
                                PathSvg { path: "M 8 2 L 4 6 L 8 10" }
                            }
                        }
                        MouseArea {
                            id: prevFMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.stepFrame(-1)
                        }
                    }

                    Rectangle {
                        width: 34; height: 34; radius: 17
                        color: playMa.containsMouse ? Theme.primaryHover : Theme.primary
                        anchors.verticalCenter: parent.verticalCenter

                        Shape {
                            width: 14; height: 14; anchors.centerIn: parent
                            preferredRendererType: Shape.CurveRenderer
                            ShapePath {
                                strokeColor: "transparent"; fillColor: "#ffffff"
                                PathSvg {
                                    path: (root.controller && root.controller.isPlaying)
                                          ? "M 3 2 L 6 2 L 6 12 L 3 12 Z M 8 2 L 11 2 L 11 12 L 8 12 Z"
                                          : "M 4 2 L 12 7 L 4 12 Z"
                                }
                            }
                        }
                        MouseArea {
                            id: playMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.togglePlay()
                        }
                    }

                    Rectangle {
                        width: 28; height: 28; radius: Theme.radiusMd
                        color: nextFMa.containsMouse ? Theme.surfaceHover : "transparent"
                        anchors.verticalCenter: parent.verticalCenter

                        Shape {
                            width: 12; height: 12; anchors.centerIn: parent
                            preferredRendererType: Shape.CurveRenderer
                            ShapePath {
                                strokeColor: Theme.textSecondary; strokeWidth: 1.8; fillColor: "transparent"
                                capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin
                                PathSvg { path: "M 4 2 L 8 6 L 4 10" }
                            }
                        }
                        MouseArea {
                            id: nextFMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.stepFrame(1)
                        }
                    }

                    Row {
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 6
                        leftPadding: 6
                        Text {
                            text: root.controller ? root.controller.currentTimecode : "00:00:00"
                            color: Theme.textPrimary
                            font.family: Theme.fontMono
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                        Text {
                            text: "/ " + (root.controller ? root.controller.totalTimecode : "00:00:00")
                            color: Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: 12
                        }
                    }
                }

                // Center: Playhead-aware Keyframe Cluster OR IMU Movement-Direction Follow Controls
                Row {
                    visible: !root.controller || root.controller.reframeTrackMode === 0
                    anchors.centerIn: parent
                    spacing: 8
                    opacity: (root.controller && root.controller.hasClips) ? 1.0 : 0.45

                    Rectangle {
                        height: 30
                        width: kfRow.implicitWidth + 6
                        radius: Theme.radiusMd
                        color: Theme.surfaceBg
                        border.width: 1
                        border.color: Theme.hairline

                        Row {
                            id: kfRow
                            anchors.centerIn: parent
                            spacing: 2

                            Rectangle {
                                width: 24; height: 24; radius: Theme.radiusSm
                                color: pkMa.containsMouse ? Theme.surfaceHover : "transparent"
                                Shape {
                                    width: 10; height: 10; anchors.centerIn: parent
                                    preferredRendererType: Shape.CurveRenderer
                                    ShapePath {
                                        strokeColor: Theme.textSecondary; strokeWidth: 1.7; fillColor: "transparent"
                                        capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin
                                        PathSvg { path: "M 7 1.5 L 3 5 L 7 8.5" }
                                    }
                                }
                                MouseArea {
                                    id: pkMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.jumpPrevKeyframe()
                                }
                            }

                            Rectangle {
                                readonly property bool onKf: root.controller && root.controller.onKeyframe
                                height: 24
                                width: kfInner.implicitWidth + 18
                                radius: Theme.radiusSm
                                color: onKf ? Theme.keyframeSoft : (kftMa.containsMouse ? Theme.surfaceHover : "transparent")

                                Row {
                                    id: kfInner
                                    anchors.centerIn: parent
                                    spacing: 7
                                    Rectangle {
                                        width: 8; height: 8; rotation: 45; radius: 1
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: parent.parent.onKf ? Theme.keyframe : "transparent"
                                        border.width: 1.5
                                        border.color: parent.parent.onKf ? Theme.keyframe : Theme.textSecondary
                                    }
                                    Text {
                                        text: "关键帧"
                                        color: parent.parent.onKf ? Theme.keyframe : Theme.textSecondary
                                        font.family: Theme.fontSans
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                    }
                                }
                                MouseArea {
                                    id: kftMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.toggleKeyframeAtPlayhead()
                                }
                            }

                            Rectangle {
                                width: 24; height: 24; radius: Theme.radiusSm
                                color: nkMa.containsMouse ? Theme.surfaceHover : "transparent"
                                Shape {
                                    width: 10; height: 10; anchors.centerIn: parent
                                    preferredRendererType: Shape.CurveRenderer
                                    ShapePath {
                                        strokeColor: Theme.textSecondary; strokeWidth: 1.7; fillColor: "transparent"
                                        capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin
                                        PathSvg { path: "M 3 1.5 L 7 5 L 3 8.5" }
                                    }
                                }
                                MouseArea {
                                    id: nkMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.jumpNextKeyframe()
                                }
                            }
                        }
                    }

                    Rectangle {
                        readonly property bool autoOn: root.controller && root.controller.autoKeyframe
                        height: 30
                        width: autoRow.implicitWidth + 18
                        radius: Theme.radiusMd
                        color: autoOn ? Theme.dangerSoft : "transparent"
                        border.width: 1
                        border.color: autoOn ? "#88ef4444" : Theme.hairline

                        Row {
                            id: autoRow
                            anchors.centerIn: parent
                            spacing: 6
                            Rectangle {
                                width: 7; height: 7; radius: 3.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: parent.parent.autoOn ? Theme.danger : Theme.textMuted
                            }
                            Text {
                                text: "自动"
                                color: parent.parent.autoOn ? Theme.textPrimary : Theme.textSecondary
                                font.family: Theme.fontSans
                                font.pixelSize: 12
                                font.weight: Font.Medium
                            }
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.autoKeyframe = !root.controller.autoKeyframe
                        }
                    }
                }

                // Center (IMU Movement-Direction Follow Mode)
                Row {
                    visible: root.controller && root.controller.reframeTrackMode === 1
                    anchors.centerIn: parent
                    spacing: 8

                    Rectangle {
                        height: 30
                        width: followPillRow.implicitWidth + 20
                        radius: Theme.radiusMd
                        color: "#2010b981"
                        border.width: 1
                        border.color: "#7a10b981"

                        Row {
                            id: followPillRow
                            anchors.centerIn: parent
                            spacing: 7
                            Rectangle {
                                width: 7; height: 7; radius: 3.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: Theme.success
                            }
                            Text {
                                text: "移动跟随"
                                color: Theme.textPrimary
                                font.family: Theme.fontSans
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                            }
                            Text {
                                text: root.controller ? root.controller.imuFollowStatusText : ""
                                color: Theme.textSecondary
                                font.family: Theme.fontMono
                                font.pixelSize: 11
                            }
                        }
                    }

                    Rectangle {
                        visible: root.controller && root.controller.hasImuOffset
                        height: 30
                        width: bridgeRstTxt.implicitWidth + 18
                        radius: Theme.radiusMd
                        color: bridgeRstMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                        border.width: 1
                        border.color: Theme.hairline

                        Text {
                            id: bridgeRstTxt
                            anchors.centerIn: parent
                            text: "归正"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
                        MouseArea {
                            id: bridgeRstMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.resetImuOffset()
                        }
                    }

                    Rectangle {
                        height: 30
                        width: bridgeBakeTxt.implicitWidth + 18
                        radius: Theme.radiusMd
                        color: bridgeBakeMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                        border.width: 1
                        border.color: Theme.hairline

                        Text {
                            id: bridgeBakeTxt
                            anchors.centerIn: parent
                            text: "转为关键帧"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
                        MouseArea {
                            id: bridgeBakeMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.bakeImuTrackToKeyframes()
                        }
                    }
                }

                // Right: Recenter / Grid / Minimap toggles
                Row {
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 6

                    Rectangle {
                        width: 30; height: 30; radius: Theme.radiusMd
                        color: recMa.containsMouse ? Theme.surfaceHover : "transparent"
                        Shape {
                            width: 15; height: 15; anchors.centerIn: parent
                            preferredRendererType: Shape.CurveRenderer
                            ShapePath {
                                strokeColor: recMa.containsMouse ? Theme.textPrimary : Theme.textSecondary
                                strokeWidth: 1.5; fillColor: "transparent"; capStyle: ShapePath.RoundCap
                                PathSvg { path: "M 7.5 1 L 7.5 4 M 7.5 11 L 7.5 14 M 1 7.5 L 4 7.5 M 11 7.5 L 14 7.5 M 7.5 5 A 2.5 2.5 0 1 0 7.5 10 A 2.5 2.5 0 1 0 7.5 5" }
                            }
                        }
                        MouseArea {
                            id: recMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.recenterCamera()
                        }
                    }

                    Rectangle {
                        readonly property bool on: root.controller && root.controller.showGrid
                        width: 30; height: 30; radius: Theme.radiusMd
                        color: on ? Theme.primarySoft : (gMa.containsMouse ? Theme.surfaceHover : "transparent")
                        border.width: 1
                        border.color: on ? Theme.primaryBorder : "transparent"
                        Shape {
                            width: 14; height: 14; anchors.centerIn: parent
                            preferredRendererType: Shape.CurveRenderer
                            ShapePath {
                                strokeColor: parent.parent.on ? Theme.textPrimary : Theme.textSecondary
                                strokeWidth: 1.4; fillColor: "transparent"
                                PathSvg { path: "M 1.5 1.5 L 12.5 1.5 L 12.5 12.5 L 1.5 12.5 Z M 5.2 1.5 L 5.2 12.5 M 8.8 1.5 L 8.8 12.5 M 1.5 5.2 L 12.5 5.2 M 1.5 8.8 L 12.5 8.8" }
                            }
                        }
                        MouseArea {
                            id: gMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.showGrid = !root.controller.showGrid
                        }
                    }

                    Rectangle {
                        readonly property bool on: root.controller && root.controller.showMinimap
                        width: 30; height: 30; radius: Theme.radiusMd
                        color: on ? Theme.primarySoft : (mMa.containsMouse ? Theme.surfaceHover : "transparent")
                        border.width: 1
                        border.color: on ? Theme.primaryBorder : "transparent"
                        Shape {
                            width: 15; height: 15; anchors.centerIn: parent
                            preferredRendererType: Shape.CurveRenderer
                            ShapePath {
                                strokeColor: parent.parent.on ? Theme.textPrimary : Theme.textSecondary
                                strokeWidth: 1.4; fillColor: "transparent"
                                PathSvg { path: "M 7.5 1.5 A 6 6 0 1 0 7.5 13.5 A 6 6 0 1 0 7.5 1.5 M 1.5 7.5 L 13.5 7.5 M 7.5 1.5 C 5 4.2 5 10.8 7.5 13.5 M 7.5 1.5 C 10 4.2 10 10.8 7.5 13.5" }
                            }
                        }
                        MouseArea {
                            id: mMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.showMinimap = !root.controller.showMinimap
                        }
                    }
                }
            }
        }
    }
}
