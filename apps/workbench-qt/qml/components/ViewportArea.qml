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
                    eyez: root.controller ? root.controller.eyez : 0.5549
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
                    visible: root.controller && root.controller.hasClips && !root.controller.subjectSelectActive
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

                // Live Tracked Subject Corner-Bracket Reticle Overlay
                Item {
                    id: subjectBoxOverlay
                    visible: root.controller
                             && root.controller.hasFrame
                             && root.controller.reframeTrackMode === 2
                             && root.controller.showSubjectBox
                             && root.controller.subjectBoxVisible
                             && !root.controller.subjectSelectActive
                    anchors.fill: parent
                    z: 14

                    readonly property real bx: Math.round((root.controller ? root.controller.subjectBoxX : 0) * width)
                    readonly property real by: Math.round((root.controller ? root.controller.subjectBoxY : 0) * height)
                    readonly property real bw: Math.max(24, Math.round((root.controller ? root.controller.subjectBoxW : 0) * width))
                    readonly property real bh: Math.max(24, Math.round((root.controller ? root.controller.subjectBoxH : 0) * height))
                    readonly property bool locked: (root.controller ? root.controller.subjectBoxConfidence : 0) >= 0.15
                    readonly property color boxColor: locked ? "#38bdf8" : "#f59e0b"

                    Item {
                        x: subjectBoxOverlay.bx
                        y: subjectBoxOverlay.by
                        width: subjectBoxOverlay.bw
                        height: subjectBoxOverlay.bh

                        readonly property real cornerLen: Math.max(10, Math.min(20, Math.min(width, height) * 0.28))

                        Rectangle {
                            anchors.fill: parent
                            radius: 3
                            color: subjectBoxOverlay.locked ? "#1438bdf8" : "#14f59e0b"
                            border.width: 1
                            border.color: subjectBoxOverlay.locked ? "#4438bdf8" : "#55f59e0b"
                        }

                        // 4 Crisp L-Corners
                        Rectangle { x: 0; y: 0; width: parent.cornerLen; height: 2.5; color: subjectBoxOverlay.boxColor }
                        Rectangle { x: 0; y: 0; width: 2.5; height: parent.cornerLen; color: subjectBoxOverlay.boxColor }

                        Rectangle { x: parent.width - parent.cornerLen; y: 0; width: parent.cornerLen; height: 2.5; color: subjectBoxOverlay.boxColor }
                        Rectangle { x: parent.width - 2.5; y: 0; width: 2.5; height: parent.cornerLen; color: subjectBoxOverlay.boxColor }

                        Rectangle { x: 0; y: parent.height - 2.5; width: parent.cornerLen; height: 2.5; color: subjectBoxOverlay.boxColor }
                        Rectangle { x: 0; y: parent.height - parent.cornerLen; width: 2.5; height: parent.cornerLen; color: subjectBoxOverlay.boxColor }

                        Rectangle { x: parent.width - parent.cornerLen; y: parent.height - 2.5; width: parent.cornerLen; height: 2.5; color: subjectBoxOverlay.boxColor }
                        Rectangle { x: parent.width - 2.5; y: parent.height - parent.cornerLen; width: 2.5; height: parent.cornerLen; color: subjectBoxOverlay.boxColor }

                        // Center Crosshair Pip
                        Rectangle { anchors.centerIn: parent; width: 8; height: 1.2; color: subjectBoxOverlay.boxColor; opacity: 0.8 }
                        Rectangle { anchors.centerIn: parent; width: 1.2; height: 8; color: subjectBoxOverlay.boxColor; opacity: 0.8 }

                        // Micro Lock Badge
                        Rectangle {
                            x: 0
                            y: parent.y > 24 ? -22 : 4
                            height: 18
                            width: lockBadgeTxt.implicitWidth + 10
                            radius: 3
                            color: "#cc090b10"
                            border.width: 1
                            border.color: subjectBoxOverlay.boxColor

                            Text {
                                id: lockBadgeTxt
                                anchors.centerIn: parent
                                text: {
                                    var cls = (root.controller && root.controller.subjectTargetLabel !== "")
                                              ? (root.controller.subjectTargetLabel + " · ")
                                              : ""
                                    if (root.controller && root.controller.subjectTrackStatus === 1) {
                                        return cls + "跟踪 " + Math.round(root.controller.subjectTrackProgress * 100) + "%"
                                    }
                                    return cls + (subjectBoxOverlay.locked ? "主体锁定" : "遮挡重寻")
                                }
                                color: subjectBoxOverlay.boxColor
                                font.family: Theme.fontSans
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                            }
                        }
                    }
                }

                // Interactive CoreML 80-Class One-Click + Manual Marquee Subject Selection Mode
                Item {
                    id: subjectSelectOverlay
                    visible: root.controller && root.controller.hasClips && root.controller.subjectSelectActive
                    anchors.fill: parent
                    z: 22

                    property bool dragging: false
                    property real startX: 0
                    property real startY: 0
                    property real curX: 0
                    property real curY: 0
                    property int hoveredDetIndex: -1

                    readonly property real rectX: Math.min(startX, curX)
                    readonly property real rectY: Math.min(startY, curY)
                    readonly property real rectW: Math.abs(curX - startX)
                    readonly property real rectH: Math.abs(curY - startY)
                    readonly property var detList: (root.controller && root.controller.detectedSubjects)
                                                   ? root.controller.detectedSubjects : []

                    function hitTestDetected(mx, my) {
                        if (width <= 1 || height <= 1 || !detList || detList.length === 0) return -1
                        var u = mx / width
                        var v = my / height
                        var bestIdx = -1
                        var bestArea = 1e9
                        for (var i = 0; i < detList.length; ++i) {
                            var d = detList[i]
                            if (u >= d.x && u <= d.x + d.width && v >= d.y && v <= d.y + d.height) {
                                var area = d.width * d.height
                                if (area < bestArea) {
                                    bestArea = area
                                    bestIdx = i
                                }
                            }
                        }
                        return bestIdx
                    }

                    // Subtle dark scrim to signal selection mode
                    Rectangle {
                        anchors.fill: parent
                        color: "#2206080d"
                    }

                    // CoreML 80-Class Detected Candidate Boxes (click to lock instantly, or drag anywhere for custom box)
                    Repeater {
                        model: subjectSelectOverlay.detList
                        delegate: Item {
                            required property var modelData
                            required property int index
                            readonly property bool isHot: subjectSelectOverlay.hoveredDetIndex === index && !subjectSelectOverlay.dragging

                            x: Math.round(modelData.x * subjectSelectOverlay.width)
                            y: Math.round(modelData.y * subjectSelectOverlay.height)
                            width: Math.max(24, Math.round(modelData.width * subjectSelectOverlay.width))
                            height: Math.max(24, Math.round(modelData.height * subjectSelectOverlay.height))

                            Rectangle {
                                anchors.fill: parent
                                radius: 4
                                color: parent.isHot ? "#2c38bdf8" : "#1210b981"
                                border.width: parent.isHot ? 2 : 1.5
                                border.color: parent.isHot ? "#38bdf8" : "#9910b981"
                            }

                            // Category + Confidence Pill
                            Rectangle {
                                x: 0
                                y: parent.y > 22 ? -21 : 4
                                height: 19
                                width: detLblRow.implicitWidth + 10
                                radius: 4
                                color: parent.isHot ? "#ee0284c7" : "#cc090b10"
                                border.width: 1
                                border.color: parent.isHot ? "#7dd3fc" : "#9910b981"

                                Row {
                                    id: detLblRow
                                    anchors.centerIn: parent
                                    spacing: 4
                                    Text {
                                        text: modelData.label
                                        color: "#f8fafc"
                                        font.family: Theme.fontSans
                                        font.pixelSize: 10
                                        font.weight: Font.DemiBold
                                    }
                                    Text {
                                        text: Math.round(modelData.confidence * 100) + "%"
                                        color: parent.parent.parent.isHot ? "#e0f2fe" : "#6ee7b7"
                                        font.family: Theme.fontMono
                                        font.pixelSize: 9
                                    }
                                }
                            }
                        }
                    }

                    // Live Marquee Rectangle while dragging
                    Rectangle {
                        visible: subjectSelectOverlay.dragging && subjectSelectOverlay.rectW > 8 && subjectSelectOverlay.rectH > 8
                        x: subjectSelectOverlay.rectX
                        y: subjectSelectOverlay.rectY
                        width: subjectSelectOverlay.rectW
                        height: subjectSelectOverlay.rectH
                        color: "#2438bdf8"
                        border.width: 2
                        border.color: "#38bdf8"
                        radius: 2
                    }

                    MouseArea {
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: (subjectSelectOverlay.hoveredDetIndex >= 0 && !subjectSelectOverlay.dragging)
                                     ? Qt.PointingHandCursor : Qt.CrossCursor
                        onPressed: function(mouse) {
                            subjectSelectOverlay.dragging = true
                            subjectSelectOverlay.startX = Math.max(0, Math.min(width, mouse.x))
                            subjectSelectOverlay.startY = Math.max(0, Math.min(height, mouse.y))
                            subjectSelectOverlay.curX = subjectSelectOverlay.startX
                            subjectSelectOverlay.curY = subjectSelectOverlay.startY
                        }
                        onPositionChanged: function(mouse) {
                            if (subjectSelectOverlay.dragging) {
                                subjectSelectOverlay.curX = Math.max(0, Math.min(width, mouse.x))
                                subjectSelectOverlay.curY = Math.max(0, Math.min(height, mouse.y))
                            } else {
                                subjectSelectOverlay.hoveredDetIndex = subjectSelectOverlay.hitTestDetected(mouse.x, mouse.y)
                            }
                        }
                        onExited: {
                            if (!subjectSelectOverlay.dragging) {
                                subjectSelectOverlay.hoveredDetIndex = -1
                            }
                        }
                        onReleased: function(mouse) {
                            if (!subjectSelectOverlay.dragging) return
                            subjectSelectOverlay.dragging = false
                            var rw = subjectSelectOverlay.rectW
                            var rh = subjectSelectOverlay.rectH
                            var aspect = width / Math.max(1, height)
                            if (rw < 10 && rh < 10) {
                                var hit = subjectSelectOverlay.hitTestDetected(mouse.x, mouse.y)
                                if (hit >= 0 && root.controller) {
                                    root.controller.selectDetectedSubject(hit, aspect)
                                }
                            } else if (rw >= 14 && rh >= 14 && root.controller && width > 1 && height > 1) {
                                root.controller.startSubjectTracking(
                                    subjectSelectOverlay.rectX / width,
                                    subjectSelectOverlay.rectY / height,
                                    (subjectSelectOverlay.rectX + rw) / width,
                                    (subjectSelectOverlay.rectY + rh) / height,
                                    aspect,
                                    -1
                                )
                            }
                        }
                    }

                    // Top-center floating prompt pill
                    Rectangle {
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.top: parent.top
                        anchors.topMargin: 14
                        height: 30
                        width: selPromptRow.implicitWidth + 24
                        radius: 15
                        color: "#dd0b0f18"
                        border.width: 1
                        border.color: "#8838bdf8"

                        Row {
                            id: selPromptRow
                            anchors.centerIn: parent
                            spacing: 10

                            Rectangle {
                                width: 7; height: 7; radius: 3.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: subjectSelectOverlay.detList.length > 0 ? "#10b981" : "#38bdf8"
                            }
                            Text {
                                text: subjectSelectOverlay.detList.length > 0
                                      ? ("点击目标一键锁定，或拖动框选 · 已识别 " + subjectSelectOverlay.detList.length + " 个")
                                      : "在画面中拖动框选要跟随的主体"
                                color: "#f8fafc"
                                font.family: Theme.fontSans
                                font.pixelSize: 11
                                font.weight: Font.Medium
                                anchors.verticalCenter: parent.verticalCenter
                            }
                            Text {
                                visible: root.controller && root.controller.hasCoreMlTracking
                                text: "重新识别"
                                color: "#38bdf8"
                                font.family: Theme.fontSans
                                font.pixelSize: 11
                                font.weight: Font.Medium
                                anchors.verticalCenter: parent.verticalCenter
                                MouseArea {
                                    anchors.fill: parent
                                    anchors.margins: -6
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) {
                                        root.controller.detectViewportSubjects(
                                            monitorFrame.width / Math.max(1, monitorFrame.height))
                                    }
                                }
                            }
                            Text {
                                text: "取消"
                                color: "#94a3b8"
                                font.family: Theme.fontSans
                                font.pixelSize: 11
                                anchors.verticalCenter: parent.verticalCenter
                                MouseArea {
                                    anchors.fill: parent
                                    anchors.margins: -6
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.cancelSubjectSelection()
                                }
                            }
                        }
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
                        Row {
                            visible: root.controller && root.controller.reframeTrackMode === 2
                            spacing: 5
                            anchors.verticalCenter: parent.verticalCenter
                            Rectangle {
                                width: 6; height: 6; radius: 3
                                anchors.verticalCenter: parent.verticalCenter
                                color: "#38bdf8"
                            }
                            Text {
                                text: (root.controller && root.controller.subjectTrackStatus === 1)
                                      ? ("主体跟踪 " + Math.round(root.controller.subjectTrackProgress * 100) + "%")
                                      : "主体跟踪"
                                color: "#38bdf8"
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
                        eyez: root.controller ? root.controller.eyez : 0.5549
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

                // Center (Subject Tracking & Follow Composition Mode)
                Row {
                    visible: root.controller && root.controller.reframeTrackMode === 2
                    anchors.centerIn: parent
                    spacing: 8

                    Rectangle {
                        height: 30
                        width: subjPillRow.implicitWidth + 20
                        radius: Theme.radiusMd
                        color: "#2038bdf8"
                        border.width: 1
                        border.color: "#7a38bdf8"

                        Row {
                            id: subjPillRow
                            anchors.centerIn: parent
                            spacing: 7
                            Rectangle {
                                width: 7; height: 7; radius: 3.5
                                anchors.verticalCenter: parent.verticalCenter
                                color: "#38bdf8"
                            }
                            Text {
                                text: "主体跟踪"
                                color: Theme.textPrimary
                                font.family: Theme.fontSans
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                            }
                            Text {
                                text: root.controller ? root.controller.subjectStatusText : ""
                                color: Theme.textSecondary
                                font.family: Theme.fontMono
                                font.pixelSize: 11
                            }
                        }
                    }

                    Rectangle {
                        readonly property bool isTracking: root.controller && root.controller.subjectTrackStatus === 1
                        readonly property bool isSelecting: root.controller && root.controller.subjectSelectActive
                        height: 30
                        width: bridgeSelTxt.implicitWidth + 18
                        radius: Theme.radiusMd
                        color: isTracking ? "#26ef4444" : (bridgeSelMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg)
                        border.width: 1
                        border.color: isTracking ? Theme.danger : (isSelecting ? "#38bdf8" : Theme.hairline)

                        Text {
                            id: bridgeSelTxt
                            anchors.centerIn: parent
                            text: parent.isTracking ? "停止跟踪" : (parent.isSelecting ? "取消选择" : "识别 / 框选")
                            color: parent.isTracking ? "#fca5a5" : Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
                        MouseArea {
                            id: bridgeSelMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (!root.controller) return
                                if (parent.isTracking) root.controller.stopSubjectTracking()
                                else if (parent.isSelecting) root.controller.cancelSubjectSelection()
                                else root.controller.startSubjectSelection()
                            }
                        }
                    }

                    Rectangle {
                        visible: root.controller && root.controller.hasSubjectOffset
                        height: 30
                        width: bridgeSubjRstTxt.implicitWidth + 18
                        radius: Theme.radiusMd
                        color: bridgeSubjRstMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                        border.width: 1
                        border.color: Theme.hairline

                        Text {
                            id: bridgeSubjRstTxt
                            anchors.centerIn: parent
                            text: "归正"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
                        MouseArea {
                            id: bridgeSubjRstMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.resetSubjectOffset()
                        }
                    }

                    Rectangle {
                        visible: root.controller && root.controller.hasSubjectTrack
                        height: 30
                        width: bridgeSubjBakeTxt.implicitWidth + 18
                        radius: Theme.radiusMd
                        color: bridgeSubjBakeMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                        border.width: 1
                        border.color: Theme.hairline

                        Text {
                            id: bridgeSubjBakeTxt
                            anchors.centerIn: parent
                            text: "转为关键帧"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
                        MouseArea {
                            id: bridgeSubjBakeMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: if (root.controller) root.controller.bakeSubjectTrackToKeyframes()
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
