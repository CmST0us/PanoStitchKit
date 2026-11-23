// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import CutIt

Rectangle {
    id: root
    radius: Theme.radiusLg
    color: Theme.bgPanel
    border.width: 1
    border.color: Theme.borderPanel
    clip: true

    property string inlineEditId: ""
    property bool showCenterGuideX: false
    property bool showCenterGuideY: false
    property bool isFullscreen: false

    property bool drawingBox: false
    property real boxStartU: 0
    property real boxStartV: 0
    property real boxCurU: 0
    property real boxCurV: 0

    signal requestToggleFullscreen()

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Unobstructed Cinema Preview Stage
        Rectangle {
            id: stage
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: Theme.bgCanvasStage
            clip: true

            readonly property real pad: 14
            readonly property real availW: Math.max(80, width - pad * 2)
            readonly property real availH: Math.max(80, height - pad * 2)
            readonly property real aspect: cutit.canvasAspect
            readonly property real baseW: (availW / availH > aspect) ? (availH * aspect) : availW
            readonly property real baseH: (availW / availH > aspect) ? availH : (availW / aspect)

            Item {
                id: canvasFrame
                width: Math.max(80, stage.baseW * cutit.previewZoom)
                height: Math.max(60, stage.baseH * cutit.previewZoom)
                anchors.centerIn: parent
                clip: true

                Rectangle {
                    anchors.fill: parent
                    color: cutit.canvasBgColor
                    border.width: 1
                    border.color: Theme.border
                }

                // Cross-Platform Qt QRhi GPU Compositor
                CutitViewportItem {
                    id: gpuViewport
                    anchors.fill: parent
                    controller: cutit
                    minimapOnly: false
                    frameGeneration: cutit.frameGeneration
                }

                // 360° Orbit / FOV Wheel / Subject Box Drag
                MouseArea {
                    id: orbitArea
                    anchors.fill: parent
                    acceptedButtons: Qt.LeftButton
                    hoverEnabled: true
                    cursorShape: cutit.subjectSelectMode
                                 ? Qt.CrossCursor
                                 : (cutit.activeBaseIsPano360 ? (pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor) : Qt.ArrowCursor)

                    property real lastX: 0
                    property real lastY: 0

                    onPressed: function(mouse) {
                        if (cutit.subjectSelectMode) {
                            root.drawingBox = true
                            root.boxStartU = Math.max(0, Math.min(1, mouse.x / width))
                            root.boxStartV = Math.max(0, Math.min(1, mouse.y / height))
                            root.boxCurU = root.boxStartU
                            root.boxCurV = root.boxStartV
                            return
                        }
                        lastX = mouse.x
                        lastY = mouse.y
                        root.inlineEditId = ""
                    }

                    onPositionChanged: function(mouse) {
                        if (root.drawingBox) {
                            root.boxCurU = Math.max(0, Math.min(1, mouse.x / width))
                            root.boxCurV = Math.max(0, Math.min(1, mouse.y / height))
                            return
                        }
                        if (pressed && cutit.activeBaseIsPano360) {
                            var dx = mouse.x - lastX
                            var dy = mouse.y - lastY
                            lastX = mouse.x
                            lastY = mouse.y
                            cutit.orbitCamera(-dx * 0.28, -dy * 0.22)
                        }
                    }

                    onReleased: {
                        if (root.drawingBox) {
                            root.drawingBox = false
                            var w = Math.abs(root.boxCurU - root.boxStartU)
                            var h = Math.abs(root.boxCurV - root.boxStartV)
                            if (w > 0.025 && h > 0.025) {
                                cutit.startSubjectTrackingRect(root.boxStartU, root.boxStartV, root.boxCurU, root.boxCurV, -1)
                            }
                        }
                    }

                    onWheel: function(wheel) {
                        if (cutit.activeBaseIsPano360) cutit.zoomFov(-wheel.angleDelta.y * 0.04)
                    }
                }

                // Active Text & Graphic Interactive Overlays
                Repeater {
                    model: cutit.activeOverlayElements
                    Item {
                        id: ovItem
                        readonly property var el: modelData
                        readonly property bool isSel: el.id === cutit.selectedElementId
                        readonly property real scaleFactor: canvasFrame.height / 720.0

                        x: canvasFrame.width * (0.5 + el.posX * 0.5) - width * 0.5
                        y: canvasFrame.height * (0.5 + el.posY * 0.5) - height * 0.5
                        width: el.type === "text"
                               ? Math.max(96, txtDisplay.implicitWidth + 28)
                               : Math.max(48, 170 * el.scaleX * scaleFactor)
                        height: el.type === "text"
                                ? Math.max(32, txtDisplay.implicitHeight + 14)
                                : Math.max(36, 92 * el.scaleY * scaleFactor)
                        rotation: el.rotationDeg
                        opacity: el.opacity

                        Rectangle {
                            visible: el.type === "text"
                            anchors.fill: parent
                            radius: 6
                            color: Qt.rgba(Qt.color(el.textBgColor).r, Qt.color(el.textBgColor).g, Qt.color(el.textBgColor).b, el.textBgOpacity)

                            Text {
                                id: txtDisplay
                                visible: root.inlineEditId !== el.id
                                anchors.centerIn: parent
                                text: el.textContent
                                color: el.textColor
                                font.family: Theme.fontSans
                                font.pixelSize: Math.round(Math.max(12, el.fontSize * ovItem.scaleFactor * el.scaleY))
                                font.bold: el.fontBold
                                font.italic: el.fontItalic
                                font.underline: el.fontUnderline
                                font.letterSpacing: el.letterSpacing * ovItem.scaleFactor
                                horizontalAlignment: el.textAlign === 0 ? Text.AlignLeft : (el.textAlign === 2 ? Text.AlignRight : Text.AlignHCenter)
                            }

                            TextInput {
                                visible: root.inlineEditId === el.id
                                anchors.fill: parent; anchors.margins: 4
                                text: el.textContent
                                color: el.textColor
                                font.family: Theme.fontSans
                                font.pixelSize: Math.round(Math.max(12, el.fontSize * ovItem.scaleFactor * el.scaleY))
                                font.bold: el.fontBold
                                horizontalAlignment: TextInput.AlignHCenter
                                verticalAlignment: TextInput.AlignVCenter
                                selectByMouse: true
                                onEditingFinished: { cutit.updateElementText(el.id, text); root.inlineEditId = "" }
                            }
                        }

                        Rectangle {
                            visible: el.type === "graphic"
                            anchors.fill: parent
                            radius: (el.graphicShape === "ellipse" || el.graphicShape === "badge" || el.graphicShape === "callout") ? height * 0.5 : el.cornerRadius
                            color: el.fillColor
                            border.width: el.strokeWidth
                            border.color: el.strokeColor

                            Text {
                                anchors.centerIn: parent
                                visible: el.graphicShape === "badge" || el.graphicShape === "callout" || el.graphicShape === "star" || el.graphicShape === "arrow"
                                text: el.name
                                color: "#ffffff"
                                font.family: Theme.fontSans
                                font.pixelSize: Math.round(Math.max(11, 14 * ovItem.scaleFactor))
                                font.weight: Font.Bold
                            }
                        }

                        Rectangle {
                            visible: ovItem.isSel
                            anchors.fill: parent; anchors.margins: -3
                            color: "transparent"; border.width: 1.5; border.color: Theme.primary; radius: 3

                            Repeater {
                                model: [ { ax: -1, ay: -1 }, { ax: 1, ay: -1 }, { ax: -1, ay: 1 }, { ax: 1, ay: 1 } ]
                                Rectangle {
                                    width: 7; height: 7; radius: 2
                                    color: "#ffffff"; border.width: 1.5; border.color: Theme.primary
                                    x: modelData.ax < 0 ? -3.5 : parent.width - 3.5
                                    y: modelData.ay < 0 ? -3.5 : parent.height - 3.5
                                }
                            }
                        }

                        MouseArea {
                            anchors.fill: parent
                            enabled: !cutit.subjectSelectMode
                            cursorShape: Qt.SizeAllCursor
                            property real startMouseX: 0
                            property real startMouseY: 0
                            property real startPosX: 0
                            property real startPosY: 0

                            onPressed: function(mouse) {
                                cutit.selectElement(el.id)
                                var pt = mapToItem(canvasFrame, mouse.x, mouse.y)
                                startMouseX = pt.x; startMouseY = pt.y
                                startPosX = el.posX; startPosY = el.posY
                            }
                            onPositionChanged: function(mouse) {
                                if (!pressed) return
                                var pt = mapToItem(canvasFrame, mouse.x, mouse.y)
                                var nx = startPosX + ((pt.x - startMouseX) / canvasFrame.width) * 2.0
                                var ny = startPosY + ((pt.y - startMouseY) / canvasFrame.height) * 2.0
                                if (Math.abs(nx) < 0.03) { nx = 0.0; root.showCenterGuideX = true } else { root.showCenterGuideX = false }
                                if (Math.abs(ny) < 0.03) { ny = 0.0; root.showCenterGuideY = true } else { root.showCenterGuideY = false }
                                cutit.updateElementTransform(el.id, nx, ny, el.scaleX, el.scaleY, el.rotationDeg)
                            }
                            onReleased: { root.showCenterGuideX = false; root.showCenterGuideY = false }
                            onDoubleClicked: { if (el.type === "text") root.inlineEditId = el.id }
                        }
                    }
                }

                // Magnetic Center Snap Guides
                Rectangle { visible: root.showCenterGuideX; x: canvasFrame.width * 0.5; y: 0; width: 1; height: parent.height; color: Theme.primary }
                Rectangle { visible: root.showCenterGuideY; x: 0; y: canvasFrame.height * 0.5; width: parent.width; height: 1; color: Theme.primary }

                // Composition Guides
                Item {
                    visible: cutit.showGuides
                    anchors.fill: parent
                    Rectangle { visible: cutit.guideType === 0; x: parent.width / 3; y: 0; width: 1; height: parent.height; color: "#44ffffff" }
                    Rectangle { visible: cutit.guideType === 0; x: parent.width * 2 / 3; y: 0; width: 1; height: parent.height; color: "#44ffffff" }
                    Rectangle { visible: cutit.guideType === 0; x: 0; y: parent.height / 3; width: parent.width; height: 1; color: "#44ffffff" }
                    Rectangle { visible: cutit.guideType === 0; x: 0; y: parent.height * 2 / 3; width: parent.width; height: 1; color: "#44ffffff" }
                    Rectangle { visible: cutit.guideType === 1; anchors.fill: parent; anchors.margins: parent.width * 0.05; color: "transparent"; border.width: 1; border.color: "#55ffffff" }
                    Rectangle { visible: cutit.guideType === 2; anchors.centerIn: parent; width: 22; height: 1; color: "#77ffffff" }
                    Rectangle { visible: cutit.guideType === 2; anchors.centerIn: parent; width: 1; height: 22; color: "#77ffffff" }
                }

                // A/B Color Compare Curtain
                Item {
                    visible: cutit.abCompare
                    anchors.fill: parent
                    Rectangle { x: parent.width * cutit.abSplit - 1; y: 0; width: 1.5; height: parent.height; color: "#ffffff" }
                    Rectangle {
                        x: parent.width * cutit.abSplit - 13; anchors.verticalCenter: parent.verticalCenter
                        width: 26; height: 26; radius: 13
                        color: Theme.bgPanel; border.width: 1; border.color: Theme.borderStrong
                        Text { anchors.centerIn: parent; text: "A|B"; color: Theme.textPrimary; font.family: Theme.fontMono; font.pixelSize: 9; font.weight: Font.Bold }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.SplitHCursor
                            onPositionChanged: function(mouse) {
                                if (!pressed) return
                                cutit.abSplit = mapToItem(canvasFrame, mouse.x, mouse.y).x / canvasFrame.width
                            }
                        }
                    }
                }

                // AI 80-Class Subject Pick Overlay
                Item {
                    visible: cutit.subjectSelectMode
                    anchors.fill: parent

                    // Minimal floating pill with direct Cancel control
                    Rectangle {
                        anchors.top: parent.top; anchors.horizontalCenter: parent.horizontalCenter; anchors.topMargin: 10
                        height: 26; implicitWidth: pickRow.implicitWidth + 18; radius: 13
                        color: "#cc0a0d12"; border.width: 1; border.color: "#33ffffff"
                        RowLayout {
                            id: pickRow; anchors.centerIn: parent; spacing: 8
                            IconGlyph { name: "target"; size: 12; color: Theme.primary }
                            Text {
                                text: cutit.detectedSubjects.length > 0 ? (cutit.detectedSubjects.length + " detected") : "Draw box"
                                color: "#ffffff"; font.pixelSize: 11
                            }
                            Text {
                                text: "Cancel"
                                color: Theme.primarySoftText; font.pixelSize: 11; font.weight: Font.Medium
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.subjectSelectMode = false }
                            }
                        }
                    }

                    Repeater {
                        model: cutit.detectedSubjects
                        Rectangle {
                            x: modelData.x * canvasFrame.width
                            y: modelData.y * canvasFrame.height
                            width: Math.max(24, modelData.width * canvasFrame.width)
                            height: Math.max(24, modelData.height * canvasFrame.height)
                            radius: 5
                            color: detMa.containsMouse ? "#3816a8f5" : "#1816a8f5"
                            border.width: detMa.containsMouse ? 2 : 1.5
                            border.color: detMa.containsMouse ? "#38bdf8" : "#16a8f5"

                            Rectangle {
                                anchors.left: parent.left; anchors.bottom: parent.top; anchors.bottomMargin: 3
                                height: 18; implicitWidth: detTxt.implicitWidth + 10; radius: 4
                                color: "#e616a8f5"
                                Text {
                                    id: detTxt; anchors.centerIn: parent
                                    text: modelData.label + " " + Math.round(modelData.confidence * 100) + "%"
                                    color: "#ffffff"; font.pixelSize: 10; font.weight: Font.DemiBold
                                }
                            }
                            MouseArea {
                                id: detMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                onClicked: cutit.selectDetectedSubject(modelData.index)
                            }
                        }
                    }

                    Rectangle {
                        visible: root.drawingBox
                        x: Math.min(root.boxStartU, root.boxCurU) * canvasFrame.width
                        y: Math.min(root.boxStartV, root.boxCurV) * canvasFrame.height
                        width: Math.abs(root.boxCurU - root.boxStartU) * canvasFrame.width
                        height: Math.abs(root.boxCurV - root.boxStartV) * canvasFrame.height
                        color: "#2816a8f5"; border.width: 1.5; border.color: "#38bdf8"; radius: 4
                    }
                }

                // Live Tracked Subject Lock Box
                Rectangle {
                    visible: !cutit.subjectSelectMode && cutit.subjectShowBox && cutit.subjectBoxRect.visible === true
                    x: (cutit.subjectBoxRect.x || 0) * canvasFrame.width
                    y: (cutit.subjectBoxRect.y || 0) * canvasFrame.height
                    width: Math.max(20, (cutit.subjectBoxRect.width || 0) * canvasFrame.width)
                    height: Math.max(20, (cutit.subjectBoxRect.height || 0) * canvasFrame.height)
                    color: "#1422c55e"; border.width: 1.5; border.color: Theme.constructive; radius: 4

                    Rectangle {
                        visible: cutit.subjectLabel.length > 0
                        anchors.left: parent.left; anchors.bottom: parent.top; anchors.bottomMargin: 3
                        height: 17; implicitWidth: trkLbl.implicitWidth + 10; radius: 4
                        color: "#dd16a34a"
                        Text { id: trkLbl; anchors.centerIn: parent; text: cutit.subjectLabel; color: "#ffffff"; font.pixelSize: 10; font.weight: Font.Medium }
                    }
                }

                // Clean Unstamped 360° Minimap
                Rectangle {
                    visible: cutit.activeBaseIsPano360 && cutit.showMinimap && canvasFrame.width > 420
                    anchors.right: parent.right; anchors.bottom: parent.bottom; anchors.margins: 10
                    width: 128; height: 64; radius: 5
                    color: "#cc0a0c10"; border.width: 1; border.color: "#44ffffff"; clip: true

                    CutitViewportItem {
                        anchors.fill: parent; anchors.margins: 1
                        controller: cutit; minimapOnly: true; frameGeneration: cutit.frameGeneration
                    }
                }

                // Transient Orbit Readout (visible ONLY while actively dragging 360° camera)
                Rectangle {
                    visible: cutit.activeBaseIsPano360 && orbitArea.pressed && !cutit.subjectSelectMode
                    anchors.top: parent.top; anchors.horizontalCenter: parent.horizontalCenter; anchors.topMargin: 10
                    height: 22; implicitWidth: orbTxt.implicitWidth + 14; radius: 11
                    color: "#bb0a0c10"
                    Text {
                        id: orbTxt; anchors.centerIn: parent
                        readonly property var bp: cutit.activeBaseProps
                        text: (bp.yaw !== undefined ? bp.yaw.toFixed(0) : "0") + "°  " + (bp.pitch !== undefined ? bp.pitch.toFixed(0) : "0") + "°  " + (bp.fov !== undefined ? bp.fov.toFixed(0) : "86") + "°"
                        color: "#ffffff"; font.family: Theme.fontMono; font.pixelSize: 10
                    }
                }
            }
        }

        // Restrained 3-Column Preview Toolbar
        Rectangle {
            Layout.fillWidth: true
            height: 36
            color: Theme.bgPanel

            Rectangle { anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10; anchors.rightMargin: 10
                spacing: 6

                // Editable Timecode
                RowLayout {
                    Layout.preferredWidth: 180
                    spacing: 4
                    Rectangle {
                        height: 22; implicitWidth: tcInput.implicitWidth + 10; radius: 4
                        color: tcInput.activeFocus ? Theme.bgInput : "transparent"
                        border.width: tcInput.activeFocus ? 1 : 0; border.color: Theme.primary
                        TextInput {
                            id: tcInput; anchors.centerIn: parent
                            text: cutit.playheadTimecode
                            color: Theme.textPrimary
                            font.family: Theme.fontMono; font.pixelSize: 11; font.weight: Font.Medium
                            selectByMouse: true
                            onEditingFinished: { cutit.seekToTimecode(text); focus = false }
                        }
                    }
                    Text { text: "/ " + cutit.totalTimecode; color: Theme.textMuted; font.family: Theme.fontMono; font.pixelSize: 11 }
                }

                // Center Transport
                Item { Layout.fillWidth: true }
                RowLayout {
                    spacing: 4
                    IconButton { icon: "stepBack"; tooltip: "Previous Frame"; onClicked: cutit.stepFrames(-1) }
                    Rectangle {
                        width: 28; height: 28; radius: 14
                        color: playMa.containsMouse ? Theme.primary : Theme.bgAccent
                        IconGlyph {
                            anchors.centerIn: parent
                            name: cutit.isPlaying ? "pause" : "play"
                            size: 13
                            color: playMa.containsMouse ? "#ffffff" : Theme.textPrimary
                        }
                        MouseArea { id: playMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: cutit.togglePlay() }
                    }
                    IconButton { icon: "stepForward"; tooltip: "Next Frame"; onClicked: cutit.stepFrames(1) }
                }
                Item { Layout.fillWidth: true }

                // Right Controls
                RowLayout {
                    Layout.preferredWidth: 180
                    spacing: 3
                    Item { Layout.fillWidth: true }

                    IconButton {
                        icon: "grid"; tooltip: "Guides"; active: cutit.showGuides
                        onClicked: {
                            if (!cutit.showGuides) { cutit.showGuides = true; cutit.guideType = 0 }
                            else if (cutit.guideType < 2) { cutit.guideType = cutit.guideType + 1 }
                            else { cutit.showGuides = false }
                        }
                    }
                    IconButton { label: "A|B"; tooltip: "Compare"; active: cutit.abCompare; onClicked: cutit.abCompare = !cutit.abCompare }
                    IconButton { visible: cutit.activeBaseIsPano360; icon: "pano360"; tooltip: "Minimap"; active: cutit.showMinimap; onClicked: cutit.showMinimap = !cutit.showMinimap }
                    IconButton {
                        label: Math.abs(cutit.previewZoom - 1.0) < 0.05 ? "Fit" : (Math.round(cutit.previewZoom * 100) + "%")
                        tooltip: "Zoom"
                        onClicked: cutit.previewZoom = (cutit.previewZoom < 1.2 ? 1.5 : (cutit.previewZoom < 1.8 ? 0.7 : 1.0))
                    }
                    IconButton { icon: "fullscreen"; tooltip: "Fullscreen"; onClicked: root.requestToggleFullscreen() }
                }
            }
        }
    }
}
