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

    signal requestOpenBezierGraph()

    readonly property real pxPerSec: 64.0 * cutit.zoomLevel
    readonly property real labelColW: 132
    readonly property real timelineContentW: Math.max(trackScroll.width, (cutit.totalDurationSecs + 8.0) * pxPerSec)

    function trackHeightFor(type) {
        if (type === "video") return 58
        if (type === "audio") return 46
        return 28
    }

    function trackColorFor(type) {
        if (type === "text") return Theme.trackText
        if (type === "audio") return Theme.trackAudio
        if (type === "graphic") return Theme.trackGraphic
        if (type === "effect") return Theme.trackEffect
        return Theme.trackVideo
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Restrained 38px Timeline Toolbar
        Rectangle {
            Layout.fillWidth: true
            height: 38
            color: "transparent"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 8; anchors.rightMargin: 8
                spacing: 3

                IconButton { icon: "split";       tooltip: "Split (S)";        onClicked: cutit.splitAtPlayhead() }
                IconButton { icon: "stepBack";    tooltip: "Trim Left (Q)";    onClicked: cutit.splitLeft() }
                IconButton { icon: "stepForward"; tooltip: "Trim Right (W)";   onClicked: cutit.splitRight() }
                IconButton { icon: "audio";       tooltip: "Extract Audio";    onClicked: cutit.separateOrRecoverAudio() }
                IconButton { icon: "duplicate";   tooltip: "Duplicate (⌘D)";   onClicked: cutit.duplicateSelected() }
                IconButton { icon: "trash";       tooltip: "Delete (⌫)";       destructiveHover: true; onClicked: cutit.deleteSelected() }

                Rectangle { width: 1; height: 14; color: Theme.border; Layout.leftMargin: 3; Layout.rightMargin: 3 }

                IconButton { icon: "bookmark"; tooltip: "Bookmark (M)"; onClicked: cutit.toggleBookmarkAtPlayhead() }
                IconButton { icon: "curve";    tooltip: "Easing";       onClicked: root.requestOpenBezierGraph() }

                Item {
                    id: addTrkAnchor
                    width: 26; height: 26
                    IconButton { icon: "plus"; tooltip: "Add Track"; onClicked: addTrackMenu.open() }
                    Menu {
                        id: addTrackMenu
                        y: addTrkAnchor.height + 4
                        MenuItem { text: "Video";    onTriggered: cutit.addTrack("video") }
                        MenuItem { text: "Text";     onTriggered: cutit.addTrack("text") }
                        MenuItem { text: "Stickers"; onTriggered: cutit.addTrack("graphic") }
                        MenuItem { text: "Effects";  onTriggered: cutit.addTrack("effect") }
                        MenuItem { text: "Audio";    onTriggered: cutit.addTrack("audio") }
                    }
                }

                Item { Layout.fillWidth: true }

                // Scene Switcher
                Rectangle {
                    id: sceneBtn
                    height: 24; implicitWidth: scRow.implicitWidth + 14; radius: Theme.radiusSm
                    color: scMa.containsMouse ? Theme.bgAccent : "transparent"
                    RowLayout {
                        id: scRow; anchors.centerIn: parent; spacing: 5
                        IconGlyph { name: "layers"; size: 12; color: Theme.textSecondary }
                        Text { text: cutit.activeSceneName; color: Theme.textPrimary; font.pixelSize: 11; font.weight: Font.Medium }
                        IconGlyph { name: "chevronDown"; size: 10; color: Theme.textMuted }
                    }
                    MouseArea { id: scMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: sceneMenu.open() }
                    Menu {
                        id: sceneMenu
                        y: sceneBtn.height + 4; width: 170
                        Repeater {
                            model: cutit.scenes
                            MenuItem { text: (modelData.active ? "● " : "   ") + modelData.name; onTriggered: cutit.switchScene(index) }
                        }
                        MenuSeparator {}
                        MenuItem { text: "New Scene"; onTriggered: cutit.addScene("") }
                    }
                }

                Item { Layout.fillWidth: true }

                IconButton { icon: "magnet"; tooltip: "Snap (N)"; active: cutit.snappingEnabled; onClicked: cutit.snappingEnabled = !cutit.snappingEnabled }
                IconButton { label: "Ripple"; active: cutit.rippleEditingEnabled; onClicked: cutit.rippleEditingEnabled = !cutit.rippleEditingEnabled }
                IconButton { icon: "undo"; tooltip: "Undo (⌘Z)"; enabledState: cutit.canUndo; onClicked: cutit.undo() }
                IconButton { icon: "redo"; tooltip: "Redo (⌘⇧Z)"; enabledState: cutit.canRedo; onClicked: cutit.redo() }

                Rectangle { width: 1; height: 14; color: Theme.border; Layout.leftMargin: 3; Layout.rightMargin: 3 }

                IconButton { icon: "minus"; iconSize: 11; onClicked: cutit.zoomLevel = cutit.zoomLevel / 1.25 }
                Slider {
                    id: zoomSlider
                    Layout.preferredWidth: 78; implicitHeight: 16
                    from: 0.25; to: 5.0; value: cutit.zoomLevel
                    onMoved: cutit.zoomLevel = value
                    background: Rectangle {
                        x: zoomSlider.leftPadding; y: zoomSlider.topPadding + zoomSlider.availableHeight / 2 - 1.5
                        width: zoomSlider.availableWidth; height: 3; radius: 1.5; color: Theme.bgMuted
                        Rectangle { width: zoomSlider.visualPosition * parent.width; height: parent.height; radius: 1.5; color: Theme.primary }
                    }
                    handle: Rectangle {
                        x: zoomSlider.leftPadding + zoomSlider.visualPosition * (zoomSlider.availableWidth - width)
                        y: zoomSlider.topPadding + zoomSlider.availableHeight / 2 - height / 2
                        width: 10; height: 10; radius: 5; color: Theme.textPrimary
                    }
                }
                IconButton { icon: "plus"; iconSize: 11; onClicked: cutit.zoomLevel = cutit.zoomLevel * 1.25 }
            }

            Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border }
        }

        // Synchronized Track Headers + Scrollable Ruler & Tracks
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Left Track Labels
            Rectangle {
                Layout.preferredWidth: root.labelColW
                Layout.fillHeight: true
                color: Theme.bgElevated

                ColumnLayout {
                    anchors.fill: parent
                    spacing: 0

                    // Clean silent corner aligned with ruler + bookmarks
                    Rectangle {
                        Layout.fillWidth: true; height: 36; color: Theme.bgElevated
                        Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border }
                    }

                    Flickable {
                        Layout.fillWidth: true; Layout.fillHeight: true
                        contentHeight: labelCol.implicitHeight + 12
                        contentY: trackScroll.contentY
                        interactive: false; clip: true

                        Column {
                            id: labelCol
                            width: parent.width; topPadding: 6; spacing: 4

                            Repeater {
                                model: cutit.tracks
                                Rectangle {
                                    width: labelCol.width
                                    height: root.trackHeightFor(modelData.type)
                                    color: "transparent"

                                    Rectangle {
                                        width: 2.5; height: parent.height - 8; radius: 1.5
                                        x: 5; anchors.verticalCenter: parent.verticalCenter
                                        color: modelData.isMain ? Theme.primary : root.trackColorFor(modelData.type)
                                    }

                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 13; anchors.rightMargin: 6; spacing: 2

                                        Text {
                                            text: modelData.name
                                            color: modelData.hidden ? Theme.textMuted : (modelData.isMain ? Theme.textPrimary : Theme.textSecondary)
                                            font.pixelSize: 11
                                            font.weight: modelData.isMain ? Font.Medium : Font.Normal
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                        }

                                        Rectangle {
                                            width: 18; height: 18; radius: 4
                                            color: modelData.hidden ? Theme.bgAccent : "transparent"
                                            IconGlyph { anchors.centerIn: parent; name: "eye"; size: 11; color: modelData.hidden ? Theme.destructive : Theme.textMuted }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.toggleTrackHidden(modelData.id) }
                                        }
                                        Rectangle {
                                            width: 18; height: 18; radius: 4
                                            color: modelData.locked ? Theme.bgAccent : "transparent"
                                            IconGlyph { anchors.centerIn: parent; name: "lock"; size: 10; color: modelData.locked ? Theme.caution : Theme.textMuted }
                                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.toggleTrackLock(modelData.id) }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                Rectangle { anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 1; color: Theme.border }
            }

            // Right Timeline Canvas
            Item {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true

                Flickable {
                    id: trackScroll
                    anchors.fill: parent
                    contentWidth: root.timelineContentW
                    contentHeight: tracksCol.implicitHeight + 54
                    boundsBehavior: Flickable.StopAtBounds
                    clip: true

                    // Sticky Ruler + Bookmarks
                    Item {
                        x: 0; y: trackScroll.contentY
                        width: root.timelineContentW; height: 36; z: 20

                        Rectangle { anchors.fill: parent; color: Theme.bgElevated }

                        Canvas {
                            x: 0; y: 0; width: parent.width; height: 22
                            property real pps: root.pxPerSec
                            property bool dark: Theme.isDark
                            onPpsChanged: requestPaint()
                            onDarkChanged: requestPaint()
                            onWidthChanged: requestPaint()
                            onPaint: {
                                var ctx = getContext("2d")
                                ctx.clearRect(0, 0, width, height)
                                var step = 1.0
                                if (pps < 24) step = 5.0
                                else if (pps < 48) step = 2.0
                                else if (pps > 160) step = 0.5
                                var maxS = Math.ceil(width / pps)
                                ctx.strokeStyle = Theme.borderStrong.toString()
                                ctx.fillStyle = Theme.textMuted.toString()
                                ctx.font = "9px monospace"
                                for (var s = 0; s <= maxS; s += step) {
                                    var px = Math.round(s * pps) + 0.5
                                    ctx.beginPath(); ctx.moveTo(px, 13); ctx.lineTo(px, 22); ctx.stroke()
                                    var m = Math.floor(s / 60)
                                    var sec = s % 60
                                    var lbl = (m < 10 ? "0" : "") + m + ":" + (sec < 10 ? "0" : "") + (step < 1 ? sec.toFixed(1) : Math.floor(sec))
                                    ctx.fillText(lbl, px + 3, 10)
                                }
                            }
                        }

                        // Bookmarks Strip
                        Rectangle {
                            x: 0; y: 22; width: parent.width; height: 14; color: Theme.bgInput
                            Repeater {
                                model: cutit.bookmarks
                                Rectangle {
                                    x: modelData * root.pxPerSec - 3.5; y: 2; width: 7; height: 9; radius: 2
                                    color: Theme.bookmarkBlue
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: cutit.playheadSecs = modelData
                                        onDoubleClicked: cutit.removeBookmark(modelData)
                                    }
                                }
                            }
                        }

                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            onPressed: function(mouse) { cutit.setPlaying(false); cutit.playheadSecs = Math.max(0, mouse.x / root.pxPerSec) }
                            onPositionChanged: function(mouse) { if (pressed) cutit.playheadSecs = Math.max(0, mouse.x / root.pxPerSec) }
                        }

                        Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border }
                    }

                    // Track Lanes
                    Column {
                        id: tracksCol
                        x: 0; y: 42
                        width: root.timelineContentW
                        spacing: 4

                        Repeater {
                            model: cutit.tracks
                            Rectangle {
                                id: trackRow
                                readonly property var trackData: modelData
                                width: tracksCol.width
                                height: root.trackHeightFor(trackData.type)
                                color: trackData.isMain
                                       ? (Theme.isDark ? "#13161d" : "#eef2f6")
                                       : (Theme.isDark ? "#101013" : "#f7f8fa")

                                Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border; opacity: 0.45 }

                                Repeater {
                                    model: trackData.elements
                                    Rectangle {
                                        id: clipRect
                                        readonly property var el: modelData
                                        readonly property bool isSel: el.id === cutit.selectedElementId
                                        x: el.startSecs * root.pxPerSec
                                        y: 2
                                        width: Math.max(24, el.durationSecs * root.pxPerSec)
                                        height: trackRow.height - 4
                                        radius: 6
                                        color: root.trackColorFor(trackData.type)
                                        border.width: isSel ? 1.5 : 1
                                        border.color: isSel ? "#ffffff" : (el.isPano360 ? Theme.primarySoftBorder : Theme.borderStrong)
                                        opacity: (el.hidden || trackData.hidden) ? 0.45 : 1.0
                                        clip: true

                                        // Video Filmstrip
                                        Row {
                                            visible: trackData.type === "video" && el.hasThumbnail
                                            anchors.fill: parent; spacing: 0
                                            Repeater {
                                                model: Math.max(1, Math.min(20, Math.ceil(clipRect.width / 82)))
                                                Image { width: 82; height: clipRect.height; source: el.thumbUrl; fillMode: Image.PreserveAspectCrop; asynchronous: true; opacity: 0.85 }
                                            }
                                        }

                                        // Audio Waveform (cleanly below header)
                                        WaveformItem {
                                            visible: trackData.type === "audio"
                                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom
                                            anchors.topMargin: 16; anchors.leftMargin: 3; anchors.rightMargin: 3; anchors.bottomMargin: 3
                                            peaks: el.waveformPeaks; barColor: "#e9d5ff"; lineMode: false
                                        }

                                        // 360° Motion Curve
                                        WaveformItem {
                                            visible: el.isPano360 && (cutit.followCurvePoints.length > 2 || el.imuCurve.length > 2)
                                            anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; anchors.margins: 4
                                            height: 22
                                            peaks: cutit.followCurvePoints.length > 2 ? cutit.followCurvePoints : el.imuCurve
                                            barColor: "#cc38bdf8"; lineMode: true
                                        }

                                        // Scrim for legibility on video & audio clips
                                        Rectangle {
                                            visible: trackData.type === "video" || trackData.type === "audio"
                                            anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                                            height: trackData.type === "audio" ? 17 : 22
                                            gradient: Gradient {
                                                GradientStop { position: 0.0; color: trackData.type === "audio" ? "#44000000" : "#aa000000" }
                                                GradientStop { position: 1.0; color: "#00000000" }
                                            }
                                        }

                                        RowLayout {
                                            anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                                            anchors.leftMargin: 7; anchors.rightMargin: 7
                                            anchors.topMargin: (trackData.type === "video" || trackData.type === "audio") ? 3 : (parent.height - 16) * 0.5
                                            spacing: 5

                                            Rectangle {
                                                visible: el.isPano360
                                                height: 14; implicitWidth: 26; radius: 3; color: "#cc0284c7"
                                                Text { anchors.centerIn: parent; text: "360°"; color: "#ffffff"; font.family: Theme.fontMono; font.pixelSize: 8; font.weight: Font.Bold }
                                            }
                                            Text {
                                                text: el.type === "text" ? el.textContent : el.name
                                                color: "#ffffff"; font.family: Theme.fontSans; font.pixelSize: 10; font.weight: Font.Medium
                                                elide: Text.ElideRight; Layout.fillWidth: true
                                            }
                                        }

                                        // Keyframe Diamonds
                                        Repeater {
                                            model: el.keyframes || []
                                            Rectangle {
                                                x: modelData.timeSecs * root.pxPerSec - 4; y: clipRect.height - 12
                                                width: 8; height: 8; rotation: 45
                                                color: cutit.selectedKeyframeIndex === modelData.index ? Theme.caution : Theme.primary
                                                border.width: 1; border.color: "#ffffff"
                                                MouseArea {
                                                    anchors.fill: parent; anchors.margins: -3; cursorShape: Qt.PointingHandCursor
                                                    onClicked: { cutit.selectElement(el.id); cutit.selectedKeyframeIndex = modelData.index }
                                                }
                                            }
                                        }

                                        // Drag & Context Menu
                                        MouseArea {
                                            anchors.fill: parent; anchors.leftMargin: 7; anchors.rightMargin: 7
                                            acceptedButtons: Qt.LeftButton | Qt.RightButton
                                            cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
                                            property real pressGlobalX: 0
                                            property real origStart: 0

                                            onPressed: function(mouse) {
                                                cutit.selectElement(el.id)
                                                if (mouse.button === Qt.RightButton) { clipMenu.open(); return }
                                                pressGlobalX = mapToItem(tracksCol, mouse.x, mouse.y).x
                                                origStart = el.startSecs
                                            }
                                            onPositionChanged: function(mouse) {
                                                if (!(mouse.buttons & Qt.LeftButton) || trackData.locked) return
                                                var curX = mapToItem(tracksCol, mouse.x, mouse.y).x
                                                if (Math.abs(curX - pressGlobalX) > 2) {
                                                    cutit.moveElement(el.id, trackData.id, Math.max(0, origStart + (curX - pressGlobalX) / root.pxPerSec), false)
                                                }
                                            }
                                            onReleased: cutit.clearSnapIndicator()
                                        }

                                        // Trim Handles
                                        Rectangle {
                                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 7
                                            color: leftTrimMa.containsMouse || leftTrimMa.pressed ? "#ccffffff" : "transparent"
                                            MouseArea {
                                                id: leftTrimMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.SizeHorCursor
                                                onPositionChanged: function(mouse) {
                                                    if (!pressed || trackData.locked) return
                                                    cutit.trimElement(el.id, true, Math.max(0, mapToItem(tracksCol, mouse.x, mouse.y).x / root.pxPerSec))
                                                }
                                            }
                                        }
                                        Rectangle {
                                            anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 7
                                            color: rightTrimMa.containsMouse || rightTrimMa.pressed ? "#ccffffff" : "transparent"
                                            MouseArea {
                                                id: rightTrimMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.SizeHorCursor
                                                onPositionChanged: function(mouse) {
                                                    if (!pressed || trackData.locked) return
                                                    cutit.trimElement(el.id, false, Math.max(0.2, mapToItem(tracksCol, mouse.x, mouse.y).x / root.pxPerSec))
                                                }
                                            }
                                        }

                                        Menu {
                                            id: clipMenu
                                            MenuItem { text: "Split"; onTriggered: cutit.splitAtPlayhead() }
                                            MenuItem { text: "Duplicate"; onTriggered: cutit.duplicateSelected() }
                                            MenuItem { text: "Copy"; onTriggered: cutit.copySelected() }
                                            MenuItem { visible: el.type === "video"; text: el.audioSeparated ? "Recover Audio" : "Extract Audio"; onTriggered: cutit.separateOrRecoverAudio() }
                                            MenuItem { visible: el.type === "video"; text: "Freeze Frame"; onTriggered: cutit.freezeFrameAtPlayhead() }
                                            MenuSeparator {}
                                            MenuItem { text: el.muted ? "Unmute" : "Mute"; onTriggered: cutit.toggleElementMute(el.id) }
                                            MenuItem { text: el.hidden ? "Show" : "Hide"; onTriggered: cutit.toggleElementHidden(el.id) }
                                            MenuSeparator {}
                                            MenuItem { text: "Delete"; onTriggered: cutit.deleteSelected() }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Snap Guide
                    Rectangle {
                        visible: cutit.snapIndicatorSecs >= 0
                        x: cutit.snapIndicatorSecs * root.pxPerSec
                        y: trackScroll.contentY
                        width: 1.5; height: trackScroll.height
                        color: Theme.caution; z: 25
                    }

                    // Playhead
                    Item {
                        x: cutit.playheadSecs * root.pxPerSec
                        y: trackScroll.contentY
                        width: 1; height: trackScroll.height; z: 30

                        Rectangle { x: -0.75; y: 0; width: 1.5; height: parent.height; color: Theme.isDark ? "#ffffff" : Theme.primary }
                        Rectangle {
                            x: -5.5; y: 0; width: 11; height: 13; radius: 3
                            color: Theme.primary; border.width: 1; border.color: "#ffffff"
                            MouseArea {
                                anchors.fill: parent; anchors.margins: -4; cursorShape: Qt.SplitHCursor
                                onPressed: cutit.setPlaying(false)
                                onPositionChanged: function(mouse) {
                                    if (!pressed) return
                                    cutit.playheadSecs = Math.max(0, mapToItem(tracksCol, mouse.x, mouse.y).x / root.pxPerSec)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
