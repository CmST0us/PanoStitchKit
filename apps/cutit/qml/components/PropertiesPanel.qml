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

    property string activeTab: "reframe"
    signal requestOpenBezierGraph()

    readonly property var sel: cutit.selectedElement
    readonly property string selType: cutit.hasSelection ? (sel.type || "") : ""
    readonly property bool selIsPano: cutit.hasSelection && sel.isPano360 === true

    readonly property var availableTabs: {
        if (!cutit.hasSelection) return []
        if (selIsPano) {
            return [
                { id: "reframe",   icon: "pano360",   label: "360° Reframe" },
                { id: "stitch",    icon: "sliders",   label: "Stitch" },
                { id: "color",     icon: "effects",   label: "Color" },
                { id: "transform", icon: "transform", label: "Transform" },
                { id: "blending",  icon: "blend",     label: "Blending" },
                { id: "masks",     icon: "mask",      label: "Mask" },
                { id: "speed",     icon: "speed",     label: "Speed" },
                { id: "audio",     icon: "audio",     label: "Audio" }
            ]
        }
        if (selType === "video") {
            return [
                { id: "transform", icon: "transform", label: "Transform" },
                { id: "color",     icon: "effects",   label: "Color" },
                { id: "blending",  icon: "blend",     label: "Blending" },
                { id: "masks",     icon: "mask",      label: "Mask" },
                { id: "speed",     icon: "speed",     label: "Speed" },
                { id: "audio",     icon: "audio",     label: "Audio" }
            ]
        }
        if (selType === "image") {
            return [
                { id: "transform", icon: "transform", label: "Transform" },
                { id: "color",     icon: "effects",   label: "Color" },
                { id: "blending",  icon: "blend",     label: "Blending" },
                { id: "masks",     icon: "mask",      label: "Mask" }
            ]
        }
        if (selType === "text") {
            return [
                { id: "text",      icon: "text",      label: "Text" },
                { id: "transform", icon: "transform", label: "Transform" },
                { id: "blending",  icon: "blend",     label: "Blending" }
            ]
        }
        if (selType === "graphic") {
            return [
                { id: "graphic",   icon: "stickers",  label: "Style" },
                { id: "transform", icon: "transform", label: "Transform" },
                { id: "blending",  icon: "blend",     label: "Blending" }
            ]
        }
        if (selType === "audio") {
            return [
                { id: "audio",     icon: "audio",     label: "Audio" },
                { id: "speed",     icon: "speed",     label: "Speed" }
            ]
        }
        return [ { id: "color", icon: "effects", label: "Effect" } ]
    }

    onAvailableTabsChanged: {
        if (availableTabs.length === 0) return
        for (var i = 0; i < availableTabs.length; ++i) {
            if (availableTabs[i].id === activeTab) return
        }
        activeTab = availableTabs[0].id
    }

    // Quiet Apple-style Empty State
    Text {
        visible: !cutit.hasSelection
        anchors.centerIn: parent
        text: "Nothing selected"
        color: Theme.textMuted
        font.family: Theme.fontSans
        font.pixelSize: 12
    }

    RowLayout {
        visible: cutit.hasSelection
        anchors.fill: parent
        spacing: 0

        // 40px Linear-style Icon Rail
        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: 40
            color: Theme.bgElevated

            ColumnLayout {
                anchors.fill: parent
                anchors.topMargin: 6; anchors.bottomMargin: 6
                spacing: 4

                Repeater {
                    model: root.availableTabs
                    Item {
                        readonly property bool isAct: root.activeTab === modelData.id
                        Layout.fillWidth: true
                        height: 32

                        Rectangle {
                            visible: isAct
                            anchors.left: parent.left; anchors.verticalCenter: parent.verticalCenter
                            width: 2; height: 16; radius: 1; color: Theme.primary
                        }

                        Rectangle {
                            anchors.centerIn: parent
                            width: 28; height: 28; radius: Theme.radiusSm
                            color: isAct ? Theme.primarySoft : (ptMa.containsMouse ? Theme.bgAccent : "transparent")
                            IconGlyph {
                                anchors.centerIn: parent
                                name: modelData.icon; size: 14
                                color: isAct ? Theme.primarySoftText : Theme.textSecondary
                            }
                        }

                        MouseArea {
                            id: ptMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                            onClicked: root.activeTab = modelData.id
                        }

                        ToolTip.visible: ptMa.containsMouse
                        ToolTip.text: modelData.label
                        ToolTip.delay: 380
                    }
                }
                Item { Layout.fillHeight: true }
            }

            Rectangle { anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 1; color: Theme.border }
        }

        // Scrollable Hairline-Separated Inspector
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Clean Single-Line Tab Title Header
            Rectangle {
                Layout.fillWidth: true
                height: 36
                color: "transparent"

                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left; anchors.leftMargin: 12
                    anchors.right: parent.right; anchors.rightMargin: 12
                    text: {
                        for (var i = 0; i < root.availableTabs.length; ++i) {
                            if (root.availableTabs[i].id === root.activeTab) return root.availableTabs[i].label
                        }
                        return ""
                    }
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                }

                Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border }
            }

            ScrollView {
                Layout.fillWidth: true
                Layout.fillHeight: true
                contentWidth: availableWidth
                clip: true

                ColumnLayout {
                    width: parent.width - 24
                    x: 12; y: 12
                    spacing: 14

                    // ==================== 360° REFRAME ====================
                    ColumnLayout {
                        visible: root.activeTab === "reframe" && root.selIsPano
                        Layout.fillWidth: true
                        spacing: 12

                        Rectangle {
                            Layout.fillWidth: true; height: 28; radius: Theme.radiusMd
                            color: Theme.bgInput; border.width: 1; border.color: Theme.border
                            OptionGroup {
                                anchors.fill: parent; anchors.margins: 2
                                segmented: true; itemHeight: 24
                                options: ["Keyframe", "Follow", "Track"]
                                currentValue: cutit.reframeTrackMode
                                onSelected: function(v) { cutit.reframeTrackMode = v }
                            }
                        }

                        // Movement Follow
                        SectionBlock {
                            visible: cutit.reframeTrackMode === 1
                            title: "Movement"
                            topDivider: false

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Text {
                                    text: cutit.velocityStatus === 1 ? (Math.round(cutit.velocityProgress * 100) + "%") : (cutit.velocityStatus === 2 ? "Locked" : "IMU")
                                    color: cutit.velocityStatus === 2 ? Theme.constructive : Theme.textSecondary
                                    font.family: Theme.fontMono; font.pixelSize: 10; Layout.fillWidth: true
                                }
                                Rectangle {
                                    height: 24; implicitWidth: 62; radius: Theme.radiusSm; color: Theme.bgInput; border.width: 1; border.color: Theme.border
                                    Text { anchors.centerIn: parent; text: "Analyze"; color: Theme.textPrimary; font.pixelSize: 10 }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.startVelocityAnalysis() }
                                }
                            }
                            SliderField { label: "Smoothness"; value: cutit.imuSmoothness * 100; from: 0; to: 100; defaultValue: 65; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.imuSmoothness = v / 100.0 } }
                            SliderField { label: "Yaw Offset"; value: cutit.imuOffsetYaw; from: -180; to: 180; defaultValue: 0; decimals: 1; suffix: "°"; onEdited: function(v) { cutit.imuOffsetYaw = v } }
                            ToggleRow { label: "Follow Pitch"; checked: cutit.imuFollowPitch; onToggled: function(v) { cutit.imuFollowPitch = v } }
                            ToggleRow { label: "Reverse"; checked: cutit.imuReverse; onToggled: function(v) { cutit.imuReverse = v } }
                            Rectangle {
                                Layout.fillWidth: true; height: 28; radius: Theme.radiusSm
                                color: Theme.bgInput; border.width: 1; border.color: Theme.border
                                Text { anchors.centerIn: parent; text: "Bake Keyframes"; color: Theme.textPrimary; font.pixelSize: 11 }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.bakeImuKeyframes() }
                            }
                        }

                        // Subject Track
                        SectionBlock {
                            visible: cutit.reframeTrackMode === 2
                            title: "Subject"
                            topDivider: false

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Rectangle {
                                    Layout.fillWidth: true; height: 28; radius: Theme.radiusSm
                                    color: cutit.subjectSelectMode ? Theme.destructive : Theme.primary
                                    Text {
                                        anchors.centerIn: parent
                                        text: cutit.subjectSelectMode ? "Cancel" : "Select Subject"
                                        color: "#ffffff"; font.pixelSize: 11; font.weight: Font.Medium
                                    }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.subjectSelectMode = !cutit.subjectSelectMode }
                                }
                                IconButton { visible: cutit.hasSubjectTrack; icon: "trash"; tooltip: "Clear"; destructiveHover: true; onClicked: cutit.clearSubjectTrack() }
                            }

                            ColumnLayout {
                                visible: cutit.subjectStatus > 0
                                Layout.fillWidth: true; spacing: 4
                                Text {
                                    text: cutit.subjectStatus === 1
                                          ? (Math.round(cutit.subjectProgress * 100) + "%")
                                          : ((cutit.subjectLabel.length > 0 ? cutit.subjectLabel : "Locked") + " · " + Math.round(cutit.subjectLockRatio * 100) + "%")
                                    color: cutit.subjectStatus === 2 ? Theme.constructive : Theme.primarySoftText
                                    font.family: Theme.fontMono; font.pixelSize: 10
                                }
                                Rectangle {
                                    visible: cutit.subjectStatus === 1
                                    Layout.fillWidth: true; height: 3; radius: 1.5; color: Theme.bgMuted
                                    Rectangle { width: parent.width * cutit.subjectProgress; height: parent.height; radius: 1.5; color: Theme.primary }
                                }
                            }

                            OptionGroup {
                                options: ["Center", "Left 1/3", "Right 1/3"]
                                currentValue: cutit.subjectFramingMode
                                onSelected: function(v) { cutit.subjectFramingMode = v }
                            }
                            SliderField { label: "Smoothness"; value: cutit.subjectSmoothness * 100; from: 0; to: 100; defaultValue: 62; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.subjectSmoothness = v / 100.0 } }
                            ToggleRow { label: "Follow Pitch"; checked: cutit.subjectFollowPitch; onToggled: function(v) { cutit.subjectFollowPitch = v } }
                            ToggleRow { label: "Auto Zoom"; checked: cutit.subjectAutoZoom; onToggled: function(v) { cutit.subjectAutoZoom = v } }
                            ToggleRow { label: "Show Box"; checked: cutit.subjectShowBox; onToggled: function(v) { cutit.subjectShowBox = v } }
                            Rectangle {
                                visible: cutit.hasSubjectTrack
                                Layout.fillWidth: true; height: 28; radius: Theme.radiusSm
                                color: Theme.bgInput; border.width: 1; border.color: Theme.border
                                Text { anchors.centerIn: parent; text: "Bake Keyframes"; color: Theme.textPrimary; font.pixelSize: 11 }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.bakeSubjectKeyframes() }
                            }
                        }

                        SectionBlock {
                            title: "Projection"
                            topDivider: cutit.reframeTrackMode !== 0
                            OptionGroup {
                                columns: 3
                                options: [
                                    { id: "standard", label: "Standard" },
                                    { id: "wide", label: "Wide" },
                                    { id: "fisheye", label: "Fisheye" },
                                    { id: "tinyplanet", label: "Planet" },
                                    { id: "overcapture", label: "Tele" },
                                    { id: "equirect", label: "360°" }
                                ]
                                currentValue: ""
                                onSelected: function(v) { cutit.applyProjectionPreset(v) }
                            }
                        }

                        SectionBlock {
                            title: "Camera"
                            RowLayout {
                                Layout.fillWidth: true; spacing: 4
                                Rectangle {
                                    Layout.fillWidth: true; height: 26; radius: Theme.radiusSm
                                    color: Theme.primarySoft; border.width: 1; border.color: Theme.primarySoftBorder
                                    RowLayout {
                                        anchors.centerIn: parent; spacing: 4
                                        IconGlyph { name: "diamond"; size: 11; color: Theme.primarySoftText }
                                        Text { text: (root.sel.keyframeCount || 0) > 0 ? ("Keyframe · " + root.sel.keyframeCount) : "Keyframe"; color: Theme.primarySoftText; font.pixelSize: 10; font.weight: Font.Medium }
                                    }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.addOrUpdateKeyframe() }
                                }
                                IconButton { icon: "curve"; tooltip: "Easing"; onClicked: root.requestOpenBezierGraph() }
                                IconButton { label: "Reset"; onClicked: cutit.resetCamera() }
                            }
                            SliderField { label: "Yaw";   value: root.sel.yaw || 0;   from: -180; to: 180; defaultValue: 0;  suffix: "°"; showKeyframe: true; onEdited: function(v) { cutit.updateSelectedProp("yaw", v) };   onKeyframeClicked: cutit.addOrUpdateKeyframe() }
                            SliderField { label: "Pitch"; value: root.sel.pitch || 0; from: -90;  to: 90;  defaultValue: 0;  suffix: "°"; showKeyframe: true; onEdited: function(v) { cutit.updateSelectedProp("pitch", v) }; onKeyframeClicked: cutit.addOrUpdateKeyframe() }
                            SliderField { label: "Roll";  value: root.sel.roll || 0;  from: -180; to: 180; defaultValue: 0;  suffix: "°"; showKeyframe: true; onEdited: function(v) { cutit.updateSelectedProp("roll", v) };  onKeyframeClicked: cutit.addOrUpdateKeyframe() }
                            SliderField { label: "FOV";   value: root.sel.fov || 86;  from: 15;   to: 165; defaultValue: 86; suffix: "°"; showKeyframe: true; onEdited: function(v) { cutit.updateSelectedProp("fov", v) };   onKeyframeClicked: cutit.addOrUpdateKeyframe() }
                        }
                    }

                    // ==================== 360° STITCH ====================
                    ColumnLayout {
                        visible: root.activeTab === "stitch" && root.selIsPano
                        Layout.fillWidth: true; spacing: 12

                        SectionBlock {
                            title: "Algorithm"; topDivider: false
                            OptionGroup { options: ["Optical Flow", "AI Flow", "High"]; currentValue: cutit.stitchMode; onSelected: function(v) { cutit.stitchMode = v } }
                            ToggleRow { label: "Stabilization"; checked: cutit.stabilize; onToggled: function(v) { cutit.stabilize = v } }
                            ToggleRow { label: "Horizon Lock"; checked: cutit.horizonCorrect; onToggled: function(v) { cutit.horizonCorrect = v } }
                            ToggleRow { label: "Chromatic Correction"; checked: cutit.achromatization; onToggled: function(v) { cutit.achromatization = v } }
                        }
                        SectionBlock {
                            title: "Inspect"
                            OptionGroup { columns: 2; options: ["Live", "Seam", "Fisheye", "Frustum"]; currentValue: cutit.inspectMode; onSelected: function(v) { cutit.inspectMode = v } }
                        }
                    }

                    // ==================== COLOR & FILTERS ====================
                    ColumnLayout {
                        visible: root.activeTab === "color"
                        Layout.fillWidth: true; spacing: 12

                        SectionBlock {
                            title: "Grade"; topDivider: false
                            Rectangle {
                                Layout.fillWidth: true; height: 60; radius: Theme.radiusSm
                                color: Theme.bgInput; border.width: 1; border.color: Theme.border; clip: true
                                HistogramItem { anchors.fill: parent; anchors.margins: 4; redBins: cutit.histRed; greenBins: cutit.histGreen; blueBins: cutit.histBlue }
                            }
                            ToggleRow { label: "D-Log M LUT"; checked: root.sel.dlogLut === true; onToggled: function(v) { cutit.updateSelectedProp("dlogLut", v) } }
                            SliderField { label: "Exposure"; value: root.sel.exposure || 0; from: -2.0; to: 2.0; defaultValue: 0; decimals: 2; suffix: " EV"; onEdited: function(v) { cutit.updateSelectedProp("exposure", v) } }
                            SliderField { label: "Contrast"; value: root.sel.contrast || 0; from: -50; to: 50; defaultValue: 0; decimals: 0; onEdited: function(v) { cutit.updateSelectedProp("contrast", v) } }
                            SliderField { label: "Saturation"; value: root.sel.saturation || 0; from: -100; to: 100; defaultValue: 0; decimals: 0; onEdited: function(v) { cutit.updateSelectedProp("saturation", v) } }
                            SliderField { label: "Temperature"; value: root.sel.temperature || 5200; from: 2500; to: 8500; defaultValue: 5200; decimals: 0; suffix: "K"; onEdited: function(v) { cutit.updateSelectedProp("temperature", v) } }
                        }
                        SectionBlock {
                            title: "Filters"
                            SliderField { label: "Blur"; value: (root.sel.blur || 0) * 100; from: 0; to: 100; defaultValue: 0; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("blur", v / 100.0) } }
                            SliderField { label: "Vignette"; value: (root.sel.vignette || 0) * 100; from: 0; to: 100; defaultValue: 0; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("vignette", v / 100.0) } }
                            SliderField { label: "Grain"; value: (root.sel.grain || 0) * 100; from: 0; to: 100; defaultValue: 0; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("grain", v / 100.0) } }
                        }
                    }

                    // ==================== TRANSFORM ====================
                    SectionBlock {
                        visible: root.activeTab === "transform"
                        topDivider: false
                        SliderField { label: "X"; value: (root.sel.posX || 0) * 100; from: -100; to: 100; defaultValue: 0; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("posX", v / 100.0) } }
                        SliderField { label: "Y"; value: (root.sel.posY || 0) * 100; from: -100; to: 100; defaultValue: 0; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("posY", v / 100.0) } }
                        SliderField { label: "Scale"; value: (root.sel.scaleX || 1) * 100; from: 10; to: 300; defaultValue: 100; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("scaleUniform", v / 100.0) } }
                        SliderField { label: "Rotation"; value: root.sel.rotationDeg || 0; from: -180; to: 180; defaultValue: 0; decimals: 1; suffix: "°"; onEdited: function(v) { cutit.updateSelectedProp("rotationDeg", v) } }
                    }

                    // ==================== BLENDING ====================
                    SectionBlock {
                        visible: root.activeTab === "blending"
                        topDivider: false
                        SliderField { label: "Opacity"; value: (root.sel.opacity !== undefined ? root.sel.opacity : 1) * 100; from: 0; to: 100; defaultValue: 100; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("opacity", v / 100.0) } }
                        OptionGroup { columns: 3; options: ["Normal", "Multiply", "Screen", "Overlay", "Darken", "Lighten"]; currentValue: root.sel.blendMode || 0; onSelected: function(v) { cutit.updateSelectedProp("blendMode", v) } }
                    }

                    // ==================== MASKS ====================
                    SectionBlock {
                        visible: root.activeTab === "masks"
                        topDivider: false
                        OptionGroup { columns: 4; options: ["None", "Rect", "Circle", "Diamond", "Heart", "Star", "Split", "Cinema"]; currentValue: root.sel.maskType || 0; onSelected: function(v) { cutit.updateSelectedProp("maskType", v) } }
                        SliderField { visible: (root.sel.maskType || 0) > 0; label: "Width"; value: (root.sel.maskSizeX || 0.68) * 100; from: 10; to: 140; defaultValue: 68; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("maskSizeX", v / 100.0) } }
                        SliderField { visible: (root.sel.maskType || 0) > 0; label: "Height"; value: (root.sel.maskSizeY || 0.68) * 100; from: 10; to: 140; defaultValue: 68; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("maskSizeY", v / 100.0) } }
                        SliderField { visible: (root.sel.maskType || 0) > 0; label: "Feather"; value: (root.sel.maskFeather || 0.06) * 100; from: 0; to: 100; defaultValue: 6; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("maskFeather", v / 100.0) } }
                        SliderField { visible: (root.sel.maskType || 0) > 0; label: "Rotation"; value: root.sel.maskRotation || 0; from: -180; to: 180; defaultValue: 0; decimals: 0; suffix: "°"; onEdited: function(v) { cutit.updateSelectedProp("maskRotation", v) } }
                        ToggleRow { visible: (root.sel.maskType || 0) > 0; label: "Invert"; checked: root.sel.maskInvert === true; onToggled: function(v) { cutit.updateSelectedProp("maskInvert", v) } }
                    }

                    // ==================== SPEED ====================
                    SectionBlock {
                        visible: root.activeTab === "speed"
                        topDivider: false
                        SliderField { label: "Speed"; value: root.sel.speed || 1.0; from: 0.25; to: 8.0; defaultValue: 1.0; decimals: 2; suffix: "x"; onEdited: function(v) { cutit.updateSelectedProp("speed", v) } }
                        OptionGroup {
                            mono: true
                            options: [ { id: 0.5, label: "0.5x" }, { id: 1.0, label: "1x" }, { id: 2.0, label: "2x" }, { id: 4.0, label: "4x" } ]
                            currentValue: root.sel.speed || 1.0
                            onSelected: function(v) { cutit.updateSelectedProp("speed", v) }
                        }
                        ToggleRow { label: "Reverse"; checked: root.sel.reversed === true; onToggled: function(v) { cutit.updateSelectedProp("reversed", v) } }
                    }

                    // ==================== AUDIO ====================
                    SectionBlock {
                        visible: root.activeTab === "audio"
                        topDivider: false
                        SliderField { label: "Volume"; value: (root.sel.volume !== undefined ? root.sel.volume : 1.0) * 100; from: 0; to: 200; defaultValue: 100; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("volume", v / 100.0) } }
                        SliderField { label: "Fade In"; value: root.sel.fadeInSecs || 0; from: 0; to: 5.0; defaultValue: 0; decimals: 1; suffix: "s"; onEdited: function(v) { cutit.updateSelectedProp("fadeInSecs", v) } }
                        SliderField { label: "Fade Out"; value: root.sel.fadeOutSecs || 0; from: 0; to: 5.0; defaultValue: 0; decimals: 1; suffix: "s"; onEdited: function(v) { cutit.updateSelectedProp("fadeOutSecs", v) } }
                        ToggleRow { label: "Mute"; checked: root.sel.muted === true; onToggled: function(v) { cutit.updateSelectedProp("muted", v) } }
                        Rectangle {
                            visible: root.selType === "video"
                            Layout.fillWidth: true; height: 28; radius: Theme.radiusSm; color: Theme.bgInput; border.width: 1; border.color: Theme.border
                            Text { anchors.centerIn: parent; text: root.sel.audioSeparated ? "Recover Audio" : "Extract Audio"; color: Theme.textPrimary; font.pixelSize: 11 }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.separateOrRecoverAudio() }
                        }
                    }

                    // ==================== TEXT ====================
                    SectionBlock {
                        visible: root.activeTab === "text" && root.selType === "text"
                        topDivider: false
                        Rectangle {
                            Layout.fillWidth: true; height: 62; radius: Theme.radiusSm; color: Theme.bgInput; border.width: 1; border.color: Theme.border
                            TextEdit {
                                anchors.fill: parent; anchors.margins: 6
                                text: root.sel.textContent || ""
                                color: Theme.textPrimary; font.pixelSize: 12; wrapMode: TextEdit.Wrap
                                onTextChanged: { if (activeFocus) cutit.updateSelectedProp("textContent", text) }
                            }
                        }
                        SliderField { label: "Size"; value: root.sel.fontSize || 48; from: 14; to: 140; defaultValue: 48; decimals: 0; suffix: "px"; onEdited: function(v) { cutit.updateSelectedProp("fontSize", Math.round(v)) } }
                        SliderField { label: "Tracking"; value: root.sel.letterSpacing || 0; from: -2; to: 16; defaultValue: 0; decimals: 1; onEdited: function(v) { cutit.updateSelectedProp("letterSpacing", v) } }
                        SliderField { label: "Backdrop"; value: (root.sel.textBgOpacity || 0) * 100; from: 0; to: 100; defaultValue: 0; decimals: 0; suffix: "%"; onEdited: function(v) { cutit.updateSelectedProp("textBgOpacity", v / 100.0) } }
                        RowLayout {
                            spacing: 6
                            Repeater {
                                model: ["#ffffff", "#f59e0b", "#38bdf8", "#22c55e", "#ef4444", "#0b0b0d"]
                                Rectangle {
                                    width: 20; height: 20; radius: 10; color: modelData
                                    border.width: (root.sel.textColor || "").toLowerCase() === modelData ? 2 : 1
                                    border.color: (root.sel.textColor || "").toLowerCase() === modelData ? Theme.primary : Theme.borderStrong
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.updateSelectedProp("textColor", modelData) }
                                }
                            }
                        }
                        ToggleRow { label: "Bold"; checked: root.sel.fontBold === true; onToggled: function(v) { cutit.updateSelectedProp("fontBold", v) } }
                        ToggleRow { label: "Italic"; checked: root.sel.fontItalic === true; onToggled: function(v) { cutit.updateSelectedProp("fontItalic", v) } }
                    }

                    // ==================== GRAPHIC ====================
                    SectionBlock {
                        visible: root.activeTab === "graphic" && root.selType === "graphic"
                        topDivider: false
                        RowLayout {
                            spacing: 6
                            Repeater {
                                model: ["#16a8f5", "#2567ec", "#22c55e", "#f59e0b", "#ef4444", "#7f52a8"]
                                Rectangle {
                                    width: 20; height: 20; radius: 10; color: modelData
                                    border.width: (root.sel.fillColor || "").toLowerCase() === modelData ? 2 : 1
                                    border.color: Theme.borderStrong
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.updateSelectedProp("fillColor", modelData) }
                                }
                            }
                        }
                        SliderField { label: "Radius"; value: root.sel.cornerRadius || 12; from: 0; to: 60; defaultValue: 12; decimals: 0; suffix: "px"; onEdited: function(v) { cutit.updateSelectedProp("cornerRadius", v) } }
                        SliderField { label: "Stroke"; value: root.sel.strokeWidth || 2; from: 0; to: 12; defaultValue: 2; decimals: 1; suffix: "px"; onEdited: function(v) { cutit.updateSelectedProp("strokeWidth", v) } }
                    }

                    Item { height: 12 }
                }
            }
        }
    }
}
