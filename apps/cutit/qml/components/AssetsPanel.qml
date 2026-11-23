// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: root
    radius: Theme.radiusLg
    color: Theme.bgPanel
    border.width: 1
    border.color: Theme.borderPanel
    clip: true

    property string activeTab: "media"
    property bool gridView: true

    signal requestImportMedia()
    signal requestImportSubtitle()
    signal requestExportSubtitle()
    signal requestSelectResourceRoot()

    readonly property var tabItems: [
        { id: "media",       icon: "media",       label: "Media" },
        { id: "sounds",      icon: "sounds",      label: "Sounds" },
        { id: "text",        icon: "text",        label: "Text" },
        { id: "stickers",    icon: "stickers",    label: "Stickers" },
        { id: "effects",     icon: "effects",     label: "Effects" },
        { id: "transitions", icon: "transitions", label: "Transitions" },
        { id: "captions",    icon: "captions",    label: "Captions" },
        { id: "settings",    icon: "settings",    label: "Settings" }
    ]

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // 40px Linear-style Icon Rail
        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: 40
            color: Theme.bgElevated

            ColumnLayout {
                anchors.fill: parent
                anchors.topMargin: 6
                anchors.bottomMargin: 6
                spacing: 4

                Repeater {
                    model: root.tabItems
                    Item {
                        readonly property bool isAct: root.activeTab === modelData.id
                        Layout.fillWidth: true
                        height: 32

                        Rectangle {
                            visible: isAct
                            anchors.left: parent.left
                            anchors.verticalCenter: parent.verticalCenter
                            width: 2; height: 16; radius: 1
                            color: Theme.primary
                        }

                        Rectangle {
                            anchors.centerIn: parent
                            width: 28; height: 28; radius: Theme.radiusSm
                            color: isAct ? Theme.primarySoft : (tabMa.containsMouse ? Theme.bgAccent : "transparent")
                            IconGlyph {
                                anchors.centerIn: parent
                                name: modelData.icon
                                size: 15
                                color: isAct ? Theme.primarySoftText : Theme.textSecondary
                            }
                        }

                        MouseArea {
                            id: tabMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.activeTab = modelData.id
                        }

                        ToolTip.visible: tabMa.containsMouse
                        ToolTip.text: modelData.label
                        ToolTip.delay: 380
                    }
                }

                Item { Layout.fillHeight: true }
            }

            Rectangle { anchors.right: parent.right; anchors.top: parent.top; anchors.bottom: parent.bottom; width: 1; color: Theme.border }
        }

        // Dynamic Asset Content
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Panel Header
            Rectangle {
                Layout.fillWidth: true
                height: 36
                color: "transparent"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 12; anchors.rightMargin: 8
                    spacing: 4

                    Text {
                        text: {
                            for (var i = 0; i < root.tabItems.length; ++i) {
                                if (root.tabItems[i].id === root.activeTab) return root.tabItems[i].label
                            }
                            return "Media"
                        }
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        Layout.fillWidth: true
                    }

                    IconButton {
                        visible: root.activeTab === "media"
                        icon: root.gridView ? "layers" : "grid"
                        tooltip: root.gridView ? "List" : "Grid"
                        onClicked: root.gridView = !root.gridView
                    }

                    IconButton {
                        visible: root.activeTab === "media"
                        icon: "plus"
                        tooltip: "Import"
                        onClicked: root.requestImportMedia()
                    }
                }

                Rectangle { anchors.bottom: parent.bottom; anchors.left: parent.left; anchors.right: parent.right; height: 1; color: Theme.border }
            }

            // MEDIA
            Item {
                visible: root.activeTab === "media"
                Layout.fillWidth: true
                Layout.fillHeight: true

                DropArea {
                    anchors.fill: parent
                    onDropped: function(drop) { if (drop.hasUrls) cutit.importFileUrls(drop.urls) }
                }

                // Minimal self-evident empty state
                Rectangle {
                    visible: cutit.mediaAssets.length === 0
                    anchors.centerIn: parent
                    width: Math.min(parent.width - 28, 180)
                    height: 92
                    radius: Theme.radiusMd
                    color: empMa.containsMouse ? Theme.bgAccent : Theme.bgElevated
                    border.width: 1
                    border.color: empMa.containsMouse ? Theme.primary : Theme.border

                    ColumnLayout {
                        anchors.centerIn: parent
                        spacing: 6
                        IconGlyph { Layout.alignment: Qt.AlignHCenter; name: "plus"; size: 18; color: Theme.textSecondary }
                        Text { Layout.alignment: Qt.AlignHCenter; text: "Import"; color: Theme.textSecondary; font.pixelSize: 11; font.weight: Font.Medium }
                    }

                    MouseArea {
                        id: empMa
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: root.requestImportMedia()
                    }
                }

                ScrollView {
                    visible: cutit.mediaAssets.length > 0
                    anchors.fill: parent
                    anchors.margins: 8
                    contentWidth: availableWidth
                    clip: true

                    Flow {
                        width: parent.width
                        spacing: 8

                        Repeater {
                            model: cutit.mediaAssets
                            Rectangle {
                                width: root.gridView ? Math.floor((parent.width - 8) / 2) : parent.width
                                height: root.gridView ? 98 : 50
                                radius: Theme.radiusMd
                                color: cardMa.containsMouse ? Theme.bgAccent : Theme.bgElevated
                                border.width: 1
                                border.color: cardMa.containsMouse ? Theme.primary : Theme.border
                                clip: true

                                ColumnLayout {
                                    visible: root.gridView
                                    anchors.fill: parent
                                    spacing: 0

                                    Item {
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true
                                        Rectangle { anchors.fill: parent; color: "#0b0d12" }
                                        Image {
                                            anchors.fill: parent
                                            source: modelData.thumbUrl
                                            fillMode: Image.PreserveAspectCrop
                                            visible: modelData.hasThumbnail
                                            asynchronous: true
                                        }
                                        Rectangle {
                                            visible: modelData.isPano360
                                            anchors.top: parent.top; anchors.left: parent.left; anchors.margins: 4
                                            height: 15; implicitWidth: 28; radius: 3
                                            color: "#b0000000"
                                            Text { anchors.centerIn: parent; text: "360°"; color: "#ffffff"; font.family: Theme.fontMono; font.pixelSize: 8; font.weight: Font.Bold }
                                        }
                                        Rectangle {
                                            anchors.bottom: parent.bottom; anchors.right: parent.right; anchors.margins: 4
                                            height: 15; implicitWidth: durLbl.implicitWidth + 8; radius: 3
                                            color: "#b0000000"
                                            Text { id: durLbl; anchors.centerIn: parent; text: modelData.durationText; color: "#ffffff"; font.family: Theme.fontMono; font.pixelSize: 9 }
                                        }
                                        Rectangle {
                                            visible: cardMa.containsMouse
                                            anchors.top: parent.top; anchors.right: parent.right; anchors.margins: 4
                                            width: 18; height: 18; radius: 9; color: Theme.primary
                                            IconGlyph { anchors.centerIn: parent; name: "plus"; size: 10; color: "#ffffff" }
                                        }
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        Layout.margins: 5
                                        text: modelData.name
                                        color: Theme.textPrimary
                                        font.pixelSize: 10
                                        elide: Text.ElideRight
                                    }
                                }

                                RowLayout {
                                    visible: !root.gridView
                                    anchors.fill: parent; anchors.margins: 5; spacing: 8
                                    Rectangle {
                                        width: 58; height: 38; radius: 4; color: "#0b0d12"; clip: true
                                        Image { anchors.fill: parent; source: modelData.thumbUrl; fillMode: Image.PreserveAspectCrop; visible: modelData.hasThumbnail }
                                    }
                                    ColumnLayout {
                                        Layout.fillWidth: true; spacing: 2
                                        Text { text: modelData.name; color: Theme.textPrimary; font.pixelSize: 11; elide: Text.ElideRight; Layout.fillWidth: true }
                                        Text { text: modelData.durationText; color: Theme.textMuted; font.family: Theme.fontMono; font.pixelSize: 10 }
                                    }
                                }

                                MouseArea {
                                    id: cardMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: cutit.addAssetToTimeline(modelData.id)
                                }
                            }
                        }
                    }
                }
            }

            // SOUNDS
            ScrollView {
                visible: root.activeTab === "sounds"
                Layout.fillWidth: true; Layout.fillHeight: true; contentWidth: availableWidth; clip: true
                ColumnLayout {
                    width: parent.width - 16; x: 8; y: 8; spacing: 4
                    Repeater {
                        model: [
                            { name: "Whoosh", dur: 2.2 },
                            { name: "Shutter", dur: 1.0 },
                            { name: "Alpine Wind", dur: 14.0 },
                            { name: "Bass Riser", dur: 3.5 },
                            { name: "Pulse Beat", dur: 18.0 },
                            { name: "Street Ambience", dur: 12.0 }
                        ]
                        Rectangle {
                            Layout.fillWidth: true; height: 34; radius: Theme.radiusSm
                            color: sndMa.containsMouse ? Theme.bgAccent : "transparent"
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                IconGlyph { name: "sounds"; size: 13; color: Theme.trackAudio }
                                Text { text: modelData.name; color: Theme.textPrimary; font.pixelSize: 11; elide: Text.ElideRight; Layout.fillWidth: true }
                                Text { text: modelData.dur.toFixed(1) + "s"; color: Theme.textMuted; font.family: Theme.fontMono; font.pixelSize: 10 }
                            }
                            MouseArea { id: sndMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: cutit.addSoundElement(modelData.name, modelData.dur) }
                        }
                    }
                }
            }

            // TEXT (Visually styled self-evident cards — zero subtitle prose)
            ScrollView {
                visible: root.activeTab === "text"
                Layout.fillWidth: true; Layout.fillHeight: true; contentWidth: availableWidth; clip: true
                ColumnLayout {
                    width: parent.width - 16; x: 8; y: 8; spacing: 6
                    Repeater {
                        model: [
                            { preset: "Default Text",    sample: "Heading",    sz: 14, ls: 0, pill: false },
                            { preset: "Cinematic Title", sample: "CINEMATIC",  sz: 13, ls: 4, pill: false },
                            { preset: "Lower Third",     sample: "Lower Third",sz: 11, ls: 0, pill: true },
                            { preset: "Caption",         sample: "Subtitle",   sz: 11, ls: 0, pill: true }
                        ]
                        Rectangle {
                            Layout.fillWidth: true; height: 48; radius: Theme.radiusMd
                            color: txtMa.containsMouse ? Theme.bgAccent : Theme.bgElevated
                            border.width: 1; border.color: txtMa.containsMouse ? Theme.trackText : Theme.border
                            Rectangle {
                                anchors.centerIn: parent
                                height: modelData.pill ? 24 : sampleTxt.implicitHeight
                                width: modelData.pill ? sampleTxt.implicitWidth + 16 : sampleTxt.implicitWidth
                                radius: 4
                                color: modelData.pill ? Theme.bgInput : "transparent"
                                Text {
                                    id: sampleTxt
                                    anchors.centerIn: parent
                                    text: modelData.sample
                                    color: Theme.textPrimary
                                    font.pixelSize: modelData.sz
                                    font.weight: Font.DemiBold
                                    font.letterSpacing: modelData.ls
                                }
                            }
                            MouseArea { id: txtMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: cutit.addTextElement(modelData.preset, modelData.sample) }
                        }
                    }
                }
            }

            // STICKERS
            ScrollView {
                visible: root.activeTab === "stickers"
                Layout.fillWidth: true; Layout.fillHeight: true; contentWidth: availableWidth; clip: true
                GridLayout {
                    width: parent.width - 16; x: 8; y: 8; columns: 2; columnSpacing: 6; rowSpacing: 6
                    Repeater {
                        model: [
                            { shape: "rect",    label: "Card",      fill: "#16a8f5" },
                            { shape: "ellipse", label: "Circle",    fill: "#f59e0b" },
                            { shape: "badge",   label: "Badge",     fill: "#2567ec" },
                            { shape: "callout", label: "Pill",      fill: "#22c55e" },
                            { shape: "star",    label: "Star",      fill: "#ef4444" },
                            { shape: "arrow",   label: "Pointer",   fill: "#7f52a8" }
                        ]
                        Rectangle {
                            Layout.fillWidth: true; height: 58; radius: Theme.radiusMd
                            color: stMa.containsMouse ? Theme.bgAccent : Theme.bgElevated
                            border.width: 1; border.color: stMa.containsMouse ? Theme.trackGraphic : Theme.border
                            ColumnLayout {
                                anchors.centerIn: parent; spacing: 5
                                Rectangle { Layout.alignment: Qt.AlignHCenter; width: 24; height: 15; radius: modelData.shape === "ellipse" ? 8 : 4; color: modelData.fill }
                                Text { text: modelData.label; color: Theme.textSecondary; font.pixelSize: 10 }
                            }
                            MouseArea { id: stMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: cutit.addGraphicElement(modelData.shape, modelData.label, modelData.fill) }
                        }
                    }
                }
            }

            // EFFECTS
            ScrollView {
                visible: root.activeTab === "effects"
                Layout.fillWidth: true; Layout.fillHeight: true; contentWidth: availableWidth; clip: true
                GridLayout {
                    width: parent.width - 16; x: 8; y: 8; columns: 2; columnSpacing: 6; rowSpacing: 6
                    Repeater {
                        model: [
                            { id: "cinematic", label: "Cinematic", swatch: "#1d4ed8" },
                            { id: "blur",      label: "Blur",      swatch: "#3b82f6" },
                            { id: "vignette",  label: "Vignette",  swatch: "#334155" },
                            { id: "grain",     label: "Grain",     swatch: "#78716c" },
                            { id: "bw",        label: "B&W",       swatch: "#52525b" },
                            { id: "warm",      label: "Warm",      swatch: "#d97706" },
                            { id: "cool",      label: "Cool",      swatch: "#0891b2" },
                            { id: "reset",     label: "Reset",     swatch: "#262626" }
                        ]
                        Rectangle {
                            Layout.fillWidth: true; height: 42; radius: Theme.radiusSm
                            color: fxMa.containsMouse ? Theme.bgAccent : Theme.bgElevated
                            border.width: 1; border.color: fxMa.containsMouse ? Theme.trackEffect : Theme.border
                            RowLayout {
                                anchors.fill: parent; anchors.margins: 8; spacing: 7
                                Rectangle { width: 8; height: 22; radius: 3; color: modelData.swatch }
                                Text { text: modelData.label; color: Theme.textPrimary; font.pixelSize: 11; Layout.fillWidth: true }
                            }
                            MouseArea { id: fxMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: cutit.applyEffectPresetToSelected(modelData.id) }
                        }
                    }
                }
            }

            // TRANSITIONS
            ScrollView {
                visible: root.activeTab === "transitions"
                Layout.fillWidth: true; Layout.fillHeight: true; contentWidth: availableWidth; clip: true
                ColumnLayout {
                    width: parent.width - 16; x: 8; y: 8; spacing: 4
                    Repeater {
                        model: [
                            { id: "cross_dissolve", label: "Cross Dissolve" },
                            { id: "dip_black",      label: "Dip to Black" },
                            { id: "dip_white",      label: "Flash White" },
                            { id: "slide_left",     label: "Slide Push" },
                            { id: "zoom_in",        label: "Hyper Zoom" },
                            { id: "whip_pan_360",   label: "360° Whip Pan" }
                        ]
                        Rectangle {
                            Layout.fillWidth: true; height: 34; radius: Theme.radiusSm
                            color: trMa.containsMouse ? Theme.bgAccent : "transparent"
                            RowLayout {
                                anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 8; spacing: 8
                                IconGlyph { name: "transitions"; size: 13; color: Theme.textSecondary }
                                Text { text: modelData.label; color: Theme.textPrimary; font.pixelSize: 11; Layout.fillWidth: true }
                            }
                            MouseArea { id: trMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: cutit.applyTransitionToSelected(modelData.id, false) }
                        }
                    }
                }
            }

            // CAPTIONS
            ColumnLayout {
                visible: root.activeTab === "captions"
                Layout.fillWidth: true; Layout.fillHeight: true
                Layout.margins: 10
                spacing: 6

                Rectangle {
                    Layout.fillWidth: true; height: 30; radius: Theme.radiusSm; color: Theme.primary
                    Text { anchors.centerIn: parent; text: "Import .SRT / .ASS"; color: "#ffffff"; font.pixelSize: 11; font.weight: Font.Medium }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.requestImportSubtitle() }
                }
                Rectangle {
                    Layout.fillWidth: true; height: 28; radius: Theme.radiusSm; color: Theme.bgElevated; border.width: 1; border.color: Theme.border
                    Text { anchors.centerIn: parent; text: "Add Caption"; color: Theme.textPrimary; font.pixelSize: 11 }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.addTextElement("Caption", "Subtitle") }
                }
                Rectangle {
                    Layout.fillWidth: true; height: 28; radius: Theme.radiusSm; color: Theme.bgInput; border.width: 1; border.color: Theme.border
                    Text { anchors.centerIn: parent; text: "Export .SRT"; color: Theme.textSecondary; font.pixelSize: 11 }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.requestExportSubtitle() }
                }
                Item { Layout.fillHeight: true }
            }

            // SETTINGS
            ScrollView {
                visible: root.activeTab === "settings"
                Layout.fillWidth: true; Layout.fillHeight: true; contentWidth: availableWidth; clip: true
                ColumnLayout {
                    width: parent.width - 20; x: 10; y: 10; spacing: 12

                    SectionBlock {
                        title: "Canvas"
                        topDivider: false
                        OptionGroup {
                            columns: 3; mono: true
                            options: [
                                { id: "16:9", label: "16:9" },
                                { id: "9:16", label: "9:16" },
                                { id: "1:1",  label: "1:1" },
                                { id: "4:3",  label: "4:3" },
                                { id: "21:9", label: "21:9" },
                                { id: "360°", label: "360°" }
                            ]
                            currentValue: cutit.canvasPreset
                            onSelected: function(v) { cutit.setCanvasPreset(v) }
                        }
                    }

                    SectionBlock {
                        title: "Frame Rate"
                        OptionGroup {
                            mono: true
                            options: [
                                { id: 24, label: "24" },
                                { id: 25, label: "25" },
                                { id: 30, label: "30" },
                                { id: 60, label: "60" }
                            ]
                            currentValue: Math.round(cutit.projectFps)
                            onSelected: function(v) { cutit.projectFps = v }
                        }
                    }

                    SectionBlock {
                        title: "Background"
                        RowLayout {
                            spacing: 6
                            Repeater {
                                model: ["#000000", "#0f172a", "#1e1b4b", "#18181b", "#ffffff", "#0ea5e9"]
                                Rectangle {
                                    width: 20; height: 20; radius: 10; color: modelData
                                    border.width: cutit.canvasBgColor.toLowerCase() === modelData ? 2 : 1
                                    border.color: cutit.canvasBgColor.toLowerCase() === modelData ? Theme.primary : Theme.borderStrong
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: cutit.canvasBgColor = modelData }
                                }
                            }
                        }
                    }

                    SectionBlock {
                        title: "Engine"
                        Text {
                            text: cutit.capabilitiesBadge
                            color: Theme.textSecondary
                            font.family: Theme.fontMono
                            font.pixelSize: 10
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Rectangle {
                            Layout.fillWidth: true; height: 26; radius: Theme.radiusSm
                            color: Theme.bgInput; border.width: 1; border.color: Theme.border
                            Text {
                                anchors.centerIn: parent
                                text: cutit.resourcesReady ? "Resources Ready" : "Locate Resources…"
                                color: cutit.resourcesReady ? Theme.constructive : Theme.textPrimary
                                font.pixelSize: 10
                            }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.requestSelectResourceRoot() }
                        }
                    }
                }
            }
        }
    }
}
