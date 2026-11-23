// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Popup {
    id: root
    width: 316
    padding: 14
    modal: false
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    property string selectedFormat: "mp4"
    property string selectedCodec: "h264"
    property int selectedQuality: 2
    property int selectedResolution: 0
    property bool exportAs360Erp: false
    property bool includeAudio: true
    property bool noGopSkip: false

    background: Rectangle {
        radius: Theme.radiusLg
        color: Theme.bgPanel
        border.width: 1
        border.color: Theme.borderStrong
    }

    contentItem: ColumnLayout {
        spacing: 10

        Text {
            text: "Export"
            color: Theme.textPrimary
            font.family: Theme.fontSans
            font.pixelSize: 13
            font.weight: Font.DemiBold
        }

        // File Name
        Rectangle {
            Layout.fillWidth: true
            height: 30
            radius: Theme.radiusSm
            color: Theme.bgInput
            border.width: 1
            border.color: fileInput.activeFocus ? Theme.primary : Theme.border
            TextInput {
                id: fileInput
                anchors.fill: parent
                anchors.leftMargin: 8; anchors.rightMargin: 8
                verticalAlignment: TextInput.AlignVCenter
                text: cutit.projectName
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: 12
                selectByMouse: true
            }
        }

        // 360° Output Mode
        ColumnLayout {
            visible: cutit.activeBaseIsPano360
            Layout.fillWidth: true
            spacing: 4
            Text { text: "Output"; color: Theme.textMuted; font.pixelSize: 10; font.weight: Font.Medium }
            OptionGroup {
                options: [
                    { id: false, label: "Reframe" },
                    { id: true,  label: "360° Equirect" }
                ]
                currentValue: root.exportAs360Erp
                onSelected: function(v) { root.exportAs360Erp = v }
            }
        }

        // Format & Codec
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            ColumnLayout {
                Layout.fillWidth: true; spacing: 4
                Text { text: "Format"; color: Theme.textMuted; font.pixelSize: 10; font.weight: Font.Medium }
                OptionGroup {
                    mono: true
                    options: [
                        { id: "mp4",  label: "MP4" },
                        { id: "mov",  label: "MOV" },
                        { id: "webm", label: "WEBM" }
                    ]
                    currentValue: root.selectedFormat
                    onSelected: function(v) { root.selectedFormat = v }
                }
            }
            ColumnLayout {
                Layout.preferredWidth: 106; spacing: 4
                Text { text: "Codec"; color: Theme.textMuted; font.pixelSize: 10; font.weight: Font.Medium }
                OptionGroup {
                    mono: true
                    options: [
                        { id: "h264", label: "H.264" },
                        { id: "hevc", label: "HEVC" }
                    ]
                    currentValue: root.selectedCodec
                    onSelected: function(v) { root.selectedCodec = v }
                }
            }
        }

        // Quality
        ColumnLayout {
            Layout.fillWidth: true; spacing: 4
            Text { text: "Quality"; color: Theme.textMuted; font.pixelSize: 10; font.weight: Font.Medium }
            OptionGroup {
                options: ["Low", "Medium", "High", "Max"]
                currentValue: root.selectedQuality
                onSelected: function(v) { root.selectedQuality = v }
            }
        }

        // Resolution
        ColumnLayout {
            Layout.fillWidth: true; spacing: 4
            Text { text: "Resolution"; color: Theme.textMuted; font.pixelSize: 10; font.weight: Font.Medium }
            OptionGroup {
                mono: true
                options: root.exportAs360Erp ? ["2.8K", "4K", "8K"] : ["Canvas", "1440p", "4K"]
                currentValue: root.selectedResolution
                onSelected: function(v) { root.selectedResolution = v }
            }
        }

        ToggleRow { label: "Audio"; checked: root.includeAudio; onToggled: function(v) { root.includeAudio = v } }
        ToggleRow { visible: cutit.activeBaseIsPano360; label: "Exact Frames"; checked: root.noGopSkip; onToggled: function(v) { root.noGopSkip = v } }

        // Active Progress
        ColumnLayout {
            visible: cutit.isExporting || cutit.exportQueue.length > 0
            Layout.fillWidth: true
            spacing: 5

            RowLayout {
                Layout.fillWidth: true
                Text {
                    text: cutit.exportStatus
                    color: cutit.exportHasError ? Theme.destructive : Theme.textSecondary
                    font.pixelSize: 11
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Text {
                    visible: cutit.exportFps > 0.1
                    text: cutit.exportFps.toFixed(1) + " fps"
                    color: Theme.primarySoftText
                    font.family: Theme.fontMono
                    font.pixelSize: 10
                }
            }

            Rectangle {
                Layout.fillWidth: true; height: 4; radius: 2; color: Theme.bgMuted
                Rectangle {
                    width: parent.width * Math.max(0, Math.min(1, cutit.exportProgress))
                    height: parent.height; radius: 2
                    color: cutit.exportHasError ? Theme.destructive : Theme.primary
                }
            }
        }

        // Primary Action
        Rectangle {
            Layout.fillWidth: true
            height: 32
            radius: Theme.radiusMd
            color: cutit.isExporting ? Theme.bgAccent : "transparent"
            border.width: cutit.isExporting ? 1 : 0
            border.color: Theme.destructive
            gradient: cutit.isExporting ? null : exportGrad

            Gradient {
                id: exportGrad
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: Theme.exportGradStart }
                GradientStop { position: 1.0; color: Theme.exportGradEnd }
            }

            Text {
                anchors.centerIn: parent
                text: cutit.isExporting ? "Cancel" : "Export"
                color: cutit.isExporting ? Theme.destructive : "#ffffff"
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: {
                    if (cutit.isExporting) {
                        cutit.cancelExport()
                    } else {
                        cutit.startExport(
                            fileInput.text, root.selectedFormat, root.selectedCodec,
                            root.selectedQuality, root.selectedResolution,
                            root.exportAs360Erp, root.includeAudio, root.noGopSkip)
                    }
                }
            }
        }
    }
}
