// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Restrained Linear / Apple Notes top bar: Menu + Project Name on left, Theme + Export on right
Rectangle {
    id: root
    implicitHeight: 44
    color: Theme.bgShell

    signal requestImportMedia()
    signal requestSaveProject()
    signal requestOpenProject()
    signal requestImportSubtitle()
    signal requestExportSubtitle()
    signal requestSelectResourceRoot()
    signal requestShowShortcuts()
    signal requestToggleExport()

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 8
        anchors.rightMargin: 8
        spacing: 8

        // Brand Menu Button
        Rectangle {
            id: brandBtn
            height: 28
            implicitWidth: brandRow.implicitWidth + 14
            radius: Theme.radiusMd
            color: brandMouse.containsMouse || brandMenu.opened ? Theme.bgAccent : "transparent"

            RowLayout {
                id: brandRow
                anchors.centerIn: parent
                spacing: 6

                Rectangle {
                    width: 17; height: 17; radius: 5
                    gradient: Gradient {
                        orientation: Gradient.Horizontal
                        GradientStop { position: 0.0; color: Theme.exportGradStart }
                        GradientStop { position: 1.0; color: Theme.exportGradEnd }
                    }
                    Text {
                        anchors.centerIn: parent
                        text: "C"
                        color: "#ffffff"
                        font.family: Theme.fontSans
                        font.pixelSize: 10
                        font.weight: Font.Bold
                    }
                }

                Text {
                    text: "CutIt"
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                }

                IconGlyph { name: "chevronDown"; size: 11; color: Theme.textMuted }
            }

            MouseArea {
                id: brandMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: brandMenu.open()
            }

            Menu {
                id: brandMenu
                y: brandBtn.height + 4
                width: 186
                background: Rectangle {
                    radius: Theme.radiusMd
                    color: Theme.bgPanel
                    border.width: 1
                    border.color: Theme.borderStrong
                }

                MenuItem { text: "New"; onTriggered: cutit.newProject() }
                MenuItem { text: "Import…"; onTriggered: root.requestImportMedia() }
                MenuSeparator {}
                MenuItem { text: "Open…"; onTriggered: root.requestOpenProject() }
                MenuItem { text: "Save…"; onTriggered: root.requestSaveProject() }
                MenuSeparator {}
                MenuItem { text: "Import Subtitles…"; onTriggered: root.requestImportSubtitle() }
                MenuItem { text: "Export Subtitles…"; onTriggered: root.requestExportSubtitle() }
                MenuItem { text: "Resource Bundle…"; onTriggered: root.requestSelectResourceRoot() }
                MenuSeparator {}
                MenuItem { text: "Shortcuts"; onTriggered: root.requestShowShortcuts() }
            }
        }

        // Subtle separator slash
        Text {
            text: "/"
            color: Theme.borderStrong
            font.family: Theme.fontSans
            font.pixelSize: 13
        }

        // Inline Editable Project Title
        Rectangle {
            height: 28
            implicitWidth: Math.min(300, Math.max(110, nameInput.implicitWidth + 16))
            radius: Theme.radiusSm
            color: nameInput.activeFocus ? Theme.bgInput : (nameHover.containsMouse ? Theme.bgAccent : "transparent")
            border.width: nameInput.activeFocus ? 1 : 0
            border.color: Theme.primary

            TextInput {
                id: nameInput
                anchors.fill: parent
                anchors.leftMargin: 7; anchors.rightMargin: 7
                verticalAlignment: TextInput.AlignVCenter
                text: cutit.projectName
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: 12
                font.weight: Font.Medium
                selectByMouse: true
                clip: true
                onEditingFinished: {
                    cutit.projectName = text
                    focus = false
                }
            }

            MouseArea {
                id: nameHover
                anchors.fill: parent
                hoverEnabled: true
                acceptedButtons: Qt.NoButton
                cursorShape: Qt.IBeamCursor
            }
        }

        // Quiet center spacer (only shows actionable error when one occurs)
        Item {
            Layout.fillWidth: true
            height: 24

            Text {
                anchors.centerIn: parent
                width: Math.min(implicitWidth, parent.width - 16)
                text: cutit.statusBanner
                color: Theme.destructive
                font.family: Theme.fontSans
                font.pixelSize: 11
                elide: Text.ElideRight
                visible: cutit.statusBanner.length > 0
            }
        }

        // Theme Toggle
        IconButton {
            icon: Theme.isDark ? "sun" : "moon"
            tooltip: Theme.isDark ? "Light" : "Dark"
            iconSize: 14
            onClicked: Theme.isDark = !Theme.isDark
        }

        // Signature Export Button
        Rectangle {
            id: exportOuter
            height: 28
            implicitWidth: expRow.implicitWidth + 22
            radius: Theme.radiusMd
            color: Theme.exportRim

            Rectangle {
                anchors.fill: parent
                anchors.margins: 1
                radius: Theme.radiusMd - 1
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: Theme.exportGradStart }
                    GradientStop { position: 1.0; color: Theme.exportGradEnd }
                }

                Rectangle {
                    anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                    height: 1; radius: parent.radius; color: "#44ffffff"
                }

                RowLayout {
                    id: expRow
                    anchors.centerIn: parent
                    spacing: 5
                    IconGlyph { name: "export"; size: 12; color: "#ffffff" }
                    Text {
                        text: cutit.isExporting ? (Math.round(cutit.exportProgress * 100) + "%") : "Export"
                        color: "#ffffff"
                        font.family: Theme.fontSans
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                }
            }

            opacity: expMouse.containsMouse ? 0.92 : 1.0
            MouseArea {
                id: expMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: root.requestToggleExport()
            }
        }
    }
}
