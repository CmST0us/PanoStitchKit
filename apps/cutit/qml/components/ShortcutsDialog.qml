// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Dialog {
    id: root
    title: "Shortcuts"
    modal: true
    width: 420
    height: 410
    anchors.centerIn: parent

    background: Rectangle {
        radius: Theme.radiusLg
        color: Theme.bgPanel
        border.width: 1
        border.color: Theme.borderStrong
    }

    header: Rectangle {
        height: 40
        color: "transparent"
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 16; anchors.rightMargin: 10
            Text {
                text: "Shortcuts"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: 13
                font.weight: Font.DemiBold
                Layout.fillWidth: true
            }
            IconButton { label: "×"; onClicked: root.close() }
        }
    }

    contentItem: ScrollView {
        clip: true
        ColumnLayout {
            width: parent.width - 6
            spacing: 4
            Repeater {
                model: [
                    { k: "Space / K", d: "Play / Pause" },
                    { k: "J / L",     d: "Seek ±1s" },
                    { k: "← / →",     d: "Step Frame" },
                    { k: "Home / End",d: "Start / End" },
                    { k: "S",         d: "Split" },
                    { k: "Q / W",     d: "Trim Left / Right" },
                    { k: "⌫",         d: "Delete" },
                    { k: "⌘C / ⌘V",   d: "Copy / Paste" },
                    { k: "⌘D",        d: "Duplicate" },
                    { k: "N",         d: "Snapping" },
                    { k: "M",         d: "Bookmark" },
                    { k: "⌘Z / ⌘⇧Z",  d: "Undo / Redo" },
                    { k: "Esc",       d: "Cancel" }
                ]
                RowLayout {
                    Layout.fillWidth: true
                    Layout.leftMargin: 8; Layout.rightMargin: 8
                    height: 26
                    Text {
                        text: modelData.d
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: 12
                        Layout.fillWidth: true
                    }
                    Rectangle {
                        height: 20; implicitWidth: keyTxt.implicitWidth + 12; radius: 4
                        color: Theme.bgInput
                        border.width: 1; border.color: Theme.border
                        Text {
                            id: keyTxt
                            anchors.centerIn: parent
                            text: modelData.k
                            color: Theme.textPrimary
                            font.family: Theme.fontMono
                            font.pixelSize: 10
                        }
                    }
                }
            }
        }
    }
}
