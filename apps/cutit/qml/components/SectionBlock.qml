// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts

// Linear / Apple Inspector hairline-separated section (zero box-in-box border clutter)
ColumnLayout {
    id: root
    property string title: ""
    property bool collapsible: false
    property bool expanded: true
    property bool topDivider: true
    default property alias content: bodyCol.data

    Layout.fillWidth: true
    spacing: 8

    Rectangle {
        visible: root.topDivider
        Layout.fillWidth: true
        height: 1
        color: Theme.border
    }

    Item {
        Layout.fillWidth: true
        implicitHeight: 18
        visible: root.title.length > 0

        RowLayout {
            anchors.fill: parent
            spacing: 6

            Text {
                text: root.title
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: 10
                font.weight: Font.DemiBold
                font.letterSpacing: 0.4
                Layout.fillWidth: true
            }

            IconGlyph {
                visible: root.collapsible
                name: "chevronDown"
                size: 12
                color: Theme.textMuted
                rotation: root.expanded ? 0 : -90
                Behavior on rotation { NumberAnimation { duration: 110 } }
            }
        }

        MouseArea {
            anchors.fill: parent
            enabled: root.collapsible
            cursorShape: Qt.PointingHandCursor
            onClicked: root.expanded = !root.expanded
        }
    }

    ColumnLayout {
        id: bodyCol
        Layout.fillWidth: true
        spacing: 8
        visible: root.expanded
    }
}
