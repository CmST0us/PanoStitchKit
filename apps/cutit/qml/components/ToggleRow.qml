// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts

RowLayout {
    id: root
    property string label: ""
    property bool checked: false
    signal toggled(bool newValue)

    Layout.fillWidth: true
    spacing: 8

    Text {
        text: root.label
        color: Theme.textSecondary
        font.family: Theme.fontSans
        font.pixelSize: 11
        elide: Text.ElideRight
        Layout.fillWidth: true
    }

    Rectangle {
        width: 30
        height: 17
        radius: 9
        color: root.checked ? Theme.primary : Theme.bgMuted
        Behavior on color { ColorAnimation { duration: 110 } }

        Rectangle {
            width: 13
            height: 13
            radius: 7
            y: 2
            x: root.checked ? 15 : 2
            color: "#ffffff"
            Behavior on x { NumberAnimation { duration: 110; easing.type: Easing.OutCubic } }
        }

        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: root.toggled(!root.checked)
        }
    }
}
