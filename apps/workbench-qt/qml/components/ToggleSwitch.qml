// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import PanoWorkbench

Item {
    id: root

    property string label: ""
    property bool checked: false
    signal toggled(bool checked)

    implicitHeight: 28
    height: implicitHeight

    Text {
        anchors.left: parent.left
        anchors.verticalCenter: parent.verticalCenter
        text: root.label
        color: Theme.textPrimary
        font.family: Theme.fontSans
        font.pixelSize: 12
        font.weight: Font.Medium
    }

    Rectangle {
        id: pill
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        width: 34
        height: 19
        radius: 9.5
        color: root.checked ? Theme.primary : "#2a2f3e"

        Behavior on color { ColorAnimation { duration: 120 } }

        Rectangle {
            width: 15
            height: 15
            radius: 7.5
            y: 2
            x: root.checked ? parent.width - width - 2 : 2
            color: "#ffffff"

            Behavior on x { NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
        }
    }

    MouseArea {
        anchors.fill: parent
        cursorShape: Qt.PointingHandCursor
        onClicked: root.toggled(!root.checked)
    }
}
