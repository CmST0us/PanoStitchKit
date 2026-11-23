// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls

// Reusable minimal icon button with calm hover/active states and native tooltip
Rectangle {
    id: root
    property string icon: ""
    property string label: ""
    property string tooltip: ""
    property int iconSize: 13
    property bool active: false
    property bool destructiveHover: false
    property bool enabledState: true
    signal clicked()

    implicitWidth: label.length > 0 ? Math.max(26, labelText.implicitWidth + 14) : 26
    implicitHeight: 26
    width: implicitWidth
    height: implicitHeight
    radius: Theme.radiusSm
    opacity: enabledState ? 1.0 : 0.35
    color: active
           ? Theme.primarySoft
           : (ma.containsMouse && enabledState ? Theme.bgAccent : "transparent")
    border.width: active ? 1 : 0
    border.color: Theme.primarySoftBorder

    IconGlyph {
        visible: root.icon.length > 0 && root.label.length === 0
        anchors.centerIn: parent
        name: root.icon
        size: root.iconSize
        color: root.active
               ? Theme.primarySoftText
               : (root.destructiveHover && ma.containsMouse ? Theme.destructive : Theme.textSecondary)
    }

    Text {
        id: labelText
        visible: root.label.length > 0
        anchors.centerIn: parent
        text: root.label
        color: root.active ? Theme.primarySoftText : Theme.textSecondary
        font.family: Theme.fontMono
        font.pixelSize: 10
        font.weight: Font.Medium
    }

    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        enabled: root.enabledState
        cursorShape: Qt.PointingHandCursor
        onClicked: root.clicked()
    }

    ToolTip.visible: root.tooltip.length > 0 && ma.containsMouse
    ToolTip.text: root.tooltip
    ToolTip.delay: 420
}
