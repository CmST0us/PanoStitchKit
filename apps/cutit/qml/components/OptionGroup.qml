// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts

// Unified segmented / grid option selector (eliminates repeated pill boilerplate across panels)
GridLayout {
    id: root
    property var options: []           // Array of strings OR { id, label }
    property var currentValue: 0       // Matches index (for string array) or item.id
    property bool segmented: false     // True for tight Linear-style pill container
    property int itemHeight: 26
    property bool mono: false
    signal selected(var value, int index)

    Layout.fillWidth: true
    columns: Math.max(1, options.length)
    columnSpacing: segmented ? 2 : 4
    rowSpacing: 4

    Repeater {
        model: root.options
        Rectangle {
            readonly property bool isObj: typeof modelData === "object"
            readonly property var itemVal: isObj ? modelData.id : index
            readonly property string itemLabel: isObj ? modelData.label : String(modelData)
            readonly property bool isSelected: root.currentValue === itemVal

            Layout.fillWidth: true
            height: root.itemHeight
            radius: Theme.radiusSm
            color: isSelected
                   ? (root.segmented ? Theme.primary : Theme.primarySoft)
                   : (optMa.containsMouse ? Theme.bgAccent : Theme.bgInput)
            border.width: root.segmented ? 0 : 1
            border.color: isSelected ? Theme.primarySoftBorder : Theme.border

            Text {
                anchors.centerIn: parent
                text: itemLabel
                color: isSelected
                       ? (root.segmented ? "#ffffff" : Theme.primarySoftText)
                       : Theme.textSecondary
                font.family: root.mono ? Theme.fontMono : Theme.fontSans
                font.pixelSize: 10
                font.weight: isSelected ? Font.Medium : Font.Normal
            }

            MouseArea {
                id: optMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: root.selected(itemVal, index)
            }
        }
    }
}
