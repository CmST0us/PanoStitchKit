// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import PanoWorkbench

Item {
    id: root

    property string label: ""
    property real value: 0
    property real from: -180
    property real to: 180
    property real defaultValue: 0
    property bool bipolar: true
    property string suffix: "°"
    property int decimals: 0
    property bool showSign: bipolar

    signal moved(real newValue)

    implicitHeight: 40
    height: implicitHeight

    function formattedValue() {
        var v = root.value
        var sign = (root.showSign && v > 0.0001) ? "+" : ""
        return sign + (root.decimals > 0 ? v.toFixed(root.decimals) : Math.round(v).toString()) + root.suffix
    }

    function normalized() {
        if (root.to <= root.from) return 0
        return Math.max(0, Math.min(1, (root.value - root.from) / (root.to - root.from)))
    }

    function zeroNorm() {
        if (root.to <= root.from) return 0.5
        return Math.max(0, Math.min(1, (0 - root.from) / (root.to - root.from)))
    }

    // Top row: Label & Monospace Readout (double-click value resets silently)
    Row {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: 18

        Text {
            text: root.label
            color: Theme.textPrimary
            font.family: Theme.fontSans
            font.pixelSize: 12
            font.weight: Font.Medium
            anchors.verticalCenter: parent.verticalCenter
        }

        Item { width: Math.max(4, parent.width - valText.implicitWidth - labelWidth); height: 1
            property real labelWidth: 90
        }
    }

    Text {
        id: valText
        anchors.right: parent.right
        anchors.top: parent.top
        height: 18
        verticalAlignment: Text.AlignVCenter
        text: root.formattedValue()
        color: valArea.containsMouse ? Theme.textPrimary : Theme.textSecondary
        font.family: Theme.fontMono
        font.pixelSize: 11

        MouseArea {
            id: valArea
            anchors.fill: parent
            anchors.margins: -3
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onDoubleClicked: root.moved(root.defaultValue)
        }
    }

    // Track + Hit Area (22px hit target around 4px visual rail)
    Item {
        id: trackArea
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 22

        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            height: 4
            radius: 2
            color: "#282c3a"
        }

        // Center zero tick for bipolar controls
        Rectangle {
            visible: root.bipolar
            x: trackArea.width * root.zeroNorm() - 0.5
            anchors.verticalCenter: parent.verticalCenter
            width: 1
            height: 10
            color: "#4a5168"
        }

        // Active filled range (from zero if bipolar, from left if unipolar)
        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            height: 4
            radius: 2
            color: Theme.primary
            property real normVal: root.normalized()
            property real zeroPos: root.bipolar ? root.zeroNorm() : 0.0
            x: Math.min(zeroPos, normVal) * trackArea.width
            width: Math.abs(normVal - zeroPos) * trackArea.width
        }

        // Tactile circular thumb
        Rectangle {
            width: dragArea.pressed ? 14 : 12
            height: width
            radius: width / 2
            anchors.verticalCenter: parent.verticalCenter
            x: Math.max(0, Math.min(trackArea.width - width, root.normalized() * trackArea.width - width / 2))
            color: "#ffffff"
            border.width: 2
            border.color: Theme.primary

            Behavior on width { NumberAnimation { duration: 80 } }
        }

        MouseArea {
            id: dragArea
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor

            function applyX(mx) {
                var t = Math.max(0, Math.min(1, mx / Math.max(1, trackArea.width)))
                var v = root.from + t * (root.to - root.from)
                if (root.bipolar && Math.abs(v) < (root.to - root.from) * 0.012) {
                    v = 0
                }
                root.moved(v)
            }

            onPressed: function(mouse) { applyX(mouse.x) }
            onPositionChanged: function(mouse) { if (pressed) applyX(mouse.x) }
            onDoubleClicked: root.moved(root.defaultValue)
        }
    }
}
