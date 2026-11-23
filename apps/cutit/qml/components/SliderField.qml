// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ColumnLayout {
    id: root
    property string label: ""
    property real value: 0
    property real from: 0
    property real to: 100
    property real defaultValue: 0
    property int decimals: 1
    property string suffix: ""
    property bool showKeyframe: false
    property bool keyframed: false

    signal edited(real newValue)
    signal keyframeClicked()

    spacing: 4
    Layout.fillWidth: true

    RowLayout {
        Layout.fillWidth: true
        spacing: 6

        Text {
            text: root.label
            color: Theme.textSecondary
            font.family: Theme.fontSans
            font.pixelSize: 11
            Layout.fillWidth: true
            elide: Text.ElideRight
        }

        Rectangle {
            visible: root.showKeyframe
            width: 16; height: 16; radius: 4
            color: kfMouse.containsMouse ? Theme.bgAccent : "transparent"
            IconGlyph {
                anchors.centerIn: parent
                name: "diamond"
                size: 11
                color: root.keyframed ? Theme.primary : Theme.textMuted
            }
            MouseArea {
                id: kfMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: root.keyframeClicked()
            }
        }

        Rectangle {
            implicitWidth: valText.implicitWidth + 10
            height: 18
            radius: 4
            color: Theme.bgInput
            border.width: 1
            border.color: Theme.border
            Text {
                id: valText
                anchors.centerIn: parent
                text: (root.decimals === 0 ? Math.round(root.value).toString() : root.value.toFixed(root.decimals)) + root.suffix
                color: Theme.textPrimary
                font.family: Theme.fontMono
                font.pixelSize: 10
            }
            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onDoubleClicked: root.edited(root.defaultValue)
            }
        }
    }

    Slider {
        id: slider
        Layout.fillWidth: true
        implicitHeight: 16
        from: root.from
        to: root.to
        value: root.value
        onMoved: root.edited(value)

        background: Rectangle {
            x: slider.leftPadding
            y: slider.topPadding + slider.availableHeight / 2 - 2
            width: slider.availableWidth
            height: 4
            radius: 2
            color: Theme.bgMuted

            Rectangle {
                width: Math.max(0, Math.min(parent.width, slider.visualPosition * parent.width))
                height: parent.height
                radius: 2
                color: Theme.primary
            }
        }

        handle: Rectangle {
            x: slider.leftPadding + slider.visualPosition * (slider.availableWidth - width)
            y: slider.topPadding + slider.availableHeight / 2 - height / 2
            width: 12
            height: 12
            radius: 6
            color: slider.pressed ? "#ffffff" : Theme.textPrimary
            border.width: 1.5
            border.color: Theme.primary
        }
    }
}
