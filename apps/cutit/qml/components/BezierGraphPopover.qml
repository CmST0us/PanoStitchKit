// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import CutIt

Popup {
    id: root
    width: 264
    padding: 12
    modal: false
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    background: Rectangle {
        radius: Theme.radiusLg
        color: Theme.bgPanel
        border.width: 1
        border.color: Theme.borderStrong
    }

    contentItem: ColumnLayout {
        spacing: 10

        Text {
            text: "Easing"
            color: Theme.textPrimary
            font.family: Theme.fontSans
            font.pixelSize: 12
            font.weight: Font.DemiBold
        }

        Rectangle {
            id: graphBox
            Layout.fillWidth: true
            height: 146
            radius: Theme.radiusMd
            color: Theme.bgInput
            border.width: 1
            border.color: Theme.border

            readonly property real pad: 12
            readonly property real pw: width - pad * 2
            readonly property real ph: height - pad * 2

            CurveEditorItem {
                anchors.fill: parent
                x1: cutit.bezierX1; y1: cutit.bezierY1
                x2: cutit.bezierX2; y2: cutit.bezierY2
                strokeColor: Theme.primary
                guideColor: Theme.textMuted
            }

            Rectangle {
                width: 11; height: 11; radius: 6
                x: graphBox.pad + cutit.bezierX1 * graphBox.pw - 5.5
                y: graphBox.pad + (1.0 - cutit.bezierY1) * graphBox.ph - 5.5
                color: Theme.primary
                border.width: 1.5; border.color: "#ffffff"
                MouseArea {
                    anchors.fill: parent; anchors.margins: -6; cursorShape: Qt.SizeAllCursor
                    onPositionChanged: function(mouse) {
                        var pt = mapToItem(graphBox, mouse.x, mouse.y)
                        var nx = Math.max(0, Math.min(1, (pt.x - graphBox.pad) / graphBox.pw))
                        var ny = Math.max(-0.3, Math.min(1.3, 1.0 - (pt.y - graphBox.pad) / graphBox.ph))
                        cutit.setBezierPoints(nx, ny, cutit.bezierX2, cutit.bezierY2)
                    }
                }
            }

            Rectangle {
                width: 11; height: 11; radius: 6
                x: graphBox.pad + cutit.bezierX2 * graphBox.pw - 5.5
                y: graphBox.pad + (1.0 - cutit.bezierY2) * graphBox.ph - 5.5
                color: Theme.caution
                border.width: 1.5; border.color: "#ffffff"
                MouseArea {
                    anchors.fill: parent; anchors.margins: -6; cursorShape: Qt.SizeAllCursor
                    onPositionChanged: function(mouse) {
                        var pt = mapToItem(graphBox, mouse.x, mouse.y)
                        var nx = Math.max(0, Math.min(1, (pt.x - graphBox.pad) / graphBox.pw))
                        var ny = Math.max(-0.3, Math.min(1.3, 1.0 - (pt.y - graphBox.pad) / graphBox.ph))
                        cutit.setBezierPoints(cutit.bezierX1, cutit.bezierY1, nx, ny)
                    }
                }
            }
        }

        OptionGroup {
            columns: 3
            options: ["Ease", "Linear", "Ease In", "Ease Out", "Cinematic", "Snap"]
            currentValue: cutit.bezierPreset
            onSelected: function(v) { cutit.setBezierPreset(v) }
        }
    }
}
