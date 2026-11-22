// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Shapes
import PanoWorkbench

Rectangle {
    id: root

    property string label: ""
    property int kind: 0 // 0=wide, 1=linear, 2=action, 3=planet
    property bool active: false
    signal clicked()

    height: 52
    radius: Theme.radiusMd
    color: root.active ? Theme.primarySoft : (ma.containsMouse ? Theme.surfaceHover : Theme.surfaceBg)
    border.width: 1
    border.color: root.active ? Theme.primary : (ma.containsMouse ? "#384158" : Theme.hairline)

    readonly property color fgColor: root.active ? Theme.textPrimary : (ma.containsMouse ? Theme.textPrimary : Theme.textSecondary)

    Column {
        anchors.centerIn: parent
        spacing: 5

        Shape {
            width: 22
            height: 16
            anchors.horizontalCenter: parent.horizontalCenter
            preferredRendererType: Shape.CurveRenderer

            // Wide curved lens frame
            ShapePath {
                strokeColor: root.kind === 0 ? root.fgColor : "transparent"
                strokeWidth: 1.5
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                joinStyle: ShapePath.RoundJoin
                PathSvg { path: "M 2 4 C 7 2, 15 2, 20 4 L 20 12 C 15 14, 7 14, 2 12 Z" }
            }

            // Linear flat rectangle
            ShapePath {
                strokeColor: root.kind === 1 ? root.fgColor : "transparent"
                strokeWidth: 1.5
                fillColor: "transparent"
                joinStyle: ShapePath.RoundJoin
                PathSvg { path: "M 2 3 L 20 3 L 20 13 L 2 13 Z" }
            }

            // Ultra-wide convex frame
            ShapePath {
                strokeColor: root.kind === 2 ? root.fgColor : "transparent"
                strokeWidth: 1.5
                fillColor: "transparent"
                joinStyle: ShapePath.RoundJoin
                PathSvg { path: "M 1.5 4.5 C 7 1, 15 1, 20.5 4.5 L 20.5 11.5 C 15 15, 7 15, 1.5 11.5 Z" }
            }

            // Tiny Planet concentric circles
            ShapePath {
                strokeColor: root.kind === 3 ? root.fgColor : "transparent"
                strokeWidth: 1.5
                fillColor: "transparent"
                PathSvg { path: "M 11 1.5 A 6.5 6.5 0 1 0 11 14.5 A 6.5 6.5 0 1 0 11 1.5 M 11 5.5 A 2.5 2.5 0 1 0 11 10.5 A 2.5 2.5 0 1 0 11 5.5" }
            }
        }

        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            text: root.label
            color: root.fgColor
            font.family: Theme.fontSans
            font.pixelSize: 11
            font.weight: root.active ? Font.DemiBold : Font.Normal
        }
    }

    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: root.clicked()
    }
}
