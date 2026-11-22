// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Shapes
import PanoWorkbench

Rectangle {
    id: root

    property int kind: 0 // 0=smooth S, 1=linear, 2=snap ease-out
    property bool active: false
    signal clicked()

    height: 34
    radius: Theme.radiusMd
    color: root.active ? Theme.keyframeSoft : (ma.containsMouse ? Theme.surfaceHover : Theme.surfaceBg)
    border.width: 1
    border.color: root.active ? Theme.keyframe : (ma.containsMouse ? "#384158" : Theme.hairline)

    readonly property color strokeCol: root.active ? Theme.keyframe : (ma.containsMouse ? Theme.textPrimary : Theme.textSecondary)

    Shape {
        width: 36
        height: 18
        anchors.centerIn: parent
        preferredRendererType: Shape.CurveRenderer

        ShapePath {
            strokeColor: root.strokeCol
            strokeWidth: 2.0
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            PathSvg {
                path: root.kind === 0
                      ? "M 3 15 C 14 15, 22 3, 33 3"
                      : (root.kind === 1 ? "M 3 15 L 33 3" : "M 3 15 C 7 3, 18 3, 33 3")
            }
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
