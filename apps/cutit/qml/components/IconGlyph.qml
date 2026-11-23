// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick

// Crisp vector-drawn Hugeicons-style stroke icons (zero external font/asset dependencies)
Item {
    id: root
    property string name: "play"
    property color color: Theme.textPrimary
    property int size: 16
    property real strokeWidth: 1.65

    implicitWidth: size
    implicitHeight: size
    width: size
    height: size

    onNameChanged: canvas.requestPaint()
    onColorChanged: canvas.requestPaint()
    onSizeChanged: canvas.requestPaint()

    Canvas {
        id: canvas
        anchors.fill: parent
        antialiasing: true
        onPaint: {
            var ctx = getContext("2d")
            ctx.reset()
            ctx.clearRect(0, 0, width, height)
            ctx.strokeStyle = root.color.toString()
            ctx.fillStyle = root.color.toString()
            ctx.lineWidth = root.strokeWidth
            ctx.lineCap = "round"
            ctx.lineJoin = "round"

            var s = Math.min(width, height)
            var u = s / 20.0
            ctx.save()

            if (root.name === "play") {
                ctx.beginPath()
                ctx.moveTo(6.5 * u, 4.2 * u)
                ctx.lineTo(15.8 * u, 10 * u)
                ctx.lineTo(6.5 * u, 15.8 * u)
                ctx.closePath()
                ctx.fill()
            } else if (root.name === "pause") {
                ctx.fillRect(5.2 * u, 4.2 * u, 3.2 * u, 11.6 * u)
                ctx.fillRect(11.6 * u, 4.2 * u, 3.2 * u, 11.6 * u)
            } else if (root.name === "media") {
                ctx.strokeRect(3 * u, 4 * u, 14 * u, 12 * u)
                ctx.beginPath()
                ctx.moveTo(3 * u, 13 * u); ctx.lineTo(7.5 * u, 9 * u); ctx.lineTo(11.5 * u, 12.5 * u)
                ctx.lineTo(14 * u, 10.5 * u); ctx.lineTo(17 * u, 13.5 * u)
                ctx.stroke()
            } else if (root.name === "sounds" || root.name === "audio") {
                ctx.beginPath()
                ctx.moveTo(4 * u, 10 * u); ctx.lineTo(4 * u, 10 * u)
                ctx.moveTo(7 * u, 7 * u); ctx.lineTo(7 * u, 13 * u)
                ctx.moveTo(10 * u, 4.5 * u); ctx.lineTo(10 * u, 15.5 * u)
                ctx.moveTo(13 * u, 7 * u); ctx.lineTo(13 * u, 13 * u)
                ctx.moveTo(16 * u, 9 * u); ctx.lineTo(16 * u, 11 * u)
                ctx.stroke()
            } else if (root.name === "text") {
                ctx.beginPath()
                ctx.moveTo(4.5 * u, 5 * u); ctx.lineTo(15.5 * u, 5 * u)
                ctx.moveTo(10 * u, 5 * u); ctx.lineTo(10 * u, 15.5 * u)
                ctx.moveTo(7.5 * u, 15.5 * u); ctx.lineTo(12.5 * u, 15.5 * u)
                ctx.stroke()
            } else if (root.name === "stickers" || root.name === "graphic") {
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 6.5 * u, 0, Math.PI * 2)
                ctx.stroke()
                ctx.beginPath()
                ctx.arc(7.8 * u, 8.5 * u, 0.8 * u, 0, Math.PI * 2)
                ctx.arc(12.2 * u, 8.5 * u, 0.8 * u, 0, Math.PI * 2)
                ctx.fill()
                ctx.beginPath()
                ctx.arc(10 * u, 10.5 * u, 3.0 * u, 0.15 * Math.PI, 0.85 * Math.PI)
                ctx.stroke()
            } else if (root.name === "effects" || root.name === "sparkle") {
                ctx.beginPath()
                ctx.moveTo(10 * u, 3 * u); ctx.lineTo(11.6 * u, 8.4 * u); ctx.lineTo(17 * u, 10 * u)
                ctx.lineTo(11.6 * u, 11.6 * u); ctx.lineTo(10 * u, 17 * u); ctx.lineTo(8.4 * u, 11.6 * u)
                ctx.lineTo(3 * u, 10 * u); ctx.lineTo(8.4 * u, 8.4 * u); ctx.closePath()
                ctx.stroke()
            } else if (root.name === "transitions") {
                ctx.strokeRect(3.2 * u, 5.2 * u, 6.2 * u, 9.6 * u)
                ctx.strokeRect(10.6 * u, 5.2 * u, 6.2 * u, 9.6 * u)
                ctx.beginPath()
                ctx.moveTo(9.4 * u, 10 * u); ctx.lineTo(10.6 * u, 10 * u)
                ctx.stroke()
            } else if (root.name === "captions") {
                ctx.strokeRect(3 * u, 4.8 * u, 14 * u, 10.4 * u)
                ctx.beginPath()
                ctx.moveTo(5.8 * u, 10.5 * u); ctx.lineTo(10.2 * u, 10.5 * u)
                ctx.moveTo(12 * u, 10.5 * u); ctx.lineTo(14.2 * u, 10.5 * u)
                ctx.moveTo(5.8 * u, 12.8 * u); ctx.lineTo(13.6 * u, 12.8 * u)
                ctx.stroke()
            } else if (root.name === "pano360" || root.name === "globe") {
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 6.6 * u, 0, Math.PI * 2)
                ctx.stroke()
                ctx.beginPath()
                ctx.ellipse(10 * u, 10 * u, 3.1 * u, 6.6 * u, 0, 0, Math.PI * 2)
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(3.6 * u, 10 * u); ctx.lineTo(16.4 * u, 10 * u)
                ctx.stroke()
            } else if (root.name === "settings" || root.name === "sliders") {
                ctx.beginPath()
                ctx.moveTo(4 * u, 6 * u); ctx.lineTo(16 * u, 6 * u)
                ctx.moveTo(4 * u, 10 * u); ctx.lineTo(16 * u, 10 * u)
                ctx.moveTo(4 * u, 14 * u); ctx.lineTo(16 * u, 14 * u)
                ctx.stroke()
                ctx.beginPath()
                ctx.arc(7.5 * u, 6 * u, 1.5 * u, 0, Math.PI * 2)
                ctx.arc(13 * u, 10 * u, 1.5 * u, 0, Math.PI * 2)
                ctx.arc(9 * u, 14 * u, 1.5 * u, 0, Math.PI * 2)
                ctx.fill()
            } else if (root.name === "split" || root.name === "scissors") {
                ctx.beginPath()
                ctx.arc(6 * u, 6.5 * u, 2.0 * u, 0, Math.PI * 2)
                ctx.arc(6 * u, 13.5 * u, 2.0 * u, 0, Math.PI * 2)
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(7.8 * u, 7.6 * u); ctx.lineTo(16 * u, 14 * u)
                ctx.moveTo(7.8 * u, 12.4 * u); ctx.lineTo(16 * u, 6 * u)
                ctx.stroke()
            } else if (root.name === "trash") {
                ctx.beginPath()
                ctx.moveTo(4.5 * u, 6 * u); ctx.lineTo(15.5 * u, 6 * u)
                ctx.moveTo(8 * u, 6 * u); ctx.lineTo(8 * u, 4 * u); ctx.lineTo(12 * u, 4 * u); ctx.lineTo(12 * u, 6 * u)
                ctx.stroke()
                ctx.strokeRect(5.8 * u, 6 * u, 8.4 * u, 10 * u)
            } else if (root.name === "duplicate") {
                ctx.strokeRect(6.5 * u, 6.5 * u, 9.2 * u, 9.2 * u)
                ctx.beginPath()
                ctx.moveTo(6.5 * u, 13.2 * u); ctx.lineTo(4.3 * u, 13.2 * u); ctx.lineTo(4.3 * u, 4.3 * u); ctx.lineTo(13.2 * u, 4.3 * u); ctx.lineTo(13.2 * u, 6.5 * u)
                ctx.stroke()
            } else if (root.name === "magnet") {
                ctx.beginPath()
                ctx.moveTo(5.5 * u, 4.5 * u); ctx.lineTo(5.5 * u, 10.5 * u)
                ctx.arc(10 * u, 10.5 * u, 4.5 * u, Math.PI, 0, true)
                ctx.lineTo(14.5 * u, 4.5 * u)
                ctx.stroke()
            } else if (root.name === "bookmark") {
                ctx.beginPath()
                ctx.moveTo(6 * u, 4 * u); ctx.lineTo(14 * u, 4 * u); ctx.lineTo(14 * u, 16 * u)
                ctx.lineTo(10 * u, 13 * u); ctx.lineTo(6 * u, 16 * u); ctx.closePath()
                ctx.stroke()
            } else if (root.name === "undo") {
                ctx.beginPath()
                ctx.moveTo(7 * u, 6 * u); ctx.lineTo(4 * u, 9 * u); ctx.lineTo(7 * u, 12 * u)
                ctx.moveTo(4.5 * u, 9 * u); ctx.lineTo(12.5 * u, 9 * u)
                ctx.arc(12.5 * u, 12 * u, 3 * u, -Math.PI / 2, Math.PI / 2, false)
                ctx.lineTo(9 * u, 15 * u)
                ctx.stroke()
            } else if (root.name === "redo") {
                ctx.beginPath()
                ctx.moveTo(13 * u, 6 * u); ctx.lineTo(16 * u, 9 * u); ctx.lineTo(13 * u, 12 * u)
                ctx.moveTo(15.5 * u, 9 * u); ctx.lineTo(7.5 * u, 9 * u)
                ctx.arc(7.5 * u, 12 * u, 3 * u, -Math.PI / 2, Math.PI / 2, true)
                ctx.lineTo(11 * u, 15 * u)
                ctx.stroke()
            } else if (root.name === "eye") {
                ctx.beginPath()
                ctx.moveTo(3 * u, 10 * u)
                ctx.quadraticCurveTo(10 * u, 4 * u, 17 * u, 10 * u)
                ctx.quadraticCurveTo(10 * u, 16 * u, 3 * u, 10 * u)
                ctx.stroke()
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 2.1 * u, 0, Math.PI * 2)
                ctx.stroke()
            } else if (root.name === "lock") {
                ctx.strokeRect(5 * u, 9.2 * u, 10 * u, 7 * u)
                ctx.beginPath()
                ctx.arc(10 * u, 9.2 * u, 3.2 * u, Math.PI, 0)
                ctx.stroke()
            } else if (root.name === "target" || root.name === "track") {
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 6 * u, 0, Math.PI * 2)
                ctx.stroke()
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 2.2 * u, 0, Math.PI * 2)
                ctx.fill()
                ctx.beginPath()
                ctx.moveTo(10 * u, 2.5 * u); ctx.lineTo(10 * u, 5 * u)
                ctx.moveTo(10 * u, 15 * u); ctx.lineTo(10 * u, 17.5 * u)
                ctx.moveTo(2.5 * u, 10 * u); ctx.lineTo(5 * u, 10 * u)
                ctx.moveTo(15 * u, 10 * u); ctx.lineTo(17.5 * u, 10 * u)
                ctx.stroke()
            } else if (root.name === "mask") {
                ctx.strokeRect(3.5 * u, 4.5 * u, 13 * u, 11 * u)
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 3.3 * u, 0, Math.PI * 2)
                ctx.stroke()
            } else if (root.name === "transform") {
                ctx.strokeRect(5.5 * u, 5.5 * u, 9 * u, 9 * u)
                ctx.fillRect(4 * u, 4 * u, 2.8 * u, 2.8 * u)
                ctx.fillRect(13.2 * u, 4 * u, 2.8 * u, 2.8 * u)
                ctx.fillRect(4 * u, 13.2 * u, 2.8 * u, 2.8 * u)
                ctx.fillRect(13.2 * u, 13.2 * u, 2.8 * u, 2.8 * u)
            } else if (root.name === "sun") {
                ctx.beginPath()
                ctx.arc(10 * u, 10 * u, 3.4 * u, 0, Math.PI * 2)
                ctx.stroke()
                for (var a = 0; a < 8; ++a) {
                    var rad = a * Math.PI / 4
                    ctx.beginPath()
                    ctx.moveTo(10 * u + Math.cos(rad) * 5.2 * u, 10 * u + Math.sin(rad) * 5.2 * u)
                    ctx.lineTo(10 * u + Math.cos(rad) * 6.8 * u, 10 * u + Math.sin(rad) * 6.8 * u)
                    ctx.stroke()
                }
            } else if (root.name === "moon") {
                ctx.beginPath()
                ctx.arc(10.5 * u, 10 * u, 5.8 * u, 0.35 * Math.PI, 1.75 * Math.PI)
                ctx.quadraticCurveTo(8.5 * u, 10 * u, 12.6 * u, 15.2 * u)
                ctx.stroke()
            } else if (root.name === "export") {
                ctx.beginPath()
                ctx.moveTo(10 * u, 13 * u); ctx.lineTo(10 * u, 4 * u)
                ctx.moveTo(6.5 * u, 7.5 * u); ctx.lineTo(10 * u, 4 * u); ctx.lineTo(13.5 * u, 7.5 * u)
                ctx.moveTo(4.5 * u, 12.5 * u); ctx.lineTo(4.5 * u, 15.5 * u); ctx.lineTo(15.5 * u, 15.5 * u); ctx.lineTo(15.5 * u, 12.5 * u)
                ctx.stroke()
            } else if (root.name === "speed") {
                ctx.beginPath()
                ctx.arc(10 * u, 11.5 * u, 6.2 * u, Math.PI, 0)
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(10 * u, 11.5 * u); ctx.lineTo(13.8 * u, 7.5 * u)
                ctx.stroke()
            } else if (root.name === "keyframe" || root.name === "diamond") {
                ctx.beginPath()
                ctx.moveTo(10 * u, 4 * u); ctx.lineTo(16 * u, 10 * u); ctx.lineTo(10 * u, 16 * u); ctx.lineTo(4 * u, 10 * u); ctx.closePath()
                ctx.stroke()
            } else if (root.name === "curve") {
                ctx.beginPath()
                ctx.moveTo(4 * u, 15 * u)
                ctx.bezierCurveTo(9 * u, 15 * u, 11 * u, 5 * u, 16 * u, 5 * u)
                ctx.stroke()
            } else if (root.name === "plus") {
                ctx.beginPath()
                ctx.moveTo(10 * u, 4.5 * u); ctx.lineTo(10 * u, 15.5 * u)
                ctx.moveTo(4.5 * u, 10 * u); ctx.lineTo(15.5 * u, 10 * u)
                ctx.stroke()
            } else if (root.name === "minus") {
                ctx.beginPath()
                ctx.moveTo(4.5 * u, 10 * u); ctx.lineTo(15.5 * u, 10 * u)
                ctx.stroke()
            } else if (root.name === "chevronDown") {
                ctx.beginPath()
                ctx.moveTo(5.5 * u, 7.8 * u); ctx.lineTo(10 * u, 12.4 * u); ctx.lineTo(14.5 * u, 7.8 * u)
                ctx.stroke()
            } else if (root.name === "layers") {
                ctx.beginPath()
                ctx.moveTo(10 * u, 4.2 * u); ctx.lineTo(16.5 * u, 7.8 * u); ctx.lineTo(10 * u, 11.4 * u); ctx.lineTo(3.5 * u, 7.8 * u); ctx.closePath()
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(3.5 * u, 11.8 * u); ctx.lineTo(10 * u, 15.4 * u); ctx.lineTo(16.5 * u, 11.8 * u)
                ctx.stroke()
            } else if (root.name === "grid") {
                ctx.strokeRect(3.5 * u, 3.5 * u, 13 * u, 13 * u)
                ctx.beginPath()
                ctx.moveTo(7.8 * u, 3.5 * u); ctx.lineTo(7.8 * u, 16.5 * u)
                ctx.moveTo(12.2 * u, 3.5 * u); ctx.lineTo(12.2 * u, 16.5 * u)
                ctx.moveTo(3.5 * u, 7.8 * u); ctx.lineTo(16.5 * u, 7.8 * u)
                ctx.moveTo(3.5 * u, 12.2 * u); ctx.lineTo(16.5 * u, 12.2 * u)
                ctx.stroke()
            } else if (root.name === "fullscreen") {
                ctx.beginPath()
                ctx.moveTo(4 * u, 7.5 * u); ctx.lineTo(4 * u, 4 * u); ctx.lineTo(7.5 * u, 4 * u)
                ctx.moveTo(12.5 * u, 4 * u); ctx.lineTo(16 * u, 4 * u); ctx.lineTo(16 * u, 7.5 * u)
                ctx.moveTo(16 * u, 12.5 * u); ctx.lineTo(16 * u, 16 * u); ctx.lineTo(12.5 * u, 16 * u)
                ctx.moveTo(7.5 * u, 16 * u); ctx.lineTo(4 * u, 16 * u); ctx.lineTo(4 * u, 12.5 * u)
                ctx.stroke()
            } else if (root.name === "stepBack") {
                ctx.beginPath()
                ctx.moveTo(5.5 * u, 5 * u); ctx.lineTo(5.5 * u, 15 * u)
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(14.5 * u, 5.2 * u); ctx.lineTo(7.8 * u, 10 * u); ctx.lineTo(14.5 * u, 14.8 * u); ctx.closePath()
                ctx.fill()
            } else if (root.name === "stepForward") {
                ctx.beginPath()
                ctx.moveTo(14.5 * u, 5 * u); ctx.lineTo(14.5 * u, 15 * u)
                ctx.stroke()
                ctx.beginPath()
                ctx.moveTo(5.5 * u, 5.2 * u); ctx.lineTo(12.2 * u, 10 * u); ctx.lineTo(5.5 * u, 14.8 * u); ctx.closePath()
                ctx.fill()
            } else if (root.name === "blend") {
                ctx.beginPath()
                ctx.arc(8.2 * u, 10 * u, 4.5 * u, 0, Math.PI * 2)
                ctx.stroke()
                ctx.beginPath()
                ctx.arc(11.8 * u, 10 * u, 4.5 * u, 0, Math.PI * 2)
                ctx.stroke()
            }
            ctx.restore()
        }
    }
}
