// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Shapes
import PanoWorkbench

Rectangle {
    id: root

    property var controller
    property int activeTab: 0 // 0=取景, 1=拼接, 2=调色, 3=导出
    property int lastEditTab: 0

    signal exportFileRequested()
    signal resourceFolderRequested()

    width: Theme.inspectorWidth
    color: Theme.panelBg

    // Left hairline
    Rectangle {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.left: parent.left
        width: 1
        color: Theme.hairline
    }

    function openExport() {
        if (activeTab !== 3) lastEditTab = activeTab
        activeTab = 3
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.leftMargin: 1
        spacing: 0

        // Colocated Mode Tabs directly above their controls
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: 44

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                anchors.topMargin: 6
                anchors.bottomMargin: 6
                spacing: 4

                Repeater {
                    model: ["取景", "拼接", "调色"]
                    delegate: Rectangle {
                        required property string modelData
                        required property int index
                        readonly property bool selected: root.activeTab === index
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: Theme.radiusMd
                        color: selected ? Theme.surfaceHover : (tMa.containsMouse ? "#181b24" : "transparent")

                        Text {
                            anchors.centerIn: parent
                            text: modelData
                            color: selected ? Theme.textPrimary : Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 12
                            font.weight: selected ? Font.DemiBold : Font.Medium
                        }

                        MouseArea {
                            id: tMa
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                root.activeTab = index
                                root.lastEditTab = index
                            }
                        }
                    }
                }
            }

            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Theme.hairline
            }
        }

        // Scrollable Inspector Body
        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            contentWidth: width
            contentHeight: paneStack.implicitHeight + 28
            boundsBehavior: Flickable.StopAtBounds

            Item {
                id: paneStack
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 16
                implicitHeight: Math.max(
                    reframePane.visible ? reframePane.implicitHeight : 0,
                    stitchPane.visible ? stitchPane.implicitHeight : 0,
                    colorPane.visible ? colorPane.implicitHeight : 0,
                    exportPane.visible ? exportPane.implicitHeight : 0
                )

                // ================= PANE 0: REFRAME =================
                Column {
                    id: reframePane
                    visible: root.activeTab === 0
                    width: parent.width
                    spacing: 16

                    // Reframing Track Mode (Keyframe vs IMU Movement-Direction Follow)
                    Column {
                        width: parent.width
                        spacing: 10

                        Text {
                            text: "取景模式"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }

                        Row {
                            width: parent.width
                            spacing: 6
                            readonly property real bw: (width - 12) / 3

                            Rectangle {
                                readonly property bool act: !root.controller || root.controller.reframeTrackMode === 0
                                width: parent.bw; height: 32; radius: Theme.radiusMd
                                color: act ? Theme.primarySoft : Theme.surfaceBg
                                border.width: 1; border.color: act ? Theme.primary : Theme.hairline
                                Text {
                                    anchors.centerIn: parent
                                    text: "关键帧"
                                    color: parent.act ? Theme.textPrimary : Theme.textSecondary
                                    font.family: Theme.fontSans
                                    font.pixelSize: 12
                                    font.weight: parent.act ? Font.DemiBold : Font.Normal
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.reframeTrackMode = 0
                                }
                            }

                            Rectangle {
                                readonly property bool available: root.controller && root.controller.hasImuTrack
                                readonly property bool act: root.controller && root.controller.reframeTrackMode === 1
                                width: parent.bw; height: 32; radius: Theme.radiusMd
                                opacity: available ? 1.0 : 0.45
                                color: act ? "#2410b981" : Theme.surfaceBg
                                border.width: 1; border.color: act ? Theme.success : Theme.hairline
                                Row {
                                    anchors.centerIn: parent
                                    spacing: 5
                                    Rectangle {
                                        visible: parent.parent.act
                                        width: 5; height: 5; radius: 2.5
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: Theme.success
                                    }
                                    Text {
                                        text: "移动跟随"
                                        color: parent.parent.act ? Theme.textPrimary : Theme.textSecondary
                                        font.family: Theme.fontSans
                                        font.pixelSize: 12
                                        font.weight: parent.parent.act ? Font.DemiBold : Font.Normal
                                    }
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: parent.available ? Qt.PointingHandCursor : Qt.ArrowCursor
                                    onClicked: if (parent.available) root.controller.reframeTrackMode = 1
                                }
                            }

                            Rectangle {
                                readonly property bool available: root.controller && root.controller.hasClips
                                readonly property bool act: root.controller && root.controller.reframeTrackMode === 2
                                width: parent.bw; height: 32; radius: Theme.radiusMd
                                opacity: available ? 1.0 : 0.45
                                color: act ? "#2438bdf8" : Theme.surfaceBg
                                border.width: 1; border.color: act ? "#38bdf8" : Theme.hairline
                                Row {
                                    anchors.centerIn: parent
                                    spacing: 5
                                    Rectangle {
                                        visible: parent.parent.act
                                        width: 5; height: 5; radius: 2.5
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: "#38bdf8"
                                    }
                                    Text {
                                        text: "主体跟踪"
                                        color: parent.parent.act ? Theme.textPrimary : Theme.textSecondary
                                        font.family: Theme.fontSans
                                        font.pixelSize: 12
                                        font.weight: parent.parent.act ? Font.DemiBold : Font.Normal
                                    }
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: parent.available ? Qt.PointingHandCursor : Qt.ArrowCursor
                                    onClicked: if (parent.available) root.controller.reframeTrackMode = 2
                                }
                            }
                        }

                        // Subject Bounding-Box Tracking & Follow Composition controls (Mode 2)
                        Column {
                            visible: root.controller && root.controller.reframeTrackMode === 2
                            width: parent.width
                            spacing: 10
                            topPadding: 2

                            // CoreML 80-Class + Re-ID Capability & Locked Class Pill
                            Item {
                                width: parent.width
                                height: 20

                                Row {
                                    anchors.left: parent.left
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 5
                                    Rectangle {
                                        width: 6; height: 6; radius: 3
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: (root.controller && root.controller.hasCoreMlTracking) ? Theme.success : Theme.textMuted
                                    }
                                    Text {
                                        text: (root.controller && root.controller.hasCoreMlTracking)
                                              ? "CoreML 80类检测 + Re-ID"
                                              : "通用外观球面跟踪"
                                        color: (root.controller && root.controller.hasCoreMlTracking) ? "#6ee7b7" : Theme.textMuted
                                        font.family: Theme.fontSans
                                        font.pixelSize: 10
                                        font.weight: Font.Medium
                                        anchors.verticalCenter: parent.verticalCenter
                                    }
                                }

                                Rectangle {
                                    visible: root.controller && root.controller.hasSubjectTrack && root.controller.subjectTargetLabel !== ""
                                    anchors.right: parent.right
                                    anchors.verticalCenter: parent.verticalCenter
                                    height: 18
                                    width: subjClsTag.implicitWidth + 10
                                    radius: 4
                                    color: "#2238bdf8"
                                    border.width: 1
                                    border.color: "#6638bdf8"
                                    Text {
                                        id: subjClsTag
                                        anchors.centerIn: parent
                                        text: root.controller ? root.controller.subjectTargetLabel : ""
                                        color: "#7dd3fc"
                                        font.family: Theme.fontSans
                                        font.pixelSize: 10
                                        font.weight: Font.DemiBold
                                    }
                                }
                            }

                            // Primary Action Row: Box Select / Stop Tracking / Clear
                            Row {
                                width: parent.width
                                spacing: 6

                                Rectangle {
                                    readonly property bool tracking: root.controller && root.controller.subjectTrackStatus === 1
                                    readonly property bool selecting: root.controller && root.controller.subjectSelectActive
                                    readonly property bool hasTrack: root.controller && root.controller.hasSubjectTrack
                                    width: hasTrack && !tracking ? (parent.width - 58) : parent.width
                                    height: 32
                                    radius: Theme.radiusMd
                                    color: tracking ? "#24ef4444"
                                           : (selecting ? "#3038bdf8" : (selBtnMa.containsMouse ? "#2838bdf8" : "#1c38bdf8"))
                                    border.width: 1
                                    border.color: tracking ? Theme.danger : "#38bdf8"

                                    // Live tracking progress fill bar
                                    Rectangle {
                                        visible: parent.tracking
                                        anchors.left: parent.left
                                        anchors.top: parent.top
                                        anchors.bottom: parent.bottom
                                        width: parent.width * Math.max(0.04, Math.min(1.0, root.controller ? root.controller.subjectTrackProgress : 0.0))
                                        radius: Theme.radiusMd
                                        color: "#2238bdf8"
                                    }

                                    Text {
                                        anchors.centerIn: parent
                                        text: parent.tracking
                                              ? ("停止跟踪 (" + Math.round((root.controller ? root.controller.subjectTrackProgress : 0) * 100) + "%)")
                                              : (parent.selecting ? "点击目标或框选… (取消)"
                                                                  : (parent.hasTrack ? "重新选择主体" : "识别 / 框选主体"))
                                        color: parent.tracking ? "#fca5a5" : "#e0f2fe"
                                        font.family: Theme.fontSans
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                    }

                                    MouseArea {
                                        id: selBtnMa
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            if (!root.controller) return
                                            if (parent.tracking) {
                                                root.controller.stopSubjectTracking()
                                            } else if (parent.selecting) {
                                                root.controller.cancelSubjectSelection()
                                            } else {
                                                root.controller.startSubjectSelection()
                                            }
                                        }
                                    }
                                }

                                Rectangle {
                                    visible: root.controller && root.controller.hasSubjectTrack && root.controller.subjectTrackStatus !== 1
                                    width: 52
                                    height: 32
                                    radius: Theme.radiusMd
                                    color: clrSubjMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                                    border.width: 1
                                    border.color: Theme.hairline
                                    Text {
                                        anchors.centerIn: parent
                                        text: "清除"
                                        color: Theme.textSecondary
                                        font.family: Theme.fontSans
                                        font.pixelSize: 11
                                    }
                                    MouseArea {
                                        id: clrSubjMa
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: if (root.controller) root.controller.clearSubjectTrack()
                                    }
                                }
                            }

                            // Framing Composition Presets: Left-Third / Center / Right-Third
                            Column {
                                width: parent.width
                                spacing: 6

                                Text {
                                    text: "构图位置"
                                    color: Theme.textMuted
                                    font.family: Theme.fontSans
                                    font.pixelSize: 11
                                }

                                Row {
                                    width: parent.width
                                    spacing: 6
                                    readonly property real fw: (width - 12) / 3

                                    Repeater {
                                        model: [
                                            { label: "左三分", mode: 1 },
                                            { label: "居中",   mode: 0 },
                                            { label: "右三分", mode: 2 }
                                        ]
                                        delegate: Rectangle {
                                            required property var modelData
                                            readonly property bool act: root.controller && root.controller.subjectFramingMode === modelData.mode
                                            width: parent.fw
                                            height: 28
                                            radius: Theme.radiusSm
                                            color: act ? "#2438bdf8" : Theme.surfaceBg
                                            border.width: 1
                                            border.color: act ? "#38bdf8" : Theme.hairline
                                            Text {
                                                anchors.centerIn: parent
                                                text: modelData.label
                                                color: parent.act ? Theme.textPrimary : Theme.textSecondary
                                                font.family: Theme.fontSans
                                                font.pixelSize: 11
                                                font.weight: parent.act ? Font.DemiBold : Font.Normal
                                            }
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: if (root.controller) root.controller.subjectFramingMode = modelData.mode
                                            }
                                        }
                                    }
                                }
                            }

                            BipolarSlider {
                                width: parent.width
                                label: "平滑度"
                                from: 0; to: 100
                                defaultValue: 55
                                bipolar: false; showSign: false; suffix: "%"
                                value: root.controller ? root.controller.subjectSmoothness : 55
                                onMoved: function(v) { if (root.controller) root.controller.subjectSmoothness = Math.round(v) }
                            }

                            ToggleSwitch {
                                width: parent.width
                                label: "跟随俯仰"
                                checked: root.controller ? root.controller.subjectFollowPitch : true
                                onToggled: function(c) { if (root.controller) root.controller.subjectFollowPitch = c }
                            }

                            ToggleSwitch {
                                width: parent.width
                                label: "自动变焦"
                                checked: root.controller ? root.controller.subjectAutoZoom : false
                                onToggled: function(c) { if (root.controller) root.controller.subjectAutoZoom = c }
                            }

                            ToggleSwitch {
                                width: parent.width
                                label: "显示跟踪框"
                                checked: root.controller ? root.controller.showSubjectBox : true
                                onToggled: function(c) { if (root.controller) root.controller.showSubjectBox = c }
                            }

                            Item {
                                width: parent.width
                                height: 26

                                Row {
                                    anchors.left: parent.left
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 6
                                    Rectangle {
                                        width: 6; height: 6; radius: 3
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: (root.controller && root.controller.hasSubjectTrack) ? "#38bdf8" : Theme.textMuted
                                    }
                                    Text {
                                        text: root.controller ? root.controller.subjectStatusText : ""
                                        color: Theme.textSecondary
                                        font.family: Theme.fontMono
                                        font.pixelSize: 11
                                        anchors.verticalCenter: parent.verticalCenter
                                    }
                                }

                                Row {
                                    anchors.right: parent.right
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 6

                                    Rectangle {
                                        visible: root.controller && root.controller.hasSubjectOffset
                                        height: 24
                                        width: rstSubjOffTxt.implicitWidth + 12
                                        radius: Theme.radiusSm
                                        color: rstSubjOffMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                                        border.width: 1
                                        border.color: Theme.hairline
                                        Text {
                                            id: rstSubjOffTxt
                                            anchors.centerIn: parent
                                            text: "归正"
                                            color: Theme.textSecondary
                                            font.family: Theme.fontSans
                                            font.pixelSize: 11
                                        }
                                        MouseArea {
                                            id: rstSubjOffMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: if (root.controller) root.controller.resetSubjectOffset()
                                        }
                                    }

                                    Rectangle {
                                        readonly property bool canBake: root.controller && root.controller.hasSubjectTrack
                                        height: 24
                                        width: bakeSubjTxt.implicitWidth + 14
                                        radius: Theme.radiusSm
                                        opacity: canBake ? 1.0 : 0.45
                                        color: bakeSubjMa.containsMouse && canBake ? Theme.surfaceHover : Theme.surfaceBg
                                        border.width: 1
                                        border.color: Theme.hairline
                                        Text {
                                            id: bakeSubjTxt
                                            anchors.centerIn: parent
                                            text: "转为关键帧"
                                            color: Theme.textSecondary
                                            font.family: Theme.fontSans
                                            font.pixelSize: 11
                                        }
                                        MouseArea {
                                            id: bakeSubjMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: parent.canBake ? Qt.PointingHandCursor : Qt.ArrowCursor
                                            onClicked: if (parent.canBake) root.controller.bakeSubjectTrackToKeyframes()
                                        }
                                    }
                                }
                            }
                        }

                        // IMU Movement-Direction Follow controls (Per-Axis Yaw / Pitch / Roll Smoothness & Scene Presets)
                        Column {
                            visible: root.controller && root.controller.reframeTrackMode === 1
                            width: parent.width
                            spacing: 10
                            topPadding: 2

                            // Scene Presets: Walk / Cycling Cornering / FPV Lock
                            Column {
                                width: parent.width
                                spacing: 6

                                Text {
                                    text: "跟随场景预设"
                                    color: Theme.textMuted
                                    font.family: Theme.fontSans
                                    font.pixelSize: 11
                                }

                                Row {
                                    width: parent.width
                                    spacing: 6
                                    readonly property real pw: (width - 12) / 3

                                    Repeater {
                                        model: [
                                            { label: "稳像漫步", id: 0 },
                                            { label: "骑行过弯", id: 1 },
                                            { label: "FPV 锁定", id: 2 }
                                        ]
                                        delegate: Rectangle {
                                            required property var modelData
                                            readonly property bool act: root.controller && root.controller.imuPreset === modelData.id
                                            width: parent.pw
                                            height: 28
                                            radius: Theme.radiusSm
                                            color: act ? "#2410b981" : Theme.surfaceBg
                                            border.width: 1
                                            border.color: act ? Theme.success : Theme.hairline
                                            Text {
                                                anchors.centerIn: parent
                                                text: modelData.label
                                                color: parent.act ? Theme.textPrimary : Theme.textSecondary
                                                font.family: Theme.fontSans
                                                font.pixelSize: 11
                                                font.weight: parent.act ? Font.DemiBold : Font.Normal
                                            }
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: if (root.controller) root.controller.applyImuPreset(modelData.id)
                                            }
                                        }
                                    }
                                }
                            }

                            BipolarSlider {
                                width: parent.width
                                label: "偏航平滑 (Yaw)"
                                from: 0; to: 100
                                defaultValue: 60
                                bipolar: false; showSign: false; suffix: "%"
                                value: root.controller ? root.controller.imuYawSmoothness : 60
                                onMoved: function(v) { if (root.controller) root.controller.imuYawSmoothness = Math.round(v) }
                            }

                            ToggleSwitch {
                                width: parent.width
                                label: "跟随俯仰 (Pitch)"
                                checked: root.controller ? root.controller.imuFollowPitch : false
                                onToggled: function(c) { if (root.controller) root.controller.imuFollowPitch = c }
                            }

                            BipolarSlider {
                                width: parent.width
                                opacity: (root.controller && root.controller.imuFollowPitch) ? 1.0 : 0.45
                                label: "俯仰平滑 (Pitch)"
                                from: 0; to: 100
                                defaultValue: 80
                                bipolar: false; showSign: false; suffix: "%"
                                value: root.controller ? root.controller.imuPitchSmoothness : 80
                                onMoved: function(v) { if (root.controller) root.controller.imuPitchSmoothness = Math.round(v) }
                            }

                            ToggleSwitch {
                                width: parent.width
                                label: "跟随横滚 (压弯 Roll)"
                                checked: root.controller ? root.controller.imuFollowRoll : false
                                onToggled: function(c) { if (root.controller) root.controller.imuFollowRoll = c }
                            }

                            BipolarSlider {
                                width: parent.width
                                opacity: (root.controller && root.controller.imuFollowRoll) ? 1.0 : 0.45
                                label: "横滚平滑 (Roll)"
                                from: 0; to: 100
                                defaultValue: 85
                                bipolar: false; showSign: false; suffix: "%"
                                value: root.controller ? root.controller.imuRollSmoothness : 85
                                onMoved: function(v) { if (root.controller) root.controller.imuRollSmoothness = Math.round(v) }
                            }

                            ToggleSwitch {
                                width: parent.width
                                label: "反向 180°"
                                checked: root.controller ? root.controller.imuReverse : false
                                onToggled: function(c) { if (root.controller) root.controller.imuReverse = c }
                            }

                            Item {
                                width: parent.width
                                height: 26

                                Row {
                                    anchors.left: parent.left
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 6
                                    Rectangle {
                                        width: 6; height: 6; radius: 3
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: (root.controller && root.controller.hasImuTrack) ? Theme.success : Theme.textMuted
                                    }
                                    Text {
                                        text: root.controller ? root.controller.imuFollowStatusText : ""
                                        color: Theme.textSecondary
                                        font.family: Theme.fontMono
                                        font.pixelSize: 11
                                        anchors.verticalCenter: parent.verticalCenter
                                    }
                                }

                                Row {
                                    anchors.right: parent.right
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 6

                                    Rectangle {
                                        visible: root.controller && root.controller.hasImuOffset
                                        height: 24
                                        width: rstOffTxt.implicitWidth + 12
                                        radius: Theme.radiusSm
                                        color: rstOffMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                                        border.width: 1
                                        border.color: Theme.hairline
                                        Text {
                                            id: rstOffTxt
                                            anchors.centerIn: parent
                                            text: "归正"
                                            color: Theme.textSecondary
                                            font.family: Theme.fontSans
                                            font.pixelSize: 11
                                        }
                                        MouseArea {
                                            id: rstOffMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: if (root.controller) root.controller.resetImuOffset()
                                        }
                                    }

                                    Rectangle {
                                        readonly property bool canBake: root.controller && root.controller.hasImuTrack
                                        height: 24
                                        width: bakeTxt.implicitWidth + 14
                                        radius: Theme.radiusSm
                                        opacity: canBake ? 1.0 : 0.45
                                        color: bakeMa.containsMouse && canBake ? Theme.surfaceHover : Theme.surfaceBg
                                        border.width: 1
                                        border.color: Theme.hairline
                                        Text {
                                            id: bakeTxt
                                            anchors.centerIn: parent
                                            text: "转为关键帧"
                                            color: Theme.textSecondary
                                            font.family: Theme.fontSans
                                            font.pixelSize: 11
                                        }
                                        MouseArea {
                                            id: bakeMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: parent.canBake ? Qt.PointingHandCursor : Qt.ArrowCursor
                                            onClicked: if (parent.canBake) root.controller.bakeImuTrackToKeyframes()
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    // Projection Presets (matched 1:1 with ReframeProjection)
                    Column {
                        width: parent.width
                        spacing: 10

                        Item {
                            width: parent.width
                            height: 16
                            Text {
                                anchors.left: parent.left
                                text: "视角"
                                color: Theme.textSecondary
                                font.family: Theme.fontSans
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                            }
                            Rectangle {
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                width: 22; height: 22; radius: 4
                                color: rstMa.containsMouse ? Theme.surfaceHover : "transparent"
                                Shape {
                                    width: 12; height: 12; anchors.centerIn: parent
                                    preferredRendererType: Shape.CurveRenderer
                                    ShapePath {
                                        strokeColor: rstMa.containsMouse ? Theme.textPrimary : Theme.textSecondary
                                        strokeWidth: 1.5; fillColor: "transparent"; capStyle: ShapePath.RoundCap
                                        PathSvg { path: "M 2 6 A 4.5 4.5 0 1 0 3.3 2.8 L 2 4 M 2 1.5 L 2 4 L 4.5 4" }
                                    }
                                }
                                MouseArea {
                                    id: rstMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.resetReframe()
                                }
                            }
                        }

                        Row {
                            width: parent.width
                            spacing: 6
                            readonly property real tileW: (width - 18) / 4

                            ProjectionTile {
                                width: parent.tileW; kind: 0; label: "广角"
                                active: root.controller && root.controller.projectionPreset === 0
                                onClicked: if (root.controller) root.controller.projectionPreset = 0
                            }
                            ProjectionTile {
                                width: parent.tileW; kind: 1; label: "线性"
                                active: root.controller && root.controller.projectionPreset === 1
                                onClicked: if (root.controller) root.controller.projectionPreset = 1
                            }
                            ProjectionTile {
                                width: parent.tileW; kind: 2; label: "超广"
                                active: root.controller && root.controller.projectionPreset === 2
                                onClicked: if (root.controller) root.controller.projectionPreset = 2
                            }
                            ProjectionTile {
                                width: parent.tileW; kind: 3; label: "小行星"
                                active: root.controller && root.controller.projectionPreset === 3
                                onClicked: if (root.controller) root.controller.projectionPreset = 3
                            }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    // Camera Attitude Sliders
                    Column {
                        width: parent.width
                        spacing: 10

                        Text {
                            text: "姿态"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }

                        BipolarSlider {
                            width: parent.width
                            label: "偏航"
                            from: -180; to: 180
                            defaultValue: root.controller ? root.controller.refYaw : 0
                            bipolar: true; suffix: "°"
                            value: root.controller ? root.controller.yaw : 0
                            onMoved: function(v) { if (root.controller) root.controller.yaw = v }
                        }

                        BipolarSlider {
                            width: parent.width
                            label: "俯仰"
                            from: -180; to: 180
                            defaultValue: root.controller ? root.controller.refPitch : 0
                            bipolar: true; suffix: "°"
                            value: root.controller ? root.controller.pitch : 0
                            onMoved: function(v) { if (root.controller) root.controller.pitch = v }
                        }

                        BipolarSlider {
                            width: parent.width
                            label: "滚转"
                            from: -180; to: 180
                            defaultValue: root.controller ? root.controller.refRoll : 0
                            bipolar: true; suffix: "°"
                            value: root.controller ? root.controller.roll : 0
                            onMoved: function(v) { if (root.controller) root.controller.roll = v }
                        }

                        BipolarSlider {
                            width: parent.width
                            label: "视场"
                            from: 15; to: root.controller ? root.controller.maxFov : 165
                            defaultValue: 86; bipolar: false; showSign: false; suffix: "°"
                            value: root.controller ? root.controller.fov : 86
                            onMoved: function(v) { if (root.controller) root.controller.fov = v }
                        }
                    }

                    Rectangle {
                        visible: !root.controller || root.controller.reframeTrackMode === 0
                        width: parent.width; height: 1; color: Theme.hairlineSubtle
                    }

                    // Easing Curve Picker (Keyframe mode only)
                    Column {
                        visible: !root.controller || root.controller.reframeTrackMode === 0
                        width: parent.width
                        spacing: 10

                        Text {
                            text: "过渡"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }

                        Row {
                            width: parent.width
                            spacing: 8
                            readonly property real bw: (width - 16) / 3

                            EasingButton {
                                width: parent.bw; kind: 0
                                active: root.controller && root.controller.easingMode === 0
                                onClicked: if (root.controller) root.controller.easingMode = 0
                            }
                            EasingButton {
                                width: parent.bw; kind: 1
                                active: root.controller && root.controller.easingMode === 1
                                onClicked: if (root.controller) root.controller.easingMode = 1
                            }
                            EasingButton {
                                width: parent.bw; kind: 2
                                active: root.controller && root.controller.easingMode === 2
                                onClicked: if (root.controller) root.controller.easingMode = 2
                            }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    // Core Stabilization Quick Toggles
                    Column {
                        width: parent.width
                        spacing: 8

                        ToggleSwitch {
                            width: parent.width
                            label: "地平线锁定"
                            checked: root.controller ? root.controller.horizonLock : true
                            onToggled: function(c) { if (root.controller) root.controller.horizonLock = c }
                        }
                        ToggleSwitch {
                            width: parent.width
                            label: "防抖"
                            checked: root.controller ? root.controller.stabilize : true
                            onToggled: function(c) { if (root.controller) root.controller.stabilize = c }
                        }
                    }
                }

                // ================= PANE 1: STITCH =================
                Column {
                    id: stitchPane
                    visible: root.activeTab === 1
                    width: parent.width
                    spacing: 16

                    Column {
                        width: parent.width
                        spacing: 10
                        Text { text: "算法"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }
                        Row {
                            width: parent.width; spacing: 6
                            readonly property real bw: (width - spacing * (stitchModes.count - 1)) / Math.max(1, stitchModes.count)
                            Repeater {
                                id: stitchModes
                                model: (root.controller && root.controller.smartStitchAvailable ? [{ label: "智能增强", mode: 3 }] : []).concat([
                                    { label: "高精度", mode: 2 },
                                    { label: "AI 光流", mode: 1 },
                                    { label: "光流", mode: 0 }
                                ])
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool act: root.controller && root.controller.stitchMode === modelData.mode
                                    width: parent.bw; height: 32; radius: Theme.radiusMd
                                    color: act ? Theme.primarySoft : Theme.surfaceBg
                                    border.width: 1; border.color: act ? Theme.primary : Theme.hairline
                                    Text { anchors.centerIn: parent; text: modelData.label; color: act ? Theme.textPrimary : Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 12; font.weight: act ? Font.DemiBold : Font.Normal }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: if (root.controller) root.controller.stitchMode = modelData.mode }
                                }
                            }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    Column {
                        width: parent.width
                        spacing: 8
                        Text { text: "增稳与光学"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }
                        ToggleSwitch {
                            width: parent.width; label: "防抖"
                            checked: root.controller ? root.controller.stabilize : true
                            onToggled: function(c) { if (root.controller) root.controller.stabilize = c }
                        }
                        ToggleSwitch {
                            width: parent.width; label: "地平线锁定"
                            checked: root.controller ? root.controller.horizonLock : true
                            onToggled: function(c) { if (root.controller) root.controller.horizonLock = c }
                        }
                        ToggleSwitch {
                            width: parent.width; label: "颜色补偿"
                            checked: root.controller ? root.controller.achromatization : true
                            onToggled: function(c) { if (root.controller) root.controller.achromatization = c }
                        }
                        ToggleSwitch {
                            width: parent.width; label: "GOP 跳眼加速"
                            checked: root.controller ? root.controller.gopSkip : true
                            onToggled: function(c) { if (root.controller) root.controller.gopSkip = c }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    Column {
                        width: parent.width
                        spacing: 10
                        Text { text: "检视"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }
                        Flow {
                            width: parent.width
                            spacing: 6
                            readonly property real bw3: (width - 12) / 3
                            readonly property real bw2: (width - 6) / 2
                            Repeater {
                                model: [
                                    { label: "实时", mode: 0, wide: false },
                                    { label: "成片", mode: 4, wide: false },
                                    { label: "接缝", mode: 1, wide: false },
                                    { label: "双鱼眼", mode: 2, wide: true },
                                    { label: "视锥", mode: 3, wide: true }
                                ]
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool act: root.controller && root.controller.inspectMode === modelData.mode
                                    width: modelData.wide ? parent.bw2 : parent.bw3
                                    height: 30
                                    radius: Theme.radiusMd
                                    color: act ? Theme.primarySoft : Theme.surfaceBg
                                    border.width: 1; border.color: act ? Theme.primary : Theme.hairline
                                    Text { anchors.centerIn: parent; text: modelData.label; color: act ? Theme.textPrimary : Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 12; font.weight: act ? Font.DemiBold : Font.Normal }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: if (root.controller) root.controller.inspectMode = modelData.mode }
                                }
                            }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    // Real clip metadata & algorithm resource pack status
                    Column {
                        width: parent.width
                        spacing: 7
                        Text { text: "素材与资源"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }

                        Item {
                            width: parent.width; height: 16
                            Text { anchors.left: parent.left; text: "设备"; color: Theme.textMuted; font.family: Theme.fontSans; font.pixelSize: 11 }
                            Text { anchors.right: parent.right; text: root.controller ? root.controller.currentProductName : "—"; color: Theme.textSecondary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }
                        Item {
                            width: parent.width; height: 16
                            Text { anchors.left: parent.left; text: "规格"; color: Theme.textMuted; font.family: Theme.fontSans; font.pixelSize: 11 }
                            Text { anchors.right: parent.right; text: root.controller ? root.controller.currentDimensions : "—"; color: Theme.textSecondary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }
                        Item {
                            width: parent.width; height: 16
                            Text { anchors.left: parent.left; text: "IMU"; color: Theme.textMuted; font.family: Theme.fontSans; font.pixelSize: 11 }
                            Text { anchors.right: parent.right; text: root.controller ? root.controller.currentImuSummary : "—"; color: Theme.textSecondary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }
                        Item {
                            width: parent.width; height: 16
                            Text { anchors.left: parent.left; text: "标定"; color: Theme.textMuted; font.family: Theme.fontSans; font.pixelSize: 11 }
                            Text { anchors.right: parent.right; text: root.controller ? root.controller.currentCalibrationText : "—"; color: Theme.textSecondary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }

                        Item {
                            width: parent.width; height: 26
                            Row {
                                anchors.left: parent.left
                                anchors.verticalCenter: parent.verticalCenter
                                spacing: 6
                                Rectangle {
                                    width: 6; height: 6; radius: 3
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: (root.controller && root.controller.resourcesValid) ? Theme.success : Theme.keyframe
                                }
                                Text {
                                    text: (root.controller && root.controller.resourcesValid) ? "资源包已就绪" : "未找到资源包"
                                    color: Theme.textSecondary
                                    font.family: Theme.fontSans
                                    font.pixelSize: 11
                                    anchors.verticalCenter: parent.verticalCenter
                                }
                            }
                            Rectangle {
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                height: 24
                                width: resBtnTxt.implicitWidth + 14
                                radius: Theme.radiusSm
                                color: resBtnMa.containsMouse ? Theme.surfaceHover : Theme.surfaceBg
                                border.width: 1
                                border.color: Theme.hairline
                                Text { id: resBtnTxt; anchors.centerIn: parent; text: "选择目录"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11 }
                                MouseArea {
                                    id: resBtnMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: root.resourceFolderRequested()
                                }
                            }
                        }
                    }
                }

                // ================= PANE 2: COLOR =================
                Column {
                    id: colorPane
                    readonly property int outputMode: root.controller ? root.controller.colorOutput : 0
                    readonly property int displayIndex: outputMode < 3 ? outputMode : 3 + (outputMode - 3) % 4
                    readonly property int styleIndex: outputMode < 3 ? 0 : Math.floor((outputMode - 3) / 4)
                    visible: root.activeTab === 2
                    width: parent.width
                    spacing: 16

                    Column {
                        width: parent.width
                        spacing: 8
                        Text { text: "色彩空间"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }
                        ComboBox {
                            width: parent.width
                            model: ["保留源色彩", "Rec.709 SDR", "智能 HDR 增强 · PQ", "Rec.2100 HLG", "Rec.2100 PQ · 1000 nit", "Rec.2100 PQ · 2000 nit", "Rec.2100 PQ · 4000 nit"]
                            currentIndex: colorPane.displayIndex
                            onActivated: if (root.controller) root.controller.colorOutput = currentIndex < 3 ? currentIndex : currentIndex + 4 * colorPane.styleIndex
                        }
                        Text { visible: colorPane.displayIndex >= 3; text: "SDR 转 HDR 风格"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11 }
                        ComboBox {
                            visible: colorPane.displayIndex >= 3
                            width: parent.width
                            model: ["明亮", "准确", "专业"]
                            currentIndex: colorPane.styleIndex
                            onActivated: if (root.controller) root.controller.colorOutput = colorPane.displayIndex + 4 * currentIndex
                        }
                        ToggleSwitch {
                            width: parent.width; label: "Log 色彩还原 → Rec.709"
                            checked: root.controller ? root.controller.dlogLut : false
                            onToggled: function(c) { if (root.controller) root.controller.dlogLut = c }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    Column {
                        width: parent.width
                        spacing: 10
                        Item {
                            width: parent.width; height: 16
                            Text { anchors.left: parent.left; text: "光影"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }
                            Text {
                                anchors.right: parent.right; text: "复位"
                                color: cRstMa.containsMouse ? Theme.textPrimary : Theme.textMuted
                                font.family: Theme.fontSans; font.pixelSize: 11
                                MouseArea {
                                    id: cRstMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                    onClicked: if (root.controller) root.controller.resetColor()
                                }
                            }
                        }

                        BipolarSlider {
                            width: parent.width; label: "曝光"
                            from: -2.0; to: 2.0; defaultValue: 0.0; bipolar: true; decimals: 1; suffix: ""
                            value: root.controller ? root.controller.exposure : 0.0
                            onMoved: function(v) { if (root.controller) root.controller.exposure = v }
                        }
                        BipolarSlider {
                            width: parent.width; label: "对比度"
                            from: -50; to: 50; defaultValue: 0; bipolar: true; suffix: ""
                            value: root.controller ? root.controller.contrast : 0.0
                            onMoved: function(v) { if (root.controller) root.controller.contrast = v }
                        }
                        BipolarSlider {
                            width: parent.width; label: "饱和度"
                            from: -50; to: 50; defaultValue: 0; bipolar: true; suffix: ""
                            value: root.controller ? root.controller.saturation : 0.0
                            onMoved: function(v) { if (root.controller) root.controller.saturation = v }
                        }
                        BipolarSlider {
                            width: parent.width; label: "色温"
                            from: 3200; to: 7500; defaultValue: 5200; bipolar: false; showSign: false; suffix: "K"
                            value: root.controller ? root.controller.temperature : 5200
                            onMoved: function(v) { if (root.controller) root.controller.temperature = Math.round(v) }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    // Real GPU 64-bin RGB Histogram
                    Column {
                        width: parent.width
                        spacing: 8
                        Text { text: "直方图"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: Font.DemiBold }
                        Rectangle {
                            width: parent.width; height: 68; radius: Theme.radiusMd
                            color: Theme.canvasBg; border.width: 1; border.color: Theme.hairline
                            clip: true

                            HistogramItem {
                                anchors.fill: parent
                                anchors.margins: 2
                                redBins: root.controller ? root.controller.histR : []
                                greenBins: root.controller ? root.controller.histG : []
                                blueBins: root.controller ? root.controller.histB : []
                            }

                            Text {
                                visible: !root.controller || !root.controller.hasFrame
                                anchors.centerIn: parent
                                text: "—"
                                color: Theme.textMuted
                                font.family: Theme.fontMono
                                font.pixelSize: 11
                            }
                        }
                    }
                }

                // ================= PANE 3: EXPORT =================
                Column {
                    id: exportPane
                    visible: root.activeTab === 3
                    width: parent.width
                    spacing: 16

                    Column {
                        width: parent.width
                        spacing: 10
                        Item {
                            width: parent.width; height: 18
                            Text { anchors.left: parent.left; text: "导出"; color: Theme.textPrimary; font.family: Theme.fontSans; font.pixelSize: 12; font.weight: Font.DemiBold }
                            Text {
                                anchors.right: parent.right; text: "关闭"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.activeTab = root.lastEditTab }
                            }
                        }

                        Row {
                            width: parent.width; spacing: 6
                            readonly property real bw: (width - 6) / 2
                            Repeater {
                                model: ["平面取景", "全景 360°"]
                                delegate: Rectangle {
                                    required property string modelData; required property int index
                                    readonly property bool act: root.controller && root.controller.exportType === index
                                    width: parent.bw; height: 32; radius: Theme.radiusMd
                                    color: act ? Theme.primarySoft : Theme.surfaceBg
                                    border.width: 1; border.color: act ? Theme.primary : Theme.hairline
                                    Text { anchors.centerIn: parent; text: modelData; color: act ? Theme.textPrimary : Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 12; font.weight: act ? Font.DemiBold : Font.Normal }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: if (root.controller) root.controller.exportType = index }
                                }
                            }
                        }

                        Row {
                            width: parent.width; spacing: 6
                            readonly property real bw: (width - 6) / 2
                            Repeater {
                                model: (root.controller && root.controller.exportType === 1) ? ["4K", "8K"] : ["1080p", "4K"]
                                delegate: Rectangle {
                                    required property string modelData; required property int index
                                    readonly property bool act: root.controller && root.controller.exportRes === index
                                    width: parent.bw; height: 32; radius: Theme.radiusMd
                                    color: act ? Theme.primarySoft : Theme.surfaceBg
                                    border.width: 1; border.color: act ? Theme.primary : Theme.hairline
                                    Text { anchors.centerIn: parent; text: modelData; color: act ? Theme.textPrimary : Theme.textSecondary; font.family: Theme.fontMono; font.pixelSize: 12; font.weight: act ? Font.DemiBold : Font.Normal }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: if (root.controller) root.controller.exportRes = index }
                                }
                            }
                        }

                        Column {
                            width: parent.width
                            spacing: 6
                            Text { text: "编码策略 (HEVC 10-bit)"; color: Theme.textMuted; font.family: Theme.fontSans; font.pixelSize: 11 }
                            Row {
                                width: parent.width; spacing: 6
                                readonly property real bw: (width - 12) / 3
                                Repeater {
                                    model: ["默认", "速度", "实时"]
                                    delegate: Rectangle {
                                        required property string modelData; required property int index
                                        readonly property bool act: root.controller && root.controller.encoderPolicy === index
                                        width: parent.bw; height: 30; radius: Theme.radiusMd
                                        color: act ? Theme.primarySoft : Theme.surfaceBg
                                        border.width: 1; border.color: act ? Theme.primary : Theme.hairline
                                        Text { anchors.centerIn: parent; text: modelData; color: act ? Theme.textPrimary : Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11; font.weight: act ? Font.DemiBold : Font.Normal }
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: if (root.controller) root.controller.encoderPolicy = index }
                                    }
                                }
                            }
                        }

                        Column {
                            width: parent.width
                            spacing: 8

                            ToggleSwitch {
                                width: parent.width
                                label: "视频降噪"
                                checked: root.controller ? root.controller.exportDenoiseChecked : false
                                onToggled: function(c) { if (root.controller) root.controller.exportDenoiseChecked = c }
                            }

                            Row {
                                id: denoiseTypeRow
                                visible: root.controller ? root.controller.exportDenoiseChecked : false
                                width: parent.width
                                spacing: 6
                                readonly property real bw: (width - 6) / 2
                                Repeater {
                                    model: ["轻度", "标准"]
                                    delegate: Rectangle {
                                        required property string modelData
                                        required property int index
                                        readonly property bool act: root.controller && root.controller.exportDenoiseType === index
                                        width: denoiseTypeRow.bw
                                        height: 30
                                        radius: Theme.radiusMd
                                        color: act ? Theme.primarySoft : Theme.surfaceBg
                                        border.width: 1
                                        border.color: act ? Theme.primary : Theme.hairline
                                        Text {
                                            anchors.centerIn: parent
                                            text: modelData
                                            color: act ? Theme.textPrimary : Theme.textSecondary
                                            font.family: Theme.fontSans
                                            font.pixelSize: 11
                                            font.weight: act ? Font.DemiBold : Font.Normal
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: if (root.controller) root.controller.exportDenoiseType = index
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    BipolarSlider {
                        width: parent.width; label: "码率"
                        from: 20; to: 150; defaultValue: 80; bipolar: false; showSign: false; suffix: " Mbps"
                        value: root.controller ? root.controller.exportBitrateMbps : 80
                        onMoved: function(v) { if (root.controller) root.controller.exportBitrateMbps = Math.round(v) }
                    }

                    Rectangle { width: parent.width; height: 1; color: Theme.hairlineSubtle }

                    Column {
                        width: parent.width
                        spacing: 8
                        Item {
                            width: parent.width; height: 18
                            Text { anchors.left: parent.left; text: "输出尺寸"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 12 }
                            Text { anchors.right: parent.right; text: root.controller ? root.controller.exportOutputDimText : ""; color: Theme.textPrimary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }
                        Item {
                            width: parent.width; height: 18
                            Text { anchors.left: parent.left; text: "区间"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 12 }
                            Text { anchors.right: parent.right; text: root.controller ? root.controller.trimRangeText : "—"; color: Theme.textPrimary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }
                        Item {
                            width: parent.width; height: 18
                            Text { anchors.left: parent.left; text: "预估体积"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 12 }
                            Text { anchors.right: parent.right; text: (root.controller && root.controller.estimatedSizeMb > 0) ? (root.controller.estimatedSizeMb + " MB") : "—"; color: Theme.textPrimary; font.family: Theme.fontMono; font.pixelSize: 11 }
                        }
                    }

                    // Live export progress indicator
                    Column {
                        visible: root.controller && (root.controller.isExporting || root.controller.exportStatus !== "就绪")
                        width: parent.width
                        spacing: 6

                        Item {
                            width: parent.width; height: 16
                            Text {
                                anchors.left: parent.left
                                anchors.right: expFpsLbl.left
                                anchors.rightMargin: 6
                                elide: Text.ElideRight
                                text: root.controller ? root.controller.exportStatus : ""
                                color: Theme.textSecondary
                                font.family: Theme.fontMono
                                font.pixelSize: 11
                            }
                            Text {
                                id: expFpsLbl
                                anchors.right: parent.right
                                text: (root.controller && root.controller.exportFps > 0)
                                      ? (Math.round(root.controller.exportFps) + " fps")
                                      : ""
                                color: Theme.primaryHover
                                font.family: Theme.fontMono
                                font.pixelSize: 11
                            }
                        }

                        Rectangle {
                            width: parent.width; height: 5; radius: 2.5
                            color: "#252936"
                            Rectangle {
                                height: parent.height; radius: 2.5
                                width: parent.width * (root.controller ? Math.max(0, Math.min(1, root.controller.exportProgress)) : 0)
                                color: (root.controller && !root.controller.isExporting && root.controller.exportProgress >= 0.99) ? Theme.success : Theme.primary
                            }
                        }

                        Text {
                            visible: root.controller && root.controller.exportDetail.length > 0
                            width: parent.width
                            text: root.controller ? root.controller.exportDetail : ""
                            color: Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: 10
                            wrapMode: Text.Wrap
                            lineHeight: 1.35
                        }
                    }

                    Column {
                        width: parent.width
                        spacing: 8

                        Rectangle {
                            readonly property bool canRun: root.controller && (root.controller.hasClips || root.controller.isExporting)
                            width: parent.width; height: 34; radius: Theme.radiusMd
                            opacity: canRun ? 1.0 : 0.45
                            color: (root.controller && root.controller.isExporting)
                                   ? (runExpMa.containsMouse ? "#dc2626" : Theme.danger)
                                   : (runExpMa.containsMouse && canRun ? Theme.primaryHover : Theme.primary)
                            Text {
                                anchors.centerIn: parent
                                text: (root.controller && root.controller.isExporting) ? "取消导出" : "导出 MP4"
                                color: "#ffffff"
                                font.family: Theme.fontSans
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                            }
                            MouseArea {
                                id: runExpMa; anchors.fill: parent; hoverEnabled: true
                                cursorShape: parent.canRun ? Qt.PointingHandCursor : Qt.ArrowCursor
                                onClicked: {
                                    if (!parent.canRun) return
                                    if (root.controller.isExporting) root.controller.cancelExport()
                                    else root.exportFileRequested()
                                }
                            }
                        }

                        Rectangle {
                            readonly property bool canQ: root.controller && root.controller.hasClips
                            width: parent.width; height: 32; radius: Theme.radiusMd
                            opacity: canQ ? 1.0 : 0.45
                            color: addQMa.containsMouse && canQ ? Theme.surfaceHover : Theme.surfaceBg
                            border.width: 1; border.color: Theme.hairline
                            Text { anchors.centerIn: parent; text: "加入队列"; color: Theme.textPrimary; font.family: Theme.fontSans; font.pixelSize: 12; font.weight: Font.Medium }
                            MouseArea {
                                id: addQMa; anchors.fill: parent; hoverEnabled: true
                                cursorShape: parent.canQ ? Qt.PointingHandCursor : Qt.ArrowCursor
                                onClicked: if (parent.canQ) root.controller.enqueueCurrentClip()
                            }
                        }

                        Rectangle {
                            visible: root.controller && root.controller.lastExportedPath.length > 0 && !root.controller.isExporting
                            width: parent.width; height: 30; radius: Theme.radiusMd
                            color: revMa.containsMouse ? Theme.surfaceHover : "transparent"
                            border.width: 1; border.color: Theme.hairline
                            Text { anchors.centerIn: parent; text: "在访达中显示成片"; color: Theme.textSecondary; font.family: Theme.fontSans; font.pixelSize: 11 }
                            MouseArea {
                                id: revMa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                onClicked: if (root.controller) root.controller.revealFile(root.controller.lastExportedPath)
                            }
                        }
                    }
                }
            }
        }
    }
}
