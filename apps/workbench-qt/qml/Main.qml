// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Layouts
import QtQuick.Window
import QtQuick.Dialogs
import PanoWorkbench

Window {
    id: win

    width: initialWinW
    height: initialWinH
    minimumWidth: 1280
    minimumHeight: 720
    visible: true
    color: Theme.windowBg
    title: pano.hasClips ? ("PanoStitchKit — " + pano.currentClipName) : "PanoStitchKit"

    property bool mediaBinExpanded: true
    property bool queuePopupVisible: false

    function openExportDialog() {
        if (!pano.hasClips) return
        exportDialog.currentFolder = pano.suggestedExportFolder()
        exportDialog.selectedFile = pano.suggestedExportFileUrl()
        exportDialog.open()
    }

    // Native File & Folder Dialogs
    FileDialog {
        id: openDialog
        title: "打开全景素材"
        fileMode: FileDialog.OpenFiles
        nameFilters: ["全景视频 (*.osv *.OSV *.lrf *.LRF *.mp4 *.MP4 *.mov *.MOV)", "所有文件 (*)"]
        onAccepted: pano.importFileUrls(selectedFiles)
    }

    FileDialog {
        id: exportDialog
        title: "导出全景视频"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "mp4"
        nameFilters: ["MP4 视频 (*.mp4)"]
        onAccepted: pano.startExportToUrl(selectedFile)
    }

    FolderDialog {
        id: resourceDialog
        title: "选择算法资源目录"
        onAccepted: pano.setResourceRootUrl(selectedFolder)
    }

    // Global Keyboard Ergonomics
    Shortcut { sequence: "Escape"; onActivated: pano.cancelSubjectSelection() }
    Shortcut { sequence: "Space"; onActivated: pano.togglePlay() }
    Shortcut { sequence: "K"; onActivated: pano.toggleKeyframeAtPlayhead() }
    Shortcut { sequence: "R"; onActivated: pano.recenterCamera() }
    Shortcut { sequence: "\\"; onActivated: pano.abCompare = !pano.abCompare }
    Shortcut { sequence: "Left"; onActivated: pano.stepFrame(-1) }
    Shortcut { sequence: "Right"; onActivated: pano.stepFrame(1) }
    Shortcut { sequences: [StandardKey.Undo]; onActivated: pano.undo() }
    Shortcut { sequences: [StandardKey.Redo]; onActivated: pano.redo() }
    Shortcut { sequences: [StandardKey.Open]; onActivated: openDialog.open() }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        TopBar {
            id: topBar
            Layout.fillWidth: true
            controller: pano
            mediaBinVisible: win.mediaBinExpanded
            queueOpen: win.queuePopupVisible
            exportActive: inspector.activeTab === 3
            onToggleMediaBin: win.mediaBinExpanded = !win.mediaBinExpanded
            onToggleQueue: win.queuePopupVisible = !win.queuePopupVisible
            onOpenExport: {
                win.queuePopupVisible = false
                inspector.openExport()
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            MediaBin {
                id: mediaBin
                Layout.fillHeight: true
                controller: pano
                expanded: win.mediaBinExpanded
                onImportRequested: openDialog.open()
                onQueueRequested: win.queuePopupVisible = !win.queuePopupVisible
            }

            ViewportArea {
                id: viewportArea
                Layout.fillWidth: true
                Layout.fillHeight: true
                controller: pano
                onOpenRequested: openDialog.open()
            }

            InspectorPanel {
                id: inspector
                Layout.fillHeight: true
                controller: pano
                onExportFileRequested: win.openExportDialog()
                onResourceFolderRequested: resourceDialog.open()
            }
        }

        MagneticTimeline {
            id: timeline
            Layout.fillWidth: true
            controller: pano
        }
    }

    // Window-wide Drag & Drop import for .osv / .mp4 files
    DropArea {
        id: dropArea
        anchors.fill: parent
        z: 30
        onEntered: function(drag) {
            if (drag.hasUrls) drag.accept(Qt.CopyAction)
        }
        onDropped: function(drop) {
            if (drop.hasUrls) {
                pano.importFileUrls(drop.urls)
                drop.acceptProposedAction()
            }
        }
    }

    Rectangle {
        visible: dropArea.containsDrag
        anchors.fill: parent
        anchors.margins: 10
        z: 35
        radius: Theme.radiusLg
        color: "#222563eb"
        border.width: 2
        border.color: Theme.primary
    }

    // Dismissible Runtime Error Toast (only visible on real errors)
    Rectangle {
        visible: pano.lastError.length > 0
        anchors.top: parent.top
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.topMargin: Theme.topBarHeight + 10
        z: 60
        height: 34
        width: Math.min(parent.width - 60, errRow.implicitWidth + 24)
        radius: Theme.radiusMd
        color: "#f0241418"
        border.width: 1
        border.color: "#88ef4444"

        Row {
            id: errRow
            anchors.centerIn: parent
            spacing: 10
            Text {
                text: pano.lastError
                color: "#fecaca"
                font.family: Theme.fontSans
                font.pixelSize: 12
                elide: Text.ElideRight
                maximumLineCount: 1
                width: Math.min(implicitWidth, win.width - 140)
                anchors.verticalCenter: parent.verticalCenter
            }
            Text {
                text: "×"
                color: "#fca5a5"
                font.pixelSize: 15
                font.weight: Font.Bold
                anchors.verticalCenter: parent.verticalCenter
                MouseArea {
                    anchors.fill: parent
                    anchors.margins: -6
                    cursorShape: Qt.PointingHandCursor
                    onClicked: pano.clearError()
                }
            }
        }
    }

    // Dismissible Render Queue Popover
    MouseArea {
        visible: win.queuePopupVisible
        anchors.fill: parent
        z: 40
        onClicked: win.queuePopupVisible = false
    }

    QueuePopover {
        visible: win.queuePopupVisible
        anchors.top: parent.top
        anchors.right: parent.right
        anchors.topMargin: Theme.topBarHeight + 8
        anchors.rightMargin: 14
        z: 50
        controller: pano
        onCloseRequested: win.queuePopupVisible = false
    }
}
