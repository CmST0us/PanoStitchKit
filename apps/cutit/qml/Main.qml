// SPDX-License-Identifier: LicenseRef-Proprietary
import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts
import CutIt

ApplicationWindow {
    id: win
    width: initialWinW
    height: initialWinH
    minimumWidth: 1120
    minimumHeight: 680
    visible: true
    title: cutit.projectName + " — CutIt"
    color: Theme.bgShell

    property bool previewFullscreen: false

    Component.onCompleted: {
        if (sysFontFamily && sysFontFamily.length > 0) Theme.fontSans = sysFontFamily
        if (monoFontFamily && monoFontFamily.length > 0) Theme.fontMono = monoFontFamily
        if (startLightTheme) Theme.isDark = false
        if (initialPropTab && initialPropTab.length > 0) propsPanel.activeTab = initialPropTab
    }

    // Keyboard shortcuts (OpenCut parity)
    Shortcut { sequence: "Space"; onActivated: cutit.togglePlay() }
    Shortcut { sequence: "K"; onActivated: cutit.togglePlay() }
    Shortcut { sequence: "J"; onActivated: cutit.stepSeconds(-1.0) }
    Shortcut { sequence: "L"; onActivated: cutit.stepSeconds(1.0) }
    Shortcut { sequence: "Left"; onActivated: cutit.stepFrames(-1) }
    Shortcut { sequence: "Right"; onActivated: cutit.stepFrames(1) }
    Shortcut { sequence: "Shift+Left"; onActivated: cutit.stepSeconds(-5.0) }
    Shortcut { sequence: "Shift+Right"; onActivated: cutit.stepSeconds(5.0) }
    Shortcut { sequence: "Home"; onActivated: cutit.seekToStart() }
    Shortcut { sequence: "End"; onActivated: cutit.seekToEnd() }
    Shortcut { sequence: "S"; onActivated: cutit.splitAtPlayhead() }
    Shortcut { sequence: "Q"; onActivated: cutit.splitLeft() }
    Shortcut { sequence: "W"; onActivated: cutit.splitRight() }
    Shortcut { sequence: "N"; onActivated: cutit.snappingEnabled = !cutit.snappingEnabled }
    Shortcut { sequence: "M"; onActivated: cutit.toggleBookmarkAtPlayhead() }
    Shortcut { sequence: "Backspace"; onActivated: cutit.deleteSelected() }
    Shortcut { sequence: "Delete"; onActivated: cutit.deleteSelected() }
    Shortcut { sequences: [ StandardKey.Undo ]; onActivated: cutit.undo() }
    Shortcut { sequences: [ StandardKey.Redo ]; onActivated: cutit.redo() }
    Shortcut { sequences: [ StandardKey.Copy ]; onActivated: cutit.copySelected() }
    Shortcut { sequences: [ StandardKey.Paste ]; onActivated: cutit.pasteAtPlayhead() }
    Shortcut { sequence: "Ctrl+D"; onActivated: cutit.duplicateSelected() }
    Shortcut { sequence: "Meta+D"; onActivated: cutit.duplicateSelected() }
    Shortcut { sequence: "?"; onActivated: shortcutsDlg.open() }
    Shortcut {
        sequence: "Escape"
        onActivated: {
            if (cutit.subjectSelectMode) cutit.subjectSelectMode = false
            else if (win.previewFullscreen) win.previewFullscreen = false
            else cutit.clearSelection()
        }
    }

    FileDialog {
        id: mediaImportDlg
        title: "Import Media"
        fileMode: FileDialog.OpenFiles
        nameFilters: [
            "Media (*.osv *.OSV *.mp4 *.mov *.mkv *.webm *.png *.jpg *.jpeg *.webp *.wav *.mp3 *.m4a)",
            "360° OSV (*.osv *.OSV)",
            "Video (*.mp4 *.mov *.mkv *.webm)",
            "Images (*.png *.jpg *.jpeg *.webp)",
            "Audio (*.wav *.mp3 *.m4a *.aac)"
        ]
        onAccepted: cutit.importFileUrls(selectedFiles)
    }

    FileDialog {
        id: subtitleImportDlg
        title: "Import Subtitles"
        fileMode: FileDialog.OpenFile
        nameFilters: ["Subtitles (*.srt *.ass *.ssa)"]
        onAccepted: cutit.importSubtitleUrl(selectedFile)
    }

    FileDialog {
        id: subtitleExportDlg
        title: "Export Subtitles"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "srt"
        nameFilters: ["SubRip (*.srt)"]
        onAccepted: cutit.exportSrtUrl(selectedFile)
    }

    FileDialog {
        id: saveProjectDlg
        title: "Save Project"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "json"
        nameFilters: ["CutIt Project (*.cutit.json *.json)"]
        onAccepted: cutit.saveProjectToUrl(selectedFile)
    }

    FileDialog {
        id: openProjectDlg
        title: "Open Project"
        fileMode: FileDialog.OpenFile
        nameFilters: ["CutIt Project (*.cutit.json *.json)"]
        onAccepted: cutit.loadProjectFromUrl(selectedFile)
    }

    FolderDialog {
        id: resourceFolderDlg
        title: "Resource Bundle"
        onAccepted: cutit.setResourceRootUrl(selectedFolder)
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        EditorHeader {
            id: headerBar
            Layout.fillWidth: true
            visible: !win.previewFullscreen
            onRequestImportMedia: mediaImportDlg.open()
            onRequestSaveProject: saveProjectDlg.open()
            onRequestOpenProject: openProjectDlg.open()
            onRequestImportSubtitle: subtitleImportDlg.open()
            onRequestExportSubtitle: subtitleExportDlg.open()
            onRequestSelectResourceRoot: resourceFolderDlg.open()
            onRequestShowShortcuts: shortcutsDlg.open()
            onRequestToggleExport: {
                if (exportPop.opened) exportPop.close()
                else {
                    exportPop.x = win.width - exportPop.width - 10
                    exportPop.y = headerBar.height + 4
                    exportPop.open()
                }
            }
        }

        SplitView {
            id: mainVertSplit
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.leftMargin: win.previewFullscreen ? 0 : 6
            Layout.rightMargin: win.previewFullscreen ? 0 : 6
            Layout.bottomMargin: win.previewFullscreen ? 0 : 6
            orientation: Qt.Vertical

            handle: Rectangle {
                implicitHeight: 5
                color: "transparent"
                Rectangle {
                    anchors.centerIn: parent
                    width: 32; height: 2; radius: 1
                    color: SplitHandle.hovered || SplitHandle.pressed ? Theme.primary : "transparent"
                }
            }

            SplitView {
                id: topHorizSplit
                SplitView.fillWidth: true
                SplitView.fillHeight: true
                SplitView.preferredHeight: win.previewFullscreen ? win.height : Math.round((win.height - 52) * 0.59)
                SplitView.minimumHeight: 280
                orientation: Qt.Horizontal

                handle: Rectangle {
                    implicitWidth: 5
                    color: "transparent"
                    Rectangle {
                        anchors.centerIn: parent
                        width: 2; height: 32; radius: 1
                        color: SplitHandle.hovered || SplitHandle.pressed ? Theme.primary : "transparent"
                    }
                }

                AssetsPanel {
                    id: assetsPanel
                    visible: !win.previewFullscreen
                    SplitView.preferredWidth: Math.round(win.width * 0.225)
                    SplitView.minimumWidth: 230
                    SplitView.maximumWidth: 440
                    onRequestImportMedia: mediaImportDlg.open()
                    onRequestImportSubtitle: subtitleImportDlg.open()
                    onRequestExportSubtitle: subtitleExportDlg.open()
                    onRequestSelectResourceRoot: resourceFolderDlg.open()
                }

                PreviewPanel {
                    id: previewPanel
                    SplitView.fillWidth: true
                    SplitView.minimumWidth: 420
                    isFullscreen: win.previewFullscreen
                    onRequestToggleFullscreen: win.previewFullscreen = !win.previewFullscreen
                }

                PropertiesPanel {
                    id: propsPanel
                    visible: !win.previewFullscreen
                    SplitView.preferredWidth: Math.round(win.width * 0.225)
                    SplitView.minimumWidth: 250
                    SplitView.maximumWidth: 420
                    onRequestOpenBezierGraph: {
                        bezierPop.x = win.width - propsPanel.width - bezierPop.width - 10
                        bezierPop.y = headerBar.height + 56
                        bezierPop.open()
                    }
                }
            }

            TimelinePanel {
                id: timelinePanel
                visible: !win.previewFullscreen
                SplitView.fillWidth: true
                SplitView.preferredHeight: Math.round((win.height - 52) * 0.41)
                SplitView.minimumHeight: 190
                onRequestOpenBezierGraph: {
                    bezierPop.x = Math.round((win.width - bezierPop.width) * 0.5)
                    bezierPop.y = Math.max(76, topHorizSplit.height - bezierPop.height + 24)
                    bezierPop.open()
                }
            }
        }
    }

    ExportPopover { id: exportPop }
    BezierGraphPopover { id: bezierPop }
    ShortcutsDialog { id: shortcutsDlg }
}
