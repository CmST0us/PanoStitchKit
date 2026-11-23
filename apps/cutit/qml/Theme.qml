// SPDX-License-Identifier: LicenseRef-Proprietary
pragma Singleton
import QtQuick

QtObject {
    id: theme

    property bool isDark: true
    property string fontSans: "Helvetica Neue"
    property string fontMono: "Menlo"

    // Linear / Apple Notes restrained neutral luminance hierarchy
    readonly property color bgShell:         isDark ? "#0b0b0d" : "#f3f4f6"
    readonly property color bgPanel:         isDark ? "#141417" : "#ffffff"
    readonly property color bgElevated:      isDark ? "#19191d" : "#f9fafb"
    readonly property color bgAccent:        isDark ? "#232328" : "#eff0f3"
    readonly property color bgMuted:         isDark ? "#2e2e34" : "#e5e7eb"
    readonly property color bgInput:         isDark ? "#101013" : "#f4f5f7"
    readonly property color bgCanvasStage:   isDark ? "#09090b" : "#ebedf0"

    readonly property color border:          isDark ? "#232329" : "#e6e7eb"
    readonly property color borderPanel:     isDark ? "#26262c" : "#dfe1e6"
    readonly property color borderStrong:    isDark ? "#383842" : "#cfd3dc"

    readonly property color textPrimary:     isDark ? "#ebebef" : "#17171a"
    readonly property color textSecondary:   isDark ? "#9b9ba6" : "#52525b"
    readonly property color textMuted:       isDark ? "#686873" : "#878792"

    readonly property color primary:         isDark ? "#16a8f5" : "#0284c7"
    readonly property color primaryHover:    isDark ? "#38bdf8" : "#0369a1"
    readonly property color primarySoft:     isDark ? "#0c2231" : "#e0f2fe"
    readonly property color primarySoftBorder: isDark ? "#154463" : "#bae6fd"
    readonly property color primarySoftText: isDark ? "#5cc8ff" : "#0369a1"

    readonly property color destructive:     isDark ? "#ef4444" : "#dc2626"
    readonly property color constructive:    isDark ? "#22c55e" : "#16a34a"
    readonly property color caution:         isDark ? "#f59e0b" : "#d97706"

    // Signature Export gradient
    readonly property color exportRim:       "#38bdf8"
    readonly property color exportGradStart: "#2567ec"
    readonly property color exportGradEnd:   "#37b6f7"

    // OpenCut track hues (softened for visual calm)
    readonly property color trackVideo:      isDark ? "#1f242e" : "#dbeafe"
    readonly property color trackText:       "#4ea88e"
    readonly property color trackAudio:      "#7f52a8"
    readonly property color trackGraphic:    "#a8526e"
    readonly property color trackEffect:     "#5283a8"
    readonly property color bookmarkBlue:    "#0ea5e9"

    readonly property int radiusSm: 5
    readonly property int radiusMd: 8
    readonly property int radiusLg: 10
}
