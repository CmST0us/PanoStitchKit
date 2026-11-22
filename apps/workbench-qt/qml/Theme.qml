// SPDX-License-Identifier: LicenseRef-Proprietary
pragma Singleton
import QtQuick

QtObject {
    // Darkroom Surface Tokens
    readonly property color windowBg: "#0d0e13"
    readonly property color canvasBg: "#090a0e"
    readonly property color panelBg: "#13151c"
    readonly property color surfaceBg: "#191c25"
    readonly property color surfaceHover: "#202430"
    readonly property color hairline: "#242836"
    readonly property color hairlineSubtle: "#1c1f2b"

    // Typography Colors
    readonly property color textPrimary: "#f1f5f9"
    readonly property color textSecondary: "#94a3b8"
    readonly property color textMuted: "#64748b"

    // Semantic Accents (Restrained: Primary / Keyframe / Status only)
    readonly property color primary: "#2563eb"
    readonly property color primaryHover: "#3b82f6"
    readonly property color primarySoft: "#262563eb"
    readonly property color primaryBorder: "#7a3b82f6"

    readonly property color keyframe: "#f59e0b"
    readonly property color keyframeSoft: "#29f59e0b"
    readonly property color keyframeBorder: "#8cf59e0b"

    readonly property color success: "#10b981"
    readonly property color danger: "#ef4444"
    readonly property color dangerSoft: "#22ef4444"

    // Fonts
    readonly property string fontSans: Qt.platform.os === "osx" ? "PingFang SC" : "Sans"
    readonly property string fontMono: Qt.platform.os === "osx" ? "Menlo" : "Monospace"

    // 1080p Base Metrics (1920x1080 exact proportions)
    readonly property int radiusSm: 4
    readonly property int radiusMd: 6
    readonly property int radiusLg: 8
    readonly property int topBarHeight: 48
    readonly property int bridgeBarHeight: 62
    readonly property int mediaBinWidth: 288
    readonly property int inspectorWidth: 348
    readonly property int timelineHeight: 248
}
