cmake_minimum_required(VERSION 3.24)
project(cutit LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(QT_NO_PRIVATE_MODULE_WARNING ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil)

find_package(Qt6 REQUIRED COMPONENTS
    Core
    Gui
    GuiPrivate
    Quick
    QuickControls2
    ShaderTools
)

qt_standard_project_setup(REQUIRES 6.7)
qt_policy(SET QTP0004 NEW)

set(CUTIT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(CUTIT_RUST_PROFILE "release" CACHE STRING "Cargo profile for libcutit_engine (release or debug)")
set(CUTIT_RUST_LIB "${CUTIT_REPO_ROOT}/target/${CUTIT_RUST_PROFILE}/libcutit_engine.a" CACHE FILEPATH "Path to libcutit_engine.a")

qt_add_executable(cutit
    src/main.cpp
    src/cutit_ffi.h
    src/cutit_controller.h
    src/cutit_controller.cpp
    src/cutit_viewport_item.h
    src/cutit_viewport_item.cpp
    src/waveform_item.h
    src/waveform_item.cpp
    src/histogram_item.h
    src/histogram_item.cpp
    src/curve_editor_item.h
    src/curve_editor_item.cpp
    src/thumbnail_provider.h
    src/thumbnail_provider.cpp
)

set_source_files_properties(qml/Theme.qml PROPERTIES
    QT_QML_SINGLETON_TYPE TRUE
)

qt_add_qml_module(cutit
    URI CutIt
    VERSION 1.0
    QML_FILES
        qml/Theme.qml
        qml/Main.qml
        qml/components/IconGlyph.qml
        qml/components/IconButton.qml
        qml/components/OptionGroup.qml
        qml/components/SliderField.qml
        qml/components/ToggleRow.qml
        qml/components/SectionBlock.qml
        qml/components/EditorHeader.qml
        qml/components/ExportPopover.qml
        qml/components/AssetsPanel.qml
        qml/components/PreviewPanel.qml
        qml/components/PropertiesPanel.qml
        qml/components/TimelinePanel.qml
        qml/components/BezierGraphPopover.qml
        qml/components/ShortcutsDialog.qml
)

qt_add_shaders(cutit "cutit_shaders"
    PREFIX "/shaders"
    BASE "shaders"
    FILES
        shaders/compositor.vert
        shaders/compositor.frag
)

target_include_directories(cutit PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(cutit PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::GuiPrivate
    Qt6::Quick
    Qt6::QuickControls2
    "${CUTIT_RUST_LIB}"
    PkgConfig::FFMPEG
)

# 底层 PAL 静态库（crates/cutit-pal）的平台系统框架链接依赖；
# 上层 apps/cutit/src 源码严格保持平台无关（仅使用 Qt QRhi + cutit_ffi.h）。
if(APPLE)
    target_link_libraries(cutit PRIVATE
        "-framework Foundation"
        "-framework CoreFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework VideoToolbox"
        "-framework CoreML"
        "-framework Metal"
        "-framework AudioToolbox"
        "-framework Security"
        "-liconv"
        "-lresolv"
    )
elseif(UNIX)
    target_link_libraries(cutit PRIVATE dl pthread m)
endif()

set_target_properties(cutit PROPERTIES
    MACOSX_BUNDLE FALSE
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
