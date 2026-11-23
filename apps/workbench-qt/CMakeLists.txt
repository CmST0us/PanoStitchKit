cmake_minimum_required(VERSION 3.24)
project(pano-workbench-qt LANGUAGES CXX)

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

set(PANO_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(PANO_RUST_PROFILE "release" CACHE STRING "Cargo profile for libpano_workbench (release or debug)")
set(PANO_RUST_LIB "${PANO_REPO_ROOT}/target/${PANO_RUST_PROFILE}/libpano_workbench.a" CACHE FILEPATH "Path to libpano_workbench.a")

qt_add_executable(pano-workbench-qt
    src/main.cpp
    src/pano_ffi.h
    src/pano_controller.h
    src/pano_controller.cpp
    src/pano_viewport_item.h
    src/pano_viewport_item.cpp
    src/motion_curve_item.h
    src/motion_curve_item.cpp
    src/histogram_item.h
    src/histogram_item.cpp
    src/thumbnail_provider.h
    src/thumbnail_provider.cpp
)

set_source_files_properties(qml/Theme.qml PROPERTIES
    QT_QML_SINGLETON_TYPE TRUE
)

qt_add_qml_module(pano-workbench-qt
    URI PanoWorkbench
    VERSION 1.0
    QML_FILES
        qml/Theme.qml
        qml/Main.qml
        qml/components/TopBar.qml
        qml/components/MediaBin.qml
        qml/components/ViewportArea.qml
        qml/components/InspectorPanel.qml
        qml/components/MagneticTimeline.qml
        qml/components/BipolarSlider.qml
        qml/components/ToggleSwitch.qml
        qml/components/ProjectionTile.qml
        qml/components/EasingButton.qml
        qml/components/QueuePopover.qml
)

qt_add_shaders(pano-workbench-qt "pano_shaders"
    PREFIX "/shaders"
    BASE "shaders"
    FILES
        shaders/pano.vert
        shaders/pano.frag
)

target_include_directories(pano-workbench-qt PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(pano-workbench-qt PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::GuiPrivate
    Qt6::Quick
    Qt6::QuickControls2
    "${PANO_RUST_LIB}"
    PkgConfig::FFMPEG
)

if(APPLE)
    target_link_libraries(pano-workbench-qt PRIVATE
        "-framework Foundation"
        "-framework CoreFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework VideoToolbox"
        "-framework CoreML"
        "-framework Metal"
        "-framework Security"
        "-liconv"
        "-lresolv"
    )
elseif(UNIX)
    target_link_libraries(pano-workbench-qt PRIVATE dl pthread m)
endif()

set_target_properties(pano-workbench-qt PROPERTIES
    MACOSX_BUNDLE FALSE
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
