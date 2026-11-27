#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Proprietary
# PanoStitchKit 一键构建脚本（Rust 核心 / CLI 工具 / Qt 6 工作台 GUI）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="release"
BUILD_CLI=1
BUILD_GUI="auto" # auto | 1 | 0
BUILD_ALL_CRATES=0
RUN_TESTS=0
RUN_CLIPPY=0
RUN_APP=0
NATIVE_CPU=0
SKIP_VERIFY=0
JOBS=""

usage() {
    cat <<'EOF'
用法: ./scripts/build.sh [选项]

一键校验运行资源并构建 PanoStitchKit（pano-export、pano-inspect 与 pano-workbench-qt）。

选项:
  --release         构建 Release 优化版本（默认）
  --debug           构建 Debug 调试版本
  --native          启用本机指令集优化（RUSTFLAGS="-C target-cpu=native"）
  --all             构建工作区全部 Rust crate（默认构建 pano-cli 与 pano-workbench）
  --no-gui          仅构建命令行与核心库，跳过 Qt 6 工作台 GUI
  --gui             强制构建 Qt 6 工作台 GUI（缺少 Qt 6 时直接报错）
  --gui-only        仅构建 libpano_workbench 与 Qt 6 工作台 GUI（跳过 pano-cli）
  --test            构建后运行全工作区单元测试（cargo test --workspace）
  --clippy          运行 Clippy 静态检查
  --skip-verify     跳过 resources/*/SHA256SUMS 资源完整性校验
  --run             构建完成后直接启动 pano-workbench-qt
  -j, --jobs N      指定并行编译任务数
  -h, --help        显示本帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release)
            PROFILE="release"
            shift
            ;;
        --debug)
            PROFILE="debug"
            shift
            ;;
        --native)
            NATIVE_CPU=1
            shift
            ;;
        --all)
            BUILD_ALL_CRATES=1
            shift
            ;;
        --no-gui|--cli-only)
            BUILD_GUI="0"
            shift
            ;;
        --gui)
            BUILD_GUI="1"
            shift
            ;;
        --gui-only)
            BUILD_CLI=0
            BUILD_GUI="1"
            shift
            ;;
        --test)
            RUN_TESTS=1
            shift
            ;;
        --clippy)
            RUN_CLIPPY=1
            shift
            ;;
        --skip-verify)
            SKIP_VERIFY=1
            shift
            ;;
        --run)
            BUILD_GUI="1"
            RUN_APP=1
            shift
            ;;
        -j|--jobs)
            if [[ $# -lt 2 ]]; then
                echo "错误: $1 需要指定并行数 N" >&2
                exit 2
            fi
            JOBS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "错误: 未知选项 '$1'（使用 --help 查看帮助）" >&2
            exit 2
            ;;
    esac
done

START_TS="$(date +%s)"
OS_NAME="$(uname -s)"

log_step() {
    printf '\n\033[1;34m==>\033[0m \033[1m%s\033[0m\n' "$1"
}

log_ok() {
    printf '\033[1;32m  ✓\033[0m %s\n' "$1"
}

log_warn() {
    printf '\033[1;33m  !\033[0m %s\n' "$1"
}

verify_sha256_dir() {
    local dir="$1"
    local sums_file="${dir}/SHA256SUMS"
    [[ -f "${sums_file}" ]] || return 0

    if command -v shasum >/dev/null 2>&1; then
        (cd "${dir}" && shasum -a 256 -c SHA256SUMS >/dev/null)
    elif command -v sha256sum >/dev/null 2>&1; then
        (cd "${dir}" && sha256sum -c SHA256SUMS >/dev/null)
    else
        log_warn "未找到 shasum / sha256sum，跳过 ${sums_file} 校验"
        return 0
    fi
    log_ok "已校验资源目录: ${dir#"${REPO_ROOT}/"}"
}

# 1. 校验运行资源完整性
if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
    log_step "校验运行资源完整性"
    if [[ ! -d "${REPO_ROOT}/resources/studio" ]]; then
        echo "错误: 缺少算法资源目录 ${REPO_ROOT}/resources/studio" >&2
        exit 1
    fi
    verify_sha256_dir "${REPO_ROOT}/resources/studio"
    if [[ "${OS_NAME}" == "Darwin" ]]; then
        verify_sha256_dir "${REPO_ROOT}/resources/models/tracking"
    else
        verify_sha256_dir "${REPO_ROOT}/resources/models"
    fi
fi

# 2. 构建 Rust 工作区产物
log_step "构建 Rust 目标 (${PROFILE})"
CARGO_ARGS=(build)
if [[ "${PROFILE}" == "release" ]]; then
    CARGO_ARGS+=(--release)
fi
if [[ -n "${JOBS}" ]]; then
    CARGO_ARGS+=(-j "${JOBS}")
fi

if [[ "${BUILD_ALL_CRATES}" -eq 1 ]]; then
    CARGO_ARGS+=(--workspace)
else
    if [[ "${BUILD_CLI}" -eq 1 ]]; then
        CARGO_ARGS+=(-p pano-cli)
    fi
    if [[ "${BUILD_GUI}" != "0" ]]; then
        CARGO_ARGS+=(-p pano-workbench)
    fi
fi

if [[ "${NATIVE_CPU}" -eq 1 ]]; then
    export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-cpu=native"
    log_ok "已启用本机指令集优化: RUSTFLAGS='${RUSTFLAGS}'"
fi

(cd "${REPO_ROOT}" && cargo "${CARGO_ARGS[@]}")

# 3. 可选 Clippy 与测试
if [[ "${RUN_CLIPPY}" -eq 1 ]]; then
    log_step "运行 Clippy 静态检查"
    (cd "${REPO_ROOT}" && cargo clippy --no-deps -p pano-recipe-studio -p pano-workbench -p pano-cli -- -D warnings)
fi

if [[ "${RUN_TESTS}" -eq 1 ]]; then
    log_step "运行全工作区单元测试"
    TEST_ARGS=(test --workspace)
    if [[ -n "${JOBS}" ]]; then
        TEST_ARGS+=(-j "${JOBS}")
    fi
    (cd "${REPO_ROOT}" && cargo "${TEST_ARGS[@]}")
fi

# 4. 探测并构建 Qt 6 QML 工作台 GUI
detect_qt_prefix() {
    if [[ -n "${CMAKE_PREFIX_PATH:-}" || -n "${Qt6_DIR:-}" ]]; then
        return 0
    fi
    if [[ "${OS_NAME}" == "Darwin" ]]; then
        for prefix in /opt/homebrew/opt/qt /opt/homebrew /usr/local/opt/qt /usr/local; do
            if [[ -d "${prefix}/lib/cmake/Qt6" ]]; then
                export CMAKE_PREFIX_PATH="${prefix}"
                return 0
            fi
        done
        if command -v brew >/dev/null 2>&1; then
            local brew_qt
            brew_qt="$(brew --prefix qt 2>/dev/null || true)"
            if [[ -n "${brew_qt}" && -d "${brew_qt}/lib/cmake/Qt6" ]]; then
                export CMAKE_PREFIX_PATH="${brew_qt}"
                return 0
            fi
        fi
    else
        if command -v qtpaths6 >/dev/null 2>&1 || command -v qmake6 >/dev/null 2>&1; then
            return 0
        fi
        for dir in /usr/lib/*/cmake/Qt6 /usr/lib64/cmake/Qt6 /usr/lib/cmake/Qt6; do
            if [[ -d "${dir}" ]]; then
                return 0
            fi
        done
    fi
    return 1
}

BUILT_GUI_BIN=""
if [[ "${BUILD_GUI}" != "0" ]]; then
    if detect_qt_prefix; then
        if ! command -v cmake >/dev/null 2>&1; then
            if [[ "${BUILD_GUI}" == "1" ]]; then
                echo "错误: 未找到 cmake，无法构建 pano-workbench-qt" >&2
                exit 1
            fi
            log_warn "未找到 cmake，跳过 pano-workbench-qt"
        else
            CMAKE_BUILD_TYPE="Release"
            if [[ "${PROFILE}" == "debug" ]]; then
                CMAKE_BUILD_TYPE="Debug"
            fi
            QT_BUILD_DIR="${REPO_ROOT}/apps/workbench-qt/build"
            log_step "构建 Qt 6 工作台 GUI (${CMAKE_BUILD_TYPE})"

            CMAKE_CONF_ARGS=(
                -S "${REPO_ROOT}/apps/workbench-qt"
                -B "${QT_BUILD_DIR}"
                "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
                "-DPANO_RUST_PROFILE=${PROFILE}"
            )
            if [[ -n "${CMAKE_PREFIX_PATH:-}" ]]; then
                CMAKE_CONF_ARGS+=("-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}")
            fi
            if [[ ! -f "${QT_BUILD_DIR}/CMakeCache.txt" ]] && command -v ninja >/dev/null 2>&1; then
                CMAKE_CONF_ARGS+=(-G Ninja)
            fi

            cmake "${CMAKE_CONF_ARGS[@]}"

            CMAKE_BUILD_ARGS=(--build "${QT_BUILD_DIR}" --config "${CMAKE_BUILD_TYPE}")
            if [[ -n "${JOBS}" ]]; then
                CMAKE_BUILD_ARGS+=(--parallel "${JOBS}")
            fi
            cmake "${CMAKE_BUILD_ARGS[@]}"
            BUILT_GUI_BIN="${QT_BUILD_DIR}/bin/pano-workbench-qt"
        fi
    else
        if [[ "${BUILD_GUI}" == "1" ]]; then
            echo "错误: 未检测到 Qt 6 开发环境（可通过设置 CMAKE_PREFIX_PATH 指定 Qt 6 路径）" >&2
            exit 1
        fi
        log_warn "未检测到 Qt 6 开发环境，已跳过 pano-workbench-qt（仅输出 CLI 与核心库）"
    fi
fi

# 5. 构建汇总
ELAPSED="$(( $(date +%s) - START_TS ))"
TARGET_DIR="${REPO_ROOT}/target/${PROFILE}"

log_step "构建完成（耗时 ${ELAPSED}s）"
if [[ "${BUILD_CLI}" -eq 1 ]]; then
    [[ -x "${TARGET_DIR}/pano-export" ]] && log_ok "CLI 导出工具: ${TARGET_DIR}/pano-export"
    [[ -x "${TARGET_DIR}/pano-inspect" ]] && log_ok "CLI 诊断工具: ${TARGET_DIR}/pano-inspect"
fi
if [[ -f "${TARGET_DIR}/libpano_workbench.a" ]]; then
    log_ok "工作台静态库: ${TARGET_DIR}/libpano_workbench.a"
fi
if [[ -n "${BUILT_GUI_BIN}" && -x "${BUILT_GUI_BIN}" ]]; then
    log_ok "Qt 6 工作台:  ${BUILT_GUI_BIN}"
fi

if [[ "${RUN_APP}" -eq 1 && -n "${BUILT_GUI_BIN}" && -x "${BUILT_GUI_BIN}" ]]; then
    log_step "启动 pano-workbench-qt"
    exec "${BUILT_GUI_BIN}"
fi
