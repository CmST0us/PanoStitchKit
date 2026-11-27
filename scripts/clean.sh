#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Proprietary
# PanoStitchKit 一键清理脚本（安全清理编译产物与临时文件，绝不触碰 resources/ 与 data/）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CLEAN_RUST=1
CLEAN_QT=1
CLEAN_LEGACY_BUILD=1
CLEAN_PYCACHE=1
DRY_RUN=0

usage() {
    cat <<'EOF'
用法: ./scripts/clean.sh [选项]

一键清理 PanoStitchKit 的编译缓存与临时构建目录（不会删除 resources/、data/ 或 third_party/ 中的受管资产）。

清理范围（默认全部启用）:
  - target/                     Cargo 构建产物
  - apps/workbench-qt/build/    Qt 6 QML 工作台 CMake/Ninja 构建产物
  - build/ 与 dist/             顶层 CMake / 打包输出目录
  - scripts/__pycache__/ 等     Python 字节码缓存与临时导出残留文件

选项:
  --qt-only         仅清理 Qt 6 工作台构建目录（保留 Rust target/ 缓存）
  --rust-only       仅清理 Rust target/ 构建目录（保留 Qt 构建目录）
  -n, --dry-run     仅预览待清理目录及占用空间，不执行删除
  -h, --help        显示本帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qt-only)
            CLEAN_RUST=0
            CLEAN_QT=1
            CLEAN_LEGACY_BUILD=0
            CLEAN_PYCACHE=0
            shift
            ;;
        --rust-only)
            CLEAN_RUST=1
            CLEAN_QT=0
            CLEAN_LEGACY_BUILD=0
            CLEAN_PYCACHE=0
            shift
            ;;
        -n|--dry-run)
            DRY_RUN=1
            shift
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

REMOVED_ANY=0

remove_dir() {
    local dir="$1"
    [[ -e "${dir}" ]] || return 0
    local rel="${dir#"${REPO_ROOT}/"}"
    local size
    size="$(du -sh "${dir}" 2>/dev/null | awk '{print $1}' || echo "?")"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '  [预览] 将删除 %-32s (%s)\n' "${rel}/" "${size}"
    else
        rm -rf "${dir}"
        printf '\033[1;32m  ✓\033[0m 已清理 %-32s (%s)\n' "${rel}/" "${size}"
    fi
    REMOVED_ANY=1
}

printf '\033[1;34m==>\033[0m \033[1m清理 PanoStitchKit 构建产物\033[0m\n'

if [[ "${CLEAN_RUST}" -eq 1 ]]; then
    remove_dir "${REPO_ROOT}/target"
fi

if [[ "${CLEAN_QT}" -eq 1 ]]; then
    remove_dir "${REPO_ROOT}/apps/workbench-qt/build"
fi

if [[ "${CLEAN_LEGACY_BUILD}" -eq 1 ]]; then
    remove_dir "${REPO_ROOT}/build"
    remove_dir "${REPO_ROOT}/dist"
fi

if [[ "${CLEAN_PYCACHE}" -eq 1 ]]; then
    while IFS= read -r -d '' pycache_dir; do
        remove_dir "${pycache_dir}"
    done < <(find "${REPO_ROOT}/scripts" -type d -name "__pycache__" -print0 2>/dev/null || true)

    while IFS= read -r -d '' tmp_file; do
        rel="${tmp_file#"${REPO_ROOT}/"}"
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            printf '  [预览] 将删除临时文件 %s\n' "${rel}"
        else
            rm -f "${tmp_file}"
            printf '\033[1;32m  ✓\033[0m 已清理临时文件 %s\n' "${rel}"
        fi
        REMOVED_ANY=1
    done < <(find "${REPO_ROOT}" -maxdepth 2 -type f \( -name ".*.panostitchkit-*" -o -name "*.py[cod]" \) -print0 2>/dev/null || true)
fi

if [[ "${REMOVED_ANY}" -eq 0 ]]; then
    printf '  工作区已是干净状态，无需清理。\n'
fi
