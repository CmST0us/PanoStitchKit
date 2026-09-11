#!/bin/sh
# 重构期的产品边界检查。每条规则在引入它的阶段就能跑，见 docs/ROADMAP.md 第 5 节。
#
#   tools/dev/check-boundaries.sh --all
#   tools/dev/check-boundaries.sh --rule no-dji-runtime [--build-dir build/macos]
#
# 退出码 0 表示全部选中的规则通过。

set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
build_dir="$root/build/macos-dev"
rules=""
status=0

usage() {
    cat <<'USAGE'
usage: check-boundaries.sh [--all | --rule NAME]... [--build-dir DIR]

rules:
  no-dji-runtime          产品源码与静态库不依赖 DJI Studio 的真实二进制
  no-vendor-headers       中立模块不包含供应商 / 图形 / codec 头
  install-closure         安装清单不含研究、harness 或原始素材
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --all) rules="no-dji-runtime no-vendor-headers no-core-quaternion install-closure" ;;
        --rule) shift; rules="$rules $1" ;;
        --build-dir) shift; build_dir="$1" ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
    esac
    shift
done
[ -n "$rules" ] || { usage; exit 2; }

report() {  # report RULE RESULT DETAIL
    printf '%-20s %-6s %s\n' "$1" "$2" "$3"
    [ "$2" = "FAIL" ] && status=1
    return 0
}

# 只允许出现在 research/ 下的、指向 DJI 真实编译产物的运行期标记。
# 这里匹配的是可执行文件本身，不是同名 framework 里的纯数据子目录：
# ml_fis.framework/Resources 存放已提取的模型与配置，属于合法数据资源。
dji_markers='PanoPreview\.full\.bundle|ML_ImageStitcherInit|Versions/A/DualStitcher|libdInfer\.dylib|openmcv2\.framework/openmcv2|ml_fis\.framework/ml_fis|DJI Studio\.app|libMNN\.[0-9.]*dylib'

rule_no_dji_runtime() {
    # 1) 产品源码：注释里提到 DJI 函数名是允许的，字符串字面量里的路径不允许。
    hits=$(cd "$root" && grep -rnE "\"[^\"]*($dji_markers)" \
        src include apps examples 2>/dev/null \
        | grep -v '^apps/cli/stitch_macos.mm:.*_dyld_' || true)
    if [ -n "$hits" ]; then
        report no-dji-runtime FAIL "产品源码含 DJI 私有运行时路径"
        echo "$hits" | sed 's/^/    /'
        return 0
    fi

    # 2) 已构建的静态库不得引用私有 runtime 的符号或路径。
    lib="$build_dir/lib/libpanostitchkit.a"
    if [ -f "$lib" ]; then
        symbols=$(nm -u "$lib" 2>/dev/null | grep -E 'ML_ImageStitcher|EisInit|DjiPisFlowAiAbHost' || true)
        strings_hit=$(strings "$lib" 2>/dev/null | grep -E "$dji_markers" || true)
        if [ -n "$symbols" ] || [ -n "$strings_hit" ]; then
            report no-dji-runtime FAIL "libpanostitchkit.a 仍引用 DJI 私有运行时"
            return 0
        fi
        report no-dji-runtime PASS "源码与 $(basename "$lib") 均无 DJI 私有运行时依赖"
    else
        report no-dji-runtime PASS "源码无 DJI 私有运行时依赖（未找到已构建的库，跳过二进制检查）"
    fi
}

rule_no_vendor_headers() {
    # P1 起对 modules/ 生效；目录尚不存在时报告为待引入。
    if [ ! -d "$root/modules" ]; then
        report no-vendor-headers SKIP "modules/ 尚未建立（P1）"
        return 0
    fi
    hits=$(cd "$root" && grep -rnE '#include <(Metal|EGL|GLES[0-9]*|GLES/|cuda|rknn_api|rk_mpi|im2d|libavcodec)' modules 2>/dev/null || true)
    if [ -n "$hits" ]; then
        report no-vendor-headers FAIL "中立模块包含供应商头"
        echo "$hits" | sed 's/^/    /'
        return 0
    fi
    report no-vendor-headers PASS "中立模块无供应商头"
}

# Core 的通用四元数运算与 DJI 的数值约定**不是一回事**，而两者同名、同签名，
# 换过去不会报错、多数情况下测试也照样通过（下游把射线与坐标量化成 float，
# 双精度的末位差异被吃掉）。已经因此出过三次：view_hold、eis、panorama_remap
# 各一处 `.rotate()`，cameras/dji 五处 `.normalized()`。
#
# 所以由门禁挡住：复刻 DJI 数值行为的两棵树里不得直接调用 Core 的这几个方法，
# 必须走 `rotateDjiCompatible` / `normalizedDjiCompatible` /
# `normalizedForDjiViewHold` 这类显式命名的入口。
#
# `.norm()` 与 `.conjugate()` 不在禁用之列：实测它们与旧实现逐位相同。
rule_no_core_quaternion_in_dji_paths() {
    dirs=""
    [ -d "$root/plugins/recipes/studio1211" ] && dirs="$dirs plugins/recipes/studio1211"
    [ -d "$root/plugins/cameras/dji" ] && dirs="$dirs plugins/cameras/dji"
    if [ -z "$dirs" ]; then
        report no-core-quaternion SKIP "DJI 复刻树尚未建立"
        return 0
    fi
    # quaternion_slerp.cpp 是那几个 DJI 版实现本身的所在地，豁免。
    hits=$(cd "$root" && grep -rnE '\.(normalized|rotate|toMatrix)\(' $dirs \
        --include='*.cpp' --include='*.hpp' --include='*.mm' 2>/dev/null \
        | grep -v 'src/quaternion_slerp\.cpp' || true)
    if [ -n "$hits" ]; then
        report no-core-quaternion FAIL "DJI 复刻路径直接用了 Core 的四元数运算"
        echo "$hits" | sed 's/^/    /'
        return 0
    fi
    report no-core-quaternion PASS "DJI 复刻路径只用显式命名的 DJI 版运算"
}

rule_install_closure() {
    manifest="$build_dir/install_manifest.txt"
    if [ ! -f "$manifest" ]; then
        report install-closure SKIP "未找到 $manifest（先执行一次 cmake --install）"
        return 0
    fi
    hits=$(grep -E '/(research|harness|scratch|\.work)/' "$manifest" || true)
    if [ -n "$hits" ]; then
        report install-closure FAIL "安装清单包含研究制品"
        echo "$hits" | sed 's/^/    /'
        return 0
    fi
    report install-closure PASS "安装清单只含产品制品"
}

for rule in $rules; do
    case "$rule" in
        no-dji-runtime)   rule_no_dji_runtime ;;
        no-vendor-headers) rule_no_vendor_headers ;;
        no-core-quaternion) rule_no_core_quaternion_in_dji_paths ;;
        install-closure)  rule_install_closure ;;
        *) echo "unknown rule: $rule" >&2; exit 2 ;;
    esac
done

exit $status
