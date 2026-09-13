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
  platform-stub-parity    Metal provider 的条件编译两半定义同一组入口
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --all) rules="no-dji-runtime no-vendor-headers no-core-quaternion install-closure platform-stub-parity" ;;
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
    #
    # **`src` 与 `include` 已经不在这张表里**：旧实现退场了。现在的产品源码是
    # modules / platforms / plugins / assembly / apps 这五棵树，检查范围跟着走——
    # 漏掉一棵不会报错，只会让那棵树上的一条私有路径无人拦。
    hits=$(cd "$root" && grep -rnE "\"[^\"]*($dji_markers)" \
        modules platforms plugins assembly apps examples 2>/dev/null || true)
    if [ -n "$hits" ]; then
        report no-dji-runtime FAIL "产品源码含 DJI 私有运行时路径"
        echo "$hits" | sed 's/^/    /'
        return 0
    fi

    # 2) 已构建的**产品二进制**不得引用私有 runtime 的符号或路径。
    #
    # 此前查的是旧库那一个 .a。它退场之后产品制品是两个命令加二十几个静态库，
    # 而只查其中一个等于不查——所以这里查装进 bin/ 的那两个可执行文件：它们是
    # 整条链的闭包，任何一个静态库带进来的私有依赖都会出现在里面。
    binaries=$(ls "$build_dir"/bin/pano-export "$build_dir"/bin/pano-inspect \
        2>/dev/null || true)
    if [ -z "$binaries" ]; then
        report no-dji-runtime PASS "源码无 DJI 私有运行时依赖（未找到已构建的命令，跳过二进制检查）"
        return 0
    fi
    for binary in $binaries; do
        symbols=$(nm -u "$binary" 2>/dev/null | grep -E 'ML_ImageStitcher|EisInit|DjiPisFlowAiAbHost' || true)
        strings_hit=$(strings "$binary" 2>/dev/null | grep -E "$dji_markers" || true)
        if [ -n "$symbols" ] || [ -n "$strings_hit" ]; then
            report no-dji-runtime FAIL "$(basename "$binary") 仍引用 DJI 私有运行时"
            return 0
        fi
    done
    report no-dji-runtime PASS "源码与 pano-export / pano-inspect 均无 DJI 私有运行时依赖" 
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

rule_platform_stub_parity() {
    # Metal provider 在**所有平台**都编译（配方用目标切分而不是 #ifdef），所以它
    # 每个 `#if defined(__APPLE__)` 的两半必须定义**同一组**入口。只在 Apple 那半
    # 实现一条新入口，在 macOS 上一切正常，到板子上才链不起来——2026-09-12 因此
    # 废掉一整轮板子验证（`encodeGlobalRotationInto`）。
    #
    # 判据很直接：头文件里声明的每一个函数名，在对应的 .cpp 里必须在 `#if
    # defined(__APPLE__)` 与 `#else` 两半各出现一次定义。名字比签名好用——签名换行
    # 的方式在两半里不同，而漏掉一条入口时名字一定只出现一次。
    missing=$(cd "$root" && python3 - <<'PYCHECK'
import pathlib
import re

root = pathlib.Path('.')
problems = []

def halves(text):
    # 文件里每一个 __APPLE__ 块的两半，拼起来返回。
    #
    # 要数嵌套，也要允许多个块：两半里面还会有别的条件编译（内建 AIR 那一段就
    # 是），而同一个文件里可以有好几个 __APPLE__ 块（context.cpp 有三个，其中两个
    # 没有 else）。取第一个 else 会把上半截断，于是本来两边都有的入口被报成只有
    # 一边——这条规则自己就栽过一次。
    lines = text.splitlines(keepends=True)
    appleParts = []
    otherParts = []
    index = 0
    while index < len(lines):
        if not lines[index].startswith('#if defined(__APPLE__)'):
            index += 1
            continue
        depth = 0
        middle = None
        finish = None
        for cursor in range(index, len(lines)):
            line = lines[cursor]
            if line.startswith('#if'):
                depth += 1
            elif line.startswith('#else') and depth == 1:
                middle = cursor
            elif line.startswith('#endif'):
                depth -= 1
                if depth == 0:
                    finish = cursor
                    break
        if finish is None:
            return None
        if middle is None:
            appleParts.append(''.join(lines[index:finish]))
        else:
            appleParts.append(''.join(lines[index:middle]))
            otherParts.append(''.join(lines[middle:finish]))
        index = finish + 1
    return ''.join(appleParts), ''.join(otherParts)

for header in sorted(root.glob('platforms/providers/metal/include/pano/platforms/metal/**/*.hpp')):
    source = root / 'platforms/providers/metal/src' / header.relative_to(
        'platforms/providers/metal/include/pano/platforms/metal').with_suffix('.cpp')
    if not source.exists():
        continue
    text = source.read_text()
    if '#if defined(__APPLE__)' not in text:
        continue
    split = halves(text)
    if split is None:
        problems.append(f'{source}: 条件编译块没有配对的 #endif')
        continue
    apple, other = split
    if not other:
        # 整个文件只有"Apple 才编译"的片段，没有两半可比。
        continue
    declared = re.findall(r'^(?:Status|Result<[^>]*>|void|bool)\s+(\w+)\(',
                          header.read_text(), re.M)
    for name in sorted(set(declared)):
        # 只看在 Apple 那半真的有定义的入口：纯数据入口不在条件编译里。
        if re.search(r'\b' + name + r'\s*\(', apple) is None:
            continue
        if re.search(r'\b' + name + r'\s*\(', other) is None:
            problems.append(f'{source}: {name} 只有 Apple 那一半有定义')
print('\n'.join(problems))
PYCHECK
)
    if [ -n "$missing" ]; then
        report platform-stub-parity FAIL "Metal provider 的条件编译两半不对称"
        echo "$missing" | sed 's/^/    /'
        return 0
    fi
    report platform-stub-parity PASS "Metal provider 的每条入口两半都有定义"
}

for rule in $rules; do
    case "$rule" in
        no-dji-runtime)   rule_no_dji_runtime ;;
        no-vendor-headers) rule_no_vendor_headers ;;
        no-core-quaternion) rule_no_core_quaternion_in_dji_paths ;;
        install-closure)  rule_install_closure ;;
        platform-stub-parity) rule_platform_stub_parity ;;
        *) echo "unknown rule: $rule" >&2; exit 2 ;;
    esac
done

exit $status
