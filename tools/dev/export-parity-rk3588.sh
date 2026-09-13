#!/usr/bin/env bash
# 在 RK3588 上对拍两个 ref 的全片导出结果：重构前 vs 当前，SHA-256 必须相同。
#
# 这是端到端证据，覆盖 ctest 覆盖不到的部分：解复用、解码、P010 转换、RKNN
# 推理、拼接、编码、封装的**整条链**。逐位对照证明的是单个 stage 的新旧实现
# 相同；这条证明的是把它们接起来跑完整片之后，输出仍然一位未变。
#
#   PSK_RK_HOST      板子的 ssh 目标，默认 flange@172.17.30.177
#   PSK_RK_BARE      板子上的裸库路径，默认 ~/psk.git
#   PSK_RK_WORK      当前树的工作树路径，默认 ~/psk
#   PSK_RK_BASELINE  基线工作树路径，默认 ~/psk-baseline
#   PSK_RK_MATERIAL  素材路径，相对路径按**板子上的** home 解析，默认 test.OSV
#
# 用法：
#   tools/dev/export-parity-rk3588.sh                  # 与 b31bddd（重构起点）对拍
#   tools/dev/export-parity-rk3588.sh <ref> [cli 参数...]
set -euo pipefail

host=${PSK_RK_HOST:-flange@172.17.30.177}
bare=${PSK_RK_BARE:-psk.git}
work=${PSK_RK_WORK:-psk}
baseline_dir=${PSK_RK_BASELINE:-psk-baseline}
# 不要在这里写 ~/：本机 shell 会先把它展开成本机的 home，素材就找不到了。
material=${PSK_RK_MATERIAL:-test.OSV}

# 相对路径按板子上的 home 解析。
case "$material" in
    /*) ;;
    *) material="$(ssh "$host" 'echo $HOME')/$material" ;;
esac

baseline_ref=${1:-b31bddd}
shift || true
cli_args=("$@")

# **两侧用同一个 .rknn。** a8ffc0d 重建了 resources/models/ordinary-fp16.rknn（D-7：
# 取回的那一份里四个 align_corners 上采样被编到 CPU 上、在 RK3588 上返回零），而两个
# 工作树各自带着自己那一份。不钉住的话这个脚本比的是**模型**，不是代码：实测同一个
# 二进制只换模型，十帧 mse_y 2.50–3.38。把 head 的模型显式给两侧，它才回到"证明重构
# 没有改变端到端输出"这件事上。
model_pin="--rknn-model \$HOME/$work/resources/models/ordinary-fp16.rknn"

root=$(git rev-parse --show-toplevel)
cd "$root"
if [ -n "$(git status --porcelain)" ]; then
    echo "工作树不干净。板子上跑的是提交过的内容，先提交或 stash。" >&2
    exit 1
fi
head=$(git rev-parse HEAD)

echo "==> 推送 $head"
ssh "$host" "test -d $bare || git init --bare -b main $bare" >/dev/null
git push --no-verify --force "ssh://$host/~/$bare" "HEAD:refs/heads/main"

echo "==> 基线 $baseline_ref 与当前 ${head:0:8} 各构建一次并导出"
ssh "$host" "
set -e
export GIT_LFS_SKIP_SMUDGE=1
cd ~/$work
git fetch origin
git worktree list | grep -q '$baseline_dir' || git worktree add --detach ~/$baseline_dir $baseline_ref
cd ~/$baseline_dir && git checkout -f --detach $baseline_ref && git clean -qfd
cmake --preset linux-rk3588 >/dev/null
cmake --build --preset linux-rk3588 --parallel \$(nproc) >/dev/null
cd ~/$work && git checkout -f --detach $head && git clean -qfd
cmake --preset linux-rk3588-dev >/dev/null
cmake --build --preset linux-rk3588-dev --parallel \$(nproc) >/dev/null

# **先删掉上一轮的产物。** CLI 见到已存在的输出会拒绝导出
# （stage=failed error=Output already exists），而管道里的 tail 又把它的退出码
# 吃掉了——于是这个脚本会把**两个陈旧文件**的摘要拿来比，得出"一致"。
# 2026-09-12 实测踩到过：两次导出都没跑，报告却是绿的。
rm -f /tmp/parity-baseline.mp4 /tmp/parity-head.mp4

# **退出码必须看。** 不要用管道接 tail：那会让 pano-stitch 的失败变成 tail 的成功。
# 日志留到文件里，失败时把它打出来。
if ! ~/$baseline_dir/build/linux-rk3588/bin/pano-stitch $material /tmp/parity-baseline.mp4 $model_pin ${cli_args[*]:-} >/tmp/parity-baseline.log 2>&1; then
    echo '基线导出失败：' >&2; tail -20 /tmp/parity-baseline.log >&2; exit 1
fi
tail -1 /tmp/parity-baseline.log
if ! ~/$work/build/linux-rk3588-dev/bin/pano-stitch $material /tmp/parity-head.mp4 $model_pin ${cli_args[*]:-} >/tmp/parity-head.log 2>&1; then
    echo '当前树导出失败：' >&2; tail -20 /tmp/parity-head.log >&2; exit 1
fi
tail -1 /tmp/parity-head.log

# 产物必须真的存在且非空——退出码为零但没写出文件的那种失败也要拦住。
for output in /tmp/parity-baseline.mp4 /tmp/parity-head.mp4; do
    if [ ! -s "\$output" ]; then
        echo "导出没有产出 \$output" >&2; exit 1
    fi
done

echo '=== SHA-256 ==='
sha256sum /tmp/parity-baseline.mp4 /tmp/parity-head.mp4
a=\$(sha256sum /tmp/parity-baseline.mp4 | cut -d' ' -f1)
b=\$(sha256sum /tmp/parity-head.mp4 | cut -d' ' -f1)
if [ \"\$a\" = \"\$b\" ]; then echo '一致：重构没有改变端到端输出'; else echo '不一致：重构改变了端到端输出' >&2; exit 1; fi
"
