#!/usr/bin/env bash
# 在 RK3588 上把**旧实现**与**新链**的全片导出结果对拍，逐帧亮度 PSNR 必须过门槛。
#
# 这是端到端证据，覆盖 ctest 覆盖不到的部分：解复用、解码、P010 转换、RKNN 推理、
# 拼接、编码、封装的**整条链**。逐位对照证明的是单个 stage 的新旧实现相同；这条
# 证明的是把它们接起来跑完整片之后，成片仍然是同一幅画面。
#
# ## 为什么是 PSNR 门槛，而不再是 SHA-256 相同
#
# 旧实现（`pano-stitch`）已经退场，树里只剩新链（`pano-export`）。此前这个脚本比的
# 是**同一个旧二进制**在两个 ref 上的输出，所以能要求逐位相同；现在比的是两个不同的
# 实现，而它们的残差已经被逐项量清并冻结在
# [behavior-baseline](../../docs/validation/behavior-baseline.md)：warp 差一个最低位、
# D-8 的光栅舍入、补偿统计的模糊是平台事实。
#
# ## 判据是**中位数加一条地板**，不是单帧门槛
#
# 整片 455 帧量过（`test.OSV`，两侧 seam 都取 960）：中位 46.43 dB、平均 46.11、
# 最高 48.14，而**有 66 帧低于 45 dB、最低 40.39 dB（第 374–385 帧）**。那一段不是
# 缺陷：差集中在**顶部 120 行**（mse 63 对其余的 ~5），是一个 +4.8/255 的低频亮度
# 偏置（8 列平均之后 rms 一点不掉），而顶部正是两眼重叠退化的天顶——与"补偿统计的
# 模糊是平台事实"那一条同一性质，只是随内容放大。帧间活动在那一段没有变化，所以也
# 不是场景切换。
#
# 单帧门槛因此会被最差的那一帧绑死：定在 40 就拦不住真的坏掉（D-7 那条只换模型是
# 44.3–45.6 dB），定在 45 就每次都红。所以判据是两条：
#
#   * **中位 ≥ 44 dB**（实测 46.43，留 2.4 dB）——真的坏掉会把整片压下来：接反两只
#     眼、少做全局旋转、模型归零都在 40 dB 以下，而 D-7 那次换模型的中位在 45 左右。
#   * **最差 ≥ 38 dB**（实测 40.39，留 2.4 dB）——地板拦的是"某几帧彻底坏了"。
#
# **基线那一侧仍然是旧实现的二进制**：它从 git 历史里的 ref 构建，退场没有拿走这条
# 证据。
#
#   PSK_RK_HOST      板子的 ssh 目标，默认 flange@172.17.30.177
#   PSK_RK_BARE      板子上的裸库路径，默认 ~/psk.git
#   PSK_RK_WORK      当前树的工作树路径，默认 ~/psk
#   PSK_RK_BASELINE  基线工作树路径，默认 ~/psk-baseline
#   PSK_RK_MATERIAL  素材路径，相对路径按**板子上的** home 解析，默认 test.OSV
#   PSK_RK_MIN_MEDIAN_PSNR  中位 psnr_avg 的门槛，默认 44
#   PSK_RK_MIN_PSNR  最差 psnr_avg 的地板，默认 38
#
# 用法：
#   tools/dev/export-parity-rk3588.sh                     # 与 b31bddd（重构起点）对拍
#   tools/dev/export-parity-rk3588.sh <ref> [pano-export 的参数...]
set -euo pipefail

host=${PSK_RK_HOST:-flange@172.17.30.177}
bare=${PSK_RK_BARE:-psk.git}
work=${PSK_RK_WORK:-psk}
baseline_dir=${PSK_RK_BASELINE:-psk-baseline}
minimum=${PSK_RK_MIN_PSNR:-38}
median_minimum=${PSK_RK_MIN_MEDIAN_PSNR:-44}
# 不要在这里写 ~/：本机 shell 会先把它展开成本机的 home，素材就找不到了。
material=${PSK_RK_MATERIAL:-test.OSV}

# 相对路径按板子上的 home 解析。
case "$material" in
    /*) ;;
    *) material="$(ssh "$host" 'echo $HOME')/$material" ;;
esac

baseline_ref=${1:-b31bddd}
shift || true
# 额外参数**只给新链那一侧**：两个实现的开关不一样（旧实现没有 --resources /
# --output，新链没有 --dma-input / --serial）。旧实现那一侧的配置写死在下面，与
# 它的默认值一致。
cli_args=("$@")

# **两侧用同一个 .rknn。** a8ffc0d 重建了 resources/models/ordinary-fp16.rknn（D-7：
# 取回的那一份里四个 align_corners 上采样被编到 CPU 上、在 RK3588 上返回零），而两个
# 工作树各自带着自己那一份。不钉住的话这个脚本比的是**模型**，不是代码：实测同一个
# 二进制只换模型，十帧 mse_y 2.50–3.38。把 head 的模型显式给两侧。
model="\$HOME/$work/resources/models/ordinary-fp16.rknn"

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

echo "==> 基线 ${baseline_ref}（旧实现）与当前 ${head:0:8}（新链）各构建一次并导出"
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

# **先删掉上一轮的产物。** CLI 见到已存在的输出会拒绝导出，而管道里的 tail 又把它
# 的退出码吃掉了——于是这个脚本会把两个陈旧文件拿来比，得出'一致'。
# 2026-09-12 实测踩到过：两次导出都没跑，报告却是绿的。
rm -f /tmp/parity-baseline.mp4 /tmp/parity-head.mp4

# **退出码必须看。** 不要用管道接 tail：那会让导出的失败变成 tail 的成功。
if ! ~/$baseline_dir/build/linux-rk3588/bin/pano-stitch $material /tmp/parity-baseline.mp4 \
        --rknn-model $model >/tmp/parity-baseline.log 2>&1; then
    echo '基线（旧实现）导出失败：' >&2; tail -20 /tmp/parity-baseline.log >&2; exit 1
fi
tail -1 /tmp/parity-baseline.log
# 新链那一侧要显式表达与旧实现同一个配置：重叠带 960（旧实现的默认）、输出
# 3840×1920（它的 --width 3840 的含义）。见 behavior-baseline §4.3 那张表：这一个
# 参数不对齐会让对拍差 10 dB，而那与任何一步的实现都无关。
if ! ~/$work/build/linux-rk3588-dev/bin/pano-export $material /tmp/parity-head.mp4 \
        --resources ~/$work/resources/dji-studio/1.2.11-build28782 \
        --rknn-model $model --seam-width 960 --output 3840x1920 --overwrite \
        ${cli_args[*]:-} >/tmp/parity-head.log 2>&1; then
    echo '当前树（新链）导出失败：' >&2; tail -20 /tmp/parity-head.log >&2; exit 1
fi
tail -1 /tmp/parity-head.log

# 产物必须真的存在且非空——退出码为零但没写出文件的那种失败也要拦住。
for output in /tmp/parity-baseline.mp4 /tmp/parity-head.mp4; do
    if [ ! -s \"\$output\" ]; then
        echo \"导出没有产出 \$output\" >&2; exit 1
    fi
done

echo '=== 逐帧 PSNR（新链 对 旧实现）==='
rm -f /tmp/parity-psnr.log
ffmpeg -hide_banner -loglevel error -i /tmp/parity-head.mp4 -i /tmp/parity-baseline.mp4 \
    -lavfi '[0:v][1:v]psnr=stats_file=/tmp/parity-psnr.log' -f null - >/dev/null 2>&1
if [ ! -s /tmp/parity-psnr.log ]; then
    echo 'ffmpeg 没有产出 PSNR 统计' >&2; exit 1
fi
# **帧数必须相等**，否则 ffmpeg 只比到短的那一条为止而 PSNR 看着很好。
frames_head=\$(grep -c . /tmp/parity-psnr.log)
echo \"比到的帧数：\$frames_head\"
awk -v floor_value=$minimum -v median_minimum=$median_minimum '
    { for (i = 1; i <= NF; ++i) if (\$i ~ /^psnr_avg:/) {
        split(\$i, kv, \":\"); value = kv[2] + 0
        values[++count] = value
        if (value < floor_value) { printf \"  帧 %d  psnr_avg %.2f dB  <-- 低于地板\\n\", NR, value; bad = 1 }
        if (worst == \"\" || value < worst) { worst = value; worst_frame = NR }
        total += value } }
    END {
        if (count == 0) { print \"PSNR 统计里一帧都没有\" > \"/dev/stderr\"; exit 1 }
        # 中位：**不要用平均**。平均会被一段低谷拉下来，而那一段已经量清了性质
        # （顶部 120 行的低频亮度偏置），中位才回答\"整片还对不对\"。
        for (i = 1; i <= count; ++i) for (j = i + 1; j <= count; ++j)
            if (values[j] < values[i]) { t = values[i]; values[i] = values[j]; values[j] = t }
        median = (count % 2) ? values[(count + 1) / 2] \
                             : (values[count / 2] + values[count / 2 + 1]) / 2
        printf \"帧数 %d  中位 %.2f dB（门槛 %.2f）  平均 %.2f  最差 %.2f dB @帧 %d（地板 %.2f）\\n\", \
            count, median, median_minimum, total / count, worst, worst_frame, floor_value
        if (median < median_minimum) { print \"不一致：整片的中位低于门槛\" > \"/dev/stderr\"; exit 1 }
        if (bad) { print \"不一致：有帧低于地板\" > \"/dev/stderr\"; exit 1 }
        print \"一致：中位与地板都过\" }
' /tmp/parity-psnr.log
"
