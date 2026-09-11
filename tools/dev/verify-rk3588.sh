#!/usr/bin/env bash
# 在 RK3588 开发板上复核当前工作树：推送 → 配置 → 构建 → ctest。
#
# 执行规则 R-C 要求每次合并两个平台都绿。macOS 侧在本机跑，aarch64 Linux 侧
# 跑在这块板子上。板子不需要任何远端凭据——代码是从本机直接推过去的。
#
#   PSK_RK_HOST   板子的 ssh 目标，默认 flange@172.17.30.177
#   PSK_RK_BARE   板子上的裸库路径，默认 ~/psk.git
#   PSK_RK_WORK   板子上的工作树路径，默认 ~/psk
#   PSK_RK_PRESET 要跑的预设，默认 linux-rk3588-dev
#
# 用法：
#   tools/dev/verify-rk3588.sh                 # 全量：构建 + 全部测试
#   tools/dev/verify-rk3588.sh -L migration    # 只跑某个 label，其余参数透传给 ctest
set -euo pipefail

host=${PSK_RK_HOST:-flange@172.17.30.177}
bare=${PSK_RK_BARE:-psk.git}
work=${PSK_RK_WORK:-psk}
preset=${PSK_RK_PRESET:-linux-rk3588-dev}

root=$(git rev-parse --show-toplevel)
cd "$root"

if [ -n "$(git status --porcelain)" ]; then
    echo "工作树不干净。板子上跑的是提交过的内容，先提交或 stash。" >&2
    git status --short >&2
    exit 1
fi

branch=$(git rev-parse --abbrev-ref HEAD)
head=$(git rev-parse HEAD)

echo "==> 初始化板子上的裸库（已存在则跳过）"
ssh "$host" "test -d $bare || git init --bare -b main $bare" >/dev/null

echo "==> 推送 $branch ($head) 到 $host:$bare"
# --no-verify 跳过 git-lfs 的 pre-push 钩子：板子上没装 git-lfs，而当前工作树
# 也没有任何 LFS 对象（.gitattributes 明确要求运行期载荷走普通 blob）。
git push --no-verify --force "ssh://$host/~/$bare" "HEAD:refs/heads/$branch"

echo "==> 在板子上同步工作树"
# 板子上那份是**可丢弃的镜像**，不是开发用的工作树：本机为了快速迭代常常直接
# rsync 过去，留下的改动没有保留价值。所以这里强制对齐——但只用 `git clean -fd`
# 而不带 -x，构建目录在 .gitignore 里，不会被删，增量构建得以保留。
ssh "$host" "
set -e
export GIT_LFS_SKIP_SMUDGE=1
test -d $work || git clone $bare $work
cd $work
git fetch origin
git checkout -f --detach $head
git clean -qfd
git rev-parse --short HEAD
"

echo "==> 配置并构建 preset=$preset"
ssh "$host" "cd $work && cmake --preset $preset && cmake --build --preset $preset --parallel \$(nproc)"

echo "==> ctest"
ssh "$host" "cd $work && ctest --preset $preset $*"
