"""把 PostProcesser 的 warp 与 blend 对着系统的 Core ML 验一遍。

## 它为什么在树里

`mil_numpy.py` 是 C++ 移植的参照，而"参照对不对"这件事必须可复现——只在某一次会话里
跑过的对拍等于没有。这个脚本一条命令走完：解密模型包 → 造确定性输入 → NumPy 求值 →
系统 Core ML 求值 → 逐输出比。

只在 macOS 上能跑（要 Core ML），而且要 Xcode 的 `swiftc`。板子上跑不了，也不需要：
这一步问的是"参照与 Apple 那条产品路径是否一致"。

## 用法

    python3 scripts/models/verify_post_processing.py \
        resources/dji-studio/1.2.11-build28782 --geometry 384x3840

No model data is sent over the network.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mil_graph import decrypt, load
from mil_numpy import evaluate

RUNNER = Path(__file__).resolve().parent.parent.parent / "tools" / "dev" / "coreml_run.swift"


def stage(package, target):
    """把一包 `.mlmodelc` 解密到 `target`，保持目录结构。"""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for path in sorted(package.rglob("*")):
        relative = path.relative_to(package)
        if path.is_dir():
            (target / relative).mkdir(parents=True, exist_ok=True)
            continue
        out = target / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.name.endswith(".eng.enc"):
            out.with_name(path.name[: -len(".eng.enc")]).write_bytes(decrypt(path))
        else:
            out.write_bytes(path.read_bytes())
    return target


def fixture(program):
    """确定性输入，**只用整数运算**。

    遮罩要有过渡带、图像要有高频，否则那些 max_pool 与 resample 在夹具上恒等，
    对拍就成了空的。

    这里一个 `sin` 都没有是有意的：同一份夹具要在 Python 与 C++ 里**逐位**相同，
    而 libm 的超越函数在不同平台上最后一位不保证一样——那一位会让"C++ 与参照差
    多少"这件事混进一个与被测代码无关的变量。下面每个数都是"小整数除以 2 的幂"，
    在 float32 里精确。取模的两侧都非负，所以 Python 的 `%` 与 C 的一致。
    """
    inputs = {}
    for name, _, shape in program.inputs:
        side = 1 if name.endswith("01") else 0
        channels, height, width = shape[-3], shape[-2], shape[-1]
        rows = np.arange(height, dtype=np.int64)[:, None]
        columns = np.arange(width, dtype=np.int64)[None, :]
        planes = []
        for channel in range(channels):
            if name.startswith("image_hr") or name.startswith("warped_image"):
                # 两个三角波之和。**梯度刻意压到 1e-3/px 量级**：Core ML 把归一化
                # 坐标舍到 fp16（实测等效 0.08 px），图像越陡那一位就被放得越大，
                # 于是"参照对不对"会被一个与算法无关的量支配。折点仍然在（每 ~85
                # 列、~19 行一个），所以双线性插值在这上面不是恒等的。
                tx = np.abs(((columns * 3) % 512) - 256)
                ty = np.abs(((rows * 5) % 192) - 96)
                value = (tx * 4 + ty * 2 + channel * 96 + side * 37) / 8192.0
            elif name.startswith("mask_lr") or name.startswith("warped_mask"):
                # 波浪形的带边界，外加 64 级过渡。**过渡要宽**：产品的 alpha
                # 遮罩是羽化的，而每像素跳 1/8 的陡边会把 Core ML 那 fp16 的坐标
                # 舍入放大成 5e-5，让对拍的门槛被一个与算法无关的量决定。
                edge = rows + ((columns * 3) % 11) - 5
                distance = (64 - edge) if side == 0 else (edge - 32)
                value = np.clip(distance, 0, 64) / 64.0
            elif name.startswith("flow"):
                if channel == 0:
                    value = (((columns * 7 + rows * 13) % 257) - 128) / 32.0
                else:
                    value = (((columns * 11 + rows * 5) % 129) - 64) / 16.0
                if side == 1:
                    value = -value
            else:
                raise ValueError("夹具不认识这个输入：" + name)
            planes.append(np.broadcast_to(value, (height, width)))
        stacked = np.stack(planes).astype(np.float32).astype(np.float64)
        inputs[name] = stacked.reshape(shape).copy()
    return inputs


# 摘要的采样规则。**与 C++ 用例里那一份必须一致**：`(i · 104729) mod size`。
# 104729 是素数，与这里所有的 size 互素，所以 1024 个点铺满整张图。
DIGEST_SAMPLES = 1024
DIGEST_STRIDE = 104729
# 摘要里输出的顺序。写死是有意的：按 dict 的顺序会随图变，而那会让两侧错位而
# 每个数都"看起来像浮点噪声"。
WARP_DIGEST_ORDER = ("warped_image_00", "warped_image_01",
                     "warped_mask_00", "warped_mask_01")
BLEND_DIGEST_ORDER = ("stitched",)


def digest(values):
    flat = np.asarray(values, dtype=np.float64).ravel()
    picks = [flat[(index * DIGEST_STRIDE) % flat.size]
             for index in range(DIGEST_SAMPLES)]
    return np.asarray(picks, dtype=np.float32), flat


def emit_digest(target, stem, order, reference):
    target.mkdir(parents=True, exist_ok=True)
    samples = []
    lines = []
    for name in order:
        picked, flat = digest(reference[name])
        samples.append(picked)
        lines.append(f"{name:18s} n={flat.size:9d} mean={flat.mean():+.9g} "
                     f"min={flat.min():+.9g} max={flat.max():+.9g}")
    (target / f"{stem}.f32").write_bytes(
        np.concatenate(samples).astype(np.float32).tobytes())
    (target / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    print(f"摘要已写出：{target / (stem + '.f32')}")
    for line in lines:
        print("  " + line)


def run_coreml(runner, package, inputs, work):
    indir, outdir = work / "in", work / "out"
    indir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, array in inputs.items():
        array.astype(np.float32).tofile(indir / f"{name}.f32")
    subprocess.run([str(runner), str(package), str(indir), str(outdir)],
                   check=True, stdout=subprocess.DEVNULL)
    return outdir


def compare(label, reference, coreml_dir, tolerance):
    worst = 0.0
    for name, value in reference.items():
        want = np.fromfile(coreml_dir / f"{name}.f32", dtype=np.float32).astype(np.float64)
        got = np.asarray(value, dtype=np.float64).ravel()
        if want.size != got.size:
            print(f"  {label}/{name}: 元素数不同 {want.size} vs {got.size}")
            return False
        correlation = (float(np.corrcoef(want, got)[0, 1])
                       if want.std() and got.std() else float("nan"))
        difference = float(np.abs(want - got).max())
        worst = max(worst, difference)
        print(f"  {label}/{name:18s} corr={correlation:+.8f} "
              f"max_diff={difference:.7f} peak={np.abs(want).max():.5f}")
    ok = worst <= tolerance
    print(f"  {label}: 最大差 {worst:.7f}（门槛 {tolerance:g}）"
          f" —— {'一致' if ok else '不一致'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path, help="已提取的 1.2.11 资源根")
    parser.add_argument("--geometry", default="384x3840",
                        help="PostProcesser 的几何：384x3840 / 600x6000 / 768x7680")
    parser.add_argument("--emit-digest", type=Path, default=None,
                        help="把 warp 参照的摘要写到这个目录，给 C++ 的对拍用")
    args = parser.parse_args()
    if sys.platform != "darwin":
        print("这一步要系统的 Core ML，只能在 macOS 上跑")
        return 77

    root = args.resources / "ml_fis.framework" / "Resources" / "model"
    warp_pack = root / f"PostProcesser+WithoutBlending_{args.geometry}.mlmodelc"
    blend_pack = root / f"PostProcesser+OnlyBlending_{args.geometry}.mlmodelc"
    for path in (warp_pack, blend_pack):
        if not path.is_dir():
            print(f"找不到模型包：{path}")
            return 1

    with tempfile.TemporaryDirectory(prefix="psk-post-") as scratch:
        work = Path(scratch)
        runner = work / "coreml_run"
        subprocess.run(["xcrun", "swiftc", "-O", str(RUNNER), "-o", str(runner)],
                       check=True)

        ok = True
        warp = load(warp_pack)
        warp_inputs = fixture(warp)
        warp_reference = evaluate(warp, warp_inputs)
        warp_coreml = run_coreml(runner, stage(warp_pack, work / "warp.mlmodelc"),
                                 warp_inputs, work / "warp")
        # ## 两个门槛为什么不同
        #
        # warp 的输出是**输入图像/遮罩的一次重采样**，所以残差 = 输入的梯度 ×
        # 坐标的舍入。Core ML 把归一化坐标舍到 fp16（在一份每像素跳 1/256 的陡
        # 夹具上量到等效 0.08 px），这一位不是参照的错，也无法从参照这边消掉。
        # 实测：图像 2.1e-6（梯度压到 1e-3/px），遮罩 1.0e-5（羽化带每像素 1/64）。
        # blend 的输出是几张图的加权和，没有重采样，所以它是 1e-7 量级——那条仍
        # 按 1e-5 收着，两条门槛不该合成一条。
        ok &= compare("warp", warp_reference, warp_coreml, 2e-5)

        # blend 的输入是 **warp 的真实输出**：那是它在链上真正收到的东西。
        blend = load(blend_pack)
        blend_inputs = {
            name: np.fromfile(warp_coreml / f"{name}.f32",
                              dtype=np.float32).astype(np.float64).reshape(shape)
            for name, _, shape in blend.inputs}
        blend_reference = evaluate(blend, blend_inputs)
        blend_coreml = run_coreml(runner, stage(blend_pack, work / "blend.mlmodelc"),
                                  blend_inputs, work / "blend")
        ok &= compare("blend", blend_reference, blend_coreml, 1e-5)

        if args.emit_digest is not None:
            # blend 的摘要**不能**建立在上面那次 blend 上：它的输入是 Core ML 跑出
            # 来的 warp 输出，而那是这台机器的数。摘要要能在 C++ 里逐位重造，所以
            # 这里用程序化夹具再跑一次——`fixture` 认得 `warped_image_*` 与
            # `warped_mask_*` 这两组名字，正是为了这条路。
            blend_fixture = fixture(blend)
            blend_fixture_reference = evaluate(blend, blend_fixture)
            blend_fixture_coreml = run_coreml(
                runner, work / "blend.mlmodelc", blend_fixture,
                work / "blend-fixture")
            ok &= compare("blend/夹具", blend_fixture_reference,
                          blend_fixture_coreml, 1e-5)
            # **摘要取自 NumPy 参照，不取自 Core ML**：参照是逐算子写出来的那一份，
            # 而它与 Core ML 的一致性由上面那几行钉住。写 Core ML 的话，摘要就会
            # 带上这台机器的 fp16 最后一位。
            emit_digest(args.emit_digest, "warp-digest", WARP_DIGEST_ORDER,
                        warp_reference)
            emit_digest(args.emit_digest, "blend-digest", BLEND_DIGEST_ORDER,
                        blend_fixture_reference)

    print("\n全部一致" if ok else "\n有不一致")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
