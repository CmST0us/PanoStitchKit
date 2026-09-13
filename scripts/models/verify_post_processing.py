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


def fixture(program, seed=11):
    """确定性输入。**遮罩要有过渡带、图像要有高频**，否则那些 max_pool 与
    resample 在夹具上恒等，对拍就成了空的。"""
    inputs = {}
    for index, (name, _, shape) in enumerate(program.inputs):
        grid = np.indices(shape[-2:]).astype(np.float64)
        if name.startswith("image_hr") or name.startswith("warped_image"):
            base = (0.5 + 0.3 * np.sin((grid[1] + index * 7) * 0.011)
                    + 0.15 * np.sin(grid[0] * 0.03 + index))
        elif name.startswith("mask_lr") or name.startswith("warped_mask"):
            base = np.clip(1.2 - np.abs(grid[0] / shape[-2] - 0.5) * 3.0, 0.0, 1.0)
        else:  # flow_lr
            base = (2.0 * np.sin((grid[1] + index * 3) * 0.02)
                    + np.cos(grid[0] * 0.05))
        inputs[name] = np.broadcast_to(base, shape).astype(np.float64).copy()
    return inputs


def run_coreml(runner, package, inputs, work):
    indir, outdir = work / "in", work / "out"
    indir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, array in inputs.items():
        array.astype(np.float32).tofile(indir / f"{name}.f32")
    subprocess.run([str(runner), str(package), str(indir), str(outdir)],
                   check=True, stdout=subprocess.DEVNULL)
    return outdir


def compare(label, reference, coreml_dir, shapes):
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
    # float32 存下来就是 1e-7 量级；这里留一个量级。
    ok = worst <= 1e-5
    print(f"  {label}: 最大差 {worst:.7f} —— {'一致' if ok else '不一致'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path, help="已提取的 1.2.11 资源根")
    parser.add_argument("--geometry", default="384x3840",
                        help="PostProcesser 的几何：384x3840 / 600x6000 / 768x7680")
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
        ok &= compare("warp", warp_reference, warp_coreml, None)

        # blend 的输入是 **warp 的真实输出**：那是它在链上真正收到的东西。
        blend = load(blend_pack)
        blend_inputs = {
            name: np.fromfile(warp_coreml / f"{name}.f32",
                              dtype=np.float32).astype(np.float64).reshape(shape)
            for name, _, shape in blend.inputs}
        blend_reference = evaluate(blend, blend_inputs)
        blend_coreml = run_coreml(runner, stage(blend_pack, work / "blend.mlmodelc"),
                                  blend_inputs, work / "blend")
        ok &= compare("blend", blend_reference, blend_coreml, None)

    print("\n全部一致" if ok else "\n有不一致")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
