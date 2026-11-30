#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Proprietary
"""Extract and verify standalone data-only algorithm assets from /Applications/DJI Studio.app."""

from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

MANIFEST_1241 = "ba7377b0757a49a197126515af73d71ba1e3398b0b1c8385e4f8b51cb4345beb"
BUNDLED = Path(__file__).resolve().parents[1] / "resources" / "studio"

DERIVED_MASKS = [
    (
        "Stitcher-Mac.bundle/case_00/101_mask_fisheye_91_8_l.mtk-bgra8-srgb-r.bin.gz",
        "Stitcher-Mac.bundle/case_00/101_mask_fisheye_91_8_l.png",
    ),
    (
        "Stitcher-Mac.bundle/case_00/101_mask_fisheye_91_8_r.mtk-bgra8-srgb-r.bin.gz",
        "Stitcher-Mac.bundle/case_00/101_mask_fisheye_91_8_r.png",
    ),
    (
        "Stitcher-Mac.bundle/case_00/102_mask_00.mtk-r8.bin.gz",
        "Stitcher-Mac.bundle/case_00/102_mask_00.png",
    ),
    (
        "Stitcher-Mac.bundle/case_00/102_mask_01.mtk-r8.bin.gz",
        "Stitcher-Mac.bundle/case_00/102_mask_01.png",
    ),
]

PANO_LUT_DIRS = [
    "LOG_Osmo360_DLogM",
    "LOG_Avata360_DLogM",
    "LOG_Mavic3_DLog",
    "LOG_Pocket4P_DLog",
    "LOG_Pocket4P_DLog2",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_clean_tree(src: Path, dst: Path, skip_dirs: set[str], skip_files: set[str]) -> int:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing resource directory: {src}")
    count = 0
    src_real = src.resolve()
    for walk_root, dirs, files in os.walk(src_real):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
        rel_dir = Path(walk_root).relative_to(src_real)
        for fname in sorted(files):
            if fname in skip_files or fname.startswith("."):
                continue
            src_file = Path(walk_root) / fname
            if src_file.is_symlink() or not src_file.is_file():
                continue
            dst_file = dst / rel_dir / fname
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            count += 1
    return count


def locate_stitcher_bundle(contents: Path) -> Path:
    candidates = [
        contents / "Frameworks/DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle",
        contents / "Frameworks/DualStitcher.framework/Resources/Stitcher-Mac.bundle",
        contents / "Resources/Stitcher-Mac.bundle",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Stitcher-Mac.bundle not found under {contents}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app",
        type=Path,
        default=Path("/Applications/DJI Studio.app"),
        help="Path to installed DJI Studio.app",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BUNDLED,
        help="Destination directory (resources/studio)",
    )
    args = parser.parse_args()

    contents = args.app / "Contents"
    if not (contents / "Info.plist").is_file():
        raise FileNotFoundError(f"Missing Info.plist under {contents}")

    with (contents / "Info.plist").open("rb") as plist:
        info = plistlib.load(plist)
    version = info["CFBundleShortVersionString"]
    build = info["CFBundleVersion"]
    if (version, build) != ("1.2.41", "34717"):
        parser.error(f"Expected DJI Studio 1.2.41 (34717), found {version} ({build})")

    destination = args.output_dir.resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        manifest = destination / "SHA256SUMS"
        if not manifest.is_file() or not (destination / "Stitcher-Mac.bundle").is_dir():
            parser.error(f"Destination contains unrelated files: {destination}")
        known = {line.split("  ", 1)[1].removeprefix("./") for line in manifest.read_text().splitlines()}
        known.update({"SHA256SUMS", "README.md", ".DS_Store"})
        for path in destination.rglob("*"):
            if path.is_file() and path.name != ".DS_Store" and path.relative_to(destination).as_posix() not in known:
                parser.error(f"Unmanaged file in destination: {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        staged = Path(work) / "studio"
        staged.mkdir()
        extract(contents, staged, version, build)
        if sha256_file(staged / "SHA256SUMS") != MANIFEST_1241:
            raise ValueError("Extracted resources differ from the verified Studio 1.2.41 (34717) manifest")
        backup = Path(work) / "previous"
        if destination.exists():
            destination.rename(backup)
        try:
            staged.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise


def extract(contents: Path, out_dir: Path, version: str, build: str) -> None:
    stitcher_src = locate_stitcher_bundle(contents)
    ml_fis_src = contents / "Frameworks/ml_fis.framework/Resources"
    ft_denoise_src = contents / "Resources/filter/FT_DeNoise"
    lut_src = contents / "Resources/filter/LUT"

    n_stitcher = copy_clean_tree(
        stitcher_src,
        out_dir / "Stitcher-Mac.bundle",
        skip_dirs={"audio_highlight_model"},
        skip_files={"remap_0.bin", "remap_1.bin", "Info.plist"},
    )
    n_fis = 0
    for sub in ("cfg", "model"):
        n_fis += copy_clean_tree(
            ml_fis_src / sub,
            out_dir / "ml_fis.framework" / "Resources" / sub,
            skip_dirs=set(),
            skip_files=set(),
        )

    n_denoise = copy_clean_tree(
        ft_denoise_src, out_dir / "filter/FT_DeNoise",
        skip_dirs={"win-nnres"}, skip_files={"denoise.metallib"},
    )
    n_lut = sum(
        copy_clean_tree(lut_src / sub, out_dir / "filter/LUT" / sub, set(), set())
        for sub in PANO_LUT_DIRS
    )

    # These measured transforms are tied to the native rendering engine, like the derived mask planes below.
    editor = contents / "Frameworks/MKMediaEditor.framework/MKMediaEditor"
    if sha256_file(editor) != "c33fe2f1ae00de3fdcd9ef334b680bdc6664ce7032b33c19ce1b57dc1f3e9772":
        raise ValueError("Studio color engine changed; recalibrate with studio_color_charts.py")
    project_lut = Path("filter/ColorManagement/project_33.rgb16le")
    (out_dir / project_lut).parent.mkdir(parents=True)
    shutil.copy2(BUNDLED / project_lut, out_dir / project_lut)

    hdr_src = contents / "Frameworks/nnhdr.framework/Resources"
    hdr_dst = out_dir / "nnhdr.framework/Resources"
    hdr_dst.mkdir(parents=True)
    hdr_model = "abc0234f6389d549.mlmodelc"
    copy_clean_tree(hdr_src / hdr_model, hdr_dst / hdr_model, set(), set())
    for name in ("abc0234f6689def0.bin", "abc0234f6789def0.bin"):
        shutil.copy2(hdr_src / name, hdr_dst / name)

    # 这三个模型包都是五文件的 dInfer 封装，缺包时保留原资源树。
    flow_root = out_dir / "Stitcher-Mac.bundle/case_00/ai_stitcher_model"
    for model in (hdr_dst / hdr_model, flow_root / "abc223486389def0.mlmodelc",
                  flow_root / "abc223496389def0.mlmodelc"):
        for name in ("coremldata.bin", "analytics/coremldata.bin", "metadata.json",
                     "model.mil", "weights/weight.bin"):
            if not (model / (name + ".eng.enc")).is_file():
                raise FileNotFoundError(f"Incomplete model {model}: {name}")

    # 派生平面来自仓库，仅在原版遮罩逐字节一致时才能沿用。
    for gz_rel, png_rel in DERIVED_MASKS:
        if sha256_file(BUNDLED / png_rel) != sha256_file(out_dir / png_rel):
            raise ValueError(f"Source mask has changed, regenerate its derived plane: {png_rel}")
        shutil.copy2(BUNDLED / gz_rel, out_dir / gz_rel)

    readme = f"""# Studio 算法数据

数据来源为 macOS DJI Studio {version}（构建 {build}）。

| 内容 | 说明 |
| --- | --- |
| `Stitcher-Mac.bundle/` | 普通拼接的模型、标定配置与遮罩（含 `00.1.0` / Avata 360 保护镜遮罩） |
| `case_00/ai_stitcher_model/abc223496389def0.mlmodelc`、`abc223486389def0.mlmodelc` | Stitcher 包中的 Phase 3 双层光流和接缝色彩模型 |
| `nnhdr.framework/Resources/` | SDR → BT.2020 / ST.2084 PQ 的 Core ML、MNN 模型与配套数据 |
| `ml_fis.framework/` | 高精度拼接的模型与配置 |
| `filter/FT_DeNoise/` | 视频空时域与 AI 神经网络降噪参数表及模型数据（`10.1.0` / `53.0.0` / `nnres`） |
| `filter/LUT/` | Studio 原版 D-Log M、两种机型 D-Log 与 Pocket 4P D-Log2 的 Rec.709 还原 LUT |
| `filter/ColorManagement/project_33.rgb16le` | 用 Studio 原版 10-bit HEVC 工程导出标定的 20 张 33³ 色彩变换，16-bit RGB |
| `SHA256SUMS` | 本目录全部运行文件的校验值 |

## 说明

- Apple Silicon 上的智能拼接使用两个 Phase 3 模型，智能 HDR 增强使用独立的 Core ML 模型。工作台与 CLI 均可导出 10-bit BT.2020/PQ。
- OQ101、OQ102 的 `PanoRect` 遮罩平面（`*.mtk-*.bin.gz`）是派生数据，源 PNG 与哈希记录在 `SHA256SUMS` 中。
- 未使用的音频高光分类器与已废弃的静态 `remap_{{0,1}}.bin` 不收录。
- Linux 转换模型单独存放在 `resources/models/`。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    entries: list[str] = []
    for walk_root, dirs, files in os.walk(out_dir):
        dirs.sort()
        for fname in sorted(files):
            if fname in ("SHA256SUMS", "README.md") or fname.startswith("."):
                continue
            fpath = Path(walk_root) / fname
            rel = fpath.relative_to(out_dir).as_posix()
            entries.append(f"{sha256_file(fpath)}  ./{rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")

    print(
        f"Extracted studio resources: stitcher={n_stitcher} (+{len(DERIVED_MASKS)} derived), "
        f"ml_fis={n_fis}, ft_denoise={n_denoise}, lut={n_lut}, hdr=7, total_hashed={len(entries)}"
    )


if __name__ == "__main__":
    main()
