#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Proprietary
"""Extract and verify standalone data-only algorithm assets from /Applications/DJI Studio.app."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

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
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_clean_tree(src: Path, dst: Path, skip_dirs: set[str], skip_files: set[str]) -> int:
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
        default=Path(__file__).resolve().parents[1] / "resources" / "studio",
        help="Destination directory (resources/studio)",
    )
    args = parser.parse_args()

    contents = args.app / "Contents"
    if not (contents / "Info.plist").is_file():
        raise FileNotFoundError(f"Missing Info.plist under {contents}")

    out_dir = args.output_dir

    # Preserve existing derived PanoRect gzipped mask planes in memory before refreshing out_dir.
    preserved_derived: dict[str, tuple[str, bytes]] = {}
    if out_dir.is_dir():
        for gz_rel, png_rel in DERIVED_MASKS:
            prev_gz = out_dir / gz_rel
            prev_png = out_dir / png_rel
            if prev_gz.is_file() and prev_png.is_file():
                preserved_derived[gz_rel] = (sha256_file(prev_png), prev_gz.read_bytes())

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    n_denoise = 0
    if ft_denoise_src.is_dir():
        n_denoise = copy_clean_tree(
            ft_denoise_src,
            out_dir / "filter" / "FT_DeNoise",
            skip_dirs={"win-nnres"},
            skip_files={"denoise.metallib"},
        )

    n_lut = 0
    if lut_src.is_dir():
        for lut_sub in PANO_LUT_DIRS:
            cand = lut_src / lut_sub
            if cand.is_dir():
                n_lut += copy_clean_tree(
                    cand,
                    out_dir / "filter" / "LUT" / lut_sub,
                    skip_dirs=set(),
                    skip_files=set(),
                )

    carried = 0
    for gz_rel, png_rel in DERIVED_MASKS:
        new_png = out_dir / png_rel
        if not new_png.is_file():
            raise FileNotFoundError(f"Expected source mask PNG missing: {new_png}")
        new_png_hash = sha256_file(new_png)
        item = preserved_derived.get(gz_rel)
        if item is not None and item[0] == new_png_hash:
            dst_gz = out_dir / gz_rel
            dst_gz.write_bytes(item[1])
            carried += 1
    if carried != len(DERIVED_MASKS):
        raise RuntimeError(
            f"Expected {len(DERIVED_MASKS)} derived mask planes with matching source PNGs, got {carried}"
        )

    readme = """# Studio 算法数据

| 内容 | 说明 |
| --- | --- |
| `Stitcher-Mac.bundle/` | 普通拼接的模型、标定配置与遮罩（含 `00.1.0` / Avata 360 保护镜遮罩） |
| `ml_fis.framework/` | 高精度拼接的模型与配置 |
| `filter/FT_DeNoise/` | 视频空时域与 AI 神经网络降噪参数表及模型数据（`10.1.0` / `53.0.0` / `nnres`） |
| `filter/LUT/` | DJI Osmo 360 与 Avata 360 官方 `D-Log M → Rec.709` `.cube` 3D LUT |
| `SHA256SUMS` | 本目录全部运行文件的校验值 |

## 说明

- 模型与配置仅包含纯数据资源并由 SDK 自行解码，不收录任何 DJI 私有可执行文件或预编译 `metallib`。
- OQ101、OQ102 的 `PanoRect` 遮罩平面（`*.mtk-*.bin.gz`）是派生数据，源 PNG 与哈希记录在 `SHA256SUMS` 中。
- 未使用的音频高光分类器与已废弃的静态 `remap_{0,1}.bin` 不收录。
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
        f"Extracted studio resources: stitcher={n_stitcher} (+{carried} derived), "
        f"ml_fis={n_fis}, ft_denoise={n_denoise}, lut={n_lut}, total_hashed={len(entries)}"
    )


if __name__ == "__main__":
    main()
