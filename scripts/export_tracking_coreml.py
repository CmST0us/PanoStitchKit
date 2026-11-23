#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Proprietary
"""Export 80-class COCO detector (YOLO11n) + 1728-D Spatial-Part MobileNetV3 Re-ID to CoreML .mlmodelc."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from ultralytics import YOLO


COREMLC_CANDIDATES = [
    Path("/Applications/Xcode.app/Contents/Developer/usr/bin/coremlc"),
    Path("/usr/bin/xcrun"),
]


def find_coremlc() -> list[str]:
    if COREMLC_CANDIDATES[0].exists():
        return [str(COREMLC_CANDIDATES[0])]
    return ["xcrun", "coremlcompiler"]


class YoloRawOutputWrapper(nn.Module):
    """Wraps YOLO11n to expose a single clean [1, 84, 8400] float32 tensor."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self.inner(images)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


class SpatialPartReId(nn.Module):
    """General-purpose 1728-D L2-normalized Global + Top + Bottom spatial-part Re-ID backbone."""

    def __init__(self) -> None:
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features.eval()
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        feat = self.features(x)  # [1, 576, 5, 5] for 160x160 input
        g = F.normalize(feat.mean(dim=(2, 3)), p=2, dim=1, eps=1e-6)
        top = F.normalize(feat[:, :, 0:2, :].mean(dim=(2, 3)), p=2, dim=1, eps=1e-6)
        bot = F.normalize(feat[:, :, 3:5, :].mean(dim=(2, 3)), p=2, dim=1, eps=1e-6)
        fused = torch.cat([g * 0.65, top * 0.54, bot * 0.54], dim=1)
        return F.normalize(fused, p=2, dim=1, eps=1e-6)


def compile_mlpackage(pkg_path: Path, out_dir: Path) -> Path:
    cmd = [*find_coremlc(), "compile", str(pkg_path), str(out_dir)]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    compiled = out_dir / f"{pkg_path.stem}.mlmodelc"
    if not compiled.is_dir():
        raise RuntimeError(f"Expected compiled model directory at {compiled}")
    return compiled


def export_detector(work_dir: Path, out_dir: Path) -> Path:
    print("[1/2] Exporting YOLO11n 80-class COCO detector -> CoreML FP16...", flush=True)
    weights_path = work_dir / "yolo11n.pt"
    yolo = YOLO(str(weights_path))
    inner = yolo.model.eval().cpu()
    # Ensure Detect head is in inference export mode (single [1, 84, 8400] tensor).
    for m in inner.modules():
        if hasattr(m, "export"):
            m.export = True
    wrapper = YoloRawOutputWrapper(inner).eval()

    example = torch.zeros(1, 3, 640, 640, dtype=torch.float32)
    with torch.no_grad():
        ref = wrapper(example)
        print(f"  PyTorch detector output shape: {tuple(ref.shape)}", flush=True)
        assert tuple(ref.shape) == (1, 84, 8400), f"Unexpected detector shape: {ref.shape}"
        exported = torch.export.export(wrapper, (example,)).run_decompositions({})

    mlmodel = ct.convert(
        exported,
        inputs=[ct.TensorType(name="images", shape=(1, 3, 640, 640), dtype=np.float32)],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS13,
    )
    pkg = work_dir / "detector_yolo11n.mlpackage"
    mlmodel.save(str(pkg))
    # Verify CoreML numerical output
    pred = mlmodel.predict({"images": np.zeros((1, 3, 640, 640), dtype=np.float32)})
    arr = pred["output"]
    assert arr.shape == (1, 84, 8400), f"Unexpected CoreML detector shape: {arr.shape}"
    assert np.isfinite(arr).all(), "Detector output contains non-finite values"
    print(f"  Verified CoreML detector output: shape={arr.shape}, dtype={arr.dtype}", flush=True)

    dst = out_dir / "detector_yolo11n.mlmodelc"
    if dst.exists():
        shutil.rmtree(dst)
    return compile_mlpackage(pkg, out_dir)


def export_reid(work_dir: Path, out_dir: Path) -> Path:
    print("[2/2] Exporting Spatial-Part MobileNetV3-Small Re-ID (1728-D) -> CoreML FP16...", flush=True)
    model = SpatialPartReId().eval().cpu()
    example = torch.rand(1, 3, 160, 160, dtype=torch.float32)
    with torch.no_grad():
        ref = model(example)
        print(f"  PyTorch Re-ID output shape: {tuple(ref.shape)}, norm={float(ref.norm()):.4f}", flush=True)
        assert tuple(ref.shape) == (1, 1728), f"Unexpected Re-ID shape: {ref.shape}"
        exported = torch.export.export(model, (example,)).run_decompositions({})

    mlmodel = ct.convert(
        exported,
        inputs=[ct.TensorType(name="image", shape=(1, 3, 160, 160), dtype=np.float32)],
        outputs=[ct.TensorType(name="embedding", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS13,
    )
    pkg = work_dir / "reid_mobilenetv3.mlpackage"
    mlmodel.save(str(pkg))
    pred = mlmodel.predict({"image": example.numpy()})
    arr = pred["embedding"]
    assert arr.shape == (1, 1728), f"Unexpected CoreML Re-ID shape: {arr.shape}"
    assert np.isfinite(arr).all(), "Re-ID output contains non-finite values"
    norm = float(np.linalg.norm(arr))
    print(f"  Verified CoreML Re-ID output: shape={arr.shape}, norm={norm:.4f}", flush=True)

    dst = out_dir / "reid_mobilenetv3.mlmodelc"
    if dst.exists():
        shutil.rmtree(dst)
    return compile_mlpackage(pkg, out_dir)


def write_sha256sums(out_dir: Path) -> None:
    lines: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(out_dir).as_posix()
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "resources" / "models" / "tracking"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pano-coreml-export-") as tmp:
        work_dir = Path(tmp)
        det = export_detector(work_dir, out_dir)
        reid = export_reid(work_dir, out_dir)
        write_sha256sums(out_dir)

    det_mb = sum(f.stat().st_size for f in det.rglob("*") if f.is_file()) / (1024 * 1024)
    reid_mb = sum(f.stat().st_size for f in reid.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"Done! detector={det_mb:.2f} MiB, reid={reid_mb:.2f} MiB -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
