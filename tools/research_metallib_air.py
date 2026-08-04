#!/usr/bin/env python3
"""从 DJI Studio 的 metallib 容器提取 AIR bitcode，并转成可审阅 LLVM IR。

本工具只用于本机互操作研究，不参与 PanoStitchKit 正式构建。它不依赖
Metal Toolchain 的反汇编器；Xcode 自带 clang 可以直接读取容器内的 AIR
bitcode，并用 ``-S -emit-llvm -x ir`` 输出文本 IR。
"""

from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


DEFAULT_METALLIB = Path(
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/Resources/default.metallib"
)
DEFAULT_CLANG = Path(
    "/Applications/Xcode.app/Contents/Developer/Toolchains/"
    "XcodeDefault.xctoolchain/usr/bin/clang"
)
AIR_WRAPPER_MAGIC = b"\xde\xc0\x17\x0b"
BITCODE_MAGIC = b"BC\xc0\xde"


@dataclass(frozen=True)
class AirRecord:
    """一个 metallib AIR 封装记录的位置与 bitcode 载荷。"""

    offset: int
    payload: bytes


def scan_air_records(data: bytes) -> list[AirRecord]:
    """扫描所有结构合法、且载荷以 LLVM bitcode magic 开头的记录。"""

    records: list[AirRecord] = []
    cursor = 0
    while True:
        offset = data.find(AIR_WRAPPER_MAGIC, cursor)
        if offset < 0:
            break
        if offset + 20 > len(data):
            break

        header_size, payload_size = struct.unpack_from("<II", data, offset + 8)
        payload_start = offset + header_size
        payload_end = payload_start + payload_size
        valid = (
            header_size == 20
            and payload_end <= len(data)
            and data[payload_start : payload_start + 4] == BITCODE_MAGIC
        )
        if valid:
            records.append(AirRecord(offset, data[payload_start:payload_end]))
            # 跳过已确认的载荷，避免误把 bitcode 内部字节当成另一条记录。
            cursor = payload_end
        else:
            cursor = offset + 1
    return records


def parse_source_name(ir_text: str, fallback: str) -> str:
    """从 LLVM IR 的 source_filename 中取得 metallib 函数名。"""

    match = re.search(r'^source_filename = "([^"]+)"$', ir_text, re.MULTILINE)
    raw_name = Path(match.group(1)).name if match else fallback
    safe_name = re.sub(r"[^0-9A-Za-z_.-]+", "_", raw_name).strip("._")
    return safe_name or fallback


def unique_name(base: str, used: dict[str, int]) -> str:
    """为同名 AIR 模块追加稳定序号。"""

    count = used.get(base, 0)
    used[base] = count + 1
    return base if count == 0 else f"{base}__{count}"


def emit_llvm_ir(clang: Path, bitcode: Path, output: Path) -> None:
    """调用 Xcode clang，把 AIR bitcode 转成 LLVM 文本 IR。"""

    result = subprocess.run(
        [
            str(clang),
            "-S",
            "-emit-llvm",
            "-x",
            "ir",
            str(bitcode),
            "-o",
            str(output),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"clang 无法转换 {bitcode.name}: {detail}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="提取 metallib 内嵌 AIR bitcode，并生成可审阅 LLVM IR"
    )
    parser.add_argument(
        "metallib",
        nargs="?",
        type=Path,
        default=DEFAULT_METALLIB,
        help=f"输入 metallib（默认：{DEFAULT_METALLIB}）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/private/tmp/sunglare_air"),
        help="输出目录（默认：/private/tmp/sunglare_air）",
    )
    parser.add_argument(
        "--clang",
        type=Path,
        default=DEFAULT_CLANG,
        help=f"可读取 AIR bitcode 的 clang（默认：{DEFAULT_CLANG}）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.metallib.is_file():
        raise FileNotFoundError(f"找不到 metallib：{args.metallib}")
    if not args.clang.is_file():
        raise FileNotFoundError(f"找不到 clang：{args.clang}")

    data = args.metallib.read_bytes()
    if data[:4] != b"MTLB":
        raise ValueError(f"输入不是 MTLB 容器：{args.metallib}")
    records = scan_air_records(data)
    if not records:
        raise ValueError("没有找到合法 AIR bitcode 记录")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest: list[str] = ["序号\t容器偏移\t字节数\t模块名\tSHA256"]
    used_names: dict[str, int] = {}

    # 先用临时序号名转换；模块真名只存在于 bitcode/IR 的 source_filename 中。
    with tempfile.TemporaryDirectory(prefix="air_extract_", dir=args.out) as temp_name:
        temp = Path(temp_name)
        for index, record in enumerate(records):
            numbered = f"air_{index:03d}"
            temp_bc = temp / f"{numbered}.bc"
            temp_ll = temp / f"{numbered}.ll"
            temp_bc.write_bytes(record.payload)
            emit_llvm_ir(args.clang, temp_bc, temp_ll)
            ir_text = temp_ll.read_text(encoding="utf-8")
            module_name = unique_name(
                parse_source_name(ir_text, numbered), used_names
            )

            final_bc = args.out / f"{module_name}.air.bc"
            final_ll = args.out / f"{module_name}.air.ll"
            final_bc.write_bytes(record.payload)
            final_ll.write_text(ir_text, encoding="utf-8")
            digest = hashlib.sha256(record.payload).hexdigest()
            manifest.append(
                f"{index}\t0x{record.offset:x}\t{len(record.payload)}\t"
                f"{module_name}\t{digest}"
            )

    manifest_path = args.out / "manifest.tsv"
    manifest_path.write_text("\n".join(manifest) + "\n", encoding="utf-8")
    library_digest = hashlib.sha256(data).hexdigest()
    print(f"metallib SHA256: {library_digest}")
    print(f"AIR 模块数: {len(records)}")
    print(f"输出目录: {args.out}")
    print(f"清单: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        raise SystemExit(1)
