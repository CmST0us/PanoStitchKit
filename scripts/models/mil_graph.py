"""通用的 MIL 程序读取器：常量、权重 BLOB、多输出算子、`main` 的输入。

## 为什么不是放宽 `ordinary_mil.py`

那一份是**锁死**在 ordinary 那张图上的：算子白名单、输入名、卷积数都校验，图一变
就当场失败。那是它的价值，不是它的局限——它是一份"这张图必须长这样"的可执行断言。
HighPrecision 是三套包、三十多种算子，需要的是一个通用读取器；把那一份放宽会同时
丢掉那些断言。

## 读到的是数据，不是代码

这些 `.mil` 与 `weights/weight.bin` 是**提取出来的数据资产**（见
`docs/validation/behavior-baseline.md` §5 与 `resources/dji-studio/README.md`）。
指纹由调用方给出并在这里核对：调用方知道它要的是哪一个包，而"拿错了包"必须是一次
失败，不是一次悄悄读成别的图。

No model data is sent over the network.
"""
import json
import re
import struct
from pathlib import Path

import numpy as np

from ordinary_mil import KEY, literal

# MIL 的 dtype 到 NumPy 的对应。字符串常量不进数组（形状与算子模式名走这一类）。
DTYPES = {"fp16": np.float16, "fp32": np.float32, "int32": np.int32,
          "bool": np.bool_, "uint16": np.uint16}
# 权重记录头里的 kind。实测：1 是 fp16，2 是 fp32（PostProcesser 的权重是 fp32）。
BLOB_KINDS = {1: np.float16, 2: np.float32}
_SINGLE = re.compile(
    r"\s*tensor<(\w+), \[([^]]*)\]> (\w+) = (\w+)\((.*?)\)"
    r"\[name = tensor<string, \[\]>\(\"[^\"]+\"\)(.*?)\];")
# 多输出算子（本项目里只有 `split`）：左边是若干个 `tensor<...> name`。
_MULTI = re.compile(
    r"\s*(tensor<\w+, \[[^]]*\]> \w+(?:, tensor<\w+, \[[^]]*\]> \w+)+)"
    r" = (\w+)\((.*?)\)\[name = .*?\];")
_DECLARATION = re.compile(r"tensor<(\w+), \[([^]]*)\]> (\w+)")
_BLOB_OFFSET = re.compile(r"offset = tensor<uint64, \[\]>\((\d+)\)")
_CONST_VALUE = re.compile(r", val = tensor<\w+, \[[^]]*\]>\((.*)\)")
_ARGUMENT = re.compile(r"(\w+) = (\([^)]*\)|[\w.\-]+|tensor<string, \[\]>\(\"[^\"]*\"\))")
_INLINE_STRING = re.compile(r"tensor<string, \[\]>\(\"([^\"]*)\"\)")


class Node:
    """一个非 const 算子。`outputs` 是 (名字, 形状) 的列表，单输出时只有一项。"""

    __slots__ = ("name", "op", "dtype", "shape", "args", "outputs")

    def __init__(self, name, op, dtype, shape, args, outputs):
        self.name, self.op, self.dtype = name, op, dtype
        self.shape, self.args, self.outputs = shape, args, outputs

    def __repr__(self):
        return f"Node({self.op} {self.name} -> {list(self.shape)})"


class Program:
    """一张读出来的图。

    `constants` 里是解析好的值（权重是真数组），`shapes` 覆盖输入、常量与所有算子
    输出——导出器需要按**输入的形状**决定怎么写某些算子（上采样的矩阵就是）。
    """

    def __init__(self, inputs, constants, nodes, shapes, outputs):
        self.inputs = inputs        # [(name, dtype, shape)]，按声明顺序
        self.constants = constants  # name -> np.ndarray | str | bool | int | float
        self.nodes = nodes          # [Node]
        self.shapes = shapes        # name -> tuple
        self.outputs = outputs      # [name]，来自 `return`

    def constant(self, name):
        if name not in self.constants:
            raise KeyError("不是常量：" + name)
        return self.constants[name]


def decrypt(path, fingerprint=None):
    """解出一个 `.eng.enc` 资源。给了指纹就必须对得上。"""
    encoded = Path(path).read_bytes()
    if fingerprint is not None:
        import hashlib
        actual = hashlib.sha256(encoded).hexdigest()
        if actual != fingerprint:
            raise ValueError(f"指纹不符：{path}\n  期望 {fingerprint}\n  实际 {actual}")
    return bytes((v - KEY[i % 16]) % 256 for i, v in enumerate(encoded))


def _shape(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def _arguments(text):
    """把 `a = b, c = (d, e), mode = tensor<string, []>("x")` 解成字典。

    行内字符串字面量（`coordinates_format` 那一类）与常量引用长得不一样，所以这里
    保留原样：`str` 表示引用一个名字，`("...",)` 之外的字面量包成 `Literal`。
    """
    parsed = {}
    for key, value in _ARGUMENT.findall(text):
        inline = _INLINE_STRING.fullmatch(value)
        if inline is not None:
            parsed[key] = Literal(inline.group(1))
        elif value.startswith("("):
            parsed[key] = tuple(v.strip() for v in value[1:-1].split(","))
        else:
            parsed[key] = value
    return parsed


class Literal:
    """行内字面量（不是对某个 const 的引用）。"""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return f"Literal({self.value!r})"


def load(package, fingerprints=None):
    """读一个 `.mlmodelc` 目录。

    `fingerprints` 是 `{"model.mil": sha256, "weights/weight.bin": sha256}`；给 None
    表示调查用途，不核对。
    """
    package = Path(package)
    fingerprints = fingerprints or {}
    mil = decrypt(package / "model.mil.eng.enc",
                  fingerprints.get("model.mil")).decode()
    weight_path = package / "weights/weight.bin.eng.enc"
    weights = (decrypt(weight_path, fingerprints.get("weights/weight.bin"))
               if weight_path.is_file() else b"")

    inputs, constants, nodes, shapes, outputs = [], {}, [], {}, []
    for line in mil.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("func main"):
            body = line[line.index("(") + 1:line.rindex(")")]
            for dtype, dims, name in _DECLARATION.findall(body):
                inputs.append((name, dtype, _shape(dims)))
                shapes[name] = _shape(dims)
            continue
        if stripped.startswith("} -> ("):
            outputs = [name.strip() for name in
                       stripped[len("} -> ("):stripped.rindex(")")].split(",")]
            continue
        if not stripped.startswith("tensor<"):
            continue
        match = _SINGLE.fullmatch(line)
        if match is not None:
            dtype, dims, name, op, arguments, attrs = match.groups()
            shape = _shape(dims)
            shapes[name] = shape
            if op == "const":
                constants[name] = _constant(name, dtype, shape, attrs, weights)
            else:
                nodes.append(Node(name, op, dtype, shape, _arguments(arguments),
                                  [(name, shape)]))
            continue
        match = _MULTI.fullmatch(line)
        if match is not None:
            declarations, op, arguments = match.groups()
            produced = [(name, _shape(dims))
                        for dtype, dims, name in _DECLARATION.findall(declarations)]
            dtype = _DECLARATION.findall(declarations)[0][0]
            for name, shape in produced:
                shapes[name] = shape
            nodes.append(Node(produced[0][0], op, dtype, produced[0][1],
                              _arguments(arguments), produced))
            continue
        raise ValueError("没解析的 MIL 行：" + stripped[:120])

    if not inputs or not nodes:
        raise ValueError(f"{package} 里没有解出输入或算子")
    return Program(inputs, constants, nodes, shapes, outputs)


def _constant(name, dtype, shape, attrs, weights):
    match = _CONST_VALUE.fullmatch(attrs)
    if match is None:
        raise ValueError("const 的值没解析出来：" + name)
    body = match.group(1)
    if not body.startswith("BLOBFILE"):
        value = literal(body)
        if dtype == "string":
            return value
        return np.asarray(value, dtype=DTYPES[dtype]).reshape(shape)
    offset = int(_BLOB_OFFSET.search(body).group(1))
    magic, kind, size, start = struct.unpack_from("<IIQQ", weights, offset)
    element = BLOB_KINDS.get(kind)
    count = int(np.prod(shape)) if shape else 1
    if (magic != 0xDEADBEEF or element is None
            or np.dtype(element) != np.dtype(DTYPES[dtype])
            or size != count * np.dtype(element).itemsize
            or start + size > len(weights)):
        raise ValueError(f"权重记录不对：{name} kind={kind} size={size}")
    return np.frombuffer(weights, dtype=element, count=count,
                         offset=start).copy().reshape(shape)
