"""Research-only MIL splice in a NEW compiled-model copy; never edits source assets.

Input: NNFlow compiled directory and compiled b1152-gather model produced by the
resample experiment. Core ML's compiled representation is implementation-specific;
this is not a supported production model conversion or an equivalence guarantee.
Benchmark and compare real temporal inputs before considering deployment.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil


def patch(source: Path, replacement: Path, destination: Path, expected_hash: str):
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("output must be outside the source model")
    if destination.exists():
        raise ValueError("output already exists")
    if any(p.is_symlink() for p in (source, *source.rglob("*"))):
        raise ValueError("source must not contain symlinks")
    original = (source / "model.mil").read_bytes()
    if hashlib.sha256(original).hexdigest() != expected_hash:
        raise ValueError("source MIL hash mismatch")
    template = (replacement / "model.mil").read_text()
    if "BLOBFILE" in template:
        raise ValueError("replacement must have only inline constants")
    if re.search(r"func main<([^>]+)>", template)[1] != re.search(r"func main<([^>]+)>", original.decode())[1]:
        raise ValueError("replacement and source must use the same MIL opset")
    signature = template.splitlines()[3]
    if "tensor<fp16, [1152, 9, 9, 2]> coordinates" not in signature or \
            "tensor<fp16, [1152, 1, 12, 96]> image" not in signature:
        raise ValueError("unexpected replacement inputs")
    match = re.search(r"} -> \((\w+)\);", template)
    if not match:
        raise ValueError("expected a single replacement output")
    output = match[1]
    body = "\n".join(template.splitlines()[4:-2])
    variables = set(re.findall(r"tensor<\w+, \[[^]]*\]> (\w+)", body))
    variables.update(re.findall(r'name = tensor<string, \[\]>\("(\w+)"\)', body))
    lines, count = [], 0
    for line in original.decode().splitlines():
        if " = resample(" in line and "tensor<fp16, [1152, 1, 9, 9]>" in line:
            name = re.search(r"\]> (\w+) = resample", line)[1]
            image = re.search(r", x = (\w+)\)", line)[1]
            coordinates = re.search(r"coordinates = (\w+)", line)[1]
            if not re.search(r"tensor<fp16, \[1152, 1, 12, 96\]> " + re.escape(image) + r" =", original.decode()):
                raise ValueError("unexpected source image shape")
            names = {v: f"psk_gather_{count}_{v}" for v in variables}
            names.update(image=image, coordinates=coordinates)
            names[output] = name
            lines.append(re.sub(r"\b\w+\b", lambda m: names.get(m[0], m[0]), body))
            count += 1
        else:
            lines.append(line)
    if count != 8:
        raise ValueError(f"expected eight large resamples, found {count}")
    shutil.copytree(source, destination)
    (destination / "model.mil").write_text("\n".join(lines) + "\n")
    print(f"Replaced {count} resamples in isolated copy: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("replacement", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    patch(args.source, args.replacement, args.destination, args.source_sha256)


if __name__ == "__main__":
    main()
