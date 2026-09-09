"""Check synthetic sampler isolation runs against an unchanged case set."""
import argparse
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline")
parser.add_argument("candidates", nargs="+")
args = parser.parse_args()


def read(path):
    rows = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    expected = ("exponent", "gap", "pattern", "a", "b", "c", "d",
                "fx", "fy", "pixel", "normalized")
    if rows.dtype.names != expected or not len(rows):
        raise ValueError(f"{path}: invalid or empty sampler CSV")
    if any(not np.all(np.isfinite(rows[k])) for k in expected):
        raise ValueError(f"{path}: nonfinite data")
    return rows


def bits(values):
    return values.astype("f4").view("u4")


baseline = read(args.baseline)
failed = False
for path in args.candidates:
    candidate = read(path)
    if candidate.shape != baseline.shape or any(
        not np.array_equal(candidate[k], baseline[k])
        for k in baseline.dtype.names[:-2]
    ):
        raise ValueError(f"{path}: case inputs or ordering changed")
    counts = {
        k: int(np.count_nonzero(bits(candidate[k]) != bits(baseline[k])))
        for k in ("pixel", "normalized")
    }
    controls = int(np.count_nonzero(
        bits(candidate["pixel"]) != bits(candidate["normalized"])))
    failed |= any(counts.values()) or controls != 0
    print(f"{path}: samples={len(candidate)} differences={counts} "
          f"coordinate_control_differences={controls}")
raise SystemExit(1 if failed else 0)
