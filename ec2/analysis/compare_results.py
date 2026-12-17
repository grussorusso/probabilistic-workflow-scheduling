"""Compare rebuilt results with the reference (committed) ones.

  python3 analysis/compare_results.py BUILT_DIR REF_DIR [PATH...]

Every file under BUILT_DIR (or only the PATHs, relative to both dirs) is
compared with the same path under REF_DIR:

- JSON: same structure; numbers equal within a relative tolerance
  (--rtol, default 1e-9). Keys that record the build environment rather
  than results (commits, scheduling wall time) are ignored.
- Markdown and other text: identical.
- PNG and PDF: present only (their bytes carry library metadata).

If BUILT_DIR has plans/ and runs/, every run's plan.json is also compared
with the rebuilt plan of the same name: the plans the runs executed are the
ones the planner produces from the rebuilt calibration and profiles.

Exits with status 1 if anything differs or is missing.
"""
import argparse
import json
import math
import sys
from pathlib import Path

IGNORED_KEYS = {"scheduler_commit", "runner_commit", "scheduling_time_s", "scheduling_s"}
BINARY = {".png", ".pdf"}


def diff_json(a, b, path, rtol, out, limit=5, ignored=IGNORED_KEYS):
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ignored:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'reference' if k in b else 'rebuilt'}")
            else:
                diff_json(a[k], b[k], f"{path}/{k}", rtol, out, limit, ignored)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            diff_json(x, y, f"{path}[{i}]", rtol, out, limit, ignored)
    elif (isinstance(a, (int, float)) and isinstance(b, (int, float))
          and not isinstance(a, bool) and not isinstance(b, bool)):
        if not (a == b or (math.isnan(a) and math.isnan(b))
                or math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {str(a)[:60]!r} != {str(b)[:60]!r}")


def compare(built: Path, ref: Path, rtol: float, ignored=IGNORED_KEYS):
    if not ref.exists():
        return ["missing in the reference"]
    if built.suffix in BINARY:
        return []
    if built.suffix == ".json":
        out = []
        diff_json(json.loads(built.read_text()), json.loads(ref.read_text()), "", rtol, out,
                  ignored=ignored)
        return out
    if built.read_bytes() != ref.read_bytes():
        bl, rl = built.read_text().splitlines(), ref.read_text().splitlines()
        for i, (x, y) in enumerate(zip(bl, rl)):
            if x != y:
                return [f"line {i + 1}: {x[:70]!r} != {y[:70]!r}"]
        return [f"{len(bl)} lines != {len(rl)} lines"]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("built")
    ap.add_argument("ref")
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--skip", action="append", default=[],
                    help="top-level directory of BUILT not compared")
    ap.add_argument("--ignore-key", action="append", default=[],
                    help="JSON key not compared (e.g. id, a hash of the fitted numbers)")
    a = ap.parse_args()
    built, ref = Path(a.built), Path(a.ref)
    paths = ([Path(p) for p in a.paths] if a.paths else
             sorted(p.relative_to(built) for p in built.rglob("*")
                    if p.is_file() and not p.is_symlink()
                    and p.relative_to(built).parts[0] not in {"runs", *a.skip}))
    bad = bad_runs = n_bin = 0
    for p in paths:
        if not (built / p).exists():
            print(f"MISSING  {p}")
            bad += 1
            continue
        d = compare(built / p, ref / p, a.rtol, IGNORED_KEYS | set(a.ignore_key))
        n_bin += (built / p).suffix in BINARY
        if d:
            bad += 1
            print(f"DIFFERS  {p}")
            for line in d:
                print(f"         {line}")
    if (built / "plans").is_dir() and (built / "runs").is_dir():
        plans = {}
        for f in (built / "plans").glob("*.json"):
            plans.setdefault(json.loads(f.read_text()).get("name"), f)
        n_runs = 0
        for f in sorted((built / "runs").glob("*/plan.json")):
            run_plan = json.loads(f.read_text())
            if run_plan.get("name") not in plans:
                continue
            n_runs += 1
            out = []
            diff_json(run_plan, json.loads(plans[run_plan["name"]].read_text()), "", a.rtol, out)
            if out:
                bad_runs += 1
                print(f"DIFFERS  {f.parent.name}/plan.json against rebuilt {plans[run_plan['name']].name}")
                for line in out:
                    print(f"         {line}")
        print(f"{n_runs} runs executed a rebuilt plan: {n_runs - bad_runs} identical to it, "
              f"{bad_runs} differ")
    print(f"{len(paths)} files: {len(paths) - bad} match"
          + (f" ({n_bin} figures checked for presence only)" if n_bin else "")
          + f", {bad} differ or are missing")
    sys.exit(1 if bad or bad_runs else 0)


if __name__ == "__main__":
    main()
