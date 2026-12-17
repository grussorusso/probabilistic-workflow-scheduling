"""Fit the Track A calibration from calibration runs.

  python profiling/fit_calibration.py RUN_DIR [RUN_DIR...] -o calibration.json

Each RUN_DIR is a runner log dir (plan.json + summary.json) of a plan made
by calibration_plan.py; runs of several types (and several runs per type)
can be combined. Needs numpy.

Per VM type j, with work W (units), serial fraction s and output size o
(MiB) of a synthtask:

  exec_s = a_j + W*s*c1_j + W*(1-s)*cN_j + o*b_j        (least squares)

c1_j is the time per unit of serial work, cN_j per unit of work spread over
all vCPUs (so 1/c1_j and 1/cN_j are the rates r1_j and rN_j). The residual
factors (observed / fitted) of the compute tasks give the noise model.
Transfers: write_s = lat + o/thr (uploads), read_s = lat + o/thr (downloads).
per_task_overhead_s: the mean, over all tasks, of the time from dispatch to
the coordinator seeing the completion, minus read, exec and write.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MIB = float(1 << 20)


def arg(args, name, default=0.0):
    return float(args[args.index(name) + 1]) if name in args else default


def load(run_dir):
    d = Path(run_dir)
    plan = json.loads((d / "plan.json").read_text())
    summary = json.loads((d / "summary.json").read_text())
    if summary.get("status") != "ok":
        raise SystemExit(f"{run_dir}: run did not succeed")
    vm_type = {v["id"]: v["type"] for v in plan["vms"]}
    rows = []
    for tid, t in summary["tasks"].items():
        args = plan["tasks"][tid]["args"]
        rows.append({
            "run": summary["run_id"], "task": tid, "vm": t["vm"], "type": vm_type[t["vm"]],
            "kind": tid.split("-", 1)[0],
            "work": arg(args, "--work"), "serial": arg(args, "--serial-fraction"),
            "out_mb": arg(args, "--output-mb"),
            "exec_s": t["d"]["exec_s"], "read_s": t["d"].get("read_s", 0.0),
            "write_s": t["d"].get("write_s", 0.0),
            "read_mb": t.get("read_bytes", 0) / MIB, "write_mb": t.get("write_bytes", 0) / MIB,
            "uploaded": t.get("uploaded", False), "remote": bool(t.get("remote_inputs")),
            "overhead_s": (t["seen"] - t["dispatched"] - t["d"]["exec_s"]
                           - t["d"].get("read_s", 0.0) - t["d"].get("write_s", 0.0))
            if "seen" in t and "dispatched" in t else None,
        })
    return rows, summary["run_id"]


def lstsq(X, y):
    coef, *_ = np.linalg.lstsq(np.asarray(X, float), np.asarray(y, float), rcond=None)
    return coef


def fit_transfer(sizes, times):
    sizes, times = np.asarray(sizes), np.asarray(times)
    if len(sizes) < 2 or np.ptp(sizes) == 0:
        return None
    lat, per_mb = lstsq(np.c_[np.ones_like(sizes), sizes], times)
    lat = max(float(lat), 0.0)
    per_mb = max(float(per_mb), 1e-6)
    fitted = lat + sizes * per_mb
    return {"latency_s": lat, "throughput_MBs": 1.0 / per_mb,
            "residual_factors": [round(float(x), 5) for x in times / fitted],
            "n": int(len(sizes)),
            "rmse_s": float(np.sqrt(np.mean((times - fitted) ** 2)))}


def fit_type(rows, vcpus):
    X = [[1.0, r["work"] * r["serial"], r["work"] * (1 - r["serial"]), r["out_mb"]] for r in rows]
    y = np.array([r["exec_s"] for r in rows])
    a, c1, cn, b = (float(x) for x in lstsq(X, y))
    fitted = np.asarray(X) @ np.array([a, c1, cn, b])
    comp = np.array([r["kind"] == "c" for r in rows])
    res = y[comp] / fitted[comp]
    out = {
        "vcpus": vcpus,
        "exec": {"intercept_s": a, "serial_s_per_unit": c1, "parallel_s_per_unit": cn,
                 "s_per_output_mb": b,
                 "r1_units_per_s": 1.0 / c1, "rN_units_per_s": 1.0 / cn,
                 "parallel_speedup": c1 / cn,
                 "residual_factors": [round(float(x), 5) for x in res],
                 "residual_scv": float(np.var(res) / np.mean(res) ** 2),
                 "n": int(len(rows)),
                 "rmse_s": float(np.sqrt(np.mean((y - fitted) ** 2)))},
    }
    ups = [r for r in rows if r["uploaded"]]
    downs = [r for r in rows if r["remote"]]
    out["write"] = fit_transfer([r["write_mb"] for r in ups], [r["write_s"] for r in ups])
    out["read"] = fit_transfer([r["read_mb"] for r in downs], [r["read_s"] for r in downs])
    ov = [r["overhead_s"] for r in rows if r["overhead_s"] is not None]
    out["overhead_s"] = float(np.mean(ov)) if ov else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()

    rows, runs = [], []
    for d in a.runs:
        r, run_id = load(d)
        rows += r
        runs.append(run_id)
    vcpus = {}
    for d in a.runs:
        plan = json.loads((Path(d) / "plan.json").read_text())
        for t, spec in plan["vm_types"].items():
            vcpus[t] = int(spec.get("vcpus", 0))

    cal = {"format": "eposs-calibration/1", "track": "A", "source_runs": sorted(runs),
           "units": "work in synthtask units; sizes in MiB; times in s", "types": {}}
    for t in sorted({r["type"] for r in rows}):
        cal["types"][t] = fit_type([r for r in rows if r["type"] == t], vcpus.get(t, 0))
    ov = [r["overhead_s"] for r in rows if r["overhead_s"] is not None]
    cal["per_task_overhead_s"] = float(np.mean(ov)) if ov else 0.0
    body = json.dumps(cal, sort_keys=True).encode()
    cal["id"] = hashlib.sha256(body).hexdigest()[:16]
    Path(a.out).write_text(json.dumps(cal, indent=1) + "\n")

    for t, c in cal["types"].items():
        e = c["exec"]
        msg = (f"{t:12} r1 {e['r1_units_per_s']:.3f} u/s, rN {e['rN_units_per_s']:.3f} u/s "
               f"(x{e['parallel_speedup']:.2f}), a {e['intercept_s']:.3f} s, "
               f"{1000 * e['s_per_output_mb']:.2f} ms/MiB, rmse {e['rmse_s']:.3f} s, "
               f"res SCV {e['residual_scv']:.5f}")
        for k in ("write", "read"):
            if c[k]:
                msg += f"; {k} {c[k]['latency_s']:.3f} s + {c[k]['throughput_MBs']:.0f} MiB/s"
        print(msg)
        for k in ("write", "read"):
            if not c[k]:
                print(f"  warning: no {k} model for {t} (needs a 2-VM calibration run)",
                      file=sys.stderr)
    print(f"per-task overhead {cal['per_task_overhead_s'] * 1000:.1f} ms; "
          f"calibration {cal['id']} -> {a.out}")


if __name__ == "__main__":
    main()
