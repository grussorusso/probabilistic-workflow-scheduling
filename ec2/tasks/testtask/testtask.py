"""Test task for the runner (stage 2): verifiable data passing plus CPU load.

  testtask [--seconds S] [--out-mb M] [--procs N]

1. Checks its inputs: for every predecessor listed in EPOSS_INPUTS there must
   be /eposs/in/<pred>/manifest.json, and data.bin must match its sha256.
2. Keeps N processes (default EPOSS_VCPUS) busy for S seconds (wall clock).
3. Writes M MB of random bytes to /eposs/out/data.bin and a manifest with
   its sha256 and the checksums of the inputs it consumed.
Exits non-zero if any input is missing or corrupt.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

IN = os.environ.get("EPOSS_IN", "/eposs/in")
OUT = os.environ.get("EPOSS_OUT", "/eposs/out")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def burn(seconds):
    end = time.monotonic() + seconds
    h = hashlib.sha256()
    block = b"\0" * 65536
    n = 0
    while time.monotonic() < end:
        h.update(block)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--out-mb", type=float, default=1.0)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("EPOSS_VCPUS", "1")))
    a = ap.parse_args()
    task = os.environ.get("EPOSS_TASK_ID", "?")

    inputs = {}
    for pred in filter(None, os.environ.get("EPOSS_INPUTS", "").split(",")):
        try:
            with open(os.path.join(IN, pred, "manifest.json")) as f:
                m = json.load(f)
        except OSError as e:
            sys.exit(f"{task}: input {pred} missing: {e}")
        if m.get("task") != pred or m.get("run_id") != os.environ.get("EPOSS_RUN_ID"):
            sys.exit(f"{task}: input {pred} has a wrong manifest: {m}")
        digest = sha256_file(os.path.join(IN, pred, "data.bin"))
        if digest != m["sha256"]:
            sys.exit(f"{task}: input {pred} is corrupt")
        inputs[pred] = digest

    t = time.monotonic()
    with mp.Pool(a.procs) as pool:
        blocks = sum(pool.map(burn, [a.seconds] * a.procs))
    burn_s = time.monotonic() - t

    data = os.urandom(int(a.out_mb * (1 << 20)))
    with open(os.path.join(OUT, "data.bin"), "wb") as f:
        f.write(data)
    manifest = {"task": task, "run_id": os.environ.get("EPOSS_RUN_ID"),
                "vm": os.environ.get("EPOSS_VM_ID"), "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "inputs": inputs}
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(json.dumps({"task": task, "inputs_verified": sorted(inputs), "procs": a.procs,
                      "burn_s": round(burn_s, 3), "hashed_gib": blocks * 65536 / 2**30}))


if __name__ == "__main__":
    main()
