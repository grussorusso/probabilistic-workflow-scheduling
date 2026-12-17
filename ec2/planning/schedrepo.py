"""Access to the scheduler repository.

Importing this module puts the scheduler repo on sys.path. Its location is
EPOSS_SCHEDULER_REPO if set; else the parent directory, when this code is the
scheduler repo's ec2/ subdirectory; else ../probabilistic-workflow-scheduling.
The offline tools (planning/, profiling/, analysis/) must run with a Python
that has the scheduler's dependencies, e.g. the scheduler repo's env/bin/python.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _default_sched_repo() -> Path:
    if (ROOT.parent / "scheduler").is_dir():  # ROOT is the scheduler repo's ec2/
        return ROOT.parent
    return ROOT.parent / "probabilistic-workflow-scheduling"


SCHED_REPO = Path(os.environ.get("EPOSS_SCHEDULER_REPO", _default_sched_repo())).resolve()
if str(SCHED_REPO) not in sys.path:
    sys.path.insert(0, str(SCHED_REPO))


def git_rev(path=SCHED_REPO) -> str:
    """Commit of a repo, with "-dirty" if it has uncommitted changes."""
    try:
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def machines(csv=SCHED_REPO / "data" / "machines_poc.csv"):
    """{type: {"price_per_hour": p, "vcpus": n}} from machines_poc.csv."""
    out = {}
    with open(csv) as f:
        f.readline()
        for line in f:
            if line.strip():
                price, cores, name = line.strip().split(",")[:3]
                out[name] = {"price_per_hour": float(price), "vcpus": int(cores)}
    return out
