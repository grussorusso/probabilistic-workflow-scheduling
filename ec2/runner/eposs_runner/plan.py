"""Scheduling plans (plan.json) and their validation.

Format "eposs-plan/1":

{
  "format": "eposs-plan/1",
  "name": "hello5",
  "vm_types": {"c5.large": {"price_per_hour": 0.097}, ...},
  "defaults": {"image": "testtask", "timeout_s": 900, "env": {}},
  "tasks": {
    "t1": {"deps": [], "args": ["--seconds", "5"], "image": "...", "env": {...}},
    "t2": {"deps": ["t1"], "args": ["--work", "{work}"],
           "sample": {"work": {"dist": "gamma", "mean": 30, "scv": 1.0}}},
    ...
  },
  "vms": [{"id": "c5.large-0", "type": "c5.large", "tasks": ["t1", "t2"]}, ...],
  "deadline_s": 300,          # optional
  "billing": {"period_s": 1, "min_s": 60},   # optional, for the model cost
  "meta": {...}               # optional: algorithm, parameters, predictions...
}

"sample" lists parameters drawn anew for every run (by the coordinator, from
the run's seed); "{name}" in args is replaced by the drawn value, and
"{storage}" by the run's storage base URI (no trailing slash).
Distributions: {"dist": "fixed", "value": v}, {"dist": "gamma", "mean": m,
"scv": c} (SCV = variance / mean^2), {"dist": "uniform", "low": a, "high": b},
{"dist": "randint", "low": a, "high": b} (inclusive), {"dist": "negbinomial",
"mean": m, "scv": c, "offset": k} (k + a negative binomial; m and c are the
mean and SCV of the total). Integral values render without a decimal point.

Semantics (as in the scheduler's simulate()): each VM runs its tasks one at
a time, in the given order. A task starts when all its deps have finished
and the previous task of its VM has finished. A task's output is uploaded
only if some successor runs on another VM.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

FORMAT = "eposs-plan/1"


class PlanError(ValueError):
    pass


@dataclass
class Task:
    id: str
    deps: List[str]
    image: str
    args: List[str]
    env: Dict[str, str]
    timeout_s: float
    sample: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    vm: str = ""
    succs: List[str] = field(default_factory=list)
    # The output goes to storage: some successor runs on another VM.
    needs_upload: bool = False


@dataclass
class Vm:
    id: str
    type: str
    tasks: List[str]


@dataclass
class Plan:
    raw: Dict[str, Any]
    name: str
    tasks: Dict[str, Task]
    vms: Dict[str, Vm]
    prices: Dict[str, float]
    deadline_s: Optional[float]
    sha256: str
    billing_period_s: float = 0.0
    billing_min_s: float = 0.0

    def images(self, vm_id: str) -> List[str]:
        return sorted({self.tasks[t].image for t in self.vms[vm_id].tasks})


def _sha256(raw: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parse(raw: Dict[str, Any], image_prefix: str = "") -> Plan:
    """Parse and validate a plan. Short image names get image_prefix."""
    if raw.get("format") != FORMAT:
        raise PlanError(f"format must be {FORMAT!r}")
    defaults = raw.get("defaults", {})
    vm_types = raw.get("vm_types", {})
    prices = {}
    for t, spec in vm_types.items():
        if "price_per_hour" not in spec:
            raise PlanError(f"vm_types[{t}] lacks price_per_hour")
        prices[t] = float(spec["price_per_hour"])

    tasks: Dict[str, Task] = {}
    for tid, spec in raw.get("tasks", {}).items():
        image = spec.get("image", defaults.get("image"))
        if not image:
            raise PlanError(f"task {tid}: no image")
        if "/" not in image:  # short name: repository in our registry
            image = image_prefix + image
        if ":" not in image.rsplit("/", 1)[-1] and "@" not in image:
            image += ":latest"
        env = dict(defaults.get("env", {}))
        env.update(spec.get("env", {}))
        tasks[tid] = Task(
            id=tid,
            deps=list(spec.get("deps", [])),
            image=image,
            args=[str(a) for a in spec.get("args", defaults.get("args", []))],
            env={k: str(v) for k, v in env.items()},
            timeout_s=float(spec.get("timeout_s", defaults.get("timeout_s", 3600))),
            sample=dict(spec.get("sample", {})),
        )
        for name, dist in tasks[tid].sample.items():
            try:
                draw(dist, random.Random(0))
            except (KeyError, TypeError, ValueError) as e:
                raise PlanError(f"task {tid}: bad sample spec for {name}: {dist} ({e})")
        for a in tasks[tid].args:
            for name in _PLACEHOLDER.findall(a):
                if name not in tasks[tid].sample and name not in RESERVED:
                    raise PlanError(f"task {tid}: args use {{{name}}}, which is not sampled")
    if not tasks:
        raise PlanError("no tasks")
    for t in tasks.values():
        for d in t.deps:
            if d not in tasks:
                raise PlanError(f"task {t.id}: unknown dep {d}")
            if d == t.id:
                raise PlanError(f"task {t.id} depends on itself")
            tasks[d].succs.append(t.id)

    vms: Dict[str, Vm] = {}
    for v in raw.get("vms", []):
        vm = Vm(id=v["id"], type=v["type"], tasks=list(v["tasks"]))
        if vm.id in vms:
            raise PlanError(f"duplicate VM {vm.id}")
        if vm.type not in prices:
            raise PlanError(f"VM {vm.id}: type {vm.type} not in vm_types")
        if not vm.tasks:
            raise PlanError(f"VM {vm.id} has no tasks")
        for tid in vm.tasks:
            if tid not in tasks:
                raise PlanError(f"VM {vm.id}: unknown task {tid}")
            if tasks[tid].vm:
                raise PlanError(f"task {tid} assigned to both {tasks[tid].vm} and {vm.id}")
            tasks[tid].vm = vm.id
        vms[vm.id] = vm
    for t in tasks.values():
        if not t.vm:
            raise PlanError(f"task {t.id} not assigned to any VM")
        t.needs_upload = any(tasks[s].vm != t.vm for s in t.succs)

    billing = raw.get("billing", {})
    plan = Plan(raw=raw, name=str(raw.get("name", "plan")), tasks=tasks, vms=vms,
                prices=prices, deadline_s=raw.get("deadline_s"), sha256=_sha256(raw),
                billing_period_s=float(billing.get("period_s", 0)),
                billing_min_s=float(billing.get("min_s", 0)))
    order = execution_order(plan)
    if len(order) != len(tasks):
        stuck = sorted(set(tasks) - set(order))
        raise PlanError(f"plan deadlocks (cycle in deps, or VM orders inconsistent "
                        f"with deps); never released: {stuck}")
    return plan


def ready_on(plan: Plan, vm_id: str, pos: int, done: set) -> Optional[str]:
    """Task at position pos of the VM if it can be released now, else None."""
    vm = plan.vms[vm_id]
    if pos >= len(vm.tasks):
        return None
    t = plan.tasks[vm.tasks[pos]]
    return t.id if all(d in done for d in t.deps) else None


def execution_order(plan: Plan) -> List[str]:
    """Release order with the coordinator's rules and zero durations.

    Shorter than the task list if the plan deadlocks.
    """
    pos = {v: 0 for v in plan.vms}
    done: set = set()
    order: List[str] = []
    progress = True
    while progress:
        progress = False
        for v in plan.vms:
            t = ready_on(plan, v, pos[v], done)
            if t is not None:
                done.add(t)
                order.append(t)
                pos[v] += 1
                progress = True
    return order


# --- per-run parameters ----------------------------------------------------

_PLACEHOLDER = re.compile(r"\{(\w+)\}")
# Placeholders the coordinator fills in, not sampled: {storage} is the run's
# storage base URI without its trailing slash (EPOSS_STORAGE_URI), so plans
# can name inputs in the bucket without naming the bucket.
RESERVED = ("storage",)


def draw(dist: Dict[str, Any], rng: random.Random) -> float:
    kind = dist["dist"]
    if kind == "fixed":
        return float(dist["value"])
    if kind == "gamma":
        mean, scv = float(dist["mean"]), float(dist["scv"])
        if mean <= 0 or scv <= 0:
            raise ValueError("mean and scv must be > 0")
        shape = 1.0 / scv
        return rng.gammavariate(shape, mean / shape)
    if kind == "uniform":
        lo, hi = float(dist["low"]), float(dist["high"])
        if hi < lo:
            raise ValueError("high < low")
        return rng.uniform(lo, hi)
    if kind == "randint":
        lo, hi = int(dist["low"]), int(dist["high"])
        if hi < lo:
            raise ValueError("high < low")
        return float(rng.randint(lo, hi))
    if kind == "negbinomial":
        # offset + NegBinomial, with the mean and SCV of the total: Y = X - offset
        # has mean mu and variance scv * mean^2 > mu (Gamma-Poisson mixture).
        mean, scv = float(dist["mean"]), float(dist["scv"])
        off = int(dist.get("offset", 0))
        mu, var = mean - off, scv * mean * mean
        if mu <= 0 or var <= mu:
            raise ValueError("negbinomial needs mean > offset and scv*mean^2 > mean-offset")
        p = mu / var
        r = mu * p / (1 - p)
        return float(off + _poisson(rng.gammavariate(r, (1 - p) / p), rng))
    raise ValueError(f"unknown dist {kind!r}")


def _poisson(lam: float, rng: random.Random) -> int:
    """Poisson variate by sequential inversion (fine for the small rates used here)."""
    if lam <= 0:
        return 0
    if lam > 500:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    k, prob = 0, math.exp(-lam)
    cum, u = prob, rng.random()
    while u > cum:
        k += 1
        prob *= lam / k
        cum += prob
        if prob < 1e-300:
            break
    return k


def sample_params(plan: Plan, seed: int) -> Dict[str, Dict[str, float]]:
    """Draw the sampled parameters of every task for one run.

    Each (task, parameter) has its own stream, seeded by (seed, task,
    parameter), so a value does not depend on the other tasks of the plan.
    """
    out: Dict[str, Dict[str, float]] = {}
    for tid, t in plan.tasks.items():
        if t.sample:
            out[tid] = {name: draw(dist, random.Random(f"{seed}:{tid}:{name}"))
                        for name, dist in sorted(t.sample.items())}
    return out


def render_args(args: List[str], values: Dict[str, Any]) -> List[str]:
    def fmt(v) -> str:
        if isinstance(v, str):
            return v
        v = float(v)
        return str(int(v)) if v.is_integer() and abs(v) < 2 ** 53 else repr(v)
    return [_PLACEHOLDER.sub(lambda m: fmt(values[m.group(1)]), a) for a in args]


def billed_seconds(lease_s: float, period_s: float, min_s: float) -> float:
    """Billed duration of a lease: rounded up to whole periods, at least min_s."""
    if period_s > 0:
        lease_s = math.ceil(lease_s / period_s) * period_s
    return max(lease_s, min_s)
