"""Coordinator: executes a plan on the agents and records what happened.

  eposs-coordinator validate PLAN
  eposs-coordinator agents
  eposs-coordinator vms start|stop|status [PLAN]
  eposs-coordinator run PLAN [--run-id ID] [--seed N] [--start-vms] [--stop-vms] [--out DIR]
  eposs-coordinator campaign CAMPAIGN.json

A campaign (eposs-campaign/1) is a list of blocks, each a plan and the seeds
of its runs, executed in order. A block starts the plan's instances, runs
one run per seed and stops them; failed runs are logged and skipped, and the
campaign aborts after max_consecutive_failures. Progress goes to
<storage>/campaigns/<name>/progress.jsonl after every run.

PLAN is a local path or a storage URI (s3://.../plan.json). Task parameters
the plan samples per run are drawn from --seed (default: random, logged).

Configuration (environment; on EC2 from /etc/eposs/coordinator.env):
  EPOSS_REDIS_URL      default redis://localhost:6379/0
  EPOSS_STORAGE_URI    base location: intermediate/<run>/ and runs/<run>/ go there
  EPOSS_IMAGE_PREFIX   prefix of short image names (e.g. <registry>/eposs-poc/)
  EPOSS_PROJECT        Project tag of the pool instances (vms command)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import redis

from . import plan as planmod
from . import protocol as P
from . import storage
from .plan import Plan

log = logging.getLogger("eposs.coordinator")

CLOCK_TOL_S = 0.05  # tolerance when comparing timestamps of different hosts
PHASES = ["received", "read_start", "read_end", "exec_start", "exec_end",
          "write_start", "write_end", "done"]


class RunFailed(Exception):
    pass


def load_plan(src: str, image_prefix: str = "") -> Plan:
    data = storage.get_bytes(src) if "://" in src else Path(src).read_bytes()
    return planmod.parse(json.loads(data), image_prefix=image_prefix)


# --- agents --------------------------------------------------------------

def agent_status(r: redis.Redis) -> List[Dict[str, Any]]:
    out = []
    for vm in sorted(v.decode() for v in r.smembers(P.AGENTS_SET)):
        info = {k.decode(): v.decode() for k, v in r.hgetall(P.agent_key(vm)).items()}
        info["vm_id"] = vm
        info["alive"] = bool(r.exists(P.alive_key(vm)))
        out.append(info)
    return out


def wait_agents(r: redis.Redis, plan: Plan, timeout_s: float, since: float = 0.0,
                fresh: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Wait until the agents of all the plan's VMs are alive and idle.

    The agents of the VMs in fresh must also have registered after since
    (their instance was just started; older registrations are stale).
    """
    fresh = fresh or []
    deadline = time.time() + timeout_s
    while True:
        st = {a["vm_id"]: a for a in agent_status(r)}
        missing = []
        for vm in plan.vms.values():
            a = st.get(vm.id)
            ok = (a is not None and a["alive"] and a.get("state") == "idle"
                  and (vm.id not in fresh or float(a.get("started_at", 0)) >= since))
            if not ok:
                missing.append(vm.id)
            elif a.get("vm_type") and a["vm_type"] != vm.type:
                raise RunFailed(f"agent {vm.id} is a {a['vm_type']}, plan says {vm.type}")
        if not missing:
            return {v: st[v] for v in plan.vms}
        if time.time() > deadline:
            raise RunFailed(f"agents not ready after {timeout_s:.0f} s: {missing}")
        time.sleep(1)


# --- EC2 pool (start/stop the plan's instances) -----------------------------

def _ec2():
    import boto3
    return boto3.client("ec2", region_name=os.environ.get("AWS_REGION") or None)


def pool_instances(vm_ids: Optional[List[str]] = None) -> Dict[str, Dict[str, str]]:
    project = os.environ.get("EPOSS_PROJECT", "eposs-poc")
    filters = [{"Name": "tag:Project", "Values": [project]},
               {"Name": "tag:Role", "Values": ["worker"]},
               {"Name": "instance-state-name",
                "Values": ["pending", "running", "stopping", "stopped"]}]
    if vm_ids:
        filters.append({"Name": "tag:VmId", "Values": vm_ids})
    out = {}
    for page in _ec2().get_paginator("describe_instances").paginate(Filters=filters):
        for res in page["Reservations"]:
            for i in res["Instances"]:
                tags = {t["Key"]: t["Value"] for t in i.get("Tags", [])}
                out[tags.get("VmId", i["InstanceId"])] = {
                    "instance_id": i["InstanceId"], "type": i["InstanceType"],
                    "state": i["State"]["Name"], "private_ip": i.get("PrivateIpAddress", "")}
    if vm_ids:
        missing = sorted(set(vm_ids) - set(out))
        if missing:
            raise RunFailed(f"no pool instance for VMs {missing}")
    return out


def vms_start(vm_ids: List[str]) -> List[str]:
    """Start the instances and wait until running. Returns the VMs that were
    not already running."""
    inst = pool_instances(vm_ids)
    started = sorted(v for v, i in inst.items() if i["state"] not in ("pending", "running"))
    ids = [i["instance_id"] for i in inst.values()]
    t = time.time()
    if any(i["state"] == "stopping" for i in inst.values()):
        _ec2().get_waiter("instance_stopped").wait(
            InstanceIds=[i["instance_id"] for i in inst.values() if i["state"] == "stopping"],
            WaiterConfig={"Delay": 5})
    _ec2().start_instances(InstanceIds=ids)
    _ec2().get_waiter("instance_running").wait(InstanceIds=ids, WaiterConfig={"Delay": 5})
    log.info("instances running after %.0f s: %s", time.time() - t, " ".join(sorted(inst)))
    return started


def vms_stop(vm_ids: List[str], wait: bool = True) -> None:
    inst = pool_instances(vm_ids)
    ids = [i["instance_id"] for i in inst.values()]
    _ec2().stop_instances(InstanceIds=ids)
    if wait:
        _ec2().get_waiter("instance_stopped").wait(InstanceIds=ids, WaiterConfig={"Delay": 5})
    log.info("instances stopped: %s", " ".join(sorted(inst)))


# --- run -----------------------------------------------------------------

class Run:
    def __init__(self, r: redis.Redis, plan: Plan, run_id: str, storage_base: str,
                 seed: int = 0):
        self.r = r
        self.plan = plan
        self.seed = seed
        self.params = planmod.sample_params(plan, seed)
        self.run_id = run_id
        self.stream = P.events_key(run_id)
        self.last_id = "0-0"
        self.storage_base = storage_base
        self.records: List[Dict[str, Any]] = []  # coordinator-side log
        self.events: Dict[str, Dict[str, Any]] = {}  # task id -> task_done/failed event
        self.dispatched: Dict[str, float] = {}
        self.seen_done: Dict[str, float] = {}  # coordinator time the completion was seen

    def record(self, kind: str, **kw: Any) -> None:
        rec = {"kind": kind, "t": time.time(), "source": "coordinator"}
        rec.update(kw)
        self.records.append(rec)

    def intermediate_uri(self, tid: str) -> str:
        return storage.join(self.storage_base, "intermediate", self.run_id, tid)

    def read_events(self, block_ms: int = 1000) -> List[Dict[str, Any]]:
        resp = self.r.xread({self.stream: self.last_id}, block=block_ms, count=100)
        out = []
        for _, entries in resp or []:
            for eid, fields in entries:
                self.last_id = eid
                ev = P.loads(fields[b"data"])
                ev["stream_id"] = eid.decode() if isinstance(eid, bytes) else eid
                ev["seen"] = time.time()
                ev["source"] = "agent"
                self.records.append(ev)
                out.append(ev)
        return out

    def send(self, vm: str, msg: Dict[str, Any]) -> None:
        msg.update(run_id=self.run_id, events=self.stream)
        self.r.rpush(P.queue_key(vm), P.dumps(msg))

    def wait_kind(self, kinds: Dict[str, str], vms: List[str], timeout_s: float,
                  check_alive: bool = True) -> Dict[str, Dict[str, Any]]:
        """Wait for one event of kinds[ok] per VM; kinds["fail"] aborts."""
        got: Dict[str, Dict[str, Any]] = {}
        deadline = time.time() + timeout_s
        while len(got) < len(vms):
            if time.time() > deadline:
                raise RunFailed(f"timeout waiting for {kinds['ok']} from "
                                f"{sorted(set(vms) - set(got))}")
            for ev in self.read_events():
                if ev["kind"] == kinds.get("fail"):
                    raise RunFailed(f"{ev['vm']}: {ev.get('error')}")
                if ev["kind"] == kinds["ok"]:
                    got[ev["vm"]] = ev
            if check_alive:
                self.check_alive([v for v in vms if v not in got])
        return got

    def check_alive(self, vms: List[str]) -> None:
        dead = [v for v in vms if not self.r.exists(P.alive_key(v))]
        if dead:
            raise RunFailed(f"agents lost (no heartbeat): {dead}")

    def message_for(self, tid: str) -> Dict[str, Any]:
        t = self.plan.tasks[tid]
        inputs = []
        for d in t.deps:
            local = self.plan.tasks[d].vm == t.vm
            inp: Dict[str, Any] = {"task": d, "local": local}
            if not local:
                inp["uri"] = self.intermediate_uri(d)
            inputs.append(inp)
        args = planmod.render_args(t.args, {"storage": self.storage_base.rstrip("/"),
                                            **self.params.get(tid, {})})
        return {"kind": "task", "task_id": tid, "image": t.image, "args": args,
                "env": t.env, "timeout_s": t.timeout_s, "inputs": inputs,
                "upload_to": self.intermediate_uri(tid) if t.needs_upload else None}

    def execute(self, timeout_s: float) -> None:
        """Release tasks as in the scheduler's simulate() until all are done."""
        plan = self.plan
        pos = {v: 0 for v in plan.vms}
        busy: Dict[str, str] = {}
        done: set = set()

        def dispatch_ready() -> None:
            for v in plan.vms:
                if v in busy:
                    continue
                tid = planmod.ready_on(plan, v, pos[v], done)
                if tid is not None:
                    self.dispatched[tid] = time.time()
                    self.send(v, self.message_for(tid))
                    self.record("dispatched", task_id=tid, vm=v)
                    busy[v] = tid

        self.t0 = time.time()
        self.record("run_start")
        dispatch_ready()
        deadline = self.t0 + timeout_s
        failure: Optional[str] = None
        while len(done) < len(plan.tasks):
            if time.time() > deadline:
                failure = f"run timeout ({timeout_s:.0f} s)"
                break
            for ev in self.read_events():
                if ev["kind"] not in ("task_done", "task_failed"):
                    continue
                tid = ev["task_id"]
                self.events[tid] = ev
                busy.pop(plan.tasks[tid].vm, None)
                if ev["kind"] == "task_failed":
                    failure = failure or f"task {tid} failed in {ev.get('phase')}: {ev.get('error')}"
                    continue
                self.seen_done[tid] = ev["seen"]
                done.add(tid)
                pos[plan.tasks[tid].vm] += 1
                log.info("done %-12s on %-14s exec %6.2f s  (%d/%d)", tid, ev["vm"],
                         ev["d"].get("exec_s", 0), len(done), len(plan.tasks))
            if failure:
                break
            try:
                self.check_alive(list(busy))
            except RunFailed as e:
                failure = str(e)
                break
            dispatch_ready()

        if failure:
            # No retries: the run is failed. Let in-flight tasks finish so the
            # agents are idle for the next run.
            self.record("run_failed", error=failure)
            log.error("run failed: %s", failure)
            drain_until = time.time() + 120
            while busy and time.time() < drain_until:
                for ev in self.read_events():
                    if ev["kind"] in ("task_done", "task_failed"):
                        self.events[ev["task_id"]] = ev
                        busy.pop(ev["vm"], None)
            raise RunFailed(failure)
        self.record("run_end")


def summarize(run: Run, status: str, error: Optional[str],
              agents: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    plan = run.plan
    t0 = getattr(run, "t0", None)
    tasks: Dict[str, Any] = {}
    for tid, t in plan.tasks.items():
        ev = run.events.get(tid)
        rec: Dict[str, Any] = {"vm": t.vm, "deps": t.deps, "needs_upload": t.needs_upload}
        if tid in run.params:
            rec["sampled"] = run.params[tid]
        if tid in run.dispatched and t0 is not None:
            rec["dispatched"] = run.dispatched[tid] - t0
        if ev:
            rec["status"] = "done" if ev["kind"] == "task_done" else "failed"
            rec["t"] = {k: v - t0 for k, v in ev.get("t", {}).items()} if t0 else {}
            if tid in run.seen_done and t0 is not None:
                rec["seen"] = run.seen_done[tid] - t0  # completion seen by the coordinator
            rec["d"] = ev.get("d", {})
            for k in ("read_bytes", "write_bytes", "output_bytes", "uploaded",
                      "remote_inputs", "local_inputs", "exit_code", "error", "phase"):
                if k in ev:
                    rec[k] = ev[k]
        else:
            rec["status"] = "not_run"
        tasks[tid] = rec

    vms: Dict[str, Any] = {}
    total_cost = 0.0
    for v in plan.vms.values():
        evs = [run.events[t] for t in v.tasks if t in run.events]
        rec = {"type": v.type, "tasks": v.tasks,
               "instance_id": agents.get(v.id, {}).get("instance_id", ""),
               "clock": getattr(run, "prepared", {}).get(v.id, {}).get("clock")}
        if evs and all(e["kind"] == "task_done" for e in evs) and len(evs) == len(v.tasks):
            # Model lease: first task start to last task end (agent clock).
            start = min(e["t"]["received"] for e in evs)
            end = max(e["t"]["done"] for e in evs)
            billed = planmod.billed_seconds(end - start, plan.billing_period_s, plan.billing_min_s)
            rec.update(lease_start=start - t0, lease_end=end - t0, lease_s=end - start,
                       billed_s=billed, cost_usd=plan.prices[v.type] * billed / 3600.0)
            total_cost += rec["cost_usd"]
        vms[v.id] = rec

    out: Dict[str, Any] = {
        "run_id": run.run_id, "plan_name": plan.name, "plan_sha256": plan.sha256,
        "seed": run.seed, "status": status, "error": error,
        "billing": {"period_s": plan.billing_period_s, "min_s": plan.billing_min_s},
        "started_at": datetime.fromtimestamp(t0, timezone.utc).isoformat() if t0 else None,
        "deadline_s": plan.deadline_s, "tasks": tasks, "vms": vms,
        "agents": agents,
    }
    if status == "ok":
        makespan = max(run.events[t]["t"]["done"] for t in plan.tasks) - t0
        out.update(makespan_s=makespan, cost_usd=total_cost)
        if plan.deadline_s is not None:
            out["met_deadline"] = makespan <= plan.deadline_s
        out["checks"] = verify(run)
    return out


def verify(run: Run) -> Dict[str, Any]:
    """Check that the run followed the plan's semantics."""
    plan = run.plan
    problems: Dict[str, List[str]] = {"order": [], "transfers": [], "phases": []}
    for v in plan.vms.values():
        prev = None
        for tid in v.tasks:
            ev = run.events[tid]
            t = ev["t"]
            missing = [p for p in PHASES if p not in t]
            if missing:
                problems["phases"].append(f"{tid}: missing {missing}")
            elif any(t[a] > t[b] for a, b in zip(PHASES, PHASES[1:])):
                problems["phases"].append(f"{tid}: phases out of order")
            # Released after all deps completed (coordinator clock) ...
            for d in plan.tasks[tid].deps:
                if run.dispatched[tid] < run.seen_done[d]:
                    problems["order"].append(f"{tid} dispatched before {d} completed")
                if t["received"] < run.events[d]["t"]["done"] - CLOCK_TOL_S:
                    problems["order"].append(f"{tid} started before {d} ended (agent clocks)")
            # ... and after the previous task of its VM (same clock).
            if prev is not None and t["received"] < run.events[prev]["t"]["done"]:
                problems["order"].append(f"{tid} overlapped {prev} on {v.id}")
            prev = tid
    for tid, task in plan.tasks.items():
        ev = run.events[tid]
        if bool(ev.get("uploaded")) != task.needs_upload:
            problems["transfers"].append(f"{tid}: uploaded={ev.get('uploaded')}, "
                                         f"expected {task.needs_upload}")
        exp_remote = sorted(d for d in task.deps if plan.tasks[d].vm != task.vm)
        if sorted(ev.get("remote_inputs", [])) != exp_remote:
            problems["transfers"].append(f"{tid}: downloaded {ev.get('remote_inputs')}, "
                                         f"expected {exp_remote}")
        if exp_remote and not ev.get("read_bytes"):
            problems["transfers"].append(f"{tid}: no bytes downloaded")
    disp = [ev["t"]["received"] - run.dispatched[tid] for tid, ev in run.events.items()]
    return {"ok": not any(problems.values()), "problems": problems,
            "dispatch_latency_s": {"max": max(disp), "mean": sum(disp) / len(disp)}}


def do_run(args: argparse.Namespace) -> int:
    prefix = os.environ.get("EPOSS_IMAGE_PREFIX", "")
    plan = load_plan(args.plan, image_prefix=prefix)
    base = os.environ.get("EPOSS_STORAGE_URI")
    if not base:
        raise SystemExit("EPOSS_STORAGE_URI is not set")
    r = redis.Redis.from_url(os.environ.get("EPOSS_REDIS_URL", "redis://localhost:6379/0"))
    run_id = args.run_id or "{}-{}-{}".format(
        plan.name, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), secrets.token_hex(2))
    vm_ids = list(plan.vms)
    seed = args.seed if args.seed is not None else secrets.randbits(31)
    log.info("run %s: plan %s (%s), %d tasks on %d VMs, seed %d", run_id, plan.name,
             plan.sha256[:12], len(plan.tasks), len(vm_ids), seed)

    run = Run(r, plan, run_id, base, seed=seed)
    run.record("run_params", seed=seed, sampled=run.params)
    status, error = "ok", None
    agents: Dict[str, Dict[str, Any]] = {}
    try:
        since, fresh = time.time(), []
        if args.start_vms:
            fresh = vms_start(vm_ids)
            run.record("vms_running", vms=vm_ids, started=fresh, start_requested=since)
        agents = wait_agents(r, plan, args.agent_timeout, since=since, fresh=fresh)
        run.record("agents_ready", agents=agents)
        if fresh:
            log.info("agents of the started VMs registered %.0f s after the start request",
                     max(float(agents[v]["started_at"]) for v in fresh) - since)
        for v in vm_ids:
            r.delete(P.queue_key(v))
            run.send(v, {"kind": "prepare", "images": plan.images(v)})
        run.prepared = run.wait_kind({"ok": "prepared", "fail": "prepare_failed"}, vm_ids,
                                     args.prepare_timeout)
        log.info("agents prepared; starting")
        run.execute(args.timeout)
    except RunFailed as e:
        status, error = "failed", str(e)
    finally:
        if not args.keep_work:
            for v in vm_ids:
                run.send(v, {"kind": "cleanup"})
            try:
                run.wait_kind({"ok": "cleaned"}, vm_ids, 60, check_alive=False)
            except RunFailed as e:
                log.warning("cleanup: %s", e)
        if args.stop_vms:
            vms_stop(vm_ids, wait=False)
        r.expire(run.stream, 7 * 24 * 3600)

    summary = summarize(run, status, error, agents)
    run_uri = storage.join(base, "runs", run_id)
    files = {
        "plan.json": json.dumps(plan.raw, indent=2).encode(),
        "events.jsonl": "".join(json.dumps(x) + "\n" for x in run.records).encode(),
        "summary.json": json.dumps(summary, indent=2).encode(),
    }
    for name, data in files.items():
        storage.put_bytes(run_uri + name, data)
        if args.out:
            p = Path(args.out) / run_id / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    print_summary(summary, run_uri)
    return 0 if status == "ok" and summary["checks"]["ok"] else 1


def do_campaign(path: str) -> int:
    base = os.environ.get("EPOSS_STORAGE_URI")
    if not base:
        raise SystemExit("EPOSS_STORAGE_URI is not set")
    c = json.loads(storage.get_bytes(path) if "://" in path else Path(path).read_bytes())
    if c.get("format") != "eposs-campaign/1":
        raise SystemExit(f"{path}: not an eposs-campaign/1 file")
    opts = c.get("run_options", {})
    max_fail = int(c.get("max_consecutive_failures", 3))
    manage = bool(c.get("manage_vms", True))  # false: local tests, no EC2
    log_uri = storage.join(base, "campaigns", c["name"]) + "progress.jsonl"
    lines: List[str] = []

    def note(**kw: Any) -> None:
        kw["t"] = datetime.now(timezone.utc).isoformat()
        lines.append(json.dumps(kw) + "\n")
        storage.put_bytes(log_uri, "".join(lines).encode())

    note(kind="campaign_start", name=c["name"], blocks=len(c["blocks"]),
         runs=sum(len(b["seeds"]) for b in c["blocks"]))
    fails, aborted = 0, False
    for bi, block in enumerate(c["blocks"]):
        plan_uri = c["plans"][block["plan"]]
        vm_ids = list(load_plan(plan_uri).vms)
        note(kind="block_start", block=bi, plan=block["plan"], seeds=block["seeds"])
        try:
            for seed in block["seeds"]:
                run_id = "{}-{}-s{}".format(c["name"], block["plan"], seed)
                args = argparse.Namespace(
                    plan=plan_uri, run_id=run_id, seed=seed, start_vms=manage, stop_vms=False,
                    keep_work=False, out=None, timeout=float(opts.get("timeout", 3600)),
                    agent_timeout=float(opts.get("agent_timeout", 300)),
                    prepare_timeout=float(opts.get("prepare_timeout", 900)))
                t0 = time.time()
                try:
                    rc = do_run(args)
                except Exception as e:  # noqa: BLE001 - keep the campaign going
                    log.exception("run %s", run_id)
                    rc, err = 2, f"{type(e).__name__}: {e}"
                else:
                    err = None
                note(kind="run", block=bi, plan=block["plan"], seed=seed, run_id=run_id,
                     rc=rc, error=err, wall_s=round(time.time() - t0, 1))
                fails = 0 if rc == 0 else fails + 1
                if fails >= max_fail:
                    aborted = True
                    break
        finally:
            try:
                if manage:
                    vms_stop(vm_ids, wait=True)
            except Exception as e:  # noqa: BLE001
                log.error("stopping %s: %s", vm_ids, e)
                note(kind="stop_failed", block=bi, error=str(e))
            note(kind="block_end", block=bi)
        if aborted:
            break
    note(kind="campaign_end", aborted=aborted)
    return 1 if aborted else 0


def print_summary(s: Dict[str, Any], uri: str) -> None:
    print(f"\nrun {s['run_id']}: {s['status']}" + (f" ({s['error']})" if s["error"] else ""))
    if s["status"] == "ok":
        dl = s.get("deadline_s")
        print(f"makespan {s['makespan_s']:.2f} s" + (f" (deadline {dl} s, met={s['met_deadline']})"
                                                     if dl is not None else "")
              + f", model cost ${s['cost_usd']:.5f}")
        print(f"{'task':12} {'vm':14} {'start':>8} {'read':>7} {'exec':>7} {'write':>7} {'end':>8}  up")
        for tid, t in sorted(s["tasks"].items(), key=lambda x: x[1]["t"]["received"]):
            print(f"{tid:12} {t['vm']:14} {t['t']['received']:8.2f} {t['d']['read_s']:7.2f} "
                  f"{t['d']['exec_s']:7.2f} {t['d']['write_s']:7.2f} {t['t']['done']:8.2f}  "
                  f"{'yes' if t['uploaded'] else 'no'}")
        for v, rec in s["vms"].items():
            print(f"  {v:14} lease {rec['lease_s']:7.2f} s  ${rec['cost_usd']:.5f}")
        c = s["checks"]
        print(f"checks: {'OK' if c['ok'] else 'FAILED'}; dispatch latency "
              f"max {c['dispatch_latency_s']['max'] * 1000:.1f} ms")
        for kind, probs in c["problems"].items():
            for p in probs:
                print(f"  [{kind}] {p}")
    print(f"logs: {uri}")


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="eposs-coordinator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate", help="check a plan")
    p.add_argument("plan")
    sub.add_parser("agents", help="list registered agents")
    p = sub.add_parser("vms", help="start/stop/status of the pool instances")
    p.add_argument("action", choices=["start", "stop", "status"])
    p.add_argument("plan", nargs="?", help="only the plan's VMs (default: all)")
    p = sub.add_parser("run", help="execute a plan")
    p.add_argument("plan")
    p.add_argument("--run-id")
    p.add_argument("--seed", type=int, help="seed of the per-run task parameters")
    p.add_argument("--start-vms", action="store_true", help="start the plan's instances first")
    p.add_argument("--stop-vms", action="store_true", help="stop the plan's instances at the end")
    p.add_argument("--keep-work", action="store_true", help="keep the agents' local work dirs")
    p.add_argument("--timeout", type=float, default=3600, help="run timeout (s)")
    p.add_argument("--agent-timeout", type=float, default=300, help="wait for agents (s)")
    p.add_argument("--prepare-timeout", type=float, default=900, help="image pulls (s)")
    p.add_argument("--out", help="also write the run logs under this local dir")
    p = sub.add_parser("campaign", help="execute a campaign (blocks of runs)")
    p.add_argument("campaign", help="local path or storage URI")
    args = ap.parse_args(argv)

    if args.cmd == "validate":
        plan = load_plan(args.plan, os.environ.get("EPOSS_IMAGE_PREFIX", ""))
        print(f"{plan.name}: OK, {len(plan.tasks)} tasks on {len(plan.vms)} VMs, "
              f"{sum(t.needs_upload for t in plan.tasks.values())} uploads; "
              f"sha256 {plan.sha256}")
        for v in plan.vms.values():
            print(f"  {v.id:14} {' '.join(v.tasks)}")
        return
    if args.cmd == "agents":
        r = redis.Redis.from_url(os.environ.get("EPOSS_REDIS_URL", "redis://localhost:6379/0"))
        for a in agent_status(r):
            print(f"{a['vm_id']:14} {'alive' if a['alive'] else 'dead ':5} {a.get('state', ''):5} "
                  f"{a.get('vcpus', ''):>3} vCPU  {a.get('instance_id', '')}  "
                  f"code {a.get('code_id', '') or '-'}  {a.get('current', '')}")
        return
    if args.cmd == "vms":
        ids = list(load_plan(args.plan).vms) if args.plan else None
        if args.action == "status":
            for vm, i in sorted(pool_instances(ids).items()):
                print(f"{vm:14} {i['type']:12} {i['state']:9} {i['private_ip']:15} {i['instance_id']}")
        elif args.action == "start":
            vms_start(ids or list(pool_instances()))
        else:
            vms_stop(ids or list(pool_instances()))
        return
    if args.cmd == "campaign":
        sys.exit(do_campaign(args.campaign))
    try:
        sys.exit(do_run(args))
    except (planmod.PlanError, RunFailed) as e:
        log.error("%s", e)
        sys.exit(2)


if __name__ == "__main__":
    main()
