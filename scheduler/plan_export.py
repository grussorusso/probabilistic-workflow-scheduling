"""Export a SchedulingSolution as an execution plan, and rebuild one from it.

The exported structure is the scheduling part of the PoC runner's plan.json
("eposs-plan/1", see eposs-cloud-runner/runner/eposs_runner/plan.py):

    {"vm_types": {name: {"price_per_hour": p, "vcpus": n}},
     "tasks":    {task_id: {"deps": [...], "operator": name, "copy": i}},
     "vms":      [{"id": "<type>-<idx>", "type": name, "tasks": [ids in order],
                   "planned": [[est, eft], ...]}]}

Job nodes are (Operator, i) tuples (Job.to_multidataset_job). The task id is
the operator name if the job has a single copy, else "<name>.<i>". VM ids are
"<type name>-<instance index>", as the pool's instances are named.

A VM's task order is the order in which the simulator (and the runner)
executes them: entries sorted by planned start (SchedulingSolution
.sort_schedules, as MonteCarloEvaluator does before simulating).
"""
from scheduler.job import Job, Operator
from scheduler.infrastructure import Infrastructure
from scheduler.provider import FakeProvider, FakeVMType
from scheduler.scheduling import SchedulingSolution, ScheduleEntry


def task_ids(job):
    """{node: task id} for the nodes of a (multidataset) job."""
    copies = {n[1] for n in job.nodes}
    ids = {}
    for n in job.nodes:
        tid = str(n[0]) if len(copies) == 1 else f"{n[0]}.{n[1]}"
        if tid in ids.values():
            raise ValueError(f"duplicate task id {tid}")
        ids[n] = tid
    return ids


def vm_id(vm):
    return f"{vm[0].name}-{vm[1]}"


def export_solution(job, sol):
    ids = task_ids(job)
    sol = sol.copy()
    sol.sort_schedules()
    vms = []
    vm_types = {}
    for vm in sorted(sol.vm_schedule, key=vm_id):
        entries = sol.vm_schedule[vm]
        if len(entries) == 0:
            continue
        vm_types[vm[0].name] = {"price_per_hour": round(vm[0].cost*3600.0, 6),
                                "vcpus": vm[0].core_count}
        vms.append({"id": vm_id(vm), "type": vm[0].name,
                    "tasks": [ids[e.task] for e in entries],
                    "planned": [[float(e.est), float(e.eft)] for e in entries]})
    assigned = {t for v in vms for t in v["tasks"]}
    if assigned != set(ids.values()):
        raise ValueError(f"tasks not scheduled: {sorted(set(ids.values()) - assigned)}")
    tasks = {ids[n]: {"deps": sorted(ids[p] for p in job.predecessors(n)),
                      "operator": str(n[0]), "copy": n[1]}
             for n in job.nodes}
    return {"vm_types": vm_types, "tasks": dict(sorted(tasks.items())), "vms": vms}


def import_solution(plan, vm_types=None):
    """Rebuild (job, sol, infra) from an exported or runner plan.

    vm_types: optional {name: VMType} to use; otherwise FakeVMTypes are made
    from plan["vm_types"] (price_per_hour, vcpus), on a provider without a
    vCPU limit and with as many instances per type as the plan uses.
    Nodes are (Operator(task id), 0).
    """
    counts = {}
    for v in plan["vms"]:
        counts[v["type"]] = counts.get(v["type"], 0) + 1
    if vm_types is None:
        provider = FakeProvider(None)
        provider.set_vcpu_limit(10**9)
        vm_types = {}
        for name, spec in plan["vm_types"].items():
            vmt = FakeVMType(name, name.split(".")[0], provider, int(spec.get("vcpus", 1)),
                             0, 0.0, "", float(spec["price_per_hour"])/3600.0, 0.0)
            vm_types[name] = vmt
    for name, n in counts.items():
        vm_types[name].max_instances = max(getattr(vm_types[name], "max_instances", 0), n)

    node = {tid: (Operator(tid), 0) for tid in plan["tasks"]}
    job = Job()
    for tid in plan["tasks"]:
        job.add_node(node[tid])
    for tid, spec in plan["tasks"].items():
        for d in spec.get("deps", []):
            job.add_edge(node[d], node[tid])

    sol = SchedulingSolution()
    for v in plan["vms"]:
        vmt = vm_types[v["type"]]
        idx = int(v["id"].rsplit("-", 1)[1])
        instance = (vmt, idx)
        planned = v.get("planned") or [[float(i), float(i) + 1.0] for i in range(len(v["tasks"]))]
        for tid, (est, eft) in zip(v["tasks"], planned):
            sol.add_scheduled_subtask(node[tid], instance, est, eft)
    infra = Infrastructure(list({id(t): t for t in vm_types.values()}.values()))
    return job, sol, infra
