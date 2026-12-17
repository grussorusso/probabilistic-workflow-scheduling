"""Track B workflow: the ML pipeline's 20 tasks.

  ingest -> split -> {prep_std, prep_fe} -> assemble -> 8 x train_<fam>_<shard>
  -> select -> refit -> 4 x infer_<k> -> report

Each training task runs Optuna for n_trials trials, drawn per run from
1 + NegBinomial (mean N_TRIALS_MEAN, SCV N_TRIALS_SCV), with a per-run HPO
seed. The scheduler knows the distribution of n_trials, not its value.

`tasks(cfg)` returns the plan's "tasks" section (deps, args, sample specs);
`job()` the scheduler's Job with the same task ids. No scheduler imports at
module level, so the generator of measurement plans runs with plain Python.
"""
FAMILIES = ["hgb", "xgb", "rf", "mlp"]
SHARDS = [0, 1]
INFER_PARTS = 4

DEFAULTS = {
    "dataset": "{storage}/datasets/higgs-2m.parquet",
    # tasks/mltask/prepare_dataset.py on UCI HIGGS, seed 20261130, 2M rows
    "dataset_sha256": "d32ac2de43bac3a7f619dc4fa052f40675cbb8f38976038f0948a04f4926d61a",
    "n_trials_mean": 8.0,
    "n_trials_scv": 0.3,
    # CV subsample rows per family: sized so that trials take comparable time.
    "cv_rows": {"hgb": 100_000, "xgb": 100_000, "rf": 15_000, "mlp": 60_000},
    "refit_rows": 400_000,
    "infer_rows_total": 4_000_000,
}

TRAIN = [f"train_{f}_{s}" for f in FAMILIES for s in SHARDS]
INFER = [f"infer_{k}" for k in range(INFER_PARTS)]
TASK_IDS = (["ingest", "split", "prep_std", "prep_fe", "assemble"] + TRAIN
            + ["select", "refit"] + INFER + ["report"])


def task_class(tid):
    """Profile class of a task: train tasks by family and shard; the infer
    partitions share one class."""
    return "infer" if tid.startswith("infer_") else tid


def deps():
    d = {"ingest": [], "split": ["ingest"], "prep_std": ["split"], "prep_fe": ["split"],
         "assemble": ["prep_std", "prep_fe", "split"], "select": list(TRAIN),
         "refit": ["select", "assemble"], "report": list(INFER)}
    for t in TRAIN:
        d[t] = ["assemble"]
    for t in INFER:
        d[t] = ["refit", "assemble"]
    return d


def train_args(fam, shard, cfg, n_trials="{n_trials}", hpo_seed="{hpo_seed}"):
    return ["train", "--family", fam, "--shard", str(shard), "--n-trials", str(n_trials),
            "--hpo-seed", str(hpo_seed), "--cv-rows", str(cfg["cv_rows"][fam])]


def n_trials_spec(cfg):
    return {"dist": "negbinomial", "mean": cfg["n_trials_mean"], "scv": cfg["n_trials_scv"],
            "offset": 1}


def tasks(cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    d = deps()
    ingest = ["ingest", "--dataset", cfg["dataset"]]
    if cfg.get("dataset_sha256"):
        ingest += ["--sha256", cfg["dataset_sha256"]]
    out = {
        "ingest": {"args": ingest},
        "split": {"args": ["split", "--seed", "0"]},
        "prep_std": {"args": ["prep_std"]},
        "prep_fe": {"args": ["prep_fe"]},
        "assemble": {"args": ["assemble"]},
        "select": {"args": ["select"]},
        "refit": {"args": ["refit", "--rows", str(cfg["refit_rows"])]},
        "report": {"args": ["report"]},
    }
    for f in FAMILIES:
        for s in SHARDS:
            out[f"train_{f}_{s}"] = {
                "args": train_args(f, s, cfg),
                "sample": {"n_trials": n_trials_spec(cfg),
                           "hpo_seed": {"dist": "randint", "low": 0, "high": 2**31 - 1}}}
    for k in range(INFER_PARTS):
        out[f"infer_{k}"] = {"args": ["infer", "--part", str(k), "--parts", str(INFER_PARTS),
                                      "--rows-total", str(cfg["infer_rows_total"])]}
    for t in out:
        out[t]["deps"] = d[t]
    return {t: out[t] for t in TASK_IDS}


def job():
    from scheduler.job import Job, Operator

    j = Job()
    ops = {t: Operator(t) for t in TASK_IDS}
    for t in TASK_IDS:
        j.add_node(ops[t])
    for t, ds in deps().items():
        for p in ds:
            j.add_edge(ops[p], ops[t])
    return j, ops
