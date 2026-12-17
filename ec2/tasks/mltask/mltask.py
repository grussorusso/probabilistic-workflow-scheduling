"""Track B tasks: an ML pipeline on a HIGGS subsample.

  mltask ingest   --dataset URI [--sha256 HEX]
  mltask split    [--seed S]
  mltask prep_std
  mltask prep_fe  [--pca 10]
  mltask assemble
  mltask train    --family {hgb,xgb,rf,mlp} --shard {0,1} --n-trials N --hpo-seed S
                  [--cv-rows R] [--folds 3]
  mltask select
  mltask refit    [--rows R]
  mltask infer    --part K --parts P [--rows-total M]
  mltask report

Inputs are the predecessors' output dirs under $EPOSS_IN/<task>/ (found by
the files they contain, not by task name); outputs go to $EPOSS_OUT. Arrays
are .npy (features float32, labels uint8). The thread count is $EPOSS_VCPUS
(all BLAS/OpenMP pools and n_jobs), except for the mlp family, which runs on
one thread. Every command prints one JSON line with its timings; train also
records the duration of every trial.

Dataset URIs: s3://bucket/key.parquet, a local .parquet path, or
synthetic:N (N rows with HIGGS' shape: label + 28 features, for tests).
HIGGS columns: label, 21 low-level features, 7 high-level features.
"""
import os
import sys

THREADS = os.environ.get("EPOSS_VCPUS") or str(os.cpu_count() or 1)
if len(sys.argv) > 1 and sys.argv[1] == "train" and "mlp" in sys.argv:
    THREADS = "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = THREADS

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import warnings  # noqa: E402

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

warnings.filterwarnings("ignore", message=".*optimization hasn't converged.*")

N_LOW, N_HIGH = 21, 7
IN = Path(os.environ.get("EPOSS_IN", "/eposs/in"))
OUT = Path(os.environ.get("EPOSS_OUT", "/eposs/out"))
T0 = time.perf_counter()
TIMES = {}


class phase:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *exc):
        TIMES[self.name] = round(time.perf_counter() - self.t, 4)


def find(name):
    """The input file `name`, in whichever predecessor dir holds it."""
    hits = sorted(IN.glob(f"*/{name}"))
    if not hits:
        raise SystemExit(f"input {name} not found under {IN}")
    if len(hits) > 1:
        raise SystemExit(f"input {name} found in several inputs: {hits}")
    return hits[0]


def load(name, mmap=False):
    return np.load(find(name), mmap_mode="r" if mmap else None)


def save(name, arr):
    np.save(OUT / name, arr)


def done(**info):
    import resource
    info.update(threads=int(THREADS), times=TIMES, total_s=round(time.perf_counter() - T0, 4),
                maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    (OUT / "info.json").write_text(json.dumps(info) + "\n")
    print(json.dumps(info))


# --- data ---------------------------------------------------------------------

def cmd_ingest(a):
    import pyarrow.parquet as pq

    with phase("read"):
        if a.dataset.startswith("synthetic:"):
            n = int(a.dataset.split(":", 1)[1])
            rng = np.random.default_rng(0)
            X = rng.standard_normal((n, N_LOW + N_HIGH), dtype=np.float32)
            logit = X[:, N_LOW:].sum(1) * 0.5 + 0.3 * X[:, 0] * X[:, 1]
            y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.uint8)
            digest = None
        else:
            if a.dataset.startswith("s3://"):
                import boto3
                bucket, key = a.dataset[5:].split("/", 1)
                local = Path("/tmp/dataset.parquet")
                boto3.client("s3").download_file(bucket, key, str(local))
            else:
                local = Path(a.dataset)
            digest = hashlib.sha256(local.read_bytes()).hexdigest()
            if a.sha256 and digest != a.sha256:
                raise SystemExit(f"dataset sha256 {digest} != expected {a.sha256}")
            t = pq.read_table(local)
            cols = t.column_names
            if len(cols) != 1 + N_LOW + N_HIGH or cols[0] != "label":
                raise SystemExit(f"unexpected schema: {cols}")
            y = t.column(0).to_numpy().astype(np.uint8)
            X = np.column_stack([t.column(i).to_numpy() for i in range(1, len(cols))]
                                ).astype(np.float32)
    with phase("validate"):
        if not np.isfinite(X).all() or not set(np.unique(y)) <= {0, 1}:
            raise SystemExit("dataset has non-finite features or non-binary labels")
    with phase("write"):
        save("X.npy", X)
        save("y.npy", y)
    done(rows=len(y), positives=float(y.mean()), sha256=digest)


def cmd_split(a):
    from sklearn.model_selection import train_test_split

    with phase("read"):
        X, y = load("X.npy"), load("y.npy")
    with phase("split"):
        idx = np.arange(len(y))
        tr, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=a.seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=a.seed)
    with phase("write"):
        for name, ix in (("train", tr), ("val", va), ("test", te)):
            save(f"split_X_{name}.npy", X[ix])
            save(f"y_{name}.npy", y[ix])
    done(rows={"train": len(tr), "val": len(va), "test": len(te)})


SPLITS = ("train", "val", "test")


def cmd_prep_std(a):
    with phase("read"):
        Xs = {s: load(f"split_X_{s}.npy") for s in SPLITS}
    with phase("fit"):
        mu = Xs["train"].mean(0, dtype=np.float64)
        sd = Xs["train"].std(0, dtype=np.float64)
        sd[sd == 0] = 1
    with phase("transform"):
        for s in SPLITS:
            save(f"std_{s}.npy", ((Xs[s] - mu) / sd).astype(np.float32))
    done(features=Xs["train"].shape[1])


def cmd_prep_fe(a):
    from sklearn.decomposition import PCA

    with phase("read"):
        Xs = {s: load(f"split_X_{s}.npy") for s in SPLITS}
    with phase("fit"):
        pca = PCA(n_components=a.pca, random_state=0).fit(Xs["train"][:, :N_LOW])
    with phase("transform"):
        iu = np.triu_indices(N_HIGH, 1)
        for s in SPLITS:
            hi = Xs[s][:, N_LOW:]
            prod = (hi[:, :, None] * hi[:, None, :])[:, iu[0], iu[1]]
            save(f"fe_{s}.npy", np.hstack([prod, pca.transform(Xs[s][:, :N_LOW])]
                                          ).astype(np.float32))
    done(features=len(iu[0]) + a.pca)


def cmd_assemble(a):
    with phase("assemble"):
        for s in SPLITS:
            save(f"X_{s}.npy", np.hstack([load(f"std_{s}.npy"), load(f"fe_{s}.npy")]))
    with phase("labels"):
        for s in SPLITS:
            save(f"y_{s}.npy", load(f"y_{s}.npy"))
    done(features=int(np.load(OUT / "X_train.npy", mmap_mode="r").shape[1]))


# --- models -------------------------------------------------------------------

def make_model(family, p, threads, seed):
    if family == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **p)
    if family == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", n_jobs=threads, random_state=seed,
                             eval_metric="logloss", **p)
    if family == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_jobs=threads, random_state=seed, **p)
    if family == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(early_stopping=True, random_state=seed, **p)
    raise ValueError(family)


def suggest(trial, family, shard):
    """Search spaces; the two shards of a family split it on a structural
    hyperparameter, as two workers of a sharded HPO service would."""
    if family == "hgb":
        p = {"max_iter": trial.suggest_int("max_iter", 50, 300),
             "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
             "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10, log=True)}
        if shard == 0:
            p["max_depth"] = trial.suggest_int("max_depth", 3, 6)
        else:
            p["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 31, 255, log=True)
        return p
    if family == "xgb":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", *((3, 6) if shard == 0 else (7, 10))),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0)}
    if family == "rf":
        p = {"n_estimators": trial.suggest_int("n_estimators", 50, 200),
             "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
             "max_samples": trial.suggest_float("max_samples", 0.3, 0.8)}
        if shard == 0:
            p.update(max_features="sqrt", max_depth=trial.suggest_int("max_depth", 6, 14))
        else:
            p.update(max_features=trial.suggest_float("max_features", 0.2, 0.4),
                     max_depth=trial.suggest_int("max_depth", 10, 18))
        return p
    if family == "mlp":
        w = trial.suggest_int("width", 32, 256, log=True)
        layers = (w,) if shard == 0 else (w, max(16, w // 2))
        return {"hidden_layer_sizes": layers,
                "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2,
                                                          log=True),
                "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024]),
                "max_iter": 30}
    raise ValueError(family)


def cmd_train(a):
    import optuna
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    threads = int(THREADS)
    with phase("read"):
        X, y = load("X_train.npy", mmap=True), load("y_train.npy")
        # Fixed CV subsample (same for every task and run): the work per trial
        # depends on the hyperparameters only.
        rows = np.sort(np.random.default_rng(0).choice(len(y), min(a.cv_rows, len(y)),
                                                       replace=False))
        X, y = np.ascontiguousarray(X[rows]), y[rows]
    folds = list(StratifiedKFold(a.folds, shuffle=True, random_state=0).split(X, y))
    trials = []

    def objective(trial):
        t = time.perf_counter()
        p = suggest(trial, a.family, a.shard)
        scores = []
        for tr, te in folds:
            m = make_model(a.family, p, threads, a.hpo_seed).fit(X[tr], y[tr])
            scores.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        trials.append({"n": trial.number, "s": round(time.perf_counter() - t, 4),
                       "auc": float(np.mean(scores))})
        return float(np.mean(scores))

    with phase("hpo"):
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=a.hpo_seed))
        study.optimize(objective, n_trials=a.n_trials)
    result = {"family": a.family, "shard": a.shard, "n_trials": a.n_trials,
              "hpo_seed": a.hpo_seed, "cv_rows": len(y), "best_auc": study.best_value,
              "best_params": study.best_params,
              "params": suggest(optuna.trial.FixedTrial(study.best_params), a.family, a.shard),
              "trials": trials}
    (OUT / f"result_{a.family}_{a.shard}.json").write_text(json.dumps(result) + "\n")
    done(**{k: v for k, v in result.items() if k not in ("params", "best_params")})


def cmd_select(a):
    with phase("select"):
        results = [json.loads(p.read_text()) for p in sorted(IN.glob("*/result_*.json"))]
        if not results:
            raise SystemExit("no training results among the inputs")
        best = max(results, key=lambda r: r["best_auc"])
        (OUT / "best.json").write_text(json.dumps(best) + "\n")
    done(candidates=len(results), best_family=best["family"], best_shard=best["shard"],
         best_auc=best["best_auc"])


def cmd_refit(a):
    from sklearn.metrics import roc_auc_score

    with phase("read"):
        best = json.loads(find("best.json").read_text())
        Xtr, ytr = load("X_train.npy", mmap=True), load("y_train.npy")
        Xva, yva = load("X_val.npy", mmap=True), load("y_val.npy")
        rows = np.sort(np.random.default_rng(1).choice(len(ytr), min(a.rows, len(ytr)),
                                                       replace=False))
        X, y = np.ascontiguousarray(Xtr[rows]), ytr[rows]
    threads = 1 if best["family"] == "mlp" else int(THREADS)
    with phase("fit"), threadpool_limits(threads):
        m = make_model(best["family"], best["params"], threads, best["hpo_seed"]).fit(X, y)
    with phase("validate"):
        auc = float(roc_auc_score(yva, m.predict_proba(np.asarray(Xva))[:, 1]))
    with phase("write"):
        with open(OUT / "model.pkl", "wb") as f:
            pickle.dump({"family": best["family"], "model": m}, f)
    done(family=best["family"], rows=len(y), val_auc=auc)


def cmd_infer(a):
    with phase("read"):
        with open(find("model.pkl"), "rb") as f:
            m = pickle.load(f)["model"]
        X, y = load("X_test.npy", mmap=True), load("y_test.npy")
    with phase("predict"):
        # Scoring set: the test rows replicated to rows_total, partition `part`.
        lo = a.rows_total * a.part // a.parts
        hi = a.rows_total * (a.part + 1) // a.parts
        idx = np.arange(lo, hi) % len(y)
        preds = np.empty(len(idx), np.float32)
        for s in range(0, len(idx), 200_000):
            preds[s:s + 200_000] = m.predict_proba(np.asarray(X[idx[s:s + 200_000]]))[:, 1]
    with phase("write"):
        save(f"pred_{a.part}.npy", preds.astype(np.float16))
        stats = {"part": a.part, "rows": int(len(idx)), "positives_pred": int((preds > 0.5).sum()),
                 "positives_true": int(y[idx].sum()), "tp": int(((preds > 0.5) & (y[idx] == 1)).sum())}
        (OUT / f"stats_{a.part}.json").write_text(json.dumps(stats) + "\n")
    done(**stats)


def cmd_report(a):
    with phase("report"):
        parts = [json.loads(p.read_text()) for p in sorted(IN.glob("*/stats_*.json"))]
        rows = sum(p["rows"] for p in parts)
        tp = sum(p["tp"] for p in parts)
        pp = sum(p["positives_pred"] for p in parts)
        pt = sum(p["positives_true"] for p in parts)
        rep = {"parts": len(parts), "rows": rows, "precision": tp / max(pp, 1),
               "recall": tp / max(pt, 1)}
        (OUT / "report.json").write_text(json.dumps(rep) + "\n")
    done(**rep)


def main():
    ap = argparse.ArgumentParser(prog="mltask")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--dataset", required=True)
    p.add_argument("--sha256")
    p = sub.add_parser("split")
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("prep_std")
    p = sub.add_parser("prep_fe")
    p.add_argument("--pca", type=int, default=10)
    sub.add_parser("assemble")
    p = sub.add_parser("train")
    p.add_argument("--family", required=True, choices=["hgb", "xgb", "rf", "mlp"])
    p.add_argument("--shard", type=int, required=True, choices=[0, 1])
    p.add_argument("--n-trials", type=int, required=True)
    p.add_argument("--hpo-seed", type=int, required=True)
    p.add_argument("--cv-rows", type=int, default=100_000)
    p.add_argument("--folds", type=int, default=3)
    sub.add_parser("select")
    p = sub.add_parser("refit")
    p.add_argument("--rows", type=int, default=400_000)
    p = sub.add_parser("infer")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--rows-total", type=int, default=4_000_000)
    sub.add_parser("report")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
