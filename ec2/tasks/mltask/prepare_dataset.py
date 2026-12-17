"""Make the Track B dataset: a stratified subsample of UCI HIGGS as Parquet.

  podman run --rm -v $PWD/data:/data:z --entrypoint python3 \\
      localhost/eposs-poc/mltask /data/../tasks/mltask/prepare_dataset.py ...

or with any Python that has numpy and pyarrow:

  python prepare_dataset.py data/raw/higgs.zip data/higgs-2m.parquet [--rows 2000000] [--seed 20261130]

Input: the UCI archive (higgs.zip, containing HIGGS.csv.gz) or HIGGS.csv(.gz):
11,000,000 rows of label + 28 features, no header. Output: `rows` rows
drawn without replacement, stratified on the label (the class proportions
of the full set, rounded), in the original row order; float32 features,
uint8 label. Prints the output's sha256, which plans record.
"""
import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

NAMES = ["lepton_pT", "lepton_eta", "lepton_phi", "missing_energy_magnitude",
         "missing_energy_phi", "jet1_pt", "jet1_eta", "jet1_phi", "jet1_btag",
         "jet2_pt", "jet2_eta", "jet2_phi", "jet2_btag", "jet3_pt", "jet3_eta", "jet3_phi",
         "jet3_btag", "jet4_pt", "jet4_eta", "jet4_phi", "jet4_btag",
         "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]


def open_csv(path):
    p = Path(path)
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        inner = next(n for n in z.namelist() if n.upper().startswith("HIGGS.CSV"))
        f = z.open(inner)
        return gzip.GzipFile(fileobj=f) if inner.endswith(".gz") else f
    return gzip.open(p) if p.suffix == ".gz" else open(p, "rb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args()

    cols = ["label"] + NAMES
    table = pacsv.read_csv(
        io.BufferedReader(open_csv(a.src), buffer_size=1 << 24),
        read_options=pacsv.ReadOptions(column_names=cols, block_size=1 << 26),
        convert_options=pacsv.ConvertOptions(column_types={c: pa.float32() for c in cols}))
    y = table.column("label").to_numpy()
    n = len(y)
    rng = np.random.default_rng(a.seed)
    keep = []
    for cls in (0.0, 1.0):
        idx = np.flatnonzero(y == cls)
        k = round(a.rows * len(idx) / n)
        keep.append(rng.choice(idx, k, replace=False))
    keep = np.sort(np.concatenate(keep))
    sub = table.take(pa.array(keep))
    sub = sub.set_column(0, "label", pa.array(sub.column("label").to_numpy().astype(np.uint8)))
    pq.write_table(sub, a.out, compression="zstd")
    digest = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    info = {"source_rows": n, "rows": len(keep), "positives": float(y[keep].mean()),
            "seed": a.seed, "sha256": digest, "bytes": Path(a.out).stat().st_size}
    Path(a.out + ".json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
