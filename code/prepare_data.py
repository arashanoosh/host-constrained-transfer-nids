"""Prepare stratified pilot samples from the three NetFlow v2 datasets.

This is a REDUCED pilot: it samples a small stratified subset per dataset so that
preliminary transferability signal can be measured on an 8 GB Apple M1 laptop.
It is NOT the full experimental setup of the paper.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import BASE, SEED, SAMPLES

DATA = BASE / "data"
OUT = SAMPLES
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "unsw": DATA / "NF-UNSW-NB15-V2.parquet",
    "ton": DATA / "NF-ToN-IoT-V2.parquet",
    "cic": DATA / "NF-CSE-CIC-IDS2018-V2.parquet",
}

BATCH_SIZE = 100_000
SAMPLE_PER_BATCH = 3_000
MAX_BENIGN = 45_000
MAX_ATTACK_PER_FAMILY = 3_000
MAX_ATTACK_TOTAL = 20_000


def collect_pool(path: Path, seed: int) -> pd.DataFrame:
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    rng = np.random.default_rng(seed)
    parts = []
    n_batches = 0
    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=cols):
        df = batch.to_pandas()
        if len(df) > SAMPLE_PER_BATCH:
            idx = rng.choice(len(df), size=SAMPLE_PER_BATCH, replace=False)
            idx.sort()
            df = df.iloc[idx]
        parts.append(df)
        n_batches += 1
        if n_batches % 20 == 0:
            print(f"  read {n_batches} batches from {path.name}", flush=True)
    pool = pd.concat(parts, ignore_index=True)
    return pool


def stratified_cap(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    benign = pool[pool["Attack"] == "Benign"]
    attacks = pool[pool["Attack"] != "Benign"]
    if len(benign) > MAX_BENIGN:
        benign = benign.sample(n=MAX_BENIGN, random_state=seed)
    fams = sorted(attacks["Attack"].unique())
    chosen = []
    # take up to per-family cap, then trim to total cap proportionally if needed
    for fam in fams:
        sub = attacks[attacks["Attack"] == fam]
        if len(sub) > MAX_ATTACK_PER_FAMILY:
            sub = sub.sample(n=MAX_ATTACK_PER_FAMILY, random_state=seed)
        chosen.append(sub)
    att = pd.concat(chosen, ignore_index=True) if chosen else attacks.iloc[0:0]
    if len(att) > MAX_ATTACK_TOTAL:
        att = att.sample(n=MAX_ATTACK_TOTAL, random_state=seed)
    out = pd.concat([benign, att], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    summary = {}
    for name, path in FILES.items():
        print(f"=== {name} ===", flush=True)
        pool = collect_pool(path, SEED)
        print(f"  pool rows: {len(pool)}", flush=True)
        sample = stratified_cap(pool, SEED)
        out_path = OUT / f"{name}_sample.parquet"
        sample.to_parquet(out_path, index=False)
        vc = sample["Attack"].value_counts().to_dict()
        summary[name] = {
            "pool_rows": int(len(pool)),
            "sample_rows": int(len(sample)),
            "attack_counts": {str(k): int(v) for k, v in vc.items()},
        }
        print(f"  saved {out_path} rows={len(sample)}", flush=True)
        print("  labels:", vc, flush=True)
    with open(OUT / "sample_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("done")


if __name__ == "__main__":
    main()
