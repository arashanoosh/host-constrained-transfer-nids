"""Recompute the main aggregates of the paper (Tables VIII and XIII) from results/sweep_all_records.csv.

Per seed: P2 and surrogate success are averaged over the supervised records of each setting,
conditional transfer is pooled (sum of target evasions / sum of surrogate successes), and
coverage is averaged over records. Then mean and SD over the ten seeds are printed.

Usage:  python verify_from_records.py ../results/sweep_all_records.csv
"""
import sys

import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "../results/sweep_all_records.csv"
df = pd.read_csv(path)
sup = df[df.target.isin(["xgb", "rf", "mlp", "cnn"])].copy()
sup["k"] = np.where(sup.target_dataset == sup.surrogate_dataset, "K1", "K2")


def per_seed(g):
    return pd.Series({
        "P2": 100 * np.nanmean(g.p2_valid),
        "surrogate_success": 100 * np.nanmean(g.surrogate_success_p2),
        "conditional_pooled": 100 * g.cond_evaded.sum() / g.cond_denom.sum(),
        "coverage": 100 * g.coverage.mean(),
    })


res = sup.groupby(["method", "k", "seed"]).apply(per_seed).groupby(["method", "k"]).agg(["mean", "std"])
pd.set_option("display.width", 200)
print(res.round(1).to_string())

wb = sup[(sup.k == "K1") & (sup.surrogate == sup.target)]
print("\nK1 white-box P2 (mean, SD over seeds):")
print((100 * wb.groupby(["method", "seed"]).p2_valid.mean()).groupby("method").agg(["mean", "std"]).round(1).to_string())

cov = sup[sup.method == "action_eps1.0"]
print("\nCoverage by (surrogate data, target data) with exact counts (Table XIII):")
g = cov.groupby(["surrogate_dataset", "target_dataset"])
print(pd.DataFrame({
    "mean": 100 * cov.groupby(["surrogate_dataset", "target_dataset", "seed"]).coverage.mean().groupby(level=[0, 1]).mean(),
    "sd": 100 * cov.groupby(["surrogate_dataset", "target_dataset", "seed"]).coverage.mean().groupby(level=[0, 1]).std(),
    "n_in_At_and_As": g.n_surrogate_detected.sum(),
    "n_At": g.n_flows.sum(),
}).round(1).to_string())
