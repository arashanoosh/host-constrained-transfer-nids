"""Reproduce the seed-42 numbers quoted in the paper from the seed-42 cell-level file.

Quoted in Section VI-D: counting all attacked flows (P1), cross-dataset evasion was 5.2%
vs 4.3% within a dataset, while restricting to A_t ∩ A_s (P2) gave 1.3%; and the
ensemble->XGBoost cell (surrogate CIC-IDS2018, target UNSW-NB15) reached 6.67%.
Note: this file is from the earlier single-seed run (host actions, eps = 0.2) and includes
autoencoder targets in the pooled totals.
Usage: python verify_seed42.py ../data/action_records_rates_seed42.csv
"""
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../data/action_records_rates_seed42.csv")
a = df[df["unconstrained"].isna()].copy()
a["setting"] = (a.target_dataset == a.surrogate_dataset).map({True: "K1", False: "K2"})
g = a.groupby("setting").agg(n_p1=("n_flows", "sum"), ev_p1=("evaded_p1", "sum"),
                             n_p2=("n_surrogate_detected", "sum"), ev_p2=("evaded_p2", "sum"),
                             coverage=("coverage", "mean"))
g["P1 %"] = (100 * g.ev_p1 / g.n_p1).round(1)
g["P2 %"] = (100 * g.ev_p2 / g.n_p2).round(1)
g["coverage %"] = (100 * g.coverage).round(1)
print(g[["n_p1", "ev_p1", "P1 %", "n_p2", "ev_p2", "P2 %", "coverage %"]])
cell = a[(a.target_dataset == "unsw") & (a.target == "xgb") & (a.surrogate == "ensemble") & (a.surrogate_dataset == "cic")]
print("\nensemble(CIC) -> XGBoost(UNSW) P2:", round(100 * float(cell.p2_rate.iloc[0]), 2), "%")
