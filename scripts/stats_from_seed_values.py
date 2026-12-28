"""Recompute the confidence intervals and statistical tests reported in the paper.

Inputs are the ten-seed summary values from the results report (mean and SD over
seeds 42-51) and the per-seed MLP->RF / MLP->XGBoost values (Table A2).
95% CI across seeds: mean +/- t(0.975, df=9) * SD / sqrt(10), lower bound truncated at 0.
"""
import numpy as np
from scipy import stats

N = 10
T = stats.t.ppf(0.975, N - 1)


def ci(mean, sd, n=N):
    h = T * sd / np.sqrt(n)
    return max(0.0, mean - h), mean + h


summary = {
    "K1 P2, feature-space PGD L_inf=0.05": (69.6, 2.5),
    "K1 P2, host actions eps=0.2": (6.5, 1.5),
    "K1 P2, host actions eps=2.0": (22.5, 2.6),
    "K1 conditional transfer, eps=1.0 (pooled)": (63.6, 3.4),
    "K2 conditional transfer, eps=1.0 (pooled)": (8.7, 2.8),
    "Coverage K1": (98.5, 0.3),
    "Coverage K2": (35.7, 4.4),
}
print(f"t(0.975, {N-1}) = {T:.3f}")
for name, (m, s) in summary.items():
    lo, hi = ci(m, s)
    print(f"{name}: {m} (95% CI {lo:.1f}-{hi:.1f})")

print("\nFig. 2 error bars (pooled conditional transfer):")
for label, means, sds in [("K1", [66.1, 63.4, 63.6, 62.8], [8.5, 6.4, 3.4, 4.1]),
                          ("K2", [6.5, 7.4, 8.7, 12.7], [3.7, 3.4, 2.8, 3.6])]:
    for eps, m, s in zip([0.2, 0.5, 1.0, 2.0], means, sds):
        lo, hi = ci(m, s)
        print(f"  {label} eps={eps}: {m} ({lo:.1f}-{hi:.1f})")

print("\nTable XII: MLP surrogate, RF vs XGBoost targets, K1 P2 per seed (42..51, Table A2)")
per_seed = {
    0.2: ([12.9, 4.5, 5.3, 9.4, 12.0, 6.6, 7.7, 12.1, 7.5, 10.2],
          [0.8, 4.8, 6.3, 4.2, 4.3, 2.3, 2.0, 2.9, 5.0, 5.4]),
    1.0: ([36.5, 32.2, 27.3, 37.1, 35.8, 31.9, 31.8, 38.4, 33.3, 35.9],
          [8.4, 16.8, 7.7, 12.9, 11.0, 2.3, 11.2, 11.9, 8.1, 5.9]),
    2.0: ([39.3, 37.5, 36.3, 39.3, 38.4, 32.4, 32.9, 39.6, 36.4, 41.1],
          [9.0, 23.6, 9.7, 17.0, 20.8, 2.3, 8.7, 11.0, 8.4, 6.2]),
}
for eps, (rf, xgb) in per_seed.items():
    rf, xgb = np.array(rf), np.array(xgb)
    d = rf - xgb
    tt = stats.ttest_rel(rf, xgb)
    w = stats.wilcoxon(rf, xgb)
    h = T * d.std(ddof=1) / np.sqrt(N)
    print(f"  eps={eps}: RF>XGB in {int((d > 0).sum())}/10 seeds, mean diff {d.mean():.1f} "
          f"(95% CI {d.mean()-h:.1f} to {d.mean()+h:.1f}), t={tt.statistic:.2f}, p={tt.pvalue:.2g}, "
          f"Wilcoxon p={w.pvalue:.3f}")

print("\nTable XIII implied |A_t ∩ A_s| (assumes 4 targets x 3 surrogates x 10 seeds x 120 flows = 14,400):")
cov = {"UNSW->UNSW": 99.4, "UNSW->CIC": 21.5, "UNSW->ToN": 28.1, "CIC->UNSW": 13.1, "CIC->CIC": 98.7,
       "CIC->ToN": 32.7, "ToN->UNSW": 70.2, "ToN->CIC": 48.1, "ToN->ToN": 98.1}
for k, v in cov.items():
    print(f"  {k}: {v}% -> about {round(v/100*14400):,}")

print("\nSection VI-C: mean P2 over the four targets at eps=2.0 (Table A1 rows)")
for sur, vals in {"MLP": [11.7, 37.3, 48.6, 11.7], "1D-CNN": [7.2, 18.8, 15.4, 26.4],
                  "Ensemble": [10.9, 30.4, 32.5, 18.9]}.items():
    print(f"  {sur}: {np.mean(vals):.1f}")
