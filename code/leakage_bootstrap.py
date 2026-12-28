"""Duplicate-flow leakage check and two-level bootstrap for the transferability study.

Runs on existing outputs only: no retraining and no new attacks.

What it does, for each seed and each attack method:
  1. Rebuilds each dataset's train/val/test split exactly as in common.load_dataset,
     and checks it against the test set saved in models/seedN/<ds>_tree_data.npz.
  2. Finds test flows whose 38-feature vector is identical to a training flow
     (exact duplicates, the leakage form that is possible to check without host IDs).
  3. Rebuilds the attacked flow sets E[(target dataset, target)] exactly as
     attack_sweep.py does (same RNG, same order), and checks them against the
     unchanged (server-side) features stored in adversarial_raw.npz.
  4. Recomputes the paper's metrics (P2, surrogate success, pooled conditional
     transfer, coverage, white-box P2) on all attacked flows and on attacked flows
     that are NOT duplicates of a training flow of the target dataset.
  5. Recomputes clean F1 / recall / FPR on the full and the de-duplicated test set.
  6. Two-level bootstrap (resample seeds, then flows within each seed) for the
     headline metrics.

Usage (from the pilot folder, same environment as the other scripts):
    python leakage_bootstrap.py                      # seeds 42-51, all methods, B=2000
    python leakage_bootstrap.py --seeds 42-46 --B 1000
Outputs go to results/leakage_bootstrap/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import BASE, DATASETS, N_FLOWS, get_features, make_split

TARGETS = ["xgb", "rf", "mlp", "cnn", "ae"]          # order used by attack_sweep.py
SUPERVISED = ["xgb", "rf", "mlp", "cnn"]
METHODS = ["action_eps0.2", "action_eps0.5", "action_eps1.0", "action_eps2.0",
           "pgd_linf0.05", "pgd_linf0.1", "pgd_linf0.2", "pgd_unconstrained"]
# Features that Phi changes; every other feature must be identical after a host-action attack.
CLIENT_MUTABLE = {
    "IN_BYTES", "IN_PKTS", "FLOW_DURATION_MILLISECONDS", "DURATION_IN",
    "SRC_TO_DST_AVG_THROUGHPUT", "SRC_TO_DST_SECOND_BYTES",
    "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SHORTEST_FLOW_PKT", "LONGEST_FLOW_PKT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES",
}


def parse_seeds(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def row_hash(df: pd.DataFrame, feats):
    return pd.util.hash_pandas_object(df[feats].astype(np.float64), index=False).to_numpy()


def clean_metrics(y, p):
    pred = p >= 0.5
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"f1": f1, "recall": rec, "fpr": fp / max(fp + tn, 1), "n": int(len(y)), "n_attack": int((y == 1).sum())}


def seed_inputs(seed: int):
    """Split, duplicates, detection scores and attacked-flow sets for one seed."""
    samples = BASE / "data" / "samples" / f"seed{seed}"
    models = BASE / "models" / f"seed{seed}"
    rng = np.random.default_rng(seed)
    out, checks = {}, {}
    for ds in DATASETS:
        df = pd.read_parquet(samples / f"{ds}_sample.parquet")
        feats = get_features(df)
        train, val, test = make_split(df, seed=seed)
        td = np.load(models / f"{ds}_tree_data.npz", allow_pickle=True)
        nd = np.load(models / f"{ds}_nn_data.npz", allow_pickle=True)
        test_raw = test[feats].to_numpy(dtype=np.float32)
        split_ok = (list(map(str, td["feats"])) == feats and td["test_raw"].shape == test_raw.shape
                    and np.array_equal(td["test_raw"], test_raw) and np.array_equal(td["yte"], test["Label"].to_numpy()))
        checks[f"split_matches_saved_test|{ds}"] = bool(split_ok)
        h_train = set(row_hash(train, feats).tolist())
        dup = np.isin(row_hash(test, feats), list(h_train))
        out[ds] = {
            "feats": feats, "test_raw64": test[feats].to_numpy(dtype=np.float64),
            "yte": test["Label"].to_numpy(dtype=int), "dup": dup,
            "p": {"xgb": td["p_xgb"].astype(np.float64), "rf": td["p_rf"].astype(np.float64),
                  "mlp": nd["p_mlp"].astype(np.float64), "cnn": nd["p_cnn"].astype(np.float64)},
            "ae_err": nd["ae_err"].astype(np.float64), "ae_thr": float(nd["ae_thr"][0]),
        }
    E = {}
    for b in DATASETS:                      # same loop order and RNG calls as attack_sweep.py
        d = out[b]
        mal = d["yte"] == 1
        det = {t: d["p"][t] >= 0.5 for t in SUPERVISED}
        det["ae"] = d["ae_err"] > d["ae_thr"]
        for t in TARGETS:
            idx = np.where(mal & det[t])[0]
            if len(idx) > N_FLOWS:
                idx = rng.choice(idx, size=N_FLOWS, replace=False)
            E[(b, t)] = np.sort(idx)
    return out, E, checks


def load_records(seed, method):
    p = BASE / "results" / f"seed{seed}" / "attacks" / method / "records_rates.json"
    with open(p) as f:
        return json.load(f)


def check_E_against_adversarial(seed, data, E, method="action_eps1.0"):
    """For host actions, non-client features of each attacked flow must be unchanged."""
    p = BASE / "results" / f"seed{seed}" / "attacks" / method / "adversarial_raw.npz"
    if not p.exists():
        return None
    adv = np.load(p, allow_pickle=True)
    n_ok = n_all = 0
    for key in adv.files:
        if key.startswith(("sdet|", "valid|")):
            continue
        b, t, s, a = key.split("|")
        feats = data[b]["feats"]
        keep = [i for i, f in enumerate(feats) if f not in CLIENT_MUTABLE]
        orig = data[b]["test_raw64"][E[(b, t)]][:, keep]
        new = np.asarray(adv[key], dtype=np.float64)[:, keep]
        n_all += 1
        n_ok += int(orig.shape == new.shape and np.allclose(orig, new, rtol=1e-5, atol=1e-6))
    return {"records_checked": n_all, "records_matching": n_ok}


def record_arrays(records, data, E):
    """Per supervised record: boolean masks and the dup flag of each attacked flow."""
    rows = []
    for r in records:
        if r["target"] not in SUPERVISED:
            continue
        b, t = r["target_dataset"], r["target"]
        idx = E[(b, t)]
        if len(idx) != r["n_flows"]:
            raise RuntimeError(f"attacked-flow set size mismatch for {r['key']}: {len(idx)} vs {r['n_flows']}")
        rows.append({
            "b": b, "t": t, "s": r["surrogate"], "a": r["surrogate_dataset"],
            "k": "K1" if b == r["surrogate_dataset"] else "K2",
            "sdet": np.array(r["sdet_mask"], bool), "valid": np.array(r["valid_mask"], bool),
            "evad": np.array(r["target_evaded_mask"], bool), "dup": data[b]["dup"][idx],
            "cond_evaded": r["cond_evaded"], "cond_denom": r["cond_denom"],
        })
    return rows


def seed_metrics(rows, keep=None, w=None):
    """Paper metrics for one seed. keep: per-row flow filter; w: per-row flow weights (bootstrap)."""
    acc = {}
    for i, r in enumerate(rows):
        m = np.ones_like(r["sdet"], dtype=float)
        if keep is not None:
            m = m * keep[i]
        if w is not None:
            m = m * w[i]
        s, v, e = r["sdet"], r["valid"], r["evad"]
        ns = (m * s).sum(); n = m.sum()
        num_p2 = (m * (s & v & e)).sum(); den_c = (m * (s & v)).sum()
        key = r["k"]
        d = acc.setdefault(key, {"p2": [], "ss": [], "cov": [], "ce": 0.0, "cd": 0.0, "wb": []})
        d["p2"].append(num_p2 / ns if ns > 0 else np.nan)
        d["ss"].append(den_c / ns if ns > 0 else np.nan)
        d["cov"].append(ns / n if n > 0 else np.nan)
        d["ce"] += num_p2; d["cd"] += den_c
        if key == "K1" and r["s"] == r["t"]:
            d["wb"].append(num_p2 / ns if ns > 0 else np.nan)
    out = {}
    for key, d in acc.items():
        out[f"{key}_P2"] = 100 * np.nanmean(d["p2"])
        out[f"{key}_surrogate_success"] = 100 * np.nanmean(d["ss"])
        out[f"{key}_conditional_pooled"] = 100 * d["ce"] / d["cd"] if d["cd"] > 0 else np.nan
        out[f"{key}_coverage"] = 100 * np.nanmean(d["cov"])
        if key == "K1":
            out["K1_whitebox_P2"] = 100 * np.nanmean(d["wb"])
    return out


def pair_p2(rows, s, t, keep=None, w=None):
    vals = []
    for i, r in enumerate(rows):
        if r["k"] != "K1" or r["s"] != s or r["t"] != t:
            continue
        m = np.ones_like(r["sdet"], dtype=float)
        if keep is not None: m = m * keep[i]
        if w is not None: m = m * w[i]
        ns = (m * r["sdet"]).sum()
        vals.append((m * (r["sdet"] & r["valid"] & r["evad"])).sum() / ns if ns > 0 else np.nan)
    return 100 * np.nanmean(vals)


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def seed_metrics_boot(rows, W, with_diff):
    """Vectorised seed_metrics over B flow resamples. W[(b, t)] is a (B, n) weight matrix."""
    acc, pairs = {}, {}
    for r in rows:
        w = W[(r["b"], r["t"])]
        s, v, e = r["sdet"].astype(float), (r["sdet"] & r["valid"]).astype(float), (r["sdet"] & r["valid"] & r["evad"]).astype(float)
        ns, den_c, num = w @ s, w @ v, w @ e
        n = w.sum(axis=1)
        d = acc.setdefault(r["k"], {"p2": [], "ss": [], "cov": [], "ce": 0.0, "cd": 0.0, "wb": []})
        p2 = _ratio(num, ns)
        d["p2"].append(p2); d["ss"].append(_ratio(den_c, ns)); d["cov"].append(_ratio(ns, n))
        d["ce"] = d["ce"] + num; d["cd"] = d["cd"] + den_c
        if r["k"] == "K1" and r["s"] == r["t"]:
            d["wb"].append(p2)
        if r["k"] == "K1":
            pairs.setdefault((r["s"], r["t"]), []).append(p2)
    out = {}
    for key, d in acc.items():
        out[f"{key}_P2"] = 100 * np.nanmean(np.stack(d["p2"]), axis=0)
        out[f"{key}_surrogate_success"] = 100 * np.nanmean(np.stack(d["ss"]), axis=0)
        out[f"{key}_conditional_pooled"] = 100 * _ratio(d["ce"], d["cd"])
        out[f"{key}_coverage"] = 100 * np.nanmean(np.stack(d["cov"]), axis=0)
        if key == "K1":
            out["K1_whitebox_P2"] = 100 * np.nanmean(np.stack(d["wb"]), axis=0)
    if with_diff:
        for s in ["mlp", "cnn"]:
            out[f"K1_P2_diff_RF_minus_XGB|{s}"] = (100 * np.nanmean(np.stack(pairs[(s, "rf")]), axis=0)
                                                   - 100 * np.nanmean(np.stack(pairs[(s, "xgb")]), axis=0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42-51")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    seeds, methods = parse_seeds(args.seeds), args.methods.split(",")
    out_dir = BASE / "results" / "leakage_bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)

    checks, dup_rows, clean_rows, attack_rows = {}, [], [], []
    rows_by = {}                                          # (method, seed) -> rows
    for seed in seeds:
        data, E, ch = seed_inputs(seed)
        checks.update({f"seed{seed}|{k}": v for k, v in ch.items()})
        checks[f"seed{seed}|E_vs_adversarial_raw"] = check_E_against_adversarial(seed, data, E)
        for ds in DATASETS:
            d = data[ds]
            dup_rows.append({"seed": seed, "dataset": ds, "n_test": len(d["dup"]),
                             "dup_share_all": 100 * d["dup"].mean(),
                             "dup_share_benign": 100 * d["dup"][d["yte"] == 0].mean(),
                             "dup_share_attack": 100 * d["dup"][d["yte"] == 1].mean(),
                             **{f"dup_share_attacked_{t}": 100 * d["dup"][E[(ds, t)]].mean() for t in SUPERVISED}})
            for t in SUPERVISED:
                for subset, mask in [("full", np.ones_like(d["dup"])), ("dedup", ~d["dup"])]:
                    clean_rows.append({"seed": seed, "dataset": ds, "model": t, "test_set": subset,
                                       **clean_metrics(d["yte"][mask], d["p"][t][mask])})
        for method in methods:
            rows = record_arrays(load_records(seed, method), data, E)
            rows_by[(method, seed)] = rows
            # consistency with the stored counts
            bad = sum(int((r["sdet"] & r["valid"] & r["evad"]).sum() != r["cond_evaded"]) for r in rows)
            checks[f"seed{seed}|{method}|mask_count_mismatches"] = bad
            keep = [~r["dup"] for r in rows]
            for subset, kp in [("full", None), ("dedup", keep)]:
                for metric, val in seed_metrics(rows, keep=kp).items():
                    attack_rows.append({"seed": seed, "method": method, "test_set": subset, "metric": metric, "value": val})
                if method.startswith("action"):
                    for s in ["mlp", "cnn"]:
                        diff = pair_p2(rows, s, "rf", kp) - pair_p2(rows, s, "xgb", kp)
                        attack_rows.append({"seed": seed, "method": method, "test_set": subset,
                                            "metric": f"K1_P2_diff_RF_minus_XGB|{s}", "value": diff})
        print(f"seed {seed}: done", flush=True)

    dups = pd.DataFrame(dup_rows); dups.to_csv(out_dir / "duplicates_per_seed.csv", index=False)
    clean = pd.DataFrame(clean_rows); clean.to_csv(out_dir / "clean_full_vs_dedup_per_seed.csv", index=False)
    att = pd.DataFrame(attack_rows); att.to_csv(out_dir / "attack_full_vs_dedup_per_seed.csv", index=False)

    att_sum = att.groupby(["method", "metric", "test_set"]).value.agg(["mean", "std", "count"]).reset_index()
    att_sum.to_csv(out_dir / "attack_full_vs_dedup_summary.csv", index=False)
    clean_sum = (clean.groupby(["dataset", "model", "test_set"])[["f1", "recall", "fpr", "n"]]
                 .agg(["mean", "std"]).reset_index())
    clean_sum.columns = ["_".join(c).strip("_") for c in clean_sum.columns]
    clean_sum.to_csv(out_dir / "clean_full_vs_dedup_summary.csv", index=False)
    dup_sum = dups.drop(columns="seed").groupby("dataset").agg(["mean", "std"]).reset_index()
    dup_sum.columns = ["_".join(c).strip("_") for c in dup_sum.columns]
    dup_sum.to_csv(out_dir / "duplicates_summary.csv", index=False)

    # ---- two-level bootstrap: seeds, then flows within each (seed, target dataset, target)
    rng = np.random.default_rng(20261228)
    B = args.B
    boot_rows = []
    for method in methods:
        per_seed = []                                    # list over seeds of dict metric -> array(B)
        for seed in seeds:
            rows = rows_by[(method, seed)]
            W = {}
            for r in rows:
                g = (r["b"], r["t"])
                if g not in W:
                    n = len(r["sdet"])
                    W[g] = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)  # (B, n)
            per_seed.append(seed_metrics_boot(rows, W, method.startswith("action")))
        for metric in per_seed[0]:
            M = np.stack([ps[metric] for ps in per_seed], axis=1)          # (B, n_seeds)
            pick = rng.integers(0, len(seeds), size=(B, len(seeds)))
            stat = np.nanmean(np.take_along_axis(M, pick, axis=1), axis=1)
            point = att_sum.query("method == @method and metric == @metric and test_set == 'full'")["mean"]
            boot_rows.append({"method": method, "metric": metric,
                              "point_mean_over_seeds": float(point.iloc[0]) if len(point) else np.nan,
                              "boot_ci_low": float(np.nanpercentile(stat, 2.5)),
                              "boot_ci_high": float(np.nanpercentile(stat, 97.5)), "B": B,
                              "n_seeds": len(seeds)})
        print(f"bootstrap {method}: done", flush=True)
    pd.DataFrame(boot_rows).to_csv(out_dir / "bootstrap_two_level_ci.csv", index=False)

    with open(out_dir / "checks.json", "w") as f:
        json.dump(checks, f, indent=2, default=str)
    bad_split = [k for k, v in checks.items() if "split_matches" in k and not v]
    bad_E = [k for k, v in checks.items() if "E_vs_adversarial" in k and v and v["records_matching"] != v["records_checked"]]
    bad_cnt = [k for k, v in checks.items() if "mask_count" in k and v]
    print("\nCHECKS: split mismatches:", bad_split or "none",
          "| attacked-set mismatches:", bad_E or "none", "| mask count mismatches:", bad_cnt or "none")
    print("outputs in", out_dir)


if __name__ == "__main__":
    main()
