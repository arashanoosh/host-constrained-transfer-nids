"""Evaluate tree targets for every attack-sweep method and add per-flow rates."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from common import DATASETS, MODELS, RESULTS, NetFlowScaler


def load_tree_assets():
    tree_models = {}
    scalers = {}
    for ds in DATASETS:
        tree_models[ds] = {
            "xgb": joblib.load(MODELS / f"{ds}_xgb.joblib"),
            "rf": joblib.load(MODELS / f"{ds}_rf.joblib"),
        }
        td = np.load(MODELS / f"{ds}_tree_data.npz", allow_pickle=True)
        feats = [str(x) for x in td["feats"]]
        scalers[ds] = NetFlowScaler.from_params(
            feats, td["scaler_min"], td["scaler_max"], td["log_mask"]
        )
    return tree_models, scalers


def add_rates(rec):
    n = max(rec["n_flows"], 1)
    ns = rec["n_surrogate_detected"]
    cond_denom = rec.get("cond_denom", 0)
    rec["coverage"] = ns / n
    rec["p1_raw"] = rec["evaded_p1"] / n
    rec["p2_raw"] = (rec["evaded_p2"] / ns) if ns > 0 else float("nan")
    rec["p1_valid"] = rec["evaded_valid_p1"] / n
    rec["p2_valid"] = (rec["evaded_valid_p2"] / ns) if ns > 0 else float("nan")
    rec["surrogate_success_p2"] = (cond_denom / ns) if ns > 0 else float("nan")
    rec["cond_transfer_p2"] = (
        rec["cond_evaded"] / cond_denom if cond_denom > 0 else float("nan")
    )


def main():
    tree_models, scalers = load_tree_assets()
    attacks_root = RESULTS / "attacks"
    method_dirs = sorted([p for p in attacks_root.iterdir() if p.is_dir()])
    if not method_dirs:
        raise SystemExit(f"no method directories under {attacks_root}")

    for outdir in method_dirs:
        with open(outdir / "records_partial.json") as f:
            records = json.load(f)
        adv_path = outdir / "adversarial_raw.npz"
        adv = np.load(adv_path, allow_pickle=True) if adv_path.exists() else {}

        n_tree = 0
        for rec in records:
            if rec["target"] not in ("xgb", "rf"):
                continue
            key = rec["key"]
            raw = adv[key].astype(np.float64)
            raw = np.nan_to_num(raw, nan=0.0, posinf=1e300, neginf=0.0)
            b = rec["target_dataset"]
            X = scalers[b].transform(raw)
            prob = tree_models[b][rec["target"]].predict_proba(X)[:, 1]
            target_evaded = prob < 0.5
            valid = adv[f"valid|{key}"].astype(bool)
            sdet = adv[f"sdet|{key}"].astype(bool)
            evaded = target_evaded & valid
            rec["target_evaded_mask"] = target_evaded.astype(int).tolist()
            rec["evaded_target_raw"] = int(target_evaded.sum())
            rec["evaded_p1"] = int(target_evaded.sum())
            rec["evaded_p2"] = int((target_evaded & sdet).sum())
            rec["evaded_valid_p1"] = int(evaded.sum())
            rec["evaded_valid_p2"] = int((evaded & sdet).sum())
            rec["cond_evaded"] = int((target_evaded & sdet & valid).sum())
            rec["cond_denom"] = int((sdet & valid).sum())
            n_tree += 1

        for rec in records:
            add_rates(rec)
        with open(outdir / "records_rates.json", "w") as f:
            json.dump(records, f, indent=2)
        print(f"{outdir.name}: evaluated {n_tree} tree records, {len(records)} total")


if __name__ == "__main__":
    main()
