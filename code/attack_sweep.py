"""Run the reduced pilot attack sweep for one seed.

Methods:
  - action-space CPGD at epsilon = 0.2, 0.5, 1.0, 2.0
  - feature-space PGD with L_inf budgets 0.05, 0.1, 0.2
  - unconstrained feature-space PGD (box [0,1]) baseline

For each (target dataset, target, surrogate, surrogate dataset) we save
per-flow masks so that later analysis can report:
  * P1/P2 target evasion,
  * surrogate white-box success,
  * transfer conditional on surrogate success.

Run with:  PILOT_SEED=42 python attack_sweep.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DATASETS, MODELS, RESULTS, N_FLOWS, SEED, load_dataset

# Importing attack_action also imports torch; xgboost is never imported here.
from attack_action import (
    load_nn_models,
    surrogate_logits,
    craft_action,
    craft_pgd_bounded,
    target_evasion_nn,
    scale_np,
)
from nn_utils import DEVICE

SURROGATES = ["mlp", "cnn", "ensemble"]
TARGETS = ["xgb", "rf", "mlp", "cnn", "ae"]

METHODS = [
    {"name": "action_eps0.2", "kind": "action", "eps": 0.2},
    {"name": "action_eps0.5", "kind": "action", "eps": 0.5},
    {"name": "action_eps1.0", "kind": "action", "eps": 1.0},
    {"name": "action_eps2.0", "kind": "action", "eps": 2.0},
    {"name": "pgd_linf0.05", "kind": "pgd", "eps": 0.05},
    {"name": "pgd_linf0.1", "kind": "pgd", "eps": 0.1},
    {"name": "pgd_linf0.2", "kind": "pgd", "eps": 0.2},
    {"name": "pgd_unconstrained", "kind": "pgd", "eps": None},
]


def evaluate_target(target, models, scaler, raw_adv, ae_thr):
    return target_evasion_nn(target, models, scaler, raw_adv, ae_thr)


def main():
    rng = np.random.default_rng(SEED)
    data = {}
    models = {}
    for ds in DATASETS:
        train, val, test, scaler, feats = load_dataset(ds)
        td = np.load(MODELS / f"{ds}_tree_data.npz", allow_pickle=True)
        nd = np.load(MODELS / f"{ds}_nn_data.npz", allow_pickle=True)
        raw = test[feats].to_numpy(dtype=np.float64)
        yte = test["Label"].to_numpy(dtype=int)
        assert len(raw) == len(nd["yte"]) == len(td["yte"])
        models[ds] = load_nn_models(ds, len(feats))
        data[ds] = {
            "raw": raw,
            "yte": yte,
            "p_xgb": td["p_xgb"].astype(np.float64),
            "p_rf": td["p_rf"].astype(np.float64),
            "p_mlp": nd["p_mlp"].astype(np.float64),
            "p_cnn": nd["p_cnn"].astype(np.float64),
            "ae_err": nd["ae_err"].astype(np.float64),
            "ae_thr": float(nd["ae_thr"][0]),
            "scaler": scaler,
            "feats": feats,
        }
    print(f"seed {SEED}: loaded data/models", flush=True)

    E = {}
    for b in DATASETS:
        d = data[b]
        mal = d["yte"] == 1
        detected = {
            "xgb": d["p_xgb"] >= 0.5,
            "rf": d["p_rf"] >= 0.5,
            "mlp": d["p_mlp"] >= 0.5,
            "cnn": d["p_cnn"] >= 0.5,
            "ae": d["ae_err"] > d["ae_thr"],
        }
        for t in TARGETS:
            idx = np.where(mal & detected[t])[0]
            if len(idx) > N_FLOWS:
                idx = rng.choice(idx, size=N_FLOWS, replace=False)
            idx = np.sort(idx)
            E[(b, t)] = idx
            print(f"  E[{b},{t}] = {len(idx)} flows", flush=True)

    base_out = RESULTS / "attacks"
    base_out.mkdir(parents=True, exist_ok=True)

    for cfg in METHODS:
        name = cfg["name"]
        kind = cfg["kind"]
        eps = cfg["eps"]
        outdir = base_out / name
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {name} (kind={kind}, eps={eps}) ===", flush=True)

        records = []
        raw_store = {}
        t0 = time.time()
        run_count = 0
        total_runs = len(DATASETS) * len(TARGETS) * len(SURROGATES) * len(DATASETS)

        for b in DATASETS:
            for t in TARGETS:
                idx = E[(b, t)]
                raw_e = data[b]["raw"][idx]
                for s in SURROGATES:
                    for a in DATASETS:
                        run_count += 1
                        key = f"{b}|{t}|{s}|{a}"

                        if kind == "action":
                            raw_adv, a_round, usage = craft_action(
                                s, models[a], data[a]["scaler"], raw_e,
                                eps=eps, iters=100,
                            )
                        else:
                            raw_adv = craft_pgd_bounded(
                                s, models[a], data[a]["scaler"], raw_e,
                                eps=eps, iters=50,
                            )
                            usage = None

                        xa_orig = torch.tensor(
                            scale_np(data[a]["scaler"], raw_e),
                            dtype=torch.float32, device=DEVICE,
                        )
                        xa_adv = torch.tensor(
                            scale_np(data[a]["scaler"], raw_adv),
                            dtype=torch.float32, device=DEVICE,
                        )
                        with torch.no_grad():
                            logits_orig = surrogate_logits(s, models[a], xa_orig).cpu().numpy()
                            logits_adv = surrogate_logits(s, models[a], xa_adv).cpu().numpy()
                        sdet = logits_orig >= 0.0
                        valid = logits_adv < 0.0

                        rec = {
                            "method": name,
                            "kind": kind,
                            "eps": eps,
                            "key": key,
                            "target_dataset": b,
                            "target": t,
                            "surrogate": s,
                            "surrogate_dataset": a,
                            "n_flows": int(len(idx)),
                            "n_surrogate_detected": int(sdet.sum()),
                            "n_valid_surrogate": int(valid.sum()),
                            "sdet_mask": sdet.astype(int).tolist(),
                            "valid_mask": valid.astype(int).tolist(),
                        }
                        if usage is not None:
                            rec["action_usage_median"] = {
                                "bytes": float(np.median(usage[:, 0])),
                                "packets": float(np.median(usage[:, 1:6].sum(axis=1))),
                                "time": float(np.median(usage[:, 6])),
                            }

                        if t in ("mlp", "cnn", "ae"):
                            target_evaded = evaluate_target(
                                t, models[b], data[b]["scaler"], raw_adv, data[b]["ae_thr"]
                            )
                            evaded = target_evaded & valid
                            rec["target_evaded_mask"] = target_evaded.astype(int).tolist()
                            rec["evaded_target_raw"] = int(target_evaded.sum())
                            rec["evaded_p1"] = int(target_evaded.sum())
                            rec["evaded_p2"] = int((target_evaded & sdet).sum())
                            rec["evaded_valid_p1"] = int(evaded.sum())
                            rec["evaded_valid_p2"] = int((evaded & sdet).sum())
                            rec["cond_evaded"] = int((target_evaded & sdet & valid).sum())
                            rec["cond_denom"] = int((sdet & valid).sum())
                        else:
                            raw_store[key] = raw_adv.astype(np.float64)
                            raw_store[f"sdet|{key}"] = sdet.astype(np.uint8)
                            raw_store[f"valid|{key}"] = valid.astype(np.uint8)
                        records.append(rec)

                        if run_count % 30 == 0 or run_count == total_runs:
                            print(
                                f"  [{run_count}/{total_runs}] {key} n={len(idx)} "
                                f"sdet={int(sdet.sum())} valid={int(valid.sum())} "
                                f"elapsed={time.time()-t0:.1f}s",
                                flush=True,
                            )

        with open(outdir / "records_partial.json", "w") as f:
            json.dump(records, f, indent=2)
        np.savez_compressed(outdir / "adversarial_raw.npz", **raw_store)
        print(f"  saved {outdir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
