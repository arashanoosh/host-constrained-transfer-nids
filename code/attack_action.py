"""Craft pilot adversarial flows with the simplified action-space Phi.

This script evaluates MLP/CNN/AE targets directly and saves the raw adversarial
flows for XGBoost/RF targets (evaluated in eval_trees_action.py to avoid the
torch/xgboost libomp clash on macOS).

Outputs:
  results/action_records_partial.json
  results/action_adversarial_raw.npz
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DATASETS, MODELS, RESULTS, N_FLOWS, ATTACK_ITERS, SEED, load_dataset
from nn_utils import MLP, CNN1D, AutoEncoder, ae_errors, DEVICE
from action_space import ActionPhi

SURROGATES = ["mlp", "cnn", "ensemble"]
TARGETS = ["xgb", "rf", "mlp", "cnn", "ae"]
EPS = 0.2


def load_nn_models(ds, in_dim):
    mlp = MLP(in_dim).to(DEVICE)
    mlp.load_state_dict(torch.load(MODELS / f"{ds}_mlp.pt", map_location=DEVICE))
    mlp.eval()
    cnn = CNN1D(in_dim).to(DEVICE)
    cnn.load_state_dict(torch.load(MODELS / f"{ds}_cnn.pt", map_location=DEVICE))
    cnn.eval()
    ae = AutoEncoder(in_dim).to(DEVICE)
    ae.load_state_dict(torch.load(MODELS / f"{ds}_ae.pt", map_location=DEVICE))
    ae.eval()
    return mlp, cnn, ae


def surrogate_logits(s, models, x):
    mlp, cnn, _ = models
    if s == "mlp":
        return mlp(x)
    if s == "cnn":
        return cnn(x)
    if s == "ensemble":
        return 0.5 * (mlp(x) + cnn(x))
    raise ValueError(s)


def scale_np(scaler, raw):
    return scaler.transform(np.asarray(raw, dtype=np.float64))


def craft_action(surrogate, models, scaler, raw_x, eps=EPS, iters=ATTACK_ITERS,
                 delta_b=64.0, delta_p=1.0, delta_t=10.0):
    raw = torch.tensor(np.asarray(raw_x, dtype=np.float64), dtype=torch.float64)
    phi = ActionPhi(scaler.features)
    budgets = phi.budgets(raw, eps=eps, delta_b=delta_b, delta_p=delta_p, delta_t=delta_t)
    B = raw.shape[0]
    a = torch.zeros(B, 7, dtype=torch.float64)
    step = 0.1 * budgets
    # Keep the per-bin packet steps moderate because the five bins share one budget.
    step[:, 1:6] *= 0.5
    for _ in range(iters):
        a = a.detach().requires_grad_(True)
        raw_new = phi.recompute_torch(raw, a)
        scaled = phi.scale_torch(raw_new, scaler).to(DEVICE)
        logits = surrogate_logits(surrogate, models, scaled)
        loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        grad = torch.autograd.grad(loss, a)[0]
        with torch.no_grad():
            a = a - step * torch.sign(grad)
            a = phi.project(a, budgets)
    a_round = phi.project(torch.round(a.detach()), budgets)
    raw_adv = phi.recompute_torch(raw, a_round).detach().numpy()
    usage = (a_round / budgets.clamp(min=1e-12)).numpy()
    return raw_adv.astype(np.float64), a_round.numpy(), usage


def craft_pgd_bounded(surrogate, models, scaler, raw_x, eps=0.1, iters=50):
    """Feature-space PGD with an L_inf box around the original scaled flow.

    eps=None reproduces the unconstrained [0,1] box baseline used earlier.
    """
    x0 = torch.tensor(scale_np(scaler, raw_x), dtype=torch.float32, device=DEVICE)
    if eps is None:
        low = torch.zeros_like(x0)
        high = torch.ones_like(x0)
        step = 0.03
    else:
        low = torch.clamp(x0 - eps, 0.0, 1.0)
        high = torch.clamp(x0 + eps, 0.0, 1.0)
        step = eps / 10.0
    x = x0.clone()
    for _ in range(iters):
        x = x.detach().requires_grad_(True)
        logits = surrogate_logits(surrogate, models, x)
        loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        grad = torch.autograd.grad(loss, x)[0]
        with torch.no_grad():
            x = torch.min(torch.max(x - step * grad.sign(), low), high)
    return scaler.inverse_transform(x.detach().cpu().numpy()).astype(np.float64)


def craft_pgd(surrogate, models, scaler, raw_x, iters=50):
    return craft_pgd_bounded(surrogate, models, scaler, raw_x, eps=None, iters=iters)


def target_evasion_nn(target, models, scaler, raw_adv, ae_thr):
    X = torch.tensor(scale_np(scaler, raw_adv), dtype=torch.float32, device=DEVICE)
    if target in ("mlp", "cnn"):
        with torch.no_grad():
            logits = surrogate_logits(target, models, X).cpu().numpy()
        return logits < 0.0
    if target == "ae":
        err = ae_errors(models[2], X.cpu().numpy())
        return err <= ae_thr
    raise ValueError(target)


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
            "attack": test["Attack"].to_numpy(),
            "p_xgb": td["p_xgb"].astype(np.float64),
            "p_rf": td["p_rf"].astype(np.float64),
            "p_mlp": nd["p_mlp"].astype(np.float64),
            "p_cnn": nd["p_cnn"].astype(np.float64),
            "ae_err": nd["ae_err"].astype(np.float64),
            "ae_thr": float(nd["ae_thr"][0]),
            "scaler": scaler,
            "feats": feats,
        }
    print("loaded data/models", flush=True)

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
            print(f"E[{b},{t}] = {len(idx)} flows", flush=True)

    records = []
    raw_store = {}
    t_start = time.time()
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
                    raw_adv, a_round, usage = craft_action(s, models[a], data[a]["scaler"], raw_e)
                    # Surrogate original detection and post-rounding evasion.
                    xa_orig = torch.tensor(scale_np(data[a]["scaler"], raw_e), dtype=torch.float32, device=DEVICE)
                    xa_adv = torch.tensor(scale_np(data[a]["scaler"], raw_adv), dtype=torch.float32, device=DEVICE)
                    with torch.no_grad():
                        logits_orig = surrogate_logits(s, models[a], xa_orig).cpu().numpy()
                        logits_round = surrogate_logits(s, models[a], xa_adv).cpu().numpy()
                    s_det = logits_orig >= 0.0
                    s_evaded_round = logits_round < 0.0

                    rec = {
                        "key": key,
                        "target_dataset": b,
                        "target": t,
                        "surrogate": s,
                        "surrogate_dataset": a,
                        "n_flows": int(len(idx)),
                        "n_surrogate_detected": int(s_det.sum()),
                        "n_surrogate_evaded_after_round": int(s_evaded_round.sum()),
                        "action_usage_median": {
                            "bytes": float(np.median(usage[:, 0])),
                            "packets": float(np.median(usage[:, 1:6].sum(axis=1))),
                            "time": float(np.median(usage[:, 6])),
                        },
                    }
                    if t in ("mlp", "cnn", "ae"):
                        target_evaded = target_evasion_nn(
                            t, models[b], data[b]["scaler"], raw_adv, data[b]["ae_thr"]
                        )
                        evaded = target_evaded & s_evaded_round
                        rec["evaded_target_raw"] = int(target_evaded.sum())
                        rec["evaded_p1"] = int(evaded.sum())
                        rec["evaded_p2"] = int((evaded & s_det).sum())
                    else:
                        raw_store[key] = raw_adv.astype(np.float64)
                        raw_store[f"sdet|{key}"] = s_det.astype(np.uint8)
                        raw_store[f"valid|{key}"] = s_evaded_round.astype(np.uint8)
                    records.append(rec)
                    if run_count % 10 == 0 or run_count == total_runs:
                        el = time.time() - t_start
                        print(
                            f"[{run_count}/{total_runs}] {key} n={len(idx)} "
                            f"sdet={int(s_det.sum())} sround={int(s_evaded_round.sum())} elapsed={el:.1f}s",
                            flush=True,
                        )

    # Unconstrained PGD baseline from the same-dataset ensemble surrogate (K1).
    for b in DATASETS:
        for t in TARGETS:
            idx = E[(b, t)]
            raw_e = data[b]["raw"][idx]
            key = f"pgd|{b}|{t}|ensemble|{b}"
            raw_adv = craft_pgd("ensemble", models[b], data[b]["scaler"], raw_e)
            xa_orig = torch.tensor(scale_np(data[b]["scaler"], raw_e), dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                s_det = surrogate_logits("ensemble", models[b], xa_orig).cpu().numpy() >= 0.0
            rec = {
                "key": key,
                "target_dataset": b,
                "target": t,
                "surrogate": "ensemble",
                "surrogate_dataset": b,
                "n_flows": int(len(idx)),
                "n_surrogate_detected": int(s_det.sum()),
                "unconstrained": True,
            }
            if t in ("mlp", "cnn", "ae"):
                target_evaded = target_evasion_nn(
                    t, models[b], data[b]["scaler"], raw_adv, data[b]["ae_thr"]
                )
                rec["evaded_target_raw"] = int(target_evaded.sum())
                rec["evaded_p1"] = int(target_evaded.sum())
                rec["evaded_p2"] = int((target_evaded & s_det).sum())
            else:
                raw_store[key] = raw_adv.astype(np.float64)
                raw_store[f"sdet|{key}"] = s_det.astype(np.uint8)
                raw_store[f"valid|{key}"] = np.ones(len(idx), dtype=np.uint8)
            records.append(rec)

    print(f"crafted all in {time.time()-t_start:.1f}s; tree runs to evaluate: {len(raw_store)//3}", flush=True)
    with open(RESULTS / "action_records_partial.json", "w") as f:
        json.dump(records, f, indent=2)
    np.savez_compressed(RESULTS / "action_adversarial_raw.npz", **raw_store)
    print("saved action records + raw adversarial flows", flush=True)


if __name__ == "__main__":
    main()
