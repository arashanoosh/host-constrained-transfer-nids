"""Train tree models in a process that does NOT import torch (avoids libomp clash)."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, confusion_matrix

from common import DATASETS, SEED, MODELS, RESULTS, load_dataset


def metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
    }


def main():
    out = {}
    for ds in DATASETS:
        print(f"=== TREES {ds} ===", flush=True)
        train, val, test, scaler, feats = load_dataset(ds)
        Xtr = scaler.transform(train[feats].to_numpy())
        Xte = scaler.transform(test[feats].to_numpy())
        ytr = train["Label"].to_numpy(dtype=int)
        yte = test["Label"].to_numpy(dtype=int)

        t0 = time.time()
        xgbm = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, n_jobs=8, random_state=SEED, eval_metric="logloss",
            tree_method="hist",
        )
        xgbm.fit(Xtr, ytr)
        print(f"  xgb trained {time.time()-t0:.1f}s", flush=True)

        t0 = time.time()
        rfm = RandomForestClassifier(
            n_estimators=150, n_jobs=8, random_state=SEED,
            class_weight="balanced_subsample",
        )
        rfm.fit(Xtr, ytr)
        print(f"  rf trained {time.time()-t0:.1f}s", flush=True)

        p_xgb = xgbm.predict_proba(Xte)[:, 1]
        p_rf = rfm.predict_proba(Xte)[:, 1]
        m = {"xgb": metrics(yte, p_xgb), "rf": metrics(yte, p_rf)}
        print("  clean:", json.dumps(m), flush=True)

        joblib.dump(xgbm, MODELS / f"{ds}_xgb.joblib")
        joblib.dump(rfm, MODELS / f"{ds}_rf.joblib")
        np.savez_compressed(
            MODELS / f"{ds}_tree_data.npz",
            test_raw=test[feats].to_numpy(dtype=np.float32),
            yte=yte,
            test_attack=test["Attack"].to_numpy(),
            p_xgb=p_xgb.astype(np.float32),
            p_rf=p_rf.astype(np.float32),
            feats=np.array(feats),
            scaler_min=scaler.min_,
            scaler_max=scaler.max_,
            log_mask=scaler.log_mask,
        )
        out[ds] = {
            "features": feats,
            "clean_metrics": m,
            "n_test": int(len(test)),
            "n_test_attacks": int(yte.sum()),
        }
    with open(RESULTS / "clean_trees.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
