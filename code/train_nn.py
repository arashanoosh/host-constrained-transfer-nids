"""Train MLP, 1D-CNN and autoencoder for the pilot (torch only)."""
import json
import time
import numpy as np
import torch

from common import DATASETS, MODELS, RESULTS, SEED, load_dataset
from nn_utils import (
    MLP, CNN1D, AutoEncoder, set_seed, train_classifier, train_ae,
    logits_of, ae_errors, supervised_metrics, ae_metrics,
)


def main():
    out = {}
    for ds in DATASETS:
        print(f"=== NN {ds} ===", flush=True)
        train, val, test, scaler, feats = load_dataset(ds)
        Xtr = scaler.transform(train[feats].to_numpy())
        Xva = scaler.transform(val[feats].to_numpy())
        Xte = scaler.transform(test[feats].to_numpy())
        ytr = train["Label"].to_numpy(dtype=int)
        yva = val["Label"].to_numpy(dtype=int)
        yte = test["Label"].to_numpy(dtype=int)

        set_seed(SEED)
        t0 = time.time()
        mlp = train_classifier(MLP(len(feats)), Xtr, ytr, Xva, yva, epochs=12)
        print(f"  mlp {time.time()-t0:.1f}s", flush=True)

        set_seed(SEED)
        t0 = time.time()
        cnn = train_classifier(CNN1D(len(feats)), Xtr, ytr, Xva, yva, epochs=12)
        print(f"  cnn {time.time()-t0:.1f}s", flush=True)

        set_seed(SEED)
        t0 = time.time()
        benign_train = (ytr == 0)
        benign_val = (yva == 0)
        ae = train_ae(AutoEncoder(len(feats)), Xtr[benign_train], epochs=20)
        err_val = ae_errors(ae, Xva[benign_val])
        thr = float(np.quantile(err_val, 0.99))
        print(f"  ae {time.time()-t0:.1f}s thr={thr:.6g}", flush=True)

        logit_mlp = logits_of(mlp, Xte)
        logit_cnn = logits_of(cnn, Xte)
        p_mlp = 1.0 / (1.0 + np.exp(-logit_mlp))
        p_cnn = 1.0 / (1.0 + np.exp(-logit_cnn))
        err_te = ae_errors(ae, Xte)
        m = {
            "mlp": supervised_metrics(yte, p_mlp),
            "cnn": supervised_metrics(yte, p_cnn),
            "ae": ae_metrics(yte, err_te, thr),
        }
        print("  clean:", json.dumps(m), flush=True)

        torch.save(mlp.state_dict(), MODELS / f"{ds}_mlp.pt")
        torch.save(cnn.state_dict(), MODELS / f"{ds}_cnn.pt")
        torch.save(ae.state_dict(), MODELS / f"{ds}_ae.pt")
        np.savez_compressed(
            MODELS / f"{ds}_nn_data.npz",
            Xte=Xte, yte=yte,
            test_raw=test[feats].to_numpy(dtype=np.float32),
            test_attack=test["Attack"].to_numpy(),
            p_mlp=p_mlp.astype(np.float32),
            p_cnn=p_cnn.astype(np.float32),
            ae_err=err_te.astype(np.float32),
            feats=np.array(feats),
            scaler_min=scaler.min_,
            scaler_max=scaler.max_,
            log_mask=scaler.log_mask,
            ae_thr=np.array([thr]),
        )
        out[ds] = {"features": feats, "clean_metrics": m, "ae_threshold": thr}
    with open(RESULTS / "clean_nn.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
