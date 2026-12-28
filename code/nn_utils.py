"""PyTorch models/utilities for the pilot (no xgboost import)."""
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score, confusion_matrix

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(-1)


class AutoEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, in_dim),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def train_classifier(model, X_train, y_train, X_val, y_val, epochs=12, batch=512, lr=1e-3, patience=3):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos = max(int(y_train.sum()), 1)
    neg = max(int(len(y_train) - pos), 1)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
    yv = y_val.astype(int)
    best_f1 = -1.0
    best_state = None
    bad = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            idx = perm[i:i+batch]
            xb = Xt[idx].to(DEVICE)
            yb = yt[idx].to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(Xv).cpu().numpy()
        pred = (logits >= 0).astype(int)
        f1 = f1_score(yv, pred, zero_division=0)
        if f1 > best_f1 + 1e-5:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def train_ae(model, X_benign, epochs=20, batch=512, lr=1e-3):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X_benign, dtype=torch.float32)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            idx = perm[i:i+batch]
            xb = Xt[idx].to(DEVICE)
            opt.zero_grad()
            rec = model(xb)
            loss = loss_fn(rec, xb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def logits_of(model, X_np, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(X_np), batch):
        xb = torch.tensor(X_np[i:i+batch], dtype=torch.float32, device=DEVICE)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def ae_errors(model, X_np, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(X_np), batch):
        xb = torch.tensor(X_np[i:i+batch], dtype=torch.float32, device=DEVICE)
        rec = model(xb).cpu().numpy()
        outs.append(((rec - X_np[i:i+batch]) ** 2).mean(axis=1))
    return np.concatenate(outs)


def supervised_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
    }


def ae_metrics(y_true, err, thr):
    pred = (err > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
    }
