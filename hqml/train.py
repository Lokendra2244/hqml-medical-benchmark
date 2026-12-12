"""Training loop with early stopping on validation loss, and test-set metrics."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn

from .data import Split


def metrics(y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> dict:
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    return {
        "acc": accuracy_score(y_true, pred),
        "auc": roc_auc_score(y_true, prob),
        "f1": f1_score(y_true, pred, zero_division=0),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
    }


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, device: str = "cpu", batch: int = 256) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(x[i:i + batch].to(device))).cpu() for i in range(0, len(x), batch)]
    return torch.cat(out).float().numpy()


def fit(model: nn.Module, s: Split, seed: int, epochs: int = 100, lr: float = 5e-3,
        batch_size: int = 32, patience: int = 15, device: str = "cpu") -> dict:
    """Adam + BCE, early stopping on validation loss, best-validation weights restored.

    device="cuda" moves the classical layers and data to the GPU. The VQC simulator then receives
    CUDA tensors; whether that runs on the GPU depends on the PennyLane device (see README).
    """
    torch.manual_seed(seed); np.random.seed(seed)
    model.to(device)
    xtr, ytr = s.x_train.to(device), s.y_train.to(device)
    xva, yva = s.x_val.to(device), s.y_val.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, best_epoch = float("inf"), None, 0, 0
    t0 = time.perf_counter()
    n_epochs_run = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(device)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = lossf(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        n_epochs_run += 1
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([lossf(model(xva[i:i + 256]), yva[i:i + 256]).item()
                                for i in range(0, len(xva), 256)]))
        if vl < best - 1e-4:
            best, best_state, bad, best_epoch = vl, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= patience:
                break
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    m = metrics(s.y_test.numpy().astype(int), predict(model, s.x_test, device))
    m.update(best_val_loss=best, best_epoch=best_epoch, epochs_run=n_epochs_run,
             train_time_s=train_time, sec_per_epoch=train_time / n_epochs_run)
    return m
