"""Dataset loaders for the HQML benchmark.

wdbc            Wisconsin Diagnostic Breast Cancer (569 patients x 30 features),
                bundled with scikit-learn, so it needs no download.
breastmnist     MedMNIST v2 breast ultrasound, 28x28, binary (benign/normal vs malignant).
pneumoniamnist  MedMNIST v2 paediatric chest X-ray, 28x28, binary (normal vs pneumonia).

MedMNIST files are read from <data_dir>/<name>.npz (download them from
https://zenodo.org/records/10519652 or with `pip install medmnist`).
The official MedMNIST train/val/test splits are used unchanged.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Split:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    kind: str  # "tabular" or "image"

    @property
    def n_features(self) -> int:
        return int(self.x_train.shape[1]) if self.kind == "tabular" else 0


def _t(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def load_wdbc(seed: int) -> Split:
    """Stratified 60/20/20 split that changes with the seed; scaler fit on train only.

    Label convention: 1 = malignant (positive class), 0 = benign.
    """
    data = load_breast_cancer()
    x, y = data.data, 1 - data.target  # sklearn uses 0 = malignant; flip so malignant = 1
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(x, y, test_size=0.4, stratify=y, random_state=seed)
    x_va, x_te, y_va, y_te = train_test_split(x_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    sc = StandardScaler().fit(x_tr)
    return Split(_t(sc.transform(x_tr)), _t(y_tr), _t(sc.transform(x_va)), _t(y_va),
                 _t(sc.transform(x_te)), _t(y_te), "tabular")


def load_medmnist(name: str, data_dir: str) -> Split:
    path = os.path.join(data_dir, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Download {name}.npz from https://zenodo.org/records/10519652")
    d = np.load(path)

    def prep(imgs):  # uint8 (N, 28, 28) -> float (N, 1, 28, 28) in [0, 1], then per-dataset standardisation
        return imgs.astype(np.float32)[:, None, :, :] / 255.0

    x_tr, x_va, x_te = prep(d["train_images"]), prep(d["val_images"]), prep(d["test_images"])
    mu, sd = x_tr.mean(), x_tr.std()
    norm = lambda a: (a - mu) / sd
    # Positive class = disease. PneumoniaMNIST: 1 = pneumonia already.
    # BreastMNIST: 0 = malignant, 1 = normal/benign in MedMNIST, so it is flipped to make malignant = 1.
    flip = name == "breastmnist"
    y = lambda k: (1 - d[k].reshape(-1) if flip else d[k].reshape(-1)).astype(np.float32)
    return Split(_t(norm(x_tr)), _t(y("train_labels")), _t(norm(x_va)), _t(y("val_labels")),
                 _t(norm(x_te)), _t(y("test_labels")), "image")


def load(name: str, seed: int, data_dir: str = "data") -> Split:
    if name == "wdbc":
        return load_wdbc(seed)
    if name in ("breastmnist", "pneumoniamnist"):
        return load_medmnist(name, data_dir)
    raise ValueError(f"unknown dataset {name}")
