"""Main benchmark: hybrid VQC head vs parameter-matched classical heads, over several seeds.

Examples
    python run_benchmark.py --dataset wdbc --seeds 0 1 2 3 4 5 6 7 8 9
    python run_benchmark.py --dataset breastmnist --seeds 0 1 2 3 4 --epochs 60
    python run_benchmark.py --dataset wdbc --heads vqc mlp_matched --qubits 6 --layers 4 --no_refs --tag _abl_q6_L4

Writes results/<dataset>_benchmark<tag>.csv (one row per run, with the machine description)
and prints mean +/- std per head.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from hqml import data, env, models, train

HEADS = ["vqc", "vqc_noent", "mlp_matched", "none"]


def classical_references(s: data.Split, seed: int) -> list[dict]:
    """Off-the-shelf classical models on the same split (tabular data only)."""
    rows = []
    xtr = np.vstack([s.x_train.numpy(), s.x_val.numpy()])
    ytr = np.concatenate([s.y_train.numpy(), s.y_val.numpy()])
    for name, clf in [("logreg", LogisticRegression(max_iter=5000)),
                      ("svm_rbf", CalibratedClassifierCV(SVC(random_state=seed), ensemble=False))]:
        clf.fit(xtr, ytr)
        m = train.metrics(s.y_test.numpy().astype(int), clf.predict_proba(s.x_test.numpy())[:, 1])
        m.update(head=name, total_params=(s.n_features + 1) if name == "logreg" else -1, head_params=-1)
        rows.append(m)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wdbc", choices=["wdbc", "breastmnist", "pneumoniamnist"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--heads", nargs="+", default=HEADS, choices=HEADS)
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--device", default="default.qubit", help="PennyLane device for the VQC")
    ap.add_argument("--diff", default="backprop", help="backprop | adjoint | parameter-shift")
    ap.add_argument("--torch_device", default="cpu", help="cpu or cuda (classical layers + data)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1),
                    help="PyTorch CPU threads. Small models get slower with too many; 4-8 is a good range.")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_refs", action="store_true", help="skip logistic-regression / SVM references")
    a = ap.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    torch.set_num_threads(a.threads)
    if a.torch_device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--torch_device cuda requested but torch.cuda.is_available() is False")
    os.makedirs(a.out, exist_ok=True)
    machine = env.describe()
    print("machine:", json.dumps(machine), flush=True)

    rows = []
    for seed in a.seeds:
        s = data.load(a.dataset, seed, a.data_dir)
        for head in a.heads:
            torch.manual_seed(seed)
            gpu_sim = a.torch_device.startswith("cuda") and a.device == "default.qubit"
            m = models.build(head, s.kind, s.n_features, a.qubits, a.layers, a.device, a.diff,
                             start_state_device=a.torch_device if gpu_sim else None)
            res = train.fit(m, s, seed, a.epochs, a.lr, a.batch, a.patience, a.torch_device)
            res.update(head=head, seed=seed, total_params=models.count_params(m),
                       head_params=models.count_params(m.head), qubits=a.qubits, layers=a.layers,
                       dataset=a.dataset, qml_device=a.device, diff=a.diff, torch_device=a.torch_device,
                       threads=a.threads, cpu=machine.get("cpu"), gpu=machine.get("gpu", ""))
            rows.append(res)
            print(f"seed {seed} {head:12s} acc {res['acc']:.4f} auc {res['auc']:.4f} f1 {res['f1']:.4f} "
                  f"params {res['total_params']} ({res['head_params']} head) {res['sec_per_epoch']:.3f}s/ep",
                  flush=True)
        if s.kind == "tabular" and not a.no_refs:
            for r in classical_references(s, seed):
                r.update(seed=seed, dataset=a.dataset, qubits=a.qubits, layers=a.layers,
                         cpu=machine.get("cpu"), gpu=machine.get("gpu", ""))
                rows.append(r)

    df = pd.DataFrame(rows)
    fn = os.path.join(a.out, f"{a.dataset}_benchmark{a.tag}.csv")
    df.to_csv(fn, index=False)
    summ = df.groupby("head")[["acc", "auc", "f1", "sensitivity", "specificity"]].agg(["mean", "std"])
    print(summ.round(4).to_string())
    print("saved", fn)


if __name__ == "__main__":
    main()
