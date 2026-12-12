"""Turn the CSVs in results/ into tables, paired tests, figures and results/SUMMARY.md.

    python report.py                                   # uses results/ and compares with reference_results/
    python report.py --results results --reference reference_results

Figures (PNG, 200 dpi) go to results/figures/. Everything here is computed from the CSVs; nothing is typed in.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import paired

LABELS = {"vqc": "Hybrid VQC (entangling)", "vqc_noent": "VQC, no entanglement",
          "mlp_matched": "Classical head, matched params", "none": "No head",
          "logreg": "Logistic regression", "svm_rbf": "SVM (RBF kernel)"}
ORDER = list(LABELS)
BLUE, GREY = "#2a7bd5", "#9a9a9a"


def pm(m, s, scale=1.0, nd=3):
    return f"{m * scale:.{nd}f} ± {s * scale:.{nd}f}" if pd.notna(s) else f"{m * scale:.{nd}f}"


# ----------------------------------------------------------------------------- main benchmark
def benchmark_section(df: pd.DataFrame, ref: pd.DataFrame | None, ds: str, figdir: str) -> list[str]:
    out = [f"## Main benchmark: {ds}", ""]
    heads = [h for h in ORDER if h in set(df["head"])]
    n_seeds = df["seed"].nunique()
    out += [f"{n_seeds} seeds. Mean ± SD on the held-out test set.", "",
            "| Model | Accuracy (%) | ROC AUC | F1 | Sensitivity | Specificity | Params | s/epoch |" +
            (" Reference acc (%) | Reference AUC |" if ref is not None else ""),
            "| --- | --- | --- | --- | --- | --- | --- | --- |" + (" --- | --- |" if ref is not None else "")]
    for h in heads:
        d = df[df["head"] == h]
        spe = d["sec_per_epoch"].mean() if "sec_per_epoch" in d and d["sec_per_epoch"].notna().any() else np.nan
        params = int(d["total_params"].iloc[0]) if d["total_params"].iloc[0] > 0 else "—"
        row = (f"| {LABELS[h]} | {pm(d.acc.mean(), d.acc.std(), 100, 1)} | {pm(d.auc.mean(), d.auc.std())} | "
               f"{pm(d.f1.mean(), d.f1.std())} | {pm(d.sensitivity.mean(), d.sensitivity.std())} | "
               f"{pm(d.specificity.mean(), d.specificity.std())} | {params} | "
               f"{'—' if np.isnan(spe) else f'{spe:.3f}'} |")
        if ref is not None:
            r = ref[ref["head"] == h]
            row += (f" {r.acc.mean() * 100:.1f} | {r.auc.mean():.3f} |" if len(r) else " — | — |")
        out.append(row)
    if n_seeds < 3:
        out += ["", f"_Only {n_seeds} seed(s): paired tests skipped. Quick-mode numbers check that the code runs; they are not results._", ""]
    else:
      out += ["", "### Paired comparisons (hybrid VQC minus each model, same split per seed)", "",
            "| VQC vs | Δ accuracy, points [95% CI] | p (paired t) | p (Wilcoxon) | Δ AUC [95% CI] | p (paired t) |",
            "| --- | --- | --- | --- | --- | --- |"]
      for b in heads:
        if b == "vqc" or "vqc" not in heads:
            continue
        pa, pu = paired(df, "vqc", b, "acc"), paired(df, "vqc", b, "auc")
        out.append(f"| {LABELS[b]} | {pa['mean_diff']*100:+.2f} [{pa['ci_lo']*100:+.2f}, {pa['ci_hi']*100:+.2f}] | "
                   f"{pa['p_ttest']:.3f} | {pa['p_wilcoxon']:.3f} | {pu['mean_diff']:+.4f} [{pu['ci_lo']:+.4f}, "
                   f"{pu['ci_hi']:+.4f}] | {pu['p_ttest']:.3f} |")
    out.append("")

    # figure: dot plot of accuracy and AUC per seed
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * len(heads) + 1.6), sharey=True)
    for ax, k, lab in [(axes[0], "acc", "Test accuracy"), (axes[1], "auc", "ROC AUC")]:
        for i, h in enumerate(heads):
            v = df[df["head"] == h][k].values * (100 if k == "acc" else 1)
            c = BLUE if h == "vqc" else GREY
            ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), s=14, color=c, alpha=0.35)
            ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color=c, ms=7, capsize=0, lw=2)
        if "vqc" in heads:
            ax.axvline(df[df["head"] == "vqc"][k].mean() * (100 if k == "acc" else 1), color="#555", ls="--", lw=0.8)
        ax.set_title(lab, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(heads))); axes[0].set_yticklabels([LABELS[h] for h in heads]); axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    fig.suptitle(f"{ds}: test accuracy and AUC over {n_seeds} seeds (dots = seeds, marker = mean ± 1 SD; dashed = VQC mean)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fn = os.path.join(figdir, f"fig_accuracy_auc_{ds}.png"); fig.savefig(fn, dpi=200); plt.close(fig)
    out += [f"![accuracy and AUC](figures/{os.path.basename(fn)})", ""]
    return out


# ----------------------------------------------------------------------------- ablation
def ablation_section(files: list[str], figdir: str) -> list[str]:
    df = pd.concat([pd.read_csv(f) for f in files])
    rows = []
    for (q, L), d in df.groupby(["qubits", "layers"]):
        a, b = d[d["head"] == "vqc"].set_index("seed"), d[d["head"] == "mlp_matched"].set_index("seed")
        idx = a.index.intersection(b.index)
        if len(idx) == 0:
            continue
        rows.append(dict(qubits=q, layers=L, seeds=len(idx), vqc_acc=a.acc[idx].mean(), mlp_acc=b.acc[idx].mean(),
                         d_acc=(a.acc[idx] - b.acc[idx]).mean(), vqc_auc=a.auc[idx].mean(), mlp_auc=b.auc[idx].mean(),
                         d_auc=(a.auc[idx] - b.auc[idx]).mean(), vqc_s_ep=a.sec_per_epoch[idx].mean(),
                         mlp_s_ep=b.sec_per_epoch[idx].mean()))
    t = pd.DataFrame(rows).sort_values(["qubits", "layers"])
    neg = int((t.d_auc < 0).sum())
    out = ["## Ablation: qubits × layers (VQC minus matched classical head)", "",
           f"The VQC's AUC is below the matched classical head in {neg} of {len(t)} configurations.", "",
           "| Qubits | Layers | Seeds | Δ accuracy (points) | Δ AUC | VQC s/epoch | Classical s/epoch |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in t.itertuples():
        out.append(f"| {r.qubits} | {r.layers} | {r.seeds} | {r.d_acc*100:+.2f} | {r.d_auc:+.4f} | {r.vqc_s_ep:.3f} | {r.mlp_s_ep:.3f} |")
    out.append("")
    qs, Ls = sorted(t.qubits.unique()), sorted(t.layers.unique())
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    w = 0.8 / len(Ls)
    for ax, k, lab, sc in [(axes[0], "d_acc", "Δ test accuracy (points)", 100), (axes[1], "d_auc", "Δ ROC AUC", 1)]:
        for j, L in enumerate(Ls):
            d = t[t.layers == L].set_index("qubits").reindex(qs)
            ax.bar(np.arange(len(qs)) + (j - (len(Ls) - 1) / 2) * w, d[k] * sc, w * 0.9, color=BLUE,
                   alpha=[0.35, 0.65, 1.0][j % 3], label=f"{L} layer{'s' if L > 1 else ''}")
        ax.axhline(0, color="#444", lw=0.8); ax.set_title(lab, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, ncol=len(Ls), loc="upper right")
    axes[1].set_xticks(range(len(qs))); axes[1].set_xticklabels([f"{q} qubits" for q in qs])
    fig.suptitle("VQC minus parameter-matched classical head (below zero = VQC worse)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fn = os.path.join(figdir, "fig_ablation_delta.png"); fig.savefig(fn, dpi=200); plt.close(fig)
    out += [f"![ablation](figures/{os.path.basename(fn)})", ""]
    return out


# ----------------------------------------------------------------------------- simulation cost
def cost_section(files: list[str], figdir: str, gpu_mem_gb: float | None) -> list[str]:
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "status" not in df:
        df["status"] = "ok"
    ok = df[df.status.fillna("ok") == "ok"].copy()
    nan = pd.Series(np.nan, index=ok.index)
    gdev = ok.get("gpu_device_mb", nan).astype(float)
    galloc = ok.get("gpu_peak_mb", nan).astype(float)
    # GPU methods: device memory from NVML (counts against the card's capacity); fall back to PyTorch's allocator
    # peak, then to host memory for older CSVs without either column.
    ok["gpu_mb"] = gdev.where(gdev.notna(), galloc)
    ok["mem_mb"] = ok["gpu_mb"].where(ok["gpu_mb"].notna(), ok["delta_rss_mb"])
    out = ["## Simulation cost of the quantum layer", "",
           "One training step of the VQC layer (forward + backward). Host memory = extra peak RSS of the process. "
           "GPU memory = peak memory in use on the GPU above its level before the run (NVML, includes the CUDA "
           "context); in brackets, PyTorch's allocator peak where PyTorch holds the state.", "",
           "| Method | Qubits | Time per step | Extra host memory (MiB) | GPU memory (MiB) | Backprop memory bound, (1+2L)·n states (MiB) |",
           "| --- | --- | --- | --- | --- | --- |"]
    for r in ok.sort_values(["method", "qubits"]).itertuples():
        tt = f"{r.time_s_median*1e3:.1f} ms" if r.time_s_median < 1 else f"{r.time_s_median:.2f} s"
        model = (1 + 2 * r.layers) * r.qubits * r.batch * 2 ** r.qubits * 16 / 2**20
        alloc = getattr(r, "gpu_peak_mb", np.nan)
        g = "—" if pd.isna(r.gpu_mb) else f"{r.gpu_mb:.1f}" + ("" if pd.isna(alloc) or alloc == r.gpu_mb else f" ({alloc:.1f})")
        out.append(f"| {r.method} | {r.qubits} | {tt} | {r.delta_rss_mb:.1f} | {g} | {model:.1f} |")
    fails = df[df.status == "failed"]
    if len(fails):
        out += ["", "Failures (the first n each method could not run, usually out of memory or timeout):", ""]
        out += [f"- {r.method} at {r.qubits} qubits: {r.error}" for r in fails.itertuples()]
    out.append("")
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    cols = {"backprop": BLUE, "adjoint": "#e4572e", "pshift": "#29a36a", "backprop_gpu": "#7b4fd6", "adjoint_gpu": "#d6a400"}
    for m, d in ok.groupby("method"):
        d = d.sort_values("qubits")
        axes[0].plot(d.qubits, d.time_s_median, "o-", color=cols.get(m, GREY), label=m)
        if m != "pshift":
            axes[1].plot(d.qubits, d.mem_mb.clip(lower=1), "o-", color=cols.get(m, GREY), label=m)
    L, B = int(ok.layers.iloc[0]), int(ok.batch.iloc[0])
    ns = np.arange(8, max(26, int(ok.qubits.max()) + 4), 2)
    axes[1].plot(ns, (1 + 2 * L) * ns * B * 2.0 ** ns * 16 / 2**20, "--", color="#555", lw=1, label="backprop bound, (1+2L)·n states (measured: ~2.3·n)")
    if gpu_mem_gb:
        axes[1].axhline(gpu_mem_gb * 1e9 / 2**20, color="#999", lw=1); axes[1].text(ns[0], gpu_mem_gb * 1e9 / 2**20 * 1.3, f"GPU memory {gpu_mem_gb} GB", fontsize=8)
    for ax, lab in [(axes[0], "Time per training step (s)"), (axes[1], "Extra memory (MiB): host RSS for CPU methods, GPU memory for *_gpu")]:
        ax.set_yscale("log"); ax.set_title(lab, loc="left", fontsize=11, fontweight="bold")
        ax.grid(color="#e5e5e5"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlabel("Qubits")
    fig.suptitle(f"VQC layer, batch {B}, {L} layers", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fn = os.path.join(figdir, "fig_sim_cost.png"); fig.savefig(fn, dpi=200); plt.close(fig)
    out += [f"![simulation cost](figures/{os.path.basename(fn)})", ""]
    return out


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--reference", default="reference_results")
    a = ap.parse_args()
    figdir = os.path.join(a.results, "figures"); os.makedirs(figdir, exist_ok=True)
    lines = ["# HQML benchmark summary", ""]
    envf = os.path.join(a.results, "environment.json")
    gpu_mem = None
    if os.path.exists(envf):
        e = json.load(open(envf)); gpu_mem = e.get("gpu_mem_gb")
        lines += ["Machine: " + ", ".join(f"{k} = {v}" for k, v in e.items()), ""]
    for f in sorted(glob.glob(os.path.join(a.results, "*_benchmark.csv"))):
        ds = os.path.basename(f).replace("_benchmark.csv", "")
        rf = os.path.join(a.reference, os.path.basename(f))
        lines += benchmark_section(pd.read_csv(f), pd.read_csv(rf) if os.path.exists(rf) else None, ds, figdir)
    abl = sorted(glob.glob(os.path.join(a.results, "wdbc_benchmark_abl_q*_L*.csv")))
    if abl:
        lines += ablation_section(abl, figdir)
    cost = sorted(glob.glob(os.path.join(a.results, "sim_cost*.csv")))
    if cost:
        lines += cost_section(cost, figdir, gpu_mem)
    if os.path.isdir(a.reference):
        lines += ["---", "Reference results (from the run in the report, 2-core Intel Xeon 2.1 GHz, CPU only) are in "
                  f"`{a.reference}/`.", ""]
    fn = os.path.join(a.results, "SUMMARY.md")
    open(fn, "w", encoding="utf-8").write("\n".join(lines))
    print("wrote", fn, "and figures in", figdir)


if __name__ == "__main__":
    main()
