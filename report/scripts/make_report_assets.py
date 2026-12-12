"""Build every number, table and figure of the LaTeX report from the result CSVs.

    python report/scripts/make_report_assets.py          (from the repository root)

Writes report/generated/numbers.tex (one \\newcommand per number quoted in the text), report/generated/tab_*.tex
(booktabs tables) and report/figures/fig_*.pdf. Nothing in the report's results is typed by hand: rerun the
experiments, rerun this script, recompile, and the report follows. Needs data/*.npz (python download_data.py) for the
dataset counts in Section 3.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from analyze import paired  # noqa: E402

RES, REF, LOADED = (os.path.join(ROOT, d) for d in ("results", "reference_results", "results_shared_load"))
GEN, FIG = os.path.join(ROOT, "report", "generated"), os.path.join(ROOT, "report", "figures")
os.makedirs(GEN, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
MiB = 2**20

# ---------------------------------------------------------------- style (reference palette, light/print mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
LABEL = {"vqc": "Hybrid VQC (entangling)", "vqc_noent": "VQC, no entanglement", "mlp_matched": "Classical head, matched",
         "none": "No head", "logreg": "Logistic regression", "svm_rbf": "SVM (RBF kernel)"}
HEADS4 = ["vqc", "vqc_noent", "mlp_matched", "none"]
MAC = {"vqc": "Vqc", "vqc_noent": "Noent", "mlp_matched": "Mlp", "none": "Nohead", "logreg": "Logreg", "svm_rbf": "Svm"}
WORD = {2: "Two", 4: "Four", 6: "Six", 8: "Eight", 10: "Ten", 12: "Twelve", 14: "Fourteen", 16: "Sixteen",
        18: "Eighteen", 20: "Twenty", 22: "TwentyTwo", 24: "TwentyFour"}

N: dict[str, str] = {}  # macro name -> LaTeX text


def num(name: str, value) -> None:
    assert name.isalpha(), name
    N[name] = str(value)


def f(x, nd):
    return f"{x:.{nd}f}"


def collapsed(d: pd.DataFrame) -> pd.Series:
    """A run 'collapsed' when its test AUC is within 0.03 of 0.5 (same output for every image)."""
    return (d.auc - 0.5).abs() < 0.03


# ================================================================ data facts (Section 3)
from sklearn.datasets import load_breast_cancer  # noqa: E402

wd = load_breast_cancer()
num("WdbcN", len(wd.target)); num("WdbcFeat", wd.data.shape[1])
num("WdbcMalig", int((wd.target == 0).sum())); num("WdbcBenign", int((wd.target == 1).sum()))
for ds, key in (("breastmnist", "Breast"), ("pneumoniamnist", "Pneu")):
    p = os.path.join(ROOT, "data", f"{ds}.npz")
    if not os.path.exists(p):
        raise SystemExit(f"{p} missing: run python download_data.py first")
    z = np.load(p)
    y = {s: z[f"{s}_labels"].reshape(-1) for s in ("train", "val", "test")}
    pos = (lambda a: (a == 0)) if ds == "breastmnist" else (lambda a: (a == 1))  # positive = malignant / pneumonia
    num(f"{key}Total", f"{sum(len(v) for v in y.values()):,}".replace(",", "{,}"))
    for s, w in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        num(f"{key}{w}", f"{len(y[s]):,}".replace(",", "{,}"))
        num(f"{key}{w}Pos", f(100 * pos(y[s]).mean(), 1))

# ================================================================ WDBC benchmark (Section 4)
w = pd.read_csv(os.path.join(RES, "wdbc_benchmark.csv"))
g = w.groupby("head")
for h in LABEL:
    d = w[w["head"] == h]
    num(f"Wdbc{MAC[h]}Acc", f(d.acc.mean() * 100, 1)); num(f"Wdbc{MAC[h]}AccSD", f(d.acc.std() * 100, 1))
    num(f"Wdbc{MAC[h]}Auc", f(d.auc.mean(), 3)); num(f"Wdbc{MAC[h]}AucSD", f(d.auc.std(), 3))
num("WdbcSeeds", w.seed.nunique())
for h in HEADS4:
    num(f"Wdbc{MAC[h]}Params", int(w[w["head"] == h].total_params.iloc[0]))
    num(f"Wdbc{MAC[h]}HeadParams", int(w[w["head"] == h].head_params.iloc[0]))
num("WdbcLogregParams", int(w[w["head"] == "logreg"].total_params.iloc[0]))
ms = g.sec_per_epoch.mean() * 1000
num("WdbcVqcMs", f(ms.vqc, 1)); num("WdbcMlpMs", f(ms.mlp_matched, 1))
num("WdbcTimeRatio", f(ms.vqc / ms.mlp_matched, 1)); num("WdbcTimeRatioRound", f"{ms.vqc / ms.mlp_matched:.0f}")
ep = g.epochs_run.mean()
num("WdbcEpochExtra", f"{(ep.vqc / ep.mlp_matched - 1) * 100:.0f}")
best = g.acc.mean().drop(["vqc"]).max() * 100
num("WdbcAccLow", f(g.acc.mean().min() * 100, 1)); num("WdbcAccHigh", f(g.acc.mean().max() * 100, 1))
num("WdbcVqcBelowBest", f(best - g.acc.mean().vqc * 100, 1))
low = w[(w["head"] == "vqc") & (w.auc < 0.96)].seed.tolist()
num("WdbcVqcLowAucSeeds", " and ".join(str(s) for s in low)); num("WdbcVqcLowAucCount", len(low))
# paired tests (same split per seed)
rows = []
for b in ["vqc_noent", "mlp_matched", "none", "logreg", "svm_rbf"]:
    pa, pu = paired(w, "vqc", b, "acc"), paired(w, "vqc", b, "auc")
    rows.append((b, pa, pu))
    num(f"Pair{MAC[b]}DAcc", f(pa["mean_diff"] * 100, 2)); num(f"Pair{MAC[b]}PAcc", f(pa["p_ttest"], 3))
    num(f"Pair{MAC[b]}DAuc", f(pu["mean_diff"], 3)); num(f"Pair{MAC[b]}PAuc", f(pu["p_ttest"], 3))
num("PairNoentDAccAbs", f(-rows[0][1]["mean_diff"] * 100, 2))
num("PairLogregDAccAbs", f(-rows[3][1]["mean_diff"] * 100, 2))


def pm(m, s, nd, scale=1.0):
    return f"{m * scale:.{nd}f} $\\pm$ {s * scale:.{nd}f}"


with open(os.path.join(GEN, "tab_wdbc.tex"), "w") as t:
    t.write("\\begin{tabular}{lcccccrrr}\n\\toprule\n"
            "Model & Accuracy (\\%) & ROC AUC & F1 & Sensitivity & Specificity & Params & ms/epoch & Epochs \\\\\n\\midrule\n")
    for h in LABEL:
        d = w[w["head"] == h]
        params = int(d.total_params.iloc[0]) if d.total_params.iloc[0] > 0 else "--"
        msx = f(d.sec_per_epoch.mean() * 1000, 1) if d.sec_per_epoch.notna().any() else "--"
        epx = f(d.epochs_run.mean(), 1) if d.epochs_run.notna().any() else "--"
        t.write(f"{LABEL[h]} & {pm(d.acc.mean(), d.acc.std(), 1, 100)} & {pm(d.auc.mean(), d.auc.std(), 3)} & "
                f"{pm(d.f1.mean(), d.f1.std(), 3)} & {pm(d.sensitivity.mean(), d.sensitivity.std(), 3)} & "
                f"{pm(d.specificity.mean(), d.specificity.std(), 3)} & {params} & {msx} & {epx} \\\\\n")
    t.write("\\bottomrule\n\\end{tabular}\n")


def ci(p, scale, nd):
    return f"{p['mean_diff'] * scale:+.{nd}f} [{p['ci_lo'] * scale:+.{nd}f}, {p['ci_hi'] * scale:+.{nd}f}]".replace("+", "+").replace("-", "$-$")


with open(os.path.join(GEN, "tab_wdbc_paired.tex"), "w") as t:
    t.write("\\begin{tabular}{lcccc}\n\\toprule\n"
            "Hybrid VQC vs & $\\Delta$ accuracy, points [95\\% CI] & $p$ (paired $t$) & $\\Delta$ AUC [95\\% CI] & $p$ (paired $t$) \\\\\n\\midrule\n")
    for b, pa, pu in rows:
        t.write(f"{LABEL[b]} & {ci(pa, 100, 2)} & {f(pa['p_ttest'], 3)} & {ci(pu, 1, 3)} & {f(pu['p_ttest'], 3)} \\\\\n")
    t.write("\\bottomrule\n\\end{tabular}\n")

# reproducibility checks: this run vs the 2-core reference run, and clean run vs run under load


def compare(a_dir, b_dir, pattern):
    n = same = 0
    for fn in sorted(glob.glob(os.path.join(a_dir, pattern))):
        a, b = pd.read_csv(fn), pd.read_csv(os.path.join(b_dir, os.path.basename(fn)))
        m = a.merge(b, on=["head", "seed"], suffixes=("", "_b"))
        n += len(m)
        same += int(((m.acc == m.acc_b) & ((m.auc - m.auc_b).abs() < 1e-12)).sum())
    return n, same


n, s = compare(RES, REF, "wdbc_benchmark.csv"); num("ReproRefBenchN", n); num("ReproRefBenchSame", s)
n, s = compare(RES, REF, "wdbc_benchmark_abl_q*_L*.csv"); num("ReproRefAblN", n); num("ReproRefAblSame", s)
n, s = compare(RES, LOADED, "*_benchmark*.csv"); num("ReproLoadedN", n); num("ReproLoadedSame", s)
num("ReproLoadedFiles", len(glob.glob(os.path.join(RES, "*_benchmark*.csv"))))

# ================================================================ images (Section 4.3)
img = {ds: pd.read_csv(os.path.join(RES, f"{ds}_benchmark.csv")) for ds in ("breastmnist", "pneumoniamnist")}
tot_c = tot = 0
crange = []
for ds, key in (("breastmnist", "Breast"), ("pneumoniamnist", "Pneu")):
    d = img[ds].copy(); d["c"] = collapsed(d)
    tot_c += int(d.c.sum()); tot += len(d); crange += d[d.c].auc.tolist()
    num(f"{key}Seeds", d.seed.nunique())
    for h in HEADS4:
        x = d[d["head"] == h]; tr = x[~x.c]
        num(f"{key}{MAC[h]}Acc", f(x.acc.mean() * 100, 1)); num(f"{key}{MAC[h]}Auc", f(x.auc.mean(), 3))
        num(f"{key}{MAC[h]}Collapsed", int(x.c.sum()))
        if len(tr):
            num(f"{key}{MAC[h]}TrLo", f(tr.auc.min(), 2)); num(f"{key}{MAC[h]}TrHi", f(tr.auc.max(), 2))
        num(f"{key}{MAC[h]}S", f(x.sec_per_epoch.mean(), 3))
    s = d.groupby("head").sec_per_epoch.mean()
    num(f"{key}TimeRatio", f(s.vqc / s.mlp_matched, 1))
    pr = {b: (paired(d, "vqc", b, "acc"), paired(d, "vqc", b, "auc")) for b in HEADS4[1:]}
    for b, (pa, pu) in pr.items():
        num(f"{key}Pair{MAC[b]}DAcc", f(pa["mean_diff"] * 100, 1)); num(f"{key}Pair{MAC[b]}PAcc", f(pa["p_ttest"], 3))
        num(f"{key}Pair{MAC[b]}DAuc", f(pu["mean_diff"], 3)); num(f"{key}Pair{MAC[b]}PAuc", f(pu["p_ttest"], 3))
    img[ds] = d
num("ImgCollapsed", tot_c); num("ImgRuns", tot)
num("ImgCollapsedAucLo", f(min(crange), 2)); num("ImgCollapsedAucHi", f(max(crange), 2))
bp = {b: paired(img["breastmnist"], "vqc", b, "acc") for b in HEADS4[1:]}
num("BreastPairDAccLo", f(min(p["mean_diff"] for p in bp.values()) * 100, 1))
num("BreastPairDAccHi", f(max(p["mean_diff"] for p in bp.values()) * 100, 1))
num("BreastPairPAccLo", f(min(p["p_ttest"] for p in bp.values()), 2))
num("BreastPairPAccHi", f(max(p["p_ttest"] for p in bp.values()), 2))

with open(os.path.join(GEN, "tab_images.tex"), "w") as t:
    t.write("\\begin{tabular}{llccccc}\n\\toprule\n"
            "Dataset & Model & Accuracy (\\%) & ROC AUC & Sensitivity & Specificity & s/epoch \\\\\n\\midrule\n")
    for ds, name in (("breastmnist", "BreastMNIST"), ("pneumoniamnist", "PneumoniaMNIST")):
        d = img[ds]
        for i, h in enumerate(HEADS4):
            x = d[d["head"] == h]
            t.write(f"{name if i == 0 else ''} & {LABEL[h]} & {pm(x.acc.mean(), x.acc.std(), 1, 100)} & "
                    f"{pm(x.auc.mean(), x.auc.std(), 3)} & {pm(x.sensitivity.mean(), x.sensitivity.std(), 2)} & "
                    f"{pm(x.specificity.mean(), x.specificity.std(), 2)} & {f(x.sec_per_epoch.mean(), 3)} \\\\\n")
        t.write("\\midrule\n" if ds == "breastmnist" else "")
    t.write("\\bottomrule\n\\end{tabular}\n")

# ================================================================ ablation (Section 5)
abl = []
for fn in sorted(glob.glob(os.path.join(RES, "wdbc_benchmark_abl_q*_L*.csv"))):
    d = pd.read_csv(fn)
    a, b = d[d["head"] == "vqc"].set_index("seed"), d[d["head"] == "mlp_matched"].set_index("seed")
    abl.append(dict(q=int(d.qubits.iloc[0]), L=int(d.layers.iloc[0]), seeds=len(a),
                    dacc=(a.acc - b.acc).mean() * 100, dauc=(a.auc - b.auc).mean(),
                    vqc_s=a.sec_per_epoch.mean(), mlp_s=b.sec_per_epoch.mean()))
abl = pd.DataFrame(abl).sort_values(["q", "L"]).reset_index(drop=True)
neg = int((abl.dauc < 0).sum())
num("AblConfigs", len(abl)); num("AblNeg", neg); num("AblSeeds", int(abl.seeds.iloc[0]))
num("AblAucGapLo", f(-abl.dauc.max(), 4)); num("AblAucGapHi", f(-abl.dauc.min(), 4))
num("AblAccAbsMax", f(abl.dacc.abs().max(), 1)); num("AblOnePatient", f(100 / 114, 1))
num("AblSignP", f"{2 * 0.5 ** len(abl):.4f}" if neg == len(abl) else "n/a")
first, last = abl.iloc[0], abl.iloc[-1]
num("AblVqcSLo", f(first.vqc_s, 3)); num("AblVqcSHi", f(last.vqc_s, 3)); num("AblMlpS", f(abl.mlp_s.mean(), 3))
with open(os.path.join(GEN, "tab_ablation.tex"), "w") as t:
    t.write("\\begin{tabular}{rrrrrrr}\n\\toprule\nQubits & Layers & Seeds & $\\Delta$ accuracy (points) & $\\Delta$ AUC & VQC s/epoch & Classical s/epoch \\\\\n\\midrule\n")
    for r in abl.itertuples():
        dacc, dauc = round(r.dacc, 2) + 0.0, round(r.dauc, 4) + 0.0  # + 0.0 turns -0.00 into +0.00
        t.write(f"{r.q} & {r.L} & {r.seeds} & {dacc:+.2f} & {dauc:+.4f} & {r.vqc_s:.3f} & {r.mlp_s:.4f} \\\\\n".replace("-", "$-$"))
    t.write("\\bottomrule\n\\end{tabular}\n")

# ================================================================ simulation cost (Section 6)
c = pd.concat([pd.read_csv(os.path.join(RES, "sim_cost.csv")), pd.read_csv(os.path.join(RES, "sim_cost_gpu.csv"))],
              ignore_index=True)
ok = c[c.status == "ok"].copy()
ok["mem"] = ok.gpu_device_mb.fillna(ok.delta_rss_mb)
T = ok.pivot(index="qubits", columns="method", values="time_s_median")
M = ok.pivot(index="qubits", columns="method", values="mem")
fails = c[c.status == "failed"]
fail_n = {r.method: int(r.qubits) for r in fails.itertuples()}
num("FailBpGpu", fail_n["backprop_gpu"]); num("FailAdjGpu", fail_n["adjoint_gpu"]); num("FailAdjCpu", fail_n["adjoint"])
num("MaxBpGpu", int(ok[ok.method == "backprop_gpu"].qubits.max())); num("MaxAdjGpu", int(ok[ok.method == "adjoint_gpu"].qubits.max()))
num("MaxBpCpu", int(ok[ok.method == "backprop"].qubits.max())); num("MaxAdjCpu", int(ok[ok.method == "adjoint"].qubits.max()))
num("MaxPsCpu", int(ok[ok.method == "pshift"].qubits.max()))
bg = ok[ok.method == "backprop_gpu"].set_index("qubits"); cb = ok[ok.method == "backprop"].set_index("qubits")
state = lambda n: 16 * 2**n * 16  # one batch of states: batch 16, complex128 (16 bytes per amplitude)
kfit_n = int(bg.index.max()); kfit = bg.gpu_peak_mb[kfit_n] * MiB / (kfit_n * state(kfit_n))
num("KFit", f(kfit, 2)); num("KFitN", kfit_n)
num("BpGpuAllocSixteen", f(bg.gpu_peak_mb[16] * MiB / 1e9, 2)); num("BpGpuAllocEighteen", f(bg.gpu_peak_mb[18] * MiB / 1e9, 2))
num("BpGpuGrowth", f(bg.gpu_peak_mb[18] / bg.gpu_peak_mb[16], 1))
for n in (18, 20):
    num(f"KCpu{WORD[n]}", f(cb.delta_rss_mb[n] * MiB / (n * state(n)), 2))
pred20 = kfit * 20 * state(20) / 1e9; meas20 = cb.delta_rss_mb[20] * MiB / 1e9
num("PredCpuTwenty", f(pred20, 2)); num("MeasCpuTwenty", f(meas20, 2)); num("PredErr", f((pred20 / meas20 - 1) * 100, 1))
num("BpGpuDevEighteen", f(M.backprop_gpu[18] * MiB / 1e9, 1)); num("AdjGpuDevTwentyTwo", f(M.adjoint_gpu[22] * MiB / 1e9, 1))
ag = ok[ok.method == "adjoint_gpu"].set_index("qubits"); base = ag.gpu_device_mb[ag.index.min()]
num("AdjGpuCopies", f"{(ag.gpu_device_mb[22] - base) * MiB / (2**22 * 16):.0f}")
num("BpCpuMemTwenty", f(meas20, 1)); num("AdjCpuMemTwenty", f(M.adjoint[20] * MiB / 1e9, 2))
num("AdjBpMemRatio", f"{M.backprop[20] / M.adjoint[20]:.0f}")
num("BpCpuSTwenty", f"{T.backprop[20]:.0f}"); num("AdjCpuSTwenty", f"{T.adjoint[20]:.0f}")
num("PsSFourteen", f(T.pshift[14], 1)); num("PsBpRatio", f"{T.pshift[14] / T.backprop[14]:.0f}")
num("AdjGpuSTwentyTwo", f"{T.adjoint_gpu[22]:.0f}")
num("GpuBpSlowSixteen", f(T.backprop_gpu[16] / T.backprop[16], 1))
num("GpuBpSlowEighteen", f"{(T.backprop_gpu[18] / T.backprop[18] - 1) * 100:.0f}")
num("GpuAdjFastEighteen", f(T.adjoint[18] / T.adjoint_gpu[18], 1)); num("GpuAdjFastTwenty", f(T.adjoint[20] / T.adjoint_gpu[20], 1))
bp_fastest = all(T.loc[n, "backprop"] <= T.loc[n, ["adjoint", "pshift"]].min() for n in T.index if pd.notna(T.loc[n, "backprop"]))
num("BpFastestOnCpu", "yes" if bp_fastest else "no")
ss = open(os.path.join(RES, "saved_states.txt")).read().split("\n")[1:]
ss = [l.split() for l in ss if l.strip()]
ent = {int(r[0]): (int(r[3]), float(r[4])) for r in ss if r[1] == "entangling"}
noc = {int(r[0]): int(r[4]) for r in ss if r[1] == "no"}
num("SavedKLo", f(min(v[1] for v in ent.values()), 2)); num("SavedKHi", f(max(v[1] for v in ent.values()), 2))
same_n = [n for n in ent if noc.get(n) == ent[n][0]]
num("SavedSameN", " and ".join(str(n) for n in sorted(same_n)))
env = json.load(open(os.path.join(RES, "environment.json")))
num("EnvCpu", env["cpu"].replace(" 32-Cores", "")); num("EnvGpu", env["gpu"].replace("NVIDIA GeForce ", ""))
num("EnvGpuMem", env["gpu_mem_gb"]); num("EnvRam", env["ram_gb"]); num("EnvTorch", env["torch"].replace("+", "{+}"))
num("EnvPennylane", env["pennylane"]); num("EnvPython", env["python"])

# cost appendix tables
order = ["backprop", "adjoint", "pshift", "backprop_gpu", "adjoint_gpu"]
head = {"backprop": "Backprop CPU", "adjoint": "Adjoint CPU", "pshift": "Param.-shift CPU",
        "backprop_gpu": "Backprop GPU", "adjoint_gpu": "Adjoint GPU"}


def cell_t(v):
    return "--" if pd.isna(v) else (f"{v * 1000:.1f} ms" if v < 1 else f"{v:.2f} s")


def cell_m(v):
    return "--" if pd.isna(v) else f"{v:.0f}"


for name, tab, fmt in (("tab_cost_time.tex", T, cell_t), ("tab_cost_mem.tex", M, cell_m)):
    with open(os.path.join(GEN, name), "w") as t:
        t.write("\\begin{tabular}{r" + "r" * len(order) + "}\n\\toprule\nQubits & " + " & ".join(head[m] for m in order) + " \\\\\n\\midrule\n")
        for q in tab.index:
            t.write(f"{q} & " + " & ".join(fmt(tab.loc[q, m]) if m in tab.columns else "--" for m in order) + " \\\\\n")
        t.write("\\bottomrule\n\\end{tabular}\n")
with open(os.path.join(GEN, "tab_cost_fail.tex"), "w") as t:
    why = {"backprop_gpu": "out of GPU memory", "adjoint_gpu": "out of GPU memory", "adjoint": "time limit (1200 s per point)"}
    t.write("\\begin{tabular}{lrl}\n\\toprule\nMethod & First failed size & Reason \\\\\n\\midrule\n")
    for r in fails.itertuples():
        t.write(f"{head[r.method]} & {int(r.qubits)} qubits & {why.get(r.method, str(r.error)[:40])} \\\\\n")
    t.write("\\bottomrule\n\\end{tabular}\n")

# ================================================================ figures
W = 6.3  # inch, A4 text width


def fig_dots(ax, data, heads, key, lo, hi, step, fmt, ref_line=None):
    for i, h in enumerate(heads):
        v = data[data["head"] == h][key].values * (100 if key == "acc" else 1)
        col = BLUE if h == "vqc" else GREY
        jitter = np.random.default_rng(i).uniform(-0.13, 0.13, len(v))
        ax.scatter(np.clip(v, lo, hi), i + jitter, s=12, color=col, alpha=0.45, linewidths=0, zorder=3)
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt="o", ms=5.5, color=col, lw=1.6, capsize=0, zorder=4)
        ax.text(hi + (hi - lo) * 0.03, i, fmt(v.mean()), va="center", fontsize=8, color=INK,
                fontweight="bold" if h == "vqc" else "normal")
    if ref_line is not None:
        ax.axvline(ref_line, color=INK2, lw=0.9)
    vq = data[data["head"] == "vqc"][key].mean() * (100 if key == "acc" else 1)
    ax.axvline(vq, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(lo, hi); ax.set_xticks(np.arange(lo, hi + 1e-9, step)); ax.set_ylim(len(heads) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)


# WDBC
heads6 = list(LABEL)
fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True, gridspec_kw={"wspace": 0.28})
fig_dots(axes[0], w, heads6, "acc", 90, 100, 2, lambda m: f"{m:.1f}%")
fig_dots(axes[1], w, heads6, "auc", 0.95, 1.0, 0.01, lambda m: f"{m:.3f}")
axes[0].set_yticks(range(len(heads6))); axes[0].set_yticklabels([LABEL[h] for h in heads6])
axes[0].set_title("Test accuracy (%)", loc="left", fontweight="bold"); axes[1].set_title("ROC AUC", loc="left", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig_wdbc.pdf")); plt.close(fig)

# images
fig, axes = plt.subplots(2, 2, figsize=(W, 3.6), gridspec_kw={"wspace": 0.28, "hspace": 0.55})
for r, (ds, name) in enumerate((("breastmnist", "BreastMNIST"), ("pneumoniamnist", "PneumoniaMNIST"))):
    d = img[ds]; z = np.load(os.path.join(ROOT, "data", f"{ds}.npz"))["test_labels"].reshape(-1)
    base_acc = 100 * max((z == 0).mean(), (z == 1).mean())
    fig_dots(axes[r, 0], d, HEADS4, "acc", 50, 100, 10, lambda m: f"{m:.1f}%", ref_line=base_acc)
    fig_dots(axes[r, 1], d, HEADS4, "auc", 0.4, 1.0, 0.1, lambda m: f"{m:.3f}", ref_line=0.5)
    # each row has its own y axis: the collapse counts differ between datasets
    axes[r, 0].set_yticks(range(4))
    axes[r, 0].set_yticklabels([f"{LABEL[h]}  ({int(d[d['head'] == h].c.sum())}/{d[d['head'] == h].seed.nunique()})" for h in HEADS4])
    axes[r, 1].set_yticks(range(4)); axes[r, 1].set_yticklabels([])
    axes[r, 0].set_title(f"{name}: test accuracy (%)", loc="left", fontweight="bold")
    axes[r, 1].set_title(f"{name}: ROC AUC", loc="left", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig_images.pdf")); plt.close(fig)

# ablation
fig, axes = plt.subplots(2, 1, figsize=(W, 3.5), sharex=True, gridspec_kw={"hspace": 0.35})
qs, Ls = sorted(abl.q.unique()), sorted(abl.L.unique()); bw = 0.22
alpha = {1: 0.35, 2: 0.65, 4: 1.0}
for ax, key, title in ((axes[0], "dacc", "$\\Delta$ test accuracy (points)"), (axes[1], "dauc", "$\\Delta$ ROC AUC")):
    if key == "dacc":
        ax.axhspan(-100 / 114, 100 / 114, color=GRID, lw=0, zorder=0)
        ax.text(-0.45, -100 / 114 + 0.04, "grey band: $\\pm$1 of 114 test patients", fontsize=7, color=INK2, ha="left", va="bottom")
    for j, L in enumerate(Ls):
        d = abl[abl.L == L].set_index("q").reindex(qs)
        ax.bar(np.arange(len(qs)) + (j - 1) * (bw + 0.03), d[key], bw, color=BLUE, alpha=alpha[L], lw=0,
               label=f"{L} layer{'s' if L > 1 else ''}", zorder=3)
    ax.axhline(0, color=INK2, lw=0.8); ax.set_title(title, loc="left", fontweight="bold"); ax.grid(axis="x", visible=False)
axes[0].legend(ncol=3, loc="upper left", fontsize=7.5)
axes[1].set_xticks(range(len(qs))); axes[1].set_xticklabels([f"{q} qubits" for q in qs])
fig.savefig(os.path.join(FIG, "fig_ablation.pdf")); plt.close(fig)

# cost
fig, axes = plt.subplots(2, 1, figsize=(W, 4.6), sharex=True, gridspec_kw={"hspace": 0.25})
style = {"backprop": (BLUE, "-", "Backprop, CPU"), "backprop_gpu": (BLUE, "--", "Backprop, GPU"),
         "adjoint": (ORANGE, "-", "Adjoint, CPU"), "adjoint_gpu": (ORANGE, "--", "Adjoint, GPU"),
         "pshift": (AQUA, "-", "Parameter-shift, CPU")}
for m, (col, ls, lab) in style.items():
    d = ok[ok.method == m].sort_values("qubits")
    mfc = "white" if ls == "--" else col
    axes[0].plot(d.qubits, d.time_s_median, ls=ls, color=col, lw=1.6, marker="o", ms=4, mfc=mfc, label=lab)
    if m != "pshift":
        dm = d[d.qubits >= 8]
        axes[1].plot(dm.qubits, dm.mem * MiB / 1e6, ls=ls, color=col, lw=1.6, marker="o", ms=4, mfc=mfc)
nn = np.arange(12, 21, 2)
axes[1].plot(nn, kfit * nn * 16 * 2.0**nn * 16 / 1e6, ls=":", color=INK2, lw=1.1)
axes[1].text(12.2, 2e4, f"dotted: backprop model, k = {kfit:.2f} states per qubit (fitted on the GPU at {kfit_n} qubits)",
             fontsize=7, color=INK2)
gpu_mb = env["gpu_mem_gb"] * 1e3
axes[1].axhline(gpu_mb, color=INK2, lw=0.9); axes[1].text(2.2, gpu_mb * 1.25, f"RTX 3050 memory, {env['gpu_mem_gb']} GB", fontsize=7, color=INK2)
for r in fails.itertuples():
    col = style[r.method][0]
    if "memory" in str(r.error).lower():
        axes[1].plot(r.qubits, gpu_mb, marker="x", color=col, ms=8, mew=2)
    else:
        axes[0].plot(r.qubits, 300, marker="x", color=col, ms=8, mew=2)
axes[0].set_yscale("log"); axes[1].set_yscale("log")
axes[0].set_ylabel("Time per training step (s)"); axes[1].set_ylabel("Extra memory (MB)")
axes[1].set_xlabel("Qubits"); axes[1].set_xticks(range(2, 27, 2))
handles = [Line2D([], [], color=c_, ls=l_, lw=1.6, marker="o", ms=4, mfc="white" if l_ == "--" else c_, label=lb)
           for c_, l_, lb in style.values()] + [Line2D([], [], color=INK2, marker="x", ls="none", ms=7, mew=2, label="first size that failed")]
axes[0].legend(handles=handles, loc="upper left", fontsize=7.5, ncol=2)
fig.savefig(os.path.join(FIG, "fig_cost.pdf")); plt.close(fig)

# ================================================================ write macros
with open(os.path.join(GEN, "numbers.tex"), "w") as t:
    t.write("% Generated by report/scripts/make_report_assets.py from results/*.csv. Do not edit by hand.\n")
    for k in sorted(N):
        t.write(f"\\newcommand{{\\{k}}}{{{N[k]}}}\n")
print(f"wrote {len(N)} numbers, {len(glob.glob(os.path.join(GEN, 'tab_*.tex')))} tables, "
      f"{len(glob.glob(os.path.join(FIG, 'fig_*.pdf')))} figures")
