"""Numbers and the table for the report's SkipStack section, read from a SkipStack checkout at commit 02fc458.

    python report/scripts/make_skipstack_assets.py [path/to/skip-stack]

Default path: ../skipstack_main_2026-12-04 next to this repository (a `git archive` of
https://github.com/RAJATABHA2201/skip-stack at 02fc458, the last commit on main up to 4 Dec 2026). To recreate it:
    git clone https://github.com/RAJATABHA2201/skip-stack && git -C skip-stack checkout 02fc458
Reads only committed result files (sim/system/out/*.json, sim/ptm65/README.md, docs/SkipStack_Results_and_Sources.pdf
via pdftotext) and skipstack/workload.py; nothing is re-simulated. One number is checked independently: the ReRAM
cell area of Llama-3-8B, recomputed from the model's dimensions and the published cell pitch.
Writes report/generated/ss_numbers.tex and report/generated/tab_ss_sparsity.tex.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SS = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "skipstack_main_2026-12-04"))
GEN = os.path.join(ROOT, "report", "generated")
COMMIT = "02fc458"
N: dict[str, str] = {}


def num(name, value):
    assert name.isalpha(), name
    N[name] = str(value)


def thousands(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


# ---- which commit is this?
stamp = os.path.join(SS, "SNAPSHOT_COMMIT.txt")
if os.path.exists(stamp):
    got = open(stamp).read().split()[0]
else:
    got = subprocess.run(["git", "-C", SS, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip()
if got != COMMIT:
    raise SystemExit(f"{SS} is at {got!r}, expected {COMMIT}")
num("SsCommit", COMMIT)

out = os.path.join(SS, "sim", "system", "out")

# ---- whole-model system run (RTL logic die + crossbar/DRAM die models), SmolLM2-135M
full = json.load(open(os.path.join(out, "system_full_ndie4.json")))
num("SsFullOutputs", thousands(full["result"]["gemv_outputs"])); num("SsFullErrors", full["result"]["errors"])
num("SsFullAttnMismatch", full["result"]["attn_mismatch"]); num("SsFullTokens", full["stimulus"]["tokens"])
num("SsFullSegments", thousands(full["stimulus"]["segments"]))

# ---- accuracy in the system's int8 arithmetic
acc = {}
for f in glob.glob(os.path.join(out, "system_accuracy_*.json")):
    d = json.load(open(f))
    if "wanda" in os.path.basename(f):
        continue
    acc[d["model"]] = d
sm = next(v for k, v in acc.items() if "SmolLM2" in k); tl = next(v for k, v in acc.items() if "TinyLlama" in k)
num("SsSmolPplFloat", f"{sm['ppl_float']:.2f}"); num("SsSmolPplInt", f"{sm['ppl_system_int8']:.2f}")
num("SsTinyPplFloat", f"{tl['ppl_float']:.2f}"); num("SsTinyPplInt", f"{tl['ppl_system_int8']:.2f}")

# ---- sparsity on vs off (same hardware, same tokens)
NAME = {"llama-2-7b_mtbench": ("Llama-2-7B", "MT-Bench"), "llama-3.1-8b_fixed1024-1024": ("Llama-3-8B", "1024/1024"),
        "llama-3.1-8b_mtbench": ("Llama-3-8B", "MT-Bench"), "llama-3.2-1b_fixed1024-1024": ("Llama-3.2-1B", "1024/1024"),
        "tinyllama-1.1b_fixed1024-1024": ("TinyLlama-1.1B", "1024/1024"), "smollm2-135m_fixed1024-1024": ("SmolLM2-135M", "1024/1024")}
rows = []
for key, (model, wl) in NAME.items():
    on = json.load(open(os.path.join(out, f"workload_{key}.json")))
    off = json.load(open(os.path.join(out, f"workload_{key}_nosparsity.json")))
    rows.append(dict(model=model, wl=wl, e_on=on["J_per_token"] * 1e3, e_off=off["J_per_token"] * 1e3,
                     t_on=on["tpot_ms"], t_off=off["tpot_ms"], adc=on["per_token"]["mean_adc_code"],
                     skip=on["per_token"]["conv_skip_fraction"], planes=on["per_token"]["planes_per_group"]))
es = [r["e_off"] / r["e_on"] for r in rows]; ts = [r["t_off"] / r["t_on"] for r in rows]
num("SsESaveLo", f"{min(es):.2f}"); num("SsESaveHi", f"{max(es):.2f}")
num("SsTSaveLo", f"{min(ts):.2f}"); num("SsTSaveHi", f"{max(ts):.2f}")
num("SsAdcLo", f"{min(r['adc'] for r in rows):.1f}"); num("SsAdcHi", f"{max(r['adc'] for r in rows):.1f}")
num("SsSkipLo", f"{100 * min(r['skip'] for r in rows):.0f}"); num("SsSkipHi", f"{100 * max(r['skip'] for r in rows):.0f}")
num("SsPlanesLo", f"{min(r['planes'] for r in rows):.1f}"); num("SsPlanesHi", f"{max(r['planes'] for r in rows):.1f}")
with open(os.path.join(GEN, "tab_ss_sparsity.tex"), "w") as t:
    t.write("\\begin{tabular}{llrrrrrr}\n\\toprule\n& & \\multicolumn{3}{c}{Energy (mJ per token)} & "
            "\\multicolumn{3}{c}{Time (ms per token)} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
            "Model & Workload & sparsity on & off & saved & on & off & saved \\\\\n\\midrule\n")
    for r in rows:
        t.write(f"{r['model']} & {r['wl']} & {r['e_on']:.2f} & {r['e_off']:.2f} & {r['e_off'] / r['e_on']:.2f}$\\times$ & "
                f"{r['t_on']:.3f} & {r['t_off']:.3f} & {r['t_off'] / r['t_on']:.2f}$\\times$ \\\\\n")
    t.write("\\bottomrule\n\\end{tabular}\n")

# ---- 65 nm re-simulation with the PTM cards (results table of sim/ptm65/README.md)
ptm = open(os.path.join(SS, "sim", "ptm65", "README.md")).read()
m = re.search(r"\| Column read, k = 32, random data \| ([\d.]+) pJ \| ([\d.]+) pJ", ptm)
num("SsPtmColumn", m.group(1)); num("SsSkyColumn", m.group(2))
m = re.search(r"\| SAR ADC, b = 1 / 2 / 3 / 4 / 5 / 6 bits \| [\d./ ]+?([\d.]+) pJ \| [\d./ ]+?([\d.]+) pJ", ptm)
num("SsPtmSar", m.group(1)); num("SsSkySar", m.group(2))

# ---- area (results brief, section 10) and an independent check of its cell part
brief = subprocess.run(["pdftotext", "-layout", os.path.join(SS, "docs", "SkipStack_Results_and_Sources.pdf"), "-"],
                       capture_output=True, text=True, check=True).stdout
m = re.search(r"Llama-3-8B\s+([\d,]+) \(([\d,]+) cells \+ ([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+(\d+)", brief)
silicon, cells, column, fp8, fp16, stacks = (int(x.replace(",", "")) for x in m.groups())
num("SsAreaSilicon", thousands(silicon)); num("SsAreaSiliconM", f"{silicon / 1e6:.1f}"); num("SsAreaCells", thousands(cells))
num("SsAreaColumn", thousands(column)); num("SsAreaFootEight", thousands(fp8)); num("SsAreaStacks", stacks)
num("SsAreaColumnRatio", f"{column / cells:.2f}")
sys.path.insert(0, SS)
from skipstack.workload import MODELS  # noqa: E402  (model dimensions, as used by footprint.py)

cfg = MODELS["llama-3.1-8b"]  # same dimensions as Llama-3-8B (the checkpoint the workload runs use)
weights = cfg.linear_params + cfg.lm_head_params
cell_um2 = 2.335 * 3.41  # SkyWater 1T1R pitch, footprint.py
check = weights * 8 * cell_um2 / 1e6  # 8 cells per weight: four 2-bit slices x differential pair
num("SsCheckWeightsB", f"{weights / 1e9:.2f}"); num("SsCheckCells", thousands(round(check)))
num("SsCheckDiff", f"{abs(check / cells - 1) * 100:.2f}")
num("SsCellUm", f"{cell_um2:.2f}")

with open(os.path.join(GEN, "ss_numbers.tex"), "w") as t:
    t.write(f"% Generated by report/scripts/make_skipstack_assets.py from SkipStack commit {COMMIT}. Do not edit.\n")
    for k in sorted(N):
        t.write(f"\\newcommand{{\\{k}}}{{{N[k]}}}\n")
print(f"wrote {len(N)} SkipStack numbers; cell-area check {check:,.0f} vs {cells:,} mm2 ({N['SsCheckDiff']} % apart)")
