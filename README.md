# Hybrid classical-quantum classifier on medical data: a parameter-matched benchmark

Code, results and report for the independent study *Implementing a Hybrid Classical-Quantum Machine Learning Model on
Medical Data* (IIIT Hyderabad, advisor Prof. Priyesh Shukla), by Lokendra Singh Kanawat.

A classical encoder feeds a 4-qubit variational quantum circuit (VQC). The VQC is compared with heads of matched size
that share the same encoder and readout (the same circuit without entanglement, a classical MLP with matched parameters,
and no head), on the Wisconsin Diagnostic Breast Cancer data and on BreastMNIST and PneumoniaMNIST. The time and memory
needed to train the quantum layer in simulation are then measured on a CPU and a GPU for three gradient methods.

- **Report:** `report/main.tex` (LaTeX source; `report/main.pdf` once compiled). Every number, table and figure in it is
  generated from `results/*.csv` by `report/scripts/make_report_assets.py`.
- **Results:** `results/SUMMARY.md` (tables) and the CSVs next to it. `results/CHANGES.md` records every deviation from
  the original protocol and why.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt          # exact versions used (Linux x86_64, CUDA build of PyTorch 2.15.0)
python download_data.py                       # BreastMNIST and PneumoniaMNIST from Zenodo, MD5-checked
python -m hqml.env                            # prints the machine; results/environment.json has the one used here

python run_all.py --only benchmark            # WDBC: 4 heads + logistic regression + SVM, 10 seeds
python run_all.py --only ablation --jobs 1    # 2-8 qubits x 1-4 layers, 5 seeds, one configuration at a time
python run_all.py --only images               # BreastMNIST (60 epochs) and PneumoniaMNIST (30 epochs), 5 seeds
python run_cost.py --threads 16 --out results/sim_cost.csv                                   # CPU cost sweep
python run_cost.py --methods backprop_gpu adjoint_gpu --threads 16 --out results/sim_cost_gpu.csv   # GPU cost sweep
python extra/saved_states.py > results/saved_states.txt   # which gates make backprop store a state
python report.py                              # results/SUMMARY.md and results/figures/
python report/scripts/make_report_assets.py   # report/generated/*.tex and report/figures/*.pdf
# Section 10 (SkipStack, a separate project) reads a checkout of https://github.com/RAJATABHA2201/skip-stack at 02fc458:
git clone https://github.com/RAJATABHA2201/skip-stack ../skipstack_main_2026-12-04 && git -C ../skipstack_main_2026-12-04 checkout 02fc458
python report/scripts/make_skipstack_assets.py
```

Compile the report with any LaTeX distribution (`cd report && latexmk -pdf main.tex`, or `tectonic main.tex`) or upload the `report/` folder
to Overleaf. Run the timing stages only on an otherwise idle machine; accuracy and AUC do not depend on load, timings do.
Each stage was run under a memory cap (`systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -p
OOMPolicy=continue ...`) on a shared workstation; see `results/CHANGES.md`.

## Layout

```text
hqml/                 data loaders, models (VQC head and controls), training loop, machine description
run_benchmark.py      one dataset, several heads and seeds -> results/<dataset>_benchmark*.csv
run_all.py            runs the stages in order
run_cost.py           time and memory of one VQC training step vs qubit count, per gradient method
report.py             results/SUMMARY.md and PNG figures from the CSVs
analyze.py            paired t / Wilcoxon tests across seeds
extra/saved_states.py counts the full states autograd keeps for the backward pass, with and without CNOTs
results/              final results (clean run on an otherwise idle workstation), logs and CHANGES.md
results_shared_load/  an earlier run made while other jobs were running: same accuracies, superseded timings
reference_results/    first run on a 2-core cloud CPU (WDBC only), used as a reproducibility check
sparx/                setup and run scripts for the lab's DGX Spark (prepared, not yet run)
report/               LaTeX report, bibliography, generated tables/numbers and figures
```

## Data and licences

- **WDBC**: Wolberg, Mangasarian, Street and Street, *Breast Cancer Wisconsin (Diagnostic)*, UCI Machine Learning
  Repository (1993), doi:10.24432/C5DW2B, CC BY 4.0; introduced in Street, Wolberg and Mangasarian, Proc. SPIE 1905
  (1993). Loaded from the copy bundled with scikit-learn.
- **BreastMNIST, PneumoniaMNIST**: MedMNIST v2 (Yang et al., Scientific Data 10, 41, 2023; Yang, Shi and Ni, ISBI 2021),
  files from the MedMNIST+ Zenodo record doi:10.5281/zenodo.10519652, CC BY 4.0. Source images: Al-Dhabyani et al.,
  Data in Brief 28, 104863 (2020) and Kermany et al., Cell 172, 1122-1131 (2018) / Mendeley Data doi:10.17632/rscbjbr9sj.3.
  The `.npz` files are not stored here; `download_data.py` fetches them.

Full references are in `report/references.bib`. To collect the cited papers' PDFs for proofreading (run it on a machine with your institute's
network access): `python tools/fetch_reference_pdfs.py` (open-access copies automatically; `--open` opens the rest in
the browser; `--check` and `--zip` afterwards).

## Use of AI tools

Claude Opus 5.5 (Anthropic), used through Claude Code, assisted with this work: debugging the GPU code paths, running
and monitoring the experiments, writing analysis and figure scripts, checking literature claims against their sources,
and drafting the report text. All results come from the code and result files in this repository.
