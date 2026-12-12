"""Run the whole study end to end and write results/SUMMARY.md + figures.

    python run_all.py --quick                 # 2-3 minute smoke test: checks everything runs
    python run_all.py                         # full CPU study (WDBC benchmark, ablation, cost sweep)
    python run_all.py --images                # + download and run BreastMNIST / PneumoniaMNIST
    python run_all.py --gpu                   # + GPU cost methods on the RTX 3050 (experimental)
    python run_all.py --only cost --gpu       # just one stage: benchmark | ablation | images | cost | report

Stages run in this order: environment -> benchmark -> ablation -> images -> cost -> report.
The cost sweep runs last and alone because it measures time; don't use the machine heavily meanwhile.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(cmd: list[str], log: str | None = None, wait: bool = True):
    print("\n$ " + " ".join(cmd), flush=True)
    if not wait:
        f = open(log, "w") if log else None
        return subprocess.Popen(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        raise SystemExit(f"stage failed: {' '.join(cmd)}")


def main():
    cores = os.cpu_count() or 1
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny settings to check that every stage runs")
    ap.add_argument("--only", choices=["benchmark", "ablation", "images", "cost", "report"])
    ap.add_argument("--images", action="store_true", help="also run the MedMNIST image datasets")
    ap.add_argument("--gpu", action="store_true", help="also run GPU methods in the cost sweep")
    ap.add_argument("--threads", type=int, default=min(8, cores), help="threads per training process")
    ap.add_argument("--jobs", type=int, default=max(1, min(12, cores // 8)),
                    help="ablation configurations run in parallel (each with --threads threads)")
    ap.add_argument("--cost_threads", type=int, default=min(16, cores), help="threads for the cost sweep")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    want = (lambda s: a.only == s) if a.only else (lambda s: s != "images" or a.images)
    t_start = time.time()

    sys.path.insert(0, HERE)
    from hqml import env
    machine = env.describe()
    json.dump(machine, open(os.path.join(a.out, "environment.json"), "w"), indent=2)
    print("machine:", json.dumps(machine, indent=2))

    seeds = ["0"] if a.quick else [str(s) for s in range(10)]
    epochs = ["--epochs", "3"] if a.quick else []
    th = ["--threads", str(a.threads), "--out", a.out]

    if want("benchmark"):
        run([PY, "run_benchmark.py", "--dataset", "wdbc", "--seeds", *seeds, *epochs, *th])

    if want("ablation"):
        grid = [(4, 1)] if a.quick else [(q, L) for q in (2, 4, 6, 8) for L in (1, 2, 4)]
        aseeds = ["0"] if a.quick else ["0", "1", "2", "3", "4"]
        procs = []
        for q, L in grid:
            cmd = [PY, "run_benchmark.py", "--dataset", "wdbc", "--seeds", *aseeds, *epochs, "--heads", "vqc",
                   "mlp_matched", "--qubits", str(q), "--layers", str(L), "--no_refs", "--tag", f"_abl_q{q}_L{L}", *th]
            procs.append((cmd, run(cmd, os.path.join(a.out, "logs", f"ablation_q{q}_L{L}.log"), wait=False)))
            while sum(p.poll() is None for _, p in procs) >= a.jobs:
                time.sleep(2)
        for cmd, p in procs:
            if p.wait() != 0:
                raise SystemExit(f"ablation run failed: {' '.join(cmd)} (see {a.out}/logs)")
        print(f"ablation: {len(grid)} configurations done "
              f"(timings are approximate: {a.jobs} ran in parallel)")

    if want("images"):
        run([PY, "download_data.py"])
        iseeds = ["0"] if a.quick else ["0", "1", "2", "3", "4"]
        for ds, ep in (("breastmnist", "60"), ("pneumoniamnist", "30")):
            run([PY, "run_benchmark.py", "--dataset", ds, "--seeds", *iseeds,
                 *(epochs or ["--epochs", ep]), *th])

    if want("cost"):
        quick = ["--max_qubits", "6", "--reps", "1"] if a.quick else []
        run([PY, "run_cost.py", "--threads", str(a.cost_threads), *quick, "--out", os.path.join(a.out, "sim_cost.csv")])
        if a.gpu:
            run([PY, "run_cost.py", "--methods", "backprop_gpu", "adjoint_gpu", "--threads", str(a.cost_threads),
                 *quick, "--out", os.path.join(a.out, "sim_cost_gpu.csv")])

    if want("report") or not a.only:
        run([PY, "report.py", "--results", a.out])
    print(f"\nall done in {(time.time() - t_start) / 60:.1f} min. Open {a.out}/SUMMARY.md")


if __name__ == "__main__":
    main()
