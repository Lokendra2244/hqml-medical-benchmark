# Reference results

These CSVs are the runs behind the first draft of the independent-study report.
Use them only to compare against your own runs in `results/`; the report should be updated
with the numbers from your machine.

**Machine:** cloud VM, 2-core Intel Xeon @ 2.10 GHz, 7 GB RAM, no GPU.
**Software:** Python 3.13, PyTorch 2.15.0 (CPU execution), PennyLane 0.45.1, scikit-learn 1.9.1.
**Date:** 7 December 2026.

| File | What |
| --- | --- |
| `wdbc_benchmark.csv` | 4 heads + logistic regression + SVM, 10 seeds |
| `wdbc_benchmark_abl_q*_L*.csv` | ablation, vqc vs mlp_matched, 5 seeds each |
| `sim_cost.csv` | cost sweep, batch 16, 2 layers, 3 reps per point (backprop 2-16, adjoint 2-18, parameter-shift 2-14 qubits) |

Notes
- Accuracy/AUC should match yours closely for the same seeds (small floating-point differences are possible
  across CPUs and library versions). Timings will NOT match: your Threadripper and RTX 3050 are much faster.
- In the ablation, the 6-qubit / 4-layer timings overlapped with another job and are not reliable.
- `delta_rss_mb` in `sim_cost.csv` is measured from a slightly different baseline than the new `run_cost.py`
  (which takes the baseline after all imports), so compare memory growth, not absolute values.
- The adjoint method was stopped at 18 qubits (20 qubits took several minutes per step on 2 cores).
