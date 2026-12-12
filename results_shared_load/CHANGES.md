# Changes made to run the study on the lab workstation

Machine: AMD Ryzen Threadripper 9970X (32 cores / 64 threads), 32.7 GB RAM, NVIDIA GeForce RTX 3050 **6 GB**
(6.08 GB reported by CUDA), RHEL 9, Python 3.12.16, PyTorch 2.15.0+cu132, PennyLane 0.45.1,
pennylane-lightning(-gpu) 0.45.0. Full description in `environment.json`.

The methodology is unchanged: same seeds, splits, epochs (100, patience 15; images 60 / 30), learning rate 5e-3,
batch 32, 4 qubits / 2 layers for the main benchmark, batch 16 / 2 layers for the cost sweep.

## Environment
- Used the existing `~/qnn-env` virtualenv (already had CUDA PyTorch 2.15, PennyLane 0.45.1 and
  pennylane-lightning-gpu 0.45.0) instead of a new `.venv`. Added `psutil`, `medmnist` (and its dependencies) and
  `nvidia-ml-py`; nothing already installed was upgraded or downgraded.

## Code changes
1. **`backprop_gpu` / `--torch_device cuda` crashed** with `RuntimeError: Expected all tensors to be on the same
   device ... cuda:0 and cpu` inside PennyLane's `default.qubit` (`_prepare_batched_params`): PennyLane 0.45 builds
   the initial |0...0> state on the CPU. Fix (`hqml/models.py`, `make_vqc_layer(start_state_device=...)`): when the
   circuit runs on CUDA tensors it starts with `qml.StatePrep(|0...0>)` created on the GPU, in complex128 (the dtype
   `default.qubit` uses on the CPU). The circuit is mathematically unchanged. Checked against the CPU path at 4 and
   8 qubits: outputs agree to 3e-7, input gradients to 5e-7, weight gradients to 4e-6 (float32 rounding).
   `run_cost.py` uses it for `backprop_gpu`; `run_benchmark.py` uses it when `--torch_device cuda`.
2. **GPU memory of `adjoint_gpu` was not measured.** `lightning.gpu` allocates outside PyTorch, so
   `torch.cuda.max_memory_allocated()` reports nothing and the old report fell back to host RSS. `run_cost.py` now
   samples device memory with NVML every 2 ms during the warm-up step of each GPU point (new column
   `gpu_device_mb` = peak used on the GPU minus the level before the process touched it; includes the CUDA context).
   The sampler runs in a separate process: a first version used a thread, and because `lightning.gpu`'s C++ calls
   hold the GIL it only saw memory between calls (153 MiB instead of 718 MiB for `adjoint_gpu` at 20 qubits). The GPU
   sweep was rerun with the process-based sampler; `backprop_gpu` readings were unchanged (846 vs 843 MiB at 16).
   The timed steps run without the sampler. The sampler's child process now discards its stderr: in the rerun, the
   failing `backprop_gpu` 20-qubit point recorded the child's `BrokenPipeError` instead of the real error. That one
   point was run again on its own (`--min_qubits 20 --max_qubits 20`), and its error text in `sim_cost_gpu.csv` was
   replaced with the real one (`torch.OutOfMemoryError: CUDA out of memory`); status and other columns unchanged.
3. **`report.py`** shows host memory and GPU memory in separate columns, and plots GPU memory for the `*_gpu`
   methods (device memory from NVML, falling back to PyTorch's allocator peak). The dashed
   line and table column formerly called "backprop model" are now labelled as the (1+2L)·n upper bound.

## How the runs were made (shared machine)
- Every stage ran inside a user cgroup with `MemoryMax=12G, MemorySwapMax=0` (systemd-run --user --scope), so an
  out-of-memory point is killed cleanly instead of pushing the shared machine into swap. About 16 GB of the 32 GB
  was free at the time. The cost sweep adds `OOMPolicy=continue`: with systemd's default policy the first CPU run
  was stopped as a whole when backprop at 20 qubits hit the cap, so the CPU sweep was rerun. A CPU point that fails
  is therefore limited by this 12 GiB cap, not by the workstation's 32.7 GB.
- Cost sweep: run at the user's request while the 10 Spectre jobs were still running (load average about 11 on 64
  threads, sampled every 30 s in `logs/cost_load.log` and `logs/cost_cpu_load.log`), with the CPU and GPU sweeps
  running at the same time. Absolute times are therefore somewhat pessimistic; the scaling with qubit count and the
  out-of-memory limits are not affected.
- Ablation: 4 configurations in parallel (`--jobs 4`, default would be 8) with 8 threads each, to leave cores
  for other users. Timings in the ablation are approximate (parallel jobs), as before.
- The WDBC benchmark, ablation and image runs ran while 10 Cadence Spectre simulations (another project of the same
  user) and one long single-core job of another user were running (load average 11-31 on 64 threads). This affects
  seconds-per-epoch numbers somewhat, not accuracy.
- MedMNIST files came from the Zenodo record (https://zenodo.org/records/10519652). The first attempt for each file
  was cut off by the server; the retry completed and both files match the MD5 checksums published in `medmnist`
  (checked by hand, because the fallback path in `download_data.py` does not check them).

## Agreement with the reference run (2-core cloud CPU)
- WDBC benchmark: all 60 rows (6 models x 10 seeds) have identical accuracy, AUC and epochs run.
- Ablation: 117 of 120 runs identical; 3 differ by floating-point effects (q2/L1 and q4/L1 mlp_matched: AUC +3e-4
  and +2e-4; q8/L2 vqc seed 3: one test patient, AUC -0.002). The q8/L2 mean accuracy gap moves from +1.23 to
  +1.40 points.
- Wilcoxon p-values in SUMMARY.md differ slightly from the reference SUMMARY (e.g. 0.047 -> 0.055) although the data
  are identical: the SciPy version here handles ties/zero differences differently. Paired t-tests are identical.

## Observation, not a change: collapsed image runs
14 of 40 image runs ended with an (almost) constant output: AUC 0.47-0.52, every test image assigned to the larger
class (BreastMNIST: all benign; PneumoniaMNIST: all pneumonia). Per head: vqc 0+1, vqc_noent 3+0, mlp_matched 3+4,
none 3+0 (BreastMNIST + PneumoniaMNIST). The methodology was kept fixed (no class weights, shared lr 5e-3, early
stopping on validation loss), so these runs are reported as they are. The cause was not investigated.

## Report corrections that came from this machine
- The RTX 3050 here is the 6 GB model (6.08 GB, 96-bit bus, 7001 MHz memory clock, so 168 GB/s peak from CUDA device
  properties), not the 8 GB / 224 GB/s card the first draft assumed.
- The backprop memory bound (1 + 2L)·n saved states (k = 5 per qubit) overestimates: PyTorch's allocator peak on the
  GPU gives k = 2.28 at 18 qubits (2.32 at 16, 2.36 at 14), and the CPU's extra RSS gives 2.32 at 18 and 2.26 at 20.
  The report now uses the bound plus the measured k.
