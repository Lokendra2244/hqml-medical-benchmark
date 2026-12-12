"""Classical simulation cost of the VQC head: time and memory of one training step vs qubit count.

Each (method, n_qubits) point runs in its own subprocess, so peak memory is isolated and an
out-of-memory crash only ends that method's sweep (the failure is recorded as a row: that IS the
qubit limit of the machine).

methods
  backprop      CPU  default.qubit, PyTorch autograd through the state vector (stores every gate's state)
  adjoint       CPU  lightning.qubit, adjoint differentiation (C++/OpenMP, a few state copies)
  pshift        CPU  default.qubit, parameter-shift rule (2 extra circuit runs per parameter)
  backprop_gpu  GPU  default.qubit with CUDA tensors (experimental; needs PennyLane GPU support for torch)
  adjoint_gpu   GPU  lightning.gpu, adjoint (needs `pip install pennylane-lightning-gpu`, Linux + CUDA 12)

Run this on an otherwise idle machine. Examples
    python run_cost.py                                   # CPU methods, writes results/sim_cost.csv
    python run_cost.py --methods backprop_gpu adjoint_gpu --out results/sim_cost_gpu.csv
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

METHODS = {
    "backprop": ("default.qubit", "backprop", "cpu"),
    "adjoint": ("lightning.qubit", "adjoint", "cpu"),
    "pshift": ("default.qubit", "parameter-shift", "cpu"),
    "backprop_gpu": ("default.qubit", "backprop", "cuda"),
    "adjoint_gpu": ("lightning.gpu", "adjoint", "cpu"),  # lightning.gpu takes CPU tensors, simulates on GPU
}
DEFAULT_MAX = {"backprop": 20, "adjoint": 22, "pshift": 14, "backprop_gpu": 22, "adjoint_gpu": 26}


_SAMPLER_CHILD = r"""
import os, sys, threading, time
def nvml():
    import pynvml
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    pynvml.nvmlDeviceGetMemoryInfo(h)  # raises NVMLError_NotSupported on unified-memory GPUs (DGX Spark GB10)
    return lambda: pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
def meminfo():  # unified memory: GPU allocations are system memory, so read the system-wide figure
    def used():
        m = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1); m[k] = int(v.split()[0])
        return (m["MemTotal"] - m["MemAvailable"]) / 1024
    return used
used, src = None, "meminfo"
if os.environ.get("HQML_MEM_SOURCE") != "meminfo":
    try:
        used, src = nvml(), "nvml"
    except Exception:
        used = None
if used is None:
    used = meminfo()
base = peak = used(); stop = threading.Event()
print("ready", base, src, flush=True)
sys.stdin.readline()  # "go": track the peak from here on
def run():
    global peak
    while not stop.is_set():
        peak = max(peak, used()); time.sleep(float(sys.argv[1]))
t = threading.Thread(target=run, daemon=True); t.start()
sys.stdin.readline(); stop.set(); t.join(); peak = max(peak, used())
print(peak, flush=True)
"""


class DeviceMemorySampler:
    """Peak GPU memory in use above its level when this object was made (before this process creates a CUDA context).

    Source "nvml": memory used on GPU 0, whole device (needed for lightning.gpu, which allocates outside PyTorch).
    Source "meminfo": on unified-memory GPUs (DGX Spark GB10) NVML cannot report GPU memory, so the system-wide
    MemTotal - MemAvailable is used instead; it also moves with other processes, so it is noisier.
    Sampling runs in a separate process (lightning.gpu's C++ calls hold the GIL), every 2 ms, and only between
    start() and stop(), i.e. during the warm-up step, never the timed ones. Its stderr is discarded so that a crash of
    the measured step is reported with its own error.
    """

    def __init__(self, interval: float = 0.002):
        self._proc = subprocess.Popen([sys.executable, "-c", _SAMPLER_CHILD, str(interval)], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        _, base, self.source = self._proc.stdout.readline().split()
        self.base = float(base)

    def start(self):
        self._proc.stdin.write("go\n"); self._proc.stdin.flush()

    def stop(self) -> float:
        out, _ = self._proc.communicate("stop\n", timeout=60)
        return float(out.strip().splitlines()[-1]) - self.base


def single(method: str, n: int, layers: int, batch: int, reps: int) -> dict:
    import torch
    from hqml import env
    from hqml.models import make_vqc_layer

    dev, diff, tdev = METHODS[method]
    torch.set_num_threads(int(os.environ.get("HQML_THREADS", os.cpu_count() or 1)))
    base_rss = env.peak_rss_mb()
    sampler = None
    if method.endswith("_gpu"):  # baseline before this process creates a CUDA context
        try:
            sampler = DeviceMemorySampler()
        except Exception:  # nvidia-ml-py missing: leave gpu_device_mb empty
            sampler = None
    layer = make_vqc_layer(n, layers, True, device=dev, diff_method=diff,
                           start_state_device="cuda" if tdev == "cuda" else None).to(tdev)
    x = (torch.rand(batch, n) * 3.14159).to(tdev)
    gpu = tdev == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()

    def step():
        layer.zero_grad()
        out = layer(x)
        out.sum().backward()
        if gpu:
            torch.cuda.synchronize()

    if sampler:
        sampler.start()
    step()  # warm-up (device memory is sampled here only, so the timed steps carry no sampling overhead)
    gpu_device_mb = sampler.stop() if sampler else None
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); step(); times.append(time.perf_counter() - t0)
    n_params = layers * n * 3
    row = {"method": method, "qubits": n, "layers": layers, "batch": batch, "params": n_params, "status": "ok",
           "time_s_median": statistics.median(times), "time_s_min": min(times), "reps": reps,
           "peak_rss_mb": env.peak_rss_mb(), "delta_rss_mb": env.peak_rss_mb() - base_rss,
           "gpu_peak_mb": torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
           "gpu_device_mb": gpu_device_mb,
           "gpu_mem_source": sampler.source if sampler else None,
           "statevector_mb_per_sample": (2 ** n) * 16 / 2**20,
           "model_backprop_mb": (1 + 2 * layers) * n * batch * (2 ** n) * 16 / 2**20,
           "circuit_runs_per_step": 2 * n_params + 1 if method == "pshift" else 1}
    row.update({k: v for k, v in env.describe().items() if k in ("cpu", "logical_cores", "gpu", "gpu_mem_gb")})
    row["threads"] = int(os.environ.get("HQML_THREADS", 0))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", nargs=2, metavar=("METHOD", "N"))
    ap.add_argument("--methods", nargs="+", default=["backprop", "adjoint", "pshift"], choices=list(METHODS))
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--min_qubits", type=int, default=2)
    ap.add_argument("--max_qubits", type=int, default=0, help="0 = per-method default (see DEFAULT_MAX)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="torch + OpenMP threads per point")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per point before it is recorded as a timeout")
    ap.add_argument("--out", default="results/sim_cost.csv")
    a = ap.parse_args()

    if a.single:
        print(json.dumps(single(a.single[0], int(a.single[1]), a.layers, a.batch, a.reps)))
        return

    import pandas as pd
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    child_env = dict(os.environ, HQML_THREADS=str(a.threads), OMP_NUM_THREADS=str(a.threads))
    rows = []
    for method in a.methods:
        nmax = a.max_qubits or DEFAULT_MAX[method]
        for n in range(a.min_qubits, nmax + 1, 2):
            cmd = [sys.executable, os.path.abspath(__file__), "--single", method, str(n), "--layers", str(a.layers),
                   "--batch", str(a.batch), "--reps", str(a.reps)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, cwd=here, env=child_env, timeout=a.timeout)
                line = [l for l in r.stdout.splitlines() if l.startswith("{")]
                ok = r.returncode == 0 and line
                err = "" if ok else (r.stderr.strip().splitlines() or ["exit code %d" % r.returncode])[-1][:200]
            except subprocess.TimeoutExpired:
                ok, err = False, f"timeout after {a.timeout}s"
            if not ok:
                print(f"{method:12s} n={n:2d}  FAILED: {err}", flush=True)
                rows.append({"method": method, "qubits": n, "layers": a.layers, "batch": a.batch, "status": "failed",
                             "error": err})
                pd.DataFrame(rows).to_csv(a.out, index=False)
                break  # larger n will fail too
            row = json.loads(line[-1]); rows.append(row)
            mem = row.get("gpu_device_mb") or row.get("gpu_peak_mb") or row["delta_rss_mb"]
            print(f"{method:12s} n={n:2d}  {row['time_s_median']*1e3:11.1f} ms/step   extra memory {mem:9.1f} MiB",
                  flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
