# HQML benchmark summary

Machine: os = Linux-7.2.3-1.el9.elrepo.x86_64-x86_64-with-glibc2.34, python = 3.12.16, cpu = AMD Ryzen Threadripper 9970X 32-Cores, logical_cores = 64, ram_gb = 32.7, torch = 2.15.0+cu132, cuda_available = True, gpu = NVIDIA GeForce RTX 3050, gpu_mem_gb = 6.08, pennylane = 0.45.1

## Main benchmark: breastmnist

5 seeds. Mean ± SD on the held-out test set.

| Model | Accuracy (%) | ROC AUC | F1 | Sensitivity | Specificity | Params | s/epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid VQC (entangling) | 82.3 ± 2.1 | 0.794 ± 0.024 | 0.626 ± 0.039 | 0.552 ± 0.064 | 0.923 ± 0.038 | 26529 | 0.111 |
| VQC, no entanglement | 76.2 ± 4.2 | 0.613 ± 0.182 | 0.244 ± 0.334 | 0.224 ± 0.307 | 0.960 ± 0.055 | 26529 | 0.102 |
| Classical head, matched params | 74.9 ± 4.4 | 0.593 ± 0.131 | 0.131 ± 0.268 | 0.105 ± 0.221 | 0.986 ± 0.023 | 26527 | 0.032 |
| No head | 76.2 ± 4.2 | 0.624 ± 0.170 | 0.229 ± 0.315 | 0.195 ± 0.274 | 0.970 ± 0.049 | 26505 | 0.030 |

### Paired comparisons (hybrid VQC minus each model, same split per seed)

| VQC vs | Δ accuracy, points [95% CI] | p (paired t) | p (Wilcoxon) | Δ AUC [95% CI] | p (paired t) |
| --- | --- | --- | --- | --- | --- |
| VQC, no entanglement | +6.15 [+1.10, +11.21] | 0.028 | 0.125 | +0.1802 [-0.0494, +0.4097] | 0.095 |
| Classical head, matched params | +7.44 [+0.17, +14.70] | 0.047 | 0.125 | +0.2008 [+0.0320, +0.3695] | 0.030 |
| No head | +6.15 [+0.77, +11.54] | 0.034 | 0.062 | +0.1698 [-0.0453, +0.3850] | 0.093 |

![accuracy and AUC](figures/fig_accuracy_auc_breastmnist.png)

## Main benchmark: pneumoniamnist

5 seeds. Mean ± SD on the held-out test set.

| Model | Accuracy (%) | ROC AUC | F1 | Sensitivity | Specificity | Params | s/epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid VQC (entangling) | 80.3 ± 10.1 | 0.855 ± 0.186 | 0.866 ± 0.055 | 0.992 ± 0.008 | 0.487 ± 0.278 | 26529 | 0.911 |
| VQC, no entanglement | 85.4 ± 1.7 | 0.933 ± 0.025 | 0.894 ± 0.011 | 0.990 ± 0.003 | 0.627 ± 0.043 | 26529 | 0.828 |
| Classical head, matched params | 66.5 ± 9.0 | 0.584 ± 0.187 | 0.791 ± 0.048 | 0.998 ± 0.003 | 0.110 ± 0.247 | 26527 | 0.227 |
| No head | 83.9 ± 0.9 | 0.921 ± 0.020 | 0.885 ± 0.006 | 0.994 ± 0.005 | 0.580 ± 0.017 | 26505 | 0.209 |

### Paired comparisons (hybrid VQC minus each model, same split per seed)

| VQC vs | Δ accuracy, points [95% CI] | p (paired t) | p (Wilcoxon) | Δ AUC [95% CI] | p (paired t) |
| --- | --- | --- | --- | --- | --- |
| VQC, no entanglement | -5.13 [-17.91, +7.65] | 0.328 | 0.312 | -0.0787 [-0.3043, +0.1468] | 0.387 |
| Classical head, matched params | +13.72 [+0.30, +27.14] | 0.047 | 0.125 | +0.2708 [-0.0151, +0.5567] | 0.058 |
| No head | -3.65 [-15.46, +8.15] | 0.439 | 1.000 | -0.0664 [-0.2974, +0.1646] | 0.470 |

![accuracy and AUC](figures/fig_accuracy_auc_pneumoniamnist.png)

## Main benchmark: wdbc

10 seeds. Mean ± SD on the held-out test set.

| Model | Accuracy (%) | ROC AUC | F1 | Sensitivity | Specificity | Params | s/epoch | Reference acc (%) | Reference AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid VQC (entangling) | 96.1 ± 1.7 | 0.984 ± 0.015 | 0.946 ± 0.026 | 0.934 ± 0.049 | 0.976 ± 0.020 | 593 | 0.056 | 96.1 | 0.984 |
| VQC, no entanglement | 96.8 ± 1.8 | 0.990 ± 0.008 | 0.957 ± 0.025 | 0.946 ± 0.037 | 0.982 ± 0.019 | 593 | 0.049 | 96.8 | 0.990 |
| Classical head, matched params | 96.3 ± 1.9 | 0.993 ± 0.005 | 0.950 ± 0.027 | 0.939 ± 0.041 | 0.978 ± 0.020 | 591 | 0.004 | 96.3 | 0.993 |
| No head | 96.1 ± 2.1 | 0.992 ± 0.004 | 0.946 ± 0.030 | 0.932 ± 0.047 | 0.978 ± 0.019 | 569 | 0.003 | 96.1 | 0.992 |
| Logistic regression | 97.4 ± 1.3 | 0.994 ± 0.004 | 0.964 ± 0.019 | 0.943 ± 0.037 | 0.992 ± 0.010 | 31 | — | 97.4 | 0.994 |
| SVM (RBF kernel) | 97.3 ± 1.5 | 0.995 ± 0.004 | 0.963 ± 0.020 | 0.955 ± 0.023 | 0.983 ± 0.013 | — | — | 97.3 | 0.995 |

### Paired comparisons (hybrid VQC minus each model, same split per seed)

| VQC vs | Δ accuracy, points [95% CI] | p (paired t) | p (Wilcoxon) | Δ AUC [95% CI] | p (paired t) |
| --- | --- | --- | --- | --- | --- |
| VQC, no entanglement | -0.79 [-1.48, -0.10] | 0.029 | 0.055 | -0.0060 [-0.0175, +0.0054] | 0.262 |
| Classical head, matched params | -0.26 [-0.57, +0.04] | 0.081 | 0.250 | -0.0092 [-0.0188, +0.0004] | 0.059 |
| No head | +0.00 [-0.84, +0.84] | 1.000 | 1.000 | -0.0081 [-0.0174, +0.0013] | 0.083 |
| Logistic regression | -1.32 [-2.26, -0.37] | 0.012 | 0.016 | -0.0101 [-0.0202, +0.0000] | 0.050 |
| SVM (RBF kernel) | -1.23 [-2.74, +0.29] | 0.100 | 0.121 | -0.0109 [-0.0211, -0.0006] | 0.040 |

![accuracy and AUC](figures/fig_accuracy_auc_wdbc.png)

## Ablation: qubits × layers (VQC minus matched classical head)

The VQC's AUC is below the matched classical head in 12 of 12 configurations.

| Qubits | Layers | Seeds | Δ accuracy (points) | Δ AUC | VQC s/epoch | Classical s/epoch |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 5 | -0.53 | -0.0016 | 0.025 | 0.004 |
| 2 | 2 | 5 | +0.70 | -0.0145 | 0.032 | 0.004 |
| 2 | 4 | 5 | +0.53 | -0.0106 | 0.047 | 0.004 |
| 4 | 1 | 5 | -0.18 | -0.0100 | 0.040 | 0.004 |
| 4 | 2 | 5 | -0.18 | -0.0101 | 0.056 | 0.004 |
| 4 | 4 | 5 | +0.18 | -0.0108 | 0.086 | 0.004 |
| 6 | 1 | 5 | +0.88 | -0.0067 | 0.056 | 0.004 |
| 6 | 2 | 5 | -0.00 | -0.0029 | 0.082 | 0.004 |
| 6 | 4 | 5 | +0.35 | -0.0030 | 0.132 | 0.004 |
| 8 | 1 | 5 | +0.70 | -0.0109 | 0.088 | 0.004 |
| 8 | 2 | 5 | +1.40 | -0.0053 | 0.128 | 0.004 |
| 8 | 4 | 5 | +0.18 | -0.0139 | 0.207 | 0.004 |

![ablation](figures/fig_ablation_delta.png)

## Simulation cost of the quantum layer

One training step of the VQC layer (forward + backward). Host memory = extra peak RSS of the process. GPU memory = peak memory in use on the GPU above its level before the run (NVML, includes the CUDA context); in brackets, PyTorch's allocator peak where PyTorch holds the state.

| Method | Qubits | Time per step | Extra host memory (MiB) | GPU memory (MiB) | Backprop memory bound, (1+2L)·n states (MiB) |
| --- | --- | --- | --- | --- | --- |
| adjoint | 2 | 12.8 ms | 50.2 | — | 0.0 |
| adjoint | 4 | 22.8 ms | 51.8 | — | 0.1 |
| adjoint | 6 | 36.7 ms | 52.4 | — | 0.5 |
| adjoint | 8 | 44.9 ms | 54.2 | — | 2.5 |
| adjoint | 10 | 63.7 ms | 54.7 | — | 12.5 |
| adjoint | 12 | 125.7 ms | 56.2 | — | 60.0 |
| adjoint | 14 | 315.6 ms | 63.8 | — | 280.0 |
| adjoint | 16 | 1.18 s | 87.6 | — | 1280.0 |
| adjoint | 18 | 8.72 s | 154.0 | — | 5760.0 |
| adjoint | 20 | 73.54 s | 605.0 | — | 25600.0 |
| adjoint_gpu | 2 | 68.3 ms | 179.5 | 157.9 | 0.0 |
| adjoint_gpu | 4 | 122.0 ms | 178.0 | 157.9 | 0.1 |
| adjoint_gpu | 6 | 181.3 ms | 181.3 | 157.9 | 0.5 |
| adjoint_gpu | 8 | 256.1 ms | 181.7 | 157.9 | 2.5 |
| adjoint_gpu | 10 | 346.6 ms | 182.0 | 157.9 | 12.5 |
| adjoint_gpu | 12 | 433.8 ms | 182.4 | 157.9 | 60.0 |
| adjoint_gpu | 14 | 701.3 ms | 185.1 | 161.9 | 280.0 |
| adjoint_gpu | 16 | 1.50 s | 186.5 | 175.9 | 1280.0 |
| adjoint_gpu | 18 | 5.20 s | 186.5 | 297.9 | 5760.0 |
| adjoint_gpu | 20 | 22.08 s | 188.1 | 717.9 | 25600.0 |
| adjoint_gpu | 22 | 100.93 s | 194.7 | 2397.9 | 112640.0 |
| backprop | 2 | 2.5 ms | 50.2 | — | 0.0 |
| backprop | 4 | 4.5 ms | 50.8 | — | 0.1 |
| backprop | 6 | 7.5 ms | 51.5 | — | 0.5 |
| backprop | 8 | 10.2 ms | 53.3 | — | 2.5 |
| backprop | 10 | 17.3 ms | 63.8 | — | 12.5 |
| backprop | 12 | 50.1 ms | 136.4 | — | 60.0 |
| backprop | 14 | 176.9 ms | 423.4 | — | 280.0 |
| backprop | 16 | 639.4 ms | 946.2 | — | 1280.0 |
| backprop | 18 | 5.54 s | 2673.0 | — | 5760.0 |
| backprop | 20 | 26.60 s | 11436.6 | — | 25600.0 |
| backprop_gpu | 2 | 5.2 ms | 452.3 | 135.9 (8.2) | 0.0 |
| backprop_gpu | 4 | 8.9 ms | 451.8 | 135.9 (8.2) | 0.1 |
| backprop_gpu | 6 | 15.4 ms | 469.0 | 135.9 (8.4) | 0.5 |
| backprop_gpu | 8 | 15.0 ms | 468.9 | 135.9 (9.3) | 2.5 |
| backprop_gpu | 10 | 28.4 ms | 468.8 | 141.9 (13.8) | 12.5 |
| backprop_gpu | 12 | 75.6 ms | 471.1 | 165.9 (34.3) | 60.0 |
| backprop_gpu | 14 | 295.2 ms | 472.0 | 255.9 (132.4) | 280.0 |
| backprop_gpu | 16 | 1.33 s | 471.3 | 845.9 (593.2) | 1280.0 |
| backprop_gpu | 18 | 5.95 s | 470.2 | 2919.9 (2628.2) | 5760.0 |
| pshift | 2 | 17.5 ms | 51.2 | — | 0.0 |
| pshift | 4 | 59.4 ms | 52.7 | — | 0.1 |
| pshift | 6 | 137.3 ms | 53.7 | — | 0.5 |
| pshift | 8 | 288.9 ms | 56.2 | — | 2.5 |
| pshift | 10 | 756.6 ms | 59.1 | — | 12.5 |
| pshift | 12 | 1.76 s | 74.8 | — | 60.0 |
| pshift | 14 | 12.14 s | 112.0 | — | 280.0 |

Failures (the first n each method could not run, usually out of memory or timeout):

- adjoint at 22 qubits: timeout after 1200s
- backprop_gpu at 20 qubits: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB. GPU 0 has a total capacity of 5.66 GiB of which 94.62 MiB is free. Including non-PyTorch memory, this process has 5.11 GiB mem
- adjoint_gpu at 24 qubits: RuntimeError: [/project/pennylane_lightning/core/utils/cuda_utils/DataBuffer.hpp][Line:68][Method:DataBuffer]: Error in PennyLane Lightning: out of memory

![simulation cost](figures/fig_sim_cost.png)

---
Reference results (from the run in the report, 2-core Intel Xeon 2.1 GHz, CPU only) are in `reference_results/`.
