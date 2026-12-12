# HQML benchmark summary

## Main benchmark: wdbc

10 seeds. Mean ± SD on the held-out test set.

| Model | Accuracy (%) | ROC AUC | F1 | Sensitivity | Specificity | Params | s/epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hybrid VQC (entangling) | 96.1 ± 1.7 | 0.984 ± 0.015 | 0.946 ± 0.026 | 0.934 ± 0.049 | 0.976 ± 0.020 | 593 | 0.142 |
| VQC, no entanglement | 96.8 ± 1.8 | 0.990 ± 0.008 | 0.957 ± 0.025 | 0.946 ± 0.037 | 0.982 ± 0.019 | 593 | 0.121 |
| Classical head, matched params | 96.3 ± 1.9 | 0.993 ± 0.005 | 0.950 ± 0.027 | 0.939 ± 0.041 | 0.978 ± 0.020 | 591 | 0.010 |
| No head | 96.1 ± 2.1 | 0.992 ± 0.004 | 0.946 ± 0.030 | 0.932 ± 0.047 | 0.978 ± 0.019 | 569 | 0.007 |
| Logistic regression | 97.4 ± 1.3 | 0.994 ± 0.004 | 0.964 ± 0.019 | 0.943 ± 0.037 | 0.992 ± 0.010 | 31 | — |
| SVM (RBF kernel) | 97.3 ± 1.5 | 0.995 ± 0.004 | 0.963 ± 0.020 | 0.955 ± 0.023 | 0.983 ± 0.013 | — | — |

### Paired comparisons (hybrid VQC minus each model, same split per seed)

| VQC vs | Δ accuracy, points [95% CI] | p (paired t) | p (Wilcoxon) | Δ AUC [95% CI] | p (paired t) |
| --- | --- | --- | --- | --- | --- |
| VQC, no entanglement | -0.79 [-1.48, -0.10] | 0.029 | 0.047 | -0.0060 [-0.0175, +0.0054] | 0.262 |
| Classical head, matched params | -0.26 [-0.57, +0.04] | 0.081 | 0.250 | -0.0092 [-0.0188, +0.0004] | 0.059 |
| No head | -0.00 [-0.84, +0.84] | 1.000 | 0.781 | -0.0081 [-0.0174, +0.0013] | 0.083 |
| Logistic regression | -1.32 [-2.26, -0.37] | 0.012 | 0.023 | -0.0101 [-0.0202, +0.0000] | 0.050 |
| SVM (RBF kernel) | -1.23 [-2.74, +0.29] | 0.100 | 0.125 | -0.0109 [-0.0211, -0.0006] | 0.040 |

![accuracy and AUC](figures/fig_accuracy_auc_wdbc.png)

## Ablation: qubits × layers (VQC minus matched classical head)

The VQC's AUC is below the matched classical head in 12 of 12 configurations.

| Qubits | Layers | Seeds | Δ accuracy (points) | Δ AUC | VQC s/epoch | Classical s/epoch |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 5 | -0.53 | -0.0015 | 0.055 | 0.009 |
| 2 | 2 | 5 | +0.70 | -0.0145 | 0.076 | 0.009 |
| 2 | 4 | 5 | +0.53 | -0.0106 | 0.117 | 0.010 |
| 4 | 1 | 5 | -0.18 | -0.0099 | 0.095 | 0.009 |
| 4 | 2 | 5 | -0.18 | -0.0101 | 0.133 | 0.010 |
| 4 | 4 | 5 | +0.18 | -0.0108 | 0.274 | 0.012 |
| 6 | 1 | 5 | +0.88 | -0.0067 | 0.155 | 0.011 |
| 6 | 2 | 5 | -0.00 | -0.0029 | 0.231 | 0.011 |
| 6 | 4 | 5 | +0.35 | -0.0030 | 0.394 | 0.023 |
| 8 | 1 | 5 | +0.70 | -0.0109 | 0.280 | 0.011 |
| 8 | 2 | 5 | +1.23 | -0.0050 | 0.371 | 0.011 |
| 8 | 4 | 5 | +0.18 | -0.0139 | 0.606 | 0.011 |

![ablation](figures/fig_ablation_delta.png)

## Simulation cost of the quantum layer

One training step of the VQC layer (forward + backward). Memory = extra peak memory of the process (GPU methods: peak CUDA memory allocated by PyTorch).

| Method | Qubits | Time per step | Extra memory (MiB) | Backprop memory model (MiB) |
| --- | --- | --- | --- | --- |
| adjoint | 2 | 28.2 ms | 13.0 | 0.0 |
| adjoint | 4 | 57.1 ms | 13.8 | 0.1 |
| adjoint | 6 | 62.6 ms | 14.7 | 0.5 |
| adjoint | 8 | 84.6 ms | 15.9 | 2.5 |
| adjoint | 10 | 124.8 ms | 16.7 | 12.5 |
| adjoint | 12 | 222.3 ms | 18.2 | 60.0 |
| adjoint | 14 | 807.1 ms | 25.0 | 280.0 |
| adjoint | 16 | 3.20 s | 45.4 | 1280.0 |
| adjoint | 18 | 30.32 s | 125.9 | 5760.0 |
| backprop | 2 | 5.9 ms | 12.6 | 0.0 |
| backprop | 4 | 11.2 ms | 13.5 | 0.1 |
| backprop | 6 | 15.6 ms | 14.0 | 0.5 |
| backprop | 8 | 19.8 ms | 16.6 | 2.5 |
| backprop | 10 | 49.8 ms | 31.3 | 12.5 |
| backprop | 12 | 122.7 ms | 89.8 | 60.0 |
| backprop | 14 | 245.9 ms | 334.1 | 280.0 |
| backprop | 16 | 1.69 s | 1367.7 | 1280.0 |
| pshift | 2 | 60.3 ms | 12.9 | 0.0 |
| pshift | 4 | 137.2 ms | 13.9 | 0.1 |
| pshift | 6 | 320.7 ms | 15.3 | 0.5 |
| pshift | 8 | 683.5 ms | 17.0 | 2.5 |
| pshift | 10 | 1.48 s | 19.8 | 12.5 |
| pshift | 12 | 5.14 s | 26.7 | 60.0 |
| pshift | 14 | 23.29 s | 43.3 | 280.0 |

![simulation cost](figures/fig_sim_cost.png)
