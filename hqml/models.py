"""Hybrid classical-quantum classifier and its parameter-matched classical controls.

Every model = shared classical ENCODER -> HEAD -> linear READOUT (1 logit).
Only the head changes between variants, so any difference in results is due to the head:

  vqc          angle embedding (RY) + StronglyEntanglingLayers, <Z> on every qubit   (L*n*3 params)
  vqc_noent    same rotations, no CNOTs (product-state circuit)                        (L*n*3 params)
  mlp_matched  classical tanh MLP n -> h -> n with h chosen to match the VQC's count  (~L*n*3 params)
  none         no head: tanh(encoder output) goes straight to the readout             (0 params)
"""
from __future__ import annotations

import math

import pennylane as qml
import torch
from torch import nn


# ----------------------------------------------------------------------------- encoders
class TabularEncoder(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


class ImageEncoder(nn.Module):
    """Small CNN for 1x28x28 inputs (MedMNIST)."""

    def __init__(self, n_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8x14x14
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16x7x7
            nn.Flatten(), nn.Linear(16 * 7 * 7, 32), nn.ReLU(), nn.Linear(32, n_out),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------------- heads
def make_vqc_layer(n_qubits: int, n_layers: int, entangle: bool = True,
                   device: str = "default.qubit", diff_method: str = "backprop",
                   start_state_device: str | None = None) -> qml.qnn.TorchLayer:
    """start_state_device: set to "cuda" to run default.qubit on CUDA tensors. PennyLane 0.45 builds the
    initial |0...0> state on the CPU, which crashes with "found at least two devices, cuda:0 and cpu".
    The circuit then starts with StatePrep(|0...0>) created on that device (complex128, the same dtype
    default.qubit uses on the CPU). The circuit is mathematically unchanged."""
    dev = qml.device(device, wires=n_qubits)
    zero = None
    if start_state_device is not None:
        zero = torch.zeros(2 ** n_qubits, dtype=torch.complex128, device=start_state_device)
        zero[0] = 1

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        if zero is not None:
            qml.StatePrep(zero, wires=range(n_qubits))
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        if entangle:
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        else:  # identical rotations, entangling CNOTs removed
            for layer in range(n_layers):
                for w in range(n_qubits):
                    qml.Rot(weights[..., layer, w, 0], weights[..., layer, w, 1], weights[..., layer, w, 2], wires=w)
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return qml.qnn.TorchLayer(circuit, {"weights": (n_layers, n_qubits, 3)})


class QuantumHead(nn.Module):
    def __init__(self, n_qubits: int, n_layers: int, entangle: bool = True, **kw):
        super().__init__()
        self.q = make_vqc_layer(n_qubits, n_layers, entangle, **kw)

    def forward(self, z):
        angles = math.pi * torch.sigmoid(z)  # map encoder output to [0, pi]
        out = self.q(angles)
        return out.to(device=z.device, dtype=z.dtype)


class MatchedMLPHead(nn.Module):
    """Classical stand-in for the VQC with (approximately) the same number of trainable parameters."""

    def __init__(self, n: int, target_params: int):
        super().__init__()
        h = max(1, round((target_params - n) / (2 * n + 1)))  # params = n*h + h + h*n + n
        self.hidden = h
        self.net = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, n), nn.Tanh())

    def forward(self, z):
        return self.net(math.pi * torch.sigmoid(z))  # same input squashing as the VQC


class NoHead(nn.Module):
    def forward(self, z):
        return torch.tanh(z)


# ----------------------------------------------------------------------------- full model
class HybridClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, head: nn.Module, n: int):
        super().__init__()
        self.encoder, self.head, self.readout = encoder, head, nn.Linear(n, 1)

    def forward(self, x):
        return self.readout(self.head(self.encoder(x))).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def build(head: str, kind: str, n_features: int, n_qubits: int = 4, n_layers: int = 2,
          device: str = "default.qubit", diff_method: str = "backprop",
          start_state_device: str | None = None) -> HybridClassifier:
    enc = TabularEncoder(n_features, n_qubits) if kind == "tabular" else ImageEncoder(n_qubits)
    vqc_params = n_layers * n_qubits * 3
    if head == "vqc":
        h = QuantumHead(n_qubits, n_layers, True, device=device, diff_method=diff_method,
                        start_state_device=start_state_device)
    elif head == "vqc_noent":
        h = QuantumHead(n_qubits, n_layers, False, device=device, diff_method=diff_method,
                        start_state_device=start_state_device)
    elif head == "mlp_matched":
        h = MatchedMLPHead(n_qubits, vqc_params)
    elif head == "none":
        h = NoHead()
    else:
        raise ValueError(head)
    return HybridClassifier(enc, h, n_qubits)
