"""Which gates make backprop store a full state? Record every tensor autograd saves during one forward pass of the
VQC layer (default.qubit, backprop, CPU), with and without the CNOTs, and count the full-size states (batch x 2^n).
Unique storages are counted once (several ops may save views of the same tensor)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hqml.models import make_vqc_layer  # noqa: E402

B, L = 16, 2
torch.manual_seed(0)
print("n  circuit     saved_tensors  full_states(unique)  k=states/qubit  bytes_full_states/(n*B*2^n*16)")
for n in (8, 10, 12):
    for ent in (True, False):
        layer = make_vqc_layer(n, L, entangle=ent)
        x = torch.rand(B, n) * 3.14159
        seen, full, count = set(), 0, 0
        full_bytes = 0

        def pack(t):
            global full, count, full_bytes
            count += 1
            if t.numel() >= B * 2**n:
                key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                if key not in seen:
                    seen.add(key)
                    full += 1
                    full_bytes += t.untyped_storage().nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = layer(x)
        out.sum().backward()
        state_bytes = B * 2**n * 16
        print(f"{n:<2} {'entangling' if ent else 'no CNOTs ':11} {count:13d}  {full:19d}  {full / n:14.2f}  {full_bytes / (n * state_bytes):10.2f}")
