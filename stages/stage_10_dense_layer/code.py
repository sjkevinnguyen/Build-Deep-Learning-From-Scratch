"""Stage 10: Dense / Linear layer.

Fully-connected layer on top of stage_08's autodiff ``Tensor``:
``Z = X @ W + b`` with X:(B, n_in), W:(n_in, n_out), b:(n_out,), Z:(B, n_out).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from dlfs import stage_import

# Tensor (stage_08): autodiff engine. Neuron (stage_09): a Dense column.
Stage8_Tensor = stage_import("stage_08", "Tensor")
Stage9_Neuron = stage_import("stage_09", "Neuron")

# Re-export under the canonical public name.
Tensor = Stage8_Tensor


class Dense:
    """Fully-connected (linear) layer ``Z = X @ W + b`` built on stage_08 Tensor."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        bias: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        if seed != None:
            np.random.seed(seed)
        self.W = Tensor(data=[[np.random.uniform(-1,1) for _ in range(n_out)]for _ in range(n_in)])
        self.b = Tensor(data=np.zeros(shape=(n_out,))) if bias else None
        self.n_in = n_in
        self.n_out = n_out
        self.bias = bias

    def __call__(self, x: "Tensor") -> "Tensor":
        """Forward affine pass; (n_in,) -> (n_out,) or (B, n_in) -> (B, n_out).

        Bias is expanded to (B, n_out) via Tensor ops (no broadcasting backward
        until stage_11), e.g. ``ones((B, 1)) @ b.reshape(1, n_out)``.
        """
        assert isinstance(x, Tensor)
        x_reshaped = x
        if x.shape == (self.n_in,):
            x_reshaped = x.reshape(1, self.n_in)
        if self.bias:
            B = x_reshaped.shape[0]
            b = Tensor(data=np.ones(shape=(B, 1))) @ self.b.reshape(1, self.n_out)
            out = x_reshaped @ self.W + b
            if x.shape == (self.n_in,):
                return out.reshape(self.n_out,)
        else:
            out = x_reshaped @ self.W
        return out

    def parameters(self) -> List["Tensor"]:
        """Return learnable params: [W, b] with bias, else [W]."""
        return [self.W, self.b] if self.bias else [self.W]

    def zero_grad(self) -> None:
        """Reset every parameter's gradient to zeros."""
        self.W.grad = np.zeros_like(self.W.data)
        if self.bias:
            self.b.grad = np.zeros_like(self.b.data)

    def __repr__(self) -> str:
        return f"Dense(n_in={self.n_in}, n_out={self.n_out}, bias={self.bias})"
