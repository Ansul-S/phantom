"""Linear layer trained through a fixed weight-rounding rule.

The layer keeps latent float32 weights. The forward pass uses the rounded
weights ``quantize(w)``, which are what would be stored, and a straight-through
estimator passes the gradient to ``w`` as if rounding were the identity. This
is quantization-aware training, as in BitNet, and it gives baselines that are
trained from scratch at a chosen number of stored bits per weight:

* :func:`float16_round` for an ordinary dense model stored in float16;
* :func:`phantom.rtn.symmetric_rtn` or :func:`phantom.rtn.ternary_rtn` for
  low-bit codes with one float16 scale per group.

The rounding rule can be swapped after training, for example to round a model
trained in float16 to 4-bit codes (post-training quantization).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

Quantizer = Callable[[mx.array], mx.array]
"""Maps a weight matrix ``(out, in)`` to its stored (rounded) values, same shape."""


def float16_round(weight: mx.array) -> mx.array:
    """Weights rounded to float16, as a dense model stores them, returned as float32."""
    return weight.astype(mx.float16).astype(mx.float32)


class QATLinear(nn.Module):
    """Linear layer (no bias) that trains latent weights through ``quantize``.

    Trainable parameters:
        weight: Latent weights, shape ``(out_features, in_features)``, initialized
            with variance ``1 / in_features``.

    Args:
        quantize: Rounding rule applied in every forward pass. It must accept a
            matrix of this layer's shape; it is called once here to check that.
        bits_per_weight: Stored bits per weight under ``quantize``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        quantize: Quantizer,
        bits_per_weight: float,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"in_features and out_features must be >= 1, got {in_features}, {out_features}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.weight = mx.random.normal((out_features, in_features)) / math.sqrt(in_features)
        self.set_quantizer(quantize, bits_per_weight)

    def _extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits_per_weight={self._bits_per_weight:g}"
        )

    def set_quantizer(self, quantize: Quantizer, bits_per_weight: float) -> None:
        """Use a new rounding rule from now on, for training or evaluation."""
        if not bits_per_weight > 0:
            raise ValueError(f"bits_per_weight must be > 0, got {bits_per_weight}")
        # Shape errors surface here rather than in the first forward pass.
        quantize(mx.zeros((self.out_features, self.in_features)))
        self._quantize = quantize
        self._bits_per_weight = float(bits_per_weight)

    @property
    def quantize(self) -> Quantizer:
        """The rounding rule in use."""
        return self._quantize

    def stored_weight(self) -> mx.array:
        """The weights as stored: ``quantize(weight)``."""
        return self._quantize(self.weight)

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight
        w = w + mx.stop_gradient(self._quantize(w) - w)
        return x @ w.T

    def bits_per_weight(self) -> float:
        return self._bits_per_weight

    def stored_bits(self) -> float:
        """Bits this layer stores under the current rule."""
        return self._bits_per_weight * self.weight.size
