"""Round-to-nearest (RTN) quantization baselines.

Both functions return the dequantized weights, so their error can be compared
directly with other approximations of the same matrix. A group is a run of
``group_size`` consecutive weights in one row. Every scale and bias is rounded
to float16, as it would be stored.

* :func:`symmetric_rtn` uses the genome code format: signed ``bits``-bit integer
  codes and one float16 scale per group, so it stores
  :func:`symmetric_bits_per_weight` bits per weight.
* :func:`affine_rtn` is MLX's own quantization (``mx.quantize``), with a float16
  scale and bias per group, so it stores :func:`affine_bits_per_weight` bits per
  weight.
* :func:`ternary_rtn` is the BitNet b1.58 rule with one float16 scale per group:
  codes -1, 0 and 1, so it stores :func:`ternary_bits_per_weight` bits per
  weight.
"""

from __future__ import annotations

import math

import mlx.core as mx

from phantom.genome import MIN_SCALE, SCALE_BITS

AFFINE_BITS = (2, 3, 4, 5, 6, 8)
"""Code sizes that ``mx.quantize`` supports in affine mode."""

TERNARY_CODE_BITS = math.log2(3)
"""Bits per ternary code at the packing limit. Real packings come close, for
example 5 codes per byte (1.6 bits)."""


def symmetric_bits_per_weight(bits: int, group_size: int) -> float:
    """Stored bits per weight of :func:`symmetric_rtn`: codes plus one scale per group."""
    return bits + SCALE_BITS / group_size


def affine_bits_per_weight(bits: int, group_size: int) -> float:
    """Stored bits per weight of :func:`affine_rtn`: codes plus a scale and a bias per group."""
    return bits + 2 * SCALE_BITS / group_size


def ternary_bits_per_weight(group_size: int) -> float:
    """Stored bits per weight of :func:`ternary_rtn`: ternary codes plus one scale per group."""
    return TERNARY_CODE_BITS + SCALE_BITS / group_size


def _to_float16(x: mx.array) -> mx.array:
    return x.astype(mx.float16).astype(mx.float32)


def _check_shape(weight: mx.array, group_size: int) -> None:
    if weight.ndim != 2:
        raise ValueError(f"weight must have shape (out, in), got {weight.shape}")
    if group_size < 1 or weight.shape[1] % group_size:
        raise ValueError(
            f"in_features ({weight.shape[1]}) must be a multiple of group_size ({group_size})"
        )


def symmetric_rtn(weight: mx.array, bits: int, group_size: int = 64) -> mx.array:
    """Weights after symmetric round-to-nearest, dequantized to float32.

    For ``bits >= 2`` the scale maps the largest ``|w|`` of a group to the
    largest code, ``2**(bits - 1) - 1``, and codes are clipped to the signed
    range, as for genome codes. For ``bits == 1`` the codes are the signs of the
    weights and the scale is the mean ``|w|`` of the group, which is the
    least-squares scale for sign codes.

    With ``bits == 2`` the codes in use are -1, 0 and 1, and most weights of a
    group round to 0; on Gaussian weights this is less accurate than
    ``bits == 1``.
    """
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    _check_shape(weight, group_size)
    out_features, in_features = weight.shape
    groups = weight.astype(mx.float32).reshape(out_features, in_features // group_size, -1)

    if bits == 1:
        scale = _to_float16(mx.abs(groups).mean(axis=-1, keepdims=True))
        codes = mx.where(groups < 0, -1.0, 1.0)
    else:
        code_max = (1 << (bits - 1)) - 1
        scale = mx.maximum(mx.abs(groups).max(axis=-1, keepdims=True) / code_max, MIN_SCALE)
        scale = _to_float16(scale)
        codes = mx.clip(mx.round(groups / scale), -code_max - 1, code_max)
    return (codes * scale).reshape(out_features, in_features)


def ternary_rtn(weight: mx.array, group_size: int = 64) -> mx.array:
    """Weights after ternary round-to-nearest, dequantized to float32.

    As in BitNet b1.58, the scale is the mean ``|w|`` of a group and the codes are
    ``clip(round(w / scale), -1, 1)``. BitNet uses one scale per matrix; here
    each group of ``group_size`` weights has its own, as in the other formats.
    """
    _check_shape(weight, group_size)
    out_features, in_features = weight.shape
    groups = weight.astype(mx.float32).reshape(out_features, in_features // group_size, -1)
    scale = mx.maximum(mx.abs(groups).mean(axis=-1, keepdims=True), MIN_SCALE)
    scale = _to_float16(scale)
    codes = mx.clip(mx.round(groups / scale), -1, 1)
    return (codes * scale).reshape(out_features, in_features)


def affine_rtn(weight: mx.array, bits: int, group_size: int = 64) -> mx.array:
    """Weights after MLX's affine round-to-nearest (``mx.quantize``), as float32."""
    if bits not in AFFINE_BITS:
        raise ValueError(f"bits must be one of {AFFINE_BITS}, got {bits}")
    _check_shape(weight, group_size)
    w_q, scales, biases = mx.quantize(weight.astype(mx.float32), group_size=group_size, bits=bits)
    return mx.dequantize(
        w_q, _to_float16(scales), _to_float16(biases), group_size=group_size, bits=bits
    )
