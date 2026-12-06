"""Genome layer: weights generated from a shared library of exons.

Every block of ``C`` consecutive weights in a row of a weight matrix is built as

    W_block = sum_p  c_p * L[h(layer, block, p)]        p = 0 .. P-1

* ``L`` is the exon library, shape ``(library_size, C)``. It is generated from
  one seed and shared by every layer and expert of a model, so it is not stored.
* ``h`` is a fixed integer hash that picks ``P`` distinct exons for each block.
  It is computed, not stored.
* ``c`` holds ``P`` low-bit integer codes per block, with one float16 scale per
  group of ``group_size`` weights. Codes and scales are the only stored state.

This module is the reference implementation. It builds the full matrix with
plain MLX operations, and fused kernels are tested against it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SCALE_BITS = 16
"""Scales are stored as float16."""

MIN_SCALE = 2.0**-24
"""Smallest positive float16. Scales are kept at or above it, so they stay
nonzero after rounding to float16, even for a group of zero weights."""

_MIX_A = np.uint32(0x7FEB352D)
_MIX_B = np.uint32(0x846CA68B)
_STEP_SALT = np.uint32(0x9E3779B9)


@dataclass(frozen=True)
class GenomeConfig:
    """Shape of the genome shared by one model.

    Attributes:
        library_size: Number of exons in the library. Must be a power of two.
        block_size: Weights per block (``C``).
        exons_per_block: Exons mixed into each block (``P``).
        group_size: Weights that share one scale. A multiple of ``block_size``.
        code_bits: Bits per code. Codes are signed integers.
        seed: Seed for the exon library and the hash.
    """

    library_size: int = 256
    block_size: int = 16
    exons_per_block: int = 4
    group_size: int = 64
    code_bits: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        lib = self.library_size
        if lib < 2 or lib & (lib - 1):
            raise ValueError(f"library_size must be a power of two >= 2, got {lib}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if not 1 <= self.exons_per_block <= lib:
            raise ValueError(
                f"exons_per_block must be in [1, library_size={lib}], "
                f"got {self.exons_per_block}"
            )
        if self.group_size < self.block_size or self.group_size % self.block_size:
            raise ValueError(
                f"group_size ({self.group_size}) must be a multiple of "
                f"block_size ({self.block_size})"
            )
        if not 2 <= self.code_bits <= 8:
            raise ValueError(f"code_bits must be in [2, 8], got {self.code_bits}")
        if not 0 <= self.seed < 2**32:
            raise ValueError(f"seed must fit in 32 bits, got {self.seed}")

    @property
    def code_min(self) -> int:
        return -(1 << (self.code_bits - 1))

    @property
    def code_max(self) -> int:
        return (1 << (self.code_bits - 1)) - 1

    @property
    def blocks_per_group(self) -> int:
        return self.group_size // self.block_size

    @property
    def bits_per_weight(self) -> float:
        """Stored bits per weight: codes plus scales. The library costs nothing."""
        codes = self.code_bits * self.exons_per_block / self.block_size
        return codes + SCALE_BITS / self.group_size


def mix32(x: np.ndarray) -> np.ndarray:
    """32-bit integer mixer ("lowbias32"), with unsigned wrap-around arithmetic.

    The same steps on Metal ``uint`` give identical results.
    """
    x = np.asarray(x, dtype=np.uint32).copy()
    x ^= x >> np.uint32(16)
    x *= _MIX_A
    x ^= x >> np.uint32(15)
    x *= _MIX_B
    x ^= x >> np.uint32(16)
    return x


def exon_indices(
    seed: int, layer_id: int, n_blocks: int, library_size: int, exons_per_block: int
) -> np.ndarray:
    """Library indices for every block of one matrix, shape ``(n_blocks, P)``.

    For block ``b`` of layer ``l``, with ``LIB = library_size``::

        h     = mix32(mix32(seed ^ mix32(l)) ^ b)
        base  = h & (LIB - 1)
        step  = (mix32(h ^ 0x9E3779B9) | 1) & (LIB - 1)
        index = (base + p * step) & (LIB - 1)          p = 0 .. P-1

    All arithmetic is unsigned 32-bit with wrap-around. ``step`` is odd and
    ``LIB`` is a power of two, so the ``P`` indices of one block are distinct.
    Any fused kernel must use exactly this formula.
    """
    lib_mask = np.uint32(library_size - 1)
    seeds = np.full(n_blocks, seed, np.uint32)
    layers = np.full(n_blocks, layer_id, np.uint32)
    h = mix32(mix32(seeds ^ mix32(layers)) ^ np.arange(n_blocks, dtype=np.uint32))
    base = h & lib_mask
    step = (mix32(h ^ _STEP_SALT) | np.uint32(1)) & lib_mask
    p = np.arange(exons_per_block, dtype=np.uint32)
    return (base[:, None] + p[None, :] * step[:, None]) & lib_mask


def make_library(config: GenomeConfig) -> mx.array:
    """Exon library of shape ``(library_size, block_size)``, from ``config.seed``."""
    key = mx.random.key(config.seed)
    return mx.random.normal((config.library_size, config.block_size), key=key)


class Genome:
    """Exon library and hash shared by every genome layer of one model.

    Each matrix registers a unique ``layer_id``. Two matrices with the same id
    would pick the same exons for every block, so reuse is rejected.
    """

    def __init__(self, config: GenomeConfig | None = None) -> None:
        self.config = config or GenomeConfig()
        self.library = make_library(self.config)
        self._layer_ids: set[int] = set()

    def register(self, layer_id: int, n_blocks: int) -> np.ndarray:
        """Reserve ``layer_id`` and return its exon indices, shape ``(n_blocks, P)``."""
        if not 0 <= layer_id < 2**32:
            raise ValueError(f"layer_id must fit in 32 bits, got {layer_id}")
        if layer_id in self._layer_ids:
            raise ValueError(f"layer_id {layer_id} is already used in this genome")
        self._layer_ids.add(layer_id)
        cfg = self.config
        return exon_indices(cfg.seed, layer_id, n_blocks, cfg.library_size, cfg.exons_per_block)


class GenomeLinear(nn.Module):
    """Linear layer (no bias) whose weights are built from a shared genome.

    Trainable parameters:
        coeffs: Latent code values, shape ``(out, in // C, P)``. The forward pass
            rounds them to ``code_bits`` integers with a straight-through estimator.
        scales: One scale per group, shape ``(out, in // group_size)``. Rounded to
            float16 in the forward pass, as stored.

    The exon library and the exon indices are fixed, not parameters.
    """

    def __init__(
        self, genome: Genome, in_features: int, out_features: int, layer_id: int
    ) -> None:
        super().__init__()
        cfg = genome.config
        if in_features % cfg.group_size:
            raise ValueError(
                f"in_features ({in_features}) must be a multiple of "
                f"group_size ({cfg.group_size})"
            )
        if out_features < 1:
            raise ValueError(f"out_features must be >= 1, got {out_features}")

        self.in_features = in_features
        self.out_features = out_features
        self.layer_id = layer_id
        self._config = cfg
        self._library = genome.library

        n_col_blocks = in_features // cfg.block_size
        indices = genome.register(layer_id, out_features * n_col_blocks)
        self._indices = mx.array(indices.reshape(out_features, n_col_blocks, -1))

        # Var(w) = P * Var(c) * Var(L) with Var(L) = 1, so this gives Var(w) = 1 / in.
        std = 1.0 / math.sqrt(cfg.exons_per_block * in_features)
        self.coeffs = mx.random.normal((out_features, n_col_blocks, cfg.exons_per_block)) * std
        self.scales = self._max_abs_scales(self.coeffs)

    def _extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"layer_id={self.layer_id}"
        )

    def _max_abs_scales(self, coeffs: mx.array) -> mx.array:
        """One scale per group that maps the largest ``|coeff|`` to ``code_max``."""
        cfg = self._config
        groups = coeffs.reshape(self.out_features, self.in_features // cfg.group_size, -1)
        return mx.maximum(mx.abs(groups).max(axis=-1) / cfg.code_max, MIN_SCALE)

    def _block_scales(self) -> mx.array:
        """float16-rounded scales repeated per block, shape ``(out, in // C, 1)``."""
        scales = self.scales.astype(mx.float16).astype(mx.float32)
        return mx.repeat(scales, self._config.blocks_per_group, axis=1)[..., None]

    def _dequantized_codes(self) -> mx.array:
        """Code values ``scale * q`` with straight-through rounding, ``(out, in // C, P)``."""
        cfg = self._config
        scale = self._block_scales()
        q = mx.clip(self.coeffs / scale, cfg.code_min, cfg.code_max)
        q = q + mx.stop_gradient(mx.round(q) - q)
        return q * scale

    def build_matrix(self) -> mx.array:
        """Full weight matrix, shape ``(out_features, in_features)``."""
        codes = self._dequantized_codes()
        exons = self._library[self._indices]
        blocks = (codes[..., None] * exons).sum(axis=2)
        return blocks.reshape(self.out_features, self.in_features)

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.build_matrix().T

    def export(self) -> tuple[mx.array, mx.array]:
        """Stored state: int8 codes ``(out, in // C, P)`` and float16 scales ``(out, in // group_size)``."""
        cfg = self._config
        scales = self.scales.astype(mx.float16)
        block_scales = mx.repeat(scales.astype(mx.float32), cfg.blocks_per_group, axis=1)
        q = mx.round(mx.clip(self.coeffs / block_scales[..., None], cfg.code_min, cfg.code_max))
        return q.astype(mx.int8), scales

    @property
    def config(self) -> GenomeConfig:
        return self._config

    @property
    def library(self) -> mx.array:
        """The shared exon library, shape ``(library_size, C)``."""
        return self._library

    @property
    def exon_indices(self) -> mx.array:
        """Exon indices for every block, shape ``(out, in // C, P)``."""
        return self._indices

    def stored_bits(self) -> int:
        """Bits this layer stores: codes plus scales. The shared library is free."""
        return self.coeffs.size * self._config.code_bits + self.scales.size * SCALE_BITS

    def bits_per_weight(self) -> float:
        return self.stored_bits() / (self.in_features * self.out_features)


def fit_genome_linear(
    genome: Genome, weight: mx.array | np.ndarray, layer_id: int
) -> GenomeLinear:
    """Genome layer that approximates a dense weight matrix of shape ``(out, in)``.

    The coefficients of each block are the least-squares fit of its ``C`` weights
    on its ``P`` hashed exons; if the exons are linearly dependent (``P > C``),
    the fit with the smallest norm is used. The scales then follow the layer's
    own rule, one per group with the largest ``|coeff|`` mapped to ``code_max``.
    ``build_matrix()`` and ``export()`` give the stored approximation, with the
    coefficients rounded to ``code_bits`` integers; the unrounded fit stays in
    ``coeffs``.

    ``layer_id`` is registered in ``genome`` as for any genome layer.
    """
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must have shape (out, in), got {w.shape}")
    out_features, in_features = w.shape
    layer = GenomeLinear(genome, in_features, out_features, layer_id)

    library = np.asarray(genome.library, dtype=np.float64)
    exons = library[np.asarray(layer.exon_indices)]  # (out, in // C, P, C)
    blocks = w.reshape(out_features, -1, genome.config.block_size, 1)  # (out, in // C, C, 1)
    coeffs = np.linalg.pinv(exons.swapaxes(-1, -2)) @ blocks  # (out, in // C, P, 1)

    layer.coeffs = mx.array(coeffs[..., 0].astype(np.float32))
    layer.scales = layer._max_abs_scales(layer.coeffs)
    return layer
