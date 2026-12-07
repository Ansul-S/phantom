"""Genome layer: weights generated from a shared library of exons.

Every block of ``C`` consecutive weights in a row of a weight matrix is built as

    W_block = sum_p  c_p * L[h(layer, block, p)]        p = 0 .. P-1

* ``L`` is the exon library, shape ``(library_size, C)``. It is generated from
  one seed and shared by every layer and expert of a model, so it is not stored.
* ``h`` is a fixed integer hash that picks ``P`` distinct exons for each block.
  It is computed, not stored.
* ``c`` holds ``P`` low-bit codes per block, with one float16 scale per group of
  ``group_size`` weights. Codes and scales are the only stored state. The codes
  are signed integers, ternary (-1, 0, 1) or signs (-1, 1); see ``code_format``.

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

TERNARY_CODE_BITS = math.log2(3)
"""Bits per ternary code at the packing limit. Real packings come close, for
example 5 codes per byte (1.6 bits)."""

CODE_FORMATS = ("int", "ternary", "sign")
"""Code formats of a :class:`GenomeConfig`; see its ``code_format``."""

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
        code_bits: Bits per code for ``code_format="int"``; other formats ignore it.
        seed: Seed for the exon library and the hash.
        code_format: How codes are stored:

            * ``"int"``: signed ``code_bits``-bit integers;
            * ``"ternary"``: -1, 0 or 1, counted at ``log2 3`` bits per code;
            * ``"sign"``: -1 or 1, one bit per code.
    """

    library_size: int = 256
    block_size: int = 16
    exons_per_block: int = 4
    group_size: int = 64
    code_bits: int = 4
    seed: int = 0
    code_format: str = "int"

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
        if self.code_format not in CODE_FORMATS:
            raise ValueError(f"code_format must be one of {CODE_FORMATS}, got {self.code_format!r}")

    @property
    def code_min(self) -> int:
        if self.code_format != "int":
            return -1
        return -(1 << (self.code_bits - 1))

    @property
    def code_max(self) -> int:
        if self.code_format != "int":
            return 1
        return (1 << (self.code_bits - 1)) - 1

    @property
    def bits_per_code(self) -> float:
        """Stored bits per code."""
        if self.code_format == "ternary":
            return TERNARY_CODE_BITS
        if self.code_format == "sign":
            return 1.0
        return float(self.code_bits)

    @property
    def blocks_per_group(self) -> int:
        return self.group_size // self.block_size

    @property
    def bits_per_weight(self) -> float:
        """Stored bits per weight: codes plus scales. The library costs nothing."""
        codes = self.bits_per_code * self.exons_per_block / self.block_size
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


SCALE_RULES = {
    "int": ("max_abs", "learned", "learned_log"),
    "ternary": ("mean_abs",),
    "sign": ("mean_abs",),
}
"""Scale rules each code format allows; the first is its default. See the
``scale_rule`` of :class:`GenomeLinear`."""


class GenomeLinear(nn.Module):
    """Linear layer (no bias) whose weights are built from a shared genome.

    Trainable parameters:
        coeffs: Latent code values, shape ``(out, in // C, P)``. The forward pass
            rounds them to the codes of ``code_format`` with a straight-through
            estimator.
        scales or log_scales: One per group, shape ``(out, in // group_size)``,
            depending on ``scale_rule``.

    ``scale_rule`` sets the scale of each group, which is always rounded to
    float16 and kept at or above ``MIN_SCALE``, as stored. ``None`` selects the
    default of the code format, the first of ``SCALE_RULES[code_format]``.

    * ``"max_abs"`` (default for ``"int"``): derived from the coefficients in
      every forward pass, so that the largest ``|coeff|`` of the group maps to
      ``code_max``. Nothing extra is trained, and the gradient passes straight
      through the whole rounding. It trained best from scratch in
      ``bench/genome_scale_rules.py``.
    * ``"learned"`` (``"int"`` only): a trainable ``scales`` parameter, started
      at the max-abs value; its gradient follows the rounding error, as in LSQ.
    * ``"learned_log"`` (``"int"`` only): as ``"learned"``, but the parameter
      is ``log_scales``, so a scale cannot reach zero or change sign.
    * ``"mean_abs"`` (``"ternary"`` and ``"sign"``): derived like ``"max_abs"``,
      but the scale is the mean ``|coeff|`` of the group. Ternary codes are then
      ``round(clip(coeff / scale, -1, 1))`` and sign codes are the signs of the
      coefficients, as :func:`phantom.rtn.ternary_rtn` and 1-bit
      :func:`phantom.rtn.symmetric_rtn` round a weight matrix.

    The exon library and the exon indices are fixed, not parameters.
    """

    def __init__(
        self,
        genome: Genome,
        in_features: int,
        out_features: int,
        layer_id: int,
        scale_rule: str | None = None,
    ) -> None:
        super().__init__()
        cfg = genome.config
        allowed = SCALE_RULES[cfg.code_format]
        if scale_rule is None:
            scale_rule = allowed[0]
        if scale_rule not in allowed:
            raise ValueError(
                f"scale_rule for {cfg.code_format!r} codes must be one of {allowed}, "
                f"got {scale_rule!r}"
            )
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
        self.scale_rule = scale_rule
        self._config = cfg
        self._library = genome.library

        n_col_blocks = in_features // cfg.block_size
        indices = genome.register(layer_id, out_features * n_col_blocks)
        self._indices = mx.array(indices.reshape(out_features, n_col_blocks, -1))

        # Var(w) = P * Var(c) * Var(L) with Var(L) = 1, so this gives Var(w) = 1 / in.
        std = 1.0 / math.sqrt(cfg.exons_per_block * in_features)
        self.coeffs = mx.random.normal((out_features, n_col_blocks, cfg.exons_per_block)) * std
        self.reset_scales()

    def _extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"layer_id={self.layer_id}, code_format={self._config.code_format}, "
            f"scale_rule={self.scale_rule}"
        )

    def reset_scales(self) -> None:
        """Set any learned scales to the max-abs scales of the current coefficients."""
        if self.scale_rule == "learned":
            self.scales = self._max_abs_scales(self.coeffs)
        elif self.scale_rule == "learned_log":
            self.log_scales = mx.log(self._max_abs_scales(self.coeffs))

    def _groups(self, coeffs: mx.array) -> mx.array:
        """Coefficients by scale group, shape ``(out, in // group_size, codes per group)``."""
        return coeffs.reshape(self.out_features, self.in_features // self._config.group_size, -1)

    def _max_abs_scales(self, coeffs: mx.array) -> mx.array:
        """One scale per group that maps the largest ``|coeff|`` to ``code_max``."""
        scales = mx.abs(self._groups(coeffs)).max(axis=-1) / self._config.code_max
        return mx.maximum(scales, MIN_SCALE)

    def _mean_abs_scales(self, coeffs: mx.array) -> mx.array:
        """One scale per group: the mean ``|coeff|`` of the group."""
        return mx.maximum(mx.abs(self._groups(coeffs)).mean(axis=-1), MIN_SCALE)

    def group_scales(self) -> mx.array:
        """Scales in use, as stored: rounded to float16, returned as float32,
        shape ``(out, in // group_size)``."""
        if self.scale_rule == "max_abs":
            scales = self._max_abs_scales(self.coeffs)
        elif self.scale_rule == "mean_abs":
            scales = self._mean_abs_scales(self.coeffs)
        elif self.scale_rule == "learned":
            scales = mx.maximum(self.scales, MIN_SCALE)
        else:
            scales = mx.maximum(mx.exp(self.log_scales), MIN_SCALE)
        return scales.astype(mx.float16).astype(mx.float32)

    def _block_scales(self) -> mx.array:
        """Group scales repeated per block, shape ``(out, in // C, 1)``."""
        return mx.repeat(self.group_scales(), self._config.blocks_per_group, axis=1)[..., None]

    def _round_codes(self, x: mx.array) -> mx.array:
        """Codes for ``x = coeff / scale``: signs for ``"sign"``, otherwise ``x``
        clipped to ``[code_min, code_max]`` and rounded to the nearest integer."""
        cfg = self._config
        if cfg.code_format == "sign":
            return mx.where(x < 0, -1.0, 1.0)
        return mx.round(mx.clip(x, cfg.code_min, cfg.code_max))

    def _dequantized_codes(self) -> mx.array:
        """Code values ``scale * q`` with straight-through rounding, ``(out, in // C, P)``."""
        cfg = self._config
        scale = self._block_scales()
        if self.scale_rule in ("max_abs", "mean_abs"):
            q = self._round_codes(self.coeffs / scale)
            return self.coeffs + mx.stop_gradient(q * scale - self.coeffs)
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
        q = self._round_codes(self.coeffs / self._block_scales())
        return q.astype(mx.int8), self.group_scales().astype(mx.float16)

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

    def stored_bits(self) -> float:
        """Bits this layer stores: codes plus scales. The shared library is free."""
        groups = self.out_features * self.in_features // self._config.group_size
        return float(self.coeffs.size * self._config.bits_per_code + groups * SCALE_BITS)

    def bits_per_weight(self) -> float:
        return self.stored_bits() / (self.in_features * self.out_features)


def fit_genome_linear(
    genome: Genome, weight: mx.array | np.ndarray, layer_id: int
) -> GenomeLinear:
    """Genome layer that approximates a dense weight matrix of shape ``(out, in)``.

    The coefficients of each block are the least-squares fit of its ``C`` weights
    on its ``P`` hashed exons; if the exons are linearly dependent (``P > C``),
    the fit with the smallest norm is used. The scales follow the default scale
    rule of the code format; for ``"int"`` codes that is max-abs, one scale per
    group with the largest ``|coeff|`` mapped to ``code_max``. ``build_matrix()``
    and ``export()`` give the stored approximation, with the coefficients rounded
    to the codes of ``code_format``; the unrounded fit stays in ``coeffs``.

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
    layer.reset_scales()
    return layer
