"""Fused matrix-vector products for genome layers.

Both kernels compute ``y = W x`` for a :class:`~phantom.genome.GenomeLinear`
directly from its stored state (packed 4-bit codes and float16 scales), the
shared exon library and the hash. Neither writes ``W`` to device memory.

**Build kernel** (:func:`genome_matvec_build`)
    Each threadgroup copies the exon library into threadgroup memory. For each
    block, a thread rebuilds the ``C`` weights in registers from ``P`` exons and
    multiplies them with the matching slice of ``x``. Cost: about ``P + 1``
    multiply-adds per weight.

**Table kernel** (:func:`genome_matvec_table`)
    Uses ``W_block x_seg = sum_p c_p (L[e_p] . x_seg)``. A first pass computes
    the dot product of every exon with every input segment, a table of shape
    ``(in / C, library_size)`` per input vector. A second pass needs only ``P``
    table lookups per block. Cost: ``P / C`` multiply-adds per weight, plus
    ``library_size`` per input element for the table, which is shared by all
    output rows.

Both kernels follow the hash in :func:`phantom.genome.exon_indices` exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from phantom.genome import GenomeConfig, GenomeLinear

SIMD_WIDTH = 32
THREADGROUP_MEMORY_BYTES = 32 * 1024
"""Threadgroup memory available to one threadgroup on Apple GPUs."""

_HEADER = """
inline uint phantom_mix32(uint x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// Signed 4-bit code k, stored as (code + 8) in nibble (k % 8) of word k / 8.
// Templated on the pointer type: MLX passes very small inputs in the constant
// address space and larger ones in device memory.
template <typename CodePtr>
inline int phantom_code(CodePtr codes, uint k) {
    return int((codes[k >> 3] >> ((k & 7u) * 4u)) & 0xFu) - 8;
}
"""

# Shared by both kernels: which rows this simdgroup handles, and the per-layer hash key.
_ROW_SETUP = """
    const uint batch = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_simdgroup;
    const uint first_row =
        (threadgroup_position_in_grid.x * SIMDGROUPS + simdgroup_index_in_threadgroup)
        * ROWS_PER_SIMDGROUP;
    const uint layer_key = phantom_mix32(meta[0] ^ phantom_mix32(meta[1]));
    constexpr uint NB = IN / C;
    constexpr uint GROUPS = IN / GROUP;
    constexpr uint BLOCKS_PER_GROUP = GROUP / C;
    constexpr uint LIB_MASK = LIB - 1;
"""

_BUILD_SOURCE = (
    """
    threadgroup half lib[LIB * C];
    for (uint i = thread_index_in_threadgroup; i < LIB * C; i += SIMDGROUPS * 32) {
        lib[i] = library[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    + _ROW_SETUP
    + """
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
        const uint row = first_row + r;
        if (row >= OUT) {
            break;
        }
        float acc = 0.0f;
        for (uint cb = lane; cb < NB; cb += 32) {
            const uint block = row * NB + cb;
            const uint h = phantom_mix32(layer_key ^ block);
            const uint base = h & LIB_MASK;
            const uint step = (phantom_mix32(h ^ 0x9E3779B9u) | 1u) & LIB_MASK;

            float w[C];
            for (uint j = 0; j < C; ++j) {
                w[j] = 0.0f;
            }
            for (uint p = 0; p < P; ++p) {
                const float q = float(phantom_code(codes, block * P + p));
                const threadgroup half* exon = lib + ((base + p * step) & LIB_MASK) * C;
                for (uint j = 0; j < C; ++j) {
                    w[j] += q * float(exon[j]);
                }
            }

            float dot = 0.0f;
            const uint x0 = batch * IN + cb * C;
            for (uint j = 0; j < C; ++j) {
                dot += w[j] * float(x[x0 + j]);
            }
            acc += float(scales[row * GROUPS + cb / BLOCKS_PER_GROUP]) * dot;
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            y[batch * OUT + row] = T(acc);
        }
    }
"""
)

_TABLE_SOURCE = """
    const uint e = thread_position_in_grid.x;
    const uint cb = thread_position_in_grid.y;
    const uint batch = thread_position_in_grid.z;
    const uint x0 = batch * IN + cb * C;
    float dot = 0.0f;
    for (uint j = 0; j < C; ++j) {
        dot += float(library[e * C + j]) * float(x[x0 + j]);
    }
    table[(batch * (IN / C) + cb) * LIB + e] = dot;
"""

_GATHER_SOURCE = (
    _ROW_SETUP
    + """
    for (uint r = 0; r < ROWS_PER_SIMDGROUP; ++r) {
        const uint row = first_row + r;
        if (row >= OUT) {
            break;
        }
        float acc = 0.0f;
        for (uint cb = lane; cb < NB; cb += 32) {
            const uint block = row * NB + cb;
            const uint h = phantom_mix32(layer_key ^ block);
            const uint base = h & LIB_MASK;
            const uint step = (phantom_mix32(h ^ 0x9E3779B9u) | 1u) & LIB_MASK;
            const auto d = table + (batch * NB + cb) * LIB;

            float dot = 0.0f;
            for (uint p = 0; p < P; ++p) {
                dot += float(phantom_code(codes, block * P + p)) * d[(base + p * step) & LIB_MASK];
            }
            acc += float(scales[row * GROUPS + cb / BLOCKS_PER_GROUP]) * dot;
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            y[batch * OUT + row] = T(acc);
        }
    }
"""
)

_build_kernel = mx.fast.metal_kernel(
    name="phantom_genome_matvec_build",
    input_names=["codes", "scales", "library", "meta", "x"],
    output_names=["y"],
    source=_BUILD_SOURCE,
    header=_HEADER,
)

_table_kernel = mx.fast.metal_kernel(
    name="phantom_genome_exon_table",
    input_names=["library", "x"],
    output_names=["table"],
    source=_TABLE_SOURCE,
)

_gather_kernel = mx.fast.metal_kernel(
    name="phantom_genome_matvec_gather",
    input_names=["codes", "scales", "meta", "table"],
    output_names=["y"],
    source=_GATHER_SOURCE,
    header=_HEADER,
)


@dataclass(frozen=True)
class PackedGenomeLayer:
    """What a fused kernel reads for one genome layer.

    Attributes:
        codes: Packed 4-bit codes, ``uint32``. Code ``k`` (row-major over
            ``(out, in // C, P)``) is stored as ``code + 8`` in nibble ``k % 8``
            of word ``k // 8``.
        scales: ``float16`` scales, shape ``(out, in // group_size)``.
        library: The shared exon library in ``float16``, shape ``(library_size, C)``.
        meta: ``uint32`` array ``[seed, layer_id]`` used by the hash.
        in_features: Input size.
        out_features: Output size.
        config: The genome configuration.
    """

    codes: mx.array
    scales: mx.array
    library: mx.array
    meta: mx.array
    in_features: int
    out_features: int
    config: GenomeConfig

    def stored_bytes(self) -> int:
        """Bytes read per product: packed codes plus scales. The library is shared."""
        return self.codes.nbytes + self.scales.nbytes


def pack_codes(codes: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit codes (values -8..7) into ``uint32`` words, 8 codes per word."""
    flat = np.asarray(codes, dtype=np.int64).ravel()
    if flat.size and (flat.min() < -8 or flat.max() > 7):
        raise ValueError("codes must lie in [-8, 7]")
    padded = np.zeros(-(-flat.size // 8) * 8, dtype=np.uint32)
    padded[: flat.size] = (flat + 8).astype(np.uint32)
    nibbles = padded.reshape(-1, 8)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    return np.bitwise_or.reduce(nibbles << shifts, axis=1).astype(np.uint32)


def unpack_codes(words: np.ndarray, count: int) -> np.ndarray:
    """Inverse of :func:`pack_codes`: the first ``count`` codes as ``int8``."""
    words = np.asarray(words, dtype=np.uint32)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    nibbles = (words[:, None] >> shifts) & np.uint32(0xF)
    return (nibbles.ravel()[:count].astype(np.int16) - 8).astype(np.int8)


def pack_layer(layer: GenomeLinear) -> PackedGenomeLayer:
    """Convert a trained :class:`GenomeLinear` into the form the kernels read."""
    cfg = layer.config
    if cfg.code_bits != 4:
        raise ValueError(f"fused kernels support 4-bit codes only, got {cfg.code_bits}")
    codes, scales = layer.export()
    mx.eval(codes, scales)
    return PackedGenomeLayer(
        codes=mx.array(pack_codes(np.array(codes))),
        scales=scales,
        library=layer.library.astype(mx.float16),
        meta=mx.array([cfg.seed, layer.layer_id], dtype=mx.uint32),
        in_features=layer.in_features,
        out_features=layer.out_features,
        config=cfg,
    )


def _as_batch(packed: PackedGenomeLayer, x: mx.array) -> tuple[mx.array, bool]:
    if x.ndim not in (1, 2) or x.shape[-1] != packed.in_features:
        raise ValueError(
            f"x must have shape (in,) or (batch, in) with in={packed.in_features}, got {x.shape}"
        )
    if x.dtype not in (mx.float32, mx.float16):
        raise ValueError(f"x must be float32 or float16, got {x.dtype}")
    return (x[None] if x.ndim == 1 else x), x.ndim == 1


def _row_launch(
    packed: PackedGenomeLayer, batch: int, rows_per_simdgroup: int, simdgroups: int
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if rows_per_simdgroup < 1 or not 1 <= simdgroups <= 32:
        raise ValueError("rows_per_simdgroup must be >= 1 and simdgroups in [1, 32]")
    rows_per_group = rows_per_simdgroup * simdgroups
    n_groups = -(-packed.out_features // rows_per_group)
    threads = simdgroups * SIMD_WIDTH
    return (n_groups * threads, 1, batch), (threads, 1, 1)


def _shape_template(packed: PackedGenomeLayer, dtype: mx.Dtype) -> list[tuple[str, object]]:
    cfg = packed.config
    return [
        ("T", dtype),
        ("IN", packed.in_features),
        ("OUT", packed.out_features),
        ("C", cfg.block_size),
        ("P", cfg.exons_per_block),
        ("LIB", cfg.library_size),
        ("GROUP", cfg.group_size),
    ]


def genome_matvec_build(
    packed: PackedGenomeLayer,
    x: mx.array,
    *,
    rows_per_simdgroup: int = 4,
    simdgroups: int = 8,
) -> mx.array:
    """``x @ W.T`` with weights rebuilt on the chip. ``x`` is ``(in,)`` or ``(batch, in)``."""
    cfg = packed.config
    library_bytes = cfg.library_size * cfg.block_size * 2
    if library_bytes > THREADGROUP_MEMORY_BYTES:
        raise ValueError(
            f"exon library needs {library_bytes} bytes of threadgroup memory; "
            f"the limit is {THREADGROUP_MEMORY_BYTES}"
        )
    xb, squeeze = _as_batch(packed, x)
    grid, threadgroup = _row_launch(packed, xb.shape[0], rows_per_simdgroup, simdgroups)
    (y,) = _build_kernel(
        inputs=[packed.codes, packed.scales, packed.library, packed.meta, xb],
        template=_shape_template(packed, x.dtype)
        + [("ROWS_PER_SIMDGROUP", rows_per_simdgroup), ("SIMDGROUPS", simdgroups)],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(xb.shape[0], packed.out_features)],
        output_dtypes=[x.dtype],
    )
    return y[0] if squeeze else y


def exon_table(packed: PackedGenomeLayer, x: mx.array) -> mx.array:
    """Dot product of every exon with every input segment: ``(batch, in // C, library_size)``."""
    cfg = packed.config
    xb, _ = _as_batch(packed, x)
    n_col_blocks = packed.in_features // cfg.block_size
    (table,) = _table_kernel(
        inputs=[packed.library, xb],
        template=[("IN", packed.in_features), ("C", cfg.block_size), ("LIB", cfg.library_size)],
        grid=(cfg.library_size, n_col_blocks, xb.shape[0]),
        threadgroup=(min(cfg.library_size, 256), 1, 1),
        output_shapes=[(xb.shape[0], n_col_blocks, cfg.library_size)],
        output_dtypes=[mx.float32],
    )
    return table


def genome_matvec_table(
    packed: PackedGenomeLayer,
    x: mx.array,
    *,
    rows_per_simdgroup: int = 4,
    simdgroups: int = 8,
) -> mx.array:
    """``x @ W.T`` through the exon table. ``x`` is ``(in,)`` or ``(batch, in)``."""
    xb, squeeze = _as_batch(packed, x)
    table = exon_table(packed, xb)
    grid, threadgroup = _row_launch(packed, xb.shape[0], rows_per_simdgroup, simdgroups)
    (y,) = _gather_kernel(
        inputs=[packed.codes, packed.scales, packed.meta, table],
        template=_shape_template(packed, x.dtype)
        + [("ROWS_PER_SIMDGROUP", rows_per_simdgroup), ("SIMDGROUPS", simdgroups)],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(xb.shape[0], packed.out_features)],
        output_dtypes=[x.dtype],
    )
    return y[0] if squeeze else y
