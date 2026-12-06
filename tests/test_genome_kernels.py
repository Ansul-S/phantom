"""Fused genome kernels must match the reference layer exactly, up to float rounding."""

import mlx.core as mx
import numpy as np
import pytest

from phantom.genome import Genome, GenomeConfig, GenomeLinear
from phantom.kernels import genome_matvec_build, genome_matvec_table, pack_layer
from phantom.kernels.genome_matvec import exon_table, pack_codes, unpack_codes

KERNELS = [genome_matvec_build, genome_matvec_table]

# (library_size, block_size C, exons_per_block P, group_size)
CONFIGS = [
    (256, 16, 4, 64),  # the go/no-go setting
    (256, 8, 2, 64),
    (256, 32, 8, 64),
    (64, 16, 4, 32),
    (16, 16, 1, 16),
]


def _make_layer(config_tuple, in_features, out_features, seed=5, layer_id=3):
    library_size, block_size, exons_per_block, group_size = config_tuple
    cfg = GenomeConfig(
        library_size=library_size,
        block_size=block_size,
        exons_per_block=exons_per_block,
        group_size=group_size,
        seed=seed,
    )
    return GenomeLinear(Genome(cfg), in_features, out_features, layer_id)


def _expected(layer: GenomeLinear, x: mx.array) -> np.ndarray:
    """``x @ W.T`` in float64, with the library rounded to float16 as the kernels store it."""
    cfg = layer.config
    codes, scales = (np.array(a, dtype=np.float64) for a in layer.export())
    library = np.array(layer.library.astype(mx.float16), dtype=np.float64)
    indices = np.array(layer.exon_indices)
    block_scales = np.repeat(scales, cfg.blocks_per_group, axis=1)
    blocks = np.einsum("onp,onpc->onc", codes, library[indices]) * block_scales[..., None]
    weights = blocks.reshape(layer.out_features, layer.in_features)
    return np.array(x, dtype=np.float64) @ weights.T


def _assert_close(actual: mx.array, expected: np.ndarray, rel: float) -> None:
    actual = np.array(actual, dtype=np.float64)
    assert actual.shape == expected.shape
    tolerance = rel * np.abs(expected).max() + 1e-6
    assert np.abs(actual - expected).max() <= tolerance


# --- packing ------------------------------------------------------------------


def test_pack_unpack_round_trip():
    codes = np.random.default_rng(0).integers(-8, 8, size=101).astype(np.int8)
    words = pack_codes(codes)
    assert words.dtype == np.uint32 and words.size == 13
    assert np.array_equal(unpack_codes(words, codes.size), codes)


def test_pack_rejects_out_of_range_codes():
    with pytest.raises(ValueError):
        pack_codes(np.array([0, 8]))


def test_pack_layer_rejects_other_code_widths():
    layer = GenomeLinear(Genome(GenomeConfig(code_bits=3)), 64, 8, layer_id=0)
    with pytest.raises(ValueError):
        pack_layer(layer)


def test_packed_size_matches_bit_count():
    layer = _make_layer(CONFIGS[0], in_features=512, out_features=64)
    assert pack_layer(layer).stored_bytes() * 8 == layer.stored_bits()


# --- kernels ------------------------------------------------------------------


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("config_tuple", CONFIGS)
@pytest.mark.parametrize("in_features, out_features", [(128, 64), (512, 200), (128, 7)])
def test_kernel_matches_reference(kernel, config_tuple, in_features, out_features):
    layer = _make_layer(config_tuple, in_features, out_features)
    packed = pack_layer(layer)
    x = mx.random.normal((in_features,))
    _assert_close(kernel(packed, x), _expected(layer, x), rel=1e-4)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_on_smallest_layer(kernel):
    # Inputs this small are passed in Metal's constant address space.
    layer = _make_layer((2, 16, 1, 16), in_features=16, out_features=1)
    x = mx.random.normal((16,))
    _assert_close(kernel(pack_layer(layer), x), _expected(layer, x), rel=1e-4)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_handles_a_batch(kernel):
    layer = _make_layer(CONFIGS[0], in_features=256, out_features=96)
    x = mx.random.normal((3, 256))
    _assert_close(kernel(pack_layer(layer), x), _expected(layer, x), rel=1e-4)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_in_float16(kernel):
    layer = _make_layer(CONFIGS[0], in_features=256, out_features=96)
    x = mx.random.normal((256,)).astype(mx.float16)
    y = kernel(pack_layer(layer), x)
    assert y.dtype == mx.float16
    _assert_close(y, _expected(layer, x), rel=2e-3)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("rows_per_simdgroup, simdgroups", [(1, 1), (1, 8), (8, 4)])
def test_kernel_launch_shapes(kernel, rows_per_simdgroup, simdgroups):
    layer = _make_layer(CONFIGS[0], in_features=256, out_features=200)
    x = mx.random.normal((256,))
    y = kernel(
        pack_layer(layer), x, rows_per_simdgroup=rows_per_simdgroup, simdgroups=simdgroups
    )
    _assert_close(y, _expected(layer, x), rel=1e-4)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_matches_reference_layer_output(kernel):
    # The reference layer keeps its library in float32, so allow float16 rounding.
    layer = _make_layer(CONFIGS[0], in_features=512, out_features=128)
    x = mx.random.normal((512,))
    _assert_close(kernel(pack_layer(layer), x), np.array(layer(x), dtype=np.float64), rel=2e-3)


def test_exon_table_matches_numpy():
    layer = _make_layer(CONFIGS[0], in_features=128, out_features=8)
    packed = pack_layer(layer)
    x = mx.random.normal((2, 128))
    library = np.array(packed.library, dtype=np.float64)
    segments = np.array(x, dtype=np.float64).reshape(2, 128 // 16, 16)
    expected = np.einsum("bsc,ec->bse", segments, library)
    _assert_close(exon_table(packed, x), expected, rel=1e-5)


# --- validation ---------------------------------------------------------------


def test_build_kernel_rejects_library_larger_than_threadgroup_memory():
    layer = _make_layer((1024, 32, 4, 64), in_features=128, out_features=8)
    with pytest.raises(ValueError):
        genome_matvec_build(pack_layer(layer), mx.zeros((128,)))


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_rejects_wrong_input_size(kernel):
    packed = pack_layer(_make_layer(CONFIGS[0], in_features=128, out_features=8))
    with pytest.raises(ValueError):
        kernel(packed, mx.zeros((64,)))
