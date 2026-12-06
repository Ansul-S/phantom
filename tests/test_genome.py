"""Tests for the reference genome layer."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from phantom.genome import Genome, GenomeConfig, GenomeLinear, exon_indices, mix32


def _pure_python_mix32(x: int) -> int:
    mask = 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & mask
    x ^= x >> 15
    x = (x * 0x846CA68B) & mask
    x ^= x >> 16
    return x


# --- hash ---------------------------------------------------------------------


def test_mix32_matches_pure_python():
    values = [0, 1, 12345, 0xDEADBEEF, 0xFFFFFFFF]
    expected = [_pure_python_mix32(v) for v in values]
    assert mix32(np.array(values, dtype=np.uint32)).tolist() == expected


def test_hash_matches_recorded_values():
    # Fused kernels reimplement this hash. If these values change, the kernels
    # must change with them.
    assert exon_indices(0, 0, 4, 256, 4).tolist() == [
        [0, 83, 166, 249],
        [192, 231, 14, 53],
        [129, 118, 107, 96],
        [221, 162, 103, 44],
    ]
    assert exon_indices(7, 3, 2, 256, 4).tolist() == [
        [236, 37, 94, 151],
        [124, 93, 62, 31],
    ]


def test_hash_depends_on_seed_and_layer():
    base = exon_indices(0, 5, 64, 256, 4)
    assert np.array_equal(base, exon_indices(0, 5, 64, 256, 4))
    assert not np.array_equal(base, exon_indices(1, 5, 64, 256, 4))
    assert not np.array_equal(base, exon_indices(0, 6, 64, 256, 4))


@pytest.mark.parametrize("library_size, exons_per_block", [(8, 8), (16, 4), (256, 8)])
def test_exons_within_a_block_are_distinct(library_size, exons_per_block):
    indices = exon_indices(3, 1, 4096, library_size, exons_per_block)
    assert indices.max() < library_size
    for row in indices:
        assert len(set(row.tolist())) == exons_per_block


def test_hash_spreads_evenly_over_library():
    library_size, exons_per_block, n_blocks = 256, 4, 65536
    indices = exon_indices(0, 0, n_blocks, library_size, exons_per_block)
    counts = np.bincount(indices.ravel(), minlength=library_size)
    expected = n_blocks * exons_per_block / library_size  # 1024; one std is about 32
    assert np.all(np.abs(counts - expected) < 0.15 * expected)


# --- layer --------------------------------------------------------------------


def test_build_matrix_matches_formula():
    cfg = GenomeConfig(library_size=8, block_size=4, exons_per_block=2, group_size=8, seed=11)
    genome = Genome(cfg)
    layer = GenomeLinear(genome, in_features=16, out_features=3, layer_id=2)

    codes, scales = (np.array(a, dtype=np.float32) for a in layer.export())
    library = np.array(genome.library)
    n_col_blocks = 16 // cfg.block_size
    indices = exon_indices(cfg.seed, 2, 3 * n_col_blocks, cfg.library_size, cfg.exons_per_block)

    expected = np.zeros((3, 16), dtype=np.float32)
    for row in range(3):
        for col_block in range(n_col_blocks):
            scale = scales[row, col_block * cfg.block_size // cfg.group_size]
            block = slice(col_block * cfg.block_size, (col_block + 1) * cfg.block_size)
            for p in range(cfg.exons_per_block):
                exon = library[indices[row * n_col_blocks + col_block, p]]
                expected[row, block] += scale * codes[row, col_block, p] * exon

    np.testing.assert_allclose(np.array(layer.build_matrix()), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("batch_shape", [(3,), (2, 5)])
def test_forward_shape_and_value(batch_shape):
    layer = GenomeLinear(Genome(), in_features=128, out_features=64, layer_id=0)
    x = mx.random.normal((*batch_shape, 128))
    y = layer(x)
    assert y.shape == (*batch_shape, 64)
    np.testing.assert_allclose(
        np.array(y), np.array(x @ layer.build_matrix().T), rtol=1e-5, atol=1e-5
    )


def test_only_codes_and_scales_are_trainable():
    layer = GenomeLinear(Genome(), in_features=64, out_features=8, layer_id=0)
    assert set(layer.trainable_parameters()) == {"coeffs", "scales"}


def test_gradients_reach_codes_and_scales():
    layer = GenomeLinear(Genome(), in_features=128, out_features=32, layer_id=0)
    x = mx.random.normal((4, 128))

    def loss_fn(model, inputs):
        return (model(inputs) ** 2).mean()

    _, grads = nn.value_and_grad(layer, loss_fn)(layer, x)
    assert mx.abs(grads["coeffs"]).sum().item() > 0
    assert mx.abs(grads["scales"]).sum().item() > 0


def test_codes_are_signed_4_bit_integers():
    layer = GenomeLinear(Genome(), in_features=128, out_features=32, layer_id=0)
    codes, scales = layer.export()
    assert codes.dtype == mx.int8 and scales.dtype == mx.float16
    assert codes.min().item() >= -8 and codes.max().item() <= 7


def test_bit_count_matches_formula():
    cfg = GenomeConfig(block_size=16, exons_per_block=4, group_size=64)
    assert cfg.bits_per_weight == pytest.approx(4 * 4 / 16 + 16 / 64)  # 1.25

    layer = GenomeLinear(Genome(cfg), in_features=256, out_features=48, layer_id=0)
    assert layer.stored_bits() == 256 * 48 * cfg.bits_per_weight
    assert layer.bits_per_weight() == pytest.approx(1.25)


def test_initial_weight_scale():
    layer = GenomeLinear(Genome(), in_features=512, out_features=256, layer_id=0)
    std = layer.build_matrix().std().item()
    assert std == pytest.approx(1 / math.sqrt(512), rel=0.2)


# --- validation ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"library_size": 100},
        {"library_size": 1},
        {"exons_per_block": 0},
        {"library_size": 8, "exons_per_block": 9},
        {"block_size": 16, "group_size": 24},
        {"code_bits": 1},
        {"seed": -1},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        GenomeConfig(**kwargs)


def test_in_features_must_fit_groups():
    with pytest.raises(ValueError):
        GenomeLinear(Genome(), in_features=100, out_features=8, layer_id=0)


def test_layer_id_cannot_be_reused():
    genome = Genome()
    GenomeLinear(genome, in_features=64, out_features=8, layer_id=0)
    with pytest.raises(ValueError):
        GenomeLinear(genome, in_features=64, out_features=8, layer_id=0)
