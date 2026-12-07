"""Tests for the reference genome layer."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from phantom.genome import (
    MIN_SCALE,
    SCALE_BITS,
    SCALE_RULES,
    TERNARY_CODE_BITS,
    Genome,
    GenomeConfig,
    GenomeLinear,
    exon_indices,
    fit_genome_linear,
    mix32,
)
from phantom.rtn import symmetric_rtn, ternary_rtn

FORMAT_RULES = [(code_format, rule) for code_format, rules in SCALE_RULES.items() for rule in rules]
"""Every allowed (code format, scale rule) pair."""

DERIVED_RULES = [("int", "max_abs"), ("ternary", "mean_abs"), ("sign", "mean_abs")]
"""Pairs whose scales are derived from the coefficients in every forward pass."""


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


@pytest.mark.parametrize("code_format, scale_rule", FORMAT_RULES)
def test_build_matrix_matches_formula(code_format, scale_rule):
    cfg = GenomeConfig(
        library_size=8,
        block_size=4,
        exons_per_block=2,
        group_size=8,
        seed=11,
        code_format=code_format,
    )
    genome = Genome(cfg)
    layer = GenomeLinear(genome, in_features=16, out_features=3, layer_id=2, scale_rule=scale_rule)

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


TRAINABLE = {
    "max_abs": {"coeffs"},
    "mean_abs": {"coeffs"},
    "learned": {"coeffs", "scales"},
    "learned_log": {"coeffs", "log_scales"},
}


def _square_loss(model, inputs):
    return (model(inputs) ** 2).mean()


@pytest.mark.parametrize("code_format, scale_rule", FORMAT_RULES)
def test_trainable_parameters_follow_the_scale_rule(code_format, scale_rule):
    genome = Genome(GenomeConfig(code_format=code_format))
    layer = GenomeLinear(genome, in_features=64, out_features=8, layer_id=0, scale_rule=scale_rule)
    assert set(layer.trainable_parameters()) == TRAINABLE[scale_rule]


@pytest.mark.parametrize("code_format, scale_rule", FORMAT_RULES)
def test_gradients_reach_every_parameter(code_format, scale_rule):
    genome = Genome(GenomeConfig(code_format=code_format))
    layer = GenomeLinear(
        genome, in_features=128, out_features=32, layer_id=0, scale_rule=scale_rule
    )
    x = mx.random.normal((4, 128))

    _, grads = nn.value_and_grad(layer, _square_loss)(layer, x)

    assert set(grads) == TRAINABLE[scale_rule]
    for grad in grads.values():
        assert mx.all(mx.isfinite(grad)).item()
        assert mx.abs(grad).sum().item() > 0


@pytest.mark.parametrize("code_format, scale_rule", DERIVED_RULES)
def test_derived_rules_pass_the_gradient_straight_through(code_format, scale_rule):
    genome = Genome(GenomeConfig(code_format=code_format))
    layer = GenomeLinear(
        genome, in_features=128, out_features=32, layer_id=0, scale_rule=scale_rule
    )
    x = mx.random.normal((4, 128))
    exons = layer.library[layer.exon_indices]

    _, grads = nn.value_and_grad(layer, _square_loss)(layer, x)

    def loss_of_codes(codes):
        weight = (codes[..., None] * exons).sum(axis=2).reshape(32, 128)
        return ((x @ weight.T) ** 2).mean()

    # The gradient of the loss at the rounded codes, applied unchanged to coeffs.
    stored = layer._dequantized_codes()
    expected = mx.grad(loss_of_codes)(stored)
    np.testing.assert_allclose(np.array(grads["coeffs"]), np.array(expected), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("scale_rule", SCALE_RULES["int"])
def test_every_int_rule_starts_at_max_abs_scales(scale_rule):
    mx.random.seed(3)
    layer = GenomeLinear(
        Genome(), in_features=128, out_features=16, layer_id=0, scale_rule=scale_rule
    )
    expected = layer._max_abs_scales(layer.coeffs).astype(mx.float16).astype(mx.float32)
    np.testing.assert_allclose(np.array(layer.group_scales()), np.array(expected), rtol=1e-3)


@pytest.mark.parametrize(
    "scale_rule, name, value",
    [("learned", "scales", 0.0), ("learned", "scales", -0.01), ("learned_log", "log_scales", -1e3)],
)
def test_learned_scales_stay_positive(scale_rule, name, value):
    # Training can push a learned scale to zero or below; it must not give NaN.
    layer = GenomeLinear(
        Genome(), in_features=64, out_features=4, layer_id=0, scale_rule=scale_rule
    )
    setattr(layer, name, mx.full(getattr(layer, name).shape, value))

    assert layer.group_scales().min().item() >= MIN_SCALE
    assert mx.all(mx.isfinite(layer.build_matrix())).item()
    codes, scales = layer.export()
    assert scales.min().item() > 0 and mx.all(mx.isfinite(codes.astype(mx.float32))).item()


def test_codes_are_signed_4_bit_integers():
    layer = GenomeLinear(Genome(), in_features=128, out_features=32, layer_id=0)
    codes, scales = layer.export()
    assert codes.dtype == mx.int8 and scales.dtype == mx.float16
    assert codes.min().item() >= -8 and codes.max().item() <= 7


@pytest.mark.parametrize("scale_rule", SCALE_RULES["int"])
def test_bit_count_matches_formula(scale_rule):
    cfg = GenomeConfig(block_size=16, exons_per_block=4, group_size=64)
    assert cfg.bits_per_weight == pytest.approx(4 * 4 / 16 + 16 / 64)  # 1.25

    layer = GenomeLinear(
        Genome(cfg), in_features=256, out_features=48, layer_id=0, scale_rule=scale_rule
    )
    assert layer.stored_bits() == 256 * 48 * cfg.bits_per_weight
    assert layer.bits_per_weight() == pytest.approx(1.25)


def test_initial_weight_scale():
    layer = GenomeLinear(Genome(), in_features=512, out_features=256, layer_id=0)
    std = layer.build_matrix().std().item()
    assert std == pytest.approx(1 / math.sqrt(512), rel=0.2)


def test_zero_coefficients_build_zero_matrix():
    # Scales are floored above zero in float16, so empty groups give 0, not NaN.
    layer = GenomeLinear(Genome(), in_features=64, out_features=4, layer_id=0)
    layer.coeffs = mx.zeros_like(layer.coeffs)
    assert layer.group_scales().astype(mx.float16).min().item() > 0
    assert not mx.any(layer.build_matrix()).item()
    assert not mx.any(layer.export()[0]).item()


# --- code formats -------------------------------------------------------------


@pytest.mark.parametrize(
    "code_format, exons_per_block, bits_per_code, bits_per_weight",
    [
        ("int", 4, 4.0, 4 * 4 / 16 + 16 / 64),
        ("ternary", 10, TERNARY_CODE_BITS, 10 * math.log2(3) / 16 + 16 / 64),
        ("sign", 16, 1.0, 16 / 16 + 16 / 64),
    ],
)
def test_bits_per_code_and_weight(code_format, exons_per_block, bits_per_code, bits_per_weight):
    cfg = GenomeConfig(
        block_size=16, exons_per_block=exons_per_block, group_size=64, code_format=code_format
    )
    assert cfg.bits_per_code == pytest.approx(bits_per_code)
    assert cfg.bits_per_weight == pytest.approx(bits_per_weight)

    layer = GenomeLinear(Genome(cfg), in_features=256, out_features=48, layer_id=0)
    assert layer.stored_bits() == pytest.approx(256 * 48 * bits_per_weight)


def test_ternary_stored_bits_count_log2_3_per_code():
    cfg = GenomeConfig(block_size=16, exons_per_block=10, group_size=64, code_format="ternary")
    layer = GenomeLinear(Genome(cfg), in_features=128, out_features=8, layer_id=0)
    codes = 8 * (128 // 16) * 10
    groups = 8 * 128 // 64
    assert isinstance(layer.stored_bits(), float)
    assert layer.stored_bits() == pytest.approx(codes * math.log2(3) + groups * SCALE_BITS)


@pytest.mark.parametrize("code_format, default", DERIVED_RULES)
def test_default_scale_rule_follows_the_code_format(code_format, default):
    genome = Genome(GenomeConfig(code_format=code_format))
    layer = GenomeLinear(genome, in_features=64, out_features=8, layer_id=0)
    assert layer.scale_rule == default == SCALE_RULES[code_format][0]


@pytest.mark.parametrize(
    "code_format, scale_rule",
    [("sign", "max_abs"), ("int", "mean_abs"), ("ternary", "learned"), ("ternary", "learned_log")],
)
def test_scale_rule_must_suit_the_code_format(code_format, scale_rule):
    genome = Genome(GenomeConfig(code_format=code_format))
    with pytest.raises(ValueError):
        GenomeLinear(genome, in_features=64, out_features=8, layer_id=0, scale_rule=scale_rule)


@pytest.mark.parametrize(
    "code_format, exons_per_block, quantize",
    [
        ("int", 4, lambda w, g: symmetric_rtn(w, bits=4, group_size=g)),
        ("ternary", 10, lambda w, g: ternary_rtn(w, group_size=g)),
        ("sign", 16, lambda w, g: symmetric_rtn(w, bits=1, group_size=g)),
    ],
    ids=["int4-symmetric", "ternary", "sign"],
)
def test_codes_match_the_baseline_quantizer(code_format, exons_per_block, quantize):
    # The genome rounds its coefficients exactly as the trained baselines round
    # their weights: same codes, same scale rule, one scale per group.
    cfg = GenomeConfig(
        block_size=16, exons_per_block=exons_per_block, group_size=64, code_format=code_format
    )
    mx.random.seed(5)
    layer = GenomeLinear(Genome(cfg), in_features=256, out_features=12, layer_id=0)
    flat = (layer.out_features, -1)
    group_codes = cfg.blocks_per_group * exons_per_block

    expected = quantize(layer.coeffs.reshape(flat), group_codes)

    np.testing.assert_allclose(
        np.array(layer._dequantized_codes().reshape(flat)), np.array(expected), rtol=1e-6, atol=1e-7
    )
    codes, scales = layer.export()
    per_code_scale = np.repeat(np.array(scales, dtype=np.float32), group_codes, axis=1)
    np.testing.assert_array_equal(
        np.array(codes.reshape(flat), dtype=np.float32), np.array(expected) / per_code_scale
    )


@pytest.mark.parametrize("code_format, values", [("ternary", {-1, 0, 1}), ("sign", {-1, 1})])
def test_exported_codes_use_the_format_values(code_format, values):
    cfg = GenomeConfig(block_size=16, exons_per_block=8, group_size=64, code_format=code_format)
    layer = GenomeLinear(Genome(cfg), in_features=256, out_features=32, layer_id=0)
    codes, scales = layer.export()
    assert codes.dtype == mx.int8 and scales.dtype == mx.float16
    assert set(np.unique(np.array(codes)).tolist()) == values


# --- least-squares fit ----------------------------------------------------------


def _unrounded_matrix(layer: GenomeLinear) -> np.ndarray:
    """Weights built from the unrounded fit in ``coeffs``."""
    exons = np.array(layer.library)[np.array(layer.exon_indices)]
    blocks = (np.array(layer.coeffs)[..., None] * exons).sum(axis=2)
    return blocks.reshape(layer.out_features, layer.in_features)


def test_fit_recovers_a_genome_layer_exactly():
    cfg = GenomeConfig(library_size=64, block_size=16, exons_per_block=4, group_size=32, seed=5)
    original = GenomeLinear(Genome(cfg), in_features=96, out_features=12, layer_id=7)

    fitted = fit_genome_linear(Genome(cfg), original.build_matrix(), layer_id=7)

    for actual, expected in zip(fitted.export(), original.export()):
        np.testing.assert_array_equal(np.array(actual), np.array(expected))
    np.testing.assert_allclose(
        np.array(fitted.build_matrix()), np.array(original.build_matrix()), rtol=1e-5, atol=1e-6
    )


def test_fit_residual_is_orthogonal_to_the_block_exons():
    cfg = GenomeConfig(library_size=32, block_size=8, exons_per_block=3, group_size=16, seed=1)
    weight = np.random.default_rng(0).normal(size=(5, 32)).astype(np.float32)

    layer = fit_genome_linear(Genome(cfg), weight, layer_id=0)

    residual = (weight - _unrounded_matrix(layer)).reshape(5, -1, cfg.block_size)
    exons = np.array(layer.library)[np.array(layer.exon_indices)]  # (5, 4, P, C)
    np.testing.assert_allclose(np.einsum("obpc,obc->obp", exons, residual), 0, atol=1e-4)


@pytest.mark.parametrize("exons_per_block", [8, 12])
def test_fit_is_exact_before_rounding_when_exons_span_the_block(exons_per_block):
    # P = C gives a unique fit; P > C gives the minimum-norm fit. Both are exact.
    cfg = GenomeConfig(
        library_size=32, block_size=8, exons_per_block=exons_per_block, group_size=16
    )
    weight = np.random.default_rng(1).normal(size=(6, 48)).astype(np.float32)

    layer = fit_genome_linear(Genome(cfg), weight, layer_id=0)

    np.testing.assert_allclose(_unrounded_matrix(layer), weight, atol=1e-4)
    assert layer.coeffs.shape == (6, 48 // cfg.block_size, exons_per_block)
    assert layer.group_scales().shape == (6, 48 // cfg.group_size)


def test_fit_rounds_codes_with_max_abs_scales():
    weight = np.random.default_rng(2).normal(size=(8, 128)).astype(np.float32)
    layer = fit_genome_linear(Genome(), weight, layer_id=0)

    codes, scales = layer.export()
    assert codes.min().item() >= -8 and codes.max().item() <= 7
    # The largest coefficient of each group lands on code_max (or -code_max).
    assert np.all(np.abs(np.array(codes)).reshape(8, 2, -1).max(axis=-1) == 7)


def test_fit_of_zero_weight_is_zero():
    layer = fit_genome_linear(Genome(), np.zeros((4, 64), np.float32), layer_id=0)
    assert not mx.any(layer.build_matrix()).item()


def test_fit_rejects_bad_weight_shapes():
    with pytest.raises(ValueError):
        fit_genome_linear(Genome(), np.zeros(64, np.float32), layer_id=0)
    with pytest.raises(ValueError):
        fit_genome_linear(Genome(), np.zeros((4, 100), np.float32), layer_id=0)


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
        {"code_format": "int4"},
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


def test_default_scale_rule_is_max_abs():
    layer = GenomeLinear(Genome(), in_features=64, out_features=8, layer_id=0)
    assert layer.scale_rule == "max_abs"
    assert set(layer.trainable_parameters()) == TRAINABLE["max_abs"]


def test_unknown_scale_rule_is_rejected():
    with pytest.raises(ValueError):
        GenomeLinear(Genome(), in_features=64, out_features=8, layer_id=0, scale_rule="mean")
