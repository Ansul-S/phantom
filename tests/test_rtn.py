"""Tests for the round-to-nearest baselines."""

import mlx.core as mx
import numpy as np
import pytest

from phantom.rtn import (
    affine_bits_per_weight,
    affine_rtn,
    symmetric_bits_per_weight,
    symmetric_rtn,
    ternary_bits_per_weight,
    ternary_rtn,
)


def _weight(seed: int = 0, shape: tuple[int, int] = (16, 256)) -> mx.array:
    return mx.array(np.random.default_rng(seed).normal(size=shape).astype(np.float32))


def _relative_error(approx: mx.array, weight: mx.array) -> float:
    return (mx.linalg.norm(approx - weight) / mx.linalg.norm(weight)).item()


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_symmetric_rtn_matches_reference(bits):
    weight = _weight()
    groups = np.array(weight).reshape(16, 4, 64)
    code_max = 2 ** (bits - 1) - 1
    scale = (np.abs(groups).max(axis=-1, keepdims=True) / code_max).astype(np.float16)
    scale = scale.astype(np.float32)
    codes = np.clip(np.round(groups / scale), -code_max - 1, code_max)
    expected = (codes * scale).reshape(16, 256)

    actual = np.array(symmetric_rtn(weight, bits, group_size=64))

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert len(np.unique(actual.reshape(16, 4, 64)[0, 0])) <= 2**bits


def test_sign_rtn_uses_mean_abs_scale():
    weight = _weight()
    groups = np.array(weight).reshape(16, 4, 64)
    scale = np.abs(groups).mean(axis=-1, keepdims=True).astype(np.float16).astype(np.float32)

    actual = np.array(symmetric_rtn(weight, 1, group_size=64)).reshape(16, 4, 64)

    np.testing.assert_allclose(np.abs(actual), np.broadcast_to(scale, actual.shape))
    np.testing.assert_array_equal(np.sign(actual), np.where(groups < 0, -1.0, 1.0))


def test_ternary_rtn_matches_reference():
    weight = _weight()
    groups = np.array(weight).reshape(16, 4, 64)
    scale = np.abs(groups).mean(axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
    expected = (np.clip(np.round(groups / scale), -1, 1) * scale).reshape(16, 256)

    actual = np.array(ternary_rtn(weight, group_size=64))

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    codes = actual.reshape(16, 4, 64) / scale
    assert set(np.unique(np.round(codes))) == {-1.0, 0.0, 1.0}


def test_affine_rtn_matches_mlx():
    weight = _weight()
    expected = mx.dequantize(*mx.quantize(weight, group_size=64, bits=4), group_size=64, bits=4)
    actual = affine_rtn(weight, 4, group_size=64)
    # Only the float16 rounding of scales and biases differs.
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=2e-3)


# Not from 1 bit: 2-bit symmetric codes are ternary with a max-abs scale, and on
# Gaussian weights they lose to sign codes with a mean-abs scale.
@pytest.mark.parametrize("quantize", [symmetric_rtn, affine_rtn])
def test_error_falls_as_bits_rise(quantize):
    bit_range = (2, 3, 4)
    weight = _weight()
    errors = [_relative_error(quantize(weight, bits), weight) for bits in bit_range]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 0.15


@pytest.mark.parametrize(
    "quantize, bits", [(symmetric_rtn, 1), (symmetric_rtn, 4), (affine_rtn, 4)]
)
def test_zero_weight_stays_zero(quantize, bits):
    out = quantize(mx.zeros((4, 64)), bits)
    assert not mx.any(out).item() and not mx.any(mx.isnan(out)).item()


def test_ternary_zero_weight_stays_zero():
    out = ternary_rtn(mx.zeros((4, 64)))
    assert not mx.any(out).item() and not mx.any(mx.isnan(out)).item()


def test_bits_per_weight():
    assert symmetric_bits_per_weight(1, 64) == 1.25
    assert symmetric_bits_per_weight(4, 64) == 4.25
    assert affine_bits_per_weight(4, 64) == 4.5
    assert ternary_bits_per_weight(64) == pytest.approx(1.5850 + 0.25, abs=1e-4)


@pytest.mark.parametrize(
    "quantize, bits, shape",
    [
        (symmetric_rtn, 0, (4, 64)),
        (symmetric_rtn, 9, (4, 64)),
        (symmetric_rtn, 4, (64,)),
        (symmetric_rtn, 4, (4, 100)),
        (affine_rtn, 1, (4, 64)),
        (affine_rtn, 4, (4, 100)),
    ],
)
def test_invalid_arguments_are_rejected(quantize, bits, shape):
    with pytest.raises(ValueError):
        quantize(mx.zeros(shape), bits)


@pytest.mark.parametrize("shape, group_size", [((64,), 64), ((4, 100), 64), ((4, 64), 0)])
def test_ternary_invalid_arguments_are_rejected(shape, group_size):
    with pytest.raises(ValueError):
        ternary_rtn(mx.zeros(shape), group_size)
