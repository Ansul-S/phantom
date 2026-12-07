"""Tests for the quantization-aware linear layer."""

from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from phantom.qat import QATLinear, float16_round
from phantom.rtn import symmetric_bits_per_weight, symmetric_rtn

SIGN = partial(symmetric_rtn, bits=1, group_size=64)
FOUR_BIT = partial(symmetric_rtn, bits=4, group_size=64)


def _inputs(seed: int = 0, shape: tuple[int, int] = (8, 128)) -> mx.array:
    return mx.array(np.random.default_rng(seed).normal(size=shape).astype(np.float32))


@pytest.mark.parametrize("quantize", [SIGN, FOUR_BIT, float16_round])
def test_forward_uses_stored_weights(quantize):
    mx.random.seed(0)
    layer = QATLinear(128, 32, quantize, 1.0)
    x = _inputs()
    expected = x @ quantize(layer.weight).T
    np.testing.assert_allclose(np.array(layer(x)), np.array(expected), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.array(layer.stored_weight()), np.array(quantize(layer.weight)))


def test_gradient_is_straight_through():
    mx.random.seed(0)
    layer = QATLinear(128, 32, SIGN, 1.25)
    x = _inputs()

    def loss_fn(model):
        return (model(x) ** 2).sum()

    _, grads = nn.value_and_grad(layer, loss_fn)(layer)

    # The gradient of the loss at the rounded weights, passed through unchanged.
    stored = layer.stored_weight()
    expected = mx.grad(lambda w: ((x @ w.T) ** 2).sum())(stored)
    np.testing.assert_allclose(np.array(grads["weight"]), np.array(expected), rtol=1e-5, atol=1e-4)
    assert mx.abs(grads["weight"]).sum().item() > 0


def test_only_the_latent_weight_is_trainable():
    layer = QATLinear(128, 32, SIGN, 1.25)
    assert [name for name, _ in tree_flatten(layer.trainable_parameters())] == ["weight"]


def test_initial_variance():
    mx.random.seed(0)
    layer = QATLinear(512, 256, float16_round, 16)
    assert np.var(np.array(layer.weight)) == pytest.approx(1 / 512, rel=0.02)


def test_stored_bits():
    layer = QATLinear(128, 32, SIGN, symmetric_bits_per_weight(1, 64))
    assert layer.bits_per_weight() == 1.25
    assert layer.stored_bits() == 1.25 * 128 * 32


def test_quantizer_can_be_swapped():
    mx.random.seed(0)
    layer = QATLinear(128, 32, float16_round, 16)
    x = _inputs()
    dense = layer(x)

    layer.set_quantizer(FOUR_BIT, symmetric_bits_per_weight(4, 64))

    assert layer.quantize is FOUR_BIT
    expected = x @ FOUR_BIT(layer.weight).T
    np.testing.assert_allclose(np.array(layer(x)), np.array(expected), rtol=1e-5, atol=1e-5)
    assert not np.allclose(np.array(layer(x)), np.array(dense))
    assert layer.stored_bits() == 4.25 * 128 * 32


@pytest.mark.parametrize(
    "in_features, out_features, quantize, bits",
    [
        (100, 32, SIGN, 1.25),  # in_features not a multiple of the group size
        (0, 32, float16_round, 16),
        (128, 0, float16_round, 16),
        (128, 32, float16_round, 0),
    ],
)
def test_invalid_arguments_are_rejected(in_features, out_features, quantize, bits):
    with pytest.raises(ValueError):
        QATLinear(in_features, out_features, quantize, bits)
