"""Checks that the package installs and that MLX runs on the Metal GPU.

Every benchmark and kernel test assumes a working GPU device, so a failure
here means the remaining results would not be meaningful.
"""

import mlx.core as mx
import numpy as np

import phantom


def test_package_version_is_set():
    assert phantom.__version__ == "0.1.0"


def test_metal_gpu_is_default_device():
    assert mx.metal.is_available()
    assert mx.default_device() == mx.gpu


def test_gpu_matmul_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((64, 32), dtype=np.float32)
    b = rng.standard_normal((32, 16), dtype=np.float32)

    result = mx.matmul(mx.array(a), mx.array(b))
    mx.eval(result)

    np.testing.assert_allclose(np.array(result), a @ b, rtol=1e-4, atol=1e-4)
