"""Phase 1 go/no-go benchmark for the fused genome kernels.

Times ``y = W x`` at batch size 1 on the local GPU for four methods:

* ``fp16``: ``x @ W.T`` with a float16 matrix.
* ``int4``: ``mx.quantized_matmul`` with MLX's 4-bit affine quantization, group size 64.
* ``build`` and ``table``: the two fused genome kernels in :mod:`phantom.kernels`.

Go/no-go rule (``docs/proposal.md``, Section 4): GO if fused genome generation at
P = 4, C = 16 is at least as fast as the int4 product for the same matrix. The
rule is applied to every shape; either genome kernel may be used for a shape.

Timing protocol, chosen to match token-by-token decoding:

* **Dependent chain.** The input of each product depends on the output of the
  previous one, as in a decoder where one layer feeds the next. A one-element
  add (the *link*) joins them. The link is identical for every method, so it
  adds the same time to all of them and cannot change their order. Its cost
  alone is reported.
* **Cold weights.** Each method cycles through enough copies of its matrix that
  the copies fill ``--working-set-mb``, so weights are read from DRAM and not
  from the system-level cache.
* Only ``mx.eval`` is timed; the graph is built first. A sample is one chain of
  ``--calls`` products divided by ``--calls``. Results are medians over
  ``--repeats`` samples, with methods interleaved to spread out drift.
* Launch parameters of the genome kernels are tuned in separate, shorter runs,
  then measured again, so the reported time is not the minimum of the search.
* The power source and Low Power Mode are printed, because both change GPU
  clocks. Measure on AC power with Low Power Mode off.

Run from the repository root::

    uv run python bench/kernel_gonogo.py
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import itertools
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from phantom.genome import Genome, GenomeConfig, GenomeLinear
from phantom.kernels import (
    PackedGenomeLayer,
    genome_matvec_build,
    genome_matvec_table,
    pack_layer,
)

GO_P, GO_C = 4, 16
SHAPES = ((2048, 2048), (2048, 8192), (8192, 2048))
"""Weight shapes as ``(out, in)``: square, down-projection, up-projection."""
SWEEP_P = (2, 4, 8)
SWEEP_C = (8, 16, 32)

INT4_GROUP_SIZE = 64
INT4_BITS = 4
CHECK_TOLERANCE = 5e-3
"""Allowed max error relative to the largest output, before any timing."""

KERNELS: dict[str, Callable[..., mx.array]] = {
    "build": genome_matvec_build,
    "table": genome_matvec_table,
}

Launch = dict[str, Any]
"""Keyword arguments of a kernel that set its launch, for example ``{"simdgroups": 8}``."""


def _grid(**axes: Sequence[Any]) -> list[Launch]:
    return [dict(zip(axes, values)) for values in itertools.product(*axes.values())]


LAUNCH_GRIDS: dict[str, list[Launch]] = {
    "build": _grid(rows_per_simdgroup=(1, 2, 4, 8), simdgroups=(2, 4, 8, 16)),
    "table": _grid(
        simdgroups=(8, 16, 32), chunk=(4, 8, 16), splits=(4, 8, 16), fused_table=(False, True)
    ),
}
QUICK_LAUNCH_GRIDS: dict[str, list[Launch]] = {
    "build": _grid(rows_per_simdgroup=(2, 4), simdgroups=(4, 8)),
    "table": _grid(simdgroups=(8, 16), chunk=(8,), splits=(8, 16), fused_table=(False, True)),
}
_LAUNCH_LABELS = {
    "rows_per_simdgroup": "rows",
    "simdgroups": "sg",
    "chunk": "chunk",
    "splits": "splits",
}


def launch_label(launch: Launch) -> str:
    parts = [f"{_LAUNCH_LABELS[k]} {v}" for k, v in launch.items() if k != "fused_table"]
    if launch.get("fused_table"):
        parts.append("fused table")
    return ", ".join(parts)


# --- methods ------------------------------------------------------------------


@dataclass
class Method:
    """One way to compute ``y = W x``, with copies of ``W`` to keep caches cold."""

    name: str
    weights: Sequence[Any]
    apply: Callable[[Any, mx.array], mx.array]
    weight_bytes: int
    bits_per_weight: float
    detail: str = ""
    launch: str = ""
    _cursor: int = field(default=0, init=False, repr=False)

    def chain(self, xs: Sequence[mx.array], calls: int) -> mx.array:
        """Lazy graph of ``calls`` dependent products. Copies are used in turn."""
        y = mx.zeros((1, 1), dtype=xs[0].dtype)
        for i in range(calls):
            x = xs[i % len(xs)] + y[:, :1]
            y = self.apply(self.weights[self._cursor % len(self.weights)], x)
            self._cursor += 1
        return y


def link_method() -> Method:
    """The link op alone: the fixed cost added to every product in a chain."""
    return Method("link", [None], lambda _, x: x, 0, 0.0, "one-element add")


def _copies(nbytes: int, working_set_bytes: int) -> int:
    return max(2, math.ceil(working_set_bytes / max(nbytes, 1)))


def _random_fp16(rng: np.random.Generator, out_features: int, in_features: int) -> mx.array:
    w = rng.standard_normal((out_features, in_features), dtype=np.float32)
    return mx.array(w / math.sqrt(in_features)).astype(mx.float16)


def fp16_method(
    rng: np.random.Generator, out_features: int, in_features: int, working_set_bytes: int
) -> Method:
    nbytes = out_features * in_features * 2
    weights = []
    for _ in range(_copies(nbytes, working_set_bytes)):
        weights.append(_random_fp16(rng, out_features, in_features))
        mx.eval(weights[-1])
    return Method("fp16", weights, lambda w, x: x @ w.T, nbytes, 16.0, "x @ W.T")


def _int4_matmul(w: tuple[mx.array, ...], x: mx.array) -> mx.array:
    return mx.quantized_matmul(
        x, *w, transpose=True, group_size=INT4_GROUP_SIZE, bits=INT4_BITS
    )


def int4_method(
    rng: np.random.Generator,
    out_features: int,
    in_features: int,
    working_set_bytes: int,
    x_check: mx.array,
) -> Method:
    def make() -> tuple[mx.array, ...]:
        q = mx.quantize(
            _random_fp16(rng, out_features, in_features),
            group_size=INT4_GROUP_SIZE,
            bits=INT4_BITS,
        )
        mx.eval(q)
        return q

    weights = [make()]
    w_q, scales, biases = weights[0]
    dense = mx.dequantize(
        w_q, scales, biases, group_size=INT4_GROUP_SIZE, bits=INT4_BITS
    ).astype(mx.float32)
    expected = np.array(x_check.astype(mx.float32) @ dense.T, dtype=np.float64)
    _check("int4", _int4_matmul(weights[0], x_check), expected)

    nbytes = sum(a.nbytes for a in weights[0])
    weights += [make() for _ in range(_copies(nbytes, working_set_bytes) - 1)]
    bits = 8 * nbytes / (out_features * in_features)
    return Method(
        "int4", weights, _int4_matmul, nbytes, bits, f"affine, group size {INT4_GROUP_SIZE}"
    )


@dataclass(frozen=True)
class GenomeCase:
    """A packed genome layer, its copies, and the reference output for checking."""

    config: GenomeConfig
    copies: list[PackedGenomeLayer]
    expected: np.ndarray

    @property
    def stored_bytes(self) -> int:
        return self.copies[0].stored_bytes()

    def method(self, kernel: str, launch: Launch) -> Method:
        first = self.copies[0]
        label = launch_label(launch)
        return Method(
            kernel,
            self.copies,
            functools.partial(KERNELS[kernel], **launch),
            self.stored_bytes,
            8 * self.stored_bytes / (first.in_features * first.out_features),
            f"P={self.config.exons_per_block} C={self.config.block_size}; {label}",
            label,
        )


def genome_case(
    rng: np.random.Generator,
    out_features: int,
    in_features: int,
    exons_per_block: int,
    block_size: int,
    working_set_bytes: int,
    x_check: mx.array,
    seed: int,
) -> GenomeCase:
    """A packed genome layer plus copies with random codes, so reads come from DRAM."""
    cfg = GenomeConfig(block_size=block_size, exons_per_block=exons_per_block, seed=seed)
    layer = GenomeLinear(Genome(cfg), in_features, out_features, layer_id=0)
    expected = np.array(layer(x_check.astype(mx.float32)), dtype=np.float64)
    packed = pack_layer(layer)
    del layer

    scales = np.array(packed.scales)
    copies = [packed]
    for _ in range(_copies(packed.stored_bytes(), working_set_bytes) - 1):
        codes = rng.integers(0, 2**32, size=packed.codes.shape, dtype=np.uint32)
        copies.append(
            dataclasses.replace(packed, codes=mx.array(codes), scales=mx.array(scales))
        )
    mx.eval([c.codes for c in copies], [c.scales for c in copies])
    return GenomeCase(cfg, copies, expected)


def _check(label: str, actual: mx.array, expected: np.ndarray) -> None:
    actual = np.array(actual.astype(mx.float32), dtype=np.float64)
    error = np.abs(actual - expected).max()
    limit = CHECK_TOLERANCE * np.abs(expected).max()
    if not error <= limit:
        raise RuntimeError(f"{label}: max error {error:.3g} exceeds {limit:.3g}")


# --- timing -------------------------------------------------------------------


def measure(
    methods: Sequence[Method], xs: Sequence[mx.array], calls: int, repeats: int
) -> dict[str, list[float]]:
    """Microseconds per product for each method, ``repeats`` interleaved samples each."""
    for method in methods:
        mx.eval(method.chain(xs, 4))  # compile and warm up
    samples: dict[str, list[float]] = {m.name: [] for m in methods}
    for _ in range(repeats):
        for method in methods:
            y = method.chain(xs, calls)
            start = time.perf_counter()
            mx.eval(y)
            samples[method.name].append((time.perf_counter() - start) / calls * 1e6)
    return samples


def tune(
    case: GenomeCase,
    kernel: str,
    xs: Sequence[mx.array],
    calls: int,
    repeats: int,
    grid: Sequence[Launch],
) -> Launch:
    """Launch with the lowest median time; checked against the reference."""
    timings = [
        statistics.median(measure([case.method(kernel, launch)], xs, calls, repeats)[kernel])
        for launch in grid
    ]
    best = grid[int(np.argmin(timings))]
    apply = case.method(kernel, best).apply
    _check(f"{kernel} {case.config} {best}", apply(case.copies[0], xs[0]), case.expected)
    return best


# --- report -------------------------------------------------------------------


@dataclass
class Row:
    method: Method
    samples: list[float]

    @property
    def median(self) -> float:
        return statistics.median(self.samples)


def _format_shape(shape: tuple[int, int]) -> str:
    return f"{shape[0]} × {shape[1]}"


def main_table(rows: Sequence[Row], baseline: Row, link: Row) -> list[str]:
    lines = [
        "| Method | Setting | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s "
        "| Speed vs int4 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        m = row.method
        gbps = m.weight_bytes / (row.median * 1e3)
        lines.append(
            f"| {m.name} | {m.detail} | {m.bits_per_weight:.2f} | {m.weight_bytes:,} | "
            f"{row.median:.1f} | {min(row.samples):.1f}–{max(row.samples):.1f} | "
            f"{gbps:.1f} | {baseline.median / row.median:.2f}× |"
        )
    lines.append(
        f"| link | {link.method.detail} | – | – | {link.median:.1f} | "
        f"{min(link.samples):.1f}–{max(link.samples):.1f} | – | – |"
    )
    return lines


@dataclass(frozen=True)
class SweepResult:
    """Medians for one ``(P, C)`` setting, measured in one interleaved session with int4."""

    exons_per_block: int
    block_size: int
    bits_per_weight: float
    int4_us: float
    kernel_us: dict[str, float]
    launch: dict[str, str]


def sweep_table(results: Sequence[SweepResult]) -> list[str]:
    lines = [
        "| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 "
        "| Launch (build; table) |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        best = min(r.kernel_us.values())
        lines.append(
            f"| {r.exons_per_block} | {r.block_size} | {r.bits_per_weight:.2f} | "
            f"{r.int4_us:.1f} | {r.kernel_us['build']:.1f} | {r.kernel_us['table']:.1f} | "
            f"{r.int4_us / best:.2f}× | {r.launch['build']}; {r.launch['table']} |"
        )
    return lines


# --- main ---------------------------------------------------------------------


def power_state() -> str:
    """Power source and Low Power Mode, read with ``pmset`` (macOS)."""
    def pmset(*args: str) -> str:
        return subprocess.run(
            ["pmset", "-g", *args], capture_output=True, text=True, check=True
        ).stdout

    try:
        source, settings = pmset("batt"), pmset()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    if "AC Power" in source:
        source = "AC power"
    elif "Battery Power" in source:
        source = "battery"
    else:
        source = "unknown source"
    match = re.search(r"lowpowermode\s+(\d)", settings)
    low_power = "unknown" if match is None else ("on" if match.group(1) == "1" else "off")
    return f"{source}, Low Power Mode {low_power}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--calls", type=int, default=128, help="products per timed chain")
    parser.add_argument("--repeats", type=int, default=15, help="timed chains per method")
    parser.add_argument("--tune-repeats", type=int, default=3, help="chains per tuning point")
    parser.add_argument("--working-set-mb", type=int, default=256, help="weight copies per method")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--quick", action="store_true", help="go/no-go setting only, smaller tuning grid"
    )
    return parser.parse_args(argv)


def sweep_point(
    args: argparse.Namespace,
    rng: np.random.Generator,
    shape: tuple[int, int],
    exons_per_block: int,
    block_size: int,
    int4: Method,
    xs: Sequence[mx.array],
    grids: dict[str, list[Launch]],
) -> tuple[SweepResult, list[Method]]:
    """Check, tune and measure both kernels for one ``(P, C)`` setting."""
    out_features, in_features = shape
    case = genome_case(
        rng,
        out_features,
        in_features,
        exons_per_block,
        block_size,
        args.working_set_mb * 2**20,
        xs[0],
        args.seed,
    )
    for kernel, fn in KERNELS.items():
        _check(f"{kernel} default launch", fn(case.copies[0], xs[0]), case.expected)
    tuned = [
        case.method(k, tune(case, k, xs, args.calls, args.tune_repeats, grids[k]))
        for k in KERNELS
    ]
    samples = measure([int4, *tuned], xs, args.calls, args.repeats)
    result = SweepResult(
        exons_per_block,
        block_size,
        tuned[0].bits_per_weight,
        statistics.median(samples["int4"]),
        {m.name: statistics.median(samples[m.name]) for m in tuned},
        {m.name: m.launch for m in tuned},
    )
    return result, tuned


def run_shape(
    args: argparse.Namespace,
    rng: np.random.Generator,
    shape: tuple[int, int],
    sweep: Sequence[tuple[int, int]],
    grids: dict[str, list[Launch]],
) -> tuple[float, str, float]:
    """Print the tables for one shape. Returns the best genome time, its kernel and int4 time."""
    out_features, in_features = shape
    working_set = args.working_set_mb * 2**20
    print(f"\n## W = {_format_shape(shape)} (out × in)\n", flush=True)
    xs = [
        mx.array(rng.standard_normal((1, in_features), dtype=np.float32)).astype(mx.float16)
        for _ in range(16)
    ]
    mx.eval(xs)

    fp16 = fp16_method(rng, out_features, in_features, working_set)
    int4 = int4_method(rng, out_features, in_features, working_set, xs[0])

    sweep_results = []
    go_methods: list[Method] = []
    for p, c in sweep:
        result, tuned = sweep_point(args, rng, shape, p, c, int4, xs, grids)
        sweep_results.append(result)
        if (p, c) == (GO_P, GO_C):
            go_methods = tuned
        print(f"  {_format_shape(shape)}: measured P={p} C={c}", file=sys.stderr, flush=True)

    methods = [fp16, int4, *go_methods, link_method()]
    samples = measure(methods, xs, args.calls, args.repeats)
    rows = {m.name: Row(m, samples[m.name]) for m in methods}
    print("\n".join(main_table([rows[m.name] for m in methods[:-1]], rows["int4"], rows["link"])))
    if len(sweep_results) > 1:
        print("\nSweep over P and C (tuned launch parameters, interleaved with int4):\n")
        print("\n".join(sweep_table(sweep_results)))

    best = min((rows[k] for k in KERNELS), key=lambda r: r.median)
    return best.median, best.method.name, rows["int4"].median


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    sweep = [(GO_P, GO_C)] if args.quick else list(itertools.product(SWEEP_P, SWEEP_C))
    grids = QUICK_LAUNCH_GRIDS if args.quick else LAUNCH_GRIDS
    power = power_state()
    if power != "AC power, Low Power Mode off":
        print(f"warning: {power}; GPU clocks may be lowered", file=sys.stderr)

    info = mx.device_info()
    print("# Kernel go/no-go benchmark\n")
    print(f"- Date: {datetime.date.today().isoformat()}")
    print(f"- Device: {info['device_name']}, {info['memory_size'] / 2**30:.0f} GB")
    print(
        f"- macOS {platform.mac_ver()[0]}, Python {platform.python_version()}, "
        f"MLX {mx.__version__}"
    )
    print(f"- Power: {power}")
    print(
        f"- Protocol: batch 1, float16 activations, dependent chain of {args.calls} products, "
        f"median of {args.repeats} chains, weight working set ≥ {args.working_set_mb} MB "
        f"per method"
    )

    verdicts = []
    for shape in SHAPES:
        verdicts.append((shape, *run_shape(args, rng, shape, sweep, grids)))
        mx.clear_cache()

    print(f"\n## Verdict (P = {GO_P}, C = {GO_C})\n")
    print("| W (out × in) | Best genome kernel | µs | int4 µs | Genome ≤ int4 |")
    print("|---|---|---:|---:|---|")
    for shape, genome_us, kernel, int4_us in verdicts:
        passed = "yes" if genome_us <= int4_us else "no"
        print(
            f"| {_format_shape(shape)} | {kernel} | {genome_us:.1f} | {int4_us:.1f} | {passed} |"
        )
    go = all(genome_us <= int4_us for _, genome_us, _, int4_us in verdicts)
    print(f"\n**{'GO' if go else 'NO-GO'}**")
    return 0


if __name__ == "__main__":
    sys.exit(main())
