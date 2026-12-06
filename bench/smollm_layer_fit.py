"""Phase 1 layer fit: genome codes vs round-to-nearest on one SmolLM2-135M block.

An expressiveness check: how well can genome codes on the fixed, seeded exon
library represent weights that were trained in ordinary dense form? Every
linear matrix of one transformer block is approximated by each method below,
and the methods are compared at equal stored bits per weight.

* ``genome P=… C=…``: :func:`phantom.genome.fit_genome_linear`, a least-squares
  fit of every block of ``C`` weights on its ``P`` hashed exons, then 4-bit
  codes with one float16 scale per 64 weights. Each configuration is fitted
  with several genome seeds.
* ``symmetric RTN``: :func:`phantom.rtn.symmetric_rtn` in the genome code format
  (signed codes, one float16 scale per 64 weights). At 1 to 4 bits it stores
  exactly as many bits as the genome at ``C = 16`` with ``P = 4, 8, 12, 16``.
* ``affine RTN``: :func:`phantom.rtn.affine_rtn`, MLX's own quantization, the
  int4 baseline of the kernel benchmark.
* ``zero``: all matrices of the block set to zero, which removes the block.

Measurements, all relative to the original bfloat16 weights ``W``:

* **Weight error** ``‖Ŵ − W‖ / ‖W‖``, pooled over the block's matrices. For the
  genome it is also given before the codes are rounded, with its expected value
  ``sqrt(1 − P / C)``: the exons of a block span a random ``P``-dimensional
  subspace, which holds a fraction ``P / C`` of any fixed block on average.
* **Output error** ``‖X (Ŵ − W)ᵀ‖ / ‖X Wᵀ‖`` on each matrix's real inputs ``X``,
  captured from the original model on the first WikiText-2 sequences.
* **Loss**: next-token cross-entropy on WikiText-2 (test split) with all
  matrices of the block replaced. The model runs in float32.

Each genome configuration is compared by loss with symmetric RTN at equal bits,
and with the method of lowest loss among all others at equal or fewer bits.

This does not test H1. Genome models are meant to be trained from scratch in
genome form; these weights were trained dense.

Run from the repository root (downloads about 270 MB once)::

    uv run --group bench python bench/smollm_layer_fit.py
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from mlx_lm import load

from phantom.genome import Genome, GenomeConfig, GenomeLinear, fit_genome_linear
from phantom.rtn import (
    affine_bits_per_weight,
    affine_rtn,
    symmetric_bits_per_weight,
    symmetric_rtn,
)

MODEL_REPO = "HuggingFaceTB/SmolLM2-135M"
MODEL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA_REPO = "Salesforce/wikitext"
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"

MATRICES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
GROUP_SIZE = 64
LIBRARY_SIZE = 256
CODE_BITS = 4
GENOME_SHAPES = ((2, 32), (4, 16), (8, 16), (12, 16), (16, 16))
"""Genome ``(P, C)`` configurations, from 0.5 to 4.25 bits per weight."""
SYMMETRIC_BITS = (1, 2, 3, 4)
AFFINE_BITS = (2, 3, 4)

Weights = dict[str, mx.array]


# --- methods --------------------------------------------------------------------


@dataclass(frozen=True)
class Approximation:
    stored: mx.array
    unrounded: mx.array | None = None


GENOME, SYMMETRIC, AFFINE, ZERO = "genome", "symmetric RTN", "affine RTN", "zero"


@dataclass(frozen=True)
class Method:
    name: str
    family: str
    bits_per_weight: float
    approximate: Callable[[Weights], dict[str, Approximation]]
    seed: int | None = None
    expected_unrounded_error: float | None = None

    @property
    def is_genome(self) -> bool:
        return self.family == GENOME


def _unrounded_matrix(layer: GenomeLinear) -> mx.array:
    """Weights built from the fitted coefficients before they are rounded to codes."""
    blocks = (layer.coeffs[..., None] * layer.library[layer.exon_indices]).sum(axis=2)
    return blocks.reshape(layer.out_features, layer.in_features)


def genome_method(exons_per_block: int, block_size: int, seed: int, block_index: int) -> Method:
    config = GenomeConfig(
        library_size=LIBRARY_SIZE,
        block_size=block_size,
        exons_per_block=exons_per_block,
        group_size=GROUP_SIZE,
        code_bits=CODE_BITS,
        seed=seed,
    )

    def approximate(weights: Weights) -> dict[str, Approximation]:
        genome = Genome(config)
        out = {}
        for k, (name, weight) in enumerate(weights.items()):
            # One id per matrix of the model, as if every block were converted.
            layer = fit_genome_linear(genome, weight, layer_id=block_index * len(MATRICES) + k)
            out[name] = Approximation(layer.build_matrix(), _unrounded_matrix(layer))
        return out

    return Method(
        f"genome P={exons_per_block} C={block_size}",
        GENOME,
        config.bits_per_weight,
        approximate,
        seed=seed,
        expected_unrounded_error=math.sqrt(max(0.0, 1 - exons_per_block / block_size)),
    )


def fixed_method(
    name: str, family: str, bits_per_weight: float, quantize: Callable[[mx.array], mx.array]
) -> Method:
    """A method that maps each matrix to its approximation on its own."""

    def approximate(weights: Weights) -> dict[str, Approximation]:
        return {key: Approximation(quantize(w)) for key, w in weights.items()}

    return Method(name, family, bits_per_weight, approximate)


def all_methods(seeds: int, block_index: int) -> list[Method]:
    methods = [fixed_method("zero (block removed)", ZERO, 0.0, mx.zeros_like)]
    for p, c in GENOME_SHAPES:
        methods += [genome_method(p, c, seed, block_index) for seed in range(seeds)]
    for bits in SYMMETRIC_BITS:
        methods.append(
            fixed_method(
                f"symmetric RTN {bits}-bit",
                SYMMETRIC,
                symmetric_bits_per_weight(bits, GROUP_SIZE),
                lambda w, b=bits: symmetric_rtn(w, b, GROUP_SIZE),
            )
        )
    for bits in AFFINE_BITS:
        methods.append(
            fixed_method(
                f"affine RTN {bits}-bit",
                AFFINE,
                affine_bits_per_weight(bits, GROUP_SIZE),
                lambda w, b=bits: affine_rtn(w, b, GROUP_SIZE),
            )
        )
    return methods


# --- model and data ----------------------------------------------------------------


def _parent(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    *parents, name = path.split(".")
    for part in parents:
        root = getattr(root, part)
    return root, name


class _Tap(nn.Module):
    """Wraps a linear layer and passes every input it receives to ``record``."""

    def __init__(self, linear: nn.Module, record: Callable[[mx.array], None]) -> None:
        super().__init__()
        self.linear = linear
        self.record = record

    def __call__(self, x: mx.array) -> mx.array:
        self.record(x)
        return self.linear(x)


def capture_inputs(
    model: nn.Module, block: nn.Module, sequences: mx.array, batch_size: int
) -> Weights:
    """Inputs of every matrix of ``block``, shape ``(tokens, in_features)`` each."""
    captured: dict[str, list[mx.array]] = {name: [] for name in MATRICES}
    originals = {}
    for name in MATRICES:
        parent, attr = _parent(block, name)
        originals[name] = getattr(parent, attr)
        setattr(parent, attr, _Tap(originals[name], captured[name].append))
    try:
        for start in range(0, sequences.shape[0], batch_size):
            model(sequences[start : start + batch_size])
            # Only the captured inputs are evaluated, so later blocks never run.
            mx.eval([inputs[-1] for inputs in captured.values()])
    finally:
        for name, linear in originals.items():
            setattr(*_parent(block, name), linear)
    return {
        name: mx.concatenate([x.reshape(-1, x.shape[-1]) for x in inputs])
        for name, inputs in captured.items()
    }


@contextmanager
def replaced_weights(block: nn.Module, weights: Weights) -> Iterator[None]:
    linears = {name: getattr(*_parent(block, name)) for name in weights}
    originals = {name: linear.weight for name, linear in linears.items()}
    try:
        for name, weight in weights.items():
            linears[name].weight = weight
        yield
    finally:
        for name, weight in originals.items():
            linears[name].weight = weight


def mean_loss(model: nn.Module, sequences: mx.array, batch_size: int) -> float:
    """Mean next-token cross-entropy over all positions of ``sequences``."""
    total = 0.0
    for start in range(0, sequences.shape[0], batch_size):
        batch = sequences[start : start + batch_size]
        logits = model(batch[:, :-1])
        total += nn.losses.cross_entropy(logits, batch[:, 1:], reduction="sum").item()
    return total / (sequences.shape[0] * (sequences.shape[1] - 1))


def load_sequences(tokenizer, count: int, length: int) -> tuple[mx.array, int]:
    """The first ``count`` sequences of ``length`` tokens of WikiText-2 (test), as one text."""
    path = hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset", revision=DATA_REVISION)
    text = "".join(pq.read_table(path, columns=["text"]).column("text").to_pylist())
    # One long text, split into sequences below; the length warning does not apply.
    tokens = tokenizer.encode(text, verbose=False)
    if count * length > len(tokens):
        raise SystemExit(
            f"{count} sequences of {length} tokens need {count * length} tokens; "
            f"WikiText-2 (test) has {len(tokens)}"
        )
    return mx.array(tokens[: count * length]).reshape(count, length), len(tokens)


# --- measurement -------------------------------------------------------------------


@dataclass(frozen=True)
class Result:
    method: Method
    weight_error: float
    unrounded_error: float | None
    output_errors: dict[str, float]
    loss: float

    @property
    def mean_output_error(self) -> float:
        return statistics.fmean(self.output_errors.values())


def _norm(x: mx.array) -> float:
    return mx.linalg.norm(x).item()


def evaluate(
    method: Method,
    model: nn.Module,
    block: nn.Module,
    weights: Weights,
    inputs: Weights,
    sequences: mx.array,
    batch_size: int,
) -> Result:
    approx = method.approximate(weights)
    mx.eval([a.stored for a in approx.values()])

    weight_norm2 = sum(_norm(w) ** 2 for w in weights.values())
    error2 = sum(_norm(approx[name].stored - w) ** 2 for name, w in weights.items())
    unrounded_error = None
    if method.is_genome:
        unrounded2 = sum(_norm(approx[name].unrounded - w) ** 2 for name, w in weights.items())
        unrounded_error = math.sqrt(unrounded2 / weight_norm2)

    output_errors = {}
    for name, w in weights.items():
        x = inputs[name]
        output_errors[name] = _norm(x @ (approx[name].stored - w).T) / _norm(x @ w.T)

    with replaced_weights(block, {name: a.stored for name, a in approx.items()}):
        loss = mean_loss(model, sequences, batch_size)
    return Result(method, math.sqrt(error2 / weight_norm2), unrounded_error, output_errors, loss)


# --- report --------------------------------------------------------------------------


def _short(name: str) -> str:
    return name.split(".")[-1]


def _spread(values: Sequence[float], fmt: str) -> str:
    """Mean, with the range in brackets when there are several values."""
    mean = format(statistics.fmean(values), fmt)
    if len(values) == 1:
        return mean
    return f"{mean} ({format(min(values), fmt)}–{format(max(values), fmt)})"


def _by_method(results: Sequence[Result]) -> dict[str, list[Result]]:
    grouped: dict[str, list[Result]] = {}
    for result in results:
        grouped.setdefault(result.method.name, []).append(result)
    return dict(sorted(grouped.items(), key=lambda item: item[1][0].method.bits_per_weight))


def summary_table(results: Sequence[Result], base_loss: float) -> list[str]:
    lines = [
        "| Method | Bits/weight | Weight error | Before rounding | Expected before rounding "
        "| Output error | Loss | Δ loss | Perplexity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in _by_method(results).items():
        method = group[0].method
        before = expected = "—"
        if method.is_genome:
            before = _spread([r.unrounded_error for r in group], ".3f")
            expected = f"{method.expected_unrounded_error:.3f}"
        losses = [r.loss for r in group]
        perplexity_format = ".2e" if max(losses) > 9 else ".2f"
        lines.append(
            f"| {name} | {method.bits_per_weight:.2f} "
            f"| {_spread([r.weight_error for r in group], '.3f')} | {before} | {expected} "
            f"| {_spread([r.mean_output_error for r in group], '.3f')} "
            f"| {_spread(losses, '.4f')} | {_spread([v - base_loss for v in losses], '+.4f')} "
            f"| {_spread([math.exp(v) for v in losses], perplexity_format)} |"
        )
    lines.append(
        f"| original (bfloat16) | 16.00 | 0 | — | — | 0 | {base_loss:.4f} | 0 "
        f"| {math.exp(base_loss):.2f} |"
    )
    return lines


def _lower_loss(group: Sequence[Result], rival: Result) -> str:
    wins = sum(r.loss < rival.loss for r in group)
    return {0: "no", len(group): "yes"}.get(wins, f"{wins} of {len(group)} seeds")


def comparison_table(results: Sequence[Result]) -> list[str]:
    """Each genome configuration against symmetric RTN at equal bits, and against
    the method with the lowest loss among all others at equal or fewer bits."""
    grouped = _by_method(results)
    others = [g[0] for g in grouped.values() if not g[0].method.is_genome]
    lines = [
        "| Genome | Bits/weight | Genome loss | Symmetric RTN at equal bits | Its loss "
        "| Genome lower | Best other at ≤ bits | Its bits | Its loss | Genome lower |",
        "|---|---:|---:|---|---:|---|---|---:|---:|---|",
    ]
    for name, group in grouped.items():
        method = group[0].method
        if not method.is_genome:
            continue
        bits = method.bits_per_weight
        equal = [
            r
            for r in others
            if r.method.family == SYMMETRIC and math.isclose(r.method.bits_per_weight, bits)
        ]
        equal_cells = "— | — | —"
        if equal:
            rival = equal[0]
            equal_cells = f"{rival.method.name} | {rival.loss:.4f} | {_lower_loss(group, rival)}"
        best = min((r for r in others if r.method.bits_per_weight <= bits), key=lambda r: r.loss)
        lines.append(
            f"| {name} | {bits:.2f} | {_spread([r.loss for r in group], '.4f')} "
            f"| {equal_cells} | {best.method.name} | {best.method.bits_per_weight:.2f} "
            f"| {best.loss:.4f} | {_lower_loss(group, best)} |"
        )
    return lines


def per_matrix_table(results: Sequence[Result], weights: Weights) -> list[str]:
    header = " | ".join(
        f"{_short(name)} {w.shape[0]}×{w.shape[1]}" for name, w in weights.items()
    )
    lines = [
        f"| Method | Bits/weight | {header} |",
        "|---|---:|" + "---:|" * len(weights),
    ]
    for name, group in _by_method(results).items():
        cells = " | ".join(
            f"{statistics.fmean(r.output_errors[m] for r in group):.3f}" for m in weights
        )
        lines.append(f"| {name} | {group[0].method.bits_per_weight:.2f} | {cells} |")
    return lines


# --- main ------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--layer", type=int, default=15, help="transformer block to fit")
    parser.add_argument("--seeds", type=int, default=3, help="genome seeds per configuration")
    parser.add_argument("--sequences", type=int, default=128, help="evaluation sequences")
    parser.add_argument("--sequence-length", type=int, default=1024, help="tokens per sequence")
    parser.add_argument(
        "--calibration-sequences", type=int, default=8, help="sequences for matrix inputs"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--quick", action="store_true", help="1 seed, 16 sequences, 2 for matrix inputs"
    )
    args = parser.parse_args(argv)
    if args.quick:
        args.seeds, args.sequences, args.calibration_sequences = 1, 16, 2
    for flag in ("seeds", "sequences", "sequence_length", "calibration_sequences", "batch_size"):
        if getattr(args, flag) < 1:
            parser.error(f"--{flag.replace('_', '-')} must be >= 1")
    if args.calibration_sequences > args.sequences:
        parser.error("--calibration-sequences must not exceed --sequences")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    model, tokenizer = load(MODEL_REPO, revision=MODEL_REVISION)
    model.set_dtype(mx.float32)
    if not 0 <= args.layer < len(model.layers):
        raise SystemExit(f"--layer must be in [0, {len(model.layers) - 1}], got {args.layer}")
    block = model.layers[args.layer]
    weights = {name: getattr(*_parent(block, name)).weight for name in MATRICES}

    sequences, total_tokens = load_sequences(tokenizer, args.sequences, args.sequence_length)
    inputs = capture_inputs(
        model, block, sequences[: args.calibration_sequences], args.batch_size
    )
    base_loss = mean_loss(model, sequences, args.batch_size)
    print(f"original: loss {base_loss:.4f}", file=sys.stderr, flush=True)

    results = []
    for method in all_methods(args.seeds, args.layer):
        result = evaluate(method, model, block, weights, inputs, sequences, args.batch_size)
        seed = "" if method.seed is None else f", seed {method.seed}"
        print(
            f"{method.name}{seed}: weight error {result.weight_error:.3f}, "
            f"loss {result.loss:.4f}",
            file=sys.stderr,
            flush=True,
        )
        results.append(result)

    info = mx.device_info()
    n_weights = sum(w.size for w in weights.values())
    print("# SmolLM2-135M layer fit\n")
    print(f"- Date: {datetime.date.today().isoformat()}")
    print(f"- Device: {info['device_name']}, {info['memory_size'] / 2**30:.0f} GB")
    print(
        f"- MLX {mx.__version__}, mlx-lm {importlib.metadata.version('mlx-lm')}, "
        f"NumPy {np.__version__}"
    )
    print(f"- Model: `{MODEL_REPO}` at `{MODEL_REVISION[:12]}`, run in float32")
    print(
        f"- Block {args.layer} of {len(model.layers)}: {len(MATRICES)} matrices, "
        f"{n_weights:,} weights"
    )
    print(
        f"- Text: WikiText-2 raw (test), `{DATA_REPO}` at `{DATA_REVISION[:12]}`, "
        f"{total_tokens:,} tokens"
    )
    print(
        f"- Loss: first {args.sequences} sequences of {args.sequence_length} tokens; "
        f"matrix inputs: first {args.calibration_sequences} of them"
    )
    print(
        f"- Genome: library {LIBRARY_SIZE}, {CODE_BITS}-bit codes, group size {GROUP_SIZE}, "
        f"seeds 0–{args.seeds - 1}; values are the mean (range) over seeds"
    )
    print(f"- Run time: {time.perf_counter() - started:.0f} s")
    print("\n## All methods\n")
    print("\n".join(summary_table(results, base_loss)))
    print("\n## Genome against the best other method at equal or fewer bits\n")
    print("\n".join(comparison_table(results)))
    print("\n## Output error per matrix\n")
    print("\n".join(per_matrix_table(results, weights)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
