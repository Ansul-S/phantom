"""Phase 1 capacity check: random facts stored per bit, trained from scratch.

An early, small-scale look at H1: at the same stored size, do models trained
from scratch in genome form hold more knowledge per stored bit than standard
models and quantized models? This is not the H1 test, which uses synthetic
biographies on a transformer (Phase 2).

**Task.** A model memorizes ``N`` random facts. Fact ``k`` maps a key to a value
``v_k`` drawn uniformly from ``D = 256`` values, so the facts hold
``N · log2 D`` bits. The key enters as a fixed Gaussian vector ``x_k``,
generated from the run seed. Like the exon library, the inputs cost no stored
bits, and every method gets the same ones.

**Model.** ``x_k (256) → W1 → RMS norm (no weights) → GELU → W2 → logits (256)``.
``W1`` and ``W2`` are the only stored state: no biases, no norm weights.

**Measure.** With the weights as stored (rounded codes and float16 scales, or
float16 weights), the knowledge held is

    knowledge bits = N · log2 D − Σ_k CE_k / ln 2

which is a code-length lower bound on the information the weights hold about
the facts. It can never exceed the stored bits; every run checks this.
A method's capacity is the most knowledge bits over the fact counts tried.

**Equal stored size.** Every method gets the same budget of stored bits. Its
hidden width is ``budget / (bits per weight · 512)``, rounded to a multiple of
the group size (64), and the comparison uses knowledge per stored bit.

* ``dense fp16``: an ordinary model, stored in float16.
* ``dense → RTN 4-bit``: trained in float16, then rounded with
  :func:`phantom.rtn.symmetric_rtn` at 4 bits (quantized after training).
* ``trained ternary``: :func:`phantom.rtn.ternary_rtn` codes trained from
  scratch (BitNet b1.58 style), counted at the packing limit ``log2 3`` bits.
* ``trained sign``: 1-bit :func:`phantom.rtn.symmetric_rtn` codes trained from
  scratch, the same bits per weight and width as genome ``P=4 C=16``.
* ``genome P=… C=…``: :class:`phantom.genome.GenomeLinear` trained from scratch,
  with 4-bit integer codes.

All methods train with the same steps, batches and facts. Each method's
learning rate is the best of a small grid on the middle fact count, seed 0;
a rate whose run diverges cannot be chosen.

**Verdict rule** (fixed before measuring). Each genome configuration is compared
with every baseline on capacity per stored bit, averaged over seeds:

* *supports H1 at this scale*: at least 1.5× every baseline, and its lowest
  seed above every baseline's highest seed;
* *better, below the H1 threshold*: above every baseline, but less than 1.5×
  at least one;
* *does not support*: below at least one baseline.

Run from the repository root::

    uv run python bench/fact_capacity.py [--quick]
"""

from __future__ import annotations

import argparse
import datetime
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from phantom.genome import Genome, GenomeConfig, GenomeLinear
from phantom.qat import QATLinear, Quantizer, float16_round
from phantom.rtn import (
    symmetric_bits_per_weight,
    symmetric_rtn,
    ternary_bits_per_weight,
    ternary_rtn,
)

INPUT_DIM = 256
VALUES = 256
"""``D``: each value carries ``log2 D = 8`` bits."""
GROUP_SIZE = 64
LIBRARY_SIZE = 256
CODE_BITS = 4
GENOME_SHAPES = ((4, 16), (2, 32))
"""Genome ``(P, C)`` configurations: 1.25 and 0.5 bits per weight."""

BUDGET_BITS = 2**19
FACT_FRACTIONS = (1 / 4, 1 / 2, 1)
"""Fact counts, as fractions of the budget in fact bits. Knowledge cannot exceed
the stored bits, so the largest count holds more than any model can store."""
LEARNING_RATES = (3e-4, 1e-3, 3e-3, 1e-2)
QUICK_LEARNING_RATE = 1e-3
EPOCHS = 800
BATCH_SIZE = 512
WARMUP_FRACTION = 0.05
EVAL_BATCH = 8192

H1_RATIO = 1.5
SATURATED_ACCURACY = 0.95
"""A capacity measured at the largest fact count with a higher accuracy may not
be the true capacity; it is marked "≥"."""
CONVERGENCE_TOLERANCE = 0.05
"""A run that gains more than this fraction of its final knowledge bits in the
second half of training is flagged as not converged."""

GENOME, BASELINE = "genome", "baseline"


# --- model ------------------------------------------------------------------------


class FactModel(nn.Module):
    """``x → first → RMS norm (no weights) → GELU → second → logits``."""

    def __init__(self, first: nn.Module, second: nn.Module) -> None:
        super().__init__()
        self.first = first
        self.second = second

    def __call__(self, x: mx.array) -> mx.array:
        h = self.first(x)
        h = h * mx.rsqrt(mx.mean(mx.square(h), axis=-1, keepdims=True) + 1e-6)
        return self.second(nn.gelu(h))

    @property
    def layers(self) -> tuple[nn.Module, nn.Module]:
        return self.first, self.second

    def stored_bits(self) -> float:
        return float(sum(layer.stored_bits() for layer in self.layers))

    def weight_count(self) -> int:
        return sum(layer.in_features * layer.out_features for layer in self.layers)


Rule = tuple[Quantizer, float]
"""A rounding rule for :class:`QATLinear`: quantizer and stored bits per weight."""

FLOAT16: Rule = (float16_round, 16.0)
SYMMETRIC_4: Rule = (
    partial(symmetric_rtn, bits=4, group_size=GROUP_SIZE),
    symmetric_bits_per_weight(4, GROUP_SIZE),
)
TERNARY: Rule = (partial(ternary_rtn, group_size=GROUP_SIZE), ternary_bits_per_weight(GROUP_SIZE))
SIGN: Rule = (
    partial(symmetric_rtn, bits=1, group_size=GROUP_SIZE),
    symmetric_bits_per_weight(1, GROUP_SIZE),
)


@dataclass(frozen=True)
class Method:
    name: str
    family: str
    bits_per_weight: float
    """Stored bits per weight of the model as evaluated."""
    build: Callable[[int, int], FactModel]
    """``build(width, seed)`` returns a fresh model."""
    eval_rule: Rule | None = None
    """Rounding rule applied after training (post-training quantization)."""

    @property
    def is_genome(self) -> bool:
        return self.family == GENOME


def qat_method(name: str, train_rule: Rule, eval_rule: Rule | None = None) -> Method:
    def build(width: int, seed: int) -> FactModel:
        return FactModel(
            QATLinear(INPUT_DIM, width, *train_rule), QATLinear(width, VALUES, *train_rule)
        )

    return Method(name, BASELINE, (eval_rule or train_rule)[1], build, eval_rule)


def genome_method(
    exons_per_block: int,
    block_size: int,
    scale_rule: str | None = None,
    code_format: str = "int",
) -> Method:
    """A genome configuration with ``CODE_BITS``-bit integer codes, or ternary or
    sign codes (``code_format``); ``scale_rule`` defaults to the format's default."""

    def config(seed: int) -> GenomeConfig:
        return GenomeConfig(
            library_size=LIBRARY_SIZE,
            block_size=block_size,
            exons_per_block=exons_per_block,
            group_size=GROUP_SIZE,
            code_bits=CODE_BITS,
            seed=seed,
            code_format=code_format,
        )

    def build(width: int, seed: int) -> FactModel:
        genome = Genome(config(seed))
        return FactModel(
            GenomeLinear(genome, INPUT_DIM, width, layer_id=0, scale_rule=scale_rule),
            GenomeLinear(genome, width, VALUES, layer_id=1, scale_rule=scale_rule),
        )

    name = f"genome P={exons_per_block} C={block_size}"
    if code_format != "int":
        name += f" {code_format}"
    if scale_rule is not None:
        name += f", {scale_rule}"
    return Method(
        name,
        GENOME,
        config(0).bits_per_weight,
        build,
    )


def baseline_methods() -> list[Method]:
    """The four baselines, each built fresh."""
    return [
        qat_method("dense fp16", FLOAT16),
        qat_method("dense → RTN 4-bit", FLOAT16, SYMMETRIC_4),
        qat_method("trained ternary", TERNARY),
        qat_method("trained sign (1-bit)", SIGN),
    ]


def all_methods() -> list[Method]:
    return [*baseline_methods(), *(genome_method(p, c) for p, c in GENOME_SHAPES)]


def hidden_width(bits_per_weight: float, budget_bits: int) -> int:
    """Width whose model stores closest to ``budget_bits``, a multiple of the group size."""
    exact = budget_bits / (bits_per_weight * (INPUT_DIM + VALUES))
    return max(GROUP_SIZE, round(exact / GROUP_SIZE) * GROUP_SIZE)


@contextmanager
def stored_form(method: Method, model: FactModel) -> Iterator[None]:
    """The model as stored: the evaluation rule applied, if the method has one."""
    if method.eval_rule is None:
        yield
        return
    layers = model.layers
    train_rules = [(layer.quantize, layer.bits_per_weight()) for layer in layers]
    try:
        for layer in layers:
            layer.set_quantizer(*method.eval_rule)
        yield
    finally:
        for layer, rule in zip(layers, train_rules):
            layer.set_quantizer(*rule)


# --- data, training and measurement -------------------------------------------------


@dataclass(frozen=True)
class Facts:
    inputs: mx.array  # (N, INPUT_DIM)
    values: mx.array  # (N,)

    @property
    def count(self) -> int:
        return self.values.shape[0]

    @property
    def bits(self) -> float:
        return self.count * math.log2(VALUES)


def make_facts(count: int, seed: int) -> Facts:
    """Random facts for one seed and count; every method gets the same ones."""
    rng = np.random.default_rng([seed, count])
    inputs = rng.standard_normal((count, INPUT_DIM), dtype=np.float32)
    values = rng.integers(0, VALUES, size=count, dtype=np.int32)
    return Facts(mx.array(inputs), mx.array(values))


class Diverged(RuntimeError):
    """Training produced a non-finite loss or knowledge value."""


@dataclass(frozen=True)
class Knowledge:
    bits: float
    accuracy: float


def measure(model: FactModel, facts: Facts) -> Knowledge:
    """Knowledge bits and recall accuracy over all facts."""
    cross_entropy = 0.0
    correct = 0
    for start in range(0, facts.count, EVAL_BATCH):
        logits = model(facts.inputs[start : start + EVAL_BATCH])
        values = facts.values[start : start + EVAL_BATCH]
        loss = nn.losses.cross_entropy(logits, values, reduction="sum")
        hits = (mx.argmax(logits, axis=-1) == values).sum()
        mx.eval(loss, hits)
        cross_entropy += loss.item()
        correct += hits.item()
    return Knowledge(facts.bits - cross_entropy / math.log(2), correct / facts.count)


@dataclass(frozen=True)
class Run:
    method: Method
    seed: int
    facts: int
    fact_bits: float
    learning_rate: float
    width: int
    weights: int
    stored_bits: float
    progress: tuple[Knowledge, Knowledge, Knowledge]
    """Knowledge before training, after half the epochs, and at the end."""
    seconds: float

    @property
    def final(self) -> Knowledge:
        return self.progress[-1]

    @property
    def second_half_gain(self) -> float | None:
        end = self.final.bits
        return None if end <= 0 else (end - self.progress[1].bits) / end


def train_and_measure(
    method: Method,
    facts: Facts,
    seed: int,
    learning_rate: float,
    epochs: int,
    budget_bits: int,
) -> Run:
    started = time.perf_counter()
    width = hidden_width(method.bits_per_weight, budget_bits)
    mx.random.seed(seed)
    model = method.build(width, seed)
    mx.eval(model.parameters())

    def snapshot() -> tuple[Knowledge, float]:
        with stored_form(method, model):
            return measure(model, facts), model.stored_bits()

    initial, _ = snapshot()

    steps_per_epoch = facts.count // BATCH_SIZE
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(WARMUP_FRACTION * total_steps))
    schedule = optim.join_schedules(
        [
            optim.linear_schedule(0.0, learning_rate, warmup),
            optim.cosine_decay(learning_rate, total_steps - warmup),
        ],
        [warmup],
    )
    optimizer = optim.Adam(learning_rate=schedule)
    optimizer.init(model.trainable_parameters())

    def loss_fn(m: FactModel, x: mx.array, y: mx.array) -> mx.array:
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x: mx.array, y: mx.array) -> mx.array:
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
        optimizer.update(model, grads)
        return loss

    order_rng = np.random.default_rng([seed, facts.count, 1])
    half = None
    for epoch in range(epochs):
        order = order_rng.permutation(facts.count)
        for s in range(steps_per_epoch):
            index = mx.array(order[s * BATCH_SIZE : (s + 1) * BATCH_SIZE])
            loss = step(facts.inputs[index], facts.values[index])
            mx.eval(state)
        if not math.isfinite(loss.item()):
            raise Diverged(f"{method.name}: loss is {loss.item()} after epoch {epoch + 1}")
        if epoch + 1 == epochs // 2:
            half, _ = snapshot()
    final, stored_bits = snapshot()
    if half is None:  # a single epoch
        half = final

    if not math.isfinite(final.bits):
        raise Diverged(f"{method.name}: knowledge bits are {final.bits}")
    if final.bits > stored_bits:
        raise RuntimeError(
            f"{method.name}: {final.bits:.0f} knowledge bits exceed {stored_bits:.0f} "
            "stored bits, so some stored state is not counted"
        )
    return Run(
        method,
        seed,
        facts.count,
        facts.bits,
        learning_rate,
        width,
        model.weight_count(),
        stored_bits,
        (initial, half, final),
        time.perf_counter() - started,
    )


def select_rates(methods: Sequence[Method], sweep: Sequence[Run]) -> dict[str, float]:
    """Learning rate per method: the sweep run with the most knowledge bits.

    A rate that diverged has no run in ``sweep``, so it cannot be chosen.
    """
    rates = {}
    for method in methods:
        own = [run for run in sweep if run.method is method]
        if not own:
            raise Diverged(f"{method.name}: every learning rate in the sweep diverged")
        rates[method.name] = max(own, key=lambda r: r.final.bits).learning_rate
    return rates


def log_run(run: Run, label: str = "") -> None:
    print(
        f"{label}{run.method.name}, N={run.facts}, seed {run.seed}, lr {run.learning_rate:g}: "
        f"{run.final.bits:,.0f} bits ({run.final.bits / run.stored_bits:.3f} per stored bit), "
        f"accuracy {run.final.accuracy:.3f}, start {run.progress[0].bits:,.0f} bits, "
        f"{run.seconds:.0f} s",
        file=sys.stderr,
        flush=True,
    )


# --- report ------------------------------------------------------------------------------


def _spread(values: Sequence[float], fmt: str) -> str:
    """Mean, with the range in brackets when there are several values."""
    mean = format(statistics.fmean(values), fmt)
    if len(values) == 1:
        return mean
    return f"{mean} ({format(min(values), fmt)}–{format(max(values), fmt)})"


@dataclass
class Capacity:
    """Most knowledge bits over the fact counts, per seed, for one method."""

    method: Method
    stored_bits: float
    per_seed: dict[int, float] = field(default_factory=dict)
    saturated: bool = False

    @property
    def per_stored_bit(self) -> list[float]:
        return [bits / self.stored_bits for bits in self.per_seed.values()]

    @property
    def mean_per_stored_bit(self) -> float:
        return statistics.fmean(self.per_stored_bit)


def capacities(runs: Sequence[Run], methods: Sequence[Method]) -> list[Capacity]:
    largest = max(run.facts for run in runs)
    out = []
    for method in methods:
        own = [run for run in runs if run.method is method]
        capacity = Capacity(method, own[0].stored_bits)
        for seed in sorted({run.seed for run in own}):
            best = max((run for run in own if run.seed == seed), key=lambda r: r.final.bits)
            capacity.per_seed[seed] = best.final.bits
            if best.facts == largest and best.final.accuracy > SATURATED_ACCURACY:
                capacity.saturated = True
        out.append(capacity)
    return out


def methods_table(
    methods: Sequence[Method], runs: Sequence[Run], rates: dict[str, float]
) -> list[str]:
    lines = [
        "| Method | Bits/weight | Hidden width | Weights | Stored bits | Of budget "
        "| Learning rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        run = next(r for r in runs if r.method is method)
        lines.append(
            f"| {method.name} | {method.bits_per_weight:.2f} | {run.width} | {run.weights:,} "
            f"| {run.stored_bits:,.0f} | {run.stored_bits / BUDGET_BITS:.3f} "
            f"| {rates[method.name]:g} |"
        )
    return lines


def sweep_table(sweep: Sequence[Run], rates: Sequence[float]) -> list[str]:
    header = " | ".join(f"lr {lr:g}" for lr in rates)
    lines = [f"| Method | {header} |", "|---|" + "---:|" * len(rates)]
    names = dict.fromkeys(run.method.name for run in sweep)
    for name in names:
        by_rate = {run.learning_rate: run for run in sweep if run.method.name == name}
        best = max(by_rate.values(), key=lambda r: r.final.bits).learning_rate
        cells = []
        for lr in rates:
            run = by_rate.get(lr)
            if run is None:
                cells.append("diverged")
                continue
            cell = f"{run.final.bits:,.0f} ({run.final.accuracy:.3f})"
            cells.append(f"**{cell}**" if lr == best else cell)
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return lines


def results_table(runs: Sequence[Run], methods: Sequence[Method]) -> list[str]:
    lines = [
        "| Method | Facts | Fact bits | Knowledge bits | Per stored bit | Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        own = [run for run in runs if run.method is method]
        for count in sorted({run.facts for run in own}):
            group = [run for run in own if run.facts == count]
            lines.append(
                f"| {method.name} | {count:,} | {group[0].fact_bits:,.0f} "
                f"| {_spread([r.final.bits for r in group], ',.0f')} "
                f"| {_spread([r.final.bits / r.stored_bits for r in group], '.3f')} "
                f"| {_spread([r.final.accuracy for r in group], '.3f')} |"
            )
    return lines


def capacity_table(caps: Sequence[Capacity], runs: Sequence[Run]) -> list[str]:
    lines = [
        "| Method | Stored bits | Capacity (bits) | Per stored bit | Per weight |",
        "|---|---:|---:|---:|---:|",
    ]
    for cap in caps:
        weights = next(r.weights for r in runs if r.method is cap.method)
        mark = "≥ " if cap.saturated else ""
        bits = list(cap.per_seed.values())
        lines.append(
            f"| {cap.method.name} | {cap.stored_bits:,.0f} | {mark}{_spread(bits, ',.0f')} "
            f"| {mark}{_spread(cap.per_stored_bit, '.3f')} "
            f"| {mark}{_spread([b / weights for b in bits], '.3f')} |"
        )
    return lines


def _ratio(genome: Capacity, base: Capacity) -> float:
    """Genome capacity per stored bit over the baseline's, both averaged over seeds."""
    if base.mean_per_stored_bit <= 0:
        return math.inf
    return genome.mean_per_stored_bit / base.mean_per_stored_bit


def verdict(genome: Capacity, baselines: Sequence[Capacity]) -> str:
    ratios = [_ratio(genome, b) for b in baselines]
    separated = all(min(genome.per_stored_bit) > max(b.per_stored_bit) for b in baselines)
    if all(r >= H1_RATIO for r in ratios) and separated:
        return "supports H1 at this scale"
    if all(r > 1 for r in ratios):
        return "better, below the H1 threshold"
    return "does not support"


def comparison_table(caps: Sequence[Capacity]) -> list[str]:
    baselines = [c for c in caps if not c.method.is_genome]
    header = " | ".join(f"vs {b.method.name}" for b in baselines)
    lines = [
        f"| Genome | Per stored bit | {header} | Verdict |",
        "|---|---:|" + "---:|" * len(baselines) + "---|",
    ]
    for genome in (c for c in caps if c.method.is_genome):
        cells = []
        for base in baselines:
            ratio = _ratio(genome, base)
            apart = min(genome.per_stored_bit) > max(base.per_stored_bit) or max(
                genome.per_stored_bit
            ) < min(base.per_stored_bit)
            cells.append(f"{ratio:.2f}×{'' if apart else ' (seeds overlap)'}")
        lines.append(
            f"| {genome.method.name} | {genome.mean_per_stored_bit:.3f} | {' | '.join(cells)} "
            f"| {verdict(genome, baselines)} |"
        )
    return lines


def progress_table(runs: Sequence[Run], methods: Sequence[Method], epochs: int) -> list[str]:
    lines = [
        f"| Method | Facts | Before training | After {epochs // 2} epochs | After {epochs} epochs "
        "| Gain in second half (worst seed) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        own = [run for run in runs if run.method is method]
        for count in sorted({run.facts for run in own}):
            group = [run for run in own if run.facts == count]
            gains = [g for g in (r.second_half_gain for r in group) if g is not None]
            gain = "—"
            if gains:
                worst = max(gains)
                flag = " **not converged**" if worst > CONVERGENCE_TOLERANCE else ""
                gain = f"{worst:.1%}{flag}"
            cells = " | ".join(
                _spread([r.progress[i].bits for r in group], ",.0f") for i in range(3)
            )
            lines.append(f"| {method.name} | {count:,} | {cells} | {gain} |")
    return lines


# --- main ------------------------------------------------------------------------------


def parse_args(
    argv: Sequence[str] | None = None, description: str | None = None
) -> argparse.Namespace:
    """Command-line settings; ``description`` defaults to this module's summary."""
    parser = argparse.ArgumentParser(description=description or __doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"1 seed, the smallest fact count, 20 epochs, learning rate {QUICK_LEARNING_RATE:g}",
    )
    args = parser.parse_args(argv)
    args.fractions, args.rates = FACT_FRACTIONS, LEARNING_RATES
    if args.quick:
        args.seeds, args.epochs = 1, 20
        args.fractions, args.rates = FACT_FRACTIONS[:1], (QUICK_LEARNING_RATE,)
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    return args


@dataclass(frozen=True)
class CheckResult:
    """Everything a capacity check measured."""

    counts: list[int]
    """Fact counts trained."""
    sweep_count: int
    """Fact count of the learning-rate sweep."""
    sweep: list[Run]
    rates: dict[str, float]
    """Selected learning rate per method name."""
    runs: list[Run]
    """One run per seed, fact count and method, with the selected rate."""
    capacities: list[Capacity]
    seconds: float


def run_check(methods: Sequence[Method], args: argparse.Namespace) -> CheckResult:
    """Select a learning rate per method, then train every seed and fact count."""
    started = time.perf_counter()
    counts = [round(BUDGET_BITS * f / math.log2(VALUES)) for f in args.fractions]
    sweep_count = counts[len(counts) // 2]
    train = partial(train_and_measure, epochs=args.epochs, budget_bits=BUDGET_BITS)

    # Learning rate per method: the best on the middle fact count, seed 0.
    sweep: list[Run] = []
    facts = make_facts(sweep_count, 0)
    for method in methods:
        for lr in args.rates:
            try:
                run = train(method, facts, 0, lr)
            except Diverged as error:
                print(f"sweep: lr {lr:g} diverged, not selectable ({error})", file=sys.stderr)
                continue
            log_run(run, "sweep: ")
            sweep.append(run)
    rates = select_rates(methods, sweep)

    runs: list[Run] = []
    for seed in range(args.seeds):
        for count in counts:
            facts = make_facts(count, seed)
            for method in methods:
                lr = rates[method.name]
                if (seed, count) == (0, sweep_count):
                    # The sweep already trained this exact run.
                    run = next(r for r in sweep if r.method is method and r.learning_rate == lr)
                else:
                    run = train(method, facts, seed, lr)
                    log_run(run)
                runs.append(run)

    caps = capacities(runs, methods)
    return CheckResult(counts, sweep_count, sweep, rates, runs, caps, time.perf_counter() - started)


def print_report(
    title: str,
    methods: Sequence[Method],
    result: CheckResult,
    args: argparse.Namespace,
    genome_codes: str = f"{CODE_BITS}-bit codes",
) -> None:
    """Print the standard report of a capacity check as Markdown."""
    counts, sweep_count, runs = result.counts, result.sweep_count, result.runs
    info = mx.device_info()
    print(f"# {title}\n")
    print(f"- Date: {datetime.date.today().isoformat()}")
    print(f"- Device: {info['device_name']}, {info['memory_size'] / 2**30:.0f} GB")
    print(f"- MLX {mx.__version__}, NumPy {np.__version__}")
    print(
        f"- Budget: {BUDGET_BITS:,} stored bits per model; inputs {INPUT_DIM}, "
        f"values D = {VALUES} ({math.log2(VALUES):.0f} bits per fact)"
    )
    print(f"- Facts: {', '.join(f'{c:,}' for c in counts)}; seeds 0–{args.seeds - 1}")
    print(
        f"- Training: Adam, batch {BATCH_SIZE}, {args.epochs} epochs, "
        f"{WARMUP_FRACTION:.0%} linear warm-up then cosine decay; learning rate per method "
        f"from {', '.join(f'{lr:g}' for lr in args.rates)} on {sweep_count:,} facts, seed 0"
    )
    print(
        f"- Genome: library {LIBRARY_SIZE}, {genome_codes}, group size {GROUP_SIZE}, "
        "genome seed = run seed"
    )
    print("- Values are the mean (range) over seeds")
    print(f"- Run time: {result.seconds:.0f} s")
    print("\n## Methods at equal stored size\n")
    print("\n".join(methods_table(methods, runs, result.rates)))
    print(f"\n## Learning-rate sweep: knowledge bits (accuracy), {sweep_count:,} facts, seed 0\n")
    print("\n".join(sweep_table(result.sweep, args.rates)))
    print("\n## Knowledge by fact count\n")
    print("\n".join(results_table(runs, methods)))
    print("\n## Capacity\n")
    print("\n".join(capacity_table(result.capacities, runs)))
    print("\n## Genome against each baseline, capacity per stored bit\n")
    print("\n".join(comparison_table(result.capacities)))
    print("\n## Training progress: knowledge bits\n")
    print("\n".join(progress_table(runs, methods, args.epochs)))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    methods = all_methods()
    print_report("Random-fact capacity check", methods, run_check(methods, args), args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
