"""Which scale rule trains genome layers best? A comparison on random facts.

:class:`phantom.genome.GenomeLinear` can set its group scales in three ways
(``scale_rule``): derived from the coefficients in every forward pass
(``max_abs``), trained directly (``learned``) or trained as logarithms
(``learned_log``). This script trains every genome configuration of the capacity
check (``bench/fact_capacity.py``) with each rule and each learning rate of a
small grid, on that check's middle fact count with seed 0, and reports the
knowledge bits each run holds at the end.

**Selection rule** (fixed before measuring): the layer's default becomes the
rule with the most knowledge bits at its best learning rate, summed over the
genome configurations. A run whose loss or knowledge becomes non-finite counts
as diverged and holds no knowledge.

Run from the repository root::

    uv run python bench/genome_scale_rules.py
"""

from __future__ import annotations

import argparse
import datetime
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from fact_capacity import (
    BUDGET_BITS,
    FACT_FRACTIONS,
    GENOME_SHAPES,
    VALUES,
    Diverged,
    Run,
    genome_method,
    log_run,
    make_facts,
    train_and_measure,
)

from phantom.genome import SCALE_RULES

EPOCHS = 400
LEARNING_RATES = (3e-4, 1e-3, 3e-3)
"""The settings the layer's default rule was selected with."""


@dataclass(frozen=True)
class Trial:
    shape: tuple[int, int]
    rule: str
    learning_rate: float
    run: Run | None
    """``None`` if training diverged."""

    @property
    def bits(self) -> float:
        return 0.0 if self.run is None else self.run.final.bits


def run_trials(count: int, epochs: int) -> list[Trial]:
    facts = make_facts(count, 0)
    trials = []
    for p, c in GENOME_SHAPES:
        for rule in SCALE_RULES["int"]:
            method = genome_method(p, c, rule)
            for lr in LEARNING_RATES:
                try:
                    run = train_and_measure(method, facts, 0, lr, epochs, BUDGET_BITS)
                    log_run(run)
                except Diverged as error:
                    print(f"{method.name}, lr {lr:g}: diverged ({error})", file=sys.stderr)
                    run = None
                trials.append(Trial((p, c), rule, lr, run))
    return trials


def best(trials: Sequence[Trial], shape: tuple[int, int], rule: str) -> Trial:
    own = [t for t in trials if t.shape == shape and t.rule == rule]
    return max(own, key=lambda t: t.bits)


def trials_table(trials: Sequence[Trial]) -> list[str]:
    header = " | ".join(f"lr {lr:g}" for lr in LEARNING_RATES)
    lines = [
        f"| Genome | Scale rule | {header} | Gain in second half (best lr) |",
        "|---|---|" + "---:|" * len(LEARNING_RATES) + "---:|",
    ]
    for p, c in GENOME_SHAPES:
        for rule in SCALE_RULES["int"]:
            top = best(trials, (p, c), rule)
            cells = []
            for lr in LEARNING_RATES:
                trial = next(
                    t
                    for t in trials
                    if t.shape == (p, c) and t.rule == rule and t.learning_rate == lr
                )
                if trial.run is None:
                    cell = "diverged"
                else:
                    cell = f"{trial.run.final.bits:,.0f} ({trial.run.final.accuracy:.3f})"
                cells.append(f"**{cell}**" if trial is top and trial.run else cell)
            gain = top.run.second_half_gain if top.run else None
            gain_cell = "—" if gain is None else f"{gain:.1%}"
            lines.append(f"| P={p} C={c} | {rule} | {' | '.join(cells)} | {gain_cell} |")
    return lines


def selection_table(trials: Sequence[Trial]) -> tuple[list[str], str]:
    totals = {
        rule: sum(best(trials, shape, rule).bits for shape in GENOME_SHAPES)
        for rule in SCALE_RULES["int"]
    }
    winner = max(totals, key=totals.get)
    header = " | ".join(f"P={p} C={c}" for p, c in GENOME_SHAPES)
    lines = [
        f"| Scale rule | {header} | Total | Selected |",
        "|---|" + "---:|" * len(GENOME_SHAPES) + "---:|---|",
    ]
    for rule in SCALE_RULES["int"]:
        cells = " | ".join(f"{best(trials, shape, rule).bits:,.0f}" for shape in GENOME_SHAPES)
        mark = "yes" if rule == winner else ""
        lines.append(f"| {rule} | {cells} | {totals[rule]:,.0f} | {mark} |")
    return lines, winner


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")

    started = time.perf_counter()
    fractions = FACT_FRACTIONS
    count = round(BUDGET_BITS * fractions[len(fractions) // 2] / math.log2(VALUES))
    trials = run_trials(count, args.epochs)
    selection, winner = selection_table(trials)

    info = mx.device_info()
    print("# Genome scale rules\n")
    print(f"- Date: {datetime.date.today().isoformat()}")
    print(f"- Device: {info['device_name']}, {info['memory_size'] / 2**30:.0f} GB")
    print(f"- MLX {mx.__version__}, NumPy {np.__version__}")
    print(
        f"- Setup of `bench/fact_capacity.py`: budget {BUDGET_BITS:,} stored bits, "
        f"{count:,} facts, seed 0, {args.epochs} epochs"
    )
    print(f"- Run time: {time.perf_counter() - started:.0f} s")
    print("\n## Knowledge bits (accuracy) by learning rate\n")
    print("\n".join(trials_table(trials)))
    print("\n## Best learning rate per rule\n")
    print("\n".join(selection))
    print(f"\nSelected: `{winner}`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
