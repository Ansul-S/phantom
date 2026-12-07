"""Genome with the codes of the best baselines: ternary and sign codes.

The capacity check (``bench/fact_capacity.py``) found genome ``P=4 C=16`` with
4-bit integer codes below trained ternary, trained sign and RTN 4-bit in
knowledge per stored bit. This check gives the genome the code formats of the
two strongest baselines, at the 1.25 bits per weight of trained sign:

* ``genome P=10 C=16 ternary``: codes -1, 0 and 1, counted at ``log2 3`` bits,
  with the mean-``|coeff|`` group scale of :func:`phantom.rtn.ternary_rtn`;
  10 · log2 3 / 16 + 16 / 64 ≈ 1.24 bits per weight.
* ``genome P=16 C=16 sign``: sign codes with the mean-``|coeff|`` group scale of
  1-bit :func:`phantom.rtn.symmetric_rtn`; 16 / 16 + 16 / 64 = 1.25 bits per
  weight. With ``P = C`` these are sign codes in a random basis.

The four baselines are trained again with the same seeds, facts and settings,
so their numbers can be checked against the capacity check's.

**Rules** (fixed before measuring):

1. *H1 verdict*: each new genome against all four baselines, with the verdict
   rule of the capacity check.
2. *Format result*: the genome's capacity per stored bit over that of the
   trained baseline with the same codes (ternary with trained ternary, sign
   with trained sign), both averaged over seeds:

   * *above its code format*: a ratio of at least 1.05, with the genome's lowest
     seed above the baseline's highest;
   * *matches its code format*: otherwise, a ratio of at least 0.95. The loss of
     the 4-bit genome then came from its codes;
   * *below its code format*: a ratio under 0.95. Confining each block to the
     span of its exons then costs capacity even with the same codes.

Run from the repository root::

    uv run python bench/genome_code_formats.py [--quick]
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from fact_capacity import (
    Capacity,
    Method,
    _ratio,
    _spread,
    baseline_methods,
    genome_method,
    parse_args,
    print_report,
    run_check,
)

FORMAT_GENOMES = (
    ("ternary", 10, 16, "trained ternary"),
    ("sign", 16, 16, "trained sign (1-bit)"),
)
"""``(code format, P, C, trained baseline with the same codes)``."""

ABOVE_RATIO = 1.05
MATCH_RATIO = 0.95

FormatPair = tuple[str, Method, Method]
"""Code format, genome method and the baseline method with the same codes."""


def code_format_methods() -> tuple[list[Method], list[FormatPair]]:
    """The four baselines and the new genomes, and each genome's same-code baseline."""
    baselines = baseline_methods()
    by_name = {method.name: method for method in baselines}
    genomes, pairs = [], []
    for code_format, p, c, baseline in FORMAT_GENOMES:
        genome = genome_method(p, c, code_format=code_format)
        genomes.append(genome)
        pairs.append((code_format, genome, by_name[baseline]))
    return [*baselines, *genomes], pairs


def format_result(genome: Capacity, baseline: Capacity) -> str:
    """The format result of the docstring's rule 2."""
    ratio = _ratio(genome, baseline)
    separated = min(genome.per_stored_bit) > max(baseline.per_stored_bit)
    if ratio >= ABOVE_RATIO and separated:
        return "above its code format"
    if ratio >= MATCH_RATIO:
        return "matches its code format"
    return "below its code format"


def format_table(pairs: Sequence[tuple[str, Capacity, Capacity]]) -> list[str]:
    lines = [
        "| Genome | Codes | Per stored bit | Baseline | Its per stored bit | Ratio | Result |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for code_format, genome, baseline in pairs:
        lines.append(
            f"| {genome.method.name} | {code_format} "
            f"| {_spread(genome.per_stored_bit, '.3f')} | {baseline.method.name} "
            f"| {_spread(baseline.per_stored_bit, '.3f')} | {_ratio(genome, baseline):.2f}× "
            f"| {format_result(genome, baseline)} |"
        )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv, description=__doc__.split("\n\n")[0])
    methods, pairs = code_format_methods()
    result = run_check(methods, args)
    print_report(
        "Genome code formats: random-fact capacity",
        methods,
        result,
        args,
        genome_codes="ternary (P=10) and sign (P=16) codes with mean-|coeff| scales",
    )
    caps = {cap.method.name: cap for cap in result.capacities}
    rows = [(fmt, caps[genome.name], caps[base.name]) for fmt, genome, base in pairs]
    print("\n## Genome against the trained baseline with the same codes\n")
    print("\n".join(format_table(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
