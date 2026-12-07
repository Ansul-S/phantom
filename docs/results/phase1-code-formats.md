# Phase 1: genome with ternary and sign codes

**Result:** with the same codes as the two strongest baselines, the genome
still holds less knowledge per stored bit than trained ternary. Both new
genome configurations get the H1 verdict *does not support*. The new codes
close part of the gap measured in the
[capacity check](phase1-capacity-check.md), but not all of it. The rest comes
from building each block from a fixed random exon library.

- **Genome P = 10, C = 16, ternary codes** (1.24 bits per weight) holds 0.355
  knowledge bits per stored bit.
  - That is 0.87× trained ternary (0.410), the baseline with the same codes:
    *below its code format*.
  - It is 0.98× trained sign, 1.06× dense → RTN 4-bit and 3.35× dense fp16.
- **Genome P = 16, C = 16, sign codes** (1.25 bits per weight) holds 0.344.
  - That is 0.953× trained sign (0.361), the baseline with the same codes:
    *matches its code format*, just above the rule's line at 0.95×.
  - It is 0.84× trained ternary.
- **Both beat the 4-bit genome of the capacity check** (0.318), by 12% and 8%,
  and both now beat RTN 4-bit. H1 needs 1.5× trained ternary, or 0.615. The
  best genome reaches 58% of that.
- **One seed.** The run was stopped after seed 0, once the verdict was clear;
  see [Why one seed](#why-one-seed).

## Question

The capacity check found genome P = 4, C = 16 with 4-bit codes below trained
ternary, trained sign and RTN 4-bit. The two methods with 4-bit codes landed
close together, and sign codes beat the genome at exactly the same storage.
The risk table of `docs/proposal.md` (Section 7) says to "test a learnable
library and different code sizes before concluding".

This check tests the code sizes: **with the same codes as the best baselines,
does the genome match them?**

- If it does, the capacity check's loss came from the 4-bit codes.
- If it does not, confining each block to the span of its random exons costs
  capacity in itself.

### Rules

Fixed before measuring, in the docstring of `bench/genome_code_formats.py`:

1. **H1 verdict:** each new genome against all four baselines, with the rule of
   the capacity check:
   - *supports H1 at this scale*: at least 1.5× every baseline, with its lowest
     seed above every baseline's highest seed;
   - *better, below the H1 threshold*: above every baseline;
   - *does not support*: below at least one baseline.
2. **Format result:** the genome's capacity per stored bit over that of the
   trained baseline with the same codes:
   - *above its code format*: at least 1.05×, with the seeds separated;
   - *matches its code format*: at least 0.95×;
   - *below its code format*: under 0.95×.

   Ternary is compared with trained ternary, and sign with trained sign.

## Setup

Everything is as in the [capacity check](phase1-capacity-check.md#setup):
- the random-fact task and the model;
- the budget of 524,288 stored bits;
- the fact counts 16,384, 32,768 and 65,536;
- Adam for 800 epochs with warm-up and cosine decay;
- the learning-rate grid 3e-4, 1e-3, 3e-3 and 1e-2, swept on 32,768 facts with
  seed 0.

What differs:

- **Machine:** MacBook Air, Apple M4 with 16 GB, macOS 27.2.1, on AC power with
  Low Power Mode off.
  - Software: Python 3.11.15, MLX 0.32.5, NumPy 2.4.6.
  - Measured on 2026-12-07; seed 0 took 3,949 s of training.
- **Seeds:** seed 0 only.
- **Methods:** the four baselines are trained again, next to two new genome
  configurations.

### Methods

| Method | Stored form | Bits/weight | Hidden width | Stored bits | Learning rate |
|---|---|---:|---:|---:|---:|
| dense fp16 | Weights in float16. | 16.00 | 64 | 524,288 | 1e-2 |
| dense → RTN 4-bit | Trained as dense fp16, then rounded with `symmetric_rtn` at 4 bits. | 4.25 | 256 | 557,056 | 3e-3 |
| trained ternary | `ternary_rtn`: codes −1, 0, 1 with the mean `\|w\|` of each group of 64 as scale. Counted at `log2 3` bits per code. | 1.83 | 576 | 541,152 | 3e-3 |
| trained sign (1-bit) | `symmetric_rtn` at 1 bit: signs, with the mean `\|w\|` of each group of 64 as scale. | 1.25 | 832 | 532,480 | 1e-3 |
| genome P=10 C=16 ternary | `GenomeLinear` with `code_format="ternary"`: ternary codes on 10 hashed exons per block of 16 weights, `mean_abs` scales, library of 256 exons. | 1.24 | 832 | 528,476 | 3e-4 |
| genome P=16 C=16 sign | `GenomeLinear` with `code_format="sign"`: sign codes on 16 hashed exons per block of 16 weights, `mean_abs` scales. | 1.25 | 832 | 532,480 | 3e-4 |

The genome rounds its coefficients exactly as the matching baseline rounds its
weights.
- The scale of a group is the mean `|coeff|` of its codes, rounded to float16.
- Ternary codes are `round(clip(coeff / scale, −1, 1))`, and sign codes are
  the signs of the coefficients.
- Tests in `tests/test_genome.py` check that the genome's codes equal those of
  `ternary_rtn` and 1-bit `symmetric_rtn` on the same coefficients.

The two genomes differ in how much of the block they reach:
- **P = 10 < C = 16:** each block lies in a random 10-dimensional subspace.
- **P = C = 16:** the exons span the whole block, so these are sign codes in a
  random basis.

## Results

Seed 0. For each method, capacity is the most knowledge bits over the three
fact counts.

### Capacity at equal stored size

| Method | Stored bits | Capacity (bits) | Per stored bit | Per weight |
|---|---:|---:|---:|---:|
| dense fp16 | 524,288 | 55,504 | 0.106 | 1.694 |
| dense → RTN 4-bit | 557,056 | 186,171 | 0.334 | 1.420 |
| trained ternary | 541,152 | 221,741 | 0.410 | 0.752 |
| trained sign (1-bit) | 532,480 | 192,348 | 0.361 | 0.452 |
| genome P=10 C=16 ternary | 528,476 | 187,697 | 0.355 | 0.441 |
| genome P=16 C=16 sign | 532,480 | 183,229 | 0.344 | 0.430 |

No method recalls more than 95% of the facts at the largest count, so no
capacity is limited by the fact counts tried.

### Genome against each baseline (H1 verdict)

Capacity per stored bit, genome divided by baseline.

| Genome | Per stored bit | vs dense fp16 | vs dense → RTN 4-bit | vs trained ternary | vs trained sign (1-bit) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| genome P=10 C=16 ternary | 0.355 | 3.35× | 1.06× | 0.87× | 0.98× | does not support |
| genome P=16 C=16 sign | 0.344 | 3.25× | 1.03× | 0.84× | 0.95× | does not support |
| *genome P=4 C=16, 4-bit (capacity check)* | *0.318* | *3.02×* | *0.96×* | *0.78×* | *0.88×* | *does not support* |

### Genome against the trained baseline with the same codes

| Genome | Codes | Per stored bit | Baseline | Its per stored bit | Ratio | Result |
|---|---|---:|---|---:|---:|---|
| genome P=10 C=16 ternary | ternary | 0.355 | trained ternary | 0.410 | 0.87× | below its code format |
| genome P=16 C=16 sign | sign | 0.344 | trained sign (1-bit) | 0.361 | 0.95× (0.953) | matches its code format |

### Knowledge by fact count

| Method | Facts | Knowledge bits | Per stored bit | Accuracy |
|---|---:|---:|---:|---:|
| dense fp16 | 16,384 | 55,504 | 0.106 | 0.295 |
| dense fp16 | 32,768 | 53,235 | 0.102 | 0.107 |
| dense fp16 | 65,536 | 52,812 | 0.101 | 0.047 |
| dense → RTN 4-bit | 16,384 | 130,899 | 0.235 | 0.999 |
| dense → RTN 4-bit | 32,768 | 186,171 | 0.334 | 0.503 |
| dense → RTN 4-bit | 65,536 | 183,895 | 0.330 | 0.208 |
| trained ternary | 16,384 | 131,063 | 0.242 | 1.000 |
| trained ternary | 32,768 | 221,741 | 0.410 | 0.763 |
| trained ternary | 65,536 | 144,049 | 0.266 | 0.280 |
| trained sign (1-bit) | 16,384 | 130,641 | 0.245 | 1.000 |
| trained sign (1-bit) | 32,768 | 192,348 | 0.361 | 0.618 |
| trained sign (1-bit) | 65,536 | 120,558 | 0.226 | 0.237 |
| genome P=10 C=16 ternary | 16,384 | 130,141 | 0.246 | 1.000 |
| genome P=10 C=16 ternary | 32,768 | 187,697 | 0.355 | 0.585 |
| genome P=10 C=16 ternary | 65,536 | 174,803 | 0.331 | 0.215 |
| genome P=16 C=16 sign | 16,384 | 130,795 | 0.246 | 1.000 |
| genome P=16 C=16 sign | 32,768 | 183,229 | 0.344 | 0.582 |
| genome P=16 C=16 sign | 65,536 | 95,806 | 0.180 | 0.208 |

- At 16,384 facts, every method except dense fp16 recalls almost every fact,
  so this count does not separate them.
- Every method except dense fp16 has its capacity at 32,768 facts.

### Learning-rate sweep

Knowledge bits (accuracy) on 32,768 facts, seed 0. The chosen rate is in bold.

| Method | lr 3e-4 | lr 1e-3 | lr 3e-3 | lr 1e-2 |
|---|---:|---:|---:|---:|
| dense fp16 | 43,084 (0.080) | 48,982 (0.093) | 51,588 (0.101) | **53,235 (0.107)** |
| dense → RTN 4-bit | 154,199 (0.460) | 184,451 (0.516) | **186,171 (0.503)** | 148,170 (0.503) |
| trained ternary | 178,998 (0.627) | 213,002 (0.720) | **221,741 (0.763)** | 181,494 (0.767) |
| trained sign (1-bit) | 176,519 (0.569) | **192,348 (0.618)** | 145,252 (0.625) | -52,834 (0.631) |
| genome P=10 C=16 ternary | **187,697 (0.585)** | 171,744 (0.589) | 72,991 (0.595) | -305,212 (0.597) |
| genome P=16 C=16 sign | **183,229 (0.582)** | 110,850 (0.589) | -130,229 (0.597) | -979,865 (0.604) |

- Both new genomes do best at the lowest rate tried.
- Above it, their accuracy rises slightly while their knowledge falls steeply
  and turns negative. Their wrong answers become so confident that the
  cross-entropy is above that of a uniform guess. Trained sign shows the same
  effect at 1e-2.

### Reproduction of the capacity check

The four baselines run the same code with the same seed, facts and settings as
in the capacity check.
- Their sweep values above equal the capacity check's sweep table exactly.
- Each of their other seed-0 runs lies within the capacity check's range over
  seeds.

## Discussion

### What the new codes explain

The capacity check left open whether the genome lost because of its 4-bit
codes or because of its exons. One seed gives this answer:

- **Part of the loss came from the codes.** With ternary or sign codes, the
  genome gains 8–12% per stored bit and moves above RTN 4-bit.
- **The rest comes from the exon library.**
  - With P = 10 < C = 16, each block is confined to a random subspace. With the
    same codes and the same scale rule as trained ternary, the genome stores
    13% less.
  - With P = C = 16, nothing is confined: the exons are only a random basis for
    the block. The genome then stays within 5% of trained sign, which is the
    expected outcome when the basis neither helps nor hurts.

Random facts have no structure for a fixed random library to use. On this
task, the library can only cost capacity, and it costs more the more it
confines each block.

### Learning rate at the edge of the grid

Both genomes chose the lowest rate of the grid, so a lower rate might raise
them.
- Their knowledge falls steeply with every step up from 3e-4, so the true best
  rate may lie below the grid.
- The grid was fixed before measuring and was not extended.
- A gain large enough to change the H1 verdict is not plausible:
  - the ternary genome would need +15% to match trained ternary;
  - it would need +73% to reach 1.5× of it.
- A small gain could move the sign genome further into *matches*.

### Overload at 65,536 facts

At twice its capacity count, the ternary genome keeps 0.331 per stored bit.
Trained ternary falls to 0.266, and the sign genome to 0.180. This is outside
the rules and does not enter capacity. It is noted here but was not tested
further.

### Why one seed

The run was stopped after seed 0. Seeds 1 and 2 would have taken about
70 more minutes. In the capacity check, every capacity varied by at most 0.004
per stored bit over three seeds. Against that spread, seed 0 already settles:
- **Both H1 verdicts.** Each genome is 0.055–0.066 below trained ternary.
- **The ternary format result,** 0.055 below its baseline.

Seed 0 does not settle the sign format result. The *matches* line lies at
0.95 × 0.361 = 0.343 per stored bit. The sign genome is above it by 0.001,
which is less than that seed spread. Its result is *matches* on seed 0 and
could be *below* over three seeds.

## What this means for Phase 2

- With a fixed random library, the genome stays below trained ternary on
  storage per bit, even with the same codes. Code formats alone cannot reach
  H1's 1.5×.
- The second change named in the proposal, a learnable library, is still
  untested. A fair test must count the library's bits: 256 exons × 16 float16
  values are 65,536 bits, 12.5% of this check's budget.
- Trained ternary stays the strongest baseline at this size.

## Limitations

- **One seed.** See [Why one seed](#why-one-seed).
- **No convergence table.** The midpoint snapshots are printed only in the
  final report of a complete run.
- **The learning-rate grid** was the capacity check's. Both genomes did best
  at its lowest rate.
- **Codes and settings tested:**
  - ternary and sign codes at 1.25 bits per weight only;
  - no 2-bit codes and no 0.5 bits per weight;
  - one library size (256) and one group size (64);
  - the library is fixed, not learned.
- **Ternary bit count.** Ternary codes are counted at the packing limit of
  `log2 3` bits, for the genome and the baseline alike.
- **The task.** One small model and one task without structure, as in the
  capacity check.

## Reproduce

From the repository root:

```sh
uv run python bench/genome_code_formats.py --seeds 1   # seed 0, as reported here, about 66 minutes on the M4
uv run python bench/genome_code_formats.py             # 3 seeds, about 2¼ hours (estimated)
uv run python bench/genome_code_formats.py --quick     # 1 seed, 16,384 facts, 20 epochs, about 10 seconds
```

The script prints its tables as Markdown and logs every run to standard error.
