# Phase 1: kernel go/no-go

**Verdict: NO-GO.** At P = 4, C = 16, neither fused genome kernel is as fast as
MLX's 4-bit quantized matrix multiply on any of the three shapes tested. The best
genome kernel reaches 0.68×, 0.21× and 0.45× of the int4 speed. Following the
rule, speed results are reported as bytes moved, and the kernel stays a stated
limitation until a faster version passes the same rule.

The genome layer reads 3.6× fewer weight bytes than int4 and 12.8× fewer than
fp16. The kernels are not limited by memory traffic, though. They are limited by
the work of rebuilding weights, which the current kernels do not hide.

## Rule

From `docs/proposal.md`, Section 4, fixed before any measurement:

> **GO** if fused genome generation at P = 4, C = 16 (about 1 bit per weight) is
> at least as fast as MLX's 4-bit quantized matrix multiply for the same matrix,
> at batch size 1, on the M4.

How the rule was applied:

- It is checked for every shape tested, and every shape must pass.
- For each shape, the faster of the two genome kernels is used. A model can use
  a different kernel for each layer.
- Medians are compared directly, with no tolerance.
- The exact storage at P = 4, C = 16 is **1.25 bits per weight**: 1.00 bit for
  the 4-bit codes and 0.25 bit for the float16 scales (one per 64 weights). The
  shared exon library (8 KB) is not counted. The rule's "about 1 bit" refers to
  this setting.

## Setup

- **Machine:** Apple M4 with 16 GB, macOS 27.2.1. Python 3.11.15, MLX 0.32.5.
  Measured on 2026-12-06.
- **Methods**, all computing `y = W x` with float16 activations:

| Method | What it runs | Bits/weight |
|---|---|---:|
| fp16 | `x @ W.T` with a float16 matrix | 16.00 |
| int4 | `mx.quantized_matmul`, affine 4-bit, group size 64, float16 scales and biases | 4.50 |
| build | `genome_matvec_build`: exon library in threadgroup memory, weights rebuilt in registers | 1.25 at P=4, C=16 |
| table | `genome_matvec_table`: exon·input dot-product table, then P lookups per block (two launches) | 1.25 at P=4, C=16 |

- **Shapes**, given as W = out × in:
  - 2048 × 2048, square;
  - 2048 × 8192, a down-projection;
  - 8192 × 2048, an up-projection.
- **Timing protocol**, chosen to match token-by-token decoding:
  - *Dependent chain.* The input of each product depends on the output of the
    previous one, as when one layer feeds the next.
    - A one-element add (the *link*) joins the products. It is identical for
      every method, so it adds the same time to each (about 7 µs, reported as
      `link`). It cannot change which method is faster.
    - Independent products were not used: the GPU overlaps them, which measures
      throughput, not latency.
  - *Cold weights.* Each method cycles through copies of its matrix until the
    copies fill at least 256 MB. Weights are therefore read from DRAM, not from
    the system-level cache.
    - The genome copies share the library and hash but have random codes.
    - Speed does not depend on code values.
  - *Clock.* The graph is built first, and only `mx.eval` is timed.
    - One sample is a chain of 128 products, divided by 128.
    - Each figure is the median of 15 samples.
    - The methods are interleaved within each round of samples.
  - *Tuning.* For each kernel and setting, `rows_per_simdgroup` ∈ {1, 2, 4, 8}
    and `simdgroups` ∈ {2, 4, 8, 16} were tried, with 3 samples each.
    - The best launch was then measured again, so a reported time is not the
      minimum found by the search.
- **Correctness:** before timing, every method and tuned launch was checked
  against a reference. Max error had to be within 0.5% of the largest output.
  - Genome kernels were checked against `GenomeLinear`.
  - int4 was checked against its dequantized matrix.

## Results at P = 4, C = 16

GB/s is weight bytes divided by the median time per product. "Speed vs int4" is
int4 time divided by the method's time; above 1.00× means faster than int4.

### W = 2048 × 2048

| Method | Launch (rows × simdgroups) | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s | Speed vs int4 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | – | 16.00 | 8,388,608 | 94.3 | 88.6–127.1 | 89.0 | 0.35× |
| int4 | – | 4.50 | 2,359,296 | 32.7 | 31.4–48.5 | 72.2 | 1.00× |
| build | 2 × 8 | 1.25 | 655,360 | 74.3 | 65.2–197.3 | 8.8 | 0.44× |
| table | 2 × 4 | 1.25 | 655,360 | 47.8 | 36.1–97.8 | 13.7 | 0.68× |
| link | – | – | – | 7.5 | 5.5–15.1 | – | – |

### W = 2048 × 8192

| Method | Launch (rows × simdgroups) | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s | Speed vs int4 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | – | 16.00 | 33,554,432 | 373.3 | 362.2–562.2 | 89.9 | 0.31× |
| int4 | – | 4.50 | 9,437,184 | 115.5 | 107.0–163.9 | 81.7 | 1.00× |
| build | 1 × 4 | 1.25 | 2,621,440 | 549.6 | 411.7–1057.6 | 4.8 | 0.21× |
| table | 4 × 2 | 1.25 | 2,621,440 | 650.8 | 465.5–1013.4 | 4.0 | 0.18× |
| link | – | – | – | 7.3 | 5.5–16.6 | – | – |

### W = 8192 × 2048

| Method | Launch (rows × simdgroups) | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s | Speed vs int4 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | – | 16.00 | 33,554,432 | 390.8 | 371.3–423.7 | 85.9 | 0.31× |
| int4 | – | 4.50 | 9,437,184 | 123.0 | 106.4–196.9 | 76.7 | 1.00× |
| build | 4 × 16 | 1.25 | 2,621,440 | 741.3 | 463.3–1233.3 | 3.5 | 0.17× |
| table | 1 × 8 | 1.25 | 2,621,440 | 275.5 | 230.4–376.1 | 9.5 | 0.45× |
| link | – | – | – | 7.2 | 6.7–24.1 | – | – |

### Verdict per shape

| W (out × in) | Best genome kernel | Genome µs | int4 µs | Genome ≤ int4 |
|---|---|---:|---:|---|
| 2048 × 2048 | table | 47.8 | 32.7 | no |
| 2048 × 8192 | build | 549.6 | 115.5 | no |
| 8192 × 2048 | table | 275.5 | 123.0 | no |

## Bytes moved

| W (out × in) | fp16 bytes | int4 bytes | Genome bytes (P=4, C=16) | int4 ÷ genome | fp16 ÷ genome |
|---|---:|---:|---:|---:|---:|
| 2048 × 2048 | 8,388,608 | 2,359,296 | 655,360 | 3.6× | 12.8× |
| 2048 × 8192 | 33,554,432 | 9,437,184 | 2,621,440 | 3.6× | 12.8× |
| 8192 × 2048 | 33,554,432 | 9,437,184 | 2,621,440 | 3.6× | 12.8× |

At the bandwidth that int4 reaches on each shape (72–82 GB/s), the genome bytes
would take about 9 µs (2048 × 2048) and about 32–34 µs (the two larger shapes).
These figures are computed, not measured. They are the floor that a kernel
limited only by memory traffic would approach. The table kernel needs some
extra traffic for its dot-product table, which is not included.

## Why the kernels are slow

The baselines run close to the memory bandwidth of the M4: 72–90 GB/s of weight
bytes. The genome kernels reach only 3.5–14 GB/s. Their time is set by
the work of rebuilding weights, not by bytes read.

- **Build kernel.** Each weight costs P reads from threadgroup memory and P
  multiply-adds. Its time grows with P at every shape (see the sweep below). The
  32 lanes of a simdgroup read unrelated exons, so the reads are likely to
  conflict in threadgroup memory banks. This was not measured directly.
- **Table kernel.** Each weight costs P / C gathers of 4 bytes, and the lanes
  read scattered addresses in a table of (in / C) · LIB · 4 bytes. At C = 16
  that is 128 KB for in = 2048 and 512 KB for in = 8192.
  - With the same number of weights, the 2048 × 8192 shape (large table) is
    1.9–2.4× slower than 8192 × 2048 (small table).
  - Across the sweep, table time rises with P / C. At a fixed P it falls as C
    grows, because the table gets smaller.
  - The second launch adds a fixed cost on top.

## Sweep over P and C

The following results do not change the verdict, because the rule is fixed at
P = 4, C = 16. Each row was tuned and measured in its own session, interleaved
with int4. Rows are therefore not directly comparable with the tables above
(see Limitations).

### W = 2048 × 2048

| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 | Rows × simdgroups (build; table) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 8 | 1.25 | 52.9 | 74.0 | 79.6 | 0.72× | 2×16; 1×8 |
| 2 | 16 | 0.75 | 42.8 | 68.7 | 39.1 | 1.10× | 4×8; 4×8 |
| 2 | 32 | 0.50 | 38.4 | 88.1 | 22.6 | 1.70× | 1×16; 1×2 |
| 4 | 8 | 2.25 | 39.7 | 76.1 | 110.4 | 0.52× | 4×8; 1×2 |
| 4 | 16 | 1.25 | 36.8 | 94.9 | 51.2 | 0.72× | 2×8; 2×4 |
| 4 | 32 | 0.75 | 38.3 | 136.2 | 41.3 | 0.93× | 2×8; 4×8 |
| 8 | 8 | 4.25 | 41.6 | 161.5 | 212.4 | 0.26× | 2×2; 2×2 |
| 8 | 16 | 2.25 | 30.6 | 112.1 | 59.7 | 0.51× | 1×16; 1×2 |
| 8 | 32 | 1.25 | 30.8 | 148.5 | 33.5 | 0.92× | 1×16; 1×4 |

### W = 2048 × 8192

| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 | Rows × simdgroups (build; table) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 8 | 1.25 | 110.7 | 171.7 | 513.5 | 0.64× | 2×4; 8×2 |
| 2 | 16 | 0.75 | 119.2 | 216.1 | 200.2 | 0.60× | 2×8; 8×2 |
| 2 | 32 | 0.50 | 105.3 | 238.7 | 66.2 | 1.59× | 1×16; 1×8 |
| 4 | 8 | 2.25 | 106.9 | 247.1 | 1028.3 | 0.43× | 1×2; 4×4 |
| 4 | 16 | 1.25 | 112.5 | 356.6 | 444.0 | 0.32× | 1×4; 4×2 |
| 4 | 32 | 0.75 | 110.3 | 491.5 | 127.0 | 0.87× | 1×8; 2×4 |
| 8 | 8 | 4.25 | 113.2 | 643.6 | 2198.5 | 0.18× | 1×2; 1×2 |
| 8 | 16 | 2.25 | 118.0 | 792.7 | 924.7 | 0.15× | 1×2; 2×2 |
| 8 | 32 | 1.25 | 119.2 | 1020.4 | 241.2 | 0.49× | 1×16; 2×2 |

### W = 8192 × 2048

| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 | Rows × simdgroups (build; table) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 8 | 1.25 | 134.8 | 256.8 | 337.6 | 0.52× | 8×8; 8×8 |
| 2 | 16 | 0.75 | 126.0 | 264.3 | 126.6 | 1.00× | 8×8; 4×8 |
| 2 | 32 | 0.50 | 122.1 | 371.9 | 60.8 | 2.01× | 4×16; 1×4 |
| 4 | 8 | 2.25 | 123.4 | 394.8 | 582.8 | 0.31× | 1×2; 4×2 |
| 4 | 16 | 1.25 | 125.0 | 491.9 | 231.7 | 0.54× | 4×16; 1×8 |
| 4 | 32 | 0.75 | 119.7 | 565.6 | 108.0 | 1.11× | 4×16; 4×8 |
| 8 | 8 | 4.25 | 120.8 | 924.8 | 979.3 | 0.13× | 1×2; 8×4 |
| 8 | 16 | 2.25 | 119.6 | 839.7 | 372.8 | 0.32× | 4×4; 8×4 |
| 8 | 32 | 1.25 | 117.3 | 971.8 | 181.3 | 0.65× | 4×16; 1×8 |

What the sweep shows:

- At **P = 2, C = 32** (0.50 bits per weight, 0.0625 gathers per weight), the
  table kernel is faster than int4 on all three shapes: 1.59–2.01×.
- At **P = 4, C = 32** (0.75 bits per weight) it is close to int4: 0.87–1.11×.
- The build kernel is slower than int4 at every setting.

Whether P = 2 or 4 with C = 32 fits real weights well enough is a question for
the SmolLM2-135M layer fit (next task). These results are not a basis for
changing the rule's setting.

## Limitations

- Times are wall-clock times of `mx.eval`. They include CPU encoding of each
  launch and the link (about 7 µs per product, the same for every method). The
  table kernel needs two launches per product.
- Run-to-run variation is large for some methods (see the Range columns). Tuned
  launch parameters and medians differ between sessions. For example, the build
  kernel at 2048 × 8192, P = 4, C = 16 took 549.6 µs in the main table and
  356.6 µs in the sweep. The verdict does not depend on this variation:
  - At P = 4, C = 16 the best genome kernel reached at most 0.79× of the int4
    speed, on every shape and in every session. The sessions were the main
    tables, the sweep, and two shorter `--quick` runs.
- GPU clock and temperature were not controlled.
- Only batch size 1 was measured.
- The current kernels have no backward pass, so training speed was not
  measured.

## Directions for a faster kernel

These were not implemented. Any new version is judged by the same rule, with
this benchmark.

- Split the input dimension across threadgroups, so that the part of the
  dot-product table a threadgroup needs fits in threadgroup memory. Gathers
  then come from on-chip memory, not from the cache.
- Map simdgroup lanes to output rows rather than to column blocks, so that one
  simdgroup gathers from one table segment. Store the codes interleaved by row
  so that these reads coalesce.
- Store the table in float16 to halve its size.

## Reproduce

From the repository root:

```sh
uv run python bench/kernel_gonogo.py           # full sweep, about 4 minutes on the M4
uv run python bench/kernel_gonogo.py --quick   # P = 4, C = 16 only, smaller tuning grid
```

The script prints the tables in this document as Markdown and ends with the
verdict.
