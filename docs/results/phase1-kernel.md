# Phase 1: kernel go/no-go

**Verdict: GO** (second version of the table kernel, 2026-12-06).

At P = 4, C = 16, the rewritten table kernel is faster than MLX's 4-bit
quantized matrix multiply on all three shapes tested: 1.36×, 1.57× and 1.25×
the int4 speed. It reads 3.6× fewer weight bytes than int4.

The first version of the kernels was NO-GO; see [First version](#first-version-no-go).
The figures first recorded for it were most likely measured in Low Power Mode,
and are corrected below.

## Rule

From `docs/proposal.md`, Section 4, fixed before any measurement:

> **GO** if fused genome generation at P = 4, C = 16 (about 1 bit per weight) is
> at least as fast as MLX's 4-bit quantized matrix multiply for the same matrix,
> at batch size 1, on the M4.
>
> **NO-GO** otherwise. Speed results are then reported as bytes moved, and the
> kernel stays a stated limitation until a faster version passes the same rule.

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

- **Machine:** MacBook Air, Apple M4 with 16 GB, macOS 27.2.1.
  - Software: Python 3.11.15, MLX 0.32.5.
  - Measured on 2026-12-06, **on AC power with Low Power Mode off**.
  - The benchmark prints the power state and warns when it differs.
- **Methods**, all computing `y = W x` with float16 activations:

| Method | What it runs | Bits/weight |
|---|---|---:|
| fp16 | `x @ W.T` with a float16 matrix | 16.00 |
| int4 | `mx.quantized_matmul`, affine 4-bit, group size 64, float16 scales and biases | 4.50 |
| build | `genome_matvec_build`: exon library in threadgroup memory, weights rebuilt in registers | 1.25 at P=4, C=16 |
| table | `genome_matvec_table`: exon·input dot-product table, P lookups per block (see [The table kernel](#the-table-kernel)) | 1.25 at P=4, C=16 |

- **Shapes**, given as W = out × in:
  - 2048 × 2048, square;
  - 2048 × 8192, a down-projection;
  - 8192 × 2048, an up-projection.
- **Timing protocol**, chosen to match token-by-token decoding:
  - *Dependent chain.* The input of each product depends on the output of the
    previous one, as when one layer feeds the next.
    - A one-element add (the *link*) joins the products. It is identical for
      every method, so it adds the same time to each (about 3.6–3.9 µs,
      reported as `link`). It cannot change which method is faster.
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
  - *Tuning.* Launch parameters were searched with 3 samples per point, then
    the best launch was measured again, so a reported time is not the minimum
    found by the search.
    - build: `rows_per_simdgroup` ∈ {1, 2, 4, 8} × `simdgroups` ∈ {2, 4, 8, 16}.
    - table: `simdgroups` ∈ {8, 16, 32} × `chunk` ∈ {4, 8, 16} ×
      `splits` ∈ {4, 8, 16} × `fused_table` ∈ {false, true}.
- **Correctness:** before timing, every method and tuned launch was checked
  against a reference. Max error had to be within 0.5% of the largest output.
  - Genome kernels were checked against `GenomeLinear`.
  - int4 was checked against its dequantized matrix.

## Results at P = 4, C = 16

GB/s is weight bytes divided by the median time per product. "Speed vs int4" is
int4 time divided by the method's time; above 1.00× means faster than int4.
"sg" is simdgroups per threadgroup.

### W = 2048 × 2048

| Method | Launch | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s | Speed vs int4 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | – | 16.00 | 8,388,608 | 94.8 | 88.6–101.5 | 88.5 | 0.32× |
| int4 | – | 4.50 | 2,359,296 | 30.3 | 28.4–37.9 | 77.9 | 1.00× |
| build | rows 4, sg 8 | 1.25 | 655,360 | 81.6 | 76.3–86.9 | 8.0 | 0.37× |
| table | sg 16, chunk 8, splits 16, fused table | 1.25 | 655,360 | 22.3 | 20.7–26.7 | 29.4 | **1.36×** |
| link | – | – | – | 3.6 | 3.1–9.7 | – | – |

### W = 2048 × 8192

| Method | Launch | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s | Speed vs int4 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | – | 16.00 | 33,554,432 | 351.5 | 345.5–463.8 | 95.5 | 0.31× |
| int4 | – | 4.50 | 9,437,184 | 108.5 | 102.3–110.9 | 87.0 | 1.00× |
| build | rows 1, sg 8 | 1.25 | 2,621,440 | 280.5 | 273.1–334.7 | 9.3 | 0.39× |
| table | sg 16, chunk 16, splits 16, fused table | 1.25 | 2,621,440 | 68.9 | 65.3–71.4 | 38.0 | **1.57×** |
| link | – | – | – | 3.9 | 3.3–13.3 | – | – |

### W = 8192 × 2048

| Method | Launch | Bits/weight | Weight bytes | µs/product (median) | Range | GB/s | Speed vs int4 |
|---|---|---:|---:|---:|---:|---:|---:|
| fp16 | – | 16.00 | 33,554,432 | 365.3 | 356.6–380.5 | 91.8 | 0.29× |
| int4 | – | 4.50 | 9,437,184 | 105.2 | 100.7–110.1 | 89.7 | 1.00× |
| build | rows 8, sg 8 | 1.25 | 2,621,440 | 368.7 | 344.0–407.0 | 7.1 | 0.29× |
| table | sg 16, chunk 8, splits 8 | 1.25 | 2,621,440 | 84.2 | 73.9–92.8 | 31.1 | **1.25×** |
| link | – | – | – | 3.8 | 3.4–11.7 | – | – |

### Verdict per shape

| W (out × in) | Best genome kernel | Genome µs | int4 µs | Genome ≤ int4 |
|---|---|---:|---:|---|
| 2048 × 2048 | table | 22.3 | 30.3 | yes |
| 2048 × 8192 | table | 68.9 | 108.5 | yes |
| 8192 × 2048 | table | 84.2 | 105.2 | yes |

## Bytes moved

| W (out × in) | fp16 bytes | int4 bytes | Genome bytes (P=4, C=16) | int4 ÷ genome | fp16 ÷ genome |
|---|---:|---:|---:|---:|---:|
| 2048 × 2048 | 8,388,608 | 2,359,296 | 655,360 | 3.6× | 12.8× |
| 2048 × 8192 | 33,554,432 | 9,437,184 | 2,621,440 | 3.6× | 12.8× |
| 8192 × 2048 | 33,554,432 | 9,437,184 | 2,621,440 | 3.6× | 12.8× |

The table kernel reaches 29–38 GB/s of weight bytes; fp16 and int4 reach
78–96 GB/s. The kernel is therefore still limited by its work per weight, not by
memory traffic. At the bandwidth int4 reaches, the genome bytes would take
about 8 µs (2048 × 2048) and 29–30 µs (the larger shapes). These figures are
computed, not measured, and leave out the extra traffic of the table.

## The table kernel

Both versions use `W_block x_seg = sum_p c_p (L[e_p] · x_seg)`. They precompute
the dot product of every exon with every input segment, a table of shape
(in / C) × library size, and then need P lookups per block of C weights.

**First version.**
- Each lane of a simdgroup took a different column block of one row.
- The 32 lanes therefore gathered from 32 different table rows. Those reads
  were scattered over a table of 128 KB (in = 2048) or 512 KB (in = 8192),
  read through the cache.

**Second version.**
- **One lane per output row.** At any moment, all lanes of a threadgroup
  gather from the same table row.
- **Table chunk in threadgroup memory.** A threadgroup copies the table rows of
  `chunk` column blocks into threadgroup memory, so the lookups never leave the
  chip.
- **Split input dimension.** `splits` threadgroups share the input dimension of
  one tile of rows, which gives the GPU enough threadgroups. A small second
  kernel adds their partial sums.
- **Tiled layout.** Codes and scales are stored in tiles of 32 rows (see
  `PackedGenomeLayer`), so the 32 lanes of a simdgroup read neighbouring
  addresses.
- **Optional fused table** (`fused_table=True`). Each threadgroup computes its
  table chunk itself, which saves the table launch.
  - This won on the shapes with 2048 output rows.
  - With 8192 output rows there are more tiles of rows, so the repeated table
    work costs more than the saved launch.

The build kernel was only changed to read the tiled layout. Its lanes now read
codes from scattered addresses, and it became slower: about 0.48× → 0.29–0.39×
of int4. It does not affect the verdict.

## First version (NO-GO)

The first record of this benchmark (same protocol, earlier on 2026-12-06)
reported 0.68×, 0.21× and 0.45× of int4 speed for the best genome kernel. Its
power state was not recorded.

- Later in the same session, the Mac was found on battery with Low Power Mode
  on. In that state, int4 at 2048 × 2048 took 52.9 µs, against 30.3 µs on AC
  power.
- The first record's link time (7.2–7.5 µs, against 3.6–3.9 µs here) and its
  wide ranges match Low Power Mode. Those figures are therefore treated as not
  comparable.

The first version measured again on AC power with Low Power Mode off, using the
`--quick` run (P = 4, C = 16 only, smaller tuning grid):

| W (out × in) | int4 µs | build µs | table µs | Best vs int4 | Genome ≤ int4 |
|---|---:|---:|---:|---:|---|
| 2048 × 2048 | 29.9 | 62.4 | 31.9 | 0.94× | no |
| 2048 × 8192 | 108.5 | 227.0 | 279.6 | 0.48× | no |
| 8192 × 2048 | 105.7 | 227.1 | 104.0 | 1.02× | yes |

The first version is NO-GO under either power state.

## Sweep over P and C

These results do not change the verdict, because the rule is fixed at
P = 4, C = 16. Each row was tuned and measured in its own session, interleaved
with int4. Rows are therefore not directly comparable with the tables above
(see Limitations). Launch is listed as build; table.

### W = 2048 × 2048

| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 | Launch (build; table) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 8 | 1.25 | 34.9 | 45.7 | 33.8 | 1.03× | rows 8, sg 2; sg 8, chunk 8, splits 16 |
| 2 | 16 | 0.75 | 44.0 | 80.1 | 36.7 | 1.20× | rows 1, sg 8; sg 16, chunk 16, splits 16, fused table |
| 2 | 32 | 0.50 | 30.7 | 61.0 | 15.7 | 1.95× | rows 4, sg 8; sg 32, chunk 16, splits 16, fused table |
| 4 | 8 | 2.25 | 31.7 | 60.3 | 37.9 | 0.84× | rows 1, sg 4; sg 8, chunk 8, splits 16 |
| 4 | 16 | 1.25 | 29.8 | 83.7 | 23.1 | 1.29× | rows 4, sg 8; sg 16, chunk 8, splits 16, fused table |
| 4 | 32 | 0.75 | 29.2 | 94.0 | 16.5 | 1.77× | rows 1, sg 16; sg 16, chunk 16, splits 16, fused table |
| 8 | 8 | 4.25 | 30.7 | 144.8 | 44.7 | 0.69× | rows 2, sg 8; sg 8, chunk 8, splits 16 |
| 8 | 16 | 2.25 | 30.1 | 136.9 | 28.8 | 1.04× | rows 2, sg 8; sg 8, chunk 16, splits 16 |
| 8 | 32 | 1.25 | 30.6 | 161.6 | 20.3 | 1.51× | rows 1, sg 16; sg 16, chunk 8, splits 16, fused table |

### W = 2048 × 8192

| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 | Launch (build; table) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 8 | 1.25 | 108.4 | 126.1 | 101.7 | 1.07× | rows 2, sg 8; sg 16, chunk 16, splits 16, fused table |
| 2 | 16 | 0.75 | 107.9 | 139.1 | 58.3 | 1.85× | rows 2, sg 8; sg 16, chunk 8, splits 16 |
| 2 | 32 | 0.50 | 108.6 | 199.3 | 40.0 | 2.71× | rows 2, sg 8; sg 8, chunk 8, splits 16 |
| 4 | 8 | 2.25 | 107.7 | 196.2 | 121.9 | 0.88× | rows 1, sg 4; sg 16, chunk 16, splits 16, fused table |
| 4 | 16 | 1.25 | 107.8 | 279.9 | 68.4 | 1.58× | rows 1, sg 8; sg 16, chunk 16, splits 16, fused table |
| 4 | 32 | 0.75 | 108.5 | 336.6 | 45.5 | 2.38× | rows 2, sg 8; sg 8, chunk 4, splits 16 |
| 8 | 8 | 4.25 | 108.5 | 541.6 | 152.6 | 0.71× | rows 1, sg 16; sg 16, chunk 16, splits 16, fused table |
| 8 | 16 | 2.25 | 107.9 | 502.0 | 87.8 | 1.23× | rows 4, sg 4; sg 16, chunk 8, splits 16, fused table |
| 8 | 32 | 1.25 | 107.7 | 601.9 | 53.5 | 2.01× | rows 1, sg 16; sg 8, chunk 4, splits 16 |

### W = 8192 × 2048

| P | C | Bits/weight | int4 µs | build µs | table µs | Best vs int4 | Launch (build; table) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 8 | 1.25 | 105.7 | 124.8 | 85.9 | 1.23× | rows 4, sg 16; sg 32, chunk 8, splits 16 |
| 2 | 16 | 0.75 | 104.4 | 138.2 | 54.3 | 1.92× | rows 4, sg 16; sg 8, chunk 8, splits 16 |
| 2 | 32 | 0.50 | 104.2 | 199.7 | 34.4 | 3.03× | rows 8, sg 8; sg 8, chunk 4, splits 4 |
| 4 | 8 | 2.25 | 105.2 | 290.2 | 146.9 | 0.72× | rows 1, sg 4; sg 32, chunk 16, splits 16 |
| 4 | 16 | 1.25 | 108.0 | 340.8 | 70.9 | 1.52× | rows 8, sg 8; sg 16, chunk 8, splits 8 |
| 4 | 32 | 0.75 | 103.9 | 347.9 | 43.0 | 2.42× | rows 8, sg 8; sg 8, chunk 8, splits 8 |
| 8 | 8 | 4.25 | 111.8 | 815.4 | 207.8 | 0.54× | rows 1, sg 2; sg 32, chunk 16, splits 16 |
| 8 | 16 | 2.25 | 113.4 | 788.2 | 117.6 | 0.96× | rows 2, sg 8; sg 16, chunk 16, splits 8 |
| 8 | 32 | 1.25 | 111.3 | 1007.8 | 77.2 | 1.44× | rows 2, sg 8; sg 8, chunk 8, splits 4 |

What the sweep shows:

- The table kernel's time follows the lookups per weight (P / C) and the table
  size (smaller for larger C).
  - It is faster than int4 at every setting except P = 4, C = 8 and
    P = 8, C = 8 on all shapes, and P = 8, C = 16 at 8192 × 2048 (0.96×).
  - At P = 2, C = 32 (0.50 bits per weight) it reaches 1.95–3.03× the int4
    speed.
- The build kernel is slower than int4 at every setting.
- Whether other settings fit real weights well enough is a question for the
  SmolLM2-135M layer fit (next task).

## Limitations

- Times are wall-clock times of `mx.eval`. They include CPU encoding of each
  launch and the link (about 3.6–3.9 µs per product, the same for every
  method).
  - The table kernel needs two launches per product: either the table and the
    gather, or the fused gather and the sum of the splits.
  - It needs three launches when the table is precomputed and the input is
    split.
  - int4 needs one launch.
- Run-to-run variation is visible in the Range columns, and the tuned launches
  differ between sessions. For example, the table kernel at 8192 × 2048,
  P = 4, C = 16 took 84.2 µs in the main table and 70.9 µs in the sweep.
  - At P = 4, C = 16 the table kernel reached at least 1.25× the int4 speed on
    every shape and in every session. The sessions were the main tables, the
    sweep, and a `--quick` run (1.35×, 1.47×, 1.67×).
- Power state matters. Results are valid on AC power with Low Power Mode off,
  as printed by the benchmark. GPU clock and temperature were not otherwise
  controlled.
- Only batch size 1 was measured.
- The kernels have no backward pass, so training speed was not measured.
- The default launch of `genome_matvec_table` (`simdgroups=16`, `chunk=8`,
  `splits` up to 16, precomputed table) follows the tuned results but was not
  measured on its own.

## Reproduce

From the repository root, on AC power with Low Power Mode off:

```sh
uv run python bench/kernel_gonogo.py           # full sweep, about 4 minutes on the M4
uv run python bench/kernel_gonogo.py --quick   # P = 4, C = 16 only, smaller tuning grid
```

The script prints the tables in this document as Markdown and ends with the
verdict.
