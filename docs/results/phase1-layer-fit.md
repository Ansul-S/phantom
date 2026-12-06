# Phase 1: genome fit of a SmolLM2-135M block

**Result:** fitted to the trained weights of SmolLM2-135M, genome codes are
worse than round-to-nearest (RTN) at equal bits from 2.25 bits per weight up,
and no genome setting beats the best other method that stores the same or
fewer bits. This was the expected outcome. It shows that a dense-trained model
cannot be converted to genome form by fitting; it does not test H1, which is
about models trained in genome form.

- **Before rounding**, the fit error is within 0.001 of the expected value
  `sqrt(1 − P / C)` for every setting and seed. The fixed
  library carries no information about these weights, so a fit keeps only the
  share `P / C` that chance predicts.
- **At 1.25 bits per weight** (P = 4, C = 16), the genome has a lower loss than
  1-bit sign RTN, which stores the same bits: 3.097 against 3.303. Its weight and
  output errors are higher. Both are worse than removing the block (3.002).
- **At 2.25, 3.25 and 4.25 bits**, symmetric RTN in the same format has the
  lower loss, by 0.17, 0.26 and 18 nats.
- **At P = C = 16**, rounding the codes breaks the fit. Some 16 × 16 exon
  matrices are nearly singular, so the fitted codes are large and cancel each
  other, and rounding them gives weight errors of 28 to 1,051 times the weights.
- **Removing block 15** raises the loss by 0.166 nats. Every genome setting
  raises it by more. Affine RTN at 2.5 bits or more stays within 0.06 nats of
  the original model.

## Question

From `docs/proposal.md`, Section 4, Phase 1: check the genome layer against
round-to-nearest quantization on one SmolLM2-135M layer.

This is an **expressiveness check**. It asks how well genome codes on the fixed,
seeded exon library can represent weights that were trained in ordinary dense
form, compared with round-to-nearest (RTN) quantization that stores the same
number of bits. It does **not** test H1: Phantom models are meant to be trained
from scratch in genome form, where training can adapt the codes, and later the
library, to the genome's structure.

### Expected result

One property of the genome fit is known before measuring. The `P` exons of a
block are independent Gaussian vectors, so they span a uniformly random
`P`-dimensional subspace of the `C` weights of the block. A least-squares fit
projects the block onto that subspace, and a random subspace holds a fraction
`P / C` of the energy of any fixed vector on average. Before the codes are
rounded, the relative weight error should therefore be `sqrt(1 − P / C)`,
whatever the trained weights are: 0.968 at P = 2, C = 32 and 0.866 at P = 4,
C = 16. A sign code at the same 1.25 bits per weight has an error of about
`sqrt(1 − 2 / π) ≈ 0.60` on Gaussian weights.

## Setup

- **Machine:** MacBook Air, Apple M4 with 16 GB, macOS 27.2.1, on AC power.
  - Software: Python 3.11.15, MLX 0.32.5, mlx-lm 0.32.2, NumPy 2.4.6.
  - Measured on 2026-12-06. No timing is involved, so the power state does not
    affect the results.
- **Model:** `HuggingFaceTB/SmolLM2-135M` at revision `93efa2f097d5`, stored in
  bfloat16, run in float32 so that replaced weights are not rounded again.
- **Block:** block 15 of 30, with all seven of its linear matrices
  (3,538,944 weights):

| Matrix | Shape (out × in) |
|---|---|
| `self_attn.q_proj` | 576 × 576 |
| `self_attn.k_proj` | 192 × 576 |
| `self_attn.v_proj` | 192 × 576 |
| `self_attn.o_proj` | 576 × 576 |
| `mlp.gate_proj` | 1536 × 576 |
| `mlp.up_proj` | 1536 × 576 |
| `mlp.down_proj` | 576 × 1536 |

- **Text:** WikiText-2 raw, test split (`Salesforce/wikitext` at revision
  `b08601e04326`), joined into one text of 301,948 tokens. The first 128
  sequences of 1,024 tokens (131,072 tokens) are used for the loss. The first 8
  of them (8,192 tokens) give the real inputs of each matrix, captured from the
  original model.

### Methods

| Method | How each matrix is approximated | Bits/weight |
|---|---|---:|
| zero (block removed) | All matrices set to 0. The block then adds nothing to the residual stream. | 0 |
| genome P, C | `fit_genome_linear`: least-squares fit of each block of `C` weights on its `P` hashed exons, then 4-bit codes with one float16 scale per 64 weights, largest code at 7. Library of 256 exons. Seeds 0, 1 and 2. | 4 P / C + 0.25 |
| symmetric RTN b-bit | `symmetric_rtn`: the genome code format applied to the weights directly. Signed b-bit codes, one float16 scale per 64 weights, largest weight at `2^(b−1) − 1`. At 1 bit: signs, with the mean `|w|` of the group as scale. | b + 0.25 |
| affine RTN b-bit | `affine_rtn`: MLX's `mx.quantize`, a float16 scale and bias per 64 weights. The int4 baseline of the kernel benchmark. | b + 0.5 |

The genome settings are P = 2 at C = 32 (0.5 bits per weight) and P = 4, 8, 12
and 16 at C = 16. At C = 16 they store exactly as many bits as symmetric RTN at
1, 2, 3 and 4 bits: 1.25, 2.25, 3.25 and 4.25 bits per weight.

### Measurements

- **Weight error:** `‖Ŵ − W‖ / ‖W‖`, pooled over all seven matrices. For the
  genome it is also given before the codes are rounded, next to the expected
  value `sqrt(1 − P / C)`.
- **Output error:** `‖X (Ŵ − W)ᵀ‖ / ‖X Wᵀ‖` for each matrix on its captured
  inputs `X`, then averaged over the seven matrices. A value above 1 means the
  approximation is further from the true output than a zero output is.
- **Loss:** mean next-token cross-entropy (nats) on the 128 sequences, with all
  seven matrices of the block replaced at once. Δ loss is the change from the
  original model.

## Results

### All methods

Genome values are the mean over seeds 0, 1 and 2, with the range in brackets.

| Method | Bits/weight | Weight error | Before rounding | Expected before rounding | Output error | Loss | Δ loss | Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero (block removed) | 0.00 | 1.000 | — | — | 1.000 | 3.0017 | +0.1663 | 20.12 |
| genome P=2 C=32 | 0.50 | 0.968 (0.968–0.968) | 0.968 (0.968–0.968) | 0.968 | 0.973 (0.971–0.977) | 3.0110 (3.0081–3.0145) | +0.1756 (+0.1727–+0.1791) | 20.31 (20.25–20.38) |
| genome P=4 C=16 | 1.25 | 0.868 (0.867–0.868) | 0.866 (0.866–0.866) | 0.866 | 0.880 (0.878–0.883) | 3.0971 (3.0787–3.1118) | +0.2617 (+0.2433–+0.2763) | 22.14 (21.73–22.46) |
| symmetric RTN 1-bit | 1.25 | 0.616 | — | — | 0.733 | 3.3032 | +0.4678 | 27.20 |
| genome P=8 C=16 | 2.25 | 0.716 (0.716–0.716) | 0.707 (0.707–0.707) | 0.707 | 0.724 (0.723–0.724) | 3.1867 (3.1689–3.1957) | +0.3513 (+0.3335–+0.3603) | 24.21 (23.78–24.43) |
| symmetric RTN 2-bit | 2.25 | 0.726 | — | — | 0.600 | 3.0140 | +0.1786 | 20.37 |
| affine RTN 2-bit | 2.50 | 0.413 | — | — | 0.355 | 2.8949 | +0.0595 | 18.08 |
| genome P=12 C=16 | 3.25 | 0.556 (0.555–0.557) | 0.500 (0.500–0.501) | 0.500 | 0.566 (0.561–0.569) | 3.1282 (3.0900–3.1519) | +0.2928 (+0.2546–+0.3165) | 22.84 (21.98–23.38) |
| symmetric RTN 3-bit | 3.25 | 0.268 | — | — | 0.239 | 2.8671 | +0.0317 | 17.59 |
| affine RTN 3-bit | 3.50 | 0.200 | — | — | 0.184 | 2.8523 | +0.0168 | 17.33 |
| genome P=16 C=16 | 4.25 | 379.150 (27.927–1051.454) | 0.000 (0.000–0.001) | 0.000 | 246.792 (24.323–682.357) | 20.9607 (19.4135–22.4691) | +18.1253 (+16.5780–+19.6337) | 2.44e+09 (2.70e+08–5.73e+09) |
| symmetric RTN 4-bit | 4.25 | 0.115 | — | — | 0.110 | 2.8446 | +0.0092 | 17.19 |
| affine RTN 4-bit | 4.50 | 0.095 | — | — | 0.093 | 2.8417 | +0.0062 | 17.14 |
| original (bfloat16) | 16.00 | 0 | — | — | 0 | 2.8354 | 0 | 17.04 |

### Genome against the other methods

- *Symmetric RTN at equal bits* stores exactly as many bits as the genome
  setting.
- *Best other at ≤ bits* is the method with the lowest loss among all
  non-genome methods that store as many bits or fewer, including removing the
  block.
- *Genome lower* means a lower loss for all three seeds.

| Genome | Bits/weight | Genome loss | Symmetric RTN at equal bits | Its loss | Genome lower | Best other at ≤ bits | Its bits | Its loss | Genome lower |
|---|---:|---:|---|---:|---|---|---:|---:|---|
| genome P=2 C=32 | 0.50 | 3.0110 (3.0081–3.0145) | — | — | — | zero (block removed) | 0.00 | 3.0017 | no |
| genome P=4 C=16 | 1.25 | 3.0971 (3.0787–3.1118) | symmetric RTN 1-bit | 3.3032 | yes | zero (block removed) | 0.00 | 3.0017 | no |
| genome P=8 C=16 | 2.25 | 3.1867 (3.1689–3.1957) | symmetric RTN 2-bit | 3.0140 | no | zero (block removed) | 0.00 | 3.0017 | no |
| genome P=12 C=16 | 3.25 | 3.1282 (3.0900–3.1519) | symmetric RTN 3-bit | 2.8671 | no | symmetric RTN 3-bit | 3.25 | 2.8671 | no |
| genome P=16 C=16 | 4.25 | 20.9607 (19.4135–22.4691) | symmetric RTN 4-bit | 2.8446 | no | symmetric RTN 4-bit | 4.25 | 2.8446 | no |

### Output error per matrix

Genome values are the mean over the three seeds.

| Method | Bits/weight | q_proj 576×576 | k_proj 192×576 | v_proj 192×576 | o_proj 576×576 | gate_proj 1536×576 | up_proj 1536×576 | down_proj 576×1536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero (block removed) | 0.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| genome P=2 C=32 | 0.50 | 0.956 | 0.946 | 1.061 | 0.959 | 0.953 | 0.970 | 0.967 |
| genome P=4 C=16 | 1.25 | 0.823 | 0.836 | 1.092 | 0.852 | 0.821 | 0.867 | 0.871 |
| symmetric RTN 1-bit | 1.25 | 0.696 | 0.647 | 1.183 | 0.749 | 0.541 | 0.686 | 0.631 |
| genome P=8 C=16 | 2.25 | 0.651 | 0.617 | 1.062 | 0.676 | 0.633 | 0.709 | 0.720 |
| symmetric RTN 2-bit | 2.25 | 0.489 | 0.456 | 0.747 | 0.598 | 0.563 | 0.639 | 0.706 |
| affine RTN 2-bit | 2.50 | 0.307 | 0.253 | 0.457 | 0.355 | 0.310 | 0.385 | 0.417 |
| genome P=12 C=16 | 3.25 | 0.481 | 0.468 | 0.944 | 0.509 | 0.450 | 0.553 | 0.557 |
| symmetric RTN 3-bit | 3.25 | 0.202 | 0.171 | 0.335 | 0.232 | 0.199 | 0.259 | 0.275 |
| affine RTN 3-bit | 3.50 | 0.164 | 0.131 | 0.270 | 0.173 | 0.148 | 0.199 | 0.204 |
| genome P=16 C=16 | 4.25 | 139.482 | 36.759 | 479.060 | 152.981 | 103.383 | 280.146 | 535.732 |
| symmetric RTN 4-bit | 4.25 | 0.094 | 0.078 | 0.178 | 0.098 | 0.085 | 0.115 | 0.118 |
| affine RTN 4-bit | 4.50 | 0.082 | 0.066 | 0.158 | 0.083 | 0.071 | 0.096 | 0.097 |

- `v_proj` has the largest output error for every method except the genome at
  P = 16. For the genome at P ≤ 8 and for 1-bit RTN it is above 1: on real
  inputs, their output is further from the true output than a zero output
  would be.

## Discussion

### The fit before rounding

| P | C | Expected `sqrt(1 − P / C)` | Measured (mean of 3 seeds) |
|---:|---:|---:|---:|
| 2 | 32 | 0.968 | 0.968 |
| 4 | 16 | 0.866 | 0.866 |
| 8 | 16 | 0.707 | 0.707 |
| 12 | 16 | 0.500 | 0.500 |
| 16 | 16 | 0 | 0.000 |

The expected value holds for any fixed weights, so the match shows that the
trained weights have no structure that the random exon library can use. A
least-squares fit to a random library cannot do better than this on any
dense-trained model. Training in genome form is a different question, because
the training then looks only for weights that the genome can represent.

### Lower errors do not always mean lower loss

At 1.25 bits per weight the genome has higher weight and output errors than
1-bit sign RTN, but a lower loss. Both are least-squares fits before rounding
(the sign scale is the least-squares scale), so the error is nearly orthogonal
to the fit. The part of the block's weight norm that each one keeps is then
about `sqrt(1 − error²)`: 0.50 for the genome and 0.79 for sign RTN. When the error is
this large, a fit that keeps less of the block adds less wrong output, and comes
closer to removing the block. Below 2.5 bits, removing the block has the lowest
loss of all methods. This explanation fits the numbers but was not tested
separately.

### Why P = C fails

A separate check on `q_proj` with seed 0 measured the condition number of each
block's exon matrix (`P × C`) and the error of each block after rounding:

| P | Condition number: median | 99th percentile | Maximum | Median block error | Squared error in the worst 1% of blocks |
|---:|---:|---:|---:|---:|---:|
| 12 | 9 | 24 | 61 | 0.54 | 8.8% |
| 16 | 55 | 2,893 | 1.0 × 10⁷ | 1.24 | 100% |

- At P = 16 a few nearly singular blocks get very large codes. Rounding them
  leaves errors that no longer cancel, and these blocks hold almost all the
  squared error.
- They also set the scale of their group, so the other blocks of the group are
  rounded too coarsely. The median block error is above 1 for this reason.
- At P = 12 the exon matrices stay well conditioned, and rounding raises the
  pooled weight error only from 0.500 to 0.556.

This failure belongs to fitting and then rounding. Training in genome form
rounds the codes in every forward pass, so it does not produce codes like
these in the same way. Whether settings with P close to C train well was not
tested.

## What this means for Phase 2

- Pretrained dense models cannot be turned into genome models by fitting.
  H1 has to be tested by training in genome form from scratch, as planned.
- The RTN baselines behave as expected: 4-bit RTN costs about 0.01 nats on this
  block. At 2 bits, symmetric RTN with a max-abs scale is weak (ternary codes),
  so later comparisons use the best baseline at equal or fewer bits.

## Limitations

- One block of one small model was fitted. Other blocks and larger models were
  not tested.
- Both the genome and RTN fit the weights alone. Neither uses the inputs, as
  GPTQ-style methods do, and neither searches for better scales. Both use the
  same max-abs scale rule, except 1-bit RTN, which uses the mean `|w|`.
- The genome fit rounds the coefficients of each block independently after the
  least-squares fit. Fits that take the rounding into account were not tried.
- The loss uses the first 131,072 tokens of WikiText-2 (test) in sequences of
  1,024 tokens. It is meant for comparing methods with each other and is not
  comparable to published perplexities, which use other context lengths and
  the full split.
- Matrix inputs come from the original model. When several blocks are replaced,
  each block would see inputs that already carry errors; this was not measured.

## Reproduce

From the repository root (downloads about 270 MB once):

```sh
uv run --group bench python bench/smollm_layer_fit.py           # 3 seeds, 128 sequences, about 11 minutes on the M4
uv run --group bench python bench/smollm_layer_fit.py --quick   # 1 seed, 16 sequences, under a minute
```

The script prints the tables in this document as Markdown. `--layer` selects
another block.
