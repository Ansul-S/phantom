# Phase 1: random-fact capacity, trained from scratch

**Result:** trained from scratch to memorize random facts, genome layers hold
less knowledge per stored bit than trained ternary, trained sign and 4-bit
round-to-nearest (RTN) models of the same stored size. Under the rule fixed
before measuring, both genome configurations get the verdict *does not
support*. This is early, small-scale evidence against H1 for the genome in its
current form, with a fixed random exon library and 4-bit codes. The H1 test
itself is in Phase 2.

- **Genome P = 4, C = 16** (1.25 bits per weight) holds 0.318 knowledge bits per
  stored bit. That is 0.78× trained ternary (0.410), 0.88× trained sign
  (0.360), 0.96× dense → RTN 4-bit (0.333) and 3.02× dense float16 (0.105).
- **Genome P = 2, C = 32** (0.5 bits per weight) holds 0.222, or 0.54× trained
  ternary.
- **The seeds agree.** The range over three seeds is at most 0.004 knowledge
  bits per stored bit for every method. The gap from the genome to ternary
  is 0.092.
- **At exactly the same storage format, sign codes beat genome codes.** Trained
  sign and genome P = 4, C = 16 have the same width, the same bits per weight
  and the same number of values per block of 16 weights. Sign holds 13% more
  knowledge.
- **Most quantized runs, genome runs included, are flagged as not
  converged.** The flags do not affect the verdict; see
  [Is the verdict robust?](#is-the-verdict-robust).

## Question

From `docs/proposal.md`, Section 2:

> **H1:** With the same stored size, genome-form models hold at least 1.5× the
> **knowledge per stored bit** of standard models and of models quantized to
> that size.

The H1 test in Phase 2 uses synthetic biographies on a transformer. This check
is a small, early look at the same question. Its task is memorizing random
facts, which have no structure that a shared exon library could use, so it
measures how much the weights can store per stored bit.

### Verdict rule

Fixed before measuring. Each genome configuration is compared with every
baseline on capacity per stored bit, averaged over seeds:

- *supports H1 at this scale*: at least 1.5× every baseline, and its lowest
  seed above every baseline's highest seed;
- *better, below the H1 threshold*: above every baseline, but less than 1.5×
  at least one;
- *does not support*: below at least one baseline.

## Setup

- **Machine:** MacBook Air, Apple M4 with 16 GB, macOS 27.2.1, on AC power with
  Low Power Mode off.
  - Software: Python 3.11.15, MLX 0.32.5, NumPy 2.4.6.
  - Measured on 2026-12-07; the run took 7,019 s.
  - No timing is part of the results.
- **Task:** memorize `N` random facts.
  - Fact `k` maps a key to a value drawn uniformly from `D = 256` values, so
    each fact holds 8 bits.
  - The key enters as a fixed Gaussian vector of 256 values, generated from the
    run seed. Like the exon library, the inputs cost no stored bits, and every
    method gets the same ones.
  - Fact counts: 16,384, 32,768 and 65,536, which is ¼, ½ and 1× the budget in
    fact bits.
  - Seeds 0, 1 and 2. The seed sets the facts, the inputs, the starting
    weights and the exon library.
- **Model:** `x (256) → W1 → RMS norm (no weights) → GELU → W2 → logits (256)`.
  `W1` and `W2` are the only stored state: no biases and no norm weights.
- **Equal stored size:** every model stores 524,288 bits (2^19). Its hidden
  width is `budget / (bits per weight · 512)`, rounded to a multiple of 64.

### Methods

Every method except post-training RTN trains through its own rounding rule
with a straight-through estimator: the forward pass uses the stored weights,
and the gradient passes to latent float32 weights as if the rounding were the
identity.

| Method | Stored form | Bits/weight | Hidden width | Stored bits | Learning rate |
|---|---|---:|---:|---:|---:|
| dense fp16 | Weights in float16. | 16.00 | 64 | 524,288 | 1e-2 |
| dense → RTN 4-bit | Trained as dense fp16, then rounded with `symmetric_rtn`: signed 4-bit codes, one float16 scale per 64 weights. | 4.25 | 256 | 557,056 | 3e-3 |
| trained ternary | `ternary_rtn`: codes −1, 0, 1 with the mean `\|w\|` of each group of 64 as scale, as in BitNet b1.58. Counted at `log2 3` bits per code. | 1.83 | 576 | 541,152 | 3e-3 |
| trained sign (1-bit) | `symmetric_rtn` at 1 bit: signs, with the mean `\|w\|` of each group of 64 as scale. | 1.25 | 832 | 532,480 | 1e-3 |
| genome P=4 C=16 | `GenomeLinear`: 4-bit codes on 4 hashed exons per block of 16 weights, one float16 scale per 64 weights (`max_abs`), library of 256 exons. | 1.25 | 832 | 532,480 | 1e-2 |
| genome P=2 C=32 | As above, 2 exons per block of 32 weights. | 0.50 | 2,048 | 524,288 | 3e-3 |

The genome's group scales use the `max_abs` rule, chosen before this run; see
[Scale rule of the genome layer](#scale-rule-of-the-genome-layer).

### Training

- Adam, batch 512, 800 epochs: every fact is seen 800 times. A 5% linear
  warm-up is followed by cosine decay to zero.
- Learning rate: for each method, the best of 3e-4, 1e-3, 3e-3 and 1e-2 by
  knowledge bits, on 32,768 facts with seed 0. A rate whose run diverges
  cannot be chosen; none diverged.

### Measurements

- **Knowledge bits:** `N · log2 D − Σ_k CE_k / ln 2`, with the weights as
  stored (rounded codes and float16 scales, or float16 weights).
  - It is a code-length lower bound on the information the weights hold about
    the facts.
  - It can never exceed the stored bits; every run checks this.
  - It is negative when the model is more confidently wrong than a uniform
    guess.
- **Capacity:** the most knowledge bits of a method over the three fact
  counts, for each seed.
- **Accuracy:** the share of facts whose highest logit is the right value.

## Results

Values are the mean over seeds 0, 1 and 2, with the range in brackets.

### Capacity at equal stored size

| Method | Stored bits | Capacity (bits) | Per stored bit | Per weight |
|---|---:|---:|---:|---:|
| dense fp16 | 524,288 | 55,273 (55,039–55,504) | 0.105 (0.105–0.106) | 1.687 (1.680–1.694) |
| dense → RTN 4-bit | 557,056 | 185,500 (184,694–186,171) | 0.333 (0.332–0.334) | 1.415 (1.409–1.420) |
| trained ternary | 541,152 | 221,614 (220,898–222,204) | 0.410 (0.408–0.411) | 0.751 (0.749–0.753) |
| trained sign (1-bit) | 532,480 | 191,939 (191,618–192,348) | 0.360 (0.360–0.361) | 0.451 (0.450–0.452) |
| genome P=4 C=16 | 532,480 | 169,552 (168,517–170,631) | 0.318 (0.316–0.320) | 0.398 (0.396–0.401) |
| genome P=2 C=32 | 524,288 | 116,381 (116,088–116,540) | 0.222 (0.221–0.222) | 0.111 (0.111–0.111) |

No method recalls more than 95% of the facts at the largest count, so no
capacity is limited by the fact counts tried.

### Genome against each baseline

Capacity per stored bit, genome divided by baseline.

| Genome | Per stored bit | vs dense fp16 | vs dense → RTN 4-bit | vs trained ternary | vs trained sign (1-bit) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| genome P=4 C=16 | 0.318 | 3.02× | 0.96× | 0.78× | 0.88× | does not support |
| genome P=2 C=32 | 0.222 | 2.11× | 0.67× | 0.54× | 0.62× | does not support |

### Knowledge by fact count

| Method | Facts | Fact bits | Knowledge bits | Per stored bit | Accuracy |
|---|---:|---:|---:|---:|---:|
| dense fp16 | 16,384 | 131,072 | 55,273 (55,039–55,504) | 0.105 (0.105–0.106) | 0.292 (0.286–0.295) |
| dense fp16 | 32,768 | 262,144 | 53,162 (53,111–53,235) | 0.101 (0.101–0.102) | 0.105 (0.102–0.107) |
| dense fp16 | 65,536 | 524,288 | 52,924 (52,812–53,095) | 0.101 (0.101–0.101) | 0.047 (0.046–0.047) |
| dense → RTN 4-bit | 16,384 | 131,072 | 130,903 (130,886–130,925) | 0.235 (0.235–0.235) | 0.999 (0.999–0.999) |
| dense → RTN 4-bit | 32,768 | 262,144 | 184,947 (184,310–186,171) | 0.332 (0.331–0.334) | 0.500 (0.497–0.503) |
| dense → RTN 4-bit | 65,536 | 524,288 | 184,741 (183,895–185,635) | 0.332 (0.330–0.333) | 0.209 (0.208–0.210) |
| trained ternary | 16,384 | 131,072 | 131,063 (131,062–131,063) | 0.242 (0.242–0.242) | 1.000 (1.000–1.000) |
| trained ternary | 32,768 | 262,144 | 221,614 (220,898–222,204) | 0.410 (0.408–0.411) | 0.762 (0.758–0.765) |
| trained ternary | 65,536 | 524,288 | 144,470 (143,639–145,723) | 0.267 (0.265–0.269) | 0.281 (0.280–0.281) |
| trained sign (1-bit) | 16,384 | 131,072 | 130,630 (130,620–130,641) | 0.245 (0.245–0.245) | 1.000 (1.000–1.000) |
| trained sign (1-bit) | 32,768 | 262,144 | 191,939 (191,618–192,348) | 0.360 (0.360–0.361) | 0.615 (0.612–0.618) |
| trained sign (1-bit) | 65,536 | 524,288 | 121,096 (120,558–121,577) | 0.227 (0.226–0.228) | 0.241 (0.237–0.243) |
| genome P=4 C=16 | 16,384 | 131,072 | 131,072 (131,072–131,072) | 0.246 (0.246–0.246) | 1.000 (1.000–1.000) |
| genome P=4 C=16 | 32,768 | 262,144 | 169,552 (168,517–170,631) | 0.318 (0.316–0.320) | 0.535 (0.533–0.539) |
| genome P=4 C=16 | 65,536 | 524,288 | 120,214 (115,768–123,370) | 0.226 (0.217–0.232) | 0.167 (0.161–0.172) |
| genome P=2 C=32 | 16,384 | 131,072 | 116,381 (116,088–116,540) | 0.222 (0.221–0.222) | 0.853 (0.849–0.857) |
| genome P=2 C=32 | 32,768 | 262,144 | 98,918 (98,514–99,172) | 0.189 (0.188–0.189) | 0.258 (0.255–0.259) |
| genome P=2 C=32 | 65,536 | 524,288 | 95,835 (95,273–96,130) | 0.183 (0.182–0.183) | 0.097 (0.097–0.098) |

- At 16,384 facts, every method except dense fp16 and genome P = 2 recalls
  almost every fact, so this count does not separate them.
- Trained ternary, trained sign and genome P = 4 hold less at 65,536 facts than
  at 32,768. Dense fp16 and RTN 4-bit stay level. Capacity takes the best count
  for each method, so this drop does not enter the comparison.

### Learning-rate sweep

Knowledge bits (accuracy) on 32,768 facts, seed 0. The chosen rate is in bold.

| Method | lr 3e-4 | lr 1e-3 | lr 3e-3 | lr 1e-2 |
|---|---:|---:|---:|---:|
| dense fp16 | 43,084 (0.080) | 48,982 (0.093) | 51,588 (0.101) | **53,235 (0.107)** |
| dense → RTN 4-bit | 154,199 (0.460) | 184,451 (0.516) | **186,171 (0.503)** | 148,170 (0.503) |
| trained ternary | 178,998 (0.627) | 213,002 (0.720) | **221,741 (0.763)** | 181,494 (0.767) |
| trained sign (1-bit) | 176,519 (0.569) | **192,348 (0.618)** | 145,252 (0.625) | -52,834 (0.631) |
| genome P=4 C=16 | 147,751 (0.449) | 160,098 (0.493) | 166,529 (0.517) | **169,506 (0.534)** |
| genome P=2 C=32 | 91,752 (0.228) | 96,597 (0.246) | **99,068 (0.259)** | 97,876 (0.257) |

- Dense fp16 and genome P = 4 do best at the highest rate tried. From 3e-3 to
  1e-2 they gain 3.2% and 1.8%.
- Trained sign at 1e-2 has its highest accuracy but negative knowledge: its
  wrong answers are so confident that the cross-entropy is above that of a
  uniform guess.

### Training progress

Knowledge bits before training, at the midpoint and at the end. A run that
gains more than 5% of its final knowledge in the second half is flagged as
not converged.

| Method | Facts | Before training | After 400 epochs | After 800 epochs | Gain in second half (worst seed) |
|---|---:|---:|---:|---:|---:|
| dense fp16 | 16,384 | -4,894 (-4,983–-4,812) | 54,542 (54,301–54,792) | 55,273 (55,039–55,504) | 1.3% |
| dense fp16 | 32,768 | -9,688 (-9,854–-9,543) | 52,478 (52,371–52,636) | 53,162 (53,111–53,235) | 1.4% |
| dense fp16 | 65,536 | -19,856 (-20,139–-19,365) | 51,798 (51,720–51,945) | 52,924 (52,812–53,095) | 2.2% |
| dense → RTN 4-bit | 16,384 | -5,027 (-5,241–-4,757) | 130,674 (130,643–130,698) | 130,903 (130,886–130,925) | 0.2% |
| dense → RTN 4-bit | 32,768 | -10,286 (-10,933–-9,752) | 187,816 (187,251–188,532) | 184,947 (184,310–186,171) | -1.3% |
| dense → RTN 4-bit | 65,536 | -21,008 (-21,541–-20,350) | 184,479 (183,641–185,064) | 184,741 (183,895–185,635) | 0.6% |
| trained ternary | 16,384 | -2,256 (-2,301–-2,190) | 122,797 (122,453–123,372) | 131,063 (131,062–131,063) | 6.6% **not converged** |
| trained ternary | 32,768 | -4,633 (-4,706–-4,539) | 62,985 (61,577–64,016) | 221,614 (220,898–222,204) | 72.3% **not converged** |
| trained ternary | 65,536 | -9,253 (-9,495–-8,990) | -165,133 (-167,870–-161,819) | 144,470 (143,639–145,723) | 216.9% **not converged** |
| trained sign (1-bit) | 16,384 | -3,115 (-3,256–-3,012) | 106,697 (105,496–107,781) | 130,630 (130,620–130,641) | 19.2% **not converged** |
| trained sign (1-bit) | 32,768 | -6,365 (-6,583–-6,209) | 41,267 (35,929–46,032) | 191,939 (191,618–192,348) | 81.2% **not converged** |
| trained sign (1-bit) | 65,536 | -12,653 (-12,691–-12,613) | -227,511 (-238,202–-220,142) | 121,096 (120,558–121,577) | 295.9% **not converged** |
| genome P=4 C=16 | 16,384 | -5,099 (-5,370–-4,942) | 129,039 (128,906–129,160) | 131,072 (131,072–131,072) | 1.7% |
| genome P=4 C=16 | 32,768 | -9,991 (-10,303–-9,714) | 132,576 (130,529–133,995) | 169,552 (168,517–170,631) | 23.0% **not converged** |
| genome P=4 C=16 | 65,536 | -20,513 (-21,123–-20,162) | 52,439 (50,019–57,102) | 120,214 (115,768–123,370) | 59.5% **not converged** |
| genome P=2 C=32 | 16,384 | -5,047 (-5,242–-4,881) | 105,991 (105,700–106,349) | 116,381 (116,088–116,540) | 9.1% **not converged** |
| genome P=2 C=32 | 32,768 | -9,869 (-10,181–-9,436) | 95,007 (94,431–95,534) | 98,918 (98,514–99,172) | 4.2% |
| genome P=2 C=32 | 65,536 | -19,918 (-21,012–-19,170) | 91,312 (91,131–91,522) | 95,835 (95,273–96,130) | 5.2% **not converged** |

### Scale rule of the genome layer

`GenomeLinear` can set its group scales in three ways:

- `max_abs`: derived from the coefficients in every forward pass, so that the
  largest `|coeff|` of a group maps to the largest code.
- `learned`: trained directly, as in LSQ.
- `learned_log`: trained as logarithms, so a scale cannot reach zero.

A first pilot with learned scales diverged: some scales crossed zero after
36 steps. Before the main run, each rule was trained on 32,768 facts with
seed 0, for 400 epochs, at learning rates 3e-4, 1e-3 and 3e-3.

**Selection rule**, fixed before measuring: the default becomes the rule with
the most knowledge bits at its best learning rate, summed over both genome
configurations.

Knowledge bits (accuracy); the best rate for each rule is in bold:

| Genome | Scale rule | lr 3e-4 | lr 1e-3 | lr 3e-3 | Gain in second half (best lr) |
|---|---|---:|---:|---:|---:|
| P=4 C=16 | max_abs | 136,142 (0.405) | 153,662 (0.474) | **162,282 (0.501)** | 12.6% |
| P=4 C=16 | learned | **113,859 (0.314)** | 79,643 (0.197) | 26,674 (0.087) | 4.8% |
| P=4 C=16 | learned_log | 103,218 (0.288) | **120,916 (0.341)** | 106,251 (0.283) | 3.9% |
| P=2 C=32 | max_abs | 86,672 (0.211) | 94,166 (0.234) | **97,407 (0.255)** | 3.8% |
| P=2 C=32 | learned | **51,348 (0.111)** | 16,914 (0.039) | 3,132 (0.018) | 2.2% |
| P=2 C=32 | learned_log | 51,953 (0.115) | **59,856 (0.130)** | 51,569 (0.107) | 2.7% |

| Scale rule | P=4 C=16 | P=2 C=32 | Total |
|---|---:|---:|---:|
| **max_abs** | 162,282 | 97,407 | **259,689** |
| learned_log | 120,916 | 59,856 | 180,771 |
| learned | 113,859 | 51,348 | 165,207 |

`max_abs` was selected and is now the default of `GenomeLinear`.

## Discussion

### Is the verdict robust?

The verdict needs the genome to be below only one baseline. P = 4 is 22% below
trained ternary per stored bit, and P = 2 is 46% below it.

- **Seeds:** every capacity varies by at most 0.004 per stored bit over the
  three seeds, against a gap of 0.092 to ternary.
- **Learning rate:** genome P = 4 does best at the highest rate tried, but going
  from 3e-3 to 1e-2 gained only 1.8%. A further step would have to gain far
  more to close a 22% gap.
- **Convergence:** most quantized runs gain more than 5% in the second half.
  - The rule compares the midpoint with the end. Under cosine decay, the
    learning rate at the midpoint is still 54% of its peak.
  - At the midpoint, ternary and sign runs on 32,768 facts hold less than a
    third of their final knowledge. On 65,536 facts they are confidently
    wrong, with knowledge far below zero. They recover as the rate decays, so
    the flag mostly measures the schedule, not a lack of epochs. This
    explanation fits the numbers but was not tested separately.
  - For the genome there is a direct check. The scale-rule comparison trained
    the same runs (32,768 facts, seed 0, `max_abs`, 3e-3) for 400 epochs in
    total. Doubling to 800 epochs raised P = 4 from 162,282 to 166,529 bits
    (+2.6%) and P = 2 from 97,407 to 99,068 bits (+1.7%).
  - Longer training of the baselines could only raise them, which leaves the
    verdict unchanged. The genome gained less than 3% from twice the training.

The exact ratios can move with longer training or a wider rate grid. The
verdict cannot, unless the genome gains several times more than it did from
doubling its training.

### Same storage, different code values

Genome P = 4, C = 16 and trained sign store the same format:

- the same width (832) and the same 1.25 bits per weight;
- one float16 scale per 64 weights;
- 16 code bits per block of 16 weights, so each block can take 2^16 values
  per scale.

The only difference is where those values lie. Sign codes are the corners of
the 16-dimensional cube. Genome codes form a grid of 16^4 points in a random
4-dimensional subspace, set by the hashed exons. Sign holds 13% more knowledge.
Random facts give the fixed library nothing to use, so confining each block to
a random subspace costs capacity.

### Code precision

The two methods with 4-bit codes are close: genome P = 4 at 0.318 and RTN 4-bit
at 0.333. Ternary codes do best (0.410) and 1-bit codes are second (0.360).
This suggests that storage per bit here depends on the precision of the
stored codes more than on how they are combined. This was not tested
separately. The genome was tested only with 4-bit codes. The risk table of
`docs/proposal.md` (Section 7) says to "test a learnable library and different
code sizes before concluding"; neither was tested here.

### Check against published capacity

Dense fp16 holds 1.69 knowledge bits per weight. [Physics of LMs
3.3](https://arxiv.org/abs/2404.05405) reports about 2 bits per parameter for
language models that see each fact about 1,000 times; here each fact is seen
800 times. The measure behaves as expected on the ordinary model.

## What this means for Phase 2

- In its current form, with a fixed random library and 4-bit codes, the genome
  stores less per bit than low-bit training from scratch. This holds even on a
  task that measures storage alone. To reach 1.5× trained ternary, as H1
  requires, the genome would need about 1.9× its value here (0.615 against
  0.318). On synthetic biographies, the structure of the data would have to
  supply that difference.
- Before Phase 2, the two changes named in the proposal can be tested on this
  same bench: lower-precision genome codes, and a learnable library.
  Lower-precision codes were tested next; see
  [Phase 1: genome with ternary and sign codes](phase1-code-formats.md).
- Trained ternary is the strongest baseline at this size. Phase 2 comparisons
  include it.

## Limitations

- One small model (two layers, 2^19 stored bits) and one task without
  structure.
- Fact counts are a factor of 2 apart, and capacity is the best of three. The
  true peak of each method can lie between them.
- One learning-rate grid, chosen on seed 0 at 32,768 facts. Two methods do best
  at its highest rate.
- Convergence: see [Is the verdict robust?](#is-the-verdict-robust). The
  baselines were not trained at other lengths.
- Ternary codes are counted at the packing limit of `log2 3` bits. Counted at
  2 bits per code, the same ternary models would hold 0.334 per stored bit,
  still above the genome.
- The genome uses one library size (256), one group size (64), 4-bit codes and
  `max_abs` scales. The library is fixed, not learned.

## Reproduce

From the repository root:

```sh
uv run python bench/fact_capacity.py            # 3 seeds, 800 epochs, about 2 hours on the M4
uv run python bench/fact_capacity.py --quick    # 1 seed, 16,384 facts, 20 epochs, about 10 seconds
uv run python bench/genome_scale_rules.py       # scale-rule comparison, about 23 minutes
```

Each script prints its tables as Markdown and logs every run to standard
error.
