# Phantom: research proposal

**Draft:** v0.2, 6 December 2026. Revised after the literature review in [`literature-review.md`](literature-review.md). v0.2 records the Phase 1 decisions (Section 8).

## 1. Summary

Phantom is a brain-inspired model architecture. It does not copy the brain; it takes three lessons from biology and turns each into a form that standard chips run well:

1. **The genome is a recipe, not a copy.**
   - Weights are not stored. Every layer and every expert is generated on the chip from one shared, seeded library of weight pieces ("exons") combined by small low-bit codes.
2. **Gene expression.**
   - A router switches on only a few experts for each input, and only those experts are generated.
3. **Hippocampus and cortex.**
   - A fast-write memory learns new facts in one exposure.
   - Memories that are rarely used become "silent": they move to the SSD, and a strong matching cue can still bring them back.
   - An offline "sleep" phase replays memories into the slow-learning network.

The project tests whether this combination answers faster, learns faster and uses less energy than standard models on an ordinary computer (Apple M4, 16 GB).

## 2. Research questions and hypotheses

The thresholds below are starting values. They are fixed before Phase 2 begins and are not changed after results arrive.

| ID | Question | Hypothesis | Main measurement |
|---|---|---|---|
| H1 | Does a model trained from scratch in genome form store knowledge more efficiently? | With the same stored size, genome-form models hold at least 1.5× the **knowledge per stored bit** of standard models and of models quantized to that size. | Synthetic-biography recall converted to bits (Allen-Zhu & Li method) |
| H2 | **Faster answers:** does routed, fused generation make it faster in practice? | At equal TinyStories validation loss (within 2%), Phantom produces at least 2× the tokens/s of a dense FP16 baseline and at least 1.3× that of a 4-bit baseline, at batch size 1 on the M4. | Tokens/s, latency, peak memory |
| H3 | **Faster learning:** can it learn in one shot and recall silent memories? | New facts are recalled at least 90% of the time after one exposure. Loss on old tasks rises by 1% or less. Silent memories are recalled at least 80% of the time after moving to the SSD. | Recall, examples needed, seconds needed, old-task loss |
| H4 | **Less energy:** does it move fewer bytes per answer? | At equal quality, it moves at least 4× fewer bytes per answer than a dense FP16 baseline. | Bytes moved and calculations per answer; optional `powermetrics` reading |

Negative results are reported alongside positive ones.

## 3. System design (v1)

**Genome layer**
- A block of C weights is built as `W = Σ_p c_p · L[h(layer, block, p)]`.
- **L:** one exon library for the whole model, generated from a single seed. Making part of it learnable is tested as a variant.
- **h:** a fixed hash. It needs no storage.
- **c:** 4-bit coefficients with a scale for each group, trained with a straight-through estimator.
- **Storage cost:** about 4·P / C bits per weight. For example, P = 4 and C = 16 gives 1 bit per weight.

**Splicing**
- Every layer and every expert uses the same library.
- This differs from MoBE, which shares only within a layer, and from Basis Sharing, which shares only between pairs of layers.

**Cortex**
- Transformer-style blocks.
- The feed-forward part is replaced by many small genome-form experts, and a router switches on the top-k of them.

**Expression**
- A fused Metal kernel builds each expert's weights in on-chip threadgroup memory while it multiplies.
- Generated weights are never written back to main memory, because writing them back would increase memory traffic (literature review, correction 3).

**Hippocampus**
- A memory layer whose keys are sparse top-k codes of the hidden state. This is pattern separation, as in the dentate gyrus.
- Writing a memory takes one step and no backpropagation.
- Reading uses top-k similarity with softmax, which is modern-Hopfield recall.

**Silent tier**
- Each memory has a strength that decays when it is not used.
- Weak entries move to a memory-mapped file on the SSD. A compact key index stays in RAM.
- A cue above a set threshold fetches the silent entry back.

**Sleep**
- Offline replay distils memory entries into the cortex codes.
- Old-knowledge loss is measured after every sleep phase.

**Comparisons only, not part of the core system**
- Spiking units (vision only).
- A CPPN-style development network that predicts the codes.

## 4. Phases

| Phase | Content | Exit condition |
|---|---|---|
| 1 | Components with unit tests: genome layer, router, hippocampus with tiers, counters. **Kernel test:** fused generation vs reading FP16 and int4 weights on the M4. Check the genome layer against round-to-nearest quantization on one SmolLM2-135M layer. | Tests pass. Go/no-go on the fused kernel. If no-go, speed results are reported as bytes moved until a faster kernel exists. |
| 2 | Memory tasks: synthetic biographies (H1); associative recall from partial cues; capacity; silent-memory recall (H3). | H1 result with 3 random seeds |
| 3 | Vision: MNIST, then CIFAR-10. Held-out classes learned few-shot through the hippocampus. Spiking comparison. | Results for H2–H4 on vision |
| 4 | Language: TinyStories with models of 5–30M parameters. New made-up facts learned in one shot. | Results for H2–H4 on language |
| 5 | Ablations: remove the genome, the shared library, the router, the hippocampus, the silent tier or sleep, one at a time. | Contribution of each part to each metric |

**Phase 1 go/no-go rule** (fixed before any measurement):
- **GO** if fused genome generation at P = 4, C = 16 (about 1 bit per weight) is at least as fast as MLX's 4-bit quantized matrix multiply for the same matrix, at batch size 1, on the M4.
- **NO-GO** otherwise. Speed results are then reported as bytes moved, and the kernel stays a stated limitation until a faster version passes the same rule.
- The rule judges the kernel alone. The extra speed that H2 expects from routing is measured separately in Phases 3–4.

## 5. Baselines

| Baseline | Used for |
|---|---|
| Dense FP16 model; round-to-nearest at 4, 3 and 2 bits; BitNet-style ternary trained from scratch | Storage and speed |
| HashedNets-style random sharing; Basis Sharing / MoBE-style shared bases | Nearest weight-generation methods |
| A small Memory Layer (Berges et al. 2024); kNN-LM; Larimar-style one-shot memory; fine-tuning | Learning new facts |
| CNN or MLP of the same size; a standard spiking network | Vision |

## 6. Fairness rules

**Bit counting:** count everything stored:
- codes and scales
- learned library entries
- router
- memory keys, values and index
- embeddings and norms

Report every result both with and without embeddings.

**Equal conditions:** every compared run uses the same data, the same number of training steps and the same evaluation script.

**Seeds:** 3 per configuration. Report the mean and the spread.

**Baseline sanity checks:** each baseline must land in its published range before any comparison counts.

## 7. Risks

| Risk | Mitigation |
|---|---|
| The fused kernel can't beat reading compressed weights on the M4 | Phase 1 go/no-go. Speed claims would then rest on bytes moved, reported as a limitation. |
| Genome-form training reaches a worse loss at equal storage | This is itself a result for H1. Test a learnable library and different code sizes before concluding. |
| Small models (5–30M parameters) may not predict behaviour at large scale | State the limitation. Fit trends across 3–4 model sizes. |
| SSD latency makes silent-memory recall slow | Silent recall is meant for rare cues. Report its latency separately. |
| New papers make part of the work not new | Search again before writing results, and update the gap statement. |

## 8. Decisions

Settled on 6 December 2026, before Phase 1:

- **Framework: MLX.**
  - Custom kernels use `mx.fast.metal_kernel`, and their gradients use `mx.custom_function` with a custom VJP.
  - MLX's built-in 4-bit quantization (`mx.quantize`, `mx.quantized_matmul`) serves as the tuned int4 baseline on the M4.
  - PyTorch with `torch.mps.compile_shader` was the alternative. It was not chosen because its kernels need hand-written signatures and hand-wired gradients.
- **Design changes from the review: all accepted.** These are the six changes listed in Section 5 of the literature review.
- **Kernel go/no-go rule:** see Section 4.
