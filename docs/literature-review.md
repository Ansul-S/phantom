# Literature review: brain-inspired storage and computation for efficient models

**Status:** Phase 0, reviewed 4 December 2026.

**Method:**
- About 45 web searches, using standard search for known papers and extended search for 2025–2026 work.
- Most entries rest on abstracts, proceedings pages and summaries. The full text was read only for Izhikevich (2004).
- Results are the authors' own claims unless marked otherwise.
- "Not found" means not found in these searches. It does not prove that no such work exists.

---

## 1. Ideas set aside before the review

| Idea | Why it was set aside |
|---|---|
| Storing model weights in "deleted" disk space | Deleted space is still part of the same physical disk, so it adds no capacity. The file system may overwrite it at any time, and SSD TRIM erases it within minutes. |
| DNA as a storage medium for weights | Density is not the bottleneck. DNA Fountain stored 215 PB per gram at about 1.6 bits per nucleotide, against a ceiling of about 1.83 ([Erlich & Zielinski, *Science* 2017](https://www.engineering.columbia.edu/speck-dna-contains-movie-computer-virus-and-amazon-gift-card)). Reading the data back requires sequencing, which takes hours. A model must read every active weight for every token. |

**What the project keeps from these ideas:**
- **From DNA:** the principle that *the genome is a recipe, not a copy*.
- **From deleted data:** the principle that *a memory can be stored but not retrievable*, following the engram findings in Section 2D.

---

## 2. Findings by area

### 2A. Genome: compact recipes that generate weights

| Work | What it does | Scale tested | Reported result | Limitation or open question |
|---|---|---|---|---|
| [HashedNets](https://arxiv.org/abs/1504.04788) (ICML 2015) | A fixed hash groups weights into buckets that share one trained value. | Small networks | Large storage savings. Best results when the network is inflated 8–16×. | Showed early that "more expressed weights from fewer stored values" works, but only at small scale. |
| [HyperNetworks](https://arxiv.org/abs/1609.09106) (ICLR 2017) | A small network generates the weights of a larger one ("relaxed weight sharing"). | LSTMs, CNNs | Strong sequence-modelling results with fewer learnable parameters. | Not aimed at inference speed. |
| [HyperNEAT](https://www.wikipedia.com/wiki/HyperNEAT) (*Artificial Life* 2009) | CPPNs map neuron coordinates to connection weights, a development-like indirect encoding. | Evolved networks with up to 8M connections | Symmetric and repeating wiring patterns. A network can be regenerated at any resolution. | Relies on evolution and geometric tasks. Trained LM weights may lack spatial regularity. |
| [Zador 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6704116) (*Nature Communications*) | Perspective introducing the "genomic bottleneck": wiring is too complex to list in the genome, so it must be compressed. | — | Conceptual | Motivates the project's genome component. |
| [Shuvaev, Lachi, Koulakov & Zador](https://pmc.ncbi.nlm.nih.gov/articles/PMC11420173/) (*PNAS* 2024) | A "genomic network" generates the weights of the main network. | Supervised and RL benchmarks, small networks | Several orders of magnitude of compression. The bottleneck acts as a regularizer and improves transfer on complex tasks. | Not tested on transformers or language models. The authors suggest unfolding models layer by layer on phones, but did not test it. |
| [PRANC](https://arxiv.org/abs/2206.08464) (ICCV 2023) | Weights = learned mix of frozen random networks generated from one seed. | Image classification (e.g. ResNet20) | About 100× fewer learned parameters | Vision only. No language model pretraining. |
| [NOLA](https://arxiv.org/abs/2310.02556) (ICLR 2024) | LoRA matrices built from seeded random bases with learned coefficients. | LLaMA-2 70B, fine-tuning only | About 20× more compact than the most compressed LoRA | Fine-tuning only, not the base model. |
| [SeedLM](https://arxiv.org/abs/2410.10714) (Apple & Meta, ICLR 2025) | Each weight block is stored as a pseudo-random generator seed plus a few coefficients, and regenerated during inference. | Llama 2/3 up to 70B | 4 bits per weight, data-free, 97.9% of zero-shot accuracy on Llama 3 70B. Approaches 4× speed-up on FPGA. | Compression after training. Around 3–4 bits per weight. Speed shown on FPGA, not consumer GPUs. |
| [Hyper-Compression](https://arxiv.org/abs/2409.00592) (arXiv 2024–2026) | An ergodic "hyperfunction" regenerates a weight vector from one number. | UNet, later LLaMA and Qwen | Up to 7.87× smaller UNet within 1% performance drop | The authors say the mechanism is not understood. |
| [Infinite-Parameter LLMs](https://huggingface.co/papers/2609.18842) (arXiv, Sep 2026) | A hypernetwork turns live data into low-rank updates of the feed-forward weights. | LLM adaptation | Data-to-weights beats prompting on long, noisy tasks (secondary summary) | Aimed at adaptation, not compression. Notes that generating weights per token **adds** memory traffic unless the generator is small. |

### 2B. Splicing: shared pieces reused across layers and experts

| Work | What it does | Reported result | Limitation |
|---|---|---|---|
| [AQLM](https://arxiv.org/abs/2401.06118) (2024) | Additive multi-codebook quantization, after training. | Pareto-optimal below 3 bits. Llama 2 7B reaches perplexity 6.93 at 2 bits. | Compresses an existing model. Codebooks are per layer. |
| [QTIP](https://arxiv.org/abs/2406.11235) (NeurIPS 2024) | Trellis-coded quantization with *computed* codes, so no codebook is stored. | About 2–4 instructions per weight to decode. 2-bit models scale better than "optimal" 4-bit ones. | Compresses after training. Shows that cheap on-chip weight generation is practical. |
| [Basis Sharing](https://arxiv.org/abs/2410.03765) (ICLR 2025) | Layers share basis vectors and keep their own coefficients. | Up to 25% lower perplexity than SVD-LLM at equal compression | Compresses after training. Sharing O and down projections increases error. Does not reduce compute. |
| [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) (ICLR 2025) | One shared block is looped, with a small LoRA per layer. | Recursive Gemma 1B beats TinyLlama 1.1B and Pythia 1B | Initialised from a pretrained model. |
| [MoBE](https://arxiv.org/abs/2508.05257) (ICLR 2026) | Each expert = expert-specific matrix × combination of basis matrices shared within a layer. | 24–30% fewer parameters on Qwen3-235B, DeepSeek-V3 and Kimi-K2, with 1–2% accuracy drop | Compresses after training. Sharing is within a layer only. The number of active parameters can go up. |

### 2C. Expression: computing only what the input needs

| Work | What it does | Reported result |
|---|---|---|
| [Deja Vu](https://arxiv.org/abs/2310.17157) (ICML 2023) | Predicts which heads and neurons each input needs ("contextual sparsity"). | Up to 85% sparsity. More than 2× faster than FasterTransformer on OPT-175B, with no quality loss. |
| [PowerInfer](https://arxiv.org/abs/2312.12456) (SOSP 2024) | Frequently used "hot" neurons stay on the GPU; "cold" ones run on the CPU. | Up to 11.69× faster than llama.cpp |
| [LLM in a Flash](https://arxiv.org/abs/2312.11514) (Apple, 2023) | Weights stay in flash. Only the needed rows are loaded, and recently used neurons are reused ("windowing"). | Runs models up to 2× the size of DRAM. 4–5× faster on CPU and 20–25× faster on GPU than naive loading. |
| [Mixture of a Million Experts (PEER)](https://arxiv.org/abs/2407.04153) (2024) | More than a million single-neuron experts, chosen by product-key retrieval. | Better compute–performance trade-off than dense and coarse MoE models |

### 2D. Hippocampus, memory and sleep

| Work | What it does | Relevance |
|---|---|---|
| [Complementary Learning Systems](https://pubmed.ncbi.nlm.nih.gov/7624455/) (McClelland et al., 1995) | The hippocampus learns fast and replays memories into the slow-learning neocortex. Fast learning in one overlapping network causes catastrophic interference. | Theory behind the cortex + hippocampus split |
| [Ryan et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5583719) (*Science* 2015) | Memories "lost" to amnesia were recovered by optogenetic activation of engram cells. "Amnesia is a problem of retrieval impairment." | Basis for "silent memories" |
| [Tolman-Eichenbaum Machine](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106) (*Cell* 2020) | The entorhinal cortex supplies a structural basis that the hippocampus binds to sensory input. | Model for separating structure from content |
| [Modern Hopfield networks](https://arxiv.org/abs/2008.02217) (ICLR 2021) | Attention is the update rule of a continuous Hopfield network. Capacity is exponential, and recall takes one step. | Mechanism for recalling a pattern from a partial cue |
| [kNN-LM](https://arxiv.org/abs/1911.00172) (ICLR 2020) | Mixes a language model's predictions with nearest-neighbour lookup over stored contexts. | Reaches perplexity 15.79 on WikiText-103. Baseline for an external memory. |
| [Larimar](https://arxiv.org/abs/2403.11901) (ICML 2024) | Episodic memory for LLMs, framed as CLS. Edits knowledge in one shot and can forget selectively. | Closest LLM version of a fast hippocampus |
| [HippoRAG](https://arxiv.org/abs/2405.14831) (NeurIPS 2024) | Retrieval modelled on hippocampal indexing theory, using a knowledge graph and Personalized PageRank. | Up to 20% better on multi-hop QA. Retrieval only. |
| [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) (Meta, ICML 2025) | Trainable sparse key–value layer with millions of entries; only the top-k entries are read. | Beats dense models with more than 2× the compute. All entries are held in fast memory. |
| [HiCL](https://arxiv.org/abs/2508.16651) (AAAI 2026) | Dentate-gyrus-style top-k sparse codes (about 5%) route inputs to experts. Includes a CA3-like memory and replay. | Close to the cortex + hippocampus combination, but tested on vision continual learning only, without generated weights. |
| [CLS for continual episodic memory in LLMs](https://sciety.org/articles/activity/10.64898/2026.08.24.746712) (bioRxiv / eLife 2026) | Gated per-episode LoRA traces with cue-based retrieval, consolidated into the weights later. | Reviewers note that consolidation replays stored passages rather than the memory itself. |
| [Language Models Need Sleep](https://arxiv.org/abs/2606.03979) (Behrouz, Hashemi & Mirrokni, 2026) | A sleep phase distils short-term memory into long-term parameters. | Sleep consolidation for LMs already exists. (A different paper with the same title, [arXiv 2605.26099](https://arxiv.org/abs/2605.26099), studies recurrence.) |
| [Human-Inspired Memory Architecture for LLM Agents](https://arxiv.org/abs/2605.08538) (Microsoft, 2026) | Sleep consolidation, interference-based forgetting, engram maturation, reconsolidation and multi-cue retrieval. | Memory tiers exist **at the agent level**, as stored text, not inside the model. |

### 2E. Neurons, spikes, timing and local learning

| Work | Finding | Consequence for the project |
|---|---|---|
| [Izhikevich](https://pubmed.ncbi.nlm.nih.gov/15484883/) (*IEEE TNN* 2004; full text checked) | Cost to simulate 1 ms of one neuron: integrate-and-fire takes 4 operations plus a threshold check; the Izhikevich model takes 13; Hodgkin–Huxley takes **1,200** (120 per 0.1 ms step). | Detailed neurons are far too costly for a speed goal. |
| [Surrogate gradients](https://arxiv.org/abs/1901.09948) (Neftci, Mostafa & Zenke 2019) | Spiking networks can be trained with gradient descent by replacing the spike's derivative with a smooth surrogate. | Training method if spikes are tested |
| [Spikformer](https://arxiv.org/abs/2209.15425) (ICLR 2023) | Spiking self-attention | Strong spiking result on vision |
| [SpikeGPT](https://arxiv.org/abs/2302.13939) (ICLR 2025) | Spiking language models with 46M and 216M parameters | About 5× less energy, but **only on neuromorphic hardware** |
| [Spiking LM scaling laws](https://arxiv.org/abs/2610.15146) (NeurIPS 2026) | At equal compute, binary spikes cost about 0.3 nats of loss. Spiking does not change the trade-off between parameters and data. | On a GPU or the M4, spikes cost accuracy and give no speed gain. |
| [Loihi](https://scispace.com/papers/loihi-a-neuromorphic-manycore-processor-with-on-chip-n8y7er80xi) (*IEEE Micro* 2018) | Neuromorphic chip with on-chip learning | The energy benefit of spikes needs this kind of hardware. |
| [Learnable delays](https://arxiv.org/abs/2306.17670) (ICLR 2024) | Learning each synapse's delay improves spiking networks on speech benchmarks. | The myelin lesson. Benefit shown only for spiking speech tasks. |
| [e-prop](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848) (*Nature Communications* 2020) | Local eligibility traces plus a top-down learning signal | Learns more slowly than backpropagation through time and only approaches its accuracy. |
| [Forward-Forward](https://arxiv.org/abs/2212.13345) (Hinton 2022) | Two forward passes replace backpropagation. | Slower and generalizes worse on some toy problems |

### 2F. Limits

| Work | Finding |
|---|---|
| [Physics of LMs 3.3](https://arxiv.org/abs/2404.05405) (ICLR 2025) | Models store about **2 bits of knowledge per parameter**, unchanged by int8 quantization. This needs about 1,000 exposures per fact. int4 quantization cuts capacity by more than 2×. |
| [BitNet b1.58](https://arxiv.org/abs/2402.17764) (2024) | Ternary weights {−1, 0, 1}, trained from scratch, match FP16 from 3B parameters upwards. At 700M there is still a small gap (average 44.3 vs 45.5). |
| [Scaling Laws for Precision](https://arxiv.org/abs/2411.04330) (ICLR 2025) | Training at low precision lowers the effective parameter count. Quantizing after training hurts more as the model sees more training tokens. |

---

## 3. Corrections to the starting assumptions

1. **SeedLM** comes from Apple *and Meta*. It is a compression method applied after training, needs no data and works at about 4 bits per weight.
2. **"2 bits per parameter" is knowledge capacity, not a storage floor.** The actual limit is that stored bits must be at least the knowledge bits. A model at full capacity cannot be stored below about 2 bits per parameter without losing knowledge. Models below capacity can go lower. So the right measure for this project is **knowledge per stored bit**.
3. **Generating weights does not save memory traffic automatically.** If generated weights are written back to main memory and read again, traffic goes up (see Infinite-Parameter LLMs). Weights must be generated inside the compute kernel and used straight away, as SeedLM and QTIP do.
4. **"Small genome, big brain" is not new in principle.** HashedNets showed it in 2015 on small networks. The open question is whether it holds for modern language models, combined with routing and timed on real hardware.
5. **A hippocampus-style memory for LLMs is an active field** (Larimar, HippoRAG, Memory Layers, the 2026 CLS and sleep papers). That component alone is not new.
6. **Spikes do not suit the speed goal on standard hardware.** They cost about 0.3 nats at equal compute, and their energy gains depend on neuromorphic chips.
7. **Not re-checked in this round:** ALBERT, Universal Transformer, QuIP#, VPTQ, Switch Transformer and Church et al. (2012). They are standard references, cited from prior knowledge.

---

## 4. Gap statement

The searches found strong work on each component separately. Three things were **not found**:

1. **A language model trained from scratch in genome form.**
   - Every layer and every expert is generated from one shared, seeded library plus low-bit codes (genome + splicing).
   - Only the experts chosen by the router are generated for each token (expression).
   - Speed is measured on consumer hardware.
   - *Closest work:* HashedNets (small networks, 2015); PRANC and NOLA (vision, fine-tuning); SeedLM, QTIP, MoBE and Basis Sharing (all compress models that already exist). A targeted search for random-basis transformer pretraining in 2025–2026 found nothing.
2. **A learned memory layer inside the model, split into tiers.**
   - Active entries live in RAM. "Silent" entries live on the SSD and come back when a strong cue matches them.
   - *Closest work:* Memory Layers at Scale (keeps every entry in fast memory); LLM in a Flash and Endor (put weights on flash, not memory entries); KV-cache offloading to SSD; agent memory tiers (Microsoft 2026, MemGPT-style), which store text outside the model. A targeted search for offloading memory layers found nothing.
3. **Knowledge per stored bit**, measured with the Allen-Zhu & Li method, comparing models born in compressed form with standard and quantized models.

**Candidate contribution:** items 1–3 combined in one system, with measured speed, learning and energy on an Apple M4. Each item alone is a modest step. The novelty claim rests on the combination and on the measurements, and must be checked again before results are written up.

---

## 5. Design changes from the review

| Change | Reason |
|---|---|
| Spikes removed from the core system; kept as one comparison on vision | Accuracy cost on standard hardware; energy gain needs neuromorphic chips (2E) |
| Local learning and learnable delays postponed | Slower than backpropagation, or benefit shown only on spiking speech tasks (2E) |
| Development network (CPPN-style) kept as a comparison only | Evidence comes from evolved and small networks (2A) |
| Weight generation must be fused into the compute kernel | Otherwise memory traffic goes up (correction 3) |
| New baselines: HashedNets-style sharing, Basis Sharing / MoBE-style shared bases, a small Memory Layer, kNN-LM, Larimar-style one-shot memory, BitNet-style ternary | These are the nearest existing methods. |
| New measurement: knowledge per stored bit, using synthetic biographies (Allen-Zhu & Li setup) | Tests the central "genome" claim directly (correction 2) |
