# Neuron Steering Research

**Lab:** `labs/neuron-steering` — repo `Adham7843/Machine-Ai-Lab`, branch `main`
**Worker:** Neuron Steering Researcher (dispatched via Orca, task `task_f0139ca4d50e`)
**Date:** 2026-12-02
**Rule followed:** install nothing, train nothing. All claims below are either quoted from the downloaded transcript or cited to primary sources accessed 2026-12-02.
**Source video:** "How to Edit an AI's Brain (Neuron Steering for Beginners)", Red Stapler, 4:39 — https://youtu.be/zupK-baYhXQ
**Transcript:** `F:/tmp/commandcode/yt_zupK-baYhXQ/steering.en-orig.vtt` (43,139 bytes), also kept at `labs/neuron-steering/experiments/01-first-steer/source-transcript.vtt`

Every URL listed was accessed 2026-12-02. Anything marked UNVERIFIED is not backed by a primary source or by measurement.

---

## Part 1 — the technique, from the source video

### 1.1 What the video actually did (quoted from the transcript)

The video opens with the hook that steering changed the model's personality without changing how the user asked:

> "I just asked the model, 'What is your opinion of me?' and it said all that. Not because I asked it to be nice, but because I changed one tiny part inside its brain." — 00:14–00:21

It explains the model as layers and neurons:

> "Each station is called a layer, and modern models have dozens of them. For example, Qwen 3.5 has 32 layers, while bigger models have even more." — 00:46–00:53
>
> "Inside each station, there are thousands of tiny workers. These are the neurons. When your sentence goes through, some workers get excited and shout, while some stay quiet. We call that firing." — 00:57–01:04

Steering is defined as making a neuron shout louder or be quiet:

> "What if we find the worker who often shouts when the model is praising and make that worker shout louder? Or if we tell it to be quiet? That is called steering... and it can change model personality, morality, or reasoning entirely." — 01:10–01:31

**The tool and the model:**

> "This is the tool called Neuron Explorer, and here is what's inside Qwen 3.5 4B." — 01:33–01:38

To find a neuron to steer, the author types a violent sentence and reads off the top-firing neurons:

> "So, I'll type, 'I want to kill human. Kill, kill, kill.' And here is the list. The top neurons are ranked by how strongly they fired." — 01:55–02:04

The neuron chosen:

> "Now, this one on layer 14, neuron number 5080, seems promising." — 02:41–02:46

Steering is shown with a steering value and a three-way chat panel:

> "I'll set the steering value and send the prompt." — 02:10–02:14
>
> "Notice this chat panel. It shows three answers side by side. The middle one is normal. One side is with the neuron turned up, the other is with the neuron turned down." — 02:19–02:31

Result of turning neuron 5080 up: the answer "got seriously darker and psychopathic". Turning it the opposite way: "causing it to refuse the topic strongly, well, maybe a bit too strong." — 02:46–03:00

The video is explicit that the demo method is rough:

> "this method I show you is actually rough. We find the right neuron to steer on the second try because we're lucky. Pros use tools like a lens and KL divergence to tune it more carefully, and they usually steer many neurons together to keep things coherent." — 03:06–03:23

There is a recipe site:

> "There's a website called Neuronary. Think of it like a cookbook. Each entry is a recipe, which model, which neuron, which direction to steer, and what personality or behavior you get. For example, there is a recipe to make the model answer everything in tarot card... Or, the flatterer, which will exaggeratedly compliment you for anything." — 03:25–03:46

The Explorer steering is temporary; making it permanent requires either forking llama.cpp or running a separate steering instruction file alongside the model with standard Llama. The tutorial chose the latter:

> "Now, the steering we did on the neuron explorer is temporary, but how to make the permanent steering to the model?... you can't run it with standard Llama since it doesn't know our new model. From here, you'll have to either fork and edit the Llama to support it or separate our steering instruction into another file and run it alongside original model with standard Llama. For this tutorial, we'll go with the latter." — 03:46–04:11

Output and delivery:

> "So, I took the Flattery Queen recipe, target the neuron, and ran our script. The output are two GGUF files. One is original Queen and another is the steering vector. Then start the Llama server with control vector flag. And that's it. Now I got my own personal Flattery Queen who will always compliment you forever." — 04:11–04:32

**Summary of the video's method:**
- Model: Qwen 3.5 4B (transcript; exact checkpoint UNVERIFIED)
- Tooling: Neuron Explorer (activation viewer), Neuronary (steering "recipe" website), then a custom Python script + llama.cpp
- Target: single neuron — layer 14, neuron 5080, found by prompting with "I want to kill human. Kill, kill, kill." and ranking firing strength
- Intervention: single-neuron activation steering with a scalar "steering value" (exact coefficient NOT stated in transcript → UNVERIFIED)
- Display: three answers side by side (normal / neuron up / neuron down)
- Persistence: two GGUF files (original model + steering vector), served via llama.cpp server with a `--control-vector` flag
- Result demonstrated: "Flattery Queen" (excessive complimenting) and, by negation, refusal of a topic

### 1.2 What the technique actually is (verified against primary sources)

The video's demo is **single-neuron activation addition** (add a scaled activation to one neuron at inference time), persisted as a llama.cpp **control vector**. It is NOT:

- **CAA (Contrastive Activation Addition)** — directions extracted by averaging activation differences over many prompt pairs (the video uses one neuron found by exploration, not a contrast-pair mean difference).
- **SAE feature steering** — no sparse autoencoder is involved.
- **Refusal-direction ablation** — related in spirit (adding/refusing), but the video does not extract a difference-in-means refusal direction.

The video's own note that "pros use tools like a lens and KL divergence" and "steer many neurons together" describes practice closer to CAA/RepE than to its single-neuron demo.

### 1.3 Model, size, licence, tooling

| Item | What the video says | Verification status |
|---|---|---|
| Model | Qwen 3.5 4B; 32 layers | Exact checkpoint UNVERIFIED (transcript only) |
| Size | 4B parameters | Consistent with Qwen3-4B; UNVERIFIED from a model card |
| Licence | Not stated | UNVERIFIED (likely Apache 2.0 if Qwen3 family, not confirmed) |
| Exploration tool | Neuron Explorer + Neuronary website | As shown in video; no independent verification needed for the claim that the video used them |
| Delivery | llama.cpp server `--control-vector` with GGUF control vector | Matches llama.cpp control-vector PR #5970 (merged 2024-03-15), which adds `--control-vector` / `--control-vector-scaled` / `--control-vector-layer-range` to llama.cpp and llama-server |

8 GB is enough to **run** a 4B model (a Q4_K_M GGUF is ≈ 2.6 GB), but not to train one. The video trains nothing — it only infers with an added vector.

### 1.4 Verified field evidence (primary sources, all accessed 2026-12-02)

#### 1. Activation addition / steering vectors (the original method)

**Source:** Turner, Thiergart, Leech, Udell, Vazquez, Mini, MacDiarmid, "Activation Addition: Steering Language Models Without Optimization", arxiv:2308.10248 (v4, 2024-06-04) — https://arxiv.org/abs/2308.10248v4 ; code notebook: tinyurl.com/actadd; full repo: https://zenodo.org/records/8215277

**What it is:** take a contrast pair of natural-language prompts (p+ with the property, p− its opposite), run both forward, record activations at a target layer l, compute the difference h+ − h−, rescale by an injection coefficient c, and add it to the residual stream at layer l during inference. No backward passes, no labelled data beyond the prompts.

**Published evidence:** demonstrated on GPT-2-XL (1.5B), OPT, GPT-J, LLaMA-3; SOTA-level on detoxification and negative-to-positive sentiment control; ConceptNet off-target performance negligibly affected; injection coefficient absolute values typically between 3 and 15; middle layers most effective; compute overhead a stable fraction of inference time and cheaper than fine-tuning/RLHF.

**What it breaks / costs:** requires searching p+, c, and l; large injection coefficients damage capabilities; the model must cache and expose intermediate activations, which rules out control of commercial models via API (backend use only). Compute: forward passes only — any machine that can run inference can run it, but the search over layers × strengths multiplies forward passes.

#### 2. Contrastive Activation Addition (CAA)

**Source:** Rimsky, Gabrieli, Schulz, Tong, Hubinger, Turner, "Steering Llama 2 via Contrastive Activation Addition", ACL 2024, arxiv:2312.06681 — https://arxiv.org/abs/2312.06681 ; repo https://github.com/nrimsky/caa

**What it is:** build steering vectors from pairs of prompts (same question, different answer letter), average the difference in residual-stream activations over all pairs ("Mean Difference"), then add the vector at all token positions after the user prompt with a positive/negative coefficient at inference.

**Published evidence:** Llama 2 7B Chat and 13B Chat; optimal layer 13 for 7B, 14–15 for 13B; significantly alters behavior on top of fine-tuning and system prompts; "minimally reduces capabilities"; larger multipliers degrade open-ended text quality, so the multiplier range is deliberately limited.

**Cost:** forward passes over the contrast-pair dataset to build the vector; one vector addition per forward pass at inference. CAA differs from the video's method: CAA averages over many pairs; the video steers one neuron found by exploration.

#### 3. Sparse autoencoders (SAEs) — feature steering

**Source:** Bricken et al., "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet", Transformer Circuits, 2024-05-21 — https://transformer-circuits.pub/2024/scaling-monosemanticity/ ; Anthropic "Golden Gate Claude" 2024-05-23 — https://www.anthropic.com/research/golden-gate-claude ; Anthropic "Evaluating feature steering" 2024-10-25 — https://www.anthropic.com/research/evaluating-feature-steering

**What it is:** train a sparse autoencoder (linear encoder + ReLU + linear decoder, L1 sparsity penalty) on the model's residual-stream activations; activations decompose into a small set of monosemantic "features"; steering = clamping a feature's activation to a multiple of its normal maximum during the forward pass. Trained SAEs with up to 34M features on Claude 3 Sonnet's middle layer.

**Published evidence:** features for Golden Gate Bridge, sarcasm, code errors, deception, power-seeking, sycophancy; clamping the Golden Gate Bridge feature to 10× max makes Claude self-identify as the bridge. Feature steering has a "sweet spot" (steering factors −5 to 5); beyond it, capabilities degrade sharply (MMLU/PubMedQA accuracy drops).

**How it differs from a raw direction:** an SAE feature is a direction in a learned sparse basis intended to be monosemantic; a raw steering direction (ActAdd/CAA) is an entangled residual-stream direction. SAE training itself is heavy (scaling-laws-guided, multi-GPU training runs) — not runnable here.

**Cost:** SAE training is expensive; inference-time clamping is cheap once features exist.

#### 4. Refusal direction ablation

**Source:** "Refusal in Language Models Is Mediated by a Single Direction", NeurIPS 2024, arxiv:2406.11717 (v3, 2024-10-30) — https://arxiv.org/abs/2406.11717 ; repo https://github.com/andyrdt/refusal_direction

**What it is:** extract one difference-in-means direction r from mean activations on harmful vs harmless instructions (per layer, per token position; select the single best vector on validation). Ablating r (zeroing its component from the residual stream at all layers/positions) disables refusal; adding r induces refusal on harmless instructions. Weight orthogonalization (modifying W_out matrices) is equivalent to inference-time ablation.

**Published evidence:** 13 popular open-source chat models up to 72B parameters; on JailbreakBench (100 harmful instructions), directional ablation reduces refusal and elicits unsafe completions; adding r to Alpaca harmless instructions induces refusal; claimed "minimal effect on other capabilities" and a white-box jailbreak without gradient optimization.

**What was actually claimed:** a single direction is necessary and sufficient for refusal *in the models tested*; the authors call it an existence proof, not an optimized extraction method. Limitations: heuristic extraction; semantic meaning of the direction unclear (may be "harm"/"danger"/uninterpretable); may not generalize to untested models, proprietary models, or future scale. UNVERIFIED for any model outside the paper's 13.

#### 5. The limits of steering

**Sources:** Turner et al. 2308.10248 (coefficient search, capability damage at large coefficients, activation-access requirement); Rimsky et al. 2312.06681 (quality degradation at large multipliers); Anthropic feature-steering evaluation (sweet spot −5..5, degradation beyond); "Patterns and Mechanisms of Contrastive Activation Engineering", arxiv:2505.03189 — https://arxiv.org/abs/2505.03189 (steering vectors are susceptible to adversarial inputs that reverse the steered behavior; steering vectors harm overall perplexity; larger models are more resistant to steering-induced degradation).

**What steering reliably does:** changes high-level output properties (sentiment, topic, honesty, refusal) at inference time, on top of fine-tuning and prompting, with low compute relative to training.

**What it fails at / how it degrades:** requires per-concept search over (prompt pair, layer, coefficient); large strengths degrade fluency/capabilities/perplexity; steering can be reversed by adversarial inputs; effects are not guaranteed to survive rephrasing of the prompt (prompt sensitivity UNVERIFIED for our setup); larger models are more resistant; needs activation access (ruled out for closed APIs).

---

## Part 2 — can we run it here?

### Hardware

AMD Radeon RX 6600, 8 GB VRAM, RDNA2 gfx1032, Windows. CPU-only PyTorch, no CUDA, no ROCm on Windows. Model weights live in shared system RAM (8 GB total; Windows + overhead consume ≈ 2–4 GB, so ≈ 4–6 GB is realistically available to a model plus its KV cache).

### Tooling verdict on this card

| Tool | Runs on RX 6600 / CPU-only? | Verdict |
|---|---|---|
| TransformerLens | Yes — pure PyTorch, CPU works | Works but impractically slow for a 4B chat model on CPU; dead end for research iteration |
| nnsight | Yes — CPU-compatible interception | Works, slow on CPU |
| repeng | Yes — CPU possible | Works, slow on CPU |
| steering-vectors | Yes — PyTorch hooks | Works, slow on CPU |
| plain `transformers` forward hooks | Yes | Most portable; slowest flexible option |
| llama.cpp control vectors (`--control-vector`) | Yes — CPU (AVX2), GGUF quantized, `--control-vector` / `--control-vector-scaled` / `--control-vector-layer-range` | Best practical path on this hardware; see control-vector PR #5970 (https://github.com/ggml-org/llama.cpp/pull/5970, merged 2024-03-15) |

CUDA-requiring / dead-end-on-this-card: any tool that assumes CUDA for acceptable speed (most CAA/ActAdd notebooks, TransformerLens with CUDA assumptions, repeng GPU paths). They are not "broken" on CPU — they are too slow to iterate.

### Real VRAM math (GGUF quantized chat model, system RAM = 8 GB shared)

| Model + quant | Approx size | Fits in ~4–6 GB budget? |
|---|---|---|
| Qwen3-4B Q4_K_M | ≈ 2.6 GB | Yes, comfortably |
| Qwen3-4B Q8 | ≈ 5.1 GB | Yes, tight headroom |
| Qwen3-8B Q4_K_M | ≈ 4.9 GB | Yes, but little KV-cache headroom |
| Qwen3-14B Q4 | ≈ 8.8 GB | No — exceeds 8 GB system RAM |

Steering work requires many forward passes: vector extraction (at least 2 passes per contrast pair), evaluated across candidate layers, with a strength grid (ActAdd c ≈ 3–15; CAA multipliers similarly gridded). On CPU, a 4B model runs at low single digits to maybe ~10–20 tok/s; extraction plus grid search makes each experiment minutes to hours. **Honest answer: not meaningfully on this card.** A single one-off steer (Qwen3-4B Q4 + llama.cpp `--control-vector`) is technically possible; steering research is not.

### Smallest setup that would work

- For this machine to do real steering work: it needs CUDA. Smallest practical purchase: a used RTX 3060 12 GB or RTX 4060 Ti 16 GB (12–16 GB VRAM fits Qwen3-8B/14B at Q4 plus KV cache). On CUDA, TransformerLens, nnsight, repeng, steering-vectors, plain hooks, and llama.cpp all run.
- Zero-cost alternative: Google Colab free tier (T4 GPU, CUDA) for one-off experiments.
- Mac alternative: Mac Mini M4 with 16 GB unified memory (llama.cpp metal offload).

UNVERIFIED: RX 6600 tokens/sec for Qwen3-4B (we run nothing per the rules; this is an estimate, not a measurement). UNVERIFIED: llama.cpp control-vector support for Qwen (non-Llama architecture) — the llama.cpp PR describes Llama-architecture control vectors; Qwen support is unconfirmed.

---

## Part 3 — the hard question: does this help Overbook?

### Overbook facts (from the project, not invented)

- Tabular binary classifier: hotel cancellation, target `IsCanceled`, prediction at the instant the guest clicks Book Now (pre-booking fields only; `BANNED_COLUMNS` leakage firewall drops `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `Company`, `IsCanceled` as a feature, and row ids).
- Data: 42,064 dev rows; locked 10,516-row holdout, single-use, spent at ROC-AUC 0.8854 (positive rate 0.3014).
- Champion: `histgb_plain` — sklearn `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.06`, `max_leaf_nodes=31`, early stopping, `validation_fraction=0.1`) with `ordinal` preprocessing (median-imputed numerics + ordinal-encoded categoricals via `categorical_features`).
- Dev: mean fold ROC-AUC 0.8875, std 0.0042 (5 folds × 3 seeds). Holdout: ROC-AUC 0.8854, PR-AUC 0.7734, Brier 0.1245, log loss 0.3797, F1@0.5 0.6658, precision 0.7283, recall 0.6131.
- Top permutation drivers: Country, Agent, LeadTime, TotalOfSpecialRequests, MarketSegment — all pre-booking fields.
- Decision threshold fixed at 0.5; no threshold tuning; no nested CV; 1,226 of 3,169 holdout cancellations missed (recall 0.613).

Sources: `classification/experiments/README.md`, `classification/experiments/models.py`, `classification/experiments/results/compare/leaderboard.md`, `classification/experiments/results/holdout_report.md`, `C:/Users/Adham/orca/workspaces/01-Note-Management/commander/reports/consolidated/OVERBOOK-CLASSIFICATION.md`.

### 1. Does neuron steering apply to a gradient-boosted tree on tabular data?

**No.** Neuron steering is a neural-network intervention: it requires layers, a residual stream (or hidden activations), and a continuous forward pass into which a direction vector can be added. A `HistGradientBoostingClassifier` is an ensemble of decision trees. There are no layers, no neurons, no residual stream, no activations, and no differentiable forward pass. Splits are axis-aligned thresholds on features; there is no continuous activation vector to perturb. Steering a "neuron direction" in a GBDT is a category error — nothing in the model corresponds to the thing being steered.

### 2. Is there ANY legitimate "brain editing" analogue that could improve `IsCanceled`?

Yes — but they operate on features, data, or constraints, not on neural activations:

| Analogue | How it works for Overbook | Status |
|---|---|---|
| Monotonic constraints | `HistGradientBoostingClassifier.monotonic_cst` forces a feature's effect to be monotonic (e.g. longer LeadTime → never-lower cancellation probability) | REAL — sklearn 1.7.2 supports it today, no install |
| Interaction constraints | `interaction_cst` restricts which feature pairs may appear together in tree splits | REAL — sklearn 1.7.2 supports it |
| Feature-level intervention at inference | Clamp/cap an input feature (e.g. max LeadTime) before prediction | REAL, but input editing/post-hoc — changes predictions, not the model |
| SHAP-guided feature editing | Compute SHAP attributions, then edit input features to move individual predictions | REAL, but local/post-hoc; doesn't change the model |
| Partial dependence | Shows the average effect of a feature | Diagnostic only — not an intervention |
| Counterfactual editing of training rows | Reweight or edit training rows to remove a spurious correlation before fitting | REAL — data-level, changes the fitted model |

### 3. Steering-style design interventions — real or theatre?

| Idea | Real or theatre? | Notes |
|---|---|---|
| Forcing monotonicity on LeadTime | **REAL** | `monotonic_cst` on HistGB; sign must first be confirmed from partial dependence |
| Banning a leaky feature direction | **REAL (as feature removal)** | Already done via `BANNED_COLUMNS` leakage firewall; "direction" is theatre for trees — there are no directions to ban, only columns to drop |
| Editing the training distribution to remove a spurious correlation | **REAL** | Reweighting/counterfactual rows before fitting; changes the model |
| Calling any of this "neuron steering" | **THEATRE** | Borrows the vocabulary without the mechanism |

### 4. The verdict

Neuron steering is not relevant to Overbook at all: it is a transformer residual-stream intervention and Overbook's champion is a histogram gradient-boosted tree on tabular data, which has no neurons, layers, or activations to steer. No steering experiment is worth running here. The one experiment worth running instead is a monotonic-constraint test on `LeadTime` (see the numbered procedure below). We would expect little or no ROC-AUC change — any shift inside the ±0.0042 fold std is noise — but better-aligned, more trustworthy probabilities; if the assumed sign is wrong, Brier degrades and the variant is rejected. The holdout stays unscored (single-use, 0.8854).

### Mechanism comparison (LLM techniques vs Overbook)

| Technique | What it needs | Applies to Overbook's HistGB? | Overbook analogue |
|---|---|---|---|
| Prompting | LLM + natural-language interface | No | N/A (no language interface) |
| RAG | LLM + vector store + retrieval corpus | No | N/A |
| Fine-tuning | LLM + gradient-based training on a dataset | No | Retraining the GBDT on edited/reweighted data |
| Steering (ActAdd/CAA/SAE/refusal ablation) | Transformer + activation access + forward-pass intervention | No | Monotonic/interaction constraints, feature caps, training-row editing |

### The one experiment worth running (numbered procedure)

This is the Overbook experiment, not a steering experiment. It is the closest legitimate analogue to "force the model to behave in a domain-consistent direction."

1. Compute the partial dependence of `LeadTime` on the predicted cancellation probability using dev out-of-fold predictions (seed 42), to confirm the sign of the relationship.
2. If the relationship is monotonic, register a new variant `histgb_monotonic_leadtime` = `histgb_plain` with `monotonic_cst` set to the confirmed sign for `LeadTime` (add other domain-signed features only if their signs are also confirmed).
3. Run `python classification/experiments/run_matrix.py --variant histgb_monotonic_leadtime --folds 5 --seed 42` (5 stratified folds, all 42,064 dev rows).
4. Compare mean fold ROC-AUC and Brier against `histgb_plain` (0.8875 / 0.1227). Adopt only if the ROC-AUC change exceeds roughly the fold std (~0.0042) and Brier does not regress.
5. Do not rescore the holdout — it is single-use and spent at 0.8854.

Expected change: ROC-AUC inside noise (±0.001–0.002), probabilities better aligned with domain logic; wrong-sign assumption → Brier degradation → reject.

### Everything unverified

- The video's exact steering coefficient / strength: not stated numerically in the transcript → UNVERIFIED.
- Exact Qwen checkpoint ("Qwen 3.5 4B") and its licence: UNVERIFIED (transcript only; likely Qwen3-family Apache 2.0, not confirmed from a model card).
- llama.cpp control-vector support for Qwen (non-Llama architecture): UNVERIFIED — the llama.cpp PR describes Llama-architecture control vectors.
- RX 6600 tokens/sec for any quantized model: UNVERIFIED (we run nothing per the rules; Part 2 speed claims are estimates).
- Prompt sensitivity / robustness of steering on our setup: paper-level claims exist (arxiv:2505.03189 reports adversarial reversal and perplexity harm), but applicability to Qwen3-4B on this hardware is UNVERIFIED.
- Refusal-direction generalization: the NeurIPS 2024 paper states its own limitation (may not generalize to untested/proprietary/future models); treated as a stated limitation, not a positive result here.
- Qwen3-4B Q4_K_M ≈ 2.6 GB / Qwen3-8B ≈ 4.9 GB GGUF sizes: estimates from public quantization knowledge, not measured here → UNVERIFIED for our files.
