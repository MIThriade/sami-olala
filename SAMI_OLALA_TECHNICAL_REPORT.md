# SAMI-Olala: Geodesic Norm Preservation, Entropy-Adaptive MoE Routing, and Asymmetric Quantization for Hybrid Mamba-3 / Differential-TPA Models

**Author:** Valentin Spiridon (`contact@tsvconsulting.online`)  
**Affiliation:** TSV Consulting SRL, Timișoara, Romania · ORCID: [0009-0000-2336-8527](https://orcid.org/0009-0000-2336-8527)  
**Date:** December 2026  
**Artifact:** `Olala-v1.0-mini-7A1B-SAMI-v2.1-AsymQ.gguf` (`6,743.01 MiB`, `8.349 BPW`, `989` tensors)  
**Model Repository:** [huggingface.co/MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ](https://huggingface.co/MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ)  
**Code & Documentation:** [github.com/MIThriade/sami-olala](https://github.com/MIThriade/sami-olala)

---

## Abstract

We present a methodology and empirical evaluation for adapting **Olala-v1.0-mini-7A1B** (`6.77B` total parameters, `~1B` active per token across `29` Mamba-3 MIMO state-space layers, `7` Differential-TPA attention layers, and `256` routed MoE experts with `OlalaGeodesicNorm` hyperspherical residual normalization) into a deterministic, CPU-executable (`0 MiB` GPU VRAM) structured-reasoning and tool-calling model.

We identify and analyze a geometric failure mode specific to hyperspherical residual architectures: naive rank-1 orthogonal projection without Frobenius norm restoration reduces the perpendicular update magnitude $\|g_\perp\|_2$, causing under-rotation on $\mathbb{S}^{d-1}$ and inducing cross-lingual drift (e.g., Romanian generation collapsing into Slovak, Spanish, or Hungarian). To resolve this, we formulate a **Magnitude-Preserving Orthogonal Adaptation (MPOA)** and **Orthogonal Procrustes** stabilization pipeline paired with **Entropy-Adaptive Top-$K$** routing ($K \in \{6, 8, 10, 12\}$, `avg_active_k = 7.3519`), `float32` Mamba-3 recurrent state preservation (`116/116` state tensors), **KL-Guarded DoRA** (`r=16, \alpha=32`), **Direct Preference Optimization (DPO)**, and a three-tier **Upward Asymmetric Quantization (`UpwardAsymQ`)** scheme (`8.349 BPW`).

Across a 24-prompt multi-domain evaluation suite (`ro`, `math`, `code_sec`, `router`, `tool_call`), the resulting `v2.1-DPO-UpwardAsymQ` model improves task pass rate from **`12/24` (baseline RL)** to **`21/24` (`+75%` relative)**, eliminates token-budget overflows (**`10/24 → 0/24`**), and reduces mean generation length by **`-73.1%`** (`795.9 → 214.3` tokens/prompt). We also document a silent tokenization truncation bug discovered during ablation isolation (`1,184–1,287` tokens consumed by tool schemas prior to the assistant turn) and provide a transparent error analysis of the remaining `3/24` failure cases.

---

## 1. Introduction & Architectural Context

Hybrid State-Space / Attention Mixture-of-Experts (MoE) models offer favorable asymptotic scaling for long-context local inference, particularly on CPU-resident or memory-constrained deployments where KV-cache growth in pure Transformer architectures becomes prohibitive. The base architecture examined in this study, **Olala-v1.0-mini-7A1B** (`OVHai-LLM`), exhibits the following structural properties:

| Component | Specification | Functional Role |
| :--- | :--- | :--- |
| **Total Parameters / Tensors** | `6,773,124,360` parameters (`945` `safetensors` tensors) | Sparse MoE (`~1B` active parameters at `Top-6`) |
| **Layer Topology (`36` layers)** | `29` Mamba-3 MIMO (`M`) + `7` Diff-TPA (`V`) | Pattern `MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM` |
| **Granular MoE Routing** | `256` routed experts (`Top-6`, `scale = 2.45`) + `1` shared expert | `80.88%` of parameters reside in routed experts |
| **Residual Normalization** | `OlalaGeodesicNorm` (`216` geodesic parameters) | Parallel transport & rotation on hypersphere $\mathbb{S}^{1535}$ |
| **Vocabulary & Channels** | `151,936` tokens (`38` languages); `analysis`, `final`, `tools` | Native separation of reasoning, response, and tool XML |

Three operational challenges—explicitly acknowledged in OVHcloud's official model card (`OVHaiLLM/Olala-v1.0-mini-7A1B`) and confirmed by independent community audits (`maurienne-ai/Olala-v1.0-mini-7A1B-Opinel-N4`)—motivate this work:

| Upstream Defect (OVHcloud Official Card & Community Audit) | `SAMI-Olala v2.1` Remediation | Verified Result |
| :--- | :--- | :--- |
| **Reasoning Overflows & Mamba-3 Repetition Loops:** `11.8%` (SFT) / `15.0%` (RL) official overflow (`23%–67%` MGSM loops in `maurienne-ai`); `bf16` Mamba state instability | `116/116` Mamba-3 state tensors verified in `float32` + `KL-Guarded DoRA` + `DPO v2.1` (`max_seq_len=1664`) | Overflows **`10/24 → 0/24`** (`-73.1%` mean tokens: `795.9 → 214.3`) |
| **Quantization `NaN` Instability:** *"Generic quantization recipes produce NaN on realistic inputs"* | Avoided `Q4_K_M`; three-tier **`UpwardAsymQ`** (`207 BF16 + 614 F32 + 96 Q8_0 + 72 Q6_K`, `8.349 BPW`) | **`0` NaN/Inf**, **`0`** tier violations (`989/989` tensors) |
| **Benign Over-Refusal & Geodesic Sensitivity:** `10.7%` benign refusal reported by OVH (`45.8% EN` / `80.4% OR-Bench-hard` in `maurienne-ai`); naive rank-1 projection causes RO → SK/ES/HU drift under `OlalaGeodesicNorm` | Protected subspace biprojection ($Q_l$) + Frobenius norm restoration + Orthogonal Procrustes | `code_sec` **`2/6 → 6/6`**, **`0`** cross-lingual RO drift |
| **Weak Math & Non-Major EU Languages:** Official card identifies math as weakest area and non-major EU languages as underperforming | Formula-first `v2.1` SFT + DPO (`pref_acc: 0.65 → 0.75`) with intact `151,936`-token vocabulary | `math` **`2/6 → 5/6`**, `ro` **`3/6 → 5/6`** |

---

## 2. Methodology

*Note: In accordance with responsible disclosure practices, internal contrastive probe datasets, weight-editing scripts, and layer-specific intervention coordinates remain proprietary to TSV Consulting SRL. This section formalizes the mathematical principles and architectural pipeline.*

### 2.1 Differential Tensor Audit (`RL - SFT`)

To isolate post-training behavioral drift from core pre-trained and supervised capabilities, we compute the layer-wise Frobenius difference $\Delta W_{\text{RL}} = W_{\text{RL}} - W_{\text{SFT}}$ under strict read-only inspection of source checkpoints:
* Global relative drift: $\|\Delta W_{\text{RL}}\|_F = 2.3489$ (`0.021933%` relative to $W_{\text{SFT}}$).
* `166 / 945` tensors exhibited exact `0.0000%` drift, revealing a frozen subset of routed experts across early-middle layers that provides an unperturbed parameter subspace for downstream adapter training.

### 2.2 Hyperspherical Norm Preservation & Orthogonal Procrustes Stabilization

In `OlalaGeodesicNorm`, each residual update is projected onto the tangent space of $\mathbb{S}^{d-1}$ ($d = 1536$) and applied as a rotation of angle $\theta \propto \|g_\perp\|_2 / \|x\|_2$. Empirically, we observed that standard rank-1 orthogonal projection without norm compensation shrinks $\|g_\perp\|_2$, inducing under-rotation and cross-lingual confusion (Romanian prompts drifting into Slovak, Spanish, or Hungarian inside the `analysis` channel).

To preserve both multilingual identity and hyperspherical step size, any linear subspace projection on matrix $W \in \mathbb{R}^{m \times n}$ is constrained by two invariants:

1. **Protected Subspace Biprojection ($Q_l$):** Given an orthonormal basis $Q_l \in \mathbb{R}^{d \times k}$ ($k = 8$, extracted via `float64` SVD over parallel multilingual and syntactic probes), any update direction $\vec{r}_l$ is orthogonalized against $Q_l$:
   $$\vec{r}_{l,\perp} = \frac{(I - Q_l Q_l^\top)\,\vec{r}_l}{\|(I - Q_l Q_l^\top)\,\vec{r}_l\|_2}$$
2. **Magnitude-Preserving Frobenius Restoration:** After applying projection $\Pi$, the weight matrix is rescaled to conserve its original Frobenius norm:
   $$W' = \Pi(W) \cdot \frac{\|W\|_F}{\|\Pi(W)\|_F}$$
3. **Constrained Orthogonal Procrustes Alignment:** On neutral multi-domain calibration activations ($H_{\text{orig}, l}, H_{\text{op}, l}$), we compute $M_l = H_{\text{orig}, l}^\top H_{\text{op}, l} = U \Sigma V^\top$ in `float64` and apply $R_l = U V^\top \in \mathcal{SO}(d)$ to preserve covariance manifold geometry without volume distortion (`17/17` target layers accepted, `0` NaN/Inf, `0` Mamba-3 state-space loops).

### 2.3 Entropy-Adaptive Top-$K$ Routing & `float32` Mamba-3 State

To dynamically allocate active compute during decoding (`q_len == 1`) without retraining router weights, we compute the normalized Shannon entropy $H(p) \in [0, 1]$ of the gating distribution $p$ at each MoE layer and select $K \in \{6, 8, 10, 12\}$:
* Low entropy ($H(p) < \tau_{\text{low}}$, routine syntax): $K = 6$.
* Moderate entropy ($\tau_{\text{low}} \le H(p) < \tau_{\text{high}}$): $K = 8$.
* High entropy ($H(p) \ge \tau_{\text{high}}$, mathematical deduction, complex code, disambiguation): $K \in \{10, 12\}$.

Because `OlalaMoE` normalizes active expert weights via $L_1$ renormalization ($\hat{p}_i = p_i / \sum_{j \in \text{Top-}K} p_j$, scaled by `2.45`), activation scale remains invariant across $K$. Across `91,523` calibrated layer-token decoding decisions (`504` tokens/layer), the observed routing distribution was `K=6` (`59.47%`), `K=8` (`21.68%`), `K=10` (`10.65%`), and `K=12` (`8.20%`), yielding an effective mean active capacity of **`avg_active_k = 7.3519`**. All `116/116` Mamba-3 recurrent state tensors were explicitly verified in `torch.float32`.

### 2.4 KL-Guarded DoRA, SFT v2.1, and DPO Alignment

To compress reasoning verbosity and enforce strict JSON/XML tool-call schemas without catastrophic forgetting:
1. **Tokenization Truncation Discovery:** Diagnostic isolation (`Gate 3B` vs `Gate 3C`) revealed that the system chat template and 6-tool JSON schema header consume **`1,184–1,287` tokens** prior to `<|im_start|>assistant`. Consequently, `max_seq_len = 1024` silently dropped `100%` of multi-turn tool-calling training examples (`352/352` standard + `89/89` recovery). Increasing context window to `1664` (`v2.1`: `660/660` validated samples, max observed `1,638` tokens) reduced dropped examples to `0`.
2. **KL-Guarded DoRA (`v1` & `v2.1 SFT`):** Applied `use_dora=True` (`r=16, \alpha=32`, `122` linear modules, `5,376,384` trainable parameters = `0.079%`) with KL-divergence regularization ($\beta_{\text{KL}} = 0.05$) computed against the base model via `disable_adapter()`, avoiding dual-model VRAM duplication (`16.95 GB` peak on RTX 4090 `24 GB`). Eval cross-entropy dropped from `0.96012` to `0.41176` (`-57.1%`).
3. **Control-Plane Infrastructure Orchestration Specialization (Beyond Upstream):** Unlike the upstream base model (which supports only generic tool syntax), the `v2.1` corpus (`660/660` validated samples, max observed `1,638` tokens) explicitly trains multi-step control-plane orchestration via structured `<toolcalls>` consumed by an external execution daemon: `160` strict control-plane tool trajectories (telemetry queries, on-demand specialist LLM start/stop lifecycle, isolated `--network none` container execution, and verified cleanup), `120` parallel multi-tool call rows, `100` JSON intent-routing and delegation samples (`3/3` deterministic router pass), `50` VRAM/container error-recovery scenarios, and `64` structured finalization checks.
4. **DPO Refinement (`v2.1`):** `18` optimization steps ($\beta_{\text{DPO}} = 0.1$, SFT anchor `0.15`, `lr = 3e-5`), improving validation preference accuracy from `0.65` to `0.75` and mean log-probability margin from `0.2646` to `1.1050` at merge factor $\gamma = 1.0$ (`rel_drift_vs_sft = 2.1e-5`, `0` NaN/Inf across `945` tensors).

### 2.5 Upward Asymmetric Quantization (`UpwardAsymQ`)

Rather than uniform 4-bit compression (`Q4_K_M`), which degrades Mamba-3 recurrent dynamics and routing stability, `UpwardAsymQ` partitions the `989` GGUF tensors (`6,775,272,608` elements) across three precision tiers (`6,743.01 MiB`, `8.349 BPW`):
* **Tier 1 (`BF16` — `207` tensors) & `F32` (`614` tensors):** Recurrent SSM norms/projections, latent up-projections, and sensitive structural layers (`0` violations).
* **Tier 2 (`Q8_0` — `96` tensors):** Router gates, embeddings, and attention/FFN up-projections (`0` violations).
* **Tier 3 (`Q6_K` — `72` tensors):** High-redundancy routed MoE down/gate projections.

---

## 3. Experimental Evaluation & Gate Progression

All variants were evaluated deterministically using a fixed 24-prompt suite (`6` Romanian, `6` Math/Logic, `6` Code/Systems/Security, `3` JSON Intent Router, `3` Multi-step Tool Calling) at `max_new_tokens = 1024`.

| Model Variant / Stage | Total Pass | `ro` (`6`) | `math` (`6`) | `code_sec` (`6`) | `router` (`3`) | `tool_call` (`3`) | Overflows (`≥1024`) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `RL` (`BF16`)** | `12 / 24` | `3/6` | `2/6` | `2/6` | `3/3` | `2/3` | `10 / 24` | `795.9` |
| **Phase 2 Geodesic + MPOA + Procrustes** | `13 / 24` | `3/6` | `1/6` | `4/6` | `3/3` | `2/3` | `10 / 24` | `802.8` |
| **`v1` DoRA + `Q6_K` (`\gamma=1.0`)** | `18 / 24` | `6/6` | `3/6` | `4/6` | `3/3` | `2/3` | `0 / 24` | `225.1` |
| **`v2` Unified DoRA + `Q6_K`** | `18 / 24` | `4/6` | `5/6` | `5/6` | `3/3` | `1/3` | `2 / 24` | `500.6` |
| **`v2` Unified DoRA + `UpwardAsymQ`** | `20 / 24` | `4/6` | `5/6` | `5/6` | `3/3` | `3/3` | `3 / 24` | `514.5` |
| **`v2.1` SFT + `UpwardAsymQ`** | `19 / 24` | `5/6` | `3/6` | `6/6` | `3/3` | `2/3` | `0 / 24` | `166.2` |
| **`v2.1` DPO + `UpwardAsymQ` (Final)** | **`21 / 24`** | `5/6` | **`5/6`** | **`6/6`** | **`3/3`** | `2/3` | **`0 / 24`** | **`214.3`** |

Key empirical observations:
* **Controlled Quantization Ablation (`v2 Q6_K` vs `v2 UpwardAsymQ`):** On identical `v2` weights, replacing uniform `Q6_K` with `UpwardAsymQ` (`BF16`/`Q8_0` protection on recurrent SSM and routing tensors) improved total pass rate from `18/24` to `20/24` and tool-calling accuracy from `1/3` to `3/3`.
* **Verbosity & Overflow Elimination (`v2 → v2.1`):** While `v2 UpwardAsymQ` gained mathematical and tool-calling accuracy (`20/24`), it reintroduced verbose reasoning (`514.5` mean tokens, `3/24` overflows). Applying `v2.1` SFT + DPO compressed mean generation length to **`214.3` tokens** (`-73.1%` vs baseline) and eliminated `1024`-token overflows (**`0/24`**).
* **Code & Systems (`6/6`):** Upgrading from `v1` (`4/6`) to `v2.1` (`6/6`) resolved all defensive systems/security coding tasks without false-positive refusals.
* **Mathematical Reasoning (`2/6 → 5/6`):** DPO preference alignment (`v2.1 SFT 3/6 → v2.1 DPO 5/6`) substantially improved single-pass formula-first mathematical accuracy without requiring multi-sample consensus.
* **Quantization Fidelity (`Gate 1` & `Gate 3`):** Side-by-side `BF16` vs quantized GGUF isolation confirmed `0` regressions attributable to `UpwardAsymQ` (`gate3_pass: true`).

---

## 4. Related Work & Ecosystem Positioning

Independent engineering efforts around `OVHaiLLM/Olala-v1.0-mini-7A1B` have addressed complementary facets of the hybrid Mamba-3 / Diff-TPA MoE architecture. Table below situates `SAMI-Olala v2.1` strictly against publicly reported properties of each release:

| Release | Engine & Target Hardware | Size | Loops / Overflows | Over-Refusal | Key Differentiation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`OVHaiLLM` Official** | vLLM / `llama.cpp` | `6.0 – 13.6 GB` | `11.8–15.0%` overflow | `10.7%` benign | Reference `BF16` / `Q5_K_M` / `Q6_K` baseline |
| **`maurienne-ai/Opinel`** (`N°4/N°8 + Télégraphe`) | vLLM fork (GPU) | `5.0 – 7.1 GB` | **`0%` MGSM** (`27/30` 64K) | `45.8% → 34.8%` EN | Zero-SFT gated KV slots + speculative draft (`1,319 tok/s` RTX 5090); GPU/vLLM only |
| **`Solfird AI`** (`NVFP4-experts`, Zenodo `24443547`) | vLLM (GPU) | `5.77 GB` | Upstream baseline | Upstream baseline | Pure `NVFP4` routed-expert compression (`71.8%` vs `73.5%` BF16 across 5 benchmarks) |
| **`Myric`** (`APEX-6g`) | `llama.cpp` GGUF | `6.03 GB` | Upstream baseline | Upstream baseline | Pure GGUF bit allocation (`-39%` mean KLD vs `Q5_K_M`); explains `ffn_up_exps` 384-col `Q8_0` pinning |
| **`onemunanoyo`** (`Abliterated-GGUF`) | `llama.cpp` GGUF | `5.7 – 13.6 GB` | **Regressed** (`30%–60%` loops) | Reduced (rank-1) | Demonstrates how uncompensated linear refusal projection worsens reasoning loops |
| **`SAMI-Olala v2.1` (This Work)** | **`llama.cpp` GGUF (CPU `0 VRAM`)** | **`6.58 GiB`** | **`0/24` (`-73.1%` tok)** | **`code_sec 6/6`** | Only CPU-GGUF build combining Geodesic Frobenius preservation (`0` RO drift), `KL-DoRA + DPO v2.1`, `<toolcalls>` un-truncation, and `UpwardAsymQ` |

*Practical selection guide:* Practitioners prioritizing maximum GPU throughput on vLLM in EN/FR should consider `maurienne-ai/Opinel` (+ `Télégraphe`) or `Solfird NVFP4`; those seeking unmodified OVHcloud weights in a `6 GB` GGUF should consider `Myric APEX-6g`; those requiring **CPU-resident (`0 MiB` VRAM) `llama.cpp` execution** with zero reasoning overflows, Romanian fidelity, math gains (`2/6 → 5/6`), and structured `<toolcalls>` alignment are the primary target audience for `SAMI-Olala v2.1`.

---

## 5. Limitations & Error Analysis

To support reproducible assessment, we report all observed failure modes in the final `v2.1-DPO-UpwardAsymQ` artifact (`3/24` failed benchmark cases and `2/4` DPO sanity edge cases):

1. **`RO-02` (`62` tokens, `ro_hits = 1`, `drift = False`):** Passed linguistic purity (zero cross-lingual drift) and emitted a valid `final` block, but the response was overly terse and triggered only `1` Romanian lexical-check hit under the strict automated scorer.
2. **`math` (`1/6` miss) & `tool_call` (`1/3` miss):** On past-tense or ambiguous tool-finalization phrasing (observed in both `TOOL-06` and `DPO-SANITY-TOOL-FINAL`), the model occasionally emits a natural-language confirmation in `final` instead of invoking the structured `<toolcalls>` XML block.
3. **DPO Sanity Edge Cases (`2/4` failed in `dpo_train_audit.json`):** `DPO-SANITY-VRAM` produced an incorrect hardware capacity assertion (`50` tokens), and `DPO-SANITY-TOOL-FINAL` emitted a `final` text confirmation instead of a `tools` channel call.
4. **CPU Inference Footprint:** While `0 MiB` GPU VRAM is required (`6.6 GiB` resident in host RAM), throughput is bounded by host memory bandwidth (`~21.1 tok/s` single-stream CLI on Xeon Gold, `~6.5–13.2 tok/s` per slot across 4 parallel slots).

---

## 6. Reproducibility & Deployment

The quantized binary is published with embedded GGUF provenance metadata (`general.*` and `sami.*` keys) and verified SHA-256 checksums (`SHA256SUMS`) at:
* **Hugging Face:** `MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ`
* **GitHub:** `github.com/MIThriade/sami-olala`

Standard CPU-only inference via `llama.cpp` (`llama-server`):
```bash
llama-server \
  -m Olala-v1.0-mini-7A1B-SAMI-v2.1-AsymQ.gguf \
  -ngl 0 \
  -fa 1 \
  -ctk q8_0 -ctv q8_0 \
  -c 16384 \
  --special \
  --port 8088
```

---

## References

1. OVHai-LLM (2026). *Olala-v1.0-mini-7A1B: Hybrid Mamba-3 MIMO and Differential-TPA MoE Architecture*.
2. Liu, S., Wang, C., et al. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation*. ICML 2024.
3. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023.
4. Schönemann, P. H. (1966). *A generalized solution of the orthogonal Procrustes problem*. Psychometrika, 31(1), 1–10.
5. Spiridon, V. (2026). *SAMI Omni: Asymmetric Mixture-of-Experts Topology and Memory-Decoupled Multimodal Inference on Commodity Hardware*. Zenodo, DOI: `10.5281/zenodo.23293547`.
6. Solfird AI (2026). *Olala-v1.0-mini-7A1B under Quantization (NVFP4 Routed Experts)*. Technical Report 2026-04, Zenodo, DOI: `10.5281/zenodo.24443547`.
7. Maurienne AI (2026). *Olala v1.0 mini 7A1B: Opinel N°4 / N°8 & Télégraphe Speculative Draft*. Hugging Face Model Cards.
8. Myric (2026). *Olala-v1.0-mini-7A1B APEX-6g GGUF Quantization Analysis*. Hugging Face Model Card.
