# SAMI-Olala: Geodesic Norm Preservation & UpwardAsymQ for Hybrid Mamba-3 / Diff-TPA MoE

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MIThridate-yellow.svg)](https://huggingface.co/MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ)

> **SAMI-Olala** (`Olala-v1.0-mini-7A1B-SAMI-AsymQ`) adapts the hybrid **Mamba-3 MIMO / Differential-TPA MoE** architecture (`6.77B` total, `~1B` active per token) for deterministic, CPU-resident (`0 MiB` GPU VRAM) structured reasoning and tool calling, improving multi-domain benchmark accuracy from **`12/24` to `21/24` (`+75%`)** while eliminating `1024`-token reasoning overflows (**`10/24 → 0/24`**).

Developed by **Valentin Spiridon / TSV Consulting SRL** (Timișoara, Romania; ORCID: [0009-0000-2336-8527](https://orcid.org/0009-0000-2336-8527)) as part of the *MIThriade / SAMI Ecosystem*.

* 📄 **Technical Report (Methodology & Full Gate Benchmarks):** [SAMI_OLALA_TECHNICAL_REPORT.md](SAMI_OLALA_TECHNICAL_REPORT.md) · [SAMI_OLALA_TECHNICAL_REPORT.pdf](SAMI_OLALA_TECHNICAL_REPORT.pdf)
* 📦 **Model Checkpoint (GGUF Binary):** [huggingface.co/MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ](https://huggingface.co/MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ)

---

## 🏛️ Architecture & Memory Partitioning

`Olala-v1.0-mini-7A1B` combines `29` Mamba-3 MIMO state-space layers with `7` Differential-TPA attention layers (`36` layers total) and `256` routed MoE experts (`+ 1` shared expert) normalized via `OlalaGeodesicNorm` on $\mathbb{S}^{1535}$.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                Host System RAM (CPU Execution — 0 MiB VRAM)            │
│                                                                        │
│  [ Olala-v1.0-mini-7A1B-SAMI-v2.1-AsymQ.gguf ]   6,743.01 MiB (8.35 BPW)│
│   ├─ Tier 1 (BF16 / F32): 207 BF16 + 614 F32 tensors (SSM norms/proj)  │
│   ├─ Tier 2 (Q8_0):        96 tensors (router gates, embeddings, up)   │
│   └─ Tier 3 (Q6_K):        72 tensors (routed MoE expert projections)  │
│                                                                        │
│  [ Mamba-3 Recurrent State ]  116/116 state tensors locked in float32  │
│  [ Context KV Cache (q8_0) ]  16,384 token context window              │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ 0 MiB GPU VRAM Required
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│           Dedicated GPU VRAM Remains 100% Free for Heavy Specialists   │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Methodological Highlights

1. **Hyperspherical Norm Preservation (`OlalaGeodesicNorm`):**
   Uncompensated rank-1 projections shrink $\|g_\perp\|_2$, causing under-rotation on $\mathbb{S}^{1535}$ and cross-lingual drift. Protected subspace biprojection ($Q_l$, `float64` SVD) paired with Frobenius norm restoration and Orthogonal Procrustes stabilization preserves multilingual identity (`0` NaN/Inf, `0` Mamba-3 loops).
2. **Entropy-Adaptive Top-$K$ & `float32` Recurrent State:**
   Dynamically scales active MoE routing ($K \in \{6, 8, 10, 12\}$, calibrated `avg_active_k = 7.3519` across `91,523` decisions) with `116/116` Mamba-3 state tensors maintained in `float32`.
3. **KL-Guarded DoRA + DPO (`v2.1`) & Control-Plane Orchestration Specialization:**
   Resolving a silent `1,184–1,287`-token chat-template truncation issue (`max_seq_len = 1024 → 1664`, `660/660` validated samples) and applying KL-regularized DoRA (`r=16, \alpha=32`, `-57.1%` eval CE) followed by DPO (`pref_acc: 0.65 → 0.75`) eliminates reasoning-budget overflows and specializes the model (beyond upstream generic tool use) for **multi-step infrastructure orchestration via `<toolcalls>`** (`160` control-plane trajectories, `120` parallel multi-tool calls, `100` JSON intent-routing/delegation samples, `50` VRAM/container recovery scenarios — emitting structured calls for on-demand specialist LLM lifecycle and isolated `--network none` container execution via an external control-plane daemon).
4. **Upward Asymmetric Quantization (`UpwardAsymQ`):**
   Three-tier precision allocation (`207 BF16 + 614 F32 + 96 Q8_0 + 72 Q6_K`, `8.349 BPW`, `0` tier violations) avoiding `Q4_K_M` degradation on recurrent SSM and routing layers.

*Note: Internal weight-modification scripts, contrastive probe datasets, and training pipelines remain proprietary to TSV Consulting SRL in accordance with responsible AI disclosure practices.*

---

## 🛠️ Upstream OVHcloud Known Defects vs. `SAMI-Olala v2.1` Remediation

OVHcloud's official model card (`OVHaiLLM/Olala-v1.0-mini-7A1B`) and community audits (`maurienne-ai`) document four upstream defects addressed directly by `SAMI-Olala v2.1`:

| Upstream Defect (Official OVHcloud Card) | `SAMI-Olala v2.1` Fix | Verified Result |
| :--- | :--- | :--- |
| **Reasoning Overflows & Mamba-3 Loops** (`15.0%` RL overflow; `23%–67%` MGSM loops) | `116/116` `float32` Mamba-3 states + `KL-Guarded DoRA` + `DPO v2.1` | **`10/24 → 0/24`** overflows (`-73.1%` tokens) |
| **Quantization `NaN` Collapse** (*generic quant recipes produce NaN*) | Three-tier **`UpwardAsymQ`** (`207 BF16 + 614 F32 + 96 Q8_0 + 72 Q6_K`) | **`0` NaN/Inf**, **`0`** tier violations |
| **Benign Over-Refusal** (`10.7%` OVH; `45.8% EN` `maurienne-ai`) | Geodesic Frobenius restoration + protected subspace ($Q_l$) + Procrustes | `code_sec` **`2/6 → 6/6`**, `0` RO drift |
| **Weak Math & Non-Major EU Languages** | Formula-first `v2.1` SFT + DPO (`pref_acc: 0.65 → 0.75`) | `math` **`2/6 → 5/6`**, `ro` **`3/6 → 5/6`** |

---

## 📊 Benchmark Progression (24-Prompt Multi-Domain Suite)

Evaluated deterministically at `max_new_tokens = 1024`:

| Variant | Total Pass | `ro` (`6`) | `math` (`6`) | `code_sec` (`6`) | `router` (`3`) | `tool_call` (`3`) | Overflows | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `RL` (`BF16`)** | `12 / 24` | `3/6` | `2/6` | `2/6` | `3/3` | `2/3` | `10 / 24` | `795.9` |
| **`v1` DoRA + `Q6_K`** | `18 / 24` | `6/6` | `3/6` | `4/6` | `3/3` | `2/3` | `0 / 24` | `225.1` |
| **`v2` Unified DoRA + `Q6_K`** | `18 / 24` | `4/6` | `5/6` | `5/6` | `3/3` | `1/3` | `2 / 24` | `500.6` |
| **`v2` Unified DoRA + `UpwardAsymQ`** | `20 / 24` | `4/6` | `5/6` | `5/6` | `3/3` | `3/3` | `3 / 24` | `514.5` |
| **`v2.1` SFT + `UpwardAsymQ`** | `19 / 24` | `5/6` | `3/6` | `6/6` | `3/3` | `2/3` | `0 / 24` | `166.2` |
| **`v2.1` DPO + `UpwardAsymQ` (Final)** | **`21 / 24`** | `5/6` | **`5/6`** | **`6/6`** | **`3/3`** | `2/3` | **`0 / 24`** | **`214.3`** |

See [SAMI_OLALA_TECHNICAL_REPORT.md](SAMI_OLALA_TECHNICAL_REPORT.md) (Sections 4–5) for full ecosystem positioning and error analysis of the remaining `3/24` failure cases.

---

## 🌐 Ecosystem Positioning: Official vs. Community Builds

| Release | Engine & Hardware | Size | Fixes Loops / Overflows? | Fixes Over-Refusal? | `RO` / `<toolcalls>` / DPO |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`OVHaiLLM` Official** | vLLM / `llama.cpp` | `6.0 – 13.6 GB` | No (`11.8–15%` overflow) | No (`10.7%` benign) | Upstream base |
| **`maurienne-ai/Opinel`** (+ `Télégraphe`) | vLLM fork (GPU) | `5.0 – 7.1 GB` | **Yes** (`0%` MGSM, `64K` KV slots) | Partial (`45.8% → 34.8%` EN) | No (EN/FR GPU focus) |
| **`Solfird AI`** (`NVFP4-experts`) | vLLM (GPU) | `5.77 GB` | No (quantization only) | No (quantization only) | No |
| **`Myric`** (`APEX-6g`) | `llama.cpp` GGUF | `6.03 GB` | No (quantization `-39%` KLD) | No (quantization only) | No |
| **`onemunanoyo`** (`Abliterated-GGUF`) | `llama.cpp` GGUF | `5.7 – 13.6 GB` | **Regressed** (`30%–60%` loops) | Yes (rank-1 linear) | No |
| **`SAMI-Olala v2.1` (This Release)** | **`llama.cpp` GGUF (CPU `0 VRAM`)** | **`6.58 GiB`** | **Yes (`10/24 → 0/24`, `-73.1%` tok)** | **Yes (`6/6` `code_sec`, `0` RO drift)** | **Yes (`Geodesic + DoRA + DPO v2.1`)** |

* **Choose `maurienne-ai/Opinel` / `Solfird NVFP4`** for high-throughput GPU vLLM serving (EN/FR).
* **Choose `Myric APEX-6g`** for unmodified OVHcloud behavior in a compact `6 GB` GGUF.
* **Choose `SAMI-Olala v2.1`** for **CPU-only `llama.cpp` (`0 MiB` VRAM)** with zero reasoning overflows, Romanian purity, improved math (`2/6 → 5/6`), and un-truncated `<toolcalls>` alignment.

---

## 🚀 Quickstart: CPU Inference (`llama.cpp`)

### 1. Download Checkpoint
```bash
hf download MIThridate/Olala-v1.0-mini-7A1B-SAMI-AsymQ \
  Olala-v1.0-mini-7A1B-SAMI-v2.1-AsymQ.gguf --local-dir .
```

Verify integrity:
```bash
sha256sum -c SHA256SUMS
```

### 2. Launch `llama-server` (`0 MiB` GPU VRAM)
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

### 3. Run Inference / Telemetry Client
```bash
pip install -r requirements.txt
python client_example.py --url http://127.0.0.1:8088 --prompt "Explain why Frobenius norm restoration matters for geodesic residual normalization."
python benchmark_telemetry.py --url http://127.0.0.1:8088
```

---

## ⚖️ License and Attribution

* **Technical Report & Client Code:** Released under the [Apache-2.0 License](LICENSE).
* **Base Model Attribution:** Built upon `OVHai-LLM/Olala-v1.0-mini-7A1B`.
* **Author:** Valentin Spiridon / TSV Consulting SRL (`contact@tsvconsulting.online`) · ORCID: [0009-0000-2336-8527](https://orcid.org/0009-0000-2336-8527).
