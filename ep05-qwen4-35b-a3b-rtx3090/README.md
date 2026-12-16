# EP05: Qwen4-35B-A3B on 1x vs 2x RTX 3090 (NVLink + NCCL) — 69 Isolated Tests & SGLang SM86 Audit

> **Companion benchmark repository for The Load Test (EP05)**
> Video: [Watch EP05 in 4K (Premieres 2026-12-21)](https://youtu.be/EF4X2RIiwqA)
> Channel: [@theloadtest](https://www.youtube.com/@theloadtest)

## Test Hardware & Software Stack (`stark-3090`)

- **CPU / Host RAM**: Intel Core Ultra 7 270K Plus (24T) · 96 GB DDR5 (`91 GiB`)
- **GPUs**: 2× symmetric 450W NVIDIA GeForce RTX 3090 (24 GB VRAM each, Ampere SM86) linked via 4-link `NV4` NVLink bridge
- **OS / CUDA**: Ubuntu Linux · CUDA 13.3 · 1 Hz `nvidia-smi` telemetry across all runs
- **Engine 1**: `llama.cpp v1.2.0` (`commit 7b923e6`), compiled natively with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_NCCL=ON` (verified `libnccl.so.2` linkage)
- **Engine 2**: `SGLang (sglang-latest-20261210)` + `RadixArk DFlash2` + `HiCache` + `HRRN` (isolated source patch test; zero modifications to production install)
- **Isolation Transparency**: All single-GPU runs forced `CUDA_VISIBLE_DEVICES=0` with local daemons paused (`other_gpu_max_util_pct = 0.0%` in 53/54 llama.cpp runs; one baseline `m2_iq4xs_nomtp` logged a single-sample 5% probe on GPU 1, retained transparently in raw logs).

---

## Key Verified Results (69 Runs)

### 1. Module 1: Single RTX 3090 (24 GB) Four Quants & `-lzm on` Reversal (0 OOM)

| Quant / Config | Disk Size | Peak VRAM (MiB) | `pp512` (tok/s) | `pp4096` (tok/s) | `tg512` (tok/s) | Active Power |
|---|---:|---:|---:|---:|---:|---:|
| `ISTA GSQ-RCO Q3_K` | 16.61 GB | 15,796 | 3,548.0 | 4,160.4 | 121.80 | 327.8 W |
| `Unsloth UD-IQ4_XS` | 20.52 GB | 20,022 | 3,604.2 | 4,270.9 | **128.42** | 327.7 W |
| `ISTA GSQ-RCO Q4_K_S` | 20.92 GB | 19,898 | 3,617.8 | **4,311.6** | 124.32 | 328.1 W |
| `Unsloth UD-Q4_K_M` | 23.66 GB | 23,024 | 3,593.5 | 4,243.4 | 124.16 | 328.5 W |
| `UD-IQ4_XS (-lzm off)` | 20.52 GB | 20,022 | 1,749.1 | 2,031.3 | 114.00 | 328.0 W |
| **`UD-IQ4_XS (-lzm on)`** | 20.52 GB | 20,022 | **4,171.0** | **4,339.5 (+113.6%)** | **131.40 (+15.3%)** | 328.4 W |

### 2. Module 2: 4-Way Speculative Decoding (6 Real Workloads Median)

| Setup | GPUs | Median `tg` (tok/s) | Peak `tg` (tok/s) | Draft Accept | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|
| **`ISTA Q3_K + Free Built-in MTP (n=3)`** | 1× 3090 | **211.10** | 216.33 | **75.6%** | **16,372** |
| **`UD-IQ4_XS + Free Built-in MTP (n=3)`** | 1× 3090 | **207.54** | **223.83** | 69.9% | 20,728 |
| `UD-IQ4_XS + Separate 2GB Q8_0 MTP (n=3)` | 1× 3090 | 202.12 | 218.98 | 70.6% | 22,118 (+1.4 GB) |
| `ISTA Q3_K + DFlash Q8_0` | 1× 3090 | 179.66 | 186.13 | 47.9% | 16,652 |
| `UD-IQ4_XS + DFlash2 / DFlash Q8_0` | 1× 3090 | 171.54 | 185.84 | 46.3% | 20,908 |
| `No Speculation Baseline (IQ4_XS / Q3_K)` | 1× 3090 | 124.01 / 116.64 | 124.07 / 117.03 | — | 20,000 / 15,762 |
| `Unsloth Q8_0 + Free Built-in MTP (n=3)` | 2× 3090 | 165.16 | 189.14 | 66.7% | 19,378 / 19,045 |

### 3. Module 3: Dual-3090 NVLink + NCCL Split Modes

- **`-sm row` crashes 3/3 on startup** (`llama_model_load: error loading model: device CUDA0 does not support split buffers`).
- **`-sm tensor` (NCCL)** lifts near-lossless `Q8_0` `pp512` by **+41.6%** (`3,366.2 → 4,765.1 tok/s`) and `tg512` (`123.5 → 130.57 tok/s`).
- For 4-bit quants at 4K prompt length, `-sm layer` (`5,498.4 tok/s`) still leads `-sm tensor` (`4,906.6 tok/s`).

### 4. Module 4: 4K → 256K Long Context & Needle Retrieval (21/21 Pass, 0 OOM)

Because Qwen4 uses 30 linear Gated DeltaNet layers and only 10 sparse attention layers, scaling from 16K to 256K (`141,568` real prompt tokens) added only **+3.97 GB** of `Q8_0` KV cache:
- **1× 3090 `ISTA Q3_K` (`KV Q8_0`, 256K)**: `19,754 MiB` VRAM (4.4 GB free!), `3,615.4 pp` / `97.75 tg`, `needle_hit = True`
- **1× 3090 `UD-IQ4_XS` (`KV Q4_0`, 256K)**: `22,394 MiB` VRAM, `3,715.5 pp` (38s prefill) / `102.79 tg`, `needle_hit = True`
- **2× 3090 `Q8_0` (`KV Q8_0`, 256K)**: `22,534 / 20,935 MiB`, `5,183.4 pp` / `99.31 tg`, `needle_hit = True`

### 5. Module 5 & 6: 20 Automated Python Unit Tests & Dual-3090 SGLang SM86 Audit

| Model & Engine | GPUs | Single Median | 4-Way Conc. | 20-Task Pass@1 | Notes |
|---|---|---:|---:|---:|---|
| **`ISTA Q3_K + Q8 Engram` (`llama.cpp`)** | 1× 3090 | 118.6 tok/s | — | **20/20 (100%)** | Perfect pass at 16.6 GB |
| **`UD-IQ4_XS + 11.5GB IQ4_NL Engram` (`llama.cpp`)** | 1× 3090 | 124.7 tok/s | — | **20/20 (100%)** | Compact Engram loses zero accuracy |
| `UD-IQ4_XS + Q8 Engram` / `ISTA Q4_K_S` / `Q8_0` | 1×/2× 3090 | 119.9–124.4 | — | 19/20 (95%) | 1 minor syntax/edge fail each |
| **`King A: Qwen3.8-27B AWQ + DFlash2` (`SGLang`)** | 2× 3090 | **230.68 tok/s** | **416.12 tok/s** | **19/20 (95%)** | Coding median 371.0 tok/s (peak 500.0) |
| `Qwen4-35B AWQ (SGLang + 4-Hunk Patch, No Draft)` | 2× 3090 | 141.09 tok/s | 526.32 tok/s | **0/20 (0%)** | `sgl_kernel` Marlin `g=32` asym MoE SM86 corruption (`cos_sim=0.0356`) |
| `Qwen4-35B AWQ (SGLang + 4-Hunk + DFlash2)` | 2× 3090 | 83.25 tok/s | 219.42 tok/s | **0/20 (0%)** | Corrupted base logits collapse draft acceptance |

See [`sglang_qwen4_sm86_3090_4hunk.patch`](./sglang_qwen4_sm86_3090_4hunk.patch) for all 4 Ampere SM86 fixes required to boot Qwen4 AWQ on SGLang (zero-point transpose, 254-entry bit-exact uint8→BF16 FP8 software decode verified at 0.0 error, CUDA 13.3 `CUDA_HOME`, and SM86 Triton sparse-attention fallback).

### 6. Copy-Paste Production Commands

```bash
# Single RTX 3090 Best Overall (211.1 tok/s, 20/20 Python, 256K in 19.8 GB VRAM)
llama-server -m Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  -lzm on --draft-max 3 -ctk q8_0 -ctv q8_0 -c 262144 -ngl 99 -fa on

# Dual RTX 3090 NVLink Near-Lossless Q8_0 (Requires NCCL build; NEVER use -sm row)
llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -lzm on -sm tensor --draft-max 3 -ctk q8_0 -ctv q8_0 -c 262144 -ngl 99 -fa on
```

### 7. Repository Contents

- [`EP05-BENCHMARK-SUMMARY.csv`](./EP05-BENCHMARK-SUMMARY.csv) — Clean 69-row summary across Modules 1–6
- [`sglang_qwen4_sm86_3090_4hunk.patch`](./sglang_qwen4_sm86_3090_4hunk.patch) — Isolated 4-hunk Ampere SM86 compatibility patch for SGLang
- [`deepseek_v41_flash_facts.json`](./deepseek_v41_flash_facts.json) — Live Hugging Face file-size manifest for DeepSeek-V4.1-Flash (Dec 14 release)
- [`ep05_bench.py`](./ep05_bench.py) & [`ep05_sglang_bench.py`](./ep05_sglang_bench.py) — Exact benchmark harnesses including 20 Python unit tests
- [`raw_logs/`](./raw_logs/) — De-sensitized raw JSONL results (`ep05_results.jsonl`, `ep05_sglang_results.jsonl`) & SGLang SM86 audit logs
- [`SHA256SUMS.txt`](./SHA256SUMS.txt) — File integrity checksums
