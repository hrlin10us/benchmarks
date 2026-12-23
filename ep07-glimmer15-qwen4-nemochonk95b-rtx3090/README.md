# EP07 — Meta Muse-Glimmer-1.5-30B vs Qwen4-35B-A3B vs Mistral NemoChonk-Nano-95B on RTX 3090: Real 512K, 1M & 20-Task Coding/Tool Exam

> **Channel**: [The Load Test (@theloadtest)](https://www.youtube.com/@theloadtest)  
> **YouTube Episode**: [Watch EP07 in 4K (Premieres 2026-12-25 02:00 JST / 12/24 12:00 PM EST)](https://youtu.be/JIRxqKXp90E)  
> **Test Date**: 2026-12-23 / 2026-12-24 (JST)  
> **Hardware**: Dual **NVIDIA GeForce RTX 3090 (24 GB × 2 = 48 GB VRAM)** full `450W + 450W` with `NV4` 4-lane NVLink · Intel Core Ultra 7 270K Plus (24C) · `96 GB` DDR5 RAM · `1Hz nvidia-smi` telemetry on both GPUs  
> **Engines**: `llama.cpp` compiled from source with `NCCL` + Meta PR `#35154` (Hybrid Sliding-Window KV Quantization) · `chonk.cpp v2.1.0` official CUDA release

---

## Executive Summary (35 Isolated Benchmarks)

Three viral open-weight LLMs dominated Hugging Face and Hacker News in the same week:
1. **Meta Muse-Glimmer-1.5-30B** (`INT4-Q4_K` + official `DFlash` drafter + PR `#35154` Hybrid SWA KV cache)
2. **Qwen4-35B-A3B** (`ISTA-DASLab GSQ-RCO-Q3_K` + CPU ngram table + `DFlash-Q8_0` drafter)
3. **Mistral NemoChonk-Nano-95B-A7B** (`53.38 GB Q8_0-MXFP4` + `1.93 GB` MTP drafter on `chonk.cpp v2.1.0`)

### 1. Round 1 & 2 — Single RTX 3090 Decode Speed & HN 424-Upvote Fact-Check (3 Seeds Median)

| Case | Model & Configuration | GPUs | Prefill (`tok/s`) | Decode (`tok/s`) | Draft Accept | Peak VRAM (GPU 0) | Median Power |
|---|---|---:|---:|---:|---:|---:|---:|
| `m1_qwen4_1x_nodraft` | Qwen4-35B-A3B (No Draft) | 1 | `658.84` | `122.18` | — | `15,439 MiB` | `326.6 W` |
| `m1_qwen4_1x_dflash` | Qwen4-35B-A3B + **DFlash** | 1 | `550.33` | **`134.71`** | `20.3%` | `16,347 MiB` | `313.5 W` |
| `m1_glimmer_1x_nodraft` | Muse-Glimmer-1.5-30B (No Draft) | 1 | `508.02` | `47.08` | — | `15,232 MiB` | `329.1 W` |
| **`m1_glimmer_1x_dflash`** | **Muse-Glimmer-1.5-30B + DFlash** | **1** | **`491.94`** | **`133.29`** *(2.83×!)* | **`23.9%`** | **`17,657 MiB`** | **`327.6 W`** |
| `m1_chonk95b_1x_nomtp` | NemoChonk-95B `chonk.cpp v2.1` (No MTP) | 1 | `58.52` | `65.47` | — | `21,322 MiB` | `317.2 W` |
| `m1_chonk95b_1x_mtp_std` | NemoChonk-95B + MTP (Std) | 1 | `52.60` | `55.32` | `48.5%` | `21,468 MiB` | `283.3 W` |
| `m1_chonk95b_1x_ub512_sniper_mtp` | NemoChonk-95B `-ub 512 --experimental-sniper` + MTP | 1 | `53.85` | `52.24` | `48.5%` | `21,493 MiB` | `238.7 W` |
| **`m1_chonk95b_1x_ub512_ludicrous_mtp`** | **NemoChonk-95B `-ub 512 --ludicrous` + MTP** | **1** | **`66.41`** | **`78.06`** *(Python avg `88.43`, peak `102.0`!)* | **`51.7%`** | **`21,374 MiB`** | **`277.9 W`** |
| `m1_chonk95b_2x_mtp` | NemoChonk-95B Dual RTX 3090 (48 GB) | 2 | **CUDA OOM** | *SERVER_START_FAIL* | — | `22,084 + 22,096 MiB` | `245.9 W` |

---

### 2. Round 3 & 4 — Tokenizer-Calibrated Long-Context & 50%-Depth Needle Retrieval (16/16 PASS)

Every prompt haystack was calibrated via the live `/tokenize` endpoint to fill `88%` of the target context window with a unique verification code placed at `50%` depth.

| Model | Context | Real Tokens | GPUs | Prefill (`tok/s`) | Decode (`tok/s`) | Peak VRAM | Median Power | Needle |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| NemoChonk-95B (`chonk v2.1`) | `1K → 32K` | up to `28.8K` | 1 | `166.4 → 205.5` *(PCIe wall)* | `54.3 → 43.6` | `21,270 MiB` | `196.5 W` | **5/5 PASS** |
| Qwen4-35B-A3B (`Q4_0 KV`) | `32K` | `28,835` | 1 | **`3,689.49`** *(18× faster)* | `103.37` | `16,496 MiB` | `327.4 W` | **PASS** |
| Qwen4-35B-A3B (`Q4_0 KV`) | `256K` | `231,966` | 1 | **`3,073.47`** | **`110.75`** | `18,200 MiB` (`17.8 GiB`) | `328.3 W` | **4/4 PASS** |
| Muse-Glimmer-1.5 (`Hybrid SWA`) | `4K` | `3,604` | 1 | `1,455.31` | **`255.52`** (`57.8%` DFlash) | `17,638 MiB` | `318.2 W` | **PASS** |
| Muse-Glimmer-1.5 (`Hybrid SWA`) | `256K` | `231,969` | 1 | `1,000.35` | `116.18` | `18,826 MiB` | `327.4 W` | **PASS** |
| **Muse-Glimmer-1.5 (`Hybrid SWA`)** | **`512K`** | **`463,938`** | **1** | **`738.35`** | **`83.27`** | **`20,878 MiB` (`20.4 GiB`)** | **`323.2 W`** | **PASS** |
| Muse-Glimmer-1.5 (`Hybrid SWA`) | `512K` | `463,938` | 2 | **`1,155.57`** *(+56.5%)* | `86.98` | `23,390 + 23,484 MiB` | `584.3 W` | **PASS** |
| **Muse-Glimmer-1.5 (`Hybrid SWA`)** | **`1M` (`1,002,048`)** | **`884,762`** | **2** | **`785.19`** | **`75.67`** (`39.3%` DFlash) | **`24,123 + 24,140 MiB` (`47.13 GiB`)** | **`621.4 W`** | **7/7 PASS** |

---

### 3. Round 5 — Unified 20-Task Coding & JSON Tool Exam (The One-Flag 6.23× Reversal)

All models faced the exact same automated exam (`ep07_coding_tool_suite.py`): 14 isolated Python algorithm/systems tasks with hidden subprocess assertions + 6 strict JSON tool-calling & refusal tasks (`max_tokens=4096`).

| Case | Model & Reasoning Flag | Code (`/14`) | Tool (`/6`) | **Total (`/20`)** | Wall Time | Avg Decode | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `m3_chonk95b_1x_ub512_mtp` | NemoChonk-95B Standard | `5` | `5` | `10/20` | `730.2s` | `63.10 tok/s` | Baseline |
| `m3_chonk95b_1x_ub512_ludicrous` | NemoChonk-95B `--ludicrous` | `6` | `5` | `11/20` | `527.6s` | `88.43 tok/s` | **-28% wall, +1 score**, C06 peak `102.0 tok/s` |
| `m3_qwen4_1x_dflash` | Qwen4-35B-A3B Default | `8` | `6` | `14/20` | `266.6s` | `149.81 tok/s` | Clean 6/6 JSON tools |
| `m3_qwen4_1x_dflash_rb1536` | Qwen4-35B-A3B `--reasoning-budget 1536` | `8` | `6` | `14/20` | `209.0s` | `154.37 tok/s` | Flag worked: **-21.6% wall**, zero score loss |
| `m3_glimmer_1x_dflash` | Muse-Glimmer-1.5 Default | `6` | `6` | `12/20` | `381.7s` | `168.30 tok/s` | **All 8 fails = `thinking_exhausted_max_tokens`** (12/12 on finished!) |
| `m3_glimmer_1x_dflash_rb1536` | Muse-Glimmer-1.5 `--reasoning-budget 1536` | `6` | `6` | `12/20` | `380.5s` | `168.76 tok/s` | **SILENTLY IGNORED** (Meta channel template, C01 identical `16,973` chars!) |
| **`m3_glimmer_1x_dflash_effort_low`** | **Muse-Glimmer-1.5 `--reasoning-effort low`** | **`12`** | **`5`** | **`17/20`** | **`61.25s`** | **`226.84 tok/s`** | **CHAMPION! 6.23× faster**, peak `293.7` Python / `378.0` JSON |

---

### 4. Dual-Lens FinOps Ledger (Dec 2026 Verified Official API Pricing)

See [`ep07_finops.json`](./ep07_finops.json) for complete calculations across US (`$0.17/kWh`), TW/JP (`$0.13/kWh`), and DE/CA (`$0.40/kWh`):
- **Lens 1 (Active Power Only, Measured GPU + 85W Host)**: `$0.14–$0.15 / 1M output tokens` (US), `$0.11 / 1M` (TW/JP), `$0.34 / 1M` (DE/CA).
- **Lens 2 (Real Ownership = `$1,400` Used Rig / 36 Months = `$38.89/mo` + `45W` 24/7 Idle Tax)**: At `1h/day` active local inference (`95.8%` idle), US real monthly cost is **`$46.27/mo`**:
  - Break-even vs **DeepSeek-V4.1-Flash Off-Peak (`$0.60/1M`)**: **`77.1M` output tokens/month** (Peak `$1.20/1M`: `38.6M/mo`)
  - Break-even vs **OpenAI GPT-5 (`$10.00/1M`)**: **`4.6M` output tokens/month**
  - Break-even vs **Claude Sonnet 4.6 (`$15.00/1M`)**: **`3.1M` output tokens/month**

---

## Isolation & Transparency Disclosure
All single-card benchmarks locked `CUDA_VISIBLE_DEVICES=0` while logging GPU 1 at `1Hz`. Full transparency from our raw CSV (`other_gpu_max_util_pct` column): during a handful of mid-suite runs before we paused a background `systemd` health-probe timer (`hw-watch.timer`), GPU 1 registered brief `6%–22%` probe spikes (`m2_glimmer_1x_dflash_ctx524288`, `m3_glimmer_1x_dflash`, `m1_chonk95b_1x_ub512_mtp`, `m3_chonk95b_*`, `m3_*_rb1536`). All core M1 speed baselines, all Qwen4 M2 runs, dual-3090 512K/1M runs, and our final winning `m3_glimmer_1x_dflash_effort_low` run held **`0.0%`** on GPU 1.

## Included Verification Artifacts
- [`EP07-BENCHMARK-SUMMARY.csv`](./EP07-BENCHMARK-SUMMARY.csv) — All 35 verified benchmark rows (prefill, decode, draft accept rate, needle/code/tool pass, peak VRAM on both GPUs, median power, and GPU 1 isolation utilization).
- [`ep07_finops.json`](./ep07_finops.json) — Complete dual-lens electricity, depreciation, idle compute tax, and cloud API break-even model.
- [`SHA256SUMS.txt`](./SHA256SUMS.txt) — 46 cryptographic SHA256 hashes covering every summary, coding/tool JSON log, and 1Hz telemetry file.
- [`ep07_raw_logs_and_telemetry.tar.gz`](./ep07_raw_logs_and_telemetry.tar.gz) — Sanitized raw benchmark logs, 20-task coding/tool JSON transcripts, and 1Hz `nvidia-smi` power/VRAM telemetry CSVs.
- [`scripts/`](./scripts/) — Exact reproducible benchmark harness (`ep07_bench_master.py`, `ep07_coding_tool_suite.py`, `ep07_finops_calculator.py`).
