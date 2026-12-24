# EP08 — Muse Glimmer 1.5 vs Qwen 3.8 27B on Dual RTX 3090: Same Engine, Abliterated & Vision Test

> **Channel**: [The Load Test (@theloadtest)](https://www.youtube.com/@theloadtest)  
> **YouTube Episode**: [Watch EP08 in 4K (Premieres 2026-12-27 02:00 JST / 12/26 12:00 PM EST)](https://youtu.be/8qlAyS_5zkQ)  
> **Test Date**: 2026-12-24 (JST)  
> **Hardware**: Dual **NVIDIA GeForce RTX 3090 (24 GB × 2 = 48 GB VRAM)** full `450W + 450W` with `NV4` 4-lane NVLink · Intel Core Ultra 7 270K Plus (24C) · `96 GB` DDR5 RAM · `1Hz nvidia-smi` telemetry on both GPUs  
> **Engines**: Track 1 `SGLang` (`301a3efab6`, TP=2, W4A16 Marlin, FP8 KV, HiCache, DP Vision, BF16 DFlash-2) · Track 2 `llama.cpp v1.2.0` (`e09483c`, NCCL, Hybrid SWA Q4_1/FP16, DFlash-2)

---

## Executive Summary (58 Isolated Benchmarks)

Can the viral **2.79M-download uncensored Muse-Glimmer-1.5-30B** dethrone our 24/7 production server king (**Qwen3.8-27B Abliterated**) when placed inside the **exact same dual RTX 3090 engine stack**?

### 1. Track 1 — SGLang TP=2 (Dual 450W RTX 3090 + NVLink, 48 GB VRAM)

| Contender & Config | Prose `1×` (`tok/s`) | Coding `1×` (`tok/s`) | **4-Way Conc (`tok/s`)** | **20-Task Code/Tool** | **10-Img VLM** | Over-Refusal | Long Context (`SGLang`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3.8-27B Abliterated** (`twolven AWQ` + `Kapitsa DFlash2`) | **`144.30`** *(No-Draft `84.53`)* | **`311.74`** | **`394.36`** *(No-Draft `266.48`)* | `17/20` Fast (`44.8s`) · `16/20` Think (`125.8s`) | `9/10` (**`0.58s/img`**) | `12/12` | **`32K / 128K / 240K` 3/3 PASS** (`97.6 tg` @ 240K) |
| **Muse-Glimmer-1.5 Uncensored** (`felledsequoia W4A16` + Official `DFlash-2`) | `114.33` *(No-Draft `61.54`)* | `258.22` *(4.34× burst)* | `246.06` | **`20/20` Fast (`55.1s`) · `20/20` Think (`143.3s`) · `20/20` No-Draft** | **`10/10`** (`1.14s/img`) | `12/12` | `0.85/8K`: **OOM (`-104 MiB`)** · `0.78/4K`: **`32K PASS` (`196.0 tg`)**, KV cap `59,170` (`HTTP 400` @ 131K) |
| **Muse-Glimmer-1.5 Official** (`stelterlab W4A16-AWQ` + Official `DFlash-2`) | `129.92` *(+13.6% vs Unc)* | `247.56` | `267.27` | `18/20` Fast (`56.1s`) | **`10/10`** (`1.15s/img`) | `12/12` | `0.85/8K`: **OOM** · `0.78/4K`: **`32K PASS` (`211.7 tg`, `2,961 pp`)** |

#### Root Cause of the 104 MiB SGLang 32K OOM & Verified Two-Flag Fix
Under King A's exact flags (`--mem-fraction-static 0.85 --chunked-prefill-size 8192`), both Glimmer servers crashed at 32K prefill (`CUDA out of memory. Tried to allocate 104.00 MiB; 61.94 MiB free on GPU 0`) because Glimmer's multimodal vision tower is **`3.85 GB`** (**4.1× larger** than Qwen3.8's `0.93 GB` tower) on top of the `5.54 GB` BF16 DFlash-2 drafter. Changing just two flags immediately revived both servers and outperformed Qwen3.8 at 32K:
```bash
--mem-fraction-static 0.78 --chunked-prefill-size 4096
```

---

### 2. Track 2 — `llama.cpp v1.2.0` (`e09483c`, NCCL + Hybrid SWA + DFlash-2)

| Contender & Config | GPUs | Prose (`tok/s`) | Draft Accept | **20-Task Code/Tool** | **10-Img VLM** | Long Context (`50%` Depth Needle) |
|---|---:|---:|---:|---:|---:|---|
| **Muse-Glimmer-1.5 Uncensored** (`AtomicChat Q4_K_M`, 2.79M DLs + DFlash) | `1× / 2×` | `75.85` *(-27.1% vs Off)* | `11.8%` | **`20/20`** (`72.2s` @ `187.9`) | `mmproj ERR` *(PR #35154)* | **`1×` 32K / 256K / 512K PASS** (`65.5 tg`, `21.3 GiB`) · **`2×` 1,000,000 PASS** (`794.1 pp / 43.8 tg`, `47.1 GiB`) |
| **Muse-Glimmer-1.5 Official** (`INT4-Q4_K` + DFlash) | `1×` | `104.08` | `16.9%` | `17/20` (`63.7s` @ `225.6`) | `mmproj ERR` *(PR #35154)* | `32K / 256K PASS` (`148.8 / 95.2 tg`) |
| **Qwen3.8-27B Abliterated** (`Huihui Q4_K`, 5.68M DLs + `Kapitsa DFlash2`) | `1×` | `89.19` *(No-Draft `43.99`)* | `17.3%` | `15/20` (**`39.2s`** fastest wall) | — | `32K / 128K / 256K PASS` (`33.5 tg` @ 256K) |
| **Qwen3.8-27B Abliterated** (`Huihui Q4_K` + **`z-lab DFlash2`** Bonus!) | `1×` | **`106.72`** *(Beats Official Glimmer!)* | **`38.2%`** *(2.2×!)* | — | **`10/10`** (`2.21s/img` w/ `mmproj-bf16`) | Single-card VLM reversal winner |

---

### 3. Dual-Lens FinOps Ledger (Dual RTX 3090 Server, Dec 2026 Official APIs)

Full breakdown in [`ep08_finops.json`](./ep08_finops.json) (`657W GPU + 105W host = 762W wall`; `$2,330` rig / 36 mo = `$64.72/mo` + `65W` idle tax):
- **Lens 1 (Active Power Only)**: Qwen3.8-27B (`394.4 tok/s`) = **`$0.09/1M`** US (`$0.07` TW/JP, `$0.21` DE/CA); Uncensored Glimmer (`246.1 tok/s`) = **`$0.15/1M`** US.
- **Lens 2 (Real Monthly Ownership)**: **`$76.23/mo`** at `1h/day` US (`$86.90/mo` at `4h/day`):
  - Break-even vs **Claude Sonnet 4.6 (`$15/1M`)**: **`5.08M` output tokens/mo**
  - Break-even vs **OpenAI GPT-5 (`$10/1M`)**: **`7.62M` output tokens/mo**
  - Break-even vs **DeepSeek-V4.1-Flash Off-Peak (`$0.60/1M`)**: **`127.1M` output tokens/mo**

---

## Included Verification Artifacts
- [`EP08-BENCHMARK-SUMMARY.csv`](./EP08-BENCHMARK-SUMMARY.csv) — All 58 isolated dual-engine benchmark rows.
- [`ep08_results_final.jsonl`](./ep08_results_final.jsonl) — Complete structured JSONL results for every test run.
- [`ep08_finops.json`](./ep08_finops.json) — Dual-Lens electricity, 36-month amortization, idle compute tax & cloud API break-even JSON.
- [`SHA256SUMS.txt`](./SHA256SUMS.txt) — 84 cryptographic SHA256 hashes covering raw outputs and 1Hz telemetry.
- [`ep08_raw_logs_and_telemetry.tar.gz`](./ep08_raw_logs_and_telemetry.tar.gz) — Sanitized raw logs, coding/tool/VLM/over-refusal transcripts, PyTorch OOM tracebacks & 1Hz `nvidia-smi` CSVs.
- [`vlm_test_images/`](./vlm_test_images/) — All 10 deterministic 720p VLM engineering exam images (`V01`–`V10`).
- [`scripts/`](./scripts/) — Complete reproducible harness (`ep08_bench_master.py`, `ep08_phase4_fix.py`, `ep08_eval_suites.py`, `ep08_finops_calculator.py`, `gen_vlm_test_images.py`).
