# EP11: Dual RTX 3090 DeepSeek Local (400GB Pack vs 220B Workhorse · 282 Requests & 1.94 TB SSD Read Wall)

Companion sanitized telemetry, head-to-head summary tables, 16K tuning sweep, and SHA-256 verification hashes for **The Load Test (EP11)**:
**Dual RTX 3090 DeepSeek Local: 400GB Model Cost 1.94 TB SSD Reads**

> **Watch EP11 (4K30)**: https://youtu.be/QjBgP3c1Z3g (Premieres `2027-01-02 12:00 PM EST` / `2027-01-03 01:00 CST`) · **Short #1**: https://youtube.com/shorts/RppQPqJFhIY

## Hardware Baseline (Phase 1 · Pre-Upgrade 96 GB DDR5 + Samsung 970 EVO)
- **Host**: Intel Core Ultra 7 270K Plus (24C) · **96 GB DDR5** · **2x NVIDIA RTX 3090 24 GB** (NV4 4-link NVLink bridge installed) · **Samsung 970 EVO NVMe SSD**
- **Engine**: `Basalt-Ampere` (`basalt-v0.12.0-ampere.4`), single slot, dynamic image vision enabled, `temperature=0`, explicit MAX thinking enabled
- **Workhorse (King C)**: `Hy4.1-Flash-Unbound v1.0 + DFly2.1` (peer, spec 6, FP8 KV, 1,048,576 configured; leaves 28.62 GiB RAM free at tightest point)
- **Challenger (King D)**: `L3Digital/DeepSeek-V4.1-Flash-1214-Unbound-Basalt` (400,302,656,153-byte mixed pack + DSpark + vision projector, peer, spec 3, FP8 KV, 32,768 configured; verified SHA-256 after 2h 18m 56s transfer)
- **King D Startup Memory Map (32K)**: 9.6 GiB + 22.2 GiB on GPUs (31.8 GiB total), 67.9 GiB in system RAM, **7,080 spilled experts (77.0 GiB) on Samsung 970 EVO SSD**

## Head-to-Head Summary (282 Verified Requests)
| Task Group | King C (Hy4.1 Workhorse) | King D (400GB DeepSeek) | C Wall Time | D Wall Time | Slowdown |
|---|---:|---:|---:|---:|---:|
| Exact reasoning & calculations | 12/12 | 12/12 | 68.60 s | 194.68 s | 2.84x |
| Synthetic button-label vision | 3/3 | 3/3 | 10.65 s | 43.10 s | 4.05x |
| Padded context lookup (up to 12.5K tokens) | 2/2 | 2/2 | 20.09 s | 25.02 s | 1.25x |
| Multi-step tool chains (3 chains / 87 responses) | 3/3 | 3/3 | 67.48 s | 228.44 s | 3.39x |
| Isolated Chromium browser drafts (2 tasks / 16 actions) | 2/2 | 2/2 | **101.00 s** | **395.86 s** | **3.92x** |
| Prompt-cold speed probes (3x256 tok, 0% reuse) | 70.3 tok/s (0.77s TTFT) | 15.8 tok/s (10.09s TTFT) | 12.69 s | 78.51 s | **6.19x** |

## Interactive Latency & Storage I/O Telemetry
- **Tool chains (87 responses, ~97% prompt reuse)**: Median TTFT `0.40 s` (C) vs `0.50 s` (D), total wall `67.48 s` vs `228.44 s`.
- **Live browser screenshots (16 actions, 0% prompt reuse)**: Median TTFT **`2.80 s`** (C) vs **`18.36 s`** (D) per click!
- **Whole-drive SSD read counter across 7 timed groups**: **`2.99 GiB`** (C) vs **`1,939.53 GiB`** (D), with the 16 browser actions alone accounting for **`672.08 GiB`**.
  - *Clarification*: Counters report whole-drive repeated reads including background OS activity, not model file size and not SSD writes/wear.
- **Sampled GPU board power (8s interval)**: Combined mean board power **`~484 W`** (C) vs **`~347 W`** (D). Lower average wattage reflected storage-stalled GPU starvation rather than efficiency (board telemetry only, not wall-plug meters).

## 16K Tuning Sweep: Why 80% Speculative Drafting Still Did Not Win
| 16K Placement | Draft Cap | Median Decode (tok/s) | Median TTFT (s) | 3 Speed Prompts (s) | 3 Vision Prompts (s) |
|---|---:|---:|---:|---:|---:|
| `split` | 6 | 13.7 | 10.18 | 90.84 | 58.24 |
| `split` | 3 | 15.1 | 11.18 | 89.28 | 62.81 |
| `peer` | 6 | 15.3 | 9.73 | 77.41 | 45.00 |
| `peer` | 3 | **15.5** | 10.03 | 79.31 | **43.74** |
| `peer` | **off (control)** | 15.4 | **9.70** | **78.92** | — |

At 16K `peer 3`, DSpark accepted **380 / 471 (80.7%)** draft tokens (and 371 / 457 = 81.2% at 32K), yet total wall time on the matched speed prompts (`79.31 s`) was still slightly slower than turning drafting completely off (`78.92 s`) because storage-spilled expert fetches dominated latency.

## Honest Evidence Boundaries & Upcoming Single-Variable Upgrades
1. Longest retrieval tested was **12,539 / 12,548 prompt tokens**; no 32K or 1M reliability claim and no frontier cloud parity claim is made for the 400GB pack.
2. Non-graphic policy review prompts hit output length caps twice on both models; raw prompts and full logs remain strictly internal.
3. **Next Controlled Tests**:
   - **Upgrade Step 1 (RAM + NVLink)**: 96 GB -> 128 GB DDR5 (keeping Samsung 970 EVO untouched) + physical NVLink bridge ON vs OFF comparison.
   - **Upgrade Step 2 (Enterprise Storage)**: Single-variable swap to enterprise **Samsung PM9A3** NVMe SSD.

## Directory Contents
- `ALL_282_REQUESTS_SANITIZED.csv` — All 282 per-request numeric timing, token, reuse, and status records
- `HEAD_TO_HEAD_SUMMARY.csv` — Aggregated head-to-head table across all 7 task groups
- `TUNING_SWEEP_16K.csv` — 5-configuration split/peer and draft on/off sweep at 16K
- `GROUP_METRICS_SUMMARY.json` — Machine-readable group summary statistics
- `SHA256SUMS.txt` — SHA-256 verification checksums for all published files
