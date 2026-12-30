# EP10: Dual RTX 3090 Local AI Agent & 1M Context Showdown (329 Trials + Real TCP Reconnect)

Companion raw data, sanitized logs, browser replay screenshots, and SHA-256 verification ledger for **The Load Test — EP10**:
**Dual RTX 3090 Local AI Agent Test: Why the Slowest 220B Won (321 Runs + 1M Context)**

> Watch EP10 (4K30 · Premieres `2026-12-30 12:00 PM EST` / `2026-12-31 02:00 JST`): https://youtu.be/OHYEwKTXSQE

## Hardware Baseline (Pre-Upgrade 96 GB + NV4 NVLink)
- **Host**: Core Ultra 7 270K Plus (24C) · **96 GB DDR5** · **2x NVIDIA RTX 3090 24 GB** with physical 4-link NVLink (`NV4`) installed
- **Note**: These are deployment-level comparisons using each model's strongest practical local serving stack. Controlled 128 GB RAM and physical NVLink bridge ON vs OFF follow-up tests are scheduled for January 4, 2027.

## Three Deployments Tested (Dec 28, 2026 · 321 Main Cases + 8 Coordinate Retests)
| ID | Model & Quant | Serving Stack | Short Decode (med) | 2-Req Concurrency | 620 / 920-Rec TTFT | Tool Ledger (Clean) | Blocked Writes | Pixel Browser (Off) | Normalized Browser |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | Twolven Qwen3.8-27B Abliterated (AWQ W4A16 + DFlash2) | SGLang 1.0.1, TP=2, FP8 KV, 4 slots | **125.11 tok/s** | **200.83 tok/s** | 14.03s / 22.40s | 2/4 (1/4) | 49 | 0/4 | 2/4 (8.65s save) |
| **B** | Huihui Qwen3.8-Flash-Next 125B Abliterated (i1-IQ4_XS) | Basalt-Ampere, Split, INT8 KV, 1 slot | 123.51 tok/s | 106.01 tok/s | **7.97s / 9.80s** | 0/4 (0/4) | 34 | 0/4 | 2/4 |
| **U** | Hy4.1-Flash-Unbound v1.0 220B MoE (12B active, NKQ-NVFP4 + DFly2.1) | SM86 Basalt-Ampere, Peer, FP8 KV, 1 slot | 65.21 tok/s | 51.56 tok/s | 17.21s / 25.29s | **4/4 (3/4)** | **3** | **4/4** | 4/4 (native pixels) |

## Real 256K / 512K / 1M Cold Context Scaling (Dec 29, 2026 · Deployment U / King C)
| Test | Configured Window | Fresh Cold Tokens | Cached Tokens | Total Wall Time | Outcome |
|---|---:|---:|---:|---:|---|
| Matched Cold Input | 262,144 | 173,661 | 0 | 97.52 s | Exact 4-field extraction (25/25 routine) |
| Matched Cold Input | 524,288 | 173,661 | 0 | 111.91 s | Exact 4-field extraction (25/25 routine) |
| Matched Cold Input | 1,048,576 | 173,661 | 0 | 111.72 s | Exact 4-field extraction (25/25 routine) |
| Near-256K Loopback | 262,144 | 253,597 | 0 | 151.07 s | Exact direct total |
| Near-512K Loopback | 524,288 | 511,011 | 0 | 341.89 s | `VERIFY-883493/427/31/18` (checked sum = 440) |
| Near-1M Loopback | 1,048,576 | 1,029,711 | 0 | 981.87 s | 3 exact source quantities (separate direct-sum query missed by 1: `331` vs `330`) |
| Production SDK (No Proxy) | 1,048,576 | 1,014,184 | 0 | 393.5 s -> canceled | `ECONNRESET` at 450,560 prefilled tokens (0 output; 464.48 s turn) |
| Production SDK (+ Reconnect Proxy) | 1,048,576 | 1,014,186 | 0 | **963.14 s** (16m 03s) | TCP reset at 12:48 -> reattached in 2s -> exact `VERIFY-103397/464/45/11` |

## Directory Contents
- `BENCHMARK_SUMMARY.csv`, `CASE_RESULTS.csv`, `COORDINATE_CHECK.csv`, `bench-summary.json` — Complete 321 + 8 trial tables
- `raw_logs/` — Sanitized JSONL action/event logs and 4,320-row GPU telemetry CSV
- `fixtures/` — Six verified headless Chromium replay screenshots (`01` through `06`)
- `1m_context/` — Matched & near-ceiling cold context timings, chart, and telemetry
- `prod_pilot/` — Production DeepSeek Harness SDK acceptance CSV, 1,014,186-token JSON receipt, and sanitized journal excerpt
- `SHA256SUMS.txt` — Integrity verification hashes for all published files
