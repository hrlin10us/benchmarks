# EP09 — Local AI vs Cloud API Cost (2027): 78 Real Dual RTX 3090 1Hz Power & FinOps Benchmarks

> **Channel**: [The Load Test (@theloadtest)](https://www.youtube.com/@theloadtest)
> **YouTube Episode**: [Watch EP09 in 4K (Premieres 2026-12-29 02:00 JST / 12/28 12:00 PM EST)](https://youtu.be/7DQcGDnhqmE)

Full reproducible evidence package for **The Load Test — Episode 09**: **78 isolated & dual-GPU hardware runs** across **5 power limits (`200W / 250W / 300W / 350W / 450W`)**, **4 distinct AI workloads**, **3 real Idle Compute Tax states**, and **1,543 rows of 1Hz `nvidia-smi` telemetry** (power, VRAM, temperature, core clock).

## Hardware & Transparency Disclosure
- **GPUs**: 2x NVIDIA RTX 3090 24GB (4-Link NV4 NVLink, `nvidia-smi -pl` locked cleanly per tier from 200W to 450W)
- **Host Platform**: Intel Core Ultra 7 270K Plus (24C), 96GB DDR5, 90% Gold PSU
- **Dual-Lens Power Accounting**: All GPU wattages & watt-hours (`Wh`) are **1Hz hardware-measured via `nvidia-smi`**. Wall-plug system estimates explicitly separate measured GPU power from documented platform overhead (`65W` host idle / `115W` host load divided by `0.90` Gold PSU efficiency) — zero hidden wall-meter faking.
- **Bit-Exact Determinism Proof**: Locking the RTX 3090 from `450W` down to `300W` produced **bit-for-bit identical SHA-256 outputs** on both 768p video (`43e8c257...`) and 1024px image (`97f4fc22...`) while cutting active GPU energy by **19%–36%** and dropping thermals by **10–12°C**.

## 1. The Idle Compute Tax (Real 1Hz Measured Dual-3090 Standby Power)
| Standby State | Measured Dual GPU | Est. Wall Power | Annual Wall kWh | Taiwan ($0.11) | US Avg ($0.186) | CA / Tokyo ($0.295) | Germany ($0.41) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bare Dual 3090 (No Model) | **38.96 W** | 115.51 W | 1011.9 kWh | $111.31/yr | $188.21/yr | $298.51/yr | $414.88/yr |
| `llama-server` Idle (30B GPU 0) | **66.84 W** | 146.49 W | 1283.3 kWh | $141.16/yr | $238.69/yr | $378.57/yr | $526.15/yr |
| `SGLang TP=2` (`--sleep-on-idle`) | **129.51 W** | 216.12 W | 1893.2 kWh | $208.25/yr | $352.14/yr | $558.49/yr | $776.21/yr |

## 2. The U-Shaped Power-Limit Curve (300W Sweeps All 4 Workloads)
Why `200W` actually wastes **more electricity** than `300W` on Ampere RTX 3090: GDDR6X + board static draw starves the SM clocks down to `570–750 MHz`, nearly doubling wall-clock runtime and inflating total `Wh` by **20%–34%**.

| Power Limit | SGLang 2x 4-Way (`tok/s` / `Wh/1M`) | llama.cpp 1x Glimmer 30B (`dec tok/s` / `Wh/1M`) | Tela 768p 5s Video (`wall s` / `Wh/clip`) | Tela Ideogram 4.6 1024px (`wall s` / `Wh/img`) | Peak Temp |
|---:|---|---|---|---|---:|
| **200W** | 81.2 tok/s · 1,322.5 Wh | 60.3 tok/s · 1,575.0 Wh | 71.4s · 3.93 Wh | 13.73s · 0.731 Wh | 60–63°C |
| **250W** | 123.9 tok/s · 1,104.9 Wh | 92.6 tok/s · 1,261.9 Wh | 48.8s · 3.30 Wh | 9.73s · 0.607 Wh | 65–68°C |
| **300W (Winner)** | **160.4 tok/s · 995.3 Wh** | **121.3 tok/s · 1,177.5 Wh** | **39.4s · 3.13 Wh** | **8.19s · 0.607 Wh** | **69–73°C** |
| **350W** | 178.7 tok/s · 1,068.1 Wh | 137.3 tok/s · 1,367.4 Wh | 36.6s · 3.33 Wh | 7.69s · 0.607 Wh | 73–78°C |
| **450W** | 189.2 tok/s · 1,224.0 Wh | 145.7 tok/s · 1,492.4 Wh | 34.0s · 3.86 Wh | 7.19s · 0.754 Wh | 79–85°C |

## Files Included
- `EP09-BENCHMARK-SUMMARY.csv` — 3-run median summary across all 78 runs
- `ep09_finops_full_model.json` — Full 2027 FinOps ledger (4 tariffs x 4 personas x 2 CapEx tiers x 80/20 hybrid routing)
- `raw_logs/telemetry_1hz.csv` — All 1,543 1Hz hardware power/VRAM/temp/clock rows
- `raw_logs/ep09_cases.jsonl` — Full per-run JSONL records
- `SHA256SUMS.txt` — Cryptographic checksums proving bit-exact output determinism across power limits
