# The Load Test — Official Benchmarks

Raw benchmark CSVs, startup flags, 1Hz GPU telemetry, and SHA256 verification manifests for **The Load Test** (`@theloadtest`) YouTube channel.

## Episodes

| Ep | Title | Hardware | Verification Bundle | Video |
|---|---|---|---|---|
| **EP01** | RTX 3090 vs MiniMax H3: ComfyUI v0.48.0 Native Spark vs Tela v0.5.18 | Single RTX 3090 (24GB, `sm_86`) | [`ep01-minimax-h3-rtx3090/`](./ep01-minimax-h3-rtx3090/) | [Watch EP01 (4K)](https://youtu.be/n9qmLDopb1c) |
| **EP02** | 15s → 60s Video Stitching on a Single RTX 3090 (4 Methods, 9 Configs) | Single RTX 3090 (24GB, `sm_86`) | [`ep02-60s-stitching-rtx3090/`](./ep02-60s-stitching-rtx3090/) | [Watch EP02 (4K · Premieres 2026-12-13)](https://youtu.be/OfT08heoLU0) |
| **EP03** | 480p 60s + Local AI Upscaler vs Native 768p (SeedVR2 vs FlashVSR+ vs Real-ESRGAN) | Single RTX 3090 (24GB, `sm_86`) | [`ep03-local-upscalers-rtx3090/`](./ep03-local-upscalers-rtx3090/) | [Watch EP03 (4K)](https://youtu.be/lvCGeD2Ggn8) |
| **EP04** | MiniMax H3 + pi-H3 1.5 on RTX 3090: 72 Clips, DWD vs VAE & 54.9s INT8 Sol-Attn | Single RTX 3090 (24GB, `sm_86`) | [`ep04-pi-h3-rtx3090/`](./ep04-pi-h3-rtx3090/) | [Watch EP04 (4K · Premieres 2026-12-19)](https://youtu.be/KTyrbi0HRQM) |
| **EP05** | Qwen4-35B-A3B on RTX 3090: 211 tok/s, 256K Context & Why SGLang Broke (69 Real Tests) | 1× / 2× 450W RTX 3090 (`NV4` NVLink) | [`ep05-qwen4-35b-a3b-rtx3090/`](./ep05-qwen4-35b-a3b-rtx3090/) | [Watch EP05 (4K · Premieres 2026-12-21)](https://youtu.be/EF4X2RIiwqA) |
| **EP06** | Tela Dev Rematch: 33.9s MiniMax H3 (`--spectral`) & Ideogram 4.6 in 3.7GB VRAM vs ComfyUI v0.49 (93 Runs) | Single RTX 3090 (24GB, 330W Cap) | [`ep06-tela-v0523-ideogram46-rtx3090/`](./ep06-tela-v0523-ideogram46-rtx3090/) | [Watch EP06 (4K · Premieres 2026-12-23)](https://youtu.be/TtIVp6qXhS4) |
| **EP07** | Meta Muse-Glimmer-1.5-30B vs Qwen4-35B-A3B vs Mistral NemoChonk-95B: Real 512K, 1M & One-Flag 6.2× Coding Comeback (35 Runs) | 1× / 2× 450W RTX 3090 (`NV4` NVLink) | [`ep07-glimmer15-qwen4-nemochonk95b-rtx3090/`](./ep07-glimmer15-qwen4-nemochonk95b-rtx3090/) | [Watch EP07 (4K · Premieres 2026-12-25)](https://youtu.be/JIRxqKXp90E) |
| **EP08** | Muse Glimmer 1.5 vs Qwen 3.8 27B on Dual RTX 3090: Same Engine, Abliterated & Vision Test (58 Runs) | 1× / 2× 450W RTX 3090 (`NV4` NVLink) | [`ep08-glimmer15-vs-qwen38-27b-dual-rtx3090/`](./ep08-glimmer15-vs-qwen38-27b-dual-rtx3090/) | [Watch EP08 (4K · Premieres 2026-12-27)](https://youtu.be/8qlAyS_5zkQ) |
| **EP09** | Local AI vs Cloud API Cost (2027): Dual RTX 3090 Power Bill vs Claude, GPT-6 & DeepSeek (78 Runs) | 1× / 2× 450W RTX 3090 (`NV4` NVLink · 200W–450W) | [`ep09-local-ai-vs-cloud-cost-rtx3090/`](./ep09-local-ai-vs-cloud-cost-rtx3090/) | [Watch EP09 (4K · Premieres 2026-12-29)](https://youtu.be/7DQcGDnhqmE) |
| **EP10** | Dual RTX 3090 Local AI Agent Test: Why the Slowest 220B Won (329 Trials + 1M Context & TCP Reconnect) | 2× RTX 3090 (`NV4` NVLink) · 96GB DDR5 | [`ep10-dual-3090-ai-agents-1m-context/`](./ep10-dual-3090-ai-agents-1m-context/) | [Watch EP10 (4K · Premieres 2026-12-31)](https://youtu.be/OHYEwKTXSQE) |
| **EP11** | Dual RTX 3090 DeepSeek Local: 400GB Model Cost 1.94 TB SSD Reads (282 Requests + 16K Speculative Sweep) | 2× RTX 3090 (`NV4` NVLink) · 96GB DDR5 · 970 EVO | [`ep11-dual-3090-400gb-deepseek-ssd-wall/`](./ep11-dual-3090-400gb-deepseek-ssd-wall/) | [Watch EP11 (4K · Premieres 2027-01-03)](https://youtu.be/QjBgP3c1Z3g) |

## Verification Policy
- **Single-clip speed comparisons** report **3-run medians** across separate seeds (any single-run reference is explicitly labeled in the CSV notes).
- **Full-length storyboard tests (e.g., EP02 60s stitching)** report complete end-to-end runs with frame-by-frame Python quantization.
- Failures, aborts, timeouts, and visual artifacts stay in the logs.
- Every episode directory publishes **both** the summary CSV, **raw logs & 1Hz GPU telemetry (`raw_logs/`)**, and **SHA256 output checksums (`SHA256SUMS.txt`)**.
