# EP03: 480p 60s + Local AI Video Upscalers vs. Native 768p on RTX 3090 (24GB)

Objective single-GPU benchmark comparing **5 local video upscaling pipelines** across **18 rendered clips + 3 documented OOM failures** (15.08s / 362 frames and full 60.42s / 1,450 frames) against **native 768p MiniMax H3** renders from EP02 on **NVIDIA GeForce RTX 3090 (24GB, `sm_86`)**.

> **Zero cherry-picking & apples-to-apples discipline:** Every OOM failure (FlashVSR+ untiled 24GB VRAM OOM, SeedVR2 60 GiB host RAM OOM), Laplacian metric pitfall, 300% fur over-striation artifact, and upstream PyTorch 2.11 bug patch stays in the dataset, CSVs, and raw logs.

---

## Hardware & Telemetry Summary

- **GPUs:** NVIDIA GeForce RTX 3090 (24GB VRAM, `sm_86`), every upscaler pinned to a single isolated card (`CUDA_VISIBLE_DEVICES=0` or `1`) across two dual-3090 Linux workstations (`60 GiB` host RAM on `stark-2` for Lanczos / GAN / ComfyUI SeedVR2; `96 GiB` host RAM on `stark-3090` for FlashVSR+ v1.1).
- **Software:** Ubuntu Linux · PyTorch `2.11.0+cu130` · ComfyUI `v0.48.0` (native `seedvr2_3b_int8_convrot.safetensors` + `seedvr2_ema_vae_fp16.safetensors`) · `FlashVSR+ v1.1` (with 4-hunk minimal patch in `raw_logs/flashvsr_plus_pytorch211_3090.patch`) · `Real-ESRGAN x4plus` & `4x-UltraSharp` (FP16 Spandrel) · `ffmpeg` Lanczos.
- **1Hz Telemetry (`n = 11,584` total samples, `9,300` loaded samples ≥50% util):**
  - Measured GPU Power: **298.8 W median** · 288.8 W mean · 334.4 W peak
  - Estimated Whole-System Power (Honest Disclosure): **~428.8 W** (298.8 W measured GPU + ~130 W platform estimate; no wall-plug meter)
  - Peak VRAM Observed: **23,962 MiB** (`23.4 GiB`) · Peak Temp: **80.9°C**

---

## 1. Full 60.4s Pipeline Ledger (480p 60s Sliding Window `17.13 min` + Local 2× Upscaler vs. Native 768p)

*All spatial sharpness (`Laplacian`, `Tenengrad Edge`) and adjacent-frame (`dt = 1/24s`) optical-flow flicker metrics are measured on a **unified `1344×768` canvas** for strict apples-to-apples comparison.*

| Pipeline | Output Res | Upscale Wall | End-to-End 60s (incl. 17.13m 480p) | vs. Native 768p HardCut (`36.44m`) | vs. Native 768p SW (`50.69m`) | Edge Sharpness | Fidelity SSIM | Color ΔE | Adj-Frame Flicker |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Native 480p 60s SW (Input)* | `832×480` | — | 17.13 min | -53.0% | -66.2% | 16.77 | 0.9980 | 0.34 | 3.721 |
| *Ref: Native 768p HardCut (EP02 1A)* | `1344×768` | — | **36.44 min** | 0.0% | -28.1% | 33.28* | — | — | 2.045* |
| *Ref: Native 768p SW (EP02 3C)* | `1344×768` | — | **50.69 min** | +39.1% | 0.0% | 35.90* | — | — | 2.795* |
| **Lanczos 2× (CPU)** | `1664×960` | 0.10 min (`5.98s`) | **17.23 min** | -52.7% | -66.0% | 16.51 | 0.9954 | 0.92 | 3.696 |
| **Real-ESRGAN x4plus 2× (GAN)** | `1664×960` | 12.70 min (`762.15s`) | **29.83 min** | -18.1% | -41.2% | 18.32 | 0.9756 | 2.34 | 4.060 |
| **4x-UltraSharp 2× (GAN)** | `1664×960` | 12.79 min (`767.18s`) | **29.92 min** | -17.9% | -41.0% | 16.61 | **0.9899** | **1.83** | **3.738** |
| **FlashVSR+ v1.1 2× (`tiny-long`)** | `1664×960` | **15.37 min (`921.93s`)** | **32.50 min** | **-10.8%** | **-35.9%** | **28.48** | 0.8823 | 3.66 | 4.981 |
| **SeedVR2 3B INT8 2× (4×15s `lab`)** | `1664×960` | 28.04 min (`1682.37s`) | **45.17 min** | +24.0% | -10.9% | 25.41 | 0.9256 | 2.72 | 4.532 |
| **FlashVSR+ v1.1 4× (`tiny-long`)** | `3328×1920` | 39.63 min (`2377.59s`) | **56.76 min** | +55.8% | +12.0% | 25.56 | 0.9298 | 3.28 | 4.349 |

*\*Native 768p reference sharpness/flicker measured on EP02 `m1a_hardcut_768p_s01.mp4` (5s) and `m3c_window_768p_20s_pin.mp4` (20s).*

---

## 2. Clean 15.1s (362 Frames) Head-to-Head + Ablations

| Method | Output Res | Wall Time | Throughput | Peak VRAM | Edge Sharpness | Laplacian | Fidelity SSIM | Color ΔE | Adj-Frame Flicker |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lanczos 2×** | `1664×960` | 1.55 s | 233.5 fps | CPU | 22.50 | 21.8 | 0.9950 | 0.98 | 1.934 |
| **FlashVSR+ v1.1 2× (`tiny`, untiled)** | `1664×960` | *OOM @ 78.8s* | — | **>24,145 MiB** | — | — | — | — | — |
| **FlashVSR+ v1.1 2× (`tiny` + tiled)** | `1664×960` | **139.03 s** | **2.60 fps** | 6,555 MiB | **36.06** | **412.0** | 0.9060 | 3.32 | 2.663 |
| **Real-ESRGAN x4plus 2×** | `1664×960` | 190.14 s | 1.90 fps | 3,156 MiB | 24.52 | 150.5 | 0.9778 | 2.34 | 2.247 |
| **4x-UltraSharp 2×** | `1664×960` | 193.06 s | 1.88 fps | 3,156 MiB | 23.93 | 103.3 | **0.9884** | **1.91** | 2.115 |
| **SeedVR2 3B INT8 2× (`color_fix=lab`)** | `1664×960` | 426.04 s | 0.85 fps | 16,044 MiB | **35.56** | 240.1 | 0.9286 | 3.08 | 2.641 |
| **SeedVR2 3B INT8 2× (`color_fix=none`)** | `1664×960` | *14.62 s (cached)* | *ablation* | 16,044 MiB | 36.12 | 245.8 | 0.9174 | **4.13** | 2.840 |
| **FlashVSR+ v1.1 4× (`tiny` TCDecoder)** | `3328×1920` | **416.88 s** | **0.87 fps** | 14,448 MiB | 33.30 | 352.3 | 0.9411 | 2.95 | 2.540 |
| **FlashVSR+ v1.1 4× (`full` Wan2.1 VAE)** | `3328×1920` | **1,675.56 s** | 0.22 fps | 22,538 MiB | 34.56 | 403.5 | 0.9376 | 3.06 | 2.585 |

---

## 3. Critical Engineering Pitfalls & Fixes Verified on RTX 3090

1. **Why Raw Laplacian Lies (300% Crop Proof):** FlashVSR+ 15s 2× scores `412.0` Laplacian vs. SeedVR2's `240.1`, yet 300% fur inspection reveals speckled/stippled micro-noise and background pine-needle shimmer on FlashVSR+ 2×, whereas SeedVR2 3B INT8 reconstructs true directional fur strands. Conversely, on the softer 60s sliding-window tail (50s mark), SeedVR2 hallucinates regular fingerprint-like fur striations while FlashVSR+ 2× stays naturally plush.
2. **FlashVSR+ `full` Wan 2.1 VAE Is a 4.02× Time Trap:** `4C` took **1,675.56s** vs. `4B` (`tiny` TCDecoder) **416.88s** for visually indistinguishable 300% pixels and slightly worse SSIM (`0.9376` vs. `0.9411`). Always stick to `tiny` / `tiny-long` on 24GB GPUs.
3. **SeedVR2 60 GiB Host RAM Ceiling in ComfyUI:** ComfyUI `LoadVideo` + `ResizeImageMaskNode` keeps full uncompressed float32 RGB tensors in host RAM. On a 60 GiB RAM machine, both single-shot 60.4s 2× (`1,450f × 1664×960`) and 15s 4× (`362f × 3328×1920`) trigger the Linux OOM-killer. Chunking 60s into `4×15s` with `--cache-none` completes cleanly in `1,682.37s` (28.04 min) at `16,044 MiB` peak VRAM. Always enable `color_fix=lab` (cuts ΔE from `4.13` down to `3.08`).
4. **4 Upstream FlashVSR+ Bugs Patched for PyTorch 2.11+cu130 (`raw_logs/flashvsr_plus_pytorch211_3090.patch`):**
   - `wan_video_dit.py`: External `sageattention` sm80 op fails CUDA tensor check under PyTorch 2.11+cu130; disable external `SAGE_ATTN_AVAILABLE` so short CrossAttention uses native PyTorch SDPA (leaving core Triton `sparse_sageattn` untouched).
   - `run.py`: Initialize `temp_name = None` when `--tiled-dit` is used with `mode="tiny"` / `"full"`, and guard `return final_output, _fps` for `mode="tiny-long"` (avoids `TypeError: 'bool' object is not subscriptable`).
   - `flashvsr_tiny_long.py`: Un-indent `LQ_proj_in.clear_cache()`, `TCDecoder.clean_mem()`, and `offload_model()` out of the per-chunk loop (fixes `The size of tensor a (2048) must match the size of tensor b (1024)` crash on chunk 2).

---

## 4. Verification Files Included

- `EP03-BENCHMARK-SUMMARY.csv` — Master 21-row ledger (18 completed renders + 3 documented OOMs, timings, end-to-end 60s math, VRAM, kWh & US/EU electricity estimates).
- `EP03-QUANT-SUMMARY.csv` — Full 22-row unified `1344×768` & adjacent-frame (`dt=1/24s`) quantitative audit (4 native references + 18 upscaled renders).
- `SHA256SUMS.txt` — Cryptographic SHA-256 checksums for all 18 rendered video clips.
- `raw_logs/` — Sanitized worker logs, ComfyUI logs, JSON outputs, 4× 1Hz `nvidia-smi` telemetry CSVs (`n = 11,584` rows), and `flashvsr_plus_pytorch211_3090.patch`.

**Video:** [Watch EP03 in 4K on YouTube (Premieres 2026-12-16 12:00 PM EST)](https://youtu.be/lvCGeD2Ggn8) (`The Load Test · @theloadtest`)
