# EP02: 15s → 60s Video Stitching on a Single RTX 3090 (24GB)

Objective frame-by-frame benchmark of **4 long-form AI video stitching methods** (9 total configurations, 29 rendered clips + 6 stitched deliverables, **8,953 samples** of 1Hz `nvidia-smi` telemetry) running **MiniMax H3 (`minimax_h3_ref2va` & `minimax_h3_fl2va` int8_convrot)** via **Sfumato Tela v0.5.18** on **RTX 3090 24GB (`sm_86`)**.

> **Zero cherry-picking policy:** Every failure, plasticized texture drift, multi-window artifact ("centipede log"), and motion-interpolation ghost stays in the data and video.

---

## Hardware & Telemetry Summary

- **GPUs:** NVIDIA GeForce RTX 3090 (24GB VRAM, Ampere `sm_86`), each test worker pinned to a single isolated card (`CUDA_VISIBLE_DEVICES=0` or `1`), running concurrently across two identical-GPU Linux workstations (`stark-2` & `stark-3090`, Ubuntu + CUDA 12.8/13.0 + Tela `v0.5.18` ABI v5).
- **1Hz Telemetry (`n = 8,953` total samples, `8,441` loaded samples ≥50% util):**
  - Measured GPU Power: **299.9 W median** · 297.2 W mean · 333.4 W peak
  - Estimated Whole-System Power (Honest Disclosure): **~429.9 W** (299.9 W measured GPU + ~130 W platform estimate; no wall-plug meter)
  - Peak VRAM Across All Runs: **23,566 MiB** (Peak GPU Temp: **80.6°C**)

---

## Master Results Table (Normalized per 60s of Output Video)

| Method ID | Resolution | Wall / 60s Out | GPU-s / 1s Out | Peak VRAM | Est. Energy / 60s (US \$0.18 / EU \$0.35) | End ΔE (Max ΔE) | Sharpness Retention | Mean Seam SSIM (Min) | Flow Jerk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1A_HardCut_768p_12x5s** | `1344×768` | **36.44 min** | 34.60 s | 22,518 MiB | 0.261 kWh (\$0.047 / \$0.091) | **3.74** (14.51) | **93.2%** | 0.2375 (0.1736) | 1.148 |
| **1B_HardCut_480p_4x15s** | `832×480` | **15.52 min** | 14.64 s | 23,304 MiB | 0.111 kWh (\$0.020 / \$0.039) | 15.07 (18.89) | 76.5% | 0.2287 (0.1976) | 1.229 |
| **2A_FirstFrameChain_480p_4x15s** | `832×480` | **18.95 min** | 18.04 s | 23,304 MiB | 0.136 kWh (\$0.024 / \$0.048) | 11.72 (13.64) | 69.0% | 0.8176 (0.7923) | 0.295 |
| **2B_FirstFrameChain_768p_6x5s** | `1344×768` | **47.88 min** | 45.51 s | 22,624 MiB | 0.343 kWh (\$0.062 / \$0.120) | 12.44 (15.80) | **46.6%** | **0.8963** (0.8457) | 0.272 |
| **3A_SlidingWindow_480p_60s_Pin** | `832×480` | **17.87 min** | 17.65 s | 22,775 MiB | 0.128 kWh (\$0.023 / \$0.045) | **7.27** (10.47) | 522.1%* | 0.7310 (0.6521) | 0.309 |
| **3B_SlidingWindow_480p_60s_Average** | `832×480` | **17.13 min** | 17.02 s | 22,758 MiB | 0.123 kWh (\$0.022 / \$0.043) | 7.87 (14.28) | 296.8%* | 0.6560 (0.6208) | 0.766 |
| **3C_SlidingWindow_768p_20s_Pin** | `1344×768` | **50.69 min** | 50.42 s | 22,521 MiB | 0.363 kWh (\$0.065 / \$0.127) | 12.54 (13.06) | 116.8%* | 0.6427 (0.5004) | 0.295 |
| **4A_MotionInterp_480p_2x_30s** | `832×480` | **8.74 min** | 7.33 s | 23,304 MiB | 0.058 kWh (\$0.010 / \$0.020) | 4.22 (4.51) | 80.9% | N/A | 0.334 |
| **4B_MotionInterp_480p_4x_60s** | `832×480` | **5.07 min** | 3.67 s | 23,304 MiB | 0.031 kWh (\$0.006 / \$0.011) | 4.25 (4.56) | 82.1% | N/A | 0.168 |

*\*Note on Laplacian Sharpness >100% in Method 3:* Because latent sliding-window generation never suffers pixel-space re-encoding loss AND the camera pulls back into high-frequency pine-needle/branch textures, raw Laplacian variance rises rather than decays.

---

## Reproducible Copy-Paste Commands

### 1. Native Single-Command 60.4s (1,450 Frames) on One 24GB RTX 3090 (Method 3A / 3B)
```bash
# Requires Tela v0.5.18 + MiniMax H3 8-step Turbo LoRA + --cfg 1.0 --sampler euler
# Frame count MUST follow 17n + 5 (1,450 frames = 60.42s @ 24fps)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --lora minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --width 832 --height 480 --frames 1450 --steps 8 --cfg 1.0 --sampler euler \
  --window-frames 362 --window-overlap 34 --window-blend pin \
  --seed 201 --prompt "Continuous uninterrupted documentary tracking shot of a red fox..." \
  -o m3a_window_480p_60s_pin.mp4

# Swap --window-blend pin -> average for faster (1,034.8s vs 1,079.8s) dynamic framing with warmer color drift
```

### 2. Normalize Tela Audio Track (-14 LUFS)
```bash
ffmpeg -i raw.mp4 -c:v copy -af "loudnorm=I=-14:TP=-1.5:LRA=11" -c:a aac -b:a 192k -ar 48000 fixed.mp4
```

### 3. Method 4 Motion-Compensated Optical-Flow Stretch (4x CPU)
```bash
ffmpeg -i m1b_hardcut_480p_s01.mp4 \
  -vf "setpts=4.0*PTS,minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1" \
  -an -c:v libx264 -crf 16 -pix_fmt yuv420p ep02_m4b_interp_480p_4x_60s.mp4
```

---

## Files in This Verification Bundle

- `EP02-BENCHMARK-SUMMARY.csv` — Master ledger across all 9 methods (wall time, GPU-s/output-s, Peak VRAM in MiB, kWh, US/EU cost, ΔE, sharpness retention, seam SSIM, optical-flow jerk). *(Note: `22,775 MiB` = `22.24 GiB` binary / `23.88 GB` decimal.)*
- `EP02-QUANT-SUMMARY.csv` — Frame-by-frame objective OpenCV + scikit-image metrics.
- `SHA256SUMS.txt` — SHA256 hashes for all 29 raw rendered clips and 6 stitched outputs.
- [`raw_logs/`](./raw_logs/) — Complete sanitized worker logs (`runner_*.log`), per-run JSON outputs (`results_*.json`, `m4_timings.json`, `ep02_quant_report.json`), and all 8,953 rows of 1Hz `nvidia-smi` GPU power telemetry (`telemetry_*.csv`).
