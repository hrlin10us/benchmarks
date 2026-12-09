# EP01: RTX 3090 vs MiniMax H3 — ComfyUI v0.48.0 Native Spark vs Tela v0.5.18

Public verification bundle for **The Load Test — EP01** (2026-12-10).

## Hardware & Software Test Card
- **Host**: `stark-2` (Ubuntu Linux, Intel Core Ultra 9 285K, 60 GB RAM)
- **GPU (Isolated Single Card)**: NVIDIA GeForce RTX 3090 24GB (`CUDA_VISIBLE_DEVICES=0`, Ampere `sm_86`, GPU 1 idle during all timed runs)
- **Driver / CUDA / PyTorch**: NVIDIA `620.73.04` / CUDA `13.0` / PyTorch `2.11`
- **Engines Tested**:
  - `ComfyUI v0.47.0` (commit `8d7afe0b9`, dense baseline)
  - `ComfyUI v0.48.0` (commit `ac13bed71`, native `BlockSparseAttention` `spark-attn`, `keep_percent=20.0`, `sink_conditioning=exact_kv_and_rows`, `comfy-kitchen 0.2.43`)
  - `Tela v0.5.18` (ABI v5, dense `spark=off` & Spark `top-k 20% + 2 dense steps`, with & without 8-step Turbo LoRA)
- **Weights**: `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`

## Key Results (3-Run Medians)
| Workload | ComfyUI v0.47 Dense (Safe) | ComfyUI v0.48 Native Spark (Safe) | Tela v0.5.18 Dense (`spark=off`) | Tela v0.5.18 Spark (`lora=none`) | Tela v0.5.18 Spark + Turbo LoRA (No `--ref`) |
|---|---:|---:|---:|---:|---:|
| **5s 768p (`1344×768`, 124f, 8 steps)** | `320.8 s` *(default: `276.6 s`)* | **`175.85 s`** (`-45.2%`) | `188.2 s` *(wall `196.3s`)* | `136.6 s` *(batch-10: `132.5s`)* | **`124.5 s`** *(zero bleed)* |
| **15s 480p (`832×480`, 362f, 8 steps, same prompt)** | `384.1 s` | **`202.25 s`** (`-47.4%`) | — | **`155.2 s`** *(wall `164.6s`)* | — |

## Key Findings & Fixes
1. **15s Freeze Fix**: Use `362` frames (`17n+5`, not `360`), `832×480`, and `--disable-pinned-memory --fp16-intermediates` (disable those flags for 5s clips to avoid a `16%` slowdown).
2. **Tela Color Bleed Root Cause**: Running 8 steps with `lora=none` + `--ref` caused bright blue/orange bleed on the fox; adding `--lora minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` removed 100% of artifacts and sped up inference to `131.5 s` (`124.5 s` without unused `--ref`).
3. **Audio Normalization**: ComfyUI v0.48 15s (`exact_kv_and_rows`) measured `-19.3 dB` mean / `-5.1 dB` max; Tela on the exact same prompt measured `-26.8 dB` mean (`-35.3 dB` without explicit audio cues). Pipe Tela exports through `ffmpeg -af loudnorm=I=-14:TP=-1.5:LRA=11`.
4. **10-Clip First-Pass Hit Rate & Cost**: `7/10` usable (`70%`), `23.05 min` wall-clock total → `38.2 wall-min` per 1 minute of usable 768p B-roll. GPU 0 median power `298.4 W` (`288.7 W` mean, `3,423` 1Hz samples; est. ~`420 W` whole-system) → ~`$0.05` US / `$0.09` EU / `$0.04–$0.06` Tokyo–Taipei per usable minute.

## Files in This Release
- [`EP01-BENCHMARK-SUMMARY.csv`](./EP01-BENCHMARK-SUMMARY.csv)
- [`SHA256SUMS.txt`](./SHA256SUMS.txt)
