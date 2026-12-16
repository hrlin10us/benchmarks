# EP04 — MiniMax H3 + pi-H3 1.5 on Single RTX 3090 (24GB)

Complete 72-render verification bundle for **The Load Test** (`@theloadtest`) EP04: testing LakonLab's **pi-H3 1.5** (2-step / 4-step pi-Flow v2 + DWD decoder-less pixel prediction), 4 attention backends, 15.1-second (362-frame) endurance drift, prompt format sensitivity, and a 10-genre 20-clip first-pass keeper rate audit on consumer 24GB RTX 3090 cards.

## Hardware & Software Lock
- **OS & Driver**: Ubuntu Linux · NVIDIA Driver `620.73.04`
- **ComfyUI**: `v0.49.0` + `ComfyUI-piFlow` + `Lakonik/pi-H3` (v1.5 INT8 ConvRot adapters)
- **Base Weights**: `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, `minimax_h3_video_vae_int8_convrot.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`
- **Nodes**:
  - `stark-2` (RTX 3090 GPU 0 @ `300W` power cap; GPU 1 @ `250W` cap used only for M5 4-step batch throughput): M1, M2, M4, M5 (`54` clips)
  - `stark-3090` (RTX 3090 GPU 0 @ `330W` power cap, 0% sibling GPU): M3 15.1s (`18` clips)
- **Zero OOM crashes**: `72 / 72` complete renders succeeded.

## Headline Warm-Median Results (1344×768, 24 fps, Synced 32kHz Audio)

### Module 1 — 6 Acceleration Pipelines (5.17s / 124f, Spark-Attn 20%)
| Pipeline | Cold (s42) | Warm Median (s43–45) | Speedup vs PDD 8s | Peak VRAM | Sharpness (Lap Var) | Luma Flicker |
|---|---:|---:|---:|---:|---:|---:|
| PDD 8-Step + Video VAE (Baseline) | `177.54s` | `158.48s` | `1.00x` | `23,895 MiB` | `211.6` | `1.007` |
| Turbo v4 8-Step + Video VAE (**Avoid**) | `177.08s` | `158.46s` | `1.00x` | `23,895 MiB` | `140.5` | `1.018` |
| pi-H3 4-Step + Video VAE | `111.27s` | `92.52s` | `1.71x` | `24,055 MiB` | `331.0` | `0.855` |
| **pi-H3 4-Step + DWD (No Video VAE)** | `82.43s` | **`75.30s`** | **`2.10x`** | `23,905 MiB` | `262.2` | `0.882` |
| pi-H3 2-Step + Video VAE* | `64.33s` | `52.96s` clean / `56.71s` 3-seed | `2.99x` | `23,959 MiB` | `171.8` | `0.824` |
| **pi-H3 2-Step + DWD (No Video VAE)** | `59.68s` | **`39.84s`** | **`3.98x`** | `23,905 MiB` | `142.1` | `0.666` |

> *Transparency Note*: During M1 `pi_2step_vae` warm Seeds 44 & 45, sibling GPU 1 on `stark-2` briefly spiked (`other_gpu_max_util_pct` = 98–99%), adding ~4–5s PCIe contention. We report both the clean zero-interference Seed 43 run (`52.96s`) and the raw 3-seed median (`56.71s`). All other timing baselines (`pdd_8step`, `turbo_8step`, `m2`, `m3`, `m4`) ran with `other_gpu_max_util_pct <= 1.0%`.

### Module 2 — Attention Backends on pi-H3 4-Step DWD (5.17s, Seed 43 Warm)
| Attention Backend | Cold (s42) | Warm (s43) | Speedup vs Dense | Sharpness | Luma Flicker |
|---|---:|---:|---:|---:|---:|
| Full Dense (no patch) | `121.66s` | `113.65s` | `1.00x` | `291.9` | `0.519` |
| ComfyUI Spark-Attn (`keep_percent=20.0`) | `82.43s` | `75.30s` | `1.51x` | `262.2` | `0.882` |
| **Kijai BF16 SolAttn** (`dense_blocks=0-1`, `tau=1.0`) | `91.46s` | **`70.85s`** | `1.60x` | **`277.0`** | **`0.398`** |
| **ComfyUI Native INT8 Sol-Attn** (`dense_blocks=0, 1`, `tau=1.0`) | `67.44s` | **`54.87s`** | **`2.07x`** | `233.2` | `0.747` |

### Module 3 — 15.1s (362-Frame) Endurance on Single 330W RTX 3090 (`stark-3090`)
| Config | Cold (s42) | Warm Median | Speedup vs PDD 8s | Peak VRAM | Active GPU Power |
|---|---:|---:|---:|---:|---:|
| 768p 15.1s · PDD 8-Step + VAE | `539.21s` | `531.97s` (`8:52`) | `1.00x` | `23,992 MiB` | `316.9W` |
| 768p 15.1s · pi-H3 4-Step + VAE | `295.09s` | `289.57s` (`4:50`) | `1.84x` | `23,957 MiB` | `317.1W` |
| **768p 15.1s · pi-H3 4-Step + DWD** | `261.29s` | **`254.26s`** (`4:14`) | **`2.09x`** | `23,972 MiB` | `316.9W` |
| 768p 15.1s · pi-H3 2-Step + DWD | `139.21s` | `136.15s` (`2:16`) | `3.91x` | `23,962 MiB` | `316.7W` |
| 480p 15.1s · pi-H3 2-Step + DWD (Draft) | `69.34s` | **`56.98s`** (`0:57`) | `9.34x` | `23,908 MiB` | `295.0W` |

### Module 4 & 5 Highlights
- **Module 4 (Prompt Format Trap)**: Replacing MiniMax's structured `integrated_multimodal_description` / `overall_soundscape` / `non_diegetic_music` template with a casual 1-sentence prompt dropped sharpness from **`262.2` → `121.9`** (4-step DWD, Seed 43) and **`142.1` → `94.2`** (2-step DWD).
- **Module 5 (10-Genre 20-Clip Audit)**: Cross-checked via local 27B VLM (`m5_vlm_audit.json`) + human review of `audit_M5_2step_dwd.jpg` & `audit_M5_4step_dwd.jpg`. Realistic first-pass commercial B-roll keeper rate: **60–70%**. Notably, the rainy Shinjuku neon sign `"OPEN 24H"` rendered with zero garbled text even in 2 steps, whereas high-frequency props (whisky bottle label, GPU shroud) occasionally triggered tiny gibberish text in 4-step.

## Bundle Contents
- `EP04-BENCHMARK-SUMMARY.csv` — All 72 completed renders with timings, peak VRAM, active power, temperature, sharpness, flicker, audio loudness, and SHA-256 hashes.
- `SHA256SUMS.txt` — Exact SHA-256 verification checksums for all 72 output `.mp4` files.
- `ep04_bench.py` — Exact ComfyUI API runner and workflow builder used for all 5 modules.
- `m5_vlm_audit.json` — Raw structured JSON from local 27B VLM first-pass audit across all 20 M5 clips.
- `raw_logs/` — Raw per-run `.jsonl` logs (`M1–M5`) and `metrics_stark2_m1_m2_m4.json`.
- `audit_imgs/` — Full-resolution comparison & 300% crop sheets (`M1`, `M2`, `M3` 15.1s drift, `M4` prompt trap, `M5` 2-step & 4-step 10-genre walls).
