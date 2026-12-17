# EP06 — Tela Dev Challenged Us After EP01: Retesting Tela v0.5.23 (`--spectral`, `pi-H3 1.5` DWD, Latent Upscaler) + Ideogram 4.6 Dev vs ComfyUI v0.49 on Isolated RTX 3090

> **Channel**: [The Load Test (@theloadtest)](https://www.youtube.com/@theloadtest)  
> **YouTube Episode**: [Watch EP06 in 4K (Premieres 2026-12-23 02:00 JST / 12/22 12:00 EST)](https://youtu.be/TtIVp6qXhS4)  
> **Test Date**: 2026-12-17 / 2026-12-18 (JST)  
> **Hardware**: Isolated Single **NVIDIA GeForce RTX 3090 (24 GB)** locked at `330W` power cap (`CUDA_VISIBLE_DEVICES=0`, GPU 1 idle at `0%` / `14 MiB`) · 1Hz `nvidia-smi` telemetry

## Background
Three days after our [EP01 MiniMax H3 benchmark](../ep01-minimax-h3-rtx3090/), a Tela developer (`@fra4897`) commented:
> *"tela dev here, we are continuely fixed bug and improve perfromances, we shipped ideogram as well for you to try :)"*

We accepted the retest and executed **93 isolated automated runs** across two battlefields on the exact same 330W RTX 3090:
- **Battlefield A (33 runs)**: MiniMax H3 & LakonLab `pi-H3 1.5` DWD — comparing **Tela v0.5.18** vs **Tela v0.5.23 (`cu134`, `sm_86`)** including `--spectral on` (coarse-to-fine DCT diffusion), `--spark-reblock-reuse`, FP16 VAE decode, 15s 362-frame clips, and `--latent-upscaler` 2× 3D Conv lift.
- **Battlefield B (60 runs)**: **Ideogram 4.6 Dev (9.3B + Qwen3-VL-8B)** — comparing **Tela v0.5.23 CLI (cold)** vs **Tela v0.5.23 `serve` (warm HTTP)** vs **ComfyUI v0.49.0 (PyTorch 2.11+cu130, `Ideogram4Scheduler(steps=12, mu=1.25, std=2.25, alpha=0.25)`)**, plus the **`--vram-budget` 24GB → 4GB streaming ladder**, **BF16 vs INT8_ConvRot**, and a **4-turn iterative local-edit Snapback pixel-drift audit**.

---

## Key Headline Results

### Battlefield A: MiniMax H3 & `pi-H3 1.5` Video + Audio (Single 330W RTX 3090)

| Group | Engine & Settings | Res / Frames | n | Engine Median | Wall Median | DiT Median | Peak VRAM | Sharpness (Lap Var) | Audio Mean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| M1 Baseline | Tela **v0.5.18** + 8s Turbo + Spark | 1344×768 / 124f | 3 | `122.22s` | `126.08s` | `104.38s` | `23,343 MiB` | `89.54` | `-25.9 dB` |
| M1 Default | Tela **v0.5.23** + 8s Turbo + Spark | 1344×768 / 124f | 3 | `115.66s` | `124.58s` | `104.82s` | `22,868 MiB` | `87.03` | `-24.7 dB` |
| M1 Reblock | Tela **v0.5.23** + `--spark-reblock-reuse on` | 1344×768 / 124f | 3 | `115.49s` | `119.29s` | `104.94s` | `23,387 MiB` | `87.03` | `-24.7 dB` |
| M1 VAE FP16 | Tela **v0.5.23** + `--quant vae-video-dec=fp16` | 1344×768 / 124f | 2 | `124.04s` | `127.96s` | `104.92s` | `23,387 MiB` | `88.44` | `-23.5 dB` |
| **M1 Spectral** | **Tela v0.5.23 + Spark + `--spectral on`** | **1344×768 / 124f** | **3** | **`67.75s`** | **`71.66s`** | **`57.16s`** | **`23,367 MiB`** | **`103.34`** | **`-24.7 dB`** |
| M2 Dense | Tela v0.5.23 + `pi-H3 1.5` 4s DWD (Dense) | 1344×768 / 124f | 3 | `82.63s` | `92.11s` | `80.59s` | `23,595 MiB` | `91.57` | `-13.1 dB` |
| M2 Spark | Tela v0.5.23 + `pi-H3 1.5` 4s DWD + Spark | 1344×768 / 124f | 3 | `54.90s` | `63.79s` | `52.74s` | `23,721 MiB` | `85.44` | `-13.1 dB` |
| **M2 Record** | **Tela v0.5.23 + `pi-H3 1.5` 4s DWD + Spark + `--spectral on`** | **1344×768 / 124f** | **3** | **`33.96s`** | **`42.76s`** | **`31.73s`** | **`23,719 MiB`** | **`73.70`** | **`-12.5 dB`** |
| M2 2-Step | Tela v0.5.23 + `pi-H3 1.5` 2s DWD + Spark | 1344×768 / 124f | 2 | `34.62s` | `42.04s` | `31.41s` | `24,039 MiB` | `50.86` *(softer)* | `-15.8 dB` |
| M3 15s Old | Tela **v0.5.18** + 8s Turbo + Spark (15.1s) | 832×480 / 362f | 2 | `143.06s` | `147.66s` | `127.22s` | `24,011 MiB` | `231.05` | `-41.3 dB` |
| M3 15s New | Tela **v0.5.23** + 8s Turbo + Spark (15.1s) | 832×480 / 362f | 2 | `142.04s` | `146.23s` | `127.85s` | `24,051 MiB` | `223.88` | `-39.0 dB` |
| **M3 15s Spec** | **Tela v0.5.23 + Spark + `--spectral on` (15.1s)** | **832×480 / 362f** | **2** | **`79.03s`** | **`83.19s`** | **`68.51s`** | **`23,492 MiB`** | **`305.34`** | **`-28.8 dB`** |
| M3 Draft Lift | Tela v0.5.23 + `--latent-upscaler` 3D Conv 2× | 672×384→1344×768 | 2 | `22.97s` | `30.20s` | `11.00s` | `21,776 MiB` | `52.76` *(draft)* | `-12.6 dB` |

### Battlefield B: Ideogram 4.6 Dev (9.3B + Qwen3-VL-8B)

#### M4 Head-to-Head Speed & Typography (8 Prompts × 2 Resolutions, INT8_ConvRot)
- **Typography Accuracy**: **8/8 (100%, 0 typos)** on both **Tela v0.5.23** and **ComfyUI v0.49.0** across all 16 tested images.
- **Tela v0.5.23 `serve` (Warm HTTP)**: **`5.94s`** median @ `1024×1024` (1st req `9.89s`), **`5.87s`** median @ `1344×768` (`18.3 GiB` resident) — **`1.24×` / `1.19×` faster than ComfyUI v0.49.0**.
- **ComfyUI v0.49.0 (Warm HTTP)**: **`7.37s`** median @ `1024×1024` (1st req `12.07s`), **`7.02s`** median @ `1344×768` (`18.1 GiB` resident).
- **Tela v0.5.23 CLI (Cold One-Shot)**: **`7.92s`** median @ `1024×1024` (`10.1 GiB` peak VRAM — 44% less VRAM than warm servers).

#### M5 BF16 vs INT8 & `--vram-budget` Streaming Ladder (`1024×1024`, Seed 42)
| Config | Wall Time | Engine Time | DiT Time | Peak VRAM | Sharpness |
|---|---:|---:|---:|---:|---:|
| BF16 Native (`ideogram_4.6_bf16`) | `16.68s` / `15.99s` | `16.36s` | `9.16s` | `18,814 MiB` | `372.65` |
| INT8 `--vram-budget 24gb` | `7.92s` | `7.57s` | `5.73s` | `10,064 MiB` | `361.26` |
| INT8 `--vram-budget 12gb` | `7.91s` | `7.59s` | `5.73s` | `10,162 MiB` | `361.26` |
| INT8 `--vram-budget 8gb` | `9.06s` | `8.73s` | `7.16s` | `7,518 MiB` | `361.26` |
| INT8 `--vram-budget 6gb` | `9.75s` | `9.41s` | `8.03s` | `5,486 MiB` | `361.26` |
| **INT8 `--vram-budget 4gb`** | **`10.31s`** | **`9.98s`** | **`8.76s`** | **`3,708 MiB` (`3.62 GiB`)** | **`361.26`** |

#### M6 4-Turn Iterative Local Edit Pixel-Drift Audit (Untouched Left 42% Region)
| Turn | Tela `--snapback on` | ComfyUI `Ideogram46Snapback` | Tela `--snapback off` |
|---|---|---|---|
| Turn 1 (Red → Matte Black Mug) | **`100.00%` exact-0** (`99.99 dB`, `0.000 MAE`) | **`100.00%` exact-0** (`99.99 dB`, `0.000 MAE`) | `0.82%` (`39.03 dB`, `2.285 MAE`) |
| Turn 2 (Print `LOAD TEST` Coaster) | **`100.00%` exact-0** (`99.99 dB`, `0.000 MAE`) | **`100.00%` exact-0** (`99.99 dB`, `0.000 MAE`) | `0.87%` (`35.16 dB`, `3.128 MAE`) |
| Turn 3 (Add Watch — Model Erased Laptop!) | `63.02%` (`18.70 dB`, `10.884 MAE`) | `71.65%` (`23.70 dB`, `5.726 MAE`) | `0.02%` (`18.46 dB`, `14.058 MAE`) |
| Turn 4 (Copper Coaster Engraving) | `63.02%` (`18.70 dB`, `0.000` new drift) | `71.65%` (`23.70 dB`, `0.000` new drift) | `0.00%` (`18.39 dB`, `15.122 MAE`, sharp `450`) |

> **Root Cause Note (Turn 3)**: Snapback uses a blurred RGB difference mask (`change_threshold=15.0`). When the base diffusion model accidentally erased the silver laptop on the left desk during Turn 3, the large RGB delta exceeded `15.0`, causing Snapback to treat the accidental deletion as intentional. Production takeaway: always keep Snapback ON to stop VAE re-encoding drift, and pass an explicit mask whenever adding complex new objects.

---

## Included Verification Artifacts
- [`EP06-BENCHMARK-SUMMARY.csv`](./EP06-BENCHMARK-SUMMARY.csv) — All 93 verified benchmark rows (timing, VRAM, 1Hz power/thermal, sharpness, audio dB, Snapback pixel-drift metrics, SHA256 hashes).
- [`SHA256SUMS.txt`](./SHA256SUMS.txt) — 93 cryptographic file hashes for every generated MP4 & PNG output.
- [`ep06_raw_logs_and_telemetry.tar.gz`](./ep06_raw_logs_and_telemetry.tar.gz) — Sanitized raw JSONL run logs + 1Hz `nvidia-smi` telemetry CSVs.
