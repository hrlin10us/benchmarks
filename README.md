# The Load Test — Official Benchmarks

Raw benchmark CSVs, startup flags, 1Hz GPU telemetry, and SHA256 verification manifests for **The Load Test** (`@theloadtest`) YouTube channel.

## Episodes

| Ep | Title | Hardware | Verification Bundle | Video |
|---|---|---|---|---|
| **EP01** | RTX 3090 vs MiniMax H3: ComfyUI v0.48.0 Native Spark vs Tela v0.5.18 | Single RTX 3090 (24GB, `sm_86`) | [`ep01-minimax-h3-rtx3090/`](./ep01-minimax-h3-rtx3090/) | [Watch EP01 (4K)](https://youtu.be/n9qmLDopb1c) |
| **EP02** | 15s → 60s Video Stitching on a Single RTX 3090 (4 Methods, 9 Configs) | Single RTX 3090 (24GB, `sm_86`) | [`ep02-60s-stitching-rtx3090/`](./ep02-60s-stitching-rtx3090/) | [Watch EP02 (4K · Premieres 2026-12-15)](https://youtu.be/OfT08heoLU0) |

## Verification Policy
- **Single-clip speed comparisons** report **3-run medians** across separate seeds (any single-run reference is explicitly labeled in the CSV notes).
- **Full-length storyboard tests (e.g., EP02 60s stitching)** report complete end-to-end runs with frame-by-frame Python quantization.
- Failures, aborts, timeouts, and visual artifacts stay in the logs.
- Every episode directory publishes **both** the summary CSV, **raw logs & 1Hz GPU telemetry (`raw_logs/`)**, and **SHA256 output checksums (`SHA256SUMS.txt`)**.
