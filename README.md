# The Load Test — Official Benchmarks

Raw benchmark CSVs, startup flags, 1Hz GPU telemetry, and SHA256 verification manifests for **The Load Test** (`@theloadtest`) YouTube channel.

## Episodes

| Ep | Title | Hardware | Verification Bundle | Video |
|---|---|---|---|---|
| **EP01** | RTX 3090 vs MiniMax H3: ComfyUI v0.48.0 Native Spark vs Tela v0.5.18 | Single RTX 3090 (24GB, `sm_86`) | [`ep01-minimax-h3-rtx3090/`](./ep01-minimax-h3-rtx3090/) | [Watch EP01 (4K)](https://youtu.be/n9qmLDopb1c) |

## Verification Policy
- Every main benchmark reports **3-run medians** across separate seeds (never cherry-picked single runs).
- Failures, timeouts, and artifacts stay in the logs.
- Every raw benchmark MP4 is hashed with SHA256 for independent reproducibility.
