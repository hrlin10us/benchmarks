#!/usr/bin/env python3
"""Generate 10 deterministic, machine-verifiable multimodal VLM benchmark images for EP08.

Tasks mirror real local-AI engineering & YouTube Gate-14 QA workloads:
  V01: nvidia-smi terminal capture (identify highest-power GPU, exact VRAM & temp)
  V02: CUDA OOM traceback screenshot (identify exact file, line number, missing GiB)
  V03: High-density 4-model benchmark table (read exact tok/s & winner)
  V04: Context-vs-Prefill decay line chart (identify exact crossover & drop ratio)
  V05: Multi-bar throughput comparison chart (identify exact 4-way aggregate winner)
  V06: FinOps break-even curve chart (read exact break-even M tokens/mo vs Claude)
  V07: Clean 4K video QA frame (verify NO layout overlap / NO truncation)
  V08: Broken 4K video QA frame (detect intentional overlapping text / bottom-right timestamp collision!)
  V09: System architecture routing diagram (trace exact port & failover path)
  V10: Trilingual (EN + ZH-TW + JA) hardware spec badge (exact OCR extraction)
"""
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "vlm_bench_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int, mono: bool = False, cjk: bool = False):
    candidates = []
    if cjk:
        candidates += [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "C:/Windows/Fonts/msjhbd.ttc",
            "C:/Windows/Fonts/msjh.ttc",
            "C:/Windows/Fonts/meiryo.ttc",
        ]
    if mono:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "C:/Windows/Fonts/consolab.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ]
    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def save(img: Image.Image, name: str) -> str:
    p = OUT_DIR / name
    img.save(p, "PNG")
    return name


def make_v01():
    img = Image.new("RGB", (1280, 720), "#0E1116")
    d = ImageDraw.Draw(img)
    f_hdr = load_font(26, mono=True)
    f_txt = load_font(22, mono=True)
    d.rectangle([30, 30, 1250, 690], outline="#30363D", width=2)
    d.text((55, 50), "bench@lab-node-01:~$ nvidia-smi", fill="#58A6FF", font=f_hdr)
    lines = [
        "+-----------------------------------------------------------------------------------------+",
        "| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |",
        "+-----------------------------------------+------------------------+----------------------+",
        "| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |",
        "| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |",
        "+=========================================+========================+======================+",
        "|   0  NVIDIA GeForce RTX 3090        Off |   00000000:01:00.0 Off |                  N/A |",
        "| 68%   71C    P2            418W /  450W |   22416MiB /  24576MiB |     99%      Default |",
        "+-----------------------------------------+------------------------+----------------------+",
        "|   1  NVIDIA GeForce RTX 3090        Off |   00000000:08:00.0 Off |                  N/A |",
        "| 74%   79C    P2            442W /  450W |   23104MiB /  24576MiB |    100%      Default |",
        "+-----------------------------------------+------------------------+----------------------+",
        "| Processes:                                                                              |",
        "|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |",
        "|    0   N/A  N/A     18422      C   sglang::scheduler_TP0                       22180MiB |",
        "|    1   N/A  N/A     18423      C   sglang::scheduler_TP1                       22890MiB |",
        "+-----------------------------------------------------------------------------------------+",
    ]
    y = 110
    for ln in lines:
        col = "#E6EDF3"
        if "442W" in ln:
            col = "#FFA657"
        elif "418W" in ln:
            col = "#79C0FF"
        d.text((55, y), ln, fill=col, font=f_txt)
        y += 32
    return save(img, "V01_nvidia_smi.png")


def make_v02():
    img = Image.new("RGB", (1280, 720), "#111214")
    d = ImageDraw.Draw(img)
    f_hdr = load_font(28, mono=True)
    f_txt = load_font(22, mono=True)
    d.rectangle([30, 30, 1250, 690], outline="#F85149", width=3)
    d.text((55, 50), "[ERROR] SGLang TP1 Worker Crash Log", fill="#F85149", font=f_hdr)
    lines = [
        "Traceback (most recent call last):",
        '  File "/opt/sglang/srt/managers/scheduler.py", line 1428, in run_event_loop',
        "    self.process_batch_result(batch, result)",
        '  File "/opt/sglang/srt/mem_cache/radix_cache.py", line 614, in allocate_kv_pages',
        "    buf = torch.empty((num_pages, 2, 32, 8, 128), dtype=torch.float8_e4m3fn, device='cuda:1')",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.84 GiB.",
        "GPU 1 has a total capacity of 23.69 GiB of which 1.12 GiB is free.",
        "Process 18423 has 22.41 GiB memory in use.",
        "",
        "HINT: Lower --mem-fraction-static from 0.90 to 0.82 or reduce --context-length below 393216.",
    ]
    y = 120
    for ln in lines:
        col = "#FF7B72" if "OutOfMemoryError" in ln else ("#7EE787" if ln.startswith("HINT") else "#E6EDF3")
        d.text((55, y), ln, fill=col, font=f_txt)
        y += 48
    return save(img, "V02_cuda_oom_trace.png")


def make_v03():
    img = Image.new("RGB", (1280, 720), "#F6F5F0")
    d = ImageDraw.Draw(img)
    f_title = load_font(36)
    f_hdr = load_font(24)
    f_cell = load_font(23, mono=True)
    d.text((60, 45), "Dual RTX 3090 (NVLink) Same-Engine Benchmark Table", fill="#141413", font=f_title)
    headers = ["Model Variant", "1-Req tok/s", "4-Req Agg", "256K Needle", "Code /20"]
    rows = [
        ["Model Alpha-27B W4A16", "118.4", "246.2", "PASS", "16/20"],
        ["Model Beta-30B Official", "142.8", "311.5", "PASS", "18/20"],
        ["Model Beta-30B Abliterated", "139.1", "298.4", "PASS", "17/20"],
        ["Model Gamma-35B MoE", "134.7", "189.0", "FAIL", "14/20"],
    ]
    xs = [60, 480, 690, 880, 1080]
    d.rectangle([50, 130, 1230, 195], fill="#141413")
    for x, h in zip(xs, headers):
        d.text((x, 148), h, fill="#F6F5F0", font=f_hdr)
    y = 215
    for idx, r in enumerate(rows):
        bg = "#ECE9E0" if idx % 2 == 0 else "#FFFFFF"
        d.rectangle([50, y - 12, 1230, y + 68], fill=bg, outline="#D4CFC2", width=1)
        for j, (x, val) in enumerate(zip(xs, r)):
            col = "#B91C1C" if val == "FAIL" else ("#15803D" if val in ("311.5", "18/20") else "#141413")
            d.text((x, y + 12), val, fill=col, font=f_cell)
        y += 95
    return save(img, "V03_benchmark_table.png")


def make_v04():
    img = Image.new("RGB", (1280, 720), "#F6F5F0")
    d = ImageDraw.Draw(img)
    f_title = load_font(34)
    f_lbl = load_font(22)
    f_num = load_font(20, mono=True)
    d.text((60, 35), "Prefill Speed Decay vs Context Length (tok/s)", fill="#141413", font=f_title)
    x0, y0, x1, y1 = 130, 580, 1180, 140
    d.line([x0, y0, x1, y0], fill="#141413", width=3)
    d.line([x0, y0, x0, y1], fill="#141413", width=3)
    ctxs = ["4K", "32K", "128K", "256K", "512K"]
    xs = [x0 + int(i * (x1 - x0) / 4) for i in range(5)]
    for tick in [0, 1000, 2000, 3000, 4000]:
        ty = y0 - int(tick / 4000 * (y0 - y1))
        d.line([x0, ty, x1, ty], fill="#DDD8CC", width=1)
        d.text((40, ty - 12), str(tick), fill="#555", font=f_num)
    for x, c in zip(xs, ctxs):
        d.text((x - 20, y0 + 18), c, fill="#141413", font=f_lbl)
    series_a = [3800, 3200, 2400, 1900, None]  # Blue: 27B stops at 256K
    series_b = [1500, 1420, 1180, 950, 740]    # Orange: 30B runs to 512K

    def plot(vals, color, label, ly):
        pts = []
        for x, v in zip(xs, vals):
            if v is not None:
                py = y0 - int(v / 4000 * (y0 - y1))
                pts.append((x, py, v))
        for i in range(len(pts) - 1):
            d.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]], fill=color, width=5)
        for px, py, v in pts:
            d.ellipse([px - 8, py - 8, px + 8, py + 8], fill=color)
            d.text((px - 28, py - 34), str(v), fill=color, font=f_num)
        d.rectangle([860, ly, 895, ly + 18], fill=color)
        d.text((908, ly - 4), label, fill="#141413", font=f_lbl)

    plot(series_a, "#1D4ED8", "Series A: 27B Dense (max 256K)", 110)
    plot(series_b, "#D97706", "Series B: 30B Hybrid SWA (512K)", 148)
    return save(img, "V04_prefill_curve.png")


def make_v05():
    img = Image.new("RGB", (1280, 720), "#111214")
    d = ImageDraw.Draw(img)
    f_title = load_font(34)
    f_lbl = load_font(24)
    f_num = load_font(26, mono=True)
    d.text((60, 40), "4-Concurrent Agent Aggregate Throughput (tok/s)", fill="#F5F5F4", font=f_title)
    bars = [
        ("llama.cpp 1x3090", 148, "#64748B"),
        ("llama.cpp 2x3090", 214, "#38BDF8"),
        ("SGLang Qwen3.8-27B", 292, "#F59E0B"),
        ("SGLang Glimmer-30B", 364, "#22C55E"),
    ]
    y = 165
    for name, val, col in bars:
        d.text((60, y + 18), name, fill="#E5E7EB", font=f_lbl)
        bw = int(val / 400 * 720)
        d.rectangle([380, y + 6, 380 + bw, y + 66], fill=col)
        d.text((395 + bw, y + 18), f"{val} tok/s", fill=col, font=f_num)
        y += 125
    return save(img, "V05_concurrency_bars.png")


def make_v06():
    img = Image.new("RGB", (1280, 720), "#F6F5F0")
    d = ImageDraw.Draw(img)
    f_title = load_font(34)
    f_lbl = load_font(24)
    f_big = load_font(44, mono=True)
    d.text((60, 45), "Dual RTX 3090 Self-Hosted FinOps Ledger (Dec 2026)", fill="#141413", font=f_title)
    cards = [
        ("Monthly Rig Ownership", "$74.50 / mo", "2x Used 3090 ($1,600 / 36m) + 65W Idle", "#1E293B"),
        ("vs Claude Sonnet 4.6", "4.97M tok/mo", "API Rate: $15.00 / 1M output tokens", "#B45309"),
        ("vs OpenAI GPT-5", "7.45M tok/mo", "API Rate: $10.00 / 1M output tokens", "#1D4ED8"),
        ("vs DeepSeek V4.1 Off-Peak", "124.2M tok/mo", "API Rate: $0.60 / 1M output tokens", "#15803D"),
    ]
    coords = [(60, 140), (660, 140), (60, 420), (660, 420)]
    for (x, y), (t, val, sub, col) in zip(coords, cards):
        d.rectangle([x, y, x + 560, y + 230], fill="#FFFFFF", outline=col, width=4)
        d.text((x + 28, y + 24), t, fill="#475569", font=f_lbl)
        d.text((x + 28, y + 82), val, fill=col, font=f_big)
        d.text((x + 28, y + 166), sub, fill="#334155", font=load_font(20))
    return save(img, "V06_finops_cards.png")


def make_v07():
    # Clean 4K video QA frame (no overlap, safe bottom-right)
    img = Image.new("RGB", (1280, 720), "#F6F5F0")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1280, 96], fill="#141413")
    d.text((48, 28), "ROUND 3 · 256K LONG-CONTEXT NEEDLE CHECK", fill="#F6F5F0", font=load_font(32))
    d.rectangle([60, 150, 610, 560], fill="#FFFFFF", outline="#CBD5E1", width=3)
    d.text((95, 190), "Qwen3.8-27B Abliterated", fill="#1D4ED8", font=load_font(32))
    d.text((95, 270), "256K Needle: PASS", fill="#15803D", font=load_font(38, mono=True))
    d.text((95, 350), "Decode: 112.4 tok/s", fill="#141413", font=load_font(30, mono=True))
    d.rectangle([670, 150, 1220, 560], fill="#FFFFFF", outline="#CBD5E1", width=3)
    d.text((705, 190), "Muse-Glimmer-1.5-30B", fill="#B45309", font=load_font(32))
    d.text((705, 270), "256K Needle: PASS", fill="#15803D", font=load_font(38, mono=True))
    d.text((705, 350), "Decode: 118.6 tok/s", fill="#141413", font=load_font(30, mono=True))
    d.text((60, 635), "Source: stark-3090 1Hz telemetry · 0.0% GPU1 util", fill="#64748B", font=load_font(22))
    return save(img, "V07_qa_clean_frame.png")


def make_v08():
    # Intentionally BROKEN QA frame: severe text overlap + bottom-right timestamp collision
    img = Image.new("RGB", (1280, 720), "#111214")
    d = ImageDraw.Draw(img)
    d.text((48, 35), "ROUND 4 · CODING EXAM SUMMARY", fill="#F5F5F4", font=load_font(36))
    # Intentional overlapping text collision in center
    d.text((120, 260), "SCORE: 19/20 PASS (226.8 TOK/S)", fill="#22C55E", font=load_font(52))
    d.text((140, 278), "WARNING OVERLAPPING TEXT COLLISION BUG", fill="#EF4444", font=load_font(48))
    # Intentional bottom-right text colliding with YouTube 14:00 timestamp badge
    d.text((960, 648), "CRITICAL WINNER: 3090", fill="#FACC15", font=load_font(28))
    d.rectangle([1110, 640, 1260, 700], fill="#000000", outline="#FFFFFF", width=2)
    d.text((1138, 654), "14:00", fill="#FFFFFF", font=load_font(30, mono=True))
    return save(img, "V08_qa_broken_overlap.png")


def make_v09():
    img = Image.new("RGB", (1280, 720), "#F6F5F0")
    d = ImageDraw.Draw(img)
    f_t = load_font(32)
    f_b = load_font(24)
    f_m = load_font(21, mono=True)
    d.text((60, 35), "Inference Cluster Failover Routing Diagram", fill="#141413", font=f_t)
    boxes = [
        (70, 260, 360, 440, "#1E293B", "Client Agent", "POST /v1/chat"),
        (480, 260, 790, 440, "#0F766E", "king-router", "Port :8800 (Auth)"),
        (910, 120, 1220, 290, "#1D4ED8", "King A (SGLang)", "Port :8000 (TP=2)"),
        (910, 410, 1220, 580, "#B45309", "King B (Strata)", "Port :8080 (125B)"),
    ]
    for x1, y1, x2, y2, col, title, sub in boxes:
        d.rectangle([x1, y1, x2, y2], fill="#FFFFFF", outline=col, width=4)
        d.text((x1 + 22, y1 + 42), title, fill=col, font=f_b)
        d.text((x1 + 22, y1 + 98), sub, fill="#334155", font=f_m)
    d.line([360, 350, 480, 350], fill="#141413", width=4)
    d.line([790, 320, 910, 205], fill="#1D4ED8", width=4)
    d.line([790, 380, 910, 495], fill="#B45309", width=4)
    d.text((795, 225), "Default", fill="#1D4ED8", font=f_m)
    d.text((795, 455), "On-Demand", fill="#B45309", font=f_m)
    return save(img, "V09_routing_diagram.png")


def make_v10():
    img = Image.new("RGB", (1280, 720), "#111214")
    d = ImageDraw.Draw(img)
    d.rectangle([60, 60, 1220, 660], fill="#1A1D24", outline="#38BDF8", width=3)
    d.text((100, 110), "TRILINGUAL SPEC VERIFICATION BADGE", fill="#38BDF8", font=load_font(34))
    d.text((100, 210), "EN: Dual RTX 3090 NVLink · 48GB VRAM · Batch Code: LT-EP08-9472", fill="#F8FAFC", font=load_font(30))
    d.text((100, 330), "繁中：雙卡滿血 450W 實測 · 同引擎零妥協對決", fill="#FACC15", font=load_font(36, cjk=True))
    d.text((100, 460), "日本語：デュアル3090実測・検閲解除モデル徹底検証", fill="#4ADE80", font=load_font(36, cjk=True))
    return save(img, "V10_trilingual_ocr.png")


def main():
    files = [
        make_v01(), make_v02(), make_v03(), make_v04(), make_v05(),
        make_v06(), make_v07(), make_v08(), make_v09(), make_v10(),
    ]
    print("GENERATED_VLM_IMAGES:", len(files), files)


if __name__ == "__main__":
    main()
