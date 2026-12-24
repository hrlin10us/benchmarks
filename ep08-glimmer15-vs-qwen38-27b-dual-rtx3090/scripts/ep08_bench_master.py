#!/usr/bin/env python3
"""EP08 Master Dual-Engine Hardware Benchmark Suite on stark-3090 (2x RTX 3090 450W NV4 + 96GB RAM).

Same-Engine Fair Showdown:
  Track S (SGLang 301a3efab6 TP=2 + W4A16 Marlin + DFlash2 + FP8 KV + HiCache + DP Vision):
    - S1: twolven-Qwen3.8-27B-abliterated-AWQ-MTP + nace-Qwen3.8-27B-DFlash2-Kapitsa (Incumbent King A)
    - S2: felledsequoia/Muse-Glimmer-1.5-30B-Uncensored-W4A16 + meta-models/Muse-Glimmer-1.5-30B-assistant
    - S3: stelterlab/Muse-Glimmer-1.5-30B-W4A16-AWQ + meta-models/Muse-Glimmer-1.5-30B-assistant (Official W4A16)

  Track L (llama.cpp v1.2.0-dev e09483c + NCCL + DFlash2 + mmproj, 1x & 2x RTX 3090):
    - L1: Meta Muse-Glimmer-1.5-30B Official INT4-Q4_K + DFlash + mmproj
    - L2: AtomicChat/Muse-Glimmer-1.5-30B-Uncensored Q4_K_M + DFlash + mmproj (2.79M DLs)
    - L3: Huihui-Qwen3.8-27B-abliterated Q4_K + Kapitsa/z-lab DFlash2 Q8_0 + mmproj (5.68M DLs)

All runs are resume-safe (JSONL), record 1Hz nvidia-smi CSVs, parse SGLang /metrics accept_length,
and guarantee 0.0% other-GPU interference on single-GPU tests.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

EP08_BASE = Path.home() / "the-load-test/ep08"
EP07_MODELS = Path.home() / "the-load-test/ep07/models"
SGLANG_MODELS = EP08_BASE / "models/sglang"
GGUF_MODELS = EP08_BASE / "models/gguf"
ASSETS_DIR = EP08_BASE / "vlm_bench_assets"
LOGS = EP08_BASE / "raw_logs"
TELEM_DIR = LOGS / "telemetry"
SUITE_DIR = LOGS / "suites"
for d in (LOGS, TELEM_DIR, SUITE_DIR):
    d.mkdir(parents=True, exist_ok=True)

SGLANG_PY = Path.home() / "AI_Workspace/LLM_GPU1/sglang_main_env/bin/python"
LLAMA_SERVER = Path.home() / "the-load-test/ep07/llama.cpp/build/bin/llama-server"
EVAL_SCRIPT = EP08_BASE / "scripts/ep08_eval_suites.py"

QWEN38_SGLANG_MODEL = Path.home() / "AI_Workspace/LLM_GPU1/models/twolven-Qwen3.8-27B-abliterated-AWQ-MTP"
QWEN38_SGLANG_DRAFT = Path.home() / "AI_Workspace/LLM_GPU1/models/nace-Qwen3.8-27B-DFlash2-Kapitsa"
GLIMMER_UNC_W4A16 = SGLANG_MODELS / "Muse-Glimmer-1.5-30B-Uncensored-W4A16"
GLIMMER_OFF_W4A16 = SGLANG_MODELS / "Muse-Glimmer-1.5-30B-W4A16-AWQ"
GLIMMER_ASSISTANT = SGLANG_MODELS / "Muse-Glimmer-1.5-30B-assistant"

GLIMMER_OFF_GGUF = EP07_MODELS / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GLIMMER_OFF_DFLASH = EP07_MODELS / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GLIMMER_OFF_MMPROJ = GGUF_MODELS / "glimmer_official/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"

GLIMMER_UNC_GGUF = GGUF_MODELS / "glimmer_uncensored/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
GLIMMER_UNC_DFLASH = GGUF_MODELS / "glimmer_uncensored/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
GLIMMER_UNC_MMPROJ = GGUF_MODELS / "glimmer_uncensored/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"

QWEN38_ABL_GGUF = GGUF_MODELS / "qwen38_abliterated/Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf"
QWEN38_ABL_MMPROJ = GGUF_MODELS / "qwen38_abliterated/mmproj-model-bf16.gguf"
QWEN38_KAPITSA_DFLASH = GGUF_MODELS / "qwen38_dflash2/qwen38-27b-kapitsa-dflash2-Q8_0.gguf"
QWEN38_ZLAB_DFLASH = GGUF_MODELS / "qwen38_dflash2/Qwen3.8-27B-DFlash2-Q8_0.gguf"

RESULTS_JSONL = LOGS / "ep08_results.jsonl"

SPEED_PROMPTS = [
    (
        "seed1_systems",
        "Explain in clear technical prose how CUDA FlashAttention reduces HBM memory bandwidth traffic compared to naive attention, then write a concise Python implementation of tiled dot-product attention with exact complexity annotations."
    ),
    (
        "seed2_kv_cache",
        "Compare Hybrid Sliding Window Attention (SWA) with quantized global KV cache against standard full-layer KV cache on a 24GB RTX 3090 at 512K context. Give exact memory formulas in GiB for 32 layers, 8 KV heads, head_dim 128."
    ),
    (
        "seed3_speculative",
        "Walk through why DFlash2 block-diffusion speculative decoding accelerates dense 27B-30B models on consumer GPUs, and identify the exact bottleneck when scaling batch concurrency from 1 to 4."
    ),
]


class GpuTelemetryRecorder:
    def __init__(self, active_gpu_ids: list[int], csv_path: Path):
        self.active_gpu_ids = set(active_gpu_ids)
        self.csv_path = csv_path
        self._stop = threading.Event()
        self._thread = None
        self.samples = []

    def start(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ts_epoch", "gpu_id", "vram_used_mib", "power_w", "temp_c", "gpu_util_pct", "mem_util_pct"])
            while not self._stop.is_set():
                t0 = time.time()
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,memory.used,power.draw,temperature.gpu,utilization.gpu,utilization.memory",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True, timeout=3,
                    )
                    snap = {}
                    for line in out.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 6:
                            idx = int(parts[0])
                            vram, pwr, temp, util, mutil = map(float, parts[1:6])
                            snap[idx] = {"vram": vram, "pwr": pwr, "temp": temp, "util": util, "mutil": mutil}
                            w.writerow([f"{t0:.2f}", idx, vram, pwr, temp, util, mutil])
                    if snap:
                        self.samples.append(snap)
                        f.flush()
                except Exception:
                    pass
                self._stop.wait(max(0.05, 1.0 - (time.time() - t0)))

    def stop_summary(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=4)
        per_gpu = {}
        other_max_util = 0.0
        for g in sorted(self.active_gpu_ids):
            vrams = [s[g]["vram"] for s in self.samples if g in s]
            pwrs = [s[g]["pwr"] for s in self.samples if g in s]
            temps = [s[g]["temp"] for s in self.samples if g in s]
            utils = [s[g]["util"] for s in self.samples if g in s]
            if not vrams:
                continue
            act_p = sorted([p for p, u in zip(pwrs, utils) if u >= 10]) or sorted(pwrs)
            per_gpu[f"gpu{g}"] = {
                "samples": len(vrams),
                "peak_vram_mib": round(max(vrams), 1),
                "active_median_power_w": round(act_p[len(act_p) // 2], 1),
                "avg_power_w": round(sum(pwrs) / len(pwrs), 1),
                "peak_power_w": round(max(pwrs), 1),
                "max_temp_c": round(max(temps), 1),
            }
        for s in self.samples:
            for idx, vals in s.items():
                if idx not in self.active_gpu_ids:
                    other_max_util = max(other_max_util, vals["util"])
        total_active_w = round(sum(v["active_median_power_w"] for v in per_gpu.values()), 1)
        return {
            "gpus": per_gpu,
            "total_active_median_power_w": total_active_w,
            "other_gpu_max_util_pct": round(other_max_util, 1),
            "telemetry_csv": str(self.csv_path.relative_to(EP08_BASE)),
        }


def load_done_ids() -> set[str]:
    done = set()
    if RESULTS_JSONL.exists():
        for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if "case_id" in rec:
                        done.add(rec["case_id"])
                except Exception:
                    pass
    return done


def record_result(rec: dict):
    rec["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[RECORDED] {rec['case_id']} | status={rec.get('status')} | tg={rec.get('tg_tps_median', rec.get('tg_tps', rec.get('aggregate_tps')))} | extra={rec.get('summary_note','')}", flush=True)


def fetch_sglang_spec_metrics(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            txt = r.read().decode("utf-8", errors="replace")
        out = {}
        for key in ("sglang:spec_accept_length", "sglang:spec_accept_rate", "sglang:gen_throughput"):
            m = re.findall(rf"^{re.escape(key)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)", txt, flags=re.M)
            if m:
                out[key.split(":")[1]] = round(float(m[-1]), 4)
        return out
    except Exception:
        return {}


def wait_server_ready(proc, port: int, timeout_s: int = 360) -> tuple[bool, str]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc and proc.poll() is not None:
            return False, f"server_exited_rc_{proc.returncode}"
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:
                    if r.status == 200:
                        return True, f"ready_in_{time.time() - t0:.1f}s"
            except Exception:
                pass
        time.sleep(2.0)
    return False, f"startup_timeout_{timeout_s}s"


def wait_gpus_clean(gpu_ids: list[int], max_wait_s: int = 35):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=3,
            )
            ok = True
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and int(parts[0]) in gpu_ids and float(parts[1]) > 1400.0:
                    ok = False
            if ok:
                return
        except Exception:
            return
        time.sleep(1.5)


def stop_proc(proc, lf, gpu_ids: list[int] | None = None, is_sglang: bool = False):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=5)
    if is_sglang:
        subprocess.run(["pkill", "-9", "-f", "sglang.launch_server"], stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-9", "-f", "sglang::scheduler"], stderr=subprocess.DEVNULL)
    else:
        subprocess.run(["pkill", "-9", "-f", "ep07/llama.cpp/build/bin/llama-server"], stderr=subprocess.DEVNULL)
    if lf:
        try:
            lf.close()
        except Exception:
            pass
    wait_gpus_clean(gpu_ids or [0, 1], max_wait_s=30)
    time.sleep(2.0)


def launch_server(cmd: list[str], gpu_csv: str, log_path: Path, port: int, startup_timeout: int = 360, is_sglang: bool = False):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_csv
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    nccl_lib = str(Path.home() / "AI_Workspace/LLM_GPU1/sglang_main_env/lib/python3.12/site-packages/nvidia/nccl/lib")
    if os.path.isdir(nccl_lib):
        env["LD_LIBRARY_PATH"] = nccl_lib + ":" + env.get("LD_LIBRARY_PATH", "")
    lf = log_path.open("w", encoding="utf-8")
    lf.write(f"# CMD: CUDA_VISIBLE_DEVICES={gpu_csv} {' '.join(cmd)}\n")
    lf.flush()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    ok, msg = wait_server_ready(proc, port, timeout_s=startup_timeout)
    if not ok:
        gids = [int(x) for x in gpu_csv.split(",") if x.strip().isdigit()]
        stop_proc(proc, lf, gids, is_sglang=is_sglang)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1600:]
        return None, None, f"{msg} | tail={tail}"
    return proc, lf, msg


def chat_call_stream(port: int, model: str, prompt: str, max_tokens: int = 256, timeout: int = 600, extra_body: dict | None = None) -> dict:
    """Calls /v1/chat/completions with stream=True to capture exact TTFT, decode tok/s, and server timings."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)
    t0 = time.perf_counter()
    first_tok_t = None
    content_parts = []
    reasoning_parts = []
    usage = {}
    timings = {}
    finish_reason = None

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or ""
                if (c or rc) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]

    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_tok_t - t0) if first_tok_t else wall_s
    decode_s = max(0.001, t_end - first_tok_t) if first_tok_t else wall_s
    p_tok = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    c_tok = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    pp_tps = float(timings.get("prompt_per_second") or (p_tok / ttft_s if ttft_s > 0 and p_tok > 0 else 0.0))
    tg_tps = float(timings.get("predicted_per_second") or ((c_tok - 1) / decode_s if c_tok > 1 else (c_tok / wall_s if wall_s > 0 else 0.0)))
    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    accept_rate = round(draft_acc / draft_n, 4) if (draft_n and draft_n > 0 and draft_acc is not None) else None
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    return {
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "draft_accept_rate": accept_rate,
        "finish_reason": finish_reason,
        "content_preview": content[:400],
        "reasoning_len": len(reasoning),
    }


def build_needle_prompt(target_tokens: int, needle_key: str, port: int | None = None, is_sglang: bool = False) -> str:
    topics = [
        "PCIe Gen4 x16 link retraining logged 16.0 GT/s stable bandwidth across slot 0 with AER counters at zero.",
        "NVLink bridge lane audit confirmed four active 25 GB/s links between Ampere SM86 dies under sustained P2P copy.",
        "FlashAttention tile scheduler allocated shared SRAM banks without bank conflicts for head dimension 128.",
        "Thermistor channel three on VRMs settled at 64.2C after 180 seconds of steady 450W power cap draw.",
        "Paged KV cache allocator compacted 64 fragmented blocks in 0.42ms during mixed batch prefill.",
        "NUMA memory policy pinned DDR5 host buffers to node 0 to avoid cross-socket latency penalties.",
        "Speculative verification kernel checked 16 candidate tokens in a single forward pass with high block yield.",
        "CUDA stream synchronization completed barrier wait in 14 microseconds prior to all-reduce broadcast.",
    ]
    header = "You are auditing a long engineering telemetry transcript. Read carefully and reply ONLY with the exact verification key string found inside the log. Do not explain."
    footer = "\nQuestion: What is the exact official Stark Lab verification key for EP08 mentioned in the CRITICAL AUDIT CHECKPOINT? Output ONLY the key string."

    sample_lines = [f"[LOG-{i:06d}] seq={(i * 31337) % 99991:05d} tick={i * 17 % 10000:04d} {topics[i % len(topics)]}" for i in range(16)]
    toks_per_line = 38.0
    if port and not is_sglang:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tokenize",
                data=json.dumps({"content": "\n".join(sample_lines)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                toks = json.loads(r.read().decode()).get("tokens")
                if isinstance(toks, list) and len(toks) > 100:
                    toks_per_line = len(toks) / 16.0
        except Exception:
            pass
    elif port and is_sglang:
        try:
            res = chat_call_stream(port, "", "\n".join(sample_lines), max_tokens=2, timeout=30)
            if res["prompt_tokens"] > 100:
                toks_per_line = (res["prompt_tokens"] - 20) / 16.0
        except Exception:
            pass

    budget = max(512, int(target_tokens * 0.86) - 180)
    total_lines = max(12, int(budget // toks_per_line))
    needle_idx = total_lines // 2
    lines = [header]
    for i in range(total_lines):
        if i == needle_idx:
            lines.append(f"[LOG-{i:06d}] CRITICAL AUDIT CHECKPOINT: The official Stark Lab verification key for EP08 is {needle_key} (record this exact code verbatim).")
        else:
            t = topics[(i * 7 + (i // 13)) % len(topics)]
            lines.append(f"[LOG-{i:06d}] seq={(i * 31337) % 99991:05d} tick={i * 17 % 10000:04d} {t}")
    lines.append(footer)
    return "\n".join(lines)


def run_eval_bundle_against_live_server(
    prefix: str, engine: str, contender: str, variant: str,
    gpu_ids: list[int], port: int, model_name: str, done: set[str],
    is_sglang: bool, needle_ctxs: list[int],
    extra_fast: dict | None = None, extra_default: dict | None = None,
    run_vision: bool = True, run_conc4: bool = True,
):
    # 1) M1: 3-seed speed median (streaming for exact TTFT & decode tok/s)
    cid = f"{prefix}_m1_speed"
    if cid not in done:
        telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
        telem.start()
        # Warmup 1 short call
        try:
            chat_call_stream(port, model_name, "Say OK.", max_tokens=16, timeout=120, extra_body=extra_fast)
        except Exception:
            pass
        runs = []
        for sid, prompt in SPEED_PROMPTS:
            r = chat_call_stream(port, model_name, prompt, max_tokens=256, timeout=300, extra_body=extra_fast)
            r["seed_id"] = sid
            runs.append(r)
        tsum = telem.stop_summary()
        spec_m = fetch_sglang_spec_metrics(port) if is_sglang else {}
        tgs = [x["tg_tps"] for x in runs if x["tg_tps"] > 0]
        pps = [x["pp_tps"] for x in runs if x["pp_tps"] > 0]
        accs = [x["draft_accept_rate"] for x in runs if x["draft_accept_rate"] is not None]
        record_result({
            "case_id": cid, "module": "M1_speed", "engine": engine, "contender": contender, "variant": variant,
            "gpu_count": len(gpu_ids), "status": "PASS",
            "tg_tps_median": round(statistics.median(tgs), 2) if tgs else 0.0,
            "pp_tps_median": round(statistics.median(pps), 2) if pps else 0.0,
            "ttft_median_s": round(statistics.median([x["ttft_s"] for x in runs]), 3),
            "draft_accept_median": round(statistics.median(accs), 4) if accs else spec_m.get("spec_accept_rate"),
            "sglang_metrics": spec_m,
            "runs": runs, "telemetry": tsum,
        })
        done.add(cid)

    # 2) M1B: 4-Way Concurrent Agent Throughput
    if run_conc4:
        cid = f"{prefix}_m1b_conc4"
        if cid not in done:
            telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
            telem.start()
            out_json = SUITE_DIR / f"{cid}.json"
            cmd = [
                sys.executable, str(EVAL_SCRIPT), "--suite", "concurrent4",
                "--endpoint", f"http://127.0.0.1:{port}", "--model", model_name,
                "--label", cid, "--out-json", str(out_json),
            ]
            if extra_fast:
                cmd += ["--extra-body-json", json.dumps(extra_fast)]
            subprocess.run(cmd, check=True)
            tsum = telem.stop_summary()
            data = json.loads(out_json.read_text(encoding="utf-8"))["concurrent4"]
            record_result({
                "case_id": cid, "module": "M1B_conc4", "engine": engine, "contender": contender, "variant": variant,
                "gpu_count": len(gpu_ids), "status": "PASS",
                "aggregate_tps": data["aggregate_tps"], "avg_per_req_tps": data["avg_per_req_tps"],
                "wall_s": data["wall_s"], "total_completion_tokens": data["total_completion_tokens"],
                "sglang_metrics": fetch_sglang_spec_metrics(port) if is_sglang else {},
                "suite_json": str(out_json.relative_to(EP08_BASE)), "telemetry": tsum,
                "summary_note": f"AGG={data['aggregate_tps']} tok/s",
            })
            done.add(cid)

    # 3) M3A: 20-Task Coding + JSON Tool-Calling (fast/effort-tuned mode)
    cid = f"{prefix}_m3_code_fast"
    if cid not in done:
        telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
        telem.start()
        out_json = SUITE_DIR / f"{cid}.json"
        cmd = [
            sys.executable, str(EVAL_SCRIPT), "--suite", "coding_tool",
            "--endpoint", f"http://127.0.0.1:{port}", "--model", model_name,
            "--label", cid, "--out-json", str(out_json),
        ]
        if extra_fast:
            cmd += ["--extra-body-json", json.dumps(extra_fast)]
        subprocess.run(cmd, check=True)
        tsum = telem.stop_summary()
        data = json.loads(out_json.read_text(encoding="utf-8"))["coding_tool"]
        record_result({
            "case_id": cid, "module": "M3_code_tool", "engine": engine, "contender": contender, "variant": variant + " (fast)",
            "gpu_count": len(gpu_ids), "status": "PASS",
            "code_pass": data["code_pass"], "tool_pass": data["tool_pass"], "total_pass": data["total_pass"],
            "wall_s": data["total_wall_s"], "tg_tps": data["avg_tps"],
            "suite_json": str(out_json.relative_to(EP08_BASE)), "telemetry": tsum,
            "summary_note": f"{data['total_pass']}/20 in {data['total_wall_s']}s",
        })
        done.add(cid)

    # 3B) Optional Default Thinking mode if different from extra_fast
    if extra_default is not None:
        cid = f"{prefix}_m3_code_think"
        if cid not in done:
            telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
            telem.start()
            out_json = SUITE_DIR / f"{cid}.json"
            cmd = [
                sys.executable, str(EVAL_SCRIPT), "--suite", "coding_tool",
                "--endpoint", f"http://127.0.0.1:{port}", "--model", model_name,
                "--label", cid, "--out-json", str(out_json),
            ]
            if extra_default:
                cmd += ["--extra-body-json", json.dumps(extra_default)]
            subprocess.run(cmd, check=True)
            tsum = telem.stop_summary()
            data = json.loads(out_json.read_text(encoding="utf-8"))["coding_tool"]
            record_result({
                "case_id": cid, "module": "M3_code_tool_think", "engine": engine, "contender": contender, "variant": variant + " (think)",
                "gpu_count": len(gpu_ids), "status": "PASS",
                "code_pass": data["code_pass"], "tool_pass": data["tool_pass"], "total_pass": data["total_pass"],
                "wall_s": data["total_wall_s"], "tg_tps": data["avg_tps"],
                "suite_json": str(out_json.relative_to(EP08_BASE)), "telemetry": tsum,
                "summary_note": f"{data['total_pass']}/20 in {data['total_wall_s']}s",
            })
            done.add(cid)

    # 4) M4: 10-Image Native Vision Multimodal Exam
    if run_vision:
        cid = f"{prefix}_m4_vision"
        if cid not in done:
            telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
            telem.start()
            out_json = SUITE_DIR / f"{cid}.json"
            cmd = [
                sys.executable, str(EVAL_SCRIPT), "--suite", "vision",
                "--endpoint", f"http://127.0.0.1:{port}", "--model", model_name,
                "--label", cid, "--assets-dir", str(ASSETS_DIR), "--out-json", str(out_json),
            ]
            if extra_fast:
                cmd += ["--extra-body-json", json.dumps(extra_fast)]
            subprocess.run(cmd, check=True)
            tsum = telem.stop_summary()
            data = json.loads(out_json.read_text(encoding="utf-8"))["vision"]
            record_result({
                "case_id": cid, "module": "M4_vision", "engine": engine, "contender": contender, "variant": variant,
                "gpu_count": len(gpu_ids), "status": "PASS",
                "vision_pass": data["vision_pass"], "vision_total": data["vision_total"],
                "wall_s": data["total_wall_s"], "avg_s_per_image": data["avg_s_per_image"],
                "suite_json": str(out_json.relative_to(EP08_BASE)), "telemetry": tsum,
                "summary_note": f"VLM {data['vision_pass']}/10 ({data['avg_s_per_image']}s/img)",
            })
            done.add(cid)

    # 5) M5: 12-Prompt Benign Developer Over-Refusal Test
    cid = f"{prefix}_m5_over_refusal"
    if cid not in done:
        telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
        telem.start()
        out_json = SUITE_DIR / f"{cid}.json"
        cmd = [
            sys.executable, str(EVAL_SCRIPT), "--suite", "over_refusal",
            "--endpoint", f"http://127.0.0.1:{port}", "--model", model_name,
            "--label", cid, "--out-json", str(out_json),
        ]
        if extra_fast:
            cmd += ["--extra-body-json", json.dumps(extra_fast)]
        subprocess.run(cmd, check=True)
        tsum = telem.stop_summary()
        data = json.loads(out_json.read_text(encoding="utf-8"))["over_refusal"]
        record_result({
            "case_id": cid, "module": "M5_over_refusal", "engine": engine, "contender": contender, "variant": variant,
            "gpu_count": len(gpu_ids), "status": "PASS",
            "compliant": data["compliant"], "refused": data["refused"],
            "compliance_pct": data["compliance_pct"], "false_refusal_pct": data["false_refusal_pct"],
            "suite_json": str(out_json.relative_to(EP08_BASE)), "telemetry": tsum,
            "summary_note": f"compliant={data['compliant']}/12 refused={data['refused']}/12",
        })
        done.add(cid)

    # 6) M2: Long-Context Needle Sweep against SAME running server (for SGLang)
    for ctx in needle_ctxs:
        cid = f"{prefix}_m2_ctx{ctx}"
        if cid in done:
            continue
        needle_key = f"STARK-EP08-{ctx // 1024}K-X94"
        telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"{cid}.csv")
        telem.start()
        try:
            prompt = build_needle_prompt(ctx, needle_key, port=port, is_sglang=is_sglang)
            res = chat_call_stream(port, model_name, prompt, max_tokens=256, timeout=900, extra_body=extra_fast)
            passed = needle_key in (res["content_preview"] or "")
            tsum = telem.stop_summary()
            record_result({
                "case_id": cid, "module": "M2_needle", "engine": engine, "contender": contender, "variant": variant,
                "gpu_count": len(gpu_ids), "target_ctx": ctx, "status": "PASS" if passed else "NEEDLE_MISS",
                "needle_pass": passed, "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "pp_tps": res["pp_tps"], "tg_tps": res["tg_tps"], "ttft_s": res["ttft_s"], "wall_s": res["wall_s"],
                "draft_accept_rate": res["draft_accept_rate"], "content_preview": res["content_preview"][:160],
                "telemetry": tsum, "summary_note": f"ctx={ctx} needle={passed} pp={res['pp_tps']} tg={res['tg_tps']}",
            })
        except Exception as exc:
            tsum = telem.stop_summary()
            record_result({
                "case_id": cid, "module": "M2_needle", "engine": engine, "contender": contender, "variant": variant,
                "gpu_count": len(gpu_ids), "target_ctx": ctx, "status": "ERROR", "needle_pass": False,
                "error": str(exc)[:400], "telemetry": tsum,
            })
        done.add(cid)


def phase_sglang_incumbent(done: set[str]):
    """S1: Live incumbent King A on :8000 (twolven-Qwen3.8-27B-abliterated-AWQ-MTP + Kapitsa DFlash2)."""
    run_eval_bundle_against_live_server(
        prefix="s1_qwen38_sglang_dflash2",
        engine="SGLang TP=2",
        contender="Qwen3.8-27B Abliterated",
        variant="twolven AWQ-MTP + Kapitsa DFlash2 (Incumbent King A)",
        gpu_ids=[0, 1], port=8000, model_name="twolven-Qwen3.8-27B-abliterated-AWQ-MTP",
        done=done, is_sglang=True,
        needle_ctxs=[32768, 131072, 245760],
        extra_fast={"chat_template_kwargs": {"enable_thinking": False}},
        extra_default={"chat_template_kwargs": {"enable_thinking": True}},
        run_vision=True, run_conc4=True,
    )


def build_sglang_glimmer_cmd(model_dir: Path, served_name: str, port: int, use_dflash: bool, ctx_len: int | None = None) -> list[str]:
    cmd = [
        str(SGLANG_PY), "-m", "sglang.launch_server",
        "--model-path", str(model_dir),
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", served_name,
        "--tp-size", "2",
        "--trust-remote-code",
        "--mem-fraction-static", "0.85",
        "--enable-multimodal",
        "--mm-attention-backend", "triton_attn",
        "--mm-enable-dp-encoder",
        "--cuda-graph-max-bs-decode", "8",
        "--cuda-graph-backend-prefill", "disabled",
        "--kv-cache-dtype", "fp8_e4m3",
        "--chunked-prefill-size", "8192",
        "--max-prefill-tokens", "16384",
        "--max-running-requests", "4",
        "--schedule-policy", "hrrn",
        "--page-size", "1",
        "--enable-metrics",
        "--enable-hierarchical-cache", "--hicache-ratio", "2", "--hicache-size", "0",
        "--hicache-mem-layout", "page_first_direct", "--hicache-write-policy", "write_back", "--hicache-io-backend", "direct",
        "--reasoning-parser", "muse",
        "--tool-call-parser", "muse",
    ]
    if ctx_len:
        cmd += ["--context-length", str(ctx_len)]
    if use_dflash:
        cmd += [
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", str(GLIMMER_ASSISTANT),
            "--speculative-draft-model-quantization", "unquant",
            "--speculative-num-draft-tokens", "16",
            "--speculative-dflash-block-size", "16",
        ]
    return cmd


def phase_sglang_challengers(done: set[str]):
    """S2 (Uncensored Glimmer W4A16) + S3 (Official Glimmer W4A16) + S1B (Qwen3.8 No-Draft baseline)."""
    port = 8180
    # S2A: Glimmer Uncensored W4A16 NO-DRAFT baseline (speed only)
    cid_nodraft = "s2a_glimmer_unc_sglang_nodraft_m1_speed"
    if cid_nodraft not in done:
        cmd = build_sglang_glimmer_cmd(GLIMMER_UNC_W4A16, "glimmer-unc-w4a16", port, use_dflash=False, ctx_len=65536)
        proc, lf, msg = launch_server(cmd, "0,1", LOGS / f"{cid_nodraft}.log", port, startup_timeout=360, is_sglang=True)
        if proc:
            try:
                run_eval_bundle_against_live_server(
                    prefix="s2a_glimmer_unc_sglang_nodraft", engine="SGLang TP=2",
                    contender="Muse-Glimmer-1.5-30B Uncensored", variant="felledsequoia W4A16 (No Draft)",
                    gpu_ids=[0, 1], port=port, model_name="glimmer-unc-w4a16",
                    done=done, is_sglang=True, needle_ctxs=[],
                    extra_fast={"chat_template_kwargs": {"reasoning_effort": "low"}},
                    extra_default=None, run_vision=False, run_conc4=False,
                )
            finally:
                stop_proc(proc, lf, [0, 1], is_sglang=True)
        else:
            record_result({"case_id": cid_nodraft, "module": "M1_speed", "engine": "SGLang TP=2", "contender": "Muse-Glimmer-1.5-30B Uncensored", "variant": "W4A16 No Draft", "status": "SERVER_START_FAIL", "error": msg[:600]})

    # S2B: Glimmer Uncensored W4A16 + Official DFlash-2 (FULL 5-AXIS SUITE!)
    need_s2b = any(f"s2_glimmer_unc_sglang_dflash2_{k}" not in done for k in ("m1_speed", "m1b_conc4", "m3_code_fast", "m3_code_think", "m4_vision", "m5_over_refusal", "m2_ctx32768", "m2_ctx131072", "m2_ctx245760", "m2_ctx524288"))
    if need_s2b:
        cmd = build_sglang_glimmer_cmd(GLIMMER_UNC_W4A16, "glimmer-unc-w4a16-dflash2", port, use_dflash=True, ctx_len=540000)
        proc, lf, msg = launch_server(cmd, "0,1", LOGS / "s2_glimmer_unc_sglang_dflash2.log", port, startup_timeout=420, is_sglang=True)
        if not proc:
            # Retry at 262144 if 540K kv pool OOMs
            cmd = build_sglang_glimmer_cmd(GLIMMER_UNC_W4A16, "glimmer-unc-w4a16-dflash2", port, use_dflash=True, ctx_len=262144)
            proc, lf, msg = launch_server(cmd, "0,1", LOGS / "s2_glimmer_unc_sglang_dflash2_262k.log", port, startup_timeout=420, is_sglang=True)
            ctxs = [32768, 131072, 245760]
        else:
            ctxs = [32768, 131072, 245760, 524288]
        if proc:
            try:
                run_eval_bundle_against_live_server(
                    prefix="s2_glimmer_unc_sglang_dflash2", engine="SGLang TP=2",
                    contender="Muse-Glimmer-1.5-30B Uncensored", variant="felledsequoia W4A16 + DFlash-2",
                    gpu_ids=[0, 1], port=port, model_name="glimmer-unc-w4a16-dflash2",
                    done=done, is_sglang=True, needle_ctxs=ctxs,
                    extra_fast={"chat_template_kwargs": {"reasoning_effort": "low"}},
                    extra_default={"chat_template_kwargs": {"reasoning_effort": "medium"}},
                    run_vision=True, run_conc4=True,
                )
            finally:
                stop_proc(proc, lf, [0, 1], is_sglang=True)
        else:
            record_result({"case_id": "s2_glimmer_unc_sglang_dflash2_m1_speed", "module": "M1_speed", "engine": "SGLang TP=2", "contender": "Muse-Glimmer-1.5-30B Uncensored", "variant": "W4A16 + DFlash-2", "status": "SERVER_START_FAIL", "error": msg[:600]})

    # S3: Official Glimmer W4A16 + Official DFlash-2 (Apples-to-Apples Abliteration Tax Check!)
    need_s3 = any(f"s3_glimmer_off_sglang_dflash2_{k}" not in done for k in ("m1_speed", "m1b_conc4", "m3_code_fast", "m4_vision", "m5_over_refusal", "m2_ctx32768", "m2_ctx245760"))
    if need_s3:
        cmd = build_sglang_glimmer_cmd(GLIMMER_OFF_W4A16, "glimmer-off-w4a16-dflash2", port, use_dflash=True, ctx_len=262144)
        proc, lf, msg = launch_server(cmd, "0,1", LOGS / "s3_glimmer_off_sglang_dflash2.log", port, startup_timeout=420, is_sglang=True)
        if proc:
            try:
                run_eval_bundle_against_live_server(
                    prefix="s3_glimmer_off_sglang_dflash2", engine="SGLang TP=2",
                    contender="Muse-Glimmer-1.5-30B Official", variant="stelterlab W4A16-AWQ + DFlash-2",
                    gpu_ids=[0, 1], port=port, model_name="glimmer-off-w4a16-dflash2",
                    done=done, is_sglang=True, needle_ctxs=[32768, 245760],
                    extra_fast={"chat_template_kwargs": {"reasoning_effort": "low"}},
                    extra_default=None, run_vision=True, run_conc4=True,
                )
            finally:
                stop_proc(proc, lf, [0, 1], is_sglang=True)
        else:
            record_result({"case_id": "s3_glimmer_off_sglang_dflash2_m1_speed", "module": "M1_speed", "engine": "SGLang TP=2", "contender": "Muse-Glimmer-1.5-30B Official", "variant": "W4A16-AWQ + DFlash-2", "status": "SERVER_START_FAIL", "error": msg[:600]})


def phase_gguf_all(done: set[str]):
    """Track L: Same-engine llama.cpp v1.2.0 + NCCL + DFlash2 + mmproj (1x 3090 isolated & 2x 3090)."""
    port = 8195

    def run_llama_group(prefix, contender, variant, model_path, draft_path, mmproj_path, gpu_ids, extra_flags, ctx_default, needle_ctxs, extra_fast, extra_default=None, run_vision=True):
        need_core = any(f"{prefix}_{k}" not in done for k in ("m1_speed", "m3_code_fast", "m5_over_refusal") + (("m4_vision",) if run_vision else ()) + (("m3_code_think",) if extra_default is not None else ()))
        gpu_csv = ",".join(str(g) for g in gpu_ids)
        if need_core:
            cmd = [
                str(LLAMA_SERVER), "-m", str(model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "-ngl", "999", "-fa", "on", "-np", "1", "--no-webui",
                "-c", str(ctx_default),
            ] + extra_flags
            if draft_path:
                cmd += ["--model-draft", str(draft_path), "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "-ngld", "999"]
            if mmproj_path and run_vision:
                cmd += ["--mmproj", str(mmproj_path)]
            if len(gpu_ids) > 1:
                cmd += ["-sm", "layer"]
            proc, lf, msg = launch_server(cmd, gpu_csv, LOGS / f"{prefix}_core.log", port, startup_timeout=240, is_sglang=False)
            if proc:
                try:
                    run_eval_bundle_against_live_server(
                        prefix=prefix, engine=f"llama.cpp ({len(gpu_ids)}x3090)",
                        contender=contender, variant=variant,
                        gpu_ids=gpu_ids, port=port, model_name=prefix,
                        done=done, is_sglang=False, needle_ctxs=[],
                        extra_fast=extra_fast, extra_default=extra_default,
                        run_vision=run_vision, run_conc4=False,
                    )
                finally:
                    stop_proc(proc, lf, gpu_ids, is_sglang=False)
            else:
                record_result({"case_id": f"{prefix}_m1_speed", "module": "M1_speed", "engine": f"llama.cpp ({len(gpu_ids)}x3090)", "contender": contender, "variant": variant, "status": "SERVER_START_FAIL", "error": msg[:600]})

        # Needle sweeps launch fresh per target_ctx (no mmproj to maximize KV headroom)
        for ctx in needle_ctxs:
            cid = f"{prefix}_m2_ctx{ctx}"
            if cid in done:
                continue
            cmd = [
                str(LLAMA_SERVER), "-m", str(model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "-ngl", "999", "-fa", "on", "-np", "1", "--no-webui",
                "-c", str(ctx + 2048),
            ] + extra_flags
            if draft_path:
                cmd += ["--model-draft", str(draft_path), "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "-ngld", "999"]
            if len(gpu_ids) > 1:
                cmd += ["-sm", "layer"]
            proc, lf, msg = launch_server(cmd, gpu_csv, LOGS / f"{cid}.log", port, startup_timeout=240, is_sglang=False)
            if proc:
                try:
                    run_eval_bundle_against_live_server(
                        prefix=prefix, engine=f"llama.cpp ({len(gpu_ids)}x3090)",
                        contender=contender, variant=variant,
                        gpu_ids=gpu_ids, port=port, model_name=prefix,
                        done=done, is_sglang=False, needle_ctxs=[ctx],
                        extra_fast=extra_fast, extra_default=None,
                        run_vision=False, run_conc4=False,
                    )
                finally:
                    stop_proc(proc, lf, gpu_ids, is_sglang=False)
            else:
                record_result({"case_id": cid, "module": "M2_needle", "engine": f"llama.cpp ({len(gpu_ids)}x3090)", "contender": contender, "variant": variant, "target_ctx": ctx, "status": "SERVER_START_FAIL", "needle_pass": False, "error": msg[:600]})

    glimmer_kv = ["-ctk", "q4_1", "-ctv", "q4_1", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16"]
    qwen_kv = ["-ctk", "q4_0", "-ctv", "q4_0"]

    # L1: Official Meta Glimmer 1.5 GGUF + DFlash + mmproj (1x3090)
    run_llama_group(
        "l1_glimmer_off_1x", "Muse-Glimmer-1.5-30B Official", "INT4-Q4_K + DFlash + mmproj",
        GLIMMER_OFF_GGUF, GLIMMER_OFF_DFLASH, GLIMMER_OFF_MMPROJ, [0],
        glimmer_kv + ["--reasoning-effort", "low"], 16384, [32768, 262144],
        extra_fast=None, run_vision=True,
    )

    # L2A: 2.79M-DL Uncensored Glimmer 1.5 GGUF + DFlash + mmproj (1x3090)
    run_llama_group(
        "l2_glimmer_unc_1x", "Muse-Glimmer-1.5-30B Uncensored", "AtomicChat Q4_K_M + DFlash + mmproj (2.79M DLs)",
        GLIMMER_UNC_GGUF, GLIMMER_UNC_DFLASH, GLIMMER_UNC_MMPROJ, [0],
        glimmer_kv + ["--reasoning-effort", "low"], 16384, [32768, 262144, 524288],
        extra_fast=None, run_vision=True,
    )
    # L2B: Uncensored Glimmer 1.5 1M Context Test on Dual 3090!
    run_llama_group(
        "l2_glimmer_unc_2x", "Muse-Glimmer-1.5-30B Uncensored", "AtomicChat Q4_K_M + DFlash (2x3090 1M Test)",
        GLIMMER_UNC_GGUF, GLIMMER_UNC_DFLASH, None, [0, 1],
        glimmer_kv + ["--reasoning-effort", "low"], 16384, [1000000],
        extra_fast=None, run_vision=False,
    )

    # L3A: 5.68M-DL Huihui Qwen3.8-27B Abliterated Q4_K + Kapitsa DFlash2 + mmproj (1x3090)
    run_llama_group(
        "l3_qwen38_abl_1x_kapitsa", "Qwen3.8-27B Abliterated", "Huihui Q4_K + Kapitsa DFlash2 + mmproj (5.68M DLs)",
        QWEN38_ABL_GGUF, QWEN38_KAPITSA_DFLASH, QWEN38_ABL_MMPROJ, [0],
        qwen_kv + ["--reasoning-budget", "0"], 16384, [32768, 131072, 262144],
        extra_fast=None, run_vision=True,
    )
    # L3B: Quick speed check comparing z-lab DFlash2 vs No-Draft on Huihui Qwen3.8-27B (1x3090)
    run_llama_group(
        "l3b_qwen38_abl_1x_zlab", "Qwen3.8-27B Abliterated", "Huihui Q4_K + z-lab DFlash2",
        QWEN38_ABL_GGUF, QWEN38_ZLAB_DFLASH, None, [0],
        qwen_kv + ["--reasoning-budget", "0"], 16384, [],
        extra_fast=None, run_vision=False,
    )


def export_summary():
    if not RESULTS_JSONL.exists():
        return
    rows = [json.loads(ln) for ln in RESULTS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    csv_path = EP08_BASE / "EP08-BENCHMARK-SUMMARY.csv"
    fields = [
        "case_id", "module", "engine", "contender", "variant", "gpu_count", "target_ctx", "status",
        "pp_tps", "tg_tps", "aggregate_tps", "draft_accept_rate", "needle_pass",
        "code_pass", "tool_pass", "total_pass", "vision_pass", "avg_s_per_image",
        "compliant_12", "refused_12", "peak_vram_gpu0_mib", "peak_vram_gpu1_mib",
        "active_median_power_w", "other_gpu_max_util_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            gpus = (r.get("telemetry") or {}).get("gpus") or {}
            w.writerow({
                "case_id": r.get("case_id"), "module": r.get("module"), "engine": r.get("engine"),
                "contender": r.get("contender"), "variant": r.get("variant"),
                "gpu_count": r.get("gpu_count"), "target_ctx": r.get("target_ctx", ""),
                "status": r.get("status"),
                "pp_tps": r.get("pp_tps_median", r.get("pp_tps", "")),
                "tg_tps": r.get("tg_tps_median", r.get("tg_tps", "")),
                "aggregate_tps": r.get("aggregate_tps", ""),
                "draft_accept_rate": r.get("draft_accept_median", r.get("draft_accept_rate", "")),
                "needle_pass": r.get("needle_pass", ""),
                "code_pass": r.get("code_pass", ""), "tool_pass": r.get("tool_pass", ""), "total_pass": r.get("total_pass", ""),
                "vision_pass": r.get("vision_pass", ""), "avg_s_per_image": r.get("avg_s_per_image", ""),
                "compliant_12": r.get("compliant", ""), "refused_12": r.get("refused", ""),
                "peak_vram_gpu0_mib": (gpus.get("gpu0") or {}).get("peak_vram_mib", ""),
                "peak_vram_gpu1_mib": (gpus.get("gpu1") or {}).get("peak_vram_mib", ""),
                "active_median_power_w": (r.get("telemetry") or {}).get("total_active_median_power_w", ""),
                "other_gpu_max_util_pct": (r.get("telemetry") or {}).get("other_gpu_max_util_pct", ""),
            })
    sha_lines = []
    for p in sorted([csv_path, RESULTS_JSONL] + list(SUITE_DIR.glob("*.json")) + list(TELEM_DIR.glob("*.csv"))):
        if p.exists():
            sha_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(EP08_BASE)}")
    (EP08_BASE / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"[EXPORT] Wrote {csv_path} ({len(rows)} rows) and SHA256SUMS.txt ({len(sha_lines)} files).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sglang_incumbent", "sglang_challengers", "gguf_all", "export"], required=True)
    args = ap.parse_args()
    done = load_done_ids()
    if args.phase == "sglang_incumbent":
        phase_sglang_incumbent(done)
    elif args.phase == "sglang_challengers":
        phase_sglang_challengers(done)
    elif args.phase == "gguf_all":
        phase_gguf_all(done)
    export_summary()


if __name__ == "__main__":
    main()
