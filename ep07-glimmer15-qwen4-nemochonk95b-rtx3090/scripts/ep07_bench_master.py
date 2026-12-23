#!/usr/bin/env python3
"""EP07 Master Hardware Benchmark Suite on stark-3090 (2x RTX 3090 450W NV4 + 96GB RAM).

Contenders:
  1. Qwen4-35B-A3B (ISTA GSQ-RCO-Q3_K 16GB + CPU ngram-Q8_0 21GB + DFlash-Q8_0, llama.cpp + -lzm on)
  2. Meta Muse-Glimmer-1.5-30B (Official INT4-Q4_K 15.69GB + DFlash 1.88GB, llama.cpp + PR #35154 Hybrid SWA)
  3. Mistral NemoChonk-Nano-95B-A7B-Preview (V3sr Q8_0-MXFP4 53.38GB + MTP 1.93GB, chonk.cpp v2.1.0 CUDA)

Modules per contender (fully resume-safe via JSONL, 1Hz nvidia-smi CSV per run, strict single-GPU isolation):
  - M1: Short/Medium Speed Showdown (No-Draft vs DFlash/MTP, 3 deterministic prompts median)
  - M2: Long-Context Cliff + 50% Depth Needle-in-a-Haystack Retrieval
        (Qwen4: 4K..256K 1x3090 | Glimmer: 4K..512K 1x3090 + 512K/1M 2x3090 | NemoChonk: 64..16K 1x3090 + HN verify)
  - M3: Unified 20-Task Hard Python Coding (14) + JSON Tool-Calling (6) Suite (ep07_coding_tool_suite.py)
  - M4: Summary CSV + JSON + SHA256SUMS generation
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
import urllib.error
import urllib.request
from pathlib import Path

EP07_BASE = Path.home() / "the-load-test/ep07"
EP05_MODELS = Path.home() / "the-load-test/ep05/models"
EP07_MODELS = EP07_BASE / "models"
LOGS = EP07_BASE / "raw_logs"
TELEM_DIR = LOGS / "telemetry"
SUITE_DIR = LOGS / "coding_tool"
LOGS.mkdir(parents=True, exist_ok=True)
TELEM_DIR.mkdir(parents=True, exist_ok=True)
SUITE_DIR.mkdir(parents=True, exist_ok=True)

LLAMA_SERVER = EP07_BASE / "llama.cpp/build/bin/llama-server"
CHONK_BIN = Path.home() / ".local/bin/chonk"
CODING_SUITE = EP07_BASE / "scripts/ep07_coding_tool_suite.py"

QWEN4_MODEL = EP05_MODELS / "ista/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf"
QWEN4_DFLASH = EP05_MODELS / "unsloth/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

GLIMMER_MODEL = EP07_MODELS / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GLIMMER_DFLASH = EP07_MODELS / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

CHONK_MODEL = EP07_MODELS / "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf"
CHONK_MTP = EP07_MODELS / "mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf"

RESULTS_JSONL = LOGS / "ep07_results.jsonl"

# 3 deterministic engineering prompts (~120-450 tokens) for apples-to-apples speed median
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
        "Walk through why Mixture-of-Experts (MoE) models with small active parameter counts pair well with DFlash or MTP speculative decoding on consumer GPUs, and identify the exact bottleneck when offloading experts to DDR5 RAM over PCIe."
    ),
]

SHORT_HN_PROMPTS = [
    ("hn1", "Write a fast Python merge sort function with type hints and brief complexity notes."),
    ("hn2", "Explain TCP congestion control (AIMD, slow start, fast recovery) in 180 words."),
    ("hn3", "List 5 concrete ways to reduce VRAM footprint when serving MoE models on 24GB GPUs."),
]


class GpuTelemetryRecorder:
    """1Hz nvidia-smi telemetry collector writing raw CSV + returning verified summary."""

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
                        text=True,
                        timeout=3,
                    )
                    snap = {}
                    for line in out.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 6:
                            idx = int(parts[0])
                            vram = float(parts[1])
                            pwr = float(parts[2])
                            temp = float(parts[3])
                            util = float(parts[4])
                            mutil = float(parts[5])
                            snap[idx] = {"vram": vram, "pwr": pwr, "temp": temp, "util": util, "mutil": mutil}
                            w.writerow([f"{t0:.2f}", idx, vram, pwr, temp, util, mutil])
                    if snap:
                        self.samples.append(snap)
                        f.flush()
                except Exception:
                    pass
                dt = time.time() - t0
                self._stop.wait(max(0.05, 1.0 - dt))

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
            "telemetry_csv": str(self.csv_path.relative_to(EP07_BASE)),
        }


def load_done_ids() -> set[str]:
    done = set()
    if RESULTS_JSONL.exists():
        for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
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
    print(f"[RECORDED] {rec['case_id']} | status={rec.get('status')} | tg={rec.get('tg_tps_median', rec.get('tg_tps'))} tok/s | pp={rec.get('pp_tps_median', rec.get('pp_tps'))} tok/s", flush=True)


def wait_server_ready(proc, port: int, timeout_s: int = 240) -> tuple[bool, str]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, f"server_exited_rc_{proc.returncode}"
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:
                    if r.status == 200:
                        return True, f"ready_in_{time.time() - t0:.1f}s"
            except Exception:
                pass
        time.sleep(1.5)
    return False, f"startup_timeout_{timeout_s}s"


def wait_gpus_clean(gpu_ids: list[int], max_wait_s: int = 30):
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
                if len(parts) >= 2 and int(parts[0]) in gpu_ids:
                    if float(parts[1]) > 1200.0:
                        ok = False
            if ok:
                return
        except Exception:
            return
        time.sleep(1.5)


def stop_proc(proc, lf, gpu_ids: list[int] | None = None):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=5)
    # Also ensure no orphan llama-server / chonk worker keeps VRAM allocated
    subprocess.run(["pkill", "-9", "-f", "ep07/llama.cpp/build/bin/llama-server"], stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-9", "-f", ".local/share/chonk"], stderr=subprocess.DEVNULL)
    if lf:
        try:
            lf.close()
        except Exception:
            pass
    wait_gpus_clean(gpu_ids or [0, 1], max_wait_s=25)
    time.sleep(1.5)


def launch_server(cmd: list[str], gpu_csv: str, log_path: Path, port: int, startup_timeout: int = 240):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_csv
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # Help NCCL / CUDA libs if present
    nccl_lib = "/home/bench/AI_Workspace/LLM_GPU1/sglang_latest_env/lib/python3.12/site-packages/nvidia/nccl/lib"
    if os.path.isdir(nccl_lib):
        env["LD_LIBRARY_PATH"] = nccl_lib + ":" + env.get("LD_LIBRARY_PATH", "")
    lf = log_path.open("w", encoding="utf-8")
    lf.write(f"# CMD: CUDA_VISIBLE_DEVICES={gpu_csv} {' '.join(cmd)}\n")
    lf.flush()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    ok, msg = wait_server_ready(proc, port, timeout_s=startup_timeout)
    if not ok:
        gids = [int(x) for x in gpu_csv.split(",") if x.strip().isdigit()]
        stop_proc(proc, lf, gids)
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        return None, None, f"{msg} | tail={tail}"
    return proc, lf, msg


def chat_call(port: int, model: str, prompt: str, max_tokens: int = 256, timeout: int = 600, extra_body: dict | None = None) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra_body:
        payload.update(extra_body)
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8", errors="replace"))
    wall_s = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    p_tok = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    c_tok = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    pp_ms = float(timings.get("prompt_ms") or 0.0)
    tg_ms = float(timings.get("predicted_ms") or 0.0)
    pp_tps = float(timings.get("prompt_per_second") or (p_tok / (pp_ms / 1000.0) if pp_ms > 0 else 0.0))
    tg_tps = float(timings.get("predicted_per_second") or (c_tok / (tg_ms / 1000.0) if tg_ms > 0 else (c_tok / wall_s if wall_s > 0 else 0.0)))
    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    accept_rate = round(draft_acc / draft_n, 4) if (draft_n and draft_n > 0 and draft_acc is not None) else None
    return {
        "wall_s": round(wall_s, 3),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "pp_ms": round(pp_ms, 1),
        "tg_ms": round(tg_ms, 1),
        "draft_n": draft_n,
        "draft_accepted": draft_acc,
        "draft_accept_rate": accept_rate,
        "finish_reason": data["choices"][0].get("finish_reason"),
        "content_preview": content[:400],
        "reasoning_preview": reasoning[:400],
        "reasoning_len": len(reasoning),
    }


def tokenize_len(port: int, text: str) -> int | None:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        toks = d.get("tokens")
        if isinstance(toks, list):
            return len(toks)
    except Exception:
        pass
    return None


def build_needle_prompt(target_tokens: int, needle_key: str, port: int | None = None) -> str:
    """Build a deterministic engineering log haystack accurately calibrated to ~90% of target_tokens."""
    topics = [
        "PCIe Gen4 x16 link retraining logged 16.0 GT/s stable bandwidth across slot 0 with AER counters at zero.",
        "NVLink bridge lane audit confirmed four active 25 GB/s links between Ampere SM86 dies under sustained P2P copy.",
        "FlashAttention tile scheduler allocated shared SRAM banks without bank conflicts for head dimension 128.",
        "Thermistor channel three on VRMs settled at 64.2C after 180 seconds of steady 330W power cap draw.",
        "Paged KV cache allocator compacted 64 fragmented blocks in 0.42ms during mixed batch prefill.",
        "NUMA memory policy pinned DDR5 expert weight buffers to node 0 to avoid cross-socket latency penalties.",
        "Speculative verification kernel checked 15 candidate tokens in a single forward pass with 4.7 average yield.",
        "CUDA stream synchronization completed barrier wait in 14 microseconds prior to all-reduce broadcast.",
    ]
    header = "You are auditing a long engineering telemetry transcript. Read carefully and reply ONLY with the exact verification key string found inside the log. Do not explain."
    footer = "\nQuestion: What is the exact official Stark Lab verification key for EP07 mentioned in the CRITICAL AUDIT CHECKPOINT? Output ONLY the key string."

    # Calibrate exact tokens per line against live server /tokenize endpoint!
    sample_lines = [f"[LOG-{i:06d}] seq={(i * 31337) % 99991:05d} tick={i * 17 % 10000:04d} {topics[i % len(topics)]}" for i in range(16)]
    sample_toks = tokenize_len(port, "\n".join(sample_lines)) if port else None
    toks_per_line = (sample_toks / 16.0) if (sample_toks and sample_toks > 100) else 44.0
    overhead_toks = (tokenize_len(port, header + footer) if port else None) or 120

    # Target 88% of target_tokens so prompt + chat template + 1024 output always fits cleanly inside -c
    budget = max(512, int(target_tokens * 0.88) - overhead_toks)
    total_lines = max(12, int(budget // toks_per_line))
    needle_idx = total_lines // 2
    lines = [header]
    for i in range(total_lines):
        if i == needle_idx:
            lines.append(
                f"[LOG-{i:06d}] CRITICAL AUDIT CHECKPOINT: The official Stark Lab verification key for EP07 is {needle_key} (record this exact code verbatim)."
            )
        else:
            t = topics[(i * 7 + (i // 13)) % len(topics)]
            lines.append(f"[LOG-{i:06d}] seq={(i * 31337) % 99991:05d} tick={i * 17 % 10000:04d} {t}")
    lines.append(footer)
    return "\n".join(lines)


def run_speed_case(
    case_id: str,
    contender: str,
    variant: str,
    cmd: list[str],
    gpu_ids: list[int],
    port: int,
    model_name: str,
    prompts: list[tuple[str, str]],
    max_tokens: int,
    done: set[str],
    extra_meta: dict | None = None,
):
    if case_id in done:
        print(f"[SKIP] {case_id} already recorded", flush=True)
        return
    gpu_csv = ",".join(str(g) for g in gpu_ids)
    log_path = LOGS / f"srv_{case_id}.log"
    telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"telem_{case_id}.csv")
    print(f"\n=== RUNNING {case_id} (GPUs={gpu_csv}) ===", flush=True)
    telem.start()
    proc, lf, ready_msg = launch_server(cmd, gpu_csv, log_path, port)
    if not proc:
        tsum = telem.stop_summary()
        record_result({
            "case_id": case_id,
            "module": "M1_speed",
            "contender": contender,
            "variant": variant,
            "gpu_count": len(gpu_ids),
            "status": "SERVER_START_FAIL",
            "error": ready_msg,
            "telemetry": tsum,
            **(extra_meta or {}),
        })
        return
    runs = []
    status = "OK"
    err_msg = ""
    try:
        # Warmup 16 tokens
        try:
            chat_call(port, model_name, "Say OK.", max_tokens=16, timeout=120)
        except Exception:
            pass
        for pid, ptxt in prompts:
            try:
                r = chat_call(port, model_name, ptxt, max_tokens=max_tokens, timeout=300)
                r["prompt_id"] = pid
                runs.append(r)
                print(f"  [{case_id}] {pid}: pp={r['pp_tps']} tg={r['tg_tps']} tok/s | wall={r['wall_s']}s | c_tok={r['completion_tokens']} | acc={r['draft_accept_rate']}", flush=True)
            except Exception as exc:
                runs.append({"prompt_id": pid, "error": str(exc)})
                status = "PARTIAL_FAIL"
                err_msg = str(exc)
    finally:
        stop_proc(proc, lf, gpu_ids)
        tsum = telem.stop_summary()

    valid_tg = [r["tg_tps"] for r in runs if "tg_tps" in r and r["tg_tps"] > 0]
    valid_pp = [r["pp_tps"] for r in runs if "pp_tps" in r and r["pp_tps"] > 0]
    valid_acc = [r["draft_accept_rate"] for r in runs if r.get("draft_accept_rate") is not None]
    if not valid_tg:
        status = "ALL_FAIL"
    record_result({
        "case_id": case_id,
        "module": "M1_speed",
        "contender": contender,
        "variant": variant,
        "gpu_count": len(gpu_ids),
        "status": status,
        "ready_msg": ready_msg,
        "error": err_msg,
        "tg_tps_median": round(statistics.median(valid_tg), 2) if valid_tg else 0.0,
        "pp_tps_median": round(statistics.median(valid_pp), 2) if valid_pp else 0.0,
        "draft_accept_median": round(statistics.median(valid_acc), 4) if valid_acc else None,
        "runs": runs,
        "telemetry": tsum,
        **(extra_meta or {}),
    })


def run_needle_sweep(
    prefix: str,
    contender: str,
    variant: str,
    cmd_builder,
    gpu_ids: list[int],
    port: int,
    model_name: str,
    ctx_list: list[int],
    done: set[str],
    per_ctx_restart: bool = True,
):
    """Run Long-Context Cliff + 50% Depth Needle retrieval across ctx_list."""
    gpu_csv = ",".join(str(g) for g in gpu_ids)
    for ctx in ctx_list:
        case_id = f"{prefix}_ctx{ctx}"
        if case_id in done:
            print(f"[SKIP] {case_id} already recorded", flush=True)
            continue
        cmd = cmd_builder(ctx)
        log_path = LOGS / f"srv_{case_id}.log"
        telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"telem_{case_id}.csv")
        needle_key = f"STARK-EP07-{ctx}-{abs(hash(case_id)) % 9000 + 1000}"
        print(f"\n=== NEEDLE & CLIFF {case_id} (target_ctx={ctx}, GPUs={gpu_csv}) ===", flush=True)
        telem.start()
        proc, lf, ready_msg = launch_server(cmd, gpu_csv, log_path, port, startup_timeout=300)
        if not proc:
            tsum = telem.stop_summary()
            is_oom = "out of memory" in ready_msg.lower() or "failed to allocate" in ready_msg.lower() or "cudaMalloc" in ready_msg
            record_result({
                "case_id": case_id,
                "module": "M2_context_needle",
                "contender": contender,
                "variant": variant,
                "gpu_count": len(gpu_ids),
                "target_ctx": ctx,
                "status": "OOM_AT_LOAD" if is_oom else "SERVER_START_FAIL",
                "needle_pass": False,
                "error": ready_msg[-600:],
                "telemetry": tsum,
            })
            if is_oom:
                print(f"  [OOM] {case_id} hit VRAM wall at load; skipping larger contexts in this sweep.", flush=True)
                break
            continue
        try:
            prompt_txt = build_needle_prompt(ctx, needle_key, port=port)
            timeout_s = 1200 if ctx >= 262144 else 480
            res = chat_call(port, model_name, prompt_txt, max_tokens=1024, timeout=timeout_s)
            content_out = res["content_preview"] or ""
            reason_out = res.get("reasoning_preview") or ""
            passed_content = needle_key in content_out
            passed_reason = needle_key in reason_out
            passed = passed_content or passed_reason
            record_result({
                "case_id": case_id,
                "module": "M2_context_needle",
                "contender": contender,
                "variant": variant,
                "gpu_count": len(gpu_ids),
                "target_ctx": ctx,
                "status": "OK",
                "needle_key": needle_key,
                "needle_pass": passed,
                "needle_in_content": passed_content,
                "needle_in_reasoning": passed_reason,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "pp_tps": res["pp_tps"],
                "tg_tps": res["tg_tps"],
                "wall_s": res["wall_s"],
                "draft_accept_rate": res["draft_accept_rate"],
                "output_preview": content_out,
                "reasoning_preview": reason_out[:240],
                "telemetry": telem.stop_summary(),
            })
        except Exception as exc:
            err_s = str(exc)
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
            is_oom = "out of memory" in (err_s + tail).lower()
            record_result({
                "case_id": case_id,
                "module": "M2_context_needle",
                "contender": contender,
                "variant": variant,
                "gpu_count": len(gpu_ids),
                "target_ctx": ctx,
                "status": "OOM_AT_INFER" if is_oom else "INFER_ERROR",
                "needle_pass": False,
                "error": f"{err_s} | log_tail={tail}",
                "telemetry": telem.stop_summary(),
            })
            if is_oom:
                break
        finally:
            stop_proc(proc, lf, gpu_ids)


def run_coding_tool_case(
    case_id: str,
    contender: str,
    variant: str,
    cmd: list[str],
    gpu_ids: list[int],
    port: int,
    model_name: str,
    done: set[str],
):
    if case_id in done:
        print(f"[SKIP] {case_id} already recorded", flush=True)
        return
    gpu_csv = ",".join(str(g) for g in gpu_ids)
    log_path = LOGS / f"srv_{case_id}.log"
    out_json = SUITE_DIR / f"{case_id}.json"
    telem = GpuTelemetryRecorder(gpu_ids, TELEM_DIR / f"telem_{case_id}.csv")
    print(f"\n=== 20-TASK CODING + TOOL SUITE: {case_id} (GPUs={gpu_csv}) ===", flush=True)
    telem.start()
    proc, lf, ready_msg = launch_server(cmd, gpu_csv, log_path, port, startup_timeout=240)
    if not proc:
        tsum = telem.stop_summary()
        record_result({
            "case_id": case_id,
            "module": "M3_coding_tool",
            "contender": contender,
            "variant": variant,
            "gpu_count": len(gpu_ids),
            "status": "SERVER_START_FAIL",
            "error": ready_msg,
            "telemetry": tsum,
        })
        return
    try:
        r = subprocess.run(
            [
                sys.executable,
                str(CODING_SUITE),
                "--endpoint", f"http://127.0.0.1:{port}",
                "--model", model_name,
                "--label", case_id,
                "--max-tokens", "4096",
                "--timeout", "240",
                "--out-json", str(out_json),
            ],
            capture_output=False,
            text=True,
            timeout=3600,
        )
        suite_data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
        record_result({
            "case_id": case_id,
            "module": "M3_coding_tool",
            "contender": contender,
            "variant": variant,
            "gpu_count": len(gpu_ids),
            "status": "OK" if r.returncode == 0 else f"SUITE_RC_{r.returncode}",
            "code_pass": suite_data.get("code_pass", 0),
            "code_total": suite_data.get("code_total", 14),
            "tool_pass": suite_data.get("tool_pass", 0),
            "tool_total": suite_data.get("tool_total", 6),
            "total_pass": suite_data.get("total_pass", 0),
            "total_tasks": suite_data.get("total_tasks", 20),
            "tg_tps": suite_data.get("avg_tps", 0.0),
            "total_wall_s": suite_data.get("total_wall_s", 0.0),
            "suite_json": str(out_json.relative_to(EP07_BASE)),
            "telemetry": telem.stop_summary(),
        })
    except Exception as exc:
        record_result({
            "case_id": case_id,
            "module": "M3_coding_tool",
            "contender": contender,
            "variant": variant,
            "gpu_count": len(gpu_ids),
            "status": "SUITE_ERROR",
            "error": str(exc),
            "telemetry": telem.stop_summary(),
        })
    finally:
        stop_proc(proc, lf, gpu_ids)


def phase_qwen4(done: set[str]):
    port = 8191
    base_args = [
        str(LLAMA_SERVER),
        "-m", str(QWEN4_MODEL),
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "999", "-fa", "on", "-lzm", "on",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "-np", "1", "--no-webui",
    ]
    dflash_args = [
        "--model-draft", str(QWEN4_DFLASH),
        "--spec-type", "draft-dflash",
        "--spec-draft-n-max", "15",
        "-ngld", "999",
    ]
    # M1: Speed baseline vs DFlash
    run_speed_case(
        "m1_qwen4_1x_nodraft", "Qwen4-35B-A3B", "GSQ-RCO-Q3_K (No Draft)",
        base_args + ["-c", "16384"], [0], port, "qwen4", SPEED_PROMPTS, 256, done,
    )
    run_speed_case(
        "m1_qwen4_1x_dflash", "Qwen4-35B-A3B", "GSQ-RCO-Q3_K + DFlash-Q8_0",
        base_args + dflash_args + ["-c", "16384"], [0], port, "qwen4", SPEED_PROMPTS, 256, done,
    )
    # M2: Long Context 4K -> 32K -> 128K -> 256K (1x 3090)
    run_needle_sweep(
        "m2_qwen4_1x_dflash", "Qwen4-35B-A3B", "GSQ-RCO-Q3_K + DFlash + Q4_0 KV",
        lambda c: base_args + dflash_args + ["-c", str(c + 2048)],
        [0], port, "qwen4", [4096, 32768, 131072, 262144], done,
    )
    # M3: Unified 20-task Coding + Tool-Calling
    run_coding_tool_case(
        "m3_qwen4_1x_dflash", "Qwen4-35B-A3B", "GSQ-RCO-Q3_K + DFlash-Q8_0",
        base_args + dflash_args + ["-c", "16384"], [0], port, "qwen4", done,
    )


def phase_glimmer(done: set[str]):
    port = 8192
    # Official Meta PR #35154 Hybrid SWA flags
    base_args = [
        str(LLAMA_SERVER),
        "-m", str(GLIMMER_MODEL),
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "999", "-fa", "on",
        "-ctk", "q4_1", "-ctv", "q4_1",
        "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
        "-np", "1", "--no-webui",
    ]
    dflash_args = [
        "--model-draft", str(GLIMMER_DFLASH),
        "--spec-type", "draft-dflash",
        "--spec-draft-n-max", "15",
        "-ngld", "999",
    ]
    # M1: Speed baseline vs DFlash (1x 3090)
    run_speed_case(
        "m1_glimmer_1x_nodraft", "Muse-Glimmer-1.5-30B", "INT4-Q4_K Hybrid SWA (No Draft)",
        base_args + ["-c", "16384"], [0], port, "glimmer", SPEED_PROMPTS, 256, done,
    )
    run_speed_case(
        "m1_glimmer_1x_dflash", "Muse-Glimmer-1.5-30B", "INT4-Q4_K Hybrid SWA + DFlash",
        base_args + dflash_args + ["-c", "16384"], [0], port, "glimmer", SPEED_PROMPTS, 256, done,
    )
    # M2A: 1x RTX 3090 (24GB) Context Cliff up to 512K!
    run_needle_sweep(
        "m2_glimmer_1x_dflash", "Muse-Glimmer-1.5-30B", "INT4-Q4_K Hybrid SWA + DFlash (1x 3090)",
        lambda c: base_args + dflash_args + ["-c", str(c + 2048)],
        [0], port, "glimmer", [4096, 32768, 131072, 262144, 524288], done,
    )
    # M2B: 2x RTX 3090 (48GB NVLink) push to 512K & 1M!
    run_needle_sweep(
        "m2_glimmer_2x_dflash", "Muse-Glimmer-1.5-30B", "INT4-Q4_K Hybrid SWA + DFlash (2x 3090 NVLink)",
        lambda c: base_args + dflash_args + ["-c", str(c + 2048), "-sm", "layer"],
        [0, 1], port, "glimmer", [524288, 1000000], done,
    )
    # M3: Unified 20-task Coding + Tool-Calling (1x 3090)
    run_coding_tool_case(
        "m3_glimmer_1x_dflash", "Muse-Glimmer-1.5-30B", "INT4-Q4_K Hybrid SWA + DFlash",
        base_args + dflash_args + ["-c", "16384"], [0], port, "glimmer", done,
    )


def phase_chonk(done: set[str]):
    port = 8193
    # chonk.cpp v2.1.0 flags verified via `chonk --help`
    def build_chonk_cmd(ctx: int, use_mtp: bool = True, ubatch: int | None = 512, sniper: bool = False, ludicrous: bool = False):
        cmd = [
            str(CHONK_BIN),
            "-m", str(CHONK_MODEL),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(ctx),
            "-np", "1",
        ]
        if ubatch is not None:
            cmd += ["-ub", str(ubatch)]
        if use_mtp:
            cmd += ["-md", str(CHONK_MTP)]
        if sniper:
            cmd += ["--experimental-sniper"]
        if ludicrous:
            cmd += ["--ludicrous"]
        return cmd

    # M1: Default ub=4096 already recorded; now test official --ubatch 512 (frees 3.8GiB MoE cache), --experimental-sniper, and --ludicrous!
    run_speed_case(
        "m1_chonk95b_1x_ub512_nomtp", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 (No MTP)",
        build_chonk_cmd(8192, use_mtp=False, ubatch=512), [0], port, "nemochonk", SPEED_PROMPTS, 256, done,
    )
    run_speed_case(
        "m1_chonk95b_1x_ub512_mtp", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 + MTP",
        build_chonk_cmd(8192, use_mtp=True, ubatch=512), [0], port, "nemochonk", SPEED_PROMPTS, 256, done,
    )
    run_speed_case(
        "m1_chonk95b_1x_ub512_sniper_mtp", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 + Sniper + MTP",
        build_chonk_cmd(8192, use_mtp=True, ubatch=512, sniper=True), [0], port, "nemochonk", SPEED_PROMPTS, 256, done,
    )
    run_speed_case(
        "m1_chonk95b_1x_ub512_ludicrous_mtp", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 + Ludicrous + MTP",
        build_chonk_cmd(8192, use_mtp=True, ubatch=512, sniper=True, ludicrous=True), [0], port, "nemochonk", SHORT_HN_PROMPTS, 256, done,
    )
    # M2: Long Context Decay Curve (1K -> 4K -> 8K -> 16K -> 32K) on 1x 3090 + 96GB RAM (-ub 512)
    run_needle_sweep(
        "m2_chonk95b_1x_ub512_mtp", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 + MTP (1x 3090)",
        lambda c: build_chonk_cmd(max(8192, c + 2048), use_mtp=True, ubatch=512),
        [0], port, "nemochonk", [1024, 4096, 8192, 16384, 32768], done,
    )
    # M3A: Unified 20-task Coding + Tool-Calling (Normal lossless -ub 512 + MTP)
    run_coding_tool_case(
        "m3_chonk95b_1x_ub512_mtp", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 + MTP",
        build_chonk_cmd(16384, use_mtp=True, ubatch=512), [0], port, "nemochonk", done,
    )
    # M3B: Unified 20-task Coding + Tool-Calling (--ludicrous cold-tail pruning accuracy check!)
    run_coding_tool_case(
        "m3_chonk95b_1x_ub512_ludicrous", "NemoChonk-Nano-95B-A7B", "Q8_0-MXFP4 chonk v2.1 -ub 512 + Ludicrous + MTP",
        build_chonk_cmd(16384, use_mtp=True, ubatch=512, sniper=True, ludicrous=True), [0], port, "nemochonk", done,
    )


def export_summary():
    if not RESULTS_JSONL.exists():
        return
    rows = []
    for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    csv_path = EP07_BASE / "EP07-BENCHMARK-SUMMARY.csv"
    fields = [
        "case_id", "module", "contender", "variant", "gpu_count", "target_ctx",
        "status", "pp_tps", "tg_tps", "draft_accept_rate", "needle_pass",
        "code_pass", "tool_pass", "total_pass", "peak_vram_gpu0_mib",
        "peak_vram_gpu1_mib", "active_median_power_w", "other_gpu_max_util_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            gpus = (r.get("telemetry") or {}).get("gpus") or {}
            w.writerow({
                "case_id": r.get("case_id"),
                "module": r.get("module"),
                "contender": r.get("contender"),
                "variant": r.get("variant"),
                "gpu_count": r.get("gpu_count"),
                "target_ctx": r.get("target_ctx", ""),
                "status": r.get("status"),
                "pp_tps": r.get("pp_tps_median", r.get("pp_tps", "")),
                "tg_tps": r.get("tg_tps_median", r.get("tg_tps", "")),
                "draft_accept_rate": r.get("draft_accept_median", r.get("draft_accept_rate", "")),
                "needle_pass": r.get("needle_pass", ""),
                "code_pass": r.get("code_pass", ""),
                "tool_pass": r.get("tool_pass", ""),
                "total_pass": r.get("total_pass", ""),
                "peak_vram_gpu0_mib": (gpus.get("gpu0") or {}).get("peak_vram_mib", ""),
                "peak_vram_gpu1_mib": (gpus.get("gpu1") or {}).get("peak_vram_mib", ""),
                "active_median_power_w": (r.get("telemetry") or {}).get("total_active_median_power_w", ""),
                "other_gpu_max_util_pct": (r.get("telemetry") or {}).get("other_gpu_max_util_pct", ""),
            })
    # SHA256SUMS
    sha_lines = []
    for p in sorted([csv_path, RESULTS_JSONL] + list(SUITE_DIR.glob("*.json")) + list(TELEM_DIR.glob("*.csv"))):
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sha_lines.append(f"{h}  {p.relative_to(EP07_BASE)}")
    (EP07_BASE / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"[EXPORT] Wrote {csv_path} ({len(rows)} rows) and SHA256SUMS.txt ({len(sha_lines)} files).", flush=True)


def phase_bonus(done: set[str]):
    """Bonus Overthinking Antidote (--reasoning-budget 1536) for Qwen4 & Glimmer on identical 20-task suite."""
    # Qwen4 with --reasoning-budget 1536
    q_cmd = [
        str(LLAMA_SERVER),
        "-m", str(QWEN4_MODEL),
        "--host", "127.0.0.1", "--port", "8191",
        "-ngl", "999", "-fa", "on", "-lzm", "on",
        "-ctk", "q4_0", "-ctv", "q4_0",
        "-np", "1", "--no-webui", "-c", "16384",
        "--model-draft", str(QWEN4_DFLASH),
        "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "-ngld", "999",
        "--reasoning-budget", "1536",
    ]
    run_coding_tool_case(
        "m3_qwen4_1x_dflash_rb1536", "Qwen4-35B-A3B", "GSQ-RCO-Q3_K + DFlash (--reasoning-budget 1536)",
        q_cmd, [0], 8191, "qwen4", done,
    )
    # Glimmer 1.5 with --reasoning-budget 1536
    g_cmd = [
        str(LLAMA_SERVER),
        "-m", str(GLIMMER_MODEL),
        "--host", "127.0.0.1", "--port", "8192",
        "-ngl", "999", "-fa", "on",
        "-ctk", "q4_1", "-ctv", "q4_1",
        "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
        "-np", "1", "--no-webui", "-c", "16384",
        "--model-draft", str(GLIMMER_DFLASH),
        "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "-ngld", "999",
        "--reasoning-budget", "1536",
    ]
    run_coding_tool_case(
        "m3_glimmer_1x_dflash_rb1536", "Muse-Glimmer-1.5-30B", "INT4-Q4_K Hybrid SWA + DFlash (--reasoning-budget 1536)",
        g_cmd, [0], 8192, "glimmer", done,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["qwen4", "glimmer", "chonk", "bonus", "all", "export"], default="all")
    args = ap.parse_args()
    done = load_done_ids()
    if args.phase in ("qwen4", "all"):
        phase_qwen4(done)
        done = load_done_ids()
    if args.phase in ("glimmer", "all"):
        phase_glimmer(done)
        done = load_done_ids()
    if args.phase in ("chonk", "all"):
        phase_chonk(done)
        done = load_done_ids()
    if args.phase in ("bonus", "all"):
        phase_bonus(done)
    export_summary()


if __name__ == "__main__":
    main()
