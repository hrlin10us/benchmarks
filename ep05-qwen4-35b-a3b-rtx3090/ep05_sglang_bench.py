#!/usr/bin/env python3
"""EP05 M6 + Gate 15 Benchmark: SGLang + DFlash2 + HiCache + HRRN on 2x RTX 3090 NVLink
Runs identical M2 6-prompt single-stream, 4-way concurrent throughput, and M5 20-task Python Pass@1
against either live King A (Qwen3.8-27B AWQ + DFlash2) or Qwen4-35B-A3B AWQ + RadixArk DFlash2!
"""
import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from ep05_bench import CODING_TASKS, M2_PROMPTS, GpuMonitor, append_jsonl, extract_python_code, load_done_ids

LOGS = Path.home() / "the-load-test/ep05/raw_logs"
LOGS.mkdir(parents=True, exist_ok=True)


def sglang_chat(base_url: str, model_name: str, messages: list, max_tokens: int = 400, enable_thinking: bool = False):
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer stark-local"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall = round(time.time() - t0, 3)
    usage = data.get("usage", {})
    comp_toks = usage.get("completion_tokens", 0)
    prompt_toks = usage.get("prompt_tokens", 0)
    msg = data["choices"][0]["message"].get("content") or ""
    tps = round(comp_toks / max(wall, 0.001), 2)
    return {
        "wall_s": wall,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "effective_tg_tps": tps,
        "content": msg,
    }


def eval_endpoint(label: str, base_url: str, model_name: str, out_jsonl: Path, done: set[str]):
    # 1) Warmup (1 short request so CUDA graphs & caches are warm)
    try:
        sglang_chat(base_url, model_name, [{"role": "user", "content": "Say OK."}], max_tokens=16)
    except Exception as e:
        print(f"[WARMUP ERR] {label}: {e}", flush=True)
        return

    # 2) Single-stream M2 6 prompts
    cid_single = f"m6_sglang_{label}_single6"
    if cid_single not in done:
        mon = GpuMonitor([0, 1])
        mon.start()
        runs = []
        for pid, ptxt in M2_PROMPTS:
            r = sglang_chat(base_url, model_name, [{"role": "user", "content": ptxt}], max_tokens=400, enable_thinking=False)
            runs.append({"prompt_id": pid, **{k: v for k, v in r.items() if k != "content"}, "chars": len(r["content"])})
            print(f"  [{label} single] {pid}: {r['completion_tokens']} tok in {r['wall_s']}s ({r['effective_tg_tps']} tok/s)", flush=True)
        tgs = sorted(x["effective_tg_tps"] for x in runs)
        rec = {
            "case_id": cid_single,
            "label": label,
            "model_name": model_name,
            "status": "success",
            "median_tg_tps": tgs[len(tgs) // 2],
            "runs": runs,
            "telemetry": mon.stop_summary(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        append_jsonl(out_jsonl, rec)
        done.add(cid_single)
        print(f"[DONE] {cid_single} median={rec['median_tg_tps']} tok/s", flush=True)

    # 3) 4-way Concurrent Throughput (the true SGLang + HRRN + HiCache + DFlash2 superpower!)
    cid_conc4 = f"m6_sglang_{label}_conc4"
    if cid_conc4 not in done:
        mon = GpuMonitor([0, 1])
        mon.start()
        batch = M2_PROMPTS[:4]
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(sglang_chat, base_url, model_name, [{"role": "user", "content": ptxt}], 400, False)
                for _, ptxt in batch
            ]
            res_list = [f.result() for f in futs]
        wall_total = round(time.time() - t0, 3)
        tot_toks = sum(r["completion_tokens"] for r in res_list)
        agg_tps = round(tot_toks / max(wall_total, 0.001), 2)
        rec = {
            "case_id": cid_conc4,
            "label": label,
            "model_name": model_name,
            "status": "success",
            "wall_total_s": wall_total,
            "total_completion_tokens": tot_toks,
            "aggregate_tg_tps": agg_tps,
            "per_req": [{k: v for k, v in r.items() if k != "content"} for r in res_list],
            "telemetry": mon.stop_summary(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        append_jsonl(out_jsonl, rec)
        done.add(cid_conc4)
        print(f"[DONE] {cid_conc4} total={tot_toks} tok in {wall_total}s -> AGG={agg_tps} tok/s!", flush=True)

    # 4) Identical M5 20-Task Python Coding Pass@1
    cid_code = f"m6_sglang_{label}_coding20"
    if cid_code not in done:
        passed = 0
        details = []
        speeds = []
        for tid, spec, tests in CODING_TASKS:
            r = sglang_chat(
                base_url,
                model_name,
                [
                    {"role": "system", "content": "Output ONLY valid, self-contained Python 3 code inside one ```python ... ``` block. No explanations."},
                    {"role": "user", "content": spec},
                ],
                max_tokens=700,
                enable_thinking=False,
            )
            code = extract_python_code(r["content"])
            script = code + "\n\n" + tests + "\nprint('PASS_UNITTEST')\n"
            ok = False
            err = ""
            try:
                p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10)
                if p.returncode == 0 and "PASS_UNITTEST" in p.stdout:
                    ok = True
                    passed += 1
                else:
                    err = (p.stderr or p.stdout)[-240:]
            except Exception as e:
                err = str(e)
            speeds.append(r["effective_tg_tps"])
            details.append({"id": tid, "ok": ok, "tg_tps": r["effective_tg_tps"], "err": err})
            print(f"  [{label} code] {tid}: {'PASS' if ok else 'FAIL'} ({r['effective_tg_tps']} tok/s)", flush=True)
        rec = {
            "case_id": cid_code,
            "label": label,
            "model_name": model_name,
            "status": "success",
            "passed": passed,
            "total": len(CODING_TASKS),
            "pass_rate_pct": round(passed / len(CODING_TASKS) * 100, 1),
            "median_tg_tps": round(sorted(speeds)[len(speeds) // 2], 2) if speeds else 0,
            "details": details,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        append_jsonl(out_jsonl, rec)
        done.add(cid_code)
        print(f"[DONE] {cid_code}: {passed}/{len(CODING_TASKS)} ({rec['pass_rate_pct']}%) | med={rec['median_tg_tps']} tok/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model-name", required=True)
    args = ap.parse_args()
    out_jsonl = LOGS / "ep05_sglang_results.jsonl"
    done = load_done_ids(out_jsonl)
    eval_endpoint(args.label, args.base_url, args.model_name, out_jsonl, done)


if __name__ == "__main__":
    main()
