#!/usr/bin/env python3
"""EP05: Qwen4-35B-A3B on 1x vs 2x RTX 3090 (24GB / 48GB) Scientific Benchmark Suite
Modules:
  M1: Single-3090 Quant & Speed Showdown (llama-bench + 1Hz GPU telemetry)
  M2: Built-in MTP vs Separate Q8_0 MTP vs No Speculation (real 6-prompt streaming decode)
  M3: 1x vs 2x RTX 3090 Scaling (layer vs row split) + Q8_0 (38.2 GB) Near-Lossless Reference
  M4: Long-Context Cliff (4K -> 16K -> 32K -> 64K -> 128K -> 256K) + KV F16 vs Q8_0 vs Q4_0 + Needle Retrieval
  M5: Verifiable 20-Task Python Coding & Reasoning Pass@1 (GSQ-RCO Q3_K vs Q4_K_S vs Unsloth UD-IQ4_XS vs Q8_0 + Engram IQ4_NL vs Q8_0)
Strict single-GPU isolation for M1/M2/M4-1x, resume-safe JSONL logs, zero omitted OOMs.
"""
import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path.home() / "the-load-test/ep05"
BIN = BASE / "llama.cpp/build/bin"
MODELS = BASE / "models"
LOGS = BASE / "raw_logs"
LOGS.mkdir(parents=True, exist_ok=True)

LLAMA_BENCH = BIN / "llama-bench"
LLAMA_SERVER = BIN / "llama-server"

MODEL_MAP = {
    "ista_q3_k":     MODELS / "ista/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf",
    "unsloth_iq4xs": MODELS / "unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "ista_q4_k_s":   MODELS / "ista/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf",
    "unsloth_q4km":  MODELS / "unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "unsloth_q8_0":  MODELS / "unsloth/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
}
MTP_Q8 = MODELS / "unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
DFLASH_Q8 = MODELS / "unsloth/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
NGRAM_Q8 = MODELS / "ista/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
MMPROJ = MODELS / "unsloth/mmproj-BF16.gguf"


def ensure_mix_iq4xs_q8engram() -> Path | None:
    """Create a clean 2-shard symlink pair: Unsloth UD-IQ4_XS weights (shard1) + ISTA Q8_0 Engram (shard2)."""
    s1 = MODEL_MAP["unsloth_iq4xs"]
    s2 = NGRAM_Q8
    if not s1.exists() or not s2.exists():
        return None
    mdir = MODELS / "mix_iq4xs_q8engram"
    mdir.mkdir(parents=True, exist_ok=True)
    d1 = mdir / "Qwen4-35B-A3B-Mix-IQ4XS-Q8Engram-00001-of-00002.gguf"
    d2 = mdir / "Qwen4-35B-A3B-Mix-IQ4XS-Q8Engram-00002-of-00002.gguf"
    for src, dst in ((s1, d1), (s2, d2)):
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(str(src), str(dst))
    return d1


class GpuMonitor:
    """1Hz nvidia-smi telemetry collector for exact VRAM peak, power median, and temp."""
    def __init__(self, gpu_ids: list[int]):
        self.gpu_ids = gpu_ids
        self.samples = []
        self._stop = threading.Event()
        self._thr = None

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=5
                )
                row = {}
                for ln in out.strip().splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 5:
                        idx = int(parts[0])
                        row[idx] = {
                            "util": float(parts[1]),
                            "vram_mib": float(parts[2]),
                            "power_w": float(parts[3]),
                            "temp_c": float(parts[4]),
                        }
                self.samples.append(row)
            except Exception:
                pass
            self._stop.wait(1.0)

    def stop_summary(self) -> dict:
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=3)
        if not self.samples:
            return {}
        per_gpu = {}
        for g in self.gpu_ids:
            vrams = [s[g]["vram_mib"] for s in self.samples if g in s]
            pwrs = [s[g]["power_w"] for s in self.samples if g in s]
            utils = [s[g]["util"] for s in self.samples if g in s]
            temps = [s[g]["temp_c"] for s in self.samples if g in s]
            if not vrams:
                continue
            act_p = sorted([p for p, u in zip(pwrs, utils) if u >= 15]) or sorted(pwrs)
            per_gpu[f"gpu{g}"] = {
                "samples": len(vrams),
                "peak_vram_mib": round(max(vrams), 1),
                "active_median_power_w": round(act_p[len(act_p) // 2], 1),
                "peak_power_w": round(max(pwrs), 1),
                "max_temp_c": round(max(temps), 1),
            }
        # Track sibling GPU isolation when single GPU requested
        other_max = 0.0
        for s in self.samples:
            for idx, vals in s.items():
                if idx not in self.gpu_ids:
                    other_max = max(other_max, vals["util"])
        return {"gpus": per_gpu, "other_gpu_max_util_pct": round(other_max, 1)}


def append_jsonl(path: Path, rec: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_done_ids(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(json.loads(ln)["case_id"])
                except Exception:
                    pass
    return done


def run_llama_bench(case_id: str, model_key: str, gpu_csv: str, extra_args: list[str], out_jsonl: Path, done: set[str]):
    if case_id in done:
        print(f"[SKIP] {case_id}", flush=True)
        return
    mpath = MODEL_MAP[model_key]
    if not mpath.exists():
        print(f"[WAIT/MISSING] {mpath} not found", flush=True)
        return
    gpu_ids = [int(x) for x in gpu_csv.split(",")]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_csv
    cmd = [
        str(LLAMA_BENCH),
        "-m", str(mpath),
        "-ngl", "99",
        "-fa", "on",
        "-r", "3",
        "-o", "json",
        *extra_args,
    ]
    print(f"[BENCH] {case_id} | GPUs={gpu_csv} | {' '.join(extra_args)}", flush=True)
    mon = GpuMonitor(gpu_ids)
    mon.start()
    t0 = time.time()
    rec = {
        "case_id": case_id,
        "model_key": model_key,
        "model_file": mpath.name,
        "gpus": gpu_csv,
        "extra_args": extra_args,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        rec["wall_sec"] = round(time.time() - t0, 2)
        rec["rc"] = p.returncode
        rec["telemetry"] = mon.stop_summary()
        if p.returncode == 0 and p.stdout.strip():
            rec["status"] = "success"
            rec["bench_rows"] = json.loads(p.stdout)
            for row in rec["bench_rows"]:
                print(f"  -> pp={row.get('n_prompt')} tg={row.get('n_gen')} d={row.get('n_depth')} | avg_ts={row.get('avg_ts',0):.2f} +/- {row.get('stddev_ts',0):.2f} tok/s", flush=True)
        else:
            rec["status"] = "oom_or_error"
            rec["stderr"] = (p.stderr or "")[-800:]
            print(f"  -> FAIL rc={p.returncode}: {rec['stderr'][-200:]}", flush=True)
    except Exception as e:
        rec["wall_sec"] = round(time.time() - t0, 2)
        rec["telemetry"] = mon.stop_summary()
        rec["status"] = "oom_or_error"
        rec["stderr"] = str(e)
        print(f"  -> EXC: {e}", flush=True)
    append_jsonl(out_jsonl, rec)
    done.add(case_id)


def start_server(model_path: Path, gpu_csv: str, port: int, extra_args: list[str], log_file: Path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_csv
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "-ngl", "99",
        "-fa", "on",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja",
        *extra_args,
    ]
    lf = log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    # Wait up to 180s for /health == 200
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            lf.close()
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-800:]
            raise RuntimeError(f"llama-server exited rc={proc.returncode}: {tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return proc, lf, round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(1.5)
    proc.terminate()
    lf.close()
    raise RuntimeError("llama-server startup timeout (180s)")


def stop_server(proc, lf):
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        lf.close()
    except Exception:
        pass
    time.sleep(2.0)


def chat_complete(port: int, messages: list, max_tokens: int = 512, temperature: float = 0.0, enable_thinking: bool = False):
    payload = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall = round(time.time() - t0, 3)
    timings = data.get("timings", {})
    msg = data["choices"][0]["message"].get("content", "")
    return {
        "wall_s": wall,
        "prompt_n": timings.get("prompt_n"),
        "prompt_per_sec": round(timings.get("prompt_per_second", 0), 2),
        "predicted_n": timings.get("predicted_n"),
        "predicted_per_sec": round(timings.get("predicted_per_second", 0), 2),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
        "content": msg,
    }


M2_PROMPTS = [
    ("p1_python_lru", "Write a thread-safe TTL LRU cache in pure Python with O(1) get and put. Include clean docstrings and a short self-test."),
    ("p2_sql_window", "Write a PostgreSQL query using window functions to compute rolling 7-day active users and week-over-week retention from an events(user_id, event_time, event_type) table, then explain the index strategy."),
    ("p3_cuda_explain", "Explain in concrete engineering detail how Ampere RTX 3090 tensor cores handle INT4/Q4_K dequantization versus native FP16 matrix multiplication, and where memory bandwidth becomes the bottleneck."),
    ("p4_bash_systemd", "Write a production Ubuntu systemd user service and watchdog script to auto-restart a local inference server only if /health fails 3 times in a row, with exponential backoff and clean log rotation."),
    ("p5_math_proof", "A 24GB GPU holds 20.52 GB of static weights and 1.1 GB of CUDA runtime overhead. If KV cache uses 192 KB per token in FP16, calculate the maximum context length in FP16, Q8_0 (0.53x), and Q4_0 (0.28x). Show each step cleanly."),
    ("p6_json_refactor", "Convert a messy synchronous Python web scraper using requests into an asyncio + semaphore concurrent fetcher with retry jitter and strict JSON schema output. Provide complete runnable code."),
]

# 20 verifiable Python coding tasks (executed via subprocess unittest to measure true Pass@1!)
CODING_TASKS = [
    ("c01_merge_intervals", "Implement `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` merging overlapping inclusive intervals sorted by start.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]"),
    ("c02_lru_cache", "Implement class `LRUCache(capacity: int)` with `get(key: int) -> int` (-1 if missing) and `put(key: int, value: int) -> None` in O(1).",
     "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4"),
    ("c03_rpn_eval", "Implement `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation where integer division truncates toward zero.",
     "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"),
    ("c04_top_k_freq", "Implement `def top_k_frequent(nums: list[int], k: int) -> list[int]:` returning the k most frequent elements (any order for ties, deterministic descending freq).",
     "assert set(top_k_frequent([1,1,1,2,2,3], 2)) == {1,2}\nassert top_k_frequent([4,4,4,4], 1) == [4]\nassert set(top_k_frequent([-1,-1,2,2,2,3], 2)) == {-1,2}"),
    ("c05_valid_parens", "Implement `def is_valid_brackets(s: str) -> bool:` validating nested `()`, `[]`, `{}` ignoring non-bracket characters.",
     "assert is_valid_brackets('a(b[c{d}e]f)g') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False\nassert is_valid_brackets('') is True"),
    ("c06_dijkstra", "Implement `def shortest_path(n: int, edges: list[tuple[int,int,int]], src: int, dst: int) -> int:` on directed weighted graph (non-negative weights, nodes 0..n-1). Return -1 if unreachable.",
     "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert shortest_path(3, [(0,1,2)], 0, 2) == -1\nassert shortest_path(1, [], 0, 0) == 0"),
    ("c07_longest_sub", "Implement `def length_of_longest_substring(s: str) -> int:` returning length of longest substring without repeating characters.",
     "assert length_of_longest_substring('abcabcbb') == 3\nassert length_of_longest_substring('bbbbb') == 1\nassert length_of_longest_substring('pwwkew') == 3\nassert length_of_longest_substring('') == 0"),
    ("c08_coin_change", "Implement `def coin_change(coins: list[int], amount: int) -> int:` returning fewest coins needed or -1 if impossible.",
     "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0\nassert coin_change([186,419,83,408], 6249) == 20"),
    ("c09_word_break", "Implement `def word_break(s: str, word_dict: list[str]) -> bool:` returning True if s can be segmented into dictionary words.",
     "assert word_break('leetcode', ['leet','code']) is True\nassert word_break('applepenapple', ['apple','pen']) is True\nassert word_break('catsandog', ['cats','dog','sand','and','cat']) is False"),
    ("c10_spiral_matrix", "Implement `def spiral_order(matrix: list[list[int]]) -> list[int]:` returning elements in clockwise spiral order.",
     "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]"),
    ("c11_topo_sort", "Implement `def can_finish_courses(num_courses: int, prereqs: list[tuple[int,int]]) -> bool:` where (a,b) means b must be taken before a.",
     "assert can_finish_courses(2, [(1,0)]) is True\nassert can_finish_courses(2, [(1,0),(0,1)]) is False\nassert can_finish_courses(4, [(1,0),(2,1),(3,2)]) is True"),
    ("c12_median_sorted", "Implement `def find_median_sorted_arrays(a: list[int], b: list[int]) -> float:` returning exact median of two sorted arrays.",
     "assert find_median_sorted_arrays([1,3], [2]) == 2.0\nassert find_median_sorted_arrays([1,2], [3,4]) == 2.5\nassert find_median_sorted_arrays([], [5]) == 5.0"),
    ("c13_edit_dist", "Implement `def min_edit_distance(w1: str, w2: str) -> int:` computing Levenshtein edit distance (insert, delete, replace).",
     "assert min_edit_distance('horse', 'ros') == 3\nassert min_edit_distance('intention', 'execution') == 5\nassert min_edit_distance('', 'abc') == 3"),
    ("c14_trie", "Implement class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, `starts_with(prefix: str) -> bool`.",
     "t=Trie(); t.insert('apple'); assert t.search('apple') is True and t.search('app') is False and t.starts_with('app') is True; t.insert('app'); assert t.search('app') is True"),
    ("c15_max_subarray", "Implement `def max_subarray_sum(nums: list[int]) -> int:` returning maximum contiguous subarray sum (handles all-negative arrays).",
     "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5,-2,-9]) == -2\nassert max_subarray_sum([1]) == 1"),
    ("c16_min_window", "Implement `def min_window_substring(s: str, t: str) -> str:` returning shortest substring of s containing all chars of t (with multiplicities), or '' if none.",
     "assert min_window_substring('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window_substring('a', 'a') == 'a'\nassert min_window_substring('a', 'aa') == ''"),
    ("c17_serialize_bst", "Implement `def json_flatten(obj: dict, sep: str = '.') -> dict:` recursively flattening nested dicts (lists stay intact as leaf values).",
     "assert json_flatten({'a': {'b': 1, 'c': {'d': [2,3]}}, 'e': 4}) == {'a.b': 1, 'a.c.d': [2,3], 'e': 4}\nassert json_flatten({}) == {}"),
    ("c18_cron_parse", "Implement `def parse_semver_sort(versions: list[str]) -> list[str]:` sorting semver strings `major.minor.patch` numerically ascending.",
     "assert parse_semver_sort(['1.10.0', '1.2.9', '0.9.1', '1.2.10', '2.0.0']) == ['0.9.1', '1.2.9', '1.2.10', '1.10.0', '2.0.0']"),
    ("c19_rate_limiter", "Implement class `TokenBucket(rate: float, capacity: float)` with `allow(now: float, tokens: float = 1.0) -> bool` starting full at `now=0.0`.",
     "tb=TokenBucket(2.0, 4.0); assert tb.allow(0.0, 3.0) is True; assert tb.allow(0.0, 2.0) is False; assert tb.allow(0.5, 2.0) is True; assert tb.allow(0.5, 1.0) is False"),
    ("c20_regex_match", "Implement `def wildcard_match(s: str, p: str) -> bool:` where `?` matches any single char and `*` matches any sequence (including empty).",
     "assert wildcard_match('aa', 'a') is False\nassert wildcard_match('aa', '*') is True\nassert wildcard_match('cb', '?a') is False\nassert wildcard_match('adceb', '*a*b') is True\nassert wildcard_match('acdcb', 'a*c?b') is False"),
]


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    return m[-1].strip() if m else text.strip()


def run_coding_eval(model_key: str, gpu_csv: str, port: int, extra_args: list[str], out_jsonl: Path, done: set[str], label: str):
    case_id = f"m5_coding_{label}"
    if case_id in done:
        print(f"[SKIP] {case_id}", flush=True)
        return
    mpath = MODEL_MAP[model_key]
    if not mpath.exists():
        print(f"[MISSING] {mpath}", flush=True)
        return
    print(f"[M5 CODING] Starting {case_id} ({mpath.name})...", flush=True)
    log_f = LOGS / f"srv_{case_id}.log"
    proc, lf, load_s = start_server(mpath, gpu_csv, port, ["-c", "8192", *extra_args], log_f)
    passed = 0
    details = []
    speeds = []
    try:
        for tid, spec, tests in CODING_TASKS:
            res = chat_complete(
                port,
                [
                    {"role": "system", "content": "Output ONLY valid, self-contained Python 3 code inside one ```python ... ``` block. No explanations."},
                    {"role": "user", "content": spec},
                ],
                max_tokens=700,
                temperature=0.0,
                enable_thinking=False,
            )
            code = extract_python_code(res["content"])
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
            speeds.append(res["predicted_per_sec"])
            details.append({"id": tid, "ok": ok, "tg_tps": res["predicted_per_sec"], "err": err})
            print(f"  [{label}] {tid}: {'PASS' if ok else 'FAIL'} ({res['predicted_per_sec']} tok/s)", flush=True)
    finally:
        stop_server(proc, lf)
    rec = {
        "case_id": case_id,
        "model_key": model_key,
        "label": label,
        "load_sec": load_s,
        "passed": passed,
        "total": len(CODING_TASKS),
        "pass_rate_pct": round(passed / len(CODING_TASKS) * 100, 1),
        "median_tg_tps": round(sorted(speeds)[len(speeds)//2], 2) if speeds else 0,
        "details": details,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    append_jsonl(out_jsonl, rec)
    done.add(case_id)
    print(f"[M5 DONE] {case_id}: {passed}/{len(CODING_TASKS)} ({rec['pass_rate_pct']}%) | med={rec['median_tg_tps']} tok/s", flush=True)


def run_m2_mtp_suite(out_jsonl: Path, done: set[str], port: int = 8195):
    configs = [
        ("m2_iq4xs_nomtp",        "unsloth_iq4xs", "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0"]),
        ("m2_iq4xs_builtin_m2",   "unsloth_iq4xs", "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        ("m2_iq4xs_builtin_m3",   "unsloth_iq4xs", "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]),
        ("m2_iq4xs_sep_q8_m3",    "unsloth_iq4xs", "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-md", str(MTP_Q8), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]),
        ("m2_iq4xs_dflash_q8",    "unsloth_iq4xs", "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-md", str(DFLASH_Q8), "--spec-type", "draft-dflash"]),
        ("m2_iq4xs_dflash2_q8",   "unsloth_iq4xs", "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-md", str(DFLASH_Q8), "--spec-type", "draft-dflash2"]),
        ("m2_ista_q3k_nomtp",     "ista_q3_k",     "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0"]),
        ("m2_ista_q3k_m3",        "ista_q3_k",     "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]),
        ("m2_ista_q3k_dflash_q8", "ista_q3_k",     "0", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-md", str(DFLASH_Q8), "--spec-type", "draft-dflash"]),
        ("m2_q8_2x3090_nomtp",    "unsloth_q8_0",  "0,1", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0"]),
        ("m2_q8_2x3090_m3",       "unsloth_q8_0",  "0,1", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]),
        ("m2_q8_2x3090_dflash",   "unsloth_q8_0",  "0,1", ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-md", str(DFLASH_Q8), "--spec-type", "draft-dflash"]),
    ]
    for cid, mkey, gpus, extra in configs:
        if cid in done:
            print(f"[SKIP] {cid}", flush=True)
            continue
        mpath = MODEL_MAP[mkey]
        if not mpath.exists():
            print(f"[MISSING] {mpath}", flush=True)
            continue
        print(f"[M2 MTP] Running {cid} on GPU={gpus}...", flush=True)
        mon = GpuMonitor([int(x) for x in gpus.split(",")])
        mon.start()
        log_f = LOGS / f"srv_{cid}.log"
        rec = {"case_id": cid, "model_key": mkey, "gpus": gpus, "extra_args": extra}
        try:
            proc, lf, load_s = start_server(mpath, gpus, port, extra, log_f)
            rec["load_sec"] = load_s
            runs = []
            for pid, ptxt in M2_PROMPTS:
                r = chat_complete(port, [{"role": "user", "content": ptxt}], max_tokens=400, temperature=0.0, enable_thinking=False)
                runs.append({"prompt_id": pid, **{k: v for k, v in r.items() if k != "content"}, "chars": len(r["content"])})
                print(f"  [{cid}] {pid}: pp={r['prompt_per_sec']} | tg={r['predicted_per_sec']} tok/s | draft={r['draft_accepted']}/{r['draft_n']}", flush=True)
            stop_server(proc, lf)
            tgs = sorted([x["predicted_per_sec"] for x in runs])
            pps = sorted([x["prompt_per_sec"] for x in runs])
            rec["status"] = "success"
            rec["median_tg_tps"] = tgs[len(tgs) // 2]
            rec["median_pp_tps"] = pps[len(pps) // 2]
            rec["runs"] = runs
        except Exception as e:
            rec["status"] = "oom_or_error"
            rec["error"] = str(e)[:600]
            print(f"  [FAIL] {cid}: {rec['error'][:180]}", flush=True)
        rec["telemetry"] = mon.stop_summary()
        rec["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        append_jsonl(out_jsonl, rec)
        done.add(cid)


def run_m4_context_cliff(out_jsonl: Path, done: set[str], port: int = 8196):
    # Test real context depths + needle retrieval on 1x 3090 (ista_q3_k & unsloth_iq4xs) with KV F16 vs Q8_0 vs Q4_0
    needle = "SECRET-CALIBRATION-KEY-7749-ALPHA"
    filler = "Standard hardware telemetry benchmark log entry verifying PCIe lane bandwidth, thermal stability, and voltage rail consistency across sustained load intervals. "
    tests = [
        ("m4_1x_iq4xs_kvf16", "unsloth_iq4xs", "0",   ["-ctk", "f16",  "-ctv", "f16"],  [4096, 16384, 32768, 65536]),
        ("m4_1x_iq4xs_kvq8",  "unsloth_iq4xs", "0",   ["-ctk", "q8_0", "-ctv", "q8_0"], [4096, 16384, 32768, 65536, 131072]),
        ("m4_1x_iq4xs_kvq4",  "unsloth_iq4xs", "0",   ["-ctk", "q4_0", "-ctv", "q4_0"], [32768, 65536, 131072, 262144]),
        ("m4_1x_istaq3k_kvq8","ista_q3_k",     "0",   ["-ctk", "q8_0", "-ctv", "q8_0"], [16384, 65536, 131072, 262144]),
        ("m4_2x_q8_kvq8",     "unsloth_q8_0",  "0,1", ["-ctk", "q8_0", "-ctv", "q8_0"], [16384, 65536, 131072, 262144]),
    ]
    for prefix, mkey, gpus, kv_args, depths in tests:
        mpath = MODEL_MAP[mkey]
        if not mpath.exists():
            continue
        for ctx in depths:
            cid = f"{prefix}_ctx{ctx//1024}k"
            if cid in done:
                print(f"[SKIP] {cid}", flush=True)
                continue
            print(f"[M4 CTX] {cid} | ctx={ctx} | GPUs={gpus}", flush=True)
            mon = GpuMonitor([int(x) for x in gpus.split(",")])
            mon.start()
            log_f = LOGS / f"srv_{cid}.log"
            rec = {"case_id": cid, "model_key": mkey, "gpus": gpus, "ctx": ctx, "kv_args": kv_args}
            try:
                proc, lf, load_s = start_server(mpath, gpus, port, ["-c", str(ctx), *kv_args], log_f)
                # Build haystack ~75% of ctx (approx 28 tokens per filler line)
                target_toks = min(int(ctx * 0.72), 160000)
                n_lines = max(20, target_toks // 26)
                half = n_lines // 2
                haystack = (filler * half) + f"\nCRITICAL RECORD: The exact calibration key is {needle}.\n" + (filler * half)
                r = chat_complete(
                    port,
                    [{"role": "user", "content": f"Read the log below and reply ONLY with the exact calibration key.\n\n{haystack}\n\nWhat is the exact calibration key?"}],
                    max_tokens=64, temperature=0.0, enable_thinking=False
                )
                stop_server(proc, lf)
                hit = needle in r["content"]
                rec["status"] = "success"
                rec["load_sec"] = load_s
                rec["prompt_n"] = r["prompt_n"]
                rec["pp_tps"] = r["prompt_per_sec"]
                rec["tg_tps"] = r["predicted_per_sec"]
                rec["needle_hit"] = hit
                rec["reply"] = r["content"][:120]
                print(f"  -> OK ctx={ctx} (prompt_n={r['prompt_n']}): pp={r['prompt_per_sec']} | tg={r['predicted_per_sec']} tok/s | needle={hit}", flush=True)
            except Exception as e:
                rec["status"] = "oom_or_error"
                rec["error"] = str(e)[:600]
                print(f"  -> OOM/FAIL ctx={ctx}: {rec['error'][-180:]}", flush=True)
            rec["telemetry"] = mon.stop_summary()
            rec["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            append_jsonl(out_jsonl, rec)
            done.add(cid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "m1", "m2", "m3", "m4", "m5"])
    args = ap.parse_args()

    out_jsonl = LOGS / "ep05_results.jsonl"
    done = load_done_ids(out_jsonl)

    if args.suite in ("all", "m1"):
        for mkey in ("ista_q3_k", "unsloth_iq4xs", "ista_q4_k_s", "unsloth_q4km"):
            run_llama_bench(f"m1_1x3090_{mkey}", mkey, "0", ["-p", "512,4096", "-n", "128,512", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)
        # Lazy-mode A/B: NVMe on-demand Engram (-lzm on) vs RAM resident (-lzm off) for 16GB/32GB RAM users!
        run_llama_bench("m1_1x3090_iq4xs_lazy_off", "unsloth_iq4xs", "0", ["-lzm", "off", "-p", "512,4096", "-n", "128,512", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)
        run_llama_bench("m1_1x3090_iq4xs_lazy_on",  "unsloth_iq4xs", "0", ["-lzm", "on",  "-p", "512,4096", "-n", "128,512", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)
        # Also test depth scaling on llama-bench for UD-IQ4_XS (d=0,4096,16384,32768)
        run_llama_bench("m1_1x3090_iq4xs_depth", "unsloth_iq4xs", "0", ["-p", "512", "-n", "128", "-d", "0,4096,16384,32768", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)

    if args.suite in ("all", "m3"):
        for mkey in ("unsloth_iq4xs", "unsloth_q4km", "unsloth_q8_0"):
            run_llama_bench(f"m3_2x3090_layer_{mkey}",  mkey, "0,1", ["-sm", "layer",  "-p", "512,4096", "-n", "128,512", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)
            run_llama_bench(f"m3_2x3090_row_{mkey}",    mkey, "0,1", ["-sm", "row",    "-p", "512,4096", "-n", "128,512", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)
            run_llama_bench(f"m3_2x3090_tensor_{mkey}", mkey, "0,1", ["-sm", "tensor", "-p", "512,4096", "-n", "128,512", "-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done)

    if args.suite in ("all", "m2"):
        run_m2_mtp_suite(out_jsonl, done)

    if args.suite in ("all", "m4"):
        run_m4_context_cliff(out_jsonl, done)

    if args.suite in ("all", "m5"):
        run_coding_eval("ista_q3_k",     "0",   8197, ["-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done, "ista_q3_k_q8engram")
        run_coding_eval("unsloth_iq4xs", "0",   8197, ["-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done, "unsloth_iq4xs_iq4engram")
        mix_p = ensure_mix_iq4xs_q8engram()
        if mix_p is not None:
            MODEL_MAP["mix_iq4xs_q8engram"] = mix_p
            run_coding_eval("mix_iq4xs_q8engram", "0", 8197, ["-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done, "unsloth_iq4xs_q8engram")
        run_coding_eval("ista_q4_k_s",   "0",   8197, ["-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done, "ista_q4_k_s_q8engram")
        run_coding_eval("unsloth_q8_0",  "0,1", 8197, ["-ctk", "q8_0", "-ctv", "q8_0"], out_jsonl, done, "unsloth_q8_0_2x3090")

    (LOGS / "EP05_BENCH_DONE.flag").write_text("DONE\n", encoding="utf-8")
    print("ALL_EP05_BENCHMARKS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
