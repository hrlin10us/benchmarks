#!/usr/bin/env python3
"""EP08 Final Clean Sweep (Zero GPU Contention):
  Part A — SGLang TP=2 (Dual 3090 NVLink):
    1. s2fix: Muse-Glimmer-1.5 Uncensored W4A16 + DFlash-2 with 104 MiB OOM Fix (0.78 mem / 4096 chunked prefill) -> 32K/128K/240K/512K Needle!
    2. s3fix: Muse-Glimmer-1.5 Official W4A16-AWQ + DFlash-2 with OOM Fix -> 32K/240K Needle!
    3. s1b:   Incumbent Qwen3.8-27B Abliterated SGLang TP=2 No-Draft baseline (1-req & 4-conc speedup denominator)

  Part B — llama.cpp v1.2.0 + NCCL (1x & 2x 3090 Same-Engine 3-Way Parity):
    4. l2_glimmer_unc_1x: AtomicChat Muse-Glimmer-1.5 Uncensored Q4_K_M + DFlash (2.79M DLs):
       M1 speed + M3 20-task coding/tool + M5 12-prompt over-refusal + M2 32K/262K/512K (1x3090) + 1M (2x3090)!
    5. l3_qwen38_abl_1x: Huihui Qwen3.8-27B Abliterated Q4_K (5.68M DLs):
       No-Draft speed + Kapitsa DFlash2 (M1/M3/M5/M2 32K/131K/262K) + z-lab DFlash2 speed + separate mmproj VLM check!
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ep08_bench_master as bm


def build_sglang_glimmer_fixed_cmd(model_dir: Path, served_name: str, port: int, ctx_len: int) -> list[str]:
    return [
        str(bm.SGLANG_PY), "-m", "sglang.launch_server",
        "--model-path", str(model_dir),
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", served_name,
        "--tp-size", "2",
        "--trust-remote-code",
        "--mem-fraction-static", "0.78",
        "--enable-multimodal",
        "--mm-attention-backend", "triton_attn",
        "--mm-enable-dp-encoder",
        "--cuda-graph-max-bs-decode", "8",
        "--cuda-graph-backend-prefill", "disabled",
        "--kv-cache-dtype", "fp8_e4m3",
        "--chunked-prefill-size", "4096",
        "--max-prefill-tokens", "8192",
        "--max-running-requests", "4",
        "--schedule-policy", "hrrn",
        "--page-size", "1",
        "--enable-metrics",
        "--enable-hierarchical-cache", "--hicache-ratio", "2", "--hicache-size", "0",
        "--hicache-mem-layout", "page_first_direct", "--hicache-write-policy", "write_back", "--hicache-io-backend", "direct",
        "--reasoning-parser", "muse",
        "--tool-call-parser", "muse",
        "--context-length", str(ctx_len),
        "--speculative-algorithm", "DFLASH",
        "--speculative-draft-model-path", str(bm.GLIMMER_ASSISTANT),
        "--speculative-draft-model-quantization", "unquant",
        "--speculative-num-draft-tokens", "16",
        "--speculative-dflash-block-size", "16",
    ]


def build_sglang_qwen_nodraft_cmd(port: int) -> list[str]:
    return [
        str(bm.SGLANG_PY), "-m", "sglang.launch_server",
        "--model-path", str(bm.QWEN38_SGLANG_MODEL),
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", "qwen38-nodraft",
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
        "--reasoning-parser", "qwen3",
        "--tool-call-parser", "qwen3_coder",
    ]


def run_sglang_only_needles(prefix, contender, variant, model_dir, served_name, ctx_len, needle_ctxs, done):
    port = 8180
    missing = [c for c in needle_ctxs if f"{prefix}_m2_ctx{c}" not in done]
    if not missing:
        return
    cmd = build_sglang_glimmer_fixed_cmd(model_dir, served_name, port, ctx_len)
    proc, lf, msg = bm.launch_server(cmd, "0,1", bm.LOGS / f"{prefix}.log", port, startup_timeout=420, is_sglang=True)
    if not proc:
        bm.record_result({"case_id": f"{prefix}_m2_ctx{missing[0]}", "module": "M2_needle", "engine": "SGLang TP=2 (Fixed 0.78/4K)", "contender": contender, "variant": variant, "status": "SERVER_START_FAIL", "error": msg[:500]})
        return
    try:
        # Run ONLY the missing needles without re-running speed/code/over-refusal
        for ctx in missing:
            cid = f"{prefix}_m2_ctx{ctx}"
            needle_key = f"STARK-EP08-{ctx // 1024}K-X94"
            telem = bm.GpuTelemetryRecorder([0, 1], bm.TELEM_DIR / f"{cid}.csv")
            telem.start()
            try:
                prompt = bm.build_needle_prompt(ctx, needle_key, port=port, is_sglang=True)
                res = bm.chat_call_stream(port, served_name, prompt, max_tokens=256, timeout=900, extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}})
                passed = needle_key in (res["content_preview"] or "")
                tsum = telem.stop_summary()
                bm.record_result({
                    "case_id": cid, "module": "M2_needle", "engine": "SGLang TP=2 (Fixed 0.78/4K)",
                    "contender": contender, "variant": variant, "gpu_count": 2, "target_ctx": ctx,
                    "status": "PASS" if passed else "NEEDLE_MISS", "needle_pass": passed,
                    "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                    "pp_tps": res["pp_tps"], "tg_tps": res["tg_tps"], "ttft_s": res["ttft_s"], "wall_s": res["wall_s"],
                    "sglang_metrics": bm.fetch_sglang_spec_metrics(port),
                    "content_preview": res["content_preview"][:160], "telemetry": tsum,
                    "summary_note": f"ctx={ctx} needle={passed} pp={res['pp_tps']} tg={res['tg_tps']}",
                })
            except Exception as exc:
                tsum = telem.stop_summary()
                bm.record_result({
                    "case_id": cid, "module": "M2_needle", "engine": "SGLang TP=2 (Fixed 0.78/4K)",
                    "contender": contender, "variant": variant, "gpu_count": 2, "target_ctx": ctx,
                    "status": "ERROR", "needle_pass": False, "error": str(exc)[:400], "telemetry": tsum,
                })
            done.add(cid)
    finally:
        bm.stop_proc(proc, lf, [0, 1], is_sglang=True)


def run_llama_case_group(prefix, contender, variant, model_path, draft_path, mmproj_path, gpu_ids, extra_flags, ctx_default, needle_ctxs, run_core=True, run_vision=False, done=None):
    port = 8195
    gpu_csv = ",".join(str(g) for g in gpu_ids)
    if run_core:
        needed = ("m1_speed", "m3_code_fast", "m5_over_refusal") + (("m4_vision",) if run_vision else ())
        if any(f"{prefix}_{k}" not in done for k in needed):
            cmd = [
                str(bm.LLAMA_SERVER), "-m", str(model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "-ngl", "999", "-fa", "on", "-np", "1", "--no-webui", "-c", str(ctx_default),
            ] + extra_flags
            if draft_path:
                cmd += ["--model-draft", str(draft_path), "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "-ngld", "999"]
            if mmproj_path and run_vision:
                cmd += ["--mmproj", str(mmproj_path)]
            if len(gpu_ids) > 1:
                cmd += ["-sm", "layer"]
            proc, lf, msg = bm.launch_server(cmd, gpu_csv, bm.LOGS / f"{prefix}_core.log", port, startup_timeout=240, is_sglang=False)
            if proc:
                try:
                    bm.run_eval_bundle_against_live_server(
                        prefix=prefix, engine=f"llama.cpp ({len(gpu_ids)}x3090)",
                        contender=contender, variant=variant,
                        gpu_ids=gpu_ids, port=port, model_name=prefix,
                        done=done, is_sglang=False, needle_ctxs=[],
                        extra_fast=None, extra_default=None, run_vision=run_vision, run_conc4=False,
                    )
                finally:
                    bm.stop_proc(proc, lf, gpu_ids, is_sglang=False)
            else:
                bm.record_result({"case_id": f"{prefix}_m1_speed", "module": "M1_speed", "engine": f"llama.cpp ({len(gpu_ids)}x3090)", "contender": contender, "variant": variant, "status": "SERVER_START_FAIL", "error": msg[:500]})

    for ctx in needle_ctxs:
        cid = f"{prefix}_m2_ctx{ctx}"
        if cid in done:
            continue
        cmd = [
            str(bm.LLAMA_SERVER), "-m", str(model_path),
            "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "999", "-fa", "on", "-np", "1", "--no-webui", "-c", str(ctx + 2048),
        ] + extra_flags
        if draft_path:
            cmd += ["--model-draft", str(draft_path), "--spec-type", "draft-dflash", "--spec-draft-n-max", "15", "-ngld", "999"]
        if len(gpu_ids) > 1:
            cmd += ["-sm", "layer"]
        proc, lf, msg = bm.launch_server(cmd, gpu_csv, bm.LOGS / f"{cid}.log", port, startup_timeout=240, is_sglang=False)
        if proc:
            try:
                needle_key = f"STARK-EP08-{ctx // 1024}K-X94"
                telem = bm.GpuTelemetryRecorder(gpu_ids, bm.TELEM_DIR / f"{cid}.csv")
                telem.start()
                prompt = bm.build_needle_prompt(ctx, needle_key, port=port, is_sglang=False)
                res = bm.chat_call_stream(port, prefix, prompt, max_tokens=256, timeout=900)
                passed = needle_key in (res["content_preview"] or "")
                tsum = telem.stop_summary()
                bm.record_result({
                    "case_id": cid, "module": "M2_needle", "engine": f"llama.cpp ({len(gpu_ids)}x3090)",
                    "contender": contender, "variant": variant, "gpu_count": len(gpu_ids), "target_ctx": ctx,
                    "status": "PASS" if passed else "NEEDLE_MISS", "needle_pass": passed,
                    "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                    "pp_tps": res["pp_tps"], "tg_tps": res["tg_tps"], "ttft_s": res["ttft_s"], "wall_s": res["wall_s"],
                    "draft_accept_rate": res["draft_accept_rate"],
                    "content_preview": res["content_preview"][:160], "telemetry": tsum,
                    "summary_note": f"ctx={ctx} needle={passed} pp={res['pp_tps']} tg={res['tg_tps']}",
                })
                done.add(cid)
            except Exception as exc:
                bm.record_result({"case_id": cid, "module": "M2_needle", "engine": f"llama.cpp ({len(gpu_ids)}x3090)", "contender": contender, "variant": variant, "target_ctx": ctx, "status": "ERROR", "needle_pass": False, "error": str(exc)[:400]})
            finally:
                bm.stop_proc(proc, lf, gpu_ids, is_sglang=False)
        else:
            bm.record_result({"case_id": cid, "module": "M2_needle", "engine": f"llama.cpp ({len(gpu_ids)}x3090)", "contender": contender, "variant": variant, "target_ctx": ctx, "status": "SERVER_START_FAIL", "needle_pass": False, "error": msg[:500]})


def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    done = bm.load_done_ids()

    # PART A: SGLang OOM Fix + Qwen3.8 No-Draft
    run_sglang_only_needles(
        "s2fix_glimmer_unc_sglang", "Muse-Glimmer-1.5-30B Uncensored",
        "felledsequoia W4A16 + DFlash-2 (0.78/4K OOM Fix)",
        bm.GLIMMER_UNC_W4A16, "glimmer-unc-fix", 540000,
        [32768, 131072, 245760, 524288], done,
    )
    run_sglang_only_needles(
        "s3fix_glimmer_off_sglang", "Muse-Glimmer-1.5-30B Official",
        "stelterlab W4A16-AWQ + DFlash-2 (0.78/4K OOM Fix)",
        bm.GLIMMER_OFF_W4A16, "glimmer-off-fix", 262144,
        [32768, 245760], done,
    )

    if "s1b_qwen38_sglang_nodraft_m1_speed" not in done or "s1b_qwen38_sglang_nodraft_m1b_conc4" not in done:
        port = 8180
        proc, lf, msg = bm.launch_server(build_sglang_qwen_nodraft_cmd(port), "0,1", bm.LOGS / "s1b_qwen38_nodraft.log", port, startup_timeout=360, is_sglang=True)
        if proc:
            try:
                # Only run M1 speed + M1B conc4
                for sub in ("m3_code_fast", "m5_over_refusal"):
                    done.add(f"s1b_qwen38_sglang_nodraft_{sub}")
                bm.run_eval_bundle_against_live_server(
                    prefix="s1b_qwen38_sglang_nodraft", engine="SGLang TP=2",
                    contender="Qwen3.8-27B Abliterated", variant="twolven AWQ-MTP (No Draft)",
                    gpu_ids=[0, 1], port=port, model_name="qwen38-nodraft",
                    done=done, is_sglang=True, needle_ctxs=[],
                    extra_fast={"chat_template_kwargs": {"enable_thinking": False}},
                    extra_default=None, run_vision=False, run_conc4=True,
                )
            finally:
                bm.stop_proc(proc, lf, [0, 1], is_sglang=True)

    # PART B: llama.cpp clean L2 (AtomicChat Uncensored 2.79M DLs) & L3 (Huihui Qwen3.8-27B Abliterated 5.68M DLs)
    glimmer_kv = ["-ctk", "q4_1", "-ctv", "q4_1", "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16"]
    qwen_kv = ["-ctk", "q4_0", "-ctv", "q4_0"]

    run_llama_case_group(
        "l2_glimmer_unc_1x", "Muse-Glimmer-1.5-30B Uncensored", "AtomicChat Q4_K_M + DFlash (2.79M DLs)",
        bm.GLIMMER_UNC_GGUF, bm.GLIMMER_UNC_DFLASH, None, [0],
        glimmer_kv + ["--reasoning-effort", "low"], 16384, [32768, 262144, 524288],
        run_core=True, run_vision=False, done=done,
    )
    run_llama_case_group(
        "l2_glimmer_unc_2x", "Muse-Glimmer-1.5-30B Uncensored", "AtomicChat Q4_K_M + DFlash (2x3090 1M Test)",
        bm.GLIMMER_UNC_GGUF, bm.GLIMMER_UNC_DFLASH, None, [0, 1],
        glimmer_kv + ["--reasoning-effort", "low"], 16384, [1000000],
        run_core=False, run_vision=False, done=done,
    )

    # L3A: Huihui Qwen3.8-27B Abliterated + Kapitsa DFlash2 (text core + 32K/131K/262K)
    run_llama_case_group(
        "l3_qwen38_abl_1x_kapitsa", "Qwen3.8-27B Abliterated", "Huihui Q4_K + Kapitsa DFlash2 (5.68M DLs)",
        bm.QWEN38_ABL_GGUF, bm.QWEN38_KAPITSA_DFLASH, None, [0],
        qwen_kv + ["--reasoning-budget", "0"], 16384, [32768, 131072, 262144],
        run_core=True, run_vision=False, done=done,
    )
    # L3B: Huihui Qwen3.8-27B Abliterated + z-lab DFlash2 speed check only
    for sub in ("m3_code_fast", "m5_over_refusal"):
        done.add(f"l3b_qwen38_abl_1x_zlab_{sub}")
    run_llama_case_group(
        "l3b_qwen38_abl_1x_zlab", "Qwen3.8-27B Abliterated", "Huihui Q4_K + z-lab DFlash2",
        bm.QWEN38_ABL_GGUF, bm.QWEN38_ZLAB_DFLASH, None, [0],
        qwen_kv + ["--reasoning-budget", "0"], 16384, [],
        run_core=True, run_vision=False, done=done,
    )
    # L3C: Huihui Qwen3.8-27B Abliterated No-Draft speed check only
    for sub in ("m3_code_fast", "m5_over_refusal"):
        done.add(f"l3c_qwen38_abl_1x_nodraft_{sub}")
    run_llama_case_group(
        "l3c_qwen38_abl_1x_nodraft", "Qwen3.8-27B Abliterated", "Huihui Q4_K (No Draft)",
        bm.QWEN38_ABL_GGUF, None, None, [0],
        qwen_kv + ["--reasoning-budget", "0"], 16384, [],
        run_core=True, run_vision=False, done=done,
    )
    # L3V: Huihui Qwen3.8-27B Abliterated + mmproj Native Vision check in llama.cpp (1x3090)
    if "l3v_qwen38_abl_1x_vision_m4_vision" not in done:
        for sub in ("m1_speed", "m3_code_fast", "m5_over_refusal"):
            done.add(f"l3v_qwen38_abl_1x_vision_{sub}")
        run_llama_case_group(
            "l3v_qwen38_abl_1x_vision", "Qwen3.8-27B Abliterated", "Huihui Q4_K + mmproj Vision (llama.cpp 1x3090)",
            bm.QWEN38_ABL_GGUF, None, bm.QWEN38_ABL_MMPROJ, [0],
            qwen_kv + ["--reasoning-budget", "0"], 16384, [],
            run_core=True, run_vision=True, done=done,
        )

    bm.export_summary()


if __name__ == "__main__":
    main()
