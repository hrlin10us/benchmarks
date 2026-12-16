#!/usr/bin/env python3
"""
EP04: MiniMax H3 + pi-H3 1.5 Single-Card RTX 3090 Benchmark Runner
嚴格單卡隔離、全程 1Hz GPU 遙測、冷機端到端 + 3 種子暖機中位數、斷點續跑、零遺漏存證。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8190"
COMFY_OUT = Path.home() / "ComfyUI/output"
EP04_DIR = Path.home() / "the-load-test/ep04"
OUT_DIR = EP04_DIR / "outputs"
LOG_DIR = EP04_DIR / "raw_logs"

PROMPT_OFFICIAL = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic macro-to-medium shot inside a quiet late-night Tokyo ramen bar. "
    "Warm amber pendant lights reflect off a weathered cedar counter. A chef in a dark indigo apron steadily ladles steaming rich tonkotsu broth "
    "from a stainless pot into a handcrafted matte-black ceramic bowl; dense white steam rises through a warm backlight beam while fine droplets "
    "catch the rim. Through the rain-streaked glass window on the left, blurred neon reflections shimmer softly. Subtle steady camera push-in.\n\n"
    "overall_soundscape: Clear rhythmic liquid pouring into ceramic, gentle simmering broth in the background, soft steady rain tapping against glass, quiet wooden bar ambience.\n\n"
    "non_diegetic_music: Subtle warm upright bass and sparse brushed snare late-night jazz, low volume."
)

PROMPT_SHORT = (
    "A chef pouring hot ramen soup into a black bowl at a cozy rainy night bar in Tokyo, warm lighting, cinematic camera, realistic steam and ambient sound."
)

# 10 種多樣真實題材（均採官方結構化格式，用於 M5 10 鏡批次首過率審片）
BATCH10_PROMPTS = [
    ("b01_portrait_dialogue", (
        "integrated_multimodal_description: [Shot 1] Live-action, close-up cinematic portrait of a 35-year-old female watchmaker under a warm desk lamp in a quiet workshop. "
        "She lowers a brass loupe from her eye, looks up calmly toward the camera, and speaks clearly: <d>[English] Every millimeter matters when the spring unwinds.</d> "
        "Fine metal gears and polished tweezers sit on a green cutting mat in shallow depth of field.\n\n"
        "overall_soundscape: Crisp mechanical ticking of pocket watches, soft breath, quiet studio room tone.\n\n"
        "non_diegetic_music: None."
    )),
    ("b02_hands_espresso", (
        "integrated_multimodal_description: [Shot 1] Live-action, tight overhead-angled shot of a barista's hands locking a stainless portafilter into an espresso machine "
        "and pulling a rich tiger-striped double espresso shot into a clear glass cup. Crema swirls smoothly while steam rises softly in morning window light.\n\n"
        "overall_soundscape: Metallic click of the portafilter locking, pressurized espresso pump hum, steady liquid drip into glass.\n\n"
        "non_diegetic_music: Soft acoustic guitar fingerpicking, subtle."
    )),
    ("b03_neon_sign_text", (
        "integrated_multimodal_description: [Shot 1] Live-action, handheld nighttime street shot in Shinjuku after rain. A glowing neon sign clearly reading \"OPEN 24H\" "
        "reflects in rippling black asphalt puddles as a taxi glides past in the background, red taillights smearing across wet cobblestones.\n\n"
        "overall_soundscape: Tires rolling over wet asphalt, distant city traffic, soft electrical neon buzz, light rain.\n\n"
        "non_diegetic_music: Minimal moody synth pad, quiet."
    )),
    ("b04_animal_fox_snow", (
        "integrated_multimodal_description: [Shot 1] Live-action, wildlife telephoto documentary shot of a red fox trotting steadily across fresh deep powder snow at golden sunrise. "
        "Fine snow crystals kick up from its paws, breath condenses in the freezing air, and individual fur strands catch crisp backlit rim lighting.\n\n"
        "overall_soundscape: Crisp crunching paws on dry snow, cold mountain wind rustling distant pine needles.\n\n"
        "non_diegetic_music: Gentle sparse solo cello."
    )),
    ("b05_liquid_whisky_ice", (
        "integrated_multimodal_description: [Shot 1] Live-action, commercial tabletop macro shot of amber whisky pouring smoothly from a cut-glass decanter over a single clear "
        "hand-carved ice sphere inside a heavy rocks glass on dark oak. Light refracts through rising bubbles and swirling amber currents.\n\n"
        "overall_soundscape: Sharp crackle of ice sphere hitting liquid, rich glugging pour, gentle clink against crystal glass.\n\n"
        "non_diegetic_music: None."
    )),
    ("b06_mechanical_gpu_fan", (
        "integrated_multimodal_description: [Shot 1] Live-action, crisp studio macro tracking shot moving slowly across an open PC test bench with a matte-black graphics card, "
        "copper heatpipes, brushed aluminum heatsink fins, and three axial fans spinning up smoothly under cool neutral LED lighting.\n\n"
        "overall_soundscape: Smooth ramp-up of GPU cooling fans and quiet airflow whoosh across metal fins.\n\n"
        "non_diegetic_music: Clean minimalist electronic pulse, low volume."
    )),
    ("b07_fast_pan_bicycle", (
        "integrated_multimodal_description: [Shot 1] Live-action, dynamic tracking shot moving alongside a cyclist sprinting down a tree-lined riverside path at late afternoon. "
        "Sunbeams flicker rapidly through maple leaves, spokes blur smoothly, and the rider leans gently into a sweeping bend.\n\n"
        "overall_soundscape: Rhythmic bicycle chain hum, tires humming over paved path, wind rushing past the microphone.\n\n"
        "non_diegetic_music: Upbeat light percussion rhythm."
    )),
    ("b08_backlit_fire_forge", (
        "integrated_multimodal_description: [Shot 1] Live-action, high-contrast documentary shot inside a dark blacksmith forge. A smith strikes a glowing orange steel blade "
        "on a heavy iron anvil with a hammer; bright incandescent sparks burst outward in arcs across the dark workshop floor.\n\n"
        "overall_soundscape: Resonant ringing hammer strike on steel, crackling coal furnace roar, sizzling spark trails.\n\n"
        "non_diegetic_music: None."
    )),
    ("b09_architecture_drone", (
        "integrated_multimodal_description: [Shot 1] Live-action, smooth aerial drone glide forward over coastal cliffs and turquoise ocean waves crashing into white foam "
        "below a white concrete lighthouse at crisp late-morning sunlight. Sea spray drifts upward in the coastal breeze.\n\n"
        "overall_soundscape: Deep rolling ocean surf crashing against rocks, steady sea breeze, distant gull calls.\n\n"
        "non_diegetic_music: Wide atmospheric strings, gentle."
    )),
    ("b10_kitchen_wok_flame", (
        "integrated_multimodal_description: [Shot 1] Live-action, medium-close kitchen shot of a chef tossing sliced vegetables and noodles in a seasoned carbon-steel wok "
        "over a roaring blue gas jet. Brief orange wok-hei flames lick the rim as oil droplets shimmer in mid-air.\n\n"
        "overall_soundscape: Intense sizzling wok sear, metallic spatula scrape, forceful gas burner hiss.\n\n"
        "non_diegetic_music: None."
    )),
]


def http_json(url: str, data: dict | None = None, timeout: int = 30):
    if data is not None:
        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def free_comfy(base_url: str):
    try:
        http_json(f"{base_url}/free", {"unload_models": True, "free_memory": True}, timeout=20)
        time.sleep(2.0)
    except Exception as e:
        print(f"[WARN] /free failed: {e}", flush=True)


def build_workflow(
    *,
    method: str,
    attn: str,
    width: int,
    height: int,
    length: int,
    seed: int,
    prompt: str,
    filename_prefix: str,
) -> dict:
    """
    method:
      - pi_2step_dwd | pi_4step_dwd | pi_2step_vae | pi_4step_vae
      - pdd_8step_vae | turbo_8step_vae
    attn:
      - spark_v048 (ComfyUI v0.48 native BlockSparseAttention spark-attn keep_percent=20.0)
      - kj_sol (Kijai BF16 SolAttnPatch)
      - comfy_int8_sol (ComfyUI built-in BlockSparseAttention sol-attn tau=1.0)
      - dense (no sparse attention patch)
    """
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["3", 0], "vae": ["4", 0], "prompt": prompt,
            "width": width, "height": height, "length": length,
        }},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
    }

    # Step 1: Model adapter / LoRA + Shift + Sigmas
    use_dwd = False
    if method in ("pi_2step_dwd", "pi_4step_dwd", "pi_2step_vae", "pi_4step_vae"):
        steps = 2 if "2step" in method else 4
        use_dwd = "dwd" in method
        adapter_map = {
            "pi_2step_dwd": "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
            "pi_4step_dwd": "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
            "pi_2step_vae": "pi_h3_1_5_2step_adapter.safetensors",
            "pi_4step_vae": "pi_h3_1_5_4step_adapter.safetensors",
        }
        wf["2"] = {
            "class_type": "Load LakonLab Adapter",
            "inputs": {"model": ["1", 0], "adapter_name": adapter_map[method], "adapter_strength": 1.0},
        }
        wf["19"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}}
        model_after_shift = ["19", 0]
        sigmas_node_needed = ("piflow", steps)
    elif method == "pdd_8step_vae":
        wf["19"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": 12.0, "shift_audio": 3.0}}
        wf["2"] = {
            "class_type": "MiniMaxH3PDDAccApply",
            "inputs": {
                "model": ["19", 0],
                "pdd_file": "minimax_h3_fl2va_pdd_acc_8step_comfyui.safetensors",
                "nfe": "8",
                "lora_strength": 1.0,
                "head_strength": 1.0,
                "on_off_grid": "error",
            },
        }
        model_after_shift = ["2", 0]
        sigmas_node_needed = ("pdd", ["2", 1])
    elif method == "turbo_8step_vae":
        wf["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors",
                "strength_model": 1.0,
            },
        }
        wf["19"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0, "shift_audio": 3.0}}
        model_after_shift = ["19", 0]
        sigmas_node_needed = ("basic", 8)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Step 2: Attention patch
    if attn == "spark_v048":
        wf["20"] = {
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": model_after_shift,
                "selection": "spark-attn",
                "selection.keep_percent": 20.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "dense_blocks": "",
                "min_tokens": 12288,
                "extra_tokens": 0,
                "sink_conditioning": "exact_kv_and_rows",
                "verbose": False,
            },
        }
        final_model = ["20", 0]
    elif attn == "comfy_int8_sol":
        wf["20"] = {
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": model_after_shift,
                "selection": "sol-attn",
                "selection.tau": 1.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "dense_blocks": "0, 1",
                "min_tokens": 12288,
                "extra_tokens": 0,
                "sink_conditioning": "exact_kv_and_rows",
                "verbose": False,
            },
        }
        final_model = ["20", 0]
    elif attn == "kj_sol":
        wf["20"] = {
            "class_type": "SolAttnPatch",
            "inputs": {
                "model": model_after_shift,
                "tau": 1.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "min_tokens": 0,
                "int8_qk": False,
                "sink_conditioning": "exact_kv_and_rows",
                "morton": False,
                "morton_curve": "2d_frame",
                "int8_pv": False,
                "verbose": False,
                "use_tma": False,
                "dense_blocks": "0-1",
            },
        }
        final_model = ["20", 0]
    elif attn == "dense":
        final_model = model_after_shift
    else:
        raise ValueError(f"Unknown attn: {attn}")

    # Step 3: Sigmas
    if sigmas_node_needed[0] == "piflow":
        wf["8"] = {
            "class_type": "pi-Flow Scheduler",
            "inputs": {
                "model": final_model,
                "steps": sigmas_node_needed[1],
                "min_raw_t": 0.0,
                "max_raw_t": 1.0,
                "final_step_size_scale": 0.5,
            },
        }
        sigmas_ref = ["8", 0]
    elif sigmas_node_needed[0] == "pdd":
        sigmas_ref = sigmas_node_needed[1]
    elif sigmas_node_needed[0] == "basic":
        wf["8"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": final_model,
                "scheduler": "simple",
                "steps": sigmas_node_needed[1],
                "denoise": 1.0,
            },
        }
        sigmas_ref = ["8", 0]

    # Step 4: Guider + Sampler + Decode + Save
    wf["9"] = {"class_type": "BasicGuider", "inputs": {"model": final_model, "conditioning": ["6", 0]}}
    wf["11"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["10", 0],
            "guider": ["9", 0],
            "sampler": ["7", 0],
            "sigmas": sigmas_ref,
            "latent_image": ["6", 1],
        },
    }
    if use_dwd:
        wf["12"] = {"class_type": "DWD Decode", "inputs": {"samples": ["11", 0]}}
    else:
        wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}}

    wf["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}}
    wf["14"] = {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": 24}}
    wf["15"] = {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"}}
    return wf


def probe_media(mp4_path: Path) -> dict:
    info = {}
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,sample_rate,channels:format=duration,size",
                "-of", "json", str(mp4_path),
            ],
            text=True, timeout=20,
        )
        j = json.loads(out)
        info["duration_s"] = round(float(j.get("format", {}).get("duration", 0)), 3)
        info["size_bytes"] = int(j.get("format", {}).get("size", 0))
        for s in j.get("streams", []):
            if s.get("codec_type") == "video":
                info["width"] = s.get("width")
                info["height"] = s.get("height")
                info["nb_frames"] = int(s.get("nb_frames") or 0)
            elif s.get("codec_type") == "audio":
                info["audio_sr"] = int(s.get("sample_rate") or 0)
                info["audio_ch"] = int(s.get("channels") or 0)
    except Exception as e:
        info["probe_err"] = str(e)

    try:
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", str(mp4_path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, timeout=20,
        )
        m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", p.stderr)
        m_max = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", p.stderr)
        if m_mean:
            info["audio_mean_db"] = float(m_mean.group(1))
        if m_max:
            info["audio_max_db"] = float(m_max.group(1))
    except Exception:
        pass
    return info


def read_gpu_window_stats(telemetry_csv: Path, start_line: int, gpu_idx: int) -> dict:
    if not telemetry_csv.exists():
        return {}
    lines = telemetry_csv.read_text(encoding="utf-8", errors="replace").splitlines()[start_line:]
    vrams, powers, temps, utils, other_utils = [], [], [], [], []
    for ln in lines:
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[1])
            u = float(parts[2])
            mem = float(parts[3])
            pw = float(parts[4])
            tmp = float(parts[5])
        except ValueError:
            continue
        if idx == gpu_idx:
            vrams.append(mem)
            powers.append(pw)
            temps.append(tmp)
            utils.append(u)
        else:
            other_utils.append(u)
    if not vrams:
        return {}
    powers_sorted = sorted(powers)
    active_p = sorted([p for p, u in zip(powers, utils) if u >= 15]) or powers_sorted
    return {
        "samples": len(vrams),
        "peak_vram_mib": round(max(vrams), 1),
        "median_power_w": round(powers_sorted[len(powers_sorted) // 2], 1),
        "active_median_power_w": round(active_p[len(active_p) // 2], 1),
        "peak_power_w": round(max(powers), 1),
        "max_temp_c": round(max(temps), 1),
        "other_gpu_max_util_pct": round(max(other_utils), 1) if other_utils else 0.0,
    }


def make_cases(suite: str) -> list[dict]:
    cases = []
    if suite == "stark2_m1_m2_m4":
        # M1: 5s 768p (1344x768, 124f) 6 大方法 x (1 cold s42 + 3 warm s43,s44,s45)
        for m in ["pi_2step_dwd", "pi_4step_dwd", "pi_2step_vae", "pi_4step_vae", "pdd_8step_vae", "turbo_8step_vae"]:
            for idx, seed in enumerate([42, 43, 44, 45]):
                is_cold = (idx == 0)
                cases.append({
                    "module": "M1",
                    "group": f"m1_{m}",
                    "case_id": f"m1_{m}_{'cold' if is_cold else 'warm'}_s{seed}",
                    "method": m,
                    "attn": "spark_v048",
                    "width": 1344,
                    "height": 768,
                    "length": 124,
                    "seed": seed,
                    "prompt": PROMPT_OFFICIAL,
                    "free_before": is_cold,
                })
        # M2: Attention 後端畫質抓包（固定 pi_4step_dwd, 1344x768, 124f）
        for att in ["kj_sol", "comfy_int8_sol", "dense"]:
            for idx, seed in enumerate([42, 43]):
                is_cold = (idx == 0)
                cases.append({
                    "module": "M2",
                    "group": f"m2_attn_{att}",
                    "case_id": f"m2_attn_{att}_{'cold' if is_cold else 'warm'}_s{seed}",
                    "method": "pi_4step_dwd",
                    "attn": att,
                    "width": 1344,
                    "height": 768,
                    "length": 124,
                    "seed": seed,
                    "prompt": PROMPT_OFFICIAL,
                    "free_before": is_cold,
                })
        # M4: Prompt 敏感陷阱（短隨意 Prompt vs 官方結構 Prompt）
        for m in ["pi_4step_dwd", "pi_2step_dwd"]:
            for idx, seed in enumerate([42, 43]):
                is_cold = (idx == 0)
                cases.append({
                    "module": "M4",
                    "group": f"m4_short_{m}",
                    "case_id": f"m4_short_{m}_{'cold' if is_cold else 'warm'}_s{seed}",
                    "method": m,
                    "attn": "spark_v048",
                    "width": 1344,
                    "height": 768,
                    "length": 124,
                    "seed": seed,
                    "prompt": PROMPT_SHORT,
                    "free_before": is_cold,
                })
    elif suite == "stark3090_m3":
        # M3: 15.1s (362f) 壓力測試：480p 2-step DWD + 768p (2-step DWD / 4-step DWD / 4-step VAE / PDD 8-step)
        specs = [
            ("m3_480p_15s_pi_2step_dwd", "pi_2step_dwd", 864, 480, 362, [42, 43, 44, 45]),
            ("m3_768p_15s_pi_2step_dwd", "pi_2step_dwd", 1344, 768, 362, [42, 43, 44, 45]),
            ("m3_768p_15s_pi_4step_dwd", "pi_4step_dwd", 1344, 768, 362, [42, 43, 44, 45]),
            ("m3_768p_15s_pi_4step_vae", "pi_4step_vae", 1344, 768, 362, [42, 43, 44, 45]),
            ("m3_768p_15s_pdd_8step_vae", "pdd_8step_vae", 1344, 768, 362, [42, 43]),
        ]
        for grp, m, w, h, ln, seeds in specs:
            for idx, seed in enumerate(seeds):
                is_cold = (idx == 0)
                cases.append({
                    "module": "M3",
                    "group": grp,
                    "case_id": f"{grp}_{'cold' if is_cold else 'warm'}_s{seed}",
                    "method": m,
                    "attn": "spark_v048",
                    "width": w,
                    "height": h,
                    "length": ln,
                    "seed": seed,
                    "prompt": PROMPT_OFFICIAL,
                    "free_before": is_cold,
                })
    elif suite.startswith("m5_batch_"):
        # 四卡分片跑 M5: m5_batch_2step_a (0..4), m5_batch_2step_b (5..9), m5_batch_4step_a (0..4), m5_batch_4step_b (5..9)
        _, _, step_tag, half = suite.split("_")
        method = "pi_2step_dwd" if step_tag == "2step" else "pi_4step_dwd"
        sl = slice(0, 5) if half == "a" else slice(5, 10)
        for idx, (ptag, ptxt) in enumerate(BATCH10_PROMPTS[sl]):
            cases.append({
                "module": "M5",
                "group": f"m5_{method}",
                "case_id": f"m5_{method}_{ptag}_s101",
                "method": method,
                "attn": "spark_v048",
                "width": 1344,
                "height": 768,
                "length": 124,
                "seed": 101,
                "prompt": ptxt,
                "free_before": (idx == 0),
            })
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--port", type=int, default=8190)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--telemetry", required=True)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    base_url = f"http://127.0.0.1:{args.port}"
    host = socket.gethostname()
    res_path = LOG_DIR / f"results_{args.suite}.jsonl"
    done_flag = LOG_DIR / f"DONE_{args.suite}.flag"
    telemetry_csv = Path(args.telemetry)

    # 讀取已完成 case_id（支援斷點續跑）
    completed = set()
    if res_path.exists():
        for ln in res_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("status") in ("success", "oom_or_error"):
                    completed.add(rec["case_id"])
            except Exception:
                pass

    cases = make_cases(args.suite)
    print(f"[{host}] Suite={args.suite} total={len(cases)} already_done={len(completed)} port={args.port} gpu={args.gpu}", flush=True)

    for i, c in enumerate(cases, 1):
        cid = c["case_id"]
        if cid in completed:
            print(f"[{i}/{len(cases)}] SKIP {cid}", flush=True)
            continue

        if c.get("free_before"):
            free_comfy(base_url)

        wf = build_workflow(
            method=c["method"],
            attn=c["attn"],
            width=c["width"],
            height=c["height"],
            length=c["length"],
            seed=c["seed"],
            prompt=c["prompt"],
            filename_prefix=f"ep04_{cid}",
        )

        # 記錄遙測起點行號
        start_line = len(telemetry_csv.read_text(encoding="utf-8", errors="replace").splitlines()) if telemetry_csv.exists() else 0
        t0 = time.time()
        print(f"[{i}/{len(cases)}] RUN {cid} ({c['method']} | {c['attn']} | {c['width']}x{c['height']}x{c['length']} | s{c['seed']})", flush=True)

        rec = {
            "host": host,
            "gpu": args.gpu,
            "suite": args.suite,
            "module": c["module"],
            "group": c["group"],
            "case_id": cid,
            "method": c["method"],
            "attn": c["attn"],
            "width": c["width"],
            "height": c["height"],
            "length": c["length"],
            "seed": c["seed"],
            "is_cold": bool(c.get("free_before")),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        try:
            resp = http_json(f"{base_url}/prompt", {"prompt": wf}, timeout=60)
            pid = resp["prompt_id"]
            rec["prompt_id"] = pid

            while True:
                time.sleep(2.0)
                hist = http_json(f"{base_url}/history/{pid}", timeout=20)
                if pid in hist:
                    wall_s = round(time.time() - t0, 2)
                    entry = hist[pid]
                    st = entry.get("status", {})
                    msgs = st.get("messages", [])
                    t_start = next((m[1].get("timestamp") for m in msgs if m[0] == "execution_start"), None)
                    t_end = next((m[1].get("timestamp") for m in msgs if m[0] in ("execution_success", "execution_error")), None)
                    comfy_s = round((t_end - t_start) / 1000.0, 2) if (t_start and t_end) else wall_s

                    rec["wall_sec"] = wall_s
                    rec["comfy_exec_sec"] = comfy_s
                    rec["gpu_stats"] = read_gpu_window_stats(telemetry_csv, start_line, args.gpu)

                    if st.get("status_str") == "success":
                        outs = entry.get("outputs", {})
                        src_fp = None
                        for node_out in outs.values():
                            for item in node_out.get("images", []) + node_out.get("videos", []):
                                cand = COMFY_OUT / item.get("subfolder", "") / item["filename"]
                                if cand.exists():
                                    src_fp = cand
                                    break
                        if src_fp and src_fp.exists():
                            dst_fp = OUT_DIR / f"{cid}.mp4"
                            shutil.move(str(src_fp), str(dst_fp))
                            rec["status"] = "success"
                            rec["output_file"] = str(dst_fp)
                            rec["sha256"] = hashlib.sha256(dst_fp.read_bytes()).hexdigest()
                            rec["media"] = probe_media(dst_fp)
                            print(
                                f"  -> OK {cid} | wall={wall_s}s exec={comfy_s}s | "
                                f"vram={rec['gpu_stats'].get('peak_vram_mib')}MiB | "
                                f"pwr={rec['gpu_stats'].get('active_median_power_w')}W | "
                                f"audio={rec['media'].get('audio_mean_db')}dB",
                                flush=True,
                            )
                        else:
                            rec["status"] = "oom_or_error"
                            rec["error"] = f"Output video missing: {outs}"
                            print(f"  -> ERR {cid}: output missing", flush=True)
                    else:
                        err_msg = next((m[1].get("exception_message") for m in msgs if m[0] == "execution_error"), str(st))
                        rec["status"] = "oom_or_error"
                        rec["error"] = str(err_msg)[:500]
                        print(f"  -> FAIL {cid} in {wall_s}s: {rec['error'][:160]}", flush=True)
                        free_comfy(base_url)
                    break
        except Exception as e:
            rec["wall_sec"] = round(time.time() - t0, 2)
            rec["status"] = "oom_or_error"
            rec["error"] = str(e)[:500]
            rec["gpu_stats"] = read_gpu_window_stats(telemetry_csv, start_line, args.gpu)
            print(f"  -> EXCEPTION {cid}: {e}", flush=True)
            free_comfy(base_url)

        with res_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    done_flag.write_text(f"DONE {args.suite} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n", encoding="utf-8")
    print(f"[{host}] SUITE_COMPLETED: {args.suite}", flush=True)


if __name__ == "__main__":
    main()
