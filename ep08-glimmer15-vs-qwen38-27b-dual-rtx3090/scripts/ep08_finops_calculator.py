#!/usr/bin/env python3
"""EP08 Dual-Lens FinOps & Idle Compute Tax Calculator (@theloadtest).

Reads actual measured ep08_results.jsonl and computes apples-to-apples costs for both:
  - 2x Used RTX 3090 (48GB NVLink) Production Server ($2,330 rig / 36mo + 65W idle tax)
  - 1x Used RTX 3090 (24GB) Local Workstation ($1,400 rig / 36mo + 45W idle tax)
across US ($0.17/kWh), TW/JP ($0.13/kWh), DE/CA ($0.40/kWh) vs Dec 2026 official Cloud APIs.
"""
import argparse
import json
from pathlib import Path

CLOUD_APIS = {
    "DeepSeek-V4.1-Flash (Off-Peak)": {"in_per_1m": 0.15, "out_per_1m": 0.60, "cache_hit_per_1m": 0.003},
    "DeepSeek-V4.1-Flash (Peak)": {"in_per_1m": 0.30, "out_per_1m": 1.20, "cache_hit_per_1m": 0.006},
    "OpenAI GPT-5": {"in_per_1m": 1.25, "out_per_1m": 10.00, "cache_hit_per_1m": 0.125},
    "Claude Sonnet 4.6": {"in_per_1m": 3.00, "out_per_1m": 15.00, "cache_hit_per_1m": 0.30},
}

RATES_KWH = {"US_avg": 0.17, "TW_JP": 0.13, "DE_CA": 0.40}

RIG_PROFILES = {
    1: {"rig_usd": 1400.0, "amort_months": 36, "base_active_w": 85.0, "idle_wall_w": 45.0},
    2: {"rig_usd": 2330.0, "amort_months": 36, "base_active_w": 105.0, "idle_wall_w": 65.0},
}


def analyze_case(name: str, tg_tps: float, gpu_power_w: float, gpu_count: int) -> dict:
    rig = RIG_PROFILES[gpu_count]
    total_active_w = gpu_power_w + rig["base_active_w"]
    amort_mo = rig["rig_usd"] / rig["amort_months"]
    secs_per_1m = 1_000_000.0 / max(tg_tps, 0.01)
    kwh_per_1m = (total_active_w / 1000.0) * (secs_per_1m / 3600.0)
    lens1 = {k: round(kwh_per_1m * rate, 4) for k, rate in RATES_KWH.items()}

    utilization_rows = []
    for active_h_day in (1, 4, 12, 24):
        idle_h_day = 24 - active_h_day
        active_kwh_mo = (total_active_w / 1000.0) * active_h_day * 30.0
        idle_kwh_mo = (rig["idle_wall_w"] / 1000.0) * idle_h_day * 30.0
        tokens_out_mo_m = (tg_tps * active_h_day * 3600.0 * 30.0) / 1_000_000.0
        row = {
            "active_hours_per_day": active_h_day,
            "idle_pct": round(idle_h_day / 24.0 * 100.0, 1),
            "monthly_out_m_tokens_at_100pct_decode": round(tokens_out_mo_m, 2),
            "amort_usd_mo": round(amort_mo, 2),
            "by_region": {},
        }
        for rk, rate in RATES_KWH.items():
            elec_active = active_kwh_mo * rate
            elec_idle = idle_kwh_mo * rate
            total_mo = amort_mo + elec_active + elec_idle
            realistic_out_m = max(tokens_out_mo_m * 0.30, 0.01)
            row["by_region"][rk] = {
                "elec_active_usd_mo": round(elec_active, 2),
                "elec_idle_tax_usd_mo": round(elec_idle, 2),
                "total_usd_mo": round(total_mo, 2),
                "effective_usd_per_1m_out_30pct_duty": round(total_mo / realistic_out_m, 3),
                "breakeven_m_out_tokens_vs_api": {
                    api_name: round(total_mo / api["out_per_1m"], 2)
                    for api_name, api in CLOUD_APIS.items()
                },
            }
        utilization_rows.append(row)

    return {
        "name": name,
        "gpu_count": gpu_count,
        "measured_tps": tg_tps,
        "measured_gpu_power_w": gpu_power_w,
        "total_wall_active_w": round(total_active_w, 1),
        "kwh_per_1m_out_tokens": round(kwh_per_1m, 4),
        "lens1_pure_electricity_usd_per_1m_out": lens1,
        "lens2_monthly_with_amort_and_idle_tax": utilization_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-jsonl", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    recs = {}
    for line in Path(args.results_jsonl).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["case_id"]] = r

    targets = [
        ("Qwen3.8-27B Abliterated SGLang 4-Conc (2x 3090)", "s1_qwen38_sglang_dflash2_m1b_conc4", "aggregate_tps", 2),
        ("Qwen3.8-27B Abliterated SGLang Coding (2x 3090)", "s1_qwen38_sglang_dflash2_m3_code_fast", "tg_tps", 2),
        ("Muse-Glimmer-1.5 Uncensored SGLang 4-Conc (2x 3090)", "s2_glimmer_unc_sglang_dflash2_m1b_conc4", "aggregate_tps", 2),
        ("Muse-Glimmer-1.5 Uncensored SGLang Coding (2x 3090)", "s2_glimmer_unc_sglang_dflash2_m3_code_fast", "tg_tps", 2),
        ("Muse-Glimmer-1.5 Official SGLang 4-Conc (2x 3090)", "s3_glimmer_off_sglang_dflash2_m1b_conc4", "aggregate_tps", 2),
        ("Muse-Glimmer-1.5 Uncensored llama.cpp Coding (1x 3090)", "l2_glimmer_unc_1x_m3_code_fast", "tg_tps", 1),
        ("Qwen3.8-27B Abliterated llama.cpp Coding (1x 3090)", "l3_qwen38_abl_1x_kapitsa_m3_code_fast", "tg_tps", 1),
    ]
    out = {"cloud_apis_dec2026": CLOUD_APIS, "rates_kwh": RATES_KWH, "models": []}
    for label, cid, metric_key, gcnt in targets:
        r = recs.get(cid)
        if not r:
            continue
        tps = r.get(metric_key) or r.get("tg_tps_median") or r.get("tg_tps")
        if not tps:
            continue
        pwr = (r.get("telemetry") or {}).get("total_active_median_power_w") or (650.0 if gcnt == 2 else 325.0)
        out["models"].append(analyze_case(label, float(tps), float(pwr), gcnt))

    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FINOPS] Wrote {args.out_json} ({len(out['models'])} models)")


if __name__ == "__main__":
    main()
