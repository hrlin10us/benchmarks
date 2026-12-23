#!/usr/bin/env python3
"""EP07 Dual-Lens FinOps & Idle Compute Tax Calculator (@theloadtest).

Reads actual measured ep07_results.jsonl (tg_tps_median & active_median_power_w)
and computes apples-to-apples costs across:
  - Lens 1: Pure Active Electricity ($/1M output tokens at US $0.17, TW/JP $0.13, DE/CA $0.40 per kWh)
  - Lens 2: Total Monthly Cost incl. 36-mo Used Hardware Amortization + 24/7 Idle Compute Tax
            at 1h/day, 4h/day, 12h/day, and 24h/day utilization
  - Cloud API Crossover vs verified Dec 2026 official pricing:
      * DeepSeek-V4.1-Flash (Off-Peak $0.60/1M out, Peak $1.20/1M out)
      * OpenAI GPT-5 ($10.00/1M out)
      * Anthropic Claude Sonnet 4.6 ($15.00/1M out)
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

RATES_KWH = {
    "US_avg": 0.17,
    "TW_JP": 0.13,
    "DE_CA": 0.40,
}

RIG_PROFILES = {
    1: {"rig_usd": 1400.0, "amort_months": 36, "base_active_w": 85.0, "idle_wall_w": 45.0},   # 1x used 3090 ($750) + host ($650)
    2: {"rig_usd": 2330.0, "amort_months": 36, "base_active_w": 105.0, "idle_wall_w": 65.0},  # 2x used 3090 ($1500) + NVLink ($80) + host ($750)
}


def analyze_case(name: str, tg_tps: float, gpu_power_w: float, gpu_count: int = 1) -> dict:
    rig = RIG_PROFILES[gpu_count]
    total_active_w = gpu_power_w + rig["base_active_w"]
    amort_mo = rig["rig_usd"] / rig["amort_months"]
    secs_per_1m = 1_000_000.0 / max(tg_tps, 0.01)
    kwh_per_1m = (total_active_w / 1000.0) * (secs_per_1m / 3600.0)

    lens1_elec_per_1m = {k: round(kwh_per_1m * rate, 4) for k, rate in RATES_KWH.items()}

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
            # Effective $/1M output assuming realistic 30% duty cycle during active hours (prompts + thinking + typing)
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
        "measured_tg_tps": tg_tps,
        "measured_gpu_power_w": gpu_power_w,
        "total_wall_active_w": round(total_active_w, 1),
        "kwh_per_1m_out_tokens": round(kwh_per_1m, 4),
        "lens1_pure_electricity_usd_per_1m_out": lens1_elec_per_1m,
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
        ("Qwen4-35B-A3B + DFlash (1x 3090)", "m1_qwen4_1x_dflash", 1),
        ("Muse-Glimmer-1.5-30B + DFlash (1x 3090)", "m1_glimmer_1x_dflash", 1),
        ("NemoChonk-95B-A7B -ub 512 + MTP (1x 3090)", "m1_chonk95b_1x_ub512_mtp", 1),
        ("NemoChonk-95B-A7B -ub 512 + Ludicrous (1x 3090)", "m1_chonk95b_1x_ub512_ludicrous_mtp", 1),
        ("NemoChonk-95B-A7B Default No-MTP (1x 3090)", "m1_chonk95b_1x_nomtp", 1),
    ]
    out = {"cloud_apis_dec2026": CLOUD_APIS, "rates_kwh": RATES_KWH, "models": []}
    for label, cid, gcnt in targets:
        r = recs.get(cid)
        if not r or not r.get("tg_tps_median"):
            continue
        pwr = (r.get("telemetry") or {}).get("total_active_median_power_w") or 260.0
        out["models"].append(analyze_case(label, float(r["tg_tps_median"]), float(pwr), gcnt))

    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FINOPS] Wrote {args.out_json} ({len(out['models'])} models)")


if __name__ == "__main__":
    main()
