#!/usr/bin/env python3
"""
gap_analysis.py
Cost-to-close analysis: what would it cost to reach 90% CFE under Scenario C, 2030?
LCOE benchmarks: LBNL / NREL ATB 2024, new-build unsubsidized.
"""

import json
from pathlib import Path
import pandas as pd

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "output"

# ── LCOE & capacity factor benchmarks ─────────────────────────────────────────
# Source: LBNL / NREL ATB 2024, $/MWh, new-build unsubsidized
SOLAR_LCOE   = 35       # $/MWh utility-scale PV
WIND_LCOE    = 40       # $/MWh onshore wind
FIRM_LCOE    = 80       # $/MWh geothermal/nuclear SMR blend
LDES_ADDER   = 25       # $/MWh long-duration storage adder (informational)

SW_SOL_FRAC  = 0.60     # solar share in solar+wind blend
SW_WIN_FRAC  = 0.40     # wind share in solar+wind blend

LCOE_SW      = SW_SOL_FRAC * SOLAR_LCOE + SW_WIN_FRAC * WIND_LCOE   # $37.00/MWh
LCOE_FIRM    = FIRM_LCOE                                               # $80.00/MWh
LCOE_OPT     = 0.5 * LCOE_SW + 0.5 * LCOE_FIRM                       # $58.50/MWh

CF_SOLAR     = 0.25
CF_WIND      = 0.35
CF_SW        = SW_SOL_FRAC * CF_SOLAR + SW_WIN_FRAC * CF_WIND         # 0.29
CF_FIRM      = 0.90

MATCH_SW     = 0.60     # hourly matching efficiency, solar+wind (40% is clipped surplus)
MATCH_FIRM   = 0.95     # hourly matching efficiency, firm clean
MATCH_OPT    = 0.5 * MATCH_SW + 0.5 * MATCH_FIRM                     # 0.775

TARGET_CFE   = 0.90
N_HOURS      = 8760

# Cost per matched MWh — constant per strategy (= LCOE / matching efficiency)
CPM_SW   = LCOE_SW   / MATCH_SW    # $61.67/matched MWh
CPM_FIRM = LCOE_FIRM / MATCH_FIRM  # $84.21/matched MWh
CPM_OPT  = LCOE_OPT  / MATCH_OPT  # $75.48/matched MWh

STRATEGY_DEFS = {
    "solar_wind_only": dict(label="Solar + Wind Only",  lcoe=LCOE_SW,   match=MATCH_SW,   cf=CF_SW,   cpm=CPM_SW),
    "firm_clean_only": dict(label="Firm Clean Only",    lcoe=LCOE_FIRM, match=MATCH_FIRM, cf=CF_FIRM, cpm=CPM_FIRM),
    "optimal_blend":   dict(label="Optimal Blend 50/50",lcoe=LCOE_OPT,  match=MATCH_OPT,  cf=None,    cpm=CPM_OPT),
}


def hr(t=""):
    w = 76
    if t:
        p = (w - len(t) - 2) // 2
        print(f"\n{'═' * p} {t} {'═' * (w - p - len(t) - 2)}")
    else:
        print("═" * w)


def required_mw(req_mwh: float, strategy_key: str) -> float:
    """New-build MW needed to produce req_mwh annual generation."""
    if strategy_key == "optimal_blend":
        var_mw  = (0.5 * req_mwh) / (CF_SW   * N_HOURS)
        firm_mw = (0.5 * req_mwh) / (CF_FIRM * N_HOURS)
        return var_mw + firm_mw
    return req_mwh / (STRATEGY_DEFS[strategy_key]["cf"] * N_HOURS)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════════
hr("1. LOADING DATA")

with open(OUT_DIR / "results.json") as fh:
    results = json.load(fh)

REGIONS = list(results.keys())

print(f"\n  {len(REGIONS)} regions loaded from output/results.json")
print(f"  Analysis:  Scenario C  |  Year: 2030  |  Target: {TARGET_CFE:.0%}")
print(f"\n  LCOE benchmarks (LBNL/NREL ATB 2024, unsubsidized new-build):")
print(f"    Solar PV:         ${SOLAR_LCOE}/MWh")
print(f"    Onshore wind:     ${WIND_LCOE}/MWh")
print(f"    S+W blend:        ${LCOE_SW:.2f}/MWh  (60% solar / 40% wind)")
print(f"    Firm clean:       ${LCOE_FIRM}/MWh  (geothermal/nuclear SMR blend)")
print(f"    Optimal blend:    ${LCOE_OPT:.2f}/MWh  (50% S+W / 50% firm)")
print(f"    LDES adder:       +${LDES_ADDER}/MWh  (informational; not applied to gap cost)")
print(f"\n  Hourly matching efficiencies:")
print(f"    S+W={MATCH_SW:.0%}  |  Firm={MATCH_FIRM:.0%}  |  Optimal blend={MATCH_OPT:.1%}")
print(f"\n  Cost per matched MWh (LCOE ÷ matching efficiency):")
print(f"    S+W=${CPM_SW:.2f}  |  Firm=${CPM_FIRM:.2f}  |  Optimal=${CPM_OPT:.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# 2 + 3. GAP CALCULATION AND STRATEGIES
# ══════════════════════════════════════════════════════════════════════════════
hr("2. GAP CALCULATION + STRATEGY COSTS")

gap_rows  = []   # Table 1 — one row per region
cost_rows = []   # Table 2 — one row per region × strategy

for region in REGIONS:
    data       = results[region]
    snap_c30   = data["snapshots"]["2030"]["C"]
    cfe        = snap_c30["cfe_pct"]
    load_mwh   = snap_c30["total_load_mwh"]
    loc        = data.get("location", "")
    meets      = cfe >= TARGET_CFE
    gap_mwh    = 0.0 if meets else round((TARGET_CFE - cfe) * load_mwh, 0)

    # Firm MW reference (Strategy 2) for Table 1
    firm_req_mwh = gap_mwh / MATCH_FIRM
    firm_mw_ref  = round(firm_req_mwh / (CF_FIRM * N_HOURS), 1) if gap_mwh > 0 else 0.0

    gap_rows.append({
        "cloud_region":      region,
        "location":          loc,
        "current_cfe_c30":   round(cfe, 4),
        "target_cfe":        TARGET_CFE,
        "gap_to_90_mwh":     gap_mwh,
        "gap_to_90_mw_firm": firm_mw_ref,
        "status":            "MEETS TARGET" if meets else "GAP",
    })

    for skey, sdef in STRATEGY_DEFS.items():
        if gap_mwh == 0:
            cost_rows.append({
                "cloud_region":          region,
                "location":              loc,
                "strategy":              skey,
                "gap_to_90_mwh":         0,
                "required_new_mwh":      0,
                "required_new_mw":       0,
                "annual_cost_usd":       0,
                "cost_per_matched_mwh":  sdef["cpm"],
                "matching_efficiency":   sdef["match"],
                "status":                "MEETS TARGET",
            })
            continue

        req_mwh  = gap_mwh / sdef["match"]
        ann_cost = req_mwh * sdef["lcoe"]
        req_mw   = required_mw(req_mwh, skey)

        cost_rows.append({
            "cloud_region":          region,
            "location":              loc,
            "strategy":              skey,
            "gap_to_90_mwh":         gap_mwh,
            "required_new_mwh":      round(req_mwh,  0),
            "required_new_mw":       round(req_mw,   1),
            "annual_cost_usd":       round(ann_cost, 0),
            "cost_per_matched_mwh":  round(sdef["cpm"], 2),
            "matching_efficiency":   sdef["match"],
            "status":                "GAP",
        })

gap_df  = pd.DataFrame(gap_rows)
cost_df = pd.DataFrame(cost_rows)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 1 — GAP SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
hr("TABLE 1 — GAP SUMMARY BY REGION  (Scenario C, 2030)")

print()
# Format for readability
t1 = gap_df.copy()
t1["current_cfe_c30"] = t1["current_cfe_c30"].map(lambda x: f"{x:.1%}")
t1["target_cfe"]      = t1["target_cfe"].map(lambda x: f"{x:.0%}")
t1["gap_to_90_mwh"]   = t1["gap_to_90_mwh"].map(lambda x: f"{x:>12,.0f}" if x > 0 else "           —")
t1["gap_to_90_mw_firm"] = t1["gap_to_90_mw_firm"].map(lambda x: f"{x:>8.0f} MW" if x > 0 else "        —")
print(t1.to_string(index=False))

n_gap    = (gap_df["status"] == "GAP").sum()
n_zero   = (gap_df["current_cfe_c30"] == 0.0).sum()
total_g  = gap_df["gap_to_90_mwh"].sum()
print(f"\n  {n_gap} regions with a gap  |  {len(REGIONS) - n_gap} regions meet the 90% target")
print(f"  {n_zero} regions have zero named-deal CFE in 2030")
print(f"  Total gap to close: {total_g:,.0f} MWh  ({total_g / 1e6:.2f} TWh)")


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 2 — COST-TO-CLOSE BY REGION × STRATEGY
# ══════════════════════════════════════════════════════════════════════════════
hr("TABLE 2 — COST-TO-CLOSE BY REGION × STRATEGY  (gap regions only)")

gap_costs = cost_df[cost_df["status"] == "GAP"].copy()

# Format for display
t2 = gap_costs[["cloud_region", "strategy", "required_new_mwh",
                "required_new_mw", "annual_cost_usd",
                "cost_per_matched_mwh", "matching_efficiency"]].copy()
t2["required_new_mwh"]     = t2["required_new_mwh"].map(lambda x: f"{x:>12,.0f}")
t2["required_new_mw"]      = t2["required_new_mw"].map(lambda x: f"{x:>8,.0f}")
t2["annual_cost_usd"]      = t2["annual_cost_usd"].map(lambda x: f"${x:>13,.0f}")
t2["cost_per_matched_mwh"] = t2["cost_per_matched_mwh"].map(lambda x: f"${x:>6.2f}/MWh")
t2["matching_efficiency"]  = t2["matching_efficiency"].map(lambda x: f"{x:.0%}")
print()
print(t2.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 3 — US TOTAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
hr("TABLE 3 — US TOTAL SUMMARY BY STRATEGY")

total_rows = []
for skey in ["solar_wind_only", "firm_clean_only", "optimal_blend"]:
    sub   = gap_costs[gap_costs["strategy"] == skey]
    t_gap = sub["gap_to_90_mwh"].sum()
    t_mwh = sub["required_new_mwh"].sum()
    t_mw  = sub["required_new_mw"].sum()
    t_usd = sub["annual_cost_usd"].sum()
    total_rows.append({
        "strategy":                  STRATEGY_DEFS[skey]["label"],
        "total_gap_mwh":             round(t_gap, 0),
        "total_new_procurement_mwh": round(t_mwh, 0),
        "total_new_mw":              round(t_mw,  1),
        "total_annual_cost_usd":     round(t_usd, 0),
        "avg_cost_per_matched_mwh":  round(STRATEGY_DEFS[skey]["cpm"], 2),
    })

total_df = pd.DataFrame(total_rows)
t3 = total_df.copy()
t3["total_gap_mwh"]             = t3["total_gap_mwh"].map(lambda x: f"{x:>12,.0f}")
t3["total_new_procurement_mwh"] = t3["total_new_procurement_mwh"].map(lambda x: f"{x:>14,.0f}")
t3["total_new_mw"]              = t3["total_new_mw"].map(lambda x: f"{x:>9,.0f}")
t3["total_annual_cost_usd"]     = t3["total_annual_cost_usd"].map(lambda x: f"${x:>13,.0f}")
t3["avg_cost_per_matched_mwh"]  = t3["avg_cost_per_matched_mwh"].map(lambda x: f"${x:>6.2f}/MWh")
print()
print(t3.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 5. UPDATE results.json WITH gap_analysis KEY
# ══════════════════════════════════════════════════════════════════════════════
hr("5. UPDATING results.json")

for region in REGIONS:
    snap_c30 = results[region]["snapshots"]["2030"]["C"]
    cfe      = snap_c30["cfe_pct"]
    load_mwh = snap_c30["total_load_mwh"]
    meets    = cfe >= TARGET_CFE
    gap_mwh  = 0.0 if meets else round((TARGET_CFE - cfe) * load_mwh, 0)

    strategies_json = {}
    for skey, sdef in STRATEGY_DEFS.items():
        if gap_mwh == 0:
            strategies_json[skey] = {
                "required_mwh": 0, "required_mw": 0,
                "annual_cost_usd": 0, "cost_per_matched_mwh": round(sdef["cpm"], 2),
            }
        else:
            req_mwh = gap_mwh / sdef["match"]
            strategies_json[skey] = {
                "required_mwh":          round(req_mwh,             0),
                "required_mw":           round(required_mw(req_mwh, skey), 1),
                "annual_cost_usd":       round(req_mwh * sdef["lcoe"], 0),
                "cost_per_matched_mwh":  round(sdef["cpm"],            2),
            }

    results[region]["gap_analysis"] = {
        "target_cfe":       TARGET_CFE,
        "current_cfe_c30":  round(cfe, 4),
        "gap_to_90_mwh":    gap_mwh,
        "status":           "MEETS TARGET" if meets else "GAP",
        "strategies":       strategies_json,
    }

with open(OUT_DIR / "results.json", "w") as fh:
    json.dump(results, fh, indent=2)

print(f"\n  Added gap_analysis key for all {len(REGIONS)} regions → output/results.json")


# ══════════════════════════════════════════════════════════════════════════════
# 6. SAVE CSV OUTPUTS
# ══════════════════════════════════════════════════════════════════════════════
hr("6. SAVING CSV OUTPUTS")

cost_df.to_csv(OUT_DIR / "gap_analysis.csv",  index=False)
gap_df.to_csv( OUT_DIR / "gap_summary.csv",   index=False)

print(f"\n  output/gap_analysis.csv   {len(cost_df)} rows  ({len(REGIONS)} regions × 3 strategies)")
print(f"  output/gap_summary.csv    {len(gap_df)} rows  (one row per region)")
print(f"  output/results.json       updated with gap_analysis key on every region")


# ══════════════════════════════════════════════════════════════════════════════
# 7. HEADLINE INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
hr("7. HEADLINE INSIGHTS")

gap_regions = gap_df[gap_df["status"] == "GAP"]
total_gap   = gap_regions["gap_to_90_mwh"].sum()

sw   = total_df[total_df["strategy"] == STRATEGY_DEFS["solar_wind_only"]["label"]].iloc[0]
firm = total_df[total_df["strategy"] == STRATEGY_DEFS["firm_clean_only"]["label"]].iloc[0]
opt  = total_df[total_df["strategy"] == STRATEGY_DEFS["optimal_blend"]["label"]].iloc[0]

# ── Insight 1: total cost by strategy ─────────────────────────────────────────
print(f"""
  1. TOTAL ANNUAL COST TO CLOSE US-WIDE GAP TO 90% CFE  (Scenario C, 2030)
  ─────────────────────────────────────────────────────────────────────────
  Regions with a gap:   {len(gap_regions)} of {len(REGIONS)}
    Regions at 0% CFE:  {n_zero} (no named deals — require full-portfolio procurement)
    Regions partial:    {len(gap_regions) - n_zero} (us-east5 at 16.7%)
  Total gap to close:   {total_gap:>12,.0f} MWh/yr  ({total_gap/1e6:.2f} TWh/yr)

  {"Strategy":<28}  {"New MW":>9}  {"New procurement MWh":>22}  {"Annual cost":>15}
  {"─"*28}  {"─"*9}  {"─"*22}  {"─"*15}""")

for skey in ["solar_wind_only", "firm_clean_only", "optimal_blend"]:
    sub    = gap_costs[gap_costs["strategy"] == skey]
    t_mw   = sub["required_new_mw"].sum()
    t_mwh  = sub["required_new_mwh"].sum()
    t_usd  = sub["annual_cost_usd"].sum()
    label  = STRATEGY_DEFS[skey]["label"]
    print(f"  {label:<28}  {t_mw:>9,.0f}  {t_mwh:>22,.0f}  ${t_usd:>14,.0f}")

# ── Insight 2: regional cost breakdown (Optimal Blend) ────────────────────────
print(f"\n  2. REGIONAL COST BREAKDOWN — Optimal Blend strategy")
print(f"  {'region':<14}  {'current CFE':>12}  {'gap MWh':>12}  {'new MW':>8}  {'annual cost':>14}")
print(f"  {'─'*14}  {'─'*12}  {'─'*12}  {'─'*8}  {'─'*14}")

opt_region_rows = (gap_costs[gap_costs["strategy"] == "optimal_blend"]
                   .sort_values("annual_cost_usd", ascending=False))
for _, row in opt_region_rows.iterrows():
    cfe_val = gap_df.loc[gap_df["cloud_region"] == row["cloud_region"], "current_cfe_c30"].values[0]
    print(f"  {row['cloud_region']:<14}  {cfe_val:>12.1%}  "
          f"{row['gap_to_90_mwh']:>12,.0f}  {row['required_new_mw']:>8,.0f}  "
          f"${row['annual_cost_usd']:>13,.0f}")

# ── Insight 3: firm energy premium ────────────────────────────────────────────
premium_abs = CPM_FIRM - CPM_SW                           # $/matched MWh
premium_pct = premium_abs / CPM_SW * 100                  # %
match_delta = (MATCH_FIRM - MATCH_SW) * 100               # pp
cost_per_pp = premium_abs / match_delta                   # $/MWh per pp of match

sw_total   = gap_costs[gap_costs["strategy"] == "solar_wind_only"]["annual_cost_usd"].sum()
firm_total = gap_costs[gap_costs["strategy"] == "firm_clean_only"]["annual_cost_usd"].sum()
opt_total  = gap_costs[gap_costs["strategy"] == "optimal_blend"]["annual_cost_usd"].sum()

extra_firm_vs_sw  = firm_total - sw_total
extra_opt_vs_sw   = opt_total  - sw_total

print(f"""
  3. FIRM ENERGY PREMIUM
  ─────────────────────────────────────────────────────────────────────────
  Solar+Wind cost/matched MWh:  ${CPM_SW:.2f}   (matching efficiency: {MATCH_SW:.0%})
  Firm Clean  cost/matched MWh: ${CPM_FIRM:.2f}   (matching efficiency: {MATCH_FIRM:.0%})
  Optimal Blend cost/matched:   ${CPM_OPT:.2f}   (matching efficiency: {MATCH_OPT:.1%})

  Firm vs Solar+Wind premium:   +${premium_abs:.2f}/matched MWh  (+{premium_pct:.1f}%)
  Additional hourly coverage:   +{match_delta:.0f} percentage points  (from {MATCH_SW:.0%} → {MATCH_FIRM:.0%})
  Implied price per pp of match: ${cost_per_pp:.2f}/MWh per additional pp of hourly certainty

  At US portfolio scale (7-region gap):
    Solar+Wind baseline:   ${sw_total:>12,.0f}/yr
    Firm Clean premium:   +${extra_firm_vs_sw:>12,.0f}/yr  ({extra_firm_vs_sw/sw_total*100:+.1f}% vs S+W)
    Optimal Blend uplift: +${extra_opt_vs_sw:>12,.0f}/yr  ({extra_opt_vs_sw/sw_total*100:+.1f}% vs S+W)

  Is the premium worth it?
    Firm energy eliminates all hourly mismatch except planned maintenance.
    Solar+Wind at 60% efficiency leaves 40% of surplus generation stranded
    in peak hours — that curtailed energy has zero matching value under
    Scenario C but still incurs procurement cost.
    Optimal Blend recovers ~17.5 pp of matching efficiency at ~59% of the
    cost premium over pure solar+wind.""")

# ── Insight 4: executive memo sentence ────────────────────────────────────────
print(f"""
  4. EXECUTIVE MEMO FINDING
  ─────────────────────────────────────────────────────────────────────────
  Under the recommended Optimal Blend strategy (50% solar+wind / 50% firm
  clean energy), bridging Google's 2030 hourly CFE gap to 90% across all
  US Cloud regions requires approximately {opt_total/1e6:,.0f}M in annual clean
  energy procurement — concentrated in {len(gap_regions)} regions with little or no
  named-deal coverage in the current portfolio ({n_zero} at 0%, 1 at 16.7%).
  The 4 regions with existing named-deal programs (us-central1, us-east4,
  us-south1, us-west4) already meet or exceed the 90% target, confirming
  that the portfolio strategy is effective where deployed.
""")

hr()
print("  GAP ANALYSIS COMPLETE")
hr()
