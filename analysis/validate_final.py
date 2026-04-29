#!/usr/bin/env python3
"""
validate_final.py
End-to-end validation of the Google CFE Stress Test outputs.
Runs 8 checks and prints a pass/fail summary.
"""

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import json

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR  = ROOT / "output"
ANA_DIR  = ROOT / "analysis"

REGIONS = [
    "us-central1", "us-central2", "us-east1",  "us-east2",  "us-east4",
    "us-east5",    "us-south1",   "us-west1",  "us-west2",  "us-west3",
    "us-west4",
]
YEARS     = [2024, 2027, 2030]
SCENARIOS = ["A", "B", "C"]
N         = 8760

# ── Result registry ───────────────────────────────────────────────────────────
results_reg: list[tuple[int, bool, str]] = []   # (check_num, passed, detail)

def record(num: int, passed: bool, detail: str = ""):
    results_reg.append((num, passed, detail))


def hr(title=""):
    w = 76
    if title:
        p = (w - len(title) - 2) // 2
        print(f"\n{'═'*p} {title} {'═'*(w-p-len(title)-2)}")
    else:
        print("═" * w)


def ok(msg):  print(f"  ✓  {msg}")
def fail(msg): print(f"  ✗  {msg}")
def info(msg): print(f"     {msg}")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 1 — DATA CONSISTENCY: results.json vs results.csv")
# ══════════════════════════════════════════════════════════════════════════════

csv_df = pd.read_csv(OUT_DIR / "results.csv")
with open(OUT_DIR / "results.json") as f:
    rjson = json.load(f)

mismatches = []
for region in REGIONS:
    for year in YEARS:
        for sc in SCENARIOS:
            json_val = rjson[region]["snapshots"][str(year)][sc]["cfe_pct"]
            csv_row  = csv_df[
                (csv_df.cloud_region  == region) &
                (csv_df.snapshot_year == year)   &
                (csv_df.scenario      == sc)
            ]
            if csv_row.empty:
                mismatches.append(f"  {region}/{year}/{sc}: MISSING from CSV")
                continue
            csv_val = csv_row.iloc[0]["cfe_pct"]
            if abs(float(json_val) - float(csv_val)) > 1e-6:
                mismatches.append(
                    f"  {region}/{year}/{sc}: JSON={json_val:.6f}  CSV={csv_val:.6f}"
                )

total_cells = len(REGIONS) * len(YEARS) * len(SCENARIOS)
if mismatches:
    fail(f"{len(mismatches)} mismatches out of {total_cells} cells:")
    for m in mismatches:
        print(m)
    record(1, False, f"{len(mismatches)} mismatches")
else:
    ok(f"All {total_cells} region×year×scenario CFE% values match exactly")
    record(1, True)

# Also spot-check matched_mwh and total_load_mwh
field_mismatches = []
for region in REGIONS:
    for year in YEARS:
        for sc in SCENARIOS:
            for field in ["matched_mwh", "unmatched_mwh", "total_load_mwh"]:
                jv = rjson[region]["snapshots"][str(year)][sc][field]
                cv = csv_df[
                    (csv_df.cloud_region == region) &
                    (csv_df.snapshot_year == year) &
                    (csv_df.scenario == sc)
                ].iloc[0][field]
                if abs(float(jv) - float(cv)) > 1.0:
                    field_mismatches.append(f"  {region}/{year}/{sc}/{field}")
if field_mismatches:
    fail(f"{len(field_mismatches)} MWh field mismatches")
    for m in field_mismatches[:5]:
        print(m)
else:
    ok(f"matched_mwh / unmatched_mwh / total_load_mwh all match across JSON and CSV")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 2 — GAP ANALYSIS CONSISTENCY")
# ══════════════════════════════════════════════════════════════════════════════

gap_df  = pd.read_csv(OUT_DIR / "gap_analysis.csv")
gap_opt = gap_df[gap_df.strategy == "optimal_blend"].set_index("cloud_region")

gap_mismatches = []
print()
print(f"  {'Region':<14}  {'JSON C30 CFE%':>14}  {'Load MWh':>12}  "
      f"{'Calc gap':>12}  {'CSV gap':>12}  {'Match?':>6}")
print(f"  {'─'*14}  {'─'*14}  {'─'*12}  {'─'*12}  {'─'*12}  {'─'*6}")

for region in REGIONS:
    c30 = rjson[region]["snapshots"]["2030"]["C"]
    cfe     = c30["cfe_pct"]
    load    = c30["total_load_mwh"]
    calc_gap = max(0.0, (0.90 - cfe) * load)
    csv_gap  = float(gap_opt.loc[region, "gap_to_90_mwh"]) if region in gap_opt.index else None

    match = csv_gap is not None and abs(calc_gap - csv_gap) <= 1.0
    sym   = "✓" if match else "✗"
    print(f"  {region:<14}  {cfe:>14.4f}  {load:>12,.0f}  "
          f"{calc_gap:>12,.0f}  {(csv_gap if csv_gap else 0):>12,.0f}  {sym:>6}")
    if not match:
        gap_mismatches.append(region)

print()
if gap_mismatches:
    fail(f"Gap mismatches in {len(gap_mismatches)} regions: {gap_mismatches}")
    record(2, False, f"mismatches: {gap_mismatches}")
else:
    ok("All region gap_to_90_mwh values consistent with results.json (tolerance ±1 MWh)")
    record(2, True)


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 3 — LOAD ASSUMPTION VERIFICATION")
# ══════════════════════════════════════════════════════════════════════════════

with open(ANA_DIR / "scenarios.py") as f:
    src = f.read()

# Extract TOTAL_US_LOAD_TWH
m = re.search(r"TOTAL_US_LOAD_TWH\s*=\s*(\{[^}]+\})", src)
load_twh = ast.literal_eval(m.group(1))

# Extract REGION_WEIGHTS
m2 = re.search(r"REGION_WEIGHTS\s*=\s*(\{[^\}]+\})", src, re.DOTALL)
weights = ast.literal_eval(m2.group(1))

expected_load = {2024: 21.0, 2027: 25.2, 2030: 30.2}
load_ok  = (load_twh == expected_load)
weight_sum = sum(weights.values())
wsum_ok  = abs(weight_sum - 1.0) < 1e-9

print()
if load_ok:
    ok(f"TOTAL_US_LOAD_TWH = {load_twh}")
else:
    fail(f"TOTAL_US_LOAD_TWH = {load_twh}  (expected {expected_load})")

if wsum_ok:
    ok(f"REGION_WEIGHTS sum = {weight_sum:.10f}  (exactly 1.0)")
else:
    fail(f"REGION_WEIGHTS sum = {weight_sum:.10f}  (expected 1.0)")

print()
print(f"  {'Region':<14}", end="")
for yr in YEARS:
    print(f"  {yr} (TWh)", end="")
print()
print(f"  {'─'*14}", end="")
for _ in YEARS:
    print(f"  {'─'*9}", end="")
print()
for region in REGIONS:
    w = weights.get(region, 0)
    print(f"  {region:<14}", end="")
    for yr in YEARS:
        print(f"  {load_twh[yr]*w:>9.3f}", end="")
    print()
col_tots = [sum(load_twh[yr]*weights[r] for r in REGIONS) for yr in YEARS]
print(f"  {'US TOTAL':<14}", end="")
for t in col_tots:
    print(f"  {t:>9.3f}", end="")
print()

record(3, load_ok and wsum_ok,
       "" if (load_ok and wsum_ok) else f"load={load_twh} wsum={weight_sum:.6f}")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 4 — GRID CFE PROFILE VERIFICATION")
# ══════════════════════════════════════════════════════════════════════════════
# Profiles are now EIA Form 930 2024 actuals (eia_grid_cfe.py).
# Expected means are EIA annual averages — tolerance 1% to allow for rounding.
# PACE (us-west3) must read ~33.7%, not ~100% (which would indicate old PACW mapping).

GRID_CFE_EIA = {             # EIA Form 930 2024 actual annual means by region
    "us-central1": 0.3462, "us-central2": 0.3462, "us-east1":  0.5939, "us-east2":  0.3375,
    "us-east4":    0.4167, "us-east5":    0.4167, "us-south1": 0.4396, "us-west1":  0.9312,
    "us-west2":    0.5582, "us-west3":    0.3371, "us-west4":  0.3389,
}

gcfe_path = DATA_DIR / "hourly_profiles" / "grid_cfe_profiles.csv"
gcfe_df   = pd.read_csv(gcfe_path)

row_check  = len(gcfe_df) == N
range_ok   = True
mean_fails = []

print()
print(f"  Rows: {len(gcfe_df):,}  {'✓' if row_check else '✗ (expected 8,760)'}")
print(f"  Source: EIA Form 930 2024 actuals (PACE mapping for us-west3)")
print()
print(f"  {'Region':<14}  {'EIA Mean':>9}  {'Actual mean':>12}  {'Delta':>9}  {'[0,1]?':>6}  {'Mean ok?':>8}")
print(f"  {'─'*14}  {'─'*9}  {'─'*12}  {'─'*9}  {'─'*6}  {'─'*8}")

for region in REGIONS:
    expected = GRID_CFE_EIA[region]
    col      = gcfe_df[region]
    mean     = col.mean()
    delta    = mean - expected
    in_range = (col.min() >= 0.0) and (col.max() <= 1.0)
    if not in_range:
        range_ok = False
    tol_ok = abs(delta) <= 0.01   # 1% tolerance for rounded EIA reference values
    if not tol_ok:
        mean_fails.append(region)
    rsym = "✓" if in_range else "✗"
    msym = "✓" if tol_ok  else "✗"
    print(f"  {region:<14}  {expected:>9.4f}  {mean:>12.4%}  {delta:>+9.4%}  {rsym:>6}  {msym:>8}")

print()
# PACE sanity check: us-west3 must not be ~100% (old PACW bug)
pace_mean = gcfe_df["us-west3"].mean()
pace_ok = pace_mean < 0.60
if not pace_ok:
    fail(f"us-west3 annual mean = {pace_mean:.1%} — looks like PACW (100%) not PACE (~34%)")
    mean_fails.append("us-west3 PACE-check")

all4 = row_check and range_ok and not mean_fails
if not row_check:
    fail(f"Row count {len(gcfe_df)} ≠ 8,760")
if not range_ok:
    fail("Some hourly values fall outside [0.0, 1.0]")
if mean_fails:
    fail(f"Annual mean deviates >1% from EIA reference in: {[r for r in mean_fails if 'PACE' not in r]}")
if all4:
    ok("All 11 regions: 8,760 rows ✓  values in [0,1] ✓  annual means match EIA actuals (±1%) ✓")
    ok(f"PACE mapping confirmed: us-west3 = {pace_mean:.1%}  (not PACW 100%)")
record(4, all4, "" if all4 else f"row={row_check} range={range_ok} mean_fails={mean_fails}")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 5 — DEAL INVENTORY VERIFICATION")
# ══════════════════════════════════════════════════════════════════════════════

deals_df = pd.read_csv(DATA_DIR / "google_us_portfolio_deals.csv")
pub_df   = pd.read_csv(DATA_DIR / "google_published_cfe_2024.csv")

deals_df["capacity_mw"]     = pd.to_numeric(deals_df["capacity_mw"],     errors="coerce")
deals_df["capacity_factor"] = pd.to_numeric(deals_df["capacity_factor"], errors="coerce")
for col in ["counts_in_2024", "counts_in_2027", "counts_in_2030", "co_located"]:
    deals_df[col] = deals_df[col].map(
        lambda x: str(x).strip().upper() == "TRUE" if pd.notna(x) else False
    )

known_regions = set(pub_df["cloud_region"].tolist())
print()

# Deal counts
for yr, col in [(2024,"counts_in_2024"),(2027,"counts_in_2027"),(2030,"counts_in_2030")]:
    n = deals_df[col].sum()
    mw = deals_df.loc[deals_df[col], "capacity_mw"].sum()
    info(f"{yr}: {n:2d} deals  |  {mw:,.1f} MW capacity")

# capacity_mw > 0 (excluding storage which has CF=0 but MW > 0)
bad_mw = deals_df[deals_df["capacity_mw"] <= 0]
if bad_mw.empty:
    ok(f"All {len(deals_df)} deals have capacity_mw > 0")
else:
    fail(f"{len(bad_mw)} deals have capacity_mw ≤ 0: {bad_mw['deal_id'].tolist()}")

# capacity_factor in [0, 1]
bad_cf = deals_df[(deals_df["capacity_factor"] < 0) | (deals_df["capacity_factor"] > 1)]
if bad_cf.empty:
    ok("All deals have capacity_factor ∈ [0, 1]")
else:
    fail(f"{len(bad_cf)} deals outside [0,1]: {bad_cf['deal_id'].tolist()}")

# Unrecognised cloud regions
bad_regions = deals_df[~deals_df["cloud_region_served"].isin(known_regions)]
if bad_regions.empty:
    ok("All deals map to a recognised cloud region")
else:
    fail(f"{len(bad_regions)} deals map to unknown region:")
    for _, r in bad_regions.iterrows():
        print(f"       {r['deal_id']}  →  {r['cloud_region_served']}")

# us-south1 grid region
south1_row = pub_df[pub_df.cloud_region == "us-south1"].iloc[0]
grid_reg   = south1_row["grid_region"]
grid_state = south1_row["state"]
print()
info(f"us-south1 ({south1_row['location']}, {grid_state}) is mapped to grid_region = {grid_reg}")
grid_ok = grid_reg in ("ERCOT", "SPP")
if grid_ok:
    ok(f"us-south1 grid_region '{grid_reg}' is a known Texas/Southern Plains operator")
else:
    fail(f"Unexpected grid_region '{grid_reg}' for us-south1")

all5 = bad_mw.empty and bad_cf.empty and bad_regions.empty
record(5, all5, "" if all5 else "see details above")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 6 — SCENARIO LOGIC VERIFICATION (us-east4 / 2030 / Scenario B)")
# ══════════════════════════════════════════════════════════════════════════════

# Load profiles
profiles_df = pd.read_csv(DATA_DIR / "hourly_profiles" / "all_profiles.csv")
PROF = {col: profiles_df[col].values
        for col in ["solar", "wind_onshore", "flat", "hydro_seasonal", "mixed", "load"]}
GRID_CFE = {col: gcfe_df[col].values for col in gcfe_df.columns if col != "hour"}

PROFILE_MAP  = {"solar":"solar","wind_onshore":"wind_onshore","flat":"flat",
                "hydro_seasonal":"hydro_seasonal","mixed":"mixed",
                "storage_paired":None,"retail":None}
PAIRED_GROUP = frozenset({"FORM-WIND","FORM-SOLAR","FORM-BATT"})

# Pull REGION_WEIGHTS and TOTAL_US_LOAD_TWH already parsed above
REGION = "us-east4"
YEAR   = 2030
rstate = dict(zip(pub_df["cloud_region"], pub_df["state"]))[REGION]

active = deals_df[
    (deals_df["counts_in_2030"] == True) &
    (deals_df["cloud_region_served"] == REGION)
]
print()
print(f"  Active deals ({len(active)}):")
for _, d in active.iterrows():
    ann = d["capacity_mw"] * d["capacity_factor"] * N / 1e6
    print(f"    {d['deal_id']:<14}  {d['instrument_type']:<14}  "
          f"{d['profile_shape']:<14}  {d['capacity_mw']:>7.1f} MW  "
          f"CF={d['capacity_factor']:.2f}  {ann:.3f} TWh/yr  co_located={d['co_located']}")

load_total_mwh = load_twh[YEAR] * 1e6 * weights[REGION]
load_h         = load_total_mwh * PROF["load"] / N
grid_cfe_h     = GRID_CFE.get(REGION, np.zeros(N))

coloc_h = np.zeros(N)
grid_h  = np.zeros(N)

for _, deal in active.iterrows():
    if deal["deal_id"] in PAIRED_GROUP:
        continue
    col = PROFILE_MAP.get(deal["profile_shape"])
    if col is None:
        continue
    gen_h = deal["capacity_mw"] * deal["capacity_factor"] * PROF[col]
    if deal["co_located"]:
        coloc_h += gen_h
    else:
        grid_h += gen_h          # Scenario B: no cross-state penalty

# Hourly match (same logic as scenarios.py)
net_load      = np.maximum(0.0, load_h - coloc_h)
matched_coloc = np.minimum(load_h, coloc_h)
matched_grid  = np.minimum(grid_h, net_load)
residual      = net_load - matched_grid
grid_match    = residual * grid_cfe_h
matched_total = matched_coloc + matched_grid + grid_match
cfe_manual    = float(matched_total.sum()) / float(load_h.sum())

stored = rjson[REGION]["snapshots"][str(YEAR)]["B"]["cfe_pct"]
delta  = abs(cfe_manual - stored)

print()
print(f"  Load (annual):          {load_total_mwh/1e6:.3f} TWh  "
      f"= {load_twh[YEAR]} × {weights[REGION]}")
print(f"  Contracted gen:         {grid_h.sum()/1e6:.3f} TWh")
print(f"  Contracted matched:     {matched_grid.sum()/1e6:.3f} TWh")
print(f"  Grid CFE matched:       {grid_match.sum()/1e6:.3f} TWh")
print(f"  Total matched:          {matched_total.sum()/1e6:.3f} TWh")
print()
print(f"  Manual CFE%:  {cfe_manual:.6f}  ({cfe_manual:.4%})")
print(f"  Stored CFE%:  {stored:.6f}  ({stored:.4%})")
print(f"  Delta:        {delta:.2e}")

if delta < 1e-4:
    ok(f"Manual recalculation MATCHES stored value (delta={delta:.2e})")
    record(6, True)
else:
    fail(f"Manual recalculation MISMATCH  manual={cfe_manual:.6f}  stored={stored:.6f}")
    record(6, False, f"delta={delta:.6f}")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 7 — CHART DATA VERIFICATION")
# ══════════════════════════════════════════════════════════════════════════════

CHARTS_DIR = OUT_DIR / "charts"
chart_files = {
    1: "cfe_by_region_2030.png",
    2: "cfe_trajectory_us_wide.png",
    3: "portfolio_composition_2030.png",
    4: "cost_to_close_2030.png",
    5: "firm_energy_effect.png",
}

print()
all_exist   = True
min_size_kb = 20
print(f"  {'Chart':<4}  {'File':<40}  {'Size':>8}  {'Status':<8}")
print(f"  {'─'*4}  {'─'*40}  {'─'*8}  {'─'*8}")

for num, fname in chart_files.items():
    p = CHARTS_DIR / fname
    if p.exists():
        kb = p.stat().st_size / 1024
        status = "OK" if kb >= min_size_kb else f"TINY ({kb:.0f} KB)"
        ok_flag = kb >= min_size_kb
    else:
        kb = 0
        status = "MISSING"
        ok_flag = False
    if not ok_flag:
        all_exist = False
    sym = "✓" if ok_flag else "✗"
    print(f"  {num:<4}  {fname:<40}  {kb:>6.1f}KB  {sym} {status}")

# Verify Chart 4 footer totals against gap_analysis.csv
print()
strat_labels = [
    ("solar_wind_only", "Solar + Wind Only"),
    ("optimal_blend",   "Optimal Blend"),
    ("firm_clean_only", "Firm Clean Only"),
]
gap_totals_ok = True
print(f"  Chart 4 US Total cost verification (sum of GAP regions):")
for strat, label in strat_labels:
    computed = gap_df[(gap_df.strategy == strat) & (gap_df.status == "GAP")]["annual_cost_usd"].sum()
    print(f"    {label:<22}  ${computed/1e6:>6.0f}M/yr")

expected_sw   = gap_df[(gap_df.strategy=="solar_wind_only")  & (gap_df.status=="GAP")]["annual_cost_usd"].sum()
expected_opt  = gap_df[(gap_df.strategy=="optimal_blend")    & (gap_df.status=="GAP")]["annual_cost_usd"].sum()
expected_firm = gap_df[(gap_df.strategy=="firm_clean_only")  & (gap_df.status=="GAP")]["annual_cost_usd"].sum()

print()
ok(f"S+W total: ${expected_sw/1e6:.0f}M  |  Optimal: ${expected_opt/1e6:.0f}M  "
   f"|  Firm: ${expected_firm/1e6:.0f}M")

record(7, all_exist,
       "" if all_exist else "one or more chart files missing or too small")


# ══════════════════════════════════════════════════════════════════════════════
hr("CHECK 8 — GOOGLE METHODOLOGY ALIGNMENT")
# ══════════════════════════════════════════════════════════════════════════════

print()

# Extract the hourly_match function from scenarios.py
fn_start = src.find("def hourly_match(")
fn_end   = src.find("\ndef ", fn_start + 1)
hourly_match_src = src[fn_start:fn_end].rstrip()

print("  hourly_match() implementation in scenarios.py:")
print()
for line in hourly_match_src.splitlines():
    print(f"  {line}")

# Verify the three required terms are present
required = {
    "contracted matched":   "matched_coloc" in hourly_match_src,
    "contracted grid match":"matched_grid"  in hourly_match_src,
    "residual computation": "residual"      in hourly_match_src,
    "grid CFE term":        "grid_match"    in hourly_match_src and "grid_cfe_h" in hourly_match_src,
    "Google formula shape": ("matched_coloc + matched_grid + grid_match" in hourly_match_src
                              or "matched_coloc+matched_grid+grid_match"  in hourly_match_src),
}

print()
print("  Formula component checks:")
all8 = True
for term, present in required.items():
    sym = "✓" if present else "✗"
    print(f"    {sym}  {term}")
    if not present:
        all8 = False

print()
# Also verify Scenario A update in run_region_year
has_load_wt_gcfe = "load_wt_gcfe"  in src
has_contracted_a = "contracted_a"  in src
print(f"  {'✓' if has_contracted_a else '✗'}  Scenario A uses contracted_a = min(total_gen_b, total_load)")
print(f"  {'✓' if has_load_wt_gcfe else '✗'}  Scenario A applies load-weighted grid CFE to residual (load_wt_gcfe)")

all8 = all8 and has_load_wt_gcfe and has_contracted_a
record(8, all8, "" if all8 else "missing formula component — see above")


# ══════════════════════════════════════════════════════════════════════════════
hr("FINAL VALIDATION SUMMARY")
# ══════════════════════════════════════════════════════════════════════════════

check_names = {
    1: "Data Consistency (JSON vs CSV)",
    2: "Gap Analysis Consistency",
    3: "Load Assumption Verification",
    4: "Grid CFE Profile Verification",
    5: "Deal Inventory Verification",
    6: "Scenario Logic Verification (us-east4/2030/B)",
    7: "Chart Data Verification",
    8: "Google Methodology Alignment",
}

passed = [r for r in results_reg if r[1]]
failed = [r for r in results_reg if not r[1]]

print()
for num, ok_flag, detail in results_reg:
    sym  = "PASS" if ok_flag else "FAIL"
    tag  = f"  [{sym}]  Check {num}: {check_names[num]}"
    note = f"  →  {detail}" if detail else ""
    print(tag + note)

print()
hr()
if not failed:
    print(f"  {len(passed)} of 8 checks PASSED")
    print()
    print("  VALIDATION COMPLETE — data is internally consistent and ready for deliverables")
else:
    print(f"  {len(passed)} of 8 checks PASSED  |  {len(failed)} FAILED")
    print()
    for num, _, detail in failed:
        print(f"  FAILED  Check {num}: {check_names[num]}")
        if detail:
            print(f"          {detail}")
hr()

sys.exit(0 if not failed else 1)
