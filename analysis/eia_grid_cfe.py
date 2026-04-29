#!/usr/bin/env python3
"""
eia_grid_cfe.py
Replace synthetic Grid CFE% profiles with real EIA Form 930 hourly data (2024).

Schema note: Jan–Jun and Jul–Dec files have different column layouts.
  Jan–Jun: Hydropower and Pumped Storage (combined), Solar, Wind
  Jul–Dec: Hydropower Excl. Pumped + Pumped Storage (split), Solar w/wo battery,
           Wind w/wo battery, Geothermal (explicit), Battery/Other/Unknown Storage

Both schemas are normalised to the same CFE formula before concatenation.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR  = ROOT / "output"

JAN_JUN = DATA_DIR / "eia_930" / "EIA930_BALANCE_2024_Jan_Jun.csv"
JUL_DEC = DATA_DIR / "eia_930" / "EIA930_BALANCE_2024_Jul_Dec.csv"

TARGET_BAS = ["PJM", "ERCO", "MISO", "DUK", "SOCO", "BPAT", "CISO", "PACE", "NEVP"]

BA_TO_REGIONS = {
    "PJM":  ["us-east4",   "us-east5"],
    "ERCO": ["us-south1"],
    "MISO": ["us-central1","us-central2"],
    "DUK":  ["us-east1"],
    "SOCO": ["us-east2"],
    "BPAT": ["us-west1"],
    "CISO": ["us-west2"],
    "PACE": ["us-west3"],
    "NEVP": ["us-west4"],
}
REGIONS = [
    "us-central1","us-central2","us-east1","us-east2","us-east4",
    "us-east5","us-south1","us-west1","us-west2","us-west3","us-west4",
]
GRID_CFE_ESTIMATED = {     # synthetic values used in grid_cfe_update.py (for comparison)
    "us-central1": 0.30, "us-central2": 0.30, "us-east1":  0.55,
    "us-east2":    0.35, "us-east4":    0.38, "us-east5":  0.38,
    "us-south1":   0.42, "us-west1":    0.85, "us-west2":  0.55,
    "us-west3":    0.15, "us-west4":    0.25,
}
N = 8760


def hr(t=""):
    w = 76
    if t:
        p = (w - len(t) - 2) // 2
        print(f"\n{'═'*p} {t} {'═'*(w-p-len(t)-2)}")
    else:
        print("═" * w)


# ══════════════════════════════════════════════════════════════════════════════
hr("1. LOADING EIA 930 DATA")
# ══════════════════════════════════════════════════════════════════════════════

def process_file(path: Path) -> pd.DataFrame:
    """
    Load one EIA 930 file, filter to target BAs, and compute per-row:
        carbon_free_mw  — MW from carbon-free sources (clipped to 0)
        total_gen_mw    — MW total net generation (clipped to 0)
        cfe_pct         — carbon_free_mw / total_gen_mw  [0, 1]

    Handles the Jan–Jun and Jul–Dec schema differences transparently.
    """
    print(f"  Loading {path.name} ...", end=" ", flush=True)
    raw = pd.read_csv(path, low_memory=False)
    df  = raw[raw["Balancing Authority"].isin(TARGET_BAS)].copy()
    print(f"{len(raw):,} total rows → {len(df):,} target BA rows")

    # ── Schema detection ──────────────────────────────────────────────────────
    is_jul_dec = "Net Generation (MW) from Hydropower Excluding Pumped Storage" in df.columns

    def col(name):
        return df[name].fillna(0.0).clip(lower=0.0) if name in df.columns else pd.Series(0.0, index=df.index)

    if not is_jul_dec:
        # ── Jan–Jun schema ────────────────────────────────────────────────────
        # Carbon-free: Nuclear, Hydro+Pumped (clipped), Solar, Wind, Other
        # (Other Fuel Sources = geothermal + biomass + other renewables)
        nuke        = col("Net Generation (MW) from Nuclear")
        hydro       = col("Net Generation (MW) from Hydropower and Pumped Storage")
        solar       = col("Net Generation (MW) from Solar")
        wind        = col("Net Generation (MW) from Wind")
        other_clean = col("Net Generation (MW) from Other Fuel Sources")

        coal  = col("Net Generation (MW) from Coal")
        gas   = col("Net Generation (MW) from Natural Gas")
        petro = col("Net Generation (MW) from All Petroleum Products")
        unkn  = col("Net Generation (MW) from Unknown Fuel Sources")

        carbon_free = nuke + hydro + solar + wind + other_clean
        total_gen   = carbon_free + coal + gas + petro + unkn

    else:
        # ── Jul–Dec schema ────────────────────────────────────────────────────
        # Hydropower is split: Hydro excl. pumped (always ≥0) + Pumped Storage (can be –ve → clip 0)
        # Solar / Wind are split by battery integration: sum both variants
        # Geothermal is now an explicit column (was folded into Other Fuel Sources in Jan–Jun)
        # Battery / Other / Unknown Energy Storage excluded from CFE (source unknown)
        hydro_excl = col("Net Generation (MW) from Hydropower Excluding Pumped Storage")
        pumped     = col("Net Generation (MW) from Pumped Storage")          # clip handles negatives
        solar      = (col("Net Generation (MW) from Solar without Integrated Battery Storage") +
                      col("Net Generation (MW) from Solar with Integrated Battery Storage"))
        wind       = (col("Net Generation (MW) from Wind without Integrated Battery Storage") +
                      col("Net Generation (MW) from Wind with Integrated Battery Storage"))
        geo        = col("Net Generation (MW) from Geothermal")
        other_fuel = col("Net Generation (MW) from Other Fuel Sources")
        nuke       = col("Net Generation (MW) from Nuclear")

        coal   = col("Net Generation (MW) from Coal")
        gas    = col("Net Generation (MW) from Natural Gas")
        petro  = col("Net Generation (MW) from All Petroleum Products")
        unkn   = col("Net Generation (MW) from Unknown Fuel Sources")
        batt   = col("Net Generation (MW) from Battery Storage")
        oth_st = col("Net Generation (MW) from Other Energy Storage")
        unk_st = col("Net Generation (MW) from Unknown Energy Storage")

        carbon_free = nuke + hydro_excl + pumped + solar + wind + geo + other_fuel
        total_gen   = carbon_free + coal + gas + petro + unkn + batt + oth_st + unk_st

    df["carbon_free_mw"] = carbon_free.values
    df["total_gen_mw"]   = total_gen.values
    df["cfe_pct"]        = np.clip(
        np.where(total_gen > 0, carbon_free / total_gen, 0.0),
        0.0, 1.0
    )
    return df[["Balancing Authority", "Data Date", "Hour Number",
               "carbon_free_mw", "total_gen_mw", "cfe_pct"]]


df_h1 = process_file(JAN_JUN)
df_h2 = process_file(JUL_DEC)

raw_all = pd.concat([df_h1, df_h2], ignore_index=True)
print(f"\n  Combined: {len(raw_all):,} rows across {raw_all['Balancing Authority'].nunique()} BAs")


# ══════════════════════════════════════════════════════════════════════════════
hr("2. ALIGNING TO 8,760-HOUR YEAR  (drop Feb 29, sort, index)")
# ══════════════════════════════════════════════════════════════════════════════

raw_all["date_parsed"] = pd.to_datetime(raw_all["Data Date"], format="%m/%d/%Y")

# Drop Feb 29 (leap day — not in our 8,760-hour profile structure)
is_feb29 = (raw_all["date_parsed"].dt.month == 2) & (raw_all["date_parsed"].dt.day == 29)
df_noleap = raw_all[~is_feb29].copy()
print(f"\n  Dropped {is_feb29.sum()} Feb-29 rows → {len(df_noleap):,} remaining")

# Build per-BA hourly arrays
ba_cfe: dict[str, np.ndarray] = {}
ba_annual: dict[str, dict] = {}

print()
print(f"  {'BA':<6}  {'Rows':>6}  {'Annual CFE%':>12}  {'Min':>6}  {'Max':>6}  {'Daytime':>8}  {'Night':>8}")
print(f"  {'─'*6}  {'─'*6}  {'─'*12}  {'─'*6}  {'─'*6}  {'─'*8}  {'─'*8}")

for ba in TARGET_BAS:
    sub = (df_noleap[df_noleap["Balancing Authority"] == ba]
           .sort_values(["date_parsed", "Hour Number"])
           .reset_index(drop=True))

    if len(sub) != N:
        print(f"  WARNING: {ba} has {len(sub)} rows after Feb-29 removal (expected {N})")
        if len(sub) < N:
            # Forward-fill any DST gap by repeating the prior row's value
            sub = sub.reindex(range(N), method="ffill")
        else:
            sub = sub.iloc[:N]

    cfe_arr = sub["cfe_pct"].values.astype(float)
    ba_cfe[ba] = cfe_arr

    # Month index for seasonal stats (use same _cdim logic as hourly_profiles.py)
    _dim  = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    _cdim = np.concatenate([[0], np.cumsum(_dim)])
    hour_arr     = np.arange(N)
    doy          = hour_arr // 24 + 1
    month_arr    = np.searchsorted(_cdim, doy, side="left")
    hod          = hour_arr % 24                  # 0-indexed hour-of-day
    # EIA Hour Number is 1-indexed ending-hour; daytime = ending hours 10-17 (≈ 9 AM – 5 PM local)
    # Map to 0-indexed: hour_of_day 9-16
    day_mask  = (hod >= 9) & (hod < 17)
    night_mask= ~day_mask

    ann_mean  = cfe_arr.mean()
    day_mean  = cfe_arr[day_mask].mean()
    ngt_mean  = cfe_arr[night_mask].mean()
    month_avg = [cfe_arr[month_arr == m].mean() for m in range(1, 13)]
    hi_month  = int(np.argmax(month_avg)) + 1
    lo_month  = int(np.argmin(month_avg)) + 1

    ba_annual[ba] = {
        "mean": ann_mean, "min": cfe_arr.min(), "max": cfe_arr.max(),
        "std":  cfe_arr.std(), "day": day_mean, "night": ngt_mean,
        "hi_month": hi_month, "lo_month": lo_month,
    }

    print(f"  {ba:<6}  {len(sub):>6,}  {ann_mean:>12.4%}  "
          f"{cfe_arr.min():>6.3f}  {cfe_arr.max():>6.3f}  "
          f"{day_mean:>8.4%}  {ngt_mean:>8.4%}")


# ══════════════════════════════════════════════════════════════════════════════
hr("3. BUILDING REGIONAL PROFILES")
# ══════════════════════════════════════════════════════════════════════════════

# Duplicate BA arrays for regions that share a BA (PJM→east4+east5, MISO→central1+central2)
region_to_ba = {r: ba for ba, regions in BA_TO_REGIONS.items() for r in regions}

out_data = {"hour": np.arange(N)}
for region in REGIONS:
    ba = region_to_ba[region]
    out_data[region] = np.round(ba_cfe[ba], 6)

gcfe_df   = pd.DataFrame(out_data)
gcfe_path = DATA_DIR / "hourly_profiles" / "grid_cfe_profiles.csv"
gcfe_df.to_csv(gcfe_path, index=False)

print(f"\n  Saved → Data/hourly_profiles/grid_cfe_profiles.csv")
print(f"  Shape : {gcfe_df.shape[0]:,} rows × {gcfe_df.shape[1]} columns")


# ══════════════════════════════════════════════════════════════════════════════
hr("4. COMPARISON: ESTIMATED vs ACTUAL ANNUAL GRID CFE%")
# ══════════════════════════════════════════════════════════════════════════════

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

print()
print(f"  {'Region':<14}  {'BA':<6}  {'Estimated':>10}  {'EIA Actual':>10}  "
      f"{'Delta':>8}  {'Hi Month':>10}  {'Lo Month':>10}")
print(f"  {'─'*14}  {'─'*6}  {'─'*10}  {'─'*10}  {'─'*8}  {'─'*10}  {'─'*10}")

for region in REGIONS:
    ba       = region_to_ba[region]
    est      = GRID_CFE_ESTIMATED[region]
    actual   = ba_annual[ba]["mean"]
    delta    = actual - est
    hi_m     = MONTH_NAMES[ba_annual[ba]["hi_month"] - 1]
    lo_m     = MONTH_NAMES[ba_annual[ba]["lo_month"] - 1]
    flag     = "  ← LARGE DIFF" if abs(delta) > 0.10 else ""
    print(f"  {region:<14}  {ba:<6}  {est:>10.2%}  {actual:>10.4%}  "
          f"{delta:>+8.4%}  {hi_m:>10}  {lo_m:>10}{flag}")


# ══════════════════════════════════════════════════════════════════════════════
hr("5. SUMMARY STATISTICS BY REGION")
# ══════════════════════════════════════════════════════════════════════════════

print()
print(f"  {'Region':<14}  {'BA':<6}  {'Mean':>7}  {'Min':>6}  {'Max':>6}  "
      f"{'StdDev':>7}  {'Daytime':>8}  {'Nighttime':>10}  {'Hi Mth':>7}  {'Lo Mth':>7}")
print(f"  {'─'*14}  {'─'*6}  {'─'*7}  {'─'*6}  {'─'*6}  "
      f"{'─'*7}  {'─'*8}  {'─'*10}  {'─'*7}  {'─'*7}")

for region in REGIONS:
    ba  = region_to_ba[region]
    s   = ba_annual[ba]
    print(f"  {region:<14}  {ba:<6}  {s['mean']:>7.4f}  {s['min']:>6.4f}  "
          f"{s['max']:>6.4f}  {s['std']:>7.4f}  {s['day']:>8.4f}  {s['night']:>10.4f}  "
          f"{MONTH_NAMES[s['hi_month']-1]:>7}  {MONTH_NAMES[s['lo_month']-1]:>7}")


# ══════════════════════════════════════════════════════════════════════════════
hr("6. SNAPSHOTTING BEFORE VALUES")
# ══════════════════════════════════════════════════════════════════════════════

results_path = OUT_DIR / "results.json"
before: dict = {}

if results_path.exists():
    with open(results_path) as f:
        old = json.load(f)

    REGION_WEIGHTS = {
        "us-central1": 0.12, "us-central2": 0.05, "us-east1": 0.08, "us-east2": 0.08,
        "us-east4":    0.18, "us-east5":    0.08, "us-south1": 0.15, "us-west1": 0.10,
        "us-west2":    0.05, "us-west3":    0.03, "us-west4":  0.08,
    }

    for r in REGIONS:
        snaps = old.get(r, {}).get("snapshots", {})
        ga    = old.get(r, {}).get("gap_analysis", {})
        before[r] = {
            "B_2027":   snaps.get("2027", {}).get("B", {}).get("cfe_pct",       0.0),
            "C_2030":   snaps.get("2030", {}).get("C", {}).get("cfe_pct",       0.0),
            "gap_mwh":  ga.get("gap_to_90_mwh", 0),
            "opt_cost": ga.get("strategies", {}).get("optimal_blend", {})
                           .get("annual_cost_usd", 0),
        }

    us_b27_bef    = sum(before[r]["B_2027"]  * REGION_WEIGHTS[r] for r in REGIONS)
    us_c30_bef    = sum(before[r]["C_2030"]  * REGION_WEIGHTS[r] for r in REGIONS)
    total_gap_bef = sum(before[r]["gap_mwh"] for r in REGIONS)
    total_cost_bef= sum(before[r]["opt_cost"]for r in REGIONS)

    print(f"\n  Captured BEFORE snapshot  (synthetic grid CFE profiles)")
    print(f"  US-wide B_2027:   {us_b27_bef:.1%}  |  C_2030: {us_c30_bef:.1%}")
    print(f"  Total gap to 90%: {total_gap_bef/1e6:.2f} TWh  "
          f"|  Optimal blend cost: ${total_cost_bef/1e6:.0f}M/yr")
else:
    print("\n  No existing results.json — skipping before snapshot")
    us_b27_bef = us_c30_bef = total_gap_bef = total_cost_bef = None
    REGION_WEIGHTS = {}


# ══════════════════════════════════════════════════════════════════════════════
hr("7. RE-RUNNING scenarios.py  (with EIA Grid CFE profiles)")
# ══════════════════════════════════════════════════════════════════════════════

result = subprocess.run(
    [sys.executable, str(ROOT / "analysis" / "scenarios.py")],
    capture_output=False, text=True,
)
if result.returncode != 0:
    print(f"\n  ERROR: scenarios.py exited with code {result.returncode}")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
hr("8. RE-RUNNING gap_analysis.py  (with updated scenario results)")
# ══════════════════════════════════════════════════════════════════════════════

result = subprocess.run(
    [sys.executable, str(ROOT / "analysis" / "gap_analysis.py")],
    capture_output=False, text=True,
)
if result.returncode != 0:
    print(f"\n  ERROR: gap_analysis.py exited with code {result.returncode}")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
hr("9. BEFORE / AFTER COMPARISON  (synthetic → EIA grid CFE profiles)")
# ══════════════════════════════════════════════════════════════════════════════

with open(results_path) as f:
    new = json.load(f)

gap_df = pd.read_csv(OUT_DIR / "gap_analysis.csv")

after: dict = {}
for r in REGIONS:
    snaps = new.get(r, {}).get("snapshots", {})
    ga    = new.get(r, {}).get("gap_analysis", {})
    after[r] = {
        "B_2027":   snaps.get("2027", {}).get("B", {}).get("cfe_pct",       0.0),
        "C_2030":   snaps.get("2030", {}).get("C", {}).get("cfe_pct",       0.0),
        "gap_mwh":  ga.get("gap_to_90_mwh", 0),
        "opt_cost": ga.get("strategies", {}).get("optimal_blend", {})
                       .get("annual_cost_usd", 0),
    }

us_b27_aft    = sum(after[r]["B_2027"]  * REGION_WEIGHTS.get(r, 0) for r in REGIONS)
us_c30_aft    = sum(after[r]["C_2030"]  * REGION_WEIGHTS.get(r, 0) for r in REGIONS)
total_gap_aft = sum(after[r]["gap_mwh"] for r in REGIONS)
total_cost_aft= sum(after[r]["opt_cost"]for r in REGIONS)

# ── Scenario B 2027 ───────────────────────────────────────────────────────────
print(f"\n  SCENARIO B  2027  (hourly matching + consumed EIA grid CFE)\n")
print(f"  {'Region':<14}  {'BA':<6}  {'EIA CFE%':>9}  {'Before':>8}  {'After':>8}  {'Delta':>8}")
print(f"  {'─'*14}  {'─'*6}  {'─'*9}  {'─'*8}  {'─'*8}  {'─'*8}")
for r in REGIONS:
    ba_  = region_to_ba[r]
    eia  = ba_annual[ba_]["mean"]
    b    = before.get(r, {}).get("B_2027", 0.0)
    a    = after[r]["B_2027"]
    print(f"  {r:<14}  {ba_:<6}  {eia:>9.4%}  {b:>8.1%}  {a:>8.1%}  {a-b:>+8.1%}")

if us_b27_bef is not None:
    print(f"  {'─'*14}  {'─'*6}  {'─'*9}  {'─'*8}  {'─'*8}  {'─'*8}")
    print(f"  {'US-WIDE (wtd)':<14}  {'':6}  {'':>9}  "
          f"{us_b27_bef:>8.1%}  {us_b27_aft:>8.1%}  {us_b27_aft-us_b27_bef:>+8.1%}")

# ── Scenario C 2030 ───────────────────────────────────────────────────────────
print(f"\n\n  SCENARIO C  2030  (hourly + locational + EIA grid CFE)\n")
print(f"  {'Region':<14}  {'BA':<6}  {'EIA CFE%':>9}  {'Before':>8}  {'After':>8}  {'Delta':>8}")
print(f"  {'─'*14}  {'─'*6}  {'─'*9}  {'─'*8}  {'─'*8}  {'─'*8}")
for r in REGIONS:
    ba_  = region_to_ba[r]
    eia  = ba_annual[ba_]["mean"]
    b    = before.get(r, {}).get("C_2030", 0.0)
    a    = after[r]["C_2030"]
    print(f"  {r:<14}  {ba_:<6}  {eia:>9.4%}  {b:>8.1%}  {a:>8.1%}  {a-b:>+8.1%}")

if us_c30_bef is not None:
    print(f"  {'─'*14}  {'─'*6}  {'─'*9}  {'─'*8}  {'─'*8}  {'─'*8}")
    print(f"  {'US-WIDE (wtd)':<14}  {'':6}  {'':>9}  "
          f"{us_c30_bef:>8.1%}  {us_c30_aft:>8.1%}  {us_c30_aft-us_c30_bef:>+8.1%}")

# ── Gap analysis ──────────────────────────────────────────────────────────────
print(f"\n\n  GAP TO 90% CFE  Scenario C 2030  (Optimal Blend procurement)\n")
print(f"  {'Region':<14}  {'C30 After':>10}  {'Gap Before':>12}  "
      f"{'Gap After':>12}  {'Cost After':>11}")
print(f"  {'─'*14}  {'─'*10}  {'─'*12}  {'─'*12}  {'─'*11}")

for r in REGIONS:
    c30  = after[r]["C_2030"]
    gb   = before.get(r, {}).get("gap_mwh",  0)
    ga_  = after[r]["gap_mwh"]
    cost = after[r]["opt_cost"]
    gb_s  = f"{gb/1e6:.2f} TWh"  if gb  > 0 else "—"
    ga_s  = f"{ga_/1e6:.2f} TWh" if ga_ > 0 else "—"
    c_s   = f"${cost/1e6:.0f}M/yr" if cost > 0 else "—"
    print(f"  {r:<14}  {c30:>10.1%}  {gb_s:>12}  {ga_s:>12}  {c_s:>11}")

if total_gap_bef is not None:
    gap_chg  = total_gap_aft - total_gap_bef
    cost_chg = total_cost_aft - total_cost_bef
    print(f"  {'─'*14}  {'─'*10}  {'─'*12}  {'─'*12}  {'─'*11}")
    print(f"  {'TOTAL US':<14}  {'':>10}  {total_gap_bef/1e6:>10.2f} TWh  "
          f"{total_gap_aft/1e6:>10.2f} TWh  ${total_cost_aft/1e6:>7.0f}M/yr")
    sign = "+" if gap_chg >= 0 else ""
    print(f"\n  Gap change:  {sign}{gap_chg/1e6:.2f} TWh  "
          f"({'↑ larger' if gap_chg > 0 else '↓ smaller'} with real grid data)")
    print(f"  Cost change: {'+' if cost_chg>=0 else ''}${cost_chg/1e6:.0f}M/yr")


# ══════════════════════════════════════════════════════════════════════════════
hr("10. METHODOLOGY NOTE")
# ══════════════════════════════════════════════════════════════════════════════

print(f"""
  Grid CFE% profiles are now calculated from EIA Form 930 hourly generation
  data (2024) for each balancing authority. Carbon-free generation includes
  nuclear, hydropower, solar, wind, and other renewable sources. Grid CFE% =
  carbon_free_generation / total_generation for each hour.

  Source: U.S. Energy Information Administration, Form EIA-930, Hourly Electric
  Grid Monitor, 2024 data.  https://www.eia.gov/electricity/gridmonitor/

  BA → Google Cloud Region mapping:
    PJM  → us-east4, us-east5      ERCO → us-south1
    MISO → us-central1, central2   DUK  → us-east1
    SOCO → us-east2                BPAT → us-west1
    CISO → us-west2                PACE → us-west3
    NEVP → us-west4

  DATA PROCESSING NOTES:
  • 2024 is a leap year (8,784 hours). Feb 29 (24 hrs) is dropped to align
    with the 8,760-hour model structure used in all other profiles.
  • DST causes one missing local hour in spring (Mar 10) and one extra hour
    in fall (Nov 3); these cancel so each BA has exactly 8,760 rows.
  • The EIA updated its fuel-type reporting schema mid-year 2024:
    - Jan–Jun: Hydropower and Pumped Storage (combined), Solar, Wind
    - Jul–Dec: Hydro + Pumped Storage (split), Solar/Wind w/wo battery,
               Geothermal (explicit), Battery/Energy Storage (split)
    Both schemas are normalised to the same CFE formula.
  • Negative generation (pumped storage consuming power) is clipped to 0
    in both the numerator and denominator.
  • Missing / empty values treated as 0.
  • "Other Fuel Sources" (geothermal, biomass, other renewables) is included
    in the carbon-free numerator. This is the conservative-inclusive choice —
    it may slightly overstate grid CFE% for BAs with significant biomass.
  • Battery storage (Jul–Dec schema) is excluded from the CFE numerator
    because its charge source is unknown.
""")

hr()
print("  EIA GRID CFE UPDATE COMPLETE")
hr()
