#!/usr/bin/env python3
"""
scenarios.py — CFE stress-test calculation engine.
Scenarios A / B / C  ×  11 US Cloud regions  ×  2024 / 2027 / 2030.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR  = ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

N = 8760  # hours per non-leap year

# ── Constants ──────────────────────────────────────────────────────────────────
YEARS      = [2024, 2027, 2030]
YEAR_FLAGS = {2024: "counts_in_2024", 2027: "counts_in_2027", 2030: "counts_in_2030"}

TOTAL_US_LOAD_TWH = {2024: 21.0, 2027: 25.2, 2030: 30.2}

REGION_WEIGHTS = {
    "us-central1": 0.12,
    "us-central2": 0.05,
    "us-east1":    0.08,
    "us-east2":    0.08,
    "us-east4":    0.18,
    "us-east5":    0.08,
    "us-south1":   0.15,
    "us-west1":    0.10,
    "us-west2":    0.05,
    "us-west3":    0.03,
    "us-west4":    0.08,
}

# profile_shape → column in all_profiles.csv (None = skip generation)
PROFILE_MAP = {
    "solar":          "solar",
    "wind_onshore":   "wind_onshore",
    "flat":           "flat",
    "hydro_seasonal": "hydro_seasonal",
    "mixed":          "mixed",
    "storage_paired": None,
    "retail":         None,
}

# Form Energy iron-air battery is dispatched as a group
PAIRED_GROUP = frozenset({"FORM-WIND", "FORM-SOLAR", "FORM-BATT"})

BATT_SMOOTH_FRAC = 0.15   # fraction of above-mean-gen hours captured by battery
BATT_EFFICIENCY  = 0.70   # round-trip efficiency
C_PENALTY        = 0.95   # Scenario C 5% haircut for cross-state non-co-located deals

BOOL_COLS = ["counts_in_2024", "counts_in_2027", "counts_in_2030", "co_located"]


def hr(t=""):
    w = 76
    if t:
        p = (w - len(t) - 2) // 2
        print(f"\n{'═' * p} {t} {'═' * (w - p - len(t) - 2)}")
    else:
        print("═" * w)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD INPUT DATA
# ══════════════════════════════════════════════════════════════════════════════
hr("1. LOADING DATA")

cfe_df = pd.read_csv(DATA_DIR / "google_published_cfe_2024.csv")

deals_df = pd.read_csv(DATA_DIR / "google_us_portfolio_deals.csv")
deals_df["capacity_mw"]     = pd.to_numeric(deals_df["capacity_mw"],     errors="coerce")
deals_df["capacity_factor"] = pd.to_numeric(deals_df["capacity_factor"], errors="coerce")
for col in BOOL_COLS:
    deals_df[col] = deals_df[col].map(
        lambda x: str(x).strip().upper() == "TRUE" if pd.notna(x) else False
    )

profiles_df = pd.read_csv(DATA_DIR / "hourly_profiles" / "all_profiles.csv")

# Grid CFE% profiles (hourly fractions 0–1, one column per region)
_gcfe_path = DATA_DIR / "hourly_profiles" / "grid_cfe_profiles.csv"
if _gcfe_path.exists():
    _gcfe_df = pd.read_csv(_gcfe_path)
    GRID_CFE = {col: _gcfe_df[col].values for col in _gcfe_df.columns if col != "hour"}
else:
    GRID_CFE = {}
    print("  WARNING: grid_cfe_profiles.csv not found — grid CFE component set to zero")

# Pre-extract profile arrays for speed (avoids repeated DataFrame column lookups)
PROF = {col: profiles_df[col].values
        for col in ["solar", "wind_onshore", "flat", "hydro_seasonal", "mixed", "load"]}

# Lookup dicts from CFE file
region_state   = dict(zip(cfe_df["cloud_region"], cfe_df["state"]))
region_pub_cfe = dict(zip(cfe_df["cloud_region"], cfe_df["google_cfe_pct"]))
region_loc     = dict(zip(cfe_df["cloud_region"], cfe_df["location"]))
REGIONS        = list(REGION_WEIGHTS.keys())

print(f"\n  {len(cfe_df)} regions | {len(deals_df)} deals | {len(profiles_df):,} hourly rows loaded")
print(f"  Output directory: {OUT_DIR.relative_to(ROOT)}/")


# ══════════════════════════════════════════════════════════════════════════════
# 2. HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def deal_gen_hourly(deal: pd.Series, penalty: float = 1.0) -> np.ndarray:
    """Hourly generation array (MWh/hr) for one deal, with optional penalty."""
    col = PROFILE_MAP.get(deal["profile_shape"])
    if col is None:
        return np.zeros(N)
    return deal["capacity_mw"] * deal["capacity_factor"] * PROF[col] * penalty


def smooth_battery(combined: np.ndarray) -> np.ndarray:
    """
    Simplified battery dispatch: capture BATT_SMOOTH_FRAC of generation in
    above-mean hours; return at BATT_EFFICIENCY to below-mean hours.
    NOTE: 300 MW charge/discharge rate and 30 GWh capacity not explicitly
    enforced in this simplified model — flagged in output.
    """
    mn = combined.mean()
    if mn == 0:
        return combined.copy()

    above    = combined > mn
    captured = np.where(above, combined * BATT_SMOOTH_FRAC, 0.0)
    avail    = captured.sum() * BATT_EFFICIENCY

    deficit    = np.where(~above, mn - combined, 0.0)
    total_def  = deficit.sum()

    fill = deficit * min(avail / total_def, 1.0) if total_def > 0 else np.zeros(N)
    return np.clip(combined - captured + fill, 0.0, None)


def hourly_match(load_h, coloc_h, grid_h, grid_cfe_h):
    """
    Apply hourly min() matching: co-located generation first, then contracted
    grid clean generation, then the grid's own CFE fraction covers the residual.
    Returns (matched_total, unmatched_total).
    """
    net_load      = np.maximum(0.0, load_h - coloc_h)
    matched_coloc = np.minimum(load_h, coloc_h)
    matched_grid  = np.minimum(grid_h, net_load)
    residual      = net_load - matched_grid
    grid_match    = residual * grid_cfe_h
    matched       = float((matched_coloc + matched_grid + grid_match).sum())
    unmatched     = float(load_h.sum()) - matched
    return matched, unmatched


# ══════════════════════════════════════════════════════════════════════════════
# 3. CORE COMPUTATION: one region × one year
# ══════════════════════════════════════════════════════════════════════════════

def run_region_year(region: str, year: int, exclude_flat: bool = False) -> dict:
    """
    Returns {scenario: {cfe_pct, matched_mwh, unmatched_mwh,
                         total_clean_gen_mwh, total_load_mwh,
                         num_deals, total_capacity_mw}}.
    exclude_flat=True is used only for the "without firm energy" counterfactual.
    """
    year_col = YEAR_FLAGS[year]
    active   = deals_df[
        (deals_df[year_col] == True) & (deals_df["cloud_region_served"] == region)
    ]

    # Hourly load (MWh/hr), sums to total annual load
    load_total_mwh = TOTAL_US_LOAD_TWH[year] * 1e6 * REGION_WEIGHTS[region]
    load_h         = load_total_mwh * PROF["load"] / N

    rstate     = region_state.get(region, "")
    grid_cfe_h = GRID_CFE.get(region, np.zeros(N))

    # Generation accumulators
    coloc_h  = np.zeros(N)   # behind-the-meter; no penalty ever
    grid_h_b = np.zeros(N)   # grid clean gen for Scenarios A & B (no penalty)
    grid_h_c = np.zeros(N)   # grid clean gen for Scenario C (cross-state penalized)

    num_deals    = 0
    total_cap_mw = 0.0

    # Battery group: accumulate separately so we can smooth after
    batt_active   = all(d in active["deal_id"].values for d in PAIRED_GROUP)
    paired_wind_h = np.zeros(N)
    paired_solar_h = np.zeros(N)

    for _, deal in active.iterrows():

        # ── Battery-group deals (FORM-WIND, FORM-SOLAR, FORM-BATT) ────────────
        if deal["deal_id"] in PAIRED_GROUP:
            num_deals    += 1
            total_cap_mw += deal["capacity_mw"]
            if deal["deal_id"] == "FORM-WIND":
                paired_wind_h  = deal_gen_hourly(deal)
            elif deal["deal_id"] == "FORM-SOLAR":
                paired_solar_h = deal_gen_hourly(deal)
            # FORM-BATT: generation handled via smoothing below; capacity counted
            continue

        # ── Exclude flat-profile deals (for counterfactual in headline finding 3) ──
        if exclude_flat and deal["profile_shape"] == "flat":
            continue

        # ── Skip non-generation profiles ──────────────────────────────────────
        if PROFILE_MAP.get(deal["profile_shape"]) is None:
            num_deals    += 1
            total_cap_mw += deal["capacity_mw"]
            continue

        num_deals    += 1
        total_cap_mw += deal["capacity_mw"]

        # ── Scenario C cross-state penalty ────────────────────────────────────
        # 5% haircut for non-co-located deals where deal state ≠ cloud-region state
        loc_s  = str(deal["location_state"]).strip()
        cross  = (not deal["co_located"]) and (loc_s != rstate)

        gen_h   = deal_gen_hourly(deal)
        gen_h_c = gen_h * (C_PENALTY if cross else 1.0)

        if deal["co_located"]:
            coloc_h += gen_h          # co-located: always full credit, no cross-state
        else:
            grid_h_b += gen_h
            grid_h_c += gen_h_c

    # ── Battery / paired wind+solar ────────────────────────────────────────────
    cross_paired = ("MN" != rstate)   # all three paired deals are in Minnesota
    paired_raw   = paired_wind_h + paired_solar_h

    if batt_active:
        paired_out = smooth_battery(paired_raw)
    else:
        paired_out = paired_raw   # active but no battery (shouldn't occur in this data)

    grid_h_b += paired_out
    grid_h_c += paired_out * (C_PENALTY if cross_paired else 1.0)

    # ── Annual totals ──────────────────────────────────────────────────────────
    total_load      = float(load_h.sum())
    total_gen_b     = float((coloc_h + grid_h_b).sum())
    total_gen_c     = float((coloc_h + grid_h_c).sum())

    # ── Scenario A: annual matching + load-weighted grid CFE on residual ───────
    contracted_a  = min(total_gen_b, total_load)
    load_wt_gcfe  = float((load_h * grid_cfe_h).sum() / load_h.sum()) if total_load > 0 else 0.0
    matched_a     = contracted_a + (total_load - contracted_a) * load_wt_gcfe
    unmatched_a   = total_load - matched_a

    # ── Scenarios B & C: hourly min() matching ─────────────────────────────────
    matched_b, unmatched_b = hourly_match(load_h, coloc_h, grid_h_b, grid_cfe_h)
    matched_c, unmatched_c = hourly_match(load_h, coloc_h, grid_h_c, grid_cfe_h)

    def make_row(matched, unmatched, gen):
        return {
            "cfe_pct":             round(matched / total_load, 4) if total_load else 0.0,
            "matched_mwh":         round(matched,   0),
            "unmatched_mwh":       round(unmatched, 0),
            "total_clean_gen_mwh": round(gen,       0),
            "total_load_mwh":      round(total_load, 0),
            "num_deals":           num_deals,
            "total_capacity_mw":   round(total_cap_mw, 1),
        }

    return {
        "A": make_row(matched_a, unmatched_a, total_gen_b),
        "B": make_row(matched_b, unmatched_b, total_gen_b),
        "C": make_row(matched_c, unmatched_c, total_gen_c),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════
hr("2. RUNNING SCENARIOS")
print()

# all_results[region][year]         → {A/B/C: metrics}
# all_results[region][f"{year}_nf"] → same but excluding flat-profile (firm energy)
all_results: dict = {}

for region in REGIONS:
    all_results[region] = {}
    for year in YEARS:
        all_results[region][year]             = run_region_year(region, year)
        all_results[region][f"{year}_nofirm"] = run_region_year(region, year, exclude_flat=True)

    pub  = region_pub_cfe.get(region, 0)
    b_27 = all_results[region][2027]["B"]["cfe_pct"]
    c_30 = all_results[region][2030]["C"]["cfe_pct"]
    print(f"  {region:<14}  published_2024={pub:.0%}  B_2027={b_27:.1%}  C_2030={c_30:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. MAIN RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════
hr("3. MAIN RESULTS TABLE")

rows = []
for region in REGIONS:
    for year in YEARS:
        for sc in ["A", "B", "C"]:
            m = all_results[region][year][sc]
            rows.append({
                "cloud_region":        region,
                "location":            region_loc.get(region, ""),
                "snapshot_year":       year,
                "scenario":            sc,
                "published_cfe_pct":   region_pub_cfe.get(region),
                "cfe_pct":             m["cfe_pct"],
                "matched_mwh":         m["matched_mwh"],
                "unmatched_mwh":       m["unmatched_mwh"],
                "total_load_mwh":      m["total_load_mwh"],
                "total_clean_gen_mwh": m["total_clean_gen_mwh"],
                "num_deals":           m["num_deals"],
                "total_capacity_mw":   m["total_capacity_mw"],
            })

results_df = pd.DataFrame(rows)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:.4f}".format)
print()
print(results_df.to_string(index=False))

print("\n  NOTE (2024): Named-deal inventory covers only 2 deals / 75 MW in 2024.")
print("  Modeled 2024 CFE reflects named deals only — not Google's full actual")
print("  portfolio (which includes hundreds of older PPAs not in this dataset).")
print("  Published CFE% is the authoritative 2024 baseline.")


# ══════════════════════════════════════════════════════════════════════════════
# 6. COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════════════════
hr("4. COMPARISON TABLE  (CFE%  by region × scenario × year)")

cmp_rows = []
for region in REGIONS:
    r = {
        "cloud_region":  region,
        "location":      region_loc.get(region, ""),
        "published_2024": f"{region_pub_cfe.get(region, 0):.0%}",
    }
    for year in YEARS:
        for sc in ["A", "B", "C"]:
            r[f"{sc}_{year}"] = f"{all_results[region][year][sc]['cfe_pct']:.1%}"
    cmp_rows.append(r)

cmp_df = pd.DataFrame(cmp_rows)
print()
print(cmp_df.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 7. SAVE OUTPUTS
# ══════════════════════════════════════════════════════════════════════════════
hr("5. SAVING OUTPUTS")

results_df.to_csv(OUT_DIR / "results.csv", index=False)
cmp_df.to_csv(OUT_DIR / "comparison_table.csv", index=False)

# JSON structured for Lovable front-end: {region: {year_str: {scenario: metrics}}}
json_out = {}
for region in REGIONS:
    json_out[region] = {
        "location":      region_loc.get(region, ""),
        "published_cfe": region_pub_cfe.get(region),
        "snapshots":     {},
    }
    for year in YEARS:
        json_out[region]["snapshots"][str(year)] = {}
        for sc in ["A", "B", "C"]:
            m = all_results[region][year][sc]
            json_out[region]["snapshots"][str(year)][sc] = {
                "cfe_pct":             m["cfe_pct"],
                "matched_mwh":         m["matched_mwh"],
                "unmatched_mwh":       m["unmatched_mwh"],
                "total_load_mwh":      m["total_load_mwh"],
                "total_clean_gen_mwh": m["total_clean_gen_mwh"],
                "num_deals":           m["num_deals"],
                "total_capacity_mw":   m["total_capacity_mw"],
            }

with open(OUT_DIR / "results.json", "w") as fh:
    json.dump(json_out, fh, indent=2)

print(f"\n  output/results.csv          {len(results_df)} rows "
      f"({len(REGIONS)} regions × {len(YEARS)} years × 3 scenarios)")
print(f"  output/comparison_table.csv {len(cmp_df)} rows")
print(f"  output/results.json         {len(json_out)} regions")


# ══════════════════════════════════════════════════════════════════════════════
# 8. HEADLINE FINDINGS
# ══════════════════════════════════════════════════════════════════════════════
hr("6. HEADLINE FINDINGS")

# ── Finding 1: Largest A→B drop in 2027 ──────────────────────────────────────
drops_27 = {
    r: all_results[r][2027]["A"]["cfe_pct"] - all_results[r][2027]["B"]["cfe_pct"]
    for r in REGIONS
}
worst_region = max(drops_27, key=drops_27.get)

print(f"\n  1. LARGEST CFE DROP  Scenario A → B  (2027 snapshot)")
print(f"  {'region':<14}  {'Scen A':>8}  {'Scen B':>8}  {'drop':>8}")
for r, d in sorted(drops_27.items(), key=lambda x: -x[1]):
    a = all_results[r][2027]["A"]["cfe_pct"]
    b = all_results[r][2027]["B"]["cfe_pct"]
    marker = "  ← largest drop" if r == worst_region else ""
    print(f"  {r:<14}  {a:>8.1%}  {b:>8.1%}  {d:>+8.1%}{marker}")

# ── Finding 2: Most exposed region under Scenario C in 2030 ──────────────────
c_30 = {r: all_results[r][2030]["C"]["cfe_pct"] for r in REGIONS}
most_exposed = min(c_30, key=c_30.get)

print(f"\n  2. MOST EXPOSED REGION  Scenario C  (2030 snapshot) — lowest hourly locational CFE%")
print(f"  {'region':<14}  {'Scen C 2030':>12}  {'unmatched MWh':>15}")
for r, v in sorted(c_30.items(), key=lambda x: x[1]):
    unm = all_results[r][2030]["C"]["unmatched_mwh"]
    marker = "  ← most exposed" if r == most_exposed else ""
    print(f"  {r:<14}  {v:>12.1%}  {unm:>15,.0f}{marker}")

# ── Finding 3: Firm energy improvement to Scenario B ─────────────────────────
print(f"\n  3. FIRM ENERGY LIFT  Scenario B 2027  (flat-profile: nuclear / geothermal / CCS gas)")
print(f"  {'region':<14}  {'with firm':>10}  {'w/o firm':>10}  {'lift':>8}")
regions_with_lift = []
for r in REGIONS:
    with_f    = all_results[r][2027]["B"]["cfe_pct"]
    without_f = all_results[r][f"2027_nofirm"]["B"]["cfe_pct"]
    delta     = with_f - without_f
    if delta > 0.0001:
        regions_with_lift.append((r, with_f, without_f, delta))
        print(f"  {r:<14}  {with_f:>10.1%}  {without_f:>10.1%}  {delta:>+8.1%}")
if not regions_with_lift:
    print("  (no flat-profile deals active in 2027)")

avg_lift = sum(d for _, _, _, d in regions_with_lift) / max(len(regions_with_lift), 1)
print(f"  Average lift across affected regions: {avg_lift:+.1%}")
print(f"  Key insight: flat profiles fill ALL 8,760 hours uniformly, eliminating")
print(f"  the nighttime/cloudy-hour gaps that solar+wind cannot cover.")

# ── Finding 4: Total unmatched under Scenario C in 2030 ──────────────────────
total_unmatched_c30 = sum(all_results[r][2030]["C"]["unmatched_mwh"] for r in REGIONS)
total_load_c30      = sum(all_results[r][2030]["C"]["total_load_mwh"] for r in REGIONS)
us_cfe_c30          = 1.0 - total_unmatched_c30 / total_load_c30

print(f"\n  4. TOTAL UNMATCHED MWh  Scenario C  2030")
print(f"  US total load (2030):      {total_load_c30:>15,.0f} MWh")
print(f"  Unmatched (hourly gaps):   {total_unmatched_c30:>15,.0f} MWh")
print(f"  US-wide CFE% (Scen C 30):  {us_cfe_c30:>15.1%}")
print(f"  By region:")
for r in REGIONS:
    unm = all_results[r][2030]["C"]["unmatched_mwh"]
    ld  = all_results[r][2030]["C"]["total_load_mwh"]
    print(f"  {r:<14}  {unm:>12,.0f} MWh unmatched  ({unm/ld:.1%} of regional load)")

# ── Methodology flags ──────────────────────────────────────────────────────────
print(f"""
  ─── METHODOLOGY FLAGS ──────────────────────────────────────────────────────

  GRID CFE COMPONENT (Google 24/7 methodology, Feb 2021 paper):
    CFE%(h) = [Contracted_CFE(h) + Consumed_Grid_CFE(h)] / Load(h)
    Consumed_Grid_CFE(h) = residual(h) × Grid_CFE%(h)
    Grid_CFE% modeled as EIA 2024 annual avg + diurnal solar uplift (hrs 9–16)
    + ±5% seasonal variation. Set to zero if grid_cfe_profiles.csv absent.

  SCENARIO C SIMPLIFICATION:
    Sub-regional penalty applied as a flat 5% haircut on any non-co-located
    deal whose location_state ≠ cloud-region state. True nodal locational
    matching (e.g. ERCOT West vs North/Central nodes) would require LMP and
    curtailment data. Cross-state deals in this model:
      us-east4 : BROOK-001 (PA), CLEAR-PJM (WV), CLEAR-LEG (WV), ENERGIX-PJM (PJM_multi)
      us-central1: BROAD-001 (IL), CLEAR-SPP (MO), FORM-WIND (MN), FORM-SOLAR (MN)

  BATTERY DISPATCH SIMPLIFICATION:
    FORM Energy (300 MW / 30 GWh iron-air, FORM-BATT) modeled as simplified
    peak-shaving: {BATT_SMOOTH_FRAC:.0%} of above-mean paired wind+solar gen captured,
    returned at {BATT_EFFICIENCY:.0%} round-trip efficiency to valley hours.
    300 MW rate and 30 GWh capacity constraints not explicitly enforced.

  2024 NAMED-DEAL COVERAGE:
    Only 2 named deals (75 MW) are in the 2024 snapshot. Google's actual 2024
    CFE derives from an undisclosed portfolio of older PPAs plus grid mix.
    Modeled 2024 values are informational only — compare against published CFE.
    The 2027/2030 snapshots are the analytically meaningful scenarios.
""")

hr()
print("  SCENARIOS COMPLETE")
hr()
