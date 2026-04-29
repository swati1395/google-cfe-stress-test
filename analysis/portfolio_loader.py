#!/usr/bin/env python3
"""
portfolio_loader.py
Load and validate Google US CFE stress test baseline data.
"""

import sys
from pathlib import Path
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 40)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "Data"
CFE_PATH   = DATA_DIR / "google_published_cfe_2024.csv"
DEALS_PATH = DATA_DIR / "google_us_portfolio_deals.csv"
SUMMARY_OUT = DATA_DIR / "portfolio_summary.csv"

SNAPSHOT_YEARS = {2024: "counts_in_2024", 2027: "counts_in_2027", 2030: "counts_in_2030"}

CRITICAL_COLS = [
    "deal_id", "capacity_mw", "cloud_region_served", "grid_region",
    "capacity_factor", "counts_in_2024", "counts_in_2027", "counts_in_2030",
]

BOOL_COLS = ["counts_in_2024", "counts_in_2027", "counts_in_2030", "co_located"]

VALID_BOOL_STRINGS = {"TRUE", "FALSE", "True", "False", "true", "false", "1", "0"}


def hr(title=""):
    width = 76
    if title:
        pad = (width - len(title) - 2) // 2
        right = width - pad - len(title) - 2
        print(f"\n{'═' * pad} {title} {'═' * right}")
    else:
        print("═" * width)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ══════════════════════════════════════════════════════════════════════════════
hr("1. LOADING DATA")

if not CFE_PATH.exists():
    sys.exit(f"ERROR: CFE file not found at {CFE_PATH}")
if not DEALS_PATH.exists():
    sys.exit(f"ERROR: Deals file not found at {DEALS_PATH}")

cfe_df = pd.read_csv(CFE_PATH)

# Read deals raw first (for boolean format validation), then process
raw_deals = pd.read_csv(DEALS_PATH)
deals_df  = raw_deals.copy()

# Coerce numeric columns
deals_df["capacity_mw"]     = pd.to_numeric(deals_df["capacity_mw"],     errors="coerce")
deals_df["capacity_factor"] = pd.to_numeric(deals_df["capacity_factor"], errors="coerce")

# Normalize TRUE/FALSE string columns to Python bool
for col in BOOL_COLS:
    if col in deals_df.columns:
        deals_df[col] = deals_df[col].map(
            lambda x: str(x).strip().upper() == "TRUE" if pd.notna(x) else False
        )

print(f"\n  google_published_cfe_2024.csv   {len(cfe_df):>3} rows  ×  {len(cfe_df.columns)} columns")
print(f"  Columns: {list(cfe_df.columns)}\n")
print(f"  google_us_portfolio_deals.csv   {len(deals_df):>3} rows  ×  {len(deals_df.columns)} columns")
print(f"  Columns: {list(deals_df.columns)}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. VALIDATE
# ══════════════════════════════════════════════════════════════════════════════
hr("2. VALIDATION")

errors = []

# 2a. Missing values in critical columns
print("\n  [A] Checking for missing values in critical columns...")
for col in CRITICAL_COLS:
    if col not in deals_df.columns:
        errors.append(f"MISSING COLUMN: '{col}' not found in deals CSV")
        continue
    nulls = deals_df[col].isna().sum()
    if nulls > 0:
        ids = deals_df.loc[deals_df[col].isna(), "deal_id"].tolist()
        errors.append(f"NULL in '{col}': {nulls} row(s) → deal_ids: {ids}")
if not any("NULL" in e or "MISSING COLUMN" in e for e in errors):
    print("      No missing values.")

# 2b. capacity_mw must be numeric and > 0
print("\n  [B] Checking capacity_mw is numeric and positive...")
if "capacity_mw" in deals_df.columns:
    bad_numeric = deals_df["capacity_mw"].isna().sum()
    if bad_numeric > 0:
        ids = deals_df.loc[deals_df["capacity_mw"].isna(), "deal_id"].tolist()
        errors.append(f"capacity_mw non-numeric: {bad_numeric} row(s) → {ids}")
    non_positive = deals_df[deals_df["capacity_mw"] <= 0]
    if len(non_positive) > 0:
        errors.append(f"capacity_mw ≤ 0: {non_positive['deal_id'].tolist()}")
    if bad_numeric == 0 and len(non_positive) == 0:
        print(f"      OK — min={deals_df['capacity_mw'].min():.1f} MW, "
              f"max={deals_df['capacity_mw'].max():.1f} MW")

# 2c. capacity_factor must be in [0, 1]
print("\n  [C] Checking capacity_factor is in [0, 1]...")
if "capacity_factor" in deals_df.columns:
    bad_cf = deals_df[
        (deals_df["capacity_factor"] < 0) | (deals_df["capacity_factor"] > 1)
    ]
    null_cf = deals_df["capacity_factor"].isna().sum()
    if null_cf > 0:
        ids = deals_df.loc[deals_df["capacity_factor"].isna(), "deal_id"].tolist()
        errors.append(f"capacity_factor non-numeric: {null_cf} row(s) → {ids}")
    if len(bad_cf) > 0:
        errors.append(f"capacity_factor outside [0,1]: {bad_cf['deal_id'].tolist()}")
    if null_cf == 0 and len(bad_cf) == 0:
        print(f"      OK — range [{deals_df['capacity_factor'].min():.2f}, "
              f"{deals_df['capacity_factor'].max():.2f}]  "
              f"(note: 0.00 is expected for paired storage assets)")

# 2d. Boolean columns must contain only TRUE/FALSE values (checked against raw CSV)
print("\n  [D] Checking counts_in_20xx columns contain only TRUE/FALSE values...")
for col in ["counts_in_2024", "counts_in_2027", "counts_in_2030"]:
    if col not in raw_deals.columns:
        continue
    invalid_mask = ~raw_deals[col].astype(str).isin(VALID_BOOL_STRINGS)
    invalid_rows = raw_deals[invalid_mask]
    if len(invalid_rows) > 0:
        errors.append(
            f"'{col}' has non-boolean raw values: "
            f"{raw_deals.loc[invalid_mask, 'deal_id'].tolist()}"
        )
if not any(col in e for e in errors for col in ["counts_in_2024", "counts_in_2027", "counts_in_2030"]):
    print("      OK — all TRUE/FALSE.")

# 2e. Warn about deal cloud_region_served values not in CFE file (informational)
print("\n  [E] Cross-checking cloud_region_served against CFE region list...")
known_regions = set(cfe_df["cloud_region"].dropna())
deal_regions  = set(deals_df["cloud_region_served"].dropna())
unknown = deal_regions - known_regions
if unknown:
    affected = deals_df.loc[
        deals_df["cloud_region_served"].isin(unknown), "deal_id"
    ].tolist()
    errors.append(
        f"cloud_region_served not in CFE file: {sorted(unknown)} "
        f"→ deals: {affected}"
    )
else:
    print("      OK — all deal regions matched.")

# Print validation summary
print(f"\n  {'─' * 60}")
if errors:
    print(f"  {len(errors)} VALIDATION ISSUE(S) FOUND:\n")
    for i, e in enumerate(errors, 1):
        print(f"  [{i}] {e}")
else:
    print("  All checks passed — no validation issues.")


# ══════════════════════════════════════════════════════════════════════════════
# 3. SUMMARY TABLE 1 — Portfolio by Cloud Region × Snapshot Year
# ══════════════════════════════════════════════════════════════════════════════
hr("3. PORTFOLIO BY CLOUD REGION × SNAPSHOT YEAR")

summary_rows = []

for year, col in SNAPSHOT_YEARS.items():
    active = deals_df[deals_df[col] == True]

    print(f"\n  ── {year} ── {len(active)} active deals "
          f"({deals_df[col].sum()}/{len(deals_df)} total) "
          + "─" * 30)

    if active.empty:
        print("  (no active deals in this snapshot)")
        continue

    region_rows = []
    for region, grp in active.groupby("cloud_region_served"):
        total_mw  = grp["capacity_mw"].sum()
        annual_gwh = (grp["capacity_mw"] * grp["capacity_factor"] * 8760).sum() / 1_000
        mix        = grp["instrument_type"].value_counts().to_dict()
        mix_str    = "  ".join(f"{k}×{v}" for k, v in sorted(mix.items()))

        region_rows.append({
            "cloud_region"   : region,
            "num_deals"      : len(grp),
            "total_mw"       : round(total_mw, 1),
            "annual_gen_gwh" : round(annual_gwh, 1),
            "instrument_mix" : mix_str,
        })

        summary_rows.append({
            "cloud_region"        : region,
            "snapshot_year"       : year,
            "num_deals"           : len(grp),
            "total_capacity_mw"   : round(total_mw, 1),
            "annual_gen_mwh"      : round(annual_gwh * 1_000, 0),
            "instrument_mix"      : mix_str,
        })

    t1 = pd.DataFrame(region_rows)
    print()
    print(t1.to_string(index=False))
    print(f"\n  {'PORTFOLIO TOTAL':>20}   {t1['num_deals'].sum():>9}   "
          f"{t1['total_mw'].sum():>10,.1f}   "
          f"{t1['annual_gen_gwh'].sum():>16,.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. SUMMARY TABLE 2 — Cross-reference: published CFE vs named deals (2024)
# ══════════════════════════════════════════════════════════════════════════════
hr("4. CFE FILE vs NAMED DEALS — 2024 SNAPSHOT")

active_2024 = deals_df[deals_df["counts_in_2024"] == True]

deals_agg = (
    active_2024
    .groupby("cloud_region_served")
    .agg(
        named_deals_2024=("deal_id",      "count"),
        named_mw_2024   =("capacity_mw",  "sum"),
    )
    .reset_index()
    .rename(columns={"cloud_region_served": "cloud_region"})
)

xref = (
    cfe_df[["cloud_region", "location", "state", "grid_region",
            "google_cfe_pct", "grid_carbon_intensity_gco2eq_kwh"]]
    .merge(deals_agg, on="cloud_region", how="left")
)

xref["named_deals_2024"] = xref["named_deals_2024"].fillna(0).astype(int)
xref["named_mw_2024"]    = xref["named_mw_2024"].fillna(0).astype(int)
xref["cfe_pct_display"]  = xref["google_cfe_pct"].map(lambda x: f"{x:.0%}")
xref["grid_flag"]        = xref["named_deals_2024"].apply(
    lambda n: "GRID-ONLY ⚠" if n == 0 else ""
)

display_cols = [
    "cloud_region", "location", "state", "grid_region",
    "cfe_pct_display", "grid_carbon_intensity_gco2eq_kwh",
    "named_deals_2024", "named_mw_2024", "grid_flag",
]
print()
print(xref[display_cols].to_string(index=False))

grid_only = xref[xref["named_deals_2024"] == 0]
print(f"\n  Regions with ZERO named deals for 2024 "
      f"(CFE driven entirely by grid mix or undisclosed procurement):")
if grid_only.empty:
    print("  None — every region has at least one mapped named deal.")
else:
    for _, row in grid_only.iterrows():
        print(
            f"  • {row['cloud_region']:12}  {row['location']}, {row['state']:2}  "
            f"grid={row['grid_region']:6}  "
            f"CFE={row['google_cfe_pct']:.0%}  "
            f"intensity={row['grid_carbon_intensity_gco2eq_kwh']} gCO₂/kWh"
        )


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE COMBINED SUMMARY CSV
# ══════════════════════════════════════════════════════════════════════════════
hr("5. SAVING SUMMARY CSV")

summary_df = pd.DataFrame(summary_rows)

# Attach CFE and grid intensity from the published file
summary_df = summary_df.merge(
    cfe_df[["cloud_region", "google_cfe_pct", "grid_carbon_intensity_gco2eq_kwh",
            "grid_region", "location", "state"]],
    on="cloud_region",
    how="left",
)

# Reorder columns for readability
col_order = [
    "snapshot_year", "cloud_region", "location", "state", "grid_region",
    "google_cfe_pct", "grid_carbon_intensity_gco2eq_kwh",
    "num_deals", "total_capacity_mw", "annual_gen_mwh", "instrument_mix",
]
summary_df = summary_df[[c for c in col_order if c in summary_df.columns]]
summary_df = summary_df.sort_values(["snapshot_year", "cloud_region"]).reset_index(drop=True)

summary_df.to_csv(SUMMARY_OUT, index=False)
print(f"\n  Saved → {SUMMARY_OUT.relative_to(ROOT)}")
print(f"  Shape: {summary_df.shape[0]} rows × {summary_df.shape[1]} columns")
print(f"  Columns: {list(summary_df.columns)}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. FINAL RESULT
# ══════════════════════════════════════════════════════════════════════════════
hr()
if errors:
    print(f"  VALIDATION FAILED — {len(errors)} error(s) found above.")
else:
    print("  VALIDATION PASSED")
hr()
