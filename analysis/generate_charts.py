#!/usr/bin/env python3
"""
generate_charts.py
Generate 5 summary charts for the Google CFE stress-test executive memo.
Outputs PNG files to output/charts/.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR  = ROOT / "output" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Color palette ──────────────────────────────────────────────────────────────
C = {
    "A":          "#2E75B6",
    "B":          "#E67E22",
    "C":          "#C0392B",
    "published":  "#27AE60",
    "firm":       "#8E44AD",
    "solar_wind": "#F1C40F",
    "gap":        "#BDC3C7",
}

INST_COLORS = {
    "solar":        "#F1C40F",
    "wind":         "#17A589",
    "wind_or_solar":"#85C1E9",
    "hydro":        "#2E75B6",
    "geothermal":   "#E67E22",
    "nuclear":      "#8E44AD",
    "ccs_gas":      "#7F8C8D",
    "storage_ldes": "#D2B4DE",
    "grid_cfe":     "#82E0AA",
}
INST_LABELS = {
    "solar":        "Solar",
    "wind":         "Wind",
    "wind_or_solar":"Solar/Wind Blend",
    "hydro":        "Hydro (seasonal)",
    "geothermal":   "Geothermal",
    "nuclear":      "Nuclear",
    "ccs_gas":      "CCS Gas",
    "storage_ldes": "Long-Duration Storage",
    "grid_cfe":     "Grid CFE (consumed)",
}
INST_ORDER = ["solar", "wind", "wind_or_solar", "hydro", "geothermal",
              "nuclear", "ccs_gas", "storage_ldes", "grid_cfe"]

REGIONS = [
    "us-central1", "us-central2", "us-east1",  "us-east2",  "us-east4",
    "us-east5",    "us-south1",   "us-west1",  "us-west2",  "us-west3",
    "us-west4",
]
REGION_WEIGHTS = {
    "us-central1": 0.12, "us-central2": 0.05, "us-east1": 0.08, "us-east2": 0.08,
    "us-east4":    0.18, "us-east5":    0.08, "us-south1": 0.15, "us-west1": 0.10,
    "us-west2":    0.05, "us-west3":    0.03, "us-west4":  0.08,
}
TOTAL_US_LOAD_TWH = {2024: 21.0, 2027: 25.2, 2030: 30.2}
N = 8760


# ── Style helper ───────────────────────────────────────────────────────────────
def apply_style(ax, title, xlabel="", ylabel="", grid_axis="y"):
    """grid_axis: 'y' for horizontal grid lines, 'x' for vertical grid lines."""
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCCCCC")
    if grid_axis == "y":
        ax.yaxis.grid(True,  color="#E8E8E8", linewidth=0.8, zorder=0)
        ax.xaxis.grid(False)
    else:
        ax.xaxis.grid(True,  color="#E8E8E8", linewidth=0.8, zorder=0)
        ax.yaxis.grid(False)
    ax.set_title(title, fontsize=12, fontfamily="sans-serif", pad=12, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, fontfamily="sans-serif")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, fontfamily="sans-serif")
    ax.tick_params(axis="both", labelsize=9)


def pct_fmt(x, _):
    return f"{x:.0f}%"


def mwh_fmt_m(x, _):
    return f"${x/1e6:.0f}M" if x >= 1e6 else f"${x/1e3:.0f}k"


# ── Load all data ──────────────────────────────────────────────────────────────
results  = pd.read_csv(ROOT / "output" / "results.csv")
gap_df   = pd.read_csv(ROOT / "output" / "gap_analysis.csv")
pub_df   = pd.read_csv(DATA_DIR / "google_published_cfe_2024.csv")

with open(ROOT / "output" / "results.json") as f:
    rjson = json.load(f)

deals_df = pd.read_csv(DATA_DIR / "google_us_portfolio_deals.csv")
deals_df["capacity_mw"]     = pd.to_numeric(deals_df["capacity_mw"],     errors="coerce")
deals_df["capacity_factor"] = pd.to_numeric(deals_df["capacity_factor"], errors="coerce")
for col in ["counts_in_2024", "counts_in_2027", "counts_in_2030", "co_located"]:
    deals_df[col] = deals_df[col].map(
        lambda x: str(x).strip().upper() == "TRUE" if pd.notna(x) else False
    )

pub_map     = dict(zip(pub_df["cloud_region"], pub_df["google_cfe_pct"]))
region_loc  = dict(zip(pub_df["cloud_region"], pub_df["location"]))
region_state= dict(zip(pub_df["cloud_region"], pub_df["state"]))

# US-wide weighted average helper
def us_wtd(year, scenario):
    sub = results[(results.snapshot_year == year) & (results.scenario == scenario)]
    return sum(
        sub.loc[sub.cloud_region == r, "cfe_pct"].values[0] * REGION_WEIGHTS[r]
        for r in REGIONS
    )


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — CFE% by region (2030), three scenarios
# ══════════════════════════════════════════════════════════════════════════════
print("  Building Chart 1: CFE% by region 2030 ...")

r30 = (
    results[results.snapshot_year == 2030]
    .pivot(index="cloud_region", columns="scenario", values="cfe_pct")
    .reindex(REGIONS)
    .sort_values("C", ascending=False)
)

fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor("white")

x  = np.arange(len(r30))
bw = 0.26

bars_a = ax.bar(x - bw, r30["A"] * 100, bw, color=C["A"], label="Scenario A — Annual Matching",         zorder=3)
bars_b = ax.bar(x,      r30["B"] * 100, bw, color=C["B"], label="Scenario B — Hourly Matching",          zorder=3)
bars_c = ax.bar(x + bw, r30["C"] * 100, bw, color=C["C"], label="Scenario C — Hourly + Locational",      zorder=3)

# Google published 2024 as green diamonds
pub_vals = [pub_map.get(r, 0) * 100 for r in r30.index]
ax.scatter(x, pub_vals, marker="D", color=C["published"], s=55, zorder=5,
           label="Google Published CFE% (2024)", clip_on=False)

# 90% target line
ax.axhline(90, ls="--", color="#333333", lw=1.4, zorder=4, label="Google 2030 Target (90%)")
ax.text(len(r30) - 0.45, 91.8, "90% target", fontsize=8.5, color="#333333",
        ha="right", va="bottom")

ax.set_xticks(x)
ax.set_xticklabels(r30.index, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 108)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(pct_fmt))

apply_style(ax,
    "Google US Cloud Region CFE% Under Three Methodology Scenarios (2030)",
    ylabel="CFE%")

ax.legend(fontsize=9, loc="upper right", frameon=True, framealpha=0.9,
          edgecolor="#CCCCCC", ncol=1)

fig.tight_layout(pad=1.5)
p1 = OUT_DIR / "cfe_by_region_2030.png"
fig.savefig(p1, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"    Saved {p1.name}  ({p1.stat().st_size/1024:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — US-wide CFE% trajectory across snapshot years
# ══════════════════════════════════════════════════════════════════════════════
print("  Building Chart 2: US-wide trajectory ...")

years = [2024, 2027, 2030]
traj  = {sc: [us_wtd(y, sc) * 100 for y in years] for sc in ["A", "B", "C"]}

# Published US-wide weighted average (2024)
pub_us = sum(pub_map.get(r, 0) * REGION_WEIGHTS[r] for r in REGIONS) * 100

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("white")

for sc, label in [
    ("A", "Scenario A — Annual Matching"),
    ("B", "Scenario B — Hourly Matching"),
    ("C", "Scenario C — Hourly + Locational"),
]:
    ys = traj[sc]
    ax.plot(years, ys, marker="o", markersize=8, color=C[sc], linewidth=2.2,
            label=label, zorder=3)
    for yr, y in zip(years, ys):
        va = "bottom" if sc == "A" else ("top" if sc == "C" else "bottom")
        off = 6 if va == "bottom" else -10
        ax.annotate(f"{y:.1f}%", (yr, y),
                    textcoords="offset points", xytext=(0, off),
                    ha="center", fontsize=8.5, color=C[sc], fontweight="bold")

# Shaded spread between A and C
ax.fill_between(years, traj["A"], traj["C"],
                alpha=0.07, color=C["A"], label="A–C spread")

# Published 2024 reference point
ax.scatter([2024], [pub_us], marker="D", color=C["published"], s=70, zorder=5,
           label=f"Google Published 2024 (US wtd avg: {pub_us:.1f}%)")
ax.annotate(f"{pub_us:.1f}%", (2024, pub_us),
            textcoords="offset points", xytext=(-32, 4),
            fontsize=8.5, color=C["published"], fontweight="bold")

# 90% target line
ax.axhline(90, ls="--", color="#555555", lw=1.2, zorder=2)
ax.text(2030.3, 91, "90% target", fontsize=8.5, color="#555555", va="bottom")

ax.set_xticks(years)
ax.set_xticklabels([str(y) for y in years], fontsize=10)
ax.set_xlim(2022.5, 2031.5)
ax.set_ylim(35, 108)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(pct_fmt))

apply_style(ax, "US-Wide CFE% Trajectory Under Three Methodology Scenarios",
            ylabel="CFE% (load-weighted average, 11 regions)")
ax.legend(fontsize=9, loc="upper left", frameon=True, framealpha=0.9,
          edgecolor="#CCCCCC")

fig.tight_layout(pad=1.5)
p2 = OUT_DIR / "cfe_trajectory_us_wide.png"
fig.savefig(p2, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"    Saved {p2.name}  ({p2.stat().st_size/1024:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Portfolio composition by region (Scenario B, 2030)
# ══════════════════════════════════════════════════════════════════════════════
print("  Building Chart 3: Portfolio composition 2030 ...")

deals_2030 = deals_df[deals_df["counts_in_2030"]]
PAIRED_GROUP = frozenset({"FORM-WIND", "FORM-SOLAR", "FORM-BATT"})

# For each region: compute contracted annual gen by instrument_type, then grid CFE residual
comp: dict = {}
for region in REGIONS:
    r_deals = deals_2030[deals_2030["cloud_region_served"] == region]
    by_type: dict = {}

    for _, d in r_deals.iterrows():
        itype = d["instrument_type"]
        if d["deal_id"] == "FORM-BATT":
            itype = "storage_ldes"
        ann = d["capacity_mw"] * max(d["capacity_factor"], 0.0) * N
        by_type[itype] = by_type.get(itype, 0.0) + ann

    # Pull totals from Scenario B 2030
    row = results[
        (results.cloud_region == region) &
        (results.snapshot_year == 2030) &
        (results.scenario == "B")
    ].iloc[0]
    total_matched    = row["matched_mwh"]
    total_contracted = sum(by_type.values())
    total_load       = row["total_load_mwh"]

    # If contracted > load, scale types proportionally so bars represent matched portion
    if total_contracted > total_load:
        scale = total_load / total_contracted
        by_type = {k: v * scale for k, v in by_type.items()}
        total_contracted = total_load

    # Grid CFE = matched that came from consuming the grid's clean share
    grid_cfe_mwh = max(0.0, total_matched - total_contracted)
    if grid_cfe_mwh > 1:
        by_type["grid_cfe"] = grid_cfe_mwh

    comp[region] = by_type

# Sort regions by total matched MWh descending (us-central1 / us-south1 first)
sorted_regions = sorted(REGIONS,
    key=lambda r: results[
        (results.cloud_region == r) & (results.snapshot_year == 2030) & (results.scenario == "B")
    ]["matched_mwh"].values[0],
    reverse=True)

fig, ax = plt.subplots(figsize=(12, 7))
fig.patch.set_facecolor("white")

y_pos = np.arange(len(sorted_regions))
lefts = np.zeros(len(sorted_regions))
legend_handles = []

for itype in INST_ORDER:
    vals = np.array([comp[r].get(itype, 0.0) / 1e6 for r in sorted_regions])  # → TWh
    if vals.sum() == 0:
        continue
    color = INST_COLORS.get(itype, "#AAAAAA")
    bars = ax.barh(y_pos, vals, left=lefts, color=color, height=0.7,
                   label=INST_LABELS.get(itype, itype), zorder=3)
    lefts += vals
    legend_handles.append(Patch(facecolor=color, label=INST_LABELS.get(itype, itype)))

# Label total matched on each bar
for i, region in enumerate(sorted_regions):
    row = results[
        (results.cloud_region == region) & (results.snapshot_year == 2030) & (results.scenario == "B")
    ].iloc[0]
    total_twh = row["matched_mwh"] / 1e6
    load_twh  = row["total_load_mwh"] / 1e6
    cfe_pct   = row["cfe_pct"]
    ax.text(lefts[i] + 0.03, i, f"{cfe_pct:.0%}  ({total_twh:.1f} TWh)",
            va="center", ha="left", fontsize=8.5, color="#333333")

ax.set_yticks(y_pos)
ax.set_yticklabels(sorted_regions, fontsize=9)
ax.set_xlabel("Matched Clean Energy (TWh)", fontsize=10)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}"))

apply_style(ax, "Sources of Matched Clean Energy by Region (Scenario B, 2030)",
            xlabel="Matched Clean Energy (TWh)", grid_axis="x")

ax.legend(handles=legend_handles, fontsize=9, loc="lower right",
          frameon=True, framealpha=0.9, edgecolor="#CCCCCC", ncol=2)

fig.tight_layout(pad=1.5)
p3 = OUT_DIR / "portfolio_composition_2030.png"
fig.savefig(p3, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"    Saved {p3.name}  ({p3.stat().st_size/1024:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Cost to close the gap to 90% CFE (Scenario C, 2030)
# ══════════════════════════════════════════════════════════════════════════════
print("  Building Chart 4: Cost to close gap ...")

gap_opt = gap_df[gap_df.strategy == "optimal_blend"]
gap_regions = gap_opt[gap_opt.status == "GAP"].sort_values("annual_cost_usd", ascending=False)

strategies = [
    ("solar_wind_only", "Solar + Wind Only",   C["solar_wind"]),
    ("optimal_blend",   "Optimal Blend",        C["B"]),
    ("firm_clean_only", "Firm Clean Only",      C["firm"]),
]

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("white")

gap_r = list(gap_regions["cloud_region"])
y     = np.arange(len(gap_r))
bh    = 0.22

for i, (strat, label, color) in enumerate(strategies):
    sub   = gap_df[(gap_df.strategy == strat) & (gap_df.cloud_region.isin(gap_r))]
    sub   = sub.set_index("cloud_region").reindex(gap_r)
    costs = sub["annual_cost_usd"].fillna(0).values / 1e6   # $M
    offset = (i - 1) * (bh + 0.02)
    bars = ax.barh(y + offset, costs, bh, color=color, label=label, zorder=3)
    for bar, val in zip(bars, costs):
        if val > 0:
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"${val:.0f}M", va="center", ha="left", fontsize=7.5)

# Total US row (annotated as text at bottom, separated by a line)
ax.axhline(-0.7, color="#CCCCCC", linewidth=0.8)
totals = {strat: gap_df[(gap_df.strategy == strat) & (gap_df.status == "GAP")]["annual_cost_usd"].sum() / 1e6
          for strat, _, _ in strategies}
total_text = "  ".join(
    f"{label}: ${totals[strat]:.0f}M" for strat, label, _ in strategies
)
ax.text(0, -1.15, f"US Total  —  {total_text}",
        fontsize=8.5, color="#333333", va="center")

ax.set_yticks(y)
ax.set_yticklabels(gap_r, fontsize=9)
ax.set_xlim(0, gap_df[gap_df.status == "GAP"]["annual_cost_usd"].max() / 1e6 * 1.30)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
ax.set_ylim(-1.6, len(gap_r) - 0.3)

apply_style(ax,
    "Annual Procurement Cost to Reach 90% CFE by Region (Scenario C, 2030)",
    xlabel="Annual Procurement Cost ($M/yr)", grid_axis="x")

ax.legend(fontsize=9, loc="lower right", frameon=True,
          framealpha=0.9, edgecolor="#CCCCCC")

fig.tight_layout(pad=1.5)
p4 = OUT_DIR / "cost_to_close_2030.png"
fig.savefig(p4, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"    Saved {p4.name}  ({p4.stat().st_size/1024:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — The Firm Energy Effect (nofirm vs full portfolio, Scenario B 2027)
# ══════════════════════════════════════════════════════════════════════════════
print("  Building Chart 5: Firm energy effect ...")

# Compute nofirm B_2027 inline (replicate hourly_match logic without flat/hydro_seasonal)
profiles_df = pd.read_csv(DATA_DIR / "hourly_profiles" / "all_profiles.csv")
gcfe_df     = pd.read_csv(DATA_DIR / "hourly_profiles" / "grid_cfe_profiles.csv")

PROF = {col: profiles_df[col].values
        for col in ["solar", "wind_onshore", "flat", "hydro_seasonal", "mixed", "load"]}
GRID_CFE = {col: gcfe_df[col].values for col in gcfe_df.columns if col != "hour"}

PROFILE_MAP  = {"solar":"solar","wind_onshore":"wind_onshore","flat":"flat",
                "hydro_seasonal":"hydro_seasonal","mixed":"mixed",
                "storage_paired":None,"retail":None}
FIRM_SHAPES  = {"flat", "hydro_seasonal"}
BATT_FRAC    = 0.15
BATT_EFF     = 0.70


def compute_b_nofirm(region: str, year: int) -> float:
    """Scenario B CFE% without flat/hydro_seasonal deals."""
    active = deals_df[
        (deals_df[f"counts_in_{year}"] == True) &
        (deals_df["cloud_region_served"] == region)
    ]
    load_total = TOTAL_US_LOAD_TWH[year] * 1e6 * REGION_WEIGHTS[region]
    load_h     = load_total * PROF["load"] / N
    rstate     = region_state.get(region, "")
    gcfe_h     = GRID_CFE.get(region, np.zeros(N))

    coloc_h = np.zeros(N)
    grid_h  = np.zeros(N)
    pw_h    = np.zeros(N)
    ps_h    = np.zeros(N)
    batt_active = all(d in active["deal_id"].values for d in PAIRED_GROUP)

    for _, deal in active.iterrows():
        if deal["deal_id"] in PAIRED_GROUP:
            if deal["deal_id"] == "FORM-WIND":
                pw_h = deal["capacity_mw"] * deal["capacity_factor"] * PROF["wind_onshore"]
            elif deal["deal_id"] == "FORM-SOLAR":
                ps_h = deal["capacity_mw"] * deal["capacity_factor"] * PROF["solar"]
            continue
        if deal["profile_shape"] in FIRM_SHAPES:
            continue                                 # exclude firm for nofirm variant
        col = PROFILE_MAP.get(deal["profile_shape"])
        if col is None:
            continue
        gen_h = deal["capacity_mw"] * deal["capacity_factor"] * PROF[col]
        if deal["co_located"]:
            coloc_h += gen_h
        else:
            grid_h += gen_h

    # Battery smoothing
    paired_raw = pw_h + ps_h
    if batt_active and paired_raw.mean() > 0:
        mn  = paired_raw.mean()
        cap = np.where(paired_raw > mn, paired_raw * BATT_FRAC, 0.0)
        avail = cap.sum() * BATT_EFF
        defic = np.where(paired_raw <= mn, mn - paired_raw, 0.0)
        td = defic.sum()
        fill = defic * min(avail / td, 1.0) if td > 0 else np.zeros(N)
        grid_h += np.clip(paired_raw - cap + fill, 0.0, None)
    else:
        grid_h += paired_raw

    # Hourly match with grid CFE
    net     = np.maximum(0.0, load_h - coloc_h)
    m_co    = np.minimum(load_h, coloc_h)
    m_grid  = np.minimum(grid_h, net)
    residual= net - m_grid
    m_gcfe  = residual * gcfe_h
    matched = float((m_co + m_grid + m_gcfe).sum())
    return matched / float(load_h.sum()) if load_h.sum() > 0 else 0.0


# Compute nofirm for all regions (year 2027)
nofirm_b27 = {r: compute_b_nofirm(r, 2027) for r in REGIONS}

# Full portfolio B_2027 from results
full_b27_row = results[(results.snapshot_year == 2027) & (results.scenario == "B")]
full_b27 = dict(zip(full_b27_row["cloud_region"], full_b27_row["cfe_pct"]))

# Sort regions by firm-energy lift (delta descending), then alphabetically
sorted_r5 = sorted(REGIONS,
    key=lambda r: full_b27.get(r, 0) - nofirm_b27.get(r, 0),
    reverse=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
fig.patch.set_facecolor("white")

x = np.arange(len(sorted_r5))
bw = 0.68

ax_nf, ax_fw = axes

for ax, data, title, color in [
    (ax_nf, nofirm_b27, "Without Firm Clean Energy\n(Solar, Wind + Grid CFE only)", "#E74C3C"),
    (ax_fw, full_b27,   "With Firm Clean Energy\n(Full portfolio incl. nuclear, geo, hydro)", C["B"]),
]:
    vals = [data.get(r, 0) * 100 for r in sorted_r5]
    bars = ax.bar(x, vals, bw, color=color, zorder=3, alpha=0.88)

    # Value labels
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold", color="#333333")

    ax.axhline(90, ls="--", color="#333333", lw=1.2, zorder=4)
    ax.text(len(x) - 0.5, 91.5, "90%", fontsize=8, color="#333333", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_r5, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(pct_fmt))
    apply_style(ax, title, ylabel="Scenario B CFE% (2027)")

# Annotate the lift delta on the right panel
for i, r in enumerate(sorted_r5):
    nf  = nofirm_b27.get(r, 0) * 100
    fw  = full_b27.get(r, 0)   * 100
    dlt = fw - nf
    if dlt > 0.5:
        ax_fw.annotate(
            f"+{dlt:.0f}pp",
            xy=(i, fw),
            xytext=(i, fw + 6),
            ha="center", va="bottom", fontsize=7, color="#27AE60",
            arrowprops=dict(arrowstyle="-", color="#27AE60", lw=0.8),
        )

fig.suptitle(
    "The Firm Energy Effect: How Nuclear, Geothermal, and Hydro Close the Hourly Gap",
    fontsize=12, fontweight="bold", y=1.01
)
fig.tight_layout(pad=1.5)

p5 = OUT_DIR / "firm_energy_effect.png"
fig.savefig(p5, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"    Saved {p5.name}  ({p5.stat().st_size/1024:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print()
charts = [
    (p1, "CFE% by Region Under Three Scenarios (2030)"),
    (p2, "CFE% Trajectory — US-Wide Weighted Average"),
    (p3, "Portfolio Composition by Region (Scenario B, 2030)"),
    (p4, "Cost to Close the Gap to 90% CFE (Scenario C, 2030)"),
    (p5, "The Firm Energy Effect (Without vs With Firm Clean Energy)"),
]
print(f"  {'Chart':<6}  {'File':<40}  {'Size':>7}  Title")
print(f"  {'─'*6}  {'─'*40}  {'─'*7}  {'─'*50}")
for i, (path, title) in enumerate(charts, 1):
    kb = path.stat().st_size / 1024
    print(f"  {i:<6}  {path.name:<40}  {kb:>5.1f}KB  {title}")
print()
print(f"  All 5 charts saved to output/charts/")
