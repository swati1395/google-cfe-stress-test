#!/usr/bin/env python3
"""
hourly_profiles.py
Generate synthetic hourly generation and load shapes for 8,760 hours.
All profiles normalized to annual average = 1.0 (shapes only — MW and CF applied in Prompt 3).
"""

from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "Data" / "hourly_profiles"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N = 8760  # hours in a non-leap year


def hr(title=""):
    w = 76
    if title:
        pad   = (w - len(title) - 2) // 2
        right = w - pad - len(title) - 2
        print(f"\n{'═' * pad} {title} {'═' * right}")
    else:
        print("═" * w)


def normalize(arr):
    mean = arr.mean()
    return arr if mean == 0 else arr / mean


# ── Time index ────────────────────────────────────────────────────────────────
hour        = np.arange(N)
day_of_year = hour // 24 + 1   # 1 – 365
hour_of_day = hour % 24        # 0 – 23

_dim  = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_cdim = np.concatenate([[0], np.cumsum(_dim)])   # [0, 31, 59, 90, ..., 365]

# searchsorted side='left': day 31 → month 1, day 32 → month 2, etc.
month = np.searchsorted(_cdim, day_of_year, side="left")   # 1 – 12

hr("TIME INDEX")
print(f"\n  Hours: {N:,}  |  Days: {day_of_year.max()}  |  Months: {np.unique(month).tolist()}")
print(f"  Month boundaries (cumulative days): {_cdim.tolist()}")


# ══════════════════════════════════════════════════════════════════════════════
hr("1. SOLAR")
# ══════════════════════════════════════════════════════════════════════════════
# Day-length model for ~35°N: 10 hrs in winter, 15 hrs in summer (sine-based).
# Offset by 80 days so peak day-length aligns with summer solstice (~doy 172).
day_len  = 12.5 + 2.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
sunrise  = 12.0 - day_len / 2      # varies ~4.75 (summer) to ~7.25 (winter)
sunset   = 12.0 + day_len / 2
hctr     = hour_of_day + 0.5       # centre of each hourly slot

in_sun   = (hctr > sunrise) & (hctr < sunset)
solar    = normalize(np.where(
    in_sun,
    np.sin(np.pi * (hctr - sunrise) / day_len),   # bell curve, peak at solar noon
    0.0,
))

print(f"\n  Day-length range : {day_len.min():.1f} – {day_len.max():.1f} hrs")
print(f"  Night hours (0)  : {int((solar == 0).sum()):,}  of {N:,}  "
      f"({100 * (solar == 0).mean():.1f}%)")
print(f"  Peak value       : {solar.max():.4f}x annual average")


# ══════════════════════════════════════════════════════════════════════════════
hr("2. WIND_ONSHORE")
# ══════════════════════════════════════════════════════════════════════════════
# Diurnal: peaks at midnight (hour 0), troughs at noon — anti-correlated with solar.
w_diurnal  = 1.0 + 0.20 * np.cos(2 * np.pi * hour_of_day / 24)

# Seasonal: two peaks per year — spring (~doy 90) and fall (~doy 272).
# cos(4π·…) completes two cycles per year; peaks at doy=90 and doy≈272.
w_seasonal = 1.0 + 0.15 * np.cos(4 * np.pi * (day_of_year - 90) / 365)

# Smoothed random variability: 12-hr rolling window for temporal correlation.
_raw   = np.random.normal(0, 0.25, N)
_smth  = pd.Series(_raw).rolling(12, center=True, min_periods=1).mean().values
wind   = normalize(np.clip(w_diurnal * w_seasonal * (1.0 + _smth), 0.0, None))

print(f"\n  Diurnal swing  : ±20% (cos, peaks midnight)")
print(f"  Seasonal swing : ±15% (two-peak, spring/fall)")
print(f"  Smoothed noise : std ≈ {_smth.std():.3f}  (raw std=0.25, window=12h)")
print(f"  Final range    : {wind.min():.4f} – {wind.max():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
hr("3. FLAT  (nuclear / geothermal / CCS gas)")
# ══════════════════════════════════════════════════════════════════════════════
# 2-week planned maintenance outage starting April 1 (first 336 hrs of April).
# _cdim[3] = 90 = cumulative days Jan+Feb+Mar → hour 2160 = April 1, 00:00
_outage_start = int(_cdim[3]) * 24          # hour 2160
_outage_end   = _outage_start + 14 * 24     # hour 2496  (+336 hrs)

flat_raw                            = np.ones(N)
flat_raw[_outage_start:_outage_end] = 0.0
flat                                = normalize(flat_raw)

print(f"\n  Outage: hours {_outage_start:,} – {_outage_end - 1:,}  "
      f"(April 1–14,  {_outage_end - _outage_start} hrs)")
print(f"  Value outside outage: {flat[0]:.6f}  (slightly >1.0 to compensate for downtime)")
print(f"  Zero hours          : {int((flat == 0).sum())} hours  = 14 days ✓")


# ══════════════════════════════════════════════════════════════════════════════
hr("4. HYDRO_SEASONAL  (run-of-river)")
# ══════════════════════════════════════════════════════════════════════════════
# Cosine curve: peak ~April (doy 100), trough ~October (doy ~283).
h_seasonal        = 1.0 + 0.50 * np.cos(2 * np.pi * (day_of_year - 100) / 365)
_daily_var        = np.random.uniform(-0.05, 0.05, 365)   # ±5% per-day variation
_daily_var_hourly = np.repeat(_daily_var, 24)              # same value each hour of a day

hydro = normalize(np.clip(h_seasonal * (1.0 + _daily_var_hourly), 0.0, None))

print(f"\n  Seasonal base range: {h_seasonal.min():.3f} – {h_seasonal.max():.3f}")
print(f"  Per-day noise      : ±5% uniform")
print(f"  Final range        : {hydro.min():.4f} – {hydro.max():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
hr("5. MIXED  (50/50 solar + wind — Clearway undisclosed tech)")
# ══════════════════════════════════════════════════════════════════════════════
# Both solar and wind are already normalized to mean=1.0, so their average
# is also ≈1.0; we normalize again to guarantee it exactly.
mixed = normalize(0.5 * solar + 0.5 * wind)

print(f"\n  Blend: 50% solar + 50% wind_onshore")
print(f"  Final mean: {mixed.mean():.6f}  range: {mixed.min():.4f} – {mixed.max():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
hr("6. STORAGE_PAIRED  (Form Energy iron-air — placeholder)")
# ══════════════════════════════════════════════════════════════════════════════
# Dispatch logic requires the load profile to optimize against; deferred to Prompt 3.
# Placeholder flat=1.0 means it contributes its rated capacity every hour as a floor.
storage_paired = np.ones(N)

print("\n  Placeholder: 1.0 every hour.")
print("  Actual dispatch (charge/discharge vs paired wind+solar) will be modeled in Prompt 3.")


# ══════════════════════════════════════════════════════════════════════════════
hr("7. LOAD  (hyperscaler data center)")
# ══════════════════════════════════════════════════════════════════════════════
# +3% during business hours (8am–8pm = hour_of_day 8–19), -3% overnight.
# 12 hrs × 1.03 + 12 hrs × 0.97 = 24.0 → mean = 1.0 before normalization.
load = normalize(np.where((hour_of_day >= 8) & (hour_of_day < 20), 1.03, 0.97))

_biz   = load[(hour_of_day >= 8) & (hour_of_day < 20)].mean()
_night = load[(hour_of_day < 8)  | (hour_of_day >= 20)].mean()
print(f"\n  Business hours (8–19) avg : {_biz:.6f}")
print(f"  Overnight (0–7, 20–23) avg: {_night:.6f}")
print(f"  Peak-to-trough ratio       : {_biz / _night:.4f}x")


# ══════════════════════════════════════════════════════════════════════════════
hr("ASSEMBLING DATAFRAME")
# ══════════════════════════════════════════════════════════════════════════════
profiles_df = pd.DataFrame({
    "hour"           : hour,
    "month"          : month,
    "hour_of_day"    : hour_of_day,
    "day_of_year"    : day_of_year,
    "solar"          : np.round(solar,          6),
    "wind_onshore"   : np.round(wind,           6),
    "flat"           : np.round(flat,           6),
    "hydro_seasonal" : np.round(hydro,          6),
    "mixed"          : np.round(mixed,          6),
    "storage_paired" : np.round(storage_paired, 6),
    "load"           : np.round(load,           6),
})

all_path = OUT_DIR / "all_profiles.csv"
profiles_df.to_csv(all_path, index=False)
print(f"\n  Saved → {all_path.relative_to(ROOT)}")
print(f"  Shape : {profiles_df.shape[0]:,} rows × {profiles_df.shape[1]} columns")
print(f"  Columns: {list(profiles_df.columns)}")


# ══════════════════════════════════════════════════════════════════════════════
hr("SUMMARY STATISTICS")
# ══════════════════════════════════════════════════════════════════════════════
TECH = ["solar", "wind_onshore", "flat", "hydro_seasonal", "mixed", "storage_paired", "load"]

# Daytime = hours 8–19 (matches load profile business hours on line 156); nighttime = 0–7 and 20–23
day_mask   = (profiles_df["hour_of_day"] >= 8) & (profiles_df["hour_of_day"] < 20)
night_mask = ~day_mask

stats_rows = []
for col in TECH:
    s = profiles_df[col]
    stats_rows.append({
        "profile"        : col,
        "annual_avg"     : round(s.mean(),             4),
        "min"            : round(s.min(),              4),
        "max"            : round(s.max(),              4),
        "std_dev"        : round(s.std(),              4),
        "daytime_avg"    : round(s[day_mask].mean(),   4),   # hours 8–20
        "nighttime_avg"  : round(s[night_mask].mean(), 4),   # hours 0–7, 21–23
        "zero_hours"     : int((s == 0).sum()),
        "hours_above_2x" : int((s > 2.0).sum()),
    })

stats_df = pd.DataFrame(stats_rows)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)
print()
print(stats_df.to_string(index=False))

stats_path = OUT_DIR / "profile_summary.csv"
stats_df.to_csv(stats_path, index=False)
print(f"\n  Saved → {stats_path.relative_to(ROOT)}")


# ══════════════════════════════════════════════════════════════════════════════
hr("SHAPE VALIDATION")
# ══════════════════════════════════════════════════════════════════════════════
checks = []

# 1. All profiles normalize to annual average ≈ 1.0
for col in TECH:
    avg = profiles_df[col].mean()
    ok  = abs(avg - 1.0) <= 0.001
    checks.append((ok, f"{col:<20s}  annual_avg = {avg:.6f}"))

# 2. Solar is strictly zero at midnight (hour 0)
midnight_solar = profiles_df.loc[profiles_df["hour_of_day"] == 0, "solar"].mean()
ok = midnight_solar == 0.0
checks.append((ok, f"{'solar':20s}  midnight avg = {midnight_solar:.6f}  (expect 0.0)"))

# 3. Solar summer months stronger than winter months
s_summer = profiles_df.loc[profiles_df["month"].isin([6, 7, 8]),  "solar"].mean()
s_winter = profiles_df.loc[profiles_df["month"].isin([12, 1, 2]), "solar"].mean()
ok = s_summer > s_winter
checks.append((ok, f"{'solar':20s}  summer avg {s_summer:.4f} > winter avg {s_winter:.4f}"))

# 4. Wind stronger at deep-night (00:00–04:00) than at midday (10:00–16:00)
w_deep_night = profiles_df.loc[profiles_df["hour_of_day"] <= 3,
                               "wind_onshore"].mean()
w_midday     = profiles_df.loc[(profiles_df["hour_of_day"] >= 10) &
                               (profiles_df["hour_of_day"] <= 16),
                               "wind_onshore"].mean()
ok = w_deep_night > w_midday
checks.append((ok, f"{'wind_onshore':20s}  deep-night avg {w_deep_night:.4f} > midday avg {w_midday:.4f}"))

# 5. Wind spring/fall stronger than summer
w_spring = profiles_df.loc[profiles_df["month"].isin([3, 4, 5]),  "wind_onshore"].mean()
w_summer = profiles_df.loc[profiles_df["month"].isin([6, 7, 8]),  "wind_onshore"].mean()
w_fall   = profiles_df.loc[profiles_df["month"].isin([9, 10, 11]),"wind_onshore"].mean()
ok = (w_spring > w_summer) and (w_fall > w_summer)
checks.append((ok, f"{'wind_onshore':20s}  spring {w_spring:.4f} / fall {w_fall:.4f} > summer {w_summer:.4f}"))

# 6. Flat: April average lower than all other months (outage effect)
f_april = profiles_df.loc[profiles_df["month"] == 4, "flat"].mean()
f_other = profiles_df.loc[profiles_df["month"] != 4, "flat"].mean()
ok = f_april < f_other
checks.append((ok, f"{'flat':20s}  April avg {f_april:.4f} < other-months avg {f_other:.4f}"))

# 7. Hydro spring > fall
h_spring = profiles_df.loc[profiles_df["month"].isin([3, 4, 5]),  "hydro_seasonal"].mean()
h_fall   = profiles_df.loc[profiles_df["month"].isin([9, 10, 11]),"hydro_seasonal"].mean()
ok = h_spring > h_fall
checks.append((ok, f"{'hydro_seasonal':20s}  spring avg {h_spring:.4f} > fall avg {h_fall:.4f}"))

# 8. Load: business hours above overnight
l_biz   = profiles_df.loc[(profiles_df["hour_of_day"] >= 8) &
                           (profiles_df["hour_of_day"] < 20), "load"].mean()
l_night = profiles_df.loc[(profiles_df["hour_of_day"] < 8) |
                           (profiles_df["hour_of_day"] >= 20), "load"].mean()
ok = l_biz > l_night
checks.append((ok, f"{'load':20s}  business-hours avg {l_biz:.4f} > overnight avg {l_night:.4f}"))

print()
all_pass = True
for ok, msg in checks:
    status = "  OK  " if ok else "  FAIL"
    print(f"{status}  {msg}")
    if not ok:
        all_pass = False

hr()
if all_pass:
    print("  ALL CHECKS PASSED  —  profiles ready for hourly CFE matching in Prompt 3")
else:
    print("  ONE OR MORE CHECKS FAILED  —  review output above")
hr()
