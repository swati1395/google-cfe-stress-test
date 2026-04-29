# Google US CFE Portfolio Stress Test

An external stress test of Google's US clean energy portfolio under three GHG Protocol Scope 2 accounting methodologies, across all 11 US Cloud regions, for 2024, 2027, and 2030. The analysis finds that Google's portfolio achieves 76.8% carbon-free energy (CFE) under hourly + locational matching in 2030, with 4 of 11 regions meeting the 90% target. Northern Virginia, Google's largest US cluster, reaches 89.8% — missing 90% by just 9,785 MWh.

**Interactive Tool:** [google-cfe-stress-test.lovable.app](https://google-cfe-stress-test.lovable.app) *(link to be updated after deployment)*

---

## Overview

The GHG Protocol is consulting on updates to its Scope 2 Guidance that would shift corporate clean energy accounting from annual to hourly matching. This analysis models the impact on Google's US portfolio under three scenarios:

- **Scenario A (Annual Matching):** Current standard. Total clean energy over the year divided by total load. Surplus solar during the day offsets nighttime consumption.
- **Scenario B (Hourly Matching):** Proposed Scope 2 update. Each hour scored independently. Surplus at noon cannot cover midnight gaps.
- **Scenario C (Hourly + Locational):** Google's own 24/7 CFE target. Clean energy must be generated on the same sub-regional grid as the data center.

## Key Findings

**1. Four of eleven regions meet the 90% target under Scenario C (2030):** Iowa (100%), Texas (100%), Oregon (93.1%), and Nevada (92.6%). Oregon achieves this entirely from grid hydro with zero named Google deals.

**2. Virginia misses 90% by 9,785 MWh:** Despite $2.6B+ in contracted capacity (Brookfield hydro, Energix solar, Clearway wind), Northern Virginia reaches 89.8% under Scenario C. One additional firm clean deal would close the gap.

**3. Firm clean energy is disproportionately valuable:** Nevada's three Fervo geothermal deals (268.5 MW) improve CFE by 58 percentage points. Achieving the same improvement with solar alone would require ~1,500 MW due to nighttime zero-output hours.

**4. The US-wide gap to 90% is 4.97 TWh, costing $375M/yr to close** under an optimal blend strategy (50% solar+wind, 50% firm clean). Seven of eleven regions need additional procurement.

## Methodology

Implements Google's published CFE formula from their February 2021 methodology paper:

```
CFE%(h) = [Contracted CFE(h) + Consumed Grid CFE(h)] / Load(h)
```

Where Contracted CFE = min(Load, Google PPA generation) per hour, and Consumed Grid CFE = residual load x hourly grid carbon-free share. Excess contracted generation is clipped per hour and not carried forward.

## Data Sources

| Data | Source | URL |
|------|--------|-----|
| Baseline CFE% (11 regions) | Google Cloud Sustainability | [cloud.google.com/sustainability/region-carbon](https://cloud.google.com/sustainability/region-carbon) |
| CFE Methodology | Google 24/7 CFE Paper (Feb 2021) | [sustainability.google/reports/24x7-carbon-free-energy-methodologies-metrics](https://sustainability.google/reports/24x7-carbon-free-energy-methodologies-metrics/) |
| Deal Inventory (25 deals) | Company press releases, SEC filings | See deal CSV for individual sources |
| Grid CFE Hourly Profiles | EIA Form 930 (2024) | [eia.gov/electricity/gridmonitor](https://www.eia.gov/electricity/gridmonitor/) |
| Capacity Factors | LBNL, NREL ATB, EIA | [emp.lbl.gov](https://emp.lbl.gov/), [atb.nrel.gov](https://atb.nrel.gov/) |
| 24/7 CFE Research | Princeton ZERO Lab (Riepin, Jenkins, Swezey, Brown) | Joule, February 2025 |

## Repository Structure

```
google-cfe-stress-test/
├── analysis/
│   ├── portfolio_loader.py      # Loads and validates deal + CFE data
│   ├── hourly_profiles.py       # Generates technology hourly profiles
│   ├── scenarios.py             # Runs 3 scenarios x 11 regions x 3 years
│   ├── eia_grid_cfe.py          # Calculates grid CFE from EIA Form 930
│   ├── gap_analysis.py          # Cost-to-close under 3 strategies
│   ├── generate_charts.py       # Produces 5 summary charts
│   └── validate_final.py        # 8-point end-to-end validation
├── data/
│   ├── google_published_cfe_2024.csv
│   ├── google_us_portfolio_deals.csv
│   └── hourly_profiles/
│       ├── all_profiles.csv     # 8,760-hour technology profiles
│       └── grid_cfe_profiles.csv # 8,760-hour grid CFE from EIA data
├── output/
│   ├── results.json             # Full scenario results
│   ├── results.csv              # Tabular results
│   ├── gap_analysis.csv         # Cost-to-close by region
│   └── charts/                  # 5 publication-ready PNGs
└── README.md
```

## Assumptions and Limitations

- Deal inventory captures ~7-8 GW of Google's 17.3 GW North American portfolio. Older undisclosed deals (2010-2022) are not modeled.
- US data center load estimated at 21 TWh (2024), derived from Google's 30.8 TWh global consumption. Regional load distribution estimated from known data center footprint.
- Grid CFE profiles calculated from actual EIA Form 930 hourly generation data (2024). Carbon-free includes nuclear, hydro, solar, wind, and other renewables.
- Scenario C applies a simplified 5% cross-state locational penalty, not full nodal analysis.
- This is an external analysis using public data. It does not replicate Google's internal portfolio accounting. All findings are directional estimates aligned with Google's published methodology framework.

## References

- Google. "24/7 Carbon-Free Energy: Methodologies and Metrics." February 2021.
- Riepin, Jenkins, Swezey, Brown. "24/7 carbon-free electricity matching accelerates adoption of advanced clean energy technologies." Joule, February 2025.
- EnergyTag. Granular Certificate Standard. [energytag.org](https://energytag.org)
- U.S. Energy Information Administration. Form EIA-930, Hourly Electric Grid Monitor.

---

Built by Swati Gupta | Energy Market Analyst | April 2026

*External analysis using public data and documented assumptions. Does not represent Google's internal portfolio accounting.*
