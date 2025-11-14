# Results Directory

This directory contains outputs from the PA effectiveness analysis.

## Main Results File

**`pa_effectiveness_matching_results.npz`** 
- Complete results from all scenarios and replicas
- Python format (load with `np.load()`)
- To convert to CSV/Parquet: run `python src/export_results.py`

## Exported Results (CSV/Parquet format)

### `pool_results.parquet` (main dataset)
Pool-level results. Each row = one matched PA/non-PA pair.

**Key columns:**
- `pa_type`: all_pas, national_parks, national_other, subnational, supranational
- `scenario`: no_control, biomass, biomass_climate, biomass_climate_topography, biomass_climate_topography_accessibility
- `replica`: 0-99
- `delta_slope_ols`: PA slope - non-PA slope (% per year)
- `pa_outperforms_ols`: True if PA slope > non-PA slope
- Covariate means for PA and non-PA pools (biomass, temperature, precipitation, etc.)

**Load in Python:**
```python
import pandas as pd
df = pd.read_parquet('pool_results.parquet')
```

**Load in R:**
```r
library(arrow)
df <- read_parquet('pool_results.parquet')
```

### `replica_summaries.csv`
Summary per replica (one row per PA type × scenario × replica).

**Key columns:**
- `effectiveness_pct_ols`: % of pools where PA outperforms non-PA
- `mean_delta_ols`: Mean slope difference (PA - non-PA)
- `cohens_d_ols`: Effect size

### `overall_statistics.csv`
Aggregated statistics across all replicas (one row per PA type × scenario).

**Key columns:**
- Effectiveness mean/std/CI
- t-test results (p-values)
- Number of pools and replicas

### `cluster_quality.parquet` or `.csv`
Cluster-level covariate balance metrics.

Shows how well each cluster balanced covariates between PA and non-PA groups.

### `cluster_quality_aggregated.csv`
Summary of cluster quality across all clusters per scenario.

### `raw_covariates.npz`
Pre-matching covariate distributions (PA vs non-PA, no controls).

Baseline distributions before any matching. Python format.

### `configuration.csv`
Analysis parameters (buffer size, cluster size, number of replicas, etc.).

## Scenarios Explained

- **no_control**: Random pairs (no matching)
- **biomass**: Match on biomass only
- **biomass_climate**: Add climate variables
- **biomass_climate_topography**: Add topography
- **biomass_climate_topography_accessibility**: Full controls

## Quick Examples

**Python - Get effectiveness by scenario:**
```python
import pandas as pd

df = pd.read_csv('overall_statistics.csv')
print(df[['pa_type', 'scenario', 'effectiveness_ols_mean']])
```

**R - Filter to National Parks with full controls:**
```r
df <- read_parquet('pool_results.parquet')
np_full <- df[df$pa_type == 'national_parks' & 
              df$scenario == 'biomass_climate_topography_accessibility', ]
mean(np_full$delta_slope_ols)
```

## File Sizes

- `pool_results.parquet`: ~100-200 MB (millions of rows)
- `replica_summaries.csv`: ~50-100 KB
- `overall_statistics.csv`: ~10 KB
- `cluster_quality`: varies (50 KB - 50 MB depending on format)

## Notes

- OLS and Theil-Sen results available (use `_ols` or `_theilsen` suffix)
- All slopes are relative (% per year)
- Missing values coded as NaN
