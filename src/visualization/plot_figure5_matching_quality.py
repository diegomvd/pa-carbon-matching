#!/usr/bin/env python3
"""
Figure 5: Matching quality assessment (Main text - All_PAs only)

Boxplot showing distribution of covariate median differences (PA - non-PA)
across matched pools for three control scenarios.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_PATH, FIGURES_DIR

print("="*70)
print("CREATING FIGURE 5: MATCHING QUALITY (ALL PAs)")
print("="*70)

# Load results
print("\nLoading results...")
results = np.load(OUTPUT_PATH)

# Control scenario colors (from project)
SCENARIO_COLORS = {
    'No Control': '#FFE497',
    'Biomass': '#9FD2E8', 
    'Biomass+Climate': '#3d9cc6'
}

# Covariates to analyze
COVARIATES = [
    'biomass',
    'temp_baseline',
    'precip_baseline', 
    'temp_avg_anom',
    'precip_avg_anom',
    'temp_max_anom',
    'precip_max_anom'
]

COVARIATE_LABELS = {
    'biomass': 'Biomass',
    'temp_baseline': 'Temp.\nbaseline',
    'precip_baseline': 'Precip.\nbaseline',
    'temp_avg_anom': 'Avg. temp.\nanomaly',
    'precip_avg_anom': 'Avg. precip.\nanomaly',
    'temp_max_anom': 'Max. temp.\nanomaly',
    'precip_max_anom': 'Max. precip.\nanomaly'
}

# Map scenario names to data prefixes
SCENARIO_MAP = {
    'No Control': 'all_pas_no_control',
    'Biomass': 'all_pas_biomass_only',
    'Biomass+Climate': 'all_pas_climate_+_biomass'
}

# Collect data
print("\nExtracting pool-level data...")
plot_data = []

for scenario_name, prefix in SCENARIO_MAP.items():
    print(f"  {scenario_name}...")
    
    for cov in COVARIATES:
        # Get delta values for this covariate
        key_delta = f'{prefix}_pool_delta_{cov}_mean'
        key_nonpa = f'{prefix}_pool_nonpa_{cov}_mean'

        if key_delta in results:
            values_delta = results[key_delta]
            values_nonpa = results[key_nonpa]

            values = values_delta / abs(values_nonpa) * 100
            for val in values:
                if not np.isnan(val):
                    plot_data.append({
                        'Scenario': scenario_name,
                        'Covariate': COVARIATE_LABELS[cov],
                        'Delta_pct': val 
                    })
        else:
            print(f"    Warning: {key} not found")

df = pd.DataFrame(plot_data)
print(f"\nTotal data points: {len(df):,}")
print(f"Scenarios: {df['Scenario'].nunique()}")
print(f"Covariates: {df['Covariate'].nunique()}")

# Create figure
print("\nCreating figure...")
fig, ax = plt.subplots(figsize=(6.7, 3.2), dpi=300)

# Create boxplot
sns.boxplot(data=df, x='Covariate', y='Delta_pct', hue='Scenario',
           palette=SCENARIO_COLORS, ax=ax, 
            linewidth=0.8, fliersize=2, width=0.6,showfliers=False)

# Add horizontal line at 0
ax.axhline(0, color='black', linestyle='--', linewidth=1., alpha=0.5, zorder=0)

# Formatting
ax.set_xlabel('Matching covariates', fontsize=8)
ax.set_ylabel('Percentage difference (%)', fontsize=8)
ax.tick_params(labelsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3, zorder=0)

# Legend
ax.legend(title='Control scenario', fontsize=8, title_fontsize=8,
         loc='best', frameon=True, fancybox=False)

# Rotate x-labels for readability
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha='center')

plt.tight_layout()
plt.savefig(FIGURES_DIR + 'figure5_matching_quality.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(FIGURES_DIR + 'figure5_matching_quality.pdf', bbox_inches='tight', facecolor='white')

print("\nFigure 5 (main) saved!")
print("="*70)
