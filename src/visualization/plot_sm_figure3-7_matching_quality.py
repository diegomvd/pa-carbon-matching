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
    'No Control': '#edc951',
    'Biomass': '#eb6841', 
    '+ Climate': '#cc2a36',
    '+ Topography':'#4f372d',
    '+ Remoteness' : '#00a0b0'
}

# Covariates to analyze
COVARIATES = [
    'biomass',
    'temp_baseline',
    'precip_baseline', 
    'temp_avg_anom',
    'precip_avg_anom',
    'temp_max_anom',
    'precip_max_anom',
    'elevation',
    'slope',
    'accessibility'
]

COVARIATE_LABELS = {
    'biomass': 'Biomass',
    'temp_baseline': 'Temp.\nbaseline',
    'precip_baseline': 'Precip.\nbaseline',
    'temp_avg_anom': 'Avg. temp.\nanomaly',
    'precip_avg_anom': 'Avg. precip.\nanomaly',
    'temp_max_anom': 'Max. temp.\nanomaly',
    'precip_max_anom': 'Max. precip.\nanomaly',
    'elevation' : 'Elevation',
    'slope': 'Terrain\nslope',
    'accessibility': 'Remoteness'
}

DESIGNATIONS = ['all_pas','national_parks','national_other','subnational','supranational']

DESIGNATION_LABELS = {
    'all_pas' : 'All designations',
    'national_parks':'National Parks',
    'national_other' : 'Other national',
    'subnational': 'Subnational',
    'supranational' : 'Supranational\n(Natura 2000 and UNESCO Biosphere Reserve)'
}

# Map scenario names to data prefixes
SCENARIO_MAP = {
    'No Control': '_no_control',
    'Biomass Only': '_biomass_only',
    'Climate + Biomass': '_climate_+_biomass',
    'Climate + Biomass + Topography' : '_climate_+_biomass_+_topography',
    'Full control': '_full_control'
}

# Collect data
print("\nExtracting pool-level data...")
plot_data = []

for designation in DESIGNATIONS:

    for scenario_name, prefix_raw in SCENARIO_MAP.items():
        print(f"  {scenario_name}...")

        prefix = designation + prefix_raw
        print(prefix)
        
        for cov in COVARIATES:
            # Get delta values for this covariate
            key_delta = f'{prefix}_pool_delta_{cov}_mean'
            key_nonpa = f'{prefix}_pool_nonpa_{cov}_mean'

            if (key_delta in results) and (key_nonpa in results):
                values_delta = results[key_delta]
                values_nonpa = results[key_nonpa]

                values = values_delta / abs(values_nonpa) * 100

                for val in values:
                    if not np.isnan(val):
                        if 'Topography' in scenario_name:
                            scenario_name_save = '+ Topography'
                        elif 'Climate' in scenario_name:
                            scenario_name_save = '+ Climate'
                        elif 'Biomass' in scenario_name:
                            scenario_name_save = 'Biomass'
                        elif 'Full' in scenario_name:
                            scenario_name_save = '+ Remoteness'
                        else:
                            scenario_name_save = scenario_name
                        plot_data.append({
                            'Designation': designation,
                            'Scenario': scenario_name_save,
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
for i,designation in enumerate(DESIGNATIONS):

    print("\nCreating figure...")
    fig, ax = plt.subplots(figsize=(6.7, 3.2), dpi=300)

    # Create boxplot
    sns.boxplot(data=df[df['Designation']==designation], x='Covariate', y='Delta_pct', hue='Scenario',
               palette=SCENARIO_COLORS, ax=ax, 
                linewidth=0.8, fliersize=2, width=0.6,showfliers=False)

    # Add horizontal line at 0
    ax.axhline(0, color='black', linestyle='--', linewidth=1., alpha=0.5, zorder=0)

    
    # Formatting
    ax.set_xlabel('Matching covariates', fontsize=8)
    ax.set_ylabel('Percentage difference (%)', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, zorder=0)

    # Legend
    ax.legend(title='Control scenario', fontsize=7, title_fontsize=8,
              loc='best', frameon=True, ncols = 2, fancybox=False)

    ax.set_title(DESIGNATION_LABELS[designation])
    
    # Rotate x-labels for readability
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha='center')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR + f'sm_figure{3+i}_matching_quality_{designation}.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(FIGURES_DIR + f'sm_figure{3+i}_matching_quality_{designation}.pdf', bbox_inches='tight', facecolor='white')

print("\nSM Figures S3-S7 saved!")
print("="*70)
