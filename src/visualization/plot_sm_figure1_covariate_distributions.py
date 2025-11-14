import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import FIGURES_DIR, OUTPUT_PATH

PA_COLOR = '#0a9396'      # Cool teal-green
NONPA_COLOR = '#e76f51'   # Earthy terracotta orange

print("Creating Ridge plots...")

# Prepare data for ridge plots
ridge_data = []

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

COV_LABELS = {
    'biomass': 'Biomass 2017',
    'temp_baseline': 'Temp. baseline',
    'precip_baseline': 'Precip. baseline',
    'temp_avg_anom': 'Avg. temp. anomaly',
    'precip_avg_anom': 'Avg. precip. anomaly',
    'temp_max_anom': 'Max. temp. anomaly',
    'precip_max_anom': 'Max. precip. anomaly',
    'elevation' : 'Elevation',
    'slope' : 'Slope',
    'accessibility' : 'Remoteness'
}

# Create figure - adjusted height ratios for ridge plots
fig = plt.figure(figsize=(6.7, 4), dpi=300)
gs = gridspec.GridSpec(nrows=1, ncols=2, wspace=0.3, width_ratios=[1,4])
ax_ridge = fig.add_subplot(gs[1])

results = np.load(OUTPUT_PATH)

for cov in COVARIATES:
    # Load PA and non-PA raw values
    pa_values = results[f'raw_{cov}_pa']
    nonpa_values = results[f'raw_{cov}_nonpa']

    pa_values = pa_values[~np.isnan(pa_values)]
    nonpa_values = nonpa_values[~np.isnan(nonpa_values)]
    
    # Combine for z-score calculation
    all_values = np.concatenate([pa_values, nonpa_values])
    mean_val = np.mean(all_values)
    std_val = np.std(all_values)
    
    # Standardize (z-scores)
    if std_val > 0:
        pa_z = (pa_values - mean_val) / std_val
        nonpa_z = (nonpa_values - mean_val) / std_val
    else:
        pa_z = pa_values * 0
        nonpa_z = nonpa_values * 0
    
    ridge_data.append({
        'covariate': cov,
        'label': COV_LABELS[cov],
        'pa_z': pa_z,
        'nonpa_z': nonpa_z
    })

# Create manual ridge plots (simpler than ridgeplot library)
n_covs = len(ridge_data)
y_positions = np.arange(n_covs)
ridge_height = 0.7  # Height of each ridge

# Set x-axis limits based on data
x_min, x_max = -3, 3

for i, data in enumerate(reversed(ridge_data)):  # Reverse for top-to-bottom
    y_pos = i
    
    # Create KDE for both distributions
    x_range = np.linspace(x_min, x_max, 200)
    
    # PA distribution
    if len(data['pa_z']) > 10:
        kde_pa = stats.gaussian_kde(data['pa_z'])
        density_pa = kde_pa(x_range)
        # Normalize to ridge height
        density_pa = density_pa / density_pa.max() * ridge_height
        
        # Fill
        ax_ridge.fill_between(x_range, y_pos, y_pos + density_pa, 
                             color=PA_COLOR, alpha=0.6, linewidth=0)
        # Outline
        ax_ridge.plot(x_range, y_pos + density_pa, color=PA_COLOR, 
                     linewidth=1.0, alpha=0.9)
    
    # Non-PA distribution
    if len(data['nonpa_z']) > 10:
        kde_nonpa = stats.gaussian_kde(data['nonpa_z'])
        density_nonpa = kde_nonpa(x_range)
        # Normalize to ridge height
        density_nonpa = density_nonpa / density_nonpa.max() * ridge_height
        
        # Fill
        ax_ridge.fill_between(x_range, y_pos, y_pos + density_nonpa, 
                             color=NONPA_COLOR, alpha=0.6, linewidth=0)
        # Outline
        ax_ridge.plot(x_range, y_pos + density_nonpa, color=NONPA_COLOR, 
                     linewidth=1.0, alpha=0.9)
    
    # Baseline
    ax_ridge.plot([x_min, x_max], [y_pos, y_pos], color='gray', 
                 linewidth=0.5, alpha=0.5)

# Formatting
ax_ridge.set_yticks(y_positions)
ax_ridge.set_yticklabels([data['label'] for data in reversed(ridge_data)], fontsize=7)
ax_ridge.set_xlabel('Standardized values (z-scores)', fontsize=8)
ax_ridge.set_xlim([x_min, x_max])
ax_ridge.set_ylim([-0.5, n_covs - 0.3])
ax_ridge.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
#ax_ridge.set_title('D', fontsize=10, loc='left', weight='bold')
ax_ridge.spines['top'].set_visible(False)
ax_ridge.spines['right'].set_visible(False)
ax_ridge.spines['left'].set_visible(False)
ax_ridge.spines['bottom'].set_visible(True)
ax_ridge.tick_params(labelsize=8, left=False)
ax_ridge.grid(axis='x', alpha=0.3)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=PA_COLOR, alpha=0.6, label='PA'),
    Patch(facecolor=NONPA_COLOR, alpha=0.6, label='Non-PA')
]
ax_ridge.legend(handles=legend_elements, loc='upper right', fontsize=8, frameon=False, bbox_to_anchor=(0.92,1.1))

# Save figure
plt.savefig(FIGURES_DIR + 'sm_figure1_covariate_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig(FIGURES_DIR + 'sm_figure1_covariate_distribution.pdf', bbox_inches='tight')
print("\nSM Figure 1 saved.")
print("="*80)
