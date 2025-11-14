import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_PATH, FIGURES_DIR

# Load data
data = np.load(OUTPUT_PATH, allow_pickle=True)

# Define order and labels
PA_TYPES = ['all_pas', 'national_parks', 'national_other', 'subnational', 'supranational']
PA_LABELS = ['All PAs', 'National\nParks', 'National\nOther', 'Subnational', 'Supranational']

SCENARIOS = ['no_control', 'biomass_only', 'climate_+_biomass', 
             'climate_+_biomass_+_topography', 'full_control']
SCENARIO_LABELS = ['No control', 'Biomass', '+ Climate', 
                   '+ Topography', '+ Remoteness']

# Color gradient
COLORS = ['#edc951', '#eb6841', '#cc2a36', '#4f372d', '#00a0b0']

# Figure setup
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 5), dpi=300)

# Calculate bar positions
n_pas = len(PA_TYPES)
n_scenarios = len(SCENARIOS)
bar_width = 0.15
x_positions = np.arange(n_pas)

# Panel A: Effectiveness
# Panel A: Effectiveness
for i, scenario in enumerate(SCENARIOS):
    x_offset = (i - n_scenarios/2 + 0.5) * bar_width
    
    means = []
    ci_lower_errs = []
    ci_upper_errs = []
    
    for pa_type in PA_TYPES:
        mean_key = f"{pa_type}_{scenario}_overall_effectiveness_ts_mean"
        ci_lower_key = f"{pa_type}_{scenario}_overall_effectiveness_ts_ci_95_lower"
        ci_upper_key = f"{pa_type}_{scenario}_overall_effectiveness_ts_ci_95_upper"
        
        if mean_key in data and ci_lower_key in data and ci_upper_key in data:
            means.append(data[mean_key][0])
            ci_lower = data[ci_lower_key][0]
            ci_upper = data[ci_upper_key][0]
            ci_lower_errs.append(data[mean_key][0] - ci_lower)
            ci_upper_errs.append(ci_upper - data[mean_key][0])
        else:
            means.append(np.nan)
            ci_lower_errs.append(0)
            ci_upper_errs.append(0)

    errors = np.array([ci_lower_errs, ci_upper_errs])
            
    ax1.bar(x_positions + x_offset, means, bar_width, 
            yerr=errors, capsize=2, color=COLORS[i], 
            edgecolor='black', linewidth=0.5, label=SCENARIO_LABELS[i])

ax1.axhline(50, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax1.set_ylabel('PA Effectiveness (%)', fontsize=9)
ax1.set_xticks(x_positions)
ax1.set_xticklabels(PA_LABELS, fontsize=8)
ax1.set_ylim(20, 90)
ax1.legend(fontsize=8, ncol=2, loc='upper right', bbox_to_anchor=(1.0,1.15), frameon=False)
ax1.set_title('A', fontsize=10, loc='left', weight='bold')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.tick_params(labelsize=8)
ax1.grid(axis='y', alpha=0.3)

# Panel B: Delta Slope
for i, scenario in enumerate(SCENARIOS):
    x_offset = (i - n_scenarios/2 + 0.5) * bar_width
    
    means = []
    ci_lower_errs = []
    ci_upper_errs = []
    
    for pa_type in PA_TYPES:
        mean_key = f"{pa_type}_{scenario}_overall_delta_slope_ts_mean"
        ci_lower_key = f"{pa_type}_{scenario}_overall_delta_slope_ts_ci_95_lower"
        ci_upper_key = f"{pa_type}_{scenario}_overall_delta_slope_ts_ci_95_upper"
        
        if mean_key in data and ci_lower_key in data and ci_upper_key in data:
            mean = data[mean_key][0]
            ci_lower = data[ci_lower_key][0]
            ci_upper = data[ci_upper_key][0]
            
            means.append(mean)
            ci_lower_errs.append(mean - ci_lower)
            ci_upper_errs.append(ci_upper - mean)
        else:
            means.append(np.nan)
            ci_lower_errs.append(0)
            ci_upper_errs.append(0)
    
    errors = np.array([ci_lower_errs, ci_upper_errs])
    
    ax2.scatter(x_positions + x_offset, means, s=30, 
               color=COLORS[i], linewidth=0.5, 
               marker='o', zorder=3)
    ax2.errorbar(x_positions + x_offset, means, yerr=errors, 
                fmt='none', color=COLORS[i], capsize=2, linewidth=1)

ax2.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax2.set_ylabel('Δ Slope (% per year)', fontsize=9)
ax2.set_xticks(x_positions)
ax2.set_xticklabels(PA_LABELS, fontsize=8)
ax2.set_title('B', fontsize=10, loc='left', weight='bold')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.tick_params(labelsize=8)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR + 'sm_figure2_effectiveness.png', dpi=300, bbox_inches='tight')
plt.savefig(FIGURES_DIR + 'sm_figure2_effectiveness.pdf', bbox_inches='tight')
print("SM Figure S2 saved!")
