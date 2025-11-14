import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import geopandas as gpd
import seaborn as sns
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.patches import Polygon
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PA_BOUNDARIES_PATH, PA_DESIGNATION_CATEGORIES, PA_EXCLUSIONS, PENINSULAR_SPAIN_BOUNDARY_PATH, FIGURES_DIR, OUTPUT_PATH

print("="*80)
print("CREATING CONTEXT FIGURE WITH RIDGE PLOTS")
print("="*80)

# Colors - sophisticated cool tones
PA_COLOR = '#0a9396'      # Cool teal-green
NONPA_COLOR = '#e76f51'   # Earthy terracotta orange

# Load PA data
print("\nLoading PA data...")
pa_gdf = gpd.read_file(PA_BOUNDARIES_PATH)

# Filter out marine/wetland PAs
if 'FIGURA_LP' in pa_gdf.columns:
    pa_gdf = pa_gdf[~pa_gdf['FIGURA_LP'].isin(PA_EXCLUSIONS)].copy()

# FILTER TO PENINSULAR SPAIN ONLY (remove Canary Islands)

pa_gdf = pa_gdf.to_crs(epsg=4326)  # WGS84 for filtering

spain_gdf = gpd.read_file(PENINSULAR_SPAIN_BOUNDARY_PATH).to_crs(epsg=4326)

pa_gdf = pa_gdf[pa_gdf.intersects(spain_gdf.geometry[0])]

pa_gdf = pa_gdf.to_crs(epsg=25830)  # Back to ETRS89 UTM 30N

print(f"Total PAs (peninsular only): {len(pa_gdf)}")

# Classify PAs by designation
pa_gdf['designation_category'] = 'Other'
for category, figura_list in PA_DESIGNATION_CATEGORIES.items():
    mask = pa_gdf['FIGURA_LP'].isin(figura_list)
    pa_gdf.loc[mask, 'designation_category'] = category

# Colors for categories (for control scenarios)
CATEGORY_COLORS = {
    'National_Parks': '#DA4D80',
    'National_Other': '#8DC393',
    'Subnational': '#A465DE',
    'Supranational': '#EEE290'
}


# Main text covariates only (biomass + climate, no topography/accessibility)
COVARIATES = [
    'biomass',
    'temp_baseline', 
    'precip_baseline',
    'temp_avg_anom', 
    'precip_avg_anom',
    'temp_max_anom',
    'precip_max_anom'
]

COV_LABELS = {
    'biomass': 'Biomass 2017',
    'temp_baseline': 'Temp. baseline',
    'precip_baseline': 'Precip. baseline',
    'temp_avg_anom': 'Avg. temp. anomaly',
    'precip_avg_anom': 'Avg. precip. anomaly',
    'temp_max_anom': 'Max. temp. anomaly',
    'precip_max_anom': 'Max. precip. anomaly'
}

# Create figure - adjusted height ratios for ridge plots
fig = plt.figure(figsize=(6.7, 8.5), dpi=300)
#gs = gridspec.GridSpec(nrows=3, ncols=2, height_ratios=[1.5, 1.2, 2.5], width_ratios=[2, 1], 
 #                     hspace=0.35, wspace=0.3)

gs = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[1, 1], 
                      hspace=0.3)

gs_bottom = gridspec.GridSpecFromSubplotSpec(nrows=1, ncols=2, subplot_spec=gs[1], width_ratios = [1,4], wspace = 0.2)
gs_top = gridspec.GridSpecFromSubplotSpec(nrows=1, ncols=2, subplot_spec=gs[0], width_ratios = [2,1], wspace = 0.3)
gs_top_right = gridspec.GridSpecFromSubplotSpec(nrows=2, ncols=1, subplot_spec=gs_top[1],
                    height_ratios = [1,1.2], hspace = 0.3
                    )

# ============================================================================
# Panel A: Map with cartopy
# ============================================================================
ax_map = fig.add_subplot(gs_top[0], projection=ccrs.UTM(30))
print("\nCreating Panel A: Map...")

if spain_gdf.crs != ccrs.UTM(30):
    spain_gdf = spain_gdf.to_crs(epsg=25830)  # UTM 30N
spain_gdf.plot(ax=ax_map, color='lightgray', edgecolor='none', 
              transform=ccrs.UTM(30), alpha=1.0, zorder=0)

# Plot PAs colored by category
for category, color in CATEGORY_COLORS.items():
    subset = pa_gdf[pa_gdf['designation_category'] == category]
    if len(subset) > 0:
        subset.plot(ax=ax_map, color=color, edgecolor='none', 
                   transform=ccrs.UTM(30), linewidth=0.25, alpha=1.0, 
                   label=category.replace('_', ' '))

# Add features
ax_map.coastlines(resolution='10m', color='darkgray', linewidth=0.5)
ax_map.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='darkgray')
#ax_map.add_feature(cfeature.LAND, color='lightgray')

# Add gridlines with lat/lon labels
gl = ax_map.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
ax_map.set_extent([-9.5, 3, 35.95, 44], crs=ccrs.PlateCarree())
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 8}
gl.ylabel_style = {'size': 8}

bounds = pa_gdf.to_crs(epsg=4326).total_bounds
#ax_map.set_extent([bounds[0], bounds[2], bounds[1], bounds[3]], crs=ccrs.UTM(30))
ax_map.set_title('A', fontsize=10, loc='left', weight='bold', pad=10)
ax_map.spines['geo'].set_visible(False)

# ============================================================================
# Panel B: Stacked bar (vertical)
# ============================================================================
ax_area = fig.add_subplot(gs_top_right[0])
print("Creating Panel B: Area composition...")

area_by_category = pa_gdf.groupby('designation_category')['AREA_HA'].sum()*0.000001
area_by_category = area_by_category[area_by_category.index.isin(CATEGORY_COLORS.keys())]
area_by_category = area_by_category.sort_values(ascending=False)

total_area=0    
for category in area_by_category.index:
    total_area += area_by_category[category]

# Create vertical stacked bar
bottom = 0
for category in area_by_category.index:
    height = area_by_category[category]
    ax_area.bar(0, height, bottom=bottom, color=CATEGORY_COLORS[category], 
    edgecolor='black', width=0.13, linewidth=0.5, label=category.replace('_', ' '), alpha=0.8)
    bottom += height
    pct_area = area_by_category[category] / total_area * 100
    if category in ['Supranational', 'National_Other']:
        ax_area.annotate(f'{int(np.round(pct_area))}%', xy= (0.1,bottom - 0.75*height), fontsize=8)
    elif category in ['Subnational']:
        ax_area.annotate(f'{int(np.round(pct_area))}%', xy= (0.1,bottom - 0.85*height), fontsize=8)
    else: 
        ax_area.annotate(f'{int(np.round(pct_area))}%', xy= (0.1,bottom - 0.25*height), fontsize=8)
ax_area.set_xlim([-0.1, 0.5])
ax_area.set_ylabel('Total area (Mha)', fontsize=8)
ax_area.set_xticks([])
ax_area.set_ylim([0, bottom * 1.1])
ax_area.set_title('B', fontsize=10, loc='left', weight='bold')
ax_area.spines['top'].set_visible(False)
ax_area.spines['right'].set_visible(False)
ax_area.spines['bottom'].set_visible(False)
ax_area.tick_params(labelsize=8)
ax_area.legend(fontsize=8, loc='upper right', bbox_to_anchor=(-0.5, -1.6), ncols = 2,frameon=False)

# ============================================================================
# Panel C: Size distributions (no outliers)
# ============================================================================
ax_size = fig.add_subplot(gs_top_right[1])
print("Creating Panel C: Size distributions...")

size_data = []
categories_ordered = ['National_Parks', 'National_Other', 'Subnational', 'Supranational']
for category in categories_ordered:
    subset = pa_gdf[pa_gdf['designation_category'] == category]
    if len(subset) > 0:
        for area in subset['AREA_HA']:
            size_data.append({'Category': category.replace('_', '\n'), 'Area': area})

size_df = pd.DataFrame(size_data)
palette_desaturated = [plt.cm.colors.to_rgb(CATEGORY_COLORS[cat]) for cat in categories_ordered]
palette_desaturated = [tuple(0.8 * c + 0.2 for c in rgb) for rgb in palette_desaturated]

sns.boxplot(data=size_df, x='Category', y='Area', hue='Category', palette=palette_desaturated, 
           ax=ax_size, linewidth=0.8, showfliers=False, legend=False)
ax_size.set_yscale('log')
ax_size.set_ylabel('PA area (ha, log scale)', fontsize=8)
ax_size.set_xlabel('', fontsize=8)
ax_size.set_title('C', fontsize=10, loc='left', weight='bold')
ax_size.spines['top'].set_visible(False)
ax_size.spines['right'].set_visible(False)
ax_size.tick_params(labelsize=7)
ax_size.grid(axis='y', alpha=0.3)
plt.setp(ax_size.xaxis.get_majorticklabels(), rotation=45, ha='right')

# ============================================================================
# Panel D: Ridge plots of covariate distributions
# ============================================================================
ax_ridge = fig.add_subplot(gs_bottom[1])
print("Creating Panel D: Ridge plots...")

# Prepare data for ridge plots
ridge_data = []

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
ax_ridge.set_title('D', fontsize=10, loc='left', weight='bold')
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
ax_ridge.legend(handles=legend_elements, loc='upper right', fontsize=8, frameon=False, bbox_to_anchor=(0.32,1.1))

# Save figure
plt.savefig(FIGURES_DIR + 'figure1_context.png', dpi=300, bbox_inches='tight')
plt.savefig(FIGURES_DIR + 'figure1_context.pdf', bbox_inches='tight')
print("\nContext figure with ridge plots saved!")
print("="*80)