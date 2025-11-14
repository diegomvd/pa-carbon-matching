#!/usr/bin/env python3
"""
Figure 3: Overview of biomass changes in Spain

A) Map of AGB change rates with PA boundaries (UTM 30)
B) Total biomass trajectories (PA vs non-PA)
C) Biomass density trajectories (PA vs non-PA)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap
from rasterio.features import geometry_mask
import rasterio
import warnings
import seaborn as sns
warnings.filterwarnings('ignore')

# Import existing functions
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PA_BOUNDARIES_PATH, PA_EXCLUSIONS, PENINSULAR_SPAIN_BOUNDARY_PATH, RELATIVE_SLOPES_PATH, FIGURES_DIR
from dataloaders import load_biomass_timeseries

# Colors
PA_COLOR = '#0a9396'      # Cool teal-green
NONPA_COLOR = '#e76f51'   # Earthy terracotta orange

print("="*70)
print("CREATING FIGURE 3: BIOMASS CHANGES OVERVIEW")
print("="*70)

# ============================================================================
# LOAD DATA
# ============================================================================
print("\nLoading pre-calculated slopes...")
with rasterio.open(RELATIVE_SLOPES_PATH) as src:
    slopes = src.read(1).astype(np.float32)
    slopes_profile = src.profile.copy()
    if src.nodata is not None:
        slopes = np.where(slopes == src.nodata, np.nan, slopes)

print(f"Slopes shape: {slopes.shape}")
print(f"Valid slope pixels: {np.sum(~np.isnan(slopes)):,}")
print(f"Slope range: {np.nanmin(slopes):.3f} to {np.nanmax(slopes):.3f} % per year")

print("\nLoading biomass time series...")
biomass_stack, biomass_profile = load_biomass_timeseries()
years = np.arange(2017, 2017 + biomass_stack.shape[0])
print(f"Years: {years}")

print("\nLoading PA data...")
pa_gdf = gpd.read_file(PA_BOUNDARIES_PATH)

# Filter out marine/wetland PAs
if 'FIGURA_LP' in pa_gdf.columns:
    pa_gdf = pa_gdf[~pa_gdf['FIGURA_LP'].isin(PA_EXCLUSIONS)].copy()
    print(f"After exclusions: {len(pa_gdf)} PAs")

# Filter to peninsular Spain
pa_gdf = pa_gdf.to_crs(epsg=4326)
spain_gdf = gpd.read_file(PENINSULAR_SPAIN_BOUNDARY_PATH).to_crs(epsg=4326)
pa_gdf = pa_gdf[pa_gdf.intersects(spain_gdf.geometry[0])]
pa_gdf = pa_gdf.to_crs(epsg=25830)
print(f"Peninsular PAs: {len(pa_gdf)}")

# Create PA mask
print("\nCreating PA mask...")
pa_mask = geometry_mask(
    pa_gdf.geometry,
    transform=biomass_profile['transform'],
    invert=True,
    out_shape=(biomass_profile['height'], biomass_profile['width'])
)
print(f"PA pixels: {np.sum(pa_mask):,}")
print(f"Non-PA pixels: {np.sum(~pa_mask):,}")

# ============================================================================
# CALCULATE TRAJECTORIES
# ============================================================================
print("\nCalculating trajectories...")
n_years = biomass_stack.shape[0]
pa_total = np.zeros(n_years)
pa_density = np.zeros(n_years)
nonpa_total = np.zeros(n_years)
nonpa_density = np.zeros(n_years)


for t in range(n_years):
    biomass_t = biomass_stack[t]
    
    # PA
    pa_values = biomass_t[pa_mask & ~np.isnan(biomass_t)]
    if len(pa_values) > 0:
        pa_total[t] = np.sum(pa_values)
        pa_density[t] = np.mean(pa_values)
    
    # Non-PA
    nonpa_values = biomass_t[~pa_mask & ~np.isnan(biomass_t)]
    if len(nonpa_values) > 0:
        nonpa_total[t] = np.sum(nonpa_values)
        nonpa_density[t] = np.mean(nonpa_values)

pa_change = [(total_y-pa_total[0])/pa_total[0]*100 for total_y in pa_total]
nonpa_change = [(total_y-nonpa_total[0])/nonpa_total[0]*100 for total_y in nonpa_total]

print(f"PA: {pa_total[0]/1e6:.2f} to {pa_total[-1]/1e6:.2f} Mt")
print(f"Non-PA: {nonpa_total[0]/1e6:.2f} to {nonpa_total[-1]/1e6:.2f} Mt")

# ============================================================================
# CREATE FIGURE
# ============================================================================
print("\nCreating figure...")
fig = plt.figure(figsize=(6.7, 3.8), dpi=300)

# Main gridspec: 2 columns, 1 row
gs_main = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[2, 1], wspace=0.4)

# Left: Map
raster_crs = ccrs.UTM(30)
ax_map = fig.add_subplot(gs_main[0], projection=raster_crs)

# Right: Nested gridspec for trajectories (2 rows)
gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[1], hspace=0.3)
ax_density = fig.add_subplot(gs_right[0])
ax_change = fig.add_subplot(gs_right[1])

# ============================================================================
# PANEL A: MAP
# ============================================================================
print("Plotting map...")

# Colorbar limits
valid_slopes = slopes[~np.isnan(slopes)]
p5 = np.percentile(valid_slopes, 5)
p95 = np.percentile(valid_slopes, 95)
vmax = min(max(abs(p5), abs(p95)), 3)
vmin = -vmax

# Diverging colormap
colors = ['#d73027', '#fc8d59', '#fee090', '#ffffff', '#e0f3f8', '#91bfdb', '#4575b4']
cmap = LinearSegmentedColormap.from_list('agb_change', colors, N=100)
cmap = sns.diverging_palette(10, 240, s=80, l=75, as_cmap=True)

#sns.diverging_palette(20, 220, as_cmap=True)#sns.color_palette("vlag_r", as_cmap=True)

# Calculate extent from slopes raster
left = slopes_profile['transform'][2]
top = slopes_profile['transform'][5]
right = left + slopes_profile['width'] * slopes_profile['transform'][0]
bottom = top + slopes_profile['height'] * slopes_profile['transform'][4]
extent = [left, right, bottom, top]

if spain_gdf.crs != ccrs.UTM(30):
    spain_gdf = spain_gdf.to_crs(epsg=25830)  # UTM 30N
#spain_gdf.plot(ax=ax_map, color='#E2E2E2', edgecolor='none', 
#              transform=ccrs.UTM(30), alpha=0.7, zorder=0)

# Plot
im = ax_map.imshow(slopes, extent=extent, origin='upper',
                   cmap=cmap, alpha=1, vmin=vmin, vmax=vmax,
                   transform=raster_crs, interpolation='none')

# PA boundaries
#pa_gdf.boundary.plot(ax=ax_map, color='black', linewidth=0.3, 
 #                   transform=raster_crs, alpha=0.7)

# Features
ax_map.coastlines(resolution='10m', color='gray', linewidth=0.5)
ax_map.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='gray')
ax_map.set_extent([-9.5, 3, 35.95, 44], crs=ccrs.PlateCarree())

# Gridlines
gl = ax_map.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 7}
gl.ylabel_style = {'size': 7}

# Colorbar
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cax = inset_axes(ax_map, width="30%", height="3%", loc='lower right',
                bbox_to_anchor=(0.1,0.2,1,1), bbox_transform=ax_map.transAxes)
cbar = plt.colorbar(im, cax=cax, orientation='horizontal')
cbar.set_label('AGB trend\n(% per year)', fontsize=8, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))
cbar.ax.tick_params(labelsize=7)

ax_map.set_title('A', fontsize=10, loc='left', weight='bold', pad=10)
ax_map.spines['geo'].set_visible(False)

# ============================================================================
# PANEL B: DENSITY
# ============================================================================
print("Plotting biomass density...")

ax_density.plot(years, pa_density, color=PA_COLOR, linewidth=2, 
               marker='o', markersize=4, label='PA')
ax_density.plot(years, nonpa_density, color=NONPA_COLOR, linewidth=2, 
               marker='s', markersize=4, label='Non-PA')

ax_density.set_xlabel('Year', fontsize=8)
ax_density.set_ylabel(r'AGB density (Mg ha$^{-1}$)', fontsize=8)
ax_density.tick_params(labelsize=8)
ax_density.spines['top'].set_visible(False)
ax_density.spines['right'].set_visible(False)
ax_density.grid(axis='y', alpha=0.3)
ax_density.set_ylim(30,50)
ax_density.set_xlabel('')
ax_density.set_xticklabels('')
ax_density.legend(fontsize=8, loc='best', frameon=True, fancybox=False)
ax_density.set_title('B', fontsize=10, loc='left', weight='bold')


# ============================================================================
# PANEL C: CHANGE
# ============================================================================
print("Plotting relative change...")

ax_change.plot(years, pa_change, color=PA_COLOR, linewidth=2, 
               marker='o', markersize=4, label='PA')
ax_change.plot(years, nonpa_change, color=NONPA_COLOR, linewidth=2, 
               marker='s', markersize=4, label='Non-PA')

ax_change.set_xlabel('Year', fontsize=8)
ax_change.set_ylabel('Relative change (%)', fontsize=8)
ax_change.tick_params(labelsize=8)
ax_change.spines['top'].set_visible(False)
ax_change.spines['right'].set_visible(False)
ax_change.grid(axis='y', alpha=0.3)
ax_change.axhline(y=0,color='black',linestyle='--',alpha=0.5)
#ax_change.set_ylim(0,50)
ax_change.set_title('C', fontsize=10, loc='left', weight='bold')

# ============================================================================
# SAVE
# ============================================================================
plt.savefig(FIGURES_DIR + 'figure3_biomass_changes.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(FIGURES_DIR + 'figure3_biomass_changes.pdf', bbox_inches='tight', facecolor='white')

print("\nFigure 3 saved!")
print("="*70)
