import numpy as np
import rasterio
from pathlib import Path
import geopandas as gpd
from rasterio.features import geometry_mask
import os
from config import *


def load_biomass_timeseries():
    """Load and stack biomass data for all years"""
    print("Loading biomass time series...")
    
    biomass_dir = Path(BIOMASS_BASE_DIR) #/ 'AGBD_mean'
    tiff_files = sorted(list(biomass_dir.glob("AGBD_S2_mean_*_100m_merged.tif")))
    
    if len(tiff_files) == 0:
        raise FileNotFoundError(f"No AGBD files found in {biomass_dir}")
    
    print(f"Found {len(tiff_files)} AGBD files")
    
    biomass_arrays = []
    profile = None
    
    for tiff_file in tiff_files:
        with rasterio.open(tiff_file) as src:
            data = src.read(1).astype(np.float32)
            if profile is None:
                profile = src.profile.copy()
            if src.nodata is not None:
                data = np.where(data == src.nodata, np.nan, data)
            biomass_arrays.append(data)
    
    biomass_stack = np.stack(biomass_arrays, axis=0)
    print(f"Biomass stack shape: {biomass_stack.shape}")
    
    return biomass_stack, profile


def load_baseline_climate():
    """Load baseline climate data (temperature and precipitation)"""
    print("Loading baseline climate data...")
    
    temp_path = os.path.join(BASELINE_CLIMATE_DIR, "bio1_1985Sep-2015Aug.tif")
    precip_path = os.path.join(BASELINE_CLIMATE_DIR, "bio12_1985Sep-2015Aug.tif")
    
    with rasterio.open(temp_path) as src:
        temp_data = src.read(1).astype(np.float32)
        climate_profile = src.profile.copy()
        if src.nodata is not None:
            temp_data = np.where(temp_data == src.nodata, np.nan, temp_data)
    
    with rasterio.open(precip_path) as src:
        precip_data = src.read(1).astype(np.float32)
        if src.nodata is not None:
            precip_data = np.where(precip_data == src.nodata, np.nan, precip_data)
    
    # Convert units
    temp_celsius = temp_data - 273.15
    precip_per_year = precip_data * 30000
    
    return temp_celsius, precip_per_year, climate_profile


def load_climate_anomalies():
    """Load climate anomalies for available years"""
    print("Loading climate anomalies...")
    
    temp_anomalies = []
    precip_anomalies = []
    years_with_anomalies = []
    
    for year in AVAILABLE_ANOMALY_YEARS:
        folder_name = f"anomalies_{year}Sep-{int(year)+1}Aug"
        temp_file = os.path.join(ANOMALY_CLIMATE_DIR, folder_name, f"bio1_anomaly_{year}Sep-{int(year)+1}Aug.tif")
        precip_file = os.path.join(ANOMALY_CLIMATE_DIR, folder_name, f"bio12_anomaly_{year}Sep-{int(year)+1}Aug.tif")
        
        if os.path.exists(temp_file) and os.path.exists(precip_file):
            with rasterio.open(temp_file) as src:
                temp_anom = src.read(1).astype(np.float32)
                if src.nodata is not None:
                    temp_anom = np.where(temp_anom == src.nodata, np.nan, temp_anom)
                temp_anomalies.append(temp_anom)
            
            with rasterio.open(precip_file) as src:
                precip_anom = src.read(1).astype(np.float32)
                if src.nodata is not None:
                    precip_anom = np.where(precip_anom == src.nodata, np.nan, precip_anom)
                precip_anomalies.append(precip_anom * 30000) #convert to mm
                
            years_with_anomalies.append(year)

        print(f"  Year {year}: Temp anom valid pixels: {np.sum(~np.isnan(temp_anom)):,}, "
               f"Precip anom valid pixels: {np.sum(~np.isnan(precip_anom)):,}")
    
    print(f"Loaded anomalies for years: {years_with_anomalies}")
    
    if temp_anomalies:
        return np.stack(temp_anomalies, axis=0), np.stack(precip_anomalies, axis=0), years_with_anomalies
    else:
        return None, None, []

def load_slope(biomass_profile):
    """
    Load topographic slope data at 100m resolution.
    
    Parameters:
    - biomass_profile: rasterio profile to check CRS compatibility
    
    Returns:
    - slope_data: 2D array of slope values (degrees or %)
    - slope_profile: rasterio profile from slope file
    """
    print("Loading topographic slope data...")
    
    if not os.path.exists(SLOPE_PATH):
        print(f"WARNING: Slope file not found at: {SLOPE_PATH}")
        print("Proceeding WITHOUT slope control.")
        return None, None
    
    try:
        with rasterio.open(SLOPE_PATH) as src:
            slope_data = src.read(1).astype(np.float32)
            slope_profile = src.profile.copy()
            
            # Handle nodata
            if src.nodata is not None:
                slope_data = np.where(slope_data == src.nodata, np.nan, slope_data)
            
            # Check CRS compatibility
            if slope_profile['crs'] != biomass_profile['crs']:
                print(f"WARNING: Slope CRS differs from biomass CRS")
            
            # Statistics
            valid_data = slope_data[~np.isnan(slope_data)]
            print(f"Slope statistics:")
            print(f"  Min: {np.min(valid_data):.2f}")
            print(f"  Max: {np.max(valid_data):.2f}")
            print(f"  Mean: {np.mean(valid_data):.2f}")
            print(f"  Median: {np.median(valid_data):.2f}")
            
            return slope_data, slope_profile
            
    except Exception as e:
        print(f"ERROR loading slope: {str(e)}")
        return None, None


def load_elevation(biomass_profile):
    """
    Load elevation data at 100m resolution.
    
    Parameters:
    - biomass_profile: rasterio profile to check CRS compatibility
    
    Returns:
    - elevation_data: 2D array of elevation values (meters)
    - elevation_profile: rasterio profile from elevation file
    """
    print("Loading elevation data...")
    
    if not os.path.exists(ELEVATION_PATH):
        print(f"WARNING: Elevation file not found at: {ELEVATION_PATH}")
        print("Proceeding WITHOUT elevation control.")
        return None, None
    
    try:
        with rasterio.open(ELEVATION_PATH) as src:
            elevation_data = src.read(1).astype(np.float32)
            elevation_profile = src.profile.copy()
            
            # Handle nodata
            if src.nodata is not None:
                elevation_data = np.where(elevation_data == src.nodata, np.nan, elevation_data)
            
            # Check CRS compatibility
            if elevation_profile['crs'] != biomass_profile['crs']:
                print(f"WARNING: Elevation CRS differs from biomass CRS")
            
            # Statistics
            valid_data = elevation_data[~np.isnan(elevation_data)]
            print(f"Elevation statistics:")
            print(f"  Min: {np.min(valid_data):.0f} m")
            print(f"  Max: {np.max(valid_data):.0f} m")
            print(f"  Mean: {np.mean(valid_data):.0f} m")
            print(f"  Median: {np.median(valid_data):.0f} m")
            
            return elevation_data, elevation_profile
            
    except Exception as e:
        print(f"ERROR loading elevation: {str(e)}")
        return None, None


def load_accessibility(biomass_profile):
    """
    Load travel time to cities (Weiss et al. 2018) and align to biomass grid.
    
    This layer represents accessibility/remoteness based on travel time to
    nearest city with >50,000 people, using roads, paths, and waterways.
    
    Units: minutes of travel time
    Original resolution: ~1km (will need resampling to 100m)
    
    Data source: https://malariaatlas.org/research-project/accessibility-to-cities/
    Citation: Weiss et al. (2018) Nature. "A global map of travel time to cities"
    
    Parameters:
    - biomass_profile: rasterio profile to check CRS compatibility
    
    Returns:
    - accessibility_data: 2D array of travel time values (minutes)
    - accessibility_profile: rasterio profile from accessibility file
    """
    print("Loading accessibility to cities...")
    
    if not os.path.exists(ACCESSIBILITY_PATH):
        print(f"WARNING: Accessibility file not found at: {ACCESSIBILITY_PATH}")
        print("Download from: https://malariaatlas.org/research-project/accessibility-to-cities/")
        print("Proceeding WITHOUT accessibility control.")
        return None, None
    
    try:
        with rasterio.open(ACCESSIBILITY_PATH) as src:
            accessibility_data = src.read(1).astype(np.float32)
            accessibility_profile = src.profile.copy()
            
            # Handle nodata
            if src.nodata is not None:
                accessibility_data = np.where(accessibility_data == src.nodata, np.nan, accessibility_data)
            
            # Check CRS compatibility
            if accessibility_profile['crs'] != biomass_profile['crs']:
                print(f"WARNING: Accessibility CRS ({accessibility_profile['crs']}) differs from biomass CRS ({biomass_profile['crs']})")
                print("Reprojection will be required during alignment.")
            
            # Check resolution compatibility
            accessibility_res = abs(accessibility_profile['transform'][0])
            biomass_res = abs(biomass_profile['transform'][0])
            if abs(accessibility_res - biomass_res) > 10:  # Allow 10m tolerance
                print(f"NOTE: Accessibility resolution ({accessibility_res:.0f}m) differs from biomass ({biomass_res:.0f}m)")
                print("Resampling will be performed during alignment.")
            
            # Statistics
            valid_data = accessibility_data[~np.isnan(accessibility_data)]
            if len(valid_data) == 0:
                print("ERROR: Accessibility contains no valid data!")
                return None, None
            
            print(f"Accessibility statistics (minutes to nearest city):")
            print(f"  Min: {np.min(valid_data):.1f}")
            print(f"  Max: {np.max(valid_data):.1f}")
            print(f"  Mean: {np.mean(valid_data):.1f}")
            print(f"  Median: {np.median(valid_data):.1f}")
            print(f"  P90: {np.percentile(valid_data, 90):.1f}")
            
            return accessibility_data, accessibility_profile
            
    except Exception as e:
        print(f"ERROR loading accessibility: {str(e)}")
        print("Proceeding WITHOUT accessibility control.")
        return None, None


def create_buffered_pa_mask(pa_gdf_subset, pa_gdf_all, biomass_profile, buffer_km=None):
    """
    Create PA mask with two-sided edge buffer (removes pixels inside and outside PA boundaries).
    
    Parameters:
    - pa_gdf_subset: GeoDataFrame with PA polygons for THIS specific type only (e.g., National_Parks)
    - pa_gdf_all: GeoDataFrame with ALL PA polygons (to exclude ALL PAs from non-PA category)
    - biomass_profile: rasterio profile for target grid
    - buffer_km: buffer distance in kilometers to remove from both sides of PA edges
    
    Returns:
    - pa_mask_buffered: boolean array with buffered PA pixels (PA pixels for THIS subset, excluding edge zone)
    - nonpa_mask_buffered: boolean array with buffered non-PA pixels (excludes ALL PAs, not just this subset)
    - pa_mask_unbuffered: original PA mask for this subset (for comparison)
    """
    if buffer_km is None:
        buffer_km = EDGE_BUFFER_KM
        
    print(f"Creating two-sided PA buffer: {buffer_km} km inside and outside boundaries...")
    print(f"PA subset: {len(pa_gdf_subset)} polygons")
    print(f"ALL PAs (for exclusion): {len(pa_gdf_all)} polygons")
    
    # Ensure CRS compatibility
    if pa_gdf_subset.crs != biomass_profile['crs']:
        print(f"Reprojecting PA subset from {pa_gdf_subset.crs} to {biomass_profile['crs']}")
        pa_gdf_subset = pa_gdf_subset.to_crs(biomass_profile['crs'])
    
    if pa_gdf_all.crs != biomass_profile['crs']:
        print(f"Reprojecting ALL PAs from {pa_gdf_all.crs} to {biomass_profile['crs']}")
        pa_gdf_all = pa_gdf_all.to_crs(biomass_profile['crs'])
    
    # Create original PA mask for THIS subset (unbuffered)
    pa_mask_unbuffered = geometry_mask(
        pa_gdf_subset.geometry,
        transform=biomass_profile['transform'],
        invert=True,
        out_shape=(biomass_profile['height'], biomass_profile['width'])
    )
    
    buffer_m = buffer_km * 1000  # Convert km to meters
    
    # INSIDE PA (subset): Apply negative buffer (erode boundaries inward)
    pa_gdf_eroded = pa_gdf_subset.copy()
    pa_gdf_eroded['geometry'] = pa_gdf_eroded.geometry.buffer(-buffer_m)
    pa_gdf_eroded = pa_gdf_eroded[~pa_gdf_eroded.geometry.is_empty]
    
    if len(pa_gdf_eroded) > 0:
        pa_mask_buffered = geometry_mask(
            pa_gdf_eroded.geometry,
            transform=biomass_profile['transform'],
            invert=True,
            out_shape=(biomass_profile['height'], biomass_profile['width'])
        )
    else:
        print("Warning: All PA polygons removed by buffer!")
        pa_mask_buffered = np.zeros_like(pa_mask_unbuffered, dtype=bool)
    
    # OUTSIDE PA: Use ALL PAs to create exclusion zone (CRITICAL FIX)
    # This ensures pixels from OTHER PA types are NOT in the non-PA category
    pa_gdf_all_expanded = pa_gdf_all.copy()
    pa_gdf_all_expanded['geometry'] = pa_gdf_all_expanded.geometry.buffer(buffer_m)
    
    all_pa_exclusion_mask = geometry_mask(
        pa_gdf_all_expanded.geometry,
        transform=biomass_profile['transform'],
        invert=True,
        out_shape=(biomass_profile['height'], biomass_profile['width'])
    )
    
    # Create unbuffered mask for ALL PAs (for reporting)
    all_pa_mask_unbuffered = geometry_mask(
        pa_gdf_all.geometry,
        transform=biomass_profile['transform'],
        invert=True,
        out_shape=(biomass_profile['height'], biomass_profile['width'])
    )
    
    # Non-PA buffered mask = NOT in ALL PA exclusion zone AND NOT in ALL PA unbuffered
    nonpa_mask_buffered = ~all_pa_exclusion_mask & ~all_pa_mask_unbuffered
    
    # Report pixel counts
    unbuffered_pa_subset = np.sum(pa_mask_unbuffered)
    buffered_pa_subset = np.sum(pa_mask_buffered)
    removed_pa = unbuffered_pa_subset - buffered_pa_subset
    
    all_pa_unbuffered = np.sum(all_pa_mask_unbuffered)
    total_pixels = pa_mask_unbuffered.size
    unbuffered_nonpa = total_pixels - all_pa_unbuffered
    buffered_nonpa = np.sum(nonpa_mask_buffered)
    removed_nonpa = unbuffered_nonpa - buffered_nonpa
    
    print(f"\nPA pixels (THIS subset only):")
    print(f"  Original: {unbuffered_pa_subset:,}")
    print(f"  After buffer: {buffered_pa_subset:,}")
    print(f"  Removed (inside edge): {removed_pa:,} ({removed_pa/unbuffered_pa_subset*100:.1f}%)")
    
    print(f"\nNon-PA pixels (excluding ALL PAs):")
    print(f"  Original: {unbuffered_nonpa:,}")
    print(f"  After buffer: {buffered_nonpa:,}")
    print(f"  Removed (outside edge): {removed_nonpa:,} ({removed_nonpa/unbuffered_nonpa*100:.1f}%)")
    
    print(f"\nALL PAs in dataset: {all_pa_unbuffered:,} pixels")
    print(f"Pixels from OTHER PA types excluded from non-PA: {all_pa_unbuffered - unbuffered_pa_subset:,}")
    
    total_removed = removed_pa + removed_nonpa
    total_original = total_pixels
    print(f"Total edge pixels removed: {total_removed:,} ({total_removed/total_original*100:.1f}%)")
    
    return pa_mask_buffered, nonpa_mask_buffered, pa_mask_unbuffered

def load_peninsular_boundary():
    """
    Load peninsular Spain boundary shapefile.
    This is used to exclude islands (Baleares, Canarias) from the analysis.
    
    Returns:
    - boundary_gdf: GeoDataFrame with peninsular Spain boundary
    """
    print("Loading peninsular Spain boundary...")
    
    if not os.path.exists(PENINSULAR_SPAIN_BOUNDARY_PATH):
        print(f"WARNING: Peninsular boundary file not found at: {PENINSULAR_SPAIN_BOUNDARY_PATH}")
        print("Proceeding WITHOUT island exclusion.")
        return None
    
    try:
        boundary_gdf = gpd.read_file(PENINSULAR_SPAIN_BOUNDARY_PATH)
        print(f"  Boundary CRS: {boundary_gdf.crs}")
        print(f"  Boundary features: {len(boundary_gdf)}")
        return boundary_gdf
    except Exception as e:
        print(f"ERROR loading boundary: {str(e)}")
        print("Proceeding WITHOUT island exclusion.")
        return None


def filter_peninsular_pas(pa_gdf, boundary_gdf):
    """
    Filter PAs to only those within peninsular Spain (excludes islands).
    
    Parameters:
    - pa_gdf: GeoDataFrame with all PAs
    - boundary_gdf: GeoDataFrame with peninsular Spain boundary
    
    Returns:
    - pa_gdf_filtered: GeoDataFrame with only peninsular PAs
    """
    if boundary_gdf is None:
        print("No boundary provided, returning all PAs")
        return pa_gdf
    
    print("Filtering PAs to peninsular Spain only...")
    
    # Reproject boundary to match PA CRS if needed
    if boundary_gdf.crs != pa_gdf.crs:
        print(f"  Reprojecting boundary from {boundary_gdf.crs} to {pa_gdf.crs}")
        boundary_gdf = boundary_gdf.to_crs(pa_gdf.crs)
    
    # Dissolve boundary to single polygon
    boundary_union = boundary_gdf.unary_union
    
    # Spatial filter: keep only PAs that intersect with peninsular boundary
    # Use representative point (centroid) to avoid edge cases
    pa_gdf = pa_gdf.copy()
    pa_gdf['centroid'] = pa_gdf.geometry.centroid
    peninsular_mask = pa_gdf['centroid'].within(boundary_union)
    
    n_total = len(pa_gdf)
    n_peninsular = peninsular_mask.sum()
    n_islands = n_total - n_peninsular
    
    pa_gdf_filtered = pa_gdf[peninsular_mask].copy()
    pa_gdf_filtered = pa_gdf_filtered.drop(columns=['centroid'])
    
    print(f"  Total PAs: {n_total}")
    print(f"  Peninsular PAs: {n_peninsular}")
    print(f"  Island PAs excluded: {n_islands}")
    
    return pa_gdf_filtered


def load_pa_data():
    """Load and filter PA shapefile - include all except fluvial/marine/wetland, and exclude islands"""
    print("Loading PA data...")
    
    pa_file = os.path.join(PA_BOUNDARIES_PATH)
    pa_gdf = gpd.read_file(pa_file)
    
    # Get all valid designations from PA_DESIGNATION_CATEGORIES
    valid_designations = []
    for categoria_list in PA_DESIGNATION_CATEGORIES.values():
        valid_designations.extend(categoria_list)
    
    # Exclusions (fluvial, marine, wetland)
    exclusions = PA_EXCLUSIONS  # from config
    
    if 'FIGURA_LP' in pa_gdf.columns:
        # Include only valid designations, exclude specific types
        valid_mask = (pa_gdf['FIGURA_LP'].isin(valid_designations) & 
                     ~pa_gdf['FIGURA_LP'].isin(exclusions))
        
        n_excluded = (~valid_mask).sum()
        pa_gdf = pa_gdf[valid_mask].copy()
        
        print(f"Loaded {len(pa_gdf)} PAs after filtering")
        print(f"Excluded {n_excluded} PAs (marine/fluvial/wetland)")
    else:
        print(f"WARNING: FIGURA_LP column not found. Loaded all {len(pa_gdf)} PAs")
    
    # ISLAND EXCLUSION: Filter to peninsular Spain only
    boundary_gdf = load_peninsular_boundary()
    pa_gdf = filter_peninsular_pas(pa_gdf, boundary_gdf)
    
    return pa_gdf

def calculate_climate_anomaly_metrics(temp_anomalies, precip_anomalies):
    """
    Calculate climate extremes metrics from anomaly time series.
    
    Parameters:
    - temp_anomalies: 3D array (years, height, width) of temperature anomalies
    - precip_anomalies: 3D array (years, height, width) of precipitation anomalies
    
    Returns:
    - temp_average_anomaly
    - precip_average_anomaly
    - temp_max_anomaly: 2D array of maximum absolute temperature anomaly
    - precip_max_anomaly: 2D array of maximum absolute precipitation anomaly
    """
    print("Calculating climate anomaly extremes metrics (MAX only)...")
    
    if temp_anomalies is None or precip_anomalies is None:
        print("WARNING: No anomaly data available for extremes calculation")
        return None, None
    
    # Average anomalies == cummulative rescaled
    temp_avg_anomaly = np.nanmean(temp_anomalies,axis=0)
    precip_avg_anomaly = np.nanmean(precip_anomalies,axis=0)

    # Maximum anomalies (hot and dry)
    temp_max_anomaly = np.nanmax(temp_anomalies, axis=0)
    precip_max_anomaly = np.nanmin(precip_anomalies, axis=0)
    
    return temp_avg_anomaly, precip_avg_anomaly, temp_max_anomaly, precip_max_anomaly

def stratify_pa_by_size_bins(pa_gdf, size_bins=None, min_size_ha=200):
    """
    Stratify PAs by fixed size bins (ignoring designation).
    
    This creates size categories based on fixed hectare thresholds rather than quantiles,
    providing consistent, interpretable size classes across different datasets.
    
    Parameters:
    - pa_gdf: GeoDataFrame with PA polygons
    - size_bins: list of size thresholds in hectares (default: [1000, 5000, 10000])
    - min_size_ha: minimum PA size to include (default 200 ha to survive 1km buffer)
    
    Returns:
    - pa_size_dict: dict mapping {size_category: GeoDataFrame}
                    e.g., {'<1000ha': gdf, '1000-5000ha': gdf, '5000-10000ha': gdf, '>10000ha': gdf}
    
    Example:
    --------
    With default bins [1000, 5000, 10000]:
    - '<1000ha': PAs from 200-999 ha
    - '1000-5000ha': PAs from 1000-4999 ha
    - '5000-10000ha': PAs from 5000-9999 ha
    - '>10000ha': PAs >= 10000 ha
    """
    from config import PA_SIZE_BINS
    
    if size_bins is None:
        size_bins = PA_SIZE_BINS
    
    print(f"\nStratifying PAs by size bins (filtered for size >= {min_size_ha} ha)...")
    print(f"Size bins: {size_bins} ha")
    
    # Filter out very small PAs that won't survive buffering
    pa_gdf_filtered = pa_gdf[pa_gdf['AREA_HA'] >= min_size_ha].copy()
    
    print(f"Filtered PAs: {len(pa_gdf)} -> {len(pa_gdf_filtered)} "
          f"(removed {len(pa_gdf) - len(pa_gdf_filtered)} PAs < {min_size_ha} ha)")
    
    if len(pa_gdf_filtered) == 0:
        print("ERROR: No PAs survive size filtering!")
        return {}
    
    # Print overall size distribution
    print(f"\nPA size distribution (hectares):")
    print(f"  Min: {pa_gdf_filtered['AREA_HA'].min():.1f} ha")
    print(f"  Max: {pa_gdf_filtered['AREA_HA'].max():.1f} ha")
    print(f"  Median: {pa_gdf_filtered['AREA_HA'].median():.1f} ha")
    print(f"  Mean: {pa_gdf_filtered['AREA_HA'].mean():.1f} ha")
    
    pa_size_dict = {}
    
    # Create size categories based on bins
    # Bins [1000, 5000, 10000] creates: <1000, 1000-5000, 5000-10000, >10000
    
    # First category: < first bin
    lower = min_size_ha
    upper = size_bins[0]
    mask = (pa_gdf_filtered['AREA_HA'] >= lower) & (pa_gdf_filtered['AREA_HA'] < upper)
    subset = pa_gdf_filtered[mask].copy()
    
    if len(subset) > 0:
        category_name = f'<{upper}ha'
        pa_size_dict[category_name] = subset
        print(f"\n  {category_name}:")
        print(f"    Count: {len(subset)} PAs")
        print(f"    Range: [{lower:.0f}, {upper:.0f}) ha")
        print(f"    Mean: {subset['AREA_HA'].mean():.1f} ha")
        print(f"    Median: {subset['AREA_HA'].median():.1f} ha")
    
    # Middle categories: between bins
    for i in range(len(size_bins) - 1):
        lower = size_bins[i]
        upper = size_bins[i + 1]
        mask = (pa_gdf_filtered['AREA_HA'] >= lower) & (pa_gdf_filtered['AREA_HA'] < upper)
        subset = pa_gdf_filtered[mask].copy()
        
        if len(subset) > 0:
            category_name = f'{lower}-{upper}ha'
            pa_size_dict[category_name] = subset
            print(f"\n  {category_name}:")
            print(f"    Count: {len(subset)} PAs")
            print(f"    Range: [{lower:.0f}, {upper:.0f}) ha")
            print(f"    Mean: {subset['AREA_HA'].mean():.1f} ha")
            print(f"    Median: {subset['AREA_HA'].median():.1f} ha")
    
    # Last category: >= last bin
    lower = size_bins[-1]
    mask = pa_gdf_filtered['AREA_HA'] >= lower
    subset = pa_gdf_filtered[mask].copy()
    
    if len(subset) > 0:
        category_name = f'>{lower}ha'
        pa_size_dict[category_name] = subset
        print(f"\n  {category_name}:")
        print(f"    Count: {len(subset)} PAs")
        print(f"    Range: [{lower:.0f}, {pa_gdf_filtered['AREA_HA'].max():.0f}] ha")
        print(f"    Mean: {subset['AREA_HA'].mean():.1f} ha")
        print(f"    Median: {subset['AREA_HA'].median():.1f} ha")
    
    print(f"\nTotal size categories created: {len(pa_size_dict)}")
    
    return pa_size_dict


def extract_pa_designations(pa_gdf):
    """
    Extract and categorize PA types by designation level.
    
    Uses PA_DESIGNATION_CATEGORIES from config to group designations by:
    - National_Parks: Highest protection national parks
    - National_Other: Other national-level designations
    - Subnational: Regional/provincial/municipal designations
    - Supranational: Natura 2000 and international designations (UNESCO)
    
    Returns:
    - pa_designation_dict: dict mapping {designation_level: GeoDataFrame}
    """
    print("Extracting PA designations by governance level...")
    
    if 'FIGURA_LP' not in pa_gdf.columns:
        print("Warning: FIGURA_LP column not found. Cannot stratify by designation.")
        return {'All_PAs': pa_gdf}
    
    pa_designation_dict = {}
    
    for category, figura_list in PA_DESIGNATION_CATEGORIES.items():
        mask = pa_gdf['FIGURA_LP'].isin(figura_list)
        subset = pa_gdf[mask].copy()
        if len(subset) > 0:
            pa_designation_dict[category] = subset
            print(f"  {category}: {len(subset)} PAs")
            
            # Show most common designations in this category
            top_designations = subset['FIGURA_LP'].value_counts().head(3)
            for designation, count in top_designations.items():
                print(f"    - {designation}: {count}")
    
    # Add "All PAs" category for comparison
    pa_designation_dict['All_PAs'] = pa_gdf.copy()
    print(f"  All_PAs: {len(pa_gdf)} PAs")
    
    # Check for unclassified designations (excluding marine PAs)
    all_classified = []
    for figura_list in PA_DESIGNATION_CATEGORIES.values():
        all_classified.extend(figura_list)
    
    # Exclude marine PAs from warning
    unclassified = pa_gdf[~pa_gdf['FIGURA_LP'].isin(all_classified)]
    unclassified = unclassified[unclassified['FIGURA_LP'] != 'ÃƒÆ’Ã‚Ârea Marina Protegida']
    
    if len(unclassified) > 0:
        print(f"\n  WARNING: {len(unclassified)} PAs with unclassified designations:")
        print(f"  {unclassified['FIGURA_LP'].unique()}")
    
    return pa_designation_dict