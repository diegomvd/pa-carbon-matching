"""
Core analysis functions for PA effectiveness comparison
"""

import numpy as np
import pandas as pd
from scipy.stats import linregress, theilslopes
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from rasterio.warp import reproject, Resampling
from affine import Affine
import time
from config import *


def prepare_full_clustering_data(biomass_stack, pa_mask, nonpa_mask, 
                                 temp_baseline, precip_baseline,
                                 temp_avg_anom, precip_avg_anom,
                                 temp_max_anom, precip_max_anom,
                                 slope, elevation,
                                 accessibility):
    """
    Prepare FULL dataset for clustering analysis (no subsampling yet)
    
    Parameters:
    - pa_mask: boolean mask for buffered PA pixels (edge pixels removed)
    - nonpa_mask: boolean mask for buffered non-PA pixels (edge pixels removed)
    - slope: slope data (100m resolution), or None
    - elevation: elevation data (100m resolution), or None
    - accessibility: travel time to cities (100m resolution, minutes), or None
    """
    print("Preparing full clustering dataset...")
        
    # Create valid pixel mask (includes buffer constraints from masks)
    biomass_2017 = biomass_stack[0]
    valid_mask = (~np.isnan(biomass_2017) & 
                  ~np.isnan(temp_baseline) & 
                  ~np.isnan(precip_baseline) &
                  ~np.isnan(temp_avg_anom) &
                  ~np.isnan(precip_avg_anom) &
                  ~np.isnan(temp_max_anom) &
                  ~np.isnan(precip_max_anom) &
                  ~np.isnan(elevation) &
                  ~np.isnan(slope) &
                  ~np.isnan(accessibility) &
                  (biomass_2017 > 0))

        
    # Apply buffer masks (pa_mask and nonpa_mask already have buffer applied)
    pa_valid = valid_mask & pa_mask
    nonpa_valid = valid_mask & nonpa_mask
    
    pa_indices = np.where(pa_valid)
    nonpa_indices = np.where(nonpa_valid)
    
    pa_pixels = np.ravel_multi_index(pa_indices, biomass_2017.shape)
    nonpa_pixels = np.ravel_multi_index(nonpa_indices, biomass_2017.shape)
    
    print(f"Full dataset - Valid PA pixels (after {EDGE_BUFFER_KM}km buffer): {len(pa_pixels):,}")
    print(f"Full dataset - Valid non-PA pixels (after {EDGE_BUFFER_KM}km buffer): {len(nonpa_pixels):,}")
    if len(pa_pixels) > 0:
        print(f"PA:non-PA ratio: 1:{len(nonpa_pixels)/len(pa_pixels):.1f}")
    else:
        print(f"PA:non-PA ratio: N/A (no PA pixels available)")
    
    return {
        'pa_pixels_full': pa_pixels,
        'nonpa_pixels_full': nonpa_pixels,
        'biomass_2017': biomass_2017,
        'temp_baseline': temp_baseline,
        'precip_baseline': precip_baseline,
        'temp_anom': temp_avg_anom,
        'precip_anom': precip_avg_anom,
        'temp_max_anom': temp_max_anom,
        'precip_max_anom': precip_max_anom,
        'slope': slope,
        'elevation': elevation,
        'accessibility': accessibility,
        'biomass_stack': biomass_stack
    }


def subsample_clustering_data(full_clustering_data, reference_ratio):
    """
    Subsample the full clustering data using reference ratio (called within each replica)
    
    Parameters:
    - full_clustering_data: dict with full pixel arrays
    - reference_ratio: Spain-wide PA:non-PA ratio to maintain (e.g., 1/7.8 = 0.128)
    """
    pa_pixels_full = full_clustering_data['pa_pixels_full']
    nonpa_pixels_full = full_clustering_data['nonpa_pixels_full']
    
    # Calculate current ratio in this dataset
    current_ratio = len(pa_pixels_full) / len(nonpa_pixels_full) if len(nonpa_pixels_full) > 0 else 0
    
    # Fixed non-PA sampling at 5%
    nonpa_sample_rate = FIXED_NONPA_SAMPLE_RATE
    nonpa_sample_size = int(len(nonpa_pixels_full) * nonpa_sample_rate)
    
    # Calculate PA sample size to maintain reference ratio
    target_pa_pixels = int(nonpa_sample_size * reference_ratio)
    pa_sample_rate = min(1.0, target_pa_pixels / len(pa_pixels_full)) if len(pa_pixels_full) > 0 else 0.0
    
    print(f"Reference ratio-preserving sampling:")
    print(f"  Spain-wide reference ratio (ALL PAs): 1:{1/reference_ratio:.1f}")
    print(f"  Current dataset ratio (after buffering): 1:{1/current_ratio:.1f}")
    print(f"  Non-PA sample rate: {nonpa_sample_rate*100:.1f}% (fixed)")
    print(f"  PA sample rate: {pa_sample_rate*100:.2f}% (adjusted to maintain reference ratio)")
    print(f"  Target: {target_pa_pixels:,} PA + {nonpa_sample_size:,} non-PA")
    
    # Subsample PA pixels
    pa_sample_size = int(len(pa_pixels_full) * pa_sample_rate)
    if pa_sample_size < len(pa_pixels_full) and pa_sample_size > 0:
        pa_pixels = np.random.choice(pa_pixels_full, size=pa_sample_size, replace=False)
        print(f"Subsampled PA pixels: {len(pa_pixels_full):,} ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ {len(pa_pixels):,}")
    else:
        pa_pixels = pa_pixels_full
        print(f"Using all PA pixels: {len(pa_pixels):,}")
    
    # Subsample non-PA pixels
    if nonpa_sample_size < len(nonpa_pixels_full) and nonpa_sample_size > 0:
        nonpa_pixels = np.random.choice(nonpa_pixels_full, size=nonpa_sample_size, replace=False)
        print(f"Subsampled non-PA pixels: {len(nonpa_pixels_full):,} -> {len(nonpa_pixels):,}")
    else:
        nonpa_pixels = nonpa_pixels_full
        print(f"Using all non-PA pixels: {len(nonpa_pixels):,}")
    
    total_sampled = len(pa_pixels) + len(nonpa_pixels)
    actual_sampled_ratio = len(pa_pixels) / len(nonpa_pixels) if len(nonpa_pixels) > 0 else 0
    print(f"Total pixels after sampling: {total_sampled:,}")
    print(f"Achieved ratio: 1:{1/actual_sampled_ratio:.1f} (target: 1:{1/reference_ratio:.1f})")
    
    # Create subsampled dataset
    subsampled_data = full_clustering_data.copy()
    subsampled_data.update({
        'all_pixels': np.concatenate([pa_pixels, nonpa_pixels]),
        'pa_pixels': pa_pixels,
        'nonpa_pixels': nonpa_pixels,
        'pa_sample_rate': pa_sample_rate,
        'nonpa_sample_rate': nonpa_sample_rate
    })
    
    return subsampled_data


def perform_clustering(clustering_data, target_cluster_size, feature_spec, replica_id=0, pa_type='All_PAs'):
    """
    Perform clustering with specified features
    
    Parameters:
    - clustering_data: dict with pixel data
    - target_cluster_size: target pixels per cluster
    - feature_spec: string describing features - 'biomass', 'climate_biomass', or 'full' (with human footprint)
    - replica_id: replica number for random state
    - pa_type: PA type name for output
    
    Returns:
    - matched_pairs: list of (pa_pool, nonpa_pool, cluster_id) tuples
    - cluster_info: list of dicts with cluster characteristics
    """
    all_pixels = clustering_data['all_pixels']
    pa_pixels = clustering_data['pa_pixels']
    nonpa_pixels = clustering_data['nonpa_pixels']
    biomass_2017 = clustering_data['biomass_2017']
    
    # Create feature matrix based on spec
    features = []
    feature_names = []
    
    for pixel in all_pixels:
        row, col = np.unravel_index(pixel, biomass_2017.shape)
        feature_vector = []
        
        # Always include biomass
        feature_vector.append(biomass_2017[row, col])
        feature_names_current = ['biomass']
         
        # Add climate features if requested
        if feature_spec in ['climate_biomass', 'climate_biomass_topography', 'full']:
            feature_vector.extend([
                clustering_data['temp_baseline'][row, col],
                clustering_data['precip_baseline'][row, col]
            ])
            feature_names_current = ['biomass', 'temp_baseline', 'precip_baseline']
            
            if clustering_data['temp_anom'] is not None:
                feature_vector.extend([
                    clustering_data['temp_anom'][row, col],
                    clustering_data['precip_anom'][row, col]
                ])
                feature_names_current.extend(['temp_anomaly', 'precip_anomaly'])

            if clustering_data.get('temp_max_anom') is not None:
                feature_vector.extend([
                    clustering_data['temp_max_anom'][row, col],
                    clustering_data['precip_max_anom'][row, col]
                ])
                feature_names_current.extend([
                    'temp_max_anomaly',
                    'precip_max_anomaly'
                ])

        if feature_spec in ['climate_biomass_topography', 'full']:
            if (clustering_data.get('elevation') is not None) and (clustering_data.get('slope') is not None):
                feature_vector.extend([
                    clustering_data['elevation'][row,col],
                    clustering_data['slope'][row,col]                   
                ])
                feature_names_current.extend(['elevation','slope'])
                
        # Add accessibility if requested and available (replaces human footprint)
        if feature_spec == 'full' and clustering_data.get('accessibility') is not None:
            feature_vector.append(clustering_data['accessibility'][row, col])
            feature_names_current.append('accessibility')
        
        
        features.append(feature_vector)
    
    features = np.array(features)
    feature_names = feature_names_current  # Use the last iteration's names
    
    print(f"\n{feature_spec.upper()} CLUSTERING - {pa_type} (replica {replica_id}):")
    print(f"Feature matrix shape: {features.shape}")
    print(f"Features: {feature_names}")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Determine number of clusters
    n_clusters = max(50, len(all_pixels) // target_cluster_size)
    print(f"Creating {n_clusters} clusters (target size: {target_cluster_size})")
    
    # Subsample-then-assign approach
    clustering_sample_size = min(int(len(all_pixels) * CLUSTERING_SAMPLE_FRACTION), CLUSTERING_SAMPLE_MAX)
    sample_indices = np.random.choice(len(all_pixels), clustering_sample_size, replace=False)
    features_sample = features_scaled[sample_indices]
    
    # Clustering with replica-specific random state
    start_time = time.time()
    kmeans = KMeans(n_clusters=n_clusters, random_state=KMEANS_RANDOM_STATE_BASE+replica_id, n_init=KMEANS_N_INIT)
    kmeans.fit(features_sample)
    cluster_labels = kmeans.predict(features_scaled)
    elapsed = time.time() - start_time
    print(f"Clustering completed in {elapsed:.1f} seconds")
    
    # Analyze clusters and form pools
    matched_pairs = []
    cluster_info = []
    pa_pixel_set = set(pa_pixels)
    
    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        cluster_pixels = all_pixels[cluster_mask]
        
        # Separate PA and non-PA within cluster
        cluster_pa = [p for p in cluster_pixels if p in pa_pixel_set]
        cluster_nonpa = [p for p in cluster_pixels if p not in pa_pixel_set]
        
        # Only proceed if enough pixels of both types
        if len(cluster_pa) >= POOL_SIZE and len(cluster_nonpa) >= POOL_SIZE:
            # COMPREHENSIVE cluster quality calculation for ALL covariates
            cluster_stats = calculate_comprehensive_cluster_quality(
                cluster_pixels, pa_pixel_set, clustering_data, cluster_id
            )
            cluster_info.append(cluster_stats)
            
            # Form pools within cluster
            cluster_pa = np.array(cluster_pa)
            cluster_nonpa = np.array(cluster_nonpa)
            np.random.shuffle(cluster_pa)
            np.random.shuffle(cluster_nonpa)
            
            # Form as many pool pairs as possible
            max_pairs = min(len(cluster_pa) // POOL_SIZE, len(cluster_nonpa) // POOL_SIZE)
            
            for pair_idx in range(max_pairs):
                start_idx = pair_idx * POOL_SIZE
                end_idx = start_idx + POOL_SIZE
                
                pa_pool = cluster_pa[start_idx:end_idx]
                nonpa_pool = cluster_nonpa[start_idx:end_idx]
                
                matched_pairs.append((pa_pool, nonpa_pool, cluster_id))
    
    print(f"Created {len(matched_pairs):,} matched pool pairs from {len(cluster_info)} valid clusters")
    return matched_pairs, cluster_info

def calculate_comprehensive_cluster_quality(cluster_pixels, pa_pixel_set, 
                                           clustering_data, cluster_id):
    """
    Calculate cluster quality metrics for ALL covariates.
    
    For each covariate, calculates:
    - Median difference of medians (PA - non-PA)
    - Std of median differences
    - IQR of median differences
    - % of times PA median > non-PA median
    
    Parameters:
    - cluster_pixels: array of pixel indices in this cluster
    - pa_pixel_set: set of PA pixel indices
    - clustering_data: dict with all covariate arrays
    - cluster_id: cluster identifier
    
    Returns:
    - cluster_stats: dict with quality metrics for all covariates
    """
    # Separate PA and non-PA pixels
    cluster_pa = [p for p in cluster_pixels if p in pa_pixel_set]
    cluster_nonpa = [p for p in cluster_pixels if p not in pa_pixel_set]
    
    cluster_stats = {
        'cluster_id': cluster_id,
        'total_pixels': len(cluster_pixels),
        'pa_pixels': len(cluster_pa),
        'nonpa_pixels': len(cluster_nonpa),
    }
    
    # Define all covariates to analyze
    covariates = {
        'biomass': clustering_data['biomass_2017'],
        'temp_baseline': clustering_data.get('temp_baseline'),
        'precip_baseline': clustering_data.get('precip_baseline'),
        'temp_avg_anom': clustering_data.get('temp_anom'),
        'precip_avg_anom': clustering_data.get('precip_anom'),
        'temp_max_anom': clustering_data.get('temp_max_anom'),
        'temp_sd_anom': clustering_data.get('temp_sd_anom'),
        'precip_max_anom': clustering_data.get('precip_max_anom'),
        'precip_sd_anom': clustering_data.get('precip_sd_anom'),
        'slope': clustering_data.get('slope'),
        'elevation': clustering_data.get('elevation'),
        'accessibility': clustering_data.get('accessibility'),
    }
    
    # Calculate metrics for each covariate
    for cov_name, cov_array in covariates.items():
        if cov_array is None:
            continue
            
        # Extract values for PA and non-PA pixels
        pa_values = []
        for pixel in cluster_pa:
            row, col = np.unravel_index(pixel, cov_array.shape)
            val = cov_array[row, col]
            if not np.isnan(val):
                pa_values.append(val)
        
        nonpa_values = []
        for pixel in cluster_nonpa:
            row, col = np.unravel_index(pixel, cov_array.shape)
            val = cov_array[row, col]
            if not np.isnan(val):
                nonpa_values.append(val)
        
        if len(pa_values) == 0 or len(nonpa_values) == 0:
            continue
        
        # Calculate metrics
        pa_median = np.median(pa_values)
        nonpa_median = np.median(nonpa_values)
        
        cluster_stats[f'{cov_name}_pa_median'] = pa_median
        cluster_stats[f'{cov_name}_nonpa_median'] = nonpa_median
        cluster_stats[f'{cov_name}_median_diff'] = pa_median - nonpa_median
        cluster_stats[f'{cov_name}_pa_gt_nonpa'] = 1 if pa_median > nonpa_median else 0
        
        # Calculate additional statistics for this cluster
        cluster_stats[f'{cov_name}_pa_std'] = np.std(pa_values, ddof=1) if len(pa_values) > 1 else 0
        cluster_stats[f'{cov_name}_nonpa_std'] = np.std(nonpa_values, ddof=1) if len(nonpa_values) > 1 else 0
        cluster_stats[f'{cov_name}_pa_n'] = len(pa_values)
        cluster_stats[f'{cov_name}_nonpa_n'] = len(nonpa_values)
    
    return cluster_stats

def aggregate_cluster_quality_metrics(all_cluster_stats):
    """
    Aggregate cluster quality metrics across all clusters.
    
    Calculates:
    - Median of median differences
    - Std of median differences
    - IQR of median differences
    - % of clusters where PA median > non-PA median
    - Mean absolute difference
    """
    if not all_cluster_stats:
        return {}
    
    summary_stats = {}
    
    # Get list of covariates
    sample_cluster = all_cluster_stats[0]
    covariates = [key.replace('_median_diff', '') 
                  for key in sample_cluster.keys() 
                  if key.endswith('_median_diff')]
    
    for cov_name in covariates:
        median_diffs = [c[f'{cov_name}_median_diff'] 
                       for c in all_cluster_stats 
                       if f'{cov_name}_median_diff' in c]
        
        pa_gt_nonpa = [c[f'{cov_name}_pa_gt_nonpa'] 
                      for c in all_cluster_stats 
                      if f'{cov_name}_pa_gt_nonpa' in c]
        
        if len(median_diffs) > 0:
            summary_stats[f'{cov_name}_median_of_median_diffs'] = np.median(median_diffs)
            summary_stats[f'{cov_name}_mean_of_median_diffs'] = np.mean(median_diffs)
            summary_stats[f'{cov_name}_std_of_median_diffs'] = np.std(median_diffs, ddof=1) if len(median_diffs) > 1 else 0
            summary_stats[f'{cov_name}_iqr_of_median_diffs'] = np.percentile(median_diffs, 75) - np.percentile(median_diffs, 25)
            summary_stats[f'{cov_name}_pct_pa_greater'] = np.mean(pa_gt_nonpa) * 100
            summary_stats[f'{cov_name}_n_clusters'] = len(median_diffs)
    
    return summary_stats

def create_random_pools(clustering_data, n_pairs, replica_id=0):
    """
    Create random PA/non-PA pool pairs without matching (for no-control scenario)
    
    Parameters:
    - clustering_data: dict with pixel data
    - n_pairs: number of pool pairs to create
    - replica_id: replica number for logging
    
    Returns:
    - pool_pairs: list of (pa_pool, nonpa_pool, None) tuples
    """
    pa_pixels = clustering_data['pa_pixels']
    nonpa_pixels = clustering_data['nonpa_pixels']
    
    print(f"\nRANDOM POOL FORMATION (no control) - replica {replica_id}:")
    print(f"Available PA pixels: {len(pa_pixels):,}")
    print(f"Available non-PA pixels: {len(nonpa_pixels):,}")
    
    # Check if we have enough pixels for the requested number of pools
    max_pa_pools = len(pa_pixels) // POOL_SIZE
    max_nonpa_pools = len(nonpa_pixels) // POOL_SIZE
    max_pairs = min(max_pa_pools, max_nonpa_pools, n_pairs)
    
    if max_pairs < n_pairs:
        print(f"Warning: Requested {n_pairs} pairs, but only {max_pairs} possible with available pixels")
    
    print(f"Creating {max_pairs} random pool pairs")
    
    # Randomly shuffle pixels
    pa_pixels_shuffled = np.random.permutation(pa_pixels)
    nonpa_pixels_shuffled = np.random.permutation(nonpa_pixels)
    
    # Create pool pairs
    pool_pairs = []
    for i in range(max_pairs):
        start_idx = i * POOL_SIZE
        end_idx = start_idx + POOL_SIZE
        
        pa_pool = pa_pixels_shuffled[start_idx:end_idx]
        nonpa_pool = nonpa_pixels_shuffled[start_idx:end_idx]
        
        # Use None for cluster_id since there's no clustering
        pool_pairs.append((pa_pool, nonpa_pool, None))
    
    print(f"Created {len(pool_pairs):,} random pool pairs")
    return pool_pairs


def calculate_pool_covariate_stats(pool_pixels, clustering_data):
    """
    Calculate median AND mean values for all covariates in a pool.
    
    Parameters:
    - pool_pixels: array of pixel indices in the pool
    - clustering_data: dict with all covariate arrays
    
    Returns:
    - stats: dict with {covariate_name_median: value, covariate_name_mean: value}
    """
    biomass_2017 = clustering_data['biomass_2017']
    
    # Define all covariates to extract
    covariates = {
        'biomass': clustering_data['biomass_2017'],
        'temp_baseline': clustering_data.get('temp_baseline'),
        'precip_baseline': clustering_data.get('precip_baseline'),
        'temp_avg_anom': clustering_data.get('temp_anom'),
        'precip_avg_anom': clustering_data.get('precip_anom'),
        'temp_max_anom': clustering_data.get('temp_max_anom'),
        'precip_max_anom': clustering_data.get('precip_max_anom'),
        'slope': clustering_data.get('slope'),
        'elevation': clustering_data.get('elevation'),
        'accessibility': clustering_data.get('accessibility'),
    }
    
    stats = {}
    
    for cov_name, cov_array in covariates.items():
        if cov_array is None:
            stats[f'{cov_name}_median'] = np.nan
            stats[f'{cov_name}_mean'] = np.nan
            continue
        
        # Extract values for all pixels in pool
        values = []
        for pixel in pool_pixels:
            row, col = np.unravel_index(pixel, biomass_2017.shape)
            val = cov_array[row, col]
            if not np.isnan(val):
                values.append(val)
        
        # Calculate BOTH median and mean
        if len(values) > 0:
            stats[f'{cov_name}_median'] = np.median(values)
            stats[f'{cov_name}_mean'] = np.mean(values)  # NEW!
        else:
            stats[f'{cov_name}_median'] = np.nan
            stats[f'{cov_name}_mean'] = np.nan
    
    return stats

def calculate_pool_slopes_robust(matched_pairs, clustering_data, method='both'):
    """
    Calculate slopes for all pools using both OLS and Theil-Sen regression.
    Also calculates median values for all covariates in each pool.
    
    Parameters:
    - matched_pairs: list of (pa_pool, nonpa_pool, cluster_id) tuples
    - clustering_data: dict with biomass_stack, biomass_2017, and all covariates
    - method: 'ols', 'theilsen', or 'both'
    
    Returns:
    - results: list of dicts with:
        - OLS and Theil-Sen slopes
        - PA and non-PA median values for all covariates
        - Delta (PA - non-PA) for all covariates
    """
    biomass_stack = clustering_data['biomass_stack']
    biomass_2017 = clustering_data['biomass_2017']
    
    results = []
    
    for pa_pool, nonpa_pool, cluster_id in matched_pairs:
        # Calculate PA pool aggregate timeseries
        pa_total_biomass = 0
        pa_pool_timeseries = np.zeros(biomass_stack.shape[0])
        
        for pixel in pa_pool:
            row, col = np.unravel_index(pixel, biomass_2017.shape)
            pixel_timeseries = biomass_stack[:, row, col]
            pa_pool_timeseries += pixel_timeseries
            pa_total_biomass += biomass_2017[row, col]
        
        # Calculate non-PA pool aggregate timeseries
        nonpa_total_biomass = 0
        nonpa_pool_timeseries = np.zeros(biomass_stack.shape[0])
        
        for pixel in nonpa_pool:
            row, col = np.unravel_index(pixel, biomass_2017.shape)
            pixel_timeseries = biomass_stack[:, row, col]
            nonpa_pool_timeseries += pixel_timeseries
            nonpa_total_biomass += biomass_2017[row, col]
        
        years = np.arange(len(pa_pool_timeseries))
        
        # Calculate covariate medians for both pools
        pa_stats = calculate_pool_covariate_stats(pa_pool, clustering_data)
        nonpa_stats = calculate_pool_covariate_stats(nonpa_pool, clustering_data)
        
        # OLS regression
        if method in ['ols', 'both']:
            pa_slope_ols, _, _, _, _ = linregress(years, pa_pool_timeseries)
            pa_relative_slope_ols = (pa_slope_ols / pa_total_biomass) * 100
            
            nonpa_slope_ols, _, _, _, _ = linregress(years, nonpa_pool_timeseries)
            nonpa_relative_slope_ols = (nonpa_slope_ols / nonpa_total_biomass) * 100
        else:
            pa_relative_slope_ols = np.nan
            nonpa_relative_slope_ols = np.nan
        
        # Theil-Sen regression
        if method in ['theilsen', 'both']:
            pa_slope_ts, _, _, _ = theilslopes(pa_pool_timeseries, years)
            pa_relative_slope_ts = (pa_slope_ts / pa_total_biomass) * 100
            
            nonpa_slope_ts, _, _, _ = theilslopes(nonpa_pool_timeseries, years)
            nonpa_relative_slope_ts = (nonpa_slope_ts / nonpa_total_biomass) * 100
        else:
            pa_relative_slope_ts = np.nan
            nonpa_relative_slope_ts = np.nan
        
        # Store results
        result = {
            'cluster_id': cluster_id,
            'pa_total_biomass': pa_total_biomass,
            'nonpa_total_biomass': nonpa_total_biomass,
            # OLS results
            'pa_slope_relative_ols': pa_relative_slope_ols,
            'nonpa_slope_relative_ols': nonpa_relative_slope_ols,
            'delta_slope_ols': pa_relative_slope_ols - nonpa_relative_slope_ols,
            'pa_outperforms_ols': pa_relative_slope_ols > nonpa_relative_slope_ols,
            # Theil-Sen results
            'pa_slope_relative_theilsen': pa_relative_slope_ts,
            'nonpa_slope_relative_theilsen': nonpa_relative_slope_ts,
            'delta_slope_theilsen': pa_relative_slope_ts - nonpa_relative_slope_ts,
            'pa_outperforms_theilsen': pa_relative_slope_ts > nonpa_relative_slope_ts
        }
        
        # Add covariate medians for PA and non-PA pools, plus deltas
        for key in pa_stats.keys():
            result[f'pa_{key}'] = pa_stats[key]
            result[f'nonpa_{key}'] = nonpa_stats[key]
            result[f'delta_{key}'] = pa_stats[key] - nonpa_stats[key]
        
        results.append(result)
    
    return results


def calculate_effectiveness_stats(results, method_suffix='ols'):
    """Calculate effectiveness statistics for a specific regression method"""
    if not results:
        return {}
    
    results_df = pd.DataFrame(results)
    
    # Select columns for the specified method
    outperforms_col = f'pa_outperforms_{method_suffix}'
    delta_slope_col = f'delta_slope_{method_suffix}'
    
    # Overall effectiveness
    effectiveness_pct = results_df[outperforms_col].mean() * 100
    n_pools = len(results_df)
    n_pa_wins = results_df[outperforms_col].sum()
    
    # Delta slope statistics
    delta_slopes = results_df[delta_slope_col].values
    mean_delta = np.mean(delta_slopes)
    median_delta = np.median(delta_slopes)
    std_delta = np.std(delta_slopes, ddof=1)
    
    # Effect size (Cohen's d)
    cohens_d = mean_delta / std_delta if std_delta > 0 else 0
    
    # 95% confidence interval
    std_err = std_delta / np.sqrt(n_pools)
    ci_95_lower = mean_delta - 1.96 * std_err
    ci_95_upper = mean_delta + 1.96 * std_err
    
    return {
        'n_pools': n_pools,
        'n_pa_wins': n_pa_wins,
        'effectiveness_pct': effectiveness_pct,
        'mean_delta_slope': mean_delta,
        'median_delta_slope': median_delta,
        'std_delta_slope': std_delta,
        'cohens_d': cohens_d,
        'std_err': std_err,
        'ci_95_lower': ci_95_lower,
        'ci_95_upper': ci_95_upper
    }
