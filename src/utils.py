"""
Utility functions for statistics and output
"""

import numpy as np
import pandas as pd
import os
import unicodedata
from scipy import stats as scipy_stats
from config import *
from rasterio.warp import reproject, Resampling

# ============================================================================
# STRING NORMALIZATION FOR LANGUAGE-AGNOSTIC MATCHING
# ============================================================================

def normalize_string(text):
    """
    Normalize string for case and accent-insensitive comparison.
    """
    if not isinstance(text, str):
        return text
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove accents using Unicode normalization
    # NFD = Canonical Decomposition (separates base char from accent)
    # Then filter out combining characters (accents)
    text = unicodedata.normalize('NFD', text)
    text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
    
    return text


def normalize_list(string_list):
    """
    Normalize a list of strings.
    
    Parameters:
    -----------
    string_list : list of str
        List of strings to normalize
        
    Returns:
    --------
    list of str
        List of normalized strings
    """
    return [normalize_string(s) for s in string_list]


def case_insensitive_isin(series, values):
    """
    Check if series values are in a list, ignoring case and accents.
    
    Parameters:
    -----------
    series : pd.Series
        Pandas series to check
    values : list
        List of values to check against
        
    Returns:
    --------
    pd.Series of bool
        Boolean mask
        
    Example:
    --------
    >>> df = pd.DataFrame({'FIGURA_LP': ['Parque Nacional', 'Reserva Natural']})
    >>> case_insensitive_isin(df['FIGURA_LP'], ['parque nacional'])
    0    True
    1    False
    dtype: bool
    """
    normalized_series = series.apply(normalize_string)
    normalized_values = normalize_list(values)
    return normalized_series.isin(normalized_values)


# GEOSPATIAL

def align_raster_to_reference(
    src_data,
    src_profile,
    reference_profile,
    resampling_method=Resampling.nearest
):
    """
    Reproject, resample, and align a raster to match a reference dataset's
    CRS, extent, and resolution.
    
    Parameters:
    -----------
    src_data : np.ndarray
        Source raster data array (can be 2D for single band or 3D for multi-band)
        Shape should be (height, width) or (bands, height, width)
    src_profile : dict
        Rasterio profile dict of the source data containing 'crs', 'transform', 
        'width', 'height'
    reference_profile : dict
        Rasterio profile dict containing 'crs', 'transform', 'width', 'height'
        from the reference dataset
    resampling_method : rasterio.enums.Resampling
        Resampling method to use (default: nearest)
        Common options: nearest, bilinear, cubic, average, mode
    
    Returns:
    --------
    aligned_array : np.ndarray
        The aligned raster data as a numpy array
    out_profile : dict
        Profile of the aligned raster
    """
    # Ensure src_data is 3D (bands, height, width)
    if src_data.ndim == 2:
        src_data = src_data[np.newaxis, :, :]
    
    # Extract source parameters
    src_crs = src_profile['crs']
    src_transform = src_profile['transform']
    
    # Extract reference parameters
    dst_crs = reference_profile['crs']
    dst_transform = reference_profile['transform']
    dst_width = reference_profile['width']
    dst_height = reference_profile['height']
    
    # Create output array
    num_bands = src_data.shape[0]
    aligned_array = np.empty(
        (num_bands, dst_height, dst_width),
        dtype=src_data.dtype
    )
    
    # Reproject each band
    for i in range(num_bands):
        reproject(
            source=src_data[i],
            destination=aligned_array[i],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling_method
        )
    
    # Create output profile
    out_profile = src_profile.copy()
    out_profile.update({
        'crs': dst_crs,
        'transform': dst_transform,
        'width': dst_width,
        'height': dst_height,
        'count': num_bands
    })
    
    # If input was 2D, return 2D
    if num_bands == 1:
        aligned_array = aligned_array[0]
    
    return aligned_array, out_profile

# ============================================================================
# STATISTICS FUNCTIONS
# ============================================================================


def calculate_overall_statistics(replica_summaries, scenario_name):
    """
    Calculate statistics across all replicas for a single scenario
    
    Parameters:
    - replica_summaries: list of dicts with replica-level summaries
    - scenario_name: name of the scenario
    
    Returns:
    - overall_stats: dict with statistics across replicas
    """
    if not replica_summaries:
        return {'n_replicas': 0, 'scenario': scenario_name}
    
    # Extract key metrics across replicas - OLS
    effectiveness_ols = [r.get('effectiveness_pct_ols', np.nan) for r in replica_summaries]
    mean_deltas_ols = [r.get('mean_delta_ols', np.nan) for r in replica_summaries]
    
    # Extract key metrics - Theil-Sen
    effectiveness_ts = [r.get('effectiveness_pct_ts', np.nan) for r in replica_summaries]
    mean_deltas_ts = [r.get('mean_delta_ts', np.nan) for r in replica_summaries]
    
    # Calculate statistics
    def calc_stats(values):
        # Filter out NaN values
        valid_values = [v for v in values if not np.isnan(v)]
        if len(valid_values) == 0:
            return {
                'mean': np.nan,
                'std': np.nan,
                'min': np.nan,
                'max': np.nan,
                'median': np.nan,
                'q25': np.nan,
                'q75': np.nan,
                'ci_95_lower': np.nan,
                'ci_95_upper': np.nan,
                'n_valid': 0
            }
        return {
            'mean': np.mean(valid_values),
            'std': np.std(valid_values),
            'min': np.min(valid_values),
            'max': np.max(valid_values),
            'median': np.median(valid_values),
            'q25': np.percentile(valid_values, 25),
            'q75': np.percentile(valid_values, 75),
            'ci_95_lower': np.percentile(valid_values, 2.5),
            'ci_95_upper': np.percentile(valid_values, 97.5),
            'n_valid': len(valid_values)
        }
    
    overall_stats = {
        'scenario': scenario_name,
        'n_replicas': len(replica_summaries),
        # OLS statistics
        'effectiveness_ols': calc_stats(effectiveness_ols),
        'delta_slope_ols': calc_stats(mean_deltas_ols),
        # Theil-Sen statistics
        'effectiveness_ts': calc_stats(effectiveness_ts),
        'delta_slope_ts': calc_stats(mean_deltas_ts),
    }
    
    # Statistical tests - OLS
    valid_eff_ols = [v for v in effectiveness_ols if not np.isnan(v)]
    if len(valid_eff_ols) > 1:
        t_stat, p_val = scipy_stats.ttest_1samp(valid_eff_ols, 50.0)
        overall_stats['effectiveness_vs_50_ttest_ols'] = {
            't_statistic': t_stat,
            'p_value': p_val,
            'significant': p_val < 0.05,
            'n_valid': len(valid_eff_ols)
        }
    
    valid_delta_ols = [v for v in mean_deltas_ols if not np.isnan(v)]
    if len(valid_delta_ols) > 1:
        t_stat, p_val = scipy_stats.ttest_1samp(valid_delta_ols, 0)
        overall_stats['delta_slope_vs_0_ttest_ols'] = {
            't_statistic': t_stat,
            'p_value': p_val,
            'significant': p_val < 0.05,
            'n_valid': len(valid_delta_ols)
        }
    
    # Statistical tests - Theil-Sen
    valid_eff_ts = [v for v in effectiveness_ts if not np.isnan(v)]
    if len(valid_eff_ts) > 1:
        t_stat, p_val = scipy_stats.ttest_1samp(valid_eff_ts, 50.0)
        overall_stats['effectiveness_vs_50_ttest_ts'] = {
            't_statistic': t_stat,
            'p_value': p_val,
            'significant': p_val < 0.05,
            'n_valid': len(valid_eff_ts)
        }
    
    valid_delta_ts = [v for v in mean_deltas_ts if not np.isnan(v)]
    if len(valid_delta_ts) > 1:
        t_stat, p_val = scipy_stats.ttest_1samp(valid_delta_ts, 0)
        overall_stats['delta_slope_vs_0_ttest_ts'] = {
            't_statistic': t_stat,
            'p_value': p_val,
            'significant': p_val < 0.05,
            'n_valid': len(valid_delta_ts)
        }
    
    return overall_stats


def print_scenario_results(overall_stats, scenario_name):
    """Print results for a single scenario"""
    print(f"\n{'='*70}")
    print(f"SCENARIO: {scenario_name}")
    print('='*70)
    
    # Check if we have valid data
    n_valid_ols = overall_stats.get('effectiveness_ols', {}).get('n_valid', 0)
    n_valid_ts = overall_stats.get('effectiveness_ts', {}).get('n_valid', 0)
    
    if n_valid_ols == 0 and n_valid_ts == 0:
        print(f"\nWARNING: No valid matches created for {scenario_name}.")
        return
    
    # Print OLS results
    print(f"\nOLS REGRESSION RESULTS (n_valid={n_valid_ols}):")
    eff_ols = overall_stats.get('effectiveness_ols', {})
    delta_ols = overall_stats.get('delta_slope_ols', {})
    
    if n_valid_ols > 0:
        print(f"  PA effectiveness: {eff_ols['mean']:.1f}% Ã‚Â± {eff_ols['std']:.1f}%")
        print(f"  Mean delta slope: {delta_ols['mean']:+.3f} Ã‚Â± {delta_ols['std']:.3f} %/year")
        print(f"  95% CI: [{delta_ols['ci_95_lower']:+.3f}, {delta_ols['ci_95_upper']:+.3f}]")
    
    # Print Theil-Sen results
    print(f"\nTHEIL-SEN REGRESSION RESULTS (n_valid={n_valid_ts}):")
    eff_ts = overall_stats.get('effectiveness_ts', {})
    delta_ts = overall_stats.get('delta_slope_ts', {})
    
    if n_valid_ts > 0:
        print(f"  PA effectiveness: {eff_ts['mean']:.1f}% Ã‚Â± {eff_ts['std']:.1f}%")
        print(f"  Mean delta slope: {delta_ts['mean']:+.3f} Ã‚Â± {delta_ts['std']:.3f} %/year")
        print(f"  95% CI: [{delta_ts['ci_95_lower']:+.3f}, {delta_ts['ci_95_upper']:+.3f}]")
    
    # Statistical significance
    print(f"\nSTATISTICAL TESTS:")
    
    eff_test_ols = overall_stats.get('effectiveness_vs_50_ttest_ols', {})
    if eff_test_ols.get('n_valid', 0) > 1:
        sig_marker = '***' if eff_test_ols['p_value'] < 0.001 else '**' if eff_test_ols['p_value'] < 0.01 else '*' if eff_test_ols['p_value'] < 0.05 else 'ns'
        print(f"  OLS effectiveness  50%:  t={eff_test_ols['t_statistic']:.2f}, p={eff_test_ols['p_value']:.4f} {sig_marker}")
    
    eff_test_ts = overall_stats.get('effectiveness_vs_50_ttest_ts', {})
    if eff_test_ts.get('n_valid', 0) > 1:
        sig_marker = '***' if eff_test_ts['p_value'] < 0.001 else '**' if eff_test_ts['p_value'] < 0.01 else '*' if eff_test_ts['p_value'] < 0.05 else 'ns'
        print(f"  Theil-Sen effectiveness  50%:  t={eff_test_ts['t_statistic']:.2f}, p={eff_test_ts['p_value']:.4f} {sig_marker}")


def save_all_results(all_scenario_results, n_replicas, raw_covariate_results=None, stratification_type = None):
    """
    Save comprehensive results from all scenarios to a single file
    
    Parameters:
    - all_scenario_results: dict mapping scenario_name -> {'pool_results': [...], 'replica_summaries': [...], 'overall_stats': {...}}
    - n_replicas: number of replicas run
    - raw_covariate_results: dict with raw PA vs non-PA covariate distributions (optional)
    """
    print(f"\nSaving all results to {OUTPUT_PATH}...")
    
    arrays = {}
    
    # Save results for each scenario
    for scenario_name, results_dict in all_scenario_results.items():
        pool_results = results_dict.get('pool_results', [])
        replica_summaries = results_dict.get('replica_summaries', [])
        overall_stats = results_dict.get('overall_stats', {})
        cluster_info = results_dict.get('cluster_info', [])
        
        prefix = scenario_name.replace(' ', '_').replace('-', '_').lower()
        
        # Pool-level results
        if pool_results:
            pool_df = pd.DataFrame(pool_results)
            for col in pool_df.columns:
                arrays[f'{prefix}_pool_{col}'] = pool_df[col].values
        
        # Replica-level summaries
        if replica_summaries:
            replica_df = pd.DataFrame(replica_summaries)
            for col in replica_df.columns:
                arrays[f'{prefix}_replica_{col}'] = replica_df[col].values
                
        # Cluster quality info
        if cluster_info:
            cluster_df = pd.DataFrame(cluster_info)
            for col in cluster_df.columns:
                arrays[f'{prefix}_cluster_{col}'] = cluster_df[col].values
            print(f"  {scenario_name}: Saved {len(cluster_info)} cluster quality records")
        
        # Aggregated cluster quality metrics
        aggregated_cluster_quality = results_dict.get('aggregated_cluster_quality', {})
        if aggregated_cluster_quality:
            for metric_name, metric_value in aggregated_cluster_quality.items():
                arrays[f'{prefix}_aggr_cluster_{metric_name}'] = np.array([metric_value])
            print(f"  {scenario_name}: Saved {len(aggregated_cluster_quality)} aggregated cluster quality metrics")

        # Overall statistics
        for stat_category, stat_values in overall_stats.items():
            if isinstance(stat_values, dict):
                if 'ttest' in stat_category:
                    for key, value in stat_values.items():
                        arrays[f'{prefix}_overall_{stat_category}_{key}'] = np.array([value])
                else:
                    for key, value in stat_values.items():
                        arrays[f'{prefix}_overall_{stat_category}_{key}'] = np.array([value])
            else:
                arrays[f'{prefix}_overall_{stat_category}'] = np.array([stat_values])
    
    # Raw covariate distributions (PA vs non-PA, unbuffered)
    if raw_covariate_results is not None:
        print(f"\n  Adding raw covariate distributions...")
        for key, value in raw_covariate_results.items():
            arrays[key] = value
        print(f"    Added {len(raw_covariate_results)} raw covariate arrays")
    
    # Configuration parameters
    arrays['n_replicas'] = np.array([n_replicas])
    arrays['edge_buffer_km'] = np.array([EDGE_BUFFER_KM])
    arrays['regression_method'] = np.array([REGRESSION_METHOD], dtype='U50')
    arrays['stratification'] = np.array([stratification_type])
    arrays['cluster_size'] = np.array([BASELINE_CLUSTER_SIZE])
    arrays['pool_size'] = np.array([POOL_SIZE])
    arrays['fixed_nonpa_sample_rate'] = np.array([FIXED_NONPA_SAMPLE_RATE])
    
    # Save
    np.savez_compressed(OUTPUT_PATH, **arrays)
    
    print(f"Results saved to: {OUTPUT_PATH}")
    print(f"File size: {os.path.getsize(OUTPUT_PATH)/1024/1024:.1f} MB")
    
    # Print summary
    print(f"\nSaved data includes:")
    for scenario_name in all_scenario_results.keys():
        n_pools = len(all_scenario_results[scenario_name].get('pool_results', []))
        n_replicas_saved = len(all_scenario_results[scenario_name].get('replica_summaries', []))
        print(f"  {scenario_name}: {n_pools:,} pool results, {n_replicas_saved} replica summaries")


def print_comparative_summary(all_scenario_results):
    """Print a comparative summary across all scenarios"""
    print(f"\n{'='*70}")
    print("COMPARATIVE SUMMARY - ALL SCENARIOS")
    print('='*70)
    print("\nTheil-Sen Regression Results:")
    print(f"{'Scenario':<30} {'Effectiveness':<20} {'Delta Slope':<25} {'p-value':<10}")
    print('-'*85)
    
    for scenario_name, results_dict in all_scenario_results.items():
        overall_stats = results_dict.get('overall_stats', {})
        
        eff_ts = overall_stats.get('effectiveness_ts', {})
        delta_ts = overall_stats.get('delta_slope_ts', {})
        test_ts = overall_stats.get('effectiveness_vs_50_ttest_ts', {})
        
        if eff_ts.get('n_valid', 0) > 0:
            eff_str = f"{eff_ts['mean']:.1f}% Ã‚Â± {eff_ts['std']:.1f}%"
            delta_str = f"{delta_ts['mean']:+.3f} Ã‚Â± {delta_ts['std']:.3f}"
            pval_str = f"{test_ts.get('p_value', np.nan):.4f}" if test_ts.get('n_valid', 0) > 0 else "N/A"
            
            print(f"{scenario_name:<30} {eff_str:<20} {delta_str:<25} {pval_str:<10}")
        else:
            print(f"{scenario_name:<30} {'No matches':<20} {'N/A':<25} {'N/A':<10}")
    
    print('='*85)


def extract_raw_covariates(pa_mask, nonpa_mask, all_covariates, subsample_rate=0.1):
    """
    Extract raw covariate distributions for PA vs non-PA (unbuffered).
    
    This provides baseline statistics showing how PA and non-PA areas differ
    BEFORE any matching or control for confounders.
    
    Parameters:
    - pa_mask: boolean mask for PA pixels (unbuffered)
    - nonpa_mask: boolean mask for non-PA pixels (unbuffered)
    - all_covariates: dict of {covariate_name: 2D array}
    - subsample_rate: fraction of pixels to save (to reduce file size)
    
    Returns:
    - results: dict with raw values and statistics for each covariate
    """
    print("\n" + "="*70)
    print("EXTRACTING RAW COVARIATE DISTRIBUTIONS (PA vs non-PA)")
    print("="*70)
    
    results = {}
    
    for cov_name, cov_array in all_covariates.items():
        if cov_array is None:
            print(f"  {cov_name}: SKIPPED (not available)")
            continue
        
        print(f"  Processing {cov_name}...")
        
        # Extract values for PA and non-PA
        pa_values = cov_array[pa_mask & ~np.isnan(cov_array)]
        nonpa_values = cov_array[nonpa_mask & ~np.isnan(cov_array)]
        
        if len(pa_values) == 0 or len(nonpa_values) == 0:
            print(f"    WARNING: No valid values for {cov_name}")
            continue
        
        # Subsample to reduce file size
        pa_sample_size = int(len(pa_values) * subsample_rate)
        nonpa_sample_size = int(len(nonpa_values) * subsample_rate)
        
        pa_sample = np.random.choice(pa_values, size=pa_sample_size, replace=False)
        nonpa_sample = np.random.choice(nonpa_values, size=nonpa_sample_size, replace=False)
        
        # Save subsampled raw values
        results[f'raw_{cov_name}_pa'] = pa_sample
        results[f'raw_{cov_name}_nonpa'] = nonpa_sample
        
        # Calculate statistics
        results[f'raw_{cov_name}_pa_mean'] = np.mean(pa_values)
        results[f'raw_{cov_name}_pa_median'] = np.median(pa_values)
        results[f'raw_{cov_name}_pa_std'] = np.std(pa_values)
        results[f'raw_{cov_name}_pa_q25'] = np.percentile(pa_values, 25)
        results[f'raw_{cov_name}_pa_q75'] = np.percentile(pa_values, 75)
        
        results[f'raw_{cov_name}_nonpa_mean'] = np.mean(nonpa_values)
        results[f'raw_{cov_name}_nonpa_median'] = np.median(nonpa_values)
        results[f'raw_{cov_name}_nonpa_std'] = np.std(nonpa_values)
        results[f'raw_{cov_name}_nonpa_q25'] = np.percentile(nonpa_values, 25)
        results[f'raw_{cov_name}_nonpa_q75'] = np.percentile(nonpa_values, 75)
        
        # Print summary
        print(f"    PA: mean={results[f'raw_{cov_name}_pa_mean']:.3f}, "
              f"median={results[f'raw_{cov_name}_pa_median']:.3f}")
        print(f"    non-PA: mean={results[f'raw_{cov_name}_nonpa_mean']:.3f}, "
              f"median={results[f'raw_{cov_name}_nonpa_median']:.3f}")
    
    print(f"\nRaw covariate extraction complete.")
    print(f"  Total arrays saved: {len([k for k in results.keys() if k.startswith('raw_')])}")
    
    return results
