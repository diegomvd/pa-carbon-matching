"""
Four scenarios for PA effectiveness analysis:
1. No Control - Random pools (no matching)
2. Biomass Only - K-means clustering on biomass alone
3. Climate + Biomass - K-means on biomass + climate variables
4. Climate + Biomass + Topography - K-means on biomass + climate + topography variables
5. Full Control - K-means on biomass + climate + accesibility
"""

import numpy as np
from core_analysis import (
    subsample_clustering_data,
    create_random_pools,
    perform_clustering,
    calculate_pool_slopes_robust,
    calculate_effectiveness_stats,
    aggregate_cluster_quality_metrics
)
from config import *


def run_scenario_no_control(full_clustering_data, reference_ratio, n_replicas, pa_type='All_PAs'):
    """
    Scenario 1: No Control - Random pools without any matching
    
    Returns:
    - pool_results: list of all pool-level results
    - replica_summaries: list of replica-level summaries
    """
    print(f"\n{'='*70}")
    print(f"SCENARIO 1: NO CONTROL (Random Pools) - {pa_type}")
    print('='*70)
    
    all_pool_results = []
    replica_summaries = []
    all_cluster_info = []
    
    # Target number of pool pairs (using similar logic as matching scenarios)
    n_pool_pairs_target = 5000
    
    for replica in range(n_replicas):
        # Set random seed
        np.random.seed(KMEANS_RANDOM_STATE_BASE + replica)
        
        if replica % 10 == 0 or replica < 5:
            print(f"  Replica {replica + 1}/{n_replicas}")
        
        # Subsample data
        clustering_data = subsample_clustering_data(full_clustering_data, reference_ratio)
        
        # Create random pools (no matching)
        pool_pairs = create_random_pools(clustering_data, n_pool_pairs_target, replica_id=replica)
        
        # Calculate slopes
        pool_results = calculate_pool_slopes_robust(pool_pairs, clustering_data, method=REGRESSION_METHOD)
        
        # Add metadata
        for result in pool_results:
            result['replica'] = replica
            result['pa_type'] = pa_type
            result['scenario'] = 'no_control'
        
        all_pool_results.extend(pool_results)
        
        # Calculate effectiveness stats
        stats_ols = calculate_effectiveness_stats(pool_results, 'ols')
        stats_ts = calculate_effectiveness_stats(pool_results, 'theilsen')
        
        replica_summary = {
            'replica': replica,
            'pa_type': pa_type,
            'scenario': 'no_control',
            'n_pools': stats_ols.get('n_pools', 0),
            # OLS
            'effectiveness_pct_ols': stats_ols.get('effectiveness_pct', np.nan),
            'mean_delta_ols': stats_ols.get('mean_delta_slope', np.nan),
            'cohens_d_ols': stats_ols.get('cohens_d', np.nan),
            # Theil-Sen
            'effectiveness_pct_ts': stats_ts.get('effectiveness_pct', np.nan),
            'mean_delta_ts': stats_ts.get('mean_delta_slope', np.nan),
            'cohens_d_ts': stats_ts.get('cohens_d', np.nan),
        }
        
        replica_summaries.append(replica_summary)
    
    return all_pool_results, replica_summaries, [], {}


def run_scenario_biomass_only(full_clustering_data, reference_ratio, n_replicas, pa_type='All_PAs'):
    """
    Scenario 2: Biomass Only - K-means clustering on biomass alone
    
    Returns:
    - pool_results: list of all pool-level results
    - replica_summaries: list of replica-level summaries
    """
    print(f"\n{'='*70}")
    print(f"SCENARIO 2: BIOMASS ONLY - {pa_type}")
    print('='*70)
    
    all_pool_results = []
    replica_summaries = []
    all_cluster_info = []
    
    for replica in range(n_replicas):
        # Set random seed
        np.random.seed(KMEANS_RANDOM_STATE_BASE + replica)
        
        if replica % 10 == 0 or replica < 5:
            print(f"  Replica {replica + 1}/{n_replicas}")
        
        # Subsample data
        clustering_data = subsample_clustering_data(full_clustering_data, reference_ratio)
        
        # Perform clustering with biomass only
        matched_pairs, cluster_info = perform_clustering(
            clustering_data, 
            BASELINE_CLUSTER_SIZE, 
            feature_spec='biomass',
            replica_id=replica, 
            pa_type=pa_type
        )
        all_cluster_info.extend(cluster_info)
        
        # Calculate slopes
        pool_results = calculate_pool_slopes_robust(matched_pairs, clustering_data, method=REGRESSION_METHOD)
        
        # Add metadata
        for result in pool_results:
            result['replica'] = replica
            result['pa_type'] = pa_type
            result['scenario'] = 'biomass_only'
        
        all_pool_results.extend(pool_results)
        
        # Calculate effectiveness stats
        stats_ols = calculate_effectiveness_stats(pool_results, 'ols')
        stats_ts = calculate_effectiveness_stats(pool_results, 'theilsen')
        
        replica_summary = {
            'replica': replica,
            'pa_type': pa_type,
            'scenario': 'biomass_only',
            'n_pools': stats_ols.get('n_pools', 0),
            'n_clusters': len(cluster_info),
            # OLS
            'effectiveness_pct_ols': stats_ols.get('effectiveness_pct', np.nan),
            'mean_delta_ols': stats_ols.get('mean_delta_slope', np.nan),
            'cohens_d_ols': stats_ols.get('cohens_d', np.nan),
            # Theil-Sen
            'effectiveness_pct_ts': stats_ts.get('effectiveness_pct', np.nan),
            'mean_delta_ts': stats_ts.get('mean_delta_slope', np.nan),
            'cohens_d_ts': stats_ts.get('cohens_d', np.nan),
        }
        
        replica_summaries.append(replica_summary)
    
    # Aggregate cluster quality metrics across all replicas
    aggregated_cluster_quality = {}
    if all_cluster_info:
        aggregated_cluster_quality = aggregate_cluster_quality_metrics(all_cluster_info)
        print(f"\nCluster Quality Summary ({len(all_cluster_info)} clusters):")
        for key, value in aggregated_cluster_quality.items():
            if 'median_of_median_diffs' in key:
                cov = key.replace('_median_of_median_diffs', '')
                print(f"  {cov}: median diff = {value:.3f}")
    
    return all_pool_results, replica_summaries, all_cluster_info, aggregated_cluster_quality


def run_scenario_climate_biomass(full_clustering_data, reference_ratio, n_replicas, pa_type='All_PAs'):
    """
    Scenario 3: Climate + Biomass - K-means on biomass + climate variables
    
    Returns:
    - pool_results: list of all pool-level results
    - replica_summaries: list of replica-level summaries
    """
    print(f"\n{'='*70}")
    print(f"SCENARIO 3: CLIMATE + BIOMASS - {pa_type}")
    print('='*70)
    
    all_pool_results = []
    replica_summaries = []
    all_cluster_info = []
    
    for replica in range(n_replicas):
        # Set random seed
        np.random.seed(KMEANS_RANDOM_STATE_BASE + replica)
        
        if replica % 10 == 0 or replica < 5:
            print(f"  Replica {replica + 1}/{n_replicas}")
        
        # Subsample data
        clustering_data = subsample_clustering_data(full_clustering_data, reference_ratio)
        
        # Perform clustering with climate + biomass
        matched_pairs, cluster_info = perform_clustering(
            clustering_data, 
            BASELINE_CLUSTER_SIZE, 
            feature_spec='climate_biomass',
            replica_id=replica, 
            pa_type=pa_type
        )
        all_cluster_info.extend(cluster_info)
        
        # Calculate slopes
        pool_results = calculate_pool_slopes_robust(matched_pairs, clustering_data, method=REGRESSION_METHOD)
        
        # Add metadata
        for result in pool_results:
            result['replica'] = replica
            result['pa_type'] = pa_type
            result['scenario'] = 'climate_biomass'
        
        all_pool_results.extend(pool_results)
        
        # Calculate effectiveness stats
        stats_ols = calculate_effectiveness_stats(pool_results, 'ols')
        stats_ts = calculate_effectiveness_stats(pool_results, 'theilsen')
        
        replica_summary = {
            'replica': replica,
            'pa_type': pa_type,
            'scenario': 'climate_biomass',
            'n_pools': stats_ols.get('n_pools', 0),
            'n_clusters': len(cluster_info),
            # OLS
            'effectiveness_pct_ols': stats_ols.get('effectiveness_pct', np.nan),
            'mean_delta_ols': stats_ols.get('mean_delta_slope', np.nan),
            'cohens_d_ols': stats_ols.get('cohens_d', np.nan),
            # Theil-Sen
            'effectiveness_pct_ts': stats_ts.get('effectiveness_pct', np.nan),
            'mean_delta_ts': stats_ts.get('mean_delta_slope', np.nan),
            'cohens_d_ts': stats_ts.get('cohens_d', np.nan),
        }
        
        replica_summaries.append(replica_summary)
    
    # Aggregate cluster quality metrics across all replicas
    aggregated_cluster_quality = {}
    if all_cluster_info:
        aggregated_cluster_quality = aggregate_cluster_quality_metrics(all_cluster_info)
        print(f"\nCluster Quality Summary ({len(all_cluster_info)} clusters):")
        for key, value in aggregated_cluster_quality.items():
            if 'median_of_median_diffs' in key:
                cov = key.replace('_median_of_median_diffs', '')
                print(f"  {cov}: median diff = {value:.3f}")
    
    return all_pool_results, replica_summaries, all_cluster_info, aggregated_cluster_quality

def run_scenario_climate_biomass_topography(full_clustering_data, reference_ratio, n_replicas, pa_type='All_PAs'):
    """                                                                                                                                                       
    Scenario 3: Climate + Biomass - K-means on biomass + climate variables + topography                                                                                   
                                                                                                                                                            
    Returns:                                                                                                                                                  
    - pool_results: list of all pool-level results                                                                                                            
    - replica_summaries: list of replica-level summaries                                                                                                      
    """
    print(f"\n{'='*70}")
    print(f"SCENARIO 3: CLIMATE + BIOMASS - {pa_type}")
    print('='*70)


    all_pool_results = []
    replica_summaries = []
    all_cluster_info = []

    for replica in range(n_replicas):
        # Set random seed                                                                                                                                     
        np.random.seed(KMEANS_RANDOM_STATE_BASE + replica)

        if replica % 10 == 0 or replica < 5:
            print(f"  Replica {replica + 1}/{n_replicas}")

        # Subsample data                                                                                                                                      
        clustering_data = subsample_clustering_data(full_clustering_data, reference_ratio)

        # Perform clustering with climate + biomass                                                                                                           
        matched_pairs, cluster_info = perform_clustering(
            clustering_data,
            BASELINE_CLUSTER_SIZE,
            feature_spec='climate_biomass_topography',
            replica_id=replica,
            pa_type=pa_type
        )
        all_cluster_info.extend(cluster_info)

        # Calculate slopes                                                                                                                                    
        pool_results = calculate_pool_slopes_robust(matched_pairs, clustering_data, method=REGRESSION_METHOD)

        # Add metadata                                                                                                                                        
        for result in pool_results:
            result['replica'] = replica
            result['pa_type'] = pa_type
            result['scenario'] = 'climate_biomass_topography'

        all_pool_results.extend(pool_results)

        # Calculate effectiveness stats                                                                                                                       
        stats_ols = calculate_effectiveness_stats(pool_results, 'ols')
        stats_ts = calculate_effectiveness_stats(pool_results, 'theilsen')

        replica_summary = {
            'replica': replica,
            'pa_type': pa_type,
            'scenario': 'climate_biomass_topography',
            'n_pools': stats_ols.get('n_pools', 0),
            'n_clusters': len(cluster_info),
            # OLS                                                                                                                                             
            'effectiveness_pct_ols': stats_ols.get('effectiveness_pct', np.nan),
            'mean_delta_ols': stats_ols.get('mean_delta_slope', np.nan),
            'cohens_d_ols': stats_ols.get('cohens_d', np.nan),
            # Theil-Sen                                                                                                                                       
            'effectiveness_pct_ts': stats_ts.get('effectiveness_pct', np.nan),
            'mean_delta_ts': stats_ts.get('mean_delta_slope', np.nan),
            'cohens_d_ts': stats_ts.get('cohens_d', np.nan),
        }

        replica_summaries.append(replica_summary)

    # Aggregate cluster quality metrics across all replicas                                                                                                   
    aggregated_cluster_quality = {}
    if all_cluster_info:
        aggregated_cluster_quality = aggregate_cluster_quality_metrics(all_cluster_info)
        print(f"\nCluster Quality Summary ({len(all_cluster_info)} clusters):")
        for key, value in aggregated_cluster_quality.items():
            if 'median_of_median_diffs' in key:
                cov = key.replace('_median_of_median_diffs', '')
                print(f"  {cov}: median diff = {value:.3f}")

    return all_pool_results, replica_summaries, all_cluster_info, aggregated_cluster_quality


def run_scenario_full_control(full_clustering_data, reference_ratio, n_replicas, pa_type='All_PAs'):
    """
    Scenario 4: Full Control - K-means on biomass + climate + topography + accessibility
    
    Returns:
    - pool_results: list of all pool-level results
    - replica_summaries: list of replica-level summaries
    """
    print(f"\n{'='*70}")
    print(f"SCENARIO 4: FULL CONTROL (with Accessibility) - {pa_type}")
    print('='*70)
    
    # Check if accessibility is available
    if full_clustering_data.get('accessibility') is None:
        print("WARNING: Accessibility data not available. This scenario will use same features as scenario 3.")
    
    all_pool_results = []
    replica_summaries = []
    all_cluster_info = []
    
    for replica in range(n_replicas):
        # Set random seed
        np.random.seed(KMEANS_RANDOM_STATE_BASE + replica)
        
        if replica % 10 == 0 or replica < 5:
            print(f"  Replica {replica + 1}/{n_replicas}")
        
        # Subsample data
        clustering_data = subsample_clustering_data(full_clustering_data, reference_ratio)
        
        # Perform clustering with full controls (includes human footprint if available)
        matched_pairs, cluster_info = perform_clustering(
            clustering_data, 
            BASELINE_CLUSTER_SIZE, 
            feature_spec='full',
            replica_id=replica, 
            pa_type=pa_type
        )
        all_cluster_info.extend(cluster_info)
        
        # Calculate slopes
        pool_results = calculate_pool_slopes_robust(matched_pairs, clustering_data, method=REGRESSION_METHOD)
        
        # Add metadata
        for result in pool_results:
            result['replica'] = replica
            result['pa_type'] = pa_type
            result['scenario'] = 'full_control'
        
        all_pool_results.extend(pool_results)
        
        # Calculate effectiveness stats
        stats_ols = calculate_effectiveness_stats(pool_results, 'ols')
        stats_ts = calculate_effectiveness_stats(pool_results, 'theilsen')
        
        replica_summary = {
            'replica': replica,
            'pa_type': pa_type,
            'scenario': 'full_control',
            'n_pools': stats_ols.get('n_pools', 0),
            'n_clusters': len(cluster_info),
            # OLS
            'effectiveness_pct_ols': stats_ols.get('effectiveness_pct', np.nan),
            'mean_delta_ols': stats_ols.get('mean_delta_slope', np.nan),
            'cohens_d_ols': stats_ols.get('cohens_d', np.nan),
            # Theil-Sen
            'effectiveness_pct_ts': stats_ts.get('effectiveness_pct', np.nan),
            'mean_delta_ts': stats_ts.get('mean_delta_slope', np.nan),
            'cohens_d_ts': stats_ts.get('cohens_d', np.nan),
        }
        
        replica_summaries.append(replica_summary)
    
    # Aggregate cluster quality metrics across all replicas
    aggregated_cluster_quality = {}
    if all_cluster_info:
        aggregated_cluster_quality = aggregate_cluster_quality_metrics(all_cluster_info)
        print(f"\nCluster Quality Summary ({len(all_cluster_info)} clusters):")
        for key, value in aggregated_cluster_quality.items():
            if 'median_of_median_diffs' in key:
                cov = key.replace('_median_of_median_diffs', '')
                print(f"  {cov}: median diff = {value:.3f}")
    
    return all_pool_results, replica_summaries, all_cluster_info, aggregated_cluster_quality