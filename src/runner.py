#!/usr/bin/env python3
"""
Main runner for PA Effectiveness Analysis - Progressive Control Scenarios

This script runs progressive control scenarios:
1. No Control - Random pools
2. Biomass Only - K-means on biomass
3. Climate + Biomass - K-means on biomass + climate (baseline + anomalies + extremes)
4. Climate + Biomass + Topography - K-means on biomass + climate + topography
5. Full Control - K-means on biomass + climate + topography + accessibility

All scenarios use the same edge buffer, sampling strategy, and data preprocessing.
"""

import sys
import os
import argparse
from rasterio.features import geometry_mask
import numpy as np

# Import modules
from config import *
from dataloaders import (
    load_biomass_timeseries,
    load_baseline_climate,
    load_climate_anomalies,
    load_accessibility,
    load_slope,
    load_elevation,
    load_pa_data,
    extract_pa_designations,
    stratify_pa_by_size_bins,
    calculate_climate_anomaly_metrics,
    create_buffered_pa_mask
)
from core_analysis import (
    prepare_full_clustering_data
)
from matching_scenarios import (
    run_scenario_no_control,
    run_scenario_biomass_only,
    run_scenario_climate_biomass,
    run_scenario_full_control,
    run_scenario_climate_biomass_topography
)
from utils import (
    align_raster_to_reference,
    calculate_overall_statistics,
    print_scenario_results,
    save_all_results,
    print_comparative_summary,
    extract_raw_covariates
)

from pathlib import Path
import geopandas as gpd


def main():
    """Main function to run all scenarios"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='PA Effectiveness Analysis - Progressive Control Scenarios',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python runner.py 100                              # 100 replicas, designation stratification (default)
  python runner.py 100 --stratification designation # Same as above
  python runner.py 100 --stratification size        # 100 replicas, size-based stratification
  python runner.py 100 --stratification both        # 100 replicas, BOTH designation and size (2x computation)
  python runner.py 1 --stratification size          # Quick test with size stratification
        """
    )
    
    parser.add_argument(
        'n_replicas',
        type=int,
        nargs='?',
        default=N_REPLICAS_QUICK,
        help=f'Number of replicas to run (default: {N_REPLICAS_QUICK} for quick test, {N_REPLICAS_DEFINITIVE} for definitive analysis)'
    )
    
    parser.add_argument(
        '--stratification',
        type=str,
        choices=['designation', 'size', 'both'],
        default=STRATIFICATION_TYPE,
        help='PA stratification type: "designation" (by PA type), "size" (by PA area), or "both" (runs both stratifications) (default: %(default)s)'
    )
    
    args = parser.parse_args()
    n_replicas = args.n_replicas
    stratification_type = args.stratification
    
    print("="*70)
    print("PA EFFECTIVENESS ANALYSIS - ALL SCENARIOS")
    print("="*70)
    print("\nConfiguration:")
    print(f"  Edge buffer: {EDGE_BUFFER_KM} km (two-sided)")
    print(f"  Regression methods: {REGRESSION_METHOD}")
    print(f"  Stratification type: {stratification_type}")
    print(f"  Number of replicas: {n_replicas}")
    print(f"  Sampling: Fixed 5% non-PA, PA adjusted to maintain Spain-wide ratio")
    print("\nScenarios to run:")
    print("  1. No Control (random pools)")
    print("  2. Biomass Only")
    print("  3. Biomass + Climate")
    print("  4. Biomass + Climate + Topography")
    print("  5. Full Control (Biomass + Climate + Topography + Accessibility)")
    
    if stratification_type == 'both':
        print(f"\nRunning BOTH designation and size stratifications")
        print(f"   This will approximately DOUBLE computation time!")
    
    if n_replicas < 10:
        print(f"\nRunning with only {n_replicas} replica(s) - for quick testing only!")
        print(f"   For definitive analysis, use: python {sys.argv[0]} {N_REPLICAS_DEFINITIVE}")
    
    try:
        # ====================================================================
        # STEP 1: LOAD ALL DATA (shared across scenarios)
        # ====================================================================
        print(f"\n{'='*70}")
        print("STEP 1: LOADING DATA (shared across all scenarios)")
        print('='*70)
        
        biomass_stack, biomass_profile = load_biomass_timeseries()

        temp_baseline, precip_baseline, climate_profile = load_baseline_climate()
        temp_anomalies, precip_anomalies, anomaly_years = load_climate_anomalies()
        
        temp_avg_anom, precip_avg_anom, temp_max_anom, precip_max_anom = calculate_climate_anomaly_metrics(
            temp_anomalies, precip_anomalies
        )
        
        # LOAD TOPOGRAPHY DATA (slope + elevation)
        slope, slope_profile = load_slope(biomass_profile)
        elevation, elevation_profile = load_elevation(biomass_profile)
        
        # LOAD ACCESSIBILITY
        accessibility, accessibility_profile = load_accessibility(biomass_profile)
        
        # ALIGN ALL DATA LAYERS ON THE BIOMASS REFERENCE
        slope, _ = align_raster_to_reference(slope,slope_profile,biomass_profile)
        elevation, _ = align_raster_to_reference(elevation,elevation_profile,biomass_profile)
        accessibility, _ = align_raster_to_reference(accessibility, accessibility_profile, biomass_profile)
        temp_baseline, _ = align_raster_to_reference(temp_baseline, climate_profile, biomass_profile)
        precip_baseline, _ = align_raster_to_reference(precip_baseline, climate_profile, biomass_profile)
        temp_avg_anom, _ = align_raster_to_reference(temp_avg_anom, climate_profile, biomass_profile)
        precip_avg_anom, _ = align_raster_to_reference(precip_avg_anom, climate_profile, biomass_profile)
        temp_max_anom, _ = align_raster_to_reference(temp_max_anom, climate_profile, biomass_profile) 
        precip_max_anom, _ = align_raster_to_reference(precip_max_anom, climate_profile, biomass_profile)


        pa_gdf_full = load_pa_data()
        if pa_gdf_full.crs != biomass_profile['crs']:
            print(f"Reprojecting ALL PAs from {pa_gdf_full.crs} to {biomass_profile['crs']} (one-time operation)")
            pa_gdf_full = pa_gdf_full.to_crs(biomass_profile['crs'])
        
        # ====================================================================
        # STEP 2: CALCULATE REFERENCE RATIO (MAINLAND ONLY)
        # ====================================================================
        print(f"\n{'='*70}")
        print("STEP 2: CALCULATING SPAIN-WIDE REFERENCE RATIO (MAINLAND ONLY)")
        print('='*70)
        
        # Load mainland boundary for filtering
        boundary_mask = None
        if Path(PENINSULAR_SPAIN_BOUNDARY_PATH).exists():
            print("Loading mainland Spain boundary...")
            boundary_gdf = gpd.read_file(PENINSULAR_SPAIN_BOUNDARY_PATH)
            
            if boundary_gdf.crs != biomass_profile['crs']:
                boundary_gdf = boundary_gdf.to_crs(biomass_profile['crs'])
            
            # Create mainland mask at biomass resolution
            boundary_mask = ~geometry_mask(
                boundary_gdf.geometry,
                transform=biomass_profile['transform'],
                invert=False,
                out_shape=(biomass_profile['height'], biomass_profile['width'])
            )
            print(f"  Mainland mask created: {np.sum(boundary_mask):,} pixels")
        else:
            print("WARNING: Mainland boundary not found - using all pixels")
            boundary_mask = np.ones((biomass_profile['height'], biomass_profile['width']), dtype=bool)
        
        # Create valid biomass mask (mainland only)
        biomass_2017 = biomass_stack[0]
        valid_biomass_mask = (~np.isnan(biomass_2017) & 
                             (biomass_2017 > 0) & 
                             boundary_mask)
        
        # Project PA data if needed
        if pa_gdf_full.crs != biomass_profile['crs']:
            pa_gdf_full_proj = pa_gdf_full.to_crs(biomass_profile['crs'])
        else:
            pa_gdf_full_proj = pa_gdf_full
        
        # Create PA mask (unbuffered, mainland only)
        reference_pa_mask_unbuffered = geometry_mask(
            pa_gdf_full_proj.geometry,
            transform=biomass_profile['transform'],
            invert=True,
            out_shape=(biomass_profile['height'], biomass_profile['width'])
        )
        
        # Apply mainland + valid biomass filters
        reference_pa_mask_unbuffered = reference_pa_mask_unbuffered & valid_biomass_mask
        reference_nonpa_mask_unbuffered = ~reference_pa_mask_unbuffered & valid_biomass_mask
        
        reference_pa_pixels = np.sum(reference_pa_mask_unbuffered)
        reference_nonpa_pixels = np.sum(reference_nonpa_mask_unbuffered)
        reference_ratio = reference_pa_pixels / reference_nonpa_pixels
        
        print(f"\nSpain-wide ALL PAs (mainland only, unbuffered):")
        print(f"  Valid biomass pixels: {np.sum(valid_biomass_mask):,}")
        print(f"  PA pixels: {reference_pa_pixels:,} ({reference_pa_pixels/np.sum(valid_biomass_mask)*100:.1f}%)")
        print(f"  Non-PA pixels: {reference_nonpa_pixels:,} ({reference_nonpa_pixels/np.sum(valid_biomass_mask)*100:.1f}%)")
        print(f"  Reference ratio (PA:Non-PA): 1:{1/reference_ratio:.2f}")
        print(f"This ratio will be maintained across all scenarios and PA types.")
        
        # ====================================================================
        # STEP 2.5: EXTRACT RAW COVARIATE DISTRIBUTIONS
        # ====================================================================
        # Extract raw PA vs non-PA distributions BEFORE any matching
        # This shows baseline differences without any controls
        
        # Prepare covariate dict
        all_covariates = {
            'biomass': biomass_stack[0],  # 2017
            'temp_baseline': temp_baseline,
            'precip_baseline': precip_baseline,
            'temp_avg_anom': temp_avg_anom,
            'precip_avg_anom': precip_avg_anom,
            'temp_max_anom': temp_max_anom,
            'precip_max_anom': precip_max_anom,
            'slope': slope,
            'elevation': elevation,
            'accessibility': accessibility,
        }
        
        # Extract raw covariates using unbuffered masks
        raw_covariate_results = extract_raw_covariates(
            reference_pa_mask_unbuffered,
            ~reference_pa_mask_unbuffered,
            all_covariates,
            subsample_rate=0.1
        )
        
        # ====================================================================
        # STEP 3: PREPARE PA STRATIFICATIONS
        # ====================================================================
        print(f"\n{'='*70}")
        print("STEP 3: PREPARING PA STRATIFICATIONS")
        print('='*70)
        
        pa_types_dict = {}
        
        if stratification_type == 'designation':
            # Stratify by PA designation (National Parks, Natural Parks, etc.)
            print("\nStratification mode: DESIGNATION")
            
            # Add All_PAs with designation prefix
            pa_types_dict['All_PAs'] = pa_gdf_full
            
            pa_designations_dict = extract_pa_designations(pa_gdf_full)
            pa_types_dict.update(pa_designations_dict)
            
            print(f"\nTotal stratifications:")
            print(f"  1 All_PAs")
            print(f"  {len(pa_designations_dict)} Designation types")
            print(f"  TOTAL: {len(pa_types_dict)}")
            
        elif stratification_type == 'size':
            # Stratify by PA size (fixed bins in hectares)
            print("\nStratification mode: SIZE")
            print(f"Size bins: {PA_SIZE_BINS} ha")
            
            # Add All_PAs with size prefix
            pa_types_dict['All_PAs'] = pa_gdf_full
            
            pa_size_dict = stratify_pa_by_size_bins(
                pa_gdf_full,
                size_bins=PA_SIZE_BINS,
                min_size_ha=200  # Filter PAs < 200 ha (won't survive 1km buffer)
            )
            pa_types_dict.update(pa_size_dict)
            
            print(f"\nTotal stratifications:")
            print(f"  1 All_PAs")
            print(f"  {len(pa_size_dict)} Size categories")
            print(f"  TOTAL: {len(pa_types_dict)}")
        
        elif stratification_type == 'both':
            # Run BOTH designation and size stratifications
            print("\nStratification mode: BOTH (designation + size)")
            
            # Designation stratifications (with prefix)
            print("\n--- DESIGNATION STRATIFICATIONS ---")
            pa_types_dict['All_PAs_designation'] = pa_gdf_full
            pa_designations_dict = extract_pa_designations(pa_gdf_full)
            # Add designation prefix to avoid conflicts
            for key, value in pa_designations_dict.items():
                if key != 'All_PAs':  # Don't duplicate All_PAs
                    pa_types_dict[f'{key}'] = value
            
            print(f"  Designation categories: {len(pa_designations_dict)}")
            
            # Size stratifications (with prefix)
            print("\n--- SIZE STRATIFICATIONS ---")
            print(f"Size bins: {PA_SIZE_BINS} ha")
            pa_types_dict['All_PAs_size'] = pa_gdf_full
            pa_size_dict = stratify_pa_by_size_bins(
                pa_gdf_full,
                size_bins=PA_SIZE_BINS,
                min_size_ha=200
            )
            # Add size prefix to avoid conflicts
            for key, value in pa_size_dict.items():
                pa_types_dict[f'{key}'] = value
            
            print(f"  Size categories: {len(pa_size_dict)}")
            
            print(f"\nTotal stratifications:")
            print(f"  2 All_PAs (designation + size)")
            print(f"  {len(pa_designations_dict)} Designation types")
            print(f"  {len(pa_size_dict)} Size categories")
            print(f"  TOTAL: {len(pa_types_dict)}")
        
        else:
            print(f"\nWARNING: Unknown stratification type '{stratification_type}'")
            print("Using 'All_PAs' only")
        
        # Report which PAs will be analyzed
            
        # ====================================================================
        # STEP 4: RUN ALL SCENARIOS FOR EACH PA TYPE
        # ====================================================================
        print(f"\n{'='*70}")
        print("STEP 4: RUNNING ALL SCENARIOS")
        print('='*70)
        
        all_scenario_results = {}
        
        for pa_type, pa_gdf in pa_types_dict.items():
            print(f"\n{'#'*70}")
            print(f"# PA TYPE: {pa_type}")
            print(f"{'#'*70}")
            
            # Pass BOTH pa_gdf (subset) and pa_gdf_full (all PAs)
            # This ensures pixels from OTHER PA types are excluded from non-PA category
            pa_mask, nonpa_mask, pa_mask_unbuffered = create_buffered_pa_mask(
                pa_gdf_subset=pa_gdf,      # The specific PA type being analyzed
                pa_gdf_all=pa_gdf_full,    # ALL PAs (to exclude from non-PA)
                biomass_profile=biomass_profile,
                buffer_km=EDGE_BUFFER_KM
            )
            
            # Skip if no pixels remain after buffering
            if np.sum(pa_mask) == 0 or np.sum(nonpa_mask) == 0:
                print(f"WARNING: Insufficient pixels for {pa_type} after buffering. Skipping.")
                continue
            
            # Prepare full clustering data (no subsampling yet)
            full_clustering_data = prepare_full_clustering_data(
                biomass_stack, pa_mask, nonpa_mask,
                temp_baseline, precip_baseline,
                temp_avg_anom, precip_avg_anom,
                temp_max_anom, precip_max_anom,
                slope, elevation,
                accessibility
            )
            
            # Check if we have enough pixels
            n_pa_pixels = len(full_clustering_data['pa_pixels_full'])
            if n_pa_pixels == 0:
                print(f"ERROR: {pa_type} has ZERO valid PA pixels. Skipping.")
                continue
            
            # Run all scenarios
            scenarios_to_run = [
                ('No Control', run_scenario_no_control),
                ('Biomass Only', run_scenario_biomass_only),
                ('Climate + Biomass', run_scenario_climate_biomass),
                ('Climate + Biomass + Topography', run_scenario_climate_biomass_topography),
                ('Full Control', run_scenario_full_control),
            ]
            
            for scenario_name, scenario_func in scenarios_to_run:
                scenario_key = f"{pa_type}_{scenario_name.replace(' ', '_')}"
                
                pool_results, replica_summaries, cluster_info, aggregated_cluster_quality = scenario_func(
                    full_clustering_data,
                    reference_ratio,
                    n_replicas,
                    pa_type=pa_type
                )
                
                # Calculate overall statistics
                overall_stats = calculate_overall_statistics(replica_summaries, scenario_name)
                
                # Store results
                all_scenario_results[scenario_key] = {
                    'pool_results': pool_results,
                    'replica_summaries': replica_summaries,
                    'overall_stats': overall_stats,
                    'cluster_info': cluster_info,
                    'aggregated_cluster_quality': aggregated_cluster_quality
                }
                
                # Print results for this scenario
                print_scenario_results(overall_stats, f"{pa_type} - {scenario_name}")
        
        # ====================================================================
        # STEP 5: SAVE RESULTS AND PRINT COMPARATIVE SUMMARY
        # ====================================================================
        print(f"\n{'='*70}")
        print("STEP 5: SAVING RESULTS AND COMPARATIVE SUMMARY")
        print('='*70)
        
        save_all_results(all_scenario_results, n_replicas, raw_covariate_results, stratification_type)
        print_comparative_summary(all_scenario_results)
        
        print(f"\n{'='*70}")
        print("ANALYSIS COMPLETE!")
        print('='*70)
        print(f"\nResults saved to: {OUTPUT_PATH}")
        print(f"\nTo run definitive analysis with {N_REPLICAS_DEFINITIVE} replicas:")
        print(f"python {sys.argv[0]} {N_REPLICAS_DEFINITIVE}")
        
    except Exception as e:
        print(f"\nERROR in analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
