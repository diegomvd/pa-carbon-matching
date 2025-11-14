#!/usr/bin/env python3
"""
Convert npz results to Parquet + CSV format for wider dissemination

Applies naming standardization:
- Scenarios: biomass, biomass_climate, biomass_climate_topography, biomass_climate_topography_accessibility
- Drops size-based stratifications
- Uses covariate means (not medians)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

from config import OUTPUT_PATH, RESULTS_DIR

print("="*80)
print("CONVERTING NPZ TO PARQUET + CSV")
print("="*80)

# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_NPZ = OUTPUT_PATH  # Use path from config
OUTPUT_DIR = Path(RESULTS_DIR)  # Use path from config

# Scenario name mapping (old → new)
SCENARIO_RENAME = {
    'no_control': 'no_control',
    'biomass_only': 'biomass',
    'climate_+_biomass': 'biomass_climate',
    'climate_+_biomass_+_topography': 'biomass_climate_topography',
    'full_control': 'biomass_climate_topography_accessibility'
}

# PA types 
PA_TYPES = [
    'all_pas',
    'national_parks',
    'national_other',
    'subnational',
    'supranational'
]


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def parse_key(key):
    """
    Parse npz key into components.
    Returns: (pa_type, scenario, data_type, field_name) or None if not parseable
    
    Examples:
    - 'all_pas_climate_+_biomass_pool_delta_slope_ols' 
      → ('all_pas', 'climate_+_biomass', 'pool', 'delta_slope_ols')
    - 'national_parks_biomass_only_replica_effectiveness_pct_ts'
      → ('national_parks', 'biomass_only', 'replica', 'effectiveness_pct_ts')
    """
    # Try to identify scenario (check longest names first)
    scenario = None
    for old_scenario in ['climate_+_biomass_+_topography', 'climate_+_biomass', 
                         'biomass_only', 'no_control', 'full_control']:
        if f'_{old_scenario}_' in key:
            scenario = old_scenario
            break
    
    if scenario is None:
        return None
    
    # Split by scenario to get PA type and rest
    parts = key.split(f'_{scenario}_')
    if len(parts) != 2:
        return None
    
    pa_type = parts[0]
    rest = parts[1]
    
    # Determine data type
    if rest.startswith('pool_'):
        data_type = 'pool'
        field_name = rest[5:]  # Remove 'pool_'
    elif rest.startswith('replica_'):
        data_type = 'replica'
        field_name = rest[8:]  # Remove 'replica_'
    elif rest.startswith('overall_'):
        data_type = 'overall'
        field_name = rest[8:]  # Remove 'overall_'
    elif rest.startswith('cluster_'):
        data_type = 'cluster'
        field_name = rest[8:]  # Remove 'cluster_'
    elif rest.startswith('aggr_cluster_'):
        data_type = 'aggr_cluster'
        field_name = rest[13:]  # Remove 'aggr_cluster_'
    else:
        return None
    
    return (pa_type, scenario, data_type, field_name)


def should_keep_key(pa_type, scenario):
    """Check if this PA type and scenario should be kept"""
    # Skip size-based stratifications
    if pa_type not in PA_TYPES:
        return False
    
    # Keep all scenarios (already filtered by SCENARIO_RENAME keys)
    if scenario not in SCENARIO_RENAME:
        return False
    
    return True


def normalize_names(pa_type, scenario):
    """Apply naming conventions"""
    scenario_clean = SCENARIO_RENAME.get(scenario, scenario)
    return pa_type, scenario_clean


# ============================================================================
# LOAD DATA
# ============================================================================

print(f"\nLoading: {INPUT_NPZ}")
try:
    data = np.load(INPUT_NPZ, allow_pickle=True)
    print(f"✓ Loaded {len(data.files)} arrays")
except FileNotFoundError:
    print(f"✗ File not found: {INPUT_NPZ}")
    sys.exit(1)

# Create output directory
OUTPUT_DIR.mkdir(exist_ok=True)
print(f"✓ Output directory: {OUTPUT_DIR}")

# ============================================================================
# ORGANIZE DATA BY TYPE
# ============================================================================

print("\nOrganizing data by type...")

pool_data = {}      # {(pa_type, scenario): {field_name: array}}
replica_data = {}   # {(pa_type, scenario): {field_name: array}}
overall_data = {}   # {(pa_type, scenario): {field_name: value}}
cluster_data = {}   # {(pa_type, scenario): {field_name: array}}
aggr_cluster_data = {}  # {(pa_type, scenario): {field_name: value}}
config_data = {}    # Configuration parameters
raw_covariate_data = {}  # Raw covariate distributions

for key in data.files:
    # Check for configuration parameters
    if key in ['n_replicas', 'edge_buffer_km', 'regression_method', 
               'stratify_by_pa_type', 'cluster_size', 'pool_size', 
               'fixed_nonpa_sample_rate']:
        config_data[key] = data[key]
        continue
    
    # Check for raw covariate data
    if key.startswith('raw_'):
        raw_covariate_data[key] = data[key]
        continue
    
    # Parse structured keys
    parsed = parse_key(key)
    if parsed is None:
        continue
    
    pa_type, scenario, data_type, field_name = parsed
    
    # Filter
    if not should_keep_key(pa_type, scenario):
        continue
    
    # Normalize names
    pa_type_clean, scenario_clean = normalize_names(pa_type, scenario)
    key_tuple = (pa_type_clean, scenario_clean)
    
    # Store in appropriate dict
    if data_type == 'pool':
        if key_tuple not in pool_data:
            pool_data[key_tuple] = {}
        pool_data[key_tuple][field_name] = data[key]
    
    elif data_type == 'replica':
        if key_tuple not in replica_data:
            replica_data[key_tuple] = {}
        replica_data[key_tuple][field_name] = data[key]
    
    elif data_type == 'overall':
        if key_tuple not in overall_data:
            overall_data[key_tuple] = {}
        overall_data[key_tuple][field_name] = data[key]
    
    elif data_type == 'cluster':
        if key_tuple not in cluster_data:
            cluster_data[key_tuple] = {}
        cluster_data[key_tuple][field_name] = data[key]
    
    elif data_type == 'aggr_cluster':
        if key_tuple not in aggr_cluster_data:
            aggr_cluster_data[key_tuple] = {}
        aggr_cluster_data[key_tuple][field_name] = data[key]

print(f"\n  Pool data: {len(pool_data)} (pa_type, scenario) combinations")
print(f"  Replica data: {len(replica_data)} combinations")
print(f"  Overall stats: {len(overall_data)} combinations")
print(f"  Cluster data: {len(cluster_data)} combinations")
print(f"  Config parameters: {len(config_data)}")
print(f"  Raw covariates: {len(raw_covariate_data)}")

# ============================================================================
# 1. CREATE POOL RESULTS PARQUET
# ============================================================================

print("\n" + "="*80)
print("1. CREATING POOL RESULTS PARQUET")
print("="*80)

pool_rows = []

for (pa_type, scenario), fields in pool_data.items():
    print(f"  Processing: {pa_type} - {scenario}")
    
    # All arrays should have same length (number of pools)
    n_pools = len(fields[list(fields.keys())[0]])
    
    # Create base columns
    base_dict = {
        'pa_type': [pa_type] * n_pools,
        'scenario': [scenario] * n_pools
    }
    
    # Add all field arrays
    for field_name, array in fields.items():
        base_dict[field_name] = array
    
    # Convert to DataFrame and append
    df_chunk = pd.DataFrame(base_dict)
    pool_rows.append(df_chunk)
    print(f"    Added {len(df_chunk):,} rows")

if pool_rows:
    df_pools = pd.concat(pool_rows, ignore_index=True)
    
    # Save to Parquet
    output_path = OUTPUT_DIR / "pool_results.parquet"
    df_pools.to_parquet(output_path, compression='snappy', index=False)
    
    file_size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\n✓ Saved: {output_path}")
    print(f"  Rows: {len(df_pools):,}")
    print(f"  Columns: {len(df_pools.columns)}")
    print(f"  Size: {file_size_mb:.1f} MB")
    print(f"\n  Column preview:")
    for col in df_pools.columns[:10]:
        print(f"    - {col}")
    if len(df_pools.columns) > 10:
        print(f"    ... and {len(df_pools.columns) - 10} more")
else:
    print("⚠ No pool data found")

# ============================================================================
# 2. CREATE REPLICA SUMMARIES CSV
# ============================================================================

print("\n" + "="*80)
print("2. CREATING REPLICA SUMMARIES CSV")
print("="*80)

replica_rows = []

for (pa_type, scenario), fields in replica_data.items():
    print(f"  Processing: {pa_type} - {scenario}")
    
    n_replicas = len(fields[list(fields.keys())[0]])
    
    base_dict = {
        'pa_type': [pa_type] * n_replicas,
        'scenario': [scenario] * n_replicas
    }
    
    for field_name, array in fields.items():
        base_dict[field_name] = array
    
    df_chunk = pd.DataFrame(base_dict)
    replica_rows.append(df_chunk)
    print(f"    Added {len(df_chunk):,} rows")

if replica_rows:
    df_replicas = pd.concat(replica_rows, ignore_index=True)
    
    output_path = OUTPUT_DIR / "replica_summaries.csv"
    df_replicas.to_csv(output_path, index=False)
    
    file_size_kb = output_path.stat().st_size / 1024
    print(f"\n✓ Saved: {output_path}")
    print(f"  Rows: {len(df_replicas):,}")
    print(f"  Columns: {len(df_replicas.columns)}")
    print(f"  Size: {file_size_kb:.1f} KB")
else:
    print("⚠ No replica data found")

# ============================================================================
# 3. CREATE OVERALL STATISTICS CSV
# ============================================================================

print("\n" + "="*80)
print("3. CREATING OVERALL STATISTICS CSV")
print("="*80)

stats_rows = []

for (pa_type, scenario), fields in overall_data.items():
    row = {
        'pa_type': pa_type,
        'scenario': scenario
    }
    
    # Flatten all statistics
    for field_name, value in fields.items():
        if isinstance(value, np.ndarray):
            if value.size == 1:
                row[field_name] = value.item()
            else:
                # Store as string if multi-value
                row[field_name] = str(value)
        else:
            row[field_name] = value
    
    stats_rows.append(row)

if stats_rows:
    df_stats = pd.DataFrame(stats_rows)
    
    output_path = OUTPUT_DIR / "overall_statistics.csv"
    df_stats.to_csv(output_path, index=False)
    
    file_size_kb = output_path.stat().st_size / 1024
    print(f"\n✓ Saved: {output_path}")
    print(f"  Rows: {len(df_stats):,}")
    print(f"  Columns: {len(df_stats.columns)}")
    print(f"  Size: {file_size_kb:.1f} KB")
else:
    print("⚠ No overall statistics found")

# ============================================================================
# 4. CREATE CONFIGURATION CSV
# ============================================================================

print("\n" + "="*80)
print("4. CREATING CONFIGURATION CSV")
print("="*80)

if config_data:
    config_dict = {}
    for key, value in config_data.items():
        if isinstance(value, np.ndarray):
            config_dict[key] = value.item() if value.size == 1 else str(value)
        else:
            config_dict[key] = value
    
    df_config = pd.DataFrame([config_dict])
    
    output_path = OUTPUT_DIR / "configuration.csv"
    df_config.to_csv(output_path, index=False)
    
    print(f"\n✓ Saved: {output_path}")
    print(f"  Parameters: {len(config_dict)}")
else:
    print("⚠ No configuration data found")

# ============================================================================
# 5. HANDLE CLUSTER QUALITY DATA
# ============================================================================

print("\n" + "="*80)
print("5. HANDLING CLUSTER QUALITY DATA")
print("="*80)

# Check size first
if cluster_data:
    total_clusters = sum(len(fields[list(fields.keys())[0]]) 
                        for fields in cluster_data.values())
    print(f"  Total cluster records: {total_clusters:,}")
    
    # Decide format based on size (>50K rows → parquet)
    use_parquet = total_clusters > 50000
    
    if use_parquet:
        print(f"  Using Parquet (large dataset)")
        
        cluster_rows = []
        for (pa_type, scenario), fields in cluster_data.items():
            n_clusters = len(fields[list(fields.keys())[0]])
            base_dict = {
                'pa_type': [pa_type] * n_clusters,
                'scenario': [scenario] * n_clusters
            }
            for field_name, array in fields.items():
                base_dict[field_name] = array
            cluster_rows.append(pd.DataFrame(base_dict))
        
        df_clusters = pd.concat(cluster_rows, ignore_index=True)
        output_path = OUTPUT_DIR / "cluster_quality.parquet"
        df_clusters.to_parquet(output_path, compression='snappy', index=False)
        
        file_size_mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✓ Saved: {output_path} ({file_size_mb:.1f} MB)")
    
    else:
        print(f"  Using CSV (small dataset)")
        
        cluster_rows = []
        for (pa_type, scenario), fields in cluster_data.items():
            n_clusters = len(fields[list(fields.keys())[0]])
            base_dict = {
                'pa_type': [pa_type] * n_clusters,
                'scenario': [scenario] * n_clusters
            }
            for field_name, array in fields.items():
                base_dict[field_name] = array
            cluster_rows.append(pd.DataFrame(base_dict))
        
        df_clusters = pd.concat(cluster_rows, ignore_index=True)
        output_path = OUTPUT_DIR / "cluster_quality.csv"
        df_clusters.to_csv(output_path, index=False)
        
        file_size_kb = output_path.stat().st_size / 1024
        print(f"  ✓ Saved: {output_path} ({file_size_kb:.1f} KB)")
else:
    print("  ⚠ No cluster quality data found")

# Aggregated cluster metrics
if aggr_cluster_data:
    aggr_rows = []
    for (pa_type, scenario), fields in aggr_cluster_data.items():
        row = {'pa_type': pa_type, 'scenario': scenario}
        for field_name, value in fields.items():
            row[field_name] = value.item() if isinstance(value, np.ndarray) else value
        aggr_rows.append(row)
    
    df_aggr = pd.DataFrame(aggr_rows)
    output_path = OUTPUT_DIR / "cluster_quality_aggregated.csv"
    df_aggr.to_csv(output_path, index=False)
    print(f"  ✓ Saved aggregated metrics: {output_path}")

# ============================================================================
# 6. SAVE RAW COVARIATES (SEPARATE NPZ)
# ============================================================================

print("\n" + "="*80)
print("6. SAVING RAW COVARIATE DISTRIBUTIONS")
print("="*80)

if raw_covariate_data:
    output_path = OUTPUT_DIR / "raw_covariates.npz"
    np.savez_compressed(output_path, **raw_covariate_data)
    
    file_size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"✓ Saved: {output_path}")
    print(f"  Arrays: {len(raw_covariate_data)}")
    print(f"  Size: {file_size_mb:.1f} MB")
else:
    print("⚠ No raw covariate data found")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("CONVERSION COMPLETE!")
print("="*80)

print(f"\nOutput files in: {OUTPUT_DIR}/")
print("\nFiles created:")
for f in sorted(OUTPUT_DIR.iterdir()):
    size_mb = f.stat().st_size / 1024 / 1024
    if size_mb < 1:
        print(f"  - {f.name:<40} ({f.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"  - {f.name:<40} ({size_mb:.1f} MB)")

print("\n" + "="*80)