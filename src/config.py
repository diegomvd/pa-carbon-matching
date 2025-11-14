"""
Configuration parameters for PA effectiveness analysis
"""

from pathlib import Path

# ============================================================================
# DATA PATHS
# ============================================================================

# Automatically detect project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory structure
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = str(PROJECT_ROOT / "figures")

# Data paths (converted to strings for compatibility)
BIOMASS_BASE_DIR = str(DATA_DIR / "biomass")
BASELINE_CLIMATE_DIR = str(DATA_DIR / "climate_baseline")
ANOMALY_CLIMATE_DIR = str(DATA_DIR / "climate_anomalies")

PA_BOUNDARIES_PATH = str(DATA_DIR / "protected_areas" / "spain_pas_2024.gpkg")
PENINSULAR_SPAIN_BOUNDARY_PATH = str(DATA_DIR / "spain_boundaries" / "mainland_spain.gpkg")
ACCESSIBILITY_PATH = str(DATA_DIR / "accessibility" / "spain_accessibility_2015.tif")
SLOPE_PATH = str(DATA_DIR / "topography" / "slope_spain_100m_epsg25830.tif")
ELEVATION_PATH = str(DATA_DIR / "topography" / "elevation_spain_100m_epsg25830.tif")
RELATIVE_SLOPES_PATH = str(DATA_DIR / "biomass" / "relative_slopes_spain.tif")

# Output paths (converted to strings for compatibility)
OUTPUT_PATH = str(RESULTS_DIR / "pa_effectiveness_matching_results.npz")

# ============================================================================
# PA EXCLUSIONS
# ============================================================================

PA_EXCLUSIONS = [
    'Reserva Fluvial',
    'Área Marina Protegida', 
    'Zonas Húmedas',
    'Humedal Protegido',
    'Árbol Singular',
    'Cuevas'
]

# ============================================================================
# EDGE BUFFER
# ============================================================================
EDGE_BUFFER_KM = 1  # Two-sided buffer (inside and outside PA boundaries)

# ============================================================================
# PA DESIGNATION RECLASSIFICATION
# ============================================================================

PA_DESIGNATION_CATEGORIES = {
    'National_Parks': [
        'Parque Nacional',
    ],
    
    'National_Other': [
        'Parque Natural',
        'Reserva Natural',
        'Monumento Natural',
        'Sitio Natural de Interés Nacional',
        'Monumento Natural de Interés Nacional',
        'Paraje Natural de Interés Nacional',
        'Paisaje Protegido',
        'Reserva Natural Integral',
        'Reserva Natural Especial',
        'Paraje Pintoresco',
    ],
    
    'Subnational': [
        # Regional parks
        'Parque Regional',
        'Parque Rural',
        'Parque Periurbano',
        'Parque Periurbano de Conservación y Ocio',
        
        # Regional nature reserves
        'Paraje Natural',
        'Paraje Natural Municipal',
        'Reserva Natural Parcial',
        'Reserva Natural Concertada',
        'Reserva Natural Dirigida',
        'Reserva Integral',
        'Reserva Fluvial',
        'Reserva Natural de Fauna Salvaje',
        'Refugio de Fauna',
        
        # Regional special interest areas
        'Lugar de Interés Cientí­fico',
        'Sitio de Interés Científico',
        'Área Natural Recreativa',
        'Área Natural Singular',
        'Área Natural de Especial Interés',
        'Área Privada de Interés Ecológico',
        'Enclave Natural',
        
        # Regional plans and networks
        'Plan Especial de Protección (PEIN)',
        'Microrreserva',
        'Corredores Ecoculturales',
        'Corredor Ecológico y de Biodiversidad',
        
    ],
    
    'Supranational': [
        # Natura 2000 network
        'Espacio Protegido Red Natura 2000',
        'Zona de la Red Ecológica Europea Natura 2000',
        'Zona de Importancia Comunitaria ZIC (ZEPA/ZEC)',
        'Zonas de Especial Protección para las Aves',
        'Zona de Especial Conservación y Zona de Especial Protección para las Aves',
        'Zonas Especiales de Conservación',
        
        # International designations
        'Reserva de la Biosfera',
    ],
}

# PA Size stratification
PA_SIZE_BINS = [10000, 50000, 100000]  # Size thresholds in hectares for bin-based stratification

# Stratification mode: 'designation' or 'size'
# Can be overridden via CLI: python runner.py 100 --stratification size
STRATIFICATION_TYPE = 'designation'  # Default: stratify by PA designation type

# ============================================================================
# CLUSTERING PARAMETERS
# ============================================================================
BASELINE_CLUSTER_SIZE = 2000  # Target pixels per cluster
POOL_SIZE = 50  # Pixels per pool

# ============================================================================
# SAMPLING PARAMETERS
# ============================================================================
# Fixed 5% non-PA, PA adjusted to maintain Spain-wide ratio
FIXED_NONPA_SAMPLE_RATE = 0.05
# PA sample rate will be calculated dynamically to maintain reference ratio

# ============================================================================
# REGRESSION METHODS
# ============================================================================
REGRESSION_METHOD = 'both'  # 'ols', 'theilsen', or 'both'

# ============================================================================
# REPLICATION PARAMETERS
# ============================================================================
N_REPLICAS_QUICK = 1
N_REPLICAS_DEFINITIVE = 100

# ============================================================================
# CLIMATE YEARS
# ============================================================================
AVAILABLE_ANOMALY_YEARS = ['2017', '2018', '2019', '2020', '2021', '2022', '2023']

# ============================================================================
# KMEANS PARAMETERS
# ============================================================================
KMEANS_N_INIT = 3
KMEANS_RANDOM_STATE_BASE = 1000  # Will add replica_id to this

# ============================================================================
# CLUSTERING SUBSAMPLING
# ============================================================================
# For computational efficiency during clustering
CLUSTERING_SAMPLE_FRACTION = 0.1  # Use 10% of pixels for clustering
CLUSTERING_SAMPLE_MAX = 150000    # Maximum pixels for clustering
