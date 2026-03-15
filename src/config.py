from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

RAW_7IN1_FILE = DATA_RAW_DIR / "7en1.xlsx"
RAW_CROPX_FILE = DATA_RAW_DIR / "cropx.xlsx"

CROPX_SHEET_NAME = "V403793 | Piloto_Aguacate..."
CROPX_SKIPROWS = 7

START_TIMESTAMP_7IN1 = "2025-02-21 11:08:41"

INPUT_COLUMNS_CORE = [
    "top_moisture_20cm",
    "top_temperature_20cm",
    "top_conductivity_20cm",
    "top_ph_20cm",
    "medium_moisture_40cm",
    "medium_temperature_40cm",
    "medium_conductivity_40cm",
    "medium_ph_40cm",
    "bottom_moisture_60cm",
    "bottom_temperature_60cm",
    "bottom_conductivity_60cm",
    "bottom_ph_60cm",
]

OPTIONAL_7IN1_COLUMNS = [
    "top_nitrogen_20cm",
    "top_phosphorus_20cm",
    "top_potassium_20cm",
    "medium_nitrogen_40cm",
    "medium_phosphorus_40cm",
    "medium_potassium_40cm",
    "bottom_nitrogen_60cm",
    "bottom_phosphorus_60cm",
    "bottom_potassium_60cm",
    "air_temperature",
    "air_humidity",
    "radiation",
]

TARGET_COLUMNS = [
    "Moisture 20",
    "Moisture 41",
    "Moisture 66",
    "ECpw 20",
    "ECpw 41",
    "ECpw 66",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
RF_N_ESTIMATORS = 100
XGB_N_ESTIMATORS = 100
DPI = 600