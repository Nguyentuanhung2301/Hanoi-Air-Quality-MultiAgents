
import os
from pathlib import Path
from dotenv import load_dotenv

# Thư mục gốc dự án
ROOT_DIR = Path(__file__).resolve().parent.parent

# Đọc file .env
load_dotenv(ROOT_DIR / ".env")

# API OpenAQ
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY")
OPENAQ_BASE_URL = "https://api.openaq.org/v3"

# API Open-Meteo
OPENMETEO_BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Khoảng thời gian thu thập dữ liệu
START_DATE = "2025-07-03"
END_DATE = "2026-12-29"

# Múi giờ
TIMEZONE = "Asia/Ho_Chi_Minh"

# Đường dẫn lưu dữ liệu
DATA_DIR = ROOT_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

OPENAQ_DATA_DIR = RAW_DATA_DIR / "openaq"

OPENMETEO_DATA_DIR = RAW_DATA_DIR / "openmeteo"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

# File cấu hình trạm
STATIONS_FILE = ROOT_DIR / "config" / "stations.json"

# Tạo thư mục nếu chưa tồn tại
OPENAQ_DATA_DIR.mkdir(parents=True, exist_ok=True)
OPENMETEO_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Thư mục lưu báo cáo
REPORTS_DIR = ROOT_DIR / "reports"

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)
# Thư mục lưu biểu đồ
FIGURES_DIR = REPORTS_DIR / "figures"

# Biểu đồ trước tiền xử lý
BEFORE_PREPROCESSING_DIR = (
    FIGURES_DIR / "before_preprocessing"
)

# Biểu đồ sau tiền xử lý
AFTER_PREPROCESSING_DIR = (
    FIGURES_DIR / "after_preprocessing"
)

BEFORE_PREPROCESSING_DIR.mkdir(
    parents=True,
    exist_ok=True
)

AFTER_PREPROCESSING_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

MODELS_DIR = ROOT_DIR / "models"

SAVED_MODELS_DIR = ROOT_DIR / "saved_models"

MODEL_RESULTS_DIR = REPORTS_DIR / "model_results"

MODEL_FIGURES_DIR = FIGURES_DIR / "model_evaluation"

SPLIT_DATA_DIR = PROCESSED_DATA_DIR / "splits"

ML_DATA_DIR = SPLIT_DATA_DIR / "machine_learning"

DL_DATA_DIR = SPLIT_DATA_DIR / "deep_learning"

COMMON_EVALUATION_DIR = SPLIT_DATA_DIR / "common_evaluation"

FORECAST_HOURS = [1, 3, 6, 12, 24]

RANDOM_STATE = 42

MODELS_DIR.mkdir(parents=True, exist_ok=True)

SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)