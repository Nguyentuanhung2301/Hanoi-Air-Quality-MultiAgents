from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "reports" / "model_results" / "benchmark_v1"
FIGURES = ROOT / "reports" / "figures" / "model_evaluation" / "benchmark_v1"
CHECKPOINTS = ROOT / "saved_models" / "benchmark_v1"
DEMO_REPORTS = ROOT / "reports" / "demo"
LIVE_DIR = ROOT / "data" / "live"
TZ = "Asia/Ho_Chi_Minh"
HORIZONS = [1, 3, 6, 12, 24]
MODELS = {
    "random_forest": "Random Forest", "xgboost": "XGBoost",
    "lstm": "LSTM", "gru": "GRU", "itransformer": "iTransformer",
}
# Dùng duy nhất config/stations.json, cùng nguồn với pipeline offline.
STATIONS = {
    item["name"]: {**item, "name": item["display_name"]}
    for item in json.loads((ROOT / "config" / "stations.json").read_text(encoding="utf-8"))["stations"]
}
WEATHER = ["temperature_2m","relative_humidity_2m","dew_point_2m",
           "precipitation","surface_pressure","cloud_cover","wind_speed_10m",
           "wind_direction_10m","wind_gusts_10m"]
KEYS = ["station_name", "datetime_to_utc", "target_datetime_utc"]

def utc(value):
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize(TZ)
    return t.tz_convert("UTC")

def local(value):
    return utc(value).tz_convert(TZ).strftime("%Y-%m-%d %H:%M %z")

def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def benchmark():
    # Dùng chính source tạo checkpoint, không định nghĩa lại kiến trúc.
    from models import train_all_models as b
    if Path(b.ROOT).resolve() != ROOT.resolve():
        raise RuntimeError("Phải chạy trong Graduation_Project chứa models/train_all_models.py.")
    return b

def check_installation():
    paths = [ROOT/"models"/"train_all_models.py", SPLITS/"dataset_config.json",
             SPLITS/"deep_learning"/"dl_config.json",
             RESULTS/"recommended_models_by_validation.csv", RESULTS/"test_metrics_overall.csv"]
    for h in HORIZONS:
        paths += [SPLITS/"common_evaluation"/f"{h}h"/"test.csv",
                  SPLITS/"machine_learning"/f"{h}h"/"test.csv",
                  SPLITS/"deep_learning"/f"{h}h"/"test.npz",
                  SPLITS/"deep_learning"/f"{h}h"/"test_metadata.csv"]
        for key in MODELS:
            folder = CHECKPOINTS/key/f"{h}h"
            artifact = "model.joblib" if key=="random_forest" else ("model.json" if key=="xgboost" else "model.pth")
            paths += [folder/"model_config.json", folder/artifact]
            if key not in ("random_forest","xgboost"):
                paths += [folder/"x_scaler.pkl", folder/"y_scaler.pkl"]
    return [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]
