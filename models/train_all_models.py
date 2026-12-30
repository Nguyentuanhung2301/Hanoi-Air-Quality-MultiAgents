"""Đồ án chất lượng không khí: train 25 mô hình, sau đó đánh giá và vẽ 5 hình.

Đặt file tại Graduation_Project/models/train_all_models.py.
Chạy từ thư mục Graduation_Project:
    python -m models.train_all_models --stage all
    python -m models.train_all_models --stage train
    python -m models.train_all_models --stage evaluate

Không cần tải/làm sạch/chia lại dữ liệu. Kết quả được ghi vào benchmark_v1,
không ghi đè kết quả Random Forest đã có. Dùng --force nếu muốn train lại.
"""

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "processed" / "splits"
ML_DIR = SPLITS / "machine_learning"
DL_DIR = SPLITS / "deep_learning"
COMMON_DIR = SPLITS / "common_evaluation"

RUN_NAME = "benchmark_v1"
SAVE_DIR = ROOT / "saved_models" / RUN_NAME
RESULT_DIR = ROOT / "reports" / "model_results" / RUN_NAME
FIGURE_DIR = ROOT / "reports" / "figures" / "model_evaluation" / RUN_NAME

HORIZONS = [1, 3, 6, 12, 24]
MODELS = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "gru": "GRU",
    "itransformer": "iTransformer",
}
DL_MODELS = {"lstm", "gru", "itransformer"}
KEYS = ["station_name", "datetime_to_utc", "target_datetime_utc"]
SEED = 42
N_JOBS = min(8, os.cpu_count() or 1)
BATCH_SIZE = 256
MAX_EPOCHS = 40
PATIENCE = 7
CODE_VERSION = "1.0"

# Giữ đúng 4 cấu hình Random Forest đã thực nghiệm.
RF_CONFIGS = [
    dict(name="RF_01", n_estimators=100, max_depth=10,
         min_samples_split=10, min_samples_leaf=4, max_features="sqrt"),
    dict(name="RF_02", n_estimators=200, max_depth=15,
         min_samples_split=5, min_samples_leaf=2, max_features=0.7),
    dict(name="RF_03", n_estimators=200, max_depth=20,
         min_samples_split=5, min_samples_leaf=2, max_features=0.7),
    dict(name="RF_04", n_estimators=300, max_depth=None,
         min_samples_split=2, min_samples_leaf=1, max_features=1.0),
]

XGB_CONFIGS = [
    dict(name="XGB_01", n_estimators=300, max_depth=4,
         learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
         min_child_weight=3, reg_lambda=1.0),
    dict(name="XGB_02", n_estimators=500, max_depth=6,
         learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
         min_child_weight=3, reg_lambda=2.0),
    dict(name="XGB_03", n_estimators=400, max_depth=8,
         learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
         min_child_weight=5, reg_lambda=3.0),
]

RNN_CONFIGS = [
    dict(name="RNN_01", hidden_size=64, num_layers=1, dropout=0.1, lr=0.001),
    dict(name="RNN_02", hidden_size=128, num_layers=2, dropout=0.2, lr=0.0005),
]

IT_CONFIGS = [
    dict(name="IT_01", d_model=64, nhead=4, num_layers=2,
         ff_dim=128, dropout=0.1, lr=0.001),
    dict(name="IT_02", d_model=128, nhead=4, num_layers=2,
         ff_dim=256, dropout=0.2, lr=0.0005),
]


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)


def save_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def model_dir(name, horizon):
    return SAVE_DIR / name / f"{horizon}h"


def model_file(name, horizon):
    filename = ("model.joblib" if name == "random_forest" else
                "model.json" if name == "xgboost" else "model.pth")
    return model_dir(name, horizon) / filename


def result_dir(name, horizon):
    return RESULT_DIR / name / f"{horizon}h"


def load_config():
    config = read_json(SPLITS / "dataset_config.json")
    dl_config = read_json(DL_DIR / "dl_config.json")
    if config["forecast_hours"] != HORIZONS:
        raise ValueError("Khung dự báo trong dataset_config.json không khớp.")
    if dl_config["features"] != config["dl_features"]:
        raise ValueError("Danh sách đặc trưng DL không khớp.")
    for kind in ["ml_features", "dl_features"]:
        features = config[kind]
        if len(features) != len(set(features)):
            raise ValueError(f"Danh sách {kind} bị trùng.")
        if any(f.startswith("target_") or f == "pm25_observed" for f in features):
            raise ValueError("Danh sách đặc trưng chứa nhãn hoặc cột không được phép.")
    if "pm25" not in config["ml_features"] or "pm25" not in config["dl_features"]:
        raise ValueError("Thiếu đặc trưng PM2.5.")
    config["sequence_length"] = int(dl_config["sequence_length"])
    if config["sequence_length"] != 24:
        raise ValueError("Script được thiết kế cho bộ dữ liệu cửa sổ 24 giờ.")
    return config


def training_signature(horizon):
    """Nhận diện dữ liệu train/validation và code, không đọc tập Test."""
    paths = [
        Path(__file__), SPLITS / "dataset_config.json",
        DL_DIR / "dl_config.json", DL_DIR / "x_scaler.pkl",
        DL_DIR / f"{horizon}h" / "y_scaler.pkl",
        ML_DIR / f"{horizon}h" / "train.csv",
        ML_DIR / f"{horizon}h" / "validation.csv",
        DL_DIR / f"{horizon}h" / "train.npz",
        DL_DIR / f"{horizon}h" / "validation.npz",
        DL_DIR / f"{horizon}h" / "validation_metadata.csv",
        COMMON_DIR / f"{horizon}h" / "validation.csv",
    ]
    sha = hashlib.sha256()
    for path in paths:
        sha.update(path.name.encode("utf-8"))
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(block)
    return sha.hexdigest()


def finite(array, name):
    if not np.isfinite(np.asarray(array, dtype=float)).all():
        raise ValueError(f"{name} có NaN/Inf.")
    if len(array) == 0:
        raise ValueError(f"{name} không có mẫu.")
    return array


def close_values(a, b, message):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-5, atol=1e-5):
        raise ValueError(message)


def read_keys(df):
    df = df.copy()
    for col in KEYS[1:]:
        df[col] = pd.to_datetime(df[col], utc=True, errors="raise")
    if df.duplicated(KEYS).any() or df[KEYS].isna().any().any():
        raise ValueError("Khóa mẫu bị trùng hoặc thiếu.")
    return df


def match_keys(left, right):
    if not left[KEYS].reset_index(drop=True).equals(
        right[KEYS].reset_index(drop=True)
    ):
        raise ValueError("Khóa thời gian/trạm giữa tập đánh giá và dữ liệu không khớp.")


def get_indices(common, col, max_len):
    idx = common[col].to_numpy(dtype=float)
    if (not np.isfinite(idx).all() or not np.equal(idx, np.floor(idx)).all()
            or (idx < 0).any() or (idx >= max_len).any()):
        raise ValueError(f"Chỉ số mẫu không hợp lệ: {col}")
    idx = idx.astype(np.int64)
    if len(np.unique(idx)) != len(idx):
        raise ValueError(f"Chỉ số mẫu bị trùng: {col}")
    return idx


def load_common(horizon, split):
    df = read_keys(pd.read_csv(COMMON_DIR / f"{horizon}h" / f"{split}.csv"))
    if df.empty:
        raise ValueError(f"Không có mẫu chung: {horizon}h {split}")
    duration = df["target_datetime_utc"] - df["datetime_to_utc"]
    if not duration.eq(pd.Timedelta(hours=horizon)).all():
        raise ValueError("Sai khoảng thời gian dự báo.")
    finite(df["actual_pm25"], "actual_pm25")
    finite(df["pm25_persistence"], "pm25_persistence")
    if (df["actual_pm25"] < 0).any() or (df["pm25_persistence"] < 0).any():
        raise ValueError("PM2.5 phải không âm.")
    return df


def load_ml_train(horizon, features):
    df = pd.read_csv(ML_DIR / f"{horizon}h" / "train.csv")
    X = finite(df[features], "ML X_train")
    y = finite(df[f"target_pm25_{horizon}h"], "ML y_train")
    return X, y


def load_ml_common(horizon, split, features, common):
    raw = read_keys(pd.read_csv(ML_DIR / f"{horizon}h" / f"{split}.csv"))
    idx = get_indices(common, "ml_sample_index", len(raw))
    selected = raw.iloc[idx].reset_index(drop=True)
    match_keys(common, selected)
    close_values(selected[f"target_pm25_{horizon}h"], common["actual_pm25"],
                 "Nhãn ML không khớp tập đánh giá chung.")
    close_values(selected["pm25"], common["pm25_persistence"],
                 "PM2.5 hiện tại ML không khớp tập đánh giá chung.")
    return finite(selected[features], f"ML X_{split}")


def load_npz(horizon, split, config):
    path = DL_DIR / f"{horizon}h" / f"{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32).reshape(-1)
        orig = np.asarray(data["y_original"], dtype=np.float64).reshape(-1)
    expected_shape = (len(y), config["sequence_length"], len(config["dl_features"]))
    if X.shape != expected_shape or len(orig) != len(y):
        raise ValueError(f"Sai shape DL: {path}, {X.shape}, dự kiến {expected_shape}.")
    return finite(X, "DL X"), finite(y, "DL y"), finite(orig, "DL y_original")


def load_dl_common(horizon, split, config, common):
    X, y, orig = load_npz(horizon, split, config)
    meta = read_keys(pd.read_csv(DL_DIR / f"{horizon}h" / f"{split}_metadata.csv"))
    if len(meta) != len(y) or not np.array_equal(meta["sample_index"], np.arange(len(y))):
        raise ValueError("Thứ tự metadata DL không khớp file NPZ.")
    idx = get_indices(common, "dl_sample_index", len(meta))
    selected = meta.iloc[idx].reset_index(drop=True)
    match_keys(common, selected)
    close_values(orig[idx], common["actual_pm25"], "Nhãn DL không khớp tập chung.")
    close_values(selected["actual_pm25"], common["actual_pm25"], "Nhãn metadata DL không khớp.")
    close_values(selected["pm25_persistence"], common["pm25_persistence"],
                 "PM2.5 hiện tại DL không khớp tập chung.")
    return X[idx]


def clip_prediction(pred):
    pred = finite(np.asarray(pred, dtype=float).reshape(-1), "Dự báo")
    return np.maximum(pred, 0)


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def metrics(actual, predicted):
    y = np.asarray(actual, dtype=float).reshape(-1)
    p = np.asarray(predicted, dtype=float).reshape(-1)
    if len(y) != len(p):
        raise ValueError("Số nhãn và dự báo không khớp.")
    finite(y, "Nhãn")
    finite(p, "Dự báo")
    denom = np.abs(y) + np.abs(p)
    ratio = np.divide(2 * np.abs(y - p), denom,
                      out=np.zeros_like(y), where=denom != 0)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": rmse(y, p),
        "R2": float(r2_score(y, p)) if len(y) >= 2 and np.ptp(y) > 0 else np.nan,
        "sMAPE": float(100 * np.mean(ratio)),
    }


def train_tree(name, X, y, X_val, y_val):
    """Chỉ dùng Train và Validation chung để chọn cấu hình."""
    best = None
    best_params = None
    best_error = float("inf")
    best_time = None
    rows = []
    candidates = RF_CONFIGS if name == "random_forest" else XGB_CONFIGS
    for cfg in candidates:
        params = {k: v for k, v in cfg.items() if k != "name"}
        if name == "random_forest":
            model = RandomForestRegressor(**params, random_state=SEED, n_jobs=N_JOBS)
        else:
            from xgboost import XGBRegressor
            model = XGBRegressor(**params, objective="reg:squarederror",
                                 tree_method="hist", random_state=SEED, n_jobs=N_JOBS)
        start = perf_counter()
        model.fit(X, y)
        elapsed = perf_counter() - start
        pred = clip_prediction(model.predict(X_val))
        score = rmse(y_val, pred)
        rows.append(dict(configuration=cfg["name"], **params,
                         validation_RMSE=score, training_seconds=elapsed))
        print(f"  {cfg['name']}: Validation RMSE={score:.4f} | {elapsed:.2f}s", flush=True)
        if score < best_error:
            best, best_params, best_error, best_time = model, cfg.copy(), score, elapsed
    return best, best_params, best_error, best_time, pd.DataFrame(rows)


def get_device(device_arg):
    import torch
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng; chạy --device cpu hoặc cài PyTorch hỗ trợ CUDA.")
    name = "cuda" if device_arg == "auto" and torch.cuda.is_available() else device_arg
    if name == "auto":
        name = "cpu"
    torch.set_num_threads(N_JOBS)
    return torch.device(name)


def seed_torch():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dl_model(name, cfg, config):
    """X: [batch, 24 giờ, 24 đặc trưng]; đầu ra: 1 giá trị PM2.5 chuẩn hóa.

    iTransformer: biến thể single-target dựa trên inverted embedding và
    attention giữa các biến (ICLR 2024), không phải repo gốc nguyên xi.
    Dùng StandardScaler đã fit trên Train và token PM2.5 để dự báo.
    """
    import torch.nn as nn

    n_features = len(config["dl_features"])
    length = config["sequence_length"]

    class RecurrentForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            cell = nn.LSTM if name == "lstm" else nn.GRU
            hidden = cfg["hidden_size"]
            layers = cfg["num_layers"]
            self.rnn = cell(n_features, hidden, num_layers=layers,
                            batch_first=True,
                            dropout=cfg["dropout"] if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    class InvertedTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            # Mỗi biến thời gian là một token; chiếu lịch sử 24h vào d_model.
            self.embedding = nn.Linear(length, cfg["d_model"])
            self.dropout = nn.Dropout(cfg["dropout"])
            layer = nn.TransformerEncoderLayer(
                d_model=cfg["d_model"], nhead=cfg["nhead"],
                dim_feedforward=cfg["ff_dim"], dropout=cfg["dropout"],
                activation="gelu", batch_first=True, norm_first=False)
            self.encoder = nn.TransformerEncoder(layer, num_layers=cfg["num_layers"],
                                                 norm=nn.LayerNorm(cfg["d_model"]))
            self.pm25_index = config["dl_features"].index("pm25")
            self.head = nn.Linear(cfg["d_model"], 1)

        def forward(self, x):
            tokens = self.dropout(self.embedding(x.transpose(1, 2)))
            encoded = self.encoder(tokens)
            return self.head(encoded[:, self.pm25_index, :]).squeeze(-1)

    if name in {"lstm", "gru"}:
        return RecurrentForecaster()
    if name == "itransformer":
        return InvertedTransformer()
    raise ValueError(f"Mô hình DL không hợp lệ: {name}")


def dl_predict(model, X, device, y_scaler):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    model.eval()
    chunks = []
    loader = DataLoader(TensorDataset(torch.from_numpy(X)),
                        batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    with torch.inference_mode():
        for (xb,) in loader:
            pred = model(xb.to(device)).detach().cpu().numpy()
            chunks.append(pred)
    standardized = np.concatenate(chunks).reshape(-1, 1)
    original = y_scaler.inverse_transform(standardized).reshape(-1)
    return clip_prediction(original)


def train_dl(name, X, y, X_val, y_val, y_scaler, config, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    candidate_rows, history = [], []
    best_state, best_cfg, best_error, best_time, best_epoch = None, None, float("inf"), None, None
    configs = IT_CONFIGS if name == "itransformer" else RNN_CONFIGS
    for cfg in configs:
        seed_torch()
        model = build_dl_model(name, cfg, config).to(device)
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
            batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(SEED))
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        candidate_best = float("inf")
        candidate_state = None
        candidate_epoch = 0
        stale = 0
        start = perf_counter()
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Loss không hữu hạn.")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item() * len(xb)
            train_loss = total_loss / len(X)
            # RMSE Validation chung tính trên đơn vị µg/m³ (không dùng Test).
            score = rmse(y_val, dl_predict(model, X_val, device, y_scaler))
            history.append(dict(configuration=cfg["name"], epoch=epoch,
                                train_scaled_MSE=train_loss, validation_RMSE=score))
            if epoch == 1 or epoch % 5 == 0:
                print(f"  {cfg['name']} epoch {epoch:02d}/{MAX_EPOCHS}: "
                      f"loss={train_loss:.5f} val_RMSE={score:.4f}", flush=True)
            if score < candidate_best:
                candidate_best = score
                candidate_epoch = epoch
                candidate_state = {k: v.detach().cpu().clone()
                                   for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"  Early stopping tại epoch {epoch}", flush=True)
                    break
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        candidate_rows.append(dict(configuration=cfg["name"], **{
            k: v for k, v in cfg.items() if k != "name"},
            best_epoch=candidate_epoch, epochs_run=epoch,
            validation_RMSE=candidate_best, training_seconds=elapsed))
        print(f"  {cfg['name']}: best epoch={candidate_epoch} "
              f"val_RMSE={candidate_best:.4f} | {elapsed:.2f}s", flush=True)
        if candidate_best < best_error:
            best_state, best_cfg = candidate_state, cfg.copy()
            best_error, best_time, best_epoch = candidate_best, elapsed, candidate_epoch
        del model, optimizer
    return (best_state, best_cfg, best_error, best_time, best_epoch,
            pd.DataFrame(candidate_rows), pd.DataFrame(history))


def valid_checkpoint(name, h, signature):
    path = model_dir(name, h) / "model_config.json"
    if not path.is_file() or not model_file(name, h).is_file():
        return None
    info = read_json(path)
    if (info.get("training_signature") != signature
            or info.get("code_version") != CODE_VERSION
            or info.get("model_key") != name or info.get("forecast_hours") != h):
        raise ValueError(
            f"Checkpoint cũ không khớp dữ liệu/code: {path}. "
            "Chạy --stage train --force để huấn luyện lại hoặc chọn RUN_NAME khác.")
    # DL lưu riêng scaler để Forecast Agent có thể nạp cùng model.
    if name in DL_MODELS:
        for scaler in ["x_scaler.pkl", "y_scaler.pkl"]:
            if not (path.parent / scaler).is_file():
                return None
    return info


def train_all(config, args):
    import sklearn
    import xgboost
    import torch
    device = get_device(args.device)
    print(f"DL device: {device} | ML CPU threads: {N_JOBS}", flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device), flush=True)
    else:
        print("Deep Learning chạy CPU. CUDA là tùy chọn.", flush=True)
    rows = []
    count = 0
    for h in HORIZONS:
        signature = training_signature(h)
        common = load_common(h, "validation")
        actual = common["actual_pm25"].to_numpy(dtype=float)
        X_ml, y_ml = load_ml_train(h, config["ml_features"])
        V_ml = load_ml_common(h, "validation", config["ml_features"], common)
        X_dl, y_dl, orig = load_npz(h, "train", config)
        V_dl = load_dl_common(h, "validation", config, common)
        x_scaler = joblib.load(DL_DIR / "x_scaler.pkl")
        y_scaler = joblib.load(DL_DIR / f"{h}h" / "y_scaler.pkl")
        if x_scaler.n_features_in_ != len(config["dl_features"]):
            raise ValueError("Sai số đặc trưng X scaler.")
        if hasattr(x_scaler, "feature_names_in_"):
            if list(x_scaler.feature_names_in_) != config["dl_features"]:
                raise ValueError("Sai thứ tự đặc trưng X scaler.")
        close_values(y_scaler.inverse_transform(y_dl.reshape(-1, 1)).reshape(-1),
                     orig, "Y scaler không khớp nhãn Train.")
        for name, label in MODELS.items():
            count += 1
            print(f"\n[{count}/25] {label} - {h}h", flush=True)
            existing = None if args.force else valid_checkpoint(name, h, signature)
            if existing is not None:
                print("  Đã có checkpoint phù hợp, bỏ qua huấn luyện.", flush=True)
                rows.append(existing)
                continue
            md = model_dir(name, h)
            rd = result_dir(name, h)
            md.mkdir(parents=True, exist_ok=True)
            rd.mkdir(parents=True, exist_ok=True)
            # Xóa cờ hoàn tất cũ trước khi train lại; checkpoint được đánh dấu sau cùng.
            (md / "model_config.json").unlink(missing_ok=True)
            if name in DL_MODELS:
                state, cfg, score, elapsed, epoch, tuning, history = train_dl(
                    name, X_dl, y_dl, V_dl, actual, y_scaler, config, device)
                torch.save(state, model_file(name, h))
                joblib.dump(x_scaler, md / "x_scaler.pkl")
                joblib.dump(y_scaler, md / "y_scaler.pkl")
                save_csv(rd / "training_history.csv", history)
                features = config["dl_features"]
                train_count = len(X_dl)
                library_version = torch.__version__
                training_device = str(device)
            else:
                model, cfg, score, elapsed, tuning = train_tree(
                    name, X_ml, y_ml, V_ml, actual)
                if name == "random_forest":
                    joblib.dump(model, model_file(name, h), compress=3)
                    library_version = sklearn.__version__
                else:
                    model.save_model(str(model_file(name, h)))
                    library_version = xgboost.__version__
                save_csv(rd / "feature_importance.csv",
                         pd.DataFrame({"feature": config["ml_features"],
                                       "importance": model.feature_importances_})
                         .sort_values("importance", ascending=False))
                features = config["ml_features"]
                train_count = len(X_ml)
                epoch = None
                training_device = "cpu"
            save_csv(rd / "hyperparameter_results.csv", tuning)
            info = {
                "code_version": CODE_VERSION,
                "training_signature": signature,
                "model_key": name, "model": label, "forecast_hours": h,
                "features": features, "num_features": len(features),
                "sequence_length": config["sequence_length"] if name in DL_MODELS else None,
                "best_configuration": cfg, "validation_RMSE": score,
                "best_epoch": epoch, "training_time_seconds": elapsed,
                "tuning_time_seconds": float(tuning["training_seconds"].sum()),
                "train_samples": train_count, "validation_samples": len(common),
                "random_state": SEED, "training_device": training_device,
                "library_version": str(library_version),
                "target": "observed PM2.5", "unit": "µg/m³",
                "selection_metric": "common validation RMSE",
                "postprocessing": "clip predictions at zero",
                "model_file": model_file(name, h).name,
                "x_scaler_file": "x_scaler.pkl" if name in DL_MODELS else None,
                "y_scaler_file": "y_scaler.pkl" if name in DL_MODELS else None,
                "architecture_note": ("iTransformer single-target adaptation with variate tokens; "
                                      "train-fitted StandardScaler"
                                      if name == "itransformer" else None),
            }
            save_json(md / "model_config.json", info)
            rows.append(info)
            print(f"  Saved: {model_file(name, h)} | best validation RMSE={score:.4f}",
                  flush=True)
    summary = pd.DataFrame(rows)
    summary["best_configuration"] = summary["best_configuration"].map(
        lambda val: json.dumps(val, ensure_ascii=False))
    summary["features"] = summary["features"].map(json.dumps)
    save_csv(RESULT_DIR / "training_summary.csv", summary)
    print("\nHOÀN THÀNH HUẤN LUYỆN 25/25 MÔ HÌNH (đã lưu checkpoint).", flush=True)


def evaluate_groups(frame, model_label, h, split, info=None):
    rows = []
    for station, group in [("all", frame), *frame.groupby("station_name")]:
        y = group["actual_pm25"]
        pred = group["predicted_pm25"]
        result = metrics(y, pred)
        baseline = metrics(y, group["pm25_persistence"])
        rows.append({
            "model": model_label, "forecast_hours": h, "split": split,
            "station_name": station, "num_samples": len(group),
            **result,
            "baseline_MAE": baseline["MAE"],
            "baseline_RMSE": baseline["RMSE"],
            "MAE_improvement_percent": (100 * (1 - result["MAE"] / baseline["MAE"])
                                        if baseline["MAE"] else np.nan),
            "RMSE_improvement_percent": (100 * (1 - result["RMSE"] / baseline["RMSE"])
                                         if baseline["RMSE"] else np.nan),
            "training_time_seconds": info["training_time_seconds"] if info else 0.0,
        })
    return rows


def prediction_frame(common, pred, name, h, split):
    if len(pred) != len(common):
        raise ValueError("Số mẫu dự báo không khớp tập chung.")
    frame = common[KEYS + ["actual_pm25", "pm25_persistence"]].copy()
    frame["predicted_pm25"] = pred
    frame["error"] = frame["actual_pm25"] - frame["predicted_pm25"]
    frame["absolute_error"] = frame["error"].abs()
    frame["model"] = name
    frame["forecast_hours"] = h
    frame["split"] = split
    return frame


def predict_checkpoint(name, h, conf, info, X_ml, X_dl, device):
    if name == "random_forest":
        model = joblib.load(model_file(name, h))
        return clip_prediction(model.predict(X_ml))
    if name == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor()
        model.load_model(str(model_file(name, h)))
        return clip_prediction(model.predict(X_ml))
    import torch
    model = build_dl_model(name, info["best_configuration"], conf)
    state = torch.load(model_file(name, h), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    y_scaler = joblib.load(model_dir(name, h) / "y_scaler.pkl")
    return dl_predict(model, X_dl, device, y_scaler)


def plot_comparison(all_results):
    """Chỉ gọi sau khi đã đánh giá đầy đủ cả 25 mô hình.
    Mỗi horizon tạo 1 PNG gồm 4 ô, 5 cột mô hình và đường Persistence.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.unicode_minus": False})
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    names = list(MODELS.values())
    colors = ["#2878B5", "#E28B24", "#2A9D8F", "#8C68B8", "#C95B6C"]
    for h in HORIZONS:
        subset = all_results.loc[
            (all_results["forecast_hours"] == h)
            & (all_results["station_name"] == "all")
            & (all_results["split"] == "test")
        ].set_index("model")
        df = subset.loc[names]
        baseline = subset.loc["Persistence"]
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
        for ax, metric, title, unit in zip(
            axes.flat, ["MAE", "RMSE", "R2", "sMAPE"],
            ["MAE – càng thấp càng tốt", "RMSE – càng thấp càng tốt",
             "R² – càng cao càng tốt", "sMAPE – càng thấp càng tốt"],
            ["µg/m³", "µg/m³", "R²", "%"]
        ):
            x = np.arange(len(names))
            bars = ax.bar(x, df[metric], color=colors, width=0.68, zorder=3)
            labels = [f"{v:.3f}" if np.isfinite(v) else "N/A" for v in df[metric]]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=10)
            if np.isfinite(baseline[metric]):
                ax.axhline(baseline[metric], color="#555555", linestyle="--",
                           linewidth=1.4, label=f"Persistence = {baseline[metric]:.3f}")
                ax.legend(loc="best", fontsize=9)
            ax.set_xticks(x, ["RF", "XGBoost", "LSTM", "GRU", "iTransformer"])
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=0.18, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            values = np.r_[df[metric].to_numpy(dtype=float), float(baseline[metric]), 0.0]
            vals = values[np.isfinite(values)]
            low, high = vals.min(), vals.max()
            margin = max((high - low) * 0.15, 0.03)
            ax.set_ylim(low - margin if low < 0 else 0, high + margin)
        fig.suptitle(
            f"SO SÁNH 5 MÔ HÌNH DỰ BÁO PM2.5 – {h} GIỜ\n"
            f"Tập Test chung | {int(df['num_samples'].iloc[0]):,} mẫu | Hai trạm",
            fontsize=17, fontweight="bold")
        out = FIGURE_DIR / f"comparison_{h}h.png"
        fig.savefig(out, dpi=300, facecolor="white")
        plt.close(fig)
        print("Đã lưu biểu đồ:", out, flush=True)


def evaluate_all(config, args):
    # Kiểm tra toàn bộ checkpoint trước khi đọc bất kỳ dữ liệu Test nào.
    infos = {}
    for h in HORIZONS:
        signature = training_signature(h)
        for name in MODELS:
            info = valid_checkpoint(name, h, signature)
            if info is None:
                raise FileNotFoundError(
                    f"Thiếu checkpoint {name} {h}h. Hãy chạy --stage train trước.")
            infos[name, h] = info
    device = get_device(args.device)
    all_rows = []
    for h in HORIZONS:
        for split in ["validation", "test"]:
            common = load_common(h, split)
            X_ml = load_ml_common(h, split, config["ml_features"], common)
            X_dl = load_dl_common(h, split, config, common)
            print(f"\nĐÁNH GIÁ {h}h | {split} | {len(common)} mẫu chung", flush=True)
            baseline_frame = prediction_frame(
                common, common["pm25_persistence"].to_numpy(), "Persistence", h, split)
            all_rows.extend(evaluate_groups(baseline_frame, "Persistence", h, split))
            wide = common[KEYS + ["actual_pm25", "pm25_persistence"]].copy()
            for name, label in MODELS.items():
                info = infos[name, h]
                start = perf_counter()
                pred = predict_checkpoint(name, h, config, info, X_ml, X_dl, device)
                elapsed = perf_counter() - start  # bao gồm nạp model + dự báo
                frame = prediction_frame(common, pred, label, h, split)
                rows = evaluate_groups(frame, label, h, split, info)
                rows[0]["load_and_predict_seconds"] = elapsed
                all_rows.extend(rows)
                save_csv(result_dir(name, h) / f"{split}_predictions.csv", frame)
                save_csv(result_dir(name, h) / f"{split}_metrics.csv", pd.DataFrame(rows))
                wide[label] = pred
                print(f"  {label:13s}: MAE={rows[0]['MAE']:.4f}, "
                      f"RMSE={rows[0]['RMSE']:.4f}, R²={rows[0]['R2']:.4f}, "
                      f"sMAPE={rows[0]['sMAPE']:.4f}%", flush=True)
            save_csv(RESULT_DIR / "comparison" / f"{h}h_{split}_predictions.csv", wide)

    results = pd.DataFrame(all_rows)
    save_csv(RESULT_DIR / "all_metrics.csv", results)
    overall = results[(results["split"] == "test") &
                      (results["station_name"] == "all")].copy()
    overall = overall.sort_values(["forecast_hours", "RMSE"])
    save_csv(RESULT_DIR / "test_metrics_overall.csv", overall)
    station_results = results[(results["split"] == "test") &
                              (results["station_name"] != "all")]
    save_csv(RESULT_DIR / "test_metrics_by_station.csv", station_results)
    macro = station_results.groupby(["forecast_hours", "model"], as_index=False)[
        ["MAE", "RMSE", "R2", "sMAPE"]].mean()
    save_csv(RESULT_DIR / "test_metrics_macro_stations.csv", macro)

    # Chọn mô hình khuyến nghị theo VALIDATION, không dựa vào Test.
    val = results[(results["split"] == "validation") &
                  (results["station_name"] == "all") &
                  (results["model"] != "Persistence")]
    selected = val.loc[val.groupby("forecast_hours")["RMSE"].idxmin()].copy()
    recommendations = selected[["forecast_hours", "model", "RMSE"]].rename(
        columns={"RMSE": "validation_RMSE"})
    save_csv(RESULT_DIR / "recommended_models_by_validation.csv", recommendations)

    print("\n" + "=" * 75)
    print("TỔNG HỢP TEST – CÙNG MẪU ĐÁNH GIÁ CHO TỪNG HORIZON")
    print(overall[["forecast_hours", "model", "num_samples", "MAE",
                   "RMSE", "R2", "sMAPE", "RMSE_improvement_percent"]]
          .round(4).to_string(index=False))
    print("\nMÔ HÌNH ĐỀ XUẤT THEO VALIDATION (không phải chọn theo Test)")
    print(recommendations.round(4).to_string(index=False))
    plot_comparison(results)
    print("\nHOÀN THÀNH ĐÁNH GIÁ VÀ TRỰC QUAN HÓA 5 KHUNG GIỜ.")
    print("Báo cáo:", RESULT_DIR)
    print("Biểu đồ:", FIGURE_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--force", action="store_true",
                        help="Huấn luyện lại toàn bộ các checkpoint benchmark_v1")
    args = parser.parse_args()
    config = load_config()
    print(f"ML: {len(config['ml_features'])} đặc trưng | "
          f"DL: {config['sequence_length']} giờ x {len(config['dl_features'])} đặc trưng")
    print("Khoảng dự báo:", HORIZONS)
    if args.stage in {"train", "all"}:
        train_all(config, args)
    if args.stage in {"evaluate", "all"}:
        evaluate_all(config, args)


if __name__ == "__main__":
    main()
