
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================================
# 1. TÍNH sMAPE
# ==========================================================

def calculate_smape(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)

    y_pred = np.asarray(y_pred, dtype=float)

    denominator = (
        np.abs(y_true) +
        np.abs(y_pred)
    )

    numerator = (
        2 * np.abs(y_true - y_pred)
    )

    values = np.divide(

        numerator,

        denominator,

        out=np.zeros_like(numerator),

        where=denominator != 0

    )

    return float(
        100 * np.mean(values)
    )


# ==========================================================
# 2. TÍNH CÁC CHỈ SỐ ĐÁNH GIÁ
# ==========================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred,
        dtype=float
    ).reshape(-1)

    if len(y_true) != len(y_pred):

        raise ValueError(
            "Kích thước y_true và y_pred không khớp"
        )

    if len(y_true) == 0:

        raise ValueError(
            "Không có mẫu đánh giá"
        )

    if not np.isfinite(y_true).all():

        raise ValueError(
            "y_true chứa NaN hoặc Inf"
        )

    if not np.isfinite(y_pred).all():

        raise ValueError(
            "y_pred chứa NaN hoặc Inf"
        )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    if len(y_true) >= 2 and np.ptp(y_true) > 0:

        r2 = r2_score(
            y_true,
            y_pred
        )

    else:

        r2 = np.nan

    smape = calculate_smape(
        y_true,
        y_pred
    )

    return {

        "MAE": float(mae),

        "RMSE": float(rmse),

        "R2": float(r2),

        "sMAPE": float(smape)

    }


# ==========================================================
# 3. ĐÁNH GIÁ TỔNG HỢP VÀ THEO TỪNG TRẠM
# ==========================================================

def evaluate_predictions(
    df,
    model_name,
    forecast_hours,
    split
):

    reports = []

    groups = [

        ("all", df)

    ] + list(
        df.groupby("station_name")
    )

    for station, group in groups:

        metrics = calculate_metrics(

            group["actual_pm25"],

            group["predicted_pm25"]

        )

        reports.append({

            "model": model_name,

            "forecast_hours": forecast_hours,

            "split": split,

            "station_name": station,

            "num_samples": len(group),

            **metrics

        })

    return pd.DataFrame(reports)


# ==========================================================
# 4. MỨC CẢI THIỆN SO VỚI BASELINE
# ==========================================================

def calculate_improvement(
    baseline_error,
    model_error
):

    if baseline_error == 0:

        return np.nan

    return (

        (baseline_error - model_error)

        / baseline_error

    ) * 100
