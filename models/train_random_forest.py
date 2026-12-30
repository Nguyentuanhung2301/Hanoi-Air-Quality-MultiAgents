
import json
import joblib
import numpy as np
import pandas as pd

from time import perf_counter

from sklearn.ensemble import RandomForestRegressor

from config.settings import (
    SPLIT_DATA_DIR,
    ML_DATA_DIR,
    COMMON_EVALUATION_DIR,
    SAVED_MODELS_DIR,
    MODEL_RESULTS_DIR,
    RANDOM_STATE
)

from models.evaluation import (
    calculate_metrics,
    evaluate_predictions,
    calculate_improvement
)


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

MODEL_NAME = "Random Forest"

# Thử nghiệm trước với dự báo 1 giờ
FORECAST_HOURS = [1]

# False: chỉ đánh giá Validation
# True: đánh giá thêm Test sau khi chốt cấu hình
EVALUATE_TEST = False

MODEL_DIR = SAVED_MODELS_DIR / "random_forest"

RESULT_DIR = MODEL_RESULTS_DIR / "random_forest"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. CÁC CẤU HÌNH HYPERPARAMETERS
# ==========================================================

PARAMETER_CONFIGS = [

    {
        "name": "RF_01",
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_split": 10,
        "min_samples_leaf": 4,
        "max_features": "sqrt"
    },

    {
        "name": "RF_02",
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": 0.7
    },

    {
        "name": "RF_03",
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": 0.7
    },

    {
        "name": "RF_04",
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 1.0
    }

]


# ==========================================================
# 3. CLASS RANDOM FOREST
# ==========================================================

class RandomForestTrainer:

    def __init__(self):

        config_file = (
            SPLIT_DATA_DIR /
            "dataset_config.json"
        )

        with open(
            config_file,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        self.features = self.config["ml_features"]

        self.all_metrics = []


    # ======================================================
    # 4. ĐỌC DỮ LIỆU TRAIN
    # ======================================================

    def load_train_data(self, horizon):

        target = f"target_pm25_{horizon}h"

        df = pd.read_csv(

            ML_DATA_DIR /
            f"{horizon}h" /
            "train.csv"

        )

        X = df[self.features]

        y = df[target]

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "X_train chứa NaN hoặc Inf"
            )

        if not np.isfinite(
            y.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "y_train chứa NaN hoặc Inf"
            )

        print("X_train:", X.shape)

        print("y_train:", y.shape)

        return X, y


    # ======================================================
    # 5. ĐỌC TẬP ĐÁNH GIÁ CHUNG
    # ======================================================

    def load_evaluation_data(
        self,
        horizon,
        split
    ):

        target = f"target_pm25_{horizon}h"

        ml_df = pd.read_csv(

            ML_DATA_DIR /
            f"{horizon}h" /
            f"{split}.csv"

        )

        common_df = pd.read_csv(

            COMMON_EVALUATION_DIR /
            f"{horizon}h" /
            f"{split}.csv"

        )

        keys = [

            "station_name",

            "datetime_to_utc",

            "target_datetime_utc"

        ]

        for column in keys[1:]:

            ml_df[column] = pd.to_datetime(
                ml_df[column],
                utc=True
            )

            common_df[column] = pd.to_datetime(
                common_df[column],
                utc=True
            )

        df = common_df[

            keys + [
                "actual_pm25",
                "pm25_persistence"
            ]

        ].merge(

            ml_df[
                keys +
                self.features +
                [target]
            ],

            on=keys,

            how="inner",

            validate="one_to_one"

        )

        if len(df) != len(common_df):

            raise ValueError(
                "Số mẫu đánh giá chung không khớp"
            )

        if not np.allclose(

            df[target],

            df["actual_pm25"]

        ):

            raise ValueError(
                "Nhãn dự báo không khớp"
            )

        X = df[self.features]

        y = df["actual_pm25"]

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Đầu vào đánh giá không hợp lệ"
            )

        print(
            f"X_{split}:",
            X.shape
        )

        return df, X, y


    # ======================================================
    # 6. HUẤN LUYỆN VÀ CHỌN MÔ HÌNH
    # ======================================================

    def train_models(
        self,
        X_train,
        y_train,
        X_val,
        y_val
    ):

        best_model = None

        best_config = None

        best_rmse = float("inf")

        best_training_time = None

        tuning_reports = []

        for config in PARAMETER_CONFIGS:

            name = config["name"]

            params = {

                key: value

                for key, value in config.items()

                if key != "name"

            }

            print("\n" + "-" * 60)

            print("HUẤN LUYỆN:", name)

            print("Parameters:", params)

            model = RandomForestRegressor(

                **params,

                random_state=RANDOM_STATE,

                n_jobs=-1

            )

            start_time = perf_counter()

            model.fit(
                X_train,
                y_train
            )

            training_time = (
                perf_counter() - start_time
            )

            predictions = model.predict(
                X_val
            )

            metrics = calculate_metrics(

                y_val,

                predictions

            )

            tuning_reports.append({

                "configuration": name,

                **params,

                **metrics,

                "training_time_seconds":
                    training_time

            })

            print(
                "MAE:",
                round(metrics["MAE"], 4)
            )

            print(
                "RMSE:",
                round(metrics["RMSE"], 4)
            )

            print(
                "R2:",
                round(metrics["R2"], 4)
            )

            print(
                "sMAPE:",
                round(metrics["sMAPE"], 4)
            )

            print(
                "Training time:",
                round(training_time, 2),
                "seconds"
            )

            if metrics["RMSE"] < best_rmse:

                best_rmse = metrics["RMSE"]

                best_model = model

                best_config = config.copy()

                best_training_time = training_time

                print(">>> CẤU HÌNH TỐT NHẤT HIỆN TẠI")

        tuning_df = pd.DataFrame(
            tuning_reports
        )

        tuning_df = tuning_df.sort_values(
            "RMSE"
        ).reset_index(drop=True)

        return (

            best_model,

            best_config,

            best_training_time,

            tuning_df

        )


    # ======================================================
    # 7. LƯU MÔ HÌNH
    # ======================================================

    def save_model(
        self,
        model,
        best_config,
        horizon
    ):

        output_dir = (
            MODEL_DIR / f"{horizon}h"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        model_file = (
            output_dir /
            "best_random_forest.joblib"
        )

        joblib.dump(

            model,

            model_file,

            compress=3

        )

        metadata = {

            "model": MODEL_NAME,

            "forecast_hours": horizon,

            "num_features": len(self.features),

            "features": self.features,

            "best_configuration": best_config,

            "random_state": RANDOM_STATE,

            "selection_metric": "Validation RMSE",

            "target": "PM2.5",

            "unit": "µg/m³"

        }

        with open(

            output_dir / "model_config.json",

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                metadata,

                file,

                indent=4,

                ensure_ascii=False

            )

        print("\nĐã lưu mô hình:", model_file)


    # ======================================================
    # 8. ĐÁNH GIÁ MÔ HÌNH
    # ======================================================

    def evaluate_model(
        self,
        model,
        horizon,
        split,
        training_time,
        output_dir
    ):

        df, X, y = self.load_evaluation_data(

            horizon,

            split

        )

        start_time = perf_counter()

        predictions = model.predict(X)

        inference_time = (
            perf_counter() - start_time
        )

        result_df = df[[

            "station_name",

            "datetime_to_utc",

            "target_datetime_utc",

            "actual_pm25",

            "pm25_persistence"

        ]].copy()

        result_df["predicted_pm25"] = predictions

        result_df["error"] = (

            result_df["actual_pm25"] -

            result_df["predicted_pm25"]

        )

        result_df["absolute_error"] = (
            result_df["error"].abs()
        )

        result_df["model"] = MODEL_NAME

        result_df["forecast_hours"] = horizon

        result_df["split"] = split

        metrics_df = evaluate_predictions(

            df=result_df,

            model_name=MODEL_NAME,

            forecast_hours=horizon,

            split=split

        )

        metrics_df["training_time_seconds"] = (
            training_time
        )

        metrics_df["inference_time_seconds"] = (
            np.where(

                metrics_df["station_name"] == "all",

                inference_time,

                np.nan

            )
        )

        # Tính Persistence trên đúng tập mẫu đánh giá
        baseline_df = result_df.copy()

        baseline_df["predicted_pm25"] = (
            baseline_df["pm25_persistence"]
        )

        baseline_metrics = evaluate_predictions(

            df=baseline_df,

            model_name="Persistence",

            forecast_hours=horizon,

            split=split

        )

        baseline_metrics = baseline_metrics[[

            "station_name",

            "MAE",

            "RMSE"

        ]].rename(columns={

            "MAE": "baseline_MAE",

            "RMSE": "baseline_RMSE"

        })

        metrics_df = metrics_df.merge(

            baseline_metrics,

            on="station_name",

            how="left",

            validate="one_to_one"

        )

        for metric in ["MAE", "RMSE"]:

            metrics_df[
                f"{metric}_improvement_percent"
            ] = metrics_df.apply(

                lambda row: calculate_improvement(

                    row[f"baseline_{metric}"],

                    row[metric]

                ),

                axis=1

            )

        result_df.to_csv(

            output_dir /
            f"{split}_predictions.csv",

            index=False,

            encoding="utf-8-sig"

        )

        metrics_df.to_csv(

            output_dir /
            f"{split}_metrics.csv",

            index=False,

            encoding="utf-8-sig"

        )

        self.all_metrics.append(
            metrics_df
        )

        print("\n" + "=" * 70)

        print(
            f"RANDOM FOREST | "
            f"{horizon}h | {split.upper()}"
        )

        print("=" * 70)

        print(

            metrics_df[[

                "station_name",

                "num_samples",

                "MAE",

                "RMSE",

                "R2",

                "sMAPE",

                "MAE_improvement_percent",

                "RMSE_improvement_percent"

            ]].round(4).to_string(index=False)

        )


    # ======================================================
    # 9. FEATURE IMPORTANCE
    # ======================================================

    def save_feature_importance(
        self,
        model,
        output_dir
    ):

        importance_df = pd.DataFrame({

            "feature": self.features,

            "importance":
                model.feature_importances_

        })

        importance_df = importance_df.sort_values(

            "importance",

            ascending=False

        ).reset_index(drop=True)

        importance_df.insert(

            0,

            "rank",

            np.arange(
                1,
                len(importance_df) + 1
            )

        )

        importance_df.to_csv(

            output_dir /
            "feature_importance.csv",

            index=False,

            encoding="utf-8-sig"

        )

        print("\nTOP 10 FEATURE IMPORTANCE")

        print(

            importance_df.head(10)
            .round(6)
            .to_string(index=False)

        )


    # ======================================================
    # 10. HUẤN LUYỆN THEO KHOẢNG DỰ BÁO
    # ======================================================

    def train_horizon(self, horizon):

        print("\n" + "=" * 70)

        print("DỰ BÁO PM2.5:", horizon, "GIỜ")

        print("=" * 70)

        output_dir = (
            RESULT_DIR / f"{horizon}h"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        X_train, y_train = (
            self.load_train_data(horizon)
        )

        _, X_val, y_val = (
            self.load_evaluation_data(
                horizon,
                "validation"
            )
        )

        (
            best_model,

            best_config,

            training_time,

            tuning_df

        ) = self.train_models(

            X_train,

            y_train,

            X_val,

            y_val

        )

        tuning_df.to_csv(

            output_dir /
            "hyperparameter_results.csv",

            index=False,

            encoding="utf-8-sig"

        )

        print("\nCẤU HÌNH TỐT NHẤT")

        print(best_config)

        self.save_model(

            best_model,

            best_config,

            horizon

        )

        self.save_feature_importance(

            best_model,

            output_dir

        )

        self.evaluate_model(

            best_model,

            horizon,

            "validation",

            training_time,

            output_dir

        )

        if EVALUATE_TEST:

            self.evaluate_model(

                best_model,

                horizon,

                "test",

                training_time,

                output_dir

            )


    # ======================================================
    # 11. CHẠY CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        self.all_metrics = []

        print("=" * 70)

        print("TRAIN RANDOM FOREST")

        print("=" * 70)

        print(
            "Số đặc trưng:",
            len(self.features)
        )

        for horizon in FORECAST_HOURS:

            self.train_horizon(horizon)

        report_df = pd.concat(

            self.all_metrics,

            ignore_index=True

        )

        report_df.to_csv(

            RESULT_DIR /
            "random_forest_metrics.csv",

            index=False,

            encoding="utf-8-sig"

        )

        print("\n" + "=" * 70)

        print("TỔNG HỢP KẾT QUẢ RANDOM FOREST")

        print("=" * 70)

        summary = report_df.loc[

            report_df["station_name"] == "all"

        ]

        print(

            summary[[

                "forecast_hours",

                "split",

                "num_samples",

                "MAE",

                "RMSE",

                "R2",

                "sMAPE",

                "RMSE_improvement_percent"

            ]].round(4).to_string(index=False)

        )

        print("\nHOÀN THÀNH RANDOM FOREST")

        print("Mô hình:", MODEL_DIR)

        print("Báo cáo:", RESULT_DIR)


if __name__ == "__main__":

    trainer = RandomForestTrainer()

    trainer.run()
