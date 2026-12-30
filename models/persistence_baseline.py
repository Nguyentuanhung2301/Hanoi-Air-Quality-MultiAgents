
import pandas as pd
import numpy as np

from time import perf_counter

from config.settings import (
    COMMON_EVALUATION_DIR,
    MODEL_RESULTS_DIR,
    FORECAST_HOURS
)

from models.evaluation import (
    evaluate_predictions
)


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

MODEL_NAME = "Persistence"

OUTPUT_DIR = (
    MODEL_RESULTS_DIR /
    "persistence"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# 2. CLASS PERSISTENCE BASELINE
# ==========================================================

class PersistenceBaseline:

    def __init__(self):

        self.reports = []

        self.predictions = []


    # ======================================================
    # 3. ĐỌC DỮ LIỆU ĐÁNH GIÁ CHUNG
    # ======================================================

    def load_data(self, horizon, split):

        file_path = (

            COMMON_EVALUATION_DIR /

            f"{horizon}h" /

            f"{split}.csv"

        )

        df = pd.read_csv(file_path)

        target_column = (
            f"target_pm25_{horizon}h"
        )

        df = df[[

            "station_name",

            "datetime_to_utc",

            "target_datetime_utc",

            "pm25",

            target_column

        ]].copy()

        df = df.rename(columns={

            target_column: "actual_pm25",

            "pm25": "current_pm25"

        })

        if df.duplicated([

            "station_name",

            "datetime_to_utc",

            "target_datetime_utc"

        ]).any():

            raise ValueError(
                "Dữ liệu đánh giá bị trùng"
            )

        return df


    # ======================================================
    # 4. THỰC HIỆN DỰ BÁO
    # ======================================================

    def predict(self, df):

        start_time = perf_counter()

        predictions = df[
            "current_pm25"
        ].to_numpy(dtype=float).copy()

        inference_time = (
            perf_counter() - start_time
        )

        df["predicted_pm25"] = predictions

        df["error"] = (

            df["actual_pm25"] -

            df["predicted_pm25"]

        )

        df["absolute_error"] = (

            df["error"].abs()

        )

        return df, inference_time


    # ======================================================
    # 5. ĐÁNH GIÁ VÀ LƯU KẾT QUẢ
    # ======================================================

    def evaluate(self, horizon, split):

        df = self.load_data(
            horizon,
            split
        )

        df, inference_time = self.predict(df)

        df["model"] = MODEL_NAME

        df["forecast_hours"] = horizon

        df["split"] = split

        metrics_df = evaluate_predictions(

            df=df,

            model_name=MODEL_NAME,

            forecast_hours=horizon,

            split=split

        )

        metrics_df["training_time_seconds"] = 0.0

        # Thời gian dự báo của toàn bộ tập
        metrics_df["inference_time_seconds"] = (
            np.where(
                metrics_df["station_name"] == "all",
                inference_time,
                np.nan
            )
        )

        self.reports.append(metrics_df)

        self.predictions.append(df)

        output_dir = (

            OUTPUT_DIR /

            f"{horizon}h"

        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(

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

        print("\n" + "=" * 70)

        print(
            f"PERSISTENCE | {horizon}h | "
            f"{split.upper()}"
        )

        print("=" * 70)

        print(

            metrics_df[[

                "station_name",

                "num_samples",

                "MAE",

                "RMSE",

                "R2",

                "sMAPE"

            ]].round(4).to_string(index=False)

        )


    # ======================================================
    # 6. LƯU BÁO CÁO TỔNG HỢP
    # ======================================================

    def save_results(self):

        report_df = pd.concat(

            self.reports,

            ignore_index=True

        )

        predictions_df = pd.concat(

            self.predictions,

            ignore_index=True

        )

        report_df.to_csv(

            OUTPUT_DIR /
            "persistence_metrics.csv",

            index=False,

            encoding="utf-8-sig"

        )

        predictions_df.to_csv(

            OUTPUT_DIR /
            "persistence_predictions.csv",

            index=False,

            encoding="utf-8-sig"

        )

        print("\n" + "=" * 70)

        print("TỔNG HỢP KẾT QUẢ PERSISTENCE")

        print("=" * 70)

        summary = report_df.loc[

            (report_df["station_name"] == "all") &

            (report_df["split"] == "test")

        ]

        print(

            summary[[

                "forecast_hours",

                "num_samples",

                "MAE",

                "RMSE",

                "R2",

                "sMAPE"

            ]].round(4).to_string(index=False)

        )

        print("\nĐã lưu:", OUTPUT_DIR)


    # ======================================================
    # 7. CHẠY CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        self.reports = []

        self.predictions = []

        print("=" * 70)

        print("PERSISTENCE BASELINE")

        print("=" * 70)

        for horizon in FORECAST_HOURS:

            for split in [

                "validation",

                "test"

            ]:

                self.evaluate(
                    horizon,
                    split
                )

        self.save_results()

        print("\n" + "=" * 70)

        print("HOÀN THÀNH PERSISTENCE BASELINE")

        print("=" * 70)


if __name__ == "__main__":

    baseline = PersistenceBaseline()

    baseline.run()
