
import json
import pandas as pd

from config.settings import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TIMEZONE
)


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

FORECAST_HOURS = [1, 3, 6, 12, 24]

LAG_HOURS = [1, 3, 6, 12, 24, 48, 168]

ROLLING_HOURS = [3, 6, 12, 24]

SPLIT_DIR = PROCESSED_DATA_DIR / "splits"

ML_DIR = SPLIT_DIR / "machine_learning"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
ML_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. DANH SÁCH ĐẶC TRƯNG
# ==========================================================

BASE_FEATURES = [

    "pm25",
    "pm10",
    "o3",
    "so2",

    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_gusts_10m",

    "wind_direction_sin",
    "wind_direction_cos",

    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos",
    "is_weekend",

    "pm25_is_observed",

    "latitude",
    "longitude"
]

LAG_FEATURES = [
    f"pm25_lag_{lag}"
    for lag in LAG_HOURS
]

ROLLING_FEATURES = [

    f"pm25_rolling_mean_{window}"
    for window in ROLLING_HOURS

] + [

    "pm25_rolling_std_6",
    "pm25_rolling_std_24",
    "pm25_rolling_min_24",
    "pm25_rolling_max_24"
]

ML_FEATURES = (
    BASE_FEATURES +
    LAG_FEATURES +
    ROLLING_FEATURES
)

DL_FEATURES = BASE_FEATURES.copy()


# ==========================================================
# 3. CLASS CHIA TẬP DỮ LIỆU
# ==========================================================

class DataSplitting:

    def __init__(self):

        self.input_file = (
            PROCESSED_DATA_DIR /
            "air_quality_features.csv"
        )

        self.reports = []


    # ======================================================
    # 4. ĐỌC DỮ LIỆU
    # ======================================================

    def load_data(self):

        df = pd.read_csv(self.input_file)

        for column in [
            "datetime_utc",
            "datetime_to_utc"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True,
                errors="raise"
            )

        df = df.sort_values([
            "station_name",
            "datetime_to_utc"
        ]).reset_index(drop=True)

        if df.duplicated(
            ["station_name", "datetime_to_utc"]
        ).any():

            raise ValueError(
                "Dữ liệu bị trùng thời gian và trạm"
            )

        print("Dữ liệu đầu vào:", df.shape)

        return df


    # ======================================================
    # 5. XÁC ĐỊNH RANH GIỚI THỜI GIAN
    # ======================================================

    def get_boundaries(self, df):

        timestamps = pd.DatetimeIndex(
            df["datetime_to_utc"].unique()
        ).sort_values()

        total_hours = len(timestamps)

        train_size = int(
            total_hours * TRAIN_RATIO
        )

        val_size = int(
            total_hours * VAL_RATIO
        )

        val_start = timestamps[train_size]

        test_start = timestamps[
            train_size + val_size
        ]

        data_end = (
            timestamps[-1] +
            pd.Timedelta(hours=1)
        )

        boundaries = {

            "train": (
                timestamps[0],
                val_start
            ),

            "validation": (
                val_start,
                test_start
            ),

            "test": (
                test_start,
                data_end
            )
        }

        print("\nRANH GIỚI THỜI GIAN")

        for name, (start, end) in boundaries.items():

            print(
                name,
                ":",
                start.tz_convert(TIMEZONE),
                "->",
                (end - pd.Timedelta(hours=1))
                .tz_convert(TIMEZONE)
            )

        return boundaries


    # ======================================================
    # 6. CHIA CHUỖI THỜI GIAN
    # ======================================================

    def split_data(self, df, boundaries):

        splits = {}

        for name, (start, end) in boundaries.items():

            mask = (

                (df["datetime_to_utc"] >= start) &

                (df["datetime_to_utc"] < end)

            )

            split_df = df.loc[mask].copy()

            # Vô hiệu hóa nhãn vượt ranh giới
            for horizon in FORECAST_HOURS:

                target = (
                    f"target_pm25_{horizon}h"
                )

                target_time = (
                    split_df["datetime_to_utc"] +
                    pd.Timedelta(hours=horizon)
                )

                outside = (

                    (target_time < start) |

                    (target_time >= end)

                )

                split_df.loc[
                    outside,
                    target
                ] = float("nan")

            splits[name] = split_df

            output_file = (
                SPLIT_DIR / f"{name}.csv"
            )

            split_df.to_csv(
                output_file,
                index=False,
                encoding="utf-8-sig"
            )

            print(
                "\n",
                name.upper(),
                ":",
                split_df.shape
            )

            print(
                split_df.groupby(
                    "station_name"
                ).size()
            )

            print("Đã lưu:", output_file)

        return splits


    # ======================================================
    # 7. TẠO DỮ LIỆU MACHINE LEARNING
    # ======================================================

    def prepare_ml_data(self, splits):

        metadata = [

            "station_name",
            "datetime_utc",
            "datetime_to_utc"
        ]

        for horizon in FORECAST_HOURS:

            target = f"target_pm25_{horizon}h"

            horizon_dir = ML_DIR / f"{horizon}h"

            horizon_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            for name, df in splits.items():

                required_columns = (
                    ML_FEATURES + [target]
                )

                valid_df = df.dropna(
                    subset=required_columns
                ).copy()

                valid_df["target_datetime_utc"] = (
                    valid_df["datetime_to_utc"] +
                    pd.Timedelta(hours=horizon)
                )

                columns = (

                    metadata +

                    ["target_datetime_utc"] +

                    ML_FEATURES +

                    [target]

                )

                valid_df = valid_df[columns]

                output_file = (
                    horizon_dir / f"{name}.csv"
                )

                valid_df.to_csv(
                    output_file,
                    index=False,
                    encoding="utf-8-sig"
                )

                for station, group in df.groupby(
                    "station_name"
                ):

                    valid_count = int(

                        valid_df["station_name"]
                        .eq(station)
                        .sum()

                    )

                    self.reports.append({

                        "split": name,

                        "station_name": station,

                        "forecast_hours": horizon,

                        "total_rows": len(group),

                        "valid_samples": valid_count,

                        "removed_samples": (
                            len(group) - valid_count
                        ),

                        "valid_percent": round(
                            valid_count / len(group) * 100,
                            2
                        )
                    })


    # ======================================================
    # 8. LƯU CẤU HÌNH ĐẶC TRƯNG
    # ======================================================

    def save_metadata(self, boundaries):

        metadata = {

            "forecast_hours": FORECAST_HOURS,

            "train_ratio": TRAIN_RATIO,

            "validation_ratio": VAL_RATIO,

            "test_ratio": TEST_RATIO,

            "ml_features": ML_FEATURES,

            "dl_features": DL_FEATURES,

            "boundaries": {

                name: {

                    "start": start.isoformat(),

                    "end_exclusive": end.isoformat()

                }

                for name, (start, end)
                in boundaries.items()

            }
        }

        output_file = (
            SPLIT_DIR / "dataset_config.json"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("\nĐã lưu:", output_file)


    # ======================================================
    # 9. LƯU BÁO CÁO
    # ======================================================

    def save_report(self):

        report_df = pd.DataFrame(
            self.reports
        )

        output_file = (
            REPORTS_DIR /
            "data_splitting_report.csv"
        )

        report_df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nBÁO CÁO CHIA TẬP DỮ LIỆU")

        print(report_df.to_string(index=False))

        summary = report_df.pivot_table(

            index="forecast_hours",

            columns="split",

            values="valid_samples",

            aggfunc="sum"

        ).reindex(

            columns=[
                "train",
                "validation",
                "test"
            ]

        )

        print("\nTỔNG HỢP SỐ MẪU HỢP LỆ")

        print(summary.to_string())

        print("\nĐã lưu:", output_file)


    # ======================================================
    # 10. CHẠY CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        self.reports = []

        print("=" * 70)
        print("DATA SPLITTING")
        print("=" * 70)

        df = self.load_data()

        boundaries = self.get_boundaries(df)

        splits = self.split_data(
            df,
            boundaries
        )

        self.prepare_ml_data(splits)

        self.save_metadata(boundaries)

        self.save_report()

        print("\n" + "=" * 70)

        print("HOÀN THÀNH CHIA TẬP DỮ LIỆU")

        print("=" * 70)

        print(
            "Số đặc trưng Machine Learning:",
            len(ML_FEATURES)
        )

        print(
            "Số đặc trưng Deep Learning:",
            len(DL_FEATURES)
        )


if __name__ == "__main__":

    data_splitting = DataSplitting()

    data_splitting.run()
