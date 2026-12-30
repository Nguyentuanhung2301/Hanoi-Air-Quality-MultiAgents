
import numpy as np
import pandas as pd

from config.settings import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TIMEZONE
)


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

LAG_HOURS = [1, 3, 6, 12, 24, 48, 168]

ROLLING_HOURS = [3, 6, 12, 24]

FORECAST_HOURS = [1, 3, 6, 12, 24]


# ==========================================================
# 2. CLASS FEATURE ENGINEERING
# ==========================================================

class FeatureEngineering:

    def __init__(self):

        self.input_file = (
            PROCESSED_DATA_DIR /
            "air_quality_hanoi.csv"
        )

        self.output_file = (
            PROCESSED_DATA_DIR /
            "air_quality_features.csv"
        )


    # ======================================================
    # 3. ĐỌC DỮ LIỆU
    # ======================================================

    def load_data(self):

        df = pd.read_csv(self.input_file)

        df["datetime_utc"] = pd.to_datetime(
            df["datetime_utc"],
            utc=True,
            errors="raise"
        )

        df["datetime_to_utc"] = pd.to_datetime(
            df["datetime_to_utc"],
            utc=True,
            errors="raise"
        )

        df = df.sort_values([
            "station_name",
            "datetime_utc"
        ]).reset_index(drop=True)

        if df.duplicated(
            subset=["station_name", "datetime_utc"]
        ).any():

            raise ValueError(
                "Dữ liệu bị trùng thời gian và trạm"
            )

        print("Dữ liệu ban đầu:", df.shape)

        return df


    # ======================================================
    # 4. ĐẶC TRƯNG THỜI GIAN
    # ======================================================

    def create_time_features(self, df):

        # Sử dụng thời điểm kết thúc khoảng đo
        local_time = df["datetime_to_utc"].dt.tz_convert(
            TIMEZONE
        )

        df["hour"] = local_time.dt.hour

        df["day_of_week"] = (
            local_time.dt.dayofweek
        )

        df["month"] = local_time.dt.month

        df["is_weekend"] = (
            df["day_of_week"] >= 5
        ).astype(int)

        df["hour_sin"] = np.sin(
            2 * np.pi * df["hour"] / 24
        )

        df["hour_cos"] = np.cos(
            2 * np.pi * df["hour"] / 24
        )

        df["day_sin"] = np.sin(
            2 * np.pi * df["day_of_week"] / 7
        )

        df["day_cos"] = np.cos(
            2 * np.pi * df["day_of_week"] / 7
        )

        df["month_sin"] = np.sin(
            2 * np.pi * (df["month"] - 1) / 12
        )

        df["month_cos"] = np.cos(
            2 * np.pi * (df["month"] - 1) / 12
        )

        return df


    # ======================================================
    # 5. ĐẶC TRƯNG HƯỚNG GIÓ
    # ======================================================

    def create_wind_features(self, df):

        radians = np.deg2rad(
            df["wind_direction_10m"]
        )

        df["wind_direction_sin"] = np.sin(
            radians
        )

        df["wind_direction_cos"] = np.cos(
            radians
        )

        return df


    # ======================================================
    # 6. LAG FEATURES
    # ======================================================

    def create_lag_features(self, df):

        for lag in LAG_HOURS:

            df[f"pm25_lag_{lag}"] = (
                df["pm25"].shift(lag)
            )

        return df


    # ======================================================
    # 7. ROLLING FEATURES
    # ======================================================

    def create_rolling_features(self, df):

        for window in ROLLING_HOURS:

            df[f"pm25_rolling_mean_{window}"] = (
                df["pm25"]
                .rolling(
                    window=window,
                    min_periods=window
                )
                .mean()
            )

        for window in [6, 24]:

            df[f"pm25_rolling_std_{window}"] = (
                df["pm25"]
                .rolling(
                    window=window,
                    min_periods=window
                )
                .std()
            )

        df["pm25_rolling_min_24"] = (
            df["pm25"]
            .rolling(
                window=24,
                min_periods=24
            )
            .min()
        )

        df["pm25_rolling_max_24"] = (
            df["pm25"]
            .rolling(
                window=24,
                min_periods=24
            )
            .max()
        )

        return df


    # ======================================================
    # 8. TẠO NHÃN DỰ BÁO
    # ======================================================

    def create_targets(self, df):

        for horizon in FORECAST_HOURS:

            # Chỉ sử dụng PM2.5 quan trắc thực tế
            df[f"target_pm25_{horizon}h"] = (
                df["pm25_observed"]
                .shift(-horizon)
            )

        return df


    # ======================================================
    # 9. XỬ LÝ RIÊNG TỪNG TRẠM
    # ======================================================

    def process_station(self, df):

        df = df.copy()

        df = df.sort_values(
            "datetime_utc"
        ).reset_index(drop=True)

        # Kiểm tra tính liên tục của chuỗi thời gian
        time_diff = df["datetime_utc"].diff().dropna()

        if not time_diff.eq(
            pd.Timedelta(hours=1)
        ).all():

            raise ValueError(
                "Chuỗi thời gian không liên tục theo giờ"
            )

        station = df["station_name"].iloc[0]

        print("\n" + "=" * 60)
        print("TRẠM:", station)
        print("=" * 60)

        df = self.create_time_features(df)

        df = self.create_wind_features(df)

        df = self.create_lag_features(df)

        df = self.create_rolling_features(df)

        df = self.create_targets(df)

        print("Số dòng:", len(df))

        print("Số cột:", len(df.columns))

        print("\nSố nhãn dự báo hợp lệ:")

        for horizon in FORECAST_HOURS:

            column = f"target_pm25_{horizon}h"

            print(
                column,
                ":",
                df[column].notna().sum()
            )

        return df


    # ======================================================
    # 10. TẠO BÁO CÁO ĐẶC TRƯNG
    # ======================================================

    def create_report(self, df):

        reports = []

        for station, group in df.groupby(
            "station_name"
        ):

            for column in group.columns:

                missing = int(
                    group[column].isna().sum()
                )

                reports.append({

                    "station_name": station,

                    "feature": column,

                    "total_rows": len(group),

                    "valid_values": len(group) - missing,

                    "missing_values": missing,

                    "missing_percent": round(
                        missing / len(group) * 100,
                        2
                    ),

                    "data_type": str(
                        group[column].dtype
                    )

                })

        report_df = pd.DataFrame(reports)

        report_file = (
            REPORTS_DIR /
            "feature_engineering_report.csv"
        )

        report_df.to_csv(
            report_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nBáo cáo đặc trưng:", report_file)


    # ======================================================
    # 11. THỐNG KÊ MẪU DỰ BÁO CƠ SỞ
    # ======================================================

    def check_baseline_samples(self, df):

        # Các đặc trưng cơ sở để kiểm tra
        features = [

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

            "pm25_lag_1",
            "pm25_lag_3",
            "pm25_lag_6",
            "pm25_lag_12",
            "pm25_lag_24",
            "pm25_lag_48",
            "pm25_lag_168",

            "pm25_rolling_mean_3",
            "pm25_rolling_mean_6",
            "pm25_rolling_mean_12",
            "pm25_rolling_mean_24",

            "pm25_rolling_std_6",
            "pm25_rolling_std_24",

            "pm25_rolling_min_24",
            "pm25_rolling_max_24"
        ]

        reports = []

        print("\n" + "=" * 60)
        print("KIỂM TRA MẪU DỰ BÁO CƠ SỞ")
        print("=" * 60)

        for station, group in df.groupby(
            "station_name"
        ):

            valid_input = (
                group[features]
                .notna()
                .all(axis=1)
            )

            for horizon in FORECAST_HOURS:

                target = f"target_pm25_{horizon}h"

                valid_target = group[target].notna()

                valid_samples = int((
                    valid_input & valid_target
                ).sum())

                reports.append({

                    "station_name": station,

                    "forecast_hours": horizon,

                    "total_rows": len(group),

                    "valid_inputs": int(
                        valid_input.sum()
                    ),

                    "valid_targets": int(
                        valid_target.sum()
                    ),

                    "valid_samples": valid_samples,

                    "valid_percent": round(
                        valid_samples / len(group) * 100,
                        2
                    )

                })

        report_df = pd.DataFrame(reports)

        print(report_df.to_string(index=False))

        report_df.to_csv(
            REPORTS_DIR / "forecast_samples_report.csv",
            index=False,
            encoding="utf-8-sig"
        )


    # ======================================================
    # 12. CHẠY TOÀN BỘ CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        print("=" * 60)
        print("FEATURE ENGINEERING")
        print("=" * 60)

        df = self.load_data()

        all_data = []

        for station, group in df.groupby(
            "station_name"
        ):

            station_df = self.process_station(
                group
            )

            all_data.append(station_df)

        final_df = pd.concat(
            all_data,
            ignore_index=True
        )

        final_df.to_csv(
            self.output_file,
            index=False,
            encoding="utf-8-sig"
        )

        self.create_report(final_df)

        self.check_baseline_samples(final_df)

        print("\n" + "=" * 60)
        print("HOÀN THÀNH FEATURE ENGINEERING")
        print("=" * 60)

        print("Tổng số dòng:", len(final_df))

        print("Tổng số cột:", len(final_df.columns))

        print("Đã lưu:", self.output_file)

        return final_df


if __name__ == "__main__":

    feature_engineering = FeatureEngineering()

    feature_engineering.run()
