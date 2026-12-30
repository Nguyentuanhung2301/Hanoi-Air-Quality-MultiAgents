
import json
import pandas as pd
import numpy as np

from config.settings import (
    OPENAQ_DATA_DIR,
    OPENMETEO_DATA_DIR,
    REPORTS_DIR,
    STATIONS_FILE,
    START_DATE,
    END_DATE,
    TIMEZONE
)


class DataQualityAgent:

    def __init__(self):

        self.reports = []

        with open(
            STATIONS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            self.stations = json.load(file)["stations"]

        # Tạo chuỗi thời gian đầy đủ theo giờ
        self.expected_hours = pd.date_range(
            start=pd.Timestamp(
                START_DATE,
                tz=TIMEZONE
            ),
            end=pd.Timestamp(
                END_DATE,
                tz=TIMEZONE
            ) + pd.Timedelta(days=1),
            freq="h",
            inclusive="left"
        ).tz_convert("UTC")


    # Kiểm tra chất lượng một biến dữ liệu
    def check_variable(
        self,
        df,
        file_name,
        source,
        station_name,
        variable,
        column
    ):

        timestamps = pd.to_datetime(
            df["datetime_utc"],
            utc=True,
            errors="coerce"
        )

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Chuyển vô cực thành giá trị thiếu
        values = values.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Kiểm tra thời gian
        invalid_timestamps = int(
            timestamps.isna().sum()
        )

        valid_times = timestamps.dropna()

        duplicate_timestamps = int(
            valid_times.duplicated().sum()
        )

        off_hour = int(
            (
                valid_times != valid_times.dt.floor("h")
            ).sum()
        )

        observed_hours = pd.DatetimeIndex(
            valid_times.unique()
        )

        missing_hours = len(
            self.expected_hours.difference(
                observed_hours
            )
        )

        outside_hours = len(
            observed_hours.difference(
                self.expected_hours
            )
        )

        # Kiểm tra giá trị âm
        negative_values = int(
            (values < 0).sum()
        )

        # Các biến không được phép âm
        nonnegative_variables = [
            "pm25", "pm10", "co",
            "no2", "o3", "so2",
            "precipitation",
            "wind_speed_10m",
            "wind_gusts_10m",
            "surface_pressure"
        ]

        invalid_values = pd.Series(
            False,
            index=df.index
        )

        if variable in nonnegative_variables:

            invalid_values = values < 0

        elif variable in [
            "relative_humidity_2m",
            "cloud_cover"
        ]:

            invalid_values = (
                (values < 0) |
                (values > 100)
            )

        elif variable == "wind_direction_10m":

            invalid_values = (
                (values < 0) |
                (values > 360)
            )

        if variable == "surface_pressure":

            invalid_values = values <= 0

        # Kiểm tra số giờ có dữ liệu hợp lệ
        usable_mask = (
            timestamps.notna() &
            values.notna() &
            ~invalid_values &
            timestamps.isin(self.expected_hours)
        )

        usable_hours = timestamps[
            usable_mask
        ].nunique()

        expected_count = len(
            self.expected_hours
        )

        usable_percent = (
            usable_hours / expected_count * 100
        )

        # Phát hiện giá trị bất thường bằng IQR
        clean_values = values[
            ~invalid_values
        ].dropna()

        q1 = clean_values.quantile(0.25)
        q3 = clean_values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        if pd.notna(iqr) and iqr > 0:

            outlier_count = int(
                (
                    (clean_values < lower_bound) |
                    (clean_values > upper_bound)
                ).sum()
            )

        else:

            outlier_count = 0

        report = {
            "source": source,
            "station_name": station_name,
            "file_name": file_name,
            "variable": variable,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "expected_hours": expected_count,
            "missing_hours": missing_hours,
            "missing_hour_percent": round(
                missing_hours / expected_count * 100,
                2
            ),
            "missing_values": int(
                values.isna().sum()
            ),
            "duplicate_rows": int(
                df.duplicated().sum()
            ),
            "duplicate_timestamps": duplicate_timestamps,
            "invalid_timestamps": invalid_timestamps,
            "off_hour_timestamps": off_hour,
            "outside_hours": outside_hours,
            "negative_values": negative_values,
            "invalid_values": int(
                invalid_values.sum()
            ),
            "outliers_iqr": outlier_count,
            "usable_hours": usable_hours,
            "usable_percent": round(
                usable_percent,
                2
            ),
            "min_value": clean_values.min(),
            "max_value": clean_values.max(),
            "mean_value": clean_values.mean(),
            "first_datetime": valid_times.min(),
            "last_datetime": valid_times.max()
        }

        self.reports.append(report)

        print(
            f"{station_name:12} | "
            f"{variable:22} | "
            f"Rows: {len(df):5} | "
            f"Missing hours: {missing_hours:5} | "
            f"Usable: {usable_percent:.2f}%"
        )


    # Kiểm tra dữ liệu OpenAQ
    def check_openaq(self):

        print("\n" + "=" * 80)
        print("KIỂM TRA DỮ LIỆU OPENAQ")
        print("=" * 80)

        for station in self.stations:

            station_name = station["name"]

            for parameter in station["sensors"]:

                file_path = (
                    OPENAQ_DATA_DIR /
                    f"{station_name}_{parameter}.csv"
                )

                if not file_path.exists():

                    raise FileNotFoundError(
                        f"Không tìm thấy: {file_path}"
                    )

                df = pd.read_csv(file_path)

                self.check_variable(
                    df=df,
                    file_name=file_path.name,
                    source="OpenAQ",
                    station_name=station_name,
                    variable=parameter,
                    column="value"
                )


    # Kiểm tra dữ liệu Open-Meteo
    def check_openmeteo(self):

        print("\n" + "=" * 80)
        print("KIỂM TRA DỮ LIỆU OPEN-METEO")
        print("=" * 80)

        weather_variables = [
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "precipitation",
            "surface_pressure",
            "cloud_cover",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m"
        ]

        for station in self.stations:

            station_name = station["name"]

            file_path = (
                OPENMETEO_DATA_DIR /
                f"{station_name}_weather.csv"
            )

            if not file_path.exists():

                raise FileNotFoundError(
                    f"Không tìm thấy: {file_path}"
                )

            df = pd.read_csv(file_path)

            for variable in weather_variables:

                self.check_variable(
                    df=df,
                    file_name=file_path.name,
                    source="Open-Meteo",
                    station_name=station_name,
                    variable=variable,
                    column=variable
                )


    # Xuất báo cáo chất lượng dữ liệu
    def save_report(self):

        report_df = pd.DataFrame(
            self.reports
        )

        output_file = (
            REPORTS_DIR /
            "data_quality_report.csv"
        )

        report_df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("\n" + "=" * 80)
        print("TỔNG HỢP CHẤT LƯỢNG DỮ LIỆU")
        print("=" * 80)

        summary_columns = [
            "source",
            "station_name",
            "variable",
            "total_rows",
            "missing_hours",
            "missing_values",
            "duplicate_timestamps",
            "invalid_values",
            "outliers_iqr",
            "usable_percent"
        ]

        print(
            report_df[
                summary_columns
            ].to_string(index=False)
        )

        print("\nSố thông số đã kiểm tra:", len(report_df))

        print("\nĐã lưu báo cáo tại:", output_file)

        return report_df


    # Chạy toàn bộ quá trình kiểm tra
    def run(self):

        self.reports = []

        self.check_openaq()

        self.check_openmeteo()

        return self.save_report()


if __name__ == "__main__":

    agent = DataQualityAgent()

    agent.run()
