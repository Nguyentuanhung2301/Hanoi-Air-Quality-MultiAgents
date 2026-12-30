
import json
import pandas as pd
import numpy as np

from config.settings import (
    OPENAQ_DATA_DIR,
    OPENMETEO_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    STATIONS_FILE,
    START_DATE,
    END_DATE,
    TIMEZONE
)


# ==========================================================
# 1. CẤU HÌNH TIỀN XỬ LÝ
# ==========================================================

AIR_VARIABLES = [
    "pm25",
    "pm10",
    "co",
    "no2",
    "o3",
    "so2"
]

WEATHER_VARIABLES = [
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

# Các biến được xử lý dữ liệu thiếu
FILL_VARIABLES = [
    "pm25",
    "pm10",
    "o3",
    "so2"
]

# Số giờ tối đa được Forward Fill
MAX_FILL_HOURS = 3


# ==========================================================
# 2. CLASS TIỀN XỬ LÝ DỮ LIỆU
# ==========================================================

class DataPreprocessing:

    def __init__(self):

        # Đọc thông tin các trạm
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

        self.reports = []


    # ======================================================
    # 3. CHUẨN HÓA DỮ LIỆU SỐ
    # ======================================================

    def clean_numeric(self, series):

        series = pd.to_numeric(
            series,
            errors="coerce"
        )

        series = series.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return series


    # ======================================================
    # 4. ĐỌC VÀ LÀM SẠCH DỮ LIỆU OPENAQ
    # ======================================================

    def load_sensor(self, station, variable):

        file_path = (
            OPENAQ_DATA_DIR /
            f"{station['name']}_{variable}.csv"
        )

        df = pd.read_csv(file_path)

        # Kiểm tra đơn vị đo
        units = set(
            df["unit"].dropna().unique()
        )

        if units != {"µg/m³"}:

            raise ValueError(
                f"Đơn vị không hợp lệ: "
                f"{file_path.name}: {units}"
            )

        # Kiểm tra đúng cảm biến và trạm
        if not df["sensor_id"].eq(
            station["sensors"][variable]
        ).all():

            raise ValueError(
                f"Sai Sensor ID: {file_path.name}"
            )

        if not df["location_id"].eq(
            station["location_id"]
        ).all():

            raise ValueError(
                f"Sai Location ID: {file_path.name}"
            )

        # Chuẩn hóa thời gian bắt đầu khoảng đo
        df["datetime_utc"] = pd.to_datetime(
            df["datetime_utc"],
            utc=True,
            errors="coerce"
        )

        # Chuẩn hóa thời gian kết thúc khoảng đo
        df["datetime_to_utc"] = pd.to_datetime(
            df["datetime_to_utc"],
            utc=True,
            errors="coerce"
        )

        # Chuẩn hóa giá trị nồng độ
        df["value"] = self.clean_numeric(
            df["value"]
        )

        # Nồng độ âm được xem là không hợp lệ
        df.loc[
            df["value"] < 0,
            "value"
        ] = np.nan

        # Loại thời gian không hợp lệ
        df = df.dropna(
            subset=[
                "datetime_utc",
                "datetime_to_utc"
            ]
        )

        # Kiểm tra khoảng đo đúng một giờ
        duration = (
            df["datetime_to_utc"] -
            df["datetime_utc"]
        )

        if not duration.eq(
            pd.Timedelta(hours=1)
        ).all():

            raise ValueError(
                f"Khoảng đo không đúng 1 giờ: "
                f"{file_path.name}"
            )

        # Chỉ giữ các mốc giờ trong phạm vi yêu cầu
        df = df[
            df["datetime_utc"].isin(
                self.expected_hours
            )
        ]

        # Loại dòng trùng hoàn toàn
        df = df.drop_duplicates()

        # Kiểm tra các mốc giờ trùng còn lại
        if df["datetime_utc"].duplicated().any():

            raise ValueError(
                f"Trùng mốc thời gian: "
                f"{file_path.name}"
            )

        # Chuyển thành chuỗi thời gian
        series = df.set_index(
            "datetime_utc"
        )["value"]

        # Bổ sung các mốc giờ còn thiếu
        series = series.reindex(
            self.expected_hours
        )

        series.name = variable

        return series


    # ======================================================
    # 5. KẾT HỢP 6 THÔNG SỐ OPENAQ
    # ======================================================

    def load_air_quality(self, station):

        df = pd.DataFrame(
            index=self.expected_hours
        )

        for variable in AIR_VARIABLES:

            df[variable] = self.load_sensor(
                station,
                variable
            )

        df.index.name = "datetime_utc"

        return df


    # ======================================================
    # 6. ĐỌC VÀ LÀM SẠCH DỮ LIỆU OPEN-METEO
    # ======================================================

    def load_weather(self, station):

        file_path = (
            OPENMETEO_DATA_DIR /
            f"{station['name']}_weather.csv"
        )

        df = pd.read_csv(file_path)

        # Kiểm tra Location ID
        if not df["location_id"].eq(
            station["location_id"]
        ).all():

            raise ValueError(
                f"Sai Location ID: {file_path.name}"
            )

        # Chuẩn hóa thời gian
        df["datetime_utc"] = pd.to_datetime(
            df["datetime_utc"],
            utc=True,
            errors="coerce"
        )

        df = df.dropna(
            subset=["datetime_utc"]
        )

        df = df.drop_duplicates()

        if df["datetime_utc"].duplicated().any():

            raise ValueError(
                f"Trùng thời gian: {file_path.name}"
            )

        # Chuẩn hóa các biến thời tiết
        for variable in WEATHER_VARIABLES:

            df[variable] = self.clean_numeric(
                df[variable]
            )

        # Độ ẩm và độ che phủ mây: 0 - 100%
        for variable in [
            "relative_humidity_2m",
            "cloud_cover"
        ]:

            df.loc[
                ~df[variable].between(0, 100),
                variable
            ] = np.nan

        # Các thông số không được âm
        for variable in [
            "precipitation",
            "wind_speed_10m",
            "wind_gusts_10m"
        ]:

            df.loc[
                df[variable] < 0,
                variable
            ] = np.nan

        # Áp suất phải lớn hơn 0
        df.loc[
            df["surface_pressure"] <= 0,
            "surface_pressure"
        ] = np.nan

        # Hướng gió: 0 - 360 độ
        df.loc[
            ~df["wind_direction_10m"].between(0, 360),
            "wind_direction_10m"
        ] = np.nan

        # Đồng bộ chuỗi thời gian
        df = df.set_index("datetime_utc")

        df = df[WEATHER_VARIABLES]

        df = df.reindex(
            self.expected_hours
        )

        df.index.name = "datetime_utc"

        return df


    # ======================================================
    # 7. XỬ LÝ DỮ LIỆU THIẾU
    # ======================================================

    def fill_missing_values(self, df):

        for variable in FILL_VARIABLES:

            df[variable] = df[variable].ffill(
                limit=MAX_FILL_HOURS
            )

        return df


    # ======================================================
    # 8. TẠO BÁO CÁO TIỀN XỬ LÝ
    # ======================================================

    def create_report(
        self,
        station,
        df,
        missing_before
    ):

        missing_after = df.isna().sum()

        for variable in (
            AIR_VARIABLES + WEATHER_VARIABLES
        ):

            before = int(
                missing_before[variable]
            )

            after = int(
                missing_after[variable]
            )

            self.reports.append({

                "station_name": station["name"],

                "variable": variable,

                "total_rows": len(df),

                "missing_before": before,

                "missing_percent_before": round(
                    before / len(df) * 100,
                    2
                ),

                "missing_after": after,

                "missing_percent_after": round(
                    after / len(df) * 100,
                    2
                ),

                "filled_values": before - after,

                "method": (
                    "Forward Fill (limit=3)"
                    if variable in FILL_VARIABLES
                    else "Keep original"
                )
            })


    # ======================================================
    # 9. TIỀN XỬ LÝ DỮ LIỆU TỪNG TRẠM
    # ======================================================

    def process_station(self, station):

        print("\n" + "=" * 70)

        print(
            "TIỀN XỬ LÝ:",
            station["display_name"]
        )

        print("=" * 70)

        # Đọc dữ liệu OpenAQ
        air_df = self.load_air_quality(
            station
        )

        # Đọc dữ liệu Open-Meteo
        weather_df = self.load_weather(
            station
        )

        # Kết hợp hai nguồn theo thời gian
        df = air_df.join(
            weather_df,
            how="left"
        )

        # Thống kê dữ liệu thiếu trước xử lý
        missing_before = df.isna().sum()

        # Giữ nguyên PM2.5 quan trắc thực tế
        df["pm25_observed"] = df["pm25"]

        # Đánh dấu PM2.5 quan trắc thực tế
        df["pm25_is_observed"] = (
            df["pm25"].notna().astype(int)
        )

        # Xử lý Missing Values
        df = self.fill_missing_values(df)

        # Tạo báo cáo
        self.create_report(
            station,
            df,
            missing_before
        )

        # Thêm thông tin trạm
        df["station_name"] = station["name"]

        df["location_id"] = station["location_id"]

        df["latitude"] = station["latitude"]

        df["longitude"] = station["longitude"]

        # Thời gian địa phương
        df["datetime_local"] = (
            df.index.tz_convert(TIMEZONE)
        )

        # Thời điểm kết thúc khoảng đo OpenAQ
        df["datetime_to_utc"] = (
            df.index + pd.Timedelta(hours=1)
        )

        df["datetime_to_local"] = (
            df["datetime_to_utc"]
            .dt.tz_convert(TIMEZONE)
        )

        # Chuyển index thành cột
        df = df.reset_index()

        # Sắp xếp thứ tự các cột
        columns = [

            "datetime_utc",
            "datetime_local",

            "datetime_to_utc",
            "datetime_to_local",

            "station_name",
            "location_id",
            "latitude",
            "longitude"

        ] + AIR_VARIABLES + WEATHER_VARIABLES + [

            "pm25_observed",
            "pm25_is_observed"
        ]

        df = df[columns]

        # Lưu dữ liệu từng trạm
        output_file = (
            PROCESSED_DATA_DIR /
            f"{station['name']}_processed.csv"
        )

        df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("Số dòng:", len(df))

        print("Số cột:", len(df.columns))

        print("\nMissing Values trước xử lý:")

        print(missing_before)

        print("\nMissing Values sau xử lý:")

        print(
            df[
                AIR_VARIABLES + WEATHER_VARIABLES
            ].isna().sum()
        )

        print(
            "\nSố giá trị PM2.5 quan trắc thực tế:",
            df["pm25_is_observed"].sum()
        )

        print("\nĐã lưu:", output_file)

        return df


    # ======================================================
    # 10. CHẠY TOÀN BỘ QUÁ TRÌNH
    # ======================================================

    def run(self):

        self.reports = []

        all_data = []

        for station in self.stations:

            station_df = self.process_station(
                station
            )

            all_data.append(station_df)

        # Kết hợp dữ liệu hai trạm
        final_df = pd.concat(
            all_data,
            ignore_index=True
        )

        final_df = final_df.sort_values(
            [
                "station_name",
                "datetime_utc"
            ]
        ).reset_index(drop=True)

        # Kiểm tra khóa thời gian và trạm
        if final_df.duplicated(
            subset=[
                "location_id",
                "datetime_utc"
            ]
        ).any():

            raise ValueError(
                "Dữ liệu tổng hợp bị trùng"
            )

        # Lưu bộ dữ liệu tổng hợp
        output_file = (
            PROCESSED_DATA_DIR /
            "air_quality_hanoi.csv"
        )

        final_df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        # Lưu báo cáo tiền xử lý
        report_df = pd.DataFrame(
            self.reports
        )

        report_file = (
            REPORTS_DIR /
            "preprocessing_report.csv"
        )

        report_df.to_csv(
            report_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("\n" + "=" * 70)

        print("HOÀN THÀNH TIỀN XỬ LÝ DỮ LIỆU")

        print("=" * 70)

        print("Tổng số dòng:", len(final_df))

        print("Tổng số cột:", len(final_df.columns))

        print(
            "Tổng số giá trị được điền:",
            report_df["filled_values"].sum()
        )

        print("\nBÁO CÁO TIỀN XỬ LÝ")

        print(
            report_df.to_string(index=False)
        )

        print("\nDữ liệu tổng hợp:", output_file)

        print("Báo cáo tiền xử lý:", report_file)

        return final_df


if __name__ == "__main__":

    preprocessing = DataPreprocessing()

    preprocessing.run()
