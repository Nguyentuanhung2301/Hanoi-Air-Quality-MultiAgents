
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from config.settings import (
    OPENAQ_DATA_DIR,
    OPENMETEO_DATA_DIR,
    REPORTS_DIR,
    BEFORE_PREPROCESSING_DIR,
    STATIONS_FILE,
    START_DATE,
    END_DATE,
    TIMEZONE
)


# ==========================================================
# 1. CẤU HÌNH BIỂU ĐỒ
# ==========================================================

sns.set_theme(
    style="whitegrid",
    palette="deep"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "figure.titlesize": 17,
    "axes.unicode_minus": False
})

# False: Chỉ lưu biểu đồ
# True: Lưu và hiển thị biểu đồ
SHOW_FIGURES = False

DPI = 300

STATION_NAMES = {
    "giai_phong": "Giải Phóng",
    "nhan_chinh": "Nhân Chính"
}

STATION_COLORS = {
    "giai_phong": "#2878B5",
    "nhan_chinh": "#2A9D8F"
}

AIR_VARIABLES = [
    "pm25",
    "pm10",
    "co",
    "no2",
    "o3",
    "so2"
]

AIR_LABELS = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "co": "CO",
    "no2": "NO₂",
    "o3": "O₃",
    "so2": "SO₂"
}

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

WEATHER_LABELS = {
    "temperature_2m": "Nhiệt độ (°C)",
    "relative_humidity_2m": "Độ ẩm (%)",
    "dew_point_2m": "Điểm sương (°C)",
    "precipitation": "Lượng mưa (mm)",
    "surface_pressure": "Áp suất (hPa)",
    "cloud_cover": "Độ che phủ mây (%)",
    "wind_speed_10m": "Tốc độ gió (km/h)",
    "wind_direction_10m": "Hướng gió (°)",
    "wind_gusts_10m": "Gió giật (km/h)"
}


# ==========================================================
# 2. CLASS TRỰC QUAN HÓA DỮ LIỆU
# ==========================================================

class RawDataVisualizer:

    def __init__(self):

        with open(
            STATIONS_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            self.stations = json.load(file)["stations"]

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

        self.air_data = {}
        self.weather_data = {}
        self.merged_data = {}

        self.quality_report = pd.read_csv(
            REPORTS_DIR / "data_quality_report.csv"
        )

        self.output_dir = BEFORE_PREPROCESSING_DIR

        self.figure_count = 0


    # ======================================================
    # 3. LƯU BIỂU ĐỒ
    # ======================================================

    def save_figure(self, fig, filename):

        output_file = self.output_dir / filename

        fig.tight_layout()

        fig.savefig(
            output_file,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white"
        )

        self.figure_count += 1

        print("Đã lưu:", output_file.name)

        if SHOW_FIGURES:
            plt.show()

        plt.close(fig)


    # ======================================================
    # 4. ĐỌC DỮ LIỆU OPENAQ
    # ======================================================

    def load_air_data(self):

        print("\nĐang đọc dữ liệu OpenAQ...")

        for station in self.stations:

            station_name = station["name"]

            df_station = pd.DataFrame(
                index=self.expected_hours
            )

            for variable in AIR_VARIABLES:

                file_path = (
                    OPENAQ_DATA_DIR /
                    f"{station_name}_{variable}.csv"
                )

                df = pd.read_csv(file_path)

                df["datetime_utc"] = pd.to_datetime(
                    df["datetime_utc"],
                    utc=True,
                    errors="coerce"
                )

                df["value"] = pd.to_numeric(
                    df["value"],
                    errors="coerce"
                )

                df["value"] = df["value"].replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                if df["datetime_utc"].duplicated().any():
                    raise ValueError(
                        f"Trùng thời gian: {file_path.name}"
                    )

                # Đồng bộ thời gian trong bộ nhớ
                series = df.set_index(
                    "datetime_utc"
                )["value"]

                df_station[variable] = series.reindex(
                    self.expected_hours
                )

            df_station.index.name = "datetime_utc"

            self.air_data[station_name] = df_station

            print(
                station_name,
                ":", df_station.shape
            )


    # ======================================================
    # 5. ĐỌC DỮ LIỆU OPEN-METEO
    # ======================================================

    def load_weather_data(self):

        print("\nĐang đọc dữ liệu Open-Meteo...")

        for station in self.stations:

            station_name = station["name"]

            file_path = (
                OPENMETEO_DATA_DIR /
                f"{station_name}_weather.csv"
            )

            df = pd.read_csv(file_path)

            df["datetime_utc"] = pd.to_datetime(
                df["datetime_utc"],
                utc=True,
                errors="coerce"
            )

            if df["datetime_utc"].duplicated().any():
                raise ValueError(
                    f"Trùng thời gian: {file_path.name}"
                )

            df = df.set_index("datetime_utc")

            df = df[WEATHER_VARIABLES].apply(
                pd.to_numeric,
                errors="coerce"
            )

            df = df.replace(
                [np.inf, -np.inf],
                np.nan
            )

            df = df.reindex(
                self.expected_hours
            )

            self.weather_data[station_name] = df

            print(
                station_name,
                ":", df.shape
            )


    # ======================================================
    # 6. KẾT HỢP TẠM THỜI ĐỂ PHÂN TÍCH
    # ======================================================

    def merge_for_analysis(self):

        for station in self.stations:

            station_name = station["name"]

            df = self.air_data[station_name].join(
                self.weather_data[station_name],
                how="left"
            )

            self.merged_data[station_name] = df

        print("\nĐã đồng bộ dữ liệu phục vụ EDA.")


    # ======================================================
    # 7. BIỂU ĐỒ SỐ LƯỢNG BẢN GHI
    # ======================================================

    def plot_record_count(self):

        df = self.quality_report[
            self.quality_report["source"] == "OpenAQ"
        ].copy()

        df["station"] = df["station_name"].map(
            STATION_NAMES
        )

        df["parameter"] = df["variable"].map(
            AIR_LABELS
        )

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        sns.barplot(
            data=df,
            x="parameter",
            y="total_rows",
            hue="station",
            order=list(AIR_LABELS.values()),
            ax=ax
        )

        ax.axhline(
            len(self.expected_hours),
            color="red",
            linestyle="--",
            label="Số mốc giờ lý thuyết"
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.0f",
                padding=3,
                fontsize=9
            )

        ax.set_title(
            "Số lượng bản ghi OpenAQ tại hai trạm"
        )

        ax.set_xlabel("Thông số chất lượng không khí")
        ax.set_ylabel("Số lượng bản ghi")

        ax.set_ylim(
            0,
            len(self.expected_hours) * 1.15
        )

        ax.legend(title="Trạm quan trắc")

        self.save_figure(
            fig,
            "01_record_count.png"
        )


    # ======================================================
    # 8. BIỂU ĐỒ TỶ LỆ DỮ LIỆU THIẾU
    # ======================================================

    def plot_missing_values(self):

        df = self.quality_report[
            self.quality_report["source"] == "OpenAQ"
        ].copy()

        df["station"] = df["station_name"].map(
            STATION_NAMES
        )

        df["parameter"] = df["variable"].map(
            AIR_LABELS
        )

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        sns.barplot(
            data=df,
            x="parameter",
            y="missing_hour_percent",
            hue="station",
            order=list(AIR_LABELS.values()),
            ax=ax
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.2f%%",
                padding=3,
                fontsize=9
            )

        ax.set_title(
            "Tỷ lệ thiếu mốc thời gian của dữ liệu OpenAQ"
        )

        ax.set_xlabel("Thông số")
        ax.set_ylabel("Tỷ lệ thiếu (%)")
        ax.set_ylim(0, 100)

        ax.legend(title="Trạm quan trắc")

        self.save_figure(
            fig,
            "02_missing_values.png"
        )


    # ======================================================
    # 9. HEATMAP DỮ LIỆU THIẾU THEO THỜI GIAN
    # ======================================================

    def plot_missing_heatmap(self):

        for station_name, df in self.air_data.items():

            missing = df.isna().astype(int).T

            missing.index = [
                AIR_LABELS[v]
                for v in missing.index
            ]

            fig, ax = plt.subplots(
                figsize=(16, 5)
            )

            cmap = ListedColormap([
                "#2878B5",
                "#E0E0E0"
            ])

            sns.heatmap(
                missing,
                cmap=cmap,
                vmin=0,
                vmax=1,
                cbar=False,
                xticklabels=False,
                ax=ax
            )

            tick_positions = np.linspace(
                0,
                len(df) - 1,
                8,
                dtype=int
            )

            ax.set_xticks(
                tick_positions + 0.5
            )

            ax.set_xticklabels(
                df.index[tick_positions]
                .tz_convert(TIMEZONE)
                .strftime("%m/%Y"),
                rotation=0
            )

            ax.set_yticklabels(
                missing.index,
                rotation=0
            )

            ax.set_title(
                "Phân bố dữ liệu thiếu theo thời gian - "
                + STATION_NAMES[station_name]
            )

            ax.set_xlabel("Thời gian")
            ax.set_ylabel("Thông số")

            ax.legend(
                handles=[
                    Patch(
                        color="#2878B5",
                        label="Có dữ liệu"
                    ),
                    Patch(
                        color="#E0E0E0",
                        label="Thiếu dữ liệu"
                    )
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2
            )

            self.save_figure(
                fig,
                f"03_missing_heatmap_{station_name}.png"
            )


    # ======================================================
    # 10. BIỂU ĐỒ OUTLIER THEO IQR
    # ======================================================

    def plot_outlier_count(self):

        df = self.quality_report[
            self.quality_report["source"] == "OpenAQ"
        ].copy()

        df["station"] = df["station_name"].map(
            STATION_NAMES
        )

        df["parameter"] = df["variable"].map(
            AIR_LABELS
        )

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        sns.barplot(
            data=df,
            x="parameter",
            y="outliers_iqr",
            hue="station",
            order=list(AIR_LABELS.values()),
            ax=ax
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.0f",
                padding=3,
                fontsize=9
            )

        ax.set_title(
            "Số giá trị được IQR đánh dấu bất thường"
        )

        ax.set_xlabel("Thông số")
        ax.set_ylabel("Số lượng giá trị")

        ax.set_ylim(
            0,
            max(1, df["outliers_iqr"].max() * 1.15)
        )

        ax.legend(title="Trạm quan trắc")

        self.save_figure(
            fig,
            "04_outlier_count.png"
        )


    # ======================================================
    # 11. CHUỖI THỜI GIAN CÁC CHẤT Ô NHIỄM
    # ======================================================

    def plot_air_time_series(self):

        for variable in AIR_VARIABLES:

            fig, ax = plt.subplots(
                figsize=(16, 5)
            )

            for station_name, df in self.air_data.items():

                ax.plot(
                    df.index.tz_convert(TIMEZONE),
                    df[variable],
                    label=STATION_NAMES[station_name],
                    color=STATION_COLORS[station_name],
                    linewidth=0.7,
                    alpha=0.8
                )

            ax.set_title(
                f"Biến động nồng độ "
                f"{AIR_LABELS[variable]} theo thời gian"
            )

            ax.set_xlabel("Thời gian")

            ax.set_ylabel(
                f"{AIR_LABELS[variable]} (µg/m³)"
            )

            ax.xaxis.set_major_locator(
                mdates.MonthLocator(interval=2)
            )

            ax.xaxis.set_major_formatter(
                mdates.DateFormatter(
                    "%m/%Y",
                    tz=TIMEZONE
                )
            )

            ax.legend()

            self.save_figure(
                fig,
                f"05_time_series_{variable}.png"
            )


    # ======================================================
    # 12. HISTOGRAM
    # ======================================================

    def plot_histograms(self):

        for variable in AIR_VARIABLES:

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            for station_name, df in self.air_data.items():

                sns.histplot(
                    data=df[variable].dropna(),
                    bins=50,
                    stat="density",
                    kde=True,
                    color=STATION_COLORS[station_name],
                    label=STATION_NAMES[station_name],
                    alpha=0.4,
                    ax=ax
                )

            ax.set_title(
                f"Phân bố nồng độ {AIR_LABELS[variable]}"
            )

            ax.set_xlabel(
                f"{AIR_LABELS[variable]} (µg/m³)"
            )

            ax.set_ylabel("Mật độ phân bố")

            ax.legend()

            self.save_figure(
                fig,
                f"06_histogram_{variable}.png"
            )


    # ======================================================
    # 13. BOXPLOT
    # ======================================================

    def plot_boxplots(self):

        for variable in AIR_VARIABLES:

            frames = []

            for station_name, df in self.air_data.items():

                temp = pd.DataFrame({
                    "value": df[variable].dropna(),
                    "station": STATION_NAMES[station_name]
                })

                frames.append(temp)

            plot_df = pd.concat(
                frames,
                ignore_index=True
            )

            fig, ax = plt.subplots(
                figsize=(8, 6)
            )

            sns.boxplot(
                data=plot_df,
                x="station",
                y="value",
                hue="station",
                legend=False,
                showfliers=True,
                ax=ax
            )

            ax.set_title(
                f"Boxplot nồng độ {AIR_LABELS[variable]}"
            )

            ax.set_xlabel("Trạm quan trắc")

            ax.set_ylabel(
                f"{AIR_LABELS[variable]} (µg/m³)"
            )

            self.save_figure(
                fig,
                f"07_boxplot_{variable}.png"
            )


    # ======================================================
    # 14. CHUỖI THỜI GIAN DỮ LIỆU THỜI TIẾT
    # ======================================================

    def plot_weather_time_series(self):

        for variable in WEATHER_VARIABLES:

            fig, ax = plt.subplots(
                figsize=(16, 5)
            )

            for station_name, df in self.weather_data.items():

                ax.plot(
                    df.index.tz_convert(TIMEZONE),
                    df[variable],
                    label=STATION_NAMES[station_name],
                    color=STATION_COLORS[station_name],
                    linewidth=0.7,
                    alpha=0.8
                )

            ax.set_title(
                "Biến động " + WEATHER_LABELS[variable]
            )

            ax.set_xlabel("Thời gian")
            ax.set_ylabel(WEATHER_LABELS[variable])

            ax.xaxis.set_major_locator(
                mdates.MonthLocator(interval=2)
            )

            ax.xaxis.set_major_formatter(
                mdates.DateFormatter(
                    "%m/%Y",
                    tz=TIMEZONE
                )
            )

            ax.legend()

            self.save_figure(
                fig,
                f"08_weather_{variable}.png"
            )


    # ======================================================
    # 15. MA TRẬN TƯƠNG QUAN
    # ======================================================

    def plot_correlation_heatmap(self):

        for station_name, df in self.merged_data.items():

            # Pearson sử dụng các cặp giá trị có dữ liệu
            correlation = df.corr(
                method="pearson",
                min_periods=30
            )

            labels = {
                **AIR_LABELS,
                **WEATHER_LABELS
            }

            correlation = correlation.rename(
                index=labels,
                columns=labels
            )

            fig, ax = plt.subplots(
                figsize=(16, 13)
            )

            sns.heatmap(
                correlation,
                annot=True,
                fmt=".2f",
                cmap="RdBu_r",
                center=0,
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=0.5,
                annot_kws={"size": 9},
                ax=ax
            )

            ax.set_title(
                "Ma trận tương quan Pearson - "
                + STATION_NAMES[station_name]
            )

            plt.setp(
                ax.get_xticklabels(),
                rotation=45,
                ha="right"
            )

            plt.setp(
                ax.get_yticklabels(),
                rotation=0
            )

            self.save_figure(
                fig,
                f"09_correlation_{station_name}.png"
            )


    # ======================================================
    # 16. PM2.5 TRUNG BÌNH THEO GIỜ
    # ======================================================

    def plot_hourly_pm25(self):

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        for station_name, df in self.air_data.items():

            local_time = df.index.tz_convert(
                TIMEZONE
            )

            hourly_mean = df["pm25"].groupby(
                local_time.hour
            ).mean()

            ax.plot(
                hourly_mean.index,
                hourly_mean.values,
                marker="o",
                linewidth=2,
                color=STATION_COLORS[station_name],
                label=STATION_NAMES[station_name]
            )

        ax.set_title(
            "Nồng độ PM2.5 trung bình theo giờ trong ngày"
        )

        ax.set_xlabel("Giờ trong ngày")
        ax.set_ylabel("PM2.5 (µg/m³)")

        ax.set_xticks(range(24))

        ax.legend()

        self.save_figure(
            fig,
            "10_hourly_pm25.png"
        )


    # ======================================================
    # 17. PM2.5 TRUNG BÌNH THEO NGÀY TRONG TUẦN
    # ======================================================

    def plot_weekly_pm25(self):

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        weekdays = [
            "Thứ 2",
            "Thứ 3",
            "Thứ 4",
            "Thứ 5",
            "Thứ 6",
            "Thứ 7",
            "Chủ nhật"
        ]

        for station_name, df in self.air_data.items():

            local_time = df.index.tz_convert(
                TIMEZONE
            )

            weekly_mean = df["pm25"].groupby(
                local_time.dayofweek
            ).mean().reindex(range(7))

            ax.plot(
                weekdays,
                weekly_mean.values,
                marker="o",
                linewidth=2,
                color=STATION_COLORS[station_name],
                label=STATION_NAMES[station_name]
            )

        ax.set_title(
            "Nồng độ PM2.5 trung bình theo ngày trong tuần"
        )

        ax.set_xlabel("Ngày trong tuần")
        ax.set_ylabel("PM2.5 (µg/m³)")

        ax.legend()

        self.save_figure(
            fig,
            "11_weekly_pm25.png"
        )


    # ======================================================
    # 18. PM2.5 TRUNG BÌNH THEO THÁNG
    # ======================================================

    def plot_monthly_pm25(self):

        fig, ax = plt.subplots(
            figsize=(14, 6)
        )

        for station_name, df in self.air_data.items():

            series = df["pm25"].copy()

            series.index = series.index.tz_convert(
                TIMEZONE
            )

            monthly_mean = series.resample(
                "MS"
            ).mean()

            ax.plot(
                monthly_mean.index,
                monthly_mean.values,
                marker="o",
                linewidth=2,
                color=STATION_COLORS[station_name],
                label=STATION_NAMES[station_name]
            )

        ax.set_title(
            "Nồng độ PM2.5 trung bình theo từng tháng"
        )

        ax.set_xlabel("Tháng")
        ax.set_ylabel("PM2.5 (µg/m³)")

        ax.xaxis.set_major_locator(
            mdates.MonthLocator(interval=1)
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter(
                "%m/%Y",
                tz=TIMEZONE
            )
        )

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right"
        )

        ax.legend()

        self.save_figure(
            fig,
            "12_monthly_pm25.png"
        )


    # ======================================================
    # 19. MỐI QUAN HỆ GIỮA PM2.5 VÀ THỜI TIẾT
    # ======================================================

    def plot_weather_relationship(self):

        selected_variables = [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "precipitation"
        ]

        for variable in selected_variables:

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            for station_name, df in self.merged_data.items():

                temp = df[
                    ["pm25", variable]
                ].dropna()

                ax.scatter(
                    temp[variable],
                    temp["pm25"],
                    color=STATION_COLORS[station_name],
                    label=STATION_NAMES[station_name],
                    alpha=0.15,
                    s=10
                )

            ax.set_title(
                "Mối quan hệ giữa PM2.5 và "
                + WEATHER_LABELS[variable]
            )

            ax.set_xlabel(
                WEATHER_LABELS[variable]
            )

            ax.set_ylabel("PM2.5 (µg/m³)")

            ax.legend()

            self.save_figure(
                fig,
                f"13_scatter_pm25_{variable}.png"
            )


    # ======================================================
    # 20. CHẠY TOÀN BỘ CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        print("=" * 70)
        print("TRỰC QUAN HÓA DỮ LIỆU TRƯỚC TIỀN XỬ LÝ")
        print("=" * 70)

        self.load_air_data()
        self.load_weather_data()
        self.merge_for_analysis()

        print("\nBẮT ĐẦU VẼ BIỂU ĐỒ\n")

        self.plot_record_count()
        self.plot_missing_values()
        self.plot_missing_heatmap()
        self.plot_outlier_count()

        self.plot_air_time_series()
        self.plot_histograms()
        self.plot_boxplots()

        self.plot_weather_time_series()
        self.plot_correlation_heatmap()

        self.plot_hourly_pm25()
        self.plot_weekly_pm25()
        self.plot_monthly_pm25()

        self.plot_weather_relationship()

        print("\n" + "=" * 70)
        print("HOÀN THÀNH TRỰC QUAN HÓA DỮ LIỆU")
        print("=" * 70)

        print(
            "Tổng số biểu đồ:",
            self.figure_count
        )

        print(
            "Thư mục lưu:",
            self.output_dir
        )


if __name__ == "__main__":

    visualizer = RawDataVisualizer()

    visualizer.run()
