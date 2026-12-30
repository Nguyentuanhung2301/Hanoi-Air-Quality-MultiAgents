
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from config.settings import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    AFTER_PREPROCESSING_DIR,
    TIMEZONE
)

from visualization.visualize_raw_data import (
    RawDataVisualizer,
    AIR_VARIABLES,
    AIR_LABELS,
    WEATHER_VARIABLES,
    WEATHER_LABELS,
    STATION_NAMES
)


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

SHOW_FIGURES = False
DPI = 300

FILL_VARIABLES = [
    "pm25",
    "pm10",
    "o3",
    "so2"
]

BEFORE_COLOR = "#2878B5"
AFTER_COLOR = "#2A9D8F"
MISSING_COLOR = "#E0E0E0"
FILLED_COLOR = "#E9A23B"


# ==========================================================
# 2. CLASS TRỰC QUAN HÓA SAU TIỀN XỬ LÝ
# ==========================================================

class ProcessedDataVisualizer:

    def __init__(self):

        self.raw_visualizer = RawDataVisualizer()

        self.raw_data = {}
        self.processed_data = {}

        self.report = pd.read_csv(
            REPORTS_DIR / "preprocessing_report.csv"
        )

        self.output_dir = AFTER_PREPROCESSING_DIR

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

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

        print("Đã lưu:", filename)

        if SHOW_FIGURES:
            plt.show()

        plt.close(fig)


    # ======================================================
    # 4. ĐỌC DỮ LIỆU TRƯỚC VÀ SAU XỬ LÝ
    # ======================================================

    def load_data(self):

        print("\nĐang đọc dữ liệu trước xử lý...")

        self.raw_visualizer.load_air_data()
        self.raw_visualizer.load_weather_data()
        self.raw_visualizer.merge_for_analysis()

        self.raw_data = (
            self.raw_visualizer.merged_data
        )

        print("\nĐang đọc dữ liệu sau xử lý...")

        for station in self.raw_data:

            file_path = (
                PROCESSED_DATA_DIR /
                f"{station}_processed.csv"
            )

            df = pd.read_csv(file_path)

            df["datetime_utc"] = pd.to_datetime(
                df["datetime_utc"],
                utc=True,
                errors="raise"
            )

            df = df.set_index(
                "datetime_utc"
            ).sort_index()

            if df.index.duplicated().any():

                raise ValueError(
                    f"Trùng thời gian: {station}"
                )

            if not df.index.equals(
                self.raw_data[station].index
            ):

                raise ValueError(
                    f"Không khớp thời gian: {station}"
                )

            self.processed_data[station] = df

            print(station, ":", df.shape)


    # ======================================================
    # 5. SO SÁNH TỶ LỆ DỮ LIỆU THIẾU
    # ======================================================

    def plot_missing_comparison(self):

        for station in self.raw_data:

            df = self.report[
                (self.report["station_name"] == station) &
                (self.report["variable"].isin(AIR_VARIABLES))
            ].copy()

            df = df.set_index(
                "variable"
            ).reindex(AIR_VARIABLES)

            x = np.arange(len(df))
            width = 0.35

            fig, ax = plt.subplots(
                figsize=(12, 6)
            )

            bars_before = ax.bar(
                x - width / 2,
                df["missing_percent_before"],
                width,
                color=BEFORE_COLOR,
                label="Trước tiền xử lý"
            )

            bars_after = ax.bar(
                x + width / 2,
                df["missing_percent_after"],
                width,
                color=AFTER_COLOR,
                label="Sau tiền xử lý"
            )

            ax.bar_label(
                bars_before,
                fmt="%.2f%%",
                padding=3,
                fontsize=9
            )

            ax.bar_label(
                bars_after,
                fmt="%.2f%%",
                padding=3,
                fontsize=9
            )

            ax.set_xticks(x)

            ax.set_xticklabels([
                AIR_LABELS[v]
                for v in AIR_VARIABLES
            ])

            ax.set_ylim(0, 100)

            ax.set_title(
                "So sánh tỷ lệ dữ liệu thiếu - "
                + STATION_NAMES[station]
            )

            ax.set_xlabel("Thông số")
            ax.set_ylabel("Tỷ lệ thiếu (%)")

            ax.legend()

            self.save_figure(
                fig,
                f"01_missing_comparison_{station}.png"
            )


    # ======================================================
    # 6. SỐ LƯỢNG GIÁ TRỊ ĐƯỢC ĐIỀN
    # ======================================================

    def plot_filled_values(self):

        df = self.report[
            self.report["variable"].isin(
                FILL_VARIABLES
            )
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
            y="filled_values",
            hue="station",
            order=[
                AIR_LABELS[v]
                for v in FILL_VARIABLES
            ],
            palette=[
                BEFORE_COLOR,
                AFTER_COLOR
            ],
            ax=ax
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.0f",
                padding=3
            )

        ax.set_title(
            "Số lượng giá trị được điền bằng Forward Fill"
        )

        ax.set_xlabel("Thông số")
        ax.set_ylabel("Số lượng giá trị được điền")

        ax.set_ylim(
            0,
            max(1, df["filled_values"].max() * 1.15)
        )

        ax.legend(title="Trạm quan trắc")

        self.save_figure(
            fig,
            "02_filled_values.png"
        )


    # ======================================================
    # 7. SO SÁNH MISSING VALUES HEATMAP
    # ======================================================

    def plot_missing_heatmap(self):

        for station in self.raw_data:

            before = self.raw_data[station][
                AIR_VARIABLES
            ]

            after = self.processed_data[station][
                AIR_VARIABLES
            ]

            fig, axes = plt.subplots(
                2,
                1,
                figsize=(16, 8)
            )

            cmap = ListedColormap([
                BEFORE_COLOR,
                MISSING_COLOR
            ])

            for ax, df, title in zip(
                axes,
                [before, after],
                ["Trước tiền xử lý", "Sau tiền xử lý"]
            ):

                missing = df.isna().astype(int).T

                missing.index = [
                    AIR_LABELS[v]
                    for v in missing.index
                ]

                sns.heatmap(
                    missing,
                    cmap=cmap,
                    vmin=0,
                    vmax=1,
                    cbar=False,
                    xticklabels=False,
                    ax=ax
                )

                positions = np.linspace(
                    0,
                    len(df) - 1,
                    8,
                    dtype=int
                )

                ax.set_xticks(
                    positions + 0.5
                )

                ax.set_xticklabels(
                    df.index[positions]
                    .tz_convert(TIMEZONE)
                    .strftime("%m/%Y"),
                    rotation=0
                )

                ax.set_yticklabels(
                    missing.index,
                    rotation=0
                )

                ax.set_title(title)
                ax.set_ylabel("Thông số")

            axes[1].set_xlabel("Thời gian")

            fig.suptitle(
                "So sánh dữ liệu thiếu theo thời gian - "
                + STATION_NAMES[station]
            )

            axes[1].legend(
                handles=[
                    Patch(
                        color=BEFORE_COLOR,
                        label="Có dữ liệu"
                    ),
                    Patch(
                        color=MISSING_COLOR,
                        label="Thiếu dữ liệu"
                    )
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, -0.25),
                ncol=2
            )

            self.save_figure(
                fig,
                f"03_missing_heatmap_{station}.png"
            )


    # ======================================================
    # 8. SO SÁNH CHUỖI THỜI GIAN
    # ======================================================

    def plot_time_series_comparison(self):

        for station in self.raw_data:

            before = self.raw_data[station]
            after = self.processed_data[station]

            time = before.index.tz_convert(
                TIMEZONE
            )

            for variable in FILL_VARIABLES:

                fig, axes = plt.subplots(
                    2,
                    1,
                    figsize=(16, 8),
                    sharex=True,
                    sharey=True
                )

                axes[0].plot(
                    time,
                    before[variable],
                    color=BEFORE_COLOR,
                    linewidth=0.7
                )

                axes[0].set_title(
                    "Trước tiền xử lý"
                )

                axes[1].plot(
                    time,
                    after[variable],
                    color=AFTER_COLOR,
                    linewidth=0.7
                )

                axes[1].set_title(
                    "Sau tiền xử lý"
                )

                filled_mask = (
                    before[variable].isna() &
                    after[variable].notna()
                )

                axes[1].scatter(
                    time[filled_mask],
                    after.loc[filled_mask, variable],
                    color=FILLED_COLOR,
                    s=8,
                    alpha=0.7,
                    label="Giá trị được điền"
                )

                for ax in axes:

                    ax.set_ylabel(
                        f"{AIR_LABELS[variable]} (µg/m³)"
                    )

                axes[1].legend()

                axes[1].xaxis.set_major_locator(
                    mdates.MonthLocator(
                        interval=2,
                        tz=TIMEZONE
                    )
                )

                axes[1].xaxis.set_major_formatter(
                    mdates.DateFormatter(
                        "%m/%Y",
                        tz=TIMEZONE
                    )
                )

                axes[1].set_xlabel("Thời gian")

                fig.suptitle(
                    f"So sánh chuỗi thời gian "
                    f"{AIR_LABELS[variable]} - "
                    f"{STATION_NAMES[station]}"
                )

                self.save_figure(
                    fig,
                    f"04_time_series_{station}_{variable}.png"
                )


    # ======================================================
    # 9. SO SÁNH HISTOGRAM
    # ======================================================

    def plot_histogram_comparison(self):

        for station in self.raw_data:

            for variable in FILL_VARIABLES:

                before = self.raw_data[
                    station
                ][variable].dropna()

                after = self.processed_data[
                    station
                ][variable].dropna()

                # Dùng chung các khoảng Histogram
                bins = np.histogram_bin_edges(
                    pd.concat([before, after]),
                    bins=50
                )

                fig, ax = plt.subplots(
                    figsize=(11, 6)
                )

                sns.histplot(
                    before,
                    bins=bins,
                    stat="density",
                    color=BEFORE_COLOR,
                    alpha=0.4,
                    label="Trước xử lý",
                    ax=ax
                )

                sns.histplot(
                    after,
                    bins=bins,
                    stat="density",
                    color=AFTER_COLOR,
                    alpha=0.4,
                    label="Sau xử lý",
                    ax=ax
                )

                ax.set_title(
                    f"So sánh phân bố "
                    f"{AIR_LABELS[variable]} - "
                    f"{STATION_NAMES[station]}"
                )

                ax.set_xlabel(
                    f"{AIR_LABELS[variable]} (µg/m³)"
                )

                ax.set_ylabel("Mật độ phân bố")

                ax.legend()

                self.save_figure(
                    fig,
                    f"05_histogram_{station}_{variable}.png"
                )


    # ======================================================
    # 10. SO SÁNH BOXPLOT
    # ======================================================

    def plot_boxplot_comparison(self):

        for station in self.raw_data:

            for variable in FILL_VARIABLES:

                before = self.raw_data[
                    station
                ][variable].dropna()

                after = self.processed_data[
                    station
                ][variable].dropna()

                plot_df = pd.concat([

                    pd.DataFrame({
                        "value": before.values,
                        "stage": "Trước xử lý"
                    }),

                    pd.DataFrame({
                        "value": after.values,
                        "stage": "Sau xử lý"
                    })

                ], ignore_index=True)

                fig, ax = plt.subplots(
                    figsize=(8, 6)
                )

                sns.boxplot(
                    data=plot_df,
                    x="stage",
                    y="value",
                    hue="stage",
                    palette=[
                        BEFORE_COLOR,
                        AFTER_COLOR
                    ],
                    legend=False,
                    showfliers=True,
                    ax=ax
                )

                ax.set_title(
                    f"So sánh Boxplot "
                    f"{AIR_LABELS[variable]} - "
                    f"{STATION_NAMES[station]}"
                )

                ax.set_xlabel("Giai đoạn")

                ax.set_ylabel(
                    f"{AIR_LABELS[variable]} (µg/m³)"
                )

                self.save_figure(
                    fig,
                    f"06_boxplot_{station}_{variable}.png"
                )


    # ======================================================
    # 11. SO SÁNH MA TRẬN TƯƠNG QUAN
    # ======================================================

    def plot_correlation_comparison(self):

        variables = (
            AIR_VARIABLES +
            WEATHER_VARIABLES
        )

        labels = {
            **AIR_LABELS,
            **WEATHER_LABELS
        }

        for station in self.raw_data:

            before = self.raw_data[
                station
            ][variables]

            after = self.processed_data[
                station
            ][variables]

            corr_before = before.corr(
                method="pearson",
                min_periods=30
            )

            corr_after = after.corr(
                method="pearson",
                min_periods=30
            )

            corr_before = corr_before.rename(
                index=labels,
                columns=labels
            )

            corr_after = corr_after.rename(
                index=labels,
                columns=labels
            )

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(25, 12)
            )

            for ax, corr, title in zip(
                axes,
                [corr_before, corr_after],
                ["Trước xử lý", "Sau xử lý"]
            ):

                sns.heatmap(
                    corr,
                    annot=True,
                    fmt=".2f",
                    cmap="RdBu_r",
                    vmin=-1,
                    vmax=1,
                    center=0,
                    square=True,
                    linewidths=0.5,
                    annot_kws={"size": 8},
                    ax=ax
                )

                ax.set_title(title)

                plt.setp(
                    ax.get_xticklabels(),
                    rotation=45,
                    ha="right"
                )

                plt.setp(
                    ax.get_yticklabels(),
                    rotation=0
                )

            fig.suptitle(
                "So sánh ma trận tương quan Pearson - "
                + STATION_NAMES[station]
            )

            self.save_figure(
                fig,
                f"07_correlation_{station}.png"
            )


    # ======================================================
    # 12. PM2.5 QUAN TRẮC VÀ ĐƯỢC ĐIỀN
    # ======================================================

    def plot_observed_filled_pm25(self):

        for station, df in self.processed_data.items():

            observed = int(
                df["pm25_observed"].notna().sum()
            )

            filled = int((
                df["pm25_observed"].isna() &
                df["pm25"].notna()
            ).sum())

            missing = int(
                df["pm25"].isna().sum()
            )

            values = [
                observed,
                filled,
                missing
            ]

            labels = [
                "Quan trắc thực tế",
                "Được Forward Fill",
                "Còn thiếu"
            ]

            fig, ax = plt.subplots(
                figsize=(9, 7)
            )

            ax.pie(
                values,
                labels=labels,
                colors=[
                    BEFORE_COLOR,
                    AFTER_COLOR,
                    MISSING_COLOR
                ],
                autopct="%1.2f%%",
                startangle=90,
                wedgeprops={
                    "width": 0.4,
                    "edgecolor": "white"
                }
            )

            ax.text(
                0,
                0,
                f"{len(df):,}\nmốc giờ",
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold"
            )

            ax.set_title(
                "Trạng thái dữ liệu PM2.5 - "
                + STATION_NAMES[station]
            )

            self.save_figure(
                fig,
                f"08_pm25_status_{station}.png"
            )


    # ======================================================
    # 13. CHẠY TOÀN BỘ CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        print("=" * 70)

        print(
            "TRỰC QUAN HÓA DỮ LIỆU SAU TIỀN XỬ LÝ"
        )

        print("=" * 70)

        self.load_data()

        print("\nBẮT ĐẦU VẼ BIỂU ĐỒ\n")

        self.plot_missing_comparison()

        self.plot_filled_values()

        self.plot_missing_heatmap()

        self.plot_time_series_comparison()

        self.plot_histogram_comparison()

        self.plot_boxplot_comparison()

        self.plot_correlation_comparison()

        self.plot_observed_filled_pm25()

        print("\n" + "=" * 70)

        print(
            "HOÀN THÀNH TRỰC QUAN HÓA SAU TIỀN XỬ LÝ"
        )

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

    visualizer = ProcessedDataVisualizer()

    visualizer.run()
