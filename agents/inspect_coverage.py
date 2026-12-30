
import pandas as pd

from config.settings import (
    OPENAQ_DATA_DIR,
    REPORTS_DIR
)

STATIONS = [
    "giai_phong",
    "nhan_chinh"
]

VARIABLES = [
    "pm25",
    "pm10",
    "co",
    "no2",
    "o3",
    "so2"
]

reports = []

for station in STATIONS:

    for variable in VARIABLES:

        file_path = (
            OPENAQ_DATA_DIR /
            f"{station}_{variable}.csv"
        )

        df = pd.read_csv(file_path)

        coverage = pd.to_numeric(
            df["coverage_percent"],
            errors="coerce"
        )

        print("\n" + "=" * 70)

        print(
            "TRẠM:", station,
            "| THÔNG SỐ:", variable
        )

        print("=" * 70)

        print("\nThống kê Coverage:")

        print(coverage.describe())

        print("\n10 giá trị Coverage phổ biến nhất:")

        print(
            coverage.value_counts()
            .head(10)
            .to_string()
        )

        print("\nSố giá trị âm:")

        print((coverage < 0).sum())

        print("\nSố giá trị lớn hơn 100:")

        print((coverage > 100).sum())

        # Các bản ghi Coverage bất thường
        invalid = df.loc[
            (coverage < 0) |
            (coverage > 100),
            [
                "datetime_local",
                "value",
                "coverage_percent"
            ]
        ]

        print("\n5 bản ghi bất thường đầu tiên:")

        print(
            invalid.head(5)
            .to_string(index=False)
        )

        reports.append({

            "station_name": station,

            "variable": variable,

            "total_rows": len(df),

            "coverage_min": coverage.min(),

            "coverage_max": coverage.max(),

            "coverage_mean": coverage.mean(),

            "coverage_median": coverage.median(),

            "below_zero": int(
                (coverage < 0).sum()
            ),

            "equal_100": int(
                (coverage == 100).sum()
            ),

            "above_100": int(
                (coverage > 100).sum()
            ),

            "unique_values": coverage.nunique()

        })


report_df = pd.DataFrame(reports)

output_file = (
    REPORTS_DIR /
    "coverage_detail_report.csv"
)

report_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)

print("TỔNG HỢP KIỂM TRA COVERAGE")

print("=" * 70)

print(
    report_df.round(2)
    .to_string(index=False)
)

print("\nĐã lưu:", output_file)
