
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
    "pm25", "pm10", "co",
    "no2", "o3", "so2"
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

        valid = coverage.between(0, 100)

        reports.append({
            "station_name": station,
            "variable": variable,
            "total_rows": len(df),
            "missing_coverage": int(
                coverage.isna().sum()
            ),
            "invalid_coverage": int(
                (coverage.notna() & ~valid).sum()
            ),
            "mean_coverage": coverage[valid].mean(),
            "min_coverage": coverage[valid].min(),
            "below_50": int(
                (valid & (coverage < 50)).sum()
            ),
            "below_75": int(
                (valid & (coverage < 75)).sum()
            ),
            "below_90": int(
                (valid & (coverage < 90)).sum()
            ),
            "coverage_100": int(
                (coverage == 100).sum()
            )
        })

report_df = pd.DataFrame(reports)

report_df = report_df.round(2)

output_file = (
    REPORTS_DIR / "coverage_report.csv"
)

report_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("BÁO CÁO ĐỘ BAO PHỦ DỮ LIỆU")
print("=" * 70)

print(report_df.to_string(index=False))

print("\nĐã lưu:", output_file)
