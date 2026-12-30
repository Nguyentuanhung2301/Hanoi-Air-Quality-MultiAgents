
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

from config.settings import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)


# ==========================================================
# 1. CẤU HÌNH
# ==========================================================

SEQUENCE_LENGTH = 24

SPLIT_NAMES = [
    "train",
    "validation",
    "test"
]

SPLIT_DIR = PROCESSED_DATA_DIR / "splits"

DL_DIR = SPLIT_DIR / "deep_learning"

ML_DIR = SPLIT_DIR / "machine_learning"

COMMON_DIR = SPLIT_DIR / "common_evaluation"

DL_DIR.mkdir(parents=True, exist_ok=True)

COMMON_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. CLASS CHUẨN BỊ DỮ LIỆU DEEP LEARNING
# ==========================================================

class PrepareDLData:

    def __init__(self):

        config_file = (
            SPLIT_DIR / "dataset_config.json"
        )

        with open(
            config_file,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        self.features = self.config["dl_features"]

        self.horizons = self.config["forecast_hours"]

        self.x_scaler = StandardScaler()

        self.reports = []

        self.common_reports = []


    # ======================================================
    # 3. ĐỌC DỮ LIỆU
    # ======================================================

    def load_data(self):

        all_data = []

        for split in SPLIT_NAMES:

            df = pd.read_csv(
                SPLIT_DIR / f"{split}.csv"
            )

            df["datetime_to_utc"] = pd.to_datetime(
                df["datetime_to_utc"],
                utc=True,
                errors="raise"
            )

            df["split"] = split

            all_data.append(df)

        df = pd.concat(
            all_data,
            ignore_index=True
        )

        df = df.sort_values([
            "station_name",
            "datetime_to_utc"
        ]).reset_index(drop=True)

        if df.duplicated([
            "station_name",
            "datetime_to_utc"
        ]).any():

            raise ValueError(
                "Dữ liệu bị trùng"
            )

        print("Dữ liệu đầu vào:", df.shape)

        return df


    # ======================================================
    # 4. CHUẨN HÓA ĐẦU VÀO
    # ======================================================

    def fit_input_scaler(self, df):

        train_df = df.loc[
            df["split"] == "train",
            self.features
        ]

        train_df = train_df.replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if train_df.empty:

            raise ValueError(
                "Không có dữ liệu để fit scaler"
            )

        self.x_scaler.fit(train_df)

        joblib.dump(
            self.x_scaler,
            DL_DIR / "x_scaler.pkl"
        )

        print(
            "Số dòng dùng để fit X scaler:",
            len(train_df)
        )


    # ======================================================
    # 5. TẠO CỬA SỔ CHUỖI THỜI GIAN
    # ======================================================

    def create_sequences(self, df, horizon):

        target_column = (
            f"target_pm25_{horizon}h"
        )

        datasets = {

            split: {
                "X": [],
                "y": [],
                "metadata": []
            }

            for split in SPLIT_NAMES
        }

        for station, group in df.groupby(
            "station_name"
        ):

            group = group.sort_values(
                "datetime_to_utc"
            ).reset_index(drop=True)

            time_diff = (
                group["datetime_to_utc"]
                .diff()
                .dropna()
            )

            if not time_diff.eq(
                pd.Timedelta(hours=1)
            ).all():

                raise ValueError(
                    f"Chuỗi không liên tục: {station}"
                )

            values = self.x_scaler.transform(

                group[self.features].replace(
                    [np.inf, -np.inf],
                    np.nan
                )

            )

            targets = group[
                target_column
            ].to_numpy(dtype=float)

            for i in range(
                SEQUENCE_LENGTH - 1,
                len(group)
            ):

                start = (
                    i - SEQUENCE_LENGTH + 1
                )

                window = values[start:i + 1]

                target = targets[i]

                if not np.isfinite(window).all():

                    continue

                if not np.isfinite(target):

                    continue

                split = group.loc[i, "split"]

                origin_time = group.loc[
                    i,
                    "datetime_to_utc"
                ]

                target_time = (
                    origin_time +
                    pd.Timedelta(hours=horizon)
                )

                datasets[split]["X"].append(
                    window
                )

                datasets[split]["y"].append(
                    target
                )

                datasets[split]["metadata"].append({

                    "station_name": station,

                    "datetime_to_utc":
                        origin_time,

                    "target_datetime_utc":
                        target_time,

                    "pm25_persistence":
                        group.loc[i, "pm25"],

                    "actual_pm25": target

                })

        return datasets


    # ======================================================
    # 6. CHUẨN HÓA NHÃN VÀ LƯU DATASET
    # ======================================================

    def save_datasets(self, datasets, horizon):

        horizon_dir = DL_DIR / f"{horizon}h"

        horizon_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        train_y = np.asarray(
            datasets["train"]["y"],
            dtype=np.float32
        ).reshape(-1, 1)

        if len(train_y) == 0:

            raise ValueError(
                f"Không có mẫu Train: {horizon}h"
            )

        y_scaler = StandardScaler()

        y_scaler.fit(train_y)

        joblib.dump(
            y_scaler,
            horizon_dir / "y_scaler.pkl"
        )

        for split in SPLIT_NAMES:

            data = datasets[split]

            X = np.asarray(
                data["X"],
                dtype=np.float32
            ).reshape(
                -1,
                SEQUENCE_LENGTH,
                len(self.features)
            )

            y_original = np.asarray(
                data["y"],
                dtype=np.float32
            ).reshape(-1, 1)

            if len(y_original) == 0:

                raise ValueError(
                    f"Không có mẫu {split}: {horizon}h"
                )

            y = y_scaler.transform(
                y_original
            ).astype(np.float32)

            metadata = pd.DataFrame(
                data["metadata"]
            )

            metadata.insert(
                0,
                "sample_index",
                np.arange(len(metadata))
            )

            np.savez_compressed(

                horizon_dir / f"{split}.npz",

                X=X,

                y=y,

                y_original=y_original

            )

            metadata.to_csv(

                horizon_dir /
                f"{split}_metadata.csv",

                index=False,

                encoding="utf-8-sig"

            )

            print(
                f"{horizon}h | {split:10s} | "
                f"X: {X.shape} | y: {y.shape}"
            )

            for station, group in metadata.groupby(
                "station_name"
            ):

                self.reports.append({

                    "forecast_hours": horizon,

                    "split": split,

                    "station_name": station,

                    "valid_samples": len(group),

                    "sequence_length":
                        SEQUENCE_LENGTH,

                    "num_features":
                        len(self.features)

                })


    # ======================================================
    # 7. TẠO TẬP ĐÁNH GIÁ CHUNG ML VÀ DL
    # ======================================================

    def create_common_evaluation(self, horizon):

        output_dir = COMMON_DIR / f"{horizon}h"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        keys = [

            "station_name",

            "datetime_to_utc",

            "target_datetime_utc"

        ]

        target_column = (
            f"target_pm25_{horizon}h"
        )

        for split in ["validation", "test"]:

            ml_df = pd.read_csv(

                ML_DIR /
                f"{horizon}h" /
                f"{split}.csv"

            )

            dl_df = pd.read_csv(

                DL_DIR /
                f"{horizon}h" /
                f"{split}_metadata.csv"

            )

            ml_df["ml_sample_index"] = (
                np.arange(len(ml_df))
            )

            dl_df = dl_df.rename(columns={

                "sample_index": "dl_sample_index"

            })

            for column in keys[1:]:

                ml_df[column] = pd.to_datetime(
                    ml_df[column],
                    utc=True
                )

                dl_df[column] = pd.to_datetime(
                    dl_df[column],
                    utc=True
                )

            common = ml_df[

                keys + [
                    "ml_sample_index",
                    target_column,
                    "pm25"
                ]

            ].merge(

                dl_df[

                    keys + [
                        "dl_sample_index",
                        "actual_pm25",
                        "pm25_persistence"
                    ]

                ],

                on=keys,

                how="inner",

                validate="one_to_one"

            )

            if common.empty:

                raise ValueError(
                    f"Không có mẫu chung: "
                    f"{horizon}h - {split}"
                )

            if not np.allclose(

                common[target_column],

                common["actual_pm25"]

            ):

                raise ValueError(
                    "Nhãn ML và DL không khớp"
                )

            if not np.allclose(

                common["pm25"],

                common["pm25_persistence"]

            ):

                raise ValueError(
                    "PM2.5 Persistence không khớp"
                )

            common = common.sort_values(
                keys
            ).reset_index(drop=True)

            common.to_csv(

                output_dir / f"{split}.csv",

                index=False,

                encoding="utf-8-sig"

            )

            self.common_reports.append({

                "forecast_hours": horizon,

                "split": split,

                "ml_samples": len(ml_df),

                "dl_samples": len(dl_df),

                "common_samples": len(common)

            })


    # ======================================================
    # 8. LƯU BÁO CÁO
    # ======================================================

    def save_reports(self):

        report_df = pd.DataFrame(
            self.reports
        )

        report_df.to_csv(

            REPORTS_DIR /
            "dl_samples_report.csv",

            index=False,

            encoding="utf-8-sig"

        )

        summary = report_df.pivot_table(

            index="forecast_hours",

            columns="split",

            values="valid_samples",

            aggfunc="sum"

        ).reindex(columns=SPLIT_NAMES)

        print("\nTỔNG HỢP MẪU DEEP LEARNING")

        print(summary.to_string())

        common_df = pd.DataFrame(
            self.common_reports
        )

        common_df.to_csv(

            REPORTS_DIR /
            "common_evaluation_report.csv",

            index=False,

            encoding="utf-8-sig"

        )

        print("\nTẬP ĐÁNH GIÁ CHUNG ML VÀ DL")

        print(common_df.to_string(index=False))

        config = {

            "sequence_length": SEQUENCE_LENGTH,

            "num_features": len(self.features),

            "features": self.features,

            "forecast_hours": self.horizons,

            "scaler": "StandardScaler"

        }

        with open(

            DL_DIR / "dl_config.json",

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(
                config,
                file,
                indent=4,
                ensure_ascii=False
            )


    # ======================================================
    # 9. CHẠY CHƯƠNG TRÌNH
    # ======================================================

    def run(self):

        print("=" * 70)

        print("PREPARE DEEP LEARNING DATA")

        print("=" * 70)

        df = self.load_data()

        self.fit_input_scaler(df)

        for horizon in self.horizons:

            print("\nDỰ BÁO:", horizon, "GIỜ")

            datasets = self.create_sequences(
                df,
                horizon
            )

            self.save_datasets(
                datasets,
                horizon
            )

            self.create_common_evaluation(
                horizon
            )

        self.save_reports()

        print("\n" + "=" * 70)

        print(
            "HOÀN THÀNH CHUẨN BỊ DỮ LIỆU "
            "DEEP LEARNING"
        )

        print("=" * 70)

        print(
            "Sequence Length:",
            SEQUENCE_LENGTH
        )

        print(
            "Số đặc trưng:",
            len(self.features)
        )

        print("Thư mục lưu:", DL_DIR)

        print(
            "Tập đánh giá chung:",
            COMMON_DIR
        )


if __name__ == "__main__":

    prepare = PrepareDLData()

    prepare.run()
