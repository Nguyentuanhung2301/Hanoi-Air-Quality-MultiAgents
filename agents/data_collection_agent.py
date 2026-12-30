
import requests
import pandas as pd
from pathlib import Path


class DataCollectionAgent:

    def __init__(self):
        self.latitude = 21.0285
        self.longitude = 105.8542

        self.raw_dir = Path("data/raw")
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def collect_weather(self, start_date, end_date):

        url = "https://archive-api.open-meteo.com/v1/archive"

        params = {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "start_date": start_date,
            "end_date": end_date,

            "hourly": ",".join([
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "precipitation",
                "surface_pressure",
                "cloud_cover",
                "wind_speed_10m",
                "wind_direction_10m",
                "wind_gusts_10m"
            ]),

            "timezone": "Asia/Ho_Chi_Minh",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh"
        }

        response = requests.get(
            url,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        result = response.json()

        df = pd.DataFrame(result["hourly"])

        df["datetime"] = pd.to_datetime(
            df["time"]
        )

        df.drop(columns=["time"], inplace=True)

        output = self.raw_dir / "openmeteo"

        output.mkdir(parents=True, exist_ok=True)

        file_path = output / (
            f"weather_{start_date}_{end_date}.csv"
        )

        df.to_csv(
            file_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("Đã tải dữ liệu thời tiết:", file_path)

        return df
