
import os
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Xác định thư mục gốc dự án
ROOT_DIR = Path(__file__).resolve().parent.parent

# Đọc API Key
load_dotenv(ROOT_DIR / ".env")

API_KEY = os.getenv("OPENAQ_API_KEY")

if not API_KEY:
    raise ValueError("Không tìm thấy OPENAQ_API_KEY")

BASE_URL = "https://api.openaq.org/v3"

HEADERS = {
    "X-API-Key": API_KEY
}

# Danh sách hai trạm quan trắc
STATIONS = {
    4946813: "giai_phong",
    4946812: "nhan_chinh"
}

records = []

for location_id, station_name in STATIONS.items():

    url = f"{BASE_URL}/locations/{location_id}/sensors"

    response = requests.get(
        url,
        headers=HEADERS,
        params={"limit": 1000},
        timeout=60
    )

    print("\nTrạm:", station_name)
    print("Location ID:", location_id)
    print("HTTP Status:", response.status_code)

    response.raise_for_status()

    sensors = response.json().get("results", [])

    for sensor in sensors:

        parameter = sensor.get("parameter") or {}
        first = sensor.get("datetimeFirst") or {}
        last = sensor.get("datetimeLast") or {}

        record = {
            "station_name": station_name,
            "location_id": location_id,
            "sensor_id": sensor.get("id"),
            "sensor_name": sensor.get("name"),
            "parameter": parameter.get("name"),
            "unit": parameter.get("units"),
            "datetime_first": first.get("local"),
            "datetime_last": last.get("local")
        }

        records.append(record)

# Chuyển dữ liệu thành DataFrame
df = pd.DataFrame(records)

print("\n========== DANH SÁCH SENSOR ==========")
print(df.to_string(index=False))

print("\nTổng số sensor:", len(df))

# Lưu kết quả
output_dir = ROOT_DIR / "data" / "raw" / "openaq"

output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "station_sensors.csv"

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu dữ liệu tại:", output_file)
