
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

url = "https://api.openaq.org/v3/locations"

headers = {
    "X-API-Key": API_KEY
}

# Tìm kiếm các trạm trong bán kính 25 km
# tính từ khu vực trung tâm Hà Nội
params = {
    "coordinates": "21.0285,105.8542",
    "radius": 25000,
    "limit": 1000
}

response = requests.get(
    url,
    headers=headers,
    params=params,
    timeout=60
)

print("HTTP Status:", response.status_code)

response.raise_for_status()

locations = response.json().get("results", [])

records = []

for location in locations:

    coordinates = location.get("coordinates") or {}

    sensors = location.get("sensors") or []

    record = {
        "location_id": location.get("id"),
        "station_name": location.get("name"),
        "latitude": coordinates.get("latitude"),
        "longitude": coordinates.get("longitude"),
        "datetime_first": location.get("datetimeFirst"),
        "datetime_last": location.get("datetimeLast"),
        "parameters": ", ".join(
            sensor["parameter"]["name"]
            for sensor in sensors
        )
    }

    records.append(record)

df = pd.DataFrame(records)

print("\nDANH SÁCH TRẠM QUAN TRẮC")
print(df.to_string(index=False))

print("\nTổng số trạm:", len(df))

# Lưu danh sách trạm vào file CSV
output_dir = ROOT_DIR / "data" / "raw" / "openaq"

output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "hanoi_stations.csv"

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu dữ liệu tại:", output_file)
