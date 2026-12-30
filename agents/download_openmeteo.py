
import json
import requests
import pandas as pd

from config.settings import (
    OPENMETEO_BASE_URL,
    OPENMETEO_DATA_DIR,
    STATIONS_FILE,
    START_DATE,
    END_DATE,
    TIMEZONE
)


# Danh sách các thông số thời tiết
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


# Đọc thông tin các trạm
def load_stations():

    with open(STATIONS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["stations"]


# Thu thập dữ liệu thời tiết tại một trạm
def download_weather(station):

    print("\n" + "=" * 60)
    print("Trạm:", station["display_name"])
    print("Latitude:", station["latitude"])
    print("Longitude:", station["longitude"])

    params = {
        "latitude": station["latitude"],
        "longitude": station["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm"
    }

    # Gửi yêu cầu đến Open-Meteo
    response = requests.get(
        OPENMETEO_BASE_URL,
        params=params,
        timeout=120
    )

    print("HTTP Status:", response.status_code)

    if response.status_code != 200:
        print("Nội dung lỗi:", response.text)

    response.raise_for_status()

    data = response.json()

    # Lấy dữ liệu thời tiết theo giờ
    hourly_data = data.get("hourly")

    if not hourly_data:
        raise ValueError("Không tìm thấy dữ liệu hourly")

    # Chuyển dữ liệu thành DataFrame
    df = pd.DataFrame(hourly_data)

    # Đổi tên cột thời gian
    df = df.rename(
        columns={"time": "datetime_local"}
    )

    # Chuẩn hóa thời gian Việt Nam
    df["datetime_local"] = (
        pd.to_datetime(df["datetime_local"])
        .dt.tz_localize(TIMEZONE)
    )

    # Tạo cột thời gian UTC
    df["datetime_utc"] = (
        df["datetime_local"]
        .dt.tz_convert("UTC")
    )

    # Bổ sung thông tin trạm
    df["station_name"] = station["name"]
    df["location_id"] = station["location_id"]
    df["latitude"] = station["latitude"]
    df["longitude"] = station["longitude"]

    # Tọa độ lưới thời tiết do API trả về
    df["weather_latitude"] = data.get("latitude")
    df["weather_longitude"] = data.get("longitude")

    # Sắp xếp các cột
    columns = [
        "station_name",
        "location_id",
        "latitude",
        "longitude",
        "weather_latitude",
        "weather_longitude",
        "datetime_utc",
        "datetime_local"
    ] + WEATHER_VARIABLES

    df = df[columns]

    # Sắp xếp theo thời gian
    df = df.sort_values("datetime_utc")

    # Đường dẫn lưu file CSV
    output_file = (
        OPENMETEO_DATA_DIR /
        f"{station['name']}_weather.csv"
    )

    # Lưu dữ liệu
    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("Số dòng dữ liệu:", len(df))
    print("Số cột dữ liệu:", len(df.columns))

    print("\n5 dòng dữ liệu đầu tiên:")
    print(df.head())

    print("\nSố giá trị thiếu:")
    print(df[WEATHER_VARIABLES].isna().sum())

    print("\nĐã lưu dữ liệu tại:", output_file)

    return len(df)


# Chương trình chính
def main():

    stations = load_stations()

    total_records = 0

    for station in stations:

        count = download_weather(station)

        total_records += count

    print("\n" + "=" * 60)
    print("HOÀN THÀNH THU THẬP DỮ LIỆU OPEN-METEO")
    print("Tổng số bản ghi:", total_records)


if __name__ == "__main__":
    main()
