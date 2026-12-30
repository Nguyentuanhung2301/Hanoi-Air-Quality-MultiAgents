
import json
import time
import requests
import pandas as pd

from config.settings import (
    OPENAQ_API_KEY,
    OPENAQ_BASE_URL,
    OPENAQ_DATA_DIR,
    STATIONS_FILE,
    START_DATE,
    END_DATE,
    TIMEZONE
)

if not OPENAQ_API_KEY:
    raise ValueError("Không tìm thấy OPENAQ_API_KEY")

HEADERS = {
    "X-API-Key": OPENAQ_API_KEY
}


# Đọc danh sách trạm từ file stations.json
def load_stations():

    with open(STATIONS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["stations"]


# Gửi yêu cầu API, thử lại nếu gặp lỗi tạm thời
def request_data(url, params):

    for attempt in range(5):

        try:

            response = requests.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=60
            )

        except (requests.Timeout, requests.ConnectionError):

            if attempt == 4:
                raise

            time.sleep(5 * (attempt + 1))
            continue

        if response.status_code == 429:

            wait_time = 30 * (attempt + 1)

            print(f"Vượt giới hạn API. Chờ {wait_time} giây...")

            time.sleep(wait_time)
            continue

        if response.status_code in [500, 502, 503, 504]:

            time.sleep(5 * (attempt + 1))
            continue

        response.raise_for_status()

        return response.json()

    raise RuntimeError("Không thể lấy dữ liệu sau 5 lần thử")


# Tải dữ liệu của một cảm biến
def download_sensor(station, parameter, sensor_id):

    url = f"{OPENAQ_BASE_URL}/sensors/{sensor_id}/hours"

    records = []

    start = pd.Timestamp(START_DATE, tz=TIMEZONE)

    # Bao gồm toàn bộ ngày END_DATE
    end = pd.Timestamp(END_DATE, tz=TIMEZONE) + pd.Timedelta(days=1)

    current = start

    print("\n" + "=" * 60)
    print("Trạm:", station["name"])
    print("Thông số:", parameter)
    print("Sensor ID:", sensor_id)

    # Thu thập dữ liệu theo từng tháng
    while current < end:

        next_date = min(
            current + pd.offsets.MonthBegin(1),
            end
        )

        page = 1
        monthly_count = 0

        while True:

            params = {
                "datetime_from": current.isoformat(),
                "datetime_to": next_date.isoformat(),
                "limit": 1000,
                "page": page
            }

            data = request_data(url, params)

            results = data.get("results", [])

            for item in results:

                period = item.get("period") or {}

                datetime_from = period.get("datetimeFrom") or {}
                datetime_to = period.get("datetimeTo") or {}

                parameter_info = item.get("parameter") or {}
                coverage = item.get("coverage") or {}

                record = {
                    "station_name": station["name"],
                    "location_id": station["location_id"],
                    "sensor_id": sensor_id,
                    "latitude": station["latitude"],
                    "longitude": station["longitude"],
                    "parameter": parameter,
                    "unit": parameter_info.get("units"),
                    "datetime_utc": datetime_from.get("utc"),
                    "datetime_local": datetime_from.get("local"),
                    "datetime_to_utc": datetime_to.get("utc"),
                    "datetime_to_local": datetime_to.get("local"),
                    "value": item.get("value"),
                    "coverage_percent": coverage.get("percentCoverage")
                }

                records.append(record)

            monthly_count += len(results)

            if len(results) < 1000:
                break

            page += 1
            time.sleep(1)

        print(
            f"{current.date()} -> {next_date.date()}: "
            f"{monthly_count} bản ghi"
        )

        current = next_date

        time.sleep(1)

    columns = [
        "station_name",
        "location_id",
        "sensor_id",
        "latitude",
        "longitude",
        "parameter",
        "unit",
        "datetime_utc",
        "datetime_local",
        "datetime_to_utc",
        "datetime_to_local",
        "value",
        "coverage_percent"
    ]

    df = pd.DataFrame(records, columns=columns)

    # Loại bản ghi nằm ngoài khoảng yêu cầu
    if not df.empty:

        timestamps = pd.to_datetime(
            df["datetime_utc"],
            utc=True,
            errors="raise"
        )

        df = df[
            (timestamps >= start.tz_convert("UTC")) &
            (timestamps < end.tz_convert("UTC"))
        ]

    # Loại bản ghi trùng hoàn toàn do phân trang
    df = df.drop_duplicates()

    df = df.sort_values("datetime_utc")

    # Lưu file CSV
    output_file = (
        OPENAQ_DATA_DIR /
        f"{station['name']}_{parameter}.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("Tổng số bản ghi:", len(df))
    print("Đã lưu:", output_file)

    return len(df)


# Chương trình chính
def main():

    stations = load_stations()

    total_records = 0

    for station in stations:

        for parameter, sensor_id in station["sensors"].items():

            count = download_sensor(
                station,
                parameter,
                sensor_id
            )

            total_records += count

    print("\n" + "=" * 60)
    print("HOÀN THÀNH THU THẬP DỮ LIỆU OPENAQ")
    print("Tổng số bản ghi:", total_records)


if __name__ == "__main__":
    main()
