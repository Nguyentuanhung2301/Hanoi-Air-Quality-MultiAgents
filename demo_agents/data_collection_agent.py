"""Agent lấy mẫu kiểm thử chung hoặc dữ liệu mới từ hai API."""
import os
import numpy as np
import pandas as pd
from .common import (ROOT, SPLITS, STATIONS, HORIZONS, WEATHER, LIVE_DIR,
                     benchmark, utc, stamp)

def available_origins(station, horizons=HORIZONS):
    if station not in STATIONS:
        raise ValueError("Trạm không hợp lệ.")
    b = benchmark()
    values = []
    for h in horizons:
        common = b.load_common(h, "test")
        values.append(set(common.loc[common.station_name.eq(station),"datetime_to_utc"]))
    if not values:
        raise ValueError("Chưa chọn khung dự báo.")
    return sorted(set.intersection(*values), reverse=True)

def collect_replay(station, origin=None, horizons=HORIZONS):
    times = available_origins(station, horizons)
    if not times:
        raise ValueError("Không có mốc Test chung cho lựa chọn này.")
    t = times[0] if origin is None else utc(origin)
    if t not in times:
        raise ValueError("Mốc thời gian không tồn tại trong tập Test chung của tất cả horizon đã chọn.")
    b = benchmark()
    rows = {}
    for h in horizons:
        common = b.load_common(h, "test")
        row = common.loc[common.station_name.eq(station) & common.datetime_to_utc.eq(t)].copy()
        if len(row) != 1:
            raise ValueError(f"Mốc dự báo {h}h thiếu hoặc trùng.")
        rows[h] = row.reset_index(drop=True)
    return {"station":station,"origin":t,"rows":rows,"source":"common_evaluation / test"}

def make_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    sess = requests.Session()
    retry = Retry(total=2, connect=2, read=2, status=2,
                  status_forcelist=[429,500,502,503,504], allowed_methods={"GET"},
                  backoff_factor=1, respect_retry_after_header=False)
    sess.mount("https://", HTTPAdapter(max_retries=retry))
    return sess

def get_json(session, url, params, headers=None):
    resp = session.get(url, params=params, headers=headers, timeout=(10,40))
    if resp.status_code != 200:
        # Không ghi header, API key hoặc response chứa thông tin bí mật vào báo cáo.
        raise RuntimeError(f"HTTP {resp.status_code} từ {url.split('/')[2]}")
    return resp.json()

def fetch_sensor(session, station, pollutant, sensor, start, end, api_key):
    rows = []
    limit = 1000
    for page in range(1, 31):
        data = get_json(session, f"https://api.openaq.org/v3/sensors/{sensor}/hours",
             {"datetime_from":start.isoformat(),"datetime_to":end.isoformat(),
              "limit":limit,"page":page}, {"X-API-Key":api_key})
        results = data["results"]
        if not isinstance(results, list):
            raise ValueError("OpenAQ results không hợp lệ.")
        for record in results:
            period = record.get("period") or {}
            dt_from = (period.get("datetimeFrom") or {}).get("utc")
            dt_to = (period.get("datetimeTo") or {}).get("utc")
            if not dt_from or not dt_to:
                continue
            a, t = utc(dt_from), utc(dt_to)
            if not start < t <= end:
                continue
            param = record.get("parameter") or {}
            coverage = record.get("coverage") or {}
            rows.append({"station_name":station,"sensor_id":sensor,"parameter":pollutant,
                "datetime_from_utc":a,"datetime_to_utc":t,"value":record.get("value"),
                "unit":param.get("units"),"api_parameter":param.get("name"),
                "coverage_percent":coverage.get("percentCoverage"),
                "has_flags":(record.get("flagInfo") or {}).get("hasFlags")})
        if len(results) < limit:
            break
    else:
        raise RuntimeError("Vượt giới hạn phân trang an toàn OpenAQ.")
    return rows

def fetch_weather(session, station, days, end):
    meta = STATIONS[station]
    data = get_json(session,"https://api.open-meteo.com/v1/forecast",
          {"latitude":meta["latitude"],"longitude":meta["longitude"],
           "hourly":",".join(WEATHER),"timezone":"UTC","past_days":days,
           "forecast_days":1,"wind_speed_unit":"kmh",
           "temperature_unit":"celsius","precipitation_unit":"mm"})
    if "hourly" not in data:
        raise ValueError("Open-Meteo không trả dữ liệu hourly.")
    expected_units = {
        "temperature_2m":"°C", "relative_humidity_2m":"%", "dew_point_2m":"°C",
        "precipitation":"mm", "surface_pressure":"hPa", "cloud_cover":"%",
        "wind_speed_10m":"km/h", "wind_direction_10m":"°", "wind_gusts_10m":"km/h"}
    if any(data.get("hourly_units",{}).get(k)!=v for k,v in expected_units.items()):
        raise ValueError("Đơn vị Open-Meteo không khớp chuẩn huấn luyện.")
    df = pd.DataFrame(data["hourly"])
    df["datetime_utc"] = pd.to_datetime(df.pop("time"),utc=True)
    df.insert(0,"station_name",station)
    start = end - pd.Timedelta(days=days)
    return df.loc[df.datetime_utc.ge(start) & df.datetime_utc.lt(end),
                  ["station_name","datetime_utc"]+WEATHER].reset_index(drop=True)

def collect_live(station, days=10):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env",override=False)
    key = next((os.environ.get(x) for x in ["OPENAQ_API_KEY","OPENAQ_KEY","API_KEY_OPENAQ"]
                if os.environ.get(x)),None)
    if not key:
        raise RuntimeError("Thiếu OPENAQ_API_KEY trong .env (không gửi API key lên chat).")
    if station not in STATIONS or not 8<=days<=14:
        raise ValueError("Trạm hoặc số ngày không hợp lệ (8–14; cần lag 168h và warm-up).")
    requested_at = pd.Timestamp.now(tz="UTC")
    end = requested_at.floor("h")
    start = end - pd.Timedelta(days=days)
    folder = LIVE_DIR/station/stamp()
    folder.mkdir(parents=True,exist_ok=False)
    cols = ["station_name","sensor_id","parameter","datetime_from_utc","datetime_to_utc",
            "value","unit","api_parameter","coverage_percent","has_flags"]
    rows, errors = [], []
    with make_session() as session:
        for pollutant, sensor in STATIONS[station]["sensors"].items():
            try:
                rows.extend(fetch_sensor(session,station,pollutant,sensor,start,end,key))
            except Exception as e:
                errors.append(f"OpenAQ {pollutant}: {type(e).__name__}: {e}")
        try:
            weather = fetch_weather(session,station,days,end)
        except Exception as e:
            weather = pd.DataFrame(columns=["station_name","datetime_utc"]+WEATHER)
            errors.append(f"Open-Meteo: {type(e).__name__}: {e}")
    aq = pd.DataFrame(rows,columns=cols)
    # Giữ snapshot riêng; không sửa data/raw hay dữ liệu đã dùng để train.
    aq.to_csv(folder/"openaq_hourly.csv",index=False,encoding="utf-8-sig")
    weather.to_csv(folder/"openmeteo_recent_forecast_api.csv",index=False,encoding="utf-8-sig")
    collected_at = pd.Timestamp.now(tz="UTC")
    payload = {"station":station,"start":start,"end":end,"aq":aq,"weather":weather,
               "folder":folder,"errors":errors,"expected_hours":days*24,
               "collected_at": collected_at, "weather_source":"Open-Meteo Forecast API / past_days",
               "snapshot_type":"live"}
    import json
    (folder/"metadata.json").write_text(json.dumps({
        "station":station,"start_utc":start.isoformat(),"end_utc":end.isoformat(),
        "collected_at_utc":collected_at.isoformat(),"weather_source":payload["weather_source"],
        "errors":errors},ensure_ascii=False,indent=2),encoding="utf-8")
    return payload


def collect_historical_snapshot(station, origin, days=10, folder=None):
    """Mô phỏng dữ liệu đến đúng origin từ raw lịch sử; không tải hoặc đọc nhãn tương lai."""
    if station not in STATIONS or not 8<=days<=14:
        raise ValueError("Trạm hoặc số ngày không hợp lệ.")
    end = utc(origin)
    if end != end.floor("h"):
        raise ValueError("Mốc lịch sử phải tròn giờ.")
    start = end - pd.Timedelta(days=days)
    folder = folder or LIVE_DIR/"historical"/station/stamp()
    folder.mkdir(parents=True, exist_ok=True)
    frames=[]
    meta = STATIONS[station]
    for variable,sensor in meta["sensors"].items():
        d=pd.read_csv(ROOT/"data"/"raw"/"openaq"/f"{station}_{variable}.csv")
        d["datetime_to_utc"]=pd.to_datetime(d["datetime_to_utc"],utc=True)
        d["datetime_from_utc"]=pd.to_datetime(d.pop("datetime_utc"),utc=True)
        if not d.location_id.eq(meta["location_id"]).all() or not d.sensor_id.eq(sensor).all():
            raise ValueError(f"Raw không khớp trạm/cảm biến: {variable}")
        d=d.loc[d.datetime_to_utc.gt(start)&d.datetime_to_utc.le(end)].copy()
        d["api_parameter"]=d["parameter"]
        d["has_flags"]=None
        frames.append(d[["station_name","sensor_id","parameter","datetime_from_utc","datetime_to_utc",
                         "value","unit","api_parameter","coverage_percent","has_flags"]])
    aq=pd.concat(frames,ignore_index=True)
    weather=pd.read_csv(ROOT/"data"/"raw"/"openmeteo"/f"{station}_weather.csv")
    if not weather.location_id.eq(meta["location_id"]).all():
        raise ValueError("Raw thời tiết không khớp trạm.")
    weather["datetime_utc"]=pd.to_datetime(weather["datetime_utc"],utc=True)
    weather=weather.loc[weather.datetime_utc.ge(start)&weather.datetime_utc.lt(end),
                        ["station_name","datetime_utc"]+WEATHER].copy()
    aq.to_csv(folder/"openaq_hourly.csv",index=False,encoding="utf-8-sig")
    weather.to_csv(folder/"openmeteo_archive_fixture.csv",index=False,encoding="utf-8-sig")
    return {"station":station,"start":start,"end":end,"aq":aq,"weather":weather,
            "folder":folder,"errors":[],"expected_hours":days*24,"collected_at":end,
            "weather_source":"Open-Meteo Archive / raw historical","snapshot_type":"historical"}
