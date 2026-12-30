"""Agent kiểm tra khóa, giá trị, thời gian, mức đầy đủ dữ liệu."""
import numpy as np
import pandas as pd
from .common import STATIONS, WEATHER
from .live_features import clean_weather

def check_replay(payload):
    currents = []
    for h,row in payload["rows"].items():
        if len(row)!=1 or row.station_name.iloc[0]!=payload["station"]:
            raise ValueError(f"Sai khóa trạm {h}h.")
        if row.datetime_to_utc.iloc[0]!=payload["origin"]:
            raise ValueError(f"Sai mốc phát hành {h}h.")
        if row.target_datetime_utc.iloc[0]-payload["origin"]!=pd.Timedelta(hours=h):
            raise ValueError(f"Sai target {h}h.")
        v = row[["pm25_persistence","actual_pm25"]].to_numpy(float)
        if not np.isfinite(v).all() or (v<0).any():
            raise ValueError(f"Giá trị PM2.5 không hợp lệ {h}h.")
        currents.append(float(row.pm25_persistence.iloc[0]))
    if not np.allclose(currents,currents[0],atol=1e-5):
        raise ValueError("PM2.5 đầu vào khác nhau giữa các khung.")
    return {"ok":True,"current_pm25":currents[0],
            "message":"Các mẫu chung đúng trạm, mốc thời gian và horizon; kiểm tra X khi nạp mô hình."}

def check_live(payload):
    aq = payload["aq"].copy()
    weather = payload["weather"].copy()
    expected = pd.date_range(payload["start"]+pd.Timedelta(hours=1),payload["end"],freq="h")
    report = []
    clean = []
    for variable in STATIONS[payload["station"]]["sensors"]:
        d = aq[aq.parameter.eq(variable)].copy()
        d["datetime_to_utc"] = pd.to_datetime(d["datetime_to_utc"],utc=True,errors="coerce")
        d["datetime_from_utc"] = pd.to_datetime(d["datetime_from_utc"],utc=True,errors="coerce")
        d["value"] = pd.to_numeric(d["value"],errors="coerce")
        # Đơn vị đã sử dụng trong train: microgram/m³.
        units = d["unit"].astype(str).str.replace("μ","µ",regex=False).str.replace(" ","",regex=False)
        valid = (np.isfinite(d["value"]) & d["value"].ge(0) & units.isin(["µg/m³","µg/m3","ug/m3","ug/m³"]) &
                 d["api_parameter"].eq(variable) & d["station_name"].eq(payload["station"]) &
                 d["sensor_id"].eq(STATIONS[payload["station"]]["sensors"][variable]) & d["datetime_to_utc"].isin(expected) &
                 (d["datetime_to_utc"]-d["datetime_from_utc"]).eq(pd.Timedelta(hours=1)))
        good = d[valid].copy()
        # Không tự hợp nhất các hàng mâu thuẫn.
        conflicts = good.groupby("datetime_to_utc")["value"].nunique()
        good = good[~good.datetime_to_utc.isin(conflicts[conflicts>1].index)]
        duplicate = int(good.duplicated("datetime_to_utc").sum())
        good = good.drop_duplicates("datetime_to_utc").sort_values("datetime_to_utc")
        clean.append(good)
        report.append({"source":"OpenAQ","variable":variable,"available_hours":len(good),
            "expected_hours":len(expected),"missing_hours":len(expected)-len(good),
            "coverage_percent":100*len(good)/len(expected),"invalid_rows":int((~valid).sum()),
            "duplicate_rows":duplicate,"conflict_hours":int((conflicts>1).sum()),
            "flagged_rows":int(good["has_flags"].eq(True).sum()),
            "latest_utc":good.datetime_to_utc.max() if len(good) else None})
    # Open-Meteo time tương đương đầu khoảng OpenAQ, không phải cuối.
    weather_expected = pd.date_range(payload["start"],payload["end"],freq="h",inclusive="left")
    cleaned_weather = clean_weather(weather,payload["station"],weather_expected)
    for variable in WEATHER:
        count = int(cleaned_weather[variable].notna().sum())
        report.append({"source":payload.get("weather_source","Open-Meteo"),"variable":variable,
            "available_hours":count,"expected_hours":len(weather_expected),
            "missing_hours":len(weather_expected)-count,
            "coverage_percent":100*count/len(weather_expected),"invalid_rows":None,
            "duplicate_rows":None,"conflict_hours":None,"flagged_rows":None,
            "latest_utc":cleaned_weather[variable].last_valid_index()})
    summary = pd.DataFrame(report)
    actual = pd.concat(clean,ignore_index=True) if clean else aq.iloc[:0]
    pm = actual[actual.parameter.eq("pm25")].sort_values("datetime_to_utc")
    latest = pm.iloc[-1] if len(pm) else None
    summary.to_csv(payload["folder"]/"quality_report.csv",index=False,encoding="utf-8-sig")
    return {"ok":bool(len(pm)),"summary":summary,"clean_aq":actual,
            "latest_pm25":float(latest.value) if latest is not None else None,
            "latest_time":latest.datetime_to_utc if latest is not None else None,
            "message":"Đã kiểm tra dữ liệu nguồn, đơn vị, thời gian và giá trị hợp lệ."}
