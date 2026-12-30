"""Chuyển raw hourly sang đúng schema benchmark. Không tạo nhãn, không fit scaler.

Weather join ở datetime_from_utc; origin là datetime_to_utc.
Hàm tạo đặc trưng được import từ chính pipeline đồ án.
"""
import joblib
import numpy as np
import pandas as pd
from agents.data_preprocessing import DataPreprocessing, AIR_VARIABLES, WEATHER_VARIABLES
from agents.feature_engineering import FeatureEngineering, LAG_HOURS
from .common import STATIONS, TZ, CHECKPOINTS

def clean_weather(weather, station, index):
    d = weather.copy()
    if not d.empty and not d.station_name.eq(station).all():
        raise ValueError("Sai trạm dữ liệu thời tiết.")
    d["datetime_utc"] = pd.to_datetime(d["datetime_utc"],utc=True,errors="coerce")
    d = d.loc[d.datetime_utc.isin(index),["datetime_utc"]+WEATHER_VARIABLES]
    # Tách dòng trùng y hệt; nếu cùng giờ khác nhau thì loại giờ mâu thuẫn.
    d=d.drop_duplicates()
    d=d.loc[~d.datetime_utc.duplicated(keep=False)].set_index("datetime_utc")
    prep=DataPreprocessing.__new__(DataPreprocessing)
    for v in WEATHER_VARIABLES:
        d[v]=prep.clean_numeric(d[v])
    for v in ["relative_humidity_2m","cloud_cover"]:
        d.loc[~d[v].between(0,100),v]=np.nan
    for v in ["precipitation","wind_speed_10m","wind_gusts_10m"]:
        d.loc[d[v].lt(0),v]=np.nan
    d.loc[d.surface_pressure.le(0),"surface_pressure"]=np.nan
    d.loc[~d.wind_direction_10m.between(0,360),"wind_direction_10m"]=np.nan
    return d.reindex(index)

def build_live_features(payload, quality):
    station = payload["station"]
    meta = STATIONS[station]
    # Cửa sổ bao gồm giờ bắt đầu; dữ liệu mỗi row kết thúc 1h sau đó.
    idx = pd.date_range(payload["start"],payload["end"],freq="h",inclusive="left",name="datetime_utc")
    if len(idx)<max(LAG_HOURS)+4:
        raise ValueError("Cần tối thiểu lag 168h + 3h warm-up.")
    clean=quality["clean_aq"]
    df=pd.DataFrame(index=idx)
    for v in AIR_VARIABLES:
        d=clean.loc[clean.parameter.eq(v)]
        if not d.empty and not d.station_name.eq(station).all():
            raise ValueError("Sai trạm trong raw OpenAQ.")
        series=d.set_index("datetime_from_utc")["value"]
        if series.index.duplicated().any():
            raise ValueError(f"Trùng timestamp {v}.")
        df[v]=series.reindex(idx)
    weather=clean_weather(payload["weather"],station,idx)
    df=df.join(weather)
    df["pm25_observed"]=df.pm25
    df["pm25_is_observed"]=df.pm25.notna().astype(int)
    # Chính hàm Forward Fill gốc, giới hạn 3h cho pm25/pm10/o3/so2.
    df=DataPreprocessing.__new__(DataPreprocessing).fill_missing_values(df)
    df["station_name"]=station
    df["location_id"]=meta["location_id"]
    df["latitude"]=meta["latitude"]
    df["longitude"]=meta["longitude"]
    df["datetime_to_utc"]=idx+pd.Timedelta(hours=1)
    df["datetime_local"]=idx.tz_convert(TZ)
    df["datetime_to_local"]=df["datetime_to_utc"].dt.tz_convert(TZ)
    df=df.reset_index()
    assert df.datetime_utc.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    f=FeatureEngineering()
    for method in (f.create_time_features,f.create_wind_features,f.create_lag_features,f.create_rolling_features):
        df=method(df)
    # Không gọi create_targets() hoặc run().
    return df

def valid_origins(df, config):
    ml=df[config["ml_features"]].to_numpy(dtype=float)
    dl=df[config["dl_features"]].to_numpy(dtype=float)
    ml_ok=np.isfinite(ml).all(axis=1)
    # 24 hàng liên tục và finite; đã tái lập lưới giờ.
    dl_ok=pd.Series(np.isfinite(dl).all(axis=1)).rolling(config["sequence_length"],
                    min_periods=config["sequence_length"]).sum().eq(config["sequence_length"]).to_numpy()
    # Lag 168h cần warm-up cho forward fill tại đầu cửa sổ.
    ml_ok[:max(LAG_HOURS)+3]=False
    dl_ok[:config["sequence_length"]-1+3]=False
    return pd.DataFrame({"datetime_to_utc":df.datetime_to_utc,"ml_ready":ml_ok,"dl_ready":dl_ok})

def select_origin(df, config, model_keys, reference, max_age_hours=6, exact=None):
    flags=valid_origins(df,config)
    want_ml=any(k in ("random_forest","xgboost") for k in model_keys)
    want_dl=any(k not in ("random_forest","xgboost") for k in model_keys)
    reference=pd.Timestamp(reference)
    available=flags.datetime_to_utc.le(reference) & flags.datetime_to_utc.ge(reference-pd.Timedelta(hours=max_age_hours))
    if want_ml: available &= flags.ml_ready
    if want_dl: available &= flags.dl_ready
    if exact is not None: available &= flags.datetime_to_utc.eq(exact)
    ready=flags.loc[available]
    if ready.empty:
        return None,flags
    return pd.Timestamp(ready.datetime_to_utc.iloc[-1]),flags

def inputs_for(df, origin, name, horizon, config):
    selected=df.loc[df.datetime_to_utc.le(origin)]
    if selected.empty or selected.datetime_to_utc.iloc[-1]!=origin:
        raise ValueError("Không tìm thấy origin.")
    if name in ("random_forest","xgboost"):
        X=selected.iloc[[-1]][config["ml_features"]].copy()
        if not np.isfinite(X.to_numpy(float)).all():
            raise ValueError("ML còn giá trị thiếu.")
        return X,None
    window=selected.tail(config["sequence_length"])
    if len(window)!=config["sequence_length"] or not window.datetime_to_utc.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("DL thiếu cửa sổ liên tục.")
    raw=window[config["dl_features"]]
    if not np.isfinite(raw.to_numpy(float)).all():
        raise ValueError("DL còn giá trị thiếu.")
    scaler=joblib.load(CHECKPOINTS/name/f"{horizon}h"/"x_scaler.pkl")
    if scaler.n_features_in_!=len(config["dl_features"]) or (hasattr(scaler,"feature_names_in_") and
                list(scaler.feature_names_in_)!=config["dl_features"]):
        raise ValueError("Scaler không khớp danh sách đặc trưng.")
    scaled=scaler.transform(raw).astype(np.float32)[None,:,:]
    if not np.isfinite(scaled).all(): raise ValueError("X DL có NaN/Inf sau chuẩn hóa.")
    return None,scaled
