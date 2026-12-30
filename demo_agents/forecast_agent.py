"""Nạp đúng model_config và checkpoint; không gọi fit/train."""
import numpy as np
import pandas as pd
from .common import (MODELS, STATIONS, CHECKPOINTS, RESULTS, benchmark, read_json, KEYS)

def choose_model(horizon, choice="auto"):
    if choice in MODELS:
        return choice
    if choice!="auto":
        raise ValueError("Mô hình không hợp lệ.")
    df = pd.read_csv(RESULTS/"recommended_models_by_validation.csv")
    row = df[df.forecast_hours.eq(horizon)]
    if len(row)!=1:
        raise ValueError(f"Thiếu lựa chọn validation {horizon}h.")
    labels = {v:k for k,v in MODELS.items()}
    return labels[row.model.iloc[0]]

def check_config(b, name, h, config):
    folder = CHECKPOINTS/name/f"{h}h"
    info = read_json(folder/"model_config.json")
    dl = name in b.DL_MODELS
    features = config["dl_features" if dl else "ml_features"]
    if (info["model_key"]!=name or info["forecast_hours"]!=h or
        info["features"]!=features or info["num_features"]!=len(features)
        or info["code_version"]!=b.CODE_VERSION or
        (dl and info["sequence_length"]!=config["sequence_length"])):
        raise ValueError(f"model_config không khớp: {name}/{h}h")
    if not b.model_file(name,h).is_file():
        raise FileNotFoundError(f"Thiếu trọng số {name}/{h}h.")
    return info

def saved_replay_value(h, name, row):
    path = RESULTS/"comparison"/f"{h}h_test_predictions.csv"
    if not path.is_file():
        return None
    d = pd.read_csv(path)
    for c in KEYS[1:]:
        d[c] = pd.to_datetime(d[c],utc=True)
    selected = d
    for c in KEYS:
        selected = selected.loc[selected[c].eq(row[c].iloc[0])]
    if len(selected)!=1 or MODELS[name] not in selected:
        raise ValueError(f"Không khớp file benchmark {h}h.")
    return float(selected[MODELS[name]].iloc[0])

def forecast_replay(payload, model="auto", device="cpu"):
    b = benchmark()
    config = b.load_config()
    # CPU là mặc định để demo chạy trên máy không có CUDA.
    # Mọi mô hình DL được đưa về device do người dùng chọn; không cần train lại.
    torch_device = None
    output = []
    for h,row in sorted(payload["rows"].items()):
        name = choose_model(h,model)
        info = check_config(b,name,h,config)
        ml, dl = None, None
        if name in b.DL_MODELS:
            dl = b.load_dl_common(h,"test",config,row)
            if torch_device is None:
                torch_device = b.get_device(device)
        else:
            ml = b.load_ml_common(h,"test",config["ml_features"],row)
        pred = float(b.predict_checkpoint(name,h,config,info,ml,dl,torch_device)[0])
        # Đối chiếu với dự báo đã lưu từ benchmark, không dùng làm đầu vào.
        expected = saved_replay_value(h,name,row)
        difference = None if expected is None else abs(pred-expected)
        output.append({"station_name":payload["station"],"forecast_hours":h,"model":MODELS[name],
            "model_key":name,"origin_utc":payload["origin"],
            "target_utc":row.target_datetime_utc.iloc[0],"input_pm25":float(row.pm25_persistence.iloc[0]),
            "predicted_pm25":pred,"validation_RMSE":float(info["validation_RMSE"]),
            "benchmark_prediction_delta":difference,
            "benchmark_match":None if expected is None else bool(np.isclose(pred,expected,rtol=1e-5,atol=0.02))})
    return pd.DataFrame(output)

def prepare_live(payload, quality, horizons, model, max_age_hours=6, exact=None):
    from .live_features import build_live_features, select_origin
    config=benchmark().load_config()
    names={h:choose_model(h,model) for h in horizons}
    df=build_live_features(payload,quality)
    df.to_csv(payload["folder"]/"features_no_targets.csv",index=False,encoding="utf-8-sig")
    origin, flags=select_origin(df,config,names.values(),payload["collected_at"],max_age_hours,exact=exact)
    flags.to_csv(payload["folder"]/"input_readiness.csv",index=False,encoding="utf-8-sig")
    quality.update({"model_plan":names,"origin":origin,"ready_flags":flags,"features":df,
                    "max_age_hours":max_age_hours})
    if origin is None:
        quality.update({"forecast_ready":False,"forecast_reason":
                        "Không có mốc đầu vào chung đủ đặc trưng theo mô hình chọn trong giới hạn độ trễ. Hãy kiểm tra bảng thiếu giờ hoặc chọn riêng một họ mô hình."})
        return quality
    # Thời điểm thu thập thực tế, không phải chỉ đầu giờ. Không dự báo đích đã qua.
    expired=[h for h in horizons if origin+pd.Timedelta(hours=h)<=payload["collected_at"]]
    active=[h for h in horizons if h not in expired]
    current=df.loc[df.datetime_to_utc.eq(origin)].iloc[0]
    quality.update({"forecast_ready":bool(active),"expired_horizons":expired,"active_horizons":active,
                    "input_pm25":float(current.pm25),"input_pm25_observed":bool(current.pm25_is_observed),
                    "origin_age_hours":float((payload["collected_at"]-origin).total_seconds()/3600),
                    "forecast_reason":("Không còn khung dự báo có thời điểm đích ở tương lai." if not active else
                                       "Đầu vào đúng schema và đủ dữ liệu.")})
    return quality

def forecast_live(payload, quality, device="cpu"):
    from .live_features import inputs_for
    b=benchmark(); config=b.load_config()
    origin=quality["origin"]; df=quality["features"]
    output=[]; errors=[]; torch_device=None
    for h in quality["active_horizons"]:
        name=quality["model_plan"][h]
        try:
            info=check_config(b,name,h,config)
            ml,dl=inputs_for(df,origin,name,h,config)
            if name in b.DL_MODELS and torch_device is None:
                torch_device=b.get_device(device)
            pred=float(b.predict_checkpoint(name,h,config,info,ml,dl,torch_device)[0])
            if not np.isfinite(pred) or pred<0:
                raise ValueError("Dự báo ngoài miền hợp lệ.")
            output.append({"station_name":payload["station"],"forecast_hours":h,"model":MODELS[name],
                           "model_key":name,"origin_utc":origin,"target_utc":origin+pd.Timedelta(hours=h),
                           "input_pm25":quality["input_pm25"],"input_pm25_observed":quality["input_pm25_observed"],
                           "predicted_pm25":pred,"validation_RMSE":float(info["validation_RMSE"]),
                           "weather_source":payload["weather_source"],"collected_at_utc":payload["collected_at"]})
        except Exception as e:
            errors.append(f"{MODELS[name]} {h}h: {type(e).__name__}: {e}")
    return pd.DataFrame(output),errors
