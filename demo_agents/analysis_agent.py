"""Phân tích dự báo nồng độ PM2.5; không gọi PM2.5 giờ là AQI."""
import pandas as pd
import numpy as np
from .common import RESULTS, local

def analyze_replay(payload, forecast):
    result = forecast.copy()
    # Chỉ gắn nhãn thực tế sau khi đã dự báo xong.
    observed = {h:float(row.actual_pm25.iloc[0]) for h,row in payload["rows"].items()}
    result["actual_pm25"] = result["forecast_hours"].map(observed)
    result["absolute_error"] = (result.predicted_pm25-result.actual_pm25).abs()
    result["change_pm25"] = result.predicted_pm25-result.input_pm25
    result["trend"] = np.select([result.change_pm25>0,result.change_pm25<0],
                                ["Tăng","Giảm"],default="Không đổi")
    metrics_path = RESULTS/"test_metrics_by_station.csv"
    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        metrics = metrics.loc[metrics.station_name.eq(payload["station"]),
                              ["forecast_hours","model","RMSE","MAE","num_samples"]]
        metrics = metrics.rename(columns={"RMSE":"station_test_RMSE","MAE":"station_test_MAE",
                                           "num_samples":"station_test_samples"})
        result = result.merge(metrics,on=["forecast_hours","model"],how="left",validate="one_to_one")
    top = result.loc[result.predicted_pm25.idxmax()]
    errors = result.loc[result.benchmark_match.eq(False)]
    message = (f"Nồng độ dự báo cao nhất trong các mốc được chọn là "
               f"{top.predicted_pm25:.2f} µg/m³ tại +{int(top.forecast_hours)}h "
               f"({local(top.target_utc)}). "
               f"Các dự báo là hồi cứu trên tập Test, không phải dự báo thời gian thực.")
    if len(errors):
        message += " Cảnh báo: có dự báo không khớp checkpoint benchmark trong ngưỡng đối chiếu; cần kiểm tra môi trường."
    return {"table":result,"message":message,"mode":"replay"}

def analyze_live(payload, quality, forecast=None, prediction_errors=None):
    latest=quality["latest_pm25"]
    message=("Không có bản ghi PM2.5 hợp lệ." if latest is None else
             f"PM2.5 quan trắc mới nhất: {latest:.2f} µg/m³ lúc {local(quality['latest_time'])}.")
    if payload["snapshot_type"]=="live":
        message+=" Weather hiện dùng Forecast API cho dữ liệu gần; khác nguồn archive huấn luyện, sai số triển khai chưa được xác nhận."
    else:
        message+=" Chế độ mô phỏng lịch sử từ raw; KHÔNG phải dự báo thời gian hiện tại."
    if quality.get("expired_horizons"):
        message+=f" Bỏ các horizon đã hết thời gian đích: {quality['expired_horizons']} giờ."
    if forecast is None or forecast.empty:
        message+=" Không phát hành dự báo: "+quality.get("forecast_reason","Không đủ điều kiện.")
        if prediction_errors: message+=" Lỗi khi nạp/inference: "+"; ".join(prediction_errors)
        return {"table":pd.DataFrame(columns=["forecast_hours","model","predicted_pm25"]),
                "message":message,"mode":payload["snapshot_type"],"status":"blocked"}
    result=forecast.copy()
    result["change_pm25"]=result.predicted_pm25-result.input_pm25
    result["trend"]=np.select([result.change_pm25>0,result.change_pm25<0],["Tăng","Giảm"],default="Không đổi")
    metrics_path=RESULTS/"test_metrics_by_station.csv"
    if metrics_path.is_file():
        metrics=pd.read_csv(metrics_path)
        metrics=metrics.loc[metrics.station_name.eq(payload["station"]),
                   ["forecast_hours","model","RMSE","MAE","num_samples"]].rename(columns={
                      "RMSE":"station_test_RMSE","MAE":"station_test_MAE","num_samples":"station_test_samples"})
        result=result.merge(metrics,on=["forecast_hours","model"],how="left",validate="one_to_one")
    top=result.loc[result.predicted_pm25.idxmax()]
    message+=(f" Mốc dự báo: {local(quality['origin'])}; độ trễ đầu vào {quality['origin_age_hours']:.2f} giờ. "
              f"PM2.5 đầu vào {'quan trắc' if quality['input_pm25_observed'] else 'đã forward fill'}: "
              f"{quality['input_pm25']:.2f} µg/m³. Nồng độ dự báo cao nhất trong các mốc còn hiệu lực: "
              f"{top.predicted_pm25:.2f} µg/m³ (+{int(top.forecast_hours)}h).")
    if prediction_errors: message+=" Một số mô hình lỗi: "+"; ".join(prediction_errors)
    return {"table":result,"message":message,"mode":payload["snapshot_type"],
            "status":"partial" if prediction_errors or quality.get("expired_horizons") else "forecast"}
