"""Xuất CSV + Markdown, lưu riêng báo cáo benchmark."""
import pandas as pd
from .common import STATIONS, DEMO_REPORTS, local, stamp
from .pm25_display import pm25_band, REFERENCE_NOTE, REFERENCE_URL

def make_report(state):
    payload=state["payload"]; analysis=state["analysis"]; mode=state["mode"]
    folder=DEMO_REPORTS/mode/stamp(); folder.mkdir(parents=True,exist_ok=False)
    station=payload["station"]; table=analysis["table"].copy()
    if "predicted_pm25" in table:
        table["pm25_reference_level"] = table["predicted_pm25"].map(lambda value: pm25_band(value).label)
    for c in table.columns:
        if isinstance(table[c].dtype,pd.DatetimeTZDtype): table[c]=table[c].astype(str)
    table.to_csv(folder/"results.csv",index=False,encoding="utf-8-sig")
    title={"replay":"Hồi cứu trên Test","live":"Dự báo từ dữ liệu API gần nhất","snapshot":"Mô phỏng từ raw lịch sử"}[mode]
    text=["# Báo cáo Multi-Agents – PM2.5",f"Trạm: {STATIONS[station]['name']}",f"Chế độ: {title}",
          "",analysis["message"],""]
    if mode=="replay":
        text += [f"Mốc phát hành: {local(payload['origin'])}","Đơn vị: µg/m³.",
                 "| Horizon | Mô hình | Dự báo | Quan trắc đích | Sai số tuyệt đối | Mức tham chiếu |","|---:|---|---:|---:|---:|---|"]
        for _,r in analysis["table"].iterrows():
            text.append(f"| {int(r.forecast_hours)}h | {r.model} | {r.predicted_pm25:.2f} | {r.actual_pm25:.2f} | {r.absolute_error:.2f} | {pm25_band(r.predicted_pm25).label} |")
    else:
        q=state["quality"]
        q["summary"].to_csv(folder/"quality_report.csv",index=False,encoding="utf-8-sig")
        text += [f"Trạng thái: {analysis['status']}",f"Cửa sổ: {local(payload['start'])} – {local(payload['end'])}",
                 f"Thời điểm thu thập: {local(payload['collected_at'])}",f"Nguồn weather: {payload['weather_source']}",
                 f"Snapshot: {payload['folder']}"]
        if not table.empty:
            text += ["","| Horizon | Mô hình | Thời điểm đích (HN) | Dự báo (µg/m³) |",
                     "|---:|---|---|---:|"]
            for _,r in analysis["table"].iterrows():
                text.append(f"| {int(r.forecast_hours)}h | {r.model} | {local(r.target_utc)} | {r.predicted_pm25:.2f} | {pm25_band(r.predicted_pm25).label} |")
        text += ["","Lỗi API / inference (nếu có):"]
        text += [f"- {e}" for e in [*payload["errors"],*state.get("prediction_errors",[])]] or ["- Không ghi nhận lỗi."]
    text += ["","RMSE Test chỉ là độ đo hồi cứu, không phải khoảng tin cậy hay cam kết độ chính xác trực tiếp.",
             "Các mốc dự báo trực tiếp; không nội suy để tạo giá trị từng giờ.",
             REFERENCE_NOTE, f"Tài liệu tham chiếu: {REFERENCE_URL}", "", "## Nhật ký Agent"]+[
                 f"- {e}" for e in state.get("trace",[])]+["- Report Agent: xuất báo cáo."]
    report="\n".join(text)+"\n"
    (folder/"report.md").write_text(report,encoding="utf-8")
    return {"folder":folder,"text":report,"csv":table.to_csv(index=False).encode("utf-8-sig")}
