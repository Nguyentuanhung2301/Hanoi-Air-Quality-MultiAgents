"""Dashboard PM2.5 Hà Nội. Run: python -m streamlit run demo_app.py"""
import altair as alt
import pandas as pd
import streamlit as st

from demo_agents.common import HORIZONS, MODELS, STATIONS, RESULTS, check_installation, local
from demo_agents.data_collection_agent import available_origins
from demo_agents.orchestrator import run
from demo_agents.pm25_display import (
    BANDS, REFERENCE_NOTE, REFERENCE_URL, cards_html, forecast_rows, time_text,
)

st.set_page_config(page_title="PM2.5 Hà Nội", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1260px; padding-top:2rem; padding-bottom:3rem;}
[data-testid="stMetric"] {border:1px solid #DCE7E2; border-radius:14px; padding:15px 18px;}
[data-testid="stMetricValue"] {font-size:1.55rem;}
.pm-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin:0.6rem 0 1.1rem;}
.pm-card {min-width:0; color:#16332B; background:var(--tint); border:1px solid color-mix(in srgb,var(--accent) 22%,white); border-top:4px solid var(--accent); border-radius:12px; padding:14px; box-sizing:border-box;}
.pm-horizon {font-size:.92rem; font-weight:700;}
.pm-time {font-size:.76rem; color:#52635D; margin-top:4px;}
.pm-value {font-size:2.05rem; line-height:1.2; letter-spacing:-1px; font-weight:750; color:var(--accent); margin-top:12px; font-variant-numeric:tabular-nums;}
.pm-unit {font-size:.78rem; color:#52635D;}
.pm-level {font-weight:700; color:var(--accent); font-size:.86rem; margin-top:10px;}
.pm-model {font-size:.76rem; color:#52635D; margin-top:12px; overflow-wrap:anywhere;}
.pm-actual {font-size:.80rem; color:#334155; padding-top:9px; border-top:1px solid #CCDAD3; margin-top:10px; line-height:1.6;}
@media(max-width:600px) {.pm-grid {grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px;} .pm-card {padding:11px;} .pm-value {font-size:1.65rem;}}
</style>
""", unsafe_allow_html=True)

st.title("Chất lượng không khí Hà Nội")
st.caption("Dự báo nồng độ PM2.5 tại hai trạm quan trắc • OpenAQ & Open-Meteo")

with st.sidebar:
    st.header("Khu vực dự báo")
    station = st.selectbox("Trạm quan trắc", list(STATIONS), format_func=lambda x: STATIONS[x]["name"])
    with st.expander("Thiết lập kỹ thuật"):
        device = st.selectbox("Thiết bị dự báo", ["cpu", "auto", "cuda"],
                              format_func=lambda x: {"cpu": "CPU", "auto": "Tự động", "cuda": "GPU (CUDA)"}[x])
        if st.button("Kiểm tra dữ liệu và checkpoint", use_container_width=True):
            missing = check_installation()
            if missing:
                st.error(f"Thiếu {len(missing)} file")
                st.code("\n".join(missing))
            else:
                st.success("Đủ 25 checkpoint và dữ liệu Test. Chưa kiểm tra inference.")
        st.caption("Chỉ dùng trọng số đã lưu. Không huấn luyện lại.")
    st.divider()
    st.markdown("**Hệ thống Multi-Agents**")
    st.caption("Thu thập → Kiểm tra → Dự báo → Phân tích → Báo cáo")
    st.caption("LangGraph điều phối các Agent, không cần API LLM.")


@st.cache_data(show_spinner=False, ttl=3600)
def get_origins(station_name, horizons):
    return available_origins(station_name, list(horizons))


def choose_model_text(key):
    return "Tự động (theo Validation)" if key == "auto" else MODELS[key]


def reference_legend():
    st.caption("Màu thể hiện mức nồng độ PM2.5 tham chiếu, không phải chỉ số AQI chính thức.")
    legend = '<div style="display:flex;flex-wrap:wrap;gap:7px;margin-bottom:.6rem">'
    for b in BANDS:
        legend += (f'<span style="background:{b.background};color:{b.color};border-radius:6px;'
                   f'padding:5px 9px;font-size:.8rem;font-weight:600">{b.interval} · {b.label}</span>')
    st.markdown(legend + '</div>', unsafe_allow_html=True)
    with st.expander("Ý nghĩa các mức nồng độ và giới hạn cảnh báo"):
        st.write(REFERENCE_NOTE)
        st.markdown(f"[Tài liệu tham chiếu: Quyết định 1459/QĐ-TCMT]({REFERENCE_URL})")
        st.caption("Đơn vị của thang màu: µg/m³. Mức thấp không đồng nghĩa an toàn tuyệt đối. "
                   "Khi cần quyết định liên quan đến sức khỏe, xem AQI chính thức của cơ quan quan trắc.")


def forecast_chart(rows, replay=False):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    valid = frame.loc[frame.prediction.notna()].copy()
    if valid.empty:
        return
    order = frame.horizon.tolist()
    x = alt.X("horizon:N", sort=order, title="Khung dự báo", axis=alt.Axis(labelAngle=0))
    y = alt.Y("prediction:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True))
    if replay:
        long = valid.melt(id_vars=["horizon", "target_text"], value_vars=["prediction", "observed"],
                          var_name="series", value_name="pm25").dropna(subset=["pm25"])
        long["series"] = long.series.map({"prediction": "Dự báo", "observed": "Quan trắc"})
        chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=x, xOffset=alt.XOffset("series:N", sort=["Dự báo", "Quan trắc"]),
            y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True)),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Dự báo", "Quan trắc"],
                                                        range=["#0F766E", "#94A3B8"]), title=None),
            tooltip=[alt.Tooltip("horizon:N", title="Khung"), alt.Tooltip("target_text:N", title="Giờ Hà Nội"),
                     alt.Tooltip("series:N", title="Loại"), alt.Tooltip("pm25:Q", title="PM2.5", format=".2f")])
    else:
        base = alt.Chart(valid).encode(x=x, y=y)
        bars = base.mark_bar(size=42, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            color=alt.Color("band:N", scale=alt.Scale(domain=[b.label for b in BANDS],
                                                      range=[b.color for b in BANDS]), legend=None),
            tooltip=[alt.Tooltip("horizon:N", title="Khung"), alt.Tooltip("target_text:N", title="Giờ Hà Nội"),
                     alt.Tooltip("prediction:Q", title="PM2.5 (µg/m³)", format=".2f"),
                     alt.Tooltip("model:N", title="Mô hình"), alt.Tooltip("status:N", title="Trạng thái")])
        labels = base.mark_text(dy=-10, fontSize=12, fontWeight="bold").encode(
            text=alt.Text("prediction:Q", format=".2f"))
        chart = bars + labels
    st.altair_chart(chart.properties(height=285), use_container_width=True)
    st.caption("Mỗi cột là một dự báo độc lập cho một giờ đích; không nội suy giữa các mốc. "
               "Ví dụ +24h là nồng độ của giờ kết thúc sau mốc 24 giờ, không phải trung bình 24 giờ tới.")


def show_downloads(s, prefix):
    with st.expander("Tải báo cáo và nhật ký Multi-Agents"):
        for message in s["trace"]:
            st.write("✓", message)
        a, b = st.columns(2)
        a.download_button("Tải CSV", s["report"]["csv"], file_name="pm25_results.csv",
                          mime="text/csv", key=prefix + "_csv", use_container_width=True)
        b.download_button("Tải báo cáo", s["report"]["text"], file_name="pm25_report.md",
                          mime="text/markdown", key=prefix + "_md", use_container_width=True)
        st.caption(f"Thư mục báo cáo: {s['report']['folder'].name}")


def display_forecast(s, prefix):
    replay = s["mode"] == "replay"
    live = s["mode"] == "live"
    p, q, a = s["payload"], s["quality"], s["analysis"]
    table = a["table"]
    origin = p["origin"] if replay else q.get("origin")
    source = {"live": "Dữ liệu API", "snapshot": "Mô phỏng lịch sử", "replay": "Hồi cứu trên Test"}[s["mode"]]
    st.divider()
    st.subheader("Kết quả dự báo PM2.5")
    st.caption(f"{STATIONS[p['station']]['name']} · {source} · Giờ Hà Nội (UTC+7)")
    if not live:
        st.info("Đây là kết quả tại mốc lịch sử, không phải tình trạng không khí hiện tại.")
    elif s["mode"] == "live":
        st.caption(f"Thu thập lúc {time_text(p['collected_at'])}. Kết quả không tự cập nhật; chạy lại để lấy dữ liệu mới.")
    rows = forecast_rows(table, s["horizon"], origin, q.get("expired_horizons", []),
                         now=pd.Timestamp.now(tz="UTC") if live else None)
    valid = [row for row in rows if row["prediction"] is not None]
    active = [row for row in valid if row["status"] == "Dự báo"]
    peak = max(active, key=lambda row: row["prediction"]) if active else None
    input_value = q.get("current_pm25") if replay else q.get("input_pm25")
    columns = st.columns(3)
    columns[0].metric("Mốc dự báo", time_text(origin, "%H:%M · %d/%m"))
    columns[1].metric("PM2.5 đầu vào", "—" if input_value is None else f"{input_value:.2f} µg/m³")
    columns[2].metric("Dự báo cao nhất", "—" if not peak else f"{peak['prediction']:.2f} µg/m³")
    if origin is not None:
        detail = f"Mốc đầy đủ: {time_text(origin)}."
        if replay:
            detail += " PM2.5 đầu vào có thể đã được điền từ quá khứ theo pipeline."
        elif "input_pm25_observed" in q:
            detail += (" Đầu vào là quan trắc." if q["input_pm25_observed"] else
                       " Đầu vào đã điền từ quan trắc trước đó (forward fill).")
        if live and "origin_age_hours" in q:
            detail += f" Độ trễ khi thu thập: {q['origin_age_hours']:.2f} giờ."
        st.caption(detail)
    if a.get("status") == "blocked":
        st.warning("Không đủ dữ liệu hợp lệ để phát hành dự báo. Xem chi tiết kỹ thuật bên dưới hoặc thử chế độ mô phỏng lịch sử.")
    elif len(active) < len(rows):
        st.warning(f"Có {len(active)}/{len(rows)} mốc dự báo còn hợp lệ trong bảng hiển thị. "
                   "Mốc thiếu hoặc đã qua được đánh dấu, không tạo số liệu thay thế.")
    st.markdown(cards_html(rows, replay=replay), unsafe_allow_html=True)
    reference_legend()
    if peak:
        st.markdown(f"**Mốc cao nhất:** {peak['horizon']} ({peak['target_text']}) – "
                    f"**{peak['prediction']:.2f} µg/m³**, mức {peak['band'].lower()} theo thang tham chiếu.")
    if replay:
        st.markdown("#### Dự báo và quan trắc thực tế")
    elif active:
        st.markdown("#### Nồng độ dự kiến theo khung giờ")
    forecast_chart(rows if not live else active, replay)
    if valid:
        view = pd.DataFrame(valid)[["hours", "target_text", "model", "prediction", "band", "status"] +
                                    (["observed", "error"] if replay else [])]
        view = view.rename(columns={"hours": "Giờ", "target_text": "Thời điểm đích (HN)", "model": "Mô hình",
                    "prediction": "Dự báo (µg/m³)", "band": "Mức tham chiếu", "status": "Trạng thái",
                    "observed": "Thực tế (µg/m³)", "error": "Sai số tuyệt đối"})
        with st.expander("Bảng số liệu chi tiết", expanded=replay):
            st.dataframe(view.round(2), hide_index=True, use_container_width=True)
    if replay:
        st.caption("Sai số tại một mốc chỉ minh họa, không đại diện cho độ chính xác chung của mô hình.")
        if not table.empty and table.get("benchmark_match", pd.Series(dtype=bool)).eq(False).any():
            st.warning("Có dự báo không khớp checkpoint benchmark trong ngưỡng đối chiếu. Kiểm tra môi trường.")
    else:
        with st.expander("Nguồn dữ liệu và chất lượng đầu vào"):
            if q["latest_pm25"] is not None:
                st.write(f"PM2.5 quan trắc mới nhất trong cửa sổ: **{q['latest_pm25']:.2f} µg/m³** "
                         f"lúc {time_text(q['latest_time'])}.")
            st.write(a["message"])
            if live:
                st.caption("Open-Meteo Forecast API (dữ liệu gần) có thể khác Archive dùng huấn luyện; "
                           "chưa xác nhận sai số dự báo khi vận hành thực tế.")
            for error in [*p["errors"], *s.get("prediction_errors", [])]:
                st.write(error)
            st.dataframe(q["summary"].round(2), hide_index=True, use_container_width=True)
            st.dataframe(q["ready_flags"].tail(24), hide_index=True, use_container_width=True)
            pm = q["clean_aq"]
            pm = pm.loc[pm.parameter.eq("pm25"), ["datetime_to_utc", "value"]].sort_values("datetime_to_utc")
            if not pm.empty:
                pm = pm.copy()
                pm["datetime_to_utc"] = pm.datetime_to_utc.dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
                st.caption("Quan trắc PM2.5 trong cửa sổ đầu vào")
                st.line_chart(pm.set_index("datetime_to_utc").rename(columns={"value": "PM2.5"}),
                              x_label="Giờ Hà Nội", y_label="PM2.5 (µg/m³)")
            st.caption("Coverage ở đây là tỷ lệ giờ có dữ liệu hợp lệ. Không lọc percentCoverage từng giờ vì benchmark chưa dùng ngưỡng này.")
    show_downloads(s, prefix)


def execute(key, signature, **kwargs):
    # Kết quả cũ không được hiển thị dưới lựa chọn mới (khác trạm/mô hình/mốc).
    st.session_state.pop(key, None)
    try:
        with st.spinner("Đang chạy Multi-Agents và nạp mô hình đã lưu…"):
            state = run(**kwargs)
        st.session_state[key] = (signature, state)
    except Exception as exc:
        st.error(f"Không thể chạy: {type(exc).__name__}: {exc}")


def show_matching_result(key, signature):
    stored = st.session_state.get(key)
    if stored is not None:
        if stored[0] == signature:
            display_forecast(stored[1], key)
        else:
            st.caption("Đã thay đổi cấu hình. Hãy chạy dự báo để xem kết quả mới.")


page = st.radio("Chức năng", ["Dự báo PM2.5", "Hồi cứu & đối chiếu", "Đánh giá mô hình"],
                horizontal=True, label_visibility="collapsed", key="dashboard_page")

if page == "Dự báo PM2.5":
    st.subheader("Dự báo nồng độ PM2.5")
    mode = st.radio("Nguồn dữ liệu", ["snapshot", "live"], horizontal=True,
                    format_func=lambda x: "Mô phỏng lịch sử" if x == "snapshot" else "API mới nhất",
                    key="forecast_mode")
    if mode == "snapshot":
        st.caption("Dùng dữ liệu raw có sẵn để chạy đầy đủ pipeline và mô hình thật; không cần Internet hay API key.")
    else:
        st.caption("Thu thập dữ liệu mới từ OpenAQ và Open-Meteo; dùng lại mô hình đã lưu, không huấn luyện lại. "
                   "Cần Internet và OPENAQ_API_KEY trên máy chủ.")
    a, b = st.columns(2)
    horizons = a.multiselect("Khung dự báo (giờ)", HORIZONS, default=HORIZONS, key="forecast_horizons")
    model = b.selectbox("Mô hình", ["auto", *MODELS], format_func=choose_model_text, key="forecast_model")
    origin = None
    if mode == "snapshot" and horizons:
        try:
            times = get_origins(station, tuple(sorted(horizons)))
            if times:
                origin = st.selectbox("Mốc lịch sử (giờ Hà Nội)", times, format_func=local, key="snapshot_origin")
            else:
                st.warning("Không có mốc Test chung cho các khung được chọn.")
        except Exception as exc:
            st.error(f"Không đọc được mốc lịch sử: {exc}")
    with st.expander("Tùy chọn nâng cao"):
        days = st.slider("Số ngày lịch sử đầu vào", 8, 14, 10, key="forecast_days",
                         help="Mô hình dùng lag đến 168 giờ và cần đủ dữ liệu lịch sử.")
        age = st.slider("Độ trễ đầu vào tối đa (giờ)", 1, 24, 6, key="forecast_age",
                        disabled=mode == "snapshot")
    signature = (mode, station, tuple(sorted(horizons)), model, origin, device, days, age)
    if st.button("Dự báo PM2.5", type="primary", use_container_width=True,
                 disabled=not horizons or (mode == "snapshot" and origin is None), key="forecast_run"):
        execute("forecast_result", signature, mode=mode, station=station, days=days, horizons=horizons,
                model=model, device=device, origin=origin, max_age_hours=age)
    show_matching_result("forecast_result", signature)

elif page == "Hồi cứu & đối chiếu":
    st.subheader("Kiểm thử tại một mốc lịch sử")
    st.caption("Chọn một mốc trong tập Test. Mô hình dự báo từ đầu vào đã chuẩn bị; sau đó hệ thống mới đối chiếu nồng độ quan trắc đích.")
    a, b = st.columns(2)
    horizons = a.multiselect("Khung dự báo (giờ)", HORIZONS, default=HORIZONS, key="replay_horizons")
    model = b.selectbox("Mô hình", ["auto", *MODELS], format_func=choose_model_text, key="replay_model")
    origin = None
    if horizons:
        try:
            times = get_origins(station, tuple(sorted(horizons)))
            if times:
                origin = st.selectbox("Mốc dự báo (giờ Hà Nội)", times, format_func=local, key="replay_origin")
            else:
                st.warning("Không có mốc chung cho các khung được chọn.")
        except Exception as exc:
            st.error(f"Không đọc được tập Test: {exc}")
    signature = (station, tuple(sorted(horizons)), model, origin, device)
    if st.button("Chạy hồi cứu", type="primary", use_container_width=True,
                 disabled=not horizons or origin is None, key="replay_run"):
        execute("replay_result", signature, mode="replay", station=station, horizons=horizons,
                origin=origin, model=model, device=device)
    show_matching_result("replay_result", signature)

else:
    st.subheader("So sánh 5 mô hình đã huấn luyện")
    st.caption("Kết quả trên tập Test chung cho từng khung. Persistence là dự báo cơ sở để so sánh, không phải mô hình huấn luyện thứ sáu.")
    try:
        a, b, c = st.columns(3)
        h = a.selectbox("Khung dự báo (giờ)", HORIZONS)
        scope = b.radio("Phạm vi", ["all", station], format_func=lambda x: "Cả hai trạm" if x=="all" else "Trạm đã chọn")
        metric = c.selectbox("Độ đo", ["RMSE", "MAE", "R2", "sMAPE"])
        path = RESULTS / "test_metrics_overall.csv"
        metrics = pd.read_csv(path if scope == "all" else RESULTS / "test_metrics_by_station.csv")
        part = metrics.loc[metrics.forecast_hours.eq(h) & metrics.station_name.eq(scope)].copy()
        if part.empty:
            st.warning("Chưa có kết quả cho lựa chọn này.")
        else:
            part = part.sort_values(metric, ascending=metric != "R2")
            trained = part.loc[part.model.ne("Persistence")]
            best = trained.iloc[0]
            recommended = pd.read_csv(RESULTS / "recommended_models_by_validation.csv")
            rec = recommended.loc[recommended.forecast_hours.eq(h)].iloc[0]
            a, b, c = st.columns(3)
            a.metric(f"Tốt nhất trên Test ({metric})", best.model)
            b.metric(metric + " của mô hình tốt nhất", f"{best[metric]:.4f}")
            c.metric("Mô hình mặc định (Validation)", rec.model)
            st.caption(f"{int(part.num_samples.iloc[0]):,} mẫu chung. Mô hình mặc định được chọn từ Validation, không chọn theo Test.")
            part["group"] = part.model.map(lambda name: "Baseline" if name == "Persistence" else "Mô hình")
            chart = alt.Chart(part).mark_bar(cornerRadiusEnd=5).encode(
                y=alt.Y("model:N", sort=part.model.tolist(), title=None),
                x=alt.X(metric + ":Q", title={"RMSE":"RMSE (µg/m³)", "MAE":"MAE (µg/m³)", "R2":"R²", "sMAPE":"sMAPE (%)"}[metric]),
                color=alt.Color("group:N", scale=alt.Scale(domain=["Mô hình", "Baseline"],
                                                           range=["#0F766E", "#9CA3AF"]), legend=None),
                tooltip=[alt.Tooltip("model:N", title="Mô hình"), alt.Tooltip(metric+":Q", format=".4f")])
            st.altair_chart(chart.properties(height=280), use_container_width=True)
            shown_cols = ["model", "num_samples", "MAE", "RMSE", "R2", "sMAPE"]
            if "RMSE_improvement_percent" in part:
                shown_cols.append("RMSE_improvement_percent")
            st.dataframe(part[shown_cols].rename(columns={"model":"Mô hình", "num_samples":"Số mẫu",
                "R2":"R²", "sMAPE":"sMAPE (%)", "RMSE_improvement_percent":"Cải thiện RMSE (%)"}).round(4),
                hide_index=True, use_container_width=True)
        with st.expander("Cách đọc các độ đo"):
            st.write("**MAE:** sai số tuyệt đối trung bình (µg/m³); càng nhỏ càng tốt.")
            st.write("**RMSE:** căn sai số bình phương trung bình (µg/m³); nhạy với sai số lớn; càng nhỏ càng tốt.")
            st.write("**R²:** mức giải thích biến thiên; càng gần 1 càng tốt, có thể âm.")
            st.write("**sMAPE:** sai số phần trăm tuyệt đối đối xứng (%); càng nhỏ càng tốt.")
            st.caption("Không gọi R² hay 100 − sMAPE là tỷ lệ dự báo chính xác. Các độ đo Test không bảo đảm sai số thời gian thực.")
        with st.expander("Mô hình được chọn theo Validation cho cả 5 khung"):
            rec_all = pd.read_csv(RESULTS / "recommended_models_by_validation.csv")
            st.dataframe(rec_all.round(4), hide_index=True, use_container_width=True)
        st.download_button("Tải kết quả Test tổng hợp", path.read_bytes(),
                           file_name="test_metrics_overall.csv", mime="text/csv")
    except Exception as exc:
        st.error(f"Không đọc được benchmark: {type(exc).__name__}: {exc}")
