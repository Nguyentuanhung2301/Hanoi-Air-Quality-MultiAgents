"""Streamlit dashboard. Run: python -m streamlit run demo_app.py"""
import pandas as pd
import streamlit as st
from demo_agents.common import (HORIZONS, MODELS, STATIONS, RESULTS, FIGURES,
                                check_installation, local)
from demo_agents.data_collection_agent import available_origins
from demo_agents.orchestrator import run

st.set_page_config(page_title="Dự báo PM2.5 Hà Nội",page_icon="🌿",layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1300px; padding-top: 2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.25); border-radius:12px;padding:14px;}
[data-testid="stSidebar"] {border-right:1px solid rgba(128,128,128,.2);}
</style>
""",unsafe_allow_html=True)

st.title("Dự báo chất lượng không khí Hà Nội")
st.caption("Multi-Agents · OpenAQ + Open-Meteo · Nồng độ PM2.5 (µg/m³)")
with st.sidebar:
    st.header("Cấu hình")
    if st.button("Kiểm tra file dự án",use_container_width=True):
        missing = check_installation()
        if missing:
            st.error(f"Thiếu {len(missing)} file")
            st.code("\n".join(missing))
        else:
            st.success("Đủ 25 checkpoint và dữ liệu Test.")
    station = st.selectbox("Trạm quan trắc",list(STATIONS),format_func=lambda x:STATIONS[x]["name"])
    device = st.selectbox("Thiết bị dự báo",["cpu","auto","cuda"],format_func=lambda x:{"cpu":"CPU","auto":"Tự động","cuda":"GPU (CUDA)"}[x])
    st.caption("Chỉ nạp mô hình đã lưu. Không huấn luyện lại.")
    st.divider()
    st.markdown("**Luồng xử lý**")
    st.text("Collection → Quality → Forecast\n→ Analysis → Report")
    st.caption("LangGraph điều phối. Không cần API LLM.")

def show_trace(s):
    with st.expander("Nhật ký thực thi các Agent"):
        for message in s["trace"]:
            st.write("✓",message)

def downloads(s,prefix="replay"):
    a,b=st.columns(2)
    a.download_button("Tải kết quả CSV",s["report"]["csv"],file_name="pm25_results.csv",
                      mime="text/csv",use_container_width=True,key=prefix+"_csv")
    b.download_button("Tải báo cáo Markdown",s["report"]["text"],file_name="pm25_report.md",
                      mime="text/markdown",use_container_width=True,key=prefix+"_md")
    st.caption(f"Đã lưu trên máy: {s['report']['folder']}")

live_tab, replay_tab, benchmark_tab = st.tabs(["Dự báo API / mô phỏng","Dự báo hồi cứu","Đánh giá mô hình"])

with replay_tab:
    st.subheader("Chạy mô hình trên tập Test")
    st.info("Chọn mốc dự báo trong dữ liệu kiểm thử đã có. Hệ thống tính lại dự báo từ checkpoint, sau đó đối chiếu quan trắc thực tế. Đây không phải dự báo trực tiếp tại thời điểm hiện tại.")
    c1,c2=st.columns(2)
    horizons=c1.multiselect("Khung thời gian dự báo (giờ)",HORIZONS,default=HORIZONS)
    choice=c2.selectbox("Mô hình",["auto",*MODELS],
                         format_func=lambda x:"Tự động – Validation RMSE" if x=="auto" else MODELS[x])
    try:
        times=available_origins(station,horizons) if horizons else []
        if not times:
            st.warning("Không có mốc chung cho các khung đã chọn.")
        else:
            origin=st.selectbox("Mốc phát hành dự báo (giờ Hà Nội)",times,
                                format_func=local)
            if st.button("Chạy dự báo",type="primary",use_container_width=True):
                try:
                    with st.spinner("Đang chạy các Agent và nạp checkpoint…"):
                        st.session_state["replay_result"]=run(station=station,horizons=horizons,
                              origin=origin,model=choice,device=device)
                except Exception as e:
                    st.session_state.pop("replay_result",None)
                    st.error(f"Không chạy được: {type(e).__name__}: {e}")
    except Exception as e:
        st.error(f"Không đọc được tập Test: {type(e).__name__}: {e}")
    s=st.session_state.get("replay_result")
    if s:
        p=s["payload"]; d=s["analysis"]["table"].sort_values("forecast_hours")
        st.divider()
        st.caption(f"Kết quả của lần chạy gần nhất · {STATIONS[p['station']]['name']} · {local(p['origin'])}")
        a,b,c=st.columns(3)
        a.metric("PM2.5 đầu vào",f"{d.input_pm25.iloc[0]:.2f} µg/m³")
        b.metric("PM2.5 dự báo cao nhất",f"{d.predicted_pm25.max():.2f} µg/m³")
        c.metric("Số khung dự báo",str(len(d)))
        chart=d[["forecast_hours","predicted_pm25","actual_pm25"]].copy()
        chart=pd.concat([pd.DataFrame({"forecast_hours":[0],"predicted_pm25":[d.input_pm25.iloc[0]],
                                       "actual_pm25":[d.input_pm25.iloc[0]]}),chart],ignore_index=True)
        st.line_chart(chart.set_index("forecast_hours").rename(columns={
            "predicted_pm25":"Dự báo","actual_pm25":"Quan trắc đích"}),x_label="Giờ sau mốc phát hành",
            y_label="PM2.5 (µg/m³)")
        st.caption("Mốc 0 là PM2.5 đầu vào có thể đã điền từ quá khứ; đường nối chỉ để quan sát xu hướng, không phải dự báo từng giờ.")
        view=d[["forecast_hours","model","target_utc","predicted_pm25","actual_pm25",
                "absolute_error","trend","benchmark_match"]].copy()
        view["target_utc"]=view.target_utc.map(local)
        view=view.rename(columns={"forecast_hours":"Giờ","model":"Mô hình","target_utc":"Thời điểm đích (HN)",
                  "predicted_pm25":"Dự báo","actual_pm25":"Thực tế","absolute_error":"Sai số tuyệt đối",
                  "trend":"Xu hướng","benchmark_match":"Khớp benchmark"})
        st.dataframe(view.round(3),hide_index=True,use_container_width=True)
        st.write(s["analysis"]["message"])
        st.caption("Sai số của một mốc không đại diện độ chính xác chung. Kết quả benchmark xem ở tab bên cạnh.")
        show_trace(s); downloads(s)

with benchmark_tab:
    st.subheader("So sánh kết quả mô hình đã huấn luyện")
    try:
        h=st.select_slider("Khung dự báo",options=HORIZONS,value=1)
        path=RESULTS/"test_metrics_overall.csv"
        metrics=pd.read_csv(path)
        part=metrics.loc[metrics.forecast_hours.eq(h)].sort_values("RMSE")
        st.dataframe(part[["model","num_samples","MAE","RMSE","R2","sMAPE","RMSE_improvement_percent"]].round(4),
                     hide_index=True,use_container_width=True)
        st.bar_chart(part.set_index("model")["RMSE"],y_label="RMSE (µg/m³)")
        st.markdown("**Kết quả riêng theo trạm**")
        station_metrics=pd.read_csv(RESULTS/"test_metrics_by_station.csv")
        st.dataframe(station_metrics.loc[station_metrics.forecast_hours.eq(h)&station_metrics.station_name.eq(station),
                       ["model","num_samples","MAE","RMSE","R2","sMAPE"]].sort_values("RMSE").round(4),
                     hide_index=True,use_container_width=True)
        fig=FIGURES/f"comparison_{h}h.png"
        if fig.is_file():
            st.image(str(fig),caption=f"Biểu đồ benchmark {h}h",use_container_width=True)
        rec=pd.read_csv(RESULTS/"recommended_models_by_validation.csv")
        st.markdown("**Mô hình mặc định chọn theo Validation (không chọn theo Test)**")
        st.dataframe(rec.round(4),hide_index=True,use_container_width=True)
        st.download_button("Tải bảng Test tổng hợp",path.read_bytes(),file_name="test_metrics_overall.csv",mime="text/csv")
    except Exception as e:
        st.error(f"Không đọc được benchmark: {type(e).__name__}: {e}")

with live_tab:
    st.subheader("Dự báo bằng pipeline dữ liệu theo giờ")
    live_mode=st.radio("Nguồn dữ liệu",["live","snapshot"],format_func=lambda x:
               "API mới nhất (cần Internet và OpenAQ API key)" if x=="live" else
               "Mô phỏng raw lịch sử (không cần API key)",horizontal=True)
    if live_mode=="live":
        st.info("Hệ thống chỉ dự báo khi có mốc đầu vào hợp lệ. Open-Meteo Forecast API (past_days) có thể khác dữ liệu Archive dùng huấn luyện. Không phát hành khung giờ đã qua.")
    else:
        st.warning("Bản mô phỏng xử lý raw lịch sử đến mốc được chọn, gọi checkpoint thật, không dùng nhãn tương lai. Không gọi đây là dự báo hiện tại.")
    a,b,c=st.columns([1,1,1])
    lh=a.multiselect("Khung dự báo (giờ)",HORIZONS,default=HORIZONS,key="live_h")
    lm=b.selectbox("Thuật toán",["auto",*MODELS],format_func=lambda x:
                    "Tự động – Validation RMSE" if x=="auto" else MODELS[x],key="live_m")
    days=c.slider("Số ngày lịch sử đầu vào",8,14,10,key="live_days",
                  help="Lag 168 giờ và forward fill cần cửa sổ đủ dài.")
    age=6; snapshot_origin=None
    if live_mode=="live":
        age=st.slider("Độ trễ đầu vào tối đa (giờ so với lúc thu thập)",1,24,6)
    elif lh:
        try:
            candidates=available_origins(station,lh)
            if candidates: snapshot_origin=st.selectbox("Mốc mô phỏng (giờ Hà Nội)",candidates,format_func=local,key="live_origin")
            else: st.warning("Không có mốc Test chung.")
        except Exception as e:
            st.error(f"Không đọc được mốc Test: {e}")
    if st.button("Chạy toàn bộ Multi-Agents",type="primary",use_container_width=True,
                 disabled=not lh or (live_mode=="snapshot" and snapshot_origin is None)):
        try:
            with st.spinner("Đang lấy dữ liệu, kiểm tra, tạo đặc trưng và dự báo…"):
                st.session_state["live_result"]=run(mode=live_mode,station=station,days=days,
                   horizons=lh,model=lm,device=device,origin=snapshot_origin,max_age_hours=age)
        except Exception as e:
            st.session_state.pop("live_result",None)
            st.error(f"Không chạy được: {type(e).__name__}: {e}")
    s=st.session_state.get("live_result")
    if s:
        p=s["payload"]; q=s["quality"]; d=s["analysis"]["table"]
        st.divider()
        st.caption(f"Lần chạy gần nhất · {STATIONS[p['station']]['name']} · {p['snapshot_type']} · kết thúc {local(p['end'])}")
        a,b,c=st.columns(3)
        a.metric("PM2.5 quan trắc gần nhất",
                 "Chưa có" if q["latest_pm25"] is None else f"{q['latest_pm25']:.2f} µg/m³")
        b.metric("Khung đã phát hành",len(d))
        c.metric("Độ trễ đầu vào",f"{q['origin_age_hours']:.2f}h" if "origin_age_hours" in q else "N/A")
        if s["analysis"]["status"]=="blocked":
            st.warning(s["analysis"]["message"])
            st.info("Có thể đổi thuật toán, tăng cửa sổ dữ liệu hoặc chuyển sang mô phỏng raw lịch sử. Không tự điền thêm dữ liệu thiếu.")
        else:
            if s["analysis"]["status"]=="partial": st.warning(s["analysis"]["message"])
            else: st.success(s["analysis"]["message"])
            chart=d[["forecast_hours","predicted_pm25"]].sort_values("forecast_hours")
            chart=pd.concat([pd.DataFrame({"forecast_hours":[0],"predicted_pm25":[q["input_pm25"]]}),
                             chart],ignore_index=True)
            st.line_chart(chart.set_index("forecast_hours").rename(columns={"predicted_pm25":"PM2.5 (µg/m³)"}),
                         x_label="Giờ sau mốc dự báo",y_label="PM2.5 (µg/m³)")
            st.caption("Đường nối chỉ minh họa các mốc đã dự báo, không nội suy thành dự báo từng giờ.")
            view=d[["forecast_hours","model","target_utc","predicted_pm25","trend"]].copy()
            view["target_utc"]=view.target_utc.map(local)
            view=view.rename(columns={"forecast_hours":"Giờ","model":"Mô hình","target_utc":"Giờ đích (HN)",
                  "predicted_pm25":"PM2.5 (µg/m³)","trend":"Xu hướng"})
            st.dataframe(view.round(3),hide_index=True,use_container_width=True)
        errors=[*p["errors"],*s.get("prediction_errors",[])]
        if errors:
            with st.expander("Lỗi API / inference"):
                for e in errors: st.write(e)
        pm=q["clean_aq"]
        pm=pm.loc[pm.parameter.eq("pm25"),["datetime_to_utc","value"]].sort_values("datetime_to_utc")
        if not pm.empty:
            st.markdown("**Quan trắc PM2.5 trong cửa sổ đầu vào**")
            pm["datetime_to_utc"]=pm.datetime_to_utc.dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
            pm=pm.rename(columns={"datetime_to_utc":"Thời gian (HN)","value":"PM2.5"})
            st.line_chart(pm.set_index("Thời gian (HN)"),y_label="PM2.5 (µg/m³)")
        with st.expander("Báo cáo chất lượng dữ liệu và điều kiện đầu vào"):
            st.dataframe(q["summary"].round(2),hide_index=True,use_container_width=True)
            st.dataframe(q["ready_flags"].tail(24),hide_index=True,use_container_width=True)
            st.caption("Coverage = tỷ lệ giờ có giá trị hợp lệ, không phải percentCoverage trong một giờ. Cờ nguồn được lưu, chưa lọc theo ngưỡng coverage vì benchmark chưa dùng ngưỡng này.")
        st.caption(f"Snapshot: {p['folder']}")
        show_trace(s); downloads(s,"live")
