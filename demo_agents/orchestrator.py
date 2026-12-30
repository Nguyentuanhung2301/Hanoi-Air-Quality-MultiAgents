"""Luồng Multi-Agents dùng LangGraph; CLI dùng được không cần LLM API."""
import argparse
from typing import Any, TypedDict
from .common import STATIONS, HORIZONS, MODELS, check_installation
from .data_collection_agent import collect_replay, collect_live, collect_historical_snapshot, available_origins
from .data_quality_agent import check_replay, check_live
from .forecast_agent import forecast_replay, prepare_live, forecast_live
from .analysis_agent import analyze_replay, analyze_live
from .report_agent import make_report

class State(TypedDict, total=False):
    mode: str
    station: str
    horizon: list[int]
    origin: Any
    model: str
    device: str
    days: int
    max_age_hours: int
    prediction_errors: list[str]
    trace: list[str]
    payload: Any
    quality: Any
    forecast: Any
    analysis: Any
    report: Any

def logged(state, text, **updates):
    return {**updates,"trace":[*state.get("trace",[]),text]}

def collection_node(s):
    if s["mode"]=="replay":
        payload=collect_replay(s["station"],s.get("origin"),s["horizon"])
    elif s["mode"]=="snapshot":
        origin=s.get("origin")
        if origin is None:
            times=available_origins(s["station"],s["horizon"])
            if not times: raise ValueError("Không có mốc demo hợp lệ.")
            origin=times[0]
        payload=collect_historical_snapshot(s["station"],origin,s["days"])
    else:
        payload=collect_live(s["station"],s["days"])
    return logged(s,"Data Collection Agent: đã lấy dữ liệu nguồn.",payload=payload)

def quality_node(s):
    q=check_replay(s["payload"]) if s["mode"]=="replay" else check_live(s["payload"])
    if s["mode"]!="replay":
        q=prepare_live(s["payload"],q,s["horizon"],s["model"],s["max_age_hours"],
                       exact=s["payload"]["end"] if s["mode"]=="snapshot" else None)
    note=q["message"]+((" "+q["forecast_reason"]) if s["mode"]!="replay" else "")
    return logged(s,"Data Quality Agent: "+note,quality=q)

def route_after_quality(s):
    ready=s["quality"]["ok"] if s["mode"]=="replay" else s["quality"]["forecast_ready"]
    return "forecast" if ready else "analysis"

def forecast_node(s):
    if s["mode"]=="replay":
        p=forecast_replay(s["payload"],s["model"],s["device"]); errors=[]
    else:
        p,errors=forecast_live(s["payload"],s["quality"],s["device"])
    return logged(s,f"Forecast Agent: {len(p)} dự báo từ checkpoint; {len(errors)} lỗi.",forecast=p,prediction_errors=errors)

def analysis_node(s):
    if s["mode"]=="replay":
        a=analyze_replay(s["payload"],s["forecast"])
    else:
        a=analyze_live(s["payload"],s["quality"],s.get("forecast"),s.get("prediction_errors",[]))
    return logged(s,"Analysis Agent: đã phân tích và xác định trạng thái phát hành.",analysis=a)

def report_node(s):
    report = make_report(s)
    return logged(s,"Report Agent: đã lưu CSV/Markdown.",report=report)

def build_graph():
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(State)
    for name,fn in [("collection",collection_node),("quality",quality_node),
                    ("forecast",forecast_node),("analysis",analysis_node),("report",report_node)]:
        g.add_node(name,fn)
    g.add_edge(START,"collection")
    g.add_edge("collection","quality")
    g.add_conditional_edges("quality",route_after_quality,{"forecast":"forecast","analysis":"analysis"})
    g.add_edge("forecast","analysis")
    g.add_edge("analysis","report")
    g.add_edge("report",END)
    return g.compile()

def run(mode="replay",station="giai_phong",horizons=None,origin=None,model="auto",
        device="cpu",days=10,engine="langgraph",max_age_hours=6):
    chosen = sorted(set(HORIZONS if horizons is None else horizons))
    if mode not in ("replay","live","snapshot") or station not in STATIONS:
        raise ValueError("Chế độ hoặc trạm không hợp lệ.")
    if not chosen or not set(chosen)<=set(HORIZONS):
        raise ValueError("Chọn ít nhất một horizon hợp lệ.")
    if model not in ["auto",*MODELS] or device not in ("cpu","auto","cuda"):
        raise ValueError("Lựa chọn mô hình hoặc device không hợp lệ.")
    if not 1<=max_age_hours<=24: raise ValueError("Độ trễ phải trong 1–24 giờ.")
    if mode!="replay" and not 8<=days<=14: raise ValueError("Cần 8–14 ngày dữ liệu.")
    s = State(mode=mode,station=station,horizon=chosen,origin=origin,model=model,
              device=device,days=days,max_age_hours=max_age_hours,trace=[])
    if engine=="langgraph":
        return build_graph().invoke(s)
    if engine!="sequential":
        raise ValueError("Engine không hợp lệ.")
    # Cùng business logic; dùng khi kiểm tra hoặc chưa cài LangGraph.
    for node in (collection_node,quality_node):
        s.update(node(s))
    if route_after_quality(s)=="forecast":
        s.update(forecast_node(s))
    for node in (analysis_node,report_node):
        s.update(node(s))
    return s

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--verify-pipeline",action="store_true",help="Đối chiếu raw → đặc trưng với dữ liệu Test, không train")
    p.add_argument("--verify-models",action="store_true",help="Đối chiếu 25 checkpoint trên mẫu Test, không train")
    p.add_argument("--mode",choices=["replay","live","snapshot"],default="replay")
    p.add_argument("--station",choices=list(STATIONS),default="giai_phong")
    p.add_argument("--horizons",nargs="+",type=int,default=HORIZONS)
    p.add_argument("--origin",help="YYYY-MM-DD HH:MM (giờ Hà Nội) hoặc ISO timezone")
    p.add_argument("--model",choices=["auto",*MODELS],default="auto")
    p.add_argument("--device",choices=["cpu","auto","cuda"],default="cpu")
    p.add_argument("--days",type=int,default=10)
    p.add_argument("--max-age-hours",type=int,default=6)
    p.add_argument("--engine",choices=["langgraph","sequential"],default="langgraph")
    a = p.parse_args()
    if a.check:
        missing=check_installation()
        if missing:
            print("THIẾU FILE:\n"+"\n".join(missing))
            raise SystemExit(1)
        print("OK: đủ 25 checkpoint, cấu hình và dữ liệu kiểm thử. (Chưa thử inference.)")
        return
    if a.verify_pipeline or a.verify_models:
        from .verify_pipeline import verify
        verify(models=a.verify_models, device=a.device)
        return
    s = run(a.mode,a.station,a.horizons,a.origin,a.model,a.device,a.days,a.engine,a.max_age_hours)
    print("\n".join(s["trace"]))
    print(s["analysis"]["message"])
    print(s["analysis"]["table"].round(4).to_string(index=False))
    print("BÁO CÁO:",s["report"]["folder"])

if __name__=="__main__":
    main()
