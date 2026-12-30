"""Kiểm thử parity bằng raw lịch sử của chính đồ án.

Mỗi trạm lấy 3 origin trong giao mẫu Test của 5 horizon. So khớp ML từng
horizon, DL từng checkpoint scaler. Tùy chọn chạy cả 25 checkpoint và
so dự báo benchmark. Không huấn luyện lại, không sửa data/processed.
"""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .common import STATIONS,HORIZONS,MODELS,benchmark,DEMO_REPORTS,stamp
from .data_collection_agent import collect_historical_snapshot,available_origins,collect_replay
from .data_quality_agent import check_live
from .live_features import build_live_features,inputs_for
from .forecast_agent import check_config,saved_replay_value

def verify(models=False,device="cpu",rf_only=False):
    b=benchmark(); cfg=b.load_config()
    rows=[]; preds=[]
    with tempfile.TemporaryDirectory() as temp:
        for station in STATIONS:
            times=available_origins(station,HORIZONS)
            if len(times)<3: raise ValueError("Thiếu mốc chung Test.")
            for i in sorted({0,len(times)//2,len(times)-1}):
                origin=times[i]
                p=collect_historical_snapshot(station,origin,10,Path(temp)/f"{station}_{i}")
                q=check_live(p)
                df=build_live_features(p,q)
                replay=collect_replay(station,origin,HORIZONS)
                for h in HORIZONS:
                    r=replay["rows"][h]
                    Xml=b.load_ml_common(h,"test",cfg["ml_features"],r)
                    Xdl=b.load_dl_common(h,"test",cfg,r)
                    ml,_=inputs_for(df,origin,"random_forest",h,cfg)
                    delta=float(np.max(np.abs(ml.to_numpy(float)-Xml.to_numpy(float))))
                    passed=bool(np.allclose(ml.to_numpy(float),Xml.to_numpy(float),atol=1e-7,rtol=1e-7))
                    rows.append({"station":station,"origin":origin,"horizon":h,"input":"ML (39 features)",
                                 "max_abs_delta":delta,"pass":passed})
                    for key in b.DL_MODELS:
                        _,dl=inputs_for(df,origin,key,h,cfg)
                        delta=float(np.max(np.abs(dl-Xdl)))
                        rows.append({"station":station,"origin":origin,"horizon":h,"input":key+" (24×24)",
                                     "max_abs_delta":delta,"pass":bool(np.allclose(dl,Xdl,atol=2e-5,rtol=1e-6))})
                    # Mỗi checkpoint / trạm chỉ inference tại origin mới nhất để thời gian test ngắn.
                    if (models or rf_only) and i==0:
                        for key in (["random_forest"] if rf_only else MODELS):
                            try:
                                info=check_config(b,key,h,cfg)
                                x,d=inputs_for(df,origin,key,h,cfg)
                                dev=b.get_device(device) if key in b.DL_MODELS else None
                                out=float(b.predict_checkpoint(key,h,cfg,info,x,d,dev)[0])
                                expected=saved_replay_value(h,key,r)
                                preds.append({"station":station,"origin":origin,"horizon":h,"model":key,
                                     "pred":out,"benchmark":expected,"max_abs_delta":abs(out-expected),
                                     "pass":bool(np.isclose(out,expected,rtol=1e-5,atol=0.02)),"error":""})
                            except Exception as e:
                                preds.append({"station":station,"origin":origin,"horizon":h,"model":key,
                                     "pass":False,"error":f"{type(e).__name__}: {e}"})
            print(f"Đã đối chiếu đặc trưng: {station}",flush=True)
    folder=DEMO_REPORTS/"verification"/stamp(); folder.mkdir(parents=True,exist_ok=False)
    table=pd.DataFrame(rows)
    table.to_csv(folder/"feature_parity.csv",index=False,encoding="utf-8-sig")
    print(f"FEATURE PARITY: {int(table['pass'].sum())}/{len(table)} | max delta {table.max_abs_delta.max():.8g}")
    if preds:
        t=pd.DataFrame(preds)
        t.to_csv(folder/"model_parity.csv",index=False,encoding="utf-8-sig")
        print(f"MODEL PARITY: {int(t['pass'].sum())}/{len(t)}")
        if not t["pass"].all(): print(t.loc[~t["pass"]].to_string(index=False))
    print("BÁO CÁO KIỂM THỬ:",folder)
    if not table["pass"].all() or (preds and not pd.DataFrame(preds)["pass"].all()):
        raise RuntimeError("Kiểm thử có sai khác/lỗi, xem CSV.")
    return table,pd.DataFrame(preds)

if __name__=="__main__":
    verify()
