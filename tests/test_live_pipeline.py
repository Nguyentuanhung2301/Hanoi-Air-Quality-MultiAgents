"""Kiểm thử điều phối khi API giả lập bằng raw của đồ án.
Run: python -m unittest discover -s tests -v
Không có API key, không request API, không train.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from demo_agents.data_collection_agent import collect_historical_snapshot, available_origins
from demo_agents.orchestrator import run

class TestLivePipeline(unittest.TestCase):
    def fixture(self, folder, age=0, empty=False):
        origin=available_origins("nhan_chinh",[1,3,6,12,24])[0]
        p=collect_historical_snapshot("nhan_chinh",origin,10,Path(folder))
        p["snapshot_type"]="live"  # Chỉ test nhánh logic, không phải API thật.
        p["collected_at"]=origin+pd.Timedelta(hours=age)
        p["weather_source"]="MOCK — raw archive"
        if empty:
            p["aq"]=p["aq"].iloc[:0].copy()
            p["weather"]=p["weather"].iloc[:0].copy()
        return p

    def test_missing_blocks_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.fixture(tmp,empty=True)
            with patch("demo_agents.orchestrator.collect_live",return_value=p), patch(
                "demo_agents.orchestrator.forecast_live",side_effect=AssertionError("Không được inference khi thiếu đầu vào")):
                state=run(mode="live",station="nhan_chinh",model="random_forest",engine="langgraph")
            self.assertEqual(state["analysis"]["status"],"blocked")
            self.assertNotIn("forecast", state)
            self.assertTrue(state["report"]["folder"].is_dir())

    def test_expired_horizons_not_issued(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=self.fixture(tmp,age=2)
            with patch("demo_agents.orchestrator.collect_live",return_value=p):
                state=run(mode="live",station="nhan_chinh",model="random_forest",horizons=[1,3],engine="langgraph")
            self.assertEqual(state["quality"]["expired_horizons"],[1])
            self.assertEqual(state["forecast"].forecast_hours.tolist(),[3])
            self.assertEqual(state["analysis"]["status"],"partial")

    def test_raw_to_model_through_langgraph(self):
        state=run(mode="snapshot",station="nhan_chinh",model="random_forest",horizons=[1],engine="langgraph")
        self.assertEqual(state["analysis"]["status"],"forecast")
        self.assertEqual(len(state["forecast"]),1)
        self.assertEqual(len(state["trace"]),5)
        self.assertFalse(any(c.startswith("target_pm25_") for c in state["quality"]["features"].columns))

if __name__=="__main__":
    unittest.main()
