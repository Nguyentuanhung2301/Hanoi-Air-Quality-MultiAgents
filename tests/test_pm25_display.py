"""Tests for the display and export layer; no API, model fitting or inference."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from demo_agents.common import HORIZONS, RESULTS
from demo_agents.pm25_display import BANDS, UNKNOWN, pm25_band, forecast_rows, cards_html
from demo_agents.report_agent import make_report


class TestPM25Display(unittest.TestCase):
    def test_band_bounds(self):
        checks = [(0, 0), (25, 0), (25.01, 1), (50, 1), (50.01, 2),
                  (80, 2), (80.01, 3), (150, 3), (150.01, 4),
                  (250, 4), (250.01, 5), (1000, 5)]
        for value, index in checks:
            with self.subTest(value=value):
                self.assertEqual(pm25_band(value), BANDS[index])
        for value in (None, -1, float("nan"), float("inf"), "", pd.NA):
            self.assertEqual(pm25_band(value), UNKNOWN)

    def real_benchmark_replay(self):
        """Select one actual common-Test origin for all five horizons from saved project files."""
        frames = {h: pd.read_csv(RESULTS / "comparison" / f"{h}h_test_predictions.csv") for h in HORIZONS}
        rec = pd.read_csv(RESULTS / "recommended_models_by_validation.csv").set_index("forecast_hours")
        station = "giai_phong"
        shared = None
        for frame in frames.values():
            times = set(frame.loc[frame.station_name.eq(station), "datetime_to_utc"])
            shared = times if shared is None else shared & times
        origin = pd.Timestamp(max(shared))
        records = []
        for h, frame in frames.items():
            row = frame.loc[frame.station_name.eq(station) &
                            frame.datetime_to_utc.eq(str(origin))].iloc[0]
            name = rec.loc[h, "model"]
            pred, observed = float(row[name]), float(row.actual_pm25)
            records.append({"forecast_hours": h, "model": name,
                            "target_utc": pd.Timestamp(row.target_datetime_utc),
                            "predicted_pm25": pred, "actual_pm25": observed,
                            "absolute_error": abs(pred - observed),
                            "input_pm25": float(row.pm25_persistence)})
        return origin, pd.DataFrame(records)

    def test_real_benchmark_cards(self):
        origin, table = self.real_benchmark_replay()
        rows = forecast_rows(table, HORIZONS, origin)
        self.assertEqual([r["hours"] for r in rows], HORIZONS)
        for row, (_, src) in zip(rows, table.iterrows()):
            self.assertEqual(row["prediction"], src.predicted_pm25)
            self.assertEqual(row["observed"], src.actual_pm25)
            self.assertAlmostEqual(row["error"], src.absolute_error)
            self.assertEqual(row["target"] - origin, pd.Timedelta(hours=row["hours"]))
        html = cards_html(rows, replay=True)
        self.assertEqual(html.count('class="pm-card"'), 5)
        self.assertIn("Thực tế", html)
        self.assertIn("Sai số", html)

    def test_missing_or_elapsed_not_fabricated(self):
        origin = pd.Timestamp("2026-11-16T01:00:00Z")
        table = pd.DataFrame([{"forecast_hours": 3, "model": "GRU",
                               "target_utc": origin + pd.Timedelta(hours=3), "predicted_pm25": 33.5}])
        rows = forecast_rows(table, [1, 3, 6], origin, expired=[1])
        self.assertIsNone(rows[0]["prediction"])
        self.assertEqual(rows[0]["status"], "Mốc đã qua")
        self.assertEqual(rows[1]["prediction"], 33.5)
        self.assertIsNone(rows[2]["prediction"])
        self.assertEqual(rows[2]["status"], "Chưa có dự báo")
        rows = forecast_rows(table, [3], origin, now=origin + pd.Timedelta(hours=4))
        self.assertEqual(rows[0]["status"], "Mốc đã qua")
        self.assertIn("Mốc đã qua", cards_html(rows))

    def test_blocked_empty_result(self):
        table = pd.DataFrame(columns=["forecast_hours", "model", "predicted_pm25"])
        rows = forecast_rows(table, HORIZONS)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["prediction"] is None and r["target_text"] == "—" for r in rows))

    def test_invalid_and_html_escaping(self):
        table = pd.DataFrame([{"forecast_hours": 1, "predicted_pm25": -5, "model": "<script>"}])
        rows = forecast_rows(table, [1])
        self.assertIsNone(rows[0]["prediction"])
        html = cards_html(rows)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_export_with_band_without_changing_model_results(self):
        origin, table = self.real_benchmark_replay()
        original = table.copy()
        state = {"mode": "replay", "payload": {"station": "giai_phong", "origin": origin},
                 "analysis": {"message": "Hồi cứu", "table": table}, "trace": []}
        with tempfile.TemporaryDirectory() as folder:
            with patch("demo_agents.report_agent.DEMO_REPORTS", Path(folder)):
                report = make_report(state)
            result = pd.read_csv(io.BytesIO(report["csv"]))
            self.assertEqual(result.pm25_reference_level.tolist(),
                             [pm25_band(x).label for x in table.predicted_pm25])
            self.assertEqual(len(result), 5)
            self.assertIn("không phải ngưỡng an toàn", report["text"])
            self.assertTrue((report["folder"] / "results.csv").is_file())
        pd.testing.assert_frame_equal(table, original)


if __name__ == "__main__":
    unittest.main()
