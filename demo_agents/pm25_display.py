"""Display-only helpers. No inference, training, AQI calculation or interpolation."""
from dataclasses import dataclass
from html import escape
import math
import pandas as pd
from .common import TZ, utc

REFERENCE_URL = "https://cem.gov.vn/storage/news_file_attach/QD%201459%20TCMT%20ngay%2012.11.2019%20AQI.pdf"
REFERENCE_NOTE = (
    "Các mốc 25, 50, 80, 150 và 250 µg/m³ tham chiếu Bảng 2, Quyết định "
    "1459/QĐ-TCMT (2019). Trong demo, chúng chỉ dùng để phân nhóm nồng độ "
    "PM2.5 trung bình giờ theo màu, không phải ngưỡng an toàn sức khỏe hay "
    "VN_AQI chính thức. VN_AQI giờ của PM2.5 cần NowCast từ các giờ gần nhất; "
    "VN_AQI ngày cần trung bình 24 giờ. PM2.5 cũng không đại diện mọi chất ô nhiễm."
)

@dataclass(frozen=True)
class Band:
    upper: float
    label: str
    interval: str
    color: str
    background: str

BANDS = (
    Band(25, "Thấp", "0–25", "#166534", "#ECFDF5"),
    Band(50, "Cần chú ý", ">25–50", "#854D0E", "#FEFCE8"),
    Band(80, "Cao", ">50–80", "#9A3412", "#FFF7ED"),
    Band(150, "Rất cao", ">80–150", "#B91C1C", "#FEF2F2"),
    Band(250, "Cực cao", ">150–250", "#6B21A8", "#FAF5FF"),
    Band(math.inf, "Đặc biệt cao", ">250", "#881337", "#FFF1F2"),
)
UNKNOWN = Band(math.inf, "Chưa có", "—", "#475569", "#F1F5F9")


def pm25_band(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return UNKNOWN
    if not math.isfinite(number) or number < 0:
        return UNKNOWN
    return next(band for band in BANDS if number <= band.upper)


def time_text(value, fmt="%H:%M · %d/%m/%Y"):
    if value is None or pd.isna(value):
        return "—"
    return utc(value).tz_convert(TZ).strftime(fmt)


def forecast_rows(table, horizons, origin=None, expired=(), now=None):
    """One row per requested horizon; no prediction for an absent checkpoint.
    Keep elapsed API results distinct from forecasts still in the future.
    """
    records = []
    expired = set(expired)
    for h in sorted(set(horizons)):
        matched = table.loc[table["forecast_hours"].eq(h)]
        if len(matched) > 1:
            raise ValueError(f"Trùng kết quả dự báo +{h}h.")
        target = utc(origin) + pd.Timedelta(hours=h) if origin is not None else None
        value, model, observed, error = None, "", None, None
        status = "Chưa có dự báo"
        if len(matched):
            row = matched.iloc[0]
            target = row.get("target_utc", target)
            model = str(row.get("model", ""))
            if pm25_band(row.get("predicted_pm25")) != UNKNOWN:
                value = float(row["predicted_pm25"])
                status = "Dự báo"
            if pm25_band(row.get("actual_pm25")) != UNKNOWN:
                observed = float(row["actual_pm25"])
                if value is not None:
                    error = abs(value - observed)
        if h in expired or (now is not None and target is not None and utc(target) <= utc(now)):
            status = "Mốc đã qua"
        band = pm25_band(value)
        records.append(dict(hours=h, horizon=f"+{h}h", target=target,
                            target_text=time_text(target), prediction=value, observed=observed,
                            error=error, model=model, status=status, band=band.label,
                            color=band.color, background=band.background))
    return records


def cards_html(rows, replay=False):
    """Responsive cards; values are escaped before emitting HTML."""
    def esc(value):
        return escape(str(value), quote=True)
    html = ['<div class="pm-grid">']
    for row in rows:
        valid = row["prediction"] is not None
        value = f'{row["prediction"]:.2f}' if valid else "—"
        label = row["band"] if valid else row["status"]
        footer = row["model"] or "Không phát hành"
        if row["status"] == "Mốc đã qua" and valid:
            footer += " · Mốc đã qua"
        observed = ""
        if replay and row["observed"] is not None:
            error = row["error"]
            observed = (f'<div class="pm-actual">Thực tế <b>{row["observed"]:.2f}</b>'
                        + (f'<br>Sai số <b>{error:.2f}</b>' if error is not None else '')
                        + '</div>')
        html.append(
            f'<div class="pm-card" style="--accent:{esc(row["color"])};--tint:{esc(row["background"])}">'
            f'<div class="pm-horizon">{row["hours"]} giờ sau mốc</div>'
            f'<div class="pm-time">{esc(row["target_text"])}</div>'
            f'<div class="pm-value">{esc(value)}</div>'
            '<div class="pm-unit">µg/m³</div>'
            f'<div class="pm-level">{esc(label)}</div>{observed}'
            f'<div class="pm-model">{esc(footer)}</div></div>')
    html.append("</div>")
    return "".join(html)
