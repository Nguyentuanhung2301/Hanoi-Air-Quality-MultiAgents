# Báo cáo Multi-Agents – PM2.5
Trạm: Số 1 đường Giải Phóng – ĐHBK
Chế độ: Hồi cứu trên Test (không dự báo hiện tại)

Nồng độ dự báo cao nhất trong các mốc được chọn là 50.09 µg/m³ tại +6h (2026-11-16 14:00 +0700). Các dự báo là hồi cứu trên tập Test, không phải dự báo thời gian thực.

Mốc phát hành: 2026-11-16 08:00 +0700
Đơn vị nồng độ: µg/m³.

| Horizon | Mô hình | Dự báo | Quan trắc đích | Sai số tuyệt đối |
|---:|---|---:|---:|---:|
| 1h | GRU | 39.59 | 24.60 | 14.99 |
| 3h | iTransformer | 27.67 | 17.20 | 10.47 |
| 6h | XGBoost | 50.09 | 41.30 | 8.79 |
| 12h | XGBoost | 34.73 | 46.10 | 11.37 |
| 24h | XGBoost | 38.07 | 59.20 | 21.13 |

RMSE Test là độ đo toàn bộ mẫu kiểm thử, không phải khoảng tin cậy cho từng dự báo.
Các mốc được dự báo trực tiếp, không nội suy giữa các giờ.
Không quy đổi trực tiếp PM2.5 trung bình giờ thành AQI ngày.

## Nhật ký thực thi
- Data Collection Agent: đã lấy dữ liệu nguồn.
- Data Quality Agent: Các mẫu chung đúng trạm, mốc thời gian và horizon; kiểm tra X khi nạp mô hình.
- Forecast Agent: đã thực hiện 5 dự báo từ checkpoint.
- Analysis Agent: phân tích sai số hồi cứu.
- Report Agent: xuất báo cáo.
