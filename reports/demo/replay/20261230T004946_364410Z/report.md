# Báo cáo Multi-Agents – PM2.5
Trạm: Số 1 đường Giải Phóng – ĐHBK
Chế độ: Hồi cứu trên Test (không dự báo hiện tại)

Nồng độ dự báo cao nhất trong các mốc được chọn là 43.41 µg/m³ tại +24h (2026-11-18 08:00 +0700). Các dự báo là hồi cứu trên tập Test, không phải dự báo thời gian thực.

Mốc phát hành: 2026-11-17 08:00 +0700
Đơn vị nồng độ: µg/m³.

| Horizon | Mô hình | Dự báo | Quan trắc đích | Sai số tuyệt đối |
|---:|---|---:|---:|---:|
| 24h | XGBoost | 43.41 | 58.90 | 15.49 |

RMSE Test là độ đo toàn bộ mẫu kiểm thử, không phải khoảng tin cậy cho từng dự báo.
Các mốc được dự báo trực tiếp, không nội suy giữa các giờ.
Không quy đổi trực tiếp PM2.5 trung bình giờ thành AQI ngày.

## Nhật ký thực thi
- Data Collection Agent: đã lấy dữ liệu nguồn.
- Data Quality Agent: Các mẫu chung đúng trạm, mốc thời gian và horizon; kiểm tra X khi nạp mô hình.
- Forecast Agent: đã thực hiện 1 dự báo từ checkpoint.
- Analysis Agent: phân tích sai số hồi cứu.
- Report Agent: xuất báo cáo.
