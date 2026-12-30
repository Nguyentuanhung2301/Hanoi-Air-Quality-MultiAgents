# Báo cáo Multi-Agents – PM2.5
Trạm: Số 1 đường Giải Phóng - ĐHBK
Chế độ: Dự báo từ dữ liệu API gần nhất

PM2.5 quan trắc mới nhất: 59.20 µg/m³ lúc 2026-12-30 07:00 +0700. Weather hiện dùng Forecast API cho dữ liệu gần; khác nguồn archive huấn luyện, sai số triển khai chưa được xác nhận. Không phát hành dự báo: Không có mốc đầu vào chung đủ đặc trưng theo mô hình chọn trong giới hạn độ trễ. Hãy kiểm tra bảng thiếu giờ hoặc chọn riêng một họ mô hình.

Trạng thái: blocked
Cửa sổ: 2026-12-20 08:00 +0700 – 2026-12-30 08:00 +0700
Thời điểm thu thập: 2026-12-30 08:23 +0700
Nguồn weather: Open-Meteo Forecast API / past_days
Snapshot: C:\Users\nguye\Desktop\Graduation_Project\data\live\giai_phong\20261230T012343_545648Z

Lỗi API / inference (nếu có):
- Không ghi nhận lỗi.

RMSE Test chỉ là độ đo hồi cứu, không phải khoảng tin cậy hay cam kết độ chính xác trực tiếp.
Các mốc dự báo trực tiếp; không nội suy để tạo giá trị từng giờ.
PM2.5 trung bình giờ không phải VN_AQI chính thức.

## Nhật ký Agent
- Data Collection Agent: đã lấy dữ liệu nguồn.
- Data Quality Agent: Đã kiểm tra dữ liệu nguồn, đơn vị, thời gian và giá trị hợp lệ. Không có mốc đầu vào chung đủ đặc trưng theo mô hình chọn trong giới hạn độ trễ. Hãy kiểm tra bảng thiếu giờ hoặc chọn riêng một họ mô hình.
- Analysis Agent: đã phân tích và xác định trạng thái phát hành.
- Report Agent: xuất báo cáo.
