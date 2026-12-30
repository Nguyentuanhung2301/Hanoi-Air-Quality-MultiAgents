# Báo cáo kiểm thử Multi-Agents v2

## Phạm vi thực hiện

Kiểm thử trực tiếp trên bản Graduation_Project.zip người dùng cung cấp: các file raw, tập Test, scaler và toàn bộ 25 checkpoint đều được sử dụng để đối chiếu, không huấn luyện lại.

| Hạng mục | Kết quả |
|---|---|
| Kiểm tra file checkpoint, config và Test | Đủ 25 bộ |
| Parity đặc trưng | 120/120 đạt (2 trạm x 3 mốc chung x 5 horizon x 4 bộ đầu vào: ML và 3 scaler/checkpoint DL) |
| Sai khác đặc trưng lớn nhất | 1.0924595e-12 |
| Parity dự báo checkpoint | 50/50 đạt (2 trạm x 25 checkpoint; 1 origin hợp lệ mỗi trạm) |
| Dung sai đối chiếu dự báo | abs delta ≤ 0.02 + 1e-5 × abs(benchmark), µg/m³ |
| Random Forest – max delta | 7.11e-15 µg/m³ |
| XGBoost – max delta | 7.11e-15 µg/m³ |
| LSTM – max delta | 0.0076371 µg/m³ |
| GRU – max delta | 0.0065956 µg/m³ |
| iTransformer – max delta | 0.0144844 µg/m³ |
| API weather thực | 240/240 giờ từ Open-Meteo Forecast API tại Giải Phóng, không thiếu giá trị trong lần thử |
| OpenAQ thực | Chưa xác minh vì .env/API key không nằm trong ZIP |
| Unit tests | 3/3 đạt: thiếu dữ liệu, đích đã qua và luồng raw → RF qua LangGraph |
| Streamlit AppTest | Đạt: tải ứng dụng, mô phỏng raw qua LangGraph với Auto đủ 5 mốc, hồi cứu Test đủ 5 mốc |

File chứng cứ: reports/verification_v2/feature_parity.csv và model_parity.csv.
Môi trường thử nghiệm: Python 3.12, pandas 2.2.3, scikit-learn 1.6.1, XGBoost 3.0.1 CPU, PyTorch 2.5.1 CPU, Streamlit 1.69.0, LangGraph 1.3.6.

Sai khác nhỏ của DL giữa benchmark GPU và inference CPU là chênh lệch số học, không phải sai số dự báo đối với nhãn. Parity chỉ chứng minh tính tương thích với pipeline benchmark trên các mẫu được kiểm tra, không chứng minh tính chính xác ngoài mẫu, độ chính xác dự báo realtime hoặc ý nghĩa thống kê của chênh lệch các mô hình.

## Các quyết định kỹ thuật

- Không thay đổi checkpoint, splits, raw, báo cáo benchmark hoặc code train.
- Ffill causal tối đa 3 giờ, không bfill; không tạo target trong pipeline live.
- Ghép weather theo đầu khoảng đo OpenAQ, tạo time features theo cuối khoảng đo. Chặn giá trị không hữu hạn.
- Cùng mốc origin cho toàn bộ các horizon được chọn. Mốc cũ quá giới hạn hoặc horizon đích đã qua thì chặn; không giả lập số liệu.
- Dùng Forecast API với past_days cho live, không dùng tương lai; đánh dấu khác Archive.
- Cần tiếp tục xác minh OpenAQ thật trên máy có API key trước khi trình diễn chế độ live.
