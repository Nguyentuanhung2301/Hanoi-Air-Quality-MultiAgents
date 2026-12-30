# Graduation_Project – Multi-Agents v2

Đề tài: **Xây dựng Multi-Agents hỗ trợ phân tích và dự báo chất lượng không khí ở Hà Nội**.
Dự báo nồng độ PM2.5 theo các mốc 1, 3, 6, 12, 24 giờ, cho 2 trạm Giải Phóng và Nhân Chính.

## 1. Cài đặt bản cập nhật

Sao lưu Graduation_Project trước. Giải nén **nội dung** bản ZIP cập nhật vào thư mục gốc Graduation_Project và cho phép thay thế các file mã nguồn trùng tên. Không đổi tên thư mục. Giữ file .env cục bộ (không gửi API key). Không xóa data/raw, data/processed, saved_models/benchmark_v1 hoặc báo cáo cũ.

Bản cập nhật không chứa checkpoint hoặc bộ dữ liệu lớn. Nó cần dự án gốc bạn đã huấn luyện. Không chạy lại scripts download/preprocessing/training cũ.

Terminal VS Code (Anaconda base):
```powershell
python -m pip install -r requirements_demo.txt
python main.py --check
python main.py --verify-pipeline
python main.py --verify-models --device cpu
python -m streamlit run demo_app.py
```
`--check` chỉ xác nhận file tồn tại. `--verify-pipeline` so khớp đầu vào thật. `--verify-models` thêm kiểm tra 25 checkpoint x hai trạm. Cả hai không train lại. Dùng CPU cho inference nhỏ; CUDA không bắt buộc. Giữ PyTorch 2.5.1+cu121, XGBoost 3.0.1, scikit-learn 1.6.1 đã dùng train nếu đang chạy tốt. Bản thử nghiệm trên Linux dùng PyTorch 2.5.1+cpu, XGBoost 3.0.1 CPU, scikit-learn 1.6.1, Streamlit 1.69.0 và LangGraph 1.3.6. Không tự nâng thư viện ML/DL nếu không cần.

Cổng Streamlit mặc định: http://localhost:8501.

## 2. Ba chế độ

### Mô phỏng raw lịch sử (không cần mạng hay API key)

Trong tab Dự báo API / mô phỏng, chọn Mô phỏng raw lịch sử, trạm, horizon, mô hình, mốc giờ.
Hoặc CLI:
```powershell
python main.py --mode snapshot --station nhan_chinh --model auto --device cpu
```
Hệ thống xử lý raw đến đúng mốc phát hành, không dùng nhãn tương lai làm đầu vào. Mốc mặc định là origin mới nhất đủ mẫu Test chung (không phải ngày hiện tại). Kết quả là mô phỏng hồi cứu, không phải dự báo hiện tại.

### Dự báo API mới nhất

Đảm bảo OPENAQ_API_KEY đã có trong .env cục bộ. Kiểm tra kết nối:
```powershell
python -m agents.check_openaq_connection
```
Chọn API mới nhất trong tab Dự báo API / mô phỏng hoặc chạy:
```powershell
python main.py --mode live --station giai_phong --model auto --days 10 --max-age-hours 6 --device cpu
python main.py --mode live --station nhan_chinh --model auto --days 10 --max-age-hours 6 --device cpu
```
Thu thập 8–14 ngày, dùng OpenAQ /v3/sensors/{sensor_id}/hours và Open-Meteo Forecast API với past_days. Lấy các khung giờ đã kết thúc; chỉ sử dụng weather có timestamp trước mốc phát hành. Vì benchmark dùng Open-Meteo Historical Weather Archive, nguồn Forecast API gần đây là thay đổi miền dữ liệu và cần đánh giá trực tiếp sau khi có quan trắc tương lai.

Chọn cùng một origin đủ đầu vào cho các mô hình đã chọn. Không tự chuyển mô hình vì thiếu dữ liệu; người dùng có thể chọn riêng LSTM/GRU/iTransformer (chỉ cần cửa sổ 24h) nếu lag 168h thiếu. Không phát hành nếu quá giới hạn độ trễ đầu vào hoặc thời điểm đích đã qua. Không sử dụng dự báo PM2.5 giả để lấp dữ liệu. Lỗi API từng biến hiển thị trong báo cáo; CO/NO2 không nằm trong feature model nên thiếu riêng hai biến này không nhất thiết chặn dự báo. Nếu mọi horizon bị chặn, hệ thống vẫn lưu báo cáo chất lượng.

### Dự báo hồi cứu trên tập Test chung

```powershell
python main.py --mode replay --station giai_phong --model auto
```
Đọc X từ tập Test chung, nạp checkpoint thật, gắn nhãn thực tế sau dự báo. Đối chiếu với benchmark (dung sai tuyệt đối 0.02 µg/m³ + tương đối 1e-5 để chấp nhận sai số số học CPU/GPU). Không thay đổi tập Test hay lựa chọn mô hình. Tab đánh giá hiển thị các độ đo đã lưu và 5 biểu đồ gốc.

## 3. Kiến trúc

```
Collection → Quality + Feature Engineering → [ready?]
    có  → Forecast → Analysis → Report
    không → Analysis (blocked / nguyên nhân) → Report
```

Orchestrator dùng LangGraph (StateGraph/conditional edges). Các Agent là các module chuyên trách theo luật và trạng thái; không gọi LLM, không phải ReAct. Nếu cần chứng minh vai trò agent trong báo cáo: nêu nhiệm vụ, input/output, điều kiện điều phối và nhánh xử lý lỗi; không mô tả một LLM chưa triển khai.

- config/stations.json là nguồn duy nhất cho trạm/cảm biến.
- agents/data_preprocessing.py và agents/feature_engineering.py gốc được tái sử dụng; không chạy các hàm ghi đè dataset.
- demo_agents/live_features.py chuẩn hóa timestamp, ghép thời tiết theo đầu khoảng đo, gắn PM2.5 quan trắc thật trước ffill, gọi các hàm tạo time/wind/lag/rolling gốc. Không gọi create_targets.
- ML: 39 đặc trưng, thứ tự từ dataset_config.json.
- DL: 24 giờ x 24 đặc trưng; StandardScaler từ chính checkpoint, không fit mới. Output inverse transform dùng y_scaler gốc.
- Auto: chọn theo validation RMSE: GRU 1h, iTransformer 3h, XGBoost 6h/12h/24h.
- main.py trở thành CLI chính; script kiểm tra kết nối API cũ được chuyển thành agents/check_openaq_connection.py.
- Giữ agents/ bản lịch sử cho quy trình thu thập/tiền xử lý/huấn luyện; demo_agents/ là package dùng trong triển khai. Không cần chạy các placeholder rỗng trước đây.

## 4. Đầu ra

- data/live/<station>/<timestamp>/: OpenAQ hourly, Open-Meteo forecast, metadata, quality_report.csv, features_no_targets.csv, input_readiness.csv.
- data/live/historical/<station>/<timestamp>/: snapshot mô phỏng, tách biệt khỏi live API.
- reports/demo/{replay,live,snapshot}/<timestamp>/: results.csv, report.md và quality_report.csv (live/snapshot).
- reports/demo/verification/<timestamp>/: kết quả kiểm thử parity do bạn chạy.
- reports/verification_v2/: kết quả kiểm thử được cung cấp cùng bản cập nhật.

## 5. Kiểm thử và giới hạn

```powershell
python -m unittest discover -s tests -v
```

Các kiểm thử tự động dùng dữ liệu lịch sử sẵn có hoặc mô phỏng dữ liệu API, không yêu cầu API key. Kết quả kiểm tra thực tế trên bản ZIP xem VERIFICATION_V2.md.

OpenAQ thật bắt buộc xác minh trên máy có API key. Cảnh báo: dữ liệu cảm biến có thể ngừng gửi, lag 168h hoặc đủ 24h có thể thiếu, nên không đảm bảo cả năm mốc luôn có kết quả. Forecast API / past_days không trùng nguồn archive reanalysis dùng train; chưa đánh giá lỗi qua một giai đoạn triển khai thực tế. PM2.5 trung bình giờ không được quy đổi trực tiếp thành VN_AQI ngày. Test RMSE chỉ là sai số hồi cứu, không phải khoảng tin cậy hoặc cam kết độ chính xác.

Nguồn API:
- https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get
- https://open-meteo.com/en/docs
- https://open-meteo.com/en/docs/historical-weather-api
