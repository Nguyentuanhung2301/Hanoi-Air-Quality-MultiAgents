# Cập nhật demo PM2.5 Hà Nội – phiên bản giao diện 3

## 1. Phạm vi bản cập nhật

Bản cập nhật giao diện trên mã nguồn trong hai tệp Graduation_Project_P1.zip và
Graduation_Project_P2.zip. Không thay dữ liệu thô, dữ liệu train/validation/test,
feature engineering, scaler, checkpoint, lựa chọn mô hình Auto hay kết quả benchmark_v1.
Không gọi train/fit và không thêm dự báo 9 giờ khi chưa có checkpoint 9h.

Các tệp cần chép đè/thêm vào đúng thư mục dự án (giữ đường dẫn tương đối):
- `demo_app.py` – giao diện Streamlit tối giản, chỉ hiển thị chức năng đang chọn.
- `demo_agents/pm25_display.py` – thang nồng độ tham chiếu, thẻ kết quả, xử lý mốc thiếu/hết hạn.
- `demo_agents/report_agent.py` – thêm mức nồng độ tham chiếu vào CSV và Markdown.
- `.streamlit/config.toml` – chủ đề xanh lá đậm, nền sáng.
- `tests/test_pm25_display.py` – kiểm thử lớp hiển thị và báo cáo.
- `README_DEMO_V3.md` – tài liệu này.

Giữ nguyên `requirements.txt` của dự án đã chạy online, gồm Streamlit, LangGraph,
PyTorch CPU trên cloud, pandas, pyarrow tương thích và các phiên bản thư viện lưu checkpoint.
Altair là thư viện biểu đồ đã được Streamlit cài kèm. Không cài thêm GPU/CUDA trên cloud.

## 2. Cài đặt trên máy Windows

1. Sao lưu các tệp được thay thế hoặc đảm bảo Git đang sạch:

   ```powershell
   git status
   ```

2. Giải nén ZIP cập nhật vào thư mục gốc Graduation_Project, chấp nhận ghi đè
   các tệp cùng tên. Không xóa thư mục dữ liệu, các mô hình đã lưu, báo cáo
   hay tệp .env của bạn. Đảm bảo thư mục .streamlit được chép đủ.
3. Trong VS Code, mở terminal ở thư mục Graduation_Project, kích hoạt Anaconda như trước.
4. Chạy kiểm thử mới và kiểm tra đủ checkpoint:

   ```powershell
   python -m unittest discover -s tests -p test_pm25_display.py -v
   python -m demo_agents.orchestrator --check
   python -m streamlit run demo_app.py
   ```

5. Truy cập địa chỉ Local URL xuất hiện ở terminal.

Nếu thiếu thư viện demo, dùng môi trường Anaconda đã huấn luyện mô hình. Kiểm
tra `python -m pip show streamlit altair langgraph`. Không cài đè torch CUDA
của máy bạn bằng torch CPU trong requirements cloud nếu môi trường đang hoạt động.

## 3. Hướng dẫn sử dụng

### Dự báo PM2.5

- Chọn trạm Giải Phóng hoặc Nhân Chính ở bên trái.
- Mặc định là **Mô phỏng lịch sử**, phù hợp trình bày với hội đồng không phụ thuộc
  mạng hoặc API key. Chọn mốc lịch sử, khung giờ và mô hình. Nhấn Dự báo PM2.5.
- **API mới nhất**: lấy dữ liệu gần đây từ OpenAQ và Open-Meteo; kiểm tra giờ,
  đơn vị, dữ liệu thiếu; tạo đặc trưng như lúc huấn luyện. Nếu có đủ đầu vào,
  Forecast Agent nạp mô hình đã lưu và trả dự đoán. Không huấn luyện lại.
  Mặc định dùng 10 ngày lịch sử, loại mốc đầu vào quá cũ hơn 6 giờ, và không
  phát hành thời điểm đích đã qua lúc thu thập. UI cũng đánh dấu mốc đã qua
  tại lần hiển thị. Kết quả không tự cập nhật: bấm chạy lại để lấy dữ liệu mới.
- **Mô phỏng lịch sử**: đọc CSV thô đã thu thập thay cho API, chỉ dùng dữ liệu
  đến mốc đã chọn. Chạy cùng pipeline tiền xử lý và dự báo thật từ checkpoint;
  không sinh dữ liệu ngẫu nhiên, không dùng nhãn tương lai, không phải hiện tại.
- Chế độ API thực tế còn phụ thuộc độ mới và độ đầy đủ của dữ liệu đo, và
  Open-Meteo Forecast API khác Archive đã dùng lúc huấn luyện. Không có bảo đảm
  độ chính xác online từ các chỉ số Test hồi cứu.

Nếu bị thiếu dữ liệu, hệ thống hiển thị mốc không phát hành và thông tin chất
lượng đầu vào trong mục mở rộng. Không thay bằng số liệu giả hay dự đoán nội suy.

### Hồi cứu & đối chiếu

Chọn mốc trong tập Test, chạy dự báo từ mẫu đầu vào chung đã chuẩn bị. Sau bước
dự báo mới ghép nồng độ thực tế và tính sai số tuyệt đối. Các thẻ hiển thị giá trị
dự báo, thực tế, sai số, mô hình, giờ đích. Biểu đồ ghép cột giúp nhìn rõ chênh lệch.
Một mốc kiểm thử không đại diện cho chất lượng toàn bộ mô hình.

### Đánh giá mô hình

Đọc báo cáo benchmark đã lưu; không huấn luyện và không dự báo mới ở trang này.
Chọn 1, 3, 6, 12, 24 giờ, cả hai trạm hoặc trạm đang chọn, cùng độ đo MAE, RMSE,
R², sMAPE. 5 mô hình dùng cùng mẫu đánh giá trong từng khung; Persistence là
baseline (giữ nồng độ đầu vào), không phải mô hình đã huấn luyện thứ sáu.

Auto được chọn theo RMSE Validation: GRU (1h), iTransformer (3h), XGBoost
(6h, 12h, 24h). Kết quả Test chỉ dùng báo cáo, không chọn ngược lại mô hình
tốt nhất trên Test để triển khai.

## 4. Hiểu kết quả PM2.5 và màu cảnh báo

Các thẻ +1h, +3h, +6h, +12h, +24h là nồng độ trung bình của **giờ đích** kết
thúc sau mốc dự báo tương ứng. Không phải nồng độ trung bình cả khoảng kể từ
mốc. Không có dự báo liên tục giữa các cột hoặc các giờ chưa huấn luyện.

| Nồng độ PM2.5 (µg/m³) | Mức minh họa | Màu |
|---|---|---|
| 0 đến 25 | Thấp | Xanh |
| >25 đến 50 | Cần chú ý | Vàng |
| >50 đến 80 | Cao | Cam |
| >80 đến 150 | Rất cao | Đỏ |
| >150 đến 250 | Cực cao | Tím |
| >250 | Đặc biệt cao | Đỏ sẫm |

Mốc tham chiếu lấy từ Bảng 2 trong Hướng dẫn kỹ thuật tính toán và công bố
VN_AQI ban hành kèm Quyết định 1459/QĐ-TCMT năm 2019. Đây là **thang nồng
độ minh họa của demo**, không phải VN_AQI hay ngưỡng an toàn sức khỏe. Không
coi màu xanh là bảo đảm an toàn. VN_AQI giờ của PM2.5 cần NowCast (12 giá trị
giờ gần nhất và điều kiện dữ liệu đủ), VN_AQI ngày cần trung bình 24 giờ.
Đề tài hiện dự báo PM2.5 tại 5 mốc riêng biệt nên chưa đủ cơ sở để tính VN_AQI
tương lai theo cách chính thức. Để đưa ra khuyến cáo liên quan sức khỏe, cần
đối chiếu AQI chính thức.

Nguồn: https://cem.gov.vn/storage/news_file_attach/QD%201459%20TCMT%20ngay%2012.11.2019%20AQI.pdf

## 5. Cập nhật GitHub và Streamlit Community Cloud

Sau khi chạy được trên máy:

```powershell
git status
git add demo_app.py demo_agents/pm25_display.py demo_agents/report_agent.py .streamlit/config.toml tests/test_pm25_display.py README_DEMO_V3.md
git commit -m "Improve PM2.5 forecast dashboard and reference levels"
git push origin main
```

Không git add .env, không commit secrets.toml, không tải API key lên GitHub.
Streamlit Cloud sẽ lấy commit mới theo nhánh đã kết nối. Nếu cần, vào trang
quản lý app và reboot. Link demo cũ giữ nguyên khi dùng cùng app/repository.

Để dùng API mới nhất trên cloud, cần đặt bí mật OPENAQ_API_KEY trong Settings →
Secrets của app (dạng TOML biến cấp cao nhất), nếu chưa có:

```toml
OPENAQ_API_KEY = "YOUR_OPENAQ_API_KEY"
```

Không gửi khóa thật vào chat, ảnh chụp hoặc mã nguồn. Chế độ mô phỏng và hồi cứu
không cần khóa này.

## 6. Kiểm tra trước bảo vệ

- Mô phỏng tại một mốc lịch sử trên cả hai trạm, 5 horizon Auto.
- Hồi cứu cùng mốc, kiểm tra đúng giờ đích, dự báo, quan trắc, sai số.
- Đánh giá: chuyển các độ đo và horizon, kiểm tra mẫu chung và Auto theo Validation.
- API: kiểm tra secrets, dữ liệu đủ và thời gian đích thực sự còn ở tương lai.
- Tải CSV/Markdown, xem nhật ký 5 Agent.
- Khi đổi cấu hình, kết quả cũ được ẩn cho đến khi chạy lại.
- Thử trên màn hình nhỏ nếu trình bày bằng điện thoại.

Đã kiểm tra cú pháp Python và 6 bài kiểm thử hiển thị/báo cáo bằng pandas và
các file benchmark của dự án trong môi trường thực hiện bản cập nhật. Môi
trường này không cài Streamlit, Altair, Torch, XGBoost hay LangGraph, nên chưa
chạy được app hoặc inference đầu-cuối tại đây. Chạy kiểm tra tại máy bạn với
môi trường sẵn có trước khi commit. Không thực hiện gọi API thật hay deploy.
