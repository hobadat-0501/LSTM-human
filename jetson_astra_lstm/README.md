# Astra S + LSTM trên Jetson Nano

Module này chạy pipeline RGB-D thời gian thực:

```text
Astra S (OpenNI2) -> RGB person detector -> depth deprojection
                 -> ID tracking + velocity -> LSTM trajectory forecast
```

Kết quả cho mỗi người gồm ID, bounding box, vị trí 3D `(x, y, z)` theo mét,
vận tốc `(vx, vy, vz)`, tốc độ ngang `(vx, vz)`, hướng dự đoán và quỹ đạo
`forecast_xz_m` trong file CSV.

## 1. Lưu ý tương thích Astra S

Astra(S) là thiết bị thuộc giao thức OpenNI cũ. Dùng nhánh OpenNI2/Orbbec
SDK v1 cho thiết bị này; Orbbec ghi rõ SDK v2 mới không còn hỗ trợ các thiết
bị OpenNI legacy. Tài liệu chính thức:

- [Orbbec OpenNI SDK](https://github.com/orbbec/OpenNI_SDK)
- [OrbbecSDK và danh sách thiết bị](https://github.com/orbbec/OrbbecSDK)

Trên Jetson Nano, cài runtime OpenNI2 và Python binding tương ứng từ gói
Orbbec, sau đó đặt đường dẫn runtime, ví dụ:

```bash
export OPENNI2_REDIST=$HOME/OpenNI2
export OPENNI2_DRIVER=$HOME/OpenNI2/Drivers
python3 -c "from primesense import openni2; print('OpenNI2 OK')"
```

Một số binding dùng tên module `openni` thay cho `primesense`; chương trình
hỗ trợ cả hai tên. Kiểm tra thêm quyền USB và cấp nguồn ổn định cho camera.

## 2. Cài dependency trên Jetson Nano

Không cài PyTorch bản x86 mới nhất bằng pip. Dùng wheel PyTorch được NVIDIA
đóng gói cho JetPack của Nano, và dùng OpenCV từ JetPack:

```bash
sudo apt update
sudo apt install -y python3-opencv python3-pip
python3 -m pip install --user -r jetson_astra_lstm/requirements-jetson.txt
```

Tải detector MobileNet-SSD nhẹ:

```bash
bash jetson_astra_lstm/scripts/download_mobilenet_ssd.sh
```

Detector không được commit vào Git vì file `.caffemodel` lớn. Checkpoint
LSTM hiện có trong workspace là:

```text
models/lstm_mppi_robust/best_probabilistic_lstm.pt
```

Checkpoint này nhận 4 đặc trưng `[x, z, vx, vz]`, lịch sử 8 frame và dự báo
15 frame. Có thể copy nó sang Nano, hoặc truyền đường dẫn khác bằng
`--model`.

## 3. Hiệu chỉnh camera

`calibration_astra_s.example.json` chỉ là giá trị minh họa. Hãy thay `fx`,
`fy`, `cx`, `cy` bằng intrinsics của RGB stream Astra S để vị trí mét chính
xác. `z` là khoảng cách theo trục quang học, `x` dương về bên phải, `y`
dương hướng xuống.

Nếu cần lấy vị trí chân thay vì tâm thân người, chạy với `--anchor bottom`.
Với người đứng gần mép vùng depth bị rỗ, `--anchor center` thường ổn định hơn.

## 4. Chạy realtime

Chạy không GUI, phù hợp khi SSH vào Nano:

```bash
python3 -m jetson_astra_lstm.run_astra_lstm \
  --model models/lstm_mppi_robust/best_probabilistic_lstm.pt \
  --calibration jetson_astra_lstm/calibration_astra_s.example.json \
  --csv jetson_astra_lstm/logs/astra_tracks.csv
```

Hiển thị bounding box và đường dự báo:

```bash
python3 -m jetson_astra_lstm.run_astra_lstm --display
```

Nếu OpenCV DNN trên Nano đã build CUDA, backend `auto` sẽ thử FP16; nếu
không, nó tự chạy CPU:

```bash
python3 -m jetson_astra_lstm.run_astra_lstm --detector-backend cuda
```

Nhấn `q` khi có GUI để dừng. Dùng `--max-frames 300` để chạy thử ngắn.

## 5. Train lại bằng dữ liệu thật

Model có sẵn được train trên trajectory mô phỏng, vì vậy không nên xem đó là
độ chính xác đã được xác nhận cho camera/người thật. Hãy ghi nhiều phiên đi bộ
khác nhau, rồi train checkpoint camera-domain:

```bash
python3 -m jetson_astra_lstm.train_camera_lstm \
  --csv jetson_astra_lstm/logs/astra_tracks.csv \
  --output jetson_astra_lstm/models/astra_camera_lstm.pt
```

Trainer chia train/validation/test theo nhóm `session_id::track_id`; cần tối
thiểu ba nhóm. Với nhiều lần ghi, thêm cột `session_id` vào CSV để track ID
giữa các phiên không bị trùng. Có thể train trên máy mạnh rồi copy file `.pt`
sang Nano.

Model camera mới có 5 nhãn hướng:

```text
stationary | left | right | approaching | receding
```

Góc `direction_angle_deg` lấy 0° là đi ra xa theo trục nhìn, dương là sang
phải, âm là sang trái. Đây là hướng tương đối với camera, không phải hướng
la bàn.

## 6. Kiểm tra không cần camera

```bash
python3 -m unittest jetson_astra_lstm.tests.test_jetson_pipeline
```

Các test kiểm tra deprojection, tính vận tốc từ depth, nhãn hướng và kích
thước đầu ra LSTM. Độ chính xác thực tế vẫn cần kiểm thử với Astra S đã
calibrate, dữ liệu người thật và khoảng cách hoạt động cụ thể.
