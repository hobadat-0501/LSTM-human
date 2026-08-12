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

## 2. Clone và cài dependency trên Jetson Nano

Repo đã chứa checkpoint LSTM và MobileNet-SSD weights, nên không cần tải model
ngoài. File driver OpenNI2/Python binding không thể đóng gói trong repo vì phụ
thuộc SDK và firmware của camera.

```bash
git clone https://github.com/hobadat-0501/LSTM-human.git
cd LSTM-human
bash jetson_astra_lstm/install_jetson.sh
```

Không cài PyTorch bản x86 mới nhất bằng pip. Trên Jetson Nano hãy dùng wheel
PyTorch tương ứng với JetPack đã cài; script setup chỉ cài NumPy, OpenCV hệ
thống và các thư viện nhẹ. Kiểm tra runtime:

```bash
export OPENNI2_REDIST=$HOME/OpenNI2/Redist
export OPENNI2_DRIVER=$OPENNI2_REDIST/OpenNI2/Drivers
python3 -m jetson_astra_lstm.check_jetson --camera
```

Nếu OpenNI2 Python binding chưa có, cài binding `primesense`/`openni` từ gói
Python đi kèm Orbbec OpenNI SDK. Kiểm tra tối thiểu:

```text
python3 -c "from primesense import openni2; print('OpenNI2 OK')"
# hoặc:
python3 -c "from openni import openni2; print('OpenNI2 OK')"
```

Nếu cài từ một thư mục khác, truyền `--openni-path` khi chạy hoặc export
`OPENNI2_REDIST`. Camera phải được cấp nguồn USB ổn định và được nhận bởi
OpenNI2 trước khi chạy chương trình.

## 3. Hiệu chỉnh camera

`config/astra_s_calibration.json` đã có giá trị mặc định để smoke test, nhưng
đó chỉ là giá trị gần đúng. Để vị trí mét chính xác, in bàn cờ calibration
9x6, mỗi ô 25 mm, rồi chạy:

```bash
python3 -m jetson_astra_lstm.calibrate_astra \
  --output jetson_astra_lstm/config/astra_s_calibration.json \
  --cols 9 --rows 6 --square-size-m 0.025 --samples 20 --display
```

Đưa bàn cờ đi qua giữa, bốn góc và các khoảng nghiêng khác nhau. `z` là
khoảng cách theo trục quang học, `x` dương về bên phải, `y` dương hướng
xuống. Có thể dùng `--anchor bottom` để lấy độ sâu gần chân người.

Nếu cần lấy vị trí chân thay vì tâm thân người, chạy với `--anchor bottom`.
Với người đứng gần mép vùng depth bị rỗ, `--anchor center` thường ổn định hơn.

## 4. Chạy realtime

Lệnh một bước, dùng các asset đã commit:

```bash
./jetson_astra_lstm/run_jetson.sh
```

Hiển thị bounding box và đường dự báo:

```bash
./jetson_astra_lstm/run_jetson.sh --display
```

Nếu OpenCV DNN trên Nano đã build CUDA, backend `auto` sẽ thử FP16; nếu
không, nó tự chạy CPU:

`--detector-backend auto` tự thử CUDA FP16 và fallback về CPU khi OpenCV
JetPack không có DNN CUDA. Có thể ép CPU bằng:

```bash
./jetson_astra_lstm/run_jetson.sh --detector-backend cpu --max-frames 300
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

## 6. Chạy tự động bằng systemd

Sửa `User`, `WorkingDirectory` và đường dẫn OpenNI2 trong
`astra-lstm.service.example`, sau đó cài:

```bash
sudo cp jetson_astra_lstm/astra-lstm.service.example /etc/systemd/system/astra-lstm.service
sudo systemctl daemon-reload
sudo systemctl enable --now astra-lstm.service
sudo journalctl -u astra-lstm.service -f
```

## 7. Kiểm tra không cần camera

```bash
python3 -m unittest jetson_astra_lstm.tests.test_jetson_pipeline
```

Các test kiểm tra deprojection, tính vận tốc từ depth, nhãn hướng, checkpoint
và kích thước đầu ra LSTM. `runtime_manifest.json` lưu kích thước/hash của
model đã đóng gói.

## 8. Giới hạn triển khai

Checkpoint đi kèm được train từ trajectory mô phỏng. Nó cho phép pipeline
chạy end-to-end ngay trên Jetson, nhưng độ chính xác dự đoán người thật chưa
được chứng nhận. Nên ghi nhiều phiên đi bộ bằng CSV rồi train lại:

```bash
python3 -m jetson_astra_lstm.train_camera_lstm \
  --csv jetson_astra_lstm/logs/astra_tracks.csv \
  --output jetson_astra_lstm/models/astra_camera_lstm.pt
```

Trainer chia theo nhóm `session_id::track_id`; cần tối thiểu ba nhóm độc lập.
