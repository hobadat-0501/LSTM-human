# Astra S + LSTM trên Jetson (ARM64)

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

Trên Jetson, cài runtime OpenNI2 Linux ARM64 và Python binding tương ứng từ
gói Orbbec, sau đó đặt đường dẫn runtime, ví dụ:

```bash
export OPENNI2_REDIST=$HOME/OpenNI-Linux-Arm-2.2/Redist
export OPENNI2_DRIVER=$OPENNI2_REDIST/OpenNI2/Drivers
python3 -c "from primesense import openni2; print('OpenNI2 OK')"
```

Một số binding dùng tên module `openni` thay cho `primesense`; chương trình
hỗ trợ cả hai tên. Kiểm tra thêm quyền USB và cấp nguồn ổn định cho camera.

## 2. Xác định JetPack và cài dependency

Log Jetson có `Linux 5.15`, Ubuntu 22.04, Python 3.10 và `aarch64`. Đây là
Jetson Orin/T234 chạy JetPack 6.1 (L4T 36.4), không phải Jetson Nano đời cũ
T210. Bộ cài tự nhận diện L4T 36.4 và dùng wheel PyTorch CUDA của NVIDIA
dành cho Python 3.10. Nếu thiết bị thực sự là Nano đời cũ, cần dùng wheel
phù hợp JetPack 4.x thay vì wheel JetPack 6.1.

Repo đã chứa checkpoint LSTM và MobileNet-SSD weights, nên không cần tải model
ngoài. File driver OpenNI2/Python binding không thể đóng gói trong repo vì phụ
thuộc SDK và firmware của camera.

```bash
git clone https://github.com/hobadat-0501/LSTM-human.git
cd LSTM-human
bash jetson_astra_lstm/install_jetson.sh
```

Script trên cài OpenCV/Numpy, `libopenblas-dev`, cuSPARSELt, binding
`primesense` và PyTorch Jetson. PyTorch được tải từ NVIDIA; không chạy
`pip install torch` bản PyPI/x86. Wheel mặc định của JetPack 6.1 khoảng
807 MB, nên cần mạng và đủ dung lượng. Có thể thay wheel bằng file/URL khác:

```bash
export TORCH_INSTALL=/path/to/torch-cp310-cp310-linux_aarch64.whl
bash jetson_astra_lstm/install_jetson_torch.sh
```

Nếu gói OpenNI2 chưa nằm ở vị trí tự nhận diện, đặt SDK trước khi kiểm tra:

```bash
export OPENNI2_REDIST=$HOME/OpenNI-Linux-Arm-2.2/Redist
export OPENNI2_DRIVER=$OPENNI2_REDIST/OpenNI2/Drivers
bash jetson_astra_lstm/install_openni2_astra.sh --camera
python3 -m jetson_astra_lstm.check_jetson --camera
```

`OPENNI2_REDIST` phải trỏ tới thư mục có `libOpenNI2.so`; bên trong phải có
`OpenNI2/Drivers` chứa driver Astra S. Phải dùng gói Linux ARM64, không dùng
SDK Windows hoặc Linux x86. Bộ SDK legacy cho Astra S lấy từ
[Orbbec OpenNI SDK](https://github.com/orbbec/OpenNI_SDK). Nếu chỉ muốn cài
binding trước khi có camera/SDK, chạy:

```bash
bash jetson_astra_lstm/install_openni2_astra.sh
```

Sau khi cắm camera, kiểm tra USB bằng `lsusb` rồi chạy lại lệnh `--camera`.

Nếu cần kiểm tra riêng binding, chạy:

```text
python3 -c "from primesense import openni2; print('OpenNI2 binding OK')"
# hoặc:
python3 -c "from openni import openni2; print('OpenNI2 binding OK')"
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
