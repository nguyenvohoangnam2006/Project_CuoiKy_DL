# Driver Drowsiness Detection (Nhận diện tài xế buồn ngủ)

Dự án cuối kỳ môn **Deep Learning** — xây dựng hệ thống phát hiện trạng thái buồn ngủ của tài xế theo thời gian thực dựa trên chuỗi hình ảnh.

## Mục tiêu & Phương pháp dự kiến

- **Kiến trúc mô hình:** `CNN + BiGRU + Adaptive Calibration`
  - **CNN:** Trích xuất đặc trưng không gian từ vùng mắt / khuôn mặt.
  - **BiGRU:** Mô hình hóa chuỗi thời gian (chuớp mắt, ngáp, gật đầu, trạng thái kéo dài).
  - **Adaptive Calibration:** Hiệu chỉnh thích nghi theo từng tài xế / điều kiện ánh sáng nhằm giảm sai lệch cá nhân (domain shift giữa các chủ thể).
- **Chiến lược chia dữ liệu:** **Subject-Disjoint** (phân chia `train / val / test` theo định danh người lái/chủ thể, tuyệt đối không rò rỉ dữ liệu cùng một người giữa các tập).
- **Hạn nộp:** **11/01/2027**

## Dữ liệu sử dụng (chỉ lưu trữ dữ liệu thô — raw)

Dữ liệu được tải từ Kaggle về `data/raw/` và **giữ nguyên 100%** (không đổi tên, không xóa, không tiền xử lý ở bước khởi tạo):

| Bộ dữ liệu | Kaggle Slug (mặc định) | Thư mục lưu |
| --- | --- | --- |
| **MRL Eye Dataset** | `akashshingha850/mrl-eye-dataset` | `data/raw/mrl_eye_dataset/` |
| **NTHU-DDD** (bản cắt sẵn ảnh) | `banudeep/nthuddd2` | `data/raw/nthu_ddd/` |

> **Lưu ý:** Có thể ghi đè slug khác bằng tham số `--mrl-slug` / `--nthu-slug` khi chạy script tải dữ liệu.

## Cấu trúc thư mục

```text
E:\Project\DeepLearning_DoAnCuoiKi/
├── data/
│   ├── raw/                 # Dữ liệu gốc tải về và giải nén (giữ nguyên 100%)
│   └── processed/           # Để trống (dùng cho các bước xử lý sau)
├── Code_SinhVien/
│   └── 01_download_data.py  # Script tải dữ liệu thô từ Kaggle & thống kê số lượng
├── Code_ThamKhao/           # Tài liệu / mã nguồn tham khảo
├── outputs/                 # Lưu checkpoint (.pth), mô hình (.onnx), log, biểu đồ
├── .gitignore
└── README.md
```

## Hướng dẫn tải dữ liệu thô

### 1. Cấu hình Kaggle API Key

1. Đăng nhập Kaggle → **Settings** → **API** → **Create New Token** (tải file `kaggle.json`).
2. Đặt file `kaggle.json` tại:
   ```text
   C:\Users\<TenUser>\.kaggle\kaggle.json
   ```
   *(Hoặc thiết lập biến môi trường `KAGGLE_USERNAME` & `KAGGLE_KEY`, hoặc `KAGGLE_API_TOKEN`.)*

### 2. Cài đặt thư viện & chạy script

```powershell
pip install kaggle
python Code_SinhVien/01_download_data.py
```

Các tùy chọn phụ:

```powershell
python Code_SinhVien/01_download_data.py --stats-only
python Code_SinhVien/01_download_data.py --mrl-slug <owner/dataset> --nthu-slug <owner/dataset>
python Code_SinhVien/01_download_data.py --skip-mrl
python Code_SinhVien/01_download_data.py --skip-nthu
```

## Trạng thái hiện tại

- [x] Khởi tạo cấu trúc thư mục và kết nối GitHub (`main`).
- [x] Tạo `.gitignore`, `README.md`, và `Code_SinhVien/01_download_data.py`.
- [ ] Tải dữ liệu thô MRL Eye Dataset & NTHU-DDD về `data/raw/` (cần cấu hình `kaggle.json` nếu máy chưa có).
- [ ] Các bước tiền xử lý và huấn luyện (`02_extract_features.py`, `03_baseline_cnn.py`, ...): **chưa triển khai**.
