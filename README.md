# Nhận dạng biển báo giao thông (GTSRB)

Đồ án môn Xử lý ảnh số.

## Cấu trúc

- `scripts/build_dataset.py`: tạo tập dữ liệu chuẩn (lọc, loại trùng, CLAHE)
- `src/`: mã dùng chung (tiền xử lý, mô hình, huấn luyện, đánh giá)
- `notebooks/`: thí nghiệm
- `app/`: ứng dụng demo
- `report/`: báo cáo

## Dữ liệu

Dữ liệu **không** nằm trong repo. Tải `data0.pickle` và `label_names.csv` từ Kaggle
(Traffic Signs Preprocessed) rồi đặt vào `data/raw/` (hoặc thư mục Drive tương ứng khi chạy trên Colab).

## Chạy

```bash
pip install -r requirements.txt
python scripts/build_dataset.py --inspect      # xem chất lượng, chọn ngưỡng
python scripts/build_dataset.py                # tạo tập dữ liệu chuẩn
```

## Thành viên và phân công

| Thành viên | Phụ trách |
|---|---|
| | |
