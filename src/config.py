"""Đường dẫn và tham số dùng chung. Tự nhận biết đang chạy trên Colab hay máy chính."""
from pathlib import Path

IN_COLAB = Path("/content").exists()

if IN_COLAB:
    DRIVE = Path("/content/drive/MyDrive/traffic-sign")     # lưu lâu dài
    DATA_RAW = Path("/content/data")                         # bản chép về ổ tạm để đọc nhanh
    DATA_PROCESSED = DRIVE / "data" / "processed"
    MODELS = DRIVE / "models"
    RESULTS = DRIVE / "results"
else:
    ROOT = Path(__file__).resolve().parents[1]
    DATA_RAW = ROOT / "data" / "raw"
    DATA_PROCESSED = ROOT / "data" / "processed"
    MODELS = ROOT / "models"
    RESULTS = ROOT / "results"

DATA_PICKLE = DATA_RAW / "data0.pickle"
LABEL_CSV = DATA_RAW / "label_names.csv"
PROCESSED_NPZ = DATA_PROCESSED / "gtsrb_clahe.npz"
NORM_STATS = DATA_PROCESSED / "norm_stats.npz"

FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
FAILURES = RESULTS / "failures"

# Tham số tiền xử lý: dùng chung cho huấn luyện, đánh giá và app
CLAHE_CLIP = 2.0
CLAHE_GRID = 4
SEED = 42
N_CLASSES = 43
