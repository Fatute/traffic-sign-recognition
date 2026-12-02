#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_dataset.py
Tạo tập dữ liệu chuẩn từ data0.pickle (GTSRB, Kaggle "Traffic Signs Preprocessed").

Quy trình:
  1. Nạp và kiểm kê            5. Loại trùng, nhãn mâu thuẫn, rò rỉ train -> val/test
  2. Thống nhất định dạng      6. CLAHE (kênh L của LAB), cùng tham số cho mọi tập
  3. Kiểm tra nhãn bằng mắt    7. Tính mean/std từ TẬP TRAIN
  4. Đo chất lượng, gắn cờ     8. Kiểm tra tự động, đóng gói, ghi bản ghi

Hai chế độ:
  --inspect : chỉ đo chất lượng và xuất ảnh theo phân vị để BẠN chọn ngưỡng (chạy trước).
  (mặc định): chạy toàn bộ quy trình với ngưỡng đã chọn.

Ví dụ trên Colab:
  !python build_dataset.py --inspect
  !python build_dataset.py --flat 6 --blur 0.5
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # không có tqdm thì chạy không thanh tiến trình
    def tqdm(x, **kwargs):
        return x

N_CLASSES = 43
ROOT_DEFAULT = "/content/drive/MyDrive/traffic-sign"


# ----------------------------------------------------------------------------
# Tham số dòng lệnh
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pickle", default="/content/data/data0.pickle")
    p.add_argument("--labels", default="/content/data/label_names.csv", help="CSV số lớp -> tên biển (không bắt buộc)")
    p.add_argument("--out", default=f"{ROOT_DEFAULT}/data/processed", help="thư mục lưu tập dữ liệu chuẩn")
    p.add_argument("--results", default=f"{ROOT_DEFAULT}/results", help="thư mục lưu hình và bảng số liệu")
    p.add_argument("--inspect", action="store_true", help="chỉ đo chất lượng và xuất ảnh để chọn ngưỡng")

    g = p.add_argument_group("CLAHE")
    g.add_argument("--clip", type=float, default=2.0, help="clipLimit")
    g.add_argument("--grid", type=int, default=4, help="tileGridSize (grid x grid)")

    g = p.add_argument_group("Ngưỡng lọc (chỉ áp cho tập train). Đặt giá trị không có tác dụng để tắt: 0 hoặc >1")
    g.add_argument("--flat", type=float, default=6.0, help="loại nếu độ lệch chuẩn sau CLAHE < giá trị này")
    g.add_argument("--dark", type=float, default=0.98, help="loại nếu tỉ lệ pixel gần đen > giá trị này")
    g.add_argument("--bright", type=float, default=0.98, help="loại nếu tỉ lệ pixel gần trắng > giá trị này")
    g.add_argument("--blur", type=float, default=0.5, help="loại nếu phương sai Laplacian < giá trị này (0 = tắt)")
    g.add_argument("--max_remove_pct", type=float, default=5.0,
                   help="dừng lại nếu tổng ảnh bị loại vượt tỉ lệ % này của train (bảo vệ khi ngưỡng sai)")
    g.add_argument("--max_class_loss_pct", type=float, default=10.0, help="cảnh báo nếu một lớp mất quá % này")
    p.add_argument("--force", action="store_true", help="bỏ qua giới hạn --max_remove_pct")

    p.add_argument("--no_raw", action="store_true", help="không lưu bản ảnh đã lọc nhưng chưa CLAHE")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def log(msg=""):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# Bước 1-2: nạp, kiểm kê, thống nhất định dạng
# ----------------------------------------------------------------------------
def pick(d, names):
    if isinstance(names, str):
        names = (names,)
    for n in names:
        if n in d:
            return d[n]
    raise KeyError(f"Không thấy khóa nào trong {names}. Khóa có trong file: {list(d.keys())}")


def load_pickle(path):
    log(f"Nạp {path}")
    log("  (pickle có thể chạy mã tùy ý: chỉ nạp file từ nguồn đáng tin)")
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    if not isinstance(d, dict):
        raise TypeError(f"Kỳ vọng dict, nhận {type(d)}")
    log("  Khóa: " + ", ".join(f"{k}{tuple(v.shape) if hasattr(v, 'shape') else ''}" for k, v in d.items()))
    return d


def to_hwc_uint8(X, name):
    """Đưa ảnh về (N, H, W, 3) uint8, thứ tự RGB; từ chối dữ liệu đã chuẩn hóa hoặc ảnh xám."""
    X = np.asarray(X)
    if X.ndim != 4:
        raise ValueError(f"{name}: kỳ vọng mảng 4 chiều, nhận shape {X.shape}")
    if X.shape[-1] != 3 and X.shape[1] == 3:  # (N,3,H,W) -> (N,H,W,3)
        X = X.transpose(0, 2, 3, 1)
    if X.shape[-1] != 3:
        raise ValueError(f"{name}: không phải ảnh 3 kênh (shape {X.shape}). Có thể đã nạp nhầm file ảnh xám.")
    if X.dtype != np.uint8:
        lo, hi = float(X.min()), float(X.max())
        if lo < 0 or hi > 255.5 or hi <= 1.0:
            raise ValueError(f"{name}: giá trị {lo:.3f}..{hi:.3f} có vẻ đã được chuẩn hóa, "
                             f"không phải ảnh gốc 0..255. Hãy dùng đúng data0.pickle.")
        X = np.rint(X).astype(np.uint8)
    return np.ascontiguousarray(X)


def to_labels(y):
    y = np.asarray(y)
    if y.ndim == 2:  # one-hot
        y = y.argmax(1)
    return y.astype(np.int64).ravel()


def load_names(path):
    if path and Path(path).exists():
        df = pd.read_csv(path)
        idc = "ClassId" if "ClassId" in df.columns else df.columns[0]
        nmc = "SignName" if "SignName" in df.columns else df.columns[1]
        return {int(a): str(b) for a, b in zip(df[idc], df[nmc])}
    log("  (không có file tên lớp, sẽ hiển thị số lớp)")
    return {}


# ----------------------------------------------------------------------------
# Bước 3: kiểm tra nhãn bằng mắt
# ----------------------------------------------------------------------------
def gallery(X, idx, titles, path, ncols=8, suptitle=""):
    n = len(idx)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.7, nrows * 2.0))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i, t in zip(axes, idx, titles):
        ax.imshow(X[i])
        ax.set_title(t, fontsize=6)
    fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def label_check_figures(X, y, names, fig_dir, rng, n_figs=3):
    for k in range(n_figs):
        idx = [int(rng.choice(np.where(y == c)[0])) for c in range(N_CLASSES) if (y == c).any()]
        titles = [f"{y[i]}: {names.get(int(y[i]), '')[:22]}" for i in idx]
        gallery(X, idx, titles, fig_dir / f"label_check_{k + 1}.png", ncols=9,
                suptitle="Mỗi ảnh một lớp: tiêu đề (số lớp: tên) phải khớp với hình biển")
    stop = names.get(14, "")
    if stop and "stop" not in stop.lower():
        log(f"  CẢNH BÁO: lớp 14 trong bảng tên là '{stop}', chuẩn GTSRB là STOP. Bảng tên có thể lệch nhãn.")


# ----------------------------------------------------------------------------
# Bước 4: đo chất lượng từng ảnh
# ----------------------------------------------------------------------------
def make_clahe(clip, grid):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))


def compute_metrics(X, clahe, desc):
    m = np.empty((len(X), 6), dtype=np.float64)
    for i in tqdm(range(len(X)), desc=desc):
        g = cv2.cvtColor(X[i], cv2.COLOR_RGB2GRAY)
        m[i, 0] = g.mean()
        m[i, 1] = g.std()
        m[i, 2] = cv2.Laplacian(g, cv2.CV_64F).var()
        m[i, 3] = (g < 10).mean()
        m[i, 4] = (g > 245).mean()
        m[i, 5] = clahe.apply(g).std()
    return pd.DataFrame(m, columns=["mean", "std", "lap_var", "dark_frac", "bright_frac", "std_after"])


def add_flags(df, a):
    df["flag_flat"] = df["std_after"] < a.flat
    df["flag_dark"] = df["dark_frac"] > a.dark
    df["flag_bright"] = df["bright_frac"] > a.bright
    df["flag_blur"] = df["lap_var"] < a.blur
    return df


def percentile_sheet(X, df, col, ascending, path, pcts=(0, 0.1, 0.5, 1, 2, 5), per_row=8):
    """Mỗi hàng là các ảnh bắt đầu từ một mức phân vị của chỉ số: để tìm điểm 'đọc được' / 'không đọc được'."""
    order = np.argsort(df[col].values)
    if not ascending:
        order = order[::-1]
    fig, axes = plt.subplots(len(pcts), per_row, figsize=(per_row * 1.7, len(pcts) * 2.0))
    for r, p in enumerate(pcts):
        start = int(len(order) * p / 100)
        for c in range(per_row):
            ax = axes[r, c]
            ax.axis("off")
            j = start + c
            if j < len(order):
                i = order[j]
                ax.imshow(X[i])
                ax.set_title(f"{p}% | {col}={df[col].values[i]:.2f}", fontsize=6)
    fig.suptitle(f"{col} ({'thấp -> cao' if ascending else 'cao -> thấp'}): hàng = mức phân vị bắt đầu", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Bước 5: trùng lặp, mâu thuẫn nhãn, rò rỉ
# ----------------------------------------------------------------------------
def hashes(X):
    return np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])


# ----------------------------------------------------------------------------
# Bước 6-7: CLAHE trên kênh L, thống kê chuẩn hóa
# ----------------------------------------------------------------------------
def apply_clahe(img_rgb, clahe):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)


def clahe_dataset(X, clahe, desc):
    out = np.empty_like(X)
    for i in tqdm(range(len(X)), desc=desc):
        out[i] = apply_clahe(X[i], clahe)
    return out


def channel_stats(X, chunk=10000):
    n, s, s2 = 0, np.zeros(3), np.zeros(3)
    for i in range(0, len(X), chunk):
        c = X[i:i + chunk].astype(np.float64) / 255.0
        n += c.shape[0] * c.shape[1] * c.shape[2]
        s += c.sum(axis=(0, 1, 2))
        s2 += (c ** 2).sum(axis=(0, 1, 2))
    mean = s / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))


# ----------------------------------------------------------------------------
# Bước 8: kiểm tra tự động
# ----------------------------------------------------------------------------
def validate(X, y, name):
    assert X.ndim == 4 and X.shape[1:] == (32, 32, 3), f"{name}: sai shape {X.shape}"
    assert X.dtype == np.uint8, f"{name}: sai dtype {X.dtype}"
    assert len(X) == len(y), f"{name}: số ảnh và số nhãn khác nhau"
    assert y.min() >= 0 and y.max() < N_CLASSES, f"{name}: nhãn nằm ngoài 0..{N_CLASSES - 1}"
    assert len(np.unique(y)) == N_CLASSES, f"{name}: thiếu lớp ({len(np.unique(y))}/{N_CLASSES})"
    log(f"  {name:6s} OK  {len(X):6d} ảnh")


# ----------------------------------------------------------------------------
# Chạy
# ----------------------------------------------------------------------------
def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    out, res = Path(a.out), Path(a.results)
    fig_dir, met_dir = res / "figures", res / "metrics"
    for p in (out, fig_dir, met_dir):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # --- 1-2. Nạp, kiểm kê, thống nhất định dạng ---------------------------------
    log("\n[1-2] Nạp, kiểm kê, thống nhất định dạng")
    d = load_pickle(a.pickle)
    X, Y = {}, {}
    for split, (xk, yk) in {
        "train": ("x_train", "y_train"),
        "val": (("x_validation", "x_valid", "x_val"), ("y_validation", "y_valid", "y_val")),
        "test": ("x_test", "y_test"),
    }.items():
        X[split] = to_hwc_uint8(pick(d, xk), split)
        Y[split] = to_labels(pick(d, yk))
        assert len(X[split]) == len(Y[split]), f"{split}: số ảnh {len(X[split])} khác số nhãn {len(Y[split])}"
        log(f"  {split:6s} {X[split].shape} {X[split].dtype} nhãn {Y[split].min()}..{Y[split].max()} "
            f"({len(np.unique(Y[split]))} lớp)")
    # Tên lớp: ưu tiên khóa 'labels' nằm ngay trong pickle (cùng nguồn với nhãn), CSV chỉ để đối chiếu
    pkl_names = {}
    if "labels" in d and len(d["labels"]) == N_CLASSES:
        pkl_names = {i: str(t) for i, t in enumerate(d["labels"])}
    del d
    names = load_names(a.labels)
    if pkl_names:
        if names:
            diff = [i for i in range(N_CLASSES)
                    if names.get(i, "").strip().lower() != pkl_names[i].strip().lower()]
            if diff:
                i = diff[0]
                log(f"  Lưu ý: tên lớp trong CSV khác khóa 'labels' ở {len(diff)} lớp "
                    f"(ví dụ lớp {i}: CSV='{names.get(i)}' | pickle='{pkl_names[i]}'). Dùng tên trong pickle.")
        names = pkl_names
        log(f"  Tên lớp lấy từ khóa 'labels' của pickle (lớp 14: {names.get(14)})")

    # --- 3. Kiểm tra nhãn ----------------------------------------------------------
    log("\n[3] Kiểm tra nhãn: xem figures/label_check_*.png")
    label_check_figures(X["train"], Y["train"], names, fig_dir, rng)

    # --- 4. Đo chất lượng ------------------------------------------------------------
    log("\n[4] Đo chất lượng ảnh")
    clahe = make_clahe(a.clip, a.grid)
    M = {s: compute_metrics(X[s], clahe, f"đo {s}") for s in ("train", "val", "test")}
    log(M["train"].describe(percentiles=[.001, .01, .05, .5, .95, .99]).round(2).to_string())

    if a.inspect:
        for col, asc in [("std_after", True), ("lap_var", True), ("mean", True), ("mean", False),
                         ("dark_frac", False), ("bright_frac", False)]:
            tag = f"{col}_{'asc' if asc else 'desc'}"
            percentile_sheet(X["train"], M["train"], col, asc, fig_dir / f"inspect_{tag}.png")
        log(f"\nĐã lưu ảnh theo phân vị vào {fig_dir}/inspect_*.png")
        log("Mở từng ảnh, tìm mức mà ảnh chuyển từ 'không đọc được' sang 'đọc được', rồi chọn ngưỡng:")
        log("  --flat (std_after), --blur (lap_var), --dark, --bright")
        log("Sau đó chạy lại KHÔNG có --inspect.")
        return

    tr = add_flags(M["train"].copy(), a)
    tr["label"] = Y["train"]
    tr["orig_idx"] = np.arange(len(tr))

    # --- 5. Trùng lặp, mâu thuẫn, rò rỉ ------------------------------------------------
    log("\n[5] Trùng lặp, mâu thuẫn nhãn, rò rỉ")
    H = {s: hashes(X[s]) for s in ("train", "val", "test")}
    tr["flag_dup"] = pd.Series(H["train"]).duplicated(keep="first").values
    nun = pd.DataFrame({"h": H["train"], "y": Y["train"]}).groupby("h")["y"].transform("nunique")
    tr["flag_conflict"] = (nun > 1).values
    tr["flag_leak_val"] = np.isin(H["train"], H["val"])
    tr["flag_leak_test"] = np.isin(H["train"], H["test"])
    log(f"  Trùng trong train (bản thứ 2 trở đi): {tr.flag_dup.sum()}")
    log(f"  Cùng ảnh nhưng khác nhãn trong train : {tr.flag_conflict.sum()}")
    log(f"  Ảnh train trùng với val              : {tr.flag_leak_val.sum()}")
    log(f"  Ảnh train trùng với test             : {tr.flag_leak_test.sum()}")
    log(f"  (chỉ báo cáo) ảnh val trùng với test  : {np.isin(H['val'], H['test']).sum()}")
    log("  Lưu ý: mã băm chỉ bắt ảnh giống hệt từng pixel, không bắt ảnh gần giống (bản augmentation).")

    flag_cols = ["flag_flat", "flag_dark", "flag_bright", "flag_blur",
                 "flag_dup", "flag_conflict", "flag_leak_val", "flag_leak_test"]
    tr["remove"] = tr[flag_cols].any(axis=1)
    keep = ~tr["remove"].values

    log("\n  Số ảnh train bị gắn cờ theo từng lý do (một ảnh có thể có nhiều cờ):")
    log(tr[flag_cols + ["remove"]].sum().to_string())
    pct = tr["remove"].mean() * 100
    log(f"  Tổng loại: {tr['remove'].sum()} / {len(tr)} ({pct:.2f}%)")
    if pct > a.max_remove_pct and not a.force:
        log(f"\nDỪNG: tỉ lệ loại {pct:.2f}% vượt giới hạn {a.max_remove_pct}%. Ngưỡng có thể quá chặt.")
        log("Chạy --inspect để xem lại, hoặc thêm --force nếu chắc chắn.")
        sys.exit(1)

    cls = tr.groupby("label")["remove"].agg(removed="sum", total="size")
    cls["pct"] = (cls["removed"] / cls["total"] * 100).round(1)
    bad = cls[cls["pct"] > a.max_class_loss_pct]
    if len(bad):
        log(f"  CẢNH BÁO: lớp mất hơn {a.max_class_loss_pct}% ảnh:\n" + bad.to_string())

    # ảnh val/test: chỉ gắn cờ để thống kê, KHÔNG loại
    for s in ("val", "test"):
        M[s] = add_flags(M[s], a)
        n_flag = int(M[s][["flag_flat", "flag_dark", "flag_bright", "flag_blur"]].any(axis=1).sum())
        log(f"  {s}: {n_flag} ảnh kém chất lượng theo cùng ngưỡng (giữ nguyên, chỉ thống kê)")

    # hình ảnh bị loại
    rm = tr[tr["remove"]].sort_values("std_after")
    if len(rm):
        sel = rm.head(24)
        why = lambda r: ",".join(c.replace("flag_", "") for c in flag_cols if r[c])
        gallery(X["train"], sel["orig_idx"].astype(int).tolist(),
                [f"{int(r.label)} | {why(r)}" for _, r in sel.iterrows()],
                fig_dir / "removed_examples.png", suptitle="Ảnh bị loại khỏi tập train (lớp | lý do)")

    # --- 6. Lọc rồi CLAHE ----------------------------------------------------------------
    log("\n[6] Lọc tập train, rồi CLAHE cho cả ba tập")
    Xtr_raw, ytr = X["train"][keep], Y["train"][keep]
    Xc = {"train": clahe_dataset(Xtr_raw, clahe, "CLAHE train"),
          "val": clahe_dataset(X["val"], clahe, "CLAHE val"),
          "test": clahe_dataset(X["test"], clahe, "CLAHE test")}
    Yc = {"train": ytr, "val": Y["val"], "test": Y["test"]}

    # --- 7. mean/std từ tập train (sau CLAHE) ------------------------------------------------
    log("\n[7] Mean/std từ tập train sau CLAHE")
    mean, std = channel_stats(Xc["train"])
    log(f"  mean={mean.round(4).tolist()}  std={std.round(4).tolist()}")

    # --- 8. Kiểm tra, đóng gói ------------------------------------------------------------------
    log("\n[8] Kiểm tra tự động")
    for s in ("train", "val", "test"):
        validate(Xc[s], Yc[s], s)
    h_kept = H["train"][keep]
    assert not np.isin(h_kept, np.concatenate([H["val"], H["test"]])).any(), "Còn ảnh train trùng val/test"
    assert not pd.Series(h_kept).duplicated().any(), "Còn ảnh trùng trong train"
    log("  Không còn trùng lặp hay rò rỉ.")

    log("\nĐóng gói")
    np.savez_compressed(out / "gtsrb_clahe.npz",
                        x_train=Xc["train"], y_train=Yc["train"],
                        x_val=Xc["val"], y_val=Yc["val"],
                        x_test=Xc["test"], y_test=Yc["test"],
                        kept_idx_train=np.where(keep)[0])
    if not a.no_raw:  # bản chưa CLAHE, dùng cho thí nghiệm ablation
        np.savez_compressed(out / "gtsrb_filtered_raw.npz",
                            x_train=Xtr_raw, y_train=ytr,
                            x_val=X["val"], y_val=Y["val"],
                            x_test=X["test"], y_test=Y["test"])
    np.savez(out / "norm_stats.npz", mean=mean, std=std)

    # bản ghi từng ảnh
    man = [pd.DataFrame({"split": "train", "orig_idx": tr["orig_idx"], "label": tr["label"],
                         "kept": keep, "reasons": tr.apply(
                             lambda r: ",".join(c.replace("flag_", "") for c in flag_cols if r[c]), axis=1)})]
    for s in ("val", "test"):
        flagged = M[s][["flag_flat", "flag_dark", "flag_bright", "flag_blur"]].any(axis=1)
        man.append(pd.DataFrame({"split": s, "orig_idx": np.arange(len(Y[s])), "label": Y[s],
                                 "kept": True, "reasons": np.where(flagged, "low_quality_info_only", "")}))
    pd.concat(man).to_csv(out / "manifest.csv", index=False)
    tr[tr["remove"]].to_csv(met_dir / "removed_train_images.csv", index=False)
    cls.to_csv(met_dir / "removed_by_class.csv")

    counts = pd.DataFrame({
        "train_before": np.bincount(Y["train"], minlength=N_CLASSES),
        "train_after": np.bincount(ytr, minlength=N_CLASSES),
        "val": np.bincount(Y["val"], minlength=N_CLASSES),
        "test": np.bincount(Y["test"], minlength=N_CLASSES)})
    counts.insert(0, "name", [names.get(i, "") for i in range(N_CLASSES)])
    counts.index.name = "class_id"
    counts.to_csv(met_dir / "class_counts.csv")

    funnel = pd.DataFrame([
        {"tap": "train", "truoc": len(Y["train"]), "sau": int(keep.sum()), "loai": int((~keep).sum())},
        {"tap": "val", "truoc": len(Y["val"]), "sau": len(Y["val"]), "loai": 0},
        {"tap": "test", "truoc": len(Y["test"]), "sau": len(Y["test"]), "loai": 0}])
    funnel.to_csv(met_dir / "funnel.csv", index=False)

    cfg = {"source": str(a.pickle),
           "clahe": {"clipLimit": a.clip, "tileGridSize": [a.grid, a.grid], "color_space": "LAB (kênh L)"},
           "thresholds": {"flat_std_after": a.flat, "dark_frac": a.dark, "bright_frac": a.bright,
                          "blur_lap_var": a.blur},
           "normalize": {"mean": mean.tolist(), "std": std.tolist(), "scale": 255.0, "computed_on": "train sau CLAHE"},
           "counts": funnel.to_dict("records"), "seed": a.seed, "n_classes": N_CLASSES}
    (out / "preprocess_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # hình cho báo cáo
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(np.arange(N_CLASSES) - 0.2, counts["train_before"], 0.4, label="Trước lọc")
    ax.bar(np.arange(N_CLASSES) + 0.2, counts["train_after"], 0.4, label="Sau lọc")
    ax.set_xlabel("Lớp")
    ax.set_ylabel("Số ảnh train")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "class_dist_before_after.png", dpi=200)
    plt.close(fig)

    dark_idx = np.argsort(Xtr_raw.reshape(len(Xtr_raw), -1).mean(axis=1))[:8]
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
    for j, i in enumerate(dark_idx):
        axes[0, j].imshow(Xtr_raw[i])
        axes[1, j].imshow(Xc["train"][i])
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    axes[0, 0].set_title("Gốc", loc="left")
    axes[1, 0].set_title("CLAHE", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "clahe_before_after.png", dpi=200)
    plt.close(fig)

    log("\n=== TÓM TẮT ===")
    log(funnel.to_string(index=False))
    log(f"\nDữ liệu : {out}/gtsrb_clahe.npz" + ("" if a.no_raw else " và gtsrb_filtered_raw.npz"))
    log(f"Mean/std: {out}/norm_stats.npz  (nhớ chép vào models/ để app dùng)")
    log(f"Số liệu : {met_dir}   Hình: {fig_dir}")
    log(f"Hoàn tất sau {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
