"""
plot_results.py - LƯU KẾT QUẢ (CSV) VÀ VẼ ĐỒ THỊ
==================================================

Tạo ra trong thư mục results/:

  Số liệu
    ber_results.csv, ser_results.csv   (kèm cột lý thuyết để đối chiếu)

  Hình
    BER_SER_LMMSE.png  BER và SER theo SNR của bộ thu chính (ước lượng LMMSE + cân bằng LMMSE)
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")           # vẽ thẳng ra file, không cần mở cửa sổ
import matplotlib.pyplot as plt

from evaluation import theory

SNR_LABEL = "SNR = Es/N0 (dB)"


# ---------------------------------------------------------------------- #
# Tiện ích nhỏ
# ---------------------------------------------------------------------- #
def _snrs(results):
    """Lấy mảng các mức SNR từ danh sách kết quả."""
    return np.array([r["snr_db"] for r in results])


def _metric(results, key, metric):
    """Lấy một đại lượng (ber hoặc ser) của một bộ thu qua mọi mức SNR."""
    vals = np.array([getattr(r["counters"][key], metric) for r in results])
    return np.where(vals > 0, vals, np.nan)        # 0 lỗi thì không vẽ được trên trục log


def _save_csv(path, header, rows):
    """Ghi một file CSV: dòng đầu là tên cột, các dòng sau là số liệu (UTF-8 để giữ tiếng Việt)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------- #
# Lưu số liệu
# ---------------------------------------------------------------------- #
def save_csv(results, receivers, out_dir):
    """Ghi 2 file CSV: BER và SER theo SNR (kèm cột lý thuyết để đối chiếu)."""
    keys = [rc.key for rc in receivers]
    # BER: lý thuyết Rayleigh, lý thuyết AWGN, AWGN mô phỏng, rồi từng bộ thu
    _save_csv(os.path.join(out_dir, "ber_results.csv"),
              ["snr_db", "theory_rayleigh", "theory_awgn", "awgn_sim"] + keys,
              [[r["snr_db"], theory.ber_rayleigh(r["snr_db"]), theory.ber_awgn(10 ** (r["snr_db"] / 10)),
                r["awgn"].ber] + [r["counters"][k].ber for k in keys] for r in results])
    # SER: cấu trúc giống hệt BER
    _save_csv(os.path.join(out_dir, "ser_results.csv"),
              ["snr_db", "theory_rayleigh", "theory_awgn", "awgn_sim"] + keys,
              [[r["snr_db"], theory.ser_rayleigh(r["snr_db"]), theory.ser_awgn(10 ** (r["snr_db"] / 10)),
                r["awgn"].ser] + [r["counters"][k].ser for k in keys] for r in results])


# ---------------------------------------------------------------------- #
# Hình BER và SER của bộ thu LMMSE
# ---------------------------------------------------------------------- #
def plot_ber_ser(results, out_dir, key="lmmse_lmmse"):
    """Vẽ BER và SER của bộ thu chính (ước lượng LMMSE + cân bằng LMMSE) trên cùng một hình."""
    snrs = _snrs(results)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.semilogy(snrs, _metric(results, key, "ber"), "-o", color="#1f3fbf", lw=2, ms=7,
                mfc="none", mew=2, label="Bit Error Rate (BER)")
    ax.semilogy(snrs, _metric(results, key, "ser"), "--s", color="#d62728", lw=2, ms=7,
                mfc="none", mew=2, label="Symbol Error Rate (SER)")
    ax.set(xlabel=SNR_LABEL, ylabel="BER / SER", xlim=(snrs.min() - 0.8, snrs.max() + 0.8),
           title="64-QAM OFDM over a 3-tap Rayleigh channel (LMMSE estimation + LMMSE equalizer)")
    ax.set_xticks(snrs[::2] if len(snrs) > 11 else snrs)
    ax.title.set_fontsize(11)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "BER_SER_LMMSE.png"), dpi=150)
    plt.close(fig)
