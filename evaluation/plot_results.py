"""
plot_results.py - LƯU KẾT QUẢ (CSV) VÀ VẼ ĐỒ THỊ
==================================================

Tạo ra trong thư mục results/:

  Số liệu
    ber_results.csv, ser_results.csv   (kèm cột lý thuyết để đối chiếu)

  Hình
    BER_vs_SNR.png   BER theo SNR: lý thuyết + 3 cách biết kênh + kênh AWGN tham chiếu
    SER_vs_SNR.png   SER theo SNR: tương tự
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")           # vẽ thẳng ra file, không cần mở cửa sổ
import matplotlib.pyplot as plt

from evaluation import theory

# Màu và ký hiệu cố định cho từng bộ thu, để mọi hình nhìn thống nhất
STYLE = {
    "perfect_lmmse": dict(color="#1f5fa8", marker="o"),
    "ls_lmmse": dict(color="#d1495b", marker="s"),
    "lmmse_lmmse": dict(color="#2a9d8f", marker="^"),
}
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


def _finish(fig, ax_list, path):
    """Kẻ lưới, chú giải, lưu file và đóng hình (giải phóng bộ nhớ)."""
    for ax in ax_list:
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
# Hình BER và SER
# ---------------------------------------------------------------------- #
def _error_rate_plot(results, receivers, metric, out_path):
    """Vẽ BER hoặc SER theo SNR cho 3 bộ thu, kèm lý thuyết và kênh AWGN tham chiếu."""
    snrs = _snrs(results)
    fine = np.linspace(snrs.min(), snrs.max(), 81)          # lưới mịn để vẽ đường lý thuyết trơn
    ray = theory.ber_rayleigh if metric == "ber" else theory.ser_rayleigh
    awgn = theory.ber_awgn if metric == "ber" else theory.ser_awgn

    fig, ax = plt.subplots(figsize=(7.5, 5))
    # Đường lý thuyết: Rayleigh (nét đứt đen) và AWGN (chấm xám) để thấy fading làm hại bao nhiêu
    ax.semilogy(fine, [ray(s) for s in fine], "k--", lw=1.3, label="Theory, Rayleigh (perfect CSI)")
    ax.semilogy(fine, [awgn(10 ** (s / 10)) for s in fine], ":", color="#555", lw=1.3,
                label="Theory, AWGN (no fading)")
    # Điểm mô phỏng kênh AWGN tham chiếu (phải nằm trên đường chấm)
    aw = np.array([getattr(r["awgn"], metric) for r in results])
    ax.semilogy(snrs, np.where(aw > 0, aw, np.nan), "+", color="#555", ms=8, label="Simulation, AWGN")
    # Ba bộ thu: biết kênh hoàn hảo, ước lượng LS, ước lượng LMMSE
    for rc in receivers:
        ax.semilogy(snrs, _metric(results, rc.key, metric), lw=1.5, ms=5, label=rc.label, **STYLE[rc.key])
    ax.set(xlabel=SNR_LABEL, ylabel=metric.upper(), ylim=(1e-5, 1),
           title=f"{metric.upper()} of 64-QAM OFDM over a Rayleigh channel")
    _finish(fig, [ax], out_path)


def plot_ber_ser(results, receivers, out_dir):
    """Vẽ 2 hình BER_vs_SNR.png và SER_vs_SNR.png."""
    _error_rate_plot(results, receivers, "ber", os.path.join(out_dir, "BER_vs_SNR.png"))
    _error_rate_plot(results, receivers, "ser", os.path.join(out_dir, "SER_vs_SNR.png"))
