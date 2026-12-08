"""
plot_results.py - LƯU KẾT QUẢ (CSV) VÀ VẼ ĐỒ THỊ
==================================================

Tạo ra trong thư mục results/:
  ber_results.csv, ser_results.csv, mse_results.csv  - số liệu
  BER_vs_SNR.png      - BER theo SNR: lý thuyết + 3 bộ thu (so sánh ước lượng kênh)
  SER_vs_SNR.png      - SER theo SNR: tương tự
  ZF_vs_LMMSE.png     - so sánh bộ cân bằng ZF và LMMSE (BER và MSE) khi biết kênh
  MSE_vs_SNR.png      - sai số ước lượng kênh của LS và LMMSE
  constellation.png   - chòm sao trước và sau cân bằng (để thuyết trình)
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")           # vẽ ra file, không cần màn hình
import matplotlib.pyplot as plt

from evaluation import theory

MAIN = ["perfect_lmmse", "ls_lmmse", "lmmse_lmmse"]   # các bộ thu trên đồ thị BER/SER chính
STYLE = {
    "perfect_lmmse": dict(color="#1f5fa8", marker="o"),
    "ls_lmmse": dict(color="#d1495b", marker="s"),
    "lmmse_lmmse": dict(color="#2a9d8f", marker="^"),
    "perfect_zf": dict(color="#e08a1e", marker="x"),
    "perfect_lmmse_biased": dict(color="#7a4fa3", marker="v"),
}


def _save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save_csv(results, receivers, out_dir):
    snrs = [r["snr_db"] for r in results]
    keys = [rc.key for rc in receivers]
    _save_csv(os.path.join(out_dir, "ber_results.csv"), ["snr_db", "theory_rayleigh"] + keys,
              [[s, theory.ber_rayleigh(s)] + [r["counters"][k].ber for k in keys] for s, r in zip(snrs, results)])
    _save_csv(os.path.join(out_dir, "ser_results.csv"), ["snr_db", "theory_rayleigh"] + keys,
              [[s, theory.ser_rayleigh(s)] + [r["counters"][k].ser for k in keys] for s, r in zip(snrs, results)])
    _save_csv(os.path.join(out_dir, "mse_results.csv"),
              ["snr_db", "ch_est_mse_ls", "ch_est_mse_lmmse", "eq_mse_zf", "eq_mse_lmmse"],
              [[s, r["ch_mse_ls"], r["ch_mse_lmmse"], r["counters"]["perfect_zf"].mse,
                r["counters"]["perfect_lmmse"].mse] for s, r in zip(snrs, results)])


def _error_rate_plot(results, receivers, metric, out_path):
    snrs = np.array([r["snr_db"] for r in results])
    fine = np.linspace(snrs.min(), snrs.max(), 81)
    th = [theory.ber_rayleigh(s) if metric == "ber" else theory.ser_rayleigh(s) for s in fine]
    labels = {rc.key: rc.label for rc in receivers}

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.semilogy(fine, th, "k--", lw=1.3, label="Lý thuyết Rayleigh (biết kênh)")
    for k in MAIN:
        vals = np.array([getattr(r["counters"][k], metric) for r in results])
        ax.semilogy(snrs, np.where(vals > 0, vals, np.nan), lw=1.5, ms=5, label=labels[k], **STYLE[k])
    ax.set_xlabel("SNR = Es/N0 (dB)")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} của OFDM 64-QAM qua kênh Rayleigh")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.set_ylim(1e-5, 1)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ber_ser(results, receivers, out_dir):
    _error_rate_plot(results, receivers, "ber", os.path.join(out_dir, "BER_vs_SNR.png"))
    _error_rate_plot(results, receivers, "ser", os.path.join(out_dir, "SER_vs_SNR.png"))


def plot_zf_vs_lmmse(results, receivers, out_dir):
    """Trái: BER của ZF, LMMSE bỏ bias, LMMSE không bỏ bias. Phải: MSE đầu ra bộ cân bằng."""
    snrs = np.array([r["snr_db"] for r in results])
    labels = {rc.key: rc.label for rc in receivers}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for k in ["perfect_zf", "perfect_lmmse", "perfect_lmmse_biased"]:
        vals = np.array([r["counters"][k].ber for r in results])
        ls = "--" if k == "perfect_lmmse" else "-"
        a1.semilogy(snrs, np.where(vals > 0, vals, np.nan), ls=ls, lw=1.5, ms=5, label=labels[k], **STYLE[k])
    a1.set(xlabel="SNR = Es/N0 (dB)", ylabel="BER", title="BER: ZF và LMMSE (biết kênh)", ylim=(1e-5, 1))
    a1.grid(True, which="both", ls=":", alpha=0.5)
    a1.legend(fontsize=8.5, loc="lower left")

    for k, lab in [("perfect_zf", "ZF"), ("perfect_lmmse", "LMMSE")]:
        vals = np.array([r["counters"][k].mse for r in results])
        a2.semilogy(snrs, vals, lw=1.5, ms=5, label=f"MSE đầu ra {lab}", **STYLE[k])
    a2.set(xlabel="SNR = Es/N0 (dB)", ylabel="E|X_hat - X|^2", title="MSE sau cân bằng (biết kênh)")
    a2.grid(True, which="both", ls=":", alpha=0.5)
    a2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ZF_vs_LMMSE.png"), dpi=150)
    plt.close(fig)


def plot_channel_estimation_mse(results, out_dir):
    snrs = np.array([r["snr_db"] for r in results])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.semilogy(snrs, [r["ch_mse_ls"] for r in results], lw=1.5, ms=5, label="Ước lượng LS (+ nội suy tuyến tính)", **STYLE["ls_lmmse"])
    ax.semilogy(snrs, [r["ch_mse_lmmse"] for r in results], lw=1.5, ms=5, label="Ước lượng LMMSE", **STYLE["lmmse_lmmse"])
    ax.set(xlabel="SNR = Es/N0 (dB)", ylabel="E|H_hat - H|^2", title="Sai số ước lượng kênh")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "MSE_vs_SNR.png"), dpi=150)
    plt.close(fig)


def plot_constellation(Y_data, X_hat, snr_db, out_dir):
    """Chòm sao của các ký hiệu dữ liệu: (a) ngay sau FFT, (b) sau cân bằng."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, d, t in [(axs[0], Y_data, "(a) Sau FFT, chưa cân bằng"), (axs[1], X_hat, "(b) Sau cân bằng LMMSE")]:
        d = d.ravel()
        ax.plot(d.real, d.imag, ".", ms=1.5, alpha=0.5, color="#1f5fa8")
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal")
        ax.set(title=t, xlabel="I", ylabel="Q")
        ax.grid(True, ls=":", alpha=0.5)
    fig.suptitle(f"Chòm sao 64-QAM tại SNR = {snr_db} dB")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "constellation.png"), dpi=150)
    plt.close(fig)
