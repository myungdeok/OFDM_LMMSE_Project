import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _metric(results, key, metric):
    """Lấy BER hoặc SER của một bộ thu qua mọi mức SNR (0 lỗi -> nan để vẽ trục log)."""
    vals = np.array([getattr(r["counters"][key], metric) for r in results])
    return np.where(vals > 0, vals, np.nan)


def save_csv(results, receivers, out_dir):
    """Ghi ber_results.csv và ser_results.csv."""
    keys = [rc.key for rc in receivers]
    for metric in ("ber", "ser"):
        with open(os.path.join(out_dir, f"{metric}_results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["snr_db", "awgn_sim"] + keys)
            for r in results:
                w.writerow([r["snr_db"], getattr(r["awgn"], metric)]
                           + [getattr(r["counters"][k], metric) for k in keys])


def plot_ber_ser(results, out_dir, key="lmmse_lmmse"):
    """Vẽ BER và SER theo SNR của bộ thu LMMSE."""
    snrs = np.array([r["snr_db"] for r in results])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.semilogy(snrs, _metric(results, key, "ber"), "-o", color="#1f3fbf", lw=2, ms=7,
                mfc="none", mew=2, label="Bit Error Rate (BER)")
    ax.semilogy(snrs, _metric(results, key, "ser"), "--s", color="#d62728", lw=2, ms=7,
                mfc="none", mew=2, label="Symbol Error Rate (SER)")
    ax.set(xlabel="SNR = Es/N0 (dB)", ylabel="BER / SER", xlim=(snrs.min() - 0.8, snrs.max() + 0.8),
           title="64-QAM OFDM over a 3-tap Rayleigh channel (LMMSE estimation + LMMSE equalizer)")
    ax.set_xticks(snrs[::2] if len(snrs) > 11 else snrs)
    ax.title.set_fontsize(11)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "BER_SER_LMMSE.png"), dpi=150)
    plt.close(fig)
