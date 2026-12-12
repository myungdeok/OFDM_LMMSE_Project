"""
plot_results.py - LƯU KẾT QUẢ (CSV) VÀ VẼ ĐỒ THỊ
==================================================

Tạo ra trong thư mục results/:

  Số liệu
    ber_results.csv, ser_results.csv, mse_results.csv   (mô phỏng chính)
    cp_experiment.csv, channel_profiles.csv              (2 thí nghiệm phụ)

  Hình kết quả chính
    BER_vs_SNR.png          BER theo SNR: lý thuyết + 3 cách biết kênh + kênh AWGN tham chiếu
    SER_vs_SNR.png          SER theo SNR: tương tự
    ZF_vs_LMMSE.png         so sánh các bộ cân bằng (BER và MSE) khi biết kênh
    MSE_vs_SNR.png          sai số ước lượng kênh của LS và LMMSE (mô phỏng + lý thuyết)

  Hình minh họa (dùng khi thuyết trình / viết báo cáo)
    constellation.png            chòm sao trước và sau cân bằng
    channel_estimate_example.png |H[k]| thật so với ước lượng LS và LMMSE trên 1 ký hiệu
    CP_experiment.png            thí nghiệm độ dài CP (experiments.py)
    channel_profiles.png         thí nghiệm kiểu kênh (experiments.py)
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
    "perfect_zf": dict(color="#e08a1e", marker="x"),
    "perfect_lmmse_biased": dict(color="#7a4fa3", marker="v"),
    "no_eq": dict(color="#8c8c8c", marker="d"),
}
MAIN = ["perfect_lmmse", "ls_lmmse", "lmmse_lmmse"]   # 3 bộ thu trên đồ thị BER/SER chính
SNR_LABEL = "SNR = Es/N0 (dB)"


# ---------------------------------------------------------------------- #
# Tiện ích nhỏ
# ---------------------------------------------------------------------- #
def _snrs(results):
    """Lấy mảng các mức SNR từ danh sách kết quả."""
    return np.array([r["snr_db"] for r in results])


def _metric(results, key, metric):
    """Lấy một đại lượng (ber/ser/mse) của một bộ thu qua mọi mức SNR."""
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
    """Ghi 3 file CSV: BER, SER và MSE theo SNR (kèm cột lý thuyết để đối chiếu)."""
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
    # MSE: sai số ước lượng kênh (LS, LMMSE) và MSE đầu ra bộ cân bằng (ZF, LMMSE)
    _save_csv(os.path.join(out_dir, "mse_results.csv"),
              ["snr_db", "ch_est_mse_ls", "ch_est_mse_ls_theory", "ch_est_mse_lmmse",
               "ch_est_mse_lmmse_theory", "eq_mse_zf", "eq_mse_lmmse", "eq_mse_lmmse_theory"],
              [[r["snr_db"], r["ch_mse_ls"], r["ch_mse_ls_theory"], r["ch_mse_lmmse"],
                r["ch_mse_lmmse_theory"], r["counters"]["perfect_zf"].mse,
                r["counters"]["perfect_lmmse"].mse, theory.mse_lmmse_rayleigh(r["snr_db"])]
               for r in results])


def save_experiment_csv(results_by_cp, results_by_profile, out_dir):
    """Ghi số liệu 2 thí nghiệm phụ: BER theo SNR cho từng độ dài CP và từng kiểu kênh."""
    # Thí nghiệm CP: mỗi cột là một độ dài CP (máy thu biết kênh)
    cps = list(results_by_cp)
    snrs = _snrs(results_by_cp[cps[0]])
    _save_csv(os.path.join(out_dir, "cp_experiment.csv"), ["snr_db"] + [f"ber_cp{cp}" for cp in cps],
              [[s] + [results_by_cp[cp][i]["counters"]["perfect_lmmse"].ber for cp in cps]
               for i, s in enumerate(snrs)])
    # Thí nghiệm kiểu kênh: mỗi dòng là (kiểu kênh, SNR, BER của 3 cách biết kênh)
    rows = []
    for label, res in results_by_profile.items():
        for r in res:
            rows.append([label, r["snr_db"]] + [r["counters"][k].ber for k in MAIN])
    _save_csv(os.path.join(out_dir, "channel_profiles.csv"), ["kenh", "snr_db"] + [f"ber_{k}" for k in MAIN], rows)


# ---------------------------------------------------------------------- #
# Hình kết quả chính
# ---------------------------------------------------------------------- #
def _error_rate_plot(results, receivers, metric, out_path):
    """Vẽ BER hoặc SER theo SNR cho 3 bộ thu chính, kèm lý thuyết và kênh AWGN tham chiếu."""
    snrs = _snrs(results)
    fine = np.linspace(snrs.min(), snrs.max(), 81)          # lưới mịn để vẽ đường lý thuyết trơn
    ray = theory.ber_rayleigh if metric == "ber" else theory.ser_rayleigh
    awgn = theory.ber_awgn if metric == "ber" else theory.ser_awgn
    labels = {rc.key: rc.label for rc in receivers}

    fig, ax = plt.subplots(figsize=(7.5, 5))
    # Đường lý thuyết: Rayleigh (nét đứt đen) và AWGN (chấm xám) để thấy fading làm hại bao nhiêu
    ax.semilogy(fine, [ray(s) for s in fine], "k--", lw=1.3, label="Theory, Rayleigh (perfect CSI)")
    ax.semilogy(fine, [awgn(10 ** (s / 10)) for s in fine], ":", color="#555", lw=1.3,
                label="Theory, AWGN (no fading)")
    # Điểm mô phỏng kênh AWGN tham chiếu (phải nằm trên đường chấm)
    aw = np.array([getattr(r["awgn"], metric) for r in results])
    ax.semilogy(snrs, np.where(aw > 0, aw, np.nan), "+", color="#555", ms=8, label="Simulation, AWGN")
    # Ba bộ thu chính
    for k in MAIN:
        ax.semilogy(snrs, _metric(results, k, metric), lw=1.5, ms=5, label=labels[k], **STYLE[k])
    ax.set(xlabel=SNR_LABEL, ylabel=metric.upper(), ylim=(1e-5, 1),
           title=f"{metric.upper()} of 64-QAM OFDM over a Rayleigh channel")
    _finish(fig, [ax], out_path)


def plot_ber_ser(results, receivers, out_dir):
    """Vẽ 2 hình BER_vs_SNR.png và SER_vs_SNR.png."""
    _error_rate_plot(results, receivers, "ber", os.path.join(out_dir, "BER_vs_SNR.png"))
    _error_rate_plot(results, receivers, "ser", os.path.join(out_dir, "SER_vs_SNR.png"))


def plot_zf_vs_lmmse(results, receivers, out_dir):
    """Trái: BER của các bộ cân bằng khi biết kênh. Phải: MSE đầu ra bộ cân bằng."""
    snrs = _snrs(results)
    labels = {rc.key: rc.label for rc in receivers}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # --- BER: không cân bằng, ZF, LMMSE bỏ bias (nét đứt vì trùng ZF), LMMSE không bỏ bias ---
    for k in ["no_eq", "perfect_zf", "perfect_lmmse", "perfect_lmmse_biased"]:
        ls = "--" if k == "perfect_lmmse" else "-"
        a1.semilogy(snrs, _metric(results, k, "ber"), ls=ls, lw=1.5, ms=5, label=labels[k], **STYLE[k])
    a1.set(xlabel=SNR_LABEL, ylabel="BER", ylim=(1e-5, 1), title="BER of the equalizers (perfect CSI)")

    # --- MSE: ZF, LMMSE và đường lý thuyết của LMMSE ---
    a2.semilogy(snrs, _metric(results, "perfect_zf", "mse"), lw=1.5, ms=5, label="ZF output MSE", **STYLE["perfect_zf"])
    a2.semilogy(snrs, _metric(results, "perfect_lmmse", "mse"), lw=0, ms=6, label="LMMSE output MSE (simulation)",
                **STYLE["perfect_lmmse"])
    a2.semilogy(snrs, [theory.mse_lmmse_rayleigh(s) for s in snrs], "k--", lw=1.2, label="LMMSE output MSE (theory)")
    a2.set(xlabel=SNR_LABEL, ylabel="E|X_hat - X|^2", title="MSE after equalization (perfect CSI)")
    _finish(fig, [a1, a2], os.path.join(out_dir, "ZF_vs_LMMSE.png"))


def plot_channel_estimation_mse(results, out_dir):
    """Sai số ước lượng kênh E|H_hat - H|^2: điểm = mô phỏng, đường = lý thuyết."""
    snrs = _snrs(results)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, est, name in [("ls_lmmse", "ls", "LS (+ linear interpolation)"), ("lmmse_lmmse", "lmmse", "LMMSE")]:
        ax.semilogy(snrs, [r[f"ch_mse_{est}"] for r in results], lw=0, ms=6, label=f"{name}, simulation", **STYLE[k])
        ax.semilogy(snrs, [r[f"ch_mse_{est}_theory"] for r in results], "-", lw=1.2, color=STYLE[k]["color"],
                    label=f"{name}, theory")
    ax.set(xlabel=SNR_LABEL, ylabel="E|H_hat - H|^2", title="Channel estimation error")
    _finish(fig, [ax], os.path.join(out_dir, "MSE_vs_SNR.png"))


# ---------------------------------------------------------------------- #
# Hình minh họa
# ---------------------------------------------------------------------- #
def plot_constellation(Y_data, X_hat, snr_db, out_dir):
    """Chòm sao của các ký hiệu dữ liệu: (a) ngay sau FFT, (b) sau cân bằng."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, d, t in [(axs[0], Y_data, "(a) After FFT, before equalization"),
                     (axs[1], X_hat, "(b) After LMMSE equalization (perfect CSI, unbiased)")]:
        d = d.ravel()
        ax.plot(d.real, d.imag, ".", ms=1.5, alpha=0.5, color="#1f5fa8")
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal")
        ax.set(title=t, xlabel="I", ylabel="Q")
        ax.grid(True, ls=":", alpha=0.5)
    fig.suptitle(f"64-QAM constellation at SNR = {snr_db:g} dB")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "constellation.png"), dpi=150)
    plt.close(fig)


def plot_channel_estimate_example(H_true, H_ls, H_lmmse, pilot_idx, snr_db, out_dir):
    """|H[k]| thật so với ước lượng LS và LMMSE trên một ký hiệu OFDM có fading sâu."""
    k = np.arange(len(H_true))
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.plot(k, np.abs(H_true), "k-", lw=2, label="True channel |H[k]|")
    ax.plot(k, np.abs(H_ls), "-", lw=1.3, **STYLE["ls_lmmse"], ms=3, label="LS estimate")
    ax.plot(k, np.abs(H_lmmse), "-", lw=1.3, **STYLE["lmmse_lmmse"], ms=3, label="LMMSE estimate")
    # Đánh dấu vị trí pilot ở đáy hình
    ax.plot(pilot_idx, np.zeros(len(pilot_idx)), "|", color="#e08a1e", ms=14, mew=2, label="Pilot positions")
    ax.set(xlabel="Subcarrier index k", ylabel="|H[k]|",
           title=f"Channel estimation example on one OFDM symbol (SNR = {snr_db:g} dB)")
    ax.set_ylim(bottom=-0.05)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "channel_estimate_example.png"), dpi=150)
    plt.close(fig)


def plot_cp_experiment(results_by_cp, channel_len, out_dir):
    """BER theo SNR với nhiều độ dài CP (máy thu biết kênh)."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["#d1495b", "#e08a1e", "#2a9d8f", "#1f5fa8", "#7a4fa3"]
    for (cp, res), c in zip(results_by_cp.items(), colors):
        ok = "long enough" if cp >= channel_len - 1 else "too short"
        ax.semilogy(_snrs(res), _metric(res, "perfect_lmmse", "ber"), "-o", ms=4, lw=1.5, color=c,
                    label=f"CP = {cp} sample{'' if cp == 1 else 's'} ({ok})")
    fine = np.linspace(0, 40, 81)
    ax.semilogy(fine, [theory.ber_rayleigh(s) for s in fine], "k--", lw=1.2, label="Theory (no ISI)")
    ax.set(xlabel=SNR_LABEL, ylabel="BER", ylim=(1e-4, 1),
           title=f"Effect of CP length ({channel_len}-tap channel, needs CP ≥ {channel_len - 1})")
    _finish(fig, [ax], os.path.join(out_dir, "CP_experiment.png"))


def plot_channel_profiles(results_by_profile, out_dir):
    """Mỗi ô một kiểu kênh: BER của 3 cách biết kênh."""
    n = len(results_by_profile)
    fig, axs = plt.subplots(1, n, figsize=(5 * n, 4.4), sharey=True)
    fine = np.linspace(0, 40, 81)
    names = {"perfect_lmmse": "Perfect CSI", "ls_lmmse": "LS estimation", "lmmse_lmmse": "LMMSE estimation"}
    for ax, (label, res) in zip(axs, results_by_profile.items()):
        ax.semilogy(fine, [theory.ber_rayleigh(s) for s in fine], "k--", lw=1.1, label="Theory")
        for k in MAIN:
            ax.semilogy(_snrs(res), _metric(res, k, "ber"), lw=1.4, ms=4, label=names[k], **STYLE[k])
        ax.set(xlabel=SNR_LABEL, title=label, ylim=(1e-4, 1))
        ax.title.set_fontsize(10)
    axs[0].set_ylabel("BER")
    _finish(fig, list(axs), os.path.join(out_dir, "channel_profiles.png"))
