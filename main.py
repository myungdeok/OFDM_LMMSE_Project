"""
main.py - FILE CHẠY CHÍNH
==========================

Mô phỏng hệ thống OFDM 64-QAM qua kênh Rayleigh đa đường + AWGN. Máy thu ước
lượng kênh từ pilot (LS / LMMSE) rồi cân bằng (ZF / LMMSE). Đánh giá bằng BER,
SER (và MSE) theo SNR, đối chiếu với lý thuyết.

Cách chạy:
    python main.py                  # chạy đầy đủ: mô phỏng chính + 2 thí nghiệm phụ
    python main.py --quick          # chạy nhanh để thử (ít bit hơn, kết quả nhiễu hơn)
    python main.py --no-experiments # chỉ chạy mô phỏng chính

Kết quả (CSV + hình) được lưu trong thư mục results/.
"""

import argparse
import os
import time
from dataclasses import replace
import numpy as np

from config import SimConfig
from simulation import RECEIVERS, run_simulation, transmit_batch, prepare_snr, estimate_all
from experiments import cp_experiment, channel_profile_experiment
from channel.awgn import noise_variance
from receiver.ofdm_receiver import ofdm_demodulate
from receiver.lmmse import lmmse_equalize_unbiased
from evaluation import plot_results, theory

# Thư mục lưu kết quả, nằm cạnh file main.py
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def print_summary(results):
    """In bảng BER tóm tắt ra màn hình, kèm giá trị lý thuyết để đối chiếu."""
    keys = ["perfect_lmmse", "ls_lmmse", "lmmse_lmmse", "perfect_zf", "perfect_lmmse_biased", "no_eq"]
    print("\nBER theo SNR")
    print(f"{'SNR':>5} | {'lý thuyết':>10} | {'AWGN':>9} | " + " | ".join(f"{k:>20}" for k in keys))
    for r in results:
        row = " | ".join(f"{r['counters'][k].ber:>20.3e}" for k in keys)
        print(f"{r['snr_db']:>5.0f} | {theory.ber_rayleigh(r['snr_db']):>10.3e} | {r['awgn'].ber:>9.2e} | {row}")


def constellation_demo(cfg: SimConfig):
    """Vẽ chòm sao trước và sau cân bằng tại cfg.demo_snr_db (máy thu biết kênh)."""
    rng = np.random.default_rng(cfg.seed + 1)
    n0 = noise_variance(cfg.demo_snr_db)
    batch = transmit_batch(cfg, n0, rng)
    Y = ofdm_demodulate(batch["rx"], cfg.cp_len, cfg.n_fft)
    # Chỉ vẽ các sóng mang con dữ liệu (pilot luôn là 1 điểm, không cần vẽ)
    Y_data, H_data = Y[:, cfg.data_idx], batch["H_true"][:, cfg.data_idx]
    X_hat = lmmse_equalize_unbiased(Y_data, H_data, n0)
    # 60 ký hiệu OFDM x 48 sóng mang = 2880 điểm, đủ thấy rõ lưới 8 x 8
    plot_results.plot_constellation(Y_data[:60], X_hat[:60], cfg.demo_snr_db, RESULTS_DIR)


def channel_estimate_demo(cfg: SimConfig):
    """Vẽ |H[k]| thật và ước lượng LS, LMMSE trên một ký hiệu OFDM có fading sâu."""
    rng = np.random.default_rng(cfg.seed + 2)
    setup = prepare_snr(cfg, cfg.demo_est_snr_db)
    batch = transmit_batch(cfg, setup.n0, rng)
    Y = ofdm_demodulate(batch["rx"], cfg.cp_len, cfg.n_fft)
    est = estimate_all(cfg, Y, batch["H_true"], setup)
    # Chọn ký hiệu có điểm fading sâu nhất trong batch cho hình dễ thấy
    b = int(np.argmin(np.min(np.abs(batch["H_true"]), axis=1)))
    plot_results.plot_channel_estimate_example(batch["H_true"][b], est["ls"][0][b], est["lmmse"][0][b],
                                               cfg.pilot_idx, cfg.demo_est_snr_db, RESULTS_DIR)


def main():
    """Chạy toàn bộ: mô phỏng chính -> lưu số liệu, vẽ hình -> hình minh họa -> thí nghiệm phụ."""
    # --- Đọc tùy chọn dòng lệnh ---
    parser = argparse.ArgumentParser(description="Mô phỏng OFDM 64-QAM + LMMSE trên kênh Rayleigh")
    parser.add_argument("--quick", action="store_true", help="chạy nhanh với ít bit hơn")
    parser.add_argument("--no-experiments", action="store_true", help="bỏ qua 2 thí nghiệm phụ")
    args = parser.parse_args()

    # --- Cấu hình (chế độ nhanh: ít mức SNR và ít bit hơn) ---
    cfg = SimConfig()
    if args.quick:
        cfg = replace(cfg, snr_db_list=np.arange(0, 42, 4), min_bit_errors=100,
                      min_bits=50_000, max_bits=300_000, exp_bits_per_point=100_000)
    t0 = time.time()
    print(f"OFDM: N = {cfg.n_fft}, CP = {cfg.cp_len}, pilot mỗi {cfg.pilot_spacing} sóng mang con "
          f"({cfg.n_data} sóng mang dữ liệu), kênh '{cfg.channel_profile}' {cfg.channel_len} đường, "
          f"PDP = {np.round(cfg.pdp, 3)}")

    # --- 1. Mô phỏng chính ---
    results = run_simulation(cfg, RECEIVERS)
    print_summary(results)

    # --- 2. Lưu số liệu và vẽ hình kết quả chính ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_results.save_csv(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_ber_ser(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_zf_vs_lmmse(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_channel_estimation_mse(results, RESULTS_DIR)

    # --- 3. Hình minh họa ---
    constellation_demo(cfg)
    channel_estimate_demo(cfg)

    # --- 4. Hai thí nghiệm phụ ---
    if not args.no_experiments:
        print("\nThí nghiệm 1: độ dài CP ...")
        by_cp = cp_experiment(cfg)
        plot_results.plot_cp_experiment(by_cp, cfg.channel_len, RESULTS_DIR)
        print("Thí nghiệm 2: kiểu kênh ...")
        by_profile = channel_profile_experiment(cfg)
        plot_results.plot_channel_profiles(by_profile, RESULTS_DIR)
        plot_results.save_experiment_csv(by_cp, by_profile, RESULTS_DIR)

    print(f"\nXong sau {time.time() - t0:.0f} giây. Đã lưu kết quả vào {RESULTS_DIR}")


if __name__ == "__main__":
    main()
