"""
main.py - FILE CHẠY CHÍNH
==========================

Mô phỏng hệ thống OFDM 64-QAM qua kênh Rayleigh đa đường + AWGN, máy thu dùng
ước lượng kênh từ pilot (LS / LMMSE) và bộ cân bằng (ZF / LMMSE).
Đánh giá bằng BER và SER theo SNR.

Cách chạy:
    python main.py            # chạy đầy đủ (vài phút)
    python main.py --quick    # chạy nhanh để thử (ít bit hơn, kết quả nhiễu hơn)

Kết quả (CSV + hình) được lưu trong thư mục results/.
"""

import argparse
import os
import numpy as np

from config import SimConfig
from simulation import RECEIVERS, run_simulation, transmit_batch
from channel.awgn import noise_variance
from receiver.ofdm_receiver import ofdm_demodulate
from receiver.lmmse import lmmse_equalize_unbiased
from evaluation import plot_results, theory

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def print_summary(results):
    """In bảng BER tóm tắt ra màn hình, kèm giá trị lý thuyết để đối chiếu."""
    keys = ["perfect_lmmse", "ls_lmmse", "lmmse_lmmse", "perfect_zf", "perfect_lmmse_biased"]
    print("\nBER theo SNR")
    print(f"{'SNR':>5} | {'lý thuyết':>10} | " + " | ".join(f"{k:>20}" for k in keys))
    for r in results:
        row = " | ".join(f"{r['counters'][k].ber:>20.3e}" for k in keys)
        print(f"{r['snr_db']:>5.0f} | {theory.ber_rayleigh(r['snr_db']):>10.3e} | {row}")


def constellation_demo(cfg: SimConfig, snr_db: float = 25.0):
    """Lấy 1 batch nhỏ để vẽ chòm sao trước và sau cân bằng (dùng kênh đã biết)."""
    rng = np.random.default_rng(cfg.seed + 1)
    n0 = noise_variance(snr_db)
    _, _, rx, H_true = transmit_batch(cfg, n0, rng)
    Y = ofdm_demodulate(rx, cfg.cp_len, cfg.n_fft)
    Y_data, H_data = Y[:, cfg.data_idx], H_true[:, cfg.data_idx]
    X_hat = lmmse_equalize_unbiased(Y_data, H_data, n0)
    plot_results.plot_constellation(Y_data[:60], X_hat[:60], snr_db, RESULTS_DIR)


def main():
    parser = argparse.ArgumentParser(description="Mô phỏng OFDM 64-QAM + LMMSE trên kênh Rayleigh")
    parser.add_argument("--quick", action="store_true", help="chạy nhanh với ít bit hơn")
    args = parser.parse_args()

    cfg = SimConfig()
    if args.quick:
        cfg.snr_db_list = np.arange(0, 42, 4)
        cfg.min_bit_errors, cfg.min_bits, cfg.max_bits = 100, 50_000, 300_000

    print(f"OFDM: N = {cfg.n_fft}, CP = {cfg.cp_len}, pilot mỗi {cfg.pilot_spacing} sóng mang con "
          f"({cfg.n_data} sóng mang dữ liệu), kênh {cfg.num_taps} tap, PDP = {np.round(cfg.pdp_normalized, 3)}")
    results = run_simulation(cfg, RECEIVERS)
    print_summary(results)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_results.save_csv(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_ber_ser(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_zf_vs_lmmse(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_channel_estimation_mse(results, RESULTS_DIR)
    constellation_demo(cfg)
    print(f"\nĐã lưu kết quả vào {RESULTS_DIR}")


if __name__ == "__main__":
    main()
