"""
main.py - FILE CHẠY CHÍNH
==========================

Mô phỏng hệ thống OFDM 64-QAM qua kênh Rayleigh đa đường + AWGN. Máy thu ước
lượng kênh từ pilot (biết kênh hoàn hảo / LS / LMMSE) rồi cân bằng bằng LMMSE.
Đánh giá bằng BER và SER theo SNR, đối chiếu với lý thuyết.

Cách chạy:
    python main.py            # chạy đầy đủ
    python main.py --quick    # chạy nhanh để thử (ít bit hơn, kết quả nhiễu hơn)

Kết quả (2 file CSV + 1 hình BER, SER của LMMSE) được lưu trong thư mục results/.
"""

import argparse
import os
import time
from dataclasses import replace
import numpy as np

from config import SimConfig
from simulation import RECEIVERS, run_simulation
from evaluation import plot_results, theory

# Thư mục lưu kết quả, nằm cạnh file main.py
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def print_summary(results):
    """In bảng BER tóm tắt ra màn hình, kèm giá trị lý thuyết để đối chiếu."""
    keys = [r.key for r in RECEIVERS]
    print("\nBER theo SNR")
    print(f"{'SNR':>5} | {'lý thuyết':>10} | {'AWGN':>9} | " + " | ".join(f"{k:>14}" for k in keys))
    for r in results:
        row = " | ".join(f"{r['counters'][k].ber:>14.3e}" for k in keys)
        print(f"{r['snr_db']:>5.0f} | {theory.ber_rayleigh(r['snr_db']):>10.3e} | {r['awgn'].ber:>9.2e} | {row}")


def main():
    """Chạy mô phỏng -> in bảng -> lưu số liệu -> vẽ hình BER, SER của LMMSE."""
    # --- Đọc tùy chọn dòng lệnh ---
    parser = argparse.ArgumentParser(description="Mô phỏng OFDM 64-QAM + LMMSE trên kênh Rayleigh")
    parser.add_argument("--quick", action="store_true", help="chạy nhanh với ít bit hơn")
    args = parser.parse_args()

    # --- Cấu hình (chế độ nhanh: ít mức SNR và ít bit hơn) ---
    cfg = SimConfig()
    if args.quick:
        cfg = replace(cfg, snr_db_list=np.arange(0, 42, 4), min_bit_errors=100,
                      min_bits=50_000, max_bits=300_000)
    t0 = time.time()
    print(f"OFDM: N = {cfg.n_fft}, CP = {cfg.cp_len}, pilot mỗi {cfg.pilot_spacing} sóng mang con "
          f"({cfg.n_data} sóng mang dữ liệu), kênh '{cfg.channel_profile}' {cfg.channel_len} đường, "
          f"PDP = {np.round(cfg.pdp, 3)}")

    # --- 1. Mô phỏng ---
    results = run_simulation(cfg, RECEIVERS)
    print_summary(results)

    # --- 2. Lưu số liệu và vẽ hình ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_results.save_csv(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_ber_ser(results, RESULTS_DIR)

    print(f"\nXong sau {time.time() - t0:.0f} giây. Đã lưu kết quả vào {RESULTS_DIR}")


if __name__ == "__main__":
    main()
