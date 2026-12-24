"""File chạy chính: python main.py (đầy đủ) hoặc python main.py --quick (chạy thử)."""

import argparse
import os
import time
from dataclasses import replace
import numpy as np

from config import SimConfig
from evaluation import plot_results
from simulation import RECEIVERS, run_simulation

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def print_summary(results):
    """In bảng BER theo SNR."""
    keys = [r.key for r in RECEIVERS]
    print("\nBER theo SNR")
    print(f"{'SNR':>5} | {'AWGN':>9} | " + " | ".join(f"{k:>14}" for k in keys))
    for r in results:
        row = " | ".join(f"{r['counters'][k].ber:>14.3e}" for k in keys)
        print(f"{r['snr_db']:>5.0f} | {r['awgn'].ber:>9.2e} | {row}")


def main():
    """Chạy mô phỏng, in bảng, lưu CSV và vẽ hình."""
    parser = argparse.ArgumentParser(description="Mô phỏng OFDM 64-QAM + LMMSE trên kênh Rayleigh")
    parser.add_argument("--quick", action="store_true", help="chạy nhanh với ít bit hơn")
    args = parser.parse_args()

    cfg = SimConfig()
    if args.quick:
        cfg = replace(cfg, snr_db_list=np.arange(0, 42, 4), min_bit_errors=100,
                      min_bits=50_000, max_bits=300_000)
    t0 = time.time()
    print(f"OFDM: N = {cfg.n_fft}, CP = {cfg.cp_len}, pilot mỗi {cfg.pilot_spacing} sóng mang con "
          f"({cfg.n_data} sóng mang dữ liệu), kênh '{cfg.channel_profile}' {cfg.channel_len} đường")

    results = run_simulation(cfg)
    print_summary(results)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_results.save_csv(results, RECEIVERS, RESULTS_DIR)
    plot_results.plot_ber_ser(results, RESULTS_DIR)
    print(f"\nXong sau {time.time() - t0:.0f} giây. Đã lưu kết quả vào {RESULTS_DIR}")


if __name__ == "__main__":
    main()
