"""
simulation.py - GHÉP CÁC KHỐI THÀNH HỆ THỐNG VÀ CHẠY MONTE CARLO
==================================================================

Luồng tín hiệu của 1 lượt truyền (một "batch" gồm B ký hiệu OFDM):

  MÁY PHÁT  bit -> 64-QAM -> đặt lên sóng mang con (+ pilot) -> IFFT -> thêm CP
  KÊNH      chập với kênh Rayleigh đa đường -> cộng nhiễu AWGN
  MÁY THU   bỏ CP -> FFT -> ước lượng kênh từ pilot -> cân bằng -> giải điều chế
  ĐÁNH GIÁ  so bit/ký hiệu thu với bit/ký hiệu phát -> đếm lỗi

Mỗi "bộ thu" dưới đây là một cách kết hợp (ước lượng kênh, bộ cân bằng).
Tất cả các bộ thu dùng CHUNG một tín hiệu thu ở mỗi lượt, nên so sánh giữa
chúng là công bằng (cùng dữ liệu, cùng kênh, cùng nhiễu).
"""

from dataclasses import dataclass
import numpy as np

from config import SimConfig
from transmitter.generate_bits import generate_bits
from transmitter.qam64 import modulate_64qam, demodulate_64qam, symbol_index
from transmitter.ofdm_transmitter import map_to_subcarriers, ofdm_modulate
from channel.rayleigh import generate_taps, frequency_response, apply_multipath
from channel.awgn import noise_variance, add_awgn
from receiver.ofdm_receiver import ofdm_demodulate, split_pilots_data
from receiver.channel_estimation import (ls_estimate, linear_interp_matrix,
                                         lmmse_matrix, lmmse_estimate)
from receiver.lmmse import zf_equalize, lmmse_equalize, lmmse_bias
from evaluation.ber_ser import ErrorCounter


@dataclass(frozen=True)
class Receiver:
    key: str          # tên ngắn, dùng làm tên cột trong file CSV
    label: str        # tên hiển thị trên đồ thị
    estimator: str    # "perfect" (biết kênh) | "ls" | "lmmse"
    equalizer: str    # "zf" | "lmmse" (có bỏ bias) | "lmmse_biased" (không bỏ bias)


# Các bộ thu được so sánh. Muốn thêm/bớt cấu hình thì sửa danh sách này.
RECEIVERS = [
    # --- So sánh chính: ảnh hưởng của cách ƯỚC LƯỢNG KÊNH ---
    Receiver("perfect_lmmse", "Biết kênh hoàn hảo + cân bằng LMMSE", "perfect", "lmmse"),
    Receiver("ls_lmmse", "Ước lượng LS + cân bằng LMMSE", "ls", "lmmse"),
    Receiver("lmmse_lmmse", "Ước lượng LMMSE + cân bằng LMMSE", "lmmse", "lmmse"),
    # --- So sánh phụ: BỘ CÂN BẰNG ZF và LMMSE (khi biết kênh) ---
    Receiver("perfect_zf", "Biết kênh hoàn hảo + cân bằng ZF", "perfect", "zf"),
    Receiver("perfect_lmmse_biased", "Biết kênh + LMMSE KHÔNG bỏ bias", "perfect", "lmmse_biased"),
]


def transmit_batch(cfg: SimConfig, n0: float, rng: np.random.Generator):
    """
    Chạy máy phát + kênh cho một batch, trả về những gì máy thu nhận được
    và "đáp án" để chấm lỗi.
    """
    B = cfg.symbols_per_batch

    # ---------------- MÁY PHÁT ----------------
    bits = generate_bits(B * cfg.bits_per_ofdm_symbol, rng)
    data_symbols = modulate_64qam(bits).reshape(B, cfg.n_data)
    X = map_to_subcarriers(data_symbols, cfg.n_fft, cfg.data_idx, cfg.pilot_idx, cfg.pilot_value)
    tx = ofdm_modulate(X, cfg.cp_len)

    # ---------------- KÊNH ----------------
    h = generate_taps(B, cfg.pdp_normalized, rng)
    H_true = frequency_response(h, cfg.n_fft)     # chỉ dùng cho bộ thu "biết kênh" và để chấm điểm
    rx = add_awgn(apply_multipath(tx, h), n0, rng)

    return bits, data_symbols, rx, H_true


def receive(cfg, Y, H_true, rcv: Receiver, n0, interp, W_lmmse):
    """
    Phần xử lý của máy thu SAU FFT, theo cấu hình `rcv`.
    Y: tín hiệu đã bỏ CP và FFT (B, n_fft) - giống nhau cho mọi bộ thu nên tính 1 lần bên ngoài.
    Trả về (đầu ra để quyết định, đầu ra để tính MSE).
    """
    Y_pilot, Y_data = split_pilots_data(Y, cfg.pilot_idx, cfg.data_idx)

    # 1. Ước lượng kênh (hoặc dùng kênh thật nếu "biết kênh hoàn hảo")
    if rcv.estimator == "perfect":
        H_hat = H_true
    elif rcv.estimator == "ls":
        H_hat = ls_estimate(Y_pilot, cfg.pilot_value, interp)
    else:
        H_hat = lmmse_estimate(Y_pilot, cfg.pilot_value, W_lmmse)
    H_data = H_hat[:, cfg.data_idx]

    # 2. Cân bằng kênh trên các sóng mang con dữ liệu
    if rcv.equalizer == "zf":
        out = zf_equalize(Y_data, H_data)
        return out, out
    mmse_out = lmmse_equalize(Y_data, H_data, n0)
    if rcv.equalizer == "lmmse_biased":
        return mmse_out, mmse_out
    return mmse_out / lmmse_bias(H_data, n0), mmse_out   # bỏ bias để quyết định, giữ bản gốc để tính MSE


def run_snr_point(cfg: SimConfig, snr_db: float, rng: np.random.Generator,
                  receivers=RECEIVERS) -> dict:
    """
    Monte Carlo tại một mức SNR: truyền nhiều batch, cộng dồn lỗi, dừng khi
      (mọi bộ thu đã có >= min_bit_errors bit lỗi VÀ đã truyền >= min_bits bit)
      HOẶC đã truyền max_bits bit.
    """
    n0 = noise_variance(snr_db)
    interp = linear_interp_matrix(cfg.pilot_idx, cfg.n_fft)
    W_lmmse = lmmse_matrix(cfg.pdp_normalized, cfg.pilot_idx, cfg.n_fft, n0, cfg.pilot_value)

    counters = {r.key: ErrorCounter() for r in receivers}
    est_err = {"ls": 0.0, "lmmse": 0.0}      # tổng |H_hat - H|^2 của ước lượng kênh
    est_count = 0

    while True:
        bits, data_symbols, rx, H_true = transmit_batch(cfg, n0, rng)
        tx_idx = symbol_index(data_symbols)
        Y = ofdm_demodulate(rx, cfg.cp_len, cfg.n_fft)      # bỏ CP + FFT (chung cho mọi bộ thu)

        for r in receivers:
            decide, mse_out = receive(cfg, Y, H_true, r, n0, interp, W_lmmse)
            counters[r.key].update(bits, demodulate_64qam(decide), tx_idx, symbol_index(decide),
                                   data_symbols, mse_out)

        # Sai số ước lượng kênh (đo trên toàn bộ sóng mang con)
        Y_pilot = Y[:, cfg.pilot_idx]
        est_err["ls"] += np.sum(np.abs(ls_estimate(Y_pilot, cfg.pilot_value, interp) - H_true) ** 2)
        est_err["lmmse"] += np.sum(np.abs(lmmse_estimate(Y_pilot, cfg.pilot_value, W_lmmse) - H_true) ** 2)
        est_count += H_true.size

        sent = counters[receivers[0].key].bits
        enough_errors = all(c.bit_errors >= cfg.min_bit_errors for c in counters.values())
        if (enough_errors and sent >= cfg.min_bits) or sent >= cfg.max_bits:
            break

    return {
        "snr_db": float(snr_db),
        "counters": counters,
        "ch_mse_ls": est_err["ls"] / est_count,
        "ch_mse_lmmse": est_err["lmmse"] / est_count,
    }


def run_simulation(cfg: SimConfig, receivers=RECEIVERS, verbose: bool = True) -> list:
    """Quét toàn bộ dải SNR trong config, trả về danh sách kết quả từng mức SNR."""
    cfg.check()
    rng = np.random.default_rng(cfg.seed)
    results = []
    for snr_db in cfg.snr_db_list:
        res = run_snr_point(cfg, snr_db, rng, receivers)
        results.append(res)
        if verbose:
            c = res["counters"]
            line = " | ".join(f"{r.key}: BER={c[r.key].ber:.2e}" for r in receivers[:3])
            print(f"SNR = {snr_db:5.1f} dB | {c[receivers[0].key].bits:>9,} bit | {line}")
    return results
