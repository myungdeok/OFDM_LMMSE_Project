"""
simulation.py - GHÉP CÁC KHỐI THÀNH HỆ THỐNG VÀ CHẠY MONTE CARLO
==================================================================

Luồng tín hiệu của 1 lượt truyền (một "batch" gồm B ký hiệu OFDM liên tiếp):

  MÁY PHÁT  bit -> 64-QAM -> đặt lên sóng mang con (+ pilot) -> IFFT -> thêm CP
  KÊNH      chập với kênh Rayleigh đa đường -> cộng nhiễu AWGN
  MÁY THU   bỏ CP -> FFT -> ước lượng kênh từ pilot -> cân bằng -> giải điều chế
  ĐÁNH GIÁ  so bit/ký hiệu thu với bit/ký hiệu phát -> đếm lỗi

Mỗi "bộ thu" dưới đây là một cách biết kênh (hoàn hảo / LS / LMMSE), cùng dùng bộ
cân bằng LMMSE. Tất cả các bộ thu dùng CHUNG một tín hiệu thu ở mỗi lượt => so sánh công bằng
(cùng dữ liệu, cùng kênh, cùng nhiễu). Ngoài ra còn một "kênh AWGN tham chiếu":
cùng dữ liệu và cùng nhiễu nhưng KHÔNG có fading, để thấy fading làm hại bao nhiêu.

Vì sao gọi là Monte Carlo? Kênh và nhiễu là ngẫu nhiên, nên ta truyền RẤT NHIỀU
bit rồi đếm tỉ lệ lỗi. Truyền càng nhiều, con số càng ổn định (gần giá trị thật).
"""

from dataclasses import dataclass
import numpy as np

from config import SimConfig
from transmitter.generate_bits import generate_bits
from transmitter.qam64 import modulate_64qam, demodulate_64qam, symbol_index
from transmitter.ofdm_transmitter import map_to_subcarriers, ofdm_modulate
from channel.rayleigh import generate_taps, frequency_response, apply_multipath
from channel.awgn import noise_variance, awgn_noise
from receiver.ofdm_receiver import ofdm_demodulate, split_pilots_data
from receiver.channel_estimation import (ls_estimate, linear_interp_matrix, lmmse_matrix,
                                         lmmse_estimate, estimation_error_variance)
from receiver.lmmse import lmmse_equalize_unbiased
from evaluation.ber_ser import ErrorCounter


# ---------------------------------------------------------------------- #
# 1. Danh sách các bộ thu được so sánh
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class Receiver:
    """Mô tả một bộ thu: biết kênh bằng cách nào (bộ cân bằng luôn là LMMSE)."""

    key: str          # tên ngắn, dùng làm tên cột trong file CSV
    label: str        # tên hiển thị trên đồ thị (tiếng Anh)
    estimator: str    # biết kênh bằng cách nào: "perfect" | "ls" | "lmmse"


RECEIVERS = [
    # So sánh ảnh hưởng của cách ƯỚC LƯỢNG KÊNH, cùng bộ cân bằng LMMSE
    Receiver("perfect_lmmse", "Perfect CSI + LMMSE equalizer", "perfect"),
    Receiver("ls_lmmse", "LS estimation + LMMSE equalizer", "ls"),
    Receiver("lmmse_lmmse", "LMMSE estimation + LMMSE equalizer", "lmmse"),
]


# ---------------------------------------------------------------------- #
# 2. Những thứ máy thu tính sẵn MỘT lần cho mỗi mức SNR
# ---------------------------------------------------------------------- #
@dataclass
class SnrSetup:
    """Các đại lượng máy thu tính trước cho một mức SNR."""

    n0: float                 # phương sai nhiễu N0
    interp: np.ndarray        # ma trận nội suy tuyến tính của LS (n_fft x P)
    W: np.ndarray             # ma trận LMMSE (n_fft x P)
    err_var_ls: np.ndarray    # sai số ước lượng lý thuyết của LS trên từng sóng mang con
    err_var_lmmse: np.ndarray # sai số ước lượng lý thuyết của LMMSE trên từng sóng mang con


def prepare_snr(cfg: SimConfig, snr_db: float) -> SnrSetup:
    """Tính các ma trận chỉ phụ thuộc SNR, cấu hình pilot và PDP (không đổi theo từng ký hiệu)."""
    n0 = noise_variance(snr_db)
    interp = linear_interp_matrix(cfg.pilot_idx, cfg.n_fft)
    W = lmmse_matrix(cfg.pdp, cfg.pilot_idx, cfg.n_fft, n0, cfg.pilot_value)
    # Sai số ước lượng lý thuyết của từng bộ ước lượng (bộ cân bằng LMMSE dùng để "thận trọng" hơn)
    ev_ls = estimation_error_variance(interp, cfg.pdp, cfg.pilot_idx, cfg.n_fft, n0, cfg.pilot_value)
    ev_lmmse = estimation_error_variance(W, cfg.pdp, cfg.pilot_idx, cfg.n_fft, n0, cfg.pilot_value)
    return SnrSetup(n0, interp, W, ev_ls, ev_lmmse)


# ---------------------------------------------------------------------- #
# 3. Máy phát + kênh cho một batch
# ---------------------------------------------------------------------- #
def transmit_batch(cfg: SimConfig, n0: float, rng: np.random.Generator) -> dict:
    """
    Chạy máy phát và kênh cho B ký hiệu OFDM. Trả về những gì máy thu nhận được
    và "đáp án" để chấm lỗi.
    """
    B = cfg.symbols_per_batch

    # ---------------- MÁY PHÁT ----------------
    # Sinh đủ bit cho B ký hiệu OFDM (mỗi ký hiệu 48 x 6 = 288 bit)
    bits = generate_bits(B * cfg.bits_per_ofdm_symbol, rng)
    # 6 bit -> 1 ký hiệu 64-QAM, xếp thành B hàng x 48 cột
    data_symbols = modulate_64qam(bits).reshape(B, cfg.n_data)
    # Đặt dữ liệu + pilot lên 64 sóng mang con
    X = map_to_subcarriers(data_symbols, cfg.n_fft, cfg.data_idx, cfg.pilot_idx, cfg.pilot_value)
    # IFFT + thêm CP => tín hiệu phát miền thời gian, mỗi hàng cp_len + n_fft mẫu
    tx = ofdm_modulate(X, cfg.cp_len)

    # ---------------- KÊNH ----------------
    # Mỗi ký hiệu OFDM một kênh mới (block fading)
    h = generate_taps(B, cfg.pdp, rng)
    # Đáp ứng tần số thật: chỉ dùng cho bộ thu "biết kênh" và để chấm sai số ước lượng
    H_true = frequency_response(h, cfg.n_fft)
    # Tạo MỘT mẫu nhiễu, cộng vào cả tín hiệu qua kênh Rayleigh lẫn tín hiệu tham chiếu AWGN
    noise = awgn_noise(tx.shape, n0, rng)
    rx = apply_multipath(tx, h) + noise         # kênh thật: đa đường + nhiễu
    rx_awgn = tx + noise                        # tham chiếu: chỉ có nhiễu, không fading

    return {"bits": bits, "data_symbols": data_symbols, "rx": rx,
            "rx_awgn": rx_awgn, "H_true": H_true}


# ---------------------------------------------------------------------- #
# 4. Máy thu (phần sau FFT) theo từng cấu hình
# ---------------------------------------------------------------------- #
def estimate_all(cfg: SimConfig, Y: np.ndarray, H_true: np.ndarray, setup: SnrSetup) -> dict:
    """
    Tính kênh mà mỗi kiểu máy thu "nhìn thấy" (tính 1 lần, dùng chung cho các bộ thu).
    Mỗi phần tử: (H_hat trên mọi sóng mang con, sai số ước lượng sigma_e^2).
    """
    Y_pilot = Y[:, cfg.pilot_idx]
    return {
        "perfect": (H_true, 0.0),                                           # biết kênh: không có sai số
        "ls": (ls_estimate(Y_pilot, cfg.pilot_value, setup.interp), setup.err_var_ls),
        "lmmse": (lmmse_estimate(Y_pilot, cfg.pilot_value, setup.W), setup.err_var_lmmse),
    }


def receive(cfg: SimConfig, Y: np.ndarray, estimates: dict, rcv: Receiver, n0: float) -> np.ndarray:
    """Cân bằng LMMSE các sóng mang con dữ liệu với kênh mà bộ thu `rcv` nhìn thấy."""
    _, Y_data = split_pilots_data(Y, cfg.pilot_idx, cfg.data_idx)

    # Lấy kênh (thật hoặc ước lượng) và sai số ước lượng tại các sóng mang con dữ liệu
    H_hat, err_var = estimates[rcv.estimator]
    H_data = H_hat[:, cfg.data_idx]
    ev = err_var if np.isscalar(err_var) else err_var[cfg.data_idx]

    # LMMSE, có tính sai số ước lượng trong mẫu số, rồi bỏ bias trước khi quyết định
    return lmmse_equalize_unbiased(Y_data, H_data, n0, ev)


# ---------------------------------------------------------------------- #
# 5. Monte Carlo tại một mức SNR và trên cả dải SNR
# ---------------------------------------------------------------------- #
def run_snr_point(cfg: SimConfig, snr_db: float, rng: np.random.Generator,
                  receivers=RECEIVERS) -> dict:
    """
    Monte Carlo tại một mức SNR: truyền nhiều batch, cộng dồn lỗi, dừng khi
      (mọi bộ thu đã có >= min_bit_errors bit lỗi VÀ đã truyền >= min_bits bit)
      HOẶC đã truyền max_bits bit.
    """
    setup = prepare_snr(cfg, snr_db)

    counters = {r.key: ErrorCounter() for r in receivers}   # mỗi bộ thu một bộ đếm
    awgn_counter = ErrorCounter()                            # bộ đếm cho kênh AWGN tham chiếu

    while True:
        # --- Phát và truyền qua kênh ---
        batch = transmit_batch(cfg, setup.n0, rng)
        tx_idx = symbol_index(batch["data_symbols"])         # số thứ tự điểm chòm sao đã phát
        # --- Bỏ CP + FFT: chung cho mọi bộ thu nên làm 1 lần ---
        Y = ofdm_demodulate(batch["rx"], cfg.cp_len, cfg.n_fft)
        estimates = estimate_all(cfg, Y, batch["H_true"], setup)

        # --- Từng bộ thu: cân bằng, giải điều chế, đếm lỗi ---
        for r in receivers:
            X_hat = receive(cfg, Y, estimates, r, setup.n0)
            counters[r.key].update(batch["bits"], demodulate_64qam(X_hat), tx_idx, symbol_index(X_hat))

        # --- Kênh AWGN tham chiếu: H = 1 nên không cần ước lượng hay cân bằng ---
        Y_awgn = ofdm_demodulate(batch["rx_awgn"], cfg.cp_len, cfg.n_fft)[:, cfg.data_idx]
        awgn_counter.update(batch["bits"], demodulate_64qam(Y_awgn), tx_idx, symbol_index(Y_awgn))

        # --- Điều kiện dừng ---
        sent = counters[receivers[0].key].bits
        enough_errors = all(c.bit_errors >= cfg.min_bit_errors for c in counters.values())
        if (enough_errors and sent >= cfg.min_bits) or sent >= cfg.max_bits:
            break

    return {"snr_db": float(snr_db), "counters": counters, "awgn": awgn_counter}


def run_simulation(cfg: SimConfig, receivers=RECEIVERS, snr_list=None, verbose: bool = True) -> list:
    """Quét dải SNR (mặc định lấy trong config), trả về danh sách kết quả từng mức SNR."""
    cfg.check()
    rng = np.random.default_rng(cfg.seed)     # MỘT bộ sinh ngẫu nhiên cho cả lần chạy
    snr_list = cfg.snr_db_list if snr_list is None else snr_list
    results = []
    for snr_db in snr_list:
        res = run_snr_point(cfg, snr_db, rng, receivers)
        results.append(res)
        if verbose:
            c = res["counters"]
            line = " | ".join(f"{r.key}: BER={c[r.key].ber:.2e}" for r in receivers)
            print(f"SNR = {snr_db:5.1f} dB | {c[receivers[0].key].bits:>10,} bit | {line}")
    return results
