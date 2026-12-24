from dataclasses import dataclass
import numpy as np

from config import SimConfig
from receiver.channel_estimation import (estimation_error_variance, linear_interp_matrix,
                                         lmmse_estimate, lmmse_matrix, ls_estimate)
from receiver.lmmse_equalizer import lmmse_equalize_unbiased
from receiver.ofdm_demodulate import ofdm_demodulate, split_pilots_data
from receiver.qam64_demodulate import demodulate_64qam


@dataclass
class ReceiverSetup:
    """Các ma trận máy thu tính sẵn một lần cho mỗi mức SNR."""

    n0: float
    interp: np.ndarray
    W: np.ndarray
    err_var_ls: np.ndarray
    err_var_lmmse: np.ndarray


def prepare_receiver(cfg: SimConfig, n0: float) -> ReceiverSetup:
    """Tính ma trận nội suy LS, ma trận LMMSE và sai số ước lượng của chúng."""
    interp = linear_interp_matrix(cfg.pilot_idx, cfg.n_fft)
    W = lmmse_matrix(cfg.pdp, cfg.pilot_idx, cfg.n_fft, n0, cfg.pilot_value)
    args = (cfg.pdp, cfg.pilot_idx, cfg.n_fft, n0, cfg.pilot_value)
    return ReceiverSetup(n0, interp, W, estimation_error_variance(interp, *args),
                         estimation_error_variance(W, *args))


def estimate_channel(cfg: SimConfig, Y_pilot: np.ndarray, setup: ReceiverSetup,
                     estimator: str, H_true: np.ndarray):
    """Ước lượng kênh theo "perfect" | "ls" | "lmmse". Trả về (H, phương sai sai số)."""
    if estimator == "perfect":
        return H_true, np.zeros(cfg.n_fft)
    if estimator == "ls":
        return ls_estimate(Y_pilot, cfg.pilot_value, setup.interp), setup.err_var_ls
    if estimator == "lmmse":
        return lmmse_estimate(Y_pilot, cfg.pilot_value, setup.W), setup.err_var_lmmse
    raise ValueError(f"Không biết kiểu ước lượng kênh '{estimator}'.")


def receive(cfg: SimConfig, rx: np.ndarray, setup: ReceiverSetup,
            estimator: str, H_true: np.ndarray = None) -> np.ndarray:
    """Toàn bộ máy thu: tín hiệu thu -> bit. H_true chỉ dùng khi estimator = "perfect"."""
    Y = ofdm_demodulate(rx, cfg.cp_len, cfg.n_fft)
    Y_pilot, Y_data = split_pilots_data(Y, cfg.pilot_idx, cfg.data_idx)
    H, err_var = estimate_channel(cfg, Y_pilot, setup, estimator, H_true)
    symbols = lmmse_equalize_unbiased(Y_data, H[:, cfg.data_idx], setup.n0, err_var[cfg.data_idx])
    return demodulate_64qam(symbols)


def receive_awgn(cfg: SimConfig, rx: np.ndarray) -> np.ndarray:
    """Máy thu cho kênh tham chiếu không fading: chỉ cần FFT rồi giải điều chế."""
    Y = ofdm_demodulate(rx, cfg.cp_len, cfg.n_fft)
    return demodulate_64qam(Y[:, cfg.data_idx])
