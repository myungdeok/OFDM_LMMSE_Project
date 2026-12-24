import numpy as np


def ofdm_demodulate(rx: np.ndarray, cp_len: int, n_fft: int) -> np.ndarray:
    """Bỏ CP rồi FFT. Trả về Y (B, n_fft)."""
    return np.fft.fft(rx[:, cp_len:cp_len + n_fft], axis=1, norm="ortho")


def split_pilots_data(Y: np.ndarray, pilot_idx: np.ndarray, data_idx: np.ndarray):
    """Tách Y thành (phần pilot, phần dữ liệu)."""
    return Y[:, pilot_idx], Y[:, data_idx]
