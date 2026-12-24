import numpy as np


def map_to_subcarriers(data_symbols: np.ndarray, n_fft: int, data_idx: np.ndarray,
                       pilot_idx: np.ndarray, pilot_value: complex) -> np.ndarray:
    """Đặt ký hiệu dữ liệu và pilot lên các sóng mang con. Trả về X (B, n_fft)."""
    X = np.zeros((data_symbols.shape[0], n_fft), dtype=complex)
    X[:, data_idx] = data_symbols
    X[:, pilot_idx] = pilot_value
    return X


def ofdm_modulate(X: np.ndarray, cp_len: int) -> np.ndarray:
    """IFFT từng ký hiệu OFDM rồi thêm CP. Trả về (B, cp_len + n_fft)."""
    x = np.fft.ifft(X, axis=1, norm="ortho")
    cp = x[:, x.shape[1] - cp_len:]
    return np.concatenate([cp, x], axis=1)
