import numpy as np


def lmmse_equalize(Y: np.ndarray, H: np.ndarray, n0: float, err_var=0.0) -> np.ndarray:
    """Cân bằng LMMSE: X = H* Y / (|H|^2 + N0 + err_var)."""
    return np.conj(H) * Y / (np.abs(H) ** 2 + n0 + err_var)


def lmmse_bias(H: np.ndarray, n0: float, err_var=0.0) -> np.ndarray:
    """Hệ số co biên độ do LMMSE gây ra: |H|^2 / (|H|^2 + N0 + err_var)."""
    return np.abs(H) ** 2 / (np.abs(H) ** 2 + n0 + err_var)


def lmmse_equalize_unbiased(Y: np.ndarray, H: np.ndarray, n0: float, err_var=0.0) -> np.ndarray:
    """Cân bằng LMMSE rồi bù hệ số co, để chòm sao 64-QAM về đúng biên độ."""
    return lmmse_equalize(Y, H, n0, err_var) / lmmse_bias(H, n0, err_var)
