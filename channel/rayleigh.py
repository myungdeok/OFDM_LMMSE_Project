import numpy as np


def make_pdp(profile: str, num_taps: int, exp_decay: float = 2.0) -> np.ndarray:
    """Tạo PDP (công suất trung bình từng đường, tổng = 1) kiểu "equal", "exp" hoặc "flat"."""
    if profile == "flat":
        p = np.ones(1)
    elif profile == "equal":
        p = np.ones(num_taps)
    elif profile == "exp":
        p = np.exp(-np.arange(num_taps) / exp_decay)
    else:
        raise ValueError(f"Không biết kiểu kênh '{profile}'.")
    return p / p.sum()


def generate_taps(num_ofdm: int, pdp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sinh hệ số kênh Rayleigh h (num_ofdm, L), mỗi ký hiệu OFDM một kênh mới."""
    L = len(pdp)
    g = (rng.standard_normal((num_ofdm, L)) + 1j * rng.standard_normal((num_ofdm, L))) / np.sqrt(2)
    return g * np.sqrt(pdp)[None, :]


def frequency_response(h: np.ndarray, n_fft: int) -> np.ndarray:
    """Đáp ứng tần số H[k] của kênh trên n_fft sóng mang con."""
    return np.fft.fft(h, n=n_fft, axis=1)


def apply_multipath(tx: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Cho tín hiệu qua kênh đa đường, có ISI từ ký hiệu trước tràn sang ký hiệu sau."""
    B, Ns = tx.shape
    L = h.shape[1]
    full = np.zeros((B, Ns + L - 1), dtype=complex)
    for l in range(L):
        full[:, l:l + Ns] += h[:, l:l + 1] * tx
    rx = full[:, :Ns].copy()
    if L > 1:
        rx[1:, :L - 1] += full[:-1, Ns:]
    return rx
