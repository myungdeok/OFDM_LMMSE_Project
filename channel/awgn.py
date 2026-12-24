import numpy as np


def noise_variance(snr_db: float) -> float:
    """Đổi SNR (dB) ra phương sai nhiễu N0 (với Es = 1)."""
    return 10.0 ** (-snr_db / 10.0)


def awgn_noise(shape, n0: float, rng: np.random.Generator) -> np.ndarray:
    """Tạo nhiễu Gauss phức có phương sai n0."""
    return np.sqrt(n0 / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
