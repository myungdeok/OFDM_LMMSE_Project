"""
awgn.py - NHIỄU GAUSS TRẮNG CỘNG (AWGN)
========================================

AWGN = Additive White Gaussian Noise:
  * Additive : nhiễu được CỘNG vào tín hiệu        y = x + w
  * White    : công suất nhiễu đều ở mọi tần số
  * Gaussian : giá trị nhiễu có phân bố Gauss (chuẩn), trung bình 0

Nhiễu phức  w = (a + j b) / sqrt(2) * sqrt(N0),  a, b ~ N(0, 1) độc lập
  =>  E[|w|^2] = N0 (mỗi phần thực/ảo mang một nửa: N0/2).

Liên hệ SNR và N0:  vì Es = 1 nên  SNR = Es / N0 = 1 / N0  =>  N0 = 10^(-SNR_dB / 10).
Ví dụ: SNR = 20 dB  =>  N0 = 0.01.
Vì FFT unitary, nhiễu sau FFT trên mỗi sóng mang con vẫn có phương sai N0.
"""

import numpy as np


def noise_variance(snr_db: float) -> float:
    """Đổi SNR (dB) ra phương sai nhiễu N0, với quy ước Es = 1."""
    # Đổi dB sang tuyến tính rồi nghịch đảo: N0 = 1 / SNR
    return 10.0 ** (-snr_db / 10.0)


def awgn_noise(shape, n0: float, rng: np.random.Generator) -> np.ndarray:
    """
    Tạo riêng mẫu nhiễu phức có phương sai n0 (chưa cộng vào đâu).

    Tách riêng hàm này để có thể cộng CÙNG một mẫu nhiễu vào hai tín hiệu khác
    nhau (kênh Rayleigh và kênh AWGN tham chiếu) => so sánh công bằng.
    """
    # Mỗi phần thực/ảo có phương sai n0/2  =>  độ lệch chuẩn sqrt(n0/2)
    return np.sqrt(n0 / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def add_awgn(signal: np.ndarray, n0: float, rng: np.random.Generator) -> np.ndarray:
    """Cộng nhiễu phương sai n0 vào tín hiệu (mọi kích thước mảng)."""
    # Tạo nhiễu cùng kích thước với tín hiệu rồi cộng vào
    return signal + awgn_noise(signal.shape, n0, rng)
