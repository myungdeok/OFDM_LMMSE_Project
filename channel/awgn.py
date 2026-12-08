"""
awgn.py - NHIỄU GAUSS TRẮNG CỘNG (AWGN)
========================================

    y = x + w ,   w ~ CN(0, N0)

* Additive : nhiễu được CỘNG vào tín hiệu.
* White    : phổ phẳng, các mẫu nhiễu độc lập với nhau.
* Gaussian : phần thực và phần ảo là Gauss độc lập, mỗi phần phương sai N0/2.

Tính N0 từ SNR
--------------
Theo quy ước của project, Es = 1 nên  SNR = Es/N0 = 1/N0  =>  N0 = 10^(-SNR_dB/10).
Vì FFT ở máy thu là unitary, nhiễu sau FFT trên mỗi sóng mang con vẫn có
phương sai N0  =>  SNR ở đây chính là SNR trung bình trên mỗi sóng mang con.
"""

import numpy as np


def noise_variance(snr_db: float) -> float:
    """N0 ứng với SNR (dB), với quy ước Es = 1."""
    return 10.0 ** (-snr_db / 10.0)


def add_awgn(signal: np.ndarray, n0: float, rng: np.random.Generator) -> np.ndarray:
    """
    Cộng nhiễu phức có phương sai N0 vào tín hiệu.

    sqrt(N0/2) vì nhiễu gồm 2 phần (thực, ảo), mỗi phần nhận một nửa công suất.
    """
    w = np.sqrt(n0 / 2) * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape))
    return signal + w
