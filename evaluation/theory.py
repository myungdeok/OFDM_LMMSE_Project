"""
theory.py - CÔNG THỨC LÝ THUYẾT ĐỂ KIỂM CHỨNG MÔ PHỎNG
=======================================================

Mô phỏng chỉ đáng tin khi khớp với lý thuyết ở trường hợp đã biết đáp án.
Trường hợp đó là: máy thu BIẾT CHÍNH XÁC kênh H[k] (perfect CSI).

* Kênh AWGN, M-QAM vuông, gamma = Es/N0:
      SER = 1 - (1 - p)^2,   p = 2 (1 - 1/sqrt(M)) Q( sqrt(3 gamma / (M - 1)) )
      BER (mã Gray) theo công thức chính xác của Cho & Yoon (2002).
* Kênh Rayleigh: mỗi sóng mang con có SNR tức thời gamma * |H|^2, với |H|^2
  có phân bố mũ. Tỉ lệ lỗi = trung bình tỉ lệ lỗi AWGN theo phân bố đó:
      P_Rayleigh(gamma_tb) = tích phân_0^inf P_AWGN(gamma_tb * u) e^{-u} du
"""

import numpy as np
from scipy.special import erfc
from scipy.integrate import quad

M = 64
K = 6  # bit / ký hiệu


def qfunc(x):
    """Hàm Q: xác suất biến Gauss chuẩn lớn hơn x."""
    return 0.5 * erfc(x / np.sqrt(2))


def ser_awgn(gamma: float) -> float:
    p = 2 * (1 - 1 / np.sqrt(M)) * qfunc(np.sqrt(3 * gamma / (M - 1)))
    return 1 - (1 - p) ** 2


def ber_awgn(gamma: float) -> float:
    """BER chính xác của 64-QAM mã Gray trên kênh AWGN (Cho & Yoon, 2002)."""
    sqrt_m = int(np.sqrt(M))
    n = int(np.log2(sqrt_m))
    total = 0.0
    for k in range(1, n + 1):
        s = 0.0
        for i in range(int((1 - 2.0 ** -k) * sqrt_m)):
            w = (-1) ** np.floor(i * 2 ** (k - 1) / sqrt_m) * (2 ** (k - 1) - np.floor(i * 2 ** (k - 1) / sqrt_m + 0.5))
            s += w * erfc((2 * i + 1) * np.sqrt(3 * gamma / (2 * (M - 1))))
        total += s / sqrt_m
    return total / n


def _average_over_rayleigh(f, gamma_avg: float) -> float:
    return quad(lambda u: f(gamma_avg * u) * np.exp(-u), 0, np.inf, limit=400)[0]


def ber_rayleigh(snr_db: float) -> float:
    return _average_over_rayleigh(ber_awgn, 10 ** (snr_db / 10))


def ser_rayleigh(snr_db: float) -> float:
    return _average_over_rayleigh(ser_awgn, 10 ** (snr_db / 10))
