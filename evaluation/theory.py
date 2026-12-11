"""
theory.py - CÔNG THỨC LÝ THUYẾT ĐỂ KIỂM CHỨNG MÔ PHỎNG
=======================================================

Mô phỏng chỉ đáng tin khi KHỚP lý thuyết ở những trường hợp đã biết đáp án:

* Kênh AWGN (không fading), 64-QAM, gamma = Es/N0:
      SER = 1 - (1 - p)^2,   p = 2 (1 - 1/sqrt(M)) Q( sqrt(3 gamma / (M - 1)) )
      BER (mã Gray): công thức chính xác của Cho & Yoon (2002).

* Kênh Rayleigh, máy thu BIẾT CHÍNH XÁC kênh: mỗi sóng mang con có SNR tức thời
  gamma * |H|^2, trong đó |H|^2 có phân bố mũ (vì H là Gauss phức). Tỉ lệ lỗi
  là TRUNG BÌNH tỉ lệ lỗi AWGN theo phân bố đó:
      P_Rayleigh(gamma) = tích phân_0^inf  P_AWGN(gamma * u) e^{-u} du

* MSE của bộ cân bằng LMMSE (có bias, biết kênh) trên kênh Rayleigh:
      MSE = E[ N0 / (|H|^2 + N0) ] = x e^x E1(x),   x = 1/gamma,
  E1 là hàm tích phân mũ. Còn MSE của ZF = E[N0 / |H|^2] = VÔ CÙNG (tích phân
  phân kỳ vì |H|^2 có xác suất đáng kể rất gần 0). Vì vậy đường MSE của ZF trong
  mô phỏng gồ ghề, phụ thuộc vào "lần xui" gặp fading cực sâu.
"""

import numpy as np
from scipy.special import erfc, exp1
from scipy.integrate import quad

M = 64   # số điểm chòm sao
K = 6    # số bit / ký hiệu


def qfunc(x):
    """Hàm Q: xác suất biến Gauss chuẩn lớn hơn x."""
    return 0.5 * erfc(x / np.sqrt(2))


def ser_awgn(gamma: float) -> float:
    """SER chính xác của 64-QAM vuông trên kênh AWGN, gamma = Es/N0 (tuyến tính)."""
    # p = xác suất sai trên MỘT trục PAM-8; hai trục độc lập nên đúng cả hai là (1 - p)^2
    p = 2 * (1 - 1 / np.sqrt(M)) * qfunc(np.sqrt(3 * gamma / (M - 1)))
    return 1 - (1 - p) ** 2


def ber_awgn(gamma: float) -> float:
    """BER chính xác của 64-QAM mã Gray trên kênh AWGN (Cho & Yoon, 2002)."""
    sqrt_m = int(np.sqrt(M))            # 8 mức mỗi trục
    n = int(np.log2(sqrt_m))            # 3 bit mỗi trục
    total = 0.0
    # Cộng xác suất sai của từng bit k trên một trục (bit k = 1..3)
    for k in range(1, n + 1):
        s = 0.0
        for i in range(int((1 - 2.0 ** -k) * sqrt_m)):
            # Trọng số +/- của từng khoảng cách (2i + 1) theo công thức Cho & Yoon
            w = (-1) ** np.floor(i * 2 ** (k - 1) / sqrt_m) * (2 ** (k - 1) - np.floor(i * 2 ** (k - 1) / sqrt_m + 0.5))
            s += w * erfc((2 * i + 1) * np.sqrt(3 * gamma / (2 * (M - 1))))
        total += s / sqrt_m
    # Trung bình trên n bit của một trục (trục I và Q giống nhau)
    return total / n


def _average_over_rayleigh(f, gamma_avg: float) -> float:
    """Lấy trung bình f(SNR tức thời) khi |H|^2 ~ phân bố mũ trung bình 1."""
    return quad(lambda u: f(gamma_avg * u) * np.exp(-u), 0, np.inf, limit=400)[0]


def ber_rayleigh(snr_db: float) -> float:
    """BER lý thuyết trên kênh Rayleigh khi biết kênh hoàn hảo (đường nét đứt trên đồ thị)."""
    return _average_over_rayleigh(ber_awgn, 10 ** (snr_db / 10))


def ser_rayleigh(snr_db: float) -> float:
    """SER lý thuyết trên kênh Rayleigh khi biết kênh hoàn hảo."""
    return _average_over_rayleigh(ser_awgn, 10 ** (snr_db / 10))


def mse_lmmse_rayleigh(snr_db: float) -> float:
    """MSE đầu ra bộ cân bằng LMMSE (có bias, biết kênh) trên kênh Rayleigh."""
    x = 10 ** (-snr_db / 10)            # x = 1/gamma = N0
    return float(x * np.exp(x) * exp1(x))
