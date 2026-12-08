"""
rayleigh.py - KÊNH RAYLEIGH ĐA ĐƯỜNG (MÔ HÌNH NHIỀU TAP)
=========================================================

Mô hình
-------
Tín hiệu đi tới máy thu theo L đường, đường thứ l trễ l mẫu:

    y[n] = h_0 x[n] + h_1 x[n-1] + ... + h_{L-1} x[n-L+1]      (chưa có nhiễu)

Mỗi hệ số h_l là một số phức Gauss: phần thực và phần ảo độc lập, trung bình 0,
nên |h_l| có phân bố Rayleigh. Công suất trung bình E[|h_l|^2] = p_l lấy từ PDP
(profile công suất trễ) trong config. Tổng p_l = 1 => E[|H[k]|^2] = 1.

Giả thiết "block fading"
------------------------
Kênh KHÔNG đổi trong thời gian 1 ký hiệu OFDM, và đổi ngẫu nhiên, độc lập
sang ký hiệu OFDM tiếp theo (fading chậm so với 1 ký hiệu).

Đáp ứng tần số
--------------
Với tín hiệu dùng IFFT/FFT unitary (norm="ortho"), sau khi bỏ CP và làm FFT:
    Y[k] = H[k] X[k] + N[k],   trong đó  H[k] = sum_l h_l e^{-j 2 pi k l / N}
tức H = FFT N điểm (KHÔNG chuẩn hóa) của các tap h.
"""

import numpy as np


def generate_taps(num_ofdm: int, pdp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Sinh hệ số tap cho mỗi ký hiệu OFDM.

    pdp: công suất trung bình từng tap (đã chuẩn hóa tổng = 1), độ dài L.
    Trả về h: mảng (num_ofdm, L). Hàng b là kênh của ký hiệu OFDM thứ b.

    Vì sao chia cho sqrt(2)?  Phần thực và phần ảo mỗi phần mang một nửa
    công suất, nên mỗi phần có phương sai p_l / 2  =>  E[|h_l|^2] = p_l.
    """
    L = len(pdp)
    g = (rng.standard_normal((num_ofdm, L)) + 1j * rng.standard_normal((num_ofdm, L))) / np.sqrt(2)
    return g * np.sqrt(pdp)[None, :]


def frequency_response(h: np.ndarray, n_fft: int) -> np.ndarray:
    """Đáp ứng tần số H[k] trên n_fft sóng mang con, mảng (num_ofdm, n_fft)."""
    return np.fft.fft(h, n=n_fft, axis=1)


def apply_multipath(tx: np.ndarray, h: np.ndarray) -> np.ndarray:
    """
    Cho chuỗi ký hiệu OFDM (đã có CP) đi qua kênh đa đường.

    tx: mảng (B, Ns), B ký hiệu OFDM phát liên tiếp, mỗi ký hiệu Ns = cp_len + n_fft mẫu.
    h : mảng (B, L), kênh của từng ký hiệu.

    Cách làm (overlap-add):
      - Chập ký hiệu thứ b với kênh h[b] -> ra Ns + L - 1 mẫu.
      - Phần đuôi dài L - 1 mẫu "tràn" sang đầu ký hiệu b+1: đây chính là
        nhiễu giữa các ký hiệu (ISI) do tiếng vọng. Ta cộng nó vào đầu ký hiệu
        sau để mô phỏng đúng hiện tượng vật lý.
      - Nếu CP >= L - 1, phần tràn chỉ rơi vào CP và sẽ bị máy thu bỏ đi.
    Trả về: mảng (B, Ns) tín hiệu sau kênh (chưa có nhiễu).
    """
    B, Ns = tx.shape
    L = h.shape[1]
    full = np.zeros((B, Ns + L - 1), dtype=complex)
    for l in range(L):                                 # tổng các đường trễ l mẫu
        full[:, l:l + Ns] += h[:, l:l + 1] * tx

    rx = full[:, :Ns].copy()
    if L > 1:
        rx[1:, :L - 1] += full[:-1, Ns:]               # đuôi ký hiệu trước -> đầu ký hiệu sau
    return rx
