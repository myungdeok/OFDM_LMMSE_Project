"""
ofdm_receiver.py - MÁY THU OFDM: BỎ CP, FFT, TÁCH PILOT VÀ DỮ LIỆU
====================================================================

Làm ngược máy phát:
  1) Bỏ cp_len mẫu đầu (đoạn CP, nơi chứa phần ISI do tiếng vọng).
  2) FFT unitary để quay về miền tần số: được Y[k] trên N sóng mang con.
     Khi CP đủ dài:   Y[k] = H[k] X[k] + N[k]   (mỗi sóng mang con 1 phép nhân)
  3) Tách các sóng mang con pilot (để ước lượng kênh) và dữ liệu (để cân bằng).
"""

import numpy as np


def ofdm_demodulate(rx: np.ndarray, cp_len: int, n_fft: int) -> np.ndarray:
    """rx: (B, cp_len + n_fft) miền thời gian  ->  Y: (B, n_fft) miền tần số."""
    # Bỏ đoạn CP ở đầu, giữ đúng n_fft mẫu của ký hiệu
    no_cp = rx[:, cp_len:cp_len + n_fft]
    # FFT unitary (cặp với IFFT unitary ở máy phát)
    return np.fft.fft(no_cp, axis=1, norm="ortho")


def split_pilots_data(Y: np.ndarray, pilot_idx: np.ndarray, data_idx: np.ndarray):
    """Trả về (Y tại các pilot, Y tại các sóng mang dữ liệu)."""
    return Y[:, pilot_idx], Y[:, data_idx]
