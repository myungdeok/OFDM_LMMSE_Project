"""
ofdm_receiver.py - MÁY THU OFDM: BỎ CP, FFT, TÁCH PILOT VÀ DỮ LIỆU
====================================================================

Làm ngược lại máy phát:
  1. Bỏ CP     : vứt cp_len mẫu đầu (chứa phần tiếng vọng của ký hiệu trước).
  2. FFT       : N mẫu thời gian -> N giá trị trên N sóng mang con, Y[k].
  3. Tách ra   : Y tại vị trí pilot (để ước lượng kênh) và Y tại vị trí dữ liệu
                 (để cân bằng rồi giải điều chế).
"""

import numpy as np


def ofdm_demodulate(rx: np.ndarray, cp_len: int, n_fft: int) -> np.ndarray:
    """
    rx: mảng (B, cp_len + n_fft) tín hiệu thu ở miền thời gian.
    Trả về Y: mảng (B, n_fft) ở miền tần số.
    """
    no_cp = rx[:, cp_len:cp_len + n_fft]           # bước 1: bỏ CP
    return np.fft.fft(no_cp, axis=1, norm="ortho")  # bước 2: FFT unitary


def split_pilots_data(Y: np.ndarray, pilot_idx: np.ndarray, data_idx: np.ndarray):
    """Bước 3: trả về (Y tại pilot, Y tại dữ liệu)."""
    return Y[:, pilot_idx], Y[:, data_idx]
