"""
ofdm_transmitter.py - MÁY PHÁT OFDM: CHÈN PILOT, IFFT, THÊM CP
================================================================

Một ký hiệu OFDM được tạo qua 3 bước:

  1. Sắp xếp lên sóng mang con (miền tần số, vector X dài N):
       - sóng mang con pilot  (0, 4, 8, ...): đặt ký hiệu pilot đã biết trước
       - các sóng mang con còn lại          : đặt ký hiệu 64-QAM của dữ liệu
     Pilot là "mẫu thử" để máy thu đo (ước lượng) kênh truyền.

  2. IFFT: chuyển N ký hiệu ở miền tần số thành N mẫu ở miền thời gian.
     Dùng norm="ortho" (IFFT unitary) để công suất mẫu thời gian = Es = 1.

  3. Thêm tiền tố vòng (CP): chép cp_len mẫu CUỐI lên ĐẦU ký hiệu.
     CP hứng phần "tiếng vọng" của ký hiệu trước do kênh đa đường gây ra,
     và biến phép chập tuyến tính của kênh thành chập vòng => sau FFT ta có
     Y[k] = H[k] X[k] + N[k]  trên từng sóng mang con.
"""

import numpy as np


def map_to_subcarriers(data_symbols: np.ndarray, n_fft: int, data_idx: np.ndarray,
                       pilot_idx: np.ndarray, pilot_value: complex) -> np.ndarray:
    """
    Bước 1: đặt dữ liệu và pilot lên lưới sóng mang con.

    data_symbols: mảng (B, n_data) - B ký hiệu OFDM, mỗi cái n_data ký hiệu QAM.
    Trả về X: mảng (B, n_fft) ở miền tần số.
    """
    num_ofdm = data_symbols.shape[0]
    X = np.zeros((num_ofdm, n_fft), dtype=complex)
    X[:, data_idx] = data_symbols
    X[:, pilot_idx] = pilot_value
    return X


def ofdm_modulate(X: np.ndarray, cp_len: int) -> np.ndarray:
    """
    Bước 2 + 3: IFFT rồi thêm CP.

    X: mảng (B, n_fft) ở miền tần số.
    Trả về: mảng (B, cp_len + n_fft) ở miền thời gian, mỗi hàng là 1 ký hiệu OFDM có CP.
    """
    x = np.fft.ifft(X, axis=1, norm="ortho")       # miền tần số -> miền thời gian
    cp = x[:, -cp_len:]                             # cp_len mẫu cuối
    return np.concatenate([cp, x], axis=1)          # [CP | ký hiệu]
