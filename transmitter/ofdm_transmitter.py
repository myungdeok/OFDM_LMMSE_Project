"""
ofdm_transmitter.py - MÁY PHÁT OFDM: ĐẶT LÊN SÓNG MANG CON, IFFT, THÊM CP
==========================================================================

Ba bước của máy phát OFDM:

1) Đặt ký hiệu lên N sóng mang con (miền tần số):
     - Vị trí pilot (0, 4, 8, ...): đặt ký hiệu pilot đã biết trước.
     - Các vị trí còn lại: đặt ký hiệu dữ liệu 64-QAM.
   Pilot giống "hàng mẫu": máy thu biết trước nó là gì, nên nhìn pilot nhận
   được là biết kênh đã làm méo ra sao (xem receiver/channel_estimation.py).

2) IFFT: gộp N sóng mang con thành MỘT tín hiệu theo thời gian, dài N mẫu.

3) Thêm CP (Cyclic Prefix - tiền tố vòng): chép cp_len mẫu CUỐI lên ĐẦU.
       [ x[N-cp], ..., x[N-1] | x[0], x[1], ..., x[N-1] ]
          (CP, cp_len mẫu)          (ký hiệu gốc, N mẫu)
   Hai tác dụng:
     * Tiếng vọng của ký hiệu trước chỉ rơi vào đoạn CP -> bỏ CP là hết ISI.
     * Tín hiệu trông "tuần hoàn" với kênh, nhờ vậy sau FFT mỗi sóng mang con
       chỉ bị méo theo kiểu MỘT phép nhân:  Y[k] = H[k] X[k] + N[k].
"""

import numpy as np


def map_to_subcarriers(data_symbols: np.ndarray, n_fft: int,
                       data_idx: np.ndarray, pilot_idx: np.ndarray,
                       pilot_value: complex) -> np.ndarray:
    """
    Tạo ma trận miền tần số X kích thước (B, n_fft), mỗi hàng là 1 ký hiệu OFDM.

    data_symbols: (B, số sóng mang dữ liệu) - ký hiệu 64-QAM của B ký hiệu OFDM.
    """
    num_ofdm = data_symbols.shape[0]
    # Bắt đầu bằng ma trận toàn 0, mỗi hàng là 64 "ô" của một ký hiệu OFDM
    X = np.zeros((num_ofdm, n_fft), dtype=complex)
    # Đổ dữ liệu vào 48 ô dữ liệu
    X[:, data_idx] = data_symbols
    # Đổ pilot (giá trị biết trước) vào 16 ô pilot
    X[:, pilot_idx] = pilot_value
    return X


def ofdm_modulate(X: np.ndarray, cp_len: int) -> np.ndarray:
    """
    IFFT từng hàng rồi thêm CP.

    X: (B, n_fft) miền tần số.  Trả về: (B, cp_len + n_fft) miền thời gian.
    """
    # norm="ortho" = IFFT unitary: công suất tín hiệu không đổi khi đổi miền
    x = np.fft.ifft(X, axis=1, norm="ortho")
    # Lấy cp_len mẫu cuối của mỗi ký hiệu (cp_len = 0 thì không có CP)
    cp = x[:, x.shape[1] - cp_len:]
    # Ghép CP lên đầu: [CP | ký hiệu gốc]
    return np.concatenate([cp, x], axis=1)
