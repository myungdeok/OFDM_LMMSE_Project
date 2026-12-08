"""
lmmse.py - BỘ CÂN BẰNG KÊNH TRÊN TỪNG SÓNG MANG CON: ZF VÀ LMMSE
==================================================================

Sau FFT, trên mỗi sóng mang con k:   Y[k] = H[k] X[k] + N[k]
Bộ cân bằng "một tap" nhân Y[k] với một hệ số G[k] để đoán lại X[k].

1) ZF (Zero Forcing):     G = 1 / H
       X_hat = Y / H = X + N / H
   Gỡ hoàn toàn kênh, nhưng khi |H| rất nhỏ (fading sâu) thì N / H bị khuếch
   đại rất lớn.

2) LMMSE:                 G = H* / (|H|^2 + N0/Es)
       Chọn G để sai số bình phương trung bình E|X_hat - X|^2 nhỏ nhất.
       Mẫu số có thêm N0/Es nên khi |H| nhỏ, G không phình to như ZF.

ĐIỂM QUAN TRỌNG khi dùng LMMSE với 64-QAM: BỘ CÂN BẰNG LMMSE BỊ "BIAS"
------------------------------------------------------------------------
    X_hat_LMMSE = alpha * X + nhiễu,   với  alpha = |H|^2 / (|H|^2 + N0/Es)  < 1
Tức chòm sao bị CO NHỎ lại một chút. 64-QAM mang thông tin cả ở biên độ, nên
nếu đưa thẳng vào bộ quyết định (vốn đặt ranh giới theo mức +-1, +-3, ...) thì
các điểm ở rìa bị đoán nhầm vào trong => BER tệ hơn.
Cách làm đúng: chia cho alpha trước khi quyết định ("bỏ bias").
(Trong mô phỏng của project, không bỏ bias làm BER tăng thêm vài phần trăm -
nhỏ nhưng là sai về nguyên tắc, xem đồ thị ZF_vs_LMMSE.png.)

Hệ quả cần nhớ (hay bị hỏi):
    LMMSE đã bỏ bias = H*/(|H|^2) = 1/H = ZF.
=> Với cân bằng một tap trên từng sóng mang con, ZF và LMMSE (bỏ bias) cho
   CÙNG quyết định, CÙNG BER/SER. Ưu điểm của LMMSE nằm ở:
     * sai số bình phương trung bình (MSE) nhỏ hơn - xem đồ thị ZF_vs_LMMSE.png;
     * ƯỚC LƯỢNG KÊNH LMMSE chính xác hơn LS => BER thực sự giảm
       (xem receiver/channel_estimation.py và đồ thị BER_vs_SNR.png).
"""

import numpy as np


def zf_equalize(Y: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Cân bằng ZF: X_hat = Y / H."""
    return Y / H


def lmmse_equalize(Y: np.ndarray, H: np.ndarray, n0: float, es: float = 1.0) -> np.ndarray:
    """
    Cân bằng LMMSE: X_hat = H* Y / (|H|^2 + N0/Es).
    Đầu ra này là ước lượng MMSE (có bias), dùng để tính MSE.
    """
    return np.conj(H) * Y / (np.abs(H) ** 2 + n0 / es)


def lmmse_bias(H: np.ndarray, n0: float, es: float = 1.0) -> np.ndarray:
    """Hệ số co alpha = |H|^2 / (|H|^2 + N0/Es) của bộ cân bằng LMMSE."""
    return np.abs(H) ** 2 / (np.abs(H) ** 2 + n0 / es)


def lmmse_equalize_unbiased(Y: np.ndarray, H: np.ndarray, n0: float, es: float = 1.0) -> np.ndarray:
    """LMMSE rồi bỏ bias (chia cho alpha): dùng đầu ra này để giải điều chế 64-QAM."""
    return lmmse_equalize(Y, H, n0, es) / lmmse_bias(H, n0, es)
