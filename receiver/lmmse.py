"""
lmmse.py - BỘ CÂN BẰNG (EQUALIZER) TRÊN TỪNG SÓNG MANG CON
============================================================

Sau FFT, mỗi sóng mang con chỉ còn một phép nhân:   Y[k] = H[k] X[k] + N[k].
Bộ cân bằng "1 tap" nhân Y[k] với một hệ số G[k] để lấy lại X[k]:  X_hat = G Y.

0) Không cân bằng (G = 1)
       Dùng làm mốc so sánh: chòm sao bị kênh xoay pha và co giãn lung tung,
       BER gần 0.5 dù SNR cao => cho thấy cân bằng là BẮT BUỘC.

1) ZF (Zero Forcing - ép kênh về 0):     G = 1 / H
       X_hat = X + N / H
   Gỡ hoàn toàn kênh, nhưng khi |H| rất nhỏ (fading sâu) thì N/H rất lớn:
   nhiễu bị khuếch đại mạnh.

2) LMMSE (Linear MMSE):                  G = H* / (|H|^2 + N0/Es + sigma_e^2)
       Chọn G để E|X_hat - X|^2 nhỏ nhất. Có thêm N0 ở mẫu số nên khi |H| nhỏ,
       G không bị phình to => không khuếch đại nhiễu.
       sigma_e^2 = sai số ước lượng kênh (bằng 0 khi biết kênh hoàn hảo). Khi kênh
       chỉ là ước lượng, phần sai số này đóng vai trò như nhiễu thêm, nên đưa vào
       mẫu số để bộ cân bằng "thận trọng" hơn (ý tưởng LMMSE bền vững).

   "Bias" của LMMSE: đầu ra trung bình bị CO LẠI:
       X_hat = alpha X + nhiễu,   alpha = |H|^2 / (|H|^2 + N0/Es + sigma_e^2) < 1
   Với 64-QAM, thông tin nằm cả ở BIÊN ĐỘ, nên chòm sao bị co làm điểm rơi
   nhầm ô. Vì vậy trước khi quyết định ta chia lại cho alpha ("bỏ bias").

   Lưu ý quan trọng: bỏ bias xong thì  G / alpha = H* / |H|^2 = 1 / H,  đúng bằng ZF!
   => Với cân bằng 1 tap và quyết định cứng, ZF và LMMSE (bỏ bias) cho CÙNG BER.
      Ưu điểm thật của LMMSE nằm ở:
        * MSE đầu ra nhỏ hơn (quan trọng nếu sau đó có giải mã kênh),
        * bước ƯỚC LƯỢNG KÊNH bằng LMMSE (xem channel_estimation.py) - chính
          bước này làm BER khác biệt rõ rệt so với LS.
   Còn nếu KHÔNG bỏ bias thì BER tăng thêm vài phần trăm (xem kết quả mô phỏng).
"""

import numpy as np


def no_equalize(Y: np.ndarray) -> np.ndarray:
    """Không cân bằng: trả nguyên tín hiệu thu (dùng làm mốc so sánh)."""
    return Y.copy()


def zf_equalize(Y: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Cân bằng ZF: chia thẳng cho kênh."""
    # Mỗi sóng mang con: X_hat[k] = Y[k] / H[k]
    return Y / H


def lmmse_equalize(Y: np.ndarray, H: np.ndarray, n0: float,
                   err_var=0.0, es: float = 1.0) -> np.ndarray:
    """
    Cân bằng LMMSE (CÓ bias): G = H* / (|H|^2 + N0/Es + sigma_e^2).

    err_var: phương sai sai số ước lượng kênh sigma_e^2 (số, hoặc mảng theo sóng mang con).
    """
    # Tử số H* xoay pha ngược lại; mẫu số có thêm nhiễu (N0) và sai số kênh nên không bao giờ quá nhỏ
    return np.conj(H) * Y / (np.abs(H) ** 2 + n0 / es + err_var)


def lmmse_bias(H: np.ndarray, n0: float, err_var=0.0, es: float = 1.0) -> np.ndarray:
    """Hệ số co alpha = |H|^2 / (|H|^2 + N0/Es + sigma_e^2) trên từng sóng mang con."""
    # alpha gần 1 khi |H| lớn (kênh tốt), gần 0 khi |H| rất nhỏ (fading sâu)
    return np.abs(H) ** 2 / (np.abs(H) ** 2 + n0 / es + err_var)


def lmmse_equalize_unbiased(Y: np.ndarray, H: np.ndarray, n0: float,
                            err_var=0.0, es: float = 1.0) -> np.ndarray:
    """LMMSE rồi chia lại cho alpha để chòm sao về đúng kích thước trước khi quyết định."""
    # Chia cho alpha để bù phần bị co; kết quả về mặt số học trùng với ZF
    return lmmse_equalize(Y, H, n0, err_var, es) / lmmse_bias(H, n0, err_var, es)
