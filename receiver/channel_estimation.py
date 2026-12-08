"""
channel_estimation.py - ƯỚC LƯỢNG KÊNH TỪ PILOT: LS VÀ LMMSE
=============================================================

Vì sao cần ước lượng kênh?
--------------------------
Bộ cân bằng cần biết H[k] để "gỡ" tác động của kênh. Trong thực tế máy thu
KHÔNG biết H[k], nó phải đo từ các pilot (ký hiệu biết trước).

Tại sóng mang con pilot p:   Y[p] = H[p] * Xp + N[p]     (Xp đã biết)

1) Ước lượng LS (Least Squares - bình phương tối thiểu)
   * Tại pilot:  H_LS[p] = Y[p] / Xp      (chia thẳng, đơn giản nhất)
   * Tại sóng mang dữ liệu: NỘI SUY TUYẾN TÍNH giữa hai pilot hai bên.
   * Nhược điểm: giữ nguyên toàn bộ nhiễu N[p]/Xp, và nội suy tuyến tính
     không khớp hoàn toàn với hình dạng thật của H[k].

2) Ước lượng LMMSE (Linear Minimum Mean Square Error)
   * Dùng thêm hiểu biết thống kê về kênh: các sóng mang con gần nhau có H
     gần giống nhau. Mức "giống nhau" là ma trận tương quan
         R[k, m] = E{ H[k] H*[m] } = sum_l p_l e^{-j 2 pi (k - m) l / N}
     tính thẳng từ PDP của kênh (xem channel/rayleigh.py).
   * Công thức:   H_LMMSE = R_dp (R_pp + N0/|Xp|^2 * I)^(-1) H_LS[pilot]
       - R_pp : tương quan giữa các pilot với nhau        (P x P)
       - R_dp : tương quan giữa mọi sóng mang con và pilot (N x P)
     Nghĩa trực quan: lấy trung bình có trọng số thông minh của các pilot để
     vừa nội suy vừa lọc bớt nhiễu. SNR thấp -> lọc nhiễu mạnh. SNR cao -> gần
     như tin hẳn giá trị pilot, nhưng vẫn nội suy theo đúng thống kê của kênh
     (không phải đường thẳng như LS), nên không bị "chững" BER ở SNR cao như LS.
   * Ma trận W = R_dp (R_pp + ...)^(-1) chỉ phụ thuộc PDP, vị trí pilot và N0
     nên tính MỘT lần cho mỗi mức SNR, rồi dùng cho mọi ký hiệu OFDM.

Giả thiết: máy thu biết PDP của kênh và N0 (giả thiết chuẩn khi học LMMSE).
"""

import numpy as np


def ls_at_pilots(Y_pilot: np.ndarray, pilot_value: complex) -> np.ndarray:
    """H_LS tại vị trí pilot: chia giá trị thu cho pilot đã biết. Mảng (B, P)."""
    return Y_pilot / pilot_value


def linear_interp_matrix(pilot_idx: np.ndarray, n_fft: int) -> np.ndarray:
    """
    Ma trận nội suy tuyến tính A (n_fft x P):  H_full = H_pilot @ A.T

    Sóng mang con k nằm giữa hai pilot p_a <= k < p_b thì
        H[k] = (1 - t) H[p_a] + t H[p_b],   t = (k - p_a) / (p_b - p_a)
    Đáp ứng tần số của kênh rời rạc có tính tuần hoàn chu kỳ N, nên các sóng
    mang con sau pilot cuối được nội suy "vòng" với pilot đầu tiên.
    """
    P = len(pilot_idx)
    A = np.zeros((n_fft, P))
    ext = np.append(pilot_idx, pilot_idx[0] + n_fft)   # thêm pilot "ảo" ở k = N
    for k in range(n_fft):
        kk = k if k >= pilot_idx[0] else k + n_fft
        a = np.searchsorted(ext, kk, side="right") - 1
        a = min(a, P - 1)
        t = (kk - ext[a]) / (ext[a + 1] - ext[a])
        A[k, a] += 1 - t
        A[k, (a + 1) % P] += t
    return A


def ls_estimate(Y_pilot: np.ndarray, pilot_value: complex, interp: np.ndarray) -> np.ndarray:
    """Ước lượng LS trên toàn bộ n_fft sóng mang con. Trả về (B, n_fft)."""
    return ls_at_pilots(Y_pilot, pilot_value) @ interp.T


def channel_correlation(pdp: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_fft: int) -> np.ndarray:
    """R[k, m] = sum_l p_l exp(-j 2 pi (k - m) l / N) với k thuộc `rows`, m thuộc `cols`."""
    diff = rows[:, None] - cols[None, :]
    l = np.arange(len(pdp))
    return np.sum(pdp[None, None, :] * np.exp(-2j * np.pi * diff[..., None] * l / n_fft), axis=-1)


def lmmse_matrix(pdp: np.ndarray, pilot_idx: np.ndarray, n_fft: int,
                 n0: float, pilot_value: complex) -> np.ndarray:
    """
    Tính ma trận LMMSE W (n_fft x P) cho một mức nhiễu N0:
        W = R_dp (R_pp + N0/|Xp|^2 I)^(-1)
    """
    all_idx = np.arange(n_fft)
    R_pp = channel_correlation(pdp, pilot_idx, pilot_idx, n_fft)
    R_dp = channel_correlation(pdp, all_idx, pilot_idx, n_fft)
    reg = (n0 / abs(pilot_value) ** 2) * np.eye(len(pilot_idx))
    # Dùng solve thay cho nghịch đảo trực tiếp để tính ổn định hơn:
    #   W = R_dp @ inv(M)   <=>   W^H = solve(M^H, R_dp^H)
    M = R_pp + reg
    return np.linalg.solve(M.conj().T, R_dp.conj().T).conj().T


def lmmse_estimate(Y_pilot: np.ndarray, pilot_value: complex, W: np.ndarray) -> np.ndarray:
    """Ước lượng LMMSE trên toàn bộ n_fft sóng mang con. Trả về (B, n_fft)."""
    return ls_at_pilots(Y_pilot, pilot_value) @ W.T
