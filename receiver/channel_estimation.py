"""
channel_estimation.py - ƯỚC LƯỢNG KÊNH TỪ PILOT: LS VÀ LMMSE
=============================================================

Vì sao cần ước lượng kênh?
--------------------------
Bộ cân bằng cần biết H[k] để "gỡ" tác động của kênh. Máy thu thật KHÔNG biết
H[k]; nó phải đo từ các pilot (ký hiệu biết trước) được truyền CÙNG dữ liệu,
đi qua CÙNG kênh và CÙNG nhiễu. Tại sóng mang con pilot p:

        Y[p] = H[p] * Xp + N[p]          (Xp đã biết)

1) Ước lượng LS (Least Squares - bình phương tối thiểu)
   * Tại pilot:  H_LS[p] = Y[p] / Xp = H[p] + N[p] / Xp     (chia thẳng)
   * Tại sóng mang dữ liệu: NỘI SUY TUYẾN TÍNH giữa hai pilot hai bên.
   * Nhược điểm: giữ nguyên toàn bộ nhiễu, và đường thẳng không khớp hoàn
     toàn hình dạng thật của H[k] => sai số không giảm về 0 khi SNR tăng.

2) Ước lượng LMMSE (Linear Minimum Mean Square Error)
   * Dùng thêm hiểu biết thống kê về kênh: sóng mang con gần nhau thì H gần
     giống nhau. Mức "giống nhau" là ma trận tương quan
         R[k, m] = E{ H[k] H*[m] } = sum_l p_l e^{-j 2 pi (k - m) l / N}
     tính thẳng từ PDP của kênh.
   * Công thức:   H_LMMSE = W H_LS[pilot],   W = R_dp (R_pp + N0/|Xp|^2 I)^(-1)
       - R_pp : tương quan giữa các pilot với nhau        (P x P)
       - R_dp : tương quan giữa mọi sóng mang con và pilot (N x P)
     Ý nghĩa: lấy trung bình có trọng số THÔNG MINH của các pilot, vừa nội suy
     vừa lọc nhiễu. SNR thấp -> lọc nhiễu mạnh. SNR cao -> tin pilot nhiều hơn
     nhưng vẫn nội suy theo đúng thống kê kênh (không phải đường thẳng như LS).
   * W chỉ phụ thuộc PDP, vị trí pilot và N0 => tính MỘT lần cho mỗi mức SNR.

Giả thiết: máy thu biết PDP của kênh và N0 (giả thiết chuẩn khi học LMMSE).

3) Phương sai sai số ước lượng sigma_e^2[k] = E|H_hat[k] - H[k]|^2
   Cả LS lẫn LMMSE đều có dạng H_hat = A * H_LS[pilot] (A là ma trận nội suy
   hoặc ma trận W), nên tính được CHÍNH XÁC sai số trung bình từ PDP và N0.
   Bộ cân bằng LMMSE dùng sigma_e^2 này để biết kênh ước lượng "đáng tin" đến
   đâu (ý tưởng LMMSE bền vững - xem receiver/lmmse.py).
"""

import numpy as np


def ls_at_pilots(Y_pilot: np.ndarray, pilot_value: complex) -> np.ndarray:
    """H_LS tại vị trí pilot: chia giá trị thu cho pilot đã biết. Mảng (B, P)."""
    return Y_pilot / pilot_value


def linear_interp_matrix(pilot_idx: np.ndarray, n_fft: int) -> np.ndarray:
    """
    Ma trận nội suy tuyến tính A (n_fft x P), dùng như:  H_full = H_pilot @ A.T

    Sóng mang con k nằm giữa hai pilot p_a <= k < p_b thì
        H[k] = (1 - t) H[p_a] + t H[p_b],   t = (k - p_a) / (p_b - p_a)
    Đáp ứng tần số của kênh rời rạc tuần hoàn chu kỳ N, nên các sóng mang con
    sau pilot cuối được nội suy "vòng" với pilot đầu tiên (như xếp thành vòng tròn).
    """
    P = len(pilot_idx)
    A = np.zeros((n_fft, P))
    # Thêm một pilot "ảo" ở vị trí pilot đầu + N để xử lý đoạn vòng ở cuối
    ext = np.append(pilot_idx, pilot_idx[0] + n_fft)
    for k in range(n_fft):
        # Đưa k về cùng "vòng" với dãy pilot (k trước pilot đầu thì cộng thêm N)
        kk = k if k >= pilot_idx[0] else k + n_fft
        # a = chỉ số pilot bên trái gần nhất của k
        a = min(np.searchsorted(ext, kk, side="right") - 1, P - 1)
        # t = khoảng cách tương đối từ pilot trái tới k (0 tại pilot trái, ~1 sát pilot phải)
        t = (kk - ext[a]) / (ext[a + 1] - ext[a])
        # Trọng số: pilot trái nhận (1 - t), pilot phải nhận t (pilot phải có thể là pilot đầu do vòng)
        A[k, a] += 1 - t
        A[k, (a + 1) % P] += t
    return A


def ls_estimate(Y_pilot: np.ndarray, pilot_value: complex, interp: np.ndarray) -> np.ndarray:
    """Ước lượng LS trên toàn bộ n_fft sóng mang con. Trả về (B, n_fft)."""
    # Bước 1: chia tại pilot.  Bước 2: nội suy bằng ma trận A (nhân ma trận cho cả B hàng một lúc)
    return ls_at_pilots(Y_pilot, pilot_value) @ interp.T


def channel_correlation(pdp: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_fft: int) -> np.ndarray:
    """
    Ma trận tương quan kênh  R[k, m] = sum_l p_l exp(-j 2 pi (k - m) l / N),
    với k chạy trong `rows`, m chạy trong `cols`.
    """
    diff = rows[:, None] - cols[None, :]          # ma trận các hiệu (k - m)
    l = np.arange(len(pdp))                       # chỉ số các tap 0..L-1
    # Cộng theo l (trục cuối): mỗi tap góp p_l * e^{-j 2 pi (k - m) l / N}
    return np.sum(pdp[None, None, :] * np.exp(-2j * np.pi * diff[..., None] * l / n_fft), axis=-1)


def lmmse_matrix(pdp: np.ndarray, pilot_idx: np.ndarray, n_fft: int,
                 n0: float, pilot_value: complex) -> np.ndarray:
    """
    Ma trận LMMSE W (n_fft x P) cho một mức nhiễu N0:
        W = R_dp (R_pp + N0/|Xp|^2 I)^(-1)
    """
    all_idx = np.arange(n_fft)
    R_pp = channel_correlation(pdp, pilot_idx, pilot_idx, n_fft)   # pilot với pilot
    R_dp = channel_correlation(pdp, all_idx, pilot_idx, n_fft)     # mọi sóng mang con với pilot
    # Phương sai nhiễu của H_LS tại pilot là N0/|Xp|^2 (vì đã chia cho Xp)
    M = R_pp + (n0 / abs(pilot_value) ** 2) * np.eye(len(pilot_idx))
    # Tính W = R_dp @ inv(M) bằng solve cho ổn định số:  W^H = solve(M^H, R_dp^H)
    return np.linalg.solve(M.conj().T, R_dp.conj().T).conj().T


def lmmse_estimate(Y_pilot: np.ndarray, pilot_value: complex, W: np.ndarray) -> np.ndarray:
    """Ước lượng LMMSE trên toàn bộ n_fft sóng mang con. Trả về (B, n_fft)."""
    # Giống LS nhưng thay ma trận nội suy tuyến tính bằng ma trận LMMSE W
    return ls_at_pilots(Y_pilot, pilot_value) @ W.T


def estimation_error_variance(A: np.ndarray, pdp: np.ndarray, pilot_idx: np.ndarray,
                              n_fft: int, n0: float, pilot_value: complex) -> np.ndarray:
    """
    Sai số trung bình lý thuyết sigma_e^2[k] = E|H_hat[k] - H[k]|^2 của bộ ước
    lượng dạng  H_hat = A @ H_LS[pilot]  (A = ma trận nội suy LS, hoặc W của LMMSE).

    Viết sai số:  e = A (H_p + N_p / Xp) - H. Lấy kỳ vọng của |e|^2 gồm 4 phần:
        sigma_e^2 = [A R_pp A^H] + s [A A^H] - 2 Re[A R_pd] + R_kk     (lấy đường chéo)
    với s = N0/|Xp|^2, R_pd[j, k] = E{H[p_j] H*[k]}, R_kk = E|H[k]|^2 = 1.
    Trả về mảng (n_fft,): sai số trung bình tại từng sóng mang con.
    """
    all_idx = np.arange(n_fft)
    R_pp = channel_correlation(pdp, pilot_idx, pilot_idx, n_fft)   # (P, P)
    R_pd = channel_correlation(pdp, pilot_idx, all_idx, n_fft)     # (P, N)
    s = n0 / abs(pilot_value) ** 2
    # Đường chéo của A M A^H tính nhanh bằng sum((A M) * conj(A)) theo hàng
    term_signal = np.sum((A @ R_pp) * A.conj(), axis=1)           # phần kênh đi qua bộ ước lượng
    term_noise = s * np.sum(np.abs(A) ** 2, axis=1)               # phần nhiễu đi qua bộ ước lượng
    term_cross = np.sum(A * R_pd.T, axis=1)                       # tương quan giữa ước lượng và kênh thật
    return np.real(term_signal + term_noise - 2 * term_cross.real + np.sum(pdp))
