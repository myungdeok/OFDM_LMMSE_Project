"""
rayleigh.py - KÊNH RAYLEIGH ĐA ĐƯỜNG (MÔ HÌNH NHIỀU TAP)
=========================================================

Mô hình
-------
Tín hiệu đi tới máy thu theo L đường, đường thứ l đến muộn l mẫu:
    y[n] = h_0 x[n] + h_1 x[n-1] + ... + h_{L-1} x[n-L+1]      (chưa có nhiễu)
Mỗi hệ số h_l (gọi là một "tap") là một số phức Gauss: phần thực và phần ảo
độc lập, trung bình 0  =>  độ lớn |h_l| có phân bố Rayleigh (tên của kênh).
Công suất trung bình E[|h_l|^2] = p_l lấy từ PDP (profile công suất trễ).
Tổng các p_l = 1  =>  E[|H[k]|^2] = 1 (kênh không làm tăng/giảm công suất trung bình).

Giả thiết "block fading"
------------------------
Kênh KHÔNG đổi trong thời gian 1 ký hiệu OFDM, và đổi ngẫu nhiên, độc lập
sang ký hiệu OFDM tiếp theo (fading chậm so với độ dài 1 ký hiệu).

Đáp ứng tần số
--------------
Với IFFT/FFT unitary, sau khi bỏ CP và làm FFT:
    Y[k] = H[k] X[k] + N[k],   trong đó  H[k] = sum_l h_l e^{-j 2 pi k l / N}
tức H = FFT N điểm (KHÔNG chuẩn hóa) của các tap h.
Kênh có nhiều đường với độ trễ khác nhau thì H[k] khác nhau theo k: có sóng
mang con mạnh, có sóng mang con bị "fading sâu" (|H[k]| rất nhỏ).
"""

import numpy as np


def make_pdp(profile: str, num_taps: int, exp_decay: float = 2.0) -> np.ndarray:
    """
    Tạo PDP (công suất trung bình của từng đường), đã chuẩn hóa tổng = 1.

    profile: "equal" (bằng nhau) | "exp" (giảm dần theo hàm mũ) | "flat" (1 đường).
    """
    if profile == "flat":
        p = np.ones(1)                                    # 1 đường duy nhất
    elif profile == "equal":
        p = np.ones(num_taps)                             # L đường mạnh như nhau
    elif profile == "exp":
        p = np.exp(-np.arange(num_taps) / exp_decay)      # đường càng trễ càng yếu
    else:
        raise ValueError(f"Không biết kiểu kênh '{profile}'.")
    return p / p.sum()                                    # chuẩn hóa tổng công suất = 1


def generate_taps(num_ofdm: int, pdp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Sinh hệ số tap cho mỗi ký hiệu OFDM (mỗi ký hiệu một kênh mới - block fading).

    pdp: công suất trung bình từng tap (tổng = 1), độ dài L.
    Trả về h: mảng (num_ofdm, L). Hàng b là kênh của ký hiệu OFDM thứ b.
    """
    L = len(pdp)
    # Phần thực và phần ảo là Gauss chuẩn độc lập. Chia sqrt(2) vì mỗi phần
    # mang một nửa công suất  =>  E[|g|^2] = 1/2 + 1/2 = 1
    g = (rng.standard_normal((num_ofdm, L)) + 1j * rng.standard_normal((num_ofdm, L))) / np.sqrt(2)
    # Nhân với căn công suất của từng tap  =>  E[|h_l|^2] = p_l
    return g * np.sqrt(pdp)[None, :]


def frequency_response(h: np.ndarray, n_fft: int) -> np.ndarray:
    """
    Đáp ứng tần số H[k] trên n_fft sóng mang con, mảng (num_ofdm, n_fft).

    Đây là "đáp án" về kênh: chỉ bộ thu "biết kênh hoàn hảo" mới được dùng,
    và dùng để chấm sai số của các bộ ước lượng kênh.
    """
    # n=n_fft: đệm thêm số 0 sau L tap cho đủ N điểm rồi FFT (không chuẩn hóa)
    return np.fft.fft(h, n=n_fft, axis=1)


def apply_multipath(tx: np.ndarray, h: np.ndarray) -> np.ndarray:
    """
    Cho chuỗi ký hiệu OFDM (đã có CP) đi qua kênh đa đường.

    tx: mảng (B, Ns) - B ký hiệu OFDM phát LIÊN TIẾP, mỗi ký hiệu Ns = cp_len + n_fft mẫu.
    h : mảng (B, L)  - kênh của từng ký hiệu.
    Trả về: mảng (B, Ns) tín hiệu sau kênh (chưa có nhiễu).

    Cách làm (overlap-add):
      - Chập ký hiệu thứ b với kênh h[b] -> ra Ns + L - 1 mẫu.
      - Phần đuôi dài L - 1 mẫu "tràn" sang đầu ký hiệu b+1: đây chính là
        nhiễu giữa các ký hiệu (ISI) do tiếng vọng. Ta cộng nó vào đầu ký hiệu
        sau để mô phỏng ĐÚNG hiện tượng vật lý (không cắt bỏ cho tiện).
      - Nếu CP >= L - 1: phần tràn chỉ rơi vào CP, máy thu bỏ CP là hết ISI.
        Nếu CP ngắn hơn: phần tràn lấn vào dữ liệu -> có lỗi dù không có nhiễu
        (xem test_short_cp_breaks_Y_equals_HX trong tests/).
    """
    B, Ns = tx.shape
    L = h.shape[1]

    # Bước 1: chập tuyến tính từng ký hiệu với kênh của nó.
    # Đường thứ l là bản sao của tín hiệu, trễ l mẫu, nhân với h_l; cộng tất cả lại.
    full = np.zeros((B, Ns + L - 1), dtype=complex)
    for l in range(L):
        full[:, l:l + Ns] += h[:, l:l + 1] * tx

    # Bước 2: giữ Ns mẫu đầu làm tín hiệu của chính ký hiệu đó
    rx = full[:, :Ns].copy()

    # Bước 3: cộng phần đuôi (L - 1 mẫu) của ký hiệu trước vào đầu ký hiệu sau = ISI
    if L > 1:
        rx[1:, :L - 1] += full[:-1, Ns:]
    return rx
