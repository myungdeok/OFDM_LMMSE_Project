"""
config.py - TOÀN BỘ THAM SỐ CỦA MÔ PHỎNG Ở MỘT CHỖ
=====================================================

Muốn đổi cấu hình (số sóng mang con, độ dài CP, số tap kênh, dải SNR...) thì
CHỈ sửa file này. Các file khác chỉ đọc tham số từ đây, không tự đặt số.

Quy ước dùng trong toàn project
-------------------------------
* Năng lượng mỗi ký hiệu QAM: Es = 1 (chòm sao đã chuẩn hóa).
* IFFT/FFT dùng dạng "unitary" (norm="ortho"): công suất miền thời gian
  bằng công suất miền tần số, nên nhiễu thêm vào miền thời gian có phương
  sai N0 thì sau FFT trên mỗi sóng mang con vẫn có phương sai N0.
* Kênh Rayleigh có tổng công suất các tap bằng 1  =>  E[|H[k]|^2] = 1.
* Vì 3 điều trên:   SNR = Es / N0  (SNR trung bình trên mỗi sóng mang con).
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class SimConfig:
    # ------------------------------------------------------------------ #
    # 1. Tham số OFDM
    # ------------------------------------------------------------------ #
    n_fft: int = 64          # Số sóng mang con N (cỡ IFFT/FFT), giống Wi-Fi 802.11a
    cp_len: int = 16         # Độ dài tiền tố vòng (Cyclic Prefix) = N/4 mẫu
    pilot_spacing: int = 4   # Cứ 4 sóng mang con thì có 1 pilot (pilot dạng "comb")
    pilot_value: complex = 1.0 + 0.0j  # Ký hiệu pilot, máy phát và máy thu đều biết trước

    # ------------------------------------------------------------------ #
    # 2. Tham số điều chế
    # ------------------------------------------------------------------ #
    bits_per_symbol: int = 6  # 64-QAM: 2^6 = 64 điểm  =>  6 bit / ký hiệu

    # ------------------------------------------------------------------ #
    # 3. Tham số kênh Rayleigh đa đường
    # ------------------------------------------------------------------ #
    # Profile công suất trễ (PDP): công suất trung bình của từng tap h_l.
    # Mặc định 3 tap bằng nhau như mô hình nhóm đã thống nhất h = [h0, h1, h2].
    # Có thể đổi, ví dụ PDP giảm dần: (0.6, 0.3, 0.1). Code tự chuẩn hóa tổng = 1.
    pdp: tuple = (1 / 3, 1 / 3, 1 / 3)

    # ------------------------------------------------------------------ #
    # 4. Tham số Monte Carlo
    # ------------------------------------------------------------------ #
    snr_db_list: np.ndarray = field(default_factory=lambda: np.arange(0, 42, 2))
    symbols_per_batch: int = 500     # Số ký hiệu OFDM xử lý cùng lúc trong 1 lượt
    min_bit_errors: int = 2000       # Dừng sớm khi đã đếm đủ số bit lỗi này ...
    min_bits: int = 2_000_000        # ... VÀ đã truyền ít nhất chừng này bit
    max_bits: int = 20_000_000       # Giới hạn trên số bit cho mỗi mức SNR
    seed: int = 2026                 # Hạt giống ngẫu nhiên => chạy lại ra đúng kết quả cũ

    # ------------------------------------------------------------------ #
    # Các đại lượng suy ra (không cần sửa)
    # ------------------------------------------------------------------ #
    @property
    def pilot_idx(self) -> np.ndarray:
        """Chỉ số các sóng mang con mang pilot: 0, 4, 8, ..., 60."""
        return np.arange(0, self.n_fft, self.pilot_spacing)

    @property
    def data_idx(self) -> np.ndarray:
        """Chỉ số các sóng mang con mang dữ liệu (những chỗ không phải pilot)."""
        return np.setdiff1d(np.arange(self.n_fft), self.pilot_idx)

    @property
    def n_data(self) -> int:
        """Số sóng mang con dữ liệu trong 1 ký hiệu OFDM (64 - 16 = 48)."""
        return len(self.data_idx)

    @property
    def bits_per_ofdm_symbol(self) -> int:
        """Số bit dữ liệu mang trong 1 ký hiệu OFDM (48 x 6 = 288)."""
        return self.n_data * self.bits_per_symbol

    @property
    def pdp_normalized(self) -> np.ndarray:
        """PDP đã chuẩn hóa để tổng công suất các tap bằng 1."""
        p = np.asarray(self.pdp, dtype=float)
        return p / p.sum()

    @property
    def num_taps(self) -> int:
        return len(self.pdp)

    def check(self) -> None:
        """Kiểm tra cấu hình hợp lệ trước khi chạy."""
        if self.cp_len < self.num_taps - 1:
            raise ValueError("CP phải dài ít nhất (số tap - 1) mẫu, nếu không sẽ có ISI.")
        if self.n_fft % self.pilot_spacing != 0:
            raise ValueError("n_fft phải chia hết cho pilot_spacing.")
        if abs(self.pilot_value) == 0:
            raise ValueError("Ký hiệu pilot phải khác 0.")
