"""
config.py - TOÀN BỘ THAM SỐ CỦA MÔ PHỎNG Ở MỘT CHỖ
=====================================================

Muốn đổi cấu hình (số sóng mang con, độ dài CP, kiểu kênh, dải SNR...) thì
CHỈ sửa file này. Các file khác chỉ đọc tham số từ đây, không tự đặt số.

Quy ước dùng chung cho cả project (rất quan trọng, mọi công thức dựa vào đây)
-----------------------------------------------------------------------------
* Năng lượng trung bình mỗi ký hiệu QAM:  Es = 1  (chòm sao đã chuẩn hóa).
* IFFT/FFT dùng dạng "unitary" (norm="ortho"): công suất trước và sau biến
  đổi bằng nhau. Nhờ vậy nhiễu có phương sai N0 ở miền thời gian thì sau FFT,
  trên mỗi sóng mang con, nhiễu vẫn có phương sai đúng bằng N0.
* Tổng công suất các tap của kênh bằng 1  =>  E[|H[k]|^2] = 1.
* Từ 3 điều trên:  SNR = Es / N0  chính là SNR trung bình trên mỗi sóng mang con.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class SimConfig:
    """Gói mọi tham số mô phỏng. Tạo bằng SimConfig(), đổi bằng SimConfig(cp_len=8, ...)."""

    # ------------------------------------------------------------------ #
    # 1. Tham số OFDM
    # ------------------------------------------------------------------ #
    n_fft: int = 64          # Số sóng mang con N (kích thước IFFT/FFT), giống Wi-Fi 802.11a
    cp_len: int = 16         # Độ dài tiền tố vòng CP (Cyclic Prefix) = N/4 mẫu
    pilot_spacing: int = 4   # Cứ 4 sóng mang con thì có 1 pilot (kiểu "răng lược" - comb)
    pilot_value: complex = 1.0 + 0.0j   # Ký hiệu pilot: máy phát và máy thu đều biết trước

    # ------------------------------------------------------------------ #
    # 2. Tham số điều chế
    # ------------------------------------------------------------------ #
    bits_per_symbol: int = 6  # 64-QAM có 2^6 = 64 điểm  =>  mỗi ký hiệu mang 6 bit

    # ------------------------------------------------------------------ #
    # 3. Tham số kênh Rayleigh đa đường
    # ------------------------------------------------------------------ #
    # Kiểu "profile công suất trễ" (PDP = công suất trung bình của từng đường):
    #   "equal" : num_taps đường, công suất bằng nhau. Mặc định 3 đường h = [h0, h1, h2]
    #             đúng như mô hình nhóm đã thống nhất.
    #   "exp"   : num_taps đường, công suất giảm dần theo hàm mũ exp(-l / exp_decay)
    #             (đường càng trễ càng yếu, giống thực tế hơn).
    #   "flat"  : chỉ 1 đường => fading phẳng, mọi sóng mang con chịu cùng một hệ số.
    channel_profile: str = "equal"
    num_taps: int = 3          # Số đường L (bị bỏ qua nếu profile = "flat")
    exp_decay: float = 2.0     # Hệ số suy giảm, chỉ dùng khi profile = "exp"

    # ------------------------------------------------------------------ #
    # 4. Tham số Monte Carlo (mô phỏng chính)
    # ------------------------------------------------------------------ #
    snr_db_list: np.ndarray = field(default_factory=lambda: np.arange(0, 42, 2))  # 0, 2, ..., 40 dB
    symbols_per_batch: int = 500     # Số ký hiệu OFDM xử lý cùng lúc trong 1 lượt (tính theo khối cho nhanh)
    min_bit_errors: int = 2000       # Chỉ dừng khi mỗi bộ thu đã đếm được ít nhất chừng này bit lỗi ...
    min_bits: int = 2_000_000        # ... VÀ đã truyền ít nhất chừng này bit
    max_bits: int = 20_000_000       # Giới hạn trên số bit ở mỗi mức SNR (để không chạy mãi)
    seed: int = 2026                 # Hạt giống ngẫu nhiên: chạy lại lần nào cũng ra đúng kết quả cũ

    # ------------------------------------------------------------------ #
    # 5. Tham số cho các thí nghiệm phụ (experiments.py) và hình minh họa
    # ------------------------------------------------------------------ #
    exp_snr_db: tuple = (0, 5, 10, 15, 20, 25, 30, 35, 40)  # Dải SNR thưa hơn cho thí nghiệm phụ
    exp_bits_per_point: int = 600_000                       # Số bit cố định cho mỗi điểm của thí nghiệm phụ
    cp_values: tuple = (0, 1, 2, 16)                        # Các độ dài CP được thử trong thí nghiệm CP
    demo_snr_db: float = 25.0                               # SNR dùng để vẽ chòm sao minh họa
    demo_est_snr_db: float = 15.0                           # SNR dùng để vẽ ví dụ ước lượng kênh

    # ------------------------------------------------------------------ #
    # Các đại lượng suy ra từ tham số ở trên (không cần sửa)
    # ------------------------------------------------------------------ #
    @property
    def pilot_idx(self) -> np.ndarray:
        """Chỉ số các sóng mang con mang pilot: 0, 4, 8, ..., 60 (16 cái)."""
        return np.arange(0, self.n_fft, self.pilot_spacing)

    @property
    def data_idx(self) -> np.ndarray:
        """Chỉ số các sóng mang con mang dữ liệu = những chỗ không phải pilot (48 cái)."""
        return np.setdiff1d(np.arange(self.n_fft), self.pilot_idx)

    @property
    def n_data(self) -> int:
        """Số sóng mang con dữ liệu trong 1 ký hiệu OFDM (64 - 16 = 48)."""
        return len(self.data_idx)

    @property
    def bits_per_ofdm_symbol(self) -> int:
        """Số bit dữ liệu mang trong 1 ký hiệu OFDM (48 x 6 = 288 bit)."""
        return self.n_data * self.bits_per_symbol

    @property
    def pdp(self) -> np.ndarray:
        """PDP đã chuẩn hóa (tổng = 1), tính từ kiểu kênh ở mục 3."""
        # Import ở đây để tránh vòng lặp import (channel không cần biết tới config)
        from channel.rayleigh import make_pdp
        return make_pdp(self.channel_profile, self.num_taps, self.exp_decay)

    @property
    def channel_len(self) -> int:
        """Số đường thực sự của kênh (L). Kênh phẳng có L = 1."""
        return len(self.pdp)

    def check(self, allow_isi: bool = False) -> None:
        """
        Kiểm tra cấu hình hợp lệ trước khi chạy.
        allow_isi=True dùng cho thí nghiệm CP, nơi ta CỐ TÌNH cho CP ngắn để thấy ISI.
        """
        # CP phải dài hơn phần "tiếng vọng" của kênh (L - 1 mẫu), nếu không sẽ có ISI
        if not allow_isi and self.cp_len < self.channel_len - 1:
            raise ValueError("CP phải dài ít nhất (số đường - 1) mẫu, nếu không sẽ có ISI.")
        # Pilot phải rải đều trên N sóng mang con
        if self.n_fft % self.pilot_spacing != 0:
            raise ValueError("n_fft phải chia hết cho pilot_spacing.")
        # Số pilot phải >= số đường thì mới đủ "thông tin" để dựng lại kênh
        if len(self.pilot_idx) < self.channel_len:
            raise ValueError("Số pilot phải lớn hơn hoặc bằng số đường của kênh.")
        # Pilot bằng 0 thì máy thu không thể chia để ước lượng
        if abs(self.pilot_value) == 0:
            raise ValueError("Ký hiệu pilot phải khác 0.")
