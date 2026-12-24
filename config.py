"""Toàn bộ tham số mô phỏng. Quy ước: Es = 1, tổng công suất kênh = 1, nên SNR = Es/N0."""

from dataclasses import dataclass, field
import numpy as np

from channel.rayleigh import make_pdp
from qam64_table import BITS_PER_SYMBOL


@dataclass
class SimConfig:
    """Tham số của hệ thống OFDM, kênh và vòng lặp Monte Carlo."""

    # OFDM
    n_fft: int = 64                     # số sóng mang con
    cp_len: int = 16                    # độ dài CP (mẫu)
    pilot_spacing: int = 4              # cứ 4 sóng mang con có 1 pilot
    pilot_value: complex = 1.0 + 0.0j

    # Kênh Rayleigh đa đường
    channel_profile: str = "equal"      # "equal" | "exp" | "flat"
    num_taps: int = 3                   # số đường (bỏ qua nếu "flat")
    exp_decay: float = 2.0              # chỉ dùng cho "exp"

    # Monte Carlo
    snr_db_list: np.ndarray = field(default_factory=lambda: np.arange(0, 42, 2))
    symbols_per_batch: int = 500        # số ký hiệu OFDM mỗi lượt
    min_bit_errors: int = 2000
    min_bits: int = 2_000_000
    max_bits: int = 20_000_000
    seed: int = 2026

    @property
    def pilot_idx(self) -> np.ndarray:
        """Vị trí các sóng mang con pilot (16 vị trí)."""
        return np.arange(0, self.n_fft, self.pilot_spacing)

    @property
    def data_idx(self) -> np.ndarray:
        """Vị trí các sóng mang con dữ liệu (48 vị trí)."""
        return np.setdiff1d(np.arange(self.n_fft), self.pilot_idx)

    @property
    def n_data(self) -> int:
        """Số sóng mang con dữ liệu."""
        return len(self.data_idx)

    @property
    def bits_per_ofdm_symbol(self) -> int:
        """Số bit trong 1 ký hiệu OFDM (48 x 6 = 288)."""
        return self.n_data * BITS_PER_SYMBOL

    @property
    def pdp(self) -> np.ndarray:
        """Công suất trung bình của từng đường (tổng = 1)."""
        return make_pdp(self.channel_profile, self.num_taps, self.exp_decay)

    @property
    def channel_len(self) -> int:
        """Số đường của kênh."""
        return len(self.pdp)

    def check(self) -> None:
        """Kiểm tra cấu hình hợp lệ."""
        if self.cp_len < self.channel_len - 1:
            raise ValueError("CP phải dài ít nhất (số đường - 1) mẫu, nếu không sẽ có ISI.")
        if self.n_fft % self.pilot_spacing != 0:
            raise ValueError("n_fft phải chia hết cho pilot_spacing.")
        if len(self.pilot_idx) < self.channel_len:
            raise ValueError("Số pilot phải lớn hơn hoặc bằng số đường của kênh.")
        if abs(self.pilot_value) == 0:
            raise ValueError("Ký hiệu pilot phải khác 0.")
