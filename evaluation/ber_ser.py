"""
ber_ser.py - ĐẾM LỖI VÀ TÍNH BER, SER, MSE
============================================

BER (Bit Error Rate)    = số bit sai / tổng số bit đã truyền
SER (Symbol Error Rate) = số ký hiệu sai / tổng số ký hiệu đã truyền
    (một ký hiệu 64-QAM sai dù chỉ 1 trong 6 bit sai cũng tính là 1 ký hiệu lỗi)
MSE (Mean Square Error) = trung bình |X_hat - X|^2: đo độ "lệch" của đầu ra
    bộ cân bằng so với ký hiệu đã phát (LMMSE được thiết kế để MSE nhỏ nhất).

Monte Carlo cộng dồn số lỗi qua rất nhiều lượt truyền, nên ta dùng một lớp nhỏ
giữ các bộ đếm, mỗi lượt gọi update() để cộng thêm.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ErrorCounter:
    """Bộ đếm lỗi của MỘT bộ thu, cộng dồn qua mọi lượt truyền ở một mức SNR."""

    bit_errors: int = 0         # tổng số bit sai
    bits: int = 0               # tổng số bit đã truyền
    symbol_errors: int = 0      # tổng số ký hiệu sai
    symbols: int = 0            # tổng số ký hiệu đã truyền
    sq_error_sum: float = 0.0   # tổng |X_hat - X|^2, để tính MSE

    def update(self, tx_bits, rx_bits, tx_sym_idx, rx_sym_idx, tx_symbols=None, eq_out=None):
        """Cộng thêm kết quả của một lượt truyền."""
        # So từng bit: chỗ nào khác nhau là một bit lỗi
        self.bit_errors += int(np.count_nonzero(tx_bits != rx_bits))
        self.bits += tx_bits.size
        # So số thứ tự điểm chòm sao (0..63): khác nhau là một ký hiệu lỗi
        self.symbol_errors += int(np.count_nonzero(tx_sym_idx != rx_sym_idx))
        self.symbols += tx_sym_idx.size
        # MSE chỉ tính khi được đưa vào đầu ra bộ cân bằng
        if tx_symbols is not None and eq_out is not None:
            self.sq_error_sum += float(np.sum(np.abs(eq_out - tx_symbols) ** 2))

    @property
    def ber(self) -> float:
        """Tỉ lệ lỗi bit (nan nếu chưa truyền bit nào)."""
        return self.bit_errors / self.bits if self.bits else float("nan")

    @property
    def ser(self) -> float:
        """Tỉ lệ lỗi ký hiệu."""
        return self.symbol_errors / self.symbols if self.symbols else float("nan")

    @property
    def mse(self) -> float:
        """Sai số bình phương trung bình của đầu ra bộ cân bằng."""
        return self.sq_error_sum / self.symbols if self.symbols else float("nan")
