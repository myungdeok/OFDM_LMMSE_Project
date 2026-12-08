"""
ber_ser.py - ĐẾM LỖI VÀ TÍNH BER, SER, MSE
============================================

BER (Bit Error Rate)    = số bit sai / tổng số bit đã truyền
SER (Symbol Error Rate) = số ký hiệu sai / tổng số ký hiệu đã truyền
    (một ký hiệu 64-QAM sai dù chỉ 1 trong 6 bit sai cũng tính là 1 ký hiệu lỗi)
MSE (Mean Square Error) = trung bình |X_hat - X|^2  - đo độ "lệch" của đầu ra
    bộ cân bằng so với ký hiệu đã phát (LMMSE được thiết kế để MSE nhỏ nhất).

Monte Carlo cộng dồn số lỗi qua nhiều lượt truyền, nên ta dùng một lớp nhỏ
để giữ các bộ đếm.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ErrorCounter:
    bit_errors: int = 0
    bits: int = 0
    symbol_errors: int = 0
    symbols: int = 0
    sq_error_sum: float = 0.0     # tổng |X_hat - X|^2, để tính MSE

    def update(self, tx_bits, rx_bits, tx_sym_idx, rx_sym_idx, tx_symbols=None, eq_out=None):
        """Cộng thêm kết quả của một lượt truyền."""
        self.bit_errors += int(np.count_nonzero(tx_bits != rx_bits))
        self.bits += tx_bits.size
        self.symbol_errors += int(np.count_nonzero(tx_sym_idx != rx_sym_idx))
        self.symbols += tx_sym_idx.size
        if tx_symbols is not None and eq_out is not None:
            self.sq_error_sum += float(np.sum(np.abs(eq_out - tx_symbols) ** 2))

    @property
    def ber(self) -> float:
        return self.bit_errors / self.bits if self.bits else float("nan")

    @property
    def ser(self) -> float:
        return self.symbol_errors / self.symbols if self.symbols else float("nan")

    @property
    def mse(self) -> float:
        return self.sq_error_sum / self.symbols if self.symbols else float("nan")
