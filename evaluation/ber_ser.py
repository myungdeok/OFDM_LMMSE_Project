from dataclasses import dataclass
import numpy as np

from qam64_table import BITS_PER_SYMBOL


@dataclass
class ErrorCounter:
    """Bộ đếm lỗi của một bộ thu, cộng dồn qua mọi lượt truyền ở một mức SNR."""

    bit_errors: int = 0
    bits: int = 0
    symbol_errors: int = 0
    symbols: int = 0

    def update(self, tx_bits: np.ndarray, rx_bits: np.ndarray) -> None:
        """Cộng thêm một lượt truyền. Ký hiệu 64-QAM bị lỗi nếu sai ít nhất 1 trong 6 bit."""
        wrong = (tx_bits != rx_bits).reshape(-1, BITS_PER_SYMBOL)
        self.bit_errors += int(np.count_nonzero(wrong))
        self.bits += wrong.size
        self.symbol_errors += int(np.count_nonzero(wrong.any(axis=1)))
        self.symbols += wrong.shape[0]

    @property
    def ber(self) -> float:
        """Tỉ lệ lỗi bit."""
        return self.bit_errors / self.bits if self.bits else float("nan")

    @property
    def ser(self) -> float:
        """Tỉ lệ lỗi ký hiệu."""
        return self.symbol_errors / self.symbols if self.symbols else float("nan")
