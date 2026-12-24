import numpy as np

from qam64_table import GRAY_CODE, NORM


def _int_to_bits(values: np.ndarray) -> np.ndarray:
    """Tách mỗi số nguyên 0..7 thành 3 bit."""
    return np.stack([(values >> 2) & 1, (values >> 1) & 1, values & 1], axis=1).astype(np.int8)


def _nearest_level(x: np.ndarray) -> np.ndarray:
    """Vị trí (0..7) của mức biên độ gần nhất trên một trục."""
    return np.clip(np.rint((x * NORM + 7) / 2), 0, 7).astype(int)


def demodulate_64qam(symbols: np.ndarray) -> np.ndarray:
    """Giải điều chế 64-QAM: mỗi ký hiệu phức -> điểm chòm sao gần nhất -> 6 bit."""
    symbols = np.asarray(symbols).reshape(-1)
    bits_i = _int_to_bits(GRAY_CODE[_nearest_level(symbols.real)])
    bits_q = _int_to_bits(GRAY_CODE[_nearest_level(symbols.imag)])
    return np.hstack([bits_i, bits_q]).reshape(-1)
