import numpy as np

from qam64_table import BITS_PER_SYMBOL, GRAY_CODE, NORM, PAM8_LEVELS

LEVEL_OF_CODE = np.argsort(GRAY_CODE)


def _bits_to_int(bits3: np.ndarray) -> np.ndarray:
    """Ghép từng nhóm 3 bit thành số nguyên 0..7."""
    return 4 * bits3[:, 0] + 2 * bits3[:, 1] + bits3[:, 2]


def modulate_64qam(bits: np.ndarray) -> np.ndarray:
    """Điều chế 64-QAM: mỗi 6 bit -> 1 ký hiệu phức (3 bit đầu cho trục I, 3 bit sau cho trục Q)."""
    bits = np.asarray(bits).reshape(-1)
    if bits.size % BITS_PER_SYMBOL != 0:
        raise ValueError("Số bit phải chia hết cho 6 với 64-QAM.")
    groups = bits.reshape(-1, BITS_PER_SYMBOL)
    i_level = PAM8_LEVELS[LEVEL_OF_CODE[_bits_to_int(groups[:, :3])]]
    q_level = PAM8_LEVELS[LEVEL_OF_CODE[_bits_to_int(groups[:, 3:])]]
    return (i_level + 1j * q_level) / NORM
