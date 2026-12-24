"""Bảng chòm sao 64-QAM mã Gray, dùng chung cho điều chế (transmitter) và giải điều chế (receiver)."""

import numpy as np

BITS_PER_SYMBOL = 6                                             # 2^6 = 64 điểm
PAM8_LEVELS = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)
GRAY_CODE = np.array([0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100])
NORM = np.sqrt(42.0)                                            # chia cho NORM để Es = 1
