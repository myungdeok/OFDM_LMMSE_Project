import numpy as np

from config import SimConfig
from transmitter.generate_bits import generate_bits
from transmitter.ofdm_transmitter import map_to_subcarriers, ofdm_modulate
from transmitter.qam64_modulate import modulate_64qam


def transmit(cfg: SimConfig, rng: np.random.Generator):
    """Toàn bộ máy phát. Trả về (bit đã phát, tín hiệu phát miền thời gian)."""
    B = cfg.symbols_per_batch
    bits = generate_bits(B * cfg.bits_per_ofdm_symbol, rng)
    symbols = modulate_64qam(bits).reshape(B, cfg.n_data)
    X = map_to_subcarriers(symbols, cfg.n_fft, cfg.data_idx, cfg.pilot_idx, cfg.pilot_value)
    return bits, ofdm_modulate(X, cfg.cp_len)
