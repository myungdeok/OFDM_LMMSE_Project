import numpy as np


def generate_bits(num_bits: int, rng: np.random.Generator) -> np.ndarray:
    """Sinh num_bits bit 0/1 ngẫu nhiên."""
    return rng.integers(0, 2, size=num_bits, dtype=np.int8)
