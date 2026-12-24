"""Ghép máy phát -> kênh -> máy thu -> đếm lỗi, và chạy Monte Carlo theo SNR."""

from dataclasses import dataclass
import numpy as np

from channel.awgn import awgn_noise, noise_variance
from channel.rayleigh import apply_multipath, frequency_response, generate_taps
from config import SimConfig
from evaluation.ber_ser import ErrorCounter
from receiver.receiver import prepare_receiver, receive, receive_awgn
from transmitter.transmitter import transmit


@dataclass(frozen=True)
class Receiver:
    """Một bộ thu cần so sánh: tên cột trong CSV và cách ước lượng kênh."""

    key: str
    estimator: str


RECEIVERS = [
    Receiver("perfect_lmmse", "perfect"),
    Receiver("ls_lmmse", "ls"),
    Receiver("lmmse_lmmse", "lmmse"),
]


def run_snr_point(cfg: SimConfig, snr_db: float, rng: np.random.Generator, receivers=RECEIVERS) -> dict:
    """Mô phỏng một mức SNR, lặp tới khi đủ số bit lỗi và số bit yêu cầu."""
    n0 = noise_variance(snr_db)
    setup = prepare_receiver(cfg, n0)
    counters = {r.key: ErrorCounter() for r in receivers}
    awgn_counter = ErrorCounter()

    while True:
        # Máy phát
        bits, tx = transmit(cfg, rng)

        # Kênh (cùng một mẫu nhiễu cho kênh Rayleigh và kênh AWGN tham chiếu)
        h = generate_taps(cfg.symbols_per_batch, cfg.pdp, rng)
        noise = awgn_noise(tx.shape, n0, rng)
        rx = apply_multipath(tx, h) + noise
        rx_awgn = tx + noise

        # Máy thu và đếm lỗi
        H_true = frequency_response(h, cfg.n_fft)
        for r in receivers:
            counters[r.key].update(bits, receive(cfg, rx, setup, r.estimator, H_true))
        awgn_counter.update(bits, receive_awgn(cfg, rx_awgn))

        sent = awgn_counter.bits
        enough_errors = all(c.bit_errors >= cfg.min_bit_errors for c in counters.values())
        if (enough_errors and sent >= cfg.min_bits) or sent >= cfg.max_bits:
            break

    return {"snr_db": float(snr_db), "counters": counters, "awgn": awgn_counter}


def run_simulation(cfg: SimConfig, receivers=RECEIVERS) -> list:
    """Mô phỏng toàn bộ dải SNR trong config."""
    cfg.check()
    rng = np.random.default_rng(cfg.seed)
    results = []
    for snr_db in cfg.snr_db_list:
        res = run_snr_point(cfg, snr_db, rng, receivers)
        results.append(res)
        line = " | ".join(f"{k}: BER={c.ber:.2e}" for k, c in res["counters"].items())
        print(f"SNR = {snr_db:5.1f} dB | {res['awgn'].bits:>10,} bit | {line}")
    return results
