"""Kiểm tra từng khối của hệ thống. Chạy: python -m pytest -q"""

import os
import sys
from dataclasses import replace
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from channel.awgn import awgn_noise, noise_variance
from channel.rayleigh import apply_multipath, frequency_response, generate_taps, make_pdp
from config import SimConfig
from evaluation.ber_ser import ErrorCounter
from qam64_table import GRAY_CODE
from receiver.channel_estimation import (channel_correlation, estimation_error_variance,
                                         linear_interp_matrix, lmmse_estimate, lmmse_matrix, ls_estimate)
from receiver.lmmse_equalizer import lmmse_equalize_unbiased
from receiver.ofdm_receiver import ofdm_demodulate
from receiver.qam64_demodulate import demodulate_64qam
from receiver.receiver import prepare_receiver, receive
from simulation import run_snr_point
from transmitter.ofdm_transmitter import ofdm_modulate
from transmitter.qam64_modulate import modulate_64qam
from transmitter.transmitter import transmit

rng = np.random.default_rng(0)
cfg = SimConfig()


def _all_64_points():
    """6 bit của cả 64 tổ hợp."""
    return ((np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1).astype(np.int8)


def _random_ofdm(B):
    """B ký hiệu OFDM chứa 64-QAM ngẫu nhiên."""
    return modulate_64qam(rng.integers(0, 2, 6 * 64 * B)).reshape(B, 64)


# ----- 64-QAM -----
def test_modulate_unit_energy_and_gray():
    """Chòm sao có 64 điểm, Es = 1, hai mức cạnh nhau khác đúng 1 bit."""
    s = modulate_64qam(_all_64_points())
    assert np.isclose(np.mean(np.abs(s) ** 2), 1.0)
    assert len(set(np.round(s, 9))) == 64
    assert all(bin(a ^ b).count("1") == 1 for a, b in zip(GRAY_CODE[:-1], GRAY_CODE[1:]))


def test_demodulate_inverts_modulate():
    """Không nhiễu: giải điều chế phải ra đúng bit đã phát."""
    bits = rng.integers(0, 2, 6 * 5000).astype(np.int8)
    assert np.array_equal(demodulate_64qam(modulate_64qam(bits)), bits)


def test_demodulate_picks_nearest_point():
    """Giải điều chế phải trùng với cách dò điểm gần nhất trong cả 64 điểm."""
    table = _all_64_points()
    pts = modulate_64qam(table)
    r = (rng.standard_normal(3000) + 1j * rng.standard_normal(3000)) * 0.7
    nearest = np.argmin(np.abs(r[:, None] - pts[None, :]), axis=1)
    assert np.array_equal(demodulate_64qam(r), table[nearest].reshape(-1))


def test_error_counter():
    """2 bit sai trong cùng 1 ký hiệu = 2 lỗi bit nhưng chỉ 1 lỗi ký hiệu."""
    tx = np.zeros(12, dtype=np.int8)
    rx = tx.copy()
    rx[[0, 3]] = 1
    c = ErrorCounter()
    c.update(tx, rx)
    assert (c.bit_errors, c.bits, c.symbol_errors, c.symbols) == (2, 12, 1, 2)


# ----- OFDM và kênh -----
def test_ofdm_roundtrip():
    """Kênh lý tưởng: máy thu lấy lại đúng X."""
    X = _random_ofdm(10)
    assert np.allclose(X, ofdm_demodulate(ofdm_modulate(X, cfg.cp_len), cfg.cp_len, cfg.n_fft))


def test_cp_removes_isi():
    """CP đủ dài thì Y = H X; CP quá ngắn thì không."""
    X = _random_ofdm(50)
    h = generate_taps(50, cfg.pdp, rng)
    HX = frequency_response(h, 64) * X
    for cp, ok in [(16, True), (1, False)]:
        Y = ofdm_demodulate(apply_multipath(ofdm_modulate(X, cp), h), cp, 64)
        assert np.allclose(Y, HX) == ok


def test_channel_power_is_one():
    """Mọi kiểu kênh có công suất trung bình bằng 1."""
    for profile, taps, L in [("equal", 3, 3), ("exp", 8, 8), ("flat", 5, 1)]:
        p = make_pdp(profile, taps)
        H = frequency_response(generate_taps(100_000, p, rng), 64)
        assert len(p) == L and np.isclose(p.sum(), 1)
        assert abs(np.mean(np.abs(H) ** 2) - 1) < 0.02


def test_noise_power_after_fft():
    """Nhiễu sau FFT vẫn có phương sai N0."""
    n0 = noise_variance(13)
    W = ofdm_demodulate(awgn_noise((20000, 80), n0, rng), 16, 64)
    assert abs(np.mean(np.abs(W) ** 2) / n0 - 1) < 0.02


# ----- Ước lượng kênh và cân bằng -----
def test_interp_matrix():
    """Trọng số nội suy có tổng 1 và giữ nguyên giá trị tại pilot."""
    A = linear_interp_matrix(cfg.pilot_idx, cfg.n_fft)
    assert np.allclose(A.sum(axis=1), 1)
    assert np.allclose(A[cfg.pilot_idx], np.eye(len(cfg.pilot_idx)))


def test_correlation_matches_measured():
    """Tương quan tính từ PDP khớp tương quan đo trên nhiều kênh ngẫu nhiên."""
    H = frequency_response(generate_taps(100_000, cfg.pdp, rng), 64)
    R = channel_correlation(cfg.pdp, np.arange(64), np.arange(64), 64)
    assert np.linalg.norm(H.T @ H.conj() / len(H) - R) / np.linalg.norm(R) < 0.02


def test_estimation_error():
    """Sai số ước lượng tính sẵn khớp sai số đo được, và LMMSE tốt hơn LS."""
    for profile, taps in [("equal", 3), ("exp", 8)]:
        pdp, n0, P = make_pdp(profile, taps), noise_variance(10), cfg.pilot_idx
        H = frequency_response(generate_taps(20_000, pdp, rng), 64)
        Yp = H[:, P] + awgn_noise((len(H), len(P)), n0, rng)
        A, W = linear_interp_matrix(P, 64), lmmse_matrix(pdp, P, 64, n0, 1.0)
        measured = []
        for M, est in [(A, ls_estimate(Yp, 1.0, A)), (W, lmmse_estimate(Yp, 1.0, W))]:
            measured.append(np.mean(np.abs(est - H) ** 2))
            predicted = np.mean(estimation_error_variance(M, pdp, P, 64, n0, 1.0))
            assert abs(measured[-1] / predicted - 1) < 0.03
        assert measured[1] < measured[0]


def test_equalizer_recovers_symbols():
    """Không nhiễu, biết kênh: cân bằng lấy lại đúng ký hiệu đã phát."""
    X = _random_ofdm(10)
    H = frequency_response(generate_taps(10, cfg.pdp, rng), 64)
    assert np.allclose(lmmse_equalize_unbiased(H * X, H, 0.1, 0.05), X)


# ----- Cả hệ thống -----
def test_receiver_returns_transmitted_bits():
    """Nhiễu cực nhỏ: máy thu LMMSE trả lại đúng toàn bộ bit của máy phát."""
    n0 = 1e-10
    bits, tx = transmit(cfg, rng)
    h = generate_taps(cfg.symbols_per_batch, cfg.pdp, rng)
    rx = apply_multipath(tx, h) + awgn_noise(tx.shape, n0, rng)
    assert np.array_equal(receive(cfg, rx, prepare_receiver(cfg, n0), "lmmse"), bits)


def test_receiver_ranking():
    """Ở 20 dB: AWGN < biết kênh < LMMSE < LS (theo BER)."""
    c = replace(cfg, min_bits=1_500_000, max_bits=1_500_000)
    r = run_snr_point(c, 20.0, np.random.default_rng(1))
    k = r["counters"]
    assert r["awgn"].ber < k["perfect_lmmse"].ber < k["lmmse_lmmse"].ber < k["ls_lmmse"].ber
