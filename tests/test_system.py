"""
test_system.py - KIỂM TRA TỪNG KHỐI CỦA HỆ THỐNG
==================================================

Chạy:  python -m pytest -q        (từ thư mục gốc của project)

Mỗi test kiểm tra một tính chất "phải đúng" của một khối. Nếu sửa code mà
test hỏng, nghĩa là đã làm sai một khối nào đó.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SimConfig
from transmitter.qam64 import modulate_64qam, demodulate_64qam, GRAY_CODE
from transmitter.ofdm_transmitter import ofdm_modulate
from channel.rayleigh import generate_taps, frequency_response, apply_multipath
from channel.awgn import add_awgn, noise_variance
from receiver.ofdm_receiver import ofdm_demodulate
from receiver.channel_estimation import ls_estimate, linear_interp_matrix, lmmse_matrix, lmmse_estimate
from receiver.lmmse import zf_equalize, lmmse_equalize_unbiased
from evaluation import theory

rng = np.random.default_rng(0)
cfg = SimConfig()


def _all_64_points():
    """6 bit cho cả 64 tổ hợp 0..63."""
    return ((np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1).astype(np.int8)


def test_qam_unit_energy_and_gray():
    s = modulate_64qam(_all_64_points().ravel())
    assert np.isclose(np.mean(np.abs(s) ** 2), 1.0)                # Es = 1
    # Mã Gray: hai mức PAM-8 cạnh nhau khác đúng 1 bit
    for a, b in zip(GRAY_CODE[:-1], GRAY_CODE[1:]):
        assert bin(a ^ b).count("1") == 1
    assert len(set(np.round(s, 9))) == 64                            # 64 điểm phân biệt


def test_qam_roundtrip():
    bits = rng.integers(0, 2, 6 * 5000).astype(np.int8)
    assert np.array_equal(demodulate_64qam(modulate_64qam(bits)), bits)


def test_ofdm_roundtrip_ideal_channel():
    """Kênh lý tưởng (1 tap = 1), không nhiễu: máy thu phải lấy lại đúng X."""
    X = modulate_64qam(rng.integers(0, 2, 6 * 64 * 10)).reshape(10, 64)
    Y = ofdm_demodulate(ofdm_modulate(X, cfg.cp_len), cfg.cp_len, cfg.n_fft)
    assert np.allclose(X, Y)


def test_channel_gives_Y_equals_HX_when_cp_long_enough():
    """Không nhiễu, CP >= L-1: sau FFT phải có Y[k] = H[k] X[k] chính xác."""
    B = 50
    X = modulate_64qam(rng.integers(0, 2, 6 * 64 * B)).reshape(B, 64)
    h = generate_taps(B, cfg.pdp_normalized, rng)
    Y = ofdm_demodulate(apply_multipath(ofdm_modulate(X, cfg.cp_len), h), cfg.cp_len, cfg.n_fft)
    assert np.allclose(Y, frequency_response(h, 64) * X)


def test_no_cp_breaks_Y_equals_HX():
    """Không có CP, kênh 3 tap: Y khác H X (có ISI từ ký hiệu trước và mất tính chập vòng)."""
    B = 50
    X = modulate_64qam(rng.integers(0, 2, 6 * 64 * B)).reshape(B, 64)
    h = generate_taps(B, cfg.pdp_normalized, rng)
    Y = ofdm_demodulate(apply_multipath(ofdm_modulate(X, 1)[:, 1:], h), 0, 64)
    assert not np.allclose(Y, frequency_response(h, 64) * X)


def test_channel_power_normalized():
    h = generate_taps(200_000, cfg.pdp_normalized, rng)
    assert abs(np.mean(np.abs(frequency_response(h, 64)) ** 2) - 1) < 0.01


def test_awgn_snr():
    x = np.ones(400_000, dtype=complex)
    for snr in [0, 10, 20]:
        y = add_awgn(x, noise_variance(snr), rng)
        measured = 10 * np.log10(1 / np.mean(np.abs(y - x) ** 2))
        assert abs(measured - snr) < 0.05


def test_lmmse_unbiased_equals_zf():
    H = (rng.standard_normal(1000) + 1j * rng.standard_normal(1000)) / np.sqrt(2)
    Y = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    assert np.allclose(lmmse_equalize_unbiased(Y, H, 0.1), zf_equalize(Y, H))


def test_interp_matrix_rows_sum_to_one_and_hit_pilots():
    A = linear_interp_matrix(cfg.pilot_idx, cfg.n_fft)
    assert np.allclose(A.sum(axis=1), 1)
    assert np.allclose(A[cfg.pilot_idx], np.eye(len(cfg.pilot_idx)))


def test_lmmse_estimator_better_than_ls():
    """Ở SNR thấp, ước lượng LMMSE phải có sai số nhỏ hơn LS."""
    B, n0 = 2000, noise_variance(5)
    h = generate_taps(B, cfg.pdp_normalized, rng)
    H = frequency_response(h, 64)
    Yp = H[:, cfg.pilot_idx] * cfg.pilot_value + np.sqrt(n0 / 2) * (
        rng.standard_normal((B, 16)) + 1j * rng.standard_normal((B, 16)))
    A = linear_interp_matrix(cfg.pilot_idx, 64)
    W = lmmse_matrix(cfg.pdp_normalized, cfg.pilot_idx, 64, n0, cfg.pilot_value)
    mse_ls = np.mean(np.abs(ls_estimate(Yp, cfg.pilot_value, A) - H) ** 2)
    mse_lmmse = np.mean(np.abs(lmmse_estimate(Yp, cfg.pilot_value, W) - H) ** 2)
    assert mse_lmmse < 0.5 * mse_ls


def test_theory_matches_independent_monte_carlo_awgn():
    """Công thức BER/SER AWGN trong theory.py phải khớp Monte Carlo dùng chính modem của project."""
    from transmitter.qam64 import symbol_index
    snr = 16
    b = rng.integers(0, 2, 6 * 300_000).astype(np.int8)
    s = modulate_64qam(b)
    r = add_awgn(s, noise_variance(snr), rng)
    g = 10 ** (snr / 10)
    assert abs(np.mean(demodulate_64qam(r) != b) / theory.ber_awgn(g) - 1) < 0.03
    assert abs(np.mean(symbol_index(r) != symbol_index(s)) / theory.ser_awgn(g) - 1) < 0.03


def test_rayleigh_ser_integral_matches_closed_form():
    """SER Rayleigh tính bằng tích phân phải khớp công thức đóng (Simon & Alouini)."""
    M, g = 64, 10 ** 2.0
    a = 1 - 1 / np.sqrt(M); bb = 1.5 * g / (M - 1); mu = np.sqrt(bb / (1 + bb))
    closed = 2 * a * (1 - mu) - a ** 2 * (1 - (4 / np.pi) * mu * np.arctan(1 / mu))
    assert abs(theory.ser_rayleigh(20) / closed - 1) < 1e-4


def test_noise_variance_after_fft_is_n0():
    """FFT unitary: nhiễu sau FFT trên mỗi sóng mang con vẫn có phương sai N0 (cơ sở của SNR = Es/N0)."""
    n0 = 0.05
    W = ofdm_demodulate(add_awgn(np.zeros((20000, 80), complex), n0, rng), 16, 64)
    assert abs(np.mean(np.abs(W) ** 2) / n0 - 1) < 0.02


def test_lmmse_estimator_reaches_theoretical_mmse():
    """MSE của ước lượng LMMSE phải bằng MMSE lý thuyết: tr(R - R_dp (R_pp + N0 I)^-1 R_dp^H) / N."""
    from receiver.channel_estimation import channel_correlation
    n0, P, N = noise_variance(10), cfg.pilot_idx, cfg.n_fft
    R = channel_correlation(cfg.pdp_normalized, np.arange(N), np.arange(N), N)
    Rpp = channel_correlation(cfg.pdp_normalized, P, P, N)
    Rdp = channel_correlation(cfg.pdp_normalized, np.arange(N), P, N)
    mmse = np.real(np.trace(R - Rdp @ np.linalg.inv(Rpp + n0 * np.eye(len(P))) @ Rdp.conj().T)) / N
    B = 20000
    H = frequency_response(generate_taps(B, cfg.pdp_normalized, rng), N)
    Yp = H[:, P] + np.sqrt(n0 / 2) * (rng.standard_normal((B, len(P))) + 1j * rng.standard_normal((B, len(P))))
    mse = np.mean(np.abs(lmmse_estimate(Yp, 1.0, lmmse_matrix(cfg.pdp_normalized, P, N, n0, 1.0)) - H) ** 2)
    assert abs(mse / mmse - 1) < 0.03
