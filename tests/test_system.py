"""
test_system.py - KIỂM TRA TỪNG KHỐI CỦA HỆ THỐNG
==================================================

Chạy:  python -m pytest -q        (từ thư mục gốc của project)

Mỗi test kiểm tra một tính chất "phải đúng" của một khối, bằng một cách tính
ĐỘC LẬP với code đang kiểm tra (không tự so code với chính nó). Nếu sửa code mà
test hỏng, nghĩa là đã làm sai một khối nào đó.
"""

import os
import sys
import numpy as np

# Cho phép import các module của project khi chạy pytest từ thư mục gốc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SimConfig
from transmitter.qam64 import (modulate_64qam, demodulate_64qam, symbol_index,
                               GRAY_CODE, PAM8_LEVELS, NORM)
from transmitter.ofdm_transmitter import ofdm_modulate
from channel.rayleigh import make_pdp, generate_taps, frequency_response, apply_multipath
from channel.awgn import add_awgn, noise_variance
from receiver.ofdm_receiver import ofdm_demodulate
from receiver.channel_estimation import (ls_estimate, linear_interp_matrix, lmmse_matrix,
                                         lmmse_estimate, channel_correlation,
                                         estimation_error_variance)
from receiver.lmmse import zf_equalize, lmmse_equalize, lmmse_equalize_unbiased
from evaluation import theory

rng = np.random.default_rng(0)     # bộ sinh ngẫu nhiên riêng cho test
cfg = SimConfig()                  # cấu hình mặc định (kênh 3 đường bằng nhau)


# ---------------------------------------------------------------------- #
# Hàm phụ cho test
# ---------------------------------------------------------------------- #
def _all_64_points():
    """6 bit của cả 64 tổ hợp 0..63."""
    return ((np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1).astype(np.int8)


def _random_ofdm(B):
    """B ký hiệu OFDM toàn dữ liệu 64-QAM ngẫu nhiên, mảng (B, 64)."""
    return modulate_64qam(rng.integers(0, 2, 6 * 64 * B)).reshape(B, 64)


def _noisy_pilots(H, n0):
    """Giá trị thu tại pilot: H[p] * Xp + nhiễu (Xp = 1)."""
    B, P = H.shape[0], len(cfg.pilot_idx)
    return H[:, cfg.pilot_idx] + np.sqrt(n0 / 2) * (rng.standard_normal((B, P)) + 1j * rng.standard_normal((B, P)))


# ---------------------------------------------------------------------- #
# 1. Điều chế 64-QAM
# ---------------------------------------------------------------------- #
def test_qam_unit_energy_and_gray():
    s = modulate_64qam(_all_64_points().ravel())
    assert np.isclose(np.mean(np.abs(s) ** 2), 1.0)                # Es = 1
    for a, b in zip(GRAY_CODE[:-1], GRAY_CODE[1:]):                 # mức cạnh nhau khác đúng 1 bit
        assert bin(a ^ b).count("1") == 1
    assert len(set(np.round(s, 9))) == 64                            # đủ 64 điểm phân biệt


def test_qam_roundtrip():
    """Không nhiễu: điều chế rồi giải điều chế phải ra đúng bit ban đầu."""
    bits = rng.integers(0, 2, 6 * 5000).astype(np.int8)
    assert np.array_equal(demodulate_64qam(modulate_64qam(bits)), bits)


def test_detection_is_nearest_point():
    """Quyết định bằng làm tròn phải trùng với tìm điểm gần nhất bằng cách dò cả 64 điểm."""
    pts = modulate_64qam(_all_64_points().ravel())
    r = (rng.standard_normal(3000) + 1j * rng.standard_normal(3000)) * 0.7
    brute = np.argmin(np.abs(r[:, None] - pts[None, :]), axis=1)   # dò hết 64 điểm
    # symbol_index đánh số theo (vị trí I, vị trí Q); đổi điểm dò được sang cùng cách đánh số
    assert np.array_equal(symbol_index(pts[brute]), symbol_index(r))


# ---------------------------------------------------------------------- #
# 2. OFDM và kênh
# ---------------------------------------------------------------------- #
def test_ofdm_roundtrip_ideal_channel():
    """Kênh lý tưởng, không nhiễu: máy thu phải lấy lại đúng X."""
    X = _random_ofdm(10)
    Y = ofdm_demodulate(ofdm_modulate(X, cfg.cp_len), cfg.cp_len, cfg.n_fft)
    assert np.allclose(X, Y)


def test_channel_gives_Y_equals_HX_when_cp_long_enough():
    """Không nhiễu, CP >= L-1: sau FFT phải có Y[k] = H[k] X[k] chính xác (dù có ký hiệu trước)."""
    for profile, taps in [("equal", 3), ("exp", 8)]:
        X = _random_ofdm(50)
        h = generate_taps(50, make_pdp(profile, taps), rng)
        Y = ofdm_demodulate(apply_multipath(ofdm_modulate(X, cfg.cp_len), h), cfg.cp_len, cfg.n_fft)
        assert np.allclose(Y, frequency_response(h, 64) * X)


def test_short_cp_breaks_Y_equals_HX():
    """CP ngắn hơn L-1 (ở đây CP = 1, kênh 3 đường): Y khác H X vì có ISI."""
    X = _random_ofdm(50)
    h = generate_taps(50, cfg.pdp, rng)
    Y = ofdm_demodulate(apply_multipath(ofdm_modulate(X, 1), h), 1, 64)
    assert not np.allclose(Y, frequency_response(h, 64) * X)


def test_pdp_profiles_and_channel_power():
    """Mọi kiểu kênh: tổng PDP = 1 và công suất trung bình mỗi sóng mang con = 1."""
    for profile, taps, L in [("equal", 3, 3), ("exp", 8, 8), ("flat", 5, 1)]:
        p = make_pdp(profile, taps)
        assert len(p) == L and np.isclose(p.sum(), 1)
        H = frequency_response(generate_taps(100_000, p, rng), 64)
        assert abs(np.mean(np.abs(H) ** 2) - 1) < 0.02
        # |H[k]|^2 phân bố mũ => P(|H|^2 < 0.1) = 1 - e^-0.1 ≈ 0.095 (tính chất Rayleigh)
        assert abs(np.mean(np.abs(H[:, 7]) ** 2 < 0.1) - (1 - np.exp(-0.1))) < 0.01


def test_awgn_snr():
    x = np.ones(400_000, dtype=complex)
    for snr in [0, 10, 20]:
        y = add_awgn(x, noise_variance(snr), rng)
        measured = 10 * np.log10(1 / np.mean(np.abs(y - x) ** 2))
        assert abs(measured - snr) < 0.05


def test_noise_variance_after_fft_is_n0():
    """FFT unitary: nhiễu sau FFT vẫn có phương sai N0 (cơ sở của SNR = Es/N0)."""
    n0 = 0.05
    W = ofdm_demodulate(add_awgn(np.zeros((20000, 80), complex), n0, rng), 16, 64)
    assert abs(np.mean(np.abs(W) ** 2) / n0 - 1) < 0.02


# ---------------------------------------------------------------------- #
# 3. Ước lượng kênh
# ---------------------------------------------------------------------- #
def test_interp_matrix_rows_sum_to_one_and_hit_pilots():
    A = linear_interp_matrix(cfg.pilot_idx, cfg.n_fft)
    assert np.allclose(A.sum(axis=1), 1)                                   # trọng số cộng lại = 1
    assert np.allclose(A[cfg.pilot_idx], np.eye(len(cfg.pilot_idx)))      # tại pilot giữ nguyên giá trị


def test_correlation_matches_empirical():
    """Ma trận R tính từ PDP phải khớp tương quan đo được từ rất nhiều kênh ngẫu nhiên."""
    H = frequency_response(generate_taps(100_000, cfg.pdp, rng), 64)
    R_emp = H.T @ H.conj() / H.shape[0]
    R_th = channel_correlation(cfg.pdp, np.arange(64), np.arange(64), 64)
    assert np.linalg.norm(R_emp - R_th) / np.linalg.norm(R_th) < 0.02


def test_lmmse_matrix_equals_inverse_formula():
    """W tính bằng solve phải bằng đúng công thức R_dp (R_pp + N0 I)^-1."""
    n0, P = noise_variance(10), cfg.pilot_idx
    W = lmmse_matrix(cfg.pdp, P, 64, n0, 1.0)
    Rpp = channel_correlation(cfg.pdp, P, P, 64)
    Rdp = channel_correlation(cfg.pdp, np.arange(64), P, 64)
    assert np.allclose(W, Rdp @ np.linalg.inv(Rpp + n0 * np.eye(len(P))))


def test_error_variance_formula_matches_simulation():
    """sigma_e^2 lý thuyết của LS và LMMSE phải khớp sai số đo được, ở nhiều kiểu kênh."""
    for profile, taps in [("equal", 3), ("exp", 8)]:
        pdp, n0 = make_pdp(profile, taps), noise_variance(10)
        H = frequency_response(generate_taps(20_000, pdp, rng), 64)
        Yp = _noisy_pilots(H, n0)
        A = linear_interp_matrix(cfg.pilot_idx, 64)
        W = lmmse_matrix(pdp, cfg.pilot_idx, 64, n0, 1.0)
        for M, est in [(A, ls_estimate(Yp, 1.0, A)), (W, lmmse_estimate(Yp, 1.0, W))]:
            measured = np.mean(np.abs(est - H) ** 2)
            predicted = np.mean(estimation_error_variance(M, pdp, cfg.pilot_idx, 64, n0, 1.0))
            assert abs(measured / predicted - 1) < 0.03


def test_lmmse_estimator_reaches_mmse_and_beats_ls():
    """Sai số của LMMSE = MMSE lý thuyết tr(R - W R_dp^H)/N, và nhỏ hơn hẳn LS."""
    n0, P = noise_variance(5), cfg.pilot_idx
    W = lmmse_matrix(cfg.pdp, P, 64, n0, 1.0)
    R = channel_correlation(cfg.pdp, np.arange(64), np.arange(64), 64)
    Rdp = channel_correlation(cfg.pdp, np.arange(64), P, 64)
    mmse = np.real(np.trace(R - W @ Rdp.conj().T)) / 64
    ev = estimation_error_variance(W, cfg.pdp, P, 64, n0, 1.0)
    ev_ls = estimation_error_variance(linear_interp_matrix(P, 64), cfg.pdp, P, 64, n0, 1.0)
    assert np.isclose(np.mean(ev), mmse)
    assert np.mean(ev) < 0.5 * np.mean(ev_ls)


# ---------------------------------------------------------------------- #
# 4. Bộ cân bằng
# ---------------------------------------------------------------------- #
def test_lmmse_unbiased_equals_zf():
    """Bỏ bias xong, LMMSE trùng ZF - kể cả khi có thêm sai số ước lượng trong mẫu số."""
    H = (rng.standard_normal(1000) + 1j * rng.standard_normal(1000)) / np.sqrt(2)
    Y = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    assert np.allclose(lmmse_equalize_unbiased(Y, H, 0.1), zf_equalize(Y, H))
    assert np.allclose(lmmse_equalize_unbiased(Y, H, 0.1, err_var=0.05), zf_equalize(Y, H))


def test_lmmse_equalizer_mse_matches_closed_form():
    """MSE đầu ra LMMSE (có bias, biết kênh) phải khớp công thức x e^x E1(x)."""
    n = 400_000
    for snr in [0, 10, 20]:
        n0 = noise_variance(snr)
        H = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        X = modulate_64qam(rng.integers(0, 2, 6 * n))
        Y = H * X + np.sqrt(n0 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        mse = np.mean(np.abs(lmmse_equalize(Y, H, n0) - X) ** 2)
        assert abs(mse / theory.mse_lmmse_rayleigh(snr) - 1) < 0.02


# ---------------------------------------------------------------------- #
# 5. Công thức lý thuyết (kiểm bằng cách tính độc lập)
# ---------------------------------------------------------------------- #
def test_theory_matches_independent_monte_carlo_awgn():
    """BER/SER AWGN lý thuyết phải khớp Monte Carlo dùng chính modem của project."""
    snr = 16
    b = rng.integers(0, 2, 6 * 300_000).astype(np.int8)
    s = modulate_64qam(b)
    r = add_awgn(s, noise_variance(snr), rng)
    g = 10 ** (snr / 10)
    assert abs(np.mean(demodulate_64qam(r) != b) / theory.ber_awgn(g) - 1) < 0.03
    assert abs(np.mean(symbol_index(r) != symbol_index(s)) / theory.ser_awgn(g) - 1) < 0.03


def test_ber_awgn_equals_transition_matrix_method():
    """
    Tính BER AWGN theo cách thứ hai (ma trận xác suất chuyển mức trên trục PAM-8 nhân
    số bit khác nhau giữa các mức) và so với công thức Cho & Yoon: phải trùng nhau.
    """
    from scipy.special import erfc
    bits_of_level = np.array([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in GRAY_CODE])
    hamming = np.sum(bits_of_level[:, None, :] != bits_of_level[None, :, :], axis=-1)
    levels = PAM8_LEVELS / NORM
    edges = np.concatenate(([-np.inf], (levels[:-1] + levels[1:]) / 2, [np.inf]))   # ngưỡng quyết định
    for snr in [5, 15, 25]:
        sigma = np.sqrt(10 ** (-snr / 10) / 2)                    # độ lệch chuẩn nhiễu trên 1 trục
        cdf = 0.5 * erfc(-(edges[None, :] - levels[:, None]) / (sigma * np.sqrt(2)))
        trans = np.diff(cdf, axis=1)                              # P(quyết định mức j | phát mức i)
        ber = np.sum(trans * hamming) / (8 * 3)
        assert np.isclose(ber, theory.ber_awgn(10 ** (snr / 10)), rtol=1e-9)


def test_rayleigh_ser_integral_matches_closed_form():
    """SER Rayleigh tính bằng tích phân phải khớp công thức đóng (Simon & Alouini)."""
    M, g = 64, 10 ** 2.0
    a = 1 - 1 / np.sqrt(M); bb = 1.5 * g / (M - 1); mu = np.sqrt(bb / (1 + bb))
    closed = 2 * a * (1 - mu) - a ** 2 * (1 - (4 / np.pi) * mu * np.arctan(1 / mu))
    assert abs(theory.ser_rayleigh(20) / closed - 1) < 1e-4


# ---------------------------------------------------------------------- #
# 6. Cả hệ thống
# ---------------------------------------------------------------------- #
def test_full_simulation_small_run():
    """Chạy nhỏ toàn hệ thống ở 20 dB: biết kênh bám lý thuyết, AWGN bám lý thuyết,
    LMMSE tốt hơn LS, ZF trùng LMMSE bỏ bias, không cân bằng thì gần như đoán mò."""
    from dataclasses import replace
    from simulation import run_snr_point
    c = replace(SimConfig(), min_bits=1_500_000, max_bits=1_500_000, min_bit_errors=0)
    r = run_snr_point(c, 20.0, np.random.default_rng(1))
    k = r["counters"]
    assert abs(k["perfect_lmmse"].ber / theory.ber_rayleigh(20) - 1) < 0.06
    assert abs(r["awgn"].ber / theory.ber_awgn(100) - 1) < 0.06
    assert k["lmmse_lmmse"].ber < k["ls_lmmse"].ber
    assert k["perfect_zf"].bit_errors == k["perfect_lmmse"].bit_errors
    assert k["no_eq"].ber > 0.4
