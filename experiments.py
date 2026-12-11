"""
experiments.py - HAI THÍ NGHIỆM PHỤ GIÚP HIỂU SÂU HỆ THỐNG
============================================================

Thí nghiệm 1 - Độ dài CP và nhiễu giữa các ký hiệu (ISI)
--------------------------------------------------------
Kênh có L đường => "tiếng vọng" dài L - 1 mẫu. Lý thuyết nói CP phải dài ít nhất
L - 1 mẫu. Ta thử nhiều độ dài CP (kể cả CP = 0) với máy thu BIẾT KÊNH hoàn hảo:
  * CP >= L - 1: BER bám đường lý thuyết, giảm đều khi SNR tăng.
  * CP <  L - 1: tiếng vọng lấn vào dữ liệu, sau FFT không còn Y = H X nữa
    => BER "chững" lại ở một mức sàn, tăng SNR cũng không xuống được.

Thí nghiệm 2 - Kiểu kênh ảnh hưởng thế nào?
--------------------------------------------
So 3 kiểu kênh: 3 đường bằng nhau (mặc định), 8 đường giảm dần, kênh phẳng 1 đường.
  * Khi BIẾT KÊNH: BER của cả 3 gần như TRÙNG NHAU. Lý do: trên từng sóng mang con,
    H[k] vẫn là Gauss phức trung bình 0, công suất 1, tức vẫn là Rayleigh.
  * Khi phải ƯỚC LƯỢNG KÊNH: kênh càng nhiều đường thì H[k] thay đổi càng nhanh
    theo tần số, nội suy giữa các pilot càng khó => LS kém đi rõ rệt, còn LMMSE
    nhờ biết thống kê kênh nên chịu được tốt hơn.

  * Kênh phẳng: cả ký hiệu OFDM cùng fading một lúc, lỗi đến theo từng "chùm",
    nên với cùng số bit đường cong của kênh phẳng dao động nhiều hơn.

Hai thí nghiệm dùng số bit CỐ ĐỊNH mỗi điểm (exp_bits_per_point trong config)
để chạy nhanh; mục đích là thấy XU HƯỚNG, không cần độ chính xác cao như mô phỏng chính.
"""

from dataclasses import replace

from config import SimConfig
from simulation import RECEIVERS, run_simulation

# Lấy các bộ thu cần dùng từ danh sách chung (theo tên)
_BY_KEY = {r.key: r for r in RECEIVERS}


def _fixed_bits(cfg: SimConfig, **changes) -> SimConfig:
    """Tạo bản cấu hình mới: đổi vài tham số và chạy đúng exp_bits_per_point bit mỗi điểm."""
    n = cfg.exp_bits_per_point
    # min_bits = max_bits = n và min_bit_errors = 0  =>  luôn dừng đúng ở n bit
    return replace(cfg, min_bits=n, max_bits=n, min_bit_errors=0, **changes)


def cp_experiment(cfg: SimConfig, verbose: bool = False) -> dict:
    """Thí nghiệm 1: trả về {độ dài CP: danh sách kết quả theo SNR}."""
    receivers = [_BY_KEY["perfect_lmmse"]]          # chỉ cần máy thu biết kênh
    out = {}
    for i, cp in enumerate(cfg.cp_values):
        # Mỗi độ dài CP dùng seed khác nhau một chút để các lần chạy độc lập
        c = _fixed_bits(cfg, cp_len=cp, seed=cfg.seed + 100 + i)
        # allow_isi=True: cố tình cho phép CP ngắn hơn L - 1
        out[cp] = run_simulation(c, receivers, snr_list=cfg.exp_snr_db, verbose=verbose, allow_isi=True)
    return out


# Ba kiểu kênh được so sánh: (nhãn hiển thị, kiểu PDP, số đường)
PROFILES = [
    ("Kênh 3 đường, công suất bằng nhau (mặc định)", "equal", 3),
    ("Kênh 8 đường, công suất giảm dần", "exp", 8),
    ("Kênh phẳng 1 đường", "flat", 1),
]


def channel_profile_experiment(cfg: SimConfig, verbose: bool = False) -> dict:
    """Thí nghiệm 2: trả về {nhãn kênh: danh sách kết quả theo SNR}."""
    receivers = [_BY_KEY[k] for k in ("perfect_lmmse", "ls_lmmse", "lmmse_lmmse")]
    out = {}
    for i, (label, profile, taps) in enumerate(PROFILES):
        c = _fixed_bits(cfg, channel_profile=profile, num_taps=taps, seed=cfg.seed + 200 + i)
        out[label] = run_simulation(c, receivers, snr_list=cfg.exp_snr_db, verbose=verbose)
    return out
