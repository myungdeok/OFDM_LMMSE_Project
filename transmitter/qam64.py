"""
qam64.py - ĐIỀU CHẾ VÀ GIẢI ĐIỀU CHẾ 64-QAM (MÃ GRAY)
=======================================================

Ý tưởng
-------
64-QAM = hai trục độc lập, mỗi trục là một PAM-8 (8 mức biên độ):
    * 3 bit đầu  -> chọn mức trên trục I (phần thực)
    * 3 bit sau  -> chọn mức trên trục Q (phần ảo)
Các mức của PAM-8 là  -7, -5, -3, -1, +1, +3, +5, +7.

Mã Gray
-------
Hai mức nằm cạnh nhau chỉ khác nhau đúng 1 bit. Khi nhiễu đẩy điểm thu sang ô
bên cạnh (lỗi hay gặp nhất) thì chỉ sai 1 bit thay vì nhiều bit.

    mức :   -7    -5    -3    -1    +1    +3    +5    +7
    bit :  000   001   011   010   110   111   101   100

Chuẩn hóa năng lượng
--------------------
Năng lượng trung bình của chòm sao chưa chuẩn hóa:
    E[I^2] = (1 + 9 + 25 + 49) / 4 = 21 ,  E[Q^2] = 21  =>  E[|s|^2] = 42
Chia mọi điểm cho sqrt(42)  =>  Es = E[|s|^2] = 1 (quy ước chung của project).
"""

import numpy as np

# Mức PAM-8 theo thứ tự từ trái sang phải trên trục.
PAM8_LEVELS = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)

# GRAY_CODE[i] = giá trị 3 bit (0..7) ứng với mức thứ i trong PAM8_LEVELS.
# Ví dụ mức -3 (vị trí i = 2) có mã 011 = 3.
GRAY_CODE = np.array([0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100])

# Bảng ngược: từ giá trị 3 bit -> vị trí mức. LEVEL_OF_CODE[GRAY_CODE[i]] = i.
LEVEL_OF_CODE = np.argsort(GRAY_CODE)

NORM = np.sqrt(42.0)   # Hệ số chuẩn hóa để Es = 1
BITS_PER_SYMBOL = 6


def _bits_to_int(bits3: np.ndarray) -> np.ndarray:
    """Ghép 3 bit (b0 b1 b2) thành số nguyên 0..7, b0 là bit có trọng số cao nhất."""
    return 4 * bits3[:, 0] + 2 * bits3[:, 1] + bits3[:, 2]


def _int_to_bits(values: np.ndarray) -> np.ndarray:
    """Tách số nguyên 0..7 thành 3 bit, trả về mảng (số phần tử, 3)."""
    return np.stack([(values >> 2) & 1, (values >> 1) & 1, values & 1], axis=1).astype(np.int8)


def modulate_64qam(bits: np.ndarray) -> np.ndarray:
    """
    Điều chế: chuỗi bit -> chuỗi ký hiệu phức 64-QAM (đã chuẩn hóa Es = 1).

    bits: mảng 0/1, độ dài phải chia hết cho 6.
    Trả về: mảng số phức, mỗi phần tử ứng với 6 bit.
    """
    bits = np.asarray(bits).reshape(-1)
    if bits.size % BITS_PER_SYMBOL != 0:
        raise ValueError("Số bit phải chia hết cho 6 với 64-QAM.")

    groups = bits.reshape(-1, BITS_PER_SYMBOL)
    i_code = _bits_to_int(groups[:, :3])   # 3 bit đầu -> trục I
    q_code = _bits_to_int(groups[:, 3:])   # 3 bit sau -> trục Q

    i_level = PAM8_LEVELS[LEVEL_OF_CODE[i_code]]
    q_level = PAM8_LEVELS[LEVEL_OF_CODE[q_code]]
    return (i_level + 1j * q_level) / NORM


def detect_64qam(symbols: np.ndarray):
    """
    Quyết định cứng (hard decision): với mỗi điểm thu, tìm điểm chòm sao GẦN NHẤT.

    Vì lưới 64-QAM là vuông và hai trục độc lập, ta chỉ cần làm tròn riêng
    phần thực và phần ảo về mức PAM-8 gần nhất:
        vị trí = làm tròn((giá trị + 7) / 2), rồi kẹp vào khoảng 0..7.

    Trả về (i_pos, q_pos): vị trí mức (0..7) trên trục I và trục Q.
    """
    scaled = np.asarray(symbols).reshape(-1) * NORM          # bỏ chuẩn hóa
    i_pos = np.clip(np.rint((scaled.real + 7) / 2), 0, 7).astype(int)
    q_pos = np.clip(np.rint((scaled.imag + 7) / 2), 0, 7).astype(int)
    return i_pos, q_pos


def demodulate_64qam(symbols: np.ndarray) -> np.ndarray:
    """
    Giải điều chế: ký hiệu phức (sau cân bằng) -> chuỗi bit.

    Bước 1: quyết định cứng ra vị trí mức trên trục I và Q.
    Bước 2: tra mã Gray của từng vị trí để lấy lại 3 + 3 bit.
    """
    i_pos, q_pos = detect_64qam(symbols)
    bits_i = _int_to_bits(GRAY_CODE[i_pos])
    bits_q = _int_to_bits(GRAY_CODE[q_pos])
    return np.hstack([bits_i, bits_q]).reshape(-1)


def symbol_index(symbols: np.ndarray) -> np.ndarray:
    """
    Đánh số mỗi điểm chòm sao từ 0 đến 63 (= 8 * vị trí I + vị trí Q).
    Dùng để đếm lỗi ký hiệu (SER): hai ký hiệu khác chỉ số là một ký hiệu lỗi.
    """
    i_pos, q_pos = detect_64qam(symbols)
    return 8 * i_pos + q_pos
