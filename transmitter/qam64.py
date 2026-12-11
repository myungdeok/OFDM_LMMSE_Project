"""
qam64.py - ĐIỀU CHẾ VÀ GIẢI ĐIỀU CHẾ 64-QAM (MÃ GRAY)
=======================================================

Ý tưởng
-------
64-QAM = hai trục độc lập, mỗi trục là một PAM-8 (8 mức biên độ):
    * 3 bit đầu  -> chọn mức trên trục I (phần thực)
    * 3 bit sau  -> chọn mức trên trục Q (phần ảo)
Các mức của PAM-8 là  -7, -5, -3, -1, +1, +3, +5, +7  => 8 x 8 = 64 điểm.

Mã Gray
-------
Hai mức nằm cạnh nhau chỉ khác nhau đúng 1 bit. Khi nhiễu đẩy điểm thu sang ô
bên cạnh (lỗi hay gặp nhất) thì chỉ sai 1 bit thay vì nhiều bit.

    mức :   -7    -5    -3    -1    +1    +3    +5    +7
    bit :  000   001   011   010   110   111   101   100

Chuẩn hóa năng lượng
--------------------
Năng lượng trung bình của chòm sao CHƯA chuẩn hóa:
    E[I^2] = (1 + 9 + 25 + 49) / 4 = 21,   E[Q^2] = 21   =>   E[|s|^2] = 42
Chia mọi điểm cho sqrt(42)  =>  Es = E[|s|^2] = 1 (quy ước chung của project).
"""

import numpy as np

# Các mức PAM-8 theo thứ tự từ trái sang phải trên một trục
PAM8_LEVELS = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)

# GRAY_CODE[i] = giá trị 3 bit (viết dạng số 0..7) gán cho mức thứ i ở trên.
# Ví dụ: mức -3 nằm ở vị trí i = 2, được gán mã 011 (= số 3).
GRAY_CODE = np.array([0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100])

# Bảng tra ngược: từ giá trị 3 bit -> vị trí mức.  LEVEL_OF_CODE[GRAY_CODE[i]] = i.
# argsort cho đúng bảng ngược này vì GRAY_CODE là một hoán vị của 0..7.
LEVEL_OF_CODE = np.argsort(GRAY_CODE)

NORM = np.sqrt(42.0)     # Hệ số chuẩn hóa để Es = 1
BITS_PER_SYMBOL = 6      # 64 = 2^6


def _bits_to_int(bits3: np.ndarray) -> np.ndarray:
    """Ghép từng nhóm 3 bit (b0 b1 b2) thành số nguyên 0..7; b0 là bit nặng nhất."""
    return 4 * bits3[:, 0] + 2 * bits3[:, 1] + bits3[:, 2]


def _int_to_bits(values: np.ndarray) -> np.ndarray:
    """Tách mỗi số nguyên 0..7 thành 3 bit. Trả về mảng (số phần tử, 3)."""
    # >> 2 lấy bit nặng nhất, >> 1 lấy bit giữa, & 1 lấy bit nhẹ nhất
    return np.stack([(values >> 2) & 1, (values >> 1) & 1, values & 1], axis=1).astype(np.int8)


def modulate_64qam(bits: np.ndarray) -> np.ndarray:
    """
    ĐIỀU CHẾ: chuỗi bit -> chuỗi ký hiệu phức 64-QAM (đã chuẩn hóa Es = 1).

    bits: mảng 0/1, độ dài phải chia hết cho 6.
    Trả về: mảng số phức, mỗi phần tử ứng với 6 bit liên tiếp.
    """
    # Duỗi về mảng 1 chiều và kiểm tra số bit hợp lệ
    bits = np.asarray(bits).reshape(-1)
    if bits.size % BITS_PER_SYMBOL != 0:
        raise ValueError("Số bit phải chia hết cho 6 với 64-QAM.")

    # Chia thành từng nhóm 6 bit: mỗi hàng là một ký hiệu
    groups = bits.reshape(-1, BITS_PER_SYMBOL)

    # 3 bit đầu -> mã trục I, 3 bit sau -> mã trục Q (mỗi mã là số 0..7)
    i_code = _bits_to_int(groups[:, :3])
    q_code = _bits_to_int(groups[:, 3:])

    # Tra bảng Gray: mã -> vị trí mức -> giá trị mức (-7..+7)
    i_level = PAM8_LEVELS[LEVEL_OF_CODE[i_code]]
    q_level = PAM8_LEVELS[LEVEL_OF_CODE[q_code]]

    # Ghép thành số phức I + jQ rồi chuẩn hóa để Es = 1
    return (i_level + 1j * q_level) / NORM


def detect_64qam(symbols: np.ndarray):
    """
    QUYẾT ĐỊNH CỨNG: với mỗi điểm thu được, tìm điểm chòm sao GẦN NHẤT.

    Vì lưới 64-QAM là lưới vuông và hai trục độc lập, ta chỉ cần làm tròn RIÊNG
    phần thực và phần ảo về mức PAM-8 gần nhất. Công thức đổi mức -> vị trí:
        vị trí = (mức + 7) / 2       (-7 -> 0, -5 -> 1, ..., +7 -> 7)
    Làm tròn kết quả rồi kẹp vào 0..7 (điểm nằm ngoài rìa thì lấy mức rìa).

    Trả về (i_pos, q_pos): vị trí mức (số nguyên 0..7) trên trục I và trục Q.
    """
    # Bỏ chuẩn hóa để quay về thang -7..+7
    scaled = np.asarray(symbols).reshape(-1) * NORM
    # Làm tròn về vị trí gần nhất và kẹp vào khoảng hợp lệ
    i_pos = np.clip(np.rint((scaled.real + 7) / 2), 0, 7).astype(int)
    q_pos = np.clip(np.rint((scaled.imag + 7) / 2), 0, 7).astype(int)
    return i_pos, q_pos


def demodulate_64qam(symbols: np.ndarray) -> np.ndarray:
    """
    GIẢI ĐIỀU CHẾ: ký hiệu phức (sau cân bằng) -> chuỗi bit.

    Bước 1: quyết định cứng ra vị trí mức trên trục I và trục Q.
    Bước 2: tra mã Gray của từng vị trí để lấy lại 3 bit + 3 bit.
    """
    i_pos, q_pos = detect_64qam(symbols)
    bits_i = _int_to_bits(GRAY_CODE[i_pos])     # 3 bit của trục I
    bits_q = _int_to_bits(GRAY_CODE[q_pos])     # 3 bit của trục Q
    # Ghép 3 bit I trước, 3 bit Q sau (đúng thứ tự lúc điều chế) rồi duỗi thẳng
    return np.hstack([bits_i, bits_q]).reshape(-1)


def symbol_index(symbols: np.ndarray) -> np.ndarray:
    """
    Đánh số mỗi điểm chòm sao từ 0 đến 63 (= 8 * vị trí I + vị trí Q).

    Dùng để đếm lỗi KÝ HIỆU (SER): ký hiệu thu có số khác ký hiệu phát là 1 lỗi,
    dù chỉ sai 1 trong 6 bit.
    """
    i_pos, q_pos = detect_64qam(symbols)
    return 8 * i_pos + q_pos
