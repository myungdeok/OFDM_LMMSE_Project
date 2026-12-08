"""
generate_bits.py - SINH DỮ LIỆU NHỊ PHÂN NGẪU NHIÊN
=====================================================

Đây là "nguồn tin" của hệ thống: một chuỗi bit 0/1 ngẫu nhiên, mỗi bit có
xác suất 0 và 1 bằng nhau. Trong thực tế đây có thể là dữ liệu của một bức ảnh,
một file... Mô phỏng dùng bit ngẫu nhiên để kết quả không phụ thuộc nội dung.
"""

import numpy as np


def generate_bits(num_bits: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sinh `num_bits` bit ngẫu nhiên.

    Tham số
    -------
    num_bits : số bit cần sinh.
    rng      : bộ sinh số ngẫu nhiên dùng chung cho cả mô phỏng
               (truyền từ ngoài vào để cả chương trình chỉ có MỘT seed,
               chạy lại sẽ cho đúng kết quả cũ).

    Trả về
    ------
    Mảng 1 chiều kiểu int8 gồm các giá trị 0 hoặc 1.
    """
    return rng.integers(0, 2, size=num_bits, dtype=np.int8)
