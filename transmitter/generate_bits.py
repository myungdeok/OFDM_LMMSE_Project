"""
generate_bits.py - SINH BIT DỮ LIỆU NGẪU NHIÊN
================================================

Trong mô phỏng ta không cần dữ liệu thật (ảnh, văn bản...). Chỉ cần một dãy bit
0/1 ngẫu nhiên, mỗi bit có xác suất 0 và 1 bằng nhau (như tung đồng xu). Đây là
trường hợp "khó nhất" cho máy thu vì dữ liệu không có quy luật gì để đoán.
"""

import numpy as np


def generate_bits(num_bits: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sinh `num_bits` bit ngẫu nhiên.

    rng: bộ sinh số ngẫu nhiên dùng chung cho cả mô phỏng. Dùng chung một bộ
         (thay vì mỗi hàm tự tạo) để chạy lại với cùng seed ra đúng kết quả cũ.

    Trả về: mảng số nguyên 0/1, kiểu int8 cho nhẹ bộ nhớ.
    """
    # integers(0, 2) cho ra 0 hoặc 1 với xác suất 1/2 mỗi giá trị
    return rng.integers(0, 2, size=num_bits, dtype=np.int8)
