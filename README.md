# OFDM_LMMSE_Project

Mô phỏng hệ thống **OFDM** dùng **bộ lọc LMMSE** trên **kênh Rayleigh nhiều đường**, điều chế **64-QAM**, đánh giá chất lượng bằng **BER/SER** theo SNR. Hệ thống là SISO (1 anten phát, 1 anten thu).

## Cài đặt và chạy

```bash
pip install -r requirements.txt
python main.py            # chạy đầy đủ (khoảng 10 giây)
python main.py --quick    # chạy nhanh để thử
python -m pytest -q       # kiểm tra từng khối (14 test)
```

Kết quả (số liệu CSV và hình) được lưu trong thư mục `results/`.

## Cấu trúc thư mục

```
OFDM_LMMSE_Project/
├── main.py                       # File chạy chính: chạy mô phỏng, in bảng, lưu CSV, vẽ hình
├── config.py                     # TẤT CẢ tham số ở một chỗ (N, CP, pilot, kênh, dải SNR, số bit...)
├── simulation.py                 # Ghép các khối thành hệ thống + vòng lặp Monte Carlo
│
├── transmitter/                  # MÁY PHÁT
│   ├── generate_bits.py          #   Sinh bit ngẫu nhiên
│   ├── qam64.py                  #   Điều chế / giải điều chế 64-QAM (mã Gray, Es = 1)
│   └── ofdm_transmitter.py       #   Đặt dữ liệu + pilot lên sóng mang con, IFFT, thêm CP
│
├── channel/                      # KÊNH TRUYỀN
│   ├── rayleigh.py               #   Kênh Rayleigh đa đường (nhiều tap, có ISI thật)
│   └── awgn.py                   #   Nhiễu Gauss trắng cộng theo SNR
│
├── receiver/                     # MÁY THU
│   ├── ofdm_receiver.py          #   Bỏ CP, FFT, tách pilot và dữ liệu
│   ├── channel_estimation.py     #   Ước lượng kênh từ pilot: LS và LMMSE
│   └── lmmse.py                  #   Bộ cân bằng: ZF và LMMSE
│
├── evaluation/                   # ĐÁNH GIÁ
│   ├── ber_ser.py                #   Đếm lỗi, tính BER / SER / MSE
│   ├── theory.py                 #   Công thức lý thuyết để kiểm chứng
│   └── plot_results.py           #   Lưu CSV và vẽ đồ thị
│
├── tests/test_system.py          # Kiểm tra từng khối
├── results/                      # Kết quả sinh ra khi chạy main.py
└── report/                       # Báo cáo của nhóm
```

Mỗi file đều có phần chú thích ở đầu, giải thích khối đó làm gì và tại sao.

## Luồng tín hiệu

```
MÁY PHÁT  bit → 64-QAM → đặt lên 64 sóng mang con (48 dữ liệu + 16 pilot) → IFFT → thêm CP
KÊNH      chập với kênh Rayleigh 3 tap → cộng nhiễu AWGN
MÁY THU   bỏ CP → FFT → ước lượng kênh từ pilot (LS / LMMSE) → cân bằng (ZF / LMMSE) → giải điều chế
ĐÁNH GIÁ  so với bit đã phát → BER, SER
```

## Tham số mặc định (sửa trong `config.py`)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Số sóng mang con N | 64 | giống Wi-Fi 802.11a |
| Độ dài CP | 16 mẫu | lớn hơn L − 1 = 2, nên không có ISI |
| Pilot | 1 pilot mỗi 4 sóng mang con | 16 pilot + 48 sóng mang dữ liệu |
| Kênh | 3 tap, công suất bằng nhau | h = [h0, h1, h2], tổng công suất = 1 |
| Mô hình thời gian | block fading | kênh cố định trong 1 ký hiệu OFDM, đổi ngẫu nhiên giữa các ký hiệu |
| Dải SNR | 0 đến 40 dB, bước 2 dB | |
| Monte Carlo | dừng khi đủ 2000 bit lỗi và ít nhất 2 triệu bit (tối đa 20 triệu) | |

**Quy ước SNR:** Es = 1, IFFT/FFT unitary, tổng công suất kênh = 1, nên SNR = Es/N0 là SNR trung bình trên mỗi sóng mang con.

## Các bộ thu được so sánh

| Tên trong code | Ước lượng kênh | Cân bằng | Mục đích |
|---|---|---|---|
| `perfect_lmmse` | biết kênh hoàn hảo | LMMSE | giới hạn tốt nhất, phải khớp lý thuyết |
| `ls_lmmse` | LS từ pilot | LMMSE | máy thu thực tế, cách đơn giản |
| `lmmse_lmmse` | LMMSE từ pilot | LMMSE | máy thu thực tế, cách của đề tài |
| `perfect_zf` | biết kênh hoàn hảo | ZF | so sánh bộ cân bằng ZF và LMMSE |
| `perfect_lmmse_biased` | biết kênh hoàn hảo | LMMSE không bỏ bias | minh họa lỗi hay gặp |

## Kết quả và cách đọc

| Hình | Nội dung chính |
|---|---|
| `BER_vs_SNR.png`, `SER_vs_SNR.png` | Đường "biết kênh" trùng với lý thuyết, tức mô phỏng đúng. Ước lượng **LMMSE** gần sát đường biết kênh (kém chưa tới 1 dB). Ước lượng **LS** kém hơn rõ và bị **chững lại ở SNR cao** (BER ≈ 5×10⁻³ tại 40 dB), do nhiễu ở pilot và do nội suy tuyến tính không khớp hình dạng thật của kênh. |
| `MSE_vs_SNR.png` | Sai số ước lượng kênh: LMMSE nhỏ hơn LS khoảng 4 lần ở SNR thấp, và LS không giảm tiếp ở SNR cao. |
| `ZF_vs_LMMSE.png` | **BER của ZF và LMMSE trùng nhau** (xem giải thích bên dưới), nhưng **MSE của LMMSE luôn nhỏ hơn ZF**. |
| `constellation.png` | Chòm sao trước cân bằng (bị co, xoay, lẫn lộn) và sau cân bằng (về lại lưới 8×8). |

### Điểm quan trọng: ZF và LMMSE cho cùng BER khi cân bằng từng sóng mang con

Bộ cân bằng LMMSE trên một sóng mang con là `G = H* / (|H|² + N0)`. Đầu ra của nó bị co lại một hệ số `α = |H|² / (|H|² + N0) < 1`.

- 64-QAM mang thông tin cả ở biên độ, nên phải **chia cho α (bỏ bias)** trước khi giải điều chế. Nếu không, các điểm ở rìa dễ bị đoán nhầm vào trong. Trong mô phỏng này, mức thiệt hại đo được nhỏ (BER tăng vài phần trăm), nhưng về nguyên tắc vẫn là sai.
- Nhưng LMMSE sau khi bỏ bias chính bằng `1/H`, tức **đúng bằng ZF**. Vì vậy hai bộ cân bằng cho cùng quyết định và cùng BER/SER.

Ưu điểm của LMMSE thể hiện ở hai chỗ:

1. **MSE nhỏ hơn.** ZF khuếch đại nhiễu rất mạnh ở các sóng mang con bị fading sâu. Đường MSE của ZF lởm chởm vì trên kênh Rayleigh, trung bình của 1/|H|² về lý thuyết là vô cùng.
2. **Ước lượng kênh LMMSE.** Bộ ước lượng dùng tương quan giữa các sóng mang con để lọc nhiễu ở pilot, nên **BER thực sự giảm** so với LS. Đây là chỗ "bộ lọc LMMSE" của đề tài tạo ra khác biệt.

## Giả thiết và giới hạn

- Đồng bộ thời gian và tần số lý tưởng.
- Kênh không đổi trong một ký hiệu OFDM (fading chậm), nên không có ICI.
- Bộ ước lượng LMMSE biết trước profile công suất trễ (PDP) của kênh và N0.
- Không có mã hóa kênh; giải điều chế dùng quyết định cứng.

## Những điểm khác so với bản code mẫu trước

1. **Bộ cân bằng LMMSE có bias đưa thẳng vào giải điều chế 64-QAM** (`main.py` cũ; file `LMMSE.py` cũ thì có cả hai bản có bias và bỏ bias). Bản mới luôn bỏ bias trước khi quyết định.
2. **Không có ước lượng kênh.** Bản cũ đưa kênh thật `H_freq` thẳng cho bộ cân bằng, nên LMMSE (bỏ bias) không khác gì ZF. Bản mới thêm pilot và hai bộ ước lượng LS, LMMSE.
3. **Kênh không mô phỏng ISI giữa các ký hiệu OFDM.** Bản cũ chập từng ký hiệu riêng rồi cắt bỏ phần đuôi, nên phần "tiếng vọng" của ký hiệu trước không bao giờ đè sang ký hiệu sau. (CP vẫn có tác dụng tạo chập vòng, nhưng không thể hiện được vai trò chống ISI.) Bản mới cho phần đuôi tràn sang ký hiệu sau như thực tế, và có test kiểm tra: có CP đủ dài thì Y = H·X chính xác, không có CP thì không.
4. **Hai bản code mâu thuẫn nhau.** File `LMMSE.py` cũ dùng kênh 8 tap, FFT không chuẩn hóa, cách tính nhiễu khác hẳn các module còn lại. Bản mới chỉ có một luồng duy nhất, mọi tham số nằm trong `config.py`.
5. **`main.py` cũ chưa tính BER/SER, chưa vẽ đồ thị, chưa có thư mục `evaluation/`.** Phần tính BER/SER và vẽ hình chỉ nằm trong file `LMMSE.py` riêng, với tham số khác. Bản mới làm đủ trong một luồng: BER, SER, MSE, lý thuyết đối chiếu, CSV và hình.
6. **Luồng `main.py` cũ không tái lập được kết quả:** `generate_bits`, `add_awgn`, `apply_rayleigh_channel` mỗi hàm tự tạo bộ sinh số ngẫu nhiên riêng, không có seed (chỉ `LMMSE.py` đặt seed 42). Bản mới dùng một bộ sinh số ngẫu nhiên duy nhất với seed cố định, nên chạy lại ra đúng kết quả cũ.
7. **`transmitter/qam64.py` cũ điều chế và giải điều chế bằng vòng lặp Python qua từng ký hiệu,** chạy chậm khi số bit lớn. Bản mới tính theo vector, cả bài chạy khoảng 10 giây.
