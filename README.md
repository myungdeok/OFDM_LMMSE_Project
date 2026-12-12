# OFDM_LMMSE_Project

Mô phỏng hệ thống **OFDM** dùng **bộ lọc LMMSE** trên **kênh Rayleigh nhiều đường**, điều chế **64-QAM**, đánh giá chất lượng bằng **BER/SER** theo SNR. Hệ thống là SISO (1 anten phát, 1 anten thu).

Bản này gộp hai bản code của nhóm (xem mục cuối). Mọi file đều có chú thích tiếng Việt chi tiết: đầu file giải thích khối đó làm gì và tại sao, từng đoạn code nhỏ có comment ngay phía trên. Riêng chữ trên các hình kết quả (tiêu đề, trục, chú giải) viết bằng tiếng Anh để đưa thẳng vào báo cáo.

## Cài đặt và chạy

```bash
pip install -r requirements.txt
python main.py                   # chạy đầy đủ: mô phỏng chính + 2 thí nghiệm phụ (khoảng 10 giây)
python main.py --quick           # chạy nhanh để thử
python main.py --no-experiments  # chỉ chạy mô phỏng chính
python -m pytest -q              # kiểm tra từng khối (20 test)
```

Cần Python 3.9 trở lên. Kết quả (số liệu CSV và hình) được lưu trong thư mục `results/`.

## Cấu trúc thư mục

```
OFDM_LMMSE_Project/
├── main.py                       # File chạy chính: mô phỏng, in bảng, lưu CSV, vẽ hình
├── config.py                     # TẤT CẢ tham số ở một chỗ (N, CP, pilot, kiểu kênh, dải SNR, số bit...)
├── simulation.py                 # Ghép các khối thành hệ thống + vòng lặp Monte Carlo
├── experiments.py                # 2 thí nghiệm phụ: độ dài CP, kiểu kênh
│
├── transmitter/                  # MÁY PHÁT
│   ├── generate_bits.py          #   Sinh bit ngẫu nhiên
│   ├── qam64.py                  #   Điều chế / giải điều chế 64-QAM (mã Gray, Es = 1)
│   └── ofdm_transmitter.py       #   Đặt dữ liệu + pilot lên sóng mang con, IFFT, thêm CP
│
├── channel/                      # KÊNH TRUYỀN
│   ├── rayleigh.py               #   Kênh Rayleigh đa đường (3 kiểu PDP, có ISI thật giữa các ký hiệu)
│   └── awgn.py                   #   Nhiễu Gauss trắng cộng theo SNR
│
├── receiver/                     # MÁY THU
│   ├── ofdm_receiver.py          #   Bỏ CP, FFT, tách pilot và dữ liệu
│   ├── channel_estimation.py     #   Ước lượng kênh từ pilot: LS và LMMSE, kèm sai số lý thuyết
│   └── lmmse.py                  #   Bộ cân bằng: không cân bằng, ZF, LMMSE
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

Nên đọc theo thứ tự: `config.py` → `simulation.py` → từng thư mục theo đường tín hiệu.

## Luồng tín hiệu

```
MÁY PHÁT  bit → 64-QAM → đặt lên 64 sóng mang con (48 dữ liệu + 16 pilot) → IFFT → thêm CP
KÊNH      chập với kênh Rayleigh đa đường → cộng nhiễu AWGN
MÁY THU   bỏ CP → FFT → ước lượng kênh từ pilot (LS / LMMSE) → cân bằng (ZF / LMMSE) → giải điều chế
ĐÁNH GIÁ  so với bit đã phát → BER, SER, MSE
```

## Tham số mặc định (sửa trong `config.py`)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Số sóng mang con N | 64 | giống Wi-Fi 802.11a |
| Độ dài CP | 16 mẫu | lớn hơn L − 1 = 2, nên không có ISI |
| Pilot | 1 pilot mỗi 4 sóng mang con | 16 pilot + 48 sóng mang dữ liệu, pilot truyền thật qua kênh |
| Kênh | 3 đường, công suất bằng nhau | đổi được sang `"exp"` (nhiều đường giảm dần) hoặc `"flat"` (1 đường) |
| Mô hình thời gian | block fading | kênh cố định trong 1 ký hiệu OFDM, đổi ngẫu nhiên giữa các ký hiệu |
| Dải SNR | 0 đến 40 dB, bước 2 dB | |
| Monte Carlo | dừng khi đủ 2000 bit lỗi và ít nhất 2 triệu bit (tối đa 20 triệu) | |

**Quy ước SNR:** Es = 1, IFFT/FFT unitary, tổng công suất kênh = 1, nên SNR = Es/N0 là SNR trung bình trên mỗi sóng mang con.

## Các bộ thu được so sánh

Tất cả dùng chung một tín hiệu thu ở mỗi lượt (cùng bit, cùng kênh, cùng nhiễu), nên so sánh là công bằng.

| Tên trong code | Biết kênh bằng cách nào | Cân bằng | Mục đích |
|---|---|---|---|
| `perfect_lmmse` | biết kênh hoàn hảo | LMMSE | giới hạn tốt nhất, phải khớp lý thuyết |
| `ls_lmmse` | ước lượng LS từ pilot | LMMSE | máy thu thực tế, cách đơn giản |
| `lmmse_lmmse` | ước lượng LMMSE từ pilot | LMMSE | máy thu thực tế, cách của đề tài |
| `perfect_zf` | biết kênh hoàn hảo | ZF | so sánh bộ cân bằng ZF và LMMSE |
| `perfect_lmmse_biased` | biết kênh hoàn hảo | LMMSE không bỏ bias | thấy tác hại của bias |
| `no_eq` | không dùng | không cân bằng | mốc so sánh: thấy cân bằng là bắt buộc |
| (cột `awgn_sim`) | không có fading | không cần | cùng dữ liệu và nhiễu nhưng không fading, để thấy fading làm hại bao nhiêu |

## Kết quả trong `results/`

| File | Nội dung |
|---|---|
| `BER_vs_SNR.png`, `SER_vs_SNR.png` | lý thuyết Rayleigh và AWGN, 3 cách biết kênh, kênh AWGN tham chiếu |
| `ZF_vs_LMMSE.png` | BER của các bộ cân bằng; MSE của ZF và LMMSE kèm đường lý thuyết |
| `MSE_vs_SNR.png` | sai số ước lượng kênh LS và LMMSE: điểm mô phỏng, đường lý thuyết |
| `channel_estimate_example.png` | \|H[k]\| thật so với ước lượng LS và LMMSE trên 1 ký hiệu có fading sâu |
| `constellation.png` | chòm sao trước và sau cân bằng ở 25 dB |
| `CP_experiment.png` | BER với CP = 0, 1, 2, 16 mẫu |
| `channel_profiles.png` | BER với 3 kiểu kênh: 3 đường, 8 đường giảm dần, phẳng |
| `*.csv` | toàn bộ số liệu của các hình trên |

## Kết quả chính (lần chạy mặc định)

1. **Mô phỏng khớp lý thuyết.** Khi biết kênh, BER lệch tối đa 3,9% so với lý thuyết. Kênh AWGN tham chiếu khớp lý thuyết AWGN (lệch dưới 4% ở mọi mức có BER trên 10⁻³). Sai số ước lượng kênh của LS và LMMSE khớp công thức lý thuyết trong khoảng 1%. MSE của bộ cân bằng LMMSE khớp công thức đóng trong khoảng 2%.
2. **Ước lượng kênh quyết định BER.** Ở BER = 10⁻²:
   - ước lượng LMMSE chỉ kém trường hợp biết kênh 0,63 dB;
   - LS kém 4,6 dB, và chững lại quanh 5,5·10⁻³ ở 40 dB, vì nội suy đường thẳng không khớp hình dạng thật của kênh.
3. **ZF và LMMSE (đã bỏ bias) cho BER giống hệt nhau**, vì bỏ bias xong thì hệ số LMMSE đúng bằng 1/H. Ưu điểm của bộ cân bằng LMMSE nằm ở MSE nhỏ hơn. Nếu không bỏ bias, BER tăng thêm 1,6–3,6%. Không cân bằng thì BER đứng quanh 0,45.
4. **CP phải dài hơn tiếng vọng của kênh.** Với kênh 3 đường (cần CP ≥ 2):
   - CP = 0 làm BER chững quanh 8,5·10⁻²;
   - CP = 1 làm BER chững quanh 3,8·10⁻²;
   - CP = 2 và CP = 16 đều bám lý thuyết.
5. **Kiểu kênh không đổi BER khi biết kênh, nhưng đổi rất nhiều khi phải ước lượng.**
   - Với kênh 8 đường giảm dần, LS chững quanh 7·10⁻² do nội suy không theo kịp, trong khi LMMSE vẫn bám sát.
   - Với kênh phẳng, LS chỉ còn bị nhiễu ảnh hưởng nên không chững lại.

## Giả thiết và giới hạn

- Máy thu LMMSE biết PDP của kênh và N0.
- Không có mã hóa kênh, nên BER trên kênh Rayleigh còn cao. Đây là hướng mở rộng tự nhiên.
- Chưa mô phỏng lệch tần số, lệch thời gian hay hiệu ứng Doppler trong một ký hiệu.

## Bản này gộp từ đâu

| Từ bản của Đức | Từ bản của Ninh | Thêm mới khi gộp |
|---|---|---|
| Pilot răng lược truyền thật qua kênh và nhiễu | Bộ thu "không cân bằng" làm mốc | Công thức sai số ước lượng kênh trên từng sóng mang con, dùng cho cả LS và LMMSE |
| Kênh 3 đường đúng đề cương, ISI giữa các ký hiệu (overlap-add) | Kênh AWGN tham chiếu dùng chung nhiễu | Hình ví dụ ước lượng kênh trên 1 ký hiệu |
| Ước lượng LS và LMMSE, kèm điều kiện dừng 2000 lỗi | LMMSE có tính sai số ước lượng kênh | Thí nghiệm kiểu kênh với cả ước lượng LS và LMMSE |
| Cấu trúc thư mục, README, các test độc lập | Công thức MSE đóng của LMMSE, thí nghiệm độ dài CP, kênh nhiều đường giảm dần | Test chéo công thức BER bằng ma trận xác suất chuyển mức |
