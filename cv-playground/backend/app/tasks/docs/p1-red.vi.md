# Tách màu đỏ (`p1-red`)

Ngưỡng hóa theo dải màu trong không gian HSV: ảnh được chuyển từ BGR sang HSV, `cv2.inRange` tạo mask nhị phân gồm các pixel nằm trong khoảng H/S/V đã chọn, rồi `cv2.bitwise_and` tô đen phần còn lại. Đây là cách chuẩn để tách vật thể theo màu.

## Vị trí trong pipeline

```mermaid
flowchart LR
    A["BGR"] --> B["cvtColor sang HSV"]
    B --> C["inRange<br/>(biên H/S/V)"]
    C --> D["bitwise_and<br/>(chỉ giữ màu đỏ)"]
```

## Lý thuyết: vì sao dùng HSV, và vì sao hue vòng qua 0

RGB (và BGR của OpenCV) trộn độ sáng vào cả 3 kênh, nên "màu đỏ" khó biểu diễn bằng 3 biên độc lập. HSV tách màu thành **Hue** (tông màu, trên vòng màu), **Saturation** (độ đậm nhạt) và **Value** (độ sáng). Một họ màu như "đỏ" trở thành một khối đơn giản trong không gian H/S/V, chủ yếu quyết định bởi H.

OpenCV lưu hue trong `0..179` (nửa độ của vòng 360 độ, để vừa `uint8`). Màu đỏ nằm ở **hai đầu của vòng**: hue gần 0 và hue gần 179 đều là đỏ. Đó là lý do mặc định là `H min = 165`, `H max = 15`: một khoảng vòng qua 179. Code tách nó thành `inRange(165..179)` OR `inRange(0..15)` rồi hợp hai mask.

Saturation và Value đóng vai trò cổng lọc: `S min` loại pixel xám/trắng (saturation thấp nghĩa là "không có màu"), `V min` loại pixel quá tối để hue còn ý nghĩa.

## Tech stack: OpenCV

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
out = cv2.bitwise_and(img, img, mask=mask)
```

- `COLOR_BGR2HSV`: biến đổi từng pixel, các kênh đầu ra là `H trong 0..179`, `S trong 0..255`, `V trong 0..255`, đều `uint8`.
- `cv2.inRange(hsv, lower, upper)`: mask nhị phân, 255 tại pixel nằm trong **cả ba** biên (gồm cả biên), 0 tại chỗ khác.
- `inRange` không tự xử lý hue vòng: khi `h_lo > h_hi` code chạy hai lần `inRange` rồi hợp bằng `|`.
- `cv2.bitwise_and(img, img, mask=mask)`: giữ màu gốc tại chỗ mask trắng, ép về đen ở chỗ khác, nên output hiển thị vùng đỏ với màu đầy đủ.
- Số `mask_pixels` trả về (`cv2.countNonZero`) là cách kiểm tra nhanh: bằng 0 nghĩa là dải đã chọn không bắt được gì.

## Code

```python
def isolate_hsv(img, h_lo=165, h_hi=15, s_lo=50, s_hi=255,
                v_lo=50, v_hi=255):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if h_lo <= h_hi:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
    else:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (179, s_hi, v_hi)) \
             | cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi, s_hi, v_hi))
    return cv2.bitwise_and(img, img, mask=mask), int(cv2.countNonZero(mask))
```

## Mẹo & thủ thuật

- Chọn biên H cho màu khác (đặt `h_lo <= h_hi`, không vòng): xanh lá khoảng 45..85, xanh dương khoảng 90..130, vàng khoảng 20..35.
- Kết quả bị chấm li ti hoặc lủng lỗ? Mask đang nhiễu. Blur nhẹ trước `cvtColor`, hoặc `morphologyEx` (open/close) trên mask sẽ dọn sạch.
- Vùng bóng trong vật thể bị mất khi `V min` quá cao; hạ về 20..40 nếu vùng đỏ có chỗ tối.
- Màu nhạt pastel lọt vào? Tăng `S min`; pixel trắng và xám có saturation gần 0.
- Cùng mẹo này dùng cho tách da, màu đèn giao thông, hoặc tracking bóng: tách theo dải hue rồi chạy contour kiểu `p1-count` trên mask.

## Thử ngay

- Mở `rose.jpg`: với giá trị mặc định bông hoa giữ nguyên màu còn nền xanh lá/xanh teal chuyển thành đen.
- Kéo `H min` xuống 120 và xem phần nền xanh teal lọt lại vào, cho thấy biên hue quyết định kết quả thế nào.
- Đặt `S min` về 0: các vùng xám phẳng bắt đầu lọt qua, vì saturation chính là cổng chặn chúng.
