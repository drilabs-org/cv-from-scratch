# Guide: thực hành OpenCV cơ bản theo từng file

Mục tiêu: tự viết lại toàn bộ pipeline xử lý ảnh của Project 1 thành các file
nhỏ, mỗi file một việc, làm theo thứ tự để hiểu từng bước. Nội dung bám theo
`docs/01-opencv-co-ban/02-thuc-hanh.md`; code mẫu tham khảo ở
`practices/01-opencv-co-ban/src/`.

## Cấu trúc đề xuất

```
01-opencv/
├── .venv/
├── requirements.txt       # opencv-python, numpy, matplotlib
├── images/                # ảnh mẫu sinh ra hoặc copy vào
├── 01-check_env.py        # kiểm tra cv2, numpy, matplotlib
├── 02-make_samples.py     # vẽ hình bằng cv2 -> sample.png, coins.jpg
├── 03-basic_ops.py        # đọc ảnh, pixel, roi, resize, kênh màu
├── 04-colorspace.py       # gray, hsv, inRange, histogram
├── 05-filter_thresh.py    # blur, sharpen, 3 cách threshold
├── 06-contours.py         # Canny, findContours, bbox, approxPolyDP
├── 07-count_coins.py      # pipeline đếm vật thể hoàn chỉnh
└── imgtool.py             # bonus: gộp thành module + argparse CLI
```

## Lưu ý trước khi viết

- File Python bắt đầu bằng số không import được bình thường, nên mỗi file là
  script độc lập. Đến cuối, phần dùng chung gộp vào `imgtool.py` (tên không số,
  import được).
- `cv2.imshow` hay crash trên macOS, dùng `matplotlib` (`plt.imshow`) để xem
  ảnh. Nhớ OpenCV đọc ảnh theo kênh **BGR**, matplotlib hiển thị **RGB**: phải
  `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` trước khi show, ảnh xám thì thêm
  `cmap="gray"`.
- `cv2.imread` trả `None` (không báo lỗi) khi sai đường dẫn. Luôn check
  `img is not None`.

## Bước 0: môi trường

Venv chung cho mọi bài practice đặt ở `practices/.venv` (đã cài sẵn
opencv, numpy, matplotlib, torch, torchvision). Activate 1 lần rồi chạy
script ở đâu cũng được:

```bash
cd /path/to/01-nhap-mon-AI
source practices/.venv/bin/activate
```

Lưu ý: trên Python 3.14 phải dùng `opencv-python-headless==5.0.0.93` (có
wheel `abi3` sẵn). Bản mới hơn và `opencv-python` chưa có wheel nên pip sẽ
build từ source rất lâu.

---

## File 01: `01-check_env.py` - kiểm tra môi trường

**Mục tiêu:** chắc chắn 3 thư viện cài đúng.

**Nội dung:**

```python
import cv2
import numpy as np
import matplotlib

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
```

**Check:** in ra 3 version, không lỗi import.

## File 02: `02-make_samples.py` - tạo ảnh mẫu

**Mục tiêu:** quen `np.full` + API vẽ hình của cv2, tự sinh ảnh để các file
sau dùng (khỏi cần ảnh thật).

**Nội dung** (tham khảo `practices/01-opencv-co-ban/src/make_samples.py`):

1. Tạo nền trắng `np.full((400, 400, 3), 255, dtype=np.uint8)`
2. `cv2.rectangle`, `cv2.circle`, `cv2.putText` vẽ vài hình màu khác nhau
3. `cv2.imwrite("images/sample.png", img)`
4. Vẽ thêm `coins.jpg`: nền xám tối + vài hình tròn sáng (để file 07 đếm)

**Check:** 2 file ảnh xuất hiện trong `images/`, mở xem đúng hình đã vẽ.

## File 03: `03-basic_ops.py` - thao tác cơ bản trên ảnh

**Mục tiêu:** hiểu ảnh là ndarray, indexing `img[y, x]`, cắt vùng, resize.

**Nội dung:**

1. `img = cv2.imread("images/sample.png")`, check `img is not None`, in
   `img.shape` `(400, 400, 3)` và `img.dtype` `uint8`
2. In pixel: `img[0, 0]` trả `[B G R]`; `img[100, 50]` = hàng 100, cột 50
3. Cắt vùng: `roi = img[30:150, 30:150]` rồi `imwrite` ra file xem thử
4. Resize: `cv2.resize(img, (200, 200))` và `cv2.resize(img, None, fx=0.5, fy=0.5)`
5. Tắt 1 kênh: `img[:, :, 2] = 0` (tắt kênh đỏ) rồi lưu/show

**Bẫy cần nhớ:** indexing là `img[y, x]` nhưng `cv2.resize` nhận
`(width, height)`, còn `shape` là `(height, width)`. Ba quy ước ngược nhau,
dễ bug nhất phần này.

**Check:** in shape của roi/small/half đúng như tính tay.

## File 04: `04-colorspace.py` - không gian màu và histogram

**Mục tiêu:** chuyển BGR <-> Gray/HSV, lọc màu bằng `inRange`, đọc histogram.

**Nội dung:**

1. `gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` -> shape `(400, 400)` 1 kênh
2. `hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)`
3. Lọc một màu trong ảnh mẫu bằng `cv2.inRange(hsv, lower, upper)`; với màu
   đỏ nhớ hue quanh 0 nên cần 2 khoảng rồi `mask = mask1 | mask2`
4. `result = cv2.bitwise_and(img, img, mask=mask)` -> chỉ còn vùng màu đó
5. Histogram: `hist = cv2.calcHist([gray], [0], None, [256], [0, 256])` rồi
   `plt.plot(hist)`
6. `gray_eq = cv2.equalizeHist(gray)`, show so sánh trước/sau

**Check:** mask đúng vùng màu đã vẽ ở file 02; hiểu vì sao lọc màu dùng HSV
chứ không dùng RGB (tách sắc độ khỏi độ sáng).

## File 05: `05-filter_thresh.py` - lọc ảnh và ngưỡng

**Mục tiêu:** convolution kernel, 3 phép làm mờ, làm nét, 3 cách threshold.

**Nội dung:**

1. Kernel tự định nghĩa: `np.ones((3, 3), np.float32) / 9` ->
   `cv2.filter2D(img, -1, kernel)`
2. `cv2.GaussianBlur(gray, (5, 5), 0)` và `cv2.medianBlur(gray, 5)`
   (kernel size phải lẻ)
3. Làm nét bằng kernel sharpen `[[0,-1,0],[-1,5,-1],[0,-1,0]]`
4. Ba cách threshold trên `gray`:
   - cố định: `cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)`
   - Otsu: `cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`
   - adaptive: `cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)`
5. Show 3 kết quả cạnh nhau (`plt.subplots(1, 3)`) để so sánh

**Check:** thấy rõ khác biệt giữa 3 threshold trên vùng sáng không đều.
Ghi nhớ pipeline chuẩn: gray -> blur -> threshold (blur để khử nhiễu trước).

## File 06: `06-contours.py` - biên và contour

**Mục tiêu:** tìm biên bằng Canny, trích contour, đo đạc hình.

**Nội dung:**

1. `edges = cv2.Canny(blur, 50, 150)` (blur trước, đã học ở file 05)
2. `contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`
3. Duyệt từng contour:
   - `area = cv2.contourArea(c)`, bỏ contour < 500 (nhiễu nhỏ)
   - `x, y, w, h = cv2.boundingRect(c)` rồi vẽ `cv2.rectangle` lên `img.copy()`
   - `peri = cv2.arcLength(c, True)`, `approx = cv2.approxPolyDP(c, 0.04 * peri, True)`
   - đoán hình: `len(approx) == 3` tam giác, `== 4` tứ giác, `> 4` gần tròn
4. In số contour giữ lại + hình đoán được

**Check:** hình chữ nhật và hình tròn trong `sample.png` được khoanh box đúng,
đoán hình hợp lý.

## File 07: `07-count_coins.py` - đếm vật thể (pipeline hoàn chỉnh)

**Mục tiêu:** ghép mọi thứ đã học thành pipeline thật: đọc ảnh -> gray ->
blur -> threshold -> contour -> lọc diện tích -> đếm + vẽ box.

**Nội dung:**

```python
img = cv2.imread("images/coins.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (7, 7), 0)
_, binary = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_SIMPLE)
coins = [c for c in contours if cv2.contourArea(c) > 1000]
print("So dong xu:", len(coins))
```

Vẽ `boundingRect` lên ảnh gốc rồi `imwrite("images/counted.png", out)`.

**Check:** số đếm được bằng số hình tròn đã vẽ ở file 02. Sau đó thử chụp ảnh
đồng xu/vật thật để xem pipeline gãy ở đâu (nền sáng? vật chạm nhau?).

## File bonus: `imgtool.py` - gộp thành module + CLI

**Mục tiêu:** tái cấu trúc code rời thành module sạch, học pattern hàm xếp
tầng `(img) -> img` và `argparse`.

**Nội dung** (tham khảo `practices/01-opencv-co-ban/src/imgtool.py`):

1. Các hàm `to_gray`, `to_blur`, `to_edges`, `to_binary`, `count_objects`
   xếp tầng: `to_binary` gọi `to_blur` gọi `to_gray`
2. `main()` dùng `argparse`: `python imgtool.py images/coins.jpg count --out counted.png`
3. Dispatch bằng dict thay `if/elif`

**Check:** chạy được từng lệnh `gray/blur/edges/binary/count` bằng CLI, kết
quả giống các file rời đã viết.

---

## Thứ tự làm

Làm đúng thứ tự 01 -> 07. Mỗi file chạy được mới đi tiếp. Kẹt thì đọc lại
docs theo đúng mục:

| File | Mục trong `02-thuc-hanh.md` |
|------|------------------------------|
| 02 | "Tạo ảnh mẫu" |
| 03 | "2. Thao tác cơ bản trên ảnh" |
| 04 | "3. Không gian màu và histogram" |
| 05 | "4. Lọc ảnh và ngưỡng" |
| 06 | "5. Biên và contour" |
| 07 | "5. Biên và contour" (đoạn đếm đồng xu) |
| imgtool | "6. Module imgtool và các task" |

Làm xong quay lại mục "Bài tập" và "Checklist tự đánh giá" trong
`docs/01-opencv-co-ban/02-thuc-hanh.md` để tự kiểm tra.
