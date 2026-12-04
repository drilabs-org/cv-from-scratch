---
title: "Ôn tập: Xử lý ảnh với OpenCV"
description: "Trang ôn tập Project 1: kiến thức bắt buộc phải nắm, mindmap tổng kết, quiz tự kiểm tra và FAQ để tự đối chiếu trước khi sang Project 2."
---

# Ôn tập: Xử lý ảnh với OpenCV

Trang này gom lại toàn bộ điều cần nhớ sau Project 1: từ [Python cho CV](./00-python-for-cv), [lý thuyết](./01-ly-thuyet) đến [thực hành](./02-thuc-hanh). Mục tiêu là trước khi sang Project 2, bạn tự kiểm chứng được mình ==thật sự nắm chương này== chứ không chỉ "đã đọc qua".

Cách dùng theo thứ tự:

1. Chạy qua **checklist kiến thức bắt buộc**, đánh dấu mục nào chưa chắc.
2. Nhìn **mindmap**, tự kể lại từng nhánh bằng lời của mình.
3. Lật **flashcard** và làm bài **điền chỗ trống** để nhớ nhanh các điểm then chốt.
4. Xem **tab so sánh** và **timeline gỡ lỗi** để biết chọn công cụ nào và gỡ theo thứ tự nào.
5. Làm **quiz**, xem mỗi lỗi sai là một chỗ cần đọc lại.
6. Mở **FAQ** để đối chiếu các câu hỏi hay vấp nhất.

## Kiến thức bắt buộc phải nắm

Ba nhóm dưới đây là điều kiện tối thiểu trước khi sang chương tiếp theo. Tự kiểm tra bằng cách trả lời ==không nhìn tài liệu==; mục nào tắc thì quay lại đúng trang tương ứng.

### Phải giải thích được

- [ ] Ảnh trong OpenCV là `ndarray` có `shape (H, W, 3)`, `dtype uint8` (0-255); vì sao truy cập là `img[y, x]` chứ không phải `img[x, y]`.
- [ ] OpenCV dùng BGR, hầu hết thư viện khác dùng RGB; vì sao và phải đổi kênh ở đâu.
- [ ] Khi nào dùng Grayscale, khi nào dùng HSV (lọc màu bền với thay đổi sáng), mask từ `inRange` để làm gì.
- [ ] Convolution là gì: kernel trượt qua ảnh, pixel mới là tổng có trọng số; khác biệt giữa kernel người chọn ở đây và kernel model tự học ở Project 2.
- [ ] Ba cách chọn ngưỡng (cố định, Otsu, adaptive) và khi nào Otsu thất bại.
- [ ] Hai ngưỡng của Canny để làm gì, và vì sao phải blur trước Canny/threshold.
- [ ] Contour là gì, tìm trên loại ảnh nào, đo bằng `contourArea`, `arcLength`, `boundingRect`, `approxPolyDP`.
- [ ] Pipeline đếm vật thể: gray → blur → threshold → findContours → lọc area → vẽ và đếm.
- [ ] Task handler của CV Playground: chữ ký `(img, params) -> (ảnh, data)`, metadata `params` tự sinh form.

### Phải đọc và viết được

- [ ] Đọc `shape`, `dtype`, `min`, `max` của một ảnh bất kỳ.
- [ ] Slicing: cắt vùng `img[y1:y2, x1:x2]`, tách kênh `img[:, :, 0]`, đảo kênh `img[:, :, ::-1]`, giảm mẫu `img[::2, ::2]`; và biết phải `.copy()` khi nào.
- [ ] Unpack đúng kết quả của `cv2.threshold`, `cv2.findContours`, `cv2.boundingRect`, `cap.read()`.
- [ ] Viết pipeline: `cvtColor` → `GaussianBlur` → `threshold` Otsu → `findContours` → lọc `contourArea`.
- [ ] Viết dict dispatch cho các hàm cùng chữ ký `(img) -> img`, và biết khi nào phải dùng nhánh riêng.
- [ ] Khai báo `argparse` với `type=` cho tham số số; đăng ký một task mới bằng `@register_task` kèm `params` metadata.

### Phải nhận diện được triệu chứng

- [ ] `AttributeError: 'NoneType' object has no attribute 'shape'` → `imread` sai đường dẫn, quên kiểm tra `img is not None`.
- [ ] Ảnh gốc bị sửa oan → slicing trả về view, thiếu `.copy()`.
- [ ] Mặt người xanh dương, bầu trời màu da → ảnh BGR đang bị hiển thị như RGB.
- [ ] Vùng sáng bị loang đốm đen → tràn `uint8` (200 + 100 = 44), cần `cv2.add` hoặc ép `int16`.
- [ ] Hàng nghìn contour rác → chưa blur trước threshold/Canny hoặc chưa lọc `min_area`.
- [ ] `too many values to unpack` ở `findContours` → snippet viết cho OpenCV 3.
- [ ] `args.scale * 2` ra `"33"` → thiếu `type=float` trong argparse.

## Bản đồ kiến thức

```mermaid
mindmap
  root((Ôn tập OpenCV))
    Ảnh là ndarray
      Shape H W C
      uint8 0 đến 255
      img[y, x]
      BGR không phải RGB
      Slicing trả view
    Không gian màu
      Grayscale giảm dữ liệu
      HSV tách màu khỏi sáng
      Mask từ inRange
      Histogram
    Lọc ảnh
      Convolution kernel
      GaussianBlur khử nhiễu
      medianBlur nhiễu muối tiêu
      filter2D kernel tự chọn
    Phân tích
      Threshold Otsu adaptive
      Canny hai ngưỡng
      findContours
      contourArea và boundingRect
    Kỹ năng Python
      venv và pip
      Tuple unpacking
      Dict dispatch
      List comprehension
      argparse
    CV Playground
      cvlib imgtool
      register_task
      Task p1
```

Mẹo dùng mindmap: che tài liệu, nhìn từng nhánh lá và tự hỏi "nhánh này nói về cái gì, vì sao nó tồn tại". Nhánh nào chỉ nhớ tên mà không kể được nội dung thì đó là ==lỗ hổng cần đọc lại==.

## Flashcard ghi nhớ nhanh

Bấm vào thẻ để lật, bấm hai bên để chuyển thẻ. Tự trả lời trước khi lật.

```flashcard
[
  {"front": "`img.shape` của ảnh màu OpenCV là gì? Truy cập pixel thế nào?", "back": "`(H, W, 3)`, `dtype uint8`. Truy cập bằng `img[y, x]` (**hàng trước, cột sau**)."},
  {"front": "OpenCV lưu kênh màu theo thứ tự nào? Đổi sang RGB ra sao?", "back": "**BGR**. Đổi bằng `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` hoặc `img[:, :, ::-1]`."},
  {"front": "Vì sao lọc màu nên dùng HSV thay vì BGR?", "back": "HSV **tách màu (Hue) khỏi độ sáng (Value)**, nên mask từ `inRange` bền hơn khi ánh sáng thay đổi."},
  {"front": "Vì sao lọc màu đỏ cần hai lần `inRange`?", "back": "Hue của đỏ nằm ở **cả hai đầu thang** (gần 0 và gần 179). Gộp hai mask bằng `cv2.bitwise_or`."},
  {"front": "Otsu thất bại khi nào? Thay bằng gì?", "back": "Khi ánh sáng không đều (bóng đổ, giấy nghiêng) vì Otsu chỉ chọn **một ngưỡng toàn cục**. Dùng `cv2.adaptiveThreshold`."},
  {"front": "Hai ngưỡng của Canny làm gì?", "back": "Trên `maxVal`: chắc chắn là biên. Dưới `minVal`: loại bỏ. Ở giữa: giữ nếu **nối với biên chắc chắn**."},
  {"front": "`cv2.threshold` và `cv2.findContours` trả về gì?", "back": "`threshold` trả `(retval, dst)`. `findContours` (OpenCV 4) trả `(contours, hierarchy)`."},
  {"front": "`200 + 100` trên `uint8` ra bao nhiêu? Sửa thế nào?", "back": "**44** (tràn vòng modulo 256). Dùng `cv2.add` (bão hoà ở 255) hoặc ép `int16` rồi `np.clip`."},
  {"front": "Slicing `roi = img[y1:y2, x1:x2]` trả về gì?", "back": "Một **view** chia sẻ bộ nhớ với ảnh gốc. Muốn sửa riêng thì `.copy()`."},
  {"front": "Chữ ký task handler của CV Playground?", "back": "`(img, params) -> (ảnh, data)`. `params` metadata trong `@register_task` tự sinh form trên UI."}
]
```

## Điền chỗ trống

Bấm vào ô để hiện đáp án, hoặc dùng nút Reveal all khi đã tự thử xong.

```cloze
Pipeline đếm vật thể: {{c1::grayscale}} → {{c2::GaussianBlur}} → threshold {{c3::Otsu}} → {{c4::findContours}} → lọc theo {{c5::contourArea}} → vẽ {{c6::boundingRect}} và đếm.
```

```cloze
Ảnh OpenCV là `ndarray` có shape {{c1::(H, W, 3)}}, dtype {{c2::uint8}}, thứ tự kênh {{c3::BGR}}, và truy cập pixel bằng img[{{c4::y}}, {{c5::x}}].
```

```cloze
Kernel của `GaussianBlur` và `medianBlur` phải là số {{c1::lẻ}}. Nhiễu {{c2::muối tiêu}} xử lý tốt nhất bằng `medianBlur`, còn nhiễu hạt thông thường dùng {{c3::GaussianBlur}}.
```

## Chọn đúng công cụ

Cùng một mục tiêu nhưng tình huống khác nhau thì cách làm khác nhau. Chuyển tab để so sánh.

````tabs
[
  {"label": "Threshold", "content": "| Tình huống | Chọn |\n| --- | --- |\n| Ánh sáng kiểm soát được (băng chuyền, phòng lab) | Ngưỡng cố định |\n| Ảnh bình thường, muốn một dòng là xong | **Otsu** (thử trước) |\n| Bóng đổ, giấy chụp nghiêng | `adaptiveThreshold` |\n\n```python\n_, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)\n```"},
  {"label": "Làm mờ", "content": "- **`GaussianBlur`**: khử nhiễu hạt, mặc định cho tiền xử lý.\n- **`medianBlur`**: nhiễu muối tiêu (chấm trắng đen rời rạc), giữ biên tốt hơn.\n- **`filter2D`**: khi cần kernel tự chọn (làm nét, phát hiện biên).\n\n```python\nblur = cv2.GaussianBlur(gray, (5, 5), 0)\n```"},
  {"label": "Lọc màu đỏ", "content": "```python\nhsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)\nm1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))\nm2 = cv2.inRange(hsv, (170, 100, 100), (179, 255, 255))\nmask = cv2.bitwise_or(m1, m2)\n```\n\nĐỏ cần hai khoảng Hue vì nó nằm ở hai đầu thang."},
  {"label": "Contour", "content": "- `RETR_EXTERNAL`: chỉ contour ngoài cùng, đủ cho bài **đếm vật**.\n- `RETR_TREE`: giữ cả contour lồng nhau kèm `hierarchy`.\n\n```python\ncontours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)\nobjs = [c for c in contours if cv2.contourArea(c) > min_area]\n```"}
]
````

## Gỡ lỗi theo từng bước

Khi pipeline cho kết quả sai, đi từ đầu đến cuối theo thứ tự này, ==đừng sửa ngẫu nhiên==.

```timeline
[
  {"time": "Bước 1", "title": "Ảnh đã đọc được chưa?", "description": "Kiểm tra `img is not None`. Nếu `None` thì sai đường dẫn, gây lỗi `AttributeError` về sau."},
  {"time": "Bước 2", "title": "Màu hiển thị đúng chưa?", "description": "Mặt xanh dương nghĩa là BGR bị hiển thị như RGB. Đổi kênh ở ranh giới thư viện."},
  {"time": "Bước 3", "title": "Ảnh xám và blur có sạch không?", "description": "Hiển thị ảnh sau `GaussianBlur`. Còn nhiễu hạt thì tăng kernel (số lẻ)."},
  {"time": "Bước 4", "title": "Ảnh nhị phân có tách được vật không?", "description": "Vật bị mất hoặc dính nền thì đổi Otsu sang adaptive, hoặc đảo bằng `THRESH_BINARY_INV`."},
  {"time": "Bước 5", "title": "Số contour có hợp lý không?", "description": "Hàng nghìn contour là chưa lọc `min_area` hoặc chưa blur. Đặt `min_area` theo tỉ lệ diện tích ảnh."},
  {"time": "Bước 6", "title": "Ảnh gốc có bị sửa oan không?", "description": "Vẽ hoặc ghi vào vùng cắt mà không `.copy()` sẽ làm hỏng ảnh gốc vì slicing là view."}
]
```

> [!NOTE]
> Ba điểm hay sai nhất của chương: ==img[y, x]== (không phải `[x, y]`), ==BGR== (không phải RGB), và ==slicing là view== (cần `.copy()`).

## Quiz tự kiểm tra

10 câu tổng hợp cả ba phần của chương. Đạt từ ==8/10 trở lên== là đủ điều kiện đi tiếp.

```quiz
{
  "id": "opencv-co-ban-on-tap",
  "title": "Ôn tập tổng hợp: OpenCV cơ bản",
  "mode": "exam",
  "questions": [
    {
      "type": "single",
      "question": "`cv2.imread` với đường dẫn sai hoặc file hỏng trả về gì?",
      "options": ["`None`, không raise exception", "Mảng rỗng `shape (0,)`", "Mảng toàn số 0", "Raise `FileNotFoundError`"],
      "answer": 0,
      "explanation": "imread trả `None` âm thầm khi đọc thất bại. Gọi `.shape` trên `None` là nguồn của lỗi `AttributeError` kinh điển, nên luôn kiểm tra ngay sau khi đọc."
    },
    {
      "type": "single",
      "question": "Với ảnh BGR đọc bằng `cv2.imread`, `img[:, :, 0]` lấy ra kênh nào?",
      "options": ["Blue", "Green", "Red", "Alpha"],
      "answer": 0,
      "explanation": "OpenCV xếp kênh theo thứ tự B-G-R: kênh 0 là Blue, 1 là Green, 2 là Red. Ngược với Pillow và Matplotlib dùng R-G-B."
    },
    {
      "type": "true-false",
      "question": "`img[100, 50]` truy cập pixel ở cột 100, hàng 50.",
      "answer": false,
      "explanation": "Sai. Indexing là `img[y, x]` (hàng trước, cột sau) nên đó là hàng 100, cột 50. Ngược lại, nhiều API như `cv2.resize` hay `cv2.rectangle` lại nhận `(width, height)`."
    },
    {
      "type": "multiple",
      "question": "Hàm nào dưới đây trả về nhiều giá trị cần tuple unpacking? (chọn tất cả đáp án đúng)",
      "options": ["`cv2.threshold`", "`cv2.findContours`", "`cv2.GaussianBlur`", "`cv2.cvtColor`"],
      "answer": [0, 1],
      "explanation": "`threshold` trả `(retval, dst)` và `findContours` trả `(contours, hierarchy)` trong OpenCV 4. `GaussianBlur` và `cvtColor` chỉ trả một ảnh duy nhất."
    },
    {
      "type": "single",
      "question": "Ảnh chụp tài liệu có một góc bị bóng đổ, vùng sáng tối chênh lệch rõ. Thuật toán threshold nào phù hợp nhất?",
      "options": ["`cv2.adaptiveThreshold`", "`cv2.threshold` với Otsu", "Ngưỡng cố định 127", "`cv2.inRange`"],
      "answer": 0,
      "explanation": "Adaptive tính ngưỡng riêng cho từng vùng lân cận nên chịu được ánh sáng không đều. Otsu chỉ chọn một ngưỡng toàn cục từ histogram nên sẽ thất bại ở vùng bóng."
    },
    {
      "type": "true-false",
      "question": "Kernel size truyền vào `cv2.GaussianBlur` hoặc `cv2.medianBlur` phải là số lẻ.",
      "answer": true,
      "explanation": "Kernel cần một pixel tâm duy nhất nên luôn lẻ (3, 5, 7...). Truyền số chẵn sẽ báo lỗi."
    },
    {
      "type": "true-false",
      "question": "Lọc màu đỏ trong HSV thường phải gọi `cv2.inRange` hai lần rồi `bitwise_or` kết quả.",
      "answer": true,
      "explanation": "Hue của màu đỏ nằm ở cả hai đầu thang (gần 0 và gần 179), nên một khoảng không bao được hết. Đây là bẫy riêng của màu đỏ."
    },
    {
      "type": "single",
      "question": "Pipeline đếm vật trả về vài nghìn contour trong khi mắt chỉ thấy ~20 vật. Nguyên nhân khả dĩ nhất?",
      "options": ["Chưa lọc contour nhiễu bằng `contourArea` và ngưỡng `min_area`", "Dùng `RETR_EXTERNAL` thay vì `RETR_LIST`", "Kernel blur quá lớn làm mất hết vật", "Ảnh chưa được đổi sang HSV"],
      "answer": 0,
      "explanation": "Nhiễu hạt và vật thật nằm chung trong danh sách `contours`. Luôn lọc bằng diện tích tối thiểu trước khi đếm. `RETR_EXTERNAL` chỉ lấy contour ngoài cùng nên còn ít hơn, không phải nhiều hơn."
    },
    {
      "type": "single",
      "question": "Chữ ký bắt buộc của một task handler trong CV Playground là gì?",
      "options": ["Nhận `(img, params)`, trả về `(ảnh, data)`", "Nhận `(img)`, trả về `ảnh`", "Nhận `(path, options)`, trả về `dict`", "Nhận `(img, labels)`, trả về `số`"],
      "answer": 0,
      "explanation": "Handler nhận ảnh `ndarray` BGR từ upload và dict `params` đã validate, trả về ảnh hiển thị kèm dict phẳng (ví dụ `{\"count\": 5}`) để UI render thành badge."
    },
    {
      "type": "self-check",
      "question": "Kể lại từ trí nhớ pipeline đếm vật thể từ một ảnh màu, đúng thứ tự các bước.",
      "answer": "Grayscale → GaussianBlur → threshold (Otsu) → findContours → lọc theo contourArea → vẽ boundingRect và đếm.",
      "explanation": "Phải đúng cả thứ tự: xám hóa giảm dữ liệu, blur khử nhiễu trước ngưỡng, nhị phân hóa để có đầu vào cho findContours, lọc area để bỏ nhiễu, cuối cùng mới đếm và vẽ."
    }
  ]
}
```

## FAQ tự kiểm tra

Đọc câu hỏi, tự trả lời trong đầu rồi mới mở đáp án. Câu nào trả lời trật là biết ngay ==chỗ cần ôn==.

<details>
<summary>Vì sao slicing `img[30:150, 30:150]` được coi là "nguy hiểm"?</summary>

Vì slicing cơ bản của NumPy trả về **view** chia sẻ bộ nhớ với ảnh gốc, không phải bản sao. Ghi vào vùng cắt (ví dụ `roi[:] = 0`) là sửa trực tiếp ảnh gốc. Kiểm tra bằng `roi.base is img`, và `.copy()` khi hàm của bạn có ý định sửa tại chỗ.

</details>

<details>
<summary>Vì sao `img + 100` sai mà `cv2.add(img, 100)` đúng?</summary>

`uint8` chỉ chứa 0-255 và phép cộng NumPy tràn kiểu vòng (modulo 256): 200 + 100 thành 44, tạo đốm đen trên vùng sáng. `cv2.add` bão hoà ở 255. Cách thủ công: ép `int16`, cộng, `np.clip(0, 255)` rồi ép lại `uint8`.

</details>

<details>
<summary>`shape` là `(H, W, C)` vậy vì sao `cv2.resize` lại nhận `(width, height)`?</summary>

Đây là hai quy ước khác nhau tồn tại song song trong OpenCV: indexing mảng đi theo `(hàng, cột)` = `(y, x)`, còn nhiều API đồ hoạ (`resize`, `rectangle`, `boundingRect`) đi theo toạ độ `(x, y)` = `(width, height)`. Không có quy tắc suy luận, ==phải đọc tài liệu từng hàm==.

</details>

<details>
<summary>Vì sao OpenCV lại dùng BGR thay vì RGB như mọi người?</summary>

Lý do lịch sử: OpenCV ra đời tại Intel khoảng 1999, khi camera và định dạng BMP của Windows đều lưu pixel theo thứ tự B-G-R, nên OpenCV chọn theo phần cứng và giữ đến nay vì tương thích ngược. Điểm nó thật sự quan trọng là ranh giới thư viện: đưa ảnh BGR cho matplotlib hoặc pretrained model (vốn train trên RGB) sẽ bị đảo màu, cần `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

</details>

<details>
<summary>Khi nào chọn Otsu, adaptive hay ngưỡng cố định?</summary>

Thứ tự thử tiết kiệm nhất: Otsu trước vì một dòng là xong, không cần chọn số. Chuyển sang adaptive khi ảnh có vùng sáng tối chênh lệch rõ (bóng đổ, giấy chụp nghiêng). Ngưỡng cố định chỉ hợp lý khi kiểm soát được ánh sáng đầu vào (băng chuyền, phòng lab).

</details>

<details>
<summary>Vì sao phải blur trước khi Canny hoặc threshold?</summary>

Nhiễu hạt cũng là chỗ độ sáng đổi đột ngột, nên Canny sẽ nhận nhiễu là biên, threshold sẽ tạo chấm rác, và `findContours` trả về hàng nghìn contour vô nghĩa. Một lớp `GaussianBlur` mỏng loại bỏ phần lớn nhiễu hạt trước khi phân tích. Bỏ bước này không phải "cho đẹp" mà là ==làm pipeline gãy==.

</details>

<details>
<summary>`RETR_EXTERNAL` và `RETR_TREE` khác nhau thế nào?</summary>

`RETR_EXTERNAL` chỉ lấy contour ngoài cùng, đủ cho bài đếm vật và nhanh hơn. `RETR_TREE`/`RETR_LIST` giữ cả contour lồng nhau (vật có lỗ, hình trong hình) kèm quan hệ cha-con trong `hierarchy`. Chọn sai mode là nguyên nhân phổ biến khiến số contour "nhiều hơn những gì mắt thấy".

</details>

<details>
<summary>`min_area = 500` có phải con số chuẩn dùng cho mọi ảnh không?</summary>

Không, nó phụ thuộc độ phân giải ảnh: trên ảnh 4000px thì 500 là hạt nhiễu, trên ảnh 200px thì 500 có thể là cả vật thể. Cách bền hơn là đặt theo tỉ lệ diện tích ảnh, ví dụ `0.001 * img.shape[0] * img.shape[1]`. Quy tắc chung của chương này: ==tham số là công cụ, không phải hằng số==.

</details>

<details>
<summary>Vì sao nên dùng `python -m pip` thay vì `pip` trực tiếp?</summary>

`python -m pip` đảm bảo pip chạy đúng interpreter đang active, tức đúng venv của project. Gọi `pip` trần có thể trỏ vào pip của Python khác trên máy, cài package vào sai môi trường rồi báo `ModuleNotFoundError` dù "đã cài rồi".

</details>

<details>
<summary>Task handler nhận `params` từ đâu và trả về cái gì?</summary>

`params` là dict giá trị người dùng chỉnh trên UI, đã được validate theo metadata `params=[...]` trong `@register_task` (đọc bằng `params.get("ten", mac_dinh)`). Handler trả `(ảnh, data)`: ảnh `ndarray` để hiển thị (hoặc `None`), `data` là dict phẳng như `{"count": 5}` render thành badge. Logic thật nằm trong `cvlib/`, task chỉ là wrapper mỏng.

</details>

## Tự đánh giá mức độ nắm vững

| Kết quả của bạn                        | Đánh giá | Việc cần làm                                                                   |
| -------------------------------------- | -------- | ------------------------------------------------------------------------------ |
| Checklist đủ tick + quiz 9-10/10       | Nắm vững | Sang [Project 2](../02-mnist-chu-so-viet-tay/01-ly-thuyet)                     |
| Quiz 8/10 hoặc 1-2 mục checklist mơ hồ | Gần đủ   | Đọc lại đúng mục trong [Lý thuyết](./01-ly-thuyet) rồi làm lại quiz            |
| Quiz dưới 8/10                         | Chưa đủ  | Làm lại [Thực hành](./02-thuc-hanh), chú ý bảng triệu chứng - chẩn đoán ở trên |

> [!TIP]
> Cách ôn hiệu quả nhất của chương này không phải đọc lại mà là **kể lại**: vẽ pipeline đếm vật thể lên giấy và giải thích vì sao từng bước tồn tại. Làm được việc này tức là bạn nắm xương sống của cả chương.

## Tiếp theo

- Ôn lại: [Python cho CV](./00-python-for-cv) - [Lý thuyết](./01-ly-thuyet) - [Thực hành](./02-thuc-hanh)
- [Project 2: Nhận diện chữ số viết tay](../02-mnist-chu-so-viet-tay/01-ly-thuyet)
