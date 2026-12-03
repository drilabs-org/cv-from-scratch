# Guide: chia pipeline MNIST thành từng file

Mục tiêu: tách pipeline MNIST (đang gộp trong `mnist.py`) thành các file nhỏ,
mỗi file một việc, làm theo thứ tự để hiểu từng bước.

## Cấu trúc đề xuất

```
02-mnist/
├── .venv/
├── data/
├── 01-check_env.py    # đã có
├── 02-load_data.py    # transform + dataset + DataLoader + xem mẫu
├── 03-model.py        # định nghĩa DigitCNN + sanity check
├── 04-train.py        # train loop + lưu weights
├── 05-eval.py         # load weights + chấm điểm test set
└── 06-predict.py      # predict 1 ảnh bất kỳ (tùy chọn)
```

## Lưu ý trước khi viết

File Python bắt đầu bằng số (`02-load_data.py`) **không import được** bình
thường (`import 02-load_data` là syntax error). Chọn 1 trong 2 cách:

- **Cách A (khuyên dùng để học):** mỗi file là script độc lập, tự chứa đủ
  phần setup cần thiết (copy lại import + transform + class). Hơi lặp code
  nhưng mỗi file chạy được một mình, dễ debug.
- **Cách B:** phần dùng chung đặt tên file không số, ví dụ `model.py` chứa
  `DigitCNN` + transform, rồi các file sau `from model import DigitCNN`.
  Đây chính là pattern `mnist.py` + `train.py` ở
  `practices/02-mnist-chu-so-viet-tay`.

Hướng dẫn dưới viết theo cách A.

---

## File 01: `01-check_env.py` (đã xong)

In version torch + chọn device (cuda/mps/cpu).

```bash
python 01-check_env.py
```

Mong đợi: `Device: mps (GPU Apple Silicon)` hoặc `cpu`.

## File 02: `02-load_data.py` - load và nhìn data

**Mục tiêu:** tải MNIST, hiểu transform, xem ảnh bằng mắt trước khi train.

**Nội dung** (lấy nguyên phần 1 của `mnist.py`, cộng thêm phần vẽ đang bị
comment):

1. `transform` = `ToTensor()` + `Normalize((0.1307,), (0.3081,))`
2. `train_set` / `test_set` =
   `datasets.MNIST("./data", train=..., download=True, transform=transform)`
3. `train_loader` batch 64 shuffle, `test_loader` batch 1000
4. **Bỏ comment** đoạn vẽ 16 ảnh của 1 batch bằng `matplotlib`

**Check:**

- `len(train_set)` = 60000, `len(test_set)` = 10000
- `images.shape` -> `[64, 1, 28, 28]`
- Cửa sổ matplotlib hiện 16 ảnh kèm nhãn, nhìn mắt xem nhãn có khớp ảnh không

## File 03: `03-model.py` - định nghĩa model

**Mục tiêu:** viết kiến trúc CNN và chắc chắn forward chạy được.

**Nội dung:** copy nguyên class `DigitCNN` từ `mnist.py` (phần 2), không cần
load data. Sanity check:

```python
model = DigitCNN()
print(model)                                       # xem kiến trúc
x = torch.randn(1, 1, 28, 28)
print(model(x).shape)                              # phải ra [1, 10]
print(sum(p.numel() for p in model.parameters()))  # ~421k params
```

**Check:** output shape `[1, 10]` = 10 logit cho 10 chữ số. Nếu shape sai thì
lỗi ở `Flatten`/`Linear`, sửa trước khi đi tiếp.

## File 04: `04-train.py` - train và lưu weights

**Mục tiêu:** file "to" nhất, ghép data + model + train loop.

**Nội dung:**

1. Lặp lại phần transform + DataLoader (từ file 02) và class `DigitCNN`
   (từ file 03)
2. Chọn device: copy logic từ `01-check_env.py`, nhưng **khuyên dùng `cpu`**.
   MNIST nhỏ, CPU train ~1 phút, và `mps` từng crash với torch mới trên macOS
   (ghi chú trong `train.py` mẫu)
3. `model = DigitCNN().to(device)`
4. `criterion = nn.CrossEntropyLoss()`,
   `optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)`
5. Train loop (tham khảo `train.py` mẫu): với mỗi epoch, `model.train()`,
   duyệt `train_loader`, 5 dòng cốt lõi:

   ```python
   outputs = model(images)            # forward
   loss = criterion(outputs, labels)  # đo mức sai
   optimizer.zero_grad()              # xóa gradient cũ
   loss.backward()                    # tính gradient
   optimizer.step()                   # cập nhật weights
   ```

   In `loss` + `train acc` mỗi epoch.
6. Cuối file: `torch.save(model.state_dict(), "mnist_cnn.pt")` để file 05-06
   load lại

**Check:** loss giảm dần (~0.25 -> ~0.05), train acc tăng lên ~0.98. Nếu acc
kẹt ~0.10 thì model không học được, xem lại forward và nhãn.

## File 05: `05-eval.py` - đánh giá trên test set

**Mục tiêu:** chấm điểm model trên 10k ảnh chưa thấy.

**Nội dung:**

1. Lặp lại transform + `test_loader` + class `DigitCNN`
2. Load weights:

   ```python
   model.load_state_dict(torch.load("mnist_cnn.pt", weights_only=True))
   ```

3. `model.eval()` + `with torch.no_grad():` duyệt `test_loader`,
   `preds = outputs.argmax(1)`, đếm đúng
4. Bonus: accuracy riêng từng chữ số 0-9 (có sẵn trong `train.py` mẫu)

**Check:** `Test acc` ~0.98-0.99. Chữ số nào thấp bất thường thường là
4, 5, 9 (dễ nhầm cặp 4<->9, 5<->3).

## File 06: `06-predict.py` - predict thật (tùy chọn)

**Mục tiêu:** khép kín pipeline train -> lưu -> load -> inference.

**Nội dung:**

1. Load `DigitCNN` + weights như file 05
2. Lấy 1 ảnh từ test set (hoặc ảnh tự vẽ), normalize y hệt transform lúc train
3. `model(img_tensor.unsqueeze(0))` -> `softmax` -> in top-3 dự đoán kèm
   xác suất

**Check:** predict đúng nhãn, prob cao. Lỗi hay gặp: quên normalize ảnh
input, hoặc quên thêm chiều batch.

---

## Thứ tự làm

Làm đúng thứ tự 02 -> 06. Mỗi file chạy được mới đi tiếp. Nếu kẹt, đọc lại
`note.md` và file mẫu `practices/02-mnist-chu-so-viet-tay/src/train.py`.

Tài liệu tham khảo thêm: `docs/02-mnist-chu-so-viet-tay/03-training-model.md`.
