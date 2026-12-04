---
title: "Thực hành: Nhận diện chữ số viết tay MNIST"
description: "Tự viết pipeline MNIST thành từng file: cài đặt, DataLoader, DigitCNN, training loop, đánh giá, predict ảnh tự vẽ, rồi test model bằng CV Playground chạy trong Docker."
---

# Thực hành: Nhận diện chữ số viết tay MNIST

Mục tiêu: tự viết lại toàn bộ pipeline MNIST thành các file nhỏ trong `practices/00-practice/02-mnist/`, mỗi file một việc, làm theo thứ tự để hiểu từng bước. Khái niệm chi tiết xem [Lý thuyết](./01-ly-thuyet); bản giải hoàn chỉnh tham khảo ở `practices/02-mnist-chu-so-viet-tay/src/`.

> [!NOTE]
> **Thời gian:** khoảng 45-60 phút trên CPU. **Kết quả:** file `mnist_cnn.pt` đạt ~99% test accuracy, nhận diện được chữ số bạn tự viết và test được bằng CV Playground chạy trong Docker.

## Lộ trình thực hành

```mermaid
flowchart LR
    A["01. Môi trường"] --> B["02. Dữ liệu"]
    B --> C["03. Model CNN"]
    C --> D["04. Huấn luyện"]
    D --> E["05. Đánh giá"]
    E --> F["06. Ảnh tự vẽ"]
    F --> G["Test bằng<br />CV Playground"]
    G --> H["Bài tập"]
```

Một script MNIST đầy đủ gồm 5 phần, tương ứng các file bên dưới:

| #   | Phần             | File              | Điểm cốt lõi                                                                 |
| --- | ---------------- | ----------------- | ---------------------------------------------------------------------------- |
| 1   | Load data        | `02-load_data.py` | Dataset + DataLoader, `ToTensor` đưa về `[0, 1]`, `Normalize` đưa về quanh 0 |
| 2   | Định nghĩa model | `03-model.py`     | Class kế thừa `nn.Module`, gửi lên device bằng `.to(device)`                 |
| 3   | Loss + optimizer | `04-train.py`     | `CrossEntropyLoss` cho phân loại 10 lớp, `Adam` hoặc `SGD`                   |
| 4   | Training loop    | `04-train.py`     | `zero_grad` → forward → `backward` → `step`, lặp theo epoch                  |
| 5   | Đánh giá         | `05-eval.py`      | Trong `torch.no_grad()`, đếm dự đoán đúng trên test set                      |

> [!TIP]
> ==Gõ lại code thay vì copy-paste==. Mỗi lần gặp lỗi shape hay device là một lần bạn hiểu sâu hơn.

## Cấu trúc đề xuất

```text
02-mnist/
├── .venv/
├── data/                # MNIST tự tải về lần chạy đầu
├── 01-check_env.py      # version torch + chọn device
├── 02-load_data.py      # transform + dataset + DataLoader + xem mẫu
├── 03-model.py          # định nghĩa DigitCNN + sanity check
├── 04-train.py          # train loop + lưu mnist_cnn.pt
├── 05-eval.py           # load weights + chấm điểm test set
└── 06-predict.py        # predict 1 ảnh tự vẽ (tùy chọn)
```

## Lưu ý trước khi viết

File Python bắt đầu bằng số (`02-load_data.py`) **không import được** bình thường (`import 02-load_data` là syntax error). Chọn 1 trong 2 cách:

- **Cách A (khuyên dùng để học):** mỗi file là script độc lập, tự chứa đủ phần setup cần thiết (copy lại import + transform + class). Hơi lặp code nhưng mỗi file chạy được một mình, dễ debug.
- **Cách B:** phần dùng chung đặt tên file không số, ví dụ `model.py` chứa `DigitCNN` + transform, rồi các file sau `from model import DigitCNN`. Đây chính là pattern `mnist.py` + `train.py` ở `practices/02-mnist-chu-so-viet-tay/src/`.

Hướng dẫn dưới viết theo cách A. ==Mỗi file chạy được mới đi tiếp.==

---

## File 01: `01-check_env.py` - môi trường

**Mục tiêu:** cài PyTorch, chắc chắn import được và chọn đúng thiết bị.

Tạo venv ngay trong thư mục practice:

```bash
cd practices/00-practice/02-mnist
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision matplotlib scikit-learn opencv-python-headless
```

Vai trò từng package:

| Package                  | Vai trò                                                                                                                                                    |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `torch`                  | Framework deep learning, phần lõi. Cung cấp tensor (mảng nhiều chiều + đạo hàm tự động), tầng mạng (`nn.Conv2d`, `nn.Linear`) và optimizer (`SGD`, `Adam`) |
| `torchvision`            | Dataset và transform có sẵn cho computer vision (MNIST, `ToTensor`, `Normalize`)                                                                           |
| `matplotlib`             | Vẽ ảnh và đồ thị, dùng để nhìn dữ liệu và kết quả                                                                                                          |
| `scikit-learn`           | Machine learning "truyền thống". Ở đây dùng để đánh giá (`accuracy_score`, `confusion_matrix`) ở file 05                                                   |
| `opencv-python-headless` | Tiền xử lý ảnh tự chụp ở file 06                                                                                                                           |

Nội dung `01-check_env.py`:

```python
import torch
import torchvision

print("PyTorch:", torch.__version__)

if torch.cuda.is_available():
    device = "cuda"                       # NVIDIA GPU
elif torch.backends.mps.is_available():
    device = "mps"                        # GPU Apple Silicon
else:
    device = "cpu"

print("Device:", device)
```

**Check:** in ra version và device. Với MNIST thì `cpu` ==đủ nhanh==.

> [!WARNING]
> Nhớ `source .venv/bin/activate` mỗi lần mở terminal mới, nếu không `import torch` sẽ báo `ModuleNotFoundError`.

## File 02: `02-load_data.py` - load và nhìn data

**Mục tiêu:** tải MNIST, hiểu transform, ==luôn nhìn dữ liệu bằng mắt trước khi train==.

```mermaid
flowchart LR
    A["File IDX<br />trên đĩa"] --> B["datasets.MNIST<br />+ transform"]
    B --> C["DataLoader<br />chia batch, shuffle"]
    C --> D["Tensor<br />64x1x28x28"]
```

**Nội dung:**

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),                      # anh -> tensor [0, 1]
    transforms.Normalize((0.1307,), (0.3081,))  # chuan hoa quanh 0
])

train_set = datasets.MNIST("./data", train=True, download=True,
                           transform=transform)
test_set = datasets.MNIST("./data", train=False, download=True,
                          transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)
```

Vì sao hai loader khác nhau:

| Loader | `batch_size` | `shuffle` | Lý do                                                                             |
| ------ | ------------ | --------- | --------------------------------------------------------------------------------- |
| train  | 64           | `True`    | Trộn thứ tự mỗi epoch để model không học theo thứ tự ảnh                          |
| test   | 1000         | `False`   | Chỉ chấm điểm, không có gradient nên batch lớn cho nhanh; thứ tự không quan trọng |

`train_set` và `train_loader` là hai tầng khác nhau, đừng nhầm:

```text
train_set    (Dataset)    ->  "kho chứa" 60.000 cặp (ảnh, nhãn)
train_loader (DataLoader) ->  "xe đẩy" lấy data ra từng batch 64 ảnh
```

|                | `train_set`                          | `train_loader`                            |
| -------------- | ------------------------------------ | ----------------------------------------- |
| Là gì          | Toàn bộ dataset, truy cập theo index | Wrapper quanh dataset, phát ra từng batch |
| Lấy 1 mẫu      | `train_set[0]` → `(ảnh, nhãn)`       | không index được, phải `next(iter(...))`  |
| Lấy nhiều mẫu  | `train_set[i]` từng cái một          | `for` → mỗi vòng ra `(64 ảnh, 64 nhãn)`   |
| Áp transform   | có, mỗi lần `__getitem__`            | gián tiếp (nó gọi dataset bên dưới)       |
| Shuffle, batch | không                                | có: `batch_size`, `shuffle`               |

DataLoader không chứa data: mỗi lần duyệt nó gọi `train_set[i]` bên dưới rồi xếp kết quả thành tensor batch. Nên `train_set` dùng để inspect từng ảnh lẻ, còn train luôn đi qua `train_loader` vì model cần input 4 chiều `[N, C, H, W]`.

> [!NOTE]
> `0.1307` và `0.3081` là mean và std đã được thống kê sẵn trên toàn bộ 60.000 ảnh train của MNIST, không phải số tự chọn. Chúng nằm trong tuple 1 phần tử vì `Normalize` nhận mean/std theo từng kênh màu: ảnh xám có 1 kênh, ảnh màu RGB sẽ là tuple 3 phần tử.

`download=True` tải 4 file dữ liệu gốc về `./data/MNIST/raw`, mỗi file có bản nén `.gz` và bản đã giải nén:

| File                      | Nội dung                              |
| ------------------------- | ------------------------------------- |
| `train-images-idx3-ubyte` | 60.000 ảnh train, mỗi ảnh 28x28 pixel |
| `train-labels-idx1-ubyte` | 60.000 nhãn tương ứng (số 0-9)        |
| `t10k-images-idx3-ubyte`  | 10.000 ảnh test                       |
| `t10k-labels-idx1-ubyte`  | 10.000 nhãn test                      |

Giải mã tên file: `t10k` = "test 10k"; `idx1`/`idx3` là định dạng nhị phân IDX của MNIST (`idx1` là vector 1 chiều cho nhãn, `idx3` là mảng 3 chiều số ảnh x 28 x 28); `ubyte` = unsigned byte, mỗi pixel/nhãn là 1 byte giá trị 0-255. Kiểm chứng bằng dung lượng: `train-images` nặng đúng 47.040.016 bytes = 16 bytes header + 60.000 x 28 x 28 pixel.

Hai bộ train/test nằm trong 2 file riêng biệt nên **không overlap lẫn nhau**: cờ `train=True/False` chỉ chọn đọc file nào, không phải tự split từ một file chung. Vì sao phải tách biệt xem [Lý thuyết](./01-ly-thuyet).

> [!TIP]
> Chạy lần đầu cần mạng để tải dữ liệu (~11 MB). Từ lần sau, `download=True` tự bỏ qua vì file đã có sẵn trong `./data`.

Xem một batch:

```python
import matplotlib.pyplot as plt

images, labels = next(iter(train_loader))
print(images.shape)   # [64, 1, 28, 28]

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i, 0], cmap="gray")
    ax.set_title(int(labels[i]))
    ax.axis("off")
plt.show()
```

Shape `[64, 1, 28, 28]` đọc theo quy ước NCHW của PyTorch: 64 ảnh trong batch, 1 kênh xám, 28x28 pixel. `images[i, 0]` bỏ chiều kênh vì `imshow` chỉ cần ma trận 2D. Chi tiết xem mục Tensor trong [Lý thuyết](./01-ly-thuyet).

**Check:**

- `len(train_set)` = 60000, `len(test_set)` = 10000.
- `images.shape` → `[64, 1, 28, 28]`.
- Cửa sổ matplotlib hiện 16 chữ số trắng trên nền đen, nhãn phía trên khớp với hình. ==Nếu nhãn lệch hình, dữ liệu đang bị sai.==

## File 03: `03-model.py` - định nghĩa model

**Mục tiêu:** viết kiến trúc CNN và chắc chắn forward chạy được. File này không cần load data.

```mermaid
flowchart LR
    A["Input<br />1x28x28"] --> B["features<br />Conv, ReLU, Pool x2"]
    B --> C["64x5x5"]
    C --> D["classifier<br />Flatten, Linear x2"]
    D --> E["10 điểm số"]
```

**Nội dung:**

```python
import torch
import torch.nn as nn


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),   # 1x28x28 -> 32x26x26
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> 32x13x13
            nn.Conv2d(32, 64, kernel_size=3),  # -> 64x11x11
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> 64x5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                       # -> 1600
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
```

Sanity check ở cuối file:

```python
model = DigitCNN()
print(model)                                       # xem kiến trúc
x = torch.randn(1, 1, 28, 28)
print(model(x).shape)                              # [1, 10]
print(sum(p.numel() for p in model.parameters()))  # 225034
```

**Check:** output shape `[1, 10]` = 10 logit cho 10 chữ số. Nếu shape sai thì lỗi ở `Flatten`/`Linear`, sửa trước khi đi tiếp.

> [!TIP]
> Số tham số tính tay: $320 + 18.496 + 204.928 + 1.290 = 225.034$. Nếu in ra khác con số này, bạn đã sửa kiến trúc ở đâu đó. Cách tính từng tầng xem [Lý thuyết](./01-ly-thuyet).

> [!CAUTION]
> Nếu đổi kernel, thêm/bớt tầng conv hoặc pool, phải tính lại số đầu vào của `nn.Linear(64 * 5 * 5, 128)`. Sai là gặp ngay lỗi `mat1 and mat2 shapes cannot be multiplied`. Cách nhanh nhất: `print(model.features(x).shape)`.

## File 04: `04-train.py` - train và lưu weights

**Mục tiêu:** file "to" nhất, ghép data + model + train loop.

```mermaid
flowchart TD
    A["Lấy batch từ train_loader"] --> B["outputs = model(images)"]
    B --> C["loss = criterion(outputs, labels)"]
    C --> D["optimizer.zero_grad()"]
    D --> E["loss.backward()"]
    E --> F["optimizer.step()"]
    F --> A
```

**Nội dung:**

1. Lặp lại phần transform + DataLoader (từ file 02) và class `DigitCNN` (từ file 03).
2. Chọn device: copy logic từ file 01, nhưng **khuyên dùng `cpu`**. MNIST nhỏ, CPU train ~1 phút, và `mps` từng crash với torch mới trên macOS.
3. Phần lõi:

```python
model = DigitCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 3
for epoch in range(num_epochs):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += labels.size(0)

    print(f"Epoch {epoch + 1}/{num_epochs} | "
          f"loss {total_loss / seen:.4f} | "
          f"train acc {correct / seen:.4f}")

torch.save(model.state_dict(), "mnist_cnn.pt")
```

**Kỳ vọng:** loss giảm dần, train accuracy ~98-99% sau 3 epoch. Ví dụ đầu ra hợp lý:

```text
Epoch 1/3 | loss 0.1700 | train acc 0.9480
Epoch 2/3 | loss 0.0500 | train acc 0.9850
Epoch 3/3 | loss 0.0350 | train acc 0.9890
```

(Con số của bạn sẽ lệch chút do khởi tạo ngẫu nhiên.)

> [!NOTE]
> `.to(device)` phải áp cho cả model lẫn dữ liệu, ==hai bên phải ở cùng thiết bị==. `model.train()` bật chế độ huấn luyện, `model.eval()` dùng khi đánh giá.

| Dấu hiệu                                  | Nguyên nhân thường gặp                     | Cách xử lý                                   |
| ----------------------------------------- | ------------------------------------------ | -------------------------------------------- |
| Loss không giảm, acc ~10%                 | `lr` quá lớn, hoặc quên `zero_grad`/`step` | Đưa `lr` về `0.001`, kiểm tra 3 dòng cốt lõi |
| Loss thành `nan`                          | `lr` quá lớn                               | Giảm `lr` 10 lần                             |
| `Expected all tensors on the same device` | Model và dữ liệu khác device               | Thêm `.to(device)` cho cả hai                |
| Chạy rất chậm                             | Dùng CPU yếu hoặc `batch_size` quá nhỏ     | Tăng `batch_size`, hoặc dùng `mps`/`cuda`    |

> [!WARNING]
> Đừng bỏ `optimizer.zero_grad()`. Thiếu dòng này, gradient của các batch cộng dồn vào nhau và loss dao động hoặc tăng dần.

> [!TIP]
> Bốn dòng `outputs → loss → zero_grad → backward → step` là khuôn mẫu của **mọi** training loop PyTorch, từ MNIST đến mô hình ngôn ngữ lớn. ==Thuộc lòng nó là đủ.==

**Check:** loss giảm dần, train acc ~0.98, file `mnist_cnn.pt` (~0.9 MB) xuất hiện cạnh script. Nếu acc kẹt ~0.10 thì model không học được, xem lại forward và nhãn.

## File 05: `05-eval.py` - đánh giá trên test set

**Mục tiêu:** chấm điểm model trên 10.000 ảnh chưa thấy.

**Nội dung:**

1. Lặp lại transform + `test_loader` + class `DigitCNN`.
2. Load weights:

```python
model = DigitCNN()
model.load_state_dict(torch.load("mnist_cnn.pt", weights_only=True))
```

3. Chấm điểm và vẽ confusion matrix:

```python
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in test_loader:
        preds = model(images.to(device)).argmax(1).cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

from sklearn.metrics import accuracy_score, confusion_matrix, \
    ConfusionMatrixDisplay

print("Test acc:", accuracy_score(all_labels, all_preds))

cm = confusion_matrix(all_labels, all_preds)
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.show()
```

> [!NOTE]
> `model.eval()` + `torch.no_grad()` là cặp đi cùng nhau: cái đầu chuyển model sang chế độ đánh giá, cái sau tắt tính gradient để nhanh hơn và tiết kiệm bộ nhớ.

**Cách đọc confusion matrix:** hàng là nhãn đúng, cột là nhãn model đoán. Đường chéo là số lần đoán đúng, ô ngoài đường chéo là các cặp bị nhầm. Hãy tìm ô ngoài đường chéo ==sáng nhất==, thường là 4↔9 hoặc 3↔5.

Xem trực tiếp các mẫu sai:

```python
wrong_imgs, wrong_p, wrong_l = [], [], []
with torch.no_grad():
    for images, labels in test_loader:
        preds = model(images.to(device)).argmax(1).cpu()
        mask = preds != labels
        wrong_imgs.extend(images[mask])
        wrong_p.extend(preds[mask].tolist())
        wrong_l.extend(labels[mask].tolist())
        if len(wrong_imgs) >= 16:
            break

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i, ax in enumerate(axes.flat):
    ax.imshow(wrong_imgs[i][0], cmap="gray")
    ax.set_title(f"doan {wrong_p[i]}, dung {wrong_l[i]}")
    ax.axis("off")
plt.show()
```

> [!TIP]
> Nhìn các ảnh sai, bạn sẽ thấy nhiều ảnh chính con người cũng đọc nhầm. Đó là dấu hiệu model đã ==gần chạm giới hạn của dữ liệu==, không phải lỗi code.

Lấy độ tin cậy bằng softmax:

```python
probs = torch.softmax(model(image), dim=1)
conf, pred = probs.max(1)
```

**Check:** `Test acc` ~0.98-0.99. Chữ số nào thấp bất thường thường là 4, 5, 9 (dễ nhầm cặp 4↔9, 5↔3).

## File 06: `06-predict.py` - predict ảnh tự vẽ (tùy chọn)

**Mục tiêu:** khép kín pipeline train → lưu → load → inference. Viết một chữ số ra giấy, chụp lại, rồi tiền xử lý cho giống MNIST (xám, 28x28, nền đen chữ trắng, canh giữa):

```mermaid
flowchart LR
    A["Ảnh gốc"] --> B["Xám + Otsu<br />THRESH_BINARY_INV"]
    B --> C["boundingRect<br />cắt sát chữ"]
    C --> D["Pad thành<br />ô vuông"]
    D --> E["Resize 28x28"]
    E --> F["Normalize<br />+ unsqueeze"]
    F --> G["Model + softmax"]
```

**Nội dung:**

1. Load `DigitCNN` + weights như file 05.
2. Thêm hai hàm tiền xử lý và predict:

```python
import cv2
import numpy as np
import torch

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def preprocess(img, invert="auto", pad=20):
    """BGR ndarray -> 28x28 uint8 giong MNIST (net trang, nen den)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if invert == "always" or (invert == "auto" and (binary > 0).mean() > 0.5):
        binary = cv2.bitwise_not(binary)
    coords = cv2.findNonZero(binary)
    if coords is None:                       # anh trong: bao loi mem
        return cv2.resize(binary, (28, 28))
    x, y, w, h = cv2.boundingRect(coords)
    digit = binary[y:y + h, x:x + w]
    side = max(w, h) + pad
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h,
           (side - w) // 2:(side - w) // 2 + w] = digit
    return cv2.resize(canvas, (28, 28))


def predict(model, img28):
    """28x28 uint8 -> top-3 [{'label': '7', 'prob': 0.98}, ...]."""
    x = torch.tensor(img28, dtype=torch.float32).div(255)
    x = (x - MNIST_MEAN) / MNIST_STD
    with torch.no_grad():
        probs = torch.softmax(model(x[None, None]), dim=1)[0]
    top = probs.topk(3)
    return [{"label": str(int(i)), "prob": round(float(p), 4)}
            for p, i in zip(top.values, top.indices)]
```

3. Đọc ảnh chụp bằng `cv2.imread`, qua `preprocess` rồi `predict`, in top-3.

Các điểm đáng chú ý trong `preprocess`:

- **`THRESH_BINARY_INV` + `invert`:** đảo màu nét chữ đen trên giấy trắng thành nét trắng trên nền đen giống MNIST. Chế độ `auto` tự đảo khi phần trắng chiếm quá nửa ảnh, an toàn cho cả ảnh đã đúng chiều.
- **`THRESH_OTSU`:** tự chọn ngưỡng, không cần đoán số.
- **Pad thành ô vuông:** giữ đúng tỉ lệ chữ, nếu resize thẳng từ hình chữ nhật chữ sẽ bị méo.
- **`x[None, None]`:** thêm chiều batch và chiều kênh, model luôn cần `(N, C, H, W)` dù chỉ có 1 ảnh 1 kênh.

> [!WARNING]
> Normalize lúc inference phải dùng đúng `MNIST_MEAN`/`MNIST_STD` đã train. Đây chính là domain shift: model chỉ giỏi trên dữ liệu ==trông giống dữ liệu nó đã học==.

**Check:** predict đúng nhãn, prob cao. Lỗi hay gặp: quên normalize ảnh input, hoặc quên thêm chiều batch.

---

## Test model bằng CV Playground (Docker)

Sau khi có `mnist_cnn.pt`, bạn có thể xem model hoạt động trên giao diện web mà không cần tự viết app. **CV Playground** là web app đóng gói sẵn thành Docker image: nó không phải nơi để code, mà là nơi ==test output của quá trình học==. Image có sẵn task `p2-digit` (upload ảnh chữ số → xem chính ảnh 28x28 model nhìn thấy + top-3 dự đoán) kèm weights mặc định; mount thư mục chứa `mnist_cnn.pt` của bạn vào là app dùng model bạn vừa train.

```mermaid
flowchart LR
    A["docker pull<br />image"] --> B["docker run<br />mount .pt vào /models"]
    B --> C["localhost:8000<br />task p2-digit"]
    C --> D["Upload ảnh<br />xem top-3"]
```

**Bước 1:** pull image về (chỉ cần lần đầu):

```bash
docker pull ghcr.io/drilabs-org/cv-from-scratch/cv-playground:latest
```

**Bước 2:** chạy container, mount thư mục chứa file `.pt`. Chạy lệnh này từ thư mục practice (nơi vừa sinh ra `mnist_cnn.pt`):

```bash
docker run --rm -p 8000:8000 \
  --mount "type=bind,src=$PWD,dst=/models,readonly" \
  -e CV_MODELS_DIR=/models \
  ghcr.io/drilabs-org/cv-from-scratch/cv-playground:latest
```

**Bước 3:** mở http://localhost:8000, chọn task `p2-digit`, upload ảnh chữ số tự chụp. Kết quả gồm ảnh đã tiền xử lý và top-3 kèm xác suất.

Cơ chế cần hiểu:

- App ưu tiên `<CV_MODELS_DIR>/mnist_cnn.pt`. Nếu chưa cấu hình hoặc file chưa tồn tại, task `p2-digit` tự dùng weights mặc định đi kèm image và UI báo rõ đang dùng model nào.
- File `.pt` phải là `state_dict` của đúng kiến trúc `DigitCNN` (10 đầu ra) và train với cùng `MNIST_MEAN`/`MNIST_STD`. Đổi kiến trúc dù một con số là weights cũ vứt đi, phải train lại.
- Model chỉ nạp ở lần gọi đầu rồi cache; sau khi thay file `.pt`, restart container để nạp weights mới.
- Tiền xử lý bên trong container làm y hệt file 06 của bạn, và task trả về **chính ảnh 28x28 model nhìn thấy** (phóng to), nên khi đoán sai bạn nhìn ngay được tiền xử lý đúng hay chưa.

| Triệu chứng                     | Nguyên nhân                               | Cách sửa                                                                           |
| ------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------- |
| UI báo đang dùng model mặc định | Sai thư mục mount hoặc sai tên file       | File phải tên đúng `mnist_cnn.pt`, nằm trực tiếp trong thư mục mount vào `/models` |
| Đoán sai, conf cao              | Sai polarity, nền trắng chữ đen           | Ảnh 28x28 trả về phải là nét sáng/nền tối; thử `invert = always`                   |
| Conf thấp                       | Chữ nhỏ, lệch góc                         | Crop sát + tăng `pad`                                                              |
| Kết quả thất thường             | Ánh sáng, nét khác MNIST                  | Viết nét đậm, chụp đủ sáng                                                         |
| App báo lỗi load model          | File `.pt` hỏng hoặc kiến trúc không khớp | Train lại đúng `DigitCNN` ở file 03-04                                             |

> [!TIP]
> 90% lỗi suy luận nằm ở ==tiền xử lý== chứ không ở model. Task này đã trả ảnh 28x28 về UI nên bạn luôn nhìn được chính xác thứ đưa vào model mà không cần `imshow`.

## Bài tập

Sắp xếp theo độ khó tăng dần:

| #   | Bài tập                                                                                 | Mục đích                                                 | Gợi ý                                                                                                                                            |
| --- | --------------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Train với `lr=0.1` và `lr=0.00001`, quan sát loss                                       | Hiểu vai trò learning rate                               | Chỉ đổi một tham số                                                                                                                              |
| 2   | Vẽ đồ thị loss theo epoch                                                               | Biết theo dõi training                                   | Lưu loss mỗi epoch vào list, `plt.plot`                                                                                                          |
| 3   | Tính accuracy riêng từng chữ số, chữ nào khó nhất?                                      | Phân tích lỗi                                            | Dùng đường chéo chia tổng hàng của confusion matrix                                                                                              |
| 4   | Thêm `nn.Dropout(0.25)` trước tầng linear cuối, so sánh overfitting                     | Làm quen regularization                                  | So khoảng cách train acc và test acc                                                                                                             |
| 5   | Train trên EMNIST (`split="letters"`) để nhận diện chữ cái                              | Tự áp dụng sang bài toán mới                             | Tầng cuối đổi số neuron cho khớp số lớp                                                                                                          |
| 6   | Train Fashion-MNIST bằng đúng `DigitCNN`, lưu `.pt` rồi mount vào CV Playground để test | Đưa model thứ hai qua cùng pipeline train → `.pt` → test | Đổi `datasets.MNIST` thành `datasets.FashionMNIST`, giữ nguyên kiến trúc; nhận xét nhãn web hiển thị vẫn là số 0-9 dù thực chất là class áo quần |

## Checklist tự đánh giá

- [ ] Vai trò Dataset, DataLoader, batch, shuffle.
- [ ] 3 loại tầng CNN và chức năng từng loại.
- [ ] 5 dòng cốt lõi của training loop.
- [ ] Train acc vs test acc, overfitting là gì.
- [ ] Vì sao phải tiền xử lý ảnh tự vẽ, domain shift là gì.
- [ ] File `.pt` chứa gì, vì sao cần code kiến trúc đi kèm khi load lại.
- [ ] Chạy được CV Playground bằng Docker và test model tự train qua task `p2-digit`.

## Cheatsheet

| Việc cần làm                  | Đoạn code                                                                    |
| ----------------------------- | ---------------------------------------------------------------------------- |
| Chọn device                   | `cuda` → `mps` → `cpu`                                                       |
| Xem shape một batch           | `images, labels = next(iter(train_loader))`                                  |
| Chuyển sang chế độ train/eval | `model.train()` / `model.eval()`                                             |
| Tắt gradient khi đánh giá     | `with torch.no_grad():`                                                      |
| Lấy lớp dự đoán               | `outputs.argmax(1)`                                                          |
| Lấy xác suất                  | `torch.softmax(outputs, dim=1)`                                              |
| Lưu / nạp trọng số            | `torch.save(model.state_dict(), p)` / `model.load_state_dict(torch.load(p))` |
| Ảnh đơn lẻ vào model          | `transform(img).unsqueeze(0)`                                                |

## Tiếp theo

- [Training model: hiểu trọn quá trình huấn luyện](./03-training-model)
- [Ôn tập và tự kiểm tra](./04-on-tap)
- [Project 3: Nhận diện biển báo giao thông](../03-bien-bao-giao-thong/01-ly-thuyet)
