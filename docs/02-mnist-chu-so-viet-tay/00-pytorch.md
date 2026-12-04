---
title: "PyTorch cơ bản: đủ dùng cho Project 2"
description: "Phần PyTorch tối thiểu để đọc hiểu code MNIST: tensor, nn.Module và forward, layer, DataLoader, loss, optimizer và training loop."
---

# PyTorch cơ bản: đủ dùng cho Project 2

Trang này dạy ==phần PyTorch tối thiểu để đọc được 4 file practice== (`01-check_env.py` đến `04-train.py`) mà không bị ngợp. Mỗi khái niệm đều gắn với dòng code thật bạn sẽ gặp, không học lan man.

> [!NOTE]
> **Đọc nhanh trong 1 phút:** PyTorch có 2 trụ cột: **Tensor** (mảng số giống NumPy, chạy được trên GPU và tự tính đạo hàm) và **nn.Module** (cách đóng gói model). Model nhận tensor vào, trả ra **logits**, loss đo độ sai, optimizer chỉnh weights. Cứ thế lặp.

## PyTorch là gì

PyTorch là thư viện deep learning của Meta. Nó cho bạn 2 thứ:

- **Tensor:** mảng nhiều chiều giống `numpy.ndarray`, nhưng chạy được trên GPU và ghi nhớ phép tính để tự tính đạo hàm (autograd).
- **nn.Module:** class cha cho mọi model/layer. Model của bạn chỉ là một đống `Module` lồng nhau.

Nếu bạn đã quen NumPy ở Project 1, bảng dịch sau giúp lẹ hơn nhiều:

| NumPy | PyTorch | Ý nghĩa |
| --- | --- | --- |
| `np.array([[1,2],[3,4]])` | `torch.tensor([[1,2],[3,4]])` | tạo mảng |
| `np.random.randn(2,3)` | `torch.randn(2,3)` | mảng random |
| `a.shape` | `a.shape` | hình dạng, giống hệt |
| `a.dtype` | `a.dtype` | kiểu dữ liệu (`float32`, `int64`...) |
| `a.argmax(axis=1)` | `a.argmax(1)` | vị trí lớn nhất theo chiều 1 |
| `a.sum()` | `a.sum()` | tổng, vẫn là tensor 0 chiều |
| *(lấy số thường ra)* | `a.item()` | tensor scalar → số Python |

> [!NOTE]
> **Ý chính:** Code PyTorch trông giống NumPy đến 80%. Khác biệt lớn nhất: mọi phép tính trên tensor đều được ghi lại để `backward()` tính gradient sau.

## Tensor và shape

Tensor là một bảng số nhiều chiều. **`shape` quan trọng hơn mọi thứ khác** vì hầu hết lỗi khi train là lỗi sai shape.

```python
import torch

x = torch.randn(64, 1, 28, 28)   # batch 64 ảnh xám 28x28
x.shape                          # torch.Size([64, 1, 28, 28])
x[0].shape                       # [1, 28, 28] một ảnh
x[0, 0, 0, 0]                    # 1 pixel, vẫn là tensor
x[0, 0, 0, 0].item()             # lấy ra số float thường
```

Hai layout hay gặp, dễ nhầm nhất:

| Nguồn | Layout | Ý nghĩa |
| --- | --- | --- |
| OpenCV / NumPy | `(H, W, C)` | height, width, channel |
| PyTorch | `(N, C, H, W)` | batch, channel, height, width |

Vì vậy ảnh MNIST vào model là `[64, 1, 28, 28]` chứ không phải `[64, 28, 28, 1]`.

Vài hàm sẽ gặp trong `04-train.py`:

```python
outputs = torch.randn(64, 10)
outputs.argmax(1)        # [64] lớp có giá trị lớn nhất của mỗi ảnh
(outputs.argmax(1) == labels).sum().item()   # đếm số đoán đúng
```

## Device: cpu hay gpu

Tensor và model sống trên một "device". Hai tensor muốn tính với nhau phải **cùng device**.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = DigitCNN().to(device)        # đưa model sang device
images = images.to(device)           # đưa dữ liệu sang device
```

Mac có thêm `"mps"` (GPU của Apple Silicon) nhưng project này bỏ qua vì từng crash; MNIST nhỏ nên CPU train xong trong khoảng một phút.

## nn.Module và forward

Mọi model trong PyTorch là một class kế thừa `nn.Module`, và chỉ cần viết đúng 2 hàm:

```python
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(...)    # khai báo layer ở đây
        self.classifier = nn.Sequential(...)

    def forward(self, x):
        return self.classifier(self.features(x))
```

- **`__init__`:** khai báo các layer. Lớp nào gán vào `self.` sẽ tự động được theo dõi: `model.parameters()` trả về toàn bộ trọng số của nó.
- **`forward`:** định nghĩa dữ liệu chảy qua layer theo thứ tự nào.

Điểm hay gây thắc mắc: **không ai gọi `forward` bằng tên cả.** Khi viết `model(images)`, Python chạy `model.__call__(images)` và `__call__` của `nn.Module` tự gọi `self.forward(images)` (kèm thêm các hook phục vụ debug, quantization...). Vì vậy luôn viết `model(x)`, đừng gọi `model.forward(x)` trực tiếp.

```mermaid
flowchart LR
    A["model(images)"] --> B["nn.Module.__call__<br />hooks + gọi forward"]
    B --> C["forward(x)<br />code bạn viết"]
    C --> D["outputs [64, 10]"]
```

`def`, `self`, `class` là cú pháp Python thuần; cái thuộc về PyTorch chỉ là **quy ước tên `forward`** và việc kế thừa `nn.Module`.

## Các layer hay gặp

`DigitCNN` chỉ dùng 6 loại layer:

| Layer | Làm gì | Trong `DigitCNN` |
| --- | --- | --- |
| `nn.Conv2d(in, out, k)` | trượt cửa sổ `k x k` tìm mẫu cục bộ | `1->32`, `32->64`, k=3 |
| `nn.ReLU()` | âm thành 0, dương giữ nguyên (phi tuyến) | sau mỗi conv |
| `nn.MaxPool2d(2)` | lấy max mỗi ô 2x2, nén kích thước một nửa | sau mỗi conv |
| `nn.Flatten()` | duỗi `[64,5,5]` thành `[1600]` | trước Linear |
| `nn.Linear(in, out)` | nhân ma trận `y = Wx + b` | `1600->128`, `128->10` |
| `nn.Sequential(...)` | xếp layer nối tiếp, chạy lần lượt | cả 2 khối |

Đọc shape qua từng tầng (một ảnh, bỏ chiều batch cho gọn):

```text
1x28x28 -> Conv2d(1,32,3)  -> 32x26x26   (28-3+1 = 26)
        -> MaxPool2d(2)    -> 32x13x13
        -> Conv2d(32,64,3) -> 64x11x11
        -> MaxPool2d(2)    -> 64x5x5
        -> Flatten         -> 1600
        -> Linear(1600,128)-> 128
        -> Linear(128,10)  -> 10 logits
```

> [!TIP]
> Mẹo đọc nhanh: conv 3x3 không padding thì cạnh mất 2 (trừ `k-1`), pool 2x2 thì chia đôi. Không cần nhớ công thức, chỉ cần biết shape thay đổi ở đâu.

## Dataset, transform và DataLoader

Ba thứ này trả lời câu hỏi "dữ liệu đi vào model thế nào":

```python
transform = transforms.Compose([
    transforms.ToTensor(),                    # PIL -> tensor, pixel [0,255] -> [0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # (x - mean) / std
])
train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
```

- **`datasets.MNIST`:** tải và đọc dataset sẵn có, mỗi phần tử là cặp `(ảnh, nhãn)`.
- **`transform`:** hàm chạy trên từng ảnh khi lấy ra. `ToTensor` đổi PIL Image thành tensor `[1,28,28]` với pixel về `[0,1]`; `Normalize` đưa về quanh 0 giúp model học dễ hơn.
- **`DataLoader`:** gom dataset thành từng batch, xáo trộn (`shuffle`), trả về iterator để `for images, labels in train_loader`.

Ba từ cần phân biệt ngay từ đầu:

| Thuật ngữ | Nghĩa | Với MNIST train |
| --- | --- | --- |
| **batch** | nhóm ảnh xử lý cùng lúc | 64 ảnh |
| **iteration** | một lần lặp = một lần cập nhật weights | 60000/64 ≈ 938 lần/epoch |
| **epoch** | duyệt hết tập train một lần | code chạy 3 epoch |

Batch cuối chỉ có 32 ảnh (60000 không chia hết cho 64), nên code đếm `total` bằng `labels.size(0)` chứ không ghi cứng 64.

## Logits, loss và CrossEntropyLoss

Kết quả `outputs = model(images)` là **logits**: shape `[64, 10]`, mỗi hàng 10 số thực bất kỳ (âm, dương, vượt quá 1 đều được).

```text
outputs[0] = [0.3, -1.2, 5.7, 0.1, ..., -0.4]
                    ^
                    lớp 2 lớn nhất -> model đoán "2"
```

- Logits **không phải xác suất**. Muốn xác suất phải qua `softmax(outputs, dim=1)`, và chỉ cần lúc suy luận.
- `nn.CrossEntropyLoss()` **nhận logits trực tiếp** vì nó đã gồm softmax + NLL bên trong. Đừng softmax trước khi đưa vào.
- Kết quả là **tensor scalar**: `tensor(2.3125)` - trung bình độ sai của 64 ảnh (mặc định `reduction='mean'`). `.item()` lấy ra số thường.
- Model mới khởi tạo random thì loss ≈ `ln(10) ≈ 2.30` (đoán mò 10 lớp). Sau vài epoch phải tụt xuống dưới 0.1.

## Autograd và optimizer

Đây là phần "phép màu" của PyTorch. Ba dòng kinh điển trong mọi training loop:

```python
optimizer.zero_grad()   # xóa gradient cũ
loss.backward()         # tính gradient mới
optimizer.step()        # cập nhật weights
```

- **`loss.backward()`:** tính đạo hàm của loss theo **mọi** weight trong model (~421k tham số), đổ kết quả vào `param.grad` của từng param.
- **`optimizer.zero_grad()`:** PyTorch **cộng dồn** gradient chứ không tự reset. Không xóa thì gradient batch này cộng vào batch trước, model học sai hướng.
- **`optimizer.step()`:** đọc `.grad` và chỉnh weights. SGD thuần làm `w = w - lr * grad`; `Adam` (code đang dùng, `lr=1e-3`) là bản tinh chỉnh hơn, tự điều chỉnh learning rate cho từng tham số.

```mermaid
flowchart LR
    A["forward<br />model(images)"] --> B["loss<br />criterion(outputs, labels)"]
    B --> C["zero_grad<br />xóa grad cũ"]
    C --> D["backward<br />đổ grad vào param.grad"]
    D --> E["step<br />chỉnh weights"]
    E --> A
```

## Chế độ train/eval và lưu weights

- **`model.train()` / `model.eval()`:** bật/tắt chế độ huấn luyện. Với `DigitCNN` hiện tại hai chế độ giống nhau, nhưng với mạng có `Dropout`/`BatchNorm` chúng khác nhau thật. Thói quen: gọi `model.train()` đầu mỗi epoch, `model.eval()` khi đánh giá.
- **`torch.save(model.state_dict(), "mnist_cnn.pt")`:** `state_dict` là dict `{tên_layer: tensor weights}`. Chỉ lưu weights, không lưu kiến trúc; dùng lại thì dựng `DigitCNN()` rồi `load_state_dict`.

## Đọc lại training loop

Giờ đọc đoạn này trong `04-train.py` sẽ thấy mỗi dòng thuộc về một khái niệm ở trên:

```python
for epoch in range(num_epochs):            # epoch: duyệt hết tập train
    model.train()                          # bật chế độ train
    for images, labels in train_loader:    # iteration: mỗi batch 64 ảnh
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)            # forward -> logits [64, 10]
        loss = criterion(outputs, labels)  # scalar: độ sai trung bình batch
        optimizer.zero_grad()              # xóa grad cũ (vì cộng dồn)
        loss.backward()                    # grad mới -> param.grad
        optimizer.step()                   # chỉnh weights theo grad

        running_loss += loss.item() * images.size(0)      # tích lũy tổng loss
        correct += (outputs.argmax(1) == labels).sum().item()  # đếm đoán đúng
        total += labels.size(0)                             # đếm số ảnh
```

## Flashcard tự kiểm tra

Bấm vào thẻ để lật, bấm hai bên để chuyển thẻ. Tự trả lời trước khi lật.

```flashcard
[
  {"front": "Tensor khác mảng NumPy ở điểm nào?", "back": "2 điểm: chạy được trên **GPU** và **ghi nhớ phép tính** để `backward()` tính đạo hàm. API (shape, dtype, argmax...) gần như giống hệt."},
  {"front": "Shape `[64, 1, 28, 28]` đọc thế nào?", "back": "Layout **NCHW**: 64 ảnh một batch, 1 kênh (ảnh xám), cao 28, rộng 28. NumPy/OpenCV thì dùng `(H, W, C)`."},
  {"front": "`.item()` dùng để làm gì?", "back": "Lấy **số Python thường** ra khỏi tensor scalar. Ví dụ `loss.item()` trả về `2.3125` chứ không phải `tensor(2.3125)`."},
  {"front": "Khai báo layer ở đâu, định nghĩa luồng dữ liệu ở đâu?", "back": "Khai báo trong `__init__` (gán vào `self.`), luồng dữ liệu trong `forward(self, x)`."},
  {"front": "Vì sao viết `model(images)` mà không thấy ai gọi `forward`?", "back": "`model(images)` chạy `__call__` của `nn.Module`, và `__call__` tự gọi `forward` (kèm hook). Gọi `model.forward(x)` trực tiếp sẽ bỏ qua hook."},
  {"front": "Muốn hai tensor tính với nhau thì cần điều kiện gì?", "back": "Phải **cùng device** (cpu/cuda) và **shape tương thích**. Lỗi hay gặp: model trên cuda mà images vẫn trên cpu."},
  {"front": "`nn.Sequential` làm gì?", "back": "Xếp các layer nối tiếp: output tầng trước là input tầng sau, chạy theo đúng thứ tự khai báo."},
  {"front": "`transforms.ToTensor()` và `Normalize` làm gì?", "back": "`ToTensor`: PIL Image → tensor, pixel `[0,255]` → `[0,1]`. `Normalize`: `(x - mean) / std` đưa giá trị về quanh 0."},
  {"front": "batch, iteration, epoch khác nhau thế nào?", "back": "**batch**: nhóm ảnh xử lý cùng lúc (64). **iteration**: một lần cập nhật weights. **epoch**: duyệt hết tập train một lần (~938 iteration với MNIST)."},
  {"front": "Logits có phải xác suất không?", "back": "**Không**. Là điểm thô, có thể âm/dương tùy ý. Muốn xác suất phải qua `softmax` (và chỉ cần lúc suy luận)."},
  {"front": "`CrossEntropyLoss` trả về cái gì, nhận đầu vào là gì?", "back": "Nhận **logits [64,10]** + **labels [64]**, trả về **tensor scalar** = trung bình loss của batch. Đã gồm softmax bên trong."},
  {"front": "Vì sao phải `optimizer.zero_grad()` mỗi vòng lặp?", "back": "PyTorch **cộng dồn** gradient vào `param.grad` mỗi lần `backward()`. Không xóa thì gradient các batch cộng chồng, model học sai."},
  {"front": "`loss.backward()` đổ kết quả vào đâu?", "back": "Vào `param.grad` của **mọi tham số** trong model. `optimizer.step()` sau đó đọc `.grad` để chỉnh weights."},
  {"front": "`state_dict` là gì?", "back": "Dict `{tên_layer: tensor weights}`. `torch.save` chỉ lưu weights, không lưu kiến trúc; dùng lại phải dựng model rồi `load_state_dict`."}
]
```

## Điền chỗ trống

Bấm vào ô để hiện đáp án.

```cloze
Một model PyTorch là class kế thừa {{c1::nn.Module}}, khai báo layer trong {{c2::__init__}} và định nghĩa luồng dữ liệu trong {{c3::forward}}. Gọi model thì viết {{c4::model(x)}} chứ không gọi `forward` trực tiếp.
```

```cloze
Đầu ra của model là {{c1::logits}} chưa qua {{c2::softmax}}. Loss của một batch là tensor {{c3::scalar}} bằng trung bình {{c4::cross-entropy}} của các ảnh trong batch.
```

```cloze
Chu trình cập nhật weights: {{c1::zero_grad}} xóa gradient cũ (vì PyTorch {{c2::cộng dồn}} gradient), {{c3::backward}} tính gradient mới đổ vào {{c4::param.grad}}, rồi {{c5::step}} chỉnh weights.
```

## Tiếp theo

Đã nắm được cú pháp rồi thì sang phần "vì sao":

- [Lý thuyết](./01-ly-thuyet): pipeline deep learning và vì sao CNN hoạt động.
- [Thực hành](./02-thuc-hanh): chạy từng file, tự sửa code để xem điều gì xảy ra.
