---
title: "Training model: hiểu trọn quá trình huấn luyện"
description: "Giải thích chậm rãi quá trình train model cho người mới: input gồm những gì, output nhận được gì, data lấy ở đâu, đọc kết quả thế nào, và hướng dẫn chạy train.py từng bước."
---

# Training model: hiểu trọn quá trình huấn luyện

Đây là lần đầu bạn train một model thật, nên tài liệu này đi chậm: giải thích training là cái gì, bỏ gì vào, lấy gì ra, đọc kết quả thế nào, rồi mới chạy `backend/app/cvlib/train.py` của CV Playground từng bước một. Khái niệm nền xem [Lý thuyết](./01-ly-thuyet), code mẫu xem [Thực hành](./guide).

# Phần 1: Hiểu quá trình train

## Train model nghĩa là gì

Hãy tưởng tượng bạn dạy một đứa trẻ nhận biết chữ số. Bạn không giải thích "số 7 là hai nét, một nét ngang một nét chéo". Bạn giơ lên từng tấm thẻ: "đây là số 7", "đây là số 3". Đứa trẻ đoán, sai thì bạn sửa, đúng thì thôi. Lặp lại vài nghìn lần, nó tự rút ra quy luật.

Train model y hệt vậy:

- **Tấm thẻ** = ảnh trong dataset, kèm nhãn đúng.
- **Đứa trẻ đoán** = model chạy forward, ra 10 con số.
- **Bạn sửa** = loss function đo mức sai, optimizer chỉnh weights.
- **Lặp lại vài nghìn lần** = training loop qua từng batch, nhiều epoch.

Điểm khác duy nhất: "đứa trẻ" của bạn ==chỉ là một cụm ~225.000 con số== (weights), và "sửa" là phép trừ gradient. Phần còn lại giống hệt.

## Input của một lần train

Train cần đủ 5 thứ, thiếu cái nào cũng không chạy:

| Thành phần | Trong project này | Vai trò |
|---|---|---|
| Dataset có nhãn | MNIST: 60.000 ảnh train | "Bộ thẻ" để học |
| Kiến trúc model | `DigitCNN` (~225k params) | Bộ khung chứa weights, khởi đầu là số random |
| Loss function | `CrossEntropyLoss` | Thước đo "sai bao nhiêu" |
| Optimizer | `Adam`, lr=0.001 | Cái tay chỉnh weights theo gradient |
| Hyperparameters | epochs=3, batch_size=64 | Các núm vặn bạn chọn bằng tay |

```mermaid
flowchart LR
    A["Dataset<br />60k ảnh + nhãn"] --> D["Training loop"]
    B["Model mới<br />weights random"] --> D
    C["Loss + Optimizer<br />+ hyperparams"] --> D
    D --> E["Weights đã học<br />mnist_cnn.pt"]
    D --> F["Con số đánh giá<br />loss, accuracy"]
```

Lưu ý quan trọng: model lúc khởi tạo là **random**. Nó đoán đúng ~10% (đoán mò trong 10 class). Toàn bộ "trí tuệ" của model sau khi train nằm trong weights được cập nhật dần, ==không có gì khác==.

## Output: train xong bạn cầm gì trong tay

### File weights (`.pt`)

`torch.save(model.state_dict(), "mnist_cnn.pt")` lưu ra một file ~0.9 MB. `state_dict` đơn giản là dictionary: tên tầng → tensor weights. Mở thử:

```python
state = torch.load("models/mnist_cnn.pt", weights_only=True)
print(list(state.keys()))  # ['features.0.weight', 'features.0.bias', ...]
```

> [!CAUTION]
> File `.pt` **không phải** model hoàn chỉnh, nó ==chỉ là đống số==. Muốn dùng phải có code kiến trúc khớp từng key (`DigitCNN` trong `cvlib/mnist.py`). Đổi kiến trúc dù chỉ một con số trong `nn.Linear(128, 10)` là file weights cũ vứt đi, phải train lại. Đây là lý do `load_model()` trong `mnist.py` luôn dựng `DigitCNN()` trước rồi mới `load_state_dict()`.

### Con số đánh giá

Train xong bạn có: loss cuối mỗi epoch, train accuracy, và quan trọng nhất là **test accuracy** trên 10.000 ảnh model chưa từng thấy. ==Con số này quyết định model dùng được hay không==, chứ không phải train accuracy.

## Vòng lặp train, phóng to từng dòng

Training loop chỉ có 5 dòng cốt lõi, lặp đi lặp lại:

```python
for images, labels in train_loader:    # 1 batch = 64 anh + 64 nhan dung
    outputs = model(images)            # forward: model doan, ra 10 so/anh
    loss = criterion(outputs, labels)  # loss: do muc sai
    optimizer.zero_grad()              # xoa gradient cu
    loss.backward()                    # tinh gradient: moi weight anh huong the nao toi loss
    optimizer.step()                   # cap nhat weights theo huong giam loss
```

![Vòng lặp huấn luyện PyTorch cho một batch: sáu bước đánh số từ chuyển dữ liệu sang thiết bị, forward ra 10 logit, tính loss bằng CrossEntropyLoss, xóa gradient cũ, backward tính đạo hàm, step cập nhật weights, rồi mũi tên quay lại lặp cho batch tiếp theo khoảng 938 lần mỗi epoch](./img/pytorch_training_loop.png)

Đếm cho vui: 60.000 ảnh / batch 64 ≈ **938 iterations mỗi epoch**, nhân 3 epoch ≈ **2.800 lần cập nhật weights**. ==Từ random lên ~99% chỉ sau chưa đầy 3 nghìn bước chỉnh==. Đây là lý do gradient descent đáng kinh ngạc.

Ba khái niệm hay nhầm:

- **Iteration (step):** một lần `optimizer.step()`, tức xử lý xong 1 batch.
- **Epoch:** duyệt hết 60.000 ảnh một lần = 938 iterations.
- **Batch:** nhóm ảnh xử lý cùng lúc. Batch 1 thì nhiễu, batch cả dataset thì chậm và tốn RAM; 64 là điểm cân bằng kinh điển.

## Mổ xẻ từng dòng trong train loop

Phiên bản đầy đủ trong `practices/00-practice/02-mnist/04-train.py` thêm vài dòng "kế toán" để in log. Đọc chậm từng cụm, kèm công thức toán tương ứng (phần chứng minh sâu xem [Lý thuyết](./01-ly-thuyet)):

```python
for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)

    outputs = model(images)                           # forward
    loss = criterion(outputs, labels)                 # đo mức sai
    optimizer.zero_grad()                             # xóa gradient cũ
    loss.backward()                                   # tính gradient
    optimizer.step()                                  # cập nhật weights

    running_loss += loss.item() * images.size(0)
    correct += (outputs.argmax(1) == labels).sum().item()
    total += labels.size(0)
```

### `for images, labels in train_loader` và `.to(device)`

`DataLoader` là một iterator: mỗi vòng lặp trả về **một batch**, không phải một ảnh:

- `images`: tensor float32, shape `[64, 1, 28, 28]` = (batch, kênh, cao, rộng), pixel đã normalize về quanh 0.
- `labels`: tensor int64, shape `[64]`, mỗi phần tử là số 0-9.

`shuffle=True` xáo trộn thứ tự ảnh mỗi epoch để model không học thuộc trình tự. `.to(device)` copy tensor sang bộ nhớ nơi model đang ở: ==model và data phải cùng device==, lệch nhau là lỗi `Expected all tensors to be on the same device` ngay.

Về mặt toán, một batch là ma trận $X \in \mathbb{R}^{64 \times 784}$ (mỗi dòng một ảnh duỗi phẳng) đi cùng vector nhãn $\mathbf{y} \in \{0,\dots,9\}^{64}$. Mọi phép tính sau đó áp dụng song song trên 64 dòng. Đây chính là lý do GPU nhanh: nó tính 64 ảnh cùng lúc thay vì tuần tự.

### `outputs = model(images)`: forward

Một dòng code nhưng bên trong là cả chuỗi phép nhân ma trận:

$$X \xrightarrow{\text{features}} \underbrace{\text{conv} \to \text{ReLU} \to \text{pool} \to \text{conv} \to \text{ReLU} \to \text{pool}}_{[64,\,1,\,28,\,28] \;\to\; [64,\,64,\,5,\,5]} \xrightarrow{\text{flatten}} [64, 1600] \xrightarrow{\text{classifier}} \underbrace{W_2\,\mathrm{ReLU}(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2}_{[64,\,10]}$$

Kết quả `outputs` có shape `[64, 10]`: mỗi dòng là 10 **logit** $z_0, \dots, z_9$, điểm số thô cho từng chữ số. Logit ==không phải xác suất==: có thể âm, có thể lớn hơn 1, tổng không bằng 1. Ví dụ `outputs[0] = [0.3, -1.2, 5.7, ...]`: model nghiêng về số 2 vì logit 5.7 lớn nhất, nhưng chưa có nghĩa "chắc chắn".

Đừng nhầm lẫn: `model(images)` không gọi hàm tên `forward` một cách tường minh, nhưng `nn.Module.__call__` bên trong chính là gọi `self.forward(x)` của `DigitCNN`, kèm theo các hook của framework. Viết `model.forward(images)` cũng chạy, nhưng bỏ qua hook nên không ai làm vậy.

### `loss = criterion(outputs, labels)`: đo mức sai

`criterion = nn.CrossEntropyLoss()` gói hai phép toán trong một: **softmax** ép logit thành xác suất, rồi **NLL** lấy $-\log$ xác suất tại nhãn đúng. Với ảnh thứ $i$ có nhãn đúng $y_i$:

$$\mathcal{L}_i = -\log \underbrace{\frac{e^{z_{y_i}}}{\sum_{j=0}^{9} e^{z_j}}}_{\text{softmax: } p_{y_i}} = -z_{y_i} + \log \sum_{j=0}^{9} e^{z_j}$$

Giá trị trả về là **trung bình trên cả batch**:

$$L_{\text{batch}} = \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}_i$$

Đây là một tensor **scalar** duy nhất, vd `tensor(2.3125, grad_fn=<NllLossBackward>)`. Trường `grad_fn` ghi lại phép toán cuối cùng sinh ra nó, chính là điểm bắt đầu để `backward()` lần ngược đồ thị tính toán.

> [!NOTE]
> Loss lúc model còn random thường quanh $\ln 10 \approx 2.30$, tức $p_y \approx 1/10$: đúng mức "đoán mò trong 10 chữ số". Nếu epoch 1 mở đầu thấy loss 2.3x thì mọi thứ đang bình thường, không phải bug.

Muốn đào sâu từng lớp của hai dòng này (logit, softmax, $-\log$, NLL, loss vs accuracy), xem [Loss deep dive](./05-loss-deep-dive).

### `optimizer.zero_grad()`: xóa gradient cũ

PyTorch **cộng dồn** gradient vào `param.grad` mỗi lần gọi `backward()`:

$$\texttt{param.grad} \;\leftarrow\; \texttt{param.grad} + \nabla_\theta L_{\text{batch}}$$

Đây là feature có chủ đích (cho phép "gradient accumulation": train batch ảo lớn hơn RAM cho phép bằng cách backward nhiều mini-batch trước khi step một lần), nhưng trong loop thường ta muốn gradient của ==chỉ batch hiện tại==. Quên `zero_grad()` nghĩa là batch sau cập nhật theo tổng gradient của tất cả batch trước: weights bị kéo theo hướng sai và loss gần như không giảm đúng cách.

### `loss.backward()`: lan truyền ngược

Từ scalar $L$, autograd lần ngược đồ thị tính toán và áp dụng **quy tắc chuỗi** ở mỗi nút:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial y}\cdot \frac{\partial y}{\partial w}$$

Ví dụ với tầng Linear $\mathbf{y} = W\mathbf{x} + \mathbf{b}$, nếu autograd đã tính được $\mathbf{g} = \partial L / \partial \mathbf{y}$ (gradient truyền về từ phía sau) thì:

$$\frac{\partial L}{\partial W} = \mathbf{g}\,\mathbf{x}^{\top}, \qquad \frac{\partial L}{\partial \mathbf{b}} = \mathbf{g}, \qquad \frac{\partial L}{\partial \mathbf{x}} = W^{\top}\mathbf{g} \;\;(\text{truyền tiếp về tầng trước})$$

Sau dòng này, mọi tham số đều có `.grad` cùng shape với chính nó: `model.features[0].weight` là `[32, 1, 3, 3]` thì `.grad` cũng `[32, 1, 3, 3]`. Mỗi phần tử $g_{ij} = \partial L / \partial w_{ij}$ trả lời câu hỏi: "tăng weight này lên một chút thì loss tăng hay giảm, mạnh cỡ nào".

### `optimizer.step()`: cập nhật weights

Bản chất của mọi optimizer là đi ==ngược hướng gradient== (vì gradient chỉ hướng loss *tăng*). Với SGD thuần túy:

$$\theta \leftarrow \theta - \eta \, g_t$$

Code dùng `Adam` nên thực tế phức tạp hơn: nó duy trì hai trung bình động của gradient, số mũ $m_t$ (trung bình gradient, đóng vai "momentum") và $v_t$ (trung bình gradient bình phương, đo độ nhiễu), hiệu chỉnh bias rồi cập nhật:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta \leftarrow \theta - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Mặc định $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. Ý tưởng: tham số nào gradient nhỏ và ổn định được bước dài, tham số nào gradient nhảy loạn bị chia cho $\sqrt{\hat v_t}$ lớn nên bước ngắn lại. Mỗi tham số có "learning rate riêng", nên Adam ít nhạy với `lr` hơn SGD.

Muốn đào sâu ba dòng `zero_grad` - `backward` - `step` (gradient là gì, vì sao đi ngược dấu, momentum và Adam hoạt động ra sao), xem [Optimizer deep dive](./06-optimizer-deep-dive).

### Ba dòng kế toán: `running_loss`, `correct`, `total`

```python
running_loss += loss.item() * images.size(0)
correct += (outputs.argmax(1) == labels).sum().item()
total += labels.size(0)
```

Ba dòng này ==không tham gia vào việc học==, chỉ tích lũy số liệu để in log cuối epoch:

- **`running_loss`:** `loss.item()` lấy giá trị Python từ tensor scalar (và cắt khỏi đồ thị autograd). Vì `loss` là trung bình batch, phải nhân lại batch size để khôi phục tổng: $L_{\text{epoch}} = \frac{1}{N_{\text{total}}}\sum_{\text{batch}} N_{\text{batch}} \cdot \bar{L}_{\text{batch}}$. Nhân bằng `images.size(0)` chứ không hardcode 64 vì **batch cuối chỉ có 32 ảnh** ($60000 = 937 \times 64 + 32$).
- **`correct`:** `outputs.argmax(1)` lấy index logit lớn nhất trên chiều 10 class, ra tensor `[64]` kiểu `[2, 7, 0, ...]`. Đây chính là $\hat{y} = \arg\max_j z_j$: không cần softmax vì $e^z$ đồng biến, argmax của logit và argmax của xác suất là một. So sánh `== labels` ra tensor bool `[True, False, ...]`, `.sum()` đếm số `True` (bool cộng như 0/1), `.item()` trả về int Python.
- **`total`:** cộng dồn số ảnh thực tế đã qua, đến cuối epoch đúng bằng 60.000.

Hai dòng sau vòng for batch khép lại:

$$\texttt{epoch\_loss} = \frac{\texttt{running\_loss}}{\texttt{total}} = \frac{1}{N}\sum_{i=1}^{N}\mathcal{L}_i, \qquad \texttt{epoch\_acc} = \frac{\texttt{correct}}{\texttt{total}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\left[\hat{y}_i = y_i\right]$$

> [!TIP]
> `epoch_loss` là trung bình loss **theo ảnh**, còn `epoch_acc` là tỉ lệ đoán đúng. Hai chỉ số đo hai thứ khác nhau: loss phạt nặng khi "tự tin sai" nên vẫn có thể giảm dù accuracy ngang nhau, và ngược lại accuracy cao không đảm bảo loss thấp.

## Dữ liệu lấy từ đâu

Với MNIST thì nhàn: `datasets.MNIST(root, download=True)` tự tải về, bung 4 file `.gz` (ảnh + nhãn của train và test, bảng tên file xem [Thực hành](./guide)) vào `data/MNIST/raw`, tổng ~11 MB nén. Lần đầu chạy cần mạng, từ lần sau đọc file local, offline thoải mái.

Khi làm project khác, data đến từ các nguồn:

- **Built-in datasets:** `torchvision.datasets` có sẵn CIFAR-10, Fashion-MNIST, EMNIST... một dòng là có data chuẩn.
- **Hugging Face `datasets` / Kaggle:** kho dataset cộng đồng, từ ảnh đến text đến âm thanh.
- **Tự thu thập:** chụp, crawl, gán nhãn tay. Project 3 (biển báo giao thông) sẽ chạm vào dạng data "ngoài đời" này, lộn xộn hơn nhiều.

> [!TIP]
> Thói quen vàng: **luôn nhìn data bằng mắt trước khi train**. `imshow` vài chục ảnh, kiểm tra nhãn có đúng không. Bug dữ liệu (nhãn lệch, ảnh hỏng, invert ngược) là ==nguyên nhân số 1== khiến model "học mãi không khôn", và không optimizer nào cứu được data sai.

## Đọc kết quả train: tốt hay chưa?

Log của `train.py` trông thế này:

```
Epoch 1/3 | loss 0.2538 | train acc 0.9206
Epoch 2/3 | loss 0.0730 | train acc 0.9774
Epoch 3/3 | loss 0.0492 | train acc 0.9849
Test acc: 0.9896 (9896/10000)
```

![Hai đồ thị theo dõi quá trình train: bên trái loss theo iteration bắt đầu quanh mức random ln 10 xấp xỉ 2.30 rồi giảm dần về gần 0 sau khoảng 2800 bước, bên phải train accuracy tăng từ 96.4% lên 98.5% rồi 99.1% qua ba epoch](./img/train_metrics_curve.png)

Đọc như thế nào:

- **Loss giảm đều mỗi epoch** = model đang học. Loss đứng yên hoặc nhảy loạn là có vấn đề.
- **Train acc ≈ test acc** = học quy luật thật. Khoảng cách nhỏ (98.5% vs 98.9%) là bình thường.
- **Train acc >> test acc** (ví dụ 99.9% vs 90%) = overfitting, model thuộc lòng tập train.
- **Acc quanh 0.10** = đoán mò, tương đương chưa học gì. Kiểm tra lại code và nhãn.
- **Loss = NaN** = thường do learning rate quá lớn, gradient nổ.

> [!NOTE]
> Mỗi lần chạy kết quả sẽ lệch nhau một chút (weights khởi tạo random, batch shuffle random). Sai số ±0.3% giữa hai lần train là chuyện thường, ==đừng hoảng==.

## Những bẫy người mới hay vấp

- **Quên `model.eval()` + `torch.no_grad()` khi đánh giá:** không có thì model vẫn ở chế độ train và tốn thêm bộ nhớ tính gradient vô ích.
- **Transform khác nhau giữa train và inference:** model học trên ảnh normalize bằng `MNIST_MEAN/STD`, thì lúc predict phải normalize y hệt. Đây là lý do hai hằng số này được export trong `cvlib/mnist.py` để mọi nơi dùng chung.
- **Shuffle test set:** không sai, nhưng vô nghĩa và làm khó so khớp mẫu sai. Chỉ train mới cần shuffle.
- **Chọn hyperparameters theo test acc:** thử 50 bộ tham số rồi lấy bộ có test acc cao nhất nghĩa là bạn đang "fit" cả tập test. Cách chuẩn là tách thêm tập validation (sẽ gặp ở project sau), còn giờ cứ biết cái bẫy này tồn tại.

# Phần 2: Step by step chạy `train.py`

Toàn bộ phần trên đã được đóng gói sẵn trong `backend/app/cvlib/train.py`. Giờ chạy thật.

## Bước 0: Môi trường

Venv của CV Playground đã có sẵn `torch`, `torchvision`, `opencv-python-headless`. Nếu đã theo [Thực hành](./guide) thì bỏ qua:

```bash
cd cv-playground
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Bước 1: Hiểu cấu trúc project

```
cv-playground/backend/app/
├── cvlib/
│   ├── data/         # MNIST tu download vao day lan chay dau
│   ├── models/       # file .pt output cua train
│   ├── mnist.py      # kien truc DigitCNN + preprocess + load_model + predict
│   └── train.py      # script train standalone, chay bang command line
└── tasks/
    └── p2_mnist.py   # task p2-digit wrap mnist.py cho web app
```

Tách riêng `mnist.py` (định nghĩa + inference) và `train.py` (training) là ==pattern phổ biến==: code dùng model chỉ import phần inference, không lôi theo cả training loop. Task `p2-digit` trên web app cũng chỉ import `mnist.py`.

## Bước 2: Chạy train lần đầu

```bash
.venv/bin/python backend/app/cvlib/train.py
```

Script tự làm hết: tải MNIST về `cvlib/data` nếu chưa có, dựng `DigitCNN`, train 3 epoch trên CPU, chấm điểm trên test set, lưu weights vào `cvlib/models/mnist_cnn.pt`. (Đường dẫn trong script tính theo vị trí file nên chạy từ đâu cũng được; `cd backend/app/cvlib` rồi `python train.py` cũng tương đương.)

> [!NOTE]
> Mặc định `--device cpu`. Nghe ngược đời nhưng có lý do: MNIST nhỏ, ==CPU train xong trong ~1 phút==, và `mps` từng crash với torch 2.15 trên macOS 14 (ghi chú trong help của script). Với dataset nhỏ, CPU ổn định quan trọng hơn GPU nhanh.

## Bước 3: Đọc output

Kết quả mong đợi:

```
PyTorch 2.x.x | device: cpu
train: 60000 imgs | test: 10000 imgs
DigitCNN params: 225,034
Epoch 1/3 | loss 0.2538 | train acc 0.9206
Epoch 2/3 | loss 0.0730 | train acc 0.9774
Epoch 3/3 | loss 0.0492 | train acc 0.9849
Test acc: 0.9896 (9896/10000)
  digit 0: 0.9939 (980 samples)
  digit 1: 0.9956 (1135 samples)
  ...
Saved /path/to/models/mnist_cnn.pt (0.9 MB)
```

Ba điều kiểm tra ngay:

1. **Loss giảm, acc tăng qua từng epoch** → training hoạt động.
2. **Test acc ~0.99** → model dùng được. Dưới 0.95 có gì đó lạ.
3. **Per-digit accuracy** → script in accuracy riêng từng chữ số. Chữ nào thấp bất thường thường là 4, 5, 9 vì dễ nhầm cặp 4↔9, 5↔3.

## Bước 4: Kiểm chứng file output

```bash
ls -lh backend/app/cvlib/models/mnist_cnn.pt   # ~0.9 MB
```

Rồi test "end to end", load lại file và predict thử một ảnh test (chạy python từ `backend/app/cvlib` để import được `mnist`):

```python
import numpy as np
from mnist import load_model, predict
from torchvision import datasets

model = load_model("models/mnist_cnn.pt")

raw = datasets.MNIST("data", train=False)[0][0]   # anh PIL dau tien cua test set
img28 = np.array(raw)                            # 28x28 uint8, san sang cho predict
print(predict(model, img28))
# [{'label': '7', 'prob': 0.9999}, ...]
```

Nếu load được và predict đúng, pipeline train → lưu → load → inference đã khép kín. ==Đây mới là bài test thật== của quá trình train, chứ không phải con số accuracy. File `models/mnist_cnn.pt` vừa sinh ra cũng chính là file task `p2-digit` trong CV Playground nạp lên khi chạy, nên train xong là web app dùng được model mới ngay.

## Dùng model tự train trong CV Playground

Không cần chép đè weights mặc định trong repo. Hãy lưu model vào một thư mục
riêng bên ngoài, rồi trỏ `CV_MODELS_DIR` tới thư mục đó. App ưu tiên
`<CV_MODELS_DIR>/mnist_cnn.pt`; nếu chưa cấu hình hoặc file chưa tồn tại, task
`p2-digit` tự dùng weights mặc định đi kèm app. UI hiển thị rõ model custom,
model mặc định, hoặc lý do fallback sau khi chạy task.

Ví dụ chạy local từ thư mục `cv-playground/`:

```bash
mkdir -p "$HOME/cv-models"
.venv/bin/python backend/app/cvlib/train.py \
  --out "$HOME/cv-models/mnist_cnn.pt"
CV_MODELS_DIR="$HOME/cv-models" ./dev.sh
```

Ví dụ chạy Docker với cùng thư mục đã train:

```bash
docker run --rm -p 8000:8000 \
  --mount "type=bind,src=$HOME/cv-models,dst=/models,readonly" \
  -e CV_MODELS_DIR=/models \
  ghcr.io/drilabs-org/cv-from-scratch/cv-playground:latest
```

File cần là `state_dict` của đúng kiến trúc `DigitCNN` trong
`backend/app/cvlib/mnist.py`, có 10 đầu ra và được train với preprocessing /
normalization tương thích. Nếu file custom có mặt nhưng hỏng hoặc không khớp,
app báo lỗi trên UI thay vì âm thầm dùng model mặc định. Model chỉ load ở lần
gọi đầu và được cache; sau khi thay file, restart app để nạp weights mới.

## Bước 5: Thử nghiệm (quan trọng nhất để học)

`train.py` nhận tham số, đừng ngại vặn:

```bash
# chay tu backend/app/cvlib
python train.py --epochs 5                    # train lau hon
python train.py --lr 0.1                      # lr qua lon: xem loss nhay loan
python train.py --lr 0.00001                  # lr qua nho: loss giam i ach
python train.py --batch-size 8                # batch nho: train cham hon, loss nhieu hon
python train.py --out models/mnist_v2.pt      # luu file khac ten, giu lai ban cu
```

Gợi ý thí nghiệm theo thứ tự:

1. `--lr 0.1`: quan sát loss không giảm hoặc tăng, acc dậm chân ~0.10. Đây là cảm giác "lr quá lớn nhảy qua đáp án".
2. `--epochs 10`: test acc có tăng nhiều không? Thường chững quanh 0.99, và train acc bắt đầu vượt test acc = dấu hiệu overfitting sớm.
3. Train lại y hệt hai lần, so sánh test acc: thấy ngay tính random của quá trình.

> [!TIP]
> Mỗi lần thử nghiệm đổi tên file output (`--out`). Giữ lại weights cũ cho phép so sánh, và tránh ghi đè mất model đang chạy tốt.

## Troubleshooting

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Lỗi download MNIST | Mất mạng, server chặn | Chạy lại, hoặc tải tay 4 file `.gz` bỏ vào `data/MNIST/raw` |
| Loss = NaN | lr quá lớn | Giảm `--lr` xuống 0.001 hoặc nhỏ hơn |
| Acc kẹt quanh 0.10 | Model học được 0 gì: bug forward, nhãn lệch | Kiểm tra shape output `[batch, 10]`, xem lại data bằng mắt |
| Crash trên `mps` | Lỗi torch/macOS đã ghi trong help | `python train.py --device cpu` |
| `load_state_dict` báo key mismatch | Kiến trúc `DigitCNN` đã đổi sau khi train | Phải train lại, weights cũ không dùng được |

## Checklist tự kiểm tra

- [ ] Nêu được 5 input bắt buộc của một lần train.
- [ ] Giải thích được file `.pt` chứa gì và vì sao cần code kiến trúc đi kèm.
- [ ] Phân biệt iteration, batch, epoch.
- [ ] Đọc được log: loss giảm nghĩa là gì, overfitting nhìn ở đâu.
- [ ] Train được từ command line, đổi được `--epochs`, `--lr`, `--out`.
- [ ] Load lại file `.pt` và predict được một ảnh.

## Tiếp theo

- [Ôn tập và tự kiểm tra](./04-on-tap)
- [Project 3: Nhận diện biển báo giao thông](../03-bien-bao-giao-thong/01-ly-thuyet)
