---
title: "Project 2: Nhận diện chữ số viết tay với MNIST"
description: "Lý thuyết Project 2: học từ dữ liệu, tensor, kiến trúc CNN (Conv, Pool, Linear, ReLU), cơ chế huấn luyện, đánh giá và domain shift."
---

# Project 2: Nhận diện chữ số viết tay với MNIST

Ở Project 1, mọi quy tắc nhận diện đều do bạn chọn tay (ngưỡng, kernel, diện tích tối thiểu). Project này lật ngược cách làm: ==đưa cho máy hàng nghìn ví dụ có nhãn, để nó tự tìm ra quy tắc==. Đây là bản chất của machine learning cho ảnh.

MNIST là dataset kinh điển: 70.000 ảnh xám 28x28 của chữ số viết tay (0-9). Nó đủ sạch để train trên CPU trong vài phút, nhưng vẫn đủ thật để học trọn vẹn pipeline deep learning.

> [!NOTE]
> **Đọc nhanh trong 1 phút:** Dữ liệu có nhãn → CNN trích đặc trưng → so với nhãn đúng để tính loss → chỉnh tham số giảm loss → lặp lại nhiều epoch → chấm điểm trên tập test chưa từng thấy.

## Mục tiêu

Sau project này bạn có thể:

- Giải thích pipeline deep learning: dataset → model → train → evaluate → inference.
- Xây dựng một mạng CNN đơn giản bằng PyTorch.
- Viết training loop, theo dõi loss và accuracy.
- Đánh giá model bằng confusion matrix và phân tích mẫu sai.
- Tiền xử lý ảnh ngoài đời để đưa vào model.

**Kết quả kỳ vọng:** accuracy ~99% trên tập test sau 3-5 epoch, và nhận diện được chữ số bạn tự viết ra giấy qua task `p2-digit` trong CV Playground.

**Chuẩn bị:**

- Hoàn thành [Project 1](../01-opencv-co-ban/01-ly-thuyet), đặc biệt phần ảnh là mảng NumPy.
- Biết class và hàm trong Python.
- Toán: chỉ cần hiểu trực giác, không yêu cầu tính đạo hàm.

> [!TIP]
> Cách học hiệu quả: đọc lướt các hộp **Ý chính** để nắm bức tranh lớn, làm [thực hành](./02-thuc-hanh) đến đâu quay lại đọc kỹ khái niệm đó.

## Pipeline tổng thể

```mermaid
flowchart LR
    A["MNIST<br />70k ảnh 28x28"] --> B["DataLoader<br />batch + normalize"]
    B --> C["CNN<br />conv + pool + linear"]
    C --> D["Training loop<br />loss + optimizer"]
    D --> E["Đánh giá<br />accuracy + confusion matrix"]
    E --> F["Suy luận<br />ảnh tự vẽ"]
```

| Bước | Câu hỏi nó trả lời | Công cụ PyTorch |
| --- | --- | --- |
| Dataset | Dữ liệu ở đâu, nhãn là gì? | `datasets.MNIST` |
| DataLoader | Đưa ảnh vào model thế nào? | `DataLoader`, `transforms` |
| Model | Biến ảnh thành dự đoán ra sao? | `nn.Module`, `nn.Conv2d` |
| Training loop | Làm sao model tốt lên? | `loss`, `optimizer` |
| Evaluate | Model có thật sự giỏi không? | test set, confusion matrix |
| Inference | Dùng model cho ảnh mới | tiền xử lý + `softmax` |

## Từ quy tắc chọn tay sang học từ dữ liệu

```mermaid
flowchart LR
    subgraph old["Cách cũ (Project 1)"]
        direction LR
        A1["Dữ liệu"] --> A3["Output"]
        A2["Quy tắc do người viết"] --> A3
    end
    subgraph new["Machine learning (Project 2)"]
        direction LR
        B1["Dữ liệu"] --> B3["Quy tắc do máy tự học"]
        B2["Nhãn đúng"] --> B3
    end
```

Model "học" nghĩa là **tự điều chỉnh hàng chục nghìn tham số bên trong** sao cho dự đoán khớp nhãn càng nhiều càng tốt. Bạn không viết "chữ 7 có một nét ngang và một nét chéo", model tự khám phá ra điều đó.

> [!NOTE]
> **Ý chính:** Lập trình truyền thống: người viết quy tắc. Machine learning: người cung cấp ví dụ, máy tìm quy tắc.

## MNIST là gì

**MNIST** (Modified National Institute of Standards and Technology) là bộ dữ liệu chữ số viết tay do Yann LeCun, Corinna Cortes và Chris Burges công bố, được dùng làm "bài tập Hello World" của machine learning cho ảnh.

| Đặc điểm | Giá trị |
| --- | --- |
| Nội dung | Chữ số viết tay 0-9 |
| Số lượng | 70.000 ảnh (60.000 train + 10.000 test) |
| Kích thước ảnh | 28x28 pixel, ảnh xám (1 kênh) |
| Giá trị pixel | 0-255 (0 là nền đen, 255 là nét trắng sáng nhất) |
| Nhãn | 1 số nguyên từ 0 đến 9 cho mỗi ảnh |
| Số lớp | 10 |
| Dung lượng | khoảng 11 MB nén |

Chữ số trong MNIST được lấy từ dữ liệu của NIST (viết bởi nhân viên điều tra dân số và học sinh trung học Mỹ), sau đó được xử lý sẵn: thu nhỏ về 28x28, **canh giữa** và để nét chữ trắng trên nền đen. Chính việc "làm sạch sẵn" này khiến MNIST dễ, nhưng ==cũng là lý do ảnh tự chụp ngoài đời không giống MNIST== (xem [Domain shift](#domain-shift)).

Về bản chất, mỗi ảnh chỉ là một bảng 28x28 số:

```text
Ảnh số "7" (rút gọn, mỗi số là độ sáng pixel)

  0   0   0   0   0   0   0
  0 255 255 255 255 255   0
  0   0   0   0  200 120   0
  0   0   0 180 230   0   0
  0   0 150 255   0   0   0
  0   0 255 100   0   0   0
```

Model không "thấy" chữ 7, nó ==chỉ nhận 784 con số== và phải đoán nhãn.

```mermaid
flowchart LR
    A["Ảnh viết tay"] --> B["Bảng 28x28 số<br />(0-255)"]
    B --> C["Model"]
    C --> D["Nhãn dự đoán<br />(0-9)"]
```

Vì sao MNIST được chọn làm bài học đầu tiên:

- **Nhỏ:** train được trên CPU laptop trong vài phút, không cần GPU.
- **Sạch:** nhãn đúng, ảnh đã chuẩn hóa, ít phải xử lý dữ liệu.
- **Có sẵn:** `torchvision` tải và đọc giúp bằng một dòng code.
- **Chuẩn so sánh:** hàng nghìn bài báo và tutorial dùng nó, dễ đối chiếu kết quả của bạn.

> [!NOTE]
> **Ý chính:** MNIST = 70.000 ảnh chữ số xám 28x28 có nhãn 0-9. Bài toán là **phân loại 10 lớp**: nhìn bảng 784 số, trả lời đó là chữ số nào.

> [!TIP]
> Bài toán phân loại có "10 lớp" nên mạng cuối cùng có 10 neuron đầu ra. Gặp bộ dữ liệu khác có N lớp thì chỉ cần đổi số 10 thành N.

## Dữ liệu: train, test, batch, tensor

### Nhãn có sẵn từ trước

MNIST là dataset cho **supervised learning** nên nhãn được gán sẵn bởi tác giả dataset từ những năm 1990, bạn không phải đánh nhãn gì. `download=True` tải về 4 file trong `data/MNIST/raw/`:

| File | Nội dung |
| --- | --- |
| `train-images-idx3-ubyte` | 60.000 ảnh, mỗi ảnh 784 byte (28x28 pixel) |
| `train-labels-idx1-ubyte` | 60.000 nhãn, mỗi nhãn đúng 1 byte chứa số 0-9 |
| `t10k-images-idx3-ubyte` | 10.000 ảnh test |
| `t10k-labels-idx1-ubyte` | 10.000 nhãn test |

Ảnh và nhãn nằm **hai file riêng**, ghép với nhau bằng thứ tự index: ảnh thứ `i` trong file ảnh đi với byte thứ `i` trong file nhãn. `datasets.MNIST` chỉ đọc hai file và pair lại, nên `train_set[0]` trả về cặp `(ảnh, 5)`. Toàn bộ nhãn cũng lấy được một lần qua `train_set.targets`, tiện để đếm phân bố lớp bằng `torch.bincount`.

> [!NOTE]
> Chỉ dataset chuẩn bị sẵn như MNIST mới "đi kèm nhãn" thế này. Với dữ liệu tự thu thập (ví dụ ảnh biển báo giao thông ở Project 3) bạn phải tự gán nhãn, thường bằng cách xếp ảnh vào thư mục theo tên lớp rồi dùng `datasets.ImageFolder`.

### Train/test split

Model học trên tập **train** (60.000 ảnh) và được chấm điểm trên tập **test** (10.000 ảnh) ==chưa từng thấy==.

> [!WARNING]
> Đánh giá trên dữ liệu đã học thì "học thuộc lòng" cũng đạt 100%, con số đó không phản ánh khả năng thật. Luôn báo cáo accuracy trên tập test.

**Hai bộ có trùng nhau không?** Không, chúng được chia sẵn thành 2 file riêng biệt ngay từ đầu: 60.000 ảnh train và 10.000 ảnh test là các chữ viết tay khác nhau, thậm chí khác người viết. Cờ `train=True/False` chỉ chọn đọc file nào, không phải tự split từ một file chung. Hai bộ không trùng ảnh nhưng **cùng phân phối** (đều là chữ viết tay Mỹ) nên việc chấm điểm vẫn công bằng.

**Validation set thì không có sẵn.** MNIST chỉ phát hành đúng 2 bộ train/test; cần val thì tự cắt từ train:

```python
from torch.utils.data import random_split
train_set, val_set = random_split(train_set, [50000, 10000])
```

Vai trò ba tập:

| Tập | Dùng để | MNIST có sẵn? |
| --- | --- | --- |
| train | fit model mỗi epoch | có (60.000) |
| val | tune learning rate, chọn epoch tốt nhất | không, tự cắt từ train |
| test | chấm điểm cuối cùng một lần | có (10.000) |

Bài này đơn giản nên 2 bộ là đủ: đánh giá trực tiếp trên test sau mỗi epoch. Chấp nhận được cho mục đích học, nhưng về nguyên tắc là đang "nhìn trộm" test set.

### Tensor

`torch.Tensor` tương tự `np.ndarray` nhưng ==chạy được trên GPU và hỗ trợ đạo hàm tự động==. `images.shape` của một batch trả về `torch.Size([64, 1, 28, 28])`, đọc theo quy ước **NCHW** của PyTorch:

```text
[64,  1,   28,   28 ]
 N    C    H    W
 │    │    │    └─ Width: 28 pixel chiều ngang
 │    │    └─────── Height: 28 pixel chiều dọc
 │    └──────────── Channels: 1 kênh (ảnh xám; ảnh màu RGB là 3)
 └───────────────── N (batch size): 64 ảnh, đúng batch_size=64
```

> [!CAUTION]
> Kênh đứng **trước** chiều cao/rộng, ngược với `(H, W, C)` của OpenCV. Quên đổi thứ tự là lỗi shape phổ biến nhất khi chuyển từ Project 1 sang. TensorFlow/Keras cũng mặc định NHWC (kênh nằm cuối), nên đổi framework là đổi thứ tự chiều.

Vài điểm hay gặp:

- `torch.Size` thực chất là tuple, `images.shape == (64, 1, 28, 28)` trả về `True`. Truy cập từng chiều: `images.shape[0]` → 64.
- Phần tử trong tensor lúc này là `float32` đã qua normalize (giá trị quanh 0), không còn là số nguyên 0-255. Kiểm tra bằng `images.dtype`.
- `images[i, 0]` lấy ra shape `[28, 28]`: bỏ chiều kênh vì `imshow` chỉ cần ma trận 2D cho ảnh xám.
- Đưa vào `nn.Linear` thì phải duỗi phẳng bằng `nn.Flatten()` hoặc `images.view(64, -1)` thành vector 784. CNN thì giữ nguyên 4 chiều.

### Batch

Model học theo nhóm ảnh (ví dụ 64 ảnh mỗi lần) thay vì từng ảnh một. Lý do: nhanh hơn nhiều nhờ tính song song, và gradient trung bình trên cả nhóm ==ổn định hơn== so với gradient của một ảnh đơn lẻ.

### Normalize

Đưa giá trị pixel về ==quanh 0== giúp training ổn định và nhanh hội tụ. Với MNIST mọi tutorial đều dùng:

```python
transforms.Normalize((0.1307,), (0.3081,))  # mean, std
```

Công thức áp lên từng pixel (gọi là **Z-score standardization**):

$$x' = \frac{x - \text{mean}}{\text{std}} = \frac{x - 0.1307}{0.3081}$$

Trước đó `ToTensor()` đã đưa pixel từ $[0, 255]$ về $[0, 1]$ (chia cho 255). Sau `Normalize`, dữ liệu nằm quanh 0, khoảng $[-0.42, 2.82]$: nền đen (pixel 0) thành $-0.42$, nét sáng nhất (pixel 1) thành $2.82$.

```mermaid
flowchart LR
    A["Pixel gốc<br />0-255"] --> B["ToTensor<br />chia 255 thành 0-1"]
    B --> C["Trừ mean 0.1307<br />tâm về 0"]
    C --> D["Chia std 0.3081<br />độ lệch chuẩn thành 1"]
    D --> E["Input cho CNN<br />-0.42 đến 2.82"]
```

#### Vì sao phải làm bước này

**1. Đưa dữ liệu về zero-mean, unit-variance.**
Ảnh MNIST chủ yếu là nền đen (giá trị 0), nên trung bình toàn bộ pixel bị kéo lệch về gần 0 nhưng vẫn dương (0,1307). Phép trừ `mean` dời tâm phân phối về đúng 0, phép chia `std` co giãn sao cho độ lệch chuẩn bằng 1.

> [!NOTE]
> Chính xác hơn, bước này đưa dữ liệu về **trung bình 0 và độ lệch chuẩn 1**, chưa chắc thành phân phối chuẩn (hình chuông). Phân phối pixel MNIST vẫn có hai đỉnh lớn: nền đen và nét trắng.

Histogram dưới đây đếm toàn bộ pixel của 60.000 ảnh train (trục tung log vì đỉnh cao gấp hàng trăm lần đuôi). Hai đỉnh lớn: nền đen ở một đầu, nét trắng ở đầu kia. Sau normalize, ==hình dạng phân phối giữ nguyên==, chỉ bị dời tâm về 0 và co lại còn độ lệch chuẩn 1:

![Phân phối giá trị pixel của 60.000 ảnh train trước và sau normalize: hai đỉnh lớn (nền đen ở 0 và nét trắng ở 255) giữ nguyên hình dạng, chỉ bị dời tâm về 0 và co về độ lệch chuẩn 1](./img/normalize_distribution.png)

**2. Gradient Descent hội tụ nhanh và ổn định hơn.**
Khi input cùng thang đo và có tâm ở 0, bề mặt hàm mất mát (loss landscape) cân đối, gần tròn thay vì méo thành hình elip dẹt. Optimizer (Adam, SGD) đi thẳng về điểm cực tiểu thay vì dao động zig-zag, nên cần ít bước hơn.

```mermaid
flowchart LR
    subgraph before["Không normalize"]
        direction TB
        A["Bề mặt loss dẹt như elip"] --> B["Cập nhật zig-zag<br />hội tụ chậm"]
    end
    subgraph after["Có normalize"]
        direction TB
        C["Bề mặt loss gần tròn"] --> D["Đi thẳng về cực tiểu<br />hội tụ nhanh"]
    end
```

**3. Tránh bão hòa activation và gradient bùng nổ hoặc triệt tiêu.**
Các cách khởi tạo trọng số hiện đại (Kaiming/He, Xavier) được thiết kế dựa trên giả định input có **mean 0 và variance 1**. Nếu giữ nguyên khoảng $[0, 1]$ toàn số dương, gradient truyền ngược qua một neuron sẽ luôn cùng dấu (toàn dương hoặc toàn âm), nên các trọng số của neuron đó chỉ có thể cùng tăng hoặc cùng giảm. Cập nhật kém hiệu quả, dễ đi theo đường zig-zag, và dễ đẩy hàm kích hoạt vào vùng bão hòa.

**4. Giữ tính nhất quán cho cả cộng đồng.**
Hai con số `0.1307` và `0.3081` là mean và std **thống kê sẵn trên 60.000 ảnh train** của MNIST, không phải config tự chọn. Dùng đúng cặp hằng số này là quy ước tiêu chuẩn (best practice) của cộng đồng PyTorch/Computer Vision: mọi model train trên MNIST đều có chung điểm xuất phát về phân phối input, và lúc suy luận cũng **bắt buộc** dùng lại đúng hai con số này để khớp với những gì model đã học.

| Lợi ích | Nếu bỏ qua |
| --- | --- |
| Tâm dữ liệu ở 0 | Gradient dễ cùng dấu, cập nhật kém hiệu quả |
| Cùng thang đo | Loss landscape méo, optimizer zig-zag |
| Khớp giả định khởi tạo | Activation bão hòa, gradient bùng nổ/triệt tiêu |
| Dùng hằng số chuẩn | Model train và suy luận lệch phân phối |

Bạn có thể tự tính lại hai con số để kiểm chứng:

```python
loader = DataLoader(datasets.MNIST("./data", train=True, download=True,
                                   transform=transforms.ToTensor()),
                    batch_size=60000)
data = next(iter(loader))[0]
print(data.mean().item(), data.std().item())   # ~0.1307, ~0.3081
```

Mean/std là tuple chứ không phải số trần vì `Normalize` nhận giá trị **theo từng kênh màu**: ảnh xám 1 kênh nên tuple 1 phần tử, ảnh màu RGB là 3 phần tử, ví dụ `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`.

> [!TIP]
> Bỏ `Normalize` thì model MNIST vẫn train được và vẫn đạt accuracy cao vì bài toán dễ, chỉ chậm hơn và kém ổn định hơn. Với bài toán khó hoặc mạng sâu, thiếu bước này có thể ==làm training thất bại hẳn==.

> [!TIP]
> **Quy tắc vàng:** transform dùng lúc train phải dùng **y hệt** lúc suy luận. Lệch một con số normalize là model đoán sai mà không báo lỗi gì.

## Mạng CNN

### CNN là gì

**CNN (Convolutional Neural Network, mạng nơ-ron tích chập)** là loại mạng nơ-ron được thiết kế riêng cho dữ liệu có cấu trúc lưới như ảnh. Điểm đặc trưng nằm ở chữ "Convolutional": thay vì để mỗi neuron nhìn toàn bộ ảnh, CNN dùng các **bộ lọc nhỏ (kernel) trượt khắp ảnh** để dò mẫu.

Hình dung bằng một thám tử xem ảnh:

- Mạng thường (Linear) giống người nhìn cả bức ảnh một lượt rồi phán đoán, không biết vị trí nào quan trọng.
- CNN giống người cầm **kính lúp nhỏ** quét từng vùng, ghi lại "chỗ này có nét cong, chỗ kia có góc", rồi nhìn các ghi chú đó để kết luận.

```mermaid
flowchart LR
    A["Ảnh"] --> B["Quét bằng kính lúp nhỏ<br />(Conv)"]
    B --> C["Ghi chú: nét, góc, cung<br />(feature map)"]
    C --> D["Gom ghi chú, rút gọn<br />(Pool)"]
    D --> E["Kết luận<br />(Linear)"]
```

Ba ý tưởng làm nên CNN:

| Ý tưởng | Nghĩa là | Lợi ích |
| --- | --- | --- |
| Kết nối cục bộ | Mỗi neuron chỉ nhìn một vùng nhỏ (ví dụ 3x3) | Bắt đúng bản chất ảnh: pixel gần nhau mới liên quan |
| Chia sẻ trọng số | Một kernel dùng cho mọi vị trí | Dò được mẫu ở bất kỳ đâu, ít tham số |
| Phân cấp đặc trưng | Tầng đầu thấy cạnh, tầng sau ghép thành hình | Hiểu từ chi tiết nhỏ đến khái niệm lớn |

CNN là nền tảng của hầu hết hệ thống thị giác máy tính: nhận diện khuôn mặt, đọc biển số, chẩn đoán ảnh y khoa, xe tự lái. Kiến trúc LeNet-5 của Yann LeCun (thập niên 1990) dùng chính MNIST để đọc chữ số trên séc ngân hàng, và mạng trong bài này là phiên bản thu nhỏ theo cùng ý tưởng.

> [!NOTE]
> **Ý chính:** CNN = mạng nơ-ron + kính lúp trượt trên ảnh. Nó mạnh với ảnh vì tận dụng được việc "pixel gần nhau thì liên quan" và "mẫu giống nhau có thể xuất hiện ở bất kỳ đâu".

### Vì sao không duỗi phẳng ảnh

Duỗi ảnh 28x28 thành vector 784 số ==phá hủy thông tin không gian==: hai pixel cạnh nhau và hai pixel xa nhau được đối xử như nhau, trong khi nét chữ tạo bởi quan hệ giữa các pixel **gần nhau**. CNN giữ cấu trúc 2 chiều, học mẫu cục bộ (nét cong, góc) rồi ghép dần thành khái niệm lớn.

### CNN khác gì mạng nơ-ron thường (NN)

Khi nói "NN" (neural network) người ta thường chỉ mạng **kết nối đầy đủ** (fully connected, hay MLP): mỗi neuron nối tới **tất cả** input của tầng trước, và input được xem như một vector phẳng. ==CNN không phải thứ đối lập với NN, mà là NN có thêm tầng Convolution và Pooling ở đầu==, thiết kế riêng cho dữ liệu dạng lưới như ảnh.

Một MLP giải MNIST trông như thế này: ảnh 28x28 bị duỗi thành 784 neuron đầu vào, rồi đi qua các tầng kết nối đầy đủ để ra 10 logit:

![MLP cho MNIST: 784 neuron input đã flatten, qua FC(128), ReLU, FC(64), ReLU, FC(10), mỗi neuron nối với mọi neuron tầng sau](./img/mlp.png)

| | NN thuần (MLP / Linear) | CNN |
| --- | --- | --- |
| Kết nối | Mỗi neuron nhìn toàn bộ input | Mỗi neuron chỉ nhìn một vùng cục bộ (ví dụ 3x3) |
| Cấu trúc ảnh | Mất hết khi flatten 28x28 thành 784 | Giữ nguyên chiều 2 chiều qua Conv/Pool |
| Trọng số | Mỗi cặp neuron có trọng số riêng | Một kernel dùng chung cho mọi vị trí (weight sharing) |
| Số tham số | Lớn, tăng nhanh theo kích thước ảnh | Nhỏ gọn hơn nhiều nhờ chia sẻ kernel |
| Chi phí train/infer | Rẻ với ảnh nhỏ nhưng bùng nổ khi ảnh to (ảnh 224x224x3 cho vào tầng đầu 128 neuron đã cần ~19 triệu trọng số) | Cao hơn một chút ở ảnh nhỏ (kernel phải trượt nhiều vị trí) nhưng tăng chậm theo kích thước ảnh, vì thế khả thi với ảnh lớn |
| Dịch chuyển vị trí | Nhạy: chữ "7" lệch sang phải là input hoàn toàn khác | Bền hơn: kernel dò nét chéo ở đâu cũng nhận ra |
| Ứng dụng | Dữ liệu bảng, input nhỏ, ít cấu trúc | Ảnh, video, âm thanh |

Hai khác biệt cốt lõi:

- **Kết nối cục bộ thay toàn cục:** MLP ép một neuron "nhìn" cả 784 pixel cùng lúc và tự học từ đầu quan hệ giữa chúng. CNN cho sẵn giả định "pixel gần nhau mới liên quan" nên học đúng mẫu từ ít dữ liệu hơn.
- **Chia sẻ trọng số thay trọng số riêng:** Ở MLP, phát hiện "nét chéo" ở góc trái và góc phải là hai bộ trọng số khác nhau. Ở CNN, một kernel trượt khắp ảnh nên chỉ cần học mẫu đó **một lần**.

Với ảnh 28x28, một tầng Linear đầu tiên có 128 neuron cần $784 \times 128 = 100.352$ trọng số chỉ để xử lý input thô, còn Conv1 trong project chỉ cần $32 \times 3 \times 3 + 32 = 320$ tham số mà vẫn quét hết ảnh.

> [!NOTE]
> **Ý chính:** CNN là NN chuyên hóa cho ảnh. Trong kiến trúc phía dưới, phần đầu (Conv + Pool) là "CNN", phần cuối (Linear) chính là "NN thường" đóng vai trò phân loại. Hai loại này không loại trừ nhau mà đi cùng nhau trong một mạng.

### Kiến trúc dùng trong project

```mermaid
flowchart LR
    subgraph feat["Bộ trích đặc trưng: ảnh thành đặc trưng"]
        direction LR
        A["① Ảnh vào<br />1x28x28"] --> B["② Conv + ReLU<br />32x26x26"]
        B --> C["③ MaxPool<br />32x13x13"]
        C --> D["④ Conv + ReLU<br />64x11x11"]
        D --> E["⑤ MaxPool<br />64x5x5"]
    end
    subgraph cls["Bộ phân loại: đặc trưng thành quyết định"]
        direction LR
        F["⑥ Flatten<br />1600"] --> G["⑦ Linear + ReLU<br />128"]
        G --> H["⑧ Linear<br />10"]
    end
    E --> F
```

Sơ đồ 3D của cùng kiến trúc, nhìn theo chiều "từng khối tensor" đi qua các tầng:

![Kiến trúc DigitCNN: ảnh 1x28x28 đi qua Conv, ReLU, Pool, Conv, ReLU, Pool, rồi flatten qua hai tầng FC ra 10 logit](./img/cnn_3d.png)

Một CNN chia làm hai phần:

- **Bộ trích đặc trưng (Conv + Pool):** đọc ảnh, rút ra cạnh, góc, vòng cung.
- **Bộ phân loại (Linear):** nhìn bộ đặc trưng đó và quyết định đây là chữ số nào.

Nhìn dưới dạng hàm, model là $z = f(x;\, \theta)$: nhận ảnh $x$, trả về 10 logit $z$. "Học" nghĩa là tìm bộ tham số $\theta$ (toàn bộ trọng số và bias của 2 tầng Conv và 2 tầng Linear) sao cho $f(x;\theta)$ đoán đúng nhãn trên càng nhiều ảnh càng tốt.

#### Chức năng từng block trong sơ đồ

Cách đọc shape: `32x26x26` nghĩa là 32 kênh (feature map), mỗi kênh cao 26 và rộng 26.

| # | Block | Shape ra | Chức năng | Câu hỏi block này trả lời |
| --- | --- | --- | --- | --- |
| ① | Ảnh vào | 1x28x28 | Một ảnh xám đã normalize, 1 kênh, 784 pixel. Chưa có "hiểu biết" nào, chỉ là con số độ sáng | "Dữ liệu thô là gì?" |
| ② | Conv + ReLU | 32x26x26 | 32 kernel 3x3 trượt khắp ảnh, mỗi kernel dò một mẫu đơn giản (cạnh ngang, cạnh dọc, nét chéo...). ReLU giữ lại chỗ có phản ứng, xóa phần âm | "Chỗ nào có cạnh/nét kiểu nào?" |
| ③ | MaxPool | 32x13x13 | Mỗi khối 2x2 chỉ giữ giá trị lớn nhất. Thu nhỏ một nửa, bền với nét lệch vài pixel, không có tham số | "Mẫu có xuất hiện quanh đây không?" |
| ④ | Conv + ReLU | 64x11x11 | 64 kernel nhìn 32 feature map ở ② để **ghép** mẫu nhỏ thành mẫu lớn: cạnh + cạnh thành góc, góc + cung thành vòng, nét cong | "Các nét ghép lại thành hình gì?" |
| ⑤ | MaxPool | 64x5x5 | Nén lần hai. Mỗi ô giờ đại diện cho vùng khá lớn của ảnh gốc, chỉ còn 25 vị trí mỗi kênh | "Tóm gọn lại, hình đó nằm đại khái ở đâu?" |
| ⑥ | Flatten | 1600 | Duỗi 64x5x5 thành một vector 1600 số. Không tính toán gì, chỉ đổi hình dạng để đưa vào tầng Linear | "Chuẩn bị dữ liệu cho bước quyết định" |
| ⑦ | Linear + ReLU | 128 | Mỗi trong 128 neuron nhìn toàn bộ 1600 đặc trưng và học một tổ hợp (ví dụ "vòng trên + nét dọc dưới"). Đây là tầng nhiều tham số nhất (204.928) | "Tổ hợp đặc trưng nào gợi ý chữ số nào?" |
| ⑧ | Linear | 10 | 10 neuron, mỗi neuron cho điểm một chữ số 0-9. Không có ReLU vì cần điểm thô (có thể âm) để đưa vào loss/softmax | "Cuối cùng đây là số mấy?" |

```mermaid
flowchart LR
    A["Thấy gì?<br />(pixel)"] --> B["Nét gì?<br />(② ③)"]
    B --> C["Hình gì?<br />(④ ⑤)"]
    C --> D["Số mấy?<br />(⑥ ⑦ ⑧)"]
```

> [!TIP]
> **Quy luật xuyên suốt sơ đồ:** càng đi sâu, **số kênh tăng** (1 → 32 → 64: nhiều loại mẫu hơn) còn **kích thước ảnh giảm** (28 → 13 → 5: ít chi tiết vị trí hơn). Mạng đổi "độ phân giải không gian" lấy "độ phong phú ngữ nghĩa".

> [!NOTE]
> ReLU không có ô riêng vì nó luôn đi ngay sau Conv/Linear và không làm đổi shape. Flatten và MaxPool có ô riêng nhưng đều **không có tham số để học**: chỉ có Conv và Linear mới được cập nhật khi training.

> [!NOTE]
> **Ý chính:** Conv = "tìm mẫu", Pool = "nén lại", Linear = "ra quyết định", ReLU = "bẻ cong để mạng học được quan hệ phức tạp".

#### Một điểm ở mỗi tầng "nhìn thấy" bao nhiêu pixel gốc

Mỗi giá trị trong feature map được tính từ một vùng của ảnh đầu vào gọi là **receptive field** (vùng tiếp nhận). Càng đi sâu, vùng này càng lớn ra:

| Tầng | Một điểm nhìn thấy | Vì sao |
| --- | --- | --- |
| ① Ảnh vào | 1x1 pixel | Chính nó |
| ② Conv1 3x3 | 3x3 pixel | Kernel 3x3 gom 9 pixel lân cận thành 1 số |
| ③ Pool1 2x2 | 4x4 pixel | Gom 2x2 điểm của Conv1, mỗi điểm đã thấy 3x3 (xếp chồng nhau 1 hàng) nên tổng cộng 4x4 |
| ④ Conv2 3x3 | 8x8 pixel | Gom 3x3 điểm của Pool1, mỗi điểm cách nhau 2 pixel trên ảnh gốc và đã thấy 4x4, nên trải ra 8x8 |
| ⑤ Pool2 2x2 | 10x10 pixel | Gom 2x2 điểm của Conv2 (đã thấy 8x8, chồng nhau) nên tổng cộng 10x10 |
| ⑥ Flatten | 10x10 pixel mỗi số | Chỉ đổi hình dạng, không thay đổi ý nghĩa |
| ⑦ ⑧ Linear | Toàn bộ 28x28 | Mỗi neuron nối với cả 1600 đặc trưng trải khắp ảnh |

Điểm đáng chú ý: sau Pool2, mỗi ô của feature map 5x5 đã **đại diện cho vùng 10x10 pixel** trên ảnh gốc - lớn gấp 4 lần ô đó. Đó là lý do tầng sau có thể "hiểu" mẫu lớn như vòng cung hay hình khép kín, dù kernel chỉ 3x3: ==kích thước kernel nhỏ nhưng tầm nhìn tích lũy dần theo chiều sâu==.

Công thức tổng quát: nếu tầng trước có receptive field $r$ và bước nhảy tích lũy $j$ (khoảng cách trên ảnh gốc giữa 2 ô liền kề), thì một tầng kernel $k$ có:

$$r_{moi} = r + (k - 1) \times j, \qquad j_{moi} = j \times stride$$

Ví dụ ④ Conv2: $r = 4 + (3-1) \times 2 = 8$, vì sau Pool1 mỗi bước trên feature map tương ứng 2 pixel trên ảnh gốc.

> [!NOTE]
> **Ý chính:** Tầng đầu mỗi điểm chỉ thấy vài pixel (nét nhỏ), tầng giữa thấy vùng chục pixel (vòng cung, góc), tầng Linear thấy cả ảnh (toàn cục). CNN không cần neuron nào nhìn hết từ đầu vì tầm nhìn tự nới rộng theo chiều sâu.

### Tầng Conv: trích đặc trưng cục bộ

**Cơ chế:** một kernel 3x3 là ma trận 9 số trượt qua ảnh. Tại mỗi vị trí, nhân từng cặp phần tử của kernel với vùng ảnh bên dưới rồi cộng lại thành một số. Trượt hết ảnh được một bảng số gọi là **feature map** (bản đồ đặc trưng): chỗ nào ảnh giống mẫu của kernel thì số càng lớn.

```mermaid
flowchart LR
    A["Vùng ảnh 3x3"] --> B["Nhân từng cặp<br />với kernel 3x3"]
    B --> C["Cộng 9 tích"]
    C --> D["1 số trong<br />feature map"]
    D --> E["Trượt sang<br />vị trí kế tiếp"]
    E --> A
```

> [!IMPORTANT]
> **Mỗi lần trượt kernel chỉ sinh ra MỘT số duy nhất, không phải một ma trận 3x3.** 9 phép nhân theo cặp rồi cộng hết thành một tổng, tổng đó đi vào đúng một ô của feature map:
>
> ```text
> Vùng ảnh 3x3      Kernel 3x3        Từng tích
> [0  0  9]         [-1  0  1]        [ 0   0   9]
> [0  0  9]    *    [-2  0  2]   =    [ 0   0  18]   -->  y = 36
> [0  0  9]         [-1  0  1]        [ 0   0   9]
> ```
>
> Kernel trên dò cạnh dọc có nét sáng bên phải: vùng chứa cạnh cho số lớn (36), vùng đều màu cho số gần 0. Muốn có feature map 26x26 thì phải trượt kernel qua 26x26 = 676 vị trí, mỗi vị trí sinh đúng một số.

Dưới dạng công thức, ô $(i, j)$ của feature map là tổng có trọng số của vùng ảnh $k \times k$ tương ứng:

$$y_{i,j} = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} x_{i+u,\,j+v} \cdot k_{u,v} + b$$

$x_{i+u,\,j+v}$ là pixel trong vùng đang nhìn, $k_{u,v}$ là trọng số kernel, $b$ là bias. Khi input có $C$ kênh (tầng conv thứ hai nhìn 32 kênh), mỗi kernel là một khối $C \times k \times k$ và tổng chạy trên cả chiều kênh:

$$y_{i,j} = \sum_{c=0}^{C-1} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} x_{c,\,i+u,\,j+v} \cdot k_{c,u,v} + b$$

Mỗi kênh ra dùng một kernel riêng: `Conv2d(1, 32, 3)` có 32 kernel $1 \times 3 \times 3$, `Conv2d(32, 64, 3)` có 64 kernel $32 \times 3 \times 3$.

> [!NOTE]
> Phép trên thực ra là **cross-correlation** (tương quan chéo). "Convolution" đúng nghĩa trong toán còn lật kernel 180° trước khi trượt, nhưng deep learning bỏ bước lật vì kernel tự học nên lật hay không không đổi bản chất. Tên "CNN" là quy ước lịch sử.

`nn.Conv2d(1, 32, kernel_size=3)` nghĩa là:

| Tham số | Giá trị | Ý nghĩa |
| --- | --- | --- |
| Kênh vào | 1 | Ảnh xám có 1 kênh (ảnh màu là 3) |
| Kênh ra | 32 | Học 32 kernel khác nhau, mỗi kernel chuyên một mẫu. Output là 32 feature map xếp chồng, ghi theo format `(kênh, cao, rộng)` |
| Kernel | 3x3 | Mỗi lần chỉ nhìn vùng 3x3 pixel, đủ để thấy cạnh và góc |

**Vì sao 28x28 thành 26x26?** Kernel chỉ đặt được vào chỗ còn đủ 3x3 pixel nên viền ngoài bị mất. Công thức (không padding, stride 1):

$$n_{out} = n_{in} - k + 1$$

Kiểm tra: $28 - 3 + 1 = 26$. Với tầng conv thứ hai: $13 - 3 + 1 = 11$.

**Điểm mấu chốt: kernel tự học.** Ở Project 1, kernel sharpen do người chọn sẵn. Ở đây 32 kernel khởi tạo ngẫu nhiên, qua training tự biến thành các bộ lọc hữu ích: kernel này phản ứng mạnh với cạnh ngang, kernel kia với cạnh dọc, nét cong, góc gãy.

Tầng conv thứ hai (`nn.Conv2d(32, 64, 3)`) không nhìn pixel nữa mà nhìn 32 feature map của tầng trước, nên học được cách **kết hợp** mẫu nhỏ thành mẫu lớn:

```mermaid
flowchart LR
    A["Pixel"] --> B["Cạnh, nét ngắn<br />(conv 1)"]
    B --> C["Góc, cung, vòng<br />(conv 2)"]
    C --> D["Cả chữ số<br />(linear)"]
```

Hai lý do conv mạnh hơn duỗi phẳng:

- **Nhìn cục bộ:** chỉ quan tâm các pixel gần nhau, đúng bản chất nét chữ.
- **Chia sẻ trọng số:** cùng một kernel dùng cho mọi vị trí, nên phát hiện được cạnh ở bất kỳ đâu trong ảnh. Tầng conv đầu chỉ có $3 \times 3 \times 32 + 32 = 320$ tham số, so với hàng trăm nghìn nếu dùng Linear tương đương.

> [!TIP]
> **Mẹo nhớ:** số tham số của Conv2d = `kênh_vào x kênh_ra x k x k + kênh_ra` (phần cộng thêm là bias). Tính thử cho `Conv2d(32, 64, 3)`: $32 \times 64 \times 9 + 64 = 18.496$.

### Tầng MaxPool: nén và bền với dịch chuyển

**Cơ chế:** chia feature map thành các khối 2x2 không chồng lấp, mỗi khối chỉ giữ **giá trị lớn nhất**.

```text
Khối 2x2        Kết quả
[1  3]
[0  2]   --->   3      (giữ max)
```

Viết thành công thức, ô $(i, j)$ của output là max của khối $2 \times 2$ tương ứng:

$$y_{i,j} = \max_{0 \le u < 2,\; 0 \le v < 2} x_{2i+u,\;2j+v}$$

Feature map 32x26x26 thành 32x13x13: mỗi chiều giảm một nửa, số kênh giữ nguyên, và **không có tham số nào để học**.

Ba tác dụng:

- **Tiết kiệm:** tầng sau xử lý dữ liệu ít hơn 4 lần.
- **Bền với dịch chuyển:** nét chữ lệch 1-2 pixel thì giá trị max trong khối 2x2 gần như không đổi, nên model không cần học riêng số "7" nằm lệch trái hay lệch phải.
- **Nới rộng tầm nhìn:** sau pooling, mỗi ô của feature map đại diện cho vùng lớn hơn trên ảnh gốc, tầng conv tiếp theo nhìn được mẫu to hơn.

> [!NOTE]
> Lấy max thay vì trung bình vì câu hỏi đặt ra là "mẫu này có xuất hiện quanh đây không?". Max giữ lại tín hiệu mạnh nhất, còn trung bình sẽ pha loãng nó.

Với kích thước lẻ, PyTorch làm tròn xuống: $11 / 2 \to 5$ (hàng/cột thừa bị bỏ).

### Tầng Linear: phân loại

Sau hai vòng conv + pool, ảnh đã thành 64 feature map kích thước 5x5. **Flatten** duỗi hết thành một vector $64 \times 5 \times 5 = 1600$ số, đóng vai trò bản "tóm tắt đặc trưng" của ảnh.

- `nn.Linear(1600, 128)`: học tổ hợp các đặc trưng (kiểu "có vòng trên và nét dọc dưới" gợi ý số 9), nén 1600 số còn 128 đặc trưng cô đọng.
- `nn.Linear(128, 10)`: tầng cuối có đúng 10 neuron, mỗi neuron chấm điểm cho một chữ số. Neuron nào cao nhất thì đó là dự đoán.

Mỗi tầng Linear là một phép nhân ma trận:

$$\mathbf{y} = W\mathbf{x} + \mathbf{b}, \qquad y_i = \sum_{j} w_{ij}\,x_j + b_i$$

Với `Linear(1600, 128)`: $\mathbf{x}$ là vector 1600 số, $W$ là ma trận $128 \times 1600$, $\mathbf{b}$ gồm 128 bias. Mỗi neuron $i$ tính tổng có trọng số của toàn bộ input, giống hệt phép tính của conv nhưng "kernel" nhìn hết 1600 số thay vì chỉ một vùng $3 \times 3$.

Đây là chỗ duỗi phẳng hợp lý: đến đây thông tin không gian đã được tóm vào đặc trưng, việc phân loại không cần biết mẫu nằm ở đâu nữa.

> [!TIP]
> **Bài toán 10 lớp thì tầng cuối có 10 neuron.** Đổi sang bài toán 26 chữ cái thì sửa thành 26, các tầng trước giữ nguyên.

### ReLU: hàm kích hoạt

$$\mathrm{ReLU}(x) = \max(0, x)$$

Giữ nguyên số dương, biến số âm thành 0. Đặt sau mỗi tầng Conv và Linear, **trừ tầng Linear cuối cùng** (tầng cuối cần xuất điểm số thô, có thể âm).

**Vì sao bắt buộc phải có?** Nếu không có nó, xếp chồng nhiều phép nhân ma trận chỉ tương đương **một** phép nhân duy nhất (tích của các phép tuyến tính vẫn là tuyến tính): mạng 10 tầng cũng ==không mạnh hơn mạng 1 tầng==. ReLU chèn điểm "gãy" vào giữa các tầng nên mạng học được quan hệ cong, gấp khúc, ví dụ "kích hoạt mạnh khi có đồng thời nét ngang và nét cong" thay vì chỉ cộng dồn tín hiệu.

### Bảng tổng kết các tầng

| Tầng | Shape ra | Tham số học | Vai trò |
| --- | --- | --- | --- |
| Input | 1x28x28 | 0 | Ảnh xám |
| Conv(1, 32, 3) + ReLU | 32x26x26 | 320 | Tìm cạnh, nét ngắn |
| MaxPool(2) | 32x13x13 | 0 | Nén, bền dịch chuyển |
| Conv(32, 64, 3) + ReLU | 64x11x11 | 18.496 | Ghép thành góc, cung |
| MaxPool(2) | 64x5x5 | 0 | Nén tiếp |
| Flatten | 1600 | 0 | Duỗi để phân loại |
| Linear(1600, 128) + ReLU | 128 | 204.928 | Tổ hợp đặc trưng |
| Linear(128, 10) | 10 | 1.290 | Điểm số cho 10 chữ số |

Tổng cộng khoảng **225 nghìn** tham số, hơn 90% nằm ở tầng Linear đầu tiên.

> [!TIP]
> **Mẹo debug shape:** khi gặp lỗi `mat1 and mat2 shapes cannot be multiplied`, gần như chắc chắn số đầu vào của `Linear` đầu tiên sai. Cách chắc ăn: in `x.shape` ngay trước Flatten rồi lấy tích các chiều (trừ batch).

### Mở rộng: tích chập 1D và 3D

Chữ "2D" trong `Conv2d` chỉ số chiều mà kernel **trượt** trên đó, không phải số chiều của tensor (tensor vào Conv2d vẫn là 4 chiều: batch x kênh x cao x rộng). Cùng ý tưởng "kernel trượt dò mẫu cục bộ", PyTorch có `Conv1d` và `Conv3d` cho dữ liệu tương ứng.

| | Conv1d | Conv2d | Conv3d |
| --- | --- | --- | --- |
| Kernel trượt theo | 1 trục (thời gian, vị trí trong chuỗi) | 2 trục (cao x rộng) | 3 trục (cao x rộng x thời gian/sâu) |
| Shape input | batch x kênh x dài | batch x kênh x H x W | batch x kênh x D x H x W |
| Một "điểm" nhìn thấy | Một đoạn chuỗi k bước | Một vùng k x k pixel | Một khối k x k x k voxel |
| Mẫu nó dò được | Chuỗi sự kiện ngắn theo thời gian | Cạnh, góc, kết cấu trong ảnh | Chuyển động, khối 3D |

Ứng dụng tiêu biểu:

- **Conv1d - dữ liệu chuỗi và thời gian:**
  - Âm thanh: dò từ khóa ("OK Google"), phân loại tiếng động, nhận dạng giọng trên waveform.
  - Văn bản: phân loại cảm xúc câu, dò mẫu ký tự (trước thời Transformer, Conv1d là cách chính để xử lý text).
  - Chuỗi số: ECG để phát hiện nhịp tim bất thường, cảm biến IoT để phát hiện bất thường, giá cổ phiếu.
  - Sinh học: quét chuỗi DNA/protein để tìm motif.
- **Conv2d - dữ liệu lưới 2 chiều:** ảnh như trong project này, ngoài ra còn spectrogram của audio (biểu diễn âm thanh thành "ảnh" tần số x thời gian), bản đồ nhiệt, dữ liệu bán dẫn.
- **Conv3d - dữ liệu khối:**
  - Video: nhận dạng hành động (đang chạy, đang ngã), trục thứ ba là thời gian nên kernel dò được mẫu chuyển động như "nét chéo đang trôi sang phải".
  - Y khoa: phân tích khối CT/MRI (mỗi "ảnh" là một lát cắt, xếp chồng thành khối 3D) để dò khối u theo cả chiều sâu.
  - Khoa học: mô phỏng khí tượng, vật liệu, dữ liệu voxel trong in 3D.

> [!NOTE]
> **Ý chính:** Conv1d/2d/3d là cùng một phép toán, chỉ khác số chiều kernel trượt. Chọn loại nào phụ thuộc dữ liệu có bao nhiêu trục "liền nhau có ý nghĩa": chuỗi thời gian là 1, ảnh là 2, video và khối quét là 3.

## Huấn luyện hoạt động thế nào

```mermaid
flowchart LR
    A["Lấy 1 batch"] --> B["Forward<br />model đoán"]
    B --> C["Loss<br />đo mức sai"]
    C --> D["Backward<br />tính gradient"]
    D --> E["Optimizer<br />chỉnh tham số"]
    E --> A
```

Đúng bốn bước lặp đi lặp lại cho mỗi batch:

1. **Forward:** đưa ảnh qua model, nhận 10 điểm số.
2. **Loss:** `CrossEntropyLoss` so 10 điểm số với nhãn đúng, trả về một số đo mức sai. Càng nhỏ càng tốt.
3. **Backward:** PyTorch tự tính **gradient** của loss theo từng tham số, cho biết chỉnh tham số nào theo hướng nào thì loss giảm.
4. **Step:** `Adam` cập nhật tham số theo hướng giảm loss.

Bước 2 và 4 viết dưới dạng công thức như sau. Gọi 10 điểm số thô của model là $z_0, z_1, \dots, z_9$ (logit) và nhãn đúng là $y$:

$$\mathcal{L} = -z_y + \log \sum_{j=0}^{9} e^{z_j}$$

Đây chính là $-\log$ của xác suất softmax tại nhãn đúng: model bị phạt càng nặng khi nó gán xác suất càng thấp cho đáp án đúng. Loss của một batch là trung bình trên các ảnh trong batch. Optimizer rồi cập nhật từng tham số $\theta$ theo:

$$\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}$$

$\eta$ là learning rate; $\nabla_\theta \mathcal{L}$ là gradient, do `loss.backward()` tính bằng **quy tắc chuỗi (chain rule)** lan truyền ngược từ loss về từng tầng. `SGD` áp dụng đúng công thức này; `Adam` là biến thể ==tự điều chỉnh độ lớn bước riêng cho từng tham số== nên thường hội tụ nhanh và ít nhạy với `lr` hơn.

Các thuật ngữ cần nhớ:

| Thuật ngữ | Ý nghĩa |
| --- | --- |
| Epoch | Một lần duyệt hết toàn bộ tập train |
| Learning rate (`lr`) | Độ lớn mỗi bước chỉnh. Quá lớn: nhảy qua đáp án. Quá nhỏ: học chậm |
| Gradient | "La bàn" chỉ hướng làm loss giảm nhanh nhất |
| Optimizer | Thuật toán dùng gradient để cập nhật tham số (Adam, SGD) |

> [!TIP]
> **Hình dung:** training giống xuống núi trong sương mù. Gradient là độ dốc dưới chân, learning rate là độ dài mỗi bước, loss là độ cao hiện tại.

Ẩn dụ đó trên bề mặt loss: ==mỗi chấm là một batch (một lần `optimizer.step()`), mỗi màu là một epoch==. Model xuất phát từ weights ngẫu nhiên trên sườn đồi và lần theo gradient xuống đáy thung lũng, điểm cuối chính là bộ weights được lưu thành `mnist_cnn.pt`:

![Bề mặt loss trong quá trình train: vòng tròn là weights khởi tạo ngẫu nhiên trên sườn đồi, quỹ đạo chấm nhỏ đi xuống đáy thung lũng với mỗi chấm là một batch và mỗi màu là một epoch, ngôi sao ở đáy là bộ weights cuối được lưu thành mnist_cnn.pt](./img/train_loop.png)

> [!NOTE]
> Bề mặt trên chỉ là minh họa 2 chiều. Bề mặt loss thật có ~225.000 chiều (mỗi tham số một chiều), không vẽ được - nhưng bản chất vẫn vậy: gradient chỉ hướng, optimizer bước theo, loss giảm dần.

> [!WARNING]
> Trong PyTorch phải gọi `optimizer.zero_grad()` trước mỗi lần `loss.backward()`, nếu không gradient của batch cũ bị cộng dồn vào batch mới và training đi sai hướng.

Muốn hiểu sâu từng bước, xem [Training model: hiểu trọn quá trình huấn luyện](./03-training-model).

### CrossEntropyLoss: đo "sai bao nhiêu"

Tầng Linear cuối cho ra 10 **logit**: điểm số thô, có thể âm, có thể lớn hơn 1, chưa phải xác suất. `nn.CrossEntropyLoss` gói hai phép toán trong một:

1. **Softmax:** ép 10 logit thành 10 số dương cộng lại bằng 1, đọc như "mức tự tin vào từng chữ số".
2. **Negative log-likelihood (NLL):** lấy xác suất tại nhãn đúng $p_y$ và trả về $-\log p_y$. Chỉ ==một con số này== quyết định loss.

$$\mathcal{L} = \underbrace{-\log}_{\text{NLL}} \; \underbrace{\frac{e^{z_y}}{\sum_j e^{z_j}}}_{\text{softmax}}$$

Đây chính là công thức $\mathcal{L} = -z_y + \log\sum_j e^{z_j}$ ở phần trên, viết tách ra để thấy hai thành phần. Ví dụ nhãn đúng là 7 và model xuất logit sao cho $p_7 = 0.6$: loss = $-\ln 0.6 \approx 0.51$. Nếu model tự tin hơn, $p_7 = 0.95$: loss chỉ còn $\approx 0.05$. Loss của cả batch là trung bình cộng trên các ảnh: $L = \frac{1}{N}\sum_i \mathcal{L}_i$.

#### Vì sao lấy -log thay vì trừ trực tiếp

Đặc tính của $-\log p$: $p$ càng gần 0, phạt càng nặng và nặng theo cấp số nhân:

| $p_y$ (xác suất gán cho đáp án đúng) | Loss $-\ln p_y$ | Đọc là |
| --- | --- | --- |
| 1.00 | 0.00 | Chắc đúng, không phạt |
| 0.90 | 0.11 | Đúng và khá tự tin |
| 0.50 | 0.69 | Đoán đúng nhưng ngập ngừng |
| 0.10 | 2.30 | Đoán mò, đúng bằng loss lúc khởi tạo ($\ln 10$) |
| 0.01 | 4.61 | Tự tin sai, phạt rất nặng |
| 0.001 | 6.91 | Càng sai càng bị đẩy về phía cực trị |

Hai hệ quả quan trọng:

- **Phạt nặng kiểu "tự tin sai":** model khẳng định 99% là số 3 trong khi đáp án là 8 thì bị phạt gần như vô hạn. Gradient lúc này rất lớn nên lỗi được sửa mạnh ngay. Đây là lý do chọn $-\log$ chứ không chọn khoảng cách tuyến tính $1 - p_y$: với $1 - p_y$, sai ở mức 0.9 và 0.99 chỉ chênh nhau 0.09, không đủ áp lực sửa.
- **Chỉ nhãn đúng xuất hiện trong công thức:** 9 logit còn lại không có mặt trực tiếp, nhưng vì softmax bắt tổng bằng 1, đẩy $p_y$ lên đồng nghĩa kéo 9 xác suất kia xuống. Model học ra "đúng" bằng cách học cả "sai".

#### Vì sao tên là "cross entropy"

Entropy là khái niệm trong lý thuyết thông tin đo "độ bất ngờ trung bình" của một phân phối xác suất. Nhãn đúng có thể viết thành phân phối **one-hot**: 100% vào lớp đúng, 0% các lớp còn lại. Cross entropy đo khoảng cách giữa phân phối model dự đoán $p$ và phân phối one-hot $q$:

$$H(q, p) = -\sum_j q_j \log p_j$$

Vì $q$ là one-hot nên cả tổng rút gọn còn đúng $-\log p_y$, chính là công thức trên. Nói cách khác: loss này đo model "bất ngờ" bao nhiêu trước nhãn thật, theo thước đo thông tin.

#### Vì sao nhận logit thô, không nhận xác suất

`nn.CrossEntropyLoss` yêu cầu input là **logit thô** (output trực tiếp của `Linear`, chưa qua softmax). Bên trong nó tính log-softmax bằng thủ thuật log-sum-exp để tránh tràn số: $e^z$ với $z$ lớn có thể tràn float32, nhưng trừ đi $\max z$ trước khi lũy thừa thì kết quả không đổi mà an toàn. Hệ quả thực hành:

- Model ==không được== có `nn.Softmax` ở cuối. Thêm vào là softmax hai lần, training vẫn chạy nhưng học kém hiệu quả và rất khó phát hiện.
- `criterion(outputs, labels)` nhận `outputs` shape `(N, 10)` kiểu float và `labels` shape `(N,)` kiểu `long` chứa **chỉ số lớp** (0-9), không phải vector one-hot. DataLoader của MNIST trả sẵn đúng kiểu này.
- Lúc suy luận muốn lấy xác suất để hiển thị thì tự gọi `torch.softmax(outputs, dim=1)`.

### Optimizer: từ SGD đến Adam

`loss.backward()` cho biết mỗi tham số nên tăng hay giảm và mạnh bao nhiêu (gradient). ==Optimizer quyết định cú chỉnh cụ thể==: bước bao xa, theo hướng nào, có nhớ các bước trước không.

#### SGD: một cỡ bước cho mọi tham số

$$\theta \leftarrow \theta - \eta \, g_t$$

$g_t$ là gradient tại batch hiện tại, $\eta$ là learning rate. Đây là gradient descent thuần túy; chữ "S" (stochastic) vì gradient tính trên một batch ngẫu nhiên chứ không phải toàn bộ dataset. Ba điểm yếu:

- **Một lr cho ~225k tham số:** mọi tham số đi cùng cỡ bước, dù gradient của chúng chênh nhau hàng trăm lần về độ lớn.
- **Zig-zag ở thung lũng dài:** ở nơi bề mặt loss dốc ngang nhưng thoải dọc, gradient liên tục đổi chiều ngang nên SGD nhảy qua lại, tiến về đáy rất chậm.
- **Nhạy với lr:** đổi lr một chút là kết quả train khác hẳn, nên phải tune kỹ.

#### Momentum: thêm "quán tính"

$$v_t = \beta\, v_{t-1} + g_t, \qquad \theta \leftarrow \theta - \eta\, v_t$$

Thay vì bước theo gradient của riêng batch hiện tại, bước theo **trung bình trượt** của các gradient gần đây ($\beta$ thường là 0.9). Hình dung quả bóng lăn xuống dốc: dao động ngang triệt tiêu lẫn nhau, hướng xuống dốc cộng dồn thành tốc độ, và quán tính giúp lướt qua cả những đoạn bằng phẳng nơi gradient gần bằng 0.

```mermaid
flowchart LR
    A["SGD<br />zig-zag qua lại<br />tiến chậm"] --- B["+ Momentum<br />lướt thẳng<br />theo quán tính"] --- C["Adam<br />mỗi tham số<br />một tốc độ riêng"]
```

#### Adam: mỗi tham số một "tốc độ" riêng

Adam (Adaptive Moment Estimation, 2014) gộp momentum với một ý tưởng nữa: **chuẩn hóa bước đi theo độ lớn gradient của riêng tham số đó**. Nó duy trì hai trung bình trượt cho mỗi tham số:

$$\hat{m}_t \approx \text{trung bình gradient} \quad (\text{hướng đang đi, như momentum})$$

$$\hat{v}_t \approx \text{trung bình gradient bình phương} \quad (\text{độ lớn và độ nhiễu của gradient})$$

$$\theta \leftarrow \theta - \eta \, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Trực giác:

- **Tử số $\hat{m}$** là momentum: đi theo hướng trung bình của nhiều batch, không theo một batch đơn lẻ.
- **Mẫu số $\sqrt{\hat{v}}$** tự co giãn bước: tham số có gradient lớn và nhiễu ($\hat{v}$ lớn) thì bước tự nhỏ lại; tham số có gradient nhỏ nhưng đều đặn ($\hat{v}$ nhỏ) thì bước tương đối lớn lên. ==Mỗi tham số tự có "learning rate" riêng==, dù bạn chỉ set một `lr`.
- $\epsilon$ (mặc định `1e-8`) chỉ để tránh chia cho 0.

| | SGD | SGD + momentum | Adam |
| --- | --- | --- | --- |
| Bước đi theo | Gradient batch hiện tại | Trung bình gradient (quán tính) | Trung bình gradient, chia độ lớn riêng |
| lr cho từng tham số | Chung một lr | Chung một lr | Tự co giãn theo từng tham số |
| Nhạy với lr | Cao | Trung bình | Thấp, `lr=1e-3` thường chạy ổn ngay |
| Hội tụ | Chậm, cần tune | Nhanh hơn SGD | Thường nhanh nhất trong số ba |

> [!TIP]
> `lr=1e-3` là giá trị khởi đầu an toàn của Adam, đến mức nhiều người gọi nó là "default lr". Muốn ổn định hơn nữa thì dùng `AdamW` (Adam + tách riêng weight decay), cú pháp y hệt: `torch.optim.AdamW(model.parameters(), lr=1e-3)`.

> [!NOTE]
> Adam nhanh và dễ dùng nhưng không phải lúc nào cũng cho model tổng quát tốt nhất. Với các mạng ảnh lớn, SGD + momentum tune kỹ đôi khi đạt test accuracy cao hơn Adam. Với MNIST và mạng nhỏ thì chênh lệch không đáng kể, cứ Adam mà train.

> [!NOTE]
> **Ý chính:** `CrossEntropyLoss` = softmax + $-\log$ xác suất nhãn đúng, phạt "tự tin sai" theo cấp số nhân. Optimizer quyết định cách dùng gradient: SGD đi một cỡ bước cho tất cả, Adam tự co giãn bước cho từng tham số nên ít phải tune.

### Overfitting

Train accuracy tăng nhưng test accuracy chững hoặc giảm nghĩa là model **học thuộc** dữ liệu train thay vì học quy luật.

| Dấu hiệu | Train acc | Test acc | Chẩn đoán |
| --- | --- | --- | --- |
| Đang học tốt | Tăng | Tăng theo | Bình thường |
| Overfitting | Rất cao | Chững hoặc giảm | Học thuộc, cần regularization/augmentation |
| Underfitting | Thấp | Thấp | Model quá yếu hoặc train chưa đủ |

> [!NOTE]
> Overfitting là ==cái bẫy trung tâm của ML==. Project 3 sẽ đối phó bằng data augmentation.

## Đánh giá

- **Test accuracy:** tỉ lệ đoán đúng trên tập chưa thấy, ==thước đo công bằng duy nhất==.
- **Confusion matrix:** bảng nhãn đúng × nhãn đoán. Đường chéo là đoán đúng, ô ngoài đường chéo cho biết model nhầm theo kiểu nào (MNIST hay nhầm 4↔9, 5↔3).
- **Softmax:** biến 10 điểm số thô thành phân phối xác suất (cộng lại bằng 1).

$$\mathrm{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

> [!TIP]
> Độ tin cậy softmax thấp thường đi kèm dự đoán sai. Đặt ngưỡng (ví dụ dưới 70% thì trả lời "không chắc") là cách đơn giản để model "biết lúc mình không biết".

> [!TIP]
> Khi accuracy đã 99%, đừng chỉ nhìn con số. Mở ra xem 20 ảnh bị đoán sai: nhiều ảnh trong đó chính con người cũng khó đọc, và nó cho bạn biết điểm yếu thực sự của model.

## Domain shift

Model chỉ giỏi trên dữ liệu **giống** dữ liệu nó học. Ảnh chữ tự chụp khác ảnh MNIST ở nhiều điểm:

| MNIST | Ảnh tự chụp |
| --- | --- |
| Nét trắng trên nền đen | Thường nét đen trên nền trắng |
| 28x28, chữ nằm giữa | Kích thước lớn, lệch vị trí, nghiêng |
| Xám, sạch, không nhiễu | Có bóng đổ, nhiễu, nền giấy |

```mermaid
flowchart LR
    A["Ảnh chụp"] --> B["Xám hóa"]
    B --> C["Nhị phân + đảo màu<br />(nét trắng, nền đen)"]
    C --> D["Cắt sát chữ"]
    D --> E["Resize 28x28<br />căn giữa"]
    E --> F["Normalize<br />như lúc train"]
    F --> G["Model"]
```

Hiện tượng model giỏi trên tập test nhưng kém trên dữ liệu thật khác phân phối gọi là **domain shift**, ==một trong những vấn đề lớn nhất khi đem ML ra thực tế==.

> [!WARNING]
> Lỗi số một khi test ảnh tự vẽ: quên **đảo màu** (nền trắng, nét đen). Model nhìn thấy "nền sáng" và đoán bừa. Hãy `imshow` ảnh sau tiền xử lý để chắc chắn nó trông giống ảnh MNIST.

## Tổng kết

```mermaid
mindmap
  root((MNIST và CNN))
    Dữ liệu
      Train 60k, test 10k
      Tensor NCHW
      Batch và Normalize
    Model
      Conv: tìm mẫu
      Pool: nén
      Linear: quyết định
      ReLU: phi tuyến
    Huấn luyện
      Forward
      Loss
      Backward
      Step
    Đánh giá
      Test accuracy
      Confusion matrix
      Softmax
    Thực tế
      Overfitting
      Domain shift
      Tiền xử lý ảnh
```

Năm câu để nhớ cả bài:

1. Machine learning là đưa ví dụ có nhãn để máy **tự tìm quy tắc**, thay vì người viết quy tắc.
2. CNN giữ cấu trúc 2 chiều của ảnh: **Conv tìm mẫu, Pool nén, Linear quyết định**.
3. Training là vòng lặp **đoán → đo sai → chỉnh tham số**, lặp qua nhiều batch và epoch.
4. Chỉ **test accuracy** (trên dữ liệu chưa thấy) mới phản ánh năng lực thật.
5. Ngoài đời dữ liệu khác MNIST (domain shift) nên **tiền xử lý phải đưa ảnh về giống MNIST**.

## Kiến thức cần nắm

Tự kiểm tra: nếu giải thích được ngắn gọn bằng lời của mình thì bạn đã nắm.

| Chủ đề | Bạn cần trả lời được |
| --- | --- |
| Dữ liệu | Vì sao tách train/test? `(64, 1, 28, 28)` nghĩa là gì? Vì sao phải normalize? |
| Conv | Kernel làm gì? Vì sao 28 thành 26? Vì sao kernel "tự học" là điểm khác Project 1? |
| Pool | Vì sao lấy max? Pool có tham số không? |
| ReLU | Bỏ ReLU thì mạng 10 tầng khác gì mạng 1 tầng? |
| Linear | Vì sao tầng cuối có đúng 10 neuron và không có ReLU? |
| Training | Loss, gradient, optimizer, learning rate, epoch khác nhau thế nào? CrossEntropyLoss phạt nặng nhất kiểu sai nào? Adam khác SGD ở điểm gì? |
| Đánh giá | Overfitting nhận ra bằng dấu hiệu nào? Confusion matrix đọc ra sao? |
| Thực tế | Domain shift là gì? Vì sao ảnh tự chụp phải đảo màu và căn giữa? |

> [!TIP]
> Quay lại [Thực hành](./02-thuc-hanh) và thử trả lời từng dòng trong bảng này sau khi chạy xong code. Dòng nào còn mơ hồ thì đọc lại đúng mục đó ở trên.

## Góc chuyên gia

### Hiểu lầm phổ biến

| Hiểu lầm | Sự thật |
| --- | --- |
| "Train accuracy 99% nghĩa là model tốt" | Chỉ test accuracy mới đáng tin. Train cao mà test thấp là overfitting |
| "Nhiều tầng hơn luôn tốt hơn" | Với MNIST, mạng 2 tầng conv đã ~99%. Thêm tầng chỉ tốn thời gian, có khi còn overfit |
| "Softmax 99% nghĩa là model chắc chắn đúng" | Model có thể tự tin sai, nhất là với ảnh lạ khác hẳn dữ liệu train (domain shift) |
| "Model hiểu chữ số như con người" | Nó chỉ khớp mẫu thống kê. Ảnh toàn nhiễu vẫn bị ép phải chọn một trong 10 số |
| "Lỗi là do model" | ==Phần lớn lỗi nằm ở dữ liệu và tiền xử lý== |

### Mẹo và thủ thuật

> [!TIP]
> **Overfit một batch trước.** Trước khi train đầy đủ, thử train trên đúng 1 batch nhỏ nhiều lần. Loss phải về gần 0. Nếu không, code có bug (sai nhãn, quên `step`, sai shape) và train cả dataset cũng vô ích.

> [!TIP]
> **Kiểm tra loss ban đầu.** Với 10 lớp và model chưa học, loss kỳ vọng khoảng $\ln 10 \approx 2.30$. Thấy loss đầu tiên lệch xa con số này (ví dụ 50) thì khởi tạo hoặc normalize đang có vấn đề.

> [!TIP]
> **Đặt seed để tái lập kết quả:** `torch.manual_seed(42)`. Không có seed, mỗi lần chạy accuracy lệch nhẹ vì khởi tạo trọng số và shuffle ngẫu nhiên.

> [!TIP]
> **Luôn nhìn dữ liệu bằng mắt**, cả ảnh đầu vào lẫn ảnh sau tiền xử lý. Phần lớn bug trong computer vision lộ ra ngay khi `imshow`.

### Mở rộng khi bạn muốn đi xa hơn

| Kỹ thuật | Tác dụng | Khi nào dùng |
| --- | --- | --- |
| `padding=1` trong Conv | Giữ nguyên kích thước (28 vẫn là 28), không mất viền | Khi muốn xếp nhiều tầng conv mà ảnh không co nhỏ quá nhanh |
| Dropout | Ngẫu nhiên tắt một phần neuron khi train, giảm học thuộc | Khi test acc thấp hơn train acc rõ rệt |
| Data augmentation | Xoay, dịch, phóng nhẹ ảnh train để tăng đa dạng | Khi dữ liệu ít hoặc cần chịu được ảnh ngoài đời (Project 3) |
| BatchNorm | Chuẩn hóa giữa các tầng, train nhanh và ổn định hơn | Khi mạng sâu hơn |
| LR scheduler | Giảm learning rate dần theo epoch | Khi loss dao động ở cuối quá trình train |
| Transfer learning | Dùng model đã train sẵn rồi tinh chỉnh | Khi bài toán thật, ảnh màu, ít dữ liệu |

> [!NOTE]
> **Receptive field (vùng nhìn):** mỗi ô sau conv đầu nhìn 3x3 pixel, nhưng sau MaxPool và conv thứ hai, mỗi ô nhìn được vùng khoảng 8x8 pixel của ảnh gốc. Đây là lý do xếp nhiều tầng giúp mạng nhìn "to" dần mà kernel vẫn chỉ 3x3.

### Kernel học được gì trong các bài toán CV khác

Ý tưởng "kernel = bộ dò mẫu" vẫn đúng với nhận diện vật thể, nhưng khả năng giải thích giảm dần khi đi sâu vào mạng.

- **Tầng đầu giống nhau ở mọi CNN:** dù train trên MNIST, ImageNet hay ảnh y khoa, kernel đầu tiên đều hội tụ về dò cạnh theo nhiều hướng, dò góc và các mảng màu. Cạnh và màu là cấu trúc phổ quát của ảnh tự nhiên.
- **Tầng sâu ghép dần thành khái niệm:** mỗi kernel nhìn feature map của tầng trước nên dò "tổ hợp của các mẫu".

| Độ sâu | Kernel phản ứng với |
| --- | --- |
| Tầng 1 | Cạnh, góc, mảng màu |
| Tầng 2-3 | Kết cấu: lưới, vân, vảy, lông, họa tiết lặp |
| Tầng 4-5 | Bộ phận: mắt, bánh xe, tai, chữ |
| Tầng cuối | Cả vật thể hoặc cảnh: mặt người, xe, chó |

Vì sao càng sâu càng khó đọc kernel:

- **Nhìn rộng hơn:** nhờ pooling và xếp chồng, mỗi ô tầng sâu có receptive field lớn dù kernel vẫn 3x3.
- **Kernel thật ra là 3x3xC:** ở tầng sâu, mỗi kernel nhìn đồng thời hàng chục đến hàng trăm kênh nên không vẽ ra thành "một hình cạnh" được.
- **Biểu diễn phân tán:** một khái niệm như "bánh xe" thường là tổ hợp nhiều kênh cùng sáng, một kênh cũng có thể tham gia nhiều khái niệm. Hiếm khi có "kernel số 37 = bánh xe".

Với **nhận diện vật thể (object detection)** như YOLO hay Faster R-CNN, phần thân trích đặc trưng (backbone) vẫn là Conv + Pool như trên. Khác biệt nằm ở đầu ra: thay vì Flatten rồi Linear ra 10 điểm, mạng dùng thêm các tầng conv để dự đoán, tại mỗi vị trí trên feature map, hộp bao (x, y, w, h) và nhãn lớp.

Khi không đọc nổi kernel, người ta "nhìn" bên trong mạng bằng:

| Kỹ thuật | Trả lời câu hỏi |
| --- | --- |
| Vẽ feature map từng tầng | Tầng này đang sáng ở đâu trên ảnh? |
| Activation maximization | Ảnh nào làm một kênh sáng nhất? |
| Grad-CAM | Model chọn lớp này vì nhìn vào vùng nào? |

> [!NOTE]
> Với MNIST, mạng nhỏ nên bạn có thể mở trực tiếp 32 kernel tầng đầu ra xem như ảnh 3x3 và thấy ngay cạnh, nét. Đó là lợi thế của bài nhập môn, còn với mạng lớn chỉ làm được ở vài tầng đầu.

### MNIST đã "giải xong"

MNIST là bài toán nhập môn: các mạng hiện đại đạt trên 99,7%, nên chênh lệch 99,0% và 99,3% không còn nhiều ý nghĩa thực tế. Giá trị của nó là **học quy trình**, ==không phải thi điểm==. Khi muốn thử thách thật, chuyển sang Fashion-MNIST (quần áo) hoặc CIFAR-10 (ảnh màu): cùng quy trình nhưng khó hơn nhiều.

> [!WARNING]
> Đừng tune hyperparameter dựa trên điểm test rồi báo cáo chính điểm đó: bạn đang "nhìn trộm" đáp án. Cách đúng là tách thêm tập validation để tune, test chỉ dùng chấm một lần cuối.

## Cheatsheet

| Tình huống | Cần nhớ |
| --- | --- |
| Shape ảnh PyTorch | `(N, C, H, W)` |
| Kích thước sau conv | $n - k + 1$ (không padding, stride 1) |
| Kích thước sau pool 2x2 | chia đôi, làm tròn xuống |
| Tầng cuối bài toán N lớp | `Linear(..., N)`, không ReLU |
| Một ô feature map | $y_{i,j} = \sum_{u,v} x_{i+u,j+v}\, k_{u,v} + b$ |
| Tầng Linear | $\mathbf{y} = W\mathbf{x} + \mathbf{b}$ |
| Loss phân loại | $\mathcal{L} = -z_y + \log \sum_j e^{z_j}$ (`CrossEntropyLoss` đã gồm softmax, đừng thêm lần nữa) |
| Cập nhật tham số | $\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal{L}$ |
| Optimizer mặc định | `torch.optim.Adam(model.parameters(), lr=1e-3)` |
| Input của CrossEntropyLoss | logit thô `(N, 10)` + nhãn chỉ số `(N,)` kiểu `long`, không phải one-hot |
| Mỗi batch | `zero_grad` → forward → loss → `backward` → `step` |
| Lúc đánh giá | `model.eval()` và `torch.no_grad()` |
| Transform lúc suy luận | Giống hệt lúc train |

> [!CAUTION]
> `CrossEntropyLoss` đã tích hợp sẵn softmax. Nếu bạn thêm softmax vào cuối model rồi mới đưa vào loss, training vẫn chạy nhưng học kém hiệu quả và rất khó nhận ra lỗi.

## Tiếp theo

- [Thực hành](./02-thuc-hanh)
- [Training model: hiểu trọn quá trình huấn luyện](./03-training-model)
- [Ôn tập và tự kiểm tra](./04-on-tap)
