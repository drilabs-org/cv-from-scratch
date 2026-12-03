---
title: "Ôn tập: Nhận diện chữ số viết tay với MNIST"
description: "Trang ôn tập Project 2: kiến thức bắt buộc phải nắm, mindmap tổng kết, quiz tự kiểm tra và FAQ để tự đối chiếu trước khi sang Project 3."
---

# Ôn tập: Nhận diện chữ số viết tay với MNIST

Trang này gom lại toàn bộ điều cần nhớ sau Project 2: từ [lý thuyết](./01-ly-thuyet), [thực hành](./02-thuc-hanh) đến [quá trình training](./03-training-model). Mục tiêu là trước khi sang Project 3, bạn tự kiểm chứng được mình thật sự nắm chương này chứ không chỉ "đã đọc qua".

Cách dùng theo thứ tự:

1. Chạy qua **checklist kiến thức bắt buộc**, đánh dấu mục nào chưa chắc.
2. Nhìn **mindmap**, tự kể lại từng nhánh bằng lời của mình.
3. Lật **flashcard** và làm bài **điền chỗ trống** để nhớ nhanh các điểm then chốt.
4. Xem **tab chẩn đoán** và **timeline vòng đời training** để biết triệu chứng nào ứng với nguyên nhân nào.
5. Làm **quiz**, xem mỗi lỗi sai là một chỗ cần đọc lại.
6. Mở **FAQ** để đối chiếu các câu hỏi hay vấp nhất.

## Kiến thức bắt buộc phải nắm

Ba nhóm dưới đây là điều kiện tối thiểu trước khi sang chương tiếp theo. Tự kiểm tra bằng cách ==trả lời không nhìn tài liệu==; mục nào tắc thì quay lại đúng trang tương ứng.

### Phải giải thích được

- [ ] Machine learning khác lập trình viết quy tắc tay (Project 1) ở chỗ nào.
- [ ] MNIST là gì: 70.000 ảnh xám 28x28, nhãn 0-9, 60k train + 10k test, vì sao được chọn làm bài nhập môn.
- [ ] Vì sao tách train/test, và validation set để làm gì.
- [ ] Vai trò từng loại tầng: Conv (tìm mẫu), MaxPool (nén, bền dịch chuyển), Flatten (đổi hình dạng), Linear (quyết định), ReLU (phi tuyến).
- [ ] Vì sao bỏ ReLU thì mạng 10 tầng không mạnh hơn mạng 1 tầng.
- [ ] Vì sao không duỗi phẳng ảnh ngay từ đầu nhưng lại flatten trước tầng Linear.
- [ ] Ý nghĩa loss, gradient, optimizer, learning rate, epoch trong một câu mỗi thuật ngữ.
- [ ] Overfitting và domain shift là gì, nhận ra bằng dấu hiệu nào.

### Phải đọc và viết được

- [ ] Đọc shape `(64, 1, 28, 28)` theo quy ước NCHW và khác gì `(H, W, C)` của OpenCV.
- [ ] Tính kích thước sau conv: $n_{out} = n_{in} - k + 1$ (28→26, 13→11) và sau pool 2x2 (chia đôi, làm tròn xuống).
- [ ] Tính số tham số của `Conv2d`: `kênh_vào x kênh_ra x k x k + kênh_ra`.
- [ ] Viết từ trí nhớ 5 dòng cốt lõi: `outputs` → `loss` → `zero_grad` → `backward` → `step`.
- [ ] Dùng đúng cặp `model.train()` / `model.eval()` + `torch.no_grad()`.
- [ ] Chạy `train.py` với `--epochs`, `--lr`, `--batch-size`, `--out`; load lại file `.pt` và predict một ảnh.

### Phải nhận diện được triệu chứng

- [ ] Accuracy kẹt quanh 0.10 → model chưa học gì, kiểm tra forward và nhãn.
- [ ] Loss thành `nan` → learning rate quá lớn.
- [ ] Train acc >> test acc → overfitting.
- [ ] Loss không giảm → quên `zero_grad`/`step` hoặc `lr` sai.
- [ ] Ảnh tự chụp đoán sai → lỗi tiền xử lý (đảo màu, căn giữa, normalize), không phải lỗi model.
- [ ] `mat1 and mat2 shapes cannot be multiplied` → số đầu vào của `Linear` đầu tiên sai.

## Bản đồ kiến thức

```mermaid
mindmap
  root((Ôn tập MNIST))
    Dữ liệu
      70k ảnh xám 28x28
      Train 60k vs Test 10k
      Tensor NCHW
      Batch size 64
      Normalize 0.1307 và 0.3081
    Kiến trúc CNN
      Conv kernel trượt tìm mẫu
      ReLU phi tuyến
      MaxPool nén giữ max
      Flatten duỗi phẳng
      Linear ra 10 logit
      Quy luật kênh tăng ảnh nhỏ
    Huấn luyện
      Forward model đoán
      Loss CrossEntropy
      Backward gradient
      Step cập nhật weights
      zero_grad mỗi batch
      Epoch vs iteration vs batch
    Đánh giá
      Test accuracy chưa thấy
      Confusion matrix
      Softmax độ tin cậy
      Overfitting vs underfitting
    Ra thực tế
      Domain shift
      Tiền xử lý giống MNIST
      File .pt là state_dict
      Task p2-digit
```

Mẹo dùng mindmap: che tài liệu, nhìn từng nhánh lá và tự hỏi "nhánh này nói về cái gì, vì sao nó tồn tại". Nhánh nào chỉ nhớ tên mà không kể được nội dung thì đó là ==lỗ hổng cần đọc lại==.

## Flashcard ghi nhớ nhanh

Bấm vào thẻ để lật, bấm hai bên để chuyển thẻ. Tự trả lời trước khi lật.

```flashcard
[
  {"front": "MNIST gồm những gì?", "back": "**70.000** ảnh xám 28x28, nhãn 0-9. Chia **60k train + 10k test**."},
  {"front": "Shape `(64, 1, 28, 28)` đọc thế nào?", "back": "Layout **NCHW**: 64 ảnh trong batch, 1 kênh (xám), cao 28, rộng 28. OpenCV thì dùng `(H, W, C)`."},
  {"front": "Vì sao tách train/test? Validation để làm gì?", "back": "Test là dữ liệu **chưa từng thấy** nên phản ánh năng lực thật. Validation dùng để chỉnh siêu tham số mà không đụng vào test."},
  {"front": "Vai trò Conv, MaxPool, Flatten, Linear, ReLU?", "back": "Conv: tìm mẫu. MaxPool: nén, bền dịch chuyển. Flatten: đổi hình dạng. Linear: quyết định. ReLU: phi tuyến."},
  {"front": "Bỏ ReLU thì mạng 10 tầng khác gì mạng 1 tầng?", "back": "Không mạnh hơn: nhiều phép tuyến tính nối nhau vẫn chỉ là **một phép tuyến tính**."},
  {"front": "Kích thước sau Conv 3x3 (không padding, stride 1)?", "back": "$n_{out} = n_{in} - k + 1$, ví dụ 28 → 26 và 13 → 11. Sau MaxPool 2x2: chia đôi, làm tròn xuống."},
  {"front": "Số tham số của `Conv2d`?", "back": "`kênh_vào x kênh_ra x k x k + kênh_ra` (phần cuối là bias)."},
  {"front": "5 dòng cốt lõi của training loop?", "back": "`outputs = model(x)` → `loss = criterion(outputs, y)` → `zero_grad()` → `loss.backward()` → `optimizer.step()`."},
  {"front": "`CrossEntropyLoss` có cần softmax trước nó không?", "back": "**Không**. Nó đã tích hợp softmax + NLL. Softmax chỉ dùng lúc suy luận để lấy xác suất."},
  {"front": "Loss batch đầu tiên hợp lý là bao nhiêu?", "back": "Khoảng $\\ln 10 \\approx 2.30$ (đoán mò đều 10 lớp)."},
  {"front": "Accuracy kẹt ~0.10 và loss `nan` nghĩa là gì?", "back": "Model chưa học gì. `nan` thường do **learning rate quá lớn**."},
  {"front": "File `.pt` lưu gì? Dùng lại thế nào?", "back": "Chỉ `state_dict` (tên tầng → weights). Phải dựng lại `DigitCNN()` rồi `load_state_dict()`."}
]
```

## Điền chỗ trống

Bấm vào ô để hiện đáp án, hoặc dùng nút Reveal all khi đã tự thử xong.

```cloze
Vòng lặp training: model {{c1::forward}} → tính {{c2::loss}} → {{c3::zero_grad}} → {{c4::backward}} → {{c5::step}}.
```

```cloze
Trong CNN, tầng {{c1::Conv}} tìm mẫu cục bộ, {{c2::MaxPool}} nén dữ liệu, {{c3::Flatten}} đổi hình dạng, và {{c4::Linear}} đưa ra quyết định với 10 {{c5::logit}} đầu ra.
```

```cloze
Một {{c1::batch}} là nhóm ảnh xử lý cùng lúc, một {{c2::iteration}} là một lần cập nhật weights, và một {{c3::epoch}} là duyệt hết tập train một lần.
```

```cloze
Train acc cao mà test acc thấp là dấu hiệu của {{c1::overfitting}}. Ảnh tự chụp đoán sai thường do {{c2::domain shift}} và lỗi {{c3::tiền xử lý}}.
```

## Chẩn đoán và tra cứu

Chuyển tab để xem từng nhóm tình huống hay gặp.

```tabs
[
  {"label": "Triệu chứng", "content": "| Triệu chứng | Nghi ngờ đầu tiên |\n| --- | --- |\n| Accuracy kẹt ~0.10 | Forward hoặc nhãn sai, model chưa học |\n| Loss thành `nan` | Learning rate quá lớn |\n| Train acc >> test acc | Overfitting |\n| Loss không giảm | Quên `zero_grad`/`step`, hoặc `lr` sai |\n| Ảnh tự chụp đoán sai | Tiền xử lý: đảo màu, căn giữa, normalize |\n| `mat1 and mat2 shapes cannot be multiplied` | Đầu vào `Linear` đầu tiên sai |"},
  {"label": "Learning rate", "content": "- **Quá lớn** (ví dụ `--lr 0.1`): loss dao động hoặc thành `nan`, acc kẹt ~0.10.\n- **Quá nhỏ** (ví dụ `0.00001`): loss vẫn giảm nhưng rất chậm, 3 epoch không đủ.\n- Điểm khởi đầu hợp lý: dùng giá trị mặc định của `train.py` rồi chỉnh theo từng bậc 10 lần."},
  {"label": "Train và Eval", "content": "```python\nmodel.train()\nfor images, labels in train_loader:\n    outputs = model(images)\n    loss = criterion(outputs, labels)\n    optimizer.zero_grad()\n    loss.backward()\n    optimizer.step()\n\nmodel.eval()\nwith torch.no_grad():\n    for images, labels in test_loader:\n        preds = model(images).argmax(dim=1)\n```\n\n`model.eval()` đổi hành vi một số tầng, `torch.no_grad()` tắt gradient. Hai việc khác nhau, cần cả hai."},
  {"label": "Ảnh tự vẽ", "content": "Kiểm tra theo thứ tự, trước khi nghi ngờ model:\n\n1. Đã **đảo màu** chưa (MNIST là nét trắng nền đen)?\n2. Chữ đã **căn giữa** và pad thành ô vuông chưa?\n3. Đã resize về 28x28 và **normalize** đúng 0.1307 và 0.3081 chưa?\n4. Nhìn ảnh 28x28 mà task `p2-digit` trả về: mắt người đọc được không?"}
]
```

## Vòng đời của một lần training

Đi qua từng giai đoạn để thấy dữ liệu và weights thay đổi thế nào.

```timeline
[
  {"time": "Bước 1", "title": "Nạp và chuẩn hóa dữ liệu", "description": "Đọc 60k ảnh train, normalize với mean 0.1307 và std 0.3081, chia thành batch 64 ảnh dạng NCHW."},
  {"time": "Bước 2", "title": "Forward", "description": "Batch đi qua Conv, ReLU, MaxPool, Flatten, Linear và ra 10 logit cho mỗi ảnh."},
  {"time": "Bước 3", "title": "Tính loss", "description": "`CrossEntropyLoss` đo mức sai. Batch đầu tiên quanh 2.30."},
  {"time": "Bước 4", "title": "Backward", "description": "Sau `zero_grad()`, `loss.backward()` tính gradient cho mọi weight."},
  {"time": "Bước 5", "title": "Cập nhật weights", "description": "`optimizer.step()` đẩy weights theo hướng giảm loss, độ lớn bước do learning rate quyết định. Lặp lại cho 938 iteration mỗi epoch."},
  {"time": "Bước 6", "title": "Đánh giá", "description": "Cuối mỗi epoch, `model.eval()` và `no_grad()` chấm trên tập test. So sánh train acc với test acc để phát hiện overfitting."},
  {"time": "Bước 7", "title": "Lưu và triển khai", "description": "`torch.save(model.state_dict(), ...)` ra file `.pt`, sau đó load lại để dùng trong task `p2-digit`."}
]
```

> [!NOTE]
> Ba điểm hay sai nhất của chương: ==zero_grad mỗi batch==, ==CrossEntropyLoss không cần softmax==, và ==ảnh tự chụp phải tiền xử lý giống MNIST==.

## Quiz tự kiểm tra

10 câu tổng hợp cả ba phần của chương. Đạt từ ==8/10 trở lên== là đủ điều kiện đi tiếp.

```quiz
{
  "id": "mnist-chu-so-viet-tay-on-tap",
  "title": "Ôn tập tổng hợp: MNIST và CNN",
  "mode": "exam",
  "questions": [
    {
      "type": "single",
      "question": "Một batch ảnh MNIST trong PyTorch có `shape` là `[64, 1, 28, 28]`. Con số 64 đứng đầu là gì?",
      "options": ["Số ảnh trong batch", "Số kênh màu", "Số tầng của mạng", "Số lớp phân loại"],
      "answer": 0,
      "explanation": "PyTorch dùng layout NCHW: N (batch size) đứng đầu, rồi C (kênh), H, W. Ảnh xám nên C=1. OpenCV thì ngược lại, dùng (H, W, C)."
    },
    {
      "type": "single",
      "question": "Vì sao phải chấm điểm model trên tập test thay vì tập train?",
      "options": ["Vì tập test là dữ liệu model chưa từng thấy nên phản ánh năng lực thật", "Vì tập test có nhiều ảnh hơn nên điểm chính xác hơn", "Vì tập train không có nhãn đúng", "Vì train accuracy luôn bằng 0 nên không dùng được"],
      "answer": 0,
      "explanation": "Model học thuộc lòng tập train vẫn có thể đạt 100% trên chính nó. Chỉ dữ liệu chưa thấy mới kiểm chứng được khả năng tổng quát hóa."
    },
    {
      "type": "single",
      "question": "Ảnh 28x28 qua `nn.Conv2d` kernel 3x3 (không padding, stride 1) cho feature map kích thước bao nhiêu?",
      "options": ["26x26", "28x28", "25x25", "14x14"],
      "answer": 0,
      "explanation": "Công thức `n_out = n_in - k + 1 = 28 - 3 + 1 = 26`. Kernel chỉ đặt được vào vị trí còn đủ 3x3 pixel nên mất một vòng viền."
    },
    {
      "type": "multiple",
      "question": "Tầng nào dưới đây **có tham số được học** khi training? (chọn tất cả đáp án đúng)",
      "options": ["`nn.Conv2d`", "`nn.MaxPool2d`", "`nn.Linear`", "`nn.Flatten`"],
      "answer": [0, 2],
      "explanation": "Chỉ Conv (weights kernel) và Linear (ma trận W + bias) có tham số. MaxPool chỉ lấy max, Flatten chỉ đổi hình dạng, ReLU chỉ bẻ cong tín hiệu; cả ba không có gì để học."
    },
    {
      "type": "true-false",
      "question": "Vì `CrossEntropyLoss` cần xác suất nên phải thêm tầng softmax vào cuối model trước khi tính loss.",
      "answer": false,
      "explanation": "`CrossEntropyLoss` đã tích hợp sẵn softmax + negative log-likelihood. Thêm softmax lần nữa khiến model học kém đi và lỗi này rất khó nhận ra. Softmax chỉ dùng lúc suy luận để lấy xác suất."
    },
    {
      "type": "single",
      "question": "Quên `optimizer.zero_grad()` trong training loop dẫn đến điều gì?",
      "options": ["Gradient các batch cộng dồn vào nhau, loss dao động hoặc tăng", "Chương trình crash ngay lập tức", "Model lưu sai file weights", "Loss về 0 nhanh hơn vì gradient được tích lũy"],
      "answer": 0,
      "explanation": "PyTorch mặc định tích lũy gradient. Không xóa thì gradient cũ trộn vào mới làm hướng cập nhật sai lệch, và code vẫn chạy bình thường nên rất khó phát hiện."
    },
    {
      "type": "single",
      "question": "Train accuracy đạt 99.9% nhưng test accuracy chỉ 90%. Chẩn đoán hợp lý nhất là gì?",
      "options": ["Overfitting: model học thuộc tập train", "Underfitting: model quá yếu", "Learning rate quá nhỏ", "Dataset có quá ít lớp"],
      "answer": 0,
      "explanation": "Khoảng cách lớn giữa train acc và test acc là dấu hiệu kinh điển của overfitting. Hướng xử lý: regularization, data augmentation hoặc model đơn giản hơn."
    },
    {
      "type": "single",
      "question": "Model đạt test acc 99% nhưng đoán sai hoàn toàn ảnh chữ số nét đen trên giấy trắng bạn tự chụp. Nguyên nhân khả dĩ nhất?",
      "options": ["Ảnh ngược polarity so với MNIST (MNIST là nét trắng nền đen): domain shift", "File weights `.pt` bị hỏng khi lưu", "Learning rate lúc train vẫn quá nhỏ", "Ảnh chụp lớn hơn 28x28 pixel nên model không đọc được"],
      "answer": 0,
      "explanation": "MNIST là nét sáng trên nền đen. Ảnh nét đen nền trắng có phân phối ngược hẳn nên model đoán bừa. Cần đảo màu và tiền xử lý cho giống MNIST trước khi suy luận."
    },
    {
      "type": "true-false",
      "question": "File `mnist_cnn.pt` lưu bằng `torch.save(model.state_dict(), ...)` đã chứa sẵn code kiến trúc `DigitCNN`.",
      "answer": false,
      "explanation": "`state_dict` chỉ là dictionary tên tầng → tensor weights. Muốn dùng phải dựng lại `DigitCNN()` rồi `load_state_dict()`. Đổi kiến trúc dù chỉ một con số là file weights cũ không dùng được."
    },
    {
      "type": "self-check",
      "question": "Kể lại từ trí nhớ 5 bước của một vòng lặp training PyTorch, đúng thứ tự.",
      "answer": "`outputs = model(images)` (forward) → `loss = criterion(outputs, labels)` → `optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()`",
      "explanation": "Phải đúng cả thứ tự lẫn vai trò từng dòng: model đoán → đo mức sai → xóa gradient cũ → tính gradient mới → cập nhật weights. Khuôn mẫu này giống hệt ở mọi training loop PyTorch."
    }
  ]
}
```

## FAQ tự kiểm tra

Đọc câu hỏi, tự trả lời trong đầu rồi mới mở đáp án. Câu nào trả lời trật là biết ngay chỗ cần ôn.

<details>
<summary>Vì sao normalize bắt buộc dùng đúng 0.1307 và 0.3081?</summary>

Đó là mean và std thống kê sẵn trên 60.000 ảnh train của MNIST, không phải con số tự chọn. Hai tác dụng: đưa input về trung bình 0, độ lệch chuẩn 1 để optimizer hội tụ nhanh và ổn định; và giữ nhất quán giữa train lẫn suy luận. ==Lệch một con số thì model đoán sai mà không báo lỗi gì==.
</details>

<details>
<summary>Iteration, batch, epoch khác nhau thế nào?</summary>

Batch là nhóm ảnh xử lý cùng lúc (64 ảnh). Iteration là một lần cập nhật weights, tương ứng xử lý xong 1 batch. Epoch là duyệt hết toàn bộ tập train một lần. Kiểm chứng: 60.000 / 64 ≈ 938 iterations mỗi epoch, 3 epoch ≈ 2.800 lần cập nhật.
</details>

<details>
<summary>Conv và Linear cùng là tổng có trọng số, khác nhau ở đâu?</summary>

Conv chỉ nhìn một vùng nhỏ 3x3 và dùng chung kernel cho mọi vị trí nên giữ được cấu trúc không gian và ít tham số. Linear nhìn toàn bộ input một lúc nên mạnh cho việc tổ hợp đặc trưng nhưng không biết pixel nào gần nhau. CNN dùng Conv để trích đặc trưng rồi mới Linear để quyết định.
</details>

<details>
<summary>MaxPool và Flatten không có tham số thì học được gì?</summary>

Không học gì cả, và đó là thiết kế cố ý. MaxPool chỉ giữ giá trị lớn nhất mỗi khối 2x2 để nén dữ liệu và bền với nét lệch vài pixel. Flatten chỉ đổi hình dạng để đưa vào Linear. Trong ~225 nghìn tham số của mạng, toàn bộ tham số học nằm ở 2 tầng Conv và 2 tầng Linear.
</details>

<details>
<summary>Loss của batch đầu tiên nên quanh bao nhiêu thì hợp lý?</summary>

Khoảng $\ln 10 \approx 2.30$. Model chưa học gì nên đoán mò đều 10 lớp, xác suất đúng ~0.1, loss = $-\log 0.1 \approx 2.30$. Nếu loss đầu tiên lệch xa con số này (ví dụ 50), khả năng cao normalize hoặc khởi tạo đang sai.
</details>

<details>
<summary>Learning rate quá lớn và quá nhỏ triệu chứng khác nhau ra sao?</summary>

Quá lớn (ví dụ `--lr 0.1`): bước nhảy vượt qua đáp án, loss không giảm, dao động hoặc thành `nan`, acc kẹt ~0.10. Quá nhỏ (ví dụ `0.00001`): loss vẫn giảm nhưng ì ạch, 3 epoch không đủ để model học xong.
</details>

<details>
<summary>Vì sao đánh giá phải gọi cả `model.eval()` lẫn `torch.no_grad()`?</summary>

Hai việc khác nhau: `model.eval()` chuyển model sang chế độ suy luận (quan trọng khi có Dropout, BatchNorm vì chúng hành xử khác lúc train). `torch.no_grad()` tắt tính gradient để nhanh hơn và tiết kiệm bộ nhớ. Quên cả hai thì model vẫn chạy đúng cho MNIST nhưng ==tốn tài nguyên và tạo thói quen xấu==.
</details>

<details>
<summary>Softmax ra 99% có nghĩa model chắc chắn đúng không?</summary>

Không. Model có thể ==tự tin sai==, nhất là với ảnh khác hẳn dữ liệu train (domain shift). Softmax chỉ nói điểm số phân bổ thế nào giữa 10 lớp, không nói model hiểu đúng. Dù vậy độ tin cậy thấp vẫn là tín hiệu hữu ích: dưới ngưỡng (ví dụ 70%) thì trả lời "không chắc" thay vì đoán bừa.
</details>

<details>
<summary>Ảnh tự vẽ bị đoán sai, nghi ngờ đầu tiên nên đặt vào đâu?</summary>

Vào tiền xử lý, không phải model. 90% lỗi suy luận nằm ở đây: quên đảo màu (MNIST là nét trắng nền đen), chữ không canh giữa, không pad thành ô vuông nên bị méo, hoặc normalize sai hằng số. Task `p2-digit` trả về đúng ảnh 28x28 model nhìn thấy, ==hãy nhìn nó trước khi đổ lỗi model==.
</details>

<details>
<summary>Tại sao đổi kiến trúc model là phải train lại từ đầu?</summary>

Vì file `.pt` chỉ lưu `state_dict`: dictionary tên tầng → tensor weights, không chứa code kiến trúc. `load_state_dict` khớp từng key và shape, đổi `nn.Linear(128, 10)` thành con số khác là key mismatch hoặc shape sai ngay. Weights và kiến trúc là ==cặp không tách rời được==.
</details>

## Tự đánh giá mức độ nắm vững

| Kết quả của bạn | Đánh giá | Việc cần làm |
| --- | --- | --- |
| Checklist đủ tick + quiz 9-10/10 | Nắm vững | Sang [Project 3](../03-bien-bao-giao-thong/01-ly-thuyet) |
| Quiz 8/10 hoặc 1-2 mục checklist mơ hồ | Gần đủ | Đọc lại đúng mục trong [Lý thuyết](./01-ly-thuyet) rồi làm lại quiz |
| Quiz dưới 8/10 | Chưa đủ | Làm lại [Thực hành](./02-thuc-hanh) và [chạy train.py](./03-training-model), chú ý bảng triệu chứng - chẩn đoán ở trên |

> [!TIP]
> Cách ôn hiệu quả nhất của chương này không phải đọc lại mà là **kể lại**: ==vẽ lại sơ đồ 8 block của CNN trên giấy và kể shape qua từng block==. Làm được việc này tức là bạn nắm xương sống của cả chương.

## Tiếp theo

- Ôn lại: [Lý thuyết](./01-ly-thuyet) - [Thực hành](./02-thuc-hanh) - [Training model](./03-training-model)
- [Project 3: Nhận diện biển báo giao thông](../03-bien-bao-giao-thong/01-ly-thuyet)
