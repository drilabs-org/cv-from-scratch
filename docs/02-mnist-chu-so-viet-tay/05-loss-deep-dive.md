---
title: "Loss deep dive: mổ xẻ CrossEntropyLoss"
description: "Đi chậm qua hai dòng tính loss trong training loop MNIST: logit là gì, softmax biến điểm thành xác suất, vì sao lấy -log, NLLLoss nằm ở đâu, loss batch nghĩa là gì và loss khác accuracy ra sao."
---

# Loss deep dive: mổ xẻ CrossEntropyLoss

Trong training loop có hai dòng trông vô hại:

```python
outputs = model(images)            # [64, 10]
loss = criterion(outputs, labels)  # criterion = nn.CrossEntropyLoss()
# -> tensor(2.3125, grad_fn=<NllLossBackward>)
```

Nhưng ẩn sau chúng là bốn phép toán xếp chồng: logit, softmax, $-\log$, và trung bình batch. Trang này mổ xẻ từng lớp một, để khi nhìn `tensor(2.3125, grad_fn=<NllLossBackward>)` bạn đọc được từng con số. Nên đọc sau [Training model](./03-training-model), khi đã quen với loop 5 dòng.

Cách đọc: cuối mỗi phần có **câu hỏi kiểm tra**. Tự trả lời trước rồi mới mở đáp án. Nếu sai, đọc kỹ gợi ý trong đáp án để tìm ra mình nhầm ở đâu, đừng bỏ qua.

## 1. Logit: model chấm điểm, chứ không phán xác suất

Nhìn `outputs[0]` của một ảnh (giả sử đó là ảnh số 7):

```
[0.3, -1.2, 2.1, 0.8, -0.4, 1.5, -2.0, 5.7, 3.3, 0.1]
 0     1    2    3     4    5     6    7    8    9    <- chữ số tương ứng
```

Mười con số này gọi là **logit**: ==điểm thô model chấm cho từng chữ số==. Logit 5.7 ở vị trí 7 nghĩa là model "nghiêng mạnh về số 7". Đó là cả những gì model nói; nó **không** nói "87% là số 7".

Vì sao logit có thể âm, có thể lớn hơn 1, tổng không bằng 1? Vì tầng cuối của `DigitCNN` chỉ là `nn.Linear(128, 10)`: mỗi logit là một tổng có trọng số $z_j = \sum_k w_{jk} x_k + b_j$ của 128 đặc trưng. Không có gì trong phép tính này ép kết quả vào khoảng $[0, 1]$ hay bắt tổng bằng 1. ==Xác suất là cách ta diễn giải điểm số, chứ model chưa hề hứa sẽ cho ra xác suất==.

Hình dung: 10 giám khảo chấm bài độc lập, mỗi người chấm một chữ số, thang điểm tự do kể cả điểm âm. Điểm ai cao nhất thì chữ số đó thắng. Chưa ai nói gì đến phần trăm cả.

> [!NOTE]
> Dự đoán của model đã nằm sẵn trong logit: `outputs.argmax(1)` lấy vị trí logit lớn nhất, không cần biến đổi gì thêm. ==Softmax chỉ cần khi ta muốn đọc "độ tự tin"==.

### Kiểm tra phần 1

Tự trả lời hai câu rồi mở đáp án.

<details>
<summary>Logit của một ảnh là [1.0, -0.5, 0.2, 4.4, 0.1, -2.0, 0.9, 0.3, 1.1, -0.7]. Model đoán đây là số mấy? Con số 4.4 có nghĩa là "44% chắc chắn" không?</summary>

Model đoán **số 3** (logit lớn nhất nằm ở index 3). Và không, 4.4 **không phải** 44%: logit là điểm thô, muốn ra phần trăm phải qua softmax (phần 2). Nếu bạn trả lời "44%" thì điểm nhầm là ở chỗ coi logit như xác suất; hãy nhớ logit chưa qua bất kỳ phép chuẩn hóa nào nên không mang đơn vị phần trăm.

</details>

<details>
<summary>Một bạn thấy 10 logit cộng lại bằng 4.7 chứ không bằng 1, kết luận model bị bug. Đúng không?</summary>

Không. Logit không có nghĩa vụ phải cộng bằng 1; chỉ xác suất sau softmax mới phải bằng 1. Nếu bạn đồng ý với bạn đó thì có lẽ bạn đang áp tính chất của xác suất lên logit. Cách tự sửa: thử viết lại công thức `Linear` ra giấy ($z = Wx + b$) và tự hỏi phép nhân cộng nào ở đây ép tổng bằng 1. Câu trả lời là không có.

</details>

## 2. Softmax: chia phần trăm niềm tin cho 10 chữ số

Ta muốn trả lời câu hỏi "model tin mỗi chữ số bao nhiêu phần trăm". Để điểm số thành phần trăm hợp lệ cần ba điều: mọi số **dương**, **tổng bằng 1**, và **giữ nguyên thứ hạng** (điểm cao hơn phải ra phần trăm cao hơn).

Softmax làm hai việc:

1. Lấy $e^{z_j}$: hàm mũ luôn dương, và khuếch đại khoảng cách (logit 5.7 vượt 3.3 thì $e^{5.7} \approx 299$ vượt xa $e^{3.3} \approx 27$).
2. Chia cho tổng: mỗi lớp nhận "phần bánh" tỉ lệ với $e^{z_j}$ của mình.

![Đồ thị hàm mũ e^x: đường cong luôn dương, đi qua điểm (0, 1), dập tắt về 0 khi x âm và tăng vọt khi x dương; hình phải cho thấy với range rộng thì phải giới hạn trục y vì e^x lớn rất nhanh](./img/exp_curve.png)

Nhìn đồ thị $e^x$ sẽ thấy rõ hai tính chất softmax cần: đường cong ==luôn nằm trên 0== (logit âm cỡ nào cũng ra số dương) và ==dốc càng lúc càng đứng== (logit chênh nhau chút thôi mà $e^z$ đã chênh gấp bội, nên xác suất tập trung dồn về logit lớn nhất). Điểm $(0, 1)$ cũng đáng nhớ: $e^0 = 1$, nghĩa là logit 0 đóng góp đúng "một phần bánh" vào mẫu số.

$$p_j = \frac{e^{z_j}}{\sum_{k=0}^{9} e^{z_k}}$$

- $z_j$: logit của lớp $j$ (với MNIST, $j$ chạy từ 0 đến 9 và chính là chữ số).
- $e \approx 2.718$: cơ số logarit tự nhiên, chỉ là một hằng số.
- $\sum_{k=0}^{9} e^{z_k}$: tổng mũ của cả 10 logit, đóng vai trò "chuẩn hóa".
- $p_j$: xác suất model gán cho chữ số $j$, luôn nằm trong $(0, 1)$ và $\sum_j p_j = 1$.

Áp vào ví dụ ảnh số 7 ở phần 1:

| Chữ số           | Logit $z_j$ | $e^{z_j}$ | $p_j$     |
| ---------------- | ----------- | --------- | --------- |
| 2                | 2.1         | 8.2       | 2.4%      |
| 5                | 1.5         | 4.5       | 1.3%      |
| 7                | 5.7         | 298.9     | **86.8%** |
| 8                | 3.3         | 27.1      | 7.9%      |
| 6 chữ số còn lại | ...         | 5.8       | 1.7%      |
| **Tổng**         |             | **344.4** | **100%**  |

Đọc thử: model "86.8% tin đây là số 7, 7.9% nghi là số 8". ==Giờ logit mới có nghĩa với con người==.

### Thử tay trước khi xem đáp án

Để nhẹ đầu, giả sử model chỉ phân biệt 3 chữ số 0, 1, 7. Một ảnh có logit `z = [2, 1, 0]`. Hãy tự tính $p_0, p_1, p_7$ (dùng $e^2 \approx 7.39$, $e^1 \approx 2.72$, $e^0 = 1$).

<details>
<summary>Đáp án tính tay</summary>

Mẫu số: $e^2 + e^1 + e^0 = 7.39 + 2.72 + 1 = 11.11$.

- $p_0 = 7.39 / 11.11 \approx 0.665$ (66.5%)
- $p_1 = 2.72 / 11.11 \approx 0.245$ (24.5%)
- $p_7 = 1 / 11.11 \approx 0.090$ (9.0%)

Kiểm tra lại: $0.665 + 0.245 + 0.090 = 1.0$. Nếu tổng của bạn khác 1 thì gần như chắc chắn bạn quên cộng đủ 3 số hạng ở mẫu.

</details>

### Kiểm tra phần 2

<details>
<summary>Softmax có làm thay đổi thứ hạng không? Logit lớn nhất có luôn ra xác suất lớn nhất?</summary>

Có, và đây là tính chất đáng nhớ: $e^z$ là hàm đồng biến nên thứ hạng giữ nguyên. Logit lớn nhất luôn ra xác suất lớn nhất, tức là ==argmax trên logit và argmax trên xác suất là một==. Đây chính là lý suy luận thực tế (`outputs.argmax(1)`) không cần gọi softmax. Nếu bạn nghĩ softmax có thể đảo thứ hạng, hãy kiểm tra lại bằng ví dụ tay ở trên: $z_0 > z_1 > z_7$ và $p_0 > p_1 > p_7$.

</details>

<details>
<summary>Cộng thêm 100 vào cả 10 logit (ví dụ ảnh số 7 giờ có logit 105.7). Xác suất sau softmax thay đổi thế nào?</summary>

Không đổi. Vì $e^{z_j + 100} = e^{z_j} \cdot e^{100}$, nhân tử $e^{100}$ xuất hiện ở cả tử lẫn mẫu nên triệt tiêu nhau. ==Chỉ khoảng cách giữa các logit quyết định xác suất==, giá trị tuyệt đối không quan trọng. Nếu bạn trả lời "tăng mạnh" thì hãy viết lại công thức softmax và thử rút $e^{100}$ ra làm nhân tử chung.

</details>

## 3. Vì sao phạt bằng $-\log$ chứ không phải $1 - p$

Ta đã có $p_y$: xác suất model gán cho nhãn đúng. Giờ cần một "cái thước phạt": $p_y$ cao thì phạt nhẹ, $p_y$ thấp thì phạt nặng.

Phương án đầu tiên ai cũng nghĩ tới là $1 - p_y$: đúng 100% thì phạt 0, đúng 50% thì phạt 0.5. Nghe hợp lý, nhưng nhìn bảng so sánh:

| $p_y$ (niềm tin vào nhãn đúng) | Phạt $1 - p_y$ | Phạt $-\ln p_y$ |
| ------------------------------ | -------------- | --------------- |
| 0.9 (đúng, khá chắc)           | 0.10           | 0.105           |
| 0.5 (ngửa xu)                  | 0.50           | 0.693           |
| 0.1 (gần như sai chắc)         | 0.90           | 2.303           |
| 0.01 (tự tin sai)              | 0.99           | 4.605           |
| 0.001 (rất tự tin sai)         | 0.999          | 6.908           |

![Đồ thị so sánh hai mức phạt theo xác suất gán cho nhãn đúng: đường nét liền -ln(p_y) tăng vọt về vô hạn khi p_y tiến về 0 (điểm 0.001 chịu phạt 6.908), còn đường nét đứt 1 - p_y chỉ là đường thẳng bị chặn trần ở 1](./img/neg_log_penalty.png)

Điểm chí mạng: $1 - p_y$ ==bị chặn trần ở 1==. "Gần như sai chắc" ($p_y = 0.1$) và "rất tự tin sai" ($p_y = 0.001$) bị phạt gần như nhau (0.9 vs 0.999), nên model không có động lực mạnh để sửa những chỗ sai tệ nhất. Còn $-\ln p_y$ phạt ==không giới hạn==: mỗi lần niềm tin giảm 10 lần, phạt cộng thêm $\ln 10 \approx 2.3$. Ảnh số 7 mà model gán 0.1% cho số 7 là sai nặng, xứng đáng bị kéo mạnh.

Còn một lý do nữa ở mức gradient: với $1 - p$, độ dốc là hằng số nên "sai trời đất" cũng bị kéo y như "hơi sai". Với $-\ln p$, ==càng gần 0 độ dốc càng dựng, tự tin sai càng bị kéo mạnh về phía đúng==.

> [!NOTE]
> `log` trong PyTorch là **logarit tự nhiên** ($\ln$, cơ số $e$), không phải log cơ số 10. Nên $\ln 0.1 \approx -2.303$, và loss viết là $-\ln p_y$.

Công thức cho một ảnh:

$$\mathcal{L}_i = -\ln p_{y_i}$$

- $i$: chỉ số ảnh trong batch (0 đến 63).
- $y_i$: nhãn đúng của ảnh đó (một số từ 0 đến 9).
- $p_{y_i}$: xác suất model gán cho đúng nhãn đó sau softmax.
- $\mathcal{L}_i$: loss của riêng ảnh $i$, luôn $\geq 0$, càng nhỏ càng tốt.

Áp vào ví dụ ảnh số 7: $p_7 = 0.868$ nên $\mathcal{L}_i = -\ln 0.868 \approx 0.14$. Đoán đúng và khá chắc nên phạt nhẹ.

### Kiểm tra phần 3

<details>
<summary>Ảnh số 4, model gán p_4 = 0.5. Loss của ảnh này xấp xỉ bao nhiêu? (không cần máy tính, nhìn bảng ở trên)</summary>

$-\ln 0.5 \approx 0.693$. Nếu bạn ra 0.5 thì bạn đang tính $1 - p$ chứ không phải $-\ln p$. Nhớ lại: phạt của cross entropy là $-\ln p_y$, và $\ln 0.5 = -\ln 2 \approx -0.693$.

</details>

<details>
<summary>Loss của một ảnh có thể là số âm không? Vì sao?</summary>

Không. $p_y$ luôn nằm trong $(0, 1]$ nên $\ln p_y \leq 0$, dấu trừ phía trước làm loss $\geq 0$. Loss = 0 chỉ khi model gán đúng 100% cho nhãn đúng, điều gần như không xảy ra vì $e^{z}$ không bao giờ bằng 0. Nếu bạn nghĩ loss âm được thì có thể bạn quên $p_y$ không vượt quá 1.

</details>

## 4. CrossEntropyLoss = LogSoftmax + NLLLoss: giải mã `NllLossBackward`

Giờ ghép hai phần lại. `nn.CrossEntropyLoss()` thực chất là một cụm gộp hai bước:

```mermaid
flowchart LR
    A["logit z<br />[64, 10]"] --> B["LogSoftmax<br />ln p mỗi lớp"]
    B --> C["NLLLoss<br />lấy ô tại nhãn y,<br />đổi dấu"]
    C --> D["mean trên 64 ảnh<br />tensor(2.3125)"]
```

- **LogSoftmax**: tính $\ln p_j$ cho cả 10 lớp, tức $\ln \frac{e^{z_j}}{\sum_k e^{z_k}}$, tương đương $z_j - \ln \sum_k e^{z_k}$.
- **NLLLoss** (negative log-likelihood): với mỗi ảnh, lấy đúng ô $\ln p_{y_i}$ rồi đổi dấu thành $-\ln p_{y_i}$, chính là phần 3.
- **mean**: trung bình trên 64 ảnh (phần 5).

Nhìn trực giác output của từng phép với ảnh số 7 đã dùng từ đầu (nhãn $y = 7$):

**LogSoftmax `[64, 10] -> [64, 10]`**: shape giữ nguyên nhưng ý nghĩa đổi. Mỗi ô logit $z_j$ biến thành $\ln p_j$, tức log của xác suất sau softmax: số ==luôn âm==, càng gần 0 càng tự tin.

```
logit:   [ 0.3,  -1.2,   2.1,   0.8,  -0.4,   1.5,  -2.0,   5.7,   3.3,   0.1 ]
ln p:    [-5.5,  -7.0,  -3.7,  -5.0,  -6.2,  -4.3,  -7.8,  -0.14, -2.54, -5.7 ]
```

Cách đọc đáng nhớ: mỗi ô trong output là sẵn ==mức phạt nếu ô đó là nhãn đúng==. Ô 7 bằng $-0.14$ nghĩa là nếu nhãn đúng là 7 thì ảnh này bị phạt $0.14$; ô 2 bằng $-3.7$ nghĩa là nếu nhãn đúng là 2 thì phạt tới $3.7$. Toàn bộ "bảng phạt" đã tính sẵn, chỉ chờ biết nhãn đúng là ô nào.

**NLLLoss `[64, 10]` + `labels [64]` -> `[64]`**: bản chất chỉ là một phép indexing, $\text{NLL}_i = -\,\text{logsoftmax}_i[y_i]$. Ảnh số 7 có $y = 7$ nên lấy ô $-0.14$, đổi dấu thành loss $0.14$. Mười ô log-softmax bỏ đi 9, ==chỉ ô nhãn đúng được dùng==. Tên *negative log-likelihood* nghĩa đen: $\ln p_{y_i}$ là log-likelihood của nhãn đúng, đổi dấu để thành thứ càng nhỏ càng tốt.

**mean `[64]` -> scalar**: cộng 64 loss chia 64 ra một con số duy nhất `tensor(2.3125)`. Phải nén về scalar vì `loss.backward()` đòi hỏi điểm xuất phát là ==một số==: gradient của một vector theo weights không chỉ ra được "một hướng" duy nhất.

Tóm gọn một câu mỗi bước: LogSoftmax ==chuẩn bị bảng phạt cho mọi nhãn==, NLLLoss ==chọn đúng ô nhãn thật và đổi dấu==, mean ==nén 64 phạt thành 1 số để backward==.

![Sơ đồ LogSoftmax và NLLLoss: bên trái logit thô đi qua phép z trừ ln tổng e mũ z ra bảng phạt log-xác suất với mức phạt chờ sẵn cho từng kịch bản nhãn, bên phải NLLLoss lấy ô tại nhãn đúng rồi đổi dấu ra loss](./img/logsoftmax_nll.png)

Vì sao `print(loss)` hiện `grad_fn=<NllLossBackward>`? Vì ==autograd đặt tên nút đồ thị theo phép toán cuối cùng== tạo ra tensor. Trong chuỗi `log_softmax -> nll_loss`, phép cuối là `nll_loss` nên nút mang tên `NllLossBackward`; LogSoftmax nằm bên trong cùng đồ thị, chỉ không đứng tên.

Và vì sao dùng `LogSoftmax` thay vì `Softmax` rồi `log`? Vì ổn định số học: $e^{z}$ với $z$ lớn (ví dụ 100) tràn số, còn $z_j - \ln \sum_k e^{z_k}$ tính được an toàn bằng mẹo trừ max trước khi lấy mũ (log-sum-exp trick). Bạn không cần nhớ chi tiết, chỉ cần nhớ PyTorch đã xử lý việc này.

> [!CAUTION]
> **Bug kinh điển: softmax hai lần.** `CrossEntropyLoss` ăn ==logit thô==, đừng thêm `nn.Softmax()` vào cuối `forward()`. Nếu thêm, model ra xác suất rồi criterion lại "softmax" trên xác suất đó một lần nữa: gradient méo, model vẫn học nhưng chậm và kém hơn. Nguy hiểm vì ==code không crash, loss vẫn giảm==, nhìn không biết là sai. Khi suy luận cần xác suất thì tính riêng: `torch.softmax(outputs, dim=1)` ngoài model, hoặc `argmax` thẳng trên logit.

### Kiểm tra phần 4

<details>
<summary>Bạn thêm self.softmax = nn.Softmax(dim=1) vào cuối forward() nhưng vẫn dùng nn.CrossEntropyLoss(). Chương trình có báo lỗi không?</summary>

Không báo lỗi gì, và đó mới là chỗ nguy hiểm: shape vẫn `[64, 10]`, giá trị vẫn hợp lệ nên loss vẫn tính được, chỉ là học kém đi. Nếu bạn trả lời "có crash" thì nhớ lại: softmax ra số dương tổng 1, LogSoftmax của nó vẫn tính được bình thường, nên không có gì để Python kêu lên.

</details>

<details>
<summary>Vì sao grad_fn in ra là NllLossBackward chứ không phải CrossEntropyLossBackward hay SoftmaxBackward?</summary>

Vì `CrossEntropyLoss` là tên gói tiện ích; bên trong nó gọi `log_softmax` rồi `nll_loss`, và autograd lấy tên phép cuối (`nll_loss`) làm tên nút. Nếu bạn chọn `SoftmaxBackward` thì lưu ý bản thân `Softmax` thậm chí không xuất hiện: criterion dùng `LogSoftmax`, và cả hai đều bị `nll_loss` "nuốt tên" trong đồ thị.

</details>

## 5. Loss của batch: trung bình trên 64 ảnh

`criterion` trả về **một số**, không phải 64 số: mặc định nó lấy ==trung bình== (`reduction="mean"`):

$$\mathcal{L}_{\text{batch}} = \frac{1}{64} \sum_{i=0}^{63} \mathcal{L}_i = \frac{1}{64} \sum_{i=0}^{63} \left(-\ln p_{y_i}\right)$$

- $64$: số ảnh trong batch (batch size).
- $\mathcal{L}_i$: loss từng ảnh như phần 3.
- Tổng rồi chia 64: mỗi ảnh đóng góp bình đẳng vào con số cuối.

![Loss của batch: tensor 64 phần tử mỗi ảnh một mức phạt riêng đi qua phép tổng chia 64 ra scalar tensor(2.3125) là điểm xuất phát cho backward, kèm biểu đồ cột phân bố loss từng ảnh quanh giá trị trung bình với vài ảnh đoán sai nặng kéo cột lên cao](./img/batch_mean_loss_64.png)

Biểu đồ dưới cho thấy rõ điều con số trung bình che giấu: ==64 loss riêng lẻ rải rác quanh 2.3125==, có ảnh đoán gần trúng ($\mathcal{L} = 0.44$) lẫn ảnh đoán sai nặng ($\mathcal{L} = 5.78$). Scalar cuối cùng chỉ là cái tóm tắt, không phải mức phạt của từng ảnh.

### Con số 2.3125 nói lên điều gì

Model vừa khởi tạo thì weights là **random**: nó chưa biết gì nên 10 logit gần như ngang nhau, $p_y \approx \frac{1}{10}$ cho mọi ảnh. Thế vào công thức:

$$\mathcal{L}_{\text{random}} = -\ln \frac{1}{10} = \ln 10 \approx 2.303$$

`tensor(2.3125)` khớp gần như hoàn hảo: model đang ==đoán mò==, và đó là trạng thái bình thường của batch đầu tiên. Đây là một sanity check rất đáng nhớ:

| Loss batch đầu         | Chẩn đoán                                           |
| ---------------------- | --------------------------------------------------- |
| ~2.30                  | Bình thường, model đoán mò đều 10 chữ số            |
| Lớn hơn nhiều (10, 50) | Khả năng nhãn hoặc normalize đang sai, kiểm tra lại |
| `nan`                  | Learning rate quá lớn hoặc dữ liệu có giá trị lỗi   |
| ~0 ngay từ đầu         | Bất thường, kiểm tra rò rỉ nhãn vào input           |

Tổng quát: ==đoán mò trong $K$ lớp cho loss khởi đầu $\ln K$==. MNIST có 10 lớp nên $\ln 10 \approx 2.3$; bài toán 100 lớp thì $\ln 100 \approx 4.6$.

### Kiểm tra phần 5

<details>
<summary>loss = tensor(2.3125) có nghĩa mỗi ảnh trong batch đều có loss 2.3125 không?</summary>

Không. 2.3125 là **trung bình** của 64 loss riêng lẻ: có ảnh model may mắn đoán đúng nên loss thấp, có ảnh bị phạt nặng. Nếu bạn nghĩ mỗi ảnh đều 2.3125 thì bạn đang quên bước `mean` trong sơ đồ ở phần 4.

</details>

<details>
<summary>Nếu bài toán có 100 lớp thay vì 10 chữ số, loss lúc model random sẽ quanh bao nhiêu?</summary>

$\ln 100 \approx 4.6$. Lập luận y hệt: đoán mò đều 100 lớp thì $p_y = 1/100$, loss = $-\ln(1/100) = \ln 100$. Nếu bạn trả lời 2.3 thì bạn đang nhớ con số thay vì lập luận: hãy bắt đầu từ $p_y = 1/K$.

</details>

## 6. Loss vs accuracy: hai cái thước đo hai thứ khác nhau

Accuracy chỉ hỏi một câu: "argmax có trúng nhãn không". Loss hỏi câu sâu hơn: ==model đặt bao nhiêu niềm tin vào nhãn đúng==. Một model đoán đúng nhưng run rẩy ($p_y = 0.51$) và một model đoán đúng chắc nịch ($p_y = 0.99$) cho **cùng accuracy** nhưng loss rất khác.

Ví dụ hai model cùng chấm một batch 10 ảnh, cả hai đều đúng 9/10 (accuracy 90%):

|                     | Model A: tự tin                             | Model B: rụt rè                             |
| ------------------- | ------------------------------------------- | ------------------------------------------- |
| 9 ảnh đúng          | $p_y = 0.95$ mỗi ảnh, loss 0.05             | $p_y = 0.55$ mỗi ảnh, loss 0.60             |
| 1 ảnh sai           | $p_y = 0.15$, loss 1.90                     | $p_y = 0.25$, loss 1.39                     |
| **Loss trung bình** | $(9 \cdot 0.05 + 1.90)/10 \approx$ **0.24** | $(9 \cdot 0.60 + 1.39)/10 \approx$ **0.68** |

![Hai biểu đồ minh họa loss khác accuracy: bên trái cột loss từng ảnh của hai model cùng đúng 9/10, model A tự tin có loss trung bình 0.24 còn model B rụt rè là 0.68; bên phải đường cong -ln p_y trên vùng p_y lớn hơn 0.5 cho thấy cùng đoán đúng nhưng độ chắc khác nhau cho loss khác nhau](./img/loss_vs_accuracy.png)

Hình bên phải đáng nhìn kỹ: nó là đường $-\ln p_y$ của phần 3 phóng to vùng $p_y > 0.5$. Khi argmax đã trúng, accuracy không đổi nữa, nhưng ==loss vẫn trượt dọc đường cong theo độ chắc==: $p_y$ từ 0.55 lên 0.95 là loss từ 0.60 về 0.05.

Cùng 90% accuracy, loss của A thấp gần 3 lần B. Vì sao quan trọng:

- `optimizer.step()` tối ưu ==loss==, không tối ưu accuracy. Model được thưởng khi vừa đúng vừa chắc.
- Accuracy là chỉ số con người đọc để quyết định "dùng được chưa".
- Hệ quả hay gặp: giữa epoch 2 và 3 accuracy gần như không đổi nhưng loss vẫn giảm, nghĩa là model đang ==chắc hơn vào các dự đoán đúng==, vẫn là tiến bộ thật.
- Chiều ngược lại cũng có: model có thể đoán đúng nhiều hơn chút nhưng tự tin sai ở vài ảnh, khiến accuracy tăng mà loss cũng tăng. ==Hai chỉ số không ràng buộc nhau tuyệt đối==.

### Kiểm tra phần 6

<details>
<summary>Accuracy giữ nguyên qua vài batch nhưng loss giảm dần. Chuyện gì đang xảy ra, có đáng mừng không?</summary>

Đáng mừng: model đang đặt thêm niềm tin vào nhãn đúng trên các ảnh nó đã đoán đúng (và/hoặc sai bớt "chắc"). Argmax không đổi nên accuracy đứng yên, nhưng weights vẫn được chỉnh theo hướng tốt. Nếu bạn nghĩ "không có gì thay đổi" thì hãy nhớ accuracy chỉ nhìn vị trí logit lớn nhất, còn loss nhìn cả độ lệch giữa chúng.

</details>

<details>
<summary>Một model có loss thấp hơn model kia thì chắc chắn accuracy cao hơn?</summary>

Không chắc chắn, dù hai chỉ số thường đi cùng hướng. Ví dụ model X đúng 8/10 rất chắc, model Y đúng 9/10 nhưng rụt rè: X có thể loss thấp hơn mà accuracy kém hơn. Nếu bạn trả lời "chắc chắn" thì điểm nhầm là coi loss và accuracy đo cùng một thứ; hãy xem lại bảng A/B ở trên.

</details>

## Bài tập cuối buổi

Ba bài nhỏ, làm trên giấy trước rồi mới mở đáp án.

### Bài 1: tính tay

Model giả định chỉ phân biệt 3 chữ số 0, 1, 7. Một ảnh có logit `z = [1, 1, 0]` và nhãn đúng là **0**.

1. Tính $p_0$ (xác suất cho nhãn đúng).
2. Tính loss $\mathcal{L} = -\ln p_0$ (dùng $\ln 0.42 \approx -0.86$).

<details>
<summary>Đáp án</summary>

Mẫu số: $e^1 + e^1 + e^0 = 2.72 + 2.72 + 1 = 6.44$.

- $p_0 = 2.72 / 6.44 \approx 0.42$ (42%)
- $\mathcal{L} = -\ln 0.42 \approx 0.86$

Mở rộng tự hỏi: nếu nhãn đúng là 7 thay vì 0 thì $p_7 = 1/6.44 \approx 0.155$ và loss nhảy lên $-\ln 0.155 \approx 1.86$. Cùng một bộ logit, nhãn đúng khác nhau cho loss khác nhau: đây chính là cách loss "biết" model đoán đúng hay sai.

</details>

### Bài 2: đọc hiểu code

Đoạn code sau có **một bug âm thầm**. Tìm ra và sửa:

```python
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128), nn.ReLU(),
            nn.Linear(128, 10),
            nn.Softmax(dim=1),          # <- nhìn kỹ dòng này
        )

    def forward(self, x):
        return self.classifier(self.features(x))

criterion = nn.CrossEntropyLoss()
```

<details>
<summary>Đáp án</summary>

Bug: `nn.Softmax(dim=1)` cuối `forward()` khiến criterion áp softmax **lần thứ hai** lên xác suất. Code vẫn chạy, loss vẫn giảm chậm nên rất khó phát hiện.

Sửa: xóa dòng `nn.Softmax(dim=1)`, `forward` trả về logit thô. Khi suy luận cần xác suất, tính ngoài model:

```python
probs = torch.softmax(model(img), dim=1)   # chi luc inference
```

Nếu bạn không tìm ra: dấu hiệu là bất kỳ hàm "ép về xác suất" nào (Softmax, Sigmoid) nằm trước `CrossEntropyLoss` đều đáng ngờ, vì criterion đã tự làm việc đó.

</details>

### Bài 3: đoán output

Hai model nhìn cùng một ảnh số 3 (nhãn đúng `y = 3`). Chỉ liệt kê hai logit đáng chú ý, tám logit còn lại xem như rất nhỏ và ngang nhau:

- Model A: $z_3 = 5$, logit cao thứ hai (ở số 8) là $z_8 = 1$.
- Model B: $z_3 = 5$, logit cao thứ hai là $z_8 = 4.9$.

1. Model nào cho loss thấp hơn? Vì sao?
2. `print(loss)` sẽ hiện `grad_fn` là gì?

<details>
<summary>Đáp án</summary>

1. **Model A**. Cả hai cùng $z_3 = 5$, nhưng ở B thì $e^{4.9} \approx 134$ chiếm phần lớn mẫu số softmax, kéo $p_3$ xuống chỉ còn khoảng phân nửa, trong khi ở A thì $e^1 \approx 2.7$ gần như không cạnh tranh với $e^5 \approx 148$. Logit đúng giữ nguyên nhưng niềm tin vào nó bị "chia bớt" nên loss của B cao hơn. Bài học: loss quan tâm đến **khoảng cách** giữa logit đúng và các logit khác, không chỉ logit đúng.
2. `NllLossBackward`, vì phép toán cuối trong `CrossEntropyLoss` là `nll_loss`.

Nếu bạn chọn B hoặc nghĩ "bằng nhau vì $z_3$ giống nhau": điểm nhầm là chỉ nhìn tử số $e^{z_{y}}$ mà quên mẫu số $\sum_k e^{z_k}$ cũng lớn lên theo logit runner-up.

</details>

## Đọc tiếp

- [Training model](./03-training-model): xem lại hai dòng này trong ngữ cảnh cả loop 5 dòng.
- [Ôn tập](./04-on-tap): kiểm tra lại toàn bộ chương bằng flashcard và quiz.
