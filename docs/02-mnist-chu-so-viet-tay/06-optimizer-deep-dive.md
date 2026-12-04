---
title: "Optimizer deep dive: mổ xẻ backward, zero_grad và Adam"
description: "Đi chậm qua ba dòng optimizer trong training loop MNIST: gradient là gì, vì sao cập nhật theo hướng ngược dấu, learning rate lớn nhỏ thì sao, vì sao phải zero_grad, và Adam thực sự tính gì bên trong."
---

# Optimizer deep dive: mổ xẻ backward, zero_grad và Adam

Trong training loop có ba dòng trông vô hại:

```python
optimizer.zero_grad()          # xoa gradient cu
loss.backward()                # tinh gradient moi
optimizer.step()               # cap nhat weights
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

Nhưng ẩn sau chúng là bốn cơ chế xếp chồng: đạo hàm riêng cho từng weight, quy tắc chuỗi lan ngược qua đồ thị, phép trừ gradient, và hai trung bình động bên trong Adam. Trang này mổ xẻ từng lớp một, để khi nhìn `optimizer.step()` bạn biết chính xác 225.034 con số của `DigitCNN` bị chỉnh thế nào. Nên đọc sau [Training model](./03-training-model), và rất hợp đọc nối tiếp [Loss deep dive](./05-loss-deep-dive).

Cách đọc: cuối mỗi phần có **câu hỏi kiểm tra**. Tự trả lời trước rồi mới mở đáp án. Nếu sai, đọc kỹ gợi ý trong đáp án để tìm ra mình nhầm ở đâu, đừng bỏ qua.

## 1. Gradient: một "vố chỉ đường" cho từng weight

Sau `loss.backward()`, mỗi weight $w_i$ trong model nhận được một con số $g_i = \partial L / \partial w_i$ gọi là **gradient riêng**. Nó trả lời đúng một câu hỏi: ==nhích $w_i$ lên một chút thì loss đổi bao nhiêu, theo chiều nào==.

- $g_i > 0$: tăng $w_i$ thì loss **tăng** → muốn giảm loss phải **giảm** $w_i$.
- $g_i < 0$: tăng $w_i$ thì loss **giảm** → muốn giảm loss phải **tăng** $w_i$.
- $|g_i|$ lớn: $w_i$ đang ảnh hưởng mạnh tới loss, chỉnh nó đáng giá.
- $g_i \approx 0$: $w_i$ gần như không ảnh hưởng gì ở batch này.

Nhìn trên hàm một biến $L(w) = w^2$ cho dễ hình dung. Gradient chính là độ dốc tiếp tuyến $L'(w) = 2w$:

![Đồ thị parabola L(w) = w^2: bên trái hai điểm w = -3 và w = 2.5 kèm đường tiếp tuyến và mũi tên đi ngược gradient chỉ về phía đáy, bên phải chuỗi điểm cập nhật w theo quy tắc trừ eta nhân gradient bắt đầu từ 4.5 và tiến dần về đáy w = 0](./img/gradient_direction.png)

Điểm $w = -3$ có $g = -6$: độ dốc âm, đường cong đang đi xuống khi đi sang phải → muốn giảm loss thì **tăng** $w$ (đi ngược dấu của $g$). Điểm $w = 2.5$ có $g = +5$: đường cong đang đi lên sang phải → muốn giảm loss thì **giảm** $w$. Hình bên phải là chuyện xảy ra khi áp dụng quy tắc này nhiều lần: mỗi chấm xanh là một `optimizer.step()`, tất cả cùng trượt về đáy $w = 0$.

Trong `DigitCNN` không có một đường cong duy nhất mà là ==225.034 hướng riêng==, mỗi weight một $g_i$. `.grad` là tensor cùng shape với weight: `features[0].weight` shape `[32, 1, 3, 3]` thì `.grad` cũng `[32, 1, 3, 3]`, từng kernel 3x3 có 9 "vố chỉ đường" riêng.

> [!NOTE]
> Gradient là **cục bộ**: nó chỉ nói vùng lân cận của weights hiện tại. Đáy toàn cục ở đâu thì không ai biết, ta chỉ đi từng bước nhỏ theo hướng chắc chắn là xuống. Đây là lý sao training cần hàng nghìn step thay vì một bước nhảy.

### Kiểm tra phần 1

<details>
<summary>Một weight có g = +4.0. Muốn giảm loss, nên tăng hay giảm weight đó?</summary>

**Giảm**. $g > 0$ nghĩa là "tăng $w$ thì loss tăng", nên đường xuống nằm ở chiều giảm $w$. Nếu bạn chọn tăng thì điểm nhầm là quên quy ước dấu: gradient chỉ hướng loss **tăng** nhanh nhất, ta đi ngược lại.

</details>

<details>
<summary>Nếu mọi weight đều có g = 0 thì chuyện gì đang xảy ra?</summary>

Weights đang ở **điểm cực trị** của mặt loss: đáy (tốt), đỉnh, hoặc điểm yên ngựa (dốc bằng 0 nhưng không phải đáy). Trong thực tế gần như không bao giờ gặp g = 0 cho cả 225 nghìn tham số, nhưng một số weight riêng lẻ có g ≈ 0 là chuyện thường, ví dụ gradient qua nhiều tầng bị bào mòn dần.

</details>

## 2. `θ ← θ − η·g`: đi ngược gradient, bước dài bằng learning rate

Quy tắc cập nhật của mọi optimizer đều xoay quanh một dòng:

$$\theta \leftarrow \theta - \eta \, g$$

- $\theta$: weight đang chỉnh (áp dụng đồng thời cho tất cả 225.034 weight).
- $g$: gradient của nó ở batch hiện tại.
- $\eta$: **learning rate**, độ dài bước đi.
- **Dấu trừ**: vì $g$ chỉ hướng loss tăng, ta đi ngược.

Tính tay một bước: $w = 5$, $L = w^2$ nên $g = 2w = 10$. Với $\eta = 0.1$: $w \leftarrow 5 - 0.1 \cdot 10 = 4$. Loss từ $25$ còn $16$. Bước tiếp: $w \leftarrow 4 - 0.1 \cdot 8 = 3.2$, loss còn $10.2$.

Vì sao $\eta$ lại quan trọng đến mức "hỏng lr là hỏng cả buổi train"? Với $L = w^2$ thì $g = 2w$, thế vào quy tắc:

$$w_{t+1} = w_t - 2\eta\, w_t = (1 - 2\eta)\, w_t$$

Mỗi bước nhân $w$ với $(1 - 2\eta)$. Hệ quả rất cụ thể:

| $\eta$ | Hệ số $(1 - 2\eta)$ | Chuyện gì xảy ra |
| ------ | ------------------- | ---------------- |
| 0.05   | 0.9                 | Thu 10% mỗi bước: đúng hướng nhưng ì ạch |
| 0.45   | 0.1                 | Thu 90% mỗi bước: 2-3 bước về gần đáy |
| 1.05   | -1.1                | Nhảy qua đáy và **phóng to** mỗi bước: phân kỳ |

![Hai đồ thị minh họa ba mức learning rate trên parabola L = w^2: bên trái quỹ đạo các bước cập nhật với eta 0.05 bò chậm, eta 0.45 gần như thẳng về đáy, eta 1.05 nhảy qua lại hai sườn và phóng xa; bên phải loss theo từng bước trên thang log, đường eta 0.05 giảm chậm, eta 0.45 tụt thẳng xuống, eta 1.05 tăng dần](./img/learning_rate_steps.png)

Hình bên trái đáng nhìn kỹ: với $\eta = 1.05$ mỗi bước **vẫn đi ngược gradient**, không sai hướng, nhưng bước dài quá mức nên hạ cánh bên sườn đối diện và **cao hơn** chỗ cũ. Cứ thế nhảy qua lại, $|w|$ tăng 10% mỗi bước, loss phình theo bình phương. Đây chính là cơ chế khiến log train in ra `nan`: $w$ phóng đến mức tràn số.

Tổng quát: trên mặt loss có độ dốc lớn nhất $\kappa$, SGD chỉ ổn định khi $\eta < 2/\kappa$. Vấn đề là $\kappa$ khác nhau theo từng hướng, chủ đề của phần 5.

### Kiểm tra phần 2

<details>
<summary>Vẫn L = w^2, chọn η = 0.5 thì sao? Có hội tụ không?</summary>

Hội tụ trong **đúng một bước**: hệ số $(1 - 2\eta) = 0$ nên $w_1 = 0$ ngay lập tức, bất kể xuất phát ở đâu. Đây là trường hợp đẹp hiếm có của parabola lý tưởng; đừng suy ra "lr càng lớn càng nhanh", vì chỉ cần $\eta = 0.6$ là hệ số $-0.2$ đã khiến bước nhảy lắc qua lại dù vẫn hội tụ.

</details>

<details>
<summary>Log train in loss tăng dần rồi thành nan sau vài trăm iteration. Nghi ngờ đầu tiên?</summary>

Learning rate quá lớn: weights bị đẩy quá đáy mỗi bước, $|w|$ phình dần cho tới tràn số. Giải pháp đầu tiên là giảm `lr` đi 10 lần rồi train lại. Nếu bạn nghĩ tới data hoặc model trước, lưu ý loss *tăng* chứ không phải "không giảm": tăng rồi nổ là chữ ký của bước đi quá dài, còn data/nhãn sai thường làm loss đứng yên quanh mức đoán mò.

</details>

## 3. `loss.backward()`: gradient chảy ngược qua đồ thị tính toán

225.034 gradient không ai tính tay, mà `loss.backward()` cũng không "tính lại từ đầu" cho từng weight. Trong lúc `forward`, PyTorch ghi nhớ **mỗi phép toán đã làm** thành một đồ thị; `backward()` lần ngược đồ thị đó, tại mỗi nút áp dụng **quy tắc chuỗi**: đạo hàm của hàm hợp bằng tích các đạo hàm thành phần.

```mermaid
flowchart LR
    A["images<br />[64,1,28,28]"] --> B["features<br />conv, relu, pool x2"]
    B --> C["classifier<br />linear x2"]
    C --> D["logit<br />[64,10]"]
    D --> E["loss<br />scalar"]
    E -. "grad ve logit" .-> D
    D -. "grad ve W2, b2<br />va ve input" .-> C
    C -. "grad ve W1, b1,<br />conv kernels" .-> B
```

Chiều chấm là đường gradient chạy: từ scalar loss, qua `nll_loss` (nút `NllLossBackward` đã gặp ở [Loss deep dive](./05-loss-deep-dive)), rẽ vào từng tầng. Mỗi nút nhận gradient truyền về từ phía sau, **nhân với đạo hàm cục bộ của chính nó**, rồi gửi tiếp về phía trước. Tại nút có tham số ($W$, $b$, kernel conv), gradient được ghi vào `param.grad`.

Ví dụ tay cho một chuỗi ngắn: $L = (2x + 1)^2$. Đặt $u = 2x + 1$:

$$\frac{dL}{dx} = \frac{dL}{du} \cdot \frac{du}{dx} = 2u \cdot 2 = 4(2x + 1)$$

Backward trên mạng thật y hệt vậy, chỉ là chuỗi dài hơn và mỗi mắt xích là ma trận thay vì một số: ở tầng Linear $\mathbf{y} = W\mathbf{x} + \mathbf{b}$, nhận $\mathbf{g} = \partial L / \partial \mathbf{y}$ truyền về thì $\partial L / \partial W = \mathbf{g}\,\mathbf{x}^{\top}$ và $\partial L / \partial \mathbf{x} = W^{\top}\mathbf{g}$ (cái sau truyền tiếp cho tầng trước).

> [!NOTE]
> Vì sao `backward()` phải gọi **sau** `forward`? Vì đồ thị chỉ tồn tại sau khi forward chạy. Mỗi lần forward một đồ thị mới được dựng, và `torch.no_grad()` bảo forward đừng dựng đồ thị để tiết kiệm bộ nhớ lúc đánh giá.

### Kiểm tra phần 3

<details>
<summary>Sau loss.backward(), gradient của một weight nằm ở đâu trong code?</summary>

Trong `param.grad`, là thuộc tính của chính tensor tham số đó (ví dụ `model.classifier[1].weight.grad`), không phải giá trị trả về của `backward()`. `backward()` không trả về gì; nó có tác dụng phụ là đổ gradient vào `.grad` của mọi tham số có `requires_grad=True`. Nếu bạn nghĩ nó trả về dict gradient thì nhớ lại: `optimizer.step()` không nhận tham số nào ngoài chính nó, vì nó đọc `.grad` trực tiếp từ các param nó đang giữ.

</details>

<details>
<summary>Nếu đổi thứ tự: gọi loss.backward() rồi mới tính loss, có được không?</summary>

Không, vì `backward()` là phương thức của tensor `loss`: chưa có `loss` thì không có gì để gọi. Sâu hơn: đồ thị tính toán chỉ được dựng lúc forward, nên trình tự bắt buộc là forward → loss → backward → step, không xáo trộn được.

</details>

## 4. `optimizer.zero_grad()`: xóa bảng điểm trước khi chấm batch mới

PyTorch **cộng dồn** gradient vào `.grad` mỗi lần `backward()`:

$$\texttt{param.grad} \;\leftarrow\; \texttt{param.grad} + \nabla_\theta L_{\text{batch}}$$

Không có `zero_grad()` thì batch 2 được cập nhật theo $g_1 + g_2$, batch 3 theo $g_1 + g_2 + g_3$... ==mỗi batch lẫn hướng của tất cả batch trước==. Gradient từ batch đầu (khi model còn rất dốt) cứ đeo bám mãi, kéo weights lệch khỏi hướng đúng của dữ liệu hiện tại. Triệu chứng: loss vẫn động nhưng giảm sai cách, dao động không rõ lý do, và code không báo lỗi gì.

Vì sao thiết kế kỳ lạ này? Vì cộng dồn là **feature**, không phải bug. Nó mở ra "gradient accumulation": muốn batch hiệu dụng 256 nhưng RAM chỉ chịu nổi 64, thì backward 4 mini-batch liên tiếp (gradient cộng dồn = trung bình của 4) rồi mới `step()` một lần. MNIST không cần trò này, nhưng project lớn hơn sẽ gặp.

```python
for images, labels in train_loader:
    outputs = model(images)
    loss = criterion(outputs, labels)

    optimizer.zero_grad()   # bat buoc TRUOC backward
    loss.backward()         # ghi grad moi vao .grad
    optimizer.step()        # doc .grad, chinh weights
```

Thứ tự bắt buộc duy nhất: `zero_grad` ở đâu cũng được miễn là **trước** `backward()` của batch hiện tại và **sau** `step()` của batch trước. Đặt nó đầu vòng lặp là thói quen an toàn nhất.

> [!NOTE]
> Từ PyTorch 2.x, `optimizer.zero_grad()` mặc định `set_to_none=True`: xóa `.grad` về `None` thay vì về tensor zero, tiết kiệm một phép memset và giúp phát hiện sớm tham số không nhận gradient. Hành vi training giống hệt, đừng ngạc nhiên nếu in `.grad` ra `None` trước backward đầu tiên.

### Kiểm tra phần 4

<details>
<summary>Quên optimizer.zero_grad() có làm chương trình crash không? Loss có giảm không?</summary>

Không crash, và đây mới là chỗ nguy hiểm: code chạy bình thường, loss có thể vẫn giảm nhưng sai hướng và chậm hơn, vì mỗi step dùng **tổng gradient của mọi batch từ đầu đến giờ** thay vì gradient của batch hiện tại. Batch càng về sau thì thành phần "mới" càng bị lấp bởi đống cũ tích lũy. Nếu bạn trả lời "crash" thì nhớ lại: cộng dồn gradient là hành vi mặc định hợp lệ của PyTorch, không có gì để kêu lên.

</details>

<details>
<summary>Đặt zero_grad() ngay sau optimizer.step() (cuối vòng lặp) thay vì trước backward() có được không?</summary>

Được, kết quả giống hệt: yêu cầu duy nhất là `.grad` phải sạch tại thời điểm `backward()` chạy. Xóa cuối vòng lặp hay đầu vòng lặp đều thỏa. Chỉ không được đặt nó **giữa** `backward()` và `step()`, vì thế là xóa luôn gradient vừa tính, `step()` chạy trên bảng trống, weights đứng yên (bài tập 2 bên dưới khai thác đúng bug này).

</details>

## 5. Từ SGD đến momentum đến Adam: bài toán thung lũng dẹt

Mặt loss thật của `DigitCNN` không đối xứng đẹp như $w^2$. Tình huống kinh điển là **thung lũng dẹt**: một hướng dốc dựng, hướng vuông góc thoai thoải. Mô hình tối thiểu:

$$L(w_1, w_2) = w_1^2 + 100\,w_2^2$$

Gradient là $(2w_1,\; 200\,w_2)$: hướng $w_2$ dốc gấp **100 lần** hướng $w_1$. lr của SGD bị kẹp bởi hướng dốc nhất: $\eta$ phải $< 2/200 = 0.01$ nếu không $w_2$ nổ. Nhưng với $\eta \approx 0.01$, hướng $w_1$ chỉ thu được $2\%$ mỗi bước. Kết quả: ==zigzag dữ dội theo chiều dọc, bò chậm theo chiều ngang==, đúng hình bên trái:

![Hai đồ thị contour của thung lũng dẹt L = w1 bình cộng 100 w2 bình: bên trái quỹ đạo SGD nét đứt đỏ với lr 0.0099 zigzag cưa sắc theo chiều dọc và bò rất chậm theo chiều ngang sau 80 bước chưa tới đáy, bên phải SGD cộng momentum cam đứt chấm zigzag nhỏ hơn và tiến được về gần tâm](./img/sgd_momentum_ravine.png)

### Momentum: quả bóng có quán tính

SGD + momentum thay gradient tức thời $g_t$ bằng **vận tốc tích lũy**:

$$v_t = \beta\, v_{t-1} + g_t, \qquad \theta \leftarrow \theta - \eta\, v_t$$

với $\beta$ thường $0.9$. $v_t$ là trung bình trượt có trọng số của các gradient quá khứ, suy hao dần. Tác dụng kép:

- Hướng **nhất quán** (gradient luôn cùng dấu, như $w_1$ dọc thung lũng): $v$ cộng dồn lên tới $\approx g/(1-\beta) = 10g$, ==bước đi nhanh gấp nhiều lần== mà không cần tăng $\eta$.
- Hướng **dao động** (gradient đổi dấu liên tục, như $w_2$ zigzag): các số hạng trái dấu triệt tiêu lẫn nhau trong $v$, biên độ lắc nhỏ lại.

Hình bên phải cho thấy kết quả: cùng điểm xuất phát và lr gần tương đương, momentum tiến xa hơn hẳn theo chiều ngang và zigzag bị dập bớt, dù vẫn còn rung nhẹ quanh đáy vì quán tính khiến nó đôi khi lăn quá đà.

### Adam: mỗi tham số một learning rate riêng

Adam đi xa hơn: duy trì **hai** trung bình động cho từng tham số, số mũ $m_t$ của gradient (đóng vai momentum) và $v_t$ của gradient bình phương (đo độ nhiễu):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta \leftarrow \theta - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Mặc định $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. Hai vế $\hat m, \hat v$ chỉ là hiệu chỉnh cho khởi đầu lạnh ($m_0 = v_0 = 0$ làm ước lượng lệch về 0 ở vài bước đầu), hiểu ý tưởng thì tạm bỏ qua cũng được.

Cách đọc đáng nhớ của tỉ số $\hat m_t / \sqrt{\hat v_t}$:

- Gradient **ổn định** ($g_t$ giữ nguyên dấu và độ lớn): $\hat m \approx g$, $\sqrt{\hat v} \approx |g|$, tỉ số $\approx \pm 1$ → ==bước cập nhật $\approx \eta$ bất kể gradient to hay nhỏ==. Tham số gradient nhỏ (như $w_1$ ở thung lũng) vẫn được bước đủ dài, không bị "bỏ quên" như ở SGD.
- Gradient **nhiễu** ($g_t$ lúc dương lúc âm): $\hat m$ trung bình hóa ra gần 0 còn $\sqrt{\hat v}$ lớn, tỉ số nhỏ → bước bị ghim lại, chính là hướng $w_2$ cần.

Nói cách khác Adam tự nhiên hóa gradient theo phương sai lịch sử của chính nó, nên ==không còn chuyện lr bị kẹp bởi hướng dốc nhất==. Đây là lý do `lr=1e-3` của Adam dùng ngon trên đa số bài toán mà không cần chỉnh, trong khi SGD đòi hỏi mò lr từng bài một.

![Hai đồ thị so sánh ba optimizer trên cùng thung lũng dẹt: bên trái đường đi của SGD nét đứt đỏ zigzag cưa, momentum cam zigzag ít hơn, và Adam xanh dương cong mượt hướng thẳng về tâm; bên phải loss theo từng bước trên thang log, SGD giảm chậm đều, momentum giảm nhanh hơn nhưng rung, Adam xuống thấp nhất](./img/sgd_vs_adam.png)

Đường xanh dương trong hình bên trái là bằng chứng trực quan: không zigzag, không bò chậm theo ngang, Adam uốn thẳng vào tâm vì hai hướng được nhân với lr hiệu dụng riêng.

> [!CAUTION]
> Adam không phải miễn nhiễm với lr sai. `lr` vẫn là cận trên cho bước mỗi tham số (vì $|\hat m/\sqrt{\hat v}| \lesssim 1$); lr quá lớn vẫn cho loss `nan`, chỉ là ngưỡng "quá lớn" của Adam rộng hơn SGD. Và Adam có hai số trạng thái m, v cho **mỗi** tham số, nên bộ nhớ optimizer gấp ~2 lần model: với 225k params là chuyện nhỏ, với model vài tỷ params thì đáng kể.

### Kiểm tra phần 5

<details>
<summary>Một tham số có gradient rất nhỏ (|g| ≈ 0.001) nhưng ổn định suốt nhiều bước. SGD và Adam xử lý nó khác nhau thế nào?</summary>

SGD cho bước $\eta \cdot g \approx 0.001\,\eta$, gần như đứng yên: tham số bị bỏ quên. Adam cho bước $\eta \cdot \hat m/\sqrt{\hat v} \approx \pm \eta$ vì $\hat m/\sqrt{\hat v} \approx g/|g| = \pm 1$: ==tham số được đi bước đầy đủ bất kể gradient nhỏ==. Nếu bạn trả lời "cả hai đều đứng yên" thì điểm nhầm là quên phép chia cho $\sqrt{\hat v}$ chính là phép chuẩn hóa độ lớn.

</details>

<details>
<summary>Trong hình ravine ở trên, vì sao không tăng lr của SGD lên để đi nhanh hơn hướng ngang?</summary>

Vì lr tăng sẽ làm hướng dọc (độ dốc gấp 100 lần) nổ trước: vượt $\eta = 0.01$ là $w_2$ nhảy qua lại phóng to, loss bùng. ==Một lr chung cho mọi hướng chính là gốc rễ vấn đề==, và đó là thứ momentum lẫn Adam sinh ra để sửa. Nếu bạn nghĩ "cứ tăng lr vì cùng một mặt loss", lưu ý mỗi hướng có độ dốc khác nhau nên mỗi hướng có ngưỡng lr an toàn khác nhau.

</details>

## 6. Đọc dòng `torch.optim.Adam(model.parameters(), lr=1e-3)`

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

- `model.parameters()`: iterator qua mọi tensor có `requires_grad`, tức **danh sách 225.034 con số optimizer được phép chỉnh**. Truyền gì vào đây là truyền quyền chỉnh cái đó; muốn đóng băng một tầng chỉ cần `param.requires_grad = False` hoặc không đưa nó vào danh sách.
- `lr=1e-3`: $\eta$ chung lưu trong `optimizer.param_groups`. Có thể nhóm tham số với lr khác nhau (ví dụ features lr nhỏ, classifier lr lớn), MNIST không cần.
- Bên trong, optimizer cấp cho mỗi tham số một `state`: số bước $t$, $m$, $v$ như phần 5. Toàn bộ state này nằm trong `optimizer.state_dict()`, khác với `model.state_dict()` chỉ chứa weights.

Bảng chẩn đoán lr đáng nhớ, bổ sung cho bảng loss ở [Loss deep dive](./05-loss-deep-dive):

| Triệu chứng khi train | Chẩn đoán |
| --------------------- | --------- |
| Loss đứng yên ngay từ đầu | Quên `optimizer.step()`, hoặc `lr` về 0 |
| Loss giảm nhưng rất ì qua 3 epoch | `lr` quá nhỏ, thử nhân 10 |
| Loss giảm rồi nhảy loạn, thành `nan` | `lr` quá lớn, chia 10 |
| Loss giảm nhưng acc kẹt ~0.10 | Không phải lỗi optimizer: kiểm tra forward/nhãn |
| Loss giảm rất chậm, đổi Adam → SGD cùng lr | Bình thường: SGD cần lr riêng, thường lớn hơn 1e-3 |

Quy tắc ngón tay khi chỉnh lr: ==bắt đầu từ mặc định, đổi theo bậc 10 lần== (0.001 → 0.01 hoặc 0.0001), đừng vặn từng chút một. Ranh giới lớn/nhỏ xa nhau hàng bậc nên chỉnh mịn chỉ tốn thời gian.

### Kiểm tra phần 6

<details>
<summary>Đổi torch.optim.Adam thành torch.optim.SGD trong code, giữ nguyên lr=1e-3. Model có học được không?</summary>

Có, nhưng chậm hơn rõ rệt vì SGD dùng một lr cho mọi hướng và 1e-3 khá nhỏ với nó (SGD trên MNIST thường dùng 0.01-0.1, có momentum). Không crash, không sai: chỉ là lr "đúng" của hai optimizer nằm ở vùng khác nhau. Nếu bạn trả lời "không học được" thì nhớ rằng SGD vẫn đi ngược gradient như thường, chỉ thiếu các cơ chế tăng tốc.

</details>

<details>
<summary>Vì sao khi lưu checkpoint để train tiếp (resume), người ta lưu cả optimizer.state_dict() chứ không chỉ model.state_dict()?</summary>

Vì optimizer có trạng thái riêng: với Adam là $t$, $m$, $v$ của từng tham số. Load lại chỉ model.state_dict() thì weights đúng nhưng $m, v$ về 0, optimizer "quên" quá khứ gradient và phải warm up lại vài chục bước đầu. Với MNIST hậu quả nhỏ, nhưng thói quen đúng là lưu cả hai khi muốn resume.

</details>

## Bài tập cuối buổi

Ba bài nhỏ, làm trên giấy trước rồi mới mở đáp án.

### Bài 1: tính tay

Cho $L(w) = w^2$, xuất phát $w_0 = 4$, SGD thuần với $\eta = 0.25$.

1. Tính $g_0$, $w_1$, $w_2$.
2. Bao nhiêu bước để $|w| < 0.1$?

<details>
<summary>Đáp án</summary>

Hệ số mỗi bước: $(1 - 2\eta) = 1 - 0.5 = 0.5$, nên $w$ giảm phân nửa mỗi bước.

- $g_0 = 2w_0 = 8$; $w_1 = 4 - 0.25 \cdot 8 = 2$; $g_1 = 4$; $w_2 = 2 - 0.25 \cdot 4 = 1$.
- $w_t = 4 \cdot 0.5^t$. Cần $4 \cdot 0.5^t < 0.1$ → $0.5^t < 0.025$ → $t > 5.32$, vậy **6 bước** ($w_6 = 0.0625$).

Mở rộng tự hỏi: cùng $w_0 = 4$ nhưng $\eta = 0.6$ thì hệ số là $-0.2$: vẫn hội tụ (vì $|-0.2| < 1$) nhưng $w$ nhảy qua lại đổi dấu mỗi bước, kiểu "vừa đủ không nổ" mà hình phần 2 cảnh báo.

</details>

### Bài 2: đọc hiểu code

Đoạn train loop sau có **một bug âm thầm**. Tìm ra và sửa:

```python
for images, labels in train_loader:
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.zero_grad()
    optimizer.step()
    running_loss += loss.item()
```

<details>
<summary>Đáp án</summary>

Bug: `optimizer.zero_grad()` đặt **sau** `loss.backward()` nên nó xóa luôn gradient vừa tính xong. `step()` sau đó đọc `.grad` = None/0 → ==weights không đổi gì cả, loss đứng im mãi mãi==. Code không crash, log vẫn in loss, chỉ là con số giống hệt nhau mỗi batch.

Sửa: đổi thứ tự thành `zero_grad()` → `backward()` → `step()`:

```python
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

Nếu bạn không tìm ra: dấu hiệu là bất kỳ vị trí "bất thường" của `zero_grad` trong cụm ba dòng. Nó chỉ được phép đứng trước `backward`, tuyệt đối không chen giữa `backward` và `step`.

</details>

### Bài 3: chẩn đoán triệu chứng

Một lần train MNIST cho log:

```
Epoch 1/3 | loss 0.2538 | train acc 0.9206
Epoch 2/3 | loss 0.8841 | train acc 0.7455
Epoch 3/3 | loss nan    | train acc 0.0987
```

1. Chẩn đoán hợp lý nhất là gì?
2. Người này train với `optim.SGD(lr=1e-3)` thấy chậm nên đổi sang `optim.Adam(lr=0.5)`. Có gì sai trong suy luận "Adam mạnh hơn nên chịu được lr lớn hơn" không?

<details>
<summary>Đáp án</summary>

1. **Learning rate quá lớn**. Epoch 1 học bình thường nhưng weights bị đẩy dần ra vùng dốc hơn, đến epoch 2 bước đi bắt đầu vượt đáy (loss bật lên 0.88, acc tụt), epoch 3 `w` phình đến tràn số → `nan`, acc rơi về đúng mức đoán mò 10%. Sửa: giảm `lr` 10 lần rồi train lại.
2. Sai ở chỗ coi lr là thước đo chung. Với Adam, $|\hat m/\sqrt{\hat v}| \lesssim 1$ nên mỗi tham số bước tối đa khoảng $\eta$; `lr=0.5` nghĩa là mỗi bước weights nhảy tới 0.5 đơn vị, khổng lồ so với cỡ weights bình thường. "Adam chịu lr lớn hơn SGD" chỉ đúng theo nghĩa ngưỡng ổn định của nó rộng hơn và ít nhạy hơn, chứ không phải dùng được lr tùy ý. `1e-3` của Adam không quy đổi được sang SGD và ngược lại, mỗi optimizer có vùng lr hợp lý riêng.

Nếu bạn chẩn đoán là "data bẩn" hoặc "model quá nhỏ": lưu ý epoch 1 đã học tốt (0.92) nên pipeline là đúng, vấn đề xuất hiện **giữa chừng** thì hướng nghi đầu tiên luôn là lr.

</details>

## Đọc tiếp

- [Training model](./03-training-model): xem lại ba dòng này trong ngữ cảnh cả loop 5 dòng.
- [Loss deep dive](./05-loss-deep-dive): phần đầu của cùng pipeline, từ logit đến con số loss.
- [Ôn tập](./04-on-tap): kiểm tra lại toàn bộ chương bằng flashcard và quiz.
