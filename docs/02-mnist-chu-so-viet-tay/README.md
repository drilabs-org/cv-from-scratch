---
title: "Project 2: Nhận diện chữ số viết tay"
description: "Mục lục Project 2: lý thuyết CNN trên MNIST, thực hành, training model và trang ôn tập."
---

# Project 2: Nhận diện chữ số viết tay

==Lần đầu bạn để máy tự học quy tắc từ dữ liệu== thay vì viết tay như ở Project 1. MNIST nhỏ, sạch và train được trên CPU nên rất hợp để nắm trọn pipeline deep learning.

## Nên đọc theo thứ tự

0. [PyTorch cơ bản](./00-pytorch): tensor, `nn.Module`, `forward`, loss và optimizer, đủ để đọc code trước khi học lý thuyết.
1. [Lý thuyết](./01-ly-thuyet): machine learning, CNN và các khái niệm nền.
2. [Thực hành](./guide): tự viết pipeline thành từng file, train model rồi test bằng CV Playground chạy trong Docker.
3. [Training model](./03-training-model): hiểu từng bước của quá trình huấn luyện.
4. [Ôn tập](./04-on-tap): flashcard, điền chỗ trống, quiz và FAQ để tự kiểm tra.
5. [Loss deep dive](./05-loss-deep-dive) *(đọc thêm sau mục 3)*: mổ xẻ `CrossEntropyLoss` từng lớp, từ logit đến con số loss in ra.
6. [Optimizer deep dive](./06-optimizer-deep-dive) *(đọc thêm sau mục 3)*: mổ xẻ `backward`, `zero_grad` và `step`, từ gradient đến Adam.

> [!TIP]
> Nếu chỉ muốn thấy kết quả trước, chạy thử task `p2-digit` rồi quay lại đọc lý thuyết cho dễ hình dung.

## Tiếp theo

- [Project 3: Nhận diện biển báo giao thông](../03-bien-bao-giao-thong)
