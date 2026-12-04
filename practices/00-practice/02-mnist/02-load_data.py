import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

# Pipeline xu ly anh truoc khi dua vao model:
#   ToTensor  : PIL Image -> Tensor, scale pixel [0,255] -> [0,1]
#   Normalize : chuan hoa ve quanh 0 bang mean/std cua MNIST
#               (anh xam nen chi co 1 kenh -> tuple 1 phan tu)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Dataset: tu tai ve ./data neu chua co (download=True)
#   train=True  -> doc train-images/labels (60k anh)
#   train=False -> doc t10k-images/labels  (10k anh test)
train_set = datasets.MNIST("./data", train=True, download=True,
                           transform=transform)
test_set = datasets.MNIST("./data", train=False, download=True,
                          transform=transform)

# DataLoader: chia dataset thanh tung batch de train
#   train: batch 64, xao tron moi epoch (model khong hoc thuoc thu tu)
#   test : batch 1000, khong can xao
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)

print("train_set", len(train_set))
print("test_set", len(test_set))


# ------------------------------------------------------------
# 2. XEM DATA DE HIEU
# ------------------------------------------------------------

# 2.1. Mot phan tu cua dataset: (anh, nhan)
#   img   : Tensor [1, 28, 28] - 1 kenh xam, 28x28 pixel
#   label : so nguyen 0-9
img, label = train_set[0]
print("\n--- 1 phan tu ---")
print("img.shape :", img.shape)       # torch.Size([1, 28, 28])
print("img.dtype :", img.dtype)       # torch.float32
print("label     :", label)           # vi du: 5

# Gia tri pixel sau ToTensor + Normalize
#   ToTensor  : [0,255] -> [0,1]
#   Normalize : (x - 0.1307) / 0.3081 -> nam quanh 0
print("pixel min :", img.min().item())   # ~ -0.42 (pixel den)
print("pixel max :", img.max().item())   # ~  2.82 (pixel trang)

# 2.2. Mot batch tu DataLoader: (batch_img, batch_label)
images, labels = next(iter(train_loader))
print("\n--- 1 batch train ---")
print("images.shape:", images.shape)  # [64, 1, 28, 28]
print("labels.shape:", labels.shape)  # [64]
print("labels      :", labels[:16])   # 16 nhan dau tien

# 2.3. Phan bo nhan: MNIST gan nhu can bang, moi so ~6k anh
print("\n--- phan bo nhan (train) ---")
print(torch.bincount(train_set.targets))

# 2.4. In 1 anh bang ASCII de "nhin" ngay trong terminal
# Can dao normalize de ve dung do sang: x*0.3081 + 0.1307
print("\n--- anh dau tien (label", label, ") ---")
px = (img[0] * 0.3081 + 0.1307).numpy()     # ve lai [0,1]
chars = " .:-=+*#%@"
for row in px[::2]:                          # 2 dong pixel -> 1 dong chu
    print("".join(chars[min(int(v * 10), 9)] for v in row))

# 2.5. (Tuy chon) Xem 16 anh bang matplotlib - bo comment neu can
# fig, axes = plt.subplots(2, 8, figsize=(12, 3))
# for i, ax in enumerate(axes.flat):
#     ax.imshow(images[i, 0], cmap="gray")
#     ax.set_title(int(labels[i]))
#     ax.axis("off")
# plt.tight_layout()
# plt.show()
