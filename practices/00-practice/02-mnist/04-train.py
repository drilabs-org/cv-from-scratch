import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ------------------------------------------------------------
# 1. LOAD DATA (lap lai tu 02-load_data.py)
# ------------------------------------------------------------

# Pipeline xu ly anh truoc khi dua vao model:
#   ToTensor  : PIL Image -> Tensor, scale pixel [0,255] -> [0,1]
#   Normalize : chuan hoa ve quanh 0 bang mean/std cua MNIST
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_set = datasets.MNIST("./data", train=True, download=True,
                           transform=transform)
test_set = datasets.MNIST("./data", train=False, download=True,
                          transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)


# ------------------------------------------------------------
# 2. DINH NGHIA MODEL (lap lai tu 03-model.py)
# ------------------------------------------------------------
# Input: [N, 1, 28, 28]  (batch, kenh, cao, rong)
# Output: [N, 10]        (10 logit ung voi chu so 0-9)
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),    # 1x28x28 -> 32x26x26
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> 32x13x13
            nn.Conv2d(32, 64, kernel_size=3),   # -> 64x11x11
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> 64x5x5
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                       # -> 64*5*5 = 1600
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10),                 # -> 10 logit
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ------------------------------------------------------------
# 3. DEVICE + MODEL + LOSS + OPTIMIZER
# ------------------------------------------------------------

# Chon device (logic tu 01-check_env.py, nhung bo qua mps)
# Khuyen dung cpu: MNIST nho, CPU train ~1 phut.
# mps tung crash voi torch moi tren macOS nen khong dung.
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = DigitCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


# ------------------------------------------------------------
# 4. TRAIN LOOP
# ------------------------------------------------------------
num_epochs = 3

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)            # forward (pytorch will call forward() same as model.forward(images))
        #! -> images [64, 1, 28, 28]: batch 64 ảnh 
        #! -> outputs có shape [64, 10] -> ví dụ: outputs[0] tensor([ 0.3, -1.2, 5.7, 0.1, ..., -0.4 ])
        loss = criterion(outputs, labels)  # đo mức sai
        #! -> tensor scalar, vd tensor(2.3125, grad_fn=<NllLossBackward>)
        #! -> trung bình cross-entropy của 64 ảnh trong batch
        optimizer.zero_grad()              # xóa gradient cũ
        #! -> PyTorch cộng dồn gradient mỗi lần backward
        #! -> không xóa thì gradient bị cộng dồn sai qua các batch
        loss.backward()                    # tính gradient
        #! -> đạo hàm loss theo mọi weight, lưu vào param.grad
        #! -> vd model.features[0].weight.grad có shape [32, 1, 3, 3]
        optimizer.step()                   # cập nhật weights
        #! -> w = w - lr * grad (Adam dùng bản tinh chỉnh theo lr)

        running_loss += loss.item() * images.size(0)
        #! -> loss.item() là trung bình của batch, nhân lại batch size
        #!    để ra tổng loss của cả epoch (chia cho total ở dưới)
        correct += (outputs.argmax(1) == labels).sum().item()
        #! -> argmax(1): lấy lớp có logit lớn nhất, vd [2, 7, 0, ...] shape [64]
        #! -> == labels: tensor bool, vd [True, False, True, ...]
        #! -> .sum().item(): đếm số ảnh đoán đúng trong batch
        total += labels.size(0)
        #! -> đếm tổng số ảnh (batch cuối chỉ có 32 ảnh, 60000 % 64 = 32)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"epoch {epoch + 1}/{num_epochs} - "
          f"loss {epoch_loss:.4f} - train acc {epoch_acc:.4f}")


# ------------------------------------------------------------
# 5. LUU WEIGHTS (file 05-06 se load lai)
# ------------------------------------------------------------
torch.save(model.state_dict(), "mnist_cnn.pt")
print("Da luu weights -> mnist_cnn.pt")
