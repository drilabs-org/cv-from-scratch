import torch
import torch.nn as nn


# Input: [N, 1, 28, 28]  (batch, kenh, cao, rong)
# Output: [N, 10]        (10 logit ung voi chu so 0-9)
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Phan trich dac trung: conv + relu + pool lap lai 2 lan
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),    # 1x28x28 -> 32x26x26
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> 32x13x13
            nn.Conv2d(32, 64, kernel_size=3),   # -> 64x11x11
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> 64x5x5
        )

        # Phan phan loai: duoi phang roi qua 2 lop Linear
        self.classifier = nn.Sequential(
            nn.Flatten(),                       # -> 64*5*5 = 1600
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10),                 # -> 10 logit
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = DigitCNN()
    print(model)                                        # xem kien truc

    x = torch.randn(1, 1, 28, 28) # random các giá trị trọng số của model
    print(model(x).shape)                               # phai ra [1, 10]

    print(sum(p.numel() for p in model.parameters()))   # ~421k params
