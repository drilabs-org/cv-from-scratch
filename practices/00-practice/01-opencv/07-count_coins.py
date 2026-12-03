import numpy as np      # thư viện mảng: ảnh trong OpenCV chính là ndarray
import cv2              # thư viện xử lý ảnh (vẽ hình, đọc/ghi ảnh, lọc...)
import matplotlib
matplotlib.use("Agg")             # backend không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt


img = cv2.imread("img/coins.jpg")


# imread trả None nếu sai đường dẫn, check bằng `is not None`
# (không viết `if img:` vì ndarray không có giá trị đúng/sai duy nhất)
if img is not None:
    print("Doc anh thanh cong")
    print("Shape:", img.shape)   # (height, width, channels)
    print("Dtype:", img.dtype)   # uint8
else:
    print("Khong doc duoc anh")


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ----------------
# Pipeline dem xu
# ----------------

blur = cv2.GaussianBlur(gray, (7, 7), 0)
_, binary = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# findContours cần "vật trắng nền đen" -> tự đảo nếu mép ảnh (nền) trắng
border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
if border.mean() > 127:
    binary = cv2.bitwise_not(binary)
cv2.imwrite("img/07-otsu.png", binary)

contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_SIMPLE)
coins = [c for c in contours if cv2.contourArea(c) > 1000]
print("So contours:", len(contours))
print("So dong xu:", len(coins))

# ----------------
# Ve ket qua
# ----------------

img_box = img.copy()
for i, c in enumerate(coins, 1):
    cv2.drawContours(img_box, [c], -1, (0, 255, 0), 2)

    x, y, w, h = cv2.boundingRect(c)  # hinh chu nhat bao quanh contour
    cv2.rectangle(img_box, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(img_box, str(i), (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

cv2.imwrite("img/07-coins.png", img_box)

# ----------------
# Plot pipeline
# ----------------
plt.figure(figsize=(16, 4))
panels = [
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),     "Goc"),
    (blur,                                     "Blur"),
    (binary,                                   "Otsu binary"),
    (cv2.cvtColor(img_box, cv2.COLOR_BGR2RGB), f"{len(coins)} dong xu"),
]
for i, (im, title) in enumerate(panels):
    ax = plt.subplot(1, 4, i + 1)
    ax.set_title(title)
    ax.axis("off")
    ax.imshow(im, cmap="gray")   # anh 3 kenh RGB thi cmap bi bo qua
plt.tight_layout()
plt.savefig("img/07-pipeline.png")
plt.close()
