import numpy as np      # thư viện mảng: ảnh trong OpenCV chính là ndarray
import cv2              # thư viện xử lý ảnh (vẽ hình, đọc/ghi ảnh, lọc...)
import matplotlib
matplotlib.use("Agg")             # backend không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt

img = cv2.imread("img/rose.png")
# img = cv2.imread("img/rose.png")


# imread trả None nếu sai đường dẫn, check bằng `is not None`
# (không viết `if img:` vì ndarray không có giá trị đúng/sai duy nhất)
if img is not None:
    print("Doc anh thanh cong")
    print("Shape:", img.shape)   # (height, width, channels)
    print("Dtype:", img.dtype)   # uint8
else:
    print("Khong doc duoc anh")
    

# ----------------------
# Kernel tự định nghĩa
# ----------------------

s = 31
# kernel = np.ones((s, s), np.float32) / (s*s)
# kernel = np.array([[-1,-1,-1], [-1,7,-1], [-1,-1,-1]], np.float32)

# High-pass 5x5: giữ cạnh/chi tiết, vùng phẳng ra đen (tổng kernel = 0)
# kernel = np.array([
#     [-1,-1,-1,-1,-1],
#     [-1,-1,-1,-1,-1],
#     [-1,-1,24,-1,-1],
#     [-1,-1,-1,-1,-1],
#     [-1,-1,-1,-1,-1],
# ], np.float32)

# Low-pass 5x5 (Gaussian xấp xỉ): làm mờ mượt, tổng kernel = 1
kernel = np.array([
    [1,  4,  7,  4, 1],
    [4, 16, 26, 16, 4],
    [7, 26, 41, 26, 7],
    [4, 16, 26, 16, 4],
    [1,  4,  7,  4, 1],
], np.float32) / 273

img_out = cv2.filter2D(img, -1, kernel)
cv2.imwrite("img/05-self-kernel.png", img_out)
print("img_out")
print("Shape:", img_out.shape)   # (height, width, channels)
print("Dtype:", img_out.dtype)   # uint8


# ----------------------
# GaussianBlur vs medianBlur
# ----------------------
# Gaussian: trung bình có trọng số -> mờ cả cạnh lẫn nhiễu
# Median:   lấy giá trị giữa của lân cận -> diệt nhiễu chấm, giữ cạnh tốt hơn
img_gauss  = cv2.GaussianBlur(img, (s, s), 0)
img_median = cv2.medianBlur(img, s)

cv2.imwrite("img/05-gaussian.png", img_gauss)
cv2.imwrite("img/05-median.png", img_median)

# So sánh 3 ảnh trên 1 hàng (đổi BGR -> RGB cho matplotlib hiển thị đúng màu)
plt.figure(figsize=(15, 5))
for i, (im, title) in enumerate([
    (img, "Goc"), (img_gauss, f"GaussianBlur {s}x{s}"), (img_median, f"medianBlur {s}")
]):
    plt.subplot(1, 3, i + 1)
    plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
plt.tight_layout()
plt.savefig("img/05-gauss-vs-median.png")
plt.close()


# ----------------------
# Threshold trên gray
# ----------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Nguong co dinh: pixel > 127 -> 255, con lai -> 0
_, th_fixed = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 2. Otsu: tu tim nguong toi uu tu histogram (tham so thresh bi bo qua)
otsu_val, th_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Nguong Otsu:", otsu_val)

# 3. Adaptive: nguong rieng cho tung vung 11x11
#    = trung binh Gaussian lan can - C (=2)
th_adaptive = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 11, 2)

plt.figure(figsize=(15, 10))
panels = [
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "Goc"),
    (gray, "Gray goc"),
    (None, ""),                                        # o trong goc phai tren
    (th_fixed, "Fixed 127"),
    (th_otsu, f"Otsu ({otsu_val:.0f})"),
    (th_adaptive, "Adaptive Gaussian"),
]
for i, (im, title) in enumerate(panels):
    ax = plt.subplot(2, 3, i + 1)
    ax.set_title(title)
    ax.axis("off")
    if im is not None:
        ax.imshow(im, cmap="gray")   # anh 3 kenh RGB thi cmap bi bo qua
plt.tight_layout()
plt.savefig("img/05-thresholds.png")
plt.close()

# ----------------------
# Plot pipeline
# ----------------------
plt.figure(figsize=(20, 10))
panels = [
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),        "Goc"),
    (cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB),    "Kernel 5x5"),
    (cv2.cvtColor(img_gauss, cv2.COLOR_BGR2RGB),  f"GaussianBlur {s}x{s}"),
    (cv2.cvtColor(img_median, cv2.COLOR_BGR2RGB), f"medianBlur {s}"),
    (gray,                                        "Gray"),
    (th_fixed,                                    "Fixed 127"),
    (th_otsu,                                     f"Otsu ({otsu_val:.0f})"),
    (th_adaptive,                                 "Adaptive Gaussian"),
]
for i, (im, title) in enumerate(panels):
    ax = plt.subplot(2, 4, i + 1)
    ax.set_title(title)
    ax.axis("off")
    if im is not None:
        ax.imshow(im, cmap="gray")   # anh 3 kenh RGB thi cmap bi bo qua
plt.tight_layout()
plt.savefig("img/05-pipeline.png")
plt.close()
