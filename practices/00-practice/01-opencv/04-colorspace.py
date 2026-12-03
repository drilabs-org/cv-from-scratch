import numpy as np      # thư viện mảng: ảnh trong OpenCV chính là ndarray
import cv2              # thư viện xử lý ảnh (vẽ hình, đọc/ghi ảnh, lọc...)
import matplotlib
matplotlib.use("Agg")             # backend không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt   # vẽ đồ thị histogram


img = cv2.imread("img/rose.png")

# imread trả None nếu sai đường dẫn, check bằng `is not None`
# (không viết `if img:` vì ndarray không có giá trị đúng/sai duy nhất)
if img is not None:
    print("Doc anh thanh cong")
    print("Shape:", img.shape)   # (height, width, channels)
    print("Dtype:", img.dtype)   # uint8
else:
    print("Khong doc duoc anh")
    
# ------------------------
# GRAY Convert
# ------------------------

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("Gray image")
print("Shape:", gray.shape)   # (height, width, channels)
print("Dtype:", gray.dtype)   # uint8

cv2.imwrite("img/04-gray.png", gray)

# ------------------------
# HSV Convert
# ------------------------
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
print("HSV image")
print("Shape:", hsv.shape)   # (height, width, channels)
print("Dtype:", hsv.dtype)   # uint8

h, s, v = cv2.split(hsv)
cv2.imwrite("img/04-hsv_h.png", h)
cv2.imwrite("img/04-hsv_s.png", s)
cv2.imwrite("img/04-hsv_v.png", v)

# cv2.imwrite("img/04-hsv.png", hsv)

# ------------------------
# Khoanh vung mau do
# ------------------------
mask1 = cv2.inRange(hsv, (0, 50, 50), (15, 255, 255))      # red in 0-10
mask2 = cv2.inRange(hsv, (165, 50, 50), (179, 255, 255))   # red in 170-179
mask = mask1 | mask2                                       # hop 2 khoang
red_only = cv2.bitwise_and(img, img, mask=mask)            # giu lai vung do

cv2.imwrite("img/04-mask1.png", mask1)
cv2.imwrite("img/04-mask2.png", mask2)
cv2.imwrite("img/04-mask.png", mask)
cv2.imwrite("img/04-red_only.png", red_only)

print("Mask1 trang:", np.count_nonzero(mask1))
print("Mask2 trang:", np.count_nonzero(mask2))
print("Mask tong:", np.count_nonzero(mask))

# ------------------------
# Histogram
# ------------------------
# calcHist(images, channels, mask, histSize, ranges)
# -> đếm số pixel theo từng mức sáng 0-255
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

plt.figure()
plt.title("Gray Histogram")
plt.xlabel("Muc sang (0-255)")
plt.ylabel("So pixel")
plt.plot(hist)
plt.xlim([0, 256])
plt.savefig("img/04-hist_gray.png")
plt.close()

# Histogram từng kênh màu B, G, R
colors = ("b", "g", "r")
plt.figure()
plt.title("Color Histogram")
for i, col in enumerate(colors):
    hc = cv2.calcHist([img], [i], None, [256], [0, 256])
    plt.plot(hc, color=col)
    plt.xlim([0, 256])
plt.savefig("img/04-hist_color.png")
plt.close()

# ------------------------
# Histogram Equalization
# ------------------------
# equalizeHist: "kéo giãn" histogram ra đều trên 0-255
# -> tăng độ tương phản cho ảnh xám bị tối/sáng cụm 1 vùng
gray_eq = cv2.equalizeHist(gray)
cv2.imwrite("img/04-gray_eq.png", gray_eq)

hist_eq = cv2.calcHist([gray_eq], [0], None, [256], [0, 256])

# So sánh trước/sau: ảnh + histogram tương ứng
plt.figure(figsize=(10, 6))
plt.subplot(2, 2, 1); plt.imshow(gray, cmap="gray");    plt.title("Truoc");        plt.axis("off")
plt.subplot(2, 2, 2); plt.imshow(gray_eq, cmap="gray"); plt.title("Sau equalize"); plt.axis("off")
plt.subplot(2, 2, 3); plt.plot(hist);    plt.xlim([0, 256]); plt.title("Hist truoc")
plt.subplot(2, 2, 4); plt.plot(hist_eq); plt.xlim([0, 256]); plt.title("Hist sau")
plt.tight_layout()
plt.savefig("img/04-equalize_compare.png")
plt.close()

# ------------------------
# Plot pipeline
# ------------------------
plt.figure(figsize=(20, 10))
panels = [
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),      "Goc"),
    (gray,                                      "Gray"),
    (h,                                         "H"),
    (s,                                         "S"),
    (v,                                         "V"),
    (mask,                                      "Mask do"),
    (cv2.cvtColor(red_only, cv2.COLOR_BGR2RGB), "Chi mau do"),
    (gray_eq,                                   "Gray equalize"),
]
for i, (im, title) in enumerate(panels):
    ax = plt.subplot(2, 4, i + 1)
    ax.set_title(title)
    ax.axis("off")
    if im is not None:
        ax.imshow(im, cmap="gray")   # anh 3 kenh RGB thi cmap bi bo qua
plt.tight_layout()
plt.savefig("img/04-pipeline.png")
plt.close()
