import numpy as np      # thư viện mảng: ảnh trong OpenCV chính là ndarray
import cv2              # thư viện xử lý ảnh (vẽ hình, đọc/ghi ảnh, lọc...)
import matplotlib
matplotlib.use("Agg")             # backend không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt


img = cv2.imread("img/sample.png")
# img = cv2.imread("img/rose.png")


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
# Canny
# ----------------

s = 5 
blur  = cv2.GaussianBlur(gray, (s, s), 0)
edges = cv2.Canny(blur, 50, 150)

cv2.imwrite("img/06-edge-canny.png", edges)

# ----------------
# Contours
# ----------------

# findContours cần "vật trắng nền đen" -> Otsu, rồi tự đảo nếu nền thành trắng
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Auto-invert: nếu mép ảnh (thường là nền) trắng -> đảo để vật thành trắng
border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
if border.mean() > 127:
    binary = cv2.bitwise_not(binary)
cv2.imwrite("img/06-otsu.png", binary)

contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("So contours:", len(contours))

# Vẽ contour lên ảnh gốc rồi mới imwrite
img_contours = img.copy()
cv2.drawContours(img_contours, contours, -1, (0, 255, 0), 2)
cv2.imwrite("img/06-edge-contours.png", img_contours)

# Vẽ contour trên canvas đen trống (không đè ảnh gốc)
canvas = np.zeros_like(img)
cv2.drawContours(canvas, contours, -1, (0, 255, 0), 2)
cv2.imwrite("img/06-contours-only.png", canvas)

# ----------------
# Duyet tung contour
# ----------------

img_box = img.copy()
kept = 0
shapes = []
for c in contours:
    area = cv2.contourArea(c)
    if area < 500:                    # bo contour nho (nhieu)
        continue
    kept += 1
    cv2.drawContours(img_box, [c], -1, (0, 255, 0), 2)

    x, y, w, h = cv2.boundingRect(c)  # hinh chu nhat bao quanh contour
    cv2.rectangle(img_box, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # approxPolyDP: luoc bot dinh da giac, epsilon ti le voi chu vi
    peri   = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.04 * peri, True)
    if len(approx) == 3:
        shape = "tam giac"
    elif len(approx) == 4:
        shape = "tu giac"
    else:
        shape = "gan tron"
    shapes.append(shape)

    cv2.putText(img_box, f"{len(approx)} {shape} ",  (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

print("So contour giu lai:", kept)
print("Hinh doan duoc:", shapes)
cv2.imwrite("img/06-bounding-box.png", img_box)


# ----------------
# Plot pipeline
# ----------------
plt.figure(figsize=(20, 10))
panels = [
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),          "Goc"),
    (blur,                                          "Blur"),
    (edges,                                         "Canny edges"),
    (None,                                          ""),
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),          "Goc"),
    (binary,                                        "Otsu binary"),
    (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),       "Contours"),
    (cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB), "Contours tren goc"),
]
for i, (im, title) in enumerate(panels):
    ax = plt.subplot(2, 4, i + 1)
    ax.set_title(title)
    ax.axis("off")
    if im is not None:
        ax.imshow(im, cmap="gray")   # anh 3 kenh RGB thi cmap bi bo qua
plt.tight_layout()
plt.savefig("img/06-pipeline.png")
plt.close()