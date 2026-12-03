import numpy as np      # thư viện mảng: ảnh trong OpenCV chính là ndarray
import cv2              # thư viện xử lý ảnh (vẽ hình, đọc/ghi ảnh, lọc...)
import matplotlib
matplotlib.use("Agg")             # backend không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt

img = cv2.imread("img/demo.png")

# imread trả None nếu sai đường dẫn, check bằng `is not None`
# (không viết `if img:` vì ndarray không có giá trị đúng/sai duy nhất)
if img is not None:
    print("Doc anh thanh cong")
    print("Shape:", img.shape)   # (height, width, channels)
    print("Dtype:", img.dtype)   # uint8
else:
    print("Khong doc duoc anh")
    

#-----------------------------
#define hàm in ra BGR 
#-----------------------------

# def print_bgr(pixel):
#     b, g, r = pixel
#     print(f"B: {b} | G: {g} | R: {r}")

# print_bgr(img[100, 50])



#-----------------------------
# Cắt vùng ảnh (ROI): slicing numpy img[y1:y2, x1:x2]
#-----------------------------
# roi = img[30:350, 30:350]
# print("ROI shape:", roi.shape)

# # Ghi ra file để xem thử
# cv2.imwrite("img/03-roi.png", roi)


#-----------------------------
# resize, in ảnh ra
#-----------------------------
resize = img[::2,::2]
print("Resize:", resize.shape)   # (height, width, channels)
cv2.imwrite("img/03-resize.png", resize)

#-----------------------------
# Tắt kênh đỏ
#-----------------------------
offred = img.copy()       # copy để không sửa ảnh gốc
offred[:,:, 2] = 0        # BGR: index 0=B, 1=G, 2=R -> set R = 0
print("offred:", offred.shape)
cv2.imwrite("img/03-offred.png", offred)

#-----------------------------
# lấy ra kênh đỏ
#-----------------------------
redchanel = img[:,:, 2]      # lấy 1 kênh
print("redchanel:", redchanel.shape)
cv2.imwrite("img/03-redchanel.png", redchanel)

#-----------------------------
# cộng kênh đỏ lại vào offred -> khôi phục ảnh gốc
#-----------------------------
restored = offred.copy()
restored[:,:, 2] = redchanel   # offred đang là 0 nên gán = cộng
print("restored:", restored.shape)
print("Giong anh goc:", np.array_equal(restored, img))  # True
cv2.imwrite("img/03-restored.png", restored)

# ----------------
# Plot pipeline
# ----------------
plt.figure(figsize=(15, 10))
panels = [
    (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),      "Goc"),
    (cv2.cvtColor(resize, cv2.COLOR_BGR2RGB),   "Resize [::2]"),
    (cv2.cvtColor(offred, cv2.COLOR_BGR2RGB),   "Tat kenh R"),
    (redchanel,                                 "Kenh R"),
    (cv2.cvtColor(restored, cv2.COLOR_BGR2RGB), "Khoi phuc"),
    (None,                                      ""),
]
for i, (im, title) in enumerate(panels):
    ax = plt.subplot(2, 3, i + 1)
    ax.set_title(title)
    ax.axis("off")
    if im is not None:
        ax.imshow(im, cmap="gray")   # anh 3 kenh RGB thi cmap bi bo qua
plt.tight_layout()
plt.savefig("img/03-pipeline.png")
plt.close()

