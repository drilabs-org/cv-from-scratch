import numpy as np      # thư viện mảng: ảnh trong OpenCV chính là ndarray
import cv2              # thư viện xử lý ảnh (vẽ hình, đọc/ghi ảnh, lọc...)
import matplotlib
matplotlib.use("Agg")             # backend không mở cửa sổ, chỉ savefig
import matplotlib.pyplot as plt


# Shape của ảnh theo quy ước (height, width, channels):
#   cao 250, rộng 400, 3 kênh màu BGR
shapeImg = (250, 400, 3)

# Tạo mảng kích thước shapeImg, mọi phần tử = 255 (tờ giấy trắng)
# dtype=uint8: pixel là số nguyên không dấu 8-bit, giá trị 0-255
img = np.full(shapeImg, 255, dtype=np.uint8)

# Chụp lại từng bước để vẽ pipeline ở cuối
steps = [("Trang giay trang", img.copy())]

#? Vẽ hình chữ nhật:
#   (30, 30)   -> góc trên-trái, tọa độ (x, y)
#   (150, 150) -> góc dưới-phải
#   (200, 60, 40) -> màu theo thứ tự BGR (Blue=200, Green=60, Red=40)
#   -1 -> tô kín; số dương thì là độ dày viền
cv2.rectangle(img, (30, 30), (150, 150), (200, 60, 40), -1)
steps.append(("+ Rectangle", img.copy()))

#? Vẽ hình tròn tô kín:
#   (300, 80) -> tâm (x, y)
#   50 -> bán kính
cv2.circle(img, (300, 80), 50, (60, 180, 75), -1)
steps.append(("+ Circle", img.copy()))

#? Viết chữ "CV":
#   (140, 220) -> điểm gốc DƯỚI-TRÁI của chữ (khác với gốc trên-trái)
#   FONT_HERSHEY_SIMPLEX -> kiểu chữ có sẵn
#   2 -> fontScale (hệ số phóng to)
#   (30, 30, 30) -> màu xám đậm, gần đen
#   5 -> độ dày nét chữ
cv2.putText(img, "CV", (140, 220), cv2.FONT_HERSHEY_SIMPLEX,
            2, (30, 30, 30), 5)
steps.append(("+ Text", img.copy()))

#? Ghi mảng ra file PNG. Trả về True/False, False nếu thư mục img/ không tồn tại
cv2.imwrite("img/02-sample.png", img)
# print(img)   # bỏ comment để xem mảng số của ảnh

# ----------------
# Plot pipeline
# ----------------
plt.figure(figsize=(16, 4))
for i, (title, im) in enumerate(steps):
    ax = plt.subplot(1, len(steps), i + 1)
    ax.set_title(title)
    ax.axis("off")
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
plt.tight_layout()
plt.savefig("img/02-pipeline.png")
plt.close()
