import argparse
import cv2


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_blur(img, ksize=5, sigma=0, pipe=None):
    gray = to_gray(img)
    blur = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    if pipe is not None:
        pipe.add("Grayscale", gray)
        pipe.add("Gaussian blur", blur, ksize=ksize, sigma=sigma)
    return blur


def to_edges(img, t1=50, t2=150, ksize=5, aperture=3, l2=False, pipe=None):
    blur = to_blur(img, ksize, pipe=pipe)
    edges = cv2.Canny(blur, t1, t2, apertureSize=aperture, L2gradient=l2)
    if pipe is not None:
        pipe.add("Canny", edges, t1=t1, t2=t2,
                 aperture=aperture, l2gradient=l2)
    return edges


def to_binary(img, method="otsu", ksize=5, block=11, C=2, pipe=None):
    blur = to_blur(img, ksize, pipe=pipe)
    if method == "adaptive":
        b = cv2.adaptiveThreshold(blur, 255,
                                  cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, block, C)
        title, cfg = "Adaptive threshold", {"block": block, "C": C}
    else:
        _, b = cv2.threshold(blur, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        title, cfg = "Otsu threshold", {}
    if pipe is not None:
        pipe.add(title, b, **cfg)
    return b


def isolate_hsv(img, h_lo=165, h_hi=15, s_lo=50, s_hi=255,
                v_lo=50, v_hi=255, pipe=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if h_lo <= h_hi:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
    else:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (179, s_hi, v_hi)) \
             | cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi, s_hi, v_hi))
    out = cv2.bitwise_and(img, img, mask=mask)
    if pipe is not None:
        pipe.add("HSV mask", mask,
                 h=f"{h_lo}-{h_hi}", s=f"{s_lo}-{s_hi}", v=f"{v_lo}-{v_hi}")
        pipe.add("Masked output", out)
    return out, int(cv2.countNonZero(mask))


def count_objects(img, min_area=500, ksize=5, method="otsu", invert="auto",
                  dilate=0, block=11, C=2, pipe=None):
    binary = to_binary(img, method, ksize, block, C, pipe=pipe)
    white_ratio = (binary > 0).mean()
    inverted = invert == "always" or (
        invert == "auto" and bool(white_ratio > 0.5)
    )
    if inverted:
        binary = cv2.bitwise_not(binary)
    if pipe is not None:
        pipe.add("Polarity fix", binary, invert=invert, applied=inverted)
    if dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate, dilate))
        binary = cv2.dilate(binary, kernel)
        if pipe is not None:
            pipe.add("Dilate", binary, ksize=dilate)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = img.copy()
    kept = [c for c in contours if cv2.contourArea(c) > min_area]
    for c in kept:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if pipe is not None:
        pipe.add("Bounding boxes", out, min_area=min_area, count=len(kept))
    return out, len(kept)


def main():
    parser = argparse.ArgumentParser(description="Cong cu xu ly anh don gian")
    parser.add_argument("image", help="Duong dan anh dau vao")
    parser.add_argument("command",
                        choices=["gray", "blur", "edges", "binary", "red",
                                 "count"])
    parser.add_argument("--out", default="output.png")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Khong doc duoc anh: {args.image}")

    if args.command == "count":
        out, n = count_objects(img)
        print(f"Tim thay {n} vat the")
    elif args.command == "red":
        out, n = isolate_hsv(img)
        print(f"Mask trang: {n} pixel")
    else:
        out = {
            "gray": to_gray,
            "blur": to_blur,
            "edges": to_edges,
            "binary": to_binary,
        }[args.command](img)

    cv2.imwrite(args.out, out)
    print(f"Da luu: {args.out}")


if __name__ == "__main__":
    main()
