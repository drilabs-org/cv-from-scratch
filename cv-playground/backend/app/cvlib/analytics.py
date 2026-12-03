"""Full-image analysis for the /analytics page: stats, histograms, channels."""
import base64

import cv2
import numpy as np

# channel images are re-encoded for display; cap size to bound the payload
MAX_DIM = 1024


def _png_b64(img) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("failed to encode channel image")
    return base64.b64encode(buf.tobytes()).decode()


def _channel_stats(img) -> dict:
    """img: HxWx3 uint8 -> per-channel mean/std/min/max (index order = B,G,R or H,S,V)."""
    mean, std = cv2.meanStdDev(img)
    flat = img.reshape(-1, img.shape[2])
    return {
        "mean": np.round(mean.ravel(), 2).tolist(),
        "std": np.round(std.ravel(), 2).tolist(),
        "min": flat.min(axis=0).tolist(),
        "max": flat.max(axis=0).tolist(),
    }


def _hist(img, channel, size, lo=0, hi=256) -> list[int]:
    h = cv2.calcHist([img], [channel], None, [size], [lo, hi])
    return h.ravel().astype(int).tolist()


def _display(img):
    """Downscale for the channel thumbnails; stats/hists still use the full image."""
    h, w = img.shape[:2]
    scale = min(1.0, MAX_DIM / max(h, w))
    if scale >= 1.0:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)),
                      interpolation=cv2.INTER_AREA)


def analyze(img) -> dict:
    """img: BGR uint8 ndarray -> {info, stats, histograms, channels}."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    gmean, gstd = cv2.meanStdDev(gray)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    disp = _display(img)
    dhsv = _display(hsv)
    dgray = _display(gray)
    b, g, r = cv2.split(disp)
    hh, s, v = cv2.split(dhsv)
    zeros = np.zeros_like(dgray)
    full = np.full_like(dgray, 255)
    # hue alone as grayscale is dim; render each pixel's hue as a pure color
    hue_color = cv2.cvtColor(cv2.merge([hh, full, full]), cv2.COLOR_HSV2BGR)

    channels = {
        "gray": _png_b64(dgray),
        "b": _png_b64(cv2.merge([b, zeros, zeros])),
        "g": _png_b64(cv2.merge([zeros, g, zeros])),
        "r": _png_b64(cv2.merge([zeros, zeros, r])),
        "h": _png_b64(hue_color),
        "s": _png_b64(s),
        "v": _png_b64(v),
    }

    return {
        "info": {
            "width": int(w),
            "height": int(h),
            "channels": int(img.shape[2]) if img.ndim == 3 else 1,
            "dtype": str(img.dtype),
            "pixels": int(h * w),
            "bytes": int(img.nbytes),
        },
        "stats": {
            "bgr": _channel_stats(img),
            "hsv": _channel_stats(hsv),
            "gray": {
                "mean": round(float(gmean[0][0]), 2),
                "std": round(float(gstd[0][0]), 2),
                "min": int(gray.min()),
                "max": int(gray.max()),
            },
            "sharpness": round(sharpness, 2),
        },
        "histograms": {
            "gray": _hist(gray, 0, 256),
            "b": _hist(img, 0, 256),
            "g": _hist(img, 1, 256),
            "r": _hist(img, 2, 256),
            "h": _hist(hsv, 0, 180, 0, 180),
            "s": _hist(hsv, 1, 256),
            "v": _hist(hsv, 2, 256),
        },
        "channels": channels,
    }
