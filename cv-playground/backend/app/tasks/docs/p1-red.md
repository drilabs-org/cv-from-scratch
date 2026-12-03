# Isolate red (`p1-red`)

Color-range thresholding in HSV space: the image is converted from BGR to HSV, `cv2.inRange` builds a binary mask of pixels inside the chosen H/S/V ranges, and `cv2.bitwise_and` blacks out everything else. This is the standard way to segment objects by color.

## Place in the pipeline

```mermaid
flowchart LR
    A["BGR"] --> B["cvtColor to HSV"]
    B --> C["inRange<br/>(H/S/V bounds)"]
    C --> D["bitwise_and<br/>(keep color only)"]
```

## Theory: why HSV, and why hue wraps

RGB (and OpenCV's BGR) mixes brightness into every channel, so "red" is hard to express as 3 independent bounds. HSV separates color into **Hue** (the tint, on a color wheel), **Saturation** (how vivid vs. washed-out) and **Value** (how bright). A color family like "red" then becomes a simple box in H/S/V space, mostly driven by H.

OpenCV stores hue as `0..179` (half-degrees of the 360 degree wheel, to fit `uint8`). Red sits at **both ends of the wheel**: hues near 0 and hues near 179 are both red. That is why the default is `H min = 165`, `H max = 15`: a range that wraps past 179. The code splits it into `inRange(165..179)` OR `inRange(0..15)` and unions the two masks.

Saturation and Value act as quality gates: `S min` removes gray/white pixels (low saturation means "no color"), `V min` removes pixels too dark to have a meaningful hue.

## Tech stack: OpenCV

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
out = cv2.bitwise_and(img, img, mask=mask)
```

- `COLOR_BGR2HSV`: per-pixel transform, output channels are `H in 0..179`, `S in 0..255`, `V in 0..255`, all `uint8`.
- `cv2.inRange(hsv, lower, upper)`: binary mask, 255 where the pixel is inside **all three** bounds (inclusive), 0 elsewhere.
- Hue wrap-around is not built into `inRange`: when `h_lo > h_hi` the code runs two `inRange` calls and unions them with `|`.
- `cv2.bitwise_and(img, img, mask=mask)`: keeps original colors where mask is white, forces black elsewhere, so the output shows the red region in full color.
- The returned `mask_pixels` count (`cv2.countNonZero`) is a quick sanity check: 0 means the range caught nothing.

## Code

```python
def isolate_hsv(img, h_lo=165, h_hi=15, s_lo=50, s_hi=255,
                v_lo=50, v_hi=255):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if h_lo <= h_hi:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
    else:
        mask = cv2.inRange(hsv, (h_lo, s_lo, v_lo), (179, s_hi, v_hi)) \
             | cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi, s_hi, v_hi))
    return cv2.bitwise_and(img, img, mask=mask), int(cv2.countNonZero(mask))
```

## Tips & tricks

- Picking H bounds for other colors (set `h_lo <= h_hi`, no wrap): green is around 45..85, blue around 90..130, yellow around 20..35.
- Speckles or holes in the result? The mask is noisy. A small blur before `cvtColor`, or `morphologyEx` (open/close) on the mask, cleans it up.
- Shadows inside the object get lost when `V min` is too high; drop it toward 20..40 if the red region has dark areas.
- Washed-out pastels sneaking in? Raise `S min`; white and gray pixels have near-zero saturation.
- The same trick works for skin detection, traffic-light colors, or ball tracking: segment by hue range, then run `p1-count` style contours on the mask.

## Try it

- Load `rose.jpg`: with the defaults the flower stays in full color and the green/teal background goes black.
- Drag `H min` down to 120 and watch teal parts of the background creep back in, which shows how hue bounds gate the result.
- Set `S min` to 0: flat gray regions start surviving, because saturation was the gate keeping them out.
