# Spec: Isolate red (`p1-red`)

Demo reference: what each slider does, its safe range, and recommended starting points. Theory and pipeline explanation live in the English / Vietnamese tabs.

## I/O contract

- **Input**: any image `cv2.imdecode` can read, decoded as BGR `uint8`.
- **Output**: BGR PNG where only in-range pixels keep their color (rest is black), plus `data.mask_pixels` (`output="image+data"`): the number of white pixels in the mask.
- **Result tab**: `auto`. The Compare slider is the best way to see which regions survived.

## Parameters

| Param | Label | Type | Range | Default | Location |
| ----- | ----- | ---- | ----- | ------- | -------- |
| `h_lo` | H min | int | 0 - 179 | 165 | main |
| `h_hi` | H max (wraps past 179) | int | 0 - 179 | 15 | main |
| `s_lo` | S min | int | 0 - 255 | 50 | main |
| `s_hi` | S max | int | 0 - 255 | 255 | main |
| `v_lo` | V min | int | 0 - 255 | 50 | main |
| `v_hi` | V max | int | 0 - 255 | 255 | main |

## How to tune

- **`h_lo` / `h_hi`**: the hue band. When `h_lo <= h_hi` a single `inRange` runs; when `h_lo > h_hi` the band wraps through 0 (two `inRange` calls unioned). The default `165 -> 15` is the classic red band.
- **`s_lo`**: the "is it really colored" gate. `0` lets grays and whites through; `50+` requires visible color; `120+` only keeps vivid pixels.
- **`v_lo`**: the "too dark to judge" gate. Low values keep shadowed parts of the object; high values drop them.
- **`s_hi` / `v_hi`**: almost always left at 255. Lower `v_hi` only if you want to exclude highlights.

## Recommended presets

| Scenario | h_lo | h_hi | s_lo | v_lo |
| -------- | ---- | ---- | ---- | ---- |
| Red (default, wraps) | 165 | 15 | 50 | 50 |
| Green | 45 | 85 | 50 | 50 |
| Blue | 90 | 130 | 50 | 50 |
| Vivid colors only | as needed | as needed | 120 | 50 |
| Keep dark shadowed regions | as needed | as needed | 50 | 20 |

## Symptoms -> fixes

- **Output is all black (`mask_pixels` = 0)**: the H band misses the object's hue; widen `h_lo`/`h_hi` first, then lower `s_lo`/`v_lo`.
- **Gray/white background leaks through**: raise `s_lo`; unsaturated pixels need a saturation gate.
- **Object survives but with holes**: `v_lo` too high (shadows removed) or noisy mask; lower `v_lo`, or blur the image first.
- **Wrong color family shows up**: shift both H bounds together; for non-red colors use `h_lo < h_hi` (no wrap).
