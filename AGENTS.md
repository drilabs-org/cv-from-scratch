# Agent instructions

## No unsolicited promotion or contribution claims

- Never add advertising, marketing copy, self-promotion, agent/tool endorsements, promotional badges or links, or calls to action to project source, documentation, UI, examples, or metadata unless the user explicitly requests it.
- Never add a `Contribute` or `Contributing` section, contribution invitation, or contributor listing to source files or documentation unless the user explicitly requests it.
- Never add agent/Copilot attribution or co-author credit, including `Co-authored-by` trailers, to source files or commit metadata unless the user explicitly requests it.
- These rules apply to all agents and all files in this repository. Do not treat existing content or templates as permission to add more. If a requested change appears to require any of the above, ask the user before adding it.

## Matplotlib style

Khi viết code vẽ biểu đồ matplotlib, tuân thủ style sau để các hình trong repo thống nhất:

### Setup font (đầu file)

```python
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
```

### Layout figure

- Dùng OO interface `fig, ax = plt.subplots(...)`.
- Nhiều panel: `plt.subplots(1, N, figsize=(~12.4, ~5.4), dpi=150, gridspec_kw={"width_ratios": [...]})`, panel chính rộng hơn (vd 1.2:1).
- Nền bề mặt loss/contour: `contour` với `cmap="Greys"`, `alpha=0.55`, `linewidths=0.9` + `contourf` với `cmap="Blues_r"`, `alpha=0.14`; levels dùng `np.geomspace`.
- Kết thúc theo thứ tự: `plt.tight_layout()` -> `plt.savefig("ten_file.png", dpi=150)` -> `plt.show()`.

### Bảng màu hex (giữ đúng vai trò)

- Đỏ (đường dao động/yếu): `#d9534f`; đỏ đậm (bị ghìm/cảnh báo): `#c9302c`
- Cam (phương pháp trung gian): `#f0ad4e`
- Xanh dương (đường chính/tốt nhất): `#1f78b4`
- Xanh lá (điểm đến/kết quả tốt): `#2ca02c`
- Đen nhạt (mốc khởi đầu): `#222`

### Đường, marker, điểm mốc

- Phân vai trò bằng linestyle: `"o--"` cho yếu/dao động, `"s-."` cho trung gian, `"o-"` cho đường chính.
- `markersize` 3-3.5; `linewidth` 1.4-1.5 cho đường phụ, 2.2 cho đường chính; `alpha` 0.85-0.9.
- Mốc quan trọng: `ax.scatter` `s=65` cho điểm thường, `marker="*", s=150` cho điểm đặc biệt, `zorder=6-7`; kèm `ax.text` nhãn `fontsize=8.5`, `fontweight="bold"`, màu trùng mốc.

### Chữ và chú thích

- Title: tiếng Việt, `fontsize=10.8`, `fontweight="bold"`, `pad=10`.
- Nhãn trục: tiếng Việt, `fontsize=9.5`, `fontweight="bold"`; kèm ký hiệu toán (θ_1, v̂_t, ε, α).
- Legend: `fontsize=8.0`, `frameon=True`; format "Tên (tham số) <gạch ngang dài \u2014> chú thích vai trò".
- Annotate: `fontsize=8.2`, `fontweight="bold"`, màu trùng series; `arrowprops=dict(arrowstyle="->", color=<màu series>, lw=1.2)`; `xytext` đặt lệch để không đè lên đường.

### Grid và giới hạn trục

- Contour/nền: `ax.grid(True, linestyle=":", alpha=0.4)`; line chart: `linestyle="--"`, `alpha=0.45`.
- Luôn `set_xlim`/`set_ylim` tường minh, chừa lề ~18-20% phía giá trị lớn (vd ylim trên = `max * 1.18`).
