"""Ve mang no-ron day du (MLP) dien hinh de so sanh voi DigitCNN.

Anh 28x28 bi duoi phang thanh 784 so, di qua cac lop Linear + ReLU, ra 10 logit.
Moi cham tron la 1 neuron, moi duong noi la 1 trong so; cac lop lon chi ve
mot phan neuron (dau va cuoi) va chen dau "..." o giua.

Chay: python visualize_mlp.py
Ket qua: luu anh mlp.png + mo cua so hien thi.
"""

import matplotlib.pyplot as plt

MAX_SHOWN = 12     # so neuron toi da ve cho 1 lop (con lai thay bang "...")
GAP_X = 4.0        # khoang cach ngang giua 2 lop
GAP_Y = 1.0        # khoang cach doc giua 2 neuron
RADIUS = 0.32

# (ten, so neuron that, mau, ten ham kich hoat sau lop do)
LAYERS = [
    ("Input\n(flatten)", 784, "#9e9e9e", None),
    ("FC1", 128, "#f2a154", "ReLU"),
    ("FC2", 64, "#f2a154", "ReLU"),
    ("FC3 (10 logit)", 10, "#e86a6a", None),
]


def layer_positions(n_real, x):
    """Tra ve (danh sach toa do neuron ve, co dau '...' hay khong)."""
    shown = min(n_real, MAX_SHOWN)
    slots = shown + (1 if n_real > shown else 0)
    top = (slots - 1) * GAP_Y / 2
    ys = [top - i * GAP_Y for i in range(slots)]
    if n_real > shown:
        half = shown // 2
        dots_y = ys[half]
        ys = ys[:half] + ys[half + 1:]
        return [(x, y) for y in ys], dots_y
    return [(x, y) for y in ys], None


def main():
    fig, ax = plt.subplots(figsize=(14, 7))
    cols = []
    for i, (name, n, color, act) in enumerate(LAYERS):
        pts, dots_y = layer_positions(n, i * GAP_X)
        cols.append(pts)
        x = i * GAP_X
        top_y = max(y for _, y in pts) + 1.2
        low_y = min(y for _, y in pts) - 1.2
        for px, py in pts:
            ax.add_patch(plt.Circle((px, py), RADIUS, facecolor=color,
                                    edgecolor="black", linewidth=0.6, zorder=3))
        if dots_y is not None:
            ax.text(x, dots_y, "...", ha="center", va="center",
                    fontsize=16, rotation=90, zorder=3)
        ax.annotate(f"{name}\n{n} neuron", xy=(x, top_y - 0.7), xytext=(x, top_y + 1.2),
                    ha="center", va="bottom", fontsize=10,
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=0.8))
        if act:
            ax.annotate(act, xy=(x + 0.5, low_y + 0.7), xytext=(x + GAP_X / 2, low_y - 1.5),
                        ha="center", va="top", fontsize=10, color="#c0392b",
                        arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=0.8))

    for left, right in zip(cols, cols[1:]):
        for (x0, y0) in left:
            for (x1, y1) in right:
                ax.plot([x0 + RADIUS, x1 - RADIUS], [y0, y1],
                        color="gray", lw=0.25, alpha=0.5, zorder=1)

    ax.set_xlim(-1.5, (len(LAYERS) - 1) * GAP_X + 1.5)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.suptitle("MLP: 784 -> FC(128) -> ReLU -> FC(64) -> ReLU -> FC(10), "
                 "moi neuron noi voi moi neuron lop sau", fontsize=13)

    fig.savefig("mlp.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
    print("Da luu mlp.png")
    plt.show()


if __name__ == "__main__":
    main()
