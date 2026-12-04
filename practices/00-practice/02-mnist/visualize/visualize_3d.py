"""Ve kien truc DigitCNN duoi dang so do 3D.

Moi lop conv/pool duoc ve thanh mot chong mat phang (1 mat phang = 1 feature map),
ReLU duoc ve thanh man loc mo dung ngay sau lop conv/fc tuong ung,
lop Linear duoc ve thanh mot cot diem (1 diem = 1 neuron).

Chay: python 04-visualize_3d.py
Ket qua: luu anh cnn_3d.png + mo cua so 3D xoay tuong tac.
"""

import itertools

import numpy as np
from matplotlib.transforms import Bbox
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

SCALE = 0.4        # he so doi tu kich thuoc feature map sang don vi ve
GAP_CH = 0.25      # khoang cach giua 2 feature map lien tiep trong 1 lop
GAP_LAYER = 12.0   # khoang trong giua 2 lop
RELU_GAP = 2.5     # khoang cach tu lop truoc toi man loc ReLU
MAX_PLANES = 32    # so mat phang toi da ve cho 1 lop (lop 64 kenh chi ve 32)
FC_HEIGHT = 12.0   # chieu cao cot neuron cua lop Linear
RELU_COLOR = "#e74c3c"

# (ten, so kenh, kich thuoc khong gian, mau, co_relu) - khop voi DigitCNN.features
CONV_LAYERS = [
    ("Input",     1, 28, "#9e9e9e", False),
    ("Conv1 3x3", 32, 26, "#4f9cf9", True),
    ("Pool1 2x2", 32, 13, "#5cc98e", False),
    ("Conv2 3x3", 64, 11, "#4f9cf9", True),
    ("Pool2 2x2", 64,  5, "#5cc98e", False),
]

# (ten, so neuron, mau, co_relu) - khop voi DigitCNN.classifier
FC_LAYERS = [
    ("FC1",            128, "#f2a154", True),
    ("FC2 (10 logit)",  10, "#e86a6a", False),
]


def draw_conv_layer(ax, x0, channels, size, color):
    """Ve chong feature map va tra ve (x_cuoi, goc_trai, goc_phai)."""
    depth = channels * GAP_CH
    n = min(channels, MAX_PLANES)
    xs = x0 + np.linspace(0, depth, n)
    half = size * SCALE / 2
    polys = [
        [(x, -half, -half), (x, half, -half),
         (x, half, half), (x, -half, half)]
        for x in xs
    ]
    ax.add_collection3d(Poly3DCollection(
        polys, facecolors=color, edgecolors="black",
        linewidths=0.3, alpha=0.85,
    ))
    left = [(x0, -half, -half), (x0, half, -half),
            (x0, half, half), (x0, -half, half)]
    right = [(x0 + depth, y, z) for (_, y, z) in left]
    return x0 + depth, left, right


def draw_fc_layer(ax, x, neurons, color):
    """Ve cot neuron va tra ve (x, goc_trai, goc_phai)."""
    n = min(neurons, 32)
    zs = np.linspace(-FC_HEIGHT / 2, FC_HEIGHT / 2, n)
    ax.scatter([x] * n, [0] * n, zs, s=18, color=color,
               edgecolors="black", linewidths=0.3, depthshade=False)
    top, bot = (x, 0, FC_HEIGHT / 2), (x, 0, -FC_HEIGHT / 2)
    return x, [bot, top], [bot, top]


def draw_relu(ax, x, half_y, half_z):
    """Ve man loc ReLU: 1 mat phang mo dung ngay sau lop conv/fc."""
    quad = [[(x, -half_y, -half_z), (x, half_y, -half_z),
             (x, half_y, half_z), (x, -half_y, half_z)]]
    ax.add_collection3d(Poly3DCollection(
        quad, facecolors=RELU_COLOR, edgecolors=RELU_COLOR,
        linewidths=0.8, alpha=0.18,
    ))


def connect(ax, pts_from, pts_to):
    """Noi goc output cua lop truoc toi goc input cua lop sau."""
    if len(pts_from) == len(pts_to):
        pairs = zip(pts_from, pts_to)
    else:
        pairs = itertools.product(pts_from, pts_to)
    for p, q in pairs:
        ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]],
                color="gray", lw=0.5, alpha=0.6)


def put_label(labels, idx, x, half, text, fontsize=9, far=1.0):
    """Luu nhan (diem neo 3D, huong tren/duoi) de ve sau bang mui ten."""
    sign = 1 if idx % 2 == 0 else -1
    labels.append(((x, 0, sign * half), sign, text, fontsize, far))


def draw_labels(fig, ax, labels):
    """Chieu diem neo 3D xuong 2D, dat chu o xa va noi bang mui ten."""
    fig.canvas.draw()
    proj = ax.get_proj()
    for (x, y, z), sign, text, fontsize, far in labels:
        x2, y2, _ = proj3d.proj_transform(x, y, z, proj)
        ax.annotate(
            text, xy=(x2, y2), xycoords="data",
            xytext=(0, sign * 70 * far), textcoords="offset points",
            ha="center", va="bottom" if sign > 0 else "top",
            fontsize=fontsize,
            arrowprops=dict(arrowstyle="-|>", color="#444", lw=0.8,
                            shrinkA=2, shrinkB=1),
        )


def main():
    fig = plt.figure(figsize=(14, 14))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0, 0, 1, 1])
    labels = []

    x = 0.0
    prev_right = None
    label_idx = 0
    for name, channels, size, color, has_relu in CONV_LAYERS:
        half = size * SCALE / 2
        x_end, left, right = draw_conv_layer(ax, x, channels, size, color)
        if prev_right:
            connect(ax, prev_right, left)
        put_label(labels, label_idx, (x + x_end) / 2, half,
                  f"{name}\n{channels}x{size}x{size}")
        label_idx += 1
        prev_right = right
        x = x_end
        if has_relu:
            xr = x + RELU_GAP
            draw_relu(ax, xr, half, half)
            rpts = [(xr, -half, -half), (xr, half, -half),
                    (xr, half, half), (xr, -half, half)]
            connect(ax, prev_right, rpts)
            # nhan ReLU dat o phia nguoc voi nhan cua lop cha, khong tang idx;
            # lui nhe ve phia lop cha de tranh cham nhan lop tiep theo
            put_label(labels, label_idx, xr, half, "ReLU", far=0.6)
            prev_right = rpts
            x = xr
        x += GAP_LAYER

    for name, neurons, color, has_relu in FC_LAYERS:
        x_end, left, right = draw_fc_layer(ax, x, neurons, color)
        connect(ax, prev_right, left)
        put_label(labels, label_idx, x, FC_HEIGHT / 2, f"{name}\n{neurons}")
        label_idx += 1
        prev_right = right
        if has_relu:
            xr = x_end + RELU_GAP
            draw_relu(ax, xr, 2.0, FC_HEIGHT / 2)
            rpts = [(xr, 0, -FC_HEIGHT / 2), (xr, 0, FC_HEIGHT / 2)]
            connect(ax, prev_right, rpts)
            put_label(labels, label_idx, xr, FC_HEIGHT / 2, "ReLU", far=0.6)
            prev_right = rpts
            x_end = xr
        x = x_end + GAP_LAYER

    ax.set_xlim(-6, x - GAP_LAYER + 6)
    ax.set_ylim(-6, 6)
    ax.set_zlim(-FC_HEIGHT / 2 - 1, FC_HEIGHT / 2 + 1)
    ax.set_box_aspect((8, 1, 1.4), zoom=1.0)
    ax.view_init(elev=12, azim=-80)
    ax.set_axis_off()
    fig.suptitle("DigitCNN: 1x28x28 -> Conv -> ReLU -> Pool -> Conv -> ReLU -> Pool -> FC -> ReLU -> FC(10)",
                 fontsize=14, y=0.7)

    draw_labels(fig, ax, labels)
    fig.savefig("cnn_3d.png", dpi=150, bbox_inches=Bbox([[-0.3, 4.0], [14.9, 10.3]]))
    print("Da luu cnn_3d.png")
    plt.show()


if __name__ == "__main__":
    main()
