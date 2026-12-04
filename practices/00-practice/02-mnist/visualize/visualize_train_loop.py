"""Ve train loop cua 04-train.py duoi dang mat dia hinh loss 3D.

Mat loss landscape la mot cai "thung lũng" go ghe: cao = loss lon,
thap = loss nho. Quy dao xoan oc la hanh trinh cua optimizer:
moi cham la 1 batch (optimizer.step()), moi mau la 1 epoch.
Diem dau: weights ngau nhien o "suon doi" (loss cao).
Diem cuoi: day thung lung (loss min) -> luu ra mnist_cnn.pt.

Chay: python visualize_train_loop.py
Ket qua: luu anh train_loop.png + mo cua so 3D xoay tuong tac.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d

OUT = Path(__file__).parent / "train_loop.png"

GRID = 4.5          # ban kinh vung dia hinh ve
SURF_N = 120        # do min luoi mat
DOTS_PER_EPOCH = 38 # so cham batch ve tren moi epoch (thuc te 938)
R_START = 4.1       # ban kinh diem bat dau (weights ngau nhien)
R_END = 0.35        # ban kinh diem ket thuc (gan day thung lung)
TURNS = 3.0         # tong so vong xoan cua quy dao
LIFT = 0.8          # nang quy dao len khoi mat cho noi
EPOCH_COLORS = ["#ff9f1c", "#e63946", "#2ec4b6"]  # epoch 1, 2, 3


def surface_z(x, y):
    """Mat thung lung co go: bowl thoai + gon song tat dan vao tam."""
    r = np.hypot(x, y)
    bowl = 0.16 * r**1.8 + 0.2 * np.log1p(r)
    ripple = 0.25 * np.sin(2.6 * x) * np.cos(2.6 * y) * np.exp(-r / 2.2)
    return bowl + ripple


def trajectory():
    """Quy dao xoan oc log ve tam: (n_diem, 3) toa do x, y, z."""
    n = DOTS_PER_EPOCH * 3
    theta = np.linspace(0, TURNS * 2 * np.pi, n)
    r = R_START * (R_END / R_START) ** (theta / theta[-1])
    # lac nhe ban kinh de quy dao khong qua "sach"
    r = r * (1 + 0.08 * np.sin(theta * 2.7))
    x, y = r * np.cos(theta), r * np.sin(theta)
    z = surface_z(x, y) + LIFT
    return x, y, z


def main():
    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(111, projection="3d")

    # --- mat dia hinh loss ---
    g = np.linspace(-GRID, GRID, SURF_N)
    X, Y = np.meshgrid(g, g)
    ax.plot_surface(X, Y, surface_z(X, Y), cmap="viridis", alpha=0.55,
                    linewidth=0, antialiased=True, zorder=1)

    # --- quy dao optimizer, moi epoch 1 mau ---
    x, y, z = trajectory()
    n = DOTS_PER_EPOCH
    for e in range(3):
        sl = slice(e * n, (e + 1) * n + 1)
        ax.plot(x[sl], y[sl], z[sl], color=EPOCH_COLORS[e],
                lw=3.2, alpha=0.95, zorder=3)
        ax.scatter(x[sl][:-1], y[sl][:-1], z[sl][:-1], s=40,
                   color=EPOCH_COLORS[e], edgecolors="white",
                   linewidths=0.6, depthshade=False, zorder=4,
                   label=f"epoch {e + 1}")

    # --- diem dau va diem cuoi ---
    ax.scatter([x[0]], [y[0]], [z[0]], s=120, marker="o",
               color="white", edgecolors="#333", linewidths=1.4,
               depthshade=False, zorder=5)

    ax.scatter([x[-1]], [y[-1]], [z[-1]], s=220, marker="*",
               color="#ffd54d", edgecolors="#333", linewidths=0.9,
               depthshade=False, zorder=5)

    ax.legend(loc="upper left", fontsize=10, framealpha=0.9,
              title="1 cham = 1 batch", title_fontsize=9)

    ax.set_xlim(-GRID, GRID)
    ax.set_ylim(-GRID, GRID)
    ax.set_zlim(0, surface_z(GRID, GRID) * 1.05)
    ax.set_box_aspect((1, 1, 0.55))
    ax.view_init(elev=24, azim=-62)
    ax.set_axis_off()

    # nhan 2D: chieu diem neo 3D xuong mat phang hinh roi offset ra ngoai
    fig.canvas.draw()
    proj = ax.get_proj()
    for p, text, dx, dy in [
        ((x[0], y[0], z[0]), "weights ngau nhien", 60, 30),
        ((x[-1], y[-1], z[-1]), "mnist_cnn.pt", 10, -70),
    ]:
        x2, y2, _ = proj3d.proj_transform(*p, proj)
        ax.annotate(text, xy=(x2, y2), xycoords="data",
                    xytext=(dx, dy), textcoords="offset points",
                    ha="center", fontsize=10, color="#222",
                    arrowprops=dict(arrowstyle="-", color="#666", lw=0.8))
    fig.suptitle("Train loop: moi cham la 1 batch, moi mau la 1 epoch,\n"
                 "loss giam dan tu suon doi xuong day thung lung",
                 fontsize=13, y=0.95)

    fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.25)
    print(f"Da luu {OUT.name}")
    plt.show()


if __name__ == "__main__":
    main()
