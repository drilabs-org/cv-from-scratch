"""Ve cac hinh minh hoa cho docs/02-mnist-chu-so-viet-tay/06-optimizer-deep-dive.md.

4 hinh:
  gradient_direction.png  - gradient tren parabola 1D: dau cua grad chi huong di
  learning_rate_steps.png - lr qua nho / vua / qua lon tren L(w) = w^2
  sgd_momentum_ravine.png - SGD zigzag vs SGD+momentum tren thung lung det
  sgd_vs_adam.png         - so sanh quy dao va loss cua SGD, momentum, Adam

Chay: python visualize_optimizer.py
Ket qua: luu 4 PNG vao docs/02-mnist-chu-so-viet-tay/img/
Style: theo muc "Matplotlib style" trong AGENTS.md goc repo.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[4] / "docs/02-mnist-chu-so-viet-tay/img"

RED = "#d9534f"    # duong dao dong / yeu
DRED = "#c9302c"   # bi ghim / canh bao
ORG = "#f0ad4e"    # phuong phap trung gian
BLU = "#1f78b4"    # duong chinh / tot nhat
GRN = "#2ca02c"    # diem den / ket qua tot
DOT = "#222"       # moc khoi dau


def style_ax(ax, title, xlabel, ylabel, grid="--"):
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle=grid, alpha=0.4 if grid == ":" else 0.45)


def label_point(ax, x, y, text, color=DOT, dx=10, dy=14):
    ax.text(x, y, text, fontsize=8.5, fontweight="bold", color=color,
            ha="left", va="bottom")
    ax.annotate("", xy=(x, y), xytext=(x, y))  # giu toa do cho nhat quan


# ------------------------------------------------------------
# Fig 1: gradient_direction.png
# ------------------------------------------------------------
def fig_gradient_direction():
    w = np.linspace(-5.2, 5.2, 400)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.4), dpi=150,
        gridspec_kw={"width_ratios": [1.2, 1]})

    # Panel trai: y nghia dau cua gradient tren L(w) = w^2
    ax1.plot(w, w**2, "-", color=BLU, lw=2.2, alpha=0.9, label=r"$L(w) = w^2$")
    for w0, move, note in [(-3.0, +1, r"$w=-3$, $g=-6$ → tăng $w$"),
                           (2.5, -1, r"$w=2.5$, $g=+5$ → giảm $w$")]:
        g = 2 * w0
        t = np.linspace(w0 - 1.1, w0 + 1.1, 10)
        ax1.plot(t, w0**2 + g * (t - w0), "--", color=ORG, lw=1.4, alpha=0.9)
        ax1.scatter([w0], [w0**2], s=65, color=DOT, zorder=7)
        ax1.annotate("", xy=(w0 + 1.5 * move, (w0 + 1.5 * move) ** 2),
                     xytext=(w0, w0**2),
                     arrowprops=dict(arrowstyle="->", color=ORG, lw=1.2))
        ax1.annotate(note, (w0, w0**2), textcoords="offset points",
                   xytext=(12 if move > 0 else -95, 22),
                   fontsize=8.2, fontweight="bold", color=ORG)
    ax1.scatter([0], [0], marker="*", s=150, color=GRN, edgecolor="k",
                zorder=7)
    ax1.text(0.2, 0.9, "Đáy L = 0", fontsize=8.5, fontweight="bold",
             color=GRN)
    style_ax(ax1,
             "Gradient = độ dốc tiếp tuyến; đi ngược dấu grad là đi xuống",
             "$w$", "$L(w)$")
    ax1.set_xlim(-5.5, 5.5)
    ax1.set_ylim(-2, 32)
    ax1.legend(fontsize=8.0, frameon=True, loc="upper left")

    # Panel phai: chuoi buoc cap nhat hoi tu ve day
    eta, w_t, steps = 0.15, 4.5, []
    for _ in range(13):
        steps.append(w_t)
        w_t = w_t - eta * 2 * w_t
    steps = np.array(steps)
    ax2.plot(w, w**2, "-", color="#888888", lw=1.5, alpha=0.6)
    ax2.plot(steps, steps**2, "o-", color=BLU, lw=2.2, markersize=3.5,
             alpha=0.9,
             label=r"$w_{t+1} = w_t - \eta\cdot 2w_t$ ($\eta = 0.15$) — mỗi chấm một step")
    ax2.scatter([steps[0]], [steps[0]**2], s=65, color=DOT, zorder=7)
    ax2.text(steps[0] - 0.1, steps[0]**2 + 1.6, "Khởi đầu", fontsize=8.5,
             fontweight="bold", color=DOT, ha="right")
    ax2.scatter([0], [0], marker="*", s=150, color=GRN, edgecolor="k",
                zorder=7)
    ax2.text(0.2, 0.9, "Đáy", fontsize=8.5, fontweight="bold", color=GRN)
    for i in (1, 2, 3):
        ax2.annotate(f"$w_{i}$", (steps[i], steps[i]**2),
                     textcoords="offset points", xytext=(-2, 13),
                     fontsize=8.2, fontweight="bold", color=BLU)
    style_ax(ax2, "Mỗi step = một chấm xanh: nhích dần về đáy", "$w$",
             "$L(w)$")
    ax2.set_xlim(-5.5, 5.5)
    ax2.set_ylim(-2, 32)
    ax2.legend(fontsize=8.0, frameon=True)

    plt.tight_layout()
    fig.savefig(OUT / "gradient_direction.png", dpi=150,
                bbox_inches="tight", pad_inches=0.2)
    plt.show()
    plt.close(fig)


# ------------------------------------------------------------
# Fig 2: learning_rate_steps.png
# ------------------------------------------------------------
def sgd_1d(w0, eta, n):
    ws = [w0]
    for _ in range(n):
        ws.append(ws[-1] - eta * 2 * ws[-1])
    return np.array(ws)


def fig_learning_rate_steps():
    w = np.linspace(-6.5, 6.5, 400)
    cases = [
        (0.05, ORG, "s-.", r"$\eta = 0.05$ — quá nhỏ: bò chậm"),
        (0.45, BLU, "o-", r"$\eta = 0.45$ — vừa: 2-3 bước về gần đáy"),
        (1.05, DRED, "o--", r"$\eta = 1.05$ — quá lớn: nhảy qua lại, bùng nổ"),
    ]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.4), dpi=150,
        gridspec_kw={"width_ratios": [1.2, 1]})

    ax1.plot(w, w**2, "-", color="#888888", lw=1.5, alpha=0.6,
             label=r"$L(w) = w^2$")
    for eta, color, ls, label in cases:
        ws = sgd_1d(5.0, eta, 8)
        ws_clip = ws[np.abs(ws) <= 6.5]
        ax1.plot(ws_clip, ws_clip**2, ls, color=color,
                 lw=2.2 if eta == 0.45 else 1.5,
                 markersize=3.5 if ls == "o-" else 3,
                 alpha=0.9, label=label)
    ax1.scatter([5.0], [25.0], s=65, color=DOT, zorder=7)
    ax1.text(5.05, 26.5, "Khởi đầu", fontsize=8.5, fontweight="bold",
             color=DOT)
    ax1.scatter([0], [0], marker="*", s=150, color=GRN, edgecolor="k",
                zorder=7)
    style_ax(ax1, "Quỹ đạo 8 bước đầu trên mặt loss", "$w$", "$L(w)$")
    ax1.set_xlim(-6.8, 6.8)
    ax1.set_ylim(-2, 46)
    ax1.legend(fontsize=8.0, frameon=True, loc="upper center")

    for eta, color, ls, label in cases:
        ws = sgd_1d(5.0, eta, 14)
        ax2.plot(ws**2, ls, color=color,
                 lw=2.2 if eta == 0.45 else 1.5,
                 markersize=3.5 if ls == "o-" else 3,
                 alpha=0.9, label=label)
    style_ax(ax2, "Loss theo từng bước cập nhật", "step $t$",
             "$L(w_t)$ (thang log)")
    ax2.set_yscale("log")
    ax2.set_xlim(-0.5, 14.5)
    ax2.set_ylim(1e-29, 1e5)
    ax2.grid(True, linestyle="--", alpha=0.45, which="both")
    ax2.legend(fontsize=8.0, frameon=True)

    plt.tight_layout()
    fig.savefig(OUT / "learning_rate_steps.png", dpi=150,
                bbox_inches="tight", pad_inches=0.2)
    plt.show()
    plt.close(fig)


# ------------------------------------------------------------
# Fig 3 & 4: thung lung det L(a, b) = a^2 + 100 b^2
# ------------------------------------------------------------
def ravine_grad(p):
    return np.array([2 * p[0], 200 * p[1]])


def ravine_loss(path):
    return path[:, 0] ** 2 + 100 * path[:, 1] ** 2


def run_sgd(p0, lr, n):
    p, path = p0.copy(), [p0.copy()]
    for _ in range(n):
        p = p - lr * ravine_grad(p)
        path.append(p.copy())
    return np.array(path)


def run_momentum(p0, lr, beta, n):
    p, v, path = p0.copy(), np.zeros(2), [p0.copy()]
    for _ in range(n):
        v = beta * v + ravine_grad(p)
        p = p - lr * v
        path.append(p.copy())
    return np.array(path)


def run_adam(p0, lr, n, b1=0.9, b2=0.999, eps=1e-8):
    p, m, v, path = p0.copy(), np.zeros(2), np.zeros(2), [p0.copy()]
    for t in range(1, n + 1):
        g = ravine_grad(p)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        p = p - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
        path.append(p.copy())
    return np.array(path)


def ravine_contour(ax):
    a = np.linspace(-4.8, 4.8, 300)
    b = np.linspace(-1.2, 1.2, 200)
    A, B = np.meshgrid(a, b)
    Z = A**2 + 100 * B**2
    levels = np.geomspace(0.05, 160, 14)
    ax.contourf(A, B, Z, levels=levels, cmap="Blues_r", alpha=0.14)
    ax.contour(A, B, Z, levels=levels, cmap="Greys", alpha=0.55,
               linewidths=0.9)


def mark_ends(ax, p0):
    ax.scatter([0], [0], marker="*", s=150, color=GRN, edgecolor="k",
               zorder=7)
    ax.annotate("Điểm tối ưu (0, 0)", xy=(0.02, -0.03), xytext=(-2.4, -0.62),
                fontsize=8.2, fontweight="bold", color=GRN,
                arrowprops=dict(arrowstyle="->", color=GRN, lw=1.2))
    ax.scatter([p0[0]], [p0[1]], s=65, color=DOT, zorder=7)
    ax.text(p0[0] - 0.15, p0[1] + 0.12, "Khởi đầu", fontsize=8.5,
            fontweight="bold", color=DOT, ha="right")


def fig_sgd_momentum_ravine():
    p0 = np.array([4.2, 0.9])
    n = 80
    sgd = run_sgd(p0, lr=0.0099, n=n)
    mom = run_momentum(p0, lr=0.01, beta=0.9, n=n)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.4), dpi=150,
                                   sharey=True)
    for ax, path, color, ls, title, label in [
        (ax1, sgd, RED, "o--",
         "SGD thuần: zigzag dọc mạnh, bò chậm theo ngang",
         "SGD (lr = 0.0099) — zigzag trục dốc"),
        (ax2, mom, ORG, "s-.",
         "SGD + momentum: nhiễu nhỏ hơn, tăng tốc theo ngang",
         r"SGD + momentum ($\beta = 0.9$, lr = 0.01) — quán tính hút nhiễu"),
    ]:
        ravine_contour(ax)
        ax.plot(path[:, 0], path[:, 1], ls, color=color, lw=1.5,
                markersize=3, alpha=0.9, label=label)
        mark_ends(ax, p0)
        style_ax(ax, title, "$w_1$ (hướng thoải)", "", grid=":")
        ax.set_xlim(-5.3, 5.3)
        ax.set_ylim(-1.3, 1.3)
        ax.legend(fontsize=8.0, frameon=True, loc="upper left")
    ax1.set_ylabel("$w_2$ (hướng dốc)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(OUT / "sgd_momentum_ravine.png", dpi=150,
                bbox_inches="tight", pad_inches=0.2)
    plt.show()
    plt.close(fig)


def fig_sgd_vs_adam():
    p0 = np.array([4.2, 0.9])
    n = 80
    sgd = run_sgd(p0, lr=0.0099, n=n)
    mom = run_momentum(p0, lr=0.01, beta=0.9, n=n)
    adam = run_adam(p0, lr=0.2, n=n)
    series = [
        (sgd, RED, "o--", 1.5, 3, "SGD (lr = 0.0099) — bị kẹp lr bởi trục dốc"),
        (mom, ORG, "s-.", 1.5, 3, r"SGD + momentum ($\beta = 0.9$, lr = 0.01) — trung gian"),
        (adam, BLU, "o-", 2.2, 3.5, "Adam (lr = 0.2) — lr riêng từng tham số"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.4), dpi=150,
        gridspec_kw={"width_ratios": [1.2, 1]})

    ravine_contour(ax1)
    for path, color, ls, lw, ms, label in series:
        ax1.plot(path[:, 0], path[:, 1], ls, color=color, lw=lw,
                 markersize=ms, alpha=0.9, label=label)
    mark_ends(ax1, p0)
    style_ax(ax1, "Ba optimizer trên cùng một thung lũng dẹt",
             "$w_1$ (hướng thoải)", "$w_2$ (hướng dốc)", grid=":")
    ax1.set_xlim(-5.3, 5.3)
    ax1.set_ylim(-1.3, 1.3)
    ax1.legend(fontsize=8.0, frameon=True, loc="upper left")

    for path, color, ls, lw, ms, label in series:
        ax2.plot(ravine_loss(path), ls, color=color, lw=lw, markersize=ms,
                 alpha=0.9, label=label.split(" — ")[0])
    style_ax(ax2, "Loss theo từng bước cập nhật", "step $t$",
             "$L(w_t)$ (thang log)")
    ax2.set_yscale("log")
    ax2.set_xlim(-2, 84)
    ax2.set_ylim(1e-3, 1.2e2)
    ax2.grid(True, linestyle="--", alpha=0.45, which="both")
    ax2.legend(fontsize=8.0, frameon=True)

    plt.tight_layout()
    fig.savefig(OUT / "sgd_vs_adam.png", dpi=150,
                bbox_inches="tight", pad_inches=0.2)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_gradient_direction()
    fig_learning_rate_steps()
    fig_sgd_momentum_ravine()
    fig_sgd_vs_adam()
    for f in ["gradient_direction.png", "learning_rate_steps.png",
              "sgd_momentum_ravine.png", "sgd_vs_adam.png"]:
        print("saved", OUT / f)
