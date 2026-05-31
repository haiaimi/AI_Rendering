"""生成"最终权重 → 目标坐标 → 偏移"的算法示意图 (具体数值例子)。
输出: offset_diagram.png
"""
import os
import numpy as np
import demo as base  # noqa: F401  (import 时完成 backend / 中文字体初始化)
from demo import L
import matplotlib
import matplotlib.pyplot as plt


def main() -> None:
    # 单位 cell, 4 个角 probe
    c = {
        "00": np.array([0.0, 0.0]),
        "10": np.array([1.0, 0.0]),
        "01": np.array([0.0, 1.0]),
        "11": np.array([1.0, 1.0]),
    }
    s = np.array([0.7, 0.5])           # 细分点
    tx, ty = s[0], s[1]
    w = {
        "00": (1 - tx) * (1 - ty),
        "10": tx * (1 - ty),
        "01": (1 - tx) * ty,
        "11": tx * ty,
    }
    # 墙在 x=0.5, 挡住 s 到左列 (c00, c01) 的视线 → 左列不可见
    occluded = {"00", "01"}
    wv = {k: (0.0 if k in occluded else w[k]) for k in w}
    ssum = sum(wv.values())
    wn = {k: wv[k] / ssum for k in wv}

    s_check = sum(w[k] * c[k] for k in c)           # = s
    target = sum(wn[k] * c[k] for k in c)           # 目标坐标 t
    offset = target - s

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))

    wall_x = 0.5
    wall_y = (0.0, 1.0)

    def draw_base(ax, title):
        # cell 边框
        ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.6", lw=1.0)
        # 墙
        ax.plot([wall_x, wall_x], wall_y, color="#00BFFF", lw=4, alpha=0.9,
                solid_capstyle="round", zorder=1)
        ax.text(wall_x, 1.04, L("墙", "wall"), color="#0088cc",
                ha="center", fontsize=11)
        ax.set_xlim(-0.25, 1.45)
        ax.set_ylim(-0.25, 1.25)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=13)
        ax.axis("off")

    def draw_corner(ax, key, vis):
        p = c[key]
        col = "#2ca02c" if vis else "#d62728"
        ax.plot(p[0], p[1], "o", ms=16, color=col, mec="k", mew=1.0, zorder=4)
        lbl = f"c{key}"
        dx = -0.16 if p[0] < 0.5 else 0.16
        dy = -0.16 if p[1] < 0.5 else 0.16
        ax.text(p[0] + dx, p[1] + dy, lbl, ha="center", va="center",
                fontsize=12, fontweight="bold")
        if not vis:
            ax.plot(p[0], p[1], "x", ms=12, color="white", mew=2.5, zorder=5)

    # ===== 左图: 原始双线性权重 (所有 4 角参与), 加权位置 = s =====
    ax = axes[0]
    draw_base(ax, L("① 原始双线性权重  →  加权位置 = 细分点 s",
                    "(1) raw bilinear weights → weighted pos = s"))
    for k in c:
        draw_corner(ax, k, vis=True)
        # 权重连线
        ax.plot([s[0], c[k][0]], [s[1], c[k][1]], "--",
                color="0.5", lw=1.0, zorder=2)
        mid = (s + c[k]) / 2
        ax.text(mid[0], mid[1] + 0.05, f"w={w[k]:.2f}", color="0.35",
                fontsize=9, ha="center")
    ax.plot(s[0], s[1], "*", ms=22, color="gold", mec="k", mew=1.0, zorder=6)
    ax.text(s[0], s[1] - 0.16, L("s 细分点", "s (subdiv pt)"),
            ha="center", fontsize=11, fontweight="bold")
    ax.text(0.5, -0.2,
            L("Σ w_i·c_i = (0.70, 0.50) = s   (恒等式)",
              "Σ w_i·c_i = (0.70, 0.50) = s  (identity)"),
            ha="center", fontsize=11, color="#333")

    # ===== 右图: 剔除遮挡 + 归一化 → 目标 t + 偏移 =====
    ax = axes[1]
    draw_base(ax, L("② 剔除遮挡 + 归一化  →  目标 t, 偏移 = t − s",
                    "(2) cull + renormalize → target t, offset = t − s"))
    for k in c:
        vis = k not in occluded
        draw_corner(ax, k, vis=vis)
        if vis:
            ax.plot([target[0], c[k][0]], [target[1], c[k][1]], "--",
                    color="#2ca02c", lw=1.2, zorder=2)
            mid = (target + c[k]) / 2
            ax.text(mid[0], mid[1] + 0.05, f"w'={wn[k]:.2f}",
                    color="#1a7a1a", fontsize=10, ha="center")
        else:
            mid = (s + c[k]) / 2
            ax.text(mid[0], mid[1] + 0.05, "w'=0", color="#d62728",
                    fontsize=10, ha="center")
    # 原细分点 s (灰)
    ax.plot(s[0], s[1], "*", ms=20, color="0.7", mec="k", mew=0.8, zorder=5)
    ax.text(s[0], s[1] - 0.16, "s", ha="center", fontsize=11)
    # 目标 t
    ax.plot(target[0], target[1], "P", ms=18, color="#ff7f0e",
            mec="k", mew=1.0, zorder=6)
    ax.text(target[0] + 0.12, target[1] + 0.10,
            L("t 目标", "t (target)"), fontsize=11, fontweight="bold",
            color="#cc5500")
    # 偏移箭头
    ax.annotate("", xy=target, xytext=s,
                arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5),
                zorder=7)
    mid = (s + target) / 2
    ax.text(mid[0], mid[1] + 0.10, L("offset", "offset"),
            color="red", fontsize=12, fontweight="bold", ha="center")
    ax.text(0.5, -0.2,
            L("t = 0.5·c10 + 0.5·c11 = (1.00, 0.50)   "
              "offset = t − s = (0.30, 0.00)",
              "t = 0.5·c10 + 0.5·c11 = (1.00, 0.50)   "
              "offset = (0.30, 0.00)"),
            ha="center", fontsize=11, color="#333")

    fig.suptitle(
        L("细分 probe 偏移: 最终权重 → 目标坐标 (例: s=(0.7,0.5), 墙挡住左列 c00/c01)",
          "Subdiv offset: final weights → target  "
          "(s=(0.7,0.5), wall blocks left column)"),
        fontsize=13, y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "offset_diagram.png")
    fig.savefig(out, dpi=150)
    print("已保存:", out)
    print(f"s={s}, target={target}, offset={offset}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
