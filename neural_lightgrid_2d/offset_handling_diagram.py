"""对角遮挡 case 的处理方式示意 (best-effort: 加权质心 + 接受残留)。

当前 build_offset_field 的处理 = 不区分能否对应, 一律取
  t = Σ w'_i c_i   (可见 probe 的加权质心)
offset = t - s 把采样点推向可见侧。
单个采样点 + 标准双线性无法精确复现 w' (遮挡角权重压不到 0),
但能把漏光显著减小 (0.25 → 0.11), 残留是该方案的固有部分。

输出: offset_handling_diagram.png
"""
import os
import numpy as np
import demo as base  # noqa: F401
from demo import L
import matplotlib
import matplotlib.pyplot as plt


def bilinear_w(tx, ty):
    return np.array([(1 - tx) * (1 - ty), tx * (1 - ty),
                     (1 - tx) * ty, tx * ty])


def main() -> None:
    c = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    keys = ["c00", "c10", "c01", "c11"]
    s = np.array([0.5, 0.5])
    w_s = bilinear_w(*s)                     # 不偏移: 全 0.25
    vis = np.array([0, 1, 1, 1], dtype=float)  # 只挡 c00
    wp = (w_s * vis) / (w_s * vis).sum()     # 想要的 w' = (0, .33, .33, .33)
    target = wp @ c                          # 本方案目标点 t
    offset = target - s
    w_t = bilinear_w(*target)                # 偏移后实际权重

    fig, (axg, axb) = plt.subplots(1, 2, figsize=(13.5, 6.2))

    # ===== 左: 几何 + 偏移 =====
    axg.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.6", lw=1.0)
    axg.plot([0.18, 0.42], [0.42, 0.18], color="#00BFFF", lw=4,
             solid_capstyle="round", zorder=1)
    axg.text(0.04, 0.50, L("墙(只挡 c00)", "wall (c00 only)"),
             color="#0088cc", fontsize=10)
    for i, k in enumerate(keys):
        visible = vis[i] > 0
        col = "#2ca02c" if visible else "#d62728"
        axg.plot(c[i, 0], c[i, 1], "o", ms=16, color=col, mec="k",
                 mew=1.0, zorder=4)
        if not visible:
            axg.plot(c[i, 0], c[i, 1], "x", ms=12, color="white",
                     mew=2.5, zorder=5)
        dx = -0.13 if c[i, 0] < 0.5 else 0.13
        dy = -0.13 if c[i, 1] < 0.5 else 0.13
        axg.text(c[i, 0] + dx, c[i, 1] + dy, k, ha="center", va="center",
                 fontsize=12, fontweight="bold")
    axg.plot(s[0], s[1], "*", ms=20, color="0.7", mec="k", mew=0.8, zorder=5)
    axg.text(s[0] - 0.02, s[1] - 0.13, "s", ha="center", fontsize=11)
    axg.plot(target[0], target[1], "P", ms=18, color="#ff7f0e",
             mec="k", mew=1.0, zorder=6)
    axg.text(target[0] + 0.10, target[1] + 0.07, L("t (质心)", "t (centroid)"),
             fontsize=11, fontweight="bold", color="#cc5500")
    axg.annotate("", xy=target, xytext=s,
                 arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5),
                 zorder=7)
    # 可见角质心连线 (示意 t 是可见角的加权平均)
    for i in range(4):
        if vis[i] > 0:
            axg.plot([target[0], c[i, 0]], [target[1], c[i, 1]], ":",
                     color="#2ca02c", lw=1.0, zorder=2)
    axg.text(0.5, -0.18,
             L(f"处理: t = 可见角加权质心 = ({target[0]:.3f}, {target[1]:.3f}),  "
               f"offset = ({offset[0]:.3f}, {offset[1]:.3f})",
               f"handling: t = visible-corner centroid, offset shown"),
             ha="center", fontsize=10.5, color="#333")
    axg.set_xlim(-0.3, 1.4)
    axg.set_ylim(-0.25, 1.25)
    axg.set_aspect("equal")
    axg.axis("off")
    axg.set_title(L("处理方式: 把采样点推到可见 probe 的加权质心 t",
                    "Handling: push sample to visible-corner centroid t"),
                  fontsize=12)

    # ===== 右: c00 漏光权重在三种情况下 =====
    x = np.arange(4)
    bw = 0.27
    axb.bar(x - bw, w_s, bw, label=L("不偏移 (在 s)", "no offset (at s)"),
            color="#999999", alpha=0.9)
    axb.bar(x, w_t, bw, label=L("本方案偏移后 (在 t)", "after offset (at t)"),
            color="#ff7f0e", alpha=0.9)
    axb.bar(x + bw, wp, bw, label=L("理想 (剔除遮挡)", "ideal (culled)"),
            color="#2ca02c", alpha=0.9)
    for i in range(4):
        for xx, val, col in ((x[i] - bw, w_s[i], "0.4"),
                             (x[i], w_t[i], "#cc5500"),
                             (x[i] + bw, wp[i], "#1a7a1a")):
            axb.text(xx, val + 0.008, f"{val:.2f}", ha="center",
                     fontsize=8, color=col)
    # 高亮 c00 漏光逐步减小
    axb.annotate(
        L("c00 漏光: 0.25 → 0.11 → 0\n(本方案砍掉一半多, 但压不到 0)",
          "c00 leak: 0.25 → 0.11 → 0\n(offset halves it, can't reach 0)"),
        xy=(0, w_t[0]), xytext=(0.7, 0.40),
        arrowprops=dict(arrowstyle="-|>", color="red", lw=1.8),
        color="red", fontsize=10.5, ha="left",
    )
    axb.set_xticks(x)
    axb.set_xticklabels(keys)
    axb.set_ylim(0, 0.52)
    axb.set_ylabel(L("该角 probe 的权重", "corner weight"))
    axb.legend(loc="upper right", fontsize=10)
    axb.set_title(
        L("效果: 遮挡角 c00 权重从 0.25 砍到 0.11 (残留为固有近似误差)",
          "Effect: occluded c00 weight 0.25 → 0.11 (residual = approx error)"),
        fontsize=11,
    )
    axb.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        L("对角遮挡 case 的处理: best-effort 质心偏移 + 接受残留漏光",
          "Handling diagonal-occlusion case: best-effort centroid offset"),
        fontsize=13, y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "offset_handling_diagram.png")
    fig.savefig(out, dpi=150)
    print("已保存:", out)
    print(f"在 s 处 c00 权重 (漏光)  = {w_s[0]:.3f}")
    print(f"偏移到 t 后 c00 权重     = {w_t[0]:.3f}  (本方案处理结果)")
    print(f"理想剔除 c00 权重        = {wp[0]:.3f}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
