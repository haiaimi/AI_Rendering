"""权重无法与点完全对应的 case 示意图。

当只剔除单个角 probe (对角遮挡) 时, 归一化权重 w' 违反双线性约束
  w00·w11 == w01·w10
于是 cell 内不存在任何点的双线性权重 = w'。
用 t = Σ w'_i c_i 求出的目标点, 在 t 处实际的双线性权重 != w',
被剔除的角仍会拿到非零权重 → 残留漏光。

输出: offset_mismatch_diagram.png
"""
import os
import numpy as np
import demo as base  # noqa: F401  (import 时完成 backend / 中文字体初始化)
from demo import L
import matplotlib
import matplotlib.pyplot as plt


def bilinear_w(tx, ty):
    return np.array([(1 - tx) * (1 - ty), tx * (1 - ty),
                     (1 - tx) * ty, tx * ty])


def main() -> None:
    c = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # 00,10,01,11
    keys = ["c00", "c10", "c01", "c11"]
    s = np.array([0.5, 0.5])
    w = bilinear_w(s[0], s[1])               # 全 0.25

    # 只剔除 c00 (对角遮挡)
    vis = np.array([0, 1, 1, 1], dtype=float)
    wv = w * vis
    wp = wv / wv.sum()                        # w' = (0, 1/3, 1/3, 1/3)

    target = wp @ c                           # t = Σ w'_i c_i
    w_at_t = bilinear_w(target[0], target[1])  # 在 t 处实际双线性权重

    fig, (axg, axb) = plt.subplots(1, 2, figsize=(13.5, 6.2))

    # ===== 左: 几何 =====
    axg.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.6", lw=1.0)
    # 一段斜墙, 只挡住 s→c00 的视线 (示意)
    axg.plot([0.18, 0.42], [0.42, 0.18], color="#00BFFF", lw=4,
             solid_capstyle="round", zorder=1)
    axg.text(0.18, 0.50, L("墙(只挡 c00)", "wall (blocks c00 only)"),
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
        # 目标点到可见角的连线 + w'
        if visible:
            axg.plot([target[0], c[i, 0]], [target[1], c[i, 1]], "--",
                     color="#2ca02c", lw=1.1, zorder=2)
            mid = (target + c[i]) / 2
            axg.text(mid[0], mid[1] + 0.04, f"w'={wp[i]:.2f}",
                     color="#1a7a1a", fontsize=10, ha="center")
        else:
            axg.text(0.16, 0.16, "w'=0", color="#d62728", fontsize=10)
    axg.plot(s[0], s[1], "*", ms=20, color="0.7", mec="k", mew=0.8, zorder=5)
    axg.text(s[0] - 0.02, s[1] - 0.13, "s", ha="center", fontsize=11)
    axg.plot(target[0], target[1], "P", ms=18, color="#ff7f0e",
             mec="k", mew=1.0, zorder=6)
    axg.text(target[0] + 0.10, target[1] + 0.08, L("t 目标", "t"),
             fontsize=11, fontweight="bold", color="#cc5500")
    axg.annotate("", xy=target, xytext=s,
                 arrowprops=dict(arrowstyle="-|>", color="red", lw=2.5),
                 zorder=7)
    axg.text(0.5, -0.18,
             f"w' = (0, .333, .333, .333)   "
             f"t = ({target[0]:.3f}, {target[1]:.3f})",
             ha="center", fontsize=11, color="#333")
    axg.set_xlim(-0.25, 1.4)
    axg.set_ylim(-0.25, 1.25)
    axg.set_aspect("equal")
    axg.axis("off")
    axg.set_title(L("只剔除单角 c00 → w' 违反双线性约束",
                    "Cull single corner c00 → w' breaks bilinear constraint"),
                  fontsize=12)

    # ===== 右: 想要的 w' vs 在 t 处实际双线性权重 =====
    x = np.arange(4)
    bw = 0.38
    axb.bar(x - bw / 2, wp, bw, label=L("想要的 w' (剔除后归一化)",
                                        "desired w' (culled+norm)"),
            color="#2ca02c", alpha=0.85)
    axb.bar(x + bw / 2, w_at_t, bw,
            label=L("在 t 处实际双线性权重", "actual bilinear w at t"),
            color="#ff7f0e", alpha=0.85)
    for i in range(4):
        axb.text(x[i] - bw / 2, wp[i] + 0.01, f"{wp[i]:.2f}",
                 ha="center", fontsize=9, color="#1a7a1a")
        axb.text(x[i] + bw / 2, w_at_t[i] + 0.01, f"{w_at_t[i]:.2f}",
                 ha="center", fontsize=9, color="#cc5500")
    # 高亮 c00 残留
    axb.annotate(
        L("c00 本应为 0,\n实际仍有 0.11 → 残留漏光",
          "c00 wanted 0,\nstill 0.11 → residual leak"),
        xy=(0 + bw / 2, w_at_t[0]), xytext=(1.1, 0.42),
        arrowprops=dict(arrowstyle="-|>", color="red", lw=1.8),
        color="red", fontsize=11, ha="left",
    )
    axb.set_xticks(x)
    axb.set_xticklabels(keys)
    axb.set_ylim(0, 0.55)
    axb.set_ylabel(L("权重", "weight"))
    axb.legend(loc="upper left", fontsize=10)
    axb.set_title(
        L("约束: w00·w11 = w01·w10  |  w': 0×.33=0 ≠ .33×.33=.11  → 无对应点",
          "constraint w00·w11=w01·w10  |  w': 0 != 0.11 → no such point"),
        fontsize=11,
    )
    axb.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        L("权重与点对不上的 case: 对角遮挡 (s=(0.5,0.5), 只挡 c00)",
          "Case where weights have no matching point: diagonal occlusion"),
        fontsize=13, y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "offset_mismatch_diagram.png")
    fig.savefig(out, dpi=150)
    print("已保存:", out)
    print(f"w'      = {wp}")
    print(f"t       = {target}")
    print(f"w_at_t  = {w_at_t}  (c00 残留 = {w_at_t[0]:.3f})")
    print(f"约束检查: w'00·w'11 = {wp[0]*wp[3]:.3f}, "
          f"w'01·w'10 = {wp[2]*wp[1]:.3f}  (不相等 → 无对应点)")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
