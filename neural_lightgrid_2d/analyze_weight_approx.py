"""
可视化 probe_offset_2d.py 里的权重近似:
  - 真实 renormalized 权重 wn_k(P) (3 DOF, 非线性, 墙边有阶跃)
  - 烘焙的 offset 向量场
  - runtime 双线性插值后的 offset
  - runtime 实际生效的权重 = bilinear_weight(P + offset_interp) (2 DOF)
  - 两层近似带来的残差: wn_k - w_eff_k

沿一条横穿墙的水平线 y=0.5 取切片, 4 个角 probe 权重各画一条。
再画一张 2D 误差热图, 展示 DOF mismatch 的位置。
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import demo as base
from demo import Scene2D, Wall, PointLight, L
from probe_offset_2d import (
    make_probe_grid, irradiance_batch, build_offset_field,
    sample_offset, analytic_offset, make_offset_demo_scene,
)


def renorm_weights(scene, P, probe_pos, grid_n, margin, size):
    """逐点算真实 renormalized 权重 wn_k (M,4). 复用 analytic_offset 的逻辑。"""
    from probe_offset_2d import _blocked_pairwise
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    spx, spy = xs[1]-xs[0], ys[1]-ys[0]
    n_cells = grid_n - 1
    gx = np.clip((P[:,0]-xs[0])/spx, 0.0, grid_n-1)
    gy = np.clip((P[:,1]-ys[0])/spy, 0.0, grid_n-1)
    cx = np.clip(np.floor(gx).astype(int), 0, n_cells-1)
    cy = np.clip(np.floor(gy).astype(int), 0, n_cells-1)
    tx = gx - cx; ty = gy - cy
    w = np.stack([(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty], axis=1)
    idx = np.stack([
        cy*grid_n+cx, cy*grid_n+(cx+1),
        (cy+1)*grid_n+cx, (cy+1)*grid_n+(cx+1)], axis=1)
    corners = probe_pos[idx]
    vis = np.ones((P.shape[0],4))
    for k in range(4):
        blocked = _blocked_pairwise(scene, P, corners[:,k,:])
        vis[:,k] = (~blocked).astype(float)
    wv = w * vis
    s = wv.sum(axis=1, keepdims=True)
    wn = np.where(s > 1e-8, wv / np.maximum(s, 1e-12), w)
    return wn, w, vis


def bilinear_weights_at(P2, grid_n, margin, size):
    """对位置 P2 算标准双线性权重 (M,4), 与采样网格同 cell 假设。"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    spx, spy = xs[1]-xs[0], ys[1]-ys[0]
    n_cells = grid_n - 1
    gx = np.clip((P2[:,0]-xs[0])/spx, 0.0, grid_n-1)
    gy = np.clip((P2[:,1]-ys[0])/spy, 0.0, grid_n-1)
    cx = np.clip(np.floor(gx).astype(int), 0, n_cells-1)
    cy = np.clip(np.floor(gy).astype(int), 0, n_cells-1)
    tx = np.clip(gx-cx, 0, 1); ty = np.clip(gy-cy, 0, 1)
    return np.stack([(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty], axis=1)


def main():
    size, margin, grid_n, sub_n = 1.0, 0.1, 3, 5
    scene = make_offset_demo_scene(size=size)
    probe_pos = make_probe_grid(grid_n, margin, size)
    field = build_offset_field(scene, probe_pos, grid_n, sub_n, margin, size)
    offsets = field["offsets"]

    # === 切片: 沿 y=0.75 横穿墙 (避开洞口 0.42-0.58, 真正穿墙) ===
    N = 400
    y_slice = 0.75
    xs_slice = np.linspace(margin, size-margin, N)
    P = np.stack([xs_slice, np.full(N, y_slice)], axis=1)

    wn, w_lin, vis = renorm_weights(scene, P, probe_pos, grid_n, margin, size)
    off_interp = sample_offset(P, offsets, grid_n, sub_n, margin, size)
    P2 = P + off_interp
    w_eff = bilinear_weights_at(P2, grid_n, margin, size)

    # 找到 P 所在的 cell (左中右 cell)
    # y=0.5 在中间 cell 行 (cy=1); xs 跨 cx=0,1
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)

    corner_names = ["c00 (左下)", "c10 (右下)", "c01 (左上)", "c11 (右上)"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # Row 1: 真实 wn vs runtime 实际生效 w_eff
    ax = axes[0]
    for k in range(4):
        ax.plot(xs_slice, wn[:,k], color=colors[k], lw=2.0,
                label=f"真实 wn_{corner_names[k]}")
        ax.plot(xs_slice, w_eff[:,k], color=colors[k], lw=1.2, ls="--",
                alpha=0.85, label=f"runtime w_eff_{corner_names[k]}")
    ax.axvline(0.65, color="cyan", lw=2.5, alpha=0.6, label="墙 x=0.65")
    ax.set_ylabel("权重")
    ax.set_title(L("第一层近似: 真实 renormalized 权重(实线) vs runtime 实际生效权重(虚线)",
                   "Layer 1: true renorm weights (solid) vs runtime effective (dashed)"),
                 fontsize=11)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)

    # Row 2: 4 个角的真实 wn - w_eff (DOF mismatch 残差)
    ax = axes[1]
    for k in range(4):
        ax.plot(xs_slice, wn[:,k] - w_eff[:,k], color=colors[k], lw=1.5,
                label=f"Δ_{corner_names[k]}")
    ax.axvline(0.65, color="cyan", lw=2.5, alpha=0.6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("wn - w_eff")
    ax.set_title(L("DOF mismatch 残差: 3DOF 的 wn 无法被 2DOF 的 shift 精确表示",
                   "DOF mismatch residual: 3DOF wn can't be exactly represented by 2DOF shift"),
                 fontsize=11)
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.3)

    # Row 3: offset 向量 x 分量 — 烘焙(细分点) vs runtime 双线性插值
    ax = axes[2]
    # 在切片所在的 cell (cy=1, cx 跨 0/1) 上画烘焙的 sub 点 offset.x
    sub_pos = field["sub_pos"]   # (Cy,Cx,sub_n,sub_n,2)
    sub_off = field["offsets"]
    for cy in range(sub_pos.shape[0]):
        for cx in range(sub_pos.shape[1]):
            sp = sub_pos[cy, cx].reshape(-1, 2)
            so = sub_off[cy, cx].reshape(-1, 2)
            # 只画 y≈0.5 那一行 sub 点
            mask = np.abs(sp[:,1] - y_slice) < 0.06
            if mask.any():
                ax.scatter(sp[mask,0], so[mask,0], s=40,
                           c=[colors[cx] if cy==1 else colors[cx]],
                           edgecolor="k", linewidth=0.5, zorder=5,
                           label=f"烘焙 sub点 off.x (cell {cy},{cx})" if cy==1 else None)
    ax.plot(xs_slice, off_interp[:,0], "k-", lw=2.0,
            label="runtime 双线性插值 off.x")
    ax.axvline(0.65, color="cyan", lw=2.5, alpha=0.6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("x (沿 y=0.5 切片)")
    ax.set_ylabel("offset.x")
    ax.set_title(L("第二层近似: 烘焙的细分点 offset vs runtime 双线性插值 (阶跃被磨平)",
                   "Layer 2: baked sub-point offset vs runtime bilinear interp (step smoothed)"),
                 fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    fig.suptitle(L(f"probe_offset_2d 权重近似分析  |  沿 y={y_slice} 切片穿过墙 x=0.65",
                   "probe_offset_2d weight approximation analysis"), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "result_weight_approx.png")
    fig.savefig(out, dpi=150)
    print(f"已保存: {out}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)

    # === 2D 热图: |wn - w_eff| 各角 + 总和 ===
    res = 200
    xs2 = np.linspace(margin, size-margin, res)
    ys2 = np.linspace(margin, size-margin, res)
    X, Y = np.meshgrid(xs2, ys2)
    P2d = np.stack([X.ravel(), Y.ravel()], axis=1)
    wn2, _, _ = renorm_weights(scene, P2d, probe_pos, grid_n, margin, size)
    off2 = sample_offset(P2d, offsets, grid_n, sub_n, margin, size)
    P2d2 = P2d + off2
    w_eff2 = bilinear_weights_at(P2d2, grid_n, margin, size)
    diff = (wn2 - w_eff2).reshape(res, res, 4)
    total_err = np.linalg.norm(diff, axis=-1)

    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 10))
    for k in range(4):
        ax = axes2[k//3, k%3] if k < 3 else axes2[1, 2]
        # 调整布局: 用 0,1,2 上排, 3 和总和放下排
        pass
    # 简化: 直接排
    axes_flat = axes2.ravel()
    for k in range(4):
        im = axes_flat[k].imshow(diff[:,:,k], origin="lower",
                                 extent=[margin, size-margin, margin, size-margin],
                                 cmap="bwr", vmin=-0.5, vmax=0.5, aspect="equal")
        for w in scene.walls or []:
            axes_flat[k].plot([w.x0, w.x0], [w.y0, w.y1], color="cyan", lw=2)
        axes_flat[k].set_title(L(f"wn - w_eff  角 {corner_names[k]}",
                                  f"wn - w_eff  corner {k}"), fontsize=10)
        plt.colorbar(im, ax=axes_flat[k], fraction=0.046)
    # 总和热图
    ax = axes_flat[4]
    im = ax.imshow(total_err, origin="lower",
                   extent=[margin, size-margin, margin, size-margin],
                   cmap="magma", aspect="equal")
    for w in scene.walls or []:
        ax.plot([w.x0, w.x0], [w.y0, w.y1], color="cyan", lw=2)
    ax.set_title(L("|wn - w_eff| 总误差 (DOF mismatch + 双线性平滑)",
                   "|wn - w_eff| total (DOF mismatch + bilinear smoothing)"),
                 fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046)
    # 标记 probe 位置
    axes_flat[5].axis("off")
    txt = ("观察:\n"
           "1. 墙两侧远端: vis 全 1, wn=w_lin, 残差≈0\n"
           "2. 墙正两侧: 某些角 vis=0, wn 阶跃, 但 1D 几何上 wn 仍可被 shift 精确表示\n"
           "   → 残差主要来自第二层 (5x5 sub 双线性平滑)\n"
           "3. 墙洞口附近 (y≈0.42, 0.58): 3 角可见 1 角不可见, wn 有 3DOF\n"
           "   → 第一层 DOF mismatch 显现, 残差最大\n"
           "4. cell 边界: offset 双线性插值跨界, 也有小残差")
    axes_flat[5].text(0.05, 0.95, txt, va="top", ha="left", fontsize=10,
                      family="monospace")
    fig2.suptitle(L("probe_offset_2d 权重近似 2D 残差热图",
                    "probe_offset_2d weight approximation 2D residual"), fontsize=13)
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    out2 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "result_weight_approx_2d.png")
    fig2.savefig(out2, dpi=150)
    print(f"已保存: {out2}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig2)


if __name__ == "__main__":
    main()
