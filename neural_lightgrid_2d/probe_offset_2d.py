"""
2D 细分 probe 偏移防漏光方案 (Subdivision Probe Offset / Anti-leak)
================================================================

核心思想 (用户方案, 2D 版):
  - 3x3 光照 probe → 形成 2x2 个 cell, 每个 cell 由 4 个角 probe 围成
    (用户描述的"8 个 probe"对应 3D trilinear; 2D bilinear 是 4 个角)
  - 每个 cell 内放一张 5x5 的"细分 probe"网格, 存储 [偏移方向, 偏移距离]
  - 每个细分点的偏移按如下方式离线计算:
      1. 细分点对 4 个角 probe 的双线性插值权重 w
      2. 细分点到 4 个角 probe 的可见性 (是否被墙挡)
      3. 剔除不可见 probe, 对剩余可见 probe 权重归一化 → w'
      4. 用 w' 加权角 probe 的"位置", 得到双线性空间里的目标点
         target = Σ w'_i · pos_i   (该点通常不再等于细分点原位置)
      5. 偏移 = target − 细分点原位置   (方向 + 距离)
  - runtime 着色:
      采样细分点存的偏移, 把着色点 p 推到 p' = p + offset 后,
      再用标准双线性在 3x3 probe 网格上采样 → 抑制漏光

直觉: 墙后的点看不到墙另一侧的亮 probe, 归一化后权重全压到同侧
      (暗) probe 上, 等效采样位置被推离墙, 不再从亮侧借光。

运行:
  python3 probe_offset_2d.py                # 默认 3x3 probe, 每 cell 5x5 细分
  python3 probe_offset_2d.py --sub-n 9      # 每 cell 9x9 细分
  python3 probe_offset_2d.py --grid-n 7 --sub-n 9 --res 320
输出: result_offset.png
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

# 复用 demo.py 里已经做好的: 交互式 backend 选择 + 中文字体注册 + 场景类
import demo as base  # noqa: F401  (import 时即完成 backend / 字体初始化)
from demo import Scene2D, Wall, PointLight, L  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# 场景: 竖墙 + 水平墙 (转角), 多光源
# ---------------------------------------------------------------------------


@dataclass
class HWall:
    """水平线段墙 y = y0, x in [x0, x1]"""

    y0: float
    x0: float
    x1: float


@dataclass
class ProbeOffsetScene(Scene2D):
    """扩展 Scene2D: 支持水平墙段, 用于 L 形转角。"""

    h_walls: list[HWall] = field(default_factory=list)

    def _segments_blocked_vec(self, P: np.ndarray, b: np.ndarray) -> np.ndarray:
        blocked = super()._segments_blocked_vec(P, b)
        if not self.h_walls:
            return blocked
        Ax, Ay = P[:, 0], P[:, 1]
        Bx, By = float(b[0]), float(b[1])
        for w in self.h_walls:
            same_side = (Ay - w.y0) * (By - w.y0) > 0
            dy = By - Ay
            near_zero = np.abs(dy) < 1e-12
            safe_dy = np.where(near_zero, 1.0, dy)
            t = (w.y0 - Ay) / safe_dy
            x_hit = Ax + t * (Bx - Ax)
            in_t = (t >= 0.0) & (t <= 1.0)
            in_x = (x_hit >= w.x0 - 1e-6) & (x_hit <= w.x1 + 1e-6)
            blocked |= (~same_side) & (~near_zero) & in_t & in_x
        return blocked


def make_offset_demo_scene(size: float = 1.0) -> ProbeOffsetScene:
    """多房间 + L 形转角 + 5 光源的复杂 2D 场景。

    布局 (俯视图, y 向上):
      - 左区: 上下两室, 竖墙 x=0.38 带两个门洞
      - 中区: 走廊, 水平墙形成 L 转角连接左右
      - 右区: 凹室 + 竖墙分隔, 多光源制造明暗对比
    """
    return ProbeOffsetScene(
        size=size,
        walls=[
            # 左区分隔墙 (x=0.38): 上/中/下三段, 两个门洞
            Wall(x0=0.38, y0=0.00, y1=0.28),
            Wall(x0=0.38, y0=0.44, y1=0.56),
            Wall(x0=0.38, y0=0.72, y1=1.00),
            # 中区竖墙 (x=0.60): 上下留走廊
            Wall(x0=0.60, y0=0.00, y1=0.20),
            Wall(x0=0.60, y0=0.80, y1=1.00),
            # 右区竖墙 (x=0.80)
            Wall(x0=0.80, y0=0.25, y1=0.75),
        ],
        h_walls=[
            # L 转角: 左墙下端接水平墙向右
            HWall(y0=0.28, x0=0.38, x1=0.60),
            HWall(y0=0.72, x0=0.38, x1=0.60),
            # 中区→右区 L 转角
            HWall(y0=0.20, x0=0.60, x1=0.80),
            HWall(y0=0.80, x0=0.60, x1=0.80),
            # 左下小隔间顶墙
            HWall(y0=0.44, x0=0.10, x1=0.38),
            # 右下凹角
            HWall(y0=0.55, x0=0.80, x1=0.95),
        ],
        lights=[
            PointLight(np.array([0.16, 0.84]), 5.0, radius=0.04,
                       falloff_softness=0.7),
            PointLight(np.array([0.20, 0.14]), 4.0, radius=0.035,
                       falloff_softness=0.85),
            PointLight(np.array([0.48, 0.50]), 3.2, radius=0.04,
                       falloff_softness=1.0),
            PointLight(np.array([0.72, 0.88]), 4.5, radius=0.045,
                       falloff_softness=0.65),
            PointLight(np.array([0.90, 0.18]), 3.8, radius=0.03,
                       falloff_softness=0.75),
        ],
    )


# ---------------------------------------------------------------------------
# 标量 irradiance: 不带方向, 只看"收到多少光", 漏光现象最直观
# ---------------------------------------------------------------------------


def irradiance_batch(scene: Scene2D, P: np.ndarray) -> np.ndarray:
    """一批点 P (M,2) 收到的标量 irradiance (面光源 disk 采样 → 软阴影)。"""
    out = np.zeros(P.shape[0])
    for light in scene.lights:
        samples = scene._light_sample_points(light)
        acc = np.zeros(P.shape[0])
        for s in samples:
            blocked = scene._segments_blocked_vec(P, s)
            d = s[None, :] - P
            dist2 = (d * d).sum(axis=1) + 1e-8
            falloff = 1.0 / (dist2 + light.falloff_softness)
            contrib = falloff.copy()
            contrib[blocked] = 0.0
            acc += contrib
        out += light.intensity * acc / len(samples)
    return out


def make_probe_grid(grid_n: int, margin: float, size: float) -> np.ndarray:
    """(grid_n*grid_n, 2) probe 位置, row-major (idx = iy*grid_n + ix)。"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    pts = []
    for y in ys:
        for x in xs:
            pts.append([x, y])
    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# 双线性采样 (runtime): 在 3x3 probe 网格上对任意位置做双线性插值
# ---------------------------------------------------------------------------


def bilinear_sample_grid(
    P: np.ndarray,
    probe_val: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
) -> np.ndarray:
    """对一批位置 P (M,2) 在规则 probe 网格上做双线性采样, 返回 (M,)。
    网格外的位置会被 clamp 到边界。"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    gx = (P[:, 0] - xs[0]) / (xs[-1] - xs[0] + 1e-12) * (grid_n - 1)
    gy = (P[:, 1] - ys[0]) / (ys[-1] - ys[0] + 1e-12) * (grid_n - 1)
    gx = np.clip(gx, 0.0, grid_n - 1)
    gy = np.clip(gy, 0.0, grid_n - 1)
    ix0 = np.clip(np.floor(gx).astype(int), 0, grid_n - 2)
    iy0 = np.clip(np.floor(gy).astype(int), 0, grid_n - 2)
    fx = gx - ix0
    fy = gy - iy0
    v00 = probe_val[iy0 * grid_n + ix0]
    v10 = probe_val[iy0 * grid_n + (ix0 + 1)]
    v01 = probe_val[(iy0 + 1) * grid_n + ix0]
    v11 = probe_val[(iy0 + 1) * grid_n + (ix0 + 1)]
    return (
        v00 * (1 - fx) * (1 - fy)
        + v10 * fx * (1 - fy)
        + v01 * (1 - fx) * fy
        + v11 * fx * fy
    )


# ---------------------------------------------------------------------------
# 离线: 计算每个 cell 的 5x5 细分 probe 偏移场
# ---------------------------------------------------------------------------


def build_offset_field(
    scene: Scene2D,
    probe_pos: np.ndarray,
    grid_n: int,
    sub_n: int,
    margin: float,
    size: float,
) -> dict:
    """对每个 cell (2x2 probe) 计算 sub_n×sub_n 细分点的偏移。

    返回 dict:
      offsets   (Cy, Cx, sub_n, sub_n, 2)  存的方向+距离 (target - 原位置)
      sub_pos   (Cy, Cx, sub_n, sub_n, 2)  细分点原始位置
      targets   (Cy, Cx, sub_n, sub_n, 2)  双线性空间目标点
      vis_count (Cy, Cx, sub_n, sub_n)     该细分点可见的角 probe 数 (调试用)
    """
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    n_cells = grid_n - 1

    offsets = np.zeros((n_cells, n_cells, sub_n, sub_n, 2))
    sub_pos = np.zeros((n_cells, n_cells, sub_n, sub_n, 2))
    targets = np.zeros((n_cells, n_cells, sub_n, sub_n, 2))
    vis_count = np.zeros((n_cells, n_cells, sub_n, sub_n))

    for cy in range(n_cells):
        for cx in range(n_cells):
            x0, x1 = xs[cx], xs[cx + 1]
            y0, y1 = ys[cy], ys[cy + 1]
            # 角 probe 顺序: c00, c10, c01, c11 (与双线性权重一一对应)
            c_idx = [
                cy * grid_n + cx,
                cy * grid_n + (cx + 1),
                (cy + 1) * grid_n + cx,
                (cy + 1) * grid_n + (cx + 1),
            ]
            c_pos = probe_pos[c_idx]  # (4, 2)

            sx = np.linspace(x0, x1, sub_n)
            sy = np.linspace(y0, y1, sub_n)
            SX, SY = np.meshgrid(sx, sy)              # (sub_n, sub_n)
            pts = np.stack([SX.ravel(), SY.ravel()], axis=1)  # (S, 2)

            # 1. 双线性权重 (cell 内局部坐标)
            tx = (SX - x0) / (x1 - x0 + 1e-12)
            ty = (SY - y0) / (y1 - y0 + 1e-12)
            w = np.stack(
                [
                    (1 - tx) * (1 - ty),  # c00
                    tx * (1 - ty),        # c10
                    (1 - tx) * ty,        # c01
                    tx * ty,              # c11
                ],
                axis=-1,
            ).reshape(-1, 4)              # (S, 4)

            # 2. 可见性: 细分点 → 每个角 probe 是否被墙挡
            vis = np.ones((pts.shape[0], 4), dtype=bool)
            for k in range(4):
                blocked = scene._segments_blocked_vec(pts, c_pos[k])
                vis[:, k] = ~blocked

            # 3. 剔除不可见 + 归一化
            wv = w * vis
            ssum = wv.sum(axis=1, keepdims=True)
            # 全部不可见时退回原始权重 (offset≈0, 无可矫正信息)
            wn = np.where(ssum > 1e-8, wv / np.maximum(ssum, 1e-12), w)

            # 4. 双线性空间目标点 (用归一化权重加权角 probe 位置)
            target = wn @ c_pos          # (S, 2)
            # 5. 偏移 = 目标点 − 原位置
            off = target - pts

            offsets[cy, cx] = off.reshape(sub_n, sub_n, 2)
            sub_pos[cy, cx] = pts.reshape(sub_n, sub_n, 2)
            targets[cy, cx] = target.reshape(sub_n, sub_n, 2)
            vis_count[cy, cx] = vis.sum(axis=1).reshape(sub_n, sub_n)

    return {
        "offsets": offsets,
        "sub_pos": sub_pos,
        "targets": targets,
        "vis_count": vis_count,
    }


def sample_offset(
    P: np.ndarray,
    offsets: np.ndarray,
    grid_n: int,
    sub_n: int,
    margin: float,
    size: float,
) -> np.ndarray:
    """runtime: 对一批位置 P (M,2) 在 5x5 细分偏移网格上做双线性插值, 返回 (M,2)。
    先定位 cell, 再在该 cell 的 sub_n×sub_n 网格内双线性插值偏移向量。"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    n_cells = grid_n - 1
    spacing_x = xs[1] - xs[0]
    spacing_y = ys[1] - ys[0]

    gx = (P[:, 0] - xs[0]) / spacing_x        # [0, grid_n-1]
    gy = (P[:, 1] - ys[0]) / spacing_y
    gx = np.clip(gx, 0.0, grid_n - 1)
    gy = np.clip(gy, 0.0, grid_n - 1)
    cx = np.clip(np.floor(gx).astype(int), 0, n_cells - 1)
    cy = np.clip(np.floor(gy).astype(int), 0, n_cells - 1)
    tx = np.clip(gx - cx, 0.0, 1.0)           # cell 内局部 [0,1]
    ty = np.clip(gy - cy, 0.0, 1.0)

    # cell 内 → 细分网格分数索引
    fxs = tx * (sub_n - 1)
    fys = ty * (sub_n - 1)
    sx0 = np.clip(np.floor(fxs).astype(int), 0, sub_n - 2)
    sy0 = np.clip(np.floor(fys).astype(int), 0, sub_n - 2)
    ax = fxs - sx0
    ay = fys - sy0

    o00 = offsets[cy, cx, sy0, sx0]
    o10 = offsets[cy, cx, sy0, sx0 + 1]
    o01 = offsets[cy, cx, sy0 + 1, sx0]
    o11 = offsets[cy, cx, sy0 + 1, sx0 + 1]
    return (
        o00 * ((1 - ax) * (1 - ay))[:, None]
        + o10 * (ax * (1 - ay))[:, None]
        + o01 * ((1 - ax) * ay)[:, None]
        + o11 * (ax * ay)[:, None]
    )


def reconstruct_field(
    res: int,
    probe_val: np.ndarray,
    offsets: np.ndarray | None,
    grid_n: int,
    sub_n: int,
    margin: float,
    size: float,
) -> np.ndarray:
    """res×res 重建。offsets=None → 朴素双线性 (漏光); 否则做偏移矫正。"""
    xs = np.linspace(0, size, res)
    ys = np.linspace(0, size, res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    if offsets is not None:
        off = sample_offset(P, offsets, grid_n, sub_n, margin, size)
        P = P + off
    val = bilinear_sample_grid(P, probe_val, grid_n, margin, size)
    return val.reshape(res, res)


# ---------------------------------------------------------------------------
# 连续解析偏移场: 对任意位置直接算偏移 (= sub_n→∞ 的极限, 也是 MLP 的训练目标)
# ---------------------------------------------------------------------------


def _blocked_pairwise(scene: Scene2D, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """逐行可见性: A[i] → B[i] 的线段是否被任一墙挡。A,B 都是 (M,2)。"""
    M = A.shape[0]
    if not scene.walls and not getattr(scene, "h_walls", None):
        return np.zeros(M, dtype=bool)
    blocked = np.zeros(M, dtype=bool)
    Ax, Ay = A[:, 0], A[:, 1]
    Bx, By = B[:, 0], B[:, 1]
    for w in scene.walls or []:
        same_side = (Ax - w.x0) * (Bx - w.x0) > 0
        dx = Bx - Ax
        near_zero = np.abs(dx) < 1e-12
        safe = np.where(near_zero, 1.0, dx)
        t = (w.x0 - Ax) / safe
        y_hit = Ay + t * (By - Ay)
        in_t = (t >= 0.0) & (t <= 1.0)
        in_y = (y_hit >= w.y0 - 1e-6) & (y_hit <= w.y1 + 1e-6)
        blocked |= (~same_side) & (~near_zero) & in_t & in_y
    for w in getattr(scene, "h_walls", None) or []:
        same_side = (Ay - w.y0) * (By - w.y0) > 0
        dy = By - Ay
        near_zero = np.abs(dy) < 1e-12
        safe = np.where(near_zero, 1.0, dy)
        t = (w.y0 - Ay) / safe
        x_hit = Ax + t * (Bx - Ax)
        in_t = (t >= 0.0) & (t <= 1.0)
        in_x = (x_hit >= w.x0 - 1e-6) & (x_hit <= w.x1 + 1e-6)
        blocked |= (~same_side) & (~near_zero) & in_t & in_x
    return blocked


def analytic_offset(
    scene: Scene2D,
    P: np.ndarray,
    probe_pos: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
) -> np.ndarray:
    """对任意一批位置 P (M,2) 解析地算偏移 (M,2): 定位 cell → 双线性权重
    → 可见性剔除 → 归一化 → 可见角加权质心 → offset = 质心 − P。
    这是细分密度 → ∞ 的连续偏移场, 用作 MLP 的监督目标 / 上限参考。"""
    xs = np.linspace(margin, size - margin, grid_n)
    ys = np.linspace(margin, size - margin, grid_n)
    spacing_x = xs[1] - xs[0]
    spacing_y = ys[1] - ys[0]
    n_cells = grid_n - 1

    gx = np.clip((P[:, 0] - xs[0]) / spacing_x, 0.0, grid_n - 1)
    gy = np.clip((P[:, 1] - ys[0]) / spacing_y, 0.0, grid_n - 1)
    cx = np.clip(np.floor(gx).astype(int), 0, n_cells - 1)
    cy = np.clip(np.floor(gy).astype(int), 0, n_cells - 1)
    tx = gx - cx
    ty = gy - cy

    w = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty),
                  (1 - tx) * ty, tx * ty], axis=1)  # (M,4)
    idx = np.stack([
        cy * grid_n + cx,
        cy * grid_n + (cx + 1),
        (cy + 1) * grid_n + cx,
        (cy + 1) * grid_n + (cx + 1),
    ], axis=1)                                       # (M,4)
    corners = probe_pos[idx]                          # (M,4,2)

    vis = np.ones((P.shape[0], 4), dtype=float)
    for k in range(4):
        blocked = _blocked_pairwise(scene, P, corners[:, k, :])
        vis[:, k] = (~blocked).astype(float)

    wv = w * vis
    ssum = wv.sum(axis=1, keepdims=True)
    wn = np.where(ssum > 1e-8, wv / np.maximum(ssum, 1e-12), w)
    target = (wn[:, :, None] * corners).sum(axis=1)   # (M,2)
    return target - P


def reconstruct_field_offsetfn(
    res: int,
    probe_val: np.ndarray,
    offset_fn,
    grid_n: int,
    margin: float,
    size: float,
) -> np.ndarray:
    """用一个 offset_fn(P)->(M,2) 提供偏移的通用重建 (解析 / MLP 都走这条)。"""
    xs = np.linspace(0, size, res)
    ys = np.linspace(0, size, res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    P2 = P + offset_fn(P)
    val = bilinear_sample_grid(P2, probe_val, grid_n, margin, size)
    return val.reshape(res, res)


# ---------------------------------------------------------------------------
# 把偏移场训练成小 MLP: 输入位置 (Fourier 编码) → 输出 2D 偏移
# 复用 demo.py 里的 MLP / Adam / Fourier 模块
# ---------------------------------------------------------------------------


def train_offset_mlp(
    scene: Scene2D,
    probe_pos: np.ndarray,
    grid_n: int,
    margin: float,
    size: float,
    n_train: int = 6000,
    hidden: int = 32,
    n_hidden: int = 3,
    n_freqs: int = 6,
    fourier_sigma: float = 3.0,
    steps: int = 5000,
    lr: float = 5e-3,
    seed: int = 0,
) -> dict:
    """监督训练: 在 probe 覆盖区域随机采样, 用 analytic_offset 当 target,
    拟合 pos → offset(2D)。per-channel 归一化 + Adam + cosine LR。"""
    rng = np.random.default_rng(seed)
    lo, hi = margin, size - margin
    P = lo + rng.random((n_train, 2)) * (hi - lo)
    Y = analytic_offset(scene, P, probe_pos, grid_n, margin, size)  # (N,2)

    freqs = base._make_fourier_freqs(n_freqs, fourier_sigma)
    if n_freqs > 0:
        Xenc = base._fourier_encode(P, freqs)
        in_dim = 4 * n_freqs
    else:
        Xenc = P
        in_dim = 2
    layers = base._init_mlp(in_dim, hidden, 2, n_hidden, rng)
    adam = base._init_adam_state(layers)

    y_mean = Y.mean(axis=0, keepdims=True)
    y_std = Y.std(axis=0, keepdims=True) + 1e-6
    Yn = (Y - y_mean) / y_std
    N = max(1, len(Yn))

    loss = float("inf")
    for step in range(steps):
        progress = step / max(1, steps - 1)
        cur_lr = lr * (0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress)))
        out, zs, acts = base._mlp_forward(layers, Xenc)
        err = out - Yn
        loss = float(np.mean(err * err))
        grads = base._mlp_backward(layers, zs, acts, 2 * err / N)
        base._mlp_apply_grads_adam(layers, grads, adam, cur_lr, t=step + 1)

    out_raw = out * y_std + y_mean
    loss_raw = float(np.mean((out_raw - Y) ** 2))
    n_params = base.count_mlp_params(layers)
    print(
        f"  [offset MLP] in={in_dim}(freq×{n_freqs}) hidden={hidden}×{n_hidden} "
        f"→2  params={n_params}  归一化MSE={loss:.4f}  原空间MSE={loss_raw:.5f}"
    )
    return {
        "layers": layers, "freqs": freqs,
        "y_mean": y_mean, "y_std": y_std, "n_params": n_params,
    }


def eval_offset_mlp(params: dict, P: np.ndarray) -> np.ndarray:
    """(M,2) 位置 → (M,2) 偏移。"""
    freqs = params["freqs"]
    Xe = base._fourier_encode(P, freqs) if len(freqs) > 0 else P
    out, _, _ = base._mlp_forward(params["layers"], Xe)
    return out * params["y_std"] + params["y_mean"]


def bake_offset_to_subprobes(offset_fn, sub_pos: np.ndarray) -> np.ndarray:
    """把 offset_fn(P)->(M,2) 只在细分 probe 位置推理一次, 解压成偏移网格。

    这对应真实 runtime 管线: 先把 (压缩的) MLP 解压/推理到细分 probe 上,
    存成偏移网格; 之后逐像素只做"采样细分 probe 偏移网格"(双线性), 不再跑 MLP。
    sub_pos: (Cy,Cx,sub_n,sub_n,2) → 返回同形状偏移网格。"""
    shape = sub_pos.shape
    off = offset_fn(sub_pos.reshape(-1, 2))
    return off.reshape(shape)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run(res: int = 256, sub_n: int = 5, grid_n: int = 3) -> None:
    size = 1.0
    margin = 0.1

    scene = make_offset_demo_scene(size=size)

    probe_pos = make_probe_grid(grid_n, margin, size)
    probe_val = irradiance_batch(scene, probe_pos)

    print(f"[场景] {grid_n}x{grid_n} probe, 每 cell {sub_n}x{sub_n} 细分 probe")
    for i, (pp, pv) in enumerate(zip(probe_pos, probe_val)):
        print(f"  probe {i}: pos=({pp[0]:.2f},{pp[1]:.2f})  irradiance={pv:.3f}")

    field = build_offset_field(scene, probe_pos, grid_n, sub_n, margin, size)
    offsets = field["offsets"]
    print(
        f"[偏移场] |offset| 最大 = {np.linalg.norm(offsets, axis=-1).max():.3f}, "
        f"平均 = {np.linalg.norm(offsets, axis=-1).mean():.3f}"
    )

    gt = irradiance_batch(
        scene,
        np.stack(
            np.meshgrid(np.linspace(0, size, res), np.linspace(0, size, res)),
            axis=-1,
        ).reshape(-1, 2),
    ).reshape(res, res)
    naive = reconstruct_field(res, probe_val, None, grid_n, sub_n, margin, size)
    fixed = reconstruct_field(
        res, probe_val, offsets, grid_n, sub_n, margin, size
    )

    mse_naive = float(np.mean((naive - gt) ** 2))
    mse_fixed = float(np.mean((fixed - gt) ** 2))
    print(f"[MSE] 双线性(漏光) = {mse_naive:.5f}")
    print(f"[MSE] 偏移矫正     = {mse_fixed:.5f}  "
          f"(降低 {100*(1-mse_fixed/max(mse_naive,1e-12)):.1f}%)")

    _visualize(
        scene, probe_pos, probe_val, field,
        gt, naive, fixed, mse_naive, mse_fixed,
        grid_n, sub_n, margin, size,
    )


def _decorate(ax, scene, probe_pos, field, size, show_sub=False):
    """画墙 / 洞口 / probe / 光源 / (可选) 细分点。"""
    for w in scene.walls or []:
        ax.plot([w.x0, w.x0], [w.y0, w.y1], color="#00FFFF", lw=2.5, alpha=0.95)
    for w in getattr(scene, "h_walls", None) or []:
        ax.plot([w.x0, w.x1], [w.y0, w.y0], color="#00FFFF", lw=2.5, alpha=0.95)
    # 洞口 (相邻墙段之间的 gap) 黄色虚线
    wl = sorted(scene.walls or [], key=lambda w: (w.x0, w.y0))
    for i in range(len(wl) - 1):
        if abs(wl[i].x0 - wl[i + 1].x0) < 1e-6 and wl[i + 1].y0 > wl[i].y1 + 1e-4:
            ax.plot([wl[i].x0, wl[i].x0], [wl[i].y1, wl[i + 1].y0],
                    "y--", lw=2.0, alpha=0.9)
    if show_sub:
        sp = field["sub_pos"].reshape(-1, 2)
        ax.plot(sp[:, 0], sp[:, 1], ".", color="white", ms=2.0, alpha=0.5)
    for pp in probe_pos:
        ax.plot(pp[0], pp[1], "wo", ms=6, mec="k", mew=0.7)
    for lt in scene.lights:
        ax.plot(lt.pos[0], lt.pos[1], marker="x", color="lime", ms=8, mew=1.5)
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)


def _visualize(
    scene, probe_pos, probe_val, field,
    gt, naive, fixed, mse_naive, mse_fixed,
    grid_n, sub_n, margin, size,
):
    offsets = field["offsets"]
    sub_pos = field["sub_pos"]

    vmax = float(max(gt.max(), naive.max(), fixed.max(), 1e-8))
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    def show(ax, data, title, cmap="inferno", vmin=0, vmax_=vmax, show_sub=False):
        im = ax.imshow(data, origin="lower", extent=[0, 1, 0, 1],
                       cmap=cmap, vmin=vmin, vmax=vmax_, aspect="equal")
        ax.set_title(title, fontsize=10)
        _decorate(ax, scene, probe_pos, field, size, show_sub=show_sub)
        plt.colorbar(im, ax=ax, fraction=0.046)
        return im

    show(axes[0, 0], gt, L("Ground Truth (真值 irradiance)", "Ground Truth"))
    show(axes[0, 1], naive,
         L(f"双线性 (漏光)  MSE={mse_naive:.4f}",
           f"Bilinear (leak)  MSE={mse_naive:.4f}"))
    show(axes[0, 2], fixed,
         L(f"细分偏移矫正  MSE={mse_fixed:.4f}",
           f"Subdiv-offset  MSE={mse_fixed:.4f}"))

    # 误差图
    err_max = float(np.percentile(
        np.abs(np.r_[(naive - gt).ravel(), (fixed - gt).ravel()]), 99
    )) or 1e-3
    show(axes[1, 0], naive - gt, L("误差: 双线性", "Err: Bilinear"),
         cmap="bwr", vmin=-err_max, vmax_=err_max)
    show(axes[1, 1], fixed - gt, L("误差: 偏移矫正", "Err: Offset"),
         cmap="bwr", vmin=-err_max, vmax_=err_max)

    # 偏移箭头场 (背景放矫正结果)
    ax = axes[1, 2]
    ax.imshow(fixed, origin="lower", extent=[0, 1, 0, 1],
              cmap="inferno", vmin=0, vmax=vmax, aspect="equal", alpha=0.6)
    sp = sub_pos.reshape(-1, 2)
    off = offsets.reshape(-1, 2)
    mag = np.linalg.norm(off, axis=1)
    nz = mag > 1e-4
    ax.quiver(
        sp[nz, 0], sp[nz, 1], off[nz, 0], off[nz, 1],
        mag[nz], angles="xy", scale_units="xy", scale=1.0,
        cmap="cool", width=0.004, alpha=0.9,
    )
    ax.plot(sp[~nz, 0], sp[~nz, 1], ".", color="white", ms=2.0, alpha=0.5)
    _decorate(ax, scene, probe_pos, field, size, show_sub=False)
    ax.set_title(L("细分 probe 偏移向量 (方向+距离)",
                   "Subdiv probe offset vectors"), fontsize=10)

    fig.suptitle(
        L(
            f"细分 probe 偏移防漏光  |  {grid_n}x{grid_n} probe, "
            f"每 cell {sub_n}x{sub_n} 细分  |  漏光 MSE={mse_naive:.4f} → "
            f"矫正 MSE={mse_fixed:.4f}",
            f"Subdivision probe offset anti-leak  |  {grid_n}x{grid_n} probes, "
            f"{sub_n}x{sub_n} subdiv/cell  |  leak MSE={mse_naive:.4f} → "
            f"fixed MSE={mse_fixed:.4f}",
        ),
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(out_dir, "result_offset.png")
    fig.savefig(out, dpi=150)
    print(f"已保存: {out}")
    backend = matplotlib.get_backend().lower()
    if backend == "agg":
        plt.close(fig)
    else:
        plt.show()


def run_mlp(
    res: int = 256,
    sub_n: int = 5,
    grid_n: int = 3,
    hidden: int = 32,
    n_hidden: int = 3,
    n_freqs: int = 6,
    steps: int = 5000,
    n_train: int = 6000,
) -> None:
    """把偏移场训练成 MLP, 对比: 漏光 / 离散网格 / 解析连续 / MLP。"""
    size, margin = 1.0, 0.1
    scene = make_offset_demo_scene(size=size)
    probe_pos = make_probe_grid(grid_n, margin, size)
    probe_val = irradiance_batch(scene, probe_pos)
    field = build_offset_field(scene, probe_pos, grid_n, sub_n, margin, size)

    gt = irradiance_batch(
        scene,
        np.stack(np.meshgrid(np.linspace(0, size, res),
                             np.linspace(0, size, res)), axis=-1).reshape(-1, 2),
    ).reshape(res, res)

    naive = reconstruct_field(res, probe_val, None, grid_n, sub_n, margin, size)
    disc = reconstruct_field(res, probe_val, field["offsets"], grid_n, sub_n,
                             margin, size)
    ana = reconstruct_field_offsetfn(
        res, probe_val,
        lambda P: analytic_offset(scene, P, probe_pos, grid_n, margin, size),
        grid_n, margin, size,
    )

    print(f"\n[训练 offset MLP] n_train={n_train} steps={steps}")
    mlp = train_offset_mlp(
        scene, probe_pos, grid_n, margin, size,
        n_train=n_train, hidden=hidden, n_hidden=n_hidden,
        n_freqs=n_freqs, steps=steps,
    )
    # === 管线: 先把 MLP 推理(解压)到细分 probe 网格, runtime 再采样细分 probe ===
    # 与离散网格走完全相同的采样路径 (sample_offset 双线性), 只是网格里的偏移
    # 来源不同: 离散=解析烘焙, MLP=网络解压。逐像素不再跑 MLP。
    mlp_offsets = bake_offset_to_subprobes(
        lambda P: eval_offset_mlp(mlp, P), field["sub_pos"]
    )
    mlp_field = reconstruct_field(
        res, probe_val, mlp_offsets, grid_n, sub_n, margin, size
    )
    # 逐像素跑 MLP: 每个像素直接 eval_offset_mlp, 不经细分 probe 网格
    mlp_perpixel = reconstruct_field_offsetfn(
        res, probe_val,
        lambda P: eval_offset_mlp(mlp, P),
        grid_n, margin, size,
    )

    def mse(a):
        return float(np.mean((a - gt) ** 2))

    m_naive = mse(naive)
    m_disc = mse(disc)
    m_ana = mse(ana)
    m_mlp = mse(mlp_field)
    m_mlp_pp = mse(mlp_perpixel)
    # 存储量对比: 离散网格 floats vs MLP params
    disc_floats = (grid_n - 1) ** 2 * sub_n * sub_n * 2
    print("\n=== 偏移场重建 MSE 对比 (越低越好) ===")
    print(f"  双线性(漏光, 无偏移)            = {m_naive:.5f}")
    print(f"  离散 {sub_n}x{sub_n} 偏移网格(解析烘焙) "
          f"({disc_floats} floats) = {m_disc:.5f}")
    print(f"  MLP→细分probe→采样 ({mlp['n_params']} params)   = {m_mlp:.5f}")
    print(f"  MLP 逐像素推理 ({mlp['n_params']} params)      = {m_mlp_pp:.5f}")
    print(f"  解析连续偏移 (逐像素, sub_n→∞ 上限)    = {m_ana:.5f}")
    print(f"\n  [细分采样 vs 逐像素] MSE 差 = {m_mlp - m_mlp_pp:+.5f}  "
          f"(细分网格双线性平滑带来的额外误差)")

    _visualize_mlp(
        scene, probe_pos, gt, naive, disc, ana, mlp_field, mlp_perpixel,
        m_naive, m_disc, m_ana, m_mlp, m_mlp_pp,
        field, mlp, mlp_offsets, grid_n, sub_n, margin, size, res,
    )


def _visualize_mlp(
    scene, probe_pos, gt, naive, disc, ana, mlp_field, mlp_perpixel,
    m_naive, m_disc, m_ana, m_mlp, m_mlp_pp,
    field, mlp, mlp_offsets, grid_n, sub_n, margin, size, res,
):
    vmax = float(max(gt.max(), naive.max(), 1e-8))
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    def show(ax, data, title, cmap="inferno", vmin=0, vmax_=vmax):
        im = ax.imshow(data, origin="lower", extent=[0, 1, 0, 1],
                       cmap=cmap, vmin=vmin, vmax=vmax_, aspect="equal")
        ax.set_title(title, fontsize=10)
        _decorate(ax, scene, probe_pos, field, size)
        plt.colorbar(im, ax=ax, fraction=0.046)

    show(axes[0, 0], gt, L("Ground Truth", "Ground Truth"))
    show(axes[0, 1], naive,
         L(f"双线性 (漏光)  MSE={m_naive:.4f}",
           f"Bilinear (leak)  MSE={m_naive:.4f}"))
    show(axes[0, 2], disc,
         L(f"离散 {sub_n}x{sub_n} 网格(解析烘焙)  MSE={m_disc:.4f}",
           f"Discrete {sub_n}x{sub_n} (analytic)  MSE={m_disc:.4f}"))
    show(axes[0, 3], ana,
         L(f"解析连续偏移 (逐像素, 上限)  MSE={m_ana:.4f}",
           f"Analytic (per-pixel, bound)  MSE={m_ana:.4f}"))
    show(axes[1, 0], mlp_field,
         L(f"MLP→细分probe→采样 ({mlp['n_params']}p)  MSE={m_mlp:.4f}",
           f"MLP→subprobe→sample ({mlp['n_params']}p)  MSE={m_mlp:.4f}"))
    show(axes[1, 1], mlp_perpixel,
         L(f"MLP 逐像素推理 ({mlp['n_params']}p)  MSE={m_mlp_pp:.4f}",
           f"MLP per-pixel ({mlp['n_params']}p)  MSE={m_mlp_pp:.4f}"))

    # 细分采样 vs 逐像素 MLP 的重建差
    diff_pp = mlp_field - mlp_perpixel
    err_max = float(np.percentile(np.abs(diff_pp), 99)) or 1e-3
    show(axes[1, 2], diff_pp,
         L("细分采样 − 逐像素 MLP",
           "subprobe sample − per-pixel MLP"),
         cmap="bwr", vmin=-err_max, vmax_=err_max)

    # 细分 probe 偏移网格: MLP 解压 vs 解析烘焙
    xs = np.linspace(0, size, res)
    ys = np.linspace(0, size, res)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    off_mlp = sample_offset(P, mlp_offsets, grid_n, sub_n, margin, size)
    off_disc = sample_offset(P, field["offsets"], grid_n, sub_n, margin, size)
    err_mag = np.linalg.norm(off_mlp - off_disc, axis=1).reshape(res, res)
    ax = axes[1, 3]
    im = ax.imshow(err_mag, origin="lower", extent=[0, 1, 0, 1],
                   cmap="magma", aspect="equal")
    ax.set_title(L("细分probe偏移: MLP解压 − 解析烘焙  |误差|",
                   "subprobe offset: MLP − analytic  |err|"), fontsize=10)
    _decorate(ax, scene, probe_pos, field, size)
    plt.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(
        L(f"MLP 对比  |  {grid_n}x{grid_n} probe, {sub_n}x{sub_n} 细分  |  "
          f"细分采样 {m_mlp:.4f} vs 逐像素 {m_mlp_pp:.4f} vs 解析上限 {m_ana:.4f}",
          f"MLP compare  |  subprobe {m_mlp:.4f} vs per-pixel {m_mlp_pp:.4f} "
          f"vs analytic {m_ana:.4f}"),
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "result_offset_mlp.png")
    fig.savefig(out, dpi=150)
    print(f"已保存: {out}")
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="2D 细分 probe 偏移防漏光 demo"
    )
    parser.add_argument(
        "--sub-n", type=int, default=5,
        help="每个 cell 的细分 probe 边数 (细分网格 = sub_n × sub_n, 默认 5)",
    )
    parser.add_argument(
        "--grid-n", type=int, default=3,
        help="光照 probe 网格边数 (probe 总数 = grid_n², 默认 3)",
    )
    parser.add_argument(
        "--res", type=int, default=256,
        help="渲染/重建分辨率 (默认 256)",
    )
    parser.add_argument(
        "--train-mlp", action="store_true",
        help="把偏移场训练成 MLP 并对比 (漏光/离散/解析/MLP)",
    )
    parser.add_argument("--mlp-hidden", type=int, default=32,
                        help="offset MLP 隐藏层宽度")
    parser.add_argument("--mlp-layers", type=int, default=3,
                        help="offset MLP 隐藏层数")
    parser.add_argument("--mlp-freqs", type=int, default=6,
                        help="offset MLP Fourier 编码频段数 (0=直接喂坐标)")
    parser.add_argument("--mlp-steps", type=int, default=5000,
                        help="offset MLP 训练步数")
    parser.add_argument("--mlp-train-n", type=int, default=6000,
                        help="offset MLP 训练采样点数")
    args = parser.parse_args()
    if args.train_mlp:
        run_mlp(
            res=args.res, sub_n=args.sub_n, grid_n=args.grid_n,
            hidden=args.mlp_hidden, n_hidden=args.mlp_layers,
            n_freqs=args.mlp_freqs, steps=args.mlp_steps,
            n_train=args.mlp_train_n,
        )
    else:
        run(res=args.res, sub_n=args.sub_n, grid_n=args.grid_n)


if __name__ == "__main__":
    main()
